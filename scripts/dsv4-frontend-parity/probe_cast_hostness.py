# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You should not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Host-ness is fragile in the tracing frontend: one staged op loses it.

The tracer's ``if`` machinery folds host predicates (the rewriter lowers
``if`` to ``eval_if`` + host guards; a host predicate folds via ``bool()``).
But ``pl.cast`` returns a *staged* ``Scalar`` even for a constant input —
it must, because cast carries dtype semantics a bare Python value cannot —
and ``Scalar.__bool__`` deliberately always raises ("no host truth value").
Consequence:

* Q1 — a host value compared and branched on directly: folds at trace time.
* Q2 — the same value passed through ``pl.cast`` first: both branches are
  staged (the condition is ``cmpi(Const, Const)``, so the pass pipeline can
  still clean it up post-hoc — but trace-time folding is gone).

The implementable middle ground (not implemented): const-eval in
``Scalar.__bool__``/comparators for all-``Const`` expression trees.

Run with the pypto worktree's venv python.
"""

import warnings

warnings.filterwarnings("ignore", category=DeprecationWarning)

import pypto.language as pl

N_HASH_LAYERS = 3

print("=== Q1: host value -> compare -> if (folds) ===")


@pl.function
def k1(y: pl.Out[pl.Tensor[[8], pl.FP32]]):
    layer_id = 0  # host
    if layer_id < N_HASH_LAYERS:  # pure-Python compare: bool host pred
        y[:] = pl.full([8], dtype=pl.FP32, value=1.0)
    else:
        y[:] = pl.full([8], dtype=pl.FP32, value=2.0)


text1 = k1.as_python()
print(f"both lanes in traced IR: {'1.0' in text1 and '2.0' in text1}")
print("--- traced body ---")
print(text1)

print()
print("=== Q2: host value -> pl.cast -> compare -> if (stages) ===")


@pl.function
def k2(y: pl.Out[pl.Tensor[[8], pl.FP32]]):
    layer_id = 0  # host
    m = pl.cast(layer_id, pl.INDEX)  # staged Scalar wrapping cast(Const(0))
    print(f"    trace-time: type(pl.cast(0, INDEX)) = {type(m).__name__}")
    if m < N_HASH_LAYERS:
        y[:] = pl.full([8], dtype=pl.FP32, value=1.0)
    else:
        y[:] = pl.full([8], dtype=pl.FP32, value=2.0)


text2 = k2.as_python()
print(f"both lanes in traced IR: {'1.0' in text2 and '2.0' in text2}")
print("--- traced body ---")
print(text2)
