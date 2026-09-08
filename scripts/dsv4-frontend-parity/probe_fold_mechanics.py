# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You should not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Where does branch folding actually happen, per frontend?

Three experiments on the same kernel body:

* P1 — parser frontend on the SUBSTITUTED source shape (``if 0 < 3:`` — what
  the AST-era jit specializer generates by rewriting scalar params to
  constants): pre-pass IR keeps both branches; the Default pass pipeline
  folds the constant condition. The parser itself does not fold compares.
* P2 — tracing frontend with a Python-level constant condition: the rewriter
  lowers ``if`` to ``eval_if`` + host guards, a host predicate folds via
  ``bool()`` and the dead branch never executes — single-lane IR at trace
  time, no pass involved.
* P3 — tracing frontend with an eager ``pl.Scalar`` param (the corpus gap):
  the condition reads the runtime kernel argument; both pre-pass and
  post-pass IR keep both lanes — no pass can fold a genuine runtime value.

Run with the pypto worktree's venv python.
"""

import warnings

warnings.filterwarnings("ignore", category=DeprecationWarning)

import pypto.language as pl
from pypto.ir.pass_manager import OptimizationStrategy, PassManager
from pypto.pypto_core import ir

N_HASH_LAYERS = 3


def both_lanes(text: str) -> bool:
    return "1.0" in text and "2.0" in text


def post_pass_text(fn: ir.Function) -> str:
    prog = ir.Program([fn], fn.name, ir.Span("<probe>", 1, 1))
    ran = PassManager.get_strategy(OptimizationStrategy.Default).run_passes(prog)
    fns = ran.functions
    if isinstance(fns, dict):
        fns = list(fns.values())
    return fns[0].as_python()


print("=== P1: parser frontend on the SUBSTITUTED source (if 0 < 3) ===")


@pl.function_parser
def k_parser(y: pl.Out[pl.Tensor[[8], pl.FP32]]):
    if 0 < N_HASH_LAYERS:
        y[:] = pl.full([8], dtype=pl.FP32, value=1.0)
    else:
        y[:] = pl.full([8], dtype=pl.FP32, value=2.0)


pre = k_parser.as_python()
print(f"P1 pre-pass:  both lanes: {both_lanes(pre)}   staged if: {'if ' in pre}")
print(f"P1 post-pass: both lanes: {both_lanes(post_pass_text(k_parser))}")

print()
print("=== P2: tracing frontend, Python-constant condition ===")


@pl.function
def k_const(y: pl.Out[pl.Tensor[[8], pl.FP32]]):
    if 0 < N_HASH_LAYERS:  # Python ints: the tracer just takes the branch
        y[:] = pl.full([8], dtype=pl.FP32, value=1.0)
    else:
        y[:] = pl.full([8], dtype=pl.FP32, value=2.0)


pre = k_const.as_python()
print(f"P2 pre-pass:  both lanes: {both_lanes(pre)}")
print(f"P2 post-pass: both lanes: {both_lanes(post_pass_text(k_const))}")

print()
print("=== P3: tracing frontend, eager Scalar param (the corpus gap) ===")


@pl.function
def k_scalar(y: pl.Out[pl.Tensor[[8], pl.FP32]], layer_id: pl.Scalar[pl.INT32]):
    if layer_id < N_HASH_LAYERS:
        y[:] = pl.full([8], dtype=pl.FP32, value=1.0)
    else:
        y[:] = pl.full([8], dtype=pl.FP32, value=2.0)


pre = k_scalar.as_python()
post = post_pass_text(k_scalar)
print(f"P3 pre-pass:  both lanes: {both_lanes(pre)}")
print(f"P3 post-pass: both lanes: {both_lanes(post)}")
print("--- P3 pre-pass body ---")
print(pre)
