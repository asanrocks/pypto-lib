# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You should not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Probe D: does a baked host value flow CALLER -> CALLEE through the lazy
callee lane?

The callee lane's annotation bridge (``_in_trace_annotation``) passes host
scalars through, so the callee's re-trace receives the real Python value and
its branches fold — the callee's traced signature DROPS the baked param. The
detached ``ir.Call`` emission then fails loudly:

    TypeError: call to 'callee' expects 1 argument(s), got 2

i.e. the value-flow mechanism exists end to end; the one missing piece is
filtering call-site args whose value was baked into the callee body (or,
upstream-style, keeping the scalar param in the callee signature). This
probe pins that failure — it is the make-or-break detail for per-call value
specialization.

Run with the pypto worktree's venv python; exits non-zero on the TypeError.
"""

import warnings

warnings.filterwarnings("ignore", category=DeprecationWarning)

import pypto.language as pl

N_HASH_LAYERS = 3


@pl.jit.inline
def callee(y: pl.Out[pl.Tensor[[8], pl.FP32]], n):  # n bare: lazy
    if n < N_HASH_LAYERS:
        y[:] = pl.full([8], dtype=pl.FP32, value=1.0)
    else:
        y[:] = pl.full([8], dtype=pl.FP32, value=2.0)


@pl.jit.inline
def caller(y: pl.Out[pl.Tensor[[8], pl.FP32]], n):  # n bare: lazy
    callee(y, n)  # callee lane: n is a host int at the call site


print("=== D: lazy caller (n=5) -> lazy callee (bare n) ===")
try:
    caller(pl.Out[pl.Tensor[[8], pl.FP32]], 5)
except TypeError as e:
    print(f"EXPECTED FAILURE (unpatched callee lane): {e}")
    print("The value DID flow (the callee folded n away — 1-param trace);")
    print("the ir.Call emission does not filter baked args.")
    raise SystemExit(1) from e
print("callee lane accepted the baked arg — the filtering gap is closed upstream of this probe")
