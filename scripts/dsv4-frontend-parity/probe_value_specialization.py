# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You should not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Value-specialization probes for the deepseek v4-pro tracing-frontend gap.

A minimal kernel carrying the corpus shape (``gate.py``'s
``if layer_id < N_HASH_LAYERS:``) is traced three ways. The three probes pin
exactly where a ``pl.Scalar`` param's *value* can and cannot reach the IR:

* Probe A — eager (fully annotated): the ``ir.Function`` freezes at
  decoration with no value, so the ``if`` keeps BOTH branches as a staged
  compare reading the runtime kernel argument.
* Probe B — lazy (bare param) called with a baked host value: the branch is
  pruned at trace time (the rewriter's ``eval_if`` host path).
* Probe C — lazy caller with a baked value calling the EAGER callee: the
  callee's body froze as ``ir.Function`` at decoration; per-call values
  cannot re-enter the tree.

Run against the pypto worktree under frontend migration (its venv python):
``<pypto-worktree>/.venv/bin/python probe_value_specialization.py``
"""

import warnings

warnings.filterwarnings("ignore", category=DeprecationWarning)

import pypto.language as pl
from pypto.pypto_core import ir

N_HASH_LAYERS = 2


@pl.jit.inline
def eager_callee(y: pl.Out[pl.Tensor[[8], pl.FP32]], layer_id: pl.Scalar[pl.INT32]):
    # The corpus shape (gate.py: `if layer_id < N_HASH_LAYERS:`).
    if layer_id < N_HASH_LAYERS:
        y[:] = pl.full([8], dtype=pl.FP32, value=1.0)  # hash-lane path
    else:
        y[:] = pl.full([8], dtype=pl.FP32, value=2.0)  # score-lane path


@pl.jit.inline
def lazy_kernel(y: pl.Out[pl.Tensor[[8], pl.FP32]], n):  # n bare: forces lazy
    if n < N_HASH_LAYERS:
        y[:] = pl.full([8], dtype=pl.FP32, value=1.0)
    else:
        y[:] = pl.full([8], dtype=pl.FP32, value=2.0)


@pl.jit.inline
def lazy_caller(y: pl.Out[pl.Tensor[[8], pl.FP32]], n):  # n bare: forces lazy
    eager_callee(y, n)  # callee lane: baked n reaches only the call site


def staged_both(fn: ir.Function) -> tuple[bool, bool]:
    """Return (staged, both-branches-present) read off the round-trip text.

    Staged = a Python ``if`` whose condition reads a scalar PARAM (a staged
    value — the ``arith.cmpi`` op in IR); both = the value-dependent
    constants of both branches survive.
    """
    text = fn.as_python()
    sig = next(ln for ln in text.splitlines() if ln.startswith("def "))
    params = {p.split(":")[0].strip() for p in sig[sig.index("(") + 1 : sig.rindex(")")].split(",")}
    params.discard("")
    staged = any(
        ln.strip().startswith("if ") and any(p in ln for p in params)
        for ln in text.splitlines()
    )
    return staged, "1.0" in text and "2.0" in text


print("=== Probe A: eager (fully annotated) — the gap ===")
assert isinstance(eager_callee, ir.Function)
a_staged, a_both = staged_both(eager_callee)
print(f"[A] staged compare: {a_staged}  both branches present: {a_both}")
print("--- eager_callee traced body ---")
print(eager_callee.as_python())

print("=== Probe B: lazy + baked n=5 — baking machinery works ===")
b_fn = lazy_kernel(pl.Out[pl.Tensor[[8], pl.FP32]], 5)
b_staged, b_both = staged_both(b_fn)
print(f"[B] staged compare: {b_staged}  both branches present: {b_both}")
print("--- lazy_kernel re-traced with n=5 ---")
print(b_fn.as_python())

print("=== Probe C: lazy caller (baked n=5) -> eager callee — value cannot re-enter ===")
c_fn = lazy_caller(pl.Out[pl.Tensor[[8], pl.FP32]], 5)
print(f"[C] caller lane result: {type(c_fn).__name__}")
if isinstance(c_fn, ir.Function):
    print("--- lazy_caller re-traced with n=5 ---")
    print(c_fn.as_python())
# The callee is the SAME frozen ir.Function — per-call values never re-enter.
c_staged, c_both = staged_both(eager_callee)
print(f"[C] callee still staged: {c_staged}  both branches present: {c_both}")

print()
print("VERDICT:")
print(f"  A staged-if kept (gap):     {a_staged and a_both}")
print(f"  B branch pruned by baking:  {(not b_staged) and (not b_both)}")
print(f"  C callee immune to baked n: {c_staged and c_both}")
