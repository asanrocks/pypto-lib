# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You should not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""The per-call value-specialization fork experiment (option 1 semantics
WITHOUT frontend changes).

Fork contract (see models/deepseek/tracing-v4-pro): ``layer_id`` and
``num_tokens`` are demoted to bare params in the ``l3_moe`` tree kernels so
they take the lazy jit lane; ``shared_routed`` keeps its ``pl.Scalar``
annotation (a ``pl.spmd_submit`` callee). Default corpus:
``models/deepseek/tracing-v4-pro`` (override with ``DSV4_FORK=<dir>``).

Monkey-patches (EXPERIMENTAL, in-process only — the frontend gaps the
experiment surfaced; see verify_parity.py for the same set):

* P1 — callee lane: a baked host arg whose param vanished from the callee's
  traced signature must not be passed to the ``ir.Call``; the assembly dedup
  key carries host VALUES (the AST-era specializer's ScalarCacheInfo
  semantics).
* P2 — ``__call__``: allow the Marker-legal kwargs (``device=``/``attrs=``)
  through when inside a trace (``l3_moe -> moe_test(device=r)``).
* P3 — program assembly fixpoint: register module-global ``ir.Function``
  callees the callee-lane traces reference (``hc_pre``, ``expert_*``).

Result (2026-09 session): per-call trace of ``l3_moe(layer_id=0,
num_tokens=T)`` — values flow through the whole tree; ``gate`` traces with
zero staged ``layer_id`` ifs and ``route_sort`` pruned; end-to-end compile
green under ptoas 0.54; surviving staged compares are only the
runtime-dynamic class (tile indices, ``my_rank``, epochs).

Run with the pypto worktree's venv python; ``PTOAS_ROOT`` selects ptoas.
"""

import os
import pathlib
import sys
import warnings
from typing import Any

warnings.filterwarnings("ignore", category=DeprecationWarning)

LIB_ROOT = pathlib.Path(__file__).resolve().parents[2]
FORK = pathlib.Path(os.environ.get("DSV4_FORK", LIB_ROOT / "models" / "deepseek" / "tracing-v4-pro"))
sys.path.insert(0, str(LIB_ROOT))  # the `golden` package lives at the repo root
sys.path.insert(0, str(FORK))
os.chdir(FORK)

import pypto.language.tracer.decorators.jit as J  # noqa: E402
from pypto.language.ambient import active_frame  # noqa: E402
from pypto.language.op.marker import Marker  # noqa: E402
from pypto.language.typing import annotation_to_type  # noqa: E402
from pypto.pypto_core import ir  # noqa: E402

# ---- P1 + P2: the experimental callee lane ---------------------------------


def _emit_detached_call_baked(self: Any, args: tuple[Any, ...], kwargs: dict | None = None) -> Any:
    annotations: dict[str, object] = {}
    for name, arg in zip(self._param_names, args):
        annotations[name] = J._in_trace_annotation(name, arg, self.kernel.__name__)
    assembly = J._ACTIVE_ASSEMBLY.get()
    key: tuple[Any, ...] | None = None
    callee: ir.Function | None = None
    if assembly is not None:
        # EXPERIMENT: the key carries host VALUES (upstream's ScalarCacheInfo
        # semantics) — str(annotation_type) alone would collide across bakes.
        key = (
            id(self),
            *tuple(
                ("host", type(a).__name__, a)
                if isinstance(a, (bool, int, float))
                else str(annotation_to_type(a))
                for a in annotations.values()
            ),
        )
        callee = assembly.by_key.get(key)
    if callee is None:
        callee = self._trace_with(annotations)
        if assembly is not None and key is not None:
            assembly.register(callee, key=key)
    # EXPERIMENT: drop call-site args whose value was baked into the callee
    # body (their params vanished from the traced signature).
    surviving = {v.name_hint for v in callee.params}
    call_args = [a for a, n in zip(args, self._param_names) if n in surviving]
    return Marker._from_ir_function(callee)(*call_args, **(kwargs or {}))


def _call_kwargs_ok(self: Any, *args: Any, **kwargs: Any) -> Any:
    if kwargs and (active_frame() is None or set(kwargs) - {"device", "attrs"}):
        raise TypeError(
            f"call to {self.kernel.__name__!r}: keyword arguments are not accepted "
            f"on a jit call (parser-aligned — pass all arguments positionally)"
        )
    if len(args) != len(self._param_names):
        raise TypeError(
            f"call to {self.kernel.__name__!r} expects {len(self._param_names)} "
            f"argument(s), got {len(args)}"
        )
    if active_frame() is not None:
        return self._emit_detached_call(args, kwargs)
    bridged, has_torch = self._bridge_args(args)
    if has_torch:
        return self._dispatch(args, bridged)
    return self._trace_with(dict(zip(self._param_names, bridged)))


J._JitSpecializer._emit_detached_call = _emit_detached_call_baked
J._JitSpecializer.__call__ = _call_kwargs_ok
print("[patch] callee lane: baked-arg filtering + device= passthrough + value-aware dedup key")

# ---- import the fork (moe first — it freezes EP config) --------------------

print("=== Stage 1: fork import ===")
import moe  # noqa: E402
import gate as gate_mod  # noqa: E402

for name in ("l3_moe", "moe_test", "moe", "dispatch", "combine"):
    obj = getattr(moe, name)
    print(f"  {name}: {type(obj).__name__}")
print(f"  gate: {type(gate_mod.gate).__name__}")
print(f"  shared_routed: {type(moe.shared_routed).__name__}  (kept eager — submit callee)")

# ---- the per-call program build (option-1 semantics) ------------------------

print()
print("=== Stage 2: per-call trace of l3_moe (layer_id=0, num_tokens=T) ===")
import typing  # noqa: E402

entry_jit = moe.l3_moe
hints = typing.get_type_hints(entry_jit.kernel)
LAYER_ID, NUM_TOKENS = 0, moe.T
args = []
for p in entry_jit._param_names:
    if p == "layer_id":
        args.append(LAYER_ID)
    elif p == "num_tokens":
        args.append(NUM_TOKENS)
    else:
        args.append(hints[p])  # the original annotation IS the facade
bridged, _ = entry_jit._bridge_args(args)

assembly = J._ProgramAssembly()
token = J._ACTIVE_ASSEMBLY.set(assembly)
try:
    kernel = entry_jit._adapted_kernel(assembly)
    entry = entry_jit._trace_with(dict(zip(entry_jit._param_names, bridged)), kernel=kernel)
finally:
    J._ACTIVE_ASSEMBLY.reset(token)

print(f"entry: {type(entry).__name__}  trailing params: {[v.name_hint for v in entry.params][-4:]}")
fns = assembly.functions
print(f"callees collected: {len(fns)}")
for f in fns:
    print(f"  {f.name}: {len(f.params)} params")

# ---- P3: close the program to a fixpoint ------------------------------------

import re  # noqa: E402

import expert_routed as _er  # noqa: E402
import expert_shared as _es  # noqa: E402
import hc_post as _hcp  # noqa: E402
import hc_pre as _hcpm  # noqa: E402

program_fns = [entry, *fns]

# EXPERIMENT: every identifier in a body that names a module-global
# ir.Function joins the program (covers registration gaps: callee-lane
# module-global callees like hc_pre/expert_*, and spmd_submit(self.<sibling>)
# submit callees).
globals_pool: dict[str, ir.Function] = {}
for mod in (moe, gate_mod, _er, _es, _hcp, _hcpm):
    for k, v in vars(mod).items():
        if isinstance(v, ir.Function) and k not in globals_pool:
            globals_pool[k] = v
by_name = {f.name: f for f in program_fns}
changed = True
while changed:
    changed = False
    called: set[str] = set()
    for f in program_fns:
        called |= set(re.findall(r"[A-Za-z_][A-Za-z0-9_]*", f.as_python()))
    for n in sorted(called):
        if n not in by_name and n in globals_pool:
            program_fns.append(globals_pool[n])
            by_name[n] = globals_pool[n]
            changed = True
print(f"program: entry + {len(program_fns) - 1} callees (fixpoint)")

program = ir.Program(program_fns, "l3_moe", ir.Span("<dsv4-fork>", 1, 1))

# ---- the fold check: did the values reach gate? -----------------------------

print()
print("=== Stage 3: value-specialization check (gate) ===")
gate_fn = next((f for f in fns if f.name == "gate"), gate_mod.gate)
text = gate_fn.as_python()
staged = [ln.strip() for ln in text.splitlines() if ln.strip().startswith("if ") and "layer_id" in ln]
print(f"staged `if layer_id ...` lines: {len(staged)}")
for ln in staged:
    print(f"    {ln}")
print(f"route_hash lane: {'route_hash' in text}   route_sort lane: {'route_sort' in text}")
print("  (unstripped corpus: 2 staged ifs, both lanes)")

# ---- end-to-end compile -----------------------------------------------------

print()
print("=== Stage 4: end-to-end compile ===")
from pypto.ir.compile import compile as ir_compile  # noqa: E402
from pypto.ir.distributed_compiled_program import DistributedConfig  # noqa: E402

out_dir = os.environ.get("DSV4_OUT_DIR", "/tmp/dsv4-fork-out")
print(f"PTOAS_ROOT = {os.environ.get('PTOAS_ROOT', '(PATH default)')}")
compiled = ir_compile(
    program,
    output_dir=out_dir,
    dump_passes=False,
    distributed_config=DistributedConfig(device_ids=[0, 1], num_sub_workers=0),
)
print(f"COMPILE GREEN: {type(compiled).__name__}")
