# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You should not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Frontend parity verifier: tracing corpus vs the AST-based-jit source corpus.

Compares the pre-pass IR (each frontend's direct output, before any pass
runs — the level where frontend differences live) of ``l3_moe`` and its
callees, built two ways:

* **tracing** — this directory (``models/deepseek/tracing-v4-pro``):
  ``layer_id``/``num_tokens`` are bare params (the lazy jit lane), the entry
  is traced per call with baked host values, so value-dependent branches
  fold at trace time.
* **specializer** — the source directory (``models/deepseek/v4-pro`` on
  ``pl.jit_specializer``): the AST-era jit rewrites the source per call and
  re-parses it.

Both corpora share module names (``config``, ``moe``, ``gate``, ...), so the
two builds run sequentially in ONE process with a module purge in between,
and the comparison runs on the live ``ir`` objects via
``ir.assert_structural_equal(..., enable_auto_mapping=True)`` — the same
oracle the pypto conformance harness uses across frontends. No text
round-trip is involved: the current printer emits post-trace IR that
``pl.parse`` cannot re-load (post-inline SSA extent names appear as bare
unbound names inside shape annotations, and ``pl.tensor.gather`` prints its
arguments in a form the op layer rejects on re-execution) — printer gaps,
C++ side, out of the Python migration's scope.

The tracing side carries three EXPERIMENTAL in-process patches (the
frontend gaps the fork experiment surfaced — see
``scripts/dsv4-frontend-parity/README.md``): baked-arg filtering +
value-aware dedup key in the callee lane, ``device=``/``attrs=`` kwarg
passthrough, and the program-assembly fixpoint.

Run with the pypto worktree's venv python:

```
<path-to-pypto-worktree>/.venv/bin/python verify_parity.py \
    [--source-dir ../v4-pro] [--layer-id 0] [--num-tokens N]
```

Current outcome (2026-09, layer_id=0, num_tokens=T, EP=2) — the check
FAILS with fully characterized divergence classes (exit 1; per-function
first-mismatch locations in the output):

1. **Dead scalar params** (``l3_moe``, ``moe_test``, ``moe``, ``gate``,
   ``dispatch``, ``combine``): the specializer keeps baked scalars as
   signature params (ABI-stable; the body uses constants) while the
   tracing build drops them. Design decision for per-call
   specialization: re-add dead params for ABI parity, or keep the leaner
   signature.
2. **Baked-const vs runtime-arg operand** (``shared_routed``): the
   specializer bakes ``num_tokens`` into submit callees via dep scalar
   propagation; this fork keeps ``shared_routed`` eager because the
   ``pl.spmd_submit`` machinery does not accept a lazy callee yet.
3. **``allow_early_resolve`` attr loss** (``expert_shared``; any FOR-form
   ``pl.spmd``): the tracer drops the kwarg on the for-form — the
   with-form preserves it and the corpus source declares it. A genuine
   tracing-frontend gap this verifier surfaced.
4. **Not yet triaged** (``expert_routed`` params, ``_hc_pre_separate``
   deep body): around dynamic-dim sites; needs deeper investigation.

``hc_post`` and ``hc_pre`` are structurally EQUAL — the two frontends
agree wherever no baked scalar, submit callee, or for-form spmd kwarg is
involved.
"""

import argparse
import pathlib
import re
import sys
import warnings
from typing import Any

warnings.filterwarnings("ignore", category=DeprecationWarning)

LIB_ROOT = pathlib.Path(__file__).resolve().parents[3]
TRACING_DIR = pathlib.Path(__file__).resolve().parent


# ---------------------------------------------------------------------------
# tracing side: per-call program build (option-1 semantics)
# ---------------------------------------------------------------------------


def _apply_callee_lane_patches() -> None:
    """P1/P2: the experimental callee lane (see module docstring)."""
    import pypto.language.tracer.decorators.jit as J
    from pypto.language.ambient import active_frame
    from pypto.language.op.marker import Marker
    from pypto.language.typing import annotation_to_type
    from pypto.pypto_core import ir

    def _emit_detached_call_baked(self: Any, args: tuple[Any, ...], kwargs: dict | None = None) -> Any:
        annotations: dict[str, object] = {}
        for name, arg in zip(self._param_names, args):
            annotations[name] = J._in_trace_annotation(name, arg, self.kernel.__name__)
        assembly = J._ACTIVE_ASSEMBLY.get()
        key: tuple[Any, ...] | None = None
        callee: ir.Function | None = None
        if assembly is not None:
            # The key carries host VALUES (the specializer's ScalarCacheInfo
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
        # Drop call-site args whose value was baked into the callee body
        # (their params vanished from the traced signature).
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


def _fixpoint_close_program(program_fns: list[Any], modules: list[Any]) -> list[Any]:
    """P3: register module-global ir.Function callees the callee-lane traces
    reference but do not register (hc_pre, expert_*, spmd_submit siblings).
    Comments are stripped first — kernel names quoted in prose must not pull
    unused siblings into the program."""
    from pypto.pypto_core import ir

    globals_pool: dict[str, ir.Function] = {}
    for mod in modules:
        for k, v in vars(mod).items():
            if isinstance(v, ir.Function) and k not in globals_pool:
                globals_pool[k] = v

    def code_identifiers(fn: Any) -> set[str]:
        text = "\n".join(
            re.sub(r"#.*$", "", ln) for ln in fn.as_python().splitlines()  # strip comments
        )
        return set(re.findall(r"[A-Za-z_][A-Za-z0-9_]*", text))

    by_name = {f.name: f for f in program_fns}
    changed = True
    while changed:
        changed = False
        called: set[str] = set()
        for f in program_fns:
            called |= code_identifiers(f)
        for n in sorted(called):
            if n not in by_name and n in globals_pool:
                program_fns.append(globals_pool[n])
                by_name[n] = globals_pool[n]
                changed = True
    return program_fns


def build_tracing(layer_id: int, num_tokens: int) -> Any:
    """Trace l3_moe per call with baked host values; returns the pre-pass
    ir.Program (entry + callee-lane callees + fixpoint-registered globals)."""
    sys.path.insert(0, str(LIB_ROOT))  # the `golden` package lives at the repo root
    sys.path.insert(0, str(TRACING_DIR))

    _apply_callee_lane_patches()

    import typing

    import moe
    import pypto.language.tracer.decorators.jit as J
    from pypto.pypto_core import ir

    entry_jit = moe.l3_moe
    hints = typing.get_type_hints(entry_jit.kernel)
    args: list[Any] = []
    for p in entry_jit._param_names:
        if p == "layer_id":
            args.append(layer_id)
        elif p == "num_tokens":
            args.append(num_tokens)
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

    import expert_routed
    import expert_shared
    import gate
    import hc_post
    import hc_pre

    program_fns = _fixpoint_close_program(
        [entry, *assembly.functions],
        [moe, gate, expert_routed, expert_shared, hc_post, hc_pre],
    )
    program = ir.Program(program_fns, "l3_moe", ir.Span("<tracing>", 1, 1))
    fns = list(program.functions.values()) if isinstance(program.functions, dict) else list(program.functions)
    print(f"[tracing] {len(fns)} functions: {sorted(f.name for f in fns)}")
    return program


# ---------------------------------------------------------------------------
# specializer side: the AST-based jit reference (pre-pass program)
# ---------------------------------------------------------------------------


def _purge_corpus_modules() -> None:
    """Drop every module loaded from a corpus directory so the other corpus
    imports fresh (the two corpora share module names)."""
    for name, mod in list(sys.modules.items()):
        f = getattr(mod, "__file__", None)
        if f and (str(TRACING_DIR) in f):
            del sys.modules[name]


def build_specializer(source_dir: pathlib.Path, layer_id: int, num_tokens: int) -> Any:
    """Drive l3_moe through the AST-era jit's testing entry; returns the
    pre-pass specialized ir.Program (entry + dep closure)."""
    import os

    _purge_corpus_modules()
    for p in list(sys.path):
        if p == str(TRACING_DIR):
            sys.path.remove(p)
    sys.path.insert(0, str(source_dir))
    os.chdir(source_dir)

    import moe
    import torch
    from golden.runner import ScalarSpec

    specs = moe.build_tensor_specs(layer_id=layer_id, num_tokens=num_tokens)
    # The golden harness's dummy-arg construction: shape/dtype only for
    # tensors (torch.empty), the value for scalars.
    dummy_args = [
        spec.value.item() if isinstance(spec, ScalarSpec) else torch.empty(spec.shape, dtype=spec.dtype)
        for spec in specs
    ]
    import pypto.language as pl

    _, _, tensor_meta, scalar_values, scalar_dtypes, per_func_dyn = moe.l3_moe._bind_args(dummy_args, {})
    program = moe.l3_moe._compile_to_program(tensor_meta, scalar_values, scalar_dtypes, per_func_dyn, pl)
    fns = list(program.functions.values()) if isinstance(program.functions, dict) else list(program.functions)
    print(f"[specializer] {len(fns)} functions: {sorted(f.name for f in fns)}")
    return program


# ---------------------------------------------------------------------------
# compare: live structural equality
# ---------------------------------------------------------------------------


def compare(prog_t: Any, prog_s: Any) -> bool:
    from pypto.pypto_core import ir

    def fn_map(prog: Any) -> dict[str, Any]:
        fns = prog.functions
        if isinstance(fns, dict):
            fns = list(fns.values())
        return {f.name: f for f in fns}

    t, s = fn_map(prog_t), fn_map(prog_s)
    only_t, only_s = set(t) - set(s), set(s) - set(t)
    if only_t or only_s:
        print(f"FUNCTION SET MISMATCH: tracing-only={sorted(only_t)} specializer-only={sorted(only_s)}")
        return False
    print(f"function sets match ({len(t)}): {sorted(t)}")

    ok = True
    for name in sorted(t):
        try:
            ir.assert_structural_equal(t[name], s[name], enable_auto_mapping=True)
            print(f"  EQUAL    {name}")
        except ValueError as e:
            ok = False
            print(f"  DIFFER   {name}: {str(e).splitlines()[0][:200]}")

    try:
        ir.assert_structural_equal(prog_t, prog_s, enable_auto_mapping=True)
        print("PROGRAM-LEVEL: STRUCTURALLY EQUIVALENT")
    except ValueError as e:
        print(f"PROGRAM-LEVEL: DIFFER ({str(e).splitlines()[0][:200]})")
    return ok


# ---------------------------------------------------------------------------


def _corpus_default_t(source_dir: pathlib.Path) -> int:
    """The corpus's MOE_TOKENS (the harness default for --num-tokens)."""
    sys.path.insert(0, str(source_dir))
    import config

    return config.MOE_TOKENS


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--source-dir", default=str(TRACING_DIR.parent / "v4-pro"))
    parser.add_argument("--layer-id", type=int, default=0)
    parser.add_argument("--num-tokens", type=int, default=None, help="default: the corpus T")
    args = parser.parse_args()
    source_dir = pathlib.Path(args.source_dir).resolve()

    num_tokens = args.num_tokens if args.num_tokens is not None else _corpus_default_t(source_dir)
    print(f"=== building tracing side (layer_id={args.layer_id}, num_tokens={num_tokens}) ===")
    prog_t = build_tracing(args.layer_id, num_tokens)
    print(f"=== building specializer side ({source_dir}) ===")
    prog_s = build_specializer(source_dir, args.layer_id, num_tokens)

    print()
    print("=== structural comparison (pre-pass IR) ===")
    return 0 if compare(prog_t, prog_s) else 1


if __name__ == "__main__":
    raise SystemExit(main())
