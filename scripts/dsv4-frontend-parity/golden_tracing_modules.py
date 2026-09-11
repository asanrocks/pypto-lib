# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Per-entrance device golden run for the tracing DSV4 corpus.

The generic form of ``golden_tracing.py``: instead of hand-assembling
``l3_moe``, it captures any tracing-corpus module's own ``__main__``
``golden.run_jit`` invocation, builds the tracing program with the
inlined capture/build helpers below, and hands it to
``golden.run`` — compile, dispatch, validate against the module's own torch
golden.

Why not call ``run_jit`` directly: it drives ``fn.compile(*args,
config=RunConfig)``, which the tracing jit does not implement (the pending
tracing-port item), and per-call specialization bakes runtime scalars into
the traced entry, so the dispatch specs and the golden_fn values dict must
drop (resp. re-inject) the baked scalars — the same treatment
``golden_tracing.py`` applies to ``layer_id``/``num_tokens``.

Run (on device, under task-submit with $TASK_DEVICE set; 2 cards for the
L3 entrances, 1 for the single-chip ones):

    task-submit --device auto --device-num 2 --run \
      "<pypto-worktree>/.venv/bin/python <this-script> moe"

Host compile-only smoke (no NPU):

    <pypto-worktree>/.venv/bin/python <this-script> gate --compile-only
"""

import argparse
import os
import pathlib
import runpy
import sys
import warnings
from types import SimpleNamespace
from typing import Any

warnings.filterwarnings("ignore", category=DeprecationWarning)

SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
LIB_ROOT = SCRIPT_DIR.parents[1]
TRACING_DIR = LIB_ROOT / "models" / "deepseek" / "tracing-v4-pro"


def _capture_full() -> tuple[list[dict[str, Any]], Any]:
    """Patch golden.run_jit/run to capture the FULL kwargs of each module
    __main__ invocation (the checker's capture keeps only fn+specs; the
    device run needs golden_fn / compare_fn / tolerances / configs too).
    Returns the capture list plus the REAL golden.runner.run — import the
    real one before patching, or `from golden import run` would hand back
    the capture stub."""
    import golden
    import golden.runner
    from golden.runner import RunResult

    real_run = golden.runner.run
    captured: list[dict[str, Any]] = []

    def _capture(*_a: Any, **kw: Any) -> Any:
        captured.append(dict(kw))
        return RunResult(passed=True, execution_time=0.0)

    golden.run_jit = _capture
    golden.runner.run_jit = _capture
    golden.run = _capture
    golden.runner.run = _capture
    return captured, real_run


def _entry_param_names(program: Any) -> list[str]:
    # ``program.functions`` is a GlobalVar-keyed dict with no entry order —
    # the entry is the function named by the program (the jit's kernel name).
    entry = program.get_function(program.name)
    return [p.name_hint for p in entry.params]


def main() -> int:
    parser = argparse.ArgumentParser(description="Tracing-corpus per-entrance device golden run")
    parser.add_argument("module", help="module name under models/deepseek/tracing-v4-pro")
    parser.add_argument("--case", type=int, default=None, help="run only the Nth captured case")
    parser.add_argument("--module-arg", action="append", default=None,
                        help="forward an arg to the module __main__ (repeatable, `=` form for flags: --module-arg=--ep --module-arg=2 — "
                             "moe.py reads --ep from argv at import, so this also sets the EP world)")
    parser.add_argument("--device", type=str, default=None, help="comma ids (default: $TASK_DEVICE / 0,1)")
    parser.add_argument("--compile-only", action="store_true", default=False)
    parser.add_argument("--ptoas-root", type=str, default=None)
    parser.add_argument("--ring-heap", type=str, default=None,
                        help="inject ring_heap into runtime_cfg (e.g. '0,0,2147483648,0')")
    parser.add_argument("--ring-task-window", type=str, default=None,
                        help="inject ring_task_window into runtime_cfg (e.g. '0,0,1024,0')")
    parser.add_argument("--ring-dep-pool", type=str, default=None,
                        help="inject ring_dep_pool into runtime_cfg (e.g. '0,0,65536,0')")
    parser.add_argument("--scope-stats", action="store_true", default=False,
                        help="inject enable_scope_stats into runtime_cfg (survives fatal runs)")
    args = parser.parse_args()

    import golden_tracing as G

    G.ensure_ptoas(args.ptoas_root)
    G.ensure_simpler_runtime()
    device_ids = G.resolve_device_ids(args.device)

    sys.path.insert(0, str(LIB_ROOT))
    sys.path.insert(0, str(TRACING_DIR))
    os.chdir(TRACING_DIR)

    import verify_parity as V

    V._apply_callee_lane_patches()  # needed by the lazy lane; inert for eager

    capture, real_run = _capture_full()
    try:
        module_globals = _run_module_main(args.module, TRACING_DIR, args.module_arg)
    except SystemExit as e:  # argparse / guarded exits: treat as no-entrance
        raise SystemExit(f"error: module {args.module} __main__ exited early: {e}") from e
    cases = [c for c in capture if c.get("fn") is not None or c.get("program") is not None]
    if not cases:
        raise SystemExit(f"error: no golden invocation captured from {args.module}")
    if args.case is not None:
        cases = [cases[args.case]]
    # The closure needs every corpus module's namespace (sibling ir.Functions
    # the in-trace callees reference), not just the entry module's globals.
    tracing_mods = [
        m
        for m in sys.modules.values()
        if getattr(m, "__file__", None) and str(TRACING_DIR) in str(m.__file__)
    ]

    from golden.spec import ScalarSpec
    from pypto.ir.distributed_compiled_program import DistributedConfig

    failures = 0
    for idx, kw in enumerate(cases):
        fn = kw.get("fn") or kw.get("program")
        specs = list(kw["specs"])
        program = _build_tracing_program({"fn": fn, "specs": specs}, module_globals, tracing_mods)
        entry_names = _entry_param_names(program)

        # Per-call specialization bakes host scalars into the traced entry —
        # drop their ScalarSpecs from dispatch, re-inject into golden_fn.
        kept: list[Any] = []
        dropped: dict[str, Any] = {}
        for s in specs:
            if isinstance(s, ScalarSpec) and s.name not in entry_names:
                value = s.value.item() if hasattr(s.value, "item") else s.value
                dropped[s.name] = value
            else:
                kept.append(s)
        stray = [s.name for s in kept if s.name not in entry_names]
        if stray:  # a tensor param the trace dropped — never expected
            raise SystemExit(f"error: {args.module} case {idx}: specs missing from entry: {stray}")

        golden_fn = kw.get("golden_fn")
        if golden_fn is not None and dropped:

            def golden_fn(values: dict[str, Any], _g=golden_fn, _d=dropped) -> None:  # noqa: E731
                _g({**values, **_d})

        compile_cfg = dict(kw.get("compile_cfg") or {})
        dc = compile_cfg.get("distributed_config")
        if dc is not None:  # L3: override the module's default device_ids
            compile_cfg["distributed_config"] = DistributedConfig(
                device_ids=device_ids,
                num_sub_workers=getattr(dc, "num_sub_workers", 0),
            )
        runtime_cfg = dict(kw.get("runtime_cfg") or {})
        if "device_id" in runtime_cfg:  # single-chip: default is 0
            runtime_cfg["device_id"] = device_ids[0]
        if args.ring_heap is not None:
            runtime_cfg["ring_heap"] = tuple(int(x) for x in args.ring_heap.split(","))
        if args.ring_task_window is not None:
            runtime_cfg["ring_task_window"] = tuple(int(x) for x in args.ring_task_window.split(","))
        if args.ring_dep_pool is not None:
            runtime_cfg["ring_dep_pool"] = tuple(int(x) for x in args.ring_dep_pool.split(","))
        if args.scope_stats:
            runtime_cfg["enable_scope_stats"] = True

        bake_note = f" (baked: {sorted(dropped)})" if dropped else ""
        print(f"[{args.module} case {idx}] {len(program.functions)} functions{bake_note}", flush=True)
        result = real_run(
            program,
            specs=kept,
            golden_fn=golden_fn,
            golden_data=kw.get("golden_data"),
            compile_cfg=compile_cfg,
            runtime_cfg=runtime_cfg,
            rtol=kw.get("rtol", 1e-5),
            atol=kw.get("atol", 1e-5),
            compare_fn=kw.get("compare_fn") or {},
            compile_only=bool(kw.get("compile_only")) or args.compile_only,
            save_data=False,
        )
        print(f"[{args.module} case {idx}] {result}", flush=True)
        if not result.passed:
            failures += 1
            if result.error:
                print(result.error, flush=True)
    return 1 if failures else 0



def _run_module_main(module: str, corpus_dir: pathlib.Path, extra_args: list[str] | None = None) -> dict[str, Any]:
    """Execute <corpus_dir>/<module>.py as __main__ with golden capture on.
    Returns the module namespace (run_path's globals)."""
    saved_argv = sys.argv
    sys.argv = [str(corpus_dir / f"{module}.py"), *(extra_args or [])]
    try:
        return runpy.run_path(str(corpus_dir / f"{module}.py"), run_name="__main__")
    finally:
        sys.argv = saved_argv


def _close_program(program_fns: list[Any], modules: list[Any]) -> list[Any]:
    """Incremental program closure over module-global ir.Functions.

    verify_parity's fixpoint re-prints every function on every round — fine
    at moe scale (12 fns), prohibitive on the big prefill programs (the
    original sweep hung in it). This variant text-scans only the functions
    added since the last round, so each function is printed exactly once.
    """
    import re

    from pypto.pypto_core import ir

    pool: dict[str, Any] = {}
    for mod in modules:
        for k, v in vars(mod).items():
            if isinstance(v, ir.Function) and k not in pool:
                pool[k] = v
    by_name = {f.name: f for f in program_fns}
    pending = list(program_fns)
    while pending:
        called: set[str] = set()
        for f in pending:
            text = "\n".join(re.sub(r"#.*$", "", ln) for ln in f.as_python().splitlines())
            called |= set(re.findall(r"[A-Za-z_][A-Za-z0-9_]*", text))
        added = [pool[n] for n in sorted(called) if n not in by_name and n in pool]
        for f in added:
            by_name[f.name] = f
        pending = added
    return list(by_name.values())


def _build_tracing_program(case: dict[str, Any], mod_globals: dict[str, Any], corpus_mods: list[Any]) -> Any:
    """Tracing-side program for one captured case."""
    from pypto.pypto_core import ir

    fn = case["fn"]
    closure_pool = [*corpus_mods, SimpleNamespace(**mod_globals)]
    if isinstance(fn, ir.Function):
        import pypto.language.tracer.decorators.jit as J

        record = J._eager_trace_record(fn)
        if record is not None:
            # A jit-eager entrance: the decoration trace owned an assembly —
            # in-trace callees specialized into it (per-call variants), so
            # the program is the entry plus exactly those callees. The
            # closure text-scan cannot see variant functions (minted at call
            # sites, never bound to module globals).
            return ir.Program([fn, *record.assembly.functions], fn.name, ir.Span.unknown())
        # a pl.function-traced entrance (no jit record): closure scan
        return ir.Program(_close_program([fn], closure_pool), fn.name, ir.Span.unknown())
    # lazy lane (tier-2): per-call value specialization — the
    # verify_parity.build_tracing recipe, parametrized by the captured specs.
    import typing

    import pypto.language.tracer.decorators.jit as J

    hints = typing.get_type_hints(fn.kernel)
    specs = case["specs"]
    args: list[Any] = []
    for i, name in enumerate(fn._param_names):
        if name in hints:
            args.append(hints[name])  # the annotation IS the facade
        else:
            args.append(specs[i].value.item())  # bare param: bake the spec value
    bridged, _ = fn._bridge_args(args)

    assembly = J._ProgramAssembly()
    token = J._ACTIVE_ASSEMBLY.set(assembly)
    try:
        kernel = fn._adapted_kernel(assembly)
        entry = fn._trace_with(dict(zip(fn._param_names, bridged)), kernel=kernel)
    finally:
        J._ACTIVE_ASSEMBLY.reset(token)
    program_fns = _close_program([entry, *assembly.functions], closure_pool)
    return ir.Program(program_fns, entry.name, ir.Span.unknown())

if __name__ == "__main__":
    raise SystemExit(main())
