# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# You may refer to the License for details. You should not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT OF MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Per-entrance device golden run for the tracing DSV4 corpus.

The generic form of ``golden_tracing.py``: instead of hand-assembling
``l3_moe``, it captures any tracing-corpus module's own ``__main__``
``golden.run_jit`` invocation (the same capture ``check_entrance_parity.py``
uses), builds the tracing program with the checker's lanes, and hands it to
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
import sys
import warnings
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

    import check_entrance_parity as C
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
        module_globals = C._run_module_main(args.module, TRACING_DIR)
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
        program = C._build_tracing_program({"fn": fn, "specs": specs}, module_globals, tracing_mods)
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


if __name__ == "__main__":
    raise SystemExit(main())
