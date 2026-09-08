# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Two-tier entrance verification sweep: tracing corpus vs the AST-jit reference.

Strategy (decided 2026-09): an entrance whose post-pass IR is structurally
equivalent to its AST-corpus counterpart inherits that corpus's device
validation (the daily CI sweeps every v4-pro entrance) — both frontends share
one compiler from IR onward. Device golden runs are owed exactly where the IR
differs. This script computes that split.

Per entrance module (every ``*.py`` under ``models/deepseek/tracing-v4-pro``
with a ``__main__``):

* **tracing side** — the module's ``__main__`` is executed with
  ``golden.run_jit``/``golden.run`` patched to CAPTURE ``(fn, specs)`` instead
  of compiling. The captured ``fn`` is then built into a program:
  eager (an ``ir.Function`` at module level) → fixpoint closure over the
  module's globals; lazy (``_JitSpecializer`` with bare params) → the per-call
  callee-lane build, parametrized by the captured specs' scalar values.
* **AST side** — the v4-pro module's ``__main__`` likewise captured, then
  driven through ``_bind_args`` / ``_compile_to_program`` (the specializer's
  pre-pass program build, uniform across entrances).
* both programs run the Default pass pipeline and compare per function with
  ``assert_structural_equal(..., enable_auto_mapping=True)`` — the level where
  the frontends' contract lives (pre-pass IR differs by design on host-value
  folds; see ``verify_parity.py``).

Verdicts per case:

* ``EQUAL`` — trusted; no device test owed (inherits the AST daily CI).
* ``DIFFER`` — device-test backlog; first mismatch reported.
* ``SKIP_SHAPE`` — the case's spec shapes do not match the eager side's
  annotation-baked shapes (e.g. a prefill mode of a decode-shaped eager
  kernel): the eager tracing corpus is not shape-specialized, so no
  equivalence claim is possible — this case stays owed to device testing.
* ``BUILD_ERROR`` — the tracing build machinery does not cover this entrance
  yet (tier-2 generalization gap); owed to device testing.

Flake handling: the pass pipeline is nondeterministic across processes
(outlined result-tuple order; see INVESTIGATION-postpass-nondeterminism.md),
adding a spurious diff ~1/3 of runs. The driver reruns a DIFFER module up to
``--retries`` times in a fresh process; a verdict of EQUAL in ANY run wins —
the flake only ever adds diffs, never removes real ones.

Run (host only — no NPU, no ptoas; stops before codegen):

    <pypto-worktree>/.venv/bin/python check_entrance_parity.py [--module moe] [--retries 3]
"""

import argparse
import json
import os
import pathlib
import runpy
import subprocess
import sys
import warnings
from types import SimpleNamespace
from typing import Any

warnings.filterwarnings("ignore", category=DeprecationWarning)

SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
LIB_ROOT = SCRIPT_DIR.parents[1]
TRACING_DIR = LIB_ROOT / "models" / "deepseek" / "tracing-v4-pro"
AST_DIR = LIB_ROOT / "models" / "deepseek" / "v4-pro"

CHILD_MARKER = "##CASE## "


def _module_names() -> list[str]:
    names = []
    for p in sorted(TRACING_DIR.glob("*.py")):
        if p.name in ("verify_parity.py", "config.py", "decode_metadata.py"):
            continue
        text = p.read_text()
        if "__main__" in text:
            names.append(p.stem)
    return names


# ---------------------------------------------------------------------------
# child: one module, both sides, in one process
# ---------------------------------------------------------------------------


def _capture_mainends() -> list[dict[str, Any]]:
    """Patch golden.run_jit/run to capture (fn, specs) and run the module's
    __main__ in a fresh namespace. Returns the capture list plus the module's
    globals (for the fixpoint closure)."""
    import golden
    from golden.runner import RunResult

    captured: list[dict[str, Any]] = []

    def _capture(*_a: Any, **kw: Any) -> Any:
        captured.append({"fn": kw.get("fn", kw.get("program")), "specs": list(kw.get("specs", []))})
        return RunResult(passed=True, execution_time=0.0)

    golden.run_jit = _capture
    golden.runner.run_jit = _capture
    golden.run = _capture
    golden.runner.run = _capture
    return captured


def _run_module_main(module: str, corpus_dir: pathlib.Path) -> dict[str, Any]:
    """Execute <corpus_dir>/<module>.py as __main__ with golden capture on.
    Returns the module namespace (run_path's globals)."""
    saved_argv = sys.argv
    sys.argv = [str(corpus_dir / f"{module}.py")]
    try:
        return runpy.run_path(str(corpus_dir / f"{module}.py"), run_name="__main__")
    finally:
        sys.argv = saved_argv


def _purge_corpus_modules() -> None:
    """Drop every module loaded from either corpus dir (plus the shared
    `config`) so the other corpus imports fresh."""
    for name, mod in list(sys.modules.items()):
        f = getattr(mod, "__file__", None)
        if name == "config" or (f and (str(TRACING_DIR) in f or str(AST_DIR) in f)):
            del sys.modules[name]
    for p in list(sys.path):
        if p in (str(TRACING_DIR), str(AST_DIR)):
            sys.path.remove(p)


def _specs_shapes_match(fn: Any, specs: list[Any]) -> bool:
    """Do the captured specs' tensor shapes equal the eager fn's baked
    annotation shapes (positionally)? ScalarSpec↔scalar params ignored."""
    import torch  # noqa: F401

    from golden.spec import TensorSpec

    params = list(fn.params)
    if len(params) != len(specs):
        return False
    for p, s in zip(params, specs):
        if isinstance(s, TensorSpec):
            want = list(getattr(p.type, "shape", None) or [])
            if want and list(s.shape) != want:
                return False
    return True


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


def _build_ast_program(case: dict[str, Any]) -> Any:
    """AST-side pre-pass program for one captured case (the specializer's
    dummy-arg path, uniform across jit_specializer entrances)."""
    import torch

    import pypto.language as pl
    from golden.spec import ScalarSpec

    dummy = [
        s.value.item() if isinstance(s, ScalarSpec) else torch.empty(s.shape, dtype=s.dtype)
        for s in case["specs"]
    ]
    fn = case["fn"]
    _, _, tensor_meta, scalar_values, scalar_dtypes, per_func_dyn = fn._bind_args(dummy, {})
    return fn._compile_to_program(tensor_meta, scalar_values, scalar_dtypes, per_func_dyn, pl)


def _fn_map(prog: Any) -> dict[str, Any]:
    fns = prog.functions
    return {f.name: f for f in (list(fns.values()) if isinstance(fns, dict) else list(fns))}


def _compare_programs(prog_t: Any, prog_s: Any) -> dict[str, Any]:
    from pypto.pypto_core import ir

    t, s = _fn_map(prog_t), _fn_map(prog_s)
    only = set(t) ^ set(s)
    if only:
        return {
            "verdict": "DIFFER",
            "detail": f"function-set mismatch: tracing-only={sorted(set(t) - set(s))} "
            f"ast-only={sorted(set(s) - set(t))}",
        }
    diffs = []
    for name in sorted(t):
        try:
            ir.assert_structural_equal(t[name], s[name], enable_auto_mapping=True)
        except ValueError as e:
            diffs.append(f"{name}: {str(e).splitlines()[0][:120]}")
    if diffs:
        return {"verdict": "DIFFER", "detail": "; ".join(diffs[:4])}
    return {"verdict": "EQUAL", "detail": f"{len(t)} functions"}


def run_child(module: str) -> int:
    sys.path.insert(0, str(LIB_ROOT))
    sys.path.insert(0, str(TRACING_DIR))
    os.chdir(TRACING_DIR)

    import verify_parity as V

    V._apply_callee_lane_patches()  # needed by the lazy lane; inert for eager

    # --- tracing side -------------------------------------------------------
    capture = _capture_mainends()
    try:
        tracing_globals = _run_module_main(module, TRACING_DIR)
    except SystemExit as e:
        # argparse --help / guarded exits: treat as no-entrance
        print(f"{CHILD_MARKER}{json.dumps({'module': module, 'error': f'main exited: {e}'})}")
        return 0
    tracing_cases = [{"fn": c["fn"], "specs": c["specs"]} for c in capture if c["fn"] is not None]
    # The closure needs every corpus module's namespace (sibling ir.Functions
    # the in-trace callees reference), not just the entry module's globals.
    tracing_mods = [
        m
        for m in sys.modules.values()
        if getattr(m, "__file__", None) and str(TRACING_DIR) in str(m.__file__)
    ]

    cases_out = []
    progs_t = []
    for idx, case in enumerate(tracing_cases):
        fn = case["fn"]
        tier = "eager" if not hasattr(fn, "_param_names") else "lazy"
        rec: dict[str, Any] = {"module": module, "case": idx, "tier": tier}
        try:
            if tier == "eager" and not _specs_shapes_match(fn, case["specs"]):
                rec.update(verdict="SKIP_SHAPE", detail="case shapes differ from eager annotations")
                progs_t.append(None)
            else:
                prog = _build_tracing_program(case, tracing_globals, tracing_mods)
                progs_t.append(prog)
                rec.update(verdict="BUILT", detail=f"{len(_fn_map(prog))} functions")
        except Exception as e:  # noqa: BLE001 - report, don't crash the sweep
            rec.update(verdict="BUILD_ERROR", detail=f"{type(e).__name__}: {e}"[:200])
            progs_t.append(None)
        cases_out.append(rec)

    # --- AST side ------------------------------------------------------------
    _purge_corpus_modules()
    sys.path.insert(0, str(AST_DIR))
    os.chdir(AST_DIR)
    capture.clear()
    try:
        _run_module_main(module, AST_DIR)
    except SystemExit as e:
        print(f"{CHILD_MARKER}{json.dumps({'module': module, 'error': f'ast main exited: {e}'})}")
        return 0
    ast_cases = [{"fn": c["fn"], "specs": c["specs"]} for c in capture if c["fn"] is not None]

    if len(ast_cases) != len(tracing_cases):
        msg = {
            "module": module,
            "error": f"case-count mismatch: tracing={len(tracing_cases)} ast={len(ast_cases)}",
        }
        print(f"{CHILD_MARKER}{json.dumps(msg)}")
        return 0

    # --- post-pass + compare -------------------------------------------------
    from pypto.backend import BackendType, set_backend_type
    from pypto.ir.pass_manager import OptimizationStrategy, PassManager

    set_backend_type(BackendType.Ascend910B)
    pm = PassManager.get_strategy(OptimizationStrategy.Default)
    for rec, prog_t, case in zip(cases_out, progs_t, ast_cases):
        if rec["verdict"] != "BUILT":
            continue
        try:
            prog_s = _build_ast_program(case)
        except Exception as e:  # noqa: BLE001
            rec.update(verdict="BUILD_ERROR", detail=f"ast: {type(e).__name__}: {e}"[:200])
            continue
        try:
            post_t = pm.run_passes(prog_t)
            post_s = pm.run_passes(prog_s)
            rec.update(_compare_programs(post_t, post_s))
        except Exception as e:  # noqa: BLE001
            rec.update(verdict="BUILD_ERROR", detail=f"passes: {type(e).__name__}: {e}"[:200])
    for rec in cases_out:  # every case printed exactly once
        print(f"{CHILD_MARKER}{json.dumps(rec)}", flush=True)
    return 0


# ---------------------------------------------------------------------------
# parent: per-module subprocess, flake retry, verdict table
# ---------------------------------------------------------------------------


def run_parent(modules: list[str], retries: int, venv_python: str, timeout: int, refresh: bool) -> int:
    manifest_path = SCRIPT_DIR / "entrance_parity_manifest.json"
    manifest: list[dict[str, Any]] = []
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
    if refresh:
        # replace only the refreshed modules' records, keep the rest pinned
        manifest = [r for r in manifest if r["module"] not in set(modules)]
    done = {m["module"] for m in manifest}

    def _save() -> None:
        manifest_path.write_text(json.dumps(manifest, indent=1, sort_keys=True) + "\n")

    print(f"{'module':<32} {'case':<5} {'tier':<6} {'verdict':<12} detail")
    print("-" * 110, flush=True)
    summary: dict[str, int] = {}
    for m in modules:
        if m in done:
            rows = [r for r in manifest if r["module"] == m]
        else:
            runs: list[list[dict[str, Any]]] = []
            for _attempt in range(retries + 1):
                try:
                    proc = subprocess.run(
                        [venv_python, __file__, "--child", "--module", m],
                        capture_output=True,
                        text=True,
                        timeout=timeout,
                    )
                    out = proc.stdout
                    timed_out = False
                except subprocess.TimeoutExpired as e:
                    out = (e.stdout or b"").decode() if isinstance(e.stdout, bytes) else (e.stdout or "")
                    timed_out = True
                cases = [
                    json.loads(ln[len(CHILD_MARKER) :])
                    for ln in out.splitlines()
                    if ln.startswith(CHILD_MARKER)
                ]
                if not cases:
                    verdict = "TIMEOUT" if timed_out else "RUN_ERROR"
                    detail = (
                        f"no cases emitted in {timeout}s"
                        if timed_out
                        else (
                            (proc.stderr or "").splitlines()[-1][:120]
                            if not timed_out and proc.stderr
                            else "no output"
                        )
                    )
                    cases = [{"module": m, "case": 0, "tier": "?", "verdict": verdict, "detail": detail}]
                    runs.append(cases)
                    break
                runs.append(cases)
                if all(c["verdict"] != "DIFFER" for c in cases):
                    break  # flake retry only for DIFFER
            # a flake only ADDS diffs: if any run says EQUAL, the case is EQUAL
            cases = []
            for i in range(len(runs[0])):
                rec = next((r[i] for r in runs if r[i]["verdict"] == "EQUAL"), None)
                cases.append(rec if rec is not None else runs[-1][i])
            stamp = __import__("datetime").datetime.now().isoformat(timespec="seconds")
            manifest.extend({**r, "pinned": stamp} for r in cases)
            _save()
            rows = cases
        for rec in rows:
            print(
                f"{rec['module']:<32} {rec['case']:<5} {rec.get('tier', '?'):<6} "
                f"{rec['verdict']:<12} {rec.get('detail', '')[:70]}",
                flush=True,
            )
            summary[rec["verdict"]] = summary.get(rec["verdict"], 0) + 1
    print("-" * 110)
    print(
        f"TOTAL: {sum(summary.values())} cases: " + ", ".join(f"{k}={v}" for k, v in sorted(summary.items()))
    )
    print(f"manifest: {manifest_path} ({len(manifest)} pinned records)")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--module", type=str, default=None, help="single module (child mode / parent filter)")
    parser.add_argument(
        "--retries", type=int, default=1, help="fresh-process reruns on DIFFER (flake absorb)"
    )
    parser.add_argument(
        "--timeout", type=int, default=600, help="per-module child timeout (s); TIMEOUT -> device backlog"
    )
    parser.add_argument(
        "--refresh", action="store_true", help="recompute modules already pinned in the manifest"
    )
    args = parser.parse_args()

    if args.child:
        return run_child(args.module)
    modules = [args.module] if args.module else _module_names()
    return run_parent(modules, args.retries, sys.executable, args.timeout, args.refresh)


if __name__ == "__main__":
    raise SystemExit(main())
