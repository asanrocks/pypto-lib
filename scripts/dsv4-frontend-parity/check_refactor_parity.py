# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# You should refer to the License for details. You should not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE,
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Refactor-corpus IR verifier: ``refactor-v4-pro`` vs ``tracing-v4-pro``.

The oracle chain (2026-09, see the parity README):

    v4-pro (AST, frozen) --semantic--> tracing-v4-pro --IR equality--> refactor-v4-pro

The semantic edge is device-golden territory (the entrance-parity
two-tier split). This script owns the IR edge: a refactor unit's whole
contract is "same program, better source", so the refactored corpus is
enforced by **post-pass structural IR equality** against the tracing
corpus — the level where the inheritance argument runs (post-pass-equal ⇒
the refactor inherits every validation the tracing corpus has: the device
goldens and the AST daily-CI inheritance alike). Both sides are built with
the SAME tracing builder; only the corpus directory differs, so any
verdict but EQUAL is the refactor's doing, never the frontend's.

The calibration contract: on the verbatim initial copy, every case must
come back EQUAL. Thereafter each refactor unit re-runs its modules live —
no manifest pinning; a refactor whose result needs pinning has failed.

Per case, both corpora's module ``__main__``s are captured via the patched
``golden.run_jit`` (the same capture ``check_entrance_parity.py`` uses),
built into pre-pass programs (eager decoration assembly / lazy per-call
lane), run through the Default pass pipeline, and compared per function
with ``assert_structural_equal(..., enable_auto_mapping=True)``. Cosmetic
renames pass (auto-mapping); function-set mismatches (helper extraction /
merging) fail by design — such units owe device goldens instead.

Flake handling: the pass pipeline is nondeterministic across processes
(pointer-keyed unordered_set walks; INVESTIGATION-postpass-nondeterminism.md),
adding a spurious diff ~1/3 of runs. DIFFER is retried in a fresh process
up to --retries times; EQUAL in any run wins (a flake only adds diffs).

Run (host only — no NPU, no ptoas; stops before codegen):

    <pypto-worktree>/.venv/bin/python check_refactor_parity.py [--module moe] [--retries 3]
"""

import argparse
import json
import os
import pathlib
import subprocess
import sys
import warnings
from typing import Any

warnings.filterwarnings("ignore", category=DeprecationWarning)

SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))  # reuse the entrance checker's machinery

import check_entrance_parity as CEP  # noqa: E402

LIB_ROOT = SCRIPT_DIR.parents[1]
BASELINE_DIR = LIB_ROOT / "models" / "deepseek" / "tracing-v4-pro"
CANDIDATE_DIR = LIB_ROOT / "models" / "deepseek" / "refactor-v4-pro"

CHILD_MARKER = "##CASE## "

SIDES = (("baseline", BASELINE_DIR), ("candidate", CANDIDATE_DIR))


def _purge_corpus_modules() -> None:
    """Drop every module loaded from either corpus dir (plus the shared
    `config`) so the other corpus imports fresh."""
    dirs = (str(BASELINE_DIR), str(CANDIDATE_DIR))
    for name, mod in list(sys.modules.items()):
        f = getattr(mod, "__file__", None)
        if name == "config" or (f and any(d in f for d in dirs)):
            del sys.modules[name]
    for p in list(sys.path):
        if p in dirs:
            sys.path.remove(p)


def _apply_retired_lane_patches() -> None:
    """The retired fork patches — a no-op since the callee lane landed
    in-tree. Kept (imported from the baseline corpus's verify_parity, the
    same module the entrance checker uses) so both checkers stay
    behaviorally identical."""
    sys.path.insert(0, str(BASELINE_DIR))
    try:
        import verify_parity as V

        V._apply_callee_lane_patches()
    finally:
        sys.path.remove(str(BASELINE_DIR))


def _build_side(module: str, corpus_dir: pathlib.Path) -> list[dict[str, Any]]:
    """Run <corpus_dir>/<module>.py's __main__ with capture on; build every
    captured case into a pre-pass program. Mirrors check_entrance_parity's
    tracing side exactly."""
    _purge_corpus_modules()
    sys.path.insert(0, str(LIB_ROOT))
    sys.path.insert(0, str(corpus_dir))
    os.chdir(corpus_dir)

    _apply_retired_lane_patches()
    capture = CEP._capture_mainends()
    mod_globals = CEP._run_module_main(module, corpus_dir)
    cases = [{"fn": c["fn"], "specs": c["specs"]} for c in capture if c["fn"] is not None]
    corpus_mods = [
        m
        for m in sys.modules.values()
        if getattr(m, "__file__", None) and str(corpus_dir) in str(m.__file__)
    ]

    out: list[dict[str, Any]] = []
    for idx, case in enumerate(cases):
        fn = case["fn"]
        tier = "eager" if not hasattr(fn, "_param_names") else "lazy"
        rec: dict[str, Any] = {"case": idx, "tier": tier, "prog": None}
        try:
            if tier == "eager" and not CEP._specs_shapes_match(fn, case["specs"]):
                rec.update(verdict="SKIP_SHAPE", detail="case shapes differ from eager annotations")
            else:
                prog = CEP._build_tracing_program(case, mod_globals, corpus_mods)
                rec.update(verdict="BUILT", detail=f"{len(CEP._fn_map(prog))} functions", prog=prog)
        except Exception as e:  # noqa: BLE001 - report, don't crash the sweep
            rec.update(verdict="BUILD_ERROR", detail=f"{type(e).__name__}: {e}"[:200])
        out.append(rec)
    return out


def run_child(module: str) -> int:
    sides = {}
    for label, corpus_dir in SIDES:
        try:
            sides[label] = _build_side(module, corpus_dir)
        except SystemExit as e:  # argparse --help / guarded exits
            print(f"{CHILD_MARKER}{json.dumps({'module': module, 'error': f'{label} main exited: {e}'})}")
            return 0
    if len(sides["baseline"]) != len(sides["candidate"]):
        msg = {
            "module": module,
            "error": "case-count mismatch: "
            f"baseline={len(sides['baseline'])} candidate={len(sides['candidate'])}",
        }
        print(f"{CHILD_MARKER}{json.dumps(msg)}")
        return 0

    from pypto.backend import BackendType, set_backend_type
    from pypto.ir.pass_manager import OptimizationStrategy, PassManager

    set_backend_type(BackendType.Ascend910B)
    pm = PassManager.get_strategy(OptimizationStrategy.Default)
    for base, cand in zip(sides["baseline"], sides["candidate"]):
        if base["verdict"] != cand["verdict"]:
            # a verdict flip between corpora is itself a refactor signal
            cand.update(
                verdict="DIFFER",
                detail=f"verdict flip: baseline {base['verdict']} vs candidate {cand['verdict']}"
                f" ({base.get('detail', '')} / {cand.get('detail', '')})"[:200],
            )
            continue
        if base["verdict"] != "BUILT":
            cand.update(module=module)  # SKIP_SHAPE / BUILD_ERROR carry over
            continue
        try:
            post_b = pm.run_passes(base["prog"])
            post_c = pm.run_passes(cand["prog"])
            cand.update(CEP._compare_programs(post_b, post_c), module=module)
        except Exception as e:  # noqa: BLE001
            cand.update(verdict="BUILD_ERROR", detail=f"passes: {type(e).__name__}: {e}"[:200], module=module)
    for rec in sides["candidate"]:
        rec.pop("prog", None)
        print(f"{CHILD_MARKER}{json.dumps(rec)}", flush=True)
    return 0


# ---------------------------------------------------------------------------
# parent: per-module subprocess, flake retry, verdict table
# ---------------------------------------------------------------------------


def run_parent(modules: list[str], retries: int, venv_python: str, timeout: int) -> int:
    print(f"{'module':<32} {'case':<5} {'tier':<6} {'verdict':<12} detail")
    print("-" * 110, flush=True)
    summary: dict[str, int] = {}
    for m in modules:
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
                    else ((proc.stderr or "").splitlines()[-1][:120] if proc.stderr else "no output")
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
        for rec in cases:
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
    return 0 if all(k in ("EQUAL", "SKIP_SHAPE") for k in summary) else 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--module", type=str, default=None, help="single module (child mode / parent filter)")
    parser.add_argument("--retries", type=int, default=3, help="fresh-process reruns on DIFFER (flake absorb)")
    parser.add_argument("--timeout", type=int, default=600, help="per-module child timeout (s)")
    args = parser.parse_args()

    if args.child:
        return run_child(args.module)
    modules = [args.module] if args.module else CEP._module_names()
    return run_parent(modules, args.retries, sys.executable, args.timeout)


if __name__ == "__main__":
    raise SystemExit(main())
