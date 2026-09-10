# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You should not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT OF MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Refactor-corpus IR verifier, side-major variant: ``refactor-v4-pro`` vs ``tracing-v4-pro``.

Same oracle as ``check_refactor_parity.py`` (see its docstring for the
verification ladder and the two-tier EQUAL/EQUAL_CANONICAL comparison) —
a different harness discipline:

**Import-once-per-side.** The committed harness purges every corpus
module before *each* (module, side) build, so every driver's ``__main__``
re-imports its full sibling closure: 467 corpus-module executions for 36
unique modules, 902 decoration traces for 166 unique functions (82%
redundant re-traces of byte-identical source), ~60% of the sweep wall
time. This variant purges once per side and keeps the side's modules in
``sys.modules`` across the side's ``__main__`` runs: each module's own
file still executes fresh per ``runpy`` run (it *is* the unit under
test), but siblings — and their eager decoration traces — are paid once
per side.

Semantics of the sharing: within a side, sibling module instances are
shared across ``__main__`` runs, exactly as a normal Python process
shares them; baseline and candidate get the same treatment, so the
cross-side comparison stays symmetric. The one deliberate difference vs
the committed harness: sibling identity (module globals, ``pl.dynamic``
vars, eager-trace records) is per-side instead of per-run. The
validation contract for promoting this harness: identical verdict tables
(module, case, verdict, detail) on the full net.

Known residual costs (measured, not fixed here): the process-fixed
imports (~5.6s: torch, pypto, and the ``torch._dynamo`` ->
``torch.distributed`` -> fsdp chain that torch's ``_compile_decorator``
pulls on the first decorated-op call — the corpus's ``rope_tables``
``float ** tensor`` expression is the trigger), the fixture ``__main__``
bodies themselves, and the per-trace interpreter cost of the ~330
non-redundant traces.

Run (host only — no NPU, no ptoas):

    <pypto-worktree>/.venv/bin/python check_refactor_parity_v2.py [--module moe] [--real-fixtures]
"""

import argparse
import os
import pathlib
import sys
import warnings
from typing import Any

warnings.filterwarnings("ignore", category=DeprecationWarning)

SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))  # reuse the entrance checker's machinery

import check_entrance_parity as CEP  # noqa: E402
import check_refactor_parity as V1  # noqa: E402 - the committed harness: modes, purge, canon, compare

LIB_ROOT = SCRIPT_DIR.parents[1]
BASELINE_DIR = LIB_ROOT / "models" / "deepseek" / "tracing-v4-pro"
CANDIDATE_DIR = LIB_ROOT / "models" / "deepseek" / "refactor-v4-pro"

SIDES = (("baseline", BASELINE_DIR), ("candidate", CANDIDATE_DIR))


def _build_side_cached(modules: list[str], corpus_dir: pathlib.Path) -> dict[str, list[dict[str, Any]]]:
    """Run every module's ``__main__`` for one side under a single import
    context: purge once, then keep the side's corpus modules in
    ``sys.modules`` across the runs. Programs are built right after each
    ``__main__`` (capture list and closure pool are per-run facts, exactly
    as in the committed harness — only sibling *reuse* changes).

    The per-main purge set is the EP-sensitive family, nothing else.
    ``moe.py`` mutates the shared ``config`` module at import time
    (``config.FLASH = replace(FLASH, n_routed_experts=...//8*EP)`` etc.,
    derived from ``sys.argv``), so the modules that read those fields —
    moe itself, gate, expert_routed, expert_shared — bind order-dependent
    values that the committed harness reset by purging *everything* per
    main. Purging just the family reproduces those bindings exactly
    (each ``__main__`` and each fresh ``moe.py`` exec sees a pristine
    config, one mutation, in v1's import order) while every
    order-insensitive sibling — attention, hc_*, rmsnorm, rope, indexer,
    compressor, … — is imported and traced once per side."""
    V1._purge_corpus_modules()
    sys.path.insert(0, str(LIB_ROOT))
    sys.path.insert(0, str(corpus_dir))
    os.chdir(corpus_dir)

    out: dict[str, list[dict[str, Any]]] = {}
    for module in modules:
        # The EP-sensitive family is purged before every main. Two reasons,
        # both load-bearing for verdict parity:
        # (1) moe.py's exec mutates config in place, and the compounding
        #     must not survive into a later moe.py exec;
        # (2) several files import moe *before* config (expert_routed,
        #     expert_shared, prefill_fwd, ...) — their v1 ``__main__`` bound
        #     post-mutation config values because the fresh moe exec had
        #     already run. A cached moe would hand them pristine config and
        #     silently change their shapes. So every moe-importing main
        #     re-execs moe, exactly as v1 did.
        for name in ("config", "moe", "gate", "expert_routed", "expert_shared"):
            sys.modules.pop(name, None)
        capture = CEP._capture_mainends()
        mod_globals = CEP._run_module_main(module, corpus_dir)
        cases = [{"fn": c["fn"], "specs": c["specs"]} for c in capture if c["fn"] is not None]
        corpus_mods = [
            m
            for m in sys.modules.values()
            if getattr(m, "__file__", None) and str(corpus_dir) in str(m.__file__)
        ]

        recs: list[dict[str, Any]] = []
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
            recs.append(rec)
        out[module] = recs
    return out


def run_sweep(modules: list[str]) -> int:
    print(f"{'module':<32} {'case':<5} {'tier':<6} {'verdict':<16} detail")
    print("-" * 114, flush=True)
    summary: dict[str, int] = {}

    def row(module: str, rec: dict[str, Any]) -> None:
        print(
            f"{module:<32} {rec['case']:<5} {rec.get('tier', '?'):<6} "
            f"{rec['verdict']:<16} {rec.get('detail', '')[:70]}",
            flush=True,
        )
        summary[rec["verdict"]] = summary.get(rec["verdict"], 0) + 1

    # side-major: all of one corpus, then all of the other. Output stays
    # module-major (the tables are compared after both sides are built).
    sides: dict[str, dict[str, list[dict[str, Any]]] | None] = {}
    errors: list[str] = []
    for label, corpus_dir in SIDES:
        try:
            sides[label] = _build_side_cached(modules, corpus_dir)
        except SystemExit as e:  # argparse --help / guarded exits
            sides[label] = None
            errors.append(f"{label} side exited: {e}")

    for m in modules:
        if any(sides[label] is None for label, _ in SIDES):
            row(m, {"case": 0, "tier": "?", "verdict": "RUN_ERROR", "detail": "; ".join(errors)})
            continue
        base, cand = sides["baseline"].get(m, []), sides["candidate"].get(m, [])
        if len(base) != len(cand):
            row(
                m,
                {
                    "case": 0,
                    "tier": "?",
                    "verdict": "RUN_ERROR",
                    "detail": f"case-count mismatch: baseline={len(base)} candidate={len(cand)}",
                },
            )
            continue
        for b, c in zip(base, cand):
            if b["verdict"] != c["verdict"]:
                # a verdict flip between corpora is itself a refactor signal
                c.update(
                    verdict="DIFFER",
                    detail=(
                        f"verdict flip: baseline {b['verdict']} vs candidate {c['verdict']}"
                        f" ({b.get('detail', '')} / {c.get('detail', '')})"
                    )[:200],
                )
            elif b["verdict"] == "BUILT":
                res = CEP._compare_programs(b["prog"], c["prog"])
                if res["verdict"] == "DIFFER":
                    # tier 2: does a cleanup pass prefix normalize the difference?
                    try:
                        canon = CEP._compare_programs(V1._canon(b["prog"]), V1._canon(c["prog"]))
                    except Exception as e:  # noqa: BLE001 - report, don't crash the sweep
                        canon = {"verdict": "DIFFER", "detail": f"cleanup error: {type(e).__name__}: {e}"}
                    if canon["verdict"] == "EQUAL":
                        res = {"verdict": "EQUAL_CANONICAL", "detail": f"tier-1 differ normalized: {res['detail']}"}
                    else:
                        res = {"verdict": "DIFFER", "detail": f"{res['detail']} | after cleanup: {canon['detail']}"}
                c.update(res)
            row(m, c)

    print("-" * 114)
    print(
        f"TOTAL: {sum(summary.values())} cases: " + ", ".join(f"{k}={v}" for k, v in sorted(summary.items()))
    )
    return 0 if summary and all(k in ("EQUAL", "EQUAL_CANONICAL", "SKIP_SHAPE") for k in summary) else 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--module", type=str, default=None, help="single corpus module (e.g. moe)")
    parser.add_argument(
        "--real-fixtures",
        action="store_true",
        help="materialized CPU fixtures with the RNG stubbed to zeros (the pre-shape-only mode; "
        "~9 GB RSS / ~65 min CPU per full sweep) — for cross-checking the default",
    )
    args = parser.parse_args()

    modules = [args.module] if args.module else CEP._module_names()
    if args.real_fixtures:
        V1._stub_value_randomization()
    else:
        V1._install_shape_only_execution()
    return run_sweep(modules)


if __name__ == "__main__":
    raise SystemExit(main())
