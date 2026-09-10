# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# You should refer to the License for details. You should not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT OF MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE,
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Refactor-corpus IR verifier: ``refactor-v4-pro`` vs ``tracing-v4-pro``.

The verification ladder for the DeepSeek refactor (2026-09, see the parity
README):

    v4-pro (AST, frozen) --semantics--> tracing-v4-pro --IR equality--> refactor-v4-pro

The semantics rung is owned elsewhere (``check_entrance_parity.py``'s
two-tier split plus the device goldens). This script is the quick IR rung:
run each mega kernel's ``__main__`` in both corpora, let the lazy jit lane
assemble the multi-function program (entry plus every callee reached
in-trace, as detached ``ir.Call``s), and compare the **pre-pass**
``pl.program`` with structural equality. No AST side, no pass pipeline, no
compilation.

Why pre-pass suffices: both corpora are built by the same tracing builder
and compiled by the same pipeline, so structurally equal pre-pass programs
*are* the same program — every downstream validation (device goldens and
AST daily-CI inheritance alike) follows, and the only possible post-pass
divergence is the known cosmetic pipeline nondeterminism, which cannot
appear pre-pass. Dropping the pipeline also removes the flake-retry
machinery entirely (it existed only to absorb that nondeterminism), so the
verdict is deterministic and single-process.

The default sweep is the mega-kernel set (decode/prefill fwd, decode/prefill
mtp, lm_head): each stacks all 43 layers with separate HCA/CSA/SWA weight
groups, so one run instantiates every attention variant, both compressor
ratios, the indexer, and MoE. ``--module X`` checks one corpus module;
``--all`` checks every corpus module (still pre-pass, still fast). A
coverage report names corpus entrances the sweep did not exercise.

Calibration contract: on the verbatim initial copy every case must be
EQUAL. Live-only, no manifest pinning — a refactor whose result needs
pinning has failed.

Run (host only — no NPU, no ptoas):

    <pypto-worktree>/.venv/bin/python check_refactor_parity.py [--module moe | --all]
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

LIB_ROOT = SCRIPT_DIR.parents[1]
BASELINE_DIR = LIB_ROOT / "models" / "deepseek" / "tracing-v4-pro"
CANDIDATE_DIR = LIB_ROOT / "models" / "deepseek" / "refactor-v4-pro"

# Mega kernels: each drives the full downstream tree through the lazy lane.
MEGA_MODULES = ["decode_fwd", "prefill_fwd", "decode_mtp", "prefill_mtp", "lm_head"]

SIDES = (("baseline", BASELINE_DIR), ("candidate", CANDIDATE_DIR))


def _stub_value_randomization() -> None:
    """Fixture data is dead weight for IR equality: the comparator reads only
    shapes/dtypes and scalar values, never tensor contents. Value
    randomization dominated the sweep (~70%: torch.randn alone was 17.6s of
    25s per decode_fwd side), so the torch RNG entry points are stubbed to
    return zero-filled tensors of the requested shape/dtype. Both corpora
    get identical dummy data — verdicts are unaffected, and fixture scalars
    become deterministic instead of RNG-dependent."""
    import torch

    def _zeros(*args: Any, **kwargs: Any) -> Any:
        size = args[0] if len(args) == 1 and isinstance(args[0], (tuple, list, torch.Size)) else args
        return torch.zeros(*size, dtype=kwargs.get("dtype"))

    def _randint(*args: Any, **kwargs: Any) -> Any:
        # randint(low, high, size): the value range is fixture-only; zeros are
        # a valid dummy for IR purposes (never used as a shape or an index)
        size = args[2:] or kwargs.get("size", ())
        if len(size) == 1 and isinstance(size[0], (tuple, list)):
            size = size[0]
        return torch.zeros(*size, dtype=kwargs.get("dtype", torch.int64))

    torch.randn = _zeros
    torch.rand = _zeros
    torch.randint = _randint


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


def _build_side(module: str, corpus_dir: pathlib.Path) -> list[dict[str, Any]]:
    """Run <corpus_dir>/<module>.py's __main__ with capture on; build every
    captured case into a pre-pass program (eager decoration assembly / lazy
    per-call lane). Mirrors check_entrance_parity's tracing side exactly."""
    _purge_corpus_modules()
    sys.path.insert(0, str(LIB_ROOT))
    sys.path.insert(0, str(corpus_dir))
    os.chdir(corpus_dir)

    capture = CEP._capture_mainends()
    mod_globals = CEP._run_module_main(module, corpus_dir)
    cases = [{"fn": c["fn"], "specs": c["specs"]} for c in capture if c["fn"] is not None]
    corpus_mods = [
        m for m in sys.modules.values() if getattr(m, "__file__", None) and str(corpus_dir) in str(m.__file__)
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


def run_sweep(modules: list[str]) -> int:
    print(f"{'module':<32} {'case':<5} {'tier':<6} {'verdict':<12} detail")
    print("-" * 110, flush=True)
    summary: dict[str, int] = {}
    reached: set[str] = set()

    def row(module: str, rec: dict[str, Any]) -> None:
        print(
            f"{module:<32} {rec['case']:<5} {rec.get('tier', '?'):<6} "
            f"{rec['verdict']:<12} {rec.get('detail', '')[:70]}",
            flush=True,
        )
        summary[rec["verdict"]] = summary.get(rec["verdict"], 0) + 1

    for m in modules:
        sides: dict[str, list[dict[str, Any]] | None] = {}
        errors: list[str] = []
        for label, corpus_dir in SIDES:
            try:
                sides[label] = _build_side(m, corpus_dir)
            except SystemExit as e:  # argparse --help / guarded exits
                sides[label] = None
                errors.append(f"{label} main exited: {e}")
        if any(v is None for v in sides.values()):
            row(m, {"case": 0, "tier": "?", "verdict": "RUN_ERROR", "detail": "; ".join(errors)})
            continue
        base, cand = sides["baseline"], sides["candidate"]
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
                reached |= set(CEP._fn_map(b["prog"]))
                c.update(CEP._compare_programs(b["prog"], c["prog"]))
            row(m, c)

    print("-" * 110)
    print(
        f"TOTAL: {sum(summary.values())} cases: " + ", ".join(f"{k}={v}" for k, v in sorted(summary.items()))
    )
    # Coverage net (name heuristic): a corpus entrance is exercised if its
    # module stem (minus the decode_/prefill_ phase prefix) names a function
    # in some built program, ignoring underscores (rmsnorm -> rms_norm).
    # Informational — a gap means the mega kernels never reached that
    # entrance, not a failure.
    corpus_modules = CEP._module_names()

    def _hit(stem: str) -> bool:
        for prefix in ("decode_", "prefill_"):
            if stem.startswith(prefix):
                stem = stem[len(prefix) :]
        key = stem.replace("_", "")
        return any(key in fn.replace("_", "") for fn in reached)

    uncovered = [m for m in corpus_modules if m not in modules and not _hit(m)]
    print(
        f"coverage: {len(corpus_modules) - len(uncovered)}/{len(corpus_modules)} corpus modules exercised"
        f" (name heuristic); not exercised: {', '.join(uncovered) if uncovered else 'none'}",
        flush=True,
    )
    return 0 if summary and all(k in ("EQUAL", "SKIP_SHAPE") for k in summary) else 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--module", type=str, default=None, help="single corpus module (e.g. moe)")
    parser.add_argument(
        "--all", action="store_true", help="sweep every corpus module instead of the mega-kernel set"
    )
    args = parser.parse_args()

    if args.module:
        modules = [args.module]
    elif args.all:
        modules = CEP._module_names()
    else:
        modules = MEGA_MODULES
    _stub_value_randomization()
    return run_sweep(modules)


if __name__ == "__main__":
    raise SystemExit(main())
