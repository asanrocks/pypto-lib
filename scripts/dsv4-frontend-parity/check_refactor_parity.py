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
run each corpus module's ``__main__`` in both corpora, let the lazy jit lane
assemble the multi-function program (entry plus every callee reached
in-trace, as detached ``ir.Call``s), and compare the ``pl.program`` programs
with structural equality. No AST side, no full pass pipeline, no
compilation.

Comparison is two-tier. Tier 1: strict pre-pass structural equality — both
corpora are built by the same tracing builder, so structurally equal
pre-pass programs *are* the same program; every downstream validation
(device goldens and AST daily-CI inheritance alike) follows. Tier 2 (only
when tier 1 DIFFERs): both programs run through a cleanup prefix (the
Default pipeline's tensor prefix minus unroll_loops/ctrl_flow_transform,
so loop and branch structure stay compared facts) and are re-compared;
convergence reports EQUAL_CANONICAL — the refactor consumed
canonicalization slack (helper extraction into FunctionType.Inline
functions, rebinding style, folded scalars), visible in the TOTAL split
rather than silently absorbed. Determinism survives the prefix: of the two
known post-pass entropy sites (INVESTIGATION-postpass-nondeterminism.md)
the InlineFunctions var-suffix permutation is absorbed by the comparer's
auto-mapping and the scope-outline result-tuple permutation lives in
passes the prefix never runs. No flake-retry machinery, deterministic,
single-process.

``--module X`` checks one corpus module; the default sweep checks every
corpus module (~2 min for the full net).

Calibration contract: on the verbatim initial copy every case must be
EQUAL. Live-only, no manifest pinning — a refactor whose result needs
pinning has failed.

Run (host only — no NPU, no ptoas):

    <pypto-worktree>/.venv/bin/python check_refactor_parity.py [--module moe]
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

SIDES = (("baseline", BASELINE_DIR), ("candidate", CANDIDATE_DIR))


def _canon(prog: Any) -> Any:
    """Run the cleanup prefix on *prog*: the Default pipeline's tensor prefix
    minus unroll_loops/ctrl_flow_transform (loop and branch structure stay
    compared facts), same pass objects in the same relative order the real
    pipeline would run them. A fresh pipeline per program — pass objects may
    carry per-run state, and this path is rare (tier-2 only)."""
    from pypto.pypto_core import passes as pl_passes

    pipeline = pl_passes.PassPipeline()
    for factory in (
        pl_passes.inline_functions,
        pl_passes.convert_to_ssa,
        pl_passes.simplify,
        pl_passes.normalize_stmt_structure,
        pl_passes.flatten_call_expr,
    ):
        pipeline.add_pass(factory())
    return pipeline.run(prog)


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
                res = CEP._compare_programs(b["prog"], c["prog"])
                if res["verdict"] == "DIFFER":
                    # tier 2: does a cleanup pass prefix normalize the difference?
                    try:
                        canon = CEP._compare_programs(_canon(b["prog"]), _canon(c["prog"]))
                    except Exception as e:  # noqa: BLE001 - report, don't crash the sweep
                        canon = {"verdict": "DIFFER", "detail": f"cleanup error: {type(e).__name__}: {e}"}
                    if canon["verdict"] == "EQUAL":
                        res = {
                            "verdict": "EQUAL_CANONICAL",
                            "detail": f"tier-1 differ normalized: {res['detail']}",
                        }
                    else:
                        res = {
                            "verdict": "DIFFER",
                            "detail": f"{res['detail']} | after cleanup: {canon['detail']}",
                        }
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
    args = parser.parse_args()

    modules = [args.module] if args.module else CEP._module_names()
    _stub_value_randomization()
    return run_sweep(modules)


if __name__ == "__main__":
    raise SystemExit(main())
