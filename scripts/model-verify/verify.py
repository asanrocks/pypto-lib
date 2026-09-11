# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# You should refer to the License for details. You should not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT OF MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE,
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Refactor verification for the DeepSeek v4-pro redo: two checks, one ladder.

The model
=========

Two sibling corpora, born identical (commit ``c3547a4``, the pure ``pl.jit``
port of v4-pro):

* ``models/deepseek/v4-pro-baseline``     — trusted via on-device goldens.
* ``models/deepseek/v4-pro-refactored``   — verified against the baseline.

The refactor round: edit the refactored corpus, then run this script.

The ladder
==========

Rung 1 — the IR check (fast, host, every round).
    Structural IR equality of the entrance programs (the ABI the outside
    world calls), pre-pass strict, then through the C++ cleanup prefix
    (InlineFunctions + ConvertToSSA + Simplify + NormalizeStmtStructure +
    FlattenCallExpr).  Verdicts: ``EXACT`` (pre-pass equal), ``CANONICAL``
    (equal through the cleanup prefix — equally green; internal boundaries
    are soft by design), ``DIFFER``.

Rung 2 — the ptoas check (host, ~2 min per module, fallback only).
    On a rung-1 ``DIFFER``: compile both sides' programs to ``.pto`` MLIR,
    run ptoas with ``--emit-pto-ir`` (the post-optimization dump on the
    a2a3 emitc lane), and byte-compare per kernel.  ptoas's optimizer is a
    much stronger canonicalizer than the cleanup prefix — it absorbs
    frontend spelling differences *and* codegen naming nondeterminism
    (probed 2026-09-10: 62/62 textually-divergent inputs → byte-identical
    output, both for corpus divergence and same-program rebuilds).
    A match is strong evidence of program equivalence — stronger than a
    sampled golden — and retires the case without a baseline tweak.

Rung 3 — the slow round (device).
    When even rung 2 differs, the change is genuinely structural.  Then:
    (a) mirror the change into the baseline (the source edit is yours),
    (b) re-run the baseline goldens until they PASS, record with
    ``--record-golden PASS``, (c) re-run this script — the corpora must be
    back in lockstep.

Rules
=====

* The baseline is trusted iff its current source hash matches the hash
  recorded with the last passing golden.  A mismatch is a *stale baseline*:
  every green verdict below it is printed as conditional until the goldens
  are re-run.
* The comparator's absorption power is FIXED (the cleanup prefix + ptoas's
  optimizer).  New divergence classes are resolved by mirroring or by a
  baseline tweak — never by adding Python comparison folds.  (The previous
  verifier accumulated ~200 lines of such folds; that debt is not inherited.)
* Confirmation gates (enforced socially, in conversation): any baseline
  modification, any Python-side comparison change, and any new C++ pass
  require explicit user confirmation before being made.

Run (host only — no NPU; goldens are the only device step):

    <pypto-worktree>/.venv/bin/python verify.py [--module moe] [--rung {1,2,auto}]
    <pypto-worktree>/.venv/bin/python verify.py --record-golden PASS   # after goldens pass

Exit code 0 = green (all cases EXACT/CANONICAL, or absorbed by rung 2).
"""

import argparse
import hashlib
import json
import pathlib
import shutil
import subprocess
import sys
import time
import warnings
from datetime import datetime, timezone
from typing import Any

warnings.filterwarnings("ignore", category=DeprecationWarning)

SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
PARITY_DIR = SCRIPT_DIR.parent / "dsv4-frontend-parity"
sys.path.insert(0, str(PARITY_DIR))  # reuse the IR-check engine, unmodified

LIB_ROOT = SCRIPT_DIR.parents[1]
MODEL_ROOT = LIB_ROOT / "models" / "deepseek"
BASELINE_DIR = MODEL_ROOT / "v4-pro-baseline"
CANDIDATE_DIR = MODEL_ROOT / "v4-pro-refactored"

# The compared ABI: the end-to-end entrance drivers.  Their downstream
# closure must cover every kernel (checked by the coverage fixpoint).
ENTRANCES = ("decode_fwd", "prefill_fwd", "decode_mtp", "prefill_mtp", "lm_head")

PTOAS_PIN = "0.54"
PTOAS_SHIM_DIR = pathlib.Path(f"/tmp/ptoas-{PTOAS_PIN}")
PTOAS_FLAGS = ("--enable-insert-sync", "--pto-level=level3", "--emit-pto-ir")

LEDGER_PATH = SCRIPT_DIR / "ledger-v4-pro.json"

# Same exclusions as the engine's module discovery.
_SKIP_FILES = {"verify_parity.py", "config.py", "decode_metadata.py"}

DIFF_GUIDANCE = """
next actions (rung order):
  1. real regression?        fix the refactored source; re-run.
  2. intended but structural?  mirror the change into {baseline}, then:
       - re-run the baseline goldens until PASS (device, task-submit)
       - verify.py --record-golden PASS
       - re-run this script — corpora must return to lockstep.
  Baseline edits need explicit confirmation before they are made.
"""


# ---------------------------------------------------------------------------
# ledger: baseline freshness
# ---------------------------------------------------------------------------


def baseline_hash() -> str:
    """Stable digest of the baseline corpus source (the trust anchor)."""
    h = hashlib.sha256()
    for p in sorted(BASELINE_DIR.glob("*.py")):
        h.update(p.name.encode())
        h.update(p.read_bytes())
    return h.hexdigest()


def load_ledger() -> dict[str, Any]:
    if LEDGER_PATH.exists():
        return json.loads(LEDGER_PATH.read_text())
    return {"golden": None}


def save_ledger(ledger: dict[str, Any]) -> None:
    LEDGER_PATH.write_text(json.dumps(ledger, indent=1) + "\n")


def freshness_line() -> bool:
    """Print the trust status of the baseline; True iff trusted."""
    ledger = load_ledger()
    h = baseline_hash()
    rec = ledger.get("golden")
    if rec and rec.get("hash") == h and rec.get("verdict") == "PASS":
        print(f"[verify] baseline TRUSTED (goldens PASS on current source, recorded {rec['when']})")
        return True
    if rec and rec.get("hash") == h:
        print(f"[verify] baseline goldens {rec.get('verdict')} on current source — run goldens.")
    else:
        print("[verify] baseline STALE: source changed since last recorded golden —")
        print("[verify]   all verdicts below are CONDITIONAL on re-running the goldens.")
    return False


# ---------------------------------------------------------------------------
# rung 1: the IR check (engine reuse — check_refactor_parity, repointed)
# ---------------------------------------------------------------------------


def module_names() -> list[str]:
    names = []
    for p in sorted(BASELINE_DIR.glob("*.py")):
        if p.name in _SKIP_FILES:
            continue
        if "__main__" in p.read_text():
            names.append(p.stem)
    return names


def _engine() -> Any:
    """Import the IR-check engine pointed at the new corpus pair.

    The engine's sweep helpers read its module globals (SIDES, dirs, the
    purge set), so repointing those is the complete adaptation; its
    comparison machinery (two-tier compare, cleanup prefix, coverage
    fixpoint) is reused byte-for-byte.
    """
    import check_refactor_parity as CRP

    CRP.BASELINE_DIR = BASELINE_DIR
    CRP.CANDIDATE_DIR = CANDIDATE_DIR
    CRP.SIDES = (("baseline", BASELINE_DIR), ("candidate", CANDIDATE_DIR))
    CRP.ENTRANCE_MODULES = ENTRANCES
    return CRP


def ir_check(modules: list[str], compare_all: bool) -> tuple[list[dict[str, Any]], bool, set[str], str]:
    """Build both sides and compare. Returns (rows, all_green, uncovered, coverage_line)."""
    import check_entrance_parity as CEP

    CRP = _engine()
    CRP._install_shape_only_execution()

    sides: dict[str, Any] = {}
    for label, corpus_dir in CRP.SIDES:
        sides[label] = CRP._build_side_cached(modules, corpus_dir)

    rows: list[dict[str, Any]] = []
    universe: dict[str, Any] = {}
    covered: set[str] = set()
    for m in modules:
        is_entrance = compare_all or m in ENTRANCES
        base, cand = sides["baseline"].get(m, []), sides["candidate"].get(m, [])
        for rec in base:
            if rec.get("prog") is not None:
                universe.update(CEP._fn_map(rec["prog"]))
                if is_entrance:
                    covered |= set(CEP._fn_map(rec["prog"]))
        if len(base) != len(cand):
            rows.append({"module": m, "case": 0, "verdict": "RUN_ERROR",
                         "detail": f"case-count mismatch: {len(base)} vs {len(cand)}"})
            continue
        for b, c in zip(base, cand):
            row = {"module": m, "case": c["case"], "tier": c.get("tier", "?")}
            if not is_entrance:
                row.update(verdict="INFO", detail=f"inventory only (baseline {b['verdict']}, candidate {c['verdict']})")
            elif b["verdict"] != c["verdict"]:
                row.update(verdict="DIFFER",
                           detail=f"verdict flip: baseline {b['verdict']} vs candidate {c['verdict']}")
            elif b["verdict"] != "BUILT":
                row.update(verdict=b["verdict"], detail=b.get("detail", ""))
            else:
                res = CEP._compare_programs(b["prog"], c["prog"])
                if res["verdict"] == "EQUAL":
                    row.update(verdict="EXACT", detail="", prog=b["prog"], prog2=c["prog"])
                else:
                    try:
                        canon = CEP._compare_programs(CRP._canon(b["prog"]), CRP._canon(c["prog"]))
                    except Exception as e:  # noqa: BLE001 - report, don't crash
                        canon = {"verdict": "DIFFER", "detail": f"cleanup error: {type(e).__name__}"}
                    if canon["verdict"] == "EQUAL":
                        row.update(verdict="CANONICAL", detail=f"cleanup absorbed: {res['detail']}"[:90])
                    else:
                        row.update(verdict="DIFFER",
                                   detail=f"{res['detail']} | after cleanup: {canon['detail']}"[:200],
                                   prog=b["prog"], prog2=c["prog"])
            rows.append(row)

    uncovered: set[str] = set()
    coverage_line = ""
    if not compare_all:
        exempt, uncovered = CRP._coverage_fixpoint(universe, covered)
        coverage_line = (
            f"coverage: {len(covered)}/{len(universe)} functions entrance-reachable; "
            f"{len(exempt)} exempt wrappers"
        )
    green = all(r["verdict"] in ("EXACT", "CANONICAL", "SKIP_SHAPE", "INFO") for r in rows)
    return rows, green, uncovered, coverage_line


# ---------------------------------------------------------------------------
# rung 2: the ptoas check (post-optimization dump, byte comparison)
# ---------------------------------------------------------------------------


def ensure_ptoas() -> str:
    """Build/refresh the pinned-ptoas shim; returns the ptoas path."""
    install = pathlib.Path(f"/usr/local/ptoas/{PTOAS_PIN}")
    shim = PTOAS_SHIM_DIR / "ptoas"
    if not shim.is_file():
        if not (install / "bin" / "ptoas").exists():
            raise SystemExit(f"error: pinned ptoas {PTOAS_PIN} not found at {install}")
        PTOAS_SHIM_DIR.mkdir(parents=True, exist_ok=True)
        shim.write_text(
            "#!/bin/bash\n"
            f'PTOAS_ROOT="{install}"\n'
            'PTOAS_PY="${PTOAS_PYTHON:-/usr/local/ptoas/runtimes/cpython-3.11/bin/python3}"\n'
            "unset PYTHONHOME\n"
            'export LD_LIBRARY_PATH="${PTOAS_ROOT}/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"\n'
            'exec "$PTOAS_PY" "${PTOAS_ROOT}/bin/ptoas" "$@"\n'
        )
        shim.chmod(0o755)
    return str(shim)


def _ptoas_dump(ptoas: str, pto: pathlib.Path, dst: pathlib.Path) -> str | None:
    """One ptoas --emit-pto-ir run; the dump text, or None on failure."""
    r = subprocess.run(
        [ptoas, str(pto), "-o", str(dst), *PTOAS_FLAGS],
        capture_output=True, text=True, timeout=600,
    )
    if r.returncode != 0:
        return None
    return dst.read_text()


def ptoas_check(prog_a: Any, prog_b: Any, label: str) -> dict[str, Any]:
    """Compile both programs to .pto, ptoas-dump each kernel, byte-compare.

    Retry discipline: a differing kernel pair is re-run once before the
    DIFFER is reported (deterministic diffs persist; a flake does not).
    """
    from pypto import ir

    ptoas = ensure_ptoas()
    out = pathlib.Path("/tmp/verify_ptoas")
    if out.exists():
        shutil.rmtree(out)
    trees: dict[str, dict[str, bytes]] = {}
    for side, prog in (("a", prog_a), ("b", prog_b)):
        d = out / side
        ir.compile(prog, output_dir=str(d), dump_passes=False, skip_ptoas=True)
        trees[side] = {p.relative_to(d).as_posix(): p for p in d.rglob("*.pto")}

    keys_a, keys_b = set(trees["a"]), set(trees["b"])
    if keys_a != keys_b:
        only = sorted((keys_a ^ keys_b))[:8]
        return {"verdict": "PTOAS_DIFF", "detail": f"unmatched kernels: {only}"}

    same = diff = fail = 0
    first_detail = ""
    t0 = time.time()
    for key in sorted(keys_a):
        dumps: list[str | None] = []
        for side in ("a", "b"):
            dst = out / f"{side}.mlir"
            dumps.append(_ptoas_dump(ptoas, trees[side][key], dst))
        if any(d is None for d in dumps):
            fail += 1
            first_detail = first_detail or f"{key}: ptoas failed"
            continue
        if dumps[0] == dumps[1]:
            same += 1
            continue
        # one retry before believing a diff
        dumps = [  # noqa: RUF059 - reassigned deliberately
            _ptoas_dump(ptoas, trees[side][key], out / f"{side}r.mlir") for side in ("a", "b")
        ]
        if dumps[0] == dumps[1]:
            same += 1
        else:
            diff += 1
            first_detail = first_detail or key
    return {
        "verdict": "PTOAS_SAME" if diff == 0 and fail == 0 else "PTOAS_DIFF",
        "detail": f"{same} same, {diff} diff, {fail} fail"
                  + (f"; first: {first_detail}" if first_detail else ""),
        "seconds": round(time.time() - t0, 1),
        "label": label,
    }


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------


def main() -> int:
    parser = argparse.ArgumentParser(description="DeepSeek v4-pro refactor verification (see module docstring)")
    parser.add_argument("--module", type=str, default=None, help="single module (e.g. moe); compares it as an entrance")
    parser.add_argument("--rung", choices=("1", "2", "auto"), default="auto",
                        help="1: IR check only; 2: ptoas check only; auto (default): 1, then 2 on DIFFER")
    parser.add_argument("--record-golden", choices=("PASS", "FAIL"), default=None,
                        help="record the current baseline hash with this golden verdict")
    args = parser.parse_args()

    if args.record_golden:
        ledger = load_ledger()
        ledger["golden"] = {
            "hash": baseline_hash(),
            "verdict": args.record_golden,
            "when": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }
        save_ledger(ledger)
        print(f"[verify] recorded golden {args.record_golden} for baseline {baseline_hash()[:12]}")
        return 0

    print(f"[verify] baseline={BASELINE_DIR.name}  refactored={CANDIDATE_DIR.name}")
    trusted = freshness_line()

    modules = [args.module] if args.module else module_names()
    compare_all = args.module is not None

    if args.rung == "2":
        # ptoas check needs the programs; build and compare at rung 1 first,
        # then run rung 2 on every entrance case regardless of verdict.
        rows, _, _, _ = ir_check(modules, compare_all)
        differ = [r for r in rows if r.get("prog") is not None]
    else:
        rows, green, uncovered, coverage_line = ir_check(modules, compare_all)
        print(f"{'module':<24} {'case':<5} {'verdict':<12} detail")
        print("-" * 100)
        for r in rows:
            print(f"{r['module']:<24} {r['case']:<5} {r['verdict']:<12} {r.get('detail', '')[:70]}")
        if coverage_line:
            print(coverage_line)
        if uncovered:
            print(f"UNCOVERED (no entrance exercises these kernels): {', '.join(sorted(uncovered))}")
            green = False
        if args.rung == "1" or green:
            _print_total(rows, trusted)
            return 0 if green and not uncovered else 1
        differ = [r for r in rows if r["verdict"] == "DIFFER" and r.get("prog") is not None]
        print(f"\n[verify] {len(differ)} DIFFER case(s) — rung 2 (ptoas post-optimization dump)...")

    any_diff = False
    for r in differ:
        res = ptoas_check(r["prog"], r["prog2"], f"{r['module']}#{r['case']}")
        print(f"[verify] rung2 {res['label']}: {res['verdict']}  ({res['detail']}, {res.get('seconds', '?')}s)")
        if res["verdict"] != "PTOAS_SAME":
            any_diff = True

    if any_diff:
        print(DIFF_GUIDANCE.format(baseline=BASELINE_DIR))
        return 1
    print("[verify] rung 2 absorbed every divergence — GREEN"
          + ("" if trusted else " (conditional: baseline goldens still owed)"))
    return 0


def _print_total(rows: list[dict[str, Any]], trusted: bool) -> None:
    counts: dict[str, int] = {}
    for r in rows:
        counts[r["verdict"]] = counts.get(r["verdict"], 0) + 1
    green = counts.get("EXACT", 0) + counts.get("CANONICAL", 0)
    print(
        f"TOTAL: {sum(counts.values())} cases: green={green} "
        + "(" + ", ".join(f"{k}={v}" for k, v in sorted(counts.items())) + ")"
        + ("" if trusted else "  [conditional: baseline goldens owed]")
    )


if __name__ == "__main__":
    raise SystemExit(main())
