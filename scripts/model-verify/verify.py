# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# You should refer to the License for details. You should not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT OF MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE,
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Refactor verification: the refactored corpus vs the baseline corpus.

The model
=========

Two live corpora:

* the **baseline**   — ``tracing-v4-pro``; trusted via on-device golden
  tests; edited only through the mirror protocol;
* the **refactored** — ``refactor-v4-pro``; accumulates source
  improvements, verified here.

A refactor round: edit the refactored corpus, run this script.  The
script traces the entrance megakernels — discovered from the corpus
itself (the ``run_jit(fn=l3_*)`` bindings each module's main declares;
no per-model table) — so one trace per entrance pulls every downstream
callee, builds each side's ``ir.Program``, and compares them level by
level, cheapest first:

RAW    pre-pass structural IR equality per function
       (``ir.assert_structural_equal``, auto-mapping on).
OPT    the same comparison after the Default pass pipeline runs on both
       programs — the real C++ canonicalizer, no Python-side folds.
PTOAS  compile both to ``.pto`` and byte-compare ptoas ``--emit-pto-ir``
       post-optimization dumps per kernel — the backend optimizer is the
       strongest canonicalizer available (it also absorbs codegen naming
       nondeterminism, so a plain byte comparison is sound).
TYPING the strict typing gate over the harness + the refactored corpus
       (``typecheck.py``), run last and corpus-wide — pyright strict with
       the mechanical Unknown* family disabled and kernel args annotated.
       Not a canonicalization rung: it gates the *source*, not the
       generated program, and skips (never fails) when the checker file
       is absent beside this script.

Status: ``PASS@<level>`` at the first IR level that matches; the run is
``GREEN`` when that level is green AND typing passes, ``FAIL@PARITY``
when the IR comparison fails, ``FAIL@TYPING`` when the IR is green but
typing fails.  Both failure kinds run to completion (typing runs after
an IR failure too, for the full picture).
Every level is equally green — the level is diagnostic, not a severity.
The report is per function at each level (RAW/OPT compare same-named
functions; PTOAS compares compiled kernels), with a module rollup of the
differing functions at the end.

On FAIL: the first mismatch locations are printed (function, statement
path, owning module where known).  Then either fix the refactored source,
or — if the change is intended but structurally unabsorbable — mirror it
into the baseline, re-run the baseline goldens until they PASS, and re-run
this script.  Baseline edits and goldens are the user's call, not this
script's.

Self-contained: stdlib + pypto (+ torch, which the corpus itself imports).
No other repository scripts are imported — copy this file anywhere the
corpora and a pypto install exist and it works.  The TYPING level is the
one deliberate exception: it invokes ``typecheck.py`` from its own
directory and reports *skipped* when that checker is absent.

Usage (the pypto worktree's venv python; any same-shaped corpus pair —
e.g. v4-flash — works via --baseline/--refactored):

    python verify.py                 # all entrances
    python verify.py moe             # the entrance(s) covering `moe`'s kernels
    python verify.py decode_fwd      # one entrance, by name
    python verify.py --baseline <dir> --refactored <dir>   # another model

Environment: PTOAS_ROOT may point at a ptoas install (default: the pinned
/usr/local/ptoas/0.54 via a /tmp shim; ptoas 0.61 breaks this branch's
codegen regardless of corpus).
"""

import argparse
import importlib
import pathlib
import shutil
import subprocess
import sys
import tempfile
import warnings
from typing import Any

warnings.filterwarnings("ignore", category=DeprecationWarning)

SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
LIB_ROOT = SCRIPT_DIR.parents[1]
MODEL_ROOT = LIB_ROOT / "models" / "deepseek"
BASELINE_DIR = MODEL_ROOT / "tracing-v4-pro"
REFACTORED_DIR = MODEL_ROOT / "refactor-v4-pro"

# Entrance megakernels are DISCOVERED from the corpus, not hardcoded: a
# module's main() declares its entrances through the ``run_jit(fn=l3_*)``
# bindings (the ``l3_`` prefix is the corpus's megakernel convention; leaf
# tests pass non-l3 kernels and are not entrances).  One eager trace per
# entrance pulls its whole downstream callee closure.
#
# moe.py parses sys.argv at import (EP world size); the EP-sensitive family
# must re-import fresh before each entrance so config mutation compounds
# exactly once per entrance, never across entrances.
# moe_ring joins the family: it binds moe's derived constants at import, so a
# cached moe_ring would hand later entrances the previous moe round's values.
_EP_FAMILY = ("config", "moe", "moe_ring", "gate", "expert_routed", "expert_shared")

_SKIP_FILES = {"verify_parity.py", "config.py", "decode_metadata.py"}

PTOAS_FLAGS = ("--enable-insert-sync", "--pto-level=level3", "--emit-pto-ir")

FAIL_GUIDANCE = """
next steps:
  - real regression?        fix the refactored source, re-run.
  - intended but structural?  mirror the change into the baseline, re-run
    the baseline goldens until PASS, then re-run this script — the corpora
    must return to lockstep.  (Baseline edits are the user's call.)
"""

TYPING_GUIDANCE = """
next steps (TYPING):
  - the typing gate covers the harness + the refactored corpus; failures
    are per (file, rule) in the report above.
  - fix the diagnostics (or suppress a common DSL limitation with an
    inline `# noqa` stating the reason), then re-run.  The ratchet
    baseline (typing_baseline.txt) may only shrink; `typecheck.py
    --update` rewrites it after a fix.
"""


def discover_entrances(corpus_dir: pathlib.Path) -> dict[str, list[str]]:
    """module -> its entrance megakernels, from the corpus's own declaration.

    Scans each module's source for ``fn =`` bindings naming ``l3_*`` tokens
    (comments stripped) — the same bindings its ``run_jit`` calls use.
    Indirect bindings (``host_fn = l3_x`` then ``fn=host_fn``) resolve
    through one assignment level; a module with no such binding has only
    leaf tests, no entrance.
    """
    import re

    out: dict[str, list[str]] = {}
    for p in sorted(corpus_dir.glob("*.py")):
        if p.name in _SKIP_FILES:
            continue
        lines = [re.sub(r"#.*$", "", ln) for ln in p.read_text().splitlines()]
        # one level of indirection: name -> the l3_* it aliases
        aliases: dict[str, str] = {}
        for ln in lines:
            m = re.match(r"\s*(\w+)\s*=\s*(l3_\w+)\b", ln)
            if m and m.group(1) != m.group(2):
                aliases[m.group(1)] = m.group(2)
        fns: set[str] = set()
        for ln in lines:
            if re.search(r"\bfn\s*=", ln) and "golden_fn" not in ln:
                fns |= set(re.findall(r"\bl3_\w+\b", ln))
                m = re.search(r"\bfn\s*=\s*(\w+)\b", ln)
                if m and m.group(1) in aliases:
                    fns.add(aliases[m.group(1)])
        if fns:
            out[p.stem] = sorted(fns)
    return out


def entrances_for(module: str, disc: dict[str, list[str]]) -> list[tuple[str, str]]:
    """The (module, fn) entrance pairs whose trace covers `module`'s kernels."""
    if module in disc:
        return [(module, f) for f in disc[module]]
    if "mtp" in module:
        mods = [m for m in disc if "mtp" in m]
    elif module.startswith("decode"):
        mods = [m for m in disc if m.startswith("decode")]
    elif module.startswith("prefill") or "lm_head" in module:
        mods = [m for m in disc if m.startswith("prefill") or "lm_head" in m]
    else:  # shared leaf (moe, gate, expert_*, hc_*, rmsnorm, ...) — fwd drivers
        mods = [m for m in disc if m in ("decode_fwd", "prefill_fwd")]
    return [(m, f) for m in mods for f in disc.get(m, [])]


# ---------------------------------------------------------------------------
# tracing one side
# ---------------------------------------------------------------------------


def _purge(corpus_dir: pathlib.Path) -> None:
    """Drop every module loaded from corpus_dir (and the shared `config`)."""
    d = str(corpus_dir)
    for name, mod in list(sys.modules.items()):
        f = getattr(mod, "__file__", None)
        if name == "config" or (f and d in str(f)):
            del sys.modules[name]
    sys.path[:] = [p for p in sys.path if p != d]


def build_side(corpus_dir: pathlib.Path, pairs: list[tuple[str, str]]) -> tuple[dict[str, Any], dict[str, str]]:
    """Trace every entrance from corpus_dir.  ``pairs`` are (module, fn)
    names.  Returns ({fn: Program}, {function name: owning module stem})."""
    import pypto.language.tracer.decorators.jit as J
    from pypto.pypto_core import ir

    # LIB_ROOT: the corpus modules import the repo-root `golden` package
    # (`from golden import run_jit`) at module level.
    sys.path.insert(0, str(corpus_dir))
    sys.path.insert(0, str(LIB_ROOT))
    progs: dict[str, Any] = {}
    for m, fn_name in pairs:
        for name in _EP_FAMILY:
            sys.modules.pop(name, None)
        sys.argv = [str(corpus_dir / f"{m}.py")]  # moe reads argv at import
        mod = importlib.import_module(m)
        entry = getattr(mod, fn_name)
        if not isinstance(entry, ir.Function):
            raise SystemExit(
                f"error: {corpus_dir.name}/{m}.py {fn_name} is not an eagerly traced "
                f"ir.Function (got {type(entry).__name__}) — lazy entrances are not wired up"
            )
        record = J._eager_trace_record(entry)
        if record is None:
            raise SystemExit(f"error: {fn_name} has no jit eager-trace record")
        progs[fn_name] = ir.Program([entry, *record.assembly.functions], entry.name, ir.Span.unknown())

    owners: dict[str, str] = {}
    for f in progs.values():
        for fn in _fn_map(f).values():
            # the function's span names its defining file — exact attribution
            fname = getattr(fn.span, "filename", None)
            if fname:
                owners[fn.name] = pathlib.Path(fname).stem
    _purge(corpus_dir)
    return progs, owners


# ---------------------------------------------------------------------------
# the levels
# ---------------------------------------------------------------------------


def _fn_map(prog: Any) -> dict[str, Any]:
    from pypto.pypto_core import ir

    fns: dict[str, ir.Function] | list[ir.Function] | Any = prog.functions
    return {f.name: f for f in (fns.values() if isinstance(fns, dict) else fns)}


def _compare_ir(prog_a: Any, prog_b: Any, owners: dict[str, str]) -> tuple[bool, str, list[str]]:
    """Per-function structural equality.  Returns (all_match, summary,
    per-function detail lines).  A function only in one corpus's program is
    boundary structure (a standalone callee on one side, inlined on the
    other) — reported under `set:`, resolved (or not) by the next level."""
    from pypto.pypto_core import ir

    a, b = _fn_map(prog_a), _fn_map(prog_b)
    lines: list[str] = []
    if set(a) != set(b):
        bo = sorted(set(a) - set(b))
        ro = sorted(set(b) - set(a))
        lines.append(f"set: baseline-only={_trunc(bo)}  refactored-only={_trunc(ro)}")
    diffs = 0
    for name in sorted(set(a) & set(b)):
        try:
            ir.assert_structural_equal(a[name], b[name], enable_auto_mapping=True)
        except ValueError as e:
            diffs += 1
            lines.append(f"{name} ({owners.get(name, '?')}.py): {str(e).splitlines()[0][:110]}")
    common = len(set(a) & set(b))
    summary = f"{common - diffs}/{len(set(a) | set(b))} functions match"
    return not lines, summary, lines


def _trunc(names: list[str], n: int = 6) -> str:
    return "[" + ", ".join(names[:n]) + (f", ...+{len(names) - n}" if len(names) > n else "") + "]"


def compare_raw(prog_a: Any, prog_b: Any, owners: dict[str, str]) -> tuple[bool, str, list[str]]:
    return _compare_ir(prog_a, prog_b, owners)


def compare_opt(prog_a: Any, prog_b: Any, owners: dict[str, str]) -> tuple[bool, str, list[str]]:
    from pypto.backend import BackendType, set_backend_type
    from pypto.ir.pass_manager import OptimizationStrategy, PassManager

    set_backend_type(BackendType.Ascend910B)
    pm = PassManager.get_strategy(OptimizationStrategy.Default)
    return _compare_ir(pm.run_passes(prog_a), pm.run_passes(prog_b), owners)


def _ptoas_bin() -> str:
    root = None
    if "PTOAS_ROOT" in __import__("os").environ:
        root = pathlib.Path(__import__("os").environ["PTOAS_ROOT"])
    else:
        install = pathlib.Path("/usr/local/ptoas/0.54")
        if (install / "bin" / "ptoas").exists():
            shim_dir = pathlib.Path("/tmp/ptoas-0.54")
            shim = shim_dir / "ptoas"
            if not shim.is_file():  # 0.54's root `ptoas` is a package dir; wrap bin/ptoas
                shim_dir.mkdir(parents=True, exist_ok=True)
                shim.write_text(
                    "#!/bin/bash\n"
                    f'PTOAS_ROOT="{install}"\n'
                    'PTOAS_PY="${PTOAS_PYTHON:-/usr/local/ptoas/runtimes/cpython-3.11/bin/python3}"\n'
                    "unset PYTHONHOME\n"
                    'export LD_LIBRARY_PATH="${PTOAS_ROOT}/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"\n'
                    'exec "$PTOAS_PY" "${PTOAS_ROOT}/bin/ptoas" "$@"\n'
                )
                shim.chmod(0o755)
            root = shim_dir
    if root is not None:
        return str(root / "ptoas")
    found = shutil.which("ptoas")
    if found:
        return found
    raise SystemExit("error: no ptoas found (set PTOAS_ROOT or install /usr/local/ptoas/0.54)")


def _ptoas_run(ptoas: str, pto: pathlib.Path, out: pathlib.Path, tag: str) -> tuple[str | None, str]:
    """One ptoas run; (dump text | None, normalized stderr)."""
    r = subprocess.run([ptoas, str(pto), "-o", str(out / f"{tag}.out"), *PTOAS_FLAGS],
                       capture_output=True, text=True, timeout=600)
    if r.returncode != 0:
        return None, r.stderr.replace(str(out), "")
    return (out / f"{tag}.out").read_text(), ""


def compare_ptoas(prog_a: Any, prog_b: Any) -> tuple[bool, str]:
    """Byte-compare ptoas post-optimization dumps per matched kernel.

    A kernel that fails to assemble on BOTH sides is *skipped*: it carries
    no comparison evidence (the traced lane has known unassemblable kernel
    classes), but its failure is not divergence either.  Any skip blocks a
    PASS — equality of the differing region cannot be proven without it.
    A kernel failing on one side only is a genuine difference.
    """
    from pypto import ir

    ptoas = _ptoas_bin()
    out = pathlib.Path(tempfile.mkdtemp(prefix="verify_ptoas_"))
    trees: dict[str, dict[str, pathlib.Path]] = {}
    for side, prog in (("a", prog_a), ("b", prog_b)):
        d = out / side
        ir.compile(prog, output_dir=str(d), dump_passes=False, skip_ptoas=True)
        trees[side] = {p.relative_to(d).as_posix(): p for p in d.rglob("*.pto")}

    if set(trees["a"]) != set(trees["b"]):
        only = sorted(set(trees["a"]) ^ set(trees["b"]))[:8]
        return False, f"unmatched compiled kernels: {only}"

    same = diff = skipped = 0
    first_diff = first_skip = ""
    for key in sorted(trees["a"]):
        dump_a, _ = _ptoas_run(ptoas, trees["a"][key], out, "a")
        dump_b, _ = _ptoas_run(ptoas, trees["b"][key], out, "b")
        if dump_a is None and dump_b is None:
            skipped += 1
            first_skip = first_skip or key
        elif dump_a is None or dump_b is None:
            diff += 1
            first_diff = first_diff or f"{key} (one side fails to assemble)"
        elif dump_a == dump_b:
            same += 1
        else:  # one retry — deterministic diffs persist, flakes do not
            dump_a, _ = _ptoas_run(ptoas, trees["a"][key], out, "ar")
            dump_b, _ = _ptoas_run(ptoas, trees["b"][key], out, "br")
            if dump_a == dump_b:
                same += 1
            else:
                diff += 1
                first_diff = first_diff or key
    shutil.rmtree(out, ignore_errors=True)
    detail = (f"{same} kernels same, {diff} diff, {skipped} skipped(fail both sides)"
              + (f"; first diff: {first_diff}" if first_diff else "")
              + (f"; first skip: {first_skip}" if first_skip else ""))
    ok = diff == 0 and skipped == 0
    return ok, detail


# ---------------------------------------------------------------------------
# the typing level
# ---------------------------------------------------------------------------


def check_typing() -> tuple[bool, str, list[str]]:
    """The strict typing gate, as the ladder's last level.

    Runs ``typecheck.py`` (this directory) in a subprocess — verify.py
    stays import-free of it, so a copy without the checker reports
    *skipped*, never FAIL.  Returns (ok, summary, detail lines); the
    detail lines are typecheck's own per-diagnostic output.
    """
    tc = SCRIPT_DIR / "typecheck.py"
    if not tc.is_file():
        return True, "skipped (no typecheck.py next to verify.py)", []
    r = subprocess.run([sys.executable, str(tc)], capture_output=True, text=True, check=False)
    lines = [ln for ln in r.stdout.splitlines() if ln.strip()]
    summary = next((ln for ln in lines if "failure(s)" in ln), lines[-1] if lines else "no output")
    return r.returncode == 0, summary, lines


# ---------------------------------------------------------------------------
# the ladder
# ---------------------------------------------------------------------------


def ladder(prog_a: Any, prog_b: Any, owners: dict[str, str]) -> tuple[str, list[str], list[str]]:
    """PASS@level at the first matching level.

    Returns (status, report lines, differing functions) — the report lines
    enumerate every level's per-function results, the differing functions
    (name, owner module) come from the deepest level that ran and feed the
    module rollup.
    """
    report: list[str] = []
    ok, summary, lines = compare_raw(prog_a, prog_b, owners)
    report.append(f"RAW    {summary}")
    if ok:
        return "PASS@RAW", report, []
    report += [f"       {l}" for l in lines[:10]]
    if len(lines) > 10:
        report.append(f"       ... +{len(lines) - 10} more")
    diff_fns = [l.split(" (")[0] for l in lines if not l.startswith("set:")]

    try:
        ok, summary, lines = compare_opt(prog_a, prog_b, owners)
    except Exception as e:  # noqa: BLE001 - report, don't crash the run
        ok, summary, lines = False, f"opt pipeline error: {type(e).__name__}: {e}"[:120], []
    report.append(f"OPT    {summary}")
    if ok:
        return "PASS@OPT", report, diff_fns
    report += [f"       {l}" for l in lines[:10]]
    if len(lines) > 10:
        report.append(f"       ... +{len(lines) - 10} more")
    if lines:
        diff_fns = [l.split(" (")[0] for l in lines if not l.startswith("set:")]

    try:
        ok, summary = compare_ptoas(prog_a, prog_b)
    except Exception as e:  # noqa: BLE001 - report, don't crash the run
        ok, summary = False, f"ptoas error: {type(e).__name__}: {e}"[:120]
    report.append(f"PTOAS  {summary}")
    if ok:
        return "PASS@PTOAS", report, diff_fns
    return "FAIL@PARITY", report, diff_fns


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Verify the refactored corpus against the baseline (see module docstring)")
    parser.add_argument("modules", nargs="*", help="corpus module(s) to focus on; empty = all entrances")
    parser.add_argument("--baseline", type=pathlib.Path, default=BASELINE_DIR)
    parser.add_argument("--refactored", type=pathlib.Path, default=REFACTORED_DIR)
    args = parser.parse_args()

    for m in args.modules:
        if not (args.baseline / f"{m}.py").exists():
            raise SystemExit(f"error: no module {m}.py in {args.baseline}")
    disc = discover_entrances(args.baseline)
    if not disc:
        raise SystemExit(f"error: no entrances discovered in {args.baseline}")
    if args.modules:
        pairs = sorted({p for m in args.modules for p in entrances_for(m, disc)})
    else:
        pairs = sorted((m, f) for m, fns in disc.items() for f in fns)

    print(f"[verify] baseline={args.baseline.name}  refactored={args.refactored.name}")
    print(f"[verify] entrances: {', '.join(f for _, f in pairs)}")

    base_progs, owners = build_side(args.baseline, pairs)
    ref_progs, owners2 = build_side(args.refactored, pairs)
    owners.update(owners2)

    failed = False
    statuses: list[str] = []
    all_diff_fns: dict[str, str] = {}  # function -> owning module
    for fn_name in (f for _, f in pairs):
        status, report, diff_fns = ladder(base_progs[fn_name], ref_progs[fn_name], owners)
        statuses.append(status)
        print(f"\n{fn_name}  =>  {status}")
        for line in report:
            print(f"  {line}")
        if status == "FAIL@PARITY":
            failed = True
        for name in diff_fns:
            all_diff_fns.setdefault(name, owners.get(name, "?"))

    print("\n" + "=" * 72)
    counts: dict[str, int] = {}
    for s in statuses:
        counts[s] = counts.get(s, 0) + 1
    print("entrances: " + ", ".join(f"{k}={v}" for k, v in sorted(counts.items())))
    if all_diff_fns:
        by_mod: dict[str, list[str]] = {}
        for name, mod in all_diff_fns.items():
            by_mod.setdefault(mod, []).append(name)
        print("functions differing (deepest level):")
        for mod in sorted(by_mod):
            print(f"  {mod}.py: {', '.join(sorted(by_mod[mod]))}")

    # TYPING runs last and corpus-wide — the source gate after the IR gate.
    typing_ok, typing_summary, typing_detail = check_typing()
    print(f"\nTYPING  {typing_summary}")
    if not typing_ok:
        for line in typing_detail:
            if line != typing_summary:
                print(f"        {line}")

    if failed:
        print(FAIL_GUIDANCE)
        print("[verify] FAIL@PARITY")
        return 1
    if not typing_ok:
        print(TYPING_GUIDANCE)
        print("[verify] FAIL@TYPING")
        return 1
    print("[verify] GREEN")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
