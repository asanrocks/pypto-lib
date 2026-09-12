# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# You should refer to the License for details. You should not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT OF MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Pyright strict gate over the model-verify surface (see README.md).

What is checked
===============

``pyright -p pyrightconfig.modelverify.json`` — strict mode over this
script directory (the verification harness itself) and the refactored
corpus (the verified target). The config disables only the mechanical
``reportUnknown*`` family: Unknown types seed at the ``pl.*`` library
surface (facades, dynamic extents, partial stubs), and per-site
annotation labor there is noise, not signal — the same classification
pypto-2's ``report_surface_gaps.py`` applies to its strict scans.

Two DSL-specific classes are collapsed by this wrapper (reported as
``known``, never failures):

* **kernel signatures** — ``reportMissingParameterType`` on parameters of
  traced kernel defs (``@pl.expand`` / ``@pl.jit`` / ``@pl.function`` /
  ``@pl.program``). Kernel parameters are untyped *by language design*:
  typing flows from values, and annotations play no role in expansion
  (``docs/design/03-entrance.md`` §7); where annotations are the IR ABI
  (the jit shims) the corpus already writes them.
* **noqa lines** — a diagnostic on a line carrying a ruff ``# noqa``
  marks a deliberate exception the corpus already documents (e.g. the
  dead-reference specialization hooks moe.py keeps for ``@pl.jit``).

Everything else — missing annotations on host/fixture code, genuine type
errors, unused bindings, latent NameErrors — is checked against a
ratchet baseline (``typing_baseline.txt``): a failure count may never
grow, and fixing entries shrinks the baseline (``--update`` rewrites
it; a shrink without an update is reported so the file stays tight).
New diagnostics of a collapsed class are visible in the counts, so a
class growing without bound still shows up.

Usage::

    python typecheck.py            # check; exit 1 on growth or unknown failures
    python typecheck.py --update   # rewrite the ratchet baseline after a fix

The baseline corpus is excluded: it is the IR-locked reference (edited
only through the mirror protocol), so its typing debt is not actionable.
"""

import ast
import json
import pathlib
import re
import subprocess
import sys
from collections import Counter
from typing import Any

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
CONFIG = REPO_ROOT / "pyrightconfig.modelverify.json"
BASELINE = pathlib.Path(__file__).resolve().parent / "typing_baseline.txt"

KERNEL_DECORATORS = ("expand", "jit", "pl.function", "pl.program")

# rules whose kernel-signature occurrences are by-design (see module docstring)
SIGNATURE_RULES = {"reportMissingParameterType", "reportMissingTypeArgument"}


def _kernel_signatures(path: pathlib.Path) -> list[tuple[int, int]]:
    """(def line, first-body-statement line) spans of traced-kernel defs.

    Only the signature lines — a nested host helper inside a kernel body is
    ordinary code and its missing annotations stay failures.
    """
    try:
        tree = ast.parse(path.read_text())
    except (OSError, SyntaxError):
        return []
    spans = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            dumped = " ".join(ast.dump(d) for d in node.decorator_list)
            if any(tok in dumped for tok in KERNEL_DECORATORS) and node.body:
                spans.append((node.lineno, node.body[0].lineno))
    return spans


def _line_has_noqa(path: pathlib.Path, line: int) -> bool:
    try:
        text = path.read_text().splitlines()[line - 1]
    except (OSError, IndexError):
        return False
    return bool(re.search(r"#\s*noqa", text))


def _load_baseline() -> dict[tuple[str, str], int]:
    """(relpath, rule) -> tolerated count, from typing_baseline.txt."""
    out: dict[tuple[str, str], int] = {}
    if not BASELINE.is_file():
        return out
    for ln in BASELINE.read_text().splitlines():
        ln = ln.strip()
        if not ln or ln.startswith("#"):
            continue
        key, _, count = ln.rpartition(" ")
        rel, _, rule = key.rpartition(":")
        out[(rel.strip(), rule.strip())] = int(count)
    return out


def _write_baseline(counts: dict[tuple[str, str], int]) -> None:
    header = [
        "# The model-verify typing ratchet (see typecheck.py): one entry per",
        "# (file, rule) with its tolerated failure count. Never raise a number",
        "# by hand; fix diagnostics and re-run `typecheck.py --update`.",    ]
    body = [f"{rel}: {rule} {n}" for (rel, rule), n in sorted(counts.items()) if n]
    BASELINE.write_text("\n".join(header + body) + "\n")


def main() -> int:
    update = "--update" in sys.argv[1:]
    proc = subprocess.run(
        ["pyright", "-p", str(CONFIG), "--outputjson"],
        capture_output=True, text=True, check=False,
    )
    if proc.returncode not in (0, 1) or not proc.stdout.strip():
        sys.stderr.write(proc.stderr or proc.stdout or "pyright produced no output\n")
        return 2
    diag: list[dict[str, Any]] = json.loads(proc.stdout)["generalDiagnostics"]

    spans: dict[pathlib.Path, list[tuple[int, int]]] = {}
    failures: list[dict[str, Any]] = []
    known = Counter()
    for d in diag:
        path = pathlib.Path(d["file"])
        line = d["range"]["start"]["line"] + 1  # pyright JSON is 0-based
        if path not in spans:
            spans[path] = _kernel_signatures(path)
        in_signature = any(a <= line <= b for a, b in spans[path])
        if d.get("rule") in SIGNATURE_RULES and in_signature:
            known["kernel signature (untyped by design)"] += 1
            continue
        if _line_has_noqa(path, line):
            known["noqa'd line"] += 1
            continue
        failures.append(d)

    for d in failures:
        rel = pathlib.Path(d["file"]).relative_to(REPO_ROOT)
        print(f"{rel}:{d['range']['start']['line'] + 1}: [{d.get('rule')}] {d['message'].splitlines()[0]}")

    current: dict[tuple[str, str], int] = Counter(
        (str(pathlib.Path(d["file"]).relative_to(REPO_ROOT)), str(d.get("rule"))) for d in failures
    )
    baseline = _load_baseline()
    if update:
        _write_baseline(dict(current))
        print(f"\nbaseline updated: {sum(current.values())} tolerated failure(s) across {len(current)} entries")
        return 0

    grown = {k: (baseline.get(k, 0), n) for k, n in current.items() if n > baseline.get(k, 0)}
    shrunk = {k: (baseline.get(k, 0), n) for k, n in current.items()
              if k in baseline and n < baseline[k]}
    print(f"\n{len(failures)} failure(s) vs baseline {sum(baseline.values())}, {len(diag)} total diagnostic(s)")
    for cls, n in sorted(known.items()):
        print(f"  known (collapsed): {n:5d}  {cls}")
    if shrunk:
        print("  shrunk (run --update to record):")
        for (rel, rule), (old, new) in sorted(shrunk.items()):
            print(f"    {rel}: {rule} {old} -> {new}")
    if grown:
        print("  GROWN (fix or annotate, do not raise the baseline):")
        for (rel, rule), (old, new) in sorted(grown.items()):
            print(f"    {rel}: {rule} {old} -> {new}")
    return 1 if grown else 0


if __name__ == "__main__":
    raise SystemExit(main())
