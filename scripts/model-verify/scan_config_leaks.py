# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# You should refer to the License for details. You should not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT OF MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Config-leak scanner: traced kernel bodies must read only their contract.

A kernel block (``@pl.expand`` / ``@pl.jit`` / ``@pl.function``) in a corpus
module is *self-contained* when its body references no module-level value
except its own parameters, body locals, and the sanctioned exceptions below.
This script AST-scans every traced kernel and reports violations — the
captures a refactor round is supposed to eliminate (module constants,
config imports, geometry derivations used directly in the body).

Sanctioned exceptions (reported separately as ``notes``, never failures):

* **callee references** — imported leaf shims/kernels the block composes
  (``hc_pre``, ``*_shim``); composition, not config.
* **``pl.dynamic`` extent symbols** — the annotation ABI's shared-by-name
  vocabulary (``PREFILL_TOKENS_DYN``); ``bind_dynamic`` pairs param axes
  with them by design.
* fixture surfaces — ``*_test`` wrappers, ``golden_*`` references, spec
  builders and ``main()`` are not kernels and are skipped entirely.

Usage:

    python scan_config_leaks.py [corpus_dir]

Exit code 1 if any kernel body leaks a module binder.  Run it on the
refactored corpus before every commit of a refactor round; the baseline
corpus predates the sweep and is not expected to pass.
"""

import ast
import pathlib
import sys

# shared support modules (not model kernels) and the frozen config surface
SKIP_FILES = {
    "config.py",
    "verify_parity.py",
    "decode_metadata.py",
    "rank_dispatch.py",
    "moe_ring.py",  # the MoE window ABI itself — its geometry is moe's, not a block contract
    "rope_tables.py",
    "tensor_pack.py",
    "packs.py",
    "layering.py",
    "scan_config_leaks.py",
}

DEFAULT_CORPUS = pathlib.Path(__file__).resolve().parents[2] / "models" / "deepseek" / "refactor-v4-pro"


def module_binders(tree: ast.Module) -> tuple[dict[str, int], dict[str, int]]:
    """(value binders, callee binders) — name -> def line.

    Value binders are module-level assigns and UPPERCASE imports (the
    corpus convention for constants; the annotation surface shares them
    freely between sibling modules). Callee binders are module-local
    defs/classes and lowercase imports (leaf kernels, shims, packs).
    """
    values: dict[str, int] = {}
    callees: dict[str, int] = {}
    for n in tree.body:
        if isinstance(n, ast.Assign):
            for t in n.targets:
                if isinstance(t, ast.Name):
                    values[t.id] = n.lineno
        elif isinstance(n, (ast.Import, ast.ImportFrom)):
            for a in n.names:
                name = a.asname or a.name.split(".")[0]
                if name.isupper():
                    values[name] = n.lineno
                else:
                    callees[name] = n.lineno
        elif isinstance(n, (ast.FunctionDef, ast.ClassDef)):
            callees[n.name] = n.lineno
    return values, callees


def is_kernel(fn: ast.FunctionDef) -> bool:
    if "_test" in fn.name or fn.name.startswith(("golden_", "gen_", "build_", "main")):
        return False
    return any(
        (isinstance(d, ast.Attribute) and d.attr in ("expand", "jit", "function"))
        or (isinstance(d, ast.Name) and d.id == "function")
        for d in fn.decorator_list
    )


def scan(corpus: pathlib.Path) -> int:
    leaks = 0
    for p in sorted(corpus.glob("*.py")):
        if p.name in SKIP_FILES:
            continue
        tree = ast.parse(p.read_text())
        values, _callees = module_binders(tree)
        for fn in [n for n in tree.body if isinstance(n, ast.FunctionDef) and is_kernel(n)]:
            params = {a.arg for a in fn.args.args} | {a.arg for a in fn.args.kwonlyargs}
            mod = ast.Module(body=fn.body, type_ignores=[])
            stores = {n.id for n in ast.walk(mod) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)}
            hits: dict[str, set[int]] = {}
            for n in ast.walk(mod):
                if not (isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)):
                    continue
                name = n.id
                if name not in values or name in params or name in stores:
                    continue
                if name in ("pl", "pld", "torch", "math"):
                    continue  # language namespaces
                if name.endswith("_DYN") or "_DYN_" in name:
                    continue  # pl.dynamic extent-symbol vocabulary
                hits.setdefault(name, set()).add(n.lineno)
            if hits:
                leaks += sum(len(v) for v in hits.values())
                print(f"{p.name} :: {fn.name}")
                for name, lines in sorted(hits.items(), key=lambda x: min(x[1])):
                    print(f"    {name}  (lines {sorted(lines)})")
    return leaks


def scan_cross_regime(corpus: pathlib.Path) -> tuple[int, int]:
    """Cross-regime capacity maxes: `X = max(<decode>, <prefill>)`.

    A staging capacity stated as max(decode T, prefill T) is the retired
    disease (every regime inherits the larger one's buffers — see the
    corpus README's staging-capacity rule). A cross-regime max read by a
    traced kernel body is a failure; one read only by fixture surfaces
    (a leaf test that runs both regimes through one kernel) is a note.
    """
    failures = notes = 0
    for p in sorted(corpus.glob("*.py")):
        if p.name in SKIP_FILES:
            continue
        tree = ast.parse(p.read_text())
        maxes: dict[str, int] = {}
        for n in tree.body:
            if not (isinstance(n, ast.Assign) and isinstance(n.value, ast.Call)
                    and isinstance(n.value.func, ast.Name) and n.value.func.id == "max"):
                continue
            names = {x.id for x in ast.walk(n.value) if isinstance(x, ast.Name)}
            if any(n_.startswith("DECODE") for n_ in names) and any(n_.startswith("PREFILL") for n_ in names):
                for t in n.targets:
                    if isinstance(t, ast.Name):
                        maxes[t.id] = n.lineno
        if not maxes:
            continue
        kernel_reads: set[str] = set()
        fixture_reads: set[str] = set()
        module_reads: set[str] = set()
        fn_spans = [(n.lineno, n.end_lineno) for n in tree.body
                   if isinstance(n, ast.FunctionDef) and n.end_lineno is not None]
        for fn in [n for n in tree.body if isinstance(n, ast.FunctionDef)]:
            # body only — annotation reads are ABI documentation, not body reads
            # (same rule as the module-binder scan above)
            reads = {x.id for x in ast.walk(ast.Module(body=fn.body, type_ignores=[]))
                     if isinstance(x, ast.Name) and isinstance(x.ctx, ast.Load) and x.id in maxes}
            if is_kernel(fn):
                kernel_reads |= reads
            else:
                fixture_reads |= reads
        for n in ast.walk(tree):
            if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load) and n.id in maxes:
                if not any(a <= n.lineno <= b for a, b in fn_spans):
                    module_reads.add(n.id)
        for name, line in sorted(maxes.items()):
            if name in kernel_reads:
                failures += 1
                print(f"{p.name} :: {name} (line {line}) is a cross-regime max read by a kernel body "
                      f"— state the caller's staging policy explicitly instead")
            elif name in module_reads:
                notes += 1
                print(f"note: {p.name} :: {name} (line {line}) is a cross-regime max, module-level policy "
                      f"(a block's single Staging instantiation / driver window sizing)")
            elif name in fixture_reads:
                notes += 1
                print(f"note: {p.name} :: {name} (line {line}) is a cross-regime max, fixture/driver-only "
                      f"(leaf tests running both regimes, host-driver window allocs)")
            else:
                notes += 1
                print(f"note: {p.name} :: {name} (line {line}) is a cross-regime max, unreferenced — dead")
    return failures, notes


def main() -> int:
    corpus = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_CORPUS
    if not corpus.is_dir():
        raise SystemExit(f"error: no corpus directory at {corpus}")
    n = scan(corpus)
    failures, _notes = scan_cross_regime(corpus)
    n += failures
    if n:
        print(f"\n{n} module-binder read(s) / cross-regime max(es) in traced kernels — promote to contract knobs")
        return 1
    print("clean: every traced kernel body reads only its contract")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
