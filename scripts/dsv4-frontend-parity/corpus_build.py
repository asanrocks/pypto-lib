# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# You should refer to the License for details. You should not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT OF MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE,
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Corpus program-building helpers for the golden path.

Extracted verbatim from the retired ``check_entrance_parity.py`` (2026-09-11,
when the parity ladder was superseded by ``scripts/model-verify/verify.py``):
the golden runner still needs to execute a corpus module's ``__main__`` under
capture and build its tracing program. Refactor *verification* lives in
``scripts/model-verify/``; these helpers exist only to feed device goldens.
"""

import pathlib
import runpy
import sys
from types import SimpleNamespace
from typing import Any


def _run_module_main(module: str, corpus_dir: pathlib.Path) -> dict[str, Any]:
    """Execute <corpus_dir>/<module>.py as __main__ with golden capture on.
    Returns the module namespace (run_path's globals)."""
    saved_argv = sys.argv
    sys.argv = [str(corpus_dir / f"{module}.py")]
    try:
        return runpy.run_path(str(corpus_dir / f"{module}.py"), run_name="__main__")
    finally:
        sys.argv = saved_argv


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
