# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You should not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Breakdown of the tracing corpus's import cost (moe.py, 4.2 s class).

Three views (composable):

* per-decoration timing (default) — ``jit_trace`` is wrapped before
  ``import moe``, so every eager decoration is attributed by kernel name.
* ``--phases`` — real-wall phase timers: ``emit_kernel`` (the stdlib-ast
  instrumentation, one per unique kernel source) and the trace executions
  (``InstrumentedFunction.__call__`` — note nested callee-lane traces make
  the execution sum an overcount; the wall row is authoritative).
* ``--no-span`` — re-run with per-op span capture stubbed
  (``_get_span_or_capture``), isolating the stack-walk + ``Path.resolve``
  cost paid per IR op created.
* ``--cprofile`` — the same import under cProfile, top functions by
  cumulative and by total (self) time.

Host only. Run with the pypto worktree's venv python::

    <pypto-worktree>/.venv/bin/python profile_tracing_import.py [--phases] [--no-span] [--cprofile]
"""

import argparse
import pathlib
import sys
import time
import warnings

warnings.filterwarnings("ignore", category=DeprecationWarning)

SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
LIB_ROOT = SCRIPT_DIR.parents[1]
TRACING_DIR = LIB_ROOT / "models" / "deepseek" / "tracing-v4-pro"

_DECORATIONS: list[dict[str, object]] = []


def _instrument_jit_trace() -> None:
    import pypto.language.tracer.decorators.jit as J

    original = J.jit_trace

    def timed(kernel, **kw):
        t0 = time.perf_counter()
        fn = original(kernel, **kw)
        _DECORATIONS.append(
            {
                "module": kernel.__module__,
                "kernel": kernel.__name__,
                "kind": "eager" if isinstance(fn, J.ir.Function) else "lazy",
                "t": time.perf_counter() - t0,
            }
        )
        return fn

    J.jit_trace = timed


def _instrument_phases() -> None:
    """Real-wall timers around the two heavy tracer internals."""
    import pypto.language.tracer.collector.driver as D

    totals: dict[str, float] = {"emit": 0.0, "exec": 0.0}
    counts: dict[str, int] = {"emit": 0, "exec": 0}

    # driver binds emit_kernel by name at import; patch driver's global.
    orig_emit = D.emit_kernel

    def timed_emit(*a, **kw):
        t0 = time.perf_counter()
        r = orig_emit(*a, **kw)
        totals["emit"] += time.perf_counter() - t0
        counts["emit"] += 1
        return r

    D.emit_kernel = timed_emit

    orig_call = D.InstrumentedFunction.__call__

    def timed_call(self, *a, **kw):
        t0 = time.perf_counter()
        r = orig_call(self, *a, **kw)
        totals["exec"] += time.perf_counter() - t0
        counts["exec"] += 1
        return r

    D.InstrumentedFunction.__call__ = timed_call
    _PHASES.append((totals, counts))


_PHASES: list = []


def _stub_span_capture() -> None:
    """Replace per-op span capture with Span.unknown() everywhere it is
    bound (utils + every op module that imported it by name)."""
    from pypto.ir import utils as U
    from pypto.pypto_core import ir as _ir

    def fast(span=None, frame_offset: int = 1):  # noqa: ARG001
        return span if span is not None else _ir.Span.unknown()

    U._get_span_or_capture = fast
    for m in list(sys.modules.values()):
        if hasattr(m, "_get_span_or_capture"):
            setattr(m, "_get_span_or_capture", fast)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--phases", action="store_true", help="add real-wall phase timers")
    parser.add_argument("--no-span", action="store_true", help="stub per-op span capture")
    parser.add_argument("--cprofile", action="store_true", help="add cProfile attribution")
    args = parser.parse_args()

    sys.path.insert(0, str(LIB_ROOT))
    sys.path.insert(0, str(TRACING_DIR))
    import os

    os.chdir(TRACING_DIR)

    import pypto.language  # noqa: F401 — loads every op module before span stubbing

    if args.no_span:
        _stub_span_capture()

    _instrument_jit_trace()
    if args.phases:
        _instrument_phases()

    prof = None
    if args.cprofile:
        import cProfile

        prof = cProfile.Profile()
        prof.enable()
    t0 = time.perf_counter()
    import moe  # noqa: F401

    t_wall = time.perf_counter() - t0
    if prof is not None:
        prof.disable()

    print(f"[import] total wall (instrumented): {t_wall * 1e3:.1f} ms\n")

    per_module: dict[str, float] = {}
    print("[import] per-decoration jit_trace timing:")
    for d in _DECORATIONS:
        per_module[d["module"]] = per_module.get(d["module"], 0.0) + d["t"]  # type: ignore[arg-type]
        print(f"  {d['module']:<16} {d['kernel']:<22} {d['kind']:<6} {d['t'] * 1e3:8.1f} ms")  # type: ignore[operator]
    traced = sum(d["t"] for d in _DECORATIONS)  # type: ignore[operator]
    print(f"\n[import] sum of decorations: {traced * 1e3:.1f} ms "
          f"({traced / t_wall:.0%} of wall); non-decoration import: {(t_wall - traced) * 1e3:.1f} ms")

    print("\n[import] per-module decoration totals:")
    for m, t in sorted(per_module.items(), key=lambda kv: -kv[1]):
        print(f"  {m:<16} {t * 1e3:8.1f} ms")

    if _PHASES:
        totals, counts = _PHASES[0]
        print(f"\n[phases] emit_kernel (stdlib-ast instrumentation, {counts['emit']} unique kernels): "
              f"{totals['emit'] * 1e3:.1f} ms")
        print(f"[phases] trace executions ({counts['exec']} runs, nested callee-lane runs included — "
              f"sum overcounts): {totals['exec'] * 1e3:.1f} ms")

    if prof is not None:
        import pstats

        stats = pstats.Stats(prof, stream=sys.stdout)
        print("\n[cProfile] top 25 by cumulative time:")
        stats.sort_stats("cumulative").print_stats(25)
        print("\n[cProfile] top 25 by self time:")
        stats.sort_stats("tottime").print_stats(25)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
