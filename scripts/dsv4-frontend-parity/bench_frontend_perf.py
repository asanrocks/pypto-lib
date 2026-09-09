# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Frontend cost benchmark: tracing vs the AST specializer on ``l3_moe``.

The most complicated entrance both corpora share (moe.py: entry ``l3_moe``
plus the ``gate``/``dispatch``/``combine``/``shared_routed``/``hc_pre``/
``hc_post``/``expert_*`` callee tree). The two frontends pay at different
times, so the breakdown separates them:

* **tracing** (``@pl.jit.host``, eager): the whole program is traced once at
  decoration — corpus import carries it. ``layer_id``/``num_tokens`` are
  runtime ``pl.Scalar`` params, so new scalar values need NO re-trace (the
  traced program is reused; only shapes or baked host values would force a
  rebuild). The measured *re-trace* loop (``pl.jit.host`` over the retained
  kernel) is the cost of such a forced rebuild — the apples-to-apples match
  for one AST specialization.
* **AST specializer** (``@pl.jit_specializer.host``): import is lazy and
  cheap; every specialization rewrites + re-parses the source per call. The
  loop alternates ``layer_id`` (0/1) so every iteration is a genuinely
  distinct specialization — the per-new-value cost the dispatch cache pays
  on a miss.

Phases per side: corpus import; per-build: trace / (bind, contexts, rewrite,
parse); program assembly; then the shared Default pass pipeline once per side
(the once-per-compilation cost that both frontends share from IR onward).

Host only: no NPU, no ptoas (stops before codegen). Run with the pypto
worktree's venv python::

    <pypto-worktree>/.venv/bin/python bench_frontend_perf.py \
        [--iterations 5] [--layer-id 0] [--num-tokens N]
"""

import argparse
import os
import pathlib
import statistics
import sys
import time
import warnings
from typing import Any

warnings.filterwarnings("ignore", category=DeprecationWarning)

SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
LIB_ROOT = SCRIPT_DIR.parents[1]
TRACING_DIR = LIB_ROOT / "models" / "deepseek" / "tracing-v4-pro"
AST_DIR = LIB_ROOT / "models" / "deepseek" / "v4-pro"


def _fmt_row(label: str, samples: list[float], extra: str = "") -> str:
    med = statistics.median(samples) * 1e3
    mn = min(samples) * 1e3
    return f"  {label:<30} median {med:9.1f} ms   min {mn:9.1f} ms   n={len(samples)}  {extra}"


def _purge_corpus_modules() -> None:
    for name, mod in list(sys.modules.items()):
        f = getattr(mod, "__file__", None)
        if name == "config" or (f and (str(TRACING_DIR) in f or str(AST_DIR) in f)):
            del sys.modules[name]
    for p in list(sys.path):
        if p in (str(TRACING_DIR), str(AST_DIR)):
            sys.path.remove(p)


def _program_fns(program: Any) -> list[Any]:
    fns = program.functions
    return list(fns.values()) if isinstance(fns, dict) else list(fns)


def _program_size(program: Any) -> str:
    lines = sum(len(f.as_python().splitlines()) for f in _program_fns(program))
    return f"{len(_program_fns(program))} functions, {lines} printed source lines"


# ---------------------------------------------------------------------------
# tracing side (eager jit: traced once at decoration)
# ---------------------------------------------------------------------------


def bench_tracing(iterations: int) -> dict[str, Any]:
    sys.path.insert(0, str(LIB_ROOT))
    sys.path.insert(0, str(TRACING_DIR))
    os.chdir(TRACING_DIR)

    t0 = time.perf_counter()
    import moe  # must import first: it patches config for --ep, then pulls the siblings

    t_import = time.perf_counter() - t0
    print(f"[tracing] moe.py import (its 6 eager decorations; l3_moe's trace covers "
          f"the whole callee tree): {t_import * 1e3:.1f} ms")

    import pypto.language as pl
    import pypto.language.tracer.decorators.jit as J
    from pypto.pypto_core import ir

    entry = moe.l3_moe
    rec = J._eager_trace_record(entry)
    if rec is None:
        raise RuntimeError("l3_moe has no eager trace record — corpus/decorator drift")

    # runtime-scalar proof: layer_id stays a runtime param; new values never
    # force a re-trace (this is the structural difference vs the AST side).
    runtime_params = [p.name_hint for p in entry.params]
    print(f"[tracing] entry runtime params: {runtime_params}")

    samples = {"trace": [], "program": []}
    program: Any = None
    for _ in range(iterations):
        t = time.perf_counter()
        fn = pl.jit.host(rec.kernel)  # the decoration trace, re-run
        samples["trace"].append(time.perf_counter() - t)

        t = time.perf_counter()
        fn_rec = J._eager_trace_record(fn)
        program = ir.Program([fn, *fn_rec.assembly.functions], fn.name, ir.Span.unknown())
        samples["program"].append(time.perf_counter() - t)

    print(f"[tracing] program: {_program_size(program)}")
    print(_fmt_row("trace l3_moe (forced rebuild)", samples["trace"]))
    print(_fmt_row("program assembly", samples["program"]))
    print(_fmt_row("per-build (sum)", [sum(x) for x in zip(samples["trace"], samples["program"])]))
    return {
        "program": program,
        "per_build": [sum(x) for x in zip(samples["trace"], samples["program"])],
        "t_import": t_import,
    }


# ---------------------------------------------------------------------------
# AST specializer side (lazy: rewrite + parse per specialization)
# ---------------------------------------------------------------------------


def bench_ast(layer_id: int, num_tokens: int, iterations: int) -> dict[str, Any]:
    _purge_corpus_modules()
    sys.path.insert(0, str(LIB_ROOT))
    sys.path.insert(0, str(AST_DIR))
    os.chdir(AST_DIR)

    t0 = time.perf_counter()
    import moe

    t_import = time.perf_counter() - t0
    print(f"[ast] corpus import (lazy decoration, no tracing): {t_import * 1e3:.1f} ms")

    import torch

    import pypto.language as pl
    from golden.spec import ScalarSpec
    from pypto.jit.specializer import Specializer

    # harness prep (dummy tensors from the spec shapes) — not frontend cost
    t0 = time.perf_counter()
    specs = moe.build_tensor_specs(layer_id=layer_id, num_tokens=num_tokens)
    t_specs = time.perf_counter() - t0
    print(f"[ast] harness spec build (excluded from frontend): {t_specs * 1e3:.1f} ms")

    def dummy_for(lid: int) -> list[Any]:
        # scalar specs take the per-iteration value (alternating layer_id
        # makes every specialization genuinely distinct); tensors are reused.
        return [
            lid if (isinstance(s, ScalarSpec) and s.name == "layer_id")
            else s.value.item() if isinstance(s, ScalarSpec)
            else torch.empty(s.shape, dtype=s.dtype)
            for s in specs
        ]

    fn = moe.l3_moe
    samples = {"bind": [], "contexts": [], "rewrite": [], "parse": []}
    program: Any = None
    for i in range(iterations):
        dummy = dummy_for(layer_id + (i % 2))
        t = time.perf_counter()
        _, _, tensor_meta, scalar_values, scalar_dtypes, per_func_dyn = fn._bind_args(dummy, {})
        samples["bind"].append(time.perf_counter() - t)

        t = time.perf_counter()
        contexts = fn._build_contexts(tensor_meta, scalar_values, scalar_dtypes, per_func_dyn)
        samples["contexts"].append(time.perf_counter() - t)

        t = time.perf_counter()
        specializer = Specializer(f"_jit_{fn.__name__}", contexts)
        source = specializer.specialize()
        samples["rewrite"].append(time.perf_counter() - t)

        t = time.perf_counter()
        program = pl.parse(
            source, filename=fn._diagnostic_filename, source_map=specializer.source_map
        )
        samples["parse"].append(time.perf_counter() - t)

    print(f"[ast] specialized source: {len(source.splitlines())} lines, {len(source)} chars")
    print(f"[ast] program: {_program_size(program)}")
    for k in ("bind", "contexts", "rewrite", "parse"):
        print(_fmt_row(k, samples[k]))
    per_build = [sum(samples[k][i] for k in samples) for i in range(iterations)]
    print(_fmt_row("per-specialization (sum)", per_build))
    return {"program": program, "per_build": per_build, "t_import": t_import}


# ---------------------------------------------------------------------------
# shared compiler: the Default pass pipeline
# ---------------------------------------------------------------------------


def bench_passes(prog: Any, label: str, reps: int = 3) -> list[float]:
    import time

    from pypto.backend import BackendType, set_backend_type
    from pypto.ir.pass_manager import OptimizationStrategy, PassManager

    set_backend_type(BackendType.Ascend910B)
    pm = PassManager.get_strategy(OptimizationStrategy.Default)
    out = []
    for _ in range(reps):
        t0 = time.perf_counter()
        pm.run_passes(prog)  # functional: returns the transformed program
        out.append(time.perf_counter() - t0)
    print(_fmt_row(f"Default pipeline [{label}]", out))
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--layer-id", type=int, default=0)
    parser.add_argument("--num-tokens", type=int, default=None, help="default: the corpus T")
    parser.add_argument("--iterations", type=int, default=5)
    parser.add_argument("--skip-passes", action="store_true")
    args = parser.parse_args()

    t0 = time.perf_counter()
    import torch  # noqa: F401

    t_torch = time.perf_counter() - t0
    t0 = time.perf_counter()
    from pypto.pypto_core import ir  # noqa: F401

    t_pypto = time.perf_counter() - t0
    print(f"[env] torch import {t_torch * 1e3:.1f} ms; pypto import {t_pypto * 1e3:.1f} ms (both excluded)\n")

    sys.path.insert(0, str(AST_DIR))
    import config as _cfg_probe  # noqa: F401

    num_tokens = args.num_tokens if args.num_tokens is not None else _cfg_probe.MOE_TOKENS
    _purge_corpus_modules()

    print(f"=== tracing frontend (layer_id={args.layer_id}, num_tokens={num_tokens}, "
          f"{args.iterations} iterations) ===")
    tr = bench_tracing(args.iterations)

    print()
    print("=== AST specializer frontend (layer_id alternates per iteration) ===")
    ast = bench_ast(args.layer_id, num_tokens, args.iterations)

    p_t: list[float] = []
    p_s: list[float] = []
    if not args.skip_passes:
        print()
        print("=== shared compiler: Default pass pipeline (once-per-compilation) ===")
        p_t = bench_passes(tr["program"], "tracing")
        p_s = bench_passes(ast["program"], "ast")

    print()
    print("=== summary (medians) ===")
    t_med = statistics.median(tr["per_build"]) * 1e3
    a_med = statistics.median(ast["per_build"]) * 1e3
    print(f"  one frontend build          : tracing {t_med:9.1f} ms | ast {a_med:9.1f} ms  "
          f"(tracing/ast = {t_med / a_med:.2f}x)")
    print(f"  corpus import               : tracing {tr['t_import'] * 1e3:9.1f} ms | "
          f"ast {ast['t_import'] * 1e3:9.1f} ms")
    print("  new scalar values (per call): tracing     0.0 ms (runtime Scalars, no rebuild) | "
          f"ast {a_med:9.1f} ms (re-specialize + re-parse)")
    if not args.skip_passes:
        pt = statistics.median(p_t) * 1e3
        ps = statistics.median(p_s) * 1e3
        print(f"  Default pass pipeline       : tracing {pt:9.1f} ms | ast {ps:9.1f} ms")
        print(f"  frontend share of compile   : tracing {t_med / (t_med + pt):.0%} | "
              f"ast {a_med / (a_med + ps):.0%}")
        print(f"  total (frontend + passes)   : tracing {t_med + pt:9.1f} ms | ast {a_med + ps:9.1f} ms")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
