# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You should not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""DeepSeek v4-pro frontend-parity probes (2026-09 session).

Reference scripts for the tracing-frontend value-specialization
investigation on ``models/deepseek/v4-pro``. They run against the pypto
worktree under frontend migration (the one whose ``@pl.jit`` collects
through tracing) using **its** venv python:

```
PTOAS_ROOT=<dir-with-executable-ptoas-0.54> \
  <pypto-worktree>/.venv/bin/python <script>.py
```

``PTOAS_ROOT`` must point at a directory containing an *executable*
``ptoas``. In 0.54+ the release root's ``ptoas`` is a package dir, not a
binary — wrap ``<root>/bin/ptoas`` with the shell pattern of
``/usr/local/bin/ptoas`` (exec the pinned runtime python on the bin
launcher with ``LD_LIBRARY_PATH=<root>/lib``). The box default ptoas may be
ahead of the branch pin; the tcvt/tgather tightenings (0.57/0.58+) fail this
branch's codegen regardless of frontend.

## What each script shows

| Script | Finding |
| --- | --- |
| ``probe_value_specialization.py`` | A/B/C probes: eager keeps both branches (staged compare on the runtime arg); lazy+baked prunes; a lazy caller cannot push values into an eager callee (body froze at decoration). |
| ``probe_fold_mechanics.py`` | Where folding happens: the parser does not fold compares — the Default pass pipeline folds constant conditions; the tracer folds host predicates at trace time (``eval_if``'s host path); nothing folds a genuine runtime argument. |
| ``probe_cast_hostness.py`` | Host-ness is fragile: ``pl.cast`` returns a staged ``Scalar`` even for constants and ``Scalar.__bool__`` always raises — a host value that passes through one staged op loses trace-time folding (pass-time const folding still cleans it). |
| ``probe_callee_lane_baking.py`` | The callee lane *does* propagate host values (the callee folds), but the detached ``ir.Call`` fails on arg count — the one missing mechanism for per-call specialization. |
| ``repro_corpus_end_to_end.py`` | Corpus sweep (38/38 import), the real staged branch in ``gate``, and the end-to-end ``l3_moe`` compile (green under an accepted ptoas; the installed-newer ptoas failure is toolchain skew, not tracing). |
| ``repro_fork_per_call.py`` | The fork experiment: bare-param scalars + three in-process callee-lane patches make values flow through the whole tree — ``route_sort`` pruned, compile green. This is the experiment ``models/deepseek/tracing-v4-pro`` + ``verify_parity.py`` formalize. |
| ``golden_tracing.py`` | **On-device golden run** (2026-09: PASS, layer_id=0/T=8/EP=2, 2 cards): builds the tracing program per call, drops the baked-scalar specs, compiles under ptoas 0.54, dispatches, validates ``x_next`` vs the torch golden. Self-sufficient bootstrap: ptoas-0.54 shim, worktree runtime on sys.path (never ``pip install ./runtime`` — the installed copy network-clones pto-isa into site-packages at dispatch time and hangs in a task), pto-isa seeded from the local sibling at the pin. |
| ``run_golden_tracing.sh`` | One-command reproduction of the golden run: host compile-only smoke, then the 2-card device run via task-submit. Passthrough args after ``--`` (e.g. ``-- --layer-id 1``); ``--compile-only`` stops after stage 1. |
| ``INVESTIGATION-postpass-nondeterminism.md`` | Post-pass parity flakiness: root-caused to two C++ pointer-keyed ``unordered_set`` iteration walks (InlineFunctions name suffixes; OutlineIncoreScopes result-tuple order) — per-process ASLR order, self-consistent programs, numerically irrelevant. Also the residual classification of the 8 post-pass DIFFERs. |

## The three frontend gaps the fork experiment surfaced

1. **Baked-arg filtering** — the callee lane bakes a host scalar into the
   callee's trace (the param vanishes) but still passes it at the
   ``ir.Call``.
2. **``device=``/``attrs=`` kwargs** — a lazy callee rejects them; the
   Marker accepts them (``l3_moe -> moe_test(device=r)``).
3. **Program assembly registration** — callee-lane traces reference
   module-global ``ir.Function`` callees without registering them
   (``OrchestrationReferencesResolved`` fails at codegen verification).

Known residual divergences vs the AST-era specializer (by design of the
minimal fork): the specializer keeps baked scalars as (dead) signature
params, and ``shared_routed`` (a ``pl.spmd_submit`` callee kept eager) does
not get its ``num_tokens`` baked. The live per-function comparison lives
in ``models/deepseek/tracing-v4-pro/verify_parity.py`` — as of 2026-09 it
additionally surfaced a genuine tracer gap: the FOR-form ``pl.spmd`` drops
``allow_early_resolve`` (the with-form preserves it; the corpus declares
it).
