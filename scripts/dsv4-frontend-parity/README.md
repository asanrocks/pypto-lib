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

## The two-tier verification strategy (2026-09)

An entrance whose post-pass IR is structurally equivalent to its AST-corpus
counterpart inherits that corpus's device validation (the daily CI sweeps
every v4-pro entrance) — both frontends share one compiler from IR onward.
Device golden runs are owed exactly where the IR differs.

``check_entrance_parity.py`` computes that split per entrance module. Results
are pinned in ``entrance_parity_manifest.json`` (rerunning skips pinned
modules unless ``--refresh``): the live check is expensive — both frontends
are built per module, run through the Default pipeline, and structurally
compared — and the pass pipeline is per-process nondeterministic (see the
investigation notes), so DIFFER verdicts are absorbed from fresh retries
(a flake only ever *adds* diffs). ``--timeout`` bounds each module; a timeout
pins ``TIMEOUT`` and stays on the device backlog.

First pinning (2026-09-08, 39 cases / 36 modules):

- **15 EQUAL — trusted** (decode_compressor_ratio128, decode_sparse_attn
  and its hca/swa variants, expert_routed, expert_shared, hc_post, hc_pre,
  mtp_projection, qkv_proj_rope, rmsnorm).
- **18 DIFFER — device-test backlog**: the known baked-scalar class
  (``gate``, ``moe`` — moe already device-PASSed via ``golden_tracing.py``),
  an untriaged ``params[0]`` cluster (decode_attention_csa/hca/swa, hc_head),
  function-set mismatches on the L3 entrances (decode_fwd, decode_layer,
  decode_mtp), and prefill compressor/indexer/sparse-attn diffs.
- **6 BUILD_ERROR — backlog, needs triage**: prefill-scale
  ``ConvertToSSA`` verification failure inside the pass pipeline (side not
  yet isolated).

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
| ``HANDOFF-deepseek-enabling.md`` | Session handoff (2026-09-08): the per-call variant lane landed in pypto-2 (both commits listed), manifest at 24 DIFFER / 15 EQUAL / 0 BUILD_ERROR, the derive_return rebind trap, and the open-work queue (stale records, moe device re-run, the family-4 device flake, mechanism gaps, divergence-policy decisions, the two C++ issues). |
| ``check_entrance_parity.py`` | The two-tier sweep above: per-entrance post-pass IR parity (tracing vs AST-jit), module ``__main__``s captured via a patched ``golden.run_jit`` so every entrance works with zero per-module glue. |
| ``check_refactor_parity.py`` | The IR rung of the refactor ladder — **the compared surface is the exposed ABI, not internal boundaries**: only the entrance megakernel drivers (``ENTRANCE_MODULES``: decode/prefill fwd + the MTP pair + lm_head, the serving ABI the outside world calls) are compared; every other module's ``__main__`` builds as inventory (INFO rows, never compared). Entrances run in both corpora ``tracing-v4-pro`` and ``refactor-v4-pro``, the lazy lane assembles entry + every in-trace callee into one ``pl.program``, and the two programs are compared two-tier — strict pre-pass structural equality, then (on DIFFER only) a cleanup prefix (InlineFunctions + ConvertToSSA + Simplify + NormalizeStmtStructure + FlattenCallExpr; the Default pipeline's tensor prefix minus loop unrolling and control-flow rewriting) applied to both sides, converging to ``EQUAL_CANONICAL`` — both verdicts equally green, the tier is diagnostic (EQUAL: pre-pass already matches; EQUAL_CANONICAL: matches through the canonical form, the expected landing for internal-boundary refactors). No AST side, no full pipeline, no retries. A programmatic coverage check closes the contract: every baseline function must be entrance-reachable or an exempt wrapper whose callees are covered (a fixpoint — a genuinely uncovered kernel fails the gate by name; 2026-09-09: 50/80 reachable, 30 exempt wrappers, 0 uncovered). Internal boundaries are soft at tier 2: the cleanup prefix inlines ``jit.inline`` callees into the entry and drops the dead standalones, so the corpus may merge/split/drop them freely. ``--module X`` compares one module's cases as if an entrance (iteration mode). Build discipline: side-major, import-once (the side's corpus modules stay in ``sys.modules`` across its ``__main__`` runs; the EP-sensitive family config/moe/gate/expert_* is purged per main — moe.py mutates config at import), ~39s for the full net, validated verdict-identical. Supersedes the interim ``check_refactor_parity_v2.py`` (deleted). Fixture execution is **shape-only by default**: the corpus ``__main__``s run under torch's meta device (shapes/dtypes exact, no data, no allocation — the description layer the jit and comparator actually consume; scalar reads yield 0). ``--real-fixtures`` restores the materialized-CPU mode (RNG stubbed to zeros, ~9 GB RSS, ~65 min CPU per sweep) for cross-checking. One patched non-meta op: ``bincount`` (the corpus's bounded-``randint`` + ``minlength`` use is shape-deterministic). 2026-09-09 calibration: 39/39 (37 EQUAL / 2 EQUAL_CANONICAL), deterministic; shape-only mode 48s wall / 54s CPU / 1.2 GB RSS, verdict-exact vs the real-fixtures mode. |
| ``entrance_parity_manifest.json`` | The pinned verdicts (module, case, tier, verdict, detail, date). The sweep resumes from it; ``--refresh`` recomputes selected modules. |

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
