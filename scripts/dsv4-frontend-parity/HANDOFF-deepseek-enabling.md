# Handoff: DeepSeek v4-pro enabling — pickup notes (2026-09-08, end of session)

To future me: this is where the frontend-parity work stands, what is already
solved, and what to do next. Read `README.md` and
`INVESTIGATION-postpass-nondeterminism.md` first for the two-tier strategy and
the pass-pipeline nondeterminism background; this note only covers the delta
from 2026-09-08 afternoon onward.

## What landed (the per-call variant lane)

The day's deliverable: the tracing callee lane now implements the AST
specializer's per-call rebuild semantics in-tree, and with it the six prefill
BUILD_ERRORs died. Commits:

- **pypto-2 `bcaa6f270`** — `feat(tracer): per-call variant lane for eagerly
  traced callees`. Eager `@pl.jit`/`@pl.jit.inline` decoration retains a
  `_EagerTraceRecord` (kernel + decoration assembly); `_LazyGlobalFn` (now a
  **Marker subclass** — `spmd_submit` validation and program adaptation accept
  it) re-traces module-global eager callees with call-site arg types, dedupes
  in the active assembly on (kernel, derived annotations, baked host values),
  mints unique variant names, drops baked-away args from the emitted Call.
  The three fork gaps (host-value keys, in-trace `device=`/`attrs=` kwargs,
  baked-arg filtering) landed in `_JitSpecializer._emit_detached_call`.
  Submit references register via the new `Marker.on_submit_reference` hook.
- **pypto-2 `11319e3b3`** — `fix(tracer): derive per-call variant returns from
  the traced body` (see the rebind trap below).
- **pypto-lib `a9ebe24`, `1ab3a64`** — harness follows: verify_parity's fork
  patches retired to a no-op, the checker's eager lane builds from the
  decoration assembly, manifest re-pinned.

Manifest: **24 DIFFER / 15 EQUAL / 0 BUILD_ERROR** (was 18/15/6 at first
pinning). All 15 EQUAL re-confirmed under the final lane.

## The one bug class worth remembering (the derive_return trap)

A variant specialized to static params must not keep the callee's declared
*dynamic* `->` return. The two types meeting at a caller rebind trips the
relaxed-reassignment rule (`semantics.py::_default_bind`): a type-changing
rebind forks a fresh var instead of assigning through, so a loop like
`lm_head_tp`'s `logits = route(...)` passed the **stale pre-call param** on
iteration ≥2 — `InOutUseDiscipline` at pipeline_input, and a real semantic
bug (the update is dropped). Variants now pin returns on the traced body
(`_trace_with(derive_return=True)`). If a future change reintroduces declared
returns on variants, expect this exact signature.

Other hard-won mechanics (don't relearn):

- `_LazyGlobalFn` must stay a Marker subclass — `pl.spmd_submit` isinstance-
  checks its callee. The Marker surface is populated via
  `_init_from_ir_function`; keep `kernel = None` assignments OFF `self` inside
  Marker methods or pyright widens `Marker.kernel` to `FunctionType | None`
  and ~7 pre-existing call sites go red.
- The layering test (`test_collector_contract`) forbids
  `constructs/*` importing the tracer — extension points go
  op-layer-declared, frontend-implemented (`on_submit_reference` is the
  pattern).
- `ir.Function` is hashable — the eager-trace registry keys on the object.
- The checker's eager lane uses the decoration assembly; the closure
  text-scan cannot see variant functions (never bound to module globals).
  The lazy lane still needs the scan (submit callees / verbatim callees).

## Open work, in priority order

1. **Re-pin stale manifest records.** `decode_fwd`'s refresh exceeded 240s
   (raise `--timeout`); the modules refreshed before the derive_return fix
   (six prefill, moe, prefill_mtp) are one revision behind; never refreshed
   under the lane: decode_compressor_ratio4, decode_indexer(+compressor),
   prefill_compressor_ratio4/128, prefill_indexer(+compressor),
   prefill_sparse_attn, decode_attention_hca/swa. All backlog tier; expect
   DIFFER classes to persist.
2. **moe device golden re-run** (`./run_golden_tracing.sh`) under the final
   lane — the PASS record predates both commits; compile smoke is green,
   dispatch is not retested.
3. **Family 4 — the moe device flake (the original bug report!).** 507018 /
   TENSOR_WAIT_TIMEOUT / S1:running-stalled ~46-63s into dispatch; failed 2/2
   on two device pairs incl. the pair that PASSed at 05:15 with identical
   code; compiled artifacts byte-equivalent modulo `_inlineNNN` comments, so
   codegen nondeterminism is exonerated. Next: the S1 recipe in
   `runtime/docs/troubleshooting/device-error-codes.md` (V0 task snapshot,
   timeout-race ordering: `SCHEDULER=2000ms < OP_EXECUTE=3s <
   STREAM_SYNC=4000ms`), and an AST-vs-tracing repeated-golden pass-rate A/B
   (the four known IR divergences — baked scalars, shared_routed operand,
   my_rank typing — are not yet exonerated for a timing-dependent stall).
4. **Lane mechanism gaps:** submit callees don't specialize (registered but
   verbatim — `shared_routed`'s `num_tokens` stays unbaked); closure-captured
   callees stay verbatim (`_adapt_captured_functions`); each module mints its
   own `pl.dynamic` var (the specializer promotes one shared dynvar for
   cross-function structural equality).
5. **Divergence-policy decisions** (the DIFFER classes that won't shrink by
   themselves): static-vs-dynamic extents (build-config: tracing bakes
   static, golden runner drives AST dynamic — align or accept-and-document);
   baked scalars (specializer keeps dead params, tracing drops); variant
   naming (`build_bias_2` suffixes vs AST call-index names — shows as
   function-set mismatches on L3 entrances); `my_rank` INDEX-vs-INT32.
6. **File the two C++ issues** (outside the migration contract, do not fix
   in-branch): pointer-keyed `unordered_set` walks (InlineFunctions suffixes,
   OutlineIncoreScopes result-tuple order — makes the post-pass gate flake
   ~1/3); inline-time dim unification / ConvertToSSA type-var scoping
   (mixed-regime composition still only passes by scope-layout luck on paths
   that bypass the variant lane).

## Repro / status commands (all host, no NPU, bounded)

```bash
cd ~/workspace/subprojects/pypto-lib/scripts/dsv4-frontend-parity
~/workspace/subprojects/pypto-2/.venv/bin/python check_entrance_parity.py            # pinned manifest, instant
PYPTO_VENV=... ./check_entrance_parity.py --module <m> --refresh --timeout 480       # one module live (~1-5 min)
./run_golden_tracing.sh --compile-only                                               # host smoke (~2 min)
./run_golden_tracing.sh                                                              # device (2 cards, ~5 min)
```

Scratch tools left in /tmp (recreate if gone): `triage_build_error.py`
(side-isolated full tracebacks), `run_pipeline.py` + `dump_passes.py`
(pre/post-pass dumps), `smoke_a1.py` (the minimal family-1 repro — eager
entry + T_DYN callee + Default pipeline, asserts T_DYN-free post-pass).
The minimal repro deserves promotion into `tests/ut/jit` as a regression
test — it wasn't landed with the lane; do that first thing.
