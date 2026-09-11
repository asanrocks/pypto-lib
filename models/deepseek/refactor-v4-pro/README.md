# refactor-v4-pro — the DeepSeek v4-pro refactor corpus

The candidate corpus of the DeepSeek refactor: same programs as
`tracing-v4-pro`, better source. **A refactor unit's contract is "same
program, better source"** — every commit must verify green on the IR rung.

## The verification ladder

```text
v4-pro (AST, frozen) <--semantics--> tracing-v4-pro <--canonical IR--> refactor-v4-pro
```

- **IR rung** (`check_refactor_parity.py`): **the compared surface is the
  exposed ABI, not internal boundaries.** Only the entrance megakernel
  drivers (decode/prefill fwd, the MTP pair, lm_head — what pypto-serving
  and the device CI's `run_jit` call) are compared, two-tier — strict
  pre-pass structural equality, then (on DIFFER only) a cleanup prefix
  (InlineFunctions + ConvertToSSA + Simplify + NormalizeStmtStructure +
  FlattenCallExpr, plus two tier-2 folds before and after the pipeline —
  `tensor.dim` reads fold to the operand's declared extent (symbol or
  ConstInt; the same fold the tracing bind hook performs), and Var→Var
  alias lets fold away — see the recipe note below) and re-compare,
  converging to `EQUAL_CANONICAL`.
  Both verdicts are equally green — the tier is diagnostic, not severity:
  boundary refactors are *expected* to land `EQUAL_CANONICAL` (internal
  boundaries are soft by design). Every other module's `__main__` builds
  as inventory only. Consequences:

  - `pl.jit.inline` boundaries are **soft**: tier 2 inlines them into the
    entry on both sides and drops the dead standalones, so the corpus may
    merge, split, or drop them as long as the inlined entry converges.
    The manual-inline recipe (validated on `qkv_proj_rope`, 2026-09-09;
    refined on `mtp_projection`, 2026-09-10): flip the callee to
    `@pl.expand` (the body emits at each call site; the flat ABI
    dissolves and packs may cross the edge), make the trailing return
    **bare** (a discarded return value is emitted as a bare-Var
    `EvalStmt` that survives the cleanup prefix), and reference group
    fields directly (`w.wq_a`, `out.q`) instead of unpacking (the
    instrumented unpack emits one copy-let per field, which nothing in
    the prefix folds). Two `mtp_projection` refinements: **keep a
    trailing rebind as a dead let when the baseline had one** (a dead
    assign-through survives the cleanup prefix even in discard context
    — dropping it leaves a one-statement delta at the entrances), and
    **make single-kernel test wrappers void** (the jit-inline
    baseline's wrapper return types are `[]` after inlining —
    returning the Out param pins a typed contract and diverges). A
    third refinement (`sparse_attn_swa`, 2026-09-10): **type scratch
    buffers with the extent the rebind produces** — a const-typed
    `create_tensor` feeding a rebind whose result type went staged (via
    a shape-inferred operand) is a type change, so the relaxed-reassignment
    rule starts a fresh let, the in-place chain splits, and ConvertToSSA
    derives a loop carry the cleanup prefix cannot lower
    (`ForKind::Unroll does not support iter_args`; root-caused with
    `scripts/dsv4-frontend-parity/probe_unroll_carry.py`). A fourth
    refinement (`compressor_ratio4`, 2026-09-10): **an inline callee's
    assign-through to a caller parameter does not survive the flip** — the
    expansion's locals are fresh, so the trailing rebind (`kv = reshape(...)`
    upgrading the caller's out param) is lost. The working shape: the
    expansion returns the underlying buffer, and every caller rebinds and
    reshapes from the call (`kv = pl.reshape(compressor_ratio4(...), [B, S,
    HEAD_DIM])` — the nested form matches the baseline's post-inline single
    statement). The return binds through a Var→Var alias-let which survives
    the prefix's Simplify (and SSA re-materializes it as a loop-exit version
    copy), so the verifier's cleanup prefix now folds alias-lets both before
    and after the pipeline — copy folding is a pass concern by the language
    contract; this is its minimal tier-2 form. Two further refinements
    (2026-09-10, the prefill leaf sweep): **a value-returning expansion
    leaves a bare-Var `EvalStmt` residue at discarding call sites where
    the inlined callee leaves none** — the trailing return must go bare
    even when the module's own test wrapper returns the call value; the
    wrapper then takes the statement-call + `return <out param>` form
    (`prefill_sparse_attn`: the value form left exactly one extra
    `EvalStmt` before each driver's return). And **the multi-value
    assign-through return** (`prefill_compressor_ratio4`/`_ratio128`):
    the expansion returns the raw flat buffers as a tuple, and every
    caller unpacks to fresh single-def names (whose copy-lets fold in
    tier 2) then rebinds the assign-through reshape views from them —
    reproducing the baseline's inlined trailing rebinds at each call
    site; a shared view-building helper would be per-occurrence
    duplication, so each caller spells its own two reshapes.
  - Module groupings, single-layer test wrappers, and their `__main__`
    entrances are unconstrained by the gate (the device CI owns them).
  - A programmatic coverage check enforces that the entrance set
    exercises every kernel: each baseline function must be
    entrance-reachable or an exempt wrapper whose callees are covered
    (fixpoint; a genuine gap fails the gate by name).
- **Semantics rung** (`check_entrance_parity.py` + the device goldens):
  `tracing-v4-pro` against the frozen AST corpus, post-pass. The rung's
  obligation is **semantic conformance, not IR conformance**: post-pass
  structural equality is the cheap instrument — equal IR means both
  frontends feed the shared compiler identical programs, so the middle
  corpus inherits the AST corpus's device validation for free — but it
  is an instrument, not a requirement. A `DIFFER` record is acceptable
  when every divergence belongs to a known semantics-neutral class;
  the proof obligation then moves to the device golden, which the
  record carries as debt until it is paid.

**Known semantics-neutral divergence classes.** The `tensor.dim`
extent fold (root-caused 2026-09-10): an expansion traces
`pl.tensor.dim` against the caller's *bound* facade, and the bind hook
(`tensor_ops._make_dim_fold`) folds it to the param extent symbol; the
AST specializer's inline splice keeps the `tensor.dim` call. Codegen
resolves both spellings identically from the operand's type (ConstInt
extent → literal; symbol → the declaring argument's descriptor read —
`pto_ops_memory.cpp`, `tensor_op_codegen.cpp`), so the values are
equal by construction. Device goldens paid for this class:
`rmsnorm`, `mtp_projection` (2026-09-10, `golden_tracing_modules.py`,
both cases PASS on a2a3); `qkv_proj_rope` (2026-09-10, same harness,
both cases PASS on a2a3 — the first mirror-stage payment, see the
mirror-stage record below).

**Mirroring protocol.** A structural refactor whose canonical form still
differs (e.g. pure-let order inside a loop) may be *mirrored into the
tracing corpus* instead of weakening the canonicalizer. The unit then
verifies as:

1. apply the same source change to both corpora → the IR rung must be
   tier-1 `EQUAL` (the corpora stay in lockstep);
2. refresh the touched module's entrance-parity record
   (`check_entrance_parity.py --module <m> --refresh`) **in the same
   unit** — a mirror landing without its refresh leaves the ledger
   claiming trust that no longer exists (the `rmsnorm` lesson,
   2026-09-10: its record pinned `EQUAL` for hours while the anchor
   was actually `DIFFER`). The refreshed verdict is the ledger, not
   the gate: an `EQUAL` module staying `EQUAL` keeps inherited device
   trust; a flip to `DIFFER` is acceptable when every divergence
   belongs to a known semantics-neutral class (see above) — pay the
   device golden to close the debt. A divergence outside the known
   classes fails the mirror.

## The mirror stages (landing the tracing corpus onto the flipped vocabularies)

The `prefill_attention_csa` / `prefill_indexer` parks need the corpora in
lockstep on their callee trees. The mirror proceeds stage by stage — each
stage is a green sweep plus the touched modules' entrance-parity refresh,
with the golden paid where a record flips EQUAL→DIFFER on the known class:

- **Stage 5 (landed 2026-09-10): `prefill_attention_swa` — tier-1 EQUAL (7
  functions).** The flipped module ports byte-identical (the fixture/golden
  sections were already identical; the shared-leaf surface is stage-1/2
  mirrored). Caller discipline that every later stage reuses: **pack objects,
  never `*pack` unpacks, at mirrored tracing call sites** — the instrumented
  unpack emits one copy-let per field that tier-2 folds but the *Default*
  pipeline does not, so an unpacked call site is a new divergence class vs
  AST (the entrance-parity rung). `prefill_fwd`'s scoped sites swap the old
  flat kernel call for the shim (flat ABI verbatim). Records refreshed
  in-unit for the module plus both consuming entrances — byte-identical.
- **Stage 6 (landed 2026-09-10): `prefill_attention_hca` — tier-1 EQUAL (8
  functions).** Same recipe; with swa (5), csa (3), and hca in lockstep the
  whole prefill attention tree is byte-identical between corpora.
- **Stages 7–9 (landed 2026-09-10): the decode trees, per attention kind.**
  swa (leaf + driver, 6 functions), hca (sparse/compressor/driver, 7), csa
  (sparse/compressor4/indexer/indexer_compressor/driver, 9) — all port
  byte-identical, all tier-1 EQUAL. `decode_fwd`'s scoped sites swap to the
  driver shims; `decode_layer`'s kind branches call the expansions with hops
  + pack objects.
- **Stages 10–11 (landed 2026-09-10): the EP family and `lm_head`.** `gate`,
  `expert_shared`, `expert_routed`, `lm_head` port byte-identical, tier-1
  EQUAL. The flips kept **flat-order-preserving signatures**, so `moe.py`
  (untouched — last-sweep scope) binds unchanged: its calls resolve to the
  expansion markers, which jit bodies may call directly. Two entrances
  (`decode_mtp`, `lm_head`) promoted to tier-1 EQUAL outright — their
  remaining canonical deltas were exactly these callee boundaries.

**Post-stage-11 state: every kernel module is byte-identical between the
corpora.** The remaining diffs are deliberate: `moe.py` (argv/config
mutation — the last sweep), the four orchestration modules
(`*_fwd`/`*_mtp`/`*_layer` — the refactor side carries the step-expansion
structure and the moe pack-unpack call sites, which are Default-pipeline
divergences vs AST and therefore not mirrorable without golden debt), and
`verify_parity.py` (a script, not a kernel module).

- **Stage 3 (landed 2026-09-10): the csa un-park.** `prefill_indexer` +
  `prefill_indexer_compressor` mirrored (the compressor call-site change:
  packs + raw-flats return + caller rebinds; the indexer itself stays
  jit-inline — its FLIP is the remaining park, but the tree is now
  byte-identical between corpora, which is what that mirror needs);
  `prefill_compressor_ratio4_shim` added (both corpora);
  `prefill_attention_csa` flipped to an expansion entrance in BOTH
  corpora (identical source: eight leading callable args — seven hops
  plus the still-jit-inline indexer — bare trailing return per the
  prefill artifact rule), with a driver-level
  `prefill_attention_csa_shim` for the FWD step expansions (refactor
  side) and direct expansion calls from the tracing FWD's scoped sites
  (jit body top level). **Module tier-1 EQUAL (9 functions) — the
  corpora are in lockstep on the whole csa tree.** The refreshed
  entrance-parity record kept a byte-identical diff detail (the
  pre-existing gather_kv divergence in the shared sparse tree — no new
  debt). Remaining: the `prefill_indexer` flip (its park's mirror
  prerequisite is now satisfied) and `sparse_attn_swa` shape inference.
- **Stage 4 (landed 2026-09-10): the prefill_indexer un-park.** With the
  tree byte-identical (stage 3), the indexer flip mirrors trivially:
  `_compressor_shim` hosted in `prefill_indexer_compressor` (the hop over
  its expansion), `prefill_indexer` flipped to an expansion entrance
  (leading `compressor_fn` hop, geometry knobs, the Out-param view rebinds
  KEPT in the body — frame-fresh on both sides, a compared fact by
  identity), `prefill_indexer_shim` for the callers, and the csa tree's
  callers pass the shim (both corpora). Module verdicts: prefill_indexer
  tier-1 EQUAL (2 functions), prefill_attention_csa tier-1 EQUAL (10
  functions — the hop adds one), full sweep green. Refreshed records
  byte-identical (pre-existing params-class sites) — no new golden debt.
  The remaining park: `sparse_attn_swa` shape inference (the
  device-golden-owed structure unit).
- **Stage 1 (landed 2026-09-10): the shared leaves.** `rms_norm_shim` /
  `hc_post_shim` / `hc_post_prefill_shim` mirrored verbatim (pure
  additions, dead standalones — zero IR change); `packs.py` copied in
  (the flipped `qkv_proj_rope` needs `Pack`); `qkv_proj_rope` mirrored
  wholesale (expansion + rope-rows expansion + shims) with the six
  attention drivers' call sites swapped to the flat `qkv_proj_rope_shim`
  (the historical ABI, so the swap is a name change); the drivers'
  `materialize_rope_rows` calls need NO change (the expansion's leading
  six parameters are the historical ABI). The qkv record flipped
  EQUAL→DIFFER (one-statement delta — the extent-fold signature) and the
  device golden is PAID (both cases PASS on a2a3). Remaining stages:
  `prefill_sparse_attn` + `prefill_compressor_ratio4` mirrors (each with
  its record refresh), then the `prefill_attention_csa` + `prefill_indexer`
  driver mirrors — the units the parks wait on.

## The architecture

Four source-level mechanisms, all transparent to the collected IR:

**`packs.py` — the dataclass ABI vocabulary.** Kernel signatures stay
flat (the tracing frontend requires one staged annotation per IR
parameter; packs can never cross a jit-call boundary). A pack is the
source-level grouping above that ABI: constructed from flat parameters,
unpacked at call sites with `*pack` in field (ABI) order. `Pack[r]` (the
rank view) indexes every field by `r` — the L3 orchestrators shard their
rank-stacked host params this way. Nested packs flatten recursively.
Parameter directions (`In`/`Out`/`InOut`) live in the flat signatures —
packs carry values only.

**The driver expansion edge is the block ABI (2026-09-10, all six
attention drivers).** The `@pl.expand` entrance's value parameters are
its operand groups — packs cross the expansion edge (the jit ABI
cannot), and the body references fields directly (`hc.fn`,
`qkv.wq_a`, `pools.cmp_kv`), so no per-field copy-lets are emitted. The
shim keeps the historical flat ABI verbatim and builds the packs
(borrowing the flip's flat-order-preserving discipline, so external
callers bind unchanged). Caller discipline, enforced by the ladder: at
**refactor-side** call sites either form is fine (tier-2 folds the
unpack's copy-lets), but at **mirrored tracing-side** call sites packs
must be passed as objects — the Default pipeline of the golden rung
does not fold copy-lets, so an unpacked call site is a new divergence
class vs AST. The vocabulary: decode drivers take
`HcMix`/`QkvRope`/`SwaKv`/`KvPools`/`HcaSlots`/`CsaSlots`/`IdxKv`/
`CmpWeights`/`CmpState`/`IdxWeights`/`SeqMeta`/`OProj`; prefill drivers
add `PrefillSwaKv` (the prefill SWA cache group — the driver builds its
window indices itself, so no decode-style indices/lens pair),
`PrefillKvPools` (ori cache + block table + slots, cmp pool + table),
and the per-kind `PrefillHcaSlots`/`PrefillCsaSlots`.

**`tensor_pack.py` — layer views generated from pack geometry.** The
stacked ABI tensors *are* the materialized tensor pack: a view pack's
leaf annotations declare the concrete per-layer geometry, the stacks
pack declares the stacked fields, and
`layer_view(name, Stacks, View)` generates the per-field `pl.slice`
expansion body (one binding per leaf, dim-0 offset `layer * shape[0]`)
plus the nested pack construction — prepared over the public entrance
foundation (`TracedCallable.from_string` + `current_trace().expand`),
same contract as `@pl.expand`. The stacks/view pair is cross-validated
(rank, dtype, non-stacked dims) so the two declarations cannot drift;
the generated body is inspectable as `__source__`. Source generation —
not a generic slicing loop — because bindings are a compared fact: a
loop rebinds one local, only generated source reproduces the per-field
binding structure.

**`layering.py` — per-layer weight views over the stacked FWD tensors.**
The FWD drivers receive every per-layer weight leading-dim stacked and
slice one layer's operand groups at each layer step. The slice blocks
are identical across the unrolled SWA layers, the CSA/HCA loop, and the
final CSA layer — only the layer index differs (host const vs staged
scalar; one expansion body serves both). `attn_head`/`attn_out`/
`layer_moe` are `tensor_pack.layer_view` products over `AttnStacks` /
`MoeStacks`; the concrete per-layer geometry lives on the view packs —
including the layering-local `RoutedView`/`SharedView`, since the
`packs.py` expert groups stay `Any`-shaped for cross-phase reuse.
Drivers compose `attn_head` + the inline kv slice + `attn_out` +
`layer_moe`; the prefill loop interleaves its kind-specific slices
between head and kv/out (its original statement layout). The
kind-specific `csa_kind`/`hca_kind` views are `layer_view` products over
driver-local `CsaStacks`/`HcaStacks` (their geometry is phase-local).

**`rank_dispatch.py` — the generic L3 rank loop.** Every `l3_*`
orchestrator is one shape: window-buffer allocs once, then
`rank_loop(body)` — a `pl.expand` that runs `body(r)` per rank of the
distributed world. The per-rank call rebinds its windows inline in the
callee arguments (hoisted by the canonicalizer / the real pipeline);
allocations stay named bindings before the loop so they are not
duplicated per rank. Orchestrators supply the per-rank body as a
lambda over `r` — the remaining `l3_*` bodies are exactly that lambda.

**The layer-step vocabulary (the FWD drivers).** Each FWD driver's five
composition blocks (unrolled SWA 0/1, the CSA/HCA loop pair, the final
CSA layer) share one shape: views, then attention and MoE each in its
own `pl.scope`. The scope+call pairs are one `@pl.expand` per attention
kind (`swa_step`/`csa_step`/`hca_step`), and a `StepCtx` pack carries
the cross-step operand groups. Two mechanics the extraction taught:

- Expansions cannot nest, so the step bodies receive their views
  pre-built (the driver keeps the `layer_view` calls).
- A jit-inline callee (raw `ir.Function`) is not callable from an
  expansion body — only the instrumented caller's globals hold the
  adapted `Marker` bindings. The entrance contract allows callables to
  cross, so the steps take their `attention`/`moe` callees as leading
  args. The extraction is tier-1-transparent when done this way: same
  statements, same binding shapes, same argument expressions — the
  pre-pass diff vs `tracing-v4-pro` is byte-identical to before.

## The seam rules (what the IR comparator makes binding)

The comparator (`ir.assert_structural_equal`, auto-mapping on) is
strict about the traced *statement structure*. Extraction is safe only
along these seams:

1. **Statement boundaries.** A region extracted into an expansion (or
   moved) must be a contiguous run of statements in the original body —
   reordering statements reorders ops and diffs.
2. **Binding/nesting shape.** A named let-binding where the original had
   a nested expression (or vice versa) diffs — keep the expression
   shape across the seam. (Local *annotations* are IR-irrelevant and may
   be dropped.)
3. **Expansion entrances compose only at trace top level.** Nested
   expansion is rejected (one expansion at a time per trace), and a
   plain helper called *from inside* an expansion body changes the
   traced body structure — shared slice helpers are expansions called
   by the traced function itself, never inside each other.
4. **Per-occurrence expansion.** A segment extracted to `@pl.expand`
   emits at *every* occurrence — a value computed once and reused twice
   must not be extracted (it would be duplicated).
5. **Index polymorphism.** One expansion body serves host-int and
   staged-scalar indices alike (`layer * DIM` is a const when `layer`
   is a host int, a staged expr otherwise) — matching the original
   const-folded unrolled layers vs staged loop offsets.

Seam 1 is the one the mirroring protocol relaxes: a *pure* statement
reorder (no dataflow between the moved lets) is semantically inert and
is absorbed by the full pipeline, so it may land as a mirrored pair
(both corpora) verified per the ladder above instead of contorting the
source to preserve textual order.

## What deliberately stays as it is

- The `l3_*` → per-rank-kernel two-level structure: `device=` placement
  enters *only* through Orchestrator-role call edges (an inline callee
  rejects `device=` — probed 2026-09-09), so the host wrapper must
  dispatch one orchestration kernel per rank and the compute calls
  inherit placement through that edge. Merging the levels needs an
  upstream mechanism (a device-scoped region, or placement-carrying
  expansion); the *parameter boilerplate* of the inner flat signatures
  is the structured-ABI entrance's job (pypto-2 `03-entrance.md` §5.1),
  not a source-level fix.
- The `decode_*`/`prefill_*` pairs are genuinely different programs
  (different IR), not dedup targets.
- `hc_pre`'s fused/syncall vs separate-task variants are two scheduling
  strategies kept side by side on purpose.
- The prefill attention ABIs order `hadamard_idx` and the indexer
  weights differently from decode's — those operands stay bare rather
  than bending a shared pack out of ABI order.
- Fixture/golden code (`build_tensor_specs`, `golden_*`) is untouched;
  it is the device-validation surface, not the refactor surface.

## Workflow

One refactor unit = one commit = one green verifier run
(`check_refactor_parity.py --module <m>` per touched module, the full
sweep before committing). Live-only, no pinning: a refactor whose
result needs pinning has failed. A mirrored unit additionally refreshes
the touched module's entrance-parity record (see the ladder above).

The full sweep also enforces **kernel lockstep**: every kernel module
must be byte-identical between the corpora (the deliberate exceptions —
the orchestration modules, moe.py, the one-side-only scripts — are an
explicit allowlist in the verifier). A unit that lands on one side only
shows up as LOCKSTEP DRIFT and fails the gate; mirror the change or
extend the allowlist as a conscious policy decision.

## Parked units (attempted, reverted, root-caused)

**`prefill_attention_csa` (parked 2026-09-10; UN-PARKED same day via the
mirror — see the mirror stages).** The flip reached a fully kind-identical
canon (327 vs 327 statements) and failed only in the auto-mapper:
``Variable mapping inconsistent`` at the wrapper's return. The root cause:
the driver's OWN param rebinds — ``cmp_kv = pl.reshape(cmp_kv_flat,
[paged])`` (same for ``compress_state``, plus the indexer's InOut writes
to ``idx_kv_cache``/``idx_kv_scale``) — are cross-frame assign-throughs on
the jit-inline baseline: the inlined callee's rebinds land ON THE CALLER's
param vars mid-body, so the wrapper's return reads ``cmp_kv__ssa_v1``
while the expansion boundary rebinds into its own fresh lexical frame
(two distinct vars where the baseline has one var with two SSA versions;
the wrapper's return reads the un-rebound v0). The auto-mapper cannot
partition one baseline var's uses across two candidate vars. This
generalizes the `prefill_indexer` park: the wall is not the compressor's
trailing rebinds specifically — ANY live param rebind inside a jit-inline
driver (the view round-trip of an Out param is the corpus's idiom for
exactly this) is a mirror-required compared fact. The mirror landed as
stage 3 (below): tier-1 EQUAL on the module, full sweep green, the
refreshed record byte-identical to its pre-mirror pin (the divergence vs
AST lives in the shared sparse tree, not the driver). En-route
validation: the still-jit-inline `prefill_indexer` crosses as a leading
callable arg with NO hop (the hop is only needed for expansion callees).


**The attention drivers (parked 2026-09-10; `decode_attention_swa` landed
same day — see below).** A module whose body calls an expansion
callee cannot itself flip to `@pl.expand` directly: nested expansion is
rejected (one expansion at a time per trace; probed — even
callee-as-argument crossing hits the expansion-stack diagnostic, and a
same-module globals lookup fails because a raw `ir.Function` is not
callable from an expansion body). **The source-level unlock (landed on
`decode_indexer`, 2026-09-10): a `@pl.jit.inline` shim wrapping the
expansion callee, passed into the flipped driver as a LEADING CALLABLE
ARGUMENT** — the shim's own sub-kernel trace gets a fresh expansion
context (the compressor body inlines into the shim's function), the
entrance contract allows callables to cross as arguments, and the
tier-2 prefix inlines the shim away, converging the net program
EQUAL_CANONICAL on the first attempt. Packs cannot cross the jit ABI,
so a shim's flat annotated parameters reconstruct them inside.
`prefill_indexer` was parked one step further (2026-09-10) on the same
cross-frame-assign-through wall and UN-PARKED the same day via mirror
stage 4 (below): with the corpora byte-identical on the whole csa tree,
the indexer flip mirrors trivially — the rebinds stay in the expansion
body (frame-fresh on both sides), tier-1 EQUAL on the module, the
refreshed records byte-identical to their pre-mirror pins. En route, a
tier-2 **reshape-chain fold** (reshape(reshape(x, s1), s2) →
reshape(x, s2), sound because reshape preserves layout) was implemented
and then REVERTED: it fires asymmetrically on SSA loop-exit `__rv`
version chains and breaks the auto-mapper's variable-consistency check
at the entrances — a fold that rewrites which vars appear as reshape
args needs mapper-awareness (or a loop-free restriction) before it can
land. The
remaining attention driver pair (`prefill_attention_hca`/`_csa`) follows
the landed shapes; `hc_pre` needs no new hop (it already IS a jit-inline
hop over its variants).

**`decode_attention_csa` (landed 2026-09-10, the two-level shim chain).**
The swa/hca recipe carried over with two additions. The two-level chain
works: the `indexer_shim` hop threads its own `_compressor_shim`
internally (the indexer expansion's leading callable arg resolves inside
the hop's sub-kernel trace), so the flipped driver sees a flat leaf
per block no matter how deep the callee tree nests. New recipe fact —
**a hop's call must be the direct RHS of a binding or a bare
statement**: `InlineFunctions` only splices calls `GetCallFromStmt` can
see; a hop call nested inside another call expression (here
``pl.reshape(compressor_fn(...), ...)``) is never inlined and survives
as a standalone function, silently dropping its whole body from the
compared entrance (first probe: a 73-statement section missing,
DIFFER 410 vs 337). Fix: bind the hop's call first, then reshape — the
extra alias-let folds in the cleanup prefix. IR rung: module
EQUAL_CANONICAL, full sweep green.

**`prefill_attention_swa` (landed 2026-09-10, first prefill driver).**
The recipe carries across phases; two prefill-specific facts. (1) The
rope-row gather is its own leaf — `materialize_rope_rows` needs its own
hop (hosted in `qkv_proj_rope`), so the prefill drivers take six leading
callable args. (2) **The dead-return EvalStmt artifact originates at the
LEAF call, not the driver's own return**: the tracing baseline's canon
carries one `EvalStmt(x_out)` traced natively inside the driver body —
the discarded call to the (value-returning) `hc_post_prefill` expansion
materializes the callee's return as a bare-Var EvalStmt in the caller's
trace, and the driver's own discarded tuple return is dropped by the
inliner (no artifact). So the hop must DISCARD the expansion's value
and return its own param (`hc_post_prefill(...)` then `return y`) — the
discarded call inside the hop's trace reproduces the artifact at the
same position, while a used return (`return hc_post_prefill(...)`, the
`_compressor_shim` shape) swallows it and lands one statement short.
This is the complement of the decode-swa landing (where the driver's
own value return reproduces the same-position artifact); both converge
because the artifact lands after the hc_post body in either mechanism.
IR rung: module EQUAL_CANONICAL, full sweep green.

**`prefill_attention_hca` (landed 2026-09-10).** The swa recipe plus the
ratio-128 compressor hop (`prefill_compressor_ratio128_shim` — the
tuple raw-flats return passes through the hop unchanged; the caller
keeps the paged-view rebinds). One refinement of the artifact rule,
resolving the decode/prefill asymmetry: **the driver expansion's
trailing return must be bare on the prefill path** — there the T-side
artifact comes from the `hc_post_prefill` leaf (reproduced inside the
hop), and the jit-inline baseline drops the driver's own discarded
return, so a driver value return adds a SECOND artifact and diverges
(two `EvalStmt(x_out)` vs one). On the decode path the T-side `hc_post`
call yields no artifact, so the driver's value return is the one that
reproduces it. The rule: count the T-side artifacts per site and give
the expansion exactly that many — the leaf hops and the driver's own
return are the two knobs. (The swa prefill driver's tuple return was
accidentally correct: a discarded tuple return materializes nothing.)
IR rung: module EQUAL_CANONICAL, full sweep green.

**`decode_attention_hca` (landed 2026-09-10, second mid-level driver).**
The swa recipe carried over unchanged — six leaf hops as leading
callable args (`compressor_ratio128_shim` and `sparse_attn_hca_shim` are
the new leaf hops; the compressor shim states concrete decode extents
rather than the historical DYN symbols, and the sparse hop follows the
expansion's flat-KV contract rather than the pre-flip paged ABI). No new
compared-fact lessons: the module converged EQUAL_CANONICAL on the
first attempt. IR rung: module EQUAL_CANONICAL, full sweep green.

**`decode_attention_swa` (landed 2026-09-10, first mid-level driver via
the shim hop).** The flip: the driver becomes `@pl.expand` with its five
leaf blocks as LEADING CALLABLE ARGS (`hc_pre`, `rms_norm_shim`,
`qkv_proj_rope_shim`, `sparse_attn_swa_shim`, `hc_post_shim`) — one
jit-inline hop per expansion callee, hosted in the LEAF modules (the
hop is the leaf's jit ABI over its expansion; flat params reconstruct
the packs inside, exactly `_compressor_shim`'s shape) and re-exported
through the driver module. The value parameters keep the historical
flat ABI order so `*pack` call sites bind unchanged; geometry becomes
defaulted host knobs (`tokens`/`batch`/`seq`/`d`/... — the driver body
renames its refs to the knob names). Callers split three ways: jit
bodies call the expansion directly with the shims prepended
(`decode_mtp`, `decode_layer`); expansion bodies receive a DRIVER-level
hop (`attention_swa_shim`, the historical flat jit ABI whose body calls
the expansion) as their callable arg (`decode_fwd`'s `swa_step` sites —
an expansion body cannot call another expansion, even through a
crossing argument). One recipe fact the landing taught: **the trailing
value return is a compared fact** — the qkv rule ("make the trailing
return bare") applies only when the baseline jit-inline callee was
VOID; a baseline whose callee RETURNED a value (here `return x_out`)
leaves the materialized dead return as a bare-Var `EvalStmt` at every
inlined call site, and the expansion must keep the value return to
reproduce it (a bare return lands one statement short per occurrence;
first probe DIFFER 115 vs 114). Landed refactor-only (no mirror): IR
rung `EQUAL_CANONICAL` on the module, full sweep green (5/5 entrances).

**`sparse_attn_swa` shape inference (parked 2026-09-10).** The landed flip
(commit 1 of the unit) keeps `t` as an explicit host knob. Promoting the knob
to `t_dim = pl.tensor.dim(q, 0)` inference was attempted three ways and each
hit a wall, all root-caused:

1. **Verifier-strengthening (refactor-only).** Folding dim reads on
   const-extent operands to ConstInt (plus const arithmetic, const-predicate
   ifs, and single-def const propagation through expressions *and* type
   extents) makes the module converge — but type-extent substitution needs a
   function-body rebuild the Python bindings cannot express (`Function.body`
   is readonly; the constructor drops `param_directions`), so the cleanup
   crashes at the entrances. Parked until the bindings (or a C++ Simplify
   dim-fold) can express it.
2. **Full mirror (both corpora).** Tier-1 EQUAL on the module is easy (identical
   source), but the mirrored program fails the *Default* pipeline: tile ops in
   tiled scopes demand compile-time-constant shapes
   (`tile.create`/`tile.full ... must be a compile-time constant`), and this
   kernel's tiled scopes bake `[T, ...]` shapes — the `rope_cs` block builds
   whole `[T, rope_dim]` tables in one CORE_GROUP task. Scalar pads can be
   re-expressed as host knobs (`pad_rows`, the GEMM M-padding), but `[T, ...]`-
   shaped tiled blocks cannot without restructuring the task decomposition.
3. **Restructuring the tiled blocks t_tile-granular** (staged degrees, const
   tile shapes — the `rmsnorm` pattern) is the real fix, but it changes the
   traced scope structure vs the frozen AST corpus — a divergence outside the
   known semantics-neutral classes, so it is a device-golden-owed structure
   unit, not a mirror.

Recipe knowledge banked en route (recorded above): the scratch-typing rule
(const-typed scratch next to a staged-typed rebind splits the in-place chain
and derives an Unroll carry), and the pad-knob pattern (host facts for
zero-fill extents in tiled scopes).

**`compressor_ratio128` flip (parked 2026-09-10; landed 2026-09-10).** The
park's blocker — the auto-mapper failing to pair symbol-derived dataflow
chains ("Variable mapping inconsistent") — was stale: the `DynVar`
name-interning registry (``DynVar._BY_NAME``, same-named `pl.dynamic`
symbols unwrap to one `ir.Var`) landed in pypto-2 after the park, and
the chains map once both corpora share symbol objects. The landed shape
adds one recipe fact: **when the inlined callee's trailing view rebind
landed as a fresh dead let (the return discarded, so the inliner kept
the callee's local instead of assigning through), keep the rebind in
the expansion body and return bare** — the view let reproduces the
baseline's dead let at every call site, and the callers stay plain
statement calls (no caller-side dim re-derivation, which would mint
either unfolded dim-call extents or extra const-valued lets). The
contrast with the compressor_ratio4 shape (raw-flats return + caller
rebind) is exactly the assign-through-vs-fresh-let distinction in the
inlined baseline.


**`mtp_projection` (parked 2026-09-10; landed same day).** The first
attempt probed three wrapper shapes (bare-return impl, value-crossing
impl, view-rebuilding wrapper) and hit three compared-fact blockers:

1. **Return-contract pinning asymmetry.** A jit-inline callee whose
   traced return reshapes through a body-local `t_dim` Var leaves the
   call result *untyped* (`signature_expressible` rejects body-local
   extent Vars), so a test shim doing `return mtp_projection(...)` pins
   `return_types=[]` — and the frozen AST corpus pins the same. An
   expansion (or a wrapper returning the param, or an inline
   `pl.tensor.dim(...)` expr extent — non-Var extents are *accepted*)
   pins a typed contract and flips the module EQUAL→DIFFER.
2. **The return-crossing alias-let.** An expansion's returned value
   binds at the call site through an alias-let the Default pipeline does
   not fold (25 vs 23 post-pass statements).
3. **Outline capture follows post-scope dataflow.** The old
   assign-through-to-param keeps the value live for the scope-outline
   pass (the outlined `mtp_projection_output` *returns* `out_flat`); an
   expansion's discarded return leaves no kept fact, and a wrapper that
   rebuilds the view from the param breaks the capture (the scope
   degrades to an InOut param).

The landing shape clears all three with one wrapper recipe: the **void
test wrapper** (blocker 1 — pins `return_types=[]` like the AST
baseline), the **bare return** (blocker 2 — no value crosses, so no
alias-let and no typed call-result contract), and the **kept dead
assign-through** (blocker 3 — the dead let preserves the statement the
outline pass captures). Landed mirrored (both corpora): IR rung
tier-1 `EQUAL` on the module, `EQUAL_CANONICAL` on both consuming
entrances, full sweep green; the module's entrance-parity record is
pinned `DIFFER` on the known extent-fold class and the device golden
is paid (see the ladder's divergence classes).
