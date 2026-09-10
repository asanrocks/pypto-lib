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
  FlattenCallExpr) and re-compare, converging to `EQUAL_CANONICAL`.
  Both verdicts are equally green — the tier is diagnostic, not severity:
  boundary refactors are *expected* to land `EQUAL_CANONICAL` (internal
  boundaries are soft by design). Every other module's `__main__` builds
  as inventory only. Consequences:

  - `pl.jit.inline` boundaries are **soft**: tier 2 inlines them into the
    entry on both sides and drops the dead standalones, so the corpus may
    merge, split, or drop them as long as the inlined entry converges.
    The manual-inline recipe (validated on `qkv_proj_rope`, 2026-09-09):
    flip the callee to `@pl.expand` (the body emits at each call site;
    the flat ABI dissolves and packs may cross the edge), make the
    trailing return **bare** (a discarded return value is emitted as a
    bare-Var `EvalStmt` that survives the cleanup prefix), and reference
    group fields directly (`w.wq_a`, `out.q`) instead of unpacking (the
    instrumented unpack emits one copy-let per field, which nothing in
    the prefix folds).
  - Module groupings, single-layer test wrappers, and their `__main__`
    entrances are unconstrained by the gate (the device CI owns them).
  - A programmatic coverage check enforces that the entrance set
    exercises every kernel: each baseline function must be
    entrance-reachable or an exempt wrapper whose callees are covered
    (fixpoint; a genuine gap fails the gate by name).
- **Semantics rung** (`check_entrance_parity.py` + the device goldens):
  `tracing-v4-pro` against the frozen AST corpus, post-pass. This is the
  anchor that makes the middle corpus *maintained*, not frozen.

**Mirroring protocol.** A structural refactor whose canonical form still
differs (e.g. pure-let order inside a loop) may be *mirrored into the
tracing corpus* instead of weakening the canonicalizer. The unit then
verifies as:

1. apply the same source change to both corpora → the IR rung must be
   tier-1 `EQUAL` (the corpora stay in lockstep);
2. refresh the touched module's entrance-parity record
   (`check_entrance_parity.py --module <m> --refresh`) → an `EQUAL`
   module must stay `EQUAL`; a pinned-`DIFFER` module must keep a
   byte-identical diff detail (no new divergence vs AST). Where neither
   can see, the device golden is owed.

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

## Parked units (attempted, reverted, root-caused)

**`mtp_projection` (parked 2026-09-10).** The jit.inline → expansion
conversion reverts cleanly but cannot land today; three compared facts
block every wrapper shape (probed exhaustively — bare-return impl,
value-crossing impl, view-rebuilding wrapper):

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

Unlock conditions, any one of which reopens the unit: the pipeline
folding crossing alias-lets; the pinning rule aligning with the parser's
(expr-extent types treated as inexpressible); or an explicit
wrapper/entrance pattern landing upstream that reproduces the untyped
call result. The module's entrance-parity record re-verified EQUAL after
the revert.
