# refactor-v4-pro — the active refactor corpus

The **refactored** half of the live verification pair. The **baseline** is
`tracing-v4-pro` (trusted via device goldens).

Verification is `scripts/model-verify/verify.py` — the sole method. Every
commit here must verify green against the baseline through the
RAW / OPT / PTOAS ladder. When a change is intended but structurally
unabsorbable, mirror it into the baseline, re-run the goldens, and re-run
the verifier — the corpora stay in lockstep. See
`scripts/model-verify/README.md` for the full strategy.

## The source-level mechanisms

All transparent to the collected IR (the old README's full record — the
IR seam rules, the manual-inline recipe, the parked-unit root-causes —
lives in git history under this path; it documented the retired
verifier's constraints, several of which no longer bind):

- **`packs.py`** — the dataclass ABI vocabulary, model-agnostic. Kernel
  signatures stay flat; a pack is the source-level grouping above that
  ABI, constructed from flat parameters, unpacked at call sites with
  `*pack` in field order. Nested packs flatten recursively; directions
  live in the flat signatures. Annotations state rank and dtype only
  (`Any` marks a model- or instance-dependent extent); each pack's
  docstring carries its shape contract — the module reads no config, so
  any same-shaped model shares the vocabulary. Also hosts the `Staging`
  policy dataclass (caller-tweakable staging capacity — see the capacity
  rule below).
- **`geometry.py`** — the model's EP-invariant geometry, derived from the
  config once (``D = M.hidden_size`` and friends previously appeared in
  30+ modules as host-side instantiation boilerplate). Block modules
  import the names they consume — which re-binds them in the module
  namespace, so cross-module consumers bind unchanged. Scope is
  deliberate, both directions: EP-invariant fields only (the
  expert-count family `moe`/`gate`/`expert_*` stays config-direct —
  `moe`'s import-time EP shrink is a load-bearing order), and model
  geometry only (phase extents `B`/`S`/`T` and kind-specific facts stay
  in the owning block module).
- **`quant.py`** — the shared INT8 activation-quantization vocabulary
  (the amax/scale half and the cast-ladder half), each atom an expansion
  with a jit-inline shim. It also fixes the shared-block idiom the
  corpus's extracted atoms follow — splice sharp edges included (read
  its module docstring before writing a new atom).
- **`activation.py`** — the FFN activation vocabulary (bounded SwiGLU,
  `swiglu_limited`), split out of the MoE expert chain. Config-free: the
  limit is the caller's model knob.
- **`compressor.py`** — the ratio-4 KV compressor's shared stages: the
  leading kv/score projection grid and per-token state scatter, the
  prefill write-map and rmsnorm+rope; the online-softmax fold atom
  (`online_softmax_fold`, the (mi, li, oi) accumulator step every pool
  runs per window slot); and the rmsnorm+rope tail over the pooled rows
  (`rmsnorm_rope_tail`, with two ABI hops: the decode single-block
  host-base shim and the prefill block-windowed staged-base shim), split
  out of the main/indexer compressor pair.
- **`sparse_merge.py`** — the sparse-attention shared tail: `sparse_merge`
  (online-softmax block-stats merge, sink norm, fused inverse RoPE, the
  `o_packed` pack — returns the `merge_norm` TaskId) and `sparse_oproj`
  (the back-to-back grouped INT8 output projection with its per-group
  dep chain and swept tiling policy). The attention kinds own only their
  gather, their rope-table build, and their qk/quant feeding form.
- **`schedule.py`** — the model's layer schedule in one place: the layer
  counts derived from `MODEL_CONFIG.compress_ratios`, the
  compress-ratio→attention-kind lookup, layer-id validation, and the MTP
  layer constants. The pattern check at import pins the structure the
  kernels encode as dispatch arithmetic (`layer_id < 2` swa,
  csa-even/hca-odd alternating, final csa, trailing MTP entry) to the
  config table.
- **`tensor_pack.py`** — layer views generated from pack geometry via
  `layer_view(name, Stacks, View)`, prepared over the public entrance
  foundation (`TracedCallable.from_string` + `current_trace().expand`).
- **`layering.py`** — the composite per-layer views over the stacked FWD
  tensors (`AttnHead`/`AttnOut`/`MoeView` group several blocks' operand
  views) plus the driver stacking ABI (`AttnStacks`/`MoeStacks`). The
  leaf views live with the blocks that own their geometry
  (`QkvProj` in `qkv_proj_rope`, `MoeRouter` in `gate`, the kind views in
  the attention-kind modules, `HcMixView`/`OProjView` re-exported from
  here for the generated view bodies). Its import block orders moe
  before gate — load-bearing: several drivers import layering before
  moe, and moe's import-time EP shrink must precede gate's read of the
  expert count.
- **`decode_steps.py` / `prefill_steps.py`** — the layer-step vocabulary:
  `SwaCtx`/`StepCtx` (the cross-step operand groups, keyword-constructed —
  positional construction breaks under the base/subclass field order) and
  the per-kind step expansions (attention shim + MoE, each in its own
  scope). One composition per attention kind per phase, shared by the
  packed forward drivers, the single-layer kernels and the MTP layers.
  The steps are config-free and import no attention module — they wire
  pre-built operand views (the kind views the attention-kind modules
  own). `prefill_layer_core` deliberately stays on its own per-tile
  composition — chunked prefill slices per request, a different
  granularity.
- **`moe_ring.py`** — the MoE exchange-window ring: `alloc_moe_ring()` is an
  expansion (a plain helper would leave the alloc expressions detached),
  `ring.views()` the per-rank windows; every `l3_*` orchestrator uses it.
- **`rank_dispatch.py`** — the generic L3 rank loop: every `l3_*`
  orchestrator is window allocs once, then `rank_loop(body)` running
  `body(r)` per rank.

## The kernel-body contract discipline

Two invariants hold across every traced kernel in this corpus, both
enforced or checkable by tooling in `scripts/model-verify/`:

- **Knob-only bodies.** A kernel body reads only its own contract:
  parameters, body locals, callee references, and `pl.dynamic` extent
  symbols. Module constants and config imports never appear in a body.
  `scan_config_leaks.py` AST-checks this and exits nonzero on a violation;
  run it on every refactor commit.

  **Geometry flows from operands, not defaults.** Where an operand carries
  a dimension, the body reads it with the stdlib host-side queries —
  `pl.tensor.static_shape(x)` unpacked when the operand is fully static,
  per-axis `pl.tensor.static_dim(x, i)` on a static axis of a mixed tensor
  (never `pl.tensor.dim`, which builds a staged IR extent and defeats the
  unroller). Only what no operand carries stays a trailing defaulted host
  knob: staging capacities, factorizations the caller owns (`tokens =
  batch * seq`), selection widths whose buffers the body creates
  (`idx_topk`, `cmp_topk`), and algorithm scalars. Two world rules decide
  inferability:

  - the **decode world is static-extent** — every operand dim is
    inferable;
  - the **prefill layer core is dynamic-extent** (`PREFILL_TOKENS_DYN`;
    jit-inline shims specialize per caller arg types, so cache pools
    arrive with dynamic extents) — there, capacities stay parameters but
    *weight-derived* dims stay inferable (weights are static in both
    worlds; `x_hc`'s trailing dims too).

  **Staging capacities are tuned values, stated as `Staging` policy.** A
  capacity knob (`t_max`-class) is performance-sensitive: the validated
  deployment sizing is the historical cross-regime token max, and a value
  change is a tuning decision that must be re-goldened on device — never a
  refactor side effect. The policy is reified as the `Staging` dataclass
  (`packs.py`): each block module states its single default instantiation
  (`STAGING = Staging(t_max=T_MAX)` — the module's one config read), a
  caller owning a different regime constructs its own instance and passes
  it explicitly, and the block itself owns only the cube-tile rounding of
  the stated capacity plus its token-tiling contract asserts (`hc_head`,
  `qkv_proj_rope`, `lm_head`). A plain host value: `Staging` crosses
  expansion boundaries directly, but the jit ABI takes the scalar
  (`STAGING.t_max`) — in-trace jit calls accept only facades and host
  scalars. Two hard-won edges: a capacity change can expose a hidden
  padding assumption (an internal scratch sized by the same knob but
  written `t0 + matmul_t_tile` rows — `lm_head`'s `logits_pad`, caught by
  the device golden and now defensively padded in-body), and RAW lockstep
  cannot see out-of-bounds scratch writes at all — the golden is the check
  that catches them.

  One sharp edge: a body-top host binding must not share a name with a
  loop-local rebinding in the same body — the staged-rebinding guardrail
  fires and reads before the loop go unbound (rename the geometry local,
  e.g. `n_heads`/`tokens`, as `qkv_proj_rope`/`decode_indexer` do).
- **View-only per-layer slicing.** The FWD drivers contain no hand-written
  `pl.slice` — every per-layer weight/pool view goes through the
  `layer_view` vocabulary (`attn_head`/`attn_kv`/`attn_cmp_kv`/`attn_out`/
  `layer_moe` in `layering.py`, the kind views driver-locally sliced over
  driver-local stacks packs), emitted at each call's statement position so
  the IR statement order is preserved.

One sharp edge learned the hard way: moving a stacked pool into a pack
that a driver splats (`*attn_stacks[r]`) reorders the driver's flat ABI —
arg types shift position, and the Default pipeline does **not** absorb
the reorder (RAW *and* OPT both fail). Pools that need a view without an
ABI change get a standalone single-field pool pack (`CmpKvPool`) bound
once in the driver body.

## What deliberately stays as it is

- The `l3_*` → per-rank-kernel two-level structure (device placement
  enters only through Orchestrator-role call edges — an upstream
  mechanism question, not a source-level fix).
- The `decode_*`/`prefill_*` pairs — genuinely different programs, not
  dedup targets.
- `hc_pre`'s fused vs separate-task variants — two scheduling strategies
  kept side by side on purpose.
- Fixture/golden code (`build_tensor_specs`, `golden_*`) — the
  device-validation surface, not the refactor surface.
- The prefill attention kinds' qkv head (hc_pre → rms → rope-rows →
  qkv, verbatim across csa/hca/swa) — the natural next extraction, but
  it needs the attention-block-class design first: who owns the
  callable set at the hop (each attention shim hardcodes it today) and
  how the pack fields cross the jit-inline ABI (the hop is flat; the
  packs would be rebuilt inside it, duplicating the attention shims'
  pack construction). The csa/hca indices build (the swa-window +
  cmp-topk row assembly) shares the same shape and the same deferral.
- The W8A8 K-pipelined GEMM idiom (~30 sites) — each site's loop
  scaffolding (spmd nesting, tiles, pipeline stages) is its block's own
  scheduling decision; extracting it means owning the loop. Deferred to
  a future GEMM block.
