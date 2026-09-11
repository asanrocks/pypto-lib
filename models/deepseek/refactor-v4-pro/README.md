# refactor-v4-pro — the frozen optimization reference

**This corpus is frozen.** It is not the active refactor target and it is
not verified anymore. Its role is the *backlog*: the committed source
improvements here are being re-ported, unit by unit, into
`models/deepseek/v4-pro-refactored` — with fresh judgment, because many of
the source shapes here were contorted by the retired verifier's
convergence constraints (bare-return discipline, raw-flats returns, kept
dead lets), not by taste.

## How verification works now

See `scripts/model-verify/README.md` — the sole method. In brief: the
refactored corpus is verified against `v4-pro-baseline` through the
RAW/OPT/PTOAS ladder (`scripts/model-verify/verify.py`); the baseline is
trusted via device goldens; a structural divergence the ladder cannot
absorb is resolved by mirroring into the baseline and re-goldening it.

The verification ladder this README used to document — the IR-edge oracle
(`check_refactor_parity.py`), the entrance-parity records, the tier-2
canonicalizer folds, the mirroring-with-refresh protocol — is retired
(2026-09-11). Git history keeps the full record, including the recipe
knowledge bank (statement-seam rules, the jit-shim hop, the
trailing-return discipline) under this path.

## What is in here to port

The landed optimizations, roughly in dependency order (see `git log --oneline
-- models/deepseek/refactor-v4-pro` for the authoritative list):

- `packs.py`, `tensor_pack.py` — the dataclass ABI vocabulary and the
  generated layer views (`layer_view` over stacks/view pack pairs).
- `layering.py` — per-layer weight views over the stacked FWD tensors;
  `rank_dispatch.py` — the generic L3 rank loop.
- The leaf flips: `rmsnorm`, `qkv_proj_rope`, `hc_pre`, `hc_post`,
  `hc_head`, the compressors, the sparse-attention leaves — as
  `@pl.expand` entrances with knobs.
- The indexer drivers (`decode_indexer`, `prefill_indexer` via the
  jit-shim hop) and the attention drivers.
- The FWD drivers over the step vocabulary (`swa_step`/`csa_step`/
  `hca_step` expansions) and the pack-crossing edges.
