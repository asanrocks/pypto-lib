# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""DeepSeek-V4 CSA (Compressed Sparse Attention) decode orchestration.

This standalone harness targets the ratio-4 compression step used by the current
workflow checkpoint. It composes:

- hc_pre
- qkv_proj_rope
- main compressor (ratio=4, rotate=False)
- inner compressor (ratio=4, rotate=True)
- indexer
- sparse_attn (with fused grouped o_proj)
- hc_post

The helper stack in this repo has already moved to the refreshed v4 contracts:
q_proj runs through the W8A8 path, sparse_attn owns grouped o_proj, and the
indexer consumes a prepared `idx_kv_cache` instead of owning the inner
compressor itself. This file aligns to that stack instead of the older draft
surface.
"""


from typing import Any
from collections.abc import Callable
import dataclasses

import pypto.language as pl
from golden import TensorSpec

from packs import (
    CmpState,
    CmpWeights,
    CsaSlots,
    HcMix,
    IdxKv,
    IdxWeights,
    KvPools,
    OProj,
    Pack,
    QkvRope,
    SeqMeta,
)
from config import (
    FLASH as M,
    DECODE_BATCH,
    DECODE_SEQ,
    BLOCK_SIZE,
    C4A_COMPRESSOR_BLOCK_SIZE,
    DECODE_CMP_BLOCK_NUM,
    DECODE_IDX_BLOCK_NUM,
    DECODE_ORI_BLOCK_NUM,
    IDX_CACHE_MAX_BLOCKS,
    KV_CMP_MAX_BLOCKS,
    KV_ORI_MAX_BLOCKS,
    KV_ORI_TABLE_MAX_BLOCKS,
    INT8_SCALE_MAX,
    INT8_AMAX_EPS,
)
from decode_compressor_ratio4 import compressor_ratio4_shim
from hc_post import hc_post_shim
from hc_pre import hc_pre
from decode_indexer import indexer_shim
from qkv_proj_rope import qkv_proj_rope_shim
from rmsnorm import rms_norm_shim
from decode_sparse_attn import sparse_attn_shim

# model geometry — the EP-invariant core from the one owner (geometry.py);
# the instantiation below binds only this module's phase/kind facts.
from geometry import (
    D,
    EPS,
    H,
    HALF_ROPE,
    HC_DIM,
    HC_MULT,
    HEAD_DIM,
    IDX_HEAD_DIM,
    IDX_N_HEADS,
    MAX_SEQ_LEN,
    MIX_HC,
    O_GROUPS,
    O_GROUP_IN,
    O_LORA,
    Q_LORA,
    ROPE_HEAD_DIM,
    WIN,
)

B = DECODE_BATCH
S = DECODE_SEQ
T = B * S
INDEXER_SCORE_LEN = MAX_SEQ_LEN // 4

# kernel-local
COMPRESS_RATIO = 4
OVERLAP = COMPRESS_RATIO == 4
COFF = 1 + int(OVERLAP)
MAIN_OUT_DIM = COFF * HEAD_DIM
MAIN_STATE_DIM = 2 * MAIN_OUT_DIM
MAIN_STATE_BLOCK_SIZE = C4A_COMPRESSOR_BLOCK_SIZE
MAIN_STATE_PHYSICAL_BLOCKS = 65
MAIN_STATE_MAX_BLOCKS = (MAX_SEQ_LEN + MAIN_STATE_BLOCK_SIZE - 1) // MAIN_STATE_BLOCK_SIZE
MAIN_STATE_BLOCK_NUM = MAIN_STATE_PHYSICAL_BLOCKS
INNER_OUT_DIM = COFF * IDX_HEAD_DIM
INNER_STATE_DIM = 2 * INNER_OUT_DIM
INNER_STATE_BLOCK_SIZE = C4A_COMPRESSOR_BLOCK_SIZE
INNER_STATE_PHYSICAL_BLOCKS = 65
INNER_STATE_MAX_BLOCKS = (MAX_SEQ_LEN + INNER_STATE_BLOCK_SIZE - 1) // INNER_STATE_BLOCK_SIZE
INNER_STATE_BLOCK_NUM = INNER_STATE_PHYSICAL_BLOCKS
IDX_CACHE_BLOCK_NUM = DECODE_IDX_BLOCK_NUM
ORI_MAX_BLOCKS = KV_ORI_MAX_BLOCKS
ORI_TABLE_MAX_BLOCKS = KV_ORI_TABLE_MAX_BLOCKS
ORI_BLOCK_NUM = DECODE_ORI_BLOCK_NUM
CMP_MAX_BLOCKS = KV_CMP_MAX_BLOCKS
CMP_BLOCK_NUM = DECODE_CMP_BLOCK_NUM


@dataclasses.dataclass(frozen=True)
class Layout:
    """The kind's cache/pool geometry, as one object.

    The composition tier (decode_layer, decode_fwd) consumes this
    instead of importing the module constants individually; the CAPS
    names above stay bound for this module's own fixtures. The values
    derive exactly as before -- the object only groups them.
    """
    compress_ratio: int
    main_out_dim: int
    main_state_dim: int
    main_state_block_size: int
    main_state_block_num: int
    main_state_max_blocks: int
    inner_out_dim: int
    inner_state_dim: int
    inner_state_block_size: int
    inner_state_block_num: int
    inner_state_max_blocks: int
    idx_cache_block_num: int
    idx_cache_max_blocks: int
    cmp_block_num: int
    cmp_max_blocks: int


LAYOUT = Layout(
    compress_ratio=COMPRESS_RATIO,
    main_out_dim=MAIN_OUT_DIM,
    main_state_dim=MAIN_STATE_DIM,
    main_state_block_size=MAIN_STATE_BLOCK_SIZE,
    main_state_block_num=MAIN_STATE_BLOCK_NUM,
    main_state_max_blocks=MAIN_STATE_MAX_BLOCKS,
    inner_out_dim=INNER_OUT_DIM,
    inner_state_dim=INNER_STATE_DIM,
    inner_state_block_size=INNER_STATE_BLOCK_SIZE,
    inner_state_block_num=INNER_STATE_BLOCK_NUM,
    inner_state_max_blocks=INNER_STATE_MAX_BLOCKS,
    idx_cache_block_num=IDX_CACHE_BLOCK_NUM,
    idx_cache_max_blocks=IDX_CACHE_MAX_BLOCKS,
    cmp_block_num=CMP_BLOCK_NUM,
    cmp_max_blocks=CMP_MAX_BLOCKS,
)

# tiling
CSA_WB_TOKEN_TILE = 8


# ---- the kind's per-layer operand contract (the kind view) ----
#
# One CSA kind-layer's operand groups, as the composition tier (decode_steps,
# the FWD drivers) slices them off the stacked ABI or builds them from flat
# operands. The block owns this geometry: these are the intermediate tensor
# shapes the attention kind itself defines (see the module's constants above).


@dataclasses.dataclass(frozen=True)
class CsaMainCmp(Pack):
    """One CSA kind-layer's main compressor weights (concrete decode geometry)."""

    wkv: pl.Tensor[[MAIN_OUT_DIM, D], pl.BF16]
    wgate: pl.Tensor[[MAIN_OUT_DIM, D], pl.BF16]
    ape: pl.Tensor[[COMPRESS_RATIO, MAIN_OUT_DIM], pl.FP32]
    norm_w: pl.Tensor[[HEAD_DIM], pl.BF16]


@dataclasses.dataclass(frozen=True)
class CsaIdxW(Pack):
    """One CSA kind-layer's indexer weights (concrete decode geometry)."""

    wq_b: pl.Tensor[[Q_LORA, IDX_N_HEADS * IDX_HEAD_DIM], pl.INT8]
    wq_b_scale: pl.Tensor[[IDX_N_HEADS * IDX_HEAD_DIM], pl.FP32]
    weights_proj: pl.Tensor[[D, IDX_N_HEADS], pl.BF16]
    hadamard_idx: pl.Tensor[[IDX_HEAD_DIM, IDX_HEAD_DIM], pl.BF16]


@dataclasses.dataclass(frozen=True)
class CsaInnerCmp(Pack):
    """One CSA kind-layer's inner compressor weights (concrete decode geometry)."""

    wkv: pl.Tensor[[INNER_OUT_DIM, D], pl.BF16]
    wgate: pl.Tensor[[INNER_OUT_DIM, D], pl.BF16]
    ape: pl.Tensor[[COMPRESS_RATIO, INNER_OUT_DIM], pl.FP32]
    norm_w: pl.Tensor[[IDX_HEAD_DIM], pl.BF16]


@dataclasses.dataclass(frozen=True)
class CsaKindView(Pack):
    """One CSA kind-layer's operand groups (block tables joined at the call)."""

    main_w: CsaMainCmp
    main_state: pl.Tensor[[MAIN_STATE_BLOCK_NUM, MAIN_STATE_BLOCK_SIZE, MAIN_STATE_DIM], pl.FP32]
    idx_w: CsaIdxW
    inner_w: CsaInnerCmp
    inner_state: pl.Tensor[[INNER_STATE_BLOCK_NUM, INNER_STATE_BLOCK_SIZE, INNER_STATE_DIM], pl.FP32]


@pl.expand
def attention_csa(
    hc_pre_fn: Callable[..., Any],
    rms_fn: Callable[..., Any],
    qkv_fn: Callable[..., Any],
    compressor_fn: Callable[..., Any],
    indexer_fn: Callable[..., Any],
    sparse_attn_fn: Callable[..., Any],
    hc_post_fn: Callable[..., Any],
    x_hc: pl.Tensor[[T, HC_MULT, D], pl.FP32],
    hc: HcMix,
    qkv: QkvRope,
    cmp_w: CmpWeights,
    cmp_state: CmpState,
    idx_w: IdxWeights,
    inner_w: CmpWeights,
    inner_state: CmpState,
    pools: KvPools,
    idx: IdxKv,
    slots: CsaSlots,
    meta: SeqMeta,
    attn_sink: pl.Tensor[[H], pl.FP32],
    o: OProj,
    x_out: pl.Tensor[[T, HC_MULT, D], pl.FP32],
    batch: int =B,
    seq: int =S,
    score_len: int =INDEXER_SCORE_LEN,
    wb_token_tile: int =CSA_WB_TOKEN_TILE,
):
    """The CSA (ratio-4) decode attention block, as an expansion entrance
    (the jit-shim hop over nested expansion callees).

    An expansion body cannot call another expansion (one expansion at a
    time per trace), so the seven leaf blocks arrive as LEADING CALLABLE
    ARGS — jit-inline hops whose own sub-kernel traces get fresh expansion
    contexts (the ``decode_indexer`` pattern; the indexer hop threads its
    own ``_compressor_shim`` internally, so the two-level shim chain
    resolves inside the hop). The tier-2 cleanup prefix inlines every hop
    away, so the net inlined program is the fully flattened block. The
    value parameters are the block's operand groups — ``HcMix``/
    ``QkvRope``/``CmpWeights``/``CmpState``/``IdxWeights``/``IdxKv``/
    ``KvPools``/``CsaSlots``/``SeqMeta``/``OProj`` — packs cross the
    expansion edge and the body references fields directly.

    Contract: ``x_hc``/``x_out`` are ``[tokens, hc_mult, d]`` FP32;
    ``cmp_w``/``cmp_state`` are the ratio-4 main compressor (overlap=True),
    ``inner_w``/``inner_state`` its inner idx-head compressor, ``idx_w``/
    ``idx`` the lightweight indexer and its quantized KV pool. The geometry
    is read from the operand groups' static shapes (``compress_ratio`` from
    ``cmp_w.ape``'s row count, the cache layouts from ``pools``);
    ``batch``/``seq`` stay host knobs (the ``tokens = batch * seq``
    factorization) and ``score_len`` is the indexer's output-width contract
    (the score buffers are created here, not passed in). Staged contract:
    ``tokens == batch * seq``, ``tokens % 8 == 0``.
    """
    tokens, hc_mult, d = pl.tensor.static_shape(x_hc)
    h = pl.tensor.static_dim(attn_sink, 0)
    head_dim = pl.tensor.static_dim(qkv.wkv, 1)
    rope_dim = pl.tensor.static_dim(qkv.freqs_cos, 1)
    q_lora = pl.tensor.static_dim(qkv.wq_a, 1)
    idx_head_dim = pl.tensor.static_dim(idx_w.hadamard_idx, 0)
    compress_ratio = pl.tensor.static_dim(cmp_w.ape, 0)
    block_num = pl.tensor.static_dim(pools.kv_cache, 0)
    cmp_block_num = pl.tensor.static_dim(pools.cmp_kv, 0)
    block_size = pl.tensor.static_dim(pools.kv_cache, 1)
    half_rope = rope_dim // 2
    x_mixed = pl.create_tensor([tokens, d], dtype=pl.BF16)
    post_t = pl.create_tensor([tokens, hc_mult], dtype=pl.FP32)
    comb_t = pl.create_tensor([tokens, hc_mult * hc_mult], dtype=pl.FP32)
    hc_pre_fn(x_hc, hc.fn, hc.scale, hc.base, x_mixed, post_t, comb_t)

    rope_cos_t = pl.create_tensor([tokens, rope_dim], dtype=pl.BF16)
    rope_sin_t = pl.create_tensor([tokens, rope_dim], dtype=pl.BF16)
    step_cos = pl.create_tensor([batch, half_rope], dtype=pl.FP32)
    step_sin = pl.create_tensor([batch, half_rope], dtype=pl.FP32)
    with pl.at(level=pl.Level.CORE_GROUP, name_hint="csa_rope_step"):
        for b in pl.range(batch):
            first_t = b * seq
            first_pos_b = pl.read(meta.position_ids, [first_t])
            step_pos_b = pl.cast(first_pos_b, pl.INDEX)
            for s in pl.range(seq):
                t = b * seq + s
                pos_b = pl.cast(pl.read(meta.position_ids, [t]), pl.INDEX)
                cos_row = pl.cast(qkv.freqs_cos[pos_b : pos_b + 1, 0 : rope_dim], target_type=pl.FP32)
                sin_row = pl.cast(qkv.freqs_sin[pos_b : pos_b + 1, 0 : rope_dim], target_type=pl.FP32)
                rope_cos_t[t : t + 1, 0 : rope_dim] = pl.cast(cos_row, target_type=pl.BF16)
                rope_sin_t[t : t + 1, 0 : rope_dim] = pl.cast(sin_row, target_type=pl.BF16)
            step_cos[b : b + 1, 0 : half_rope] = pl.cast(qkv.freqs_cos[step_pos_b : step_pos_b + 1, 0 : half_rope], target_type=pl.FP32)
            step_sin[b : b + 1, 0 : half_rope] = pl.cast(qkv.freqs_sin[step_pos_b : step_pos_b + 1, 0 : half_rope], target_type=pl.FP32)

    cmp_cos = pl.create_tensor([batch, half_rope], dtype=pl.FP32)
    cmp_sin = pl.create_tensor([batch, half_rope], dtype=pl.FP32)
    with pl.at(level=pl.Level.CORE_GROUP, name_hint="csa_cmp_rope"):
        for b in pl.range(batch):
            first_t = b * seq
            first_pos_b = pl.read(meta.position_ids, [first_t])
            cmp_offset_b = compress_ratio - (first_pos_b % compress_ratio)
            cmp_pos_b = pl.cast(first_pos_b + cmp_offset_b - compress_ratio, pl.INDEX)
            cmp_cos[b : b + 1, 0 : half_rope] = pl.cast(qkv.freqs_cos[cmp_pos_b : cmp_pos_b + 1, 0 : half_rope], target_type=pl.FP32)
            cmp_sin[b : b + 1, 0 : half_rope] = pl.cast(qkv.freqs_sin[cmp_pos_b : cmp_pos_b + 1, 0 : half_rope], target_type=pl.FP32)

    x_normed_t = pl.create_tensor([tokens, d], dtype=pl.BF16)
    rms_tid = rms_fn(x_mixed, qkv.attn_norm_w, x_normed_t)
    # rms_norm fans out to qr_proj_matmul (critical path), kv_proj_matmul, kv_score_proj
    # and weights_proj. The latter three take this barrier instead of racing the first:
    # the dummy resolves one hop after rms_norm, so qr_proj_matmul is dispatched first.
    late_dep = pl.system.task_dummy(deps=[rms_tid])
    q = pl.create_tensor([tokens, h, head_dim], dtype=pl.BF16)
    kv = pl.create_tensor([tokens, head_dim], dtype=pl.BF16)
    qr = pl.create_tensor([tokens, q_lora], dtype=pl.INT8)
    qr_scale = pl.create_tensor([tokens, 1], dtype=pl.FP32)
    qkv_fn(
        x_normed_t, qkv.wq_a, qkv.wq_b, qkv.wq_b_scale, qkv.wkv,
        rope_cos_t, rope_sin_t,
        qkv.gamma_cq, qkv.gamma_ckv,
        q, kv, qr, qr_scale,
        late_dep,
    )

    kv_cache_flat = pl.reshape(pools.kv_cache, [block_num * block_size, head_dim])
    for wb_blk in pl.spmd(tokens // wb_token_tile, name_hint="csa_cache_writeback"):
        wb_t0 = wb_blk * wb_token_tile
        for write_dt in pl.range(wb_token_tile):
            write_t = wb_t0 + write_dt
            write_row_i64 = pl.read(slots.ori_slot_mapping, [write_t])
            if write_row_i64 >= 0:
                write_row = pl.cast(write_row_i64, pl.INDEX)
                kv_cache_flat[write_row : write_row + 1, 0 : head_dim] = kv[write_t : write_t + 1, 0 : head_dim]

    x_normed = pl.reshape(x_normed_t, [batch, seq, d])
    cmp_out = pl.create_tensor([batch, seq, head_dim], dtype=pl.FP32)
    position_ids_bsd = pl.reshape(meta.position_ids, [batch, seq])
    cmp_slot_mapping_bsd = pl.reshape(slots.cmp_slot_mapping, [batch, seq])
    idx_slot_mapping_bsd = pl.reshape(slots.idx_slot_mapping, [batch, seq])
    state_slot_mapping_bsd = pl.reshape(slots.state_slot_mapping, [batch, seq])
    inner_state_slot_mapping_bsd = pl.reshape(slots.inner_state_slot_mapping, [batch, seq])
    # Bind the hop's call before the reshape: InlineFunctions only splices a
    # call that is the direct RHS of a binding — a call nested inside
    # ``pl.reshape(...)`` survives as a standalone function.
    cmp_out_flat = compressor_fn(
        x_normed, cmp_out,
        cmp_state.state, cmp_state.block_table,
        cmp_w.wkv, cmp_w.wgate, cmp_w.ape, cmp_w.norm_w,
        cmp_cos, cmp_sin, pools.cmp_kv,
        position_ids_bsd, cmp_slot_mapping_bsd, state_slot_mapping_bsd,
        late_dep,
    )
    cmp_out = pl.reshape(cmp_out_flat, [batch, seq, head_dim])

    idx_kv_unused = pl.create_tensor([batch, seq, idx_head_dim], dtype=pl.FP32)
    idx_score_unused = pl.create_tensor([batch, seq, score_len], dtype=pl.FP32)
    idx_topk_full = pl.create_tensor([batch, seq, score_len], dtype=pl.INT32)
    indexer_fn(
        x_normed, qr, qr_scale, idx_w.wq_b, idx_w.wq_b_scale,
        idx_w.weights_proj, step_cos, step_sin, idx_w.hadamard_idx,
        idx_kv_unused, inner_state.state, inner_state.block_table,
        inner_w.wkv, inner_w.wgate, inner_w.ape, inner_w.norm_w,
        idx.cache, idx.scale, idx.block_table,
        idx_score_unused, idx_topk_full,
        position_ids_bsd, idx_slot_mapping_bsd, inner_state_slot_mapping_bsd,
        meta.kv_seq_lens, pl.cast(0, pl.INT32), late_dep,
    )

    # sparse_attn now folds the compressed-slot masking + valid-block flags in from
    # the raw indexer topk + position, so pass those directly.
    idx_topk_flat = pl.reshape(idx_topk_full, [tokens, score_len])
    position_ids_t1 = pl.reshape(meta.position_ids, [tokens, 1])

    attn_out = pl.create_tensor([tokens, d], dtype=pl.BF16)
    # Flatten the paged caches to rows: the sparse-attn block contracts over flat
    # KV rows; pool capacity stays here with the cache owner.
    kv_cache_flat = pl.reshape(pools.kv_cache, [block_num * block_size, head_dim])
    cmp_kv_flat = pl.reshape(pools.cmp_kv, [cmp_block_num * block_size, head_dim])
    sparse_attn_fn(
        q, kv_cache_flat, slots.window_swa_indices,
        cmp_kv_flat, pools.cmp_block_table, idx_topk_flat, position_ids_t1,
        attn_sink, rope_cos_t, rope_sin_t,
        o.wo_a, o.wo_b, o.wo_b_scale, attn_out,
    )

    hc_post_fn(attn_out, x_hc, post_t, comb_t, x_out)
    # The trailing value return is a compared fact: at a discarded call site
    # it materializes as the bare-Var EvalStmt the inlined jit-inline
    # baseline leaves behind (the manual-inline recipe), so it must NOT be
    # dropped to a bare return.
    return x_out


@pl.jit.inline
def attention_csa_shim(
    x_hc: pl.Tensor[[T, HC_MULT, D], pl.FP32],
    hc_attn_fn: pl.Tensor[[MIX_HC, HC_DIM], pl.FP32],
    hc_attn_scale: pl.Tensor[[3], pl.FP32],
    hc_attn_base: pl.Tensor[[MIX_HC], pl.FP32],
    attn_norm_w: pl.Tensor[[D], pl.BF16],
    wq_a: pl.Tensor[[D, Q_LORA], pl.BF16],
    wq_b: pl.Tensor[[Q_LORA, H * HEAD_DIM], pl.INT8],
    wq_b_scale: pl.Tensor[[H * HEAD_DIM], pl.FP32],
    wkv: pl.Tensor[[D, HEAD_DIM], pl.BF16],
    gamma_cq: pl.Tensor[[Q_LORA], pl.BF16],
    gamma_ckv: pl.Tensor[[HEAD_DIM], pl.BF16],
    freqs_cos: pl.Tensor[[MAX_SEQ_LEN, ROPE_HEAD_DIM], pl.BF16],
    freqs_sin: pl.Tensor[[MAX_SEQ_LEN, ROPE_HEAD_DIM], pl.BF16],
    cmp_wkv: pl.Tensor[[MAIN_OUT_DIM, D], pl.BF16],
    cmp_wgate: pl.Tensor[[MAIN_OUT_DIM, D], pl.BF16],
    cmp_ape: pl.Tensor[[COMPRESS_RATIO, MAIN_OUT_DIM], pl.FP32],
    cmp_norm_w: pl.Tensor[[HEAD_DIM], pl.BF16],
    compress_state: pl.Tensor[[MAIN_STATE_BLOCK_NUM, MAIN_STATE_BLOCK_SIZE, MAIN_STATE_DIM], pl.FP32],
    compress_state_block_table: pl.Tensor[[B, MAIN_STATE_MAX_BLOCKS], pl.INT32],
    idx_wq_b: pl.Tensor[[Q_LORA, IDX_N_HEADS * IDX_HEAD_DIM], pl.INT8],
    idx_wq_b_scale: pl.Tensor[[IDX_N_HEADS * IDX_HEAD_DIM], pl.FP32],
    weights_proj: pl.Tensor[[D, IDX_N_HEADS], pl.BF16],
    hadamard_idx: pl.Tensor[[IDX_HEAD_DIM, IDX_HEAD_DIM], pl.BF16],
    inner_wkv: pl.Tensor[[INNER_OUT_DIM, D], pl.BF16],
    inner_wgate: pl.Tensor[[INNER_OUT_DIM, D], pl.BF16],
    inner_ape: pl.Tensor[[COMPRESS_RATIO, INNER_OUT_DIM], pl.FP32],
    inner_norm_w: pl.Tensor[[IDX_HEAD_DIM], pl.BF16],
    inner_compress_state: pl.Tensor[[INNER_STATE_BLOCK_NUM, INNER_STATE_BLOCK_SIZE, INNER_STATE_DIM], pl.FP32],
    inner_compress_state_block_table: pl.Tensor[[B, INNER_STATE_MAX_BLOCKS], pl.INT32],
    kv_cache: pl.Tensor[[ORI_BLOCK_NUM, BLOCK_SIZE, 1, HEAD_DIM], pl.BF16],
    cmp_kv: pl.Tensor[[CMP_BLOCK_NUM, BLOCK_SIZE, 1, HEAD_DIM], pl.BF16],
    cmp_block_table: pl.Tensor[[B, CMP_MAX_BLOCKS], pl.INT32],
    idx_kv_cache: pl.Tensor[[IDX_CACHE_BLOCK_NUM, BLOCK_SIZE, 1, IDX_HEAD_DIM], pl.INT8],
    idx_kv_scale: pl.Tensor[[IDX_CACHE_BLOCK_NUM, BLOCK_SIZE, 1, 1], pl.FP32],
    idx_block_table: pl.Tensor[[B, IDX_CACHE_MAX_BLOCKS], pl.INT32],
    ori_slot_mapping: pl.Tensor[[T], pl.INT64],
    window_swa_indices: pl.Tensor[[T, WIN], pl.INT32],
    window_swa_lens: pl.Tensor[[T], pl.INT32],
    cmp_slot_mapping: pl.Tensor[[T], pl.INT64],
    idx_slot_mapping: pl.Tensor[[T], pl.INT64],
    state_slot_mapping: pl.Tensor[[T], pl.INT64],
    inner_state_slot_mapping: pl.Tensor[[T], pl.INT64],
    position_ids: pl.Tensor[[T], pl.INT32],
    kv_seq_lens: pl.Tensor[[B], pl.INT32],
    attn_sink: pl.Tensor[[H], pl.FP32],
    wo_a: pl.Tensor[[O_GROUPS, O_LORA, O_GROUP_IN], pl.BF16],
    wo_b: pl.Tensor[[D, O_GROUPS * O_LORA], pl.INT8],
    wo_b_scale: pl.Tensor[[D], pl.FP32],
    x_out: pl.Tensor[[T, HC_MULT, D], pl.FP32],
):
    """The jit-inline ABI hop over the ``attention_csa`` expansion.

    For traced bodies that must call the block through a callable
    argument (the FWD driver's step expansions) — an expansion body
    cannot call another expansion, but it can call this jit-inline hop,
    whose own sub-kernel trace gets a fresh expansion context. The
    tier-2 cleanup prefix inlines the hop away. The flat parameters are
    the historical jit-inline ABI verbatim; the packs are built here —
    the hop's flat ABI cannot carry them, the expansion edge can.
    """
    attention_csa(
        hc_pre, rms_norm_shim, qkv_proj_rope_shim, compressor_ratio4_shim, indexer_shim, sparse_attn_shim, hc_post_shim,
        x_hc,
        HcMix(hc_attn_fn, hc_attn_scale, hc_attn_base),
        QkvRope(attn_norm_w, wq_a, wq_b, wq_b_scale, wkv, gamma_cq, gamma_ckv, freqs_cos, freqs_sin),
        CmpWeights(cmp_wkv, cmp_wgate, cmp_ape, cmp_norm_w),
        CmpState(compress_state, compress_state_block_table),
        IdxWeights(idx_wq_b, idx_wq_b_scale, weights_proj, hadamard_idx),
        CmpWeights(inner_wkv, inner_wgate, inner_ape, inner_norm_w),
        CmpState(inner_compress_state, inner_compress_state_block_table),
        KvPools(kv_cache, cmp_kv, cmp_block_table),
        IdxKv(idx_kv_cache, idx_kv_scale, idx_block_table),
        CsaSlots(
            ori_slot_mapping, window_swa_indices, window_swa_lens,
            cmp_slot_mapping, idx_slot_mapping, state_slot_mapping, inner_state_slot_mapping,
        ),
        SeqMeta(position_ids, kv_seq_lens),
        attn_sink,
        OProj(wo_a, wo_b, wo_b_scale),
        x_out,
    )
    return x_out


@pl.jit
def attention_csa_test(
    x_hc: pl.Tensor[[T, HC_MULT, D], pl.FP32],
    hc_attn_fn: pl.Tensor[[MIX_HC, HC_DIM], pl.FP32],
    hc_attn_scale: pl.Tensor[[3], pl.FP32],
    hc_attn_base: pl.Tensor[[MIX_HC], pl.FP32],
    attn_norm_w: pl.Tensor[[D], pl.BF16],
    wq_a: pl.Tensor[[D, Q_LORA], pl.BF16],
    wq_b: pl.Tensor[[Q_LORA, H * HEAD_DIM], pl.INT8],
    wq_b_scale: pl.Tensor[[H * HEAD_DIM], pl.FP32],
    wkv: pl.Tensor[[D, HEAD_DIM], pl.BF16],
    gamma_cq: pl.Tensor[[Q_LORA], pl.BF16],
    gamma_ckv: pl.Tensor[[HEAD_DIM], pl.BF16],
    freqs_cos: pl.Tensor[[MAX_SEQ_LEN, ROPE_HEAD_DIM], pl.BF16],
    freqs_sin: pl.Tensor[[MAX_SEQ_LEN, ROPE_HEAD_DIM], pl.BF16],
    cmp_wkv: pl.Tensor[[MAIN_OUT_DIM, D], pl.BF16],
    cmp_wgate: pl.Tensor[[MAIN_OUT_DIM, D], pl.BF16],
    cmp_ape: pl.Tensor[[COMPRESS_RATIO, MAIN_OUT_DIM], pl.FP32],
    cmp_norm_w: pl.Tensor[[HEAD_DIM], pl.BF16],
    compress_state: pl.Tensor[[MAIN_STATE_BLOCK_NUM, MAIN_STATE_BLOCK_SIZE, MAIN_STATE_DIM], pl.FP32],
    compress_state_block_table: pl.Tensor[[B, MAIN_STATE_MAX_BLOCKS], pl.INT32],
    idx_wq_b: pl.Tensor[[Q_LORA, IDX_N_HEADS * IDX_HEAD_DIM], pl.INT8],
    idx_wq_b_scale: pl.Tensor[[IDX_N_HEADS * IDX_HEAD_DIM], pl.FP32],
    weights_proj: pl.Tensor[[D, IDX_N_HEADS], pl.BF16],
    hadamard_idx: pl.Tensor[[IDX_HEAD_DIM, IDX_HEAD_DIM], pl.BF16],
    inner_wkv: pl.Tensor[[INNER_OUT_DIM, D], pl.BF16],
    inner_wgate: pl.Tensor[[INNER_OUT_DIM, D], pl.BF16],
    inner_ape: pl.Tensor[[COMPRESS_RATIO, INNER_OUT_DIM], pl.FP32],
    inner_norm_w: pl.Tensor[[IDX_HEAD_DIM], pl.BF16],
    inner_compress_state: pl.Tensor[[INNER_STATE_BLOCK_NUM, INNER_STATE_BLOCK_SIZE, INNER_STATE_DIM], pl.FP32],
    inner_compress_state_block_table: pl.Tensor[[B, INNER_STATE_MAX_BLOCKS], pl.INT32],
    kv_cache: pl.InOut[pl.Tensor[[ORI_BLOCK_NUM, BLOCK_SIZE, 1, HEAD_DIM], pl.BF16]],
    cmp_kv: pl.Tensor[[CMP_BLOCK_NUM, BLOCK_SIZE, 1, HEAD_DIM], pl.BF16],
    cmp_block_table: pl.Tensor[[B, CMP_MAX_BLOCKS], pl.INT32],
    idx_kv_cache: pl.Tensor[[IDX_CACHE_BLOCK_NUM, BLOCK_SIZE, 1, IDX_HEAD_DIM], pl.INT8],
    idx_kv_scale: pl.Tensor[[IDX_CACHE_BLOCK_NUM, BLOCK_SIZE, 1, 1], pl.FP32],
    idx_block_table: pl.Tensor[[B, IDX_CACHE_MAX_BLOCKS], pl.INT32],
    ori_slot_mapping: pl.Tensor[[T], pl.INT64],
    window_swa_indices: pl.Tensor[[T, WIN], pl.INT32],
    window_swa_lens: pl.Tensor[[T], pl.INT32],
    cmp_slot_mapping: pl.Tensor[[T], pl.INT64],
    idx_slot_mapping: pl.Tensor[[T], pl.INT64],
    state_slot_mapping: pl.Tensor[[T], pl.INT64],
    inner_state_slot_mapping: pl.Tensor[[T], pl.INT64],
    position_ids: pl.Tensor[[T], pl.INT32],
    kv_seq_lens: pl.Tensor[[B], pl.INT32],
    attn_sink: pl.Tensor[[H], pl.FP32],
    wo_a: pl.Tensor[[O_GROUPS, O_LORA, O_GROUP_IN], pl.BF16],
    wo_b: pl.Tensor[[D, O_GROUPS * O_LORA], pl.INT8],
    wo_b_scale: pl.Tensor[[D], pl.FP32],
    x_out: pl.Out[pl.Tensor[[T, HC_MULT, D], pl.FP32]],
):
    attention_csa(
        hc_pre, rms_norm_shim, qkv_proj_rope_shim, compressor_ratio4_shim, indexer_shim, sparse_attn_shim, hc_post_shim,
        x_hc,
        HcMix(hc_attn_fn, hc_attn_scale, hc_attn_base),
        QkvRope(attn_norm_w, wq_a, wq_b, wq_b_scale, wkv, gamma_cq, gamma_ckv, freqs_cos, freqs_sin),
        CmpWeights(cmp_wkv, cmp_wgate, cmp_ape, cmp_norm_w),
        CmpState(compress_state, compress_state_block_table),
        IdxWeights(idx_wq_b, idx_wq_b_scale, weights_proj, hadamard_idx),
        CmpWeights(inner_wkv, inner_wgate, inner_ape, inner_norm_w),
        CmpState(inner_compress_state, inner_compress_state_block_table),
        KvPools(kv_cache, cmp_kv, cmp_block_table),
        IdxKv(idx_kv_cache, idx_kv_scale, idx_block_table),
        CsaSlots(ori_slot_mapping, window_swa_indices, window_swa_lens,
                  cmp_slot_mapping, idx_slot_mapping,
                  state_slot_mapping, inner_state_slot_mapping),
        SeqMeta(position_ids, kv_seq_lens),
        attn_sink,
        OProj(wo_a, wo_b, wo_b_scale),
        x_out,
    )
    return x_out


def golden_attention_csa(tensors: dict[str, Any]):
    """Torch reference for the ratio-4 compression-step CSA orchestration."""
    import torch

    from decode_compressor_ratio4 import golden_compressor
    from hc_pre import golden_hc_pre
    from decode_indexer import golden_indexer
    from qkv_proj_rope import golden_qkv_proj_rope
    from rmsnorm import golden_rms_norm
    from decode_sparse_attn import golden_sparse_attn
    from hc_post import golden_hc_post

    x_mixed = torch.zeros(T, D, dtype=torch.bfloat16)
    post_t = torch.zeros(T, HC_MULT, dtype=torch.float32)
    comb_t = torch.zeros(T, HC_MULT * HC_MULT, dtype=torch.float32)
    golden_hc_pre({
        "x": tensors["x_hc"],
        "hc_fn": tensors["hc_attn_fn"],
        "hc_scale": tensors["hc_attn_scale"],
        "hc_base": tensors["hc_attn_base"],
        "x_mixed": x_mixed,
        "post": post_t,
        "comb": comb_t,
    })

    position_ids = tensors["position_ids"].to(torch.int64)
    position_ids_bsd = position_ids.reshape(B, S).to(torch.int32).contiguous()
    cmp_slot_mapping_bsd = tensors["cmp_slot_mapping"].reshape(B, S).to(torch.int64).contiguous()
    idx_slot_mapping_bsd = tensors["idx_slot_mapping"].reshape(B, S).to(torch.int64).contiguous()
    state_slot_mapping_bsd = tensors["state_slot_mapping"].reshape(B, S).to(torch.int64).contiguous()
    inner_state_slot_mapping_bsd = tensors["inner_state_slot_mapping"].reshape(B, S).to(torch.int64).contiguous()

    freqs_cos = tensors["freqs_cos"]
    freqs_sin = tensors["freqs_sin"]
    rope_cos_t = freqs_cos[position_ids].contiguous()
    rope_sin_t = freqs_sin[position_ids].contiguous()
    first_pos = position_ids.reshape(B, S)[:, 0]
    step_cos = freqs_cos[first_pos, :HALF_ROPE].float().contiguous()
    step_sin = freqs_sin[first_pos, :HALF_ROPE].float().contiguous()
    cmp_pos = first_pos + (COMPRESS_RATIO - (first_pos % COMPRESS_RATIO)) - COMPRESS_RATIO
    cmp_cos = freqs_cos[cmp_pos, :HALF_ROPE].float().contiguous()
    cmp_sin = freqs_sin[cmp_pos, :HALF_ROPE].float().contiguous()

    q = torch.zeros(T, H, HEAD_DIM, dtype=torch.bfloat16)
    kv = torch.zeros(T, HEAD_DIM, dtype=torch.bfloat16)
    qr_i8 = torch.zeros(T, Q_LORA, dtype=torch.int8)
    qr_scale = torch.zeros(T, 1, dtype=torch.float32)
    x_normed = golden_rms_norm(x_mixed, tensors["attn_norm_w"])
    golden_qkv_proj_rope({
        "x": x_normed,
        "wq_a": tensors["wq_a"],
        "wq_b": tensors["wq_b"],
        "wq_b_scale": tensors["wq_b_scale"],
        "wkv": tensors["wkv"],
        "rope_cos": rope_cos_t,
        "rope_sin": rope_sin_t,
        "gamma_cq": tensors["gamma_cq"],
        "gamma_ckv": tensors["gamma_ckv"],
        "q": q,
        "kv": kv,
        "qr": qr_i8,
        "qr_scale": qr_scale,
    })

    kv_cache = tensors["kv_cache"]
    window_swa_indices = tensors["window_swa_indices"]
    window_swa_lens = tensors["window_swa_lens"]  # noqa — documentation binding: states the contract, unused by this body
    cmp_kv = tensors["cmp_kv"]
    cmp_block_table = tensors["cmp_block_table"]

    cmp_out = torch.zeros(B, S, HEAD_DIM, dtype=torch.float32)
    golden_compressor({
        "x": x_normed.reshape(B, S, D),
        "kv": cmp_out,
        "compress_state": tensors["compress_state"],
        "compress_state_block_table": tensors["compress_state_block_table"],
        "wkv": tensors["cmp_wkv"],
        "wgate": tensors["cmp_wgate"],
        "ape": tensors["cmp_ape"],
        "norm_w": tensors["cmp_norm_w"],
        "cos": cmp_cos,
        "sin": cmp_sin,
        "cmp_kv_cache": cmp_kv,
        "position_ids": position_ids_bsd,
        "cmp_slot_mapping": cmp_slot_mapping_bsd,
        "state_slot_mapping": state_slot_mapping_bsd,
    })

    idx_kv = torch.zeros(B, S, IDX_HEAD_DIM, dtype=torch.float32)
    idx_score = torch.zeros(B, S, INDEXER_SCORE_LEN, dtype=torch.float32)
    idx_topk_full = torch.full((B, S, INDEXER_SCORE_LEN), -1, dtype=torch.int32)
    golden_indexer({
        "x": x_normed.reshape(B, S, D),
        "qr": qr_i8,
        "qr_scale": qr_scale,
        "wq_b": tensors["idx_wq_b"],
        "wq_b_scale": tensors["idx_wq_b_scale"],
        "weights_proj": tensors["weights_proj"],
        "cos": step_cos,
        "sin": step_sin,
        "hadamard": tensors["hadamard_idx"],
        "inner_kv": idx_kv,
        "inner_compress_state": tensors["inner_compress_state"],
        "inner_compress_state_block_table": tensors["inner_compress_state_block_table"],
        "inner_wkv": tensors["inner_wkv"],
        "inner_wgate": tensors["inner_wgate"],
        "inner_ape": tensors["inner_ape"],
        "inner_norm_w": tensors["inner_norm_w"],
        "idx_kv_cache": tensors["idx_kv_cache"],
        "idx_kv_scale": tensors["idx_kv_scale"],
        "idx_block_table": tensors["idx_block_table"],
        "score": idx_score,
        "topk_idxs": idx_topk_full,
        "position_ids": position_ids_bsd,
        "idx_slot_mapping": idx_slot_mapping_bsd,
        "inner_state_slot_mapping": inner_state_slot_mapping_bsd,
        "kv_seq_lens": tensors["kv_seq_lens"],
        "offset": torch.tensor(0, dtype=torch.int32),
    })

    ori_slot_mapping = tensors["ori_slot_mapping"].to(torch.int64)
    for t in range(T):
        write_row = int(ori_slot_mapping[t].item())
        if write_row >= 0:
            blk_id = write_row // BLOCK_SIZE
            intra = write_row % BLOCK_SIZE
            kv_cache[blk_id, intra, 0] = kv[t]

    idx_topk_flat = idx_topk_full.view(T, INDEXER_SCORE_LEN)

    attn_out = torch.zeros(T, D, dtype=torch.bfloat16)
    # sparse_attn folds the compressed-slot masking in (0 <= raw < floor((pos+1)/
    # COMPRESS_RATIO)); pass raw idx_topk + position so the golden masks the same way.
    golden_sparse_attn({
        "q": q,
        "ori_kv": kv_cache,
        "window_swa_indices": window_swa_indices,
        "cmp_kv": cmp_kv,
        "cmp_block_table": cmp_block_table,
        "idx_topk": idx_topk_flat,
        "position_ids": position_ids.view(T, 1),
        "attn_sink": tensors["attn_sink"],
        "freqs_cos": rope_cos_t,
        "freqs_sin": rope_sin_t,
        "wo_a": tensors["wo_a"],
        "wo_b": tensors["wo_b"],
        "wo_b_scale": tensors["wo_b_scale"],
        "attn_out": attn_out,
    })

    y = torch.zeros(T, HC_MULT, D, dtype=torch.float32)
    golden_hc_post({
        "x": attn_out,
        "residual": tensors["x_hc"],
        "post": post_t,
        "comb": comb_t,
        "y": y,
    })
    tensors["x_out"][:] = y


def build_tensor_specs(start_pos: int | None = None) -> list[TensorSpec]:
    import torch
    from decode_metadata import (
        block_table,
        compressed_slot_mapping,
        csa_decode_start_set,
        kv_seq_lens_from_starts,
        ori_slot_mapping,
        position_ids_from_starts,
        resolve_start_positions,
        state_slot_mapping,
        swa_indices_and_lens,
    )
    from golden import TensorSpec
    from hc_pre import golden_hc_pre
    from rope_tables import build_deepseek_v4_rope_tables

    shared_freqs_cos, shared_freqs_sin = build_deepseek_v4_rope_tables(M, COMPRESS_RATIO, dtype=torch.bfloat16)
    def round_half_away_from_zero(x: Any):
        return torch.sign(x) * torch.floor(torch.abs(x) + 0.5)

    def quant_w_per_output_channel(w: Any):
        amax = w.float().abs().amax(dim=0).clamp_min(INT8_AMAX_EPS)
        scale_quant = INT8_SCALE_MAX / amax
        scaled = w.float() * scale_quant.view(1, w.shape[1])
        w_i32 = round_half_away_from_zero(scaled).to(torch.int32)
        w_i32 = torch.clamp(w_i32, -int(INT8_SCALE_MAX), int(INT8_SCALE_MAX))
        w_i8 = w_i32.to(torch.float16).to(torch.int8)
        return w_i8, (1.0 / scale_quant).float()

    def quant_w_per_row(w: Any):
        amax = w.float().abs().amax(dim=-1).clamp_min(INT8_AMAX_EPS)
        scale_quant = INT8_SCALE_MAX / amax
        scaled = w.float() * scale_quant.unsqueeze(-1)
        w_i32 = round_half_away_from_zero(scaled).to(torch.int32)
        w_i32 = torch.clamp(w_i32, -int(INT8_SCALE_MAX), int(INT8_SCALE_MAX))
        w_i8 = w_i32.to(torch.float16).to(torch.int8)
        return w_i8, (1.0 / scale_quant).float()

    def init_x_hc():
        return torch.empty(T, HC_MULT, D).uniform_(-1, 1)

    # Real layer-8 (CSA, ratio-4) hc_attn scale/base (fn synthetic at real magnitude). A
    # synthetic scale=0.5/base=0 leaves hc_pre post~=1 + near-uniform comb, cancelling attn_out
    # and the hc residual to near-zero in x_out where W8A8 noise blows up the relative tail.
    def init_hc_attn_fn():
        return torch.randn(MIX_HC, HC_DIM) * 0.0519

    def init_hc_attn_scale():
        return torch.tensor([0.076099, 0.032597, 0.226994])

    def init_hc_attn_base():
        return torch.tensor([
            5.9166, -3.6223, -2.9324, -3.3124,
            -3.9100, -0.9384, -3.3256, -2.5240,
            2.0706, -2.5728, 0.1424, -3.9453,
            -3.8859, 3.4634, -3.3799, -2.6077,
            -2.7191, -2.4846, 2.0395, -0.5010,
            -3.5992, -2.7520, -3.3493, 3.1587,
        ])

    def init_attn_norm_w():
        return torch.ones(D)

    def init_wq_a():
        return torch.randn(D, Q_LORA) / D ** 0.5

    def init_wq_b():
        return torch.randn(Q_LORA, H * HEAD_DIM) / Q_LORA ** 0.5

    def init_wkv():
        return torch.randn(D, HEAD_DIM) / D ** 0.5

    def init_gamma_cq():
        return torch.ones(Q_LORA)

    def init_gamma_ckv():
        return torch.ones(HEAD_DIM)

    def init_normalized_cache(shape: Any):
        cache = torch.randn(*shape)
        denom = cache.float().pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(EPS)
        return (cache / denom).to(torch.bfloat16)

    # Compressor/indexer fixtures calibrated to the real DeepSeek-V4-Flash CSA layers
    # (mean l8/l32 of extract_weights_flash). The BF16 weights are clean zero-mean Gaussian
    # (no quant grid), so randn x measured-std is in-distribution; the RMSNorm gammas center
    # near a measured mean (not ones); idx_wq_b is the only quantized one (see below).
    def init_cmp_wkv():
        return torch.randn(MAIN_OUT_DIM, D) * 0.0245

    def init_cmp_wgate():
        return torch.randn(MAIN_OUT_DIM, D) * 0.0388

    def init_cmp_ape():
        return torch.randn(COMPRESS_RATIO, MAIN_OUT_DIM) * 0.1243

    def init_cmp_norm_w():
        return 0.9666 + 0.1929 * torch.randn(HEAD_DIM)

    def init_compress_state():
        state = torch.zeros(MAIN_STATE_BLOCK_NUM, MAIN_STATE_BLOCK_SIZE, MAIN_STATE_DIM)
        state[:, :, MAIN_OUT_DIM:] = float("-inf")
        starts = init_start_pos().to(torch.int64)
        hist = torch.randn(MAIN_STATE_BLOCK_NUM, MAIN_STATE_BLOCK_SIZE, MAIN_STATE_DIM) * 0.05
        state_table = init_compress_state_block_table().to(torch.int64)
        for b in range(B):
            for abs_pos in range(int(starts[b].item())):
                logical_blk = abs_pos // MAIN_STATE_BLOCK_SIZE
                blk = int(state_table[b, logical_blk].item())
                intra = abs_pos % MAIN_STATE_BLOCK_SIZE
                state[blk, intra] = hist[blk, intra]
        return state

    def init_compress_state_block_table():
        return block_table(
            batch=B,
            table_blocks=MAIN_STATE_MAX_BLOCKS,
            physical_blocks=MAIN_STATE_PHYSICAL_BLOCKS,
        )

    def init_weights_proj():
        return torch.randn(D, IDX_N_HEADS) * 0.2313

    def init_hadamard_idx():
        h = torch.ones((1, 1))
        while h.shape[0] < IDX_HEAD_DIM:
            h = torch.cat([
                torch.cat([h, h], dim=1),
                torch.cat([h, -h], dim=1),
            ], dim=0)
        return h / (IDX_HEAD_DIM ** 0.5)

    def init_inner_wkv():
        return torch.randn(INNER_OUT_DIM, D) * 0.0293

    def init_inner_wgate():
        return torch.randn(INNER_OUT_DIM, D) * 0.0512

    def init_inner_ape():
        return torch.randn(COMPRESS_RATIO, INNER_OUT_DIM) * 0.1528

    def init_inner_norm_w():
        return 0.6850 + 0.2610 * torch.randn(IDX_HEAD_DIM)

    def init_inner_compress_state():
        state = torch.zeros(INNER_STATE_BLOCK_NUM, INNER_STATE_BLOCK_SIZE, INNER_STATE_DIM)
        state[:, :, INNER_OUT_DIM:] = float("-inf")
        starts = init_start_pos().to(torch.int64)
        hist = torch.randn(INNER_STATE_BLOCK_NUM, INNER_STATE_BLOCK_SIZE, INNER_STATE_DIM) * 0.05
        state_table = init_inner_compress_state_block_table().to(torch.int64)
        for b in range(B):
            for abs_pos in range(int(starts[b].item())):
                logical_blk = abs_pos // INNER_STATE_BLOCK_SIZE
                blk = int(state_table[b, logical_blk].item())
                intra = abs_pos % INNER_STATE_BLOCK_SIZE
                state[blk, intra] = hist[blk, intra]
        return state

    def init_inner_compress_state_block_table():
        return block_table(
            batch=B,
            table_blocks=INNER_STATE_MAX_BLOCKS,
            physical_blocks=INNER_STATE_PHYSICAL_BLOCKS,
        )

    def init_kv_cache():
        return init_normalized_cache((ORI_BLOCK_NUM, BLOCK_SIZE, 1, HEAD_DIM))

    def init_window_block_table():
        return block_table(batch=B, table_blocks=ORI_TABLE_MAX_BLOCKS, physical_blocks=ORI_MAX_BLOCKS)

    def init_cmp_kv():
        return init_normalized_cache((CMP_BLOCK_NUM, BLOCK_SIZE, 1, HEAD_DIM))

    def init_cmp_block_table():
        return block_table(
            batch=B,
            table_blocks=CMP_MAX_BLOCKS,
            physical_blocks=CMP_MAX_BLOCKS,
        )

    def init_idx_kv_cache():
        return init_normalized_cache((IDX_CACHE_BLOCK_NUM, BLOCK_SIZE, 1, IDX_HEAD_DIM))

    def init_idx_block_table():
        return block_table(
            batch=B,
            table_blocks=IDX_CACHE_MAX_BLOCKS,
            physical_blocks=IDX_CACHE_MAX_BLOCKS,
        )

    def init_attn_sink():
        return torch.ones(H) * 4.0

    def init_default_start_pos():
        # Canonical CSA start-position set (ratio-4 compressor + indexer + sliding-window + 8k).
        return csa_decode_start_set(
            batch=B, seq=S, compress_ratio=COMPRESS_RATIO,
            state_block_size=INNER_STATE_BLOCK_SIZE, window=WIN)
    def init_start_pos():
        return resolve_start_positions(
            start_pos,
            batch=B,
            seq=S,
            max_seq_len=MAX_SEQ_LEN,
            default_fn=init_default_start_pos,
        )

    def init_position_ids():
        return position_ids_from_starts(init_start_pos(), seq=S).reshape(-1).contiguous()

    def init_kv_seq_lens():
        return kv_seq_lens_from_starts(init_start_pos(), seq=S)

    def init_ori_slot_mapping():
        return ori_slot_mapping(
            position_ids_from_starts(init_start_pos(), seq=S),
            init_window_block_table(),
            block_size=BLOCK_SIZE,
        ).reshape(-1).contiguous()

    def init_window_swa_metadata():
        return swa_indices_and_lens(
            position_ids_from_starts(init_start_pos(), seq=S),
            init_window_block_table(),
            block_size=BLOCK_SIZE,
            window=WIN,
        )

    def init_window_swa_indices():
        return init_window_swa_metadata()[0].contiguous()

    def init_window_swa_lens():
        return init_window_swa_metadata()[1].contiguous()

    def init_cmp_slot_mapping():
        positions = position_ids_from_starts(init_start_pos(), seq=S)
        return compressed_slot_mapping(
            positions,
            init_cmp_block_table(),
            compress_ratio=COMPRESS_RATIO,
            block_size=BLOCK_SIZE,
        ).reshape(-1).contiguous()

    def init_idx_slot_mapping():
        positions = position_ids_from_starts(init_start_pos(), seq=S)
        return compressed_slot_mapping(
            positions,
            init_idx_block_table(),
            compress_ratio=COMPRESS_RATIO,
            block_size=BLOCK_SIZE,
        ).reshape(-1).contiguous()

    def init_state_slot_mapping():
        return state_slot_mapping(
            position_ids_from_starts(init_start_pos(), seq=S),
            init_compress_state_block_table(),
            state_block_size=MAIN_STATE_BLOCK_SIZE,
        ).reshape(-1).contiguous()

    def init_inner_state_slot_mapping():
        return state_slot_mapping(
            position_ids_from_starts(init_start_pos(), seq=S),
            init_inner_compress_state_block_table(),
            state_block_size=INNER_STATE_BLOCK_SIZE,
        ).reshape(-1).contiguous()

    def init_wo_a():
        return torch.randn(O_GROUPS, O_LORA, O_GROUP_IN) / O_GROUP_IN ** 0.5

    def init_wo_b():
        return torch.randn(D, O_GROUPS * O_LORA) / (O_GROUPS * O_LORA) ** 0.5

    shared_x_hc = init_x_hc().to(torch.bfloat16)
    shared_hc_attn_fn = init_hc_attn_fn().to(torch.float32)
    shared_hc_attn_scale = init_hc_attn_scale().to(torch.float32)
    shared_hc_attn_base = init_hc_attn_base().to(torch.float32)
    shared_attn_norm_w = init_attn_norm_w().to(torch.float32)
    shared_wq_a = init_wq_a().to(torch.bfloat16)
    shared_gamma_cq = init_gamma_cq().to(torch.bfloat16)

    shared_x_mixed = torch.zeros(T, D, dtype=torch.bfloat16)
    shared_post = torch.zeros(T, HC_MULT, dtype=torch.float32)
    shared_comb = torch.zeros(T, HC_MULT * HC_MULT, dtype=torch.float32)
    golden_hc_pre({
        "x": shared_x_hc,
        "hc_fn": shared_hc_attn_fn,
        "hc_scale": shared_hc_attn_scale,
        "hc_base": shared_hc_attn_base,
        "x_mixed": shared_x_mixed,
        "post": shared_post,
        "comb": shared_comb,
    })
    # idx_wq_b is the only quantized indexer weight: simulate the real MXFP8 (e4m3 +
    # 128x128-block E8M0) grid like the shared experts (199 levels, scaleCV ~0.61, ~1.1% zero
    # spike) instead of a benign randn INT8. gen_shared_weight reduces over the last (in) dim
    # and yields scale per output channel, so build [out, in] then transpose to [Q_LORA, out].
    from decode_indexer import gen_shared_weight
    idx_wq_b_i8_T, idx_wq_b_scale = gen_shared_weight(
        (IDX_N_HEADS * IDX_HEAD_DIM, Q_LORA), dequant_std=0.108, chan_cv=0.56)
    idx_wq_b_i8 = idx_wq_b_i8_T.t().contiguous()
    shared_weights_proj = init_weights_proj().to(torch.bfloat16)
    shared_hadamard_idx = init_hadamard_idx().to(torch.bfloat16)
    shared_idx_kv_cache = init_idx_kv_cache().to(torch.bfloat16)
    # C8 indexer cache: INT8 + per-position scale from the bf16-rounded draw
    from decode_indexer import _int8_quant_per_row
    _idx_kv_i8, _idx_kv_sc = _int8_quant_per_row(
        shared_idx_kv_cache.float().reshape(IDX_CACHE_BLOCK_NUM * BLOCK_SIZE, IDX_HEAD_DIM))
    shared_idx_kv_cache_i8 = _idx_kv_i8.view(IDX_CACHE_BLOCK_NUM, BLOCK_SIZE, 1, IDX_HEAD_DIM)
    shared_idx_kv_scale = _idx_kv_sc.view(IDX_CACHE_BLOCK_NUM, BLOCK_SIZE, 1, 1)

    wq_b_bf16 = init_wq_b().to(torch.bfloat16)
    wq_b_i8, wq_b_scale = quant_w_per_output_channel(wq_b_bf16)
    wo_b_bf16 = init_wo_b().to(torch.bfloat16)
    wo_b_i8, wo_b_scale = quant_w_per_row(wo_b_bf16)

    return [
        TensorSpec("x_hc", [T, HC_MULT, D], torch.float32, init_value=lambda: shared_x_hc.clone()),
        TensorSpec("hc_attn_fn", [MIX_HC, HC_DIM], torch.float32, init_value=lambda: shared_hc_attn_fn.clone()),
        TensorSpec("hc_attn_scale", [3], torch.float32, init_value=lambda: shared_hc_attn_scale.clone()),
        TensorSpec("hc_attn_base", [MIX_HC], torch.float32, init_value=lambda: shared_hc_attn_base.clone()),
        TensorSpec("attn_norm_w", [D], torch.bfloat16, init_value=lambda: shared_attn_norm_w.clone()),
        TensorSpec("wq_a", [D, Q_LORA], torch.bfloat16, init_value=lambda: shared_wq_a.clone()),
        TensorSpec("wq_b", [Q_LORA, H * HEAD_DIM], torch.int8, init_value=lambda: wq_b_i8),
        TensorSpec("wq_b_scale", [H * HEAD_DIM], torch.float32, init_value=lambda: wq_b_scale),
        TensorSpec("wkv", [D, HEAD_DIM], torch.bfloat16, init_value=init_wkv),
        TensorSpec("gamma_cq", [Q_LORA], torch.bfloat16, init_value=lambda: shared_gamma_cq.clone()),
        TensorSpec("gamma_ckv", [HEAD_DIM], torch.bfloat16, init_value=init_gamma_ckv),
        TensorSpec("freqs_cos", [MAX_SEQ_LEN, ROPE_HEAD_DIM], torch.bfloat16, init_value=lambda: shared_freqs_cos.clone()),
        TensorSpec("freqs_sin", [MAX_SEQ_LEN, ROPE_HEAD_DIM], torch.bfloat16, init_value=lambda: shared_freqs_sin.clone()),
        TensorSpec("cmp_wkv", [MAIN_OUT_DIM, D], torch.bfloat16, init_value=init_cmp_wkv),
        TensorSpec("cmp_wgate", [MAIN_OUT_DIM, D], torch.bfloat16, init_value=init_cmp_wgate),
        TensorSpec("cmp_ape", [COMPRESS_RATIO, MAIN_OUT_DIM], torch.float32, init_value=init_cmp_ape),
        TensorSpec("cmp_norm_w", [HEAD_DIM], torch.bfloat16, init_value=init_cmp_norm_w),
        TensorSpec("compress_state", [MAIN_STATE_BLOCK_NUM, MAIN_STATE_BLOCK_SIZE, MAIN_STATE_DIM], torch.float32, init_value=init_compress_state),
        TensorSpec("compress_state_block_table", [B, MAIN_STATE_MAX_BLOCKS], torch.int32, init_value=init_compress_state_block_table),
        TensorSpec("idx_wq_b", [Q_LORA, IDX_N_HEADS * IDX_HEAD_DIM], torch.int8, init_value=lambda: idx_wq_b_i8),
        TensorSpec("idx_wq_b_scale", [IDX_N_HEADS * IDX_HEAD_DIM], torch.float32, init_value=lambda: idx_wq_b_scale),
        TensorSpec("weights_proj", [D, IDX_N_HEADS], torch.bfloat16, init_value=lambda: shared_weights_proj.clone()),
        TensorSpec("hadamard_idx", [IDX_HEAD_DIM, IDX_HEAD_DIM], torch.bfloat16, init_value=lambda: shared_hadamard_idx.clone()),
        TensorSpec("inner_wkv", [INNER_OUT_DIM, D], torch.bfloat16, init_value=init_inner_wkv),
        TensorSpec("inner_wgate", [INNER_OUT_DIM, D], torch.bfloat16, init_value=init_inner_wgate),
        TensorSpec("inner_ape", [COMPRESS_RATIO, INNER_OUT_DIM], torch.float32, init_value=init_inner_ape),
        TensorSpec("inner_norm_w", [IDX_HEAD_DIM], torch.bfloat16, init_value=init_inner_norm_w),
        TensorSpec("inner_compress_state", [INNER_STATE_BLOCK_NUM, INNER_STATE_BLOCK_SIZE, INNER_STATE_DIM], torch.float32, init_value=init_inner_compress_state),
        TensorSpec("inner_compress_state_block_table", [B, INNER_STATE_MAX_BLOCKS], torch.int32, init_value=init_inner_compress_state_block_table),
        TensorSpec("kv_cache", [ORI_BLOCK_NUM, BLOCK_SIZE, 1, HEAD_DIM], torch.bfloat16, init_value=init_kv_cache, is_output=True),
        TensorSpec("cmp_kv", [CMP_BLOCK_NUM, BLOCK_SIZE, 1, HEAD_DIM], torch.bfloat16, init_value=init_cmp_kv),
        TensorSpec("cmp_block_table", [B, CMP_MAX_BLOCKS], torch.int32, init_value=init_cmp_block_table),
        TensorSpec("idx_kv_cache", [IDX_CACHE_BLOCK_NUM, BLOCK_SIZE, 1, IDX_HEAD_DIM], torch.int8, init_value=lambda: shared_idx_kv_cache_i8.clone()),
        TensorSpec("idx_kv_scale", [IDX_CACHE_BLOCK_NUM, BLOCK_SIZE, 1, 1], torch.float32, init_value=lambda: shared_idx_kv_scale.clone()),
        TensorSpec("idx_block_table", [B, IDX_CACHE_MAX_BLOCKS], torch.int32, init_value=init_idx_block_table),
        TensorSpec("ori_slot_mapping", [T], torch.int64, init_value=init_ori_slot_mapping),
        TensorSpec("window_swa_indices", [T, WIN], torch.int32, init_value=init_window_swa_indices),
        TensorSpec("window_swa_lens", [T], torch.int32, init_value=init_window_swa_lens),
        TensorSpec("cmp_slot_mapping", [T], torch.int64, init_value=init_cmp_slot_mapping),
        TensorSpec("idx_slot_mapping", [T], torch.int64, init_value=init_idx_slot_mapping),
        TensorSpec("state_slot_mapping", [T], torch.int64, init_value=init_state_slot_mapping),
        TensorSpec("inner_state_slot_mapping", [T], torch.int64, init_value=init_inner_state_slot_mapping),
        TensorSpec("position_ids", [T], torch.int32, init_value=init_position_ids),
        TensorSpec("kv_seq_lens", [B], torch.int32, init_value=init_kv_seq_lens),
        TensorSpec("attn_sink", [H], torch.float32, init_value=init_attn_sink),
        TensorSpec("wo_a", [O_GROUPS, O_LORA, O_GROUP_IN], torch.bfloat16, init_value=init_wo_a),
        TensorSpec("wo_b", [D, O_GROUPS * O_LORA], torch.int8, init_value=lambda: wo_b_i8),
        TensorSpec("wo_b_scale", [D], torch.float32, init_value=lambda: wo_b_scale),
        TensorSpec("x_out", [T, HC_MULT, D], torch.float32, is_output=True),
    ]


if __name__ == "__main__":
    import argparse
    from golden import ratio_allclose, ratio_reldiff, run_jit

    parser = argparse.ArgumentParser()
    parser.add_argument("-p", "--platform", type=str, default="a2a3", choices=["a2a3", "a2a3sim", "a5", "a5sim"])
    parser.add_argument("-d", "--device", type=int, default=0)
    parser.add_argument("--start-pos", type=int, default=None,
                        help="Uniform fixture-only start_pos override for all batches; "
                             "default (unset) uses the canonical per-batch CSA set that includes the 8k point.")
    parser.add_argument("--enable-l2-swimlane", type=int, nargs="?", const=1, default=0, choices=(0, 1, 2, 4))
    parser.add_argument("--runtime-dir", type=str, default=None)
    parser.add_argument("--golden-data", type=str, default=None,
                        help="Reuse a prior run's data/{in,out} (skips golden recompute); "
                             "requires an unchanged spec set.")
    parser.add_argument("--dump-passes", action="store_true", default=False)
    args = parser.parse_args()

    result = run_jit(
        fn=attention_csa_test,
        specs=build_tensor_specs(args.start_pos),
        golden_fn=golden_attention_csa,
        runtime_dir=args.runtime_dir,
        golden_data=args.golden_data,
        compile_cfg=dict(dump_passes=args.dump_passes),
        runtime_cfg=dict(
            platform=args.platform,
            device_id=args.device,
            enable_l2_swimlane=args.enable_l2_swimlane,
        ),
        rtol=1e-2,
        atol=1e-2,
        compare_fn={
            # Tightened from CANN's 1e-2 bar while allowing one BF16 step around unit-scale values.
            "x_out": ratio_reldiff(diff_thd=4e-3, pct_thd=0.008, max_diff_hd=1),
            "kv_cache": ratio_allclose(atol=1e-4, rtol=1.0 / 128),
        },
    )
    if not result.passed:
        if result.error:
            print(result.error)
        raise SystemExit(1)
