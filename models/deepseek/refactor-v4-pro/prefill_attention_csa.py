# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""DeepSeek-V4 packed prefill CSA attention.

This module wires HC pre/post, ratio-4 compressor, indexer, sparse attention,
and cache writeback for the compressed sparse attention path. Single-request
the layer owns the per-request loop and feeds this op one
contiguous run of <=T tokens.
"""

from typing import Any
from collections.abc import Callable
import dataclasses
import functools

import pypto.language as pl
from golden import TensorSpec, ScalarSpec

from packs import (CmpState, CmpWeights, HcMix, IdxKv, IdxWeights, OProj, Pack,
                    PrefillCsaSlots, PrefillKvPools, QkvRope)
from config import (
    FLASH as M,
    BLOCK_SIZE,
    CSA_INNER_STATE_PHYSICAL_BLOCKS,
    CSA_STATE_PHYSICAL_BLOCKS,
    INT8_AMAX_EPS,
    INT8_SCALE_MAX,
    PREFILL_BATCH,
    PREFILL_CMP_BLOCK_NUM,
    PREFILL_CMP_MAX_BLOCKS,
    PREFILL_IDX_BLOCK_NUM,
    PREFILL_ORI_BLOCK_NUM,
    PREFILL_ORI_MAX_BLOCKS,
    PREFILL_SEQ,
)

from prefill_compressor_ratio4 import (
    CSA_STATE_BLOCK_NUM,
    CSA_STATE_BLOCK_SIZE,
    CSA_STATE_MAX_BLOCKS,
    golden_prefill_compressor_ratio4,
    prefill_compressor_ratio4_shim,
)
from hc_post import golden_hc_post_prefill, hc_post_prefill_shim
from hc_pre import golden_hc_pre, hc_pre
from prefill_indexer import (
    IDX_CACHE_MAX_BLOCKS,
    INDEXER_SCORE_CAP,
    _int8_quant_per_row as _idx_int8_quant_per_row,
    gen_shared_weight,
    golden_prefill_indexer_core,
    prefill_indexer_shim,
)
from prefill_indexer_compressor import (
    INNER_STATE_BLOCK_NUM,
    INNER_STATE_BLOCK_SIZE,
    INNER_STATE_MAX_BLOCKS,
)
from qkv_proj_rope import (
    golden_qkv_proj_rope,
    materialize_rope_rows_shim,
    qkv_proj_rope_shim,
)
from rmsnorm import golden_rms_norm, rms_norm_shim
from prefill_sparse_attn import (
    _quant_w_per_channel,
    golden_prefill_sparse_attn,
    prefill_sparse_attn_shim,
)

from geometry import (
    D,
    H,
    HALF_ROPE,
    HC_DIM,
    HC_MULT,
    HEAD_DIM,
    IDX_HEAD_DIM,
    IDX_N_HEADS,
    IDX_TOPK,
    MAX_SEQ_LEN,
    MIX_HC,
    O_GROUPS,
    O_GROUP_IN,
    O_LORA,
    Q_LORA,
    ROPE_HEAD_DIM,
    WIN,
)
from attention import ori_cache_write_shim

B = PREFILL_BATCH
S = PREFILL_SEQ
T = B * S
COMPRESS_RATIO = 4
START_POS = 0
SPARSE_TOPK = WIN + IDX_TOPK
COFF = 2
MAIN_OUT_DIM = COFF * HEAD_DIM
MAIN_COMPRESS_STATE_DIM = 2 * MAIN_OUT_DIM
MAIN_STATE_LEN = COFF * COMPRESS_RATIO
INNER_OUT_DIM = COFF * IDX_HEAD_DIM
INNER_COMPRESS_STATE_DIM = 2 * INNER_OUT_DIM
INNER_STATE_LEN = COFF * COMPRESS_RATIO
ORI_MAX_BLOCKS = PREFILL_ORI_MAX_BLOCKS
CMP_MAX_BLOCKS = PREFILL_CMP_MAX_BLOCKS
CMP_BLOCK_NUM = PREFILL_CMP_BLOCK_NUM
CSA_TOPK_TOKEN_TILE = 2


# prefill_sparse_attn cache/topk contract (mirrors prefill_sparse_attn).
PREFILL_MAX_COMPRESSED = max(1, min(IDX_TOPK, WIN + WIN // 2))
SPARSE_ORI_MAX_BLOCKS = PREFILL_ORI_MAX_BLOCKS
SPARSE_CMP_MAX_BLOCKS = CMP_MAX_BLOCKS
PREFILL_SPARSE_TOPK = min(SPARSE_TOPK, min(WIN, S) + PREFILL_MAX_COMPRESSED)
PREFILL_ATTN_TILE = 128
PREFILL_ATTN_BLOCKS = (PREFILL_SPARSE_TOPK + PREFILL_ATTN_TILE - 1) // PREFILL_ATTN_TILE
SPARSE_PREFILL_SPARSE_PAD = PREFILL_ATTN_BLOCKS * PREFILL_ATTN_TILE

MAX_CMP_WRITES = max(1, T // COMPRESS_RATIO)
CSA_ORI_BLOCK_NUM = PREFILL_ORI_BLOCK_NUM
CSA_CMP_BLOCK_NUM = CMP_BLOCK_NUM
assert S == WIN, "packed CSA prefill currently assumes one static window page"


@dataclasses.dataclass(frozen=True)
class Layout:
    """The kind's cache/pool geometry, as one object.

    The composition tier (prefill_layer, prefill_fwd) consumes this
    instead of importing the module constants individually; the CAPS
    names above stay bound for this module's own fixtures and the
    kernel's defaulted host knobs. The values derive exactly as before
    -- the object only groups them.
    """
    compress_ratio: int
    main_out_dim: int
    compress_state_dim: int
    inner_out_dim: int
    inner_compress_state_dim: int
    state_block_num: int
    state_block_size: int
    state_max_blocks: int
    inner_state_block_num: int
    inner_state_block_size: int
    inner_state_max_blocks: int
    idx_block_num: int
    idx_cache_max_blocks: int
    ori_block_num: int
    cmp_block_num: int
    sparse_ori_max_blocks: int
    sparse_cmp_max_blocks: int


LAYOUT = Layout(
    compress_ratio=COMPRESS_RATIO,
    main_out_dim=MAIN_OUT_DIM,
    compress_state_dim=MAIN_COMPRESS_STATE_DIM,
    inner_out_dim=INNER_OUT_DIM,
    inner_compress_state_dim=INNER_COMPRESS_STATE_DIM,
    state_block_num=CSA_STATE_BLOCK_NUM,
    state_block_size=CSA_STATE_BLOCK_SIZE,
    state_max_blocks=CSA_STATE_MAX_BLOCKS,
    inner_state_block_num=INNER_STATE_BLOCK_NUM,
    inner_state_block_size=INNER_STATE_BLOCK_SIZE,
    inner_state_max_blocks=INNER_STATE_MAX_BLOCKS,
    idx_block_num=PREFILL_IDX_BLOCK_NUM,
    idx_cache_max_blocks=IDX_CACHE_MAX_BLOCKS,
    ori_block_num=CSA_ORI_BLOCK_NUM,
    cmp_block_num=CSA_CMP_BLOCK_NUM,
    sparse_ori_max_blocks=SPARSE_ORI_MAX_BLOCKS,
    sparse_cmp_max_blocks=SPARSE_CMP_MAX_BLOCKS,
)


# ---- the kind's per-layer operand contract (the kind view) ----
#
# One CSA kind-layer's operand groups, as the composition tier (prefill_steps,
# the FWD drivers) slices them off the stacked ABI or builds them from flat
# operands. The block owns this geometry: these are the intermediate tensor
# shapes the attention kind itself defines (see the module's constants above).


@dataclasses.dataclass(frozen=True)
class CsaMainCmp(Pack):
    """One CSA kind-layer's main compressor weights (concrete prefill geometry)."""

    wkv: pl.Tensor[[MAIN_OUT_DIM, D], pl.BF16]
    wgate: pl.Tensor[[MAIN_OUT_DIM, D], pl.BF16]
    ape: pl.Tensor[[COMPRESS_RATIO, MAIN_OUT_DIM], pl.FP32]
    norm_w: pl.Tensor[[HEAD_DIM], pl.BF16]


@dataclasses.dataclass(frozen=True)
class CsaInnerCmp(Pack):
    """One CSA kind-layer's inner compressor weights (concrete prefill geometry)."""

    wkv: pl.Tensor[[INNER_OUT_DIM, D], pl.BF16]
    wgate: pl.Tensor[[INNER_OUT_DIM, D], pl.BF16]
    ape: pl.Tensor[[COMPRESS_RATIO, INNER_OUT_DIM], pl.FP32]
    norm_w: pl.Tensor[[IDX_HEAD_DIM], pl.BF16]


@dataclasses.dataclass(frozen=True)
class CsaKindView(Pack):
    """One CSA kind-layer's operand groups (block tables joined at the call)."""

    main_w: CsaMainCmp
    main_state: pl.Tensor[[CSA_STATE_BLOCK_NUM, CSA_STATE_BLOCK_SIZE, MAIN_COMPRESS_STATE_DIM], pl.FP32]
    hadamard: pl.Tensor[[IDX_HEAD_DIM, IDX_HEAD_DIM], pl.BF16]
    idx_wq_b: pl.Tensor[[Q_LORA, IDX_N_HEADS * IDX_HEAD_DIM], pl.INT8]
    idx_wq_b_scale: pl.Tensor[[IDX_N_HEADS * IDX_HEAD_DIM], pl.FP32]
    weights_proj: pl.Tensor[[D, IDX_N_HEADS], pl.BF16]
    inner_w: CsaInnerCmp
    inner_state: pl.Tensor[[INNER_STATE_BLOCK_NUM, INNER_STATE_BLOCK_SIZE, INNER_COMPRESS_STATE_DIM], pl.FP32]


@pl.expand
def prefill_attention_csa(
    hc_pre_fn: Callable[..., Any],
    rms_fn: Callable[..., Any],
    rope_rows_fn: Callable[..., Any],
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
    pools: PrefillKvPools,
    idx: IdxKv,
    slots: PrefillCsaSlots,
    attn_sink: pl.Tensor[[H], pl.FP32],
    o: OProj,
    x_out: pl.Out[pl.Tensor[[T, HC_MULT, D], pl.FP32]],
    num_tokens: pl.Scalar[pl.INT32],
    tokens: int =T,
    score_cap: int =INDEXER_SCORE_CAP,
    idx_topk: int =IDX_TOPK,
    win: int =WIN,
    compress_ratio: int =COMPRESS_RATIO,
    ori_block_num: int =CSA_ORI_BLOCK_NUM,
    ori_max_blocks: int =ORI_MAX_BLOCKS,
    cmp_block_num: int =CMP_BLOCK_NUM,
    cmp_max_blocks: int =SPARSE_CMP_MAX_BLOCKS,
    state_block_num: int =CSA_STATE_BLOCK_NUM,
    state_block_size: int =CSA_STATE_BLOCK_SIZE,
    state_dim: int =MAIN_COMPRESS_STATE_DIM,
    block_size: int =BLOCK_SIZE,
    topk_token_tile: int =CSA_TOPK_TOKEN_TILE,
):
    """The CSA (ratio-4) prefill attention block, as an expansion entrance
    (the jit-shim hop over nested expansion callees).

    An expansion body cannot call another expansion (one expansion at a
    time per trace), so the leaf blocks arrive as LEADING CALLABLE ARGS —
    jit-inline hops for the expansion leaves, and the still-jit-inline
    ``prefill_indexer`` directly (it needs no hop while unflipped). The
    tier-2 cleanup prefix inlines every hop away, so the net inlined
    program is the fully flattened block. The value parameters are the
    block's operand groups — ``HcMix``/``QkvRope``/``CmpWeights``/
    ``CmpState``/``IdxWeights``/``IdxKv``/``PrefillKvPools``/
    ``PrefillCsaSlots``/``OProj`` — packs cross the expansion edge and the
    body references fields directly (the shim's flat ABI keeps the
    historical order, including the bare ``hadamard_idx``-first indexer
    weights); geometry is host knobs lifted at the operand boundary.

    Contract: ``x_hc``/``x_out`` are ``[tokens, hc_mult, d]`` FP32;
    ``num_tokens`` is the staged active-prefix length. The compressor's
    flat outputs rebind body-local views of ``pools.cmp_kv``/
    ``cmp_state.state`` after the call.
    """
    # weight-derived geometry from the operand groups (static in both the
    # static and dynamic-extent worlds); token/cache capacities stay params
    hc_mult = pl.tensor.static_dim(x_hc, 1)
    d = pl.tensor.static_dim(x_hc, 2)
    h = pl.tensor.static_dim(attn_sink, 0)
    head_dim = pl.tensor.static_dim(qkv.wkv, 1)
    rope_dim = pl.tensor.static_dim(qkv.freqs_cos, 1)
    half_rope = rope_dim // 2
    q_lora = pl.tensor.static_dim(qkv.wq_a, 1)
    idx_head_dim = pl.tensor.static_dim(idx_w.hadamard_idx, 0)  # noqa — documentation binding: states the contract, unused by this body
    idx_n_heads = pl.tensor.static_dim(idx_w.weights_proj, 1)  # noqa — documentation binding: states the contract, unused by this body
    x_mixed = pl.create_tensor([tokens, d], dtype=pl.BF16)
    post = pl.create_tensor([tokens, hc_mult], dtype=pl.FP32)
    comb = pl.create_tensor([tokens, hc_mult * hc_mult], dtype=pl.FP32)
    hc_pre_fn(x_hc, hc.fn, hc.scale, hc.base, x_mixed, post, comb)

    x_normed = pl.create_tensor([tokens, d], dtype=pl.BF16)
    rms_tid = rms_fn(x_mixed, qkv.attn_norm_w, x_normed)
    # Defers kv_proj_matmul one hop behind rms_norm so qr_proj_matmul dispatches first.
    late_dep = pl.system.task_dummy(deps=[rms_tid])

    rope_cos_t = pl.create_tensor([tokens, rope_dim], dtype=pl.BF16)
    rope_sin_t = pl.create_tensor([tokens, rope_dim], dtype=pl.BF16)
    rope_rows_fn(
        qkv.freqs_cos,
        qkv.freqs_sin,
        slots.position_ids,
        num_tokens,
        rope_cos_t,
        rope_sin_t,
    )
    q = pl.create_tensor([tokens, h, head_dim], dtype=pl.BF16)
    kv = pl.create_tensor([tokens, head_dim], dtype=pl.BF16)
    qr = pl.create_tensor([tokens, q_lora], dtype=pl.INT8)
    qr_scale = pl.create_tensor([tokens, 1], dtype=pl.FP32)
    qkv_fn(
        x_normed, qkv.wq_a, qkv.wq_b, qkv.wq_b_scale, qkv.wkv,
        rope_cos_t, rope_sin_t,
        qkv.gamma_cq, qkv.gamma_ckv,
        q, kv, qr, qr_scale,
        late_dep,
    )

    kv_cache_flat = pl.reshape(pools.cache, [ori_block_num * block_size, head_dim])
    with pl.at(level=pl.Level.CORE_GROUP, name_hint="prefill_csa_cache_write"):
        ori_cache_write_shim(kv, kv_cache_flat, pools.ori_slot_mapping, num_tokens)

    cmp_kv_flat, compress_state_flat = compressor_fn(
        x_normed,
        cmp_state.state, cmp_state.block_table,
        cmp_w.wkv, cmp_w.wgate, cmp_w.ape, cmp_w.norm_w,
        qkv.freqs_cos, qkv.freqs_sin, pools.cmp_kv,
        slots.position_ids, num_tokens, slots.cmp_slot_mapping, slots.state_slot_mapping,
    )
    cmp_kv = pl.reshape(cmp_kv_flat, [cmp_block_num, block_size, 1, head_dim])
    compress_state = pl.reshape(  # noqa — documentation binding: states the contract, unused by this body
        compress_state_flat, [state_block_num, state_block_size, state_dim]
    )
    # Half-width FP32 cos/sin rows for the indexer Q-RoPE: gather freqs at each token's position
    # and take the first HALF_ROPE columns (matches the golden's materialize_half_rope_tables).
    idx_cos = pl.create_tensor([tokens, half_rope], dtype=pl.FP32)
    idx_sin = pl.create_tensor([tokens, half_rope], dtype=pl.FP32)
    with pl.at(level=pl.Level.CORE_GROUP, name_hint="prefill_csa_idx_halfrope"):
        for idx_t in pl.range(tokens):
            idx_pos = pl.cast(pl.read(slots.position_ids, [idx_t]), pl.INDEX)
            idx_cos = pl.assemble(idx_cos, pl.cast(pl.slice(qkv.freqs_cos, [1, half_rope], [idx_pos, 0]), target_type=pl.FP32), [idx_t, 0])
            idx_sin = pl.assemble(idx_sin, pl.cast(pl.slice(qkv.freqs_sin, [1, half_rope], [idx_pos, 0]), target_type=pl.FP32), [idx_t, 0])

    cmp_topk_indices = pl.create_tensor([tokens, idx_topk], dtype=pl.INT32)
    idx_score_unused = pl.create_tensor([tokens, score_cap], dtype=pl.FP32)
    indexer_fn(
        x_normed, qr, qr_scale,
        idx_w.wq_b, idx_w.wq_b_scale, idx_w.weights_proj,
        idx_cos, idx_sin, qkv.freqs_cos, qkv.freqs_sin, idx_w.hadamard_idx,
        inner_state.state, inner_state.block_table,
        inner_w.wkv, inner_w.wgate, inner_w.ape, inner_w.norm_w,
        idx.cache, idx.scale, idx.block_table,
        idx_score_unused, cmp_topk_indices,
        slots.position_ids, num_tokens,
        slots.idx_slot_mapping, slots.inner_state_slot_mapping,
    )

    swa_indices = pl.create_tensor([tokens, win], dtype=pl.INT32)
    cmp_indices = pl.create_tensor([tokens, idx_topk], dtype=pl.INT32)
    for topk_block in pl.spmd((tokens + topk_token_tile - 1) // topk_token_tile,
                              name_hint="prefill_csa_sparse_idx_tile"):
        topk_t0 = topk_block * topk_token_tile
        for topk_dt in pl.range(topk_token_tile):
            t_idx = topk_t0 + topk_dt
            swa_row = pl.full([1, win], dtype=pl.INT32, value=-1)
            cmp_row = pl.full([1, idx_topk], dtype=pl.INT32, value=-1)
            if t_idx < num_tokens:
                abs_pos = pl.read(slots.position_ids, [t_idx])
                window_valid = pl.min(pl.cast(win, pl.INT32), abs_pos + 1)
                key_start_abs = abs_pos + 1 - window_valid
                for win_col in pl.range(win):
                    win_col_i32 = pl.cast(win_col, pl.INT32)
                    if win_col_i32 < window_valid:
                        key_abs = key_start_abs + win_col_i32
                        blk_slot = key_abs // block_size
                        blk = pl.read(pools.ori_block_table, [pl.cast(blk_slot, pl.INDEX)])
                        if blk >= 0:
                            row = pl.cast(blk * block_size + (key_abs - blk_slot * block_size), pl.INT32)
                            pl.write(swa_row, [0, win_col], row)
                visible_cmp = (abs_pos + 1) // compress_ratio
                for cmp_col in pl.range(idx_topk):
                    cmp_col_i32 = pl.cast(cmp_col, pl.INT32)
                    if cmp_col_i32 < visible_cmp:
                        topk_raw = pl.read(cmp_topk_indices, [t_idx, cmp_col])
                        if topk_raw >= 0:
                            if topk_raw < pl.cast(cmp_max_blocks * block_size, pl.INT32):
                                pl.write(cmp_row, [0, cmp_col], topk_raw)
            swa_indices = pl.assemble(swa_indices, swa_row, [t_idx, 0])
            cmp_indices = pl.assemble(cmp_indices, cmp_row, [t_idx, 0])

    attn_out = pl.create_tensor([tokens, d], dtype=pl.BF16)
    # Flatten the paged caches to rows: the sparse-attn block contracts over flat
    # KV rows; pool capacity stays here with the cache owner.
    ori_kv_flat = pl.reshape(pools.cache, [ori_max_blocks * block_size, head_dim])
    cmp_kv_flat = pl.reshape(cmp_kv, [cmp_block_num * block_size, head_dim])
    sparse_attn_fn(
        q, ori_kv_flat, swa_indices,
        cmp_kv_flat, pools.cmp_block_table,
        cmp_indices,
        attn_sink, num_tokens,
        rope_cos_t, rope_sin_t,
        o.wo_a, o.wo_b, o.wo_b_scale, attn_out,
    )

    hc_post_fn(attn_out, x_hc, post, comb, x_out, num_tokens)
    # The trailing return is bare: the dead-return EvalStmt artifact on this
    # path originates at the hc_post_prefill leaf call (reproduced inside the
    # hop), and the driver's own discarded return materializes nothing on the
    # jit-inline baseline (the inliner drops it).
    return


@pl.jit.inline
def prefill_attention_csa_shim(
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
    compress_state: pl.Tensor[[CSA_STATE_BLOCK_NUM, CSA_STATE_BLOCK_SIZE, MAIN_COMPRESS_STATE_DIM], pl.FP32],
    compress_state_block_table: pl.Tensor[[CSA_STATE_MAX_BLOCKS], pl.INT32],
    hadamard_idx: pl.Tensor[[IDX_HEAD_DIM, IDX_HEAD_DIM], pl.BF16],
    idx_wq_b: pl.Tensor[[Q_LORA, IDX_N_HEADS * IDX_HEAD_DIM], pl.INT8],
    idx_wq_b_scale: pl.Tensor[[IDX_N_HEADS * IDX_HEAD_DIM], pl.FP32],
    idx_weights_proj: pl.Tensor[[D, IDX_N_HEADS], pl.BF16],
    inner_wkv: pl.Tensor[[INNER_OUT_DIM, D], pl.BF16],
    inner_wgate: pl.Tensor[[INNER_OUT_DIM, D], pl.BF16],
    inner_ape: pl.Tensor[[COMPRESS_RATIO, INNER_OUT_DIM], pl.FP32],
    inner_norm_w: pl.Tensor[[IDX_HEAD_DIM], pl.BF16],
    inner_compress_state: pl.Tensor[[INNER_STATE_BLOCK_NUM, INNER_STATE_BLOCK_SIZE, INNER_COMPRESS_STATE_DIM], pl.FP32],
    inner_compress_state_block_table: pl.Tensor[[INNER_STATE_MAX_BLOCKS], pl.INT32],
    kv_cache: pl.InOut[pl.Tensor[[CSA_ORI_BLOCK_NUM, BLOCK_SIZE, 1, HEAD_DIM], pl.BF16]],
    ori_block_table: pl.Tensor[[SPARSE_ORI_MAX_BLOCKS], pl.INT32],
    ori_slot_mapping: pl.Tensor[[T], pl.INT64],
    cmp_kv: pl.Out[pl.Tensor[[CSA_CMP_BLOCK_NUM, BLOCK_SIZE, 1, HEAD_DIM], pl.BF16]],
    cmp_block_table: pl.Tensor[[SPARSE_CMP_MAX_BLOCKS], pl.INT32],
    idx_kv_cache: pl.Out[pl.Tensor[[PREFILL_IDX_BLOCK_NUM, BLOCK_SIZE, 1, IDX_HEAD_DIM], pl.INT8]],
    idx_kv_scale: pl.Out[pl.Tensor[[PREFILL_IDX_BLOCK_NUM, BLOCK_SIZE, 1, 1], pl.FP32]],
    idx_block_table: pl.Tensor[[IDX_CACHE_MAX_BLOCKS], pl.INT32],
    position_ids: pl.Tensor[[T], pl.INT32],
    cmp_slot_mapping: pl.Tensor[[T], pl.INT64],
    idx_slot_mapping: pl.Tensor[[T], pl.INT64],
    state_slot_mapping: pl.Tensor[[T], pl.INT64],
    inner_state_slot_mapping: pl.Tensor[[T], pl.INT64],
    attn_sink: pl.Tensor[[H], pl.FP32],
    wo_a: pl.Tensor[[O_GROUPS, O_LORA, O_GROUP_IN], pl.BF16],
    wo_b: pl.Tensor[[D, O_GROUPS * O_LORA], pl.INT8],
    wo_b_scale: pl.Tensor[[D], pl.FP32],
    x_out: pl.Out[pl.Tensor[[T, HC_MULT, D], pl.FP32]],
    num_tokens: pl.Scalar[pl.INT32],
):
    """The jit-inline ABI hop over the ``prefill_attention_csa`` expansion.

    For traced bodies that must call the block through a callable argument
    (the FWD driver's step expansions) — an expansion body cannot call
    another expansion, but it can call this jit-inline hop, whose own
    sub-kernel trace gets a fresh expansion context. The tier-2 cleanup
    prefix inlines the hop away. The flat parameters are the historical
    jit-inline ABI verbatim.
    """
    prefill_attention_csa(
        hc_pre, rms_norm_shim, materialize_rope_rows_shim, qkv_proj_rope_shim, prefill_compressor_ratio4_shim, prefill_indexer_shim, prefill_sparse_attn_shim, hc_post_prefill_shim,
        x_hc,
        HcMix(hc_attn_fn, hc_attn_scale, hc_attn_base),
        QkvRope(attn_norm_w, wq_a, wq_b, wq_b_scale, wkv, gamma_cq, gamma_ckv, freqs_cos, freqs_sin),
        CmpWeights(cmp_wkv, cmp_wgate, cmp_ape, cmp_norm_w),
        CmpState(compress_state, compress_state_block_table),
        IdxWeights(idx_wq_b, idx_wq_b_scale, idx_weights_proj, hadamard_idx),
        CmpWeights(inner_wkv, inner_wgate, inner_ape, inner_norm_w),
        CmpState(inner_compress_state, inner_compress_state_block_table),
        PrefillKvPools(kv_cache, ori_slot_mapping, ori_block_table, cmp_kv, cmp_block_table),
        IdxKv(idx_kv_cache, idx_kv_scale, idx_block_table),
        PrefillCsaSlots(
            position_ids, cmp_slot_mapping, idx_slot_mapping,
            state_slot_mapping, inner_state_slot_mapping,
        ),
        attn_sink,
        OProj(wo_a, wo_b, wo_b_scale),
        x_out,
        num_tokens,
    )
    return kv_cache, cmp_kv, compress_state, idx_kv_cache, idx_kv_scale, inner_compress_state, x_out


@pl.jit
def prefill_attention_csa_test(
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
    compress_state: pl.Tensor[
        [CSA_STATE_BLOCK_NUM, CSA_STATE_BLOCK_SIZE, MAIN_COMPRESS_STATE_DIM], pl.FP32
    ],
    compress_state_block_table: pl.Tensor[[CSA_STATE_MAX_BLOCKS], pl.INT32],
    hadamard_idx: pl.Tensor[[IDX_HEAD_DIM, IDX_HEAD_DIM], pl.BF16],
    idx_wq_b: pl.Tensor[[Q_LORA, IDX_N_HEADS * IDX_HEAD_DIM], pl.INT8],
    idx_wq_b_scale: pl.Tensor[[IDX_N_HEADS * IDX_HEAD_DIM], pl.FP32],
    idx_weights_proj: pl.Tensor[[D, IDX_N_HEADS], pl.BF16],
    inner_wkv: pl.Tensor[[INNER_OUT_DIM, D], pl.BF16],
    inner_wgate: pl.Tensor[[INNER_OUT_DIM, D], pl.BF16],
    inner_ape: pl.Tensor[[COMPRESS_RATIO, INNER_OUT_DIM], pl.FP32],
    inner_norm_w: pl.Tensor[[IDX_HEAD_DIM], pl.BF16],
    inner_compress_state: pl.Tensor[
        [INNER_STATE_BLOCK_NUM, INNER_STATE_BLOCK_SIZE, INNER_COMPRESS_STATE_DIM], pl.FP32
    ],
    inner_compress_state_block_table: pl.Tensor[[INNER_STATE_MAX_BLOCKS], pl.INT32],
    kv_cache: pl.InOut[pl.Tensor[[CSA_ORI_BLOCK_NUM, BLOCK_SIZE, 1, HEAD_DIM], pl.BF16]],
    ori_block_table: pl.Tensor[[SPARSE_ORI_MAX_BLOCKS], pl.INT32],
    ori_slot_mapping: pl.Tensor[[T], pl.INT64],
    cmp_kv: pl.Out[pl.Tensor[[CSA_CMP_BLOCK_NUM, BLOCK_SIZE, 1, HEAD_DIM], pl.BF16]],
    cmp_block_table: pl.Tensor[[SPARSE_CMP_MAX_BLOCKS], pl.INT32],
    idx_kv_cache: pl.InOut[pl.Tensor[[PREFILL_IDX_BLOCK_NUM, BLOCK_SIZE, 1, IDX_HEAD_DIM], pl.INT8]],
    idx_kv_scale: pl.InOut[pl.Tensor[[PREFILL_IDX_BLOCK_NUM, BLOCK_SIZE, 1, 1], pl.FP32]],
    idx_block_table: pl.Tensor[[IDX_CACHE_MAX_BLOCKS], pl.INT32],
    position_ids: pl.Tensor[[T], pl.INT32],
    cmp_slot_mapping: pl.Tensor[[T], pl.INT64],
    idx_slot_mapping: pl.Tensor[[T], pl.INT64],
    state_slot_mapping: pl.Tensor[[T], pl.INT64],
    inner_state_slot_mapping: pl.Tensor[[T], pl.INT64],
    attn_sink: pl.Tensor[[H], pl.FP32],
    wo_a: pl.Tensor[[O_GROUPS, O_LORA, O_GROUP_IN], pl.BF16],
    wo_b: pl.Tensor[[D, O_GROUPS * O_LORA], pl.INT8],
    wo_b_scale: pl.Tensor[[D], pl.FP32],
    x_out: pl.Out[pl.Tensor[[T, HC_MULT, D], pl.FP32]],
    num_tokens: pl.Scalar[pl.INT32],
):
    prefill_attention_csa(
        hc_pre, rms_norm_shim, materialize_rope_rows_shim, qkv_proj_rope_shim, prefill_compressor_ratio4_shim, prefill_indexer_shim, prefill_sparse_attn_shim, hc_post_prefill_shim,
        x_hc,
        HcMix(hc_attn_fn, hc_attn_scale, hc_attn_base),
        QkvRope(attn_norm_w, wq_a, wq_b, wq_b_scale, wkv, gamma_cq, gamma_ckv, freqs_cos, freqs_sin),
        CmpWeights(cmp_wkv, cmp_wgate, cmp_ape, cmp_norm_w),
        CmpState(compress_state, compress_state_block_table),
        IdxWeights(idx_wq_b, idx_wq_b_scale, idx_weights_proj, hadamard_idx),
        CmpWeights(inner_wkv, inner_wgate, inner_ape, inner_norm_w),
        CmpState(inner_compress_state, inner_compress_state_block_table),
        PrefillKvPools(kv_cache, ori_slot_mapping, ori_block_table, cmp_kv, cmp_block_table),
        IdxKv(idx_kv_cache, idx_kv_scale, idx_block_table),
        PrefillCsaSlots(
            position_ids, cmp_slot_mapping, idx_slot_mapping,
            state_slot_mapping, inner_state_slot_mapping,
        ),
        attn_sink, OProj(wo_a, wo_b, wo_b_scale),
        x_out, num_tokens,
    )
    return kv_cache, cmp_kv, compress_state, idx_kv_cache, idx_kv_scale, inner_compress_state, x_out


def golden_prefill_attention_csa(tensors: dict[str, Any]):
    """Torch reference for token-major packed CSA with overlay compressor/indexer."""
    import torch

    num_tokens = int(tensors["num_tokens"])
    x_hc_rect = tensors["x_hc"].view(B, S, HC_MULT, D)
    x_hc_flat = x_hc_rect.view(T, HC_MULT, D)
    x_mixed = torch.zeros(T, D, dtype=torch.bfloat16)
    post = torch.zeros(T, HC_MULT, dtype=torch.float32)
    comb = torch.zeros(T, HC_MULT * HC_MULT, dtype=torch.float32)
    golden_hc_pre({
        "x": x_hc_flat,
        "hc_fn": tensors["hc_attn_fn"],
        "hc_scale": tensors["hc_attn_scale"],
        "hc_base": tensors["hc_attn_base"],
        "x_mixed": x_mixed,
        "post": post,
        "comb": comb,
    })

    q = torch.zeros(T, H, HEAD_DIM, dtype=torch.bfloat16)
    kv = torch.zeros(T, HEAD_DIM, dtype=torch.bfloat16)
    qr = torch.zeros(T, Q_LORA, dtype=torch.int8)
    qr_scale = torch.zeros(T, 1, dtype=torch.float32)
    x_normed = golden_rms_norm(x_mixed, tensors["attn_norm_w"])
    rope_cos_t = torch.zeros(T, ROPE_HEAD_DIM, dtype=torch.bfloat16)
    rope_sin_t = torch.zeros(T, ROPE_HEAD_DIM, dtype=torch.bfloat16)
    positions = tensors["position_ids"].to(torch.long)
    rope_cos_t = tensors["freqs_cos"].index_select(0, positions).contiguous()
    rope_sin_t = tensors["freqs_sin"].index_select(0, positions).contiguous()
    golden_qkv_proj_rope({
        "x": x_normed.view(T, D),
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
        "qr": qr,
        "qr_scale": qr_scale,
    })

    golden_prefill_compressor_ratio4({
        "x": x_normed.view(T, D),
        "compress_state": tensors["compress_state"],
        "compress_state_block_table": tensors["compress_state_block_table"],
        "wkv": tensors["cmp_wkv"],
        "wgate": tensors["cmp_wgate"],
        "ape": tensors["cmp_ape"],
        "norm_w": tensors["cmp_norm_w"],
        "freqs_cos": tensors["freqs_cos"],
        "freqs_sin": tensors["freqs_sin"],
        "cmp_kv": tensors["cmp_kv"],
        "position_ids": tensors["position_ids"],
        "num_tokens": tensors["num_tokens"],
        "cmp_slot_mapping": tensors["cmp_slot_mapping"],
        "state_slot_mapping": tensors["state_slot_mapping"],
    })
    idx_cos = rope_cos_t[:, :HALF_ROPE].float().contiguous()
    idx_sin = rope_sin_t[:, :HALF_ROPE].float().contiguous()
    cmp_topk_indices, _idx_score = golden_prefill_indexer_core({
        "x": x_normed.view(T, D),
        "qr": qr,
        "qr_scale": qr_scale,
        "wq_b": tensors["idx_wq_b"],
        "wq_b_scale": tensors["idx_wq_b_scale"],
        "weights_proj": tensors["idx_weights_proj"],
        "cos": idx_cos,
        "sin": idx_sin,
        "freqs_cos": tensors["freqs_cos"],
        "freqs_sin": tensors["freqs_sin"],
        "hadamard": tensors["hadamard_idx"],
        "inner_compress_state": tensors["inner_compress_state"],
        "inner_compress_state_block_table": tensors["inner_compress_state_block_table"],
        "inner_wkv": tensors["inner_wkv"],
        "inner_wgate": tensors["inner_wgate"],
        "inner_ape": tensors["inner_ape"],
        "inner_norm_w": tensors["inner_norm_w"],
        "idx_kv_cache": tensors["idx_kv_cache"],
        "idx_kv_scale": tensors["idx_kv_scale"],
        "idx_block_table": tensors["idx_block_table"],
        "position_ids": tensors["position_ids"],
        "num_tokens": tensors["num_tokens"],
        "idx_slot_mapping": tensors["idx_slot_mapping"],
        "inner_state_slot_mapping": tensors["inner_state_slot_mapping"],
    })

    kv_cache_in = tensors["kv_cache"].clone()
    kv_cache_flat = kv_cache_in.view(CSA_ORI_BLOCK_NUM * BLOCK_SIZE, HEAD_DIM)
    for t in range(num_tokens):
        dst_row = int(tensors["ori_slot_mapping"][t].item())
        if dst_row >= 0:
            kv_cache_flat[dst_row, :] = kv[t]

    def cache_row_from_table(table: Any, slot: Any):
        block = slot // BLOCK_SIZE
        intra = slot % BLOCK_SIZE
        phys_block = int(table[block].item())
        if phys_block < 0:
            return -1
        return phys_block * BLOCK_SIZE + intra

    def assemble_sparse_indices(cmp_topk: Any):
        swa_idx = torch.full((T, WIN), -1, dtype=torch.int32)
        cmp_idx = torch.full((T, IDX_TOPK), -1, dtype=torch.int32)
        pos = tensors["position_ids"]
        ori_table = tensors["ori_block_table"]
        cmp_cap = SPARSE_CMP_MAX_BLOCKS * BLOCK_SIZE
        for t in range(num_tokens):
            abs_pos = int(pos[t].item())
            window_valid = min(WIN, abs_pos + 1)
            key_start_abs = abs_pos + 1 - window_valid
            for k, key_abs in enumerate(range(key_start_abs, abs_pos + 1)):
                row = cache_row_from_table(ori_table, key_abs)
                if row >= 0:
                    swa_idx[t, k] = row
            visible_cmp = (abs_pos + 1) // COMPRESS_RATIO
            for ck, raw_t in enumerate(cmp_topk[t, :IDX_TOPK].tolist()):
                raw = int(raw_t)
                if raw >= 0 and raw < visible_cmp and raw < cmp_cap:
                    cmp_idx[t, ck] = raw
        return swa_idx, cmp_idx

    swa_indices, cmp_indices = assemble_sparse_indices(cmp_topk_indices)
    attn_out = torch.zeros(T, D, dtype=torch.bfloat16)
    golden_prefill_sparse_attn({
        "q": q,
        "ori_kv": kv_cache_in,
        "swa_indices": swa_indices,
        "cmp_kv": tensors["cmp_kv"],
        "cmp_block_table": tensors["cmp_block_table"],
        "cmp_indices": cmp_indices,
        "attn_sink": tensors["attn_sink"],
        "num_tokens": tensors["num_tokens"],
        "freqs_cos": rope_cos_t,
        "freqs_sin": rope_sin_t,
        "wo_a": tensors["wo_a"],
        "wo_b": tensors["wo_b"],
        "wo_b_scale": tensors["wo_b_scale"],
        "attn_out": attn_out,
    })

    tensors["kv_cache"][:] = kv_cache_in

    y = torch.zeros(T, HC_MULT, D, dtype=torch.float32)
    golden_hc_post_prefill({
        "x": attn_out,
        "residual": tensors["x_hc"],
        "post": post,
        "comb": comb,
        "y": y,
        "num_tokens": tensors["num_tokens"],
    })
    tensors["x_out"][:] = y


@functools.lru_cache(maxsize=None)
def _state_block_table(max_blocks: Any, physical_blocks: Any):
    """Constant scrambled state block table [max_blocks]."""
    import torch
    blocks = torch.arange(max_blocks, dtype=torch.int32)
    return (blocks * 17 + 3) % physical_blocks


def build_tensor_specs(start_pos: int = START_POS, num_tokens: int = T) -> list[TensorSpec | ScalarSpec]:
    import torch
    from golden import ScalarSpec, TensorSpec
    from rope_tables import build_deepseek_v4_rope_tables

    shared_freqs_cos, shared_freqs_sin = build_deepseek_v4_rope_tables(M, COMPRESS_RATIO, dtype=torch.bfloat16)

    # Single-request geometry: q_len = num_tokens (active prefix), context_len =
    # start_pos (absolute position base, a multiple of S=WIN under chunked prefill).
    context_len = start_pos
    q_len = num_tokens
    if num_tokens <= 0 or num_tokens > T:
        raise ValueError(f"num_tokens must be in [1, {T}], got {num_tokens}")
    if context_len < 0:
        raise ValueError(f"context length must be non-negative, got {context_len}")
    max_position = context_len + q_len - 1 if q_len > 0 else 0
    if max_position >= MAX_SEQ_LEN:
        raise ValueError(f"position id {max_position} exceeds MAX_SEQ_LEN={MAX_SEQ_LEN}")
    max_visible_cmp = (context_len + q_len) // COMPRESS_RATIO
    max_sparse_rows = WIN + max_visible_cmp
    if max_sparse_rows > SPARSE_PREFILL_SPARSE_PAD:
        raise ValueError(
            f"needs {max_sparse_rows} sparse rows; current packed sparse CSA cap is {SPARSE_PREFILL_SPARSE_PAD}"
        )
    if max_visible_cmp > SPARSE_CMP_MAX_BLOCKS * BLOCK_SIZE:
        raise ValueError(
            f"needs {max_visible_cmp} compressed slots; current cmp cache cap is "
            f"{SPARSE_CMP_MAX_BLOCKS * BLOCK_SIZE}"
        )
    def token_pos():
        # Single-request absolute positions: pos[t] = context_len + local_idx
        # Padding rows keep their arange default; they are inactive.
        pos = torch.arange(T, dtype=torch.int32)
        for local_s in range(q_len):
            pos[local_s] = context_len + local_s
        return pos

    def cmp_write_records():
        pos = token_pos()
        records = []
        for t in range(num_tokens):
            abs_pos = int(pos[t].item())
            if (abs_pos + 1) % COMPRESS_RATIO == 0:
                cmp_slot = (abs_pos + 1) // COMPRESS_RATIO - 1
                records.append((t, cmp_slot))
        if len(records) > MAX_CMP_WRITES:
            raise ValueError(f"CSA fixture generated {len(records)} compressed writes, cap is {MAX_CMP_WRITES}")
        return records

    def init_x_hc():
        x = torch.empty(T, HC_MULT, D).uniform_(-1, 1)
        x[num_tokens:] = 0
        return x
    # Real layer-8 (CSA, ratio-4) hc_attn scale/base (fn synthetic at real magnitude). A
    # synthetic scale=0.5/base=0 leaves hc_pre post~=1 + near-uniform comb, cancelling attn_out
    # and the hc residual to near-zero in x_out where W8A8 noise blows up the relative tail.
    # Mirrors decode_attention_csa.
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
        return (torch.rand(D, Q_LORA) - 0.5) * D ** -0.5
    def init_wq_b():
        return (torch.rand(Q_LORA, H * HEAD_DIM) - 0.5) * Q_LORA ** -0.5
    def init_wkv():
        return (torch.rand(D, HEAD_DIM) - 0.5) * D ** -0.5
    def init_gamma_cq():
        return torch.ones(Q_LORA)
    def init_gamma_ckv():
        return torch.ones(HEAD_DIM)
    def init_freqs_cos():
        return shared_freqs_cos.clone()
    def init_freqs_sin():
        return shared_freqs_sin.clone()
    # Quant-faithful CSA (ratio-4) main compressor fixtures (mean l8/l32 of extract_weights_flash):
    # zero-mean Gaussian BF16 weights at the measured std; RMSNorm gamma near the measured mean.
    # Mirrors decode_attention_csa / decode_compressor_ratio4.
    def init_cmp_wkv():
        return torch.randn(MAIN_OUT_DIM, D) * 0.0245
    def init_cmp_wgate():
        return torch.randn(MAIN_OUT_DIM, D) * 0.0388
    def init_cmp_ape():
        return torch.randn(COMPRESS_RATIO, MAIN_OUT_DIM) * 0.1243
    def init_cmp_norm_w():
        return 0.9666 + torch.randn(HEAD_DIM,) * 0.1929
    state_table = _state_block_table(CSA_STATE_MAX_BLOCKS, CSA_STATE_PHYSICAL_BLOCKS)
    def init_compress_state_block_table():
        return state_table.clone()
    def state_row(abs_pos: Any):
        if abs_pos < 0 or abs_pos >= MAX_SEQ_LEN:
            return -1
        block = abs_pos // CSA_STATE_BLOCK_SIZE
        intra = abs_pos % CSA_STATE_BLOCK_SIZE
        return int(state_table[block].item()) * CSA_STATE_BLOCK_SIZE + intra
    def init_compress_state():
        state = torch.zeros(CSA_STATE_BLOCK_NUM, CSA_STATE_BLOCK_SIZE, MAIN_COMPRESS_STATE_DIM)
        flat = state.view(-1, MAIN_COMPRESS_STATE_DIM)
        for abs_pos in range(max(0, context_len - MAIN_STATE_LEN), context_len):
            row = state_row(abs_pos)
            if row >= 0:
                flat[row] = (torch.rand(MAIN_COMPRESS_STATE_DIM,) - 0.5) * 0.05
        return state
    def init_hadamard_idx():
        h = torch.ones((1, 1))
        while h.shape[0] < IDX_HEAD_DIM:
            h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
        return h * (IDX_HEAD_DIM ** -0.5)
    # Quant-faithful indexer inner compressor fixtures (mean l8/l32 of extract_weights_flash):
    # zero-mean Gaussian BF16 weights at the measured std; RMSNorm gamma near the measured mean.
    # Mirrors decode_attention_csa / decode_indexer.
    def init_inner_wkv():
        return torch.randn(INNER_OUT_DIM, D) * 0.0293
    def init_inner_wgate():
        return torch.randn(INNER_OUT_DIM, D) * 0.0512
    def init_inner_ape():
        return torch.randn(COMPRESS_RATIO, INNER_OUT_DIM) * 0.1528
    def init_inner_norm_w():
        return 0.6850 + torch.randn(IDX_HEAD_DIM,) * 0.2610
    inner_state_table = _state_block_table(
        INNER_STATE_MAX_BLOCKS,
        CSA_INNER_STATE_PHYSICAL_BLOCKS,
    )
    def init_inner_compress_state_block_table():
        return inner_state_table.clone()
    def inner_state_row(abs_pos: Any):
        if abs_pos < 0 or abs_pos >= MAX_SEQ_LEN:
            return -1
        block = abs_pos // INNER_STATE_BLOCK_SIZE
        intra = abs_pos % INNER_STATE_BLOCK_SIZE
        return int(inner_state_table[block].item()) * INNER_STATE_BLOCK_SIZE + intra
    def init_inner_compress_state():
        state = torch.zeros(INNER_STATE_BLOCK_NUM, INNER_STATE_BLOCK_SIZE, INNER_COMPRESS_STATE_DIM)
        flat = state.view(-1, INNER_COMPRESS_STATE_DIM)
        for abs_pos in range(max(0, context_len - INNER_STATE_LEN), context_len):
            row = inner_state_row(abs_pos)
            if row >= 0:
                flat[row] = (torch.rand(INNER_COMPRESS_STATE_DIM,) - 0.5) * 0.05
        return state
    # C8 historical index cache: completed compressed slots hold INT8 + a per-position dequant scale.
    # Build both from one bf16-rounded random draw so cache and scale stay consistent.
    _idx_hist = {}
    def _build_idx_hist():
        if "cache" in _idx_hist:
            return
        cache_i8 = torch.zeros(PREFILL_IDX_BLOCK_NUM, BLOCK_SIZE, 1, IDX_HEAD_DIM, dtype=torch.int8)
        scale = torch.zeros(PREFILL_IDX_BLOCK_NUM, BLOCK_SIZE, 1, 1)
        c_flat = cache_i8.view(PREFILL_IDX_BLOCK_NUM * BLOCK_SIZE, IDX_HEAD_DIM)
        s_flat = scale.view(PREFILL_IDX_BLOCK_NUM * BLOCK_SIZE, 1)
        table = init_idx_block_table()
        completed = context_len // COMPRESS_RATIO
        for cmp_slot in range(completed):
            if cmp_slot >= SPARSE_CMP_MAX_BLOCKS * BLOCK_SIZE:
                break
            row = cache_row_from_table(table, cmp_slot)
            if row >= 0:
                hist_bf16 = ((torch.rand(IDX_HEAD_DIM,) - 0.5) * 0.05).to(torch.bfloat16)
                hi8, hsc = _idx_int8_quant_per_row(hist_bf16.float().view(1, IDX_HEAD_DIM))
                c_flat[row] = hi8.view(IDX_HEAD_DIM)
                s_flat[row] = hsc.view(1)
        _idx_hist["cache"] = cache_i8
        _idx_hist["scale"] = scale
    def init_idx_kv_cache():
        _build_idx_hist()
        return _idx_hist["cache"].clone()
    def init_idx_kv_scale():
        _build_idx_hist()
        return _idx_hist["scale"].clone()
    def init_kv_cache():
        cache = torch.zeros(CSA_ORI_BLOCK_NUM, BLOCK_SIZE, 1, HEAD_DIM)
        cache_flat = cache.view(CSA_ORI_BLOCK_NUM * BLOCK_SIZE, HEAD_DIM)
        table = init_ori_block_table()
        start = max(0, context_len - WIN)
        for abs_pos in range(start, context_len):
            row = cache_row_from_table(table, abs_pos)
            value = (torch.rand(HEAD_DIM,) - 0.5) * 0.1
            if row >= 0:
                cache_flat[row] = value.to(torch.bfloat16)
        return cache
    def init_ori_block_table():
        table = torch.full((SPARSE_ORI_MAX_BLOCKS,), -1, dtype=torch.int32)
        for block in range(SPARSE_ORI_MAX_BLOCKS):
            table[block] = block
        return table
    def init_ori_slot_mapping():
        mapping = torch.full((T,), -1, dtype=torch.int64)
        pos = token_pos()
        table = init_ori_block_table()
        for t in range(num_tokens):
            mapping[t] = cache_row_from_table(table, int(pos[t].item()))
        return mapping
    def init_cmp_kv():
        cache = torch.zeros(CSA_CMP_BLOCK_NUM, BLOCK_SIZE, 1, HEAD_DIM)
        cache_flat = cache.view(CSA_CMP_BLOCK_NUM * BLOCK_SIZE, HEAD_DIM)
        table = init_cmp_block_table()
        completed = context_len // COMPRESS_RATIO
        for cmp_slot in range(completed):
            if cmp_slot >= SPARSE_CMP_MAX_BLOCKS * BLOCK_SIZE:
                break
            row = cache_row_from_table(table, cmp_slot)
            value = (torch.rand(HEAD_DIM,) - 0.5) * 0.1
            if row >= 0:
                cache_flat[row] = value.to(torch.bfloat16)
        return cache
    def init_cmp_block_table():
        table = torch.full((SPARSE_CMP_MAX_BLOCKS,), -1, dtype=torch.int32)
        for block in range(SPARSE_CMP_MAX_BLOCKS):
            table[block] = block
        return table
    def init_idx_block_table():
        table = torch.full((IDX_CACHE_MAX_BLOCKS,), -1, dtype=torch.int32)
        for block in range(IDX_CACHE_MAX_BLOCKS):
            table[block] = block
        return table
    def cache_row_from_table(table: Any, slot: Any):
        block = slot // BLOCK_SIZE
        intra = slot % BLOCK_SIZE
        phys_block = int(table[block].item())
        if phys_block < 0:
            return -1
        return phys_block * BLOCK_SIZE + intra
    def init_position_ids():
        return token_pos()
    def init_cmp_slot_mapping():
        mapping = torch.full((T,), -1, dtype=torch.int64)
        table = init_cmp_block_table()
        records = cmp_write_records()
        for token_id, cmp_slot in records:
            mapping[token_id] = cache_row_from_table(table, cmp_slot)
        return mapping
    def init_idx_slot_mapping():
        mapping = torch.full((T,), -1, dtype=torch.int64)
        table = init_idx_block_table()
        records = cmp_write_records()
        for token_id, cmp_slot in records:
            mapping[token_id] = cache_row_from_table(table, cmp_slot)
        return mapping
    def init_state_slot_mapping():
        mapping = torch.full((T,), -1, dtype=torch.int64)
        pos = token_pos()
        for t in range(num_tokens):
            mapping[t] = state_row(int(pos[t].item()))
        return mapping
    def init_inner_state_slot_mapping():
        mapping = torch.full((T,), -1, dtype=torch.int64)
        pos = token_pos()
        for t in range(num_tokens):
            mapping[t] = inner_state_row(int(pos[t].item()))
        return mapping
    def init_attn_sink():
        return torch.zeros(H)
    def init_wo_a():
        return (torch.rand(O_GROUPS, O_LORA, O_GROUP_IN) - 0.5) * O_GROUP_IN ** -0.5
    def init_wo_b():
        return (torch.rand(D, O_GROUPS * O_LORA) - 0.5) * (O_GROUPS * O_LORA) ** -0.5

    wq_b_bf16 = init_wq_b().to(torch.bfloat16)
    wq_b_i8, wq_b_scale = _quant_w_per_output_channel_local(wq_b_bf16)
    wo_b_bf16 = init_wo_b().to(torch.bfloat16)
    wo_b_i8, wo_b_scale = _quant_w_per_channel(wo_b_bf16)
    # Indexer Q up-proj + weights projection (mirrors the standalone prefill_indexer fixtures).
    idx_wq_b_i8_T, idx_wq_b_scale = gen_shared_weight((IDX_N_HEADS * IDX_HEAD_DIM, Q_LORA), dequant_std=0.108, chan_cv=0.56)
    idx_wq_b_i8 = idx_wq_b_i8_T.t().contiguous()

    return [
        TensorSpec("x_hc", [T, HC_MULT, D], torch.float32, init_value=init_x_hc),
        TensorSpec("hc_attn_fn", [MIX_HC, HC_DIM], torch.float32, init_value=init_hc_attn_fn),
        TensorSpec("hc_attn_scale", [3], torch.float32, init_value=init_hc_attn_scale),
        TensorSpec("hc_attn_base", [MIX_HC], torch.float32, init_value=init_hc_attn_base),
        TensorSpec("attn_norm_w", [D], torch.bfloat16, init_value=init_attn_norm_w),
        TensorSpec("wq_a", [D, Q_LORA], torch.bfloat16, init_value=init_wq_a),
        TensorSpec("wq_b", [Q_LORA, H * HEAD_DIM], torch.int8, init_value=lambda: wq_b_i8),
        TensorSpec("wq_b_scale", [H * HEAD_DIM], torch.float32, init_value=lambda: wq_b_scale),
        TensorSpec("wkv", [D, HEAD_DIM], torch.bfloat16, init_value=init_wkv),
        TensorSpec("gamma_cq", [Q_LORA], torch.bfloat16, init_value=init_gamma_cq),
        TensorSpec("gamma_ckv", [HEAD_DIM], torch.bfloat16, init_value=init_gamma_ckv),
        TensorSpec("freqs_cos", [MAX_SEQ_LEN, ROPE_HEAD_DIM], torch.bfloat16, init_value=init_freqs_cos),
        TensorSpec("freqs_sin", [MAX_SEQ_LEN, ROPE_HEAD_DIM], torch.bfloat16, init_value=init_freqs_sin),
        TensorSpec("cmp_wkv", [MAIN_OUT_DIM, D], torch.bfloat16, init_value=init_cmp_wkv),
        TensorSpec("cmp_wgate", [MAIN_OUT_DIM, D], torch.bfloat16, init_value=init_cmp_wgate),
        TensorSpec("cmp_ape", [COMPRESS_RATIO, MAIN_OUT_DIM], torch.float32, init_value=init_cmp_ape),
        TensorSpec("cmp_norm_w", [HEAD_DIM], torch.bfloat16, init_value=init_cmp_norm_w),
        TensorSpec(
            "compress_state",
            [CSA_STATE_BLOCK_NUM, CSA_STATE_BLOCK_SIZE, MAIN_COMPRESS_STATE_DIM],
            torch.float32,
            init_value=init_compress_state,
        ),
        TensorSpec("compress_state_block_table", [CSA_STATE_MAX_BLOCKS], torch.int32, init_value=init_compress_state_block_table),
        TensorSpec("hadamard_idx", [IDX_HEAD_DIM, IDX_HEAD_DIM], torch.bfloat16, init_value=init_hadamard_idx),
        TensorSpec("idx_wq_b", [Q_LORA, IDX_N_HEADS * IDX_HEAD_DIM], torch.int8, init_value=lambda: idx_wq_b_i8),
        TensorSpec("idx_wq_b_scale", [IDX_N_HEADS * IDX_HEAD_DIM], torch.float32, init_value=lambda: idx_wq_b_scale),
        TensorSpec("idx_weights_proj", [D, IDX_N_HEADS], torch.bfloat16, init_value=lambda: (torch.randn(D, IDX_N_HEADS) * 0.2313).to(torch.bfloat16)),
        TensorSpec("inner_wkv", [INNER_OUT_DIM, D], torch.bfloat16, init_value=init_inner_wkv),
        TensorSpec("inner_wgate", [INNER_OUT_DIM, D], torch.bfloat16, init_value=init_inner_wgate),
        TensorSpec("inner_ape", [COMPRESS_RATIO, INNER_OUT_DIM], torch.float32, init_value=init_inner_ape),
        TensorSpec("inner_norm_w", [IDX_HEAD_DIM], torch.bfloat16, init_value=init_inner_norm_w),
        TensorSpec(
            "inner_compress_state",
            [INNER_STATE_BLOCK_NUM, INNER_STATE_BLOCK_SIZE, INNER_COMPRESS_STATE_DIM],
            torch.float32,
            init_value=init_inner_compress_state,
        ),
        TensorSpec("inner_compress_state_block_table", [INNER_STATE_MAX_BLOCKS], torch.int32, init_value=init_inner_compress_state_block_table),
        TensorSpec("kv_cache", [CSA_ORI_BLOCK_NUM, BLOCK_SIZE, 1, HEAD_DIM], torch.bfloat16,
                   init_value=init_kv_cache, is_output=True),
        TensorSpec("ori_block_table", [SPARSE_ORI_MAX_BLOCKS], torch.int32, init_value=init_ori_block_table),
        TensorSpec("ori_slot_mapping", [T], torch.int64, init_value=init_ori_slot_mapping),
        # Compressor / indexer caches are written in-place but not validated here
        # (decode parity); the dedicated prefill_compressor_ratio4 and
        # prefill_indexer tests cover them.
        TensorSpec(
            "cmp_kv",
            [CSA_CMP_BLOCK_NUM, BLOCK_SIZE, 1, HEAD_DIM],
            torch.bfloat16,
            init_value=init_cmp_kv,
        ),
        TensorSpec("cmp_block_table", [SPARSE_CMP_MAX_BLOCKS], torch.int32, init_value=init_cmp_block_table),
        TensorSpec(
            "idx_kv_cache",
            [PREFILL_IDX_BLOCK_NUM, BLOCK_SIZE, 1, IDX_HEAD_DIM],
            torch.int8,
            init_value=init_idx_kv_cache,
        ),
        TensorSpec(
            "idx_kv_scale",
            [PREFILL_IDX_BLOCK_NUM, BLOCK_SIZE, 1, 1],
            torch.float32,
            init_value=init_idx_kv_scale,
        ),
        TensorSpec("idx_block_table", [IDX_CACHE_MAX_BLOCKS], torch.int32, init_value=init_idx_block_table),
        TensorSpec("position_ids", [T], torch.int32, init_value=init_position_ids),
        TensorSpec("cmp_slot_mapping", [T], torch.int64, init_value=init_cmp_slot_mapping),
        TensorSpec("idx_slot_mapping", [T], torch.int64, init_value=init_idx_slot_mapping),
        TensorSpec("state_slot_mapping", [T], torch.int64, init_value=init_state_slot_mapping),
        TensorSpec("inner_state_slot_mapping", [T], torch.int64, init_value=init_inner_state_slot_mapping),
        TensorSpec("attn_sink", [H], torch.float32, init_value=init_attn_sink),
        TensorSpec("wo_a", [O_GROUPS, O_LORA, O_GROUP_IN], torch.bfloat16, init_value=init_wo_a),
        TensorSpec("wo_b", [D, O_GROUPS * O_LORA], torch.int8, init_value=lambda: wo_b_i8),
        TensorSpec("wo_b_scale", [D], torch.float32, init_value=lambda: wo_b_scale),
        TensorSpec("x_out", [T, HC_MULT, D], torch.float32, is_output=True),
        ScalarSpec("num_tokens", torch.int32, num_tokens),
    ]


def valid_ratio_reldiff(
    num_tokens: int,
    diff_thd: float,
    pct_thd: float,
    max_diff_hd: float,
):
    """Relative-diff comparator restricted to the valid (active) token rows.

    Mirrors decode_attention_csa's ``ratio_reldiff`` bar and prefill_layer's
    ``valid_ratio_reldiff`` pattern: the packed buffer carries up to
    ``T`` rows but only the leading ``num_tokens`` participate in attention
    accuracy. The deterministic zero padding is sliced off so it cannot dilute
    the active-token error ratio.
    """
    from golden import ratio_reldiff

    base_cmp = ratio_reldiff(diff_thd=diff_thd, pct_thd=pct_thd, max_diff_hd=max_diff_hd)

    def cmp(actual: Any, expected: Any, *, actual_outputs: Any, expected_outputs: Any, inputs: Any, rtol: float, atol: float):
        tail_nonzero = int(actual[num_tokens:].count_nonzero().item())
        if tail_nonzero:
            return False, f"    inactive x_out tail contains {tail_nonzero} nonzero values"
        return base_cmp(
            actual[:num_tokens],
            expected[:num_tokens],
            actual_outputs=actual_outputs,
            expected_outputs=expected_outputs,
            inputs=inputs,
            rtol=rtol,
            atol=atol,
        )

    cmp.__name__ = f"valid_ratio_reldiff(num_tokens={num_tokens})"
    return cmp


def _quant_w_per_output_channel_local(w: Any):
    import torch

    amax = w.float().abs().amax(dim=0).clamp_min(INT8_AMAX_EPS)
    scale_quant = INT8_SCALE_MAX / amax
    scaled = w.float() * scale_quant.view(1, -1)
    w_i32 = torch.round(scaled).to(torch.int32)
    w_i32 = torch.clamp(w_i32, -int(INT8_SCALE_MAX), int(INT8_SCALE_MAX))
    return w_i32.to(torch.float16).to(torch.int8), (1.0 / scale_quant).float()


if __name__ == "__main__":
    import argparse
    from golden import ratio_allclose, run_jit

    parser = argparse.ArgumentParser(description="Standalone DeepSeek V4 packed prefill CSA correctness test.")
    parser.add_argument("-p", "--platform", type=str, default="a2a3", choices=["a2a3", "a2a3sim", "a5", "a5sim"])
    parser.add_argument("-d", "--device", type=int, default=0)
    parser.add_argument("--compile-only", action="store_true", default=False)
    parser.add_argument("--start-pos", type=int, default=START_POS,
                        help="context_len (multiple of S=WIN); fixture-only, lowered into token metadata.")
    parser.add_argument("--num-tokens", type=int, default=T,
                        help="Active token count (q_len), capped by T; passed to the kernel as num_tokens.")
    parser.add_argument("--enable-l2-swimlane", action="store_true", default=False)
    parser.add_argument("--enable-dep-gen", action="store_true", default=False)
    parser.add_argument("--dump-passes", action="store_true", default=False)
    args = parser.parse_args()
    compare_tokens = args.num_tokens
    x_out_cmp = valid_ratio_reldiff(compare_tokens, diff_thd=5e-3, pct_thd=0.005, max_diff_hd=1)
    if args.start_pos:
        # Suffix attends WIN + up-to-INDEXER_SCORE_CAP compressed rows. The sparse-attn PV matmul
        # casts the softmax probabilities to BF16 (prefill_sparse_attn), so accumulating over more
        # rows adds ~1 extra BF16 ULP of x_out drift vs full prefill -- the bad points cluster at
        # ~2 BF16 ULP. Measured at start_pos=896 (the 8-block worst case) the bad fraction is only
        # 0.058% at diff_thd=8e-3 (vs 0.5% at 1/128). So bump the per-point bar to 8e-3 (== kv_cache
        # rtol = 2 BF16 ULP) and the single-point cap to 2 (worst rdiff 1.37, from benign near-zero
        # elements), but keep the 0.5% fraction bar identical to full prefill.
        x_out_cmp = valid_ratio_reldiff(compare_tokens, diff_thd=8e-3, pct_thd=0.005, max_diff_hd=2)

    result = run_jit(
        fn=prefill_attention_csa_test,
        specs=build_tensor_specs(
            args.start_pos,
            args.num_tokens,
        ),
        golden_fn=golden_prefill_attention_csa,
        compile_cfg=dict(dump_passes=args.dump_passes),
        runtime_cfg=dict(
            platform=args.platform,
            device_id=args.device,
            enable_l2_swimlane=args.enable_l2_swimlane,
            enable_dep_gen=args.enable_dep_gen,
        ),
        rtol=1e-2,
        atol=1e-2,
        compile_only=args.compile_only,
        compare_fn={
            "x_out": x_out_cmp,
            "kv_cache": ratio_allclose(atol=1e-4, rtol=1.0 / 128),
        },
    )
    if not result.passed:
        if result.error:
            print(result.error)
        raise SystemExit(1)
