# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""DeepSeek-V4 Indexer (decode). Mirrors model.py Indexer (line 380-433);
golden is a port of forward's decode branch (prefill `start_pos == 0` path is omitted).
The inner Compressor is invoked via golden_compressor (placeholder)."""


from typing import Any
from collections.abc import Callable
import pypto.language as pl
from golden import TensorSpec, ScalarSpec
from quant import int8_amax_fold_shim, int8_quant_ladder_shim

from packs import CmpState, CmpWeights

from config import (
    FLASH as M,
    DECODE_BATCH,
    DECODE_SEQ,
    BLOCK_SIZE,
    C4A_COMPRESSOR_BLOCK_SIZE,
    DECODE_IDX_BLOCK_NUM,
    IDX_CACHE_MAX_BLOCKS,
    FP32_NEG_INF,
    INT8_SCALE_MAX,
    INT8_AMAX_EPS,
)

from decode_indexer_compressor import indexer_compressor

# model config — the block's single instantiation below is this module's
# only config read; the kernel itself is a pure function of its contract.
from geometry import (
    D,
    IDX_HEAD_DIM,
    IDX_N_HEADS,
    IDX_TOPK,
    MAX_SEQ_LEN,
    Q_LORA,
    WIN,
    ROPE_HEAD_DIM,
)

B = DECODE_BATCH
S = DECODE_SEQ
T = B * S
WEIGHTS_SCALE = M.index_weights_scale
OFFSET = WIN  # the indexer's name for the sliding window

# kernel-local (the fixture surface's copy — the kernel derives its own
# from the contract knobs)
COMPRESS_RATIO = 4   # the indexer only runs on ratio-4 layers
INNER_OVERLAP = COMPRESS_RATIO == 4
INNER_COFF = 1 + int(INNER_OVERLAP)
INNER_HEAD_DIM = IDX_HEAD_DIM
INNER_OUT_DIM = INNER_COFF * INNER_HEAD_DIM
INNER_STATE_BLOCK_SIZE = C4A_COMPRESSOR_BLOCK_SIZE
INNER_STATE_PHYSICAL_BLOCKS = 65
INNER_STATE_MAX_BLOCKS = (MAX_SEQ_LEN + INNER_STATE_BLOCK_SIZE - 1) // INNER_STATE_BLOCK_SIZE
INNER_STATE_BLOCK_NUM = INNER_STATE_PHYSICAL_BLOCKS
INNER_STATE_DIM = 2 * INNER_OUT_DIM

IDX_KV_LEN = MAX_SEQ_LEN // COMPRESS_RATIO
IDX_CACHE_BLOCK_NUM = DECODE_IDX_BLOCK_NUM
# SCORE_LEN aliases feed only the annotation/fixture surface (shims, tests,
# golden builders); the kernel body reads its own ``idx_kv_len`` contract knob.
SCORE_LEN = IDX_KV_LEN
# tiling kept module-level where the fixture harness states it
CACHE_TILE = 64
assert BLOCK_SIZE % CACHE_TILE == 0, "CACHE_TILE must not cross a paged idx_kv_cache block"


@pl.jit.inline
def _compressor_shim(
    x: pl.Tensor[[B, S, D], pl.BF16],
    inner_kv: pl.Tensor[[B, S, INNER_HEAD_DIM], pl.FP32],
    inner_compress_state: pl.Tensor[[INNER_STATE_BLOCK_NUM, INNER_STATE_BLOCK_SIZE, INNER_STATE_DIM], pl.FP32],
    inner_compress_state_block_table: pl.Tensor[[B, INNER_STATE_MAX_BLOCKS], pl.INT32],
    inner_wkv: pl.Tensor[[INNER_OUT_DIM, D], pl.BF16],
    inner_wgate: pl.Tensor[[INNER_OUT_DIM, D], pl.BF16],
    inner_ape: pl.Tensor[[COMPRESS_RATIO, INNER_OUT_DIM], pl.FP32],
    inner_norm_w: pl.Tensor[[INNER_HEAD_DIM], pl.BF16],
    cos: pl.Tensor[[B, ROPE_HEAD_DIM // 2], pl.FP32],
    sin: pl.Tensor[[B, ROPE_HEAD_DIM // 2], pl.FP32],
    hadamard: pl.Tensor[[INNER_HEAD_DIM, INNER_HEAD_DIM], pl.BF16],
    idx_kv_cache: pl.InOut[pl.Tensor[[IDX_CACHE_BLOCK_NUM, BLOCK_SIZE, 1, INNER_HEAD_DIM], pl.INT8]],
    idx_kv_scale: pl.InOut[pl.Tensor[[IDX_CACHE_BLOCK_NUM, BLOCK_SIZE, 1, 1], pl.FP32]],
    position_ids: pl.Tensor[[B, S], pl.INT32],
    idx_slot_mapping: pl.Tensor[[B, S], pl.INT64],
    inner_state_slot_mapping: pl.Tensor[[B, S], pl.INT64],
    late_dep: pl.Scalar[pl.TASK_ID],
) -> pl.Tensor[[B, S, INNER_HEAD_DIM], pl.FP32]:
    """The jit-inline hop over the ``indexer_compressor`` expansion.

    An expansion body cannot call another expansion (one expansion at a
    time per trace), but it CAN call a jit-inline callee passed as an
    argument — and that callee's own sub-kernel trace gets a fresh
    expansion context. The tier-2 prefix inlines this shim away, so the
    net inlined program is the compressor body inside the caller. Packs
    cannot cross the jit ABI, so the flat parameters reconstruct them.
    """
    kv_flat = indexer_compressor(
        x, inner_kv,
        CmpState(inner_compress_state, inner_compress_state_block_table),
        CmpWeights(inner_wkv, inner_wgate, inner_ape, inner_norm_w),
        cos, sin, hadamard, idx_kv_cache, idx_kv_scale,
        position_ids, idx_slot_mapping, inner_state_slot_mapping,
        late_dep,
    )
    return pl.reshape(kv_flat, [B, S, INNER_HEAD_DIM])


@pl.expand
def indexer(
    compressor_fn: Callable[..., Any],
    x: pl.Tensor[[B, S, D], pl.BF16],
    qr: pl.Tensor[[T, Q_LORA], pl.INT8],
    qr_scale: pl.Tensor[[T, 1], pl.FP32],
    wq_b: pl.Tensor[[Q_LORA, IDX_N_HEADS * IDX_HEAD_DIM], pl.INT8],
    wq_b_scale: pl.Tensor[[IDX_N_HEADS * IDX_HEAD_DIM], pl.FP32],
    weights_proj: pl.Tensor[[D, IDX_N_HEADS], pl.BF16],
    cos: pl.Tensor[[B, ROPE_HEAD_DIM // 2], pl.FP32],
    sin: pl.Tensor[[B, ROPE_HEAD_DIM // 2], pl.FP32],
    hadamard: pl.Tensor[[INNER_HEAD_DIM, INNER_HEAD_DIM], pl.BF16],
    inner_kv: pl.Tensor[[B, S, INNER_HEAD_DIM], pl.FP32],
    inner_compress_state: pl.Tensor[[INNER_STATE_BLOCK_NUM, INNER_STATE_BLOCK_SIZE, INNER_STATE_DIM], pl.FP32],
    inner_compress_state_block_table: pl.Tensor[[B, INNER_STATE_MAX_BLOCKS], pl.INT32],
    inner_wkv: pl.Tensor[[INNER_OUT_DIM, D], pl.BF16],
    inner_wgate: pl.Tensor[[INNER_OUT_DIM, D], pl.BF16],
    inner_ape: pl.Tensor[[COMPRESS_RATIO, INNER_OUT_DIM], pl.FP32],
    inner_norm_w: pl.Tensor[[INNER_HEAD_DIM], pl.BF16],
    idx_kv_cache: pl.InOut[pl.Tensor[[IDX_CACHE_BLOCK_NUM, BLOCK_SIZE, 1, INNER_HEAD_DIM], pl.INT8]],
    idx_kv_scale: pl.InOut[pl.Tensor[[IDX_CACHE_BLOCK_NUM, BLOCK_SIZE, 1, 1], pl.FP32]],
    idx_block_table: pl.Tensor[[B, IDX_CACHE_MAX_BLOCKS], pl.INT32],
    score: pl.Tensor[[B, S, SCORE_LEN], pl.FP32],
    topk_idxs: pl.Tensor[[B, S, SCORE_LEN], pl.INT32],
    position_ids: pl.Tensor[[B, S], pl.INT32],
    idx_slot_mapping: pl.Tensor[[B, S], pl.INT64],
    inner_state_slot_mapping: pl.Tensor[[B, S], pl.INT64],
    kv_seq_lens: pl.Tensor[[B], pl.INT32],
    offset: pl.Scalar[pl.INT32],
    late_dep: pl.Scalar[pl.TASK_ID],
    idx_topk: int =IDX_TOPK,
    weights_scale: float =WEIGHTS_SCALE,
    fp32_neg_inf: float =FP32_NEG_INF,
    int8_scale_max: float =INT8_SCALE_MAX,
    int8_amax_eps: float =INT8_AMAX_EPS,
):
    """The lightning indexer (Hadamard-basis lightweight attention + inner
    ratio-4 compressor + C8 cache write + scoring + topk), as an expansion
    entrance (the body emits at each call site; the flat jit-inline ABI is
    gone — ``compressor_fn`` is the jit-inline shim over the
    ``indexer_compressor`` expansion, passed as a leading callable so the
    expansion body can invoke it).

    Contract: the operands are the attention-normalized activations
    ``x`` ``[b, s, d]``, the quantized q-lora rows ``qr``/``qr_scale``
    ``[t, q_lora]`` INT8 / ``[t, 1]`` FP32, the indexer projection
    weights (``wq_b`` ``[q_lora, idx_n_heads * idx_head_dim]`` INT8 +
    scale), the Hadamard basis, the inner compressor state + weights, the
    C8 idx cache (INT8 + FP32 scale) with its page table, the outputs
    ``score``/``topk_idxs`` ``[b, s, idx_kv_len]``, the per-token metadata,
    and the staged ``kv_seq_lens``/``offset``/``late_dep``. Staged
    contract: ``t <= 16`` (one weights_proj row tile). The geometry is read
    from the operands' static shapes (decode world: static extents); the
    inner compressor state layout lives with the ``compressor_fn`` callee.
    """
    # geometry from the operands' static shapes
    b = pl.tensor.static_dim(x, 0)
    s = pl.tensor.static_dim(x, 1)
    d = pl.tensor.static_dim(x, 2)
    tokens = pl.tensor.static_dim(qr, 0)
    q_lora = pl.tensor.static_dim(qr, 1)
    idx_n_heads = pl.tensor.static_dim(weights_proj, 1)
    idx_head_dim = pl.tensor.static_dim(hadamard, 0)
    rope_head_dim = 2 * pl.tensor.static_dim(cos, 1)
    idx_kv_len = pl.tensor.static_dim(score, 2)
    idx_cache_block_num = pl.tensor.static_dim(idx_kv_cache, 0)
    idx_table_max_blocks = pl.tensor.static_dim(idx_block_table, 1)
    block_size = pl.tensor.static_dim(idx_kv_cache, 1)
    # derived geometry
    idx_nope_dim = idx_head_dim - rope_head_dim
    inner_head_dim = idx_head_dim
    inner_out_dim = 2 * inner_head_dim
    inner_state_dim = 2 * inner_out_dim  # noqa — documentation binding: states the contract, unused by this body
    compress_ratio = 4
    # tiling policy (the block's own scheduling decision)
    reduce_tile = 128
    reduce_nsplit = 4
    q_tile = 256
    # q_out_tile is the per-task N granularity (sets idx_qr_proj task count); mm_n_tile
    # is the Mat-safe cube N-tile. q_out_tile fans q_out_tile // mm_n_tile cube ops per
    # task so task count halves without growing the [q_tile, mm_n_tile] L1 wq load.
    q_out_tile = 1024
    mm_n_tile = 512
    mm_row_tile = 16
    t_pad = ((tokens + mm_row_tile - 1) // mm_row_tile) * mm_row_tile
    # weights_proj is one 16-row boxed matmul per task; decode t fits in one row tile.
    # Fail loudly if a config makes t exceed it (would drop rows).
    assert t_pad == mm_row_tile, "weights_proj single-row-tile scope assumes decode t <= mm_row_tile"
    d_tile = 512
    # weights_proj splits K, not N: a [d_tile, idx_n_heads] row block reads contiguous GM,
    # while an N slice would take 32B out of every 128B row. Each task writes its own
    # partial row block, summed by a separate reduce scope -- a zero-seed + atomic-add
    # assemble races here, since t_pad == mm_row_tile makes the seed a full-extent write.
    weights_ok = 4
    weights_k_slice = d // weights_ok
    assert weights_k_slice % d_tile == 0
    qh_quant_tile = 64
    # cube tile for q @ hadamard; L0C caps it at qh_mm_tile * idx_head_dim * 4B <= 64KiB.
    qh_mm_tile = 64
    qh_head_dim_tile = 64
    # qr_rope SPMD tile == row block: one rope_row_tile-row block per SPMD tile.
    rope_row_block = s * idx_n_heads
    rope_row_tile = 32
    topk_half_len = idx_kv_len // 2
    topk_half_pair_offset = 2 * topk_half_len
    topk_pair_width = 2 * idx_topk
    assert idx_kv_len == 2 * topk_half_len, "decode indexer topk expects an even score length"
    assert idx_topk <= topk_half_len, "per-half candidate list must cover the final topk width"

    qr_acc_pad = pl.create_tensor([t_pad, idx_n_heads * idx_head_dim], dtype=pl.INT32)
    for ot in pl.spmd(idx_n_heads * idx_head_dim // q_out_tile, name_hint="idx_qr_proj_matmul", allow_early_resolve=True):
        o_base = ot * q_out_tile
        for ns in pl.range(0, q_out_tile, mm_n_tile):
            qr_acc = pl.create_tensor([mm_row_tile, mm_n_tile], dtype=pl.INT32)
            for kb in pl.pipeline(0, q_lora // q_tile, stage=2):
                q0 = kb * q_tile
                qr_tile = pl.slice(qr, [t_pad, q_tile], [0, q0], valid_shape=[tokens, q_tile])
                wq_tile = wq_b[q0 : q0 + q_tile, o_base + ns : o_base + ns + mm_n_tile]
                if q0 == 0:
                    qr_acc = pl.matmul(qr_tile, wq_tile, out_dtype=pl.INT32)
                else:
                    qr_acc = pl.matmul_acc(qr_acc, qr_tile, wq_tile)
            qr_acc_pad[0:t_pad, o_base + ns : o_base + ns + mm_n_tile] = qr_acc
    qr_proj = pl.create_tensor([tokens, idx_n_heads * idx_head_dim], dtype=pl.FP32)
    for ot in pl.spmd(idx_n_heads * idx_head_dim // q_out_tile, name_hint="idx_qr_proj_dequant", allow_early_resolve=True):
        o_base = ot * q_out_tile
        wq_scale = pl.reshape(wq_b_scale[o_base : o_base + q_out_tile], [1, q_out_tile])
        acc_fp32 = pl.cast(qr_acc_pad[0:tokens, o_base : o_base + q_out_tile], target_type=pl.FP32, mode="none")
        qr_dequant = pl.col_expand_mul(pl.row_expand_mul(acc_fp32, qr_scale[0:tokens, :]), wq_scale)
        qr_proj[0:tokens, o_base : o_base + q_out_tile] = qr_dequant

    qr_proj_flat = pl.reshape(qr_proj, [tokens * idx_n_heads, idx_head_dim])
    # BF16 q for the Hadamard matmul: nope half rounded from the FP32 dequant, rope
    # half rotated then rounded.
    qr_bf16 = pl.create_tensor([tokens * idx_n_heads, idx_head_dim], dtype=pl.BF16)
    # spmd over rope_row_tile-row blocks; batch_idx = block base // rope_row_block
    # picks the per-batch cos/sin row. Rotation indices/sign and cos_il/sin_il are
    # built once per block.
    #   out[j] = x[j]*cos_il[j] + x[j^1]*sign[j]*sin_il[j]  (sign folded into sin_il_signed)
    for idx in pl.spmd(tokens * idx_n_heads // rope_row_tile, name_hint="qr_rope", allow_early_resolve=True):
        o0 = idx * rope_row_tile
        batch_idx = o0 // rope_row_block
        cos_b = cos[batch_idx : batch_idx + 1, 0 : rope_head_dim // 2]
        sin_b = sin[batch_idx : batch_idx + 1, 0 : rope_head_dim // 2]
        rope_ones = pl.full([rope_row_tile, rope_head_dim], dtype=pl.FP32, value=1.0)
        rope_col = pl.col_expand_mul(rope_ones, pl.cast(pl.arange(0, [1, rope_head_dim], dtype=pl.INT32), target_type=pl.FP32))
        rope_dup_f = pl.cast(pl.cast(pl.mul(rope_col, 0.5), target_type=pl.INT32, mode="trunc"), target_type=pl.FP32)
        rope_dup_idx = pl.cast(rope_dup_f, target_type=pl.INT32)                                       # j>>1
        rope_lane = pl.sub(rope_col, pl.mul(rope_dup_f, 2.0))                                          # j%2
        rope_swap_idx = pl.cast(pl.sub(pl.add(rope_col, 1.0), pl.mul(rope_lane, 2.0)), target_type=pl.INT32)  # j^1
        rope_sign = pl.sub(pl.mul(rope_lane, 2.0), 1.0)                                                # [-1,+1,...]
        cos_b32 = pl.col_expand_mul(pl.full([rope_row_tile, rope_head_dim // 2], dtype=pl.FP32, value=1.0), cos_b)
        sin_b32 = pl.col_expand_mul(pl.full([rope_row_tile, rope_head_dim // 2], dtype=pl.FP32, value=1.0), sin_b)
        cos_il = pl.gather(cos_b32, dim=-1, index=rope_dup_idx)
        # fold sign into sin_il
        sin_il_signed = pl.mul(pl.gather(sin_b32, dim=-1, index=rope_dup_idx), rope_sign)
        qr_nope_slice = qr_proj_flat[o0 : o0 + rope_row_tile, 0 : idx_nope_dim]
        qr_bf16[o0 : o0 + rope_row_tile, 0 : idx_nope_dim] = pl.cast(qr_nope_slice, target_type=pl.BF16, mode="rint")
        qr_rope_slice = qr_proj_flat[o0 : o0 + rope_row_tile, idx_nope_dim : idx_head_dim]
        qr_swapped = pl.gather(qr_rope_slice, dim=-1, index=rope_swap_idx)
        rope_rot = pl.add(pl.mul(qr_rope_slice, cos_il), pl.mul(qr_swapped, sin_il_signed))
        qr_bf16[o0 : o0 + rope_row_tile, idx_nope_dim : idx_head_dim] = pl.cast(rope_rot, target_type=pl.BF16, mode="rint")

    # cube-only scope: q @ hadamard lands in GM, keeping the vector amax/quant below
    # in its own scope so the two run as separate cube and vector tasks.
    qh_acc_gm = pl.create_tensor([tokens * idx_n_heads, idx_head_dim], dtype=pl.FP32)
    for idx in pl.spmd(tokens * idx_n_heads // qh_mm_tile, name_hint="qr_hadamard_matmul", allow_early_resolve=True):
        o0 = idx * qh_mm_tile
        qh_acc = pl.matmul(qr_bf16[o0 : o0 + qh_mm_tile, :], hadamard, out_dtype=pl.FP32)
        qh_acc_gm[o0 : o0 + qh_mm_tile, :] = qh_acc

    qr_hadamard_i8 = pl.create_tensor([tokens * idx_n_heads, idx_head_dim], dtype=pl.INT8)
    qr_hadamard_scale_dq = pl.create_tensor([tokens * idx_n_heads, 1], dtype=pl.FP32)
    for idx in pl.spmd(tokens * idx_n_heads // qh_quant_tile, name_hint="qr_hadamard_quant", allow_early_resolve=True):
        o0 = idx * qh_quant_tile
        qh_amax = pl.full([1, qh_quant_tile], dtype=pl.FP32, value=int8_amax_eps)
        for h0 in pl.range(0, idx_head_dim, qh_head_dim_tile):
            qh_a_f32 = qh_acc_gm[o0 : o0 + qh_quant_tile, h0 : h0 + qh_head_dim_tile]
            qh_amax = int8_amax_fold_shim(qh_a_f32, qh_amax, qh_quant_tile)
        qh_scale_quant_row = pl.div(pl.full([1, qh_quant_tile], dtype=pl.FP32, value=int8_scale_max), qh_amax)
        qh_scale_dq = pl.reshape(pl.recip(qh_scale_quant_row), [qh_quant_tile, 1])
        qr_hadamard_scale_dq[o0 : o0 + qh_quant_tile, :] = qh_scale_dq
        qh_scale_quant = pl.reshape(qh_scale_quant_row, [qh_quant_tile, 1])
        for h1 in pl.range(0, idx_head_dim, qh_head_dim_tile):
            qh_q_f32 = qh_acc_gm[o0 : o0 + qh_quant_tile, h1 : h1 + qh_head_dim_tile]
            qh_i8 = int8_quant_ladder_shim(qh_q_f32, qh_scale_quant)
            qr_hadamard_i8[o0 : o0 + qh_quant_tile, h1 : h1 + qh_head_dim_tile] = qh_i8

    x_flat = pl.reshape(x, [tokens, d])
    weights = pl.create_tensor([t_pad, idx_n_heads], dtype=pl.FP32)
    weights_partial = pl.create_tensor([weights_ok * mm_row_tile, idx_n_heads], dtype=pl.FP32)
    # Deferred behind the caller's rms_norm dummy barrier: qkv's qr_proj_matmul is the
    # critical path and must win the cores when rms_norm retires.
    with pl.spmd(weights_ok, name_hint="weights_proj", deps=[late_dep]) as _weights_tid:
        kb = pl.tile.get_block_idx()
        k_base = kb * weights_k_slice
        weights_acc = pl.create_tensor([mm_row_tile, idx_n_heads], dtype=pl.FP32)
        for db in pl.range(weights_k_slice // d_tile):
            d0 = k_base + db * d_tile
            x_tile = pl.slice(x_flat, [mm_row_tile, d_tile], [0, d0], valid_shape=[pl.min(mm_row_tile, tokens), d_tile])
            weights_proj_tile = weights_proj[d0 : d0 + d_tile, :]
            if db == 0:
                weights_acc = pl.matmul(x_tile, weights_proj_tile, out_dtype=pl.FP32)
            else:
                weights_acc = pl.matmul_acc(weights_acc, x_tile, weights_proj_tile)
        weights_partial[kb * mm_row_tile : kb * mm_row_tile + mm_row_tile, :] = weights_acc

    with pl.at(level=pl.Level.CORE_GROUP, name_hint="weights_proj_reduce"):
        w_sum = weights_partial[0:mm_row_tile, :]
        for kb in pl.unroll(1, weights_ok):
            w_sum = pl.add(w_sum, weights_partial[kb * mm_row_tile : kb * mm_row_tile + mm_row_tile, :])
        weights[0:mm_row_tile, :] = pl.mul(w_sum, weights_scale)

    inner_kv = compressor_fn(
        x, inner_kv,
        inner_compress_state, inner_compress_state_block_table,
        inner_wkv, inner_wgate, inner_ape, inner_norm_w,
        cos, sin, hadamard, idx_kv_cache, idx_kv_scale,
        position_ids, idx_slot_mapping, inner_state_slot_mapping,
        late_dep,
    )

    kv_cache_i8_flat = pl.reshape(idx_kv_cache, [idx_cache_block_num * block_size, idx_head_dim])
    kv_scale_flat = pl.reshape(idx_kv_scale, [idx_cache_block_num * block_size, 1])
    idx_block_table_flat = pl.reshape(idx_block_table, [b * idx_table_max_blocks])
    score_flat = pl.reshape(score, [tokens, idx_kv_len])

    # No score_init: reduce writes the valid region; the tail is never read (topk re-masks).
    # Two GM-handoff stages: matmul (cube, reads paged C8 directly) -> reduce (vec).
    score_acc_gm = pl.create_tensor([tokens * idx_kv_len, idx_n_heads], dtype=pl.INT32)

    # read paged C8 KV one page per tile, matmul with the per-step-quantized query
    for tg in pl.spmd(tokens, name_hint="score_mat", allow_early_resolve=True):
        tok_b = tg // s
        tok_s = tg - tok_b * s
        clen_b = pl.read(kv_seq_lens, [tok_b]) // compress_ratio
        cblk_b = (clen_b + block_size - 1) // block_size
        qb = tok_b * s * idx_n_heads
        qr_full = qr_hadamard_i8[qb + tok_s * idx_n_heads : qb + (tok_s + 1) * idx_n_heads, 0 : idx_head_dim]
        for cb in pl.pipeline(0, cblk_b, stage=2):
            cache0 = cb * block_size
            idx_blk_id = pl.cast(
                pl.read(idx_block_table_flat, [tok_b * idx_table_max_blocks + cb]),
                pl.INDEX,
            )
            kv0 = idx_blk_id * block_size
            base = tg * idx_kv_len + cache0
            kv_i8_mat = kv_cache_i8_flat[kv0 : kv0 + block_size, :]
            score_acc_mat = pl.matmul(kv_i8_mat, qr_full, out_dtype=pl.INT32, b_trans=True)
            score_acc_gm[base : base + block_size, :] = score_acc_mat

    for unit in pl.spmd(tokens * reduce_nsplit, name_hint="score_reduce", allow_early_resolve=True):
        tg = unit // reduce_nsplit
        split = unit - tg * reduce_nsplit
        tok_b = tg // s
        tok_s = tg - tok_b * s
        clen_b = pl.read(kv_seq_lens, [tok_b]) // compress_ratio
        pos_t = pl.read(position_ids, [tok_b, tok_s])
        visible_len_t = pl.min(pl.min(clen_b, (pos_t + 1) // compress_ratio), idx_kv_len)
        cblk_t = (visible_len_t + reduce_tile - 1) // reduce_tile
        tb = tok_b * s
        qb = tok_b * s * idx_n_heads
        qh_scale_s = pl.reshape(qr_hadamard_scale_dq[qb + tok_s * idx_n_heads : qb + (tok_s + 1) * idx_n_heads, :], [1, idx_n_heads])
        weights_row_s = pl.reshape(weights[tb + tok_s : tb + tok_s + 1, :], [1, idx_n_heads])
        lane_iters = (cblk_t - split + reduce_nsplit - 1) // reduce_nsplit
        for cb_local in pl.pipeline(0, lane_iters, stage=2):
            cb = split + cb_local * reduce_nsplit
            cache0 = cb * reduce_tile
            valid_len = pl.min(reduce_tile, visible_len_t - cache0)
            base = tg * idx_kv_len + cache0
            idx_blk_id = pl.cast(
                pl.read(idx_block_table_flat, [tok_b * idx_table_max_blocks + cb]),
                pl.INDEX,
            )
            kv0 = idx_blk_id * block_size
            score_acc_red = score_acc_gm[base : base + reduce_tile, :]
            kv_dq_red = kv_scale_flat[kv0 : kv0 + reduce_tile, :]  # paged per-position dequant scale
            score_tile_red = pl.cast(score_acc_red, target_type=pl.FP32, mode="none")
            # per-position dequant kv_dq_red applied after the head-sum
            score_tile_red = pl.col_expand_mul(score_tile_red, qh_scale_s)
            relu_score_red = pl.maximum(score_tile_red, pl.full([reduce_tile, idx_n_heads], dtype=pl.FP32, value=0.0))
            weighted_score_red = pl.col_expand_mul(relu_score_red, weights_row_s)
            weighted_score_row = pl.mul(pl.row_sum(weighted_score_red), kv_dq_red)
            weighted_score_s = pl.reshape(weighted_score_row, [1, reduce_tile])
            weighted_score_valid_s = pl.fillpad(pl.set_validshape(weighted_score_s, 1, valid_len), pad_value=pl.PadValue.min)
            weighted_score_valid_s = pl.maximum(
                weighted_score_valid_s,
                pl.full([1, reduce_tile], dtype=pl.FP32, value=fp32_neg_inf),
            )
            score_flat[tb + tok_s : tb + tok_s + 1, cache0 : cache0 + reduce_tile] = weighted_score_valid_s

    topk_idxs_flat = pl.reshape(topk_idxs, [tokens, idx_kv_len])
    for t in pl.spmd(tokens, name_hint="topk", allow_early_resolve=True):
        invalid_idxs = pl.full([1, idx_kv_len], dtype=pl.INT32, value=-1)
        topk_idxs_flat[t : t + 1, :] = invalid_idxs
        batch_idx = t // s
        token_s = t - batch_idx * s
        cache_len_b = pl.read(kv_seq_lens, [batch_idx]) // compress_ratio
        pos_t = pl.read(position_ids, [batch_idx, token_s])
        visible_len_t = pl.min(pl.min(cache_len_b, (pos_t + 1) // compress_ratio), idx_kv_len)
        if visible_len_t > 0:
            offset_i32 = pl.cast(offset, target_type=pl.INT32)
            score_full_raw = score_flat[t : t + 1, 0:idx_kv_len]
            score_full = pl.fillpad(pl.set_validshape(score_full_raw, 1, visible_len_t), pad_value=pl.PadValue.min)
            score_full = pl.maximum(score_full, pl.full([1, idx_kv_len], dtype=pl.FP32, value=fp32_neg_inf))
            idx_init = pl.arange(0, [1, idx_kv_len], dtype=pl.UINT32)
            sorted_full = pl.sort32(score_full, idx_init)
            sorted_full = pl.mrgsort(sorted_full, block_len=64)
            sorted_full = pl.mrgsort(sorted_full, block_len=256)
            sorted_full = pl.mrgsort(sorted_full, block_len=1024)

            # After the 1024 merge, the 4096-score row is two sorted 2048-score
            # runs. sort32/mrgsort keeps score/index pairs interleaved, so the
            # second 2048-score run starts at pair-lane offset 2 * 2048.
            half0_candidates = sorted_full[:, 0:topk_pair_width]
            half1_candidates = sorted_full[:, topk_half_pair_offset : topk_half_pair_offset + topk_pair_width]
            merged_candidates = pl.mrgsort(half0_candidates, half1_candidates)
            topk_pairs = merged_candidates[:, 0:topk_pair_width]
            topk_idxs_tile = pl.gather(topk_pairs, mask_pattern=pl.tile.MaskPattern.P1010, output_dtype=pl.INT32)
            valid_topk = pl.min(idx_topk, visible_len_t)
            topk_idxs_valid = pl.set_validshape(topk_idxs_tile, 1, valid_topk)
            topk_idxs_flat[t : t + 1, 0:idx_topk] = pl.add(topk_idxs_valid, offset_i32)

    return


@pl.jit.inline
def indexer_shim(
    x: pl.Tensor[[B, S, D], pl.BF16],
    qr: pl.Tensor[[T, Q_LORA], pl.INT8],
    qr_scale: pl.Tensor[[T, 1], pl.FP32],
    wq_b: pl.Tensor[[Q_LORA, IDX_N_HEADS * IDX_HEAD_DIM], pl.INT8],
    wq_b_scale: pl.Tensor[[IDX_N_HEADS * IDX_HEAD_DIM], pl.FP32],
    weights_proj: pl.Tensor[[D, IDX_N_HEADS], pl.BF16],
    cos: pl.Tensor[[B, ROPE_HEAD_DIM // 2], pl.FP32],
    sin: pl.Tensor[[B, ROPE_HEAD_DIM // 2], pl.FP32],
    hadamard: pl.Tensor[[IDX_HEAD_DIM, IDX_HEAD_DIM], pl.BF16],
    inner_kv: pl.Tensor[[B, S, INNER_HEAD_DIM], pl.FP32],
    inner_compress_state: pl.Tensor[[INNER_STATE_BLOCK_NUM, INNER_STATE_BLOCK_SIZE, INNER_STATE_DIM], pl.FP32],
    inner_compress_state_block_table: pl.Tensor[[B, INNER_STATE_MAX_BLOCKS], pl.INT32],
    inner_wkv: pl.Tensor[[INNER_OUT_DIM, D], pl.BF16],
    inner_wgate: pl.Tensor[[INNER_OUT_DIM, D], pl.BF16],
    inner_ape: pl.Tensor[[COMPRESS_RATIO, INNER_OUT_DIM], pl.FP32],
    inner_norm_w: pl.Tensor[[INNER_HEAD_DIM], pl.BF16],
    idx_kv_cache: pl.InOut[pl.Tensor[[IDX_CACHE_BLOCK_NUM, BLOCK_SIZE, 1, IDX_HEAD_DIM], pl.INT8]],
    idx_kv_scale: pl.InOut[pl.Tensor[[IDX_CACHE_BLOCK_NUM, BLOCK_SIZE, 1, 1], pl.FP32]],
    idx_block_table: pl.Tensor[[B, IDX_CACHE_MAX_BLOCKS], pl.INT32],
    score: pl.Tensor[[B, S, SCORE_LEN], pl.FP32],
    topk_idxs: pl.Tensor[[B, S, SCORE_LEN], pl.INT32],
    position_ids: pl.Tensor[[B, S], pl.INT32],
    idx_slot_mapping: pl.Tensor[[B, S], pl.INT64],
    inner_state_slot_mapping: pl.Tensor[[B, S], pl.INT64],
    kv_seq_lens: pl.Tensor[[B], pl.INT32],
    offset: pl.Scalar[pl.INT32],
    late_dep: pl.Scalar[pl.TASK_ID],
):
    """The jit-inline ABI hop over the ``indexer`` expansion.

    A flipped driver's expansion body cannot call another expansion (one
    expansion at a time per trace), but it CAN call a jit-inline callee
    passed as an argument — and that callee's own sub-kernel trace gets a
    fresh expansion context (which is where the indexer's own
    ``_compressor_shim`` leading arg resolves). The tier-2 cleanup
    prefix inlines this hop away, so the net inlined program is the
    indexer body inside the caller. The flat parameters are the
    historical jit-inline ABI verbatim (the pre-shim-hop signature,
    without the leading callable arg).
    """
    indexer(
        _compressor_shim,
        x, qr, qr_scale, wq_b, wq_b_scale,
        weights_proj, cos, sin, hadamard,
        inner_kv, inner_compress_state, inner_compress_state_block_table,
        inner_wkv, inner_wgate, inner_ape, inner_norm_w,
        idx_kv_cache, idx_kv_scale, idx_block_table,
        score, topk_idxs,
        position_ids, idx_slot_mapping, inner_state_slot_mapping,
        kv_seq_lens, offset, late_dep,
    )


@pl.jit
def indexer_test(
    x: pl.Tensor[[B, S, D], pl.BF16],
    qr: pl.Tensor[[T, Q_LORA], pl.INT8],
    qr_scale: pl.Tensor[[T, 1], pl.FP32],
    wq_b: pl.Tensor[[Q_LORA, IDX_N_HEADS * IDX_HEAD_DIM], pl.INT8],
    wq_b_scale: pl.Tensor[[IDX_N_HEADS * IDX_HEAD_DIM], pl.FP32],
    weights_proj: pl.Tensor[[D, IDX_N_HEADS], pl.BF16],
    cos: pl.Tensor[[B, ROPE_HEAD_DIM // 2], pl.FP32],
    sin: pl.Tensor[[B, ROPE_HEAD_DIM // 2], pl.FP32],
    hadamard: pl.Tensor[[IDX_HEAD_DIM, IDX_HEAD_DIM], pl.BF16],
    inner_kv: pl.Tensor[[B, S, INNER_HEAD_DIM], pl.FP32],
    inner_compress_state: pl.Tensor[[INNER_STATE_BLOCK_NUM, INNER_STATE_BLOCK_SIZE, INNER_STATE_DIM], pl.FP32],
    inner_compress_state_block_table: pl.Tensor[[B, INNER_STATE_MAX_BLOCKS], pl.INT32],
    inner_wkv: pl.Tensor[[INNER_OUT_DIM, D], pl.BF16],
    inner_wgate: pl.Tensor[[INNER_OUT_DIM, D], pl.BF16],
    inner_ape: pl.Tensor[[COMPRESS_RATIO, INNER_OUT_DIM], pl.FP32],
    inner_norm_w: pl.Tensor[[INNER_HEAD_DIM], pl.BF16],
    idx_kv_cache: pl.InOut[pl.Tensor[[IDX_CACHE_BLOCK_NUM, BLOCK_SIZE, 1, IDX_HEAD_DIM], pl.INT8]],
    idx_kv_scale: pl.InOut[pl.Tensor[[IDX_CACHE_BLOCK_NUM, BLOCK_SIZE, 1, 1], pl.FP32]],
    idx_block_table: pl.Tensor[[B, IDX_CACHE_MAX_BLOCKS], pl.INT32],
    score: pl.Out[pl.Tensor[[B, S, SCORE_LEN], pl.FP32]],
    topk_idxs: pl.Out[pl.Tensor[[B, S, SCORE_LEN], pl.INT32]],
    position_ids: pl.Tensor[[B, S], pl.INT32],
    idx_slot_mapping: pl.Tensor[[B, S], pl.INT64],
    inner_state_slot_mapping: pl.Tensor[[B, S], pl.INT64],
    kv_seq_lens: pl.Tensor[[B], pl.INT32],
    offset: pl.Scalar[pl.INT32],
):
    # Standalone: no rms_norm producer, so the barrier fences nothing (ready on submit).
    late_dep = pl.system.task_dummy(deps=[])
    indexer(
        _compressor_shim,
        x,
        qr,
        qr_scale,
        wq_b,
        wq_b_scale,
        weights_proj,
        cos,
        sin,
        hadamard,
        inner_kv,
        inner_compress_state,
        inner_compress_state_block_table,
        inner_wkv,
        inner_wgate,
        inner_ape,
        inner_norm_w,
        idx_kv_cache,
        idx_kv_scale,
        idx_block_table,
        score,
        topk_idxs,
        position_ids,
        idx_slot_mapping,
        inner_state_slot_mapping,
        kv_seq_lens,
        offset,
        late_dep,
    )
    return score, idx_kv_cache, idx_kv_scale, topk_idxs


def _int8_quant_per_row(x: Any):
    """Per-row INT8 symmetric quant matching the runtime W8A8C16 activation path."""
    import torch

    rows = x.float().reshape(-1, x.shape[-1])
    amax = rows.abs().amax(dim=-1, keepdim=True).clamp_min(INT8_AMAX_EPS)
    scale_quant = INT8_SCALE_MAX / amax
    scaled = rows * scale_quant
    out_i8 = torch.round(scaled).to(torch.int32).to(torch.float16).to(torch.int8)
    scale_dequant = 1.0 / scale_quant
    return out_i8.reshape_as(x), scale_dequant.reshape(*x.shape[:-1], 1)


def gen_shared_weight(shape: Any, dequant_std: float, chan_cv: Any):
    """Synthesize a per-output-channel-symmetric INT8 weight + FP32 scale by simulating the
    real DeepSeek-V4-Flash MXFP8 quant grid (e4m3, 128x128-block E8M0 scale), then re-quantizing
    per-output-channel. Used for the indexer ``idx wq_b`` (and shared by decode_attention_csa),
    which follows the same FP8 grid as the shared experts: ~200 discrete levels, ~1.1% zero
    spike, per-channel scale CV ~0.61. A plain randn INT8 misses that level/scale structure.
    ``chan_cv`` (log-space source-gain std) injects the per-output-channel magnitude spread the
    coarse 128-block scale leaves behind; per-channel INT8 is scale-invariant, so the grid sets
    the level shape and ``dequant_std`` only sets the absolute scale magnitude.

    ``shape`` last dim = reduction (in) dim; leading dims map to the per-output-channel scale
    shape ([out, in] -> scale [out]).
    """
    import torch

    FP8_MAX, TINY = 448.0, 1e-20

    def sim_fp8(W: Any, block: Any=128):   # e4m3 + 128x128-block E8M0 (round-up) scale on (out, in)
        out, inn = W.shape
        Wb = W.reshape(out // block, block, inn // block, block)
        scale = torch.exp2(torch.ceil(torch.log2((Wb.abs().amax(dim=(1, 3), keepdim=True) / FP8_MAX).clamp_min(TINY))))
        q = (Wb / scale).to(torch.float8_e4m3fn).float() * scale
        return q.reshape(out, inn)

    W = torch.randn(*shape) * torch.exp(chan_cv * torch.randn(*shape[:-1], 1))  # per-channel gain
    Wq = sim_fp8(W)
    amax = Wq.abs().amax(dim=-1, keepdim=True).clamp_min(INT8_AMAX_EPS)
    scale = amax / INT8_SCALE_MAX
    w_i8 = torch.round(Wq / scale).clamp_(-INT8_SCALE_MAX, INT8_SCALE_MAX).to(torch.int8)
    scale = (scale * (dequant_std / (w_i8.float() * scale).std())).squeeze(-1).float()
    return w_i8, scale


def golden_indexer(tensors: dict[str, Any]):
    """Torch reference for Indexer.forward decode branch; prefill `start_pos == 0` path is omitted."""
    import torch
    from decode_indexer_compressor import golden_compressor

    x = tensors["x"].float()
    qr = tensors["qr"]
    qr_scale = tensors["qr_scale"].float()
    wq_b = tensors["wq_b"]
    wq_b_scale = tensors["wq_b_scale"].float()
    weights_proj = tensors["weights_proj"].float()
    cos = tensors["cos"]
    sin = tensors["sin"]
    hadamard = tensors["hadamard"].float()

    kv_seq_lens = tensors["kv_seq_lens"].to(torch.int64)
    offset = int(tensors["offset"])

    bsz, seqlen, _ = x.shape
    ratio, rd = COMPRESS_RATIO, ROPE_HEAD_DIM

    q_i32 = qr.to(torch.int32) @ wq_b.to(torch.int32)
    q = (q_i32.float() * qr_scale * wq_b_scale.view(1, -1)).view(B, S, IDX_N_HEADS, IDX_HEAD_DIM)

    x_pair = q[..., -rd:].unflatten(-1, (-1, 2))
    x0, x1 = x_pair[..., 0], x_pair[..., 1]
    cos_v = cos.view(B, 1, 1, -1)
    sin_v = sin.view(B, 1, 1, -1)
    y0 = (x0 * cos_v - x1 * sin_v).to(torch.bfloat16)
    y1 = (x0 * sin_v + x1 * cos_v).to(torch.bfloat16)

    q = torch.cat([q[..., :-rd], torch.stack([y0, y1], dim=-1).flatten(-2)], dim=-1)

    q = q.to(torch.bfloat16).float() @ hadamard
    # W8A8C16: q and Indexer Cache are quantized per row to INT8 for score matmul,
    # then dequantized with q_scale * kv_scale.
    # flash: fp4_act_quant on q (FP4 simulation).

    inner_tensors = {
        "x": tensors["x"],
        "kv": tensors["inner_kv"],
        "wkv": tensors["inner_wkv"],
        "wgate": tensors["inner_wgate"],
        "ape": tensors["inner_ape"],
        "norm_w": tensors["inner_norm_w"],
        "cos": tensors["cos"],
        "sin": tensors["sin"],
        "hadamard": tensors["hadamard"],
        "compress_state": tensors["inner_compress_state"],
        "compress_state_block_table": tensors["inner_compress_state_block_table"],
        "idx_kv_cache": tensors["idx_kv_cache"],
        "idx_kv_scale": tensors["idx_kv_scale"],
        "position_ids": tensors["position_ids"],
        "idx_slot_mapping": tensors["idx_slot_mapping"],
        "inner_state_slot_mapping": tensors["inner_state_slot_mapping"],
    }
    golden_compressor(inner_tensors)

    weights = (x @ weights_proj) * WEIGHTS_SCALE

    # C8 cache: pre-quantized INT8 KV + per-position dequant scale (no score-time re-quant)
    idx_kv_cache_i8 = tensors["idx_kv_cache"]
    idx_kv_scale = tensors["idx_kv_scale"].float()
    idx_block_table = tensors["idx_block_table"]
    score_full = torch.full((bsz, seqlen, SCORE_LEN), FP32_NEG_INF, dtype=torch.float32)
    topk_idxs = torch.full((bsz, seqlen, SCORE_LEN), -1, dtype=torch.int32)
    q_i8, q_scale = _int8_quant_per_row(q.reshape(B * S * IDX_N_HEADS, IDX_HEAD_DIM))
    q_i8 = q_i8.view(B, S, IDX_N_HEADS, IDX_HEAD_DIM)
    q_scale = q_scale.view(B, S, IDX_N_HEADS, 1)

    for b in range(bsz):
        cache_len = int(kv_seq_lens[b].item()) // ratio
        if cache_len <= 0:
            continue

        kv_i8_rows = []
        kv_scale_rows = []
        for slot in range(cache_len):
            blk_id = int(idx_block_table[b, slot // BLOCK_SIZE].item())
            kv_i8_rows.append(idx_kv_cache_i8[blk_id, slot % BLOCK_SIZE, 0])
            kv_scale_rows.append(idx_kv_scale[blk_id, slot % BLOCK_SIZE, 0, 0])
        kv_i8 = torch.stack(kv_i8_rows, dim=0).view(cache_len, IDX_HEAD_DIM)
        kv_scale = torch.stack(kv_scale_rows, dim=0).view(cache_len, 1)
        score_i32 = torch.einsum("shd,td->sht", q_i8[b].to(torch.int32), kv_i8.to(torch.int32))
        score = score_i32.float() * q_scale[b]
        score = (torch.relu(score) * weights[b].unsqueeze(-1)).sum(dim=1)
        score = score * kv_scale.view(1, cache_len)
        for s in range(seqlen):
            visible_len = min(cache_len, int(tensors["position_ids"][b, s].item() + 1) // ratio, SCORE_LEN)
            if visible_len <= 0:
                continue
            score_full[b, s, :visible_len] = score[s, :visible_len].to(torch.float32)
            k = min(IDX_TOPK, visible_len)
            _, idx = score[s, :visible_len].topk(k, dim=-1)
            topk_idxs[b, s, :k] = idx.to(torch.int32)
            topk_idxs[b, s, :k] += offset

    tensors["score"][:] = score_full

    tensors["topk_idxs"][:] = topk_idxs.view(B, S, SCORE_LEN)


def build_tensor_specs(start_pos: int | None = None) -> list[TensorSpec | ScalarSpec]:
    import torch  # type: ignore[import]
    from decode_metadata import (
        block_table,
        compressed_slot_mapping,
        csa_decode_start_set,
        kv_seq_lens_from_starts,
        position_ids_from_starts,
        resolve_start_positions,
        state_slot_mapping,
    )
    from golden import ScalarSpec, TensorSpec
    from rope_tables import build_deepseek_v4_rope_tables, materialize_half_rope_tables

    shared_freqs_cos, shared_freqs_sin = build_deepseek_v4_rope_tables(M, COMPRESS_RATIO, dtype=torch.bfloat16)

    def init_x():
        return torch.rand(B, S, D)
    def init_qr():
        return torch.rand(T, Q_LORA)
    # weights_proj / inner compressor calibrated to the real DeepSeek-V4-Flash CSA indexer
    # (mean l8/l32 of extract_weights_flash): zero-mean Gaussian at the measured std, gamma
    # near the measured mean. idx wq_b uses the MXFP8 grid below (not a benign randn INT8).
    def init_weights_proj():
        return torch.randn(D, IDX_N_HEADS) * 0.2313
    def init_rope_positions():
        return init_position_ids().to(torch.int64)[:, 0]
    def init_cos():
        return materialize_half_rope_tables(shared_freqs_cos, shared_freqs_sin, init_rope_positions())[0]
    def init_sin():
        return materialize_half_rope_tables(shared_freqs_cos, shared_freqs_sin, init_rope_positions())[1]
    def init_hadamard():
        return torch.rand(IDX_HEAD_DIM, IDX_HEAD_DIM) * (IDX_HEAD_DIM ** -0.5)
    def init_inner_compress_state():
        state = torch.zeros(INNER_STATE_BLOCK_NUM, INNER_STATE_BLOCK_SIZE, INNER_STATE_DIM)
        state[:, :, INNER_OUT_DIM:] = FP32_NEG_INF
        return state
    def init_inner_compress_state_block_table():
        return block_table(
            batch=B,
            table_blocks=INNER_STATE_MAX_BLOCKS,
            physical_blocks=INNER_STATE_PHYSICAL_BLOCKS,
        )
    def init_inner_wkv():
        return torch.randn(INNER_OUT_DIM, D) * 0.0293
    def init_inner_wgate():
        return torch.randn(INNER_OUT_DIM, D) * 0.0512
    def init_inner_ape():
        return torch.randn(COMPRESS_RATIO, INNER_OUT_DIM) * 0.1528
    def init_inner_norm_w():
        return 0.6850 + 0.2610 * torch.randn(INNER_HEAD_DIM)
    def init_idx_block_table():
        return block_table(
            batch=B,
            table_blocks=IDX_CACHE_MAX_BLOCKS,
            physical_blocks=IDX_CACHE_MAX_BLOCKS,
        )
    def init_default_start_pos():
        # Canonical CSA start-position set (ratio-4 compressor + indexer + sliding-window + 8k).
        return csa_decode_start_set(
            batch=B, seq=S, compress_ratio=COMPRESS_RATIO,
            state_block_size=INNER_STATE_BLOCK_SIZE, cache_tile=CACHE_TILE)
    def init_start_pos():
        return resolve_start_positions(
            start_pos,
            batch=B,
            seq=S,
            max_seq_len=MAX_SEQ_LEN,
            default_fn=init_default_start_pos,
        )
    def init_position_ids():
        return position_ids_from_starts(init_start_pos(), seq=S)
    def init_kv_seq_lens():
        return kv_seq_lens_from_starts(init_start_pos(), seq=S)
    def init_inner_state_slot_mapping():
        return state_slot_mapping(
            init_position_ids(),
            init_inner_compress_state_block_table(),
            state_block_size=INNER_STATE_BLOCK_SIZE,
        )
    def init_idx_slot_mapping():
        positions = init_position_ids()
        return compressed_slot_mapping(
            positions,
            init_idx_block_table(),
            compress_ratio=COMPRESS_RATIO,
            block_size=BLOCK_SIZE,
        )

    # idx wq_b: simulate the real MXFP8 (e4m3 + 128x128-block E8M0) grid (~200 levels, scaleCV
    # ~0.61, ~1.1% zero spike) instead of a benign randn INT8. gen_shared_weight reduces over
    # the last (in) dim, so build [out, in] then transpose.
    wq_b_i8_T, wq_b_scale = gen_shared_weight(
        (IDX_N_HEADS * IDX_HEAD_DIM, Q_LORA), dequant_std=0.108, chan_cv=0.56)
    wq_b_i8 = wq_b_i8_T.t().contiguous()
    qr_i8, qr_scale = _int8_quant_per_row(init_qr())

    # C8 indexer cache fixture: INT8 + scale from one bf16-rounded random draw
    idx_kv_cache_bf16 = torch.rand(IDX_CACHE_BLOCK_NUM, BLOCK_SIZE, 1, IDX_HEAD_DIM).to(torch.bfloat16)
    idx_kv_i8, idx_kv_sc = _int8_quant_per_row(
        idx_kv_cache_bf16.float().reshape(IDX_CACHE_BLOCK_NUM * BLOCK_SIZE, IDX_HEAD_DIM))
    idx_kv_i8 = idx_kv_i8.view(IDX_CACHE_BLOCK_NUM, BLOCK_SIZE, 1, IDX_HEAD_DIM)
    idx_kv_sc = idx_kv_sc.view(IDX_CACHE_BLOCK_NUM, BLOCK_SIZE, 1, 1)

    return [
        TensorSpec("x", [B, S, D], torch.bfloat16, init_value=init_x),
        TensorSpec("qr", [T, Q_LORA], torch.int8, init_value=lambda: qr_i8),
        TensorSpec("qr_scale", [T, 1], torch.float32, init_value=lambda: qr_scale),
        TensorSpec("wq_b", [Q_LORA, IDX_N_HEADS * IDX_HEAD_DIM], torch.int8, init_value=lambda: wq_b_i8),
        TensorSpec("wq_b_scale", [IDX_N_HEADS * IDX_HEAD_DIM], torch.float32, init_value=lambda: wq_b_scale),
        TensorSpec("weights_proj", [D, IDX_N_HEADS], torch.bfloat16, init_value=init_weights_proj),
        TensorSpec("cos", [B, ROPE_HEAD_DIM // 2], torch.float32, init_value=init_cos),
        TensorSpec("sin", [B, ROPE_HEAD_DIM // 2], torch.float32, init_value=init_sin),
        TensorSpec("hadamard", [IDX_HEAD_DIM, IDX_HEAD_DIM], torch.bfloat16, init_value=init_hadamard),
        TensorSpec("inner_kv", [B, S, INNER_HEAD_DIM], torch.float32),
        TensorSpec("inner_compress_state", [INNER_STATE_BLOCK_NUM, INNER_STATE_BLOCK_SIZE, INNER_STATE_DIM], torch.float32, init_value=init_inner_compress_state),
        TensorSpec("inner_compress_state_block_table", [B, INNER_STATE_MAX_BLOCKS], torch.int32, init_value=init_inner_compress_state_block_table),
        TensorSpec("inner_wkv", [INNER_OUT_DIM, D], torch.bfloat16, init_value=init_inner_wkv),
        TensorSpec("inner_wgate", [INNER_OUT_DIM, D], torch.bfloat16, init_value=init_inner_wgate),
        TensorSpec("inner_ape", [COMPRESS_RATIO, INNER_OUT_DIM], torch.float32, init_value=init_inner_ape),
        TensorSpec("inner_norm_w", [INNER_HEAD_DIM], torch.bfloat16, init_value=init_inner_norm_w),
        TensorSpec("idx_kv_cache", [IDX_CACHE_BLOCK_NUM, BLOCK_SIZE, 1, IDX_HEAD_DIM], torch.int8, init_value=lambda: idx_kv_i8, is_output=True),
        TensorSpec("idx_kv_scale", [IDX_CACHE_BLOCK_NUM, BLOCK_SIZE, 1, 1], torch.float32, init_value=lambda: idx_kv_sc, is_output=True),
        TensorSpec("idx_block_table", [B, IDX_CACHE_MAX_BLOCKS], torch.int32, init_value=init_idx_block_table),
        # Outputs are fixed to SCORE_LEN; positions past cache_len are -inf for score and -1 for topk_idxs.
        TensorSpec("score", [B, S, SCORE_LEN], torch.float32, is_output=True),
        TensorSpec("topk_idxs", [B, S, SCORE_LEN], torch.int32, is_output=True),
        TensorSpec("position_ids", [B, S], torch.int32, init_value=init_position_ids),
        TensorSpec("idx_slot_mapping", [B, S], torch.int64, init_value=init_idx_slot_mapping),
        TensorSpec("inner_state_slot_mapping", [B, S], torch.int64, init_value=init_inner_state_slot_mapping),
        TensorSpec("kv_seq_lens", [B], torch.int32, init_value=init_kv_seq_lens),
        ScalarSpec("offset", torch.int32, OFFSET),
    ]


if __name__ == "__main__":
    import argparse
    import torch
    from golden import ratio_allclose, run_jit, topk_pair_compare

    parser = argparse.ArgumentParser()
    parser.add_argument("-p", "--platform", type=str, default="a2a3",
                        choices=["a2a3", "a2a3sim", "a5", "a5sim"])
    parser.add_argument("-d", "--device", type=int, default=0)
    parser.add_argument("--enable-l2-swimlane", type=int, default=0, choices=[0, 1, 2],
                        help="L2 swimlane level: 0=off, 1=AICore timing, 2=+AICPU timing.")
    parser.add_argument("--runtime-dir", type=str, default=None)
    parser.add_argument("--start-pos", type=int, default=None,
                        help="Uniform fixture-only start_pos override for all batches; "
                             "default (unset) uses the canonical per-batch CSA set that includes the 8k point.")
    parser.add_argument("--dump-passes", action="store_true", default=False)
    args = parser.parse_args()

    # topk_pair_compare expects a tensor whose [..., i] entry is the score paired
    # with idx[..., i] (sorted along the top-k axis). Here `score` is per-key
    # (input-space) so it isn't pre-sorted; recover the paired scores on the fly
    # by gathering `score[topk_idxs - OFFSET]` over the valid first IDX_TOPK
    # slots, then delegate.
    def topk_idxs_compare(actual: Any, expected: Any, *, actual_outputs: Any, expected_outputs: Any, inputs: Any, rtol: float, atol: float):
        score = actual_outputs["score"]
        a_top = actual[..., :IDX_TOPK]
        e_top = expected[..., :IDX_TOPK]
        a_orig = (a_top.long() - OFFSET).clamp(min=0, max=score.shape[-1] - 1)
        paired = torch.gather(score, dim=-1, index=a_orig)
        synth_actual = {**actual_outputs, "_topk_paired_scores": paired}
        return topk_pair_compare("_topk_paired_scores")(
            a_top, e_top,
            actual_outputs=synth_actual,
            expected_outputs=expected_outputs,
            inputs=inputs,
            rtol=rtol, atol=atol,
        )
    topk_idxs_compare.__name__ = "topk_pair_compare"

    # Compare `score` only over the valid region (golden pads the tail with FP32_NEG_INF).
    def score_valid_compare(actual: Any, expected: Any, *, actual_outputs: Any, expected_outputs: Any, inputs: Any, rtol: float, atol: float):
        expected_f = expected.cpu().to(torch.float32)
        valid = expected_f != FP32_NEG_INF
        return ratio_allclose(atol=1e-4, rtol=1.0 / 128)(
            actual.cpu().to(torch.float32)[valid],
            expected_f[valid],
            actual_outputs=actual_outputs,
            expected_outputs=expected_outputs,
            inputs=inputs,
            rtol=rtol, atol=atol,
        )
    score_valid_compare.__name__ = "score_valid_region_compare"

    result = run_jit(
        fn=indexer_test,
        specs=build_tensor_specs(args.start_pos),
        golden_fn=golden_indexer,
        runtime_dir=args.runtime_dir,
        compile_cfg=dict(dump_passes=args.dump_passes),
        runtime_cfg=dict(
            platform=args.platform,
            device_id=args.device,
            enable_l2_swimlane=args.enable_l2_swimlane,
        ),
        rtol=1e-3,
        atol=1e-3,
        compare_fn={
            "score":        score_valid_compare,
            "topk_idxs":    topk_idxs_compare,
            # C8 cache: history is exact; only the <=B boundary rows the compressor rewrote may
            # differ by +/-1 LSB from the bf16 round of a fresh position.
            "idx_kv_cache": ratio_allclose(atol=1, rtol=0, max_error_ratio=0.01),
            "idx_kv_scale": ratio_allclose(atol=1e-4, rtol=1.0 / 128, max_error_ratio=0.01),
        },
    )
    if not result.passed:
        if result.error:
            print(result.error)
        raise SystemExit(1)
