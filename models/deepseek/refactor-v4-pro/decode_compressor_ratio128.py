# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""DeepSeek-V4 KV Compressor (decode incremental, ratio=128 non-overlap).

Uses non-overlapping state layout with 128 slots.
Softmax+pool over all slots. No state shift needed."""

from typing import Any
import pypto.language as pl
from golden import TensorSpec

from packs import CmpState, CmpWeights

from config import (
    FLASH as M,
    BLOCK_SIZE,
    C128_COMPRESSOR_BLOCK_SIZE,
    DECODE_BATCH,
    DECODE_SEQ,
    DECODE_CMP_BLOCK_NUM,
    FP32_NEG_INF,
    KV_CMP_MAX_BLOCKS,
)

# Dynamic shape variables.
from geometry import (
    D,
    EPS,
    HEAD_DIM,
    MAX_SEQ_LEN,
    ROPE_HEAD_DIM,
)

B_DYN = pl.dynamic("B_DYN")
S_DYN = pl.dynamic("S_DYN")
COMPRESS_STATE_MAX_BLOCKS_DYN = pl.dynamic("COMPRESS_STATE_MAX_BLOCKS_DYN")
COMPRESS_STATE_BLOCK_NUM_DYN = pl.dynamic("COMPRESS_STATE_BLOCK_NUM_DYN")
CMP_BLOCK_NUM_DYN = pl.dynamic("CMP_BLOCK_NUM_DYN")

# model config
B = DECODE_BATCH
S = DECODE_SEQ

# kernel-local (ratio-128 non-overlap compressor)
COMPRESS_RATIO = 128
IDX_KV_LEN = MAX_SEQ_LEN // COMPRESS_RATIO
COFF = 1
OUT_DIM = COFF * HEAD_DIM
# Paged read contract:
# - compress_state_block_table is still used to read the historical ratio window
#   by absolute token position.
# - Persistent writes are explicit token-major contracts:
#     state_slot_mapping[b, s] -> flattened compressor-state row, -1 means no-write
#     cmp_slot_mapping[b, s]   -> flattened compressed-KV row, -1 means no-write
# - APE remains ratio-local:
#     ape_row = position_ids[b, s] % COMPRESS_RATIO
COMPRESS_STATE_BLOCK_SIZE = C128_COMPRESSOR_BLOCK_SIZE
# Logical state block tables cover MAX_SEQ_LEN while the physical state pool
# remains bounded to the per-request rolling state capacity.
COMPRESS_STATE_PHYSICAL_BLOCKS = 64
COMPRESS_STATE_MAX_BLOCKS = (MAX_SEQ_LEN + COMPRESS_STATE_BLOCK_SIZE - 1) // COMPRESS_STATE_BLOCK_SIZE
COMPRESS_STATE_BLOCK_NUM = COMPRESS_STATE_PHYSICAL_BLOCKS
COMPRESS_STATE_DIM = 2 * OUT_DIM
CMP_MAX_BLOCKS = KV_CMP_MAX_BLOCKS
CMP_BLOCK_NUM = DECODE_CMP_BLOCK_NUM
if IDX_KV_LEN > CMP_MAX_BLOCKS * BLOCK_SIZE:
    raise ValueError("ratio128 compressed KV cache capacity is smaller than max compressed sequence length")

# tiling
RMS_PAD_TILE = 16
assert B <= RMS_PAD_TILE
# softmax_pool reduces over the state axis with column reductions (no transpose), so it can
# afford a wider head tile than HEAD_TILE: each wider tile loads each state block fewer times
# (HEAD_DIM/POOL_HEAD_TILE tiles/batch instead of HEAD_DIM/HEAD_TILE), cutting load redundancy.
POOL_HEAD_TILE = 128


@pl.expand
def compressor_ratio128(
    x: pl.Tensor[[B, S, D], pl.BF16],
    kv: pl.Tensor[[B, S, HEAD_DIM], pl.FP32],
    cs: CmpState,
    weights: CmpWeights,
    cos: pl.Tensor[[B, ROPE_HEAD_DIM // 2], pl.FP32],
    sin: pl.Tensor[[B, ROPE_HEAD_DIM // 2], pl.FP32],
    cmp_kv_cache: pl.Tensor[[CMP_BLOCK_NUM, BLOCK_SIZE, 1, HEAD_DIM], pl.BF16],
    position_ids: pl.Tensor[[B, S], pl.INT32],
    cmp_slot_mapping: pl.Tensor[[B, S], pl.INT64],
    state_slot_mapping: pl.Tensor[[B, S], pl.INT64],
    late_dep: pl.Scalar[pl.TASK_ID],
    eps: float =EPS,
    fp32_neg_inf: float =FP32_NEG_INF,
    pool_head_tile: int =POOL_HEAD_TILE,
):
    """The ratio-128 non-overlap KV compressor, as an expansion entrance
    (the body emits at each call site; the flat jit-inline ABI is gone —
    ``cs`` (``CmpState``) and ``weights`` (``CmpWeights``) are value
    groups).

    Contract: ``x`` is ``[b, s, d]`` BF16, ``kv`` is the ``[b, s,
    head_dim]`` FP32 output buffer, ``cs.state`` is the
    ``[state_block_num, state_block_size, 2 * out_dim]`` FP32 pool
    addressed by ``cs.block_table`` (``[b, state_max_blocks]`` INT32;
    the pool capacity and table width are read from the operands),
    ``weights`` is the ``CmpWeights`` group (``[out_dim, d]``
    projections, ``[128, out_dim]`` APE rows, ``[head_dim]`` norm),
    ``cos``/``sin`` are ``[b, rope_head_dim // 2]`` FP32,
    ``cmp_kv_cache`` is the ``[cmp_block_num, block_size, 1, head_dim]``
    BF16 pool (capacity read from the operand), the mappings are
    ``[b, s]``, and ``late_dep`` is the caller's barrier. All of b, s,
    and the pool capacities are runtime-dynamic (read via tensor.dim).
    The trailing ``[b, s, head_dim]`` view rebind stays in the body (a
    dead let at discarding call sites, matching the inlined callee).
    Staged contract:
    ``b * s <= 16`` (one GEMM M tile); ``compress_ratio == 128``
    non-overlap.
    """
    # derived geometry (ratio-128 non-overlap compressor)
    d = pl.tensor.static_dim(x, 2)
    head_dim = pl.tensor.static_dim(kv, 2)
    rope_head_dim = 2 * pl.tensor.static_dim(cos, 1)
    state_block_size = pl.tensor.static_dim(cs.state, 1)
    block_size = pl.tensor.static_dim(cmp_kv_cache, 1)
    head_dim_inv = 1.0 / head_dim
    nope_dim = head_dim - rope_head_dim
    out_dim = head_dim
    state_dim = 2 * out_dim
    compress_ratio = 128
    state_len = compress_ratio
    # tiling policy (the block's own scheduling decision)
    k_tile = 512
    out_tile = 64
    head_tile = 64
    mm_b_tile = 16
    bs_pad = 16  # GEMM M-tile pad (one boxed tile; b*s <= mm_b_tile)
    rms_pad_tile = 16  # pad b rows up to one 16-row block (min M for FP32 vec ops)
    rms_pad_rows = rms_pad_tile  # single block; requires b <= rms_pad_tile
    b_dim = pl.tensor.dim(x, 0)
    s_dim = pl.tensor.dim(x, 1)
    bs = b_dim * s_dim
    compress_state_block_num = pl.tensor.dim(cs.state, 0)
    cmp_block_num = pl.tensor.dim(cmp_kv_cache, 0)

    x_flat = pl.reshape(x, [bs, d])
    t_matmul = pl.max(bs, mm_b_tile)
    kv_proj_pad = pl.create_tensor([bs_pad, out_dim], dtype=pl.FP32)
    score_proj_pad = pl.create_tensor([bs_pad, out_dim], dtype=pl.FP32)

    with pl.spmd(
        t_matmul * out_dim // (mm_b_tile * out_tile), name_hint="kv_score_proj", deps=[late_dep]
    ) as _kv_score_tid:
        idx = pl.tile.get_block_idx()
        global_row0 = (idx // (out_dim // out_tile)) * mm_b_tile
        o0 = (idx % (out_dim // out_tile)) * out_tile
        kv_acc = pl.create_tensor([mm_b_tile, out_tile], dtype=pl.FP32)
        score_acc = pl.create_tensor([mm_b_tile, out_tile], dtype=pl.FP32)
        for kb in pl.pipeline(0, d // k_tile, stage=2):
            k0 = kb * k_tile
            x_rows = pl.min(mm_b_tile, bs - global_row0)
            x_tile = pl.slice(x_flat, [mm_b_tile, k_tile], [global_row0, k0], valid_shape=[x_rows, k_tile])
            # Weights stored transposed [out_dim, d] and consumed via b_trans=True so the
            # GM->L1 load is a DN2ZN (each [out_tile, k_tile] row is K-contiguous = long
            # bursts) instead of ND2NZ on [k_tile, out_tile] (K strided = many short
            # bursts). Cuts the transaction-bound MTE2 cost. Matches ratio4/CSA layout.
            wkv_tile = weights.wkv[o0 : o0 + out_tile, k0 : k0 + k_tile]
            wgate_tile = weights.wgate[o0 : o0 + out_tile, k0 : k0 + k_tile]
            if k0 == 0:
                kv_acc = pl.matmul(x_tile, wkv_tile, out_dtype=pl.FP32, b_trans=True)
                score_acc = pl.matmul(x_tile, wgate_tile, out_dtype=pl.FP32, b_trans=True)
            else:
                kv_acc = pl.matmul_acc(kv_acc, x_tile, wkv_tile, b_trans=True)
                score_acc = pl.matmul_acc(score_acc, x_tile, wgate_tile, b_trans=True)

        kv_proj_pad[global_row0 : global_row0 + mm_b_tile, o0 : o0 + out_tile] = kv_acc
        score_proj_pad[global_row0 : global_row0 + mm_b_tile, o0 : o0 + out_tile] = score_acc

    compress_state_rows_num = compress_state_block_num * state_block_size
    compress_state_rows = pl.reshape(cs.state, [compress_state_rows_num, state_dim])
    pooled_kv = pl.create_tensor([rms_pad_rows, head_dim], dtype=pl.FP32)
    # The target decode point is start_pos=8192, where the ratio-128 boundary branch
    # is inactive. Keep scatter and all pool gates in one task to minimize dispatches.
    with pl.at(level=pl.Level.CORE_GROUP, name_hint="scatter_softmax_pool") as pool_tid:
        for global_c_idx in pl.range(b_dim):
            for s_sc in pl.pipeline(s_dim, stage=2):
                proj_row = global_c_idx * s_dim + s_sc
                token_pos = pl.read(position_ids, [global_c_idx, s_sc])
                token_ape_row = pl.cast(token_pos % compress_ratio, target_type=pl.INDEX)
                state_row_i64 = pl.read(state_slot_mapping, [global_c_idx, s_sc])
                if state_row_i64 >= 0:
                    state_row = pl.cast(state_row_i64, target_type=pl.INDEX)
                    kv_row = kv_proj_pad[proj_row : proj_row + 1, 0 : out_dim]
                    score_row = score_proj_pad[proj_row : proj_row + 1, 0 : out_dim]
                    ape_row = weights.ape[token_ape_row : token_ape_row + 1, 0 : out_dim]
                    compress_state_rows[state_row : state_row + 1, 0 : out_dim] = kv_row
                    compress_state_rows[
                        state_row : state_row + 1, out_dim : state_dim
                    ] = pl.add(score_row, ape_row)

            first_pos_gate = pl.read(position_ids, [global_c_idx, 0])
            pos_gate = first_pos_gate % compress_ratio
            if pos_gate + s_dim >= compress_ratio:
                compress_pos = first_pos_gate + (compress_ratio - 1 - pos_gate)
                state_pos0 = compress_pos - (compress_ratio - 1)
                base_logical_blk = state_pos0 // state_block_size
                for h0 in pl.range(0, head_dim, pool_head_tile):
                    softmax_score_state = pl.create_tensor(
                        [state_len, pool_head_tile], dtype=pl.FP32
                    )
                    softmax_kv_state = pl.create_tensor(
                        [state_len, pool_head_tile], dtype=pl.FP32
                    )
                    for blk_i in pl.pipeline(state_len // state_block_size, stage=2):
                        s0 = blk_i * state_block_size
                        slot_score = pl.full(
                            [state_block_size, pool_head_tile],
                            dtype=pl.FP32,
                            value=fp32_neg_inf,
                        )
                        slot_kv = pl.full(
                            [state_block_size, pool_head_tile],
                            dtype=pl.FP32,
                            value=0.0,
                        )
                        state_blk_raw = pl.read(
                            cs.block_table,
                            [global_c_idx, base_logical_blk + blk_i],
                        )
                        if state_blk_raw >= 0:
                            state_blk_id = pl.cast(state_blk_raw, target_type=pl.INDEX)
                            row0 = state_blk_id * state_block_size
                            slot_score = compress_state_rows[
                                row0 : row0 + state_block_size,
                                out_dim + h0 : out_dim + h0 + pool_head_tile,
                            ]
                            slot_kv = compress_state_rows[
                                row0 : row0 + state_block_size,
                                h0 : h0 + pool_head_tile,
                            ]
                        softmax_score_state[
                            s0 : s0 + state_block_size, :
                        ] = slot_score
                        softmax_kv_state[
                            s0 : s0 + state_block_size, :
                        ] = slot_kv

                    score_max = pl.col_max(softmax_score_state)
                    score_exp = pl.col_expand_expdif(softmax_score_state, score_max)
                    score_sum = pl.col_sum(score_exp)
                    score_prob = pl.col_expand_mul(score_exp, pl.recip(score_sum))
                    pooled_chunk = pl.col_sum(pl.mul(softmax_kv_state, score_prob))
                    pooled_kv[
                        global_c_idx : global_c_idx + 1, h0 : h0 + pool_head_tile
                    ] = pooled_chunk

    norm_w_2d = pl.reshape(weights.norm_w, [1, head_dim])
    normed_kv = pl.create_tensor([rms_pad_rows, head_dim], dtype=pl.FP32)
    kv_flat = pl.reshape(kv, [bs, head_dim])
    cmp_flat_rows = cmp_block_num * block_size
    cmp_kv_cache_flat = pl.reshape(cmp_kv_cache, [cmp_flat_rows, head_dim])

    with pl.at(
        level=pl.Level.CORE_GROUP, name_hint="rmsnorm_rope_cache_write", deps=[pool_tid]
    ):
        cos_b = pl.full([rms_pad_tile, rope_head_dim // 2], dtype=pl.FP32, value=0.0)
        sin_b = pl.full([rms_pad_tile, rope_head_dim // 2], dtype=pl.FP32, value=0.0)
        for global_c_idx in pl.range(b_dim):
            cos_b[global_c_idx : global_c_idx + 1, 0 : rope_head_dim // 2] = cos[
                global_c_idx : global_c_idx + 1, 0 : rope_head_dim // 2
            ]
            sin_b[global_c_idx : global_c_idx + 1, 0 : rope_head_dim // 2] = sin[
                global_c_idx : global_c_idx + 1, 0 : rope_head_dim // 2
            ]
        partial_sq = pl.full([1, rms_pad_tile], dtype=pl.FP32, value=0.0)
        for rms_kb in pl.pipeline(head_dim // head_tile, stage=2):
            rms_h0 = rms_kb * head_tile
            kv_rms_chunk = pooled_kv[0:rms_pad_tile, rms_h0 : rms_h0 + head_tile]
            kv_rms_sq = pl.mul(kv_rms_chunk, kv_rms_chunk)
            kv_rms_rowsum = pl.reshape(pl.row_sum(kv_rms_sq), [1, rms_pad_tile])
            partial_sq = pl.add(partial_sq, kv_rms_rowsum)

        variance = pl.reshape(pl.add(pl.mul(partial_sq, head_dim_inv), eps), [rms_pad_tile, 1])
        inv_rms = pl.recip(pl.sqrt(variance))
        for rms_kb in pl.pipeline(nope_dim // head_tile, stage=2):
            norm_h0 = rms_kb * head_tile
            kv_norm_chunk = pooled_kv[0:rms_pad_tile, norm_h0 : norm_h0 + head_tile]
            gamma = pl.cast(norm_w_2d[:, norm_h0 : norm_h0 + head_tile], pl.FP32)
            normed_chunk = pl.col_expand_mul(pl.row_expand_mul(kv_norm_chunk, inv_rms), gamma)
            normed_kv[0:rms_pad_tile, norm_h0 : norm_h0 + head_tile] = normed_chunk

        kv_rope_norm = pooled_kv[0:rms_pad_tile, nope_dim : head_dim]
        gamma_rope = pl.cast(norm_w_2d[:, nope_dim : head_dim], pl.FP32)
        # A3 interleaved swap-gather (same form as kv_rope_fused in qkv_proj_rope),
        # replacing the de-interleave gather + rotate + re-interleave scatter. gamma+inv_rms
        # are folded into rope_normed BEFORE the swap, so the swapped lane n[j^1] correctly
        # carries gamma[j^1]; inv_rms is per-row so it commutes. swap_idx (j^1), sign
        # ([-1,+1,...]) and dup_idx (j>>1) are built IN-KERNEL from pl.arange; cos_il/sin_il
        # are dup-gathered from the per-batch cos/sin rows. normed_kv is FP32 -> write directly.
        #   out[j] = n[j]*cos_il[j] + n[j^1]*sign[j]*sin_il[j]
        rope_normed = pl.col_expand_mul(pl.row_expand_mul(kv_rope_norm, inv_rms), gamma_rope)
        rope_ones = pl.full([rms_pad_tile, rope_head_dim], dtype=pl.FP32, value=1.0)
        rope_col = pl.col_expand_mul(rope_ones, pl.cast(pl.arange(0, [1, rope_head_dim], dtype=pl.INT32), target_type=pl.FP32))
        rope_dup_f = pl.cast(pl.cast(pl.mul(rope_col, 0.5), target_type=pl.INT32, mode="trunc"), target_type=pl.FP32)
        rope_dup_idx = pl.cast(rope_dup_f, target_type=pl.INT32)                                       # j>>1
        rope_lane = pl.sub(rope_col, pl.mul(rope_dup_f, 2.0))                                          # j%2
        rope_swap_idx = pl.cast(pl.sub(pl.add(rope_col, 1.0), pl.mul(rope_lane, 2.0)), target_type=pl.INT32)  # j^1
        rope_sign = pl.sub(pl.mul(rope_lane, 2.0), 1.0)                                                # [-1,+1,...]
        cos_il = pl.gather(cos_b, dim=-1, index=rope_dup_idx)
        sin_il = pl.gather(sin_b, dim=-1, index=rope_dup_idx)
        swapped = pl.gather(rope_normed, dim=-1, index=rope_swap_idx)
        rope_rot = pl.add(pl.mul(rope_normed, cos_il), pl.mul(pl.mul(swapped, rope_sign), sin_il))
        normed_kv[0:rms_pad_tile, nope_dim : head_dim] = rope_rot

        for global_c_idx in pl.range(b_dim):
            first_pos_b = pl.read(position_ids, [global_c_idx, 0])
            pos_b = first_pos_b % compress_ratio
            if pos_b + s_dim >= compress_ratio:
                boundary_s = compress_ratio - 1 - pos_b
                kv_row = normed_kv[global_c_idx : global_c_idx + 1, 0 : head_dim]
                cmp_row_i64 = pl.read(cmp_slot_mapping, [global_c_idx, boundary_s])
                if cmp_row_i64 >= 0:
                    cmp_row = pl.cast(cmp_row_i64, target_type=pl.INDEX)
                    kv_flat[global_c_idx * s_dim : global_c_idx * s_dim + 1, :] = kv_row
                    cmp_kv_cache_flat[cmp_row : cmp_row + 1, :] = pl.cast(kv_row, target_type=pl.BF16, mode="rint")

    kv = pl.reshape(kv_flat, [b_dim, s_dim, head_dim])
    return


@pl.jit.inline
def compressor_ratio128_shim(
    x: pl.Tensor[[B, S, D], pl.BF16],
    kv: pl.Tensor[[B, S, HEAD_DIM], pl.FP32],
    compress_state: pl.Tensor[[COMPRESS_STATE_BLOCK_NUM, COMPRESS_STATE_BLOCK_SIZE, COMPRESS_STATE_DIM], pl.FP32],
    compress_state_block_table: pl.Tensor[[B, COMPRESS_STATE_MAX_BLOCKS], pl.INT32],
    wkv: pl.Tensor[[OUT_DIM, D], pl.BF16],
    wgate: pl.Tensor[[OUT_DIM, D], pl.BF16],
    ape: pl.Tensor[[COMPRESS_RATIO, OUT_DIM], pl.FP32],
    norm_w: pl.Tensor[[HEAD_DIM], pl.BF16],
    cos: pl.Tensor[[B, ROPE_HEAD_DIM // 2], pl.FP32],
    sin: pl.Tensor[[B, ROPE_HEAD_DIM // 2], pl.FP32],
    cmp_kv_cache: pl.Tensor[[CMP_BLOCK_NUM, BLOCK_SIZE, 1, HEAD_DIM], pl.BF16],
    position_ids: pl.Tensor[[B, S], pl.INT32],
    cmp_slot_mapping: pl.Tensor[[B, S], pl.INT64],
    state_slot_mapping: pl.Tensor[[B, S], pl.INT64],
    late_dep: pl.Scalar[pl.TASK_ID],
):
    """The jit-inline ABI hop over the ``compressor_ratio128`` expansion.

    A flipped driver's expansion body cannot call another expansion (one
    expansion at a time per trace), but it CAN call a jit-inline callee
    passed as an argument — and that callee's own sub-kernel trace gets a
    fresh expansion context. The tier-2 cleanup prefix inlines this hop
    away, so the net inlined program is the expansion body inside the
    caller. The flat parameters are the historical jit-inline ABI with
    concrete decode extents; the state and weight groups are
    reconstructed inside (packs cannot cross a jit-call boundary).
    """
    compressor_ratio128(
        x,
        kv,
        CmpState(compress_state, compress_state_block_table),
        CmpWeights(wkv, wgate, ape, norm_w),
        cos,
        sin,
        cmp_kv_cache,
        position_ids,
        cmp_slot_mapping,
        state_slot_mapping,
        late_dep,
    )


@pl.jit
def compressor_test(
    x: pl.Tensor[[B_DYN, S_DYN, D], pl.BF16],
    kv: pl.Out[pl.Tensor[[B_DYN, S_DYN, HEAD_DIM], pl.FP32]],
    compress_state: pl.InOut[pl.Tensor[[COMPRESS_STATE_BLOCK_NUM_DYN, COMPRESS_STATE_BLOCK_SIZE, COMPRESS_STATE_DIM], pl.FP32]],
    compress_state_block_table: pl.Tensor[[B_DYN, COMPRESS_STATE_MAX_BLOCKS_DYN], pl.INT32],
    wkv: pl.Tensor[[OUT_DIM, D], pl.BF16],
    wgate: pl.Tensor[[OUT_DIM, D], pl.BF16],
    ape: pl.Tensor[[COMPRESS_RATIO, OUT_DIM], pl.FP32],
    norm_w: pl.Tensor[[HEAD_DIM], pl.BF16],
    cos: pl.Tensor[[B_DYN, ROPE_HEAD_DIM // 2], pl.FP32],
    sin: pl.Tensor[[B_DYN, ROPE_HEAD_DIM // 2], pl.FP32],
    cmp_kv_cache: pl.InOut[pl.Tensor[[CMP_BLOCK_NUM_DYN, BLOCK_SIZE, 1, HEAD_DIM], pl.BF16]],
    position_ids: pl.Tensor[[B_DYN, S_DYN], pl.INT32],
    cmp_slot_mapping: pl.Tensor[[B_DYN, S_DYN], pl.INT64],
    state_slot_mapping: pl.Tensor[[B_DYN, S_DYN], pl.INT64],
):
    x.bind_dynamic(0, B_DYN)
    x.bind_dynamic(1, S_DYN)
    kv.bind_dynamic(0, B_DYN)
    kv.bind_dynamic(1, S_DYN)
    compress_state.bind_dynamic(0, COMPRESS_STATE_BLOCK_NUM_DYN)
    compress_state_block_table.bind_dynamic(0, B_DYN)
    compress_state_block_table.bind_dynamic(1, COMPRESS_STATE_MAX_BLOCKS_DYN)
    cos.bind_dynamic(0, B_DYN)
    sin.bind_dynamic(0, B_DYN)
    cmp_kv_cache.bind_dynamic(0, CMP_BLOCK_NUM_DYN)
    position_ids.bind_dynamic(0, B_DYN)
    position_ids.bind_dynamic(1, S_DYN)
    cmp_slot_mapping.bind_dynamic(0, B_DYN)
    cmp_slot_mapping.bind_dynamic(1, S_DYN)
    state_slot_mapping.bind_dynamic(0, B_DYN)
    state_slot_mapping.bind_dynamic(1, S_DYN)

    late_dep = pl.system.task_dummy(deps=[])
    compressor_ratio128(
        x, kv,
        CmpState(compress_state, compress_state_block_table),
        CmpWeights(wkv, wgate, ape, norm_w),
        cos, sin,
        cmp_kv_cache, position_ids, cmp_slot_mapping, state_slot_mapping, late_dep,
    )
    return kv, compress_state, cmp_kv_cache


def golden_compressor(tensors: dict[str, Any]):
    """Torch reference for Compressor.forward (decode branch, ratio=128 non-overlap).

    Operates on paged caches: compress_state (kv + score channels merged) and cmp_kv_cache,
    each addressed via the corresponding block_table.
    """
    import torch

    x = tensors["x"].float()
    compress_state_block_table = tensors["compress_state_block_table"]
    position_ids = tensors["position_ids"].to(torch.int64)
    cmp_slot_mapping = tensors["cmp_slot_mapping"].to(torch.int64)
    state_slot_mapping = tensors["state_slot_mapping"].to(torch.int64)
    # Historical state reads still use absolute-position block-table addressing.
    # Persistent writes use token-major slot mappings. APE remains modulo ratio.
    compress_state = tensors["compress_state"]

    def read_state_row(b: Any, pos: Any):
        logical_blk = pos // COMPRESS_STATE_BLOCK_SIZE
        intra = pos % COMPRESS_STATE_BLOCK_SIZE
        sblk = int(compress_state_block_table[b, logical_blk].item())
        if sblk < 0:
            return (
                torch.zeros(OUT_DIM, dtype=torch.float32, device=compress_state.device),
                torch.full((OUT_DIM,), float("-inf"), dtype=torch.float32, device=compress_state.device),
            )
        return (
            compress_state[sblk, intra, :OUT_DIM],
            compress_state[sblk, intra, OUT_DIM:2 * OUT_DIM],
        )

    def write_state_row(slot: Any, kv_row: Any, score_row: Any):
        if slot < 0:
            return
        sblk = slot // COMPRESS_STATE_BLOCK_SIZE
        intra = slot % COMPRESS_STATE_BLOCK_SIZE
        compress_state[sblk, intra, :OUT_DIM] = kv_row
        compress_state[sblk, intra, OUT_DIM:2 * OUT_DIM] = score_row

    wkv = tensors["wkv"].float()
    wgate = tensors["wgate"].float()
    ape = tensors["ape"]
    norm_w = tensors["norm_w"]
    cos = tensors["cos"]
    sin = tensors["sin"]
    cmp_kv_cache = tensors["cmp_kv_cache"]
    bsz, _, _ = x.shape
    ratio, rd = COMPRESS_RATIO, ROPE_HEAD_DIM

    kv = x @ wkv.t()                    # [B, S, OUT_DIM]  (wkv stored [OUT_DIM, D] for b_trans)
    score = x @ wgate.t()               # [B, S, OUT_DIM]
    pooled = torch.zeros(bsz, 1, HEAD_DIM, dtype=torch.float32, device=x.device)
    should_compress_rows = torch.zeros(bsz, dtype=torch.bool, device=x.device)

    for b in range(bsz):
        boundary_s = None
        for s in range(S):
            pos = int(position_ids[b, s].item())
            token_ape_row = pos % ratio
            score[b, s, :] = score[b, s, :] + ape[token_ape_row]
            write_state_row(int(state_slot_mapping[b, s].item()), kv[b, s, :], score[b, s, :])
            if (pos + 1) % ratio == 0:
                boundary_s = s

        if boundary_s is not None:
            should_compress_rows[b] = True
            compress_pos = int(position_ids[b, boundary_s].item())
            kv_rows = []
            score_rows = []
            for pos in range(compress_pos - ratio + 1, compress_pos + 1):
                kv_row, score_row = read_state_row(b, pos)
                kv_rows.append(kv_row)
                score_rows.append(score_row)
            kv_state = torch.stack(kv_rows, dim=0).unsqueeze(0)
            score_state = torch.stack(score_rows, dim=0).unsqueeze(0)
            pooled[b : b + 1] = (kv_state * score_state.softmax(dim=1)).sum(dim=1, keepdim=True)
    tensors["compress_state"][:] = compress_state

    if not bool(should_compress_rows.any()):
        return

    def rmsnorm(x: Any, w: Any):
        x = x.float()
        var = x.square().mean(-1, keepdim=True)
        x = x * torch.rsqrt(var + EPS)
        return w * x

    for b in range(bsz):
        if not bool(should_compress_rows[b]):
            continue
        kv_b = rmsnorm(pooled[b : b + 1], norm_w)

        x_pair = kv_b[..., -rd:].unflatten(-1, (-1, 2))
        x0, x1 = x_pair[..., 0], x_pair[..., 1]
        cos_v, sin_v = cos[b].view(-1), sin[b].view(-1)
        y0 = x0 * cos_v - x1 * sin_v
        y1 = x0 * sin_v + x1 * cos_v

        kv_b = torch.cat([kv_b[..., :-rd], torch.stack([y0, y1], dim=-1).flatten(-2)], dim=-1)

        boundary_positions = torch.nonzero((position_ids[b, :S] + 1) % ratio == 0, as_tuple=False).flatten()
        if int(boundary_positions.numel()) == 0:
            continue
        boundary_s = int(boundary_positions[0].item())
        cmp_row = int(cmp_slot_mapping[b, boundary_s].item())
        if cmp_row >= 0:
            # Kernel writes committed pooled result only to kv[:, 0, :]; leave
            # speculative-boundary rows and kv[:, 1:, :] zero-initialized.
            tensors["kv"][b : b + 1, 0:1, :] = kv_b
            cblk = cmp_row // BLOCK_SIZE
            intra_offset = cmp_row % BLOCK_SIZE
            cmp_kv_cache[cblk, intra_offset, 0] = kv_b[0, 0]

    tensors["cmp_kv_cache"][:] = cmp_kv_cache


def build_tensor_specs(start_pos: int | None = None) -> list[TensorSpec]:
    import torch  # type: ignore[import]
    from decode_metadata import (
        block_table,
        compressed_slot_mapping,
        hca_decode_start_set,
        position_ids_from_starts,
        resolve_start_positions,
        state_slot_mapping,
    )
    from golden import TensorSpec
    from rope_tables import build_deepseek_v4_rope_tables, materialize_half_rope_tables

    shared_freqs_cos, shared_freqs_sin = build_deepseek_v4_rope_tables(M, COMPRESS_RATIO, dtype=torch.bfloat16)

    def init_x():
        return torch.rand(B, S, D)
    def init_compress_state():
        return torch.zeros(COMPRESS_STATE_BLOCK_NUM, COMPRESS_STATE_BLOCK_SIZE, COMPRESS_STATE_DIM)
    # Calibrated to the real DeepSeek-V4-Flash 150
    #  (ratio-128) main compressor (mean l7/l9 of
    # extract_weights_flash): zero-mean Gaussian BF16 weights at the measured std; the RMSNorm
    # gamma centers near the measured mean (not ones / not uniform).
    def init_wkv():
        return torch.randn(OUT_DIM, D) * 0.0246
    def init_wgate():
        return torch.randn(OUT_DIM, D) * 0.0316
    def init_ape():
        return torch.randn(COMPRESS_RATIO, OUT_DIM) * 0.0340
    def init_norm_w():
        return 0.1001 + 0.0549 * torch.randn(HEAD_DIM)
    def init_rope_positions():
        first_pos = init_position_ids().to(torch.int64)[:, 0]
        cmp_offset = COMPRESS_RATIO - (first_pos % COMPRESS_RATIO)
        return (first_pos + cmp_offset - COMPRESS_RATIO).to(torch.int64)
    def init_cos():
        return materialize_half_rope_tables(shared_freqs_cos, shared_freqs_sin, init_rope_positions())[0]
    def init_sin():
        return materialize_half_rope_tables(shared_freqs_cos, shared_freqs_sin, init_rope_positions())[1]
    def init_cmp_kv_cache():
        return torch.zeros(CMP_BLOCK_NUM, BLOCK_SIZE, 1, HEAD_DIM)
    def init_compress_state_block_table():
        return block_table(
            batch=B,
            table_blocks=COMPRESS_STATE_MAX_BLOCKS,
            physical_blocks=COMPRESS_STATE_PHYSICAL_BLOCKS,
            permuted=True,
        )
    def init_cmp_block_table():
        return block_table(
            batch=B,
            table_blocks=CMP_MAX_BLOCKS,
            physical_blocks=CMP_MAX_BLOCKS,
            permuted=True,
        )
    def init_default_start_pos():
        # Canonical HCA start-position set (ratio-128 compressor branches + 8k long-context).
        return hca_decode_start_set(
            batch=B, compress_ratio=COMPRESS_RATIO, state_block_size=COMPRESS_STATE_BLOCK_SIZE)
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
    def init_state_slot_mapping():
        return state_slot_mapping(
            init_position_ids(),
            init_compress_state_block_table(),
            state_block_size=COMPRESS_STATE_BLOCK_SIZE,
        )
    def init_cmp_slot_mapping():
        positions = init_position_ids()
        return compressed_slot_mapping(
            positions,
            init_cmp_block_table(),
            compress_ratio=COMPRESS_RATIO,
            block_size=BLOCK_SIZE,
        )
    return [
        TensorSpec("x", [B, S, D], torch.bfloat16, init_value=init_x),
        TensorSpec("kv", [B, S, HEAD_DIM], torch.float32, is_output=True),
        TensorSpec("compress_state", [COMPRESS_STATE_BLOCK_NUM, COMPRESS_STATE_BLOCK_SIZE, COMPRESS_STATE_DIM], torch.float32, init_value=init_compress_state, is_output=True),
        TensorSpec("compress_state_block_table", [B, COMPRESS_STATE_MAX_BLOCKS], torch.int32, init_value=init_compress_state_block_table),
        TensorSpec("wkv", [OUT_DIM, D], torch.bfloat16, init_value=init_wkv),
        TensorSpec("wgate", [OUT_DIM, D], torch.bfloat16, init_value=init_wgate),
        TensorSpec("ape", [COMPRESS_RATIO, OUT_DIM], torch.float32, init_value=init_ape),
        TensorSpec("norm_w", [HEAD_DIM], torch.bfloat16, init_value=init_norm_w),
        TensorSpec("cos", [B, ROPE_HEAD_DIM // 2], torch.float32, init_value=init_cos),
        TensorSpec("sin", [B, ROPE_HEAD_DIM // 2], torch.float32, init_value=init_sin),
        TensorSpec("cmp_kv_cache", [CMP_BLOCK_NUM, BLOCK_SIZE, 1, HEAD_DIM], torch.bfloat16, init_value=init_cmp_kv_cache, is_output=True),
        TensorSpec("position_ids", [B, S], torch.int32, init_value=init_position_ids),
        TensorSpec("cmp_slot_mapping", [B, S], torch.int64, init_value=init_cmp_slot_mapping),
        TensorSpec("state_slot_mapping", [B, S], torch.int64, init_value=init_state_slot_mapping),
    ]


if __name__ == "__main__":
    import argparse
    from golden import ratio_allclose, run_jit

    parser = argparse.ArgumentParser()
    parser.add_argument("-p", "--platform", type=str, default="a2a3",
                        choices=["a2a3", "a2a3sim", "a5", "a5sim"])
    parser.add_argument("-d", "--device", type=int, default=0)
    parser.add_argument("--start-pos", type=int, default=None,
                        help="Uniform fixture-only start_pos override for all batches; "
                             "default (unset) uses the canonical per-batch HCA set that includes the 8k point.")
    parser.add_argument("--enable-l2-swimlane", action="store_true", default=False)
    parser.add_argument("--dump-passes", action="store_true", default=False)
    args = parser.parse_args()

    result = run_jit(
        fn=compressor_test,
        specs=build_tensor_specs(args.start_pos),
        golden_fn=golden_compressor,
        compile_cfg=dict(dump_passes=args.dump_passes),
        runtime_cfg=dict(
            platform=args.platform,
            device_id=args.device,
            enable_l2_swimlane=args.enable_l2_swimlane,
        ),
        rtol=1e-3,
        atol=1e-3,
        # Precision reference: AscendC torch.ops.custom.compressor —
        # ops-transformer/experimental/attention/compressor/tests/pytest/compressor_golden.py
        compare_fn={
            "kv":            ratio_allclose(atol=1e-4, rtol=1.0 / 128, max_error_ratio=0.0),
            "compress_state": ratio_allclose(atol=1e-3, rtol=1e-3, max_error_ratio=0.0),
            "cmp_kv_cache":   ratio_allclose(atol=1e-4, rtol=1.0 / 128, max_error_ratio=0.0),
        },
    )
    if not result.passed:
        if result.error:
            print(result.error)
        raise SystemExit(1)
