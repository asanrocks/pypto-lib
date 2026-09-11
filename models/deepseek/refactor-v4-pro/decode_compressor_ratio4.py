# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""DeepSeek-V4 KV Compressor (decode incremental, ratio=4 overlap).

Uses overlapping state layout with 8 slots.
Front slots 0-3 at columns [0:HEAD_DIM], back slots 4-7 at columns [HEAD_DIM:OUT_DIM].
Tree reduction for softmax+pool. State shift after compression.

The kernel itself is a self-contained expansion block: geometry and tiling
policy live inside it as contract knobs — the module constants below feed
only the knobs' defaults and the test wrapper's fixture shapes."""


import pypto.language as pl

from packs import CmpState, CmpWeights

from config import (
    FLASH as M,
    DECODE_BATCH,
    DECODE_SEQ,
    BLOCK_SIZE,
    C4A_COMPRESSOR_BLOCK_SIZE,
    DECODE_CMP_BLOCK_NUM,
    KV_CMP_MAX_BLOCKS,
    FP32_NEG_INF,
)


# model config
B = DECODE_BATCH
S = DECODE_SEQ
EPS = M.rms_norm_eps
D = M.hidden_size
HEAD_DIM = M.head_dim
HEAD_DIM_INV = 1.0 / HEAD_DIM
ROPE_HEAD_DIM = M.qk_rope_head_dim
NOPE_HEAD_DIM = M.nope_head_dim
MAX_SEQ_LEN = M.max_position_embeddings

# kernel-local (ratio-4 overlapping compressor)
COMPRESS_RATIO = 4
OVERLAP = COMPRESS_RATIO == 4
COFF = 1 + int(OVERLAP)
OUT_DIM = COFF * HEAD_DIM
STATE_LEN = COFF * COMPRESS_RATIO
IDX_KV_LEN = MAX_SEQ_LEN // COMPRESS_RATIO
COMPRESS_STATE_BLOCK_SIZE = C4A_COMPRESSOR_BLOCK_SIZE
COMPRESS_STATE_PHYSICAL_BLOCKS = 65
COMPRESS_STATE_MAX_BLOCKS = (MAX_SEQ_LEN + COMPRESS_STATE_BLOCK_SIZE - 1) // COMPRESS_STATE_BLOCK_SIZE
COMPRESS_STATE_BLOCK_NUM = COMPRESS_STATE_PHYSICAL_BLOCKS
COMPRESS_STATE_DIM = 2 * OUT_DIM
CMP_MAX_BLOCKS = KV_CMP_MAX_BLOCKS
CMP_BLOCK_NUM = DECODE_CMP_BLOCK_NUM

# tiling kept module-level where the fixture/golden surface states it
ROPE_TILE = 32


@pl.expand
def compressor_ratio4(
    x,
    kv,
    cs,
    weights,
    cos,
    sin,
    cmp_kv_cache,
    position_ids,
    cmp_slot_mapping,
    state_slot_mapping,
    late_dep,
    eps=EPS,
    fp32_neg_inf=FP32_NEG_INF,
):
    """The ratio-4 overlapping KV compressor, as an expansion entrance (the
    body emits at each call site; the flat jit-inline ABI is gone — ``cs``
    (``CmpState``) and ``weights`` (``CmpWeights``) are value groups).

    Contract: ``x`` is ``[b, s, d]`` BF16, ``kv`` is the ``[b, s, head_dim]``
    FP32 output buffer (raw projected KV, written whole), ``cs.state`` is the
    ``[state_block_num, state_block_size, 2 * out_dim]`` FP32 pool addressed
    by ``cs.block_table`` (``[b, state_max_blocks]`` INT32), ``weights`` is
    the ``CmpWeights`` group (``[out_dim, d]`` projections, ``[4, out_dim]``
    APE rows, ``[head_dim]`` norm), ``cos``/``sin`` are ``[b, rope_head_dim //
    2]`` FP32, ``cmp_kv_cache`` is the ``[cmp_block_num, block_size, 1,
    head_dim]`` BF16 pool, the mappings are ``[b, s]``, and ``late_dep`` is
    the caller's barrier. The geometry is read from the operands' static
    shapes. Staged contract: ``b <= 16`` (one RMS block) and
    ``b * s <= 16`` (one GEMM M tile); ``compress_ratio == 4`` with overlap.
    """
    # geometry from the operands' static shapes
    b = pl.tensor.static_dim(x, 0)
    s = pl.tensor.static_dim(x, 1)
    d = pl.tensor.static_dim(x, 2)
    head_dim = pl.tensor.static_dim(kv, 2)
    rope_head_dim = 2 * pl.tensor.static_dim(cos, 1)
    state_block_num = pl.tensor.static_dim(cs.state, 0)
    state_block_size = pl.tensor.static_dim(cs.state, 1)
    cmp_block_num = pl.tensor.static_dim(cmp_kv_cache, 0)
    block_size = pl.tensor.static_dim(cmp_kv_cache, 1)
    # derived geometry (ratio-4 overlapping compressor)
    out_dim = 2 * head_dim
    state_dim = 2 * out_dim
    nope_dim = head_dim - rope_head_dim
    head_dim_inv = 1.0 / head_dim
    compress_ratio = 4
    # tiling policy (the block's own scheduling decision)
    out_tile = 64
    mm_b_tile = 16
    k_tile = 512
    head_tile = 64
    rms_pad_tile = 16  # pad b rows up to one 16-row block (min M for FP32 vec ops)
    rms_pad_rows = rms_pad_tile  # single block; requires b <= rms_pad_tile
    assert b <= rms_pad_tile
    bs_pad = ((b * s + mm_b_tile - 1) // mm_b_tile) * mm_b_tile

    x_flat = pl.reshape(x, [b * s, d])
    cmp4_kv_proj_pad = pl.create_tensor([bs_pad, out_dim], dtype=pl.FP32)
    cmp4_score_proj_pad = pl.create_tensor([bs_pad, out_dim], dtype=pl.FP32)
    compress_state_flat = pl.reshape(cs.state, [state_block_num * state_block_size, state_dim])
    kv_flat = pl.reshape(kv, [b * s, head_dim])
    cmp_kv_cache_flat = pl.reshape(cmp_kv_cache, [cmp_block_num * block_size, head_dim])

    # Deferred behind the caller's rms_norm dummy barrier: qkv's qr_proj_matmul is the
    # critical path and must win the cores when rms_norm retires.
    with pl.spmd(
        bs_pad * out_dim // (mm_b_tile * out_tile), name_hint="kv_score_proj", deps=[late_dep]
    ) as _kv_score_tid:
        idx = pl.tile.get_block_idx()
        global_row0 = (idx // (out_dim // out_tile)) * mm_b_tile
        o0 = (idx % (out_dim // out_tile)) * out_tile
        kv_acc = pl.create_tensor([mm_b_tile, out_tile], dtype=pl.FP32)
        score_acc = pl.create_tensor([mm_b_tile, out_tile], dtype=pl.FP32)
        for kb in pl.pipeline(0, d // k_tile, stage=2):
            k0 = kb * k_tile
            x_rows = pl.min(mm_b_tile, b * s - global_row0)
            x_tile = pl.slice(x_flat, [mm_b_tile, k_tile], [global_row0, k0], valid_shape=[x_rows, k_tile])
            # Weights stored transposed [out_dim, d] and consumed via b_trans=True so the
            # GM->L1 load is a DN2ZN (each [out_tile, k_tile] row is K-contiguous = long
            # bursts) instead of ND2NZ on [k_tile, out_tile] (K strided = many short
            # bursts). Cuts the transaction-bound MTE2 cost ~14% busy / ~7% compressor wall.
            wkv_tile = weights.wkv[o0 : o0 + out_tile, k0 : k0 + k_tile]
            wgate_tile = weights.wgate[o0 : o0 + out_tile, k0 : k0 + k_tile]
            if k0 == 0:
                kv_acc = pl.matmul(x_tile, wkv_tile, out_dtype=pl.FP32, b_trans=True)
                score_acc = pl.matmul(x_tile, wgate_tile, out_dtype=pl.FP32, b_trans=True)
            else:
                kv_acc = pl.matmul_acc(kv_acc, x_tile, wkv_tile, b_trans=True)
                score_acc = pl.matmul_acc(score_acc, x_tile, wgate_tile, b_trans=True)

        cmp4_kv_proj_pad[global_row0 : global_row0 + mm_b_tile, o0 : o0 + out_tile] = kv_acc
        cmp4_score_proj_pad[global_row0 : global_row0 + mm_b_tile, o0 : o0 + out_tile] = score_acc

    # scatter_softmax_pool: per batch, scatter the padded proj rows into cs.state, then
    # online-softmax pool that batch's window into pooled_kv. One region -- each batch's pool
    # reads only its own just-scattered state (per-batch block table), so no cross-task barrier.
    pooled_kv = pl.create_tensor([rms_pad_rows, head_dim], dtype=pl.FP32)
    with pl.at(level=pl.Level.CORE_GROUP, name_hint="scatter_softmax_pool"):
        for c_idx in pl.range(b):
            for s_sc in pl.pipeline(s, stage=2):
                token_pos = pl.read(position_ids, [c_idx, s_sc])
                state_row_i64 = pl.read(state_slot_mapping, [c_idx, s_sc])
                proj_row = c_idx * s + s_sc
                token_ape_row = pl.cast(token_pos % compress_ratio, target_type=pl.INDEX)
                if state_row_i64 >= 0:
                    state_row = pl.cast(state_row_i64, pl.INDEX)
                    kv_tile = cmp4_kv_proj_pad[proj_row : proj_row + 1, 0 : out_dim]
                    score_tile = cmp4_score_proj_pad[proj_row : proj_row + 1, 0 : out_dim]
                    ape_tile = weights.ape[token_ape_row : token_ape_row + 1, 0 : out_dim]
                    score_tile = pl.add(score_tile, ape_tile)
                    compress_state_flat[state_row : state_row + 1, 0 : out_dim] = kv_tile
                    compress_state_flat[state_row : state_row + 1, out_dim : 2 * out_dim] = score_tile

            pad_idx = c_idx
            first_pos_b = pl.read(position_ids, [c_idx, 0])
            pos_b = first_pos_b % compress_ratio
            pre_tokens_b = compress_ratio - pos_b
            boundary_end_b = first_pos_b + pre_tokens_b - 1
            cur_window_start_b = boundary_end_b - compress_ratio + 1
            prev_window_start_b = cur_window_start_b - compress_ratio

            if pos_b + s >= compress_ratio:
                last_abs = cur_window_start_b + compress_ratio - 1
                last_blk_off = last_abs // state_block_size
                last_intra = last_abs % state_block_size
                last_blk_id = pl.cast(pl.read(cs.block_table, [c_idx, last_blk_off]), pl.INDEX)
                last_row = last_blk_id * state_block_size + last_intra
                mi = compress_state_flat[last_row : last_row + 1, out_dim + head_dim : state_dim]
                li = pl.exp(pl.sub(mi, mi))
                oi = compress_state_flat[last_row : last_row + 1, head_dim : out_dim]

                for slot in pl.range(0, compress_ratio):
                    prev_abs = prev_window_start_b + slot
                    front_score = pl.full([1, head_dim], dtype=pl.FP32, value=fp32_neg_inf)
                    front_kv = pl.full([1, head_dim], dtype=pl.FP32, value=0.0)
                    if first_pos_b >= compress_ratio:
                        prev_blk_off = prev_abs // state_block_size
                        prev_intra = prev_abs % state_block_size
                        prev_blk_id = pl.cast(pl.read(cs.block_table, [c_idx, prev_blk_off]), pl.INDEX)
                        prev_row = prev_blk_id * state_block_size + prev_intra
                        front_score = compress_state_flat[prev_row : prev_row + 1, out_dim : out_dim + head_dim]
                        front_kv = compress_state_flat[prev_row : prev_row + 1, 0 : head_dim]
                    mi_next_front = pl.maximum(mi, front_score)
                    alpha_front = pl.exp(pl.sub(mi, mi_next_front))
                    beta_front = pl.exp(pl.sub(front_score, mi_next_front))
                    li = pl.add(pl.mul(alpha_front, li), beta_front)
                    oi = pl.add(pl.mul(oi, alpha_front), pl.mul(front_kv, beta_front))
                    mi = mi_next_front

                for slot in pl.range(0, compress_ratio - 1):
                    cur_abs = cur_window_start_b + slot
                    cur_blk_off = cur_abs // state_block_size
                    cur_intra = cur_abs % state_block_size
                    cur_blk_id = pl.cast(pl.read(cs.block_table, [c_idx, cur_blk_off]), pl.INDEX)
                    cur_row = cur_blk_id * state_block_size + cur_intra
                    back_score = compress_state_flat[cur_row : cur_row + 1, out_dim + head_dim : state_dim]
                    back_kv = compress_state_flat[cur_row : cur_row + 1, head_dim : out_dim]
                    mi_next_back = pl.maximum(mi, back_score)
                    alpha_back = pl.exp(pl.sub(mi, mi_next_back))
                    beta_back = pl.exp(pl.sub(back_score, mi_next_back))
                    li = pl.add(pl.mul(alpha_back, li), beta_back)
                    oi = pl.add(pl.mul(oi, alpha_back), pl.mul(back_kv, beta_back))
                    mi = mi_next_back

                pooled_chunk = pl.div(oi, li)
                pooled_kv[pad_idx : pad_idx + 1, 0 : head_dim] = pooled_chunk

    normed_kv = pl.create_tensor([rms_pad_rows, head_dim], dtype=pl.FP32)
    norm_w_2d = pl.reshape(weights.norm_w, [1, head_dim])
    with pl.at(level=pl.Level.CORE_GROUP, name_hint="rmsnorm_rope_cache_write"):
        # single 16-row block: b real rows at rows 0..B-1, rows b..15 are pad
        cos_b = pl.full([rms_pad_tile, rope_head_dim // 2], dtype=pl.FP32, value=0.0)
        sin_b = pl.full([rms_pad_tile, rope_head_dim // 2], dtype=pl.FP32, value=0.0)
        cos_b[0:b, 0 : rope_head_dim // 2] = cos[0:b, 0 : rope_head_dim // 2]
        sin_b[0:b, 0 : rope_head_dim // 2] = sin[0:b, 0 : rope_head_dim // 2]
        partial_sq = pl.full([1, rms_pad_tile], dtype=pl.FP32, value=0.0)
        for k0 in pl.range(0, head_dim, head_tile):
            kv_rms_chunk = pooled_kv[0 : rms_pad_tile, k0 : k0 + head_tile]
            kv_rms_sq = pl.mul(kv_rms_chunk, kv_rms_chunk)
            kv_rms_rowsum = pl.reshape(pl.row_sum(kv_rms_sq), [1, rms_pad_tile])
            partial_sq = pl.add(partial_sq, kv_rms_rowsum)

        variance = pl.reshape(pl.add(pl.mul(partial_sq, head_dim_inv), eps), [rms_pad_tile, 1])
        inv_rms = pl.recip(pl.sqrt(variance))
        for k0 in pl.range(0, nope_dim, head_tile):
            kv_norm_chunk = pooled_kv[0 : rms_pad_tile, k0 : k0 + head_tile]
            gamma = pl.cast(norm_w_2d[:, k0 : k0 + head_tile], pl.FP32)
            normed_chunk = pl.col_expand_mul(pl.row_expand_mul(kv_norm_chunk, inv_rms), gamma)
            normed_kv[0 : rms_pad_tile, k0 : k0 + head_tile] = normed_chunk

        kv_rope_norm = pooled_kv[0 : rms_pad_tile, nope_dim : head_dim]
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
        normed_kv[0 : rms_pad_tile, nope_dim : head_dim] = rope_rot

        # cache write: reads back only this block's own normed_kv rows, so the normed_kv
        # RAW is intra-block -- no separate scope / cross-task barrier needed.
        for inner in pl.range(b):
            c_idx = inner
            first_pos_b = pl.read(position_ids, [c_idx, 0])
            pos_b = first_pos_b % compress_ratio
            if pos_b + s >= compress_ratio:
                boundary_s = compress_ratio - 1 - pos_b
                kv_row_fp32 = normed_kv[inner : inner + 1, 0 : head_dim]
                cache_row_i64 = pl.read(cmp_slot_mapping, [c_idx, boundary_s])
                if cache_row_i64 >= 0:
                    cache_row = pl.cast(cache_row_i64, pl.INDEX)
                    kv_flat[c_idx * s : c_idx * s + 1, :] = kv_row_fp32
                    cmp_kv_cache_flat[cache_row : cache_row + 1, :] = pl.cast(kv_row_fp32, target_type=pl.BF16, mode="rint")

    return kv_flat


@pl.jit.inline
def compressor_ratio4_shim(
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
    """The jit-inline ABI hop over the ``compressor_ratio4`` expansion.

    A flipped driver's expansion body cannot call another expansion (one
    expansion at a time per trace), but it CAN call a jit-inline callee
    passed as an argument — and that callee's own sub-kernel trace gets a
    fresh expansion context. The tier-2 cleanup prefix inlines this hop
    away, so the net inlined program is the expansion body inside the
    caller. The flat parameters are the historical jit-inline ABI with
    concrete decode extents (the state and weight groups are
    reconstructed inside — packs cannot cross a jit-call boundary); the
    return keeps the expansion's raw-flats contract — the caller owns the
    ``[b, s, head_dim]`` view rebind.
    """
    kv_flat = compressor_ratio4(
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
    return kv_flat


@pl.jit
def compressor_test(
    x: pl.Tensor[[B, S, D], pl.BF16],
    kv: pl.Out[pl.Tensor[[B, S, HEAD_DIM], pl.FP32]],
    compress_state: pl.InOut[pl.Tensor[[COMPRESS_STATE_BLOCK_NUM, COMPRESS_STATE_BLOCK_SIZE, COMPRESS_STATE_DIM], pl.FP32]],
    compress_state_block_table: pl.Tensor[[B, COMPRESS_STATE_MAX_BLOCKS], pl.INT32],
    wkv: pl.Tensor[[OUT_DIM, D], pl.BF16],
    wgate: pl.Tensor[[OUT_DIM, D], pl.BF16],
    ape: pl.Tensor[[COMPRESS_RATIO, OUT_DIM], pl.FP32],
    norm_w: pl.Tensor[[HEAD_DIM], pl.BF16],
    cos: pl.Tensor[[B, ROPE_HEAD_DIM // 2], pl.FP32],
    sin: pl.Tensor[[B, ROPE_HEAD_DIM // 2], pl.FP32],
    cmp_kv_cache: pl.InOut[pl.Tensor[[CMP_BLOCK_NUM, BLOCK_SIZE, 1, HEAD_DIM], pl.BF16]],
    position_ids: pl.Tensor[[B, S], pl.INT32],
    cmp_slot_mapping: pl.Tensor[[B, S], pl.INT64],
    state_slot_mapping: pl.Tensor[[B, S], pl.INT64],
):
    # Standalone: no rms_norm producer, so the barrier fences nothing (ready on submit).
    late_dep = pl.system.task_dummy(deps=[])
    kv_flat = compressor_ratio4(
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
    kv = pl.reshape(kv_flat, [B, S, HEAD_DIM])
    return kv, compress_state, cmp_kv_cache


def golden_compressor(tensors):
    """Torch reference for Compressor.forward (decode branch, ratio=4 overlap)."""
    import torch

    x = tensors["x"].float()
    compress_state = tensors["compress_state"]
    compress_state_block_table = tensors["compress_state_block_table"]
    wkv = tensors["wkv"].float()
    wgate = tensors["wgate"].float()
    ape = tensors["ape"]
    norm_w = tensors["norm_w"]
    cos = tensors["cos"]
    sin = tensors["sin"]
    cmp_kv_cache = tensors["cmp_kv_cache"]
    position_ids = tensors["position_ids"].to(torch.int64)
    cmp_slot_mapping = tensors["cmp_slot_mapping"].to(torch.int64)
    state_slot_mapping = tensors["state_slot_mapping"].to(torch.int64)
    bsz, _, _ = x.shape
    ratio, rd = COMPRESS_RATIO, ROPE_HEAD_DIM

    kv = x @ wkv.t()                    # [B, S, OUT_DIM]  (wkv stored [OUT_DIM, D] for b_trans)
    score = x @ wgate.t()               # [B, S, OUT_DIM]

    pooled = torch.zeros(bsz, 1, HEAD_DIM, dtype=torch.float32, device=x.device)
    should_compress_rows = torch.zeros(bsz, dtype=torch.bool, device=x.device)

    def read_front_state(b, abs_pos):
        blk_id = int(compress_state_block_table[b, abs_pos // COMPRESS_STATE_BLOCK_SIZE].item())
        if blk_id < 0:
            return (
                torch.zeros(HEAD_DIM, dtype=torch.float32, device=x.device),
                torch.full((HEAD_DIM,), float("-inf"), dtype=torch.float32, device=x.device),
            )
        intra = abs_pos % COMPRESS_STATE_BLOCK_SIZE
        return (
            compress_state[blk_id, intra, :HEAD_DIM],
            compress_state[blk_id, intra, OUT_DIM:OUT_DIM + HEAD_DIM],
        )

    def read_back_state(b, abs_pos):
        blk_id = int(compress_state_block_table[b, abs_pos // COMPRESS_STATE_BLOCK_SIZE].item())
        if blk_id < 0:
            return (
                torch.zeros(HEAD_DIM, dtype=torch.float32, device=x.device),
                torch.full((HEAD_DIM,), float("-inf"), dtype=torch.float32, device=x.device),
            )
        intra = abs_pos % COMPRESS_STATE_BLOCK_SIZE
        return (
            compress_state[blk_id, intra, HEAD_DIM:OUT_DIM],
            compress_state[blk_id, intra, OUT_DIM + HEAD_DIM:],
        )

    for b in range(bsz):
        first_pos = int(position_ids[b, 0].item())
        pre_tokens = min(S, ratio - (first_pos % ratio))
        boundary_s = ratio - 1 - (first_pos % ratio)
        should_compress = 0 <= boundary_s < S
        boundary_end = first_pos + pre_tokens - 1
        cur_window_start = boundary_end - ratio + 1
        prev_window_start = cur_window_start - ratio

        # Per-token ape add + state scatter through explicit token-major slots.
        for s in range(S):
            pos = int(position_ids[b, s].item())
            token_ape_row = pos % ratio
            score[b, s, :] = score[b, s, :] + ape[token_ape_row]
            state_row = int(state_slot_mapping[b, s].item())
            if state_row >= 0:
                blk_id = state_row // COMPRESS_STATE_BLOCK_SIZE
                intra = state_row % COMPRESS_STATE_BLOCK_SIZE
                compress_state[blk_id, intra, :OUT_DIM] = kv[b, s, :]
                compress_state[blk_id, intra, OUT_DIM:] = score[b, s, :]

        if should_compress:
            should_compress_rows[b] = True
            kv_rows = []
            score_rows = []
            for s in range(ratio):
                abs_pos = prev_window_start + s
                if abs_pos < 0:
                    kv_rows.append(torch.zeros(HEAD_DIM, dtype=torch.float32, device=x.device))
                    score_rows.append(torch.full((HEAD_DIM,), float("-inf"), dtype=torch.float32, device=x.device))
                    continue
                kv_row, score_row = read_front_state(b, abs_pos)
                kv_rows.append(kv_row)
                score_rows.append(score_row)
            for s in range(ratio):
                abs_pos = cur_window_start + s
                kv_row, score_row = read_back_state(b, abs_pos)
                kv_rows.append(kv_row)
                score_rows.append(score_row)
            kvs = torch.stack(kv_rows, dim=0).unsqueeze(0)
            scs = torch.stack(score_rows, dim=0).unsqueeze(0)
            pooled[b : b + 1] = (kvs * scs.softmax(dim=1)).sum(dim=1, keepdim=True)

    tensors["compress_state"][:] = compress_state

    if not bool(should_compress_rows.any()):
        return

    def rmsnorm(x, w):
        x = x.float()
        var = x.square().mean(-1, keepdim=True)
        x = x * torch.rsqrt(var + EPS)
        return w * x

    for b in range(bsz):
        if not bool(should_compress_rows[b]):
            continue
        first_pos = int(position_ids[b, 0].item())
        boundary_s = ratio - 1 - (first_pos % ratio)
        kv_b = rmsnorm(pooled[b : b + 1], norm_w)

        x_pair = kv_b[..., -rd:].unflatten(-1, (-1, 2))
        x0, x1 = x_pair[..., 0], x_pair[..., 1]
        cos_v, sin_v = cos[b].view(-1), sin[b].view(-1)
        y0 = x0 * cos_v - x1 * sin_v
        y1 = x0 * sin_v + x1 * cos_v

        kv_b = torch.cat([kv_b[..., :-rd], torch.stack([y0, y1], dim=-1).flatten(-2)], dim=-1)

        cmp_row = int(cmp_slot_mapping[b, boundary_s].item())
        if cmp_row >= 0:
            # Kernel writes committed pooled result only to kv[:, 0, :]; leave
            # speculative-boundary rows and kv[:, 1:, :] zero-initialized.
            tensors["kv"][b : b + 1, 0:1, :] = kv_b
            blk_id = cmp_row // BLOCK_SIZE
            cmp_kv_cache[blk_id, cmp_row % BLOCK_SIZE, 0] = kv_b[0, 0]

    tensors["cmp_kv_cache"][:] = cmp_kv_cache


def build_tensor_specs(start_pos=None):
    import torch  # type: ignore[import]
    from decode_metadata import (
        block_table,
        compressed_slot_mapping,
        csa_decode_start_set,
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
        state = torch.zeros(COMPRESS_STATE_BLOCK_NUM, COMPRESS_STATE_BLOCK_SIZE, COMPRESS_STATE_DIM)
        state[:, :, OUT_DIM:] = FP32_NEG_INF
        return state
    def init_compress_state_block_table():
        return block_table(
            batch=B,
            table_blocks=COMPRESS_STATE_MAX_BLOCKS,
            physical_blocks=COMPRESS_STATE_PHYSICAL_BLOCKS,
        )
    # Calibrated to the real DeepSeek-V4-Flash CSA (ratio-4) main compressor (mean l8/l32 of
    # extract_weights_flash): zero-mean Gaussian BF16 weights at the measured std; the RMSNorm
    # gamma centers near the measured mean (not ones / not uniform).
    def init_wkv():
        return torch.randn(OUT_DIM, D) * 0.0245
    def init_wgate():
        return torch.randn(OUT_DIM, D) * 0.0388
    def init_ape():
        return torch.randn(COMPRESS_RATIO, OUT_DIM) * 0.1243
    def init_norm_w():
        return 0.9666 + 0.1929 * torch.randn(HEAD_DIM)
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
    def init_cmp_block_table():
        return block_table(
            batch=B,
            table_blocks=CMP_MAX_BLOCKS,
            physical_blocks=CMP_BLOCK_NUM,
        )
    def init_default_start_pos():
        # Canonical CSA start-position set (ratio-4 compressor + indexer + sliding-window + 8k).
        return csa_decode_start_set(
            batch=B, seq=S, compress_ratio=COMPRESS_RATIO,
            state_block_size=COMPRESS_STATE_BLOCK_SIZE)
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
                             "default (unset) uses the canonical per-batch CSA set that includes the 8k point.")
    parser.add_argument("--enable-l2-swimlane", action="store_true", default=False)
    parser.add_argument("--runtime-dir", type=str, default=None)
    parser.add_argument("--golden-data", type=str, default=None)
    parser.add_argument("--dump-passes", action="store_true", default=False)
    args = parser.parse_args()

    result = run_jit(
        fn=compressor_test,
        specs=build_tensor_specs(args.start_pos),
        golden_fn=golden_compressor,
        runtime_dir=args.runtime_dir,
        golden_data=args.golden_data,
        compile_cfg=dict(dump_passes=args.dump_passes),
        runtime_cfg=dict(
            platform=args.platform,
            device_id=args.device,
            enable_l2_swimlane=args.enable_l2_swimlane,
        ),
        rtol=1e-3,
        atol=1e-3,
        compare_fn={
            "kv":          ratio_allclose(atol=1e-4, rtol=1.0 / 128, max_error_ratio=0.0),
            "compress_state":    ratio_allclose(atol=1e-3, rtol=1e-3, max_error_ratio=0.0),
            "cmp_kv_cache": ratio_allclose(atol=1e-4, rtol=1.0 / 128, max_error_ratio=0.0),
        },
    )
    if not result.passed:
        if result.error:
            print(result.error)
        raise SystemExit(1)
