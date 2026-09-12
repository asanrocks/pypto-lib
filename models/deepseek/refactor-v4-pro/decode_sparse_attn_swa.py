# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""DeepSeek-V4 sparse attention with grouped output projection (decode).

The kernel itself is shape-generic: the token count is inferred from the
operands and the geometry/tiling policy lives inside the block — the module
config below supplies only this instantiation's defaults and the test
wrapper's fixture shapes."""


import pypto.language as pl

from packs import OProj
from sparse_merge import sparse_merge_shim, sparse_oproj_shim

from config import (
    DECODE_BATCH,
    DECODE_SEQ,
    BLOCK_SIZE,
    DECODE_ORI_BLOCK_NUM,
    KV_ORI_MAX_BLOCKS,
    INT8_SCALE_MAX,
    INT8_AMAX_EPS,
)


# model geometry — imported from the one owner (geometry.py); the
# instantiation below binds only this module's phase/kind-specific
# facts. The kernel itself is a pure function of its contract.
from geometry import (
    D,
    H,
    HALF_ROPE,
    HEAD_DIM,
    NOPE_DIM,
    O_GROUPS,
    O_GROUP_IN,
    O_LORA,
    ROPE_DIM,
    SOFTMAX_SCALE,
    WIN,
)

B = DECODE_BATCH
S = DECODE_SEQ
T = B * S

# kernel-local
ORI_MAX_BLOCKS = KV_ORI_MAX_BLOCKS
ORI_BLOCK_NUM = DECODE_ORI_BLOCK_NUM
NEG_INF = -1.0e20

# SWA sparse-K width: sliding window only. These three stay module-level
# because the test wrapper's ``sparse_bias`` ABI states them; the kernel
# derives its own copies from ``win`` (one attention K tile per window).
TOPK = WIN
ATTN_K_TILE = 128
SPARSE_BLOCKS = 1
PADDED_TOPK = SPARSE_BLOCKS * ATTN_K_TILE
assert TOPK == WIN, f"SWA decode expects TOPK ({TOPK}) == WIN ({WIN})"
assert WIN == ATTN_K_TILE, f"SWA decode expects WIN ({WIN}) == ATTN_K_TILE ({ATTN_K_TILE})"


@pl.expand
def sparse_attn_swa(
    q: pl.Tensor[[T, H, HEAD_DIM], pl.BF16],
    ori_kv_flat: pl.Tensor[[ORI_BLOCK_NUM * BLOCK_SIZE, HEAD_DIM], pl.BF16],
    swa_indices: pl.Tensor[[T, WIN], pl.INT32],
    sparse_bias: pl.Tensor[[T, PADDED_TOPK], pl.FP32],
    attn_sink: pl.Tensor[[H], pl.FP32],
    freqs_cos: pl.Tensor[[T, ROPE_DIM], pl.BF16],
    freqs_sin: pl.Tensor[[T, ROPE_DIM], pl.BF16],
    o_proj: OProj,
    attn_out: pl.Tensor[[T, D], pl.BF16],
    softmax_scale: float =SOFTMAX_SCALE,
    int8_scale_max: float =INT8_SCALE_MAX,
    int8_amax_eps: float =INT8_AMAX_EPS,
):
    """Sliding-window sparse attention + grouped INT8 o_proj, as an expansion
    entrance (the body emits at each call site; the flat jit-inline ABI is
    gone — ``o_proj`` (``OProj``) is a value group, not IR parameters).

    Contract: ``q`` is ``[T, h, head_dim]`` BF16, ``freqs_cos``/``freqs_sin``
    are ``[T, rope_dim]`` BF16, ``swa_indices`` is ``[T, win]`` INT32 physical
    cache slots (-1 = masked), ``sparse_bias`` is ``[T, win]`` FP32 (the
    caller's validity bias; one attention K tile covers the window),
    ``attn_sink`` is ``[h]`` FP32, ``ori_kv_flat`` is the flattened paged KV
    cache whose page size is a multiple of the gather run (16), and
    ``attn_out`` is the ``[t, d]`` BF16 output buffer, written whole. Staged
    contract: ``t <= mm_t_tile`` (16) and ``t % 8 == 0``. SWA coupling: the
    window rides exactly one attention K tile (``sparse_blocks == 1``).
    """
    # geometry from the operands' static shapes
    t, h, head_dim = pl.tensor.static_shape(q)
    rope_dim = pl.tensor.static_dim(freqs_cos, 1)
    win = pl.tensor.static_dim(swa_indices, 1)
    o_groups = pl.tensor.static_dim(o_proj.wo_a, 0)
    # derived geometry
    nope_dim = head_dim - rope_dim
    half_rope = rope_dim // 2
    heads_per_group = h // o_groups
    o_group_in = heads_per_group * head_dim
    # SWA ABI: the sliding window rides exactly one attention K tile.
    sparse_blocks = 1
    attn_k_tile = win
    # tiling policy (the block's own scheduling decision)
    gather_splits = 4
    gather_rows_per_task = win // gather_splits
    # Sub-tile probed for physical contiguity: a decode window is a run of consecutive
    # logical positions, so a sub-tile that stays inside one paged block maps to
    # consecutive cache rows and moves in ONE bulk DMA. Only a block-straddling or -1
    # sub-tile falls back to the per-row copy (~0.44us/row vs ~0.02us/row bulk).
    gather_run = 16
    h_tile = 16
    # qk_pv cube-batch tile (M for the QK/PV matmuls). Batching qk_m_tile head rows
    # per matmul extracts the shared KV tile L1->L0 once per qk_m_tile/h_tile
    # head-tiles (2x reuse at 32) instead of per h_tile head-tile, then slices the
    # [qk_m_tile, ...] result back into h_tile-row stores so the sparse_blk_* layout
    # and merge_norm stay unchanged. 32 keeps the [32,128] softmax inside the 192KB
    # Vec budget without a cross-core split. 64 is infeasible without further work
    # (its [64,128] softmax and co-resident QK+PV L0C accumulators overflow Vec/L0C).
    qk_m_tile = 32
    rope_tile = 16
    rope_interleave_tile = 2 * rope_tile
    assert h % o_groups == 0
    assert h % qk_m_tile == 0 and qk_m_tile % h_tile == 0
    assert win % gather_splits == 0
    assert gather_rows_per_task % gather_run == 0, "bulk-copy runs must tile the gather task"

    # SWA metadata already lowered each logical window row to a physical cache
    # slot. Current decode tokens must be inserted into ori_kv by the caller
    # before this function runs; there is no MTP overlay path here.

    swa_kv_flat = pl.create_tensor([t * win, head_dim], dtype=pl.BF16)
    gather_tids = pl.array.create(1, pl.TASK_ID)
    with pl.spmd(t * gather_splits, name_hint="swa_gather_kv") as gather_tid:
        g_task = pl.tile.get_block_idx()
        g_t = g_task // gather_splits
        g_split = g_task - g_t * gather_splits
        g_r0 = g_split * gather_rows_per_task
        g_base = g_t * win
        # Probe each sub-tile's first/last slot: endpoints gather_run-1 apart mean
        # the whole run sits in one paged block and moves as one bulk copy.
        for g_sub in pl.range(gather_rows_per_task // gather_run):
            g_sr0 = g_r0 + g_sub * gather_run
            g_sdst = g_base + g_sr0
            g_first = pl.read(swa_indices, [g_t, g_sr0])
            g_last = pl.read(swa_indices, [g_t, g_sr0 + gather_run - 1])
            # A -1 slot anywhere in the run pins g_run_ok below the match value,
            # so an invalid or block-straddling run takes the per-row path.
            g_run_ok = (g_last - g_first) + pl.min(g_first, 0) * gather_run
            if g_run_ok == gather_run - 1:
                g_run_src = pl.cast(g_first, pl.INDEX)
                swa_kv_flat[g_sdst : g_sdst + gather_run, 0 : head_dim] = ori_kv_flat[
                    g_run_src : g_run_src + gather_run, 0 : head_dim
                ]
            else:
                for g_dr in pl.range(gather_run):
                    g_dst = g_sdst + g_dr
                    g_slot_i32 = pl.read(swa_indices, [g_t, g_sr0 + g_dr])
                    if g_slot_i32 >= 0:
                        g_slot = pl.cast(g_slot_i32, pl.INDEX)
                        swa_kv_flat[g_dst : g_dst + 1, 0 : head_dim] = ori_kv_flat[g_slot : g_slot + 1, 0 : head_dim]
                    else:
                        swa_kv_flat[g_dst : g_dst + 1, 0 : head_dim] = pl.full(
                            [1, head_dim], dtype=pl.BF16, value=0.0)
    gather_tids[0] = gather_tid

    # qk_pv writes per-tile (mi, li, oi) to GM; merge_norm reads them back. Not
    # fused on a2a3: the PV output (Acc) -> online rescale (Vec) needs an
    # unsupported tmov, and a [h_tile, head_dim] carry overflows the Vec buffer.
    q_flat = pl.reshape(q, [t * h, head_dim])
    o_packed = pl.create_tensor([o_groups * t, o_group_in], dtype=pl.BF16)
    sparse_blk_mi = pl.create_tensor([t * (h // h_tile) * sparse_blocks * h_tile, 1], dtype=pl.FP32)
    sparse_blk_li = pl.create_tensor([t * (h // h_tile) * sparse_blocks * h_tile, 1], dtype=pl.FP32)
    sparse_blk_oi = pl.create_tensor([t * (h // h_tile) * sparse_blocks * h_tile, head_dim], dtype=pl.FP32)

    with pl.spmd(t, name_hint="qk_pv", deps=[gather_tids[0]], allow_early_resolve=True) as qk_tid:
        qk_t = pl.tile.get_block_idx()
        qk_token_base = qk_t * (h // h_tile) * sparse_blocks * h_tile
        for qk_sb in pl.unroll(sparse_blocks):
            qk_s0 = qk_sb * attn_k_tile
            qk_bias_row = sparse_bias[qk_t : qk_t + 1, qk_s0 : qk_s0 + attn_k_tile]
            qk_base = qk_t * win + qk_s0
            qk_kv = swa_kv_flat[qk_base : qk_base + attn_k_tile, 0 : head_dim]

            # Keep both 32-head batches in one token task so they reuse the KV
            # tile already resident in L1 instead of loading it once per block.
            for qk_hb in pl.pipeline(h // qk_m_tile, stage=2):
                qk_h0 = qk_hb * qk_m_tile
                qk_head_row = qk_t * h + qk_h0
                qk_q_tile = q_flat[qk_head_row : qk_head_row + qk_m_tile, 0 : head_dim]
                qk_raw = pl.matmul(qk_q_tile, qk_kv, b_trans=True, out_dtype=pl.FP32)
                qk_scaled = pl.mul(qk_raw, softmax_scale)
                qk_scores = pl.col_expand_add(qk_scaled, qk_bias_row)
                qk_mi = pl.row_max(qk_scores)
                # Invalid lanes (NEG_INF bias, zero kv rows) exp to ~0; all-invalid
                # blocks die in the merge alpha/beta -- no mask multiply needed.
                qk_exp = pl.exp(pl.row_expand_sub(qk_scores, qk_mi))
                qk_li = pl.row_sum(qk_exp)
                qk_exp_bf16 = pl.cast(qk_exp, target_type=pl.BF16, mode="rint")
                qk_oi = pl.matmul(qk_exp_bf16, qk_kv, out_dtype=pl.FP32)
                for qk_sub in pl.unroll(qk_m_tile // h_tile):
                    qk_h_idx = qk_hb * (qk_m_tile // h_tile) + qk_sub
                    qk_r0 = qk_sub * h_tile
                    qk_blk_base = qk_token_base + qk_h_idx * sparse_blocks * h_tile
                    qk_row = qk_blk_base + qk_sb * h_tile
                    sparse_blk_mi[qk_row : qk_row + h_tile, 0 : 1] = qk_mi[qk_r0 : qk_r0 + h_tile, 0 : 1]
                    sparse_blk_li[qk_row : qk_row + h_tile, 0 : 1] = qk_li[qk_r0 : qk_r0 + h_tile, 0 : 1]
                    sparse_blk_oi[qk_row : qk_row + h_tile, 0 : head_dim] = qk_oi[qk_r0 : qk_r0 + h_tile, 0 : head_dim]

    # Materialize the head-invariant interleaved cos and signed-sin rows once.
    # This runs alongside qk_pv and keeps the exact indexed RoPE arithmetic used
    # by the reference path while the group merge below changes only scheduling
    # and store granularity.
    rope_cos_il = pl.create_tensor([t, rope_dim], dtype=pl.FP32)
    rope_sin_signed = pl.create_tensor([t, rope_dim], dtype=pl.FP32)
    with pl.at(level=pl.Level.CORE_GROUP, name_hint="rope_cs") as rope_tid:
        cs_ones = pl.full([t, rope_interleave_tile], dtype=pl.FP32, value=1.0)
        cs_range_i32 = pl.arange(0, [1, rope_interleave_tile], dtype=pl.INT32)
        cs_range = pl.cast(cs_range_i32, target_type=pl.FP32)
        cs_col = pl.col_expand_mul(cs_ones, cs_range)
        cs_half = pl.mul(cs_col, 0.5)
        cs_dup_i32 = pl.cast(cs_half, target_type=pl.INT32, mode="trunc")
        cs_dup_f = pl.cast(cs_dup_i32, target_type=pl.FP32)
        cs_dup_idx = pl.cast(cs_dup_f, target_type=pl.INT32)
        cs_lane = pl.sub(cs_col, pl.mul(cs_dup_f, 2.0))
        cs_sign_base = pl.sub(pl.mul(cs_lane, 2.0), 1.0)
        cs_sign = pl.neg(cs_sign_base)
        for cp in pl.range(half_rope // rope_tile):
            cp_r0 = cp * rope_tile
            cp_c0 = 2 * cp_r0
            cs_cos = pl.cast(freqs_cos[0:t, cp_r0 : cp_r0 + rope_tile], target_type=pl.FP32)
            cs_sin = pl.cast(freqs_sin[0:t, cp_r0 : cp_r0 + rope_tile], target_type=pl.FP32)
            cs_cos_dup = pl.gather(cs_cos, dim=-1, index=cs_dup_idx)
            cs_sin_dup = pl.gather(cs_sin, dim=-1, index=cs_dup_idx)
            cs_sin_signed = pl.mul(cs_sin_dup, cs_sign)
            rope_cos_il[0:t, cp_c0 : cp_c0 + rope_interleave_tile] = cs_cos_dup
            rope_sin_signed[0:t, cp_c0 : cp_c0 + rope_interleave_tile] = cs_sin_signed

    # Online-softmax merge across sparse-K tiles, sink-norm, fused inverse
    # RoPE -- the kind-neutral shared tail (sparse_merge.py). The rope-table
    # build above and the qk_pv gather before it are this kind's own; the
    # returned TaskId is the explicit dep of the atom's manual-scope proj_a
    # tasks. Early resolve keeps this call site's historical dispatch
    # overlap (merge resolving while qk_pv's tail is still in flight);
    # producer edges need no knob (the scope's auto-dep covers them).
    merge_tid = sparse_merge_shim(
        sparse_blk_mi, sparse_blk_li, sparse_blk_oi,
        attn_sink, rope_cos_il, rope_sin_signed, o_packed,
        t, h, h_tile, heads_per_group, sparse_blocks,
        True,
    )

    # Back-to-back grouped output projection (manual scope, per-group INT8
    # quant) -- the kind-neutral shared tail (sparse_merge.py). The tiling
    # policy and the per-group proj_a -> quant -> proj_b dep chain live in
    # the atom.
    sparse_oproj_shim(
        o_packed, o_proj.wo_a, o_proj.wo_b, o_proj.wo_b_scale, attn_out, merge_tid, t,
        int8_amax_eps, int8_scale_max,
    )
    return


@pl.jit.inline
def sparse_attn_swa_shim(
    q: pl.Tensor[[T, H, HEAD_DIM], pl.BF16],
    ori_kv_flat: pl.Tensor[[ORI_BLOCK_NUM * BLOCK_SIZE, HEAD_DIM], pl.BF16],
    swa_indices: pl.Tensor[[T, WIN], pl.INT32],
    sparse_bias: pl.Tensor[[T, PADDED_TOPK], pl.FP32],
    attn_sink: pl.Tensor[[H], pl.FP32],
    freqs_cos: pl.Tensor[[T, ROPE_DIM], pl.BF16],
    freqs_sin: pl.Tensor[[T, ROPE_DIM], pl.BF16],
    wo_a: pl.Tensor[[O_GROUPS, O_LORA, O_GROUP_IN], pl.BF16],
    wo_b: pl.Tensor[[D, O_GROUPS * O_LORA], pl.INT8],
    wo_b_scale: pl.Tensor[[D], pl.FP32],
    attn_out: pl.Tensor[[T, D], pl.BF16],
):
    """The jit-inline ABI hop over the ``sparse_attn_swa`` expansion.

    A flipped driver's expansion body cannot call another expansion (one
    expansion at a time per trace), but it CAN call a jit-inline callee
    passed as an argument — and that callee's own sub-kernel trace gets a
    fresh expansion context. The tier-2 cleanup prefix inlines this hop
    away, so the net inlined program is the expansion body inside the
    caller. The flat parameters are the historical jit-inline ABI
    verbatim; the o_proj group is reconstructed inside (packs cannot
    cross a jit-call boundary).
    """
    sparse_attn_swa(
        q,
        ori_kv_flat,
        swa_indices,
        sparse_bias,
        attn_sink,
        freqs_cos,
        freqs_sin,
        OProj(wo_a, wo_b, wo_b_scale),
        attn_out,
    )


@pl.jit
def sparse_attn_test(
    q: pl.Tensor[[T, H, HEAD_DIM], pl.BF16],
    ori_kv: pl.Tensor[[ORI_BLOCK_NUM, BLOCK_SIZE, 1, HEAD_DIM], pl.BF16],
    swa_indices: pl.Tensor[[T, WIN], pl.INT32],
    swa_lens: pl.Tensor[[T], pl.INT32],
    attn_sink: pl.Tensor[[H], pl.FP32],
    freqs_cos: pl.Tensor[[T, ROPE_DIM], pl.BF16],
    freqs_sin: pl.Tensor[[T, ROPE_DIM], pl.BF16],
    wo_a: pl.Tensor[[O_GROUPS, O_LORA, O_GROUP_IN], pl.BF16],
    wo_b: pl.Tensor[[D, O_GROUPS * O_LORA], pl.INT8],
    wo_b_scale: pl.Tensor[[D], pl.FP32],
    attn_out: pl.Out[pl.Tensor[[T, D], pl.BF16]],
):
    ori_kv_flat = pl.reshape(ori_kv, [ORI_BLOCK_NUM * BLOCK_SIZE, HEAD_DIM])
    sparse_bias = pl.create_tensor([T, PADDED_TOPK], dtype=pl.FP32)
    with pl.at(level=pl.Level.CORE_GROUP, name_hint="swa_valid_bias"):
        v_col = pl.cast(pl.arange(0, [1, ATTN_K_TILE], dtype=pl.INT32), target_type=pl.FP32)
        v_col_m = pl.col_expand(pl.full([T, ATTN_K_TILE], dtype=pl.FP32, value=0.0), v_col)
        v_lens = pl.cast(pl.reshape(swa_lens[0:T], [T, 1]), target_type=pl.FP32)
        v_valid = pl.minimum(
            pl.maximum(pl.neg(pl.row_expand_sub(v_col_m, v_lens)), 0.0),
            1.0,
        )
        sparse_bias[0:T, 0:ATTN_K_TILE] = pl.mul(pl.sub(v_valid, 1.0), -NEG_INF)
    sparse_attn_swa(
        q,
        ori_kv_flat,
        swa_indices,
        sparse_bias,
        attn_sink,
        freqs_cos,
        freqs_sin,
        OProj(wo_a, wo_b, wo_b_scale),
        attn_out,
    )
    return attn_out


def _int8_quant_per_row(x):
    """Per-row INT8 symmetric quant matching the runtime W8A8C16 activation path."""
    import torch

    rows = x.float().reshape(-1, x.shape[-1])
    amax = rows.abs().amax(dim=-1, keepdim=True).clamp_min(INT8_AMAX_EPS)
    scale_quant = INT8_SCALE_MAX / amax
    scaled = rows * scale_quant
    out_i8 = torch.round(scaled).to(torch.int32).to(torch.float16).to(torch.int8)
    scale_dequant = 1.0 / scale_quant
    return out_i8.reshape_as(x), scale_dequant.reshape(*x.shape[:-1], 1)


def _quant_w_per_channel(w):
    """Per-output-channel INT8 quant on the last axis."""
    import torch

    amax = w.float().abs().amax(dim=-1).clamp_min(INT8_AMAX_EPS)
    scale_quant = INT8_SCALE_MAX / amax
    scaled = w.float() * scale_quant.unsqueeze(-1)
    w_i8 = torch.round(scaled).to(torch.int32).to(torch.float16).to(torch.int8)
    return w_i8, (1.0 / scale_quant).float()


def golden_sparse_attn(tensors):
    """Torch reference: sparse_attn decode path followed by grouped o_proj."""
    import torch

    q = tensors["q"].float()
    ori_kv = tensors["ori_kv"].float()
    ori_kv_flat = ori_kv.reshape(ORI_BLOCK_NUM * BLOCK_SIZE, HEAD_DIM)
    swa_indices = tensors["swa_indices"]
    swa_lens = tensors["swa_lens"]
    attn_sink = tensors["attn_sink"].float()
    cos = tensors["freqs_cos"].float()
    sin = tensors["freqs_sin"].float()
    wo_a = tensors["wo_a"].float()
    wo_b_i8 = tensors["wo_b"]
    wo_b_scale = tensors["wo_b_scale"].float()

    o = torch.zeros(T, H, HEAD_DIM)

    # Per-query-token attention. swa_indices is the authoritative physical
    # cache-row list; invalid tail columns are -1 and swa_lens gives the valid
    # prefix length.
    for t in range(T):
        valid_len = int(swa_lens[t].item())
        valid_slots = [int(v) for v in swa_indices[t, :valid_len].tolist() if int(v) >= 0]
        if not valid_slots:
            continue

        q_t = q[t]

        block_mi = []
        block_li = []
        block_oi = []
        for sb in range(SPARSE_BLOCKS):
            start = sb * ATTN_K_TILE
            end = min(start + ATTN_K_TILE, WIN)
            slots = swa_indices[t, start:end].tolist()
            valid_tile = torch.tensor(
                [start + i < valid_len and int(slot) >= 0 for i, slot in enumerate(slots)],
                dtype=torch.bool,
            )
            if end - start < ATTN_K_TILE:
                valid_tile = torch.cat([
                    valid_tile,
                    torch.zeros(ATTN_K_TILE - (end - start), dtype=torch.bool),
                ])
            valid_tile = valid_tile.to(device=ori_kv.device)
            kv_tile = torch.zeros(ATTN_K_TILE, HEAD_DIM, dtype=ori_kv.dtype, device=ori_kv.device)
            for r, slot in enumerate(slots):
                if r >= ATTN_K_TILE:
                    break
                slot_i = int(slot)
                if slot_i >= 0:
                    kv_tile[r] = ori_kv_flat[slot_i]
            scores = (q_t @ kv_tile.T) * SOFTMAX_SCALE
            scores = scores.masked_fill(~valid_tile.unsqueeze(0), NEG_INF)
            mi = scores.max(dim=-1, keepdim=True).values
            exp_scores = torch.exp(scores - mi).masked_fill(~valid_tile.unsqueeze(0), 0.0)
            li = exp_scores.sum(dim=-1, keepdim=True)
            oi = exp_scores.to(torch.bfloat16).float() @ kv_tile.to(torch.bfloat16).float()
            block_mi.append(mi)
            block_li.append(li)
            block_oi.append(oi)

        score_max = block_mi[0]
        li = block_li[0]
        oi_num = block_oi[0]
        for mi_cur, li_cur, oi_cur in zip(block_mi[1:], block_li[1:], block_oi[1:]):
            score_max_new = torch.maximum(score_max, mi_cur)
            alpha = torch.exp(score_max - score_max_new)
            beta = torch.exp(mi_cur - score_max_new)
            li = alpha * li + beta * li_cur
            oi_num = alpha * oi_num + beta * oi_cur
            score_max = score_max_new

        denom = li + torch.exp(attn_sink.unsqueeze(-1) - score_max)
        o[t] = oi_num / denom

    rope_pair = o[..., NOPE_DIM:].unflatten(-1, (-1, 2))
    rope_even = rope_pair[..., 0]
    rope_odd = rope_pair[..., 1]
    cos_half = cos[:, :HALF_ROPE].unsqueeze(1)
    sin_half = sin[:, :HALF_ROPE].unsqueeze(1)
    inv_even = (rope_even * cos_half + rope_odd * sin_half).to(torch.bfloat16).float()
    inv_odd = (rope_odd * cos_half - rope_even * sin_half).to(torch.bfloat16).float()
    o_rope = torch.stack([inv_even, inv_odd], dim=-1).flatten(-2)
    o = torch.cat([o[..., :NOPE_DIM], o_rope], dim=-1).to(torch.bfloat16)

    seq_per_batch = T // B
    o_model = o.float().view(B, seq_per_batch, O_GROUPS, O_GROUP_IN)
    o_r = torch.einsum("bsgd,grd->bsgr", o_model, wo_a)
    # PER-GROUP INT8 activation quant (one amax per O_LORA group, not per full row):
    # this localizes the reduction so proj_a[g]->quant[g]->proj_b[g] can pipeline
    # back-to-back. Each group's INT32 partial is dequantized by its OWN per-row
    # activation scale before the groups are summed (the per-group scale cannot
    # factor out of the K-sum), then the per-channel weight scale is applied.
    o_r_g = o_r.reshape(T, O_GROUPS, O_LORA)
    amax_g = o_r_g.abs().amax(dim=-1, keepdim=True).clamp_min(INT8_AMAX_EPS)   # [T, G, 1]
    scale_q_g = INT8_SCALE_MAX / amax_g
    o_r_i8_g = torch.round(o_r_g * scale_q_g).to(torch.int32).to(torch.float16).to(torch.int8)
    scale_dq_g = 1.0 / scale_q_g                                              # [T, G, 1]
    wo_b_g = wo_b_i8.reshape(D, O_GROUPS, O_LORA)
    out = torch.zeros(T, D, dtype=torch.float32)
    for g in range(O_GROUPS):
        p_g = o_r_i8_g[:, g].to(torch.int32) @ wo_b_g[:, g].to(torch.int32).T   # [T, D]
        out = out + p_g.float() * scale_dq_g[:, g]                             # per-row group scale
    out = out * wo_b_scale.unsqueeze(0)                                        # per-channel weight scale

    tensors["attn_out"][:] = out.to(torch.bfloat16)

def build_tensor_specs(
    causal_regression_fixture: bool = False,
    short_window_fixture: bool = False,
):
    """Build deterministic demo tensors for the merged standalone harness."""
    import torch
    from decode_metadata import block_table
    from golden import TensorSpec

    def init_q():
        """Initialize the query tensor used by the decode attention stage."""
        q = torch.rand(T, H, HEAD_DIM) - 0.5
        if causal_regression_fixture:
            q[0].fill_(1.0)
        return q

    def init_ori_kv():
        """Initialize the sliding-window KV cache pages."""
        kv = torch.rand(ORI_BLOCK_NUM, BLOCK_SIZE, 1, HEAD_DIM) - 0.5
        if causal_regression_fixture:
            kv[0, WIN - 1, 0].fill_(8.0)
        return kv

    def init_attn_sink():
        """Initialize the per-head sink logits to zero."""
        return torch.zeros(H)

    def init_ori_block_table():
        """Build the demo block table for the sliding-window cache pages."""
        return block_table(
            batch=B,
            table_blocks=ORI_MAX_BLOCKS,
            physical_blocks=ORI_BLOCK_NUM,
        )

    def init_swa_lens():
        lens = torch.full((T,), WIN, dtype=torch.int32)
        if short_window_fixture:
            lens.fill_(17)
        return lens

    def init_swa_indices():
        """Build physical cache-row indices for the standalone SWA fixture."""
        tbl = init_ori_block_table()
        indices = torch.full((T, WIN), -1, dtype=torch.int32)
        lens = init_swa_lens()
        for t in range(T):
            b = t // S
            valid_len = int(lens[t].item())
            for w in range(valid_len):
                logical_blk = w // BLOCK_SIZE
                intra = w % BLOCK_SIZE
                blk = int(tbl[b, logical_blk].item())
                if blk >= 0:
                    indices[t, w] = blk * BLOCK_SIZE + intra
        return indices

    def init_cos():
        """Build the split-half cosine table used by the inverse-RoPE reference."""
        angles = torch.arange(T * HALF_ROPE).reshape(T, HALF_ROPE) * 1e-3
        cos_half = torch.cos(angles)
        return torch.cat([cos_half, cos_half], dim=-1)

    def init_sin():
        """Build the split-half sine table used by the inverse-RoPE reference."""
        angles = torch.arange(T * HALF_ROPE).reshape(T, HALF_ROPE) * 1e-3
        sin_half = torch.sin(angles)
        return torch.cat([sin_half, sin_half], dim=-1)

    def init_wo_a():
        """Initialize the grouped first-stage output-projection weights."""
        return (torch.rand(O_GROUPS, O_LORA, O_GROUP_IN) - 0.5) / (O_GROUP_IN ** 0.5)

    wo_b_bf16 = ((torch.rand(D, O_GROUPS * O_LORA) - 0.5) / ((O_GROUPS * O_LORA) ** 0.5)).to(torch.bfloat16)
    wo_b_i8, wo_b_scale = _quant_w_per_channel(wo_b_bf16)

    def init_wo_b():
        """Initialize the second-stage output-projection weights in per-channel INT8 form."""
        return wo_b_i8

    def init_wo_b_scale():
        """Initialize the dequant scales paired with the INT8 second-stage weights."""
        return wo_b_scale

    return [
        TensorSpec("q", [T, H, HEAD_DIM], torch.bfloat16, init_value=init_q),
        TensorSpec("ori_kv", [ORI_BLOCK_NUM, BLOCK_SIZE, 1, HEAD_DIM], torch.bfloat16, init_value=init_ori_kv),
        TensorSpec("swa_indices", [T, WIN], torch.int32, init_value=init_swa_indices),
        TensorSpec("swa_lens", [T], torch.int32, init_value=init_swa_lens),
        TensorSpec("attn_sink", [H], torch.float32, init_value=init_attn_sink),
        TensorSpec("freqs_cos", [T, ROPE_DIM], torch.bfloat16, init_value=init_cos),
        TensorSpec("freqs_sin", [T, ROPE_DIM], torch.bfloat16, init_value=init_sin),
        TensorSpec("wo_a", [O_GROUPS, O_LORA, O_GROUP_IN], torch.bfloat16, init_value=init_wo_a),
        TensorSpec("wo_b", [D, O_GROUPS * O_LORA], torch.int8, init_value=init_wo_b),
        TensorSpec("wo_b_scale", [D], torch.float32, init_value=init_wo_b_scale),
        TensorSpec("attn_out", [T, D], torch.bfloat16, is_output=True),
    ]


if __name__ == "__main__":
    import argparse
    from golden import ratio_allclose, run_jit

    parser = argparse.ArgumentParser()
    parser.add_argument("-p", "--platform", type=str, default="a2a3",
                        choices=["a2a3", "a2a3sim", "a5", "a5sim"])
    parser.add_argument("-d", "--device", type=int, default=0)
    parser.add_argument("--causal-regression-fixture", action="store_true", default=False,
                        help="Amplify the S=2 future-window-slot regression.")
    parser.add_argument("--short-window-fixture", action="store_true", default=False,
                        help="Use a short-window topk row with valid prefix + -1 padding.")
    parser.add_argument("--golden-data", type=str, default=None)
    parser.add_argument("--enable-l2-swimlane", type=int, nargs="?", const=1, default=0, choices=(0, 1, 2, 4))
    parser.add_argument("--enable-dep-gen", action="store_true", default=False,
                        help="Capture PTO2 dependency edges (deps.json); the swimlane "
                             "converter draws fanout/fanin arrows from the sibling file.")
    parser.add_argument("--enable-pmu", nargs="?", const=2, default=0, type=int, choices=[0, 1, 2, 4])
    parser.add_argument("--dump-passes", action="store_true", default=False)
    args = parser.parse_args()

    print(f"TOPK={TOPK} SPARSE_BLOCKS={SPARSE_BLOCKS} PADDED_TOPK={PADDED_TOPK}", flush=True)

    result = run_jit(
        fn=sparse_attn_test,
        specs=build_tensor_specs(
            args.causal_regression_fixture,
            args.short_window_fixture,
        ),
        golden_fn=golden_sparse_attn,
        golden_data=args.golden_data,
        compile_cfg=dict(dump_passes=args.dump_passes),
        runtime_cfg=dict(
            platform=args.platform,
            device_id=args.device,
            enable_l2_swimlane=args.enable_l2_swimlane,
            enable_dep_gen=args.enable_dep_gen,
            enable_pmu=args.enable_pmu,
        ),
        rtol=1e-3,
        atol=1e-3,
        compare_fn={
            "attn_out": ratio_allclose(atol=1e-4, rtol=1.0 / 128),
        },
    )
    if not result.passed:
        if result.error:
            print(result.error)
        raise SystemExit(1)
