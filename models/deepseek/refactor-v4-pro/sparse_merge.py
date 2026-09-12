# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# You should refer to the License for details. You should not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""The sparse-attention online-softmax merge vocabulary.

Every multi-block sparse attention (CSA/full, HCA) ends its attention core
the same way: the kind-specific ``qk_pv`` gather has written per-(token,
head-tile, block) online-softmax stats (``mi``/``li``/``oi``) to GM, and a
shared tail merges those stats across blocks, applies the sink norm, runs
the fused inverse RoPE, and packs the head rows into the grouped-o-proj
operand ``o_packed``. The two attention kinds carried this tail as a
verbatim ~65-line copy (code and tiling identical; only the gather and the
amax+quant form upstream are kind-specific). This module owns the tail
once.

Everything scheduling-relevant stays at the call site: the kind-specific
``qk_pv`` (HCA's bulk-DMA gather runs vs CSA's per-row gather + qk_plan
load balancing), the rope-table build (the tables' construction differs by
rope width), and the o-proj stages that consume the returned TaskId.

The atom follows ``quant.py``'s shared-block idiom: an ``@pl.expand`` body
(the body emits at every occurrence) with a ``@pl.jit.inline`` shim for
expansion-hosted call sites, host knobs unannotated, and the call as a
plain top-level assignment (the splice contract — see ``quant.py``'s
sharp-edges note).
"""

import pypto.language as pl


@pl.expand
def sparse_merge(
    sparse_blk_mi,
    sparse_blk_li,
    sparse_blk_oi,
    attn_sink,
    rope_cos_il,
    rope_sin_signed,
    o_packed,
    t,
    h,
    h_tile,
    heads_per_group,
    sparse_blocks,
):
    """Merge per-block softmax stats, sink-norm, inverse-RoPE, and pack.

    Contract: ``sparse_blk_mi``/``sparse_blk_li`` are
    ``[t * (h // h_tile) * sparse_blocks * h_tile, 1]`` FP32 and
    ``sparse_blk_oi`` the ``[..., head_dim]`` companion (per-(token,
    head-tile, block) online-softmax stats, written by the caller's
    ``qk_pv``); ``attn_sink`` is ``[h]`` FP32; ``rope_cos_il`` /
    ``rope_sin_signed`` are ``[t, rope_dim]`` FP32 interleaved
    inverse-RoPE tables; ``o_packed`` is the ``[o_groups * t,
    heads_per_group * head_dim]`` BF16 grouped-o-proj operand, written
    whole (NOPE columns from the normed output, rope columns from the
    rotated segment). Host knobs: ``t``/``h``/``h_tile``/
    ``heads_per_group``/``sparse_blocks``. ``head_dim``/``rope_dim`` (and
    ``nope_dim``) are read from the operands' static shapes. Returns the
    ``merge_norm`` dispatch TaskId so the caller's manual-scope o-proj
    tasks can depend on it.
    """
    # geometry from the operands' static shapes
    head_dim = pl.tensor.static_dim(sparse_blk_oi, 1)
    rope_dim = pl.tensor.static_dim(rope_cos_il, 1)
    nope_dim = head_dim - rope_dim

    # Online-softmax merge across sparse-K tiles, sink-norm, then fused inverse RoPE.
    # One spmd block per (token, head-tile) -- t*(h//h_tile) blocks -- so the merge
    # fans out over that many AIVs instead of t blocks each running a serial head-tile
    # loop. The inverse-RoPE rotation + rope-column pack is fused in (was a separate
    # "rope" spmd reading an attn_rope_stage GM round-trip): the head-tile's fp32 rope
    # segment is rotated in UB and packed straight into o_packed's rope columns.
    # with-form spmd so the dispatch TaskId (merge_tid) can be an explicit dep of
    # the manual-scope o-proj tasks at the call site (which read merge_norm's
    # o_packed cols).
    with pl.spmd(t * (h // h_tile), name_hint="merge_norm") as merge_tid:
        m_idx = pl.tile.get_block_idx()
        m_t = m_idx // (h // h_tile)
        m_h_idx = m_idx - m_t * (h // h_tile)
        m_h0 = m_h_idx * h_tile
        m_blk_base = m_idx * sparse_blocks * h_tile
        m_mi = sparse_blk_mi[m_blk_base : m_blk_base + h_tile, 0 : 1]
        m_li = sparse_blk_li[m_blk_base : m_blk_base + h_tile, 0 : 1]
        m_oi = sparse_blk_oi[m_blk_base : m_blk_base + h_tile, 0 : head_dim]

        # Guarded so the SWA (sparse_blocks == 1) specialization uses the
        # single block's stats directly instead of an empty merge loop.
        if sparse_blocks > 1:
            for m_sb in pl.range(1, sparse_blocks):
                m_row = m_blk_base + m_sb * h_tile
                m_cur_mi = sparse_blk_mi[m_row : m_row + h_tile, 0 : 1]
                m_cur_li = sparse_blk_li[m_row : m_row + h_tile, 0 : 1]
                m_cur_oi = sparse_blk_oi[m_row : m_row + h_tile, 0 : head_dim]
                m_mi_new = pl.maximum(m_mi, m_cur_mi)
                m_alpha = pl.exp(pl.sub(m_mi, m_mi_new))
                m_beta = pl.exp(pl.sub(m_cur_mi, m_mi_new))
                m_li = pl.add(pl.mul(m_alpha, m_li), pl.mul(m_beta, m_cur_li))
                m_oi = pl.add(pl.row_expand_mul(m_oi, m_alpha), pl.row_expand_mul(m_cur_oi, m_beta))
                m_mi = m_mi_new

        n_sink_bias = pl.reshape(attn_sink[m_h0 : m_h0 + h_tile], [h_tile, 1])
        n_sink_tile = pl.add(pl.sub(m_mi, m_mi), n_sink_bias)
        n_denom = pl.add(m_li, pl.exp(pl.sub(n_sink_tile, m_mi)))
        n_full = pl.row_expand_div(m_oi, n_denom)[0 : h_tile, 0 : head_dim]
        n_bf16 = pl.cast(n_full, target_type=pl.BF16, mode="rint")

        # Inverse RoPE on this head-tile's fp32 rope segment. cos_il / sign*sin are
        # head-invariant for token m_t, so col_expand them over the h_tile head rows;
        # swap_idx (j^1) pairs the interleaved real/imag lanes. Rounded to bf16 (golden
        # also rounds inverse-RoPE to bf16) and packed into o_packed's rope columns.
        m_col = pl.col_expand_mul(
            pl.full([h_tile, rope_dim], dtype=pl.FP32, value=1.0),
            pl.cast(pl.arange(0, [1, rope_dim], dtype=pl.INT32), target_type=pl.FP32))
        m_dup_f = pl.cast(pl.cast(pl.mul(m_col, 0.5), target_type=pl.INT32, mode="trunc"), target_type=pl.FP32)
        m_lane = pl.sub(m_col, pl.mul(m_dup_f, 2.0))                                              # j%2
        m_swap_idx = pl.cast(pl.sub(pl.add(m_col, 1.0), pl.mul(m_lane, 2.0)), target_type=pl.INT32)  # j^1
        m_rope = n_full[0 : h_tile, nope_dim : head_dim]
        m_cos_il = rope_cos_il[m_t : m_t + 1, 0 : rope_dim]
        m_sin_signed = rope_sin_signed[m_t : m_t + 1, 0 : rope_dim]
        m_swapped = pl.gather(m_rope, dim=-1, index=m_swap_idx)
        m_rot = pl.add(pl.col_expand_mul(m_rope, m_cos_il), pl.col_expand_mul(m_swapped, m_sin_signed))
        n_rope_bf16 = pl.cast(m_rot, target_type=pl.BF16, mode="rint")

        for n_hi in pl.range(h_tile):
            n_gh = m_h0 + n_hi
            n_g = n_gh // heads_per_group
            n_hh = n_gh - n_g * heads_per_group
            n_pack_row = n_g * t + m_t
            n_col = n_hh * head_dim
            o_packed[n_pack_row : n_pack_row + 1, n_col : n_col + nope_dim] = n_bf16[n_hi : n_hi + 1, 0 : nope_dim]
            o_packed[n_pack_row : n_pack_row + 1, n_col + nope_dim : n_col + head_dim] = n_rope_bf16[n_hi : n_hi + 1, 0 : rope_dim]

    return merge_tid


@pl.jit.inline
def sparse_merge_shim(
    sparse_blk_mi: pl.Tensor,
    sparse_blk_li: pl.Tensor,
    sparse_blk_oi: pl.Tensor,
    attn_sink: pl.Tensor,
    rope_cos_il: pl.Tensor,
    rope_sin_signed: pl.Tensor,
    o_packed: pl.Tensor,
    t,
    h,
    h_tile,
    heads_per_group,
    sparse_blocks,
):
    """The jit-inline ABI hop over ``sparse_merge`` (see
    ``quant.int8_row_scales_shim``). The TaskId return is part of the ABI:
    the caller's manual-scope o-proj tasks depend on it."""
    return sparse_merge(
        sparse_blk_mi, sparse_blk_li, sparse_blk_oi,
        attn_sink, rope_cos_il, rope_sin_signed, o_packed,
        t, h, h_tile, heads_per_group, sparse_blocks,
    )
