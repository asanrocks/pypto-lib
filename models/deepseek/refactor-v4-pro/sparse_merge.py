# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# You should refer to the License for details. You should not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""The sparse-attention shared tail: online-softmax merge + grouped o-proj.

Every multi-block sparse attention (CSA/full, HCA) ends its attention core
the same way. The kind-specific ``qk_pv`` gather writes per-(token,
head-tile, block) online-softmax stats (``mi``/``li``/``oi``) to GM; then a
shared tail runs. This module owns that tail once, as two atoms:

* ``sparse_merge`` — merge the stats across blocks, apply the sink norm,
  run the fused inverse RoPE, and pack the head rows into the grouped
  o-proj operand ``o_packed``. Returns the ``merge_norm`` TaskId.
* ``sparse_oproj`` — the back-to-back grouped INT8 output projection
  (per-group proj_a -> amax+quant -> proj_b partials -> proj_b_act
  consolidate) over that operand, with the fine-grained per-group dep
  chain and the tiling policy both kinds share verbatim.

The two attention kinds previously carried all of this as a verbatim
~180-line copy (code and tiling identical; only the ``qk_pv`` gather and
the rope-table build upstream are kind-specific). The ``proj_b_mm`` cube
accumulation is unified on the hoisted-first-matmul spelling (the CSA
copy kept a legacy ``if kb == 0`` select inside the pipeline body).

Everything scheduling-relevant stays at the call site: the kind-specific
``qk_pv`` (HCA's bulk-DMA gather runs vs CSA's per-row gather + qk_plan
load balancing) and the rope-table build (its construction differs by
rope width).

The atoms follow ``quant.py``'s shared-block idiom: an ``@pl.expand`` body
(the body emits at every occurrence) with a ``@pl.jit.inline`` shim for
expansion-hosted call sites, host knobs unannotated, and the call as a
plain top-level assignment / bare expression statement (the splice
contract — see ``quant.py``'s sharp-edges note).
"""

import pypto.language as pl

from config import INT8_AMAX_EPS, INT8_SCALE_MAX
from quant import int8_quant_ladder_shim, int8_row_scales_shim, int8_zero_shim


@pl.expand
def sparse_merge(
    sparse_blk_mi: pl.Tensor,
    sparse_blk_li: pl.Tensor,
    sparse_blk_oi: pl.Tensor,
    attn_sink: pl.Tensor,
    rope_cos_il: pl.Tensor,
    rope_sin_signed: pl.Tensor,
    o_packed: pl.Tensor,
    t: int,
    h: int,
    h_tile: int,
    heads_per_group: int,
    sparse_blocks: int,
    allow_early_resolve: bool =False,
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

    Scheduling knob: ``allow_early_resolve`` defaults to the scope's
    auto-dep behavior (``False``) and is passed through verbatim to the
    ``merge_norm`` spmd scope — a caller whose dispatch graph wants the
    early-resolve overlap states it; the default emits the same IR as
    before the knob existed. Producer edges need no knob: the scope's
    auto-dep already covers the stats and rope-table producers (explicit
    deps are union'd with auto-deps, so threading them would add nothing).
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
    with pl.spmd(
        t * (h // h_tile),
        name_hint="merge_norm",
        allow_early_resolve=allow_early_resolve,
    ) as merge_tid:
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
    t: int,
    h: int,
    h_tile: int,
    heads_per_group: int,
    sparse_blocks: int,
    allow_early_resolve: bool =False,
):
    """The jit-inline ABI hop over ``sparse_merge`` (see
    ``quant.int8_row_scales_shim``). The TaskId return is part of the ABI:
    the caller's manual-scope o-proj tasks depend on it.
    ``allow_early_resolve`` is the pass-through scheduling knob (a baked
    host bool; see ``sparse_merge``)."""
    return sparse_merge(
        sparse_blk_mi, sparse_blk_li, sparse_blk_oi,
        attn_sink, rope_cos_il, rope_sin_signed, o_packed,
        t, h, h_tile, heads_per_group, sparse_blocks,
        allow_early_resolve,
    )


@pl.expand
def sparse_oproj(
    o_packed: pl.Tensor,
    wo_a: pl.Tensor,
    wo_b: pl.Tensor,
    wo_b_scale: pl.Tensor,
    attn_out: pl.Tensor,
    merge_tid: pl.Scalar[pl.TASK_ID],
    t: int,
    int8_amax_eps: float =INT8_AMAX_EPS,
    int8_scale_max: float =INT8_SCALE_MAX,
):
    """The grouped INT8 output projection over ``sparse_merge``'s operand.

    Contract: ``o_packed`` is the ``[o_groups * t, o_group_in]`` BF16
    operand ``sparse_merge`` packed (its producer TaskId arrives as
    ``merge_tid`` and is the explicit dep of the per-group proj_a grids);
    ``wo_a``/``wo_b``/``wo_b_scale`` are the ``OProj`` weight group's
    members, passed flat (packs cannot cross a jit-call boundary): ``wo_a``
    ``[o_groups, o_lora, o_group_in]`` BF16, ``wo_b`` ``[d, o_groups *
    o_lora]`` INT8, ``wo_b_scale`` ``[d]`` FP32; ``attn_out`` is the ``[t, d]`` BF16
    output buffer, written whole; ``t`` is the token count (host int).
    The geometry (``o_groups``/``o_lora``/``o_group_in``/``d``) is read
    from the operands' static shapes; the tiling policy is the atom's own
    (identical at every call site).
    """
    # geometry from the operands' static shapes
    o_groups = pl.tensor.static_dim(wo_a, 0)
    o_lora = pl.tensor.static_dim(wo_a, 1)
    o_group_in = pl.tensor.static_dim(wo_a, 2)
    d = pl.tensor.static_dim(wo_b, 0)

    # tiling policy (the atom's own scheduling decision — identical at every
    # call site; the swept-value rationale is preserved verbatim)
    # proj_a cube K-frag. 256 (not 128) keeps the B-cache-line floor: B is K-contiguous
    # under b_trans, so K*2B(bf16) = 512B == the a2a3 L2 line (K=128 was 256B, half a
    # line -> wasted MTE2 DMA). At 256 the cube's L0A/L0B operand staging hits 100%
    # (the wall); 512 would spill it for no gain (swept: K=512 net-negative).
    a_k_tile = 256
    # proj_a is a pure-cube matmul scope (proj_a_mm) writing the fp32 GM intermediate
    # o_r (cf. expert_routed w2 decouple), consumed directly by the fused amax+quant
    # scope below; the decouple frees the cube N-frag from any vector-side UB constraint.
    proj_a_mm_n_tile = 128   # cube N frag; Mat/L0C have room but L0A/L0B are the wall at
                             # K=256, and a wider N raised cube exec without a TTT win (swept).
    mm_t_tile = 16
    # proj_b is decoupled into a pure-cube GEMM scope (proj_b_mm) and a pure-vector dequant
    # scope (proj_b_act) meeting through grouped INT32 partials in GM, so each sizes its
    # own N-fragment to its own wall (cf. the expert_routed w2 decouple). A device tile sweep
    # showed the cube is NOT the bottleneck (proj_b_mm ~32us, ~78% Exec, with L0C/L1 headroom)
    # while the vector dequant dominated: growing proj_b_act_n_tile 128->1024 cut the per-N-block
    # vector-setup count 4x and dropped standalone TTT ~835->~730us. The vector frag goes to
    # the UB wall; the cube frag sizes to its own L0C wall (below).
    b_k_tile = 256  # proj_b_mm cube K frag; the GEMM is not the proj_b bottleneck (see below),
                    # and a device sweep found growing it (512/1024) only re-streamed more weight
                    # for no TTT gain, so it stays at the cache-line-safe 256 (256 B per INT8 row).
    proj_b_mm_n_tile = 256    # cube N frag. A later device-bias-controlled sweep (paired
                              # within-device, post vector-retune) found 128->256 worth ~1.5-2%
                              # (fewer matmul setups: per-D-chunk inner N-frags 8->4; proj_b_mm
                              # exec ~33->31us). Acc = M*N*4 = 128*256*4 = 128KB rides the L0C
                              # wall exactly (fits a2a3); Mat ~192KB has room. proj_a N stayed
                              # 128: growing it was TTT-neutral (64->32 task drop offset by 2x
                              # per-task cube exec). b_k_tile stayed 256: the K=512 cache-line
                              # fix was ambiguous (raised proj_b dispatch-prop for no clear gain).
    proj_b_act_n_tile = 512   # vector N frag for the decoupled per-group dequant+sum (proj_b_act
                              # now sums o_groups INT32 partials, each x its group act scale, then
                              # x the per-channel weight scale -> BF16). 512 keeps the o_groups-way
                              # accumulate inside UB and avoids the extra dispatch wave seen at 256.
    # Fused amax+quant token tile. The fused scope streams o_r twice (amax pass + quant
    # pass) per token-tile rather than holding the whole row, so UB stays small; 8 keeps
    # the [1, quant_token_tile] fp32 amax tile 32-byte aligned (8*4=32B, the alloc-tile
    # row floor that a [quant_token_tile, 1] column accumulator would violate). The
    # full-row hold (read o_r once) needs quant_token_tile<=4 for UB but >=8 for that
    # alignment -- mutually exclusive -- so we stream; the 2nd pass mostly hits L2.
    quant_token_tile = 8
    proj_b_d_chunk = 512
    proj_b_act_t_tile = 8    # inner token tile for the proj_b_act o_groups-way INT32->FP32 accumulate
    proj_b_act_tblk = 8      # proj_b_act token block per task

    # derived tiling
    pa_nfrags = o_lora // proj_a_mm_n_tile   # proj_a cube N-frags per group
    pb_dchunks = d // proj_b_d_chunk
    pb_act_nreg = d // proj_b_act_n_tile
    pb_act_tblks = t // proj_b_act_tblk
    t_pad = ((t + mm_t_tile - 1) // mm_t_tile) * mm_t_tile

    assert t % 2 == 0
    assert t % quant_token_tile == 0
    assert (o_groups * o_lora) % b_k_tile == 0
    assert d % proj_b_mm_n_tile == 0, "proj_b_mm cube N-loop must cover d"
    assert d % proj_b_d_chunk == 0, "proj_b d-chunk loop must cover d"
    assert proj_b_d_chunk % proj_b_mm_n_tile == 0, "proj_b inner N-frag loop must cover the d-chunk"
    assert t % proj_b_act_tblk == 0 and proj_b_act_tblk % proj_b_act_t_tile == 0
    assert d % proj_b_act_n_tile == 0, "proj_b_act vector N-loop must cover d"
    assert o_lora % b_k_tile == 0, "proj_b group K-loop covers o_lora in b_k_tile iters"
    assert o_group_in % a_k_tile == 0, "proj_a cube K-loop covers o_group_in in a_k_tile iters"
    assert o_lora % proj_a_mm_n_tile == 0, "proj_a cube N-grid must cover o_lora"

    # Back-to-back grouped output projection (manual scope, PER-GROUP INT8 quant).
    #
    # Per-GROUP amax localizes the quant reduction to each o_lora group (vs the
    # per-ROW-amax form, where a full-d-channel row reduction is a hard barrier between
    # proj_a and proj_b), so the three stages PIPELINE per group with qwen3-style
    # fine-grained deps: proj_b[*, g] waits only on quant[g], which waits only on
    # proj_a[g, *] -- so proj_b's cube for group g runs while proj_a/quant of later
    # groups are still in flight (a genuine proj_a<->proj_b back-to-back GEMM).
    #
    # manual_scope suppresses auto-dep, so every edge is explicit: each proj_a grid
    # waits on merge_norm; quant[g] waits on the group grid; proj_b[g] waits on
    # quant[g] and writes a disjoint group partial. proj_b_act combines those partials
    # and is the consolidated writer that registers attn_out's return tensormap edge.
    o_r_pad = pl.create_tensor([t_pad, o_groups * o_lora], dtype=pl.FP32)
    o_r_i8_pad = pl.create_tensor([t_pad, o_groups * o_lora], dtype=pl.INT8)
    act_scale_dq = pl.create_tensor([o_groups, t], dtype=pl.FP32)   # [G, t] so each group's
                                                                     # per-row scale is a contiguous
                                                                     # row (column reads would be a
                                                                     # strided GM->VecTile load)
    # Per-group INT32 partials: proj_b_mm (pure cube) writes group g's contribution to
    # output channel n at partials[:, g*d + n]; proj_b_act (pure vector) sums the
    # o_groups partials with their per-group act scales. No atomic-add -> no zero-seed.
    partials = pl.create_tensor([t_pad, o_groups * d], dtype=pl.INT32)
    proj_b_tids = pl.array.create(o_groups, pl.TASK_ID)

    with pl.manual_scope():
        # One proj_a SPMD grid per output group.
        for g in pl.parallel(o_groups):
            row_base_o = g * t
            out_col_g = g * o_lora
            with pl.spmd(
                pa_nfrags,
                name_hint="proj_a_mm",
                deps=[merge_tid],
                allow_early_resolve=True,
            ) as pa_tid:
                nf = pl.tile.get_block_idx()
                n0 = nf * proj_a_mm_n_tile
                xa0_chunk = pl.slice(o_packed, [mm_t_tile, a_k_tile], [row_base_o, 0], valid_shape=[t, a_k_tile])
                wa0_chunk = wo_a[g : g + 1, n0 : n0 + proj_a_mm_n_tile, 0:a_k_tile]
                acc_a = pl.matmul(xa0_chunk, wa0_chunk, b_trans=True, out_dtype=pl.FP32)
                for kb in pl.pipeline(1, o_group_in // a_k_tile, stage=2):
                    k0 = kb * a_k_tile
                    xa_k_chunk = pl.slice(o_packed, [mm_t_tile, a_k_tile], [row_base_o, k0], valid_shape=[t, a_k_tile])
                    wa_k_chunk = wo_a[g : g + 1, n0 : n0 + proj_a_mm_n_tile, k0 : k0 + a_k_tile]
                    acc_a = pl.matmul_acc(acc_a, xa_k_chunk, wa_k_chunk, b_trans=True)
                o_r_pad = pl.assemble(o_r_pad, acc_a, [0, out_col_g + n0])

            # Per-group proj_a -> quant -> proj_b dependency chain.
            col_g = g * o_lora
            with pl.at(
                level=pl.Level.CORE_GROUP,
                name_hint="quant",
                deps=[pa_tid],
                allow_early_resolve=True,
            ) as q_tid:
                for qt in pl.pipeline(0, t, quant_token_tile, stage=2):
                    oc_amax = o_r_pad[qt : qt + quant_token_tile, col_g : col_g + o_lora]
                    g_sq_row, g_amax = int8_row_scales_shim(  # noqa — the shim returns (scale, amax); only the scale is consumed here
                        oc_amax, quant_token_tile, int8_amax_eps, int8_scale_max
                    )
                    act_scale_dq = pl.assemble(act_scale_dq, pl.recip(g_sq_row), [g, qt])
                    g_sq_col = pl.reshape(g_sq_row, [quant_token_tile, 1])
                    oc_q = o_r_pad[qt : qt + quant_token_tile, col_g : col_g + o_lora]
                    oq_i8 = int8_quant_ladder_shim(oc_q, g_sq_col)
                    o_r_i8_pad = pl.assemble(o_r_i8_pad, oq_i8, [qt, col_g])
                    if t_pad > t:
                        zero_i8 = int8_zero_shim(t_pad - t, o_lora)
                        o_r_i8_pad = pl.assemble(o_r_i8_pad, zero_i8, [t, col_g])

            # One proj_b SPMD grid per output group.
            with pl.spmd(
                pb_dchunks,
                name_hint="proj_b_mm",
                deps=[q_tid],
                allow_early_resolve=True,
            ) as pb_tid:
                dc = pl.tile.get_block_idx()
                d0 = dc * proj_b_d_chunk
                for nf in pl.range(proj_b_d_chunk // proj_b_mm_n_tile):
                    n0 = d0 + nf * proj_b_mm_n_tile
                    acc_b = pl.matmul(
                        o_r_i8_pad[:, col_g : col_g + b_k_tile],
                        wo_b[n0 : n0 + proj_b_mm_n_tile, col_g : col_g + b_k_tile],
                        b_trans=True,
                        out_dtype=pl.INT32,
                    )
                    for kb in pl.pipeline(1, o_lora // b_k_tile, stage=2):
                        k0 = col_g + kb * b_k_tile
                        acc_b = pl.matmul_acc(
                            acc_b,
                            o_r_i8_pad[:, k0 : k0 + b_k_tile],
                            wo_b[n0 : n0 + proj_b_mm_n_tile, k0 : k0 + b_k_tile],
                            b_trans=True,
                        )
                    partials = pl.assemble(partials, acc_b, [0, g * d + n0])
            proj_b_tids[g] = pb_tid

    # proj_b_act (PURE-VECTOR consolidated writer, auto region): sum the o_groups INT32
    # partials -- each dequantized by its group's per-row act scale -- then apply the
    # per-channel weight scale -> BF16. Explicit deps on the proj_b grids bridge
    # manual_scope -> the return's auto-dep (this auto-region write registers the edge).
    with pl.spmd(
        pb_act_nreg * pb_act_tblks,
        name_hint="proj_b_act",
        deps=[proj_b_tids[i] for i in range(o_groups)],
        allow_early_resolve=True,
    ) as _act_tid:
        act_idx = pl.tile.get_block_idx()
        nreg = act_idx // pb_act_tblks
        tblk = act_idx - nreg * pb_act_tblks
        ob_n0 = nreg * proj_b_act_n_tile
        t0 = tblk * proj_b_act_tblk
        wb_scale = wo_b_scale[ob_n0 : ob_n0 + proj_b_act_n_tile]
        wb_scale_chunk = pl.reshape(wb_scale, [1, proj_b_act_n_tile])
        for b_tb in pl.range(t0, t0 + proj_b_act_tblk, proj_b_act_t_tile):
            acc = pl.full([proj_b_act_t_tile, proj_b_act_n_tile], dtype=pl.FP32, value=0.0)
            for act_g in pl.pipeline(o_groups, stage=2):
                p_col0 = act_g * d + ob_n0
                p_g = partials[b_tb : b_tb + proj_b_act_t_tile, p_col0 : p_col0 + proj_b_act_n_tile]
                g_scale_row = act_scale_dq[act_g : act_g + 1, b_tb : b_tb + proj_b_act_t_tile]
                g_scale = pl.reshape(g_scale_row, [proj_b_act_t_tile, 1])
                p_g_f32 = pl.cast(p_g, target_type=pl.FP32, mode="none")
                p_g_scaled = pl.row_expand_mul(p_g_f32, g_scale)
                acc = pl.add(acc, p_g_scaled)
            out_t = pl.col_expand_mul(acc, wb_scale_chunk)
            out_bf16 = pl.cast(out_t, target_type=pl.BF16, mode="rint")
            attn_out[b_tb : b_tb + proj_b_act_t_tile, ob_n0 : ob_n0 + proj_b_act_n_tile] = out_bf16


@pl.jit.inline
def sparse_oproj_shim(
    o_packed: pl.Tensor,
    wo_a: pl.Tensor,
    wo_b: pl.Tensor,
    wo_b_scale: pl.Tensor,
    attn_out: pl.Tensor,
    merge_tid: pl.Scalar[pl.TASK_ID],
    t: int,
    int8_amax_eps: float,
    int8_scale_max: float,
):
    """The jit-inline ABI hop over ``sparse_oproj`` (see
    ``quant.int8_row_scales_shim``). ``merge_tid`` is ``sparse_merge``'s
    TaskId return — the explicit dep of the per-group proj_a grids. The
    o_proj group passes flat (packs cannot cross a jit-call boundary)."""
    sparse_oproj(
        o_packed, wo_a, wo_b, wo_b_scale, attn_out, merge_tid, t,
        int8_amax_eps, int8_scale_max,
    )


@pl.expand
def rope_interleave_tables(
    freqs_cos: pl.Tensor,
    freqs_sin: pl.Tensor,
    rope_cos_il: pl.Tensor,
    rope_sin_signed: pl.Tensor,
    t: int,
    half_rope: int,
    rope_tile: int =16,
):
    """The head-invariant interleaved inverse-RoPE tables, as an expansion
    entrance (one half-table tile per spmd block).

    Contract: ``freqs_cos``/``freqs_sin`` are the ``[t, half_rope]`` BF16
    half tables; ``rope_cos_il``/``rope_sin_signed`` are the ``[t,
    2 * half_rope]`` FP32 outputs, written whole: ``cos`` dup-gathered to
    the interleaved lane order (``j >> 1``) and ``sin`` additionally
    sign-folded (``[+1, -1, ...]`` — the conjugate rotation's sign).
    Head-invariant, so building them per head would repeat the same
    dup-gather per head on the bottleneck Vec engine — build once, hoisted
    above the merge that consumes them. ``t``/``half_rope`` are host ints;
    ``rope_tile`` is the half-width tile per block (host knob; 16 keeps the
    interleave pair inside one 32-column vector tile).
    """
    interleave_tile = 2 * rope_tile
    for cp in pl.spmd(half_rope // rope_tile, name_hint="rope_cs"):
        cp_r0 = cp * rope_tile
        cp_c0 = 2 * cp_r0
        cs_col = pl.col_expand_mul(
            pl.full([t, interleave_tile], dtype=pl.FP32, value=1.0),
            pl.cast(pl.arange(0, [1, interleave_tile], dtype=pl.INT32), target_type=pl.FP32))
        cs_dup_f = pl.cast(pl.cast(pl.mul(cs_col, 0.5), target_type=pl.INT32, mode="trunc"), target_type=pl.FP32)
        cs_dup_idx = pl.cast(cs_dup_f, target_type=pl.INT32)                                      # j>>1
        cs_lane = pl.sub(cs_col, pl.mul(cs_dup_f, 2.0))                                           # j%2
        cs_sign = pl.neg(pl.sub(pl.mul(cs_lane, 2.0), 1.0))                                       # [+1,-1,...] (conjugate)
        cs_cos = pl.cast(freqs_cos[0:t, cp_r0 : cp_r0 + rope_tile], target_type=pl.FP32)
        cs_sin = pl.cast(freqs_sin[0:t, cp_r0 : cp_r0 + rope_tile], target_type=pl.FP32)
        rope_cos_il[0:t, cp_c0 : cp_c0 + interleave_tile] = pl.gather(cs_cos, dim=-1, index=cs_dup_idx)
        rope_sin_signed[0:t, cp_c0 : cp_c0 + interleave_tile] = pl.mul(
            pl.gather(cs_sin, dim=-1, index=cs_dup_idx), cs_sign)


@pl.jit.inline
def rope_interleave_tables_shim(
    freqs_cos: pl.Tensor,
    freqs_sin: pl.Tensor,
    rope_cos_il: pl.Tensor,
    rope_sin_signed: pl.Tensor,
    t: int,
    half_rope: int,
    rope_tile: int =16,
):
    """The jit-inline ABI hop over ``rope_interleave_tables`` (see
    ``quant.int8_row_scales_shim``)."""
    return rope_interleave_tables(
        freqs_cos, freqs_sin, rope_cos_il, rope_sin_signed, t, half_rope, rope_tile,
    )
