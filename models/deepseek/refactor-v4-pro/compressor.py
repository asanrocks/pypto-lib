# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# You should refer to the License for details. You should not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT OF MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""The ratio-4 KV compressor vocabulary.

The decode ratio-4 compressors — the main compressor (BF16 pool write)
and the indexer compressor (hadamard + INT8 quant-on-write) — share their
leading stages verbatim: the kv/score projection GEMM grid and the
per-token scatter into the flat compressor state. This module owns those
stages once; the online-softmax pool and the write-back encoders stay in
each compressor (their state layouts and encodings are kind-specific).

The atoms follow ``quant.py``'s shared-block idiom: ``@pl.expand`` bodies
with ``@pl.jit.inline`` shims for the expansion-hosted call sites, flat
facade annotations on the shims (packs cannot cross a jit-call boundary;
the weight tensors pass individually), host knobs unannotated, and every
call as a plain top-level assignment / bare expression statement (the
splice contract — see quant.py's sharp-edges note).

The online-softmax fold — the (mi, li, oi) accumulator step every
compressor's pool runs per window slot — is shared here as a pure value
atom (``online_softmax_fold``). What stays at each site is everything
layout- or scheduling-bearing: the window arithmetic, the state reads
that produce each slot's score/kv operands, and the buffer/variable
write-backs the fold's result feeds.

The RMSNorm + interleaved-RoPE tail — run by every ratio-4 compressor
over its pooled rows (decode main, decode indexer, and the prefill
atom's per-block body) — is shared as ``rmsnorm_rope_tail``. The site
keeps the region/scope, the cos_b/sin_b fill (its addressing is
kind-specific: per-batch rows at decode, write-map gathers at prefill),
and everything after the tail (cache write, hadamard, encoders).

The paged-state row resolution — the physical block id from the block
table plus the intra-block offset — is shared as the plain scalar helper
``state_row``. Plain-helper form is safe here and only here: the helper
is scalar value computation end to end (a scalar read + div/mod
arithmetic), so there is no tile to materialize and the memory planner
never enters the picture. Tile-bearing helpers must NOT take this form
(see ``online_softmax_fold``'s docstring for the device evidence).
"""

from typing import Any
import pypto.language as pl


def state_row(block_table: Any, c_idx: Any, abs_pos: Any, state_block_size: Any):
    """Resolve a paged compressor-state row to its flat row index.

    Contract: ``block_table`` is the ``[c, max_blocks]`` INT32 table,
    ``c_idx`` the owning channel, ``abs_pos`` the absolute position (a
    staged INDEX), ``state_block_size`` the paging geometry. Returns the
    staged INDEX flat row: ``phys_block * state_block_size + intra``.
    The decode pair's pool walks this per window slot (front, back, and
    boundary reads).
    """
    blk_off = abs_pos // state_block_size
    intra = abs_pos % state_block_size
    blk_id = pl.cast(pl.read(block_table, [c_idx, blk_off]), pl.INDEX)
    return blk_id * state_block_size + intra


@pl.expand
def online_softmax_fold(mi: pl.Tensor, li: pl.Tensor, oi: pl.Tensor, score: pl.Tensor, kv: pl.Tensor):
    """One online-softmax accumulator fold over a window slot.

    Contract: ``mi``/``li``/``oi`` are the running per-head max / sum of
    exp / sum of exp-weighted kv, ``score``/``kv`` the slot's new
    contribution — all same-shaped staged FP32 views. Returns the folded
    ``(mi, li, oi)`` triple; the caller owns every write-back. The math is
    the standard streaming-softmax update: ``mi' = max(mi, score)``, the
    old and new contributions rescaled by ``exp(mi - mi')`` /
    ``exp(score - mi')`` respectively.

    Expand+shim, not a plain helper: the fold updates loop-carried state,
    and routing that through a plain helper's value return left the
    intermediates as nested expression trees — the memory planner then
    materialized them at different sizes/offsets and the device golden
    failed (placement, not math). The jit-inline hop keeps every
    intermediate a named statement in the spliced body, matching the
    historical IR's materialization.
    """
    mi_next = pl.maximum(mi, score)
    alpha = pl.exp(pl.sub(mi, mi_next))
    beta = pl.exp(pl.sub(score, mi_next))
    li = pl.add(pl.mul(alpha, li), beta)
    oi = pl.add(pl.mul(oi, alpha), pl.mul(kv, beta))
    return mi_next, li, oi


@pl.jit.inline
def online_softmax_fold_shim(
    mi: pl.Tensor,
    li: pl.Tensor,
    oi: pl.Tensor,
    score: pl.Tensor,
    kv: pl.Tensor,
):
    """The jit-inline ABI hop over ``online_softmax_fold`` (see
    ``quant.int8_row_scales_shim``)."""
    return online_softmax_fold(mi, li, oi, score, kv)


@pl.expand
def kv_score_proj(
    x_flat: pl.Tensor,
    wkv: pl.Tensor,
    wgate: pl.Tensor,
    kv_proj_pad: pl.Tensor,
    score_proj_pad: pl.Tensor,
    late_dep: pl.Scalar[pl.TASK_ID],
    b_s: int,
    d: int,
    out_dim: int,
    out_tile: int,
    bs_pad: int,
    mm_b_tile: int =16,
    k_tile: int =512,
):
    """The ratio-4 compressor's kv/score projection: one spmd grid over
    ``[bs_pad, out_dim]`` padded rows x column tiles.

    Contract: ``x_flat`` is the ``[b_s, d]`` activations; ``wkv``/``wgate``
    are the ``[out_dim, d]`` projections stored transposed (consumed with
    ``b_trans=True`` so the GM->L1 weight load is a DN2ZN — K-contiguous
    long bursts — not a strided ND2NZ); ``kv_proj_pad``/``score_proj_pad``
    are the caller's ``[bs_pad, out_dim]`` FP32 scratch pads, written
    through; ``late_dep`` is the caller's barrier the grid defers behind
    (qkv's qr_proj_matmul is the critical path). Tiling: ``out_tile`` is
    the caller's cube N-tile (16-multiple), ``mm_b_tile``/``k_tile`` the
    shared M/K tiles.
    """
    assert out_tile % 16 == 0, "cube tile cols must be a multiple of 16"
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
            x_rows = pl.min(mm_b_tile, b_s - global_row0)
            x_tile = pl.slice(x_flat, [mm_b_tile, k_tile], [global_row0, k0], valid_shape=[x_rows, k_tile])
            wkv_tile = wkv[o0 : o0 + out_tile, k0 : k0 + k_tile]
            wgate_tile = wgate[o0 : o0 + out_tile, k0 : k0 + k_tile]
            if k0 == 0:
                kv_acc = pl.matmul(x_tile, wkv_tile, out_dtype=pl.FP32, b_trans=True)
                score_acc = pl.matmul(x_tile, wgate_tile, out_dtype=pl.FP32, b_trans=True)
            else:
                kv_acc = pl.matmul_acc(kv_acc, x_tile, wkv_tile, b_trans=True)
                score_acc = pl.matmul_acc(score_acc, x_tile, wgate_tile, b_trans=True)

        kv_proj_pad[global_row0 : global_row0 + mm_b_tile, o0 : o0 + out_tile] = kv_acc
        score_proj_pad[global_row0 : global_row0 + mm_b_tile, o0 : o0 + out_tile] = score_acc


@pl.jit.inline
def kv_score_proj_shim(
    x_flat: pl.Tensor,
    wkv: pl.Tensor,
    wgate: pl.Tensor,
    kv_proj_pad: pl.Tensor,
    score_proj_pad: pl.Tensor,
    late_dep: pl.Scalar[pl.TASK_ID],
    b_s: int,
    d: int,
    out_dim: int,
    out_tile: int,
    bs_pad: int,
    mm_b_tile: int =16,
    k_tile: int =512,
):
    """The jit-inline ABI hop over ``kv_score_proj`` (see
    ``quant.int8_row_scales_shim``)."""
    kv_score_proj(
        x_flat, wkv, wgate, kv_proj_pad, score_proj_pad, late_dep,
        b_s, d, out_dim, out_tile, bs_pad, mm_b_tile, k_tile,
    )


@pl.expand
def compressor_scatter(
    kv_proj_pad: pl.Tensor,
    score_proj_pad: pl.Tensor,
    ape: pl.Tensor,
    position_ids: pl.Tensor,
    slot_mapping: pl.Tensor,
    compress_state_flat: pl.Tensor,
    c_idx: pl.Scalar[pl.INDEX],
    s_sc: pl.Scalar[pl.INDEX],
    s: int,
    compress_ratio: int,
    out_dim: int,
):
    """Scatter one token's projected rows (+APE) into the flat compressor state.

    Contract: ``kv_proj_pad``/``score_proj_pad`` are the projection pads
    (``proj_row = c_idx * s + s_sc``, derived inside from the caller's
    inner extent); ``ape`` is the ``[compress_ratio, out_dim]`` APE table;
    ``position_ids``/``slot_mapping`` are ``[b, s]`` (a slot < 0 drops the
    token); ``compress_state_flat`` is the ``[pool, 2 * out_dim]`` flat
    state written through — kv to columns ``[0, out_dim)``, the APE-boosted
    score to ``[out_dim, 2 * out_dim)``.
    """
    token_pos = pl.read(position_ids, [c_idx, s_sc])
    state_row_i64 = pl.read(slot_mapping, [c_idx, s_sc])
    proj_row = c_idx * s + s_sc
    token_ape_row = pl.cast(token_pos % compress_ratio, target_type=pl.INDEX)
    if state_row_i64 >= 0:
        state_row = pl.cast(state_row_i64, pl.INDEX)
        kv_tile = kv_proj_pad[proj_row : proj_row + 1, 0 : out_dim]
        score_tile = score_proj_pad[proj_row : proj_row + 1, 0 : out_dim]
        ape_tile = ape[token_ape_row : token_ape_row + 1, 0 : out_dim]
        score_tile = pl.add(score_tile, ape_tile)
        compress_state_flat[state_row : state_row + 1, 0 : out_dim] = kv_tile
        compress_state_flat[state_row : state_row + 1, out_dim : 2 * out_dim] = score_tile


@pl.jit.inline
def compressor_scatter_shim(
    kv_proj_pad: pl.Tensor,
    score_proj_pad: pl.Tensor,
    ape: pl.Tensor,
    position_ids: pl.Tensor,
    slot_mapping: pl.Tensor,
    compress_state_flat: pl.Tensor,
    c_idx: pl.Scalar[pl.INDEX],
    s_sc: pl.Scalar[pl.INDEX],
    s: int,
    compress_ratio: int,
    out_dim: int,
):
    """The jit-inline ABI hop over ``compressor_scatter`` (see
    ``quant.int8_row_scales_shim``). ``s`` is the caller's inner extent (a
    host int) — ``proj_row = c_idx * s + s_sc`` is derived inside."""
    compressor_scatter(
        kv_proj_pad, score_proj_pad, ape, position_ids, slot_mapping,
        compress_state_flat, c_idx, s_sc, s, compress_ratio, out_dim,
    )


@pl.expand
def prefill_write_map(
    position_ids: pl.Tensor,
    slot_mapping: pl.Tensor,
    write_pos_map: pl.Tensor,
    write_dst_map: pl.Tensor,
    t: int,
    num_tokens: pl.Scalar[pl.INT32],
    max_cmp_writes: int,
):
    """Precompute write_i -> (position, dst cache row) once.

    Depends only on the slot-mapping and position inputs, so it overlaps
    the projection matmul, replacing the O(t) write-discovery scan that
    every later stage (pool / rmsnorm_rope / cache_write) would otherwise
    repeat. Contract: ``position_ids``/``slot_mapping`` are ``[t]``; the
    maps are the caller's ``[1, max_cmp_writes]`` INT32 buffers, written
    through (pos 0 / dst -1 default rows mean "no write").
    """
    # The scope name is vocabulary-owned (a string cannot cross a jit-call
    # boundary); the parent compressor identifies the kind.
    with pl.at(level=pl.Level.CORE_GROUP, name_hint="prefill_c4_write_map"):
        write_pos_tile = pl.full([1, max_cmp_writes], dtype=pl.INT32, value=0)
        write_dst_tile = pl.full([1, max_cmp_writes], dtype=pl.INT32, value=-1)
        map_seen = pl.cast(0, pl.INDEX)
        for map_w in pl.range(t):
            if map_w < num_tokens:
                map_slot_raw = pl.read(slot_mapping, [map_w])
                if map_slot_raw >= 0:
                    pl.write(write_pos_tile, [0, map_seen], pl.read(position_ids, [map_w]))
                    pl.write(write_dst_tile, [0, map_seen], pl.cast(map_slot_raw, pl.INT32))
                    map_seen = map_seen + 1
        write_pos_map[0:1, 0:max_cmp_writes] = write_pos_tile
        write_dst_map[0:1, 0:max_cmp_writes] = write_dst_tile


@pl.jit.inline
def prefill_write_map_shim(
    position_ids: pl.Tensor,
    slot_mapping: pl.Tensor,
    write_pos_map: pl.Tensor,
    write_dst_map: pl.Tensor,
    num_tokens: pl.Scalar[pl.INT32],
    t: int,
    max_cmp_writes: int,
):
    """The jit-inline ABI hop over ``prefill_write_map`` (see
    ``quant.int8_row_scales_shim``)."""
    prefill_write_map(
        position_ids, slot_mapping, write_pos_map, write_dst_map,
        t, num_tokens, max_cmp_writes,
    )


@pl.expand
def prefill_rmsnorm_rope(
    pooled_kv: pl.Tensor,
    norm_w: pl.Tensor,
    freqs_cos: pl.Tensor,
    freqs_sin: pl.Tensor,
    write_dst_map: pl.Tensor,
    write_pos_map: pl.Tensor,
    normed_kv: pl.Tensor,
    max_cmp_writes: int,
    packed_rms_tile: int,
    head_dim: int,
    rope_head_dim: int,
    nope_dim: int,
    head_tile: int,
    compress_ratio: int,
    eps: float,
    bf16_out: int,
):
    """RMSNorm the pooled rows + apply interleaved RoPE, per packed block.

    Contract: ``pooled_kv`` is the ``[max_cmp_writes, head_dim]`` FP32 pool
    rows; ``norm_w`` the ``[head_dim]`` gamma; ``freqs_cos``/``freqs_sin``
    the ``[max_seq, rope_head_dim // 2]`` tables (rows gathered at each
    row's compressed position via the write maps); ``normed_kv`` the
    ``[max_cmp_writes, head_dim]`` output, written through — FP32, or BF16
    through the rint cast when ``bf16_out`` (the caller's buffer dtype
    policy). The RoPE is the A3 interleaved swap-gather (matches decode):
    single data gather + sign trick instead of the P0101/P1010
    de-interleave gather + rotate + re-interleave scatter. swap_idx (j^1),
    sign ([-1,+1,...]) and dup_idx (j>>1) are built in-kernel from
    pl.arange; cos_il/sin_il dup-gather the half-width cos_b/sin_b.
    out[j] = n[j]*cos_il[j] + n[j^1]*sign[j]*sin_il[j].
    """
    norm_w_2d = pl.reshape(norm_w, [1, head_dim])
    for final_block in pl.spmd(max_cmp_writes // packed_rms_tile, name_hint="prefill_c4_rmsnorm_rope"):
        final_base = final_block * packed_rms_tile
        cos_b = pl.full([packed_rms_tile, rope_head_dim // 2], dtype=pl.FP32, value=0.0)
        sin_b = pl.full([packed_rms_tile, rope_head_dim // 2], dtype=pl.FP32, value=0.0)
        for final_dt in pl.range(packed_rms_tile):
            final_i = final_base + final_dt
            write_slot_raw = pl.read(write_dst_map, [0, final_i])
            if write_slot_raw >= 0:
                write_pos = pl.read(write_pos_map, [0, final_i])
                cmp_pos = pl.cast(write_pos + 1 - compress_ratio, pl.INDEX)
                cos_b[final_dt : final_dt + 1, 0 : rope_head_dim // 2] = pl.cast(
                    freqs_cos[cmp_pos : cmp_pos + 1, 0 : rope_head_dim // 2],
                    target_type=pl.FP32,
                )
                sin_b[final_dt : final_dt + 1, 0 : rope_head_dim // 2] = pl.cast(
                    freqs_sin[cmp_pos : cmp_pos + 1, 0 : rope_head_dim // 2],
                    target_type=pl.FP32,
                )

        # the shared rms+rope tail, block-windowed at the staged spmd base
        rmsnorm_rope_tail_block_shim(
            pooled_kv, norm_w_2d, cos_b, sin_b, normed_kv,
            final_base, packed_rms_tile, head_dim, nope_dim, rope_head_dim,
            head_tile, eps, bf16_out,
        )


@pl.jit.inline
def prefill_rmsnorm_rope_shim(
    pooled_kv: pl.Tensor,
    norm_w: pl.Tensor,
    freqs_cos: pl.Tensor,
    freqs_sin: pl.Tensor,
    write_dst_map: pl.Tensor,
    write_pos_map: pl.Tensor,
    normed_kv: pl.Tensor,
    max_cmp_writes: int,
    packed_rms_tile: int,
    head_dim: int,
    rope_head_dim: int,
    nope_dim: int,
    head_tile: int,
    compress_ratio: int,
    eps: float,
    bf16_out: int,
):
    """The jit-inline ABI hop over ``prefill_rmsnorm_rope`` (see
    ``quant.int8_row_scales_shim``)."""
    prefill_rmsnorm_rope(
        pooled_kv, norm_w, freqs_cos, freqs_sin, write_dst_map, write_pos_map, normed_kv,
        max_cmp_writes, packed_rms_tile, head_dim, rope_head_dim, nope_dim, head_tile,
        compress_ratio, eps, bf16_out,
    )

@pl.expand
def rmsnorm_rope_tail(
    pooled_kv: pl.Tensor,
    norm_w_2d: pl.Tensor,
    cos_b: pl.Tensor,
    sin_b: pl.Tensor,
    normed_kv: pl.Tensor,
    base_row: pl.Scalar[pl.INDEX],
    rows: int,
    head_dim: int,
    nope_dim: int,
    rope_head_dim: int,
    head_tile: int,
    eps: float,
    bf16_out: int,
):
    """RMSNorm the pooled rows + apply interleaved RoPE, one packed block.

    Contract: ``pooled_kv`` is the ``[t, head_dim]`` FP32 pool rows;
    ``norm_w_2d`` the pre-reshaped ``[1, head_dim]`` gamma (built OUTSIDE
    the caller's region — a reshape inside the region materializes a tile
    and the gamma cast's tile subview then fails ptoas shape checks);
    ``cos_b``/``sin_b`` the caller's
    ``[rows, rope_head_dim // 2]`` FP32 rotation tables (pre-filled — the
    addressing is kind-specific and stays at the site); ``normed_kv`` the
    ``[t, head_dim]`` output, written through rows ``[base_row,
    base_row + rows)`` — FP32 direct, or BF16 through the rint cast when
    ``bf16_out``. ``base_row`` is a host int at the decode sites (the
    single packed block) and a staged index at prefill (the spmd block
    base); ``rows`` and the tiling knobs are host ints, ``eps`` a host
    float.

    The RoPE is the A3 interleaved swap-gather: single data gather + sign
    trick instead of the de-interleave gather + rotate + re-interleave
    scatter. gamma+inv_rms are folded into rope_normed BEFORE the swap, so
    the swapped lane n[j^1] correctly carries gamma[j^1]; inv_rms is
    per-row so it commutes. swap_idx (j^1), sign ([-1,+1,...]) and dup_idx
    (j>>1) are built in-kernel from pl.arange; cos_il/sin_il dup-gather
    the half-width cos_b/sin_b:
    ``out[j] = n[j]*cos_il[j] + n[j^1]*sign[j]*sin_il[j]``.
    """
    head_dim_inv = 1.0 / head_dim
    partial_sq = pl.full([1, rows], dtype=pl.FP32, value=0.0)
    for k0 in pl.range(0, head_dim, head_tile):
        kv_rms_chunk = pooled_kv[base_row : base_row + rows, k0 : k0 + head_tile]
        kv_rms_sq = pl.mul(kv_rms_chunk, kv_rms_chunk)
        kv_rms_rowsum = pl.reshape(pl.row_sum(kv_rms_sq), [1, rows])
        partial_sq = pl.add(partial_sq, kv_rms_rowsum)

    variance = pl.reshape(pl.add(pl.mul(partial_sq, head_dim_inv), eps), [rows, 1])
    inv_rms = pl.recip(pl.sqrt(variance))
    for k0 in pl.range(0, nope_dim, head_tile):
        kv_norm_chunk = pooled_kv[base_row : base_row + rows, k0 : k0 + head_tile]
        gamma = pl.cast(norm_w_2d[:, k0 : k0 + head_tile], pl.FP32)
        normed_chunk = pl.col_expand_mul(pl.row_expand_mul(kv_norm_chunk, inv_rms), gamma)
        if bf16_out:
            normed_kv[base_row : base_row + rows, k0 : k0 + head_tile] = pl.cast(
                normed_chunk,
                target_type=pl.BF16,
                mode="rint",
            )
        else:
            normed_kv[base_row : base_row + rows, k0 : k0 + head_tile] = normed_chunk

    kv_rope_norm = pooled_kv[base_row : base_row + rows, nope_dim : head_dim]
    gamma_rope = pl.cast(norm_w_2d[:, nope_dim : head_dim], pl.FP32)
    rope_normed = pl.col_expand_mul(pl.row_expand_mul(kv_rope_norm, inv_rms), gamma_rope)
    rope_ones = pl.full([rows, rope_head_dim], dtype=pl.FP32, value=1.0)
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
    if bf16_out:
        normed_kv[base_row : base_row + rows, nope_dim : head_dim] = pl.cast(
            rope_rot,
            target_type=pl.BF16,
            mode="rint",
        )
    else:
        normed_kv[base_row : base_row + rows, nope_dim : head_dim] = rope_rot


@pl.jit.inline
def rmsnorm_rope_tail_shim(
    pooled_kv: pl.Tensor,
    norm_w_2d: pl.Tensor,
    cos_b: pl.Tensor,
    sin_b: pl.Tensor,
    normed_kv: pl.Tensor,
    base_row: int,
    rows: int,
    head_dim: int,
    nope_dim: int,
    rope_head_dim: int,
    head_tile: int,
    eps: float,
    bf16_out: int,
):
    """The jit-inline ABI hop over ``rmsnorm_rope_tail`` (see
    ``quant.int8_row_scales_shim``) — the single-block decode ABI:
    ``base_row`` is a host int (the packed block's base row, baked at
    trace time so the block addressing folds into constants). The prefill
    block-windowed ABI is ``rmsnorm_rope_tail_block_shim``; the expansion
    itself binds ``base_row`` either way (annotations play no role in
    expansion)."""
    return rmsnorm_rope_tail(
        pooled_kv, norm_w_2d, cos_b, sin_b, normed_kv,
        base_row, rows, head_dim, nope_dim, rope_head_dim, head_tile,
        eps, bf16_out,
    )


@pl.jit.inline
def rmsnorm_rope_tail_block_shim(
    pooled_kv: pl.Tensor,
    norm_w_2d: pl.Tensor,
    cos_b: pl.Tensor,
    sin_b: pl.Tensor,
    normed_kv: pl.Tensor,
    base_row: pl.Scalar[pl.INDEX],
    rows: int,
    head_dim: int,
    nope_dim: int,
    rope_head_dim: int,
    head_tile: int,
    eps: float,
    bf16_out: int,
):
    """The jit-inline ABI hop over ``rmsnorm_rope_tail`` — the prefill
    block-windowed ABI: ``base_row`` is the staged spmd block base (a
    runtime INDEX parameter, not a baked constant)."""
    return rmsnorm_rope_tail(
        pooled_kv, norm_w_2d, cos_b, sin_b, normed_kv,
        base_row, rows, head_dim, nope_dim, rope_head_dim, head_tile,
        eps, bf16_out,
    )
