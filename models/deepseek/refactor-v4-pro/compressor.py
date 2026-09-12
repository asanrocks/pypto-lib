# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# You should refer to the License for details. You should not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT OF MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""The ratio-4 KV compressor vocabulary (decode world).

The decode ratio-4 compressors — the main compressor (BF16 pool write)
and the indexer compressor (hadamard + INT8 quant-on-write) — share their
leading stages verbatim: the kv/score projection GEMM grid and the
per-token scatter into the flat compressor state. This module owns those
stages once; the online-softmax pool and the write-back encoders stay in
each compressor (their state layouts and encodings are kind-specific).

Both atoms follow ``quant.py``'s shared-block idiom: ``@pl.expand`` bodies
with ``@pl.jit.inline`` shims for the expansion-hosted call sites, flat
facade annotations on the shims (packs cannot cross a jit-call boundary;
the weight tensors pass individually), host knobs unannotated, and every
call as a plain top-level assignment / bare expression statement (the
splice contract — see quant.py's sharp-edges note).
"""

import pypto.language as pl


@pl.expand
def kv_score_proj(
    x_flat,
    wkv,
    wgate,
    kv_proj_pad,
    score_proj_pad,
    late_dep,
    b_s,
    d,
    out_dim,
    out_tile,
    bs_pad,
    mm_b_tile=16,
    k_tile=512,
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
    b_s,
    d,
    out_dim,
    out_tile,
    bs_pad,
    mm_b_tile=16,
    k_tile=512,
):
    """The jit-inline ABI hop over ``kv_score_proj`` (see
    ``quant.int8_row_scales_shim``)."""
    kv_score_proj(
        x_flat, wkv, wgate, kv_proj_pad, score_proj_pad, late_dep,
        b_s, d, out_dim, out_tile, bs_pad, mm_b_tile, k_tile,
    )


@pl.expand
def compressor_scatter(
    kv_proj_pad,
    score_proj_pad,
    ape,
    position_ids,
    slot_mapping,
    compress_state_flat,
    c_idx,
    s_sc,
    s,
    compress_ratio,
    out_dim,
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
    s,
    compress_ratio,
    out_dim,
):
    """The jit-inline ABI hop over ``compressor_scatter`` (see
    ``quant.int8_row_scales_shim``). ``s`` is the caller's inner extent (a
    host int) — ``proj_row = c_idx * s + s_sc`` is derived inside."""
    compressor_scatter(
        kv_proj_pad, score_proj_pad, ape, position_ids, slot_mapping,
        compress_state_flat, c_idx, s_sc, s, compress_ratio, out_dim,
    )
