# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""DeepSeek-V4 MoE FFN router (decode): RMSNorm + gate + topk + normalize."""


from typing import Any
import dataclasses

import pypto.language as pl
from golden import TensorSpec, ScalarSpec
from quant import int8_quant_ladder_shim

from packs import Pack
from config import (FLASH as M, MOE_TOKENS, FP32_NEG_INF,
                    INT8_SCALE_MAX, INT8_AMAX_EPS)


# model config — the block's single instantiation below is this module's
# only config read; the kernel itself is a pure function of its contract.
# Routing space: every rank routes over the full global expert set so dispatch
# can fan tokens across ranks. moe.py shrinks config.FLASH.n_routed_experts to
# 32*EP before importing this module, so N_EXPERTS follows the active EP world.
T = MOE_TOKENS
D = M.hidden_size
NORM_EPS = M.rms_norm_eps
N_EXPERTS = M.n_routed_experts
TOPK = M.num_experts_per_tok
ROUTE_SCALE = M.routed_scaling_factor
VOCAB = M.vocab_size
N_HASH_LAYERS = M.num_hash_layers

# tiling kept module-level where the test wrapper's fixture states it
GATE_M_TILE = 16        # cube M-tile: matmul rows must be a multiple of 16 (fractal)


@dataclasses.dataclass(frozen=True)
class MoeRouter(Pack):
    """The block's per-layer operand view — the routing operands the layer
    composition slices off the stacked ABI (input_ids are shared across
    layers, not sliced)."""

    norm_w: pl.Tensor[[D], pl.BF16]
    gate_w: pl.Tensor[[N_EXPERTS, D], pl.FP32]
    gate_bias: pl.Tensor[[N_EXPERTS], pl.FP32]
    tid2eid: pl.Tensor[[VOCAB, TOPK], pl.INT32]


@pl.expand
def gate(
    x_mixed: pl.Tensor,
    norm_w: pl.Tensor,
    gate_w: pl.Tensor,
    gate_bias: pl.Tensor,
    layer_id: pl.Scalar[pl.INT32],
    num_tokens: pl.Scalar[pl.INT32],
    tid2eid: pl.Tensor,
    input_ids: pl.Tensor,
    x_norm_i8: pl.Out[pl.Tensor],
    x_norm_scale: pl.Out[pl.Tensor],
    indices: pl.Out[pl.Tensor],
    weights: pl.Out[pl.Tensor],
    route_scale: float = ROUTE_SCALE,
    norm_eps: float = NORM_EPS,
    n_hash_layers: int = N_HASH_LAYERS,
    fp32_neg_inf: float = FP32_NEG_INF,
    int8_scale_max: float = INT8_SCALE_MAX,
    int8_amax_eps: float = INT8_AMAX_EPS,
):
    """The MoE FFN router (RMSNorm + gate + topk + normalize), as an
    expansion entrance (the body emits at each call site; the flat
    jit-inline ABI is gone — the parameter order matches the historical
    one so existing flat callers bind unchanged).

    Contract: ``x_mixed`` is ``[t, d]`` BF16, ``norm_w`` is ``[d]`` BF16,
    ``gate_w``/``gate_bias`` are ``[n_experts, d]`` / ``[n_experts]`` FP32,
    ``layer_id``/``num_tokens`` are staged INT32 scalars (hash routing
    applies to layers below ``n_hash_layers``; only ``num_tokens`` rows are
    live), ``tid2eid`` is ``[vocab, topk]`` INT32, ``input_ids`` is
    ``[t]`` INT64, and the four outputs are ``x_norm_i8`` ``[t, d]`` INT8,
    ``x_norm_scale`` ``[t, 1]`` FP32, ``indices``/``weights``
    ``[t, topk]`` INT32/FP32 — all written whole. The geometry (``t``,
    ``d``, ``n_experts``, ``topk``, ``vocab``) is read from the operands'
    static shapes; the remaining parameters are algorithm scalars.
    """
    t, d = pl.tensor.static_shape(x_mixed)
    n_experts = pl.tensor.static_dim(gate_w, 0)
    topk = pl.tensor.static_dim(indices, 1)
    vocab = pl.tensor.static_dim(tid2eid, 0)  # noqa — documentation binding: states the contract, unused by this body
    # tiling policy (the block's own scheduling decision)
    t_tile = 8
    gate_t_tile = 8
    gate_m_tile = 16        # cube M-tile: matmul rows must be a multiple of 16 (fractal)
    gate_n_tile = 16        # expert columns per gate spmd block
    assert n_experts % gate_n_tile == 0
    t_pad = ((t + gate_m_tile - 1) // gate_m_tile) * gate_m_tile
    row_pad = 8
    ffn_reduce_tile = d // row_pad
    assert d % row_pad == 0
    gate_d_tile = 2048
    assert d % gate_d_tile == 0, "gate K-loop must cover d"
    quant_tile = 256
    score_pad = 256         # padded expert row for sort32 + mrgsort
    topk_pad = 8            # topk padded to 32B-aligned width
    sort_pad = topk_pad * 2 # (val, idx) interleaved slice width
    assert topk <= topk_pad

    # Deferred RMSNorm (qwen3-style): store xg = x*gamma (NOT *inv_rms), because
    # the per-token positive scalar inv_rms factors out of everything downstream:
    #   - gate logits: inv_rms * (xg @ gate_w.t)  -> applied as a [16,1] row-scale
    #   - int8 quant : symmetric per-token quant of xg CANCELS inv_rms exactly;
    #                  inv_rms rides only x_norm_scale (= inv_rms * amax(xg)/127).
    # This lets sq_sum (needs raw x) and xg share ONE pass over x_mixed instead of
    # a sqsum pass followed by a separate normalize pass.
    xg_buf = pl.create_tensor([t_pad, d], dtype=pl.FP32)
    inv_rms_buf = pl.create_tensor([t_pad, 1], dtype=pl.FP32)
    # per-token int8 quant scale (= int8_scale_max / amax(xg)), computed in ffn_norm
    # and consumed by x_norm_quant so quant skips its own amax pass.
    xn_scale_buf = pl.create_tensor([t_pad, 1], dtype=pl.FP32)
    route_scores_buf = pl.create_tensor([t_pad, score_pad], dtype=pl.FP32)
    biased_scores_buf = pl.create_tensor([t_pad, score_pad], dtype=pl.FP32)
    active_tokens = pl.cast(num_tokens, pl.INDEX)
    if active_tokens < 0:
        active_tokens = pl.cast(0, pl.INDEX)
    if active_tokens > t:
        active_tokens = pl.cast(t, pl.INDEX)
    active_gate_tiles = (active_tokens + gate_m_tile - 1) // gate_m_tile
    active_gate_tokens = active_gate_tiles * gate_m_tile
    if active_gate_tokens > t:
        active_gate_tokens = pl.cast(t, pl.INDEX)

    # One token per core with two-level full-row reductions.
    norm_w_2d = pl.reshape(norm_w, [1, d])
    for tok in pl.spmd(active_gate_tokens, name_hint="ffn_norm", allow_early_resolve=True):
        rms_x = pl.cast(pl.tile.load(x_mixed, [tok, 0], [1, d]), pl.FP32)
        rms_w = pl.cast(pl.tile.load(norm_w_2d, [0, 0], [1, d]), pl.FP32)
        xg = pl.mul(rms_x, rms_w)
        pl.tile.store(xg, [tok, 0], xg_buf, shapes=[1, d])

        sq_rows = pl.reshape(pl.mul(rms_x, rms_x), [row_pad, ffn_reduce_tile])
        sq_partial_tmp = pl.create_tile([row_pad, ffn_reduce_tile], dtype=pl.FP32)
        sq_partial = pl.row_sum(sq_rows, sq_partial_tmp)
        sq_reduce = pl.create_tile([row_pad, row_pad], dtype=pl.FP32)
        sq_reduce[0:1, :] = pl.reshape(sq_partial, [1, row_pad])
        sq_reduce = pl.set_validshape(sq_reduce, 1, row_pad)
        sq_sum_tmp = pl.create_tile([row_pad, row_pad], dtype=pl.FP32)
        sq_sum = pl.row_sum(sq_reduce, sq_sum_tmp)
        sq_sum = pl.set_validshape(pl.reshape(sq_sum, [1, row_pad]), 1, 1)
        inv_rms = pl.recip(pl.sqrt(pl.add(pl.mul(sq_sum, 1.0 / d), norm_eps)))
        pl.tile.store(inv_rms, [tok, 0], inv_rms_buf, shapes=[1, 1])

        xg_abs_rows = pl.reshape(pl.abs(xg), [row_pad, ffn_reduce_tile])
        amax_partial_tmp = pl.create_tile([row_pad, ffn_reduce_tile], dtype=pl.FP32)
        amax_partial = pl.row_max(xg_abs_rows, amax_partial_tmp)
        amax_reduce = pl.create_tile([row_pad, row_pad], dtype=pl.FP32)
        amax_reduce[0:1, :] = pl.reshape(amax_partial, [1, row_pad])
        amax_reduce = pl.set_validshape(amax_reduce, 1, row_pad)
        amax_tmp = pl.create_tile([row_pad, row_pad], dtype=pl.FP32)
        xg_amax = pl.row_max(amax_reduce, amax_tmp)
        xg_amax = pl.set_validshape(pl.reshape(xg_amax, [1, row_pad]), 1, 1)
        amax_eps = pl.tile.full([1, row_pad], dtype=pl.FP32, value=int8_amax_eps)
        amax_eps = pl.set_validshape(amax_eps, 1, 1)
        xg_amax = pl.maximum(xg_amax, amax_eps)
        # quant scale = int8_scale_max / amax(xg); dequant scale rides inv_rms.
        scale_max = pl.tile.full([1, row_pad], dtype=pl.FP32, value=int8_scale_max)
        scale_max = pl.set_validshape(scale_max, 1, 1)
        xg_sq = pl.div(scale_max, xg_amax)
        xg_dequant_scale = pl.mul(xg_amax, 1.0 / int8_scale_max)
        x_norm_dequant_scale = pl.mul(xg_dequant_scale, inv_rms)
        pl.tile.store(x_norm_dequant_scale, [tok, 0], x_norm_scale, shapes=[1, 1])
        pl.tile.store(xg_sq, [tok, 0], xn_scale_buf, shapes=[1, 1])

    # Per-token symmetric INT8 quant of xg: scale precomputed in ffn_norm. inv_rms
    # cancels here (symmetric quant is invariant to a positive per-token scalar),
    # so x_norm_i8 = quant(xg). Early resolution lets the shared-expert chain
    # pre-stage before dispatch_push.
    for t0 in pl.parallel(0, active_gate_tokens, t_tile):
        with pl.at(
            level=pl.Level.CORE_GROUP,
            name_hint="x_norm_quant",
            allow_early_resolve=True,
        ):
            xn_sq_col = xn_scale_buf[t0 : t0 + t_tile, 0:1]
            for xq_b_k in pl.pipeline(0, d, quant_tile, stage=2):
                xn_q_i8 = int8_quant_ladder_shim(
                    xg_buf[t0 : t0 + t_tile, xq_b_k : xq_b_k + quant_tile],
                    xn_sq_col,
                )
                x_norm_i8[t0 : t0 + t_tile, xq_b_k : xq_b_k + quant_tile] = xn_q_i8

    # Pre-route setup: zero the inactive-token outputs and NEG_INF the biased pad
    # columns so the sort ranks pad experts last. Route write-backs are guarded to
    # active tokens, so the inactive-zero can run here rather than post-route.
    with pl.at(level=pl.Level.CORE_GROUP, name_hint="gate_pre_route"):
        for zt in pl.range(t):
            if zt >= active_tokens:
                pl.write(x_norm_scale, [zt, 0], pl.cast(0.0, pl.FP32))
                for zk in pl.range(topk):
                    pl.write(indices, [zt, zk], pl.cast(0, pl.INT32))
                    pl.write(weights, [zt, zk], pl.cast(0.0, pl.FP32))
        if n_experts < score_pad:
            biased_scores_buf[:, n_experts:score_pad] = \
                pl.full([t_pad, score_pad - n_experts], dtype=pl.FP32, value=fp32_neg_inf)

    # Gate matmul + post: x_norm @ gate_w.t → sqrt(softplus(logits)) (+bias).
    # Fan the matmul over expert columns so each block computes a [gate_m_tile,
    # gate_n_tile] slice on its own core; token-tile is the dynamic dim, so it
    # stays outermost and // % divide by the compile-time GATE_N_BLOCKS.
    GATE_N_BLOCKS = n_experts // gate_n_tile
    for gb_idx in pl.spmd(active_gate_tiles * GATE_N_BLOCKS, name_hint="gate", allow_early_resolve=True):
        tg = gb_idx // GATE_N_BLOCKS
        nb = gb_idx % GATE_N_BLOCKS
        t1 = tg * gate_m_tile
        n0 = nb * gate_n_tile
        gp_bias_row = pl.reshape(gate_bias[n0 : n0 + gate_n_tile], [1, gate_n_tile])
        gate_logits_tile = pl.create_tensor([gate_m_tile, gate_n_tile], dtype=pl.FP32)
        for kb in pl.pipeline(0, d // gate_d_tile, stage=2):
            gd_kd = kb * gate_d_tile
            gd_x = xg_buf[t1 : t1 + gate_m_tile, gd_kd : gd_kd + gate_d_tile]
            gd_w = gate_w[n0 : n0 + gate_n_tile, gd_kd : gd_kd + gate_d_tile]
            if gd_kd == 0:
                gate_logits_tile = pl.matmul(gd_x, gd_w, out_dtype=pl.FP32, b_trans=True)
            else:
                gate_logits_tile = pl.matmul_acc(gate_logits_tile, gd_x, gd_w, b_trans=True)
        # xg omitted inv_rms; logits = inv_rms * (xg @ gate_w.t). Per-token row-scale.
        gate_logits_tile = pl.row_expand_mul(gate_logits_tile, inv_rms_buf[t1 : t1 + gate_m_tile, 0:1])
        gp_relu = pl.maximum(gate_logits_tile, 0.0)
        gp_abs = pl.maximum(gate_logits_tile, pl.neg(gate_logits_tile))
        gp_softplus_log = pl.add(gp_relu, pl.log(pl.add(pl.exp(pl.neg(gp_abs)), 1.0)))
        gp_neg_floor_mask = pl.minimum(pl.maximum(pl.sub(pl.neg(gate_logits_tile), 10.0), 0.0), 1.0)
        gp_neg_floor = pl.mul(gp_neg_floor_mask, pl.exp(pl.minimum(gate_logits_tile, 0.0)))
        gp_softplus = pl.maximum(gp_softplus_log, gp_neg_floor)
        gp_score = pl.sqrt(gp_softplus)
        route_scores_buf[t1 : t1 + gate_m_tile, n0 : n0 + gate_n_tile] = gp_score
        if layer_id >= n_hash_layers:
            gp_bias = pl.col_expand_mul(pl.full([gate_m_tile, gate_n_tile], dtype=pl.FP32, value=1.0), gp_bias_row)
            gp_biased = pl.add(gp_score, gp_bias)
            biased_scores_buf[t1 : t1 + gate_m_tile, n0 : n0 + gate_n_tile] = gp_biased

    active_route_tiles = (active_tokens + gate_t_tile - 1) // gate_t_tile
    # Hash layers index via tid2eid[input_ids]; score layers sort+gather.
    if layer_id < n_hash_layers:
        for th_idx in pl.spmd(active_route_tiles, name_hint="route_hash", allow_early_resolve=True):
            t1 = th_idx * gate_t_tile
            # eids from tid2eid[input_ids]: scalar lookup (dynamic row index) into a
            # Tensor. tid2eid row load hits the 32B tile floor (topk*4=24B), so the
            # index build stays scalar; the score fetch is a batched gather below.
            # Tail [topk, topk_pad) zeroed so fillpad drops it from the sum.
            hs_idx_tile = pl.create_tensor([gate_t_tile, topk_pad], dtype=pl.INT32)
            for hs_tt in pl.range(gate_t_tile):
                hs_token = pl.cast(pl.read(input_ids, [t1 + hs_tt]), pl.INDEX)
                for hs_k in pl.range(topk):
                    pl.write(hs_idx_tile, [hs_tt, hs_k], pl.read(tid2eid, [hs_token, hs_k]))
                for hs_pad_k in pl.range(topk, topk_pad):
                    pl.write(hs_idx_tile, [hs_tt, hs_pad_k], pl.cast(0, pl.INT32))
            # Batched score gather (replaces per-eid scalar reads); set_validshape +
            # fillpad zero the [topk, topk_pad) tail so row_sum sees only topk.
            local_scores = pl.create_tensor([gate_t_tile, score_pad], dtype=pl.FP32)
            local_scores[:, :] = route_scores_buf[t1 : t1 + gate_t_tile, :]
            gather_all = pl.gather(local_scores, dim=-1, index=hs_idx_tile)
            gather_valid = pl.set_validshape(gather_all, gate_t_tile, topk)
            hs_vals_pad = pl.fillpad(gather_valid, pad_value=pl.PadValue.zero)
            # Copy to dodge the tensor_view-vs-ptr SSA conflict between the gather
            # and the scalar pl.read below (pypto #1493).
            hs_idx_read = pl.create_tensor([gate_t_tile, topk_pad], dtype=pl.INT32)
            hs_idx_read[:, :] = hs_idx_tile[:, :]
            hs_denom = pl.reshape(pl.row_sum(hs_vals_pad), [gate_t_tile, 1])
            hs_weights_pad = pl.mul(pl.row_expand_div(hs_vals_pad, hs_denom), route_scale)
            for hs_wt_tt in pl.range(gate_t_tile):
                if t1 + hs_wt_tt < active_tokens:
                    for hs_wt_k in pl.range(topk):
                        pl.write(indices, [t1 + hs_wt_tt, hs_wt_k], pl.read(hs_idx_read, [hs_wt_tt, hs_wt_k]))
                        pl.write(weights, [t1 + hs_wt_tt, hs_wt_k], pl.read(hs_weights_pad, [hs_wt_tt, hs_wt_k]))
    else:
        for ts_idx in pl.spmd(active_route_tiles, name_hint="route_sort", allow_early_resolve=True):
            t1 = ts_idx * gate_t_tile
            # topk_idx_tile stays Tensor (created here, not a pl.full Tile) so
            # the batched pl.gather below accepts it — Tile-against-Tensor src
            # is rejected.
            topk_idx_tile = pl.create_tensor([gate_t_tile, topk_pad], dtype=pl.INT32)
            # ptoas pto.tmrgsort requires src rows == 1; sort path iterates
            # row-by-row. sort32: [1,256]→[1,512] (8 runs of 64). mrgsort
            # format1 4-way: 8→2 runs of 256. format2 2-way: 2→1 run of 512.
            for sr_tt in pl.range(gate_t_tile):
                sr_row = biased_scores_buf[t1 + sr_tt : t1 + sr_tt + 1, :]
                sr_idx_init = pl.arange(0, [1, score_pad], dtype=pl.UINT32)
                sr_sorted = pl.sort32(sr_row, sr_idx_init)
                sr_sorted = pl.mrgsort(sr_sorted, block_len=64)
                sr_sorted = pl.mrgsort(sr_sorted[:, 0:256], sr_sorted[:, 256:512])
                sr_pairs = sr_sorted[:, 0:sort_pad]
                sr_i = pl.gather(sr_pairs, mask_pattern=pl.tile.MaskPattern.P1010, output_dtype=pl.INT32)
                topk_idx_tile[sr_tt : sr_tt + 1, :] = sr_i
            # Batched gather; set_validshape+fillpad zeros the [topk, topk_pad)
            # tail so the normalize sum below sees only real topk entries.
            local_scores = pl.create_tensor([gate_t_tile, score_pad], dtype=pl.FP32)
            local_scores[:, :] = route_scores_buf[t1 : t1 + gate_t_tile, :]
            gather_all = pl.gather(local_scores, dim=-1, index=topk_idx_tile)
            gather_valid = pl.set_validshape(gather_all, gate_t_tile, topk)
            topk_vals_pad = pl.fillpad(gather_valid, pad_value=pl.PadValue.zero)
            # Copy topk_idx_tile to dodge the tensor_view-vs-ptr SSA conflict
            # between sort's slice-assign and scalar pl.read (pypto #1493).
            topk_idx_read = pl.create_tensor([gate_t_tile, topk_pad], dtype=pl.INT32)
            topk_idx_read[:, :] = topk_idx_tile[:, :]
            nm_denom = pl.reshape(pl.row_sum(topk_vals_pad), [gate_t_tile, 1])
            nm_weights_pad = pl.mul(pl.row_expand_div(topk_vals_pad, nm_denom), route_scale)
            for nm_tt in pl.range(gate_t_tile):
                if t1 + nm_tt < active_tokens:
                    for nm_k in pl.range(topk):
                        pl.write(indices, [t1 + nm_tt, nm_k], pl.read(topk_idx_read, [nm_tt, nm_k]))
                        pl.write(weights, [t1 + nm_tt, nm_k], pl.read(nm_weights_pad, [nm_tt, nm_k]))

    return


@pl.jit
def gate_test(
    x_mixed: pl.Tensor[[T, D], pl.BF16],
    norm_w: pl.Tensor[[D], pl.BF16],
    gate_w: pl.Tensor[[N_EXPERTS, D], pl.FP32],
    gate_bias: pl.Tensor[[N_EXPERTS], pl.FP32],
    layer_id: pl.Scalar[pl.INT32],
    num_tokens: pl.Scalar[pl.INT32],
    tid2eid: pl.Tensor[[VOCAB, TOPK], pl.INT32],
    input_ids: pl.Tensor[[T], pl.INT64],
    x_norm_i8: pl.Out[pl.Tensor[[T, D], pl.INT8]],
    x_norm_scale: pl.Out[pl.Tensor[[T, 1], pl.FP32]],
    indices: pl.Out[pl.Tensor[[T, TOPK], pl.INT32]],
    weights: pl.Out[pl.Tensor[[T, TOPK], pl.FP32]],
):
    gate(
        x_mixed,
        norm_w, gate_w, gate_bias,
        layer_id, num_tokens,
        tid2eid, input_ids,
        x_norm_i8, x_norm_scale, indices, weights,
    )
    return x_norm_i8, x_norm_scale, indices, weights


def _per_token_int8_quant(x_bf16: Any):
    import torch
    x_f32 = x_bf16.float()
    amax = x_f32.abs().amax(dim=-1, keepdim=True).clamp_min(INT8_AMAX_EPS)
    scale_q = INT8_SCALE_MAX / amax
    scaled = x_f32 * scale_q
    x_i8 = torch.round(scaled).to(torch.int32).to(torch.float16).to(torch.int8)
    scale_dq = (1.0 / scale_q).reshape(-1)  # [T]
    return x_i8, scale_dq


def golden_gate_core(tensors: dict[str, Any]):
    import torch

    num_tokens = max(0, min(T, int(tensors.get("num_tokens", T))))

    # FFN RMSNorm, deferred (qwen3-style): xg = bf16(x * gamma), with the
    # per-token inv_rms scalar folded downstream instead of applied per-element.
    x_f = tensors["x_mixed"].float().view(T, D)
    norm_w = tensors["norm_w"].float()
    sq_sum = (x_f * x_f).sum(dim=-1, keepdim=True)
    inv_rms = torch.rsqrt(sq_sum * (1.0 / D) + NORM_EPS)   # [T,1]
    xg = x_f * norm_w.view(1, D)

    # Symmetric INT8 quant of xg: inv_rms cancels in the int8 values (a positive
    # per-token scalar), so it rides only the dequant scale.
    x_norm_i8, scale_dq_g = _per_token_int8_quant(xg)
    x_norm_scale = scale_dq_g.reshape(T, 1) * inv_rms   # inv_rms * amax(xg)/127

    # Gate matmul + sqrtsoftplus router score. logits = inv_rms * (xg @ gate_w.T).
    # Use the log1p stable form, which equals F.softplus while keeping the
    # negative-logit tail alive: the naive log(exp(-|x|)+1) rounds 1+tiny back to
    # 1.0 in fp32 and zeros the tail for logits below ~-16.
    gate_w = tensors["gate_w"].float()
    gate_bias = tensors["gate_bias"].float()
    logits = inv_rms * (xg.float() @ gate_w.T)
    softplus = logits.clamp(min=0) + torch.log1p(torch.exp(-logits.abs()))
    scores = softplus.sqrt()
    biased = scores + gate_bias.view(1, -1)

    # Choose TOPK ids: hash layers take ids from tid2eid[input_ids]; score
    # layers argsort biased (stable to match NPU sort32 deterministic order).
    layer_id = int(tensors["layer_id"])
    if layer_id < N_HASH_LAYERS:
        tid2eid = tensors["tid2eid"]
        input_ids = tensors["input_ids"]
        indices = tid2eid[input_ids.flatten().long()]
    else:
        indices = torch.argsort(-biased, dim=-1, stable=True)[..., :TOPK]

    # Gather unbiased scores, normalize over TOPK, scale by ROUTE_SCALE.
    topk_vals = torch.gather(scores, dim=-1, index=indices.long())
    denom = topk_vals.sum(dim=-1, keepdim=True)
    weights = (topk_vals / denom) * ROUTE_SCALE
    if num_tokens < T:
        x_norm_scale[num_tokens:] = 0
        indices[num_tokens:] = 0
        weights[num_tokens:] = 0

    tensors["x_norm_i8"][:] = x_norm_i8
    tensors["x_norm_scale"][:] = x_norm_scale.reshape(T, 1)
    tensors["indices"][:] = indices.to(torch.int32)
    tensors["weights"][:] = weights.to(torch.float32)


def build_tensor_specs(layer_id: int = 0, num_tokens: int = T) -> list[TensorSpec | ScalarSpec]:
    import torch
    from golden import ScalarSpec, TensorSpec

    def init_x_mixed():
        # Mirror post-RMSNorm activation magnitude (~ N(0, 1)).
        return torch.randn(T, D)
    def init_norm_w():
        return torch.ones(D)
    def init_gate_w():
        return torch.randn(N_EXPERTS, D) / D ** 0.5
    def init_gate_bias():
        return torch.randn(N_EXPERTS) * 0.1
    def init_tid2eid():
        return torch.randint(0, N_EXPERTS, (VOCAB, TOPK), dtype=torch.int32)
    def init_input_ids():
        return torch.randint(0, VOCAB, (T,), dtype=torch.int64)
    return [
        TensorSpec("x_mixed", [T, D], torch.bfloat16, init_value=init_x_mixed),
        TensorSpec("norm_w", [D], torch.bfloat16, init_value=init_norm_w),
        TensorSpec("gate_w", [N_EXPERTS, D], torch.float32, init_value=init_gate_w),
        TensorSpec("gate_bias", [N_EXPERTS], torch.float32, init_value=init_gate_bias),
        ScalarSpec("layer_id", torch.int32, layer_id),
        ScalarSpec("num_tokens", torch.int32, num_tokens),
        TensorSpec("tid2eid", [VOCAB, TOPK], torch.int32, init_value=init_tid2eid),
        TensorSpec("input_ids", [T], torch.int64, init_value=init_input_ids),
        TensorSpec("x_norm_i8", [T, D], torch.int8, is_output=True),
        TensorSpec("x_norm_scale", [T, 1], torch.float32, is_output=True),
        TensorSpec("indices", [T, TOPK], torch.int32, is_output=True),
        TensorSpec("weights", [T, TOPK], torch.float32, is_output=True),
    ]


def gate_tile_prefix_compare(num_tokens: Any, base_cmp: Any):
    active_count = max(0, min(T, int(num_tokens)))
    active_gate_tokens = min(T, ((active_count + GATE_M_TILE - 1) // GATE_M_TILE) * GATE_M_TILE)

    def cmp(actual: Any, expected: Any, **kwargs: Any):
        if active_gate_tokens <= 0:
            return True, ""
        return base_cmp(actual[:active_gate_tokens], expected[:active_gate_tokens], **kwargs)

    cmp.__name__ = f"gate_tile_prefix_compare(active_gate_tokens={active_gate_tokens})"
    return cmp


if __name__ == "__main__":
    import argparse
    from golden import ratio_allclose, run_jit, topk_pair_compare

    parser = argparse.ArgumentParser()
    parser.add_argument("-p", "--platform", type=str, default="a2a3",
                        choices=["a2a3", "a2a3sim", "a5", "a5sim"])
    parser.add_argument("-d", "--device", type=int, default=0)
    parser.add_argument("--layer-id", type=int, default=10)
    parser.add_argument("--num-tokens", type=int, default=T)
    parser.add_argument("--enable-l2-swimlane", type=int, nargs="?", const=1, default=0, choices=(0, 1, 2))
    parser.add_argument("--dump-passes", action="store_true", default=False)
    args = parser.parse_args()

    result = run_jit(
        fn=gate_test,
        specs=build_tensor_specs(layer_id=args.layer_id, num_tokens=args.num_tokens),
        golden_fn=golden_gate_core,
        compile_cfg=dict(dump_passes=args.dump_passes),
        runtime_cfg=dict(
            platform=args.platform,
            device_id=args.device,
            enable_l2_swimlane=args.enable_l2_swimlane,
        ),
        rtol=1e-3,
        atol=1e-3,
        compare_fn={
            "x_norm_i8": gate_tile_prefix_compare(
                args.num_tokens,
                ratio_allclose(atol=1, rtol=0, max_error_ratio=0.001),
            ),
            "indices": topk_pair_compare("weights"),
        },
    )
    if not result.passed:
        if result.error:
            print(result.error)
        raise SystemExit(1)
