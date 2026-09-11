# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""DeepSeek-V4 MoE shared expert compute (decode, EP single-card).

Split out of ``expert_routed.py``: only the shared-expert FFN path lives here.
The routed local experts are computed by ``expert_routed.py``; both kernels
are composed inside ``moe.py``.

The shared expert reuses the per-token INT8 quant already produced by
``gate`` (``x_norm_i8`` + ``x_norm_scale``) — the same INT8 view
that ``dispatch`` packs for the routed path. This avoids a second
amax+rescale of the same tokens.
"""


import pypto.language as pl

from config import (FLASH as M, MOE_TOKENS, INT8_SCALE_MAX, INT8_AMAX_EPS)


# model config — the block's single instantiation below is this module's
# only config read; the kernel itself is a pure function of its contract.
T = MOE_TOKENS
D = M.hidden_size
MOE_INTER = M.moe_intermediate_size
SWIGLU_LIMIT = M.swiglu_limit


@pl.expand
def expert_shared(
    x_local_i8,
    x_local_scale_dq,
    shared_w1,
    shared_w1_scale,
    shared_w3,
    shared_w3_scale,
    shared_w2,
    shared_w2_scale,
    sh,
    swiglu_limit=SWIGLU_LIMIT,
    int8_scale_max=INT8_SCALE_MAX,
    int8_amax_eps=INT8_AMAX_EPS,
):
    """The shared-expert FFN (INT8 W8A8 grouped GEMMs + SwiGLU), as an
    expansion entrance (the body emits at each call site; the flat
    jit-inline ABI is gone — the parameter order matches the historical
    one so existing flat callers bind unchanged).

    Contract: ``x_local_i8``/``x_local_scale_dq`` are the per-token INT8
    activations + dequant scales produced by ``gate`` (``[t, d]`` INT8 /
    ``[t, 1]`` FP32), the weight groups are ``[moe_inter, d]`` /
    ``[moe_inter]`` w1/w3 pairs and ``[d, moe_inter]`` / ``[d]`` w2 (all
    INT8/FP32), and ``sh`` is the ``[t, d]`` BF16 output buffer, written
    whole. The geometry (``t``, ``d``, ``moe_inter``) is read from the
    operands' static shapes. Staged contract: ``t <= 16`` (decode, one
    partial M-tile) or ``t % 16 == 0`` (prefill, fully valid M-tiles).
    """
    t = pl.tensor.static_dim(x_local_i8, 0)
    d = pl.tensor.static_dim(x_local_i8, 1)
    moe_inter = pl.tensor.static_dim(shared_w1, 0)
    # tiling policy (the block's own scheduling decision)
    sh_m_tile = 16
    sh_row_pad = 8
    sh_rows_per_block = 2
    t_pad = ((t + sh_m_tile - 1) // sh_m_tile) * sh_m_tile
    # Decode (t <= sh_m_tile, single partial block) or prefill (t a multiple of
    # sh_m_tile, fully valid blocks); a t that is neither would need a dynamic
    # per-block row count the static valid_shape below can't express.
    assert t <= sh_m_tile or t % sh_m_tile == 0, \
        "expert_shared needs t <= sh_m_tile (decode) or t a multiple of sh_m_tile (prefill)"
    sh_valid_m = t if t < sh_m_tile else sh_m_tile
    n_mtiles = t_pad // sh_m_tile
    assert sh_valid_m % sh_rows_per_block == 0
    k_tile = 512
    inter_k = 512
    mm_inter_tile = 256
    act_inter_tile = 1024
    d_out_tile = 256
    # h_tile_i8 stores use a whole number of a2a3 512-byte L2 cache lines.
    quant_tile = 2048
    d_out_tile_act = 512
    w2_act_inner = 8

    # One M-tile of sh_m_tile rows per iteration (decode: 1 tile, t<=16 rows valid;
    # prefill: t_pad/sh_m_tile fully-valid tiles).
    for mt in pl.parallel(n_mtiles):
        ts0 = mt * sh_m_tile

        gate_i32 = pl.create_tensor([sh_m_tile, moe_inter], dtype=pl.INT32)
        up_i32 = pl.create_tensor([sh_m_tile, moe_inter], dtype=pl.INT32)

        # gate (w1) cube matmul -> INT32 GM accumulator.
        for nb_idx in pl.spmd(
            moe_inter // mm_inter_tile,
            name_hint="sh_gate_mm",
            allow_early_resolve=True,
        ):
            n0 = nb_idx * mm_inter_tile
            gate_acc = pl.create_tensor([sh_m_tile, mm_inter_tile], dtype=pl.INT32)
            for k0 in pl.pipeline(0, d, k_tile, stage=2):
                xs_k = pl.slice(x_local_i8, [sh_m_tile, k_tile], [ts0, k0], valid_shape=[sh_valid_m, k_tile])
                sw1_k = shared_w1[n0 : n0 + mm_inter_tile, k0 : k0 + k_tile]
                if k0 == 0:
                    gate_acc = pl.matmul(xs_k, sw1_k, b_trans=True, out_dtype=pl.INT32)
                else:
                    gate_acc = pl.matmul_acc(gate_acc, xs_k, sw1_k, b_trans=True)
            gate_i32[:, n0 : n0 + mm_inter_tile] = gate_acc

        # up (w3) cube matmul -> INT32 GM accumulator.
        for nb_idx in pl.spmd(
            moe_inter // mm_inter_tile,
            name_hint="sh_up_mm",
            allow_early_resolve=True,
        ):
            n0 = nb_idx * mm_inter_tile
            up_acc = pl.create_tensor([sh_m_tile, mm_inter_tile], dtype=pl.INT32)
            for k0 in pl.pipeline(0, d, k_tile, stage=2):
                xs_k = pl.slice(x_local_i8, [sh_m_tile, k_tile], [ts0, k0], valid_shape=[sh_valid_m, k_tile])
                sw3_k = shared_w3[n0 : n0 + mm_inter_tile, k0 : k0 + k_tile]
                if k0 == 0:
                    up_acc = pl.matmul(xs_k, sw3_k, b_trans=True, out_dtype=pl.INT32)
                else:
                    up_acc = pl.matmul_acc(up_acc, xs_k, sw3_k, b_trans=True)
            up_i32[:, n0 : n0 + mm_inter_tile] = up_acc

        # Each AIV block owns two rows across the full intermediate axis (four
        # blocks for the decode shape). Activation, row-amax, scale, and requant
        # stay in one task so this stage can start alongside dispatch_push.
        h_tile_fp32 = pl.create_tensor([sh_m_tile, moe_inter], dtype=pl.FP32)
        h_tile_i8 = pl.create_tensor(
            [sh_m_tile, moe_inter], dtype=pl.INT8, init_value=0
        )
        h_tile_scale_dq = pl.create_tensor(
            [sh_m_tile, sh_row_pad], dtype=pl.FP32, manual_dep=True
        )
        for row_block in pl.spmd(
            sh_valid_m // sh_rows_per_block,
            name_hint="sh_gate_up_act_q",
            allow_early_resolve=True,
        ):
            row0 = row_block * sh_rows_per_block
            x_scale = pl.slice(
                x_local_scale_dq,
                [sh_row_pad, 1],
                [ts0 + row0, 0],
                valid_shape=[sh_rows_per_block, 1],
            )
            row_amax = pl.full(
                [1, sh_row_pad],
                dtype=pl.FP32,
                value=int8_amax_eps,
            )
            for part in pl.pipeline(0, moe_inter // act_inter_tile, stage=1):
                n0 = part * act_inter_tile
                gate_rows_i32 = pl.slice(
                    gate_i32,
                    [sh_row_pad, act_inter_tile],
                    [row0, n0],
                    valid_shape=[sh_rows_per_block, act_inter_tile],
                )
                up_rows_i32 = pl.slice(
                    up_i32,
                    [sh_row_pad, act_inter_tile],
                    [row0, n0],
                    valid_shape=[sh_rows_per_block, act_inter_tile],
                )
                w1_scale = pl.reshape(
                    shared_w1_scale[n0 : n0 + act_inter_tile],
                    [1, act_inter_tile],
                )
                w3_scale = pl.reshape(
                    shared_w3_scale[n0 : n0 + act_inter_tile],
                    [1, act_inter_tile],
                )
                gate_fp32 = pl.cast(
                    gate_rows_i32, target_type=pl.FP32, mode="none"
                )
                up_fp32 = pl.cast(
                    up_rows_i32, target_type=pl.FP32, mode="none"
                )
                gate_fp32 = pl.col_expand_mul(
                    pl.row_expand_mul(gate_fp32, x_scale), w1_scale
                )
                up_fp32 = pl.col_expand_mul(
                    pl.row_expand_mul(up_fp32, x_scale), w3_scale
                )
                if swiglu_limit > 0.0:
                    gate_fp32 = pl.minimum(gate_fp32, swiglu_limit)
                    up_fp32 = pl.maximum(
                        pl.minimum(up_fp32, swiglu_limit), -swiglu_limit
                    )
                sigmoid = pl.recip(pl.add(pl.exp(pl.neg(gate_fp32)), 1.0))
                gated = pl.mul(pl.mul(gate_fp32, sigmoid), up_fp32)
                chunk_amax = pl.reshape(
                    pl.row_max(pl.abs(gated)), [1, sh_row_pad]
                )
                row_amax = pl.maximum(row_amax, chunk_amax)
                h_tile_fp32[
                    row0 : row0 + sh_rows_per_block,
                    n0 : n0 + act_inter_tile,
                ] = gated[0:sh_rows_per_block, :]

            row_scale_q = pl.div(
                pl.full(
                    [1, sh_row_pad],
                    dtype=pl.FP32,
                    value=int8_scale_max,
                ),
                row_amax,
            )
            row_scale_q_col = pl.reshape(row_scale_q, [sh_row_pad, 1])
            row_scale_dq_col = pl.reshape(
                pl.recip(row_scale_q), [sh_row_pad, 1]
            )
            row_scale_dq = pl.row_expand(
                pl.full(
                    [sh_row_pad, sh_row_pad], dtype=pl.FP32, value=0.0
                ),
                row_scale_dq_col,
            )
            h_tile_scale_dq[
                row0 : row0 + sh_rows_per_block, :
            ] = row_scale_dq[0:sh_rows_per_block, :]
            for q_idx in pl.pipeline(0, moe_inter // quant_tile, stage=1):
                k0 = q_idx * quant_tile
                h_fp32 = pl.slice(
                    h_tile_fp32,
                    [sh_row_pad, quant_tile],
                    [row0, k0],
                    valid_shape=[sh_rows_per_block, quant_tile],
                )
                h_scaled = pl.row_expand_mul(h_fp32, row_scale_q_col)
                h_i32 = pl.cast(h_scaled, target_type=pl.INT32, mode="rint")
                h_fp16 = pl.cast(h_i32, target_type=pl.FP16, mode="round")
                h_tile_i8[
                    row0 : row0 + sh_rows_per_block,
                    k0 : k0 + quant_tile,
                ] = pl.cast(h_fp16, target_type=pl.INT8, mode="trunc")[
                    0:sh_rows_per_block, :
                ]

        # w2 (down) cube matmul -> INT32 GM accumulator.
        y_i32 = pl.create_tensor([sh_m_tile, d], dtype=pl.INT32)
        for db_idx in pl.spmd(
            d // d_out_tile,
            name_hint="sh_w2_mm",
            allow_early_resolve=True,
        ):
            d0 = db_idx * d_out_tile
            y_acc = pl.create_tensor([sh_m_tile, d_out_tile], dtype=pl.INT32)
            for k0 in pl.pipeline(0, moe_inter, inter_k, stage=2):
                hs_k = h_tile_i8[:, k0 : k0 + inter_k]
                sw2_k = shared_w2[
                    d0 : d0 + d_out_tile, k0 : k0 + inter_k
                ]
                if k0 == 0:
                    y_acc = pl.matmul(hs_k, sw2_k, b_trans=True, out_dtype=pl.INT32)
                else:
                    y_acc = pl.matmul_acc(y_acc, hs_k, sw2_k, b_trans=True)
            y_i32[:, d0 : d0 + d_out_tile] = y_acc

        # Dequant w2 output (per-row h scale x per-channel w2 scale) -> BF16.
        for db_idx in pl.spmd(d // (w2_act_inner * d_out_tile_act), name_hint="sh_w2_act"):
            d_base = db_idx * (w2_act_inner * d_out_tile_act)
            h_scale = pl.row_max(h_tile_scale_dq[:, :])
            for dg in pl.pipeline(w2_act_inner, stage=2):
                d0 = d_base + dg * d_out_tile_act
                y_2d_i32 = y_i32[:, d0 : d0 + d_out_tile_act]
                w2_scale_chunk = pl.reshape(shared_w2_scale[d0 : d0 + d_out_tile_act], [1, d_out_tile_act])
                y_2d = pl.cast(y_2d_i32, target_type=pl.FP32, mode="none")
                y_2d = pl.col_expand_mul(
                    pl.row_expand_mul(y_2d, h_scale), w2_scale_chunk
                )
                # Write valid rows straight to the (unpadded) output, mirroring
                # expert_routed's direct recv_y store; no sh_pad round-trip.
                y_bf16 = pl.cast(y_2d, target_type=pl.BF16, mode="rint")
                sh[ts0 : ts0 + sh_valid_m, d0 : d0 + d_out_tile_act] = y_bf16[0:sh_valid_m, :]

    return


@pl.jit
def expert_shared_test(
    x_local_i8: pl.Tensor[[T, D], pl.INT8],
    x_local_scale_dq: pl.Tensor[[T, 1], pl.FP32],
    shared_w1: pl.Tensor[[MOE_INTER, D], pl.INT8],
    shared_w1_scale: pl.Tensor[[MOE_INTER], pl.FP32],
    shared_w3: pl.Tensor[[MOE_INTER, D], pl.INT8],
    shared_w3_scale: pl.Tensor[[MOE_INTER], pl.FP32],
    shared_w2: pl.Tensor[[D, MOE_INTER], pl.INT8],
    shared_w2_scale: pl.Tensor[[D], pl.FP32],
    sh: pl.Out[pl.Tensor[[T, D], pl.BF16]],
):
    expert_shared(
        x_local_i8, x_local_scale_dq,
        shared_w1, shared_w1_scale, shared_w3, shared_w3_scale,
        shared_w2, shared_w2_scale,
        sh,
    )
    return sh


def _int8_quant_per_row(x):
    """Per-row (per-token) INT8 symmetric quant matching v3.2 scope2 Stage 2.6."""
    import torch
    rows = x.float().reshape(-1, x.shape[-1])
    amax = rows.abs().amax(dim=-1, keepdim=True).clamp_min(INT8_AMAX_EPS)
    scale_quant = INT8_SCALE_MAX / amax
    scaled = rows * scale_quant
    out_i8 = torch.round(scaled).to(torch.int32).to(torch.float16).to(torch.int8)
    scale_dequant = 1.0 / scale_quant
    return out_i8.reshape_as(x), scale_dequant.reshape(*x.shape[:-1], 1)


def golden_expert_shared(tensors):
    """Torch reference for the shared expert.

    Input is the per-token INT8 quant produced by gate (shared with
    dispatch / routed expert); we dequant inside to match the kernel's
    dequant-then-matmul pattern."""
    import torch
    import torch.nn.functional as F

    def dequant_w(w_i8, w_scale):
        return w_i8.to(torch.float32) * w_scale.unsqueeze(-1)

    x_local_i8 = tensors["x_local_i8"]                       # [T, D] int8
    x_local_scale_dq = tensors["x_local_scale_dq"].float()   # [T, 1]
    x_local = x_local_i8.float() * x_local_scale_dq
    sw1 = dequant_w(tensors["shared_w1"], tensors["shared_w1_scale"].float())
    sw3 = dequant_w(tensors["shared_w3"], tensors["shared_w3_scale"].float())
    sw2 = dequant_w(tensors["shared_w2"], tensors["shared_w2_scale"].float())

    sh_gate = x_local @ sw1.T
    sh_up = x_local @ sw3.T
    if SWIGLU_LIMIT > 0:
        sh_gate = sh_gate.clamp(max=SWIGLU_LIMIT)
        sh_up = sh_up.clamp(-SWIGLU_LIMIT, SWIGLU_LIMIT)
    sh_h = F.silu(sh_gate) * sh_up
    sh_h_i8, sh_h_sd = _int8_quant_per_row(sh_h)
    sh_h = sh_h_i8.float() * sh_h_sd
    sh = sh_h @ sw2.T

    tensors["sh"][:] = sh.to(torch.bfloat16)


def gen_shared_weight(shape, dequant_std, chan_cv):
    """Synthesize a shared-expert per-channel-symmetric INT8 weight + FP32 scale by
    simulating the real DeepSeek-V4-Flash MXFP8 shared-expert quant grid (e4m3, 128x128-block
    E8M0 scale), then re-quantizing per-output-channel. Unlike routed (MXFP4 -> ~37 discrete
    levels), shared stays near-Gaussian (~200 levels). The coarse 128-block scale does NOT
    flatten the real per-output-channel magnitude spread, so ``chan_cv`` (log-space source-gain
    std) injects it to reproduce the real INT8 scale CV (~0.5 gate/up, ~0.35 down). Per-output-
    channel INT8 is scale-invariant, so the grid sets the level shape and ``dequant_std`` only
    sets the absolute scale magnitude. (routed experts use a different grid -- see
    expert_routed.gen_routed_weight.)

    ``shape`` last dim = reduction (in) dim; leading dims map to the per-output-channel
    scale shape ([out, in] -> scale [out]).
    """
    import torch

    FP8_MAX, TINY = 448.0, 1e-20

    def sim_fp8(W, block=128):   # e4m3 + 128x128-block E8M0 (round-up) scale on (out, in)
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


def build_tensor_specs():
    import torch
    from golden import TensorSpec

    # Pre-quantize x_local once so the i8 / scale specs see consistent values
    # (mirrors what gate produces in the full pipeline).
    x_local_bf16 = torch.randn(T, D, dtype=torch.bfloat16)
    x_local_i8_pre, x_local_sd_pre = _int8_quant_per_row(x_local_bf16)

    # Synthesize (int8, per-channel scale) by simulating the real MXFP8 shared-expert
    # quant grid (gen_shared_weight). chan_cv reproduces the real per-output-channel scale
    # CV (~0.5 gate/up, ~0.35 down) the coarse FP8 block scale leaves behind.
    SHARED_DEQUANT_STD = {"w1": 1.71e-2, "w2": 1.68e-2, "w3": 1.70e-2}
    sw1_i8, sw1_s = gen_shared_weight((MOE_INTER, D), SHARED_DEQUANT_STD["w1"], chan_cv=0.50)
    sw3_i8, sw3_s = gen_shared_weight((MOE_INTER, D), SHARED_DEQUANT_STD["w3"], chan_cv=0.50)
    sw2_i8, sw2_s = gen_shared_weight((D, MOE_INTER), SHARED_DEQUANT_STD["w2"], chan_cv=0.33)

    return [
        TensorSpec("x_local_i8", [T, D], torch.int8, init_value=lambda: x_local_i8_pre),
        TensorSpec("x_local_scale_dq", [T, 1], torch.float32, init_value=lambda: x_local_sd_pre.float()),
        TensorSpec("shared_w1", [MOE_INTER, D], torch.int8, init_value=lambda: sw1_i8),
        TensorSpec("shared_w1_scale", [MOE_INTER], torch.float32, init_value=lambda: sw1_s),
        TensorSpec("shared_w3", [MOE_INTER, D], torch.int8, init_value=lambda: sw3_i8),
        TensorSpec("shared_w3_scale", [MOE_INTER], torch.float32, init_value=lambda: sw3_s),
        TensorSpec("shared_w2", [D, MOE_INTER], torch.int8, init_value=lambda: sw2_i8),
        TensorSpec("shared_w2_scale", [D], torch.float32, init_value=lambda: sw2_s),
        TensorSpec("sh", [T, D], torch.bfloat16, is_output=True),
    ]


if __name__ == "__main__":
    import argparse
    from golden import ratio_reldiff, run_jit

    parser = argparse.ArgumentParser()
    parser.add_argument("-p", "--platform", type=str, default="a2a3",
                        choices=["a2a3", "a2a3sim", "a5", "a5sim"])
    parser.add_argument("-d", "--device", type=int, default=0)
    parser.add_argument("--enable-l2-swimlane", action="store_true", default=False)
    parser.add_argument("--dump-passes", action="store_true", default=False)
    args = parser.parse_args()

    result = run_jit(
        fn=expert_shared_test,
        specs=build_tensor_specs(),
        golden_fn=golden_expert_shared,
        compile_cfg=dict(dump_passes=args.dump_passes),
        runtime_cfg=dict(
            platform=args.platform,
            device_id=args.device,
            enable_l2_swimlane=args.enable_l2_swimlane,
        ),
        rtol=1e-3,
        atol=1e-3,
        compare_fn={
            # BF16 sh, ~1 ULP. Gen weights reproduce real(L21): 0.01% vs 0.004% of points > 1e-3.
            "sh": ratio_reldiff(diff_thd=2e-3, pct_thd=0.01),
        },
    )
    if not result.passed:
        if result.error:
            print(result.error)
        raise SystemExit(1)
