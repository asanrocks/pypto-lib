# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
# ruff: noqa: F401,F403,F405,F821
"""DeepSeek-V4 MTP input projection scaffold.

Mirrors the MTP-only prolog in the official implementation:
``e_proj(enorm(hidden_states)) + h_proj(hnorm(prev_hidden_states))``.

``prev_hidden_states`` and ``hidden_states_out`` use token-major pre-``hc_head``
hidden states with HC lanes: ``[T, HC_MULT, D]``.
"""

import pypto.language as pl

from config import (
    FLASH as M,
    DECODE_BATCH,
    DECODE_SEQ,
    INT8_AMAX_EPS,
    INT8_SCALE_MAX,
    PREFILL_BATCH,
    PREFILL_SEQ,
)


T_DYN = pl.dynamic("T_DYN")  # T = B * S
# model config — the block's single instantiation below is this module's
# only config read; the kernel itself is a pure function of its contract.
# D_CHUNK / D_INV stay module-level because golden/_rms_norm mirrors the
# kernel's chunked sq_sum reduction.
D = M.hidden_size
HC_MULT = M.hc_mult
EPS = M.rms_norm_eps
D_INV = 1.0 / D
D_CHUNK = 128


@pl.expand
def mtp_projection(
    hidden_states,
    prev_hidden_states,
    enorm_w,
    hnorm_w,
    e_proj_w,
    e_proj_w_scale,
    e_proj_smooth,
    h_proj_w,
    h_proj_w_scale,
    h_proj_smooth,
    hidden_states_out,
    eps=EPS,
    int8_scale_max=INT8_SCALE_MAX,
    int8_amax_eps=INT8_AMAX_EPS,
):
    """The MTP input projection block (``e_proj(enorm(h)) + h_proj(hnorm(prev))``),
    as an expansion entrance.

    The body emits at each call site (manual inlining; the flat jit-inline ABI
    is gone — the annotations the ABI used to state are this documentation).
    Contract: ``hidden_states`` is ``[T, d]`` BF16; ``prev_hidden_states`` and
    ``hidden_states_out`` are ``[T, hc_mult, d]`` FP32; the norm weights and
    smooth vectors are ``[d]``; the projection weights are ``[d, d]`` INT8 with
    per-output-row ``[d]`` FP32 scales. ``hc_mult`` and ``d`` are read from
    ``prev_hidden_states``'s static shape. ``T % t_tile == 0``.
    ``hidden_states_out`` is written through a reshape view (the caller's
    binding).
    """
    hc_mult = pl.tensor.static_dim(prev_hidden_states, 1)
    d = pl.tensor.static_dim(prev_hidden_states, 2)  # dim 0 is runtime-dynamic (T_DYN)
    # derived geometry
    hc_dim = hc_mult * d
    d_inv = 1.0 / d
    # tiling policy (the block's own scheduling decision)
    t_tile = 8
    linear_t_tile = 16
    d_chunk = 128
    out_chunk = 128
    quant_chunk = 128
    d_blocks = d // d_chunk
    out_blocks = d // out_chunk
    t_dim = pl.tensor.dim(hidden_states, 0)
    t_linear = ((t_dim + linear_t_tile - 1) // linear_t_tile) * linear_t_tile
    hidden_flat = pl.reshape(hidden_states, [t_dim, d])
    prev_flat = pl.reshape(prev_hidden_states, [t_dim, hc_dim])
    out_flat = pl.reshape(hidden_states_out, [t_dim, hc_dim])
    hidden_norm = pl.create_tensor([t_linear, d], dtype=pl.FP32)
    prev_norm = pl.create_tensor([t_linear, hc_dim], dtype=pl.FP32)
    hidden_i8 = pl.create_tensor([t_linear, d], dtype=pl.INT8)
    prev_i8 = pl.create_tensor([t_linear, hc_dim], dtype=pl.INT8)
    hidden_inv_rms = pl.create_tensor([t_linear, 1], dtype=pl.FP32)
    prev_inv_rms = pl.create_tensor([hc_mult, t_linear], dtype=pl.FP32)
    hidden_amax_parts = pl.create_tensor([d_blocks, t_linear], dtype=pl.FP32)
    prev_amax_parts = pl.create_tensor([hc_mult * d_blocks, t_linear], dtype=pl.FP32)
    hidden_scale_dq = pl.create_tensor([t_linear, 1], dtype=pl.FP32)
    prev_scale_dq = pl.create_tensor([hc_mult, t_linear], dtype=pl.FP32)
    out_pad = pl.create_tensor([t_linear, hc_dim], dtype=pl.FP32)

    for t0 in pl.parallel(0, t_dim, t_tile):
        with pl.at(level=pl.Level.CORE_GROUP, name_hint="mtp_projection_rms"):
            hidden_sq_sum = pl.full([1, t_tile], dtype=pl.FP32, value=0.0)
            for kb in pl.pipeline(d_blocks, stage=2):
                k0 = kb * d_chunk
                hidden_chunk = pl.cast(hidden_flat[t0 : t0 + t_tile, k0 : k0 + d_chunk], target_type=pl.FP32)
                hidden_sq_sum = pl.add(
                    hidden_sq_sum,
                    pl.reshape(pl.row_sum(pl.mul(hidden_chunk, hidden_chunk)), [1, t_tile]),
                )
            hidden_var = pl.add(pl.mul(hidden_sq_sum, d_inv), eps)
            hidden_inv = pl.reshape(pl.rsqrt(hidden_var, high_precision=True), [t_tile, 1])
            hidden_inv_rms = pl.assemble(hidden_inv_rms, hidden_inv, [t0, 0])
            for hc in pl.range(hc_mult):
                prev_sq_sum = pl.full([1, t_tile], dtype=pl.FP32, value=0.0)
                for kb in pl.pipeline(d_blocks, stage=2):
                    k0 = kb * d_chunk
                    prev_k0 = hc * d + k0
                    prev_chunk = prev_flat[t0 : t0 + t_tile, prev_k0 : prev_k0 + d_chunk]
                    prev_sq_sum = pl.add(
                        prev_sq_sum,
                        pl.reshape(pl.row_sum(pl.mul(prev_chunk, prev_chunk)), [1, t_tile]),
                    )
                prev_var = pl.add(pl.mul(prev_sq_sum, d_inv), eps)
                prev_inv = pl.reshape(pl.rsqrt(prev_var, high_precision=True), [t_tile, 1])
                prev_inv_rms = pl.assemble(prev_inv_rms, pl.reshape(prev_inv, [1, t_tile]), [hc, t0])

    for t0 in pl.parallel(0, t_dim, t_tile):
        with pl.at(level=pl.Level.CORE_GROUP, name_hint="mtp_projection_norm"):
            hidden_inv = hidden_inv_rms[t0 : t0 + t_tile, 0:1]
            for kb in pl.range(d_blocks):
                k0 = kb * d_chunk
                hidden_chunk = pl.cast(hidden_flat[t0 : t0 + t_tile, k0 : k0 + d_chunk], target_type=pl.FP32)
                enorm = pl.reshape(enorm_w[k0 : k0 + d_chunk], [1, d_chunk])
                e_smooth = pl.reshape(e_proj_smooth[k0 : k0 + d_chunk], [1, d_chunk])
                hidden_norm_tile = pl.col_expand_mul(
                    pl.col_expand_mul(pl.row_expand_mul(hidden_chunk, hidden_inv), enorm),
                    e_smooth,
                )
                hidden_norm = pl.assemble(hidden_norm, hidden_norm_tile, [t0, k0])
                hidden_abs = pl.maximum(hidden_norm_tile, pl.neg(hidden_norm_tile))
                hidden_amax_parts = pl.assemble(
                    hidden_amax_parts, pl.reshape(pl.row_max(hidden_abs), [1, t_tile]), [kb, t0]
                )
                hnorm = pl.reshape(hnorm_w[k0 : k0 + d_chunk], [1, d_chunk])
                h_smooth = pl.reshape(h_proj_smooth[k0 : k0 + d_chunk], [1, d_chunk])
                for hc in pl.range(hc_mult):
                    prev_k0 = hc * d + k0
                    prev_inv = pl.reshape(prev_inv_rms[hc : hc + 1, t0 : t0 + t_tile], [t_tile, 1])
                    prev_chunk = prev_flat[t0 : t0 + t_tile, prev_k0 : prev_k0 + d_chunk]
                    prev_norm_tile = pl.col_expand_mul(
                        pl.col_expand_mul(pl.row_expand_mul(prev_chunk, prev_inv), hnorm),
                        h_smooth,
                    )
                    prev_norm = pl.assemble(prev_norm, prev_norm_tile, [t0, prev_k0])
                    prev_abs = pl.maximum(prev_norm_tile, pl.neg(prev_norm_tile))
                    prev_amax_parts = pl.assemble(
                        prev_amax_parts,
                        pl.reshape(pl.row_max(prev_abs), [1, t_tile]),
                        [hc * d_blocks + kb, t0],
                    )

    for t0 in pl.parallel(0, t_dim, t_tile):
        with pl.at(level=pl.Level.CORE_GROUP, name_hint="mtp_projection_quant"):
            hidden_amax = pl.full([1, t_tile], dtype=pl.FP32, value=int8_amax_eps)
            for ab in pl.range(d_blocks):
                hidden_amax = pl.maximum(hidden_amax, hidden_amax_parts[ab : ab + 1, t0 : t0 + t_tile])
            hidden_sq_row = pl.div(pl.full([1, t_tile], dtype=pl.FP32, value=int8_scale_max), hidden_amax)
            hidden_scale_dq = pl.assemble(
                hidden_scale_dq, pl.reshape(pl.recip(hidden_sq_row), [t_tile, 1]), [t0, 0]
            )
            hidden_sq_col = pl.reshape(hidden_sq_row, [t_tile, 1])
            for k0 in pl.range(0, d, quant_chunk):
                hidden_q_f32 = hidden_norm[t0 : t0 + t_tile, k0 : k0 + quant_chunk]
                hidden_q_i32 = pl.cast(
                    pl.row_expand_mul(hidden_q_f32, hidden_sq_col), target_type=pl.INT32, mode="rint"
                )
                hidden_q_half = pl.cast(hidden_q_i32, target_type=pl.FP16, mode="round")
                hidden_i8 = pl.assemble(
                    hidden_i8, pl.cast(hidden_q_half, target_type=pl.INT8, mode="trunc"), [t0, k0]
                )
            for hc in pl.range(hc_mult):
                prev_amax = pl.full([1, t_tile], dtype=pl.FP32, value=int8_amax_eps)
                for ab in pl.range(d_blocks):
                    prev_amax = pl.maximum(
                        prev_amax,
                        prev_amax_parts[hc * d_blocks + ab : hc * d_blocks + ab + 1, t0 : t0 + t_tile],
                    )
                prev_sq_row = pl.div(pl.full([1, t_tile], dtype=pl.FP32, value=int8_scale_max), prev_amax)
                prev_scale_dq = pl.assemble(
                    prev_scale_dq, pl.reshape(pl.recip(prev_sq_row), [1, t_tile]), [hc, t0]
                )
                prev_sq_col = pl.reshape(prev_sq_row, [t_tile, 1])
                for k0 in pl.range(0, d, quant_chunk):
                    prev_k0 = hc * d + k0
                    prev_q_f32 = prev_norm[t0 : t0 + t_tile, prev_k0 : prev_k0 + quant_chunk]
                    prev_q_i32 = pl.cast(
                        pl.row_expand_mul(prev_q_f32, prev_sq_col), target_type=pl.INT32, mode="rint"
                    )
                    prev_q_half = pl.cast(prev_q_i32, target_type=pl.FP16, mode="round")
                    prev_i8 = pl.assemble(
                        prev_i8, pl.cast(prev_q_half, target_type=pl.INT8, mode="trunc"), [t0, prev_k0]
                    )
    for t0 in pl.parallel(0, t_linear, linear_t_tile):
        for nb in pl.parallel(0, out_blocks, 1):
            with pl.at(level=pl.Level.CORE_GROUP, name_hint="mtp_projection_linear"):
                n0 = nb * out_chunk
                hidden_a0 = hidden_i8[t0 : t0 + linear_t_tile, 0:d_chunk]
                e_w0 = e_proj_w[n0 : n0 + out_chunk, 0:d_chunk]
                hidden_acc = pl.matmul(hidden_a0, e_w0, b_trans=True, out_dtype=pl.INT32)
                for kb in pl.pipeline(1, d_blocks, stage=2):
                    k0 = kb * d_chunk
                    hidden_a = hidden_i8[t0 : t0 + linear_t_tile, k0 : k0 + d_chunk]
                    e_w = e_proj_w[n0 : n0 + out_chunk, k0 : k0 + d_chunk]
                    hidden_acc = pl.matmul_acc(hidden_acc, hidden_a, e_w, b_trans=True)
                e_scale = pl.reshape(e_proj_w_scale[n0 : n0 + out_chunk], [1, out_chunk])
                hidden_deq = pl.col_expand_mul(
                    pl.row_expand_mul(
                        pl.cast(hidden_acc, target_type=pl.FP32, mode="none"),
                        hidden_scale_dq[t0 : t0 + linear_t_tile, 0:1],
                    ),
                    e_scale,
                )
                h_w0 = h_proj_w[n0 : n0 + out_chunk, 0:d_chunk]
                h_scale = pl.reshape(h_proj_w_scale[n0 : n0 + out_chunk], [1, out_chunk])
                for hc in pl.range(hc_mult):
                    prev_base = hc * d
                    prev_out = prev_base + n0
                    prev_a0 = prev_i8[t0 : t0 + linear_t_tile, prev_base : prev_base + d_chunk]
                    prev_acc = pl.matmul(prev_a0, h_w0, b_trans=True, out_dtype=pl.INT32)
                    for kb in pl.pipeline(1, d_blocks, stage=2):
                        k0 = kb * d_chunk
                        prev_k0 = prev_base + k0
                        prev_a = prev_i8[t0 : t0 + linear_t_tile, prev_k0 : prev_k0 + d_chunk]
                        h_w = h_proj_w[n0 : n0 + out_chunk, k0 : k0 + d_chunk]
                        prev_acc = pl.matmul_acc(prev_acc, prev_a, h_w, b_trans=True)
                    prev_deq = pl.col_expand_mul(
                        pl.row_expand_mul(
                            pl.cast(prev_acc, target_type=pl.FP32, mode="none"),
                            pl.reshape(
                                prev_scale_dq[hc : hc + 1, t0 : t0 + linear_t_tile], [linear_t_tile, 1]
                            ),
                        ),
                        h_scale,
                    )
                    acc = pl.add(hidden_deq, prev_deq)
                    out_pad = pl.assemble(out_pad, acc, [t0, prev_out])

    with pl.at(level=pl.Level.CORE_GROUP, name_hint="mtp_projection_output"):
        for t0 in pl.pipeline(0, t_dim, t_tile, stage=2):
            for hc in pl.range(hc_mult):
                out_base = hc * d
                for n0 in pl.range(0, d, out_chunk):
                    out_flat[t0 : t0 + t_tile, out_base + n0 : out_base + n0 + out_chunk] = out_pad[
                        t0 : t0 + t_tile,
                        out_base + n0 : out_base + n0 + out_chunk,
                    ]

    # The trailing reshape rebind is deliberately kept (dead): the jit-inline
    # baseline's equivalent let survives the parity cleanup prefix even in a
    # discard context, so dropping it here would diverge the canonical forms.
    hidden_states_out = pl.reshape(out_flat, [t_dim, hc_mult, d])
    return


@pl.jit
def mtp_projection_test(
    hidden_states: pl.Tensor[[T_DYN, D], pl.BF16],
    prev_hidden_states: pl.Tensor[[T_DYN, HC_MULT, D], pl.FP32],
    enorm_w: pl.Tensor[[D], pl.FP32],
    hnorm_w: pl.Tensor[[D], pl.FP32],
    e_proj_w: pl.Tensor[[D, D], pl.INT8],
    e_proj_w_scale: pl.Tensor[[D], pl.FP32],
    e_proj_smooth: pl.Tensor[[D], pl.FP32],
    h_proj_w: pl.Tensor[[D, D], pl.INT8],
    h_proj_w_scale: pl.Tensor[[D], pl.FP32],
    h_proj_smooth: pl.Tensor[[D], pl.FP32],
    hidden_states_out: pl.Out[pl.Tensor[[T_DYN, HC_MULT, D], pl.FP32]],
):
    hidden_states.bind_dynamic(0, T_DYN)
    prev_hidden_states.bind_dynamic(0, T_DYN)
    hidden_states_out.bind_dynamic(0, T_DYN)
    mtp_projection(
        hidden_states,
        prev_hidden_states,
        enorm_w,
        hnorm_w,
        e_proj_w,
        e_proj_w_scale,
        e_proj_smooth,
        h_proj_w,
        h_proj_w_scale,
        h_proj_smooth,
        hidden_states_out,
    )


def _rms_norm(x, weight):
    import torch

    shape = x.shape
    x_2d = x.reshape(-1, D).float()
    sq_sum = torch.zeros(x_2d.shape[0], 1, dtype=torch.float32)
    for k0 in range(0, D, D_CHUNK):
        x_chunk = x_2d[:, k0 : k0 + D_CHUNK]
        sq_sum += (x_chunk * x_chunk).sum(dim=1, keepdim=True)
    inv = torch.rsqrt(sq_sum * D_INV + EPS)
    return (x_2d * inv * weight.float().view(1, D)).reshape(shape)


def golden_mtp_projection(tensors):
    import torch

    hidden_states = _rms_norm(tensors["hidden_states"], tensors["enorm_w"]) * tensors["e_proj_smooth"].float()
    prev_hidden_states = (
        _rms_norm(tensors["prev_hidden_states"], tensors["hnorm_w"]) * tensors["h_proj_smooth"].float()
    )
    hidden_i8, hidden_scale = _quantize_rows(hidden_states.float())
    prev_i8, prev_scale = _quantize_rows(prev_hidden_states.float())
    hidden_e = hidden_i8.to(torch.int32).matmul(tensors["e_proj_w"].to(torch.int32).t()).float()
    hidden_e = hidden_e * hidden_scale * tensors["e_proj_w_scale"].float().view(1, D)
    hidden_h = prev_i8.to(torch.int32).matmul(tensors["h_proj_w"].to(torch.int32).t()).float()
    hidden_h = hidden_h * prev_scale * tensors["h_proj_w_scale"].float().view(1, 1, D)
    tensors["hidden_states_out"][:] = (hidden_e.unsqueeze(1) + hidden_h).to(torch.float32)


def _quantize_rows(x):
    import torch

    amax = x.abs().amax(dim=-1, keepdim=True).clamp_min(INT8_AMAX_EPS)
    scale_quant = INT8_SCALE_MAX / amax
    x_i32 = torch.round(x * scale_quant).to(torch.int32)
    x_i32 = torch.clamp(x_i32, -int(INT8_SCALE_MAX), int(INT8_SCALE_MAX))
    return x_i32.to(torch.float16).to(torch.int8), 1.0 / scale_quant


def _quantize_weight_per_out(w):
    import torch

    amax = w.float().abs().amax(dim=-1).clamp_min(INT8_AMAX_EPS)
    scale_quant = INT8_SCALE_MAX / amax
    w_i32 = torch.round(w.float() * scale_quant.view(-1, 1)).to(torch.int32)
    w_i32 = torch.clamp(w_i32, -int(INT8_SCALE_MAX), int(INT8_SCALE_MAX))
    return w_i32.to(torch.float16).to(torch.int8), 1.0 / scale_quant


def build_tensor_specs(batch=DECODE_BATCH, seq=DECODE_SEQ):
    import torch
    from golden import TensorSpec

    t = batch * seq

    def init_proj_pair():
        w = (0.25 * torch.rand(D, D) / D**0.5).to(torch.bfloat16)
        return _quantize_weight_per_out(w)

    e_proj_cache = None
    h_proj_cache = None

    def init_e_proj_w():
        nonlocal e_proj_cache
        e_proj_cache = init_proj_pair()
        return e_proj_cache[0]

    def init_e_proj_w_scale():
        nonlocal e_proj_cache
        if e_proj_cache is None:
            e_proj_cache = init_proj_pair()
        return e_proj_cache[1].float()

    def init_h_proj_w():
        nonlocal h_proj_cache
        h_proj_cache = init_proj_pair()
        return h_proj_cache[0]

    def init_h_proj_w_scale():
        nonlocal h_proj_cache
        if h_proj_cache is None:
            h_proj_cache = init_proj_pair()
        return h_proj_cache[1].float()

    return [
        TensorSpec("hidden_states", [t, D], torch.bfloat16, init_value=lambda: torch.randn(t, D)),
        TensorSpec(
            "prev_hidden_states",
            [t, HC_MULT, D],
            torch.float32,
            init_value=lambda: torch.randn(t, HC_MULT, D),
        ),
        TensorSpec("enorm_w", [D], torch.float32, init_value=lambda: torch.ones(D)),
        TensorSpec("hnorm_w", [D], torch.float32, init_value=lambda: torch.ones(D)),
        TensorSpec("e_proj_w", [D, D], torch.int8, init_value=init_e_proj_w),
        TensorSpec("e_proj_w_scale", [D], torch.float32, init_value=init_e_proj_w_scale),
        TensorSpec("e_proj_smooth", [D], torch.float32, init_value=lambda: torch.ones(D)),
        TensorSpec("h_proj_w", [D, D], torch.int8, init_value=init_h_proj_w),
        TensorSpec("h_proj_w_scale", [D], torch.float32, init_value=init_h_proj_w_scale),
        TensorSpec("h_proj_smooth", [D], torch.float32, init_value=lambda: torch.ones(D)),
        TensorSpec("hidden_states_out", [t, HC_MULT, D], torch.float32, is_output=True),
    ]


if __name__ == "__main__":
    import argparse
    import torch
    from golden import ratio_allclose, run_jit

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "-p", "--platform", type=str, default="a2a3", choices=["a2a3", "a2a3sim", "a5", "a5sim"]
    )
    parser.add_argument("-d", "--device", type=int, default=0)
    parser.add_argument("--mode", choices=["decode", "prefill", "all"], default="all")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--enable-l2-swimlane", action="store_true", default=False)
    parser.add_argument("--dump-passes", action="store_true", default=False)
    args = parser.parse_args()
    torch.manual_seed(args.seed)

    modes = {
        "decode": (DECODE_BATCH, DECODE_SEQ),
        "prefill": (PREFILL_BATCH, PREFILL_SEQ),
    }
    for mode in modes if args.mode == "all" else [args.mode]:
        batch, seq = modes[mode]
        result = run_jit(
            fn=mtp_projection_test,
            specs=build_tensor_specs(batch, seq),
            golden_fn=golden_mtp_projection,
            compile_cfg=dict(dump_passes=args.dump_passes),
            runtime_cfg=dict(
                platform=args.platform,
                device_id=args.device,
                enable_l2_swimlane=args.enable_l2_swimlane,
            ),
            rtol=1e-3,
            atol=1e-3,
            compare_fn={
                # Raw MTP projection adds two W8A8 terms before the next block's
                # normalization, so near-zero cancellation leaves more relative
                # outliers than qkv_proj_rope's post-RMSNorm q/kv outputs.
                "hidden_states_out": ratio_allclose(atol=1e-3, rtol=1e-3, max_error_ratio=0.05),
            },
        )
        if not result.passed:
            if result.error:
                print(result.error)
            raise SystemExit(1)
