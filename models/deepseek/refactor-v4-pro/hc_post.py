# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""DeepSeek-V4 Hyper-Connections post-mix (dynamic shape): combines a sublayer
output with its hc-residual into the next hc-stack via post and comb weights.
Supports both decode and prefill batch/sequence sizes via dynamic-shape tensors."""

# ``hc_post`` processes a dynamic tensor whose rows are all valid (decode/MoE).
# ``hc_post_prefill`` processes only the active prefix of a static prefill tensor
# and deterministically zero-fills its inactive tail.

from typing import Any
import pypto.language as pl
from golden import TensorSpec

from config import DECODE_BATCH, DECODE_SEQ, PREFILL_BATCH, PREFILL_SEQ

# Dynamic shape variables.
from geometry import (
    D,
    HC_MULT,
)

T_DYN = pl.dynamic("T_DYN")  # T = B * S

# model config

# tiling
T_TILE = 4
INACTIVE_FILL_T_TILE = 16
INACTIVE_FILL_D_TILE = 256
assert (DECODE_BATCH * DECODE_SEQ) % T_TILE == 0
assert (PREFILL_BATCH * PREFILL_SEQ) % T_TILE == 0


@pl.expand
def hc_post(x: pl.Tensor[[T_DYN, D], pl.BF16], residual: pl.Tensor[[T_DYN, HC_MULT, D], pl.FP32], post: pl.Tensor[[T_DYN, HC_MULT], pl.FP32], comb: pl.Tensor[[T_DYN, HC_MULT * HC_MULT], pl.FP32], y: pl.Tensor[[T_DYN, HC_MULT, D], pl.FP32], t_tile: int =T_TILE):
    """Combine a sublayer output with its hc-residual (post-mix), decode form.

    Contract: ``x`` is ``[T, d]`` BF16; ``residual``/``y`` are ``[T, hc_mult, d]``
    FP32; ``post`` is ``[T, hc_mult]``; ``comb`` is ``[T, hc_mult * hc_mult]``
    (row-major ``in_h * hc_mult + out_h``). ``T % t_tile == 0``. The geometry
    (``hc_mult``, ``d``) is read from ``residual``'s static shape; the token
    extent stays a staged runtime dim; tiling is a host knob. ``hc_dim`` is
    derived (``hc_mult * d``), never captured.
    """
    hc_mult = pl.tensor.static_dim(residual, 1)
    d = pl.tensor.static_dim(residual, 2)
    hc_dim = hc_mult * d
    t_dim = pl.tensor.dim(x, 0)

    residual_flat = pl.reshape(residual, [t_dim, hc_dim])
    y_flat = pl.reshape(y, [t_dim, hc_dim])

    for block in pl.spmd((t_dim // t_tile) * hc_mult, name_hint="hc_post"):
        token_block = block // hc_mult
        out_h = block % hc_mult
        t0 = token_block * t_tile
        for t in pl.pipeline(t0, t0 + t_tile, stage=2):
            post_w = pl.read(post, [t, out_h])
            x_row = pl.cast(x[t : t + 1, 0:d], target_type=pl.FP32)
            y_row = pl.mul(x_row, post_w)
            for in_h in pl.pipeline(hc_mult, stage=4):
                comb_w = pl.read(comb, [t, in_h * hc_mult + out_h])
                res_d = in_h * d
                # residual is already FP32 (hc stream is FP32 end-to-end): no cast, read straight.
                res_row = residual_flat[t : t + 1, res_d : res_d + d]
                weighted = pl.mul(res_row, comb_w)
                y_row = pl.add(y_row, weighted)
            # y is FP32 (feeds the next layer's hc_pre directly): no BF16 output cast.
            y_flat[t : t + 1, out_h * d : out_h * d + d] = y_row
    return y


@pl.jit.inline
def hc_post_shim(
    x: pl.Tensor[[T_DYN, D], pl.BF16],
    residual: pl.Tensor[[T_DYN, HC_MULT, D], pl.FP32],
    post: pl.Tensor[[T_DYN, HC_MULT], pl.FP32],
    comb: pl.Tensor[[T_DYN, HC_MULT * HC_MULT], pl.FP32],
    y: pl.Tensor[[T_DYN, HC_MULT, D], pl.FP32],
):
    """The jit-inline ABI hop over the ``hc_post`` expansion.

    A flipped driver's expansion body cannot call another expansion (one
    expansion at a time per trace), but it CAN call a jit-inline callee
    passed as an argument — and that callee's own sub-kernel trace gets a
    fresh expansion context. The tier-2 cleanup prefix inlines this hop
    away, so the net inlined program is the expansion body inside the
    caller. The flat parameters are the historical jit-inline ABI
    verbatim (the ``Out`` direction on ``y`` collapses to a plain ``In``
    view here: the expansion writes through the caller's binding).
    """
    return hc_post(x, residual, post, comb, y)


@pl.expand
def hc_post_prefill(
    x: pl.Tensor[[T_DYN, D], pl.BF16], residual: pl.Tensor[[T_DYN, HC_MULT, D], pl.FP32], post: pl.Tensor[[T_DYN, HC_MULT], pl.FP32], comb: pl.Tensor[[T_DYN, HC_MULT * HC_MULT], pl.FP32], y: pl.Tensor[[T_DYN, HC_MULT, D], pl.FP32], num_tokens: pl.Scalar[pl.INT32],
    t_tile: int =T_TILE,
    fill_t_tile: int =INACTIVE_FILL_T_TILE, fill_d_tile: int =INACTIVE_FILL_D_TILE,
):
    """Prefill post-mix: compute the active prefix, zero-fill the static tail.

    Same contract as ``hc_post`` plus ``num_tokens`` (staged INT32) and the
    inactive-tail fill tiling (``fill_d_tile`` must divide ``d``). The
    geometry (``hc_mult``, ``d``) is read from ``residual``'s static shape.
    """
    hc_mult = pl.tensor.static_dim(residual, 1)
    d = pl.tensor.static_dim(residual, 2)
    hc_dim = hc_mult * d
    t_dim = pl.tensor.dim(x, 0)
    active_tokens = pl.cast(num_tokens, pl.INDEX)
    if active_tokens < 0:
        active_tokens = pl.cast(0, pl.INDEX)
    if active_tokens > t_dim:
        active_tokens = t_dim

    residual_flat = pl.reshape(residual, [t_dim, hc_dim])
    y_flat = pl.reshape(y, [t_dim, hc_dim])
    active_tiles = (active_tokens + t_tile - 1) // t_tile

    if active_tokens > 0:
        for block in pl.spmd(active_tiles * hc_mult, name_hint="hc_post_prefill"):
            token_block = block // hc_mult
            out_h = block % hc_mult
            t0 = token_block * t_tile
            for t in pl.pipeline(t0, t0 + t_tile, stage=2):
                if t < active_tokens:
                    post_w = pl.read(post, [t, out_h])
                    x_row = pl.cast(x[t : t + 1, 0:d], target_type=pl.FP32)
                    y_row = pl.mul(x_row, post_w)
                    for in_h in pl.pipeline(hc_mult, stage=4):
                        comb_w = pl.read(comb, [t, in_h * hc_mult + out_h])
                        res_d = in_h * d
                        res_row = residual_flat[t : t + 1, res_d : res_d + d]
                        y_row = pl.add(y_row, pl.mul(res_row, comb_w))
                    y_flat[t : t + 1, out_h * d : out_h * d + d] = y_row

    inactive_tokens = t_dim - active_tokens
    if inactive_tokens > 0:
        inactive_tiles = (inactive_tokens + fill_t_tile - 1) // fill_t_tile
        for fill_block in pl.spmd(inactive_tiles * hc_mult, name_hint="hc_post_inactive_pad"):
            fill_tile = fill_block // hc_mult
            out_h = fill_block % hc_mult
            fill_t0 = active_tokens + fill_tile * fill_t_tile
            zero = pl.full([1, fill_d_tile], dtype=pl.FP32, value=0.0)
            for fill_dt in pl.range(fill_t_tile):
                fill_t = fill_t0 + fill_dt
                if fill_t < t_dim:
                    for fill_d0 in pl.range(0, d, fill_d_tile):
                        out_d0 = out_h * d + fill_d0
                        y_flat[fill_t : fill_t + 1, out_d0 : out_d0 + fill_d_tile] = zero
    return y


@pl.jit.inline
def hc_post_prefill_shim(
    x: pl.Tensor[[T_DYN, D], pl.BF16],
    residual: pl.Tensor[[T_DYN, HC_MULT, D], pl.FP32],
    post: pl.Tensor[[T_DYN, HC_MULT], pl.FP32],
    comb: pl.Tensor[[T_DYN, HC_MULT * HC_MULT], pl.FP32],
    y: pl.Tensor[[T_DYN, HC_MULT, D], pl.FP32],
    num_tokens: pl.Scalar[pl.INT32],
):
    """The jit-inline ABI hop over the ``hc_post_prefill`` expansion.

    A flipped driver's expansion body cannot call another expansion (one
    expansion at a time per trace), but it CAN call a jit-inline callee
    passed as an argument — and that callee's own sub-kernel trace gets a
    fresh expansion context. The tier-2 cleanup prefix inlines this hop
    away, so the net inlined program is the expansion body inside the
    caller. The flat parameters are the historical jit-inline ABI
    verbatim (the ``Out`` direction on ``y`` collapses to a plain ``In``
    view here: the expansion writes through the caller's binding).

    The call DISCARDS the expansion's value and the shim returns its own
    param: the expansion's discarded value-return materializes as the
    bare-Var ``EvalStmt(y)`` inside this hop's trace, reproducing the
    artifact the inlined jit-inline baseline leaves at the same position
    (a used return would swallow it and land one statement short).
    """
    hc_post_prefill(x, residual, post, comb, y, num_tokens)
    return y


@pl.jit
def hc_post_test(
    x: pl.Tensor[[T_DYN, D], pl.BF16],
    residual: pl.Tensor[[T_DYN, HC_MULT, D], pl.FP32],
    post: pl.Tensor[[T_DYN, HC_MULT], pl.FP32],
    comb: pl.Tensor[[T_DYN, HC_MULT * HC_MULT], pl.FP32],
    y: pl.Out[pl.Tensor[[T_DYN, HC_MULT, D], pl.FP32]],
):
    x.bind_dynamic(0, T_DYN)
    residual.bind_dynamic(0, T_DYN)
    post.bind_dynamic(0, T_DYN)
    comb.bind_dynamic(0, T_DYN)
    y.bind_dynamic(0, T_DYN)

    hc_post(x, residual, post, comb, y)
    return y


def golden_hc_post(tensors: dict[str, Any]):
    """Torch reference, direct port of model.py Block.hc_post 684-687."""
    import torch

    x        = tensors["x"].float()
    residual = tensors["residual"].float()
    post     = tensors["post"].float()
    comb     = tensors["comb"].float().reshape(-1, HC_MULT, HC_MULT)  # [B, S, HC, HC]

    T = x.shape[0]
    y_fp32 = torch.zeros(T, HC_MULT, D, dtype=torch.float32)
    for out_h in range(HC_MULT):
        y_row = x * post[:, out_h:out_h + 1]
        for in_h in range(HC_MULT):
            y_row = y_row + residual[:, in_h, :] * comb[:, in_h, out_h:out_h + 1]
        y_fp32[:, out_h, :] = y_row
    y = y_fp32  # hc residual stream is FP32 end-to-end: no BF16 rounding

    tensors["y"][:] = y


def golden_hc_post_prefill(tensors: dict[str, Any]):
    """Prefill reference: compute active rows and zero the static tail."""
    golden_hc_post(tensors)
    num_tokens = int(tensors["num_tokens"])
    tensors["y"][num_tokens:] = 0


def build_tensor_specs(B: int, S: int) -> list[TensorSpec]:
    import torch
    from golden import TensorSpec

    T = B * S

    def init_x():
        return torch.randn(T, D) * 0.05
    def init_residual():
        return torch.randn(T, HC_MULT, D) * 0.05
    def init_post():
        return 2.0 * torch.sigmoid(torch.randn(T, HC_MULT))
    def init_comb():
        c = torch.rand(B, S, HC_MULT, HC_MULT) + 0.1
        return (c / c.sum(dim=-1, keepdim=True)).reshape(T, HC_MULT * HC_MULT)
    return [
        TensorSpec("x",        [T, D],                    torch.bfloat16, init_value=init_x),
        TensorSpec("residual", [T, HC_MULT, D],           torch.float32,  init_value=init_residual),
        TensorSpec("post",     [T, HC_MULT],              torch.float32,  init_value=init_post),
        TensorSpec("comb",     [T, HC_MULT * HC_MULT],    torch.float32,  init_value=init_comb),
        TensorSpec("y",        [T, HC_MULT, D],           torch.float32,  is_output=True),
    ]


if __name__ == "__main__":
    import argparse
    from golden import run_jit

    MODES = {
        "decode":  (DECODE_BATCH, DECODE_SEQ),
        "prefill": (PREFILL_BATCH, PREFILL_SEQ),
    }

    parser = argparse.ArgumentParser()
    parser.add_argument("-p", "--platform", type=str, default="a2a3",
                        choices=["a2a3", "a2a3sim", "a5", "a5sim"])
    parser.add_argument("-d", "--device", type=int, default=0)
    parser.add_argument("--mode", choices=["decode", "prefill", "all"], default="decode",
                        help="Use decode or prefill batch sizes, or 'all' to test both.")
    parser.add_argument("--enable-l2-swimlane", type=int, nargs="?", const=1, default=0, choices=(0, 1, 2))
    parser.add_argument("--compile-only", action="store_true", default=False)
    parser.add_argument("--dump-passes", action="store_true", default=False)
    args = parser.parse_args()

    modes_to_run = list(MODES.keys()) if args.mode == "all" else [args.mode]

    for mode_name in modes_to_run:
        B, S = MODES[mode_name]
        print(f"--- hc_post {mode_name}: B={B}, S={S} ---")
        result = run_jit(
            fn=hc_post_test,
            specs=build_tensor_specs(B, S),
            golden_fn=golden_hc_post,
            compile_cfg=dict(dump_passes=args.dump_passes),
            runtime_cfg=dict(
                platform=args.platform,
                device_id=args.device,
                enable_l2_swimlane=args.enable_l2_swimlane,
            ),
            rtol=1e-3,
            atol=1e-3,
            compile_only=args.compile_only,
        )
        if not result.passed:
            if result.error:
                print(result.error)
            raise SystemExit(1)
