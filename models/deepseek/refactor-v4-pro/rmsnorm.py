# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""DeepSeek-V4 attention RMSNorm (dynamic shape): normalizes token-major
activations for both decode and prefill attention paths."""

from typing import Any
import pypto.language as pl
from golden import TensorSpec

from config import DECODE_BATCH, DECODE_SEQ, PREFILL_BATCH, PREFILL_SEQ


# Dynamic shape variables.
from geometry import (
    D,
    EPS,
)

T_DYN = pl.dynamic("T_DYN")  # T = B * S


# model config — the block's single instantiation below is this module's
# only config read; the kernel itself is a pure function of its contract.

# tiling defaults (overridable per call site)
D_TILE = 128
T_TILE = 8
assert D % D_TILE == 0, "D must be divisible by D_TILE"
assert (DECODE_BATCH * DECODE_SEQ) % T_TILE == 0
assert (PREFILL_BATCH * PREFILL_SEQ) % T_TILE == 0


@pl.expand
def rms_norm(x: pl.Tensor[[T_DYN, D], pl.BF16], norm_w: pl.Tensor[[D], pl.BF16], x_normed: pl.Tensor[[T_DYN, D], pl.BF16], eps: float =EPS, d_tile: int =D_TILE, t_tile: int =T_TILE):
    """Normalize token-major activations as an expansion entrance.

    Contract: ``x``/``x_normed`` are ``[T, d]``, ``norm_w`` is ``[d]``, all
    BF16, with ``d % d_tile == 0`` and ``T % t_tile == 0``. ``d`` is read
    from ``norm_w``'s static shape; the token extent stays a staged runtime
    dim; tiling is a host knob.
    """
    d = pl.tensor.static_dim(norm_w, 0)
    t_dim = pl.tensor.dim(x, 0)
    # Capture form (not `for ... in pl.spmd`): callers need the producer TaskId to
    # hang a `pl.system.task_dummy` barrier off it and defer non-critical consumers.
    with pl.spmd(t_dim // t_tile, name_hint="rms_norm", allow_early_resolve=True) as rms_tid:
        tg_idx = pl.tile.get_block_idx()
        tg = tg_idx * t_tile
        x_sq_sum = pl.full([1, t_tile], dtype=pl.FP32, value=0.0)
        for rms_db in pl.pipeline(d // d_tile, stage=2):
            rms_d0 = rms_db * d_tile
            rms_x_chunk = pl.cast(x[tg : tg + t_tile, rms_d0 : rms_d0 + d_tile], target_type=pl.FP32)
            x_sq_sum = pl.add(x_sq_sum, pl.reshape(pl.row_sum(pl.mul(rms_x_chunk, rms_x_chunk)), [1, t_tile]))
        x_inv_rms = pl.rsqrt(pl.add(pl.mul(x_sq_sum, 1.0 / d), eps), high_precision=True)
        x_inv_rms_t = pl.reshape(x_inv_rms, [t_tile, 1])
        for apply_db in pl.pipeline(d // d_tile, stage=2):
            apply_d0 = apply_db * d_tile
            apply_x_chunk = pl.cast(x[tg : tg + t_tile, apply_d0 : apply_d0 + d_tile], target_type=pl.FP32)
            norm_w_chunk = pl.cast(pl.reshape(norm_w[apply_d0 : apply_d0 + d_tile], [1, d_tile]), pl.FP32)
            x_normed_chunk = pl.col_expand_mul(pl.row_expand_mul(apply_x_chunk, x_inv_rms_t), norm_w_chunk)
            x_normed[tg : tg + t_tile, apply_d0 : apply_d0 + d_tile] = pl.cast(
                x_normed_chunk,
                target_type=pl.BF16,
                mode="rint",
            )

    return rms_tid


@pl.jit.inline
def rms_norm_shim(
    x: pl.Tensor[[T_DYN, D], pl.BF16],
    norm_w: pl.Tensor[[D], pl.BF16],
    x_normed: pl.Tensor[[T_DYN, D], pl.BF16],
):
    """The jit-inline ABI hop over the ``rms_norm`` expansion.

    A flipped driver's expansion body cannot call another expansion (one
    expansion at a time per trace), but it CAN call a jit-inline callee
    passed as an argument — and that callee's own sub-kernel trace gets a
    fresh expansion context. The tier-2 cleanup prefix inlines this hop
    away, so the net inlined program is the expansion body inside the
    caller. The flat parameters and the TaskId return are the historical
    jit-inline ABI verbatim.
    """
    return rms_norm(x, norm_w, x_normed)


@pl.jit
def rms_norm_test(
    x: pl.Tensor[[T_DYN, D], pl.BF16],
    norm_w: pl.Tensor[[D], pl.BF16],
    x_normed: pl.Out[pl.Tensor[[T_DYN, D], pl.BF16]],
):
    x.bind_dynamic(0, T_DYN)
    x_normed.bind_dynamic(0, T_DYN)

    rms_norm(x, norm_w, x_normed)
    return x_normed


def golden_rms_norm(x: Any, norm_w: Any):
    import torch

    x = x.float()
    norm_w = norm_w.float()
    inv = torch.rsqrt(x.square().mean(-1, keepdim=True) + EPS)
    return (x * inv * norm_w).to(torch.bfloat16)


def golden_rms_norm_test(tensors: dict[str, Any]):
    tensors["x_normed"][:] = golden_rms_norm(tensors["x"], tensors["norm_w"])


def build_tensor_specs(B: int, S: int) -> list[TensorSpec]:
    import torch
    from golden import TensorSpec

    T = B * S

    def init_x():
        return torch.randn(T, D) - 0.5

    def init_norm_w():
        return torch.randn(D) * 0.1 + 1.0

    return [
        TensorSpec("x", [T, D], torch.bfloat16, init_value=init_x),
        TensorSpec("norm_w", [D], torch.bfloat16, init_value=init_norm_w),
        TensorSpec("x_normed", [T, D], torch.bfloat16, is_output=True),
    ]


if __name__ == "__main__":
    import argparse
    from golden import ratio_allclose, run_jit

    MODES = {
        "decode":  (DECODE_BATCH, DECODE_SEQ),
        "prefill": (PREFILL_BATCH, PREFILL_SEQ),
    }

    parser = argparse.ArgumentParser(description="Standalone DeepSeek V4 attention RMSNorm validation.")
    parser.add_argument("-p", "--platform", type=str, default="a2a3", choices=["a2a3", "a2a3sim", "a5", "a5sim"])
    parser.add_argument("-d", "--device", type=int, default=0)
    parser.add_argument("--mode", choices=["decode", "prefill", "all"], default="all",
                        help="Use decode or prefill batch sizes, or 'all' to test both.")
    parser.add_argument("--enable-l2-swimlane", type=int, nargs="?", const=1, default=0, choices=(0, 1, 2, 4))
    parser.add_argument("--runtime-dir", type=str, default=None)
    parser.add_argument("--golden-data", type=str, default=None)
    parser.add_argument("--compile-only", action="store_true", default=False)
    parser.add_argument("--dump-passes", action="store_true", default=False)
    args = parser.parse_args()

    modes_to_run = list(MODES.keys()) if args.mode == "all" else [args.mode]

    for mode_name in modes_to_run:
        B, S = MODES[mode_name]
        print(f"--- rms_norm_test {mode_name}: B={B}, S={S} ---")
        result = run_jit(
            fn=rms_norm_test,
            specs=build_tensor_specs(B, S),
            golden_fn=golden_rms_norm_test,
            runtime_dir=args.runtime_dir,
            golden_data=args.golden_data,
            compile_cfg=dict(dump_passes=args.dump_passes),
            runtime_cfg=dict(
                platform=args.platform,
                device_id=args.device,
                enable_l2_swimlane=args.enable_l2_swimlane,
            ),
            rtol=5e-3,
            atol=5e-3,
            compare_fn={
                "x_normed": ratio_allclose(atol=1e-4, rtol=1.0 / 128),
            },
            compile_only=args.compile_only,
        )
        if not result.passed:
            if result.error:
                print(result.error)
            raise SystemExit(1)
