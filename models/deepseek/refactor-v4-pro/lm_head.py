# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
# ci: devices=2  # CI: 2-card run; borrows 2 cards via task-submit --device-num
"""DeepSeek-V4 LM head projection with DP-owned hidden and TP vocab shards.

The input hidden states are expected to have already passed the final RMSNorm,
matching cann-recipes' ``DeepseekV3Model.forward`` + ``forward_lm_head`` split.

After attention DP and MoE EP, each rank owns a different set of hidden rows.
For LM head TP, every TP rank owns one contiguous vocabulary shard of
``lm_head_weight``. Each owner rank first publishes its hidden rows to all TP
ranks. Every TP rank computes its local vocabulary shard for every owner, then
routes that shard back to the owner so the owner has full-vocabulary logits for
token selection.
"""

from typing import Any
import sys

import pypto.language as pl
from golden import TensorSpec
import pypto.language.distributed as pld
from pypto.ir.distributed_compiled_program import DistributedConfig

from config import DECODE_TOKENS, FLASH as M, LM_HEAD_TP_SIZE, PREFILL_TOKENS

from packs import Staging
from rank_dispatch import rank_loop


from geometry import (
    D,
)

T_DYN = pl.dynamic("LM_HEAD_T_DYN")


# Tensor shapes and loop trip counts are static in the frontend, so the TP
# world size is a build-time constant. Read --tp at import time. When lm_head is
# composed into decode_fwd, default to --ep so the EP and LM-head TP worlds match.
_TP_CHOICES = (2, 4, 8)
_TP_DEFAULT = 2


def _parse_tp_argv():
    for i, tok in enumerate(sys.argv):
        if tok == "--tp" and i + 1 < len(sys.argv):
            return int(sys.argv[i + 1])
        if tok.startswith("--tp="):
            return int(tok.split("=", 1)[1])
    for i, tok in enumerate(sys.argv):
        if tok == "--ep" and i + 1 < len(sys.argv):
            return int(sys.argv[i + 1])
        if tok.startswith("--ep="):
            return int(tok.split("=", 1)[1])
    return _TP_DEFAULT


TP_SIZE = _parse_tp_argv()

T = DECODE_TOKENS
# The staging capacity at the historical cross-regime sizing — the windows
# are cross-rank scratch sized for the deployment's token regimes; the
# entrance's own tensors are decode-shaped (T). Perf-sensitive: resize only
# as a re-goldened tuning decision, never as a refactor side effect.
T_MAX = max(DECODE_TOKENS, PREFILL_TOKENS)
STAGING = Staging(t_max=T_MAX)
VOCAB = M.vocab_size  # 129280 vocabulary size.

LM_HEAD_K_CHUNK = 128  # K tile width; D / 128 = 32 matmul accumulation blocks.
HIDDEN_COMM_CHUNK = 512  # Hidden publish tile width; D / 512 = 8 copy blocks.
T_TILE = 8  # Token tile height.
MATMUL_T_TILE = 16

assert D % LM_HEAD_K_CHUNK == 0
assert D % HIDDEN_COMM_CHUNK == 0
assert DECODE_TOKENS % T_TILE == 0 and PREFILL_TOKENS % T_TILE == 0
assert DECODE_TOKENS <= MATMUL_T_TILE and PREFILL_TOKENS % MATMUL_T_TILE == 0
assert VOCAB % TP_SIZE == 0
assert TP_SIZE in _TP_CHOICES, f"--tp must be one of {_TP_CHOICES} (got {TP_SIZE})"
assert TP_SIZE <= LM_HEAD_TP_SIZE

VOCAB_PER_TP = VOCAB // TP_SIZE


@pl.expand
def lm_head(
    hidden_states: pl.Tensor[[T_DYN, D], pl.BF16],
    lm_head_weight: pl.Tensor[[VOCAB_PER_TP, D], pl.BF16],
    logits_shard: pl.Tensor[[T_MAX, VOCAB_PER_TP], pl.FP32],
):
    """The TP-shard logits projection, as an expansion entrance (the body
    emits at each call site; the flat jit-inline ABI is gone).

    Contract: ``hidden_states`` is ``[T, d]`` BF16 (T runtime-dynamic,
    read from the operand); ``lm_head_weight`` is the ``[vocab_per_tp,
    d]`` BF16 TP shard; ``logits_shard`` is the ``[t_max, vocab_per_tp]``
    FP32 output buffer (``t_max`` is the live-token capacity; the block
    pads its internal matmul staging up to the cube token tile; rows
    beyond T stay unwritten). The geometry (``d``, ``vocab_per_tp``,
    ``t_max``) is read from the operands' static shapes. Returns
    ``logits_shard``.
    """
    d = pl.tensor.static_dim(lm_head_weight, 1)
    vocab_per_tp = pl.tensor.static_dim(lm_head_weight, 0)
    t_max = pl.tensor.static_dim(logits_shard, 0)
    # tiling policy (the block's own scheduling decision)
    k_chunk = 128  # K tile width; d / 128 = 32 matmul accumulation blocks.
    matmul_t_tile = 16
    t_tile = 8  # token tile height.
    vocab_chunk = 256  # main vocab tile width; tail is handled separately.
    # derived tiling
    k_blocks = d // k_chunk
    vocab_full_blocks = vocab_per_tp // vocab_chunk
    vocab_tail = vocab_per_tp % vocab_chunk

    assert d % k_chunk == 0
    t_dim = pl.tensor.dim(hidden_states, 0)
    t_matmul = pl.max(t_dim, matmul_t_tile)
    # The matmul staging pads tokens up to the cube tile — the pad buffer
    # must cover the padded extent, not just the live rows the caller states.
    assert t_max % t_tile == 0
    pad_rows = ((t_max + matmul_t_tile - 1) // matmul_t_tile) * matmul_t_tile
    logits_pad = pl.create_tensor([pad_rows, vocab_per_tp], dtype=pl.FP32)

    for t0 in pl.parallel(0, t_matmul, matmul_t_tile):
        hid_rows = pl.min(matmul_t_tile, t_dim - t0)
        for ob in pl.parallel(vocab_full_blocks):
            o0 = ob * vocab_chunk
            with pl.at(level=pl.Level.CORE_GROUP, name_hint="lm_head"):
                # The peeled (kb==0) matmul tiles must use names distinct from the
                # loop-body tiles below; reusing one name across the peel and the
                # carry loop collides under SSA and corrupts the accumulation.
                hidden0 = pl.slice(hidden_states, [matmul_t_tile, k_chunk], [t0, 0], valid_shape=[hid_rows, k_chunk])
                weight0 = lm_head_weight[o0 : o0 + vocab_chunk, 0:k_chunk]
                acc = pl.matmul(hidden0, weight0, b_trans=True, out_dtype=pl.FP32)
                for kb in pl.range(1, k_blocks):
                    k0 = kb * k_chunk
                    hidden_chunk = pl.slice(hidden_states, [matmul_t_tile, k_chunk], [t0, k0], valid_shape=[hid_rows, k_chunk])
                    weight_chunk = lm_head_weight[o0 : o0 + vocab_chunk, k0 : k0 + k_chunk]
                    acc = pl.matmul_acc(acc, hidden_chunk, weight_chunk, b_trans=True)
                logits_pad[t0 : t0 + matmul_t_tile, o0 : o0 + vocab_chunk] = acc

        if vocab_tail != 0:
            tail_o0 = vocab_full_blocks * vocab_chunk
            with pl.at(level=pl.Level.CORE_GROUP, name_hint="lm_head_tail"):
                # Every tile/accumulator here uses a name distinct from the main
                # block above: they live in the same inlined function scope, and a
                # shared name carrying a different shape (e.g. vocab_tail vs
                # vocab_chunk) collides under SSA and corrupts the result.
                hidden_t0 = pl.slice(hidden_states, [matmul_t_tile, k_chunk], [t0, 0], valid_shape=[hid_rows, k_chunk])
                weight_t0 = lm_head_weight[tail_o0 : tail_o0 + vocab_tail, 0:k_chunk]
                acc_tail = pl.matmul(hidden_t0, weight_t0, b_trans=True, out_dtype=pl.FP32)
                for kb in pl.range(1, k_blocks):
                    k0 = kb * k_chunk
                    hidden_tk = pl.slice(hidden_states, [matmul_t_tile, k_chunk], [t0, k0], valid_shape=[hid_rows, k_chunk])
                    weight_tk = lm_head_weight[tail_o0 : tail_o0 + vocab_tail, k0 : k0 + k_chunk]
                    acc_tail = pl.matmul_acc(acc_tail, hidden_tk, weight_tk, b_trans=True)
                logits_pad[t0 : t0 + matmul_t_tile, tail_o0 : tail_o0 + vocab_tail] = acc_tail

    with pl.at(level=pl.Level.CORE_GROUP, name_hint="lm_head_output"):
        for t0 in pl.range(0, t_dim, t_tile):
            for ob in pl.pipeline(vocab_full_blocks, stage=2):
                o0 = ob * vocab_chunk
                logits_shard[t0:t0 + t_tile, o0:o0 + vocab_chunk] = \
                    logits_pad[t0:t0 + t_tile, o0:o0 + vocab_chunk]
            if vocab_tail != 0:
                tail_o0 = vocab_full_blocks * vocab_chunk
                logits_shard[t0:t0 + t_tile, tail_o0:tail_o0 + vocab_tail] = \
                    logits_pad[t0:t0 + t_tile, tail_o0:tail_o0 + vocab_tail]
    return logits_shard


@pl.jit.incore
def publish_hidden_step(
    hidden_states: pl.Tensor[[T_DYN, D], pl.BF16],
    hidden_window: pld.DistributedTensor[[TP_SIZE * T_MAX, D], pl.BF16],
    hidden_done: pld.DistributedTensor[[TP_SIZE, 1], pl.INT32],
    my_rank: pl.Scalar[pl.INT32],
):
    # geometry from the operands' static shapes (the ABI annotations state it;
    # the body never reads module config)
    d = pl.tensor.static_dim(hidden_states, 1)
    tp_size = pl.tensor.static_dim(hidden_done, 0)
    t_max = pl.tensor.static_dim(hidden_window, 0) // tp_size
    # tiling policy (the block's own scheduling decision)
    t_tile = 8  # token tile height
    hidden_comm_chunk = 512  # hidden publish tile width; d / 512 copy blocks
    hidden_comm_blocks = d // hidden_comm_chunk
    done_value = 1

    t_dim = pl.tensor.dim(hidden_states, 0)
    row_base = my_rank * t_max

    for peer in pl.range(tp_size):
        if peer != my_rank:
            # Use the communication-level put primitive for hidden publish.
            # Tile remote_store lowers to a plain remote TSTORE and can expose
            # a short-publish visibility window before the peer sees notify.
            for t0 in pl.range(0, t_dim, t_tile):
                for kb in pl.range(hidden_comm_blocks):
                    k0 = kb * hidden_comm_chunk
                    pld.tensor.put(
                        dst=hidden_window,
                        peer=peer,
                        src=hidden_states,
                        dst_offsets=[row_base + t0, k0],
                        src_offsets=[t0, k0],
                        shape=[t_tile, hidden_comm_chunk],
                    )

    for peer in pl.range(tp_size):
        if peer != my_rank:
            pld.system.notify(
                target=hidden_done,
                peer=peer,
                offsets=[my_rank, 0],
                value=done_value,
                op=pld.NotifyOp.Set,
            )

    for src in pl.range(tp_size):
        if src != my_rank:
            pld.system.wait(
                signal=hidden_done,
                offsets=[src, 0],
                expected=done_value,
                cmp=pld.WaitCmp.Ge,
            )


@pl.jit.incore
def load_owner_hidden_step(
    owner_hidden: pl.Out[pl.Tensor[[T_DYN, D], pl.BF16]],
    hidden_window: pld.DistributedTensor[[TP_SIZE * T_MAX, D], pl.BF16],
    owner_rank: pl.Scalar[pl.INT32],
    # trailing host knob: the window's row-block bound (not derivable from
    # this step's operands alone — hidden_window folds tp_size * t_max)
    t_max: int = T_MAX,
) -> pl.Tensor[[T_DYN, D], pl.BF16]:
    # geometry from the operands' static shapes
    d = pl.tensor.static_dim(owner_hidden, 1)
    # tiling policy (shared with publish_hidden_step)
    t_tile = 8
    hidden_comm_chunk = 512
    hidden_comm_blocks = d // hidden_comm_chunk

    t_dim = pl.tensor.dim(owner_hidden, 0)
    row_base = owner_rank * t_max

    for t0 in pl.range(0, t_dim, t_tile):
        for kb in pl.range(hidden_comm_blocks):
            k0 = kb * hidden_comm_chunk
            tile = pl.load(hidden_window, [row_base + t0, k0], [t_tile, hidden_comm_chunk])
            pl.store(tile, [t0, k0], owner_hidden)
    return owner_hidden


@pl.jit.incore
def route_logits_shard_step(
    logits_shard: pl.Tensor[[T_MAX, VOCAB_PER_TP], pl.FP32],
    logits: pl.Out[pl.Tensor[[T_DYN, VOCAB], pl.FP32]],
    logits_window: pld.DistributedTensor[[T_MAX, VOCAB], pl.FP32],
    owner_rank: pl.Scalar[pl.INT32],
    my_rank: pl.Scalar[pl.INT32],
) -> pl.Tensor[[T_DYN, VOCAB], pl.FP32]:
    # geometry from the operands' static shapes
    vocab_per_tp = pl.tensor.static_dim(logits_shard, 1)
    # tiling policy (shared with finish_logits_step)
    t_tile = 8
    vocab_chunk = 256  # main vocab tile width; tail handled separately
    vocab_full_blocks = vocab_per_tp // vocab_chunk
    vocab_tail = vocab_per_tp % vocab_chunk

    t_dim = pl.tensor.dim(logits, 0)
    vocab_base = my_rank * vocab_per_tp

    for t0 in pl.range(0, t_dim, t_tile):
        for ob in pl.range(vocab_full_blocks):
            o0 = ob * vocab_chunk
            tile = pl.load(logits_shard, [t0, o0], [t_tile, vocab_chunk])
            if owner_rank == my_rank:
                pl.store(tile, [t0, vocab_base + o0], logits)
            else:
                pld.tile.remote_store(
                    tile,
                    target=logits_window,
                    peer=owner_rank,
                    offsets=[t0, vocab_base + o0],
                )

        if vocab_tail != 0:
            tail_o0 = vocab_full_blocks * vocab_chunk
            tile = pl.load(logits_shard, [t0, tail_o0], [t_tile, vocab_tail])
            if owner_rank == my_rank:
                pl.store(tile, [t0, vocab_base + tail_o0], logits)
            else:
                pld.tile.remote_store(
                    tile,
                    target=logits_window,
                    peer=owner_rank,
                    offsets=[t0, vocab_base + tail_o0],
                )
    return logits


@pl.jit.incore
def finish_logits_step(
    logits: pl.Out[pl.Tensor[[T_DYN, VOCAB], pl.FP32]],
    logits_window: pld.DistributedTensor[[T_MAX, VOCAB], pl.FP32],
    logits_done: pld.DistributedTensor[[TP_SIZE, 1], pl.INT32],
    my_rank: pl.Scalar[pl.INT32],
) -> pl.Tensor[[T_DYN, VOCAB], pl.FP32]:
    # geometry from the operands' static shapes
    tp_size = pl.tensor.static_dim(logits_done, 0)
    vocab = pl.tensor.static_dim(logits, 1)
    vocab_per_tp = vocab // tp_size
    # tiling policy (shared with route_logits_shard_step)
    t_tile = 8
    vocab_chunk = 256
    vocab_full_blocks = vocab_per_tp // vocab_chunk
    vocab_tail = vocab_per_tp % vocab_chunk
    done_value = 1

    t_dim = pl.tensor.dim(logits, 0)
    for peer in pl.range(tp_size):
        if peer != my_rank:
            pld.system.notify(
                target=logits_done,
                peer=peer,
                offsets=[my_rank, 0],
                value=done_value,
                op=pld.NotifyOp.Set,
            )

    for src in pl.range(tp_size):
        if src != my_rank:
            pld.system.wait(
                signal=logits_done,
                offsets=[src, 0],
                expected=done_value,
                cmp=pld.WaitCmp.Ge,
            )

    for t0 in pl.range(0, t_dim, t_tile):
        for src in pl.range(tp_size):
            if src != my_rank:
                src_vocab_base = src * vocab_per_tp
                for ob in pl.range(vocab_full_blocks):
                    o0 = ob * vocab_chunk
                    tile = pl.load(
                        logits_window,
                        [t0, src_vocab_base + o0],
                        [t_tile, vocab_chunk],
                    )
                    pl.store(tile, [t0, src_vocab_base + o0], logits)

                if vocab_tail != 0:
                    tail_o0 = vocab_full_blocks * vocab_chunk
                    tile = pl.load(
                        logits_window,
                        [t0, src_vocab_base + tail_o0],
                        [t_tile, vocab_tail],
                    )
                    pl.store(tile, [t0, src_vocab_base + tail_o0], logits)
    return logits


@pl.jit
def lm_head_tp(
    hidden_states: pl.Tensor[[T_DYN, D], pl.BF16],
    lm_head_weight: pl.Tensor[[VOCAB_PER_TP, D], pl.BF16],
    logits: pl.Out[pl.Tensor[[T_DYN, VOCAB], pl.FP32]],
    hidden_window: pld.DistributedTensor[[TP_SIZE * T_MAX, D], pl.BF16],
    hidden_done: pld.DistributedTensor[[TP_SIZE, 1], pl.INT32],
    logits_window: pld.DistributedTensor[[T_MAX, VOCAB], pl.FP32],
    logits_done: pld.DistributedTensor[[TP_SIZE, 1], pl.INT32],
    # scalars trailing — runtime TaskArgs requires all tensor args before any
    # scalar args (#1603-adjacent constraint).
    my_rank: pl.Scalar[pl.INT32],
    t_max: int = T_MAX,
) -> pl.Tensor[[T_DYN, VOCAB], pl.FP32]:
    # geometry from the operands (static extents): tp_size from the done
    # flags, vocab_per_tp/d from the weight shard; the staging capacity is
    # caller policy (the module's Staging instance — the jit ABI takes the
    # plain scalar) — the token axis is dynamic, so no operand carries it
    tp_size = pl.tensor.static_dim(hidden_done, 0)
    vocab_per_tp, d = pl.tensor.static_shape(lm_head_weight)
    t_dim = pl.tensor.dim(hidden_states, 0)
    publish_hidden_step(hidden_states, hidden_window, hidden_done, my_rank)

    for owner_rank in pl.range(tp_size):
        logits_shard = pl.create_tensor([t_max, vocab_per_tp], dtype=pl.FP32)
        if owner_rank == my_rank:
            logits_shard = lm_head(hidden_states, lm_head_weight, logits_shard)
            logits = route_logits_shard_step(logits_shard, logits, logits_window, owner_rank, my_rank)
        else:
            owner_hidden = pl.create_tensor([t_dim, d], dtype=pl.BF16)
            owner_hidden = load_owner_hidden_step(owner_hidden, hidden_window, owner_rank, t_max)
            logits_shard = lm_head(owner_hidden, lm_head_weight, logits_shard)
            logits = route_logits_shard_step(logits_shard, logits, logits_window, owner_rank, my_rank)
    logits = finish_logits_step(logits, logits_window, logits_done, my_rank)
    return logits


@pl.jit.host
def l3_lm_head(
    hidden_states: pl.Tensor[[TP_SIZE, T, D], pl.BF16],
    lm_head_weight: pl.Tensor[[TP_SIZE, VOCAB_PER_TP, D], pl.BF16],
    logits: pl.Out[pl.Tensor[[TP_SIZE, T, VOCAB], pl.FP32]],
):
    hidden_window_buf = pld.alloc_window_buffer([TP_SIZE * T_MAX, D], dtype=pl.BF16)
    hidden_done_buf = pld.alloc_window_buffer([TP_SIZE, 1], dtype=pl.INT32)
    logits_window_buf = pld.alloc_window_buffer([T_MAX, VOCAB], dtype=pl.FP32)
    logits_done_buf = pld.alloc_window_buffer([TP_SIZE, 1], dtype=pl.INT32)

    rank_loop(
        lambda r: lm_head_tp(
            hidden_states[r],
            lm_head_weight[r],
            logits[r],
            pld.window(hidden_window_buf, [TP_SIZE * T_MAX, D], dtype=pl.BF16),
            pld.window(hidden_done_buf, [TP_SIZE, 1], dtype=pl.INT32),
            pld.window(logits_window_buf, [T_MAX, VOCAB], dtype=pl.FP32),
            pld.window(logits_done_buf, [TP_SIZE, 1], dtype=pl.INT32),
            r,
            STAGING.t_max,
            device=r,
        )
    )


def golden_lm_head(tensors: dict[str, Any]):
    import torch

    hidden = tensors["hidden_states"].float()
    weight = tensors["lm_head_weight"].float()
    full_logits = []
    for owner_rank in range(hidden.shape[0]):
        shard_logits = []
        for tp_rank in range(weight.shape[0]):
            shard_weight = weight[tp_rank]
            shard_logits.append(torch.matmul(hidden[owner_rank], shard_weight.t()))
        full_logits.append(torch.cat(shard_logits, dim=-1))
    tensors["logits"][:] = torch.stack(full_logits, dim=0)


def build_tensor_specs() -> list[TensorSpec]:
    import torch
    from golden import TensorSpec

    def init_hidden_states():
        # Each source rank owns different post-DP/post-EP token rows.
        return torch.randn(TP_SIZE, T, D) * 0.1

    def init_lm_head_weight():
        return (torch.randn(TP_SIZE, VOCAB_PER_TP, D) / D ** 0.5).to(torch.bfloat16)

    return [
        TensorSpec("hidden_states", [TP_SIZE, T, D], torch.bfloat16, init_value=init_hidden_states),
        # Static LM-head weight, sharded per TP rank (leading dim TP_SIZE). Kept
        # device-resident (child_memory): each shard uploaded to its card once and
        # reused across dispatches, skipping the per-dispatch H2D/D2H. Resident is
        # input-only, which this weight is (is_output=False).
        TensorSpec(
            "lm_head_weight",
            [TP_SIZE, VOCAB_PER_TP, D],
            torch.bfloat16,
            init_value=init_lm_head_weight,
            resident="stacked",
        ),
        TensorSpec("logits", [TP_SIZE, T, VOCAB], torch.float32, is_output=True),
    ]


if __name__ == "__main__":
    import argparse
    from golden import run_jit

    parser = argparse.ArgumentParser()
    parser.add_argument("-p", "--platform", type=str, default="a2a3",
                        choices=["a2a3", "a2a3sim", "a5", "a5sim"])
    parser.add_argument("--tp", type=int, default=TP_SIZE, choices=list(_TP_CHOICES),
                        help="LM-head tensor-parallel world size")
    parser.add_argument("-d", "--device", type=str, default=",".join(str(i) for i in range(TP_SIZE)),
                        help=f"comma-separated device ids; need at least {TP_SIZE}")
    parser.add_argument("--enable-l2-swimlane", action="store_true", default=False)
    parser.add_argument("--compile-only", action="store_true", default=False)
    parser.add_argument("--runtime-dir", type=str, default=None)
    parser.add_argument("--dump-passes", action="store_true", default=False)
    args = parser.parse_args()

    device_ids = [int(d) for d in args.device.split(",")]
    assert len(device_ids) >= TP_SIZE, (
        f"need at least {TP_SIZE} devices for TP, got {device_ids}"
    )

    result = run_jit(
        fn=l3_lm_head,
        specs=build_tensor_specs(),
        golden_fn=golden_lm_head,
        compile_only=args.compile_only,
        runtime_dir=args.runtime_dir,
        compile_cfg=dict(
            dump_passes=args.dump_passes,
            distributed_config=DistributedConfig(
                device_ids=device_ids[:TP_SIZE],
                num_sub_workers=0,
            ),
        ),
        runtime_cfg=dict(
            platform=args.platform,
            enable_l2_swimlane=args.enable_l2_swimlane,
        ),
        rtol=1e-3,
        atol=1e-3,
    )
    if not result.passed:
        if result.error:
            print(result.error)
        raise SystemExit(1)
