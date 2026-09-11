# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You should not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT OF MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""The corpus argument-pack vocabulary — the dataclass ABI over flat kernel signatures.

Kernel signatures stay flat: the tracing frontend requires one staged
annotation (``pl.Tensor``/``pl.Scalar``/...) per IR parameter, and packs can
never cross a jit-call boundary on their own. A pack is the *source-level*
grouping above that ABI:

- **Construction** from flat parameters (a kernel body or a driver), plain
  Python at trace time — transparent to the collected IR.
- **Unpacking** at call sites with ``*pack``, restoring the flat positional
  stream: ``attention_swa(x_hc, *hc, *qkv, *kv, attn_sink, *o, x_out)``.

Field order is ABI order: it must match the corresponding contiguous
parameter group of every kernel that unpacks the pack. Parameter directions
(``In``/``Out``/``InOut``) live in the flat signatures — packs carry values
only, so the same pack type serves a caller-side ``InOut`` and a
callee-side ``In`` view of one tensor.

The groups mirror the semantic units that recur across attention kinds and
MoE (the comment sections of the original signatures); each pack lands in
this module together with the kernel commit that adopts it.
"""

import dataclasses
from typing import Any, Iterator

import pypto.language as pl

from config import FLASH as M

# model config (the pack vocabulary is model-wide; phase-local values such
# as T stay in the per-phase modules)
D = M.hidden_size
H = M.num_attention_heads
HEAD_DIM = M.head_dim
ROPE_HEAD_DIM = M.qk_rope_head_dim
Q_LORA = M.q_lora_rank
MAX_SEQ_LEN = M.max_position_embeddings
MIX_HC = M.mix_hc
HC_DIM = M.hc_dim
O_LORA = M.o_lora_rank
O_GROUPS = M.o_groups
O_GROUP_IN = H * HEAD_DIM // O_GROUPS


class Pack:
    """Base class for frozen argument groups."""

    def __iter__(self) -> Iterator[Any]:
        """Unpack in field (ABI) order, flattening nested packs — ``kernel(x, *pack, y)``."""
        for f in dataclasses.fields(self):
            v = getattr(self, f.name)
            if isinstance(v, Pack):
                yield from v
            else:
                yield v

    def __getitem__(self, r: Any) -> "Pack":
        """The rank view: same pack type with every field indexed by ``r``.

 Used by the L3 orchestrators to shard leading-dim-stacked host
        tensors across ranks — ``*stacks[r]`` restores the flat per-rank
        argument stream in field (ABI) order.
        """
        return type(self)(**{f.name: getattr(self, f.name)[r] for f in dataclasses.fields(self)})


@dataclasses.dataclass(frozen=True)
class HcMix(Pack):
    """Hyper-connections mixing weights (``hc_pre`` operand; attn and ffn share the shape)."""

    fn: pl.Tensor[[MIX_HC, HC_DIM], pl.FP32]
    scale: pl.Tensor[[3], pl.FP32]
    base: pl.Tensor[[MIX_HC], pl.FP32]


@dataclasses.dataclass(frozen=True)
class QkvRope(Pack):
    """The qkv projection + rope operand group, shared verbatim by every attention kind."""

    attn_norm_w: pl.Tensor[[D], pl.BF16]
    wq_a: pl.Tensor[[D, Q_LORA], pl.BF16]
    wq_b: pl.Tensor[[Q_LORA, H * HEAD_DIM], pl.INT8]
    wq_b_scale: pl.Tensor[[H * HEAD_DIM], pl.FP32]
    wkv: pl.Tensor[[D, HEAD_DIM], pl.BF16]
    gamma_cq: pl.Tensor[[Q_LORA], pl.BF16]
    gamma_ckv: pl.Tensor[[HEAD_DIM], pl.BF16]
    freqs_cos: pl.Tensor[[MAX_SEQ_LEN, ROPE_HEAD_DIM], pl.BF16]
    freqs_sin: pl.Tensor[[MAX_SEQ_LEN, ROPE_HEAD_DIM], pl.BF16]


@dataclasses.dataclass(frozen=True)
class SwaKv(Pack):
    """The sliding-window KV state group (uncompressed cache; ratio-0 layers)."""

    cache: pl.Tensor[[Any, Any, Any, HEAD_DIM], pl.BF16]
    slot_mapping: pl.Tensor[[Any], pl.INT64]
    indices: pl.Tensor[[Any, Any], pl.INT32]
    lens: pl.Tensor[[Any], pl.INT32]
    position_ids: pl.Tensor[[Any], pl.INT32]


@dataclasses.dataclass(frozen=True)
class PrefillSwaKv(Pack):
    """The prefill sliding-window KV group: the paged cache, its block table,
    the per-token write targets, and the positions. The prefill driver builds
    the window indices itself, so there is no indices/lens pair here."""

    cache: pl.Tensor[[Any, Any, Any, HEAD_DIM], pl.BF16]
    block_table: pl.Tensor[[Any], pl.INT32]
    ori_slot_mapping: pl.Tensor[[Any], pl.INT64]
    position_ids: pl.Tensor[[Any], pl.INT32]


@dataclasses.dataclass(frozen=True)
class PrefillKvPools(Pack):
    """The prefill paged KV pools: the ori window cache with its block table
    and per-token write targets, and the compressed pool with its block table."""

    cache: pl.Tensor[[Any, Any, Any, HEAD_DIM], pl.BF16]
    ori_slot_mapping: pl.Tensor[[Any], pl.INT64]
    ori_block_table: pl.Tensor[[Any], pl.INT32]
    cmp_kv: pl.Tensor[[Any, Any, Any, HEAD_DIM], pl.BF16]
    cmp_block_table: pl.Tensor[[Any], pl.INT32]


@dataclasses.dataclass(frozen=True)
class PrefillHcaSlots(Pack):
    """Prefill HCA slot metadata: positions plus compressor/state write targets."""

    position_ids: pl.Tensor[[Any], pl.INT32]
    cmp_slot_mapping: pl.Tensor[[Any], pl.INT64]
    state_slot_mapping: pl.Tensor[[Any], pl.INT64]


@dataclasses.dataclass(frozen=True)
class PrefillCsaSlots(Pack):
    """Prefill CSA slot metadata: positions plus compressor/indexer/state write targets."""

    position_ids: pl.Tensor[[Any], pl.INT32]
    cmp_slot_mapping: pl.Tensor[[Any], pl.INT64]
    idx_slot_mapping: pl.Tensor[[Any], pl.INT64]
    state_slot_mapping: pl.Tensor[[Any], pl.INT64]
    inner_state_slot_mapping: pl.Tensor[[Any], pl.INT64]


@dataclasses.dataclass(frozen=True)
class OProj(Pack):
    """The o_proj operand group (low-rank INT8 output projection)."""

    wo_a: pl.Tensor[[O_GROUPS, O_LORA, O_GROUP_IN], pl.BF16]
    wo_b: pl.Tensor[[D, O_GROUPS * O_LORA], pl.INT8]
    wo_b_scale: pl.Tensor[[D], pl.FP32]


@dataclasses.dataclass(frozen=True)
class CmpWeights(Pack):
    """KV compressor weights (HCA main and CSA main/inner share the structure)."""

    wkv: pl.Tensor[[Any, D], pl.BF16]
    wgate: pl.Tensor[[Any, D], pl.BF16]
    ape: pl.Tensor[[Any, Any], pl.FP32]
    norm_w: pl.Tensor[[HEAD_DIM], pl.BF16]


@dataclasses.dataclass(frozen=True)
class CmpState(Pack):
    """Persistent compressor state (its own block-table-addressed pool)."""

    state: pl.Tensor[[Any, Any, Any], pl.FP32]
    block_table: pl.Tensor[[Any, Any], pl.INT32]


@dataclasses.dataclass(frozen=True)
class IdxWeights(Pack):
    """CSA indexer projection weights (Hadamard-basis lightweight attention)."""

    wq_b: pl.Tensor[[Q_LORA, Any], pl.INT8]
    wq_b_scale: pl.Tensor[[Any], pl.FP32]
    weights_proj: pl.Tensor[[D, Any], pl.BF16]
    hadamard_idx: pl.Tensor[[Any, Any], pl.BF16]


@dataclasses.dataclass(frozen=True)
class KvPools(Pack):
    """The ori (sliding-window) and cmp (compressed) KV cache pools + block table."""

    kv_cache: pl.Tensor[[Any, Any, Any, HEAD_DIM], pl.BF16]
    cmp_kv: pl.Tensor[[Any, Any, Any, HEAD_DIM], pl.BF16]
    cmp_block_table: pl.Tensor[[Any, Any], pl.INT32]


@dataclasses.dataclass(frozen=True)
class IdxKv(Pack):
    """The CSA indexer's own quantized KV pool."""

    cache: pl.Tensor[[Any, Any, Any, Any], pl.INT8]
    scale: pl.Tensor[[Any, Any, Any, Any], pl.FP32]
    block_table: pl.Tensor[[Any, Any], pl.INT32]


@dataclasses.dataclass(frozen=True)
class HcaSlots(Pack):
    """HCA slot/window metadata (per-token cache write targets + window views)."""

    ori_slot_mapping: pl.Tensor[[Any], pl.INT64]
    window_swa_indices: pl.Tensor[[Any, Any], pl.INT32]
    window_swa_lens: pl.Tensor[[Any], pl.INT32]
    cmp_slot_mapping: pl.Tensor[[Any], pl.INT64]
    state_slot_mapping: pl.Tensor[[Any], pl.INT64]


@dataclasses.dataclass(frozen=True)
class CsaSlots(Pack):
    """CSA slot/window metadata (adds the indexer and inner-compressor slots)."""

    ori_slot_mapping: pl.Tensor[[Any], pl.INT64]
    window_swa_indices: pl.Tensor[[Any, Any], pl.INT32]
    window_swa_lens: pl.Tensor[[Any], pl.INT32]
    cmp_slot_mapping: pl.Tensor[[Any], pl.INT64]
    idx_slot_mapping: pl.Tensor[[Any], pl.INT64]
    state_slot_mapping: pl.Tensor[[Any], pl.INT64]
    inner_state_slot_mapping: pl.Tensor[[Any], pl.INT64]


@dataclasses.dataclass(frozen=True)
class SeqMeta(Pack):
    """Per-batch sequence metadata (positions and KV lengths)."""

    position_ids: pl.Tensor[[Any], pl.INT32]
    kv_seq_lens: pl.Tensor[[Any], pl.INT32]


@dataclasses.dataclass(frozen=True)
class MoeInputs(Pack):
    """MoE routing inputs: post-attention norm, router, token-to-expert table, token ids."""

    norm_w: pl.Tensor[[D], pl.BF16]
    gate_w: pl.Tensor[[Any, D], pl.FP32]
    gate_bias: pl.Tensor[[Any], pl.FP32]
    tid2eid: pl.Tensor[[Any, Any], pl.INT32]
    input_ids: pl.Tensor[[Any], pl.INT64]


@dataclasses.dataclass(frozen=True)
class RoutedExperts(Pack):
    """The routed expert weights (per-rank shard, INT8 with per-channel scales)."""

    w1: pl.Tensor[[Any, Any, D], pl.INT8]
    w1_scale: pl.Tensor[[Any, Any], pl.FP32]
    w3: pl.Tensor[[Any, Any, D], pl.INT8]
    w3_scale: pl.Tensor[[Any, Any], pl.FP32]
    w2: pl.Tensor[[Any, D, Any], pl.INT8]
    w2_scale: pl.Tensor[[Any, D], pl.FP32]


@dataclasses.dataclass(frozen=True)
class SharedExperts(Pack):
    """The shared (always-on) expert weights, INT8 with per-channel scales."""

    w1: pl.Tensor[[Any, D], pl.INT8]
    w1_scale: pl.Tensor[[Any], pl.FP32]
    w3: pl.Tensor[[Any, D], pl.INT8]
    w3_scale: pl.Tensor[[Any], pl.FP32]
    w2: pl.Tensor[[D, Any], pl.INT8]
    w2_scale: pl.Tensor[[D], pl.FP32]


@dataclasses.dataclass(frozen=True)
class MoeWindows(Pack):
    """The SPMD all-to-all exchange windows (dispatch/combine handoff buffers)."""

    recv_meta: Any
    recv_x: Any
    recv_aux: Any
    recv_route: Any
    arrived: Any
    data_arrived: Any
    routed_y_buf: Any
    combine_arrived: Any


@dataclasses.dataclass(frozen=True)
class Staging:
    """Staging-capacity policy: the live-token upper bound sizing a block's
    intermediate buffers (``t_max``-class knobs).

    Performance-sensitive: the validated deployment sizing is the historical
    cross-regime token max — never resize as a refactor side effect; a value
    change is a tuning decision and must be re-goldened on device. A caller
    that owns a different regime constructs its own instance and passes it
    explicitly; each block module states its single default instantiation.

    A plain host value: it crosses jit/expansion boundaries as a baked knob
    (never IR), so it is exempt from the pack restriction above — packs group
    staged parameters, this groups policy.
    """

    t_max: int
