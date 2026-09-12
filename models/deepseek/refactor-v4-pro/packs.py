# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# You should refer to the License for details. You should not use this file except in compliance with the License.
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

The vocabulary is model-agnostic: annotations state rank and dtype only
(``Any`` marks a model- or instance-dependent extent), and each pack's
docstring carries its shape contract in terms of the model geometry names
(``d``, ``h``, ``head_dim``, ...). No module reads the model config here —
the geometry arrives with the tensors themselves, so any same-shaped model
shares this vocabulary verbatim.

The groups mirror the semantic units that recur across attention kinds and
MoE (the comment sections of the original signatures); each pack lands in
this module together with the kernel commit that adopts it.
"""

import dataclasses
from typing import Any, Iterator

import pypto.language as pl


class Pack:
    """Base class for frozen argument groups."""

    def __iter__(self) -> Iterator[Any]:
        """Unpack in field (ABI) order, flattening nested packs — ``kernel(x, *pack, y)``."""
        for f in dataclasses.fields(self):  # pyright: ignore[reportArgumentType] — Pack is a non-dataclass base; fields() accepts it at runtime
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
        return type(self)(**{f.name: getattr(self, f.name)[r] for f in dataclasses.fields(self)})  # pyright: ignore[reportArgumentType] — same non-dataclass-base limitation


@dataclasses.dataclass(frozen=True)
class HcMix(Pack):
    """Hyper-connections mixing weights (``hc_pre`` operand; attn and ffn share the shape).

    Contract: ``fn`` is ``[mix_hc, hc_dim]``, ``scale`` is ``[3]``, ``base``
    is ``[mix_hc]``, all FP32.
    """

    fn: pl.Tensor[[Any, Any], pl.FP32]
    scale: pl.Tensor[[3], pl.FP32]
    base: pl.Tensor[[Any], pl.FP32]


@dataclasses.dataclass(frozen=True)
class QkvRope(Pack):
    """The qkv projection + rope operand group, shared verbatim by every attention kind.

    Contract: ``attn_norm_w`` is ``[d]`` BF16; ``wq_a`` ``[d, q_lora]`` BF16;
    ``wq_b`` ``[q_lora, h * head_dim]`` INT8 with ``wq_b_scale`` ``[h * head_dim]``
    FP32; ``wkv`` ``[d, head_dim]`` BF16; ``gamma_cq`` ``[q_lora]`` and
    ``gamma_ckv`` ``[head_dim]`` BF16; ``freqs_cos``/``freqs_sin`` are
    ``[max_seq_len, rope_head_dim]`` BF16.
    """

    attn_norm_w: pl.Tensor[[Any], pl.BF16]
    wq_a: pl.Tensor[[Any, Any], pl.BF16]
    wq_b: pl.Tensor[[Any, Any], pl.INT8]
    wq_b_scale: pl.Tensor[[Any], pl.FP32]
    wkv: pl.Tensor[[Any, Any], pl.BF16]
    gamma_cq: pl.Tensor[[Any], pl.BF16]
    gamma_ckv: pl.Tensor[[Any], pl.BF16]
    freqs_cos: pl.Tensor[[Any, Any], pl.BF16]
    freqs_sin: pl.Tensor[[Any, Any], pl.BF16]


@dataclasses.dataclass(frozen=True)
class SwaKv(Pack):
    """The sliding-window KV state group (uncompressed cache; ratio-0 layers).

    Contract: ``cache`` is ``[blocks, block_size, slots, head_dim]`` BF16;
    ``slot_mapping`` ``[t]`` INT64; ``indices`` ``[t, win]`` and ``lens``
    ``[t]`` INT32; ``position_ids`` ``[t]`` INT32.
    """

    cache: pl.Tensor[[Any, Any, Any, Any], pl.BF16]
    slot_mapping: pl.Tensor[[Any], pl.INT64]
    indices: pl.Tensor[[Any, Any], pl.INT32]
    lens: pl.Tensor[[Any], pl.INT32]
    position_ids: pl.Tensor[[Any], pl.INT32]


@dataclasses.dataclass(frozen=True)
class PrefillSwaKv(Pack):
    """The prefill sliding-window KV group: the paged cache, its block table,
    the per-token write targets, and the positions. The prefill driver builds
    the window indices itself, so there is no indices/lens pair here.

    Contract: ``cache`` is ``[blocks, block_size, slots, head_dim]`` BF16;
    ``block_table`` ``[max_blocks]`` INT32; ``ori_slot_mapping`` ``[t]``
    INT64; ``position_ids`` ``[t]`` INT32.
    """

    cache: pl.Tensor[[Any, Any, Any, Any], pl.BF16]
    block_table: pl.Tensor[[Any], pl.INT32]
    ori_slot_mapping: pl.Tensor[[Any], pl.INT64]
    position_ids: pl.Tensor[[Any], pl.INT32]


@dataclasses.dataclass(frozen=True)
class PrefillKvPools(Pack):
    """The prefill paged KV pools: the ori window cache with its block table
    and per-token write targets, and the compressed pool with its block table.

    Contract: ``cache``/``cmp_kv`` are
    ``[blocks, block_size, slots, head_dim]`` BF16; ``ori_slot_mapping``
    ``[t]`` INT64; ``ori_block_table`` ``[ori_max_blocks]`` and
    ``cmp_block_table`` ``[cmp_max_blocks]`` INT32.
    """

    cache: pl.Tensor[[Any, Any, Any, Any], pl.BF16]
    ori_slot_mapping: pl.Tensor[[Any], pl.INT64]
    ori_block_table: pl.Tensor[[Any], pl.INT32]
    cmp_kv: pl.Tensor[[Any, Any, Any, Any], pl.BF16]
    cmp_block_table: pl.Tensor[[Any], pl.INT32]


@dataclasses.dataclass(frozen=True)
class PrefillHcaSlots(Pack):
    """Prefill HCA slot metadata: positions plus compressor/state write targets.

    Contract: ``position_ids`` is ``[t]`` INT32; ``cmp_slot_mapping`` and
    ``state_slot_mapping`` are ``[t]`` INT64.
    """

    position_ids: pl.Tensor[[Any], pl.INT32]
    cmp_slot_mapping: pl.Tensor[[Any], pl.INT64]
    state_slot_mapping: pl.Tensor[[Any], pl.INT64]


@dataclasses.dataclass(frozen=True)
class PrefillCsaSlots(Pack):
    """Prefill CSA slot metadata: positions plus compressor/indexer/state write targets.

    Contract: ``position_ids`` is ``[t]`` INT32; ``cmp_slot_mapping``,
    ``idx_slot_mapping``, ``state_slot_mapping``, and
    ``inner_state_slot_mapping`` are ``[t]`` INT64.
    """

    position_ids: pl.Tensor[[Any], pl.INT32]
    cmp_slot_mapping: pl.Tensor[[Any], pl.INT64]
    idx_slot_mapping: pl.Tensor[[Any], pl.INT64]
    state_slot_mapping: pl.Tensor[[Any], pl.INT64]
    inner_state_slot_mapping: pl.Tensor[[Any], pl.INT64]


@dataclasses.dataclass(frozen=True)
class OProj(Pack):
    """The o_proj operand group (low-rank INT8 output projection).

    Contract: ``wo_a`` is ``[o_groups, o_lora, o_group_in]`` BF16; ``wo_b``
    is ``[d, o_groups * o_lora]`` INT8 with ``wo_b_scale`` ``[d]`` FP32.
    """

    wo_a: pl.Tensor[[Any, Any, Any], pl.BF16]
    wo_b: pl.Tensor[[Any, Any], pl.INT8]
    wo_b_scale: pl.Tensor[[Any], pl.FP32]


@dataclasses.dataclass(frozen=True)
class CmpWeights(Pack):
    """KV compressor weights (HCA main and CSA main/inner share the structure).

    Contract: ``wkv`` and ``wgate`` are ``[out_dim, d]`` BF16; ``ape`` is
    ``[compress_ratio, out_dim]`` FP32; ``norm_w`` is ``[head_dim]`` BF16.
    """

    wkv: pl.Tensor[[Any, Any], pl.BF16]
    wgate: pl.Tensor[[Any, Any], pl.BF16]
    ape: pl.Tensor[[Any, Any], pl.FP32]
    norm_w: pl.Tensor[[Any], pl.BF16]


@dataclasses.dataclass(frozen=True)
class CmpState(Pack):
    """Persistent compressor state (its own block-table-addressed pool).

    Contract: ``state`` is ``[blocks, block_size, out_dim]`` FP32;
    ``block_table`` is ``[max_blocks]`` INT32.
    """

    state: pl.Tensor[[Any, Any, Any], pl.FP32]
    block_table: pl.Tensor[[Any, Any], pl.INT32]


@dataclasses.dataclass(frozen=True)
class IdxWeights(Pack):
    """CSA indexer projection weights (Hadamard-basis lightweight attention).

    Contract: ``wq_b`` is ``[q_lora, idx_n_heads * idx_head_dim]`` INT8 with
    ``wq_b_scale`` ``[idx_n_heads * idx_head_dim]`` FP32; ``weights_proj`` is
    ``[d, idx_n_heads]`` BF16; ``hadamard_idx`` is
    ``[idx_head_dim, idx_head_dim]`` BF16.
    """

    wq_b: pl.Tensor[[Any, Any], pl.INT8]
    wq_b_scale: pl.Tensor[[Any], pl.FP32]
    weights_proj: pl.Tensor[[Any, Any], pl.BF16]
    hadamard_idx: pl.Tensor[[Any, Any], pl.BF16]


@dataclasses.dataclass(frozen=True)
class KvPools(Pack):
    """The ori (sliding-window) and cmp (compressed) KV cache pools + block table.

    Contract: ``kv_cache`` and ``cmp_kv`` are
    ``[blocks, block_size, slots, head_dim]`` BF16; ``cmp_block_table`` is
    ``[cmp_max_blocks]`` INT32.
    """

    kv_cache: pl.Tensor[[Any, Any, Any, Any], pl.BF16]
    cmp_kv: pl.Tensor[[Any, Any, Any, Any], pl.BF16]
    cmp_block_table: pl.Tensor[[Any, Any], pl.INT32]


@dataclasses.dataclass(frozen=True)
class IdxKv(Pack):
    """The CSA indexer's own quantized KV pool.

    Contract: ``cache`` is ``[blocks, block_size, slots, idx_head_dim]`` INT8
    with ``scale`` ``[blocks, block_size, slots, 1]`` FP32; ``block_table``
    is ``[max_blocks]`` INT32.
    """

    cache: pl.Tensor[[Any, Any, Any, Any], pl.INT8]
    scale: pl.Tensor[[Any, Any, Any, Any], pl.FP32]
    block_table: pl.Tensor[[Any, Any], pl.INT32]


@dataclasses.dataclass(frozen=True)
class HcaSlots(Pack):
    """HCA slot/window metadata (per-token cache write targets + window views).

    Contract: ``ori_slot_mapping`` is ``[t]`` INT64;
    ``window_swa_indices`` ``[t, win]`` and ``window_swa_lens`` ``[t]``
    INT32; ``cmp_slot_mapping`` and ``state_slot_mapping`` are ``[t]`` INT64.
    """

    ori_slot_mapping: pl.Tensor[[Any], pl.INT64]
    window_swa_indices: pl.Tensor[[Any, Any], pl.INT32]
    window_swa_lens: pl.Tensor[[Any], pl.INT32]
    cmp_slot_mapping: pl.Tensor[[Any], pl.INT64]
    state_slot_mapping: pl.Tensor[[Any], pl.INT64]


@dataclasses.dataclass(frozen=True)
class CsaSlots(Pack):
    """CSA slot/window metadata (adds the indexer and inner-compressor slots).

    Contract: ``ori_slot_mapping`` is ``[t]`` INT64;
    ``window_swa_indices`` ``[t, win]`` and ``window_swa_lens`` ``[t]``
    INT32; ``cmp_slot_mapping``, ``idx_slot_mapping``, ``state_slot_mapping``,
    and ``inner_state_slot_mapping`` are ``[t]`` INT64.
    """

    ori_slot_mapping: pl.Tensor[[Any], pl.INT64]
    window_swa_indices: pl.Tensor[[Any, Any], pl.INT32]
    window_swa_lens: pl.Tensor[[Any], pl.INT32]
    cmp_slot_mapping: pl.Tensor[[Any], pl.INT64]
    idx_slot_mapping: pl.Tensor[[Any], pl.INT64]
    state_slot_mapping: pl.Tensor[[Any], pl.INT64]
    inner_state_slot_mapping: pl.Tensor[[Any], pl.INT64]


@dataclasses.dataclass(frozen=True)
class SeqMeta(Pack):
    """Per-batch sequence metadata (positions and KV lengths).

    Contract: ``position_ids`` and ``kv_seq_lens`` are ``[b]`` INT32.
    """

    position_ids: pl.Tensor[[Any], pl.INT32]
    kv_seq_lens: pl.Tensor[[Any], pl.INT32]


@dataclasses.dataclass(frozen=True)
class MoeInputs(Pack):
    """MoE routing inputs: post-attention norm, router, token-to-expert table, token ids.

    Contract: ``norm_w`` is ``[d]`` BF16; ``gate_w`` is ``[n_experts, d]``
    FP32 with ``gate_bias`` ``[n_experts]`` FP32; ``tid2eid`` is
    ``[vocab, topk]`` INT32; ``input_ids`` is ``[t]`` INT64.
    """

    norm_w: pl.Tensor[[Any], pl.BF16]
    gate_w: pl.Tensor[[Any, Any], pl.FP32]
    gate_bias: pl.Tensor[[Any], pl.FP32]
    tid2eid: pl.Tensor[[Any, Any], pl.INT32]
    input_ids: pl.Tensor[[Any], pl.INT64]


@dataclasses.dataclass(frozen=True)
class RoutedExperts(Pack):
    """The routed expert weights (per-rank shard, INT8 with per-channel scales).

    Contract: ``w1``/``w3`` are ``[n_local, moe_inter, d]`` INT8 with scales
    ``[n_local, moe_inter]`` FP32; ``w2`` is ``[n_local, d, moe_inter]`` INT8
    with scale ``[n_local, d]`` FP32.
    """

    w1: pl.Tensor[[Any, Any, Any], pl.INT8]
    w1_scale: pl.Tensor[[Any, Any], pl.FP32]
    w3: pl.Tensor[[Any, Any, Any], pl.INT8]
    w3_scale: pl.Tensor[[Any, Any], pl.FP32]
    w2: pl.Tensor[[Any, Any, Any], pl.INT8]
    w2_scale: pl.Tensor[[Any, Any], pl.FP32]


@dataclasses.dataclass(frozen=True)
class SharedExperts(Pack):
    """The shared (always-on) expert weights, INT8 with per-channel scales.

    Contract: ``w1``/``w3`` are ``[moe_inter, d]`` INT8 with scales
    ``[moe_inter]`` FP32; ``w2`` is ``[d, moe_inter]`` INT8 with scale
    ``[d]`` FP32.
    """

    w1: pl.Tensor[[Any, Any], pl.INT8]
    w1_scale: pl.Tensor[[Any], pl.FP32]
    w3: pl.Tensor[[Any, Any], pl.INT8]
    w3_scale: pl.Tensor[[Any], pl.FP32]
    w2: pl.Tensor[[Any, Any], pl.INT8]
    w2_scale: pl.Tensor[[Any], pl.FP32]


@dataclasses.dataclass(frozen=True)
class MoeWindows(Pack):
    """The SPMD all-to-all exchange windows (dispatch/combine handoff buffers).

    Rank-0-shaped staging views whose extents are the EP exchange geometry —
    model- and world-size-dependent, never annotated per-field.
    """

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
