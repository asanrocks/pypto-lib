# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You should not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Per-layer weight views over the leading-dim-stacked FWD weight tensors.

The FWD drivers receive every per-layer weight stacked along dim 0
(``[FWD_NUM_LAYERS * <per-layer extent>, ...]``) and slice one layer's
operand groups out at each layer step. The slice blocks are identical
across the unrolled SWA layers, the CSA/HCA loop iterations, and the final
CSA layer — only the layer index differs: a host constant for the unrolled
layers, a staged scalar inside the loop. One expansion body therefore
serves every occurrence (host int and staged scalar flow through the same
Python arithmetic), emitting the slice statements verbatim at each call.

The expansion bodies are *generated* (``tensor_pack.layer_view``) from the
pack declarations: the view packs below carry the concrete per-layer
geometry on their leaf annotations, the stacks packs declare the stacked
fields, and the generator cross-validates the pair (rank, dtype,
non-stacked dims) before emitting one ``pl.slice`` binding per leaf in
field order — the same statement shape the hand-written bodies used.
``__source__`` on each view holds the generated body for inspection.

The drivers compose the attention view as ``attn_head`` + ``attn_kv``
(the ori KV pool view, emitted at its original statement position) +
``attn_out``; decode's unrolled layers are head/kv/out-contiguous, the
prefill loop interleaves kind-specific slices between the head and the
kv/out parts. The layer
index convention: attention and MoE stacks are per-FWD-layer
(dim-0 extent = one layer's operand), so ``layer`` is the FWD layer id
(0, 1, csa_layer, hca_layer, FWD_LAST_LAYER). Kind-specific stacks (the
CSA/HCA compressor and indexer weights) are stacked per-kind-layer and are
sliced by the drivers themselves, next to their call sites.

Slice statement order inside each view mirrors the drivers' original
blocks — the IR-equality contract makes statement order part of the
program, so the leaf order of each view pack is part of its contract.
"""

import dataclasses
from typing import Any

import pypto.language as pl

from config import BLOCK_SIZE, CMP_KV_BLOCK_NUM, DECODE_ORI_BLOCK_NUM, FLASH as M
from moe import MOE_INTER, N_EXPERTS_GLOBAL, N_LOCAL, TOPK, VOCAB
from packs import HcMix, OProj, Pack
from tensor_pack import layer_view

# model config (phase-invariant; T and the cache pool geometry live in config)
D = M.hidden_size
H = M.num_attention_heads
HEAD_DIM = M.head_dim
Q_LORA = M.q_lora_rank
MIX_HC = M.mix_hc
HC_DIM = M.hc_dim
O_LORA = M.o_lora_rank
O_GROUPS = M.o_groups
O_GROUP_IN = H * HEAD_DIM // O_GROUPS

# the ori/compressed KV pool geometry is shared by decode and prefill (config)
ORI_BLOCK_NUM = DECODE_ORI_BLOCK_NUM
CMP_BLOCK_NUM = CMP_KV_BLOCK_NUM


@dataclasses.dataclass(frozen=True)
class QkvProj(Pack):
    """The per-layer-sliced part of the qkv/rope group (rope tables are shared, not sliced)."""

    attn_norm_w: pl.Tensor[[D], pl.BF16]
    wq_a: pl.Tensor[[D, Q_LORA], pl.BF16]
    wq_b: pl.Tensor[[Q_LORA, H * HEAD_DIM], pl.INT8]
    wq_b_scale: pl.Tensor[[H * HEAD_DIM], pl.FP32]
    wkv: pl.Tensor[[D, HEAD_DIM], pl.BF16]
    gamma_cq: pl.Tensor[[Q_LORA], pl.BF16]
    gamma_ckv: pl.Tensor[[HEAD_DIM], pl.BF16]


@dataclasses.dataclass(frozen=True)
class MoeRouter(Pack):
    """The per-layer-sliced MoE routing operands (input_ids are shared, not sliced)."""

    norm_w: pl.Tensor[[D], pl.BF16]
    gate_w: pl.Tensor[[N_EXPERTS_GLOBAL, D], pl.FP32]
    gate_bias: pl.Tensor[[N_EXPERTS_GLOBAL], pl.FP32]
    tid2eid: pl.Tensor[[VOCAB, TOPK], pl.INT32]


@dataclasses.dataclass(frozen=True)
class AttnStacks(Pack):
    """The per-FWD-layer-stacked attention weights and ori KV pool (the traced FWD driver's params)."""

    hc_attn_fn: pl.Tensor[[Any, HC_DIM], pl.FP32]
    hc_attn_scale: pl.Tensor[[Any], pl.FP32]
    hc_attn_base: pl.Tensor[[Any], pl.FP32]
    attn_norm_w: pl.Tensor[[Any], pl.BF16]
    wq_a: pl.Tensor[[Any, Q_LORA], pl.BF16]
    wq_b: pl.Tensor[[Any, H * HEAD_DIM], pl.INT8]
    wq_b_scale: pl.Tensor[[Any], pl.FP32]
    wkv: pl.Tensor[[Any, HEAD_DIM], pl.BF16]
    gamma_cq: pl.Tensor[[Any], pl.BF16]
    gamma_ckv: pl.Tensor[[Any], pl.BF16]
    kv_cache: pl.Tensor[[Any, BLOCK_SIZE, Any, HEAD_DIM], pl.BF16]
    attn_sink: pl.Tensor[[Any], pl.FP32]
    wo_a: pl.Tensor[[Any, O_LORA, O_GROUP_IN], pl.BF16]
    wo_b: pl.Tensor[[Any, O_GROUPS * O_LORA], pl.INT8]
    wo_b_scale: pl.Tensor[[Any], pl.FP32]
    cmp_kv: pl.Tensor[[Any, BLOCK_SIZE, Any, HEAD_DIM], pl.BF16]


@dataclasses.dataclass(frozen=True)
class MoeStacks(Pack):
    """The per-FWD-layer-stacked MoE weights (the traced FWD driver's params)."""

    hc_ffn_fn: pl.Tensor[[Any, HC_DIM], pl.FP32]
    hc_ffn_scale: pl.Tensor[[Any], pl.FP32]
    hc_ffn_base: pl.Tensor[[Any], pl.FP32]
    norm_w: pl.Tensor[[Any], pl.BF16]
    gate_w: pl.Tensor[[Any, D], pl.FP32]
    gate_bias: pl.Tensor[[Any], pl.FP32]
    tid2eid: pl.Tensor[[Any, TOPK], pl.INT32]
    routed_w1: pl.Tensor[[Any, MOE_INTER, D], pl.INT8]
    routed_w1_scale: pl.Tensor[[Any, MOE_INTER], pl.FP32]
    routed_w3: pl.Tensor[[Any, MOE_INTER, D], pl.INT8]
    routed_w3_scale: pl.Tensor[[Any, MOE_INTER], pl.FP32]
    routed_w2: pl.Tensor[[Any, D, MOE_INTER], pl.INT8]
    routed_w2_scale: pl.Tensor[[Any, D], pl.FP32]
    shared_w1: pl.Tensor[[Any, D], pl.INT8]
    shared_w1_scale: pl.Tensor[[Any], pl.FP32]
    shared_w3: pl.Tensor[[Any, D], pl.INT8]
    shared_w3_scale: pl.Tensor[[Any], pl.FP32]
    shared_w2: pl.Tensor[[Any, MOE_INTER], pl.INT8]
    shared_w2_scale: pl.Tensor[[Any], pl.FP32]


@dataclasses.dataclass(frozen=True)
class HcMixView(HcMix):
    """The concrete per-layer geometry of the model's hc mixing weights.

    The operand pack (``packs.HcMix``) is shape-free — a model-agnostic
    grouping — so the per-layer geometry consumed by ``layer_view`` lives
    here, on the view side, one layer above the config read.
    """

    fn: pl.Tensor[[MIX_HC, HC_DIM], pl.FP32]
    base: pl.Tensor[[MIX_HC], pl.FP32]


@dataclasses.dataclass(frozen=True)
class OProjView(OProj):
    """The concrete per-layer geometry of the model's o_proj weights (see ``HcMixView``)."""

    wo_a: pl.Tensor[[O_GROUPS, O_LORA, O_GROUP_IN], pl.BF16]
    wo_b: pl.Tensor[[D, O_GROUPS * O_LORA], pl.INT8]
    wo_b_scale: pl.Tensor[[D], pl.FP32]


@dataclasses.dataclass(frozen=True)
class AttnHead(Pack):
    """The head of one layer's attention view (mixing + projection weights)."""

    hc: HcMixView
    qkv: QkvProj


@dataclasses.dataclass(frozen=True)
class AttnOut(Pack):
    """The tail of one layer's attention view (sink + output projection)."""

    attn_sink: pl.Tensor[[H], pl.FP32]
    o: OProjView


@dataclasses.dataclass(frozen=True)
class AttnKv(Pack):
    """One FWD layer's ori KV cache pool view."""

    kv_cache: pl.Tensor[[ORI_BLOCK_NUM, BLOCK_SIZE, 1, HEAD_DIM], pl.BF16]


attn_head = layer_view(
    "attn_head",
    AttnStacks,
    AttnHead,
    env=globals(),
    # the historical hand-written slices factored this stride (H * HEAD_DIM);
    # spelling it factored keeps the emitted expression tree identical
    stride_exprs={"wq_b_scale": "H * HEAD_DIM"},
    doc="Slice one FWD layer's mixing + qkv projection weights (11 statements).",
)

attn_out = layer_view(
    "attn_out",
    AttnStacks,
    AttnOut,
    env=globals(),
    first="attn_sink",
    doc="Slice one FWD layer's attention sink + output projection (4 statements).",
)


@dataclasses.dataclass(frozen=True)
class CmpKv(Pack):
    """One FWD layer's compressed KV pool view."""

    cmp_kv: pl.Tensor[[CMP_BLOCK_NUM, BLOCK_SIZE, 1, HEAD_DIM], pl.BF16]


attn_kv = layer_view(
    "attn_kv",
    AttnStacks,
    AttnKv,
    env=globals(),
    first="kv_cache",
    doc="Slice one FWD layer's ori KV cache pool out of the stacks (1 statement).",
)

attn_cmp_kv = layer_view(
    "attn_cmp_kv",
    AttnStacks,
    CmpKv,
    env=globals(),
    first="cmp_kv",
    doc="Slice one FWD layer's compressed KV pool out of the stacks (1 statement).",
)


@dataclasses.dataclass(frozen=True)
class RoutedView(Pack):
    """One layer's routed-expert shard — the concrete per-layer geometry of the stacked fields."""

    w1: pl.Tensor[[N_LOCAL, MOE_INTER, D], pl.INT8]
    w1_scale: pl.Tensor[[N_LOCAL, MOE_INTER], pl.FP32]
    w3: pl.Tensor[[N_LOCAL, MOE_INTER, D], pl.INT8]
    w3_scale: pl.Tensor[[N_LOCAL, MOE_INTER], pl.FP32]
    w2: pl.Tensor[[N_LOCAL, D, MOE_INTER], pl.INT8]
    w2_scale: pl.Tensor[[N_LOCAL, D], pl.FP32]


@dataclasses.dataclass(frozen=True)
class SharedView(Pack):
    """One layer's shared-expert weights — the concrete per-layer geometry of the stacked fields."""

    w1: pl.Tensor[[MOE_INTER, D], pl.INT8]
    w1_scale: pl.Tensor[[MOE_INTER], pl.FP32]
    w3: pl.Tensor[[MOE_INTER, D], pl.INT8]
    w3_scale: pl.Tensor[[MOE_INTER], pl.FP32]
    w2: pl.Tensor[[D, MOE_INTER], pl.INT8]
    w2_scale: pl.Tensor[[D], pl.FP32]


@dataclasses.dataclass(frozen=True)
class MoeView(Pack):
    """One layer's MoE operand groups, sliced from the stacks."""

    hc: HcMixView
    router: MoeRouter
    routed: RoutedView
    shared: SharedView


layer_moe = layer_view(
    "layer_moe",
    MoeStacks,
    MoeView,
    env=globals(),
    doc="Slice one FWD layer's MoE operand groups out of the stacks.",
)
