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
layers, a staged scalar inside the loop. One ``@pl.expand`` body therefore
serves every occurrence (host int and staged scalar flow through the same
Python arithmetic), emitting the slice statements verbatim at each call.

The drivers compose the attention view as ``attn_head`` + the kv slice
(inlined at its original statement position) + ``attn_out``; decode's
unrolled layers are head/kv/out-contiguous, the prefill loop interleaves
kind-specific slices between the head and the kv/out parts. The layer
index convention: attention and MoE stacks are per-FWD-layer
(dim-0 extent = one layer's operand), so ``layer`` is the FWD layer id
(0, 1, csa_layer, hca_layer, FWD_LAST_LAYER). Kind-specific stacks (the
CSA/HCA compressor and indexer weights) are stacked per-kind-layer and are
sliced by the drivers themselves, next to their call sites.

Slice statement order inside each helper mirrors the drivers' original
blocks — the IR-equality contract makes statement order part of the
program, so extraction happens along statement boundaries only.
"""

import dataclasses
from typing import Any

import pypto.language as pl

from config import BLOCK_SIZE, DECODE_ORI_BLOCK_NUM, FLASH as M
from moe import MOE_INTER, N_EXPERTS_GLOBAL, N_LOCAL, TOPK, VOCAB
from packs import HcMix, OProj, Pack, RoutedExperts, SharedExperts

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

# the ori KV pool geometry is shared by decode and prefill (config)
ORI_BLOCK_NUM = DECODE_ORI_BLOCK_NUM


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
    shared_w2: pl.Tensor[[D, Any], pl.INT8]
    shared_w2_scale: pl.Tensor[[D], pl.FP32]


@dataclasses.dataclass(frozen=True)
class AttnHead(Pack):
    """The head of one layer's attention view (mixing + projection weights)."""

    hc: HcMix
    qkv: QkvProj


@dataclasses.dataclass(frozen=True)
class AttnOut(Pack):
    """The tail of one layer's attention view (sink + output projection)."""

    attn_sink: pl.Tensor[[H], pl.FP32]
    o: OProj


@pl.expand
def attn_head(s: AttnStacks, layer) -> AttnHead:
    """Slice one FWD layer's mixing + qkv projection weights (11 statements)."""
    hc_attn_fn = pl.slice(s.hc_attn_fn, [MIX_HC, HC_DIM], [layer * MIX_HC, 0])
    hc_attn_scale = pl.slice(s.hc_attn_scale, [3], [layer * 3])
    hc_attn_base = pl.slice(s.hc_attn_base, [MIX_HC], [layer * MIX_HC])
    attn_norm_w = pl.slice(s.attn_norm_w, [D], [layer * D])
    wq_a = pl.slice(s.wq_a, [D, Q_LORA], [layer * D, 0])
    wq_b = pl.slice(s.wq_b, [Q_LORA, H * HEAD_DIM], [layer * Q_LORA, 0])
    wq_b_scale = pl.slice(s.wq_b_scale, [H * HEAD_DIM], [layer * H * HEAD_DIM])
    wkv = pl.slice(s.wkv, [D, HEAD_DIM], [layer * D, 0])
    gamma_cq = pl.slice(s.gamma_cq, [Q_LORA], [layer * Q_LORA])
    gamma_ckv = pl.slice(s.gamma_ckv, [HEAD_DIM], [layer * HEAD_DIM])
    return AttnHead(hc=HcMix(hc_attn_fn, hc_attn_scale, hc_attn_base),
                    qkv=QkvProj(attn_norm_w, wq_a, wq_b, wq_b_scale, wkv, gamma_cq, gamma_ckv))


@pl.expand
def attn_out(s: AttnStacks, layer) -> AttnOut:
    """Slice one FWD layer's attention sink + output projection (4 statements)."""
    attn_sink = pl.slice(s.attn_sink, [H], [layer * H])
    wo_a = pl.slice(s.wo_a, [O_GROUPS, O_LORA, O_GROUP_IN], [layer * O_GROUPS, 0, 0])
    wo_b = pl.slice(s.wo_b, [D, O_GROUPS * O_LORA], [layer * D, 0])
    wo_b_scale = pl.slice(s.wo_b_scale, [D], [layer * D])
    return AttnOut(attn_sink=attn_sink, o=OProj(wo_a, wo_b, wo_b_scale))


@dataclasses.dataclass(frozen=True)
class MoeView(Pack):
    """One layer's MoE operand groups, sliced from the stacks."""

    hc: HcMix
    router: MoeRouter
    routed: RoutedExperts
    shared: SharedExperts


@pl.expand
def layer_moe(s: MoeStacks, layer) -> MoeView:
    """Slice one FWD layer's MoE operand groups out of the stacks."""
    hc_ffn_fn = pl.slice(s.hc_ffn_fn, [MIX_HC, HC_DIM], [layer * MIX_HC, 0])
    hc_ffn_scale = pl.slice(s.hc_ffn_scale, [3], [layer * 3])
    hc_ffn_base = pl.slice(s.hc_ffn_base, [MIX_HC], [layer * MIX_HC])
    norm_w = pl.slice(s.norm_w, [D], [layer * D])
    gate_w = pl.slice(s.gate_w, [N_EXPERTS_GLOBAL, D], [layer * N_EXPERTS_GLOBAL, 0])
    gate_bias = pl.slice(s.gate_bias, [N_EXPERTS_GLOBAL], [layer * N_EXPERTS_GLOBAL])
    tid2eid = pl.slice(s.tid2eid, [VOCAB, TOPK], [layer * VOCAB, 0])
    routed_w1 = pl.slice(s.routed_w1, [N_LOCAL, MOE_INTER, D], [layer * N_LOCAL, 0, 0])
    routed_w1_scale = pl.slice(s.routed_w1_scale, [N_LOCAL, MOE_INTER], [layer * N_LOCAL, 0])
    routed_w3 = pl.slice(s.routed_w3, [N_LOCAL, MOE_INTER, D], [layer * N_LOCAL, 0, 0])
    routed_w3_scale = pl.slice(s.routed_w3_scale, [N_LOCAL, MOE_INTER], [layer * N_LOCAL, 0])
    routed_w2 = pl.slice(s.routed_w2, [N_LOCAL, D, MOE_INTER], [layer * N_LOCAL, 0, 0])
    routed_w2_scale = pl.slice(s.routed_w2_scale, [N_LOCAL, D], [layer * N_LOCAL, 0])
    shared_w1 = pl.slice(s.shared_w1, [MOE_INTER, D], [layer * MOE_INTER, 0])
    shared_w1_scale = pl.slice(s.shared_w1_scale, [MOE_INTER], [layer * MOE_INTER])
    shared_w3 = pl.slice(s.shared_w3, [MOE_INTER, D], [layer * MOE_INTER, 0])
    shared_w3_scale = pl.slice(s.shared_w3_scale, [MOE_INTER], [layer * MOE_INTER])
    shared_w2 = pl.slice(s.shared_w2, [D, MOE_INTER], [layer * D, 0])
    shared_w2_scale = pl.slice(s.shared_w2_scale, [D], [layer * D])
    return MoeView(
        hc=HcMix(hc_ffn_fn, hc_ffn_scale, hc_ffn_base),
        router=MoeRouter(norm_w, gate_w, gate_bias, tid2eid),
        routed=RoutedExperts(routed_w1, routed_w1_scale, routed_w3, routed_w3_scale, routed_w2, routed_w2_scale),
        shared=SharedExperts(shared_w1, shared_w1_scale, shared_w3, shared_w3_scale, shared_w2, shared_w2_scale),
    )
