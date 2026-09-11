# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# You should refer to the License for details. You should not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT OF MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""The decode layer-step vocabulary: one attention kind + MoE, shared.

[Mirrored 2026-09-11 with the step-based decode_layer composition: the
refactored corpus hosts this module; the baseline adopts the same step
bodies so the corpora stay in lockstep. The view packs are defined locally
(the refactored side shares them with layering.py's generated views).]

The three step expansions (``swa_step``/``csa_step``/``hca_step``) are the
decode model's per-layer composition — attention, then MoE, each in its
own scope — used both by the packed forward driver (``decode_fwd``, which
feeds them per-layer views) and the single-layer kernel (``decode_layer``,
which feeds them its flat per-layer operands wrapped in the same packs).
``StepCtx`` carries the cross-step operand groups (slot mappings, block
tables, metadata scalars) built once per driver body.

The attention leaf arrives as a LEADING CALLABLE ARG — the flat
jit-inline shim — because an expansion body cannot call another expansion
(the ``decode_indexer`` pattern); the callee's own sub-kernel trace gets a
fresh expansion context, and the cleanup prefix inlines every hop away.
``StepCtx`` fields are deliberately unannotated: it is a host container
of runtime values (never a kernel ABI), and keeping it geometry-free lets
both drivers share it without importing each other's constants.
"""

import dataclasses
from typing import Any

import pypto.language as pl

from config import FLASH as M
from decode_attention_csa import (
    COMPRESS_RATIO as CSA_COMPRESS_RATIO,
    HEAD_DIM as CSA_HEAD_DIM,
    IDX_HEAD_DIM as CSA_IDX_HEAD_DIM,
    IDX_N_HEADS as CSA_IDX_N_HEADS,
    INNER_OUT_DIM as CSA_INNER_OUT_DIM,
    INNER_STATE_BLOCK_NUM as CSA_INNER_STATE_BLOCK_NUM,
    INNER_STATE_BLOCK_SIZE as CSA_INNER_STATE_BLOCK_SIZE,
    INNER_STATE_DIM as CSA_INNER_STATE_DIM,
    MAIN_OUT_DIM as CSA_MAIN_OUT_DIM,
    MAIN_STATE_BLOCK_NUM as CSA_MAIN_STATE_BLOCK_NUM,
    MAIN_STATE_BLOCK_SIZE as CSA_MAIN_STATE_BLOCK_SIZE,
    MAIN_STATE_DIM as CSA_MAIN_STATE_DIM,
)
from decode_attention_hca import (
    COMPRESS_RATIO as HCA_COMPRESS_RATIO,
    COMPRESS_STATE_BLOCK_NUM as HCA_COMPRESS_STATE_BLOCK_NUM,
    COMPRESS_STATE_BLOCK_SIZE as HCA_COMPRESS_STATE_BLOCK_SIZE,
    COMPRESS_STATE_DIM as HCA_COMPRESS_STATE_DIM,
    MAIN_OUT_DIM as HCA_MAIN_OUT_DIM,
)
from packs import CmpState, CsaSlots, HcaSlots, IdxKv, KvPools, MoeWindows, Pack, SeqMeta, SwaKv

D = M.hidden_size
Q_LORA = M.q_lora_rank


# The step-ABI view packs (the same shapes layering.py generates its weight
# views into on the refactored side; defined locally here so this module is
# self-contained). Fields must stay in the layer_view leaf order.


@dataclasses.dataclass(frozen=True)
class QkvProj(Pack):
    """The per-layer-sliced part of the qkv/rope group (rope tables shared, passed via ctx)."""

    attn_norm_w: Any
    wq_a: Any
    wq_b: Any
    wq_b_scale: Any
    wkv: Any
    gamma_cq: Any
    gamma_ckv: Any


@dataclasses.dataclass(frozen=True)
class MoeRouter(Pack):
    """The per-layer MoE routing operands (input_ids shared, passed via ctx)."""

    norm_w: Any
    gate_w: Any
    gate_bias: Any
    tid2eid: Any


@dataclasses.dataclass(frozen=True)
class AttnHead(Pack):
    """The head of one layer's attention view (mixing + projection weights)."""

    hc: Any
    qkv: QkvProj


@dataclasses.dataclass(frozen=True)
class AttnOut(Pack):
    """The tail of one layer's attention view (sink + output projection)."""

    attn_sink: Any
    o: Any


@dataclasses.dataclass(frozen=True)
class RoutedView(Pack):
    """One layer's routed-expert shard."""

    w1: Any
    w1_scale: Any
    w3: Any
    w3_scale: Any
    w2: Any
    w2_scale: Any


@dataclasses.dataclass(frozen=True)
class SharedView(Pack):
    """One layer's shared-expert weights."""

    w1: Any
    w1_scale: Any
    w3: Any
    w3_scale: Any
    w2: Any
    w2_scale: Any


@dataclasses.dataclass(frozen=True)
class MoeView(Pack):
    """One layer's MoE operand groups."""

    hc: Any
    router: MoeRouter
    routed: RoutedView
    shared: SharedView



@dataclasses.dataclass(frozen=True)
class SwaCtx:
    """The operand groups the SWA step reads (built once per driver body).

    The narrow ctx base: an SWA-only host (the MTP layer) carries exactly
    these. Values only — the per-step views are built by the driver and
    passed alongside; expansions cannot nest, so the step bodies take
    their views pre-built.
    """

    freqs_cos: Any
    freqs_sin: Any
    swa_slot_mapping: Any
    swa_indices: Any
    swa_lens: Any
    position_ids: Any
    moe_windows: MoeWindows
    input_ids: Any
    num_tokens: Any
    my_rank: Any


@dataclasses.dataclass(frozen=True)
class StepCtx(SwaCtx):
    """The full cross-step operand groups every attention kind reads.

    Extends SwaCtx with the csa/hca slot groups, sequence metadata and
    compressor/indexer block tables; the mixed-kind hosts (decode_fwd,
    decode_layer) build this one ctx for all three steps.
    """

    csa_slots: CsaSlots
    hca_slots: HcaSlots
    seq: SeqMeta
    csa_state_table: Any
    csa_inner_state_table: Any
    hca_state_table: Any
    cmp_block_table: Any
    idx_block_table: Any


@pl.expand
def swa_step(attention, moe_fn, ctx: SwaCtx, h, kv, o, m, x_in, x_attn, x_hidden, layer_id, epoch):
    """One SWA (ratio-0) layer: attention, then MoE, each in its own scope."""
    with pl.scope():
        attention(
            x_in, *h.hc, *h.qkv, ctx.freqs_cos, ctx.freqs_sin,
            *SwaKv(kv, ctx.swa_slot_mapping, ctx.swa_indices, ctx.swa_lens, ctx.position_ids),
            o.attn_sink, *o.o, x_attn,
        )
    with pl.scope():
        moe_fn(
            x_attn, *m.hc, *m.router, ctx.input_ids, *m.routed, *m.shared, x_hidden, *ctx.moe_windows,
            layer_id, ctx.num_tokens, ctx.my_rank, epoch,
        )


@pl.expand
def csa_step(attention, moe_fn, ctx, h, kv, o, c, cmp_kv, idx_kv_cache, idx_kv_scale, m, x_in, x_attn, x_hidden, layer_id, epoch):
    """One CSA (ratio-4) layer: attention, then MoE, each in its own scope."""
    with pl.scope():
        attention(
            x_in, *h.hc, *h.qkv, ctx.freqs_cos, ctx.freqs_sin,
            *c.main_w, *CmpState(c.main_state, ctx.csa_state_table),
            *c.idx_w,
            *c.inner_w, *CmpState(c.inner_state, ctx.csa_inner_state_table),
            *KvPools(kv, cmp_kv, ctx.cmp_block_table),
            *IdxKv(idx_kv_cache, idx_kv_scale, ctx.idx_block_table),
            *ctx.csa_slots, *ctx.seq,
            o.attn_sink, *o.o, x_attn,
        )
    with pl.scope():
        moe_fn(
            x_attn, *m.hc, *m.router, ctx.input_ids, *m.routed, *m.shared, x_hidden, *ctx.moe_windows,
            layer_id, ctx.num_tokens, ctx.my_rank, epoch,
        )


@pl.expand
def hca_step(attention, moe_fn, ctx, h, kv, o, c, cmp_kv, m, x_in, x_attn, x_hidden, layer_id, epoch):
    """One HCA (ratio-128) layer: attention, then MoE, each in its own scope."""
    with pl.scope():
        attention(
            x_in, *h.hc, *h.qkv, ctx.freqs_cos, ctx.freqs_sin,
            *c.main_w, *CmpState(c.main_state, ctx.hca_state_table),
            *KvPools(kv, cmp_kv, ctx.cmp_block_table),
            *ctx.hca_slots, *ctx.seq,
            o.attn_sink, *o.o, x_attn,
        )
    with pl.scope():
        moe_fn(
            x_attn, *m.hc, *m.router, ctx.input_ids, *m.routed, *m.shared, x_hidden, *ctx.moe_windows,
            layer_id, ctx.num_tokens, ctx.my_rank, epoch,
        )

@dataclasses.dataclass(frozen=True)
class CsaMainCmp(Pack):
    """One CSA kind-layer's main compressor weights (concrete decode geometry)."""

    wkv: pl.Tensor[[CSA_MAIN_OUT_DIM, D], pl.BF16]
    wgate: pl.Tensor[[CSA_MAIN_OUT_DIM, D], pl.BF16]
    ape: pl.Tensor[[CSA_COMPRESS_RATIO, CSA_MAIN_OUT_DIM], pl.FP32]
    norm_w: pl.Tensor[[CSA_HEAD_DIM], pl.BF16]

@dataclasses.dataclass(frozen=True)
class CsaIdxW(Pack):
    """One CSA kind-layer's indexer weights (concrete decode geometry)."""

    wq_b: pl.Tensor[[Q_LORA, CSA_IDX_N_HEADS * CSA_IDX_HEAD_DIM], pl.INT8]
    wq_b_scale: pl.Tensor[[CSA_IDX_N_HEADS * CSA_IDX_HEAD_DIM], pl.FP32]
    weights_proj: pl.Tensor[[D, CSA_IDX_N_HEADS], pl.BF16]
    hadamard_idx: pl.Tensor[[CSA_IDX_HEAD_DIM, CSA_IDX_HEAD_DIM], pl.BF16]

@dataclasses.dataclass(frozen=True)
class CsaInnerCmp(Pack):
    """One CSA kind-layer's inner compressor weights (concrete decode geometry)."""

    wkv: pl.Tensor[[CSA_INNER_OUT_DIM, D], pl.BF16]
    wgate: pl.Tensor[[CSA_INNER_OUT_DIM, D], pl.BF16]
    ape: pl.Tensor[[CSA_COMPRESS_RATIO, CSA_INNER_OUT_DIM], pl.FP32]
    norm_w: pl.Tensor[[CSA_IDX_HEAD_DIM], pl.BF16]

@dataclasses.dataclass(frozen=True)
class CsaKindView(Pack):
    """One CSA kind-layer's operand groups (block tables joined at the call)."""

    main_w: CsaMainCmp
    main_state: pl.Tensor[[CSA_MAIN_STATE_BLOCK_NUM, CSA_MAIN_STATE_BLOCK_SIZE, CSA_MAIN_STATE_DIM], pl.FP32]
    idx_w: CsaIdxW
    inner_w: CsaInnerCmp
    inner_state: pl.Tensor[[CSA_INNER_STATE_BLOCK_NUM, CSA_INNER_STATE_BLOCK_SIZE, CSA_INNER_STATE_DIM], pl.FP32]

@dataclasses.dataclass(frozen=True)
class HcaMainCmp(Pack):
    """One HCA kind-layer's compressor weights (concrete decode geometry)."""

    wkv: pl.Tensor[[HCA_MAIN_OUT_DIM, D], pl.BF16]
    wgate: pl.Tensor[[HCA_MAIN_OUT_DIM, D], pl.BF16]
    ape: pl.Tensor[[HCA_COMPRESS_RATIO, HCA_MAIN_OUT_DIM], pl.FP32]
    norm_w: pl.Tensor[[CSA_HEAD_DIM], pl.BF16]

@dataclasses.dataclass(frozen=True)
class HcaKindView(Pack):
    """One HCA kind-layer's operand groups (block table joined at the call)."""

    main_w: HcaMainCmp
    main_state: pl.Tensor[[HCA_COMPRESS_STATE_BLOCK_NUM, HCA_COMPRESS_STATE_BLOCK_SIZE, HCA_COMPRESS_STATE_DIM], pl.FP32]
