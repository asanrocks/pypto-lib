# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# You should refer to the License for details. You should not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT OF MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""The prefill layer-step vocabulary: one attention kind + MoE, shared.

The prefill twin of ``decode_steps``: the three step expansions are the
prefill model's per-layer composition — attention (whole-batch operands,
paged block-table addressing), then MoE — used by the packed forward
driver (``prefill_fwd``) and the MTP prefill layer. The per-request
chunked layer kernel (``prefill_layer_core``) deliberately does NOT use
these: it composes per-tile slices at a different granularity, a
genuinely different program.

The attention leaf arrives as a LEADING CALLABLE ARG (the flat jit-inline
shim); ``StepCtx`` fields are unannotated host values (never a kernel
ABI), keeping the module geometry-free.
"""

import dataclasses
from typing import Any

import pypto.language as pl

from packs import CmpState, IdxKv, Pack

@dataclasses.dataclass(frozen=True)
class SwaCtx:
    """The operand groups the prefill SWA step reads (built once per driver body).

    The narrow ctx base: an SWA-only host (the MTP prefill layer) carries
    exactly these. Values only — the per-step views are built by the driver
    and passed alongside; expansions cannot nest.
    """

    freqs_cos: Any
    freqs_sin: Any
    ori_block_table: Any
    ori_slot_mapping: Any
    position_ids: Any
    moe_windows: Any
    input_ids: Any
    nt: Any
    my_rank: Any


@dataclasses.dataclass(frozen=True)
class StepCtx(SwaCtx):
    """The full cross-step operand groups every prefill attention kind reads.

    Extends SwaCtx with the csa/hca slot mappings and compressor/indexer
    block tables; the mixed-kind host (prefill_fwd) builds this one ctx.
    """

    csa_cmp_slot_mapping: Any
    csa_idx_slot_mapping: Any
    csa_state_slot_mapping: Any
    csa_inner_state_slot_mapping: Any
    hca_cmp_slot_mapping: Any
    hca_state_slot_mapping: Any
    csa_state_table: Any
    csa_inner_state_table: Any
    hca_state_table: Any
    cmp_block_table: Any
    idx_block_table: Any
# The step-ABI view packs (the same shapes layering.py generates its weight
# views into on the refactored side; defined locally so this module is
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


@pl.expand
def swa_step(attention, moe_fn, ctx: SwaCtx, h, kv, o, m, x_in, x_attn, x_hidden, layer_id, epoch):
    """One SWA (ratio-0) layer: attention, then MoE, each in its own scope."""
    with pl.scope():
        attention(
            x_in, *h.hc, *h.qkv, ctx.freqs_cos, ctx.freqs_sin,
            kv, ctx.ori_block_table, ctx.ori_slot_mapping, ctx.position_ids,
            o.attn_sink, *o.o,
            x_attn, ctx.nt,
        )
    with pl.scope():
        moe_fn(
            x_attn, *m.hc, *m.router, ctx.input_ids, *m.routed, *m.shared, x_hidden, *ctx.moe_windows,
            layer_id, ctx.nt, ctx.my_rank, epoch,
        )


@pl.expand
def csa_step(attention, moe_fn, ctx, h, kv, o, c, cmp_kv, idx_kv_cache, idx_kv_scale, m, x_in, x_attn, x_hidden, layer_id, epoch):
    """One CSA (ratio-4) layer: attention, then MoE, each in its own scope."""
    with pl.scope():
        attention(
            x_in, *h.hc, *h.qkv, ctx.freqs_cos, ctx.freqs_sin,
            *c.main_w, *CmpState(c.main_state, ctx.csa_state_table),
            c.hadamard, c.idx_wq_b, c.idx_wq_b_scale, c.weights_proj,
            *c.inner_w, *CmpState(c.inner_state, ctx.csa_inner_state_table),
            kv, ctx.ori_block_table, ctx.ori_slot_mapping,
            cmp_kv, ctx.cmp_block_table, *IdxKv(idx_kv_cache, idx_kv_scale, ctx.idx_block_table),
            ctx.position_ids, ctx.csa_cmp_slot_mapping, ctx.csa_idx_slot_mapping,
            ctx.csa_state_slot_mapping, ctx.csa_inner_state_slot_mapping,
            o.attn_sink, *o.o,
            x_attn, ctx.nt,
        )
    with pl.scope():
        moe_fn(
            x_attn, *m.hc, *m.router, ctx.input_ids, *m.routed, *m.shared, x_hidden, *ctx.moe_windows,
            layer_id, ctx.nt, ctx.my_rank, epoch,
        )


@pl.expand
def hca_step(attention, moe_fn, ctx, h, kv, o, c, cmp_kv, m, x_in, x_attn, x_hidden, layer_id, epoch):
    """One HCA (ratio-128) layer: attention, then MoE, each in its own scope."""
    with pl.scope():
        attention(
            x_in, *h.hc, *h.qkv, ctx.freqs_cos, ctx.freqs_sin,
            *c.main_w, *CmpState(c.main_state, ctx.hca_state_table),
            kv, ctx.ori_slot_mapping, ctx.ori_block_table,
            cmp_kv, ctx.cmp_block_table,
            ctx.position_ids, ctx.hca_cmp_slot_mapping, ctx.hca_state_slot_mapping,
            o.attn_sink, *o.o,
            x_attn, ctx.nt,
        )
    with pl.scope():
        moe_fn(
            x_attn, *m.hc, *m.router, ctx.input_ids, *m.routed, *m.shared, x_hidden, *ctx.moe_windows,
            layer_id, ctx.nt, ctx.my_rank, epoch,
        )


