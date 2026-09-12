# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# You should refer to the License for details. You should not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT OF MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""The decode layer-step vocabulary: one attention kind + MoE, shared.

The three step expansions (``swa_step``/``csa_step``/``hca_step``) are the
decode model's per-layer composition — attention, then MoE, each in its
own scope — used both by the packed forward driver (``decode_fwd``, which
feeds them per-layer views) and the single-layer kernel (``decode_layer``,
which feeds them its flat per-layer operands wrapped in the same packs).
``StepCtx`` carries the cross-step operand groups (slot mappings, block
tables, metadata scalars) built once per driver body. The per-kind-layer
operand groups (the kind views) are owned by the attention kind modules
(``decode_attention_csa``/``_hca``); this module only wires them.

The attention leaf arrives as a LEADING CALLABLE ARG — the flat
jit-inline shim — because an expansion body cannot call another expansion
(the ``decode_indexer`` pattern); the callee's own sub-kernel trace gets a
fresh expansion context, and the cleanup prefix inlines every hop away.
``StepCtx`` fields are deliberately unannotated: it is a host container
of runtime values (never a kernel ABI), and keeping it geometry-free lets
both drivers share it without importing each other's constants.
"""

from typing import Any
from collections.abc import Callable
import dataclasses

import pypto.language as pl

from packs import CmpState, CsaSlots, HcaSlots, IdxKv, KvPools, MoeWindows, SeqMeta, SwaKv
from layering import AttnHead, AttnOut, MoeView
from decode_attention_csa import CsaKindView
from decode_attention_hca import HcaKindView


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
def swa_step(attention: Callable[..., Any], moe_fn: Callable[..., Any], ctx: SwaCtx, h: AttnHead, kv: pl.Tensor, o: AttnOut, m: MoeView, x_in: pl.Tensor, x_attn: pl.Tensor, x_hidden: pl.Tensor, layer_id: pl.Scalar[pl.INT32], epoch: pl.Scalar[pl.INT32]):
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
def csa_step(attention: Callable[..., Any], moe_fn: Callable[..., Any], ctx: StepCtx, h: AttnHead, kv: pl.Tensor, o: AttnOut, c: CsaKindView, cmp_kv: pl.Tensor, idx_kv_cache: pl.Tensor, idx_kv_scale: pl.Tensor, m: MoeView, x_in: pl.Tensor, x_attn: pl.Tensor, x_hidden: pl.Tensor, layer_id: pl.Scalar[pl.INT32], epoch: pl.Scalar[pl.INT32]):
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
def hca_step(attention: Callable[..., Any], moe_fn: Callable[..., Any], ctx: StepCtx, h: AttnHead, kv: pl.Tensor, o: AttnOut, c: HcaKindView, cmp_kv: pl.Tensor, m: MoeView, x_in: pl.Tensor, x_attn: pl.Tensor, x_hidden: pl.Tensor, layer_id: pl.Scalar[pl.INT32], epoch: pl.Scalar[pl.INT32]):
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

