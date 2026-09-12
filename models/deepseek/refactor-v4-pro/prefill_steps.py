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

from typing import Any
from collections.abc import Callable
import dataclasses

import pypto.language as pl
from layering import AttnHead, AttnOut, MoeView
from prefill_attention_csa import CsaKindView
from prefill_attention_hca import HcaKindView

from packs import CmpState, IdxKv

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
@pl.expand
def swa_step(attention: Callable[..., Any], moe_fn: Callable[..., Any], ctx: SwaCtx, h: AttnHead, kv: pl.Tensor, o: AttnOut, m: MoeView, x_in: pl.Tensor, x_attn: pl.Tensor, x_hidden: pl.Tensor, layer_id: pl.Scalar[pl.INT32], epoch: pl.Scalar[pl.INT32]):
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
def csa_step(attention: Callable[..., Any], moe_fn: Callable[..., Any], ctx: StepCtx, h: AttnHead, kv: pl.Tensor, o: AttnOut, c: CsaKindView, cmp_kv: pl.Tensor, idx_kv_cache: pl.Tensor, idx_kv_scale: pl.Tensor, m: MoeView, x_in: pl.Tensor, x_attn: pl.Tensor, x_hidden: pl.Tensor, layer_id: pl.Scalar[pl.INT32], epoch: pl.Scalar[pl.INT32]):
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
def hca_step(attention: Callable[..., Any], moe_fn: Callable[..., Any], ctx: StepCtx, h: AttnHead, kv: pl.Tensor, o: AttnOut, c: HcaKindView, cmp_kv: pl.Tensor, m: MoeView, x_in: pl.Tensor, x_attn: pl.Tensor, x_hidden: pl.Tensor, layer_id: pl.Scalar[pl.INT32], epoch: pl.Scalar[pl.INT32]):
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


