# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# You should refer to the License for details. You should not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT OF MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""The corpus INT8 activation-quantization vocabulary.

The symmetric per-row INT8 quant ladder — ``amax -> scale -> row-scale-mul ->
rint/round/trunc`` — recurs across every INT8-GEMM feeder in the corpus (the
sparse-attention o-proj, the qkv/indexer quant feeds, the MoE gate/expert
chains), previously as ~30 verbatim copies. This module owns the ladder once.

Two atoms, mirroring how the sites decompose:

* ``int8_row_scales`` — the amax half: per-row ``scale_max /
  max(amax_eps, rowmax(|x|))`` plus the clamped amax itself. Returns
  ``(sq_row, amax)`` — the raw quantities, no policy: each site states its
  own dequant-scale expression (``recip(sq_row)`` or the ``amax *
  (1/scale_max)`` spelling) at the call site, and the scale column reshape
  stays at the site too.
* ``int8_quant_ladder`` — the quant half: the scale-mul + ``FP32 -> INT32
  (rint) -> FP16 (round) -> INT8 (trunc)`` cast ladder over a precomputed
  per-row scale column. Sites whose scale a prior stage precomputed call
  this half alone.

Everything scheduling-relevant stays at the call site: the ``pl.at``/
``pl.spmd`` regions, pipelines, and the tensor ``assemble``/store tail are
per-site decisions, never hoisted here.

Two splice sharp edges, learned the hard way:

* **Call the shim as a plain top-level assignment** (``t = ..._shim(...)``
  then use ``t``). A shim call nested in an item-assignment RHS, inside a
  slice of the call result, or inside another call's args survives the
  pipeline's ``inline_functions`` pass unspliced and breaks codegen ("No
  codegen registered for operation: ..._shim").
* **Never unpack a shim result into ``_``.** A local literally named ``_``
  becomes ``__inlineN`` when its enclosing inline callee is itself spliced
  into a deeper caller — an illegal auto-name base ("IR auto-name base
  cannot contain reserved delimiter '__'"). Bind both elements to real
  names (a dead ``g_amax`` binding is harmless).

The atoms are ``@pl.expand`` bodies (the corpus's shared-block form: the
body executes and emits at every occurrence — no declaration, no call
node), each with the matching ``@pl.jit.inline`` shim for expansion-hosted
call sites: an expansion body cannot call another expansion directly, but
it can call the jit-inline hop, whose own sub-kernel trace gets a fresh
expansion context — the pipeline's ``inline_functions`` prefix splices the
hop away. Jit-hosted kernels call the expansion directly (no hop).
Annotations play no role in the expansion itself; every parameter is
ordinary Python binding, the geometry (``rows``) and the algorithm scalars
included.
"""

import pypto.language as pl

from config import INT8_AMAX_EPS, INT8_SCALE_MAX


@pl.expand
def int8_row_scales(
    x: pl.Tensor,
    rows: int,
    amax_eps: float =INT8_AMAX_EPS,
    scale_max: float =INT8_SCALE_MAX,
):
    """The per-row INT8 quant scale and its clamped amax.

    Contract: ``x`` is a staged ``[rows, cols]`` FP32 view; ``rows`` is a
    host int (the amax is per row — the scale's granularity). Returns
    ``(sq_row, amax)``: the ``[1, rows]`` quant scale (mul by it to
    quantize) and the ``[1, rows]`` clamped row maximum. The dequant scale
    is the scale's reciprocal — or ``amax * (1/scale_max)``, the same
    value — each site states its own spelling at the call site.
    """
    x_abs = pl.abs(x)
    x_row_max = pl.row_max(x_abs)
    x_row_max = pl.reshape(x_row_max, [1, rows])
    amax_floor = pl.full([1, rows], dtype=pl.FP32, value=amax_eps)
    amax = pl.maximum(amax_floor, x_row_max)
    scale_num = pl.full([1, rows], dtype=pl.FP32, value=scale_max)
    sq_row = pl.div(scale_num, amax)
    return sq_row, amax


@pl.jit.inline
def int8_row_scales_shim(
    x: pl.Tensor,
    rows: int,
    amax_eps: float =INT8_AMAX_EPS,
    scale_max: float =INT8_SCALE_MAX,
):
    """The jit-inline ABI hop over ``int8_row_scales``.

    A host expansion body cannot call another expansion (one expansion at a
    time per trace), but it can call this jit-inline hop, whose own
    sub-kernel trace gets a fresh expansion context. The pipeline's
    ``inline_functions`` prefix splices the hop away, so the net program is
    the expansion body inside the caller.
    """
    return int8_row_scales(x, rows, amax_eps, scale_max)


@pl.expand
def int8_quant_ladder(x: pl.Tensor, scale_col: pl.Tensor):
    """Quantize ``x`` by a precomputed per-row scale: the INT8 cast ladder.

    Contract: ``x`` is a staged ``[rows, cols]`` FP32 view and ``scale_col``
    the matching ``[rows, 1]`` quant-scale column. Returns the ``[rows,
    cols]`` INT8 tile: ``x * scale`` through the ``FP32 -> INT32 (rint) ->
    FP16 (round) -> INT8 (trunc)`` ladder — the FP16 hop keeps the cast
    pipeline's historical rounding behavior, do not shortcut it.
    """
    x_scaled = pl.row_expand_mul(x, scale_col)
    x_i32 = pl.cast(x_scaled, target_type=pl.INT32, mode="rint")
    x_half = pl.cast(x_i32, target_type=pl.FP16, mode="round")
    return pl.cast(x_half, target_type=pl.INT8, mode="trunc")


@pl.jit.inline
def int8_quant_ladder_shim(x: pl.Tensor, scale_col: pl.Tensor):
    """The jit-inline ABI hop over ``int8_quant_ladder`` (see
    ``int8_row_scales_shim``)."""
    return int8_quant_ladder(x, scale_col)


@pl.expand
def int8_amax_fold(x: pl.Tensor, acc: pl.Tensor, rows: int):
    """Fold one column-chunk into a running per-row amax accumulator.

    Contract: ``x`` is a staged ``[rows, cols]`` FP32 chunk of the row being
    scanned and ``acc`` the running ``[1, rows]`` accumulator (seeded with
    ``amax_eps`` at the site); returns the updated accumulator. The sites
    whose row width exceeds one tile chunk the scan and fold chunk by chunk;
    the single-shot ``int8_row_scales`` serves the full-width case.
    """
    x_abs = pl.abs(x)
    x_row_max = pl.reshape(pl.row_max(x_abs), [1, rows])
    return pl.maximum(acc, x_row_max)


@pl.jit.inline
def int8_amax_fold_shim(x: pl.Tensor, acc: pl.Tensor, rows: int):
    """The jit-inline ABI hop over ``int8_amax_fold`` (see
    ``int8_row_scales_shim``)."""
    return int8_amax_fold(x, acc, rows)


@pl.expand
def int8_zero(rows: int, cols: int):
    """An INT8 zero tile — via the FP16->INT8 cast, not a direct pl.full.

    A direct ``pl.full`` INT8 hits an i8 texpands wall; the FP16 zero +
    ``trunc`` cast is the workaround. Used for pad-row zero-fills beside
    quantized buffers.
    """
    zero_half = pl.full([rows, cols], dtype=pl.FP16, value=0.0)
    return pl.cast(zero_half, target_type=pl.INT8, mode="trunc")


@pl.jit.inline
def int8_zero_shim(rows: int, cols: int):
    """The jit-inline ABI hop over ``int8_zero`` (see
    ``int8_row_scales_shim``)."""
    return int8_zero(rows, cols)
