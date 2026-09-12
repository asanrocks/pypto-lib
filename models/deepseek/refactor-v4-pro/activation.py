# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# You should refer to the License for details. You should not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT OF MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""The corpus activation vocabulary.

The FFN activation — bounded SwiGLU — recurs across the MoE expert chain
(the shared and routed experts, previously one verbatim copy each). This
module owns it once. The hyper-connection gates (``sigmoid(mix * scale +
base)``) are a different family and stay at their sites.

The atom follows ``quant.py``'s shared-block idiom: an ``@pl.expand`` body
with a ``@pl.jit.inline`` shim for expansion-hosted call sites, host knobs
unannotated, and the call as a plain top-level assignment (the splice
contract — see quant.py's sharp-edges note). The module reads no config:
the limit is the caller's model knob and always arrives as an argument.
"""

import pypto.language as pl


@pl.expand
def swiglu_limited(gate: pl.Tensor, up: pl.Tensor, limit: float =0.0):
    """Bounded SwiGLU: ``gate`` clipped to ``(-inf, limit]`` and ``up`` to
    ``[-limit, limit]``, then ``gate * sigmoid(gate) * up``.

    Contract: ``gate``/``up`` are same-shaped staged FP32 views (the
    dequantized gate/up projections). ``limit`` is a host float; the clip
    statements are emitted only when ``limit > 0`` — the model's
    ``swiglu_limit == 0`` means unbounded SwiGLU. Returns the gated
    activation, same shape as the operands.
    """
    if limit > 0.0:
        gate = pl.minimum(gate, limit)
        up = pl.maximum(pl.minimum(up, limit), -limit)
    sigmoid = pl.recip(pl.add(pl.exp(pl.neg(gate)), 1.0))
    return pl.mul(pl.mul(gate, sigmoid), up)


@pl.jit.inline
def swiglu_limited_shim(gate: pl.Tensor, up: pl.Tensor, limit: float =0.0):
    """The jit-inline ABI hop over ``swiglu_limited``.

    A host expansion body cannot call another expansion (one expansion at a
    time per trace), but it can call this jit-inline hop, whose own
    sub-kernel trace gets a fresh expansion context. The pipeline's
    ``inline_functions`` prefix splices the hop away, so the net program is
    the expansion body inside the caller.
    """
    return swiglu_limited(gate, up, limit)
