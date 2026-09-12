# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# You should refer to the License for details. You should not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT OF MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""The model's layer schedule — the one place the architecture is spelled out.

Which attention kind each layer runs is model architecture, not phase
knowledge, yet every driver and single-layer kernel needs it (to dispatch a
layer, to stack per-kind weights, to size the per-kind pools). The four
composition modules previously carried their own copies of the counts, the
kind lookup, and the layer-id validation; they now import them from here.

The schedule (DeepSeek-V4 Flash, 43 hidden layers):

    layer 0, 1                -> swa   (ratio-0 sliding window)
    layer 2, 4, ..., 40       -> csa   (ratio 4;  20 layers, alternating)
    layer 3, 5, ..., 41       -> hca   (ratio 128; 20 layers, alternating)
    layer 42                  -> csa   (the final layer)

CSA total = 20 (loop) + 1 (last) = 21; HCA total = 20.

Host-side knowledge only: nothing here is read by a kernel body at trace
time beyond the plain ints below (the drivers import them into their own
namespaces, where their kernels capture them).
"""

from config import FLASH as MODEL_CONFIG

# The counts are DERIVED from the model's compress-ratio table — the single
# source of truth — not restated. The pattern check below is what makes the
# kernels' dispatch arithmetic (decode_fwd/prefill_fwd unroll layers 0-1 as
# swa, alternate csa(even)/hca(odd) over 2..FWD_LAST_LAYER-1, and finish with
# a csa layer; decode_layer/prefill_layer dispatch by ``layer_id < 2`` and
# ``layer_id % 2``) a faithful reading of the table rather than a parallel
# copy of it.
_RATIOS = MODEL_CONFIG.compress_ratios

MODEL_NUM_LAYERS = MODEL_CONFIG.num_hidden_layers
FWD_NUM_LAYERS = MODEL_NUM_LAYERS
CSA_NUM_LAYERS = sum(ratio == 4 for ratio in _RATIOS[:FWD_NUM_LAYERS])
HCA_NUM_LAYERS = sum(ratio == 128 for ratio in _RATIOS[:FWD_NUM_LAYERS])

assert MODEL_NUM_LAYERS == 43, "DeepSeek-V4 Flash hidden layer count changed"
assert len(_RATIOS) in (FWD_NUM_LAYERS, FWD_NUM_LAYERS + 1), "compress_ratios: hidden layers (+ optional MTP tail)"
if len(_RATIOS) == FWD_NUM_LAYERS + 1:
    assert _RATIOS[-1] == 0, "the table's extra entry is the MTP layer (ratio 0)"
assert _RATIOS[:2] == (0, 0), "the first two layers must be swa (ratio 0)"
assert _RATIOS[FWD_NUM_LAYERS - 1] == 4, "the final hidden layer must be csa (ratio 4)"
assert all(_RATIOS[i] == 4 for i in range(2, FWD_NUM_LAYERS - 1, 2)), "even layers 2.. must be csa"
assert all(_RATIOS[i] == 128 for i in range(3, FWD_NUM_LAYERS - 1, 2)), "odd layers 3.. must be hca"

# FWD index of the last layer (indexes per-FWD-layer stacked weights, not csa order).
FWD_LAST_LAYER = FWD_NUM_LAYERS - 1
# The final csa layer's kind-loop index (the csa layers run 0..20 in kind order).
CSA_LAST_ORDER = CSA_NUM_LAYERS - 1
# The packed FWD drivers' MoE epoch counter ends here (their unrolled-step bookkeeping).
LAST_MOE_EPOCH = 2 * HCA_NUM_LAYERS + 3
# The MTP layer sits after the hidden layers — it is the compress-ratio table's
# optional trailing entry (ratio 0) and gets the first MoE epoch slot.
MTP_LAYER_ID = MODEL_NUM_LAYERS
MTP_MOE_EPOCH = 1


def validate_layer_id(layer_id: int):
    """Loudly reject a layer id outside the model's hidden layers."""
    if not 0 <= layer_id < MODEL_NUM_LAYERS:
        raise ValueError(
            f"layer_id must be in [0, {MODEL_NUM_LAYERS - 1}] "
            f"for {MODEL_CONFIG.name} hidden layers, got {layer_id}"
        )


def attention_kind_for_layer(layer_id: int):
    """The attention kind a layer runs, from the model's compress-ratio table."""
    validate_layer_id(layer_id)
    ratio = MODEL_CONFIG.compress_ratios[layer_id]
    if ratio == 0:
        return "swa"
    if ratio == 128:
        return "hca"
    if ratio == 4:
        return "csa"
    raise ValueError(f"unsupported DeepSeek V4 attention compress ratio {ratio} at layer {layer_id}")
