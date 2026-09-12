# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# You should refer to the License for details. You should not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT OF MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""The model's EP-invariant geometry, derived from the config once.

Every block module previously restated this derivation (``D =
M.hidden_size`` and friends appeared in 30+ modules). The kernel bodies
were already pure functions of their contracts — the duplication was
purely host-side instantiation boilerplate. This module is the one owner
of the model's shape vocabulary; block modules import the names they
consume (and thereby re-export, so cross-module consumers bind unchanged).

Scope discipline, both directions:

- **EP-invariant fields only.** The expert-count family (``moe`` /
  ``gate`` / ``expert_*``) stays config-direct: ``moe`` shrinks the
  routed-expert count to the active EP world at import (a documented
  load-bearing order), so those fields must never be hoisted here.
- **Model geometry only.** Phase extents (``B``/``S``/``T`` — decode vs
  prefill) and kind-specific facts (compress ratios, cache pool sizes,
  derived topk widths) stay in the owning block module; they are the
  block's own contract, not the model's.

Both rope-width spellings (``ROPE_HEAD_DIM`` / ``ROPE_DIM``) and both
grouping spellings (``O_GROUP_IN`` written as ``H * HEAD_DIM //
O_GROUPS`` or ``HEADS_PER_GROUP * HEAD_DIM``) bind the same value; the
aliases exist so migrated modules keep their historical vocabulary.
"""

from config import FLASH as M

# attention geometry
D = M.hidden_size
H = M.num_attention_heads
HEAD_DIM = M.head_dim
ROPE_HEAD_DIM = M.qk_rope_head_dim
ROPE_DIM = ROPE_HEAD_DIM
HALF_ROPE = ROPE_HEAD_DIM // 2
NOPE_DIM = M.nope_head_dim
Q_LORA = M.q_lora_rank
WIN = M.sliding_window
MAX_SEQ_LEN = M.max_position_embeddings
EPS = M.rms_norm_eps
SOFTMAX_SCALE = M.softmax_scale

# indexer geometry
IDX_TOPK = M.index_topk
IDX_N_HEADS = M.index_n_heads
IDX_HEAD_DIM = M.index_head_dim

# hyper-connections
HC_MULT = M.hc_mult
MIX_HC = M.mix_hc
HC_DIM = M.hc_dim

# low-rank o-projection
O_LORA = M.o_lora_rank
O_GROUPS = M.o_groups
HEADS_PER_GROUP = H // O_GROUPS
O_GROUP_IN = HEADS_PER_GROUP * HEAD_DIM

assert H % O_GROUPS == 0, "o-projection groups must tile the heads"
assert O_GROUP_IN == H * HEAD_DIM // O_GROUPS, "the two O_GROUP_IN spellings agree"
