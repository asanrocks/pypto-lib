# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# You should refer to the License for details. You should not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT OF MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""The attention-block vocabulary.

Blocks shared across the attention kinds (swa / hca / csa), split out of
their kernels as they recur. The attention kinds own their gather, their
window arithmetic, and their kind-specific pool plumbing; what lands here
is the kind-agnostic paging plumbing they all repeat.

The atoms follow ``quant.py``'s shared-block idiom: ``@pl.expand`` bodies
with ``@pl.jit.inline`` shims for the expansion-hosted call sites, host
knobs unannotated, and every call as a plain top-level assignment / bare
expression statement (the splice contract — see quant.py's sharp-edges
note). Region and scope names are vocabulary-owned strings that cannot
cross a jit-call boundary: the caller keeps its ``pl.at`` region, and any
tensor reshape feeding the atom stays OUTSIDE the caller's region (a
reshape inside a region materializes a tile — see
``compressor.rmsnorm_rope_tail``'s docstring for the ptoas failure that
taught this).
"""

import pypto.language as pl


@pl.expand
def ori_cache_write(kv: pl.Tensor, cache_flat: pl.Tensor, ori_slot_mapping: pl.Tensor, num_tokens: pl.Scalar[pl.INT32]):
    """Write the live kv rows into the flattened paged ori cache.

    Contract: ``kv`` is the ``[tokens, head_dim]`` BF16 rows the qkv
    projection produced (``tokens`` read from its static shape);
    ``cache_flat`` the caller's pre-flattened ``[pool_rows, head_dim]``
    cache view, written through; ``ori_slot_mapping`` the ``[tokens]``
    INT64 row map (a slot < 0 drops the token — the speculative padding
    tail); ``num_tokens`` the staged live-row count. Only rows below
    ``num_tokens`` with a non-negative slot are written.
    """
    tokens = pl.tensor.static_dim(kv, 0)
    for write_t in pl.range(tokens):
        if write_t < num_tokens:
            write_row_raw = pl.read(ori_slot_mapping, [write_t])
            if write_row_raw >= 0:
                write_row = pl.cast(write_row_raw, pl.INDEX)
                cache_flat[write_row : write_row + 1, :] = kv[write_t : write_t + 1, :]


@pl.jit.inline
def ori_cache_write_shim(
    kv: pl.Tensor,
    cache_flat: pl.Tensor,
    ori_slot_mapping: pl.Tensor,
    num_tokens: pl.Scalar[pl.INT32],
):
    """The jit-inline ABI hop over ``ori_cache_write`` (see
    ``quant.int8_row_scales_shim``)."""
    return ori_cache_write(kv, cache_flat, ori_slot_mapping, num_tokens)
