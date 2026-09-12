# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""DeepSeek-V4 packed prefill SWA attention.

The public contract is single-request token-major prefill: the
layer owns the per-request loop and feeds this op one contiguous run of <=T
tokens. SWA consumes lowered metadata such as position_ids, slot mappings, and
window-ring sparse indices.
"""

from typing import Any
from collections.abc import Callable
import dataclasses

import pypto.language as pl
from golden import TensorSpec, ScalarSpec

from packs import HcMix, OProj, PrefillSwaKv, QkvRope
from config import (
    BLOCK_SIZE,
    FLASH as M,
    INT8_AMAX_EPS,
    INT8_SCALE_MAX,
    PREFILL_BATCH,
    PREFILL_CMP_BLOCK_NUM,
    PREFILL_CMP_MAX_BLOCKS,
    PREFILL_ORI_BLOCK_NUM,
    PREFILL_ORI_MAX_BLOCKS,
    PREFILL_SEQ,
)
from hc_post import golden_hc_post_prefill, hc_post_prefill_shim
from hc_pre import golden_hc_pre, hc_pre
from qkv_proj_rope import (
    golden_qkv_proj_rope,
    materialize_rope_rows_shim,
    qkv_proj_rope_shim,
)
from rmsnorm import golden_rms_norm, rms_norm_shim
from prefill_sparse_attn import (
    _quant_w_per_channel,
    golden_prefill_sparse_attn,
    prefill_sparse_attn_shim,
)


# model geometry — the EP-invariant core from the one owner (geometry.py);
# the instantiation below binds only this module's phase/kind facts.
from geometry import (
    D,
    H,
    HC_DIM,
    HC_MULT,
    HEAD_DIM,
    IDX_TOPK,
    MAX_SEQ_LEN,
    MIX_HC,
    O_GROUPS,
    O_GROUP_IN,
    O_LORA,
    Q_LORA,
    ROPE_DIM,
    ROPE_HEAD_DIM,
    WIN,
)
from attention import ori_cache_write_shim

B = PREFILL_BATCH
S = PREFILL_SEQ
T = B * S

# SWA cache/topk contract. The ratio-0 path has only the sliding-window cache:
# single request, one window page, so the cache block count, the block_table
# length, and the per-request ori-window block count all collapse to 1.
BLOCK_NUM = PREFILL_ORI_BLOCK_NUM
CMP_BLOCK_NUM = PREFILL_CMP_BLOCK_NUM
START_POS = 0

# prefill_sparse_attn cache/topk contract (mirrors prefill_sparse_attn).
SPARSE_ORI_MAX_BLOCKS = PREFILL_ORI_MAX_BLOCKS
SPARSE_ORI_BLOCK_NUM = PREFILL_ORI_BLOCK_NUM
SPARSE_CMP_MAX_BLOCKS = PREFILL_CMP_MAX_BLOCKS


@dataclasses.dataclass(frozen=True)
class Layout:
    """The kind's cache/pool geometry, as one object.

    The composition tier (prefill_layer, prefill_fwd) consumes this
    instead of importing the module constants individually; the CAPS
    names above stay bound for this module's own fixtures and the
    kernel's defaulted host knobs. The values derive exactly as before
    -- the object only groups them.
    """
    ori_block_num: int


LAYOUT = Layout(
    ori_block_num=BLOCK_NUM,
)

# HC tiling, mirrored from hc_pre/hc_post but using prefill B/S/T.

assert WIN == BLOCK_SIZE, "SWA prefill currently assumes one window page per batch"
assert S == WIN, "SWA overlay raw-index contract maps current suffix rows as WIN+t"
assert SPARSE_ORI_BLOCK_NUM == BLOCK_NUM
assert SPARSE_ORI_MAX_BLOCKS <= BLOCK_NUM


@pl.expand
def prefill_attention_swa(
    hc_pre_fn: Callable[..., Any],
    rms_fn: Callable[..., Any],
    rope_rows_fn: Callable[..., Any],
    qkv_fn: Callable[..., Any],
    sparse_attn_fn: Callable[..., Any],
    hc_post_fn: Callable[..., Any],
    x_hc: pl.Tensor[[T, HC_MULT, D], pl.FP32],
    hc: HcMix,
    qkv: QkvRope,
    swa_kv: PrefillSwaKv,
    attn_sink: pl.Tensor[[H], pl.FP32],
    o: OProj,
    x_out: pl.Out[pl.Tensor[[T, HC_MULT, D], pl.FP32]],
    num_tokens: pl.Scalar[pl.INT32],
    tokens: int =T,
    win: int =WIN,
    block_num: int =BLOCK_NUM,
    block_size: int =BLOCK_SIZE,
    ori_max_blocks: int =SPARSE_ORI_MAX_BLOCKS,
    cmp_block_num: int =CMP_BLOCK_NUM,
    cmp_max_blocks: int =SPARSE_CMP_MAX_BLOCKS,
    idx_topk: int =IDX_TOPK,
):
    """The SWA (ratio-0) prefill attention block, as an expansion entrance
    (the jit-shim hop over nested expansion callees).

    An expansion body cannot call another expansion (one expansion at a
    time per trace), so the six leaf blocks arrive as LEADING CALLABLE
    ARGS — jit-inline hops whose own sub-kernel traces get fresh expansion
    contexts (the ``decode_indexer`` pattern). The tier-2 cleanup prefix
    inlines every hop away, so the net inlined program is the fully
    flattened block. The value parameters are the block's operand groups
    — ``HcMix``/``QkvRope``/``PrefillSwaKv``/``OProj`` — packs cross the
    expansion edge and the body references fields directly; geometry is
    host knobs lifted at the operand boundary.

    Contract: ``x_hc``/``x_out`` are ``[tokens, hc_mult, d]`` FP32;
    ``swa_kv.cache`` is the paged sliding-window pool ``[block_num,
    block_size, 1, head_dim]`` addressed by ``swa_kv.block_table``/
    ``swa_kv.ori_slot_mapping``; ``num_tokens`` is the staged active-prefix
    length. Staged contract: ``tokens == batch * seq`` with the inactive
    tail zero-filled.
    """
    # weight-derived geometry from the operand groups (static in both the
    # static and dynamic-extent worlds); token/cache capacities stay params
    hc_mult = pl.tensor.static_dim(x_hc, 1)
    d = pl.tensor.static_dim(x_hc, 2)
    h = pl.tensor.static_dim(attn_sink, 0)
    head_dim = pl.tensor.static_dim(qkv.wkv, 1)
    rope_dim = pl.tensor.static_dim(qkv.freqs_cos, 1)
    q_lora = pl.tensor.static_dim(qkv.wq_a, 1)
    x_mixed = pl.create_tensor([tokens, d], dtype=pl.BF16)
    post = pl.create_tensor([tokens, hc_mult], dtype=pl.FP32)
    comb = pl.create_tensor([tokens, hc_mult * hc_mult], dtype=pl.FP32)
    # Full prefill path mirrors the official block: hc_pre -> qkv/rope -> SWA
    # attention/o_proj -> KV writeback -> hc_post.
    hc_pre_fn(x_hc, hc.fn, hc.scale, hc.base, x_mixed, post, comb)

    x_normed = pl.create_tensor([tokens, d], dtype=pl.BF16)
    rms_tid = rms_fn(x_mixed, qkv.attn_norm_w, x_normed)
    # Defers kv_proj_matmul one hop behind rms_norm so qr_proj_matmul dispatches first.
    late_dep = pl.system.task_dummy(deps=[rms_tid])

    rope_cos_t = pl.create_tensor([tokens, rope_dim], dtype=pl.BF16)
    rope_sin_t = pl.create_tensor([tokens, rope_dim], dtype=pl.BF16)
    rope_rows_fn(
        qkv.freqs_cos,
        qkv.freqs_sin,
        swa_kv.position_ids,
        num_tokens,
        rope_cos_t,
        rope_sin_t,
    )

    # Reuse the shared prefill QKV/RoPE projection to stay aligned with decode.
    q = pl.create_tensor([tokens, h, head_dim], dtype=pl.BF16)
    kv = pl.create_tensor([tokens, head_dim], dtype=pl.BF16)
    qr = pl.create_tensor([tokens, q_lora], dtype=pl.INT8)
    qr_scale = pl.create_tensor([tokens, 1], dtype=pl.FP32)
    qkv_fn(
        x_normed, qkv.wq_a, qkv.wq_b, qkv.wq_b_scale, qkv.wkv,
        rope_cos_t, rope_sin_t,
        qkv.gamma_cq, qkv.gamma_ckv,
        q, kv, qr, qr_scale,
        late_dep,
    )

    kv_cache_flat = pl.reshape(swa_kv.cache, [block_num * block_size, head_dim])
    with pl.at(level=pl.Level.CORE_GROUP, name_hint="prefill_swa_cache_write"):
        ori_cache_write_shim(kv, kv_cache_flat, swa_kv.ori_slot_mapping, num_tokens)

    swa_indices = pl.create_tensor([tokens, win], dtype=pl.INT32)
    with pl.at(level=pl.Level.CORE_GROUP, name_hint="prefill_swa_window_indices"):
        for idx_t in pl.range(tokens):
            idx_row = pl.full([1, win], dtype=pl.INT32, value=-1)
            if idx_t < num_tokens:
                abs_pos = pl.read(swa_kv.position_ids, [idx_t])
                window_valid = pl.min(pl.cast(win, pl.INT32), abs_pos + 1)
                key_start_abs = abs_pos + 1 - window_valid
                for win_col in pl.range(win):
                    win_col_i32 = pl.cast(win_col, pl.INT32)
                    if win_col_i32 < window_valid:
                        key_abs = key_start_abs + win_col_i32
                        blk_slot = key_abs // block_size
                        blk = pl.read(swa_kv.block_table, [pl.cast(blk_slot, pl.INDEX)])
                        if blk >= 0:
                            row = pl.cast(blk * block_size + (key_abs - blk_slot * block_size), pl.INT32)
                            pl.write(idx_row, [0, win_col], row)
            swa_indices = pl.assemble(swa_indices, idx_row, [idx_t, 0])

    cmp_block_table_dummy = pl.create_tensor([cmp_max_blocks], dtype=pl.INT32)
    with pl.at(level=pl.Level.CORE_GROUP, name_hint="prefill_swa_dummy_cmp_table"):
        for dummy_blk in pl.range(cmp_max_blocks):
            pl.write(cmp_block_table_dummy, [dummy_blk], pl.cast(0, pl.INT32))
    cmp_kv_dummy = pl.create_tensor([cmp_block_num, block_size, 1, head_dim], dtype=pl.BF16)
    cmp_indices_dummy = pl.create_tensor([tokens, idx_topk], dtype=pl.INT32)
    with pl.at(level=pl.Level.CORE_GROUP, name_hint="prefill_swa_empty_cmp_meta"):
        for cmp_t in pl.range(tokens):
            cmp_indices_dummy[cmp_t:cmp_t + 1, 0:idx_topk] = pl.full([1, idx_topk], dtype=pl.INT32, value=-1)
    attn_out = pl.create_tensor([tokens, d], dtype=pl.BF16)
    # Flatten the paged caches to rows: the sparse-attn block contracts over flat
    # KV rows; pool capacity stays here with the cache owner.
    ori_kv_flat = pl.reshape(swa_kv.cache, [ori_max_blocks * block_size, head_dim])
    cmp_kv_flat = pl.reshape(cmp_kv_dummy, [cmp_block_num * block_size, head_dim])
    sparse_attn_fn(
        q, ori_kv_flat, swa_indices,
        cmp_kv_flat, cmp_block_table_dummy,
        cmp_indices_dummy,
        attn_sink, num_tokens,
        rope_cos_t, rope_sin_t,
        o.wo_a, o.wo_b, o.wo_b_scale, attn_out,
    )

    hc_post_fn(attn_out, x_hc, post, comb, x_out, num_tokens)
    # The trailing multi-value return is a compared fact: at a discarded call
    # site it materializes the same dead artifacts the inlined jit-inline
    # baseline leaves behind (the manual-inline recipe).
    return swa_kv.cache, x_out


@pl.jit.inline
def prefill_attention_swa_shim(
    x_hc: pl.Tensor[[T, HC_MULT, D], pl.FP32],
    hc_attn_fn: pl.Tensor[[MIX_HC, HC_DIM], pl.FP32],
    hc_attn_scale: pl.Tensor[[3], pl.FP32],
    hc_attn_base: pl.Tensor[[MIX_HC], pl.FP32],
    attn_norm_w: pl.Tensor[[D], pl.BF16],
    wq_a: pl.Tensor[[D, Q_LORA], pl.BF16],
    wq_b: pl.Tensor[[Q_LORA, H * HEAD_DIM], pl.INT8],
    wq_b_scale: pl.Tensor[[H * HEAD_DIM], pl.FP32],
    wkv: pl.Tensor[[D, HEAD_DIM], pl.BF16],
    gamma_cq: pl.Tensor[[Q_LORA], pl.BF16],
    gamma_ckv: pl.Tensor[[HEAD_DIM], pl.BF16],
    freqs_cos: pl.Tensor[[MAX_SEQ_LEN, ROPE_HEAD_DIM], pl.BF16],
    freqs_sin: pl.Tensor[[MAX_SEQ_LEN, ROPE_HEAD_DIM], pl.BF16],
    kv_cache: pl.InOut[pl.Tensor[[BLOCK_NUM, BLOCK_SIZE, 1, HEAD_DIM], pl.BF16]],
    block_table: pl.Tensor[[BLOCK_NUM], pl.INT32],
    ori_slot_mapping: pl.Tensor[[T], pl.INT64],
    position_ids: pl.Tensor[[T], pl.INT32],
    attn_sink: pl.Tensor[[H], pl.FP32],
    wo_a: pl.Tensor[[O_GROUPS, O_LORA, O_GROUP_IN], pl.BF16],
    wo_b: pl.Tensor[[D, O_GROUPS * O_LORA], pl.INT8],
    wo_b_scale: pl.Tensor[[D], pl.FP32],
    x_out: pl.Out[pl.Tensor[[T, HC_MULT, D], pl.FP32]],
    num_tokens: pl.Scalar[pl.INT32],
):
    """The jit-inline ABI hop over the ``prefill_attention_swa`` expansion.

    For traced bodies that must call the block through a callable argument
    (the FWD driver's step expansions) — an expansion body cannot call
    another expansion, but it can call this jit-inline hop, whose own
    sub-kernel trace gets a fresh expansion context. The tier-2 cleanup
    prefix inlines the hop away. The flat parameters are the historical
    jit-inline ABI verbatim.
    """
    prefill_attention_swa(
        hc_pre, rms_norm_shim, materialize_rope_rows_shim, qkv_proj_rope_shim, prefill_sparse_attn_shim, hc_post_prefill_shim,
        x_hc,
        HcMix(hc_attn_fn, hc_attn_scale, hc_attn_base),
        QkvRope(attn_norm_w, wq_a, wq_b, wq_b_scale, wkv, gamma_cq, gamma_ckv, freqs_cos, freqs_sin),
        PrefillSwaKv(kv_cache, block_table, ori_slot_mapping, position_ids),
        attn_sink,
        OProj(wo_a, wo_b, wo_b_scale),
        x_out,
        num_tokens,
    )
    return kv_cache, x_out


@pl.jit
def prefill_attention_swa_test(
    x_hc: pl.Tensor[[T, HC_MULT, D], pl.FP32],
    hc_attn_fn: pl.Tensor[[MIX_HC, HC_DIM], pl.FP32],
    hc_attn_scale: pl.Tensor[[3], pl.FP32],
    hc_attn_base: pl.Tensor[[MIX_HC], pl.FP32],
    attn_norm_w: pl.Tensor[[D], pl.BF16],
    wq_a: pl.Tensor[[D, Q_LORA], pl.BF16],
    wq_b: pl.Tensor[[Q_LORA, H * HEAD_DIM], pl.INT8],
    wq_b_scale: pl.Tensor[[H * HEAD_DIM], pl.FP32],
    wkv: pl.Tensor[[D, HEAD_DIM], pl.BF16],
    gamma_cq: pl.Tensor[[Q_LORA], pl.BF16],
    gamma_ckv: pl.Tensor[[HEAD_DIM], pl.BF16],
    freqs_cos: pl.Tensor[[MAX_SEQ_LEN, ROPE_HEAD_DIM], pl.BF16],
    freqs_sin: pl.Tensor[[MAX_SEQ_LEN, ROPE_HEAD_DIM], pl.BF16],
    kv_cache: pl.InOut[pl.Tensor[[BLOCK_NUM, BLOCK_SIZE, 1, HEAD_DIM], pl.BF16]],
    block_table: pl.Tensor[[BLOCK_NUM], pl.INT32],
    ori_slot_mapping: pl.Tensor[[T], pl.INT64],
    position_ids: pl.Tensor[[T], pl.INT32],
    attn_sink: pl.Tensor[[H], pl.FP32],
    wo_a: pl.Tensor[[O_GROUPS, O_LORA, O_GROUP_IN], pl.BF16],
    wo_b: pl.Tensor[[D, O_GROUPS * O_LORA], pl.INT8],
    wo_b_scale: pl.Tensor[[D], pl.FP32],
    x_out: pl.Out[pl.Tensor[[T, HC_MULT, D], pl.FP32]],
    num_tokens: pl.Scalar[pl.INT32],
):
    prefill_attention_swa(
        hc_pre, rms_norm_shim, materialize_rope_rows_shim, qkv_proj_rope_shim, prefill_sparse_attn_shim, hc_post_prefill_shim,
        x_hc,
        HcMix(hc_attn_fn, hc_attn_scale, hc_attn_base),
        QkvRope(attn_norm_w, wq_a, wq_b, wq_b_scale, wkv, gamma_cq, gamma_ckv, freqs_cos, freqs_sin),
        PrefillSwaKv(kv_cache, block_table, ori_slot_mapping, position_ids),
        attn_sink, OProj(wo_a, wo_b, wo_b_scale),
        x_out, num_tokens,
    )
    return kv_cache, x_out


def _quant_w_per_output_channel(w: Any):
    import torch

    amax = w.float().abs().amax(dim=0).clamp_min(INT8_AMAX_EPS)
    scale_quant = INT8_SCALE_MAX / amax
    scaled = w.float() * scale_quant.view(1, -1)
    w_i32 = torch.round(scaled).to(torch.int32)
    w_i32 = torch.clamp(w_i32, -int(INT8_SCALE_MAX), int(INT8_SCALE_MAX))
    w_i8 = w_i32.to(torch.float16).to(torch.int8)
    return w_i8, (1.0 / scale_quant).float()


def golden_prefill_attention_swa(tensors: dict[str, Any]):
    """Torch reference for token-major packed SWA prefill."""
    import torch

    num_tokens = int(tensors["num_tokens"])
    x_hc_rect = tensors["x_hc"].view(B, S, HC_MULT, D)
    x_hc_flat = x_hc_rect.view(T, HC_MULT, D)
    x_mixed = torch.zeros(T, D, dtype=torch.bfloat16)
    post = torch.zeros(T, HC_MULT, dtype=torch.float32)
    comb = torch.zeros(T, HC_MULT * HC_MULT, dtype=torch.float32)
    golden_hc_pre({
        "x": x_hc_flat,
        "hc_fn": tensors["hc_attn_fn"],
        "hc_scale": tensors["hc_attn_scale"],
        "hc_base": tensors["hc_attn_base"],
        "x_mixed": x_mixed,
        "post": post,
        "comb": comb,
    })

    q = torch.zeros(T, H, HEAD_DIM, dtype=torch.bfloat16)
    kv = torch.zeros(T, HEAD_DIM, dtype=torch.bfloat16)
    qr = torch.zeros(T, Q_LORA, dtype=torch.int8)
    qr_scale = torch.zeros(T, 1, dtype=torch.float32)
    rope_cos_t = torch.zeros(T, ROPE_DIM, dtype=torch.bfloat16)
    rope_sin_t = torch.zeros(T, ROPE_DIM, dtype=torch.bfloat16)
    x_normed = golden_rms_norm(x_mixed, tensors["attn_norm_w"])
    positions = tensors["position_ids"].to(torch.long)
    rope_cos_t = tensors["freqs_cos"].index_select(0, positions).contiguous()
    rope_sin_t = tensors["freqs_sin"].index_select(0, positions).contiguous()
    golden_qkv_proj_rope({
        "x": x_normed,
        "wq_a": tensors["wq_a"],
        "wq_b": tensors["wq_b"],
        "wq_b_scale": tensors["wq_b_scale"],
        "wkv": tensors["wkv"],
        "rope_cos": rope_cos_t,
        "rope_sin": rope_sin_t,
        "gamma_cq": tensors["gamma_cq"],
        "gamma_ckv": tensors["gamma_ckv"],
        "q": q,
        "kv": kv,
        "qr": qr,
        "qr_scale": qr_scale,
    })

    kv_cache_in = tensors["kv_cache"].clone()
    kv_cache_flat = kv_cache_in.view(BLOCK_NUM * BLOCK_SIZE, HEAD_DIM)
    for t in range(num_tokens):
        dst_row = int(tensors["ori_slot_mapping"][t].item())
        if dst_row >= 0:
            kv_cache_flat[dst_row, :] = kv[t]

    def cache_row_from_table(table: Any, slot: Any):
        block = slot // BLOCK_SIZE
        intra = slot % BLOCK_SIZE
        phys_block = int(table[block].item())
        if phys_block < 0:
            return -1
        return phys_block * BLOCK_SIZE + intra

    def build_swa_metadata():
        idx = torch.full((T, WIN), -1, dtype=torch.int32)
        pos = tensors["position_ids"]
        table = tensors["block_table"]
        for t in range(num_tokens):
            abs_pos = int(pos[t].item())
            window_valid = min(WIN, abs_pos + 1)
            key_start_abs = abs_pos + 1 - window_valid
            for k, key_abs in enumerate(range(key_start_abs, abs_pos + 1)):
                row = cache_row_from_table(table, key_abs)
                if row >= 0:
                    idx[t, k] = row
        return idx

    attn_out = torch.zeros(T, D, dtype=torch.bfloat16)
    golden_prefill_sparse_attn({
        "q": q,
        "ori_kv": kv_cache_in,
        "swa_indices": build_swa_metadata(),
        "cmp_kv": torch.zeros(CMP_BLOCK_NUM, BLOCK_SIZE, 1, HEAD_DIM, dtype=torch.bfloat16),
        "cmp_block_table": torch.zeros(SPARSE_CMP_MAX_BLOCKS, dtype=torch.int32),
        "cmp_indices": torch.full((T, IDX_TOPK), -1, dtype=torch.int32),
        "attn_sink": tensors["attn_sink"],
        "num_tokens": tensors["num_tokens"],
        "freqs_cos": rope_cos_t,
        "freqs_sin": rope_sin_t,
        "wo_a": tensors["wo_a"],
        "wo_b": tensors["wo_b"],
        "wo_b_scale": tensors["wo_b_scale"],
        "attn_out": attn_out,
    })

    tensors["kv_cache"][:] = kv_cache_in

    y = torch.zeros(T, HC_MULT, D, dtype=torch.float32)
    golden_hc_post_prefill({
        "x": attn_out.view(T, D),
        "residual": x_hc_flat,
        "post": post,
        "comb": comb,
        "y": y,
        "num_tokens": tensors["num_tokens"],
    })
    tensors["x_out"][:] = y


def build_tensor_specs(start_pos: int = START_POS, num_tokens: int = T) -> list[TensorSpec | ScalarSpec]:
    import torch
    from golden import ScalarSpec, TensorSpec
    from rope_tables import build_deepseek_v4_rope_tables

    shared_freqs_cos, shared_freqs_sin = build_deepseek_v4_rope_tables(M, 0, dtype=torch.bfloat16)

    # Single-request geometry: q_len = num_tokens (active prefix), context_len =
    # start_pos (absolute position base, a multiple of S=WIN under chunked prefill).
    context_len = start_pos
    q_len = num_tokens

    if num_tokens <= 0 or num_tokens > T:
        raise ValueError(f"num_tokens must be in [1, {T}], got {num_tokens}")
    max_position = context_len + q_len
    if context_len < 0:
        raise ValueError(f"context_len must be non-negative, got {context_len}")
    if max_position > MAX_SEQ_LEN:
        raise ValueError(f"position_ids exceed MAX_SEQ_LEN={MAX_SEQ_LEN}: got {max_position}")


    def token_pos():
        # Single-request absolute positions: pos[t] = context_len + local_idx
        # Padding rows keep their arange default; they are inactive.
        pos = torch.arange(T, dtype=torch.int32)
        for local_s in range(q_len):
            pos[local_s] = context_len + local_s
        return pos

    def init_x_hc():
        x = torch.empty(T, HC_MULT, D).uniform_(-1, 1)
        x[num_tokens:] = 0
        return x
    # Real layer-0 (SWA) hc_attn scale/base (fn synthetic at real magnitude). A synthetic
    # scale=0.5/base=0 leaves hc_pre post~=1 + near-uniform comb, cancelling attn_out and the
    # hc residual to near-zero in x_out where quant noise blows up the relative tail. Mirrors
    # decode_attention_swa.
    def init_hc_attn_fn():
        return torch.randn(MIX_HC, HC_DIM) * 0.039
    def init_hc_attn_scale():
        return torch.tensor([2.076026, 0.018729, 0.245936])
    def init_hc_attn_base():
        return torch.tensor([
            3.9083, -2.0399, -2.2033, -2.017,
            -2.4443, -10.3158, -8.9943, -6.3581,
            9.8577, -9.5177, -24.8724, -22.8929,
            -21.545, 0.7791, -3.386, 1.1948,
            -20.9605, -0.7702, 1.4218, -4.8994,
            1.5177, -29.7663, -30.1413, -1.2413,
        ])
    def init_attn_norm_w():
        return torch.ones(D)
    def init_wq_a():
        return (torch.rand(D, Q_LORA) - 0.5) * D ** -0.5
    def init_wq_b():
        return (torch.rand(Q_LORA, H * HEAD_DIM) - 0.5) * Q_LORA ** -0.5
    def init_wkv():
        return (torch.rand(D, HEAD_DIM) - 0.5) * D ** -0.5
    def init_gamma_cq():
        return torch.ones(Q_LORA)
    def init_gamma_ckv():
        return torch.ones(HEAD_DIM)
    def init_freqs_cos():
        return shared_freqs_cos.clone()
    def init_freqs_sin():
        return shared_freqs_sin.clone()
    def init_block_table():
        tbl = torch.full((BLOCK_NUM,), -1, dtype=torch.int32)
        for block in range(BLOCK_NUM):
            tbl[block] = block
        return tbl
    def cache_row_from_table(table: Any, slot: Any):
        block = slot // BLOCK_SIZE
        intra = slot % BLOCK_SIZE
        phys_block = int(table[block].item())
        if phys_block < 0:
            return -1
        return phys_block * BLOCK_SIZE + intra
    def init_kv_cache():
        cache = torch.zeros(BLOCK_NUM, BLOCK_SIZE, 1, HEAD_DIM)
        cache_flat = cache.view(BLOCK_NUM * BLOCK_SIZE, HEAD_DIM)
        table = init_block_table()
        start = max(0, context_len - WIN)
        for abs_pos in range(start, context_len):
            row = cache_row_from_table(table, abs_pos)
            value = (torch.rand(HEAD_DIM,) - 0.5) * 0.1
            if row >= 0:
                cache_flat[row] = value.to(torch.bfloat16)
        return cache
    def init_ori_slot_mapping():
        mapping = torch.full((T,), -1, dtype=torch.int64)
        pos = token_pos()
        table = init_block_table()
        for t in range(num_tokens):
            mapping[t] = cache_row_from_table(table, int(pos[t].item()))
        return mapping
    def init_position_ids():
        return token_pos()
    def init_attn_sink():
        return torch.zeros(H)
    def init_wo_a():
        return (torch.rand(O_GROUPS, O_LORA, O_GROUP_IN) - 0.5) * O_GROUP_IN ** -0.5
    def init_wo_b():
        return (torch.rand(D, O_GROUPS * O_LORA) - 0.5) * (O_GROUPS * O_LORA) ** -0.5

    wq_b_bf16 = init_wq_b().to(torch.bfloat16)
    wq_b_i8, wq_b_scale = _quant_w_per_output_channel(wq_b_bf16)
    wo_b_bf16 = init_wo_b().to(torch.bfloat16)
    wo_b_i8, wo_b_scale = _quant_w_per_channel(wo_b_bf16)

    return [
        TensorSpec("x_hc", [T, HC_MULT, D], torch.float32, init_value=init_x_hc),
        TensorSpec("hc_attn_fn", [MIX_HC, HC_DIM], torch.float32, init_value=init_hc_attn_fn),
        TensorSpec("hc_attn_scale", [3], torch.float32, init_value=init_hc_attn_scale),
        TensorSpec("hc_attn_base", [MIX_HC], torch.float32, init_value=init_hc_attn_base),
        TensorSpec("attn_norm_w", [D], torch.bfloat16, init_value=init_attn_norm_w),
        TensorSpec("wq_a", [D, Q_LORA], torch.bfloat16, init_value=init_wq_a),
        TensorSpec("wq_b", [Q_LORA, H * HEAD_DIM], torch.int8, init_value=lambda: wq_b_i8),
        TensorSpec("wq_b_scale", [H * HEAD_DIM], torch.float32, init_value=lambda: wq_b_scale),
        TensorSpec("wkv", [D, HEAD_DIM], torch.bfloat16, init_value=init_wkv),
        TensorSpec("gamma_cq", [Q_LORA], torch.bfloat16, init_value=init_gamma_cq),
        TensorSpec("gamma_ckv", [HEAD_DIM], torch.bfloat16, init_value=init_gamma_ckv),
        TensorSpec("freqs_cos", [MAX_SEQ_LEN, ROPE_HEAD_DIM], torch.bfloat16, init_value=init_freqs_cos),
        TensorSpec("freqs_sin", [MAX_SEQ_LEN, ROPE_HEAD_DIM], torch.bfloat16, init_value=init_freqs_sin),
        TensorSpec("kv_cache", [BLOCK_NUM, BLOCK_SIZE, 1, HEAD_DIM], torch.bfloat16,
                   init_value=init_kv_cache, is_output=True),
        TensorSpec("block_table", [BLOCK_NUM], torch.int32, init_value=init_block_table),
        TensorSpec("ori_slot_mapping", [T], torch.int64, init_value=init_ori_slot_mapping),
        TensorSpec("position_ids", [T], torch.int32, init_value=init_position_ids),
        TensorSpec("attn_sink", [H], torch.float32, init_value=init_attn_sink),
        TensorSpec("wo_a", [O_GROUPS, O_LORA, O_GROUP_IN], torch.bfloat16, init_value=init_wo_a),
        TensorSpec("wo_b", [D, O_GROUPS * O_LORA], torch.int8, init_value=lambda: wo_b_i8),
        TensorSpec("wo_b_scale", [D], torch.float32, init_value=lambda: wo_b_scale),
        TensorSpec("x_out", [T, HC_MULT, D], torch.float32, is_output=True),
        ScalarSpec("num_tokens", torch.int32, num_tokens),
    ]


def valid_ratio_reldiff(
    num_tokens: int,
    diff_thd: float,
    pct_thd: float,
    max_diff_hd: float,
):
    """Relative-diff comparator restricted to the valid (active) token rows.

    Mirrors decode_attention_swa's ``ratio_reldiff`` bar and prefill_layer's
    ``valid_ratio_reldiff`` pattern: the packed buffer carries up to
    ``T`` rows but only the leading ``num_tokens`` participate in attention
    accuracy. The deterministic zero padding is sliced off so it cannot dilute
    the active-token error ratio.
    """
    from golden import ratio_reldiff

    base_cmp = ratio_reldiff(diff_thd=diff_thd, pct_thd=pct_thd, max_diff_hd=max_diff_hd)

    def cmp(
        actual: Any,
        expected: Any,
        *,
        actual_outputs: Any,
        expected_outputs: Any,
        inputs: Any,
        rtol: float,
        atol: float,
    ):
        tail_nonzero = int(actual[num_tokens:].count_nonzero().item())
        if tail_nonzero:
            return False, f"    inactive x_out tail contains {tail_nonzero} nonzero values"
        return base_cmp(
            actual[:num_tokens],
            expected[:num_tokens],
            actual_outputs=actual_outputs,
            expected_outputs=expected_outputs,
            inputs=inputs,
            rtol=rtol,
            atol=atol,
        )

    cmp.__name__ = f"valid_ratio_reldiff(num_tokens={num_tokens})"
    return cmp


if __name__ == "__main__":
    import argparse
    from golden import ratio_allclose, run_jit

    parser = argparse.ArgumentParser(description="Standalone DeepSeek V4 packed prefill SWA correctness test.")
    parser.add_argument("-p", "--platform", type=str, default="a2a3",
                        choices=["a2a3", "a2a3sim", "a5", "a5sim"])
    parser.add_argument("-d", "--device", type=int, default=0)
    parser.add_argument("--compile-only", action="store_true", default=False)
    parser.add_argument("--start-pos", type=int, default=START_POS,
                        help="context_len (multiple of S=WIN); fixture-only, lowered into token metadata.")
    parser.add_argument("--num-tokens", type=int, default=T,
                        help="Active token count (q_len), capped by T; passed to the kernel as num_tokens.")
    parser.add_argument("--enable-l2-swimlane", action="store_true", default=False)
    parser.add_argument("--enable-dep-gen", action="store_true", default=False)
    parser.add_argument("--dump-passes", action="store_true", default=False)
    args = parser.parse_args()
    compare_tokens = args.num_tokens

    result = run_jit(
        fn=prefill_attention_swa_test,
        specs=build_tensor_specs(
            args.start_pos,
            args.num_tokens,
        ),
        golden_fn=golden_prefill_attention_swa,
        compile_cfg=dict(dump_passes=args.dump_passes),
        runtime_cfg=dict(
            platform=args.platform,
            device_id=args.device,
            enable_l2_swimlane=args.enable_l2_swimlane,
            enable_dep_gen=args.enable_dep_gen,
        ),
        compile_only=args.compile_only,
        rtol=1e-2,
        atol=1e-2,
        compare_fn={
            "x_out": valid_ratio_reldiff(compare_tokens, diff_thd=3e-3, pct_thd=0.005, max_diff_hd=1),
            "kv_cache": ratio_allclose(atol=1e-4, rtol=1e-2),
        },
    )
    if not result.passed:
        if result.error:
            print(result.error)
        raise SystemExit(1)
