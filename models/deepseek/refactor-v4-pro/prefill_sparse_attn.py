# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License");
# you should not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied,
# See the License for the specific language governing permissions and
# limitations under the License.
# -----------------------------------------------------------------------------------------------------------
"""DeepSeek-V4 prefill sparse attention with grouped output projection.

The kernel itself is shape-generic: the geometry, the sparse-window width
chain, and the tiling policy live inside the block — the module config below
supplies only this instantiation's defaults and the test wrapper's fixture
shapes."""


import pypto.language as pl

from packs import OProj

from config import (
    BLOCK_SIZE,
    FLASH as M,
    FP32_NEG_INF,
    INT8_AMAX_EPS,
    INT8_SCALE_MAX,
    PREFILL_BATCH,
    PREFILL_CMP_BLOCK_NUM,
    PREFILL_CMP_MAX_BLOCKS,
    PREFILL_ORI_BLOCK_NUM,
    PREFILL_ORI_MAX_BLOCKS,
    PREFILL_SEQ,
)

# Prefill target shape. T is fixed at 128.
# model config — the block's single instantiation below is this module's
# only config read; the kernel itself is a pure function of its contract.
B = PREFILL_BATCH
S = PREFILL_SEQ
T = B * S

D = M.hidden_size
H = M.num_attention_heads
HEAD_DIM = M.head_dim
ROPE_DIM = M.qk_rope_head_dim
HALF_ROPE = ROPE_DIM // 2
ROPE_HALF = HALF_ROPE
NOPE_DIM = M.nope_head_dim
IDX_TOPK = M.index_topk
WIN = M.sliding_window
TOPK = WIN + IDX_TOPK
SOFTMAX_SCALE = M.softmax_scale
O_LORA = M.o_lora_rank
O_GROUPS = M.o_groups
HEADS_PER_GROUP = H // O_GROUPS
O_GROUP_IN = HEADS_PER_GROUP * HEAD_DIM

# Cache shapes.
SUPPORTED_COMPRESS_RATIOS = (0, 4, 128)
DEFAULT_COMPRESS_RATIO = 4
PREFILL_MAX_COMPRESSED = max(1, min(IDX_TOPK, WIN + WIN // 2))
PREFILL_SPARSE_TOPK = min(TOPK, min(WIN, S) + PREFILL_MAX_COMPRESSED)
ORI_MAX_BLOCKS = PREFILL_ORI_MAX_BLOCKS
ORI_BLOCK_NUM = PREFILL_ORI_BLOCK_NUM
CMP_MAX_BLOCKS = PREFILL_CMP_MAX_BLOCKS
CMP_BLOCK_NUM = PREFILL_CMP_BLOCK_NUM
# The fixture surface's copy (the kernel derives its own from the knobs).
PREFILL_ATTN_TILE = 128


@pl.expand
def prefill_sparse_attn(
    q,
    ori_kv_flat,
    swa_indices,
    cmp_kv_flat,
    cmp_block_table,
    cmp_indices,
    attn_sink,
    num_tokens,
    freqs_cos,
    freqs_sin,
    o_proj,
    attn_out,
    t=T,
    s=S,
    h=H,
    head_dim=HEAD_DIM,
    rope_dim=ROPE_DIM,
    win=WIN,
    d=D,
    o_lora=O_LORA,
    o_groups=O_GROUPS,
    softmax_scale=SOFTMAX_SCALE,
    idx_topk=IDX_TOPK,
    block_size=BLOCK_SIZE,
    fp32_neg_inf=FP32_NEG_INF,
    int8_scale_max=INT8_SCALE_MAX,
    int8_amax_eps=INT8_AMAX_EPS,
):
    """Prefill sparse attention + grouped INT8 o_proj, as an expansion
    entrance (the body emits at each call site; the flat jit-inline ABI is
    gone — ``o_proj`` (``OProj``) is a value group, not IR parameters).

    Contract: ``q`` is ``[t, h, head_dim]`` BF16; ``ori_kv_flat``/
    ``cmp_kv_flat`` are the caller-flattened paged KV caches
    ``[pool * block_size, head_dim]`` (pool capacity stays with the cache
    owner); ``swa_indices`` is ``[t, win]`` physical cache slots (-1 =
    masked); ``cmp_block_table`` is the flat compressed-cache page table;
    ``cmp_indices`` is ``[t, idx_topk]`` compressed slots (-1 = masked);
    ``attn_sink`` is ``[h]`` FP32; ``num_tokens`` is the staged valid-token
    count; ``freqs_cos``/``freqs_sin`` are ``[t, rope_dim]`` BF16;
    ``o_proj`` is the ``OProj`` weight group; ``attn_out`` is the
    ``[t, d]`` BF16 output buffer, written whole and returned. The sparse
    window keeps ``min(win, s)`` window rows plus ``prefill_max_compressed``
    compressed rows, padded to whole ``prefill_attn_tile`` blocks (floor 2).
    """
    # geometry from the operands' static shapes
    t = pl.tensor.static_dim(q, 0)
    h = pl.tensor.static_dim(q, 1)
    head_dim = pl.tensor.static_dim(q, 2)
    rope_dim = pl.tensor.static_dim(freqs_cos, 1)
    win = pl.tensor.static_dim(swa_indices, 1)
    idx_topk = pl.tensor.static_dim(cmp_indices, 1)
    d = pl.tensor.static_dim(o_proj.wo_b, 0)
    o_groups = pl.tensor.static_dim(o_proj.wo_a, 0)
    o_lora = pl.tensor.static_dim(o_proj.wo_a, 1)
    # derived geometry
    nope_dim = head_dim - rope_dim
    rope_half = rope_dim // 2
    heads_per_group = h // o_groups
    o_group_in = heads_per_group * head_dim
    topk = win + idx_topk
    # Sparse-window width: cache-first window rows + the compressed tail,
    # split into <=3 merge blocks of prefill_attn_tile rows (floor 2: a
    # single sparse-K block miscompiles in pypto).
    prefill_attn_tile = 128
    prefill_max_compressed = max(1, min(idx_topk, win + win // 2))
    prefill_sparse_topk = min(topk, min(win, s) + prefill_max_compressed)
    prefill_attn_blocks = (prefill_sparse_topk + prefill_attn_tile - 1) // prefill_attn_tile
    prefill_sparse_pad = prefill_attn_blocks * prefill_attn_tile
    # Columns of the padded sparse window that carry real metadata entries.
    sparse_bias_cols = min(topk, prefill_sparse_pad)
    sparse_cmp_bias_cols = max(0, sparse_bias_cols - win)

    # tiling policy (the block's own scheduling decision; mirrors decode)
    head_tile = 16                       # head-tile granularity for storage / merge
    qk_m_tile = 32                       # head rows cube-batched per QK/PV matmul
    gather_token_tile = 4
    bias_token_tile = 16
    quant_token_tile = 8
    rope_out_tok_tile = t // 2
    rope_tile = 16
    rope_interleave_tile = 2 * rope_tile
    a_k_tile = 256                       # proj_a cube K-frag: K*2B = 512B = one a2a3 L2 line (128 wastes half)
    b_k_tile = 256
    quant_tile = 512
    # o_proj per-group decoupling (mirrors decode sparse-attn): proj_a_mm (pure cube) ->
    # quant (PER-GROUP amax, no global barrier) -> proj_b_mm (pure cube INT32 partials) ->
    # proj_b_act (pure vector dequant+sum).
    proj_a_mm_n_tile = 128                    # proj_a cube N frag (L0A/L0B wall); pa_nfrags per group
    proj_b_mm_n_tile = 256                    # proj_b_mm cube N frag (L0C wall)
    proj_b_d_chunk = 1024                     # proj_b d-chunk per task (keeps proj_b at o_groups*pb_dchunks tasks)
    proj_b_act_n_tile = 512                   # proj_b_act vector N frag (UB wall)
    num_quant_t_chunks = 4                    # quant split per (group, token-chunk) over vector cores
    quant_t_chunk = t // num_quant_t_chunks
    proj_b_act_t_tile = 16                    # inner token tile for the o_groups-way INT32->FP32 accumulate
    proj_b_act_tblk = 32                      # proj_b_act token block per task

    # derived tiling
    pa_nfrags = o_lora // proj_a_mm_n_tile
    pb_dchunks = d // proj_b_d_chunk
    pb_act_nreg = d // proj_b_act_n_tile
    pb_act_tblks = t // proj_b_act_tblk

    assert t % quant_token_tile == 0
    assert o_group_in % a_k_tile == 0    # proj_a_mm peels 0:a_k_tile then covers o_group_in // a_k_tile chunks
    assert o_lora % b_k_tile == 0        # proj_b_mm peels 0:b_k_tile then covers o_lora // b_k_tile chunks
    assert d % proj_b_mm_n_tile == 0 and d % proj_b_d_chunk == 0 and proj_b_d_chunk % proj_b_mm_n_tile == 0
    assert t % num_quant_t_chunks == 0 and quant_t_chunk % quant_token_tile == 0
    assert t % proj_b_act_tblk == 0 and proj_b_act_tblk % proj_b_act_t_tile == 0
    assert d % proj_b_act_n_tile == 0 and o_lora % quant_tile == 0

    sparse_kv = pl.create_tensor([t * prefill_sparse_pad, head_dim], dtype=pl.BF16)
    for gather_block in pl.spmd(((t + gather_token_tile - 1) // gather_token_tile) * prefill_attn_blocks, name_hint="gather_kv"):
        gather_token_block = gather_block // prefill_attn_blocks
        gather_sb = gather_block - gather_token_block * prefill_attn_blocks
        gather_t0 = gather_token_block * gather_token_tile
        gather_k0 = gather_sb * prefill_attn_tile
        for gather_dt in pl.range(gather_token_tile):
            gather_t = gather_t0 + gather_dt
            if gather_t < t:
                block_base = gather_t * prefill_sparse_pad + gather_k0
                stage = pl.full([prefill_attn_tile, head_dim], dtype=pl.BF16, value=0.0)
                if gather_t < num_tokens:
                    for gather_ki in pl.range(prefill_attn_tile):
                        gather_k = gather_k0 + gather_ki
                        gather_raw = pl.cast(-1, pl.INT32)
                        if gather_k < win:
                            gather_raw = pl.read(swa_indices, [gather_t, gather_k])
                            if gather_raw >= 0:
                                src = pl.cast(gather_raw, pl.INDEX)
                                stage[gather_ki:gather_ki + 1, :] = ori_kv_flat[src:src + 1, :]
                        else:
                            gather_cmp_k = gather_k - win
                            if gather_cmp_k < idx_topk:
                                gather_raw = pl.read(cmp_indices, [gather_t, gather_cmp_k])
                                if gather_raw >= 0:
                                    cmp_slot = gather_raw
                                    blk_slot = cmp_slot // block_size
                                    blk = pl.cast(pl.read(cmp_block_table, [blk_slot]), pl.INDEX)
                                    src = blk * block_size + (cmp_slot - blk_slot * block_size)
                                    stage[gather_ki:gather_ki + 1, :] = cmp_kv_flat[src:src + 1, :]
                sparse_kv[block_base:block_base + prefill_attn_tile, :] = stage

    # Additive softmax bias: 0 for valid slots, fp32_neg_inf for padding, so the QK softmax
    # masks invalid slots without rescanning validity per head. A slot is valid when its raw
    # index is >= 0; the [topk, prefill_sparse_pad) tail is always masked.
    sparse_bias = pl.create_tensor([t, prefill_sparse_pad], dtype=pl.FP32)
    for bias_blk in pl.spmd(t // bias_token_tile, name_hint="build_bias"):
        bias_t0 = bias_blk * bias_token_tile
        bias_win_idx = pl.cast(swa_indices[bias_t0:bias_t0 + bias_token_tile, 0:win], target_type=pl.FP32)
        bias_win_raw_flag = pl.minimum(pl.maximum(pl.add(bias_win_idx, 1.0), 0.0), 1.0)
        sparse_bias[bias_t0:bias_t0 + bias_token_tile, 0:win] = pl.mul(
            pl.sub(bias_win_raw_flag, 1.0), -fp32_neg_inf)
        if sparse_cmp_bias_cols > 0:
            bias_cmp_idx = pl.cast(
                cmp_indices[bias_t0:bias_t0 + bias_token_tile, 0:sparse_cmp_bias_cols],
                target_type=pl.FP32)
            bias_cmp_raw_flag = pl.minimum(pl.maximum(pl.add(bias_cmp_idx, 1.0), 0.0), 1.0)
            sparse_bias[bias_t0:bias_t0 + bias_token_tile, win:sparse_bias_cols] = pl.mul(
                pl.sub(bias_cmp_raw_flag, 1.0), -fp32_neg_inf)
        if prefill_sparse_pad > sparse_bias_cols:
            sparse_bias[bias_t0:bias_t0 + bias_token_tile, sparse_bias_cols:prefill_sparse_pad] = pl.full(
                [bias_token_tile, prefill_sparse_pad - sparse_bias_cols], dtype=pl.FP32, value=fp32_neg_inf)

    # Block OUTER (one KV/bias load per block), head-batch INNER (qk_m_tile rows per matmul,
    # sliced to head_tile stores). qk_kv_k/qk_kv_v are two views so QK (b_trans) and PV don't
    # collide (#1532). Invalid blocks carry a -inf bias and die via beta == 0 in the merge.
    # sparse_blk_* are the per-(token, head-tile, block) softmax stats for that merge.
    blk_rows = t * (h // head_tile) * prefill_attn_blocks * head_tile
    sparse_blk_mi = pl.create_tensor([blk_rows, 1], dtype=pl.FP32)
    sparse_blk_li = pl.create_tensor([blk_rows, 1], dtype=pl.FP32)
    sparse_blk_oi = pl.create_tensor([blk_rows, head_dim], dtype=pl.FP32)
    q_flat = pl.reshape(q, [t * h, head_dim])
    for qk_t in pl.spmd(t, name_hint="qk_pv"):
        if qk_t < num_tokens:
            qk_kv_base = qk_t * prefill_sparse_pad
            qk_token_base = qk_t * (h // head_tile) * prefill_attn_blocks * head_tile
            for qk_sb in pl.range(prefill_attn_blocks):
                qk_s0 = qk_kv_base + qk_sb * prefill_attn_tile
                qk_kv_k = sparse_kv[qk_s0:qk_s0 + prefill_attn_tile, :]
                qk_kv_v = sparse_kv[qk_s0:qk_s0 + prefill_attn_tile, :]
                qk_bias_row = sparse_bias[qk_t:qk_t + 1, qk_sb * prefill_attn_tile:qk_sb * prefill_attn_tile + prefill_attn_tile]
                for qk_hb in pl.pipeline(h // qk_m_tile, stage=2):
                    qk_head_row = qk_t * h + qk_hb * qk_m_tile
                    qk_q_tile = q_flat[qk_head_row:qk_head_row + qk_m_tile, :]
                    qk_raw = pl.matmul(qk_q_tile, qk_kv_k, b_trans=True, out_dtype=pl.FP32)
                    # Broadcast-add the per-block bias directly (col_expand_add) instead of
                    # col_expand into a dead pl.full(0) base + a separate add (mirrors decode).
                    qk_scaled = pl.mul(qk_raw, softmax_scale)
                    qk_scores = pl.col_expand_add(qk_scaled, qk_bias_row)
                    qk_mi = pl.row_max(qk_scores)
                    qk_exp = pl.exp(pl.row_expand_sub(qk_scores, qk_mi))
                    # li sums the FP32 exp; only the PV matmul uses the BF16 cast.
                    qk_li = pl.row_sum(qk_exp)
                    qk_exp_bf16 = pl.cast(qk_exp, target_type=pl.BF16, mode="rint")
                    qk_oi = pl.matmul(qk_exp_bf16, qk_kv_v, out_dtype=pl.FP32)
                    for qk_sub in pl.unroll(qk_m_tile // head_tile):
                        qk_h_idx = qk_hb * (qk_m_tile // head_tile) + qk_sub
                        qk_r0 = qk_sub * head_tile
                        qk_row = qk_token_base + qk_h_idx * prefill_attn_blocks * head_tile + qk_sb * head_tile
                        sparse_blk_mi[qk_row:qk_row + head_tile, :] = qk_mi[qk_r0:qk_r0 + head_tile, :]
                        sparse_blk_li[qk_row:qk_row + head_tile, :] = qk_li[qk_r0:qk_r0 + head_tile, :]
                        sparse_blk_oi[qk_row:qk_row + head_tile, :] = qk_oi[qk_r0:qk_r0 + head_tile, :]

    # Online-softmax merge across blocks, sink-norm, then pack NOPE into o_packed and the
    # FP32 rope slice into attn_rope_stage (full precision for the inverse rotation). Padding
    # tokens (t >= num_tokens) write zeros.
    attn_rope_stage = pl.create_tensor([t * h, rope_dim], dtype=pl.FP32)
    o_packed = pl.create_tensor([o_groups * t, o_group_in], dtype=pl.BF16)
    # with-form spmd so the dispatch TaskId (merge_tid) is an explicit dep of the
    # manual-scope proj_a tasks below (which read merge_norm's o_packed NOPE cols).
    with pl.spmd(t, name_hint="merge_norm") as merge_tid:
        m_t = pl.tile.get_block_idx()
        m_token_base = m_t * (h // head_tile) * prefill_attn_blocks * head_tile
        for m_h_idx in pl.range(h // head_tile):
            m_h0 = m_h_idx * head_tile
            m_rope_row = m_t * h + m_h0
            if m_t < num_tokens:
                m_blk_base = m_token_base + m_h_idx * prefill_attn_blocks * head_tile
                m_mi = sparse_blk_mi[m_blk_base:m_blk_base + head_tile, :]
                m_li = sparse_blk_li[m_blk_base:m_blk_base + head_tile, :]
                m_oi = sparse_blk_oi[m_blk_base:m_blk_base + head_tile, :]
                for m_sb in pl.range(1, prefill_attn_blocks):
                    m_row = m_blk_base + m_sb * head_tile
                    cur_mi = sparse_blk_mi[m_row:m_row + head_tile, :]
                    cur_li = sparse_blk_li[m_row:m_row + head_tile, :]
                    cur_oi = sparse_blk_oi[m_row:m_row + head_tile, :]
                    mi_new = pl.maximum(m_mi, cur_mi)
                    alpha = pl.exp(pl.sub(m_mi, mi_new))
                    beta = pl.exp(pl.sub(cur_mi, mi_new))
                    m_li = pl.add(pl.mul(alpha, m_li), pl.mul(beta, cur_li))
                    m_oi = pl.add(pl.row_expand_mul(m_oi, alpha), pl.row_expand_mul(cur_oi, beta))
                    m_mi = mi_new
                sink_bias = pl.reshape(attn_sink[m_h0:m_h0 + head_tile], [head_tile, 1])
                sink_tile = pl.add(pl.sub(m_mi, m_mi), sink_bias)
                denom = pl.add(m_li, pl.exp(pl.sub(sink_tile, m_mi)))
                n_full = pl.row_expand_div(m_oi, denom)[0:head_tile, :]
                n_bf16 = pl.cast(n_full, target_type=pl.BF16, mode="rint")
            else:
                n_full = pl.full([head_tile, head_dim], dtype=pl.FP32, value=0.0)
                n_bf16 = pl.full([head_tile, head_dim], dtype=pl.BF16, value=0.0)

            attn_rope_stage[m_rope_row:m_rope_row + head_tile, :] = n_full[0:head_tile, nope_dim:head_dim]
            for n_hi in pl.range(head_tile):
                gh = m_h0 + n_hi
                g = gh // heads_per_group
                pack_row = g * t + m_t
                col = (gh - g * heads_per_group) * head_dim
                o_packed[pack_row:pack_row + 1, col:col + nope_dim] = n_bf16[n_hi:n_hi + 1, 0:nope_dim]

    # Inverse RoPE fused with the rope-column pack: out[j] = x[j]*cos_il[j] + x[j^1]*sin_signed[j].
    # Precompute the head-invariant cos_il / sign-folded sin once, then rotate each head's rope
    # segment and store it straight into o_packed (no rope_buf round-trip).
    rope_cos_il = pl.create_tensor([t, rope_dim], dtype=pl.FP32)
    rope_sin_signed = pl.create_tensor([t, rope_dim], dtype=pl.FP32)
    for cp in pl.spmd(rope_half // rope_tile, name_hint="rope_cs"):
        cp_r0 = cp * rope_tile
        cp_c0 = 2 * cp_r0
        cs_col = pl.col_expand_mul(
            pl.full([t, rope_interleave_tile], dtype=pl.FP32, value=1.0),
            pl.cast(pl.arange(0, [1, rope_interleave_tile], dtype=pl.INT32), target_type=pl.FP32))
        cs_dup_f = pl.cast(pl.cast(pl.mul(cs_col, 0.5), target_type=pl.INT32, mode="trunc"), target_type=pl.FP32)
        cs_dup_idx = pl.cast(cs_dup_f, target_type=pl.INT32)                                      # j>>1
        cs_lane = pl.sub(cs_col, pl.mul(cs_dup_f, 2.0))                                           # j%2
        cs_sign = pl.neg(pl.sub(pl.mul(cs_lane, 2.0), 1.0))                                       # [+1,-1,...]
        cs_cos = pl.cast(freqs_cos[0:t, cp_r0 : cp_r0 + rope_tile], target_type=pl.FP32)
        cs_sin = pl.cast(freqs_sin[0:t, cp_r0 : cp_r0 + rope_tile], target_type=pl.FP32)
        rope_cos_il[0:t, cp_c0 : cp_c0 + rope_interleave_tile] = pl.gather(cs_cos, dim=-1, index=cs_dup_idx)
        rope_sin_signed[0:t, cp_c0 : cp_c0 + rope_interleave_tile] = pl.mul(
            pl.gather(cs_sin, dim=-1, index=cs_dup_idx), cs_sign)

    attn_rope_stage_3d = pl.reshape(attn_rope_stage, [t, h, rope_dim])
    # with-form spmd so the dispatch TaskId (rope_tid) is an explicit dep of the
    # manual-scope proj_a tasks below (which read rope's o_packed rope cols).
    with pl.spmd((h // 4) * (t // rope_out_tok_tile), name_hint="rope") as rope_tid:
        rp_idx = pl.tile.get_block_idx()
        rp_hg = rp_idx // (t // rope_out_tok_tile)
        rp_tt = rp_idx - rp_hg * (t // rope_out_tok_tile)
        rp_t0 = rp_tt * rope_out_tok_tile
        # Head-invariant swap index (j^1), built once and reused across the head group.
        sp_col = pl.col_expand_mul(
            pl.full([rope_out_tok_tile, rope_interleave_tile], dtype=pl.FP32, value=1.0),
            pl.cast(pl.arange(0, [1, rope_interleave_tile], dtype=pl.INT32), target_type=pl.FP32))
        sp_dup_f = pl.cast(pl.cast(pl.mul(sp_col, 0.5), target_type=pl.INT32, mode="trunc"), target_type=pl.FP32)
        sp_lane = pl.sub(sp_col, pl.mul(sp_dup_f, 2.0))                                           # j%2
        sp_swap_idx = pl.cast(pl.sub(pl.add(sp_col, 1.0), pl.mul(sp_lane, 2.0)), target_type=pl.INT32)  # j^1
        for rp_hl in pl.range(0, 4):
            rp_gh = rp_hg * 4 + rp_hl
            rp_g = rp_gh // heads_per_group
            rp_hh = rp_gh - rp_g * heads_per_group
            rp_col = rp_hh * head_dim + nope_dim
            rp_o0 = rp_g * t + rp_t0
            for r_r0 in pl.range(0, rope_half, rope_tile):
                c0 = 2 * r_r0
                r_tile_fp32 = pl.reshape(
                    attn_rope_stage_3d[rp_t0 : rp_t0 + rope_out_tok_tile, rp_gh : rp_gh + 1, c0 : c0 + rope_interleave_tile],
                    [rope_out_tok_tile, rope_interleave_tile])
                r_cos_il = rope_cos_il[rp_t0 : rp_t0 + rope_out_tok_tile, c0 : c0 + rope_interleave_tile]
                r_sin_signed = rope_sin_signed[rp_t0 : rp_t0 + rope_out_tok_tile, c0 : c0 + rope_interleave_tile]
                r_swapped = pl.gather(r_tile_fp32, dim=-1, index=sp_swap_idx)
                r_rot = pl.add(pl.mul(r_tile_fp32, r_cos_il), pl.mul(r_swapped, r_sin_signed))
                r_rot = pl.cast(r_rot, target_type=pl.BF16, mode="rint")
                o_packed[rp_o0 : rp_o0 + rope_out_tok_tile, rp_col + c0 : rp_col + c0 + rope_interleave_tile] = r_rot

    # ====================================================================================
    # Grouped INT8 output projection, decoupled per-group (mirrors decode_sparse_attn):
    # proj_a_mm (pure cube) -> quant (PER-GROUP amax, no global barrier) -> proj_b_mm
    # (pure cube INT32 partials) -> proj_b_act (pure vector dequant+sum). manual_scope
    # SUPPRESSES auto-dep: proj_a reads o_packed (merge_norm NOPE + rope cols), so it
    # deps=[merge_tid, rope_tid]; quant[g] deps on group g's proj_a; proj_b[g] deps on
    # quant[g] ONLY -> group g's proj_b cube overlaps proj_a/quant of later groups (the
    # back-to-back GEMM the per-row global amax barrier used to forbid).
    # ====================================================================================
    o_r = pl.create_tensor([t, o_groups * o_lora], dtype=pl.FP32)
    o_r_i8 = pl.create_tensor([t, o_groups * o_lora], dtype=pl.INT8)
    act_scale_dq = pl.create_tensor([o_groups, t], dtype=pl.FP32)   # [G, t]: each group's
                                                                    # per-row scale is a contiguous row
    partials = pl.create_tensor([t, o_groups * d], dtype=pl.INT32)  # per-group INT32 partials
    proj_a_tids = pl.array.create(o_groups * pa_nfrags, pl.TASK_ID)
    quant_tids = pl.array.create(o_groups * num_quant_t_chunks, pl.TASK_ID)
    proj_b_tids = pl.array.create(pb_dchunks * o_groups, pl.TASK_ID)

    with pl.manual_scope():
        # proj_a[g, nf]: BF16 grouped GEMM -> o_r[:, group g], peel-first-iter form.
        for g in pl.parallel(o_groups):
            row_base_o = g * t
            out_col_g = g * o_lora
            for nf in pl.range(pa_nfrags):
                n0 = nf * proj_a_mm_n_tile
                with pl.at(level=pl.Level.CORE_GROUP, name_hint="proj_a_mm", deps=[merge_tid, rope_tid]) as pa_tid:
                    xa0_chunk = o_packed[row_base_o:row_base_o + t, 0:a_k_tile]
                    wa0_chunk = o_proj.wo_a[g:g + 1, n0:n0 + proj_a_mm_n_tile, 0:a_k_tile]
                    acc_a = pl.matmul(xa0_chunk, wa0_chunk, b_trans=True, out_dtype=pl.FP32)
                    for kb in pl.pipeline(1, o_group_in // a_k_tile, stage=2):
                        k0 = kb * a_k_tile
                        xa_k_chunk = o_packed[row_base_o:row_base_o + t, k0:k0 + a_k_tile]
                        wa_k_chunk = o_proj.wo_a[g:g + 1, n0:n0 + proj_a_mm_n_tile, k0:k0 + a_k_tile]
                        acc_a = pl.matmul_acc(acc_a, xa_k_chunk, wa_k_chunk, b_trans=True)
                    o_r = pl.assemble(o_r, pl.reshape(acc_a, [t, proj_a_mm_n_tile]), [0, out_col_g + n0])
                proj_a_tids[g * pa_nfrags + nf] = pa_tid

        # quant[g, tc]: PER-GROUP amax + symmetric INT8 quant of o_r[:, group g] over a
        # token-chunk (no cross-group barrier). Deps on ONLY group g's proj_a tasks; stores
        # the per-row group dequant scale into act_scale_dq[g, :].
        for tc in pl.parallel(num_quant_t_chunks):
            t_base = tc * quant_t_chunk
            for g in pl.range(o_groups):
                col_g = g * o_lora
                with pl.at(level=pl.Level.CORE_GROUP, name_hint="quant",
                           deps=[proj_a_tids[g * pa_nfrags + j] for j in range(pa_nfrags)]) as q_tid:
                    for qt in pl.range(t_base, t_base + quant_t_chunk, quant_token_tile):
                        g_amax = pl.full([1, quant_token_tile], dtype=pl.FP32, value=int8_amax_eps)
                        for k1 in pl.range(0, o_lora, quant_tile):
                            oc = o_r[qt:qt + quant_token_tile, col_g + k1:col_g + k1 + quant_tile]
                            g_amax = pl.maximum(g_amax, pl.reshape(pl.row_max(pl.maximum(oc, pl.neg(oc))), [1, quant_token_tile]))
                        g_sq_row = pl.div(pl.full([1, quant_token_tile], dtype=pl.FP32, value=int8_scale_max), g_amax)
                        act_scale_dq = pl.assemble(act_scale_dq, pl.recip(g_sq_row), [g, qt])
                        g_sq_col = pl.reshape(g_sq_row, [quant_token_tile, 1])
                        for k1 in pl.range(0, o_lora, quant_tile):
                            oc = o_r[qt:qt + quant_token_tile, col_g + k1:col_g + k1 + quant_tile]
                            oq_i32 = pl.cast(pl.row_expand_mul(oc, g_sq_col), target_type=pl.INT32, mode="rint")
                            oq_half = pl.cast(oq_i32, target_type=pl.FP16, mode="round")
                            o_r_i8 = pl.assemble(o_r_i8, pl.cast(oq_half, target_type=pl.INT8, mode="trunc"), [qt, col_g + k1])
                quant_tids[g * num_quant_t_chunks + tc] = q_tid

        # proj_b_mm[dc, g]: PURE-CUBE INT8 GEMM of group g's contribution to a
        # proj_b_d_chunk-wide slab of d, written as INT32 partials[:, g*d+n]. Deps = quant[g]
        # only. Peel-first matmul (matmul_acc from zero carry trips TLOAD DN->NZ, pypto#1540).
        for dc in pl.parallel(pb_dchunks):
            d0 = dc * proj_b_d_chunk
            for g in pl.range(o_groups):
                col_g = g * o_lora
                with pl.at(level=pl.Level.CORE_GROUP, name_hint="proj_b_mm",
                           deps=[quant_tids[g * num_quant_t_chunks + tc] for tc in range(num_quant_t_chunks)]) as pb_tid:
                    for nf in pl.range(proj_b_d_chunk // proj_b_mm_n_tile):
                        n0 = d0 + nf * proj_b_mm_n_tile
                        acc_b = pl.matmul(o_r_i8[:, col_g:col_g + b_k_tile],
                                          o_proj.wo_b[n0:n0 + proj_b_mm_n_tile, col_g:col_g + b_k_tile],
                                          b_trans=True, out_dtype=pl.INT32)
                        for kb in pl.pipeline(1, o_lora // b_k_tile, stage=2):
                            k0 = col_g + kb * b_k_tile
                            acc_b = pl.matmul_acc(acc_b, o_r_i8[:, k0:k0 + b_k_tile],
                                                  o_proj.wo_b[n0:n0 + proj_b_mm_n_tile, k0:k0 + b_k_tile], b_trans=True)
                        partials = pl.assemble(partials, acc_b, [0, g * d + n0])
                proj_b_tids[dc * o_groups + g] = pb_tid

    # proj_b_act (PURE-VECTOR consolidated writer, auto region): sum the o_groups INT32
    # partials -- each dequantized by its group's per-row act scale -- then apply the
    # per-channel weight scale -> BF16. Explicit deps on all proj_b_mm tasks bridge
    # manual_scope -> the return's auto-dep.
    with pl.spmd(pb_act_nreg * pb_act_tblks, name_hint="proj_b_act",
                 deps=[proj_b_tids[i] for i in range(pb_dchunks * o_groups)]) as act_tid:
        act_idx = pl.tile.get_block_idx()
        nreg = act_idx // pb_act_tblks
        tblk = act_idx - nreg * pb_act_tblks
        ob_n0 = nreg * proj_b_act_n_tile
        t0 = tblk * proj_b_act_tblk
        wb_scale_chunk = pl.reshape(o_proj.wo_b_scale[ob_n0:ob_n0 + proj_b_act_n_tile], [1, proj_b_act_n_tile])
        for b_tb in pl.range(t0, t0 + proj_b_act_tblk, proj_b_act_t_tile):
            acc = pl.full([proj_b_act_t_tile, proj_b_act_n_tile], dtype=pl.FP32, value=0.0)
            for g in pl.range(o_groups):
                p_g = partials[b_tb:b_tb + proj_b_act_t_tile, g * d + ob_n0:g * d + ob_n0 + proj_b_act_n_tile]
                g_scale = pl.reshape(act_scale_dq[g:g + 1, b_tb:b_tb + proj_b_act_t_tile], [proj_b_act_t_tile, 1])
                acc = pl.add(acc, pl.row_expand_mul(pl.cast(p_g, target_type=pl.FP32, mode="none"), g_scale))
            out_t = pl.col_expand_mul(acc, wb_scale_chunk)
            attn_out[b_tb:b_tb + proj_b_act_t_tile, ob_n0:ob_n0 + proj_b_act_n_tile] = pl.cast(out_t, target_type=pl.BF16, mode="rint")

    return


@pl.jit.inline
def prefill_sparse_attn_shim(
    q: pl.Tensor[[T, H, HEAD_DIM], pl.BF16],
    ori_kv_flat: pl.Tensor[[ORI_MAX_BLOCKS * BLOCK_SIZE, HEAD_DIM], pl.BF16],
    swa_indices: pl.Tensor[[T, WIN], pl.INT32],
    cmp_kv_flat: pl.Tensor[[CMP_BLOCK_NUM * BLOCK_SIZE, HEAD_DIM], pl.BF16],
    cmp_block_table: pl.Tensor[[CMP_MAX_BLOCKS], pl.INT32],
    cmp_indices: pl.Tensor[[T, IDX_TOPK], pl.INT32],
    attn_sink: pl.Tensor[[H], pl.FP32],
    num_tokens: pl.Scalar[pl.INT32],
    freqs_cos: pl.Tensor[[T, ROPE_DIM], pl.BF16],
    freqs_sin: pl.Tensor[[T, ROPE_DIM], pl.BF16],
    wo_a: pl.Tensor[[O_GROUPS, O_LORA, O_GROUP_IN], pl.BF16],
    wo_b: pl.Tensor[[D, O_GROUPS * O_LORA], pl.INT8],
    wo_b_scale: pl.Tensor[[D], pl.FP32],
    attn_out: pl.Tensor[[T, D], pl.BF16],
):
    """The jit-inline ABI hop over the ``prefill_sparse_attn`` expansion.

    A flipped driver's expansion body cannot call another expansion (one
    expansion at a time per trace), but it CAN call a jit-inline callee
    passed as an argument — and that callee's own sub-kernel trace gets a
    fresh expansion context. The tier-2 cleanup prefix inlines this hop
    away, so the net inlined program is the expansion body inside the
    caller. The flat parameters follow the expansion's flat-KV contract
    (flattened cache rows, not the paged views of the pre-flip jit ABI);
    the o_proj group is reconstructed inside (packs cannot cross a
    jit-call boundary).
    """
    prefill_sparse_attn(
        q,
        ori_kv_flat,
        swa_indices,
        cmp_kv_flat,
        cmp_block_table,
        cmp_indices,
        attn_sink,
        num_tokens,
        freqs_cos,
        freqs_sin,
        OProj(wo_a, wo_b, wo_b_scale),
        attn_out,
    )


@pl.jit
def prefill_sparse_attn_test(
    q: pl.Tensor[[T, H, HEAD_DIM], pl.BF16],
    ori_kv: pl.Tensor[[ORI_MAX_BLOCKS, BLOCK_SIZE, 1, HEAD_DIM], pl.BF16],
    swa_indices: pl.Tensor[[T, WIN], pl.INT32],
    cmp_kv: pl.Tensor[[CMP_BLOCK_NUM, BLOCK_SIZE, 1, HEAD_DIM], pl.BF16],
    cmp_block_table: pl.Tensor[[CMP_MAX_BLOCKS], pl.INT32],
    cmp_indices: pl.Tensor[[T, IDX_TOPK], pl.INT32],
    attn_sink: pl.Tensor[[H], pl.FP32],
    num_tokens: pl.Scalar[pl.INT32],
    freqs_cos: pl.Tensor[[T, ROPE_DIM], pl.BF16],
    freqs_sin: pl.Tensor[[T, ROPE_DIM], pl.BF16],
    wo_a: pl.Tensor[[O_GROUPS, O_LORA, O_GROUP_IN], pl.BF16],
    wo_b: pl.Tensor[[D, O_GROUPS * O_LORA], pl.INT8],
    wo_b_scale: pl.Tensor[[D], pl.FP32],
    attn_out: pl.Out[pl.Tensor[[T, D], pl.BF16]],
):
    ori_kv_flat = pl.reshape(ori_kv, [ORI_MAX_BLOCKS * BLOCK_SIZE, HEAD_DIM])
    cmp_kv_flat = pl.reshape(cmp_kv, [CMP_BLOCK_NUM * BLOCK_SIZE, HEAD_DIM])
    prefill_sparse_attn(
        q,
        ori_kv_flat,
        swa_indices,
        cmp_kv_flat,
        cmp_block_table,
        cmp_indices,
        attn_sink,
        num_tokens,
        freqs_cos,
        freqs_sin,
        OProj(wo_a, wo_b, wo_b_scale),
        attn_out,
    )
    return attn_out

def _quant_w_per_channel(w):
    """Per-output-channel INT8 quant on the last axis."""
    import torch

    amax = w.float().abs().amax(dim=-1).clamp_min(INT8_AMAX_EPS)
    scale_quant = INT8_SCALE_MAX / amax
    scaled = w.float() * scale_quant.unsqueeze(-1)
    w_i8 = torch.round(scaled).to(torch.int32).to(torch.float16).to(torch.int8)
    return w_i8, (1.0 / scale_quant).float()

def _int8_quant_per_row(x):
    """Per-row INT8 symmetric quant matching the W8A8C16 activation path."""
    import torch

    rows = x.float().reshape(-1, x.shape[-1])
    amax = rows.abs().amax(dim=-1, keepdim=True).clamp_min(INT8_AMAX_EPS)
    scale_quant = INT8_SCALE_MAX / amax
    scaled = rows * scale_quant
    out_i8 = torch.round(scaled).to(torch.int32).to(torch.float16).to(torch.int8)
    scale_dequant = 1.0 / scale_quant
    return out_i8.reshape_as(x), scale_dequant.reshape(*x.shape[:-1], 1)

def golden_prefill_sparse_attn(tensors):
    """Self-contained torch reference for the cache-first sparse-attn entry."""
    import torch

    num_tokens = int(tensors["num_tokens"])
    q = tensors["q"].float()
    ori_kv = tensors["ori_kv"].float()
    cmp_kv = tensors["cmp_kv"].float()
    cmp_block_table = tensors["cmp_block_table"]
    swa_indices = tensors["swa_indices"]
    cmp_indices = tensors["cmp_indices"]
    attn_sink = tensors["attn_sink"].float()
    cos = tensors["freqs_cos"].float()
    sin = tensors["freqs_sin"].float()
    wo_a = tensors["wo_a"].float()
    wo_b_i8 = tensors["wo_b"]
    wo_b_scale = tensors["wo_b_scale"].float()

    o = torch.zeros(T, H, HEAD_DIM)
    for t in range(num_tokens):
        gathered = []
        for row_i in swa_indices[t].tolist():
            row = int(row_i)
            if row < 0:
                continue
            gathered.append(ori_kv.reshape(-1, HEAD_DIM)[row])
        for raw_i in cmp_indices[t].tolist():
            cmp_slot = int(raw_i)
            if cmp_slot < 0 or cmp_slot >= CMP_MAX_BLOCKS * BLOCK_SIZE:
                continue
            block_id = int(cmp_block_table[cmp_slot // BLOCK_SIZE].item())
            intra = cmp_slot % BLOCK_SIZE
            if block_id >= 0:
                gathered.append(cmp_kv[block_id, intra, 0])

        if not gathered:
            continue
        kv_rows = torch.stack(gathered, dim=0)

        mi = None
        li = None
        oi = None
        for tile_start in range(0, kv_rows.shape[0], PREFILL_ATTN_TILE):
            kv_tile = kv_rows[tile_start : tile_start + PREFILL_ATTN_TILE]
            scores = (q[t] @ kv_tile.T) * SOFTMAX_SCALE
            cur_mi = scores.max(dim=-1, keepdim=True).values
            exp_scores = torch.exp(scores - cur_mi)
            cur_li = exp_scores.sum(dim=-1, keepdim=True)
            exp_scores_bf16 = exp_scores.to(torch.bfloat16)
            cur_oi = exp_scores_bf16.float() @ kv_tile.to(torch.bfloat16).float()
            if mi is None:
                mi = cur_mi
                li = cur_li
                oi = cur_oi
            else:
                mi_new = torch.maximum(mi, cur_mi)
                alpha = torch.exp(mi - mi_new)
                beta = torch.exp(cur_mi - mi_new)
                li = alpha * li + beta * cur_li
                oi = oi * alpha + cur_oi * beta
                mi = mi_new

        if mi is not None:
            denom = li + torch.exp(attn_sink.unsqueeze(-1) - mi)
            o[t] = oi / denom

    rope_pair = o[..., NOPE_DIM:].unflatten(-1, (-1, 2))
    rope_even = rope_pair[..., 0]
    rope_odd = rope_pair[..., 1]
    cos_half = cos[:, :ROPE_HALF].unsqueeze(1)
    sin_half = sin[:, :ROPE_HALF].unsqueeze(1)
    inv_even = (rope_even * cos_half + rope_odd * sin_half).to(torch.bfloat16).float()
    inv_odd = (rope_odd * cos_half - rope_even * sin_half).to(torch.bfloat16).float()
    o_rope = torch.stack([inv_even, inv_odd], dim=-1).flatten(-2)
    o = torch.cat([o[..., :NOPE_DIM], o_rope], dim=-1).to(torch.bfloat16)

    o_model = o.float().view(T, O_GROUPS, O_GROUP_IN)
    o_r = torch.einsum("tgd,grd->tgr", o_model, wo_a)   # [T, G, O_LORA]
    # PER-GROUP INT8 activation quant (one amax per O_LORA group, not per full row) --
    # mirrors the decoupled proj_a[g]->quant[g]->proj_b[g] kernel pipeline. Each group's
    # INT32 partial is dequantized by its OWN per-row act scale (the per-group scale cannot
    # factor out of the K-sum), then the per-channel weight scale is applied.
    o_r_g = o_r.reshape(T, O_GROUPS, O_LORA)
    amax_g = o_r_g.abs().amax(dim=-1, keepdim=True).clamp_min(INT8_AMAX_EPS)   # [T, G, 1]
    scale_q_g = INT8_SCALE_MAX / amax_g
    o_r_i8_g = torch.round(o_r_g * scale_q_g).to(torch.int32).to(torch.float16).to(torch.int8)
    scale_dq_g = 1.0 / scale_q_g                                              # [T, G, 1]
    wo_b_g = wo_b_i8.reshape(D, O_GROUPS, O_LORA)
    out = torch.zeros(T, D, dtype=torch.float32)
    for g in range(O_GROUPS):
        p_g = o_r_i8_g[:, g].to(torch.int32) @ wo_b_g[:, g].to(torch.int32).T   # [T, D]
        out = out + p_g.float() * scale_dq_g[:, g]                             # per-row group scale
    out = out * wo_b_scale.unsqueeze(0)                                        # per-channel weight scale
    tensors["attn_out"][:] = out.to(torch.bfloat16)

def get_prefill_cmp_valid(compress_ratio: int) -> int:
    """Map standalone ratio modes to visible compressed-cache length."""
    if compress_ratio == 0:
        return 0
    if compress_ratio in (4, 128):
        return min(IDX_TOPK, S // compress_ratio, CMP_MAX_BLOCKS * BLOCK_SIZE)
    raise ValueError(f"Unsupported compress_ratio={compress_ratio}; expected one of {SUPPORTED_COMPRESS_RATIOS}")

def build_tensor_specs(compress_ratio: int = DEFAULT_COMPRESS_RATIO):
    import torch
    from golden import ScalarSpec, TensorSpec
    from rope_tables import build_deepseek_v4_rope_tables, materialize_token_rope_tables

    num_tokens = T
    cmp_valid = get_prefill_cmp_valid(compress_ratio)
    shared_freqs_cos, shared_freqs_sin = build_deepseek_v4_rope_tables(M, compress_ratio, dtype=torch.bfloat16)
    shared_rope_cos, shared_rope_sin = materialize_token_rope_tables(
        shared_freqs_cos,
        shared_freqs_sin,
        torch.arange(T, dtype=torch.int32),
    )

    def init_q():
        return ((torch.rand(T, H, HEAD_DIM) - 0.5) * 0.05).to(torch.bfloat16)
    def init_ori_kv():
        return ((torch.rand(ORI_MAX_BLOCKS, BLOCK_SIZE, 1, HEAD_DIM) - 0.5) * 0.05).to(torch.bfloat16)
    def init_cmp_kv():
        return ((torch.rand(CMP_BLOCK_NUM, BLOCK_SIZE, 1, HEAD_DIM) - 0.5) * 0.05).to(torch.bfloat16)
    def init_cmp_block_table():
        table = torch.zeros(CMP_MAX_BLOCKS, dtype=torch.int32)
        for blk in range(CMP_MAX_BLOCKS):
            table[blk] = blk
        return table
    def init_swa_indices():
        idx = torch.full((T, WIN), -1, dtype=torch.int32)
        for t in range(num_tokens):
            window_start = max(0, t - WIN + 1)
            window = torch.arange(window_start, t + 1, dtype=torch.int32)
            idx[t, :window.numel()] = window
        return idx
    def init_cmp_indices():
        idx = torch.full((T, IDX_TOPK), -1, dtype=torch.int32)
        if compress_ratio:
            for t in range(num_tokens):
                comp_count = min(cmp_valid, (t + 1) // compress_ratio, IDX_TOPK)
                if comp_count > 0:
                    idx[t, :comp_count] = torch.arange(comp_count, dtype=torch.int32)
        return idx
    def init_attn_sink():
        return torch.zeros(H)
    def init_freqs_cos():
        return shared_rope_cos.clone()
    def init_freqs_sin():
        return shared_rope_sin.clone()
    def init_wo_a():
        return ((torch.rand(O_GROUPS, O_LORA, O_GROUP_IN) - 0.5) * O_GROUP_IN ** -0.5).to(torch.bfloat16)
    def init_wo_b():
        return ((torch.rand(D, O_GROUPS * O_LORA) - 0.5) * (O_GROUPS * O_LORA) ** -0.5).to(torch.bfloat16)

    wo_b_i8, wo_b_scale = _quant_w_per_channel(init_wo_b())

    return [
        TensorSpec("q", [T, H, HEAD_DIM], torch.bfloat16, init_value=init_q),
        TensorSpec("ori_kv", [ORI_MAX_BLOCKS, BLOCK_SIZE, 1, HEAD_DIM], torch.bfloat16, init_value=init_ori_kv),
        TensorSpec("swa_indices", [T, WIN], torch.int32, init_value=init_swa_indices),
        TensorSpec("cmp_kv", [CMP_BLOCK_NUM, BLOCK_SIZE, 1, HEAD_DIM], torch.bfloat16, init_value=init_cmp_kv),
        TensorSpec("cmp_block_table", [CMP_MAX_BLOCKS], torch.int32, init_value=init_cmp_block_table),
        TensorSpec("cmp_indices", [T, IDX_TOPK], torch.int32, init_value=init_cmp_indices),
        TensorSpec("attn_sink", [H], torch.float32, init_value=init_attn_sink),
        ScalarSpec("num_tokens", torch.int32, num_tokens),
        TensorSpec("freqs_cos", [T, ROPE_DIM], torch.bfloat16, init_value=init_freqs_cos),
        TensorSpec("freqs_sin", [T, ROPE_DIM], torch.bfloat16, init_value=init_freqs_sin),
        TensorSpec("wo_a", [O_GROUPS, O_LORA, O_GROUP_IN], torch.bfloat16, init_value=init_wo_a),
        TensorSpec("wo_b", [D, O_GROUPS * O_LORA], torch.int8, init_value=lambda: wo_b_i8),
        TensorSpec("wo_b_scale", [D], torch.float32, init_value=lambda: wo_b_scale),
        TensorSpec("attn_out", [T, D], torch.bfloat16, is_output=True),
    ]

if __name__ == "__main__":
    import argparse
    from golden import ratio_allclose, run_jit

    parser = argparse.ArgumentParser()
    parser.add_argument("-p", "--platform", type=str, default="a2a3", choices=["a2a3", "a2a3sim", "a5", "a5sim"])
    parser.add_argument("-d", "--device", type=int, default=0)
    parser.add_argument("--compile-only", action="store_true", default=False)
    parser.add_argument("--compress-ratio", type=int, default=DEFAULT_COMPRESS_RATIO,
                        choices=list(SUPPORTED_COMPRESS_RATIOS))
    parser.add_argument("--enable-l2-swimlane", nargs="?", const=4, default=0, type=int)
    parser.add_argument("--enable-pmu", nargs="?", const=2, default=0, type=int, choices=[0, 1, 2, 4])
    parser.add_argument("--dump-passes", action="store_true", default=False)
    args = parser.parse_args()

    result = run_jit(
        fn=prefill_sparse_attn_test,
        specs=build_tensor_specs(args.compress_ratio),
        golden_fn=golden_prefill_sparse_attn,
        compile_cfg=dict(dump_passes=args.dump_passes),
        runtime_cfg=dict(
            platform=args.platform,
            device_id=args.device,
            enable_l2_swimlane=args.enable_l2_swimlane,
            enable_pmu=args.enable_pmu,
        ),
        rtol=1e-3,
        atol=1e-3,
        compile_only=args.compile_only,
        compare_fn={"attn_out": ratio_allclose(atol=1e-4, rtol=1.0 / 128)},
    )
    if not result.passed:
        if result.error:
            print(result.error)
        raise SystemExit(1)
