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
"""DeepSeek-V4 sparse attention with grouped output projection (decode).

The kernel itself is shape-generic: the geometry, the compressed-slot masking
bound, and the tiling policy live inside the block — the module config below
supplies only this instantiation's defaults and the test wrapper's fixture
shapes."""


import pypto.language as pl

from packs import OProj

from config import (
    FLASH as M,
    DECODE_BATCH,
    DECODE_SEQ,
    BLOCK_SIZE,
    DECODE_CMP_BLOCK_NUM,
    DECODE_ORI_BLOCK_NUM,
    KV_CMP_MAX_BLOCKS,
    KV_ORI_MAX_BLOCKS,
    INT8_SCALE_MAX,
    INT8_AMAX_EPS,
)


# model config — the block's single instantiation below is this module's
# only config read; the kernel itself is a pure function of its contract.
B = DECODE_BATCH
S = DECODE_SEQ
T = B * S
D = M.hidden_size
H = M.num_attention_heads
HEAD_DIM = M.head_dim
ROPE_DIM = M.qk_rope_head_dim
HALF_ROPE = ROPE_DIM // 2
NOPE_DIM = M.nope_head_dim
WIN = M.sliding_window
MAX_SEQ_LEN = M.max_position_embeddings
IDX_TOPK = M.index_topk
TOPK_FULL = WIN + IDX_TOPK           # sparse-K columns: window block + indexer topk
CMP_TOPK = IDX_TOPK
SOFTMAX_SCALE = M.softmax_scale
O_LORA = M.o_lora_rank
O_GROUPS = M.o_groups
HEADS_PER_GROUP = H // O_GROUPS
O_GROUP_IN = HEADS_PER_GROUP * HEAD_DIM

# kernel-local
SUPPORTED_COMPRESS_RATIOS = (0, 4, 128)
DEFAULT_COMPRESS_RATIO = 4
INDEXER_SCORE_LEN = MAX_SEQ_LEN // 4
ORI_MAX_BLOCKS = KV_ORI_MAX_BLOCKS
ORI_BLOCK_NUM = DECODE_ORI_BLOCK_NUM
CMP_MAX_BLOCKS = KV_CMP_MAX_BLOCKS
CMP_BLOCK_NUM = DECODE_CMP_BLOCK_NUM
NEG_INF = -1.0e20


def get_standalone_cmp_valid(compress_ratio: int) -> int:
    """Map demo compress-ratio modes to the valid compressed-cache tail length."""
    if compress_ratio == 0:
        return 0
    if compress_ratio == 4:
        return IDX_TOPK
    if compress_ratio == 128:
        return MAX_SEQ_LEN // compress_ratio
    raise ValueError(f"Unsupported compress_ratio={compress_ratio}; expected one of {SUPPORTED_COMPRESS_RATIOS}")


# CSA/full sparse-K width (the fixture surface's copy; the kernel derives its
# own from the contract knobs). SWA and HCA use explicit sibling modules so a
# combined decode layer can import all three variants in one Python process
# without relying on import-time config mutation and module-cache order.
ATTN_K_TILE = 128
TOPK = WIN + CMP_TOPK
# Floor to 2: a single sparse-K block miscompiles in pypto (S-stride cross-token
# output mixup); a 2-block build with an all-invalid 2nd block is bit-exact.
SPARSE_BLOCKS = max(2, (TOPK + ATTN_K_TILE - 1) // ATTN_K_TILE)
PADDED_TOPK = SPARSE_BLOCKS * ATTN_K_TILE
assert WIN <= TOPK <= TOPK_FULL, f"TOPK ({TOPK}) must be in [WIN={WIN}, TOPK_FULL={TOPK_FULL}]"
# qk_pv work items: one per (token, sparse block), load-balanced across the
# kernel's dispatch lanes by the qk_plan pre-pass (non-empty tiles first).
QK_ITEMS = T * SPARSE_BLOCKS


@pl.expand
def sparse_attn(
    q,
    ori_kv_flat,
    window_swa_indices,
    cmp_kv_flat,
    cmp_block_table,
    idx_topk,
    position_ids,
    attn_sink,
    freqs_cos,
    freqs_sin,
    o_proj,
    attn_out,
    s=S,
    softmax_scale=SOFTMAX_SCALE,
    cmp_topk=CMP_TOPK,
    compress_ratio=DEFAULT_COMPRESS_RATIO,
    block_size=BLOCK_SIZE,
    int8_scale_max=INT8_SCALE_MAX,
    int8_amax_eps=INT8_AMAX_EPS,
    # qk_pv dispatch width = the a2a3 AIC (MIX-cluster) count. A runtime pre-pass
    # (qk_plan, in-body) load-balances the t*sparse_blocks work items across these
    # lanes, replacing the old fixed strided (token, block-lane) NSPLIT split whose
    # imbalance grew with per-token variance in the valid-block count.
    # Platform-specific: this is the 24-wide dispatch a2a3 targets; re-sweep for
    # other AIC counts.
    num_qk_cores=24,
):
    """CSA/full sparse attention + grouped INT8 o_proj, as an expansion entrance
    (the body emits at each call site; the flat jit-inline ABI is gone —
    ``o_proj`` (``OProj``) is a value group, not IR parameters).

    Contract: ``q`` is ``[t, h, head_dim]`` BF16; ``ori_kv_flat``/``cmp_kv_flat``
    are the caller-flattened paged KV caches ``[pool * block_size, head_dim]``
    (pool capacity stays with the cache owner); ``window_swa_indices`` is
    ``[t, win]`` physical cache slots (-1 = masked); ``cmp_block_table`` is the
    compressed-cache page table indexed by ``slot // block_size`` for token
    ``t // s``; ``idx_topk`` carries at least ``cmp_topk`` raw indexer topk
    columns per token (kept iff ``0 <= raw < floor((pos + 1) / compress_ratio)``
    — the masking folds in here); ``position_ids`` is ``[t, 1]``;
    ``attn_sink`` is ``[h]`` FP32; ``freqs_cos``/``freqs_sin`` are
    ``[t, rope_dim]`` BF16; ``o_proj`` is the ``OProj`` weight group;
    ``attn_out`` is the ``[t, d]`` BF16 output buffer, written whole. Tokens
    are ``t = b * s``.
    """
    # geometry from the operands' static shapes
    t = pl.tensor.static_dim(q, 0)
    h = pl.tensor.static_dim(q, 1)
    head_dim = pl.tensor.static_dim(q, 2)
    rope_dim = pl.tensor.static_dim(freqs_cos, 1)
    win = pl.tensor.static_dim(window_swa_indices, 1)
    d = pl.tensor.static_dim(o_proj.wo_b, 0)
    o_groups = pl.tensor.static_dim(o_proj.wo_a, 0)
    o_lora = pl.tensor.static_dim(o_proj.wo_a, 1)
    # derived geometry
    nope_dim = head_dim - rope_dim
    half_rope = rope_dim // 2
    heads_per_group = h // o_groups
    o_group_in = heads_per_group * head_dim
    attn_k_tile = 128
    # CSA sparse-K width: window block + compressed topk, padded to whole
    # attention K tiles. Floor to 2: a single sparse-K block miscompiles in
    # pypto (S-stride cross-token output mixup); a 2-block build with an
    # all-invalid 2nd block is bit-exact.
    topk = win + cmp_topk
    sparse_blocks = max(2, (topk + attn_k_tile - 1) // attn_k_tile)
    padded_topk = sparse_blocks * attn_k_tile
    qk_items = t * sparse_blocks
    # CSA compressed-slot masking (folded in from the CSA orchestrator): raw
    # indexer topk -> per-token bound floor((pos + 1) / compress_ratio).
    compress_ratio_inv = 1.0 / compress_ratio
    csa_cmp_ge_bias = 1.0  # raw + 1, folded for the ge clamp
    neg_inf = -1.0e20

    # tiling policy (the block's own scheduling decision)
    h_tile = 16
    # qk_pv cube-batch tile (M for the QK/PV matmuls). Batching qk_m_tile head rows
    # per matmul extracts the shared KV tile L1->L0 once per qk_m_tile/h_tile
    # head-tiles (2x reuse at 32) instead of per h_tile head-tile, then slices the
    # [qk_m_tile, ...] result back into h_tile-row stores so the sparse_blk_* layout
    # and merge_norm are unchanged. 32 keeps the [32,128] softmax inside the 192KB
    # Vec budget without a cross-core split. 64 is infeasible without further work
    # (its [64,128] softmax and co-resident QK+PV L0C accumulators overflow Vec/L0C).
    qk_m_tile = 32
    # proj_a cube K-frag. 256 (not 128) keeps the B-cache-line floor: B is K-contiguous
    # under b_trans, so K*2B(bf16) = 512B == the a2a3 L2 line (K=128 was 256B, half a
    # line -> wasted MTE2 DMA). At 256 the cube's L0A/L0B operand staging hits 100%
    # (the wall); 512 would spill it for no gain (swept: K=512 net-negative).
    a_k_tile = 256
    # proj_a is a pure-cube matmul scope (proj_a_mm) writing the fp32 GM intermediate
    # o_r (cf. expert_routed w2 decouple), consumed directly by the fused amax+quant
    # scope below; the decouple frees the cube N-frag from any vector-side UB constraint.
    proj_a_mm_n_tile = 128   # cube N frag; Mat/L0C have room but L0A/L0B are the wall at
                             # K=256, and a wider N raised cube exec without a TTT win (swept).
    mm_t_tile = 16
    # proj_b is decoupled into a pure-cube GEMM scope (proj_b_mm) and a pure-vector dequant
    # scope (proj_b_act) meeting through grouped INT32 partials in GM, so each sizes its
    # own N-fragment to its own wall (cf. the expert_routed w2 decouple). A device tile sweep
    # showed the cube is NOT the bottleneck (proj_b_mm ~32us, ~78% Exec, with L0C/L1 headroom)
    # while the vector dequant dominated: growing proj_b_act_n_tile 128->1024 cut the per-N-block
    # vector-setup count 4x and dropped standalone TTT ~835->~730us. The vector frag goes to
    # the UB wall; the cube frag sizes to its own L0C wall (below).
    b_k_tile = 256  # proj_b_mm cube K frag; the GEMM is not the proj_b bottleneck (see below),
                    # and a device sweep found growing it (512/1024) only re-streamed more weight
                    # for no TTT gain, so it stays at the cache-line-safe 256 (256 B per INT8 row).
    proj_b_mm_n_tile = 256    # cube N frag. A later device-bias-controlled sweep (paired
                              # within-device, post vector-retune) found 128->256 worth ~1.5-2%
                              # (fewer matmul setups: per-D-chunk inner N-frags 8->4; proj_b_mm
                              # exec ~33->31us). Acc = M*N*4 = 128*256*4 = 128KB rides the L0C
                              # wall exactly (fits a2a3); Mat ~192KB has room. proj_a N stayed
                              # 128: growing it was TTT-neutral (64->32 task drop offset by 2x
                              # per-task cube exec). b_k_tile stayed 256: the K=512 cache-line
                              # fix was ambiguous (raised proj_b dispatch-prop for no clear gain).
    proj_b_act_n_tile = 512   # vector N frag for the decoupled per-group dequant+sum (proj_b_act
                              # now sums o_groups INT32 partials, each x its group act scale, then
                              # x the per-channel weight scale -> BF16). 512 keeps the o_groups-way
                              # accumulate inside UB and avoids the extra dispatch wave seen at 256.
    # Fused amax+quant token tile. The fused scope streams o_r twice (amax pass + quant
    # pass) per token-tile rather than holding the whole row, so UB stays small; 8 keeps
    # the [1, quant_token_tile] fp32 amax tile 32-byte aligned (8*4=32B, the alloc-tile
    # row floor that a [quant_token_tile, 1] column accumulator would violate). The
    # full-row hold (read o_r once) needs quant_token_tile<=4 for UB but >=8 for that
    # alignment -- mutually exclusive -- so we stream; the 2nd pass mostly hits L2.
    quant_token_tile = 8
    proj_b_d_chunk = 512
    proj_b_act_t_tile = 8    # inner token tile for the proj_b_act o_groups-way INT32->FP32 accumulate
    proj_b_act_tblk = 8      # proj_b_act token block per task

    # derived tiling
    pa_nfrags = o_lora // proj_a_mm_n_tile   # proj_a cube N-frags per group
    pb_dchunks = d // proj_b_d_chunk
    pb_act_nreg = d // proj_b_act_n_tile
    pb_act_tblks = t // proj_b_act_tblk
    t_pad = ((t + mm_t_tile - 1) // mm_t_tile) * mm_t_tile

    assert t % 2 == 0
    assert h % 4 == 0
    assert qk_m_tile % h_tile == 0
    assert h % qk_m_tile == 0
    assert t % quant_token_tile == 0
    assert h % o_groups == 0
    assert (o_groups * o_lora) % b_k_tile == 0
    assert d % proj_b_mm_n_tile == 0, "proj_b_mm cube N-loop must cover d"
    assert d % proj_b_d_chunk == 0, "proj_b d-chunk loop must cover d"
    assert proj_b_d_chunk % proj_b_mm_n_tile == 0, "proj_b inner N-frag loop must cover the d-chunk"
    assert t % proj_b_act_tblk == 0 and proj_b_act_tblk % proj_b_act_t_tile == 0
    assert d % proj_b_act_n_tile == 0, "proj_b_act vector N-loop must cover d"
    assert o_lora % b_k_tile == 0, "proj_b group K-loop covers o_lora in b_k_tile iters"
    assert win <= topk, "the window is the leading sparse-K block"

    sparse_bias = pl.create_tensor([t, padded_topk], dtype=pl.FP32)

    # WAR marker (pypto-lib#481): the fused gather reads ori_kv inside qk_pv, but a
    # scalar-driven gather_row does not by itself mark the param add_inout (and an
    # in-qk_pv self-copy collides with the gather's tensor view). One no-op self-copy
    # marks ori_kv add_inout before qk_pv, so the enclosing layer's in-place KV-cache
    # writeback gets its WAR edge against the gather read. add_inout is a param-level
    # property, so a single tile touch suffices -- no per-token fan-out.
    with pl.at(level=pl.Level.CORE_GROUP, name_hint="kv_touch"):
        ori_kv_flat[0:t, 0:head_dim] = ori_kv_flat[0:t, 0:head_dim]

    # qk_pv gathers window/compressed rows into one L1 matmul operand. Invalid
    # lanes gather a finite row and are zeroed out by the neg_inf softmax bias.
    q_flat = pl.reshape(q, [t * h, head_dim])
    o_packed = pl.create_tensor([o_groups * t, o_group_in], dtype=pl.BF16)
    sparse_blk_mi = pl.create_tensor([t * (h // h_tile) * sparse_blocks * h_tile, 1], dtype=pl.FP32)
    sparse_blk_li = pl.create_tensor([t * (h // h_tile) * sparse_blocks * h_tile, 1], dtype=pl.FP32)
    sparse_blk_oi = pl.create_tensor([t * (h // h_tile) * sparse_blocks * h_tile, head_dim], dtype=pl.FP32)

    # Load-balanced qk_pv planning (qk_plan): a single scalar task compacts the
    # t*sparse_blocks (token, sparse-block) work items into qk_order[] -- non-empty
    # tiles (valid_block_mask > 0) first, empty tiles appended -- via one running
    # write cursor. qk_pv then dispatches num_qk_cores lanes; lane c walks its items
    # strided by num_qk_cores (qk_order[c], qk_order[c + NC], ...). Because the
    # non-empty tiles occupy the front of qk_order, they spread one-per-lane before
    # any lane takes a second -- the heavy tiles balance evenly across cores while the
    # cheap empty tiles fill the tail slots. Replaces the fixed strided (token,
    # block-lane) NSPLIT mapping, whose imbalance grew with per-token variance in the
    # valid-block count. The t/sparse_blocks scan loops are trace-time unrolled (small
    # constants) so the cursor read-modify-write is an explicit sequential chain.
    # cmp_sparse_indices holds compressed-cache slots (invalid = -1); valid_block_mask
    # flags non-empty sparse blocks. Both feed qk_pv, so they stay GM scratch here.
    cmp_sparse_indices = pl.create_tensor([t, cmp_topk], dtype=pl.INT32)
    valid_block_mask = pl.create_tensor([t, sparse_blocks], dtype=pl.INT32)
    qk_order = pl.create_tensor([qk_items], dtype=pl.INT32)
    qk_wcur = pl.create_tensor([1], dtype=pl.INT32)
    with pl.at(level=pl.Level.CORE_GROUP, name_hint="csa_slots_build_valid_qk_plan", allow_early_resolve=True) as qk_plan_tid:
        # Compressed slots [0, cmp_topk): vectorized masked copy over all t rows, keeping
        # raw iff 0 <= raw < floor((pos + 1) / COMPRESS_RATIO), as out = mask*(raw + 1) - 1.
        c_raw = pl.cast(idx_topk[0:t, 0:cmp_topk], target_type=pl.FP32)
        c_pos = pl.cast(position_ids[0:t, 0:1], target_type=pl.FP32)
        c_pos_q = pl.cast(pl.cast(pl.mul(pl.add(c_pos, 1.0), compress_ratio_inv), target_type=pl.INT32, mode="trunc"), target_type=pl.FP32)
        # Broadcast the per-token bound over cmp_topk cols.
        c_upper_b = pl.row_expand_mul(pl.full([t, cmp_topk], dtype=pl.FP32, value=1.0), c_pos_q)
        c_ge = pl.minimum(pl.maximum(pl.add(c_raw, csa_cmp_ge_bias), 0.0), 1.0)
        c_lt = pl.minimum(pl.maximum(pl.sub(c_upper_b, c_raw), 0.0), 1.0)
        c_mask = pl.mul(c_ge, c_lt)
        c_out = pl.sub(pl.mul(c_mask, pl.add(c_raw, 1.0)), 1.0)
        cmp_sparse_indices[0:t, 0:cmp_topk] = pl.cast(c_out, target_type=pl.INT32)
        # Block 0 (sliding-window) is always live; blocks 1.. from the compressed mask.
        for c_t0 in pl.range(t):
            pl.write(valid_block_mask, [c_t0, 0], pl.cast(1, pl.INT32))
        for c_sb in pl.range(1, sparse_blocks):
            c_s0 = (c_sb - 1) * attn_k_tile
            c_blk_valid = pl.row_max(c_mask[:, c_s0 : c_s0 + attn_k_tile])
            for c_dt in pl.range(t):
                c_valid = pl.cast(pl.read(c_blk_valid, [c_dt, 0]), target_type=pl.INT32)
                pl.write(valid_block_mask, [c_dt, c_sb], c_valid)

        # Additive softmax bias (0 valid / neg_inf invalid) that qk_pv adds onto the
        # scaled scores, so invalid lanes exp to ~0 with no per-block mask multiply.
        v_win_f = pl.cast(window_swa_indices[0:t, 0:win], target_type=pl.FP32)
        # Index contract (line 138): raw == -1 invalid, raw >= 0 valid. min(idx, 0)
        # is -1 for invalid / 0 for valid; * -neg_inf gives neg_inf / 0. Bit-exact,
        # 2 vector ops instead of the add/max/min/sub clamp chain. c_out is the just-
        # computed post-mask compressed slots (integer-valued), reused directly.
        v_win_valid = pl.minimum(pl.maximum(pl.add(v_win_f, 1.0), 0.0), 1.0)
        sparse_bias[0:t, 0:win] = pl.mul(pl.sub(v_win_valid, 1.0), -neg_inf)
        sparse_bias[0:t, win:topk] = pl.mul(pl.minimum(c_out, 0.0), -neg_inf)
        if padded_topk > topk:
            sparse_bias[0:t, topk:padded_topk] = pl.full([t, padded_topk - topk], dtype=pl.FP32, value=neg_inf)

        pl.write(qk_wcur, [0], pl.cast(0, pl.INT32))
        # Pass 1: non-empty tiles to the front of qk_order.
        for plan_t in pl.unroll(t):
            for plan_sb in pl.unroll(sparse_blocks):
                if pl.read(valid_block_mask, [plan_t, plan_sb]) > 0:
                    plan_w = pl.read(qk_wcur, [0])
                    pl.write(qk_order, [plan_w], pl.cast(plan_t * sparse_blocks + plan_sb, pl.INT32))
                    pl.write(qk_wcur, [0], pl.cast(plan_w + 1, pl.INT32))
        # Pass 2: empty tiles appended to the tail.
        for plan_t in pl.unroll(t):
            for plan_sb in pl.unroll(sparse_blocks):
                if pl.read(valid_block_mask, [plan_t, plan_sb]) <= 0:
                    plan_w = pl.read(qk_wcur, [0])
                    pl.write(qk_order, [plan_w], pl.cast(plan_t * sparse_blocks + plan_sb, pl.INT32))
                    pl.write(qk_wcur, [0], pl.cast(plan_w + 1, pl.INT32))

    # One lane per core. Each lane walks its planned items -- the (token, block)
    # work is derived per item, and qk_pv directly gathers window/compressed KV
    # rows into the shared matmul operand.
    with pl.spmd(num_qk_cores, name_hint="qk_pv", deps=[qk_plan_tid]) as qk_tid:
        qk_core = pl.tile.get_block_idx()
        # Items for this lane: qk_core, qk_core + num_qk_cores, ...  The per-lane
        # count is derived from the lane index (no stored per-core count); a lane
        # with index >= qk_items runs zero iterations.
        qk_lane_iters = (qk_items - qk_core + num_qk_cores - 1) // num_qk_cores
        for qk_it in pl.range(qk_lane_iters):
            qk_flat = qk_core + qk_it * num_qk_cores
            qk_item = pl.cast(pl.read(qk_order, [qk_flat]), pl.INDEX)
            qk_t = qk_item // sparse_blocks
            qk_sb = qk_item - qk_t * sparse_blocks
            qk_b = qk_t // s
            qk_token_base = qk_t * (h // h_tile) * sparse_blocks * h_tile
            qk_s0 = qk_sb * attn_k_tile
            qk_bias_row = sparse_bias[qk_t : qk_t + 1, qk_s0 : qk_s0 + attn_k_tile]
            qk_block_valid = pl.read(valid_block_mask, [qk_t, qk_sb])
            if qk_block_valid > 0:
                qk_kv = pl.create_l1([attn_k_tile, head_dim], pl.BF16)
                for qk_r in pl.range(attn_k_tile):
                    qk_k = qk_s0 + qk_r
                    if qk_k < win:
                        qk_win_slot_i32 = pl.read(window_swa_indices, [qk_t, qk_k])
                        if qk_win_slot_i32 >= 0:
                            qk_win_slot = pl.cast(qk_win_slot_i32, pl.INDEX)
                            qk_kv = pl.gather_row(qk_kv, ori_kv_flat, [qk_r, 0], [qk_win_slot, 0], [1, head_dim])
                        else:
                            qk_kv = pl.gather_row(qk_kv, ori_kv_flat, [qk_r, 0], [0, 0], [1, head_dim])
                    else:
                        qk_cmp_k = qk_k - win
                        if qk_cmp_k < cmp_topk:
                            qk_ridx = pl.read(cmp_sparse_indices, [qk_t, qk_cmp_k])
                            if qk_ridx >= 0:
                                qk_slot = qk_ridx
                                qk_cblk = pl.cast(pl.read(cmp_block_table, [qk_b, qk_slot // block_size]), pl.INDEX)
                                qk_csrc = qk_cblk * block_size + qk_slot % block_size
                                qk_kv = pl.gather_row(qk_kv, cmp_kv_flat, [qk_r, 0], [qk_csrc, 0], [1, head_dim])
                            else:
                                qk_kv = pl.gather_row(qk_kv, ori_kv_flat, [qk_r, 0], [0, 0], [1, head_dim])
                        else:
                            qk_kv = pl.gather_row(qk_kv, ori_kv_flat, [qk_r, 0], [0, 0], [1, head_dim])

                # Cube-batch qk_m_tile head rows per QK/PV matmul so the shared KV
                # tile is extracted L1->L0 once per qk_m_tile/h_tile head-tiles
                # (2x reuse at qk_m_tile=32) instead of per head-tile. The
                # [qk_m_tile, ...] softmax result is sliced back into h_tile-row
                # stores at the SAME offsets as the per-head-tile path
                # (qk_h_idx == qk_hb * (qk_m_tile // h_tile) + qk_sub), so the
                # sparse_blk_* layout and merge_norm are bit-identical.
                for qk_hb in pl.pipeline(h // qk_m_tile, stage=2):
                    qk_h0 = qk_hb * qk_m_tile
                    qk_head_row = qk_t * h + qk_h0
                    qk_q_tile = q_flat[qk_head_row : qk_head_row + qk_m_tile, 0 : head_dim]
                    qk_raw = pl.matmul(qk_q_tile, qk_kv, b_trans=True, out_dtype=pl.FP32)
                    qk_scaled = pl.mul(qk_raw, softmax_scale)
                    # Broadcast-add the per-block bias directly (col_expand_add) instead
                    # of col_expand into a dead pl.full(0) base + a separate add.
                    qk_scores = pl.col_expand_add(qk_scaled, qk_bias_row)
                    qk_mi = pl.row_max(qk_scores)
                    # Invalid lanes (neg_inf bias, zero kv rows) exp to ~0; all-invalid
                    # blocks die in the merge alpha/beta -- no mask multiply needed.
                    qk_exp = pl.exp(pl.row_expand_sub(qk_scores, qk_mi))
                    qk_li = pl.row_sum(qk_exp)
                    qk_exp_bf16 = pl.cast(qk_exp, target_type=pl.BF16, mode="rint")
                    qk_oi = pl.matmul(qk_exp_bf16, qk_kv, out_dtype=pl.FP32)
                    for qk_sub in pl.unroll(qk_m_tile // h_tile):
                        qk_h_idx = qk_hb * (qk_m_tile // h_tile) + qk_sub
                        qk_r0 = qk_sub * h_tile
                        qk_blk_base = qk_token_base + qk_h_idx * sparse_blocks * h_tile
                        qk_row = qk_blk_base + qk_sb * h_tile
                        sparse_blk_mi[qk_row : qk_row + h_tile, 0 : 1] = qk_mi[qk_r0 : qk_r0 + h_tile, 0 : 1]
                        sparse_blk_li[qk_row : qk_row + h_tile, 0 : 1] = qk_li[qk_r0 : qk_r0 + h_tile, 0 : 1]
                        sparse_blk_oi[qk_row : qk_row + h_tile, 0 : head_dim] = qk_oi[qk_r0 : qk_r0 + h_tile, 0 : head_dim]
            else:
                qk_oi_zero = pl.full([h_tile, head_dim], dtype=pl.FP32, value=0.0)
                for qk_h_idx in pl.range(h // h_tile):
                    qk_blk_base = qk_token_base + qk_h_idx * sparse_blocks * h_tile
                    qk_row = qk_blk_base + qk_sb * h_tile
                    for qk_hr in pl.range(h_tile):
                        pl.write(sparse_blk_mi, [qk_row + qk_hr, 0], -3.0e38)
                        pl.write(sparse_blk_li, [qk_row + qk_hr, 0], 0.0)
                    sparse_blk_oi[qk_row : qk_row + h_tile, 0 : head_dim] = qk_oi_zero

    # Precompute the head-invariant interleaved cos and sign*sin once: they depend
    # only on (token, column), not head, so building them per head would repeat the
    # same dup-gather h times on the bottleneck Vec engine. sign is folded into sin
    # (multiply by +/-1). The conjugate (inverse) rotation is:
    #   out[j] = x[j]*cos_il[j] + x[j^1]*sign[j]*sin_il[j]
    # Hoisted ABOVE merge_norm (which now fuses the rotation): independent of qk_pv,
    # so it overlaps it and is off merge_norm's critical path.
    rope_cos_il = pl.create_tensor([t, rope_dim], dtype=pl.FP32)
    rope_sin_signed = pl.create_tensor([t, rope_dim], dtype=pl.FP32)
    with pl.at(level=pl.Level.CORE_GROUP, name_hint="rope_cs"):
        cs_col = pl.col_expand_mul(
            pl.full([t, rope_dim], dtype=pl.FP32, value=1.0),
            pl.cast(pl.arange(0, [1, rope_dim], dtype=pl.INT32), target_type=pl.FP32))
        cs_dup_f = pl.cast(pl.cast(pl.mul(cs_col, 0.5), target_type=pl.INT32, mode="trunc"), target_type=pl.FP32)
        cs_dup_idx = pl.cast(cs_dup_f, target_type=pl.INT32)                                      # j>>1
        cs_lane = pl.sub(cs_col, pl.mul(cs_dup_f, 2.0))                                           # j%2
        cs_sign = pl.neg(pl.sub(pl.mul(cs_lane, 2.0), 1.0))                                       # [+1,-1,...] (conjugate)
        cs_cos = pl.cast(freqs_cos[0:t, 0:half_rope], target_type=pl.FP32)
        cs_sin = pl.cast(freqs_sin[0:t, 0:half_rope], target_type=pl.FP32)
        rope_cos_il[0:t, 0:rope_dim] = pl.gather(cs_cos, dim=-1, index=cs_dup_idx)
        rope_sin_signed[0:t, 0:rope_dim] = pl.mul(pl.gather(cs_sin, dim=-1, index=cs_dup_idx), cs_sign)

    # Online-softmax merge across sparse-K tiles, sink-norm, then fused inverse RoPE.
    # One spmd block per (token, head-tile) -- t*(h//h_tile) blocks -- so the merge
    # fans out over that many AIVs instead of t blocks each running a serial head-tile
    # loop. The inverse-RoPE rotation + rope-column pack is fused in (was a separate
    # "rope" spmd reading an attn_rope_stage GM round-trip): the head-tile's fp32 rope
    # segment is rotated in UB and packed straight into o_packed's rope columns.
    # with-form spmd so the dispatch TaskId (merge_tid) can be an explicit dep of
    # the manual-scope proj_a tasks below (which read merge_norm's o_packed cols).
    with pl.spmd(t * (h // h_tile), name_hint="merge_norm") as merge_tid:
        m_idx = pl.tile.get_block_idx()
        m_t = m_idx // (h // h_tile)
        m_h_idx = m_idx - m_t * (h // h_tile)
        m_h0 = m_h_idx * h_tile
        m_blk_base = m_idx * sparse_blocks * h_tile
        m_mi = sparse_blk_mi[m_blk_base : m_blk_base + h_tile, 0 : 1]
        m_li = sparse_blk_li[m_blk_base : m_blk_base + h_tile, 0 : 1]
        m_oi = sparse_blk_oi[m_blk_base : m_blk_base + h_tile, 0 : head_dim]

        # Guarded so the SWA (sparse_blocks == 1) specialization uses the
        # single block's stats directly instead of an empty merge loop.
        if sparse_blocks > 1:
            for m_sb in pl.range(1, sparse_blocks):
                m_row = m_blk_base + m_sb * h_tile
                m_cur_mi = sparse_blk_mi[m_row : m_row + h_tile, 0 : 1]
                m_cur_li = sparse_blk_li[m_row : m_row + h_tile, 0 : 1]
                m_cur_oi = sparse_blk_oi[m_row : m_row + h_tile, 0 : head_dim]
                m_mi_new = pl.maximum(m_mi, m_cur_mi)
                m_alpha = pl.exp(pl.sub(m_mi, m_mi_new))
                m_beta = pl.exp(pl.sub(m_cur_mi, m_mi_new))
                m_li = pl.add(pl.mul(m_alpha, m_li), pl.mul(m_beta, m_cur_li))
                m_oi = pl.add(pl.row_expand_mul(m_oi, m_alpha), pl.row_expand_mul(m_cur_oi, m_beta))
                m_mi = m_mi_new

        n_sink_bias = pl.reshape(attn_sink[m_h0 : m_h0 + h_tile], [h_tile, 1])
        n_sink_tile = pl.add(pl.sub(m_mi, m_mi), n_sink_bias)
        n_denom = pl.add(m_li, pl.exp(pl.sub(n_sink_tile, m_mi)))
        n_full = pl.row_expand_div(m_oi, n_denom)[0 : h_tile, 0 : head_dim]
        n_bf16 = pl.cast(n_full, target_type=pl.BF16, mode="rint")

        # Inverse RoPE on this head-tile's fp32 rope segment. cos_il / sign*sin are
        # head-invariant for token m_t, so col_expand them over the h_tile head rows;
        # swap_idx (j^1) pairs the interleaved real/imag lanes. Rounded to bf16 (golden
        # also rounds inverse-RoPE to bf16) and packed into o_packed's rope columns.
        m_col = pl.col_expand_mul(
            pl.full([h_tile, rope_dim], dtype=pl.FP32, value=1.0),
            pl.cast(pl.arange(0, [1, rope_dim], dtype=pl.INT32), target_type=pl.FP32))
        m_dup_f = pl.cast(pl.cast(pl.mul(m_col, 0.5), target_type=pl.INT32, mode="trunc"), target_type=pl.FP32)
        m_lane = pl.sub(m_col, pl.mul(m_dup_f, 2.0))                                              # j%2
        m_swap_idx = pl.cast(pl.sub(pl.add(m_col, 1.0), pl.mul(m_lane, 2.0)), target_type=pl.INT32)  # j^1
        m_rope = n_full[0 : h_tile, nope_dim : head_dim]
        m_cos_il = rope_cos_il[m_t : m_t + 1, 0 : rope_dim]
        m_sin_signed = rope_sin_signed[m_t : m_t + 1, 0 : rope_dim]
        m_swapped = pl.gather(m_rope, dim=-1, index=m_swap_idx)
        m_rot = pl.add(pl.col_expand_mul(m_rope, m_cos_il), pl.col_expand_mul(m_swapped, m_sin_signed))
        n_rope_bf16 = pl.cast(m_rot, target_type=pl.BF16, mode="rint")

        for n_hi in pl.range(h_tile):
            n_gh = m_h0 + n_hi
            n_g = n_gh // heads_per_group
            n_hh = n_gh - n_g * heads_per_group
            n_pack_row = n_g * t + m_t
            n_col = n_hh * head_dim
            o_packed[n_pack_row : n_pack_row + 1, n_col : n_col + nope_dim] = n_bf16[n_hi : n_hi + 1, 0 : nope_dim]
            o_packed[n_pack_row : n_pack_row + 1, n_col + nope_dim : n_col + head_dim] = n_rope_bf16[n_hi : n_hi + 1, 0 : rope_dim]

    # ========================================================================
    # Back-to-back grouped output projection (manual scope, PER-GROUP INT8 quant).
    #
    # Per-GROUP amax localizes the quant reduction to each o_lora group (vs the
    # per-ROW-amax form, where a full-8192-row reduction is a hard barrier between
    # proj_a and proj_b), so the three stages PIPELINE per group with qwen3-style
    # fine-grained deps: proj_b[*, g] waits only on quant[g], which waits only on
    # proj_a[g, *] -- so proj_b's cube for group g runs while proj_a/quant of later
    # groups are still in flight (a genuine proj_a<->proj_b back-to-back GEMM).
    #
    # manual_scope suppresses auto-dep, so every edge is explicit: each proj_a grid
    # waits on merge_norm; quant[g] waits on the group grid; proj_b[g] waits on
    # quant[g] and writes a disjoint group partial. proj_b_act combines those partials
    # with their group row scales and is the consolidated attn_out writer.
    # ========================================================================
    o_r_pad = pl.create_tensor([t_pad, o_groups * o_lora], dtype=pl.FP32)
    o_r_i8_pad = pl.create_tensor([t_pad, o_groups * o_lora], dtype=pl.INT8)
    act_scale_dq = pl.create_tensor([o_groups, t], dtype=pl.FP32)
    # Per-group INT32 partials: proj_b_mm (pure cube) writes group g's contribution to
    # output channel n at partials[:, g*d + n]; proj_b_act (pure vector) sums the
    # o_groups partials with their per-group act scales. No atomic-add -> no zero-seed.
    partials = pl.create_tensor([t_pad, o_groups * d], dtype=pl.INT32)
    proj_b_tids = pl.array.create(o_groups, pl.TASK_ID)

    with pl.manual_scope():
        for g in pl.parallel(o_groups):
            row_base_o = g * t
            out_col_g = g * o_lora

            with pl.spmd(
                pa_nfrags,
                name_hint="proj_a_mm",
                deps=[merge_tid],
                allow_early_resolve=True,
            ) as pa_tid:
                nf = pl.tile.get_block_idx()
                n0 = nf * proj_a_mm_n_tile
                xa0_chunk = pl.slice(o_packed, [mm_t_tile, a_k_tile], [row_base_o, 0], valid_shape=[t, a_k_tile])
                wa0_chunk = o_proj.wo_a[g : g + 1, n0 : n0 + proj_a_mm_n_tile, 0:a_k_tile]
                acc_a = pl.matmul(xa0_chunk, wa0_chunk, b_trans=True, out_dtype=pl.FP32)
                for kb in pl.pipeline(1, o_group_in // a_k_tile, stage=2):
                    k0 = kb * a_k_tile
                    xa_k_chunk = pl.slice(o_packed, [mm_t_tile, a_k_tile], [row_base_o, k0], valid_shape=[t, a_k_tile])
                    wa_k_chunk = o_proj.wo_a[g : g + 1, n0 : n0 + proj_a_mm_n_tile, k0 : k0 + a_k_tile]
                    acc_a = pl.matmul_acc(acc_a, xa_k_chunk, wa_k_chunk, b_trans=True)
                o_r_pad = pl.assemble(o_r_pad, acc_a, [0, out_col_g + n0])

            col_g = g * o_lora
            with pl.at(
                level=pl.Level.CORE_GROUP,
                name_hint="quant",
                deps=[pa_tid],
                allow_early_resolve=True,
            ) as q_tid:
                for qt in pl.pipeline(0, t, quant_token_tile, stage=2):
                    oc_amax = o_r_pad[qt : qt + quant_token_tile, col_g : col_g + o_lora]
                    g_abs = pl.abs(oc_amax)
                    g_row_max = pl.row_max(g_abs)
                    g_row_max = pl.reshape(g_row_max, [1, quant_token_tile])
                    g_amax_floor = pl.full([1, quant_token_tile], dtype=pl.FP32, value=int8_amax_eps)
                    g_amax = pl.maximum(g_amax_floor, g_row_max)
                    g_scale_num = pl.full([1, quant_token_tile], dtype=pl.FP32, value=int8_scale_max)
                    g_sq_row = pl.div(g_scale_num, g_amax)
                    act_scale_dq = pl.assemble(act_scale_dq, pl.recip(g_sq_row), [g, qt])
                    g_sq_col = pl.reshape(g_sq_row, [quant_token_tile, 1])
                    oc_q = o_r_pad[qt : qt + quant_token_tile, col_g : col_g + o_lora]
                    oq_scaled = pl.row_expand_mul(oc_q, g_sq_col)
                    oq_i32 = pl.cast(oq_scaled, target_type=pl.INT32, mode="rint")
                    oq_half = pl.cast(oq_i32, target_type=pl.FP16, mode="round")
                    oq_i8 = pl.cast(oq_half, target_type=pl.INT8, mode="trunc")
                    o_r_i8_pad = pl.assemble(o_r_i8_pad, oq_i8, [qt, col_g])
                    if t_pad > t:
                        zero_half = pl.full([t_pad - t, o_lora], dtype=pl.FP16, value=0.0)
                        zero_i8 = pl.cast(zero_half, target_type=pl.INT8, mode="trunc")
                        o_r_i8_pad = pl.assemble(o_r_i8_pad, zero_i8, [t, col_g])

            with pl.spmd(pb_dchunks, name_hint="proj_b_mm", deps=[q_tid], allow_early_resolve=True) as pb_tid:
                dc = pl.tile.get_block_idx()
                d0 = dc * proj_b_d_chunk
                for nf in pl.range(proj_b_d_chunk // proj_b_mm_n_tile):
                    n0 = d0 + nf * proj_b_mm_n_tile
                    acc_b = pl.create_tensor([t_pad, proj_b_mm_n_tile], dtype=pl.INT32)
                    for kb in pl.pipeline(0, o_lora // b_k_tile, stage=2):
                        k0 = col_g + kb * b_k_tile
                        if kb == 0:
                            b_act = o_r_i8_pad[:, col_g : col_g + b_k_tile]
                            b_weight = o_proj.wo_b[n0 : n0 + proj_b_mm_n_tile, col_g : col_g + b_k_tile]
                            acc_b = pl.matmul(b_act, b_weight, b_trans=True, out_dtype=pl.INT32)
                        else:
                            b_act = o_r_i8_pad[:, k0 : k0 + b_k_tile]
                            b_weight = o_proj.wo_b[n0 : n0 + proj_b_mm_n_tile, k0 : k0 + b_k_tile]
                            acc_b = pl.matmul_acc(acc_b, b_act, b_weight, b_trans=True)
                    partials = pl.assemble(partials, acc_b, [0, g * d + n0])
            proj_b_tids[g] = pb_tid

    # proj_b_act (PURE-VECTOR consolidated writer, auto region): sum the o_groups INT32
    # partials -- each dequantized by its group's per-row act scale -- then apply the
    # per-channel weight scale -> BF16. Explicit deps on all proj_b_mm tasks bridge
    # manual_scope -> the return's auto-dep (this auto-region write registers the edge).
    with pl.spmd(
        pb_act_nreg * pb_act_tblks,
        name_hint="proj_b_act",
        deps=[proj_b_tids[i] for i in range(o_groups)],
        allow_early_resolve=True,
    ) as _act_tid:
        act_idx = pl.tile.get_block_idx()
        nreg = act_idx // pb_act_tblks
        tblk = act_idx - nreg * pb_act_tblks
        ob_n0 = nreg * proj_b_act_n_tile
        t0 = tblk * proj_b_act_tblk
        wb_scale = o_proj.wo_b_scale[ob_n0 : ob_n0 + proj_b_act_n_tile]
        wb_scale_chunk = pl.reshape(wb_scale, [1, proj_b_act_n_tile])
        for b_tb in pl.range(t0, t0 + proj_b_act_tblk, proj_b_act_t_tile):
            acc = pl.full([proj_b_act_t_tile, proj_b_act_n_tile], dtype=pl.FP32, value=0.0)
            for act_g in pl.pipeline(o_groups, stage=2):
                p_col0 = act_g * d + ob_n0
                p_g = partials[b_tb : b_tb + proj_b_act_t_tile, p_col0 : p_col0 + proj_b_act_n_tile]
                g_scale_row = act_scale_dq[act_g : act_g + 1, b_tb : b_tb + proj_b_act_t_tile]
                g_scale = pl.reshape(g_scale_row, [proj_b_act_t_tile, 1])
                p_g_f32 = pl.cast(p_g, target_type=pl.FP32, mode="none")
                p_g_scaled = pl.row_expand_mul(p_g_f32, g_scale)
                acc = pl.add(acc, p_g_scaled)
            out_t = pl.col_expand_mul(acc, wb_scale_chunk)
            out_bf16 = pl.cast(out_t, target_type=pl.BF16, mode="rint")
            attn_out[b_tb : b_tb + proj_b_act_t_tile, ob_n0 : ob_n0 + proj_b_act_n_tile] = out_bf16

    return


@pl.jit.inline
def sparse_attn_shim(
    q: pl.Tensor[[T, H, HEAD_DIM], pl.BF16],
    ori_kv_flat: pl.Tensor[[ORI_BLOCK_NUM * BLOCK_SIZE, HEAD_DIM], pl.BF16],
    window_swa_indices: pl.Tensor[[T, WIN], pl.INT32],
    cmp_kv_flat: pl.Tensor[[CMP_BLOCK_NUM * BLOCK_SIZE, HEAD_DIM], pl.BF16],
    cmp_block_table: pl.Tensor[[B, CMP_MAX_BLOCKS], pl.INT32],
    idx_topk: pl.Tensor[[T, CMP_TOPK], pl.INT32],
    position_ids: pl.Tensor[[T, 1], pl.INT32],
    attn_sink: pl.Tensor[[H], pl.FP32],
    freqs_cos: pl.Tensor[[T, ROPE_DIM], pl.BF16],
    freqs_sin: pl.Tensor[[T, ROPE_DIM], pl.BF16],
    wo_a: pl.Tensor[[O_GROUPS, O_LORA, O_GROUP_IN], pl.BF16],
    wo_b: pl.Tensor[[D, O_GROUPS * O_LORA], pl.INT8],
    wo_b_scale: pl.Tensor[[D], pl.FP32],
    attn_out: pl.Tensor[[T, D], pl.BF16],
):
    """The jit-inline ABI hop over the ``sparse_attn`` expansion.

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
    sparse_attn(
        q,
        ori_kv_flat,
        window_swa_indices,
        cmp_kv_flat,
        cmp_block_table,
        idx_topk,
        position_ids,
        attn_sink,
        freqs_cos,
        freqs_sin,
        OProj(wo_a, wo_b, wo_b_scale),
        attn_out,
    )


@pl.jit
def sparse_attn_test(
    q: pl.Tensor[[T, H, HEAD_DIM], pl.BF16],
    ori_kv: pl.Tensor[[ORI_BLOCK_NUM, BLOCK_SIZE, 1, HEAD_DIM], pl.BF16],
    window_swa_indices: pl.Tensor[[T, WIN], pl.INT32],
    cmp_kv: pl.Tensor[[CMP_BLOCK_NUM, BLOCK_SIZE, 1, HEAD_DIM], pl.BF16],
    cmp_block_table: pl.Tensor[[B, CMP_MAX_BLOCKS], pl.INT32],
    idx_topk: pl.Tensor[[T, INDEXER_SCORE_LEN], pl.INT32],
    position_ids: pl.Tensor[[T, 1], pl.INT32],
    attn_sink: pl.Tensor[[H], pl.FP32],
    freqs_cos: pl.Tensor[[T, ROPE_DIM], pl.BF16],
    freqs_sin: pl.Tensor[[T, ROPE_DIM], pl.BF16],
    wo_a: pl.Tensor[[O_GROUPS, O_LORA, O_GROUP_IN], pl.BF16],
    wo_b: pl.Tensor[[D, O_GROUPS * O_LORA], pl.INT8],
    wo_b_scale: pl.Tensor[[D], pl.FP32],
    attn_out: pl.Out[pl.Tensor[[T, D], pl.BF16]],
):
    # Flatten the paged caches to rows: the sparse-attn block contracts over
    # flat KV rows; pool capacity stays here with the cache owner.
    ori_kv_flat = pl.reshape(ori_kv, [ORI_BLOCK_NUM * BLOCK_SIZE, HEAD_DIM])
    cmp_kv_flat = pl.reshape(cmp_kv, [CMP_BLOCK_NUM * BLOCK_SIZE, HEAD_DIM])
    sparse_attn(
        q,
        ori_kv_flat,
        window_swa_indices,
        cmp_kv_flat,
        cmp_block_table,
        idx_topk,
        position_ids,
        attn_sink,
        freqs_cos,
        freqs_sin,
        OProj(wo_a, wo_b, wo_b_scale),
        attn_out,
    )
    return attn_out


def _int8_quant_per_row(x):
    """Per-row INT8 symmetric quant matching the runtime W8A8C16 activation path."""
    import torch

    rows = x.float().reshape(-1, x.shape[-1])
    amax = rows.abs().amax(dim=-1, keepdim=True).clamp_min(INT8_AMAX_EPS)
    scale_quant = INT8_SCALE_MAX / amax
    scaled = rows * scale_quant
    out_i8 = torch.round(scaled).to(torch.int32).to(torch.float16).to(torch.int8)
    scale_dequant = 1.0 / scale_quant
    return out_i8.reshape_as(x), scale_dequant.reshape(*x.shape[:-1], 1)


def _quant_w_per_channel(w):
    """Per-output-channel INT8 quant on the last axis."""
    import torch

    amax = w.float().abs().amax(dim=-1).clamp_min(INT8_AMAX_EPS)
    scale_quant = INT8_SCALE_MAX / amax
    scaled = w.float() * scale_quant.unsqueeze(-1)
    w_i8 = torch.round(scaled).to(torch.int32).to(torch.float16).to(torch.int8)
    return w_i8, (1.0 / scale_quant).float()


def golden_sparse_attn(tensors):
    """Torch reference: sparse_attn decode path followed by grouped o_proj."""
    import torch

    q = tensors["q"].float()
    ori_kv = tensors["ori_kv"].float()
    window_swa_indices = tensors["window_swa_indices"]
    cmp_kv = tensors["cmp_kv"].float()
    cmp_block_table = tensors["cmp_block_table"]
    # Compressed slots: keep raw indexer topk iff 0 <= raw < floor((pos + 1) /
    # COMPRESS_RATIO), else -1 -- the masking sparse_attn now folds in internally.
    raw = tensors["idx_topk"][:, :CMP_TOPK].to(torch.int64)
    bound = ((tensors["position_ids"][:, 0].to(torch.int64) + 1) // DEFAULT_COMPRESS_RATIO).unsqueeze(1)
    keep = (raw >= 0) & (raw < bound)
    cmp_sparse_indices = torch.where(keep, raw, torch.full_like(raw, -1)).to(torch.int32)
    attn_sink = tensors["attn_sink"].float()
    cos = tensors["freqs_cos"].float()
    sin = tensors["freqs_sin"].float()
    wo_a = tensors["wo_a"].float()
    wo_b_i8 = tensors["wo_b"]
    wo_b_scale = tensors["wo_b_scale"].float()

    o = torch.zeros(T, H, HEAD_DIM)

    # Per-query-token attention. The window prefix is driven by window_swa_indices;
    # cmp_sparse_indices contains compressed-cache slots only.
    for t in range(T):
        b = t // S
        kv_rows = []
        valid = []

        for raw in window_swa_indices[t].tolist():
            slot = int(raw)
            if slot >= 0:
                blk_id = slot // BLOCK_SIZE
                intra = slot % BLOCK_SIZE
                kv_rows.append(ori_kv[blk_id, intra, 0])
                valid.append(True)
            else:
                kv_rows.append(torch.zeros(HEAD_DIM, dtype=ori_kv.dtype))
                valid.append(False)

        for raw in cmp_sparse_indices[t].tolist():
            if raw < 0:
                kv_rows.append(torch.zeros(HEAD_DIM, dtype=ori_kv.dtype))
                valid.append(False)
                continue
            cmp_slot = int(raw)
            blk_id = int(cmp_block_table[b, cmp_slot // BLOCK_SIZE].item())
            intra = cmp_slot % BLOCK_SIZE
            kv_rows.append(cmp_kv[blk_id, intra, 0])
            valid.append(True)

        if not any(valid):
            continue

        pad_k = PADDED_TOPK - TOPK
        if pad_k:
            kv_rows.extend(torch.zeros(HEAD_DIM, dtype=ori_kv.dtype) for _ in range(pad_k))
            valid.extend(False for _ in range(pad_k))

        kv_b = torch.stack(kv_rows, dim=0)
        valid_b = torch.tensor(valid, dtype=torch.bool)
        q_t = q[t]

        block_mi = []
        block_li = []
        block_oi = []
        for tile_start in range(0, PADDED_TOPK, ATTN_K_TILE):
            kv_tile = kv_b[tile_start:tile_start + ATTN_K_TILE]
            valid_tile = valid_b[tile_start:tile_start + ATTN_K_TILE]
            scores = (q_t @ kv_tile.T) * SOFTMAX_SCALE
            scores = scores.masked_fill(~valid_tile.unsqueeze(0), NEG_INF)
            mi = scores.max(dim=-1, keepdim=True).values
            exp_scores = torch.exp(scores - mi).masked_fill(~valid_tile.unsqueeze(0), 0.0)
            li = exp_scores.sum(dim=-1, keepdim=True)
            oi = exp_scores.to(torch.bfloat16).float() @ kv_tile.to(torch.bfloat16).float()
            block_mi.append(mi)
            block_li.append(li)
            block_oi.append(oi)

        score_max = block_mi[0]
        li = block_li[0]
        oi_num = block_oi[0]
        for mi_cur, li_cur, oi_cur in zip(block_mi[1:], block_li[1:], block_oi[1:]):
            score_max_new = torch.maximum(score_max, mi_cur)
            alpha = torch.exp(score_max - score_max_new)
            beta = torch.exp(mi_cur - score_max_new)
            li = alpha * li + beta * li_cur
            oi_num = alpha * oi_num + beta * oi_cur
            score_max = score_max_new

        denom = li + torch.exp(attn_sink.unsqueeze(-1) - score_max)
        o[t] = oi_num / denom

    rope_pair = o[..., NOPE_DIM:].unflatten(-1, (-1, 2))
    rope_even = rope_pair[..., 0]
    rope_odd = rope_pair[..., 1]
    cos_half = cos[:, :HALF_ROPE].unsqueeze(1)
    sin_half = sin[:, :HALF_ROPE].unsqueeze(1)
    inv_even = (rope_even * cos_half + rope_odd * sin_half).to(torch.bfloat16).float()
    inv_odd = (rope_odd * cos_half - rope_even * sin_half).to(torch.bfloat16).float()
    o_rope = torch.stack([inv_even, inv_odd], dim=-1).flatten(-2)
    o = torch.cat([o[..., :NOPE_DIM], o_rope], dim=-1).to(torch.bfloat16)

    seq_per_batch = T // B
    o_model = o.float().view(B, seq_per_batch, O_GROUPS, O_GROUP_IN)
    o_r = torch.einsum("bsgd,grd->bsgr", o_model, wo_a)
    # PER-GROUP INT8 activation quant (one amax per O_LORA group, not per full row):
    # this localizes the reduction so proj_a[g]->quant[g]->proj_b[g] can pipeline
    # back-to-back. Each group's INT32 partial is dequantized by its OWN per-row
    # activation scale before the groups are summed (the per-group scale cannot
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

def build_tensor_specs(
    compress_ratio: int = DEFAULT_COMPRESS_RATIO,
    causal_regression_fixture: bool = False,
    short_window_fixture: bool = False,
    mixed_topk_fixture: bool = False,
    cache_window_replacement_fixture: bool = False,
):
    """Build deterministic demo tensors for the merged standalone harness."""
    import torch
    from decode_metadata import block_table
    from golden import TensorSpec
    from rope_tables import build_deepseek_v4_rope_tables, materialize_token_rope_tables

    cmp_valid = get_standalone_cmp_valid(compress_ratio)
    shared_freqs_cos, shared_freqs_sin = build_deepseek_v4_rope_tables(M, compress_ratio, dtype=torch.bfloat16)
    shared_rope_cos, shared_rope_sin = materialize_token_rope_tables(
        shared_freqs_cos,
        shared_freqs_sin,
        torch.arange(T, dtype=torch.int32),
    )

    def init_q():
        """Initialize the query tensor used by the decode attention stage."""
        q = torch.rand(T, H, HEAD_DIM) - 0.5
        if causal_regression_fixture:
            q[0].fill_(1.0)
        return q

    def init_ori_kv():
        """Initialize the sliding-window KV cache pages."""
        kv = torch.rand(ORI_BLOCK_NUM, BLOCK_SIZE, 1, HEAD_DIM) - 0.5
        if causal_regression_fixture:
            kv[0, WIN - 1, 0].fill_(8.0)
        if cache_window_replacement_fixture:
            kv[0, 16, 0].fill_(0.0)
            kv[0, 16, 0, 0] = 4.0
        return kv

    def init_window_swa_indices():
        """Build physical cache-row indices for standalone window raw slots."""
        tbl = init_window_block_table()
        indices = torch.full((T, WIN), -1, dtype=torch.int32)
        for t in range(T):
            b = t // S
            for raw in range(WIN):
                blk = int(tbl[b, raw // BLOCK_SIZE].item())
                if blk >= 0:
                    indices[t, raw] = blk * BLOCK_SIZE + raw % BLOCK_SIZE
        return indices

    def init_cmp_kv():
        """Initialize the compressed-cache KV pages."""
        return torch.rand(CMP_BLOCK_NUM, BLOCK_SIZE, 1, HEAD_DIM) - 0.5

    def init_attn_sink():
        """Initialize the per-head sink logits to zero."""
        return torch.zeros(H)

    def init_window_block_table():
        """Build the demo block table for the sliding-window cache pages."""
        return block_table(
            batch=B,
            table_blocks=ORI_MAX_BLOCKS,
            physical_blocks=ORI_BLOCK_NUM,
        )

    def init_cmp_block_table():
        """Build the demo block table for the compressed-cache pages."""
        return block_table(
            batch=B,
            table_blocks=CMP_MAX_BLOCKS,
            physical_blocks=CMP_BLOCK_NUM,
        )

    def init_cmp_sparse_indices():
        """Build the compressed sparse index list."""
        indices = torch.full((T, CMP_TOPK), -1, dtype=torch.int32)
        indices[:, :cmp_valid] = torch.arange(cmp_valid, dtype=torch.int32).unsqueeze(0).expand(T, -1)
        if short_window_fixture:
            indices[:, :] = -1
            indices[:, :17] = torch.arange(17, dtype=torch.int32).unsqueeze(0).expand(T, -1)
        if mixed_topk_fixture:
            indices[:, :] = -1
            mixed_cmp_valid = min(cmp_valid, IDX_TOPK)
            if mixed_cmp_valid:
                indices[:, :mixed_cmp_valid] = torch.arange(mixed_cmp_valid, dtype=torch.int32).unsqueeze(0).expand(T, -1)
        if cache_window_replacement_fixture:
            indices[:, :] = -1
        if causal_regression_fixture:
            indices[0, :] = -1
        return indices

    def init_idx_topk():
        """Raw indexer topk feeding sparse_attn's compressed-slot masking. Only the
        first CMP_TOPK cols are read; identity mask here (see init_position_ids), so
        the masked output equals this fixture pattern."""
        topk = torch.full((T, INDEXER_SCORE_LEN), -1, dtype=torch.int32)
        topk[:, :CMP_TOPK] = init_cmp_sparse_indices()
        return topk

    def init_position_ids():
        """Large enough that floor((pos + 1) / COMPRESS_RATIO) >= CMP_TOPK, so the
        per-token bound never clips the fixture slots (mask reduces to raw >= 0)."""
        return torch.full((T, 1), DEFAULT_COMPRESS_RATIO * CMP_TOPK, dtype=torch.int32)

    def init_cos():
        """Build the split-half cosine table used by the inverse-RoPE reference."""
        return shared_rope_cos.clone()

    def init_sin():
        """Build the split-half sine table used by the inverse-RoPE reference."""
        return shared_rope_sin.clone()

    def init_wo_a():
        """Initialize the grouped first-stage output-projection weights."""
        return (torch.rand(O_GROUPS, O_LORA, O_GROUP_IN) - 0.5) / (O_GROUP_IN ** 0.5)

    wo_b_bf16 = ((torch.rand(D, O_GROUPS * O_LORA) - 0.5) / ((O_GROUPS * O_LORA) ** 0.5)).to(torch.bfloat16)
    wo_b_i8, wo_b_scale = _quant_w_per_channel(wo_b_bf16)

    def init_wo_b():
        """Initialize the second-stage output-projection weights in per-channel INT8 form."""
        return wo_b_i8

    def init_wo_b_scale():
        """Initialize the dequant scales paired with the INT8 second-stage weights."""
        return wo_b_scale

    return [
        TensorSpec("q", [T, H, HEAD_DIM], torch.bfloat16, init_value=init_q),
        TensorSpec("ori_kv", [ORI_BLOCK_NUM, BLOCK_SIZE, 1, HEAD_DIM], torch.bfloat16, init_value=init_ori_kv),
        TensorSpec("window_swa_indices", [T, WIN], torch.int32, init_value=init_window_swa_indices),
        TensorSpec("cmp_kv", [CMP_BLOCK_NUM, BLOCK_SIZE, 1, HEAD_DIM], torch.bfloat16, init_value=init_cmp_kv),
        TensorSpec("cmp_block_table", [B, CMP_MAX_BLOCKS], torch.int32, init_value=init_cmp_block_table),
        TensorSpec("idx_topk", [T, INDEXER_SCORE_LEN], torch.int32, init_value=init_idx_topk),
        TensorSpec("position_ids", [T, 1], torch.int32, init_value=init_position_ids),
        TensorSpec("attn_sink", [H], torch.float32, init_value=init_attn_sink),
        TensorSpec("freqs_cos", [T, ROPE_DIM], torch.bfloat16, init_value=init_cos),
        TensorSpec("freqs_sin", [T, ROPE_DIM], torch.bfloat16, init_value=init_sin),
        TensorSpec("wo_a", [O_GROUPS, O_LORA, O_GROUP_IN], torch.bfloat16, init_value=init_wo_a),
        TensorSpec("wo_b", [D, O_GROUPS * O_LORA], torch.int8, init_value=init_wo_b),
        TensorSpec("wo_b_scale", [D], torch.float32, init_value=init_wo_b_scale),
        TensorSpec("attn_out", [T, D], torch.bfloat16, is_output=True),
    ]


if __name__ == "__main__":
    import argparse
    from golden import ratio_allclose, run_jit

    parser = argparse.ArgumentParser()
    parser.add_argument("-p", "--platform", type=str, default="a2a3",
                        choices=["a2a3", "a2a3sim", "a5", "a5sim"])
    parser.add_argument("-d", "--device", type=int, default=0)
    # --compress-ratio only selects which compressed-tail data pattern to validate;
    # the pruned widths are covered by the swa/hca variant tests.
    parser.add_argument("--compress-ratio", type=int, default=DEFAULT_COMPRESS_RATIO,
                        choices=list(SUPPORTED_COMPRESS_RATIOS))
    parser.add_argument("--causal-regression-fixture", action="store_true", default=False,
                        help="Amplify the S=2 future-window-slot regression; use with --compress-ratio 0.")
    parser.add_argument("--short-window-fixture", action="store_true", default=False,
                        help="Use a short-window topk row with valid prefix + -1 padding.")
    parser.add_argument("--mixed-topk-fixture", action="store_true", default=False,
                        help="Use -1-padded window slots with valid compressed raw indices.")
    parser.add_argument("--cache-window-replacement-fixture", action="store_true", default=False,
                        help="Place a sentinel row inside the cache window prefix.")
    parser.add_argument("--golden-data", type=str, default=None)
    parser.add_argument("--enable-l2-swimlane", type=int, nargs="?", const=1, default=0, choices=(0, 1, 2))
    parser.add_argument("--enable-dep-gen", action="store_true", default=False,
                        help="Capture PTO2 dependency edges (deps.json); the swimlane "
                             "converter draws fanout/fanin arrows from the sibling file.")
    parser.add_argument("--enable-pmu", nargs="?", const=2, default=0, type=int, choices=[0, 1, 2, 4])
    parser.add_argument("--dump-passes", action="store_true", default=False)
    args = parser.parse_args()

    compress_ratio = args.compress_ratio
    print(f"compress_ratio={compress_ratio} "
          f"-> TOPK={TOPK} SPARSE_BLOCKS={SPARSE_BLOCKS} PADDED_TOPK={PADDED_TOPK}", flush=True)

    result = run_jit(
        fn=sparse_attn_test,
        specs=build_tensor_specs(
            compress_ratio,
            args.causal_regression_fixture,
            args.short_window_fixture,
            args.mixed_topk_fixture,
            args.cache_window_replacement_fixture,
        ),
        golden_fn=golden_sparse_attn,
        golden_data=args.golden_data,
        compile_cfg=dict(dump_passes=args.dump_passes),
        runtime_cfg=dict(
            platform=args.platform,
            device_id=args.device,
            enable_l2_swimlane=args.enable_l2_swimlane,
            enable_dep_gen=args.enable_dep_gen,
            enable_pmu=args.enable_pmu,
        ),
        rtol=1e-3,
        atol=1e-3,
        compare_fn={
            "attn_out": ratio_allclose(atol=1e-4, rtol=1.0 / 128),
        },
    )
    if not result.passed:
        if result.error:
            print(result.error)
        raise SystemExit(1)
