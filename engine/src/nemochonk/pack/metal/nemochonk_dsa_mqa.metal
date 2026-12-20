// =============================================================================
// engine/src/nemochonk/metal/nemochonk_dsa_mqa.metal
//
// Zero-RoPE (NoPE) 16:1 Sparse-MQA over shared 512-wide latent ([K_256 | V_256])
// and DSA Top-2048 Lightning Indexer with 16-token envelope pruning:
//   - FP8 E4M3 (640 B/tok) & K8V4 (INT8 K + 4-bit V) KV cache unpackers
//   - 64-row chunked online softmax + split-K sink merge
//   - simdgroup_matrix<float, 8, 8> / simdgroup_half8x8 MQA projection over 16 Q heads
//   - DSA Lightning Indexer (4 index heads x 128 dim) + 16-token block envelope pruning
// =============================================================================
#include <metal_stdlib>
#include <metal_simdgroup_matrix>

using namespace metal;

#ifndef NEMOCHONK_CORE_MSL_DEFINED
inline float nc_sigmoid(float x) { return 1.0f / (1.0f + exp(-x)); }
inline float nc_tg_sum(float v, threadgroup float* sm, uint tid, uint nthreads) {
    v = simd_sum(v);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if ((tid & 31u) == 0u) sm[tid >> 5] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float acc = 0.0f;
    const uint nw = (nthreads + 31u) >> 5;
    for (uint i = 0; i < nw; ++i) acc += sm[i];
    return acc;
}
inline float nc_tg_max(float v, threadgroup float* sm, uint tid, uint nthreads) {
    v = simd_max(v);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if ((tid & 31u) == 0u) sm[tid >> 5] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float acc = -FLT_MAX;
    const uint nw = (nthreads + 31u) >> 5;
    for (uint i = 0; i < nw; ++i) acc = max(acc, sm[i]);
    return acc;
}
#endif

// IEEE/OCP FP8 E4M3 (bias=7, no inf, 0x7F/0xFF=NaN) -> float32
inline float nc_fp8_e4m3_to_f32(uchar b) {
    const uint s = uint(b & 0x80u) << 24;
    const uint e = (b >> 3) & 0xFu;
    const uint m = b & 0x7u;
    if (e == 0u) {
        if (m == 0u) return as_type<float>(s);
        // subnormal: 2^-6 * (m / 8) = m * 2^-9
        return as_type<float>(s) >= 0.0f ? (float(m) * (1.0f / 512.0f)) : -(float(m) * (1.0f / 512.0f));
    }
    if (e == 15u && m == 7u) return 0.0f; // NaN fallback to 0 in softmax-safe load
    const uint f32_exp = (e + (127u - 7u)) << 23;
    const uint f32_mant = m << 20;
    return as_type<float>(s | f32_exp | f32_mant);
}

// K8V4 Paged unpack:
//   K: 256 x int8 (1 byte/dim) * k_scale (per-32-elem float or fp16)
//   V: 256 x 4-bit signed ([-8..7] in 128 B) * v_scale (8 x fp16 per-32-elem)
inline float nc_load_kv_k(device const uchar* kv_row, int d, int kv_fmt, float k_scale) {
    if (kv_fmt == 0) { // FP8_E4M3: [K_256 FP8 | V_256 FP8 | IK_128 FP8]
        return nc_fp8_e4m3_to_f32(kv_row[d]);
    }
    if (kv_fmt == 1) { // K8V4_Paged: [K_256 int8 | V_128 nib | scales_32 | IK_128]
        return float(as_type<char>(kv_row[d])) * k_scale;
    }
    // BF16_Exact
    device const ushort* bp = (device const ushort*)kv_row;
    return as_type<float>(uint(bp[d]) << 16);
}

inline float nc_load_kv_v(device const uchar* kv_row, int d, int kv_fmt, float v_scale) {
    if (kv_fmt == 0) { // FP8_E4M3
        return nc_fp8_e4m3_to_f32(kv_row[256 + d]);
    }
    if (kv_fmt == 1) { // K8V4_Paged
        const uchar packed = kv_row[256 + (d >> 1)];
        const int nib = int((packed >> (4 * (d & 1))) & 0xFu);
        return float(nib - 8) * v_scale;
    }
    // BF16_Exact
    device const ushort* bp = (device const ushort*)kv_row;
    return as_type<float>(uint(bp[256 + d]) << 16);
}

// -----------------------------------------------------------------------------
// 1. DSA Top-2048 Lightning Indexer with 16-token Envelope Pruning
//    Computes 16-token block min/max envelopes over 4 index heads (d_idx = 128),
//    prunes blocks below active threshold, scores surviving tokens, and selects
//    Top-K (up to 2048) sparse KV indices.
//    Grid: (num_blocks16, 1, 1), Threadgroup: (128, 1, 1)
// -----------------------------------------------------------------------------
kernel void dsa_lightning_indexer_prune(device const float* q_idx        [[buffer(0)]], // [4, 128]
                                        device const uchar* ik_cache     [[buffer(1)]], // [ctx_len, 128] FP8 index keys
                                        device const float* block_env_hi [[buffer(2)]], // [num_blocks16, 4, 128] max env
                                        device const float* block_env_lo [[buffer(3)]], // [num_blocks16, 4, 128] min env
                                        device float* token_scores       [[buffer(4)]], // [ctx_len]
                                        device int* active_blocks        [[buffer(5)]], // [num_blocks16]
                                        device atomic_uint* active_count [[buffer(6)]],
                                        constant float& prune_tau        [[buffer(7)]],
                                        constant int& ctx_len            [[buffer(8)]],
                                        constant int& idx_heads          [[buffer(9)]], // 4
                                        constant int& idx_dim            [[buffer(10)]], // 128
                                        uint gid                         [[threadgroup_position_in_grid]],
                                        uint tid                         [[thread_index_in_threadgroup]]) {
    const int blk = int(gid);
    const int tok0 = blk * 16;
    if (tok0 >= ctx_len) return;

    // Step 1: 16-token block envelope upper bound using simd_sum
    threadgroup float sm_sg[4];
    float env_ub = 0.0f;
    for (int h = 0; h < idx_heads; ++h) {
        const float qv = q_idx[h * idx_dim + int(tid)];
        const ulong off = (ulong(blk) * idx_heads + h) * idx_dim + int(tid);
        const float bound = (qv >= 0.0f) ? (qv * block_env_hi[off]) : (qv * block_env_lo[off]);
        env_ub += bound;
    }
    env_ub = nc_tg_sum(env_ub, sm_sg, tid, 128u);

    // If block envelope upper bound fails pruning threshold, mark all 16 tokens -INFINITY
    const int tok_end = min(ctx_len, tok0 + 16);
    if (env_ub < prune_tau) {
        if (int(tid) < (tok_end - tok0)) {
            token_scores[tok0 + int(tid)] = -INFINITY;
        }
        return;
    }

    if (tid == 0u) {
        const uint slot = atomic_fetch_add_explicit(active_count, 1u, memory_order_relaxed);
        active_blocks[slot] = blk;
    }

    // Step 2: Score the 16 tokens in this surviving block (8 threads per token or sequential loop)
    threadgroup float s_q[4 * 128];
    for (int h = 0; h < idx_heads; ++h) {
        s_q[h * idx_dim + int(tid)] = q_idx[h * idx_dim + int(tid)];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int t = tok0; t < tok_end; ++t) {
        float acc = 0.0f;
        device const uchar* ik = ik_cache + ulong(t) * idx_dim;
        const float key_d = nc_fp8_e4m3_to_f32(ik[tid]);
        for (int h = 0; h < idx_heads; ++h) {
            // Indexer ReLU activation over head dot product
            acc += s_q[h * idx_dim + int(tid)] * key_d;
        }
        const float s = nc_tg_sum(acc, sm_sg, tid, 128u);
        if (tid == 0u) token_scores[t] = max(0.0f, s);
    }
}

// -----------------------------------------------------------------------------
// 2. Zero-RoPE 16:1 Sparse-MQA over Shared 512-Wide Latent ([K_256 | V_256])
//    64-row chunked online softmax + sink merge.
//    Each threadgroup evaluates one 64-row sparse chunk for all 16 Q heads (16:1 MQA),
//    packing 16 heads x 256 V-dim via simdgroup_matrix<float, 8, 8>.
//    Grid: (N, num_chunks64, 1), Threadgroup: (256, 1, 1) (8 simdgroups)
// -----------------------------------------------------------------------------
kernel void dsa_sparse_mqa_chunk64(device const float* Q          [[buffer(0)]], // [N, 16, 256] (Zero-RoPE)
                                   device const uchar* kv_cache   [[buffer(1)]], // [max_ctx, row_stride]
                                   device const int* topk_indices [[buffer(2)]], // [N, k_sel]
                                   device const float* attn_sinks [[buffer(3)]], // [16] learnable attention sink logits
                                   device float* part_o           [[buffer(4)]], // [N, num_chunks, 16, 256]
                                   device float* part_ml          [[buffer(5)]], // [N, num_chunks, 16, 2]
                                   constant int& N                [[buffer(6)]],
                                   constant int& k_sel            [[buffer(7)]], // <= 2048
                                   constant int& row_stride       [[buffer(8)]], // 640 (FP8) / 544 (K8V4) / 1152 (BF16)
                                   constant int& kv_fmt           [[buffer(9)]], // 0=FP8, 1=K8V4, 2=BF16
                                   constant float& attn_scale     [[buffer(10)]],
                                   constant int& num_chunks       [[buffer(11)]],
                                   uint2 gid                      [[threadgroup_position_in_grid]],
                                   uint tid                       [[thread_index_in_threadgroup]],
                                   uint sg                        [[simdgroup_index_in_threadgroup]],
                                   uint lane                      [[thread_index_in_simdgroup]]) {
    const int tok = int(gid.x);
    const int ch  = int(gid.y);
    if (tok >= N || ch >= num_chunks) return;

    const int k_start = ch * 64;
    const int k_end   = min(k_sel, k_start + 64);
    const int n_rows  = k_end - k_start;
    if (n_rows <= 0) return;

    // Shared memory for 16 Q heads [16, 256], K/V chunk [64, 256], and score tile [16, 64]
    threadgroup float sQ[16 * 256];
    threadgroup float sK[64 * 256]; // reused for V after QK^T!
    threadgroup float sS[16 * 64];
    threadgroup float sP[16 * 64];
    threadgroup float sM[16];
    threadgroup float sL[16];

    // Load 16 Q heads (Zero-RoPE, 256 dims)
    device const float* q_tok = Q + ulong(tok) * 16u * 256u;
    for (uint i = tid; i < 16u * 256u; i += 256u) {
        sQ[i] = q_tok[i];
    }

    // Load up to 64 sparse K_256 rows into sK
    for (int r = int(sg); r < n_rows; r += 8) {
        const int kv_idx = topk_indices[ulong(tok) * k_sel + (k_start + r)];
        device const uchar* row_ptr = kv_cache + ulong(kv_idx) * row_stride;
        const float k_scale = (kv_fmt == 1)
            ? float(as_type<half>(((device const ushort*)(row_ptr + 384))[lane >> 2]))
            : 1.0f;
        for (int d = int(lane); d < 256; d += 32) {
            sK[r * 256 + d] = nc_load_kv_k(row_ptr, d, kv_fmt, k_scale);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 16 heads x 64 keys via simdgroup_matrix<float, 8, 8> (8 simdgroups -> each handles 2x2=4 tiles or 1x8 tiles)
    // SG `sg` (0..7) computes [16, 8] columns (keys sg*8 .. sg*8+7) across 2 vertical 8-head blocks
    {
        const int key_col = int(sg) * 8;
        simdgroup_matrix<float, 8, 8> acc_top = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<float, 8, 8> acc_bot = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        for (int d = 0; d < 256; d += 8) {
            simdgroup_matrix<float, 8, 8> q0, q1, kt;
            simdgroup_load(q0, &sQ[0 * 256 + d], 256);
            simdgroup_load(q1, &sQ[8 * 256 + d], 256);
            simdgroup_load(kt, &sK[key_col * 256 + d], 256, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc_top, q0, kt, acc_top);
            simdgroup_multiply_accumulate(acc_bot, q1, kt, acc_bot);
        }
        simdgroup_store(acc_top, &sS[0 * 64 + key_col], 64);
        simdgroup_store(acc_bot, &sS[8 * 64 + key_col], 64);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Online softmax per head (16 heads, 16 threads per head across 256 threads)
    {
        const int h = int(tid >> 4);       // 0..15
        const int sub = int(tid & 15u);    // 0..15 (4 keys per thread)
        float sv[4];
        float m_local = -FLT_MAX;
        // Include attention sink on chunk 0
        if (ch == 0 && sub == 0 && attn_sinks != nullptr) {
            m_local = attn_sinks[h];
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int c = sub * 4 + j;
            sv[j] = (c < n_rows) ? (sS[h * 64 + c] * attn_scale) : -INFINITY;
            m_local = max(m_local, sv[j]);
        }
        // 16-lane sub-group max inside the 32-lane simdgroup
        m_local = max(m_local, simd_shuffle_xor(m_local, ushort(8)));
        m_local = max(m_local, simd_shuffle_xor(m_local, ushort(4)));
        m_local = max(m_local, simd_shuffle_xor(m_local, ushort(2)));
        m_local = max(m_local, simd_shuffle_xor(m_local, ushort(1)));

        float p_sum = (ch == 0 && sub == 0 && attn_sinks != nullptr) ? exp(attn_sinks[h] - m_local) : 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int c = sub * 4 + j;
            const float p = (c < n_rows) ? exp(sv[j] - m_local) : 0.0f;
            sP[h * 64 + c] = p;
            p_sum += p;
        }
        p_sum += simd_shuffle_xor(p_sum, ushort(8));
        p_sum += simd_shuffle_xor(p_sum, ushort(4));
        p_sum += simd_shuffle_xor(p_sum, ushort(2));
        p_sum += simd_shuffle_xor(p_sum, ushort(1));

        if (sub == 0) {
            sM[h] = m_local;
            sL[h] = p_sum;
        }
    }

    // Load 64 sparse V_256 rows into sK (reusing sK buffer)
    for (int r = int(sg); r < n_rows; r += 8) {
        const int kv_idx = topk_indices[ulong(tok) * k_sel + (k_start + r)];
        device const uchar* row_ptr = kv_cache + ulong(kv_idx) * row_stride;
        const float v_scale = (kv_fmt == 1)
            ? float(as_type<half>(((device const ushort*)(row_ptr + 400))[lane >> 2]))
            : 1.0f;
        for (int d = int(lane); d < 256; d += 32) {
            sK[r * 256 + d] = nc_load_kv_v(row_ptr, d, kv_fmt, v_scale);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // P [16, 64] x V [64, 256] -> part_o [16, 256] via simdgroup_matrix<float, 8, 8>
    // Each of 8 simdgroups handles 32 output columns (4 tiles of 8 cols) across 2 vertical 8-head blocks
    device float* po = part_o + (ulong(tok) * num_chunks + ch) * 16u * 256u;
    const int d_base = int(sg) * 32;
    for (int sub_d = 0; sub_d < 4; ++sub_d) {
        const int d_col = d_base + sub_d * 8;
        simdgroup_matrix<float, 8, 8> out0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<float, 8, 8> out1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        for (int r0 = 0; r0 < n_rows; r0 += 8) {
            simdgroup_matrix<float, 8, 8> p0, p1, vf;
            simdgroup_load(p0, &sP[0 * 64 + r0], 64);
            simdgroup_load(p1, &sP[8 * 64 + r0], 64);
            simdgroup_load(vf, &sK[r0 * 256 + d_col], 256);
            simdgroup_multiply_accumulate(out0, p0, vf, out0);
            simdgroup_multiply_accumulate(out1, p1, vf, out1);
        }
        simdgroup_store(out0, po + 0 * 256 + d_col, 256);
        simdgroup_store(out1, po + 8 * 256 + d_col, 256);
    }

    if (tid < 16u) {
        device float* ml = part_ml + ((ulong(tok) * num_chunks + ch) * 16u + tid) * 2u;
        ml[0] = sM[tid];
        ml[1] = sL[tid];
    }
}

// -----------------------------------------------------------------------------
// 3. Split-K Sink Merge across 64-row chunks
//    Grid: (N, 16, 1), Threadgroup: (256, 1, 1) (1 thread per output dim d = 0..255)
// -----------------------------------------------------------------------------
kernel void dsa_sparse_mqa_sink_merge(device const float* part_o  [[buffer(0)]], // [N, num_chunks, 16, 256]
                                      device const float* part_ml [[buffer(1)]], // [N, num_chunks, 16, 2]
                                      device float* out_ctx       [[buffer(2)]], // [N, 16, 256]
                                      constant int& num_chunks    [[buffer(3)]],
                                      uint2 gid                   [[threadgroup_position_in_grid]],
                                      uint tid                    [[thread_index_in_threadgroup]]) {
    const int tok = int(gid.x);
    const int h   = int(gid.y);
    const int d   = int(tid);

    float m_tot = -FLT_MAX;
    for (int ch = 0; ch < num_chunks; ++ch) {
        const float m_ch = part_ml[((ulong(tok) * num_chunks + ch) * 16u + h) * 2u];
        m_tot = max(m_tot, m_ch);
    }

    float l_tot = 0.0f;
    float o_acc = 0.0f;
    for (int ch = 0; ch < num_chunks; ++ch) {
        const ulong ml_idx = ((ulong(tok) * num_chunks + ch) * 16u + h) * 2u;
        const float m_ch = part_ml[ml_idx + 0u];
        const float l_ch = part_ml[ml_idx + 1u];
        const float w = exp(m_ch - m_tot);
        l_tot += l_ch * w;
        o_acc += part_o[((ulong(tok) * num_chunks + ch) * 16u + h) * 256u + d] * w;
    }

    out_ctx[(ulong(tok) * 16u + h) * 256u + d] = (l_tot > 0.0f) ? (o_acc / l_tot) : 0.0f;
}
