// =============================================================================
// engine/src/nemochonk/sycl/nemochonk_sy_k_dsa.cpp
//
// Zero-RoPE 16:1 512-Latent Sparse-MQA + DSA Top-2048 Lightning Indexer (SG16):
//   - 2 x `8x16` XMX tiles fill all 16 Q heads at 100% utilization even at M=1
//   - 64-row chunked online softmax + attention sink merge
//   - FP8 E4M3 & K8V4 Paged KV unpack
//   - DSA Top-2048 Lightning Indexer with 16-token envelope pruning
// =============================================================================

#include "nemochonk_sy.hpp"

#if __has_include(<sycl/ext/oneapi/matrix/matrix.hpp>)
#include <sycl/ext/oneapi/matrix/matrix.hpp>
#define NC_DSA_HAVE_JM 1
#else
#define NC_DSA_HAVE_JM 0
#endif

#if NC_DSA_HAVE_JM && defined(__SYCL_DEVICE_ONLY__)
#if (defined(__SYCL_TARGET_INTEL_GPU_BMG_G21__) && __SYCL_TARGET_INTEL_GPU_BMG_G21__ == 1) || \
    (defined(__SYCL_TARGET_INTEL_GPU_BMG_G31__) && __SYCL_TARGET_INTEL_GPU_BMG_G31__ == 1) || \
    (defined(__SYCL_TARGET_INTEL_GPU_LNL_M__)   && __SYCL_TARGET_INTEL_GPU_LNL_M__ == 1)   || \
    (defined(__SYCL_TARGET_INTEL_GPU_PTL_H__)   && __SYCL_TARGET_INTEL_GPU_PTL_H__ == 1)   || \
    (defined(__SYCL_TARGET_INTEL_GPU_PTL_U__)   && __SYCL_TARGET_INTEL_GPU_PTL_U__ == 1)   || \
    (defined(__SYCL_TARGET_INTEL_GPU_PVC__)     && __SYCL_TARGET_INTEL_GPU_PVC__ == 1)
#define NC_DSA_PASS_JM16 1
#endif
#endif
#ifndef NC_DSA_PASS_JM16
#define NC_DSA_PASS_JM16 0
#endif

namespace strata::nemochonk::sy {
namespace {

inline float fp8_e4m3_to_f32(uint8_t b) {
    const uint32_t s = static_cast<uint32_t>(b & 0x80u) << 24;
    const uint32_t e = (b >> 3) & 0xFu;
    const uint32_t m = b & 0x7u;
    if (e == 0u) {
        if (m == 0u) return sycl::bit_cast<float>(s);
        const float mag = static_cast<float>(m) * (1.0f / 512.0f);
        return (s != 0u) ? -mag : mag;
    }
    if (e == 15u && m == 7u) return 0.0f;
    return sycl::bit_cast<float>(s | ((e + (127u - 7u)) << 23) | (m << 20));
}

inline float load_kv_k(const uint8_t* kv_row, int d, int kv_fmt, float k_scale) {
    if (kv_fmt == 0) return fp8_e4m3_to_f32(kv_row[d]);
    if (kv_fmt == 1) return static_cast<float>(static_cast<int8_t>(kv_row[d])) * k_scale;
    return sycl::bit_cast<float>(static_cast<uint32_t>(reinterpret_cast<const uint16_t*>(kv_row)[d]) << 16);
}

inline float load_kv_v(const uint8_t* kv_row, int d, int kv_fmt, float v_scale) {
    if (kv_fmt == 0) return fp8_e4m3_to_f32(kv_row[256 + d]);
    if (kv_fmt == 1) {
        const uint8_t p = kv_row[256 + (d >> 1)];
        const int nib = static_cast<int>((p >> (4 * (d & 1))) & 0xFu);
        return static_cast<float>(nib - 8) * v_scale;
    }
    return sycl::bit_cast<float>(static_cast<uint32_t>(reinterpret_cast<const uint16_t*>(kv_row)[256 + d]) << 16);
}

} // namespace

void sy_dsa_lightning_indexer_prune(const float* q_idx, const uint8_t* ik_cache,
                                    const float* block_env_hi, const float* block_env_lo,
                                    float* token_scores, int* active_blocks, uint32_t* active_count,
                                    float prune_tau, int ctx_len, int idx_heads, int idx_dim,
                                    cudaStream_t s) {
    const int num_blocks = (ctx_len + 15) / 16;
    constexpr int kThreads = 128; // 8 x SG16
    constexpr int kNumSg = kThreads / kSg;
    launch_sg16(s, num_blocks, kThreads, (kNumSg + 4 * 128) * sizeof(float), [=](Blk b, char* smemp) {
        float* sm = reinterpret_cast<float*>(smemp);
        float* sq = sm + kNumSg;
        const int blk = b.bid();
        const int tok0 = blk * 16;
        if (tok0 >= ctx_len) return;
        const int tid = b.tid();

        float env_ub = 0.0f;
        for (int h = 0; h < idx_heads; ++h) {
            const float qv = q_idx[h * idx_dim + tid];
            if (blk == 0) sq[h * idx_dim + tid] = qv;
            const size_t off = (static_cast<size_t>(blk) * idx_heads + h) * idx_dim + tid;
            env_ub += (qv >= 0.0f) ? (qv * block_env_hi[off]) : (qv * block_env_lo[off]);
        }
        const float part = b.sg_sum(env_ub);
        if (b.lane() == 0) sm[b.sg_id()] = part;
        b.sync();
        float tot_ub = 0.0f;
        for (int i = 0; i < kNumSg; ++i) tot_ub += sm[i];

        const int tok_end = sycl::min(ctx_len, tok0 + 16);
        if (tot_ub < prune_tau) {
            if (tid < (tok_end - tok0)) token_scores[tok0 + tid] = -INFINITY;
            return;
        }

        if (tid == 0) {
            sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed,
                             sycl::memory_scope::device,
                             sycl::access::address_space::global_space> cnt(*active_count);
            const uint32_t slot = cnt.fetch_add(1u);
            active_blocks[slot] = blk;
        }

        for (int h = 0; h < idx_heads; ++h) sq[h * idx_dim + tid] = q_idx[h * idx_dim + tid];
        b.sync();

        for (int t = tok0; t < tok_end; ++t) {
            const float kd = fp8_e4m3_to_f32(ik_cache[static_cast<size_t>(t) * idx_dim + tid]);
            float acc = 0.0f;
            for (int h = 0; h < idx_heads; ++h) acc += sq[h * idx_dim + tid] * kd;
            const float p = b.sg_sum(acc);
            if (b.lane() == 0) sm[b.sg_id()] = p;
            b.sync();
            if (tid == 0) {
                float s_tot = 0.0f;
                for (int i = 0; i < kNumSg; ++i) s_tot += sm[i];
                token_scores[t] = sycl::fmax(0.0f, s_tot);
            }
            b.sync();
        }
    });
}

void sy_dsa_sparse_mqa_forward(const float* Q, const uint8_t* kv_cache, const int* topk_indices,
                               const float* attn_sinks, float* part_o, float* part_ml,
                               float* out_ctx, int N, int k_sel, int row_stride, int kv_fmt,
                               float attn_scale, cudaStream_t s) {
    const int num_chunks = (k_sel + 63) / 64;
    // 4 SG16 sub-groups (64 work-items): each SG16 handles 16 keys of the 64-row chunk
    // using 2 x `8x16` XMX tiles across all 16 Q heads (100% XMX utilization even at M=1!)
    constexpr size_t kChunkSmemBytes =
        (16 * 256 * sizeof(sycl::half)) + // sQh [16, 256]
        (64 * 256 * sizeof(sycl::half)) + // sKh [64, 256] (reused as V)
        (16 * 64 * sizeof(float)) +       // sS [16, 64]
        (16 * 64 * sizeof(sycl::half)) +  // sPh [16, 64]
        (32 * sizeof(float));             // sM[16], sL[16]

    launch_sg16(s, N * num_chunks, 64, kChunkSmemBytes, [=](Blk b, char* smemp) {
        sycl::half* sQh = reinterpret_cast<sycl::half*>(smemp);
        sycl::half* sKh = sQh + 16 * 256;
        float* sS = reinterpret_cast<float*>(sKh + 64 * 256);
        sycl::half* sPh = reinterpret_cast<sycl::half*>(sS + 16 * 64);
        float* sM = reinterpret_cast<float*>(sPh + 16 * 64);
        float* sL = sM + 16;

        const int tok = b.bid() / num_chunks;
        const int ch = b.bid() % num_chunks;
        const int k_start = ch * 64;
        const int n_rows = sycl::min(64, k_sel - k_start);
        if (n_rows <= 0) return;

        const int tid = b.tid();
        const int sg_i = b.sg_id();  // 0..3
        const int lane = b.lane();   // 0..15
        auto sub_group = b.it.get_sub_group();

        const float* q_tok = Q + static_cast<size_t>(tok) * 16 * 256;
        for (int i = tid; i < 16 * 256; i += 64) {
            sQh[i] = static_cast<sycl::half>(q_tok[i]);
        }
        for (int r = sg_i; r < n_rows; r += 4) {
            const int kv_idx = topk_indices[static_cast<size_t>(tok) * k_sel + k_start + r];
            const uint8_t* rp = kv_cache + static_cast<size_t>(kv_idx) * row_stride;
            const float k_sc = (kv_fmt == 1)
                ? h2f(reinterpret_cast<const uint16_t*>(rp + 384)[lane >> 1])
                : 1.0f;
            for (int d = lane; d < 256; d += 16) {
                sKh[r * 256 + d] = static_cast<sycl::half>(load_kv_k(rp, d, kv_fmt, k_sc));
            }
        }
        b.sync();

        // Q[16, 256] x K[64, 256]^T -> S[16, 64] via 2 x `8x16` XMX tiles per SG16
        const int key0 = sg_i * 16;
        if (key0 < n_rows) {
#if NC_DSA_PASS_JM16
            namespace jmx = sycl::ext::oneapi::experimental::matrix;
            jmx::joint_matrix<decltype(sub_group), float, jmx::use::accumulator, 8, 16> c0, c1;
            jmx::joint_matrix_fill(sub_group, c0, 0.0f);
            jmx::joint_matrix_fill(sub_group, c1, 0.0f);
            for (int d = 0; d < 256; d += 16) {
                jmx::joint_matrix<decltype(sub_group), sycl::half, jmx::use::a, 8, 16, jmx::layout::row_major> qa0, qa1;
                jmx::joint_matrix<decltype(sub_group), sycl::half, jmx::use::b, 16, 16, jmx::layout::col_major> kb;
                jmx::joint_matrix_load(sub_group, qa0,
                    sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::no>(sQh + 0 * 256 + d), 256);
                jmx::joint_matrix_load(sub_group, qa1,
                    sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::no>(sQh + 8 * 256 + d), 256);
                jmx::joint_matrix_load(sub_group, kb,
                    sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::no>(sKh + key0 * 256 + d), 256);
                jmx::joint_matrix_mad(sub_group, c0, qa0, kb, c0);
                jmx::joint_matrix_mad(sub_group, c1, qa1, kb, c1);
            }
            jmx::joint_matrix_store(sub_group, c0,
                sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::no>(sS + 0 * 64 + key0),
                64, jmx::layout::row_major);
            jmx::joint_matrix_store(sub_group, c1,
                sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::no>(sS + 8 * 64 + key0),
                64, jmx::layout::row_major);
#else
            // 2 tiles of 8 Q heads x 16 keys (lane = key 0..15)
            const int k_row = key0 + lane;
            for (int h = 0; h < 16; ++h) {
                float acc = 0.0f;
                if (k_row < n_rows) {
                    for (int d = 0; d < 256; ++d) {
                        acc += static_cast<float>(sQh[h * 256 + d]) * static_cast<float>(sKh[k_row * 256 + d]);
                    }
                }
                sS[h * 64 + k_row] = acc;
            }
#endif
        }
        b.sync();

        // Online softmax per head (4 SG16 -> 4 heads per pass across 16 heads)
        for (int h = sg_i; h < 16; h += 4) {
            float m_loc = (ch == 0 && lane == 0 && attn_sinks) ? attn_sinks[h] : -1e30f;
            float sv[4];
            for (int j = 0; j < 4; ++j) {
                const int c = lane + j * 16;
                sv[j] = (c < n_rows) ? (sS[h * 64 + c] * attn_scale) : -INFINITY;
                m_loc = sycl::fmax(m_loc, sv[j]);
            }
            const float m_max = b.sg_max(m_loc);
            float p_sum = (ch == 0 && lane == 0 && attn_sinks) ? sycl::exp(attn_sinks[h] - m_max) : 0.0f;
            for (int j = 0; j < 4; ++j) {
                const int c = lane + j * 16;
                const float p = (c < n_rows) ? sycl::exp(sv[j] - m_max) : 0.0f;
                sPh[h * 64 + c] = static_cast<sycl::half>(p);
                p_sum += p;
            }
            p_sum = b.sg_sum(p_sum);
            if (lane == 0) {
                sM[h] = m_max;
                sL[h] = p_sum;
            }
        }

        // Load V_256 into sKh
        for (int r = sg_i; r < n_rows; r += 4) {
            const int kv_idx = topk_indices[static_cast<size_t>(tok) * k_sel + k_start + r];
            const uint8_t* rp = kv_cache + static_cast<size_t>(kv_idx) * row_stride;
            const float v_sc = (kv_fmt == 1)
                ? h2f(reinterpret_cast<const uint16_t*>(rp + 400)[lane >> 1])
                : 1.0f;
            for (int d = lane; d < 256; d += 16) {
                sKh[r * 256 + d] = static_cast<sycl::half>(load_kv_v(rp, d, kv_fmt, v_sc));
            }
        }
        b.sync();

        // P[16, 64] x V[64, 256] -> part_o[16, 256] (4 SG16 x 64 columns)
        float* po = part_o + (static_cast<size_t>(tok) * num_chunks + ch) * 16 * 256;
        for (int d_base = sg_i * 16; d_base < 256; d_base += 64) {
            const int d = d_base + lane;
            for (int h = 0; h < 16; ++h) {
                float acc = 0.0f;
                for (int r = 0; r < n_rows; ++r) {
                    acc += static_cast<float>(sPh[h * 64 + r]) * static_cast<float>(sKh[r * 256 + d]);
                }
                po[h * 256 + d] = acc;
            }
        }
        if (tid < 16) {
            float* ml = part_ml + ((static_cast<size_t>(tok) * num_chunks + ch) * 16 + tid) * 2;
            ml[0] = sM[tid];
            ml[1] = sL[tid];
        }
    });

    // Split-K sink merge across chunks (16 SG16 sub-groups = 256 work-items)
    launch_sg16(s, N * 16, 256, 0, [=](Blk b, char*) {
        const int tok = b.bid() / 16;
        const int h = b.bid() % 16;
        const int d = b.tid();

        float m_tot = -1e30f;
        for (int ch = 0; ch < num_chunks; ++ch) {
            m_tot = sycl::fmax(m_tot, part_ml[((static_cast<size_t>(tok) * num_chunks + ch) * 16 + h) * 2]);
        }
        float l_tot = 0.0f, acc = 0.0f;
        for (int ch = 0; ch < num_chunks; ++ch) {
            const size_t ml_idx = ((static_cast<size_t>(tok) * num_chunks + ch) * 16 + h) * 2;
            const float w = sycl::exp(part_ml[ml_idx] - m_tot);
            l_tot += part_ml[ml_idx + 1] * w;
            acc += part_o[((static_cast<size_t>(tok) * num_chunks + ch) * 16 + h) * 256 + d] * w;
        }
        out_ctx[(static_cast<size_t>(tok) * 16 + h) * 256 + d] = (l_tot > 0.0f) ? (acc / l_tot) : 0.0f;
    });
}

} // namespace strata::nemochonk::sy
