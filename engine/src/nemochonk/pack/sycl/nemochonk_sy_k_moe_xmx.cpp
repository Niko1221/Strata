// =============================================================================
// engine/src/nemochonk/sycl/nemochonk_sy_k_moe_xmx.cpp
//
// Intel SYCL SG16 MoE & Quantized GEMM Kernels (Xe-HPG / Xe2 Battlemage / Xe3 UMA):
//   - 1-cycle Subgroup Register LUT for CODEC_MXFP4:
//       lane l in 0..15 holds `int8_t lut_val = kMxfp4DoubledInt8Lut[l]` in GRF
//       and decodes nibbles via `sycl::select_from_group(sg, lut_val, nib)` (0 SLM traffic)
//   - Feeds `sycl::ext::oneapi::experimental::matrix::joint_matrix<sg, int8_t, use::b, 32, 16, layout::ext_intel_packed>`
//     (`8x16x32` INT8 XMX: K=32 matches MXFP4 UE8M0 block-32 1-to-1!)
//   - S2_E8P (SLM e8p_lut[256][8]) .. S8_K (ld32_u16)
//   - Normalized Sigmoid Top-10 (routed_scale = 3.16f) router
//   - Clamped-ReLU^2 (clamp = 16.0f) + SG16 FWHT-128 + Unit-gain RMSNorm_1 ShortcutMoE
// =============================================================================

#include "nemochonk_sy.hpp"

#if __has_include(<sycl/ext/oneapi/matrix/matrix.hpp>)
#include <sycl/ext/oneapi/matrix/matrix.hpp>
#define NC_HAVE_XMX_JM 1
#else
#define NC_HAVE_XMX_JM 0
#endif

#if NC_HAVE_XMX_JM && defined(__SYCL_DEVICE_ONLY__)
#if (defined(__SYCL_TARGET_INTEL_GPU_BMG_G21__) && __SYCL_TARGET_INTEL_GPU_BMG_G21__ == 1) || \
    (defined(__SYCL_TARGET_INTEL_GPU_BMG_G31__) && __SYCL_TARGET_INTEL_GPU_BMG_G31__ == 1) || \
    (defined(__SYCL_TARGET_INTEL_GPU_LNL_M__)   && __SYCL_TARGET_INTEL_GPU_LNL_M__ == 1)   || \
    (defined(__SYCL_TARGET_INTEL_GPU_PTL_H__)   && __SYCL_TARGET_INTEL_GPU_PTL_H__ == 1)   || \
    (defined(__SYCL_TARGET_INTEL_GPU_PTL_U__)   && __SYCL_TARGET_INTEL_GPU_PTL_U__ == 1)   || \
    (defined(__SYCL_TARGET_INTEL_GPU_ACM_G10__) && __SYCL_TARGET_INTEL_GPU_ACM_G10__ == 1) || \
    (defined(__SYCL_TARGET_INTEL_GPU_ACM_G11__) && __SYCL_TARGET_INTEL_GPU_ACM_G11__ == 1) || \
    (defined(__SYCL_TARGET_INTEL_GPU_PVC__)     && __SYCL_TARGET_INTEL_GPU_PVC__ == 1)
#define NC_PASS_JM_SG16 1
#endif
#endif
#ifndef NC_PASS_JM_SG16
#define NC_PASS_JM_SG16 0
#endif

namespace strata::nemochonk::sy {
namespace {

constexpr float kFwht128Norm = 0.08838834764831845f;

// SG16 FWHT-128: 16 lanes x 8 elements = 128 elements
//   Stages 1..3: intra-lane 8-way radix-2 WHT
//   Stages 4..7: 4-step cross-lane permute_group_by_xor (masks 1, 2, 4, 8)
inline void fwht128_sg16(const Blk& b, float v[8]) {
    // Stage 1: pairs (0,1), (2,3), (4,5), (6,7)
    for (int i = 0; i < 8; i += 2) {
        const float u = v[i], w = v[i + 1];
        v[i] = u + w;
        v[i + 1] = u - w;
    }
    // Stage 2: stride 2
    for (int i = 0; i < 8; i += 4) {
        for (int j = 0; j < 2; ++j) {
            const float u = v[i + j], w = v[i + j + 2];
            v[i + j] = u + w;
            v[i + j + 2] = u - w;
        }
    }
    // Stage 3: stride 4
    for (int j = 0; j < 4; ++j) {
        const float u = v[j], w = v[j + 4];
        v[j] = u + w;
        v[j + 4] = u - w;
    }
    // Stages 4..7: cross-lane SG16 butterfly
    const int lane = b.lane();
    for (int mask = 1; mask <= 8; mask <<= 1) {
        const bool upper = (lane & mask) != 0;
        for (int i = 0; i < 8; ++i) {
            const float p = b.shfl_xor(v[i], mask);
            v[i] = upper ? (p - v[i]) : (v[i] + p);
        }
    }
    for (int i = 0; i < 8; ++i) v[i] *= kFwht128Norm;
}

template <int CODE>
inline void sy_sk_load8(const uint8_t* pl, int idx0, float q[8]) {
    if (CODE == 8) {
        const uint32_t w0 = ld32_u16(pl + idx0);
        const uint32_t w1 = ld32_u16(pl + idx0 + 4);
        for (int j = 0; j < 4; ++j) {
            q[j]     = static_cast<float>(static_cast<int8_t>((w0 >> (8 * j)) & 0xFFu));
            q[j + 4] = static_cast<float>(static_cast<int8_t>((w1 >> (8 * j)) & 0xFFu));
        }
        return;
    }
    if (CODE == 2 || CODE == 3) {
        const uint16_t u = *reinterpret_cast<const uint16_t*>(pl + (idx0 >> 2));
        for (int j = 0; j < 8; ++j) q[j] = static_cast<float>((u >> (2 * j)) & 3u);
        if (CODE == 3) {
            const uint32_t hb = pl[64 + (idx0 >> 3)];
            for (int j = 0; j < 8; ++j) q[j] += static_cast<float>(((hb >> j) & 1u) << 2);
        }
        const float half_v = (CODE == 2) ? 1.5f : 3.5f;
        for (int j = 0; j < 8; ++j) q[j] -= half_v;
        return;
    }
    const uint32_t w = ld32_u16(pl + (idx0 >> 1));
    for (int j = 0; j < 8; ++j) q[j] = static_cast<float>((w >> (4 * j)) & 0xFu);
    if (CODE == 5) {
        const uint32_t hb = pl[128 + (idx0 >> 3)];
        for (int j = 0; j < 8; ++j) q[j] += static_cast<float>(((hb >> j) & 1u) << 4);
    } else if (CODE == 6) {
        const uint16_t hh = *reinterpret_cast<const uint16_t*>(pl + 128 + (idx0 >> 2));
        for (int j = 0; j < 8; ++j) q[j] += static_cast<float>(((static_cast<uint32_t>(hh) >> (2 * j)) & 3u) << 4);
    }
    const float half_v = (CODE == 4) ? 7.5f : (CODE == 5) ? 15.5f : 31.5f;
    for (int j = 0; j < 8; ++j) q[j] -= half_v;
}

template <int CODE>
void launch_sk_gemv_impl(const uint8_t* W, const float* x, float* out,
                         int rows, int K, int N, bool accumulate, cudaStream_t s) {
    // 4 SG16 sub-groups (64 threads) per workgroup, 1 SG16 per output row
    const int gx = (rows + 3) / 4;
    launch_sg16(s, gx * N, 64, 0, [=](Blk b, char*) {
        const int row_blk = b.bid() % gx;
        const int tok = b.bid() / gx;
        const int row = row_blk * 4 + b.sg_id();
        if (row >= rows || tok >= N) return;

        const int lane = b.lane(); // 0..15
        const int nsb = K >> 8;
        constexpr int SBB = sk_sb_bytes(CODE);
        const uint8_t* rowp = W + static_cast<size_t>(row) * nsb * SBB;
        const float* xr = x + static_cast<size_t>(tok) * K;

        float acc = 0.0f;
        for (int sb = 0; sb < nsb; ++sb) {
            const uint8_t* blk = rowp + static_cast<size_t>(sb) * SBB;
            const float D = h2f(*reinterpret_cast<const uint16_t*>(blk));
            // 16 lanes cover 256 weights as two 128-weight passes (8 weights per lane per pass)
            for (int pass = 0; pass < 2; ++pass) {
                const int idx0 = pass * 128 + lane * 8;
                const int g = idx0 >> 6;
                const float eff = D * kDiv255.v[blk[2 + g]];
                float q[8];
                sy_sk_load8<CODE>(blk + 6, idx0, q);
                const float* xp = xr + sb * 256 + idx0;
                float s_dot = 0.0f;
                for (int j = 0; j < 8; ++j) s_dot += q[j] * xp[j];
                acc += eff * s_dot;
            }
        }
        acc = b.sg_sum(acc);
        if (lane == 0) {
            float& dst = out[static_cast<size_t>(tok) * rows + row];
            dst = accumulate ? (dst + acc) : acc;
        }
    });
}

} // namespace

// -----------------------------------------------------------------------------
// 1. CODEC_MXFP4 1-Cycle Subgroup Register LUT + 8x16x32 INT8 XMX GEMM
//    K = 32 matches MXFP4 UE8M0 block-32 1-to-1!
//    Each SG16 computes an [8 rows x 16 cols] output tile over M_rows=8 tokens x N_cols=16 weights.
// -----------------------------------------------------------------------------
void sy_mxfp4_xmx_gemm(const uint8_t* W_e2m1, const uint8_t* W_ue8m0, const float* x,
                       float* out, int rows, int K, int N, bool accumulate, cudaStream_t s) {
    // Workgroup: 4 SG16 sub-groups (64 threads) covering 16 weight cols x 8 tokens (or 64 weight cols)
    const int n_col_tiles = (rows + 15) / 16;
    const int m_tok_tiles = (N + 7) / 8;
    // SLM staging for quantized int8 activation A[8, 32] + VNNI-4 packed B[32, 16] + C[8, 16]
    constexpr size_t kSmemBytes = (8 * 32) + (32 * 16) + (8 * 16 * sizeof(int32_t)) + (8 * sizeof(float));

    launch_sg16(s, n_col_tiles * m_tok_tiles, 16, kSmemBytes, [=](Blk b, char* smemp) {
        auto sg = b.it.get_sub_group();
        const int lane = b.lane(); // 0..15

        // 1-cycle Subgroup Register LUT in GRF (0 SLM traffic for LUT!)
        const int8_t lut_val = kMxfp4DoubledInt8Lut[lane];

        const int c_tile = b.bid() % n_col_tiles;
        const int r_tile = b.bid() / n_col_tiles;
        const int col0 = c_tile * 16;
        const int tok0 = r_tile * 8;
        const int nblk32 = K >> 5;

        int8_t* sA = reinterpret_cast<int8_t*>(smemp);                  // [8, 32]
        int8_t* sB = sA + 256;                                          // [32, 16] VNNI-4 packed
        int32_t* sC = reinterpret_cast<int32_t*>(sB + 512);             // [8, 16]
        float* sActScale = reinterpret_cast<float*>(sC + 128);          // [8]

        float acc[8];
        for (int t = 0; t < 8; ++t) acc[t] = 0.0f;

        for (int kb = 0; kb < nblk32; ++kb) {
            // Quantize 8 tokens x 32 activations for this UE8M0 block-32 into int8 + per-token scale
            for (int t = 0; t < 8; ++t) {
                const int gt = tok0 + t;
                const float x0 = (gt < N) ? x[static_cast<size_t>(gt) * K + kb * 32 + lane * 2 + 0] : 0.0f;
                const float x1 = (gt < N) ? x[static_cast<size_t>(gt) * K + kb * 32 + lane * 2 + 1] : 0.0f;
                const float amax = b.sg_max(sycl::fmax(sycl::fabs(x0), sycl::fabs(x1)));
                const float asc = amax / 127.0f;
                const float inv = (asc > 0.0f) ? (1.0f / asc) : 0.0f;
                sA[t * 32 + lane * 2 + 0] = static_cast<int8_t>(sycl::clamp(sycl::rint(x0 * inv), -127.0f, 127.0f));
                sA[t * 32 + lane * 2 + 1] = static_cast<int8_t>(sycl::clamp(sycl::rint(x1 * inv), -127.0f, 127.0f));
                if (lane == 0) sActScale[t] = asc;
            }

            // Decode 16 weight rows x 32 weights using 1-cycle GRF select_from_group LUT (0 SLM LUT!)
            const int w_row = col0 + lane;
            const uint8_t* qp = (w_row < rows) ? (W_e2m1 + static_cast<size_t>(w_row) * (K >> 1) + kb * 16) : nullptr;
            const float w_scale = (w_row < rows) ? ue8m0_to_f32(W_ue8m0[static_cast<size_t>(w_row) * nblk32 + kb]) : 0.0f;

            // Each lane decodes its weight row's 16 bytes (32 nibbles) via select_from_group in GRF
            for (int byte_i = 0; byte_i < 16; ++byte_i) {
                const uint8_t packed = qp ? qp[byte_i] : 0u;
                const uint8_t nib0 = packed & 0x0Fu;
                const uint8_t nib1 = (packed >> 4) & 0x0Fu;
                const int8_t w0 = sycl::select_from_group(sg, lut_val, nib0);
                const int8_t w1 = sycl::select_from_group(sg, lut_val, nib1);
                // Store VNNI-4 packed for joint_matrix<sg, int8_t, use::b, 32, 16, layout::ext_intel_packed>
                // K=32 -> 8 groups of 4 K-elements per column `lane`
                const int k0 = byte_i * 2;
                const int k_blk4 = k0 >> 2;
                const int k_in4 = k0 & 3;
                sB[(k_blk4 * 16 + lane) * 4 + k_in4 + 0] = w0;
                sB[(k_blk4 * 16 + lane) * 4 + k_in4 + 1] = w1;
            }
            b.sg_sync();

#if NC_PASS_JM_SG16
            namespace jmx = sycl::ext::oneapi::experimental::matrix;
            jmx::joint_matrix<decltype(sg), int8_t, jmx::use::a, 8, 32, jmx::layout::row_major> matA;
            jmx::joint_matrix<decltype(sg), int8_t, jmx::use::b, 32, 16, jmx::layout::ext_intel_packed> matB;
            jmx::joint_matrix<decltype(sg), int32_t, jmx::use::accumulator, 8, 16> matC;
            jmx::joint_matrix_fill(sg, matC, int32_t(0));
            jmx::joint_matrix_load(
                sg, matA,
                sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::no>(sA),
                32);
            jmx::joint_matrix_load(
                sg, matB,
                sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::no>(sB),
                16);
            jmx::joint_matrix_mad(sg, matC, matA, matB, matC);
            jmx::joint_matrix_store(
                sg, matC,
                sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::no>(sC),
                16, jmx::layout::row_major);
#else
            // Portable spir64 fallback computing identical exact int32 dot over the same sA / sB VNNI layout
            for (int t = 0; t < 8; ++t) {
                int32_t isum = 0;
                for (int k4 = 0; k4 < 8; ++k4) {
                    const int k_base = k4 * 4;
                    const int b_off = (k4 * 16 + lane) * 4;
                    isum += static_cast<int32_t>(sA[t * 32 + k_base + 0]) * sB[b_off + 0]
                          + static_cast<int32_t>(sA[t * 32 + k_base + 1]) * sB[b_off + 1]
                          + static_cast<int32_t>(sA[t * 32 + k_base + 2]) * sB[b_off + 2]
                          + static_cast<int32_t>(sA[t * 32 + k_base + 3]) * sB[b_off + 3];
                }
                sC[t * 16 + lane] = isum;
            }
#endif
            b.sg_sync();

            // 0.5f compensates for doubled E2M1 integers in kMxfp4DoubledInt8Lut
            const float half_w_sc = 0.5f * w_scale;
            for (int t = 0; t < 8; ++t) {
                acc[t] += static_cast<float>(sC[t * 16 + lane]) * half_w_sc * sActScale[t];
            }
            b.sg_sync();
        }

        if (col0 + lane < rows) {
            const int grow = col0 + lane;
            for (int t = 0; t < 8; ++t) {
                const int gt = tok0 + t;
                if (gt < N) {
                    float& dst = out[static_cast<size_t>(gt) * rows + grow];
                    dst = accumulate ? (dst + acc[t]) : acc[t];
                }
            }
        }
    });
}

// -----------------------------------------------------------------------------
// 2. S2_E8P (code=7) + S3_K..S8_K GEMV Dispatch (SG16)
// -----------------------------------------------------------------------------
void sy_sk_gemv(int code, const uint8_t* W, const uint8_t* e8p_tbl, const float* x,
                float* out, int rows, int K, int N, bool accumulate, cudaStream_t s) {
    if (code == CODEC_MXFP4) {
        const uint8_t* W_e2m1 = W;
        const uint8_t* W_ue8m0 = W + (static_cast<size_t>(rows) * K) / 2;
        sy_mxfp4_xmx_gemm(W_e2m1, W_ue8m0, x, out, rows, K, N, accumulate, s);
        return;
    }
    if (code == CODEC_S2_E8P) {
        const int gx = (rows + 3) / 4;
        launch_sg16(s, gx * N, 64, 2048, [=](Blk b, char* smemp) {
            uint8_t* e8p_lut = reinterpret_cast<uint8_t*>(smemp);
            for (int i = b.tid(); i < 2048; i += 64) e8p_lut[i] = e8p_tbl[i];
            b.sync();

            const int row_blk = b.bid() % gx;
            const int tok = b.bid() / gx;
            const int row = row_blk * 4 + b.sg_id();
            if (row >= rows || tok >= N) return;

            const int lane = b.lane();
            const int nsb = K >> 8;
            const uint8_t* rowp = W + static_cast<size_t>(row) * nsb * 70u;
            const float* xr = x + static_cast<size_t>(tok) * K;
            float acc = 0.0f;

            for (int sb = 0; sb < nsb; ++sb) {
                const uint8_t* blk = rowp + static_cast<size_t>(sb) * 70u;
                const float D = h2f(*reinterpret_cast<const uint16_t*>(blk));
                for (int pass = 0; pass < 2; ++pass) {
                    const int idx0 = pass * 128 + lane * 8;
                    const int g = idx0 >> 6;
                    const float eff = D * kDiv255.v[blk[2 + g]];
                    const uint16_t cw = *reinterpret_cast<const uint16_t*>(blk + 6 + (idx0 >> 2));
                    const uint32_t cb = cw & 0xFFu;
                    const uint32_t signs = (cw >> 8) & 0xFFu;
                    const float* xp = xr + sb * 256 + idx0;
                    float s_dot = 0.0f;
                    for (int j = 0; j < 8; ++j) {
                        const float mag = static_cast<float>(e8p_lut[cb * 8 + j]) + 0.5f;
                        const float w = ((signs >> j) & 1u) ? -mag : mag;
                        s_dot += w * xp[j];
                    }
                    acc += eff * s_dot;
                }
            }
            acc = b.sg_sum(acc);
            if (lane == 0) {
                float& dst = out[static_cast<size_t>(tok) * rows + row];
                dst = accumulate ? (dst + acc) : acc;
            }
        });
        return;
    }
    switch (code) {
        case CODEC_S2_K: launch_sk_gemv_impl<2>(W, x, out, rows, K, N, accumulate, s); break;
        case CODEC_S3_K: launch_sk_gemv_impl<3>(W, x, out, rows, K, N, accumulate, s); break;
        case CODEC_S4_K: launch_sk_gemv_impl<4>(W, x, out, rows, K, N, accumulate, s); break;
        case CODEC_S5_K: launch_sk_gemv_impl<5>(W, x, out, rows, K, N, accumulate, s); break;
        case CODEC_S6_K: launch_sk_gemv_impl<6>(W, x, out, rows, K, N, accumulate, s); break;
        default:         launch_sk_gemv_impl<8>(W, x, out, rows, K, N, accumulate, s); break;
    }
}

// -----------------------------------------------------------------------------
// 3. Normalized Sigmoid Top-10 Router (routed_scale = 3.16f) (SG16)
// -----------------------------------------------------------------------------
void sy_moe_sigmoid_top10_route(const float* logits, const float* sel_bias, int* out_idx,
                                float* out_w, int N, int E, int top_k, float routed_scale,
                                cudaStream_t s) {
    const size_t smem = static_cast<size_t>(E * 2) * sizeof(float) + 64 * sizeof(int);
    launch_sg16(s, N, 64, smem, [=](Blk b, char* smemp) {
        float* s_sig = reinterpret_cast<float*>(smemp);
        float* s_sc = s_sig + E;
        int* s_chosen = reinterpret_cast<int*>(s_sc + E);
        const int tok = b.bid();
        const int tid = b.tid();
        const float* row = logits + static_cast<size_t>(tok) * E;

        for (int e = tid; e < E; e += 64) {
            const float sig = sigmoidf(row[e]);
            s_sig[e] = sig;
            s_sc[e] = sig + (sel_bias ? sel_bias[e] : 0.0f);
        }
        b.sync();

        if (tid == 0) {
            for (int k = 0; k < top_k; ++k) {
                float best_v = -1e30f;
                int best_i = 0;
                for (int e = 0; e < E; ++e) {
                    if (s_sc[e] > best_v) {
                        best_v = s_sc[e];
                        best_i = e;
                    }
                }
                s_chosen[k] = best_i;
                s_sc[best_i] = -1e30f;
            }
        }
        b.sync();

        if (tid < top_k) {
            float tot = 0.0f;
            for (int k = 0; k < top_k; ++k) tot += s_sig[s_chosen[k]];
            const int eid = s_chosen[tid];
            out_idx[static_cast<size_t>(tok) * top_k + tid] = eid;
            out_w[static_cast<size_t>(tok) * top_k + tid] = (s_sig[eid] / (tot + 1e-20f)) * routed_scale;
        }
    });
}

// -----------------------------------------------------------------------------
// 4. Clamped-ReLU^2 (clamp = 16.0f) + SG16 FWHT-128 (SG16)
// -----------------------------------------------------------------------------
void sy_moe_clamped_relu2_fwht128(const float* w1_out, float* act_out, int total_elems,
                                  int N, int D, float clamp_val, cudaStream_t s) {
    const int n_blk128 = (total_elems + 127) / 128;
    (void)N;
    (void)D;
    launch_sg16(s, n_blk128, 16, 0, [=](Blk b, char*) {
        const int blk = b.bid();
        const int lane = b.lane(); // 0..15, 8 elements per lane -> 128
        const int base = blk * 128 + lane * 8;
        float v[8];
        for (int i = 0; i < 8; ++i) {
            const int idx = base + i;
            if (idx < total_elems) {
                const float r = sycl::fmin(sycl::fmax(w1_out[idx], 0.0f), clamp_val);
                v[i] = r * r;
            } else {
                v[i] = 0.0f;
            }
        }
        fwht128_sg16(b, v);
        for (int i = 0; i < 8; ++i) {
            const int idx = base + i;
            if (idx < total_elems) act_out[idx] = v[i];
        }
    });
}

// -----------------------------------------------------------------------------
// 5. Unit-Gain RMSNorm_1 ShortcutMoE Combine (SG16)
// -----------------------------------------------------------------------------
void sy_moe_rmsnorm1_shortcut_combine(const float* routed_out, const float* route_w,
                                      const float* shared_out, float* y_out,
                                      int N, int D, int top_k, float eps, cudaStream_t s) {
    constexpr int kThreads = 256;
    constexpr int kNumSg = kThreads / kSg;
    launch_sg16(s, N, kThreads, (kNumSg + 16) * sizeof(float), [=](Blk b, char* smemp) {
        float* sm = reinterpret_cast<float*>(smemp);
        float* sw = sm + kNumSg;
        const int tok = b.bid();
        const int tid = b.tid();
        if (tid < top_k) sw[tid] = route_w[static_cast<size_t>(tok) * top_k + tid];
        b.sync();

        float ss = 0.0f;
        for (int d = tid; d < D; d += kThreads) {
            float acc = 0.0f;
            for (int k = 0; k < top_k; ++k) {
                acc += sw[k] * routed_out[(static_cast<size_t>(tok) * top_k + k) * D + d];
            }
            ss += acc * acc;
        }
        const float part = b.sg_sum(ss);
        if (b.lane() == 0) sm[b.sg_id()] = part;
        b.sync();
        float tot = 0.0f;
        for (int i = 0; i < kNumSg; ++i) tot += sm[i];
        const float inv_rms1 = sycl::rsqrt(tot / static_cast<float>(D) + eps);

        for (int d = tid; d < D; d += kThreads) {
            float acc = 0.0f;
            for (int k = 0; k < top_k; ++k) {
                acc += sw[k] * routed_out[(static_cast<size_t>(tok) * top_k + k) * D + d];
            }
            y_out[static_cast<size_t>(tok) * D + d] = (acc * inv_rms1) + shared_out[static_cast<size_t>(tok) * D + d];
        }
    });
}

} // namespace strata::nemochonk::sy
