// =============================================================================
// engine/src/nemochonk/nemochonk_tier1_accel.cu
//
// Tier 1 Kernel & Long-Context Accelerators Implementation:
//   1. `BucketedShortcutMoE`: CSR Token-Expert Histogram Bucketer & Fused
//      Tile-Batched `W1 -> Clamped-ReLU^2 -> FWHT-128 -> Q8_1 -> W2` Bridge
//   2. `TwoStageDsaIndexer`: Hierarchical Per-64-Token Bounding-Envelope
//      Two-Stage Lightning Indexer (`0` false negatives)
//   3. `BlackwellMxfp4BlockScaleGemm`: Blackwell (`sm_100/120/121`) Block-Scaled
//      `MXFP4 (E2M1+UE8M0) x MXFP8 (E4M3+UE8M0)` Prefill Kernel + Hopper
//      (`sm_90a`) TMA Ping-Pong Staging + `2 * E2M1` INT8 Isomorphism Fallback
// =============================================================================

#if __has_include("strata/nemochonk/nemochonk_tier1_accel.hpp")
#include "strata/nemochonk/nemochonk_tier1_accel.hpp"
#else
#include "../../include/strata/nemochonk/nemochonk_tier1_accel.hpp"
#endif

#include "nemochonk_cuda_stage.cuh"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <limits>
#include <queue>
#include <vector>

namespace strata::nemochonk {

// -----------------------------------------------------------------------------
// Real GPU Device Kernels (Blackwell mxf8f6f4, Hopper TMA Ping-Pong, DSA, MoE)
// -----------------------------------------------------------------------------
#if (defined(__CUDACC__) || defined(__HIPCC__)) && !defined(NEMOCHONK_SIM_GPU)
namespace dev {

__device__ __forceinline__ void tier1_fwht128_warp(float v[4], int lane) noexcept {
    constexpr float kInvSqrt128 = 0.08838834764831845f;
    const float a0 = v[0] + v[1], a1 = v[0] - v[1];
    const float a2 = v[2] + v[3], a3 = v[2] - v[3];
    v[0] = a0 + a2;
    v[1] = a1 + a3;
    v[2] = a0 - a2;
    v[3] = a1 - a3;
#pragma unroll
    for (int mask = 1; mask <= 16; mask <<= 1) {
        const bool upper = (lane & mask) != 0;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
#if defined(__HIP_DEVICE_COMPILE__)
            const float peer = __shfl_xor(v[i], mask);
#else
            const float peer = __shfl_xor_sync(0xFFFFFFFFu, v[i], mask);
#endif
            v[i] = upper ? (peer - v[i]) : (v[i] + peer);
        }
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) v[i] *= kInvSqrt128;
}

// Stage 1 page bound. Mirrors `TwoStageDsaIndexer::page_upper_bound` exactly (fp64
// accumulation, the same Stage-2 fp32 rounding slack, explicit round-to-nearest ops
// so no FMA contraction): `out_ub[p] + out_err[p]` is the same provable 0-false-negative
// bound the host computes, bit for bit.
__global__ void dsa_stage1_page_ub_kernel(
    const float* __restrict__ iq,
    const float* __restrict__ w_idx,
    const float* __restrict__ page_ik_min,
    const float* __restrict__ page_ik_max,
    float*       __restrict__ out_ub,
    float*       __restrict__ out_err,
    uint32_t num_pages,
    uint32_t idx_heads,
    uint32_t idx_dim
) {
    const uint32_t p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= num_pages) return;

    const float* __restrict__ mn = page_ik_min + static_cast<size_t>(p) * idx_dim;
    const float* __restrict__ mx = page_ik_max + static_cast<size_t>(p) * idx_dim;
    gpu::pdl_wait_primary();

    double ub_total    = 0.0;
    double abs_err_acc = 0.0;
    for (uint32_t h = 0u; h < idx_heads; ++h) {
        const float* __restrict__ qh = iq + static_cast<size_t>(h) * idx_dim;
        const float wh = (w_idx != nullptr) ? w_idx[h] : 1.0f;
        double dot_b = 0.0;
        double abs_b = 0.0;
        for (uint32_t d = 0u; d < idx_dim; ++d) {
            const double qv = static_cast<double>(qh[d]);
            const bool   use_max = (wh >= 0.0f) ? (qv >= 0.0) : (qv < 0.0);
            const double term = __dmul_rn(qv, static_cast<double>(use_max ? mx[d] : mn[d]));
            dot_b = __dadd_rn(dot_b, term);
            abs_b = __dadd_rn(abs_b, fabs(term));
        }
        const double head_ulp = __dadd_rn(__dmul_rn(abs_b, __dmul_rn(static_cast<double>(idx_dim), 1.5e-7)), 1e-7);
        const double relu_b   = fmax(0.0, __dadd_rn(dot_b, (wh >= 0.0f ? head_ulp : -head_ulp)));
        ub_total    = __dadd_rn(ub_total, __dmul_rn(static_cast<double>(wh), relu_b));
        abs_err_acc = __dadd_rn(abs_err_acc, __dmul_rn(fabs(static_cast<double>(wh)), head_ulp));
    }
    out_ub[p]  = static_cast<float>(ub_total);
    out_err[p] = static_cast<float>(__dadd_rn(abs_err_acc, 1e-6));
    gpu::pdl_trigger_dependents();
}

__global__ void dsa_stage2_exact_page_kernel(
    const float*    __restrict__ iq,
    const float*    __restrict__ w_idx,
    const float*    __restrict__ ik_storage,
    const uint32_t* __restrict__ surviving_pages,
    uint32_t num_surviving,
    uint32_t page_tokens,
    uint32_t visible_len,
    uint32_t idx_heads,
    uint32_t idx_dim,
    float*   __restrict__ out_scores
) {
    const uint32_t sp = blockIdx.x;
    if (sp >= num_surviving) return;
    const uint32_t p   = surviving_pages[sp];
    const uint32_t pos = p * page_tokens + threadIdx.x;
    if (threadIdx.x >= page_tokens || pos >= visible_len) return;

    // Same op order and rounding as `TwoStageDsaIndexer::exact_token_score` (explicit
    // round-to-nearest, no FMA contraction): device and host scores are bit-identical.
    const float* __restrict__ ik = ik_storage + static_cast<size_t>(pos) * idx_dim;
    float score = 0.0f;
    for (uint32_t h = 0u; h < idx_heads; ++h) {
        const float* __restrict__ qh = iq + static_cast<size_t>(h) * idx_dim;
        float dot = 0.0f;
        for (uint32_t d = 0u; d < idx_dim; ++d) {
            dot = __fadd_rn(dot, __fmul_rn(qh[d], ik[d]));
        }
        const float relu_d = (dot > 0.0f) ? dot : 0.0f;
        score = __fadd_rn(score, (w_idx != nullptr) ? __fmul_rn(w_idx[h], relu_d) : relu_d);
    }
    out_scores[static_cast<size_t>(sp) * page_tokens + threadIdx.x] = score;
}

// Blackwell (sm_100/120/121) native block-scaled MXFP4 (E2M1+UE8M0) x MXFP8 (E4M3+UE8M0)
// tile kernel with Hopper (sm_90a) TMA async-bulk 2-stage ping-pong shared-memory staging.
__global__ void blackwell_mxfp4_mxfp8_block_scale_gemm_kernel(
    const uint8_t* __restrict__ w_nibbles,
    const uint8_t* __restrict__ w_ue8m0,
    const uint8_t* __restrict__ a_e4m3,
    const uint8_t* __restrict__ a_ue8m0,
    float*         __restrict__ c_out,
    uint32_t M,
    uint32_t N,
    uint32_t K
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900) && !defined(__HIP_DEVICE_COMPILE__)
    // Hopper (sm_90a+) 2-stage ping-pong shared-memory staging buffers for [16, 64] A & [8, 64] W
    __shared__ alignas(128) uint8_t  smem_a[2][16u * 64u];
    __shared__ alignas(128) uint8_t  smem_w[2][8u * 32u];
    __shared__ alignas(16)  uint8_t  smem_sa[2][16u * 2u];
    __shared__ alignas(16)  uint8_t  smem_sw[2][8u * 2u];
#if defined(NEMOCHONK_ENABLE_PTX_TMA)
    __shared__ alignas(8)   uint64_t mbar[2];
#endif

    const uint32_t m_base = blockIdx.y * 16u;
    const uint32_t n_base = blockIdx.x * 8u;
    const uint32_t tid    = threadIdx.x;
    const uint32_t k_blk  = K / 32u;
    const uint32_t k_half = K / 2u;
    const uint32_t n_k64  = K / 64u;

#if defined(NEMOCHONK_ENABLE_PTX_TMA)
    if (tid == 0u) {
        for (int s = 0; s < 2; ++s) {
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(static_cast<uint32_t>(__cvta_generic_to_shared(&mbar[s]))));
        }
    }
    __syncthreads();
#endif

    auto stage_k64_async = [&](uint32_t k64_idx, uint32_t stage) noexcept {
        const uint32_t k0 = k64_idx * 64u;
        const uint32_t b0 = k64_idx * 2u;
#if defined(NEMOCHONK_ENABLE_PTX_TMA)
        if (tid == 0u && m_base + 16u <= M && n_base + 8u <= N) {
            const uint32_t mbar_s = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar[stage]));
            const uint32_t tx_bytes = 16u * 64u + 8u * 32u;
            asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(mbar_s), "r"(tx_bytes));
            for (uint32_t r = 0u; r < 16u; ++r) {
                const uint32_t dst_s = static_cast<uint32_t>(__cvta_generic_to_shared(&smem_a[stage][r * 64u]));
                const void* src_g = a_e4m3 + static_cast<size_t>(m_base + r) * K + k0;
                asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], 64, [%2];\n"
                             :: "r"(dst_s), "l"(src_g), "r"(mbar_s));
            }
            for (uint32_t r = 0u; r < 8u; ++r) {
                const uint32_t dst_s = static_cast<uint32_t>(__cvta_generic_to_shared(&smem_w[stage][r * 32u]));
                const void* src_g = w_nibbles + static_cast<size_t>(n_base + r) * k_half + (k0 / 2u);
                asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], 32, [%2];\n"
                             :: "r"(dst_s), "l"(src_g), "r"(mbar_s));
            }
        } else if (m_base + 16u > M || n_base + 8u > N) {
            for (uint32_t idx = tid; idx < 16u * 64u; idx += blockDim.x) {
                const uint32_t r = idx >> 6;
                const uint32_t c = idx & 63u;
                smem_a[stage][idx] = (m_base + r < M) ? a_e4m3[static_cast<size_t>(m_base + r) * K + k0 + c] : 0u;
            }
            for (uint32_t idx = tid; idx < 8u * 32u; idx += blockDim.x) {
                const uint32_t r = idx >> 5;
                const uint32_t c = idx & 31u;
                smem_w[stage][idx] = (n_base + r < N) ? w_nibbles[static_cast<size_t>(n_base + r) * k_half + (k0 / 2u) + c] : 0u;
            }
            if (tid == 0u) {
                const uint32_t mbar_s = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar[stage]));
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], 0;\n" :: "r"(mbar_s));
            }
        }
#else
        for (uint32_t idx = tid; idx < 16u * 64u; idx += blockDim.x) {
            const uint32_t r = idx >> 6;
            const uint32_t c = idx & 63u;
            smem_a[stage][idx] = (m_base + r < M) ? a_e4m3[static_cast<size_t>(m_base + r) * K + k0 + c] : 0u;
        }
        for (uint32_t idx = tid; idx < 8u * 32u; idx += blockDim.x) {
            const uint32_t r = idx >> 5;
            const uint32_t c = idx & 31u;
            smem_w[stage][idx] = (n_base + r < N) ? w_nibbles[static_cast<size_t>(n_base + r) * k_half + (k0 / 2u) + c] : 0u;
        }
#endif
        if (tid < 32u) {
            const uint32_t r = tid >> 1;
            const uint32_t s = tid & 1u;
            smem_sa[stage][tid] = (m_base + r < M) ? a_ue8m0[static_cast<size_t>(m_base + r) * k_blk + b0 + s] : 127u;
        }
        if (tid < 16u) {
            const uint32_t r = tid >> 1;
            const uint32_t s = tid & 1u;
            smem_sw[stage][tid] = (n_base + r < N) ? w_ue8m0[static_cast<size_t>(n_base + r) * k_blk + b0 + s] : 127u;
        }
    };

    if (n_k64 == 0u) return;
    uint32_t stage = 0u;
    stage_k64_async(0u, stage);
    __syncthreads();

    float acc[4]{0.0f, 0.0f, 0.0f, 0.0f};
    const uint32_t lane = tid & 31u;

    for (uint32_t k64 = 0u; k64 < n_k64; ++k64) {
#if defined(NEMOCHONK_ENABLE_PTX_TMA)
        if (tid == 0u) {
            const uint32_t mbar_s = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar[stage]));
            const uint32_t phase  = (k64 >> 1) & 1u;
            uint32_t done = 0u;
            while (!done) {
                asm volatile(
                    "{\n\t"
                    ".reg .pred p;\n\t"
                    "mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n\t"
                    "selp.u32 %0, 1, 0, p;\n\t"
                    "}\n"
                    : "=r"(done) : "r"(mbar_s), "r"(phase)
                );
            }
        }
        __syncthreads();
#endif
        if (k64 + 1u < n_k64) {
            stage_k64_async(k64 + 1u, stage ^ 1u);
        }
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000) && defined(NEMOCHONK_ENABLE_PTX_MXF4)
        // Blackwell sm_100/120/121 native mxf8f6f4 block-scale MMA m16n8k64 path
        if (tid < 32u) {
            uint32_t a_reg[4]{};
            uint32_t b_reg[2]{};
            const uint32_t group_id = lane >> 2;
            const uint32_t thr_in_grp = lane & 3u;
            for (int r = 0; r < 4; ++r) {
                const uint32_t row = group_id + ((r & 1) ? 8u : 0u);
                const uint32_t col = thr_in_grp * 4u + ((r & 2) ? 32u : 0u);
                uint32_t v = 0u;
                memcpy(&v, &smem_a[stage][row * 64u + col], 4u);
                a_reg[r] = v;
            }
            for (int r = 0; r < 2; ++r) {
                const uint32_t row = group_id;
                const uint32_t col = thr_in_grp * 4u + (r ? 16u : 0u);
                uint32_t v = 0u;
                memcpy(&v, &smem_w[stage][row * 32u + col], 4u);
                b_reg[r] = v;
            }
            const auto desc = arch::make_mxf4_scale_desc(
                smem_sa[stage][group_id * 2u], smem_sa[stage][group_id * 2u + 1u],
                smem_sw[stage][group_id * 2u], smem_sw[stage][group_id * 2u + 1u]
            );
            arch::mma_mxf8f6f4_m16n8k64_e4m3_e2m1(acc, a_reg, b_reg, acc, desc);
        }
#else
        (void)lane;
        if (tid < 128u) {
            const uint32_t mr = tid >> 3;
            const uint32_t nr = tid & 7u;
            if (m_base + mr < M && n_base + nr < N) {
                float sum = 0.0f;
                for (uint32_t sub = 0u; sub < 2u; ++sub) {
                    const float sa = ue8m0_to_scale(smem_sa[stage][mr * 2u + sub]);
                    const float sw = ue8m0_to_scale(smem_sw[stage][nr * 2u + sub]);
                    float bsum = 0.0f;
                    for (uint32_t j = 0u; j < 16u; ++j) {
                        const uint8_t bv = smem_w[stage][nr * 32u + sub * 16u + j];
                        const float a0 = fp8_e4m3_to_fp32(smem_a[stage][mr * 64u + sub * 32u + 2u * j + 0u]);
                        const float a1 = fp8_e4m3_to_fp32(smem_a[stage][mr * 64u + sub * 32u + 2u * j + 1u]);
                        bsum = __fadd_rn(bsum, __fadd_rn(__fmul_rn(mxfp4_nib_e2m1_f32(bv & 0x0Fu), a0), __fmul_rn(mxfp4_nib_e2m1_f32((bv >> 4) & 0x0Fu), a1)));
                    }
                    sum = __fadd_rn(sum, __fmul_rn(__fmul_rn(sa, sw), bsum));
                }
                acc[0] += sum;
            }
        }
#endif
        __syncthreads();
        stage ^= 1u;
    }

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000) && defined(NEMOCHONK_ENABLE_PTX_MXF4)
    if (tid < 32u) {
        const uint32_t g = lane >> 2;
        const uint32_t t = lane & 3u;
        const uint32_t r0 = m_base + g, r1 = m_base + g + 8u;
        const uint32_t c0 = n_base + t * 2u, c1 = c0 + 1u;
        if (r0 < M && c0 < N) c_out[static_cast<size_t>(r0) * N + c0] = acc[0];
        if (r0 < M && c1 < N) c_out[static_cast<size_t>(r0) * N + c1] = acc[1];
        if (r1 < M && c0 < N) c_out[static_cast<size_t>(r1) * N + c0] = acc[2];
        if (r1 < M && c1 < N) c_out[static_cast<size_t>(r1) * N + c1] = acc[3];
    }
#else
    if (tid < 128u) {
        const uint32_t mr = tid >> 3;
        const uint32_t nr = tid & 7u;
        if (m_base + mr < M && n_base + nr < N) {
            c_out[static_cast<size_t>(m_base + mr) * N + (n_base + nr)] = acc[0];
        }
    }
#endif
#else
    (void)w_nibbles; (void)w_ue8m0; (void)a_e4m3; (void)a_ue8m0; (void)c_out;
    (void)M; (void)N; (void)K;
#endif
}

// 0.0-ULP `2 * E2M1` INT8 isomorphism fallback kernel for `M < 16` or pre-Blackwell
__global__ void mxfp4_int8_iso_gemm_kernel(
    const uint8_t*       __restrict__ w_nibbles,
    const uint8_t*       __restrict__ w_ue8m0,
    const BlockQ8_1_G32* __restrict__ a_q8,
    float*               __restrict__ c_out,
    uint32_t M,
    uint32_t N,
    uint32_t K
) {
    const uint32_t n = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t m = blockIdx.y;
    if (m >= M || n >= N) return;

    const uint32_t k_blk  = K / 32u;
    const uint32_t k_half = K / 2u;
    const uint8_t*       wn = w_nibbles + static_cast<size_t>(n) * k_half;
    const uint8_t*       ws = w_ue8m0   + static_cast<size_t>(n) * k_blk;
    const BlockQ8_1_G32* aq = a_q8      + static_cast<size_t>(m) * k_blk;

    float acc = 0.0f;
    for (uint32_t b = 0u; b < k_blk; ++b) {
        const BlockQ8_1_G32& xb = aq[b];
        if (xb.d == 0.0f) continue;
        const float half_sc = (ws[b] == 255u) ? __int_as_float(0x7fffffff) : ldexpf(1.0f, static_cast<int>(ws[b]) - 128);
        const uint8_t* wb = wn + static_cast<size_t>(b) * 16u;
        int32_t isum = 0;
        for (uint32_t j = 0u; j < 16u; j += 2u) {
            const uint16_t nib4 = static_cast<uint16_t>(wb[j]) | (static_cast<uint16_t>(wb[j + 1u]) << 8);
            const uint32_t w_s8x4 = arch::unpack_4xe2m1_to_s8x4_prmt3(nib4);
            int32_t x_s8x4 = 0;
            memcpy(&x_s8x4, xb.qs + 2u * j, sizeof(int32_t));
            isum = gpu::dp4a_s32(static_cast<int32_t>(w_s8x4), x_s8x4, isum);
        }
        acc = __fadd_rn(acc, __fmul_rn(__fmul_rn(half_sc, xb.d), static_cast<float>(isum)));
    }
    c_out[static_cast<size_t>(m) * N + n] = acc;
}

} // namespace dev
#endif // __CUDACC__ || __HIPCC__

namespace {

// -----------------------------------------------------------------------------
// Portable Codec Unpack & Q8_1 `dp4a` Helpers for `BucketedShortcutMoE`
// -----------------------------------------------------------------------------
inline void unpack_sk_subgroup_to_u8(
    uint8_t        code_id,
    const uint8_t* pl,
    uint32_t       g,
    uint8_t        q_u8[64]
) noexcept {
    if (code_id == CODEC_S2_K) {
        const uint8_t* p = pl + g * 16u;
        for (uint32_t i = 0u; i < 16u; ++i) {
            const uint8_t b = p[i];
            q_u8[4u * i + 0u] = b & 0x03u;
            q_u8[4u * i + 1u] = (b >> 2) & 0x03u;
            q_u8[4u * i + 2u] = (b >> 4) & 0x03u;
            q_u8[4u * i + 3u] = (b >> 6) & 0x03u;
        }
    } else if (code_id == CODEC_S3_K) {
        const uint8_t* p_lo = pl + g * 16u;
        const uint8_t* p_hi = pl + 64u + g * 8u;
        for (uint32_t i = 0u; i < 16u; ++i) {
            const uint8_t b = p_lo[i];
            q_u8[4u * i + 0u] = b & 0x03u;
            q_u8[4u * i + 1u] = (b >> 2) & 0x03u;
            q_u8[4u * i + 2u] = (b >> 4) & 0x03u;
            q_u8[4u * i + 3u] = (b >> 6) & 0x03u;
        }
        for (uint32_t m = 0u; m < 8u; ++m) {
            const uint8_t h = p_hi[m];
            for (uint32_t c = 0u; c < 8u; ++c) {
                q_u8[8u * m + c] |= static_cast<uint8_t>(((h >> c) & 0x01u) << 2);
            }
        }
    } else if (code_id == CODEC_S4_K) {
        const uint8_t* p = pl + g * 32u;
        for (uint32_t i = 0u; i < 32u; ++i) {
            const uint8_t b = p[i];
            q_u8[2u * i + 0u] = b & 0x0Fu;
            q_u8[2u * i + 1u] = (b >> 4) & 0x0Fu;
        }
    } else if (code_id == CODEC_S5_K) {
        const uint8_t* p_lo = pl + g * 32u;
        const uint8_t* p_hi = pl + 128u + g * 8u;
        for (uint32_t i = 0u; i < 32u; ++i) {
            const uint8_t b = p_lo[i];
            q_u8[2u * i + 0u] = b & 0x0Fu;
            q_u8[2u * i + 1u] = (b >> 4) & 0x0Fu;
        }
        for (uint32_t m = 0u; m < 8u; ++m) {
            const uint8_t h = p_hi[m];
            for (uint32_t c = 0u; c < 8u; ++c) {
                q_u8[8u * m + c] |= static_cast<uint8_t>(((h >> c) & 0x01u) << 4);
            }
        }
    } else if (code_id == CODEC_S6_K) {
        const uint8_t* p_lo = pl + g * 32u;
        const uint8_t* p_hi = pl + 128u + g * 16u;
        for (uint32_t i = 0u; i < 32u; ++i) {
            const uint8_t b = p_lo[i];
            q_u8[2u * i + 0u] = b & 0x0Fu;
            q_u8[2u * i + 1u] = (b >> 4) & 0x0Fu;
        }
        for (uint32_t m = 0u; m < 16u; ++m) {
            const uint8_t h = p_hi[m];
            q_u8[4u * m + 0u] |= static_cast<uint8_t>((h & 0x03u) << 4);
            q_u8[4u * m + 1u] |= static_cast<uint8_t>(((h >> 2) & 0x03u) << 4);
            q_u8[4u * m + 2u] |= static_cast<uint8_t>(((h >> 4) & 0x03u) << 4);
            q_u8[4u * m + 3u] |= static_cast<uint8_t>(((h >> 6) & 0x03u) << 4);
        }
    }
}

inline void unpack_e8p_subgroup_to_s8(
    const uint8_t* pl,
    uint32_t       g,
    const uint8_t* e8p_flat,
    int8_t         w_s8[64]
) noexcept {
    const uint8_t* pg = pl + g * 16u;
    for (uint32_t b8 = 0u; b8 < 8u; ++b8) {
        const uint8_t  idx8  = pg[2u * b8 + 0u];
        const uint8_t  sgn8  = pg[2u * b8 + 1u];
        const uint32_t gx_lo = ld32_u16(e8p_flat + static_cast<size_t>(idx8) * 8u + 0u);
        const uint32_t gx_hi = ld32_u16(e8p_flat + static_cast<size_t>(idx8) * 8u + 4u);
        const uint32_t sx_lo = signed8_e8p(gx_lo, static_cast<uint32_t>(sgn8 & 0x0Fu));
        const uint32_t sx_hi = signed8_e8p(gx_hi, static_cast<uint32_t>(sgn8 >> 4));
        std::memcpy(w_s8 + b8 * 8u + 0u, &sx_lo, sizeof(uint32_t));
        std::memcpy(w_s8 + b8 * 8u + 4u, &sx_hi, sizeof(uint32_t));
    }
}

inline float unsigned_sk_half(uint8_t code_id) noexcept {
    switch (code_id) {
        case CODEC_S2_K: return 1.5f;
        case CODEC_S3_K: return 3.5f;
        case CODEC_S4_K: return 7.5f;
        case CODEC_S5_K: return 15.5f;
        case CODEC_S6_K: return 31.5f;
        default:         return 0.0f;
    }
}

inline void dequant_matrix_row_with_e8p(
    const QuantizedMatrix& mat,
    uint32_t               row,
    float*                 out_f32,
    const uint8_t*         e8p_flat,
    const CodecOps*        codec_ops
) noexcept {
    if (codec_ops != nullptr && codec_ops->dequantize_row_fn != nullptr && mat.code_id != CODEC_MXFP4) {
        const uint32_t K = mat.cols;
        const uint32_t stride = (mat.code_id == CODEC_F32) ? K * 4u
                              : (mat.code_id == CODEC_BF16) ? K * 2u
                              : (K / kSuperblockWeights) * codec_bytes_per_256(mat.code_id);
        codec_ops->dequantize_row_fn(
            codec_ops->ctx, mat.code_id,
            mat.data() + static_cast<size_t>(row) * stride,
            K, out_f32, e8p_flat
        );
        return;
    }
    builtin_dequantize_matrix_row(mat, row, out_f32, e8p_flat);
}

// Compute tile-batched `W2 [D_lat, H_e]` contribution from hidden slice `[h0 .. h0 + cur_h)`
// for `m_tile` rows, loading each `W2` row/superblock ONCE across all active rows in the tile.
inline void accumulate_w2_tile_for_rows(
    const QuantizedMatrix&     w2,
    uint32_t                   h0,
    uint32_t                   cur_h,
    uint32_t                   m_tile,
    uint32_t                   tile_h_stride,
    const float*               tile_hidden,
    const BlockQ8_1_G32*       tile_q8_g32,
    const BlockQ8_1_G64*       tile_q8_g64,
    const uint8_t*             tile_nz_mask,
    uint32_t                   n_sub128,
    bool                       use_q8_1,
    bool                       use_zero_skip,
    const uint8_t*             e8p_flat,
    const CodecOps*            codec_ops,
    float*                     w_row_scratch,
    float*                     tile_y,
    uint32_t                   latent_dim,
    uint32_t&                  out_zero_tiles_skipped,
    uint32_t&                  out_total_tiles_processed
) noexcept {
    const uint8_t* base = w2.data();
    if (base == nullptr || cur_h == 0u) return;

    std::vector<uint8_t> sub_any_nz(n_sub128, 1u);
    if (use_zero_skip && tile_nz_mask != nullptr) {
        for (uint32_t s = 0u; s < n_sub128; ++s) {
            uint8_t any_nz = 0u;
            for (uint32_t t = 0u; t < m_tile; ++t) {
                ++out_total_tiles_processed;
                if (tile_nz_mask[t * n_sub128 + s] != 0u) {
                    any_nz = 1u;
                } else {
                    ++out_zero_tiles_skipped;
                }
            }
            sub_any_nz[s] = any_nz;
        }
    } else {
        out_total_tiles_processed += m_tile * n_sub128;
    }

    if (use_q8_1 && w2.code_id == CODEC_MXFP4 && (cur_h % 32u) == 0u && tile_q8_g32 != nullptr) {
        const uint32_t H_e       = w2.cols;
        const uint32_t k_half    = H_e / 2u;
        const uint32_t k_blk     = H_e / 32u;
        const uint32_t b_start   = h0 / 32u;
        const uint32_t n_b_tile  = cur_h / 32u;
        const uint32_t q_stride  = tile_h_stride / 32u;
        const uint8_t* w_plane   = base;
        const uint8_t* s_plane   = base + static_cast<size_t>(w2.rows) * k_half;

        for (uint32_t d = 0u; d < latent_dim; ++d) {
            const uint8_t* w_row = w_plane + static_cast<size_t>(d) * k_half;
            const uint8_t* s_row = s_plane + static_cast<size_t>(d) * k_blk;

            for (uint32_t b = 0u; b < n_b_tile; ++b) {
                const uint32_t s_idx = b / 4u;
                if (s_idx < n_sub128 && sub_any_nz[s_idx] == 0u) {
                    continue;
                }
                const uint32_t gb = b_start + b;
                const uint8_t  e  = s_row[gb];
                const float    half_sc = (e == 255u)
                    ? std::numeric_limits<float>::quiet_NaN()
                    : std::ldexp(1.0f, static_cast<int>(e) - 128);
                const uint8_t* wb = w_row + static_cast<size_t>(gb) * 16u;

                int8_t w2x[32];
                for (uint32_t j = 0u; j < 16u; ++j) {
                    const uint8_t bv = wb[j];
                    w2x[2u * j + 0u] = kMxfp4DoubledInt8Lut[bv & 0x0Fu];
                    w2x[2u * j + 1u] = kMxfp4DoubledInt8Lut[(bv >> 4) & 0x0Fu];
                }

                for (uint32_t t = 0u; t < m_tile; ++t) {
                    if (use_zero_skip && tile_nz_mask != nullptr && s_idx < n_sub128 &&
                        tile_nz_mask[t * n_sub128 + s_idx] == 0u) {
                        continue;
                    }
                    const BlockQ8_1_G32& xb = tile_q8_g32[t * q_stride + b];
                    if (xb.d == 0.0f) continue;
                    int32_t isum = 0;
                    for (uint32_t k = 0u; k < 32u; k += 4u) {
                        int32_t ws = 0, xs = 0;
                        std::memcpy(&ws, w2x + k, 4u);
                        std::memcpy(&xs, xb.qs + k, 4u);
                        isum = gpu::dp4a_s32(ws, xs, isum);
                    }
                    tile_y[t * latent_dim + d] += (half_sc * xb.d) * static_cast<float>(isum);
                }
            }
        }
        return;
    }

    const bool is_sk_codec =
        (w2.code_id == CODEC_S2_E8P || w2.code_id == CODEC_S2_K || w2.code_id == CODEC_S3_K ||
         w2.code_id == CODEC_S4_K || w2.code_id == CODEC_S5_K || w2.code_id == CODEC_S6_K ||
         w2.code_id == CODEC_S8_K);

    if (use_q8_1 && is_sk_codec && (h0 % 256u) == 0u && (cur_h % 256u) == 0u && tile_q8_g64 != nullptr) {
        const uint32_t H_e      = w2.cols;
        const uint32_t n_sb     = H_e / kSuperblockWeights;
        const uint32_t sb_bytes = codec_bytes_per_256(w2.code_id);
        const uint32_t sb0      = h0 / kSuperblockWeights;
        const uint32_t n_sb_t   = cur_h / kSuperblockWeights;
        const uint32_t q_stride = tile_h_stride / 64u;
        const float    half     = unsigned_sk_half(w2.code_id);

        for (uint32_t d = 0u; d < latent_dim; ++d) {
            const uint8_t* row_ptr = base + static_cast<size_t>(d) * n_sb * sb_bytes;
            for (uint32_t sb_local = 0u; sb_local < n_sb_t; ++sb_local) {
                const uint32_t s_idx_base = sb_local * 2u;
                if (s_idx_base + 1u < n_sub128 &&
                    sub_any_nz[s_idx_base] == 0u && sub_any_nz[s_idx_base + 1u] == 0u) {
                    continue;
                }
                const uint8_t* bp = row_ptr + static_cast<size_t>(sb0 + sb_local) * sb_bytes;
                const float    d_eff = fp16_to_fp32(read_u16_unaligned(bp));
                const uint8_t* pl    = bp + 6u;

                for (uint32_t g = 0u; g < 4u; ++g) {
                    const uint32_t s_idx = s_idx_base + (g >> 1);
                    if (s_idx < n_sub128 && sub_any_nz[s_idx] == 0u) continue;
                    const float eff = d_eff * (static_cast<float>(bp[2u + g]) / 255.0f);
                    const uint32_t qb_idx = sb_local * 4u + g;

                    if (w2.code_id == CODEC_S8_K) {
                        const int8_t* wg = reinterpret_cast<const int8_t*>(pl + g * 64u);
                        for (uint32_t t = 0u; t < m_tile; ++t) {
                            if (use_zero_skip && tile_nz_mask != nullptr && s_idx < n_sub128 &&
                                tile_nz_mask[t * n_sub128 + s_idx] == 0u) {
                                continue;
                            }
                            const BlockQ8_1_G64& xb = tile_q8_g64[t * q_stride + qb_idx];
                            if (xb.d == 0.0f) continue;
                            int32_t isum = 0;
                            for (uint32_t k = 0u; k < 64u; k += 4u) {
                                int32_t ws = 0, xs = 0;
                                std::memcpy(&ws, wg + k, 4u);
                                std::memcpy(&xs, xb.qs + k, 4u);
                                isum = gpu::dp4a_s32(ws, xs, isum);
                            }
                            tile_y[t * latent_dim + d] += (eff * xb.d) * static_cast<float>(isum);
                        }
                    } else if (w2.code_id == CODEC_S2_E8P) {
                        int8_t w_s8[64];
                        unpack_e8p_subgroup_to_s8(pl, g, e8p_flat, w_s8);
                        for (uint32_t t = 0u; t < m_tile; ++t) {
                            if (use_zero_skip && tile_nz_mask != nullptr && s_idx < n_sub128 &&
                                tile_nz_mask[t * n_sub128 + s_idx] == 0u) {
                                continue;
                            }
                            const BlockQ8_1_G64& xb = tile_q8_g64[t * q_stride + qb_idx];
                            if (xb.d == 0.0f) continue;
                            int32_t isum = 0;
                            for (uint32_t k = 0u; k < 64u; k += 4u) {
                                int32_t ws = 0, xs = 0;
                                std::memcpy(&ws, w_s8 + k, 4u);
                                std::memcpy(&xs, xb.qs + k, 4u);
                                isum = gpu::dp4a_s32(ws, xs, isum);
                            }
                            tile_y[t * latent_dim + d] += (eff * xb.d) * static_cast<float>(isum);
                        }
                    } else {
                        uint8_t q_u8[64];
                        unpack_sk_subgroup_to_u8(w2.code_id, pl, g, q_u8);
                        for (uint32_t t = 0u; t < m_tile; ++t) {
                            if (use_zero_skip && tile_nz_mask != nullptr && s_idx < n_sub128 &&
                                tile_nz_mask[t * n_sub128 + s_idx] == 0u) {
                                continue;
                            }
                            const BlockQ8_1_G64& xb = tile_q8_g64[t * q_stride + qb_idx];
                            if (xb.d == 0.0f) continue;
                            int32_t isum = 0;
                            for (uint32_t k = 0u; k < 64u; k += 4u) {
                                int32_t  xs = 0;
                                uint32_t wu = 0u;
                                std::memcpy(&xs, xb.qs + k, 4u);
                                std::memcpy(&wu, q_u8 + k, 4u);
                                isum = gpu::dp4a_su32(xs, wu, isum);
                            }
                            tile_y[t * latent_dim + d] +=
                                (eff * xb.d) * (static_cast<float>(isum) - half * xb.sum_q);
                        }
                    }
                }
            }
        }
        return;
    }

    // Exact FP32 W2 tile fallback (`!use_q8_1`, `CODEC_BF16`, `CODEC_F32`, or non-256 aligned sub-range)
    const uint32_t H_e = w2.cols;
    std::vector<float> full_w2_row;
    if (h0 != 0u || cur_h != H_e) {
        full_w2_row.resize(H_e, 0.0f);
    }
    for (uint32_t d = 0u; d < latent_dim; ++d) {
        float* row_vals = full_w2_row.empty() ? w_row_scratch : full_w2_row.data();
        dequant_matrix_row_with_e8p(w2, d, row_vals, e8p_flat, codec_ops);
        const float* wr = row_vals + h0;

        for (uint32_t s = 0u; s < n_sub128; ++s) {
            if (use_zero_skip && sub_any_nz[s] == 0u) continue;
            const uint32_t k0 = s * 128u;
            const uint32_t k1 = std::min(cur_h, k0 + 128u);
            for (uint32_t t = 0u; t < m_tile; ++t) {
                if (use_zero_skip && tile_nz_mask != nullptr && tile_nz_mask[t * n_sub128 + s] == 0u) {
                    continue;
                }
                const float* ht = tile_hidden + t * tile_h_stride;
                float acc = 0.0f;
                for (uint32_t k = k0; k < k1; ++k) {
                    acc += wr[k] * ht[k];
                }
                tile_y[t * latent_dim + d] += acc;
            }
        }
    }
}

// Execute fused `W1 -> Clamped-ReLU^2 -> FWHT-128 -> Q8_1 -> W2` over `[m_tile]` rows
// assigned to one expert, reading W1 & W2 slabs ONCE per tile without full [M*top_k, H_e] alloc.
inline void execute_expert_tile_fused(
    const QuantizedMatrix&     w1,
    const QuantizedMatrix&     w2,
    bool                       apply_w1_fwht,
    bool                       apply_w2_fwht,
    uint32_t                   latent_dim,
    uint32_t                   exp_hid,
    float                      clamp_scale,
    uint32_t                   tile_h_cfg,
    const float*               z_in_batch,
    const BucketItem*          items,
    uint32_t                   m_tile,
    const BucketedMoeOptions&  opts,
    const uint8_t*             e8p_flat,
    const CodecOps*            codec_ops,
    BucketedMoeWorkspace&      ws,
    float*                     pair_out_base,
    uint32_t                   top_k_stride,
    BucketedMoeTelemetry&      telem
) noexcept {
    uint32_t tile_h = std::min(exp_hid, std::max(128u, tile_h_cfg));
    if (w2.code_id == CODEC_MXFP4) {
        if ((tile_h % 32u) != 0u) tile_h = exp_hid;
    } else if (w2.code_id != CODEC_F32 && w2.code_id != CODEC_BF16) {
        if ((tile_h % kSuperblockWeights) != 0u) {
            tile_h = (exp_hid >= kSuperblockWeights && (exp_hid % kSuperblockWeights) == 0u)
                   ? kSuperblockWeights
                   : exp_hid;
        }
    }
    if (tile_h == 0u) tile_h = exp_hid;

    const uint32_t max_sub128 = (tile_h + 127u) / 128u;
    const size_t need_hid = static_cast<size_t>(m_tile) * tile_h;
    if (ws.tile_hidden.size() < need_hid) ws.tile_hidden.resize(need_hid, 0.0f);
    if (ws.tile_y.size() < static_cast<size_t>(m_tile) * latent_dim) {
        ws.tile_y.resize(static_cast<size_t>(m_tile) * latent_dim, 0.0f);
    }
    if (ws.tile_q8_g32.size() < static_cast<size_t>(m_tile) * ((tile_h + 31u) / 32u)) {
        ws.tile_q8_g32.resize(static_cast<size_t>(m_tile) * ((tile_h + 31u) / 32u));
    }
    if (ws.tile_q8_g64.size() < static_cast<size_t>(m_tile) * ((tile_h + 63u) / 64u)) {
        ws.tile_q8_g64.resize(static_cast<size_t>(m_tile) * ((tile_h + 63u) / 64u));
    }
    if (ws.tile_nz_mask.size() < static_cast<size_t>(m_tile) * max_sub128) {
        ws.tile_nz_mask.resize(static_cast<size_t>(m_tile) * max_sub128, 0u);
    }
    if (ws.w_row_scratch.size() < std::max(latent_dim, tile_h)) {
        ws.w_row_scratch.resize(std::max(latent_dim, tile_h), 0.0f);
    }

    // Gather `z_in` rows for this tile (and optionally apply `w1_fwht128`)
    std::vector<float> z_tile(static_cast<size_t>(m_tile) * latent_dim, 0.0f);
    for (uint32_t t = 0u; t < m_tile; ++t) {
        const float* src_z = z_in_batch + static_cast<size_t>(items[t].row_idx) * latent_dim;
        float*       dst_z = z_tile.data() + static_cast<size_t>(t) * latent_dim;
        std::copy_n(src_z, latent_dim, dst_z);
        if (apply_w1_fwht && latent_dim >= 128u && (latent_dim % 128u) == 0u) {
            fwht128_blocks_inplace(dst_z, latent_dim);
        }
    }

    std::fill_n(ws.tile_y.data(), static_cast<size_t>(m_tile) * latent_dim, 0.0f);

    for (uint32_t h0 = 0u; h0 < exp_hid; h0 += tile_h) {
        const uint32_t cur_h    = std::min(tile_h, exp_hid - h0);
        const uint32_t n_sub128 = (cur_h + 127u) / 128u;

        // 1) Fused W1 tile: load each W1 row `h` ONCE across all `m_tile` rows + Clamped-ReLU^2
        for (uint32_t hh = 0u; hh < cur_h; ++hh) {
            dequant_matrix_row_with_e8p(w1, h0 + hh, ws.w_row_scratch.data(), e8p_flat, codec_ops);
            for (uint32_t t = 0u; t < m_tile; ++t) {
                const float* zt = z_tile.data() + static_cast<size_t>(t) * latent_dim;
                float acc = 0.0f;
                for (uint32_t d = 0u; d < latent_dim; ++d) {
                    acc += ws.w_row_scratch[d] * zt[d];
                }
                ws.tile_hidden[static_cast<size_t>(t) * tile_h + hh] = clamped_relu2(acc, clamp_scale);
            }
        }

        // 2) Zero-block skip detection + conditional FWHT-128 + Q8_1 quantization inside working tile
        for (uint32_t t = 0u; t < m_tile; ++t) {
            float* ht = ws.tile_hidden.data() + static_cast<size_t>(t) * tile_h;
            for (uint32_t s = 0u; s < n_sub128; ++s) {
                const uint32_t k0 = s * 128u;
                const uint32_t k1 = std::min(cur_h, k0 + 128u);
                bool nz = !opts.use_zero_block_skip;
                if (!nz) {
                    for (uint32_t k = k0; k < k1; ++k) {
                        if (ht[k] != 0.0f) {
                            nz = true;
                            break;
                        }
                    }
                }
                ws.tile_nz_mask[t * n_sub128 + s] = nz ? 1u : 0u;
                if (nz && apply_w2_fwht && (k1 - k0) == 128u) {
                    fwht128_blocks_inplace(ht + k0, 128u);
                }
            }

            if (opts.use_q8_1_bridge) {
                if (w2.code_id == CODEC_MXFP4 && (cur_h % 32u) == 0u) {
                    quantize_row_q8_1_g32(
                        ht, ws.tile_q8_g32.data() + static_cast<size_t>(t) * (tile_h / 32u), cur_h
                    );
                } else if ((cur_h % 64u) == 0u) {
                    quantize_row_q8_1_g64(
                        ht, ws.tile_q8_g64.data() + static_cast<size_t>(t) * (tile_h / 64u), cur_h
                    );
                }
            }
        }

        // 3) Fused W2 tile accumulation using W2 weights loaded once per tile
        accumulate_w2_tile_for_rows(
            w2, h0, cur_h, m_tile, tile_h,
            ws.tile_hidden.data(),
            ws.tile_q8_g32.data(),
            ws.tile_q8_g64.data(),
            ws.tile_nz_mask.data(),
            n_sub128,
            opts.use_q8_1_bridge,
            opts.use_zero_block_skip,
            e8p_flat,
            codec_ops,
            ws.w_row_scratch.data(),
            ws.tile_y.data(),
            latent_dim,
            telem.zero_tiles_skipped,
            telem.total_tiles_processed
        );
    }

    for (uint32_t t = 0u; t < m_tile; ++t) {
        const size_t pair_idx = static_cast<size_t>(items[t].row_idx) * top_k_stride + items[t].route_slot;
        std::copy_n(
            ws.tile_y.data() + static_cast<size_t>(t) * latent_dim,
            latent_dim,
            pair_out_base + pair_idx * latent_dim
        );
    }
}

inline void compute_shared_expert_rows(
    const ModelConfig&    cfg,
    const MoeLayerParams& params,
    const float*          x_shared,
    uint32_t              M,
    const uint8_t*        active_mask,
    const uint8_t*        e8p_flat,
    const CodecOps*       codec_ops,
    float*                sh_hidden_buf,
    float*                u_shared_out
) noexcept {
    const uint32_t dim    = cfg.dim;
    const uint32_t sh_hid = cfg.shared_hidden_dim;
    const float    clamp  = cfg.clamp_scale;
    const bool has_shared = !params.shared_w1.empty() && !params.shared_w2.empty();

    for (uint32_t m = 0u; m < M; ++m) {
        float* ush = u_shared_out + static_cast<size_t>(m) * dim;
        if (!has_shared || (active_mask != nullptr && active_mask[m] == 0u) || x_shared == nullptr) {
            std::fill_n(ush, dim, 0.0f);
            continue;
        }
        const float* xsh = x_shared + static_cast<size_t>(m) * dim;
        float*       sh  = sh_hidden_buf + static_cast<size_t>(m) * sh_hid;
        for (uint32_t h = 0u; h < sh_hid; ++h) {
            const float z = quantized_dot_row(params.shared_w1, h, xsh, e8p_flat, codec_ops);
            sh[h] = clamped_relu2(z, clamp);
        }
        for (uint32_t i = 0u; i < dim; ++i) {
            ush[i] = quantized_dot_row(params.shared_w2, i, sh, e8p_flat, codec_ops);
        }
    }
}

inline void finalize_moe_combine_rows(
    const ModelConfig&    cfg,
    const MoeLayerParams& params,
    uint32_t              M,
    uint32_t              top_k,
    uint32_t              top_k_stride,
    const float*          topk_weights,
    const float*          pair_out,
    const float*          host_partial,
    const float*          u_shared,
    const uint8_t*        active_mask,
    const uint8_t*        e8p_flat,
    const CodecOps*       codec_ops,
    float*                z_routed_buf,
    float*                z_norm_buf,
    float*                u_routed_buf,
    float*                u_ffn
) noexcept {
    const uint32_t dim        = cfg.dim;
    const uint32_t latent_dim = cfg.latent_dim;
    const float    eps        = cfg.rms_eps;
    const bool     has_up     = !params.up_proj.empty();

    for (uint32_t m = 0u; m < M; ++m) {
        float* ym = u_ffn + static_cast<size_t>(m) * dim;
        if (active_mask != nullptr && active_mask[m] == 0u) {
            std::fill_n(ym, dim, 0.0f);
            continue;
        }
        float* zr = z_routed_buf + static_cast<size_t>(m) * latent_dim;
        if (host_partial != nullptr) {
            std::copy_n(host_partial + static_cast<size_t>(m) * latent_dim, latent_dim, zr);
        } else {
            std::fill_n(zr, latent_dim, 0.0f);
        }

        // Fixed `r = 0..top_k-1` order preserves C1 vs C8 bitwise determinism
        for (uint32_t r = 0u; r < top_k; ++r) {
            const size_t pr = static_cast<size_t>(m) * top_k_stride + r;
            const float  gw = topk_weights[pr];
            const float* po = pair_out + pr * latent_dim;
            for (uint32_t d = 0u; d < latent_dim; ++d) {
                zr[d] += gw * po[d];
            }
        }

        float* zn = z_norm_buf + static_cast<size_t>(m) * latent_dim;
        rmsnorm_row(zr, nullptr, zn, latent_dim, eps);

        float* ur = u_routed_buf + static_cast<size_t>(m) * dim;
        if (has_up) {
            for (uint32_t i = 0u; i < dim; ++i) {
                ur[i] = quantized_dot_row(params.up_proj, i, zn, e8p_flat, codec_ops);
            }
        } else {
            const uint32_t copy_n = std::min(dim, latent_dim);
            std::copy_n(zn, copy_n, ur);
            if (copy_n < dim) std::fill(ur + copy_n, ur + dim, 0.0f);
        }

        const float* ush = u_shared + static_cast<size_t>(m) * dim;
        for (uint32_t i = 0u; i < dim; ++i) {
            ym[i] = ur[i] + ush[i];
        }
    }
}

} // namespace

// -----------------------------------------------------------------------------
// 1. `BucketedShortcutMoE` Implementation
// -----------------------------------------------------------------------------
void BucketedMoeWorkspace::ensure(
    uint32_t                  max_rows,
    const ModelConfig&        cfg,
    const BucketedMoeOptions& opts
) {
    const size_t mr = max_rows;
    const size_t mp = mr * cfg.experts_top_k;
    if (logits.size() < mr * cfg.n_experts) logits.resize(mr * cfg.n_experts, 0.0f);
    if (topk_ids.size() < mp) topk_ids.resize(mp, 0);
    if (topk_weights.size() < mp) topk_weights.resize(mp, 0.0f);
    if (z_in.size() < mr * cfg.latent_dim) z_in.resize(mr * cfg.latent_dim, 0.0f);
    if (pair_out.size() < mp * cfg.latent_dim) pair_out.resize(mp * cfg.latent_dim, 0.0f);
    if (z_routed.size() < mr * cfg.latent_dim) z_routed.resize(mr * cfg.latent_dim, 0.0f);
    if (z_norm.size() < mr * cfg.latent_dim) z_norm.resize(mr * cfg.latent_dim, 0.0f);
    if (u_routed.size() < mr * cfg.dim) u_routed.resize(mr * cfg.dim, 0.0f);
    if (sh_hidden.size() < mr * cfg.shared_hidden_dim) sh_hidden.resize(mr * cfg.shared_hidden_dim, 0.0f);
    if (u_shared.size() < mr * cfg.dim) u_shared.resize(mr * cfg.dim, 0.0f);
    if (host_partial.size() < mr * cfg.latent_dim) host_partial.resize(mr * cfg.latent_dim, 0.0f);

    const uint32_t tm = std::max(1u, std::min(opts.tile_m, std::max(1u, max_rows)));
    const uint32_t th = std::max(128u, std::min(opts.tile_h, std::max(128u, cfg.expert_hidden_dim)));
    if (tile_hidden.size() < static_cast<size_t>(tm) * th) tile_hidden.resize(static_cast<size_t>(tm) * th, 0.0f);
    if (tile_y.size() < static_cast<size_t>(tm) * cfg.latent_dim) tile_y.resize(static_cast<size_t>(tm) * cfg.latent_dim, 0.0f);
    if (tile_q8_g32.size() < static_cast<size_t>(tm) * ((th + 31u) / 32u)) {
        tile_q8_g32.resize(static_cast<size_t>(tm) * ((th + 31u) / 32u));
    }
    if (tile_q8_g64.size() < static_cast<size_t>(tm) * ((th + 63u) / 64u)) {
        tile_q8_g64.resize(static_cast<size_t>(tm) * ((th + 63u) / 64u));
    }
    const size_t scratch_n = std::max<size_t>(cfg.latent_dim, th);
    if (w_row_scratch.size() < scratch_n) w_row_scratch.resize(scratch_n, 0.0f);
    if (tile_nz_mask.size() < static_cast<size_t>(tm) * ((th + 127u) / 128u)) {
        tile_nz_mask.resize(static_cast<size_t>(tm) * ((th + 127u) / 128u), 0u);
    }
}

void BucketedShortcutMoE::build_expert_buckets(
    const int32_t*     topk_ids,
    const float*       topk_weights,
    uint32_t           M,
    uint32_t           top_k_stride,
    uint32_t           active_top_k,
    uint32_t           n_experts,
    const uint8_t*     active_mask,
    ExpertBucketTable& out_table
) noexcept {
    out_table.num_rows                = M;
    out_table.n_experts               = n_experts;
    out_table.top_k                   = active_top_k;
    out_table.total_token_expert_hits = 0u;
    out_table.active_experts          = 0u;
    out_table.expert_counts.assign(n_experts, 0u);
    out_table.expert_offsets.assign(static_cast<size_t>(n_experts) + 1u, 0u);

    if (topk_ids == nullptr || topk_weights == nullptr || M == 0u || n_experts == 0u) {
        out_table.bucket_items.clear();
        return;
    }

    // Pass 1: Counting histogram per expert
    for (uint32_t m = 0u; m < M; ++m) {
        if (active_mask != nullptr && active_mask[m] == 0u) continue;
        for (uint32_t r = 0u; r < active_top_k; ++r) {
            const int32_t eid = topk_ids[static_cast<size_t>(m) * top_k_stride + r];
            if (eid >= 0 && static_cast<uint32_t>(eid) < n_experts) {
                ++out_table.expert_counts[static_cast<uint32_t>(eid)];
                ++out_table.total_token_expert_hits;
            }
        }
    }

    // Pass 2: Exclusive prefix scan -> CSR `expert_offsets[n_experts + 1]`
    uint32_t running = 0u;
    for (uint32_t e = 0u; e < n_experts; ++e) {
        out_table.expert_offsets[e] = running;
        const uint32_t c = out_table.expert_counts[e];
        if (c > 0u) {
            ++out_table.active_experts;
            running += c;
        }
    }
    out_table.expert_offsets[n_experts] = running;
    out_table.bucket_items.resize(running);

    // Pass 3: Scatter `(row_idx, route_slot, gate_weight)` into CSR buckets
    std::vector<uint32_t> write_cursor = out_table.expert_offsets;
    for (uint32_t m = 0u; m < M; ++m) {
        if (active_mask != nullptr && active_mask[m] == 0u) continue;
        for (uint32_t r = 0u; r < active_top_k; ++r) {
            const size_t  idx = static_cast<size_t>(m) * top_k_stride + r;
            const int32_t eid = topk_ids[idx];
            if (eid >= 0 && static_cast<uint32_t>(eid) < n_experts) {
                const uint32_t dst = write_cursor[static_cast<uint32_t>(eid)]++;
                out_table.bucket_items[dst] = BucketItem{m, r, topk_weights[idx]};
            }
        }
    }
}

BucketedMoeTelemetry BucketedShortcutMoE::forward_prerouted(
    gpu::Stream&              compute_stream,
    gpu::Stream*              aux_stream,
    const ModelConfig&        cfg,
    const MoeLayerParams&     params,
    uint32_t                  moe_slot,
    const float*              x_sc,
    const float*              x_shared,
    const int32_t*            topk_ids,
    const float*              topk_weights,
    float*                    u_ffn,
    BucketedMoeWorkspace&     ws,
    uint32_t                  M,
    const BucketedMoeOptions& opts,
    JoinWord*                 join_word,
    uint64_t*                 epoch_counter,
    const uint8_t*            active_mask,
    const uint8_t*            e8p_table,
    const CodecOps*           codec_ops,
    const TierDispatchHook*   tier_hook
) {
    BucketedMoeTelemetry telem{};
    if (M == 0u || u_ffn == nullptr) return telem;
    ws.ensure(M, cfg, opts);

    const uint8_t* e8p = e8p_table ? e8p_table : &default_e8p_table()[0][0];
    const uint32_t top_k = std::min(cfg.experts_top_k, cfg.n_experts);
    const uint32_t tile_m = std::max(1u, opts.tile_m);

    // Build CSR bucket table deterministically
    BucketedShortcutMoE::build_expert_buckets(
        topk_ids, topk_weights, M, cfg.experts_top_k, top_k, cfg.n_experts, active_mask, ws.buckets
    );

    uint32_t active_rows = 0u;
    for (uint32_t m = 0u; m < M; ++m) {
        if (active_mask == nullptr || active_mask[m] != 0u) ++active_rows;
    }
    telem.active_rows             = active_rows;
    telem.total_token_expert_hits = ws.buckets.total_token_expert_hits;
    telem.unique_experts_hit      = ws.buckets.active_experts;

    // Optional concurrent SharedExpert overlap on `aux_stream`
    gpu::Event ev_shared_start;
    gpu::Event ev_shared_done;
    const bool run_shared_async = (aux_stream != nullptr && opts.compute_shared_concurrently);
    if (run_shared_async) {
        compute_stream.record(ev_shared_start);
        aux_stream->wait_event(ev_shared_start);
        aux_stream->enqueue([=, &cfg, &params, &ws]() {
            compute_shared_expert_rows(
                cfg, params, x_shared, M, active_mask, e8p, codec_ops,
                ws.sh_hidden.data(), ws.u_shared.data()
            );
        });
        aux_stream->record(ev_shared_done);
    }

    BucketedMoeTelemetry* telem_ptr = &telem;
    compute_stream.enqueue([=, &cfg, &params, &ws]() {
        const uint32_t dim        = cfg.dim;
        const uint32_t latent_dim = cfg.latent_dim;
        const uint32_t n_experts  = cfg.n_experts;
        const uint32_t exp_hid    = cfg.expert_hidden_dim;
        const float    clamp      = cfg.clamp_scale;
        const bool     has_down   = !params.down_proj.empty();

        // 1) `z_in = x_sc @ down_proj^T`
        for (uint32_t m = 0u; m < M; ++m) {
            float* zm = ws.z_in.data() + static_cast<size_t>(m) * latent_dim;
            if (active_mask != nullptr && active_mask[m] == 0u) {
                std::fill_n(zm, latent_dim, 0.0f);
                continue;
            }
            const float* xm = x_sc + static_cast<size_t>(m) * dim;
            if (has_down) {
                for (uint32_t d = 0u; d < latent_dim; ++d) {
                    zm[d] = quantized_dot_row(params.down_proj, d, xm, e8p, codec_ops);
                }
            } else {
                const uint32_t copy_n = std::min(dim, latent_dim);
                std::copy_n(xm, copy_n, zm);
                if (copy_n < latent_dim) std::fill(zm + copy_n, zm + latent_dim, 0.0f);
            }
        }

        // 2) Optional tiering slab prepare hook
        const uint8_t* const* tiered_slabs = nullptr;
        if (tier_hook != nullptr && tier_hook->prepare_experts_fn != nullptr) {
            tiered_slabs = tier_hook->prepare_experts_fn(
                tier_hook->ctx, moe_slot, M, topk_ids, top_k, nullptr
            );
        }

        std::vector<int32_t> host_tok_idx;
        std::vector<int32_t> host_exp_id;
        std::vector<float>   host_w;

        // 3) Process each non-empty CSR expert bucket in `tile_m`-batched tiles
        for (uint32_t e = 0u; e < n_experts; ++e) {
            const uint32_t beg = ws.buckets.expert_offsets[e];
            const uint32_t end = ws.buckets.expert_offsets[e + 1u];
            const uint32_t cnt = end - beg;
            if (cnt == 0u) continue;

            QuantizedMatrix w1_view;
            QuantizedMatrix w2_view;
            const QuantizedMatrix* w1_ptr = nullptr;
            const QuantizedMatrix* w2_ptr = nullptr;
            bool apply_w1_fwht = false;
            bool apply_w2_fwht = false;

            const bool has_entry = (e < params.expert_entries.size());
            if (tiered_slabs != nullptr && tiered_slabs[e] != nullptr && has_entry) {
                const StrataExpertEntryV11& ent = params.expert_entries[e];
                w1_view = QuantizedMatrix::from_external(
                    exp_hid, latent_dim, ent.w1_code_id, tiered_slabs[e], ent.w1_fwht128()
                );
                w2_view = QuantizedMatrix::from_external(
                    latent_dim, exp_hid, ent.w2_code_id, tiered_slabs[e] + ent.w2_offset, ent.w2_fwht128()
                );
                w1_ptr = &w1_view;
                w2_ptr = &w2_view;
                apply_w1_fwht = ent.w1_fwht128();
                apply_w2_fwht = ent.w2_fwht128();
            } else if (e < params.expert_w1.size() && e < params.expert_w2.size() &&
                       !params.expert_w1[e].empty() && !params.expert_w2[e].empty()) {
                w1_ptr = &params.expert_w1[e];
                w2_ptr = &params.expert_w2[e];
                apply_w1_fwht = has_entry ? params.expert_entries[e].w1_fwht128() : w1_ptr->fwht128;
                apply_w2_fwht = has_entry ? params.expert_entries[e].w2_fwht128() : w2_ptr->fwht128;
            }

            if (w1_ptr == nullptr || w2_ptr == nullptr) {
                ++telem_ptr->cpu_miss_expert_loads;
                ++telem_ptr->unique_expert_loads;
                for (uint32_t k = beg; k < end; ++k) {
                    const BucketItem& it = ws.buckets.bucket_items[k];
                    host_tok_idx.push_back(static_cast<int32_t>(it.row_idx));
                    host_exp_id.push_back(static_cast<int32_t>(e));
                    host_w.push_back(it.gate_weight);
                    const size_t pair_idx = static_cast<size_t>(it.row_idx) * cfg.experts_top_k + it.route_slot;
                    std::fill_n(ws.pair_out.data() + pair_idx * latent_dim, latent_dim, 0.0f);
                }
                continue;
            }

            for (uint32_t off = beg; off < end; off += tile_m) {
                const uint32_t m_cur = std::min(tile_m, end - off);
                ++telem_ptr->gpu_expert_loads;
                ++telem_ptr->unique_expert_loads;
                execute_expert_tile_fused(
                    *w1_ptr, *w2_ptr, apply_w1_fwht, apply_w2_fwht,
                    latent_dim, exp_hid, clamp, opts.tile_h,
                    ws.z_in.data(), ws.buckets.bucket_items.data() + off, m_cur,
                    opts, e8p, codec_ops, ws, ws.pair_out.data(), cfg.experts_top_k, *telem_ptr
                );
            }
        }

        // 4) CPU `JoinWord` miss split for any non-resident experts
        std::fill_n(ws.host_partial.data(), static_cast<size_t>(M) * latent_dim, 0.0f);
        if (!host_tok_idx.empty() && tier_hook != nullptr && tier_hook->dispatch_host_experts_fn != nullptr) {
            JoinWord  local_join;
            JoinWord* jw = join_word ? join_word : &local_join;
            const uint64_t next_epoch = epoch_counter ? (++(*epoch_counter)) : 1ull;
            jw->arm(1u);
            tier_hook->dispatch_host_experts_fn(
                tier_hook->ctx,
                moe_slot,
                static_cast<uint32_t>(host_tok_idx.size()),
                host_tok_idx.data(),
                host_exp_id.data(),
                host_w.data(),
                ws.z_in.data(),
                ws.host_partial.data(),
                latent_dim,
                exp_hid,
                jw,
                next_epoch
            );
            jw->wait_epoch(next_epoch);
        }

        if (!run_shared_async) {
            compute_shared_expert_rows(
                cfg, params, x_shared, M, active_mask, e8p, codec_ops,
                ws.sh_hidden.data(), ws.u_shared.data()
            );
        }
    });

    if (run_shared_async) {
        compute_stream.wait_event(ev_shared_done);
    }

    compute_stream.enqueue([=, &cfg, &params, &ws]() {
        finalize_moe_combine_rows(
            cfg, params, M, top_k, cfg.experts_top_k, topk_weights,
            ws.pair_out.data(), ws.host_partial.data(), ws.u_shared.data(),
            active_mask, e8p, codec_ops,
            ws.z_routed.data(), ws.z_norm.data(), ws.u_routed.data(), u_ffn
        );
    });

    return telem;
}

BucketedMoeTelemetry BucketedShortcutMoE::forward(
    gpu::Stream&              compute_stream,
    gpu::Stream*              aux_stream,
    const ModelConfig&        cfg,
    const MoeLayerParams&     params,
    uint32_t                  moe_slot,
    const float*              x_sc,
    const float*              x_shared,
    float*                    u_ffn,
    BucketedMoeWorkspace&     ws,
    uint32_t                  M,
    const BucketedMoeOptions& opts,
    JoinWord*                 join_word,
    uint64_t*                 epoch_counter,
    const uint8_t*            active_mask,
    const uint8_t*            e8p_table,
    const CodecOps*           codec_ops,
    const TierDispatchHook*   tier_hook
) {
    if (M == 0u || u_ffn == nullptr) return BucketedMoeTelemetry{};
    ws.ensure(M, cfg, opts);
    const uint8_t* e8p = e8p_table ? e8p_table : &default_e8p_table()[0][0];

    // Normalized Sigmoid Top-K routing on `x_sc`
    compute_stream.enqueue([=, &cfg, &params, &ws]() {
        const uint32_t dim       = cfg.dim;
        const uint32_t n_experts = cfg.n_experts;
        const uint32_t top_k     = std::min(cfg.experts_top_k, n_experts);
        const float    routed_sc = cfg.routed_scale;

        std::vector<float>    p_raw(n_experts, 0.0f);
        std::vector<uint32_t> order(n_experts, 0u);

        for (uint32_t m = 0u; m < M; ++m) {
            int32_t* ids_m = ws.topk_ids.data()     + static_cast<size_t>(m) * cfg.experts_top_k;
            float*   w_m   = ws.topk_weights.data() + static_cast<size_t>(m) * cfg.experts_top_k;
            float*   l_m   = ws.logits.data()       + static_cast<size_t>(m) * n_experts;

            if (active_mask != nullptr && active_mask[m] == 0u) {
                std::fill_n(ids_m, cfg.experts_top_k, 0);
                std::fill_n(w_m, cfg.experts_top_k, 0.0f);
                std::fill_n(l_m, n_experts, 0.0f);
                continue;
            }

            const float* xm = x_sc + static_cast<size_t>(m) * dim;
            for (uint32_t e = 0u; e < n_experts; ++e) {
                const float z = quantized_dot_row(params.gate, e, xm, e8p, codec_ops);
                l_m[e]   = z;
                p_raw[e] = sigmoid_f32(z);
                order[e] = e;
            }

            auto score_of = [&](uint32_t e) noexcept -> float {
                const float bias = (e < params.router_biases.size()) ? params.router_biases[e] : 0.0f;
                return p_raw[e] + bias;
            };

            std::partial_sort(
                order.begin(),
                order.begin() + static_cast<ptrdiff_t>(top_k),
                order.end(),
                [&](uint32_t a, uint32_t b) {
                    const float sa = score_of(a);
                    const float sb = score_of(b);
                    if (sa != sb) return sa > sb;
                    return a < b;
                }
            );

            float p_sum = 0.0f;
            for (uint32_t r = 0u; r < top_k; ++r) {
                p_sum += p_raw[order[r]];
            }
            const float norm_scale = routed_sc / (p_sum + 1e-20f);
            for (uint32_t r = 0u; r < top_k; ++r) {
                const uint32_t e = order[r];
                ids_m[r] = static_cast<int32_t>(e);
                w_m[r]   = p_raw[e] * norm_scale;
            }
            for (uint32_t r = top_k; r < cfg.experts_top_k; ++r) {
                ids_m[r] = 0;
                w_m[r]   = 0.0f;
            }
        }
    });

    if (!compute_stream.is_capturing()) {
        compute_stream.synchronize();
    }
    return forward_prerouted(
        compute_stream, aux_stream, cfg, params, moe_slot,
        x_sc, x_shared, ws.topk_ids.data(), ws.topk_weights.data(),
        u_ffn, ws, M, opts, join_word, epoch_counter, active_mask, e8p, codec_ops, tier_hook
    );
}

BucketedMoeTelemetry BucketedShortcutMoE::forward_unbucketed_reference(
    const ModelConfig&        cfg,
    const MoeLayerParams&     params,
    uint32_t                  moe_slot,
    const float*              x_sc,
    const float*              x_shared,
    const int32_t*            topk_ids,
    const float*              topk_weights,
    float*                    u_ffn,
    uint32_t                  M,
    const BucketedMoeOptions& opts,
    const uint8_t*            active_mask,
    const uint8_t*            e8p_table,
    const CodecOps*           codec_ops,
    const TierDispatchHook*   tier_hook
) {
    BucketedMoeTelemetry telem{};
    if (M == 0u || u_ffn == nullptr) return telem;

    const uint8_t* e8p       = e8p_table ? e8p_table : &default_e8p_table()[0][0];
    const uint32_t dim       = cfg.dim;
    const uint32_t latent    = cfg.latent_dim;
    const uint32_t n_experts = cfg.n_experts;
    const uint32_t top_k     = std::min(cfg.experts_top_k, n_experts);
    const uint32_t exp_hid   = cfg.expert_hidden_dim;
    const bool     has_down  = !params.down_proj.empty();

    BucketedMoeWorkspace ws;
    BucketedMoeOptions single_opts = opts;
    single_opts.tile_m = 1u;
    ws.ensure(M, cfg, single_opts);

    for (uint32_t m = 0u; m < M; ++m) {
        float* zm = ws.z_in.data() + static_cast<size_t>(m) * latent;
        if (active_mask != nullptr && active_mask[m] == 0u) {
            std::fill_n(zm, latent, 0.0f);
            continue;
        }
        ++telem.active_rows;
        const float* xm = x_sc + static_cast<size_t>(m) * dim;
        if (has_down) {
            for (uint32_t d = 0u; d < latent; ++d) {
                zm[d] = quantized_dot_row(params.down_proj, d, xm, e8p, codec_ops);
            }
        } else {
            const uint32_t copy_n = std::min(dim, latent);
            std::copy_n(xm, copy_n, zm);
            if (copy_n < latent) std::fill(zm + copy_n, zm + latent, 0.0f);
        }
    }

    const uint8_t* const* tiered_slabs = nullptr;
    if (tier_hook != nullptr && tier_hook->prepare_experts_fn != nullptr) {
        tiered_slabs = tier_hook->prepare_experts_fn(
            tier_hook->ctx, moe_slot, M, topk_ids, top_k, nullptr
        );
    }

    std::vector<int32_t> host_tok_idx;
    std::vector<int32_t> host_exp_id;
    std::vector<float>   host_w;
    std::vector<uint8_t> seen_experts(n_experts, 0u);

    // Unbucketed per-(m, r) processing: loads expert weights separately for every single hit
    for (uint32_t m = 0u; m < M; ++m) {
        if (active_mask != nullptr && active_mask[m] == 0u) continue;
        for (uint32_t r = 0u; r < top_k; ++r) {
            const size_t  pr  = static_cast<size_t>(m) * cfg.experts_top_k + r;
            const int32_t eid = topk_ids[pr];
            if (eid < 0 || static_cast<uint32_t>(eid) >= n_experts) continue;
            const uint32_t e = static_cast<uint32_t>(eid);

            ++telem.total_token_expert_hits;
            if (seen_experts[e] == 0u) {
                seen_experts[e] = 1u;
                ++telem.unique_experts_hit;
            }

            QuantizedMatrix w1_view;
            QuantizedMatrix w2_view;
            const QuantizedMatrix* w1_ptr = nullptr;
            const QuantizedMatrix* w2_ptr = nullptr;
            bool apply_w1_fwht = false;
            bool apply_w2_fwht = false;
            const bool has_entry = (e < params.expert_entries.size());

            if (tiered_slabs != nullptr && tiered_slabs[e] != nullptr && has_entry) {
                const StrataExpertEntryV11& ent = params.expert_entries[e];
                w1_view = QuantizedMatrix::from_external(exp_hid, latent, ent.w1_code_id, tiered_slabs[e], ent.w1_fwht128());
                w2_view = QuantizedMatrix::from_external(latent, exp_hid, ent.w2_code_id, tiered_slabs[e] + ent.w2_offset, ent.w2_fwht128());
                w1_ptr = &w1_view;
                w2_ptr = &w2_view;
                apply_w1_fwht = ent.w1_fwht128();
                apply_w2_fwht = ent.w2_fwht128();
            } else if (e < params.expert_w1.size() && e < params.expert_w2.size() &&
                       !params.expert_w1[e].empty() && !params.expert_w2[e].empty()) {
                w1_ptr = &params.expert_w1[e];
                w2_ptr = &params.expert_w2[e];
                apply_w1_fwht = has_entry ? params.expert_entries[e].w1_fwht128() : w1_ptr->fwht128;
                apply_w2_fwht = has_entry ? params.expert_entries[e].w2_fwht128() : w2_ptr->fwht128;
            }

            if (w1_ptr == nullptr || w2_ptr == nullptr) {
                ++telem.cpu_miss_expert_loads;
                ++telem.unique_expert_loads;
                host_tok_idx.push_back(static_cast<int32_t>(m));
                host_exp_id.push_back(static_cast<int32_t>(e));
                host_w.push_back(topk_weights[pr]);
                std::fill_n(ws.pair_out.data() + pr * latent, latent, 0.0f);
                continue;
            }

            ++telem.gpu_expert_loads;
            ++telem.unique_expert_loads;
            const BucketItem single_item{m, r, topk_weights[pr]};
            execute_expert_tile_fused(
                *w1_ptr, *w2_ptr, apply_w1_fwht, apply_w2_fwht,
                latent, exp_hid, cfg.clamp_scale, single_opts.tile_h,
                ws.z_in.data(), &single_item, 1u,
                single_opts, e8p, codec_ops, ws, ws.pair_out.data(), cfg.experts_top_k, telem
            );
        }
    }

    std::fill_n(ws.host_partial.data(), static_cast<size_t>(M) * latent, 0.0f);
    if (!host_tok_idx.empty() && tier_hook != nullptr && tier_hook->dispatch_host_experts_fn != nullptr) {
        JoinWord jw;
        jw.arm(1u);
        tier_hook->dispatch_host_experts_fn(
            tier_hook->ctx, moe_slot,
            static_cast<uint32_t>(host_tok_idx.size()),
            host_tok_idx.data(), host_exp_id.data(), host_w.data(),
            ws.z_in.data(), ws.host_partial.data(), latent, exp_hid, &jw, 1ull
        );
        jw.wait_epoch(1ull);
    }

    compute_shared_expert_rows(
        cfg, params, x_shared, M, active_mask, e8p, codec_ops,
        ws.sh_hidden.data(), ws.u_shared.data()
    );
    finalize_moe_combine_rows(
        cfg, params, M, top_k, cfg.experts_top_k, topk_weights,
        ws.pair_out.data(), ws.host_partial.data(), ws.u_shared.data(),
        active_mask, e8p, codec_ops,
        ws.z_routed.data(), ws.z_norm.data(), ws.u_routed.data(), u_ffn
    );

    return telem;
}

// -----------------------------------------------------------------------------
// 2. `TwoStageDsaIndexer` Implementation
// -----------------------------------------------------------------------------
TwoStageDsaIndexer::TwoStageDsaIndexer(const TwoStageDsaConfig& cfg) {
    init(cfg);
}

void TwoStageDsaIndexer::init(const TwoStageDsaConfig& cfg) {
    cfg_ = cfg;
    if (cfg_.page_tokens == 0u) cfg_.page_tokens = 64u;
    if (cfg_.idx_heads == 0u) cfg_.idx_heads = 4u;
    if (cfg_.idx_dim == 0u) cfg_.idx_dim = 128u;
    reset();
}

void TwoStageDsaIndexer::reset() noexcept {
    len_ = 0u;
    ik_storage_.clear();
    page_ik_min_.clear();
    page_ik_max_.clear();
}

void TwoStageDsaIndexer::reserve_tokens(uint32_t max_tokens) {
    ik_storage_.reserve(static_cast<size_t>(max_tokens) * cfg_.idx_dim);
    const uint32_t max_pages = (max_tokens + cfg_.page_tokens - 1u) / cfg_.page_tokens;
    page_ik_min_.reserve(static_cast<size_t>(max_pages) * cfg_.idx_dim);
    page_ik_max_.reserve(static_cast<size_t>(max_pages) * cfg_.idx_dim);
}

uint32_t TwoStageDsaIndexer::num_pages() const noexcept {
    if (len_ == 0u || cfg_.page_tokens == 0u) return 0u;
    return (len_ + cfg_.page_tokens - 1u) / cfg_.page_tokens;
}

void TwoStageDsaIndexer::append_token(const float* ik_f32) {
    if (ik_f32 == nullptr) return;
    const uint32_t id   = cfg_.idx_dim;
    const uint32_t p_sz = cfg_.page_tokens;
    const uint32_t p    = len_ / p_sz;
    const uint32_t off  = len_ % p_sz;

    const size_t tok_base = static_cast<size_t>(len_) * id;
    ik_storage_.resize(tok_base + id);
    if (off == 0u) {
        page_ik_min_.resize(static_cast<size_t>(p + 1u) * id);
        page_ik_max_.resize(static_cast<size_t>(p + 1u) * id);
    }

    float* dst_tok = ik_storage_.data() + tok_base;
    float* p_min   = page_ik_min_.data() + static_cast<size_t>(p) * id;
    float* p_max   = page_ik_max_.data() + static_cast<size_t>(p) * id;

    for (uint32_t d = 0u; d < id; ++d) {
        const float v = cfg_.quantize_ik_fp8 ? fp8_e4m3_to_fp32(fp32_to_fp8_e4m3(ik_f32[d])) : ik_f32[d];
        dst_tok[d] = v;
        if (off == 0u) {
            p_min[d] = v;
            p_max[d] = v;
        } else {
            if (v < p_min[d]) p_min[d] = v;
            if (v > p_max[d]) p_max[d] = v;
        }
    }
    ++len_;
}

void TwoStageDsaIndexer::append_tokens(const float* ik_batch_f32, uint32_t count) {
    if (ik_batch_f32 == nullptr || count == 0u) return;
    reserve_tokens(len_ + count);
    for (uint32_t i = 0u; i < count; ++i) {
        append_token(ik_batch_f32 + static_cast<size_t>(i) * cfg_.idx_dim);
    }
}

void TwoStageDsaIndexer::truncate(uint32_t new_len) {
    if (new_len >= len_) return;
    len_ = new_len;
    const uint32_t id = cfg_.idx_dim;
    ik_storage_.resize(static_cast<size_t>(new_len) * id);
    const uint32_t np = num_pages();
    page_ik_min_.resize(static_cast<size_t>(np) * id);
    page_ik_max_.resize(static_cast<size_t>(np) * id);

    if (np > 0u && (new_len % cfg_.page_tokens) != 0u) {
        const uint32_t tail_p = np - 1u;
        const uint32_t s0     = tail_p * cfg_.page_tokens;
        float* p_min = page_ik_min_.data() + static_cast<size_t>(tail_p) * id;
        float* p_max = page_ik_max_.data() + static_cast<size_t>(tail_p) * id;
        std::copy_n(ik_storage_.data() + static_cast<size_t>(s0) * id, id, p_min);
        std::copy_n(ik_storage_.data() + static_cast<size_t>(s0) * id, id, p_max);
        for (uint32_t pos = s0 + 1u; pos < new_len; ++pos) {
            const float* tk = ik_storage_.data() + static_cast<size_t>(pos) * id;
            for (uint32_t d = 0u; d < id; ++d) {
                if (tk[d] < p_min[d]) p_min[d] = tk[d];
                if (tk[d] > p_max[d]) p_max[d] = tk[d];
            }
        }
    }
}

void TwoStageDsaIndexer::sync_from_dsa_kv_cache(const DsaKvCache& cache) {
    cfg_.idx_dim = cache.idx_dim;
    reset();
    reserve_tokens(cache.len);
    std::vector<float> tmp_ik(cache.idx_dim, 0.0f);
    for (uint32_t pos = 0u; pos < cache.len; ++pos) {
        const uint32_t p_idx = pos / kDsaKvPageTokens;
        const uint32_t t_idx = pos % kDsaKvPageTokens;
        const uint8_t* raw = cache.pages[p_idx].ik_fp8.data() + static_cast<size_t>(t_idx) * cache.idx_dim;
        for (uint32_t d = 0u; d < cache.idx_dim; ++d) {
            tmp_ik[d] = fp8_e4m3_to_fp32(raw[d]);
        }
        append_token(tmp_ik.data());
    }
}

float TwoStageDsaIndexer::page_upper_bound(
    uint32_t     page_idx,
    const float* iq_f32,
    const float* w_idx,
    float*       out_abs_err_bound
) const noexcept {
    if (iq_f32 == nullptr || page_idx >= num_pages()) {
        if (out_abs_err_bound != nullptr) *out_abs_err_bound = 0.0f;
        return 0.0f;
    }
    const uint32_t H   = cfg_.idx_heads;
    const uint32_t id  = cfg_.idx_dim;
    const float*   mn  = page_ik_min_.data() + static_cast<size_t>(page_idx) * id;
    const float*   mx  = page_ik_max_.data() + static_cast<size_t>(page_idx) * id;

    double ub_total    = 0.0;
    double abs_err_acc = 0.0;
    for (uint32_t h = 0u; h < H; ++h) {
        const float* qh = iq_f32 + static_cast<size_t>(h) * id;
        const float  wh = (w_idx != nullptr) ? w_idx[h] : 1.0f;
        double dot_b = 0.0;
        double abs_b = 0.0;
        if (wh >= 0.0f) {
            for (uint32_t d = 0u; d < id; ++d) {
                const double qv   = static_cast<double>(qh[d]);
                const double term = (qv >= 0.0) ? (qv * static_cast<double>(mx[d]))
                                                : (qv * static_cast<double>(mn[d]));
                dot_b += term;
                abs_b += std::fabs(term);
            }
        } else {
            for (uint32_t d = 0u; d < id; ++d) {
                const double qv   = static_cast<double>(qh[d]);
                const double term = (qv >= 0.0) ? (qv * static_cast<double>(mn[d]))
                                                : (qv * static_cast<double>(mx[d]));
                dot_b += term;
                abs_b += std::fabs(term);
            }
        }
        // Account for float32 summation ULP rounding inside Stage 2 exact dot
        const double head_ulp = abs_b * (static_cast<double>(id) * 1.5e-7) + 1e-7;
        const double relu_b   = std::max(0.0, dot_b + (wh >= 0.0f ? head_ulp : -head_ulp));
        ub_total += static_cast<double>(wh) * relu_b;
        abs_err_acc += std::fabs(static_cast<double>(wh)) * head_ulp;
    }

    if (out_abs_err_bound != nullptr) {
        *out_abs_err_bound = static_cast<float>(abs_err_acc + 1e-6);
    }
    return static_cast<float>(ub_total);
}

float TwoStageDsaIndexer::exact_token_score(
    uint32_t     pos,
    const float* iq_f32,
    const float* w_idx
) const noexcept {
    if (iq_f32 == nullptr || pos >= len_) return 0.0f;
    const uint32_t H  = cfg_.idx_heads;
    const uint32_t id = cfg_.idx_dim;
    const float*   ik = ik_storage_.data() + static_cast<size_t>(pos) * id;

    float total = 0.0f;
    for (uint32_t h = 0u; h < H; ++h) {
        const float* qh = iq_f32 + static_cast<size_t>(h) * id;
        float dot = 0.0f;
        for (uint32_t d = 0u; d < id; ++d) {
            dot += qh[d] * ik[d];
        }
        const float relu_d = (dot > 0.0f) ? dot : 0.0f;
        total += (w_idx != nullptr) ? (w_idx[h] * relu_d) : relu_d;
    }
    return total;
}

TwoStageDsaResult TwoStageDsaIndexer::select_topk_two_stage(
    gpu::Stream& stream,
    const float* iq_f32,
    uint32_t     topk,
    const float* w_idx,
    uint32_t     visible_len
) const {
    TwoStageDsaResult out{};
    const uint32_t n_vis = std::min(visible_len, len_);
    out.telemetry.kv_len = n_vis;
    out.telemetry.topk   = topk;
    if (n_vis == 0u || topk == 0u || iq_f32 == nullptr) {
        return out;
    }

    const uint32_t p_sz        = cfg_.page_tokens;
    const uint32_t pages_total = (n_vis + p_sz - 1u) / p_sz;
    out.telemetry.pages_total  = pages_total;

    stream.enqueue([&]() {
        const uint32_t k_target = std::min(topk, n_vis);

        struct MinHeapCmp {
            bool operator()(const DsaScorePos& a, const DsaScorePos& b) const noexcept {
                // Worst element at top(): lowest score, or larger pos on exact tie
                if (a.score != b.score) return a.score > b.score;
                return a.pos < b.pos;
            }
        };
        std::priority_queue<DsaScorePos, std::vector<DsaScorePos>, MinHeapCmp> heap;

        auto push_candidate = [&](uint32_t pos, float score) {
            if (heap.size() < k_target) {
                heap.push(DsaScorePos{score, pos});
            } else {
                const DsaScorePos& worst = heap.top();
                if (score > worst.score || (score == worst.score && pos < worst.pos)) {
                    heap.pop();
                    heap.push(DsaScorePos{score, pos});
                }
            }
        };

        if (n_vis <= topk) {
            out.telemetry.pages_scored = pages_total;
            out.telemetry.pages_pruned = 0u;
            out.telemetry.pruned_pct   = 0.0;
            for (uint32_t pos = 0u; pos < n_vis; ++pos) {
                push_candidate(pos, exact_token_score(pos, iq_f32, w_idx));
            }
        } else {
            const uint32_t full_pages = n_vis / p_sz;
            const bool     has_tail   = (n_vis % p_sz) != 0u;
            uint32_t       pages_scored = 0u;

            // Always score the partial tail page first (recent context seed)
            if (has_tail) {
                const uint32_t tail_p = full_pages;
                const uint32_t s0     = tail_p * p_sz;
                for (uint32_t pos = s0; pos < n_vis; ++pos) {
                    push_candidate(pos, exact_token_score(pos, iq_f32, w_idx));
                }
                ++pages_scored;
            }

            // Stage 1: Compute provably 0-false-negative bounding-envelope UB(t, p) per full page
            struct PageUb {
                uint32_t page;
                float    ub_safe;
            };
            std::vector<PageUb> page_ubs;
            page_ubs.reserve(full_pages);
            const uint32_t H_idx = cfg_.idx_heads;
            const uint32_t D_idx = cfg_.idx_dim;
#if (defined(__CUDACC__) || defined(__HIPCC__)) && !defined(NEMOCHONK_SIM_GPU)
            // Real device Stage 1 (`dsa_stage1_page_ub_kernel`, bit-identical to
            // `page_upper_bound`), one thread per full page.
            if (full_pages > 0u) {
                std::vector<float> ub_d(full_pages, 0.0f), err_d(full_pages, 0.0f);
                devstage::Stager sg(stream.native_handle());
                const float* d_iq = sg.in(iq_f32, static_cast<size_t>(H_idx) * D_idx);
                const float* d_w  = sg.in(w_idx, H_idx);
                const float* d_mn = sg.in(page_ik_min_.data(), static_cast<size_t>(full_pages) * D_idx);
                const float* d_mx = sg.in(page_ik_max_.data(), static_cast<size_t>(full_pages) * D_idx);
                float*       d_ub = sg.out(ub_d.data(), full_pages);
                float*       d_er = sg.out(err_d.data(), full_pages);
                if (sg.ok()) {
                    dev::dsa_stage1_page_ub_kernel<<<(full_pages + 127u) / 128u, 128u, 0, stream.native_handle()>>>(
                        d_iq, d_w, d_mn, d_mx, d_ub, d_er, full_pages, H_idx, D_idx);
                }
                const bool ok = sg.finish("dsa_stage1_page_ub_kernel");
                gpu::note_device_launch(ok);
                if (ok) {
                    for (uint32_t p = 0u; p < full_pages; ++p) page_ubs.push_back(PageUb{p, ub_d[p] + err_d[p]});
                }
            }
#endif
            for (uint32_t p = 0u; p < full_pages && page_ubs.size() < full_pages; ++p) {
                float abs_err = 0.0f;
                const float ub = page_upper_bound(p, iq_f32, w_idx, &abs_err);
                page_ubs.push_back(PageUb{p, ub + abs_err});
            }

            // Descending-UB order with reverse-recency (larger page index) tie-breaking
            std::sort(page_ubs.begin(), page_ubs.end(), [](const PageUb& a, const PageUb& b) {
                if (a.ub_safe != b.ub_safe) return a.ub_safe > b.ub_safe;
                return a.page > b.page;
            });

            // Fast initial seed `K_pages = ceil(topk / 64) + margin`, then dynamic pruning
            const uint32_t k_seed_pages = std::min(
                full_pages, ((k_target + p_sz - 1u) / p_sz) + cfg_.seed_margin_pages
            );

            // Exact Stage-2 scores per full page: precomputed on the device in two launches
            // (seed pages, then every page whose bound still reaches the post-seed K-th
            // score: a superset of what the pruning loop below visits), else on the host.
            std::vector<float>   page_scores;
            std::vector<uint8_t> page_have(full_pages, 0u);
#if (defined(__CUDACC__) || defined(__HIPCC__)) && !defined(NEMOCHONK_SIM_GPU)
            page_scores.assign(static_cast<size_t>(full_pages) * p_sz, 0.0f);
            auto score_pages_device = [&](uint32_t idx0, uint32_t idx1) {
                if (idx1 <= idx0) return;
                std::vector<uint32_t> pages;
                pages.reserve(idx1 - idx0);
                for (uint32_t i = idx0; i < idx1; ++i) pages.push_back(page_ubs[i].page);
                const uint32_t n_sp = static_cast<uint32_t>(pages.size());
                std::vector<float> sc(static_cast<size_t>(n_sp) * p_sz, 0.0f);
                devstage::Stager sg(stream.native_handle());
                const float*    d_iq = sg.in(iq_f32, static_cast<size_t>(H_idx) * D_idx);
                const float*    d_w  = sg.in(w_idx, H_idx);
                const float*    d_ik = sg.in(ik_storage_.data(), static_cast<size_t>(full_pages) * p_sz * D_idx);
                const uint32_t* d_sp = sg.in(pages.data(), pages.size());
                float*          d_sc = sg.out(sc.data(), sc.size());
                if (sg.ok() && p_sz <= 1024u) {
                    dev::dsa_stage2_exact_page_kernel<<<n_sp, p_sz, 0, stream.native_handle()>>>(
                        d_iq, d_w, d_ik, d_sp, n_sp, p_sz, full_pages * p_sz, H_idx, D_idx, d_sc);
                } else {
                    sg.fail();
                }
                const bool ok = sg.finish("dsa_stage2_exact_page_kernel");
                gpu::note_device_launch(ok);
                if (!ok) return;
                for (uint32_t i = 0u; i < n_sp; ++i) {
                    std::copy_n(sc.data() + static_cast<size_t>(i) * p_sz, p_sz,
                                page_scores.data() + static_cast<size_t>(pages[i]) * p_sz);
                    page_have[pages[i]] = 1u;
                }
            };
            score_pages_device(0u, k_seed_pages);
            bool pass2_done = false;
#endif

            for (uint32_t idx = 0u; idx < full_pages; ++idx) {
                const PageUb& pu = page_ubs[idx];
                if (idx >= k_seed_pages && heap.size() >= k_target && pu.ub_safe < heap.top().score) {
                    // Every subsequent page in descending-UB order also has `ub_safe < kth_exact_score`.
                    break;
                }
#if (defined(__CUDACC__) || defined(__HIPCC__)) && !defined(NEMOCHONK_SIM_GPU)
                if (idx >= k_seed_pages && !pass2_done) {
                    pass2_done = true;
                    uint32_t idx_end = full_pages;
                    if (heap.size() >= k_target) {
                        const float kth = heap.top().score;
                        idx_end = idx;
                        while (idx_end < full_pages && !(page_ubs[idx_end].ub_safe < kth)) ++idx_end;
                    }
                    score_pages_device(idx, idx_end);
                }
#endif
                const uint32_t s0 = pu.page * p_sz;
                const uint32_t s1 = s0 + p_sz;
                if (page_have[pu.page] != 0u) {
                    for (uint32_t pos = s0; pos < s1; ++pos) {
                        push_candidate(pos, page_scores[static_cast<size_t>(pos)]);
                    }
                } else {
                    for (uint32_t pos = s0; pos < s1; ++pos) {
                        push_candidate(pos, exact_token_score(pos, iq_f32, w_idx));
                    }
                }
                ++pages_scored;
            }

            out.telemetry.pages_scored = pages_scored;
            out.telemetry.pages_pruned = (pages_total >= pages_scored) ? (pages_total - pages_scored) : 0u;
            out.telemetry.pruned_pct   = (pages_total > 0u)
                ? (100.0 * static_cast<double>(out.telemetry.pages_pruned) / static_cast<double>(pages_total))
                : 0.0;
        }

        out.ranked.resize(heap.size());
        for (size_t i = heap.size(); i > 0u; --i) {
            out.ranked[i - 1u] = heap.top();
            heap.pop();
        }
        // Ensure canonical (score desc, pos asc) order
        std::sort(out.ranked.begin(), out.ranked.end(), [](const DsaScorePos& a, const DsaScorePos& b) {
            if (a.score != b.score) return a.score > b.score;
            return a.pos < b.pos;
        });

        out.indices_by_rank.resize(out.ranked.size());
        out.indices_sorted_asc.resize(out.ranked.size());
        for (size_t i = 0u; i < out.ranked.size(); ++i) {
            const int32_t p = static_cast<int32_t>(out.ranked[i].pos);
            out.indices_by_rank[i]    = p;
            out.indices_sorted_asc[i] = p;
        }
        std::sort(out.indices_sorted_asc.begin(), out.indices_sorted_asc.end());
    });

    return out;
}

TwoStageDsaResult TwoStageDsaIndexer::select_topk_bruteforce(
    const float* iq_f32,
    uint32_t     topk,
    const float* w_idx,
    uint32_t     visible_len
) const {
    TwoStageDsaResult out{};
    const uint32_t n_vis = std::min(visible_len, len_);
    out.telemetry.kv_len       = n_vis;
    out.telemetry.topk         = topk;
    out.telemetry.pages_total  = (n_vis > 0u) ? ((n_vis + cfg_.page_tokens - 1u) / cfg_.page_tokens) : 0u;
    out.telemetry.pages_scored = out.telemetry.pages_total;
    out.telemetry.pages_pruned = 0u;
    out.telemetry.pruned_pct   = 0.0;

    if (n_vis == 0u || topk == 0u || iq_f32 == nullptr) return out;

    const uint32_t k_target = std::min(topk, n_vis);
    std::vector<DsaScorePos> all_scores(n_vis);
    for (uint32_t pos = 0u; pos < n_vis; ++pos) {
        all_scores[pos] = DsaScorePos{exact_token_score(pos, iq_f32, w_idx), pos};
    }

    std::partial_sort(
        all_scores.begin(),
        all_scores.begin() + static_cast<ptrdiff_t>(k_target),
        all_scores.end(),
        [](const DsaScorePos& a, const DsaScorePos& b) {
            if (a.score != b.score) return a.score > b.score;
            return a.pos < b.pos;
        }
    );
    all_scores.resize(k_target);

    out.ranked = std::move(all_scores);
    out.indices_by_rank.resize(k_target);
    out.indices_sorted_asc.resize(k_target);
    for (uint32_t i = 0u; i < k_target; ++i) {
        const int32_t p = static_cast<int32_t>(out.ranked[i].pos);
        out.indices_by_rank[i]    = p;
        out.indices_sorted_asc[i] = p;
    }
    std::sort(out.indices_sorted_asc.begin(), out.indices_sorted_asc.end());
    return out;
}

// -----------------------------------------------------------------------------
// 3. `BlackwellMxfp4BlockScaleGemm` Implementation
// -----------------------------------------------------------------------------
bool BlackwellMxfp4BlockScaleGemm::arch_supports_mxf4_block_scale(TargetArchFamily arch) noexcept {
    return arch == TargetArchFamily::CudaBlackwellSm100_120 ||
           arch == TargetArchFamily::CudaDgxSparkSm121 ||
           arch == TargetArchFamily::HipCdna4Gfx950 ||
           arch == TargetArchFamily::HostSimGpu;
}

bool BlackwellMxfp4BlockScaleGemm::arch_supports_tma_pingpong(TargetArchFamily arch) noexcept {
    return arch == TargetArchFamily::CudaHopperSm90a ||
           arch == TargetArchFamily::CudaBlackwellSm100_120 ||
           arch == TargetArchFamily::CudaDgxSparkSm121;
}

void BlackwellMxfp4BlockScaleGemm::quantize_activations_mxfp8_ue8m0(
    const float* A_f32,
    uint32_t     M,
    uint32_t     K,
    uint8_t*     out_e4m3,
    uint8_t*     out_ue8m0
) noexcept {
    if (!A_f32 || !out_e4m3 || !out_ue8m0 || (K % kMxfp4BlockWeights) != 0u) return;
    const uint32_t k_blk = K / kMxfp4BlockWeights;

    for (uint32_t m = 0u; m < M; ++m) {
        const float* a_row = A_f32    + static_cast<size_t>(m) * K;
        uint8_t*     q_row = out_e4m3 + static_cast<size_t>(m) * K;
        uint8_t*     s_row = out_ue8m0 + static_cast<size_t>(m) * k_blk;

        for (uint32_t b = 0u; b < k_blk; ++b) {
            const float* xb = a_row + b * 32u;
            uint8_t*     qb = q_row + b * 32u;

            float amax = 0.0f;
            for (uint32_t i = 0u; i < 32u; ++i) {
                amax = std::max(amax, std::fabs(xb[i]));
            }
            if (amax == 0.0f) {
                s_row[b] = 0u;
                std::memset(qb, 0, 32u);
                continue;
            }
            // Choose UE8M0 scale so `amax / scale` lands in `(128, 256]`, preserving full normal E4M3 mantissa bits
            int e_a = static_cast<int>(std::ceil(std::log2(std::max(amax, 1e-30f) / 256.0f)) + 127.0f);
            e_a = std::clamp(e_a, 0, 254);
            const float sc     = std::ldexp(1.0f, e_a - 127);
            const float inv_sc = 1.0f / std::max(sc, 1e-38f);
            s_row[b] = static_cast<uint8_t>(e_a);
            for (uint32_t i = 0u; i < 32u; ++i) {
                qb[i] = fp32_to_fp8_e4m3(xb[i] * inv_sc);
            }
        }
    }
}

BlackwellGemmTelemetry BlackwellMxfp4BlockScaleGemm::gemm(
    gpu::Stream&                stream,
    const uint8_t*              w_mxfp4_planar,
    const float*                A_f32,
    float*                      C_f32,
    uint32_t                    M,
    uint32_t                    N,
    uint32_t                    K,
    const BlackwellGemmOptions& opts
) {
    BlackwellGemmTelemetry telem{};
    telem.M           = M;
    telem.N           = N;
    telem.K           = K;
    telem.k_blocks_32 = K / kMxfp4BlockWeights;

    if (!w_mxfp4_planar || !A_f32 || !C_f32 || M == 0u || N == 0u || (K % kMxfp4BlockWeights) != 0u) {
        return telem;
    }

    const bool use_blackwell =
        (M >= opts.m_blackwell_threshold) &&
        ((K % 64u) == 0u) &&
        arch_supports_mxf4_block_scale(opts.target_arch);
    const bool use_hopper_tma =
        !use_blackwell &&
        opts.enable_hopper_tma_pingpong &&
        (opts.target_arch == TargetArchFamily::CudaHopperSm90a);

    if (use_blackwell) {
        telem.path              = GemmExecPath::BlackwellMxfp4BlockScale;
        telem.used_tma_pingpong = opts.enable_hopper_tma_pingpong;
    } else if (use_hopper_tma) {
        telem.path              = GemmExecPath::HopperTmaPingPongInt8;
        telem.used_tma_pingpong = true;
    } else {
        telem.path              = GemmExecPath::Int8Isomorphism2xE2m1;
        telem.used_tma_pingpong = false;
    }

#if (defined(__CUDACC__) || defined(__HIPCC__)) && !defined(NEMOCHONK_SIM_GPU)
    const auto native_st = stream.native_handle();
#endif
    stream.enqueue([=]() {
        const uint32_t k_half  = K / 2u;
        const uint32_t k_blk   = K / 32u;
        const uint8_t* w_nib   = w_mxfp4_planar;
        const uint8_t* w_scale = w_mxfp4_planar + static_cast<size_t>(N) * k_half;

        if (use_blackwell) {
            std::vector<uint8_t> a_e4m3(static_cast<size_t>(M) * K, 0u);
            std::vector<uint8_t> a_ue8m0(static_cast<size_t>(M) * k_blk, 0u);
            quantize_activations_mxfp8_ue8m0(A_f32, M, K, a_e4m3.data(), a_ue8m0.data());

#if (defined(__CUDACC__) || defined(__HIPCC__)) && !defined(NEMOCHONK_SIM_GPU)
            // Real device tile kernel (scalar shared-memory MXFP4 x MXFP8 path; the native
            // mxf8f6f4 MMA and TMA branches need NEMOCHONK_ENABLE_PTX_MXF4 / _TMA, off here).
            {
                devstage::Stager sg(native_st);
                const uint8_t* d_wn = sg.in(w_nib, static_cast<size_t>(N) * k_half);
                const uint8_t* d_ws = sg.in(w_scale, static_cast<size_t>(N) * k_blk);
                const uint8_t* d_aq = sg.in(a_e4m3.data(), a_e4m3.size());
                const uint8_t* d_as = sg.in(a_ue8m0.data(), a_ue8m0.size());
                float*         d_c  = sg.out(C_f32, static_cast<size_t>(M) * N);
                if (sg.ok()) {
                    const dim3 grid((N + 7u) / 8u, (M + 15u) / 16u);
                    dev::blackwell_mxfp4_mxfp8_block_scale_gemm_kernel<<<grid, 128u, 0, native_st>>>(
                        d_wn, d_ws, d_aq, d_as, d_c, M, N, K);
                }
                const bool ok = sg.finish("blackwell_mxfp4_mxfp8_block_scale_gemm_kernel");
                gpu::note_device_launch(ok);
                if (ok) return;
            }
#endif

            // Tile shape m16n8k64 (2 x 32-element UE8M0 blocks per k64 step)
            std::fill_n(C_f32, static_cast<size_t>(M) * N, 0.0f);
            for (uint32_t m0 = 0u; m0 < M; m0 += 16u) {
                const uint32_t m1 = std::min(M, m0 + 16u);
                for (uint32_t n0 = 0u; n0 < N; n0 += 8u) {
                    const uint32_t n1 = std::min(N, n0 + 8u);
                    for (uint32_t k0 = 0u; k0 < K; k0 += 64u) {
                        const uint32_t b0 = k0 / 32u;
                        for (uint32_t m = m0; m < m1; ++m) {
                            const uint8_t* am_q = a_e4m3.data()  + static_cast<size_t>(m) * K;
                            const uint8_t* am_s = a_ue8m0.data() + static_cast<size_t>(m) * k_blk;
                            for (uint32_t n = n0; n < n1; ++n) {
                                const uint8_t* wn = w_nib   + static_cast<size_t>(n) * k_half;
                                const uint8_t* ws = w_scale + static_cast<size_t>(n) * k_blk;
                                float tile_sum = 0.0f;
                                for (uint32_t sub = 0u; sub < 2u; ++sub) {
                                    const uint32_t b  = b0 + sub;
                                    const float    sa = ue8m0_to_scale(am_s[b]);
                                    const float    sw = ue8m0_to_scale(ws[b]);
                                    const uint8_t* aq = am_q + b * 32u;
                                    const uint8_t* wb = wn   + b * 16u;
                                    float bsum = 0.0f;
                                    for (uint32_t j = 0u; j < 16u; ++j) {
                                        const uint8_t bv = wb[j];
                                        bsum += kMxfp4E2m1Lut[bv & 0x0Fu] * fp8_e4m3_to_fp32(aq[2u * j + 0u])
                                              + kMxfp4E2m1Lut[(bv >> 4) & 0x0Fu] * fp8_e4m3_to_fp32(aq[2u * j + 1u]);
                                    }
                                    tile_sum += (sa * sw) * bsum;
                                }
                                C_f32[static_cast<size_t>(m) * N + n] += tile_sum;
                            }
                        }
                    }
                }
            }
            return;
        }

        // Fallback: 0.0-ULP `2 * E2M1` INT8 isomorphism with Q8_1 (`BlockQ8_1_G32`) + `dp4a_s32`
        std::vector<BlockQ8_1_G32> a_q8(static_cast<size_t>(M) * k_blk);
        for (uint32_t m = 0u; m < M; ++m) {
            quantize_row_q8_1_g32(
                A_f32 + static_cast<size_t>(m) * K,
                a_q8.data() + static_cast<size_t>(m) * k_blk,
                K
            );
        }

#if (defined(__CUDACC__) || defined(__HIPCC__)) && !defined(NEMOCHONK_SIM_GPU)
        // Real device INT8-isomorphism kernel (dp4a), bit-identical to the host loop below
        {
            devstage::Stager sg(native_st);
            const uint8_t*       d_wn = sg.in(w_nib, static_cast<size_t>(N) * k_half);
            const uint8_t*       d_ws = sg.in(w_scale, static_cast<size_t>(N) * k_blk);
            const BlockQ8_1_G32* d_aq = sg.in(a_q8.data(), a_q8.size());
            float*               d_c  = sg.out(C_f32, static_cast<size_t>(M) * N);
            if (sg.ok()) {
                const dim3 grid((N + 127u) / 128u, M);
                dev::mxfp4_int8_iso_gemm_kernel<<<grid, 128u, 0, native_st>>>(d_wn, d_ws, d_aq, d_c, M, N, K);
            }
            const bool ok = sg.finish("mxfp4_int8_iso_gemm_kernel");
            gpu::note_device_launch(ok);
            if (ok) return;
        }
#endif

        for (uint32_t m = 0u; m < M; ++m) {
            const BlockQ8_1_G32* aq = a_q8.data() + static_cast<size_t>(m) * k_blk;
            for (uint32_t n = 0u; n < N; ++n) {
                const uint8_t* wn = w_nib   + static_cast<size_t>(n) * k_half;
                const uint8_t* ws = w_scale + static_cast<size_t>(n) * k_blk;
                float acc = 0.0f;
                for (uint32_t b = 0u; b < k_blk; ++b) {
                    const BlockQ8_1_G32& xb = aq[b];
                    if (xb.d == 0.0f) continue;
                    const float half_sc = (ws[b] == 255u)
                        ? std::numeric_limits<float>::quiet_NaN()
                        : std::ldexp(1.0f, static_cast<int>(ws[b]) - 128);
                    const uint8_t* wb = wn + static_cast<size_t>(b) * 16u;
                    int32_t isum = 0;
                    for (uint32_t j = 0u; j < 16u; j += 2u) {
                        const uint16_t nib4 = static_cast<uint16_t>(wb[j]) |
                                              (static_cast<uint16_t>(wb[j + 1u]) << 8);
                        const uint32_t w_s8x4 = arch::unpack_4xe2m1_to_s8x4_prmt3(nib4);
                        int32_t x_s8x4 = 0;
                        std::memcpy(&x_s8x4, xb.qs + 2u * j, sizeof(int32_t));
                        isum = gpu::dp4a_s32(static_cast<int32_t>(w_s8x4), x_s8x4, isum);
                    }
                    acc += (half_sc * xb.d) * static_cast<float>(isum);
                }
                C_f32[static_cast<size_t>(m) * N + n] = acc;
            }
        }
    });

    return telem;
}

void BlackwellMxfp4BlockScaleGemm::reference_fp32_dequant_gemm(
    const uint8_t* w_mxfp4_planar,
    const float*   A_f32,
    float*         C_f32,
    uint32_t       M,
    uint32_t       N,
    uint32_t       K
) noexcept {
    if (!w_mxfp4_planar || !A_f32 || !C_f32 || M == 0u || N == 0u || (K % kMxfp4BlockWeights) != 0u) return;
    std::vector<float> w_f32(static_cast<size_t>(N) * K, 0.0f);
    dequant_matrix(w_mxfp4_planar, N, K, CODEC_MXFP4, w_f32.data(), nullptr);
    for (uint32_t m = 0u; m < M; ++m) {
        const float* am = A_f32 + static_cast<size_t>(m) * K;
        for (uint32_t n = 0u; n < N; ++n) {
            const float* wn = w_f32.data() + static_cast<size_t>(n) * K;
            float acc = 0.0f;
            for (uint32_t k = 0u; k < K; ++k) {
                acc += am[k] * wn[k];
            }
            C_f32[static_cast<size_t>(m) * N + n] = acc;
        }
    }
}

} // namespace strata::nemochonk
