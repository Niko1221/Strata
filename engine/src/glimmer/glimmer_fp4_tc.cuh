#pragma once
// engine/src/glimmer/glimmer_fp4_tc.cuh
// Clean-room MIT Blackwell (sm_120a / sm_121a) native NVFP4 (qtype 40) Tensor Core GEMM.
//
// MIT License
// Copyright (c) 2026 Niko1221 and the Strata contributors
//
// Uses PTX ISA 8.7+ block-scaled FP4 matrix multiply-accumulate:
//   mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3
// over native 36-byte NVFP4 weight blocks (4B UE4M3 scales + 32B split-half E2M1x2 nibbles / 64 values).
// Quantizes FP32 activations directly into 48-byte 16B-aligned ACT_BLK blocks (zero FP16 intermediate),
// streams with cp.async.cg + ldmatrix.x4, and applies nvfp4_scale inline at store with 0 register spills.

#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12080)
#include <cuda_fp4.h>
#define GLIMMER_FP4_TC_HAS_TOOLKIT 1
#else
#define GLIMMER_FP4_TC_HAS_TOOLKIT 0
#endif

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace strata::glimmer::fp4tc {

inline constexpr int kStepK = 64;
inline constexpr int kWeightBlkBytes = 36;
inline constexpr int kActBlkBytes = 48; // 32B split-half E2M1 + 4B UE4M3 + 4B float g_blk + 8B pad

namespace detail {

constexpr int kNt = 256;      // 8 warps: wf in 0..1 (64 output rows), wn in 0..3 (16 tokens)
constexpr int kBm = 128;      // output rows (N) per CTA
constexpr int kBn = 64;       // tokens (T) per CTA
constexpr int kWStride = 48;  // 32B qs + 16B pad (conflict-free ldmatrix.x4)
constexpr int kAStride = 48;

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200) && (__CUDA_ARCH__ < 1300) && \
    (defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL) || \
     defined(__CUDA_ARCH_SPECIFIC__) || defined(__CUDA_ARCH_FAMILY_SPECIFIC__)) && GLIMMER_FP4_TC_HAS_TOOLKIT
#define GLIMMER_FP4_TC_DEV 1
#else
#define GLIMMER_FP4_TC_DEV 0
#endif

__device__ __forceinline__ uint32_t ld32_unaligned(const uint8_t* p) {
    if ((reinterpret_cast<uintptr_t>(p) & 1u) == 0u) {
        const uint16_t lo = __ldg(reinterpret_cast<const uint16_t*>(p));
        const uint16_t hi = __ldg(reinterpret_cast<const uint16_t*>(p + 2));
        return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
    }
    return static_cast<uint32_t>(__ldg(p)) |
           (static_cast<uint32_t>(__ldg(p + 1)) << 8) |
           (static_cast<uint32_t>(__ldg(p + 2)) << 16) |
           (static_cast<uint32_t>(__ldg(p + 3)) << 24);
}

__device__ __forceinline__ uint32_t ld32_fast(const uint8_t* p, bool aligned4) {
    return aligned4 ? __ldg(reinterpret_cast<const uint32_t*>(p)) : ld32_unaligned(p);
}

#if GLIMMER_FP4_TC_DEV

__device__ __forceinline__ uint32_t smem_u32(const void* p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void cp16_async(void* dst_smem, const void* src_glob) {
    const uint32_t d = smem_u32(dst_smem);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(d), "l"(src_glob) : "memory");
}

__device__ __forceinline__ void cp_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

__device__ __forceinline__ void cp_wait0() {
    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
}

__device__ __forceinline__ void ldsm4(uint32_t (&r)[4], const void* src_smem) {
    const uint32_t a = smem_u32(src_smem);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(a));
}

__device__ __forceinline__ void mma_nvfp4_m16n8k64(float (&d)[4], const uint32_t (&a)[4],
                                                   uint32_t b0, uint32_t b1,
                                                   uint32_t sfa, uint32_t sfb) {
    asm volatile(
        "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, "
        "%10, {0, 0}, %11, {0, 0};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(sfa), "r"(sfb));
}

__device__ __forceinline__ uint8_t encode_ue4m3(float x, float& decoded_scale) {
    if (!(x > 0.0f)) {
        decoded_scale = 0.0f;
        return 0u;
    }
    const float clamped = fminf(x, 448.0f);
    const __nv_fp8_e4m3 fp8(clamped);
    decoded_scale = static_cast<float>(fp8);
    return fp8.__x;
}

__device__ __forceinline__ uint8_t pack_e2m1x2(float v_lo, float v_hi) {
    const __nv_fp4x2_e2m1 q2(make_float2(v_lo, v_hi));
    return q2.__x;
}

#endif // GLIMMER_FP4_TC_DEV

// Direct FP32 [T, K] -> split-half NVFP4 48B ACT_BLK quantizer (zero FP16 intermediate).
// 1 warp per 64-element block (8 warps / 256 threads per CTA), grid-strided for arbitrary T * K.
__global__ void __launch_bounds__(256) k_quant_f32_to_nvfp4(
    const float* __restrict__ x_f32, int64_t nblk, uint8_t* __restrict__ act_buf) {
#if GLIMMER_FP4_TC_DEV
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int sub  = lane >> 3; // 0..3: four 16-element sub-blocks
    const int j    = lane & 7;  // 0..7: split-half pair (j, j + 8)
    const int64_t stride = static_cast<int64_t>(gridDim.x) * 8;

    for (int64_t w = static_cast<int64_t>(blockIdx.x) * 8 + (threadIdx.x >> 5); w < nblk; w += stride) {
        const float* xb = x_f32 + w * kStepK;
        const float r0 = __ldg(xb + 16 * sub + j);
        const float r1 = __ldg(xb + 16 * sub + 8 + j);
        const float v0 = isfinite(r0) ? r0 : 0.0f;
        const float v1 = isfinite(r1) ? r1 : 0.0f;

        float am_sub = fmaxf(fabsf(v0), fabsf(v1));
#pragma unroll
        for (int o = 1; o < 8; o <<= 1) {
            am_sub = fmaxf(am_sub, __shfl_xor_sync(0xffffffffu, am_sub, o));
        }

        float am_64 = fmaxf(am_sub, __shfl_xor_sync(0xffffffffu, am_sub, 8));
        am_64 = fmaxf(am_64, __shfl_xor_sync(0xffffffffu, am_64, 16));

        const float g_blk = (am_64 > 0.0f && isfinite(am_64)) ? (am_64 * (1.0f / (6.0f * 448.0f))) : 0.0f;
        float s_sub = 0.0f;
        const float ratio = (g_blk > 0.0f && isfinite(g_blk)) ? (am_sub / (g_blk * 6.0f)) : 0.0f;
        const uint8_t d_code = encode_ue4m3(isfinite(ratio) ? ratio : 0.0f, s_sub);
        const float denom = g_blk * s_sub;
        const float inv = (denom > 0.0f && isfinite(denom)) ? (1.0f / denom) : 0.0f;
        const float q0 = v0 * inv;
        const float q1 = v1 * inv;

        uint8_t* out = act_buf + w * kActBlkBytes;
        out[lane] = pack_e2m1x2(isfinite(q0) ? q0 : 0.0f, isfinite(q1) ? q1 : 0.0f);
        if (j == 0) out[32 + sub] = d_code;
        if (lane == 0) *reinterpret_cast<float*>(out + 36) = g_blk;
    }
#else
    (void)x_f32; (void)nblk; (void)act_buf;
#endif
}

// Coalesced Blackwell mxf4nvf4 dense GEMM: Y[T, N] = beta * Y + nvfp4_scale * (X_fp4 @ W_nvfp4^T).
// Grid: (ceil(T / 64), min(65535, ceil(N / 128))), Block: 256 (8 warps, 20.5 KiB SMEM, 0 spills).
__global__ void __launch_bounds__(kNt, 2) k_gemm_nvfp4_tc(
    const uint8_t* __restrict__ w_base,
    const uint8_t* __restrict__ x_act,
    float* __restrict__ y_f32,
    int N, int T, int K, int ldy, float nvfp4_scale, float beta) {
#if GLIMMER_FP4_TC_DEV
    __shared__ alignas(16) uint8_t s_wqs[2][kBm * kWStride]; // 2 * 6,144 = 12,288 B
    __shared__ alignas(16) uint8_t s_aqs[2][kBn * kAStride]; // 2 * 3,072 =  6,144 B
    __shared__ uint32_t s_wsc[2][kBm];                       // 2 *   512 =  1,024 B
    __shared__ uint32_t s_asc[2][kBn];                       // 2 *   256 =    512 B
    __shared__ float s_agb[2][kBn];                          // 2 *   256 =    512 B (total 20,480 B)

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wf = warp >> 2;  // 0..1: 64 output rows each
    const int wn = warp & 3;   // 0..3: 16 tokens each
    const int nb0 = 16 * wn;
    const int g = lane >> 2;
    const int tig = lane & 3;
    const int lm = lane >> 3;
    const int l8 = lane & 7;
    const int tidx_a = g + (tig & 1) * 8;

    const int rl = tid >> 3;   // 0..31: row offset in 32-row group
    const int lc = tid & 7;    // 0..7: 8 lanes load 32 contiguous qs bytes

    const int t0 = static_cast<int>(blockIdx.x) * kBn;
    const int ntoks = min(kBn, T - t0);
    if (ntoks <= 0) return;

    const int ns = K / kStepK;
    const size_t w_row_bytes = static_cast<size_t>(ns) * kWeightBlkBytes;
    const size_t a_row_bytes = static_cast<size_t>(ns) * kActBlkBytes;
    const bool aligned4 = ((reinterpret_cast<uintptr_t>(w_base) & 3u) == 0u) && ((w_row_bytes & 3u) == 0u);

    const int a_off = (64 * wf + 8 * (lm & 1) + l8) * kWStride + 16 * (lm >> 1);
    const int b_off = (nb0 + 8 * (lm >> 1) + l8) * kAStride + 16 * (lm & 1);

    if (tid < kBn && tid >= ntoks) {
        s_asc[0][tid] = 0u;
        s_asc[1][tid] = 0u;
        s_agb[0][tid] = 0.0f;
        s_agb[1][tid] = 0.0f;
        uint4* z0 = reinterpret_cast<uint4*>(s_aqs[0] + tid * kAStride);
        uint4* z1 = reinterpret_cast<uint4*>(s_aqs[1] + tid * kAStride);
        z0[0] = make_uint4(0u, 0u, 0u, 0u);
        z0[1] = make_uint4(0u, 0u, 0u, 0u);
        z1[0] = make_uint4(0u, 0u, 0u, 0u);
        z1[1] = make_uint4(0u, 0u, 0u, 0u);
    }

    const bool on0 = nb0 < ntoks;
    const bool on1 = (nb0 + 8) < ntoks;

    auto issue_act = [&](int st, int buf) {
        if (tid < 2 * kBn) {
            const int r = tid >> 1;
            const int h = tid & 1;
            if (r < ntoks) {
                const uint8_t* ap = x_act + static_cast<size_t>(t0 + r) * a_row_bytes +
                                    static_cast<size_t>(st) * kActBlkBytes;
                cp16_async(s_aqs[buf] + r * kAStride + 16 * h, ap + 16 * h);
            }
        } else if (tid < 3 * kBn) {
            const int r = tid - 2 * kBn;
            if (r < ntoks) {
                const uint8_t* ap = x_act + static_cast<size_t>(t0 + r) * a_row_bytes +
                                    static_cast<size_t>(st) * kActBlkBytes;
                const uint2 meta = *reinterpret_cast<const uint2*>(ap + 32);
                s_asc[buf][r] = meta.x;
                s_agb[buf][r] = __uint_as_float(meta.y);
            }
        }
        cp_commit();
    };

    for (int n0 = static_cast<int>(blockIdx.y) * kBm; n0 < N; n0 += static_cast<int>(gridDim.y) * kBm) {
        const int nrows = min(kBm, N - n0);
        if (nrows <= 0) break;

        const uint8_t* const wr0 = (rl + 0  < nrows) ? (w_base + static_cast<size_t>(n0 + rl + 0)  * w_row_bytes) : nullptr;
        const uint8_t* const wr1 = (rl + 32 < nrows) ? (w_base + static_cast<size_t>(n0 + rl + 32) * w_row_bytes) : nullptr;
        const uint8_t* const wr2 = (rl + 64 < nrows) ? (w_base + static_cast<size_t>(n0 + rl + 64) * w_row_bytes) : nullptr;
        const uint8_t* const wr3 = (rl + 96 < nrows) ? (w_base + static_cast<size_t>(n0 + rl + 96) * w_row_bytes) : nullptr;

        auto load_w_regs = [&](int st, uint32_t& q0, uint32_t& q1, uint32_t& q2, uint32_t& q3, uint32_t& wsc) {
            const size_t sb = static_cast<size_t>(st) * kWeightBlkBytes;
            const size_t qo = sb + 4u + static_cast<size_t>(lc) * 4u;
            q0 = wr0 ? ld32_fast(wr0 + qo, aligned4) : 0u;
            q1 = wr1 ? ld32_fast(wr1 + qo, aligned4) : 0u;
            q2 = wr2 ? ld32_fast(wr2 + qo, aligned4) : 0u;
            q3 = wr3 ? ld32_fast(wr3 + qo, aligned4) : 0u;
            if (lc == 0)      wsc = wr0 ? ld32_fast(wr0 + sb, aligned4) : 0u;
            else if (lc == 1) wsc = wr1 ? ld32_fast(wr1 + sb, aligned4) : 0u;
            else if (lc == 2) wsc = wr2 ? ld32_fast(wr2 + sb, aligned4) : 0u;
            else if (lc == 3) wsc = wr3 ? ld32_fast(wr3 + sb, aligned4) : 0u;
            else              wsc = 0u;
        };

        auto store_w_smem = [&](int buf, uint32_t q0, uint32_t q1, uint32_t q2, uint32_t q3, uint32_t wsc) {
            *reinterpret_cast<uint32_t*>(s_wqs[buf] + (rl + 0)  * kWStride + lc * 4) = q0;
            *reinterpret_cast<uint32_t*>(s_wqs[buf] + (rl + 32) * kWStride + lc * 4) = q1;
            *reinterpret_cast<uint32_t*>(s_wqs[buf] + (rl + 64) * kWStride + lc * 4) = q2;
            *reinterpret_cast<uint32_t*>(s_wqs[buf] + (rl + 96) * kWStride + lc * 4) = q3;
            if (lc < 4) s_wsc[buf][lc * 32 + rl] = wsc;
        };

        __syncthreads();
        issue_act(0, 0);
        {
            uint32_t q0, q1, q2, q3, wsc;
            load_w_regs(0, q0, q1, q2, q3, wsc);
            store_w_smem(0, q0, q1, q2, q3, wsc);
        }

        float acc[4][2][4] = {};

        for (int st = 0; st < ns; ++st) {
            const int buf = st & 1;
            const int nxt = buf ^ 1;
            cp_wait0();
            __syncthreads();

            uint32_t nq0 = 0u, nq1 = 0u, nq2 = 0u, nq3 = 0u, nwsc = 0u;
            if (st + 1 < ns) {
                issue_act(st + 1, nxt);
                load_w_regs(st + 1, nq0, nq1, nq2, nq3, nwsc);
            }

            if (on0) {
                uint32_t bq[4];
                ldsm4(bq, s_aqs[buf] + b_off);
                const uint32_t sfb0 = s_asc[buf][nb0 + g];
                const uint32_t sfb1 = on1 ? s_asc[buf][nb0 + 8 + g] : 0u;
                const float gb0_0 = s_agb[buf][nb0 + 2 * tig];
                const float gb0_1 = s_agb[buf][nb0 + 2 * tig + 1];
                const float gb1_0 = on1 ? s_agb[buf][nb0 + 8 + 2 * tig] : 0.0f;
                const float gb1_1 = on1 ? s_agb[buf][nb0 + 8 + 2 * tig + 1] : 0.0f;

#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    uint32_t a[4];
                    ldsm4(a, s_wqs[buf] + a_off + 16 * i * kWStride);
                    const uint32_t sfa = s_wsc[buf][64 * wf + 16 * i + tidx_a];

                    float d0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    mma_nvfp4_m16n8k64(d0, a, bq[0], bq[1], sfa, sfb0);
                    acc[i][0][0] = fmaf(d0[0], gb0_0, acc[i][0][0]);
                    acc[i][0][1] = fmaf(d0[1], gb0_1, acc[i][0][1]);
                    acc[i][0][2] = fmaf(d0[2], gb0_0, acc[i][0][2]);
                    acc[i][0][3] = fmaf(d0[3], gb0_1, acc[i][0][3]);

                    if (on1) {
                        float d1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                        mma_nvfp4_m16n8k64(d1, a, bq[2], bq[3], sfa, sfb1);
                        acc[i][1][0] = fmaf(d1[0], gb1_0, acc[i][1][0]);
                        acc[i][1][1] = fmaf(d1[1], gb1_1, acc[i][1][1]);
                        acc[i][1][2] = fmaf(d1[2], gb1_0, acc[i][1][2]);
                        acc[i][1][3] = fmaf(d1[3], gb1_1, acc[i][1][3]);
                    }
                }
            }

            if (st + 1 < ns) {
                store_w_smem(nxt, nq0, nq1, nq2, nq3, nwsc);
            }
        }

        if (on0) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int row_lo = n0 + 64 * wf + 16 * i + g;
                const int row_hi = row_lo + 8;
#pragma unroll
                for (int n = 0; n < 2; ++n) {
                    if (n == 1 && !on1) break;
                    const int tok0 = t0 + nb0 + 8 * n + 2 * tig;
                    const int tok1 = tok0 + 1;
                    const float v00 = acc[i][n][0] * nvfp4_scale;
                    const float v01 = acc[i][n][1] * nvfp4_scale;
                    const float v10 = acc[i][n][2] * nvfp4_scale;
                    const float v11 = acc[i][n][3] * nvfp4_scale;
                    if (tok0 < T) {
                        if (row_lo < N) {
                            float* dst = y_f32 + static_cast<size_t>(tok0) * static_cast<size_t>(ldy) + row_lo;
                            *dst = (beta == 0.0f) ? v00 : fmaf(beta, *dst, v00);
                        }
                        if (row_hi < N) {
                            float* dst = y_f32 + static_cast<size_t>(tok0) * static_cast<size_t>(ldy) + row_hi;
                            *dst = (beta == 0.0f) ? v10 : fmaf(beta, *dst, v10);
                        }
                    }
                    if (tok1 < T) {
                        if (row_lo < N) {
                            float* dst = y_f32 + static_cast<size_t>(tok1) * static_cast<size_t>(ldy) + row_lo;
                            *dst = (beta == 0.0f) ? v01 : fmaf(beta, *dst, v01);
                        }
                        if (row_hi < N) {
                            float* dst = y_f32 + static_cast<size_t>(tok1) * static_cast<size_t>(ldy) + row_hi;
                            *dst = (beta == 0.0f) ? v11 : fmaf(beta, *dst, v11);
                        }
                    }
                }
            }
        }
    }
#else
    (void)w_base; (void)x_act; (void)y_f32; (void)N; (void)T; (void)K; (void)ldy; (void)nvfp4_scale; (void)beta;
#endif
}

#undef GLIMMER_FP4_TC_DEV

} // namespace detail

inline bool available(int sm_major, int sm_minor) noexcept {
#if GLIMMER_FP4_TC_HAS_TOOLKIT
    return (sm_major == 12) && (sm_minor == 0 || sm_minor == 1);
#else
    (void)sm_major;
    (void)sm_minor;
    return false;
#endif
}

inline size_t act_scratch_bytes(int max_T, int max_K) noexcept {
    if (max_T <= 0 || max_K <= 0 || (max_K & 63) != 0) return 0u;
    const size_t t_pad = static_cast<size_t>((max_T + 63) & ~63);
    return t_pad * static_cast<size_t>(max_K / kStepK) * static_cast<size_t>(kActBlkBytes);
}

inline bool quant_f32_to_nvfp4(const float* x_f32, uint8_t* act_buf, int T, int K, cudaStream_t stream) {
#if GLIMMER_FP4_TC_HAS_TOOLKIT
    if (!x_f32 || !act_buf || T <= 0 || K < kStepK || (K & 63) != 0) return false;
    if ((reinterpret_cast<uintptr_t>(act_buf) & 15u) != 0u) return false;
    const int64_t nblk = static_cast<int64_t>(T) * static_cast<int64_t>(K / kStepK);
    const unsigned qgrid = static_cast<unsigned>((std::min<int64_t>)((nblk + 7) / 8, 0x7fffffffLL));
    detail::k_quant_f32_to_nvfp4<<<qgrid, 256, 0, stream>>>(x_f32, nblk, act_buf);
    return cudaGetLastError() == cudaSuccess;
#else
    (void)x_f32; (void)act_buf; (void)T; (void)K; (void)stream;
    return false;
#endif
}

inline bool gemm_nvfp4(const uint8_t* w_nvfp4, const uint8_t* act_buf, float* y_f32,
                       int T, int N, int K, float nvfp4_scale, cudaStream_t stream,
                       int ldy = 0, float beta = 0.0f) {
#if GLIMMER_FP4_TC_HAS_TOOLKIT
    if (!w_nvfp4 || !act_buf || !y_f32 || T <= 0 || N <= 0 || K < kStepK || (K & 63) != 0) return false;
    if ((reinterpret_cast<uintptr_t>(act_buf) & 15u) != 0u) return false;
    const int eff_ldy = (ldy > 0) ? ldy : N;
    if (eff_ldy < N) return false;
    const unsigned gx = static_cast<unsigned>((T + detail::kBn - 1) / detail::kBn);
    const unsigned gy = static_cast<unsigned>((std::min<int64_t>)((static_cast<int64_t>(N) + detail::kBm - 1) / detail::kBm, 65535LL));
    detail::k_gemm_nvfp4_tc<<<dim3(gx, gy), detail::kNt, 0, stream>>>(
        w_nvfp4, act_buf, y_f32, N, T, K, eff_ldy, nvfp4_scale, beta);
    return cudaGetLastError() == cudaSuccess;
#else
    (void)w_nvfp4; (void)act_buf; (void)y_f32; (void)T; (void)N; (void)K; (void)nvfp4_scale; (void)stream; (void)ldy; (void)beta;
    return false;
#endif
}

} // namespace strata::glimmer::fp4tc
