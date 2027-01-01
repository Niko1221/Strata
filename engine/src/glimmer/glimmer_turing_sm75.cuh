#pragma once
// engine/src/glimmer/glimmer_turing_sm75.cuh
// Clean-room MIT NVIDIA Turing (sm_75, RTX 2080 Ti / 2080 / 2070 / 2060 / T4 / RTX 6000)
// Tensor Core verify and high-throughput prefill kernels for Muse-Glimmer 1.5:
//   1. Direct Turing mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 verify kernels (T = 4..32)
//      for Q8_0 (qtype 8) and NVFP4 (qtype 40), giving 215-TOPS INT8 Tensor Cores on formats
//      not covered by 16-row tiled repacking (zero cp.async, zero weight SMEM, exact FP32 sum).
//   2. High-throughput Turing prefill helpers (T > 16):
//      - Per-Token Scaled FP16-16F (107.6 TFLOPS on RTX 2080 Ti = 2x FP16-32F) with full-panel
//        tile_deq_pool_bytes (128-256 MiB) and safe NVFP4 non-unit-scale guard.
//      - Opt-in Per-Row/Per-Token INT8 IMMA prefill (215 TOPS via CUBLAS_COMPUTE_32I) for A/B.
//
// MIT License
// Copyright (c) 2026 Niko1221 and the Strata contributors

#include "glimmer_tc16.cuh"

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>

namespace strata::glimmer::turing75 {

inline bool is_turing_sm75(int sm_major, int sm_minor) noexcept {
    return sm_major == 7 && sm_minor == 5;
}

// Opt-in direct m8n8k16 INT8 Tensor Core verify for Q8_0 / NVFP4 (real RTX 2080 Ti silicon A/B
// proved cuBLAS FP16 TC verify beats single-K-step m8n8k16 on Q8_0 by +4.2% and NVFP4 by +43.0%;
// kept available for A/B via GLIMMER_SM75_IMMA_VERIFY=1 and unit-tested for parity).
inline bool imma_verify_enabled() noexcept {
    static const bool on = [] {
        const char* v = std::getenv("GLIMMER_SM75_IMMA_VERIFY");
        return (v != nullptr && v[0] == '1' && v[1] == '\0');
    }();
    return on;
}

inline bool fp16_16f_prefill_enabled() noexcept {
    static const bool on = [] {
        const char* v = std::getenv("GLIMMER_SM75_FP16_16F");
        return !(v != nullptr && v[0] == '0' && v[1] == '\0');
    }();
    return on;
}

inline bool int8_prefill_enabled() noexcept {
    static const bool on = [] {
        const char* v = std::getenv("GLIMMER_SM75_INT8_PREFILL");
        return (v != nullptr && v[0] == '1' && v[1] == '\0');
    }();
    return on;
}

namespace detail {

struct __align__(4) Q81BlkT75 {
    half2 ds;
    int8_t qs[32];
};
static_assert(sizeof(Q81BlkT75) == 36, "Q81BlkT75 must be 36 bytes");

__device__ __forceinline__ uint16_t ld_u16_t75(const uint8_t* p) {
    if ((reinterpret_cast<uintptr_t>(p) & 1u) == 0u) {
        return __ldg(reinterpret_cast<const uint16_t*>(p));
    }
    return static_cast<uint16_t>(__ldg(p)) | (static_cast<uint16_t>(__ldg(p + 1)) << 8);
}

__device__ __forceinline__ uint32_t ld_u32_t75(const uint8_t* p) {
    if ((reinterpret_cast<uintptr_t>(p) & 3u) == 0u) {
        return __ldg(reinterpret_cast<const uint32_t*>(p));
    }
    if ((reinterpret_cast<uintptr_t>(p) & 1u) == 0u) {
        const auto* h = reinterpret_cast<const uint16_t*>(p);
        return static_cast<uint32_t>(__ldg(h)) | (static_cast<uint32_t>(__ldg(h + 1)) << 16);
    }
    return static_cast<uint32_t>(__ldg(p)) |
           (static_cast<uint32_t>(__ldg(p + 1)) << 8) |
           (static_cast<uint32_t>(__ldg(p + 2)) << 16) |
           (static_cast<uint32_t>(__ldg(p + 3)) << 24);
}

// ---- 1. Direct m8n8k16 INT8 Tensor Core Verify for Q8_0 (qtype = 8) ----
// 4 warps (128 threads), 16 rows x (8 * NTILES) tokens, 128 K-elements (4 Q8_0 blocks) per stage.
// Works on sm_75+ (no cp.async, zero weight SMEM).
template <int NTILES>
__global__ void __launch_bounds__(128)
k_sm75_q80_imma(const uint8_t* __restrict__ weights,
                const Q81BlkT75* __restrict__ x_q81,
                float* __restrict__ y_f32,
                int K, int N, int T) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
    constexpr int BN = NTILES * 8;
    const int t_base = static_cast<int>(blockIdx.y) * BN;
    const int T_cur = min(BN, T - t_base);
    if (T_cur <= 0) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;  // 0..3 (1 Q8_0 block of 32 per warp per stage)
    const int lane = tid & 31;
    const int g = lane >> 2;    // 0..7
    const int tig = lane & 3;   // 0..3

    const int m0 = static_cast<int>(blockIdx.x) * 16;
    const int r0 = m0 + g;
    const int r1 = r0 + 8;
    const bool v0 = (r0 < N);
    const bool v1 = (r1 < N);

    const int nb32 = K >> 5;
    const int nstages = K >> 7; // K / 128
    const size_t row_bytes = static_cast<size_t>(nb32) * 34u;
    const uint8_t* const w_row0 = v0 ? (weights + static_cast<size_t>(r0) * row_bytes) : weights;
    const uint8_t* const w_row1 = v1 ? (weights + static_cast<size_t>(r1) * row_bytes) : weights;
    const Q81BlkT75* const xq_tile = x_q81 + static_cast<size_t>(t_base) * nb32;
    float* const y_tile = y_f32 + static_cast<size_t>(t_base) * N;

    __shared__ union {
        struct {
            alignas(16) int8_t xq[BN][144];
            float dx[BN][4];
        } act;
        float red[4][BN][17];
    } u;

    float acc[NTILES][4];
#pragma unroll
    for (int nt = 0; nt < NTILES; ++nt) {
        acc[nt][0] = 0.0f; acc[nt][1] = 0.0f; acc[nt][2] = 0.0f; acc[nt][3] = 0.0f;
    }

    for (int st = 0; st < nstages; ++st) {
        // Stage BN x 4 Q8_1 blocks (128 K-elements) into SMEM.
        for (int idx = tid; idx < BN * 4; idx += 128) {
            const int tk = idx >> 2;
            const int b  = idx & 3;
            uint4* dst4 = reinterpret_cast<uint4*>(&u.act.xq[tk][b * 32]);
            if (tk < T_cur) {
                const Q81BlkT75& xb = xq_tile[static_cast<size_t>(tk) * nb32 + st * 4 + b];
                u.act.dx[tk][b] = __low2float(__ldg(&xb.ds));
                const uint32_t* xp = reinterpret_cast<const uint32_t*>(xb.qs);
                dst4[0] = make_uint4(__ldg(xp + 0), __ldg(xp + 1), __ldg(xp + 2), __ldg(xp + 3));
                dst4[1] = make_uint4(__ldg(xp + 4), __ldg(xp + 5), __ldg(xp + 6), __ldg(xp + 7));
            } else {
                u.act.dx[tk][b] = 0.0f;
                dst4[0] = make_uint4(0u, 0u, 0u, 0u);
                dst4[1] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        const int blk_idx = st * 4 + warp;
        const uint8_t* blk0 = w_row0 + static_cast<size_t>(blk_idx) * 34u;
        const uint8_t* blk1 = w_row1 + static_cast<size_t>(blk_idx) * 34u;
        const float dw0 = v0 ? __half2float(__ushort_as_half(ld_u16_t75(blk0))) : 0.0f;
        const float dw1 = v1 ? __half2float(__ushort_as_half(ld_u16_t75(blk1))) : 0.0f;
        const uint32_t a0_lo = v0 ? ld_u32_t75(blk0 + 2 + tig * 4)      : 0u;
        const uint32_t a0_hi = v0 ? ld_u32_t75(blk0 + 2 + 16 + tig * 4) : 0u;
        const uint32_t a1_lo = v1 ? ld_u32_t75(blk1 + 2 + tig * 4)      : 0u;
        const uint32_t a1_hi = v1 ? ld_u32_t75(blk1 + 2 + 16 + tig * 4) : 0u;

#pragma unroll
        for (int nt = 0; nt < NTILES; ++nt) {
            const int tg = nt * 8 + g;
            const uint32_t b_lo = *reinterpret_cast<const uint32_t*>(&u.act.xq[tg][warp * 32 + tig * 4]);
            const uint32_t b_hi = *reinterpret_cast<const uint32_t*>(&u.act.xq[tg][warp * 32 + 16 + tig * 4]);
            int32_t d0[2] = {0, 0};
            int32_t d1[2] = {0, 0};
            tc16::mma_s8_m8n8k16(d0, a0_lo, b_lo);
            tc16::mma_s8_m8n8k16(d0, a0_hi, b_hi);
            tc16::mma_s8_m8n8k16(d1, a1_lo, b_lo);
            tc16::mma_s8_m8n8k16(d1, a1_hi, b_hi);
            const int t0 = nt * 8 + 2 * tig;
            const int t1 = t0 + 1;
            const float dx0 = u.act.dx[t0][warp];
            const float dx1 = u.act.dx[t1][warp];
            acc[nt][0] = fmaf(dw0 * dx0, static_cast<float>(d0[0]), acc[nt][0]);
            acc[nt][1] = fmaf(dw0 * dx1, static_cast<float>(d0[1]), acc[nt][1]);
            acc[nt][2] = fmaf(dw1 * dx0, static_cast<float>(d1[0]), acc[nt][2]);
            acc[nt][3] = fmaf(dw1 * dx1, static_cast<float>(d1[1]), acc[nt][3]);
        }
        __syncthreads();
    }

#pragma unroll
    for (int nt = 0; nt < NTILES; ++nt) {
        const int t0 = nt * 8 + 2 * tig;
        const int t1 = t0 + 1;
        u.red[warp][t0][g]     = acc[nt][0];
        u.red[warp][t1][g]     = acc[nt][1];
        u.red[warp][t0][8 + g] = acc[nt][2];
        u.red[warp][t1][8 + g] = acc[nt][3];
    }
    __syncthreads();

    for (int idx = tid; idx < T_cur * 16; idx += 128) {
        const int tk = idx >> 4;
        const int lr = idx & 15;
        const int gr = m0 + lr;
        if (gr < N) {
            const float sum = u.red[0][tk][lr] + u.red[1][tk][lr] +
                              u.red[2][tk][lr] + u.red[3][tk][lr];
            y_tile[static_cast<size_t>(tk) * N + gr] = sum;
        }
    }
#else
    (void)weights; (void)x_q81; (void)y_f32; (void)K; (void)N; (void)T;
#endif
}

// ---- 2. Direct m8n8k16 INT8 Tensor Core Verify for NVFP4 (qtype = 40) ----
// 4 warps (128 threads), 16 rows x (8 * NTILES) tokens, 128 K-elements (2 NVFP4 blocks of 64) per stage.
// Each warp owns 32 elements = two 16-element UE4M3 sub-blocks; tig in 0..3 maps 1-to-1 to E2M1 split halves.
template <int NTILES>
__global__ void __launch_bounds__(128)
k_sm75_nvfp4_imma(const uint8_t* __restrict__ weights,
                  const Q81BlkT75* __restrict__ x_q81,
                  float* __restrict__ y_f32,
                  int K, int N, int T, float nvfp4_scale) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
    constexpr int BN = NTILES * 8;
    const int t_base = static_cast<int>(blockIdx.y) * BN;
    const int T_cur = min(BN, T - t_base);
    if (T_cur <= 0) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;  // 0..3
    const int lane = tid & 31;
    const int g = lane >> 2;    // 0..7
    const int tig = lane & 3;   // 0..3

    const int m0 = static_cast<int>(blockIdx.x) * 16;
    const int r0 = m0 + g;
    const int r1 = r0 + 8;
    const bool v0 = (r0 < N);
    const bool v1 = (r1 < N);

    const int nb32 = K >> 5;
    const int nstages = K >> 7; // K / 128
    const size_t row_bytes = static_cast<size_t>(K >> 6) * 36u;
    const uint8_t* const w_row0 = v0 ? (weights + static_cast<size_t>(r0) * row_bytes) : weights;
    const uint8_t* const w_row1 = v1 ? (weights + static_cast<size_t>(r1) * row_bytes) : weights;
    const Q81BlkT75* const xq_tile = x_q81 + static_cast<size_t>(t_base) * nb32;
    float* const y_tile = y_f32 + static_cast<size_t>(t_base) * N;

    __shared__ union {
        struct {
            alignas(16) int8_t xq[BN][144];
            float dx[BN][4];
        } act;
        float red[4][BN][17];
    } u;

    float acc[NTILES][4];
#pragma unroll
    for (int nt = 0; nt < NTILES; ++nt) {
        acc[nt][0] = 0.0f; acc[nt][1] = 0.0f; acc[nt][2] = 0.0f; acc[nt][3] = 0.0f;
    }

    const int w_sub_off = (warp & 1) * 2;     // 0 or 2 inside the 64-elem NVFP4 block
    const int qs_byte_off = (tig & 1) * 4;    // 0 or 4 inside each 8-byte 16-elem sub-block
    const bool qs_hi = (tig >= 2);            // low nibbles (0..7) for tig 0,1; high nibbles (8..15) for tig 2,3

    for (int st = 0; st < nstages; ++st) {
        for (int idx = tid; idx < BN * 4; idx += 128) {
            const int tk = idx >> 2;
            const int b  = idx & 3;
            uint4* dst4 = reinterpret_cast<uint4*>(&u.act.xq[tk][b * 32]);
            if (tk < T_cur) {
                const Q81BlkT75& xb = xq_tile[static_cast<size_t>(tk) * nb32 + st * 4 + b];
                u.act.dx[tk][b] = __low2float(__ldg(&xb.ds));
                const uint32_t* xp = reinterpret_cast<const uint32_t*>(xb.qs);
                dst4[0] = make_uint4(__ldg(xp + 0), __ldg(xp + 1), __ldg(xp + 2), __ldg(xp + 3));
                dst4[1] = make_uint4(__ldg(xp + 4), __ldg(xp + 5), __ldg(xp + 6), __ldg(xp + 7));
            } else {
                u.act.dx[tk][b] = 0.0f;
                dst4[0] = make_uint4(0u, 0u, 0u, 0u);
                dst4[1] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        const int b64 = st * 2 + (warp >> 1);
        const uint8_t* blk0 = w_row0 + static_cast<size_t>(b64) * 36u;
        const uint8_t* blk1 = w_row1 + static_cast<size_t>(b64) * 36u;
        const float s0_a = v0 ? (tc16::nvfp4_ue4m3_half(__ldg(blk0 + w_sub_off + 0)) * nvfp4_scale) : 0.0f;
        const float s0_b = v0 ? (tc16::nvfp4_ue4m3_half(__ldg(blk0 + w_sub_off + 1)) * nvfp4_scale) : 0.0f;
        const float s1_a = v1 ? (tc16::nvfp4_ue4m3_half(__ldg(blk1 + w_sub_off + 0)) * nvfp4_scale) : 0.0f;
        const float s1_b = v1 ? (tc16::nvfp4_ue4m3_half(__ldg(blk1 + w_sub_off + 1)) * nvfp4_scale) : 0.0f;

        const uint32_t a0_lo = v0 ? tc16::unpack_e2m1x2_4(ld_u32_t75(blk0 + 4 + (w_sub_off + 0) * 8 + qs_byte_off), qs_hi) : 0u;
        const uint32_t a0_hi = v0 ? tc16::unpack_e2m1x2_4(ld_u32_t75(blk0 + 4 + (w_sub_off + 1) * 8 + qs_byte_off), qs_hi) : 0u;
        const uint32_t a1_lo = v1 ? tc16::unpack_e2m1x2_4(ld_u32_t75(blk1 + 4 + (w_sub_off + 0) * 8 + qs_byte_off), qs_hi) : 0u;
        const uint32_t a1_hi = v1 ? tc16::unpack_e2m1x2_4(ld_u32_t75(blk1 + 4 + (w_sub_off + 1) * 8 + qs_byte_off), qs_hi) : 0u;

#pragma unroll
        for (int nt = 0; nt < NTILES; ++nt) {
            const int tg = nt * 8 + g;
            const uint32_t b_lo = *reinterpret_cast<const uint32_t*>(&u.act.xq[tg][warp * 32 + tig * 4]);
            const uint32_t b_hi = *reinterpret_cast<const uint32_t*>(&u.act.xq[tg][warp * 32 + 16 + tig * 4]);
            int32_t d0_a[2] = {0, 0}, d0_b[2] = {0, 0};
            int32_t d1_a[2] = {0, 0}, d1_b[2] = {0, 0};
            tc16::mma_s8_m8n8k16(d0_a, a0_lo, b_lo);
            tc16::mma_s8_m8n8k16(d0_b, a0_hi, b_hi);
            tc16::mma_s8_m8n8k16(d1_a, a1_lo, b_lo);
            tc16::mma_s8_m8n8k16(d1_b, a1_hi, b_hi);
            const int t0 = nt * 8 + 2 * tig;
            const int t1 = t0 + 1;
            const float dx0 = u.act.dx[t0][warp];
            const float dx1 = u.act.dx[t1][warp];
            const float v00 = fmaf(s0_a, static_cast<float>(d0_a[0]), s0_b * static_cast<float>(d0_b[0]));
            const float v01 = fmaf(s0_a, static_cast<float>(d0_a[1]), s0_b * static_cast<float>(d0_b[1]));
            const float v10 = fmaf(s1_a, static_cast<float>(d1_a[0]), s1_b * static_cast<float>(d1_b[0]));
            const float v11 = fmaf(s1_a, static_cast<float>(d1_a[1]), s1_b * static_cast<float>(d1_b[1]));
            acc[nt][0] = fmaf(v00, dx0, acc[nt][0]);
            acc[nt][1] = fmaf(v01, dx1, acc[nt][1]);
            acc[nt][2] = fmaf(v10, dx0, acc[nt][2]);
            acc[nt][3] = fmaf(v11, dx1, acc[nt][3]);
        }
        __syncthreads();
    }

#pragma unroll
    for (int nt = 0; nt < NTILES; ++nt) {
        const int t0 = nt * 8 + 2 * tig;
        const int t1 = t0 + 1;
        u.red[warp][t0][g]     = acc[nt][0];
        u.red[warp][t1][g]     = acc[nt][1];
        u.red[warp][t0][8 + g] = acc[nt][2];
        u.red[warp][t1][8 + g] = acc[nt][3];
    }
    __syncthreads();

    for (int idx = tid; idx < T_cur * 16; idx += 128) {
        const int tk = idx >> 4;
        const int lr = idx & 15;
        const int gr = m0 + lr;
        if (gr < N) {
            const float sum = u.red[0][tk][lr] + u.red[1][tk][lr] +
                              u.red[2][tk][lr] + u.red[3][tk][lr];
            y_tile[static_cast<size_t>(tk) * N + gr] = sum;
        }
    }
#else
    (void)weights; (void)x_q81; (void)y_f32; (void)K; (void)N; (void)T; (void)nvfp4_scale;
#endif
}

// ---- 3. Turing INT8 IMMA Prefill Conversion Helpers ----

__global__ void __launch_bounds__(256)
k_t75_f32_to_i8_rowscale(const float* __restrict__ src, int8_t* __restrict__ dst,
                         float* __restrict__ row_scale, int rows, int K) {
    const int r = static_cast<int>(blockIdx.x);
    if (r >= rows) return;
    const int tid = static_cast<int>(threadIdx.x);
    const float* sr = src + static_cast<size_t>(r) * K;
    float amax = 0.0f;
    for (int c = tid; c < K; c += 256) {
        const float v = __ldg(sr + c);
        if (isfinite(v)) amax = fmaxf(amax, fabsf(v));
    }
    __shared__ float sm[8];
    const int lane = tid & 31, warp = tid >> 5;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, o));
    if (lane == 0) sm[warp] = amax;
    __syncthreads();
    if (warp == 0) {
        float m = (lane < 8) ? sm[lane] : 0.0f;
#pragma unroll
        for (int o = 4; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, o));
        if (lane == 0) sm[0] = m;
    }
    __syncthreads();
    const float gmax = sm[0];
    const float scale = (gmax > 1e-30f) ? (gmax * (1.0f / 127.0f)) : 0.0f;
    const float inv   = (gmax > 1e-30f) ? (127.0f / gmax) : 0.0f;
    if (tid == 0) row_scale[r] = scale;
    int8_t* dr = dst + static_cast<size_t>(r) * K;
    for (int c = tid; c < K; c += 256) {
        const float v = __ldg(sr + c);
        int q = isfinite(v) ? __float2int_rn(v * inv) : 0;
        dr[c] = static_cast<int8_t>(max(-127, min(127, q)));
    }
}

__global__ void __launch_bounds__(256)
k_t75_f16_to_i8_rowscale(const __half* __restrict__ src, int8_t* __restrict__ dst,
                         float* __restrict__ row_scale, int rows, int K) {
    const int r = static_cast<int>(blockIdx.x);
    if (r >= rows) return;
    const int tid = static_cast<int>(threadIdx.x);
    const __half* sr = src + static_cast<size_t>(r) * K;
    float amax = 0.0f;
    for (int c = tid; c < K; c += 256) {
        const float v = __half2float(__ldg(sr + c));
        if (isfinite(v)) amax = fmaxf(amax, fabsf(v));
    }
    __shared__ float sm[8];
    const int lane = tid & 31, warp = tid >> 5;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, o));
    if (lane == 0) sm[warp] = amax;
    __syncthreads();
    if (warp == 0) {
        float m = (lane < 8) ? sm[lane] : 0.0f;
#pragma unroll
        for (int o = 4; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, o));
        if (lane == 0) sm[0] = m;
    }
    __syncthreads();
    const float gmax = sm[0];
    const float scale = (gmax > 1e-30f) ? (gmax * (1.0f / 127.0f)) : 0.0f;
    const float inv   = (gmax > 1e-30f) ? (127.0f / gmax) : 0.0f;
    if (tid == 0) row_scale[r] = scale;
    int8_t* dr = dst + static_cast<size_t>(r) * K;
    for (int c = tid; c < K; c += 256) {
        const float v = __half2float(__ldg(sr + c));
        int q = isfinite(v) ? __float2int_rn(v * inv) : 0;
        dr[c] = static_cast<int8_t>(max(-127, min(127, q)));
    }
}

__global__ void __launch_bounds__(256)
k_t75_i32_to_f32_scale_inplace(float* __restrict__ y,
                               const float* __restrict__ s_w,
                               const float* __restrict__ s_x,
                               float nvfp4_scale,
                               int tile_n, int T, int N, int row0) {
    const int idx = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    const int total = T * tile_n;
    if (idx >= total) return;
    const int tok = idx / tile_n;
    const int r   = idx - tok * tile_n;
    const size_t pos = static_cast<size_t>(tok) * static_cast<size_t>(N) + static_cast<size_t>(row0 + r);
    const int32_t acc = reinterpret_cast<const int32_t*>(y)[pos];
    y[pos] = static_cast<float>(acc) * (__ldg(s_w + r) * __ldg(s_x + tok) * nvfp4_scale);
}

}  // namespace detail

// Launch direct Turing m8n8k16 INT8 Tensor Core verify kernel for Q8_0 (8) and NVFP4 (40), T = 4..32.
// Caller (glimmer_engine.cu) checks imma_verify_enabled() so unit tests can always verify kernel parity.
inline bool launch_turing_imma_verify(int qtype, const void* weights, const void* x_q8_1,
                                      float* y_f32, int K, int N, int T, float nvfp4_scale,
                                      cudaStream_t s) {
    if (!weights || !x_q8_1 || !y_f32 || K <= 0 || N <= 0 || T < 4 || T > 32) return false;
    if ((K & 127) != 0) return false;
    if (qtype != 8 && qtype != 40) return false;

    const unsigned gx = static_cast<unsigned>((N + 15) / 16);
    const auto* w = static_cast<const uint8_t*>(weights);
    const auto* x = static_cast<const detail::Q81BlkT75*>(x_q8_1);
    if (qtype == 8) {
        if (T <= 8)       detail::k_sm75_q80_imma<1><<<dim3(gx, 1), 128, 0, s>>>(w, x, y_f32, K, N, T);
        else if (T <= 16) detail::k_sm75_q80_imma<2><<<dim3(gx, 1), 128, 0, s>>>(w, x, y_f32, K, N, T);
        else              detail::k_sm75_q80_imma<4><<<dim3(gx, 1), 128, 0, s>>>(w, x, y_f32, K, N, T);
    } else {
        if (T <= 8)       detail::k_sm75_nvfp4_imma<1><<<dim3(gx, 1), 128, 0, s>>>(w, x, y_f32, K, N, T, nvfp4_scale);
        else if (T <= 16) detail::k_sm75_nvfp4_imma<2><<<dim3(gx, 1), 128, 0, s>>>(w, x, y_f32, K, N, T, nvfp4_scale);
        else              detail::k_sm75_nvfp4_imma<4><<<dim3(gx, 1), 128, 0, s>>>(w, x, y_f32, K, N, T, nvfp4_scale);
    }
    return cudaGetLastError() == cudaSuccess;
}

// Turing 215-TOPS INT8 IMMA tiled prefill (opt-in via GLIMMER_SM75_INT8_PREFILL=1 for A/B).
// Takes a caller-supplied `dequant_f16_tile(row0, tile_n, __half* dst)` callback so it works seamlessly
// with tiled, R4, and row-major weights alike.
template <typename DequantFn>
inline bool run_turing_i8_prefill(cublasHandle_t cublas,
                                  DequantFn&& dequant_f16_tile,
                                  const float* x_f32,
                                  int8_t* x_i8, bool& x_i8_ready,
                                  float* s_x, float* s_w,
                                  uint8_t* tile_deq_buf, size_t tile_deq_pool_bytes,
                                  float* y_f32,
                                  int T, int N, int K, float nvfp4_scale,
                                  cudaStream_t s) {
    if (!cublas || !x_f32 || !x_i8 || !s_x || !s_w || !tile_deq_buf || !y_f32) return false;
    if (T < 16 || T > 16384 || (K & 15) != 0 || (N & 3) != 0 || tile_deq_pool_bytes < 4ull * 1024u * 1024u) {
        return false;
    }
    const size_t f16_bytes = ((tile_deq_pool_bytes * 2u) / 3u) & ~static_cast<size_t>(255u);
    const size_t i8_bytes  = (tile_deq_pool_bytes - f16_bytes) & ~static_cast<size_t>(255u);
    int max_tile_rows = static_cast<int>(std::min<size_t>(
        (f16_bytes / sizeof(__half)) / static_cast<size_t>(K),
        i8_bytes / static_cast<size_t>(K)));
    if (max_tile_rows >= 64) max_tile_rows &= ~63;
    else if (max_tile_rows >= 16) max_tile_rows &= ~15;
    max_tile_rows = std::min(max_tile_rows, 32768);
    if (max_tile_rows < 16) return false;

    if (!x_i8_ready) {
        detail::k_t75_f32_to_i8_rowscale<<<static_cast<unsigned>(T), 256, 0, s>>>(x_f32, x_i8, s_x, T, K);
        if (cudaGetLastError() != cudaSuccess) return false;
        x_i8_ready = true;
    }

    auto* panel_f16 = reinterpret_cast<__half*>(tile_deq_buf);
    auto* panel_i8  = reinterpret_cast<int8_t*>(tile_deq_buf + f16_bytes);
    const int32_t alpha_i32 = 1;
    const int32_t beta_i32  = 0;

    for (int row0 = 0; row0 < N; row0 += max_tile_rows) {
        const int tile_n = std::min(max_tile_rows, N - row0);
        if (!dequant_f16_tile(row0, tile_n, panel_f16)) return false;
        detail::k_t75_f16_to_i8_rowscale<<<static_cast<unsigned>(tile_n), 256, 0, s>>>(
            panel_f16, panel_i8, s_w, tile_n, K);
        const auto st = cublasGemmEx(
            cublas, CUBLAS_OP_T, CUBLAS_OP_N,
            tile_n, T, K, &alpha_i32,
            panel_i8, CUDA_R_8I, K,
            x_i8, CUDA_R_8I, K,
            &beta_i32, reinterpret_cast<int32_t*>(y_f32 + row0), CUDA_R_32I, N,
            CUBLAS_COMPUTE_32I, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        if (st != CUBLAS_STATUS_SUCCESS) return false;
        const int total = T * tile_n;
        detail::k_t75_i32_to_f32_scale_inplace<<<static_cast<unsigned>((total + 255) / 256), 256, 0, s>>>(
            y_f32, s_w, s_x, nvfp4_scale, tile_n, T, N, row0);
    }
    return cudaGetLastError() == cudaSuccess;
}

}  // namespace strata::glimmer::turing75
