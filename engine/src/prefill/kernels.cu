#include "../backends/cuda/native_bf16.cuh"
#include "../backends/cuda/schedule_scope.hpp"
#include "strata/core/dispatch_stats.hpp"
// src/prefill/kernels.cu - see include/strata/prefill/kernels.hpp.
#include "strata/prefill/kernels.hpp"
#include "strata/prefill/qsa_query_rows.hpp"
#include "strata/prefill/gdn_chunk.hpp"
#include "strata/prefill/gdn_probe.hpp"
#include "strata/kernels/mrope.hpp"
#include "strata/kernels/kv_fp8.hpp"
#include "strata/kernels/gfx_arch.hpp"
#include "strata/core/r9700_q4_pf.hpp"
#ifdef STRATA_RTX30_CUDA
#include "strata/core/rtx30_q4.hpp"
#include "strata/prefill/rtx30_pf_exp.hpp"
#endif  // STRATA_RTX30_CUDA
#include "strata/kernels/router_top10.hpp"
#include "strata/core/emulate.hpp"
#include "strata/core/per_device_flag.hpp"
#if defined(STRATA_Q4_LITE) && defined(STRATA_Q4_SM120_FILL)
#include "strata/core/scratch_lane.hpp"
#endif
#include "strata/core/nv8211.hpp"
#include "strata/core/q4_opt.hpp"
#include "strata/core/device_error_exit.hpp"
#include "strata/core/halo_q4.hpp"

#include <cuda_fp16.h>
#if !defined(__HIPCC__) && defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ >= 13)
#include <cuda_fp4.h>
#include <cuda_fp8.h>
#define STRATA_KERNELS_HAVE_FP4 1
#endif
#include <cuda_runtime.h>
#include <algorithm>
#include <atomic>
#include <cfloat>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "strata/core/geometry.hpp"

namespace strata::prefill {
namespace {

constexpr int N = strata::core::kCompiledGeometry.n_embd, HC = strata::core::kCompiledGeometry.hc, D = N * HC, LR = strata::core::kCompiledGeometry.hc_lr;
constexpr int KU = strata::core::kCompiledGeometry.n_expert_used;   // routed experts per token (10 for Flash-Next)
constexpr int64_t FFC = strata::core::kCompiledGeometry.n_ff;   // the routed (and shared) expert width: 640 for Flash-Next
constexpr int S = strata::core::kCompiledGeometry.ssm_state_size, HK = strata::core::kCompiledGeometry.ssm_k_heads, HV = strata::core::kCompiledGeometry.ssm_v_heads, C = strata::core::kCompiledGeometry.ssm_conv_channels;

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}
__device__ __forceinline__ uint16_t bf(float f) {
    uint32_t u = __float_as_uint(f);
    // a NaN stays a quiet NaN, as in bf16_bits.hpp: the rounding add would carry it into -0 or inf
    if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t) ((u >> 16) | 64u);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t) (u >> 16);
}
// The BF16 GEMMs' second operand (STRATA_PREFILL_BF16X2): what the BF16 image `hi` left out of f, itself in BF16.
// W.hi + W.lo carries ~16 mantissa bits of the activation - the decode path's FP32 x to within ~1e-5.
__device__ __forceinline__ uint16_t bf_lo(float f, uint16_t hi) { return bf(f - __uint_as_float((uint32_t) hi << 16)); }
__device__ __forceinline__ float sigm(float x) { return 1.0f / (1.0f + __expf(-x)); }
__device__ __forceinline__ uint16_t hf(float f) { return __half_as_ushort(__float2half_rn(f)); }
// A SwiGLU product for an FP16 GEMM: saturated, so a token with a massive activation cannot turn into inf and then
// NaN in the down projection (decode's q8_1 has room to ~8e6; FP16 ends at 65504).  A NaN stays NaN (fminf/fmaxf
// would make it -65504 and hide where it came from); finite values below 65504 round exactly as before.
// STRATA_F16_RANGE=1 (set_f16_range): what reaches FP16's range on this device - the largest |value| the activation
// images converted (hf_sat is their one funnel) and how many were beyond 65504 or NaN; W and Y are counted in gemm.cu.
// Off, the cost is one flag read per value.  The max is kept as float bits (positive floats order as unsigned ints),
// and a thread takes the atomic only when it beats the value it read, so the atomics stop once the max has settled.
#if defined(__HIPCC__)   // HIP only: the CUDA kernels stay exactly as they were (no flag read in hf_sat)
__device__ int g_f16_range_on = 0;
__device__ unsigned g_f16_range_max = 0;
__device__ unsigned long long g_f16_range_over = 0;
__device__ __forceinline__ void f16_range_note(float f) {
    const float a = fabsf(f);
    const unsigned bits = __float_as_uint(a);
    if (bits > g_f16_range_max) atomicMax(&g_f16_range_max, bits);
    if (a > 65504.0f || isnan(f)) atomicAdd(&g_f16_range_over, 1ull);
}
#endif
__device__ __forceinline__ uint16_t hf_sat(float f) {
#if defined(__HIPCC__)
    if (g_f16_range_on) f16_range_note(f);
#endif
    return hf(isnan(f) ? f : fminf(fmaxf(f, -65504.0f), 65504.0f));
}

// Turing's FP16 image of the hyper-connection's xn16 (gemm.cu's bf16_to_f16_kernel applied to a BF16 value): the
// writers store what the BF16 tensor-core path would convert, so the GEMM reads it without a conversion pass
__device__ __forceinline__ uint16_t bf_to_hf_conv(uint16_t b) {
    float f = __uint_as_float((uint32_t) b << 16);
    if (f > 65504.0f && !isinf(f)) f = 65504.0f;
    else if (f < -65504.0f && !isinf(f)) f = -65504.0f;
    return __half_as_ushort(__float2half_rn(f));
}
// The prompt path's 16-bit activation image for the BF16-weight GEMMs: BF16, or FP16 where the GEMM library is fast
// only in FP16 (prompt_f16() in gemm.cu: rocBLAS on gfx103x).  Set once per device before the first prompt.
#if defined(__HIPCC__)   // HIP only (#835): the CUDA kernels stay exactly as they were, they never read the flag
__device__ int g_act_f16 = 0;
__device__ __forceinline__ uint16_t act16(float f) { return g_act_f16 ? hf_sat(f) : bf(f); }
#else
__device__ __forceinline__ uint16_t act16(float f) { return bf(f); }
#endif
// block-wide sum for blockDim.x <= 1024, result broadcast
__device__ __forceinline__ void pf_lds_barrier() {
#if defined(__GFX12__)
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    asm volatile("s_wait_dscnt 0x0" ::: "memory");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
#else
    __syncthreads();
#endif
}
__device__ float block_sum(float v, float* sh) {
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    v = warp_sum(v);
    pf_lds_barrier();
    if (lane == 0) sh[w] = v;
    pf_lds_barrier();
    const int nw = (blockDim.x + 31) >> 5;
    float t = (threadIdx.x < nw) ? sh[threadIdx.x] : 0.0f;
    if (w == 0) t = warp_sum(t);
    if (threadIdx.x == 0) sh[0] = t;
    pf_lds_barrier();
    return sh[0];
}
void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {   // #6054: under --serve an ERR line and an immediate end, not a teardown that can hang
        char name[160];
        std::snprintf(name, sizeof name, "prefill %s", what);
        strata::core::exit_device_error(name, cudaGetErrorString(e));
    }
}
unsigned blocks_for(int64_t n, int t = 256) { return (unsigned) ((n + t - 1) / t); }
#if !defined(__HIPCC__)
bool is_desktop_sm120() {
    static strata::core::PerDeviceFlag<> sm120_dev;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) { cudaGetLastError(); return false; }
    const bool ok = sm120_dev.get(dev, [](int d) {
        int mj = 0, mn = 0;
        const bool good = cudaDeviceGetAttribute(&mj, cudaDevAttrComputeCapabilityMajor, d) == cudaSuccess &&
                          cudaDeviceGetAttribute(&mn, cudaDevAttrComputeCapabilityMinor, d) == cudaSuccess &&
                          strata::cc_of(mj, mn) == 120 && strata::nv8211_device(d);   // a #8211 part: opt-in, strata/core/nv8211.hpp
        cudaGetLastError();
        return good;
    });
    return ok;
}
#endif

// ---------------------------------------------------------------- hyper-connection
__global__ void gr_norm_kernel(const float* __restrict__ R, const float* __restrict__ w, float eps,
                               float* __restrict__ xn, uint16_t* __restrict__ xn16, uint16_t* __restrict__ xn16_lo,
                               int f16img) {
    __shared__ float sh[32];
    const int64_t row = blockIdx.x;                 // t * 4 + c
    const int c = (int) (row % HC);
    const float* r = R + row * N;
    float ss = 0.0f;
    for (int d = threadIdx.x; d < N; d += blockDim.x) ss += r[d] * r[d];
    const float rs = rsqrtf(block_sum(ss, sh) / (float) N + eps);
    for (int d = threadIdx.x; d < N; d += blockDim.x) {
        const float v = r[d] * rs * w[c * N + d];
        xn[row * N + d] = v;
        const uint16_t h = act16(v);
        xn16[row * N + d] = f16img ? bf_to_hf_conv(h) : h;
        if (xn16_lo) xn16_lo[row * N + d] = bf_lo(v, h);
    }
}
// F-1: the row scale only (and the BF16 image); gr_mix_r_kernel recomputes r * rs * w itself, in the same order,
// so the FP32 copy of the normalized rows (T x 10240 floats) is neither written nor read
__global__ void gr_norm_rs_kernel(const float* __restrict__ R, const float* __restrict__ w, float eps,
                                  float* __restrict__ rs_out, uint16_t* __restrict__ xn16,
                                  uint16_t* __restrict__ xn16_lo, int64_t ldx, int f16img) {
    __shared__ float sh[32];
    const int64_t row = blockIdx.x;                 // t * 4 + c
    const int c = (int) (row % HC);
    const float* r = R + row * N;
    const int64_t xo = (row / HC) * ldx + (int64_t) c * N;   // the BF16 image's row (token stride ldx)
    float ss = 0.0f;
    for (int d = threadIdx.x; d < N; d += blockDim.x) ss += r[d] * r[d];
    const float rs = rsqrtf(block_sum(ss, sh) / (float) N + eps);
    if (threadIdx.x == 0) rs_out[row] = rs;
    for (int d = threadIdx.x; d < N; d += blockDim.x) {
        const float v = r[d] * rs * w[c * N + d];
        const uint16_t h = act16(v);
        xn16[xo + d] = f16img ? bf_to_hf_conv(h) : h;
        if (xn16_lo) xn16_lo[xo + d] = bf_lo(v, h);
    }
}
__global__ void gr_mix_r_kernel(const float* __restrict__ R, const float* __restrict__ rs, const float* __restrict__ w,
                                const float* __restrict__ g, float* __restrict__ mixed, uint16_t* __restrict__ mixed16,
                                int64_t T, uint16_t* __restrict__ mixed_h, uint16_t* __restrict__ mixed16_lo) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= T * N) return;
    const int64_t t = i / N, d = i % N;
    float s = 0.0f;
#pragma unroll
    for (int c = 0; c < HC; ++c) {
        const int64_t j = t * D + c * N + d;
        const float x = R[j] * rs[t * HC + c] * w[c * N + d];   // gr_norm_kernel's value, bit for bit
        s = fmaf(x, sigm(g[j]), s);
    }
    s /= (float) HC;
    if (mixed) mixed[i] = s;
    if (mixed16) {
        const uint16_t h = act16(s);
        mixed16[i] = h;
        if (mixed16_lo) mixed16_lo[i] = bf_lo(s, h);
    }
    if (mixed_h) mixed_h[i] = hf(s);
}

// 0-ULP bit-exact vectorized gr_mix_r (float4 loads, float4/uint2 stores, identical per-lane arithmetic to gr_mix_r_kernel).
__global__ void __launch_bounds__(256, 4)
gr_mix_r4_kernel(const float* __restrict__ R, const float* __restrict__ rs, const float* __restrict__ w,
                 const float* __restrict__ g, float* __restrict__ mixed, uint16_t* __restrict__ mixed16,
                 int64_t T, uint16_t* __restrict__ mixed_h, uint16_t* __restrict__ mixed16_lo) {
    constexpr int N4 = N / 4;
    const int64_t i4 = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i4 >= T * N4) return;
    const int64_t t = i4 / N4;
    const int d4 = (int) (i4 % N4);
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
#pragma unroll
    for (int c = 0; c < HC; ++c) {
        const float rsc = __ldg(rs + t * HC + c);
        const float4 rv = __ldg(reinterpret_cast<const float4*>(R + t * D + c * N) + d4);
        const float4 wv = __ldg(reinterpret_cast<const float4*>(w + c * N) + d4);
        const float4 gv = __ldg(reinterpret_cast<const float4*>(g + t * D + c * N) + d4);
        s0 = fmaf(rv.x * rsc * wv.x, sigm(gv.x), s0);
        s1 = fmaf(rv.y * rsc * wv.y, sigm(gv.y), s1);
        s2 = fmaf(rv.z * rsc * wv.z, sigm(gv.z), s2);
        s3 = fmaf(rv.w * rsc * wv.w, sigm(gv.w), s3);
    }
    s0 /= (float) HC; s1 /= (float) HC; s2 /= (float) HC; s3 /= (float) HC;
    if (mixed) reinterpret_cast<float4*>(mixed)[i4] = make_float4(s0, s1, s2, s3);
    if (mixed16) {
        const uint16_t h0 = act16(s0), h1 = act16(s1), h2 = act16(s2), h3 = act16(s3);
        reinterpret_cast<uint2*>(mixed16)[i4] = make_uint2((uint32_t) h0 | ((uint32_t) h1 << 16),
                                                           (uint32_t) h2 | ((uint32_t) h3 << 16));
        if (mixed16_lo) {
            const uint16_t l0 = bf_lo(s0, h0), l1 = bf_lo(s1, h1), l2 = bf_lo(s2, h2), l3 = bf_lo(s3, h3);
            reinterpret_cast<uint2*>(mixed16_lo)[i4] = make_uint2((uint32_t) l0 | ((uint32_t) l1 << 16),
                                                                  (uint32_t) l2 | ((uint32_t) l3 << 16));
        }
    }
    if (mixed_h) {
        const uint16_t f0 = hf(s0), f1 = hf(s1), f2 = hf(s2), f3 = hf(s3);
        reinterpret_cast<uint2*>(mixed_h)[i4] = make_uint2((uint32_t) f0 | ((uint32_t) f1 << 16),
                                                           (uint32_t) f2 | ((uint32_t) f3 << 16));
    }
}

// 0-ULP bit-exact 1-CTA-per-token gr_write_norm_rs (+ optional fused moe_combine4):
// Reads bo ONCE (or fuses Dm[slot] + shared*sigm(sg) in exact k=0..KU-1 order), loops c=0..HC-1,
// and uses xs[N] LDS to preserve the exact #6776 scalar sum-of-squares order (d = tid + 256*k) -> 0 ULP!
template <bool FUSE_COMBINE>
__global__ void __launch_bounds__(256)
gr_write_norm_rs_exact_tok_kernel(float* __restrict__ R, const float* __restrict__ bo,
                                  const float* __restrict__ dm_ptr, const int32_t* __restrict__ slot,
                                  const float* __restrict__ moe_w, const float* __restrict__ shared,
                                  const float* __restrict__ sg, const float* __restrict__ inj, int64_t inj_ld,
                                  const float* __restrict__ w_norm, float eps, float* __restrict__ rs_out,
                                  uint16_t* __restrict__ xn16, uint16_t* __restrict__ xn16_lo,
                                  int64_t ldx, int f16img) {
    static_assert((N & 3) == 0, "N must be multiple of 4");
    constexpr int N4 = N / 4;
    constexpr int EX_PER4 = (N4 + 255) / 256;
    __shared__ float sh[32];
    __shared__ __align__(16) float xs[N];
    __shared__ float s_sc[HC];
    __shared__ int64_t s_row[FUSE_COMBINE ? KU : 1];
    __shared__ float s_w[FUSE_COMBINE ? KU : 1];
    __shared__ float s_sg;

    const int tid = (int) threadIdx.x;
    const int64_t t = (int64_t) blockIdx.x;

    if (tid < HC) s_sc[tid] = 2.0f * sigm(inj[t * inj_ld + tid] / (float) HC);
    if constexpr (FUSE_COMBINE) {
        if (tid < KU) {
            s_row[tid] = (int64_t) slot[t * KU + tid];
            s_w[tid] = moe_w[t * KU + tid];
        }
        if (tid == 0) s_sg = sigm(sg[t]);
    }
    __syncthreads();

    float4 bo_v[EX_PER4];
    if constexpr (FUSE_COMBINE) {
#pragma unroll
        for (int k = 0; k < EX_PER4; ++k) bo_v[k] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
        for (int e = 0; e < KU; ++e) {
            const float we = s_w[e];
            const float4* dm4 = reinterpret_cast<const float4*>(dm_ptr + s_row[e] * N);
            int k = 0;
#pragma unroll
            for (int d4 = tid; d4 < N4; d4 += 256, ++k) {
                const float4 v = __ldg(dm4 + d4);
                bo_v[k].x = fmaf(we, v.x, bo_v[k].x);
                bo_v[k].y = fmaf(we, v.y, bo_v[k].y);
                bo_v[k].z = fmaf(we, v.z, bo_v[k].z);
                bo_v[k].w = fmaf(we, v.w, bo_v[k].w);
            }
        }
        const float4* sh4 = reinterpret_cast<const float4*>(shared + t * N);
        const float sgv = s_sg;
        int k = 0;
#pragma unroll
        for (int d4 = tid; d4 < N4; d4 += 256, ++k) {
            const float4 sv = __ldg(sh4 + d4);
            bo_v[k].x += sv.x * sgv;
            bo_v[k].y += sv.y * sgv;
            bo_v[k].z += sv.z * sgv;
            bo_v[k].w += sv.w * sgv;
        }
    } else {
        const float4* bo4 = reinterpret_cast<const float4*>(bo + t * N);
        int k = 0;
#pragma unroll
        for (int d4 = tid; d4 < N4; d4 += 256, ++k) bo_v[k] = __ldg(bo4 + d4);
    }

#pragma unroll
    for (int c = 0; c < HC; ++c) {
        const float sc = s_sc[c];
        const int64_t row = t * HC + c;
        float4* r4 = reinterpret_cast<float4*>(R + row * N);
        const float4* w4 = reinterpret_cast<const float4*>(w_norm + (size_t) c * N);
        const int64_t xo = t * ldx + (int64_t) c * N;
        uint2* x4 = xn16 ? reinterpret_cast<uint2*>(xn16 + xo) : nullptr;
        uint2* xlo4 = xn16_lo ? reinterpret_cast<uint2*>(xn16_lo + xo) : nullptr;
        float4 v[EX_PER4];
        int k = 0;
#pragma unroll
        for (int d4 = tid; d4 < N4; d4 += 256, ++k) {
            const float4 rv = r4[d4];
            const float4 xv = make_float4(fmaf(bo_v[k].x, sc, rv.x), fmaf(bo_v[k].y, sc, rv.y),
                                          fmaf(bo_v[k].z, sc, rv.z), fmaf(bo_v[k].w, sc, rv.w));
            r4[d4] = xv;
            v[k] = xv;
            reinterpret_cast<float4*>(xs)[d4] = xv;
        }
        __syncthreads();
        float ss = 0.0f;
#pragma unroll
        for (int d = tid; d < N; d += 256) ss += xs[d] * xs[d];
        const float rs = rsqrtf(block_sum(ss, sh) / (float) N + eps);
        if (tid == 0) rs_out[row] = rs;
        if (x4) {
            k = 0;
#pragma unroll
            for (int d4 = tid; d4 < N4; d4 += 256, ++k) {
                const float4 wv = __ldg(w4 + d4);
                const float y0 = v[k].x * rs * wv.x, y1 = v[k].y * rs * wv.y;
                const float y2 = v[k].z * rs * wv.z, y3 = v[k].w * rs * wv.w;
                const uint16_t h0 = act16(y0), h1 = act16(y1), h2 = act16(y2), h3 = act16(y3);
                const uint16_t o0 = f16img ? bf_to_hf_conv(h0) : h0;
                const uint16_t o1 = f16img ? bf_to_hf_conv(h1) : h1;
                const uint16_t o2 = f16img ? bf_to_hf_conv(h2) : h2;
                const uint16_t o3 = f16img ? bf_to_hf_conv(h3) : h3;
                x4[d4] = make_uint2((uint32_t) o0 | ((uint32_t) o1 << 16), (uint32_t) o2 | ((uint32_t) o3 << 16));
                if (xlo4) {
                    const uint16_t l0 = bf_lo(y0, h0), l1 = bf_lo(y1, h1), l2 = bf_lo(y2, h2), l3 = bf_lo(y3, h3);
                    xlo4[d4] = make_uint2((uint32_t) l0 | ((uint32_t) l1 << 16), (uint32_t) l2 | ((uint32_t) l3 << 16));
                }
            }
        }
        if (c + 1 < HC) __syncthreads();
    }
}
// F-2: gr_write_kernel for one row (t, c), then gr_norm_rs_kernel's reduction over it with the next half's norm
// weights - the same thread-to-element mapping (256 threads, stride 256) and block_sum, so rs and the BF16 image are
// the same bits, and R is not read back
constexpr int GRW_PER = (N + 255) / 256;
constexpr int GRW_PER4 = ((N / 4) + 255) / 256;
__global__ void __launch_bounds__(256) gr_write_norm_rs_kernel(float* __restrict__ R, const float* __restrict__ bo,
                                                               const float* __restrict__ inj, int64_t inj_ld,
                                                               const float* __restrict__ w, float eps,
                                                               float* __restrict__ rs_out, uint16_t* __restrict__ xn16,
                                                               uint16_t* __restrict__ xn16_lo, int64_t ldx, int f16img) {
    __shared__ float sh[32];
    __shared__ __align__(16) float xs[N];   // the vector path's row, read back in the scalar thread order
    const int64_t row = blockIdx.x;                 // t * 4 + c
    const int64_t t = row / HC;
    const int c = (int) (row % HC);
    float* r = R + row * N;
    const int64_t xo = t * ldx + (int64_t) c * N;
    const float sc = 2.0f * sigm(inj[t * inj_ld + c] / (float) HC);
    if constexpr ((N & 3) == 0) {
        if ((((uintptr_t) r | (uintptr_t) (bo + t * N) | (uintptr_t) (w + c * N)) & 15u) == 0 &&
            (((uintptr_t) (xn16 + xo)) & 7u) == 0 && (xn16_lo == nullptr || (((uintptr_t) (xn16_lo + xo)) & 7u) == 0)) {
            constexpr int N4 = N / 4;
            float4* r4 = reinterpret_cast<float4*>(r);
            const float4* bo4 = reinterpret_cast<const float4*>(bo + t * N);
            const float4* w4 = reinterpret_cast<const float4*>(w + c * N);
            uint2* x4 = xn16 ? reinterpret_cast<uint2*>(xn16 + xo) : nullptr;
            uint2* xlo4 = xn16_lo ? reinterpret_cast<uint2*>(xn16_lo + xo) : nullptr;
            // #6776: the vector loads and stores stay, but the sum of squares must keep the scalar path's order
            // (thread t adds x*x over d = t + 256 k, k ascending), or rs differs in the last bit and the BF16 rows
            // flip near-ties.  The written row goes through shared memory so each thread can read its own
            // d = t + 256 k elements; x*x + ss is the same expression as gr_norm_rs_kernel's loop.
            float4 v[GRW_PER4];
            int k = 0;
#pragma unroll
            for (int d4 = threadIdx.x; d4 < N4; d4 += 256, ++k) {
                const float4 rv = r4[d4];
                const float4 bv = bo4[d4];
                const float4 xv = make_float4(fmaf(bv.x, sc, rv.x), fmaf(bv.y, sc, rv.y),
                                              fmaf(bv.z, sc, rv.z), fmaf(bv.w, sc, rv.w));
                r4[d4] = xv;
                v[k] = xv;
                reinterpret_cast<float4*>(xs)[d4] = xv;
            }
            __syncthreads();
            float ss = 0.0f;
#pragma unroll
            for (int d = threadIdx.x; d < N; d += 256) ss += xs[d] * xs[d];
            const float rs = rsqrtf(block_sum(ss, sh) / (float) N + eps);
            if (threadIdx.x == 0) rs_out[row] = rs;
            k = 0;
#pragma unroll
            for (int d4 = threadIdx.x; d4 < N4; d4 += 256, ++k) {
                const float4 wv = w4[d4];
                const float y0 = v[k].x * rs * wv.x, y1 = v[k].y * rs * wv.y;
                const float y2 = v[k].z * rs * wv.z, y3 = v[k].w * rs * wv.w;
                const uint16_t h0 = act16(y0), h1 = act16(y1), h2 = act16(y2), h3 = act16(y3);
                const uint16_t o0 = f16img ? bf_to_hf_conv(h0) : h0;
                const uint16_t o1 = f16img ? bf_to_hf_conv(h1) : h1;
                const uint16_t o2 = f16img ? bf_to_hf_conv(h2) : h2;
                const uint16_t o3 = f16img ? bf_to_hf_conv(h3) : h3;
                x4[d4] = make_uint2((uint32_t) o0 | ((uint32_t) o1 << 16), (uint32_t) o2 | ((uint32_t) o3 << 16));
                if (xlo4) {
                    const uint16_t l0 = bf_lo(y0, h0), l1 = bf_lo(y1, h1), l2 = bf_lo(y2, h2), l3 = bf_lo(y3, h3);
                    xlo4[d4] = make_uint2((uint32_t) l0 | ((uint32_t) l1 << 16), (uint32_t) l2 | ((uint32_t) l3 << 16));
                }
            }
            return;
        }
    }
    float v[GRW_PER];
    float ss = 0.0f;
    int k = 0;
#pragma unroll
    for (int d = threadIdx.x; d < N; d += 256, ++k) {
        const float x = fmaf(bo[t * N + d], sc, r[d]);
        r[d] = x;
        v[k] = x;
        ss += x * x;
    }
    const float rs = rsqrtf(block_sum(ss, sh) / (float) N + eps);
    if (threadIdx.x == 0) rs_out[row] = rs;
    k = 0;
#pragma unroll
    for (int d = threadIdx.x; d < N; d += 256, ++k) {
        const float x = v[k] * rs * w[c * N + d];
        const uint16_t h = act16(x);
        xn16[xo + d] = f16img ? bf_to_hf_conv(h) : h;
        if (xn16_lo) xn16_lo[xo + d] = bf_lo(x, h);
    }
}
// K9-C2 (STRATA_PF_FUSE_COMBINE_WRITE / STRATA_PF_FUSE_INJECT / STRATA_PF_DM16): 1-block-per-token deterministic HC write + next norm.
// - Reads bo ONCE (instead of HC=4x) when FUSE_COMBINE=false.
// - Fuses moe_combine directly into bo_v[GRW_PER4] registers when FUSE_COMBINE=true (0 bo DRAM traffic; bit-exact
//   with moe_combine4_kernel + gr_write_norm_rs_kernel when DM16=false; halves Dm reads when DM16=true).
// - Fuses next-half HC inject dot product (xn16 @ w_inj^T) when FUSE_INJ=true (0 atomics, 0 memsets, 0 xn16 re-read).
// Reloads xv from xs[N] (already in SMEM for exact scalar ss order) after block_sum to keep regs <= 48 and STACK:0.
// Built on CUDA and on HIP; the HIP launches are R9700-only (STRATA_R9700_Q4=1 on gfx1201), with DM16 and BF16 R16 support.
template <bool FUSE_INJ, bool FUSE_COMBINE, bool DM16 = false, bool R16 = false, bool FUSE_CVEC = false>
#if defined(__HIPCC__) || (defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 700))
__global__ void __launch_bounds__(256) gr_write_norm_rs_tok_kernel(
#else
__global__ void __launch_bounds__(256, 4) gr_write_norm_rs_tok_kernel(
#endif
    float* __restrict__ R,
    const float* __restrict__ bo,
    const void* __restrict__ dm_ptr,
    const int32_t* __restrict__ slot,
    const float* __restrict__ moe_w,
    const float* __restrict__ shared,
    const float* __restrict__ sg,
    const float* __restrict__ inj, int64_t inj_ld,
    const float* __restrict__ w_norm,
    const uint16_t* __restrict__ w_inj,
    float eps,
    float* __restrict__ rs_out,
    uint16_t* __restrict__ xn16,
    uint16_t* __restrict__ xn16_lo,
    float* __restrict__ inj_out,
    int64_t ldx, int f16img,
    const float* __restrict__ v_l = nullptr,
    const float* __restrict__ s_l = nullptr,
    const int* __restrict__ cv_on = nullptr,
    int cv_mode = 0) {
    static_assert((N & 3) == 0, "gr_write_norm_rs_tok_kernel requires N % 4 == 0");
    constexpr int N4 = N / 4;
    __shared__ float sh[32];
#if !defined(__HIPCC__)
    __shared__ __align__(16) float xs[N];   // CUDA: the v0.2.31 exact scalar ss order (gr_write_norm_rs_kernel's), unchanged
#endif
    __shared__ float s_sc[HC];
    __shared__ int64_t s_row[FUSE_COMBINE ? KU : 1];
    __shared__ float s_w[FUSE_COMBINE ? KU : 1];
    __shared__ float s_sg;
    __shared__ float inj_sh[FUSE_INJ ? HC : 1][8];

    const int tid = threadIdx.x;
    const int64_t t = (int64_t) blockIdx.x;

    if (tid < HC) s_sc[tid] = 2.0f * sigm(inj[t * inj_ld + tid] / (float) HC);
    if constexpr (FUSE_COMBINE) {
        if (tid < KU) {
            s_row[tid] = (int64_t) slot[t * KU + tid];
            s_w[tid] = moe_w[t * KU + tid];
        }
        if (tid == 0) s_sg = sigm(sg[t]);
    }
    pf_lds_barrier();

#if defined(__GFX12__)
    constexpr bool V8 = (N == 2048 && GRW_PER4 == 2 && (R16 || DM16 || FUSE_INJ));
#else
    constexpr bool V8 = false;
#endif
    float4 bo_v[GRW_PER4];
    if constexpr (FUSE_COMBINE) {
#pragma unroll
        for (int k = 0; k < GRW_PER4; ++k) bo_v[k] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        auto accum_expert = [&](int e) {
            const float we = s_w[e];
            const int64_t r = s_row[e];
            if constexpr (DM16 && V8) {
                const uint4 u = __ldg(reinterpret_cast<const uint4*>(reinterpret_cast<const uint16_t*>(dm_ptr) + r * N) + tid);
                bo_v[0].x = fmaf(we, __half2float(__ushort_as_half((uint16_t) (u.x & 0xffffu))), bo_v[0].x);
                bo_v[0].y = fmaf(we, __half2float(__ushort_as_half((uint16_t) (u.x >> 16))),      bo_v[0].y);
                bo_v[0].z = fmaf(we, __half2float(__ushort_as_half((uint16_t) (u.y & 0xffffu))), bo_v[0].z);
                bo_v[0].w = fmaf(we, __half2float(__ushort_as_half((uint16_t) (u.y >> 16))),      bo_v[0].w);
                bo_v[1].x = fmaf(we, __half2float(__ushort_as_half((uint16_t) (u.z & 0xffffu))), bo_v[1].x);
                bo_v[1].y = fmaf(we, __half2float(__ushort_as_half((uint16_t) (u.z >> 16))),      bo_v[1].y);
                bo_v[1].z = fmaf(we, __half2float(__ushort_as_half((uint16_t) (u.w & 0xffffu))), bo_v[1].z);
                bo_v[1].w = fmaf(we, __half2float(__ushort_as_half((uint16_t) (u.w >> 16))),      bo_v[1].w);
            } else if constexpr (DM16) {
                const uint2* dm2 = reinterpret_cast<const uint2*>(reinterpret_cast<const uint16_t*>(dm_ptr) + r * N);
#pragma unroll
                for (int k = 0; k < GRW_PER4; ++k) {
                    const int d4 = V8 ? (2 * tid + k) : (tid + k * 256);
                    if (d4 < N4) {
                        const uint2 u = __ldg(dm2 + d4);
                        bo_v[k].x = fmaf(we, __half2float(__ushort_as_half((uint16_t) (u.x & 0xffffu))), bo_v[k].x);
                        bo_v[k].y = fmaf(we, __half2float(__ushort_as_half((uint16_t) (u.x >> 16))),      bo_v[k].y);
                        bo_v[k].z = fmaf(we, __half2float(__ushort_as_half((uint16_t) (u.y & 0xffffu))), bo_v[k].z);
                        bo_v[k].w = fmaf(we, __half2float(__ushort_as_half((uint16_t) (u.y >> 16))),      bo_v[k].w);
                    }
                }
            } else {
                const float4* dm4 = reinterpret_cast<const float4*>(reinterpret_cast<const float*>(dm_ptr) + r * N);
#pragma unroll
                for (int k = 0; k < GRW_PER4; ++k) {
                    const int d4 = V8 ? (2 * tid + k) : (tid + k * 256);
                    if (d4 < N4) {
                        const float4 v = __ldg(dm4 + d4);
                        bo_v[k].x = fmaf(we, v.x, bo_v[k].x);
                        bo_v[k].y = fmaf(we, v.y, bo_v[k].y);
                        bo_v[k].z = fmaf(we, v.z, bo_v[k].z);
                        bo_v[k].w = fmaf(we, v.w, bo_v[k].w);
                    }
                }
            }
        };
        if constexpr (GRW_PER4 <= 2) {
#pragma unroll
            for (int e = 0; e < KU; ++e) accum_expert(e);
        } else {
#pragma unroll 1
            for (int e = 0; e < KU; ++e) accum_expert(e);
        }
        const float g = s_sg;
        const float4* sh4 = reinterpret_cast<const float4*>(shared + t * N);
#pragma unroll
        for (int k = 0; k < GRW_PER4; ++k) {
            const int d4 = V8 ? (2 * tid + k) : (tid + k * 256);
            if (d4 < N4) {
                const float4 shv = __ldg(sh4 + d4);
                bo_v[k] = make_float4(bo_v[k].x + shv.x * g, bo_v[k].y + shv.y * g,
                                      bo_v[k].z + shv.z * g, bo_v[k].w + shv.w * g);
            }
        }
    } else {
        const float4* bo4 = reinterpret_cast<const float4*>(bo + t * N);
#pragma unroll
        for (int k = 0; k < GRW_PER4; ++k) {
            const int d4 = V8 ? (2 * tid + k) : (tid + k * 256);
            if (d4 < N4) bo_v[k] = __ldg(bo4 + d4);
        }
    }

    float inj_acc[FUSE_INJ ? HC : 1];
    if constexpr (FUSE_INJ) {
#pragma unroll
        for (int j = 0; j < HC; ++j) inj_acc[j] = 0.0f;
    }
    const float cv_s = FUSE_CVEC ? *s_l : 0.0f;
    const bool cv_steer = FUSE_CVEC && (*cv_on != 0 && cv_s != 0.0f);
    const float4* cv_v4 = FUSE_CVEC ? reinterpret_cast<const float4*>(v_l) : nullptr;

#pragma unroll 1
    for (int c = 0; c < HC; ++c) {
        const int64_t row = t * HC + c;
        const float sc = s_sc[c];
        float4* r4 = R16 ? nullptr : reinterpret_cast<float4*>(R + row * N);
        uint2* r2 = R16 ? reinterpret_cast<uint2*>(reinterpret_cast<uint16_t*>(R) + row * N) : nullptr;
        const float4* w4 = reinterpret_cast<const float4*>(w_norm + (int64_t) c * N);
        const int64_t xo = t * ldx + (int64_t) c * N;
        uint2* x4 = reinterpret_cast<uint2*>(xn16 + xo);
        uint2* xlo4 = xn16_lo ? reinterpret_cast<uint2*>(xn16_lo + xo) : nullptr;
        float4 xv_reg[GRW_PER4];
        float ss = 0.0f;
        if constexpr (V8 && R16) {
            uint4* r8 = reinterpret_cast<uint4*>(reinterpret_cast<uint16_t*>(R) + row * N);
            const uint4 u = r8[tid];
            const float4 rv0 = make_float4(__uint_as_float(u.x << 16), __uint_as_float(u.x & 0xffff0000u),
                                           __uint_as_float(u.y << 16), __uint_as_float(u.y & 0xffff0000u));
            const float4 rv1 = make_float4(__uint_as_float(u.z << 16), __uint_as_float(u.z & 0xffff0000u),
                                           __uint_as_float(u.w << 16), __uint_as_float(u.w & 0xffff0000u));
            float4 xv0 = make_float4(fmaf(bo_v[0].x, sc, rv0.x), fmaf(bo_v[0].y, sc, rv0.y),
                                     fmaf(bo_v[0].z, sc, rv0.z), fmaf(bo_v[0].w, sc, rv0.w));
            float4 xv1 = make_float4(fmaf(bo_v[1].x, sc, rv1.x), fmaf(bo_v[1].y, sc, rv1.y),
                                     fmaf(bo_v[1].z, sc, rv1.z), fmaf(bo_v[1].w, sc, rv1.w));
            const uint16_t b0 = bf(xv0.x), b1 = bf(xv0.y), b2 = bf(xv0.z), b3 = bf(xv0.w);
            const uint16_t b4 = bf(xv1.x), b5 = bf(xv1.y), b6 = bf(xv1.z), b7 = bf(xv1.w);
            r8[tid] = make_uint4((uint32_t) b0 | ((uint32_t) b1 << 16), (uint32_t) b2 | ((uint32_t) b3 << 16),
                                 (uint32_t) b4 | ((uint32_t) b5 << 16), (uint32_t) b6 | ((uint32_t) b7 << 16));
            xv0 = make_float4(__uint_as_float((uint32_t) b0 << 16), __uint_as_float((uint32_t) b1 << 16),
                              __uint_as_float((uint32_t) b2 << 16), __uint_as_float((uint32_t) b3 << 16));
            xv1 = make_float4(__uint_as_float((uint32_t) b4 << 16), __uint_as_float((uint32_t) b5 << 16),
                              __uint_as_float((uint32_t) b6 << 16), __uint_as_float((uint32_t) b7 << 16));
            xv_reg[0] = xv0; xv_reg[1] = xv1;
            ss = fmaf(xv0.x, xv0.x, fmaf(xv0.y, xv0.y, fmaf(xv0.z, xv0.z, xv0.w * xv0.w)));
            ss = fmaf(xv1.x, xv1.x, fmaf(xv1.y, xv1.y, fmaf(xv1.z, xv1.z, fmaf(xv1.w, xv1.w, ss))));
        } else {
#pragma unroll
            for (int k = 0; k < GRW_PER4; ++k) {
                const int d4 = V8 ? (2 * tid + k) : (tid + k * 256);
                if (d4 < N4) {
                    float4 rv;
                    if constexpr (R16) {
                        const uint2 u = r2[d4];
                        rv = make_float4(__uint_as_float(u.x << 16), __uint_as_float(u.x & 0xffff0000u),
                                         __uint_as_float(u.y << 16), __uint_as_float(u.y & 0xffff0000u));
                    } else {
                        rv = r4[d4];
                    }
                    float4 xv = make_float4(fmaf(bo_v[k].x, sc, rv.x), fmaf(bo_v[k].y, sc, rv.y),
                                            fmaf(bo_v[k].z, sc, rv.z), fmaf(bo_v[k].w, sc, rv.w));
                    if constexpr (FUSE_CVEC) {
                        xv_reg[k] = xv;
                    } else {
                        if constexpr (R16) {
                            const uint16_t b0 = bf(xv.x), b1 = bf(xv.y), b2 = bf(xv.z), b3 = bf(xv.w);
                            r2[d4] = make_uint2((uint32_t) b0 | ((uint32_t) b1 << 16), (uint32_t) b2 | ((uint32_t) b3 << 16));
                            xv = make_float4(__uint_as_float((uint32_t) b0 << 16), __uint_as_float((uint32_t) b1 << 16),
                                             __uint_as_float((uint32_t) b2 << 16), __uint_as_float((uint32_t) b3 << 16));
                        } else {
                            r4[d4] = xv;
                        }
                        xv_reg[k] = xv;
#if defined(__HIPCC__)
                        ss = fmaf(xv.x, xv.x, ss);
                        ss = fmaf(xv.y, xv.y, ss);
                        ss = fmaf(xv.z, xv.z, ss);
                        ss = fmaf(xv.w, xv.w, ss);
#else
                        reinterpret_cast<float4*>(xs)[d4] = xv;
#endif
                    }
                }
            }
            if constexpr (FUSE_CVEC) {
                if (cv_steer) {
                    if (cv_mode == 0) {
                        float dot = 0.0f;
#pragma unroll
                        for (int k = 0; k < GRW_PER4; ++k) {
                            const int d4 = V8 ? (2 * tid + k) : (tid + k * 256);
                            if (d4 < N4) {
                                const float4 vv = __ldg(cv_v4 + d4);
                                dot = fmaf(xv_reg[k].x, vv.x, dot);
                                dot = fmaf(xv_reg[k].y, vv.y, dot);
                                dot = fmaf(xv_reg[k].z, vv.z, dot);
                                dot = fmaf(xv_reg[k].w, vv.w, dot);
                            }
                        }
                        const float ds = block_sum(dot, sh) * cv_s;
#pragma unroll
                        for (int k = 0; k < GRW_PER4; ++k) {
                            const int d4 = V8 ? (2 * tid + k) : (tid + k * 256);
                            if (d4 < N4) {
                                const float4 vv = __ldg(cv_v4 + d4);
                                xv_reg[k] = make_float4(fmaf(-ds, vv.x, xv_reg[k].x), fmaf(-ds, vv.y, xv_reg[k].y),
                                                        fmaf(-ds, vv.z, xv_reg[k].z), fmaf(-ds, vv.w, xv_reg[k].w));
                            }
                        }
                    } else {
#pragma unroll
                        for (int k = 0; k < GRW_PER4; ++k) {
                            const int d4 = V8 ? (2 * tid + k) : (tid + k * 256);
                            if (d4 < N4) {
                                const float4 vv = __ldg(cv_v4 + d4);
                                xv_reg[k] = make_float4(xv_reg[k].x + vv.x, xv_reg[k].y + vv.y,
                                                        xv_reg[k].z + vv.z, xv_reg[k].w + vv.w);
                            }
                        }
                    }
                }
#pragma unroll
                for (int k = 0; k < GRW_PER4; ++k) {
                    const int d4 = V8 ? (2 * tid + k) : (tid + k * 256);
                    if (d4 < N4) {
                        const float4 xv = xv_reg[k];
                        r4[d4] = xv;
#if defined(__HIPCC__)
                        ss = fmaf(xv.x, xv.x, ss);
                        ss = fmaf(xv.y, xv.y, ss);
                        ss = fmaf(xv.z, xv.z, ss);
                        ss = fmaf(xv.w, xv.w, ss);
#else
                        reinterpret_cast<float4*>(xs)[d4] = xv;
#endif
                    }
                }
            }
        }
#if !defined(__HIPCC__)
        __syncthreads();
#pragma unroll
        for (int d = tid; d < N; d += 256) ss += xs[d] * xs[d];
#endif
        const float rs = rsqrtf(block_sum(ss, sh) / (float) N + eps);
        if (tid == 0) rs_out[row] = rs;
        if constexpr (V8) {
            const float4 wv0 = __ldg(w4 + 2 * tid + 0);
            const float4 wv1 = __ldg(w4 + 2 * tid + 1);
            const float4 xv0 = xv_reg[0], xv1 = xv_reg[1];
            const float y0 = xv0.x * rs * wv0.x, y1 = xv0.y * rs * wv0.y, y2 = xv0.z * rs * wv0.z, y3 = xv0.w * rs * wv0.w;
            const float y4 = xv1.x * rs * wv1.x, y5 = xv1.y * rs * wv1.y, y6 = xv1.z * rs * wv1.z, y7 = xv1.w * rs * wv1.w;
            const uint16_t h0 = act16(y0), h1 = act16(y1), h2 = act16(y2), h3 = act16(y3);
            const uint16_t h4 = act16(y4), h5 = act16(y5), h6 = act16(y6), h7 = act16(y7);
            const uint16_t o0 = f16img ? bf_to_hf_conv(h0) : h0, o1 = f16img ? bf_to_hf_conv(h1) : h1;
            const uint16_t o2 = f16img ? bf_to_hf_conv(h2) : h2, o3 = f16img ? bf_to_hf_conv(h3) : h3;
            const uint16_t o4 = f16img ? bf_to_hf_conv(h4) : h4, o5 = f16img ? bf_to_hf_conv(h5) : h5;
            const uint16_t o6 = f16img ? bf_to_hf_conv(h6) : h6, o7 = f16img ? bf_to_hf_conv(h7) : h7;
            if (xn16) {
                reinterpret_cast<uint4*>(xn16 + xo)[tid] = make_uint4(
                    (uint32_t) o0 | ((uint32_t) o1 << 16), (uint32_t) o2 | ((uint32_t) o3 << 16),
                    (uint32_t) o4 | ((uint32_t) o5 << 16), (uint32_t) o6 | ((uint32_t) o7 << 16));
            }
            if (xlo4) {
                reinterpret_cast<uint4*>(xn16_lo + xo)[tid] = make_uint4(
                    (uint32_t) bf_lo(y0, h0) | ((uint32_t) bf_lo(y1, h1) << 16),
                    (uint32_t) bf_lo(y2, h2) | ((uint32_t) bf_lo(y3, h3) << 16),
                    (uint32_t) bf_lo(y4, h4) | ((uint32_t) bf_lo(y5, h5) << 16),
                    (uint32_t) bf_lo(y6, h6) | ((uint32_t) bf_lo(y7, h7) << 16));
            }
            if constexpr (FUSE_INJ) {
#if defined(__HIPCC__)
                const bool is_h16 = (g_act_f16 != 0) || (f16img != 0);
                const float fx0 = is_h16 ? __half2float(__ushort_as_half(o0)) : __uint_as_float((uint32_t) o0 << 16);
                const float fx1 = is_h16 ? __half2float(__ushort_as_half(o1)) : __uint_as_float((uint32_t) o1 << 16);
                const float fx2 = is_h16 ? __half2float(__ushort_as_half(o2)) : __uint_as_float((uint32_t) o2 << 16);
                const float fx3 = is_h16 ? __half2float(__ushort_as_half(o3)) : __uint_as_float((uint32_t) o3 << 16);
                const float fx4 = is_h16 ? __half2float(__ushort_as_half(o4)) : __uint_as_float((uint32_t) o4 << 16);
                const float fx5 = is_h16 ? __half2float(__ushort_as_half(o5)) : __uint_as_float((uint32_t) o5 << 16);
                const float fx6 = is_h16 ? __half2float(__ushort_as_half(o6)) : __uint_as_float((uint32_t) o6 << 16);
                const float fx7 = is_h16 ? __half2float(__ushort_as_half(o7)) : __uint_as_float((uint32_t) o7 << 16);
#else
                const float fx0 = __uint_as_float((uint32_t) h0 << 16), fx1 = __uint_as_float((uint32_t) h1 << 16);
                const float fx2 = __uint_as_float((uint32_t) h2 << 16), fx3 = __uint_as_float((uint32_t) h3 << 16);
                const float fx4 = __uint_as_float((uint32_t) h4 << 16), fx5 = __uint_as_float((uint32_t) h5 << 16);
                const float fx6 = __uint_as_float((uint32_t) h6 << 16), fx7 = __uint_as_float((uint32_t) h7 << 16);
#endif
#pragma unroll
                for (int j = 0; j < HC; ++j) {
                    const uint4 wi4 = __ldg(reinterpret_cast<const uint4*>(w_inj + (int64_t) j * D + (int64_t) c * N) + tid);
                    inj_acc[j] = fmaf(fx0, __uint_as_float(wi4.x << 16), inj_acc[j]);
                    inj_acc[j] = fmaf(fx1, __uint_as_float(wi4.x & 0xffff0000u), inj_acc[j]);
                    inj_acc[j] = fmaf(fx2, __uint_as_float(wi4.y << 16), inj_acc[j]);
                    inj_acc[j] = fmaf(fx3, __uint_as_float(wi4.y & 0xffff0000u), inj_acc[j]);
                    inj_acc[j] = fmaf(fx4, __uint_as_float(wi4.z << 16), inj_acc[j]);
                    inj_acc[j] = fmaf(fx5, __uint_as_float(wi4.z & 0xffff0000u), inj_acc[j]);
                    inj_acc[j] = fmaf(fx6, __uint_as_float(wi4.w << 16), inj_acc[j]);
                    inj_acc[j] = fmaf(fx7, __uint_as_float(wi4.w & 0xffff0000u), inj_acc[j]);
                }
            }
        } else {
#pragma unroll
            for (int k = 0; k < GRW_PER4; ++k) {
                const int d4 = tid + k * 256;
                if (d4 < N4) {
                    const float4 xv = xv_reg[k];
                    const float4 wv = __ldg(w4 + d4);
                    const float y0 = xv.x * rs * wv.x, y1 = xv.y * rs * wv.y;
                    const float y2 = xv.z * rs * wv.z, y3 = xv.w * rs * wv.w;
                    const uint16_t h0 = act16(y0), h1 = act16(y1), h2 = act16(y2), h3 = act16(y3);
                    const uint16_t o0 = f16img ? bf_to_hf_conv(h0) : h0;
                    const uint16_t o1 = f16img ? bf_to_hf_conv(h1) : h1;
                    const uint16_t o2 = f16img ? bf_to_hf_conv(h2) : h2;
                    const uint16_t o3 = f16img ? bf_to_hf_conv(h3) : h3;
                    if (x4) x4[d4] = make_uint2((uint32_t) o0 | ((uint32_t) o1 << 16), (uint32_t) o2 | ((uint32_t) o3 << 16));
                    if (xlo4) {
                        const uint16_t l0 = bf_lo(y0, h0), l1 = bf_lo(y1, h1), l2 = bf_lo(y2, h2), l3 = bf_lo(y3, h3);
                        xlo4[d4] = make_uint2((uint32_t) l0 | ((uint32_t) l1 << 16), (uint32_t) l2 | ((uint32_t) l3 << 16));
                    }
                    if constexpr (FUSE_INJ) {
#if defined(__HIPCC__)
                        const bool is_h16 = (g_act_f16 != 0) || (f16img != 0);
                        const float fx0 = is_h16 ? __half2float(__ushort_as_half(o0)) : __uint_as_float((uint32_t) o0 << 16);
                        const float fx1 = is_h16 ? __half2float(__ushort_as_half(o1)) : __uint_as_float((uint32_t) o1 << 16);
                        const float fx2 = is_h16 ? __half2float(__ushort_as_half(o2)) : __uint_as_float((uint32_t) o2 << 16);
                        const float fx3 = is_h16 ? __half2float(__ushort_as_half(o3)) : __uint_as_float((uint32_t) o3 << 16);
#else
                        const float fx0 = __uint_as_float((uint32_t) h0 << 16);
                        const float fx1 = __uint_as_float((uint32_t) h1 << 16);
                        const float fx2 = __uint_as_float((uint32_t) h2 << 16);
                        const float fx3 = __uint_as_float((uint32_t) h3 << 16);
#endif
#pragma unroll
                        for (int j = 0; j < HC; ++j) {
                            const uint2 wi2 = __ldg(reinterpret_cast<const uint2*>(w_inj + (int64_t) j * D + (int64_t) c * N) + d4);
                            inj_acc[j] = fmaf(fx0, __uint_as_float(wi2.x << 16), inj_acc[j]);
                            inj_acc[j] = fmaf(fx1, __uint_as_float(wi2.x & 0xffff0000u), inj_acc[j]);
                            inj_acc[j] = fmaf(fx2, __uint_as_float(wi2.y << 16), inj_acc[j]);
                            inj_acc[j] = fmaf(fx3, __uint_as_float(wi2.y & 0xffff0000u), inj_acc[j]);
                        }
                    }
                }
            }
        }
        __syncthreads();
    }

    if constexpr (FUSE_INJ) {
#pragma unroll
        for (int j = 0; j < HC; ++j) {
            const float s = warp_sum(inj_acc[j]);
            if ((tid & 31) == 0) inj_sh[j][tid >> 5] = s;
        }
        __syncthreads();
        if (tid < HC) {
            float tot = 0.0f;
#pragma unroll
            for (int wi_idx = 0; wi_idx < 8; ++wi_idx) tot += inj_sh[tid][wi_idx];
            inj_out[t * HC + tid] = tot;
        }
    }
}
#if !defined(__HIPCC__)

// ---- Scaled-FP16 Hyper-Connection Residual (STRATA_PF_R16=1, clean-room MIT)
// Stores R16 = fp16(R * 0.25f) (10-bit mantissa, range +-262,016), halving all 78 HC read + write DRAM hops.
// Schedule tuned on RTX 5090 sm_120 (1,200 NVRTC trials): L2 prefetch next stream, L2::256B loads, .wt R stores,
// zero SMEM xs staging (register-only ss), STACK:0.
__device__ __forceinline__ uint2 r16_ld_u2_nc256(const uint2* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint2 r;
    asm volatile("ld.global.L2::256B.v2.u32 {%0, %1}, [%2];" : "=r"(r.x), "=r"(r.y) : "l"(p) : "memory");
    return r;
#else
    return *p;
#endif
}
__device__ __forceinline__ void r16_st_u2_wt(uint2* p, uint2 v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("st.global.wt.v2.u32 [%0], {%1, %2};" :: "l"(p), "r"(v.x), "r"(v.y) : "memory");
#else
    *p = v;
#endif
}
__device__ __forceinline__ float r16_clamp_f16(float x) {
    // Saturate finite scaled values into FP16 range [-65504, 65504] so |R| >= 262,080 never becomes Inf -> NaN.
    if (x > 65504.0f) return 65504.0f;
    if (x < -65504.0f) return -65504.0f;
    return x;
}
__global__ void gr_f32_to_r16_kernel(const float4* __restrict__ R, uint2* __restrict__ R16, int64_t n4) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n4) return;
    const float4 v = R[i];
    const __half2 lo = __floats2half2_rn(r16_clamp_f16(v.x * 0.25f), r16_clamp_f16(v.y * 0.25f));
    const __half2 hi = __floats2half2_rn(r16_clamp_f16(v.z * 0.25f), r16_clamp_f16(v.w * 0.25f));
    R16[i] = make_uint2(*reinterpret_cast<const uint32_t*>(&lo), *reinterpret_cast<const uint32_t*>(&hi));
}
__global__ void gr_r16_to_f32_kernel(const uint2* __restrict__ R16, float4* __restrict__ R, int64_t n4) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n4) return;
    const uint2 u = R16[i];
    const float2 lo = __half22float2(*reinterpret_cast<const __half2*>(&u.x));
    const float2 hi = __half22float2(*reinterpret_cast<const __half2*>(&u.y));
    R[i] = make_float4(lo.x * 4.0f, lo.y * 4.0f, hi.x * 4.0f, hi.y * 4.0f);
}
__global__ void gr_r16_tap_rows_kernel(const uint16_t* __restrict__ R16, float* __restrict__ out,
                                       int64_t out_stride, int64_t n_embd, int hc) {
    const int64_t d = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t row = blockIdx.y;
    if (d >= n_embd) return;
    float s = 0.0f;
    for (int c = 0; c < hc; ++c) {
        const __half hv = *reinterpret_cast<const __half*>(R16 + (row * hc + c) * n_embd + d);
        s += __half2float(hv) * 4.0f;
    }
    out[row * out_stride + d] = s / (float) hc;
}
__global__ void gr_norm_rs_r16_kernel(const uint16_t* __restrict__ R16, const float* __restrict__ w, float eps,
                                      float* __restrict__ rs_out, uint16_t* __restrict__ xn16, int64_t ldx, int f16img) {
    __shared__ float sh[32];
    const int64_t row = blockIdx.x;
    const int c = (int) (row % HC);
    const uint16_t* r = R16 + row * N;
    const int64_t xo = (row / HC) * ldx + (int64_t) c * N;
    float ss = 0.0f;
    for (int d = threadIdx.x; d < N; d += blockDim.x) {
        const float rv = __half2float(*reinterpret_cast<const __half*>(r + d)) * 4.0f;
        ss += rv * rv;
    }
    const float rs = rsqrtf(block_sum(ss, sh) / (float) N + eps);
    if (threadIdx.x == 0) rs_out[row] = rs;
    const float rs4 = rs * 4.0f;
    for (int d = threadIdx.x; d < N; d += blockDim.x) {
        const float v = __half2float(*reinterpret_cast<const __half*>(r + d)) * rs4 * w[c * N + d];
        const uint16_t h = act16(v);
        xn16[xo + d] = f16img ? bf_to_hf_conv(h) : h;
    }
}
__global__ void gr_mix_r_r16_kernel(const uint16_t* __restrict__ R16, const float* __restrict__ rs,
                                    const float* __restrict__ w, const float* __restrict__ g, float* __restrict__ mixed,
                                    uint16_t* __restrict__ mixed16, int64_t T, uint16_t* __restrict__ mixed_h) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= T * N) return;
    const int64_t t = i / N, d = i % N;
    float s = 0.0f;
#pragma unroll
    for (int c = 0; c < HC; ++c) {
        const int64_t j = t * D + c * N + d;
        const float rv = __half2float(*reinterpret_cast<const __half*>(R16 + j)) * 4.0f;
        const float x = rv * rs[t * HC + c] * w[c * N + d];
        s = fmaf(x, sigm(g[j]), s);
    }
    s /= (float) HC;
    if (mixed) mixed[i] = s;
    if (mixed16) mixed16[i] = act16(s);
    if (mixed_h) mixed_h[i] = hf(s);
}
__global__ void gr_write_r16_kernel(uint16_t* __restrict__ R16, const float* __restrict__ bo,
                                    const float* __restrict__ inj, int64_t inj_ld, int64_t T) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= T * D) return;
    const int64_t t = i / D, c = (i % D) / N, d = i % N;
    const float rv = __half2float(*reinterpret_cast<const __half*>(R16 + i)) * 4.0f;
    const float xv = fmaf(bo[t * N + d], 2.0f * sigm(inj[t * inj_ld + c] / (float) HC), rv);
    const __half hv = __float2half_rn(r16_clamp_f16(xv * 0.25f));
    R16[i] = *reinterpret_cast<const uint16_t*>(&hv);
}
__device__ __forceinline__ size_t gr_mxfp8_sf_off(int r, int kb, int kb_pad) {
    const int rt = r >> 7;
    const int rm = r & 127;
    const int kt = kb >> 2;
    const int rk = kb & 3;
    const int outer_m = rm & 31;
    const int inner_m = rm >> 5;
    return ((size_t) rt * (size_t) (kb_pad >> 2) + (size_t) kt) * 512u + (size_t) outer_m * 16u +
           (size_t) inner_m * 4u + (size_t) rk;
}
__device__ __forceinline__ void gr_mxfp8_amax_ue8m0(float amax, uint8_t& ue8m0, float& inv) {
    if (amax > 0.0f) {
        const float req = amax * (1.0f / 448.0f);
        const uint32_t u = __float_as_uint(req);
        int e = (int) ((u >> 23) & 0xFFu) - 127;
        if ((u & 0x007FFFFFu) != 0u) ++e;
        e = max(-126, min(126, e));
        ue8m0 = (uint8_t) (e + 127);
        inv = __uint_as_float((uint32_t) (127 - e) << 23);
    } else {
        ue8m0 = 1u;
        inv = 0.0f;
    }
}
template <bool FUSE_INJ, bool FUSE_COMBINE, bool DM16, bool XN_FP8 = false>
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 700)
__global__ void __launch_bounds__(256) gr_write_norm_rs_r16_tok_kernel(
#else
__global__ void __launch_bounds__(256, GRW_PER4 <= 2 ? 3 : 2) gr_write_norm_rs_r16_tok_kernel(
#endif
    uint16_t* __restrict__ R16,
    const float* __restrict__ bo,
    const void* __restrict__ dm_ptr,
    const int32_t* __restrict__ slot,
    const float* __restrict__ moe_w,
    const float* __restrict__ shared,
    const float* __restrict__ sg,
    const float* __restrict__ inj, int64_t inj_ld,
    const float* __restrict__ w_norm,
    const uint16_t* __restrict__ w_inj,
    float eps,
    float* __restrict__ rs_out,
    uint16_t* __restrict__ xn16,
    float* __restrict__ inj_out,
    int64_t ldx,
    uint8_t* __restrict__ xn_fp8 = nullptr,
    uint8_t* __restrict__ xn_sf = nullptr,
    int64_t T_real = 0,
    int64_t T_al_up = 0) {
    static_assert((N & 3) == 0, "gr_write_norm_rs_r16_tok_kernel requires N % 4 == 0");
    constexpr int N4 = N / 4;
    constexpr int N8 = N / 8;
    __shared__ float sh[32];
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
    __shared__ __align__(16) uint2 s_R16[2][N4];
#endif
    __shared__ float s_sc[HC];
    __shared__ int64_t s_row[FUSE_COMBINE ? KU : 1];
    __shared__ float s_w[FUSE_COMBINE ? KU : 1];
    __shared__ float s_sg;
    __shared__ float inj_sh[FUSE_INJ ? HC : 1][8];

    const int tid = threadIdx.x;
    const int64_t t = (int64_t) blockIdx.x;
    if constexpr (XN_FP8) {
        if (t >= T_real) {
            if (t < T_al_up) {
                for (int d4 = tid; d4 < D / 4; d4 += 256)
                    reinterpret_cast<uint32_t*>(xn_fp8 + t * D)[d4] = 0u;
            }
            constexpr int kKbPad = ((D / 32) + 3) & ~3;
            for (int kb = tid; kb < kKbPad; kb += 256)
                xn_sf[gr_mxfp8_sf_off((int) t, kb, kKbPad)] = 0x7Fu;
            return;
        }
    }
    if (tid < HC) s_sc[tid] = 2.0f * sigm(inj[t * inj_ld + tid] / (float) HC);
    if constexpr (FUSE_COMBINE) {
        if (tid < KU) {
            s_row[tid] = (int64_t) slot[t * KU + tid];
            s_w[tid] = moe_w[t * KU + tid];
        }
        if (tid == 0) s_sg = sigm(sg[t]);
    }
    __syncthreads();

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const bool use_cp = ((N & 7) == 0) && ((reinterpret_cast<uintptr_t>(R16) & 15u) == 0);
    auto cp_stage_r16 = [&](int c_idx, int buf) {
        const uint4* src4 = reinterpret_cast<const uint4*>(R16 + (t * HC + c_idx) * N);
        uint4* dst4 = reinterpret_cast<uint4*>(s_R16[buf]);
        for (int i = tid; i < N8; i += 256) {
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::
                         "r"((unsigned) __cvta_generic_to_shared(dst4 + i)), "l"(src4 + i));
        }
        asm volatile("cp.async.commit_group;\n" ::);
    };
    if (use_cp) {
        cp_stage_r16(0, 0);
    } else {
        const uint2* r0 = reinterpret_cast<const uint2*>(R16 + (t * HC) * N);
#pragma unroll
        for (int k = 0; k < GRW_PER4; ++k) {
            const int d4 = tid + k * 256;
            if (d4 < N4) asm volatile("prefetch.global.L2 [%0];" :: "l"(r0 + d4));
        }
    }
    if constexpr (FUSE_COMBINE) {
        for (int off_b = tid * 128; off_b < N * 4; off_b += 256 * 128) {
            asm volatile("prefetch.global.L2 [%0];" :: "l"(
                reinterpret_cast<const uint8_t*>(shared + t * N) + off_b));
        }
        if constexpr (DM16) {
            constexpr int LINES_PER_ROW = (N * 2 + 127) / 128;
            for (int idx = tid; idx < KU * LINES_PER_ROW; idx += 256) {
                const int e_pf = idx / LINES_PER_ROW;
                const int off_b = (idx % LINES_PER_ROW) * 128;
                if (off_b < N * 2) {
                    asm volatile("prefetch.global.L2 [%0];" :: "l"(
                        reinterpret_cast<const uint8_t*>(dm_ptr) + s_row[e_pf] * (int64_t) (N * 2) + off_b));
                }
            }
        }
    }
#else
    constexpr bool use_cp = false;
#endif

    float4 bo_v[GRW_PER4];
    if constexpr (FUSE_COMBINE) {
#pragma unroll
        for (int k = 0; k < GRW_PER4; ++k) bo_v[k] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if constexpr (DM16 && (KU % 4) == 0) {
            for (int e0 = 0; e0 < KU; e0 += 4) {
                uint2 u4[4][GRW_PER4];
                float we4[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    we4[j] = s_w[e0 + j];
                    const uint2* dm2 = reinterpret_cast<const uint2*>(
                        reinterpret_cast<const uint16_t*>(dm_ptr) + s_row[e0 + j] * N);
#pragma unroll
                    for (int k = 0; k < GRW_PER4; ++k) {
                        const int d4 = tid + k * 256;
                        u4[j][k] = (d4 < N4) ? r16_ld_u2_nc256(dm2 + d4) : make_uint2(0u, 0u);
                    }
                }
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float we = we4[j];
#pragma unroll
                    for (int k = 0; k < GRW_PER4; ++k) {
                        const int d4 = tid + k * 256;
                        if (d4 < N4) {
                            const float2 lo = __half22float2(*reinterpret_cast<const __half2*>(&u4[j][k].x));
                            const float2 hi = __half22float2(*reinterpret_cast<const __half2*>(&u4[j][k].y));
                            bo_v[k].x = fmaf(we, lo.x, bo_v[k].x);
                            bo_v[k].y = fmaf(we, lo.y, bo_v[k].y);
                            bo_v[k].z = fmaf(we, hi.x, bo_v[k].z);
                            bo_v[k].w = fmaf(we, hi.y, bo_v[k].w);
                        }
                    }
                }
            }
        } else {
#pragma unroll 2
            for (int e = 0; e < KU; ++e) {
                const float we = s_w[e];
                const int64_t r = s_row[e];
                if constexpr (DM16) {
                    const uint2* dm2 = reinterpret_cast<const uint2*>(reinterpret_cast<const uint16_t*>(dm_ptr) + r * N);
#pragma unroll
                    for (int k = 0; k < GRW_PER4; ++k) {
                        const int d4 = tid + k * 256;
                        if (d4 < N4) {
                            const uint2 u = r16_ld_u2_nc256(dm2 + d4);
                            const float2 lo = __half22float2(*reinterpret_cast<const __half2*>(&u.x));
                            const float2 hi = __half22float2(*reinterpret_cast<const __half2*>(&u.y));
                            bo_v[k].x = fmaf(we, lo.x, bo_v[k].x);
                            bo_v[k].y = fmaf(we, lo.y, bo_v[k].y);
                            bo_v[k].z = fmaf(we, hi.x, bo_v[k].z);
                            bo_v[k].w = fmaf(we, hi.y, bo_v[k].w);
                        }
                    }
                } else {
                    const float4* dm4 = reinterpret_cast<const float4*>(reinterpret_cast<const float*>(dm_ptr) + r * N);
#pragma unroll
                    for (int k = 0; k < GRW_PER4; ++k) {
                        const int d4 = tid + k * 256;
                        if (d4 < N4) {
                            const float4 v = __ldg(dm4 + d4);
                            bo_v[k].x = fmaf(we, v.x, bo_v[k].x);
                            bo_v[k].y = fmaf(we, v.y, bo_v[k].y);
                            bo_v[k].z = fmaf(we, v.z, bo_v[k].z);
                            bo_v[k].w = fmaf(we, v.w, bo_v[k].w);
                        }
                    }
                }
            }
        }
        const float g = s_sg;
        const float4* sh4 = reinterpret_cast<const float4*>(shared + t * N);
#pragma unroll
        for (int k = 0; k < GRW_PER4; ++k) {
            const int d4 = tid + k * 256;
            if (d4 < N4) {
                const float4 shv = __ldg(sh4 + d4);
                bo_v[k] = make_float4(fmaf(shv.x, g, bo_v[k].x), fmaf(shv.y, g, bo_v[k].y),
                                      fmaf(shv.z, g, bo_v[k].z), fmaf(shv.w, g, bo_v[k].w));
            }
        }
    } else {
        const float4* bo4 = reinterpret_cast<const float4*>(bo + t * N);
#pragma unroll
        for (int k = 0; k < GRW_PER4; ++k) {
            const int d4 = tid + k * 256;
            if (d4 < N4) bo_v[k] = __ldg(bo4 + d4);
        }
    }

    float inj_acc[FUSE_INJ ? HC : 1];
    if constexpr (FUSE_INJ) {
#pragma unroll
        for (int j = 0; j < HC; ++j) inj_acc[j] = 0.0f;
    }

#pragma unroll 1
    for (int c = 0; c < HC; ++c) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        if (use_cp) {
            asm volatile("cp.async.wait_group 0;\n" ::);
            __syncthreads();
        }
#endif
        const int64_t row = t * HC + c;
        const float sc = s_sc[c];
        uint2* r2 = reinterpret_cast<uint2*>(R16 + row * N);
        const float4* w4 = reinterpret_cast<const float4*>(w_norm + (int64_t) c * N);
        const int64_t xo = t * ldx + (int64_t) c * N;
        uint2* x2 = reinterpret_cast<uint2*>(xn16 + xo);
        float4 xv[GRW_PER4];
        float ss = 0.0f;
#pragma unroll
        for (int k = 0; k < GRW_PER4; ++k) {
            const int d4 = tid + k * 256;
            if (d4 < N4) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                const uint2 ru = use_cp ? s_R16[c & 1][d4] : r16_ld_u2_nc256(r2 + d4);
#else
                const uint2 ru = r16_ld_u2_nc256(r2 + d4);
#endif
                const float2 rlo = __half22float2(*reinterpret_cast<const __half2*>(&ru.x));
                const float2 rhi = __half22float2(*reinterpret_cast<const __half2*>(&ru.y));
                const float4 cur = make_float4(fmaf(bo_v[k].x, sc, rlo.x * 4.0f), fmaf(bo_v[k].y, sc, rlo.y * 4.0f),
                                               fmaf(bo_v[k].z, sc, rhi.x * 4.0f), fmaf(bo_v[k].w, sc, rhi.y * 4.0f));
                xv[k] = cur;
                const __half2 slo = __floats2half2_rn(r16_clamp_f16(cur.x * 0.25f), r16_clamp_f16(cur.y * 0.25f));
                const __half2 shi = __floats2half2_rn(r16_clamp_f16(cur.z * 0.25f), r16_clamp_f16(cur.w * 0.25f));
                r16_st_u2_wt(r2 + d4, make_uint2(*reinterpret_cast<const uint32_t*>(&slo),
                                                 *reinterpret_cast<const uint32_t*>(&shi)));
                ss += cur.x * cur.x + cur.y * cur.y + cur.z * cur.z + cur.w * cur.w;
            }
        }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        if (c + 1 < HC) {
            if (use_cp) {
                cp_stage_r16(c + 1, (c & 1) ^ 1);
            } else {
                const uint2* rn = reinterpret_cast<const uint2*>(R16 + (t * HC + c + 1) * N);
#pragma unroll
                for (int k = 0; k < GRW_PER4; ++k) {
                    const int d4 = tid + k * 256;
                    if (d4 < N4) asm volatile("prefetch.global.L2 [%0];" :: "l"(rn + d4));
                }
            }
        }
#endif
        const float rs = rsqrtf(block_sum(ss, sh) / (float) N + eps);
        if (tid == 0) rs_out[row] = rs;
#pragma unroll
        for (int k = 0; k < GRW_PER4; ++k) {
            const int d4 = tid + k * 256;
            float y0 = 0.0f, y1 = 0.0f, y2 = 0.0f, y3 = 0.0f;
            uint16_t h0 = 0, h1 = 0, h2 = 0, h3 = 0;
            if (d4 < N4) {
                const float4 wv = __ldg(w4 + d4);
                y0 = xv[k].x * rs * wv.x; y1 = xv[k].y * rs * wv.y;
                y2 = xv[k].z * rs * wv.z; y3 = xv[k].w * rs * wv.w;
                if constexpr (!XN_FP8 || FUSE_INJ) {
                    h0 = act16(y0); h1 = act16(y1); h2 = act16(y2); h3 = act16(y3);
                }
                if constexpr (!XN_FP8) {
                    x2[d4] = make_uint2((uint32_t) h0 | ((uint32_t) h1 << 16), (uint32_t) h2 | ((uint32_t) h3 << 16));
                }
            }
            if constexpr (XN_FP8) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
                float amax = (d4 < N4) ? fmaxf(fmaxf(fabsf(y0), fabsf(y1)), fmaxf(fabsf(y2), fabsf(y3))) : 0.0f;
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
                if (d4 < N4) {
                    uint8_t ue8m0 = 1u;
                    float inv = 0.0f;
                    gr_mxfp8_amax_ue8m0(amax, ue8m0, inv);
                    uint16_t p0, p1;
                    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n" : "=h"(p0) : "f"(y0 * inv), "f"(y1 * inv));
                    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n" : "=h"(p1) : "f"(y2 * inv), "f"(y3 * inv));
                    reinterpret_cast<uint32_t*>(xn_fp8 + t * D + (int64_t) c * N)[d4] =
                        (uint32_t) p0 | ((uint32_t) p1 << 16);
                    if ((tid & 7) == 0) {
                        constexpr int kKbPad = ((D / 32) + 3) & ~3;
                        xn_sf[gr_mxfp8_sf_off((int) t, c * (N / 32) + (d4 >> 3), kKbPad)] = ue8m0;
                    }
                }
#else
                __trap();
#endif
            }
            if constexpr (FUSE_INJ) {
                if (d4 < N4) {
                    const float fx0 = __uint_as_float((uint32_t) h0 << 16);
                    const float fx1 = __uint_as_float((uint32_t) h1 << 16);
                    const float fx2 = __uint_as_float((uint32_t) h2 << 16);
                    const float fx3 = __uint_as_float((uint32_t) h3 << 16);
#pragma unroll
                    for (int j = 0; j < HC; ++j) {
                        const uint2 wi2 = __ldg(reinterpret_cast<const uint2*>(w_inj + (int64_t) j * D + (int64_t) c * N) + d4);
                        inj_acc[j] = fmaf(fx0, __uint_as_float(wi2.x << 16), inj_acc[j]);
                        inj_acc[j] = fmaf(fx1, __uint_as_float(wi2.x & 0xffff0000u), inj_acc[j]);
                        inj_acc[j] = fmaf(fx2, __uint_as_float(wi2.y << 16), inj_acc[j]);
                        inj_acc[j] = fmaf(fx3, __uint_as_float(wi2.y & 0xffff0000u), inj_acc[j]);
                    }
                }
            }
        }
    }

    if constexpr (FUSE_INJ) {
#pragma unroll
        for (int j = 0; j < HC; ++j) {
            const float s = warp_sum(inj_acc[j]);
            if ((tid & 31) == 0) inj_sh[j][tid >> 5] = s;
        }
        __syncthreads();
        if (tid < HC) {
            float tot = 0.0f;
#pragma unroll
            for (int wi_idx = 0; wi_idx < 8; ++wi_idx) tot += inj_sh[tid][wi_idx];
            inj_out[t * HC + tid] = tot;
        }
    }
}

// Streaming L2-evict-first load/store helpers for STRATA_PF_HC_WRITE_V8=1 (dead Dm/bo/shared/R16 traffic).
__device__ __forceinline__ uint4 r16_ld_u4_cs(const uint4* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint4 r;
    asm("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
        : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
    return r;
#else
    return *p;
#endif
}
__device__ __forceinline__ float4 r16_ld_f4_cs(const float4* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    float4 r;
    asm("ld.global.cs.v4.f32 {%0, %1, %2, %3}, [%4];"
        : "=f"(r.x), "=f"(r.y), "=f"(r.z), "=f"(r.w) : "l"(p));
    return r;
#else
    return *p;
#endif
}
__device__ __forceinline__ void r16_st_u4_cs(uint4* p, uint4 v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};"
                 :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
#else
    *p = v;
#endif
}

// STRATA_PF_HC_WRITE_V8=1 (opt-in, default 0, 0-ULP R16/rs/xn/sf + inj_out rel_err < 1e-6, STACK:0 LOCAL:0):
// 8-contiguous-element thread layout (N / 8 = 256 threads, 0 k-loop) for r16_live + dm16 + xnfp8 + inject
// on q4_lite (N=2048, HC=4, D=8192). Replaces the 8 KiB s_R16 SMEM double-buffer with a 2 KiB sh_q[512]
// reduction buffer (2,324 B SMEM total -> 4 CTAs/SM, 0 extra barriers) that matches r16_tok's exact strided-4
// ss reduction order so rs, xn16, xn_fp8, and xn_sf stay 0-ULP bit-exact and BF16 halfway ties never flip in
// inj_out. Uses 16-B ld.global.cs/st.global.cs streaming hints on dead Dm/bo/shared/R16, software-pipelines
// R16[c+1] in registers behind reduction/quant/inject, and reduces 32-element MXFP8 blocks across 4 threads
// (2 shuffles instead of 6, 1 8-B uint2 xn_fp8 store, 1 16-B uint4 __ldg w_inj load per HC stream).
template <bool FUSE_INJ, bool FUSE_COMBINE, bool DM16, bool XN_FP8 = false>
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 700)
__global__ void __launch_bounds__(256) gr_write_norm_rs_r16_v8_tok_kernel(
#else
__global__ void __launch_bounds__(256, 4) gr_write_norm_rs_r16_v8_tok_kernel(
#endif
    uint16_t* __restrict__ R16,
    const float* __restrict__ bo,
    const void* __restrict__ dm_ptr,
    const int32_t* __restrict__ slot,
    const float* __restrict__ moe_w,
    const float* __restrict__ shared,
    const float* __restrict__ sg,
    const float* __restrict__ inj, int64_t inj_ld,
    const float* __restrict__ w_norm,
    const uint16_t* __restrict__ w_inj,
    float eps,
    float* __restrict__ rs_out,
    uint16_t* __restrict__ xn16,
    float* __restrict__ inj_out,
    int64_t ldx,
    uint8_t* __restrict__ xn_fp8 = nullptr,
    uint8_t* __restrict__ xn_sf = nullptr,
    int64_t T_real = 0,
    int64_t T_al_up = 0) {
    if constexpr (N != 2048) {
        (void) R16; (void) bo; (void) dm_ptr; (void) slot; (void) moe_w; (void) shared; (void) sg;
        (void) inj; (void) inj_ld; (void) w_norm; (void) w_inj; (void) eps; (void) rs_out; (void) xn16;
        (void) inj_out; (void) ldx; (void) xn_fp8; (void) xn_sf; (void) T_real; (void) T_al_up;
        __trap();
        return;
    } else {
    __shared__ float sh[8];
    __shared__ alignas(8) float sh_q[512];
    __shared__ float s_sc[HC];
    __shared__ int64_t s_row[FUSE_COMBINE ? KU : 1];
    __shared__ float s_w[FUSE_COMBINE ? KU : 1];
    __shared__ float s_sg;
    __shared__ float inj_sh[FUSE_INJ ? HC : 1][8];

    const int tid = threadIdx.x;
    const int64_t t = (int64_t) blockIdx.x;
    if constexpr (XN_FP8) {
        if (t >= T_real) {
            if (t < T_al_up) {
                for (int d16 = tid; d16 < D / 16; d16 += 256)
                    reinterpret_cast<uint4*>(xn_fp8 + t * D)[d16] = make_uint4(0u, 0u, 0u, 0u);
            }
            constexpr int kKbPad = ((D / 32) + 3) & ~3;
            for (int kb = tid; kb < kKbPad; kb += 256)
                xn_sf[gr_mxfp8_sf_off((int) t, kb, kKbPad)] = 0x7Fu;
            return;
        }
    }
    if (tid < HC) s_sc[tid] = 2.0f * sigm(inj[t * inj_ld + tid] / (float) HC);
    if constexpr (FUSE_COMBINE) {
        if (tid < KU) {
            s_row[tid] = (int64_t) slot[t * KU + tid];
            s_w[tid] = moe_w[t * KU + tid];
        }
        if (tid == 0) s_sg = sigm(sg[t]);
    }
    __syncthreads();

    float4 bo0, bo1;
    if constexpr (FUSE_COMBINE) {
        bo0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        bo1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if constexpr (DM16 && (KU % 4) == 0) {
#pragma unroll
            for (int e0 = 0; e0 < KU; e0 += 4) {
                uint4 u4[4];
                float we4[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    we4[j] = s_w[e0 + j];
                    const uint4* dm8 = reinterpret_cast<const uint4*>(
                        reinterpret_cast<const uint16_t*>(dm_ptr) + s_row[e0 + j] * N);
                    u4[j] = r16_ld_u4_cs(dm8 + tid);
                }
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float we = we4[j];
                    const float2 h0 = __half22float2(*reinterpret_cast<const __half2*>(&u4[j].x));
                    const float2 h1 = __half22float2(*reinterpret_cast<const __half2*>(&u4[j].y));
                    const float2 h2 = __half22float2(*reinterpret_cast<const __half2*>(&u4[j].z));
                    const float2 h3 = __half22float2(*reinterpret_cast<const __half2*>(&u4[j].w));
                    bo0.x = fmaf(we, h0.x, bo0.x); bo0.y = fmaf(we, h0.y, bo0.y);
                    bo0.z = fmaf(we, h1.x, bo0.z); bo0.w = fmaf(we, h1.y, bo0.w);
                    bo1.x = fmaf(we, h2.x, bo1.x); bo1.y = fmaf(we, h2.y, bo1.y);
                    bo1.z = fmaf(we, h3.x, bo1.z); bo1.w = fmaf(we, h3.y, bo1.w);
                }
            }
        } else {
#pragma unroll 2
            for (int e = 0; e < KU; ++e) {
                const float we = s_w[e];
                const int64_t r = s_row[e];
                if constexpr (DM16) {
                    const uint4 u = r16_ld_u4_cs(
                        reinterpret_cast<const uint4*>(reinterpret_cast<const uint16_t*>(dm_ptr) + r * N) + tid);
                    const float2 h0 = __half22float2(*reinterpret_cast<const __half2*>(&u.x));
                    const float2 h1 = __half22float2(*reinterpret_cast<const __half2*>(&u.y));
                    const float2 h2 = __half22float2(*reinterpret_cast<const __half2*>(&u.z));
                    const float2 h3 = __half22float2(*reinterpret_cast<const __half2*>(&u.w));
                    bo0.x = fmaf(we, h0.x, bo0.x); bo0.y = fmaf(we, h0.y, bo0.y);
                    bo0.z = fmaf(we, h1.x, bo0.z); bo0.w = fmaf(we, h1.y, bo0.w);
                    bo1.x = fmaf(we, h2.x, bo1.x); bo1.y = fmaf(we, h2.y, bo1.y);
                    bo1.z = fmaf(we, h3.x, bo1.z); bo1.w = fmaf(we, h3.y, bo1.w);
                } else {
                    const float4* dm4 = reinterpret_cast<const float4*>(reinterpret_cast<const float*>(dm_ptr) + r * N);
                    const float4 v0 = r16_ld_f4_cs(dm4 + 2 * tid + 0);
                    const float4 v1 = r16_ld_f4_cs(dm4 + 2 * tid + 1);
                    bo0.x = fmaf(we, v0.x, bo0.x); bo0.y = fmaf(we, v0.y, bo0.y);
                    bo0.z = fmaf(we, v0.z, bo0.z); bo0.w = fmaf(we, v0.w, bo0.w);
                    bo1.x = fmaf(we, v1.x, bo1.x); bo1.y = fmaf(we, v1.y, bo1.y);
                    bo1.z = fmaf(we, v1.z, bo1.z); bo1.w = fmaf(we, v1.w, bo1.w);
                }
            }
        }
        const float g = s_sg;
        const float4* sh4 = reinterpret_cast<const float4*>(shared + t * N);
        const float4 sh0 = r16_ld_f4_cs(sh4 + 2 * tid + 0);
        const float4 sh1 = r16_ld_f4_cs(sh4 + 2 * tid + 1);
        bo0 = make_float4(fmaf(sh0.x, g, bo0.x), fmaf(sh0.y, g, bo0.y), fmaf(sh0.z, g, bo0.z), fmaf(sh0.w, g, bo0.w));
        bo1 = make_float4(fmaf(sh1.x, g, bo1.x), fmaf(sh1.y, g, bo1.y), fmaf(sh1.z, g, bo1.z), fmaf(sh1.w, g, bo1.w));
    } else {
        const float4* bo4 = reinterpret_cast<const float4*>(bo + t * N);
        bo0 = r16_ld_f4_cs(bo4 + 2 * tid + 0);
        bo1 = r16_ld_f4_cs(bo4 + 2 * tid + 1);
    }

    // Software-pipeline R16[c] loads in registers (16-B streaming load, 0 SMEM).
    uint4 ru_cur = r16_ld_u4_cs(reinterpret_cast<const uint4*>(R16 + (t * HC) * N) + tid);

    float inj_acc[FUSE_INJ ? HC : 1];
    if constexpr (FUSE_INJ) {
#pragma unroll
        for (int j = 0; j < HC; ++j) inj_acc[j] = 0.0f;
    }

#pragma unroll 1
    for (int c = 0; c < HC; ++c) {
        const int64_t row = t * HC + c;
        const float sc = s_sc[c];
        uint4* r8 = reinterpret_cast<uint4*>(R16 + row * N);
        const float2 r0 = __half22float2(*reinterpret_cast<const __half2*>(&ru_cur.x));
        const float2 r1 = __half22float2(*reinterpret_cast<const __half2*>(&ru_cur.y));
        const float2 r2 = __half22float2(*reinterpret_cast<const __half2*>(&ru_cur.z));
        const float2 r3 = __half22float2(*reinterpret_cast<const __half2*>(&ru_cur.w));
        const float4 xv0 = make_float4(fmaf(bo0.x, sc, r0.x * 4.0f), fmaf(bo0.y, sc, r0.y * 4.0f),
                                       fmaf(bo0.z, sc, r1.x * 4.0f), fmaf(bo0.w, sc, r1.y * 4.0f));
        const float4 xv1 = make_float4(fmaf(bo1.x, sc, r2.x * 4.0f), fmaf(bo1.y, sc, r2.y * 4.0f),
                                       fmaf(bo1.z, sc, r3.x * 4.0f), fmaf(bo1.w, sc, r3.y * 4.0f));
        const __half2 s0 = __floats2half2_rn(r16_clamp_f16(xv0.x * 0.25f), r16_clamp_f16(xv0.y * 0.25f));
        const __half2 s1 = __floats2half2_rn(r16_clamp_f16(xv0.z * 0.25f), r16_clamp_f16(xv0.w * 0.25f));
        const __half2 s2 = __floats2half2_rn(r16_clamp_f16(xv1.x * 0.25f), r16_clamp_f16(xv1.y * 0.25f));
        const __half2 s3 = __floats2half2_rn(r16_clamp_f16(xv1.z * 0.25f), r16_clamp_f16(xv1.w * 0.25f));
        r16_st_u4_cs(r8 + tid, make_uint4(*reinterpret_cast<const uint32_t*>(&s0),
                                          *reinterpret_cast<const uint32_t*>(&s1),
                                          *reinterpret_cast<const uint32_t*>(&s2),
                                          *reinterpret_cast<const uint32_t*>(&s3)));
        if (c + 1 < HC) {
            ru_cur = r16_ld_u4_cs(reinterpret_cast<const uint4*>(R16 + (t * HC + c + 1) * N) + tid);
        }
        // Match r16_tok's exact per-d4 square sum and strided-4 (tid, tid+256) reduction order
        // via 2 KiB sh_q[512] using the exact same 3 barriers as block_sum (zero extra barriers).
        sh_q[2 * tid + 0] = xv0.x * xv0.x + xv0.y * xv0.y + xv0.z * xv0.z + xv0.w * xv0.w;
        sh_q[2 * tid + 1] = xv1.x * xv1.x + xv1.y * xv1.y + xv1.z * xv1.z + xv1.w * xv1.w;
        pf_lds_barrier();
        {
            const int lane = tid & 31, w = tid >> 5;
            const float v = warp_sum(sh_q[tid] + sh_q[tid + 256]);
            if (lane == 0) sh[w] = v;
            pf_lds_barrier();
            float tot = (tid < 8) ? sh[tid] : 0.0f;
            if (w == 0) tot = warp_sum(tot);
            if (tid == 0) sh[0] = tot;
            pf_lds_barrier();
        }
        const float rs = rsqrtf(sh[0] / (float) N + eps);
        if (tid == 0) rs_out[row] = rs;

        const float4* w4 = reinterpret_cast<const float4*>(w_norm + (int64_t) c * N);
        const float4 wv0 = __ldg(w4 + 2 * tid + 0);
        const float4 wv1 = __ldg(w4 + 2 * tid + 1);
        const float y0 = xv0.x * rs * wv0.x, y1 = xv0.y * rs * wv0.y;
        const float y2 = xv0.z * rs * wv0.z, y3 = xv0.w * rs * wv0.w;
        const float y4 = xv1.x * rs * wv1.x, y5 = xv1.y * rs * wv1.y;
        const float y6 = xv1.z * rs * wv1.z, y7 = xv1.w * rs * wv1.w;

        uint16_t h0 = 0, h1 = 0, h2 = 0, h3 = 0, h4 = 0, h5 = 0, h6 = 0, h7 = 0;
        if constexpr (!XN_FP8 || FUSE_INJ) {
            h0 = act16(y0); h1 = act16(y1); h2 = act16(y2); h3 = act16(y3);
            h4 = act16(y4); h5 = act16(y5); h6 = act16(y6); h7 = act16(y7);
        }
        if constexpr (!XN_FP8) {
            const int64_t xo = t * ldx + (int64_t) c * N;
            reinterpret_cast<uint4*>(xn16 + xo)[tid] = make_uint4(
                (uint32_t) h0 | ((uint32_t) h1 << 16), (uint32_t) h2 | ((uint32_t) h3 << 16),
                (uint32_t) h4 | ((uint32_t) h5 << 16), (uint32_t) h6 | ((uint32_t) h7 << 16));
        }
        if constexpr (XN_FP8) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
            float amax = fmaxf(fmaxf(fmaxf(fabsf(y0), fabsf(y1)), fmaxf(fabsf(y2), fabsf(y3))),
                               fmaxf(fmaxf(fabsf(y4), fabsf(y5)), fmaxf(fabsf(y6), fabsf(y7))));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
            uint8_t ue8m0 = 1u;
            float inv = 0.0f;
            gr_mxfp8_amax_ue8m0(amax, ue8m0, inv);
            uint16_t p0, p1, p2, p3;
            asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n" : "=h"(p0) : "f"(y0 * inv), "f"(y1 * inv));
            asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n" : "=h"(p1) : "f"(y2 * inv), "f"(y3 * inv));
            asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n" : "=h"(p2) : "f"(y4 * inv), "f"(y5 * inv));
            asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n" : "=h"(p3) : "f"(y6 * inv), "f"(y7 * inv));
            reinterpret_cast<uint2*>(xn_fp8 + t * D + (int64_t) c * N)[tid] =
                make_uint2((uint32_t) p0 | ((uint32_t) p1 << 16), (uint32_t) p2 | ((uint32_t) p3 << 16));
            if ((tid & 3) == 0) {
                constexpr int kKbPad = ((D / 32) + 3) & ~3;
                xn_sf[gr_mxfp8_sf_off((int) t, c * (N / 32) + (tid >> 2), kKbPad)] = ue8m0;
            }
#else
            __trap();
#endif
        }
        if constexpr (FUSE_INJ) {
            const float fx0 = __uint_as_float((uint32_t) h0 << 16);
            const float fx1 = __uint_as_float((uint32_t) h1 << 16);
            const float fx2 = __uint_as_float((uint32_t) h2 << 16);
            const float fx3 = __uint_as_float((uint32_t) h3 << 16);
            const float fx4 = __uint_as_float((uint32_t) h4 << 16);
            const float fx5 = __uint_as_float((uint32_t) h5 << 16);
            const float fx6 = __uint_as_float((uint32_t) h6 << 16);
            const float fx7 = __uint_as_float((uint32_t) h7 << 16);
#pragma unroll
            for (int j = 0; j < HC; ++j) {
                const uint4 wi4 = __ldg(reinterpret_cast<const uint4*>(w_inj + (int64_t) j * D + (int64_t) c * N) + tid);
                inj_acc[j] = fmaf(fx0, __uint_as_float(wi4.x << 16), inj_acc[j]);
                inj_acc[j] = fmaf(fx1, __uint_as_float(wi4.x & 0xffff0000u), inj_acc[j]);
                inj_acc[j] = fmaf(fx2, __uint_as_float(wi4.y << 16), inj_acc[j]);
                inj_acc[j] = fmaf(fx3, __uint_as_float(wi4.y & 0xffff0000u), inj_acc[j]);
                inj_acc[j] = fmaf(fx4, __uint_as_float(wi4.z << 16), inj_acc[j]);
                inj_acc[j] = fmaf(fx5, __uint_as_float(wi4.z & 0xffff0000u), inj_acc[j]);
                inj_acc[j] = fmaf(fx6, __uint_as_float(wi4.w << 16), inj_acc[j]);
                inj_acc[j] = fmaf(fx7, __uint_as_float(wi4.w & 0xffff0000u), inj_acc[j]);
            }
        }
    }

    if constexpr (FUSE_INJ) {
#pragma unroll
        for (int j = 0; j < HC; ++j) {
            const float s = warp_sum(inj_acc[j]);
            if ((tid & 31) == 0) inj_sh[j][tid >> 5] = s;
        }
        __syncthreads();
        if (tid < HC) {
            float tot = 0.0f;
#pragma unroll
            for (int wi_idx = 0; wi_idx < 8; ++wi_idx) tot += inj_sh[tid][wi_idx];
            inj_out[t * HC + tid] = tot;
        }
    }
    }
}
#endif
// S23 (opt-in STRATA_CVEC_FUSE=1): a steered layer's FFN write, its control vector and the next half's norm in one
// pass over R (was gr_write + cvec_apply + gr_norm_rs: three).  The write is gr_write_kernel's, the vector
// cvec_kernel's (the same per-thread dot order over d = tid + 256 k, the same two-level xor reduction), the norm
// gr_norm_rs_kernel's (the same ss order and block_sum): the same bits.
__global__ void __launch_bounds__(256) gr_write_cvec_norm_rs_kernel(
    float* __restrict__ R, const float* __restrict__ bo, const float* __restrict__ inj, int64_t inj_ld,
    const float* __restrict__ v_l, const float* __restrict__ s_l, const int* __restrict__ on, int mode,
    const float* __restrict__ w, float eps, float* __restrict__ rs_out, uint16_t* __restrict__ xn16,
    uint16_t* __restrict__ xn16_lo, int64_t ldx, int f16img) {
    __shared__ float sh[32];
    __shared__ float part[8];
    const int64_t row = blockIdx.x;                 // t * 4 + c
    const int64_t t = row / HC;
    const int c = (int) (row % HC);
    float* r = R + row * N;
    const float sc = 2.0f * sigm(inj[t * inj_ld + c] / (float) HC);
    const float s = *s_l;
    const bool steer = *on != 0 && s != 0.0f;
    float x[GRW_PER];
    float dot = 0.0f;
    int k = 0;
#pragma unroll
    for (int d = threadIdx.x; d < N; d += 256, ++k) {
        const float xv = fmaf(bo[t * N + d], sc, r[d]);
        x[k] = xv;
        if (steer && mode == 0) dot = fmaf(xv, v_l[d], dot);
    }
    if (steer && mode == 0) {
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, o);
        if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = dot;
        __syncthreads();
        if (threadIdx.x < 32) {
            float p = threadIdx.x < 8 ? part[threadIdx.x] : 0.0f;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) p += __shfl_xor_sync(0xffffffffu, p, o);
            if (threadIdx.x == 0) part[0] = p;
        }
        __syncthreads();
        dot = part[0] * s;
    }
    float ss = 0.0f;
    k = 0;
#pragma unroll
    for (int d = threadIdx.x; d < N; d += 256, ++k) {
        float xv = x[k];
        if (steer) xv = mode == 0 ? fmaf(-dot, v_l[d], xv) : xv + v_l[d];
        r[d] = xv;
        x[k] = xv;
        ss += xv * xv;
    }
    const float rs = rsqrtf(block_sum(ss, sh) / (float) N + eps);
    if (threadIdx.x == 0) rs_out[row] = rs;
    k = 0;
#pragma unroll
    for (int d = threadIdx.x; d < N; d += 256, ++k) {
        const float y = x[k] * rs * w[c * N + d];
        const uint16_t h = act16(y);
        xn16[t * ldx + (int64_t) c * N + d] = f16img ? bf_to_hf_conv(h) : h;
        if (xn16_lo) xn16_lo[t * ldx + (int64_t) c * N + d] = bf_lo(y, h);
    }
}
__global__ void gr_silu_kernel(const float* __restrict__ lo, uint16_t* __restrict__ lo16, uint16_t* __restrict__ lo16_lo,
                               int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float x = lo[i] / (float) HC;
    const float v = x / (1.0f + __expf(-x));
    const uint16_t h = act16(v);
    lo16[i] = h;
    if (lo16_lo) lo16_lo[i] = bf_lo(v, h);
}
__global__ void gr_silu4_kernel(const float4* __restrict__ lo, uint2* __restrict__ lo16, int64_t n4) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n4) return;
    const float4 a = lo[i];
    const float x0 = a.x / (float) HC, x1 = a.y / (float) HC, x2 = a.z / (float) HC, x3 = a.w / (float) HC;
    const uint16_t h0 = act16(x0 / (1.0f + __expf(-x0)));
    const uint16_t h1 = act16(x1 / (1.0f + __expf(-x1)));
    const uint16_t h2 = act16(x2 / (1.0f + __expf(-x2)));
    const uint16_t h3 = act16(x3 / (1.0f + __expf(-x3)));
    lo16[i] = make_uint2((uint32_t) h0 | ((uint32_t) h1 << 16), (uint32_t) h2 | ((uint32_t) h3 << 16));
}
__global__ void gr_mix_kernel(const float* __restrict__ xn, const float* __restrict__ g, float* __restrict__ mixed,
                              uint16_t* __restrict__ mixed16, int64_t T, uint16_t* __restrict__ mixed_h,
                              uint16_t* __restrict__ mixed16_lo) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= T * N) return;
    const int64_t t = i / N, d = i % N;
    float s = 0.0f;
#pragma unroll
    for (int c = 0; c < HC; ++c) {
        const int64_t j = t * D + c * N + d;
        s = fmaf(xn[j], sigm(g[j]), s);
    }
    s /= (float) HC;
    if (mixed) mixed[i] = s;
    if (mixed16) {
        const uint16_t h = act16(s);
        mixed16[i] = h;
        if (mixed16_lo) mixed16_lo[i] = bf_lo(s, h);
    }
    if (mixed_h) mixed_h[i] = hf(s);
}
__global__ void gr_write_kernel(float* __restrict__ R, const float* __restrict__ bo, const float* __restrict__ inj,
                                int64_t inj_ld, int64_t T) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= T * D) return;
    const int64_t t = i / D, c = (i % D) / N, d = i % N;
    R[i] = fmaf(bo[t * N + d], 2.0f * sigm(inj[t * inj_ld + c] / (float) HC), R[i]);
}
__global__ void gr_broadcast_kernel(const float* __restrict__ e, float* __restrict__ R, int64_t T) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= T * D) return;
    const int64_t t = i / D, d = i % N;
    R[i] = e[t * N + d];
}
__global__ void gr_broadcast_r16_kernel(const float* __restrict__ e, uint16_t* __restrict__ R16, int64_t T) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= T * D) return;
    const int64_t t = i / D, d = i % N;
    R16[i] = bf(e[t * N + d]);
}
__global__ void gr_norm_rs_rb16_kernel(const uint16_t* __restrict__ R16, const float* __restrict__ w, float eps,
                                      float* __restrict__ rs_out, uint16_t* __restrict__ xn16, int64_t ldx, int f16img) {
    __shared__ float sh[32];
    const int64_t row = blockIdx.x, t = row / HC, c = row % HC;
    const uint16_t* r = R16 + row * N;
    const float* wc = w + c * N;
    float ss = 0.0f;
    for (int d = threadIdx.x; d < N; d += blockDim.x) {
        const float v = __uint_as_float((uint32_t) r[d] << 16);
        ss = fmaf(v, v, ss);
    }
    const float rs = rsqrtf(block_sum(ss, sh) / (float) N + eps);
    if (threadIdx.x == 0) rs_out[row] = rs;
    uint16_t* o = xn16 + t * ldx + c * N;
    for (int d = threadIdx.x; d < N; d += blockDim.x) {
        const float x = __uint_as_float((uint32_t) r[d] << 16) * rs * wc[d];
        o[d] = f16img ? hf(x) : act16(x);
    }
}
__global__ void gr_mix_r_rb16_kernel(const uint16_t* __restrict__ R16, const float* __restrict__ rs,
                                    const float* __restrict__ w, const float* __restrict__ g, float* __restrict__ mixed,
                                    uint16_t* __restrict__ mixed16, uint16_t* __restrict__ mixed_h, int64_t T) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= T * N) return;
    const int64_t t = i / N, d = i % N;
    float s = 0.0f;
#pragma unroll
    for (int c = 0; c < HC; ++c) {
        const int64_t j = t * D + c * N + d;
        const float x = __uint_as_float((uint32_t) R16[j] << 16) * rs[t * HC + c] * w[c * N + d];
        s = fmaf(x, sigm(g[j]), s);
    }
    s /= (float) HC;
    if (mixed) mixed[i] = s;
    if (mixed16) mixed16[i] = act16(s);
    if (mixed_h) mixed_h[i] = hf(s);
}
__global__ void gr_write_rb16_kernel(uint16_t* __restrict__ R16, const float* __restrict__ bo, const float* __restrict__ inj,
                                    int64_t inj_ld, int64_t T) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= T * D) return;
    const int64_t t = i / D, c = (i % D) / N, d = i % N;
    const float rv = __uint_as_float((uint32_t) R16[i] << 16);
    R16[i] = bf(fmaf(bo[t * N + d], 2.0f * sigm(inj[t * inj_ld + c] / (float) HC), rv));
}
__global__ void r16_to_f32_kernel(const uint16_t* __restrict__ src, float* __restrict__ dst, int64_t n4) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n4) return;
    const uint2 u = reinterpret_cast<const uint2*>(src)[i];
    reinterpret_cast<float4*>(dst)[i] = make_float4(
        __uint_as_float(u.x << 16), __uint_as_float(u.x & 0xffff0000u),
        __uint_as_float(u.y << 16), __uint_as_float(u.y & 0xffff0000u));
}
__global__ void f32_to_r16_kernel(const float* __restrict__ src, uint16_t* __restrict__ dst, int64_t n4) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n4) return;
    const float4 v = reinterpret_cast<const float4*>(src)[i];
    const uint16_t b0 = bf(v.x), b1 = bf(v.y), b2 = bf(v.z), b3 = bf(v.w);
    reinterpret_cast<uint2*>(dst)[i] = make_uint2((uint32_t) b0 | ((uint32_t) b1 << 16), (uint32_t) b2 | ((uint32_t) b3 << 16));
}

// ---------------------------------------------------------------- GDN
__global__ void gdn_gates_kernel(const float* __restrict__ ab, const float* __restrict__ dt,
                                 const float* __restrict__ ssm_a, float* __restrict__ gate, float* __restrict__ beta,
                                 int64_t T) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= T * HV) return;
    const int64_t t = i / HV, h = i % HV;
    const float v = ab[t * 2 * HV + h] + dt[h];
    gate[i] = (v > 20.0f ? v : log1pf(__expf(v))) * ssm_a[h];
    beta[i] = sigm(ab[t * 2 * HV + HV + h]);
}
__global__ void gdn_gates4_kernel(const float4* __restrict__ ab, const float4* __restrict__ dt,
                                  const float4* __restrict__ ssm_a, float4* __restrict__ gate,
                                  float4* __restrict__ beta, int64_t T) {
    constexpr int HV4 = HV / 4;
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= T * HV4) return;
    const int64_t t = i / HV4;
    const int h = (int) (i % HV4);
    const float4 a4 = ab[t * 2 * HV4 + h];
    const float4 b4 = ab[t * 2 * HV4 + HV4 + h];
    const float4 d4 = dt[h];
    const float4 s4 = ssm_a[h];
    auto gop = [](float a, float d, float s) -> float {
        const float v = a + d;
        return (v > 20.0f ? v : log1pf(__expf(v))) * s;
    };
    gate[i] = make_float4(gop(a4.x, d4.x, s4.x), gop(a4.y, d4.y, s4.y), gop(a4.z, d4.z, s4.z), gop(a4.w, d4.w, s4.w));
    beta[i] = make_float4(sigm(b4.x), sigm(b4.y), sigm(b4.z), sigm(b4.w));
}
// one thread per channel, walks the chunk; then a second kernel normalises
__global__ void gdn_conv_kernel(float* __restrict__ hist, const float* __restrict__ qkv, const float* __restrict__ w,
                                float* __restrict__ h, int64_t T) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    float v0 = hist[c * 3], v1 = hist[c * 3 + 1], v2 = hist[c * 3 + 2];
    const float w0 = w[c * 4], w1 = w[c * 4 + 1], w2 = w[c * 4 + 2], w3 = w[c * 4 + 3];
    for (int64_t t = 0; t < T; ++t) {
        const float x = qkv[t * C + c];
        const float s = v0 * w0 + v1 * w1 + v2 * w2 + x * w3;
        h[t * C + c] = s / (1.0f + __expf(-s));
        v0 = v1; v1 = v2; v2 = x;
    }
    hist[c * 3] = v0; hist[c * 3 + 1] = v1; hist[c * 3 + 2] = v2;
}
// C-3: the same 4-tap causal conv, tiled over tokens: thread (c, tile) reads its tile's 3 predecessors from the
// chunk (or the history before it) instead of carrying them - the conv reads inputs, not its own outputs, so the
// tiles are independent. The same expression per element (so the same bits); the history is written afterwards.
constexpr int CONV_TILE = 64;
__global__ void gdn_conv_tiled_kernel(const float* __restrict__ hist, const float* __restrict__ qkv,
                                      const float* __restrict__ w, float* __restrict__ h, int64_t T) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    const int64_t t0 = (int64_t) blockIdx.y * CONV_TILE;
    if (t0 >= T) return;
    const int64_t t1 = t0 + CONV_TILE < T ? t0 + CONV_TILE : T;
    auto input = [&](int64_t t) -> float { return t >= 0 ? qkv[t * C + c] : hist[c * 3 + (int) (t + 3)]; };
    float v0 = input(t0 - 3), v1 = input(t0 - 2), v2 = input(t0 - 1);
    const float w0 = w[c * 4], w1 = w[c * 4 + 1], w2 = w[c * 4 + 2], w3 = w[c * 4 + 3];
    for (int64_t t = t0; t < t1; ++t) {
        const float x = qkv[t * C + c];
        const float s = v0 * w0 + v1 * w1 + v2 * w2 + x * w3;
        h[t * C + c] = s / (1.0f + __expf(-s));
        v0 = v1; v1 = v2; v2 = x;
    }
}
#if defined(__HIPCC__)
// Aurora (S23, opt-in STRATA_GDN_CONVL2=1): gdn_conv_tiled_kernel with gdn_l2_kernel folded in.  A block's 128 threads
// are the 128 channels of one head, so for the q / k heads (block < 2 HK) the norm's sum of squares is the block's:
// the same warp_sum, the same four partials added in the same order, the same v * rsqrtf(ss + eps) on the same
// stored value - the same bits, without writing h and reading it back (16 tokens per round).
__global__ void gdn_conv_l2_kernel(const float* __restrict__ hist, const float* __restrict__ qkv,
                                   const float* __restrict__ w, float* __restrict__ h, int64_t T, float eps) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t t0 = (int64_t) blockIdx.y * CONV_TILE;
    if (t0 >= T) return;
    const int64_t t1 = t0 + CONV_TILE < T ? t0 + CONV_TILE : T;
    auto input = [&](int64_t t) -> float { return t >= 0 ? qkv[t * C + c] : hist[c * 3 + (int) (t + 3)]; };
    float v0 = input(t0 - 3), v1 = input(t0 - 2), v2 = input(t0 - 1);
    const float w0 = w[c * 4], w1 = w[c * 4 + 1], w2 = w[c * 4 + 2], w3 = w[c * 4 + 3];
    for (int64_t t = t0; t < t1; ++t) {   // gdn_conv_tiled_kernel's loop, verbatim
        const float x = qkv[t * C + c];
        const float s = v0 * w0 + v1 * w1 + v2 * w2 + x * w3;
        h[t * C + c] = s / (1.0f + __expf(-s));
        v0 = v1; v1 = v2; v2 = x;
    }
    if (blockIdx.x >= 2 * HK) return;   // v channels: no norm
    __shared__ float part[16][4];
    for (int64_t tb = t0; tb < t1; tb += 16) {
        const int n = (int) (t1 - tb < 16 ? t1 - tb : 16);
        for (int j = 0; j < n; ++j) {   // (each thread reads back its own stored value)
            const float v = h[(tb + j) * C + c];
            // gdn_l2_kernel as the compiler built it: the first xor step adds the partner's rounded square to an
            // unrounded own one (an fma), the other steps are plain adds - spelled out so no contraction can differ
            float sq = __fmaf_rn(v, v, __shfl_xor_sync(0xffffffffu, __fmul_rn(v, v), 16));
#pragma unroll
            for (int o = 8; o > 0; o >>= 1) sq = __fadd_rn(sq, __shfl_xor_sync(0xffffffffu, sq, o));
            if ((threadIdx.x & 31) == 0) part[j][threadIdx.x >> 5] = sq;
        }
        __syncthreads();
        for (int j = 0; j < n; ++j) {
            const float ss = part[j][0] + part[j][1] + part[j][2] + part[j][3];
            h[(tb + j) * C + c] = h[(tb + j) * C + c] * rsqrtf(ss + eps);
        }
        __syncthreads();
    }
}
#else
// CUDA (STRATA_GDN_CONVL2=1, desktop sm_120 default on / =0 opt-out): single-pass 4-tap causal conv + SiLU + bit-exact
// q/k L2 norm in registers (never writes unnormalized h or runs gdn_l2_kernel). Walks token tiles in reverse so the
// tail of qkv just written by attn_qkv hits L2 first; processes 4 tokens/iter (4x MLP, 1 barrier per 4 tokens on Q/K
// heads via double-buffered 128-B SMEM, 0 barriers on V heads). Uses the exact __fmaf_rn / __fadd_rn warp reduction of
// gdn_l2_kernel so the outputs are bit-for-bit identical to gdn_conv_tiled_kernel + gdn_l2_kernel.
constexpr int CONV_L2_TILE = 128;
__device__ __forceinline__ float l2_warp_sq(float v) {
    float sq = __fmaf_rn(v, v, __shfl_xor_sync(0xffffffffu, __fmul_rn(v, v), 16));
#pragma unroll
    for (int o = 8; o > 0; o >>= 1) sq = __fadd_rn(sq, __shfl_xor_sync(0xffffffffu, sq, o));
    return sq;
}
__global__ void __launch_bounds__(128, 8) gdn_conv_l2_reg_kernel(const float* __restrict__ hist,
                                                              const float* __restrict__ qkv,
                                                              const float* __restrict__ w,
                                                              float* __restrict__ h,
                                                              int64_t T, float eps) {
    const int tid = threadIdx.x;
    const int c = blockIdx.x * 128 + tid;
    const int64_t tile = (int64_t) (gridDim.y - 1 - blockIdx.y);
    const int64_t t0 = tile * CONV_L2_TILE;
    if (t0 >= T) return;
    const int64_t t1 = t0 + CONV_L2_TILE < T ? t0 + CONV_L2_TILE : T;
    auto input = [&](int64_t t) -> float { return t >= 0 ? qkv[t * C + c] : hist[c * 3 + (int) (t + 3)]; };
    float v0 = input(t0 - 3), v1 = input(t0 - 2), v2 = input(t0 - 1);
    const float w0 = w[c * 4], w1 = w[c * 4 + 1], w2 = w[c * 4 + 2], w3 = w[c * 4 + 3];
    if (blockIdx.x >= 2 * HK) {
        int64_t t = t0;
        for (; t + 3 < t1; t += 4) {
            const float x0 = qkv[(t + 0) * C + c];
            const float x1 = qkv[(t + 1) * C + c];
            const float x2 = qkv[(t + 2) * C + c];
            const float x3 = qkv[(t + 3) * C + c];
            const float s0 = v0 * w0 + v1 * w1 + v2 * w2 + x0 * w3;
            const float s1 = v1 * w0 + v2 * w1 + x0 * w2 + x1 * w3;
            const float s2 = v2 * w0 + x0 * w1 + x1 * w2 + x2 * w3;
            const float s3 = x0 * w0 + x1 * w1 + x2 * w2 + x3 * w3;
            h[(t + 0) * C + c] = s0 / (1.0f + __expf(-s0));
            h[(t + 1) * C + c] = s1 / (1.0f + __expf(-s1));
            h[(t + 2) * C + c] = s2 / (1.0f + __expf(-s2));
            h[(t + 3) * C + c] = s3 / (1.0f + __expf(-s3));
            v0 = x1; v1 = x2; v2 = x3;
        }
        for (; t < t1; ++t) {
            const float x = qkv[t * C + c];
            const float s = v0 * w0 + v1 * w1 + v2 * w2 + x * w3;
            h[t * C + c] = s / (1.0f + __expf(-s));
            v0 = v1; v1 = v2; v2 = x;
        }
        return;
    }
    __shared__ float part[2][4][4];
    const int lane = tid & 31, warp = tid >> 5;
    int buf = 0;
    int64_t t = t0;
    for (; t + 3 < t1; t += 4, buf ^= 1) {
        const float x0 = qkv[(t + 0) * C + c];
        const float x1 = qkv[(t + 1) * C + c];
        const float x2 = qkv[(t + 2) * C + c];
        const float x3 = qkv[(t + 3) * C + c];
        const float s0 = v0 * w0 + v1 * w1 + v2 * w2 + x0 * w3;
        const float s1 = v1 * w0 + v2 * w1 + x0 * w2 + x1 * w3;
        const float s2 = v2 * w0 + x0 * w1 + x1 * w2 + x2 * w3;
        const float s3 = x0 * w0 + x1 * w1 + x2 * w2 + x3 * w3;
        const float o0 = s0 / (1.0f + __expf(-s0));
        const float o1 = s1 / (1.0f + __expf(-s1));
        const float o2 = s2 / (1.0f + __expf(-s2));
        const float o3 = s3 / (1.0f + __expf(-s3));
        v0 = x1; v1 = x2; v2 = x3;
        const float q0 = l2_warp_sq(o0);
        const float q1 = l2_warp_sq(o1);
        const float q2 = l2_warp_sq(o2);
        const float q3 = l2_warp_sq(o3);
        if (lane == 0) {
            part[buf][0][warp] = q0;
            part[buf][1][warp] = q1;
            part[buf][2][warp] = q2;
            part[buf][3][warp] = q3;
        }
        __syncthreads();
        const float ss0 = part[buf][0][0] + part[buf][0][1] + part[buf][0][2] + part[buf][0][3];
        const float ss1 = part[buf][1][0] + part[buf][1][1] + part[buf][1][2] + part[buf][1][3];
        const float ss2 = part[buf][2][0] + part[buf][2][1] + part[buf][2][2] + part[buf][2][3];
        const float ss3 = part[buf][3][0] + part[buf][3][1] + part[buf][3][2] + part[buf][3][3];
        h[(t + 0) * C + c] = o0 * rsqrtf(ss0 + eps);
        h[(t + 1) * C + c] = o1 * rsqrtf(ss1 + eps);
        h[(t + 2) * C + c] = o2 * rsqrtf(ss2 + eps);
        h[(t + 3) * C + c] = o3 * rsqrtf(ss3 + eps);
    }
    for (; t < t1; ++t, buf ^= 1) {
        const float x = qkv[t * C + c];
        const float s = v0 * w0 + v1 * w1 + v2 * w2 + x * w3;
        const float o = s / (1.0f + __expf(-s));
        v0 = v1; v1 = v2; v2 = x;
        const float q = l2_warp_sq(o);
        if (lane == 0) part[buf][0][warp] = q;
        __syncthreads();
        const float ss = part[buf][0][0] + part[buf][0][1] + part[buf][0][2] + part[buf][0][3];
        h[t * C + c] = o * rsqrtf(ss + eps);
    }
}
#endif
// STRATA_GDN_CONVL2=2: the conv, SiLU and q / k L2 norm in ONE pass, a warp per (head, run of CONVW_TOK tokens): a lane owns
// four consecutive channels of the head's 128 (a float4 each way), walks the tokens keeping the three previous inputs in
// registers, and the head's sum of squares is one 5-step warp reduction a token - no shared memory, no barrier, h written
// once, normalised.  The conv + SiLU value is the expression of gdn_conv_tiled_kernel (same bits); the sum of squares is
// added in another order than gdn_l2_kernel's (FP32-level difference).  The first three inputs of a run are re-read from
// qkv (L2 hits; 3 / CONVW_TOK extra reads).  Bytes a token: 41 KB read, 41 KB written, against 114 KB for conv + l2.
constexpr int CONVW_TOK = 32;
__global__ void __launch_bounds__(128) gdn_conv_w_kernel(const float* __restrict__ hist, const float* __restrict__ qkv,
                                                         const float* __restrict__ w, float* __restrict__ h, int64_t T,
                                                         float eps,
                                                         int head_off = 0) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int64_t by = (int64_t) (gridDim.y - 1 - blockIdx.y);
    const int64_t tb = (by * 4 + warp) * CONVW_TOK;
    if (tb >= T) return;
    const int64_t te = tb + CONVW_TOK < T ? tb + CONVW_TOK : T;
    const int head = (int) blockIdx.x + head_off;
    const int c0 = head * 128 + lane * 4;
    const bool norm = head < 2 * HK;   // q / k heads
    float wr[4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int k = 0; k < 4; ++k) wr[i][k] = w[(c0 + i) * 4 + k];
    float4 p0, p1, p2;   // inputs t - 3, t - 2, t - 1
    auto input = [&](int64_t t) -> float4 {
        if (t >= 0) return *reinterpret_cast<const float4*>(qkv + t * C + c0);
        return make_float4(hist[(c0 + 0) * 3 + (int) (t + 3)], hist[(c0 + 1) * 3 + (int) (t + 3)],
                           hist[(c0 + 2) * 3 + (int) (t + 3)], hist[(c0 + 3) * 3 + (int) (t + 3)]);
    };
    p0 = input(tb - 3); p1 = input(tb - 2); p2 = input(tb - 1);
#pragma unroll 4
    for (int64_t t = tb; t < te; ++t) {
        const float4 x = *reinterpret_cast<const float4*>(qkv + t * C + c0);
        const float xv[4] = {x.x, x.y, x.z, x.w}, a0[4] = {p0.x, p0.y, p0.z, p0.w}, a1[4] = {p1.x, p1.y, p1.z, p1.w},
                    a2[4] = {p2.x, p2.y, p2.z, p2.w};
        float o[4];
        float sq = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float s = a0[i] * wr[i][0] + a1[i] * wr[i][1] + a2[i] * wr[i][2] + xv[i] * wr[i][3];
            o[i] = s / (1.0f + __expf(-s));
            if (norm) sq = fmaf(o[i], o[i], sq);
        }
        if (norm) {
#pragma unroll
            for (int m = 16; m > 0; m >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, m);
            const float rn = rsqrtf(sq + eps);
#pragma unroll
            for (int i = 0; i < 4; ++i) o[i] *= rn;
        }
        *reinterpret_cast<float4*>(h + t * C + c0) = make_float4(o[0], o[1], o[2], o[3]);
        p0 = p1; p1 = p2; p2 = x;
    }
}
// the history after the chunk: its last three inputs (the older history where the chunk is shorter than 3)
__global__ void gdn_conv_hist_kernel(float* __restrict__ hist, const float* __restrict__ qkv, int64_t T, int64_t qkv_ld = C) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    float v[3];
    for (int k = 0; k < 3; ++k) {
        const int64_t t = T - 3 + k;
        v[k] = t >= 0 ? qkv[t * qkv_ld + c] : hist[c * 3 + (int) (t + 3)];
    }
    hist[c * 3] = v[0]; hist[c * 3 + 1] = v[1]; hist[c * 3 + 2] = v[2];
}
__global__ void gdn_l2_kernel(float* __restrict__ h, float eps) {
    // block (t, head) over the 32 q/k heads, 128 threads
    const int64_t t = blockIdx.y;
    const int head = blockIdx.x;
    float* x = h + t * C + head * S;
    const float v = x[threadIdx.x];
    float sq = warp_sum(v * v);
    __shared__ float part[4];
    if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = sq;
    __syncthreads();
    const float ss = part[0] + part[1] + part[2] + part[3];
    x[threadIdx.x] = v * rsqrtf(ss + eps);
}
constexpr int RG = 4, RPG = S / RG;
constexpr int CB = 32, NCB = S / CB;  // value columns per block kernel / blocks per head
// v100/gdn-chunk: Volta-only (sm_70), inside the experimental build.  Main's recurrence kernels above are
// untouched for every other architecture; the chain-split is dispatched only when the device is cc 7.0.
#if defined(STRATA_EXPERIMENTAL_SM60)
// v100/gdn-chunk: the same recurrence with WARP-LOCAL reductions - no __syncthreads at all.  gdn_rec_cols_*'
// per-token shape is two cross-warp reductions (k^T W and q^T W) behind two barriers each (six barriers per
// token in the pipelined kernel); here a warp owns 8 columns and the 4 row-groups are lanes within the warp,
// so the reductions are __shfl's.  The arithmetic is the same expressions in the same order - the four
// row-group partials still sum as ((p0+p1)+p2)+p3 - so this kernel is BIT-EXACT against gdn_rec_cols_pipe
// (the parity test asserts it).  The state has the same (S, h_v, S) layout and the same j-fastest column.
__global__ void __launch_bounds__(S) gdn_rec_cols_warp_kernel(float* __restrict__ state, const float* __restrict__ h,
                                                             const float* __restrict__ gate,
                                                             const float* __restrict__ beta,
                                                             float* __restrict__ oc_out, int64_t T) {
    const int head = blockIdx.x / NCB, cb = blockIdx.x % NCB;
    const int w = threadIdx.x >> 5, l = threadIdx.x & 31;   // warp w: columns w*8..w*8+7
    const int col = cb * CB + w * 8 + (l & 7);              // lane: column within the warp's 8
    const int rg = l >> 3;                                  // lane group: 4 row-groups of 32 rows
    const int qh = head % HK;
    float s[RPG];
    float* base = state + ((size_t) (rg * RPG) * HV + head) * S + col;
    const size_t rs = (size_t) HV * S;
#pragma unroll
    for (int r = 0; r < RPG; ++r) s[r] = base[r * rs];
    const unsigned full = 0xffffffffu;
    for (int64_t t = 0; t < T; ++t) {
        const float* ht = h + t * C;
        const float* krow = ht + HK * S + qh * S + rg * RPG;
        const float* qrow = ht + qh * S + rg * RPG;
        float kv = 0.0f;
#pragma unroll
        for (int r = 0; r < RPG; ++r) kv = fmaf(s[r], krow[r], kv);
        // ((p0 + p1) + p2) + p3 over the row-groups, exactly as red[0]+red[1]+red[2]+red[3]
        float p0 = __shfl_sync(full, kv, (l & 7));
        float p1 = __shfl_sync(full, kv, (l & 7) + 8);
        float p2 = __shfl_sync(full, kv, (l & 7) + 16);
        float p3 = __shfl_sync(full, kv, (l & 7) + 24);
        const float kv_col = ((p0 + p1) + p2) + p3;
        const float g = __expf(gate[t * HV + head]);
        const float delta = (ht[2 * HK * S + head * S + col] - g * kv_col) * beta[t * HV + head];
        float o = 0.0f;
#pragma unroll
        for (int r = 0; r < RPG; ++r) {
            s[r] = fmaf(g, s[r], krow[r] * delta);
            o = fmaf(s[r], qrow[r], o);
        }
        float q0 = __shfl_sync(full, o, (l & 7));
        float q1 = __shfl_sync(full, o, (l & 7) + 8);
        float q2 = __shfl_sync(full, o, (l & 7) + 16);
        float q3 = __shfl_sync(full, o, (l & 7) + 24);
        oc_out[t * HV * S + head * S + col] = (((q0 + q1) + q2) + q3) * rsqrtf((float) S);
    }
#pragma unroll
    for (int r = 0; r < RPG; ++r) base[r * rs] = s[r];
}
#endif
__global__ void __launch_bounds__(S * RG) gdn_rec_kernel(float* __restrict__ state, const float* __restrict__ h,
                                                         const float* __restrict__ gate,
                                                         const float* __restrict__ beta, const float* __restrict__ z,
                                                         const float* __restrict__ gamma, float eps,
                                                         float* __restrict__ y, uint16_t* __restrict__ y16, int64_t T,
                                                         int64_t ld16) {
    __shared__ float sk[S], sq[S], red[RG][S], wsum[16];
    const int head = blockIdx.x, col = threadIdx.x, rg = threadIdx.y, tid = rg * S + col;
    const int qh = head % HK;
    float s[RPG];
    float* base = state + ((size_t) (rg * RPG) * HV + head) * S + col;
    const size_t rs = (size_t) HV * S;
#pragma unroll
    for (int r = 0; r < RPG; ++r) s[r] = base[r * rs];
    const float g_col = gamma[col];
    for (int64_t t = 0; t < T; ++t) {
        const float* ht = h + t * C;
        __syncthreads();
        if (tid < S) { sq[tid] = ht[qh * S + tid]; sk[tid] = ht[HK * S + qh * S + tid]; }
        __syncthreads();
        const float g = __expf(gate[t * HV + head]);
        float kv = 0.0f;
#pragma unroll
        for (int r = 0; r < RPG; ++r) kv = fmaf(s[r], sk[rg * RPG + r], kv);
        red[rg][col] = kv;
        __syncthreads();
        const float kv_col = red[0][col] + red[1][col] + red[2][col] + red[3][col];
        const float delta = (ht[2 * HK * S + head * S + col] - g * kv_col) * beta[t * HV + head];
        float o = 0.0f;
#pragma unroll
        for (int r = 0; r < RPG; ++r) {
            s[r] = fmaf(g, s[r], sk[rg * RPG + r] * delta);
            o = fmaf(s[r], sq[rg * RPG + r], o);
        }
        __syncthreads();
        red[rg][col] = o;
        __syncthreads();
        float oc = 0.0f, sp = 0.0f;
        if (rg == 0) {
            oc = (red[0][col] + red[1][col] + red[2][col] + red[3][col]) * rsqrtf((float) S);
            sp = oc * oc;
        }
        sp = warp_sum(sp);
        if ((tid & 31) == 0) wsum[tid >> 5] = sp;
        __syncthreads();
        if (rg == 0) {
            const float ss = wsum[0] + wsum[1] + wsum[2] + wsum[3];
            const float v = oc * rsqrtf(ss / (float) S + eps) * g_col * sigm(z[t * HV * S + head * S + col]);
            y[t * HV * S + head * S + col] = v;
            y16[t * ld16 + head * S + col] = hf(v);
        }
    }
#pragma unroll
    for (int r = 0; r < RPG; ++r) base[r * rs] = s[r];
}

// D-2: the recurrence with the value columns split over 4 blocks per head (4x the blocks of the kernel above, a
// quarter of its threads per __syncthreads), and the output norm - the only step that couples the head's columns -
// in its own kernel. Per column the same arithmetic in the same order (the 4 row-group partial sums added as
// red[0] + red[1] + red[2] + red[3]; the norm's warp sums over the same 32-column warps): the same bits.

__global__ void __launch_bounds__(CB * RG) gdn_rec_cols_kernel(float* __restrict__ state, const float* __restrict__ h,
                                                                const float* __restrict__ gate,
                                                                const float* __restrict__ beta,
                                                                float* __restrict__ oc_out, int64_t T) {
    __shared__ float sk[S], sq[S], red[RG][CB];
    const int head = blockIdx.x / NCB, cb = blockIdx.x % NCB;
    const int c = threadIdx.x, rg = threadIdx.y, tid = rg * CB + c, col = cb * CB + c;
    const int qh = head % HK;
    float s[RPG];
    float* base = state + ((size_t) (rg * RPG) * HV + head) * S + col;
    const size_t rs = (size_t) HV * S;
#pragma unroll
    for (int r = 0; r < RPG; ++r) s[r] = base[r * rs];
    for (int64_t t = 0; t < T; ++t) {
        const float* ht = h + t * C;
        __syncthreads();
        if (tid < S) { sq[tid] = ht[qh * S + tid]; sk[tid] = ht[HK * S + qh * S + tid]; }
        __syncthreads();
        const float g = __expf(gate[t * HV + head]);
        float kv = 0.0f;
#pragma unroll
        for (int r = 0; r < RPG; ++r) kv = fmaf(s[r], sk[rg * RPG + r], kv);
        red[rg][c] = kv;
        __syncthreads();
        const float kv_col = red[0][c] + red[1][c] + red[2][c] + red[3][c];
        const float delta = (ht[2 * HK * S + head * S + col] - g * kv_col) * beta[t * HV + head];
        float o = 0.0f;
#pragma unroll
        for (int r = 0; r < RPG; ++r) {
            s[r] = fmaf(g, s[r], sk[rg * RPG + r] * delta);
            o = fmaf(s[r], sq[rg * RPG + r], o);
        }
        __syncthreads();
        red[rg][c] = o;
        __syncthreads();
        if (rg == 0) oc_out[t * HV * S + head * S + col] = (red[0][c] + red[1][c] + red[2][c] + red[3][c]) * rsqrtf((float) S);
    }
#pragma unroll
    for (int r = 0; r < RPG; ++r) base[r * rs] = s[r];
}
// gdn_rec_cols_kernel with the next token's inputs (q/k rows, v, gate, beta) loaded into registers while this token
// computes (software pipelining).  The same arithmetic in the same order: the same bits, and the same CB-column split.
// STRATA_GDN_PIPELINE=0: gdn_rec_cols_kernel.
__global__ void __launch_bounds__(CB * RG) gdn_rec_cols_pipe_kernel(float* __restrict__ state, const float* __restrict__ h,
                                                                      const float* __restrict__ gate,
                                                                      const float* __restrict__ beta,
                                                                      float* __restrict__ oc_out, int64_t T) {
    constexpr int NT = CB * RG, LPT = S / NT;   // threads, q/k rows loaded per thread
    __shared__ float sk[S], sq[S], red[RG][CB];
    const int head = blockIdx.x / NCB, cb = blockIdx.x % NCB;
    const int c = threadIdx.x, rg = threadIdx.y, tid = rg * CB + c, col = cb * CB + c;
    const int qh = head % HK;
    float s[RPG];
    float* base = state + ((size_t) (rg * RPG) * HV + head) * S + col;
    const size_t rs = (size_t) HV * S;
#pragma unroll
    for (int r = 0; r < RPG; ++r) s[r] = base[r * rs];
    float nq[LPT], nk[LPT], nv = 0.0f, ng = 0.0f, nb = 0.0f;
    auto fetch = [&](int64_t t) {
        const float* ht = h + t * C;
#pragma unroll
        for (int u = 0; u < LPT; ++u) { nq[u] = ht[qh * S + tid + u * NT]; nk[u] = ht[HK * S + qh * S + tid + u * NT]; }
        nv = ht[2 * HK * S + head * S + col];
        ng = gate[t * HV + head];
        nb = beta[t * HV + head];
    };
    if (T > 0) fetch(0);
    for (int64_t t = 0; t < T; ++t) {
        float cq[LPT], ck[LPT];
#pragma unroll
        for (int u = 0; u < LPT; ++u) { cq[u] = nq[u]; ck[u] = nk[u]; }
        const float cv = nv, cg = ng, cbt = nb;
        __syncthreads();
#pragma unroll
        for (int u = 0; u < LPT; ++u) { sq[tid + u * NT] = cq[u]; sk[tid + u * NT] = ck[u]; }
        __syncthreads();
        if (t + 1 < T) fetch(t + 1);
        const float g = __expf(cg);
        float kv = 0.0f;
#pragma unroll
        for (int r = 0; r < RPG; ++r) kv = fmaf(s[r], sk[rg * RPG + r], kv);
        red[rg][c] = kv;
        __syncthreads();
        const float kv_col = red[0][c] + red[1][c] + red[2][c] + red[3][c];
        const float delta = (cv - g * kv_col) * cbt;
        float o = 0.0f;
#pragma unroll
        for (int r = 0; r < RPG; ++r) {
            s[r] = fmaf(g, s[r], sk[rg * RPG + r] * delta);
            o = fmaf(s[r], sq[rg * RPG + r], o);
        }
        __syncthreads();
        red[rg][c] = o;
        __syncthreads();
        if (rg == 0) oc_out[t * HV * S + head * S + col] = (red[0][c] + red[1][c] + red[2][c] + red[3][c]) * rsqrtf((float) S);
    }
#pragma unroll
    for (int r = 0; r < RPG; ++r) base[r * rs] = s[r];
}
// v100/gdn-chunk: gdn_rec_cols_pipe_kernel with the two 32-deep FMA chains (k^T W and q^T W) split into 4
// accumulators each.  The chain is the recurrence's per-token floor (a 32-step dependent FFMA chain is ~128
// cycles before the barriers); the split keeps the load pattern, the barriers and the (S, h_v, S) state
// layout untouched.  FP32-level, NOT bit-exact - the four partial sums group the 32 products differently -
// so it is opt-in by measured benefit (STRATA_GDN_REC_WARP=2; gdn_chunk_parity bounds the error).
#if defined(STRATA_EXPERIMENTAL_SM60)
__global__ void __launch_bounds__(CB * RG) gdn_rec_cols_pipe_fast_kernel(float* __restrict__ state,
                                                                        const float* __restrict__ h,
                                                                        const float* __restrict__ gate,
                                                                        const float* __restrict__ beta,
                                                                        float* __restrict__ oc_out, int64_t T) {
    constexpr int NT = CB * RG, LPT = S / NT;
    __shared__ float sk[S], sq[S], red[RG][CB];
    const int head = blockIdx.x / NCB, cb = blockIdx.x % NCB;
    const int c = threadIdx.x, rg = threadIdx.y, tid = rg * CB + c, col = cb * CB + c;
    const int qh = head % HK;
    float s[RPG];
    float* base = state + ((size_t) (rg * RPG) * HV + head) * S + col;
    const size_t rs = (size_t) HV * S;
#pragma unroll
    for (int r = 0; r < RPG; ++r) s[r] = base[r * rs];
    float nq[LPT], nk[LPT], nv = 0.0f, ng = 0.0f, nb = 0.0f;
    auto fetch = [&](int64_t t) {
        const float* ht = h + t * C;
#pragma unroll
        for (int u = 0; u < LPT; ++u) { nq[u] = ht[qh * S + tid + u * NT]; nk[u] = ht[HK * S + qh * S + tid + u * NT]; }
        nv = ht[2 * HK * S + head * S + col];
        ng = gate[t * HV + head];
        nb = beta[t * HV + head];
    };
    if (T > 0) fetch(0);
    for (int64_t t = 0; t < T; ++t) {
        float cq[LPT], ck[LPT];
#pragma unroll
        for (int u = 0; u < LPT; ++u) { cq[u] = nq[u]; ck[u] = nk[u]; }
        const float cv = nv, cg = ng, cbt = nb;
        __syncthreads();
#pragma unroll
        for (int u = 0; u < LPT; ++u) { sq[tid + u * NT] = cq[u]; sk[tid + u * NT] = ck[u]; }
        __syncthreads();
        if (t + 1 < T) fetch(t + 1);
        const float g = __expf(cg);
        float kv[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int r = 0; r < RPG; ++r) kv[r & 3] = fmaf(s[r], sk[rg * RPG + r], kv[r & 3]);
        red[rg][c] = (kv[0] + kv[1]) + (kv[2] + kv[3]);
        __syncthreads();
        const float kv_col = red[0][c] + red[1][c] + red[2][c] + red[3][c];
        const float delta = (cv - g * kv_col) * cbt;
        float o[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int r = 0; r < RPG; ++r) {
            s[r] = fmaf(g, s[r], sk[rg * RPG + r] * delta);
            o[r & 3] = fmaf(s[r], sq[rg * RPG + r], o[r & 3]);
        }
        __syncthreads();
        red[rg][c] = (o[0] + o[1]) + (o[2] + o[3]);
        __syncthreads();
        if (rg == 0) oc_out[t * HV * S + head * S + col] = (red[0][c] + red[1][c] + red[2][c] + red[3][c]) * rsqrtf((float) S);
    }
#pragma unroll
    for (int r = 0; r < RPG; ++r) base[r * rs] = s[r];
}
#endif

#if !defined(__HIPCC__)
// The recurrence with one thread for the three value heads that share a key head (head % HK): column c of heads
// qh, qh + 16 and qh + 32, row group rg.  gdn_rec_cols_pipe_kernel spends its time in shared memory, not in
// arithmetic: every thread of a warp needs the same 32 q and k values per token (the k twice), and a warp receives one
// such broadcast value per clock however wide the load.  Here every q/k value a thread loads feeds three heads, and a
// token's k row goes into registers once for both of its uses.  The inputs come in blocks of GDN_TB tokens, copied to
// shared memory by cp.async while the block before computes (one token ahead is shorter than a load from L2 takes),
// and the two cross-row-group sums have their own arrays, so a token needs 2 __syncthreads instead of 5: the second
// one of a token orders every read of rkv before the next token's writes, the next token's first one every read of ro
// before the writes after it.  64 blocks instead of 192.  Per value head and column the same arithmetic in the same
// order: the same bits (src/prefill/gdn_rec_parity.cu checks them and times the variants: 1.41x on a 4080 Super).
// sm_80+ cards that hold its 64 blocks at once (gdn_keyhead_ok); STRATA_GDN_KEYHEAD=0: gdn_rec_cols_pipe_kernel.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
#define STRATA_GDN_CP_ASYNC 0   // Turing builds: plain copies (never launched there, see gdn_keyhead_ok)
#else
#define STRATA_GDN_CP_ASYNC 1
#endif
__device__ __forceinline__ void gdn_cp4(float* smem, const float* gmem) {
#if STRATA_GDN_CP_ASYNC
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" ::"r"((unsigned) __cvta_generic_to_shared(smem)), "l"(gmem));
#else
    *smem = *gmem;
#endif
}
__device__ __forceinline__ void gdn_cp16(float* smem, const float* gmem) {
#if STRATA_GDN_CP_ASYNC
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"((unsigned) __cvta_generic_to_shared(smem)), "l"(gmem));
#else
    *reinterpret_cast<float4*>(smem) = *reinterpret_cast<const float4*>(gmem);
#endif
}
__device__ __forceinline__ void gdn_cp_commit() {
#if STRATA_GDN_CP_ASYNC
    asm volatile("cp.async.commit_group;\n" ::);
#endif
}
__device__ __forceinline__ void gdn_cp_wait_prev() {   // every group but the newest has landed
#if STRATA_GDN_CP_ASYNC
    asm volatile("cp.async.wait_group 1;\n" ::);
#endif
}
constexpr int GDN_TB = 8, VPK = HV / HK;   // tokens per staged block, value heads per key head
__global__ void __launch_bounds__(CB * RG) gdn_rec_kh_kernel(float* __restrict__ state, const float* __restrict__ h,
                                                               const float* __restrict__ gate,
                                                               const float* __restrict__ beta,
                                                               float* __restrict__ oc_out, int64_t T) {
    constexpr int TB = GDN_TB, NT = CB * RG, QKP = S / 4, VP = CB / 4;   // threads, 16-byte pieces of a q/k row, of v
    __shared__ __align__(16) float sq[2][TB][S];
    __shared__ __align__(16) float sk[2][TB][S];
    __shared__ __align__(16) float sv[2][TB][VPK][CB];
    __shared__ float sg[2][TB][VPK], sb[2][TB][VPK], rkv[VPK][RG][CB], ro[VPK][RG][CB];
    const int qh = blockIdx.x / NCB, cb = blockIdx.x % NCB;
    const int c = threadIdx.x, rg = threadIdx.y, tid = rg * CB + c, col = cb * CB + c;
    float s[VPK][RPG];
    const size_t rs = (size_t) HV * S;
#pragma unroll
    for (int j = 0; j < VPK; ++j) {
        const float* base = state + ((size_t) (rg * RPG) * HV + qh + j * HK) * S + col;
#pragma unroll
        for (int r = 0; r < RPG; ++r) s[j][r] = base[r * rs];
    }
    const int64_t nblk = (T + TB - 1) / TB;
    auto stage = [&](int64_t k) {   // tokens [k * TB, k * TB + TB) into buffer k & 1
        const int bb = (int) (k & 1);
        const int64_t t0 = k * TB;
        for (int p = tid; p < TB * 2 * QKP; p += NT) {
            const int i = p / (2 * QKP), w = p % (2 * QKP), isk = w / QKP, jj = (w % QKP) * 4;
            if (t0 + i < T)
                gdn_cp16(isk ? &sk[bb][i][jj] : &sq[bb][i][jj], h + (t0 + i) * C + (isk ? HK * S : 0) + qh * S + jj);
        }
        for (int p = tid; p < TB * VPK * VP; p += NT) {
            const int i = p / (VPK * VP), w = p % (VPK * VP), j = w / VP, jj = (w % VP) * 4;
            if (t0 + i < T)
                gdn_cp16(&sv[bb][i][j][jj], h + (t0 + i) * C + 2 * HK * S + (qh + j * HK) * S + cb * CB + jj);
        }
        for (int p = tid; p < 2 * TB * VPK; p += NT) {
            const int isb = p / (TB * VPK), w = p % (TB * VPK), i = w / VPK, j = w % VPK;
            if (t0 + i < T)
                gdn_cp4(isb ? &sb[bb][i][j] : &sg[bb][i][j], (isb ? beta : gate) + (t0 + i) * HV + qh + j * HK);
        }
    };
    if (nblk > 0) stage(0);
    gdn_cp_commit();
    for (int64_t k = 0; k < nblk; ++k) {
        // buffer (k + 1) & 1 was read by block k - 1, whose last token's second __syncthreads every thread has passed
        if (k + 1 < nblk) stage(k + 1);
        gdn_cp_commit();
        gdn_cp_wait_prev();
        __syncthreads();
        const int bb = (int) (k & 1);
        const int n = (int) ((T - k * TB) < TB ? (T - k * TB) : TB);
        for (int i = 0; i < n; ++i) {
            const int64_t t = k * TB + i;
            float kc[RPG];
#pragma unroll
            for (int r = 0; r < RPG; ++r) kc[r] = sk[bb][i][rg * RPG + r];
            float g[VPK], kv[VPK], delta[VPK], o[VPK];
#pragma unroll
            for (int j = 0; j < VPK; ++j) { g[j] = __expf(sg[bb][i][j]); kv[j] = 0.0f; o[j] = 0.0f; }
#pragma unroll
            for (int r = 0; r < RPG; ++r)
#pragma unroll
                for (int j = 0; j < VPK; ++j) kv[j] = fmaf(s[j][r], kc[r], kv[j]);
#pragma unroll
            for (int j = 0; j < VPK; ++j) rkv[j][rg][c] = kv[j];
            __syncthreads();
#pragma unroll
            for (int j = 0; j < VPK; ++j) {
                const float kv_col = rkv[j][0][c] + rkv[j][1][c] + rkv[j][2][c] + rkv[j][3][c];
                delta[j] = (sv[bb][i][j][c] - g[j] * kv_col) * sb[bb][i][j];
            }
#pragma unroll
            for (int r = 0; r < RPG; ++r) {
                const float qr = sq[bb][i][rg * RPG + r];
#pragma unroll
                for (int j = 0; j < VPK; ++j) {
                    s[j][r] = fmaf(g[j], s[j][r], kc[r] * delta[j]);
                    o[j] = fmaf(s[j][r], qr, o[j]);
                }
            }
#pragma unroll
            for (int j = 0; j < VPK; ++j) ro[j][rg][c] = o[j];
            __syncthreads();
            if (rg < VPK)   // row group j writes head j's output
                oc_out[t * HV * S + (qh + rg * HK) * S + col] =
                    (ro[rg][0][c] + ro[rg][1][c] + ro[rg][2][c] + ro[rg][3][c]) * rsqrtf((float) S);
        }
    }
#pragma unroll
    for (int j = 0; j < VPK; ++j) {
        float* base = state + ((size_t) (rg * RPG) * HV + qh + j * HK) * S + col;
#pragma unroll
        for (int r = 0; r < RPG; ++r) base[r * rs] = s[j][r];
    }
}
// gdn_rec_kh_kernel where it pays: a CUDA card with cp.async (sm_80+) that holds all 64 of its blocks at once (each
// walks the whole chunk, so blocks left for a second wave would double the time).  The busiest SM sets the pace: from
// 64 SMs up this kernel has one block per SM, below that two on some SMs, while the kernel before has ceil(192 / SMs).
// With the engine's grids on fewer SMs (gdn_rec_parity --bench), on a 4080 SUPER / a 3090: 1.40-1.42x / 1.28-1.29x at
// 64 SMs and more, 1.02-1.04x / 1.03-1.06x at 48 to 63 (two blocks against four: a draw, slower on neither),
// 1.28-1.31x / 1.28-1.30x at 39 to 47, 1.53-1.57x / 1.54-1.55x at 32 to 38.  Per call, from the current device (a
// layer split can mix cards).
bool gdn_keyhead_ok() {
    static const bool off = [] { const char* v = std::getenv("STRATA_GDN_KEYHEAD"); return v != nullptr && std::atoi(v) == 0; }();
    if (off) return false;
    static int known[64] = {};   // per device: 0 not asked yet, 1 yes, 2 no
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); return false; }
    if (known[dev] == 0) {
        int major = 0, sms = 0, per_sm = 0;
        const bool yes = cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                         cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess && major >= 8 &&
                         cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, gdn_rec_kh_kernel, CB * RG, 0) ==
                             cudaSuccess &&
                         (int64_t) per_sm * sms >= (int64_t) HK * NCB;
        if (!yes) cudaGetLastError();
        known[dev] = yes ? 1 : 2;
    }
    return known[dev] == 1;
}
// STRATA_GDN_CHUNKED=1 (opt-in): the recurrence in chunks of GCH tokens (the WY form of the gated delta rule, as
// flash-linear-attention computes it), all in FP32.  Per value head, with g_t = exp(gate_t), gamma_t the gate's sum
// from the chunk's start to t (inclusive) and S0 the state before the chunk:
//   A[t][i] = beta_t exp(gamma_t - gamma_i) k_t.k_i (i < t),   T = (I + A)^-1 (unit lower triangular),
//   Y_t = beta_t (v_t - exp(gamma_t) S0^T k_t),   D = T Y (the delta rule's corrections, one per token),
//   o_t = exp(gamma_t) S0^T q_t + sum_{i <= t} exp(gamma_t - gamma_i) (q_t.k_i) D_i,
//   S = exp(gamma_last) S0 + sum_t exp(gamma_last - gamma_t) k_t D_t^T,
// the same state and outputs as the token-by-token kernels up to FP32 rounding (another order of the sums).
// gdn_chunk_prep_kernel builds T, P = exp(gamma_t - gamma_i) q_t.k_i (i <= t) and gamma for every chunk of a
// super-block at once (a block per chunk and key head: its three value heads share k and q); gdn_chunk_scan_kernel then
// walks the super-block's chunks per (value head, 16 columns): the state slice in registers, the products as small
// register-tiled matmuls from shared memory.  Every exponent is <= 0 (gates are negative), so nothing overflows.
// STRATA_GDN_CHUNKED=1 takes prompt chunks of this many tokens and more: on an RTX 5090 the two launches cost more
// than they save below ~100 tokens (gdn_rec_parity --bench: 32 tokens 0.58x gdn_rec_kh_kernel, 96 1.03x, 128 1.20x,
// 512 1.67x, 2048+ 1.81x)
constexpr int64_t kGdnChunkedMin = 128;
constexpr int64_t kGdnTcMin = 128;        // STRATA_GDN_TC: the two launches cost ~20 us; below this the kh kernel wins
constexpr int GCH = 32;            // tokens per chunk (the prep's solve is a lane per token)
constexpr int GSB = 2048;          // tokens per super-block: the prep's scratch is GSB / GCH chunks of T, P and gamma
constexpr int GDV = 16;            // value columns per scan block
constexpr int GKP = S + 4;         // the scan's padded q / k rows (8 rows of a warp land on 8 banks)
constexpr int GTP = GCH + 1;       // padded T / P rows
static_assert(GCH == 32, "gdn_chunk_prep_kernel: a lane per token of the chunk");
constexpr size_t kChunkPrepSmem = sizeof(float) * (2 * GCH * (S + 1) + 2 * GCH * GTP);   // A over k / q
static_assert(VPK * GCH * GTP <= 2 * GCH * (S + 1), "gdn_chunk_prep_kernel: A fits where k and q were");
constexpr size_t kChunkScanSmem = sizeof(float) * (3 * GCH * GKP + VPK * (S * GDV + 3 * GCH * GDV));

__global__ void __launch_bounds__(256) gdn_chunk_prep_kernel(const float* __restrict__ h, const float* __restrict__ gate,
                                                             const float* __restrict__ beta, float* __restrict__ tm,
                                                             float* __restrict__ pm, float* __restrict__ gm, int64_t t0,
                                                             int64_t T) {
    extern __shared__ __align__(16) float gsm[];
    float* sk = gsm;                       // [GCH][S + 1]
    float* sq = sk + GCH * (S + 1);        // [GCH][S + 1]
    float* skk = sq + GCH * (S + 1);       // [GCH][GTP]  k_t.k_i
    float* sqk = skk + GCH * GTP;          // [GCH][GTP]  q_t.k_i
    float* sa = gsm;                       // [VPK][GCH][GTP]  A, then T below the diagonal (over k and q:
                                           // read by then, so two blocks share an SM)
    const int qh = blockIdx.y, ch = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int64_t tb = t0 + (int64_t) ch * GCH;
    const int n = (int) min((int64_t) GCH, T - tb);
    {   // k and q as float4, every load issued before the first store
        constexpr int NP = GCH * S / 4 / 256;   // float4 a thread, each of k and q
        float4 kv[NP], qv[NP];
#pragma unroll
        for (int m = 0; m < NP; ++m) {
            const int p = tid + 256 * m, t = p / (S / 4), r = (p % (S / 4)) * 4;
            kv[m] = t < n ? *reinterpret_cast<const float4*>(h + (tb + t) * C + HK * S + qh * S + r) : make_float4(0.f, 0.f, 0.f, 0.f);
            qv[m] = t < n ? *reinterpret_cast<const float4*>(h + (tb + t) * C + qh * S + r) : make_float4(0.f, 0.f, 0.f, 0.f);
        }
#pragma unroll
        for (int m = 0; m < NP; ++m) {
            const int p = tid + 256 * m, t = p / (S / 4), r = (p % (S / 4)) * 4;
            float* dk = sk + t * (S + 1) + r;
            float* dq = sq + t * (S + 1) + r;
            dk[0] = kv[m].x; dk[1] = kv[m].y; dk[2] = kv[m].z; dk[3] = kv[m].w;
            dq[0] = qv[m].x; dq[1] = qv[m].y; dq[2] = qv[m].z; dq[3] = qv[m].w;
        }
    }
    __syncthreads();
    {   // lane i, rows warp + 8m: k_t.k_i and q_t.k_i on eight independent sums (rows 129 apart: 32 banks)
        constexpr int RW = GCH / 8;
        float kk[RW] = {}, qk[RW] = {};
        for (int r = 0; r < S; ++r) {
            const float ki = sk[lane * (S + 1) + r];
#pragma unroll
            for (int m = 0; m < RW; ++m) {
                kk[m] = fmaf(sk[(warp + 8 * m) * (S + 1) + r], ki, kk[m]);
                qk[m] = fmaf(sq[(warp + 8 * m) * (S + 1) + r], ki, qk[m]);
            }
        }
#pragma unroll
        for (int m = 0; m < RW; ++m) {
            const int t = warp + 8 * m;
            skk[t * GTP + lane] = lane <= t ? kk[m] : 0.0f;
            sqk[t * GTP + lane] = lane <= t ? qk[m] : 0.0f;
        }
    }
    __syncthreads();
    if (warp >= VPK) return;
    const int vh = qh + warp * HK, i = lane;   // warp j: value head j of the key head; lane i: token i (column i)
    float* a = sa + warp * GCH * GTP;
    const float b = i < n ? beta[(tb + i) * HV + vh] : 0.0f;
    float gam = i < n ? gate[(tb + i) * HV + vh] : 0.0f;   // past the end: gate 0, beta 0 (no effect on S)
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const float u = __shfl_up_sync(0xffffffffu, gam, o);
        if (lane >= o) gam += u;
    }
    for (int t = 0; t < GCH; ++t) {
        const float gt = __shfl_sync(0xffffffffu, gam, t), bt = __shfl_sync(0xffffffffu, b, t);
        a[t * GTP + i] = i < t ? bt * expf(gt - gam) * skk[t * GTP + i] : (i == t ? 1.0f : 0.0f);
    }
    __syncwarp();
    // T = (I + A)^-1 by forward substitution, row by row in place: T[t][i] = -sum_{k < t} A[t][k] T[k][i] over the
    // finished rows (diagonal 1, zeros above it: the terms k < i add an exact 0, so the same bits as summing from k = i)
    // - a trip the whole warp shares, so the loads go ahead of the sums
    for (int t = 1; t < GCH; ++t) {
        float v = 0.0f;
#pragma unroll 8
        for (int k = 0; k < t; ++k) v = fmaf(-a[t * GTP + k], a[k * GTP + i], v);
        __syncwarp();
        if (i < t) a[t * GTP + i] = v;
        __syncwarp();
    }
    float* T_ = tm + ((int64_t) ch * HV + vh) * GCH * GCH;
    float* P_ = pm + ((int64_t) ch * HV + vh) * GCH * GCH;
    for (int t = 0; t < GCH; ++t) {
        const float gt = __shfl_sync(0xffffffffu, gam, t);
        T_[t * GCH + i] = a[t * GTP + i];
        P_[t * GCH + i] = i <= t ? expf(gt - gam) * sqk[t * GTP + i] : 0.0f;
    }
    gm[((int64_t) ch * HV + vh) * GCH + i] = gam;
}

__device__ __forceinline__ void gdn_pf_l2(const float* p) { asm volatile("prefetch.global.L2 [%0];" ::"l"(p)); }
__device__ __forceinline__ void gdn_cp_wait_all() {
#if STRATA_GDN_CP_ASYNC
    asm volatile("cp.async.wait_all;\n" ::);
#endif
}
// A block per (key head, 16 value columns): 128 threads for each of the key head's three value heads, which share the
// staged k and q rows.  128 blocks, one an SM, in one wave (each walks every chunk: a second wave would double the
// time).  A thread owns one token's row of the products (4 columns) and holds that token's T and P rows in registers,
// loaded at the chunk's start so they land during the first product; the next chunk's k (a second buffer), q (after
// this chunk's last read of q), v, gamma and beta load while this chunk computes.  Three barriers a chunk.
__global__ void __launch_bounds__(128 * VPK) gdn_chunk_scan_kernel(float* __restrict__ state, const float* __restrict__ h,
                                                                   const float* __restrict__ beta, const float* __restrict__ tm,
                                                                   const float* __restrict__ pm, const float* __restrict__ gm,
                                                                   float* __restrict__ oc_out, int64_t t0, int nch, int64_t T) {
    extern __shared__ __align__(16) float gsm[];
    constexpr int NT = 128 * VPK, HEAD = S * GDV + 3 * GCH * GDV;   // threads; a head's shared floats
    float* kbuf = gsm;                     // [2][GCH][GKP]  k, double-buffered
    float* sq = kbuf + 2 * GCH * GKP;      // [GCH][GKP]
    const int qh = blockIdx.x, c0 = blockIdx.y * GDV, j = threadIdx.x / 128, tid = threadIdx.x % 128;
    const int vh = qh + j * HK;
    float* ss = sq + GCH * GKP + j * HEAD; // [S][GDV]  the state slice at the chunk's start
    float* sy = ss + S * GDV;              // [GCH][GDV]  Y
    float* sd = sy + GCH * GDV;            // [GCH][GDV]  D
    float* sdd = sd + GCH * GDV;           // [GCH][GDV]  exp(gamma_last - gamma_t) D
    const int rq = tid >> 2, vq = tid & 3;   // the update's tile: rows 4rq..4rq+3; both tiles: columns 4vq..4vq+3
    const int tt = tid >> 2, vv = 4 * vq;    // the products' tile: token tt
    const size_t rs = (size_t) HV * S;
    auto stage_kq = [&](int64_t c_t0, int n, float* dst, bool isq) {   // k or q rows of a chunk, cp.async
        for (int p = threadIdx.x; p < GCH * (S / 4); p += NT) {
            const int t = p / (S / 4), r = (p % (S / 4)) * 4;
            if (t < n) gdn_cp16(dst + t * GKP + r, h + (c_t0 + t) * C + (isq ? 0 : HK * S) + qh * S + r);
            else *reinterpret_cast<float4*>(dst + t * GKP + r) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
    };
    // this tile's v, gamma, beta and the chunk's last gamma (registers)
    auto load_vgb = [&](int ch, int64_t c_t0, int n, float4& v4, float& gam, float& bet, float& glast) {
        v4 = tt < n ? __ldg(reinterpret_cast<const float4*>(h + (c_t0 + tt) * C + 2 * HK * S + vh * S + c0 + vv))
                    : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        const float* g = gm + ((int64_t) ch * HV + vh) * GCH;
        gam = __ldg(g + tt);
        glast = __ldg(g + GCH - 1);
        bet = tt < n ? __ldg(beta + (c_t0 + tt) * HV + vh) : 0.0f;
    };
    float s[4][4];
#pragma unroll
    for (int x = 0; x < 4; ++x) {
#pragma unroll
        for (int y = 0; y < 4; ++y) s[x][y] = state[(size_t) (4 * rq + x) * rs + (size_t) vh * S + c0 + vv + y];
        *reinterpret_cast<float4*>(&ss[(4 * rq + x) * GDV + vv]) = make_float4(s[x][0], s[x][1], s[x][2], s[x][3]);
    }
    const float out_scale = rsqrtf((float) S);
    float4 v4;
    float gam, bet, glast;
    {
        const int n0 = (int) min((int64_t) GCH, T - t0);
        stage_kq(t0, n0, kbuf, false);
        stage_kq(t0, n0, sq, true);
        gdn_cp_commit();
        load_vgb(0, t0, n0, v4, gam, bet, glast);
        gdn_cp_wait_all();
        __syncthreads();
    }
    for (int ch = 0; ch < nch; ++ch) {
        const int64_t c_t0 = t0 + (int64_t) ch * GCH;
        const int n = (int) min((int64_t) GCH, T - c_t0);
        const bool more = ch + 1 < nch;
        const int64_t n_t0 = c_t0 + GCH;
        const int nn = more ? (int) min((int64_t) GCH, T - n_t0) : 0;
        const float* sk = kbuf + (ch & 1) * GCH * GKP;
        // this token's T and P rows into registers now: they land while the first product runs
        float tr[GCH], pr[GCH];
        {
            const float4* T4 = reinterpret_cast<const float4*>(tm + (((int64_t) ch * HV + vh) * GCH + tt) * GCH);
            const float4* P4 = reinterpret_cast<const float4*>(pm + (((int64_t) ch * HV + vh) * GCH + tt) * GCH);
#pragma unroll
            for (int i = 0; i < GCH / 4; ++i) {
                const float4 a = __ldg(T4 + i), b = __ldg(P4 + i);
                tr[4 * i] = a.x; tr[4 * i + 1] = a.y; tr[4 * i + 2] = a.z; tr[4 * i + 3] = a.w;
                pr[4 * i] = b.x; pr[4 * i + 1] = b.y; pr[4 * i + 2] = b.z; pr[4 * i + 3] = b.w;
            }
        }
        float4 nv4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float ngam = 0.0f, nbet = 0.0f, nglast = 0.0f;
        if (more) {   // the next chunk's v, gamma and beta; the one after into L2 (its k and q: after barrier A)
            load_vgb(ch + 1, n_t0, nn, nv4, ngam, nbet, nglast);
            const int64_t f_t0 = n_t0 + GCH;
            const int t = threadIdx.x >> 3, l = threadIdx.x & 7;
            if (t < GCH && f_t0 + t < T) gdn_pf_l2(h + (f_t0 + t) * C + (l < 4 ? HK * S : 0) + qh * S + 32 * (l & 3));
            if (tid < GCH) {
                gdn_pf_l2(tm + (((int64_t) (ch + 1) * HV + vh) * GCH + tid) * GCH);
                gdn_pf_l2(pm + (((int64_t) (ch + 1) * HV + vh) * GCH + tid) * GCH);
            }
        }
        // X = K S0 and Q S0 for token tt, then Y = beta (V - exp(gamma) X)
        float x[4] = {0.f, 0.f, 0.f, 0.f}, qs[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll 4
        for (int r = 0; r < S; r += 4) {
            const float4 k4 = *reinterpret_cast<const float4*>(&sk[tt * GKP + r]);
            const float4 q4 = *reinterpret_cast<const float4*>(&sq[tt * GKP + r]);
            const float kk[4] = {k4.x, k4.y, k4.z, k4.w}, qq[4] = {q4.x, q4.y, q4.z, q4.w};
#pragma unroll
            for (int jj = 0; jj < 4; ++jj) {
                const float4 s4 = *reinterpret_cast<const float4*>(&ss[(r + jj) * GDV + vv]);
                x[0] = fmaf(kk[jj], s4.x, x[0]); x[1] = fmaf(kk[jj], s4.y, x[1]);
                x[2] = fmaf(kk[jj], s4.z, x[2]); x[3] = fmaf(kk[jj], s4.w, x[3]);
                qs[0] = fmaf(qq[jj], s4.x, qs[0]); qs[1] = fmaf(qq[jj], s4.y, qs[1]);
                qs[2] = fmaf(qq[jj], s4.z, qs[2]); qs[3] = fmaf(qq[jj], s4.w, qs[3]);
            }
        }
        const float e = expf(gam);
        *reinterpret_cast<float4*>(&sy[tt * GDV + vv]) = make_float4(bet * (v4.x - e * x[0]), bet * (v4.y - e * x[1]),
                                                                     bet * (v4.z - e * x[2]), bet * (v4.w - e * x[3]));
        __syncthreads();   // (A) Y complete; every read of q done
        if (more) {        // the next chunk's k into the other buffer, its q into the single q buffer
            stage_kq(n_t0, nn, kbuf + ((ch + 1) & 1) * GCH * GKP, false);
            stage_kq(n_t0, nn, sq, true);
            gdn_cp_commit();
        }
        // D = T Y (T is zero above its diagonal), and D decayed to the chunk's end for the update
        float d[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int i = 0; i < GCH; ++i) {
            const float4 y4 = *reinterpret_cast<const float4*>(&sy[i * GDV + vv]);
            d[0] = fmaf(tr[i], y4.x, d[0]); d[1] = fmaf(tr[i], y4.y, d[1]);
            d[2] = fmaf(tr[i], y4.z, d[2]); d[3] = fmaf(tr[i], y4.w, d[3]);
        }
        const float f = expf(glast - gam);
        *reinterpret_cast<float4*>(&sd[tt * GDV + vv]) = make_float4(d[0], d[1], d[2], d[3]);
        *reinterpret_cast<float4*>(&sdd[tt * GDV + vv]) = make_float4(f * d[0], f * d[1], f * d[2], f * d[3]);
        __syncthreads();   // (B) D complete
        // o = exp(gamma) Q S0 + P D (P is zero above its diagonal), the output
        float o[4] = {e * qs[0], e * qs[1], e * qs[2], e * qs[3]};
#pragma unroll
        for (int i = 0; i < GCH; ++i) {
            const float4 d4 = *reinterpret_cast<const float4*>(&sd[i * GDV + vv]);
            o[0] = fmaf(pr[i], d4.x, o[0]); o[1] = fmaf(pr[i], d4.y, o[1]);
            o[2] = fmaf(pr[i], d4.z, o[2]); o[3] = fmaf(pr[i], d4.w, o[3]);
        }
        if (tt < n)
            *reinterpret_cast<float4*>(oc_out + (c_t0 + tt) * HV * S + vh * S + c0 + vv) =
                make_float4(o[0] * out_scale, o[1] * out_scale, o[2] * out_scale, o[3] * out_scale);
        // S = exp(gamma_last) S0 + K^T (decayed D)
        const float gL = expf(glast);
#pragma unroll
        for (int xx = 0; xx < 4; ++xx)
#pragma unroll
            for (int y = 0; y < 4; ++y) s[xx][y] *= gL;
#pragma unroll 4
        for (int t = 0; t < GCH; ++t) {
            const float4 k4 = *reinterpret_cast<const float4*>(&sk[t * GKP + 4 * rq]);
            const float4 d4 = *reinterpret_cast<const float4*>(&sdd[t * GDV + vv]);
            const float kx[4] = {k4.x, k4.y, k4.z, k4.w}, dy[4] = {d4.x, d4.y, d4.z, d4.w};
#pragma unroll
            for (int xx = 0; xx < 4; ++xx)
#pragma unroll
                for (int y = 0; y < 4; ++y) s[xx][y] = fmaf(kx[xx], dy[y], s[xx][y]);
        }
#pragma unroll
        for (int xx = 0; xx < 4; ++xx)
            *reinterpret_cast<float4*>(&ss[(4 * rq + xx) * GDV + vv]) = make_float4(s[xx][0], s[xx][1], s[xx][2], s[xx][3]);
        v4 = nv4; gam = ngam; bet = nbet; glast = nglast;
        gdn_cp_wait_all();
        __syncthreads();   // (C) the new ss, the next k and q landed; every read of sd, sdd and this k buffer done
    }
#pragma unroll
    for (int xx = 0; xx < 4; ++xx)
#pragma unroll
        for (int y = 0; y < 4; ++y) state[(size_t) (4 * rq + xx) * rs + (size_t) vh * S + c0 + vv + y] = s[xx][y];
}
// the same scan on the tensor cores (STRATA_GDN_TC=1, gdn_rec_tc below); src/prefill/gdn_rec_parity.cu includes the
// same text
#include "gdn_tc.cuh"
#include "gdn_double.cuh"
__global__ void __launch_bounds__(128) only_values(const float* __restrict__ hist, const float* __restrict__ qkv,
                                                         const float* __restrict__ w, float* __restrict__ h, int64_t T,
                                                         float eps) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int64_t by = (int64_t) (gridDim.y - 1 - blockIdx.y);
    const int64_t tb = (by * 4 + warp) * CONVW_TOK;
    if (tb >= T) return;
    const int64_t te = tb + CONVW_TOK < T ? tb + CONVW_TOK : T;
    const int c0 = (blockIdx.x + 2*HK) * 128 + lane * 4;
    const bool norm = false;   // q / k heads
    float wr[4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int k = 0; k < 4; ++k) wr[i][k] = w[(c0 + i) * 4 + k];
    float4 p0, p1, p2;   // inputs t - 3, t - 2, t - 1
    auto input = [&](int64_t t) -> float4 {
        if (t >= 0) return *reinterpret_cast<const float4*>(qkv + t * C + c0);
        return make_float4(hist[(c0 + 0) * 3 + (int) (t + 3)], hist[(c0 + 1) * 3 + (int) (t + 3)],
                           hist[(c0 + 2) * 3 + (int) (t + 3)], hist[(c0 + 3) * 3 + (int) (t + 3)]);
    };
    p0 = input(tb - 3); p1 = input(tb - 2); p2 = input(tb - 1);
#pragma unroll 4
    for (int64_t t = tb; t < te; ++t) {
        const float4 x = *reinterpret_cast<const float4*>(qkv + t * C + c0);
        const float xv[4] = {x.x, x.y, x.z, x.w}, a0[4] = {p0.x, p0.y, p0.z, p0.w}, a1[4] = {p1.x, p1.y, p1.z, p1.w},
                    a2[4] = {p2.x, p2.y, p2.z, p2.w};
        float o[4];
        float sq = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float s = a0[i] * wr[i][0] + a1[i] * wr[i][1] + a2[i] * wr[i][2] + xv[i] * wr[i][3];
            o[i] = s / (1.0f + __expf(-s));
            if (norm) sq = fmaf(o[i], o[i], sq);
        }
        if (norm) {
#pragma unroll
            for (int m = 16; m > 0; m >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, m);
            const float rn = rsqrtf(sq + eps);
#pragma unroll
            for (int i = 0; i < 4; ++i) o[i] *= rn;
        }
        *reinterpret_cast<float4*>(h + t * C + c0) = make_float4(o[0], o[1], o[2], o[3]);
        p0 = p1; p1 = p2; p2 = x;
    }
}
// One warp owns one (time,head). The shuffle tree and four FMA terms match conv_w.
__device__ __forceinline__ float4 read_convolution(const float* hist,const float* qkv,const float* weights,
        int64_t t,int c0,int64_t T) {
    if(t>=T)return make_float4(0,0,0,0);
    float4 data[4];
    #pragma unroll
    for(int j=0;j<4;j++){
        const int64_t at=t+j-3;
        data[j]=at>=0?*reinterpret_cast<const float4*>(qkv+at*C+c0):
            make_float4(hist[(c0+0)*3+at+3],hist[(c0+1)*3+at+3],hist[(c0+2)*3+at+3],hist[(c0+3)*3+at+3]);
    }
    float v[4],ss=0.f;
    #pragma unroll
    for(int i=0;i<4;i++){
        const float4 w=*reinterpret_cast<const float4*>(weights+(c0+i)*4);
        float s=reinterpret_cast<float*>(&data[0])[i]*w.x+reinterpret_cast<float*>(&data[1])[i]*w.y+
                reinterpret_cast<float*>(&data[2])[i]*w.z+reinterpret_cast<float*>(&data[3])[i]*w.w;
        v[i]=s/(1.f+__expf(-s));
        ss=fmaf(v[i],v[i],ss);
    }
    #pragma unroll
    for(int m=16;m;m>>=1)ss+=__shfl_xor_sync(0xffffffffu,ss,m);
    float rn=rsqrtf(ss+1e-6f);
    return make_float4(v[0]*rn,v[1]*rn,v[2]*rn,v[3]*rn);
}

template <int NP_PREP = 3>
__global__ void __launch_bounds__(256) conv_prep(const float* __restrict__ hist,const float* __restrict__ qkv,const float* __restrict__ w, const float* __restrict__ gate,
                                                          const float* __restrict__ beta, uint16_t* __restrict__ ti,
                                                          float* __restrict__ te, float4* __restrict__ sc,
                                                          uint16_t* __restrict__ kq, uint16_t* __restrict__ pi, int64_t t0,
                                                          int64_t T) {
    extern __shared__ __align__(16) float gsm[];
    uint16_t* im = reinterpret_cast<uint16_t*>(gsm);   // [4][GCH][GTC_KP]  k hi, k lo, q hi, q lo (x 2^8)
    float* skk = gsm + 4 * GCH * GTC_KP / 2;           // [GCH][GTP]  k_t.k_i
    float* sqk = skk + GCH * GTP;                      // [GCH][GTP]  q_t.k_i
    float* sa = gsm;                                   // [VPK][GCH][GTP]  A, then T below the diagonal (over the
                                                       // images: read by then)
    const int qh = blockIdx.y, ch = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int64_t tb = t0 + (int64_t) ch * GCH;
    const int n = (int) min((int64_t) GCH, T - tb);
    // after the Gram: warps j and VPK + j take value head j (lane i: token i), the first A, the solve and T, the
    // second P and the token scalars; their beta and gate (past the end: gate 0, beta 0, no effect on S) are loaded
    // now so that they are in by then
    const int j = warp % VPK, vh = qh + j * HK, i = lane;
    const bool pv = warp < 2 * VPK && i < n;
    const float b = pv ? beta[(tb + i) * HV + vh] : 0.0f;
    float gam = pv ? gate[(tb + i) * HV + vh] : 0.0f;
    {   // k and q as float4, every load issued before the first store; the images to shared and to global
        constexpr int NP = GCH * S / 4 / 256;   // float4 a thread, each of k and q
        float4 kv[NP], qv[NP];
#pragma unroll
        for (int m = 0; m < NP; ++m) {
            const int p = tid + 256 * m, t = p / (S / 4), r = (p % (S / 4)) * 4;
            kv[m]=read_convolution(hist,qkv,w,tb+t,HK*S+qh*S+r,T);
            qv[m]=read_convolution(hist,qkv,w,tb+t,qh*S+r,T);
        }
        uint16_t* img = kq + ((size_t) ch * HK + qh) * 4 * GCH * S;
#pragma unroll
        for (int m = 0; m < NP; ++m) {
            const int p = tid + 256 * m, t = p / (S / 4), r = (p % (S / 4)) * 4;
            const int o = t * GTC_KP + r;
            if constexpr (NP_PREP == 1) {
                gtc_hi_store4(im + o, kv[m], 256.0f);
                gtc_hi_store4(im + 2 * GCH * GTC_KP + o, qv[m], 256.0f);
                gtc_hi_store4(img + t * S + r, kv[m], 256.0f);
                gtc_hi_store4(img + 2 * GCH * S + t * S + r, qv[m], 256.0f);
            } else {
                gtc_split_store4(im + o, im + GCH * GTC_KP + o, kv[m], 256.0f);
                gtc_split_store4(im + 2 * GCH * GTC_KP + o, im + 3 * GCH * GTC_KP + o, qv[m], 256.0f);
                gtc_split_store4(img + t * S + r, img + GCH * S + t * S + r, kv[m], 256.0f);
                if constexpr (NP_PREP == 3)
                    gtc_split_store4(img + 2 * GCH * S + t * S + r, img + 3 * GCH * S + t * S + r, qv[m], 256.0f);
                else
                    gtc_hi_store4(img + 2 * GCH * S + t * S + r, qv[m], 256.0f);
            }
        }
    }
    __syncthreads();
    {   // the Gram products: warp w takes product w >> 2 (k_t.k_i, q_t.k_i), rows 16 ((w >> 1) & 1).. (the A
        // tile, by ldmatrix as a row-major [t][r] 16 x 16), columns 16 (w & 1).. (two n-tiles: B = k^T, stored
        // [n][k] = the k rows, by ldmatrix as the scan's gtc_prod_state); the accumulators come out x 2^16
        const int pr = warp >> 2, mt = (warp >> 1) & 1, np = warp & 1;
        const uint16_t* ah_ = im + 2 * pr * GCH * GTC_KP + (16 * mt + (lane & 7) + 8 * ((lane >> 3) & 1)) * GTC_KP + 8 * (lane >> 4);
        const uint16_t* bh_ = im + (16 * np + 8 * (lane >> 4) + (lane & 7)) * GTC_KP + 8 * ((lane >> 3) & 1);
        float c[2][4] = {};
#pragma unroll
        for (int kk = 0; kk < S / 16; ++kk) {
            uint32_t ah[4], bh[4];
            gtc_ldsm_x4(ah, ah_ + 16 * kk);
            gtc_ldsm_x4(bh, bh_ + 16 * kk);
            if constexpr (NP_PREP == 1) {
                gtc_mma_f16(c[0], ah, bh[0], bh[1]);
                gtc_mma_f16(c[1], ah, bh[2], bh[3]);
            } else {
                uint32_t al[4], bl[4];
                gtc_ldsm_x4(al, ah_ + GCH * GTC_KP + 16 * kk);
                gtc_ldsm_x4(bl, bh_ + GCH * GTC_KP + 16 * kk);
                gtc_mma3_f16(c[0], ah, al, bh[0], bh[1], bl[0], bl[1]);
                gtc_mma3_f16(c[1], ah, al, bh[2], bh[3], bl[2], bl[3]);
            }
        }
        float* g = pr ? sqk : skk;
        const int gid = lane >> 2, tig = lane & 3;
#pragma unroll
        for (int j = 0; j < 2; ++j)
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const int t = 16 * mt + gid + 8 * (q >> 1), i = 16 * np + 8 * j + 2 * tig + (q & 1);
                g[t * GTP + i] = i <= t ? c[j][q] * gtc_pow2(-16) : 0.0f;
            }
    }
    __syncthreads();
    if (warp >= 2 * VPK) return;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const float u = __shfl_up_sync(0xffffffffu, gam, o);
        if (lane >= o) gam += u;
    }
    if (warp >= VPK) {   // P = exp(gamma_t - gamma_i) q_t.k_i (i <= t) x 2^8 as f16 hi / lo; the scalars
        uint16_t* Ph = pi + ((int64_t) ch * HV + vh) * 2 * GCH * GCH;
        uint16_t* Pl = Ph + GCH * GCH;
#pragma unroll
        for (int t = 0; t < GCH; ++t) {
            const float gt = __shfl_sync(0xffffffffu, gam, t);
            const float p = (i <= t ? expf(gt - gam) * sqk[t * GTP + i] : 0.0f) * 256.0f;
            const __half hi = __float2half_rn(p);
            Ph[t * GCH + i] = __half_as_ushort(hi);
            if constexpr (NP_PREP == 3) Pl[t * GCH + i] = __half_as_ushort(__float2half_rn(p - __half2float(hi)));
        }
        const float gL = __shfl_sync(0xffffffffu, gam, GCH - 1);
        sc[((int64_t) ch * HV + vh) * GCH + i] = make_float4(b, expf(gam), expf(gL - gam), gam);
        return;
    }
    float* a = sa + j * GCH * GTP;
#pragma unroll
    for (int t = 0; t < GCH; ++t) {
        const float gt = __shfl_sync(0xffffffffu, gam, t), bt = __shfl_sync(0xffffffffu, b, t);
        a[t * GTP + i] = i < t ? bt * expf(gt - gam) * skk[t * GTP + i] : (i == t ? 1.0f : 0.0f);
    }
    __syncwarp();
    // T = (I + A)^-1 by forward substitution, row by row: T[t][i] = -sum_{k < t} A[t][k] T[k][i] over the finished
    // rows (diagonal 1, zeros above it: the terms k < i add an exact 0, so the same bits as summing from k = i).
    // Lane i keeps its column T[.][i] in registers, so a row needs only A's row t (a broadcast load a term) and A
    // is never written: no store and no __syncwarp a row
    float tv[GCH];
    tv[0] = i == 0 ? 1.0f : 0.0f;
#pragma unroll
    for (int t = 1; t < GCH; ++t) {
        float v = 0.0f;
#pragma unroll
        for (int k = 0; k < t; ++k) v = fmaf(-a[t * GTP + k], tv[k], v);
        tv[t] = i < t ? v : (i == t ? 1.0f : 0.0f);
    }
    // T's images x 2^et (its largest entry in [2^14, 2^15), as the scan scales its own operands)
    float mt4[4] = {};
#pragma unroll
    for (int t = 0; t < GCH; ++t) mt4[t & 3] = fmaxf(mt4[t & 3], fabsf(tv[t]));
    const int et = gtc_scale_exp(gtc_warp_max(fmaxf(fmaxf(mt4[0], mt4[1]), fmaxf(mt4[2], mt4[3]))));
    const float sT = gtc_pow2(et);
    uint16_t* Th = ti + ((int64_t) ch * HV + vh) * 2 * GCH * GCH;
    uint16_t* Tl = Th + GCH * GCH;
#pragma unroll
    for (int t = 0; t < GCH; ++t) {
        const float x = tv[t] * sT;
        const __half hi = __float2half_rn(x);
        Th[t * GCH + i] = __half_as_ushort(hi);
        if constexpr (NP_PREP >= 2) Tl[t * GCH + i] = __half_as_ushort(__float2half_rn(x - __half2float(hi)));
    }
    if (i == 0) te[(int64_t) ch * HV + vh] = gtc_pow2(-et);
}


// The scratch, one a device: allocated on first use at its largest (GSB / GCH chunks of T, P and gamma: 25.6 MB) and
// kept (a device runs its prompt on one stream).  A stream-ordered allocation and free per call, even from a pool that
// keeps its memory, cost host time the GPU waited for (a 2K prompt's recurrence took 78 ms against 34 ms for
// gdn_rec_kh_kernel).
float* gdn_chunk_scratch() {
    static float* bufs[64] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); return nullptr; }
#if defined(STRATA_Q4_LITE) && defined(STRATA_Q4_SM120_FILL)
    dev = strata::core::scratch_slot(dev);   // STRATA_PP_TWIN: two prompt units on one card, each with a scratch of its own
#endif
    if (bufs[dev] == nullptr) {
        const size_t n = (size_t) (GSB / GCH) * HV * (2 * GCH * GCH + GCH);
        if (cudaMalloc((void**) &bufs[dev], n * sizeof(float)) != cudaSuccess) {
            cudaGetLastError();
            bufs[dev] = nullptr;
        }
    }
    return bufs[dev];
}

// The whole recurrence of T tokens in super-blocks of GSB: a prep and a scan launch each, the scratch (T, P and gamma
// of a super-block's chunks: up to GSB / GCH x 48 heads x (2 x 32 x 32 + 32) floats, 25.6 MB) from gdn_chunk_scratch.
// y: the [T][HV][S] output.  An error return means nothing was launched (the caller takes another kernel): the scratch
// could not be had, or the card has fewer than 128 SMs (a second wave of the scan would double it) or too little
// shared memory for it (Turing).
cudaError_t gdn_rec_chunked(float* state, const float* h, const float* gate, const float* beta, float* y, int64_t T,
                            cudaStream_t s) {
    if (T <= 0) return cudaSuccess;
    {   // sm_80+ (cp.async), the scan's 128 blocks one an SM in one wave, and its 93.7 KB of shared memory (else:
        // another kernel)
        int dev = 0, major = 0, sms = 0, smem = 0;
        if (cudaGetDevice(&dev) != cudaSuccess ||
            cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
            cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess ||
            cudaDeviceGetAttribute(&smem, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) != cudaSuccess) {
            cudaGetLastError();
            return cudaErrorNotSupported;
        }
        // STRATA_GDN_CHUNKED=2 skips the SM-count test (measurement on a card under 128 SMs: the scan then runs in
        // several waves and is expected to be slower than the default kernel; the architecture and shared-memory
        // tests stay)
        static const bool any_sms_env = [] { const char* v = std::getenv("STRATA_GDN_CHUNKED"); return v != nullptr && std::atoi(v) >= 2; }();
        const GdnProbe* pr = gdn_probe_get();   // tests only: the same as =2, per call
        const bool any_sms = any_sms_env || (pr != nullptr && pr->any_sms);
        if (strata::cc_major_of(major) < 8 || (!any_sms && sms < HK * (S / GDV)) || (size_t) strata::smem_optin_of(smem) < kChunkScanSmem)
            return cudaErrorNotSupported;
    }
    float* scratch = gdn_chunk_scratch();
    if (scratch == nullptr) return cudaErrorMemoryAllocation;
    // the scratch segment: a test may ask for a smaller one than GSB (a multiple of GCH); production always GSB
    int64_t gsb = GSB;
    if (const GdnProbe* pr = gdn_probe_get())
        if (pr->gsb >= GCH && pr->gsb < GSB) gsb = (pr->gsb / GCH) * GCH;
    const int nb = (int) ((std::min<int64_t>(gsb, T) + GCH - 1) / GCH);
    const size_t tsz = (size_t) nb * HV * GCH * GCH;
    float *tm = scratch, *pm = tm + tsz, *gm = pm + tsz;
    {   // once a device
        static bool attrs[64] = {};
        int dev = 0;
        cudaGetDevice(&dev);
        if (dev >= 0 && dev < 64 && !attrs[dev]) {
            cudaFuncSetAttribute(gdn_chunk_prep_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) kChunkPrepSmem);
            cudaFuncSetAttribute(gdn_chunk_scan_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) kChunkScanSmem);
            attrs[dev] = true;
        }
    }
    for (int64_t t0 = 0; t0 < T; t0 += gsb) {
        const int nch = (int) ((std::min<int64_t>(gsb, T - t0) + GCH - 1) / GCH);
        gdn_chunk_prep_kernel<<<dim3((unsigned) nch, HK), 256, kChunkPrepSmem, s>>>(h, gate, beta, tm, pm, gm, t0, T);
        gdn_chunk_scan_kernel<<<dim3(HK, S / GDV), 128 * VPK, kChunkScanSmem, s>>>(state, h, beta, tm, pm, gm, y, t0, nch, T);
    }
    return cudaSuccess;   // launch errors surface at the caller's check; an error above means nothing ran
}
// STRATA_GDN_TC=1: gdn_rec_chunked with the scan on the tensor cores (gdn_tc_scan_kernel, gdn_tc.cuh) and the prep
// that also writes its f16 images (gdn_tc_prep_kernel, scratch gdn_tc_scratch), 48 blocks of 256 threads in one wave.  An error return means nothing was launched: the card is below
// sm_80, has fewer than 48 SMs, or less than 122 KB of shared memory a block.
// value tiles a head for the split tensor-core scan: STRATA_GDN_TC_TILES=1|2|4|8 (or the probe's tc_tiles) asks; automatic otherwise
int gdn_tc_tiles() {
    const GdnProbe* pr = gdn_probe_get();
    if (pr != nullptr && pr->tc_tiles > 0) return pr->tc_tiles >= 4 ? 4 : pr->tc_tiles >= 2 ? 2 : 1;
    static const int e = [] { const char* v = std::getenv("STRATA_GDN_TC_TILES"); return v ? std::atoi(v) : 0; }();
    if (e > 0) return e >= 8 ? 8 : e >= 4 ? 4 : e >= 2 ? 2 : 1;
    // automatic: two tiles when all 2 x HV blocks fit the card in one wave (measured: PRO 5000 / 110 SMs rec 1.47x; A6000 / 84 SMs
    // is 1.25x SLOWER with two tiles, its 96 blocks need a second wave)
    static int sms_of[64] = {};
    static int cc_of_dev[64] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); return 1; }
    if (sms_of[dev] == 0) {
        int n = 0, mj = 0, mn = 0;
        if (cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess) { cudaGetLastError(); n = 1; }
        if (cudaDeviceGetAttribute(&mj, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
            cudaDeviceGetAttribute(&mn, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess) {
            cudaGetLastError();
            cc_of_dev[dev] = -1;
        } else {
            cc_of_dev[dev] = strata::cc_of(mj, mn);
        }
        sms_of[dev] = n;
    }
    // four tiles (gdn_tc_scan_8c_kernel<4>: 4 x HV blocks of 4 warps = 128 threads, 8 columns a warp, 512 active TC pipes vs 256)
    // when all 4 x HV blocks fit the card in one wave: default on for desktop sm_120 (cc == 120, excluding sm_121 Spark),
    // opt-in elsewhere; STRATA_GDN_TC_TILES4=0 keeps two tiles.
    static const int tiles4_env = [] {
        const char* v = std::getenv("STRATA_GDN_TC_TILES4");
        return (v == nullptr || v[0] == '\0') ? -1 : (v[0] != '0' ? 1 : 0);
    }();
#ifdef STRATA_RTX30_CUDA
    const bool tiles4 = tiles4_env >= 0
                            ? (tiles4_env != 0)
                            : ((cc_of_dev[dev] == 120 && strata::nv8211_device(dev)) ||
                               strata::prefill::rtx30_q4_pf_exp(dev));
    if (tiles4 && strata::prefill::rtx30_q4_pf_exp(dev)) return 4;
#else  // not STRATA_RTX30_CUDA: the base text
    const bool tiles4 = tiles4_env >= 0 ? (tiles4_env != 0) : (cc_of_dev[dev] == 120 && strata::nv8211_device(dev));
#endif  // STRATA_RTX30_CUDA
    return tiles4 && sms_of[dev] >= 4 * HV ? 4 : sms_of[dev] >= 2 * HV ? 2 : 1;
}
// the output norm's operands, when the split scan fuses it (see gdn_tc_scan_kernel NORM)
struct GdnTcNorm {
    const float* z;
    const float* gamma;
    float eps;
    uint16_t* y16;
    int64_t ld16;
};
struct GdnTcFusedQk {
    float* history;
    const float* qkv;
    const float* conv_w;
    float* hbuf;
    float l2eps;
};
cudaError_t gdn_rec_tc(float* state, const float* h, const float* gate, const float* beta, float* y, int64_t T,
                       cudaStream_t s, bool split = false, int np = 3, const GdnTcNorm* nm = nullptr, int tiles = 1,
                       float* hist=nullptr, const float* qkv=nullptr, const float* weights=nullptr, float* values=nullptr,
                       const GdnTcFusedQk* fqk = nullptr) {
    if (T <= 0) return cudaSuccess;
    // STRATA_GDN_TC_ANY_SMS=1 (opt-in, off by default): lifts the sms >= HV (48) guard for the split GDN TC scan
    // on <48-SM CUDA cards (e.g. RTX 3060/4060/5060), running the 48 blocks across waves while keeping the
    // architecture (>= sm_80), shared-memory, and single-block SM guards intact. On Windows CUDA, STRATA_GDN_TC=1
    // must also be set since the TC scan is off by default there. Adapted from dzubakin/strata-scoria (MIT, 8aef5b147c).
    static const bool any_sms_env = [] {
        const char* v = std::getenv("STRATA_GDN_TC_ANY_SMS");
        return v != nullptr && std::atoi(v) != 0;
    }();
    int any_sms_dev = 0, sms_count = 0;
    {   // sm_75 (Turing): the same scan with every m16n8k16 as two m16n8k8 and a single-buffered 50 KiB plan
        // (gdn_tc_scan_sm75_kernel).  It is a NEW path and ships OFF: STRATA_GDN_TC75=0/unset returns the serial
        // recurrence (this returns cudaErrorNotSupported and gdn_recurrence_impl falls through).  Selected on the raw
        // compute capability 7.5 only (a device pass built for sm_75), never through STRATA_EMULATE_CC, since the
        // sm_75 kernel body is compiled only for __CUDA_ARCH__ == 750.
        static signed char raw75[64] = {};
        int dev = 0;
        if (cudaGetDevice(&dev) == cudaSuccess && dev >= 0 && dev < 64) {
            if (raw75[dev] == 0) {
                int mj = 0, mn = 0;
                raw75[dev] = (cudaDeviceGetAttribute(&mj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                              cudaDeviceGetAttribute(&mn, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess &&
                              mj == 7 && mn == 5) ? 1 : -1;
                if (raw75[dev] < 0) cudaGetLastError();
            }
            if (raw75[dev] > 0) {
                static const bool tc75 = [] { const char* v = std::getenv("STRATA_GDN_TC75"); return v != nullptr && std::atoi(v) != 0; }();
                if (!tc75) return cudaErrorNotSupported;
                if (split || nm != nullptr) return cudaErrorNotSupported;   // the sm_75 kernel writes the FP32 output only
                int smem = 0;
                if (cudaDeviceGetAttribute(&smem, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) != cudaSuccess) {
                    cudaGetLastError();
                    return cudaErrorNotSupported;
                }
                if ((size_t) smem < kTcScanSmemSm75<4>) return cudaErrorNotSupported;
                static int bin75_ok[64] = {};   // 0 = unchecked, 1 = ok, -1 = this binary has no sm_75 code
                if (bin75_ok[dev] == 0) {
                    cudaFuncAttributes fa{};
                    if (cudaFuncGetAttributes(&fa, gdn_tc_scan_sm75_kernel<3, 4>) == cudaSuccess && fa.binaryVersion >= 75) bin75_ok[dev] = 1;
                    else { cudaGetLastError(); bin75_ok[dev] = -1; }
                }
                if (bin75_ok[dev] < 0) return cudaErrorNotSupported;
                const GtcScratch sc75 = gdn_tc_scratch();
                if (sc75.ti == nullptr) return cudaErrorMemoryAllocation;
                static bool attrs75[64] = {};
                if (!attrs75[dev]) {
                    cudaFuncSetAttribute(gdn_tc_scan_sm75_kernel<3, 4>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) kTcScanSmemSm75<4>);
                    cudaFuncSetAttribute(gdn_tc_prep_kernel<3>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) kTcPrepSmem);
                    attrs75[dev] = true;
                }
                static bool logged75 = false;
                if (!logged75) {
                    logged75 = true;
                    std::fprintf(stderr, "prefill: GDN tensor-core scan sm_75 active (STRATA_GDN_TC75=1): %d blocks of %d threads, %zu B shared memory a block\n",
                                 HV * 4, (GTC_CW8 / 4) * 32, kTcScanSmemSm75<4>);
                }
                for (int64_t t0 = 0; t0 < T; t0 += GSB) {
                    const int nch = (int) ((std::min<int64_t>(GSB, T - t0) + GCH - 1) / GCH);
                    gdn_tc_prep_kernel<<<dim3((unsigned) nch, HK), 256, kTcPrepSmem, s>>>(h, gate, beta, sc75.ti, sc75.te, sc75.sc, sc75.kq, sc75.pi, t0, T);
                    gdn_tc_scan_sm75_kernel<3, 4><<<HV * 4, (GTC_CW8 / 4) * 32, kTcScanSmemSm75<4>, s>>>(state, h, sc75.ti, sc75.te, sc75.sc, sc75.kq, sc75.pi, y, t0, nch, T);
                }
                return cudaSuccess;
            }
        } else {
            cudaGetLastError();
        }
    }
    {
        int major = 0, smem = 0;
        if (cudaGetDevice(&any_sms_dev) != cudaSuccess ||
            cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, any_sms_dev) != cudaSuccess ||
            cudaDeviceGetAttribute(&sms_count, cudaDevAttrMultiProcessorCount, any_sms_dev) != cudaSuccess ||
            cudaDeviceGetAttribute(&smem, cudaDevAttrMaxSharedMemoryPerBlockOptin, any_sms_dev) != cudaSuccess) {
            cudaGetLastError();
            return cudaErrorNotSupported;
        }
        const GdnProbe* pr = gdn_probe_get();   // tests only: fewer SMs than value heads run the 48 blocks in several waves
        const bool any_sms = (split && any_sms_env) || (pr != nullptr && pr->any_sms);
        if (strata::cc_major_of(major) < 8 || (!any_sms && sms_count < HV) ||
            (size_t) strata::smem_optin_of(smem) < (split ? (nm ? kTcScanSmemSplitNorm : kTcScanSmemSplit) : kTcScanSmem<false>))
            return cudaErrorNotSupported;
    }
    const GtcScratch sc = gdn_tc_scratch();
    if (sc.ti == nullptr) return cudaErrorMemoryAllocation;
    int dev = -1;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); return cudaErrorNotSupported; }
    {   // Check sm_80+ binary/PTX support BEFORE setting dynamic SMEM attributes.
        static std::atomic<int> bin80_ok[64]{};   // 0 = unchecked, 1 = ok, -1 = binary lacks sm_80+ code
        int ok80 = bin80_ok[dev].load(std::memory_order_acquire);
        if (ok80 == 0) {
            cudaFuncAttributes fa{};
            if (cudaFuncGetAttributes(&fa, gdn_tc_scan_8c_kernel<4>) == cudaSuccess &&
                fa.binaryVersion >= 80 && fa.ptxVersion >= 80) ok80 = 1;
            else { cudaGetLastError(); ok80 = -1; }
            bin80_ok[dev].store(ok80, std::memory_order_release);
        }
        if (ok80 < 0) return cudaErrorNotSupported;
    }
    {   // once a device
        static std::atomic<int> attrs[3][64]{};   // 0 = unchecked, 1 = ok, -1 = failed
        const int ai = nm && split ? 2 : (split ? 1 : 0);
        int st_attr = attrs[ai][dev].load(std::memory_order_acquire);
        if (st_attr == 0) {
            bool ok = true;
            auto set_smem = [&](const void* fn, size_t bytes) {
                if (cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) bytes) != cudaSuccess) ok = false;
            };
            if (split) {
                set_smem((const void*) gdn_tc_scan_kernel<false, true, 3, 2>, kTcScanSmemSplit);
                set_smem((const void*) gdn_tc_scan_8c_kernel<4, 3>, kTcScan8cSmem<4, 3>);
                set_smem((const void*) gdn_tc_scan_8c_kernel<4, 2>, kTcScan8cSmem<4, 2>);
                set_smem((const void*) gdn_tc_scan_8c_kernel<4, 1>, kTcScan8cSmem<4, 1>);
                set_smem((const void*) gdn_tc_scan_8c_kernel<8, 1>, kTcScan8cSmem<8, 1>);
                cudaFuncSetAttribute(gdn_tc_scan_8c_kernel<4, 1>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                cudaFuncSetAttribute(gdn_tc_scan_8c_kernel<8, 1>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            }
            if (ai == 2) {
                set_smem((const void*) gdn_tc_scan_kernel<true, true>, kTcScanSmemSplitNorm);
                set_smem((const void*) gdn_tc_scan_kernel<true, true, 2>, kTcScanSmemSplitNorm);
                set_smem((const void*) gdn_tc_scan_kernel<true, true, 1>, kTcScanSmemSplitNorm);
            } else if (split) {
                set_smem((const void*) gdn_tc_scan_kernel<false, true>, kTcScanSmemSplit);
                set_smem((const void*) gdn_tc_scan_kernel<false, true, 2>, kTcScanSmemSplit);
                set_smem((const void*) gdn_tc_scan_kernel<false, true, 1>, kTcScanSmemSplit);
            } else {
                set_smem((const void*) gdn_tc_scan_kernel<false>, kTcScanSmem<false>);
            }
            cudaGetLastError();
            st_attr = ok ? 1 : -1;
            attrs[ai][dev].store(st_attr, std::memory_order_release);
        }
        if (st_attr < 0) return cudaErrorNotSupported;
    }
    if (fqk != nullptr) {
        // V-only conv + SiLU (leaves old history intact for gdn_tc_prep_fused_qk_kernel's fused Q/K conv)
        gdn_conv_w_kernel<<<dim3(HV, (unsigned) ((T + 4 * CONVW_TOK - 1) / (4 * CONVW_TOK))), 128, 0, s>>>(
            fqk->history, fqk->qkv, fqk->conv_w, fqk->hbuf, T, fqk->l2eps, 2 * HK);
    }
    const bool use_8c8 = tiles == 8 && np == 1 && split && !nm && ((reinterpret_cast<uintptr_t>(y) & 7u) == 0);
    const bool use_8c4 = (tiles == 4 || (tiles == 8 && !use_8c8)) && split && !nm && ((reinterpret_cast<uintptr_t>(y) & 7u) == 0);
    if (hist) {
        if (!use_8c4 || np!=3 || !qkv || !weights || h!=values || GSB<8 || C!=2*HV*S) return cudaErrorNotSupported;
        // qkv and y may have a common base. Before each later prepare the earlier scan
        // has overwritten at most t0/2 input rows. The next read starts at t0-3.
        only_values<<<dim3(HV,(unsigned)((T+127)/128)),128,0,s>>>(hist,qkv,weights,values,T,1e-6f);
    }
    for (int64_t t0 = 0; t0 < T; t0 += GSB) {
        const int nch = (int) ((std::min<int64_t>(GSB, T - t0) + GCH - 1) / GCH);
        if (hist) conv_prep<3><<<dim3((unsigned)nch,HK),256,kTcPrepSmem,s>>>(
            hist,qkv,weights,gate,beta,sc.ti,sc.te,sc.sc,sc.kq,sc.pi,t0,T);
        else if (fqk != nullptr) {
            if (np == 1) gdn_tc_prep_fused_qk_kernel<1><<<dim3((unsigned) nch, HK), 256, kTcPrepSmem, s>>>(gate, beta, sc.ti, sc.te, sc.sc, sc.kq, sc.pi, t0, T, fqk->qkv, fqk->conv_w, fqk->history, fqk->l2eps);
            else if (np == 2) gdn_tc_prep_fused_qk_kernel<2><<<dim3((unsigned) nch, HK), 256, kTcPrepSmem, s>>>(gate, beta, sc.ti, sc.te, sc.sc, sc.kq, sc.pi, t0, T, fqk->qkv, fqk->conv_w, fqk->history, fqk->l2eps);
            else gdn_tc_prep_fused_qk_kernel<3><<<dim3((unsigned) nch, HK), 256, kTcPrepSmem, s>>>(gate, beta, sc.ti, sc.te, sc.sc, sc.kq, sc.pi, t0, T, fqk->qkv, fqk->conv_w, fqk->history, fqk->l2eps);
        } else {
            if (np == 1) gdn_tc_prep_kernel<1><<<dim3((unsigned) nch, HK), 256, kTcPrepSmem, s>>>(h, gate, beta, sc.ti, sc.te, sc.sc, sc.kq, sc.pi, t0, T);
            else if (np == 2) gdn_tc_prep_kernel<2><<<dim3((unsigned) nch, HK), 256, kTcPrepSmem, s>>>(h, gate, beta, sc.ti, sc.te, sc.sc, sc.kq, sc.pi, t0, T);
            else gdn_tc_prep_kernel<3><<<dim3((unsigned) nch, HK), 256, kTcPrepSmem, s>>>(h, gate, beta, sc.ti, sc.te, sc.sc, sc.kq, sc.pi, t0, T);
        }
        if (use_8c8) {   // 8 x HV blocks of 2 warps (64 threads, 2 blocks/SM in compact 44 KiB SMEM -> all 170 SMs busy in 1 wave)
            gdn_tc_scan_8c_kernel<8, 1><<<HV * 8, (GTC_CW8 / 8) * 32, kTcScan8cSmem<8, 1>, s>>>(state, h, sc.ti, sc.te, sc.sc, sc.kq, sc.pi, y, t0, nch, T);
        } else if (use_8c4) {   // 4 x HV blocks of GTC_CW8 / 4 = 4 warps (128 threads, 8 cols/warp): 512 active TC pipes on 128 SMs
            if (np == 2) gdn_tc_scan_8c_kernel<4, 2><<<HV * 4, (GTC_CW8 / 4) * 32, kTcScan8cSmem<4, 2>, s>>>(state, h, sc.ti, sc.te, sc.sc, sc.kq, sc.pi, y, t0, nch, T);
            else if (np == 1) gdn_tc_scan_8c_kernel<4, 1><<<HV * 4, (GTC_CW8 / 4) * 32, kTcScan8cSmem<4, 1>, s>>>(state, h, sc.ti, sc.te, sc.sc, sc.kq, sc.pi, y, t0, nch, T);
            else gdn_tc_scan_8c_kernel<4, 3><<<HV * 4, (GTC_CW8 / 4) * 32, kTcScan8cSmem<4, 3>, s>>>(state, h, sc.ti, sc.te, sc.sc, sc.kq, sc.pi, y, t0, nch, T);
        } else if (tiles == 2 && split && !nm && np == 3) {
            gdn_tc_scan_kernel<false, true, 3, 2><<<HV * 2, GTC_CW * 16, kTcScanSmemSplit, s>>>(state, h, sc.ti, sc.te, sc.sc, sc.kq, sc.pi, y, t0, nch, T);
        } else if (nm && split) {
#define STRATA_TCN(NPV) gdn_tc_scan_kernel<true, true, NPV><<<HV, GTC_CW * 32, kTcScanSmemSplitNorm, s>>>(state, h, sc.ti, sc.te, sc.sc, sc.kq, sc.pi, y, t0, nch, T, nm->z, nm->gamma, nm->eps, nm->y16, nm->ld16)
            if (np == 2) STRATA_TCN(2);
            else if (np == 1) STRATA_TCN(1);
            else STRATA_TCN(3);
#undef STRATA_TCN
        } else if (split && np == 2)
            gdn_tc_scan_kernel<false, true, 2><<<HV, GTC_CW * 32, kTcScanSmemSplit, s>>>(state, h, sc.ti, sc.te, sc.sc, sc.kq, sc.pi, y, t0, nch, T);
        else if (split && np == 1)
            gdn_tc_scan_kernel<false, true, 1><<<HV, GTC_CW * 32, kTcScanSmemSplit, s>>>(state, h, sc.ti, sc.te, sc.sc, sc.kq, sc.pi, y, t0, nch, T);
        else if (split)
            gdn_tc_scan_kernel<false, true><<<HV, GTC_CW * 32, kTcScanSmemSplit, s>>>(state, h, sc.ti, sc.te, sc.sc, sc.kq, sc.pi, y, t0, nch, T);
        else
            gdn_tc_scan_kernel<false><<<HV, GTC_CW * 32, kTcScanSmem<false>, s>>>(state, h, sc.ti, sc.te, sc.sc, sc.kq, sc.pi, y, t0, nch, T);
    }
    if (fqk != nullptr) {
        gdn_conv_hist_kernel<<<(unsigned) ((C + 127) / 128), 128, 0, s>>>(fqk->history, fqk->qkv, T);
    }
    static std::atomic<bool> announced[64] = {};
    if (hist) gdn_conv_hist_kernel<<<C/128,128,0,s>>>(hist,qkv,T);
    if (split && any_sms_env && sms_count < HV && any_sms_dev >= 0 && any_sms_dev < 64 &&
        !announced[any_sms_dev].exchange(true, std::memory_order_relaxed)) {
        std::fprintf(stderr, "strata ab: STRATA_GDN_TC_ANY_SMS active=1 (CUDA%d, split scan, %d SMs < %d value heads)\n",
                     any_sms_dev, sms_count, HV);
    }
    return cudaSuccess;
}
// Why gdn_rec_chunked (tc false) or gdn_rec_tc (tc true) launched nothing, in words: the same tests asked again.  Only
// the gdn_probe.hpp `reason` uses it (a test says what it timed); the dispatch itself never calls it.
const char* gdn_chunk_why(bool tc, cudaError_t e, bool any_sms, bool split = false) {
    static thread_local char buf[200];
    if (e == cudaErrorMemoryAllocation) return "scratch allocation failed";
    int dev = 0, major = 0, sms = 0, smem = 0;
    if (cudaGetDevice(&dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&smem, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) != cudaSuccess) {
        cudaGetLastError();
        return "device attributes unavailable";
    }
    const int cc = strata::cc_major_of(major);
    const size_t need = tc ? (split ? kTcScanSmemSplit : (size_t) kTcScanSmem<false>) : kChunkScanSmem;
    const int sm_need = tc ? HV : HK * (S / GDV);
    if (cc < 8) std::snprintf(buf, sizeof buf, "compute capability %d < 8 (cp.async)", cc);
    else if (!tc && !any_sms && sms < sm_need)
        std::snprintf(buf, sizeof buf, "%d SMs < %d: the scan would run in several waves (STRATA_GDN_CHUNKED=2 bypasses)", sms, sm_need);
    else if (tc && !any_sms && sms < sm_need) std::snprintf(buf, sizeof buf, "%d SMs < %d (one block per value head)", sms, sm_need);
    else if ((size_t) strata::smem_optin_of(smem) < need)
        std::snprintf(buf, sizeof buf, "shared memory per block %d B < %zu B needed", strata::smem_optin_of(smem), need);
    else std::snprintf(buf, sizeof buf, "not supported (%s)", cudaGetErrorString(e));
    return buf;
}
#endif
#if defined(__HIPCC__)   // the Aurora (gfx11) recurrence kernels: AMD builds only
// Aurora (S23): the recurrence with the column-split grid of gdn_rec_cols_pipe_kernel (four 32-column blocks per value
// head) but FOUR LANES per column, lane g holding the column's state rows 32g .. 32g + 31 in registers - exactly the
// row group the old kernel's thread (col, rg = g) held - so a token needs no __syncthreads: the four kv / o partials
// meet through wave shuffles and are added in the old order red[0] + red[1] + red[2] + red[3] (the same bits;
// tests/hip/gdn_rec_head.cpp).  The q/k rows, v, gate and beta are staged in LDS HT tokens at a time, the next chunk
// loaded into registers while this one computes, and a token's k and q rows are read into registers before its
// products (one LDS latency per token, not one per load).  The old kernels took ~4 barriers per token and ~3.5 us
// per token and layer on the Radeon 8060S; the output norm runs after it in gdn_out_norm_warp_kernel.
// STRATA_GDN_HEAD=0: the old kernels.
constexpr int HT = 4;                           // tokens per staged chunk (LDS ~10 KB: all 192 blocks resident)
constexpr int QCB = 32;                         // columns per block
constexpr int QTH = QCB * 4;                    // threads per block: 4 lanes per column
constexpr int QRS = 36;                         // staged row-group stride (32 rows + 4 pad: the 4 groups' reads
                                                // land in different LDS banks)
constexpr int QPF = HT * 2 * S / 4 / QTH;       // float4 of q/k each thread prefetches per chunk (2)
__global__ void __launch_bounds__(QTH) gdn_rec_quad_kernel(float* __restrict__ state, const float* __restrict__ h,
                                                           const float* __restrict__ gate, const float* __restrict__ beta,
                                                           float* __restrict__ oc_out, int64_t T) {
    __shared__ __align__(16) float sqk[2][HT][2][4 * QRS];   // [buffer][token][q | k][group][row (padded)]
    __shared__ float sgb[2][2][HT];                         // [buffer][gate | beta][token]
    __shared__ float sv[2][HT][QCB];                        // [buffer][token][column] v
    const int head = blockIdx.x / (S / QCB), cb = blockIdx.x % (S / QCB);
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
    const int g = lane >> 3, cl = wave * 8 + (lane & 7), col = cb * QCB + cl;   // row group, column in block / head
    const int qh = head % HK;
    float s[32];
    {
        const float* base = state + ((size_t) (g * 32) * HV + head) * S + col;
#pragma unroll
        for (int r = 0; r < 32; ++r) s[r] = base[(size_t) r * HV * S];
    }
    float4 pf[QPF];
    float pv[HT], pgb = 0.0f;
    // chunk c's inputs into registers: q/k (float4 i of the chunk's [token][q|k][S/4] block), the column's v (lanes of
    // group 0) and gate (threads 0..HT-1) / beta (HT..2HT-1) of token `tid % HT`
    auto fetch = [&](int64_t c) {
        const int64_t t0 = c * HT;
#pragma unroll
        for (int u = 0; u < QPF; ++u) {
            const int i = tid + u * QTH;
            const int tt = i / (2 * S / 4), rem = i % (2 * S / 4), part = rem / (S / 4), r4 = rem % (S / 4);
            const int64_t t = t0 + tt;
            pf[u] = t < T ? *reinterpret_cast<const float4*>(h + t * C + part * HK * S + qh * S + r4 * 4)
                          : make_float4(0.f, 0.f, 0.f, 0.f);
        }
        if (g == 0) {
#pragma unroll
            for (int tt = 0; tt < HT; ++tt) {
                const int64_t t = t0 + tt;
                pv[tt] = t < T ? h[t * C + 2 * HK * S + head * S + col] : 0.0f;
            }
        }
        if (tid < 2 * HT) {
            const int64_t t = t0 + (tid % HT);
            pgb = t < T ? (tid < HT ? gate : beta)[t * HV + head] : 0.0f;
        }
    };
    const float rs_s = rsqrtf((float) S);
    const int src0 = lane & 7;                       // lane of group 0 for this column; group j is src0 + 8 j
    const int64_t nch = (T + HT - 1) / HT;
    if (nch > 0) fetch(0);
    for (int64_t c = 0; c < nch; ++c) {
        const int b = (int) (c & 1);
        if (g == 0) {
#pragma unroll
            for (int tt = 0; tt < HT; ++tt) sv[b][tt][cl] = pv[tt];
        }
#pragma unroll
        for (int u = 0; u < QPF; ++u) {
            const int i = tid + u * QTH;
            const int tt = i / (2 * S / 4), rem = i % (2 * S / 4), part = rem / (S / 4), r4 = rem % (S / 4);
            const int row = r4 * 4;
            *reinterpret_cast<float4*>(&sqk[b][tt][part][(row >> 5) * QRS + (row & 31)]) = pf[u];
        }
        if (tid < 2 * HT) sgb[b][tid / HT][tid % HT] = pgb;
        __syncthreads();                               // chunk c staged (buffer b was last read two chunks ago)
        if (c + 1 < nch) fetch(c + 1);
        const int64_t t0 = c * HT;
        const int nt = (int) (T - t0 < HT ? T - t0 : HT);
        for (int tt = 0; tt < nt; ++tt) {
            float k[32], q[32];
            {
                const float4* k4 = reinterpret_cast<const float4*>(&sqk[b][tt][1][g * QRS]);
                const float4* q4 = reinterpret_cast<const float4*>(&sqk[b][tt][0][g * QRS]);
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const float4 kk = k4[j], qq = q4[j];
                    k[4 * j] = kk.x; k[4 * j + 1] = kk.y; k[4 * j + 2] = kk.z; k[4 * j + 3] = kk.w;
                    q[4 * j] = qq.x; q[4 * j + 1] = qq.y; q[4 * j + 2] = qq.z; q[4 * j + 3] = qq.w;
                }
            }
            const float g_exp = __expf(sgb[b][0][tt]);
            float kv = 0.0f;
#pragma unroll
            for (int r = 0; r < 32; ++r) kv = fmaf(s[r], k[r], kv);
            const float p0 = __shfl_sync(0xffffffffu, kv, src0), p1 = __shfl_sync(0xffffffffu, kv, src0 + 8),
                        p2 = __shfl_sync(0xffffffffu, kv, src0 + 16), p3 = __shfl_sync(0xffffffffu, kv, src0 + 24);
            const float kv_col = p0 + p1 + p2 + p3;
            const float cvt = sv[b][tt][cl], cbt = sgb[b][1][tt];
            const float delta = (cvt - g_exp * kv_col) * cbt;
            float o = 0.0f;
#pragma unroll
            for (int r = 0; r < 32; ++r) {
                s[r] = fmaf(g_exp, s[r], k[r] * delta);
                o = fmaf(s[r], q[r], o);
            }
            const float o0 = __shfl_sync(0xffffffffu, o, src0), o1 = __shfl_sync(0xffffffffu, o, src0 + 8),
                        o2 = __shfl_sync(0xffffffffu, o, src0 + 16), o3 = __shfl_sync(0xffffffffu, o, src0 + 24);
            if (g == 0) oc_out[(t0 + tt) * HV * S + head * S + col] = (o0 + o1 + o2 + o3) * rs_s;
        }
    }
    {
        float* base = state + ((size_t) (g * 32) * HV + head) * S + col;
#pragma unroll
        for (int r = 0; r < 32; ++r) base[(size_t) r * HV * S] = s[r];
    }
}
// Aurora (S23, opt-in STRATA_GDN_PP=1): gdn_rec_quad_kernel with the same arithmetic in the same order, two changes in
// how it is compiled.  (1) The VGPR count: the 32 state-row addresses of the first loads were kept live across the
// whole walk to be reused by the final stores (64 VGPRs, 196 in all = 7 waves a SIMD for the 192 blocks of 4 waves
// that need 9.6): the stores' lane offset goes through an asm so the addresses are made again, 133 VGPRs, all blocks
// resident.  (2) A full chunk's four tokens run with the state alternating between two register sets (the update
// writes the other set), so the compiler emits no 32 register copies after the update.
__global__ void __launch_bounds__(QTH) gdn_rec_quad_pp_kernel(float* __restrict__ state, const float* __restrict__ h,
                                                           const float* __restrict__ gate, const float* __restrict__ beta,
                                                           float* __restrict__ oc_out, int64_t T) {
    __shared__ __align__(16) float sqk[2][HT][2][4 * QRS];   // [buffer][token][q | k][group][row (padded)]
    __shared__ float sgb[2][2][HT];                         // [buffer][gate | beta][token]
    __shared__ float sv[2][HT][QCB];                        // [buffer][token][column] v
    const int head = blockIdx.x / (S / QCB), cb = blockIdx.x % (S / QCB);
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
    const int g = lane >> 3, cl = wave * 8 + (lane & 7), col = cb * QCB + cl;   // row group, column in block / head
    const int qh = head % HK;
    float s[32];
    {
        const float* sb = state + (size_t) head * S;
        const uint32_t voff = (uint32_t) ((g * 32) * HV * S + col);
#pragma unroll
        for (int r = 0; r < 32; ++r) s[r] = sb[(size_t) r * HV * S + voff];
    }
    float4 pf[QPF];
    float pv[HT], pgb = 0.0f;
    // chunk c's inputs into registers: q/k (float4 i of the chunk's [token][q|k][S/4] block), the column's v (lanes of
    // group 0) and gate (threads 0..HT-1) / beta (HT..2HT-1) of token `tid % HT`
    auto fetch = [&](int64_t c) {
        const int64_t t0 = c * HT;
#pragma unroll
        for (int u = 0; u < QPF; ++u) {
            const int i = tid + u * QTH;
            const int tt = i / (2 * S / 4), rem = i % (2 * S / 4), part = rem / (S / 4), r4 = rem % (S / 4);
            const int64_t t = t0 + tt;
            pf[u] = t < T ? *reinterpret_cast<const float4*>(h + t * C + part * HK * S + qh * S + r4 * 4)
                          : make_float4(0.f, 0.f, 0.f, 0.f);
        }
        if (g == 0) {
#pragma unroll
            for (int tt = 0; tt < HT; ++tt) {
                const int64_t t = t0 + tt;
                pv[tt] = t < T ? h[t * C + 2 * HK * S + head * S + col] : 0.0f;
            }
        }
        if (tid < 2 * HT) {
            const int64_t t = t0 + (tid % HT);
            pgb = t < T ? (tid < HT ? gate : beta)[t * HV + head] : 0.0f;
        }
    };
    const float rs_s = rsqrtf((float) S);
    const int src0 = lane & 7;                       // lane of group 0 for this column; group j is src0 + 8 j
    const int64_t nch = (T + HT - 1) / HT;
    if (nch > 0) fetch(0);
    for (int64_t c = 0; c < nch; ++c) {
        const int b = (int) (c & 1);
        if (g == 0) {
#pragma unroll
            for (int tt = 0; tt < HT; ++tt) sv[b][tt][cl] = pv[tt];
        }
#pragma unroll
        for (int u = 0; u < QPF; ++u) {
            const int i = tid + u * QTH;
            const int tt = i / (2 * S / 4), rem = i % (2 * S / 4), part = rem / (S / 4), r4 = rem % (S / 4);
            const int row = r4 * 4;
            *reinterpret_cast<float4*>(&sqk[b][tt][part][(row >> 5) * QRS + (row & 31)]) = pf[u];
        }
        if (tid < 2 * HT) sgb[b][tid / HT][tid % HT] = pgb;
        __syncthreads();                               // chunk c staged (buffer b was last read two chunks ago)
        if (c + 1 < nch) fetch(c + 1);
        const int64_t t0 = c * HT;
        const int nt = (int) (T - t0 < HT ? T - t0 : HT);
        auto token = [&](int tt, float (&sin)[32], float (&sout)[32]) {
            float k[32], q[32];
            {
                const float4* k4 = reinterpret_cast<const float4*>(&sqk[b][tt][1][g * QRS]);
                const float4* q4 = reinterpret_cast<const float4*>(&sqk[b][tt][0][g * QRS]);
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const float4 kk = k4[j], qq = q4[j];
                    k[4 * j] = kk.x; k[4 * j + 1] = kk.y; k[4 * j + 2] = kk.z; k[4 * j + 3] = kk.w;
                    q[4 * j] = qq.x; q[4 * j + 1] = qq.y; q[4 * j + 2] = qq.z; q[4 * j + 3] = qq.w;
                }
            }
            const float g_exp = __expf(sgb[b][0][tt]);
            float kv = 0.0f;
#pragma unroll
            for (int r = 0; r < 32; ++r) kv = fmaf(sin[r], k[r], kv);
            const float p0 = __shfl_sync(0xffffffffu, kv, src0), p1 = __shfl_sync(0xffffffffu, kv, src0 + 8),
                        p2 = __shfl_sync(0xffffffffu, kv, src0 + 16), p3 = __shfl_sync(0xffffffffu, kv, src0 + 24);
            const float kv_col = p0 + p1 + p2 + p3;
            const float cvt = sv[b][tt][cl], cbt = sgb[b][1][tt];
            const float delta = (cvt - g_exp * kv_col) * cbt;
            float o = 0.0f;
#pragma unroll
            for (int r = 0; r < 32; ++r) {
                sout[r] = fmaf(g_exp, sin[r], k[r] * delta);
                o = fmaf(sout[r], q[r], o);
            }
            const float o0 = __shfl_sync(0xffffffffu, o, src0), o1 = __shfl_sync(0xffffffffu, o, src0 + 8),
                        o2 = __shfl_sync(0xffffffffu, o, src0 + 16), o3 = __shfl_sync(0xffffffffu, o, src0 + 24);
            if (g == 0) oc_out[(t0 + tt) * HV * S + head * S + col] = (o0 + o1 + o2 + o3) * rs_s;
        };
        if (nt == HT) {   // the state alternates between two register sets: no copy after the update
            float s2[32];
            token(0, s, s2);
            token(1, s2, s);
            token(2, s, s2);
            token(3, s2, s);
        } else {
            for (int tt = 0; tt < nt; ++tt) {
                float s2[32];
                token(tt, s, s2);
#pragma unroll
                for (int r = 0; r < 32; ++r) s[r] = s2[r];
            }
        }
    }
    {
        float* sb = state + (size_t) head * S;
        uint32_t voff = (uint32_t) ((g * 32) * HV * S + col);
        asm volatile("" : "+v"(voff));   // (so the loads' 32 addresses are not kept alive across the whole loop)
#pragma unroll
        for (int r = 0; r < 32; ++r) sb[(size_t) r * HV * S + voff] = s[r];
    }
}

// Aurora (S23, opt-in STRATA_GDN_PP=2): gdn_rec_quad_kernel with two columns per lane (a wave: 4 row groups x 8 lanes x
// 2 columns = 16 columns; a block of 4 waves 64 columns, 96 blocks).  A lane's two columns share the k / q rows it
// reads from shared memory (half the LDS reads and shuffles per column, the kernel's limit) and give each wave two
// independent dependency chains; the 384 waves fit in one round at 230 VGPRs.  Per column the same arithmetic in
// the same order (the same bits as gdn_rec_quad_kernel).  The store of the state goes through an asm for the reason
// given at gdn_rec_quad_pp_kernel.

// ---- C2: two columns per lane (a wave: 4 row groups x 8 lanes x 2 columns = 16 columns; a block of 4 waves 64
// columns).  A lane's two columns share the k / q rows it reads from LDS (half the LDS reads and shuffles per column
// and two independent dependency chains in each wave).  Per column the same arithmetic in the same order.
constexpr int C2CB = 64;                          // columns per block
constexpr int C2PF = HT * 2 * S / 4 / QTH;        // float4 of q/k each thread prefetches per chunk (2)
__global__ void __launch_bounds__(QTH) gdn_rec_quad2c_kernel(float* __restrict__ state, const float* __restrict__ h,
                                                             const float* __restrict__ gate, const float* __restrict__ beta,
                                                             float* __restrict__ oc_out, int64_t T) {
    __shared__ __align__(16) float sqk[2][HT][2][4 * QRS];
    __shared__ float sgb[2][2][HT];
    __shared__ float sv[2][HT][C2CB];
    const int head = blockIdx.x / (S / C2CB), cb = blockIdx.x % (S / C2CB);
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
    const int g = lane >> 3, cl0 = wave * 16 + (lane & 7), cl1 = cl0 + 8;   // the lane's two columns in the block
    const int col0 = cb * C2CB + cl0, col1 = cb * C2CB + cl1;
    const int qh = head % HK;
    float s0[32], s1[32];
    {
        const float* sb = state + (size_t) head * S;
        const uint32_t voff = (uint32_t) ((g * 32) * HV * S);
#pragma unroll
        for (int r = 0; r < 32; ++r) { s0[r] = sb[(size_t) r * HV * S + voff + col0]; s1[r] = sb[(size_t) r * HV * S + voff + col1]; }
    }
    float4 pf[C2PF];
    float pv[2][HT], pgb = 0.0f;
    auto fetch = [&](int64_t c) {
        const int64_t t0 = c * HT;
#pragma unroll
        for (int u = 0; u < C2PF; ++u) {
            const int i = tid + u * QTH;
            const int tt = i / (2 * S / 4), rem = i % (2 * S / 4), part = rem / (S / 4), r4 = rem % (S / 4);
            const int64_t t = t0 + tt;
            pf[u] = t < T ? *reinterpret_cast<const float4*>(h + t * C + part * HK * S + qh * S + r4 * 4)
                          : make_float4(0.f, 0.f, 0.f, 0.f);
        }
        if (g == 0) {
#pragma unroll
            for (int tt = 0; tt < HT; ++tt) {
                const int64_t t = t0 + tt;
                pv[0][tt] = t < T ? h[t * C + 2 * HK * S + head * S + col0] : 0.0f;
                pv[1][tt] = t < T ? h[t * C + 2 * HK * S + head * S + col1] : 0.0f;
            }
        }
        if (tid < 2 * HT) {
            const int64_t t = t0 + (tid % HT);
            pgb = t < T ? (tid < HT ? gate : beta)[t * HV + head] : 0.0f;
        }
    };
    const float rs_s = rsqrtf((float) S);
    const int src0 = lane & 7;
    const int64_t nch = (T + HT - 1) / HT;
    if (nch > 0) fetch(0);
    for (int64_t c = 0; c < nch; ++c) {
        const int b = (int) (c & 1);
        if (g == 0) {
#pragma unroll
            for (int tt = 0; tt < HT; ++tt) { sv[b][tt][cl0] = pv[0][tt]; sv[b][tt][cl1] = pv[1][tt]; }
        }
#pragma unroll
        for (int u = 0; u < C2PF; ++u) {
            const int i = tid + u * QTH;
            const int tt = i / (2 * S / 4), rem = i % (2 * S / 4), part = rem / (S / 4), r4 = rem % (S / 4);
            const int row = r4 * 4;
            *reinterpret_cast<float4*>(&sqk[b][tt][part][(row >> 5) * QRS + (row & 31)]) = pf[u];
        }
        if (tid < 2 * HT) sgb[b][tid / HT][tid % HT] = pgb;
        __syncthreads();
        if (c + 1 < nch) fetch(c + 1);
        const int64_t t0 = c * HT;
        const int nt = (int) (T - t0 < HT ? T - t0 : HT);
        for (int tt = 0; tt < nt; ++tt) {
#if defined(STRATA_Q4_LITE)
            // PR #10779: stream q4 from LDS inside the update loop to save 32 VGPRs (0-ULP bit-identical).
            float k[32];
            {
                const float4* k4 = reinterpret_cast<const float4*>(&sqk[b][tt][1][g * QRS]);
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const float4 kk = k4[j];
                    k[4 * j] = kk.x; k[4 * j + 1] = kk.y; k[4 * j + 2] = kk.z; k[4 * j + 3] = kk.w;
                }
            }
#else
            float k[32], q[32];
            {
                const float4* k4 = reinterpret_cast<const float4*>(&sqk[b][tt][1][g * QRS]);
                const float4* q4 = reinterpret_cast<const float4*>(&sqk[b][tt][0][g * QRS]);
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const float4 kk = k4[j], qq = q4[j];
                    k[4 * j] = kk.x; k[4 * j + 1] = kk.y; k[4 * j + 2] = kk.z; k[4 * j + 3] = kk.w;
                    q[4 * j] = qq.x; q[4 * j + 1] = qq.y; q[4 * j + 2] = qq.z; q[4 * j + 3] = qq.w;
                }
            }
#endif
            const float g_exp = __expf(sgb[b][0][tt]);
            float kv0 = 0.0f, kv1 = 0.0f;
#pragma unroll
            for (int r = 0; r < 32; ++r) { kv0 = fmaf(s0[r], k[r], kv0); kv1 = fmaf(s1[r], k[r], kv1); }
            const float a0 = __shfl_sync(0xffffffffu, kv0, src0), a1 = __shfl_sync(0xffffffffu, kv0, src0 + 8),
                        a2 = __shfl_sync(0xffffffffu, kv0, src0 + 16), a3 = __shfl_sync(0xffffffffu, kv0, src0 + 24);
            const float b0 = __shfl_sync(0xffffffffu, kv1, src0), b1 = __shfl_sync(0xffffffffu, kv1, src0 + 8),
                        b2 = __shfl_sync(0xffffffffu, kv1, src0 + 16), b3 = __shfl_sync(0xffffffffu, kv1, src0 + 24);
            const float kvc0 = a0 + a1 + a2 + a3, kvc1 = b0 + b1 + b2 + b3;
            const float cbt = sgb[b][1][tt];
            const float d0 = (sv[b][tt][cl0] - g_exp * kvc0) * cbt, d1 = (sv[b][tt][cl1] - g_exp * kvc1) * cbt;
            float o0 = 0.0f, o1 = 0.0f;
#if defined(STRATA_Q4_LITE)
            const float4* q4 = reinterpret_cast<const float4*>(&sqk[b][tt][0][g * QRS]);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float4 qq = q4[j];
                const int r = 4 * j;
                s0[r + 0] = fmaf(g_exp, s0[r + 0], k[r + 0] * d0);
                s1[r + 0] = fmaf(g_exp, s1[r + 0], k[r + 0] * d1);
                o0 = fmaf(s0[r + 0], qq.x, o0); o1 = fmaf(s1[r + 0], qq.x, o1);
                s0[r + 1] = fmaf(g_exp, s0[r + 1], k[r + 1] * d0);
                s1[r + 1] = fmaf(g_exp, s1[r + 1], k[r + 1] * d1);
                o0 = fmaf(s0[r + 1], qq.y, o0); o1 = fmaf(s1[r + 1], qq.y, o1);
                s0[r + 2] = fmaf(g_exp, s0[r + 2], k[r + 2] * d0);
                s1[r + 2] = fmaf(g_exp, s1[r + 2], k[r + 2] * d1);
                o0 = fmaf(s0[r + 2], qq.z, o0); o1 = fmaf(s1[r + 2], qq.z, o1);
                s0[r + 3] = fmaf(g_exp, s0[r + 3], k[r + 3] * d0);
                s1[r + 3] = fmaf(g_exp, s1[r + 3], k[r + 3] * d1);
                o0 = fmaf(s0[r + 3], qq.w, o0); o1 = fmaf(s1[r + 3], qq.w, o1);
            }
#else
#pragma unroll
            for (int r = 0; r < 32; ++r) {
                s0[r] = fmaf(g_exp, s0[r], k[r] * d0);
                s1[r] = fmaf(g_exp, s1[r], k[r] * d1);
                o0 = fmaf(s0[r], q[r], o0);
                o1 = fmaf(s1[r], q[r], o1);
            }
#endif
            const float x0 = __shfl_sync(0xffffffffu, o0, src0), x1 = __shfl_sync(0xffffffffu, o0, src0 + 8),
                        x2 = __shfl_sync(0xffffffffu, o0, src0 + 16), x3 = __shfl_sync(0xffffffffu, o0, src0 + 24);
            const float y0 = __shfl_sync(0xffffffffu, o1, src0), y1 = __shfl_sync(0xffffffffu, o1, src0 + 8),
                        y2 = __shfl_sync(0xffffffffu, o1, src0 + 16), y3 = __shfl_sync(0xffffffffu, o1, src0 + 24);
            if (g == 0) {
                oc_out[(t0 + tt) * HV * S + head * S + col0] = (x0 + x1 + x2 + x3) * rs_s;
                oc_out[(t0 + tt) * HV * S + head * S + col1] = (y0 + y1 + y2 + y3) * rs_s;
            }
        }
    }
    {
        float* sb = state + (size_t) head * S;
        uint32_t voff = (uint32_t) ((g * 32) * HV * S);
        asm volatile("" : "+v"(voff));
#pragma unroll
        for (int r = 0; r < 32; ++r) { sb[(size_t) r * HV * S + voff + col0] = s0[r]; sb[(size_t) r * HV * S + voff + col1] = s1[r]; }
    }
}

// gdn_out_norm_kernel's body over a grid-stride walk of the (token, head) rows: the old kernel launched a 128-thread
// block per row (T * 48 blocks; ~45 GB/s on the 8060S).  The same code per row (the same compiled arithmetic: a wave
// per row with four values per lane rounded differently in its first xor step).
template <bool WY>
__global__ void __launch_bounds__(S) gdn_out_norm_loop_kernel(const float* __restrict__ z, const float* __restrict__ gamma,
                                                              float eps, float* __restrict__ y, uint16_t* __restrict__ y16,
                                                              int64_t rows, int64_t ld16) {
    __shared__ float wsum[4];
    const int col = threadIdx.x;
    for (int64_t row = blockIdx.x; row < rows; row += gridDim.x) {
        const size_t at = (size_t) row * S + col;
        const float oc = y[at];
        // (warp_sum as the compiler built it: the first xor step adds the partner's rounded square to an unrounded own
        // one, an fma; spelled out so neither instance's contraction can differ)
        float sp = __fmaf_rn(oc, oc, __shfl_xor_sync(0xffffffffu, __fmul_rn(oc, oc), 16));
#pragma unroll
        for (int o = 8; o > 0; o >>= 1) sp = __fadd_rn(sp, __shfl_xor_sync(0xffffffffu, sp, o));
        __syncthreads();                               // the previous row's sums are read
        if ((col & 31) == 0) wsum[col >> 5] = sp;
        __syncthreads();
        const float ss = wsum[0] + wsum[1] + wsum[2] + wsum[3];
        const float bp = oc * rsqrtf(ss / (float) S + eps) * gamma[col], sg = sigm(z[at]);
        const size_t o16 = (size_t) (row / HV) * ld16 + (size_t) (row % HV) * S + col;
        if constexpr (WY) {
            const float v = bp * sg;
            y[at] = v;
            y16[o16] = hf(v);
        } else {
            // STRATA_GDN_NOY=1: nothing reads the FP32 result (403 MB per 16K chunk).  The FP16 value is what the
            // compiler makes of hf(v) next to the store: v_fma_mixlo_f16, the product rounded to FP16 once
#if defined(__gfx900__) || defined(__gfx801__) || defined(__gfx802__) || defined(__gfx803__) || defined(__gfx810__)
            // gfx900 and the gfx8 family have no v_fma_mix (gfx906+): the FP32 product rounded to FP16, which may
            // differ in the last bit
            y16[o16] = hf(bp * sg);
#else
            unsigned r;
            asm("v_fma_mixlo_f16 %0, %1, %2, 0" : "=v"(r) : "v"(sg), "v"(bp));
            y16[o16] = (uint16_t) r;
#endif
        }
    }
}
// STRATA_GDN_CHUNKED=1 on the gfx11 matrix cores: the recurrence in chunks of 16 tokens (the WY form of the CUDA
// chunked path above), FP16 operands and FP32 accumulation, the output norm fused.  Per value head, gamma_t the
// gate's sum from the chunk's start to t (inclusive; the code's sg) and S0 the state before the chunk:
//   A[t][i] = beta_t exp(gamma_t - gamma_i) k_t.k_i (i < t),  T = (I + A)^-1,  P[t][i] = exp(gamma_t - gamma_i) q_t.k_i (i <= t),
//   Y = beta (V - exp(gamma) K S0),  D = T Y,  o = exp(gamma) Q S0 + P D,
//   S = exp(gamma_last) S0 + K^T (exp(gamma_last - gamma) D).
// gdn_wmma_prep_kernel computes T and P of every chunk at once (they do not depend on the state); gdn_wmma_scan_kernel
// walks the chunks, a block per value head and a wave per 16 value columns, the state in the waves' WMMA accumulators
// (FP32), each product a 16 x 16 x 16 WMMA: k, q, T, P, D and the state as an operand are rounded to FP16 (relative
// 2^-11), so the output differs from the FP32 kernels by more than their rounding (tests/hip/gdn_chunked.cpp holds it
// to the bounds of its Error::ok).  The norm and the z gate run in the scan.
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__)
#define STRATA_GDN_WMMA 1   // device pass with the gfx11 WMMA intrinsic (the list of gfx_arch_is_gfx11_wmma)
#endif
constexpr int GW_CK = 16;          // tokens per chunk (a WMMA tile)
constexpr int GW_NW = S / 16;      // the scan's waves per block: one per 16 value columns
constexpr int GW_VPK = HV / HK;    // value heads per key head: the prep's waves per block
constexpr int GW_KP = S + 8;       // the scan's padded FP16 k / q rows
constexpr int GW_AHEAD = 3;        // the scan warms the cache this many chunks ahead
constexpr int64_t kGdnWmmaMin = 64;   // STRATA_GDN_CHUNKED=1 takes prompt chunks of this many tokens and more
// gfx12: the chunked kernels are faster than the sequential ones at every call length from 64 tokens up (1.7x to 2.5x on the
// layer), but the prompt-speed gain depends on the prompt: IQ3_S on an R9700, +3.9% at 4K, +5.0% at 8K (median of 7 pairs: borderline), +6.9% at 16K, +10.1% at
// 32K.  It first started at 12000 tokens for the old +5% bar; the owner then chose every gain (2026-10-30), and the final gate
// with the start at 64 measured +1.7% to +3.2% at 1-3K, +3.5% at 4K, +4.7% at 16K, +6.1% at 32K (20 pairs), KL 0.0025 mean /
// 0.0381 max, 55 of 61 tasks, a 30-minute soak clean.  So gfx12 takes it from the same 64 tokens as gfx11.
constexpr int64_t kGdnW12MinT = kGdnWmmaMin;
// gfx12 (RDNA4) only, STRATA_GDN_CHUNKED unset (owner 11-06, "ok" to a length-gated default): the chunked scan takes prompt chunks of 30,000 tokens or more -
// a long prompt (--prefill auto takes chunks up to 32,768 on gfx12, so a 32K prompt is one chunk of about 31,996-32,087 rows, which is why the line is 30,000 and not 32,000; +6.5% prompt speed at 32K, 3 of 3 rounds).  Shorter chunks keep the kernels they ran.
// STRATA_GDN_CHUNKED=0 turns it off, =1 takes every chunk of 64 tokens or more (the old opt-in), STRATA_GDN_CHUNKED_MIN=N moves the line.
inline int gdn_chunked_env() {   // -1 unset, else the number
    static const int v = [] { const char* e = std::getenv("STRATA_GDN_CHUNKED"); return e == nullptr || e[0] == '\0' ? -1 : std::atoi(e); }();
    return v;
}
inline bool gdn_chunked_auto(int64_t T) {   // unset: only on gfx12, only for long chunks (the caller has checked the device)
    static const int64_t lo_env = [] { const char* e = std::getenv("STRATA_GDN_CHUNKED_MIN"); return e != nullptr && e[0] != '\0' ? (int64_t) std::atoll(e) : (int64_t) -1; }();
    static const bool gfx12_defaults = [] { const char* e = std::getenv("STRATA_GFX12_DEFAULTS"); return !(e != nullptr && e[0] == '0'); }();   // (the gfx12 defaults' one off switch)
    if (gdn_chunked_env() >= 0 || !gfx12_defaults) return false;
    const int64_t lo = lo_env >= 0 ? lo_env : (((strata::core::r9700_pf_fast() && strata::core::r9700_pf_sub("STRATA_R9700_Q4_PF_GDN", true)) || (strata::core::r9700_pf_exact() && strata::core::r9700_pf_sub("STRATA_R9700_Q4_PF_EXACT_GDN", false))) ? (int64_t) kGdnW12MinT : (int64_t) 30000);
    return T >= lo;
}
typedef _Float16 gw_h16 __attribute__((ext_vector_type(16)));
typedef _Float16 gw_h8 __attribute__((ext_vector_type(8)));
typedef _Float16 gw_h2 __attribute__((ext_vector_type(2)));
typedef float gw_f8 __attribute__((ext_vector_type(8)));
typedef float gw_f4 __attribute__((ext_vector_type(4)));   // (HIP's float4 copies through memcpy, which kept a staged
                                                           // copy in scratch: a store that waits for the load)
__device__ __forceinline__ gw_f8 gw_mma(gw_h16 a, gw_h16 b, gw_f8 c) {
#if defined(STRATA_GDN_WMMA)
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
#else
    (void) a; (void) b; (void) c;
    __builtin_trap();   // not a gfx11 device pass: the runtime gate never launches it
#endif
}
// An accumulator tile (lane l: rows 2v + (l >> 4) for v = 0..7, column l & 15) as a B operand (lane l: column l & 15,
// rows 0..15, both halves of the wave alike): pairs of rows rounded to FP16 and packed, the other half's pairs fetched
// across (permlanex16), then interleaved by a byte permute whose selector depends on the lane's half (gw_sel).
struct GwSel { unsigned even, odd; };
__device__ __forceinline__ GwSel gw_sel(int hi) { return hi ? GwSel{0x01000504u, 0x03020706u} : GwSel{0x05040100u, 0x07060302u}; }
__device__ __forceinline__ gw_h16 gw_acc_to_b(gw_f8 x, GwSel ps) {
    unsigned wd[8];
#pragma unroll
    for (int m = 0; m < 4; ++m) {
        const gw_h2 p = {(_Float16) x[2 * m], (_Float16) x[2 * m + 1]};
        const unsigned own = __builtin_bit_cast(unsigned, p);
#if defined(STRATA_GDN_WMMA)
        const unsigned other = __builtin_amdgcn_permlanex16(own, own, 0x76543210u, 0xfedcba98u, false, false);
#else
        const unsigned other = own;
#endif
        wd[2 * m] = __builtin_amdgcn_perm(other, own, ps.even);
        wd[2 * m + 1] = __builtin_amdgcn_perm(other, own, ps.odd);
    }
    return __builtin_bit_cast(gw_h16, wd);
}
__device__ __forceinline__ gw_h16 gw_ld(const _Float16* p) {   // 32 bytes of LDS, 16-byte aligned
    const uint4 a = *reinterpret_cast<const uint4*>(p), b = *reinterpret_cast<const uint4*>(p + 8);
    const uint4 ab[2] = {a, b};
    return __builtin_bit_cast(gw_h16, ab);
}
// The wave's own LDS writes complete (read back across its lanes).  A gfx11 instruction: gfx12 device passes never run these kernels.
__device__ __forceinline__ void gw_lds_wait() {
#if defined(STRATA_GDN_WMMA)
    __asm__ volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
#endif
}
// A barrier over LDS only.  __syncthreads() is a workgroup fence over all memory, which on gfx11 also waits for every
// global load in flight: the scan's loads of the next chunk would have to land before each barrier.
__device__ __forceinline__ void gw_lds_barrier() {
#if defined(STRATA_GDN_WMMA)
    __asm__ volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
#else
    __syncthreads();   // the gfx11-only instruction must not reach a gfx12 device pass
#endif
}

// A block per (key head, chunk) - the grid's x the key head, so the blocks in flight read the same token rows (blocks
// that walked the key heads' slices of far-apart rows took 14 ms against 2.2 ms for 16K tokens on gfx1151) - and a wave per value head of the key head.
// T then P, FP16 row-major (1 KB), at tp[(chunk * HV + value head) * 512].
__global__ void __launch_bounds__(32 * GW_VPK) gdn_wmma_prep_kernel(const float* __restrict__ h, const float* __restrict__ gate,
                                                                 const float* __restrict__ beta, _Float16* __restrict__ tp,
                                                                 int64_t T) {
    __shared__ float sa[GW_VPK][GW_CK * GW_CK], sg[GW_VPK][GW_CK], sb[GW_VPK][GW_CK];
    const int qh = blockIdx.x, ch = blockIdx.y, w = threadIdx.x >> 5, l = threadIdx.x & 31, c = l & 15, hi = l >> 4;
    const int vh = qh + w * HK;
    const int64_t t0 = (int64_t) ch * GW_CK;
    gw_f8 kk = {}, qk = {};   // k_t.k_i and q_t.k_i (lane: column i = c, rows t = 2v + hi)
    {
        const bool ok = t0 + c < T;   // past the end: zero rows
        const float* ht = h + (ok ? t0 + c : 0) * C;
#pragma unroll
        for (int j = 0; j < S / 16; ++j) {
            gw_h16 ka, qa;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const gw_f4 k4 = *reinterpret_cast<const gw_f4*>(ht + HK * S + qh * S + 16 * j + 4 * i);
                const gw_f4 q4 = *reinterpret_cast<const gw_f4*>(ht + qh * S + 16 * j + 4 * i);
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    ka[4 * i + e] = (_Float16) (ok ? k4[e] : 0.0f);
                    qa[4 * i + e] = (_Float16) (ok ? q4[e] : 0.0f);
                }
            }
            kk = gw_mma(ka, ka, kk);   // B = K^T: lane i holds column i of K^T, row i of K - the A operand itself
            qk = gw_mma(qa, ka, qk);
        }
    }
    if (l < GW_CK) {   // past the end: gate 0, beta 0
        const bool ok = t0 + l < T;
        float g = ok ? gate[(t0 + l) * HV + vh] : 0.0f;
#pragma unroll
        for (int o = 1; o < GW_CK; o <<= 1) {
            const float u = __shfl_up(g, o, GW_CK);
            if (l >= o) g += u;
        }
        sg[w][l] = g;
        sb[w][l] = ok ? beta[(t0 + l) * HV + vh] : 0.0f;
    }
    gw_lds_wait();   // the wave's own LDS writes, read across its lanes
    _Float16* out = tp + ((int64_t) ch * HV + vh) * (2 * GW_CK * GW_CK);
#pragma unroll
    for (int v = 0; v < 8; ++v) {
        const int t = 2 * v + hi;
        sa[w][t * GW_CK + c] = c < t ? sb[w][t] * __expf(sg[w][t] - sg[w][c]) * kk[v] : 0.0f;
        out[GW_CK * GW_CK + t * GW_CK + c] = (_Float16) (c <= t ? __expf(sg[w][t] - sg[w][c]) * qk[v] : 0.0f);
    }
    gw_lds_wait();
    if (l < GW_CK) {   // lane c: column c of T = (I + A)^-1 by forward substitution
        float tc[GW_CK];
#pragma unroll
        for (int t = 0; t < GW_CK; ++t) {
            float v = t == c ? 1.0f : 0.0f;
#pragma unroll
            for (int k = 0; k < t; ++k) v = fmaf(-sa[w][t * GW_CK + k], tc[k], v);
            tc[t] = v;
            out[t * GW_CK + c] = (_Float16) v;
        }
    }
}

// A thread's slice of a chunk in the scan (token threadIdx / 16, columns (threadIdx % 16) * 8 .. + 7): k, q and v,
// loaded a chunk ahead, and one word of the chunk's T and P; lanes 0..15 of wave 0 also gate and beta of token l.
// Rows past the end read the last row (finite: their gate and beta become 0 at staging, which keeps them out of the
// state, of the real rows' products and of the output) - no select on the loaded values, which would wait for them.
struct GwChunk {
    gw_f4 k0, k1, q0, q1, v0, v1;
    float g, b;
    unsigned tp;
};
__device__ __forceinline__ void gw_load(GwChunk& in, const float* __restrict__ h, const float* __restrict__ gate,
                                        const float* __restrict__ beta, const unsigned* __restrict__ tp, int64_t t0,
                                        int64_t T, int vh, int qh) {
    const int t = threadIdx.x >> 4, r = (threadIdx.x & 15) * 8;
    const float* ht = h + std::min<int64_t>(t0 + t, T - 1) * C;
    in.tp = tp[((t0 / GW_CK) * HV + vh) * (GW_CK * GW_CK) + threadIdx.x];
    in.k0 = *reinterpret_cast<const gw_f4*>(ht + HK * S + qh * S + r);
    in.k1 = *reinterpret_cast<const gw_f4*>(ht + HK * S + qh * S + r + 4);
    in.q0 = *reinterpret_cast<const gw_f4*>(ht + qh * S + r);
    in.q1 = *reinterpret_cast<const gw_f4*>(ht + qh * S + r + 4);
    in.v0 = *reinterpret_cast<const gw_f4*>(ht + 2 * HK * S + vh * S + r);
    in.v1 = *reinterpret_cast<const gw_f4*>(ht + 2 * HK * S + vh * S + r + 4);
    if (threadIdx.x < GW_CK) {
        const int64_t tl = std::min<int64_t>(t0 + threadIdx.x, T - 1);
        in.g = gate[tl * HV + vh];
        in.b = beta[tl * HV + vh];
    }
}
// Brings a later chunk's lines (this block's k, q, v and z rows: 256 lines of 128 bytes, one a thread) into the cache
// with a load whose result is not used, so the real loads of that chunk hit the cache.  An ordinary load: the compiler
// tracks it, and the result is consumed (by an empty asm) one chunk later, after the store of the previous chunk's output
// rows, where the wait for the loads issued before that point also covers it.
__device__ __forceinline__ unsigned gw_touch(const float* __restrict__ h, const float* __restrict__ z, int64_t t0,
                                             int64_t T, int vh, int qh) {
    const int t = threadIdx.x >> 4, part = threadIdx.x & 15, kind = part >> 2;
    if (t0 + t >= T) return 0u;
    const float* p = kind == 0 ? h + (t0 + t) * C + HK * S + qh * S
                   : kind == 1 ? h + (t0 + t) * C + qh * S
                   : kind == 2 ? h + (t0 + t) * C + 2 * HK * S + vh * S
                               : z + (t0 + t) * HV * S + vh * S;
    return __float_as_uint(p[32 * (part & 3)]);
}
// Per chunk: stage it (k / q FP16, k also transposed, v, the gate's running sum, beta, T and P); barrier (1); store
// the previous chunk's output rows (the z gate on its normed output, 16 bytes a thread); X = K S0, QS = Q S0; Y, D,
// o and the wave's sums of o^2; the state update; barrier (2); the norm.  LDS is single-buffered: an array written in
// the staging of chunk c + 1 or after its barrier (2) was last read before that wave reached barrier (1) of c + 1.
__global__ void __launch_bounds__(GW_NW * 32) gdn_wmma_scan_kernel(float* __restrict__ state, const float* __restrict__ h,
                                                                   const float* __restrict__ gate, const float* __restrict__ beta,
                                                                   const float* __restrict__ z, const float* __restrict__ gamma,
                                                                   const unsigned* __restrict__ tp, float eps,
                                                                   uint16_t* __restrict__ y16, int64_t T, int64_t ld16) {
    __shared__ __attribute__((aligned(16))) _Float16 sk[GW_CK * GW_KP], sq[GW_CK * GW_KP], skt[S * GW_CK],
        stp[2 * GW_CK * GW_CK];
    __shared__ __attribute__((aligned(16))) float sv[GW_CK * S], so[GW_CK * S], sn[GW_CK * GW_NW];
    __shared__ float sg[GW_CK], sb[GW_CK], sgam[S];
    const _Float16 *st_ = stp, *sp_ = stp + GW_CK * GW_CK;   // T, P
    const int vh = blockIdx.x, qh = vh % HK, w = threadIdx.x >> 5, l = threadIdx.x & 31, c = l & 15, hi = l >> 4;
    const int col = 16 * w + c;                                       // this lane's column in the products
    const int st = threadIdx.x >> 4, sr = (threadIdx.x & 15) * 8;    // this thread's staging slice
    const size_t rs = (size_t) HV * S;
    const GwSel ps = gw_sel(hi);
    gw_f8 s[S / 16];   // the state: rows 16j + 2v + hi, column col
#pragma unroll
    for (int j = 0; j < S / 16; ++j)
#pragma unroll
        for (int v = 0; v < 8; ++v) s[j][v] = state[(size_t) (16 * j + 2 * v + hi) * rs + (size_t) vh * S + col];
    if (threadIdx.x < S) sgam[threadIdx.x] = gamma[threadIdx.x];
    const float out_scale = rsqrtf((float) S);
    GwChunk cur;
    gw_load(cur, h, gate, beta, tp, 0, T, vh, qh);
    unsigned touched = 0;
    gw_f4 z0 = {}, z1 = {};   // the z slice of the chunk whose output rows are stored next
    auto store_rows = [&](int64_t c0) {   // the output rows of the chunk at c0 (its norm in so): z gate, FP16
        if (c0 + st >= T) return;
        const float* o = &so[st * S + sr];
        gw_h8 r;
#pragma unroll
        for (int i = 0; i < 8; ++i) r[i] = (_Float16) (o[i] * sigm(i < 4 ? z0[i] : z1[i - 4]));
        *reinterpret_cast<uint4*>(y16 + (c0 + st) * ld16 + vh * S + sr) = __builtin_bit_cast(uint4, r);
    };
    for (int64_t t0 = 0; t0 < T; t0 += GW_CK) {
        {   // stage this chunk
            gw_h8 kh, qq;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                kh[i] = (_Float16) (i < 4 ? cur.k0[i] : cur.k1[i - 4]);
                qq[i] = (_Float16) (i < 4 ? cur.q0[i] : cur.q1[i - 4]);
                skt[(sr + i) * GW_CK + st] = kh[i];
            }
            *reinterpret_cast<uint4*>(&sk[st * GW_KP + sr]) = __builtin_bit_cast(uint4, kh);
            *reinterpret_cast<uint4*>(&sq[st * GW_KP + sr]) = __builtin_bit_cast(uint4, qq);
            *reinterpret_cast<gw_f4*>(&sv[st * S + sr]) = cur.v0;
            *reinterpret_cast<gw_f4*>(&sv[st * S + sr + 4]) = cur.v1;
            reinterpret_cast<unsigned*>(stp)[threadIdx.x] = cur.tp;
            if (threadIdx.x < GW_CK) {   // past the end: gate 0, beta 0
                const bool ok = t0 + l < T;
                float g = ok ? cur.g : 0.0f;
#pragma unroll
                for (int o = 1; o < GW_CK; o <<= 1) {
                    const float u = __shfl_up(g, o, GW_CK);
                    if (l >= o) g += u;
                }
                sg[l] = g;
                sb[l] = ok ? cur.b : 0.0f;
            }
        }
        if (t0 + GW_CK < T) gw_load(cur, h, gate, beta, tp, t0 + GW_CK, T, vh, qh);   // lands during this chunk
        const unsigned touch_now = gw_touch(h, z, t0 + GW_AHEAD * GW_CK, T, vh, qh);
        gw_lds_barrier();   // (1) this chunk staged; the previous chunk's norm in so
        if (t0 > 0) store_rows(t0 - GW_CK);
        __asm__ volatile("" ::"v"(touched));   // the previous touch, consumed here
        touched = touch_now;
        {   // this chunk's z slice, for its output rows after barrier (1) of the next chunk
            const int64_t tz = std::min<int64_t>(t0 + st, T - 1);
            z0 = *reinterpret_cast<const gw_f4*>(z + tz * HV * S + vh * S + sr);
            z1 = *reinterpret_cast<const gw_f4*>(z + tz * HV * S + vh * S + sr + 4);
        }
        gw_f8 x = {}, qs = {};   // K S0 and Q S0, this wave's columns
#pragma unroll
        for (int j = 0; j < S / 16; ++j) {
            const gw_h16 b = gw_acc_to_b(s[j], ps);
            x = gw_mma(gw_ld(sk + c * GW_KP + 16 * j), b, x);
            qs = gw_mma(gw_ld(sq + c * GW_KP + 16 * j), b, qs);
        }
        gw_f8 y;
#pragma unroll
        for (int v = 0; v < 8; ++v) {
            const int t = 2 * v + hi;
            y[v] = sb[t] * (sv[t * S + col] - __expf(sg[t]) * x[v]);
        }
        const gw_f8 d = gw_mma(gw_ld(st_ + c * GW_CK), gw_acc_to_b(y, ps), gw_f8{});
        gw_f8 o;
#pragma unroll
        for (int v = 0; v < 8; ++v) o[v] = __expf(sg[2 * v + hi]) * qs[v];
        o = gw_mma(gw_ld(sp_ + c * GW_CK), gw_acc_to_b(d, ps), o);
#pragma unroll
        for (int v = 0; v < 8; ++v) {   // the wave's 16 columns of o^2 per token, then the 8 waves' through LDS
            o[v] *= out_scale;
            float p = o[v] * o[v];
#pragma unroll
            for (int m = 1; m < 16; m <<= 1) p += __shfl_xor(p, m);
            if (c == 0) sn[(2 * v + hi) * GW_NW + w] = p;
        }
        const float gl = sg[GW_CK - 1];
        gw_f8 dd;
#pragma unroll
        for (int v = 0; v < 8; ++v) dd[v] = __expf(gl - sg[2 * v + hi]) * d[v];
        const gw_h16 db = gw_acc_to_b(dd, ps);
        const float eg = __expf(gl);
#pragma unroll
        for (int j = 0; j < S / 16; ++j) s[j] = gw_mma(gw_ld(skt + (16 * j + c) * GW_CK), db, s[j] * eg);
        gw_lds_barrier();   // (2) the sums of o^2
        const float g_col = sgam[col];
#pragma unroll
        for (int v = 0; v < 8; ++v) {
            const int t = 2 * v + hi;
            const gw_f4 n0 = *reinterpret_cast<const gw_f4*>(&sn[t * GW_NW]), n1 = *reinterpret_cast<const gw_f4*>(&sn[t * GW_NW + 4]);
            const float ss = n0[0] + n0[1] + n0[2] + n0[3] + n1[0] + n1[1] + n1[2] + n1[3];
            so[t * S + col] = o[v] * rsqrtf(ss * (1.0f / S) + eps) * g_col;
        }
    }
    __asm__ volatile("" ::"v"(touched));
    gw_lds_barrier();
    store_rows((T - 1) / GW_CK * GW_CK);
    __asm__ volatile("" : "+s"(state));   // the state's addresses recomputed here, not kept (spilled) since the start
#pragma unroll
    for (int j = 0; j < S / 16; ++j)
#pragma unroll
        for (int v = 0; v < 8; ++v) state[(size_t) (16 * j + 2 * v + hi) * rs + (size_t) vh * S + col] = s[j][v];
}
#include "gdn_wmma12.inc"
// The opt-in chunked recurrence on gfx11 and gfx12 (STRATA_GDN_CHUNKED=1): false (nothing launched) on another part.  y, the
// FP32 scratch of the other kernels (T x 6144 floats), holds T and P (1 KB per chunk and value head: T x 3 KB).
bool gdn_rec_wmma(float* state, const float* h, const float* gate, const float* beta, const float* z, const float* gamma,
                  float eps, float* y, uint16_t* y16, int64_t T, cudaStream_t s, int64_t ld16) {
    if (T < kGdnWmmaMin || ld16 % 8 != 0) return false;   // the rows are stored 16 bytes at a time
    // A layer-split worker can change devices: a process-wide answer for the first card can launch a trapping
    // gfx11 kernel on a later gfx12 card.  Cache only the current thread's last device, as properties are not cheap.
    static thread_local int last_device = -1;
    static thread_local bool gfx11 = false, gfx12 = false;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return false;
    if (dev != last_device) {
        cudaDeviceProp p{};
        if (cudaGetDeviceProperties(&p, dev) != cudaSuccess) return false;
        gfx11 = strata::kernels::gfx_arch_is_gfx11_wmma(p.gcnArchName);
        gfx12 = strata::kernels::gfx_arch_is_gfx12_wmma(p.gcnArchName);
        last_device = dev;
    }
    if (!gfx11 && !gfx12) return false;
    if (gfx12 && T < kGdnW12MinT) return false;
    const bool halo_chunked = gfx11 && strata::core::halo_q4_fast();
    if (gdn_chunked_env() < 0 && !(gfx12 && gdn_chunked_auto(T)) && !halo_chunked) return false;   // unset: gfx12 long chunks, or Strix Halo STRATA_HALO_Q4=1 fast mode
    const int64_t nch = (T + GW_CK - 1) / GW_CK;
    _Float16* tp = reinterpret_cast<_Float16*>(y);
    if (gfx12) {
        gdn_w12_prep_kernel<false><<<dim3(HK, (unsigned) nch), 32 * GW_VPK, 0, s>>>(h, nullptr, gate, beta, tp, T);
        static const bool lb = [] { const char* v = std::getenv("STRATA_GDN_W12_LB"); return v == nullptr || std::atoi(v) != 0; }();
        if (lb)
            gdn_w12_scan_kernel<true, false><<<HV, GW_NW * 32, 0, s>>>(state, h, nullptr, gate, beta, z, gamma,
                                                                       reinterpret_cast<const unsigned*>(tp), eps, y16, T, ld16);
        else
            gdn_w12_scan_kernel<false, false><<<HV, GW_NW * 32, 0, s>>>(state, h, nullptr, gate, beta, z, gamma,
                                                                        reinterpret_cast<const unsigned*>(tp), eps, y16, T, ld16);
        return true;
    }
    gdn_wmma_prep_kernel<<<dim3(HK, (unsigned) nch), 32 * GW_VPK, 0, s>>>(h, gate, beta, tp, T);
    gdn_wmma_scan_kernel<<<HV, GW_NW * 32, 0, s>>>(state, h, gate, beta, z, gamma, reinterpret_cast<const unsigned*>(tp),
                                                   eps, y16, T, ld16);
    return true;
}
// STRATA_GDN_CHUNKED=1 on gfx12 with the conv folded in (gdn_wmma12f.inc; STRATA_GDN_FUSE=0 keeps conv and recurrence apart):
// the work of gdn_conv + gdn_recurrence in three launches, no h buffer.  False (nothing launched) when the chunked path or
// the fusion is off, the device is not gfx12, or the call is short / unaligned: the caller then runs the two entry points.
bool gdn_fused_impl(float* history, const float* qkv, const float* conv_w, float* hbuf, float* state, const float* gate,
                    const float* beta, const float* z, const float* gamma, float eps, float l2eps, float* y, uint16_t* y16,
                    int64_t T, void* stream, int64_t ld16, bool* out_bf16, int64_t qkv_ld = 0, int64_t z_ld = 0, bool qkv_bf16 = false, bool z_bf16 = false) {
    static const bool on = [] {
        const char* f = std::getenv("STRATA_GDN_FUSE");
        return gdn_chunked_env() != 0 && (f == nullptr || std::atoi(f) != 0);   // (unset: the length gate below, gfx12 only)
    }();
    if (!on || T < kGdnWmmaMin) return false;
    if (ld16 <= 0) ld16 = (int64_t) HV * S;
    if (ld16 % 8 != 0) return false;
    static thread_local int last_device = -1;
    static thread_local bool gfx12 = false;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return false;
    if (dev != last_device) {
        cudaDeviceProp p{};
        if (cudaGetDeviceProperties(&p, dev) != cudaSuccess) return false;
        gfx12 = strata::kernels::gfx_arch_is_gfx12_wmma(p.gcnArchName);
        last_device = dev;
    }
    if (!gfx12 || T < kGdnW12MinT) return false;
    if (gdn_chunked_env() < 0 && !gdn_chunked_auto(T)) return false;   // unset: long chunks only
    cudaStream_t s = (cudaStream_t) stream;
    const int64_t nch = (T + GW_CK - 1) / GW_CK;
    _Float16* tp = reinterpret_cast<_Float16*>(y);
    _Float16* h16 = reinterpret_cast<_Float16*>(hbuf);   // the FP32 h buffer holds the FP16 one
    static const bool r97_gdn_conv = strata::core::r9700_pf_sub("STRATA_R9700_Q4_PF_GDN_CONV", false);
    static const bool r97_gdn_prep = strata::core::r9700_pf_sub("STRATA_R9700_Q4_PF_GDN_PREP", false);
    const int64_t eff_qkv_ld = qkv_ld > 0 ? qkv_ld : (int64_t) C;
    const int64_t eff_z_ld = z_ld > 0 ? z_ld : (int64_t) (HV * S);
    if (qkv_bf16) {
        gdn_conv_l2_h16_r9700_kernel<true><<<dim3(C / 512, (unsigned) ((T + CONV_TILE - 1) / CONV_TILE)), 128, 0, s>>>(history, qkv, conv_w, h16, T, l2eps, eff_qkv_ld);
        gdn_conv_hist_bf16_kernel<<<C / 128, 128, 0, s>>>(history, reinterpret_cast<const uint16_t*>(qkv), T, eff_qkv_ld);
    } else {
        if (strata::core::r9700_pf_fast(dev) && r97_gdn_conv && (C % 512) == 0) {
            gdn_conv_l2_h16_r9700_kernel<false><<<dim3(C / 512, (unsigned) ((T + CONV_TILE - 1) / CONV_TILE)), 128, 0, s>>>(history, qkv, conv_w, h16, T, l2eps, eff_qkv_ld);
        } else {
            gdn_conv_l2_h16_kernel<<<dim3(C / 128, (unsigned) ((T + CONV_TILE - 1) / CONV_TILE)), 128, 0, s>>>(history, qkv, conv_w, h16, T, l2eps, eff_qkv_ld);
        }
        gdn_conv_hist_kernel<<<C / 128, 128, 0, s>>>(history, qkv, T, eff_qkv_ld);
    }
    if (strata::core::r9700_pf_active(dev) && r97_gdn_prep) {
        gdn_w12_prep_r9700_kernel<true><<<dim3(HK, (unsigned) ((nch + 3) / 4)), 128, 0, s>>>(nullptr, h16, gate, beta, tp, T);
    } else {
        gdn_w12_prep_kernel<true><<<dim3(HK, (unsigned) nch), 32 * GW_VPK, 0, s>>>(nullptr, h16, gate, beta, tp, T);
    }
    static const bool lb = [] { const char* v = std::getenv("STRATA_GDN_W12_LB"); return v == nullptr || std::atoi(v) != 0; }();
    static const int r97_split = [] {
        const char* v = std::getenv("STRATA_R9700_Q4_PF_GDN_SPLIT");
        if (v != nullptr && v[0] != '\0') return std::atoi(v);
        return 2;
    }();
    if (strata::core::r9700_pf_fast(dev) && (r97_split == 2 || r97_split == 4)) {
        if (r97_split == 4) {
            if (lb) gdn_w12_scan_split_r9700_kernel<4, true><<<dim3(HV, 4), (GW_NW / 4) * 32, 0, s>>>(state, h16, gate, beta, reinterpret_cast<const unsigned*>(tp), y16, T, ld16);
            else    gdn_w12_scan_split_r9700_kernel<4, false><<<dim3(HV, 4), (GW_NW / 4) * 32, 0, s>>>(state, h16, gate, beta, reinterpret_cast<const unsigned*>(tp), y16, T, ld16);
        } else {
            if (lb) gdn_w12_scan_split_r9700_kernel<2, true><<<dim3(HV, 2), (GW_NW / 2) * 32, 0, s>>>(state, h16, gate, beta, reinterpret_cast<const unsigned*>(tp), y16, T, ld16);
            else    gdn_w12_scan_split_r9700_kernel<2, false><<<dim3(HV, 2), (GW_NW / 2) * 32, 0, s>>>(state, h16, gate, beta, reinterpret_cast<const unsigned*>(tp), y16, T, ld16);
        }
        static const bool r97_y_bf16 = strata::core::r9700_pf_sub("STRATA_R9700_Q4_PF_W16_BF16", false);
        const bool do_bf16 = (out_bf16 != nullptr) && (ld16 == (int64_t) HV * S) && r97_y_bf16;
        if (do_bf16) {
            if (z_bf16) gdn_out_norm_warp4_h16_inplace_r9700_kernel<true, true><<<dim3(HV / 8, (unsigned) T), 256, 0, s>>>(z, gamma, eps, y16, ld16, eff_z_ld);
            else        gdn_out_norm_warp4_h16_inplace_r9700_kernel<true, false><<<dim3(HV / 8, (unsigned) T), 256, 0, s>>>(z, gamma, eps, y16, ld16, eff_z_ld);
            *out_bf16 = true;
        } else {
            if (z_bf16) gdn_out_norm_warp4_h16_inplace_r9700_kernel<false, true><<<dim3(HV / 8, (unsigned) T), 256, 0, s>>>(z, gamma, eps, y16, ld16, eff_z_ld);
            else        gdn_out_norm_warp4_h16_inplace_r9700_kernel<false, false><<<dim3(HV / 8, (unsigned) T), 256, 0, s>>>(z, gamma, eps, y16, ld16, eff_z_ld);
        }
    } else if (lb)
        gdn_w12_scan_kernel<true, true><<<HV, GW_NW * 32, 0, s>>>(state, nullptr, h16, gate, beta, z, gamma,
                                                                  reinterpret_cast<const unsigned*>(tp), eps, y16, T, ld16);
    else
        gdn_w12_scan_kernel<false, true><<<HV, GW_NW * 32, 0, s>>>(state, nullptr, h16, gate, beta, z, gamma,
                                                                   reinterpret_cast<const unsigned*>(tp), eps, y16, T, ld16);
    check("gdn_conv_recurrence_fused");
    return true;
}
#endif   // __HIPCC__
__global__ void __launch_bounds__(S) gdn_out_norm_kernel(const float* __restrict__ z, const float* __restrict__ gamma,
                                                         float eps, float* __restrict__ y, uint16_t* __restrict__ y16,
                                                         int64_t ld16) {
    __shared__ float wsum[4];
    const int64_t t = blockIdx.x;
    const int head = blockIdx.y, col = threadIdx.x;
    const size_t at = (size_t) t * HV * S + (size_t) head * S + col;
    const float oc = y[at];
    float sp = warp_sum(oc * oc);
    if ((col & 31) == 0) wsum[col >> 5] = sp;
    __syncthreads();
    const float ss = wsum[0] + wsum[1] + wsum[2] + wsum[3];
    const float v = oc * rsqrtf(ss / (float) S + eps) * gamma[col] * sigm(z[t * HV * S + head * S + col]);
    y16[(size_t) t * ld16 + (size_t) head * S + col] = hf(v);   // (the FP32 normalized value is not stored: nothing reads it)
}
#if !defined(__HIPCC__)
// 1 warp per (token, head) row, 4 warps (4 consecutive heads) per 128-thread block: zero __syncthreads(), zero SMEM,
// 4x fewer blocks, 4x ILP, identical 32-lane warp_sum quarters + left-to-right sum order (bitwise parity with gdn_out_norm_kernel).
__global__ void __launch_bounds__(S) gdn_out_norm_warp4_kernel(const float* __restrict__ z, const float* __restrict__ gamma,
                                                               float eps, const float* __restrict__ y,
                                                               uint16_t* __restrict__ y16, int64_t ld16) {
    static_assert(S == 128 && (HV % 4) == 0, "gdn_out_norm_warp4_kernel: S=128 and HV%4==0");
    const int64_t t = blockIdx.x;
    const int head = (int) blockIdx.y * 4 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const size_t base = (size_t) t * HV * S + (size_t) head * S + lane;
    const float o0 = __ldg(&y[base]);
    const float o1 = __ldg(&y[base + 32]);
    const float o2 = __ldg(&y[base + 64]);
    const float o3 = __ldg(&y[base + 96]);
    const float z0 = __ldg(&z[base]);
    const float z1 = __ldg(&z[base + 32]);
    const float z2 = __ldg(&z[base + 64]);
    const float z3 = __ldg(&z[base + 96]);
    const float sp0 = warp_sum(o0 * o0);
    const float sp1 = warp_sum(o1 * o1);
    const float sp2 = warp_sum(o2 * o2);
    const float sp3 = warp_sum(o3 * o3);
    const float ss = sp0 + sp1 + sp2 + sp3;
    const float rn = rsqrtf(ss / (float) S + eps);
    const size_t o16 = (size_t) t * ld16 + (size_t) head * S + lane;
    y16[o16]      = hf(o0 * rn * __ldg(&gamma[lane])      * sigm(z0));
    y16[o16 + 32] = hf(o1 * rn * __ldg(&gamma[lane + 32]) * sigm(z1));
    y16[o16 + 64] = hf(o2 * rn * __ldg(&gamma[lane + 64]) * sigm(z2));
    y16[o16 + 96] = hf(o3 * rn * __ldg(&gamma[lane + 96]) * sigm(z3));
}
static bool gdn_norm_warp_ok() {
    static const int env = [] {
        const char* v = std::getenv("STRATA_GDN_NORM_WARP");
        return (v == nullptr || v[0] == '\0') ? -1 : (v[0] != '0' ? 1 : 0);
    }();
    if (env >= 0) return env != 0;
    static int cc_of_dev[64] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); return false; }
    if (cc_of_dev[dev] == 0) {
        int mj = 0, mn = 0;
        if (cudaDeviceGetAttribute(&mj, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
            cudaDeviceGetAttribute(&mn, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess) {
            cudaGetLastError();
            cc_of_dev[dev] = -1;
        } else {
            cc_of_dev[dev] = strata::cc_of(mj, mn);
        }
    }
    return cc_of_dev[dev] == 120 && strata::nv8211_device(dev);
}
#endif

// ---------------------------------------------------------------- MoE
template <int REG>
__global__ void route_kernel(const float* __restrict__ logits, int32_t* __restrict__ ids, float* __restrict__ wout,
                             int64_t T, int64_t ld = REG * 32) {
    const int64_t t = (int64_t) blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (t >= T) return;
    const int lane = threadIdx.x & 31;
    const float* lg = logits + t * ld;
    float v[REG];
#pragma unroll
    for (int i = 0; i < REG; ++i) v[i] = lg[lane + i * 32];
    float mx = -INFINITY;
#pragma unroll
    for (int i = 0; i < REG; ++i) mx = fmaxf(mx, v[i]);
    mx = warp_max(mx);
    float sum = 0.0f;
#pragma unroll
    for (int i = 0; i < REG; ++i) { v[i] = expf(v[i] - mx); sum += v[i]; }
    const float rcp = 1.0f / warp_sum(sum);
#pragma unroll
    for (int i = 0; i < REG; ++i) { v[i] *= rcp; if (isnan(v[i])) v[i] = -FLT_MAX; }
    float selected = 0.0f, selected_sum = 0.0f;
    int sel_id = 0;
#pragma unroll
    for (int rank = 0; rank < KU; ++rank) {
        float best = v[0];
        int ex = lane;
#pragma unroll
        for (int i = 1; i < REG; ++i) if (v[i] > best) { best = v[i]; ex = lane + i * 32; }
#pragma unroll
        for (int m = 16; m; m >>= 1) {
            const float ob = __shfl_xor_sync(0xffffffffu, best, m);
            const int oi = __shfl_xor_sync(0xffffffffu, ex, m);
            if (ob > best || (ob == best && oi < ex)) { best = ob; ex = oi; }
        }
        if ((ex & 31) == lane) {
            // Constant-index unrolled select keeps v[REG] 100% in registers (dynamic v[ex/32] forced local-memory spill)
            const int idx = ex >> 5;
#pragma unroll
            for (int i = 0; i < REG; ++i) if (i == idx) v[i] = -INFINITY;
            selected_sum += best;
        }
        if (rank == lane) { selected = best; sel_id = ex; }
    }
    selected_sum = fmaxf(warp_sum(selected_sum), 6.103515625e-5f);
    if (lane < KU) {
        ids[t * KU + lane] = sel_id;
        wout[t * KU + lane] = selected / selected_sum;
    }
}
// Strata blob: gate/up codes [2 F][E / 4 B], down codes [E][F / 4 B], gate/up scales [2 F][E / 64] f16, down scales [E][F / 64] f16
// (E = N, F = FFC: the compiled geometry's; Flash-Next 2560 and 640: [1280][640 B], [2560][160 B], [1280][40], [2560][10])
constexpr int BLOB_GU_ROWS = 2 * (int) FFC, BLOB_ROW_GU = N / 4, BLOB_ROW_D = (int) FFC / 4, BLOB_SC_GU = N / 64, BLOB_SC_D = (int) FFC / 64;
static_assert(N % 64 == 0 && FFC % 64 == 0, "the Strata Q2 blob holds whole 64-weight blocks");
template <bool HALF>
__global__ void blob_dequant_kernel(const uint8_t* __restrict__ blob, uint16_t* __restrict__ gu16,
                                    uint16_t* __restrict__ d16) {
    constexpr size_t O_D_CODES = (size_t) BLOB_GU_ROWS * BLOB_ROW_GU, O_GU_SC = O_D_CODES + (size_t) N * BLOB_ROW_D,
                     O_D_SC = O_GU_SC + (size_t) BLOB_GU_ROWS * BLOB_SC_GU * 2;
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;   // one thread per 4 weights (one code byte)
    const int64_t n_gu = (int64_t) BLOB_GU_ROWS * BLOB_ROW_GU, n_d = (int64_t) N * BLOB_ROW_D;
    if (i < n_gu) {
        const int64_t row = i / BLOB_ROW_GU, byte = i % BLOB_ROW_GU;
        const uint8_t c = blob[row * BLOB_ROW_GU + byte];
        const uint8_t* sp = blob + O_GU_SC + (size_t) (row * BLOB_SC_GU + (byte * 4) / 64) * 2;
        const float d = __half2float(__ushort_as_half((uint16_t) (sp[0] | (sp[1] << 8))));
        uint16_t* o = gu16 + row * N + byte * 4;
#pragma unroll
        for (int k = 0; k < 4; ++k) { const float v = (float) (((c >> (2 * k)) & 3) - 1) * d; o[k] = HALF ? hf(v) : bf(v); }
    } else if (i < n_gu + n_d) {
        const int64_t j = i - n_gu, row = j / BLOB_ROW_D, byte = j % BLOB_ROW_D;
        const uint8_t c = blob[O_D_CODES + row * BLOB_ROW_D + byte];
        const uint8_t* sp = blob + O_D_SC + (size_t) (row * BLOB_SC_D + (byte * 4) / 64) * 2;
        const float d = __half2float(__ushort_as_half((uint16_t) (sp[0] | (sp[1] << 8))));
        uint16_t* o = d16 + row * FFC + byte * 4;
#pragma unroll
        for (int k = 0; k < 4; ++k) { const float v = (float) (((c >> (2 * k)) & 3) - 1) * d; o[k] = HALF ? hf(v) : bf(v); }
    }
}
__global__ void swiglu_il_kernel(const float* __restrict__ gu, uint16_t* __restrict__ h16, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n * FFC) return;
    const int64_t r = i / FFC, k = i % FFC;
    const float g = gu[r * (2 * FFC) + 2 * k], u = gu[r * (2 * FFC) + 2 * k + 1];
    h16[i] = hf_sat(g / (1.0f + __expf(-g)) * u);
}
// The Volta prompt experts (gemm_iq_f16_grouped): SwiGLU of the gate/up product's rows (gate 0..n_ff, up n_ff..2 n_ff,
// or interleaved) to the FP16 input of the down product, saturated as swiglu_il_kernel
__global__ void swiglu_split_f16_kernel(const float* __restrict__ gu, uint16_t* __restrict__ h16, int64_t rows, int n_ff,
                                        bool interleaved) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows * n_ff) return;
    const int64_t r = i / n_ff, k = i % n_ff;
    const float* row = gu + r * 2 * n_ff;
    const float g = interleaved ? row[2 * k] : row[k], u = interleaved ? row[2 * k + 1] : row[n_ff + k];
    h16[i] = hf_sat(g / (1.0f + __expf(-g)) * u);
}
__global__ void swiglu_pair_kernel(const float* __restrict__ g, const float* __restrict__ u, uint16_t* __restrict__ h16,
                                   int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n * FFC) return;
    const float a = g[i];
    h16[i] = hf_sat(a / (1.0f + __expf(-a)) * u[i]);
}
template <bool OUT_BF16 = false>
__global__ void swiglu_pair4_interleaved_kernel(const float4* __restrict__ gu, uint2* __restrict__ h16, int64_t n,
                                                int64_t ld4, int64_t off4, float* __restrict__ sg_out, int64_t sg_col) {
    constexpr int64_t F4 = FFC / 4;
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n * F4) return;
    const int64_t r = i / F4, c = i - r * F4;
    const float4 gv = gu[r * ld4 + off4 + c];
    const float4 uv = gu[r * ld4 + off4 + F4 + c];
    float v0, v1, v2, v3;
    if constexpr (OUT_BF16) {
        v0 = __fdividef(gv.x * uv.x, 1.0f + __expf(-gv.x));
        v1 = __fdividef(gv.y * uv.y, 1.0f + __expf(-gv.y));
        v2 = __fdividef(gv.z * uv.z, 1.0f + __expf(-gv.z));
        v3 = __fdividef(gv.w * uv.w, 1.0f + __expf(-gv.w));
        const uint16_t o0 = bf(v0), o1 = bf(v1), o2 = bf(v2), o3 = bf(v3);
        h16[i] = make_uint2((uint32_t) o0 | ((uint32_t) o1 << 16), (uint32_t) o2 | ((uint32_t) o3 << 16));
    } else {
        v0 = gv.x / (1.0f + __expf(-gv.x)) * uv.x;
        v1 = gv.y / (1.0f + __expf(-gv.y)) * uv.y;
        v2 = gv.z / (1.0f + __expf(-gv.z)) * uv.z;
        v3 = gv.w / (1.0f + __expf(-gv.w)) * uv.w;
        const uint16_t o0 = hf_sat(v0), o1 = hf_sat(v1), o2 = hf_sat(v2), o3 = hf_sat(v3);
        h16[i] = make_uint2((uint32_t) o0 | ((uint32_t) o1 << 16), (uint32_t) o2 | ((uint32_t) o3 << 16));
    }
    if (sg_out != nullptr && c == 0) {
        const float* gf = reinterpret_cast<const float*>(gu);
        sg_out[r] = gf[r * (ld4 * 4) + sg_col];
    }
}
template <bool OUT_BF16 = false>
__global__ void swiglu_pair4_kernel(const float4* __restrict__ g, const float4* __restrict__ u,
                                    uint2* __restrict__ h16, int64_t n4) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n4) return;
    const float4 gv = g[i], uv = u[i];
    const float v0 = gv.x / (1.0f + __expf(-gv.x)) * uv.x;
    const float v1 = gv.y / (1.0f + __expf(-gv.y)) * uv.y;
    const float v2 = gv.z / (1.0f + __expf(-gv.z)) * uv.z;
    const float v3 = gv.w / (1.0f + __expf(-gv.w)) * uv.w;
    if constexpr (OUT_BF16) {
        const uint16_t o0 = bf(v0), o1 = bf(v1), o2 = bf(v2), o3 = bf(v3);
        h16[i] = make_uint2((uint32_t) o0 | ((uint32_t) o1 << 16), (uint32_t) o2 | ((uint32_t) o3 << 16));
    } else {
        const uint16_t o0 = hf_sat(v0), o1 = hf_sat(v1), o2 = hf_sat(v2), o3 = hf_sat(v3);
        h16[i] = make_uint2((uint32_t) o0 | ((uint32_t) o1 << 16), (uint32_t) o2 | ((uint32_t) o3 << 16));
    }
}
__global__ void gather_rows16_kernel(const uint16_t* __restrict__ x, const int32_t* __restrict__ src,
                                     uint16_t* __restrict__ dst, int64_t n, int64_t width) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;   // one uint4 (8 bf16)
    const int64_t per = width / 8;
    if (i >= n * per) return;
    const int64_t r = i / per, j = i % per;
    reinterpret_cast<uint4*>(dst)[r * per + j] = reinterpret_cast<const uint4*>(x)[(int64_t) src[r] * per + j];
}
__global__ void moe_combine_kernel(const float* __restrict__ Dm, const int32_t* __restrict__ slot,
                                   const float* __restrict__ w, const float* __restrict__ shared,
                                   const float* __restrict__ sg, float* __restrict__ bo, int64_t T,
                                   const float* __restrict__ row_sd) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= T * N) return;
    const int64_t t = i / N, d = i % N;
    float s = 0.0f;
#pragma unroll
    for (int k = 0; k < KU; ++k) {
        const int64_t r = slot[t * KU + k];
        const float v = row_sd ? Dm[r * N + d] * row_sd[r] : Dm[r * N + d];   // the product scale_down_rows stored
        s = fmaf(w[t * KU + k], v, s);
    }
    bo[i] = s + shared[i] * sigm(sg[t]);
}

// W (X5): four columns per thread, one float4 load per slot; the per-element expression and the k order are unchanged
// (bitwise equal to moe_combine_kernel). Needs 16-byte aligned Dm / shared / bo (N * 4 bytes per row is a multiple of 16).
__global__ void moe_combine4_kernel(const float* __restrict__ Dm, const int32_t* __restrict__ slot,
                                    const float* __restrict__ w, const float4* __restrict__ shared,
                                    const float* __restrict__ sg, float4* __restrict__ bo, int64_t T,
                                    const float* __restrict__ row_sd) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;   // float4 index
    if (i >= T * (N / 4)) return;
    const int64_t t = i / (N / 4), d = (i % (N / 4)) * 4;
    float4 s = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 v[KU];
    float ww[KU];
#pragma unroll
    for (int k = 0; k < KU; ++k) {
        ww[k] = w[t * KU + k];
        const int64_t r = slot[t * KU + k];
        v[k] = *reinterpret_cast<const float4*>(Dm + r * N + d);
        if (row_sd) {   // NVFP4 in MMQ: the row's s_down, as moe_combine_kernel applies it
            const float sd = row_sd[r];
            v[k] = make_float4(v[k].x * sd, v[k].y * sd, v[k].z * sd, v[k].w * sd);
        }
    }
#pragma unroll
    for (int k = 0; k < KU; ++k) {
        s.x = fmaf(ww[k], v[k].x, s.x); s.y = fmaf(ww[k], v[k].y, s.y);
        s.z = fmaf(ww[k], v[k].z, s.z); s.w = fmaf(ww[k], v[k].w, s.w);
    }
    const float g = sigm(sg[t]);
    const float4 sh = shared[i];
    bo[i] = make_float4(s.x + sh.x * g, s.y + sh.y * g, s.z + sh.z * g, s.w + sh.w * g);
}

// moe_combine4_kernel with the expert rows as FP16 (fused::dm_f16_used(): the down kernels wrote 2,560 halves a row): the same fmaf order, the rows
// widened to FP32 first.  Half the bytes of the layer's rows, read once.  (Round 0215, from the Strix dm16 patch.)
__global__ void moe_combine16_kernel(const uint16_t* __restrict__ Dm, const int32_t* __restrict__ slot,
                                     const float* __restrict__ w, const float4* __restrict__ shared,
                                     const float* __restrict__ sg, float4* __restrict__ bo, int64_t T) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;   // float4 index
    if (i >= T * (N / 4)) return;
    const int64_t t = i / (N / 4), d = (i % (N / 4)) * 4;
    uint2 raw[KU];
    float ww[KU];
#pragma unroll
    for (int k = 0; k < KU; ++k) {
        ww[k] = w[t * KU + k];
        const int64_t r = slot[t * KU + k];
        raw[k] = *reinterpret_cast<const uint2*>(Dm + r * N + d);
    }
    float4 s = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
    for (int k = 0; k < KU; ++k) {
        const float a = __half2float(__ushort_as_half((unsigned short) (raw[k].x & 0xffffu))), b = __half2float(__ushort_as_half((unsigned short) (raw[k].x >> 16)));
        const float c = __half2float(__ushort_as_half((unsigned short) (raw[k].y & 0xffffu))), e = __half2float(__ushort_as_half((unsigned short) (raw[k].y >> 16)));
        s.x = fmaf(ww[k], a, s.x); s.y = fmaf(ww[k], b, s.y);
        s.z = fmaf(ww[k], c, s.z); s.w = fmaf(ww[k], e, s.w);
    }
    const float g = sigm(sg[t]);
    const float4 sh = shared[i];
    bo[i] = make_float4(s.x + sh.x * g, s.y + sh.y * g, s.z + sh.z * g, s.w + sh.w * g);
}
__global__ void moe_shared_init_kernel(const float* __restrict__ shared, const float* __restrict__ sg,
                                       float* __restrict__ acc, int64_t T) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= T * N) return;
    acc[i] = shared[i] * sigm(sg[i / N]);
}
// grid (n_u, ceil(N / 256)): one token of the group per block row, its rows summed in order
__global__ void moe_scatter_add_kernel(const float* __restrict__ Dm, const int32_t* __restrict__ u_tok,
                                       const int32_t* __restrict__ u_off, const int32_t* __restrict__ u_rows,
                                       const float* __restrict__ u_w, float* __restrict__ acc) {
    const int64_t u = blockIdx.x;
    const int64_t d = (int64_t) blockIdx.y * blockDim.x + threadIdx.x;
    if (d >= N) return;
    float s = 0.0f;
    for (int32_t j = u_off[u]; j < u_off[u + 1]; ++j) s = fmaf(u_w[j], Dm[(int64_t) u_rows[j] * N + d], s);
    acc[(int64_t) u_tok[u] * N + d] += s;
}

// ---------------------------------------------------------------- QSA helpers
__global__ void rms_rows_kernel(float* __restrict__ x, const float* __restrict__ w, int64_t cols, int64_t ld, float eps) {
    __shared__ float sh[32];
    float* r = x + (int64_t) blockIdx.x * ld;
    float ss = 0.0f;
    for (int64_t c = threadIdx.x; c < cols; c += blockDim.x) ss += r[c] * r[c];
    const float s = rsqrtf(block_sum(ss, sh) / (float) cols + eps);
    __syncthreads();
    for (int64_t c = threadIdx.x; c < cols; c += blockDim.x) r[c] = s * r[c] * w[c];
}
// TAB (#280, STRATA_ROPE_TABLE=1): the angles from the session's float64 table.  The host launches <false> whenever
// no table applies - the default - so the default kernel is 0.1.31's code exactly (the table read is not in it;
// with it merely skipped at run time, the compiled default path changed its results).
template <bool TAB>
__global__ void rope_kernel(float* __restrict__ x, int64_t heads, int64_t dim, int64_t ld, int64_t pos0,
                            float theta_scale, float freq_scale, float corr_low, float corr_high,
                            float ext_factor, float mscale, const int32_t* __restrict__ mtab,
                            strata::kernels::RopeTab rt) {
    const int64_t row = blockIdx.x;             // t * heads + h
    const int pair = threadIdx.x;               // 0..31
    const int64_t t = row / heads, h = row % heads;
    float* p = x + t * ld + h * dim;
    float c, s;
    if (!(TAB && strata::kernels::rope_tab_cs(rt, strata::kernels::mrope_pos(mtab, (int) (pos0 + t), pair), pair, c,
                                              s))) {
        const float theta_extrap =
            (float) strata::kernels::mrope_pos(mtab, (int) (pos0 + t), pair) * powf(theta_scale, (float) pair);
        strata::kernels::rope_scaled_angle(theta_extrap, freq_scale, corr_low, corr_high, ext_factor, mscale,
                                           pair, c, s);
    }
    const float a = p[pair], b = p[pair + 32];
    p[pair] = a * c - b * s;
    p[pair + 32] = a * s + b * c;
}
// STRATA_QSA_FUSE_NR (default on, =0 runs the chain below as before): rms_rows_kernel + rope_kernel (+ split_q_kernel for
// the query) in ONE pass over a head's row.  The same arithmetic in the same order as the pair: the sum of squares goes
// through the same block_sum, the scaled value is (s * x) * w as a float (the pair stored it and reloaded it), and a
// rotated pair is rotated with rope_kernel's own expressions.  What changes is the traffic: the q chain read and wrote
// the query heads' rows four times (split, norm read, norm write, rope read/write), this reads the source once and writes
// the result once, and the rope runs in the block that already holds the row instead of 32-thread blocks.
// Idea: halo-box/strix-llama.cpp #213 ("fused RMS norm + multi-section RoPE", MIT, The ggml authors); the kernel is ours.
// in[t * in_ts + h * in_hs + d] -> out[t * out_ts + h * dim + d]; in and out may be the same buffer (a block reads its whole
// row before it writes).  dim <= 256 and >= 64; the first 64 dims are rotated (pair, pair + 32).
template <bool TAB>
__global__ void __launch_bounds__(256) rms_rope_rows_kernel(const float* in, int64_t in_ts, int64_t in_hs, float* out,
                                                            int64_t out_ts, const float* __restrict__ w, int64_t heads,
                                                            int64_t dim, float eps, int64_t pos0, float theta_scale,
                                                            float freq_scale, float corr_low, float corr_high,
                                                            float ext_factor, float mscale, const int32_t* __restrict__ mtab,
                                                            strata::kernels::RopeTab rt) {
    __shared__ float sh[32];
    __shared__ float sv[256];
    const int64_t row = blockIdx.x;             // t * heads + h
    const int64_t t = row / heads, h = row % heads;
    const int tid = threadIdx.x;
    const float x = tid < dim ? in[t * in_ts + h * in_hs + tid] : 0.0f;
    // rms_rows_kernel: ss += r[c] * r[c] from 0, one column a thread (dim <= 256) = the rounded square.  The empty asm makes the
    // square a value the compiler cannot fold into the first add of block_sum's butterfly (it did: fma(x, x, other lane's
    // square) is another rounding than the sum of two rounded squares; hip_qsa_nr_parity found it on gfx1151, and __fmul_rn
    // does not stop it: it compiles to the same v_fmac).
    float ss = x * x;
#if defined(__HIP_DEVICE_COMPILE__)
    asm volatile("" : "+v"(ss));
#endif
    const float sc = rsqrtf(block_sum(ss, sh) / (float) dim + eps);
    if (tid < dim) sv[tid] = sc * x * w[tid];
    pf_lds_barrier();
    float* o = out + t * out_ts + h * dim;
    if (tid < 32) {                             // rope_kernel: one thread a (pair, pair + 32)
        const int pair = tid;
        float c, s;
        if (!(TAB && strata::kernels::rope_tab_cs(rt, strata::kernels::mrope_pos(mtab, (int) (pos0 + t), pair), pair, c,
                                                  s))) {
            const float theta_extrap =
                (float) strata::kernels::mrope_pos(mtab, (int) (pos0 + t), pair) * powf(theta_scale, (float) pair);
            strata::kernels::rope_scaled_angle(theta_extrap, freq_scale, corr_low, corr_high, ext_factor, mscale,
                                               pair, c, s);
        }
        const float a = sv[pair], b = sv[pair + 32];
        o[pair] = a * c - b * s;
        o[pair + 32] = a * s + b * c;
    } else if (tid >= 64 && tid < dim) {
        o[tid] = sv[tid];
    }
}
__global__ void split_q_kernel(const float* __restrict__ qf, float* __restrict__ q, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    q[i] = qf[CompiledQsaQueryRows::query_offset(i)];
}
__global__ void gate_attn_kernel(const float* __restrict__ a, const float* __restrict__ qf, uint16_t* __restrict__ o16,
                                 int64_t n, int64_t ld16) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float gate = qf[CompiledQsaQueryRows::query_offset(i) + CompiledQsaQueryRows::head_dim];
    o16[CompiledQsaQueryRows::output_offset(i, ld16)] = hf(a[i] * (1.0f / (1.0f + expf(-gate))));
}

// one block per (token, kv head, 64-value group); 64 threads. KV streaming: the pool page only if the block is
// resident (table >= 0), and the host copy and the prompt path's staging pool (both identity layout) when given.
__global__ void kv_append_kernel(const float* __restrict__ K, const float* __restrict__ V, int64_t pos0,
                                 const int32_t* __restrict__ table, int64_t page_size, uint16_t* k_pool,
                                 uint16_t* v_pool, int8_t* k_q, int8_t* v_q, uint16_t* k_scale, uint16_t* v_scale,
                                 strata::kernels::KvHostPools host, strata::kernels::KvHostPools stage,
                                 int64_t ld_kv, memory::KvFormat storage STRATA_KVF8_PARAM(fp8)) {
    const int64_t t = blockIdx.x;
    const int kvh = blockIdx.y, g = blockIdx.z >> 1;
    const bool is_v = (blockIdx.z & 1) != 0;
    const int d = g * 64 + threadIdx.x;
    const float x = (is_v ? V : K)[t * ld_kv + kvh * 256 + d];
    const int64_t pos = pos0 + t;
    const int64_t page = table[pos / page_size];
    const int64_t row = (page * 2 + kvh) * page_size + pos % page_size;
    const int64_t row_id = ((pos / page_size) * 2 + kvh) * page_size + pos % page_size;
    if (k_pool != nullptr) {
        const uint16_t h = storage==memory::KvFormat::Bf16 ? kv16::write_bf16(x) : hf(x);
        if (page >= 0) (is_v ? v_pool : k_pool)[row * 256 + d] = h;
        if (host.k_pool != nullptr) (is_v ? host.v_pool : host.k_pool)[row_id * 256 + d] = h;
        if (stage.k_pool != nullptr) (is_v ? stage.v_pool : stage.k_pool)[row_id * 256 + d] = h;
        return;
    }
    float a = fabsf(x);
    for (int o = 16; o > 0; o >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, o));
    __shared__ float wm[2];
    if ((threadIdx.x & 31) == 0) wm[threadIdx.x >> 5] = a;
    pf_lds_barrier();
    const float amax = fmaxf(wm[0], wm[1]);
    const uint16_t sb = hf(amax / (STRATA_KVF8_IS(fp8) ? strata::kernels::kKvFp8Max : 127.0f));
    const float sf = __half2float(__ushort_as_half(sb));
    int q = 0;
    if (STRATA_KVF8_IS(fp8)) {   // --kv fp8: E4M3 bytes in the int8 layout (kv_fp8.hpp)
        if (sf > 0.0f) q = (int) (int8_t) strata::kernels::kv_fp8_from_f32(x / sf);
    } else
    if (sf > 0.0f) { q = __float2int_rn(x / sf); q = q < -127 ? -127 : (q > 127 ? 127 : q); }
    if (page >= 0) {
        (is_v ? v_q : k_q)[row * 256 + d] = (int8_t) q;
        if (threadIdx.x == 0) (is_v ? v_scale : k_scale)[row * 4 + g] = sb;
    }
    if (host.k_q != nullptr) {
        (is_v ? host.v_q : host.k_q)[row_id * 256 + d] = (int8_t) q;
        if (threadIdx.x == 0) (is_v ? host.v_scale : host.k_scale)[row_id * 4 + g] = sb;
    }
    if (stage.k_q != nullptr) {
        (is_v ? stage.v_q : stage.k_q)[row_id * 256 + d] = (int8_t) q;
        if (threadIdx.x == 0) (is_v ? stage.v_scale : stage.k_scale)[row_id * 4 + g] = sb;
    }
}
__global__ void to_f16_kernel(const float* __restrict__ x, uint16_t* __restrict__ y, int64_t n) {
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x)
#if defined(__HIPCC__)
        y[i] = hf_sat(x[i]);   // saturated and counted like every other FP16 image (the hc / embedding image on gfx103x)
#else
        y[i] = hf(x[i]);       // CUDA: as it was
#endif
}
__global__ void round_f16_kernel(const float* __restrict__ x, float* __restrict__ y, int64_t n) {
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x)
        y[i] = __half2float(__float2half_rn(x[i]));
}
__global__ void to_bf16_kernel(const float* __restrict__ x, uint16_t* __restrict__ y, uint16_t* __restrict__ ylo,
                               int64_t n) {
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x) {
        const uint16_t h = act16(x[i]);
        y[i] = h;
        if (ylo) ylo[i] = bf_lo(x[i], h);
    }
}

// S23 (opt-in STRATA_HC_UPMIX=1, gfx11): the hyper-connection read's up projection with gr_mix_r as its epilogue.  The
// up GEMM's FP32 output `gated` (T x 10240: 671 MB per 16K chunk) is never written or read back: a block computes a
// tile of 64 tokens x 64 columns for all 4 streams on the matrix cores (BF16 in, FP32 accumulate over K = 320; the
// lo16 and w_up tiles staged in LDS), and each lane already holds the 4 streams' values of its (token, column) - the
// mix (x_c = R * rs * w, sum of x_c * sigmoid(gated_c), / 4) runs in registers, in gr_mix_r_kernel's order.  The
// GEMM sums K in another order than hipBLASLt: rounding-level, hence opt-in and quality-gated.
#if defined(__HIPCC__)
typedef __bf16 um_b16 __attribute__((ext_vector_type(16)));
typedef float um_f8 __attribute__((ext_vector_type(8)));
__device__ __forceinline__ um_f8 um_wmma(um_b16 a, um_b16 b, um_f8 c) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__)
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, c);
#else
    (void) a; (void) b; return c;   // not a gfx11 device pass: never launched (runtime gate)
#endif
}
constexpr int UM_T = 256, UM_D = 16, UM_LD = LR + 8;   // a block: 256 tokens x 16 columns x the 4 streams
__device__ __forceinline__ um_b16 um_frag(const uint16_t* p) {   // 16 BF16 (32 bytes, 16-byte aligned)
    const uint4 a = *reinterpret_cast<const uint4*>(p), b = *reinterpret_cast<const uint4*>(p + 8);
    const uint32_t w[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
    return __builtin_bit_cast(um_b16, w);
}
// The FP16 prompt path (g_act_f16, STRATA_HIP_PROMPT_F16=1): lo16 holds FP16 bits, so the same product runs on the FP16 matrix-core
// builtin; the BF16 w_up rows are converted to FP16 while they are staged (bf_to_hf_conv, the conversion the FP16 GEMM route applies;
// a BF16 value is exact in FP16 above 6e-5).  FP32 accumulate, same K order as the BF16 kernel.
typedef _Float16 um_h16 __attribute__((ext_vector_type(16)));
__device__ __forceinline__ um_f8 um_wmma_h(um_h16 a, um_h16 b, um_f8 c) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__)
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
#else
    (void) a; (void) b; return c;   // not a gfx11 device pass: never launched (runtime gate)
#endif
}
__device__ __forceinline__ um_h16 um_frag_h(const uint16_t* p) {   // 16 FP16 (32 bytes, 16-byte aligned)
    const uint4 a = *reinterpret_cast<const uint4*>(p), b = *reinterpret_cast<const uint4*>(p + 8);
    const uint32_t w[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
    return __builtin_bit_cast(um_h16, w);
}
// The block's w_up rows (16 columns x 4 streams x all 320 k) are staged in LDS once; each wave streams its own 16
// tokens' lo16 rows from global memory (every A fragment feeds the 4 streams' WMMAs) - one barrier per block.
__global__ void __launch_bounds__(512) gr_upmix_kernel(const uint16_t* __restrict__ lo16, const uint16_t* __restrict__ wu,
                                                       const float* __restrict__ R, const float* __restrict__ rs,
                                                       const float* __restrict__ w, float* __restrict__ mixed,
                                                       uint16_t* __restrict__ mixed16, uint16_t* __restrict__ mixed_h,
                                                       int64_t T) {
    __shared__ __align__(16) uint16_t sB[HC * UM_D][UM_LD];
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5, l16 = lane & 15, hi = lane >> 4;
    // blocks ordered column-tile fastest: the blocks in flight share a token tile, so the epilogue's R reads run
    // along rows (token-tile fastest scattered them over 512 rows x 40 KB per block: 28 ms instead of 3.7 at 8K)
    const int64_t t0 = (int64_t) blockIdx.y * UM_T + 16 * wave;
    const int d0 = blockIdx.x * UM_D;
    const bool f16 = g_act_f16 != 0;   // uniform: the FP16 prompt path
    for (int i = tid; i < HC * UM_D * (LR / 8); i += 512) {
        const int rr = i / (LR / 8), q = i % (LR / 8);
        const int c = rr / UM_D, dd = rr % UM_D;
        uint4 v = *reinterpret_cast<const uint4*>(wu + (size_t) (c * N + d0 + dd) * LR + 8 * q);
        if (f16) {
            uint32_t* w32 = reinterpret_cast<uint32_t*>(&v);
#pragma unroll
            for (int j = 0; j < 4; ++j)
                w32[j] = (uint32_t) bf_to_hf_conv((uint16_t) (w32[j] & 0xffffu)) | ((uint32_t) bf_to_hf_conv((uint16_t) (w32[j] >> 16)) << 16);
        }
        *reinterpret_cast<uint4*>(&sB[rr][8 * q]) = v;
    }
    __syncthreads();
    if (t0 >= T) return;
    const int64_t ta = t0 + l16 < T ? t0 + l16 : T - 1;
    const uint16_t* arow = lo16 + ta * LR;
    um_f8 acc[HC];
#pragma unroll
    for (int c = 0; c < HC; ++c) acc[c] = um_f8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    if (f16) {
#pragma unroll
        for (int ks = 0; ks < LR; ks += 16) {
            const um_h16 a = um_frag_h(arow + ks);
#pragma unroll
            for (int c = 0; c < HC; ++c) acc[c] = um_wmma_h(a, um_frag_h(&sB[c * UM_D + l16][ks]), acc[c]);
        }
    } else {
#pragma unroll
        for (int ks = 0; ks < LR; ks += 16) {
            const um_b16 a = um_frag(arow + ks);
#pragma unroll
            for (int c = 0; c < HC; ++c) acc[c] = um_wmma(a, um_frag(&sB[c * UM_D + l16][ks]), acc[c]);
        }
    }
    const int d = d0 + l16;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int64_t t = t0 + 2 * i + hi;
        if (t >= T) continue;
        float s = 0.0f;
#pragma unroll
        for (int c = 0; c < HC; ++c) {
            const float x = R[t * D + c * N + d] * rs[t * HC + c] * w[c * N + d];   // gr_mix_r_kernel's order
            s = fmaf(x, sigm(acc[c][i]), s);
        }
        s /= (float) HC;
        if (mixed) mixed[t * N + d] = s;
        if (mixed16) mixed16[t * N + d] = act16(s);
        if (mixed_h) mixed_h[t * N + d] = hf(s);
    }
}

// STRATA_R9700_Q4 (gfx1201): RDNA 4 wave32 WMMA fused HC up + gr_mix_r (eliminates 134 MB/sublayer `gated` write+read!).
typedef __bf16   um_b8 __attribute__((ext_vector_type(8)));
typedef _Float16 um_h8 __attribute__((ext_vector_type(8)));
__device__ __forceinline__ um_f8 um_wmma_b12(um_b8 a, um_b8 b, um_f8 c) {
#if defined(__GFX12__)
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, b, c);
#else
    (void) a; (void) b; return c;
#endif
}
__device__ __forceinline__ um_f8 um_wmma_h12(um_h8 a, um_h8 b, um_f8 c) {
#if defined(__GFX12__)
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, c);
#else
    (void) a; (void) b; return c;
#endif
}
__device__ __forceinline__ um_b8 um_frag_b12(const uint16_t* p) {
    const uint4 a = *reinterpret_cast<const uint4*>(p);
    um_b8 r;
    __builtin_memcpy(&r, &a, 16);
    return r;
}
__device__ __forceinline__ um_h8 um_frag_h12(const uint16_t* p) {
    const uint4 a = *reinterpret_cast<const uint4*>(p);
    um_h8 r;
    __builtin_memcpy(&r, &a, 16);
    return r;
}
template <bool R16 = false>
__global__ void __launch_bounds__(512) gr_upmix_gfx12_kernel(const uint16_t* __restrict__ lo16, const uint16_t* __restrict__ wu,
                                                             const float* __restrict__ R, const float* __restrict__ rs,
                                                             const float* __restrict__ w, float* __restrict__ mixed,
                                                             uint16_t* __restrict__ mixed16, uint16_t* __restrict__ mixed_h,
                                                             int64_t T) {
    // Exact 32,768 B LDS (for LR=256) via 8-elem XOR swizzle -> 2 CTAs/CU (zero bank conflicts!).
    __shared__ __align__(16) uint16_t sB[HC * UM_D][LR];
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5, l16 = lane & 15, hi = lane >> 4;
    const int64_t t0 = (int64_t) blockIdx.y * UM_T + 16 * wave;
    const int d0 = blockIdx.x * UM_D;
    const bool f16 = g_act_f16 != 0;
    for (int i = tid; i < HC * UM_D * (LR / 8); i += 512) {
        const int rr = i / (LR / 8), q = i % (LR / 8);
        const int c = rr / UM_D, dd = rr % UM_D;
        uint4 v = *reinterpret_cast<const uint4*>(wu + (size_t) (c * N + d0 + dd) * LR + 8 * q);
        if (f16) {
            uint32_t* w32 = reinterpret_cast<uint32_t*>(&v);
#pragma unroll
            for (int j = 0; j < 4; ++j)
                w32[j] = (uint32_t) bf_to_hf_conv((uint16_t) (w32[j] & 0xffffu)) | ((uint32_t) bf_to_hf_conv((uint16_t) (w32[j] >> 16)) << 16);
        }
        *reinterpret_cast<uint4*>(&sB[rr][((q ^ (rr & 7)) * 8)]) = v;
    }
    pf_lds_barrier();
    if (t0 >= T) return;
    const int64_t ta = t0 + l16 < T ? t0 + l16 : T - 1;
    const uint16_t* arow = lo16 + ta * LR;
    const int kh = 8 * hi;
    const int l16_swz = l16 & 7;
    um_f8 acc[HC];
#pragma unroll
    for (int c = 0; c < HC; ++c) acc[c] = um_f8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    if (f16) {
#pragma unroll
        for (int ks = 0; ks < LR; ks += 16) {
            const um_h8 a = um_frag_h12(arow + ks + kh);
            const int b_off = (((ks >> 3) + hi) ^ l16_swz) * 8;
#pragma unroll
            for (int c = 0; c < HC; ++c) acc[c] = um_wmma_h12(a, um_frag_h12(&sB[c * UM_D + l16][b_off]), acc[c]);
        }
    } else {
#pragma unroll
        for (int ks = 0; ks < LR; ks += 16) {
            const um_b8 a = um_frag_b12(arow + ks + kh);
            const int b_off = (((ks >> 3) + hi) ^ l16_swz) * 8;
#pragma unroll
            for (int c = 0; c < HC; ++c) acc[c] = um_wmma_b12(a, um_frag_b12(&sB[c * UM_D + l16][b_off]), acc[c]);
        }
    }
    const int d = d0 + l16;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int64_t t = t0 + 8 * hi + i;
        if (t >= T) continue;
        float s = 0.0f;
#pragma unroll
        for (int c = 0; c < HC; ++c) {
            const float rv_u = R16 ? __uint_as_float((uint32_t) reinterpret_cast<const uint16_t*>(R)[t * D + c * N + d] << 16) : R[t * D + c * N + d];
            const float x = rv_u * rs[t * HC + c] * w[c * N + d];
            s = fmaf(x, sigm(acc[c][i]), s);
        }
        s /= (float) HC;
        if (mixed) mixed[t * N + d] = s;
        if (mixed16) mixed16[t * N + d] = act16(s);
        if (mixed_h) mixed_h[t * N + d] = hf(s);
    }
}

// STRATA_R9700_Q4 (gfx1201): 64-col coalesced fused HC up + gr_mix_r (3 CTAs/CU, 20 KiB LDS, 0 bank conflicts).
// Cuts lo16 global traffic 4x (32 vs 128 N-blocks) and turns scalar 32B R16/mixed_h/mixed16 accesses into
// 100% 128-byte cacheline-coalesced uint4 vector loads & stores with bit-exact FP32 epilogue!
__device__ __forceinline__ void um_lds_barrier() {
#if defined(__GFX12__)
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    asm volatile("s_wait_dscnt 0x0" ::: "memory");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
#else
    __syncthreads();
#endif
}

template <bool R16 = false>
__global__ void __launch_bounds__(256, 3) gr_upmix_d64_r9700_kernel(
    const uint16_t* __restrict__ lo16, const uint16_t* __restrict__ wu,
    const float* __restrict__ R, const float* __restrict__ rs,
    const float* __restrict__ w, float* __restrict__ mixed,
    uint16_t* __restrict__ mixed16, uint16_t* __restrict__ mixed_h,
    int64_t T) {
#if defined(__GFX12__)
    static_assert((N % 64) == 0 && (LR % 32) == 0, "gr_upmix_d64_r9700_kernel requires N%64==0, LR%32==0");
    union UpmixD64Smem {
        struct {
            uint16_t sA[64][32];       //  4,096 B
            uint16_t sB[HC * 64][32];  // 16,384 B
        } mma;                         // 20,480 B total -> 3 CTAs/CU!
        float sGate[64][65];           // 16,640 B (reused per-stream in epilogue, +1 stride = 0 bank conflicts)
    };
    __shared__ __align__(16) UpmixD64Smem S;

    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
    const int l16 = lane & 15, hi = lane >> 4;
    const int wt = wave >> 1, wd = wave & 1;   // 4 T-waves (16 tok each) x 2 D-waves (32 cols each)
    const int64_t t0 = (int64_t) blockIdx.y * 64;
    const int d0 = (int) blockIdx.x * 64;
    if (t0 >= T) return;

    const bool f16 = g_act_f16 != 0;
    const int ar_ld = tid >> 2, aq_ld = tid & 3;   // 0..63 rows, 0..3 uint4 chunks (8 elems each)
    const int swz_ld = (ar_ld >> 1) & 3;
    const int swz_rd = (l16 >> 1) & 3;
    const int64_t tg_a = t0 + ar_ld;
    const bool ok_a = tg_a < T;

    um_f8 acc[HC][2];
#pragma unroll
    for (int c = 0; c < HC; ++c) {
        acc[c][0] = um_f8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        acc[c][1] = um_f8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    }

#pragma unroll 1
    for (int ks = 0; ks < LR; ks += 32) {
        uint4 va = make_uint4(0, 0, 0, 0);
        if (ok_a) va = __ldg(reinterpret_cast<const uint4*>(lo16 + tg_a * LR + ks + 8 * aq_ld));
        *reinterpret_cast<uint4*>(&S.mma.sA[ar_ld][(aq_ld ^ swz_ld) * 8]) = va;

#pragma unroll
        for (int c = 0; c < HC; ++c) {
            uint4 vb = __ldg(reinterpret_cast<const uint4*>(wu + (size_t) (c * N + d0 + ar_ld) * LR + ks + 8 * aq_ld));
            if (f16) {
                uint32_t* w32 = reinterpret_cast<uint32_t*>(&vb);
#pragma unroll
                for (int j = 0; j < 4; ++j)
                    w32[j] = (uint32_t) bf_to_hf_conv((uint16_t) (w32[j] & 0xffffu)) |
                             ((uint32_t) bf_to_hf_conv((uint16_t) (w32[j] >> 16)) << 16);
            }
            *reinterpret_cast<uint4*>(&S.mma.sB[c * 64 + ar_ld][(aq_ld ^ swz_ld) * 8]) = vb;
        }
        um_lds_barrier();

        if (f16) {
#pragma unroll
            for (int kk = 0; kk < 2; ++kk) {
                const int off = ((2 * kk + hi) ^ swz_rd) * 8;
                const um_h8 a = um_frag_h12(&S.mma.sA[16 * wt + l16][off]);
#pragma unroll
                for (int dt = 0; dt < 2; ++dt) {
                    const int d_loc = 32 * wd + 16 * dt + l16;
#pragma unroll
                    for (int c = 0; c < HC; ++c)
                        acc[c][dt] = um_wmma_h12(a, um_frag_h12(&S.mma.sB[c * 64 + d_loc][off]), acc[c][dt]);
                }
            }
        } else {
#pragma unroll
            for (int kk = 0; kk < 2; ++kk) {
                const int off = ((2 * kk + hi) ^ swz_rd) * 8;
                const um_b8 a = um_frag_b12(&S.mma.sA[16 * wt + l16][off]);
#pragma unroll
                for (int dt = 0; dt < 2; ++dt) {
                    const int d_loc = 32 * wd + 16 * dt + l16;
#pragma unroll
                    for (int c = 0; c < HC; ++c)
                        acc[c][dt] = um_wmma_b12(a, um_frag_b12(&S.mma.sB[c * 64 + d_loc][off]), acc[c][dt]);
                }
            }
        }
        um_lds_barrier();
    }

    // Coalesced epilogue: 8 threads/row x 32 rows (2 passes of 32 rows -> 64 rows), each thread owns 8 contiguous dims!
    const int et = tid >> 3;          // 0..31
    const int ed = (tid & 7) * 8;     // 0, 8, ..., 56
    const int64_t tg0 = t0 + et;
    const int64_t tg1 = t0 + et + 32;
    const bool ok0 = tg0 < T;
    const bool ok1 = tg1 < T;
    float sum0[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float sum1[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

#pragma unroll
    for (int c = 0; c < HC; ++c) {
        if (c > 0) um_lds_barrier();
#pragma unroll
        for (int dt = 0; dt < 2; ++dt) {
            const int d_loc = 32 * wd + 16 * dt + l16;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                S.sGate[16 * wt + 8 * hi + i][d_loc] = sigm(acc[c][dt][i]);
            }
        }
        um_lds_barrier();

        const float4 w0 = *reinterpret_cast<const float4*>(w + (size_t) c * N + d0 + ed);
        const float4 w1 = *reinterpret_cast<const float4*>(w + (size_t) c * N + d0 + ed + 4);
        const float wv[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};

        auto accum_tok = [&](int64_t tg, int tloc, float (&sm)[8]) {
            const float rs_c = rs[tg * HC + c];
            const float4 g0 = *reinterpret_cast<const float4*>(&S.sGate[tloc][ed]);
            const float4 g1 = *reinterpret_cast<const float4*>(&S.sGate[tloc][ed + 4]);
            const float gv[8] = {g0.x, g0.y, g0.z, g0.w, g1.x, g1.y, g1.z, g1.w};
            float rv[8];
            if constexpr (R16) {
                const uint4 r4 = *reinterpret_cast<const uint4*>(
                    reinterpret_cast<const uint16_t*>(R) + tg * D + c * N + d0 + ed);
                rv[0] = __uint_as_float((r4.x & 0xffffu) << 16);
                rv[1] = __uint_as_float(r4.x & 0xffff0000u);
                rv[2] = __uint_as_float((r4.y & 0xffffu) << 16);
                rv[3] = __uint_as_float(r4.y & 0xffff0000u);
                rv[4] = __uint_as_float((r4.z & 0xffffu) << 16);
                rv[5] = __uint_as_float(r4.z & 0xffff0000u);
                rv[6] = __uint_as_float((r4.w & 0xffffu) << 16);
                rv[7] = __uint_as_float(r4.w & 0xffff0000u);
            } else {
                const float4 r0 = *reinterpret_cast<const float4*>(R + tg * D + c * N + d0 + ed);
                const float4 r1 = *reinterpret_cast<const float4*>(R + tg * D + c * N + d0 + ed + 4);
                rv[0] = r0.x; rv[1] = r0.y; rv[2] = r0.z; rv[3] = r0.w;
                rv[4] = r1.x; rv[5] = r1.y; rv[6] = r1.z; rv[7] = r1.w;
            }
#pragma unroll
            for (int k = 0; k < 8; ++k) sm[k] = fmaf(rv[k] * rs_c * wv[k], gv[k], sm[k]);
        };
        if (ok0) accum_tok(tg0, et, sum0);
        if (ok1) accum_tok(tg1, et + 32, sum1);
    }

    auto store_tok = [&](int64_t tg, float (&sm)[8]) {
        const float inv_hc = 1.0f / (float) HC;
#pragma unroll
        for (int k = 0; k < 8; ++k) sm[k] *= inv_hc;
        if (mixed) {
            *reinterpret_cast<float4*>(mixed + tg * N + d0 + ed)     = make_float4(sm[0], sm[1], sm[2], sm[3]);
            *reinterpret_cast<float4*>(mixed + tg * N + d0 + ed + 4) = make_float4(sm[4], sm[5], sm[6], sm[7]);
        }
        if (mixed16) {
            uint4 pk;
            pk.x = (uint32_t) act16(sm[0]) | ((uint32_t) act16(sm[1]) << 16);
            pk.y = (uint32_t) act16(sm[2]) | ((uint32_t) act16(sm[3]) << 16);
            pk.z = (uint32_t) act16(sm[4]) | ((uint32_t) act16(sm[5]) << 16);
            pk.w = (uint32_t) act16(sm[6]) | ((uint32_t) act16(sm[7]) << 16);
            *reinterpret_cast<uint4*>(mixed16 + tg * N + d0 + ed) = pk;
        }
        if (mixed_h) {
            uint4 pk;
            pk.x = (uint32_t) hf(sm[0]) | ((uint32_t) hf(sm[1]) << 16);
            pk.y = (uint32_t) hf(sm[2]) | ((uint32_t) hf(sm[3]) << 16);
            pk.z = (uint32_t) hf(sm[4]) | ((uint32_t) hf(sm[5]) << 16);
            pk.w = (uint32_t) hf(sm[6]) | ((uint32_t) hf(sm[7]) << 16);
            *reinterpret_cast<uint4*>(mixed_h + tg * N + d0 + ed) = pk;
        }
    };
    if (ok0) store_tok(tg0, sum0);
    if (ok1) store_tok(tg1, sum1);
#else
    (void) lo16; (void) wu; (void) R; (void) rs; (void) w; (void) mixed; (void) mixed16; (void) mixed_h; (void) T;
    __builtin_trap();
#endif
}

// STRATA_R9700_Q4 (gfx1201): Fused HC down projection + SiLU -> lo16 (BF16/FP16).
// Eliminates FP32 m.lo global write+read and separate gr_silu kernel!
// 128 tokens x 64 output cols per CTA, 256 threads (8 waves = 4 M-waves x 2 N-waves), BK=64:
// sA[128][64] (16 KiB) + sB[64][64] (8 KiB) = 24 KiB LDS -> 2 CTAs/CU, 0 bank conflicts!
__global__ void __launch_bounds__(256, 2) gr_down_silu_gfx12_kernel(
    const uint16_t* __restrict__ xn16, int64_t ldx,
    const uint16_t* __restrict__ wd, uint16_t* __restrict__ lo16, int64_t T) {
#if defined(__GFX12__)
    constexpr int DM = 128, DN = 64, DK = 64;
    __shared__ __align__(16) uint16_t sA[DM][DK];   // 16,384 B
    __shared__ __align__(16) uint16_t sB[DN][DK];   //  8,192 B
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
    const int wm = wave & 3, wn = wave >> 2, l16 = lane & 15, hi = lane >> 4;
    const int64_t t0 = (int64_t) blockIdx.y * DM;
    const int c0 = (int) blockIdx.x * DN;
    const int l16_swz = l16 & 7;
    const int ar0 = 32 * wm + l16, ar1 = ar0 + 16;
    const int br0 = 32 * wn + l16, br1 = br0 + 16;

    um_f8 acc[2][2];
#pragma unroll
    for (int m = 0; m < 2; ++m)
#pragma unroll
        for (int n = 0; n < 2; ++n) acc[m][n] = um_f8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    // Thread loading geometry: 256 threads load 128x64 (4 uint4/thread) and 64x64 (2 uint4/thread)
    const int a_r0 = tid >> 2, a_q = (tid & 3) * 2;        // rows 0..63, 2 uint4s (16 elems) each
    const int b_r  = tid >> 2, b_q = (tid & 3) * 2;        // rows 0..63, 2 uint4s each
    const int a_swz0 = a_r0 & 7, a_swz1 = (a_r0 + 64) & 7, b_swz = b_r & 7;

#pragma unroll 1
    for (int ks = 0; ks < D; ks += DK) {
        // Load sA[0..127][0..63]
        const int64_t tg0 = t0 + a_r0, tg1 = tg0 + 64;
        uint4 v0 = make_uint4(0, 0, 0, 0), v1 = make_uint4(0, 0, 0, 0);
        uint4 v2 = make_uint4(0, 0, 0, 0), v3 = make_uint4(0, 0, 0, 0);
        if (tg0 < T) {
            const uint4* p0 = reinterpret_cast<const uint4*>(xn16 + tg0 * ldx + ks + a_q * 8);
            v0 = p0[0]; v1 = p0[1];
        }
        if (tg1 < T) {
            const uint4* p1 = reinterpret_cast<const uint4*>(xn16 + tg1 * ldx + ks + a_q * 8);
            v2 = p1[0]; v3 = p1[1];
        }
        *reinterpret_cast<uint4*>(&sA[a_r0][((a_q + 0) ^ a_swz0) * 8]) = v0;
        *reinterpret_cast<uint4*>(&sA[a_r0][((a_q + 1) ^ a_swz0) * 8]) = v1;
        *reinterpret_cast<uint4*>(&sA[a_r0 + 64][((a_q + 0) ^ a_swz1) * 8]) = v2;
        *reinterpret_cast<uint4*>(&sA[a_r0 + 64][((a_q + 1) ^ a_swz1) * 8]) = v3;

        // Load sB[0..63][0..63]
        const uint4* pb = reinterpret_cast<const uint4*>(wd + (size_t) (c0 + b_r) * D + ks + b_q * 8);
        *reinterpret_cast<uint4*>(&sB[b_r][((b_q + 0) ^ b_swz) * 8]) = pb[0];
        *reinterpret_cast<uint4*>(&sB[b_r][((b_q + 1) ^ b_swz) * 8]) = pb[1];

        __syncthreads();
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const int koff = ((2 * q + hi) ^ l16_swz) * 8;
            const um_b8 A0 = um_frag_b12(&sA[ar0][koff]);
            const um_b8 A1 = um_frag_b12(&sA[ar1][koff]);
            const um_b8 B0 = um_frag_b12(&sB[br0][koff]);
            const um_b8 B1 = um_frag_b12(&sB[br1][koff]);
            acc[0][0] = um_wmma_b12(A0, B0, acc[0][0]);
            acc[0][1] = um_wmma_b12(A0, B1, acc[0][1]);
            acc[1][0] = um_wmma_b12(A1, B0, acc[1][0]);
            acc[1][1] = um_wmma_b12(A1, B1, acc[1][1]);
        }
        __syncthreads();
    }

    // Epilogue: SiLU -> BF16 lo16[T, LR]. Note acc[m][n][i] has row M = 32*wm + 16*m + 8*hi + i, col N = c0 + 32*wn + 16*n + l16!
#pragma unroll
    for (int m = 0; m < 2; ++m) {
#pragma unroll
        for (int n = 0; n < 2; ++n) {
            const int col = c0 + 32 * wn + 16 * n + l16;
            if (col >= LR) continue;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int64_t t = t0 + 32 * wm + 16 * m + 8 * hi + i;
                if (t < T) {
                    const float v = acc[m][n][i] / (float) HC;
                    const float y = v / (1.0f + __expf(-v));
                    lo16[t * LR + col] = act16(y);
                }
            }
        }
    }
#else
    (void) xn16; (void) ldx; (void) wd; (void) lo16; (void) T;
#endif
}

bool gr_down_silu_gfx12_launch(const uint16_t* xn16, int64_t ldx, const uint16_t* wd, uint16_t* lo16, int64_t T, void* stream) {
    if (T <= 0 || (LR % 64) != 0 || (D % 64) != 0) return false;
    const dim3 grid((unsigned) (LR / 64), (unsigned) ((T + 127) / 128));
    gr_down_silu_gfx12_kernel<<<grid, 256, 0, (cudaStream_t) stream>>>(xn16, ldx, wd, lo16, T);
    check("gr_down_silu_gfx12");
    return true;
}

// R9700 (gfx1201): Single-pass HC norm + down + SiLU directly from BF16 R16 + grs + w_norm -> lo16[T, LR].
// BM=64, BN=256, BK=32: 2x4 warps (each warp computes 2x4 = 8 WMMA tiles -> 64 acc VGPRs -> ~120 VGPRs = 3 CTAs/CU!),
// LDS = 20 KiB (3 CTAs/CU!), K-swizzled across CTAs to eliminate unpadded 16KiB-stride R16 GDDR6 channel camping!
template <int DM>
__global__ void __launch_bounds__(256, 3) gr_norm_down_silu_r16_kernel(
    const uint16_t* __restrict__ R16,
    const float* __restrict__ rs,
    const float* __restrict__ w_norm,
    const uint16_t* __restrict__ wd,
    uint16_t* __restrict__ lo16,
    int64_t T) {
#if defined(__GFX12__)
    constexpr int MT = DM / 32;    // 2 for DM=64, 1 for DM=32
    constexpr int DN = 256;
    constexpr int DK = 32;
    __shared__ __align__(16) uint16_t sA[DM][DK];   //  4,096 B (DM=64) / 2,048 B (DM=32)
    __shared__ __align__(16) uint16_t sB[DN][DK];   // 16,384 B  (Total <= 20,480 B -> 3 CTAs/CU!)

    const int64_t t0 = (int64_t) blockIdx.x * DM;
    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm = warp >> 2;      // 0..1 -> (DM/2) M-rows (MT WMMA tiles of 16)
    const int wn = warp & 3;       // 0..3 -> 64 N-cols (4 WMMA tiles of 16)
    const int l16 = lane & 15;
    const int hi = lane >> 4;
    const int l16_swz = l16 & 3;

    um_f8 acc[MT][4];
#pragma unroll
    for (int m = 0; m < MT; ++m)
#pragma unroll
        for (int n = 0; n < 4; ++n) acc[m][n] = um_f8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    const int r_ld = tid >> 2;     // 0..63
    const int q_ld = tid & 3;      // 0..3 (8 elems each)
    const int swz_r = r_ld & 3;
    const int64_t tg = t0 + r_ld;
    const bool live = (r_ld < DM) && (tg < T);
    const int c_rot = (int) (blockIdx.x & 3u);
    const int k_rot = (int) ((blockIdx.x * 5u) & 63u);

#pragma unroll 1
    for (int c_it = 0; c_it < HC; ++c_it) {
        const int c = (c_it + c_rot) & 3;
        const float rsc = live ? __ldg(rs + tg * HC + c) : 0.0f;
        const uint16_t* rbase = live ? (R16 + (tg * HC + c) * N) : nullptr;
        const float* wn_c = w_norm + (int64_t) c * N;
        const int64_t c_off = (int64_t) c * N;
#pragma unroll 1
        for (int k_it = 0; k_it < N / DK; ++k_it) {
            const int kd = ((k_it + k_rot) & (N / DK - 1)) * DK;
            const int ko = kd + q_ld * 8;
            const int64_t ks = c_off + ko;
            const float4 w0 = __ldg(reinterpret_cast<const float4*>(wn_c + ko));
            const float4 w1 = __ldg(reinterpret_cast<const float4*>(wn_c + ko + 4));
            const uint4 rv = live ? *reinterpret_cast<const uint4*>(rbase + ko) : make_uint4(0, 0, 0, 0);
            const uint4 b0 = __ldg(reinterpret_cast<const uint4*>(wd + (size_t) (r_ld +   0) * D + ks));
            const uint4 b1 = __ldg(reinterpret_cast<const uint4*>(wd + (size_t) (r_ld +  64) * D + ks));
            const uint4 b2 = __ldg(reinterpret_cast<const uint4*>(wd + (size_t) (r_ld + 128) * D + ks));
            const uint4 b3 = __ldg(reinterpret_cast<const uint4*>(wd + (size_t) (r_ld + 192) * D + ks));
            uint4 a_pk = make_uint4(0, 0, 0, 0);
            if (live) {
                const uint16_t h0 = act16(__uint_as_float(rv.x << 16) * rsc * w0.x);
                const uint16_t h1 = act16(__uint_as_float(rv.x & 0xffff0000u) * rsc * w0.y);
                const uint16_t h2 = act16(__uint_as_float(rv.y << 16) * rsc * w0.z);
                const uint16_t h3 = act16(__uint_as_float(rv.y & 0xffff0000u) * rsc * w0.w);
                const uint16_t h4 = act16(__uint_as_float(rv.z << 16) * rsc * w1.x);
                const uint16_t h5 = act16(__uint_as_float(rv.z & 0xffff0000u) * rsc * w1.y);
                const uint16_t h6 = act16(__uint_as_float(rv.w << 16) * rsc * w1.z);
                const uint16_t h7 = act16(__uint_as_float(rv.w & 0xffff0000u) * rsc * w1.w);
                a_pk = make_uint4((uint32_t) h0 | ((uint32_t) h1 << 16),
                                  (uint32_t) h2 | ((uint32_t) h3 << 16),
                                  (uint32_t) h4 | ((uint32_t) h5 << 16),
                                  (uint32_t) h6 | ((uint32_t) h7 << 16));
            }
            if (c_it > 0 || k_it > 0) pf_lds_barrier();
            if (r_ld < DM) *reinterpret_cast<uint4*>(&sA[r_ld][(q_ld ^ swz_r) * 8]) = a_pk;
            *reinterpret_cast<uint4*>(&sB[r_ld +   0][(q_ld ^ swz_r) * 8]) = b0;
            *reinterpret_cast<uint4*>(&sB[r_ld +  64][(q_ld ^ swz_r) * 8]) = b1;
            *reinterpret_cast<uint4*>(&sB[r_ld + 128][(q_ld ^ swz_r) * 8]) = b2;
            *reinterpret_cast<uint4*>(&sB[r_ld + 192][(q_ld ^ swz_r) * 8]) = b3;
            pf_lds_barrier();

#pragma unroll
            for (int q = 0; q < 2; ++q) {
                const int koff = ((2 * q + hi) ^ l16_swz) * 8;
                const um_b8 A0 = um_frag_b12(&sA[(DM / 2) * wm +  0 + l16][koff]);
                um_b8 A1;
                if constexpr (MT > 1) A1 = um_frag_b12(&sA[(DM / 2) * wm + 16 + l16][koff]);
#pragma unroll
                for (int n = 0; n < 4; ++n) {
                    const um_b8 B = um_frag_b12(&sB[64 * wn + 16 * n + l16][koff]);
                    acc[0][n] = um_wmma_b12(A0, B, acc[0][n]);
                    if constexpr (MT > 1) acc[1][n] = um_wmma_b12(A1, B, acc[1][n]);
                }
            }
        }
    }

#pragma unroll
    for (int m = 0; m < MT; ++m) {
#pragma unroll
        for (int n = 0; n < 4; ++n) {
            const int col = 64 * wn + 16 * n + l16;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int64_t t = t0 + (DM / 2) * wm + 16 * m + 8 * hi + i;
                if (t < T) {
                    const float v = acc[m][n][i] * (1.0f / (float) HC);
                    lo16[t * LR + col] = act16(v / (1.0f + __expf(-v)));
                }
            }
        }
    }
#else
    (void) R16; (void) rs; (void) w_norm; (void) wd; (void) lo16; (void) T;
#endif
}

bool gr_norm_down_silu_r16_gfx12_launch(const uint16_t* R16, const float* rs, const float* w_norm,
                                        const uint16_t* wd, uint16_t* lo16, int64_t T, void* stream) {
    if (T <= 0 || LR != 256 || (N % 32) != 0) return false;
    const unsigned blocks = (unsigned) ((T + 63) / 64);
    gr_norm_down_silu_r16_kernel<64><<<blocks, 256, 0, (cudaStream_t) stream>>>(R16, rs, w_norm, wd, lo16, T);
    check("gr_norm_down_silu_r16");
    return true;
}
#endif
#if !defined(__HIPCC__)
// S23 on CUDA (sm_80+; opt-in STRATA_HC_UPMIX=1, see hc_upmix in prefill.cpp): the hyper-connection read's up
// projection (lo16 x w_up^T, BF16 in, FP32 accumulate over K = 320) with gr_mix_r as its epilogue, so `gated`
// (T x 10240 FP32, 336 MB for an 8,192-token chunk) is neither written by the GEMM nor read back by the mix - gr_mix_r
// reads R and `gated` at ~96% of the bandwidth already, so only fewer bytes make the read faster.  A block: 128 tokens
// x 32 columns x the 4 streams (128 output columns), K staged in 32-deep slices (cp.async, double-buffered), 8 warps of
// 32 tokens x 16 columns x 4 streams on mma.m16n8k16 (ldmatrix); a lane then holds its (token, column) pairs for all 4
// streams, and the mix runs in registers in gr_mix_r_kernel's order (x_c = R * rs * w; s = fmaf(x_c, sigm(g_c), s);
// s / 4) with the BF16 / FP16 images.  The epilogue's R rows are asked into L2 at the start.  With cuBLAS's up GEMM
// summing K in the same order (CUDA 13.3 on an RTX 5090 from 33 tokens: gr_upmix_parity) `mixed` is the default pair's
// bits.
constexpr int UC_BM = 128, UC_BD = 32;   // tokens, columns a stream
constexpr int UC_KC = 32, UC_LD = UC_KC + 8;   // k a slice, a staged row
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800   // cp.async, bf16 mma: the kernel is empty before sm_80
__device__ __forceinline__ void uc_pf_l2(const float* p) { asm volatile("prefetch.global.L2 [%0];" ::"l"(p)); }
__device__ __forceinline__ void uc_cp16(void* s, const void* g) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"((unsigned) __cvta_generic_to_shared(s)), "l"(g));
}
__device__ __forceinline__ void uc_ldm4(unsigned (&r)[4], const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"((unsigned) __cvta_generic_to_shared(p)));
}
__device__ __forceinline__ void uc_mma(float (&d)[4], const unsigned (&a)[4], unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
#endif
// SWZ 0: the kernel of every card.  SWZ 8 (STRATA_UC_SWZ=1, its code is built for sm_86 only): the column tiles in groups of 8, all
// token tiles of a group before the next one, so the blocks in flight share 8 column tiles of w_up as well; only which tile a block computes changes
template <bool R16 = false, int SWZ = 0>
__global__ void __launch_bounds__(256, 2) gr_upmix_cuda_kernel(const uint16_t* __restrict__ lo16,
                                                              const uint16_t* __restrict__ wu,
                                                              const void* __restrict__ R_raw, const float* __restrict__ rs,
                                                              const float* __restrict__ w, float* __restrict__ mixed,
                                                              uint16_t* __restrict__ mixed16,
                                                              uint16_t* __restrict__ mixed_h,
                                                              int64_t T) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    if constexpr (SWZ == 0 || __CUDA_ARCH__ == 860) {
    static_assert(HC == 4 && (N % UC_BD) == 0 && (LR % UC_KC) == 0, "gr_upmix_cuda_kernel geometry");
    union UpSmem {
        struct {
            __align__(16) uint16_t sA[UC_BM][UC_LD];       // 10,240 B
            __align__(16) uint16_t sB[HC * UC_BD][UC_LD];  // 10,240 B
        } g[2];                                            // 40,960 B
        struct {
            __align__(16) float sR[UC_BM][UC_BD];          // 16,384 B (R16=false: float4; R16=true: uint16_t[128][32] in first 8,192 B)
            __align__(16) float sRs[UC_BM][HC];            //  2,048 B
            __align__(16) float sW[HC][UC_BD];             //    512 B
            __align__(16) uint8_t pad_[1536];              // pad to 20,480 B to match g[buf]
        } ep[2];                                           // 40,960 B
        struct {
            __align__(16) float sF[UC_BM][UC_BD];          // 16,384 B (XOR-swizzled float4: q ^ (r & 7))
            __align__(16) uint16_t sO[2][UC_BM][UC_BD];    // 16,384 B (XOR-swizzled uint4: q ^ (r & 3))
        } out;                                             // 32,768 B <= 40,960 B
    };
    static_assert(sizeof(UpSmem) == sizeof(uint16_t) * 2 * (UC_BM + HC * UC_BD) * UC_LD,
                  "ep/out must fit inside g[2] with zero extra SMEM");
    __shared__ UpSmem sm;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, wm = warp >> 1, wn = warp & 1;
    // blocks column-tile fastest: the blocks in flight share a token tile (its lo16 rows stay in L2, the epilogue's R
    // reads run along rows)
    int64_t t0 = (int64_t) blockIdx.y * UC_BM;
    int d0 = blockIdx.x * UC_BD;
    if constexpr (SWZ > 0) {
        const int nC = (int) gridDim.x, nT = (int) gridDim.y;
        const int l = (int) blockIdx.y * nC + (int) blockIdx.x;
        const int grp = l / (SWZ * nT), q = l - grp * SWZ * nT;
        const int gc = min(SWZ, nC - grp * SWZ);
        t0 = (int64_t) (q / gc) * UC_BM;
        d0 = (grp * SWZ + q % gc) * UC_BD;
    }
    // the epilogue's R rows asked into L2 now, so they arrive under the GEMM (slower in the grouped order)
    for (int i = tid; SWZ == 0 && i < UC_BM * HC; i += 256) {
        const int64_t t = t0 + (i >> 2);
        if (t < T) {
            if constexpr (R16) uc_pf_l2(reinterpret_cast<const float*>(reinterpret_cast<const uint16_t*>(R_raw) + t * D + (i & 3) * N + d0));
            else uc_pf_l2(reinterpret_cast<const float*>(R_raw) + t * D + (i & 3) * N + d0);
        }
    }
    auto stage = [&](int kc, int buf) {
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            const int i = tid + k * 256;
            const int r = i >> 2, q = i & 3;
            const int64_t t = t0 + r < T ? t0 + r : T - 1;   // the last tile's missing rows read a real row, unused
            uc_cp16(&sm.g[buf].sA[r][q * 8], lo16 + t * LR + kc * UC_KC + q * 8);
            uc_cp16(&sm.g[buf].sB[r][q * 8], wu + ((int64_t) (r >> 5) * N + d0 + (r & 31)) * LR + kc * UC_KC + q * 8);
        }
        asm volatile("cp.async.commit_group;\n" ::);
    };
    auto stage_R = [&](int c, int buf) {
        if constexpr (R16) {
            uint16_t* sR16 = reinterpret_cast<uint16_t*>(&sm.ep[buf].sR[0][0]);
            const uint16_t* R16p = reinterpret_cast<const uint16_t*>(R_raw);
#pragma unroll
            for (int k = 0; k < 2; ++k) {
                const int i = tid + k * 256;
                const int r = i >> 2, q = i & 3;
                const int64_t t = t0 + r < T ? t0 + r : T - 1;
                uc_cp16(sR16 + r * UC_BD + ((q ^ (r & 3)) << 3), R16p + t * D + c * N + d0 + (q << 3));
            }
        } else {
            const float* Rf = reinterpret_cast<const float*>(R_raw);
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int i = tid + k * 256;
                const int r = i >> 3, q = i & 7;
                const int64_t t = t0 + r < T ? t0 + r : T - 1;
                uc_cp16(&sm.ep[buf].sR[r][(q ^ (r & 7)) << 2], Rf + t * D + c * N + d0 + (q << 2));
            }
        }
    };
    auto stage_rs_w = [&](int buf) {
        if (tid < UC_BM) {
            const int64_t t = t0 + tid < T ? t0 + tid : T - 1;
            uc_cp16(&sm.ep[buf].sRs[tid][0], rs + t * HC);
        } else if (tid < UC_BM + HC * (UC_BD / 4)) {
            const int j = tid - UC_BM;
            const int c = j >> 3, q = j & 7;
            uc_cp16(&sm.ep[buf].sW[c][q << 2], w + c * N + d0 + (q << 2));
        }
    };
    float acc[2][HC][2][4];
#pragma unroll
    for (int mt = 0; mt < 2; ++mt)
#pragma unroll
        for (int c = 0; c < HC; ++c)
#pragma unroll
            for (int s = 0; s < 2; ++s)
#pragma unroll
                for (int i = 0; i < 4; ++i) acc[mt][c][s][i] = 0.0f;
    constexpr int NK = LR / UC_KC;
    constexpr int INIT_BUF = ((NK - 1) & 1) ^ 1;
    stage(0, 0);
    for (int kc = 0; kc < NK; ++kc) {
        const int buf = kc & 1;
        asm volatile("cp.async.wait_group 0;\n" ::);
        __syncthreads();
        if (kc + 1 < NK) {
            stage(kc + 1, buf ^ 1);
        } else {
            // Overlap coalesced cp.async of R[c=0], rs, and w into the free half-buffer with the final GEMM K-slice
            stage_R(0, buf ^ 1);
            stage_rs_w(buf ^ 1);
            asm volatile("cp.async.commit_group;\n" ::);
        }
#pragma unroll
        for (int ks = 0; ks < UC_KC / 16; ++ks) {
            unsigned a[2][4];
#pragma unroll
            for (int mt = 0; mt < 2; ++mt) uc_ldm4(a[mt], &sm.g[buf].sA[wm * 32 + mt * 16 + (lane & 15)][ks * 16 + (lane >> 4) * 8]);
#pragma unroll
            for (int c = 0; c < HC; ++c) {
                unsigned b[4];   // b[0..1]: columns 0-7 of this warp's 16, b[2..3]: 8-15 (k 0-7, 8-15 each)
                uc_ldm4(b, &sm.g[buf].sB[c * UC_BD + wn * 16 + (lane & 7) + ((lane >> 4) << 3)][ks * 16 + ((lane >> 3) & 1) * 8]);
#pragma unroll
                for (int mt = 0; mt < 2; ++mt) {
                    uc_mma(acc[mt][c][0], a[mt], b[0], b[1]);
                    uc_mma(acc[mt][c][1], a[mt], b[2], b[3]);
                }
            }
        }
    }
    // Stream-pipelined epilogue: double-buffer R[c] via 128B-coalesced cp.async.cg, keeping exact gr_mix_r_kernel order
    float smv[2][2][2][2];
#pragma unroll
    for (int mt = 0; mt < 2; ++mt)
#pragma unroll
        for (int h = 0; h < 2; ++h)
#pragma unroll
            for (int s = 0; s < 2; ++s) { smv[mt][h][s][0] = 0.0f; smv[mt][h][s][1] = 0.0f; }
#pragma unroll
    for (int c = 0; c < HC; ++c) {
        const int rbuf = INIT_BUF ^ (c & 1);
        asm volatile("cp.async.wait_group 0;\n" ::);
        __syncthreads();
        if (c + 1 < HC) {
            stage_R(c + 1, rbuf ^ 1);
            asm volatile("cp.async.commit_group;\n" ::);
        }
        float2 w2_reg[2];
#pragma unroll
        for (int s = 0; s < 2; ++s) {
            const int col = wn * 16 + s * 8 + (lane & 3) * 2;
            w2_reg[s] = *reinterpret_cast<const float2*>(&sm.ep[INIT_BUF].sW[c][col]);
        }
#pragma unroll
        for (int mt = 0; mt < 2; ++mt)
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int r = wm * 32 + mt * 16 + (lane >> 2) + h * 8;
                const float rsc = sm.ep[INIT_BUF].sRs[r][c];
#pragma unroll
                for (int s = 0; s < 2; ++s) {
                    const int col = wn * 16 + s * 8 + (lane & 3) * 2;
                    float2 r2;
                    float rsc_eff = rsc;
                    if constexpr (R16) {
                        const uint16_t* sR16 = reinterpret_cast<const uint16_t*>(&sm.ep[rbuf].sR[0][0]);
                        const int sw_col = (((col >> 3) ^ (r & 3)) << 3) | (col & 7);
                        r2 = __half22float2(*reinterpret_cast<const __half2*>(sR16 + r * UC_BD + sw_col));
                        rsc_eff = rsc * 4.0f;
                    } else {
                        const int sw_col = (((col >> 2) ^ (r & 7)) << 2) | (col & 3);
                        r2 = *reinterpret_cast<const float2*>(&sm.ep[rbuf].sR[r][sw_col]);
                    }
                    const float x0 = r2.x * rsc_eff * w2_reg[s].x, x1 = r2.y * rsc_eff * w2_reg[s].y;   // gr_mix_r_kernel's order
                    smv[mt][h][s][0] = fmaf(x0, sigm(acc[mt][c][s][h * 2 + 0]), smv[mt][h][s][0]);
                    smv[mt][h][s][1] = fmaf(x1, sigm(acc[mt][c][s][h * 2 + 1]), smv[mt][h][s][1]);
                }
            }
    }
    __syncthreads();   // every read of ep[] before reusing SMEM for coalesced out[]
#pragma unroll
    for (int mt = 0; mt < 2; ++mt)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int r = wm * 32 + mt * 16 + (lane >> 2) + h * 8;
#pragma unroll
            for (int s = 0; s < 2; ++s) {
                const int col = wn * 16 + s * 8 + (lane & 3) * 2;
                const float v0 = smv[mt][h][s][0] / (float) HC;
                const float v1 = smv[mt][h][s][1] / (float) HC;
                if (mixed) {
                    const int sw_f = (((col >> 2) ^ (r & 7)) << 2) | (col & 3);
                    *reinterpret_cast<float2*>(&sm.out.sF[r][sw_f]) = make_float2(v0, v1);
                }
                if (mixed16) {
                    const int sw_o = (((col >> 3) ^ (r & 3)) << 3) | (col & 7);
                    *reinterpret_cast<uint32_t*>(&sm.out.sO[0][r][sw_o]) =
                        (uint32_t) act16(v0) | ((uint32_t) act16(v1) << 16);
                }
                if (mixed_h) {
                    const int sw_o = (((col >> 3) ^ (r & 3)) << 3) | (col & 7);
                    *reinterpret_cast<uint32_t*>(&sm.out.sO[1][r][sw_o]) =
                        (uint32_t) hf(v0) | ((uint32_t) hf(v1) << 16);
                }
            }
        }
    __syncthreads();
    if (mixed) {
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int i = tid + k * 256;
            const int r = i >> 3, q = i & 7;
            const int64_t t = t0 + r;
            if (t < T) {
                *reinterpret_cast<float4*>(mixed + t * N + d0 + (q << 2)) =
                    *reinterpret_cast<const float4*>(&sm.out.sF[r][(q ^ (r & 7)) << 2]);
            }
        }
    }
    if (mixed16 || mixed_h) {
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            const int i = tid + k * 256;
            const int r = i >> 2, q = i & 3;
            const int64_t t = t0 + r;
            if (t < T) {
                const int sw_o = (q ^ (r & 3)) << 3;
                if (mixed16)
                    *reinterpret_cast<uint4*>(mixed16 + t * N + d0 + (q << 3)) =
                        *reinterpret_cast<const uint4*>(&sm.out.sO[0][r][sw_o]);
                if (mixed_h)
                    *reinterpret_cast<uint4*>(mixed_h + t * N + d0 + (q << 3)) =
                        *reinterpret_cast<const uint4*>(&sm.out.sO[1][r][sw_o]);
            }
        }
    }
    }
#endif
}

// STRATA_PF_UPMIX_FP4_FUSE=1 (opt-in, CUDA sm_120/sm_121): UC_BM64=64 x UC_BD64=64 hyper-connection upmix
// with quant_act_fp4_v5 fused directly into the epilogue, writing m.Xq (AB_STRIDE = 48 for V5 or 80 for V3)
// and skipping the dead FP32 m.mixed write + 40 quant_act_fp4 launches (0-ULP bit-exact vs gr_upmix + quantize_act).
#if defined(STRATA_KERNELS_HAVE_FP4)
__device__ __forceinline__ uint8_t upmix_encode_ue4m3(float x, float& decoded_scale) {
    if (!(x > 0.0f)) {
        decoded_scale = 0.0f;
        return 0;
    }
    const float clamped = fminf(x, 448.0f);
    const __nv_fp8_e4m3 fp8(clamped);
    decoded_scale = (float) fp8;
    return fp8.__x;
}
__device__ __forceinline__ uint8_t upmix_pack_e2m1x2(float v_lo, float v_hi) {
    const __nv_fp4x2_e2m1 q2(make_float2(v_lo, v_hi));
    return q2.__x;
}
#endif
constexpr int UC_BM64 = 64, UC_BD64 = 64;
template <bool R16, int AB_STRIDE>
__global__ void __launch_bounds__(256, 2) gr_upmix_fp4_cuda_kernel(const uint16_t* __restrict__ lo16,
                                                                   const uint16_t* __restrict__ wu,
                                                                   const void* __restrict__ R_raw,
                                                                   const float* __restrict__ rs,
                                                                   const float* __restrict__ w,
                                                                   float* __restrict__ mixed,
                                                                   uint16_t* __restrict__ mixed16,
                                                                   uint16_t* __restrict__ mixed_h,
                                                                   uint8_t* __restrict__ xq,
                                                                   int64_t T) {
#if defined(STRATA_KERNELS_HAVE_FP4) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200) && (__CUDA_ARCH__ < 1300)
    static_assert(HC == 4 && (N % UC_BD64) == 0 && (LR % UC_KC) == 0, "gr_upmix_fp4_cuda_kernel geometry");
    union UpSmem64 {
        struct {
            __align__(16) uint16_t sA[UC_BM64][UC_KC];         //  4,096 B (XOR swizzle: q ^ ((r >> 1) & 3))
            __align__(16) uint16_t sB[HC * UC_BD64][UC_KC];    // 16,384 B (XOR swizzle: q ^ ((r >> 1) & 3))
        } g[2];                                                // 40,960 B
        struct {
            __align__(16) float sR[UC_BM64][UC_BD64];          // 16,384 B (R16=true uses first 8,192 B as uint16_t[64][64])
            __align__(16) float sRs[UC_BM64][HC];              //  1,024 B
            __align__(16) float sW[HC][UC_BD64];               //  1,024 B
            __align__(16) uint8_t pad_[2048];                  // pad to 20,480 B to match g[buf]
        } ep[2];                                               // 40,960 B
        struct {
            __align__(16) float sF[UC_BM64][UC_BD64];          // 16,384 B (XOR swizzle: q4 ^ (r & 7))
            __align__(16) uint16_t sO[2][UC_BM64][UC_BD64];    // 16,384 B (XOR swizzle: q8 ^ (r & 7))
        } out;                                                 // 32,768 B <= 40,960 B
    };
    static_assert(sizeof(UpSmem64) == 40960, "UpSmem64 must stay at 40,960 B for 2 CTAs/SM");
    __shared__ UpSmem64 sm;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int wm = warp >> 2, wn = warp & 3;
    const int64_t t0 = (int64_t) blockIdx.y * UC_BM64;
    const int d0 = (int) blockIdx.x * UC_BD64;

    // Prefetch R rows into L2 under the GEMM loop.
    for (int i = tid; i < UC_BM64 * HC; i += 256) {
        const int64_t t = t0 + (i >> 2);
        if (t < T) {
            if constexpr (R16)
                uc_pf_l2(reinterpret_cast<const float*>(reinterpret_cast<const uint16_t*>(R_raw) + t * D + (i & 3) * N + d0));
            else
                uc_pf_l2(reinterpret_cast<const float*>(R_raw) + t * D + (i & 3) * N + d0);
        }
    }
    auto stage = [&](int kc, int buf) {
        {
            const int r = tid >> 2, q = tid & 3;
            const int64_t t = t0 + r < T ? t0 + r : T - 1;
            const int sw_q = q ^ ((r >> 1) & 3);
            uc_cp16(&sm.g[buf].sA[r][sw_q << 3], lo16 + t * LR + kc * UC_KC + (q << 3));
        }
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int i = tid + k * 256;
            const int r = i >> 2, q = i & 3;
            const int sw_q = q ^ ((r >> 1) & 3);
            uc_cp16(&sm.g[buf].sB[r][sw_q << 3], wu + ((int64_t) (r >> 6) * N + d0 + (r & 63)) * LR + kc * UC_KC + (q << 3));
        }
        asm volatile("cp.async.commit_group;\n" ::);
    };
    auto stage_R = [&](int c, int buf) {
        if constexpr (R16) {
            uint16_t* sR16 = reinterpret_cast<uint16_t*>(&sm.ep[buf].sR[0][0]);
            const uint16_t* R16p = reinterpret_cast<const uint16_t*>(R_raw);
#pragma unroll
            for (int k = 0; k < 2; ++k) {
                const int i = tid + k * 256;
                const int r = i >> 3, q = i & 7;
                const int64_t t = t0 + r < T ? t0 + r : T - 1;
                uc_cp16(sR16 + r * UC_BD64 + ((q ^ (r & 7)) << 3), R16p + t * D + c * N + d0 + (q << 3));
            }
        } else {
            const float* Rf = reinterpret_cast<const float*>(R_raw);
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int i = tid + k * 256;
                const int r = i >> 4, q = i & 15;
                const int64_t t = t0 + r < T ? t0 + r : T - 1;
                uc_cp16(&sm.ep[buf].sR[r][(q ^ (r & 7)) << 2], Rf + t * D + c * N + d0 + (q << 2));
            }
        }
    };
    auto stage_rs_w = [&](int buf) {
        if (tid < UC_BM64) {
            const int64_t t = t0 + tid < T ? t0 + tid : T - 1;
            uc_cp16(&sm.ep[buf].sRs[tid][0], rs + t * HC);
        } else if (tid < UC_BM64 + HC * (UC_BD64 / 4)) {
            const int j = tid - UC_BM64;
            const int c = j >> 4, q = j & 15;
            uc_cp16(&sm.ep[buf].sW[c][q << 2], w + c * N + d0 + (q << 2));
        }
    };
    float acc[2][HC][2][4];
#pragma unroll
    for (int mt = 0; mt < 2; ++mt)
#pragma unroll
        for (int c = 0; c < HC; ++c)
#pragma unroll
            for (int s = 0; s < 2; ++s)
#pragma unroll
                for (int i = 0; i < 4; ++i) acc[mt][c][s][i] = 0.0f;
    constexpr int NK = LR / UC_KC;
    constexpr int INIT_BUF = ((NK - 1) & 1) ^ 1;
    stage(0, 0);
    for (int kc = 0; kc < NK; ++kc) {
        const int buf = kc & 1;
        asm volatile("cp.async.wait_group 0;\n" ::);
        __syncthreads();
        if (kc + 1 < NK) {
            stage(kc + 1, buf ^ 1);
        } else {
            stage_R(0, buf ^ 1);
            stage_rs_w(buf ^ 1);
            asm volatile("cp.async.commit_group;\n" ::);
        }
#pragma unroll
        for (int ks = 0; ks < UC_KC / 16; ++ks) {
            unsigned a[2][4];
#pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                const int ra = wm * 32 + mt * 16 + (lane & 15);
                const int qa = ks * 2 + (lane >> 4);
                uc_ldm4(a[mt], &sm.g[buf].sA[ra][(qa ^ ((ra >> 1) & 3)) << 3]);
            }
#pragma unroll
            for (int c = 0; c < HC; ++c) {
                unsigned b[4];
                const int rb = c * UC_BD64 + wn * 16 + (lane & 7) + ((lane >> 4) << 3);
                const int qb = ks * 2 + ((lane >> 3) & 1);
                uc_ldm4(b, &sm.g[buf].sB[rb][(qb ^ ((rb >> 1) & 3)) << 3]);
#pragma unroll
                for (int mt = 0; mt < 2; ++mt) {
                    uc_mma(acc[mt][c][0], a[mt], b[0], b[1]);
                    uc_mma(acc[mt][c][1], a[mt], b[2], b[3]);
                }
            }
        }
    }
    float smv[2][2][2][2];
#pragma unroll
    for (int mt = 0; mt < 2; ++mt)
#pragma unroll
        for (int h = 0; h < 2; ++h)
#pragma unroll
            for (int s = 0; s < 2; ++s) { smv[mt][h][s][0] = 0.0f; smv[mt][h][s][1] = 0.0f; }
#pragma unroll
    for (int c = 0; c < HC; ++c) {
        const int rbuf = INIT_BUF ^ (c & 1);
        asm volatile("cp.async.wait_group 0;\n" ::);
        __syncthreads();
        if (c + 1 < HC) {
            stage_R(c + 1, rbuf ^ 1);
            asm volatile("cp.async.commit_group;\n" ::);
        }
        float2 w2_reg[2];
#pragma unroll
        for (int s = 0; s < 2; ++s) {
            const int col = wn * 16 + s * 8 + (lane & 3) * 2;
            w2_reg[s] = *reinterpret_cast<const float2*>(&sm.ep[INIT_BUF].sW[c][col]);
        }
#pragma unroll
        for (int mt = 0; mt < 2; ++mt)
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int r = wm * 32 + mt * 16 + (lane >> 2) + h * 8;
                const float rsc = sm.ep[INIT_BUF].sRs[r][c];
#pragma unroll
                for (int s = 0; s < 2; ++s) {
                    const int col = wn * 16 + s * 8 + (lane & 3) * 2;
                    float2 r2;
                    float rsc_eff = rsc;
                    if constexpr (R16) {
                        const uint16_t* sR16 = reinterpret_cast<const uint16_t*>(&sm.ep[rbuf].sR[0][0]);
                        const int sw_col = (((col >> 3) ^ (r & 7)) << 3) | (col & 7);
                        r2 = __half22float2(*reinterpret_cast<const __half2*>(sR16 + r * UC_BD64 + sw_col));
                        rsc_eff = rsc * 4.0f;
                    } else {
                        const int sw_col = (((col >> 2) ^ (r & 7)) << 2) | (col & 3);
                        r2 = *reinterpret_cast<const float2*>(&sm.ep[rbuf].sR[r][sw_col]);
                    }
                    const float x0 = r2.x * rsc_eff * w2_reg[s].x, x1 = r2.y * rsc_eff * w2_reg[s].y;
                    smv[mt][h][s][0] = fmaf(x0, sigm(acc[mt][c][s][h * 2 + 0]), smv[mt][h][s][0]);
                    smv[mt][h][s][1] = fmaf(x1, sigm(acc[mt][c][s][h * 2 + 1]), smv[mt][h][s][1]);
                }
            }
    }
    __syncthreads();
#pragma unroll
    for (int mt = 0; mt < 2; ++mt)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int r = wm * 32 + mt * 16 + (lane >> 2) + h * 8;
#pragma unroll
            for (int s = 0; s < 2; ++s) {
                const int col = wn * 16 + s * 8 + (lane & 3) * 2;
                const float v0 = smv[mt][h][s][0] / (float) HC;
                const float v1 = smv[mt][h][s][1] / (float) HC;
                const int sw_f = (((col >> 2) ^ (r & 7)) << 2) | (col & 3);
                *reinterpret_cast<float2*>(&sm.out.sF[r][sw_f]) = make_float2(v0, v1);
                if (mixed16) {
                    const int sw_o = (((col >> 3) ^ (r & 7)) << 3) | (col & 7);
                    *reinterpret_cast<uint32_t*>(&sm.out.sO[0][r][sw_o]) =
                        (uint32_t) act16(v0) | ((uint32_t) act16(v1) << 16);
                }
                if (mixed_h) {
                    const int sw_o = (((col >> 3) ^ (r & 7)) << 3) | (col & 7);
                    *reinterpret_cast<uint32_t*>(&sm.out.sO[1][r][sw_o]) =
                        (uint32_t) hf(v0) | ((uint32_t) hf(v1) << 16);
                }
            }
        }
    __syncthreads();
    // Fused quant_act_fp4_v5 epilogue directly from SMEM sF[64][64]: 16 threads per 64-element row,
    // 16 rows per iteration x 4 iterations = 64 rows, exact bit-for-bit match to quant_act_fp4_v5_kernel.
    {
        const int blk_in_cta = tid >> 4;   // 0..15
        const int t_lane = tid & 15;       // 0..15
        const int sub = t_lane >> 2;       // 0..3
        const int q4 = t_lane & 3;         // 0..3
        const int q4_tot = (sub << 2) | q4;
        const int64_t blk_col = (int64_t) (d0 >> 6);
        constexpr int64_t kBlksPerRow = N / 64;
#pragma unroll
        for (int iter = 0; iter < 4; ++iter) {
            const int r = iter * 16 + blk_in_cta;
            const int64_t tok = t0 + r;
            const bool active = tok < T;
            float4 ld = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (active) {
                ld = *reinterpret_cast<const float4*>(&sm.out.sF[r][(q4_tot ^ (r & 7)) << 2]);
            }
            const float f0 = isfinite(ld.x) ? ld.x : 0.0f;
            const float f1 = isfinite(ld.y) ? ld.y : 0.0f;
            const float f2 = isfinite(ld.z) ? ld.z : 0.0f;
            const float f3 = isfinite(ld.w) ? ld.w : 0.0f;

            float am_sub = fmaxf(fmaxf(fabsf(f0), fabsf(f1)), fmaxf(fabsf(f2), fabsf(f3)));
            am_sub = fmaxf(am_sub, __shfl_xor_sync(0xffffffffu, am_sub, 1));
            am_sub = fmaxf(am_sub, __shfl_xor_sync(0xffffffffu, am_sub, 2));

            float am_64 = fmaxf(am_sub, __shfl_xor_sync(0xffffffffu, am_sub, 4));
            am_64 = fmaxf(am_64, __shfl_xor_sync(0xffffffffu, am_64, 8));

            const float g_blk = (am_64 > 0.0f && isfinite(am_64)) ? (am_64 * (1.0f / (6.0f * 448.0f))) : 0.0f;
            float s_sub = 0.0f;
            const float ratio = (g_blk > 0.0f && isfinite(g_blk)) ? (am_sub / (g_blk * 6.0f)) : 0.0f;
            const uint8_t d_code = upmix_encode_ue4m3(isfinite(ratio) ? ratio : 0.0f, s_sub);
            const float denom = g_blk * s_sub;
            const float inv = (denom > 0.0f && isfinite(denom)) ? (1.0f / denom) : 0.0f;

            const float q0 = f0 * inv, q1 = f1 * inv, q2 = f2 * inv, q3 = f3 * inv;
            const float sq0 = isfinite(q0) ? q0 : 0.0f;
            const float sq1 = isfinite(q1) ? q1 : 0.0f;
            const float sq2 = isfinite(q2) ? q2 : 0.0f;
            const float sq3 = isfinite(q3) ? q3 : 0.0f;

            const float h0 = __shfl_xor_sync(0xffffffffu, sq0, 2);
            const float h1 = __shfl_xor_sync(0xffffffffu, sq1, 2);
            const float h2 = __shfl_xor_sync(0xffffffffu, sq2, 2);
            const float h3 = __shfl_xor_sync(0xffffffffu, sq3, 2);

            const uint32_t d_xor4 = __shfl_xor_sync(0xffffffffu, (uint32_t) d_code, 4);
            const uint32_t d01 = (uint32_t) d_code | (d_xor4 << 8);
            const uint32_t d23 = __shfl_xor_sync(0xffffffffu, d01, 8);
            const uint32_t d_word = d01 | (d23 << 16);

            if (active) {
                uint8_t* out = xq + (tok * kBlksPerRow + blk_col) * AB_STRIDE;
                if ((t_lane & 2) == 0) {
                    const uint32_t word = (uint32_t) upmix_pack_e2m1x2(sq0, h0) |
                                          ((uint32_t) upmix_pack_e2m1x2(sq1, h1) << 8) |
                                          ((uint32_t) upmix_pack_e2m1x2(sq2, h2) << 16) |
                                          ((uint32_t) upmix_pack_e2m1x2(sq3, h3) << 24);
                    *reinterpret_cast<uint32_t*>(out + 8 * sub + 4 * q4) = word;
                } else if (t_lane == 2) {
                    *reinterpret_cast<uint32_t*>(out + 32) = d_word;
                } else if (t_lane == 3) {
                    *reinterpret_cast<float*>(out + 36) = g_blk;
                }
            }
        }
    }
    if (mixed) {
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int i = tid + k * 256;
            const int r = i >> 4, q = i & 15;
            const int64_t t = t0 + r;
            if (t < T) {
                *reinterpret_cast<float4*>(mixed + t * N + d0 + (q << 2)) =
                    *reinterpret_cast<const float4*>(&sm.out.sF[r][(q ^ (r & 7)) << 2]);
            }
        }
    }
    if (mixed16 || mixed_h) {
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            const int i = tid + k * 256;
            const int r = i >> 3, q = i & 7;
            const int64_t t = t0 + r;
            if (t < T) {
                const int sw_o = (q ^ (r & 7)) << 3;
                if (mixed16)
                    *reinterpret_cast<uint4*>(mixed16 + t * N + d0 + (q << 3)) =
                        *reinterpret_cast<const uint4*>(&sm.out.sO[0][r][sw_o]);
                if (mixed_h)
                    *reinterpret_cast<uint4*>(mixed_h + t * N + d0 + (q << 3)) =
                        *reinterpret_cast<const uint4*>(&sm.out.sO[1][r][sw_o]);
            }
        }
    }
#else
    (void) lo16; (void) wu; (void) R_raw; (void) rs; (void) w;
    (void) mixed; (void) mixed16; (void) mixed_h; (void) xq; (void) T;
#endif
}
#endif
#if !defined(STRATA_HIP_GFX906)
__global__ void __launch_bounds__(256) bf16_dot_rows_kernel(const uint16_t* __restrict__ x16,
                                                            const uint16_t* __restrict__ w16,
                                                            float* __restrict__ y, int64_t T) {
    static_assert((N & 7) == 0, "bf16_dot_rows_kernel requires N to be a multiple of 8");
    constexpr int N8 = N / 8;
    __shared__ __align__(16) uint4 sw[N8];
    const int tid = threadIdx.x;
    const uint4* w4 = reinterpret_cast<const uint4*>(w16);
    for (int i = tid; i < N8; i += 256) sw[i] = w4[i];
    __syncthreads();
    const int warp = tid >> 5, lane = tid & 31;
    const int64_t t = (int64_t) blockIdx.x * 8 + warp;
    if (t >= T) return;
    const uint4* xr = reinterpret_cast<const uint4*>(x16 + t * N);
    float acc0 = 0.0f, acc1 = 0.0f;
#pragma unroll
    for (int i = lane; i < N8; i += 32) {
        const uint4 xv = xr[i];
        const uint4 wv = sw[i];
        acc0 = fmaf(__uint_as_float(xv.x << 16), __uint_as_float(wv.x << 16), acc0);
        acc1 = fmaf(__uint_as_float(xv.x & 0xffff0000u), __uint_as_float(wv.x & 0xffff0000u), acc1);
        acc0 = fmaf(__uint_as_float(xv.y << 16), __uint_as_float(wv.y << 16), acc0);
        acc1 = fmaf(__uint_as_float(xv.y & 0xffff0000u), __uint_as_float(wv.y & 0xffff0000u), acc1);
        acc0 = fmaf(__uint_as_float(xv.z << 16), __uint_as_float(wv.z << 16), acc0);
        acc1 = fmaf(__uint_as_float(xv.z & 0xffff0000u), __uint_as_float(wv.z & 0xffff0000u), acc1);
        acc0 = fmaf(__uint_as_float(xv.w << 16), __uint_as_float(wv.w << 16), acc0);
        acc1 = fmaf(__uint_as_float(xv.w & 0xffff0000u), __uint_as_float(wv.w & 0xffff0000u), acc1);
    }
    const float sum = warp_sum(acc0 + acc1);
    if (lane == 0) y[t] = sum;
}
#endif
}  // namespace

void kv_append(const float* K, const float* V, int64_t T, int64_t pos0, const int32_t* page_table, int64_t page_size,
               uint16_t* k_pool, uint16_t* v_pool, int8_t* k_q, int8_t* v_q, uint16_t* k_scale, uint16_t* v_scale,
               void* stream, const strata::kernels::KvHostPools* host, const strata::kernels::KvHostPools* stage,
               int64_t ld_kv, memory::KvFormat storage) {
    if (T <= 0) return;
    strata::dispatch::Stats::get().note(!k_pool?"kv_prefill_int8":
        storage==memory::KvFormat::Bf16?"kv_prefill_bf16":"kv_prefill_fp16");
    kv_append_kernel<<<dim3((unsigned) T, 2, 8), 64, 0, (cudaStream_t) stream>>>(
        K, V, pos0, page_table, page_size, k_pool, v_pool, k_q, v_q, k_scale, v_scale,
        host ? *host : strata::kernels::KvHostPools{}, stage ? *stage : strata::kernels::KvHostPools{},
        ld_kv > 0 ? ld_kv : 512, storage STRATA_KVF8_ARG);
    check("kv_append");
}
void set_act_f16(bool on) {
#if !defined(__HIPCC__)
    (void) on;   // CUDA: the activation image is always BF16
    return;
#else
    const int v = on ? 1 : 0;
    if (cudaMemcpyToSymbol(g_act_f16, &v, sizeof v) != cudaSuccess) {
        std::fprintf(stderr, "prefill: setting the FP16 activation image failed: %s\n", cudaGetErrorString(cudaGetLastError()));
        std::exit(1);
    }
#endif
}
void set_f16_range(bool on) {
#if defined(__HIPCC__)
    const int v = on ? 1 : 0;
    if (cudaMemcpyToSymbol(g_f16_range_on, &v, sizeof v) != cudaSuccess) {
        std::fprintf(stderr, "prefill: setting the FP16 range check failed: %s\n", cudaGetErrorString(cudaGetLastError()));
        std::exit(1);
    }
#else
    (void) on;
#endif
}
bool f16_range_read(float& max_abs, unsigned long long& over, bool reset) {
#if !defined(__HIPCC__)
    (void) max_abs; (void) over; (void) reset;
    return false;
#else
    unsigned bits = 0; unsigned long long o = 0;
    if (cudaMemcpyFromSymbol(&bits, g_f16_range_max, sizeof bits) != cudaSuccess ||
        cudaMemcpyFromSymbol(&o, g_f16_range_over, sizeof o) != cudaSuccess) { cudaGetLastError(); return false; }
    union { unsigned u; float f; } c; c.u = bits; max_abs = c.f; over = o;
    if (reset) {
        const unsigned z = 0; const unsigned long long zz = 0;
        /* both writes must run even when the first fails, else the untouched symbol keeps a stale
           cumulative count and the next read reports it after a reset was requested */
        const cudaError_t e_max = cudaMemcpyToSymbol(g_f16_range_max, &z, sizeof z);
        const cudaError_t e_over = cudaMemcpyToSymbol(g_f16_range_over, &zz, sizeof zz);
        if (e_max != cudaSuccess || e_over != cudaSuccess) { cudaGetLastError(); return false; }
    }
    return true;
#endif
}
void to_f16(const float* x, uint16_t* y, int64_t n, void* stream) {
    if (n <= 0) return;
    to_f16_kernel<<<(unsigned) ((n + 255) / 256 < 4096 ? (n + 255) / 256 : 4096), 256, 0, (cudaStream_t) stream>>>(x, y, n);
    check("to_f16");
}
void round_f16(const float* x, float* y, int64_t n, void* stream) {
    if (n <= 0) return;
    round_f16_kernel<<<(unsigned) ((n + 255) / 256 < 4096 ? (n + 255) / 256 : 4096), 256, 0, (cudaStream_t) stream>>>(x, y, n);
    check("round_f16");
}
void to_bf16(const float* x, uint16_t* y, int64_t n, void* stream, uint16_t* ylo) {
    if (n <= 0) return;
    to_bf16_kernel<<<(unsigned) ((n + 255) / 256 < 4096 ? (n + 255) / 256 : 4096), 256, 0, (cudaStream_t) stream>>>(x, y, ylo, n);
    check("to_bf16");
}

void gr_norm(const float* R, const float* w_norm, float eps, float* xn, uint16_t* xn16, int64_t T, void* stream,
             uint16_t* xn16_lo, bool f16img) {
    gr_norm_kernel<<<(unsigned) (T * HC), 256, 0, (cudaStream_t) stream>>>(R, w_norm, eps, xn, xn16, xn16_lo, f16img ? 1 : 0);
    check("gr_norm");
}
void gr_norm_rs(const float* R, const float* w_norm, float eps, float* rs, uint16_t* xn16, int64_t T, void* stream,
                uint16_t* xn16_lo, int64_t ldx, bool f16img) {
    gr_norm_rs_kernel<<<(unsigned) (T * HC), 256, 0, (cudaStream_t) stream>>>(R, w_norm, eps, rs, xn16, xn16_lo,
                                                                                ldx > 0 ? ldx : D, f16img ? 1 : 0);
    check("gr_norm_rs");
}
void gr_mix_r(const float* R, const float* rs, const float* w_norm, const float* gated, float* mixed, uint16_t* mixed16,
              int64_t T, void* stream, uint16_t* mixed_h, uint16_t* mixed16_lo) {
#if defined(__HIPCC__)
    if constexpr ((N & 3) == 0) {
        if (T > 0 && strata::core::r9700_pf_exact() && strata::core::r9700_pf_sub("STRATA_R9700_Q4_PF_EXACT_MIX4", false) &&
            (((uintptr_t) R | (uintptr_t) w_norm | (uintptr_t) gated) & 15u) == 0 &&
            (mixed == nullptr || (((uintptr_t) mixed) & 15u) == 0) &&
            (mixed16 == nullptr || (((uintptr_t) mixed16) & 7u) == 0) &&
            (mixed_h == nullptr || (((uintptr_t) mixed_h) & 7u) == 0) &&
            (mixed16_lo == nullptr || (((uintptr_t) mixed16_lo) & 7u) == 0)) {
            gr_mix_r4_kernel<<<blocks_for(T * (N / 4)), 256, 0, (cudaStream_t) stream>>>(
                R, rs, w_norm, gated, mixed, mixed16, T, mixed_h, mixed16_lo);
            check("gr_mix_r4");
            return;
        }
    }
#endif
    gr_mix_r_kernel<<<blocks_for(T * N), 256, 0, (cudaStream_t) stream>>>(R, rs, w_norm, gated, mixed, mixed16, T,
                                                                          mixed_h, mixed16_lo);
    check("gr_mix_r");
}
bool gr_norm_down_silu_r16(const uint16_t* R16, const float* rs, const float* w_norm, const uint16_t* wd,
                           uint16_t* lo16, int64_t T, void* stream) {
#if defined(__HIPCC__)
    if (!R16 || !rs || !w_norm || !wd || !lo16 || T <= 0 || LR != 256) return false;
    if ((((uintptr_t) R16 | (uintptr_t) wd | (uintptr_t) w_norm) & 15u) != 0) return false;
    if (!strata::core::r9700_pf_fast()) return false;
    return gr_norm_down_silu_r16_gfx12_launch(R16, rs, w_norm, wd, lo16, T, stream);
#else
    (void) R16; (void) rs; (void) w_norm; (void) wd; (void) lo16; (void) T; (void) stream;
    return false;
#endif
}
bool gr_down_silu(const uint16_t* xn16, int64_t ldx, const uint16_t* wd, uint16_t* lo16, int64_t T, void* stream) {
#if defined(__HIPCC__)
    if (strata::core::r9700_pf_fast() && strata::core::r9700_pf_sub("STRATA_R9700_Q4_PF_HC_DOWN", false)) {
        return gr_down_silu_gfx12_launch(xn16, ldx, wd, lo16, T, stream);
    }
#else
    (void) xn16; (void) ldx; (void) wd; (void) lo16; (void) T; (void) stream;
#endif
    return false;
}
static int g_uc_swz = -1;   // gr_upmix_swz (tests)
// STRATA_UC_SWZ=1 (opt-in): the grouped block order, on an sm_86 card in the q4_lite build with STRATA_Q4_OPT on
static bool uc_swz_on(int dev) {
#if defined(STRATA_Q4_OPT) && !defined(__HIPCC__)
    static const bool env = [] { const char* v = std::getenv("STRATA_UC_SWZ"); return v != nullptr && v[0] == '1'; }();
    static strata::core::PerDeviceFlag<> flag;
    return (g_uc_swz >= 0 ? g_uc_swz != 0 : env) && strata::core::q4_opt_enabled() && flag.get(dev, [](int d) {
        int mj = 0, mn = 0;
        cudaFuncAttributes fa{};
        const bool yes = cudaDeviceGetAttribute(&mj, cudaDevAttrComputeCapabilityMajor, d) == cudaSuccess &&
                         cudaDeviceGetAttribute(&mn, cudaDevAttrComputeCapabilityMinor, d) == cudaSuccess && mj == 8 && mn == 6 &&
                         cudaFuncGetAttributes(&fa, gr_upmix_cuda_kernel<false, 8>) == cudaSuccess &&
                         fa.ptxVersion == 86;   // (a compute_80 PTX JIT reads binaryVersion 86, with the empty body)
        if (yes) cudaFuncSetAttribute(gr_upmix_cuda_kernel<false, 8>, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
        cudaGetLastError();
        return yes;
    });
#else
    (void) dev;
    return false;
#endif
}
bool gr_upmix_swz(int on) {
    int dev = 0;
    g_uc_swz = on;
    return cudaGetDevice(&dev) == cudaSuccess && uc_swz_on(dev);
}
bool gr_upmix(const uint16_t* lo16, const uint16_t* w_up, const float* R, const float* rs, const float* w_norm,
              float* mixed, uint16_t* mixed16, uint16_t* mixed_h, int64_t T, void* stream, bool r16) {
#if defined(__HIPCC__)
    // per card (#4431): a gfx11 + gfx12 layer split asks this from both; a process-wide answer made by the first card launched the gfx11 kernel on the other
    static strata::core::PerDeviceFlag<> gfx11_dev;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) { cudaGetLastError(); return false; }
    const bool gfx11 = gfx11_dev.get(dev, [](int d) {
        cudaDeviceProp p;
        return cudaGetDeviceProperties(&p, d) == cudaSuccess && strata::kernels::gfx_arch_is_gfx11_wmma(p.gcnArchName);
    });
    if (T <= 0) return false;
    if (gfx11) {
        gr_upmix_kernel<<<dim3(N / UM_D, (unsigned) ((T + UM_T - 1) / UM_T)), 512, 0, (cudaStream_t) stream>>>(
            lo16, w_up, R, rs, w_norm, mixed, mixed16, mixed_h, T);
        check("gr_upmix");
        return true;
    }
    static strata::core::PerDeviceFlag<> gfx12_dev;
    const bool gfx12 = gfx12_dev.get(dev, [](int d) {
        cudaDeviceProp p;
        return cudaGetDeviceProperties(&p, d) == cudaSuccess && strata::kernels::gfx_arch_is_gfx12_wmma(p.gcnArchName);
    });
    if (gfx12 || (strata::core::r9700_pf_fast(dev) && strata::core::r9700_pf_sub("STRATA_R9700_Q4_PF_UPMIX", true)) || (strata::core::r9700_pf_exact(dev) && strata::core::r9700_pf_sub("STRATA_R9700_Q4_PF_EXACT_UPMIX", false))) {
        static const bool upmix_d64 = strata::core::r9700_pf_sub("STRATA_R9700_Q4_PF_UPMIX_D64", false);
        if (upmix_d64) {
            const dim3 gd64(N / 64, (unsigned) ((T + 63) / 64));
            if (r16)
                gr_upmix_d64_r9700_kernel<true><<<gd64, 256, 0, (cudaStream_t) stream>>>(
                    lo16, w_up, R, rs, w_norm, mixed, mixed16, mixed_h, T);
            else
                gr_upmix_d64_r9700_kernel<false><<<gd64, 256, 0, (cudaStream_t) stream>>>(
                    lo16, w_up, R, rs, w_norm, mixed, mixed16, mixed_h, T);
            check("gr_upmix_d64_r9700");
            return true;
        }
        if (r16)
            gr_upmix_gfx12_kernel<true><<<dim3(N / UM_D, (unsigned) ((T + UM_T - 1) / UM_T)), 512, 0, (cudaStream_t) stream>>>(
                lo16, w_up, R, rs, w_norm, mixed, mixed16, mixed_h, T);
        else
            gr_upmix_gfx12_kernel<false><<<dim3(N / UM_D, (unsigned) ((T + UM_T - 1) / UM_T)), 512, 0, (cudaStream_t) stream>>>(
                lo16, w_up, R, rs, w_norm, mixed, mixed16, mixed_h, T);
        check("gr_upmix_gfx12");
        return true;
    }
    return false;
#else
    if (T <= 0 || (((uintptr_t) lo16 | (uintptr_t) w_up | (uintptr_t) R | (uintptr_t) rs | (uintptr_t) w_norm | (uintptr_t) mixed | (uintptr_t) mixed16 | (uintptr_t) mixed_h) & 15u) != 0) return false;
    static strata::core::PerDeviceFlag<> ok_dev;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) { cudaGetLastError(); return false; }
    const bool ok = ok_dev.get(dev, [](int d) {
        int major = 0;
        cudaFuncAttributes fa{};
        const bool good = cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, d) == cudaSuccess &&
                          strata::cc_major_of(major) >= 8 &&
                          cudaFuncGetAttributes(&fa, gr_upmix_cuda_kernel<false>) == cudaSuccess &&
                          fa.binaryVersion >= 80;
        if (good) {
            cudaFuncSetAttribute(gr_upmix_cuda_kernel<false>,
                                 cudaFuncAttributePreferredSharedMemoryCarveout,
                                 cudaSharedmemCarveoutMaxShared);
        }
        cudaGetLastError();
        return good;
    });
    if (!ok) return false;
    const dim3 grid(N / UC_BD, (unsigned) ((T + UC_BM - 1) / UC_BM));
#if defined(STRATA_Q4_OPT)
    if (uc_swz_on(dev)) gr_upmix_cuda_kernel<false, 8><<<grid, 256, 0, (cudaStream_t) stream>>>(lo16, w_up, R, rs, w_norm, mixed, mixed16, mixed_h, T);
    else
#endif
    gr_upmix_cuda_kernel<false, 0><<<grid, 256, 0, (cudaStream_t) stream>>>(lo16, w_up, R, rs, w_norm, mixed, mixed16, mixed_h, T);
    check("gr_upmix");
    return true;
#endif
}
bool gr_upmix_r16(const uint16_t* lo16, const uint16_t* w_up, const uint16_t* R16, const float* rs, const float* w_norm,
                  float* mixed, uint16_t* mixed16, uint16_t* mixed_h, int64_t T, void* stream) {
#if defined(__HIPCC__)
    (void) lo16; (void) w_up; (void) R16; (void) rs; (void) w_norm; (void) mixed; (void) mixed16; (void) mixed_h;
    (void) T; (void) stream;
    return false;
#else
    if (T <= 0 || (((uintptr_t) lo16 | (uintptr_t) w_up | (uintptr_t) R16 | (uintptr_t) rs | (uintptr_t) w_norm | (uintptr_t) mixed | (uintptr_t) mixed16 | (uintptr_t) mixed_h) & 15u) != 0) return false;
    static strata::core::PerDeviceFlag<> ok_dev;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) { cudaGetLastError(); return false; }
    const bool ok = ok_dev.get(dev, [](int d) {
        int major = 0;
        cudaFuncAttributes fa{};
        const bool good = cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, d) == cudaSuccess &&
                          strata::cc_major_of(major) >= 8 &&
                          cudaFuncGetAttributes(&fa, gr_upmix_cuda_kernel<true, 0>) == cudaSuccess &&
                          fa.binaryVersion >= 80 && fa.ptxVersion >= 80;
        if (good) {
            cudaFuncSetAttribute(gr_upmix_cuda_kernel<true, 0>,
                                 cudaFuncAttributePreferredSharedMemoryCarveout,
                                 cudaSharedmemCarveoutMaxShared);
        }
        cudaGetLastError();
        return good;
    });
    if (!ok) return false;
    gr_upmix_cuda_kernel<true, 0><<<dim3(N / UC_BD, (unsigned) ((T + UC_BM - 1) / UC_BM)), 256, 0, (cudaStream_t) stream>>>(
        lo16, w_up, R16, rs, w_norm, mixed, mixed16, mixed_h, T);
    check("gr_upmix_r16");
    return true;
#endif
}
#if !defined(__HIPCC__)
bool gr_upmix_fp4(const uint16_t* lo16, const uint16_t* w_up, const void* R_raw, const float* rs, const float* w_norm,
                  float* mixed, uint16_t* mixed16, uint16_t* mixed_h, uint8_t* xq, int ab_stride, int64_t T,
                  void* stream, bool r16) {
#if defined(STRATA_KERNELS_HAVE_FP4)
    if constexpr (HC != 4 || (N % UC_BD64) != 0 || (LR % UC_KC) != 0) {
        return false;
    } else {
    if (T <= 0 || !xq || (ab_stride != 48 && ab_stride != 80)) return false;
    if ((((uintptr_t) lo16 | (uintptr_t) w_up | (uintptr_t) R_raw | (uintptr_t) rs | (uintptr_t) w_norm |
          (uintptr_t) mixed | (uintptr_t) mixed16 | (uintptr_t) mixed_h | (uintptr_t) xq) & 15u) != 0)
        return false;
    static strata::core::PerDeviceFlag<> ok_dev;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) { cudaGetLastError(); return false; }
    const bool ok = ok_dev.get(dev, [](int d) {
        int ma = 0, mi = 0;
        cudaFuncAttributes fa_r16{}, fa_f32{};
        const bool good = cudaDeviceGetAttribute(&ma, cudaDevAttrComputeCapabilityMajor, d) == cudaSuccess &&
                          cudaDeviceGetAttribute(&mi, cudaDevAttrComputeCapabilityMinor, d) == cudaSuccess &&
                          strata::cc_major_of(ma) == 12 && (strata::cc_minor_of(mi) == 0 || strata::cc_minor_of(mi) == 1) &&
                          cudaFuncGetAttributes(&fa_r16, gr_upmix_fp4_cuda_kernel<true, 48>) == cudaSuccess &&
                          cudaFuncGetAttributes(&fa_f32, gr_upmix_fp4_cuda_kernel<false, 48>) == cudaSuccess &&
                          fa_r16.binaryVersion >= 120 && fa_r16.ptxVersion >= 120 &&
                          fa_f32.binaryVersion >= 120 && fa_f32.ptxVersion >= 120;
        if (good) {
            cudaFuncSetAttribute(gr_upmix_fp4_cuda_kernel<true, 48>, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
            cudaFuncSetAttribute(gr_upmix_fp4_cuda_kernel<true, 80>, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
            cudaFuncSetAttribute(gr_upmix_fp4_cuda_kernel<false, 48>, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
            cudaFuncSetAttribute(gr_upmix_fp4_cuda_kernel<false, 80>, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
        }
        cudaGetLastError();
        return good;
    });
    if (!ok) return false;
    const dim3 grid(N / UC_BD64, (unsigned) ((T + UC_BM64 - 1) / UC_BM64));
    if (r16) {
        if (ab_stride == 48)
            gr_upmix_fp4_cuda_kernel<true, 48><<<grid, 256, 0, (cudaStream_t) stream>>>(
                lo16, w_up, R_raw, rs, w_norm, mixed, mixed16, mixed_h, xq, T);
        else
            gr_upmix_fp4_cuda_kernel<true, 80><<<grid, 256, 0, (cudaStream_t) stream>>>(
                lo16, w_up, R_raw, rs, w_norm, mixed, mixed16, mixed_h, xq, T);
    } else {
        if (ab_stride == 48)
            gr_upmix_fp4_cuda_kernel<false, 48><<<grid, 256, 0, (cudaStream_t) stream>>>(
                lo16, w_up, R_raw, rs, w_norm, mixed, mixed16, mixed_h, xq, T);
        else
            gr_upmix_fp4_cuda_kernel<false, 80><<<grid, 256, 0, (cudaStream_t) stream>>>(
                lo16, w_up, R_raw, rs, w_norm, mixed, mixed16, mixed_h, xq, T);
    }
    check("gr_upmix_fp4");
    return true;
    }
#else
    (void) lo16; (void) w_up; (void) R_raw; (void) rs; (void) w_norm; (void) mixed; (void) mixed16; (void) mixed_h;
    (void) xq; (void) ab_stride; (void) T; (void) stream; (void) r16;
    return false;
#endif
}
#endif
bool is_gb10_sm121() {
#if defined(__HIPCC__)
    return false;
#else
    if (strata::qwen_defaults_026() || !strata::sm121_series()) return false;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) { (void) cudaGetLastError(); return false; }
    static strata::core::PerDeviceFlag<> gb10_dev;
    return gb10_dev.get(dev, [](int d) {
        int maj = 0, mnr = 0;
        if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, d) != cudaSuccess ||
            cudaDeviceGetAttribute(&mnr, cudaDevAttrComputeCapabilityMinor, d) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
        return strata::is_sm121(maj, mnr);
    });
#endif
}
bool pf_fuse_combine_write_on() {
    static const int env = [] {
        const char* v = std::getenv("STRATA_PF_FUSE_COMBINE_WRITE");
        if (v && v[0]) return v[0] != '0' ? 1 : 0;
#if defined(__HIPCC__)
        // #9039 piece 13 (STRATA_PF_COMBINE16=1 on HIP): alias activating fused MoE combine + HC write + norm.
        const char* c16 = std::getenv("STRATA_PF_COMBINE16");
        if (c16 && c16[0]) return c16[0] != '0' ? 1 : 0;
#endif
        return -1;
    }();
#if defined(__HIPCC__)
    if (env >= 0) return env != 0;
    return (strata::core::r9700_pf_fast() && strata::core::r9700_pf_sub("STRATA_R9700_Q4_PF_COMB_WR", true)) || (strata::core::r9700_pf_exact() && strata::core::r9700_pf_sub("STRATA_R9700_Q4_PF_EXACT_HC4", true));
#else
#ifdef STRATA_RTX30_CUDA
    return env >= 0 ? (env != 0) : (is_desktop_sm120() || is_gb10_sm121() || strata::core::rtx30_q4_active());
#else  // not STRATA_RTX30_CUDA: the base text
    return env >= 0 ? (env != 0) : (is_desktop_sm120() || is_gb10_sm121());
#endif  // STRATA_RTX30_CUDA
#endif
}
void gr_write_norm_rs(float* R, const float* bo, const float* inj, int64_t inj_ld, const float* w_norm_next, float eps,
                      float* rs, uint16_t* xn16, int64_t T, void* stream, uint16_t* xn16_lo, int64_t ldx, bool f16img, bool r16) {
    if (T <= 0) return;
    const int64_t eff_ldx = ldx ? ldx : D;
    if (r16) {
        gr_write_norm_rs_tok_kernel<false, false, false, true><<<(unsigned) T, 256, 0, (cudaStream_t) stream>>>(
            R, bo, nullptr, nullptr, nullptr, nullptr, nullptr, inj, inj_ld, w_norm_next, nullptr,
            eps, rs, xn16, xn16_lo, nullptr, eff_ldx, f16img ? 1 : 0);
        check("gr_write_norm_rs_r16");
        return;
    }
#if !defined(__HIPCC__)
    if constexpr ((N & 3) == 0) {
        if (pf_fuse_combine_write_on() && T >= 64 && (eff_ldx & 3) == 0 &&
            (((uintptr_t) R | (uintptr_t) bo | (uintptr_t) w_norm_next) & 15u) == 0 &&
            (((uintptr_t) xn16) & 7u) == 0 &&
            (xn16_lo == nullptr || (((uintptr_t) xn16_lo) & 7u) == 0)) {
            gr_write_norm_rs_tok_kernel<false, false, false, false><<<(unsigned) T, 256, 0, (cudaStream_t) stream>>>(
                R, bo, nullptr, nullptr, nullptr, nullptr, nullptr, inj, inj_ld, w_norm_next, nullptr,
                eps, rs, xn16, xn16_lo, nullptr, eff_ldx, f16img ? 1 : 0);
            check("gr_write_norm_rs_tok");
            return;
        }
    }
#endif
#if defined(__HIPCC__)
    if constexpr ((N & 3) == 0) {
        if (strata::core::r9700_pf_exact() && strata::core::r9700_pf_sub("STRATA_R9700_Q4_PF_EXACT_HC4", true) &&
            (eff_ldx & 3) == 0 && (((uintptr_t) R | (uintptr_t) bo | (uintptr_t) w_norm_next) & 15u) == 0 &&
            (xn16 == nullptr || (((uintptr_t) xn16) & 7u) == 0) &&
            (xn16_lo == nullptr || (((uintptr_t) xn16_lo) & 7u) == 0)) {
            gr_write_norm_rs_exact_tok_kernel<false><<<(unsigned) T, 256, 0, (cudaStream_t) stream>>>(
                R, bo, nullptr, nullptr, nullptr, nullptr, nullptr, inj, inj_ld, w_norm_next,
                eps, rs, xn16, xn16_lo, eff_ldx, f16img ? 1 : 0);
            check("gr_write_norm_rs_exact_tok");
            return;
        }
    }
#endif
    gr_write_norm_rs_kernel<<<(unsigned) (T * HC), 256, 0, (cudaStream_t) stream>>>(R, bo, inj, inj_ld, w_norm_next, eps,
                                                                                    rs, xn16, xn16_lo, eff_ldx,
                                                                                    f16img ? 1 : 0);
    check("gr_write_norm_rs");
}
bool gr_write_norm_rs_inject(float* R, const float* bo, const float* inj, int64_t inj_ld, const float* w_norm_next,
                             const uint16_t* w_inj_next, float eps, float* rs, uint16_t* xn16, float* inj_next_out,
                             int64_t T, void* stream, uint16_t* xn16_lo, int64_t ldx, bool f16img, bool r16) {
#if !defined(__HIPCC__)
    if (f16img) return false;
#endif
    if (T <= 0 || w_inj_next == nullptr || inj_next_out == nullptr || xn16_lo != nullptr) return false;
    const int64_t eff_ldx = ldx ? ldx : D;
    if constexpr ((N & 3) != 0) return false;
    if ((eff_ldx & 3) != 0 || (((uintptr_t) R) & (r16 ? 7u : 15u)) != 0 ||
        (((uintptr_t) bo | (uintptr_t) w_norm_next) & 15u) != 0 ||
        (((uintptr_t) xn16 | (uintptr_t) w_inj_next) & 7u) != 0) return false;
    if (r16) {
        gr_write_norm_rs_tok_kernel<true, false, false, true><<<(unsigned) T, 256, 0, (cudaStream_t) stream>>>(
            R, bo, nullptr, nullptr, nullptr, nullptr, nullptr, inj, inj_ld, w_norm_next, w_inj_next,
            eps, rs, xn16, nullptr, inj_next_out, eff_ldx, f16img ? 1 : 0);
    } else {
        gr_write_norm_rs_tok_kernel<true, false, false, false><<<(unsigned) T, 256, 0, (cudaStream_t) stream>>>(
            R, bo, nullptr, nullptr, nullptr, nullptr, nullptr, inj, inj_ld, w_norm_next, w_inj_next,
            eps, rs, xn16, nullptr, inj_next_out, eff_ldx, f16img ? 1 : 0);
    }
    check("gr_write_norm_rs_inject");
    return true;
}
bool gr_combine_f32_write_norm_rs(float* R, const float* Dm, const int32_t* slot, const float* w, const float* shared,
                                  const float* sg, const float* inj, int64_t inj_ld, const float* w_norm_next,
                                  float eps, float* rs, uint16_t* xn16, int64_t T, void* stream,
                                  uint16_t* xn16_lo, int64_t ldx, bool f16img, bool dm16, bool r16) {
    if (T <= 0) return false;
    const int64_t eff_ldx = ldx ? ldx : D;
    if constexpr ((N & 3) != 0) return false;
    if ((eff_ldx & 3) != 0 ||
        (((uintptr_t) R) & (r16 ? 7u : 15u)) != 0 ||
        (((uintptr_t) shared | (uintptr_t) w_norm_next) & 15u) != 0 ||
        (((uintptr_t) Dm) & (dm16 ? 7u : 15u)) != 0 ||
        (((uintptr_t) xn16) & 7u) != 0 || (xn16_lo != nullptr && (((uintptr_t) xn16_lo) & 7u) != 0)) return false;
    if (r16) {
        if (dm16)
            gr_write_norm_rs_tok_kernel<false, true, true, true><<<(unsigned) T, 256, 0, (cudaStream_t) stream>>>(
                R, nullptr, Dm, slot, w, shared, sg, inj, inj_ld, w_norm_next, nullptr,
                eps, rs, xn16, xn16_lo, nullptr, eff_ldx, f16img ? 1 : 0);
        else
            gr_write_norm_rs_tok_kernel<false, true, false, true><<<(unsigned) T, 256, 0, (cudaStream_t) stream>>>(
                R, nullptr, Dm, slot, w, shared, sg, inj, inj_ld, w_norm_next, nullptr,
                eps, rs, xn16, xn16_lo, nullptr, eff_ldx, f16img ? 1 : 0);
    } else if (dm16) {
        gr_write_norm_rs_tok_kernel<false, true, true, false><<<(unsigned) T, 256, 0, (cudaStream_t) stream>>>(
            R, nullptr, Dm, slot, w, shared, sg, inj, inj_ld, w_norm_next, nullptr,
            eps, rs, xn16, xn16_lo, nullptr, eff_ldx, f16img ? 1 : 0);
    } else {
#if defined(__HIPCC__)
        if (strata::core::r9700_pf_exact()) {
            gr_write_norm_rs_exact_tok_kernel<true><<<(unsigned) T, 256, 0, (cudaStream_t) stream>>>(
                R, nullptr, Dm, slot, w, shared, sg, inj, inj_ld, w_norm_next,
                eps, rs, xn16, xn16_lo, eff_ldx, f16img ? 1 : 0);
        } else
#endif
        gr_write_norm_rs_tok_kernel<false, true, false, false><<<(unsigned) T, 256, 0, (cudaStream_t) stream>>>(
            R, nullptr, Dm, slot, w, shared, sg, inj, inj_ld, w_norm_next, nullptr,
            eps, rs, xn16, xn16_lo, nullptr, eff_ldx, f16img ? 1 : 0);
    }
    check("gr_combine_f32_write_norm_rs");
    return true;
}
bool gr_combine_f32_write_norm_rs_inject(float* R, const float* Dm, const int32_t* slot, const float* w,
                                         const float* shared, const float* sg, const float* inj, int64_t inj_ld,
                                         const float* w_norm_next, const uint16_t* w_inj_next, float eps, float* rs,
                                         uint16_t* xn16, float* inj_next_out, int64_t T, void* stream,
                                         uint16_t* xn16_lo, int64_t ldx, bool f16img, bool dm16, bool r16) {
#if !defined(__HIPCC__)
    if (f16img) return false;
#endif
    if (T <= 0 || w_inj_next == nullptr || inj_next_out == nullptr || xn16_lo != nullptr) return false;
    const int64_t eff_ldx = ldx ? ldx : D;
    if constexpr ((N & 3) != 0) return false;
    if ((eff_ldx & 3) != 0 ||
        (((uintptr_t) R) & (r16 ? 7u : 15u)) != 0 ||
        (((uintptr_t) shared | (uintptr_t) w_norm_next) & 15u) != 0 ||
        (((uintptr_t) Dm) & (dm16 ? 7u : 15u)) != 0 ||
        (((uintptr_t) xn16 | (uintptr_t) w_inj_next) & 7u) != 0) return false;
    if (r16) {
        if (dm16)
            gr_write_norm_rs_tok_kernel<true, true, true, true><<<(unsigned) T, 256, 0, (cudaStream_t) stream>>>(
                R, nullptr, Dm, slot, w, shared, sg, inj, inj_ld, w_norm_next, w_inj_next,
                eps, rs, xn16, nullptr, inj_next_out, eff_ldx, f16img ? 1 : 0);
        else
            gr_write_norm_rs_tok_kernel<true, true, false, true><<<(unsigned) T, 256, 0, (cudaStream_t) stream>>>(
                R, nullptr, Dm, slot, w, shared, sg, inj, inj_ld, w_norm_next, w_inj_next,
                eps, rs, xn16, nullptr, inj_next_out, eff_ldx, f16img ? 1 : 0);
    } else if (dm16) {
        gr_write_norm_rs_tok_kernel<true, true, true, false><<<(unsigned) T, 256, 0, (cudaStream_t) stream>>>(
            R, nullptr, Dm, slot, w, shared, sg, inj, inj_ld, w_norm_next, w_inj_next,
            eps, rs, xn16, nullptr, inj_next_out, eff_ldx, f16img ? 1 : 0);
    } else {
        gr_write_norm_rs_tok_kernel<true, true, false, false><<<(unsigned) T, 256, 0, (cudaStream_t) stream>>>(
            R, nullptr, Dm, slot, w, shared, sg, inj, inj_ld, w_norm_next, w_inj_next,
            eps, rs, xn16, nullptr, inj_next_out, eff_ldx, f16img ? 1 : 0);
    }
    check("gr_combine_f32_write_norm_rs_inject");
    return true;
}
bool gr_write_cvec_norm_rs_inject(float* R, const float* bo, const float* inj, int64_t inj_ld,
                                  const float* v_l, const float* s_l, const int* on, int mode,
                                  const float* w_norm_next, const uint16_t* w_inj_next, float eps, float* rs,
                                  uint16_t* xn16, float* inj_next_out, int64_t T, void* stream,
                                  uint16_t* xn16_lo, int64_t ldx, bool f16img) {
#if !defined(__HIPCC__)
    if (f16img) return false;
#endif
    if (T <= 0 || w_inj_next == nullptr || inj_next_out == nullptr || xn16_lo != nullptr || v_l == nullptr) return false;
    const int64_t eff_ldx = ldx ? ldx : D;
    if constexpr ((N & 3) != 0) return false;
    if ((eff_ldx & 3) != 0 || (((uintptr_t) R | (uintptr_t) bo | (uintptr_t) w_norm_next | (uintptr_t) v_l) & 15u) != 0 ||
        (((uintptr_t) xn16 | (uintptr_t) w_inj_next) & 7u) != 0) return false;
    gr_write_norm_rs_tok_kernel<true, false, false, false, true><<<(unsigned) T, 256, 0, (cudaStream_t) stream>>>(
        R, bo, nullptr, nullptr, nullptr, nullptr, nullptr, inj, inj_ld, w_norm_next, w_inj_next,
        eps, rs, xn16, nullptr, inj_next_out, eff_ldx, f16img ? 1 : 0, v_l, s_l, on, mode);
    check("gr_write_cvec_norm_rs_inject");
    return true;
}
bool gr_combine_f32_write_cvec_norm_rs(float* R, const float* Dm, const int32_t* slot, const float* w,
                                       const float* shared, const float* sg, const float* inj, int64_t inj_ld,
                                       const float* v_l, const float* s_l, const int* on, int mode,
                                       const float* w_norm_next, float eps, float* rs, uint16_t* xn16,
                                       int64_t T, void* stream, uint16_t* xn16_lo, int64_t ldx,
                                       bool f16img, bool dm16) {
    if (T <= 0 || xn16_lo != nullptr || v_l == nullptr) return false;
    const int64_t eff_ldx = ldx ? ldx : D;
    if constexpr ((N & 3) != 0) return false;
    if ((eff_ldx & 3) != 0 ||
        (((uintptr_t) R | (uintptr_t) shared | (uintptr_t) w_norm_next | (uintptr_t) v_l) & 15u) != 0 ||
        (((uintptr_t) Dm) & (dm16 ? 7u : 15u)) != 0 || (((uintptr_t) xn16) & 7u) != 0) return false;
    if (dm16) {
        gr_write_norm_rs_tok_kernel<false, true, true, false, true><<<(unsigned) T, 256, 0, (cudaStream_t) stream>>>(
            R, nullptr, Dm, slot, w, shared, sg, inj, inj_ld, w_norm_next, nullptr,
            eps, rs, xn16, nullptr, nullptr, eff_ldx, f16img ? 1 : 0, v_l, s_l, on, mode);
    } else {
        gr_write_norm_rs_tok_kernel<false, true, false, false, true><<<(unsigned) T, 256, 0, (cudaStream_t) stream>>>(
            R, nullptr, Dm, slot, w, shared, sg, inj, inj_ld, w_norm_next, nullptr,
            eps, rs, xn16, nullptr, nullptr, eff_ldx, f16img ? 1 : 0, v_l, s_l, on, mode);
    }
    check("gr_combine_f32_write_cvec_norm_rs");
    return true;
}
bool gr_combine_f32_write_cvec_norm_rs_inject(float* R, const float* Dm, const int32_t* slot, const float* w,
                                              const float* shared, const float* sg, const float* inj, int64_t inj_ld,
                                              const float* v_l, const float* s_l, const int* on, int mode,
                                              const float* w_norm_next, const uint16_t* w_inj_next, float eps, float* rs,
                                              uint16_t* xn16, float* inj_next_out, int64_t T, void* stream,
                                              uint16_t* xn16_lo, int64_t ldx, bool f16img, bool dm16) {
#if !defined(__HIPCC__)
    if (f16img) return false;
#endif
    if (T <= 0 || w_inj_next == nullptr || inj_next_out == nullptr || xn16_lo != nullptr || v_l == nullptr) return false;
    const int64_t eff_ldx = ldx ? ldx : D;
    if constexpr ((N & 3) != 0) return false;
    if ((eff_ldx & 3) != 0 ||
        (((uintptr_t) R | (uintptr_t) shared | (uintptr_t) w_norm_next | (uintptr_t) v_l) & 15u) != 0 ||
        (((uintptr_t) Dm) & (dm16 ? 7u : 15u)) != 0 ||
        (((uintptr_t) xn16 | (uintptr_t) w_inj_next) & 7u) != 0) return false;
    if (dm16) {
        gr_write_norm_rs_tok_kernel<true, true, true, false, true><<<(unsigned) T, 256, 0, (cudaStream_t) stream>>>(
            R, nullptr, Dm, slot, w, shared, sg, inj, inj_ld, w_norm_next, w_inj_next,
            eps, rs, xn16, nullptr, inj_next_out, eff_ldx, f16img ? 1 : 0, v_l, s_l, on, mode);
    } else {
        gr_write_norm_rs_tok_kernel<true, true, false, false, true><<<(unsigned) T, 256, 0, (cudaStream_t) stream>>>(
            R, nullptr, Dm, slot, w, shared, sg, inj, inj_ld, w_norm_next, w_inj_next,
            eps, rs, xn16, nullptr, inj_next_out, eff_ldx, f16img ? 1 : 0, v_l, s_l, on, mode);
    }
    check("gr_combine_f32_write_cvec_norm_rs_inject");
    return true;
}
bool gr_combine_f16_write_norm_rs(float* R, const uint16_t* Dm16, const int32_t* slot, const float* w, const float* shared,
                                  const float* sg, const float* inj, int64_t inj_ld, const float* w_norm_next,
                                  float eps, float* rs, uint16_t* xn16, int64_t T, void* stream,
                                  uint16_t* xn16_lo, int64_t ldx, bool f16img) {
#if defined(STRATA_HIP_GFX906)
    (void) R; (void) Dm16; (void) slot; (void) w; (void) shared; (void) sg; (void) inj; (void) inj_ld;
    (void) w_norm_next; (void) eps; (void) rs; (void) xn16; (void) T; (void) stream; (void) xn16_lo; (void) ldx; (void) f16img;
    return false;
#else
    if (T <= 0) return false;
    const int64_t eff_ldx = ldx ? ldx : D;
    if constexpr ((N & 3) != 0) return false;
    if ((eff_ldx & 3) != 0 || (((uintptr_t) R | (uintptr_t) shared | (uintptr_t) w_norm_next) & 15u) != 0 ||
        (((uintptr_t) Dm16 | (uintptr_t) xn16) & 7u) != 0 || (xn16_lo != nullptr && (((uintptr_t) xn16_lo) & 7u) != 0)) return false;
    gr_write_norm_rs_tok_kernel<false, true, true><<<(unsigned) T, 256, 0, (cudaStream_t) stream>>>(
        R, nullptr, Dm16, slot, w, shared, sg, inj, inj_ld, w_norm_next, nullptr,
        eps, rs, xn16, xn16_lo, nullptr, eff_ldx, f16img ? 1 : 0);
    check("gr_combine_f16_write_norm_rs");
    return true;
#endif
}
bool gr_combine_f16_write_norm_rs_inject(float* R, const uint16_t* Dm16, const int32_t* slot, const float* w,
                                         const float* shared, const float* sg, const float* inj, int64_t inj_ld,
                                         const float* w_norm_next, const uint16_t* w_inj_next, float eps, float* rs,
                                         uint16_t* xn16, float* inj_next_out, int64_t T, void* stream,
                                         uint16_t* xn16_lo, int64_t ldx, bool f16img) {
#if defined(STRATA_HIP_GFX906)
    (void) R; (void) Dm16; (void) slot; (void) w; (void) shared; (void) sg; (void) inj; (void) inj_ld;
    (void) w_norm_next; (void) w_inj_next; (void) eps; (void) rs; (void) xn16; (void) inj_next_out; (void) T;
    (void) stream; (void) xn16_lo; (void) ldx; (void) f16img;
    return false;
#else
    if (T <= 0 || w_inj_next == nullptr || inj_next_out == nullptr || f16img || xn16_lo != nullptr) return false;
    const int64_t eff_ldx = ldx ? ldx : D;
    if constexpr ((N & 3) != 0) return false;
    if ((eff_ldx & 3) != 0 || (((uintptr_t) R | (uintptr_t) shared | (uintptr_t) w_norm_next) & 15u) != 0 ||
        (((uintptr_t) Dm16 | (uintptr_t) xn16 | (uintptr_t) w_inj_next) & 7u) != 0) return false;
    gr_write_norm_rs_tok_kernel<true, true, true><<<(unsigned) T, 256, 0, (cudaStream_t) stream>>>(
        R, nullptr, Dm16, slot, w, shared, sg, inj, inj_ld, w_norm_next, w_inj_next,
        eps, rs, xn16, nullptr, inj_next_out, eff_ldx, 0);
    check("gr_combine_f16_write_norm_rs_inject");
    return true;
#endif
}
void gr_f32_to_r16(const float* R, uint16_t* R16, int64_t n, void* stream) {
#if defined(__HIPCC__)
    (void) R; (void) R16; (void) n; (void) stream;
#else
    if (n <= 0) return;
    gr_f32_to_r16_kernel<<<blocks_for(n / 4), 256, 0, (cudaStream_t) stream>>>(
        reinterpret_cast<const float4*>(R), reinterpret_cast<uint2*>(R16), n / 4);
    check("gr_f32_to_r16");
#endif
}
void gr_r16_to_f32(const uint16_t* R16, float* R, int64_t n, void* stream) {
#if defined(__HIPCC__)
    (void) R16; (void) R; (void) n; (void) stream;
#else
    if (n <= 0) return;
    gr_r16_to_f32_kernel<<<blocks_for(n / 4), 256, 0, (cudaStream_t) stream>>>(
        reinterpret_cast<const uint2*>(R16), reinterpret_cast<float4*>(R), n / 4);
    check("gr_r16_to_f32");
#endif
}
void gr_r16_tap_rows(const uint16_t* R16, float* out, int64_t out_stride, int64_t n_embd, int hc, int rows, void* stream) {
#if defined(__HIPCC__)
    (void) R16; (void) out; (void) out_stride; (void) n_embd; (void) hc; (void) rows; (void) stream;
#else
    if (rows <= 0) return;
    gr_r16_tap_rows_kernel<<<dim3((unsigned) ((n_embd + 255) / 256), (unsigned) rows), 256, 0, (cudaStream_t) stream>>>(
        R16, out, out_stride, n_embd, hc);
    check("gr_r16_tap_rows");
#endif
}
void gr_norm_rs_r16(const uint16_t* R16, const float* w_norm, float eps, float* rs, uint16_t* xn16, int64_t T,
                    void* stream, int64_t ldx, bool f16img) {
#if defined(__HIPCC__)
    (void) R16; (void) w_norm; (void) eps; (void) rs; (void) xn16; (void) T; (void) stream; (void) ldx; (void) f16img;
#else
    if (T <= 0) return;
    gr_norm_rs_r16_kernel<<<(unsigned) (T * HC), 256, 0, (cudaStream_t) stream>>>(
        R16, w_norm, eps, rs, xn16, ldx > 0 ? ldx : D, f16img ? 1 : 0);
    check("gr_norm_rs_r16");
#endif
}
void gr_mix_r_r16(const uint16_t* R16, const float* rs, const float* w_norm, const float* gated, float* mixed,
                  uint16_t* mixed16, int64_t T, void* stream, uint16_t* mixed_h) {
#if defined(__HIPCC__)
    (void) R16; (void) rs; (void) w_norm; (void) gated; (void) mixed; (void) mixed16; (void) T; (void) stream; (void) mixed_h;
#else
    if (T <= 0) return;
    gr_mix_r_r16_kernel<<<blocks_for(T * N), 256, 0, (cudaStream_t) stream>>>(
        R16, rs, w_norm, gated, mixed, mixed16, T, mixed_h);
    check("gr_mix_r_r16");
#endif
}
void gr_write_r16(uint16_t* R16, const float* bo, const float* inj, int64_t inj_ld, int64_t T, void* stream) {
#if defined(__HIPCC__)
    (void) R16; (void) bo; (void) inj; (void) inj_ld; (void) T; (void) stream;
#else
    if (T <= 0) return;
    gr_write_r16_kernel<<<blocks_for(T * D), 256, 0, (cudaStream_t) stream>>>(R16, bo, inj, inj_ld, T);
    check("gr_write_r16");
#endif
}
#if !defined(__HIPCC__)
static inline bool pf_hc_write_v8_on() {
    const char* v = std::getenv("STRATA_PF_HC_WRITE_V8");
    return v != nullptr && v[0] != '\0' && std::strcmp(v, "0") != 0;
}
#endif
bool gr_write_norm_rs_r16(uint16_t* R16, const float* bo, const float* inj, int64_t inj_ld, const float* w_norm_next,
                          float eps, float* rs, uint16_t* xn16, int64_t T, void* stream, int64_t ldx) {
#if defined(__HIPCC__)
    (void) R16; (void) bo; (void) inj; (void) inj_ld; (void) w_norm_next; (void) eps; (void) rs; (void) xn16; (void) T; (void) stream; (void) ldx;
    return false;
#else
    if (T <= 0) return false;
    const int64_t eff_ldx = ldx ? ldx : D;
    if constexpr ((N & 3) != 0) return false;
    if ((eff_ldx & 3) != 0 || (((uintptr_t) bo | (uintptr_t) w_norm_next) & 15u) != 0 || (((uintptr_t) R16 | (uintptr_t) xn16) & 7u) != 0) return false;
    if constexpr (N == 2048) {
        if (pf_hc_write_v8_on() && (eff_ldx & 7) == 0 && (((uintptr_t) R16 | (uintptr_t) xn16) & 15u) == 0) {
            gr_write_norm_rs_r16_v8_tok_kernel<false, false, false><<<(unsigned) T, 256, 0, (cudaStream_t) stream>>>(
                R16, bo, nullptr, nullptr, nullptr, nullptr, nullptr, inj, inj_ld, w_norm_next, nullptr, eps, rs, xn16, nullptr, eff_ldx);
            check("gr_write_norm_rs_r16_v8");
            return true;
        }
    }
    gr_write_norm_rs_r16_tok_kernel<false, false, false><<<(unsigned) T, 256, 0, (cudaStream_t) stream>>>(
        R16, bo, nullptr, nullptr, nullptr, nullptr, nullptr, inj, inj_ld, w_norm_next, nullptr, eps, rs, xn16, nullptr, eff_ldx);
    check("gr_write_norm_rs_r16");
    return true;
#endif
}
bool gr_write_norm_rs_r16_inject(uint16_t* R16, const float* bo, const float* inj, int64_t inj_ld, const float* w_norm_next,
                                 const uint16_t* w_inj_next, float eps, float* rs, uint16_t* xn16, float* inj_next_out,
                                 int64_t T, void* stream, int64_t ldx) {
#if defined(__HIPCC__)
    (void) R16; (void) bo; (void) inj; (void) inj_ld; (void) w_norm_next; (void) w_inj_next; (void) eps; (void) rs; (void) xn16; (void) inj_next_out; (void) T; (void) stream; (void) ldx;
    return false;
#else
    if (T <= 0 || w_inj_next == nullptr || inj_next_out == nullptr) return false;
    const int64_t eff_ldx = ldx ? ldx : D;
    if constexpr ((N & 3) != 0) return false;
    if ((eff_ldx & 3) != 0 || (((uintptr_t) bo | (uintptr_t) w_norm_next) & 15u) != 0 ||
        (((uintptr_t) R16 | (uintptr_t) xn16 | (uintptr_t) w_inj_next) & 7u) != 0) return false;
    if constexpr (N == 2048) {
        if (pf_hc_write_v8_on() && (eff_ldx & 7) == 0 && (((uintptr_t) R16 | (uintptr_t) xn16 | (uintptr_t) w_inj_next) & 15u) == 0) {
            gr_write_norm_rs_r16_v8_tok_kernel<true, false, false><<<(unsigned) T, 256, 0, (cudaStream_t) stream>>>(
                R16, bo, nullptr, nullptr, nullptr, nullptr, nullptr, inj, inj_ld, w_norm_next, w_inj_next, eps, rs, xn16, inj_next_out, eff_ldx);
            check("gr_write_norm_rs_r16_inject_v8");
            return true;
        }
    }
    gr_write_norm_rs_r16_tok_kernel<true, false, false><<<(unsigned) T, 256, 0, (cudaStream_t) stream>>>(
        R16, bo, nullptr, nullptr, nullptr, nullptr, nullptr, inj, inj_ld, w_norm_next, w_inj_next, eps, rs, xn16, inj_next_out, eff_ldx);
    check("gr_write_norm_rs_r16_inject");
    return true;
#endif
}
bool gr_combine_f32_write_norm_rs_r16(uint16_t* R16, const float* Dm, const int32_t* slot, const float* w, const float* shared,
                                      const float* sg, const float* inj, int64_t inj_ld, const float* w_norm_next,
                                      float eps, float* rs, uint16_t* xn16, int64_t T, void* stream, int64_t ldx) {
#if defined(__HIPCC__)
    (void) R16; (void) Dm; (void) slot; (void) w; (void) shared; (void) sg; (void) inj; (void) inj_ld; (void) w_norm_next; (void) eps; (void) rs; (void) xn16; (void) T; (void) stream; (void) ldx;
    return false;
#else
    if (T <= 0) return false;
    const int64_t eff_ldx = ldx ? ldx : D;
    if constexpr ((N & 3) != 0) return false;
    if ((eff_ldx & 3) != 0 || (((uintptr_t) Dm | (uintptr_t) shared | (uintptr_t) w_norm_next) & 15u) != 0 ||
        (((uintptr_t) R16 | (uintptr_t) xn16) & 7u) != 0) return false;
    if constexpr (N == 2048) {
        if (pf_hc_write_v8_on() && (eff_ldx & 7) == 0 && (((uintptr_t) R16 | (uintptr_t) xn16) & 15u) == 0) {
            gr_write_norm_rs_r16_v8_tok_kernel<false, true, false><<<(unsigned) T, 256, 0, (cudaStream_t) stream>>>(
                R16, nullptr, Dm, slot, w, shared, sg, inj, inj_ld, w_norm_next, nullptr, eps, rs, xn16, nullptr, eff_ldx);
            check("gr_combine_f32_write_norm_rs_r16_v8");
            return true;
        }
    }
    gr_write_norm_rs_r16_tok_kernel<false, true, false><<<(unsigned) T, 256, 0, (cudaStream_t) stream>>>(
        R16, nullptr, Dm, slot, w, shared, sg, inj, inj_ld, w_norm_next, nullptr, eps, rs, xn16, nullptr, eff_ldx);
    check("gr_combine_f32_write_norm_rs_r16");
    return true;
#endif
}
bool gr_combine_f32_write_norm_rs_r16_inject(uint16_t* R16, const float* Dm, const int32_t* slot, const float* w,
                                             const float* shared, const float* sg, const float* inj, int64_t inj_ld,
                                             const float* w_norm_next, const uint16_t* w_inj_next, float eps, float* rs,
                                             uint16_t* xn16, float* inj_next_out, int64_t T, void* stream, int64_t ldx) {
#if defined(__HIPCC__)
    (void) R16; (void) Dm; (void) slot; (void) w; (void) shared; (void) sg; (void) inj; (void) inj_ld; (void) w_norm_next; (void) w_inj_next; (void) eps; (void) rs; (void) xn16; (void) inj_next_out; (void) T; (void) stream; (void) ldx;
    return false;
#else
    if (T <= 0 || w_inj_next == nullptr || inj_next_out == nullptr) return false;
    const int64_t eff_ldx = ldx ? ldx : D;
    if constexpr ((N & 3) != 0) return false;
    if ((eff_ldx & 3) != 0 || (((uintptr_t) Dm | (uintptr_t) shared | (uintptr_t) w_norm_next) & 15u) != 0 ||
        (((uintptr_t) R16 | (uintptr_t) xn16 | (uintptr_t) w_inj_next) & 7u) != 0) return false;
    if constexpr (N == 2048) {
        if (pf_hc_write_v8_on() && (eff_ldx & 7) == 0 && (((uintptr_t) R16 | (uintptr_t) xn16 | (uintptr_t) w_inj_next) & 15u) == 0) {
            gr_write_norm_rs_r16_v8_tok_kernel<true, true, false><<<(unsigned) T, 256, 0, (cudaStream_t) stream>>>(
                R16, nullptr, Dm, slot, w, shared, sg, inj, inj_ld, w_norm_next, w_inj_next, eps, rs, xn16, inj_next_out, eff_ldx);
            check("gr_combine_f32_write_norm_rs_r16_inject_v8");
            return true;
        }
    }
    gr_write_norm_rs_r16_tok_kernel<true, true, false><<<(unsigned) T, 256, 0, (cudaStream_t) stream>>>(
        R16, nullptr, Dm, slot, w, shared, sg, inj, inj_ld, w_norm_next, w_inj_next, eps, rs, xn16, inj_next_out, eff_ldx);
    check("gr_combine_f32_write_norm_rs_r16_inject");
    return true;
#endif
}
bool gr_combine_f16_write_norm_rs_r16(uint16_t* R16, const uint16_t* Dm16, const int32_t* slot, const float* w, const float* shared,
                                      const float* sg, const float* inj, int64_t inj_ld, const float* w_norm_next,
                                      float eps, float* rs, uint16_t* xn16, int64_t T, void* stream, int64_t ldx) {
#if defined(__HIPCC__)
    (void) R16; (void) Dm16; (void) slot; (void) w; (void) shared; (void) sg; (void) inj; (void) inj_ld; (void) w_norm_next; (void) eps; (void) rs; (void) xn16; (void) T; (void) stream; (void) ldx;
    return false;
#else
    if (T <= 0) return false;
    const int64_t eff_ldx = ldx ? ldx : D;
    if constexpr ((N & 3) != 0) return false;
    if ((eff_ldx & 3) != 0 || (((uintptr_t) shared | (uintptr_t) w_norm_next) & 15u) != 0 ||
        (((uintptr_t) R16 | (uintptr_t) Dm16 | (uintptr_t) xn16) & 7u) != 0) return false;
    if constexpr (N == 2048) {
        if (pf_hc_write_v8_on() && (eff_ldx & 7) == 0 && (((uintptr_t) R16 | (uintptr_t) Dm16 | (uintptr_t) xn16) & 15u) == 0) {
            gr_write_norm_rs_r16_v8_tok_kernel<false, true, true><<<(unsigned) T, 256, 0, (cudaStream_t) stream>>>(
                R16, nullptr, Dm16, slot, w, shared, sg, inj, inj_ld, w_norm_next, nullptr, eps, rs, xn16, nullptr, eff_ldx);
            check("gr_combine_f16_write_norm_rs_r16_v8");
            return true;
        }
    }
    gr_write_norm_rs_r16_tok_kernel<false, true, true><<<(unsigned) T, 256, 0, (cudaStream_t) stream>>>(
        R16, nullptr, Dm16, slot, w, shared, sg, inj, inj_ld, w_norm_next, nullptr, eps, rs, xn16, nullptr, eff_ldx);
    check("gr_combine_f16_write_norm_rs_r16");
    return true;
#endif
}
bool gr_combine_f16_write_norm_rs_r16_inject(uint16_t* R16, const uint16_t* Dm16, const int32_t* slot, const float* w,
                                             const float* shared, const float* sg, const float* inj, int64_t inj_ld,
                                             const float* w_norm_next, const uint16_t* w_inj_next, float eps, float* rs,
                                             uint16_t* xn16, float* inj_next_out, int64_t T, void* stream, int64_t ldx) {
#if defined(__HIPCC__)
    (void) R16; (void) Dm16; (void) slot; (void) w; (void) shared; (void) sg; (void) inj; (void) inj_ld; (void) w_norm_next; (void) w_inj_next; (void) eps; (void) rs; (void) xn16; (void) inj_next_out; (void) T; (void) stream; (void) ldx;
    return false;
#else
    if (T <= 0 || w_inj_next == nullptr || inj_next_out == nullptr) return false;
    const int64_t eff_ldx = ldx ? ldx : D;
    if constexpr ((N & 3) != 0) return false;
    if ((eff_ldx & 3) != 0 || (((uintptr_t) shared | (uintptr_t) w_norm_next) & 15u) != 0 ||
        (((uintptr_t) R16 | (uintptr_t) Dm16 | (uintptr_t) xn16 | (uintptr_t) w_inj_next) & 7u) != 0) return false;
    if constexpr (N == 2048) {
        if (pf_hc_write_v8_on() && (eff_ldx & 7) == 0 &&
            (((uintptr_t) R16 | (uintptr_t) Dm16 | (uintptr_t) xn16 | (uintptr_t) w_inj_next) & 15u) == 0) {
            gr_write_norm_rs_r16_v8_tok_kernel<true, true, true><<<(unsigned) T, 256, 0, (cudaStream_t) stream>>>(
                R16, nullptr, Dm16, slot, w, shared, sg, inj, inj_ld, w_norm_next, w_inj_next, eps, rs, xn16, inj_next_out, eff_ldx);
            check("gr_combine_f16_write_norm_rs_r16_inject_v8");
            return true;
        }
    }
    gr_write_norm_rs_r16_tok_kernel<true, true, true><<<(unsigned) T, 256, 0, (cudaStream_t) stream>>>(
        R16, nullptr, Dm16, slot, w, shared, sg, inj, inj_ld, w_norm_next, w_inj_next, eps, rs, xn16, inj_next_out, eff_ldx);
    check("gr_combine_f16_write_norm_rs_r16_inject");
    return true;
#endif
}
#if !defined(__HIPCC__)
static bool gr_xnfp8_dev_ok() {
    static strata::core::PerDeviceFlag<> ok_dev;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) { cudaGetLastError(); return false; }
    return ok_dev.get(dev, [](int d) {
        int ma = 0, mi = 0;
        cudaFuncAttributes fa{};
        const bool good = cudaDeviceGetAttribute(&ma, cudaDevAttrComputeCapabilityMajor, d) == cudaSuccess &&
                          cudaDeviceGetAttribute(&mi, cudaDevAttrComputeCapabilityMinor, d) == cudaSuccess &&
                          strata::cc_of(ma, mi) >= 89 &&
                          cudaFuncGetAttributes(&fa, gr_write_norm_rs_r16_tok_kernel<true, false, false, true>) == cudaSuccess &&
                          fa.binaryVersion >= 89 && fa.ptxVersion >= 89;
        cudaGetLastError();
        return good;
    });
}
static bool gr_xnfp8_v8_dev_ok() {
    if constexpr (N != 2048) {
        return false;
    } else {
        static strata::core::PerDeviceFlag<> ok_dev;
        int dev = 0;
        if (cudaGetDevice(&dev) != cudaSuccess) { cudaGetLastError(); return false; }
        return ok_dev.get(dev, [](int d) {
            int ma = 0, mi = 0;
            cudaFuncAttributes fa{};
            const bool good = cudaDeviceGetAttribute(&ma, cudaDevAttrComputeCapabilityMajor, d) == cudaSuccess &&
                              cudaDeviceGetAttribute(&mi, cudaDevAttrComputeCapabilityMinor, d) == cudaSuccess &&
                              strata::cc_of(ma, mi) >= 89 &&
                              cudaFuncGetAttributes(&fa, gr_write_norm_rs_r16_v8_tok_kernel<true, false, false, true>) == cudaSuccess &&
                              fa.binaryVersion >= 89 && fa.ptxVersion >= 89;
            cudaGetLastError();
            return good;
        });
    }
}
#endif
bool gr_write_norm_rs_r16_inject_xnfp8(uint16_t* R16, const float* bo, const float* inj, int64_t inj_ld,
                                       const float* w_norm_next, const uint16_t* w_inj_next, float eps, float* rs,
                                       uint8_t* xn_fp8, uint8_t* xn_sf, float* inj_next_out, int64_t T, void* stream) {
#if defined(__HIPCC__)
    (void) R16; (void) bo; (void) inj; (void) inj_ld; (void) w_norm_next; (void) w_inj_next; (void) eps; (void) rs;
    (void) xn_fp8; (void) xn_sf; (void) inj_next_out; (void) T; (void) stream;
    return false;
#else
    if constexpr ((N & 31) != 0 || ((D / 32) & 3) != 0) return false;
    if (T <= 0 || !w_inj_next || !inj_next_out || !xn_fp8 || !xn_sf || !gr_xnfp8_dev_ok()) return false;
    if ((((uintptr_t) bo | (uintptr_t) w_norm_next) & 15u) != 0 ||
        (((uintptr_t) R16 | (uintptr_t) w_inj_next) & 7u) != 0 ||
        (((uintptr_t) xn_fp8 | (uintptr_t) xn_sf) & 15u) != 0) return false;
    const int64_t T_al_up = (T + 15) & ~15ll;
    const int64_t T_pad = (T + 127) & ~127ll;
    if constexpr (N == 2048) {
        if (pf_hc_write_v8_on() && gr_xnfp8_v8_dev_ok() && (((uintptr_t) R16 | (uintptr_t) w_inj_next) & 15u) == 0) {
            gr_write_norm_rs_r16_v8_tok_kernel<true, false, false, true><<<(unsigned) T_pad, 256, 0, (cudaStream_t) stream>>>(
                R16, bo, nullptr, nullptr, nullptr, nullptr, nullptr, inj, inj_ld, w_norm_next, w_inj_next, eps, rs, nullptr,
                inj_next_out, D, xn_fp8, xn_sf, T, T_al_up);
            check("gr_write_norm_rs_r16_inject_xnfp8_v8");
            return true;
        }
    }
    gr_write_norm_rs_r16_tok_kernel<true, false, false, true><<<(unsigned) T_pad, 256, 0, (cudaStream_t) stream>>>(
        R16, bo, nullptr, nullptr, nullptr, nullptr, nullptr, inj, inj_ld, w_norm_next, w_inj_next, eps, rs, nullptr,
        inj_next_out, D, xn_fp8, xn_sf, T, T_al_up);
    check("gr_write_norm_rs_r16_inject_xnfp8");
    return true;
#endif
}
bool gr_combine_f16_write_norm_rs_r16_inject_xnfp8(uint16_t* R16, const uint16_t* Dm16, const int32_t* slot,
                                                   const float* w, const float* shared, const float* sg,
                                                   const float* inj, int64_t inj_ld, const float* w_norm_next,
                                                   const uint16_t* w_inj_next, float eps, float* rs, uint8_t* xn_fp8,
                                                   uint8_t* xn_sf, float* inj_next_out, int64_t T, void* stream) {
#if defined(__HIPCC__)
    (void) R16; (void) Dm16; (void) slot; (void) w; (void) shared; (void) sg; (void) inj; (void) inj_ld;
    (void) w_norm_next; (void) w_inj_next; (void) eps; (void) rs; (void) xn_fp8; (void) xn_sf; (void) inj_next_out;
    (void) T; (void) stream;
    return false;
#else
    if constexpr ((N & 31) != 0 || ((D / 32) & 3) != 0) return false;
    if (T <= 0 || !w_inj_next || !inj_next_out || !xn_fp8 || !xn_sf || !gr_xnfp8_dev_ok()) return false;
    if ((((uintptr_t) shared | (uintptr_t) w_norm_next) & 15u) != 0 ||
        (((uintptr_t) R16 | (uintptr_t) Dm16 | (uintptr_t) w_inj_next) & 7u) != 0 ||
        (((uintptr_t) xn_fp8 | (uintptr_t) xn_sf) & 15u) != 0) return false;
    const int64_t T_al_up = (T + 15) & ~15ll;
    const int64_t T_pad = (T + 127) & ~127ll;
    if constexpr (N == 2048) {
        if (pf_hc_write_v8_on() && gr_xnfp8_v8_dev_ok() &&
            (((uintptr_t) R16 | (uintptr_t) Dm16 | (uintptr_t) w_inj_next) & 15u) == 0) {
            gr_write_norm_rs_r16_v8_tok_kernel<true, true, true, true><<<(unsigned) T_pad, 256, 0, (cudaStream_t) stream>>>(
                R16, nullptr, Dm16, slot, w, shared, sg, inj, inj_ld, w_norm_next, w_inj_next, eps, rs, nullptr,
                inj_next_out, D, xn_fp8, xn_sf, T, T_al_up);
            check("gr_combine_f16_write_norm_rs_r16_inject_xnfp8_v8");
            return true;
        }
    }
    gr_write_norm_rs_r16_tok_kernel<true, true, true, true><<<(unsigned) T_pad, 256, 0, (cudaStream_t) stream>>>(
        R16, nullptr, Dm16, slot, w, shared, sg, inj, inj_ld, w_norm_next, w_inj_next, eps, rs, nullptr,
        inj_next_out, D, xn_fp8, xn_sf, T, T_al_up);
    check("gr_combine_f16_write_norm_rs_r16_inject_xnfp8");
    return true;
#endif
}
bool gr_combine_f32_write_norm_rs_r16_inject_xnfp8(uint16_t* R16, const float* Dm, const int32_t* slot,
                                                   const float* w, const float* shared, const float* sg,
                                                   const float* inj, int64_t inj_ld, const float* w_norm_next,
                                                   const uint16_t* w_inj_next, float eps, float* rs, uint8_t* xn_fp8,
                                                   uint8_t* xn_sf, float* inj_next_out, int64_t T, void* stream) {
#if defined(__HIPCC__)
    (void) R16; (void) Dm; (void) slot; (void) w; (void) shared; (void) sg; (void) inj; (void) inj_ld;
    (void) w_norm_next; (void) w_inj_next; (void) eps; (void) rs; (void) xn_fp8; (void) xn_sf; (void) inj_next_out;
    (void) T; (void) stream;
    return false;
#else
    if constexpr ((N & 31) != 0 || ((D / 32) & 3) != 0) return false;
    if (T <= 0 || !w_inj_next || !inj_next_out || !xn_fp8 || !xn_sf || !gr_xnfp8_dev_ok()) return false;
    if ((((uintptr_t) Dm | (uintptr_t) shared | (uintptr_t) w_norm_next) & 15u) != 0 ||
        (((uintptr_t) R16 | (uintptr_t) w_inj_next) & 7u) != 0 ||
        (((uintptr_t) xn_fp8 | (uintptr_t) xn_sf) & 15u) != 0) return false;
    const int64_t T_al_up = (T + 15) & ~15ll;
    const int64_t T_pad = (T + 127) & ~127ll;
    if constexpr (N == 2048) {
        if (pf_hc_write_v8_on() && gr_xnfp8_v8_dev_ok() && (((uintptr_t) R16 | (uintptr_t) w_inj_next) & 15u) == 0) {
            gr_write_norm_rs_r16_v8_tok_kernel<true, true, false, true><<<(unsigned) T_pad, 256, 0, (cudaStream_t) stream>>>(
                R16, nullptr, Dm, slot, w, shared, sg, inj, inj_ld, w_norm_next, w_inj_next, eps, rs, nullptr,
                inj_next_out, D, xn_fp8, xn_sf, T, T_al_up);
            check("gr_combine_f32_write_norm_rs_r16_inject_xnfp8_v8");
            return true;
        }
    }
    gr_write_norm_rs_r16_tok_kernel<true, true, false, true><<<(unsigned) T_pad, 256, 0, (cudaStream_t) stream>>>(
        R16, nullptr, Dm, slot, w, shared, sg, inj, inj_ld, w_norm_next, w_inj_next, eps, rs, nullptr,
        inj_next_out, D, xn_fp8, xn_sf, T, T_al_up);
    check("gr_combine_f32_write_norm_rs_r16_inject_xnfp8");
    return true;
#endif
}
void gr_write_cvec_norm_rs(float* R, const float* bo, const float* inj, int64_t inj_ld, const float* v_l,
                           const float* s_l, const int* on, int mode, const float* w_norm_next, float eps, float* rs,
                           uint16_t* xn16, int64_t T, void* stream, uint16_t* xn16_lo, int64_t ldx, bool f16img) {
    gr_write_cvec_norm_rs_kernel<<<(unsigned) (T * HC), 256, 0, (cudaStream_t) stream>>>(
        R, bo, inj, inj_ld, v_l, s_l, on, mode, w_norm_next, eps, rs, xn16, xn16_lo, ldx > 0 ? ldx : D, f16img ? 1 : 0);
    check("gr_write_cvec_norm_rs");
}
#if defined(STRATA_HIP_GFX906)
namespace {
constexpr int kInjTok = 4;
__device__ __forceinline__ void inj4_acc(uint4 xv, const uint4 (&wv)[4], float (&acc)[4], int f16x) {
    const uint32_t xu[4] = {xv.x, xv.y, xv.z, xv.w};
    float xf[8];
#pragma unroll
    for (int b = 0; b < 4; ++b) {
        if (f16x) {
            xf[2 * b] = __half2float(__ushort_as_half((uint16_t) (xu[b] & 0xffffu)));
            xf[2 * b + 1] = __half2float(__ushort_as_half((uint16_t) (xu[b] >> 16)));
        } else {
            xf[2 * b] = __uint_as_float(xu[b] << 16);
            xf[2 * b + 1] = __uint_as_float(xu[b] & 0xffff0000u);
        }
    }
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        const uint32_t wu[4] = {wv[c].x, wv[c].y, wv[c].z, wv[c].w};
        float a = acc[c];
#pragma unroll
        for (int b = 0; b < 4; ++b) {
            a = __fmaf_rn(xf[2 * b], __uint_as_float(wu[b] << 16), a);
            a = __fmaf_rn(xf[2 * b + 1], __uint_as_float(wu[b] & 0xffff0000u), a);
        }
        acc[c] = a;
    }
}
__global__ void __launch_bounds__(256, 2)
gr_inject4_kernel(const uint16_t* __restrict__ x, int64_t ldx, const uint16_t* __restrict__ w,
                  float* __restrict__ y, int64_t T) {
    const int tid = threadIdx.x;
    const int lane = tid & 63, wave = tid >> 6;
    const int f16x = g_act_f16 ? 1 : 0;
    const int64_t u4 = (int64_t) wave * 256 + lane;
    const int64_t t0 = (int64_t) blockIdx.x * kInjTok;
    const int64_t tlast = T - 1;
    float acc[kInjTok][4];
#pragma unroll
    for (int tt = 0; tt < kInjTok; ++tt)
#pragma unroll
        for (int c = 0; c < 4; ++c) acc[tt][c] = 0.0f;
#pragma unroll 1
    for (int j = 0; j < 4; ++j) {
        uint4 wv[4];
#pragma unroll
        for (int c = 0; c < 4; ++c)
            wv[c] = reinterpret_cast<const uint4*>(w + (size_t) c * 8192)[u4 + j * 64];
#pragma unroll
        for (int tt = 0; tt < kInjTok; ++tt) {
            const int64_t tok = t0 + tt < T ? t0 + tt : tlast;
            const uint4 xv = reinterpret_cast<const uint4*>(x + tok * ldx)[u4 + j * 64];
            inj4_acc(xv, wv, acc[tt], f16x);
        }
    }
    __shared__ float part[4][kInjTok * 4];
#pragma unroll
    for (int i = 0; i < kInjTok * 4; ++i) {
        float v = acc[i >> 2][i & 3];
#pragma unroll
        for (int o = 32; o > 0; o >>= 1) v += __shfl_down(v, o, 64);
        if (lane == 0) part[wave][i] = v;
    }
    __syncthreads();
    if (tid < kInjTok * 4) {
        const int tt = tid >> 2, c = tid & 3;
        if (t0 + tt < T)
            y[(t0 + tt) * 4 + c] = (part[0][tid] + part[1][tid]) + (part[2][tid] + part[3][tid]);
    }
}
}  // namespace
#endif  // STRATA_HIP_GFX906
bool gr_inject4(const uint16_t* xn16, int64_t ldx, const uint16_t* w_inj, float* y, int64_t T, void* stream) {
#if defined(STRATA_HIP_GFX906)
    if (D != 8192 || HC != 4 || !xn16 || !w_inj || !y || T <= 0) return false;
    if (ldx < 8192 || (ldx & 7) != 0) return false;
    if ((((uintptr_t) xn16 | (uintptr_t) w_inj) & 15u) != 0) return false;
    const unsigned blocks = (unsigned) ((T + kInjTok - 1) / kInjTok);
    gr_inject4_kernel<<<blocks, 256, 0, (cudaStream_t) stream>>>(xn16, ldx, w_inj, y, T);
    check("gr_inject4");
    return true;
#else
    (void) xn16; (void) ldx; (void) w_inj; (void) y; (void) T; (void) stream;
    return false;
#endif
}
void gr_silu(const float* lo, uint16_t* lo16, int64_t T, void* stream, uint16_t* lo16_lo) {
    if (T <= 0) return;
    if constexpr ((LR & 3) == 0) {
        if (!lo16_lo && (((uintptr_t) lo) & 15u) == 0 && (((uintptr_t) lo16) & 7u) == 0) {
            const int64_t n4 = T * (LR / 4);
            gr_silu4_kernel<<<blocks_for(n4), 256, 0, (cudaStream_t) stream>>>(
                reinterpret_cast<const float4*>(lo), reinterpret_cast<uint2*>(lo16), n4);
            check("gr_silu");
            return;
        }
    }
    gr_silu_kernel<<<blocks_for(T * LR), 256, 0, (cudaStream_t) stream>>>(lo, lo16, lo16_lo, T * LR);
    check("gr_silu");
}
void gr_mix(const float* xn, const float* gated, float* mixed, uint16_t* mixed16, int64_t T, void* stream,
            uint16_t* mixed_h, uint16_t* mixed16_lo) {
    gr_mix_kernel<<<blocks_for(T * N), 256, 0, (cudaStream_t) stream>>>(xn, gated, mixed, mixed16, T, mixed_h, mixed16_lo);
    check("gr_mix");
}
void gr_write(float* R, const float* bo, const float* inj, int64_t inj_ld, int64_t T, void* stream) {
    gr_write_kernel<<<blocks_for(T * D), 256, 0, (cudaStream_t) stream>>>(R, bo, inj, inj_ld, T);
    check("gr_write");
}
void gr_broadcast(const float* e, float* R, int64_t T, void* stream) {
    gr_broadcast_kernel<<<blocks_for(T * D), 256, 0, (cudaStream_t) stream>>>(e, R, T);
    check("gr_broadcast");
}
void gr_broadcast_r16(const float* e, uint16_t* R16, int64_t T, void* stream) {
    gr_broadcast_r16_kernel<<<blocks_for(T * D), 256, 0, (cudaStream_t) stream>>>(e, R16, T);
    check("gr_broadcast_r16");
}
void gr_norm_rs_rb16(const uint16_t* R16, const float* w_norm, float eps, float* rs, uint16_t* xn16, int64_t T, void* stream, int64_t ldx, bool f16img) {
    gr_norm_rs_rb16_kernel<<<(unsigned) (T * HC), 256, 0, (cudaStream_t) stream>>>(R16, w_norm, eps, rs, xn16, ldx ? ldx : D, f16img ? 1 : 0);
    check("gr_norm_rs_rb16");
}
void gr_mix_r_rb16(const uint16_t* R16, const float* rs, const float* w_norm, const float* gated, float* mixed, uint16_t* mixed16, int64_t T, void* stream, uint16_t* mixed_h) {
    gr_mix_r_rb16_kernel<<<blocks_for(T * N), 256, 0, (cudaStream_t) stream>>>(R16, rs, w_norm, gated, mixed, mixed16, mixed_h, T);
    check("gr_mix_r_rb16");
}
void gr_write_rb16(uint16_t* R16, const float* bo, const float* inj, int64_t inj_ld, int64_t T, void* stream) {
    gr_write_rb16_kernel<<<blocks_for(T * D), 256, 0, (cudaStream_t) stream>>>(R16, bo, inj, inj_ld, T);
    check("gr_write_rb16");
}
void r16_to_f32(const uint16_t* src, float* dst, int64_t n, void* stream) {
    const int64_t n4 = n / 4;
    if (n4 > 0) r16_to_f32_kernel<<<blocks_for(n4), 256, 0, (cudaStream_t) stream>>>(src, dst, n4);
    check("r16_to_f32");
}
void f32_to_r16(const float* src, uint16_t* dst, int64_t n, void* stream) {
    const int64_t n4 = n / 4;
    if (n4 > 0) f32_to_r16_kernel<<<blocks_for(n4), 256, 0, (cudaStream_t) stream>>>(src, dst, n4);
    check("f32_to_r16");
}
void gdn_gates(const float* ab, const float* dt, const float* ssm_a, float* gate, float* beta, int64_t T, void* stream) {
    if (T <= 0) return;
    if constexpr ((HV & 3) == 0) {
        if ((((uintptr_t) ab | (uintptr_t) dt | (uintptr_t) ssm_a | (uintptr_t) gate | (uintptr_t) beta) & 15u) == 0) {
            gdn_gates4_kernel<<<blocks_for(T * (HV / 4)), 256, 0, (cudaStream_t) stream>>>(
                reinterpret_cast<const float4*>(ab), reinterpret_cast<const float4*>(dt),
                reinterpret_cast<const float4*>(ssm_a), reinterpret_cast<float4*>(gate),
                reinterpret_cast<float4*>(beta), T);
            check("gdn_gates");
            return;
        }
    }
    gdn_gates_kernel<<<blocks_for(T * HV), 256, 0, (cudaStream_t) stream>>>(ab, dt, ssm_a, gate, beta, T);
    check("gdn_gates");
}
void gdn_conv(float* history, const float* qkv, const float* conv_w, float* h, int64_t T, float eps, void* stream) {
    static const bool serial = std::getenv("STRATA_GDN_CONV_SERIAL") != nullptr;   // the old walk (A/B)
    if (serial || T <= CONV_TILE) {
        gdn_conv_kernel<<<C / 128, 128, 0, (cudaStream_t) stream>>>(history, qkv, conv_w, h, T);
    } else {
        static const int env_mode = [] {
            const char* v = std::getenv("STRATA_GDN_CONVL2");
            return v && v[0] ? std::atoi(v) : -1;
        }();
        int fused_mode = env_mode;
        if (fused_mode < 0) {
#if !defined(__HIPCC__)
            // Desktop sm_120 (excluding sm_121 Spark): bit-exact register-fused conv+L2 default ON (=0 opts out).
            fused_mode = is_desktop_sm120() ? 1 : 0;
#else
            fused_mode = 0;
#endif
        }
#if defined(__HIPCC__)
        if (env_mode != 0 && strata::core::r9700_pf_active() && strata::core::r9700_pf_sub("STRATA_R9700_Q4_PF_CONVW", true)) {
            fused_mode = 2;
        }
#endif
        const bool fused = fused_mode != 0;
        if (fused_mode >= 2) {
            gdn_conv_w_kernel<<<dim3(C / 128, (unsigned) ((T + 4 * CONVW_TOK - 1) / (4 * CONVW_TOK))), 128, 0,
                                (cudaStream_t) stream>>>(history, qkv, conv_w, h, T, eps);
            gdn_conv_hist_kernel<<<C / 128, 128, 0, (cudaStream_t) stream>>>(history, qkv, T);
            check("gdn_conv");
            return;
        }
        if (fused) {
#if !defined(__HIPCC__)
            gdn_conv_l2_reg_kernel<<<dim3(C / 128, (unsigned) ((T + CONV_L2_TILE - 1) / CONV_L2_TILE)), 128, 0,
                                     (cudaStream_t) stream>>>(history, qkv, conv_w, h, T, eps);
#else
            gdn_conv_l2_kernel<<<dim3(C / 128, (unsigned) ((T + CONV_TILE - 1) / CONV_TILE)), 128, 0,
                                 (cudaStream_t) stream>>>(history, qkv, conv_w, h, T, eps);
#endif
            gdn_conv_hist_kernel<<<C / 128, 128, 0, (cudaStream_t) stream>>>(history, qkv, T);
            check("gdn_conv");
            return;
        }
        gdn_conv_tiled_kernel<<<dim3(C / 128, (unsigned) ((T + CONV_TILE - 1) / CONV_TILE)), 128, 0,
                                (cudaStream_t) stream>>>(history, qkv, conv_w, h, T);
        gdn_conv_hist_kernel<<<C / 128, 128, 0, (cudaStream_t) stream>>>(history, qkv, T);
    }
    gdn_l2_kernel<<<dim3(2 * HK, (unsigned) T), S, 0, (cudaStream_t) stream>>>(h, eps);
    check("gdn_conv");
}
// The recurrence dispatch, shared by the two entry points below so the state-only form cannot drift from the full
// one.  `with_out` false runs exactly the same kernels minus the output normalization (the CUDA-only KVA path).
static void gdn_recurrence_impl(int variant, float* state, const float* h, const float* gate, const float* beta,
                                const float* z, const float* gamma, float eps, float* y, uint16_t* y16, int64_t T,
                                void* stream, int64_t ld16, bool with_out) {
    if (ld16 <= 0) ld16 = (int64_t) HV * S;
    static const bool serial = std::getenv("STRATA_GDN_REC_HEADS") != nullptr;   // the one-block-per-head kernel (A/B)
#if defined(__HIPCC__)
    if (variant == 0 || variant == 1) {
        // STRATA_GDN_CHUNKED=1 (opt-in): the chunked recurrence on the gfx11 matrix cores, FP16 operands (other bits;
        // a shorter chunk or another part takes the kernels below)
        static const bool chunked = gdn_chunked_env() != 0;   // (unset: gdn_rec_wmma applies the gfx12 length gate)
        // only with the output: the scan fuses the output normalization (it reads z / gamma and writes y16), which the
        // KVA state-only call passes as null - that combination faulted the device ("unspecified launch failure")
        if (chunked && !serial && with_out &&
            gdn_rec_wmma(state, h, gate, beta, z, gamma, eps, y, y16, T, (cudaStream_t) stream, ld16)) {
            check("gdn_recurrence (chunked, WMMA)");
            return;
        }
    }
    if (variant == 3) {   // diagnostics: the quad recurrence + the old norm kernel
        if (T > 0) {
            gdn_rec_quad_kernel<<<HV * (S / QCB), QTH, 0, (cudaStream_t) stream>>>(state, h, gate, beta, y, T);
            if (with_out)
                gdn_out_norm_kernel<<<dim3((unsigned) T, HV), S, 0, (cudaStream_t) stream>>>(z, gamma, eps, y, y16, ld16);
        }
        return;
    }
    if (variant == 4 || variant == 5) {   // diagnostics: the quad recurrence's PP / two-column kernels + the norm
        if (T > 0) {
            if (variant == 5)
                gdn_rec_quad2c_kernel<<<HV * (S / C2CB), QTH, 0, (cudaStream_t) stream>>>(state, h, gate, beta, y, T);
            else
                gdn_rec_quad_pp_kernel<<<HV * (S / QCB), QTH, 0, (cudaStream_t) stream>>>(state, h, gate, beta, y, T);
            if (with_out)
                gdn_out_norm_loop_kernel<true><<<(unsigned) std::min<int64_t>(T * HV, 4096), S, 0, (cudaStream_t) stream>>>(
                    z, gamma, eps, y, y16, T * HV, ld16);
        }
        check("gdn_recurrence (quad pp)");
        return;
    }
    if (variant == 1) {
        if (T > 0) {
            static const int pp = [] { const char* v = std::getenv("STRATA_GDN_PP"); return v ? std::atoi(v) : 0; }();
            if (pp == 2)
                gdn_rec_quad2c_kernel<<<HV * (S / C2CB), QTH, 0, (cudaStream_t) stream>>>(state, h, gate, beta, y, T);
            else if (pp)
                gdn_rec_quad_pp_kernel<<<HV * (S / QCB), QTH, 0, (cudaStream_t) stream>>>(state, h, gate, beta, y, T);
            else
                gdn_rec_quad_kernel<<<HV * (S / QCB), QTH, 0, (cudaStream_t) stream>>>(state, h, gate, beta, y, T);
            static const bool noy = [] { const char* v = std::getenv("STRATA_GDN_NOY"); return v && std::atoi(v) != 0; }();
            if (with_out && noy)
                gdn_out_norm_loop_kernel<false><<<(unsigned) std::min<int64_t>(T * HV, 4096), S, 0, (cudaStream_t) stream>>>(
                    z, gamma, eps, y, y16, T * HV, ld16);
            else if (with_out)
                gdn_out_norm_loop_kernel<true><<<(unsigned) std::min<int64_t>(T * HV, 4096), S, 0, (cudaStream_t) stream>>>(
                    z, gamma, eps, y, y16, T * HV, ld16);
        }
        check("gdn_recurrence (quad)");
        return;
    }
#else
    (void) variant;   // the quad recurrence kernels are AMD-only
#endif
#if defined(STRATA_EXPERIMENTAL_SM60)
    // v100/gdn-chunk: the chunked recurrence (src/prefill/gdn_chunk.cu) on Volta, where the token chain is the
    // cost.  STRATA_GDN_CHUNK=0 forces the recurrence, =1 forces the chunked path (the parity test's A/B switch);
    // unset: cc == 7.0 only, every other architecture keeps the recurrence bit-for-bit as before.  Read per call
    // on purpose - cheap next to the work, and the tests flip it between two launches.
    const char* chunk_v = std::getenv("STRATA_GDN_CHUNK");
    const int chunk_env = chunk_v && *chunk_v ? std::atoi(chunk_v) : -1;
    static const bool volta = gdn_chunk_available();   // runtime cc == 7.0 (the kernels are compiled for sm_70 only)
    const bool chunked = !serial && T > 0 && (chunk_env >= 0 ? chunk_env != 0 : false);
    // v100/gdn-chunk: the sync-free warp-reduction recurrence (bit-exact vs gdn_rec_cols_pipe) is the
    // measured-fast path on Volta; the chunked recurrence is opt-in (STRATA_GDN_CHUNK=1/2) - correct and
    // measured, but slower than this on the V100 (bench/gdn_chunk_bench).  STRATA_GDN_REC_WARP=0 restores
    // the old pipelined kernel bit-for-bit.
    // STRATA_GDN_REC_WARP (Volta only, opt-in): unset or 0 -> the pipelined kernel (the default; the chain split changes the
    // summation order, so it is not the default without a V100 check here), 2 -> the chain-split kernel (measured +6..9%, FP32-level), the
    // old pipelined kernel bit-for-bit is 0, 1 -> the sync-free bit-exact control.
    const char* warp_v = std::getenv("STRATA_GDN_REC_WARP");
    const int warp_env = warp_v && *warp_v ? std::atoi(warp_v) : 0;
    const bool warp_rec = !serial && !chunked && T > 0 && volta && warp_env != 0;
    if (chunked && T >= 64) {
        // the chunked prefix + the recurrence over the tail (< 64 tokens), then the out norm over all of T
        const int64_t T64 = T - T % 64;
        gdn_chunk_recurrence(state, h, gate, beta, y, T64, stream);
        if (T > T64)
            gdn_rec_cols_pipe_kernel<<<HV * NCB, dim3(CB, RG), 0, (cudaStream_t) stream>>>(
                state, h + T64 * C, gate + T64 * HV, beta + T64 * HV, y + T64 * (size_t) HV * S, T - T64);
        if (with_out)
            gdn_out_norm_kernel<<<dim3((unsigned) T, HV), S, 0, (cudaStream_t) stream>>>(z, gamma, eps, y, y16, ld16);
    } else if (warp_rec) {
        // =2: the 4-accumulator chain split on the pipelined structure (FP32-level, not bit-exact);
        // =1: the sync-free bit-exact warp reduction (measured slower - kept as the bitwise control)
        if (warp_env == 2)
            gdn_rec_cols_pipe_fast_kernel<<<HV * NCB, dim3(CB, RG), 0, (cudaStream_t) stream>>>(state, h, gate, beta,
                                                                                                y, T);
        else
            gdn_rec_cols_warp_kernel<<<HV * NCB, S, 0, (cudaStream_t) stream>>>(state, h, gate, beta, y, T);
        if (with_out)
            gdn_out_norm_kernel<<<dim3((unsigned) T, HV), S, 0, (cudaStream_t) stream>>>(z, gamma, eps, y, y16, ld16);
    } else
#endif
    if ((serial && with_out) || T <= 0 || variant == 2) {   // the fused kernel needs z/gamma: only with the output
        gdn_rec_kernel<<<HV, dim3(S, RG), 0, (cudaStream_t) stream>>>(state, h, gate, beta, z, gamma, eps, y, y16, T, ld16);
    } else {
        static const bool pipe = [] { const char* v = std::getenv("STRATA_GDN_PIPELINE"); return v == nullptr || std::atoi(v) != 0; }();
        bool normed_any = false;   // the tensor-core scan wrote y16 (the norm kernel below is skipped)
#if !defined(__HIPCC__)
        // STRATA_GDN_CHUNKED=1 (opt-in): the recurrence in chunks for prompt chunks of kGdnChunkedMin+ tokens (other
        // bits; a shorter chunk, a card it does not fit or a failed scratch allocation takes the kernels below)
        static const bool chunked = [] { const char* v = std::getenv("STRATA_GDN_CHUNKED"); return v != nullptr && std::atoi(v) != 0; }();
        // STRATA_GDN_TC=1 (opt-in): the chunked recurrence with the scan on the tensor cores (gdn_tc.cuh) for prompt
        // chunks of kGdnTcMin+ tokens: within 1e-4 of the kernels below (gdn_rec_parity), 3.75x gdn_rec_kh_kernel on a
        // CMP 170HX; a shorter chunk, a card it does not fit or a failed scratch allocation takes the kernels below
        static const bool tc = [] { const char* v = std::getenv("STRATA_GDN_TC"); return v != nullptr && std::atoi(v) != 0; }();
        // A test's probe (gdn_probe.hpp) reads back the path that ran and may force one; without a probe this is the
        // dispatch it was.  A forced path that cannot run launches nothing (selected = none, reason says why).
        GdnProbe* pr = gdn_probe_get();
        const int force = pr ? pr->force : (int) kGdnAuto;
        int sel = kGdnNone, wanted = force;
        bool normed = false;   // the scan wrote y16 itself
        const char* why = "";
        const cudaStream_t cs = (cudaStream_t) stream;
        // the split tensor-core scan can write y16 itself (STRATA_GDN_TC_FUSE=0 off): then the norm kernel below is skipped
        static const bool tc_fuse = [] { const char* v = std::getenv("STRATA_GDN_TC_FUSE"); return v == nullptr || std::atoi(v) != 0; }();
        const GdnTcNorm tcn = {z, gamma, eps, y16, ld16};
        const int tcl = gdn_tc_tiles();
        const GdnTcNorm* tcnp = with_out && tc_fuse && tcl == 1 ? &tcn : nullptr;   // 2 tiles a head: the norm kernel (a head's norm spans both)
        if (force != kGdnAuto) {
            if (force == kGdnTc || force == kGdnTcSplit || force == kGdnTcS2 || force == kGdnTcS1) {
                const bool sp = force != kGdnTc;
                const int np = force == kGdnTcS2 ? 2 : force == kGdnTcS1 ? 1 : 3;
                cudaError_t e = T >= kGdnTcMin ? gdn_rec_tc(state, h, gate, beta, y, T, cs, sp, np, sp ? tcnp : nullptr, sp ? tcl : 1) : cudaErrorInvalidValue;
                if (e == cudaSuccess) { sel = force; normed = sp && tcnp != nullptr; }
                else why = T < kGdnTcMin ? "T below the tc minimum (128)" : gdn_chunk_why(true, e, false, sp);
            } else if (force == kGdnChunked) {
                cudaError_t e = T >= kGdnChunkedMin ? gdn_rec_chunked(state, h, gate, beta, y, T, cs) : cudaErrorInvalidValue;
                if (e == cudaSuccess) sel = kGdnChunked;
                else why = T < kGdnChunkedMin ? "T below the chunked minimum (128)" : gdn_chunk_why(false, e, pr->any_sms);
            } else if (force == kGdnKeyHead) {
                if (gdn_keyhead_ok()) {
                    gdn_rec_kh_kernel<<<HK * NCB, dim3(CB, RG), 0, cs>>>(state, h, gate, beta, y, T);
                    sel = kGdnKeyHead;
                } else why = "keyhead kernel not eligible here (needs sm_80+ with all 64 blocks resident, or STRATA_GDN_KEYHEAD=0 is set)";
            } else if (force == kGdnPipe) {
                gdn_rec_cols_pipe_kernel<<<HV * NCB, dim3(CB, RG), 0, cs>>>(state, h, gate, beta, y, T);
                sel = kGdnPipe;
            } else if (force == kGdnCols) {
                gdn_rec_cols_kernel<<<HV * NCB, dim3(CB, RG), 0, cs>>>(state, h, gate, beta, y, T);
                sel = kGdnCols;
            } else why = "unknown path";
        } else {
            if (tc && T >= kGdnTcMin) {
                wanted = kGdnTc;
                cudaError_t e = gdn_rec_tc(state, h, gate, beta, y, T, cs);
                if (e == cudaSuccess) sel = kGdnTc;
                else {   // the 99-KB cards (sm_86 / 89 / 120): the single-buffered v / T / P plan
                    if (pr) why = gdn_chunk_why(true, e, false);
                    // STRATA_GDN_TC_NP=1|2 (experiment, not a default): fewer split passes a product on this plan, other bits
#ifdef STRATA_RTX30_CUDA
                    static const int tc_np_env = [] { const char* v = std::getenv("STRATA_GDN_TC_NP"); return (v && v[0]) ? std::atoi(v) : 0; }();
                    const int tc_np = tc_np_env > 0 ? (tc_np_env == 1 || tc_np_env == 2 ? tc_np_env : 3)
                                                    : (strata::prefill::rtx30_q4_pf_exp() ? 1 : 3);
#else  // not STRATA_RTX30_CUDA: the base text
                    static const int tc_np = [] { const char* v = std::getenv("STRATA_GDN_TC_NP"); const int x = v ? std::atoi(v) : 3; return x == 1 || x == 2 ? x : 3; }();
#endif  // STRATA_RTX30_CUDA
                    e = gdn_rec_tc(state, h, gate, beta, y, T, cs, true, tc_np, tcnp, tcl);
                    if (e == cudaSuccess) { sel = kGdnTcSplit; why = ""; normed = tcnp != nullptr; }
                }
            }
            if (sel == kGdnNone && chunked && T >= kGdnChunkedMin) {
                if (wanted == kGdnAuto) wanted = kGdnChunked;
                const cudaError_t e = gdn_rec_chunked(state, h, gate, beta, y, T, cs);
                if (e == cudaSuccess) sel = kGdnChunked;
                else if (pr && wanted == kGdnChunked) why = gdn_chunk_why(false, e, false);
            }
            if (sel == kGdnNone) {
                if (pipe && gdn_keyhead_ok()) {   // the value heads of a key head in one thread (same bits)
                    gdn_rec_kh_kernel<<<HK * NCB, dim3(CB, RG), 0, cs>>>(state, h, gate, beta, y, T);
                    sel = kGdnKeyHead;
                } else if (pipe) {   // the software-pipelined loads (same bits)
                    gdn_rec_cols_pipe_kernel<<<HV * NCB, dim3(CB, RG), 0, cs>>>(state, h, gate, beta, y, T);
                    sel = kGdnPipe;
                } else {
                    gdn_rec_cols_kernel<<<HV * NCB, dim3(CB, RG), 0, cs>>>(state, h, gate, beta, y, T);
                    sel = kGdnCols;
                }
                if (wanted == kGdnAuto) wanted = sel;
            }
        }
        if (pr) { pr->selected = sel; pr->wanted = wanted == kGdnAuto ? sel : wanted; pr->reason = why; ++pr->calls; }
        normed_any = normed;
        if (sel == kGdnNone) { check("gdn_recurrence (forced path not eligible: nothing launched)"); return; }
#else
        if (pipe)   // the software-pipelined loads (same bits)
            gdn_rec_cols_pipe_kernel<<<HV * NCB, dim3(CB, RG), 0, (cudaStream_t) stream>>>(state, h, gate, beta, y, T);
        else
            gdn_rec_cols_kernel<<<HV * NCB, dim3(CB, RG), 0, (cudaStream_t) stream>>>(state, h, gate, beta, y, T);
#endif
        if (with_out && !normed_any) {
#if !defined(__HIPCC__)
            if (gdn_norm_warp_ok())
                gdn_out_norm_warp4_kernel<<<dim3((unsigned) T, HV / 4), S, 0, (cudaStream_t) stream>>>(z, gamma, eps, y, y16, ld16);
            else
#endif
                gdn_out_norm_kernel<<<dim3((unsigned) T, HV), S, 0, (cudaStream_t) stream>>>(z, gamma, eps, y, y16, ld16);
        }
    }
    check("gdn_recurrence");
}
void gdn_recurrence_variant(int variant, float* state, const float* h, const float* gate, const float* beta,
                            const float* z, const float* gamma, float eps, float* y, uint16_t* y16, int64_t T,
                            void* stream, int64_t ld16) {
    gdn_recurrence_impl(variant, state, h, gate, beta, z, gamma, eps, y, y16, T, stream, ld16, /*with_out=*/true);
}
void gdn_recurrence(float* state, const float* h, const float* gate, const float* beta, const float* z,
                    const float* gamma, float eps, float* y, uint16_t* y16, int64_t T, void* stream, int64_t ld16) {
    // Aurora (S23): four lanes per column + the grid-stride norm, the same bits (tests/hip/gdn_rec_head.cpp);
    // STRATA_GDN_HEAD=1 (on by default on gfx1151; off with STRATA_GDN_HEAD=0 or STRATA_GDN_REC_HEADS) takes them
    // (AMD builds only; the arch defaults set STRATA_GDN_HEAD=1 on gfx1151 and leave other cards on the earlier kernels)
    static const bool head = [] { const char* v = std::getenv("STRATA_GDN_HEAD"); return v != nullptr && std::atoi(v) != 0; }();
    static const bool serial = std::getenv("STRATA_GDN_REC_HEADS") != nullptr;
    gdn_recurrence_impl(head && !serial ? 1 : 0, state, h, gate, beta, z, gamma, eps, y, y16, T, stream, ld16, true);
}
/// KVA: the same recurrence, bit for bit, without the output normalisation (its readers - the output projection
/// and the gated residual write - have no consumer when only the state advances).  `y` is still the scratch the
#if !defined(__HIPCC__)
namespace {
// Per-device lightweight stream/event state for STRATA_GDN_GSB512_PIPE=1 and aux-stream overlap (0 B VRAM).
struct GdnPipeCtx {
    cudaStream_t fallback_aux = nullptr;
    cudaEvent_t ev_in = nullptr;
    cudaEvent_t ev_prep[2] = {};
    cudaEvent_t ev_scan[2] = {};
    cudaEvent_t ev_aux_done = nullptr;
    bool ready = false;
    bool failed = false;
};
GdnPipeCtx& gdn_pipe_ctx(int dev) {
    static GdnPipeCtx ctxs[64];
#if defined(STRATA_Q4_LITE) && defined(STRATA_Q4_SM120_FILL)
    GdnPipeCtx& c = ctxs[(dev >= 0 && dev < 64) ? strata::core::scratch_slot(dev) : 0];   // (STRATA_PP_TWIN: a stream and events per prompt unit)
#else
    GdnPipeCtx& c = ctxs[(dev >= 0 && dev < 64) ? dev : 0];
#endif
    if (!c.ready && !c.failed) {
        const bool ok =
            cudaStreamCreateWithFlags(&c.fallback_aux, cudaStreamNonBlocking) == cudaSuccess &&
            cudaEventCreateWithFlags(&c.ev_in, cudaEventDisableTiming) == cudaSuccess &&
            cudaEventCreateWithFlags(&c.ev_prep[0], cudaEventDisableTiming) == cudaSuccess &&
            cudaEventCreateWithFlags(&c.ev_prep[1], cudaEventDisableTiming) == cudaSuccess &&
            cudaEventCreateWithFlags(&c.ev_scan[0], cudaEventDisableTiming) == cudaSuccess &&
            cudaEventCreateWithFlags(&c.ev_scan[1], cudaEventDisableTiming) == cudaSuccess &&
            cudaEventCreateWithFlags(&c.ev_aux_done, cudaEventDisableTiming) == cudaSuccess;
        if (ok) {
            c.ready = true;
        } else {
            (void) cudaGetLastError();
            if (c.fallback_aux) { (void) cudaStreamDestroy(c.fallback_aux); c.fallback_aux = nullptr; }
            if (c.ev_in) { (void) cudaEventDestroy(c.ev_in); c.ev_in = nullptr; }
            for (int b = 0; b < 2; ++b) {
                if (c.ev_prep[b]) { (void) cudaEventDestroy(c.ev_prep[b]); c.ev_prep[b] = nullptr; }
                if (c.ev_scan[b]) { (void) cudaEventDestroy(c.ev_scan[b]); c.ev_scan[b] = nullptr; }
            }
            if (c.ev_aux_done) { (void) cudaEventDestroy(c.ev_aux_done); c.ev_aux_done = nullptr; }
            c.failed = true;
        }
    }
    return c;
}
inline bool gdn_gsb512_pipe_on() {
    const char* v = std::getenv("STRATA_GDN_GSB512_PIPE");
    return v != nullptr && v[0] != '\0' && std::strcmp(v, "0") != 0;
}
constexpr int kGdnPipeTile = 512;
constexpr int kGdnPipeChunks = kGdnPipeTile / GCH;
// Slice existing gdn_tc_scratch() (GSB=2048 -> 49.0 MiB on q4_lite) into two contiguous 512-token
// L2-resident scratch buffers (12.25 MiB each = 24.50 MiB total, 0 B extra VRAM).
bool gdn_tc_scratch_split512(GtcScratch sc, GtcScratch (&out)[2]) {
    if (!sc.ti) return false;
    auto a256 = [](size_t x) -> size_t { return (x + 255u) & ~(size_t) 255u; };
    const size_t ti_b = a256((size_t) kGdnPipeChunks * HV * 2 * GCH * GCH * 2);
    const size_t te_b = a256((size_t) kGdnPipeChunks * HV * 4);
    const size_t sc_b = a256((size_t) kGdnPipeChunks * HV * GCH * 16);
    const size_t kq_b = a256((size_t) kGdnPipeChunks * HK * 4 * GCH * S * 2);
    const size_t pi_b = a256((size_t) kGdnPipeChunks * HV * 2 * GCH * GCH * 2);
    const size_t slot_b = ti_b + te_b + sc_b + kq_b + pi_b;
    const size_t avail_b = kTcTiBytes + kTcTeBytes + kTcScBytes + kTcKqBytes + kTcPiBytes;
    if (2 * slot_b > avail_b) return false;
    unsigned char* base = reinterpret_cast<unsigned char*>(sc.ti);
    for (int b = 0; b < 2; ++b) {
        unsigned char* p = base + (size_t) b * slot_b;
        out[b].ti = reinterpret_cast<uint16_t*>(p); p += ti_b;
        out[b].te = reinterpret_cast<float*>(p);    p += te_b;
        out[b].sc = reinterpret_cast<float4*>(p);   p += sc_b;
        out[b].kq = reinterpret_cast<uint16_t*>(p); p += kq_b;
        out[b].pi = reinterpret_cast<uint16_t*>(p);
    }
    return true;
}
inline int gdn_double_np_val() {
    static const int v = [] {
        const char* e = std::getenv("STRATA_PF_GDN_DOUBLE_NP");
        if (!e || !e[0]) return 3;
        const int x = std::atoi(e);
        return (x == 2 || x == 3) ? x : 0;
    }();
    return v;
}
inline bool gdn_double_env_eligible() {
    static const bool eligible = [] {
        const auto* tc = std::getenv("STRATA_GDN_TC");
        const auto* mode = std::getenv("STRATA_GDN_CONVL2");
        const auto* np = std::getenv("STRATA_GDN_TC_NP");
        const int dnp = gdn_double_np_val();
        return tc && std::atoi(tc) != 0 && mode && std::atoi(mode) == 2 &&
               (!np || !np[0] || std::atoi(np) == 3) &&
               (dnp == 2 || dnp == 3) &&
               !std::getenv("STRATA_GDN_CONV_SERIAL") && !std::getenv("STRATA_GDN_REC_HEADS");
    }();
    return eligible;
}
template <bool PIPE512>
bool gdn_double_scan_enabled(bool use_np2) {
    static thread_local int state[2] = {0, 0};
    const int idx = use_np2 ? 1 : 0;
    if (state[idx] == 0) {
        cudaFuncAttributes attributes{};
        const auto fn = use_np2 ? gdn_scan_double<4, 2, PIPE512, PIPE512> : gdn_scan_double<4, 3, PIPE512, PIPE512>;
        const int smem = (int) (use_np2 ? kGdnDoubleSmem<4, 2> : kGdnDoubleSmem<4, 3>);
        bool ok = false;
        if (cudaFuncGetAttributes(&attributes, fn) == cudaSuccess &&
            attributes.binaryVersion >= 80 && attributes.ptxVersion >= 80) {
            const cudaError_t e = cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
            if (e == cudaSuccess) ok = true;
            else (void) cudaGetLastError();
        } else {
            (void) cudaGetLastError();
        }
        state[idx] = ok ? 1 : -1;
    }
    return state[idx] > 0;
}
}  // namespace

// Opt-in STRATA_PF_AUX_OVERLAP=1 helper: pre-launch tile-0 range_values + conv_prep on aux_stream
// while attn_gate (wg) runs on the primary compute stream. Returns true iff tile-0 prep was queued.
bool gdn_double_stage_prep0_aux(const float* history, const float* qkv, const float* conv_w, float* hbuf,
                                const float* gate, const float* beta, const float* y, int64_t T,
                                float eps, float l2eps, void* aux_stream) {
    const auto& schedule = cuda_provider::active_schedule;
    if (!schedule.gdn_inline_double_stage || !aux_stream || !gdn_double_env_eligible()) return false;
    if (T < 2048 || T > 32768 || eps != 1e-6f || l2eps != eps || gdn_probe_get() || gdn_tc_tiles() != 4) return false;
    if (!(C == 8192 && HV == 32 && S == 128 && qkv != y && hbuf != qkv && (((uintptr_t) y & 7u) == 0))) return false;
    int dev = 0, major = 0, minor = 0;
    if (cudaGetDevice(&dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess ||
        major != 12 || minor != 0) {
        return false;
    }
    const bool use_np2 = (gdn_double_np_val() == 2);
    const bool pipe512 = gdn_gsb512_pipe_on();
    auto sc = gdn_tc_scratch();
    if (!sc.ti) return false;
    const cudaStream_t acs = (cudaStream_t) aux_stream;
    if (pipe512) {
        GtcScratch slots[2];
        if (!gdn_double_scan_enabled<true>(use_np2) || !gdn_tc_scratch_split512(sc, slots) || !gdn_pipe_ctx(dev).ready)
            return false;
        const int t0 = (int) std::min<int64_t>(kGdnPipeTile, T);
        const int count0 = (t0 + 31) / 32;
        range_values_ring<<<dim3(HV, (t0 + 127) / 128), 128, 0, acs>>>(history, qkv, conv_w, hbuf, T, 0, t0);
        if (use_np2)
            conv_prep_sw<2><<<dim3(count0, HK), 256, kTcPrepSmem, acs>>>(
                history, qkv, conv_w, gate, beta, slots[0].ti, slots[0].te, slots[0].sc, slots[0].kq, slots[0].pi, 0, T, l2eps);
        else
            conv_prep_sw<3><<<dim3(count0, HK), 256, kTcPrepSmem, acs>>>(
                history, qkv, conv_w, gate, beta, slots[0].ti, slots[0].te, slots[0].sc, slots[0].kq, slots[0].pi, 0, T, l2eps);
        return true;
    }
    if (!gdn_double_scan_enabled<false>(use_np2) || !gdn_pipe_ctx(dev).ready) return false;
    static const bool use_conv_prep = [] {
        const char* v = std::getenv("STRATA_GDN_DOUBLE_CONV_PREP");
        return v != nullptr && std::atoi(v) != 0;
    }();
    const int t0 = (int) std::min<int64_t>(2048, T);
    const int count0 = (t0 + 31) / 32;
    range_values<<<dim3(HV, (t0 + 127) / 128), 128, 0, acs>>>(history, qkv, conv_w, hbuf, T, eps, 0);
    if (use_np2) {
        if (use_conv_prep)
            conv_prep<2><<<dim3(count0, HK), 256, kTcPrepSmem, acs>>>(history, qkv, conv_w, gate, beta, sc.ti, sc.te, sc.sc, sc.kq, sc.pi, 0, T);
        else
            gdn_tc_prep_fused_qk_kernel<2><<<dim3(count0, HK), 256, kTcPrepSmem, acs>>>(gate, beta, sc.ti, sc.te, sc.sc, sc.kq, sc.pi, 0, T, qkv, conv_w, history, l2eps);
    } else {
        if (use_conv_prep)
            conv_prep<3><<<dim3(count0, HK), 256, kTcPrepSmem, acs>>>(history, qkv, conv_w, gate, beta, sc.ti, sc.te, sc.sc, sc.kq, sc.pi, 0, T);
        else
            gdn_tc_prep_fused_qk_kernel<3><<<dim3(count0, HK), 256, kTcPrepSmem, acs>>>(gate, beta, sc.ti, sc.te, sc.sc, sc.kq, sc.pi, 0, T, qkv, conv_w, history, l2eps);
    }
    return true;
}

bool gdn_conv_recurrence_fused_aux(float* history, const float* qkv, const float* conv_w, float* hbuf, float* state,
                                   const float* gate, const float* beta, const float* z, const float* gamma, float eps,
                                   float l2eps, float* y, uint16_t* y16, int64_t T, void* stream, void* aux_stream,
                                   bool prep0_on_aux, void* z_ready_ev, int64_t ld16, bool* out_bf16, int64_t qkv_ld,
                                   int64_t z_ld, bool qkv_bf16, bool z_bf16) {
    const auto& schedule = cuda_provider::active_schedule;
    if ((schedule.gdn_inline || schedule.gdn_inline_double_stage) && y16) {
        const int double_np = gdn_double_np_val();
        if (gdn_double_env_eligible() && T >= 2048 && T <= 32768 && !qkv_ld && !z_ld && !qkv_bf16 && !z_bf16 &&
            eps == 1e-6f && l2eps == eps && !gdn_probe_get() && gdn_tc_tiles() == 4) {
            const auto cs = (cudaStream_t) stream;
            int dev = 0, major = 0, minor = 0;
            if (cudaGetDevice(&dev) == cudaSuccess &&
                cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess &&
                major == 12 && minor == 0) {
                if (schedule.gdn_inline_double_stage && C == 8192 && HV == 32 && S == 128 &&
                    qkv != y && hbuf != qkv && ((uintptr_t) y & 7u) == 0) {
                    const bool use_np2 = (double_np == 2);
                    const bool use_norm_warp = gdn_norm_warp_ok();
                    const auto stride = ld16 > 0 ? ld16 : HV * S;
                    const size_t ds_smem = use_np2 ? kGdnDoubleSmem<4, 2> : kGdnDoubleSmem<4, 3>;
                    auto sc = gdn_tc_scratch();
                    GtcScratch slots[2];
                    if (gdn_gsb512_pipe_on() && sc.ti && gdn_double_scan_enabled<true>(use_np2) &&
                        gdn_tc_scratch_split512(sc, slots) && gdn_pipe_ctx(dev).ready) {
                        GdnPipeCtx& pctx = gdn_pipe_ctx(dev);
                        const cudaStream_t acs = aux_stream ? (cudaStream_t) aux_stream : pctx.fallback_aux;
                        const size_t vs = (size_t) HV * S;
                        float* v_ring[2] = {hbuf, hbuf + (size_t) kGdnPipeTile * vs};
                        float* y_ring[2] = {y, y + (size_t) kGdnPipeTile * vs};
                        const int ntiles = (int) ((T + kGdnPipeTile - 1) / kGdnPipeTile);
                        auto launch_prep = [&](int k_idx, int slot_b) {
                            const int64_t off = (int64_t) k_idx * kGdnPipeTile;
                            const int t = (int) std::min<int64_t>(kGdnPipeTile, T - off);
                            const int count = (t + 31) / 32;
                            range_values_ring<<<dim3(HV, (t + 127) / 128), 128, 0, acs>>>(
                                history, qkv, conv_w, v_ring[slot_b], T, off, t);
                            if (use_np2)
                                conv_prep_sw<2><<<dim3(count, HK), 256, kTcPrepSmem, acs>>>(
                                    history, qkv, conv_w, gate, beta, slots[slot_b].ti, slots[slot_b].te,
                                    slots[slot_b].sc, slots[slot_b].kq, slots[slot_b].pi, off, T, l2eps);
                            else
                                conv_prep_sw<3><<<dim3(count, HK), 256, kTcPrepSmem, acs>>>(
                                    history, qkv, conv_w, gate, beta, slots[slot_b].ti, slots[slot_b].te,
                                    slots[slot_b].sc, slots[slot_b].kq, slots[slot_b].pi, off, T, l2eps);
                        };
                        auto launch_norm = [&](int k_idx, int slot_b) {
                            const int64_t off = (int64_t) k_idx * kGdnPipeTile;
                            const int t = (int) std::min<int64_t>(kGdnPipeTile, T - off);
                            if (use_norm_warp)
                                gdn_out_norm_warp4_kernel<<<dim3(t, HV / 4), S, 0, acs>>>(
                                    z + off * HV * S, gamma, eps, y_ring[slot_b], y16 + off * stride, stride);
                            else
                                gdn_out_norm_kernel<<<dim3(t, HV), S, 0, acs>>>(
                                    z + off * HV * S, gamma, eps, y_ring[slot_b], y16 + off * stride, stride);
                        };
                        if (!prep0_on_aux) {
                            cudaEventRecord(pctx.ev_in, cs);
                            cudaStreamWaitEvent(acs, pctx.ev_in, 0);
                            launch_prep(0, 0);
                        }
                        cudaEventRecord(pctx.ev_prep[0], acs);
                        for (int k = 0; k < ntiles; ++k) {
                            const int b = k & 1;
                            const int bn = b ^ 1;
                            const int64_t off = (int64_t) k * kGdnPipeTile;
                            const int t = (int) std::min<int64_t>(kGdnPipeTile, T - off);
                            const int count = (t + 31) / 32;
                            cudaStreamWaitEvent(cs, pctx.ev_prep[b], 0);
                            if (use_np2)
                                gdn_scan_double<4, 2, true, true><<<HV * 4, 128, ds_smem, cs>>>(
                                    state, v_ring[b], slots[b].ti, slots[b].te, slots[b].sc, slots[b].kq,
                                    slots[b].pi, y_ring[b], off, count, T);
                            else
                                gdn_scan_double<4, 3, true, true><<<HV * 4, 128, ds_smem, cs>>>(
                                    state, v_ring[b], slots[b].ti, slots[b].te, slots[b].sc, slots[b].kq,
                                    slots[b].pi, y_ring[b], off, count, T);
                            cudaEventRecord(pctx.ev_scan[b], cs);
                            if (k > 0) {
                                if (k == 1 && z_ready_ev)
                                    cudaStreamWaitEvent(acs, (cudaEvent_t) z_ready_ev, 0);
                                cudaStreamWaitEvent(acs, pctx.ev_scan[bn], 0);
                                launch_norm(k - 1, bn);
                            }
                            if (k + 1 < ntiles) {
                                launch_prep(k + 1, bn);
                                cudaEventRecord(pctx.ev_prep[bn], acs);
                            }
                        }
                        const int last_b = (ntiles - 1) & 1;
                        if (ntiles == 1 && z_ready_ev)
                            cudaStreamWaitEvent(acs, (cudaEvent_t) z_ready_ev, 0);
                        cudaStreamWaitEvent(acs, pctx.ev_scan[last_b], 0);
                        launch_norm(ntiles - 1, last_b);
                        gdn_conv_hist_kernel<<<C / 128, 128, 0, acs>>>(history, qkv, T);
                        cudaEventRecord(pctx.ev_aux_done, acs);
                        cudaStreamWaitEvent(cs, pctx.ev_aux_done, 0);
                        check("pipelined GSB512 double-stage GDN");
                        strata::dispatch::Stats::get().note("gdn_qk_prep");
                        strata::dispatch::Stats::get().note("gdn_double_stage");
                        strata::dispatch::Stats::get().note("gdn_gsb512_pipe");
                        if (out_bf16) *out_bf16 = false;
                        return true;
                    }
                    if (gdn_double_scan_enabled<false>(use_np2) && sc.ti) {
                        static const bool use_conv_prep = [] {
                            const char* v = std::getenv("STRATA_GDN_DOUBLE_CONV_PREP");
                            return v != nullptr && std::atoi(v) != 0;
                        }();
                        for (int i = 0; i < T; i += 2048) {
                            const int t = (int) std::min<int64_t>(2048, T - i), count = (t + 31) / 32;
                            if (i == 0 && prep0_on_aux && aux_stream && gdn_pipe_ctx(dev).ready) {
                                GdnPipeCtx& pctx = gdn_pipe_ctx(dev);
                                cudaEventRecord(pctx.ev_prep[0], (cudaStream_t) aux_stream);
                                cudaStreamWaitEvent(cs, pctx.ev_prep[0], 0);
                            } else {
                                range_values<<<dim3(HV, (t + 127) / 128), 128, 0, cs>>>(history, qkv, conv_w, hbuf, T, eps, i);
                                if (use_np2) {
                                    if (use_conv_prep)
                                        conv_prep<2><<<dim3(count, HK), 256, kTcPrepSmem, cs>>>(history, qkv, conv_w, gate, beta, sc.ti, sc.te, sc.sc, sc.kq, sc.pi, i, T);
                                    else
                                        gdn_tc_prep_fused_qk_kernel<2><<<dim3(count, HK), 256, kTcPrepSmem, cs>>>(gate, beta, sc.ti, sc.te, sc.sc, sc.kq, sc.pi, i, T, qkv, conv_w, history, l2eps);
                                } else {
                                    if (use_conv_prep)
                                        conv_prep<3><<<dim3(count, HK), 256, kTcPrepSmem, cs>>>(history, qkv, conv_w, gate, beta, sc.ti, sc.te, sc.sc, sc.kq, sc.pi, i, T);
                                    else
                                        gdn_tc_prep_fused_qk_kernel<3><<<dim3(count, HK), 256, kTcPrepSmem, cs>>>(gate, beta, sc.ti, sc.te, sc.sc, sc.kq, sc.pi, i, T, qkv, conv_w, history, l2eps);
                                }
                            }
                            if (use_np2)
                                gdn_scan_double<4, 2><<<HV * 4, 128, ds_smem, cs>>>(state, hbuf, sc.ti, sc.te, sc.sc, sc.kq, sc.pi, y, i, count, T);
                            else
                                gdn_scan_double<4, 3><<<HV * 4, 128, ds_smem, cs>>>(state, hbuf, sc.ti, sc.te, sc.sc, sc.kq, sc.pi, y, i, count, T);
                            if (use_norm_warp)
                                gdn_out_norm_warp4_kernel<<<dim3(t, HV / 4), S, 0, cs>>>(z + i * HV * S, gamma, eps, y, y16 + i * stride, stride);
                            else
                                gdn_out_norm_kernel<<<dim3(t, HV), S, 0, cs>>>(z + i * HV * S, gamma, eps, y, y16 + i * stride, stride);
                        }
                        gdn_conv_hist_kernel<<<C / 128, 128, 0, cs>>>(history, qkv, T);
                        check("ordered double-stage GDN");
                        strata::dispatch::Stats::get().note("gdn_qk_prep");
                        strata::dispatch::Stats::get().note("gdn_double_stage");
                        if (out_bf16) *out_bf16 = false;
                        return true;
                    }
                }
                // Inline preparation copies the values first. With aliased storage,
                // the scan can overwrite only QKV rows consumed by earlier blocks.
                if (!prep0_on_aux && schedule.gdn_inline && C == 2 * HV * S && GSB >= 8 &&
                    gdn_rec_tc(state, hbuf, gate, beta, y, T, cs, true, 3, nullptr, 4, history, qkv, conv_w, hbuf) == cudaSuccess) {
                    check("inline GDN");
                    strata::dispatch::Stats::get().note("gdn_inline");
                    strata::dispatch::Stats::get().note("gdn_qk_prep");
                    gdn_out_norm_kernel<<<dim3((unsigned) T, HV), S, 0, cs>>>(z, gamma, eps, y, y16, ld16 > 0 ? ld16 : HV * S);
                    check("GDN with inline QK convolution");
                    if (out_bf16) *out_bf16 = false;
                    return true;
                }
            }
        }
    }
    if (prep0_on_aux) return false;
    (void) out_bf16;
    static const bool fuse_qk = [] {
        const char* v = std::getenv("STRATA_GDN_FUSE_QK");
        return v != nullptr && std::atoi(v) != 0;
    }();
    static const bool tc_off = [] {
        const char* v = std::getenv("STRATA_GDN_TC");
        return v != nullptr && std::atoi(v) == 0;
    }();
    static const bool serial_conv = std::getenv("STRATA_GDN_CONV_SERIAL") != nullptr;
    static const bool serial_rec = std::getenv("STRATA_GDN_REC_HEADS") != nullptr;
    if (serial_conv || serial_rec || gdn_probe_get() != nullptr) return false;
    if (qkv_bf16 || z_bf16 || (qkv_ld > 0 && qkv_ld != C) || (z_ld > 0 && z_ld != (int64_t) HV * S)) return false;
    const cudaStream_t cs = (cudaStream_t) stream;
    const int64_t eff_ld16 = ld16 > 0 ? ld16 : (int64_t) HV * S;
    if (fuse_qk && !tc_off && T >= kGdnTcMin &&
        history != nullptr && qkv != nullptr && conv_w != nullptr && hbuf != nullptr &&
        z != nullptr && gamma != nullptr && y16 != nullptr &&
        (((uintptr_t) qkv & 15u) == 0) && (((uintptr_t) hbuf & 15u) == 0)) {
        static const bool tc_fuse = [] { const char* v = std::getenv("STRATA_GDN_TC_FUSE"); return v == nullptr || std::atoi(v) != 0; }();
#ifdef STRATA_RTX30_CUDA
        static const int tc_np_env = [] { const char* v = std::getenv("STRATA_GDN_TC_NP"); return (v && v[0]) ? std::atoi(v) : 0; }();
        const int tc_np = tc_np_env > 0 ? (tc_np_env == 1 || tc_np_env == 2 ? tc_np_env : 3)
                                        : (strata::prefill::rtx30_q4_pf_exp() ? 1 : 3);
#else
        static const int tc_np = [] { const char* v = std::getenv("STRATA_GDN_TC_NP"); const int x = v ? std::atoi(v) : 3; return x == 1 || x == 2 ? x : 3; }();
#endif
        const GdnTcNorm tcn = {z, gamma, eps, y16, eff_ld16};
        const int tcl = gdn_tc_tiles();
        const GdnTcNorm* tcnp = tc_fuse && tcl == 1 ? &tcn : nullptr;
        const GdnTcFusedQk fqk = {history, qkv, conv_w, hbuf, l2eps};
        cudaError_t e = gdn_rec_tc(state, hbuf, gate, beta, y, T, cs, false, 3, nullptr, 1, nullptr, nullptr, nullptr, nullptr, &fqk);
        bool normed = false;
        if (e != cudaSuccess) {
            e = gdn_rec_tc(state, hbuf, gate, beta, y, T, cs, true, tc_np, tcnp, tcl, nullptr, nullptr, nullptr, nullptr, &fqk);
            if (e == cudaSuccess) normed = (tcnp != nullptr);
        }
        if (e == cudaSuccess) {
            if (!normed) {
                if (gdn_norm_warp_ok())
                    gdn_out_norm_warp4_kernel<<<dim3((unsigned) T, HV / 4), S, 0, cs>>>(z, gamma, eps, y, y16, eff_ld16);
                else
                    gdn_out_norm_kernel<<<dim3((unsigned) T, HV), S, 0, cs>>>(z, gamma, eps, y, y16, eff_ld16);
            }
            check("gdn_conv_recurrence_fused(tc)");
            return true;
        }
    }
    return false;
}
#endif   // !__HIPCC__

/// recurrence kernels write; `z`/`gamma` are not read.
bool gdn_conv_recurrence_fused(float* history, const float* qkv, const float* conv_w, float* hbuf, float* state, const float* gate,
                               const float* beta, const float* z, const float* gamma, float eps, float l2eps, float* y,
                               uint16_t* y16, int64_t T, void* stream, int64_t ld16, bool* out_bf16, int64_t qkv_ld, int64_t z_ld, bool qkv_bf16, bool z_bf16) {
#if defined(__HIPCC__)
    return gdn_fused_impl(history, qkv, conv_w, hbuf, state, gate, beta, z, gamma, eps, l2eps, y, y16, T, stream, ld16, out_bf16, qkv_ld, z_ld, qkv_bf16, z_bf16);
#else
    return gdn_conv_recurrence_fused_aux(history, qkv, conv_w, hbuf, state, gate, beta, z, gamma, eps, l2eps, y, y16, T,
                                         stream, nullptr, false, nullptr, ld16, out_bf16, qkv_ld, z_ld, qkv_bf16, z_bf16);
#endif
}
void gdn_recurrence_state_only(float* state, const float* h, const float* gate, const float* beta, float* y,
                               int64_t T, void* stream) {
    static const bool head = [] { const char* v = std::getenv("STRATA_GDN_HEAD"); return v != nullptr && std::atoi(v) != 0; }();
    static const bool serial = std::getenv("STRATA_GDN_REC_HEADS") != nullptr;
    gdn_recurrence_impl(head && !serial ? 1 : 0, state, h, gate, beta, nullptr, nullptr, 0.0f, y, nullptr, T,
                        stream, 0, /*with_out=*/false);
}
void route(const float* logits, int32_t* ids, float* weights, int64_t T, int64_t n_expert, void* stream, int64_t ld) {
    const int64_t stride = ld > 0 ? ld : n_expert;
    if (n_expert == 512)
        route_kernel<16><<<(unsigned) ((T + 7) / 8), 256, 0, (cudaStream_t) stream>>>(logits, ids, weights, T, stride);
    else if (n_expert == 256)
        route_kernel<8><<<(unsigned) ((T + 7) / 8), 256, 0, (cudaStream_t) stream>>>(logits, ids, weights, T, stride);
    else
        strata::kernels::router_top10(logits, (int) T, (int) n_expert, KU, ids, weights, stream);
    check("route");
}
void blob_dequant(const uint8_t* blob, uint16_t* gu16, uint16_t* down16, void* stream) {
    blob_dequant_kernel<false><<<blocks_for((int64_t) BLOB_GU_ROWS * BLOB_ROW_GU + (int64_t) N * BLOB_ROW_D), 256, 0, (cudaStream_t) stream>>>(blob, gu16, down16);
    check("blob_dequant");
}
void blob_dequant_f16(const uint8_t* blob, uint16_t* gu16, uint16_t* down16, void* stream) {
    blob_dequant_kernel<true><<<blocks_for((int64_t) BLOB_GU_ROWS * BLOB_ROW_GU + (int64_t) N * BLOB_ROW_D), 256, 0, (cudaStream_t) stream>>>(blob, gu16, down16);
    check("blob_dequant_f16");
}
__global__ void fewrows_record_kernel(uint8_t* rec, unsigned long long blob, int ne, int o0) {
    const int i = threadIdx.x;
    int32_t* r = reinterpret_cast<int32_t*>(rec + 8);
    if (i == 0) {
        *reinterpret_cast<unsigned long long*>(rec) = blob;
        r[0] = 0;
        r[1] = ne;
        r[2] = 1;
        r[3] = 0;
    }
    if (i < ne) r[4 + i] = o0 + i;
}
void fewrows_record(void* rec, const void* blob, int ne, int o0, void* stream) {
    fewrows_record_kernel<<<1, 32, 0, (cudaStream_t) stream>>>((uint8_t*) rec, (unsigned long long) (uintptr_t) blob, ne, o0);
    check("fewrows_record");
}
void swiglu_interleaved(const float* gu, uint16_t* h16, int64_t n, void* stream) {
    if (n <= 0) return;
    swiglu_il_kernel<<<blocks_for(n * FFC), 256, 0, (cudaStream_t) stream>>>(gu, h16, n);
    check("swiglu_interleaved");
}
void swiglu_split_f16(const float* gu, uint16_t* h16, int64_t rows, int n_ff, bool interleaved, void* stream) {
    if (rows <= 0) return;
    swiglu_split_f16_kernel<<<blocks_for(rows * n_ff), 256, 0, (cudaStream_t) stream>>>(gu, h16, rows, n_ff, interleaved);
    check("swiglu_split_f16");
}
void swiglu_pair(const float* g, const float* u, uint16_t* h16, int64_t n, void* stream, bool* out_bf16) {
    if (n <= 0) return;
    if constexpr ((FFC & 3) == 0) {
        if ((((uintptr_t) g | (uintptr_t) u) & 15u) == 0 && (((uintptr_t) h16) & 7u) == 0) {
            const int64_t n4 = n * (FFC / 4);
#if defined(__HIPCC__)
            static const bool r97_sw_bf16 = strata::core::r9700_pf_sub("STRATA_R9700_Q4_PF_W16_BF16", false);
            if (out_bf16 != nullptr && r97_sw_bf16 && strata::core::r9700_pf_fast()) {
                swiglu_pair4_kernel<true><<<blocks_for(n4), 256, 0, (cudaStream_t) stream>>>(
                    reinterpret_cast<const float4*>(g), reinterpret_cast<const float4*>(u),
                    reinterpret_cast<uint2*>(h16), n4);
                *out_bf16 = true;
                check("swiglu_pair");
                return;
            }
#else
            (void) out_bf16;
#endif
            swiglu_pair4_kernel<false><<<blocks_for(n4), 256, 0, (cudaStream_t) stream>>>(
                reinterpret_cast<const float4*>(g), reinterpret_cast<const float4*>(u),
                reinterpret_cast<uint2*>(h16), n4);
            check("swiglu_pair");
            return;
        }
    }
    swiglu_pair_kernel<<<blocks_for(n * FFC), 256, 0, (cudaStream_t) stream>>>(g, u, h16, n);
    check("swiglu_pair");
}
void swiglu_pair_interleaved(const float* gu, uint16_t* h16, int64_t n, void* stream, bool* out_bf16,
                             int64_t ld, int64_t off, float* sg_out, int64_t sg_col) {
    if (n <= 0) return;
    const int64_t n4 = n * (FFC / 4);
    const int64_t ld4 = (ld > 0 ? ld : 2 * FFC) / 4;
    const int64_t off4 = off / 4;
#if defined(__HIPCC__)
    static const bool r97_sw_bf16 = strata::core::r9700_pf_sub("STRATA_R9700_Q4_PF_W16_BF16", false);
    if (out_bf16 != nullptr && r97_sw_bf16 && strata::core::r9700_pf_fast()) {
        swiglu_pair4_interleaved_kernel<true><<<blocks_for(n4), 256, 0, (cudaStream_t) stream>>>(
            reinterpret_cast<const float4*>(gu), reinterpret_cast<uint2*>(h16), n, ld4, off4, sg_out, sg_col);
        *out_bf16 = true;
        check("swiglu_pair_interleaved");
        return;
    }
#else
    (void) out_bf16;
#endif
    swiglu_pair4_interleaved_kernel<false><<<blocks_for(n4), 256, 0, (cudaStream_t) stream>>>(
        reinterpret_cast<const float4*>(gu), reinterpret_cast<uint2*>(h16), n, ld4, off4, sg_out, sg_col);
    check("swiglu_pair_interleaved");
}
bool bf16_dot_rows(const uint16_t* x16, const uint16_t* w16, float* y, int64_t T, void* stream) {
#if defined(STRATA_HIP_GFX906)
    (void) x16; (void) w16; (void) y; (void) T; (void) stream;
    return false;
#else
    if (T <= 0 || (N & 7) != 0 || (((uintptr_t) x16 | (uintptr_t) w16) & 15u) != 0) return false;
    bf16_dot_rows_kernel<<<(unsigned) ((T + 7) / 8), 256, 0, (cudaStream_t) stream>>>(x16, w16, y, T);
    check("bf16_dot_rows");
    return true;
#endif
}
namespace {
__global__ void copy_i32_kernel(int32_t* __restrict__ dst, const int32_t* __restrict__ src, int64_t n) {
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x)
        dst[i] = src[i];
}
}  // namespace
namespace {
__global__ void copy_f4_kernel(float4* __restrict__ dst, const float4* __restrict__ src, int64_t n4) {
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += (int64_t) gridDim.x * blockDim.x)
        dst[i] = src[i];
}
}  // namespace
void copy_f32_wide(float* dst, const float* src, int64_t n, void* stream) {
    if (n <= 0) return;
    const int64_t n4 = n / 4, b = std::min<int64_t>((n4 + 255) / 256, 4096);
    if (n4 > 0) copy_f4_kernel<<<(unsigned) b, 256, 0, (cudaStream_t) stream>>>((float4*) dst, (const float4*) src, n4);
    if (n % 4) copy_i32((int32_t*) dst + n4 * 4, (const int32_t*) src + n4 * 4, n % 4, stream);
    check("copy_f32_wide");
}
void copy_i32(int32_t* dst, const int32_t* src, int64_t n, void* stream) {
    if (n <= 0) return;
    const int64_t b = (n + 255) / 256;
    copy_i32_kernel<<<(unsigned) (b < 256 ? b : 256), 256, 0, (cudaStream_t) stream>>>(dst, src, n);
    check("copy_i32");
}
void gather_rows16(const uint16_t* x16, const int32_t* src, uint16_t* dst16, int64_t n, int64_t width, void* stream) {
    if (n <= 0) return;
    gather_rows16_kernel<<<blocks_for(n * (width / 8)), 256, 0, (cudaStream_t) stream>>>(x16, src, dst16, n, width);
    check("gather_rows16");
}
namespace {
__global__ void moe_combine_peer_kernel(const float* __restrict__ Dm, const int32_t* __restrict__ slot,
                                        const float* __restrict__ w, const float* __restrict__ shared,
                                        const float* __restrict__ sg, const float* __restrict__ peer, int64_t rows_local,
                                        float* __restrict__ bo, int64_t T) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= T * N) return;
    const int64_t t = i / N, d = i % N;
    float s = 0.0f;
#pragma unroll
    for (int k = 0; k < KU; ++k) {
        const int32_t r = slot[t * KU + k];
        if (r < rows_local) s = fmaf(w[t * KU + k], Dm[(int64_t) r * N + d], s);
    }
    bo[i] = (s + peer[i]) + shared[i] * sigm(sg[t]);
}
__global__ void peer_scatter_add_kernel(float* __restrict__ sum, const float* __restrict__ rows,
                                        const float* __restrict__ wk, const int32_t* __restrict__ pair, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n * N) return;
    const int64_t r = i / N, d = i % N;
    const int32_t p = pair[r];
    float* o = sum + (int64_t) (p / KU) * N + d;
    *o = fmaf(wk[p], rows[i], *o);
}
__global__ void moe_combine_peer16_kernel(const float* __restrict__ Dm, const int32_t* __restrict__ slot,
                                          const float* __restrict__ w, const float* __restrict__ shared,
                                          const float* __restrict__ sg, const uint16_t* __restrict__ peer16,
                                          int64_t rows_local, float* __restrict__ bo, int64_t T) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= T * N) return;
    const int64_t t = i / N, d = i % N;
    float s = 0.0f;
#pragma unroll
    for (int k = 0; k < KU; ++k) {
        const int32_t r = slot[t * KU + k];
        if (r < rows_local) s = fmaf(w[t * KU + k], Dm[(int64_t) r * N + d], s);
    }
    bo[i] = (s + __half2float(__ushort_as_half(peer16[i]))) + shared[i] * sigm(sg[t]);
}
__global__ void peer_gather_add_kernel(float* __restrict__ sum, const float* __restrict__ rows, int64_t r0,
                                       const float* __restrict__ wk, const int32_t* __restrict__ pair,
                                       const int32_t* __restrict__ tok, const int32_t* __restrict__ start,
                                       const int32_t* __restrict__ list) {
    const int64_t d = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= N) return;
    const int b = blockIdx.y;
    float* o = sum + (int64_t) tok[b] * N + d;
    float s = *o;
    for (int i = start[b]; i < start[b + 1]; ++i) {
        const int r = list[i];
        s = fmaf(wk[pair[r]], rows[(r - r0) * N + d], s);
    }
    *o = s;
}
__global__ void sums_to_f16_kernel(const float* __restrict__ x, uint16_t* __restrict__ y, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = hf_sat(x[i]);
}
__global__ void f16_to_f32_wide_kernel(float4* __restrict__ dst, const uint4* __restrict__ src, int64_t n8) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;   // eight values
    if (i >= n8) return;
    const uint4 v = src[i];
    const __half2* h = reinterpret_cast<const __half2*>(&v);
    const float2 a = __half22float2(h[0]), b = __half22float2(h[1]), c = __half22float2(h[2]), e = __half22float2(h[3]);
    dst[2 * i] = make_float4(a.x, a.y, b.x, b.y);
    dst[2 * i + 1] = make_float4(c.x, c.y, e.x, e.y);
}
}  // namespace
void moe_combine_peer16(const float* Dm, const int32_t* slot, const float* w, const float* shared, const float* sg,
                        const uint16_t* peer16, int64_t rows_local, float* bo, int64_t T, void* stream) {
    moe_combine_peer16_kernel<<<blocks_for(T * N), 256, 0, (cudaStream_t) stream>>>(Dm, slot, w, shared, sg, peer16,
                                                                                      rows_local, bo, T);
    check("moe_combine_peer16");
}
void peer_gather_add(float* sum, const float* rows, int64_t r0, const float* wk, const int32_t* pair, const int32_t* tok,
                     const int32_t* start, const int32_t* list, int64_t n_tok, void* stream) {
    if (n_tok <= 0) return;
    peer_gather_add_kernel<<<dim3((unsigned) ((N + 255) / 256), (unsigned) n_tok), 256, 0, (cudaStream_t) stream>>>(
        sum, rows, r0, wk, pair, tok, start, list);
    check("peer_gather_add");
}
void sums_to_f16(const float* x, uint16_t* y, int64_t n, void* stream) {
    if (n <= 0) return;
    sums_to_f16_kernel<<<blocks_for(n), 256, 0, (cudaStream_t) stream>>>(x, y, n);
    check("sums_to_f16");
}
void f16_to_f32_wide(float* dst, const uint16_t* src, int64_t n, void* stream) {
    if (n <= 0) return;
    f16_to_f32_wide_kernel<<<blocks_for(n / 8), 256, 0, (cudaStream_t) stream>>>(reinterpret_cast<float4*>(dst),
                                                                                    reinterpret_cast<const uint4*>(src), n / 8);
    check("f16_to_f32_wide");
}
void moe_combine_peer(const float* Dm, const int32_t* slot, const float* w, const float* shared, const float* sg,
                      const float* peer, int64_t rows_local, float* bo, int64_t T, void* stream) {
    moe_combine_peer_kernel<<<blocks_for(T * N), 256, 0, (cudaStream_t) stream>>>(Dm, slot, w, shared, sg, peer, rows_local,
                                                                                    bo, T);
    check("moe_combine_peer");
}
void peer_scatter_add(float* sum, const float* rows, const float* wk, const int32_t* pair, int64_t n, void* stream) {
    if (n <= 0) return;
    peer_scatter_add_kernel<<<blocks_for(n * N), 256, 0, (cudaStream_t) stream>>>(sum, rows, wk, pair, n);
    check("peer_scatter_add");
}
void moe_combine(const float* Dm, const int32_t* slot, const float* w, const float* shared, const float* sg, float* bo,
                 int64_t T, void* stream, const float* row_sd) {
#ifndef STRATA_W_NO_COMB
    if (((reinterpret_cast<uintptr_t>(Dm) | reinterpret_cast<uintptr_t>(shared) | reinterpret_cast<uintptr_t>(bo)) & 15) == 0) {
        moe_combine4_kernel<<<blocks_for(T * (N / 4)), 256, 0, (cudaStream_t) stream>>>(
            Dm, slot, w, reinterpret_cast<const float4*>(shared), sg, reinterpret_cast<float4*>(bo), T, row_sd);
        check("moe_combine");
        return;
    }
#endif
    moe_combine_kernel<<<blocks_for(T * N), 256, 0, (cudaStream_t) stream>>>(Dm, slot, w, shared, sg, bo, T, row_sd);
    check("moe_combine");
}
void moe_combine16(const uint16_t* Dm16, const int32_t* slot, const float* w, const float* shared, const float* sg, float* bo, int64_t T,
                   void* stream) {
    if (T <= 0) return;
    moe_combine16_kernel<<<blocks_for(T * (N / 4)), 256, 0, (cudaStream_t) stream>>>(
        Dm16, slot, w, reinterpret_cast<const float4*>(shared), sg, reinterpret_cast<float4*>(bo), T);
    check("moe_combine16");
}
void moe_shared_init(const float* shared, const float* sg, float* acc, int64_t T, void* stream) {
    if (T <= 0) return;
    moe_shared_init_kernel<<<blocks_for(T * N), 256, 0, (cudaStream_t) stream>>>(shared, sg, acc, T);
    check("moe_shared_init");
}
void moe_scatter_add(const float* Dm, const int32_t* u_tok, const int32_t* u_off, const int32_t* u_rows,
                     const float* u_w, int64_t n_u, float* acc, void* stream) {
    if (n_u <= 0) return;
    const dim3 grid((unsigned) n_u, (unsigned) ((N + 255) / 256));
    moe_scatter_add_kernel<<<grid, 256, 0, (cudaStream_t) stream>>>(Dm, u_tok, u_off, u_rows, u_w, acc);
    check("moe_scatter_add");
}
void rms_rows(float* x, const float* w, int64_t rows, int64_t cols, int64_t ld, float eps, void* stream) {
    if (rows <= 0) return;
    rms_rows_kernel<<<(unsigned) rows, 256, 0, (cudaStream_t) stream>>>(x, w, cols, ld, eps);
    check("rms_rows");
}
void rope(float* x, int64_t T, int64_t heads, int64_t dim, int64_t ld, int64_t pos0,
          const strata::kernels::RopeScaling& scaling, void* stream) {
    // The engine validates the resolved config at startup with the same rule (generate.cpp), so this only
    // fires for a caller that bypassed it; the prompt path has no error return here, so it stops the process.
    if (const char* why = strata::kernels::rope_scaling_invalid(scaling)) {
        std::fprintf(stderr, "prefill rope: invalid rope scaling: %s\n", why);
        std::exit(1);
    }
    const float theta_scale = powf((float) scaling.freq_base, -2.0f / 64.0f);
    const strata::kernels::RopeKernelArgs k = scaling.kernel_args(64);   // none: the identity constants
    const strata::kernels::RopeTab rt = strata::kernels::rope_table_for(scaling);
    if (rt.cos != nullptr)
        rope_kernel<true><<<(unsigned) (T * heads), 32, 0, (cudaStream_t) stream>>>(
            x, heads, dim, ld, pos0, theta_scale, k.freq_scale, k.corr_low, k.corr_high, k.ext_factor, k.attn_factor,
            strata::kernels::mrope_table(), rt);
    else
        rope_kernel<false><<<(unsigned) (T * heads), 32, 0, (cudaStream_t) stream>>>(
            x, heads, dim, ld, pos0, theta_scale, k.freq_scale, k.corr_low, k.corr_high, k.ext_factor, k.attn_factor,
            strata::kernels::mrope_table(), rt);
    check("rope");
}
void rms_rope_rows(const float* in, int64_t in_ts, int64_t in_hs, float* out, int64_t out_ts, const float* w, int64_t T,
                   int64_t heads, int64_t dim, float eps, int64_t pos0, const strata::kernels::RopeScaling& scaling,
                   void* stream) {
    if (T <= 0) return;
    if (dim < 64 || dim > 256) {
        std::fprintf(stderr, "prefill rms_rope_rows: dim %lld is outside 64..256\n", (long long) dim);
        std::exit(1);
    }
    if (const char* why = strata::kernels::rope_scaling_invalid(scaling)) {
        std::fprintf(stderr, "prefill rope: invalid rope scaling: %s\n", why);
        std::exit(1);
    }
    const float theta_scale = powf((float) scaling.freq_base, -2.0f / 64.0f);
    const strata::kernels::RopeKernelArgs k = scaling.kernel_args(64);
    const strata::kernels::RopeTab rt = strata::kernels::rope_table_for(scaling);
    if (rt.cos != nullptr)
        rms_rope_rows_kernel<true><<<(unsigned) (T * heads), 256, 0, (cudaStream_t) stream>>>(
            in, in_ts, in_hs, out, out_ts, w, heads, dim, eps, pos0, theta_scale, k.freq_scale, k.corr_low, k.corr_high,
            k.ext_factor, k.attn_factor, strata::kernels::mrope_table(), rt);
    else
        rms_rope_rows_kernel<false><<<(unsigned) (T * heads), 256, 0, (cudaStream_t) stream>>>(
            in, in_ts, in_hs, out, out_ts, w, heads, dim, eps, pos0, theta_scale, k.freq_scale, k.corr_low, k.corr_high,
            k.ext_factor, k.attn_factor, strata::kernels::mrope_table(), rt);
    check("rms_rope_rows");
}
void split_q(const float* q_full, float* q, int64_t T, void* stream) {
    const int64_t n = CompiledQsaQueryRows::elements(T);
    split_q_kernel<<<blocks_for(n), 256, 0, (cudaStream_t) stream>>>(q_full, q, n);
    check("split_q");
}
void gate_attn(const float* attn, const float* q_full, uint16_t* out16, int64_t T, void* stream, int64_t ld16) {
    const int64_t n = CompiledQsaQueryRows::elements(T);
    gate_attn_kernel<<<blocks_for(n), 256, 0, (cudaStream_t) stream>>>(attn, q_full, out16, n,
                                                                      CompiledQsaQueryRows::output_stride(ld16));
    check("gate_attn");
}


namespace {
__global__ void df2_tap_rows_bf16_kernel(const uint16_t* __restrict__ src_bf16, float* __restrict__ dst,
                                         int64_t dst_stride, int64_t N4, int n_rows, int64_t row_stride) {
    const int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t total = (int64_t) n_rows * N4;
    if (idx >= total) return;
    const int64_t r = idx / N4;
    const int64_t c4 = idx % N4;
    const uint2 u = reinterpret_cast<const uint2*>(src_bf16 + (r * row_stride) * (N4 * 4))[c4];
    reinterpret_cast<float4*>(dst + r * dst_stride)[c4] = make_float4(
        __uint_as_float(u.x << 16), __uint_as_float(u.x & 0xffff0000u),
        __uint_as_float(u.y << 16), __uint_as_float(u.y & 0xffff0000u));
}
}  // namespace

void df2_tap_rows_bf16(const uint16_t* src_bf16, float* dst, int64_t dst_stride, int64_t N, int n_rows, void* stream) {
    if (n_rows <= 0 || N <= 0 || (N & 3) != 0) return;
    const int64_t total = (int64_t) n_rows * (N / 4);
    df2_tap_rows_bf16_kernel<<<blocks_for(total), 256, 0, (cudaStream_t) stream>>>(src_bf16, dst, dst_stride, N / 4, n_rows, 1);
    check("df2_tap_rows_bf16");
}

void df2_tap_rows_strided_bf16(const uint16_t* src_bf16, float* dst, int64_t dst_stride, int64_t N, int n_rows,
                               int64_t row_stride, void* stream) {
    if (n_rows <= 0 || N <= 0 || (N & 3) != 0 || row_stride <= 0) return;
    const int64_t total = (int64_t) n_rows * (N / 4);
    df2_tap_rows_bf16_kernel<<<blocks_for(total), 256, 0, (cudaStream_t) stream>>>(src_bf16, dst, dst_stride, N / 4, n_rows, row_stride);
    check("df2_tap_rows_strided_bf16");
}


#include "qsa_attn_r9700.inc"

}  // namespace strata::prefill

#if !defined(__HIPCC__) && !defined(STRATA_USE_HIP)
namespace strata::cuda_provider {
__global__ void check_gr_projection(const unsigned* a,const unsigned* b,int n,unsigned* bad) {
    for(int i=blockIdx.x*blockDim.x+threadIdx.x;i<n;i+=gridDim.x*blockDim.x)
        if(a[i]!=b[i] || (a[i]&0x7f800000u)==0x7f800000u)atomicOr(bad,1u);
}
bool match_gr(const float* a,const float* b,int n,unsigned* bad,cudaStream_t s){
    unsigned flag=1;
    if(cudaMemsetAsync(bad,0,sizeof(flag),s))return false;
    check_gr_projection<<<4096,256,0,s>>>((const unsigned*)a,(const unsigned*)b,n,bad);
    return !cudaMemcpyAsync(&flag,bad,sizeof(flag),cudaMemcpyDeviceToHost,s) && !cudaStreamSynchronize(s) && !flag;
}
}
#endif
