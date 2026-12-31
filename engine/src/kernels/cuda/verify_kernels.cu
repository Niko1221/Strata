// src/kernels/cuda/verify_kernels.cu - see include/strata/kernels/verify_kernels.hpp.
//
// The per-token arithmetic of every kernel here is transcribed from its single-token original (fused_gdn.cu,
// elementwise.cu) with the same operation order, so a verify window reproduces plain decode bit for bit.
#include "strata/kernels/verify_kernels.hpp"
#include "strata/kernels/gdn_pairing.hpp"
#include "strata/core/bw_dense_defaults.hpp"
#include "strata/core/geometry.hpp"
#include "strata/core/q4_opt.hpp"
#include "strata/core/ar_router_exact.hpp"
#include "strata/core/emulate.hpp"
#include "strata/core/sm120_series.hpp"
#include "strata/core/nv8211.hpp"
#ifdef STRATA_RTX30_CUDA
#include "strata/core/rtx30_q4.hpp"
#endif  // STRATA_RTX30_CUDA
#define STRATA_Q81_FASTMATH_DIV 1   // #3948: the q8_1 stores divide as native_mmvq.cu (--use_fast_math) does, see q8_1_finite.hpp
#include "strata/kernels/q8_1_finite.hpp"   // #606: q8_1_ds
#include "strata/kernels/window_start.hpp"  // KVA: the draft layer's window floor
#include "strata/kernels/dp4a.hpp"
#include "strata/kernels/gfx_arch.hpp"   // #3264: the gfx12 test of the multi-block head ops
#include "strata/kernels/pdl.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <type_traits>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <utility>
#include <vector>

namespace strata::kernels {
namespace {

constexpr int S = 128;          // GDN state size
static_assert(S == strata::core::kCompiledGeometry.ssm_state_size, "verify_kernels is compiled for core/geometry.hpp");
constexpr int RG = 4;
constexpr int RPG = S / RG;

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { std::fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(e)); std::exit(1); }
}

// `commit` (one token): the history then keeps it - [hist1, hist2, x_0], each thread its channel's, after reading them
__device__ __forceinline__ void gdn_conv_l2_body(const int bx, const int by, float* hist, const float* __restrict__ qkv,
                                                              const float* __restrict__ w, float* __restrict__ h,
                                                              int C, int qk_heads, float eps, int t_begin, bool commit) {
    __shared__ float part[S / 32];
    const int t = t_begin + by;
    const int c = bx * S + threadIdx.x;
    // the window of token t: [hist0, hist1, hist2, x_0, ..., x_t], its last four entries
    float win[3];
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        const int src = t + j;          // index into [hist(3) | x...]
        win[j] = src < 3 ? hist[c * 3 + src] : qkv[(size_t) (src - 3) * C + c];
    }
    const float v0 = win[0], v1 = win[1], v2 = win[2], x = qkv[(size_t) t * C + c];
    if (commit) {
        hist[c * 3] = v1;
        hist[c * 3 + 1] = v2;
        hist[c * 3 + 2] = x;
    }
    float sum = v0 * w[c * 4] + v1 * w[c * 4 + 1] + v2 * w[c * 4 + 2] + x * w[c * 4 + 3];
    float y = sum / (1.0f + __expf(-sum));
    if ((int) bx < qk_heads) {
        float sq = y * y;
        for (int o = 16; o > 0; o >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, o);
        if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = sq;
        __syncthreads();
        const float ss = part[0] + part[1] + part[2] + part[3];
        y *= rsqrtf(ss + eps);
    }
    h[(size_t) t * C + c] = y;
}

__global__ void __launch_bounds__(S) gdn_conv_l2_multi_kernel(float* hist, const float* __restrict__ qkv,
                                                              const float* __restrict__ w, float* __restrict__ h,
                                                              int C, int qk_heads, float eps, int t_begin, bool commit) {
    gdn_conv_l2_body(blockIdx.x, blockIdx.y, hist, qkv, w, h, C, qk_heads, eps, t_begin, commit);
}

__global__ void __launch_bounds__(S) gdn_conv_l2_groups_kernel(GdnConvGroups groups, const float* qkv,
                                                               const float* w, float* h, int C, int qk_heads,
                                                               float eps, bool commit) {
    const int g = (int) blockIdx.y, t = (int) blockIdx.z;
    if (t >= groups.ntok[g]) return;
    const size_t off = (size_t) groups.first[g] * C;
    gdn_conv_l2_body(blockIdx.x, t, groups.conv[g], qkv + off, w, h + off, C, qk_heads, eps, 0, commit);
}

__global__ void gdn_conv_commit_kernel(float* __restrict__ hist, const float* __restrict__ qkv, int C,
                                       const int32_t* __restrict__ n_keep) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    const int n = *n_keep;
    if (n <= 0) return;
    float seq[3];
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        const int src = n + j;          // the last three of [hist(3) | x_0..x_{n-1}]
        seq[j] = src < 3 ? hist[c * 3 + src] : qkv[(size_t) (src - 3) * C + c];
    }
    hist[c * 3] = seq[0];
    hist[c * 3 + 1] = seq[1];
    hist[c * 3 + 2] = seq[2];
}

__global__ void gdn_conv_commit_groups_kernel(GdnConvCommitGroups gg, const float* __restrict__ qkv, int C) {
    const int g = (int) blockIdx.y;
    if (g >= gg.n) return;
    const int c = (int) (blockIdx.x * blockDim.x + threadIdx.x);
    if (c >= C) return;
    const int n = *gg.keep[g];
    if (n <= 0) return;
    float* hist = gg.conv[g];
    const float* qkv_g = qkv + (size_t) gg.first[g] * (size_t) C;
    float seq[3];
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        const int src = n + j;
        seq[j] = src < 3 ? hist[c * 3 + src] : qkv_g[(size_t) (src - 3) * C + c];
    }
    hist[c * 3] = seq[0];
    hist[c * 3 + 1] = seq[1];
    hist[c * 3 + 2] = seq[2];
}

#if !defined(__HIPCC__)
__global__ void gdn_conv_commit_groups_kernel(GdnGroups groups, long long conv_off, const float* __restrict__ qkv0, int C) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    const int gi = (int) blockIdx.y;
    const int n = *groups.keep[gi];
    if (n <= 0) return;
    float* hist = groups.state[gi] + conv_off;
    const float* qkv = qkv0 + (size_t) groups.first[gi] * C;
    float seq[3];
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        const int src = n + j;          // the last three of [hist(3) | x_0..x_{n-1}]
        seq[j] = src < 3 ? hist[c * 3 + src] : qkv[(size_t) (src - 3) * C + c];
    }
    hist[c * 3] = seq[0];
    hist[c * 3 + 1] = seq[1];
    hist[c * 3 + 2] = seq[2];
}
#endif  // !__HIPCC__

// `fast` of gdn_ab_body: bit 0 = STRATA_SMALL_UNR bit 1 (gdn_ab_fast).  The q4_lite 2048-wide read (STRATA_Q4_OPT) takes it on CUDA, as before.  A
// HIP q4_lite build compiles it only for the STRATA_RDNA23 cards: there it also needs bit 1 (2), which gdn_ab_fast sets when q4_opt_enabled(), so
// every other AMD card reads a 2048-wide row as a build without the macro did.
#if defined(__HIPCC__) || defined(STRATA_USE_HIP)
#define STRATA_GDN_AB_Q4W(fast) (((fast) & 2) != 0)
#else
#define STRATA_GDN_AB_Q4W(fast) ((fast) != 0)
#endif

template <int MAX_T = kVerifyNarrowT, bool EXACT_T = false>
__device__ __forceinline__ void gdn_ab_body(const int bx, const float* __restrict__ x, const uint16_t* __restrict__ wa,
                                                          const uint16_t* __restrict__ wb,
                                                          const float* __restrict__ dt,
                                                          const float* __restrict__ ssm_a, float* __restrict__ gate,
                                                          float* __restrict__ beta, int n, int h_v, int T, int fast = 0) {
    const int row = bx * 2 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (row >= 2 * h_v) return;
    const bool is_beta = row >= h_v;
    const int r = is_beta ? row - h_v : row;
    const uint4* w4 = reinterpret_cast<const uint4*>((is_beta ? wb : wa) + (size_t) r * n);
    float acc[MAX_T];
#pragma unroll
    for (int t = 0; t < MAX_T; ++t) acc[t] = 0.0f;
#ifdef STRATA_Q4_OPT   // qwen4-opt: the q4_lite width (2048, eight passes), the same FMAs in the same order as the loop below
    if (STRATA_GDN_AB_Q4W(fast) && n == 2048) {
#pragma unroll
        for (int jj = 0; jj < 8; ++jj) {
            const int j = lane + 32 * jj;
            const uint4 wv = __ldg(w4 + j);
            const float w0 = __uint_as_float(wv.x << 16), w1 = __uint_as_float(wv.x & 0xffff0000u);
            const float w2 = __uint_as_float(wv.y << 16), w3 = __uint_as_float(wv.y & 0xffff0000u);
            const float w4f = __uint_as_float(wv.z << 16), w5 = __uint_as_float(wv.z & 0xffff0000u);
            const float w6 = __uint_as_float(wv.w << 16), w7 = __uint_as_float(wv.w & 0xffff0000u);
#pragma unroll
            for (int t = 0; t < MAX_T; ++t) {
                if (!EXACT_T && t >= T) break;
                const float* xt = x + (size_t) t * n;
                const float4 xa = __ldg(reinterpret_cast<const float4*>(xt + j * 8));
                const float4 xb = __ldg(reinterpret_cast<const float4*>(xt + j * 8 + 4));
                float a = acc[t];
                a = fmaf(w0, xa.x, a); a = fmaf(w1, xa.y, a);
                a = fmaf(w2, xa.z, a); a = fmaf(w3, xa.w, a);
                a = fmaf(w4f, xb.x, a); a = fmaf(w5, xb.y, a);
                a = fmaf(w6, xb.z, a); a = fmaf(w7, xb.w, a);
                acc[t] = a;
            }
        }
    } else
#endif
    if (fast != 0 && n == 2560) {
        // BW-DENSE (STRATA_SMALL_UNR bit 1): the same ten passes (j = lane + 32 jj, all < n / 8 = 320) with a constant trip count, so the
        // compiler can issue the weight and activation loads of several passes before the first FMA chain; the same FMAs in the same
        // order (pass ascending, token inside): bitwise the loop below.
#pragma unroll
        for (int jj = 0; jj < 10; ++jj) {
            const int j = lane + 32 * jj;
            const uint4 wv = __ldg(w4 + j);
            const float w0 = __uint_as_float(wv.x << 16), w1 = __uint_as_float(wv.x & 0xffff0000u);
            const float w2 = __uint_as_float(wv.y << 16), w3 = __uint_as_float(wv.y & 0xffff0000u);
            const float w4f = __uint_as_float(wv.z << 16), w5 = __uint_as_float(wv.z & 0xffff0000u);
            const float w6 = __uint_as_float(wv.w << 16), w7 = __uint_as_float(wv.w & 0xffff0000u);
#pragma unroll
            for (int t = 0; t < MAX_T; ++t) {
                if (!EXACT_T && t >= T) break;
                const float* xt = x + (size_t) t * n;
                const float4 xa = __ldg(reinterpret_cast<const float4*>(xt + j * 8));
                const float4 xb = __ldg(reinterpret_cast<const float4*>(xt + j * 8 + 4));
                float a = acc[t];
                a = fmaf(w0, xa.x, a); a = fmaf(w1, xa.y, a);
                a = fmaf(w2, xa.z, a); a = fmaf(w3, xa.w, a);
                a = fmaf(w4f, xb.x, a); a = fmaf(w5, xb.y, a);
                a = fmaf(w6, xb.z, a); a = fmaf(w7, xb.w, a);
                acc[t] = a;
            }
        }
    } else
    for (int j = lane; j < n / 8; j += 32) {
        const uint4 wv = __ldg(w4 + j);
        const float w0 = __uint_as_float(wv.x << 16), w1 = __uint_as_float(wv.x & 0xffff0000u);
        const float w2 = __uint_as_float(wv.y << 16), w3 = __uint_as_float(wv.y & 0xffff0000u);
        const float w4f = __uint_as_float(wv.z << 16), w5 = __uint_as_float(wv.z & 0xffff0000u);
        const float w6 = __uint_as_float(wv.w << 16), w7 = __uint_as_float(wv.w & 0xffff0000u);
#pragma unroll
        for (int t = 0; t < MAX_T; ++t) {
            if (!EXACT_T && t >= T) break;
            const float* xt = x + (size_t) t * n;
            const float4 xa = __ldg(reinterpret_cast<const float4*>(xt + j * 8));
            const float4 xb = __ldg(reinterpret_cast<const float4*>(xt + j * 8 + 4));
            float a = acc[t];
            a = fmaf(w0, xa.x, a); a = fmaf(w1, xa.y, a);
            a = fmaf(w2, xa.z, a); a = fmaf(w3, xa.w, a);
            a = fmaf(w4f, xb.x, a); a = fmaf(w5, xb.y, a);
            a = fmaf(w6, xb.z, a); a = fmaf(w7, xb.w, a);
            acc[t] = a;
        }
    }
#pragma unroll
    for (int t = 0; t < MAX_T; ++t) {
        if (!EXACT_T && t >= T) break;
        float a = acc[t];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o);
        if (lane != 0) continue;
        if (is_beta) {
            beta[(size_t) t * h_v + r] = 1.0f / (1.0f + __expf(-a));
        } else {
            const float v = a + dt[r];
            const float sp = v > 20.0f ? v : log1pf(__expf(v));
            gate[(size_t) t * h_v + r] = sp * ssm_a[r];
        }
    }
}

template <int MAX_T = kVerifyNarrowT, bool EXACT_T = false>
__global__ void __launch_bounds__(64) gdn_ab_multi_kernel(const float* __restrict__ x, const uint16_t* __restrict__ wa,
                                                          const uint16_t* __restrict__ wb,
                                                          const float* __restrict__ dt,
                                                          const float* __restrict__ ssm_a, float* __restrict__ gate,
                                                          float* __restrict__ beta, int n, int h_v, int T, int fast) {
    gdn_ab_body<MAX_T, EXACT_T>(blockIdx.x, x, wa, wb, dt, ssm_a, gate, beta, n, h_v, T, fast);
}

__global__ void __launch_bounds__(64) gdn_ab_slots_kernel(const float* x, const uint16_t* wa, const uint16_t* wb,
                                                          const float* dt, const float* ssm, float* gate, float* beta, int heads) {
    const int first = blockIdx.y * 2;
    gdn_ab_body<2, true>(blockIdx.x, x + first * 2048, wa, wb, dt, ssm,
                         gate + first * heads, beta + first * heads, 2048, heads, 2, 1);
}

// Wide tiled-8 GDN alpha/beta fallback (n_embd % 256 != 0): blockIdx.y covers 8-token tiles -> ZERO register spill.
__global__ void __launch_bounds__(64) gdn_ab_tiled8_kernel(const float* __restrict__ x, const uint16_t* __restrict__ wa,
                                                           const uint16_t* __restrict__ wb,
                                                           const float* __restrict__ dt,
                                                           const float* __restrict__ ssm_a, float* __restrict__ gate,
                                                           float* __restrict__ beta, int n, int h_v, int T, int fast) {
    const int t0 = (int) blockIdx.y * 8;
    const int nt = min(8, T - t0);
    if (nt <= 0) return;
    gdn_ab_body<8, false>((int) blockIdx.x, x + (size_t) t0 * n, wa, wb, dt, ssm_a,
                          gate + (size_t) t0 * h_v, beta + (size_t) t0 * h_v, n, h_v, nt, fast);
}

// Wide K-burst GDN alpha/beta kernel (T = 9..64, n % 256 == 0): stages 8*256=2048 floats of X per sync across 4 tokens
// (bank-conflict-free xor-4 float4 SMEM, 100% coalesced global loads) and prefetches 8 BF16 uint4 weight chunks per warp
// in parallel before __syncthreads() (1 barrier total for n=2048). Preserves exact lane-order fmaf chain and warp
// butterfly of gdn_ab_body (0-ULP bit-exact, STACK:0 LOCAL:0 on sm_86/sm_120, portable to sm_75..121 and HIP).
__global__ void __launch_bounds__(256) gdn_ab_wide_kburst_kernel(
    const float* __restrict__ x, const uint16_t* __restrict__ wa, const uint16_t* __restrict__ wb,
    const float* __restrict__ dt, const float* __restrict__ ssm_a, float* __restrict__ gate,
    float* __restrict__ beta, int n, int h_v, int T) {
    constexpr int BM = 8;
    constexpr int BN = 4;
    constexpr int K_CHUNKS = 8;
    __shared__ float4 sX[K_CHUNKS][BN][2][32];   // 32 KiB static SMEM

    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;   // 0 .. 7 (1 output row per warp)
    const int lane = tid & 31;
    const int r0 = (int) blockIdx.x * BM;
    const int t0 = (int) blockIdx.y * BN;
    const int total_rows = 2 * h_v;
    const int row = r0 + warp;
    const bool valid_row = row < total_rows;
    const bool is_beta = row >= h_v;
    const int r = is_beta ? (row - h_v) : row;
    const uint4* const w_ptr = valid_row
        ? reinterpret_cast<const uint4*>((is_beta ? wb : wa) + (size_t) r * (size_t) n)
        : nullptr;

    const int n_chunks = n >> 8;
    const int lane_b = lane ^ 4;
    float acc[BN];
#pragma unroll
    for (int it = 0; it < BN; ++it) acc[it] = 0.0f;

    for (int j0 = 0; j0 < n_chunks; j0 += K_CHUNKS) {
        const int kc = min(K_CHUNKS, n_chunks - j0);
        const int tot_f4 = kc * BN * 64;
        for (int idx = tid; idx < tot_f4; idx += 256) {
            const int f4 = idx & 63;
            const int rem = idx >> 6;
            const int bt = rem & (BN - 1);
            const int c = rem >> 2;
            const int tg = t0 + bt;
            const size_t k0 = (size_t) (j0 + c) << 8;
            float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (tg < T) {
                v = __ldg(reinterpret_cast<const float4*>(x + (size_t) tg * (size_t) n + k0) + f4);
            }
            sX[c][bt][f4 & 1][(f4 >> 1) ^ ((f4 & 1) << 2)] = v;
        }
        uint4 wbuf[K_CHUNKS];
#pragma unroll
        for (int c = 0; c < K_CHUNKS; ++c) {
            if (c < kc && w_ptr != nullptr) {
                wbuf[c] = __ldg(w_ptr + (((size_t) (j0 + c) << 5) + (size_t) lane));
            } else {
                wbuf[c] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

#pragma unroll
        for (int c = 0; c < K_CHUNKS; ++c) {
            if (c >= kc) break;
            const uint4 wv = wbuf[c];
            const float w0 = __uint_as_float(wv.x << 16), w1 = __uint_as_float(wv.x & 0xffff0000u);
            const float w2 = __uint_as_float(wv.y << 16), w3 = __uint_as_float(wv.y & 0xffff0000u);
            const float w4f = __uint_as_float(wv.z << 16), w5 = __uint_as_float(wv.z & 0xffff0000u);
            const float w6 = __uint_as_float(wv.w << 16), w7 = __uint_as_float(wv.w & 0xffff0000u);
#pragma unroll
            for (int it = 0; it < BN; ++it) {
                const float4 xa = sX[c][it][0][lane];
                const float4 xb = sX[c][it][1][lane_b];
                float a = acc[it];
                a = fmaf(w0, xa.x, a); a = fmaf(w1, xa.y, a);
                a = fmaf(w2, xa.z, a); a = fmaf(w3, xa.w, a);
                a = fmaf(w4f, xb.x, a); a = fmaf(w5, xb.y, a);
                a = fmaf(w6, xb.z, a); a = fmaf(w7, xb.w, a);
                acc[it] = a;
            }
        }
        if (j0 + K_CHUNKS < n_chunks) __syncthreads();
    }

    if (!valid_row) return;
    const float dt_r = is_beta ? 0.0f : dt[r];
    const float sa_r = is_beta ? 0.0f : ssm_a[r];
#pragma unroll
    for (int it = 0; it < BN; ++it) {
        const int tg = t0 + it;
        if (tg >= T) break;
        float a = acc[it];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o);
        if (lane == 0) {
            if (is_beta) {
                beta[(size_t) tg * (size_t) h_v + r] = 1.0f / (1.0f + __expf(-a));
            } else {
                const float v = a + dt_r;
                const float sp = v > 20.0f ? v : log1pf(__expf(v));
                gate[(size_t) tg * (size_t) h_v + r] = sp * sa_r;
            }
        }
    }
}

// 143-amdk (STRATA_FUSE_CONVAB): the conv + L2 norm and the a/b projections in ONE launch.  They read different inputs (the qkv
// projection and the layer input) and write different outputs, so they only share a node: blocks [0, conv) run the conv body,
// the following blocks (token row 0 only) the a/b body, each exactly as its own kernel.
template <int MAX_T, bool EXACT_T>
__global__ void __launch_bounds__(S) gdn_conv_ab_kernel(int conv_blocks, float* hist, const float* __restrict__ qkv,
                                                        const float* __restrict__ w, float* __restrict__ h, int C, int qk_heads,
                                                        float eps, int t_begin, bool commit, const float* __restrict__ x,
                                                        const uint16_t* __restrict__ wa, const uint16_t* __restrict__ wb,
                                                        const float* __restrict__ dt, const float* __restrict__ ssm_a,
                                                        float* __restrict__ gate, float* __restrict__ beta, int n, int h_v, int T) {
    const int ab_blocks = (2 * h_v + 1) / 2;   // the a/b blocks first: their dot chain is the longer one, so it starts with the first wave
    if ((int) blockIdx.x >= ab_blocks) {
        gdn_conv_l2_body((int) blockIdx.x - ab_blocks, (int) blockIdx.y, hist, qkv, w, h, C, qk_heads, eps, t_begin, commit);
    } else if (blockIdx.y == 0 && threadIdx.x < 64) {
        gdn_ab_body<MAX_T, EXACT_T>((int) blockIdx.x, x, wa, wb, dt, ssm_a, gate, beta, n, h_v, T);
    }
}

// State-only commit kernel: each head's 128 independent state columns are split across 4 blocks of 32 columns
// (48 * 4 = 192 blocks of 128 threads across all SMs, vs 48 blocks of 512 threads), with no sq/o/norm/z/y work.
// DBG (STRATA_DBG_GDN=1, #937): a window count the launch never allowed (n_keep is read from device memory; n_max is the
// rows the window holds) is reported and the commit skipped, where the fault would be a memory-aperture violation
__device__ __forceinline__ void gdn_step_commit_body(float* __restrict__ state, const float* __restrict__ hbuf, int C,
                                                     const float* __restrict__ gate, const float* __restrict__ beta,
                                                     int h_k, int h_v, int n);

template <bool DBG>
__global__ void __launch_bounds__(32 * RG, 4) gdn_step_commit_kernel(float* __restrict__ state,
                                                                     const float* __restrict__ hbuf, int C,
                                                                     const float* __restrict__ gate,
                                                                     const float* __restrict__ beta,
                                                                     int h_k, int h_v,
                                                                     const int32_t* __restrict__ n_keep, int n_max) {
    const int n = *n_keep;
    if (n <= 0) return;
    if (DBG && n > n_max) {
        if (blockIdx.x == 0 && blockIdx.y == 0 && threadIdx.x == 0 && threadIdx.y == 0)
            printf("strata DBG: gdn_step_commit: n_keep is past the window's rows: commit skipped (#937)\n");
        return;
    }
    gdn_step_commit_body(state, hbuf, C, gate, beta, h_k, h_v, n);
}

// engine-latency: gdn_step_commit_kernel for every GDN layer of the commit in one launch (blockIdx.z = the layer); each
// layer's blocks run gdn_step_commit_body on that layer's state and rows, exactly as its own launch did
__global__ void __launch_bounds__(32 * RG, 4) gdn_step_commit_layers_kernel(float* __restrict__ state, long long state_stride,
                                                                         const float* __restrict__ hbuf, long long h_stride,
                                                                         int C, const float* __restrict__ gate,
                                                                         const float* __restrict__ beta, long long gb_stride,
                                                                         int h_k, int h_v, const int32_t* __restrict__ n_keep) {
    const int n = *n_keep;
    if (n <= 0) return;
    const long long z = blockIdx.z;
    gdn_step_commit_body(state + z * state_stride, hbuf + z * h_stride, C, gate + z * gb_stride, beta + z * gb_stride, h_k,
                         h_v, n);
}

// engine-latency: gdn_conv_commit_kernel for every GDN layer in one launch (blockIdx.y = the layer)
__global__ void gdn_conv_commit_layers_kernel(float* __restrict__ hist0, long long hist_stride, const float* __restrict__ qkv0,
                                              long long qkv_stride, int C, const int32_t* __restrict__ n_keep) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    const int n = *n_keep;
    if (n <= 0) return;
    float* hist = hist0 + (long long) blockIdx.y * hist_stride;
    const float* qkv = qkv0 + (long long) blockIdx.y * qkv_stride;
    float seq[3];
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        const int src = n + j;          // the last three of [hist(3) | x_0..x_{n-1}]
        seq[j] = src < 3 ? hist[c * 3 + src] : qkv[(size_t) (src - 3) * C + c];
    }
    hist[c * 3] = seq[0];
    hist[c * 3 + 1] = seq[1];
    hist[c * 3 + 2] = seq[2];
}

__device__ __forceinline__ void gdn_step_commit_body(float* __restrict__ state, const float* __restrict__ hbuf, int C,
                                                     const float* __restrict__ gate, const float* __restrict__ beta,
                                                     int h_k, int h_v, int n) {
    __shared__ float sk[S];
    __shared__ float red[RG][32];
    const int head = blockIdx.x;
    const int col_local = threadIdx.x;
    const int col = blockIdx.y * 32 + col_local;
    const int rg = threadIdx.y;
    const int tid = rg * 32 + col_local;    // 0 .. 127
    const int qh = STRATA_GDN_QH(head, h_k, h_v);
    const int qk = S * h_k;
    float s[RPG];
    float* base = state + ((size_t) (rg * RPG) * h_v + head) * S + col;
    const size_t row_stride = (size_t) h_v * S;
#pragma unroll
    for (int r = 0; r < RPG; ++r) s[r] = base[r * row_stride];
    for (int t = 0; t < n; ++t) {
        const float* ht = hbuf + (size_t) t * C;
        __syncthreads();
        sk[tid] = ht[qk + qh * S + tid];
        __syncthreads();
        const float g = __expf(gate[(size_t) t * h_v + head]);
        float kv = 0.0f;
#pragma unroll
        for (int r = 0; r < RPG; ++r) kv = fmaf(s[r], sk[rg * RPG + r], kv);
        red[rg][col_local] = kv;
        __syncthreads();
        const float kv_col = red[0][col_local] + red[1][col_local] + red[2][col_local] + red[3][col_local];
        const float delta = (ht[2 * qk + head * S + col] - g * kv_col) * beta[(size_t) t * h_v + head];
#pragma unroll
        for (int r = 0; r < RPG; ++r) s[r] = fmaf(g, s[r], sk[rg * RPG + r] * delta);
    }
#if !defined(__HIPCC__) && defined(__CUDA_ARCH__)
    asm volatile("" : "+l"(base));
#endif
#pragma unroll
    for (int r = 0; r < RPG; ++r) base[r * row_stride] = s[r];
}

// S26 (STRATA_QFUSE=1): the q8_1 image of a 32-column block, written by the warp that holds those columns with
// native_quantize_q8_1_kernel's quantizer (the same XOR-tree max and sum, d = amax / 127, roundf(x / d), ds = (d, sum)).
struct GdnQ81 { half2 ds; int8_t qs[32]; };
__device__ __forceinline__ void gdn_q8_1_store(GdnQ81* __restrict__ xq, size_t idx, float xi) {
    // no contraction: xi is a product here, and fma(a, b, shfl) would round the first sum unlike the separate
    // quantizer, which reads xi from memory (S26 harness: ds.sum differed by 1 ulp without this)
#if defined(__HIPCC__)
#pragma clang fp contract(off)
#endif
    float amax = fabsf(xi), sum = xi;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
    const float d = q8_1_finite(q81_div(amax, 127.0f));   // #606: as native_quantize_q8_1_kernel - finite blocks bit for bit (#3948: and its division)
    const int8_t q = q8_1_quant(xi, d, amax);
    xq[idx / 32].qs[idx % 32] = q;
    if (idx % 32 == 0) xq[idx / 32].ds = q8_1_ds(d, sum);   // #606: clamped (the QFUSE path bypassed the finite helper)
}

template <bool ALL_OUT, bool Q>
__global__ void __launch_bounds__(S * RG) gdn_step_norm_multi_kernel(float* __restrict__ state,
                                                                     const float* __restrict__ hbuf, int C,
                                                                     const float* __restrict__ gate,
                                                                     const float* __restrict__ beta,
                                                                     const float* __restrict__ z,
                                                                     const float* __restrict__ gamma, float eps,
                                                                     float* __restrict__ y, int h_k, int h_v, int T,
                                                                     const int32_t* __restrict__ n_keep, int t_out_begin,
                                                                     GdnQ81* __restrict__ xq, GdnGroups grp = {}) {
    if (grp.n > 0) {   // group blockIdx.y - its slot's state and its rows of the window's buffers
        const int gi = blockIdx.y, f = grp.first[gi];
        state = grp.state[gi];
        hbuf += (size_t) f * C;
        gate += (size_t) f * h_v;
        beta += (size_t) f * h_v;
        z += (size_t) f * S * h_v;
        y += (size_t) f * S * h_v;
        if constexpr (Q) if (xq != nullptr) xq += (size_t) f * (size_t) (S * h_v / 32);
        T = grp.ntok[gi];
        n_keep = grp.keep[gi];
    }
    __shared__ float sk[2][S], sq[2][S];
    __shared__ float red_kv[RG][S];
    __shared__ float red_o[RG][S];
    __shared__ float wsum[S / 32];
    const int head = blockIdx.x;
    const int col = threadIdx.x;
    const int rg = threadIdx.y;
    const int qh = STRATA_GDN_QH(head, h_k, h_v);
    const int qk = S * h_k;             // q at [0, qk), k at [qk, 2qk), v at [2qk, ...)
    const int value_dim = S * h_v;
    const int n = ALL_OUT ? T : (n_keep ? *n_keep : T);
    if (n > 0) {
        if (rg == 0) sk[0][col] = hbuf[qk + qh * S + col];
        else if (rg == 1 && (ALL_OUT || 0 >= t_out_begin)) sq[0][col] = hbuf[qh * S + col];
    }
    const float gam = (rg == 0) ? gamma[col] : 0.0f;
    float s[RPG];
    float* base = state + ((size_t) (rg * RPG) * h_v + head) * S + col;
    const size_t row_stride = (size_t) h_v * S;
#pragma unroll
    for (int r = 0; r < RPG; ++r) s[r] = ALL_OUT ? __ldg(&base[r * row_stride]) : base[r * row_stride];
    for (int t = 0; t < n; ++t) {
        const int cur = t & 1, nxt = (t + 1) & 1;
        const float* ht = hbuf + (size_t) t * C;
        const bool need_out = ALL_OUT || (t >= t_out_begin);
        __syncthreads();
        if (t + 1 < n) {
            const float* ht_next = ht + C;
            const bool need_next = ALL_OUT || (t + 1 >= t_out_begin);
            if (rg == 0) sk[nxt][col] = ht_next[qk + qh * S + col];
            else if (rg == 1 && need_next) sq[nxt][col] = ht_next[qh * S + col];
        }
        const float g = __expf(gate[(size_t) t * h_v + head]);
        float kv = 0.0f;
#pragma unroll
        for (int r = 0; r < RPG; ++r) kv = fmaf(s[r], sk[cur][rg * RPG + r], kv);
        red_kv[rg][col] = kv;
        __syncthreads();
        const float kv_col = red_kv[0][col] + red_kv[1][col] + red_kv[2][col] + red_kv[3][col];
        const float delta = (ht[2 * qk + head * S + col] - g * kv_col) * beta[(size_t) t * h_v + head];
        if (!need_out) {
#pragma unroll
            for (int r = 0; r < RPG; ++r) s[r] = fmaf(g, s[r], sk[cur][rg * RPG + r] * delta);
            continue;
        }
        float o = 0.0f;
#pragma unroll
        for (int r = 0; r < RPG; ++r) {
            s[r] = fmaf(g, s[r], sk[cur][rg * RPG + r] * delta);
            o = fmaf(s[r], sq[cur][rg * RPG + r], o);
        }
        red_o[rg][col] = o;
        __syncthreads();
        float oc = 0.0f, sq_part = 0.0f;
        if (rg == 0) {
            oc = (red_o[0][col] + red_o[1][col] + red_o[2][col] + red_o[3][col]) * rsqrtf((float) S);
            sq_part = oc * oc;
        }
        // every thread takes the shuffles, as the single-token kernel does: inside the `rg == 0` branch hipcc on
        // gfx1151 gave another rounding for 3% of the outputs (gdn_parity section 5 on Aurora)
        for (int o2 = 16; o2 > 0; o2 >>= 1) sq_part += __shfl_xor_sync(0xffffffffu, sq_part, o2);
        if (rg == 0 && (col & 31) == 0) wsum[col >> 5] = sq_part;
        __syncthreads();
        if (rg == 0) {
            const float ss = wsum[0] + wsum[1] + wsum[2] + wsum[3];
            const float scale = rsqrtf(ss / (float) S + eps);
            const float zz = z[(size_t) t * value_dim + head * S + col];
            const float yv = oc * scale * gam * (1.0f / (1.0f + __expf(-zz)));
            y[(size_t) t * value_dim + head * S + col] = yv;
            if constexpr (Q) gdn_q8_1_store(xq, (size_t) (t - t_out_begin) * value_dim + head * S + col, yv);
        }
    }
    if (!ALL_OUT && n_keep != nullptr && n > 0) {
#if !defined(__HIPCC__) && defined(__CUDA_ARCH__)
        asm volatile("" : "+l"(base));
#endif
#pragma unroll
        for (int r = 0; r < RPG; ++r) base[r * row_stride] = s[r];
    }
}

#if !defined(__HIPCC__)
// Deferred recurrence is an experimental rank-one expansion: it preserves FP32 storage but changes rounding.
// Each CTA owns one (slot, head), including its counter. No host-side phase decision enters graph capture.
#if defined(__CUDACC_VER_MAJOR__) && __CUDACC_VER_MAJOR__ >= 13 && !defined(STRATA_EXPERIMENTAL_SM60)
__global__ __maxnreg__(96)
#else
__global__ __launch_bounds__(S * RG)
#endif
void gdn_deferred_kernel(GdnDeferredGroups grp, const float* h, int C,
        const float* gate, const float* beta, const float* z, const float* gamma, float eps, float* y, int hk, int hv) {
#if defined(__CUDACC_VER_MAJOR__) && __CUDACC_VER_MAJOR__ >= 13 && !defined(STRATA_EXPERIMENTAL_SM60)
    asm volatile (".pragma \"enable_smem_spilling\";");
#endif
    __shared__ float pk[kGdnDeferredR - 1][S], pd[kGdnDeferredR - 1][S], pg[kGdnDeferredR - 1];
    __shared__ float curk[S], curq[S], dotk[kGdnDeferredR - 1], dotq[kGdnDeferredR - 1];
    __shared__ float suffix[kGdnDeferredR - 1], product_shared;
    __shared__ float rk[RG][S], ro[RG][S], wk[4], wq[4], wsum[4];
    const int col = threadIdx.x, rg = threadIdx.y, tid = rg * S + col;
    const int gi = blockIdx.y, head = blockIdx.x, row = grp.first[gi], qk = S * hk;
    GdnDeferredHead* d = grp.deferred[gi] + head;
    const int cnt = d->count;
    if (cnt < 0 || cnt >= kGdnDeferredR) return;
    const float* ht = h + (size_t) row * C;
    const int qh = STRATA_GDN_QH(head, hk, hv);
    if (rg == 0) { curq[col] = ht[qh * S + col]; curk[col] = ht[qk + qh * S + col]; }
    for (int idx = tid; idx < cnt * S; idx += S * RG) {
        const int j = idx / S, c = idx % S;
        pk[j][c] = d->k[j][c]; pd[j][c] = d->delta[j][c];
    }
    if (tid < cnt) pg[tid] = d->g[tid];
    __syncthreads();
    for (int j = 0; j < cnt; ++j) {
        if (rg == 0) {
            float a = pk[j][col] * curk[col], b = pk[j][col] * curq[col];
            for (int o = 16; o; o >>= 1) { a += __shfl_xor_sync(0xffffffffu, a, o); b += __shfl_xor_sync(0xffffffffu, b, o); }
            if ((col & 31) == 0) { wk[col >> 5] = a; wq[col >> 5] = b; }
        }
        __syncthreads();
        if (tid == 0) { dotk[j] = ((wk[0] + wk[1]) + wk[2]) + wk[3]; dotq[j] = ((wq[0] + wq[1]) + wq[2]) + wq[3]; }
        __syncthreads();
    }
    float s[RPG], kv0 = 0.0f, o0 = 0.0f;
    float* base = grp.state[gi] + ((size_t)(rg * RPG) * hv + head) * S + col;
    const size_t stride = (size_t)hv * S;
#pragma unroll
    for (int r = 0; r < RPG; ++r) {
        s[r] = __ldg(&base[r * stride]);
        kv0 = fmaf(s[r], curk[rg * RPG + r], kv0);
        o0 = fmaf(s[r], curq[rg * RPG + r], o0);
    }
    rk[rg][col] = kv0; ro[rg][col] = o0;
    __syncthreads();
    if (tid == 0) {
        float p = 1.0f;
        for (int j = cnt - 1; j >= 0; --j) { suffix[j] = p; p *= pg[j]; }
        product_shared = p;
    }
    __syncthreads();
    const float product = product_shared;
    float kv = product * (((rk[0][col] + rk[1][col]) + rk[2][col]) + rk[3][col]);
    float out = product * (((ro[0][col] + ro[1][col]) + ro[2][col]) + ro[3][col]);
    for (int j = 0; j < cnt; ++j) { kv = fmaf(suffix[j] * dotk[j], pd[j][col], kv); out = fmaf(suffix[j] * dotq[j], pd[j][col], out); }
    const float g = __expf(gate[(size_t)row * hv + head]);
    const float delta = (ht[2 * qk + head * S + col] - g * kv) * beta[(size_t)row * hv + head];
    if (rg == 0) {
        float kq = curk[col] * curq[col];
        for (int o = 16; o; o >>= 1) kq += __shfl_xor_sync(0xffffffffu, kq, o);
        if ((col & 31) == 0) wk[col >> 5] = kq;
    }
    __syncthreads();
    const float kq = ((wk[0] + wk[1]) + wk[2]) + wk[3];
    float oc = fmaf(kq, delta, g * out) * rsqrtf((float)S);
    float ss = rg == 0 ? oc * oc : 0.0f;
    for (int o = 16; o; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    if (rg == 0 && (col & 31) == 0) wsum[col >> 5] = ss;
    __syncthreads();
    if (rg == 0) {
        const float scale = rsqrtf((wsum[0] + wsum[1] + wsum[2] + wsum[3]) / (float)S + eps);
        const float zz = z[(size_t)row * S * hv + head * S + col];
        y[(size_t)row * S * hv + head * S + col] = oc * scale * gamma[col] * (1.0f / (1.0f + __expf(-zz)));
    }
    if (cnt + 1 < kGdnDeferredR) {
        if (rg == 0) { d->k[cnt][col] = curk[col]; d->delta[cnt][col] = delta; if (col == 0) d->g[cnt] = g; }
        __syncthreads();
        if (tid == 0) d->count = cnt + 1;
    } else {
#pragma unroll
        for (int r = 0; r < RPG; ++r) {
            float v = g * product * s[r];
            for (int j = 0; j < cnt; ++j) v = fmaf((g * suffix[j]) * pk[j][rg * RPG + r], pd[j][col], v);
            base[r * stride] = fmaf(curk[rg * RPG + r], delta, v);
        }
        __syncthreads();
        if (tid == 0) d->count = 0;
    }
}

__global__ void __launch_bounds__(S * RG) gdn_deferred_flush_kernel(float* state, GdnDeferredHead* records, int hv) {
    __shared__ float pk[kGdnDeferredR - 1][S], pd[kGdnDeferredR - 1][S], pg[kGdnDeferredR - 1];
    const int col = threadIdx.x, rg = threadIdx.y, tid = rg * S + col, head = blockIdx.x;
    GdnDeferredHead* d = records + head;
    const int cnt = d->count;
    if (cnt <= 0 || cnt >= kGdnDeferredR) return;
    for (int i = tid; i < cnt * S; i += S * RG) { pk[i / S][i % S] = d->k[i / S][i % S]; pd[i / S][i % S] = d->delta[i / S][i % S]; }
    if (tid < cnt) pg[tid] = d->g[tid];
    __syncthreads();
    float* base = state + ((size_t)(rg * RPG) * hv + head) * S + col;
    const size_t stride = (size_t)hv * S;
#pragma unroll
    for (int r = 0; r < RPG; ++r) {
        float v = base[r * stride];
        for (int j = 0; j < cnt; ++j) v = fmaf(pg[j], v, pk[j][rg * RPG + r] * pd[j][col]);
        base[r * stride] = v;
    }
    __syncthreads();
    if (tid == 0) d->count = 0;
}
#endif  // !__HIPCC__

// S25 (STRATA_GDN_SPLIT=1): the same recurrence with each head's 128 state columns over 4 blocks of 32 columns
// (128 threads: the same (column, row group) threads, each with the same 32 state rows), so 4x the blocks of
// gdn_step_norm_multi_kernel - which ran one 512-thread block per head (32 blocks) and read the 2 MB state of a layer
// at ~60 GB/s. Every column's arithmetic is the original's; the output norm, which needs all 128 columns of a head,
// moves to gdn_out_norm_kernel: this kernel leaves the unnormalized output `oc` in y and the second kernel sums the
// squares by the same warps (columns 32w..32w+31, the same butterfly) in the same order.
// S26: OUT = false (the commit, whose outputs nobody reads) drops the output reduction and its two barriers; the
// norm kernel below has the old kernel's code shape (S x RG threads, rg 0 holding oc), which makes it bitwise equal -
// the 128-thread version differed from the old kernel by 1 ulp in ~7% of the outputs.
constexpr int GS_COLS = 32;
template<bool OUT>
__global__ void __launch_bounds__(GS_COLS * RG) gdn_step_split_kernel(float* __restrict__ state,
                                                                      const float* __restrict__ hbuf, int C,
                                                                      const float* __restrict__ gate,
                                                                      const float* __restrict__ beta,
                                                                      float* __restrict__ y, int h_k, int h_v, int T,
                                                                      const int32_t* __restrict__ n_keep,
                                                                      int t_out_begin) {
    __shared__ float sk[S], sq[S];
    __shared__ float red[RG][GS_COLS];
    const int head = blockIdx.x;
    const int c0 = blockIdx.y * GS_COLS;
    const int lc = threadIdx.x;                 // local column
    const int col = c0 + lc;
    const int rg = threadIdx.y;
    const int tid = rg * GS_COLS + lc;
    const int qh = STRATA_GDN_QH(head, h_k, h_v);
    const int qk = S * h_k;
    const int value_dim = S * h_v;
    const int n = n_keep ? *n_keep : T;
    float s[RPG];
    float* base = state + ((size_t) (rg * RPG) * h_v + head) * S + col;
    const size_t row_stride = (size_t) h_v * S;
#pragma unroll
    for (int r = 0; r < RPG; ++r) s[r] = base[r * row_stride];
    for (int t = 0; t < n; ++t) {
        const float* ht = hbuf + (size_t) t * C;
        __syncthreads();
        if (tid < S) { sk[tid] = ht[qk + qh * S + tid]; sq[tid] = ht[qh * S + tid]; }
        __syncthreads();
        const float g = __expf(gate[(size_t) t * h_v + head]);
        float kv = 0.0f;
#pragma unroll
        for (int r = 0; r < RPG; ++r) kv = fmaf(s[r], sk[rg * RPG + r], kv);
        red[rg][lc] = kv;
        __syncthreads();
        const float kv_col = red[0][lc] + red[1][lc] + red[2][lc] + red[3][lc];
        const float delta = (ht[2 * qk + head * S + col] - g * kv_col) * beta[(size_t) t * h_v + head];
        float o = 0.0f;
#pragma unroll
        for (int r = 0; r < RPG; ++r) {
            s[r] = fmaf(g, s[r], sk[rg * RPG + r] * delta);
            o = fmaf(s[r], sq[rg * RPG + r], o);
        }
        if (!OUT) continue;
        __syncthreads();
        red[rg][lc] = o;
        __syncthreads();
        if (rg == 0 && t >= t_out_begin)
            y[(size_t) t * value_dim + head * S + col] =
                (red[0][lc] + red[1][lc] + red[2][lc] + red[3][lc]) * rsqrtf((float) S);
    }
    if (n_keep != nullptr && n > 0) {
#pragma unroll
        for (int r = 0; r < RPG; ++r) base[r * row_stride] = s[r];
    }
}


// S26: the state-only replay (the commit) with its per-token inputs prefetched - gate, beta and the v column of every
// row up front, the next row's k / q while the current one computes. The arithmetic and its order are
// gdn_step_split_kernel<false>'s (gfx1151 harness: state bitwise equal; 44.5 -> 39.1 us at 1 row, 47.4 -> 40.5 at 2,
// 53.8 -> 42.9 at 4, h_v 48). With outputs the prefetch lost (register pressure), so the window keeps the plain split.
template<int MAXT>
__global__ void __launch_bounds__(GS_COLS * RG) gdn_state_replay_kernel(float* __restrict__ state,
                                                                        const float* __restrict__ hbuf, int C,
                                                                        const float* __restrict__ gate,
                                                                        const float* __restrict__ beta, int h_k,
                                                                        int h_v, int T, const int32_t* __restrict__ n_keep) {
    __shared__ float sk[S], sq[S];
    __shared__ float red[RG][GS_COLS];
    const int head = blockIdx.x;
    const int c0 = blockIdx.y * GS_COLS;
    const int lc = threadIdx.x;
    const int col = c0 + lc;
    const int rg = threadIdx.y;
    const int tid = rg * GS_COLS + lc;
    const int qh = STRATA_GDN_QH(head, h_k, h_v);
    const int qk = S * h_k;
    const int n = n_keep ? *n_keep : T;
    float gv[MAXT], bv[MAXT], vv[MAXT];
#pragma unroll
    for (int t = 0; t < MAXT; ++t) {
        if (t < n) {
            gv[t] = gate[(size_t) t * h_v + head];
            bv[t] = beta[(size_t) t * h_v + head];
            vv[t] = hbuf[(size_t) t * C + 2 * qk + head * S + col];
        }
    }
    float kn = 0.0f, qn = 0.0f;
    if (n > 0) { kn = hbuf[qk + qh * S + tid]; qn = hbuf[qh * S + tid]; }
    float s[RPG];
    float* base = state + ((size_t) (rg * RPG) * h_v + head) * S + col;
    const size_t row_stride = (size_t) h_v * S;
#pragma unroll
    for (int r = 0; r < RPG; ++r) s[r] = base[r * row_stride];
#pragma unroll
    for (int t = 0; t < MAXT; ++t) {
        if (t >= n) break;
        __syncthreads();
        sk[tid] = kn; sq[tid] = qn;
        __syncthreads();
        if (t + 1 < n) {
            const float* hn = hbuf + (size_t) (t + 1) * C;
            kn = hn[qk + qh * S + tid]; qn = hn[qh * S + tid];
        }
        const float g = __expf(gv[t]);
        float kv = 0.0f;
#pragma unroll
        for (int r = 0; r < RPG; ++r) kv = fmaf(s[r], sk[rg * RPG + r], kv);
        red[rg][lc] = kv;
        __syncthreads();
        const float kv_col = red[0][lc] + red[1][lc] + red[2][lc] + red[3][lc];
        const float delta = (vv[t] - g * kv_col) * bv[t];
        float o = 0.0f;   // unused: kept because the measured code had it (without it: 51 us instead of 39 at 1 row)
#pragma unroll
        for (int r = 0; r < RPG; ++r) {
            s[r] = fmaf(g, s[r], sk[rg * RPG + r] * delta);
            o = fmaf(s[r], sq[rg * RPG + r], o);
        }
        (void) o;
    }
    if (n_keep != nullptr && n > 0) {
#pragma unroll
        for (int r = 0; r < RPG; ++r) base[r * row_stride] = s[r];
    }
}
// y = oc * rsqrt(mean(oc^2) + eps) * gamma * sigmoid(z) per head and token: gdn_step_norm_multi_kernel's tail with its
// code shape (S x RG threads; rg 0 holds oc, the other row groups contribute 0 to wsum), reading oc from y
template<bool Q>
__global__ void __launch_bounds__(S * RG) gdn_out_norm_kernel(const float* __restrict__ z, const float* __restrict__ gamma,
                                                             float eps, float* __restrict__ y, int h_v, int T,
                                                             const int32_t* __restrict__ n_keep, int t_out_begin,
                                                             GdnQ81* __restrict__ xq) {
    __shared__ float wsum[S * RG / 32];
    const int head = blockIdx.x, t = blockIdx.y + t_out_begin, col = threadIdx.x, rg = threadIdx.y;
    const int tid = rg * S + col;
    const int n = n_keep ? *n_keep : T;
    if (t >= n) return;
    const int value_dim = S * h_v;
    float oc = 0.0f, sq_part = 0.0f;
    if (rg == 0) {
        oc = y[(size_t) t * value_dim + head * S + col];
        sq_part = oc * oc;
    }
    for (int o2 = 16; o2 > 0; o2 >>= 1) sq_part += __shfl_xor_sync(0xffffffffu, sq_part, o2);
    if ((tid & 31) == 0) wsum[tid >> 5] = sq_part;
    __syncthreads();
    if (rg == 0) {
        const float ss = wsum[0] + wsum[1] + wsum[2] + wsum[3];
        const float scale = rsqrtf(ss / (float) S + eps);
        const float zz = z[(size_t) t * value_dim + head * S + col];
        if constexpr (Q) {
            const float yv = oc * scale * gamma[col] * (1.0f / (1.0f + __expf(-zz)));
            y[(size_t) t * value_dim + head * S + col] = yv;
            gdn_q8_1_store(xq, (size_t) (t - t_out_begin) * value_dim + head * S + col, yv);
        } else {
            y[(size_t) t * value_dim + head * S + col] = oc * scale * gamma[col] * (1.0f / (1.0f + __expf(-zz)));
        }
    }
}

#if !defined(__HIPCC__) && STRATA_VERIFY_MAX_T >= 8
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
#define STRATA_GDN_PDL_RESTRICT
#else
#define STRATA_GDN_PDL_RESTRICT __restrict__
#endif

// Blackwell sm_120 1-warp BV=8 GDN recurrence (sglang#55370): GS_COLS = 8, RG = 4 -> 32 threads (1 warp/CTA),
// grid (h_v, S/8) = 512 CTAs across 170 SMs (vs 32 or 128), 0 __syncthreads() in the token loop, 1024 B SMEM,
// exact sequential (r0 + r1 + r2 + r3) shuffle reduction -> 0-ULP bitwise equal to gdn_step_split_kernel.
constexpr int GS_COLS8 = 8;
template<bool OUT, bool RO_STATE>
__global__ void __launch_bounds__(32) gdn_step_split8_kernel(float* state_, const float* hbuf_, int C,
                                                             const float* gate_, const float* beta_, float* y_,
                                                             int h_k, int h_v, int T, const int32_t* n_keep_,
                                                             int t_out_begin) {
    __shared__ __align__(16) float sk[S], sq[S];
    const int head = blockIdx.x;
    const int c0 = blockIdx.y * GS_COLS8;
    const int lane = threadIdx.x;        // 0..31 (single warp)
    const int lc = lane & 7;             // 0..7: local column
    const int rg = lane >> 3;            // 0..3: row group
    const int col = c0 + lc;
    const int qh = STRATA_GDN_QH(head, h_k, h_v);
    const int qk = S * h_k;
    const int value_dim = S * h_v;
    const size_t row_stride = (size_t) h_v * S;

    float s[RPG];
    if constexpr (RO_STATE) {
        // Verify windows never mutate `state`: prefetch the 2 MB state tensor before pdl_wait() to hide DRAM latency behind conv/SiLU.
        const float* base_ro = state_ + ((size_t) (rg * RPG) * h_v + head) * S + col;
#pragma unroll
        for (int r = 0; r < RPG; ++r) s[r] = base_ro[r * row_stride];
    }

    pdl_wait();
    float* STRATA_GDN_PDL_RESTRICT state = state_;
    const float* STRATA_GDN_PDL_RESTRICT hbuf = hbuf_;
    const float* STRATA_GDN_PDL_RESTRICT gate = gate_;
    const float* STRATA_GDN_PDL_RESTRICT beta = beta_;
    float* STRATA_GDN_PDL_RESTRICT y = y_;
    const int32_t* STRATA_GDN_PDL_RESTRICT n_keep = n_keep_;

    const int n = RO_STATE ? T : (n_keep ? *n_keep : T);
    float* base = state + ((size_t) (rg * RPG) * h_v + head) * S + col;
    if constexpr (!RO_STATE) {
#pragma unroll
        for (int r = 0; r < RPG; ++r) s[r] = base[r * row_stride];
    }

    const float inv_sqrt_s = rsqrtf((float) S);
    for (int t = 0; t < n; ++t) {
        const float* ht = hbuf + (size_t) t * C;
        *reinterpret_cast<float4*>(&sk[lane * 4]) = *reinterpret_cast<const float4*>(ht + qk + qh * S + lane * 4);
        *reinterpret_cast<float4*>(&sq[lane * 4]) = *reinterpret_cast<const float4*>(ht + qh * S + lane * 4);
        __syncwarp();

        const float g = __expf(gate[(size_t) t * h_v + head]);
        float kv = 0.0f;
#pragma unroll
        for (int r = 0; r < RPG; ++r) kv = fmaf(s[r], sk[rg * RPG + r], kv);
        const float k0 = __shfl_sync(0xffffffffu, kv, lc + 0);
        const float k1 = __shfl_sync(0xffffffffu, kv, lc + 8);
        const float k2 = __shfl_sync(0xffffffffu, kv, lc + 16);
        const float k3 = __shfl_sync(0xffffffffu, kv, lc + 24);
        const float kv_col = k0 + k1 + k2 + k3;

        const float delta = (ht[2 * qk + head * S + col] - g * kv_col) * beta[(size_t) t * h_v + head];
        float o = 0.0f;
#pragma unroll
        for (int r = 0; r < RPG; ++r) {
            s[r] = fmaf(g, s[r], sk[rg * RPG + r] * delta);
            o = fmaf(s[r], sq[rg * RPG + r], o);
        }
        if constexpr (OUT) {
            const float o0 = __shfl_sync(0xffffffffu, o, lc + 0);
            const float o1 = __shfl_sync(0xffffffffu, o, lc + 8);
            const float o2 = __shfl_sync(0xffffffffu, o, lc + 16);
            const float o3 = __shfl_sync(0xffffffffu, o, lc + 24);
            if (rg == 0 && t >= t_out_begin)
                y[(size_t) t * value_dim + head * S + col] = (o0 + o1 + o2 + o3) * inv_sqrt_s;
        }
    }
    if constexpr (!RO_STATE) {
        if (n_keep != nullptr && n > 0) {
#if !defined(__HIPCC__) && defined(__CUDA_ARCH__)
            asm volatile("" : "+l"(base));
#endif
#pragma unroll
            for (int r = 0; r < RPG; ++r) base[r * row_stride] = s[r];
        }
    }
    pdl_trigger();
}

// PDL-aware output norm matching gdn_out_norm_kernel bit-for-bit (plain pointer signature for check_pdl_restrict).
template<bool Q>
__global__ void __launch_bounds__(S * RG) gdn_out_norm_pdl_kernel(const float* z_, const float* gamma_, float eps,
                                                                  float* y_, int h_v, int T, const int32_t* n_keep_,
                                                                  int t_out_begin, GdnQ81* xq_) {
    __shared__ float wsum[S * RG / 32];
    const int head = blockIdx.x, t = blockIdx.y + t_out_begin, col = threadIdx.x, rg = threadIdx.y;
    const int tid = rg * S + col;
    const float gval = gamma_[col];
    pdl_wait();
    const float* STRATA_GDN_PDL_RESTRICT z = z_;
    float* STRATA_GDN_PDL_RESTRICT y = y_;
    const int32_t* STRATA_GDN_PDL_RESTRICT n_keep = n_keep_;
    GdnQ81* STRATA_GDN_PDL_RESTRICT xq = xq_;
    const int n = n_keep ? *n_keep : T;
    if (t >= n) { pdl_trigger(); return; }
    const int value_dim = S * h_v;
    float oc = 0.0f, sq_part = 0.0f;
    if (rg == 0) {
        oc = y[(size_t) t * value_dim + head * S + col];
        sq_part = oc * oc;
    }
    for (int o2 = 16; o2 > 0; o2 >>= 1) sq_part += __shfl_xor_sync(0xffffffffu, sq_part, o2);
    if ((tid & 31) == 0) wsum[tid >> 5] = sq_part;
    __syncthreads();
    pdl_trigger();
    if (rg == 0) {
        const float ss = wsum[0] + wsum[1] + wsum[2] + wsum[3];
        const float scale = rsqrtf(ss / (float) S + eps);
        const float zz = z[(size_t) t * value_dim + head * S + col];
        if constexpr (Q) {
            const float yv = oc * scale * gval * (1.0f / (1.0f + __expf(-zz)));
            y[(size_t) t * value_dim + head * S + col] = yv;
            gdn_q8_1_store(xq, (size_t) (t - t_out_begin) * value_dim + head * S + col, yv);
        } else {
            y[(size_t) t * value_dim + head * S + col] = oc * scale * gval * (1.0f / (1.0f + __expf(-zz)));
        }
    }
}

__device__ __forceinline__ void gdn_cp_async_16b(void* smem_dst, const void* gmem_src) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const uint32_t saddr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(saddr), "l"(gmem_src) : "memory");
#else
    *reinterpret_cast<float4*>(smem_dst) = *reinterpret_cast<const float4*>(gmem_src);
#endif
}
__device__ __forceinline__ void gdn_cp_async_commit() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}
template<int N>
__device__ __forceinline__ void gdn_cp_async_wait() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
#endif
}

// Wide-64 0-ULP bit-exact pipelined GDN recurrence (WARPS in {1, 2, 4}, CH=4 tokens/stage).
// Each warp independently handles 8 columns x 4 row-groups (exact r0+r1+r2+r3 intra-warp shuffle -> 0-ULP memcmp==0
// vs fused_gdn_step_norm and gdn_step_split_kernel, zero SMEM red[][] barriers). Double-buffered 16B cp.async.cg
// stages CH=4 tokens of sk/sq into 8 KiB SMEM (WARPS=1: 512 CTAs, 0 __syncthreads() ever; WARPS=2: 256 CTAs,
// 2x fewer L2 k/q loads; WARPS=4: 128 CTAs, 4x fewer L2 k/q loads), with pre-pdl_wait() state prefetch on verify
// windows (RO_STATE=true) and pdl_trigger() waking 128-thread gdn_out_norm_pdl_128_kernel.
template<int WARPS, int CH, bool OUT, bool RO_STATE>
__global__ void __launch_bounds__(WARPS * 32, WARPS == 1 ? 8 : (WARPS == 2 ? 4 : 4)) gdn_step_w64_pipe_kernel(
    float* state_, const float* hbuf_, int C, const float* gate_, const float* beta_, float* y_,
    int h_k, int h_v, int T, const int32_t* n_keep_, int t_out_begin) {
    static_assert(WARPS == 1 || WARPS == 2 || WARPS == 4, "WARPS must divide S/8=16");
    static_assert(CH == 4, "CH=4 matches 8 KiB SMEM double-buffered tile");
    __shared__ __align__(16) float sk[2][CH][S];
    __shared__ __align__(16) float sq[2][CH][S];

    const int head = (int) blockIdx.x;
    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int lc = lane & 7;
    const int rg = lane >> 3;
    const int col = ((int) blockIdx.y * WARPS + warp) * GS_COLS8 + lc;
    const int qh = STRATA_GDN_QH(head, h_k, h_v);
    const int qk = S * h_k;
    const int value_dim = S * h_v;
    const size_t row_stride = (size_t) h_v * S;

    float s[RPG];
    if constexpr (RO_STATE) {
        const float* base_ro = state_ + ((size_t) (rg * RPG) * h_v + head) * S + col;
#pragma unroll
        for (int r = 0; r < RPG; ++r) s[r] = base_ro[r * row_stride];
    }

    pdl_wait();
    float* STRATA_GDN_PDL_RESTRICT state = state_;
    const float* STRATA_GDN_PDL_RESTRICT hbuf = hbuf_;
    const float* STRATA_GDN_PDL_RESTRICT gate = gate_;
    const float* STRATA_GDN_PDL_RESTRICT beta = beta_;
    float* STRATA_GDN_PDL_RESTRICT y = y_;
    const int32_t* STRATA_GDN_PDL_RESTRICT n_keep = n_keep_;

    const int n = RO_STATE ? T : (n_keep ? *n_keep : T);
    float* base = state + ((size_t) (rg * RPG) * h_v + head) * S + col;
    if constexpr (!RO_STATE) {
#pragma unroll
        for (int r = 0; r < RPG; ++r) s[r] = base[r * row_stride];
    }

    auto stage_chunk = [&](int buf, int t0) {
        constexpr int STEP = WARPS * 32;
#pragma unroll
        for (int idx = tid; idx < CH * 32; idx += STEP) {
            const int dt = idx >> 5;
            const int v4 = idx & 31;
            const int tt = t0 + dt;
            if (tt < n) {
                const float* ht = hbuf + (size_t) tt * C;
                gdn_cp_async_16b(&sk[buf][dt][v4 * 4], ht + qk + qh * S + v4 * 4);
                if constexpr (OUT) gdn_cp_async_16b(&sq[buf][dt][v4 * 4], ht + qh * S + v4 * 4);
            }
        }
        gdn_cp_async_commit();
    };

    const float inv_sqrt_s = rsqrtf((float) S);
    if (n > 0) {
        stage_chunk(0, 0);
        int cur = 0;
        for (int t0 = 0; t0 < n; t0 += CH) {
            const int nxt = cur ^ 1;
            const bool has_next = (t0 + CH) < n;
            if (has_next) {
                stage_chunk(nxt, t0 + CH);
                gdn_cp_async_wait<1>();
            } else {
                gdn_cp_async_wait<0>();
            }
            if constexpr (WARPS == 1) __syncwarp();
            else __syncthreads();

            const int c_len = (n - t0 < CH) ? (n - t0) : CH;
            float gv[CH], bv[CH], vv[CH];
#pragma unroll
            for (int dt = 0; dt < CH; ++dt) {
                if (dt < c_len) {
                    const int tt = t0 + dt;
                    gv[dt] = gate[(size_t) tt * h_v + head];
                    bv[dt] = beta[(size_t) tt * h_v + head];
                    vv[dt] = hbuf[(size_t) tt * C + 2 * qk + head * S + col];
                }
            }

            for (int dt = 0; dt < c_len; ++dt) {
                const int tt = t0 + dt;
                const float g = __expf(gv[dt]);
                const float* k_ptr = &sk[cur][dt][rg * RPG];
                float kv = 0.0f;
#pragma unroll
                for (int r4 = 0; r4 < RPG / 4; ++r4) {
                    const float4 kv4 = *reinterpret_cast<const float4*>(k_ptr + r4 * 4);
                    kv = fmaf(s[r4 * 4 + 0], kv4.x, kv);
                    kv = fmaf(s[r4 * 4 + 1], kv4.y, kv);
                    kv = fmaf(s[r4 * 4 + 2], kv4.z, kv);
                    kv = fmaf(s[r4 * 4 + 3], kv4.w, kv);
                }
                const float k0 = __shfl_sync(0xffffffffu, kv, lc + 0);
                const float k1 = __shfl_sync(0xffffffffu, kv, lc + 8);
                const float k2 = __shfl_sync(0xffffffffu, kv, lc + 16);
                const float k3 = __shfl_sync(0xffffffffu, kv, lc + 24);
                const float kv_col = k0 + k1 + k2 + k3;

                const float delta = (vv[dt] - g * kv_col) * bv[dt];
                if constexpr (OUT) {
                    const float* q_ptr = &sq[cur][dt][rg * RPG];
                    float o = 0.0f;
#pragma unroll
                    for (int r4 = 0; r4 < RPG / 4; ++r4) {
                        const float4 kv4 = *reinterpret_cast<const float4*>(k_ptr + r4 * 4);
                        const float4 qv4 = *reinterpret_cast<const float4*>(q_ptr + r4 * 4);
                        s[r4 * 4 + 0] = fmaf(g, s[r4 * 4 + 0], kv4.x * delta);
                        o = fmaf(s[r4 * 4 + 0], qv4.x, o);
                        s[r4 * 4 + 1] = fmaf(g, s[r4 * 4 + 1], kv4.y * delta);
                        o = fmaf(s[r4 * 4 + 1], qv4.y, o);
                        s[r4 * 4 + 2] = fmaf(g, s[r4 * 4 + 2], kv4.z * delta);
                        o = fmaf(s[r4 * 4 + 2], qv4.z, o);
                        s[r4 * 4 + 3] = fmaf(g, s[r4 * 4 + 3], kv4.w * delta);
                        o = fmaf(s[r4 * 4 + 3], qv4.w, o);
                    }
                    const float o0 = __shfl_sync(0xffffffffu, o, lc + 0);
                    const float o1 = __shfl_sync(0xffffffffu, o, lc + 8);
                    const float o2 = __shfl_sync(0xffffffffu, o, lc + 16);
                    const float o3 = __shfl_sync(0xffffffffu, o, lc + 24);
                    if (rg == 0 && tt >= t_out_begin)
                        y[(size_t) tt * value_dim + head * S + col] = (o0 + o1 + o2 + o3) * inv_sqrt_s;
                } else {
#pragma unroll
                    for (int r4 = 0; r4 < RPG / 4; ++r4) {
                        const float4 kv4 = *reinterpret_cast<const float4*>(k_ptr + r4 * 4);
                        s[r4 * 4 + 0] = fmaf(g, s[r4 * 4 + 0], kv4.x * delta);
                        s[r4 * 4 + 1] = fmaf(g, s[r4 * 4 + 1], kv4.y * delta);
                        s[r4 * 4 + 2] = fmaf(g, s[r4 * 4 + 2], kv4.z * delta);
                        s[r4 * 4 + 3] = fmaf(g, s[r4 * 4 + 3], kv4.w * delta);
                    }
                }
            }
            if constexpr (WARPS > 1) __syncthreads();
            else __syncwarp();
            cur = nxt;
        }
    }
    if constexpr (!RO_STATE) {
        if (n_keep != nullptr && n > 0) {
#if !defined(__HIPCC__) && defined(__CUDA_ARCH__)
            asm volatile("" : "+l"(base));
#endif
#pragma unroll
            for (int r = 0; r < RPG; ++r) base[r * row_stride] = s[r];
        }
    }
    pdl_trigger();
}

// 128-thread (4-warp, 0 dead warps) PDL-aware output norm: 0-ULP bit-exact match to gdn_out_norm_pdl_kernel
// (eliminates 384/512 idle threads per CTA -> 4x CTA throughput across 2,048 CTAs at T=64).
template<bool Q>
__global__ void __launch_bounds__(S) gdn_out_norm_pdl_128_kernel(
    const float* z_, const float* gamma_, float eps, float* y_, int h_v, int T,
    const int32_t* n_keep_, int t_out_begin, GdnQ81* xq_) {
    __shared__ float wsum[4];
    const int head = (int) blockIdx.x;
    const int t = (int) blockIdx.y + t_out_begin;
    const int col = (int) threadIdx.x;
    const float gval = gamma_[col];
    pdl_wait();
    const float* STRATA_GDN_PDL_RESTRICT z = z_;
    float* STRATA_GDN_PDL_RESTRICT y = y_;
    const int32_t* STRATA_GDN_PDL_RESTRICT n_keep = n_keep_;
    GdnQ81* STRATA_GDN_PDL_RESTRICT xq = xq_;
    const int n = n_keep ? *n_keep : T;
    if (t >= n) { pdl_trigger(); return; }
    const int value_dim = S * h_v;
    const float oc = y[(size_t) t * value_dim + head * S + col];
    float sq_part = oc * oc;
#pragma unroll
    for (int o2 = 16; o2 > 0; o2 >>= 1) sq_part += __shfl_xor_sync(0xffffffffu, sq_part, o2);
    if ((col & 31) == 0) wsum[col >> 5] = sq_part;
    __syncthreads();
    pdl_trigger();
    const float ss = wsum[0] + wsum[1] + wsum[2] + wsum[3];
    const float scale = rsqrtf(ss / (float) S + eps);
    const float zz = z[(size_t) t * value_dim + head * S + col];
    const float yv = oc * scale * gval * (1.0f / (1.0f + __expf(-zz)));
    y[(size_t) t * value_dim + head * S + col] = yv;
    if constexpr (Q) {
        gdn_q8_1_store(xq, (size_t) (t - t_out_begin) * value_dim + head * S + col, yv);
    }
}
#endif


#if defined(__HIPCC__) && !defined(STRATA_HIP_GFX906)
// R9700 (gfx1201, wave32): 2-way BF16 WMMA GDN alpha+beta gate projection (64 rows x 2048 K, T <= 16).
__global__ void __launch_bounds__(256) gdn_ab_wmma_r97_kernel(
    const float* __restrict__ x, const uint16_t* __restrict__ wa, const uint16_t* __restrict__ wb,
    const float* __restrict__ dt, const float* __restrict__ ssm_a,
    float* __restrict__ gate, float* __restrict__ beta, int n_tok) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1200__) || defined(__gfx1201__))
    using bf16x8_t = __bf16 __attribute__((ext_vector_type(8)));
    using f32x8_t  = float  __attribute__((ext_vector_type(8)));
    const int tid  = (int) threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int l16  = lane & 15;
    const int hi   = lane >> 4;
    const int bx   = (int) blockIdx.x;
    const bool is_beta = (bx >= 2);
    const int row0 = (bx & 1) * 16;
    const int r_my = row0 + l16;
    const int k_base = wave * 256;
    const uint16_t* w_row = (is_beta ? wb : wa) + (size_t) r_my * 2048u + k_base;
    const float* x_tok = (l16 < n_tok) ? (x + (size_t) l16 * 2048u + k_base) : nullptr;

    f32x8_t c_hi = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    f32x8_t c_cor = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll 1
    for (int ks = 0; ks < 256; ks += 16) {
        const uint4 wv = *reinterpret_cast<const uint4*>(w_row + ks + hi * 8);
        const uint32_t wa4[4] = {wv.x, wv.y, wv.z, wv.w};
        const bf16x8_t a = __builtin_bit_cast(bf16x8_t, wa4);
        // Exact 3-way BF16 split of FP32 x (x = x_hi + x_md + x_lo): FULL 24-bit FP32 mantissa (0 bits lost!)
        uint32_t xb_hi[4] = {0u, 0u, 0u, 0u};
        uint32_t xb_md[4] = {0u, 0u, 0u, 0u};
        uint32_t xb_lo[4] = {0u, 0u, 0u, 0u};
        if (x_tok != nullptr) {
            const float4 x0 = *reinterpret_cast<const float4*>(x_tok + ks + hi * 8);
            const float4 x1 = *reinterpret_cast<const float4*>(x_tok + ks + hi * 8 + 4);
            auto split3 = [](float v, uint32_t& h, uint32_t& m, uint32_t& l) {
                uint32_t u = __float_as_uint(v);
                uint32_t uh = (u + 0x7fffu + ((u >> 16) & 1u)) & 0xffff0000u;
                float r1 = v - __uint_as_float(uh);
                uint32_t u1 = __float_as_uint(r1);
                uint32_t um = (u1 + 0x7fffu + ((u1 >> 16) & 1u)) & 0xffff0000u;
                float r2 = r1 - __uint_as_float(um);
                uint32_t u2 = __float_as_uint(r2);
                uint32_t ul = (u2 + 0x7fffu + ((u2 >> 16) & 1u)) >> 16;
                h = uh >> 16; m = um >> 16; l = ul;
            };
            uint32_t h0, m0, l0, h1, m1, l1;
            split3(x0.x, h0, m0, l0); split3(x0.y, h1, m1, l1); xb_hi[0] = h0 | (h1 << 16); xb_md[0] = m0 | (m1 << 16); xb_lo[0] = l0 | (l1 << 16);
            split3(x0.z, h0, m0, l0); split3(x0.w, h1, m1, l1); xb_hi[1] = h0 | (h1 << 16); xb_md[1] = m0 | (m1 << 16); xb_lo[1] = l0 | (l1 << 16);
            split3(x1.x, h0, m0, l0); split3(x1.y, h1, m1, l1); xb_hi[2] = h0 | (h1 << 16); xb_md[2] = m0 | (m1 << 16); xb_lo[2] = l0 | (l1 << 16);
            split3(x1.z, h0, m0, l0); split3(x1.w, h1, m1, l1); xb_hi[3] = h0 | (h1 << 16); xb_md[3] = m0 | (m1 << 16); xb_lo[3] = l0 | (l1 << 16);
        }
        const bf16x8_t b_hi = __builtin_bit_cast(bf16x8_t, xb_hi);
        const bf16x8_t b_md = __builtin_bit_cast(bf16x8_t, xb_md);
        const bf16x8_t b_lo = __builtin_bit_cast(bf16x8_t, xb_lo);
        c_cor = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, b_lo, c_cor);
        c_cor = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, b_md, c_cor);
        c_hi  = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, b_hi, c_hi);
    }
    __shared__ float red[8][16][16];
    if (l16 < n_tok) {
#pragma unroll
        for (int k = 0; k < 8; ++k) red[wave][l16][hi * 8 + k] = c_hi[k] + c_cor[k];
    }
    __syncthreads();
    const int tk = tid >> 4;
    const int rr = tid & 15;
    if (tk < n_tok) {
        float a = 0.0f;
#pragma unroll
        for (int wv = 0; wv < 8; ++wv) a += red[wv][tk][rr];
        const int r = row0 + rr;
        if (is_beta) {
            beta[(size_t) tk * 32u + r] = 1.0f / (1.0f + __expf(-a));
        } else {
            const float v = a + dt[r];
            const float sp = v > 20.0f ? v : log1pf(__expf(v));
            gate[(size_t) tk * 32u + r] = sp * ssm_a[r];
        }
    }
#else
    (void) x; (void) wa; (void) wb; (void) dt; (void) ssm_a; (void) gate; (void) beta; (void) n_tok;
#endif
}


__global__ void __launch_bounds__(256) gdn_ab_wmma_t32_r97_kernel(
    const float* __restrict__ x, const uint16_t* __restrict__ wa, const uint16_t* __restrict__ wb,
    const float* __restrict__ dt, const float* __restrict__ ssm_a,
    float* __restrict__ gate, float* __restrict__ beta, int n_tok) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1200__) || defined(__gfx1201__))
    using bf16x8_t = __bf16 __attribute__((ext_vector_type(8)));
    using f32x8_t  = float  __attribute__((ext_vector_type(8)));
    const int tid  = (int) threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int l16  = lane & 15;
    const int hi   = lane >> 4;
    const int bx   = (int) blockIdx.x;
    const bool is_beta = (bx >= 2);
    const int row0 = (bx & 1) * 16;
    const int r_my = row0 + l16;
    const int k_base = wave * 256;
    const uint16_t* w_row = (is_beta ? wb : wa) + (size_t) r_my * 2048u + k_base;

    auto split3 = [](float v, uint32_t& h, uint32_t& m, uint32_t& l) {
        uint32_t u = __float_as_uint(v);
        uint32_t uh = (u + 0x7fffu + ((u >> 16) & 1u)) & 0xffff0000u;
        float r1 = v - __uint_as_float(uh);
        uint32_t u1 = __float_as_uint(r1);
        uint32_t um = (u1 + 0x7fffu + ((u1 >> 16) & 1u)) & 0xffff0000u;
        float r2 = r1 - __uint_as_float(um);
        uint32_t u2 = __float_as_uint(r2);
        uint32_t ul = (u2 + 0x7fffu + ((u2 >> 16) & 1u)) >> 16;
        h = uh >> 16; m = um >> 16; l = ul;
    };

    f32x8_t c_hi[2]  = {{0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f},{0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f}};
    f32x8_t c_cor[2] = {{0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f},{0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f}};
#pragma unroll 1
    for (int ks = 0; ks < 256; ks += 16) {
        const uint4 wv = *reinterpret_cast<const uint4*>(w_row + ks + hi * 8);
        const uint32_t wa4[4] = {wv.x, wv.y, wv.z, wv.w};
        const bf16x8_t a = __builtin_bit_cast(bf16x8_t, wa4);
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            const int tk = mt * 16 + l16;
            uint32_t xb_hi[4] = {0u, 0u, 0u, 0u};
            uint32_t xb_md[4] = {0u, 0u, 0u, 0u};
            uint32_t xb_lo[4] = {0u, 0u, 0u, 0u};
            if (tk < n_tok) {
                const float* xp = x + (size_t) tk * 2048u + k_base + ks + hi * 8;
                const float4 x0 = *reinterpret_cast<const float4*>(xp);
                const float4 x1 = *reinterpret_cast<const float4*>(xp + 4);
                uint32_t h0, m0, l0, h1, m1, l1;
                split3(x0.x, h0, m0, l0); split3(x0.y, h1, m1, l1); xb_hi[0] = h0 | (h1 << 16); xb_md[0] = m0 | (m1 << 16); xb_lo[0] = l0 | (l1 << 16);
                split3(x0.z, h0, m0, l0); split3(x0.w, h1, m1, l1); xb_hi[1] = h0 | (h1 << 16); xb_md[1] = m0 | (m1 << 16); xb_lo[1] = l0 | (l1 << 16);
                split3(x1.x, h0, m0, l0); split3(x1.y, h1, m1, l1); xb_hi[2] = h0 | (h1 << 16); xb_md[2] = m0 | (m1 << 16); xb_lo[2] = l0 | (l1 << 16);
                split3(x1.z, h0, m0, l0); split3(x1.w, h1, m1, l1); xb_hi[3] = h0 | (h1 << 16); xb_md[3] = m0 | (m1 << 16); xb_lo[3] = l0 | (l1 << 16);
            }
            c_cor[mt] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, __builtin_bit_cast(bf16x8_t, xb_lo), c_cor[mt]);
            c_cor[mt] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, __builtin_bit_cast(bf16x8_t, xb_md), c_cor[mt]);
            c_hi[mt]  = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, __builtin_bit_cast(bf16x8_t, xb_hi), c_hi[mt]);
        }
    }
    __shared__ float red[8][32][16];
#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
        const int tk = mt * 16 + l16;
        if (tk < n_tok) {
#pragma unroll
            for (int k = 0; k < 8; ++k) red[wave][tk][hi * 8 + k] = c_hi[mt][k] + c_cor[mt][k];
        }
    }
    __syncthreads();
    for (int idx = tid; idx < n_tok * 16; idx += 256) {
        const int tk = idx >> 4;
        const int rr = idx & 15;
        float a = 0.0f;
#pragma unroll
        for (int wv = 0; wv < 8; ++wv) a += red[wv][tk][rr];
        const int r = row0 + rr;
        if (is_beta) {
            beta[(size_t) tk * 32u + r] = 1.0f / (1.0f + __expf(-a));
        } else {
            const float v = a + dt[r];
            const float sp = v > 20.0f ? v : log1pf(__expf(v));
            gate[(size_t) tk * 32u + r] = sp * ssm_a[r];
        }
    }
#else
    (void) x; (void) wa; (void) wb; (void) dt; (void) ssm_a; (void) gate; (void) beta; (void) n_tok;
#endif
}

// R9700 (gfx1201, wave32): 512-CTA, 1-wave32/CTA, 0-barrier, 0-ULP bit-exact GDN recurrence (GS_COLS8 = 8, RG = 4).
template<bool OUT, bool RO_STATE>
__global__ void __launch_bounds__(32) gdn_step_split8_r97_kernel(
    float* __restrict__ state, const float* __restrict__ hbuf, int C,
    const float* __restrict__ gate, const float* __restrict__ beta, float* __restrict__ y,
    int h_k, int h_v, int T, const int32_t* __restrict__ n_keep, int t_out_begin) {
    __shared__ __align__(16) float sk[S], sq[S];
    const int head = (int) blockIdx.x;
    const int c0 = (int) blockIdx.y * 8;
    const int lane = (int) threadIdx.x;
    const int lc = lane & 7;
    const int rg = lane >> 3;
    const int col = c0 + lc;
    const int qh = STRATA_GDN_QH(head, h_k, h_v);
    const int qk = S * h_k;
    const int value_dim = S * h_v;
    const size_t row_stride = (size_t) h_v * S;
    const int n = RO_STATE ? T : (n_keep ? *n_keep : T);

    float s[RPG];
    float* base = state + ((size_t) (rg * RPG) * h_v + head) * S + col;
#pragma unroll
    for (int r = 0; r < RPG; ++r) s[r] = base[r * row_stride];

    const float inv_sqrt_s = rsqrtf((float) S);
    for (int t = 0; t < n; ++t) {
        const float* ht = hbuf + (size_t) t * C;
        *reinterpret_cast<float4*>(&sk[lane * 4]) = *reinterpret_cast<const float4*>(ht + qk + qh * S + lane * 4);
        *reinterpret_cast<float4*>(&sq[lane * 4]) = *reinterpret_cast<const float4*>(ht + qh * S + lane * 4);
        #if defined(__HIP_DEVICE_COMPILE__)
        __builtin_amdgcn_wave_barrier();
#endif

        const float g = __expf(gate[(size_t) t * h_v + head]);
        float kv = 0.0f;
#pragma unroll
        for (int r = 0; r < RPG; ++r) kv = fmaf(s[r], sk[rg * RPG + r], kv);
        const float k0 = __shfl_sync(0xffffffffu, kv, lc + 0);
        const float k1 = __shfl_sync(0xffffffffu, kv, lc + 8);
        const float k2 = __shfl_sync(0xffffffffu, kv, lc + 16);
        const float k3 = __shfl_sync(0xffffffffu, kv, lc + 24);
        const float kv_col = ((k0 + k1) + k2) + k3;

        const float delta = (ht[2 * qk + head * S + col] - g * kv_col) * beta[(size_t) t * h_v + head];
        float o = 0.0f;
#pragma unroll
        for (int r = 0; r < RPG; ++r) {
            s[r] = fmaf(g, s[r], sk[rg * RPG + r] * delta);
            o = fmaf(s[r], sq[rg * RPG + r], o);
        }
        if constexpr (OUT) {
            const float o0 = __shfl_sync(0xffffffffu, o, lc + 0);
            const float o1 = __shfl_sync(0xffffffffu, o, lc + 8);
            const float o2 = __shfl_sync(0xffffffffu, o, lc + 16);
            const float o3 = __shfl_sync(0xffffffffu, o, lc + 24);
            if (rg == 0 && t >= t_out_begin)
                y[(size_t) t * value_dim + head * S + col] = (((o0 + o1) + o2) + o3) * inv_sqrt_s;
        }
    }
    if constexpr (!RO_STATE) {
        if (n_keep != nullptr && n > 0) {
#pragma unroll
            for (int r = 0; r < RPG; ++r) base[r * row_stride] = s[r];
        }
    }
}

template<bool Q>
__global__ void __launch_bounds__(S) gdn_out_norm_r97_kernel(
    const float* __restrict__ z, const float* __restrict__ gamma, float eps,
    float* __restrict__ y, int h_v, int T, const int32_t* __restrict__ n_keep,
    int t_out_begin, GdnQ81* __restrict__ xq) {
    __shared__ float wsum[4];
    const int head = (int) blockIdx.x;
    const int t = (int) blockIdx.y + t_out_begin;
    const int col = (int) threadIdx.x;
    const int n = n_keep ? *n_keep : T;
    if (t >= n) return;
    const int value_dim = S * h_v;
    const float oc = y[(size_t) t * value_dim + head * S + col];
    float sq_part = oc * oc;
#pragma unroll
    for (int o2 = 16; o2 > 0; o2 >>= 1) sq_part += __shfl_xor_sync(0xffffffffu, sq_part, o2);
    if ((col & 31) == 0) wsum[col >> 5] = sq_part;
    __syncthreads();
    const float ss = wsum[0] + wsum[1] + wsum[2] + wsum[3];
    const float scale = rsqrtf(ss / (float) S + eps);
    const float zz = z[(size_t) t * value_dim + head * S + col];
    const float yv = oc * scale * gamma[col] * (1.0f / (1.0f + __expf(-zz)));
    y[(size_t) t * value_dim + head * S + col] = yv;
    if constexpr (Q) {
        gdn_q8_1_store(xq, (size_t) (t - t_out_begin) * value_dim + head * S + col, yv);
    }
}
#endif

__global__ void embedding_gather_dev_kernel(const uint8_t* __restrict__ codes, const float* __restrict__ scales,
                                            const float* __restrict__ offsets, const int32_t* __restrict__ tokens,
                                            int64_t n, int code_bits, int code_bias, int group_elems,
                                            unsigned long long row_codes, unsigned long long row_groups,
                                            float* __restrict__ out) {
    const int t = blockIdx.y;
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const unsigned long long token = (unsigned long long) tokens[t];
    const uint8_t* c = codes + token * row_codes;
    const float* sc = scales + token * row_groups;
    const float* of = offsets ? offsets + token * row_groups : nullptr;
    const int per_byte = 8 / code_bits;
    const unsigned mask = (1u << code_bits) - 1u;
    const int code = (c[i / per_byte] >> ((i % per_byte) * code_bits)) & mask;
    const int64_t group = i / group_elems;
    const float product = __fmul_rn((float) (code + code_bias), sc[group]);
    out[(size_t) t * n + i] = __fadd_rn(product, of ? of[group] : 0.0f);
}

__global__ void broadcast_streams_kernel(const float* __restrict__ x, float* __restrict__ R, int64_t n, int hc) {
    const int t = blockIdx.y;
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n * hc) return;
    R[(size_t) t * n * hc + i] = x[(size_t) t * n + i % n];
}

__global__ void hc_mean_streams_kernel(const float* __restrict__ R, float* __restrict__ out, int64_t n, int hc) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float s = 0.0f;
    for (int c = 0; c < hc; ++c) s += R[(size_t) c * n + i];
    out[i] = s / (float) hc;
}

__global__ void route_marginal_stats_kernel(const int32_t* __restrict__ ids, int n, int k, unsigned long long* acc) {
    const int r = threadIdx.x;
    if (r >= n) return;
    int fresh = 0;
    for (int j = 0; j < k; ++j) {
        const int32_t e = ids[r * k + j];
        bool seen = false;
        for (int j2 = 0; j2 < j && !seen; ++j2) seen = ids[r * k + j2] == e;
        for (int r2 = 0; r2 < r && !seen; ++r2)
            for (int j2 = 0; j2 < k && !seen; ++j2) seen = ids[r2 * k + j2] == e;
        if (!seen) ++fresh;
    }
    atomicAdd(acc + r, (unsigned long long) fresh);
}

__global__ void copy_indexed_kernel(float* __restrict__ dst, const float* __restrict__ src, int64_t stride,
                                    const int32_t* __restrict__ index, int64_t n) {
    const int idx = *index;
    if (idx < 0) return;
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x)
        dst[i] = src[(size_t) idx * stride + i];
}

__global__ void fetch_blobs_kernel(const unsigned long long* __restrict__ src, const int32_t* __restrict__ n,
                                   uint4* __restrict__ dst, long long per, const unsigned long long* __restrict__ dst2) {
    const long long total = (long long) *n * per;
    long long kd = -1;
    uint4* d = nullptr;
    for (long long i = (long long) blockIdx.x * blockDim.x + threadIdx.x; i < total;
         i += (long long) gridDim.x * blockDim.x) {
        const long long k = i / per, off = i - k * per;
        if (k != kd) {   // the blob's target, read once per blob a thread visits
            kd = k;
            d = dst2 != nullptr && dst2[k] != 0 ? (uint4*) dst2[k] : dst + k * per;
        }
        d[off] = ((const uint4*) src[k])[off];
    }
}

__global__ void res_patch_kernel(int32_t* __restrict__ table, const volatile int32_t* pairs, int n) {
    for (int k = blockIdx.x * blockDim.x + threadIdx.x; k < n; k += gridDim.x * blockDim.x) table[pairs[2 * k]] = pairs[2 * k + 1];
}

__global__ void rebase_ptrs_kernel(unsigned long long* ptr, const int32_t* n, unsigned long long base, long long bytes,
                                   const unsigned long long* dst2) {
    const int k = threadIdx.x;
    if (k < *n) ptr[k] = dst2 != nullptr && dst2[k] != 0 ? dst2[k] : base + (unsigned long long) k * (unsigned long long) bytes;
}

__global__ void add_streams_broadcast_kernel(const float* __restrict__ h, const float* __restrict__ e,
                                             float* __restrict__ R, int64_t n, int hc) {
    const int t = blockIdx.y;
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n * hc) return;
    R[(size_t) t * n * hc + i] = h[(size_t) t * n * hc + i] + e[(size_t) t * n + i % n];
}

__global__ void ident_hits_kernel(const int32_t* __restrict__ ids, int n, int32_t* __restrict__ slot,
                                  int32_t* __restrict__ dst, int32_t* __restrict__ count) {
    const int i = threadIdx.x;
    if (i < n) { slot[i] = ids[i]; dst[i] = i; }
    if (i == 0) *count = n;
}

// E = the widest element the row size divides into (16, 4 or 1 bytes): a Q6_K head row of 2560 values is 2100 bytes
template<typename E>
__global__ void gather_rows_kernel(const E* __restrict__ src, long long row_e, const int32_t* __restrict__ ids,
                                   long long n, E* __restrict__ dst) {
    const long long total = n * row_e;
    for (long long i = (long long) blockIdx.x * blockDim.x + threadIdx.x; i < total; i += (long long) gridDim.x * blockDim.x) {
        const long long r = i / row_e, o = i - r * row_e;
        dst[i] = src[(long long) ids[r] * row_e + o];
    }
}

__global__ void map_ids_kernel(int32_t* ids, const int32_t* __restrict__ table, int n) {
    const int i = threadIdx.x;
    if (i < n) ids[i] = table[ids[i]];
}

__global__ void row_top_prob_kernel(const float* __restrict__ logits, int n_vocab, const int32_t* __restrict__ ids,
                                    float* __restrict__ probs) {
    __shared__ float part[32];
    const int t = blockIdx.x;
    const float* l = logits + (size_t) t * n_vocab;
    const float m = l[ids[t]];
    float s = 0.0f;
#if defined(__HIPCC__)
#pragma unroll 8
#endif
    for (int i = threadIdx.x; i < n_vocab; i += blockDim.x) s += __expf(l[i] - m);
    for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
    if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = s;
    __syncthreads();
    if (threadIdx.x == 0) {
        float tot = 0.0f;
        for (int w = 0; w < (int) (blockDim.x >> 5); ++w) tot += part[w];
        probs[t] = 1.0f / tot;
    }
}

__global__ void mtp_select_kernel(const float* __restrict__ R_src, int64_t stride, const int32_t* __restrict__ ids,
                                  const int32_t* __restrict__ row_dev, float* __restrict__ R_dst,
                                  int32_t* __restrict__ tok_dst, int32_t* out, int j, const float* probs, float* out_p) {
    const int row = *row_dev;
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < stride; i += (int64_t) gridDim.x * blockDim.x)
        R_dst[i] = R_src[(size_t) row * stride + i];
    __syncthreads();
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        const int32_t tok = ids[row];
        *tok_dst = tok;
        if (probs != nullptr && out_p != nullptr) ((volatile float*) out_p)[j] = probs[row];
        __threadfence_system();
        if (out != nullptr) ((volatile int32_t*) out)[j] = tok;
    }
}

__global__ void dense_steps_kernel(const int32_t* __restrict__ cells, int n, int32_t* __restrict__ steps) {
    const int i = threadIdx.x;
    if (i >= n) return;
    const int c = cells[i];
    steps[i * 4 + 0] = c;
    steps[i * 4 + 1] = c + 1;
    steps[i * 4 + 2] = (c + 1) / 4;
    steps[i * 4 + 3] = c + 1;
}

// --pipeline-windows: the drafter's chain, teacher forced (see force_token)
__global__ void force_token_kernel(int32_t* tok, const int32_t* force, int j) {
    const int32_t f = ((const volatile int32_t*) force)[j];
    if (f >= 0) *tok = f;
}

}  // namespace

void fetch_blobs(const unsigned long long* src, const int32_t* n, uint8_t* dst, int64_t blob_bytes, int cap, void* stream,
                 const unsigned long long* dst2, int blocks) {
    if (cap <= 0) return;
    if (blob_bytes % 16 != 0) { std::fprintf(stderr, "fetch_blobs: blob size must be a multiple of 16\n"); std::exit(1); }
    const int grid = (blocks > 0 && blocks <= 48 * 8) ? blocks : (48 * 8);
    fetch_blobs_kernel<<<grid, 256, 0, (cudaStream_t) stream>>>(src, n, (uint4*) dst, (long long) (blob_bytes / 16), dst2);
    check("fetch_blobs");
}
void fetch_blobs(const unsigned long long* src, const int32_t* n, uint8_t* dst, int64_t blob_bytes, int cap, void* stream,
                 const unsigned long long* dst2) {
    fetch_blobs(src, n, dst, blob_bytes, cap, stream, dst2, 0);
}
void fetch_blobs(const unsigned long long* src, const int32_t* n, uint8_t* dst, int64_t blob_bytes, int cap, void* stream) {
    fetch_blobs(src, n, dst, blob_bytes, cap, stream, nullptr);
}

void res_patch(int32_t* table, const int32_t* pairs, int n, void* stream) {
    if (n <= 0) return;
    res_patch_kernel<<<(n + 255) / 256 < 64 ? (n + 255) / 256 : 64, 256, 0, (cudaStream_t) stream>>>(table, pairs, n);
    check("res_patch");
}

void rebase_ptrs(unsigned long long* ptr, const int32_t* n, uint8_t* base, int64_t blob_bytes, void* stream,
                 const unsigned long long* dst2) {
    rebase_ptrs_kernel<<<1, 128, 0, (cudaStream_t) stream>>>(ptr, n, (unsigned long long) base, (long long) blob_bytes,
                                                             dst2);
    check("rebase_ptrs");
}
void rebase_ptrs(unsigned long long* ptr, const int32_t* n, uint8_t* base, int64_t blob_bytes, void* stream) {
    rebase_ptrs(ptr, n, base, blob_bytes, stream, nullptr);
}

void add_streams_broadcast(const float* h, const float* e, float* R, int64_t n_embd, int hc, int n_tok, void* stream) {
    add_streams_broadcast_kernel<<<dim3((unsigned) ((n_embd * hc + 255) / 256), (unsigned) n_tok), 256, 0,
                                   (cudaStream_t) stream>>>(h, e, R, n_embd, hc);
    check("add_streams_broadcast");
}

void ident_hits(const int32_t* ids, int n, int32_t* slot, int32_t* dst, int32_t* count, void* stream) {
    if (n < 1 || n > 1024) { std::fprintf(stderr, "ident_hits: n out of range\n"); std::exit(1); }
    ident_hits_kernel<<<1, 1024, 0, (cudaStream_t) stream>>>(ids, n, slot, dst, count);
    check("ident_hits");
}

namespace {
__global__ void copy_row_to_first_kernel(const int32_t* __restrict__ row_dev, float* a, int64_t a_n, float* b,
                                         int64_t b_n, float* c, int64_t c_n) {
    const int64_t row = *row_dev;
    if (row == 0) return;
    const int64_t i0 = (int64_t) blockIdx.x * blockDim.x + threadIdx.x, st = (int64_t) gridDim.x * blockDim.x;
    for (int64_t i = i0; i < a_n; i += st) a[i] = a[row * a_n + i];
    for (int64_t i = i0; i < b_n; i += st) b[i] = b[row * b_n + i];
    for (int64_t i = i0; i < c_n; i += st) c[i] = c[row * c_n + i];
}
}  // namespace

void copy_row_to_first(const int32_t* row_dev, float* a, int64_t a_n, float* b, int64_t b_n, float* c, int64_t c_n,
                       void* stream) {
    copy_row_to_first_kernel<<<16, 256, 0, (cudaStream_t) stream>>>(row_dev, a, a_n, b, b_n, c, c_n);
    check("copy_row_to_first");
}

void mtp_select(const float* R_src, int64_t R_stride, const int32_t* ids, const int32_t* row_dev, float* R_dst,
                int32_t* tok_dst, int32_t* out, int j, void* stream, const float* probs, float* out_p) {
    mtp_select_kernel<<<1, 256, 0, (cudaStream_t) stream>>>(R_src, R_stride, ids, row_dev, R_dst, tok_dst, out, j,
                                                            probs, out_p);
    check("mtp_select");
}

void force_token(int32_t* tok, const int32_t* force, int j, void* stream) {
    force_token_kernel<<<1, 1, 0, (cudaStream_t) stream>>>(tok, force, j);
    check("force_token");
}

void gather_rows(const uint8_t* src, int64_t row_bytes, const int32_t* ids, int64_t n, uint8_t* dst, void* stream) {
    cudaStream_t s = (cudaStream_t) stream;
    if (row_bytes % 16 == 0)
        gather_rows_kernel<<<48 * 8, 256, 0, s>>>((const uint4*) src, row_bytes / 16, ids, n, (uint4*) dst);
    else if (row_bytes % 4 == 0)
        gather_rows_kernel<<<48 * 8, 256, 0, s>>>((const uint32_t*) src, row_bytes / 4, ids, n, (uint32_t*) dst);
    else
        gather_rows_kernel<<<48 * 8, 256, 0, s>>>(src, row_bytes, ids, n, dst);
    check("gather_rows");
}

void map_ids(int32_t* ids, const int32_t* table, int n, void* stream) {
    map_ids_kernel<<<1, 64, 0, (cudaStream_t) stream>>>(ids, table, n);
    check("map_ids");
}

void row_top_prob(const float* logits, int n_rows, int n_vocab, const int32_t* ids, float* probs, void* stream) {
    row_top_prob_kernel<<<n_rows, 1024, 0, (cudaStream_t) stream>>>(logits, n_vocab, ids, probs);
    check("row_top_prob");
}

#if !defined(STRATA_HIP_GFX906)   // wave32 kernels (CUDA and RDNA HIP; wave64 gfx906 keeps the one-block kernels)
namespace {

#if defined(__HIPCC__)
constexpr int kArgMaxBlocks = 128, kArgThreads = 256, kTopBlocks = 32;   // RDNA HIP (#3264): single-warp blocks, no block barrier
#else
constexpr int kArgMaxBlocks = 128, kArgThreads = 256, kTopBlocks = 8;
#endif

// the larger value, on equality the lower index: sampler_greedy_kernel's order
__device__ __forceinline__ void arg_take(float ov, int oi, float& bv, int& bi) {
    if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
}

// a block's (value, index) pick, in thread 0; `none` is the index of no candidate
__device__ __forceinline__ void arg_block(float& bv, int& bi, int none) {
    __shared__ float sv[32];
    __shared__ int si[32];
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_down_sync(0xffffffffu, bv, off);
        const int oi = __shfl_down_sync(0xffffffffu, bi, off);
        arg_take(ov, oi, bv, bi);
    }
    const int warp = (int) (threadIdx.x >> 5), lane = (int) (threadIdx.x & 31);
    if (lane == 0) { sv[warp] = bv; si[warp] = bi; }
    __syncthreads();
    if (warp == 0) {
        const int nw = (int) (blockDim.x >> 5);
        bv = lane < nw ? sv[lane] : __int_as_float(0xff800000);
        bi = lane < nw ? si[lane] : none;
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_down_sync(0xffffffffu, bv, off);
            const int oi = __shfl_down_sync(0xffffffffu, bi, off);
            arg_take(ov, oi, bv, bi);
        }
    }
}

// A row's scratch, whatever the launch's row count (one scratch serves windows of every size): its counter, then
// the blocks' values and indices.
struct ArgRow {
    unsigned counter;
    unsigned pad[3];
    float v[kArgMaxBlocks];
    int i[kArgMaxBlocks];
};

// grid (blocks, rows): block b scans [b * per_block, +per_block) of its row
__global__ void argmax_rows_kernel(const float* __restrict__ logits, int n, int per_block, int idx_offset,
                                   ArgRow* __restrict__ rows, float* __restrict__ out_val, int32_t* out) {
    const int row = (int) blockIdx.y, b = (int) blockIdx.x, nb = (int) gridDim.x;
    unsigned* counter = &rows[row].counter;
    float* pv = rows[row].v;
    int* pi = rows[row].i;
    const float* l = logits + (size_t) row * n;
    const int lo = b * per_block, hi = min(n, lo + per_block);
    float bv = __int_as_float(0xff800000);   // -inf
    int bi = n;
    for (int v = lo + (int) threadIdx.x; v < hi; v += (int) blockDim.x) {
        const float s = l[v];
        if (s > bv) { bv = s; bi = v; }
    }
    arg_block(bv, bi, n);
    __shared__ bool last;
    if (threadIdx.x == 0) {
        pv[b] = bv;
        pi[b] = bi;
        __threadfence();
        last = atomicAdd(counter, 1u) == (unsigned) (nb - 1);
    }
    __syncthreads();
    if (!last) return;
    __threadfence();
    bv = __int_as_float(0xff800000);
    bi = n;
    if ((int) threadIdx.x < nb) {
        bv = ((volatile const float*) pv)[threadIdx.x];
        bi = ((volatile const int*) pi)[threadIdx.x];
    }
    arg_block(bv, bi, n);
    if (threadIdx.x == 0) {
        if (out_val != nullptr) out_val[row] = bv;
        out[row] = bi < n ? (bi + idx_offset) : idx_offset;   // no value above -inf: first index in slice
        *counter = 0;
    }
}

__global__ void argmax_merge_halves_kernel(const float* __restrict__ v0, const int32_t* __restrict__ i0,
                                           const float* __restrict__ v1, const int32_t* __restrict__ i1,
                                           int n_rows, int32_t* __restrict__ out) {
    const int r = (int) (blockIdx.x * blockDim.x + threadIdx.x);
    if (r >= n_rows) return;
    const float a = v0[r], b = v1[r];
    const float ninf = __int_as_float(0xff800000);
    if (!(a > ninf) && !(b > ninf)) { out[r] = 0; return; }
    out[r] = (b > a) ? i1[r] : i0[r];
}

// a row's top-probability scratch: its counter, then its 32 warps' sums
struct TopRow {
    unsigned counter;
    unsigned pad[3];
    float parts[32];
};

// grid (kTopBlocks, rows), 1024 / kTopBlocks threads: thread j of block b is row_top_prob's thread b * blockDim + j
__global__ void row_top_prob_split_kernel(const float* __restrict__ logits, int n_vocab, const int32_t* __restrict__ ids,
                                          float* __restrict__ probs, TopRow* __restrict__ rows) {
    const int row = (int) blockIdx.y;
    float* parts = rows[row].parts;
    const float* l = logits + (size_t) row * n_vocab;
    const float m = l[ids[row]];
    const int vt = (int) (blockIdx.x * blockDim.x + threadIdx.x);
    float s = 0.0f;
#if defined(__HIPCC__)
#pragma unroll 8
#endif
    for (int i = vt; i < n_vocab; i += 1024) s += __expf(l[i] - m);
    for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
    if ((threadIdx.x & 31) == 0) parts[vt >> 5] = s;
    __threadfence();
    if (blockDim.x > 32) __syncthreads();
    if (threadIdx.x != 0) return;
    if (atomicAdd(&rows[row].counter, 1u) != (unsigned) (gridDim.x - 1)) return;
    __threadfence();
    float tot = 0.0f;
    for (int w = 0; w < 32; ++w) tot += ((volatile const float*) parts)[w];
    probs[row] = 1.0f / tot;
    rows[row].counter = 0;
}

}  // namespace

uint64_t argmax_rows_scratch_bytes(int n_rows) { return (uint64_t) n_rows * sizeof(ArgRow); }

void argmax_rows(const float* logits, int n_rows, int n, void* scratch, int32_t* out, void* stream) {
    if (n_rows <= 0) return;
    const int nb = std::min(kArgMaxBlocks, std::max(1, (n + 4095) / 4096));
    const int per_block = (n + nb - 1) / nb;
    argmax_rows_kernel<<<dim3((unsigned) nb, (unsigned) n_rows), kArgThreads, 0, (cudaStream_t) stream>>>(
        logits, n, per_block, 0, (ArgRow*) scratch, nullptr, out);
    check("argmax_rows");
}

void argmax_rows_val_idx(const float* logits, int n_rows, int n, int idx_offset, void* scratch, float* out_val,
                         int32_t* out_idx, void* stream) {
    if (n_rows <= 0 || n <= 0) return;
    const int nb = std::min(kArgMaxBlocks, std::max(1, (n + 4095) / 4096));
    const int per_block = (n + nb - 1) / nb;
    argmax_rows_kernel<<<dim3((unsigned) nb, (unsigned) n_rows), kArgThreads, 0, (cudaStream_t) stream>>>(
        logits, n, per_block, idx_offset, (ArgRow*) scratch, out_val, out_idx);
    check("argmax_rows_val_idx");
}

void argmax_merge_halves(const float* v0, const int32_t* i0, const float* v1, const int32_t* i1, int n_rows,
                         int32_t* out, void* stream) {
    if (n_rows <= 0) return;
    const int blocks = (n_rows + 255) / 256;
    argmax_merge_halves_kernel<<<dim3((unsigned) blocks), 256, 0, (cudaStream_t) stream>>>(
        v0, i0, v1, i1, n_rows, out);
    check("argmax_merge_halves");
}

uint64_t row_top_prob_scratch_bytes(int n_rows) { return (uint64_t) n_rows * sizeof(TopRow); }

void row_top_prob_split(const float* logits, int n_rows, int n_vocab, const int32_t* ids, float* probs, void* scratch,
                        void* stream) {
    if (n_rows <= 0) return;
    row_top_prob_split_kernel<<<dim3(kTopBlocks, (unsigned) n_rows), 1024 / kTopBlocks, 0, (cudaStream_t) stream>>>(
        logits, n_vocab, ids, probs, (TopRow*) scratch);
    check("row_top_prob_split");
}
#else
uint64_t argmax_rows_scratch_bytes(int) { return 0; }
void argmax_rows(const float*, int, int, void*, int32_t*, void*) {
    std::fprintf(stderr, "argmax_rows: not built for this backend\n");
    std::exit(1);
}
void argmax_rows_val_idx(const float*, int, int, int, void*, float*, int32_t*, void*) {
    std::fprintf(stderr, "argmax_rows_val_idx: not built for this backend\n");
    std::exit(1);
}
void argmax_merge_halves(const float*, const int32_t*, const float*, const int32_t*, int, int32_t*, void*) {
    std::fprintf(stderr, "argmax_merge_halves: not built for this backend\n");
    std::exit(1);
}
uint64_t row_top_prob_scratch_bytes(int) { return 0; }
void row_top_prob_split(const float* logits, int n_rows, int n_vocab, const int32_t* ids, float* probs, void*,
                        void* stream) {
    row_top_prob(logits, n_rows, n_vocab, ids, probs, stream);
}
#endif

namespace {
// grid (kNonfiniteBlocks, rows): block b of row t scans [b * per_block, +per_block) and writes its own word.  The
// test is on the bits (exponent all ones), so --use_fast_math cannot fold it away.
__global__ void logits_nonfinite_kernel(const float* __restrict__ logits, int n, int per_block, uint32_t* flags) {
    const int row = (int) blockIdx.y, b = (int) blockIdx.x;
    const float* l = logits + (size_t) row * n;
    const int lo = b * per_block, hi = min(n, lo + per_block);
    int bad = 0;
    for (int v = lo + (int) threadIdx.x; v < hi; v += (int) blockDim.x)
        bad |= (__float_as_uint(l[v]) & 0x7f800000u) == 0x7f800000u;
    bad = __syncthreads_or(bad);
    if (threadIdx.x == 0) flags[row * kNonfiniteBlocks + b] = bad ? 1u : 0u;
}
}  // namespace

void logits_nonfinite_rows(const float* logits, int n_rows, int n, uint32_t* flags, void* stream) {
    if (n_rows <= 0 || n <= 0) return;
    const int per_block = (n + kNonfiniteBlocks - 1) / kNonfiniteBlocks;
    logits_nonfinite_kernel<<<dim3((unsigned) kNonfiniteBlocks, (unsigned) n_rows), 256, 0, (cudaStream_t) stream>>>(
        logits, n, per_block, flags);
    check("logits_nonfinite_rows");
}

namespace {
__global__ void or_u32_rows_kernel(uint32_t* __restrict__ dst, const uint32_t* __restrict__ src, int n) {
    const int i = (int) (blockIdx.x * blockDim.x + threadIdx.x);
    if (i < n) dst[i] |= src[i];
}
}  // namespace

void or_u32_rows(uint32_t* dst, const uint32_t* src, int n, void* stream) {
    if (n <= 0) return;
    const int blocks = (n + 255) / 256;
    or_u32_rows_kernel<<<dim3((unsigned) blocks), 256, 0, (cudaStream_t) stream>>>(dst, src, n);
    check("or_u32_rows");
}

#if defined(__HIPCC__) && !defined(STRATA_HIP_GFX906)
namespace {
// 0 unknown, 1 default-on wave32 (gfx12: #3264; gfx1101: RX 7800 XT),
// 2 other wave32 (opt-in via STRATA_MULTI_BLOCK_ARGMAX=1), 3 wave64 / unavailable
int hip_head_ops_arch() {
    static int arch[64] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return 3;
    if (arch[dev] == 0) {
        cudaDeviceProp p{};
        if (cudaGetDeviceProperties(&p, dev) != cudaSuccess || p.warpSize != 32) {
            arch[dev] = 3;
        } else if (strata::kernels::gfx_arch_is_gfx12(p.gcnArchName) ||
                   strata::kernels::gfx_arch_is(p.gcnArchName, "gfx1101")) {
            arch[dev] = 1;
        } else {
            arch[dev] = 2;
        }
    }
    return arch[dev];
}
}  // namespace
#endif

bool multi_block_head_ops() {
#if defined(STRATA_HIP_GFX906)
    return false;
#else
    static const int env = [] {
        const char* v = std::getenv("STRATA_MULTI_BLOCK_ARGMAX");
        return v != nullptr ? (std::atoi(v) != 0 ? 1 : 0) : -1;
    }();
    if (env == 0) return false;
#if defined(__HIPCC__)
    const int a = hip_head_ops_arch();
    if (env == 1) return a == 1 || a == 2;   // opt-in on any wave32 HIP device
    return a == 1;
#else
    return true;
#endif
#endif
}

bool argmax_rows_wanted() {
#if defined(STRATA_HIP_GFX906)
    return false;
#else
    static const int env = [] {
        const char* v = std::getenv("STRATA_ARGMAX_ROWS");
        return v != nullptr ? (std::atoi(v) != 0 ? 1 : 0) : -1;
    }();
    if (env >= 0) return env != 0 && multi_block_head_ops();
#if defined(__HIPCC__)
    return multi_block_head_ops();
#else
    // sm_80 to sm_89, and sm_7x with STRATA_ARGMAX_ROWS_SM70=1: sample_tokens' greedy pick there is the one-block kernel (sm_90+ has the cluster kernel)
    static const bool want = [] {
        int dev = 0, major = 0;
        if (cudaGetDevice(&dev) != cudaSuccess || cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess)
            return false;
        if (major == 7) {   // STRATA_ARGMAX_ROWS_SM70=1: opt-in on Volta (measured on sm_70 only)
            const char* e = std::getenv("STRATA_ARGMAX_ROWS_SM70");
            return e != nullptr && std::atoi(e) != 0;
        }
        return major == 8;
    }();
    return want && multi_block_head_ops();
#endif
#endif
}

namespace {
__global__ void window_ids_kernel(int32_t* steps, int window, int32_t* ids, long long stride) {
    const int q = blockIdx.y;
    int32_t* st = steps + q * 4;
    const int n_kv = st[1];
    const int start = n_kv > window ? n_kv - window : 0;
    const int width = n_kv - start;
    for (int j = blockIdx.x * blockDim.x + threadIdx.x; j < width; j += gridDim.x * blockDim.x)
        ids[q * stride + j] = start + j;
    __syncthreads();
    if (blockIdx.x == 0 && threadIdx.x == 0) st[3] = width;
}
}  // namespace

void window_ids(int32_t* steps, int n, int window, int32_t* ids, int64_t ids_stride, void* stream) {
    window_ids_kernel<<<dim3(8, (unsigned) n), 256, 0, (cudaStream_t) stream>>>(steps, window, ids, (long long) ids_stride);
    check("window_ids");
}

namespace {
// window_ids with a floor read from (mapped) memory when the kernel RUNS: the captured graph keeps the pointer, the
// value changes between sessions.  A floor of 0 gives window_ids' selection exactly (strata::kernels::window_start).
__global__ void window_ids_floor_kernel(int32_t* steps, int window, int32_t* ids, long long stride,
                                        const volatile int32_t* floor_cell) {
    const int q = blockIdx.y;
    int32_t* st = steps + q * 4;
    const int n_kv = st[1];
    const int start = strata::kernels::window_start(n_kv, window, *floor_cell);
    const int width = n_kv - start;
    for (int j = blockIdx.x * blockDim.x + threadIdx.x; j < width; j += gridDim.x * blockDim.x)
        ids[q * stride + j] = start + j;
    __syncthreads();
    if (blockIdx.x == 0 && threadIdx.x == 0) st[3] = width;
}
}  // namespace

void window_ids_floor(int32_t* steps, int n, int window, int32_t* ids, int64_t ids_stride, const int32_t* floor_cell,
                      void* stream) {
    window_ids_floor_kernel<<<dim3(8, (unsigned) n), 256, 0, (cudaStream_t) stream>>>(steps, window, ids, (long long) ids_stride,
                                                                                    floor_cell);
    check("window_ids_floor");
}

namespace {
__global__ void window_ids_floors_kernel(int32_t* steps, int window, int32_t* ids, long long stride,
                                         const int32_t* floor_cells) {
    const int q = blockIdx.y;
    int32_t* st = steps + q * 4;
    const int n_kv = st[1];
    const int start = strata::kernels::window_start(n_kv, window, floor_cells[q]);
    const int width = n_kv - start;
    for (int j = blockIdx.x * blockDim.x + threadIdx.x; j < width; j += gridDim.x * blockDim.x)
        ids[q * stride + j] = start + j;
    __syncthreads();
    if (blockIdx.x == 0 && threadIdx.x == 0) st[3] = width;
}
}  // namespace

void window_ids_floors(int32_t* steps, int n, int window, int32_t* ids, int64_t ids_stride, const int32_t* floor_cells,
                       void* stream) {
    window_ids_floors_kernel<<<dim3(8, (unsigned) n), 256, 0, (cudaStream_t) stream>>>(steps, window, ids, (long long) ids_stride,
                                                                                     floor_cells);
    check("window_ids_floors");
}

void dense_steps(const int32_t* cells, int n, int32_t* steps, void* stream) {
    dense_steps_kernel<<<1, 64, 0, (cudaStream_t) stream>>>(cells, n, steps);
    check("dense_steps");
}

void gdn_conv_l2_multi(const float* history, const float* qkv, const float* conv_w, float* h, int channels,
                       int qk_heads, float eps, int n_tok, void* stream, int t_begin, bool commit) {
    if (!history || !qkv || !conv_w || !h || channels % S != 0 || n_tok < 1 || n_tok > kVerifyMaxT ||
        (commit && (n_tok != 1 || t_begin != 0))) {
        std::fprintf(stderr, "gdn_conv_l2_multi: invalid arguments\n");
        std::exit(1);
    }
    gdn_conv_l2_multi_kernel<<<dim3((unsigned) (channels / S), (unsigned) n_tok), S, 0, (cudaStream_t) stream>>>(
        const_cast<float*>(history), qkv, conv_w, h, channels, qk_heads, eps, t_begin, commit);
    check("gdn_conv_l2_multi");
}

void gdn_conv_l2_groups(const GdnConvGroups& groups, const float* qkv, const float* conv_w, float* h,
                        int channels, int qk_heads, float eps, bool commit, void* stream) {
    if (groups.n < 1 || groups.n > kVerifyMaxT || !qkv || !conv_w || !h || channels <= 0 || channels % S != 0) {
        std::fprintf(stderr, "gdn_conv_l2_groups: invalid arguments\n");
        std::exit(1);
    }
    int max_tok = 0;
    for (int i = 0; i < groups.n; ++i) {
        if (!groups.conv[i] || groups.first[i] < 0 || groups.ntok[i] < 1 ||
            groups.first[i] + groups.ntok[i] > kVerifyMaxT || (commit && groups.ntok[i] != 1)) {
            std::fprintf(stderr, "gdn_conv_l2_groups: invalid group %d\n", i);
            std::exit(1);
        }
        if (groups.ntok[i] > max_tok) max_tok = groups.ntok[i];
    }
    gdn_conv_l2_groups_kernel<<<dim3((unsigned) (channels / S), (unsigned) groups.n, (unsigned) max_tok), S, 0,
                                (cudaStream_t) stream>>>(groups, qkv, conv_w, h, channels, qk_heads, eps, commit);
    check("gdn_conv_l2_groups");
}

void gdn_conv_ab_multi(const float* history, const float* qkv, const float* conv_w, float* h, int channels, int qk_heads,
                       float eps, int n_tok, int t_begin, bool commit, const float* x, const uint16_t* w_alpha,
                       const uint16_t* w_beta, const float* dt, const float* ssm_a, float* gate, float* beta, int n_embd,
                       int h_v, void* stream) {
    if (!history || !qkv || !conv_w || !h || channels % S != 0 || n_tok < 1 || n_tok > kVerifyMaxT || n_embd % 8 != 0 ||
        (commit && (n_tok != 1 || t_begin != 0))) {
        std::fprintf(stderr, "gdn_conv_ab_multi: invalid arguments\n");
        std::exit(1);
    }
    if (n_tok > 8) {
        gdn_conv_l2_multi(history, qkv, conv_w, h, channels, qk_heads, eps, n_tok, stream, t_begin, commit);
        gdn_ab_multi(x, w_alpha, w_beta, dt, ssm_a, gate, beta, n_embd, h_v, n_tok, stream);
        return;
    }
    const int conv_blocks = channels / S, ab_blocks = (2 * h_v + 1) / 2;
    const dim3 grid((unsigned) (conv_blocks + ab_blocks), (unsigned) n_tok);
    cudaStream_t st = (cudaStream_t) stream;
    float* hist = const_cast<float*>(history);
    switch (n_tok) {
        case 1: gdn_conv_ab_kernel<1, true><<<grid, S, 0, st>>>(conv_blocks, hist, qkv, conv_w, h, channels, qk_heads, eps, t_begin, commit, x, w_alpha, w_beta, dt, ssm_a, gate, beta, n_embd, h_v, n_tok); break;
        case 2: gdn_conv_ab_kernel<2, true><<<grid, S, 0, st>>>(conv_blocks, hist, qkv, conv_w, h, channels, qk_heads, eps, t_begin, commit, x, w_alpha, w_beta, dt, ssm_a, gate, beta, n_embd, h_v, n_tok); break;
        case 3: gdn_conv_ab_kernel<3, true><<<grid, S, 0, st>>>(conv_blocks, hist, qkv, conv_w, h, channels, qk_heads, eps, t_begin, commit, x, w_alpha, w_beta, dt, ssm_a, gate, beta, n_embd, h_v, n_tok); break;
        case 4: gdn_conv_ab_kernel<4, true><<<grid, S, 0, st>>>(conv_blocks, hist, qkv, conv_w, h, channels, qk_heads, eps, t_begin, commit, x, w_alpha, w_beta, dt, ssm_a, gate, beta, n_embd, h_v, n_tok); break;
        case 5: gdn_conv_ab_kernel<5, true><<<grid, S, 0, st>>>(conv_blocks, hist, qkv, conv_w, h, channels, qk_heads, eps, t_begin, commit, x, w_alpha, w_beta, dt, ssm_a, gate, beta, n_embd, h_v, n_tok); break;
        case 6: gdn_conv_ab_kernel<6, true><<<grid, S, 0, st>>>(conv_blocks, hist, qkv, conv_w, h, channels, qk_heads, eps, t_begin, commit, x, w_alpha, w_beta, dt, ssm_a, gate, beta, n_embd, h_v, n_tok); break;
        default: gdn_conv_ab_kernel<kVerifyNarrowT, false><<<grid, S, 0, st>>>(conv_blocks, hist, qkv, conv_w, h, channels, qk_heads, eps, t_begin, commit, x, w_alpha, w_beta, dt, ssm_a, gate, beta, n_embd, h_v, n_tok); break;
    }
    check("gdn_conv_ab_multi");
}

void gdn_conv_commit(float* history, const float* qkv, int channels, const int32_t* n_keep, void* stream) {
    gdn_conv_commit_kernel<<<(unsigned) ((channels + 255) / 256), 256, 0, (cudaStream_t) stream>>>(history, qkv,
                                                                                                 channels, n_keep);
    check("gdn_conv_commit");
}

void gdn_conv_commit_groups(const GdnConvCommitGroups& groups, const float* qkv, int channels, void* stream) {
    if (groups.n <= 0) return;
    const dim3 grid((unsigned) ((channels + 255) / 256), (unsigned) groups.n);
    gdn_conv_commit_groups_kernel<<<grid, 256, 0, (cudaStream_t) stream>>>(groups, qkv, channels);
    check("gdn_conv_commit_groups");
}

#if !defined(__HIPCC__)
void gdn_conv_commit_groups(const GdnGroups& groups, int64_t conv_off, const float* qkv, int channels, void* stream) {
    if (groups.n < 1 || groups.n > kGdnGroupsMax || conv_off < 0 || !qkv || channels <= 0) {
        std::fprintf(stderr, "gdn_conv_commit_groups: invalid arguments\n");
        std::exit(1);
    }
    for (int i = 0; i < groups.n; ++i) {
        if (!groups.state[i] || !groups.keep[i] || groups.first[i] < 0) {
            std::fprintf(stderr, "gdn_conv_commit_groups: invalid group %d\n", i);
            std::exit(1);
        }
    }
    gdn_conv_commit_groups_kernel<<<dim3((unsigned) ((channels + 255) / 256), (unsigned) groups.n), 256, 0,
                                    (cudaStream_t) stream>>>(groups, (long long) conv_off, qkv, channels);
    check("gdn_conv_commit_groups");
}
#endif  // !__HIPCC__

__global__ void __launch_bounds__(32 * RG) gdn_commit_slots_kernel(GdnGroups groups, int64_t stride, int64_t offset,
        const float* qkv, const float* hidden, const float* gate, const float* beta, int channels, int keys, int heads, int rows, int layers) {
    const int slot = blockIdx.z / layers;
    const int layer = blockIdx.z % layers;
    const int count = *groups.keep[slot];
    if (count <= 0 || count > groups.ntok[slot]) return;
    float* state = groups.state[slot] + layer * stride;
    const int row = layer * rows + groups.first[slot];
    if (blockIdx.y < 4) {
        gdn_step_commit_body(state, hidden + row * channels, channels, gate + row * heads, beta + row * heads, keys, heads, count);
        return;
    }
    for (int channel = blockIdx.x * 32 * RG + threadIdx.y * 32 + threadIdx.x; channel < channels; channel += heads * 32 * RG) {
        float* history = state + offset + channel * 3;
        float values[3];
#pragma unroll
        for (int step = 0; step < 3; ++step) {
            const int source = count + step;
            values[step] = source < 3 ? history[source] : qkv[(row + source - 3) * channels + channel];
        }
#pragma unroll
        for (int step = 0; step < 3; ++step) history[step] = values[step];
    }
}

void gdn_commit_slots(GdnGroups groups, int64_t stride, int64_t offset, const float* qkv, const float* hidden,
                      const float* gate, const float* beta, int channels, int keys, int heads, int rows, int layers, void* stream) {
    gdn_commit_slots_kernel<<<dim3(heads, 5, layers * groups.n), dim3(32, RG), 0, (cudaStream_t)stream>>>(
        groups, stride, offset, qkv, hidden, gate, beta, channels, keys, heads, rows, layers);
    check("gdn_commit_slots");
}
bool gdn_commit_layers(float* state, int64_t state_stride, int64_t conv_off, const float* qkv, int64_t qkv_stride,
                       const float* h, int64_t h_stride, const float* gate, const float* beta, int64_t gb_stride,
                       int conv_channels, int h_k, int h_v, int n_max, int n_layers, const int32_t* n_keep, void* stream) {
    // #12091 (q4_lite): STRATA_GDN_SPLIT's state replay computes the exact state of the batched commit kernel bit for bit.
    static const bool per_layer = [] {
#if !defined(STRATA_Q4_LITE)
        const char* sp = std::getenv("STRATA_GDN_SPLIT");
#endif
        const char* cs = std::getenv("STRATA_GDN_COMMIT_SPLIT");
        const char* dbg = std::getenv("STRATA_DBG_GDN");
#if defined(STRATA_Q4_LITE)
        return (cs && cs[0] == '0') || (dbg && dbg[0] == '1');
#else
        return (sp && std::atoi(sp) == 1) || (cs && cs[0] == '0') || (dbg && dbg[0] == '1');
#endif
    }();
    // n_max: the window's rows (kVerifyLongT with --lookup-max-t; both kernels loop over the kept rows, no per-row arrays)
    if (per_layer || n_layers <= 0 || n_layers > 65535 || n_max < 1 || n_max > kVerifyLongT || n_keep == nullptr ||
        h_v <= 0 || h_k <= 0 || h_v % h_k != 0)
        return false;
    cudaStream_t st = (cudaStream_t) stream;
    gdn_conv_commit_layers_kernel<<<dim3((unsigned) ((conv_channels + 255) / 256), (unsigned) n_layers), 256, 0, st>>>(
        state + conv_off, (long long) state_stride, qkv, (long long) qkv_stride, conv_channels, n_keep);
    gdn_step_commit_layers_kernel<<<dim3((unsigned) h_v, 4u, (unsigned) n_layers), dim3(32, RG), 0, st>>>(
        state, (long long) state_stride, h, (long long) h_stride, conv_channels, gate, beta, (long long) gb_stride, h_k, h_v,
        n_keep);
    check("gdn_commit_layers");
    return true;
}

// BW-DENSE STRATA_SMALL_UNR bit 1: see gdn_ab_body (bw_dense_defaults.hpp: on for a 12.0 card, else off; the variable wins)
static int gdn_ab_fast() {
    static int per_dev[64];   // 0 unknown, else bit + 1
    const char* e = std::getenv("STRATA_SMALL_UNR");
#if defined(__HIPCC__)
    // HIP: bit 1 (STRATA_GDN_AB_Q4W) only with bit 0 and where q4_opt_enabled() (the STRATA_RDNA23 cards; a constant false without STRATA_Q4_OPT)
    const int b = e != nullptr ? (std::atoi(e) >> 1) & 1 : 0;
    return b != 0 && strata::core::q4_opt_enabled() ? 3 : b;
#else
    if (e != nullptr) return (std::atoi(e) >> 1) & 1;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); return 0; }
    if (!per_dev[dev]) {
        int ma = 0, mi = 0;
        const bool ok = cudaDeviceGetAttribute(&ma, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                        cudaDeviceGetAttribute(&mi, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess;
        if (!ok) cudaGetLastError();
        per_dev[dev] = 1 + (ok ? ((strata::small_unr_default(ma, mi) >> 1) & 1) : 0);
    }
    return per_dev[dev] - 1;
#endif
}
void gdn_ab_multi(const float* x, const uint16_t* w_alpha, const uint16_t* w_beta, const float* dt, const float* ssm_a,
                  float* gate, float* beta, int n_embd, int h_v, int n_tok, void* stream) {
    if (n_embd % 8 != 0 || n_tok < 1 || n_tok > kVerifyMaxT) {
        std::fprintf(stderr, "gdn_ab_multi: invalid arguments\n");
        std::exit(1);
    }
#if defined(__HIPCC__) && !defined(STRATA_HIP_GFX906)
    if (strata::core::r9700_q4_gdn_ab_wmma() &&
        n_embd == 2048 && h_v == 32 && n_tok >= strata::core::r9700_q4_dense_wmma_min_t() && n_tok <= 64 &&
        (reinterpret_cast<uintptr_t>(x) & 15u) == 0 &&
        (reinterpret_cast<uintptr_t>(w_alpha) & 15u) == 0 && (reinterpret_cast<uintptr_t>(w_beta) & 15u) == 0) {
        if (n_tok <= 16) {
            gdn_ab_wmma_r97_kernel<<<4u, 256u, 0, (cudaStream_t) stream>>>(
                x, w_alpha, w_beta, dt, ssm_a, gate, beta, n_tok);
        } else if (n_tok <= 32) {
            gdn_ab_wmma_t32_r97_kernel<<<4u, 256u, 0, (cudaStream_t) stream>>>(
                x, w_alpha, w_beta, dt, ssm_a, gate, beta, n_tok);
        } else {
            for (int t0 = 0; t0 < n_tok; t0 += 16) {
                const int nt = (n_tok - t0 > 16) ? 16 : (n_tok - t0);
                gdn_ab_wmma_r97_kernel<<<4u, 256u, 0, (cudaStream_t) stream>>>(
                    x + (size_t) t0 * 2048u, w_alpha, w_beta, dt, ssm_a,
                    gate + (size_t) t0 * 32u, beta + (size_t) t0 * 32u, nt);
            }
        }
        check("gdn_ab_wmma_r97");
        return;
    }
#endif
#ifdef STRATA_Q4_LITE
    static const bool kburst_narrow = [] {
        const char* flag = std::getenv("STRATA_GDN_AB_KBURST");
        return flag != nullptr && std::atoi(flag) != 0;
    }();
    const bool aligned16 = ((reinterpret_cast<uintptr_t>(x) & 15u) == 0) &&
                           ((reinterpret_cast<uintptr_t>(w_alpha) & 15u) == 0) &&
                           ((reinterpret_cast<uintptr_t>(w_beta) & 15u) == 0);
    if ((n_tok > 8 || (kburst_narrow && n_tok >= 4 && aligned16)) && (n_embd & 255) == 0) {
        if (kburst_narrow && n_tok >= 4 && n_tok <= 8) {
            static std::atomic<uint64_t> g_gdn_kburst_hits{0};
            static const bool reg = [] {
                std::atexit([] {
                    const uint64_t h = g_gdn_kburst_hits.load(std::memory_order_relaxed);
                    if (h > 0) std::fprintf(stderr, "strata q4-dispatch: gdn_ab_kburst=%llu\n", (unsigned long long) h);
                });
                return true;
            }();
            (void) reg;
            g_gdn_kburst_hits.fetch_add(1, std::memory_order_relaxed);
        }
        const dim3 grid((unsigned) ((2 * h_v + 7) / 8), (unsigned) ((n_tok + 3) / 4));
        gdn_ab_wide_kburst_kernel<<<grid, 256, 0, (cudaStream_t) stream>>>(
            x, w_alpha, w_beta, dt, ssm_a, gate, beta, n_embd, h_v, n_tok);
        check("gdn_ab_wide_kburst");
        return;
    }
    if (n_tok > 8) {
#else
    if (n_tok > 8) {
        if ((n_embd & 255) == 0) {
            const dim3 grid((unsigned) ((2 * h_v + 7) / 8), (unsigned) ((n_tok + 3) / 4));
            gdn_ab_wide_kburst_kernel<<<grid, 256, 0, (cudaStream_t) stream>>>(
                x, w_alpha, w_beta, dt, ssm_a, gate, beta, n_embd, h_v, n_tok);
            check("gdn_ab_wide_kburst");
            return;
        }
#endif
        const dim3 grid((unsigned) ((2 * h_v + 1) / 2), (unsigned) ((n_tok + 7) / 8));
        gdn_ab_tiled8_kernel<<<grid, 64, 0, (cudaStream_t) stream>>>(
            x, w_alpha, w_beta, dt, ssm_a, gate, beta, n_embd, h_v, n_tok, gdn_ab_fast());
        check("gdn_ab_tiled8");
        return;
    }
    const unsigned blocks = (unsigned) ((2 * h_v + 1) / 2);
    cudaStream_t st = (cudaStream_t) stream;
    static const bool slots = [] { const char* flag = std::getenv("STRATA_AD102_GDN_COMMIT"); return flag && flag[0] == '1'; }();
    if (slots && n_tok == 8 && n_embd == 2048) {
        gdn_ab_slots_kernel<<<dim3(blocks, 4), 64, 0, st>>>(x, w_alpha, w_beta, dt, ssm_a, gate, beta, h_v);
        check("gdn_ab_slots");
        return;
    }
    switch (n_tok) {
        case 1: gdn_ab_multi_kernel<1, true><<<blocks, 64, 0, st>>>(x, w_alpha, w_beta, dt, ssm_a, gate, beta, n_embd, h_v, n_tok, gdn_ab_fast()); break;
        case 2: gdn_ab_multi_kernel<2, true><<<blocks, 64, 0, st>>>(x, w_alpha, w_beta, dt, ssm_a, gate, beta, n_embd, h_v, n_tok, gdn_ab_fast()); break;
        case 3: gdn_ab_multi_kernel<3, true><<<blocks, 64, 0, st>>>(x, w_alpha, w_beta, dt, ssm_a, gate, beta, n_embd, h_v, n_tok, gdn_ab_fast()); break;
        case 4: gdn_ab_multi_kernel<4, true><<<blocks, 64, 0, st>>>(x, w_alpha, w_beta, dt, ssm_a, gate, beta, n_embd, h_v, n_tok, gdn_ab_fast()); break;
        case 5: gdn_ab_multi_kernel<5, true><<<blocks, 64, 0, st>>>(x, w_alpha, w_beta, dt, ssm_a, gate, beta, n_embd, h_v, n_tok, gdn_ab_fast()); break;
        case 6: gdn_ab_multi_kernel<6, true><<<blocks, 64, 0, st>>>(x, w_alpha, w_beta, dt, ssm_a, gate, beta, n_embd, h_v, n_tok, gdn_ab_fast()); break;
        default: gdn_ab_multi_kernel<kVerifyNarrowT, false><<<blocks, 64, 0, st>>>(x, w_alpha, w_beta, dt, ssm_a, gate, beta, n_embd, h_v, n_tok, gdn_ab_fast()); break;
    }
    check("gdn_ab_multi");
}

#if !defined(__HIPCC__)
void gdn_step_norm_groups_deferred(const GdnDeferredGroups& groups, const float* h, int C, const float* gate,
        const float* beta, const float* z, const float* gamma, float eps, float* y, int hk, int hv, void* stream) {
    if (groups.n < 1 || groups.n > kVerifyMaxT || !h || !gate || !beta || !z || !gamma || !y || hk <= 0 || hv <= 0 || hv % hk || C < S * (2 * hk + hv)) {
        std::fprintf(stderr, "gdn_step_norm_groups_deferred: invalid arguments\n"); std::abort();
    }
    for (int i = 0; i < groups.n; ++i) {
        if (!groups.state[i] || !groups.deferred[i] || groups.ntok[i] != 1 || groups.first[i] < 0 || groups.first[i] >= kVerifyMaxT) {
            std::fprintf(stderr, "gdn_step_norm_groups_deferred: invalid group %d\n", i); std::abort();
        }
    }
    gdn_deferred_kernel<<<dim3((unsigned)hv, (unsigned)groups.n), dim3(S, RG), 0, (cudaStream_t)stream>>>(groups, h, C, gate, beta, z, gamma, eps, y, hk, hv);
    check("gdn_step_norm_groups_deferred");
}

void gdn_deferred_flush(float* state, GdnDeferredHead* deferred, int hv, void* stream) {
    if (!state || !deferred || hv <= 0) { std::fprintf(stderr, "gdn_deferred_flush: invalid arguments\n"); std::abort(); }
    gdn_deferred_flush_kernel<<<(unsigned)hv, dim3(S, RG), 0, (cudaStream_t)stream>>>(state, deferred, hv);
    check("gdn_deferred_flush");
}
#endif  // !__HIPCC__


void gdn_step_norm_groups(const GdnGroups& groups, const float* h, int conv_channels, const float* gate, const float* beta,
                          const float* z, const float* gamma, float eps, float* y, int h_k, int h_v, bool commit,
                          void* stream, bool state_only) {
    if (groups.n < 1 || groups.n > kVerifyMaxT || !h || !gate || !beta || !z || !gamma || !y || h_k <= 0 || h_v % h_k) {
        std::fprintf(stderr, "gdn_step_norm_groups: invalid arguments\n");
        std::exit(1);
    }
    for (int i = 0; i < groups.n; ++i)
        if (!groups.state[i] || groups.ntok[i] < 1 || groups.ntok[i] > kVerifyMaxT || (commit && !groups.keep[i])) {
            std::fprintf(stderr, "gdn_step_norm_groups: invalid group %d\n", i);
            std::exit(1);
        }
    const dim3 g1((unsigned) h_v, (unsigned) groups.n), b1(S, RG);
    // the kernel gdn_step_norm_multi picks for these calls: a window's rows (all outputs, no keep) or a commit of
    // one-row groups (keep, t_out_begin 0)
    if (commit)
        gdn_step_norm_multi_kernel<false, false><<<g1, b1, 0, (cudaStream_t) stream>>>(
            nullptr, h, conv_channels, gate, beta, z, gamma, eps, y, h_k, h_v, 0, nullptr, state_only ? kVerifyMaxT : 0, nullptr, groups);
    else
        gdn_step_norm_multi_kernel<true, false><<<g1, b1, 0, (cudaStream_t) stream>>>(
            nullptr, h, conv_channels, gate, beta, z, gamma, eps, y, h_k, h_v, 0, nullptr, 0, nullptr, groups);
    check("gdn_step_norm_groups");
}

void gdn_step_norm_groups_q8(const GdnGroups& groups, const float* h, int conv_channels, const float* gate, const float* beta,
                             const float* z, const float* gamma, float eps, float* y, int h_k, int h_v, bool commit,
                             void* stream, bool state_only, void* xq_out) {
    if (state_only || xq_out == nullptr) {
        gdn_step_norm_groups(groups, h, conv_channels, gate, beta, z, gamma, eps, y, h_k, h_v, commit, stream, state_only);
        return;
    }
    if (groups.n < 1 || groups.n > kVerifyMaxT || !h || !gate || !beta || !z || !gamma || !y || h_k <= 0 || h_v % h_k) {
        std::fprintf(stderr, "gdn_step_norm_groups_q8: invalid arguments\n");
        std::exit(1);
    }
    for (int i = 0; i < groups.n; ++i)
        if (!groups.state[i] || groups.ntok[i] < 1 || groups.ntok[i] > kVerifyMaxT || (commit && !groups.keep[i])) {
            std::fprintf(stderr, "gdn_step_norm_groups_q8: invalid group %d\n", i);
            std::exit(1);
        }
    const dim3 g1((unsigned) h_v, (unsigned) groups.n), b1(S, RG);
    if (commit)
        gdn_step_norm_multi_kernel<false, true><<<g1, b1, 0, (cudaStream_t) stream>>>(
            nullptr, h, conv_channels, gate, beta, z, gamma, eps, y, h_k, h_v, 0, nullptr, 0, (GdnQ81*) xq_out, groups);
    else
        gdn_step_norm_multi_kernel<true, true><<<g1, b1, 0, (cudaStream_t) stream>>>(
            nullptr, h, conv_channels, gate, beta, z, gamma, eps, y, h_k, h_v, 0, nullptr, 0, (GdnQ81*) xq_out, groups);
    check("gdn_step_norm_groups_q8");
}

#if defined(STRATA_Q4_LITE) && defined(STRATA_Q4_SM120_FILL)
namespace { thread_local cudaEvent_t t_norm_event = nullptr; }
void gdn_norm_waits_for(cudaEvent_t event) { t_norm_event = event; }
#endif

void gdn_step_norm_multi(float* state, const float* h, int conv_channels, const float* gate, const float* beta,
                         const float* z, const float* gamma, float eps, float* y, int h_k, int h_v, int n_tok,
                         const int32_t* n_keep, void* stream, int t_out_begin, void* xq_out) {
    GdnQ81* const xq = static_cast<GdnQ81*>(xq_out);   // S26: non-null = also the outputs' q8_1 (STRATA_QFUSE)
#if defined(STRATA_Q4_LITE) && defined(STRATA_Q4_SM120_FILL)
    cudaEvent_t late_z = t_norm_event;
    t_norm_event = nullptr;
    auto z_now = [&] { if (late_z != nullptr) { (void) cudaStreamWaitEvent((cudaStream_t) stream, late_z, 0); late_z = nullptr; } };
#endif
    // n_tok: up to kVerifyLongT (a long window's second token group replays the state from its first token); the
    // default kernels loop over the tokens, the STRATA_GDN_SPLIT ones hold kVerifyMaxT per thread
    static const int split_min_t = [] {
        if (const char* v = std::getenv("STRATA_GDN_SPLIT")) {
            if (v[0] == '\0' || v[0] == '0') return 0;
            const int n = std::atoi(v);
            return n > 1 ? n : 2;
        }
#if !defined(__HIPCC__)
        if constexpr (kVerifyMaxT >= 16) {
            if (!strata::qwen_defaults_026()) {
                int dev = 0, maj = 0, mnr = 0;
                if (cudaGetDevice(&dev) == cudaSuccess &&
                    cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                    cudaDeviceGetAttribute(&mnr, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess &&
                    (strata::sm120_default(maj, mnr) || (strata::cc_of(maj, mnr) == 86 && strata::sm86_series())) && strata::nv8211_device(dev)) {
                    return 16;
                }
                (void) cudaGetLastError();
            }
        }
#endif
        return 0;
    }();
    const bool split = split_min_t > 0;
    if (!state || !h || !gate || !beta || !z || !gamma || !y || h_k <= 0 || h_v % h_k || n_tok < 1 ||
        n_tok > (split ? kVerifyMaxT : kVerifyLongT)) {
        std::fprintf(stderr, "gdn_step_norm_multi: invalid arguments\n");
        std::exit(1);
    }
#if defined(__HIPCC__) && !defined(STRATA_HIP_GFX906)
    if (strata::core::r9700_q4_active() && strata::core::r9700_q4_env_sub("STRATA_R9700_Q4_GDN_SPLIT8", false) &&
        n_tok <= kVerifyMaxT && (((uintptr_t) h & 15u) == 0) && ((conv_channels & 3) == 0)) {
        cudaStream_t st = (cudaStream_t) stream;
        const bool want_out = (t_out_begin < n_tok);
        const bool ro_state = (n_keep == nullptr);
        const dim3 gridw((unsigned) h_v, S / 8u);
        if (want_out && ro_state) {
            gdn_step_split8_r97_kernel<true, true><<<gridw, 32u, 0, st>>>(
                state, h, conv_channels, gate, beta, y, h_k, h_v, n_tok, nullptr, t_out_begin);
        } else if (want_out && !ro_state) {
            gdn_step_split8_r97_kernel<true, false><<<gridw, 32u, 0, st>>>(
                state, h, conv_channels, gate, beta, y, h_k, h_v, n_tok, n_keep, t_out_begin);
        } else if (!want_out && ro_state) {
            return;
        } else {
            gdn_step_split8_r97_kernel<false, false><<<gridw, 32u, 0, st>>>(
                state, h, conv_channels, gate, beta, y, h_k, h_v, n_tok, n_keep, t_out_begin);
        }
        if (want_out) {
            const dim3 ng((unsigned) h_v, (unsigned) (n_tok - t_out_begin));
            if (xq) gdn_out_norm_r97_kernel<true><<<ng, (unsigned) S, 0, st>>>(
                z, gamma, eps, y, h_v, n_tok, n_keep, t_out_begin, xq);
            else gdn_out_norm_r97_kernel<false><<<ng, (unsigned) S, 0, st>>>(
                z, gamma, eps, y, h_v, n_tok, n_keep, t_out_begin, nullptr);
        }
        check("gdn_step_norm_multi (r97_split8)");
        return;
    }
#endif
#if !defined(__HIPCC__) && STRATA_VERIFY_MAX_T >= 8
    {
        // STRATA_GDN_PIPE_T8=1 (opt-in, CUDA sm_80+): 0-ULP bit-exact 2-warp double-buffered cp.async.cg GDN
        // recurrence (256 CTAs x 64t, CH=4) + 128-thread PDL output norm for T>=2 (mode 14).
        // STRATA_GDN_W64_PIPE: =0 disables; =1/2/4 (WARPS=1/2/4) for T>=16; =8/14 (WARPS=1/2) for T>=2; =9/10/12 (WARPS=1/2/4) for T>=1.
        const int w64_pipe_mode = [] {
            static const int env_mode = [] {
                if (const char* t8 = std::getenv("STRATA_GDN_PIPE_T8")) {
                    if (t8[0] == '1' && t8[1] == '\0') return 14;
                }
                const char* v = std::getenv("STRATA_GDN_W64_PIPE");
                if (v == nullptr) return -1;
                if (v[0] == '\0' || v[0] == '0') return 0;
                const int m = std::atoi(v);
                return (m == 1 || m == 2 || m == 4 || m == 8 || m == 9 || m == 10 || m == 12 || m == 14) ? m : 1;
            }();
            if (env_mode == 0) return 0;
            if constexpr (kVerifyMaxT < 16) {
#ifdef STRATA_RTX30_CUDA
                if (env_mode < 0 && strata::core::rtx30_q4_request().mode == 0) return 0;
#else  // not STRATA_RTX30_CUDA: the base text
                if (env_mode < 0) return 0;
#endif  // STRATA_RTX30_CUDA
            }
            static std::atomic<int> cache[64]{};   // 0 = uncached, otherwise (mode + 1)
            int dev = 0;
            if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
                (void) cudaGetLastError();
                return 0;
            }
            int c = cache[dev].load(std::memory_order_acquire);
            if (c == 0) {
                int resolved = 0;
                cudaStreamCaptureMode prev_mode = cudaStreamCaptureModeRelaxed;
                const bool swapped = (cudaThreadExchangeStreamCaptureMode(&prev_mode) == cudaSuccess);
                cudaFuncAttributes fa{};
                const bool bin_ok = cudaFuncGetAttributes(&fa, gdn_step_w64_pipe_kernel<1, 4, true, true>) == cudaSuccess &&
                                    fa.binaryVersion >= 80 && fa.ptxVersion >= 80;
                if (!bin_ok) {
                    (void) cudaGetLastError();
                } else if (env_mode > 0) {
                    resolved = env_mode;
#ifdef STRATA_RTX30_CUDA
                } else if (strata::core::rtx30_q4_active(dev) &&
                           strata::core::rtx30_q4_env_sub("STRATA_RTX30_Q4_GDN_PIPE", true)) {
                    resolved = 14;
#endif  // STRATA_RTX30_CUDA
                } else if constexpr (kVerifyMaxT >= 16) {
                    if (!strata::qwen_defaults_026() && strata::sm120_series() &&
                        fa.binaryVersion >= 90 && fa.ptxVersion >= 90) {
                        int maj = 0, mnr = 0;
                        if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                            cudaDeviceGetAttribute(&mnr, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess) {
                            if (strata::is_sm120(maj, mnr) && strata::nv8211_device(dev)) resolved = 1;
                        } else {
                            (void) cudaGetLastError();
                        }
                    }
                }
                if (swapped) (void) cudaThreadExchangeStreamCaptureMode(&prev_mode);
                c = resolved + 1;
                cache[dev].store(c, std::memory_order_release);
            }
            return c - 1;
        }();
        const int pipe_min_t = (w64_pipe_mode >= 9 && w64_pipe_mode <= 12) ? 1 : ((w64_pipe_mode == 8 || w64_pipe_mode == 14) ? 2 : 16);
        const bool pipe_align = (((uintptr_t) h & 15u) == 0) && ((conv_channels & 3) == 0);
        if (w64_pipe_mode > 0 && pipe_align && n_tok >= pipe_min_t && n_tok <= kVerifyMaxT) {
#if defined(STRATA_Q4_LITE) && defined(STRATA_Q4_SM120_FILL)
            z_now();
#endif
            cudaStream_t st = (cudaStream_t) stream;
            const bool want_out = (t_out_begin < n_tok);
            const bool ro_state = (n_keep == nullptr);
            auto launch_pipe = [&](auto warps_tag) {
                constexpr int W = decltype(warps_tag)::value;
                const dim3 gridw((unsigned) h_v, S / (GS_COLS8 * W));
                const dim3 blockw(W * 32);
                if (want_out && ro_state)
                    launch_pdl(gdn_step_w64_pipe_kernel<W, 4, true, true>, gridw, blockw, 0, st,
                               state, h, conv_channels, gate, beta, y, h_k, h_v, n_tok, nullptr, t_out_begin);
                else if (want_out && !ro_state)
                    launch_pdl(gdn_step_w64_pipe_kernel<W, 4, true, false>, gridw, blockw, 0, st,
                               state, h, conv_channels, gate, beta, y, h_k, h_v, n_tok, n_keep, t_out_begin);
                else if (!want_out && ro_state)
                    return;   // no outputs and read-only state: no-op
                else
                    launch_pdl(gdn_step_w64_pipe_kernel<W, 4, false, false>, gridw, blockw, 0, st,
                               state, h, conv_channels, gate, beta, y, h_k, h_v, n_tok, n_keep, t_out_begin);
            };
            if (w64_pipe_mode == 2 || w64_pipe_mode == 10 || w64_pipe_mode == 14) launch_pipe(std::integral_constant<int, 2>{});
            else if (w64_pipe_mode == 4 || w64_pipe_mode == 12) launch_pipe(std::integral_constant<int, 4>{});
            else launch_pipe(std::integral_constant<int, 1>{});
            if (want_out) {
                const dim3 ng((unsigned) h_v, (unsigned) (n_tok - t_out_begin));
                if (xq) launch_pdl(gdn_out_norm_pdl_128_kernel<true>, ng, dim3(S), 0, st,
                                   z, gamma, eps, y, h_v, n_tok, n_keep, t_out_begin, xq);
                else launch_pdl(gdn_out_norm_pdl_128_kernel<false>, ng, dim3(S), 0, st,
                                z, gamma, eps, y, h_v, n_tok, n_keep, t_out_begin, nullptr);
            }
            check("gdn_step_norm_multi (w64_pipe)");
            return;
        }
        const int bv8_min_t = [] {
            static const int env_min_t = [] {
                const char* v = std::getenv("STRATA_GDN_BV8");
                if (v == nullptr) return -1;
                if (v[0] == '\0' || v[0] == '0') return 0;
                const int n = std::atoi(v);
                const int clamped = n > 1 ? n : 2;
                return clamped > kVerifyMaxT + 1 ? kVerifyMaxT + 1 : clamped;
            }();
            if (env_min_t == 0) return 0;
            if constexpr (kVerifyMaxT < 16) {
#ifdef STRATA_RTX30_CUDA
                if (env_min_t < 0 && strata::core::rtx30_q4_request().mode == 0) return 0;
#else  // not STRATA_RTX30_CUDA: the base text
                if (env_min_t < 0) return 0;
#endif  // STRATA_RTX30_CUDA
            }
            static std::atomic<int> cache[64]{};   // 0 = uncached, otherwise (min_t + 1)
            int dev = 0;
            if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
                (void) cudaGetLastError();
                return 0;
            }
            int c = cache[dev].load(std::memory_order_relaxed);
            if (c == 0) {
                int resolved = 0;
                cudaFuncAttributes fa{};
                const bool bin_ok = cudaFuncGetAttributes(&fa, gdn_step_split8_kernel<true, true>) == cudaSuccess &&
                                    fa.binaryVersion >= 75 && fa.ptxVersion >= 75;
                if (!bin_ok) {
                    (void) cudaGetLastError();
                } else if (env_min_t > 0) {
                    resolved = env_min_t;
#ifdef STRATA_RTX30_CUDA
                } else if (strata::core::rtx30_q4_active(dev) &&
                           strata::core::rtx30_q4_env_sub("STRATA_RTX30_Q4_GDN_BV8", false)) {
                    resolved = 2;
#endif  // STRATA_RTX30_CUDA
                } else if constexpr (kVerifyMaxT >= 16) {
                    if (!strata::qwen_defaults_026() && strata::sm120_series() &&
                        fa.binaryVersion >= 90 && fa.ptxVersion >= 90) {
                        int maj = 0, mnr = 0;
                        if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                            cudaDeviceGetAttribute(&mnr, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess) {
                            if (strata::is_sm120(maj, mnr) && strata::nv8211_device(dev)) resolved = 2;
                        } else {
                            (void) cudaGetLastError();
                        }
                    }
                }
                c = resolved + 1;
                cache[dev].store(c, std::memory_order_relaxed);
            }
            return c - 1;
        }();
        // Clamp default BV8 (bv8_min_t < 16) to T <= 15: T=4 (-15.2%) & T=8 (-32.6%) saturate all 170 SMs
        // with 512 1-warp CTAs, while T=16..64 stay on the 128-CTA split kernel (4x fewer redundant k/q loads).
        const int bv8_max_t = (bv8_min_t < 16) ? 15 : kVerifyMaxT;
        if (bv8_min_t > 0 && t_out_begin < n_tok && n_tok <= bv8_max_t && (n_tok - t_out_begin >= bv8_min_t)) {
            const dim3 grid8((unsigned) h_v, S / GS_COLS8);
            cudaStream_t st = (cudaStream_t) stream;
            if (n_keep == nullptr) {
                launch_pdl(gdn_step_split8_kernel<true, true>, grid8, dim3(32), 0, st,
                           state, h, conv_channels, gate, beta, y, h_k, h_v, n_tok, nullptr, t_out_begin);
            } else {
                launch_pdl(gdn_step_split8_kernel<true, false>, grid8, dim3(32), 0, st,
                           state, h, conv_channels, gate, beta, y, h_k, h_v, n_tok, n_keep, t_out_begin);
            }
            const dim3 ng((unsigned) h_v, (unsigned) (n_tok - t_out_begin));
#if defined(STRATA_Q4_LITE) && defined(STRATA_Q4_SM120_FILL)
            z_now();
#endif
            if (xq) launch_pdl(gdn_out_norm_pdl_kernel<true>, ng, dim3(S, RG), 0, st, z, gamma, eps, y, h_v, n_tok, n_keep, t_out_begin, xq);
            else launch_pdl(gdn_out_norm_pdl_kernel<false>, ng, dim3(S, RG), 0, st, z, gamma, eps, y, h_v, n_tok, n_keep, t_out_begin, nullptr);
            check("gdn_step_norm_multi (bv8)");
            return;
        }
    }
#endif
#if defined(STRATA_Q4_LITE) && defined(STRATA_Q4_SM120_FILL)
    z_now();
#endif
    // S26: the split runs where it is faster (n_tok >= split_min_t; STRATA_GDN_SPLIT=16 keeps T<=15 on single-kernel
    // fused path for fresh decode while saturating all 82 SMs with 128 blocks at T=16..64!)
    if (split && (t_out_begin >= n_tok ? (n_tok >= split_min_t) : (n_tok - t_out_begin >= split_min_t))) {
        const dim3 grid((unsigned) h_v, S / GS_COLS), block(GS_COLS, RG);
        constexpr int kReplayWideT = kVerifyMaxT > 16 ? 16 : kVerifyMaxT;
        if (t_out_begin >= n_tok && n_tok <= kReplayWideT) {   // no outputs (the commit): the state only
            if (n_tok > kVerifyNarrowT)
                gdn_state_replay_kernel<kReplayWideT><<<grid, block, 0, (cudaStream_t) stream>>>(
                    state, h, conv_channels, gate, beta, h_k, h_v, n_tok, n_keep);
            else
                gdn_state_replay_kernel<kVerifyNarrowT><<<grid, block, 0, (cudaStream_t) stream>>>(
                    state, h, conv_channels, gate, beta, h_k, h_v, n_tok, n_keep);
        } else if (t_out_begin >= n_tok) {
            if (n_keep != nullptr) {
                gdn_step_commit_kernel<false><<<dim3((unsigned) h_v, 4u), dim3(32, RG), 0, (cudaStream_t) stream>>>(
                    state, h, conv_channels, gate, beta, h_k, h_v, n_keep, n_tok);
            } else {
                gdn_step_split_kernel<false><<<grid, block, 0, (cudaStream_t) stream>>>(
                    state, h, conv_channels, gate, beta, y, h_k, h_v, n_tok, nullptr, t_out_begin);
            }
        } else {
            gdn_step_split_kernel<true><<<grid, block, 0, (cudaStream_t) stream>>>(
                state, h, conv_channels, gate, beta, y, h_k, h_v, n_tok, n_keep, t_out_begin);
            const dim3 ng((unsigned) h_v, (unsigned) (n_tok - t_out_begin));
            if (xq) gdn_out_norm_kernel<true><<<ng, dim3(S, RG), 0, (cudaStream_t) stream>>>(z, gamma, eps, y, h_v, n_tok, n_keep, t_out_begin, xq);
            else gdn_out_norm_kernel<false><<<ng, dim3(S, RG), 0, (cudaStream_t) stream>>>(z, gamma, eps, y, h_v, n_tok, n_keep, t_out_begin, nullptr);
        }
        check("gdn_step_norm_multi (split)");
        return;
    }
    static const bool commit_split = [] {
        const char* e = std::getenv("STRATA_GDN_COMMIT_SPLIT");
        return !e || e[0] != '0';
    }();
    if (commit_split && n_keep != nullptr && t_out_begin >= n_tok) {
        static const bool dbg = [] { const char* e = std::getenv("STRATA_DBG_GDN"); return e && e[0] == '1'; }();
        if (dbg) gdn_step_commit_kernel<true><<<dim3((unsigned) h_v, 4u), dim3(32, RG), 0, (cudaStream_t) stream>>>(
            state, h, conv_channels, gate, beta, h_k, h_v, n_keep, n_tok);
        else gdn_step_commit_kernel<false><<<dim3((unsigned) h_v, 4u), dim3(32, RG), 0, (cudaStream_t) stream>>>(
            state, h, conv_channels, gate, beta, h_k, h_v, n_keep, n_tok);
        check("gdn_step_commit");
        return;
    }
    const dim3 g1((unsigned) h_v), b1(S, RG);
    const bool all_out = n_keep == nullptr && t_out_begin <= 0;
    if (xq && t_out_begin < n_tok) {
        if (all_out) gdn_step_norm_multi_kernel<true, true><<<g1, b1, 0, (cudaStream_t) stream>>>(
            state, h, conv_channels, gate, beta, z, gamma, eps, y, h_k, h_v, n_tok, nullptr, 0, xq);
        else gdn_step_norm_multi_kernel<false, true><<<g1, b1, 0, (cudaStream_t) stream>>>(
            state, h, conv_channels, gate, beta, z, gamma, eps, y, h_k, h_v, n_tok, n_keep, t_out_begin, xq);
    } else if (all_out) {
        gdn_step_norm_multi_kernel<true, false><<<g1, b1, 0, (cudaStream_t) stream>>>(
            state, h, conv_channels, gate, beta, z, gamma, eps, y, h_k, h_v, n_tok, nullptr, 0, nullptr);
    } else {
        gdn_step_norm_multi_kernel<false, false><<<g1, b1, 0, (cudaStream_t) stream>>>(
            state, h, conv_channels, gate, beta, z, gamma, eps, y, h_k, h_v, n_tok, n_keep, t_out_begin, nullptr);
    }
    check("gdn_step_norm_multi");
}

#if defined(STRATA_Q4_LITE) && defined(STRATA_Q4_SM120_FILL) && STRATA_VERIFY_MAX_T >= 8
// chats_kernels.hpp: the output norm of rows [0, n_tok), as a kernel of its own behind gdn_step_groups_split8
void gdn_out_norm_rows(const float* z, const float* gamma, float eps, float* y, int h_v, int n_tok, void* xq_out, void* stream) {
    cudaStream_t st = (cudaStream_t) stream;
    if (t_norm_event != nullptr) (void) cudaStreamWaitEvent(st, t_norm_event, 0);
    t_norm_event = nullptr;
    GdnQ81* const xq = static_cast<GdnQ81*>(xq_out);
    const int32_t* const all = nullptr;
    const dim3 ng((unsigned) h_v, (unsigned) n_tok);
    if (xq) launch_pdl(gdn_out_norm_pdl_kernel<true>, ng, dim3(S, RG), 0, st, z, gamma, eps, y, h_v, n_tok, all, 0, xq);
    else launch_pdl(gdn_out_norm_pdl_kernel<false>, ng, dim3(S, RG), 0, st, z, gamma, eps, y, h_v, n_tok, all, 0, xq);
    check("gdn_out_norm_rows");
}
#endif

namespace {
// the GPU's clock in ns (the same sources as gpu_stamp_kernel)
__device__ __forceinline__ unsigned long long strata_now_ns() {
    unsigned long long t;
#if defined(STRATA_HIP_GFX906)
    t = wall_clock64() * 40ull;
#elif defined(__HIPCC__)
    t = wall_clock64() * 10ull;
#else
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
#endif
    return t;
}

__global__ void wait_flag_ge_kernel(const volatile uint32_t* flag, uint32_t value) {
#if defined(__HIPCC__) && defined(_WIN32)
    // Windows WDDM enforces a strict 2,000 ms TdrDelay; cap a single spin to 1,200 ms so an extreme
    // host/NVMe stall never resets the display driver.
    constexpr unsigned long long kWddmTdrEscapeNs = 1'200'000'000ull;
    const unsigned long long t0 = strata_now_ns();
    uint32_t iter = 0;
    while (*flag < value) {
        strata_spin_pause();
        if ((++iter & 255u) == 0u && strata_now_ns() - t0 > kWddmTdrEscapeNs) break;
    }
#else
    while (*flag < value) strata_spin_pause();
#endif
    __threadfence_system();
}

// the overlapped split's hand-off wait, bounded: spin until *flag >= value, or give up after timeout_ns (0: never),
// marking *err = 1 (mapped) so the host fails the window instead of using a stale hand-off.  The window's later
// kernels still run (on whatever the hand-off buffer holds) so the graph completes and no stream is left hanging.
__global__ void wait_handoff_kernel(const volatile uint32_t* flag, uint32_t value, uint32_t* err,
                                    unsigned long long timeout_ns) {
#if defined(__HIPCC__) && defined(_WIN32)
    constexpr unsigned long long kWddmCapNs = 1'200'000'000ull;
    if (timeout_ns == 0ull || timeout_ns > kWddmCapNs) timeout_ns = kWddmCapNs;
#endif
    const unsigned long long t0 = timeout_ns ? strata_now_ns() : 0ull;
    while (*flag < value) {
        strata_spin_pause();
        if (timeout_ns && strata_now_ns() - t0 > timeout_ns) {
            *(volatile uint32_t*) err = 1u;
            __threadfence_system();
            return;
        }
    }
    __threadfence_system();
}

__global__ void handoff_publish_kernel(float* dst, const float* __restrict__ a, int64_t na, const float* __restrict__ b,
                                       int64_t nb, const float* __restrict__ c, int64_t nc, uint32_t* counter,
                                       uint32_t* flag, const volatile uint32_t* drop) {
    const int64_t n = na + nb + nc;
    volatile float* const out = dst;
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x)
        out[i] = i < na ? a[i] : i < na + nb ? b[i - na] : c[i - na - nb];
    __threadfence_system();   // this thread's stores reach host memory before the block counts itself done
    __syncthreads();
    if (threadIdx.x == 0) {
        const uint32_t prev = atomicAdd(counter, 1u);
        if (prev == gridDim.x - 1) {   // every block's payload is out: raise the next stage's flag
            *(volatile uint32_t*) counter = 0u;
            __threadfence_system();
            if (drop == nullptr || *drop == 0u) {   // test hook (STRATA_TEST_HANDOFF_DROP): a lost publish
                *(volatile uint32_t*) flag = 1u;
                __threadfence_system();
            }
        }
    }
}

// wait_flag_ge, with the GPU's clock as it arrives (t_in) and as it leaves (t_out), either may be null
__global__ void wait_flag_ge_stamped_kernel(const volatile uint32_t* flag, uint32_t value, volatile unsigned long long* t_in,
                                            volatile unsigned long long* t_out) {
    if (t_in != nullptr) *t_in = strata_now_ns();
    while (*flag < value) strata_spin_pause();
    __threadfence_system();
    if (t_out != nullptr) *t_out = strata_now_ns();
}
}  // namespace

void wait_handoff(const uint32_t* flag, uint32_t value, uint32_t* err, unsigned long long timeout_ns, void* stream) {
    wait_handoff_kernel<<<1, 1, 0, (cudaStream_t) stream>>>(flag, value, err, timeout_ns);
    check("wait_handoff");
}

void handoff_publish(float* dst, const float* a, int64_t na, const float* b, int64_t nb, const float* c, int64_t nc,
                     uint32_t* counter, uint32_t* flag, void* stream, const uint32_t* drop) {
    const int64_t n = na + nb + nc;
    if (n <= 0 || dst == nullptr || counter == nullptr || flag == nullptr) {
        std::fprintf(stderr, "handoff_publish: invalid arguments\n");
        std::exit(1);
    }
    const int64_t nb256 = (n + 255) / 256;
    const int blocks = (int) (nb256 < 64 ? nb256 : 64);
    handoff_publish_kernel<<<blocks, 256, 0, (cudaStream_t) stream>>>(dst, a, na, b, nb, c, nc, counter, flag, drop);
    check("handoff_publish");
}

namespace {
// one thread per window entry: up to kVerifyNarrowT tokens x 10 routed experts (80), so 128 (#646 had 64: a window of
// 7+ tokens lost its last entries).  A window of 9..16 rows (up to 160 entries) runs the same kernel on 256 threads;
// one block size per window class, so a narrow window launches exactly the 128-thread kernel it always did.
constexpr int kResidentPlanNarrow = 128;
constexpr int kResidentPlanMax =
    (kVerifyMaxT * (int) strata::core::kCompiledGeometry.n_expert_used > 512) ? 1024
    : (kVerifyMaxT > 16 ? 512 : (kVerifyMaxT > kVerifyNarrowT ? 256 : kResidentPlanNarrow));
static_assert(kVerifyNarrowT * 10 <= kResidentPlanNarrow, "resident_plan: one thread per entry");
static_assert(kVerifyMaxT == 128 || kVerifyMaxT * (int) strata::core::kCompiledGeometry.n_expert_used <= kResidentPlanMax, "resident_plan: one thread per entry");
// the parallel scan keeps one partial sum per warp in s_wsum[NT / 32] and packs (entries << 16 | groups) in an int
static_assert(kResidentPlanMax <= 1024 && kResidentPlanMax % 32 == 0, "resident_plan: at most 32 warps");
static_assert(kResidentPlanMax < 32768, "resident_plan: the packed entry count must stay below 2^15");
#if !defined(__HIPCC__)
// Expert-indexed plan, preserving row order within each expert. The 40-word mask
// covers 1280 entries and keeps total static shared memory below 48 KiB (44,036 B).
template <bool Partial>
__global__ void __launch_bounds__(256) resident_plan_indexed_kernel(
        const int32_t* __restrict__ ids, int n, int k, const int32_t* __restrict__ res,
        int n_expert, const uint8_t* cache_base, const unsigned long long* slot_off,
        long long blob, int32_t* __restrict__ pl, long long capx, uint32_t* skip,
        uint32_t ring, volatile uint32_t* plan_err, int mode) {
    __shared__ uint32_t mask[256][40];
    __shared__ int first[256], count[256], offset[256], bad;
    const int tid = threadIdx.x;
    for (int i = tid; i < 256 * 40; i += 256) mask[i / 40][i % 40] = 0;
    first[tid] = 0x7fffffff;
    if (tid == 0) bad = 0;
    __syncthreads();
    for (int i = tid; i < n; i += 256) {
        const int e = ids[i];
        const int slot = e >= 0 && e < n_expert ? res[e] : -1;
        if (slot >= 0) {
            atomicMin(&first[e], i);
            atomicOr(&mask[e][i >> 5], 1u << (i & 31));
        } else if constexpr (!Partial) atomicOr(&bad, 1);
    }
    __syncthreads();
    if constexpr (!Partial) {
        if (bad) {
            if (tid == 0 && skip) *skip = 0;
            if (tid == 0 && !skip) {
                pl[0] = pl[1] = pl[2] = 0;
                if (plan_err) { *plan_err = 1; __threadfence_system(); }
            }
            return;
        }
    }
    int c = 0;
    const int nw = (n + 31) >> 5;
    for (int w = 0; w < nw; ++w) c += __popc(mask[tid][w]);
    count[tid] = c;
    __syncthreads();
    int g = 0, off = 0;
    if (c) for (int e = 0; e < n_expert; ++e) {
        const int other = count[e];
        const bool before = other && (mode == 2 ?
            (other > c || (other == c && first[e] < first[tid])) : first[e] < first[tid]);
        if (before) { ++g; off += other; }
    }
    offset[tid] = off;
    __syncthreads();
    int32_t* start = pl + 4;
    int32_t* dst = start + capx + 1;
    int32_t* tok = dst + capx;
    const long long ptr_off = ((4 + (capx + 1) + 2 * capx) + 1) & ~1ll;
    auto* ptr = reinterpret_cast<unsigned long long*>(pl + ptr_off);
    int32_t* start2 = pl + ptr_off + 4 * capx;
    if (c) {
        const int slot = res[tid];
        ptr[g] = (unsigned long long)(cache_base + (slot_off ? (size_t)slot_off[slot] : (size_t)slot * (size_t)blob));
        start[g] = off;
    }
    if (tid == 0) {
        int groups = 0, entries = 0;
        for (int e = 0; e < n_expert; ++e) { groups += count[e] != 0; entries += count[e]; }
        start[groups] = entries; start2[0] = entries;
        pl[0] = groups; pl[1] = entries; pl[2] = 0;
    }
    for (int i = tid; i < n; i += 256) {
        const int e = ids[i];
        if (e < 0 || e >= n_expert || res[e] < 0) continue;
        const int word = i >> 5, bit = i & 31;
        int rank = __popc(mask[e][word] & ((1u << bit) - 1u));
        for (int w = 0; w < word; ++w) rank += __popc(mask[e][w]);
        const int pos = offset[e] + rank;
        dst[pos] = i; tok[pos] = i / k;
    }
    __threadfence();
    __syncthreads();
    if (tid == 0 && skip) *skip = ring;
}

inline int resident_plan_fast_mode() {
    const char* value = std::getenv("STRATA_RESIDENT_PLAN_FAST");
    return value && value[0] == '1' && !value[1] ? 1 : value && value[0] == '2' && !value[1] ? 2 : 0;
}
#endif
template <int NT, bool AllowPartial = false>
__global__ void __launch_bounds__(NT) resident_plan_kernel(const int32_t* __restrict__ ids, int n, int k, const int32_t* __restrict__ res,
                                     int n_expert, const uint8_t* cache_base, const unsigned long long* slot_off,
                                     long long blob, int32_t* __restrict__ pl, long long capx, uint32_t* skip,
                                     uint32_t ring, volatile uint32_t* plan_err) {
    constexpr int NW = NT / 32;
    __shared__ int32_t s_ids[NT];
    __shared__ int32_t s_excl[NT];
    __shared__ int32_t s_wsum[NW];
    __shared__ int s_bad;
    const int tid = threadIdx.x;
    if (tid == 0) s_bad = 0;
    __syncthreads();

    int32_t eid = -1;
    int32_t slot = -1;
    if (tid < n) {
        eid = ids[tid];
        s_ids[tid] = eid;
        slot = (eid >= 0 && eid < n_expert) ? res[eid] : -1;
        if constexpr (!AllowPartial) {
            if (slot < 0) atomicOr(&s_bad, 1);
        }
    }
    __syncthreads();
    if constexpr (!AllowPartial) {
        if (s_bad) {
            if (tid == 0 && skip != nullptr) *skip = 0;
            if (tid == 0 && skip == nullptr) {   // #871: the all-resident graph has no host plan to fall back on
                pl[0] = 0; pl[1] = 0; pl[2] = 0;   // an empty plan: no expert runs on a stale pointer
                if (plan_err != nullptr) { *plan_err = 1; __threadfence_system(); }
            }
            return;
        }
    }

    int first_j = tid;
    int rank_in_group = 0;
    int count_same = 0;
    if (tid < n) {
        for (int j = 0; j < n; ++j) {
            if (s_ids[j] == eid) {
                if (j < first_j) first_j = j;
                if (j < tid) ++rank_in_group;
                ++count_same;
            }
        }
    }
    const bool is_first = (tid < n && first_j == tid && slot >= 0);
    const int my_cnt = is_first ? count_same : 0;
    const int my_pack = (my_cnt << 16) | (is_first ? 1 : 0);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    int pref = my_pack;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        const int up = __shfl_up_sync(0xffffffffu, pref, d);
        if (lane >= d) pref += up;
    }
    s_excl[tid] = pref - my_pack;
    if (lane == 31) {
        s_wsum[warp] = pref;
    }
    __syncthreads();

    int32_t* counts = pl;
    int32_t* start = pl + 4;
    int32_t* dst = start + capx + 1;
    int32_t* tok = dst + capx;
    const long long ptr_off = ((4 + (capx + 1) + 2 * capx) + 1) & ~1ll;
    unsigned long long* ptr = (unsigned long long*) (pl + ptr_off);
    int32_t* start2 = pl + ptr_off + 4 * capx;

    if (is_first) {
        int tot = s_excl[tid];
#pragma unroll
        for (int w = 0; w < NW; ++w) {
            if (w < warp) tot += s_wsum[w];
        }
        const int grp_idx = tot & 0xffff;
        const int ent_start = tot >> 16;
        ptr[grp_idx] = (unsigned long long) (cache_base + (slot_off ? (size_t) slot_off[slot] : (size_t) slot * (size_t) blob));
        start[grp_idx] = ent_start;
    }
    if (tid < n && (!AllowPartial || slot >= 0)) {
        const int fj_warp = first_j >> 5;
        int fj_tot = s_excl[first_j];
#pragma unroll
        for (int w = 0; w < NW; ++w) {
            if (w < fj_warp) fj_tot += s_wsum[w];
        }
        const int out_idx = (fj_tot >> 16) + rank_in_group;
        dst[out_idx] = tid;
        tok[out_idx] = tid / k;
    }
    if (tid == 0) {
        int groups = 0, entries = 0;
#pragma unroll
        for (int w = 0; w < NW; ++w) {
            groups += (s_wsum[w] & 0xffff);
            entries += (s_wsum[w] >> 16);
        }
        const int final_entries = AllowPartial ? entries : n;
        start[groups] = final_entries;
        start2[0] = final_entries;
        counts[0] = groups;
        counts[1] = final_entries;
        counts[2] = 0;
        if (skip != nullptr) {
            __threadfence();
            *skip = ring;
        }
    }
}

#if defined(STRATA_Q4_OPT)
// ---- qwen4-opt (alesha-pro/Strata 0d42d69f1a): the 256 x 8 router fused with the all-resident expert plan.
// t1 and w64 kernels use zero __match_any_sync and work identically (0-ULP) on HIP gfx1201 (R9700)!
// FAST_MATH=false (default, STRATA_AR_ROUTER_EXACT=0): stock IEEE expf / div (100% byte-identical).
// FAST_MATH=true  (opt-in,  STRATA_AR_ROUTER_EXACT=1): .ftz subnormal flush + __expf + div.full.ftz.f32,
//                 matching native_router.cu (--use_fast_math: --ftz=true --prec-div=false).
__device__ __forceinline__ float ar_fast_ftz(float v) {
#if defined(__CUDA_ARCH__) && !defined(__HIPCC__)
    float r;
    asm("add.ftz.f32 %0, %1, %2;" : "=f"(r) : "f"(v), "f"(0.0f));
    return r;
#else
    return (fabsf(v) < 1.175494351e-38f) ? 0.0f : v;
#endif
}

__device__ __forceinline__ float ar_fast_sub_ftz(float a, float b) {
#if defined(__CUDA_ARCH__) && !defined(__HIPCC__)
    float r;
    asm("sub.ftz.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
    return r;
#else
    return ar_fast_ftz(a - b);
#endif
}

__device__ __forceinline__ float ar_fast_div_ftz(float a, float b) {
#if defined(__CUDA_ARCH__) && !defined(__HIPCC__)
    float r;
    asm("div.full.ftz.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
    return r;
#else
    return a / b;
#endif
}

template <bool FAST_MATH = false>
__device__ __forceinline__ int32_t topk_256x8_warp(const float* STRATA_PDL_RESTRICT logits,
                                                    int32_t* STRATA_PDL_RESTRICT ids,
                                                    float* STRATA_PDL_RESTRICT weights) {
    const int lane = threadIdx.x;
    float values[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        float v = logits[lane + i * 32];
        values[i] = __isnanf(v) ? -3.402823466e+38f : (FAST_MATH ? ar_fast_ftz(v) : v);
    }
    float sel_logit = -3.402823466e+38f;
    float top0_logit = -3.402823466e+38f;
    int32_t sel_eid = -1;
#pragma unroll
    for (int rank = 0; rank < 8; ++rank) {
        float best = values[0];
        int expert = lane;
#pragma unroll
        for (int i = 1; i < 8; ++i) {
            if (values[i] > best) { best = values[i]; expert = lane + i * 32; }
        }
#pragma unroll
        for (int mask = 16; mask; mask >>= 1) {
            const float other = __shfl_xor_sync(0xffffffffu, best, mask, 32);
            const int other_id = __shfl_xor_sync(0xffffffffu, expert, mask, 32);
            if (other > best || (other == best && other_id < expert)) { best = other; expert = other_id; }
        }
        if (rank == 0) top0_logit = best;
        if ((expert & 31) == lane) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                if (lane + i * 32 == expert) values[i] = -INFINITY;
            }
        }
        if (rank == lane) { sel_logit = best; sel_eid = expert; }
    }
    const float w_raw = (lane < 8)
        ? (FAST_MATH ? __expf(ar_fast_sub_ftz(sel_logit, top0_logit)) : expf(sel_logit - top0_logit))
        : 0.0f;
    float selected_sum = w_raw;
#pragma unroll
    for (int mask = 16; mask; mask >>= 1) selected_sum += __shfl_xor_sync(0xffffffffu, selected_sum, mask, 32);
    selected_sum = fmaxf(selected_sum, 6.103515625e-5f);
    if (lane < 8) {
        ids[lane] = sel_eid;
        weights[lane] = FAST_MATH ? ar_fast_div_ftz(w_raw, selected_sum) : (w_raw / selected_sum);
    }
    return sel_eid;
}

template <bool FAST_MATH>
__global__ void __launch_bounds__(32) route_and_plan_256x8_t1_kernel(
    const float* logits_, int32_t* ids_, float* weights_,
    const int32_t* res_, const uint8_t* cache_base,
    const unsigned long long* slot_off, long long blob,
    int32_t* pl_, long long capx, volatile uint32_t* plan_err) {
    pdl_wait();
    pdl_trigger();   // after the wait (REVIEW-NV S4): a successor's pre-wait part never overlaps the GEMV two launches back
    const float* STRATA_PDL_RESTRICT logits = logits_;
    int32_t* STRATA_PDL_RESTRICT ids = ids_;
    float* STRATA_PDL_RESTRICT weights = weights_;
    const int32_t* STRATA_PDL_RESTRICT res = res_;
    int32_t* STRATA_PDL_RESTRICT pl = pl_;
    const int lane = threadIdx.x;
    const int32_t eid = topk_256x8_warp<FAST_MATH>(logits, ids, weights);
    const int32_t slot = (lane < 8 && eid >= 0 && eid < 256) ? res[eid] : -1;
#if defined(__HIPCC__)
    if (__any(lane < 8 && slot < 0)) {
#else
    if (__any_sync(0xffffffffu, lane < 8 && slot < 0)) {
#endif
        if (lane == 0) {
            pl[0] = 0; pl[1] = 0; pl[2] = 0;
            if (plan_err != nullptr) { *plan_err = 1; __threadfence_system(); }
        }
        return;
    }
    int32_t* counts = pl;
    int32_t* start = pl + 4;
    int32_t* dst = start + capx + 1;
    int32_t* tok = dst + capx;
    const long long ptr_off = ((4 + (capx + 1) + 2 * capx) + 1) & ~1ll;
    unsigned long long* ptr = (unsigned long long*) (pl + ptr_off);
    int32_t* start2 = pl + ptr_off + 4 * capx;
    if (lane < 8) {
        ptr[lane] = (unsigned long long) (cache_base + (slot_off ? (size_t) slot_off[slot] : (size_t) slot * (size_t) blob));
        start[lane] = lane;
        dst[lane] = lane;
        tok[lane] = 0;
    }
    if (lane == 0) {
        start[8] = 8;
        start2[0] = 8;
        counts[0] = 8;
        counts[1] = 8;
        counts[2] = 0;
    }
}

#if !defined(__HIPCC__) || !defined(STRATA_HIP_GFX906)   // wave32 HIP: hip_compat emulates __match_any_sync / __any_sync with ballots
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 700   // __match_any_sync
template <bool FAST_MATH>
__global__ void __launch_bounds__(128) route_and_plan_256x8_m4_kernel(
    const float* logits_, int32_t* ids_, float* weights_, int n_tok,
    const int32_t* res_, const uint8_t* cache_base,
    const unsigned long long* slot_off, long long blob,
    int32_t* pl_, long long capx, volatile uint32_t* plan_err) {
    pdl_wait();
    pdl_trigger();   // after the wait (REVIEW-NV S4): a successor's pre-wait part never overlaps the GEMV two launches back
    const float* STRATA_PDL_RESTRICT logits = logits_;
    int32_t* STRATA_PDL_RESTRICT ids = ids_;
    float* STRATA_PDL_RESTRICT weights = weights_;
    const int32_t* STRATA_PDL_RESTRICT res = res_;
    int32_t* STRATA_PDL_RESTRICT pl = pl_;
    __shared__ int32_t s_ids[32];
    const int lane = threadIdx.x;
    const int tk = threadIdx.y;
    const int32_t sel_eid = topk_256x8_warp<FAST_MATH>(logits + (size_t) tk * 256, ids + (size_t) tk * 8, weights + (size_t) tk * 8);
    if (lane < 8) s_ids[tk * 8 + lane] = sel_eid;
    __syncthreads();
    if (tk != 0) return;

    const int n = n_tok * 8;
    const int32_t eid = (lane < n) ? s_ids[lane] : (-2 - lane);
    const int32_t slot = (lane < n && eid >= 0 && eid < 256) ? res[eid] : -1;
    if (__any_sync(0xffffffffu, lane < n && slot < 0)) {
        if (lane == 0) {
            pl[0] = 0; pl[1] = 0; pl[2] = 0;
            if (plan_err != nullptr) { *plan_err = 1; __threadfence_system(); }
        }
        return;
    }
    int32_t* counts = pl;
    int32_t* start = pl + 4;
    int32_t* dst = start + capx + 1;
    int32_t* tok = dst + capx;
    const long long ptr_off = ((4 + (capx + 1) + 2 * capx) + 1) & ~1ll;
    unsigned long long* ptr = (unsigned long long*) (pl + ptr_off);
    int32_t* start2 = pl + ptr_off + 4 * capx;

    const unsigned active = (n == 32) ? 0xffffffffu : ((1u << n) - 1u);
    const unsigned match = __match_any_sync(0xffffffffu, eid) & active;
    const int first_j = (lane < n) ? (__ffs(match) - 1) : lane;
    const bool is_first = (lane < n) && (first_j == lane);
    const int rank_in_group = (lane < n) ? __popc(match & ((1u << lane) - 1u)) : 0;
    const int my_cnt = is_first ? __popc(match) : 0;
    const int my_pack = (my_cnt << 16) | (is_first ? 1 : 0);
    int pref = my_pack;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        const int up = __shfl_up_sync(0xffffffffu, pref, d);
        if (lane >= d) pref += up;
    }
    const int excl = pref - my_pack;
    const int fj_tot = __shfl_sync(0xffffffffu, excl, first_j);
    if (is_first) {
        const int grp_idx = excl & 0xffff;
        const int ent_start = excl >> 16;
        ptr[grp_idx] = (unsigned long long) (cache_base + (slot_off ? (size_t) slot_off[slot] : (size_t) slot * (size_t) blob));
        start[grp_idx] = ent_start;
    }
    if (lane < n) {
        const int out_idx = (fj_tot >> 16) + rank_in_group;
        dst[out_idx] = lane;
        tok[out_idx] = lane >> 3;
    }
    if (lane == 31) {
        const int n_grp = pref & 0xffff;
        start[n_grp] = n;
        start2[0] = n;
        counts[0] = n_grp;
        counts[1] = n;
        counts[2] = 0;
    }
}

#else   // sm_60 / sm_61: no __match_any_sync; never launched there (route_and_plan_256x8_supported() is false), but every pass must see the kernel
template <bool FAST_MATH>
__global__ void __launch_bounds__(128) route_and_plan_256x8_m4_kernel(
    const float*, int32_t*, float*, int,
    const int32_t*, const uint8_t*,
    const unsigned long long*, long long,
    int32_t*, long long, volatile uint32_t*) {}
#endif
template <bool FAST_MATH>
__global__ void __launch_bounds__(256) route_and_plan_256x8_m8_kernel(
    const float* logits_, int32_t* ids_, float* weights_, int n_tok,
    const int32_t* res_, const uint8_t* cache_base,
    const unsigned long long* slot_off, long long blob,
    int32_t* pl_, long long capx, volatile uint32_t* plan_err) {
    pdl_wait();
    pdl_trigger();   // after the wait (REVIEW-NV S4): a successor's pre-wait part never overlaps the GEMV two launches back
    const float* STRATA_PDL_RESTRICT logits = logits_;
    int32_t* STRATA_PDL_RESTRICT ids = ids_;
    float* STRATA_PDL_RESTRICT weights = weights_;
    const int32_t* STRATA_PDL_RESTRICT res = res_;
    int32_t* STRATA_PDL_RESTRICT pl = pl_;
    __shared__ int32_t s_ids[64];
    __shared__ int32_t s_first[256];
    __shared__ int32_t s_cnt[64];
    __shared__ int32_t s_grp_start[64];
    __shared__ int32_t s_w0_tot;
    __shared__ int32_t s_err;

    const int lane = threadIdx.x;
    const int tk = threadIdx.y;
    const int tid = tk * 32 + lane;
    const int nthreads = n_tok * 32;
    for (int i = tid; i < 256; i += nthreads) s_first[i] = 64;
    if (tid < 64) s_cnt[tid] = 0;
    if (tid == 0) s_err = 0;

    const int32_t sel_eid = topk_256x8_warp<FAST_MATH>(logits + (size_t) tk * 256, ids + (size_t) tk * 8, weights + (size_t) tk * 8);
    if (lane < 8) s_ids[tk * 8 + lane] = sel_eid;
    __syncthreads();

    const int n = n_tok * 8;
    int32_t eid = -1;
    int32_t slot = -1;
    if (tid < n) {
        eid = s_ids[tid];
        slot = (eid >= 0 && eid < 256) ? res[eid] : -1;
        if (slot < 0) atomicExch(&s_err, 1);
        else atomicMin(&s_first[eid], tid);
    }
    __syncthreads();
    if (s_err != 0) {
        if (tid == 0) {
            pl[0] = 0; pl[1] = 0; pl[2] = 0;
            if (plan_err != nullptr) { *plan_err = 1; __threadfence_system(); }
        }
        return;
    }

    int32_t f = -1;
    int32_t rank_in_grp = 0;
    if (tid < n) {
        f = s_first[eid];
        rank_in_grp = atomicAdd(&s_cnt[f], 1);
    }
    __syncthreads();

    int32_t* counts = pl;
    int32_t* start = pl + 4;
    int32_t* dst = start + capx + 1;
    int32_t* tok = dst + capx;
    const long long ptr_off = ((4 + (capx + 1) + 2 * capx) + 1) & ~1ll;
    unsigned long long* ptr = (unsigned long long*) (pl + ptr_off);
    int32_t* start2 = pl + ptr_off + 4 * capx;

    int my_pack = 0;
    int pref = 0;
    if (tid < 64) {
        const bool is_first = (tid < n) && (f == tid);
        my_pack = is_first ? ((s_cnt[tid] << 16) | 1) : 0;
        pref = my_pack;
#pragma unroll
        for (int d = 1; d < 32; d <<= 1) {
            const int up = __shfl_up_sync(0xffffffffu, pref, d);
            if (lane >= d) pref += up;
        }
        if (tid == 31) s_w0_tot = pref;
    }
    __syncthreads();

    if (tid < 64) {
        if (tk == 1) pref += s_w0_tot;
        const int excl = pref - my_pack;
        if (tid < n && f == tid) {
            const int grp_idx = excl & 0xffff;
            const int ent_start = excl >> 16;
            s_grp_start[tid] = ent_start;
            ptr[grp_idx] = (unsigned long long) (cache_base + (slot_off ? (size_t) slot_off[slot] : (size_t) slot * (size_t) blob));
            start[grp_idx] = ent_start;
        }
        if (tid == 63) {
            const int n_grp = pref & 0xffff;
            start[n_grp] = n;
            start2[0] = n;
            counts[0] = n_grp;
            counts[1] = n;
            counts[2] = 0;
        }
    }
    __syncthreads();

    if (tid < n) {
        const int out_idx = s_grp_start[f] + rank_in_grp;
        dst[out_idx] = tid;
        tok[out_idx] = tid >> 3;
    }
}

#endif  // !__HIPCC__ || !STRATA_HIP_GFX906 for m4/m8
#if STRATA_VERIFY_MAX_T >= 16
// Wide-64 fused router top-8 (256 experts) + exact 64-bin O(n) descending-count LPT all-resident plan
// (n_tok in 9..64). Launched with dim3(32, 16) so threadIdx.x is always lane (0..31) matching topk_256x8_warp.
// Ordering active expert groups by descending token count schedules heavy experts in wave 0 of MoE instead of
// straggling in the tail. Clean PDL ordering: pdl_wait() before reading logits, pdl_trigger() after all writes.
template <bool FAST_MATH>
__global__ void __launch_bounds__(512) route_and_plan_256x8_w64_kernel(
    const float* logits_, int32_t* ids_, float* weights_, int n_tok,
    const int32_t* res_, const uint8_t* cache_base,
    const unsigned long long* slot_off, long long blob,
    int32_t* pl_, long long capx, volatile uint32_t* plan_err) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 700
    pdl_wait();
    const float* STRATA_PDL_RESTRICT logits = logits_;
    int32_t* STRATA_PDL_RESTRICT ids = ids_;
    float* STRATA_PDL_RESTRICT weights = weights_;
    const int32_t* STRATA_PDL_RESTRICT res = res_;
    int32_t* STRATA_PDL_RESTRICT pl = pl_;
    __shared__ int32_t s_ids[512];
    __shared__ int32_t s_cnt[256];
    __shared__ int32_t s_grp_start[256];
    __shared__ int32_t s_bin_cnt[64];
    __shared__ int32_t s_bin_grp_base[64];
    __shared__ int32_t s_bin_ent_base[64];
    __shared__ int32_t s_w0_tot;
    __shared__ int32_t s_err;

    const int lane = (int) threadIdx.x;
    const int warp = (int) threadIdx.y;
    const int tid = warp * 32 + lane;
    if (tid < 256) s_cnt[tid] = 0;
    if (tid < 64) s_bin_cnt[tid] = 0;
    if (tid == 0) s_err = 0;

    for (int tk = warp; tk < n_tok; tk += 16) {
        const int32_t sel_eid = topk_256x8_warp<FAST_MATH>(logits + (size_t) tk * 256u, ids + (size_t) tk * 8u, weights + (size_t) tk * 8u);
        if (lane < 8) s_ids[tk * 8 + lane] = sel_eid;
    }
    __syncthreads();

    const int n = n_tok * 8;
    int32_t eid = -1;
    int32_t rank_in_grp = 0;
    if (tid < n) {
        eid = s_ids[tid];
        const int32_t slot = (eid >= 0 && eid < 256) ? res[eid] : -1;
        if (slot < 0) atomicExch(&s_err, 1);
        else rank_in_grp = atomicAdd(&s_cnt[eid], 1);
    }
    __syncthreads();
    if (s_err != 0) {
        if (tid == 0) {
            pl[0] = 0; pl[1] = 0; pl[2] = 0;
            if (plan_err != nullptr) { *plan_err = 1; __threadfence_system(); }
        }
        __syncthreads();
        pdl_trigger();
        return;
    }

    int32_t* counts = pl;
    int32_t* start = pl + 4;
    int32_t* dst = start + capx + 1;
    int32_t* tok = dst + capx;
    const long long ptr_off = ((4 + (capx + 1) + 2 * capx) + 1) & ~1ll;
    unsigned long long* ptr = (unsigned long long*) (pl + ptr_off);
    int32_t* start2 = pl + ptr_off + 4 * capx;

    // Exact 64-bin descending count sort: bin b = 64 - cnt puts cnt=64 first (b=0) and cnt=1 last (b=63).
    int my_cnt = 0;
    int my_bin = 0;
    int rank_in_bin = 0;
    if (tid < 256) {
        my_cnt = s_cnt[tid];
        if (my_cnt > 64) {
            atomicExch(&s_err, 1);
            my_cnt = 0;
        } else if (my_cnt > 0) {
            my_bin = 64 - my_cnt;
            rank_in_bin = atomicAdd(&s_bin_cnt[my_bin], 1);
        }
    }
    __syncthreads();
    if (s_err != 0) {
        if (tid == 0) {
            pl[0] = 0; pl[1] = 0; pl[2] = 0;
            if (plan_err != nullptr) { *plan_err = 1; __threadfence_system(); }
        }
        __syncthreads();
        pdl_trigger();
        return;
    }

    int b_pack = 0;
    int b_pref = 0;
    if (tid < 64) {
        const int bg = s_bin_cnt[tid];
        const int be = bg * (64 - tid);
        b_pack = (be << 16) | bg;
        b_pref = b_pack;
#pragma unroll
        for (int d = 1; d < 32; d <<= 1) {
            const int up = __shfl_up_sync(0xffffffffu, b_pref, d);
            if (lane >= d) b_pref += up;
        }
        if (tid == 31) s_w0_tot = b_pref;
    }
    __syncthreads();

    if (tid < 64) {
        if (warp == 1) b_pref += s_w0_tot;
        const int excl = b_pref - b_pack;
        s_bin_grp_base[tid] = excl & 0xffff;
        s_bin_ent_base[tid] = excl >> 16;
        if (tid == 63) {
            const int n_grp = b_pref & 0xffff;
            start[n_grp] = n;
            start2[0] = n;
            counts[0] = n_grp;
            counts[1] = n;
            counts[2] = 0;
        }
    }
    __syncthreads();

    if (tid < 256 && my_cnt > 0) {
        const int grp_idx = s_bin_grp_base[my_bin] + rank_in_bin;
        const int ent_start = s_bin_ent_base[my_bin] + rank_in_bin * my_cnt;
        const int32_t slot = res[tid];
        s_grp_start[tid] = ent_start;
        ptr[grp_idx] = (unsigned long long) (cache_base + (slot_off ? (size_t) slot_off[slot] : (size_t) slot * (size_t) blob));
        start[grp_idx] = ent_start;
    }
    __syncthreads();

    if (tid < n) {
        const int out_idx = s_grp_start[eid] + rank_in_grp;
        dst[out_idx] = tid;
        tok[out_idx] = tid >> 3;
    }
    __syncthreads();
    pdl_trigger();
#else
    (void) logits_; (void) ids_; (void) weights_; (void) n_tok; (void) res_; (void) cache_base;
    (void) slot_off; (void) blob; (void) pl_; (void) capx; (void) plan_err;
#endif
}
#if STRATA_VERIFY_MAX_T > 64
// Wide-128 fused router top-8 (256 experts) + exact 128-bin O(n) descending-count LPT all-resident plan
// (n_tok in 65..128, n <= 1024). Launched with dim3(32, 16) = 512 threads (each thread handles 2 entries).
template <bool FAST_MATH = false>
__global__ void __launch_bounds__(512) route_and_plan_256x8_w128_kernel(
    const float* logits_, int32_t* ids_, float* weights_, int n_tok,
    const int32_t* res_, const uint8_t* cache_base,
    const unsigned long long* slot_off, long long blob,
    int32_t* pl_, long long capx, volatile uint32_t* plan_err) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 700
    pdl_wait();
    const float* STRATA_PDL_RESTRICT logits = logits_;
    int32_t* STRATA_PDL_RESTRICT ids = ids_;
    float* STRATA_PDL_RESTRICT weights = weights_;
    const int32_t* STRATA_PDL_RESTRICT res = res_;
    int32_t* STRATA_PDL_RESTRICT pl = pl_;
    __shared__ int32_t s_ids[1024];
    __shared__ int32_t s_cnt[256];
    __shared__ int32_t s_grp_start[256];
    __shared__ int32_t s_bin_cnt[128];
    __shared__ int32_t s_bin_grp_base[128];
    __shared__ int32_t s_bin_ent_base[128];
    __shared__ int32_t s_wsum[4];
    __shared__ int32_t s_err;

    const int lane = (int) threadIdx.x;
    const int warp = (int) threadIdx.y;
    const int tid = warp * 32 + lane;
    if (tid < 256) s_cnt[tid] = 0;
    if (tid < 128) s_bin_cnt[tid] = 0;
    if (tid == 0) s_err = 0;

    for (int tk = warp; tk < n_tok; tk += 16) {
        const int32_t sel_eid = topk_256x8_warp<FAST_MATH>(logits + (size_t) tk * 256u, ids + (size_t) tk * 8u, weights + (size_t) tk * 8u);
        if (lane < 8) s_ids[tk * 8 + lane] = sel_eid;
    }
    __syncthreads();

    const int n = n_tok * 8;
    int32_t eid0 = -1, eid1 = -1;
    int32_t rank0 = 0, rank1 = 0;
    if (tid < n) {
        eid0 = s_ids[tid];
        const int32_t slot0 = (eid0 >= 0 && eid0 < 256) ? res[eid0] : -1;
        if (slot0 < 0) atomicExch(&s_err, 1);
        else rank0 = atomicAdd(&s_cnt[eid0], 1);
    }
    if (tid + 512 < n) {
        eid1 = s_ids[tid + 512];
        const int32_t slot1 = (eid1 >= 0 && eid1 < 256) ? res[eid1] : -1;
        if (slot1 < 0) atomicExch(&s_err, 1);
        else rank1 = atomicAdd(&s_cnt[eid1], 1);
    }
    __syncthreads();
    if (s_err != 0) {
        if (tid == 0) {
            pl[0] = 0; pl[1] = 0; pl[2] = 0;
            if (plan_err != nullptr) { *plan_err = 1; __threadfence_system(); }
        }
        __syncthreads();
        pdl_trigger();
        return;
    }

    int32_t* counts = pl;
    int32_t* start = pl + 4;
    int32_t* dst = start + capx + 1;
    int32_t* tok = dst + capx;
    const long long ptr_off = ((4 + (capx + 1) + 2 * capx) + 1) & ~1ll;
    unsigned long long* ptr = (unsigned long long*) (pl + ptr_off);
    int32_t* start2 = pl + ptr_off + 4 * capx;

    int my_cnt = 0;
    int my_bin = 0;
    int rank_in_bin = 0;
    if (tid < 256) {
        my_cnt = s_cnt[tid];
        if (my_cnt > 128) {
            atomicExch(&s_err, 1);
            my_cnt = 0;
        } else if (my_cnt > 0) {
            my_bin = 128 - my_cnt;
            rank_in_bin = atomicAdd(&s_bin_cnt[my_bin], 1);
        }
    }
    __syncthreads();
    if (s_err != 0) {
        if (tid == 0) {
            pl[0] = 0; pl[1] = 0; pl[2] = 0;
            if (plan_err != nullptr) { *plan_err = 1; __threadfence_system(); }
        }
        __syncthreads();
        pdl_trigger();
        return;
    }

    int b_pack = 0;
    int b_pref = 0;
    if (tid < 128) {
        const int bg = s_bin_cnt[tid];
        const int be = bg * (128 - tid);
        b_pack = (be << 16) | bg;
        b_pref = b_pack;
#pragma unroll
        for (int d = 1; d < 32; d <<= 1) {
            const int up = __shfl_up_sync(0xffffffffu, b_pref, d);
            if (lane >= d) b_pref += up;
        }
        if (lane == 31) s_wsum[warp] = b_pref;
    }
    __syncthreads();

    if (tid < 128) {
        int carry = 0;
        for (int w = 0; w < warp; ++w) carry += s_wsum[w];
        b_pref += carry;
        const int excl = b_pref - b_pack;
        s_bin_grp_base[tid] = excl & 0xffff;
        s_bin_ent_base[tid] = excl >> 16;
        if (tid == 127) {
            const int n_grp = b_pref & 0xffff;
            start[n_grp] = n;
            start2[0] = n;
            counts[0] = n_grp;
            counts[1] = n;
            counts[2] = 0;
        }
    }
    __syncthreads();

    if (tid < 256 && my_cnt > 0) {
        const int grp_idx = s_bin_grp_base[my_bin] + rank_in_bin;
        const int ent_start = s_bin_ent_base[my_bin] + rank_in_bin * my_cnt;
        const int32_t slot = res[tid];
        s_grp_start[tid] = ent_start;
        ptr[grp_idx] = (unsigned long long) (cache_base + (slot_off ? (size_t) slot_off[slot] : (size_t) slot * (size_t) blob));
        start[grp_idx] = ent_start;
    }
    __syncthreads();

    if (tid < n) {
        const int out_idx = s_grp_start[eid0] + rank0;
        dst[out_idx] = tid;
        tok[out_idx] = tid >> 3;
    }
    if (tid + 512 < n) {
        const int idx = tid + 512;
        const int out_idx = s_grp_start[eid1] + rank1;
        dst[out_idx] = idx;
        tok[out_idx] = idx >> 3;
    }
    __syncthreads();
    pdl_trigger();
#else
    (void) logits_; (void) ids_; (void) weights_; (void) n_tok; (void) res_; (void) cache_base;
    (void) slot_off; (void) blob; (void) pl_; (void) capx; (void) plan_err;
#endif
}
#endif  // STRATA_VERIFY_MAX_T > 64
#endif  // STRATA_VERIFY_MAX_T >= 16

#if defined(__HIPCC__) && !defined(STRATA_HIP_GFX906) && (STRATA_VERIFY_MAX_T >= 16)
// R9700 (gfx1201): 0-ULP bit-exact route_and_plan_256x8 with Physical-VRAM-Address-Sorted active expert worklist!
// vsort_mode: 1 = ascending physical VRAM slot, 2 = heavy(cnt>=4)-first then ascending slot.
__global__ void __launch_bounds__(512) route_and_plan_256x8_vsort_r97_kernel(
    const float* __restrict__ logits, int32_t* __restrict__ ids, float* __restrict__ weights, int n_tok,
    const int32_t* __restrict__ res, const uint8_t* cache_base,
    const unsigned long long* slot_off, long long blob,
    int32_t* __restrict__ pl, long long capx, volatile uint32_t* plan_err, int vsort_mode) {
    __shared__ int32_t s_ids[512];
    __shared__ int32_t s_cnt[256];
    __shared__ int32_t s_grp_start[256];
    __shared__ uint32_t s_key[256];
    __shared__ int32_t s_wsum[8];
    __shared__ int32_t s_err;

    const int lane = (int) threadIdx.x;
    const int warp = (int) threadIdx.y;
    const int tid  = warp * 32 + lane;
    if (tid < 256) s_cnt[tid] = 0;
    if (tid == 0) s_err = 0;

    for (int tk = warp; tk < n_tok; tk += 16) {
        const int32_t sel_eid = topk_256x8_warp(logits + (size_t) tk * 256u, ids + (size_t) tk * 8u, weights + (size_t) tk * 8u);
        if (lane < 8) s_ids[tk * 8 + lane] = sel_eid;
    }
    __syncthreads();

    const int n = n_tok * 8;
    int32_t eid = -1;
    int32_t rank_in_grp = 0;
    if (tid < n) {
        eid = s_ids[tid];
        const int32_t slot = (eid >= 0 && eid < 256) ? res[eid] : -1;
        if (slot < 0) atomicExch(&s_err, 1);
        else rank_in_grp = atomicAdd(&s_cnt[eid], 1);
    }
    __syncthreads();
    if (s_err != 0) {
        if (tid == 0) {
            pl[0] = 0; pl[1] = 0; pl[2] = 0;
            if (plan_err != nullptr) { *plan_err = 1; __threadfence_system(); }
        }
        return;
    }

    int32_t* counts = pl;
    int32_t* start  = pl + 4;
    int32_t* dst    = start + capx + 1;
    int32_t* tok    = dst + capx;
    const long long ptr_off = ((4 + (capx + 1) + 2 * capx) + 1) & ~1ll;
    unsigned long long* ptr = (unsigned long long*) (pl + ptr_off);
    int32_t* start2 = pl + ptr_off + 4 * capx;

    if (tid < 256) {
        const int cnt = s_cnt[tid];
        uint32_t key = 0xFFFFFFFFu;
        if (cnt > 0) {
            const uint32_t slot = (uint32_t) res[tid];
            const uint32_t bkt = (vsort_mode == 2) ? ((cnt >= 4) ? 0u : 1u) : 0u;
            key = (bkt << 24) | ((slot & 0xFFFFu) << 8) | (uint32_t) tid;
        }
        s_key[tid] = key;
    }
    __syncthreads();

    for (int k = 2; k <= 256; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            if (tid < 256) {
                const int ixj = tid ^ j;
                if (ixj > tid) {
                    const uint32_t a_k = s_key[tid];
                    const uint32_t b_k = s_key[ixj];
                    const bool asc = ((tid & k) == 0);
                    if ((a_k > b_k) == asc) {
                        s_key[tid] = b_k;
                        s_key[ixj] = a_k;
                    }
                }
            }
            __syncthreads();
        }
    }

    int pref = 0, pack = 0, eid_s = 0;
    bool active = false;
    if (tid < 256) {
        const uint32_t sk = s_key[tid];
        active = (sk != 0xFFFFFFFFu);
        eid_s = active ? (int) (sk & 0xFFu) : 0;
        const int c_val = active ? s_cnt[eid_s] : 0;
        const int g_val = active ? 1 : 0;
        pack = (c_val << 16) | g_val;
        pref = pack;
#pragma unroll
        for (int d = 1; d < 32; d <<= 1) {
            const int up = __shfl_up_sync(0xffffffffu, pref, d);
            if (lane >= d) pref += up;
        }
        if (lane == 31) s_wsum[warp] = pref;
    }
    __syncthreads();
    if (tid < 32) {
        int wp = (lane < 8) ? s_wsum[lane] : 0;
#pragma unroll
        for (int d = 1; d < 8; d <<= 1) {
            const int up = __shfl_up_sync(0xffffffffu, wp, d);
            if (lane >= d) wp += up;
        }
        if (lane < 8) s_wsum[lane] = wp;
    }
    __syncthreads();
    if (tid < 256) {
        const int w_off = (warp > 0) ? s_wsum[warp - 1] : 0;
        const int excl = (pref + w_off) - pack;
        const int ent_start = excl >> 16;
        if (active) {
            const int32_t slot = res[eid_s];
            s_grp_start[eid_s] = ent_start;
            ptr[tid] = (unsigned long long) (cache_base + (slot_off ? (size_t) slot_off[slot] : (size_t) slot * (size_t) blob));
            start[tid] = ent_start;
        }
        if (tid == 255) {
            const int tot_pack = pref + w_off;
            const int n_grp = tot_pack & 0xFFFF;
            start[n_grp] = n;
            start2[0] = n;
            counts[0] = n_grp;
            counts[1] = n;
            counts[2] = 0;
        }
    }
    __syncthreads();

    if (tid < n) {
        const int out_idx = s_grp_start[eid] + rank_in_grp;
        dst[out_idx] = tid;
        tok[out_idx] = tid >> 3;
    }
}
#endif


#if !defined(__HIPCC__) || !defined(STRATA_HIP_GFX906)   // wave32 HIP as m4/m8
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 700   // __match_any_sync
__global__ void __launch_bounds__(32) resident_plan_warp_kernel(const int32_t* __restrict__ ids, int n, int k,
                                                                const int32_t* __restrict__ res, int n_expert,
                                                                const uint8_t* cache_base,
                                                                const unsigned long long* slot_off, long long blob,
                                                                int32_t* __restrict__ pl, long long capx,
                                                                uint32_t* skip, uint32_t ring,
                                                                volatile uint32_t* plan_err) {
    const int lane = threadIdx.x;
    const int32_t eid = (lane < n) ? ids[lane] : (-2 - lane);
    const int32_t slot = (lane < n && eid >= 0 && eid < n_expert) ? res[eid] : -1;
    if (__any_sync(0xffffffffu, lane < n && slot < 0)) {
        if (lane == 0) {
            if (skip != nullptr) *skip = 0;
            else {
                pl[0] = 0; pl[1] = 0; pl[2] = 0;
                if (plan_err != nullptr) { *plan_err = 1; __threadfence_system(); }
            }
        }
        return;
    }
    int32_t* counts = pl;
    int32_t* start = pl + 4;
    int32_t* dst = start + capx + 1;
    int32_t* tok = dst + capx;
    const long long ptr_off = ((4 + (capx + 1) + 2 * capx) + 1) & ~1ll;
    unsigned long long* ptr = (unsigned long long*) (pl + ptr_off);
    int32_t* start2 = pl + ptr_off + 4 * capx;

    // Fast path for T == 1 (n == k): all k top experts of one token are strictly distinct!
    if (n == k) {
        if (lane < n) {
            ptr[lane] = (unsigned long long) (cache_base + (slot_off ? (size_t) slot_off[slot] : (size_t) slot * (size_t) blob));
            start[lane] = lane;
            dst[lane] = lane;
            tok[lane] = 0;
        }
        if (lane == 0) {
            start[n] = n;
            start2[0] = n;
            counts[0] = n;
            counts[1] = n;
            counts[2] = 0;
            if (skip != nullptr) { __threadfence(); *skip = ring; }
        }
        return;
    }

    // T == 2..4 (n <= 32): single-cycle Ampere __match_any_sync grouping, zero shared memory, zero barriers!
    const unsigned active = (n == 32) ? 0xffffffffu : ((1u << n) - 1u);
    const unsigned match = __match_any_sync(0xffffffffu, eid) & active;
    const int first_j = (lane < n) ? (__ffs(match) - 1) : lane;
    const bool is_first = (lane < n) && (first_j == lane);
    const int rank_in_group = (lane < n) ? __popc(match & ((1u << lane) - 1u)) : 0;
    const int my_cnt = is_first ? __popc(match) : 0;
    const int my_pack = (my_cnt << 16) | (is_first ? 1 : 0);
    int pref = my_pack;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        const int up = __shfl_up_sync(0xffffffffu, pref, d);
        if (lane >= d) pref += up;
    }
    const int excl = pref - my_pack;
    const int fj_tot = __shfl_sync(0xffffffffu, excl, first_j);
    if (is_first) {
        const int grp_idx = excl & 0xffff;
        const int ent_start = excl >> 16;
        ptr[grp_idx] = (unsigned long long) (cache_base + (slot_off ? (size_t) slot_off[slot] : (size_t) slot * (size_t) blob));
        start[grp_idx] = ent_start;
    }
    if (lane < n) {
        const int out_idx = (fj_tot >> 16) + rank_in_group;
        dst[out_idx] = lane;
        tok[out_idx] = lane / k;
    }
    const int groups = __shfl_sync(0xffffffffu, pref, 31) & 0xffff;
    if (lane == 0) {
        start[groups] = n;
        start2[0] = n;
        counts[0] = groups;
        counts[1] = n;
        counts[2] = 0;
        if (skip != nullptr) { __threadfence(); *skip = ring; }
    }
}
#else   // sm_60 / sm_61: see route_and_plan_256x8_m4_kernel
__global__ void __launch_bounds__(32) resident_plan_warp_kernel(const int32_t* __restrict__, int, int,
                                                                const int32_t* __restrict__, int,
                                                                const uint8_t*,
                                                                const unsigned long long*, long long,
                                                                int32_t* __restrict__, long long,
                                                                uint32_t*, uint32_t,
                                                                volatile uint32_t*) {}
#endif
#endif   // !__HIPCC__ || !STRATA_HIP_GFX906 for resident_plan_warp_kernel

#if !defined(__HIPCC__)
// Opt-in single-launch 65-CTA 0-ULP fused router GEMV (+ aux CTA) + top-8 (+ optional all-resident plan)
// for q4_lite (N=2048, NE=256, K=8, NT in {1, 5, 6, 7, 8}; STRATA_ROUTER_FUSED=1).
// - R=4 rows/CTA -> 64 router CTAs + 1 aux CTA = 65 CTAs (64 if w_aux == nullptr); 4x less X L2 traffic.
// - Per-group device counter `ctr_` is zero-initialized once and reset to 0 by the last CTA before Phase 2.
// - Last CTA reads logits with __ldcg (coherent L2 bypass of SM L1) for 100% CUDA-graph replay safety.
// - PLAN=true matches verify_kernels.cu's IEEE expf / div (0-ULP vs route_and_plan_256x8).
// - PLAN=false matches native_router.cu's --use_fast_math __expf / div.full.f32 (0-ULP vs route_topk_logits).
__device__ __forceinline__ float rf_f32_from_bf16(uint16_t h) {
    return __uint_as_float((uint32_t) h << 16);
}

__device__ __forceinline__ float rf_warp_sum(float v) {
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) v += __shfl_xor_sync(0xffffffffu, v, mask, 32);
    return v;
}

template <bool FAST_MATH>
__device__ __forceinline__ int32_t topk_256x8_warp_cg(const float* STRATA_PDL_RESTRICT logits,
                                                      int32_t* STRATA_PDL_RESTRICT ids,
                                                      float* STRATA_PDL_RESTRICT weights,
                                                      int lane) {
    float values[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float v = __ldcg(logits + lane + i * 32);
        values[i] = __isnanf(v) ? -3.402823466e+38f : (FAST_MATH ? ar_fast_ftz(v) : v);
    }
    float sel_logit = -3.402823466e+38f;
    float top0_logit = -3.402823466e+38f;
    int32_t sel_eid = -1;
#pragma unroll
    for (int rank = 0; rank < 8; ++rank) {
        float best = values[0];
        int expert = lane;
#pragma unroll
        for (int i = 1; i < 8; ++i) {
            if (values[i] > best) { best = values[i]; expert = lane + i * 32; }
        }
#pragma unroll
        for (int mask = 16; mask; mask >>= 1) {
            const float other = __shfl_xor_sync(0xffffffffu, best, mask, 32);
            const int other_id = __shfl_xor_sync(0xffffffffu, expert, mask, 32);
            if (other > best || (other == best && other_id < expert)) { best = other; expert = other_id; }
        }
        if (rank == 0) top0_logit = best;
        if ((expert & 31) == lane) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                if (lane + i * 32 == expert) values[i] = -INFINITY;
            }
        }
        if (rank == lane) { sel_logit = best; sel_eid = expert; }
    }
    const float w_raw = (lane < 8)
        ? (FAST_MATH ? __expf(ar_fast_sub_ftz(sel_logit, top0_logit)) : expf(sel_logit - top0_logit))
        : 0.0f;
    float selected_sum = w_raw;
#pragma unroll
    for (int mask = 16; mask; mask >>= 1) selected_sum += __shfl_xor_sync(0xffffffffu, selected_sum, mask, 32);
    selected_sum = fmaxf(selected_sum, 6.103515625e-5f);
    if (lane < 8) {
        ids[lane] = sel_eid;
        weights[lane] = FAST_MATH ? ar_fast_div_ftz(w_raw, selected_sum) : (w_raw / selected_sum);
    }
    return sel_eid;
}

template <int NT, int R, bool PLAN, bool FAST_MATH = !PLAN>
__global__ void __launch_bounds__(256) router_gemv_and_plan_256x8_kernel(
    const float* x_, int64_t ldx,
    const uint16_t* w_, float* y_, int64_t ldy,
    const uint16_t* w_aux_, float* y_aux_, int64_t ldy_aux,
    int32_t* ids_, float* weights_,
    const int32_t* res_, const uint8_t* cache_base,
    const unsigned long long* slot_off, long long blob,
    int32_t* pl_, long long capx, volatile uint32_t* plan_err,
    uint32_t* ctr_) {
#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ >= 700)
    static_assert(NT == 1 || (NT >= 5 && NT <= 8), "router_gemv_and_plan_256x8_kernel: NT in {1, 5..8}");
    static_assert(R == 4, "router_gemv_and_plan_256x8_kernel: R=4 (65 CTAs)");

    const float* STRATA_PDL_RESTRICT x = x_;
    const uint16_t* __restrict__ w = w_;
    float* STRATA_PDL_RESTRICT y = y_;
    const uint16_t* __restrict__ w_aux = w_aux_;
    float* STRATA_PDL_RESTRICT y_aux = y_aux_;

    struct PlanSmem {
        int32_t s_ids[64];
        int32_t s_first[256];
        uint32_t s_mask[64][2];
        int32_t s_grp_start[64];
        int32_t s_w0_tot;
        int32_t s_err;
    };
    union SharedBuf {
        float partials[R][NT][8];
        PlanSmem plan;
    };
    __shared__ SharedBuf smem;
    __shared__ int is_last;

    const int t = threadIdx.x;
    const int lane = t & 31;
    const int warp = t >> 5;
    constexpr int kRouterCtas = 256 / R;
    const bool is_aux = ((int) blockIdx.x >= kRouterCtas);

    // Phase 1: Exact 0-ULP BF16 GEMV (scoped so NVCC frees all GEMV regs before Phase 2)
    {
        if (is_aux) {
            const uint32_t* w2 = reinterpret_cast<const uint32_t*>(w_aux);
            uint32_t wv[4];
#pragma unroll
            for (int qq = 0; qq < 4; ++qq) wv[qq] = __ldg(w2 + t + qq * 256);
            pdl_wait();
            float acc[NT];
#pragma unroll
            for (int k = 0; k < NT; ++k) acc[k] = 0.0f;
#pragma unroll
            for (int qq = 0; qq < 4; ++qq) {
                const float w0 = rf_f32_from_bf16((uint16_t) wv[qq]);
                const float w1 = rf_f32_from_bf16((uint16_t) (wv[qq] >> 16));
#pragma unroll
                for (int k = 0; k < NT; ++k) {
                    const float2 in = *(reinterpret_cast<const float2*>(x + (size_t) k * ldx) + (t + qq * 256));
                    acc[k] = __fmaf_rn(w0, in.x, acc[k]);
                    acc[k] = __fmaf_rn(w1, in.y, acc[k]);
                }
            }
#pragma unroll
            for (int k = 0; k < NT; ++k) {
                const float s = rf_warp_sum(acc[k]);
                if (lane == 0) smem.partials[0][k][warp] = s;
            }
            __syncthreads();
            if (warp == 0) {
#pragma unroll
                for (int k = 0; k < NT; ++k) {
                    const float s = rf_warp_sum(lane < 8 ? smem.partials[0][k][lane] : 0.0f);
                    if (lane == 0) y_aux[(size_t) k * ldy_aux] = s;
                }
            }
        } else {
            const int row0 = (int) blockIdx.x * R;
            uint32_t wv[R][4];
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const uint32_t* w2 = reinterpret_cast<const uint32_t*>(w + (size_t) (row0 + r) * 2048);
#pragma unroll
                for (int qq = 0; qq < 4; ++qq) wv[r][qq] = __ldg(w2 + t + qq * 256);
            }
            pdl_wait();
            float acc[R][NT];
#pragma unroll
            for (int r = 0; r < R; ++r)
#pragma unroll
                for (int k = 0; k < NT; ++k) acc[r][k] = 0.0f;
#pragma unroll
            for (int qq = 0; qq < 4; ++qq) {
#pragma unroll
                for (int k = 0; k < NT; ++k) {
                    const float2 in = *(reinterpret_cast<const float2*>(x + (size_t) k * ldx) + (t + qq * 256));
#pragma unroll
                    for (int r = 0; r < R; ++r) {
                        const float w0 = rf_f32_from_bf16((uint16_t) wv[r][qq]);
                        const float w1 = rf_f32_from_bf16((uint16_t) (wv[r][qq] >> 16));
                        acc[r][k] = __fmaf_rn(w0, in.x, acc[r][k]);
                        acc[r][k] = __fmaf_rn(w1, in.y, acc[r][k]);
                    }
                }
            }
#pragma unroll
            for (int r = 0; r < R; ++r) {
#pragma unroll
                for (int k = 0; k < NT; ++k) {
                    const float s = rf_warp_sum(acc[r][k]);
                    if (lane == 0) smem.partials[r][k][warp] = s;
                }
            }
            __syncthreads();
            if (warp < R) {
#pragma unroll
                for (int k = 0; k < NT; ++k) {
                    const float s = rf_warp_sum(lane < 8 ? smem.partials[warp][k][lane] : 0.0f);
                    if (lane == 0) y[(size_t) k * ldy + row0 + warp] = s;
                }
            }
        }
    }

    // Inter-CTA arrival barrier: flush every writer warp's global stores to L2 BEFORE __syncthreads() + atomicAdd
    __threadfence();
    __syncthreads();
    if (t == 0) {
        is_last = (atomicAdd(ctr_, 1u) == (gridDim.x - 1u)) ? 1 : 0;
    }
    __syncthreads();
    if (!is_last) {
        pdl_trigger();
        return;
    }
    if (t == 0) atomicExch(ctr_, 0u);
    __threadfence();
    pdl_trigger();   // REVIEW-NV S4: pdl_wait() already executed; dependent MoE waits at pdl_wait() before reading pl/ids

    // Phase 2: Last CTA executes exact top-8 (+ optional deterministic all-resident plan) via coherent __ldcg
    int32_t* STRATA_PDL_RESTRICT ids = ids_;
    float* STRATA_PDL_RESTRICT weights = weights_;

    if constexpr (!PLAN) {
        (void) res_; (void) cache_base; (void) slot_off; (void) blob;
        (void) pl_; (void) capx; (void) plan_err;
        if (warp < NT) {
            topk_256x8_warp_cg<FAST_MATH>(y + (size_t) warp * ldy, ids + (size_t) warp * 8,
                                          weights + (size_t) warp * 8, lane);
        }
        return;
    } else {
        const int32_t* STRATA_PDL_RESTRICT res = res_;
        int32_t* STRATA_PDL_RESTRICT pl = pl_;
        int32_t* counts = pl;
        int32_t* start = pl + 4;
        int32_t* dst = start + capx + 1;
        int32_t* tok = dst + capx;
        const long long ptr_off = ((4 + (capx + 1) + 2 * capx) + 1) & ~1ll;
        unsigned long long* ptr = (unsigned long long*) (pl + ptr_off);
        int32_t* start2 = pl + ptr_off + 4 * capx;

        if constexpr (NT == 1) {
            if (warp != 0) return;
            const int32_t eid = topk_256x8_warp_cg<FAST_MATH>(y, ids, weights, lane);
            const int32_t slot = (lane < 8 && eid >= 0 && eid < 256) ? res[eid] : -1;
            if (__any_sync(0xffffffffu, lane < 8 && slot < 0)) {
                if (lane == 0) {
                    pl[0] = 0; pl[1] = 0; pl[2] = 0;
                    if (plan_err != nullptr) { *plan_err = 1; __threadfence_system(); }
                }
                return;
            }
            if (lane < 8) {
                ptr[lane] = (unsigned long long) (cache_base + (slot_off ? (size_t) slot_off[slot] : (size_t) slot * (size_t) blob));
                start[lane] = lane;
                dst[lane] = lane;
                tok[lane] = 0;
            }
            if (lane == 0) {
                start[8] = 8;
                start2[0] = 8;
                counts[0] = 8;
                counts[1] = 8;
                counts[2] = 0;
            }
            return;
        } else {
            // NT in 5..8: 100% deterministic O(1)-rank SMEM bucket plan using atomicOr 64-bit bitmask
            smem.plan.s_first[t] = 64;
            if (t < 64) {
                smem.plan.s_mask[t][0] = 0u;
                smem.plan.s_mask[t][1] = 0u;
            }
            if (t == 0) smem.plan.s_err = 0;

            if (warp < NT) {
                const int32_t sel_eid = topk_256x8_warp_cg<FAST_MATH>(y + (size_t) warp * ldy, ids + (size_t) warp * 8,
                                                                       weights + (size_t) warp * 8, lane);
                if (lane < 8) smem.plan.s_ids[warp * 8 + lane] = sel_eid;
            }
            __syncthreads();

            constexpr int n = NT * 8;
            int32_t eid = -1;
            int32_t slot = -1;
            if (t < n) {
                eid = smem.plan.s_ids[t];
                slot = (eid >= 0 && eid < 256) ? res[eid] : -1;
                if (slot < 0) atomicExch(&smem.plan.s_err, 1);
                else atomicMin(&smem.plan.s_first[eid], t);
            }
            __syncthreads();
            if (smem.plan.s_err != 0) {
                if (t == 0) {
                    pl[0] = 0; pl[1] = 0; pl[2] = 0;
                    if (plan_err != nullptr) { *plan_err = 1; __threadfence_system(); }
                }
                return;
            }

            int32_t f = -1;
            if (t < n) {
                f = smem.plan.s_first[eid];
                atomicOr(&smem.plan.s_mask[f][t >> 5], 1u << (t & 31));
            }
            __syncthreads();

            int my_pack = 0;
            int pref = 0;
            if (t < 64) {
                const bool is_first = (t < n) && (f == t);
                const int cnt = is_first ? (__popc(smem.plan.s_mask[t][0]) + __popc(smem.plan.s_mask[t][1])) : 0;
                my_pack = is_first ? ((cnt << 16) | 1) : 0;
                pref = my_pack;
#pragma unroll
                for (int d = 1; d < 32; d <<= 1) {
                    const int up = __shfl_up_sync(0xffffffffu, pref, d);
                    if (lane >= d) pref += up;
                }
                if (t == 31) smem.plan.s_w0_tot = pref;
            }
            __syncthreads();

            if (t < 64) {
                if (warp == 1) pref += smem.plan.s_w0_tot;
                const int excl = pref - my_pack;
                if (t < n && f == t) {
                    const int grp_idx = excl & 0xffff;
                    const int ent_start = excl >> 16;
                    smem.plan.s_grp_start[t] = ent_start;
                    ptr[grp_idx] = (unsigned long long) (cache_base + (slot_off ? (size_t) slot_off[slot] : (size_t) slot * (size_t) blob));
                    start[grp_idx] = ent_start;
                }
                if (t == 63) {
                    const int n_grp = pref & 0xffff;
                    start[n_grp] = n;
                    start2[0] = n;
                    counts[0] = n_grp;
                    counts[1] = n;
                    counts[2] = 0;
                }
            }
            __syncthreads();

            if (t < n) {
                const uint32_t m0 = smem.plan.s_mask[f][0];
                const uint32_t m1 = smem.plan.s_mask[f][1];
                const int rank_in_grp = (t < 32) ? __popc(m0 & ((1u << lane) - 1u))
                                                 : (__popc(m0) + __popc(m1 & ((1u << lane) - 1u)));
                const int out_idx = smem.plan.s_grp_start[f] + rank_in_grp;
                dst[out_idx] = t;
                tok[out_idx] = t >> 3;
            }
        }
    }
#else
    (void) x_; (void) ldx; (void) w_; (void) y_; (void) ldy;
    (void) w_aux_; (void) y_aux_; (void) ldy_aux;
    (void) ids_; (void) weights_; (void) res_; (void) cache_base;
    (void) slot_off; (void) blob; (void) pl_; (void) capx; (void) plan_err; (void) ctr_;
#endif
}
#endif   // !__HIPCC__ for router_gemv_and_plan_256x8_kernel
#endif   // STRATA_Q4_OPT

template <int NT>
__global__ void __launch_bounds__(NT) resident_hits_plan_kernel(const int32_t* __restrict__ ids, int n, int k,
                                                                const int32_t* __restrict__ res, int n_expert,
                                                                const uint8_t* cache_base,
                                                                const unsigned long long* slot_off, long long blob,
                                                                int32_t* __restrict__ pl, long long capx) {
    constexpr int NW = NT / 32;
    __shared__ int32_t s_ids[NT];
    __shared__ int32_t s_excl[NT];
    __shared__ int32_t s_wsum[NW];
    const int tid = threadIdx.x;

    int32_t eid = -1;
    int32_t slot = -1;
    if (tid < n) {
        eid = ids[tid];
        slot = (eid >= 0 && eid < n_expert) ? res[eid] : -1;
        s_ids[tid] = slot >= 0 ? eid : -1;
    } else {
        s_ids[tid] = -1;
    }
    __syncthreads();

    int first_j = tid;
    int rank_in_group = 0;
    int count_same = 0;
    const bool hit = (tid < n && slot >= 0);
    if (hit) {
        for (int j = 0; j < n; ++j) {
            if (s_ids[j] == eid) {
                if (j < first_j) first_j = j;
                if (j < tid) ++rank_in_group;
                ++count_same;
            }
        }
    }
    const bool is_first = (hit && first_j == tid);
    const int my_cnt = is_first ? count_same : 0;
    const int my_pack = (my_cnt << 16) | (is_first ? 1 : 0);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    int pref = my_pack;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        const int up = __shfl_up_sync(0xffffffffu, pref, d);
        if (lane >= d) pref += up;
    }
    s_excl[tid] = pref - my_pack;
    if (lane == 31) s_wsum[warp] = pref;
    __syncthreads();

    int32_t* counts = pl;
    int32_t* start = pl + 4;
    int32_t* dst = start + capx + 1;
    int32_t* tok = dst + capx;
    const long long ptr_off = ((4 + (capx + 1) + 2 * capx) + 1) & ~1ll;
    unsigned long long* ptr = (unsigned long long*) (pl + ptr_off);
    int32_t* start2 = pl + ptr_off + 4 * capx;

    if (is_first) {
        int tot = s_excl[tid];
#pragma unroll
        for (int w = 0; w < NW; ++w) {
            if (w < warp) tot += s_wsum[w];
        }
        const int grp_idx = tot & 0xffff;
        const int ent_start = tot >> 16;
        ptr[grp_idx] = (unsigned long long) (cache_base + (slot_off ? (size_t) slot_off[slot] : (size_t) slot * (size_t) blob));
        start[grp_idx] = ent_start;
    }
    if (hit) {
        const int fj_warp = first_j >> 5;
        int fj_tot = s_excl[first_j];
#pragma unroll
        for (int w = 0; w < NW; ++w) {
            if (w < fj_warp) fj_tot += s_wsum[w];
        }
        const int out_idx = (fj_tot >> 16) + rank_in_group;
        dst[out_idx] = tid;
        tok[out_idx] = tid / k;
    }
    if (tid == 0) {
        int tot = 0;
#pragma unroll
        for (int w = 0; w < NW; ++w) tot += s_wsum[w];
        const int groups = tot & 0xffff;
        const int entries = tot >> 16;
        start[groups] = entries;
        start2[0] = entries;
        counts[0] = groups;
        counts[1] = entries;
        counts[2] = 0;
    }
}

template <int NT>
__global__ void __launch_bounds__(NT) route_tail_renorm_kernel(const int32_t* __restrict__ ids, float* __restrict__ w,
                                                               const int32_t* __restrict__ res, int n_tok, int k,
                                                               int n_expert, int tail_rank) {
    __shared__ int32_t s_ids[NT];
    __shared__ uint8_t s_skip[NT];
    const int tid = threadIdx.x;
    const int n = n_tok * k;

    int32_t eid = -1;
    if (tid < n) {
        eid = ids[tid];
        s_ids[tid] = eid;
    } else {
        s_ids[tid] = -1;
    }
    __syncthreads();

    uint8_t sk = 0;
    if (tid < n && eid >= 0 && eid < n_expert && res[eid] < 0) {
        int min_r = k;
        for (int j = 0; j < n; ++j) {
            if (s_ids[j] == eid) {
                const int rj = j % k;
                if (rj < min_r) min_r = rj;
            }
        }
        if (min_r >= tail_rank) sk = 1;
    }
    s_skip[tid] = sk;
    __syncthreads();

    if (tid < n_tok) {
        float orig_sum = 0.0f;
        float kept_sum = 0.0f;
        for (int r = 0; r < k; ++r) {
            const float wr = w[tid * k + r];
            orig_sum += wr;
            if (!s_skip[tid * k + r]) kept_sum += wr;
        }
        if (kept_sum > 0.0f && kept_sum < orig_sum) {
            const float scale = orig_sum / kept_sum;
            for (int r = 0; r < k; ++r) {
                w[tid * k + r] = s_skip[tid * k + r] ? 0.0f : (w[tid * k + r] * scale);
            }
        }
    }
}
// The same plan in one block of 128 threads (n <= 128): thread i owns entry i. Groups are the distinct experts in
// order of first occurrence; group g's entries are its occurrences in increasing i - exactly the loop above
// (S26: the one-thread loop took ~44 us per call on gfx1151, 48 per window).
__global__ void resident_plan_par_kernel(const int32_t* __restrict__ ids, int n, int k, const int32_t* __restrict__ res,
                                         int n_expert, const uint8_t* cache_base, const unsigned long long* slot_off,
                                         long long blob, int32_t* __restrict__ pl, long long capx, uint32_t* skip,
                                         uint32_t ring) {
    __shared__ int32_t s_id[128];
    __shared__ int s_first[128], s_size[128];
    __shared__ int s_bad;
    const int i = threadIdx.x;
    if (i == 0) s_bad = 0;
    __syncthreads();
    int32_t e = -1;
    if (i < n) {
        e = ids[i];
        s_id[i] = e;
        if (e < 0 || e >= n_expert || res[e] < 0) s_bad = 1;
    }
    __syncthreads();
    if (s_bad) { if (i == 0) *skip = 0; return; }
    int first = i, rank = 0, size = 0;
    if (i < n) {
        for (int j = 0; j < n; ++j) {
            const bool same = s_id[j] == e;
            if (same && j < first) first = j;
            if (same && j < i) ++rank;
            size += same;
        }
    }
    if (i < n) { s_first[i] = first; s_size[i] = size; }
    __syncthreads();
    int32_t* counts = pl;
    int32_t* start = pl + 4;
    int32_t* dst = start + capx + 1;
    int32_t* tok = dst + capx;
    const long long ptr_off = ((4 + (capx + 1) + 2 * capx) + 1) & ~1ll;
    unsigned long long* ptr = (unsigned long long*) (pl + ptr_off);
    int32_t* start2 = pl + ptr_off + 4 * capx;
    if (i < n) {
        // group of entry i = the number of first occurrences before `first`; its start = their sizes' sum
        int group = 0, gstart = 0;
        for (int j = 0; j < first; ++j)
            if (s_first[j] == j) { ++group; gstart += s_size[j]; }
        if (i == first) {
            const int32_t slot = res[e];
            ptr[group] = (unsigned long long) (cache_base + (slot_off ? (size_t) slot_off[slot] : (size_t) slot * (size_t) blob));
            start[group] = gstart;
        }
        dst[gstart + rank] = i;
        tok[gstart + rank] = i / k;
        if (i == 0) {
            int groups = 0;
            for (int j = 0; j < n; ++j) groups += s_first[j] == j;
            start[groups] = n;
            start2[0] = n;
            counts[0] = groups;
            counts[1] = n;
            counts[2] = 0;
        }
    }
    __threadfence();
    __syncthreads();
    if (i == 0) *skip = ring;
}
__global__ void wait_flag_ge_or_kernel(const volatile uint32_t* flag, uint32_t value, const volatile uint32_t* skip) {
    if (*skip == value) return;
    while (*flag < value) strata_spin_pause();
    __threadfence_system();
}
__global__ void copy_i32_unless_kernel(int32_t* __restrict__ dst, const volatile int32_t* src, int n,
                                       const uint32_t* skip, uint32_t value) {
    if (*skip == value) return;
    for (int i = threadIdx.x; i < n; i += blockDim.x) dst[i] = src[i];
}
__global__ void copy_or_zero_kernel(float4* __restrict__ dst, const volatile float4* src, long long n4,
                                    const uint32_t* skip, uint32_t value) {
    const bool zero = *skip == value;
    for (long long i = (long long) blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += (long long) gridDim.x * blockDim.x)
        dst[i] = zero ? make_float4(0.f, 0.f, 0.f, 0.f) : const_cast<const float4*>(src)[i];
}
__global__ void resident_plan_pcie_fallback_kernel(uint32_t* skip, uint32_t* dev_skip_host) {
    if (skip != nullptr) *skip = 0;
    if (dev_skip_host != nullptr) {
        *(volatile uint32_t*) dev_skip_host = 0u;
        __threadfence_system();
    }
}
template <int NT>
__global__ void __launch_bounds__(NT) resident_plan_pcie_kernel(
    const int32_t* __restrict__ ids, int n, int k, const int32_t* __restrict__ res, int n_expert,
    const uint8_t* cache_base, const unsigned long long* slot_off, long long blob,
    const unsigned long long* __restrict__ host_alias, int max_m,
    int32_t* __restrict__ pl, long long capx, long long dst2_off,
    uint32_t* skip, uint32_t ring, uint32_t* dev_skip_host) {
    constexpr int NW = NT / 32;
    __shared__ int32_t s_ids[NT];
    __shared__ int32_t s_hit_excl[NT];
    __shared__ int32_t s_miss_excl[NT];
    __shared__ int32_t s_hit_wsum[NW];
    __shared__ int32_t s_miss_wsum[NW];
    __shared__ int s_bad;
    const int tid = threadIdx.x;
    if (tid == 0) s_bad = 0;
    __syncthreads();

    int32_t eid = -1;
    int32_t slot = -1;
    unsigned long long alias = 0ull;
    bool is_hit = false;
    bool is_miss = false;
    if (tid < n) {
        eid = ids[tid];
        s_ids[tid] = eid;
        if (eid < 0 || eid >= n_expert) {
            atomicOr(&s_bad, 1);
        } else {
            slot = res[eid];
            if (slot >= 0) {
                is_hit = true;
            } else {
                alias = host_alias[eid];
                if (alias == 0ull) atomicOr(&s_bad, 1);
                else is_miss = true;
            }
        }
    } else {
        s_ids[tid] = -1;
    }
    __syncthreads();
    if (s_bad) {
        if (tid == 0) {
            if (skip != nullptr) *skip = 0;
            if (dev_skip_host != nullptr) {
                *(volatile uint32_t*) dev_skip_host = 0u;
                __threadfence_system();
            }
        }
        return;
    }

    int first_j = tid;
    int rank_in_group = 0;
    int count_same = 0;
    if (tid < n) {
        for (int j = 0; j < n; ++j) {
            if (s_ids[j] == eid) {
                if (j < first_j) first_j = j;
                if (j < tid) ++rank_in_group;
                ++count_same;
            }
        }
    }
    const bool is_first = (tid < n && first_j == tid);
    const int hit_pack = (is_first && is_hit) ? ((count_same << 16) | 1) : 0;
    const int miss_pack = (is_first && is_miss) ? ((count_same << 16) | 1) : 0;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    int hpref = hit_pack;
    int mpref = miss_pack;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        const int hup = __shfl_up_sync(0xffffffffu, hpref, d);
        const int mup = __shfl_up_sync(0xffffffffu, mpref, d);
        if (lane >= d) { hpref += hup; mpref += mup; }
    }
    s_hit_excl[tid] = hpref - hit_pack;
    s_miss_excl[tid] = mpref - miss_pack;
    if (lane == 31) {
        s_hit_wsum[warp] = hpref;
        s_miss_wsum[warp] = mpref;
    }
    __syncthreads();

    int hit_tot_all = 0;
    int miss_tot_all = 0;
#pragma unroll
    for (int w = 0; w < NW; ++w) {
        hit_tot_all += s_hit_wsum[w];
        miss_tot_all += s_miss_wsum[w];
    }
    const int hit_groups = hit_tot_all & 0xffff;
    const int hit_entries = hit_tot_all >> 16;
    const int miss_groups = miss_tot_all & 0xffff;
    if (miss_groups > max_m) {
        if (tid == 0) {
            if (skip != nullptr) *skip = 0;
            if (dev_skip_host != nullptr) {
                *(volatile uint32_t*) dev_skip_host = 0u;
                __threadfence_system();
            }
        }
        return;
    }

    int32_t* counts = pl;
    int32_t* start = pl + 4;
    int32_t* dst = start + capx + 1;
    int32_t* tok = dst + capx;
    const long long ptr_off = ((4 + (capx + 1) + 2 * capx) + 1) & ~1ll;
    auto* ptr = reinterpret_cast<unsigned long long*>(pl + ptr_off);
    auto* ptr2 = ptr + capx;
    int32_t* start2 = pl + ptr_off + 4 * capx;
    auto* dst2 = reinterpret_cast<unsigned long long*>(pl + dst2_off);

    if (is_first) {
        if (is_hit) {
            int tot = s_hit_excl[tid];
#pragma unroll
            for (int w = 0; w < NW; ++w) {
                if (w < warp) tot += s_hit_wsum[w];
            }
            const int grp_idx = tot & 0xffff;
            const int ent_start = tot >> 16;
            ptr[grp_idx] = (unsigned long long) (cache_base + (slot_off ? (size_t) slot_off[slot] : (size_t) slot * (size_t) blob));
            start[grp_idx] = ent_start;
        } else {
            int tot = s_miss_excl[tid];
#pragma unroll
            for (int w = 0; w < NW; ++w) {
                if (w < warp) tot += s_miss_wsum[w];
            }
            const int grp_idx = tot & 0xffff;
            const int ent_start = hit_entries + (tot >> 16);
            ptr2[grp_idx] = alias;
            start2[grp_idx] = ent_start;
            dst2[grp_idx] = 0ull;   // fixed placement: staging slot only, never a VRAM cache slot
        }
    }
    if (tid < n) {
        const int fj_warp = first_j >> 5;
        int fj_tot = is_hit ? s_hit_excl[first_j] : s_miss_excl[first_j];
#pragma unroll
        for (int w = 0; w < NW; ++w) {
            if (w < fj_warp) fj_tot += is_hit ? s_hit_wsum[w] : s_miss_wsum[w];
        }
        const int out_idx = (is_hit ? 0 : hit_entries) + (fj_tot >> 16) + rank_in_group;
        dst[out_idx] = tid;
        tok[out_idx] = tid / k;
    }
    if (tid == 0) {
        start[hit_groups] = hit_entries;
        start2[miss_groups] = n;
        counts[0] = hit_groups;
        counts[1] = n;
        counts[2] = miss_groups;
    }
    __threadfence();
    __syncthreads();
    if (tid == 0) {
        if (skip != nullptr) *skip = ring;
        if (dev_skip_host != nullptr) {
            *(volatile uint32_t*) dev_skip_host = 1u;
            __threadfence_system();
        }
    }
}
}  // namespace

#if defined(STRATA_Q4_OPT) && defined(__HIPCC__) && !defined(STRATA_HIP_GFX906)
// wave32 HIP cards that q4_opt_enabled() switches on (STRATA_RDNA23, the Strix Halo, STRATA_XTX_Q4, STRATA_Q4_ARCH), except the R9700, which has
// its own route_and_plan_256x8 below: the fused router / plan kernels run as on CUDA, plain launches (no PDL).  A wave64 device keeps the
// two-launch path.
static bool hip_wave32_route_plan() {
    if (strata::core::r9700_q4_active()) return false;
    if (!strata::core::q4_opt_enabled()) return false;
    int dev = 0, warp = 0;
    if (hipGetDevice(&dev) != hipSuccess) return false;
    if (hipDeviceGetAttribute(&warp, hipDeviceAttributeWarpSize, dev) != hipSuccess) return false;
    return warp == 32;
}
#endif
void resident_plan(const int32_t* ids, int n_entries, int k, const int32_t* res_layer, int n_expert,
                   const uint8_t* cache_base, const unsigned long long* slot_off, long long blob, int32_t* plan,
                   long long capx, uint32_t* skip, uint32_t ring, void* stream, uint32_t* plan_err,
                   bool allow_partial) {
#if !defined(__HIPCC__)
    const int fast_mode = resident_plan_fast_mode();
    // Preserve Q4 T=1 warp path contract on duplicate synthetic inputs in mode 1.
#if defined(STRATA_Q4_OPT)
    const bool legacy_t1 = fast_mode == 1 && !allow_partial && n_entries == k &&
                           n_entries <= 32 && route_and_plan_256x8_supported();
#else
    const bool legacy_t1 = false;
#endif
    if (fast_mode && !legacy_t1 && n_expert > 0 && n_expert <= 256 && n_entries >= 0 && n_entries <= 1280) {
        if (allow_partial)
            resident_plan_indexed_kernel<true><<<1, 256, 0, (cudaStream_t)stream>>>(ids, n_entries, k, res_layer, n_expert, cache_base, slot_off, blob, plan, capx, skip, ring, plan_err, fast_mode);
        else
            resident_plan_indexed_kernel<false><<<1, 256, 0, (cudaStream_t)stream>>>(ids, n_entries, k, res_layer, n_expert, cache_base, slot_off, blob, plan, capx, skip, ring, plan_err, fast_mode);
        check("resident_plan_indexed"); return;
    }
#endif
    if (allow_partial) {
        if (n_entries > kResidentPlanNarrow) {
            if (kResidentPlanMax > kResidentPlanNarrow && n_entries <= kResidentPlanMax)
                resident_plan_kernel<kResidentPlanMax, true><<<1, kResidentPlanMax, 0, (cudaStream_t) stream>>>(ids, n_entries, k, res_layer, n_expert, cache_base, slot_off,
                                                                  blob, plan, capx, skip, ring, plan_err);
            else {
                std::fprintf(stderr, "resident_plan: %d entries, at most %d\n", n_entries, kResidentPlanMax);
                std::exit(1);
            }
        } else {
            resident_plan_kernel<kResidentPlanNarrow, true><<<1, kResidentPlanNarrow, 0, (cudaStream_t) stream>>>(ids, n_entries, k, res_layer, n_expert, cache_base, slot_off,
                                                                  blob, plan, capx, skip, ring, plan_err);
        }
    } else {
#if defined(STRATA_Q4_OPT) && !defined(STRATA_HIP_GFX906)
#if defined(__HIPCC__)
        // wave32 HIP, as on CUDA, for the q4_lite shape only (k == 8): the kernel's n == k path takes one token's top-k as distinct, which
        // the 256 x 8 router guarantees; another shape keeps the general kernel
        if (n_entries <= 32 && k == 8 && hip_wave32_route_plan()) {
#else
        if (n_entries <= 32 && route_and_plan_256x8_supported()) {   // qwen4-opt: one warp, no shared memory, no barriers (sm_70+, q4_lite)
#endif
            resident_plan_warp_kernel<<<1, 32, 0, (cudaStream_t) stream>>>(
                ids, n_entries, k, res_layer, n_expert, cache_base, slot_off, blob, plan, capx, skip, ring, plan_err);
        } else
#endif
        if (n_entries > kResidentPlanNarrow) {
            if (kResidentPlanMax > kResidentPlanNarrow && n_entries <= kResidentPlanMax)
                resident_plan_kernel<kResidentPlanMax, false><<<1, kResidentPlanMax, 0, (cudaStream_t) stream>>>(ids, n_entries, k, res_layer, n_expert, cache_base, slot_off,
                                                                  blob, plan, capx, skip, ring, plan_err);
            else {
                std::fprintf(stderr, "resident_plan: %d entries, at most %d\n", n_entries, kResidentPlanMax);
                std::exit(1);
            }
        } else {
            resident_plan_kernel<kResidentPlanNarrow, false><<<1, kResidentPlanNarrow, 0, (cudaStream_t) stream>>>(ids, n_entries, k, res_layer, n_expert, cache_base, slot_off,
                                                                  blob, plan, capx, skip, ring, plan_err);
        }
    }
    check("resident_plan");
}
#if defined(STRATA_Q4_OPT) && !defined(__HIPCC__)
namespace {
constexpr int kMtpPickBlocks = 32;
constexpr int kMtpPickThreads = 256;
constexpr int kMtpPickCtas = 8;
constexpr int kMtpPickClusterThreads = 1024;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
#define STRATA_MTP_PICK_CLUSTER 1
#else
#define STRATA_MTP_PICK_CLUSTER 0
#endif

struct MtpPickScratch {
    unsigned counter;
    unsigned pad[3];
    float v[kMtpPickBlocks];
    int idx[kMtpPickBlocks];
    float sum[kMtpPickBlocks];
};
static_assert(sizeof(MtpPickScratch) <= sizeof(ArgRow), "MtpPickScratch must fit in argmax_rows_scratch_bytes(1)");

struct MtpPickTop4 {
    float v0, v1, v2, v3;
    int   i0, i1, i2, i3;
};
struct MtpPickTop4Scratch {
    MtpPickTop4 b[kMtpPickBlocks];
};
static_assert(kMtpPickBlocks == 32, "32-lane warp grid merge requires kMtpPickBlocks == 32");
static_assert(sizeof(MtpPickTop4Scratch) <= 64 * 48, "MtpPickTop4Scratch must fit in kMtpTop4ScratchBytes");

__device__ __forceinline__ MtpPickTop4 pick_top4_init(float ninf, int none) {
    return MtpPickTop4{ninf, ninf, ninf, ninf, none, none, none, none};
}

__device__ __forceinline__ void pick_top4_store_volatile(MtpPickTop4* dst, const MtpPickTop4& s) {
    volatile float* vf = reinterpret_cast<volatile float*>(dst);
    volatile int*   vi = reinterpret_cast<volatile int*>(dst) + 4;
    vf[0] = s.v0; vf[1] = s.v1; vf[2] = s.v2; vf[3] = s.v3;
    vi[0] = s.i0; vi[1] = s.i1; vi[2] = s.i2; vi[3] = s.i3;
}

__device__ __forceinline__ MtpPickTop4 pick_top4_load_volatile(const MtpPickTop4* src) {
    const volatile float* vf = reinterpret_cast<const volatile float*>(src);
    const volatile int*   vi = reinterpret_cast<const volatile int*>(src) + 4;
    return MtpPickTop4{vf[0], vf[1], vf[2], vf[3], vi[0], vi[1], vi[2], vi[3]};
}

__device__ __forceinline__ void pick_top4_insert(MtpPickTop4& a, float x, int idx, int none) {
    if (idx >= none) return;
    if (!(x > a.v3 || (x == a.v3 && idx < a.i3))) return;
    if (x > a.v0 || (x == a.v0 && idx < a.i0)) {
        a.v3 = a.v2; a.i3 = a.i2;
        a.v2 = a.v1; a.i2 = a.i1;
        a.v1 = a.v0; a.i1 = a.i0;
        a.v0 = x;    a.i0 = idx;
    } else if (x > a.v1 || (x == a.v1 && idx < a.i1)) {
        a.v3 = a.v2; a.i3 = a.i2;
        a.v2 = a.v1; a.i2 = a.i1;
        a.v1 = x;    a.i1 = idx;
    } else if (x > a.v2 || (x == a.v2 && idx < a.i2)) {
        a.v3 = a.v2; a.i3 = a.i2;
        a.v2 = x;    a.i2 = idx;
    } else {
        a.v3 = x;    a.i3 = idx;
    }
}

__device__ __forceinline__ void pick_top4_merge(MtpPickTop4& a, const MtpPickTop4& b, int none) {
    pick_top4_insert(a, b.v0, b.i0, none);
    pick_top4_insert(a, b.v1, b.i1, none);
    pick_top4_insert(a, b.v2, b.i2, none);
    pick_top4_insert(a, b.v3, b.i3, none);
}

__device__ __forceinline__ MtpPickTop4 pick_top4_shfl_down(const MtpPickTop4& a, int off) {
    MtpPickTop4 o;
    o.v0 = __shfl_down_sync(0xffffffffu, a.v0, off); o.i0 = __shfl_down_sync(0xffffffffu, a.i0, off);
    o.v1 = __shfl_down_sync(0xffffffffu, a.v1, off); o.i1 = __shfl_down_sync(0xffffffffu, a.i1, off);
    o.v2 = __shfl_down_sync(0xffffffffu, a.v2, off); o.i2 = __shfl_down_sync(0xffffffffu, a.i2, off);
    o.v3 = __shfl_down_sync(0xffffffffu, a.v3, off); o.i3 = __shfl_down_sync(0xffffffffu, a.i3, off);
    return o;
}

__device__ __forceinline__ void merge_pick(float& av, int& ai, float& as,
                                           float ov, int oi, float os, int none) {
    if (oi >= none) return;
    if (ai >= none) { av = ov; ai = oi; as = os; return; }
    if (ov > av) {
        as = as * __expf(av - ov) + os;
        av = ov;
        ai = oi;
    } else if (ov == av) {
        if (oi < ai) ai = oi;
        as += os;
    } else {
        as += os * __expf(ov - av);
    }
}

__device__ __forceinline__ void scan_elem(float x, int i, int n_vocab, float& bv, int& bi, float& bs) {
    if (x > bv) {
        bs = (bi < n_vocab ? bs * __expf(bv - x) : 0.0f) + 1.0f;
        bv = x;
        bi = i;
    } else if (bi < n_vocab) {
        if (x == bv) {
            if (i < bi) bi = i;
            bs += 1.0f;
        } else {
            bs += __expf(x - bv);
        }
    }
}

__device__ __forceinline__ void copy_r_and_publish(const float* __restrict__ R_src, int64_t R_stride,
                                                   const int32_t* __restrict__ row_dev, float* __restrict__ R_dst,
                                                   int n_vocab, const int32_t* __restrict__ dvocab,
                                                   int32_t* __restrict__ out_ids, float* __restrict__ out_probs,
                                                   int32_t* __restrict__ tok_dst, int32_t* __restrict__ m_out,
                                                   int j, float* __restrict__ m_prob,
                                                   int32_t raw_tok, float prob, int t, int nt,
                                                   int32_t* __restrict__ m_top4_tok = nullptr,
                                                   float* __restrict__ m_top4_prob = nullptr,
                                                   const MtpPickTop4* top4_res = nullptr,
                                                   float inv_sum = 0.0f) {
    if (R_src != nullptr && R_dst != nullptr && row_dev != nullptr && R_stride > 0) {
        const int row = *row_dev;
        const float* src_row = R_src + (size_t) row * (size_t) R_stride;
        if ((R_stride & 3) == 0 && (((uintptr_t) src_row | (uintptr_t) R_dst) & 15u) == 0) {
            const int64_t n4 = R_stride >> 2;
            const float4* s4 = reinterpret_cast<const float4*>(src_row);
            float4* d4 = reinterpret_cast<float4*>(R_dst);
            for (int64_t i = t; i < n4; i += nt) d4[i] = s4[i];
        } else {
            for (int64_t i = t; i < R_stride; i += nt) R_dst[i] = src_row[i];
        }
    }
    __syncthreads();
    if (t == 0) {
        const int32_t tok = (dvocab != nullptr && raw_tok >= 0) ? dvocab[raw_tok] : raw_tok;
        if (out_ids != nullptr) out_ids[0] = tok;
        if (out_probs != nullptr) out_probs[0] = prob;
        if (tok_dst != nullptr) *tok_dst = tok;
        if (m_prob != nullptr) ((volatile float*) m_prob)[j] = prob;
        if (m_top4_tok != nullptr && m_top4_prob != nullptr && top4_res != nullptr) {
            const float max_v = top4_res->v0;
            const int raw_i[4] = {top4_res->i0, top4_res->i1, top4_res->i2, top4_res->i3};
            const float raw_v[4] = {top4_res->v0, top4_res->v1, top4_res->v2, top4_res->v3};
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const bool ok_k = raw_i[k] >= 0 && raw_i[k] < n_vocab;
                const int32_t tk = ok_k ? (dvocab != nullptr ? dvocab[raw_i[k]] : raw_i[k]) : -1;
                const float pk = (ok_k && inv_sum > 0.0f) ? (__expf(raw_v[k] - max_v) * inv_sum) : 0.0f;
                ((volatile int32_t*) m_top4_tok)[k] = tk;
                ((volatile float*) m_top4_prob)[k] = pk;
            }
        }
        __threadfence_system();
        if (m_out != nullptr) ((volatile int32_t*) m_out)[j] = tok;
    }
}

__global__ void __launch_bounds__(kMtpPickClusterThreads)
mtp_greedy_select_prob_cluster_kernel(const float* __restrict__ logits, int n_vocab,
                                      const int32_t* __restrict__ dvocab,
                                      const float* __restrict__ R_src, int64_t R_stride,
                                      const int32_t* __restrict__ row_dev, float* __restrict__ R_dst,
                                      int32_t* __restrict__ out_ids, float* __restrict__ out_probs,
                                      int32_t* __restrict__ tok_dst, int32_t* __restrict__ m_out,
                                      int j, float* __restrict__ m_prob) {
#if STRATA_MTP_PICK_CLUSTER
    __shared__ float sv[32];
    __shared__ int si[32];
    __shared__ float ss[32];
    __shared__ float cv[kMtpPickCtas];
    __shared__ int ci[kMtpPickCtas];
    __shared__ float cs_s[kMtpPickCtas];
    unsigned rank;
    asm volatile("mov.u32 %0, %%cluster_ctarank;\n" : "=r"(rank));
    asm volatile("barrier.cluster.arrive.relaxed.aligned;\n" ::: "memory");
    float bv = __int_as_float(0xff800000);
    int bi = n_vocab;
    float bs = 0.0f;
    constexpr int S = kMtpPickCtas * kMtpPickClusterThreads;
    int v = (int) rank * kMtpPickClusterThreads + (int) threadIdx.x;
    const float ninf = __int_as_float(0xff800000);
    for (; v + 3 * S < n_vocab; v += 4 * S) {
        const float x0 = logits[v], x1 = logits[v + S], x2 = logits[v + 2 * S], x3 = logits[v + 3 * S];
        float m4 = x0;
        int i4 = v;
        if (x1 > m4) { m4 = x1; i4 = v + S; }
        if (x2 > m4) { m4 = x2; i4 = v + 2 * S; }
        if (x3 > m4) { m4 = x3; i4 = v + 3 * S; }
        if (m4 > ninf) {
            const float s4 = __expf(x0 - m4) + __expf(x1 - m4) + __expf(x2 - m4) + __expf(x3 - m4);
            merge_pick(bv, bi, bs, m4, i4, s4, n_vocab);
        } else {
            scan_elem(x0, v, n_vocab, bv, bi, bs);
            scan_elem(x1, v + S, n_vocab, bv, bi, bs);
            scan_elem(x2, v + 2 * S, n_vocab, bv, bi, bs);
            scan_elem(x3, v + 3 * S, n_vocab, bv, bi, bs);
        }
    }
    for (; v < n_vocab; v += S) scan_elem(logits[v], v, n_vocab, bv, bi, bs);
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_down_sync(0xffffffffu, bv, off);
        const int oi = __shfl_down_sync(0xffffffffu, bi, off);
        const float os = __shfl_down_sync(0xffffffffu, bs, off);
        merge_pick(bv, bi, bs, ov, oi, os, n_vocab);
    }
    const int warp = (int) (threadIdx.x >> 5), lane = (int) (threadIdx.x & 31);
    if (lane == 0) { sv[warp] = bv; si[warp] = bi; ss[warp] = bs; }
    __syncthreads();
    if (warp == 0) {
        bv = sv[lane]; bi = si[lane]; bs = ss[lane];
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_down_sync(0xffffffffu, bv, off);
            const int oi = __shfl_down_sync(0xffffffffu, bi, off);
            const float os = __shfl_down_sync(0xffffffffu, bs, off);
            merge_pick(bv, bi, bs, ov, oi, os, n_vocab);
        }
    }
    asm volatile("barrier.cluster.wait.acquire.aligned;\n" ::: "memory");
    if (threadIdx.x == 0) {
        uint64_t a;
        asm volatile("mapa.u64 %0, %1, %2;\n" : "=l"(a) : "l"((uint64_t) &cv[rank]), "r"(0u));
        *reinterpret_cast<float*>(a) = bv;
        asm volatile("mapa.u64 %0, %1, %2;\n" : "=l"(a) : "l"((uint64_t) &ci[rank]), "r"(0u));
        *reinterpret_cast<int*>(a) = bi;
        asm volatile("mapa.u64 %0, %1, %2;\n" : "=l"(a) : "l"((uint64_t) &cs_s[rank]), "r"(0u));
        *reinterpret_cast<float*>(a) = bs;
    }
    asm volatile("barrier.cluster.arrive.release.aligned;\n" ::: "memory");
    if (rank != 0) return;
    asm volatile("barrier.cluster.wait.acquire.aligned;\n" ::: "memory");
    if (warp == 0) {
        bv = lane < kMtpPickCtas ? cv[lane] : ninf;
        bi = lane < kMtpPickCtas ? ci[lane] : n_vocab;
        bs = lane < kMtpPickCtas ? cs_s[lane] : 0.0f;
        for (int off = 4; off > 0; off >>= 1) {
            const float ov = __shfl_down_sync(0xffffffffu, bv, off);
            const int oi = __shfl_down_sync(0xffffffffu, bi, off);
            const float os = __shfl_down_sync(0xffffffffu, bs, off);
            merge_pick(bv, bi, bs, ov, oi, os, n_vocab);
        }
        if (lane == 0) {
            si[0] = bi < n_vocab ? bi : 0;
            ss[0] = (bi < n_vocab && bs > 0.0f) ? (1.0f / bs) : 0.0f;
        }
    }
    __syncthreads();
    copy_r_and_publish(R_src, R_stride, row_dev, R_dst, n_vocab, dvocab, out_ids, out_probs, tok_dst,
                       m_out, j, m_prob, si[0], ss[0], (int) threadIdx.x, kMtpPickClusterThreads);
#else
    (void) logits; (void) n_vocab; (void) dvocab; (void) R_src; (void) R_stride; (void) row_dev;
    (void) R_dst; (void) out_ids; (void) out_probs; (void) tok_dst; (void) m_out; (void) j; (void) m_prob;
    __trap();
#endif
}

template <bool kTop4>
__global__ void mtp_greedy_select_prob_kernel(const float* __restrict__ logits, int n_vocab,
                                              const int32_t* __restrict__ dvocab,
                                              const float* __restrict__ R_src, int64_t R_stride,
                                              const int32_t* __restrict__ row_dev,
                                              float* __restrict__ R_dst,
                                              int32_t* __restrict__ out_ids, float* __restrict__ out_probs,
                                              int32_t* __restrict__ tok_dst, int32_t* __restrict__ m_out,
                                              int j, float* __restrict__ m_prob,
                                              MtpPickScratch* __restrict__ sc,
                                              int32_t* __restrict__ m_top4_tok, float* __restrict__ m_top4_prob,
                                              MtpPickTop4Scratch* __restrict__ t4sc) {
    const int b = (int) blockIdx.x;
    const int t = (int) threadIdx.x;
    const int tid = b * kMtpPickThreads + t;
    constexpr int kStride = kMtpPickBlocks * kMtpPickThreads;
    const float ninf = __int_as_float(0xff800000);
    float bv = ninf;
    int bi = n_vocab;
    float bs = 0.0f;
    MtpPickTop4 t4 = pick_top4_init(ninf, n_vocab);
    for (int i = tid; i < n_vocab; i += kStride) {
        const float x = logits[i];
        scan_elem(x, i, n_vocab, bv, bi, bs);
        if constexpr (kTop4) pick_top4_insert(t4, x, i, n_vocab);
    }
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_down_sync(0xffffffffu, bv, off);
        const int oi = __shfl_down_sync(0xffffffffu, bi, off);
        const float os = __shfl_down_sync(0xffffffffu, bs, off);
        merge_pick(bv, bi, bs, ov, oi, os, n_vocab);
        if constexpr (kTop4) {
            const MtpPickTop4 ot4 = pick_top4_shfl_down(t4, off);
            pick_top4_merge(t4, ot4, n_vocab);
        }
    }
    __shared__ float sv[8];
    __shared__ int si[8];
    __shared__ float ss[8];
    __shared__ MtpPickTop4 st4[kTop4 ? 8 : 1];
    const int warp = t >> 5, lane = t & 31;
    if (lane == 0) {
        sv[warp] = bv; si[warp] = bi; ss[warp] = bs;
        if constexpr (kTop4) st4[warp] = t4;
    }
    __syncthreads();
    if (warp == 0) {
        bv = lane < 8 ? sv[lane] : ninf;
        bi = lane < 8 ? si[lane] : n_vocab;
        bs = lane < 8 ? ss[lane] : 0.0f;
        if constexpr (kTop4) t4 = lane < 8 ? st4[lane] : pick_top4_init(ninf, n_vocab);
        for (int off = 4; off > 0; off >>= 1) {
            const float ov = __shfl_down_sync(0xffffffffu, bv, off);
            const int oi = __shfl_down_sync(0xffffffffu, bi, off);
            const float os = __shfl_down_sync(0xffffffffu, bs, off);
            merge_pick(bv, bi, bs, ov, oi, os, n_vocab);
            if constexpr (kTop4) {
                const MtpPickTop4 ot4 = pick_top4_shfl_down(t4, off);
                pick_top4_merge(t4, ot4, n_vocab);
            }
        }
    }
    __shared__ bool last;
    if (t == 0) {
        sc->v[b] = bv; sc->idx[b] = bi; sc->sum[b] = bs;
        if constexpr (kTop4) pick_top4_store_volatile(&t4sc->b[b], t4);
        __threadfence();
        last = atomicAdd(&sc->counter, 1u) == (unsigned) (kMtpPickBlocks - 1);
    }
    __syncthreads();
    if (!last) return;
    __threadfence();
    if (warp == 0) {
        bv = ((volatile const float*) sc->v)[lane];
        bi = ((volatile const int*) sc->idx)[lane];
        bs = ((volatile const float*) sc->sum)[lane];
        if constexpr (kTop4) t4 = pick_top4_load_volatile(&t4sc->b[lane]);
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_down_sync(0xffffffffu, bv, off);
            const int oi = __shfl_down_sync(0xffffffffu, bi, off);
            const float os = __shfl_down_sync(0xffffffffu, bs, off);
            merge_pick(bv, bi, bs, ov, oi, os, n_vocab);
            if constexpr (kTop4) {
                const MtpPickTop4 ot4 = pick_top4_shfl_down(t4, off);
                pick_top4_merge(t4, ot4, n_vocab);
            }
        }
        if (lane == 0) {
            sc->counter = 0;
            si[0] = bi < n_vocab ? bi : 0;
            ss[0] = (bi < n_vocab && bs > 0.0f) ? (1.0f / bs) : 0.0f;
            if constexpr (kTop4) st4[0] = t4;
        }
    }
    __syncthreads();
    copy_r_and_publish(R_src, R_stride, row_dev, R_dst, n_vocab, dvocab, out_ids, out_probs, tok_dst,
                       m_out, j, m_prob, si[0], ss[0], t, kMtpPickThreads,
                       kTop4 ? m_top4_tok : nullptr, kTop4 ? m_top4_prob : nullptr,
                       kTop4 ? &st4[0] : nullptr, ss[0]);
}

bool mtp_pick_cluster_ok(cudaStream_t stream, cudaLaunchConfig_t& cfg, cudaLaunchAttribute (&at)[1]) {
    static std::atomic<int> ok[64]{};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); return false; }
    at[0].id = cudaLaunchAttributeClusterDimension;
    at[0].val.clusterDim.x = kMtpPickCtas;
    at[0].val.clusterDim.y = 1;
    at[0].val.clusterDim.z = 1;
    cfg.gridDim = dim3(kMtpPickCtas, 1, 1);
    cfg.blockDim = dim3(kMtpPickClusterThreads, 1, 1);
    cfg.dynamicSmemBytes = 0;
    cfg.stream = stream;
    cfg.attrs = at;
    cfg.numAttrs = 1;
    int cur = ok[dev].load(std::memory_order_relaxed);
    if (cur == 0) {
        int major = 0, clusters = 0;
        cudaFuncAttributes fa{};
        const bool runs = cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                          strata::cc_major_of(major) >= 9 &&
                          cudaFuncGetAttributes(&fa, mtp_greedy_select_prob_cluster_kernel) == cudaSuccess &&
                          fa.ptxVersion >= 90 && fa.binaryVersion >= 90 &&
                          cudaOccupancyMaxActiveClusters(&clusters, mtp_greedy_select_prob_cluster_kernel, &cfg) ==
                              cudaSuccess &&
                          clusters >= 1;
        cudaGetLastError();
        cur = runs ? 1 : 2;
        ok[dev].store(cur, std::memory_order_relaxed);
    }
    return cur == 1;
}
}  // namespace

void mtp_greedy_select_prob(const float* logits, int n_vocab, const int32_t* dvocab,
                            const float* R_src, int64_t R_stride, const int32_t* row_dev,
                            float* R_dst, int32_t* out_ids, float* out_probs,
                            int32_t* tok_dst, int32_t* m_out, int j, float* m_prob,
                            void* scratch, void* stream,
                            int32_t* m_top4_tok, float* m_top4_prob, void* top4_scratch) {
    if (n_vocab <= 0 || logits == nullptr || scratch == nullptr) return;
    cudaStream_t s = (cudaStream_t) stream;
    const bool want_top4 = (m_top4_tok != nullptr && m_top4_prob != nullptr && top4_scratch != nullptr);
    cudaLaunchConfig_t cfg{};
    cudaLaunchAttribute at[1];
    if (!want_top4 && mtp_pick_cluster_ok(s, cfg, at)) {
        const cudaError_t e = cudaLaunchKernelEx(
            &cfg, mtp_greedy_select_prob_cluster_kernel, logits, n_vocab, dvocab, R_src, R_stride, row_dev,
            R_dst, out_ids, out_probs, tok_dst, m_out, j, m_prob);
        if (e != cudaSuccess) {
            std::fprintf(stderr, "mtp_greedy_select_prob cluster launch: %s\n", cudaGetErrorString(e));
            std::exit(1);
        }
        return;
    }
    if (want_top4) {
        mtp_greedy_select_prob_kernel<true><<<kMtpPickBlocks, kMtpPickThreads, 0, s>>>(
            logits, n_vocab, dvocab, R_src, R_stride, row_dev, R_dst, out_ids, out_probs,
            tok_dst, m_out, j, m_prob, (MtpPickScratch*) scratch,
            m_top4_tok, m_top4_prob, (MtpPickTop4Scratch*) top4_scratch);
    } else {
        mtp_greedy_select_prob_kernel<false><<<kMtpPickBlocks, kMtpPickThreads, 0, s>>>(
            logits, n_vocab, dvocab, R_src, R_stride, row_dev, R_dst, out_ids, out_probs,
            tok_dst, m_out, j, m_prob, (MtpPickScratch*) scratch,
            nullptr, nullptr, nullptr);
    }
    check("mtp_greedy_select_prob");
}

bool route_and_plan_256x8_supported() {
    if (!strata::core::q4_opt_enabled()) return false;
    int dev = 0, major = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return false;
    if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess) return false;
    return major >= 7;   // __match_any_sync: Volta and newer (Pascal and HIP keep the two-launch path)
}
// #8211 launches the fused router/plan kernels with the PDL attribute; a card outside the #8211 table (strata/core/nv8211.hpp: STRATA_NV8211=0, the
// architecture's off switch, an unmeasured sm_120 SKU) keeps the released plain launch (REVIEW-NV M4)
template <class Kern, class... Args>
static void launch_router_plan(Kern kernel, dim3 grid, dim3 block, cudaStream_t st, Args... args) {
    if (strata::nv8211_current()) launch_pdl(kernel, grid, block, 0, st, args...);
    else kernel<<<grid, block, 0, st>>>(args...);
}
void route_and_plan_256x8(const float* logits, int32_t* ids, float* weights, int n_tok,
                          const int32_t* res_layer, const uint8_t* cache_base,
                          const unsigned long long* slot_off, long long blob, int32_t* plan,
                          long long capx, void* stream, uint32_t* plan_err) {
    cudaStream_t st = (cudaStream_t) stream;
    const bool fast_math = strata::core::ar_router_exact_fused();
    auto dispatch_n = [&](auto fm_tag) {
        (void) fm_tag;
        constexpr bool FM = decltype(fm_tag)::value;
        if (n_tok == 1) {
            launch_router_plan(route_and_plan_256x8_t1_kernel<FM>, dim3(1), dim3(32), st,
                       logits, ids, weights, res_layer, cache_base, slot_off, blob, plan, capx, (volatile uint32_t*) plan_err);
        } else if (n_tok <= 4) {
            launch_router_plan(route_and_plan_256x8_m4_kernel<FM>, dim3(1), dim3(32, n_tok), st,
                       logits, ids, weights, n_tok, res_layer, cache_base, slot_off, blob, plan, capx, (volatile uint32_t*) plan_err);
        } else if (n_tok <= 8) {
            launch_router_plan(route_and_plan_256x8_m8_kernel<FM>, dim3(1), dim3(32, n_tok), st,
                       logits, ids, weights, n_tok, res_layer, cache_base, slot_off, blob, plan, capx, (volatile uint32_t*) plan_err);
#if STRATA_VERIFY_MAX_T >= 16
#if STRATA_VERIFY_MAX_T > 64
        } else if (n_tok > 64) {
            launch_router_plan(route_and_plan_256x8_w128_kernel<FM>, dim3(1), dim3(32, 16), st,
                       logits, ids, weights, n_tok, res_layer, cache_base, slot_off, blob, plan, capx, (volatile uint32_t*) plan_err);
#endif
        } else {
            launch_router_plan(route_and_plan_256x8_w64_kernel<FM>, dim3(1), dim3(32, 16), st,
                       logits, ids, weights, n_tok, res_layer, cache_base, slot_off, blob, plan, capx, (volatile uint32_t*) plan_err);
#endif
        }
    };
    if (fast_math) dispatch_n(std::true_type{});
    else dispatch_n(std::false_type{});
    check("route_and_plan_256x8");
}

static bool router_gemv_and_plan_256x8_arch_ok() {
    if (!strata::core::q4_opt_enabled()) return false;
    static std::atomic<int> per_dev[64]{};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        (void) cudaGetLastError();
        return false;
    }
    int cur = per_dev[dev].load(std::memory_order_acquire);
    if (cur == 0) {
        cudaStreamCaptureMode prev_mode = cudaStreamCaptureModeRelaxed;
        const bool swapped = (cudaThreadExchangeStreamCaptureMode(&prev_mode) == cudaSuccess);
        int major = 0;
        cudaFuncAttributes fa{};
        const bool ok =
            cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
            strata::cc_major_of(major) >= 7 &&
            cudaFuncGetAttributes(&fa, router_gemv_and_plan_256x8_kernel<1, 4, true>) == cudaSuccess &&
            fa.ptxVersion >= 70 && fa.binaryVersion >= 70;
        if (!ok) (void) cudaGetLastError();
        if (swapped) (void) cudaThreadExchangeStreamCaptureMode(&prev_mode);
        cur = ok ? 1 : -1;
        per_dev[dev].store(cur, std::memory_order_release);
    }
    return cur > 0;
}

bool router_gemv_and_plan_256x8_enabled() {
    const char* v = std::getenv("STRATA_ROUTER_FUSED");
    if (v == nullptr || v[0] == '\0' || std::atoi(v) == 0) return false;
    return router_gemv_and_plan_256x8_arch_ok();
}

bool router_gemv_and_plan_256x8(const float* x, int64_t ldx, const uint16_t* w, float* logits, int64_t ldy,
                                const uint16_t* w_aux, float* y_aux, int64_t ldy_aux,
                                int32_t* ids, float* weights, int n_tok, bool do_plan,
                                const int32_t* res_layer, const uint8_t* cache_base,
                                const unsigned long long* slot_off, long long blob, int32_t* plan,
                                long long capx, uint32_t* plan_err, uint32_t* ctr, void* stream) {
    if (!router_gemv_and_plan_256x8_enabled()) return false;
    if (!(n_tok == 1 || (n_tok >= 5 && n_tok <= 8))) return false;
    if (!x || !w || !logits || !ids || !weights || !ctr || !stream) return false;
    if (n_tok > 1 && ldy < 256) return false;
    if ((ldx & 1) != 0 || (reinterpret_cast<uintptr_t>(x) & 7u) != 0 || (reinterpret_cast<uintptr_t>(w) & 3u) != 0) return false;
    if (w_aux != nullptr && (y_aux == nullptr || (reinterpret_cast<uintptr_t>(w_aux) & 3u) != 0)) return false;
    if (do_plan && (!res_layer || !plan || capx < (long long) n_tok * 8)) return false;

    cudaStream_t st = (cudaStream_t) stream;
    const dim3 grid(w_aux != nullptr ? 65u : 64u);
    const dim3 block(256u);
    auto dispatch_t = [&](auto plan_tag, auto fm_tag) {
        (void) plan_tag;
        (void) fm_tag;
        constexpr bool P = decltype(plan_tag)::value;
        constexpr bool FM = decltype(fm_tag)::value;
        switch (n_tok) {
            case 1: launch_pdl(router_gemv_and_plan_256x8_kernel<1, 4, P, FM>, grid, block, 0, st,
                               x, ldx, w, logits, ldy, w_aux, y_aux, ldy_aux, ids, weights,
                               res_layer, cache_base, slot_off, blob, plan, capx, (volatile uint32_t*) plan_err, ctr); break;
            case 5: launch_pdl(router_gemv_and_plan_256x8_kernel<5, 4, P, FM>, grid, block, 0, st,
                               x, ldx, w, logits, ldy, w_aux, y_aux, ldy_aux, ids, weights,
                               res_layer, cache_base, slot_off, blob, plan, capx, (volatile uint32_t*) plan_err, ctr); break;
            case 6: launch_pdl(router_gemv_and_plan_256x8_kernel<6, 4, P, FM>, grid, block, 0, st,
                               x, ldx, w, logits, ldy, w_aux, y_aux, ldy_aux, ids, weights,
                               res_layer, cache_base, slot_off, blob, plan, capx, (volatile uint32_t*) plan_err, ctr); break;
            case 7: launch_pdl(router_gemv_and_plan_256x8_kernel<7, 4, P, FM>, grid, block, 0, st,
                               x, ldx, w, logits, ldy, w_aux, y_aux, ldy_aux, ids, weights,
                               res_layer, cache_base, slot_off, blob, plan, capx, (volatile uint32_t*) plan_err, ctr); break;
            default: launch_pdl(router_gemv_and_plan_256x8_kernel<8, 4, P, FM>, grid, block, 0, st,
                                x, ldx, w, logits, ldy, w_aux, y_aux, ldy_aux, ids, weights,
                                res_layer, cache_base, slot_off, blob, plan, capx, (volatile uint32_t*) plan_err, ctr); break;
        }
    };
    if (do_plan) {
        if (strata::core::ar_router_use_fast_math(true, strata::core::ar_router_exact_mode())) {
            dispatch_t(std::true_type{}, std::true_type{});
        } else {
            dispatch_t(std::true_type{}, std::false_type{});
        }
    } else {
        dispatch_t(std::false_type{}, std::true_type{});
    }
    check("router_gemv_and_plan_256x8");
    return true;
}
#elif defined(STRATA_Q4_OPT)   // HIP: fused route_and_plan_256x8 on the R9700 (t1 + w64 LPT / vsort) and on the other wave32 cards
                                // q4_opt_enabled() switches on (t1 / m4 / m8 / w64, as on CUDA); the router_gemv kernels are CUDA-only
void mtp_greedy_select_prob(const float*, int, const int32_t*, const float*, int64_t, const int32_t*,
                            float*, int32_t*, float*, int32_t*, int32_t*, int, float*, void*, void*,
                            int32_t*, float*, void*) {}
bool route_and_plan_256x8_supported() {
#if !defined(STRATA_HIP_GFX906) && (STRATA_VERIFY_MAX_T >= 16)
    if (strata::core::r9700_q4_active()) return strata::core::r9700_q4_env_sub("STRATA_R9700_Q4_ROUTE_PLAN", true);
#endif
#if !defined(STRATA_HIP_GFX906)
    return hip_wave32_route_plan();
#else
    return false;
#endif
}
void route_and_plan_256x8(const float* logits, int32_t* ids, float* weights, int n_tok,
                          const int32_t* res_layer, const uint8_t* cache_base,
                          const unsigned long long* slot_off, long long blob, int32_t* plan,
                          long long capx, void* stream, uint32_t* plan_err) {
#if !defined(STRATA_HIP_GFX906) && (STRATA_VERIFY_MAX_T >= 16)
  if (strata::core::r9700_q4_active()) {
    cudaStream_t st = (cudaStream_t) stream;
    if (n_tok == 1) {
        route_and_plan_256x8_t1_kernel<false><<<dim3(1), dim3(32), 0, st>>>(
            logits, ids, weights, res_layer, cache_base, slot_off, blob, plan, capx, (volatile uint32_t*) plan_err);
    } else {
        static const int vsort_mode = strata::core::r9700_q4_env_int("STRATA_R9700_Q4_MOE_VSORT", 2);
        if (vsort_mode > 0 && n_tok <= 64) {
            route_and_plan_256x8_vsort_r97_kernel<<<dim3(1), dim3(32, 16), 0, st>>>(
                logits, ids, weights, n_tok, res_layer, cache_base, slot_off, blob, plan, capx, (volatile uint32_t*) plan_err, vsort_mode);
        } else if (n_tok <= 64) {
            route_and_plan_256x8_w64_kernel<false><<<dim3(1), dim3(32, 16), 0, st>>>(
                logits, ids, weights, n_tok, res_layer, cache_base, slot_off, blob, plan, capx, (volatile uint32_t*) plan_err);
        }
    }
    check("route_and_plan_256x8");
    return;
  }
#endif
#if !defined(STRATA_HIP_GFX906)
    cudaStream_t st = (cudaStream_t) stream;
    volatile uint32_t* err = (volatile uint32_t*) plan_err;
    if (n_tok == 1) {
        route_and_plan_256x8_t1_kernel<false><<<1, 32, 0, st>>>(logits, ids, weights, res_layer, cache_base, slot_off, blob, plan, capx, err);
    } else if (n_tok <= 4) {
        route_and_plan_256x8_m4_kernel<false><<<1, dim3(32, n_tok), 0, st>>>(logits, ids, weights, n_tok, res_layer, cache_base, slot_off, blob,
                                                                              plan, capx, err);
    } else if (n_tok <= 8) {
        route_and_plan_256x8_m8_kernel<false><<<1, dim3(32, n_tok), 0, st>>>(logits, ids, weights, n_tok, res_layer, cache_base, slot_off, blob,
                                                                              plan, capx, err);
#if STRATA_VERIFY_MAX_T >= 16
    } else if (n_tok <= 64) {
        route_and_plan_256x8_w64_kernel<false><<<1, dim3(32, 16), 0, st>>>(logits, ids, weights, n_tok, res_layer, cache_base, slot_off, blob,
                                                                            plan, capx, err);
#endif
    }
    check("route_and_plan_256x8");
#else
    (void)logits; (void)ids; (void)weights; (void)n_tok; (void)res_layer; (void)cache_base;
    (void)slot_off; (void)blob; (void)plan; (void)capx; (void)stream; (void)plan_err;
#endif
}
bool router_gemv_and_plan_256x8_enabled() { return false; }
bool router_gemv_and_plan_256x8(const float*, int64_t, const uint16_t*, float*, int64_t, const uint16_t*, float*, int64_t,
                                int32_t*, float*, int, bool, const int32_t*, const uint8_t*, const unsigned long long*,
                                long long, int32_t*, long long, uint32_t*, uint32_t*, void*) { return false; }
#endif
void resident_hits_plan(const int32_t* ids, int n_entries, int k, const int32_t* res_layer, int n_expert,
                        const uint8_t* cache_base, const unsigned long long* slot_off, long long blob, int32_t* plan,
                        long long capx, void* stream) {
#if !defined(__HIPCC__)
    const int fast_mode = resident_plan_fast_mode();
    if (fast_mode && n_expert > 0 && n_expert <= 256 && n_entries >= 0 && n_entries <= 1280) {
        resident_plan_indexed_kernel<true><<<1, 256, 0, (cudaStream_t)stream>>>(ids, n_entries, k, res_layer, n_expert, cache_base, slot_off, blob, plan, capx, nullptr, 0, nullptr, fast_mode);
        check("resident_hits_plan_indexed"); return;
    }
#endif
    if (n_entries > kResidentPlanNarrow) {
        if (kResidentPlanMax > kResidentPlanNarrow && n_entries <= kResidentPlanMax)
            resident_hits_plan_kernel<kResidentPlanMax><<<1, kResidentPlanMax, 0, (cudaStream_t) stream>>>(
                ids, n_entries, k, res_layer, n_expert, cache_base, slot_off, blob, plan, capx);
        else {
            std::fprintf(stderr, "resident_hits_plan: %d entries, at most %d\n", n_entries, kResidentPlanMax);
            std::exit(1);
        }
    } else {
        resident_hits_plan_kernel<kResidentPlanNarrow><<<1, kResidentPlanNarrow, 0, (cudaStream_t) stream>>>(
            ids, n_entries, k, res_layer, n_expert, cache_base, slot_off, blob, plan, capx);
    }
    check("resident_hits_plan");
}
void resident_plan_pcie(const int32_t* ids, int n_entries, int k, const int32_t* res_layer, int n_expert,
                        const uint8_t* cache_base, const unsigned long long* slot_off, long long blob,
                        const unsigned long long* host_alias_layer, int max_m, int32_t* plan, long long capx,
                        long long dst2_off, uint32_t* skip, uint32_t ring, uint32_t* dev_skip_host, void* stream) {
    cudaStream_t st = (cudaStream_t) stream;
    if (n_expert <= 0 || n_entries < 0 || n_entries > kResidentPlanMax || n_entries > capx || k <= 0 || max_m < 0 ||
        res_layer == nullptr || host_alias_layer == nullptr || plan == nullptr) {
        resident_plan_pcie_fallback_kernel<<<1, 1, 0, st>>>(skip, dev_skip_host);
        check("resident_plan_pcie_fallback");
        return;
    }
    if (n_entries > kResidentPlanNarrow) {
        resident_plan_pcie_kernel<kResidentPlanMax><<<1, kResidentPlanMax, 0, st>>>(
            ids, n_entries, k, res_layer, n_expert, cache_base, slot_off, blob, host_alias_layer, max_m,
            plan, capx, dst2_off, skip, ring, dev_skip_host);
    } else {
        resident_plan_pcie_kernel<kResidentPlanNarrow><<<1, kResidentPlanNarrow, 0, st>>>(
            ids, n_entries, k, res_layer, n_expert, cache_base, slot_off, blob, host_alias_layer, max_m,
            plan, capx, dst2_off, skip, ring, dev_skip_host);
    }
    check("resident_plan_pcie");
}
void route_tail_renorm(const int32_t* ids, float* weights, const int32_t* res_layer, int n_tok, int k, int n_expert,
                       int tail_rank, void* stream) {
    const int n_entries = n_tok * k;
    if (tail_rank <= 0 || n_entries <= 0) return;
    if (n_entries > kResidentPlanNarrow) {
        if (kResidentPlanMax > kResidentPlanNarrow && n_entries <= kResidentPlanMax)
            route_tail_renorm_kernel<kResidentPlanMax><<<1, kResidentPlanMax, 0, (cudaStream_t) stream>>>(
                ids, weights, res_layer, n_tok, k, n_expert, tail_rank);
        else {
            std::fprintf(stderr, "route_tail_renorm: %d entries, at most %d\n", n_entries, kResidentPlanMax);
            std::exit(1);
        }
    } else {
        route_tail_renorm_kernel<kResidentPlanNarrow><<<1, kResidentPlanNarrow, 0, (cudaStream_t) stream>>>(
            ids, weights, res_layer, n_tok, k, n_expert, tail_rank);
    }
    check("route_tail_renorm");
}
void wait_flag_ge_or(const uint32_t* flag, uint32_t value, const uint32_t* skip, void* stream) {
    wait_flag_ge_or_kernel<<<1, 1, 0, (cudaStream_t) stream>>>(flag, value, skip);
    check("wait_flag_ge_or");
}
void copy_i32_from_mapped_unless(int32_t* dst, const int32_t* src, long long n, const uint32_t* skip, uint32_t value,
                                 void* stream) {
    if (n <= 0) return;
    copy_i32_unless_kernel<<<1, 128, 0, (cudaStream_t) stream>>>(dst, (const volatile int32_t*) src, (int) n, skip, value);
    check("copy_i32_from_mapped_unless");
}
void copy_or_zero_from_mapped(float* dst, const float* src, long long n, const uint32_t* skip, uint32_t value,
                              void* stream) {
    if (n <= 0) return;
    const long long n4 = n / 4;
    const int blocks = (int) ((n4 + 255) / 256 < 64 ? (n4 + 255) / 256 : 64);
    copy_or_zero_kernel<<<blocks, 256, 0, (cudaStream_t) stream>>>((float4*) dst, (const volatile float4*) src, n4, skip,
                                                                    value);
    check("copy_or_zero_from_mapped");
}

namespace {
__global__ void wait_copy_i32_kernel(const volatile uint32_t* flag, uint32_t value, int32_t* __restrict__ dst,
                                     const volatile int32_t* src, int n) {
    if (threadIdx.x == 0) {
        while (*flag < value) strata_spin_pause();
        __threadfence_system();
    }
    __syncthreads();
    for (int i = threadIdx.x; i < n; i += blockDim.x) dst[i] = src[i];
}
}  // namespace
void wait_copy_i32_from_mapped(const uint32_t* flag, uint32_t value, int32_t* dst, const int32_t* src, int64_t n,
                               void* stream) {
    wait_copy_i32_kernel<<<1, 128, 0, (cudaStream_t) stream>>>(flag, value, dst, src, (int) n);
    check("wait_copy_i32_from_mapped");
}

void wait_flag_ge(const uint32_t* flag, uint32_t value, void* stream) {
    wait_flag_ge_kernel<<<1, 1, 0, (cudaStream_t) stream>>>(flag, value);
    check("wait_flag_ge");
}

namespace {
constexpr unsigned kL2PfChunk = 16384;   // bytes one bulk prefetch covers
// BW-5: one thread per 16 KiB chunk (strided); the hint is asynchronous, so the kernel itself ends in a few microseconds
// while the L2 fills.  Nothing is read into registers and nothing is written.
__global__ void l2_prefetch_kernel(const L2PrefetchSet s, unsigned total_chunks) {
#if !defined(__HIPCC__)
    for (unsigned c = blockIdx.x * blockDim.x + threadIdx.x; c < total_chunks; c += gridDim.x * blockDim.x) {
        int r = 0;
        while (r + 1 < s.n && s.first_chunk[r + 1] <= c) ++r;
        const unsigned long long off = (unsigned long long) (c - s.first_chunk[r]) * kL2PfChunk;
        const unsigned long long len = (s.bytes[r] - off) < kL2PfChunk ? (s.bytes[r] - off) : kL2PfChunk;
        const unsigned long long a = s.ptr[r] + off;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
        asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(a), "r"((unsigned) len) : "memory");
#else
        for (unsigned long long o = 0; o < len; o += 128) asm volatile("prefetch.global.L2 [%0];" ::"l"(a + o));
#endif
    }
#else
    (void) s; (void) total_chunks;
#endif
}
}  // namespace

void l2_prefetch_ranges(const L2PrefetchSet& set, void* stream) {
    if (set.n <= 0) return;
    L2PrefetchSet s = set;
    unsigned total = 0;
    for (int i = 0; i < s.n; ++i) {
        s.first_chunk[i] = total;
        total += (unsigned) ((s.bytes[i] + kL2PfChunk - 1) / kL2PfChunk);
    }
    s.first_chunk[s.n] = total;
    if (total == 0) return;
    static const int blocks_env = [] { const char* e = std::getenv("STRATA_L2_PF_BLOCKS"); return e != nullptr ? std::atoi(e) : 8; }();
    const unsigned blocks = (unsigned) std::max(1, std::min(blocks_env, 64));
    l2_prefetch_kernel<<<blocks, 128, 0, (cudaStream_t) stream>>>(s, total);
    check("l2_prefetch_ranges");
}

#if defined(STRATA_Q4_LITE) && defined(STRATA_Q4_SM120_FILL)
namespace {
__global__ void l2_loader_kernel(const unsigned long long* list, const int32_t* start, int phases, const int* counter_) {
#if !defined(__HIPCC__)
    const volatile int* counter = counter_;
    __shared__ int go;
    const int me = (int) blockIdx.x + (int) gridDim.x * threadIdx.x, all = (int) (gridDim.x * blockDim.x);
    const int base = threadIdx.x == 0 ? *counter : 0;
    for (int p = 0; p < phases; ++p) {
        if (threadIdx.x == 0) {
            const long long t0 = clock64();
            go = 1;
            while (*counter - base < p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
                __nanosleep(250);
#endif
                if (clock64() - t0 > 12000000ll) { go = 0; break; }   // about 4 ms
            }
        }
        __syncthreads();
        if (go == 0) return;
        for (int c = start[p] + me; c < start[p + 1]; c += all) {
            const unsigned long long a = list[c] & 0xffffffffffffull;
            const unsigned len = (unsigned) (list[c] >> 48) << 4;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
            asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(a), "r"(len) : "memory");
#else
            for (unsigned o = 0; o < len; o += 128) asm volatile("prefetch.global.L2 [%0];" ::"l"(a + o));
#endif
        }
        __syncthreads();
    }
#else
    (void) list; (void) start; (void) phases; (void) counter_;
#endif
}
}  // namespace
void l2_loader(const unsigned long long* list, const int32_t* start, int phases, const int* counter, int blocks, void* stream) {
    l2_loader_kernel<<<(unsigned) std::max(1, blocks), 128, 0, (cudaStream_t) stream>>>(list, start, phases, counter);
    check("l2_loader");
}
#endif

void wait_flag_ge_stamped(const uint32_t* flag, uint32_t value, unsigned long long* t_in, unsigned long long* t_out,
                          void* stream) {
    wait_flag_ge_stamped_kernel<<<1, 1, 0, (cudaStream_t) stream>>>(flag, value, t_in, t_out);
    check("wait_flag_ge_stamped");
}

void embedding_gather_dev(const uint8_t* codes, const float* scales, const float* offsets, const int32_t* tokens,
                          int n_tok, int64_t n, int code_bits, int code_bias, int group_elems, uint64_t row_codes,
                          uint64_t row_groups, float* out, void* stream) {
    embedding_gather_dev_kernel<<<dim3((unsigned) ((n + 255) / 256), (unsigned) n_tok), 256, 0,
                                  (cudaStream_t) stream>>>(codes, scales, offsets, tokens, n, code_bits, code_bias,
                                                           group_elems, row_codes, row_groups, out);
    check("embedding_gather_dev");
}

void broadcast_streams(const float* x, float* R, int64_t n_embd, int hc, int n_tok, void* stream) {
    broadcast_streams_kernel<<<dim3((unsigned) ((n_embd * hc + 255) / 256), (unsigned) n_tok), 256, 0,
                               (cudaStream_t) stream>>>(x, R, n_embd, hc);
    check("broadcast_streams");
}

void hc_mean_streams(const float* R, float* out, int64_t n_embd, int hc, void* stream) {
    hc_mean_streams_kernel<<<(unsigned) ((n_embd + 255) / 256), 256, 0, (cudaStream_t) stream>>>(R, out, n_embd, hc);
    check("hc_mean_streams");
}

void route_marginal_stats(const int32_t* ids, int n, int k, unsigned long long* acc, void* stream) {
    route_marginal_stats_kernel<<<1, 32, 0, (cudaStream_t) stream>>>(ids, n, k, acc);
    check("route_marginal_stats");
}

void copy_indexed(float* dst, const float* src, int64_t stride, const int32_t* index, int64_t n, void* stream) {
    const unsigned blocks = (unsigned) ((n + 255) / 256 < 64 ? (n + 255) / 256 : 64);
    copy_indexed_kernel<<<blocks, 256, 0, (cudaStream_t) stream>>>(dst, src, stride, index, n);
    check("copy_indexed");
}

// a GPU timestamp (ns, %globaltimer) into buf[i] - the verify window's stage profiler.  Pdl: launched inside a PDL
// stretch, the stamp lets the next kernel launch at once and takes its time when the one before it has finished.
namespace {
template <bool Pdl>
__global__ void gpu_stamp_kernel(unsigned long long* buf, int i) {
    if constexpr (Pdl) {
        pdl_trigger();
        pdl_wait();
    }
    unsigned long long t;
#if defined(STRATA_HIP_GFX906)
    t = wall_clock64() * 40ull;   // gfx906: the wall clock runs at 25 MHz (hipDeviceAttributeWallClockRate) -> ns
#elif defined(__HIPCC__)
    t = wall_clock64() * 10ull;   // gfx10.3 / gfx11 / gfx12: a constant 100 MHz counter, in ns
#else
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
#endif
    buf[i] = t;
}
}  // namespace
namespace {
__global__ void noop_kernel() {}
}  // namespace
void gpu_noop(void* stream) { noop_kernel<<<1, 32, 0, (cudaStream_t) stream>>>(); }
void gpu_stamp(unsigned long long* buf, int i, void* stream) {
    if (pdl_scope()) launch_pdl(gpu_stamp_kernel<true>, dim3(1), dim3(1), 0, (cudaStream_t) stream, buf, i);
    else gpu_stamp_kernel<false><<<1, 1, 0, (cudaStream_t) stream>>>(buf, i);
}

namespace {
__global__ void copy_rows_strided_kernel(float4* __restrict__ dst, const float4* __restrict__ src, long long rows,
                                         int w4, int src_w4) {
    const long long total = rows * w4;
    for (long long i = (long long) blockIdx.x * blockDim.x + threadIdx.x; i < total;
         i += (long long) gridDim.x * blockDim.x) {
        const long long r = i / w4, c = i - r * w4;
        dst[i] = src[r * src_w4 + c];
    }
}
}  // namespace
void copy_rows_strided(float* dst, const float* src, int64_t rows, int64_t w, int64_t src_w, void* stream) {
    if (rows <= 0 || w <= 0) return;
    if ((w & 3) || (src_w & 3) || src_w < w || ((uintptr_t) dst & 15) || ((uintptr_t) src & 15)) {
        std::fprintf(stderr, "copy_rows_strided: widths must be multiples of 4 floats (src_w >= w), pointers 16-byte "
                             "aligned\n");
        std::exit(1);
    }
    const long long total = (long long) rows * (w / 4);
    const unsigned blocks = (unsigned) ((total + 255) / 256 < 256 ? (total + 255) / 256 : 256);
    copy_rows_strided_kernel<<<blocks, 256, 0, (cudaStream_t) stream>>>((float4*) dst, (const float4*) src, rows,
                                                                         (int) (w / 4), (int) (src_w / 4));
    check("copy_rows_strided");
}

// ---- programmatic dependent launch (pdl.hpp)
bool& pdl_scope() {
    static thread_local bool on = false;
    return on;
}

bool pdl_supported() {
#if defined(__HIPCC__) || !defined(CUDART_VERSION) || CUDART_VERSION < 12030
    return false;   // HIP; or a CUDA runtime without the capture-dependency query pdl_launch_ok needs
#else
    // per device (a layer split runs on several): 1 = runs, 2 = does not.  sm_90+ (the card's, or STRATA_EMULATE_CC's),
    // and code built for it: on a build with only older code the driver JIT-compiles PTX without griddepcontrol.
    static std::atomic<int> state[64];
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); return false; }
    int s = state[dev].load(std::memory_order_relaxed);
    if (s == 0) {
        // STRATA_DF_PDL: 1 / 2 = on for every window graph, 0 = off; unset = on for a compute capability 12.0 card (STRATA_SM120_PERF=0 turns
        // that off), where the verifier asks for it for the all-resident graph only (BW-MEASURE, E21: +0.3..+0.5% decode there, bit-identical;
        // -1.6% .. -4.5% in the doorbell graph of a partly resident cache)
        static const int env_mode = [] { const char* v = std::getenv("STRATA_DF_PDL"); return v == nullptr ? -1 : (std::atoi(v) != 0 ? 1 : 0); }();
        int major = 0, minor = 0;
        cudaFuncAttributes fa{};
        const bool on_attr = cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                             cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess;
        const bool env_on = env_mode == 1 || (env_mode < 0 && on_attr && strata::sm12x_default(major, minor, strata::kGb10DfPdl));
        const bool on = env_on && on_attr &&
                        strata::cc_major_of(major) >= 9 &&
                        cudaFuncGetAttributes(&fa, gpu_stamp_kernel<true>) == cudaSuccess && fa.ptxVersion >= 90 &&
                        fa.binaryVersion >= 90;
        cudaGetLastError();
        s = on ? 1 : 2;
        state[dev].store(s, std::memory_order_relaxed);
    }
    return s == 1;
#endif
}

#if !defined(__HIPCC__)
bool pdl_launch_ok(const void* kernel, cudaStream_t stream) {
#if !defined(CUDART_VERSION) || CUDART_VERSION < 12030
    (void) kernel; (void) stream;
    return false;
#else
    // the kernel's own code is sm_90+ (each kernel checked once per device: its PTX, or a JIT from older PTX, decides)
    {
        static std::mutex mu;
        static std::vector<std::pair<std::pair<const void*, int>, bool>> seen;
        int dev = 0;
        if (cudaGetDevice(&dev) != cudaSuccess) { cudaGetLastError(); return false; }
        std::lock_guard<std::mutex> lock(mu);
        bool found = false, ok = false;
        for (const auto& e : seen)
            if (e.first.first == kernel && e.first.second == dev) { found = true; ok = e.second; break; }
        if (!found) {
            cudaFuncAttributes fa{};
            ok = cudaFuncGetAttributes(&fa, kernel) == cudaSuccess && fa.ptxVersion >= 90 && fa.binaryVersion >= 90;
            cudaGetLastError();
            seen.push_back({{kernel, dev}, ok});
        }
        if (!ok) return false;
    }
    // every node the next captured node will depend on is a kernel (CUDA allows a programmatic edge only between two
    // kernel nodes): never after a memcpy, memset, host or event node.  A join of branches gives several kernels, a
    // programmatic edge from each; STRATA_DF_PDL=2 allows a single predecessor only.
    static const int mode = [] { const char* v = std::getenv("STRATA_DF_PDL"); return v ? std::atoi(v) : 1; }();
    cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
    const cudaGraphNode_t* deps = nullptr;
    const cudaGraphEdgeData* edges = nullptr;
    size_t n = 0;
#if CUDART_VERSION >= 13000
    const cudaError_t e = cudaStreamGetCaptureInfo(stream, &status, nullptr, nullptr, &deps, &edges, &n);
#else
    const cudaError_t e = cudaStreamGetCaptureInfo_v3(stream, &status, nullptr, nullptr, &deps, &edges, &n);
#endif
    if (e != cudaSuccess) { cudaGetLastError(); return false; }
    if (status != cudaStreamCaptureStatusActive || n == 0 || deps == nullptr) return false;
    if (mode == 2 && n != 1) return false;
    for (size_t i = 0; i < n; ++i) {
        if (edges != nullptr && (edges[i].type != cudaGraphDependencyTypeDefault || edges[i].from_port != 0 ||
                                 edges[i].to_port != 0))
            return false;
        cudaGraphNodeType type;
        if (cudaGraphNodeGetType(deps[i], &type) != cudaSuccess) { cudaGetLastError(); return false; }
        if (type != cudaGraphNodeTypeKernel) return false;
    }
    return true;
#endif
}
#endif


#if defined(__HIPCC__) && !defined(STRATA_HIP_GFX906)
namespace {

struct GdnCoopScratchR97 {
    float*    ab_part = nullptr;   // 64 * 32 * 16 floats = 128 KB
    float*    sq_half = nullptr;   // 32 * 32 * 2  floats =   8 KB
    uint32_t* bar     = nullptr;   // 64 uint32s (4 cache lines)
};
GdnCoopScratchR97 g_gdn_coop_scr[64]{};

void gdn_coop_ensure_scratch(int dev) {
    if (dev < 0 || dev >= 64) return;
    auto& s = g_gdn_coop_scr[dev];
    if (s.ab_part != nullptr) return;
    if (cudaMalloc(&s.ab_part, (size_t) 64 * 32 * 16 * sizeof(float)) != cudaSuccess) { s.ab_part = nullptr; return; }
    if (cudaMalloc(&s.sq_half, (size_t) 32 * 32 * 4  * sizeof(float)) != cudaSuccess) { s.sq_half = nullptr; return; }
    if (cudaMalloc(&s.bar, (size_t) 64 * sizeof(uint32_t)) != cudaSuccess) { s.bar = nullptr; return; }
    (void) cudaMemset(s.bar, 0, (size_t) 64 * sizeof(uint32_t));
    (void) cudaStreamSynchronize(nullptr);
}

// 64-CTA (1 CTA/CU, 256 threads = 8 waves/CTA) Persistent Cooperative GDN Mixer Mega-Kernel!
// Fuses gdn_conv_l2_multi + gdn_ab_wmma + 64-CU split-8 GDN recurrence + gdn_out_norm_q8 into 1 launch (90 -> 30 nodes!).
// Exact 3-way BF16 split for a/b (full FP32 mantissa) + exact sequential 4-way split-8 recurrence, <=16 KB LDS, PRIV=0!
__device__ __forceinline__ float gdn_conv4_exact(float v0, float cw0, float v1, float cw1,
                                                 float v2, float cw2, float x, float cw3) {
#if defined(__HIPCC__)
#pragma clang fp contract(off)
#endif
    float s = v1 * cw1;
    s = fmaf(v0, cw0, s);
    s = fmaf(v2, cw2, s);
    return fmaf(x, cw3, s);
}

template <int MTILE, bool Q, bool EXACT = false>
__global__ void __launch_bounds__(EXACT ? 256 : 512, 1) gdn_mixer_coop_r97_kernel(
    const float* __restrict__ state, const float* __restrict__ conv_hist, const float* __restrict__ qkv,
    const float* __restrict__ conv_w, float* __restrict__ h_out, const float* __restrict__ xm,
    const uint16_t* __restrict__ wa, const uint16_t* __restrict__ wb,
    const float* __restrict__ dt, const float* __restrict__ ssm_a,
    float* __restrict__ gate_out, float* __restrict__ beta_out,
    const float* __restrict__ z, const float* __restrict__ gamma, float eps,
    float* __restrict__ y_out, GdnQ81* __restrict__ xq,
    float* __restrict__ ab_part, float* __restrict__ sq_half, uint32_t* __restrict__ bar,
    int n_tok) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1200__) || defined(__gfx1201__))
    using bf16x8_t = __bf16 __attribute__((ext_vector_type(8)));
    using f32x8_t  = float  __attribute__((ext_vector_type(8)));
    constexpr int NT    = EXACT ? 256 : 512;
    constexpr int NW    = NT >> 5;       // 8 (EXACT) or 16 (FAST)
    constexpr int kRows = MTILE * 16;
    constexpr int C_DIM = 8192;
    constexpr int HK = 16;
    constexpr int HV = 32;
    constexpr int QK_DIM = S * HK;     // 2048
    constexpr int VAL_DIM = S * HV;    // 4096

    __shared__ uint32_t s_gen;
    __shared__ union {
        float conv_part[4];
        float ab_red[8][kRows][16];    // 8,192 B / 16,384 B
        struct {
            __align__(16) float sk[kRows][S];   //  8 KB / 16 KB
            __align__(16) float sq[kRows][S];   //  8 KB / 16 KB
            __align__(16) float sv[kRows][64];  //  4 KB /  8 KB
            float s_sq[kRows][64];              //  4 KB /  8 KB  (total 24.25 KB / 48.25 KB <= 64 KB!)
            float s_gate[32];
            float s_beta[32];
        } rec;
    } u;

    const int cid  = (int) blockIdx.x;   // 0..63
    const int tid  = (int) threadIdx.x;  // 0..NT-1
    const int wave = tid >> 5;           // 0..NW-1
    const int lane = tid & 31;           // 0..31
    const int l16  = lane & 15;
    const int hi   = lane >> 4;

    if (tid == 0) s_gen = __hip_atomic_load(bar + 48, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
    __syncthreads();
    const uint32_t gen = s_gen;
    const uint32_t target = (gen + 1u) * 64u;

    auto coop_bar = [&](int slot) {
        __syncthreads();
        if (tid == 0) {
            __hip_atomic_fetch_add(bar + slot * 16, 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
            while ((int32_t)(__hip_atomic_load(bar + slot * 16, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) - target) < 0) {
                __builtin_amdgcn_s_sleep(0);
            }
        }
        __syncthreads();
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
    };

    // ==================== PHASE 0a: Conv + SiLU + L2 Norm (64 CTAs = 64 channel groups, 1 read/tok!) ====================
    {
        const bool need_l2 = (cid < 2 * HK);
        float v0 = 0.f, v1 = 0.f, v2 = 0.f;
        float cw0 = 0.f, cw1 = 0.f, cw2 = 0.f, cw3 = 0.f;
        const int ch = cid * S + tid;
        if (tid < S) {
            v0 = conv_hist[ch * 3 + 0];
            v1 = conv_hist[ch * 3 + 1];
            v2 = conv_hist[ch * 3 + 2];
            cw0 = conv_w[ch * 4 + 0];
            cw1 = conv_w[ch * 4 + 1];
            cw2 = conv_w[ch * 4 + 2];
            cw3 = conv_w[ch * 4 + 3];
        }
#pragma unroll 1
        for (int t = 0; t < n_tok; ++t) {
            float y = 0.f;
            if (tid < S) {
                const float x = qkv[(size_t) t * C_DIM + ch];
                const float sum = EXACT
                    ? gdn_conv4_exact(v0, cw0, v1, cw1, v2, cw2, x, cw3)
                    : (v0 * cw0 + v1 * cw1 + v2 * cw2 + x * cw3);
                y = sum / (1.0f + __expf(-sum));
                v0 = v1; v1 = v2; v2 = x;
                if (need_l2) {
                    float sq = y * y;
#pragma unroll
                    for (int o = 16; o > 0; o >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, o);
                    if (lane == 0) u.conv_part[wave] = sq;
                }
            }
            if (need_l2) {
                __syncthreads();
                if (tid < S) {
                    const float ss = EXACT
                        ? (((u.conv_part[0] + u.conv_part[1]) + u.conv_part[2]) + u.conv_part[3])
                        : ((u.conv_part[0] + u.conv_part[1]) + (u.conv_part[2] + u.conv_part[3]));
                    y *= rsqrtf(ss + eps);
                }
                __syncthreads();
            }
            if (tid < S) h_out[(size_t) t * C_DIM + ch] = y;
        }
    }

    // ==================== PHASE 0b: GDN Alpha/Beta (EXACT: 1 CTA/row exact gdn_ab_body; FAST: 4 row-tiles x 16 K-splits) ====================
    if constexpr (EXACT) {
        const bool is_beta = (cid >= 32);
        const int r = cid & 31;
        const uint4* w4 = reinterpret_cast<const uint4*>((is_beta ? wb : wa) + (size_t) r * 2048u);
        float acc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int jj = 0; jj < 8; ++jj) {
            const int j = lane + 32 * jj;
            const uint4 wv = __ldg(w4 + j);
            const float w0 = __uint_as_float(wv.x << 16), w1 = __uint_as_float(wv.x & 0xffff0000u);
            const float w2 = __uint_as_float(wv.y << 16), w3 = __uint_as_float(wv.y & 0xffff0000u);
            const float w4f = __uint_as_float(wv.z << 16), w5 = __uint_as_float(wv.z & 0xffff0000u);
            const float w6 = __uint_as_float(wv.w << 16), w7 = __uint_as_float(wv.w & 0xffff0000u);
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                const int tk = wave + p * 8;
                if (tk >= n_tok) break;
                const float* xt = xm + (size_t) tk * 2048u;
                const float4 xa = __ldg(reinterpret_cast<const float4*>(xt + j * 8));
                const float4 xb = __ldg(reinterpret_cast<const float4*>(xt + j * 8 + 4));
                float a = acc[p];
                a = fmaf(w0, xa.x, a); a = fmaf(w1, xa.y, a);
                a = fmaf(w2, xa.z, a); a = fmaf(w3, xa.w, a);
                a = fmaf(w4f, xb.x, a); a = fmaf(w5, xb.y, a);
                a = fmaf(w6, xb.z, a); a = fmaf(w7, xb.w, a);
                acc[p] = a;
            }
        }
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int tk = wave + p * 8;
            if (tk >= n_tok) break;
            float a = acc[p];
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o);
            if (lane == 0) {
                if (is_beta) {
                    beta_out[(size_t) tk * HV + r] = 1.0f / (1.0f + __expf(-a));
                } else {
                    const float vv = a + dt[r];
                    const float sp = vv > 20.0f ? vv : log1pf(__expf(vv));
                    gate_out[(size_t) tk * HV + r] = sp * ssm_a[r];
                }
            }
        }
    } else {
        const int rt = cid & 3;          // 0: wa[0..15], 1: wa[16..31], 2: wb[0..15], 3: wb[16..31]
        const int ks = cid >> 2;         // 0..15 -> 128 dims/CTA = 8 waves x 16 dims!
        const bool is_beta = (rt >= 2);
        const int row0 = (rt & 1) * 16;
        const int r_my = row0 + l16;
        if (wave < 8) {
            const int k_base = ks * 128 + wave * 16;
            const uint16_t* w_row = (is_beta ? wb : wa) + (size_t) r_my * 2048u + k_base;

            const uint4 wv = *reinterpret_cast<const uint4*>(w_row + hi * 8);
            const uint32_t wa4[4] = {wv.x, wv.y, wv.z, wv.w};
            const bf16x8_t a = __builtin_bit_cast(bf16x8_t, wa4);

            auto split3 = [](float v, uint32_t& h, uint32_t& m, uint32_t& l) {
                uint32_t ui = __float_as_uint(v);
                uint32_t uh = (ui + 0x7fffu + ((ui >> 16) & 1u)) & 0xffff0000u;
                float r1 = v - __uint_as_float(uh);
                uint32_t u1 = __float_as_uint(r1);
                uint32_t um = (u1 + 0x7fffu + ((u1 >> 16) & 1u)) & 0xffff0000u;
                float r2 = r1 - __uint_as_float(um);
                uint32_t u2 = __float_as_uint(r2);
                uint32_t ul = (u2 + 0x7fffu + ((u2 >> 16) & 1u)) >> 16;
                h = uh >> 16; m = um >> 16; l = ul;
            };

#pragma unroll
            for (int mt = 0; mt < MTILE; ++mt) {
                const int tk = mt * 16 + l16;
                uint32_t xb_hi[4] = {0u, 0u, 0u, 0u};
                uint32_t xb_md[4] = {0u, 0u, 0u, 0u};
                uint32_t xb_lo[4] = {0u, 0u, 0u, 0u};
                if (tk < n_tok) {
                    const float* xt = xm + (size_t) tk * 2048u + k_base + hi * 8;
                    const float4 x0 = *reinterpret_cast<const float4*>(xt);
                    const float4 x1 = *reinterpret_cast<const float4*>(xt + 4);
                    uint32_t h0, m0, l0, h1, m1, l1;
                    split3(x0.x, h0, m0, l0); split3(x0.y, h1, m1, l1); xb_hi[0] = h0 | (h1 << 16); xb_md[0] = m0 | (m1 << 16); xb_lo[0] = l0 | (l1 << 16);
                    split3(x0.z, h0, m0, l0); split3(x0.w, h1, m1, l1); xb_hi[1] = h0 | (h1 << 16); xb_md[1] = m0 | (m1 << 16); xb_lo[1] = l0 | (l1 << 16);
                    split3(x1.x, h0, m0, l0); split3(x1.y, h1, m1, l1); xb_hi[2] = h0 | (h1 << 16); xb_md[2] = m0 | (m1 << 16); xb_lo[2] = l0 | (l1 << 16);
                    split3(x1.z, h0, m0, l0); split3(x1.w, h1, m1, l1); xb_hi[3] = h0 | (h1 << 16); xb_md[3] = m0 | (m1 << 16); xb_lo[3] = l0 | (l1 << 16);
                }
                const bf16x8_t b_hi = __builtin_bit_cast(bf16x8_t, xb_hi);
                const bf16x8_t b_md = __builtin_bit_cast(bf16x8_t, xb_md);
                const bf16x8_t b_lo = __builtin_bit_cast(bf16x8_t, xb_lo);
                f32x8_t c_hi  = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
                f32x8_t c_cor = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
                c_cor = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, b_lo, c_cor);
                c_cor = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, b_md, c_cor);
                c_hi  = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, b_hi, c_hi);
                if (tk < n_tok) {
#pragma unroll
                    for (int k = 0; k < 8; ++k) u.ab_red[wave][tk][hi * 8 + k] = c_hi[k] + c_cor[k];
                }
            }
        }
        __syncthreads();
        for (int idx = tid; idx < n_tok * 16; idx += NT) {
            const int tk = idx >> 4;
            const int rr = idx & 15;
            const float sum = ((u.ab_red[0][tk][rr] + u.ab_red[1][tk][rr]) + (u.ab_red[2][tk][rr] + u.ab_red[3][tk][rr])) +
                              ((u.ab_red[4][tk][rr] + u.ab_red[5][tk][rr]) + (u.ab_red[6][tk][rr] + u.ab_red[7][tk][rr]));
            ab_part[((size_t) (rt * 16 + ks) * (size_t) n_tok + (size_t) tk) * 16u + rr] = sum;
        }
    }

    coop_bar(0);

    // ==================== PHASE 1: Zero-Barrier 64-CU GDN Recurrence (32 heads x 2 V-halves; 16w/RPG=16 FAST, 8w/RPG=32 EXACT) ====================
    const int head = cid >> 1;    // 0..31
    const int half = cid & 1;     // 0..1 -> cols [half*64 .. half*64+63]
    const int qh = STRATA_GDN_QH(head, HK, HV);
    {
        // Phase 1a: Reduce 16 K-splits of alpha/beta (or load exact) + bulk pre-stage sk/sq/sv for ALL n_tok ONCE!
        if constexpr (EXACT) {
            if (tid < n_tok) {
                u.rec.s_gate[tid] = __expf(gate_out[(size_t) tid * HV + head]);
                u.rec.s_beta[tid] = beta_out[(size_t) tid * HV + head];
            }
        } else if (tid < n_tok) {
            const int tk = tid;
            const int rt_a = head >> 4;
            const int rt_b = 2 + rt_a;
            const int rr = head & 15;
            float sa = 0.0f, sb = 0.0f;
#pragma unroll
            for (int ks = 0; ks < 16; ++ks) {
                sa += ab_part[((size_t) (rt_a * 16 + ks) * (size_t) n_tok + (size_t) tk) * 16u + rr];
                sb += ab_part[((size_t) (rt_b * 16 + ks) * (size_t) n_tok + (size_t) tk) * 16u + rr];
            }
            const float vv = sa + dt[head];
            const float sp = vv > 20.0f ? vv : log1pf(__expf(vv));
            const float g_val = sp * ssm_a[head];
            const float b_val = 1.0f / (1.0f + __expf(-sb));
            u.rec.s_gate[tk] = __expf(g_val);
            u.rec.s_beta[tk] = b_val;
            if (half == 0) {
                gate_out[(size_t) tk * HV + head] = g_val;
                beta_out[(size_t) tk * HV + head] = b_val;
            }
        }
        // Bulk coalesced float4 staging of sk[0..n_tok-1], sq[0..n_tok-1], sv[0..n_tok-1] -> ZERO global loads & ZERO barriers inside t-loop!
        for (int idx = tid; idx < n_tok * 32; idx += NT) {
            const int tk = idx >> 5;
            const int j4 = idx & 31;
            const float* ht = h_out + (size_t) tk * C_DIM;
            *reinterpret_cast<float4*>(&u.rec.sk[tk][j4 * 4]) = *reinterpret_cast<const float4*>(ht + QK_DIM + qh * S + j4 * 4);
            *reinterpret_cast<float4*>(&u.rec.sq[tk][j4 * 4]) = *reinterpret_cast<const float4*>(ht + qh * S + j4 * 4);
        }
        for (int idx = tid; idx < n_tok * 16; idx += NT) {
            const int tk = idx >> 4;
            const int j4 = idx & 15;
            const float* ht = h_out + (size_t) tk * C_DIM;
            *reinterpret_cast<float4*>(&u.rec.sv[tk][j4 * 4]) = *reinterpret_cast<const float4*>(ht + 2 * QK_DIM + head * S + half * 64 + j4 * 4);
        }
        __syncthreads();

        const float inv_sqrt_s = rsqrtf((float) S);
        const size_t row_stride = (size_t) HV * S;

        if constexpr (EXACT) {
            // 0-ULP EXACT: 8 waves x 8 cols, 4 row-groups x RPG=32, ZERO barriers inside t-loop!
            const int lc = lane & 7;
            const int rg = lane >> 3;        // 0..3
            const int col64 = wave * 8 + lc;
            const int col = half * 64 + col64;
            const float* base = state + ((size_t) (rg * RPG) * HV + head) * S + col;

            float s[RPG];
#pragma unroll
            for (int r = 0; r < RPG; ++r) s[r] = base[r * row_stride];

#pragma unroll 1
            for (int t = 0; t < n_tok; ++t) {
                const float gv = u.rec.s_gate[t];
                const float bv = u.rec.s_beta[t];
                const float* sk_t = &u.rec.sk[t][rg * RPG];
                const float* sq_t = &u.rec.sq[t][rg * RPG];
                float kv = 0.0f;
#pragma unroll
                for (int r = 0; r < RPG; ++r) kv = fmaf(s[r], sk_t[r], kv);
                const float k0 = __shfl_sync(0xffffffffu, kv, lc + 0);
                const float k1 = __shfl_sync(0xffffffffu, kv, lc + 8);
                const float k2 = __shfl_sync(0xffffffffu, kv, lc + 16);
                const float k3 = __shfl_sync(0xffffffffu, kv, lc + 24);
                const float kv_col = k0 + k1 + k2 + k3;

                const float delta = (u.rec.sv[t][col64] - gv * kv_col) * bv;
                float o = 0.0f;
#pragma unroll
                for (int r = 0; r < RPG; ++r) {
                    s[r] = fmaf(gv, s[r], sk_t[r] * delta);
                    o = fmaf(s[r], sq_t[r], o);
                }
                const float o0 = __shfl_sync(0xffffffffu, o, lc + 0);
                const float o1 = __shfl_sync(0xffffffffu, o, lc + 8);
                const float o2 = __shfl_sync(0xffffffffu, o, lc + 16);
                const float o3 = __shfl_sync(0xffffffffu, o, lc + 24);
                if (rg == 0) {
                    const float oc = (o0 + o1 + o2 + o3) * inv_sqrt_s;
                    y_out[(size_t) t * VAL_DIM + head * S + col] = oc;
                    u.rec.s_sq[t][col64] = oc * oc;
                }
            }
            __syncthreads();
            for (int widx = wave; widx < n_tok * 2; widx += 8) {
                const int tk = widx >> 1;
                const int h32 = widx & 1;
                float p = u.rec.s_sq[tk][h32 * 32 + lane];
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) p += __shfl_xor_sync(0xffffffffu, p, off);
                if (lane == 0) sq_half[((size_t) tk * HV + head) * 4u + half * 2 + h32] = p;
            }
        } else {
            // FAST: 16 waves x 4 cols, 8 row-groups x RPG16=16 -> HALF VGPRs, 2x compute, ZERO barriers inside t-loop!
            constexpr int RPG16 = S / 8;     // 16
            const int lc = lane & 3;         // 0..3
            const int rg = lane >> 2;        // 0..7
            const int col64 = wave * 4 + lc; // 0..63
            const int col = half * 64 + col64;
            const float* base = state + ((size_t) (rg * RPG16) * HV + head) * S + col;

            float s[RPG16];
#pragma unroll
            for (int r = 0; r < RPG16; ++r) s[r] = base[r * row_stride];

#pragma unroll 1
            for (int t = 0; t < n_tok; ++t) {
                const float gv = u.rec.s_gate[t];
                const float bv = u.rec.s_beta[t];
                const float* sk_t = &u.rec.sk[t][rg * RPG16];
                const float* sq_t = &u.rec.sq[t][rg * RPG16];
                float kv = 0.0f;
#pragma unroll
                for (int r = 0; r < RPG16; ++r) kv = fmaf(s[r], sk_t[r], kv);
                kv += __shfl_xor_sync(0xffffffffu, kv, 4);
                kv += __shfl_xor_sync(0xffffffffu, kv, 8);
                kv += __shfl_xor_sync(0xffffffffu, kv, 16);

                const float delta = (u.rec.sv[t][col64] - gv * kv) * bv;
                float o = 0.0f;
#pragma unroll
                for (int r = 0; r < RPG16; ++r) {
                    s[r] = fmaf(gv, s[r], sk_t[r] * delta);
                    o = fmaf(s[r], sq_t[r], o);
                }
                o += __shfl_xor_sync(0xffffffffu, o, 4);
                o += __shfl_xor_sync(0xffffffffu, o, 8);
                o += __shfl_xor_sync(0xffffffffu, o, 16);
                if (rg == 0) {
                    const float oc = o * inv_sqrt_s;
                    y_out[(size_t) t * VAL_DIM + head * S + col] = oc;
                    u.rec.s_sq[t][col64] = oc * oc;
                }
            }
            __syncthreads();
            for (int tk = wave; tk < n_tok; tk += 16) {
                float p = u.rec.s_sq[tk][lane] + u.rec.s_sq[tk][lane + 32];
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) p += __shfl_xor_sync(0xffffffffu, p, off);
                if (lane == 0) sq_half[((size_t) tk * HV + head) * 2u + half] = p;
            }
        }
    }

    coop_bar(1);
    if (cid == 0 && tid == 0) {
        __hip_atomic_store(bar + 48, gen + 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
    }

    // ==================== PHASE 2: RMSNorm + Gamma * Sigmoid(Z) + Optional Q8_1 Quantize ====================
    for (int widx = wave; widx < n_tok * 2; widx += NW) {
        const int tk = widx >> 1;
        const int blk2 = widx & 1;
        const int col = half * 64 + blk2 * 32 + lane;
        const float ss = EXACT
            ? (((sq_half[((size_t) tk * HV + head) * 4u + 0] + sq_half[((size_t) tk * HV + head) * 4u + 1]) +
                 sq_half[((size_t) tk * HV + head) * 4u + 2]) + sq_half[((size_t) tk * HV + head) * 4u + 3])
            : (sq_half[((size_t) tk * HV + head) * 2u + 0] + sq_half[((size_t) tk * HV + head) * 2u + 1]);
        const float scale = rsqrtf(ss / (float) S + eps);
        const float oc = y_out[(size_t) tk * VAL_DIM + head * S + col];
        const float zz = z[(size_t) tk * VAL_DIM + head * S + col];
        const float yv = oc * scale * gamma[col] * (1.0f / (1.0f + __expf(-zz)));
        y_out[(size_t) tk * VAL_DIM + head * S + col] = yv;
        if constexpr (Q) {
            gdn_q8_1_store(xq, (size_t) tk * VAL_DIM + head * S + col, yv);
        }
    }
#else
    (void) state; (void) conv_hist; (void) qkv; (void) conv_w; (void) h_out; (void) xm;
    (void) wa; (void) wb; (void) dt; (void) ssm_a; (void) gate_out; (void) beta_out;
    (void) z; (void) gamma; (void) eps; (void) y_out; (void) xq;
    (void) ab_part; (void) sq_half; (void) bar; (void) n_tok;
#endif
}
}  // namespace
#endif

void gdn_mixer_coop_init_r97() {
#if defined(__HIPCC__) && !defined(STRATA_HIP_GFX906)
    if (!strata::core::r9700_q4_active()) return;
    int dev = 0;
    if (cudaGetDevice(&dev) == cudaSuccess && dev >= 0 && dev < 64) {
        gdn_coop_ensure_scratch(dev);
    }
#endif
}

bool gdn_mixer_coop_r97(float* state, const float* conv_hist, const float* qkv, const float* conv_w,
                        float* h_out, const float* xm, const uint16_t* wa, const uint16_t* wb,
                        const float* dt, const float* ssm_a, float* gate_out, float* beta_out,
                        const float* z, const float* gamma, float eps, float* y_out,
                        int conv_channels, int h_k, int h_v, int n_tok, void* xq_out, void* stream) {
#if defined(__HIPCC__) && !defined(STRATA_HIP_GFX906)
    if (!strata::core::r9700_q4_active()) return false;
    const bool is_exact = strata::core::r9700_q4_exact();
    static const bool on = strata::core::r9700_q4_env_sub("STRATA_R9700_Q4_GDN_COOP", true);
    static const bool ex_on = strata::core::r9700_q4_env_sub("STRATA_R9700_Q4_GDN_COOP_EXACT", true);
    if (!on || (is_exact && !ex_on)) return false;
    if (conv_channels != 8192 || h_k != 16 || h_v != 32 || n_tok < 2 || n_tok > 32) return false;
    if ((((uintptr_t) h_out & 15u) != 0) || (((uintptr_t) qkv & 15u) != 0)) return false;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;
    cudaStream_t st = (cudaStream_t) stream;
    if (g_gdn_coop_scr[dev].ab_part == nullptr) {
        cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(st, &cap_st) == cudaSuccess && cap_st == cudaStreamCaptureStatusNone)
            gdn_coop_ensure_scratch(dev);
    }
    const auto& scr = g_gdn_coop_scr[dev];
    if (scr.ab_part == nullptr || scr.sq_half == nullptr || scr.bar == nullptr) return false;
    GdnQ81* xq = static_cast<GdnQ81*>(xq_out);
    if (is_exact) {
        if (n_tok <= 16) {
            if (xq) gdn_mixer_coop_r97_kernel<1, true, true><<<64u, 256u, 0, st>>>(
                state, conv_hist, qkv, conv_w, h_out, xm, wa, wb, dt, ssm_a, gate_out, beta_out,
                z, gamma, eps, y_out, xq, scr.ab_part, scr.sq_half, scr.bar, n_tok);
            else gdn_mixer_coop_r97_kernel<1, false, true><<<64u, 256u, 0, st>>>(
                state, conv_hist, qkv, conv_w, h_out, xm, wa, wb, dt, ssm_a, gate_out, beta_out,
                z, gamma, eps, y_out, nullptr, scr.ab_part, scr.sq_half, scr.bar, n_tok);
        } else {
            if (xq) gdn_mixer_coop_r97_kernel<2, true, true><<<64u, 256u, 0, st>>>(
                state, conv_hist, qkv, conv_w, h_out, xm, wa, wb, dt, ssm_a, gate_out, beta_out,
                z, gamma, eps, y_out, xq, scr.ab_part, scr.sq_half, scr.bar, n_tok);
            else gdn_mixer_coop_r97_kernel<2, false, true><<<64u, 256u, 0, st>>>(
                state, conv_hist, qkv, conv_w, h_out, xm, wa, wb, dt, ssm_a, gate_out, beta_out,
                z, gamma, eps, y_out, nullptr, scr.ab_part, scr.sq_half, scr.bar, n_tok);
        }
    } else if (n_tok <= 16) {
        if (xq) gdn_mixer_coop_r97_kernel<1, true, false><<<64u, 512u, 0, st>>>(
            state, conv_hist, qkv, conv_w, h_out, xm, wa, wb, dt, ssm_a, gate_out, beta_out,
            z, gamma, eps, y_out, xq, scr.ab_part, scr.sq_half, scr.bar, n_tok);
        else gdn_mixer_coop_r97_kernel<1, false, false><<<64u, 512u, 0, st>>>(
            state, conv_hist, qkv, conv_w, h_out, xm, wa, wb, dt, ssm_a, gate_out, beta_out,
            z, gamma, eps, y_out, nullptr, scr.ab_part, scr.sq_half, scr.bar, n_tok);
    } else {
        if (xq) gdn_mixer_coop_r97_kernel<2, true, false><<<64u, 512u, 0, st>>>(
            state, conv_hist, qkv, conv_w, h_out, xm, wa, wb, dt, ssm_a, gate_out, beta_out,
            z, gamma, eps, y_out, xq, scr.ab_part, scr.sq_half, scr.bar, n_tok);
        else gdn_mixer_coop_r97_kernel<2, false, false><<<64u, 512u, 0, st>>>(
            state, conv_hist, qkv, conv_w, h_out, xm, wa, wb, dt, ssm_a, gate_out, beta_out,
            z, gamma, eps, y_out, nullptr, scr.ab_part, scr.sq_half, scr.bar, n_tok);
    }
    return cudaGetLastError() == cudaSuccess;
#else
    (void) state; (void) conv_hist; (void) qkv; (void) conv_w; (void) h_out; (void) xm;
    (void) wa; (void) wb; (void) dt; (void) ssm_a; (void) gate_out; (void) beta_out;
    (void) z; (void) gamma; (void) eps; (void) y_out; (void) conv_channels;
    (void) h_k; (void) h_v; (void) n_tok; (void) xq_out; (void) stream;
    return false;
#endif
}

}  // namespace strata::kernels
