// src/kernels/cuda/q8x_exact.cu - Q8_0 matrix times 1..8 activation rows for sm_80+, bit for bit the default kernels' results.
//
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Niko1221 and the Strata contributors
//
// STRATA_Q8X=1 (opt-in), called by native_mmvq.  Compiled with --use_fast_math like native_mmvq.cu, whose arithmetic it repeats.
//
// native_mmvq_multi_kernel gives every matrix row a block of its own: 8192 blocks for a 2048 -> 8192 projection, each of which reads all
// activations again (9 KB for four rows of x) for 2.2 KB of weights.  With the weights in the L2 cache it is hardly faster than without.  Here a few
// hundred blocks stay for the whole matrix, each stages the activations in shared memory once, and one warp works on one or two rows, so no block
// ever waits at a barrier after the staging.
//
// RTX 5090, us per product in a linked chain, default -> this (tasks/32_fill_the_card, q8x_check.cu; four rows of x):
//                    weights in memory   weights in the L2 cache
//   2048 -> 8192       12.7 -> 11.1          8.2 -> 5.9
//   2048 -> 4096        7.0 ->  5.7          4.8 -> 3.6
//   4096 -> 2048        6.5 ->  5.7          5.4 -> 3.9
//   2048 ->  512        2.7 ->  1.4          2.7 -> 1.4
//
// The arithmetic is the default's.  With t = 0..127 the default's thread index, its partial sum t runs over the blocks t / 4 + 32 s (s ascending)
// and takes the weights 8 (t % 4) .. + 7 of each: fma(d_w * d_x, dot, sum).  Then the four warps' sums are added in warp order, then the
// xor butterfly 16, 8, 4, 2, 1.  A lane here owns the whole blocks lane + 32 s, i.e. the default's threads 4 lane .. 4 lane + 3; the partial sums
// change lanes through shared memory, and s26ts::tsum is the same butterfly for several rows of x at once.

#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/pdl.hpp"
#include "s26_tsum.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace strata::kernels {
namespace {

struct Q81Block { half2 ds; int8_t qs[32]; };   // as in native_mmvq.cu: the scale, the sum, 32 activations
static_assert(sizeof(Q81Block) == 36);
// an integer below 2^22 whose sum started at kI2fMagic, as a float (exact), without a conversion
constexpr int kI2fMagic = 0x4B400000;
__device__ __forceinline__ float i2f_small(int p_plus_magic) { return __int_as_float(p_plus_magic) - 12582912.0f; }

__device__ __forceinline__ uint4 pick16(const uint4 a, const uint4 b, const uint32_t mis) {   // bytes mis .. mis + 15 of a, b; mis even, 0..14
    const bool by8 = (mis & 8u) != 0, by4 = (mis & 4u) != 0;
    const uint32_t t0 = by8 ? a.z : a.x, t1 = by8 ? a.w : a.y, t2 = by8 ? b.x : a.z, t3 = by8 ? b.y : a.w, t4 = by8 ? b.z : b.x, t5 = by8 ? b.w : b.y;
    const uint32_t s0 = by4 ? t1 : t0, s1 = by4 ? t2 : t1, s2 = by4 ? t3 : t2, s3 = by4 ? t4 : t3, s4 = by4 ? t5 : t4;
    const uint32_t sh = (mis & 2u) << 3;
    return make_uint4(__funnelshift_r(s0, s1, sh), __funnelshift_r(s1, s2, sh), __funnelshift_r(s2, s3, sh), __funnelshift_r(s3, s4, sh));
}
__device__ __forceinline__ uint4 ld16(const uint8_t* p) { return __ldcs(reinterpret_cast<const uint4*>(p)); }

// T activation rows, NS = n_in / 1024 blocks a lane, NW warps a block, FR matrix rows a warp at once (they share the loads of x).
template <int T, int NS, int NW, int FR>
__launch_bounds__(NW * 32)
__global__ void q8x_kernel(const uint8_t* __restrict__ w, const Q81Block* x_, float* y_, int n_out, int trigger_first) {
    constexpr int NB = 32 * NS;                       // blocks a row
    constexpr uint32_t kRow = (uint32_t) NB * 34u;    // bytes a row, a multiple of 16
    constexpr int NV = FR * T;                        // results a warp makes per round
    constexpr int kFit = T * NS * 1152 + NW * (NV < 8 ? NV : 8) * 512 <= 48 * 1024 ? 8 : T * NS * 1152 + NW * (NV < 4 ? NV : 4) * 512 <= 48 * 1024 ? 4 : 2;
    constexpr int RB = NV < kFit ? NV : kFit;         // results reduced per pass
    constexpr int P = s26ts::pow2_ceil(NV);
    const Q81Block* STRATA_PDL_RESTRICT x = x_;
    float* STRATA_PDL_RESTRICT y = y_;
    __shared__ uint4 xq[T][NS][2][32];
    __shared__ float xd[T][NS][32];
    __shared__ float4 red[NW][RB][32];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int stride = (int) gridDim.x * NW * FR;
    int row = ((int) blockIdx.x * NW + warp) * FR;
    // the lane's block starts 2 (lane % 8) bytes behind a multiple of 16
    const uint32_t mis = 2u * ((uint32_t) lane & 7u), first = 34u * ((uint32_t) lane & ~7u) + 32u * ((uint32_t) lane & 7u);
    uint4 v[NS][FR][3];
    auto load = [&](int s, int r0) {   // (rows past the end repeat the last one; their results are not stored)
#pragma unroll
        for (int f = 0; f < FR; ++f) {
            const uint8_t* p = w + (size_t) (FR == 1 ? r0 : min(r0 + f, n_out - 1)) * kRow + (uint32_t) s * 1088u + first;
            v[s][f][0] = ld16(p); v[s][f][1] = ld16(p + 16); v[s][f][2] = ld16(p + 32);
        }
    };
    if (row < n_out) {   // weights do not change: they may come before the wait
#pragma unroll
        for (int s = 0; s < NS; ++s) load(s, row);
    }
    if (trigger_first) pdl_trigger();   // (only for the comparison: STRATA_Q8X_TRIGGER=first)
    pdl_wait();
    if (!trigger_first) {               // the next kernel may read what the one before this one wrote: that is complete and visible now
        __threadfence();
        pdl_trigger();
    }
    for (int k = tid; k < T * NB; k += NW * 32) {
        const int j = k / NB, b = k % NB;
        const uint32_t* p = reinterpret_cast<const uint32_t*>(x + k);
        const uint32_t ds = p[0], a0 = p[1], a1 = p[2], a2 = p[3], a3 = p[4], b0 = p[5], b1 = p[6], b2 = p[7], b3 = p[8];
        xq[j][b >> 5][0][b & 31] = make_uint4(a0, a1, a2, a3);
        xq[j][b >> 5][1][b & 31] = make_uint4(b0, b1, b2, b3);
        xd[j][b >> 5][b & 31] = __half2float(__ushort_as_half((unsigned short) (ds & 0xffffu)));   // __low2float(ds)
    }
    __syncthreads();
    while (row < n_out) {
        const int next = row + stride;
        float acc[NV][4];
#pragma unroll
        for (int i = 0; i < NV; ++i) acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.0f;
#pragma unroll
        for (int s = 0; s < NS; ++s) {
            uint4 lo[FR], hi[FR];
            float d0[FR];
#pragma unroll
            for (int f = 0; f < FR; ++f) {
                const uint4 v0 = v[s][f][0], v1 = v[s][f][1], v2 = v[s][f][2];
                const uint32_t c = (mis & 8u) ? ((mis & 4u) ? v0.w : v0.z) : ((mis & 4u) ? v0.y : v0.x);
                d0[f] = __half2float(__ushort_as_half((unsigned short) ((mis & 2u) ? c >> 16 : c & 0xffffu)));
                const uint32_t at = mis + 2u;   // 2..16
                const bool whole = at == 16u;
                const uint4 l = pick16(v0, v1, at & 15u), h = pick16(v1, v2, at & 15u);
                lo[f] = make_uint4(whole ? v1.x : l.x, whole ? v1.y : l.y, whole ? v1.z : l.z, whole ? v1.w : l.w);
                hi[f] = make_uint4(whole ? v2.x : h.x, whole ? v2.y : h.y, whole ? v2.z : h.z, whole ? v2.w : h.w);
            }
            if (next < n_out) load(s, next);   // the slot is free: the same step of this warp's next rows
#pragma unroll
            for (int j = 0; j < T; ++j) {
                const uint4 a = xq[j][s][0][lane], b = xq[j][s][1][lane];
                const float dx = xd[j][s][lane];
#pragma unroll
                for (int f = 0; f < FR; ++f) {
                    float* c = acc[f * T + j];
                    const float dd = d0[f] * dx;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                    c[0] = fmaf(dd, i2f_small(__dp4a((int) lo[f].y, (int) a.y, __dp4a((int) lo[f].x, (int) a.x, kI2fMagic))), c[0]);
                    c[1] = fmaf(dd, i2f_small(__dp4a((int) lo[f].w, (int) a.w, __dp4a((int) lo[f].z, (int) a.z, kI2fMagic))), c[1]);
                    c[2] = fmaf(dd, i2f_small(__dp4a((int) hi[f].y, (int) b.y, __dp4a((int) hi[f].x, (int) b.x, kI2fMagic))), c[2]);
                    c[3] = fmaf(dd, i2f_small(__dp4a((int) hi[f].w, (int) b.w, __dp4a((int) hi[f].z, (int) b.z, kI2fMagic))), c[3]);
#else
                    (void) c; (void) dd; (void) a; (void) b;
#endif
                }
            }
        }
        float sum[P];
#pragma unroll
        for (int j0 = 0; j0 < NV; j0 += RB) {
#pragma unroll
            for (int i = 0; i < RB; ++i)
                if (j0 + i < NV) red[warp][i][lane] = make_float4(acc[j0 + i][0], acc[j0 + i][1], acc[j0 + i][2], acc[j0 + i][3]);
            __syncwarp();
#pragma unroll
            for (int i = 0; i < RB; ++i) {
                if (j0 + i < NV) {
                    const float* r = reinterpret_cast<const float*>(red[warp][i]);
                    float z = r[lane];
                    z += r[32 + lane];
                    z += r[64 + lane];
                    z += r[96 + lane];
                    sum[j0 + i] = z;
                }
            }
            __syncwarp();
        }
#pragma unroll
        for (int i = NV; i < P; ++i) sum[i] = 0.0f;
        const float out = s26ts::tsum<P>(sum, lane);
        const int i = s26ts::tsum_token<P>(lane);
        if (i < NV && lane == s26ts::tsum_lane<P>(i) && row + i / T < n_out) y[(size_t) (i % T) * n_out + row + i / T] = out;
        row = next;
    }
}

int g_force = -1;   // native_mmvq_set_q8x (tests): 0 / 1 forces the kernel off / on
int env_int(const char* k, int d) { const char* v = std::getenv(k); return v != nullptr && v[0] != '\0' ? std::atoi(v) : d; }
bool on() {
    static const bool env = env_int("STRATA_Q8X", 0) != 0;
    return g_force >= 0 ? g_force != 0 : env;
}

template <int T, int NS>
bool go(const void* w, const void* x, float* y, int n_out, cudaStream_t s) {
    // The cut: warps a block, matrix rows a warp at once, rounds a warp makes.  STRATA_Q8X_CUT=<warps><rows><rounds> (e.g. 812) for tests.
    static const int cut_env = env_int("STRATA_Q8X_CUT", 0);
    static const int first = [] { const char* v = std::getenv("STRATA_Q8X_TRIGGER"); return v != nullptr && v[0] == 'f' ? 1 : 0; }();
    const bool mid = n_out > 2048 && n_out < 6144;
    const int cut = cut_env > 0 ? cut_env : NS >= 4 ? 821 : mid ? 1612 : n_out >= 6144 ? 822 : 811;   // measured on an RTX 5090 at 4 rows of x
    const int rounds = std::max(1, cut % 10), fr = cut / 10 % 10 == 2 ? 2 : 1, nw = cut / 100 >= 16 ? 16 : 8;
    const auto* wb = static_cast<const uint8_t*>(w);
    const auto* xb = static_cast<const Q81Block*>(x);
    auto run = [&](auto nw_, auto fr_) {
        constexpr int NW = decltype(nw_)::value, FR = decltype(fr_)::value;
        if constexpr (T * NS * 1152 + NW * (FR * T < 2 ? FR * T : 2) * 512 <= 48 * 1024 && FR * T <= 16) {
            const int per = NW * FR * rounds;
            launch_pdl(q8x_kernel<T, NS, NW, FR>, dim3((unsigned) ((n_out + per - 1) / per)), dim3(NW * 32), 0, s, wb, xb, y, n_out, first);
            return true;
        }
        return false;
    };
    using std::integral_constant;
    bool ok = false;
    if (nw == 16 && fr == 2) ok = run(integral_constant<int, 16>{}, integral_constant<int, 2>{});
    if (!ok && nw == 16) ok = run(integral_constant<int, 16>{}, integral_constant<int, 1>{});
    if (!ok && fr == 2) ok = run(integral_constant<int, 8>{}, integral_constant<int, 2>{});
    return ok || run(integral_constant<int, 8>{}, integral_constant<int, 1>{});
}
template <int T>
bool go_t(const void* w, const void* x, float* y, int n_in, int n_out, cudaStream_t s) {
    if (n_in == 2048) return go<T, 2>(w, x, y, n_out, s);
    if (n_in == 4096) return go<T, 4>(w, x, y, n_out, s);
    return false;
}

// false: nothing launched, the caller takes its own kernel
bool launch(const void* w, const void* x, float* y, int n_in, int n_out, int ncols, void* stream) {
    if (!on() || w == nullptr || x == nullptr || y == nullptr || n_out < 256 || ncols < 1 || ncols > 8) return false;
    if ((n_in != 2048 && n_in != 4096) || (reinterpret_cast<std::uintptr_t>(w) & 15u) != 0) return false;
    if (native_q8_0_is_inplace(w)) return false;   // an in-place matrix has no GGUF blocks
    static std::atomic<int> cap[64];   // 0 unknown, 1 no, 2 yes
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { (void) cudaGetLastError(); return false; }
    int c = cap[dev].load(std::memory_order_relaxed);
    if (c == 0) {
        cudaFuncAttributes fa{};
        c = cudaFuncGetAttributes(&fa, q8x_kernel<4, 2, 8, 1>) == cudaSuccess && fa.binaryVersion >= 80 ? 2 : 1;
        // below 84 shader units (RTX 5070 and smaller) the engine's own kernel stays: this one needs far more than 64 registers a thread
        int units = 0;
        if (cudaDeviceGetAttribute(&units, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess || (units < 84 && env_int("STRATA_Q8X_SMALL", 0) == 0)) c = 1;
        (void) cudaGetLastError();
        cap[dev].store(c, std::memory_order_relaxed);
    }
    if (c != 2) return false;
    const auto s = static_cast<cudaStream_t>(stream);
    bool ok = false;
    switch (ncols) {
        case 1: ok = go_t<1>(w, x, y, n_in, n_out, s); break;
        case 2: ok = go_t<2>(w, x, y, n_in, n_out, s); break;
        case 3: ok = go_t<3>(w, x, y, n_in, n_out, s); break;
        case 4: ok = go_t<4>(w, x, y, n_in, n_out, s); break;
        case 5: ok = go_t<5>(w, x, y, n_in, n_out, s); break;
        case 6: ok = go_t<6>(w, x, y, n_in, n_out, s); break;
        case 7: ok = go_t<7>(w, x, y, n_in, n_out, s); break;
        case 8: ok = go_t<8>(w, x, y, n_in, n_out, s); break;
        default: break;
    }
    if (ok) {
        const cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess) throw std::runtime_error(std::string("q8x launch: ") + cudaGetErrorString(e));
    }
    return ok;
}

}  // namespace

bool native_q8x_launch(const void* w, const void* x, float* y, int n_in, int n_out, int ncols, void* stream) {
    return launch(w, x, y, n_in, n_out, ncols, stream);
}
void native_mmvq_set_q8x(int v) { g_force = v; }   // tests: 0 / 1 forces the kernel off / on, -1 the environment's choice

}  // namespace strata::kernels
