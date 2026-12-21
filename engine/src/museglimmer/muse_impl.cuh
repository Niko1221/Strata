// src/museglimmer/muse_impl.cuh - the Muse Glimmer 30B load, state and one-token forward that the exactness reference
// (muse_ref.cu) and the serve engine (muse_engine.cu) share.  Included by one translation unit each.
#pragma once
#include "strata/kernels/dense_i8_tc.hpp"
#include "strata/quant/dequant.hpp"
#include "strata/quant/act.hpp"
#include "../glimmer/nc_iq_tables.hpp"
#include "strata/artifact/gguf_reader.hpp"
#include "q4m_block.cuh"   // Q4_M, Muse Glimmer packed INT4 (PR #10497)
#include "muse_tier.hpp"
#include "muse_sampling.hpp"   // DraftSpan (moved here in the #55 merge) + the host sampler shared with muse_engine.cu

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cerrno>
#include <cctype>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <type_traits>
#include <unistd.h>
#include <vector>

namespace {
// A fatal error may be raised while the stdin reader thread holds a stdio lock, so exit() (which flushes and
// waits on those locks) can hang.  Report, flush our own message, and leave without running static destructors.
[[noreturn]] inline void muse_exit(int code) { std::fflush(stderr); _exit(code); }
[[noreturn]] inline void muse_abort(const char* file, int line, const char* what) {
    std::fprintf(stderr, "strata-muse: %s:%d: %s\n", file, line, what);
    std::fflush(stderr);
    _exit(1);
}
} // namespace

#define CK(x)                                                                  \
    do {                                                                       \
        const cudaError_t e_ = (x);                                            \
        if (e_ != cudaSuccess) {                                               \
            std::fprintf(stderr, "strata-muse: %s:%d: %s\n", __FILE__, __LINE__,  \
                         cudaGetErrorString(e_));                              \
            muse_exit(1);                                                      \
        }                                                                      \
    } while (0)

#ifdef STRATA_MUSE_CPU_FFN
// Optional x86-64 cold FFN decode (src/glimmer/hip/muse_cpu.cpp, the #55 CPU experiment).
void muse_cpu_ffn(const uint8_t*, const uint8_t*, const uint8_t*, const float*, float*, int, int);
#endif

namespace {

enum : int { T_F32 = 0, T_F16 = 1, T_Q4_0 = 2, T_Q8_0 = 8, T_Q2_K = 10, T_Q3_K = 11, T_IQ2_XXS = 16, T_IQ2_XS = 17, T_IQ3_XXS = 18, T_Q4_K = 12, T_Q5_K = 13, T_Q6_K = 14, T_IQ4_XS = 23, T_BF16 = 30, T_Q4_M = 44 };

int g_dump = 0;   // MUSE_DUMP=1 prints the first values of each stage

void dump3(const char* tag, int l, const float* d) {
    if (!g_dump) return;
    float v[3];
    (void) cudaMemcpy(v, d, sizeof v, cudaMemcpyDeviceToHost);   // MUSE_DUMP: best-effort diagnostic dump
    std::fprintf(stderr, "muse-ref: %s l=%d %.6f %.6f %.6f\n", tag, l, v[0], v[1], v[2]);
}

__device__ __forceinline__ float h2f(uint16_t h) {
    const uint32_t s = (uint32_t) (h >> 15) << 31, e = (h >> 10) & 0x1f, m = h & 0x3ff;
    if (e == 0) {
        const float v = ldexpf((float) m, -24);
        return s ? -v : v;
    }
    const uint32_t f = e == 31 ? (s | 0x7f800000u | (m << 13)) : (s | ((e + 112) << 23) | (m << 13));
    return __uint_as_float(f);
}
__device__ __forceinline__ uint16_t ld16(const uint8_t* p) { return (uint16_t) (p[0] | (p[1] << 8)); }

__device__ __forceinline__ void scale_min_k4(int j, const uint8_t* q, int& d, int& m) {
    if (j < 4) {
        d = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}

__device__ __align__(16) int8_t kvalues_iq4nl[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};

/// The 32 values of chunk `c` of one row (`row` = the row's first byte).
template <int T> __device__ void deq32(const uint8_t* row, int c, float* out) {
    if constexpr (T == T_Q4_M) {
        // Muse Glimmer packed INT4 (PR #10497): the shared reader, host-tested bit-exact in tests/q4m_deq_test.cpp
        strata::museglimmer::q4m::deq32(row, c, out);
        return;
    } else if constexpr (T == T_F32) {
        const float* r = (const float*) row + 32 * c;
        for (int l = 0; l < 32; ++l) out[l] = r[l];
    } else if constexpr (T == T_F16) {
        const uint8_t* r = row + 64 * c;
        for (int l = 0; l < 32; ++l) out[l] = h2f(ld16(r + 2 * l));
    } else if constexpr (T == T_BF16) {
        const uint8_t* r = row + 64 * c;
        for (int l = 0; l < 32; ++l) out[l] = __uint_as_float((uint32_t) ld16(r + 2 * l) << 16);
    } else if constexpr (T == T_Q4_0) {
        // 18-byte block: fp16 d then 16 bytes of nibbles.  ggml packs values 0..15 into the LOW nibbles of qs[0..15]
        // and values 16..31 into the HIGH nibbles (dequantize_row_q4_0: y[j] = (qs[j]&0xF)-8, y[j+16] = (qs[j]>>4)-8),
        // not an even/odd interleave (that is the kv4 cell packing).  (q-8)*d as one multiply: bit-exact with the host.
        const uint8_t* b = row + 18 * c;
        const float d = h2f(ld16(b));
        for (int l = 0; l < 16; ++l) {
            out[l] = (float) ((b[2 + l] & 0x0F) - 8) * d;
            out[l + 16] = (float) ((b[2 + l] >> 4) - 8) * d;
        }
    } else if constexpr (T == T_Q8_0) {
        const uint8_t* b = row + 34 * c;
        const float d = h2f(ld16(b));
        const int8_t* q = (const int8_t*) (b + 2);
        for (int l = 0; l < 32; ++l) out[l] = d * (float) q[l];
    } else if constexpr (T == T_IQ2_XS) {
        // 74-byte superblock: d, 32 grid/sign entries, 8 packed scales; 32 values per c chunk
        const uint8_t* b = row + 74 * (c >> 3);
        const int ib = c & 7;
        const float d = h2f(ld16(b));
        const float db0 = d * (0.5f + (float) (b[66 + ib] & 0xF)) * 0.25f;
        const float db1 = d * (0.5f + (float) (b[66 + ib] >> 4)) * 0.25f;
        for (int g = 0; g < 4; ++g) {
            const uint16_t q = ld16(b + 2 + 2 * (4 * ib + g));
            const uint64_t grid = strata::nemochonk::iq::c_iq2xs_grid[q & 511];
            const uint8_t signs = strata::nemochonk::iq::c_ksigns_iq2xs[q >> 9];
            for (int j = 0; j < 8; ++j) {
                const float v = (float) ((grid >> (8 * j)) & 0xFF);
                out[8 * g + j] = (g < 2 ? db0 : db1) * v *
                                 ((signs & strata::nemochonk::iq::c_kmask_iq2xs[j]) ? -1.0f : 1.0f);
            }
        }
    } else if constexpr (T == T_Q2_K) {
        // 84-byte superblock: d, dmin, 16 (scale|min<<4) bytes, 64 bytes of 2-bit quants.
        // Within a 128-value half the byte index runs over l and l+16 at shift 2*j.
        const uint8_t* b = row + 84 * (c >> 3);
        const uint8_t* sc = b;              // the GGUF layout: scales, quants, then d / dmin
        const uint8_t* qs = b + 16;
        const float d = h2f(ld16(b + 80)), dmin = h2f(ld16(b + 82));
        for (int l = 0; l < 32; ++l) {
            const int e = 32 * c + l;
            const int n = (e >> 7) & 1, j = (e >> 5) & 3, h = (e >> 4) & 1, li = e & 15;
            const uint8_t s = sc[n * 8 + 2 * j + h];
            const int q = (qs[n * 32 + h * 16 + li] >> (2 * j)) & 3;
            out[l] = d * (float) (s & 0xF) * (float) q - dmin * (float) (s >> 4);
        }
    } else if constexpr (T == T_Q3_K) {
        // 110-byte superblock: d, hmask[32], qs[64] of 2-bit, 12 bytes packing 16 4-bit scales
        const uint8_t* b = row + 110 * (c >> 3);
        const uint8_t* hm = b;              // hmask, quants, packed scales, then d
        const uint8_t* qs = b + 32;
        const float d = h2f(ld16(b + 108));
        uint8_t sc[16];
        {
            const uint8_t* raw = b + 96;
            uint32_t a0, a1, a2;
            std::memcpy(&a0, raw, 4);
            std::memcpy(&a1, raw + 4, 4);
            std::memcpy(&a2, raw + 8, 4);
            uint32_t o[4];
            o[0] = (a0 & 0x0f0f0f0fu) | (((a2 >> 0) & 0x03030303u) << 4);
            o[1] = (a1 & 0x0f0f0f0fu) | (((a2 >> 2) & 0x03030303u) << 4);
            o[2] = ((a0 >> 4) & 0x0f0f0f0fu) | (((a2 >> 4) & 0x03030303u) << 4);
            o[3] = ((a1 >> 4) & 0x0f0f0f0fu) | (((a2 >> 6) & 0x03030303u) << 4);
            std::memcpy(sc, o, 16);
        }
        for (int l = 0; l < 32; ++l) {
            const int e = 32 * c + l;
            const int n = (e >> 7) & 1, j = (e >> 5) & 3, h = (e >> 4) & 1, li = e & 15;
            const int q2 = (qs[n * 32 + h * 16 + li] >> (2 * j)) & 3;
            const int q = (hm[h * 16 + li] & (1 << (n * 4 + j))) ? q2 : q2 - 4;
            out[l] = d * (float) (sc[n * 8 + 2 * j + h] - 32) * (float) q;
        }
    } else if constexpr (T == T_Q4_K) {
        const uint8_t* b = row + 144 * (c >> 3);
        const int j = c & 7;
        const float d = h2f(ld16(b)), dmin = h2f(ld16(b + 2));
        int sc, m;
        scale_min_k4(j, b + 4, sc, m);
        const float d1 = d * (float) sc, m1 = dmin * (float) m;
        const uint8_t* qs = b + 16 + 32 * (j >> 1);
        for (int l = 0; l < 32; ++l) out[l] = d1 * (float) ((j & 1) ? (qs[l] >> 4) : (qs[l] & 0xF)) - m1;
    } else if constexpr (T == T_Q5_K) {
        const uint8_t* b = row + 176 * (c >> 3);
        const int j = c & 7;
        const float d = h2f(ld16(b)), dmin = h2f(ld16(b + 2));
        int sc, m;
        scale_min_k4(j, b + 4, sc, m);
        const float d1 = d * (float) sc, m1 = dmin * (float) m;
        const uint8_t* qh = b + 16;
        const uint8_t* qs = b + 48 + 32 * (j >> 1);
        for (int l = 0; l < 32; ++l) {
            const int q = ((j & 1) ? (qs[l] >> 4) : (qs[l] & 0xF)) + ((qh[l] >> j) & 1 ? 16 : 0);
            out[l] = d1 * (float) q - m1;
        }
    } else if constexpr (T == T_Q6_K) {
        const uint8_t* b = row + 210 * (c >> 3);
        const int j = c & 7, n = j >> 2, r = j & 3;
        const uint8_t* ql = b + 64 * n;
        const uint8_t* qh = b + 128 + 32 * n;
        const int8_t* sc = (const int8_t*) (b + 192) + 8 * n;
        const float d = h2f(ld16(b + 208));
        for (int l = 0; l < 32; ++l) {
            const int is = l / 16;
            int q;
            if (r == 0) q = (ql[l] & 0xF) | (((qh[l] >> 0) & 3) << 4);
            else if (r == 1) q = (ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4);
            else if (r == 2) q = (ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4);
            else q = (ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4);
            out[l] = d * (float) sc[is + 2 * r] * (float) (q - 32);
        }
    } else if constexpr (T == T_IQ4_XS) {
        // block 136 bytes: d (f16), scales_h (u16), scales_l[4], qs[128]; one block is 256 values (8 chunks of 32)
        const uint8_t* b = row + 136 * (c >> 3);
        const int ib = c & 7;
        const float d = h2f(ld16(b));
        const uint16_t scales_h = ld16(b + 2);
        const uint8_t* scales_l = b + 4;
        const uint8_t* qs = b + 8 + 16 * ib;
        const int ls = ((scales_l[ib / 2] >> (4 * (ib % 2))) & 0xf) | (((scales_h >> (2 * ib)) & 3) << 4);
        const float dl = d * (float) (ls - 32);
        for (int j = 0; j < 16; ++j) {
            out[j] = dl * (float) kvalues_iq4nl[qs[j] & 0xf];
            out[j + 16] = dl * (float) kvalues_iq4nl[qs[j] >> 4];
        }
    }
}

__device__ float block_sum(float v, float* sh) {
    sh[threadIdx.x] = v;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if ((int) threadIdx.x < s) sh[threadIdx.x] += sh[threadIdx.x + s];
        __syncthreads();
    }
    const float r = sh[0];
    __syncthreads();
    return r;
}

constexpr int kThreads = 128;

/// y[o] = W[o] . x for row o (grid.x = n_out): one block per row.
template <int T>
__global__ void k_gemv(const uint8_t* W, size_t row_bytes, int n_in, const float* x, float* y, int n_out) {
    (void) n_out;   // grid.x is n_out; the kernel never indexes past it
    __shared__ float sh[kThreads];
    const int o = blockIdx.x;
    const uint8_t* row = W + (size_t) o * row_bytes;
    float acc = 0.f, v[32];
    for (int c = threadIdx.x; c < n_in / 32; c += blockDim.x) {
        deq32<T>(row, c, v);
        const float* xc = x + 32 * c;
        for (int l = 0; l < 32; ++l) acc += v[l] * xc[l];
    }
    acc = block_sum(acc, sh);
    if (threadIdx.x == 0) y[o] = acc;
}

constexpr int kGemvR = 8;    // output rows per block in the batched form
constexpr int kGemvT = 64;   // tokens per block: a weight row is dequantized once for this many of them

/// y[t][o] = W[o] . x[t], x laid out [nt][n_in], y [nt][n_out]: the same arithmetic as k_gemv, one dequant per row
/// per token tile (grid = ceil(nt / kGemvT) x ceil(n_out / kGemvR), 256 threads = 8 rows x 32 tokens, two tokens each).
template <int T>
__global__ void k_gemm(const uint8_t* W, size_t row_bytes, int n_in, const float* x, float* y, int n_out, int nt) {
    __shared__ float sa[kGemvR][32];
    __shared__ float sb[kGemvT][32];
    const int o0 = blockIdx.y * kGemvR, t0 = blockIdx.x * kGemvT;
    const int lane = threadIdx.x, r = lane >> 5, t = lane & 31;
    const int nr = min(kGemvR, n_out - o0), ntile = min(kGemvT, nt - t0);
    float acc0 = 0.f, acc1 = 0.f;
    for (int c = 0; c < n_in / 32; ++c) {
        if (lane < nr) deq32<T>(W + (size_t) (o0 + lane) * row_bytes, c, sa[lane]);
        for (int i = lane; i < kGemvT * 32; i += 256)
            sb[i >> 5][i & 31] = (t0 + (i >> 5) < nt) ? __ldg(x + (size_t) (t0 + (i >> 5)) * n_in + 32 * c + (i & 31)) : 0.f;
        __syncthreads();
        const float* ar = sa[r];
        if (t < ntile) {
            const float* b0 = sb[t];
            for (int l = 0; l < 32; ++l) acc0 += ar[l] * b0[l];
        }
        if (t + 32 < ntile) {
            const float* b1 = sb[t + 32];
            for (int l = 0; l < 32; ++l) acc1 += ar[l] * b1[l];
        }
        __syncthreads();
    }
    if (r < nr) {
        if (t < ntile) y[(size_t) (t0 + t) * n_out + o0 + r] = acc0;
        if (t + 32 < ntile) y[(size_t) (t0 + t + 32) * n_out + o0 + r] = acc1;
    }
}

/// x as int8 with a scale per 32 values, for the dp4a gemv (grid = n / 32 blocks of 32 threads).
__global__ void k_quant_x(const float* x, int8_t* q, float* dx, int n) {
    (void) n;   // grid.x covers the chunks
    const int c = blockIdx.x;
    float amax = 0.f;
    for (int i = threadIdx.x; i < 32; i += blockDim.x) amax = fmaxf(amax, fabsf(x[(size_t) c * 32 + i]));
    for (int s = 16; s; s >>= 1) amax = fmaxf(amax, __shfl_down_sync(0xffffffffu, amax, s));
    amax = __shfl_sync(0xffffffffu, amax, 0);
    const float d = amax / 127.f;
    if (threadIdx.x == 0) dx[c] = d;
    for (int i = threadIdx.x; i < 32; i += blockDim.x)
        q[(size_t) c * 32 + i] = (int8_t) (d > 0.f ? lrintf(x[(size_t) c * 32 + i] * (127.f / amax)) : 0.f);
}

/// y[o] = W[o] . x for IQ4_XS, the int8 dot (dp4a): one warp per row, eight rows a block, so every lane walks
/// several chunks and the reads overlap.  grid = ceil(n_out / 8), 256 threads.
constexpr int kGemvRows = 16;
__global__ void k_gemv_iq4(const uint8_t* W, size_t row_bytes, int n_in, const int8_t* xq, const float* dx, float* y,
                           int n_out, int rp) {
    const int rowi = blockIdx.x * kGemvRows + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (rowi >= n_out) return;
    const uint8_t* row = W + (size_t) rowi * row_bytes;
    float acc = 0.f;
    for (int c = lane; c < n_in / 32; c += 32) {
        const int ib = c & 7;
        const uint8_t* hb = rp ? row + n_in / 2 + 8 * (c >> 3) : row + 136 * (c >> 3);
        const float dl = h2f(ld16(hb)) *
                         (float) ((((hb[4 + ib / 2] >> (4 * (ib & 1))) & 0xf) | (((ld16(hb + 2) >> (2 * ib)) & 3) << 4)) - 32);
        uint32_t qw[4];
        if (rp) {   // the row-split repack: every chunk starts on a 16-byte boundary
            const uint4 qv = __ldg((const uint4*) (row + 16 * c));
            qw[0] = qv.x, qw[1] = qv.y, qw[2] = qv.z, qw[3] = qv.w;
        } else {
            const uint8_t* qs = hb + 8 + 16 * ib;   // the block is 136 bytes, so only 8-byte aligned
            const uint2 q0 = __ldg((const uint2*) qs), q1 = __ldg((const uint2*) qs + 1);
            qw[0] = q0.x, qw[1] = q0.y, qw[2] = q1.x, qw[3] = q1.y;
        }
        int8_t wv[32];
        for (int j = 0; j < 16; ++j) {
            const uint8_t qb = (uint8_t) (qw[j >> 2] >> (8 * (j & 3)));
            wv[j] = kvalues_iq4nl[qb & 0xf];
            wv[j + 16] = kvalues_iq4nl[qb >> 4];
        }
        const uint32_t* ww = (const uint32_t*) wv;
        const uint32_t* xw = (const uint32_t*) (xq + (size_t) c * 32);
        int s0 = 0, s1 = 0, s2 = 0, s3 = 0;
        s0 = __dp4a((int) ww[0], (int) xw[0], s0);
        s1 = __dp4a((int) ww[1], (int) xw[1], s1);
        s2 = __dp4a((int) ww[2], (int) xw[2], s2);
        s3 = __dp4a((int) ww[3], (int) xw[3], s3);
        s0 = __dp4a((int) ww[4], (int) xw[4], s0);
        s1 = __dp4a((int) ww[5], (int) xw[5], s1);
        s2 = __dp4a((int) ww[6], (int) xw[6], s2);
        s3 = __dp4a((int) ww[7], (int) xw[7], s3);
        acc += dl * dx[c] * (float) ((s0 + s1) + (s2 + s3));
    }
    for (int s = 16; s; s >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, s);
    if (lane == 0) y[rowi] = acc;
}
/// The same for Q6_K (the output projection): scales per 16 values, so two scaled int8 dots per chunk.
__global__ void k_gemv_q6(const uint8_t* W, size_t row_bytes, int n_in, const int8_t* xq, const float* dx, float* y,
                          int n_out) {
    const int rowi = blockIdx.x * kGemvRows + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (rowi >= n_out) return;
    const uint8_t* row = W + (size_t) rowi * row_bytes;
    float acc = 0.f;
    for (int c = lane; c < n_in / 32; c += 32) {
        const uint8_t* b = row + 210 * (c >> 3);
        const int j = c & 7, n = j >> 2, r = j & 3;
        const uint8_t* ql = b + 64 * n;
        const uint8_t* qh = b + 128 + 32 * n;
        const int8_t* sc = (const int8_t*) (b + 192) + 8 * n;
        const float d = h2f(ld16(b + 208));
        int8_t wv[32];
        for (int l = 0; l < 32; ++l) {
            int q;
            if (r == 0) q = (ql[l] & 0xF) | (((qh[l] >> 0) & 3) << 4);
            else if (r == 1) q = (ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4);
            else if (r == 2) q = (ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4);
            else q = (ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4);
            wv[l] = (int8_t) (q - 32);
        }
        const uint32_t* ww = (const uint32_t*) wv;
        const uint32_t* xw = (const uint32_t*) (xq + (size_t) c * 32);
        int a0 = 0, a1 = 0, b0 = 0, b1 = 0;
        a0 = __dp4a((int) ww[0], (int) xw[0], a0);
        a1 = __dp4a((int) ww[1], (int) xw[1], a1);
        a0 = __dp4a((int) ww[2], (int) xw[2], a0);
        a1 = __dp4a((int) ww[3], (int) xw[3], a1);
        b0 = __dp4a((int) ww[4], (int) xw[4], b0);
        b1 = __dp4a((int) ww[5], (int) xw[5], b1);
        b0 = __dp4a((int) ww[6], (int) xw[6], b0);
        b1 = __dp4a((int) ww[7], (int) xw[7], b1);
        acc += d * dx[c] * ((float) sc[2 * r] * (float) (a0 + a1) + (float) sc[2 * r + 1] * (float) (b0 + b1));
    }
    for (int s = 16; s; s >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, s);
    if (lane == 0) y[rowi] = acc;
}

template <int T> __global__ void k_row(const uint8_t* W, size_t row_bytes, int row, int n, float* out) {
    const uint8_t* r = W + (size_t) row * row_bytes;
    for (int c = blockIdx.x * blockDim.x + threadIdx.x; c < n / 32; c += gridDim.x * blockDim.x) deq32<T>(r, c, out + 32 * c);
}

/// y = x / sqrt(mean(x^2) + eps) * w, per group of n (grid = groups); w (length n) may be null.
__global__ void k_rms(const float* x, const float* w, float* y, int n, float eps) {
    __shared__ float sh[kThreads];
    const float* xg = x + (size_t) blockIdx.x * n;
    float* yg = y + (size_t) blockIdx.x * n;
    float s = 0.f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) s += xg[i] * xg[i];
    s = block_sum(s, sh);
    const float r = 1.0f / sqrtf(s / (float) n + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) yg[i] = xg[i] * r * (w ? w[i] : 1.0f);
}

__device__ __forceinline__ float silu(float v) { return v / (1.0f + expf(-v)); }
__device__ __forceinline__ float sigm(float v) { return 1.0f / (1.0f + expf(-v)); }

/// Per-head RMS norm on q or k (grid = heads): q/k are written in place.
__global__ void k_qk_norm(float* qk, const float* w, int D, float eps) {
    __shared__ float sh[kThreads];
    float* h = qk + (size_t) blockIdx.x * D;
    float s = 0.f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) s += h[i] * h[i];
    s = block_sum(s, sh);
    const float r = 1.0f / sqrtf(s / (float) D + eps);
    for (int i = threadIdx.x; i < D; i += blockDim.x) h[i] *= r * w[i];
}

/// NORM (adjacent-pair) RoPE over the first n_rot dims, in place, per head (grid = heads).
__global__ void k_rope(float* qk, int D, int n_rot, int pos, float base) {
    float* h = qk + (size_t) blockIdx.x * D;
    const int half = n_rot / 2;
    if ((int) threadIdx.x < half) {
        const int i = threadIdx.x;
        const float theta = (float) pos * powf(base, -2.0f * (float) i / (float) n_rot);
        const float cs = cosf(theta), sn = sinf(theta);
        const int a_i = 2 * i, b_i = 2 * i + 1;
        const float a = h[a_i], b = h[b_i];
        h[a_i] = a * cs - b * sn;
        h[b_i] = a * sn + b * cs;
    }
}

/// k and v of this position into the cache.
__global__ void k_append(float* kc, float* vc, const float* k, const float* v, int pos, int ctx, int HKV, int D) {
    (void) ctx;   // the cache is indexed by position, not bounded here
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= HKV * D) return;
    ((float*) kc)[(size_t) pos * HKV * D + i] = k[i];
    ((float*) vc)[(size_t) pos * HKV * D + i] = v[i];
}

/// The same, half width (--kv fp16).
__global__ void k_append16(__half* kc, __half* vc, const float* k, const float* v, int pos, int HKV, int D) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= HKV * D) return;
    kc[(size_t) pos * HKV * D + i] = __float2half(k[i]);
    vc[(size_t) pos * HKV * D + i] = __float2half(v[i]);
}

/// Per-head RMS norm on q or k, for the rows of a batched prefill (grid = heads x rows): written in place.
__global__ void k_qk_norm_b(float* qk, const float* w, int D, int H, float eps) {
    __shared__ float sh[kThreads];
    const int h = blockIdx.x, t = blockIdx.y;
    float* hd = qk + ((size_t) t * H + h) * D;
    float s = 0.f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) s += hd[i] * hd[i];
    s = block_sum(s, sh);
    const float r = 1.0f / sqrtf(s / (float) D + eps);
    for (int i = threadIdx.x; i < D; i += blockDim.x) hd[i] *= r * w[i];
}

/// NORM (adjacent-pair) RoPE over the first n_rot dims, in place, per head of each row (grid = heads x rows).
__global__ void k_rope_b(float* qk, int D, int n_rot, int H, int pos0, float base) {
    const int t = blockIdx.y;
    float* h = qk + ((size_t) t * H + blockIdx.x) * D;
    const int half = n_rot / 2;
    if ((int) threadIdx.x < half) {
        const int i = threadIdx.x;
        const float theta = (float) (pos0 + t) * powf(base, -2.0f * (float) i / (float) n_rot);
        const float cs = cosf(theta), sn = sinf(theta);
        const int a_i = 2 * i, b_i = 2 * i + 1;
        const float a = h[a_i], b = h[b_i];
        h[a_i] = a * cs - b * sn;
        h[b_i] = a * sn + b * cs;
    }
}

/// The rows of a batched prefill into the cache (grid = vectors x rows); a ring is the window cache's cells.
__global__ void k_append16_b(__half* kc, __half* vc, const float* k, const float* v, int pos0, int HKV, int D, int ring) {
    const int t = blockIdx.y, i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= HKV * D) return;
    const int pos0t = pos0 + t;
    const size_t cell = (size_t) (ring ? pos0t % ring : pos0t) * HKV * D + i;
    kc[cell] = __float2half(k[(size_t) t * HKV * D + i]);
    vc[cell] = __float2half(v[(size_t) t * HKV * D + i]);
}

/// The same, full width.
template <int Dummy = 0>
__global__ void k_append_b(float* kc, float* vc, const float* k, const float* v, int pos0, int HKV, int D, int ring) {
    const int t = blockIdx.y, i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= HKV * D) return;
    const int pos0t = pos0 + t;
    const size_t cell = (size_t) (ring ? pos0t % ring : pos0t) * HKV * D + i;
    kc[cell] = k[(size_t) t * HKV * D + i];
    vc[cell] = v[(size_t) t * HKV * D + i];
}

constexpr int kTile = 4096;   // scores per pass: a row is read in tiles of this many positions (online softmax)

__device__ float block_max(float v, float* sh) {
    sh[threadIdx.x] = v;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if ((int) threadIdx.x < s) sh[threadIdx.x] = fmaxf(sh[threadIdx.x], sh[threadIdx.x + s]);
        __syncthreads();
    }
    const float r = sh[0];
    __syncthreads();
    return r;
}

/// softmax(q k^T * scale) v for one query head per block (GQA: KV head = head / (H / HKV)) over [p0, pos],
/// times sigmoid(gate).  A row longer than kTile runs online (flash) over tiles; a row that fits one tile is the
/// plain softmax, in the same arithmetic order.  A ring is the window cache's cell count (a position lives at
/// p % ring); 0 reads linearly.
__global__ void k_attn(const float* q, const float* kc, const float* vc, const float* gate, float* out, int H, int HKV,
                       int D, int pos, int p0, int ctx, int ring, float scale) {
    (void) ctx;   // the cache is indexed by position, not bounded here
    extern __shared__ float sc[];   // one tile of scores
    __shared__ float sh[kThreads];
    const int h = blockIdx.x, kvh = h / (H / HKV);
    const float* qh = q + (size_t) h * D;
    const int n_pos = pos + 1 - p0;
    const bool has = (int) threadIdx.x < D;
    float m = -INFINITY, l = 0.f, a = 0.f;   // the running max, the running denominator, this thread's output element
    for (int beg = 0; beg < n_pos; beg += kTile) {
        const int n = min(kTile, n_pos - beg);
        for (int p = threadIdx.x; p < n; p += blockDim.x) {
            const int c = ring ? (p0 + beg + p) % ring : p0 + beg + p;
            const float* kp = kc + ((size_t) c * HKV + kvh) * D;
            float s = 0.f;
            for (int i = 0; i < D; ++i) s += qh[i] * kp[i];
            sc[p] = s * scale;
        }
        __syncthreads();
        float mx = -INFINITY;
        for (int p = threadIdx.x; p < n; p += blockDim.x) mx = fmaxf(mx, sc[p]);
        mx = block_max(mx, sh);
        const float nm = fmaxf(m, mx), corr = expf(m - nm);
        float sum = 0.f;
        for (int p = threadIdx.x; p < n; p += blockDim.x) {
            sc[p] = expf(sc[p] - nm);
            sum += sc[p];
        }
        sum = block_sum(sum, sh);
        if (has) {
            a *= corr;
            for (int p = 0; p < n; ++p)
                a += sc[p] * vc[((size_t) (ring ? (p0 + beg + p) % ring : p0 + beg + p) * HKV + kvh) * D + threadIdx.x];
        }
        l = l * corr + sum;
        m = nm;
        __syncthreads();
    }
    if (has) out[(size_t) h * D + threadIdx.x] = a / l * sigm(gate[(size_t) h * D + threadIdx.x]);
}

__global__ void k_attn16(const float* q, const __half* kc, const __half* vc, const float* gate, float* out, int H,
                         int HKV, int D, int pos, int p0, int ctx, int ring, float scale) {
    (void) ctx;   // the cache is indexed by position, not bounded here
    extern __shared__ float sc[];
    __shared__ float sh[kThreads];
    const int h = blockIdx.x, kvh = h / (H / HKV);
    const float* qh = q + (size_t) h * D;
    const int n_pos = pos + 1 - p0;
    const bool has = (int) threadIdx.x < D;
    float m = -INFINITY, l = 0.f, a = 0.f;
    for (int beg = 0; beg < n_pos; beg += kTile) {
        const int n = min(kTile, n_pos - beg);
        for (int p = threadIdx.x; p < n; p += blockDim.x) {
            const int c = ring ? (p0 + beg + p) % ring : p0 + beg + p;
            const __half* kp = kc + ((size_t) c * HKV + kvh) * D;
            float s = 0.f;
            for (int i = 0; i < D; ++i) s += qh[i] * __half2float(kp[i]);
            sc[p] = s * scale;
        }
        __syncthreads();
        float mx = -INFINITY;
        for (int p = threadIdx.x; p < n; p += blockDim.x) mx = fmaxf(mx, sc[p]);
        mx = block_max(mx, sh);
        const float nm = fmaxf(m, mx), corr = expf(m - nm);
        float sum = 0.f;
        for (int p = threadIdx.x; p < n; p += blockDim.x) {
            sc[p] = expf(sc[p] - nm);
            sum += sc[p];
        }
        sum = block_sum(sum, sh);
        if (has) {
            a *= corr;
            for (int p = 0; p < n; ++p)
                a += sc[p] * __half2float(
                                vc[((size_t) (ring ? (p0 + beg + p) % ring : p0 + beg + p) * HKV + kvh) * D + threadIdx.x]);
        }
        l = l * corr + sum;
        m = nm;
        __syncthreads();
    }
    if (has) out[(size_t) h * D + threadIdx.x] = a / l * sigm(gate[(size_t) h * D + threadIdx.x]);
}

/// The batched form of k_attn / k_attn16: grid = heads x rows, the row's own position pos0 + blockIdx.y, its window
/// edge from swa (0 = full attention).
__device__ __forceinline__ float kv_ld(const float& v) { return v; }
__device__ __forceinline__ float kv_ld(const __half& v) { return __half2float(v); }

// ---- q8 KV (--kv q8): int8 values with one fp16 scale per 32, a position's cell is q[HKV*D] then the scales, so
// 272 bytes at HKV 2 / D 128 (half of fp16), and 200k+ positions fit beside the resident model.
__host__ __device__ __forceinline__ int kv8_stride(int HKV, int D) { return HKV * D + (HKV * D / 32) * 2; }

// Split-KV GQA-16 targets the Muse attention shape exactly (32 heads over 2 KV heads at width 128); 0 disables it.
__host__ __device__ __forceinline__ int kv_splits_max(int H, int HKV, int D) {
    return (H == 32 && HKV == 2 && D == 128) ? 64 : 0;
}

inline bool kv_split_enabled(int H, int HKV, int D) {
    static const bool on = [] {
        const char* e = std::getenv("MUSE_KV_SPLIT");
        return e == nullptr || (*e && *e != '0');
    }();
    return on && kv_splits_max(H, HKV, D) > 0;
}
__device__ __forceinline__ float kv8_ld(const int8_t* cell, int nv, int i) {
    return (float) cell[i] * __half2float(((const __half*) (cell + nv))[i >> 5]);
}

/// k and v of this position into a q8 cell (pos is the cell index, grid = HKV * D / 32).
__global__ void k_append8(int8_t* kc, int8_t* vc, const float* k, const float* v, int pos, int HKV, int D) {
    const int g = blockIdx.x, lane = threadIdx.x, nv = HKV * D;
    int8_t* cell;
    const float* src;
    for (int half = 0; half < 2; ++half) {   // K then V
        cell = half ? vc : kc;
        src = half ? v : k;
        cell += (size_t) pos * kv8_stride(HKV, D);
        const float x = src[(size_t) g * 32 + lane];
        float ax = fabsf(x);
#pragma unroll
        for (int o = 16; o; o >>= 1) ax = fmaxf(ax, __shfl_xor_sync(0xffffffffu, ax, o));
        const float d = fmaxf(ax, 1e-8f) / 127.f;
        cell[g * 32 + lane] = (int8_t) lrintf(x / d);
        if (lane == 0) ((__half*) (cell + nv))[g] = __float2half(d);
    }
}

/// The same for the rows of a batched prefill (grid = HKV * D / 32 x rows).
__global__ void k_append8_b(int8_t* kc, int8_t* vc, const float* k, const float* v, int pos0, int HKV, int D, int ring) {
    const int g = blockIdx.x, lane = threadIdx.x, t = blockIdx.y, nv = HKV * D;
    const int pos = pos0 + t;
    int8_t* cell;
    const float* src;
    for (int half = 0; half < 2; ++half) {
        cell = (half ? vc : kc) + (size_t) (ring ? pos % ring : pos) * kv8_stride(HKV, D);
        src = (half ? v : k) + (size_t) t * nv;
        const float x = src[(size_t) g * 32 + lane];
        float ax = fabsf(x);
#pragma unroll
        for (int o = 16; o; o >>= 1) ax = fmaxf(ax, __shfl_xor_sync(0xffffffffu, ax, o));
        const float d = fmaxf(ax, 1e-8f) / 127.f;
        cell[g * 32 + lane] = (int8_t) lrintf(x / d);
        if (lane == 0) ((__half*) (cell + nv))[g] = __float2half(d);
    }
}

/// k_attn16 for the q8 cache.
__global__ void k_attn8(const float* q, const int8_t* kc, const int8_t* vc, const float* gate, float* out, int H,
                        int HKV, int D, int pos, int p0, int ctx, int ring, float scale) {
    (void) ctx;   // the cache is indexed by position, not bounded here
    extern __shared__ float sc[];
    __shared__ float sh[kThreads];
    const int h = blockIdx.x, kvh = h / (H / HKV), nv = HKV * D;
    const float* qh = q + (size_t) h * D;
    const int n_pos = pos + 1 - p0;
    const bool has = (int) threadIdx.x < D;
    float m = -INFINITY, l = 0.f, a = 0.f;
    for (int beg = 0; beg < n_pos; beg += kTile) {
        const int n = min(kTile, n_pos - beg);
        for (int p = threadIdx.x; p < n; p += blockDim.x) {
            const int c = ring ? (p0 + beg + p) % ring : p0 + beg + p;
            const int8_t* kp = kc + (size_t) c * kv8_stride(HKV, D);
            float s = 0.f;
            for (int i = 0; i < D; ++i) s += qh[i] * kv8_ld(kp, nv, kvh * D + i);
            sc[p] = s * scale;
        }
        __syncthreads();
        float mx = -INFINITY;
        for (int p = threadIdx.x; p < n; p += blockDim.x) mx = fmaxf(mx, sc[p]);
        mx = block_max(mx, sh);
        const float nm = fmaxf(m, mx), corr = expf(m - nm);
        float sum = 0.f;
        for (int p = threadIdx.x; p < n; p += blockDim.x) {
            sc[p] = expf(sc[p] - nm);
            sum += sc[p];
        }
        sum = block_sum(sum, sh);
        if (has) {
            a *= corr;
            for (int p = 0; p < n; ++p)
                a += sc[p] * kv8_ld(vc + (size_t) (ring ? (p0 + beg + p) % ring : p0 + beg + p) * kv8_stride(HKV, D),
                                   nv, kvh * D + (int) threadIdx.x);
        }
        l = l * corr + sum;
        m = nm;
        __syncthreads();
    }
    if (has) out[(size_t) h * D + threadIdx.x] = a / l * sigm(gate[(size_t) h * D + threadIdx.x]);
}

/// k_attn_b for the q8 cache.
__global__ void k_attn8_b(const float* q, const int8_t* kc, const int8_t* vc, const float* gate, float* out, int H,
                          int HKV, int D, int pos0, int swa, int ring, float scale) {
    extern __shared__ float sc[];
    __shared__ float sh[kThreads];
    const int h = blockIdx.x, t = blockIdx.y, kvh = h / (H / HKV), nv = HKV * D;
    const int pos = pos0 + t;
    const int p0 = swa && pos + 1 > swa ? pos + 1 - swa : 0;
    const float* qh = q + ((size_t) t * H + h) * D;
    const int n_pos = pos + 1 - p0;
    const bool has = (int) threadIdx.x < D;
    float m = -INFINITY, l = 0.f, a = 0.f;
    for (int beg = 0; beg < n_pos; beg += kTile) {
        const int n = min(kTile, n_pos - beg);
        for (int p = threadIdx.x; p < n; p += blockDim.x) {
            const int c = ring ? (p0 + beg + p) % ring : p0 + beg + p;
            const int8_t* kp = kc + (size_t) c * kv8_stride(HKV, D);
            float s = 0.f;
            for (int i = 0; i < D; ++i) s += qh[i] * kv8_ld(kp, nv, kvh * D + i);
            sc[p] = s * scale;
        }
        __syncthreads();
        float mx = -INFINITY;
        for (int p = threadIdx.x; p < n; p += blockDim.x) mx = fmaxf(mx, sc[p]);
        mx = block_max(mx, sh);
        const float nm = fmaxf(m, mx), corr = expf(m - nm);
        float sum = 0.f;
        for (int p = threadIdx.x; p < n; p += blockDim.x) {
            sc[p] = expf(sc[p] - nm);
            sum += sc[p];
        }
        sum = block_sum(sum, sh);
        if (has) {
            a *= corr;
            for (int p = 0; p < n; ++p)
                a += sc[p] * kv8_ld(vc + (size_t) (ring ? (p0 + beg + p) % ring : p0 + beg + p) * kv8_stride(HKV, D),
                                   nv, kvh * D + (int) threadIdx.x);
        }
        l = l * corr + sum;
        m = nm;
        __syncthreads();
    }
    if (has) out[((size_t) t * H + h) * D + threadIdx.x] = a / l * sigm(gate[((size_t) t * H + h) * D + threadIdx.x]);
}

/// A whole warp per position of the q8 cache (32 lanes x 4 values): the score is one full-warp shuffle reduce,
/// where k_attn8 has each of its 128 threads load all D values of the position itself.
__device__ __forceinline__ float lane_sum(float v) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
    return __shfl_sync(0xffffffffu, v, 0);
}

/// One query head and row per block (grid = heads x rows), eight warps scoring positions independently. Each lane owns
/// four adjacent values of this model's 128-wide head. Decode has one implicit row. Per-warp online softmax states are
/// merged with log-sum-exp rescaling; raw accumulators cannot be summed across different softmax normalizations.
__global__ void k_attn8_w(const float* q, const int8_t* kc, const int8_t* vc, const float* gate, float* out, int H,
                          int HKV, int D, int pos0, int swa, int ring, float scale) {
    constexpr int kWarps = 8, kWidth = 128;
    const int h = blockIdx.x, t = blockIdx.y, kvh = h / (H / HKV), nv = HKV * D;
    const int pos = pos0 + t;
    const int p0 = swa && pos + 1 > swa ? pos + 1 - swa : 0;
    const size_t qoff = ((size_t) t * H + h) * D;
    const float* qh = q + qoff;
    const int n_pos = pos + 1 - p0;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    float qv[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) qv[j] = qh[4 * lane + j];
    float l = 0.f, m = -INFINITY, a[4] = {0.f, 0.f, 0.f, 0.f};
    for (int p = warp; p < n_pos; p += kWarps) {
        const int c = ring ? (p0 + p) % ring : p0 + p;
        const int8_t* kcell = kc + (size_t) c * kv8_stride(HKV, D);
        const int8_t* kp = kcell + kvh * D;
        float d = 0.f;
#pragma unroll
        for (int j = 0; j < 4; ++j) d += qv[j] * (float) (int8_t) kp[4 * lane + j];
        const int g = (kvh * D + 4 * lane) >> 5;
        // A q8 scale covers 32 values (eight lanes), so it must be applied before the cross-lane reduction.
        const float ks = __half2float(((const __half*) (kcell + nv))[g]);
        const float s = lane_sum(d * ks) * scale;
        const float nm = fmaxf(m, s), corr = expf(m - nm), e = expf(s - nm);
        l = l * corr + e;
        m = nm;
        const int8_t* vcell = vc + (size_t) c * kv8_stride(HKV, D);
        const int8_t* vp = vcell + kvh * D;
        const float vs = __half2float(((const __half*) (vcell + nv))[g]);
#pragma unroll
        for (int j = 0; j < 4; ++j) a[j] = a[j] * corr + e * (float) (int8_t) vp[4 * lane + j] * vs;
    }
    __shared__ float sh[kWarps][kWidth], sm[kWarps], sl[kWarps], sw[kWarps];
#pragma unroll
    for (int j = 0; j < 4; ++j) sh[warp][4 * lane + j] = a[j];
    if (lane == 0) {
        sm[warp] = m;
        sl[warp] = l;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float mx = sm[0], denom = 0.f;
#pragma unroll
        for (int w = 1; w < kWarps; ++w) mx = fmaxf(mx, sm[w]);
#pragma unroll
        for (int w = 0; w < kWarps; ++w) {
            sw[w] = expf(sm[w] - mx);
            denom += sl[w] * sw[w];
        }
        sl[0] = denom;
    }
    __syncthreads();
    if (threadIdx.x < kWidth) {
        const int d = threadIdx.x;
        float v = 0.f;
#pragma unroll
        for (int w = 0; w < kWarps; ++w) v += sh[w][d] * sw[w];
        out[qoff + d] = v / sl[0] * sigm(gate[qoff + d]);
    }
}

// Split-KV GQA-16 for the Q8_0 cache, ported from the glimmer subtree (cobra91). Stage 1 splits the
// window across blocks and publishes each split's online-softmax state; stage 2 merges the splits. This is
// the decode attention the pulled engine measured ~30% faster at shallow context.

// Split-KV + GQA-16 Q8_0 attention (Stage 1).
// Grid:  (n_kv, (T + 3) / 4, num_splits)   Block: 256 (8 warps)
// Each warp owns 2 query heads x 4 rows = 8 query vectors; all 8 warps share K/V via SMEM.
__global__ void __launch_bounds__(256) k_gqa_attention_q8_split_s1(
    const float* __restrict__ q,
    const int8_t* __restrict__ cache_k8, const int8_t* __restrict__ cache_v8,
    float* __restrict__ part_o, float* __restrict__ part_m, float* __restrict__ part_l,
    int pos0, int T, int n_head, int n_kv, int head_dim,
    int sw_win, int ring, bool causal, float scale, int num_splits) {
    constexpr int kWarps = 8, kWidth = 128, kRowTile = 4, kHeadsPerWarp = 2, kTileP = 16;
    const int kvh  = blockIdx.x;
    const int row0 = blockIdx.y * kRowTile;
    const int sp   = blockIdx.z;
    const int tile_r = min(kRowTile, T - row0);
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int nv = n_kv * head_dim; // 256
    const int stride = kv8_stride(n_kv, head_dim); // 272 (16-B aligned)
    const int min_end_p = causal ? (pos0 + row0 + 1) : pos0;
    const int max_end_p = causal ? (pos0 + row0 + tile_r) : pos0;
    const int min_p0 = (sw_win > 0 && min_end_p > sw_win) ? (min_end_p - sw_win) : 0;
    const int n_pos_tile = max(0, max_end_p - min_p0);
    const int chunk_sz = (n_pos_tile + num_splits - 1) / num_splits;
    const int sp_start = sp * chunk_sz;
    const int sp_end   = min(sp_start + chunk_sz, n_pos_tile);

    // Empty split fast-exit (CUDA Graph safe): publish -INF / 0 for Stage 2.
    if (sp_start >= sp_end) {
        if (lane == 0) {
#pragma unroll
            for (int hq = 0; hq < kHeadsPerWarp; ++hq) {
                const int h = kvh * 16 + warp * kHeadsPerWarp + hq;
#pragma unroll
                for (int r = 0; r < kRowTile; ++r) {
                    if (r < tile_r) {
                        const size_t ml_off = (static_cast<size_t>(row0 + r) * n_head + h) * num_splits + sp;
                        part_m[ml_off] = -INFINITY;
                        part_l[ml_off] = 0.0f;
                    }
                }
            }
        }
        return;
    }

    float qv[kHeadsPerWarp][kRowTile][4];
    float acc[kHeadsPerWarp][kRowTile][4];
    float m[kHeadsPerWarp][kRowTile];
    float ls[kHeadsPerWarp][kRowTile];
#pragma unroll
    for (int hq = 0; hq < kHeadsPerWarp; ++hq) {
        const int h = kvh * 16 + warp * kHeadsPerWarp + hq;
#pragma unroll
        for (int r = 0; r < kRowTile; ++r) {
            m[hq][r] = -INFINITY;
            ls[hq][r] = 0.0f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                qv[hq][r][j] = (r < tile_r)
                    ? q[(static_cast<size_t>(row0 + r) * n_head + h) * kWidth + 4 * lane + j]
                    : 0.0f;
                acc[hq][r][j] = 0.0f;
            }
        }
    }

    // 16 KiB total SMEM (no bank conflicts on float4 loads across lanes).
    __shared__ __align__(16) float s_k[kTileP][kWidth];
    __shared__ __align__(16) float s_v[kTileP][kWidth];

    const int ld_warp = tid >> 5;
    const int ld_lane = tid & 31;
    const int ld_grp  = (kvh * kWidth + 4 * ld_lane) >> 5;
    const int k_base  = kvh * kWidth + 4 * ld_lane;

    for (int p_base = sp_start; p_base < sp_end; p_base += kTileP) {
        const int tile_n = min(kTileP, sp_end - p_base);
#pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            const int tp = sub * kWarps + ld_warp;
            if (tp < tile_n) {
                const int abs_k = min_p0 + p_base + tp;
                const int c = (ring > 0) ? (abs_k % ring) : abs_k;
                const int8_t* kcell = cache_k8 + static_cast<size_t>(c) * stride;
                const int8_t* vcell = cache_v8 + static_cast<size_t>(c) * stride;
                const char4 kq = *reinterpret_cast<const char4*>(kcell + k_base);
                const char4 vq = *reinterpret_cast<const char4*>(vcell + k_base);
                const float ks = __half2float(reinterpret_cast<const __half*>(kcell + nv)[ld_grp]);
                const float vs = __half2float(reinterpret_cast<const __half*>(vcell + nv)[ld_grp]);
                float4 kf, vf;
                kf.x = static_cast<float>(kq.x) * ks; kf.y = static_cast<float>(kq.y) * ks;
                kf.z = static_cast<float>(kq.z) * ks; kf.w = static_cast<float>(kq.w) * ks;
                vf.x = static_cast<float>(vq.x) * vs; vf.y = static_cast<float>(vq.y) * vs;
                vf.z = static_cast<float>(vq.z) * vs; vf.w = static_cast<float>(vq.w) * vs;
                *reinterpret_cast<float4*>(&s_k[tp][4 * ld_lane]) = kf;
                *reinterpret_cast<float4*>(&s_v[tp][4 * ld_lane]) = vf;
            }
        }
        __syncthreads();

        for (int tp = 0; tp < tile_n; ++tp) {
            const int abs_k = min_p0 + p_base + tp;
            const float4 kf = *reinterpret_cast<const float4*>(&s_k[tp][4 * lane]);
            const float4 vf = *reinterpret_cast<const float4*>(&s_v[tp][4 * lane]);
#pragma unroll
            for (int r = 0; r < kRowTile; ++r) {
                const int end_p_r = causal ? (pos0 + row0 + r + 1) : pos0;
                const int p0_r = (sw_win > 0 && end_p_r > sw_win) ? (end_p_r - sw_win) : 0;
                if (r >= tile_r || abs_k < p0_r || abs_k >= end_p_r) continue;
#pragma unroll
                for (int hq = 0; hq < kHeadsPerWarp; ++hq) {
                    const float d = qv[hq][r][0] * kf.x + qv[hq][r][1] * kf.y +
                                    qv[hq][r][2] * kf.z + qv[hq][r][3] * kf.w;
                    const float s = lane_sum(d) * scale;
                    const float nm = fmaxf(m[hq][r], s);
                    const float corr = (m[hq][r] > -INFINITY) ? expf(m[hq][r] - nm) : 0.0f;
                    const float e = expf(s - nm);
                    ls[hq][r] = ls[hq][r] * corr + e;
                    m[hq][r]  = nm;
                    acc[hq][r][0] = acc[hq][r][0] * corr + e * vf.x;
                    acc[hq][r][1] = acc[hq][r][1] * corr + e * vf.y;
                    acc[hq][r][2] = acc[hq][r][2] * corr + e * vf.z;
                    acc[hq][r][3] = acc[hq][r][3] * corr + e * vf.w;
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int hq = 0; hq < kHeadsPerWarp; ++hq) {
        const int h = kvh * 16 + warp * kHeadsPerWarp + hq;
#pragma unroll
        for (int r = 0; r < kRowTile; ++r) {
            if (r >= tile_r) continue;
            const size_t ml_off = (static_cast<size_t>(row0 + r) * n_head + h) * num_splits + sp;
            if (lane == 0) {
                part_m[ml_off] = m[hq][r];
                part_l[ml_off] = ls[hq][r];
            }
            float4 ov = {acc[hq][r][0], acc[hq][r][1], acc[hq][r][2], acc[hq][r][3]};
            *reinterpret_cast<float4*>(part_o + ml_off * kWidth + 4 * lane) = ov;
        }
    }
}

// Split-KV online-softmax merge (Stage 2).
// Grid: (n_head, T)   Block: 128 (1 thread per output dim d). Supports num_splits <= 64.
__global__ void k_gqa_attention_q8_split_s2(
    const float* __restrict__ part_o, const float* __restrict__ part_m,
    const float* __restrict__ part_l, float* __restrict__ out, const float* __restrict__ gate,
    int n_head, int head_dim, int num_splits) {
    const int h   = blockIdx.x;
    const int row = blockIdx.y;
    const int d   = threadIdx.x;
    const size_t base = (static_cast<size_t>(row) * n_head + h) * num_splits;

    __shared__ float sm[64], sl[64], sw[64], inv_denom;
    if (d < num_splits) {
        sm[d] = part_m[base + d];
        sl[d] = part_l[base + d];
    }
    __syncthreads();
    if (d == 0) {
        float mx = -INFINITY;
        for (int s = 0; s < num_splits; ++s) mx = fmaxf(mx, sm[s]);
        float denom = 0.0f;
        for (int s = 0; s < num_splits; ++s) {
            const float ws = (mx > -INFINITY && sm[s] > -INFINITY) ? expf(sm[s] - mx) : 0.0f;
            sw[s] = ws;
            denom += sl[s] * ws;
        }
        inv_denom = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
    }
    __syncthreads();
    float v = 0.0f;
    for (int s = 0; s < num_splits; ++s) {
        if (sw[s] != 0.0f) v += part_o[(base + s) * head_dim + d] * sw[s];
    }
    const size_t oi = (static_cast<size_t>(row) * n_head + h) * head_dim + d;
    out[oi] = v * inv_denom * (gate ? sigm(gate[oi]) : 1.0f);   // the attention output gate rides here as it does in k_attn8_w
}

/// The batched form of the same blocked-prefill attention: grid = heads x tokens, the warp reduction of the score.
template <class KV>
__global__ void k_attn_b(const float* q, const KV* kc, const KV* vc, const float* gate, float* out, int H, int HKV,
                         int D, int pos0, int swa, int ring, float scale) {
    extern __shared__ float sc[];
    __shared__ float sh[kThreads];
    const int h = blockIdx.x, t = blockIdx.y, kvh = h / (H / HKV);
    const int pos = pos0 + t;
    const int p0 = swa && pos + 1 > swa ? pos + 1 - swa : 0;
    const float* qh = q + ((size_t) t * H + h) * D;
    const int n_pos = pos + 1 - p0;
    const bool has = (int) threadIdx.x < D;
    float m = -INFINITY, l = 0.f, a = 0.f;
    for (int beg = 0; beg < n_pos; beg += kTile) {
        const int n = min(kTile, n_pos - beg);
        for (int p = threadIdx.x; p < n; p += blockDim.x) {
            const int c = ring ? (p0 + beg + p) % ring : p0 + beg + p;
            const KV* kp = kc + ((size_t) c * HKV + kvh) * D;
            float s = 0.f;
            for (int i = 0; i < D; ++i) s += qh[i] * kv_ld(kp[i]);
            sc[p] = s * scale;
        }
        __syncthreads();
        float mx = -INFINITY;
        for (int p = threadIdx.x; p < n; p += blockDim.x) mx = fmaxf(mx, sc[p]);
        mx = block_max(mx, sh);
        const float nm = fmaxf(m, mx), corr = expf(m - nm);
        float sum = 0.f;
        for (int p = threadIdx.x; p < n; p += blockDim.x) {
            sc[p] = expf(sc[p] - nm);
            sum += sc[p];
        }
        sum = block_sum(sum, sh);
        if (has) {
            a *= corr;
            for (int p = 0; p < n; ++p)
                a += sc[p] * kv_ld(vc[((size_t) (ring ? (p0 + beg + p) % ring : p0 + beg + p) * HKV + kvh) * D + threadIdx.x]);
        }
        l = l * corr + sum;
        m = nm;
        __syncthreads();
    }
    if (has) out[((size_t) t * H + h) * D + threadIdx.x] = a / l * sigm(gate[((size_t) t * H + h) * D + threadIdx.x]);
}

// ---- q4 KV (--kv q4): 4-bit values with one fp16 scale per 32 (-8..7, amax / 7): a position's cell is the packed
// nibbles, then the scales, so 144 bytes at HKV 2 / D 128 -- a quarter of fp16, for the longest contexts.
__host__ __device__ __forceinline__ int kv4_stride(int HKV, int D) { return HKV * D / 2 + (HKV * D / 32) * 2; }
__device__ __forceinline__ float kv4_ld(const uint8_t* cell, int nv, int i) {
    const int b = cell[i >> 1];
    const float s = __half2float(((const __half*) (cell + nv / 2))[i >> 5]);
    return (float) (((i & 1) ? (b >> 4) : (b & 15)) - 8) * s;
}

/// k, v of this position into a q4 cell (pos is the cell index, grid = HKV * D / 32).
__global__ void k_append4(uint8_t* kc, uint8_t* vc, const float* k, const float* v, int pos, int HKV, int D) {
    const int g = blockIdx.x, lane = threadIdx.x, nv = HKV * D;
    uint8_t* cell;
    const float* src;
    for (int half = 0; half < 2; ++half) {   // K then V
        cell = (half ? vc : kc) + (size_t) pos * kv4_stride(HKV, D);
        src = half ? v : k;
        const float x = src[(size_t) g * 32 + lane];
        float ax = fabsf(x);
#pragma unroll
        for (int o = 16; o; o >>= 1) ax = fmaxf(ax, __shfl_xor_sync(0xffffffffu, ax, o));
        const float d = fmaxf(ax, 1e-8f) / 7.f;
        const int q = min(15, max(0, (int) lrintf(x / d) + 8));
        const int hi = __shfl_down_sync(0xffffffffu, q, 1);   // the pair's odd value
        if ((lane & 1) == 0) cell[g * 16 + lane / 2] = (uint8_t) (q | (hi << 4));
        if (lane == 0) ((__half*) (cell + nv / 2))[g] = __float2half(d);
    }
}

/// The same for the rows of a batched prefill (grid = HKV * D / 32 x rows).
__global__ void k_append4_b(uint8_t* kc, uint8_t* vc, const float* k, const float* v, int pos0, int HKV, int D,
                            int ring) {
    const int g = blockIdx.x, lane = threadIdx.x, t = blockIdx.y, nv = HKV * D;
    const int pos = pos0 + t;
    uint8_t* cell;
    const float* src;
    for (int half = 0; half < 2; ++half) {
        cell = (half ? vc : kc) + (size_t) (ring ? pos % ring : pos) * kv4_stride(HKV, D);
        src = (half ? v : k) + (size_t) t * nv;
        const float x = src[(size_t) g * 32 + lane];
        float ax = fabsf(x);
#pragma unroll
        for (int o = 16; o; o >>= 1) ax = fmaxf(ax, __shfl_xor_sync(0xffffffffu, ax, o));
        const float d = fmaxf(ax, 1e-8f) / 7.f;
        const int q = min(15, max(0, (int) lrintf(x / d) + 8));
        const int hi = __shfl_down_sync(0xffffffffu, q, 1);   // the pair's odd value
        if ((lane & 1) == 0) cell[g * 16 + lane / 2] = (uint8_t) (q | (hi << 4));
        if (lane == 0) ((__half*) (cell + nv / 2))[g] = __float2half(d);
    }
}

/// k_attn16 for the q4 cache.
__global__ void k_attn4(const float* q, const uint8_t* kc, const uint8_t* vc, const float* gate, float* out, int H,
                        int HKV, int D, int pos, int p0, int ctx, int ring, float scale) {
    (void) ctx;   // the cache is indexed by position, not bounded here
    extern __shared__ float sc[];
    __shared__ float sh[kThreads];
    const int h = blockIdx.x, kvh = h / (H / HKV), nv = HKV * D, st = kv4_stride(HKV, D);
    const float* qh = q + (size_t) h * D;
    const int n_pos = pos + 1 - p0;
    const bool has = (int) threadIdx.x < D;
    float m = -INFINITY, l = 0.f, a = 0.f;
    for (int beg = 0; beg < n_pos; beg += kTile) {
        const int n = min(kTile, n_pos - beg);
        for (int p = threadIdx.x; p < n; p += blockDim.x) {
            const int c = ring ? (p0 + beg + p) % ring : p0 + beg + p;
            const uint8_t* kp = kc + (size_t) c * st;
            float s = 0.f;
            for (int i = 0; i < D; ++i) s += qh[i] * kv4_ld(kp, nv, kvh * D + i);
            sc[p] = s * scale;
        }
        __syncthreads();
        float mx = -INFINITY;
        for (int p = threadIdx.x; p < n; p += blockDim.x) mx = fmaxf(mx, sc[p]);
        mx = block_max(mx, sh);
        const float nm = fmaxf(m, mx), corr = expf(m - nm);
        float sum = 0.f;
        for (int p = threadIdx.x; p < n; p += blockDim.x) {
            sc[p] = expf(sc[p] - nm);
            sum += sc[p];
        }
        sum = block_sum(sum, sh);
        if (has) {
            a *= corr;
            for (int p = 0; p < n; ++p)
                a += sc[p] * kv4_ld(vc + (size_t) (ring ? (p0 + beg + p) % ring : p0 + beg + p) * st, nv,
                                    kvh * D + (int) threadIdx.x);
        }
        l = l * corr + sum;
        m = nm;
        __syncthreads();
    }
    if (has) out[(size_t) h * D + threadIdx.x] = a / l * sigm(gate[(size_t) h * D + threadIdx.x]);
}

/// k_attn_b for the q4 cache.
__global__ void k_attn4_b(const float* q, const uint8_t* kc, const uint8_t* vc, const float* gate, float* out, int H,
                          int HKV, int D, int pos0, int swa, int ring, float scale) {
    extern __shared__ float sc[];
    __shared__ float sh[kThreads];
    const int h = blockIdx.x, t = blockIdx.y, kvh = h / (H / HKV), nv = HKV * D, st = kv4_stride(HKV, D);
    const int pos = pos0 + t;
    const int p0 = swa && pos + 1 > swa ? pos + 1 - swa : 0;
    const float* qh = q + ((size_t) t * H + h) * D;
    const int n_pos = pos + 1 - p0;
    const bool has = (int) threadIdx.x < D;
    float m = -INFINITY, l = 0.f, a = 0.f;
    for (int beg = 0; beg < n_pos; beg += kTile) {
        const int n = min(kTile, n_pos - beg);
        for (int p = threadIdx.x; p < n; p += blockDim.x) {
            const int c = ring ? (p0 + beg + p) % ring : p0 + beg + p;
            const uint8_t* kp = kc + (size_t) c * st;
            float s = 0.f;
            for (int i = 0; i < D; ++i) s += qh[i] * kv4_ld(kp, nv, kvh * D + i);
            sc[p] = s * scale;
        }
        __syncthreads();
        float mx = -INFINITY;
        for (int p = threadIdx.x; p < n; p += blockDim.x) mx = fmaxf(mx, sc[p]);
        mx = block_max(mx, sh);
        const float nm = fmaxf(m, mx), corr = expf(m - nm);
        float sum = 0.f;
        for (int p = threadIdx.x; p < n; p += blockDim.x) {
            sc[p] = expf(sc[p] - nm);
            sum += sc[p];
        }
        sum = block_sum(sum, sh);
        if (has) {
            a *= corr;
            for (int p = 0; p < n; ++p)
                a += sc[p] * kv4_ld(vc + (size_t) (ring ? (p0 + beg + p) % ring : p0 + beg + p) * st, nv,
                                    kvh * D + (int) threadIdx.x);
        }
        l = l * corr + sum;
        m = nm;
        __syncthreads();
    }
    if (has) out[((size_t) t * H + h) * D + threadIdx.x] = a / l * sigm(gate[((size_t) t * H + h) * D + threadIdx.x]);
}

__global__ void k_swiglu(const float* g, const float* u, float* h, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) h[i] = silu(g[i]) * u[i];
}
__global__ void k_add(float* x, const float* y, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] += y[i];
}
/// The output multiplier, in place.
__global__ void k_scale(float* x, int n, float scale) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] *= scale;
}
/// The final tanh softcap, in place.
__global__ void k_softcap(float* x, int n, float cap) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = cap * tanhf(x[i] / cap);
}

// ------------------------------------------------------------------------------------------------ the model
struct Tensor {
    const uint8_t* d = nullptr;   // device
    const uint8_t* h = nullptr;   // pinned host (a tiered tensor: streamed into the scratch before each use)
    int type = -1;
    std::vector<int64_t> shape;
    size_t row_bytes = 0;
    size_t bytes() const { return row_bytes * (size_t) shape[1]; }
};

size_t row_bytes_of(int type, int64_t n) {
    int be = 0, bb = 0;
    if (n <= 0 || !strata::block_geometry((uint32_t) type, be, bb) || be <= 0 || n % be != 0) return 0;
    return (size_t) (n / be) * (size_t) bb;
}

struct Model;

template <int T> void gemv_t(const uint8_t* w, size_t row_bytes, int64_t n_in, int64_t n_out, const float* x,
                             float* y) {
    k_gemv<T><<<(int) n_out, kThreads>>>(w, row_bytes, (int) n_in, x, y, (int) n_out);
}

int g_iq4rp = 0;   // weights in the row-split IQ4_XS layout (qs of the whole row first, 16-byte aligned)
int8_t* g_xq = nullptr;   // the int8 activation scratch of the dp4a gemv (n_ff values)
float* g_dxq = nullptr;
int8_t* g_xqb = nullptr;  // the batched form: g_xqb_rows rows of n_ff, with their 32-value scales
float* g_dxqb = nullptr;
size_t g_xqb_rows = 0;

// The wave32 Q4_K path of #55 (src/glimmer/hip/muse_q4_hip.cuh): opt-in with MUSE_HIP_Q4=1, HIP only.
#include "../glimmer/hip/muse_q4_hip.cuh"

bool can_gemv_q(const Tensor& w) {
    return (w.type == T_IQ4_XS || w.type == T_Q6_K || muse_q4_hip_enabled(w)) && g_xq;
}

/// A projection whose activation is already in g_xq/g_dxq. Keeping this separate from gemv_rows lets Q/K/V/gate and
/// the two FFN input projections share one quantization without changing the generic-type fallback.
void gemv_rows_q(const Tensor& w, float* y) {
    if (w.type == T_Q4_K) return muse_q4_hip(w, g_xq, g_dxq, y, 1);
    const int n_in = (int) w.shape[0];
    if (w.type == T_IQ4_XS)
        k_gemv_iq4<<<((int) w.shape[1] + kGemvRows - 1) / kGemvRows, 32 * kGemvRows>>>(w.d, w.row_bytes, n_in, g_xq,
                                                                                      g_dxq, y, (int) w.shape[1],
                                                                                      g_iq4rp);
    else
        k_gemv_q6<<<((int) w.shape[1] + kGemvRows - 1) / kGemvRows, 32 * kGemvRows>>>(w.d, w.row_bytes, n_in, g_xq,
                                                                                     g_dxq, y, (int) w.shape[1]);
    CK(cudaGetLastError());
}

void gemv_rows(const Tensor& w, const float* x, float* y) {
    if (can_gemv_q(w)) {
        const int n_in = (int) w.shape[0];
        k_quant_x<<<n_in / 32, 32>>>(x, g_xq, g_dxq, n_in);
        gemv_rows_q(w, y);
        return;
    }
    if (w.type == T_IQ4_XS && g_iq4rp) {
        // the generic kernels read the standard 136-byte block layout: a repacked tensor would decode as garbage
        std::fprintf(stderr, "strata-muse: an IQ4_XS tensor in the row-split layout needs the dp4a scratch\n");
        muse_exit(1);
    }
    switch (w.type) {
    case T_F32: gemv_t<T_F32>(w.d, w.row_bytes, w.shape[0], w.shape[1], x, y); break;
    case T_F16: gemv_t<T_F16>(w.d, w.row_bytes, w.shape[0], w.shape[1], x, y); break;
    case T_BF16: gemv_t<T_BF16>(w.d, w.row_bytes, w.shape[0], w.shape[1], x, y); break;
    case T_Q8_0: gemv_t<T_Q8_0>(w.d, w.row_bytes, w.shape[0], w.shape[1], x, y); break;
    case T_Q4_0: gemv_t<T_Q4_0>(w.d, w.row_bytes, w.shape[0], w.shape[1], x, y); break;
    case T_Q2_K: gemv_t<T_Q2_K>(w.d, w.row_bytes, w.shape[0], w.shape[1], x, y); break;
    case T_IQ2_XS: gemv_t<T_IQ2_XS>(w.d, w.row_bytes, w.shape[0], w.shape[1], x, y); break;
    case T_Q3_K: gemv_t<T_Q3_K>(w.d, w.row_bytes, w.shape[0], w.shape[1], x, y); break;
    case T_Q4_K: gemv_t<T_Q4_K>(w.d, w.row_bytes, w.shape[0], w.shape[1], x, y); break;
    case T_Q5_K: gemv_t<T_Q5_K>(w.d, w.row_bytes, w.shape[0], w.shape[1], x, y); break;
    case T_Q6_K: gemv_t<T_Q6_K>(w.d, w.row_bytes, w.shape[0], w.shape[1], x, y); break;
    case T_IQ4_XS: gemv_t<T_IQ4_XS>(w.d, w.row_bytes, w.shape[0], w.shape[1], x, y); break;
    case T_Q4_M: gemv_t<T_Q4_M>(w.d, w.row_bytes, w.shape[0], w.shape[1], x, y); break;
    default:
        std::fprintf(stderr, "strata-muse: no kernel for ggml type %d\n", w.type);
        muse_exit(1);
    }
    CK(cudaGetLastError());
}

/// The 32 values of chunk `c` of an IQ4_XS row as int8, with their scale (the dp4a gemm and gemv).
__device__ __forceinline__ void iq4_deq_i(const uint8_t* row, int n_in, int c, int8_t* wv, float& dl, int rp) {
    const int ib = c & 7;
    const uint8_t* hb = rp ? row + n_in / 2 + 8 * (c >> 3) : row + 136 * (c >> 3);
    dl = h2f(ld16(hb)) *
         (float) ((((hb[4 + ib / 2] >> (4 * (ib & 1))) & 0xf) | (((ld16(hb + 2) >> (2 * ib)) & 3) << 4)) - 32);
    uint32_t qw[4];
    if (rp) {
        const uint4 qv = __ldg((const uint4*) (row + 16 * c));
        qw[0] = qv.x, qw[1] = qv.y, qw[2] = qv.z, qw[3] = qv.w;
    } else {
        const uint2* qw2 = (const uint2*) (hb + 8 + 16 * ib);
        const uint2 q0 = qw2[0], q1 = qw2[1];
        qw[0] = q0.x, qw[1] = q0.y, qw[2] = q1.x, qw[3] = q1.y;
    }
    for (int j = 0; j < 16; ++j) {
        const uint8_t qb = (uint8_t) (qw[j >> 2] >> (8 * (j & 3)));
        wv[j] = kvalues_iq4nl[qb & 0xf];
        wv[j + 16] = kvalues_iq4nl[qb >> 4];
    }
}

/// The same for a Q6_K chunk: scales per 16 values, so two of them.
__device__ __forceinline__ void q6_deq_i(const uint8_t* row, int c, int8_t* wv, float& d0, float& d1) {
    const uint8_t* b = row + 210 * (c >> 3);
    const int j = c & 7, n = j >> 2, r = j & 3;
    const uint8_t* ql = b + 64 * n;
    const uint8_t* qh = b + 128 + 32 * n;
    const int8_t* sc = (const int8_t*) (b + 192) + 8 * n;
    const float d = h2f(ld16(b + 208));
    for (int l = 0; l < 32; ++l) {
        int q;
        if (r == 0) q = (ql[l] & 0xF) | (((qh[l] >> 0) & 3) << 4);
        else if (r == 1) q = (ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4);
        else if (r == 2) q = (ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4);
        else q = (ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4);
        wv[l] = (int8_t) (q - 32);
    }
    d0 = d * (float) sc[2 * r];
    d1 = d * (float) sc[2 * r + 1];
}

/// x as int8 for many rows (the batched gemm): grid = (rows * n / 32) blocks of 32 threads.
__global__ void k_quant_xb(const float* x, int8_t* q, float* dx, int n) {
    (void) n;   // grid.x covers the chunks
    const size_t c = blockIdx.x;
    float amax = 0.f;
    for (int i = threadIdx.x; i < 32; i += blockDim.x) amax = fmaxf(amax, fabsf(x[c * 32 + i]));
    for (int s = 16; s; s >>= 1) amax = fmaxf(amax, __shfl_down_sync(0xffffffffu, amax, s));
    amax = __shfl_sync(0xffffffffu, amax, 0);
    if (threadIdx.x == 0) dx[c] = amax / 127.f;
    for (int i = threadIdx.x; i < 32; i += blockDim.x)
        q[c * 32 + i] = (int8_t) (amax > 0.f ? lrintf(x[c * 32 + i] * (127.f / amax)) : 0.f);
}

constexpr int kGemmRows = 32;   // output rows a block of the batched dp4a gemm covers
constexpr int kGemmToks = 64;   // tokens per block

/// y[t][o] = W[o] . x[t] for IQ4_XS on the int8 dot: 32 weight rows a block in shared, each thread one token and
/// eight rows of its own (eight independent dp4a chains).  grid = ceil(nt/64) x ceil(n_out/32).
__global__ void k_gemm_iq4(const uint8_t* W, size_t row_bytes, int n_in, const int8_t* xq, const float* dx, float* y,
                           int n_out, int nt, int rp) {
    __shared__ int8_t ws[2][kGemmRows][32];
    __shared__ float wsp[2][kGemmRows];
    const int o0 = blockIdx.y * kGemmRows, t0 = blockIdx.x * kGemmToks;
    const int tok = threadIdx.x & 63, r = (threadIdx.x >> 6) * 8;
    const bool live = t0 + tok < nt;
    const int nc = n_in / 32;
    if (threadIdx.x < kGemmRows && o0 + (int) threadIdx.x < n_out)
        iq4_deq_i(W + (size_t) (o0 + threadIdx.x) * row_bytes, n_in, 0, ws[0][threadIdx.x], wsp[0][threadIdx.x], rp);
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    const int8_t* xbase = xq + (size_t) (t0 + tok) * n_in;
    const float* dbase = dx + (size_t) (t0 + tok) * nc;
    for (int c = 0; c < nc; ++c) {
        __syncthreads();
        if (threadIdx.x < kGemmRows && o0 + (int) threadIdx.x < n_out && c + 1 < nc)
            iq4_deq_i(W + (size_t) (o0 + threadIdx.x) * row_bytes, n_in, c + 1, ws[(c + 1) & 1][threadIdx.x],
                      wsp[(c + 1) & 1][threadIdx.x], rp);
        if (live) {
            const uint32_t* xw = (const uint32_t*) (xbase + 32 * c);
            const float dxt = __ldg(dbase + c);
            const int b = c & 1;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const uint32_t* ww = (const uint32_t*) &ws[b][r + i][0];
                int s = 0;
#pragma unroll
                for (int j = 0; j < 8; ++j) s = __dp4a((int) ww[j], (int) xw[j], s);
                acc[i] += wsp[b][r + i] * dxt * (float) s;
            }
        }
    }
    if (live) {
        float* yp = y + (size_t) (t0 + tok) * n_out + o0 + r;
#pragma unroll
        for (int i = 0; i < 8; ++i)
            if (o0 + r + i < n_out) yp[i] = acc[i];
    }
}

/// The same for Q6_K.
__global__ void k_gemm_q6(const uint8_t* W, size_t row_bytes, int n_in, const int8_t* xq, const float* dx, float* y,
                          int n_out, int nt) {
    __shared__ int8_t ws[2][kGemmRows][32];
    __shared__ float ws0[2][kGemmRows], ws1[2][kGemmRows];
    const int o0 = blockIdx.y * kGemmRows, t0 = blockIdx.x * kGemmToks;
    const int tok = threadIdx.x & 63, r = (threadIdx.x >> 6) * 8;
    const bool live = t0 + tok < nt;
    const int nc = n_in / 32;
    if (threadIdx.x < kGemmRows && o0 + (int) threadIdx.x < n_out)
        q6_deq_i(W + (size_t) (o0 + threadIdx.x) * row_bytes, 0, ws[0][threadIdx.x], ws0[0][threadIdx.x],
                 ws1[0][threadIdx.x]);
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    const int8_t* xbase = xq + (size_t) (t0 + tok) * n_in;
    const float* dbase = dx + (size_t) (t0 + tok) * nc;
    for (int c = 0; c < nc; ++c) {
        __syncthreads();
        if (threadIdx.x < kGemmRows && o0 + (int) threadIdx.x < n_out && c + 1 < nc)
            q6_deq_i(W + (size_t) (o0 + threadIdx.x) * row_bytes, c + 1, ws[(c + 1) & 1][threadIdx.x],
                     ws0[(c + 1) & 1][threadIdx.x], ws1[(c + 1) & 1][threadIdx.x]);
        if (live) {
            const uint32_t* xw = (const uint32_t*) (xbase + 32 * c);
            const float dxt = __ldg(dbase + c);
            const int b = c & 1;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const uint32_t* ww = (const uint32_t*) &ws[b][r + i][0];
                int s0 = 0, s1 = 0;
#pragma unroll
                for (int j = 0; j < 4; ++j) s0 = __dp4a((int) ww[j], (int) xw[j], s0);
#pragma unroll
                for (int j = 4; j < 8; ++j) s1 = __dp4a((int) ww[j], (int) xw[j], s1);
                acc[i] += dxt * (ws0[b][r + i] * (float) s0 + ws1[b][r + i] * (float) s1);
            }
        }
    }
    if (live) {
        float* yp = y + (size_t) (t0 + tok) * n_out + o0 + r;
#pragma unroll
        for (int i = 0; i < 8; ++i)
            if (o0 + r + i < n_out) yp[i] = acc[i];
    }
}

__global__ void k_f32_half(const float* x, __half* y, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = __float2half(x[i]);
}

__half* g_pf_half = nullptr;          // TC prefill activation rows (set by init_state)
uint8_t* g_pf_scratch = nullptr;
size_t g_pf_bytes = 0;

bool can_gemm_q(const Tensor& w, int nt) {
    return (w.type == T_IQ4_XS || w.type == T_Q6_K || muse_q4_hip_enabled(w)) && nt >= 1 && g_xqb &&
           (size_t) nt <= g_xqb_rows;
}

/// The batched form of gemv_rows_q: g_xqb/g_dxqb already contain all nt rows of the activation.
void gemm_rows_q(const Tensor& w, float* y, int nt) {
    if (w.type == T_Q4_K) return muse_q4_hip(w, g_xqb, g_dxqb, y, nt);
    const int n_in = (int) w.shape[0];
    const dim3 grid((nt + kGemmToks - 1) / kGemmToks, (int) ((w.shape[1] + kGemmRows - 1) / kGemmRows));
    if (w.type == T_IQ4_XS)
        k_gemm_iq4<<<grid, 256>>>(w.d, w.row_bytes, n_in, g_xqb, g_dxqb, y, (int) w.shape[1], nt, g_iq4rp);
    else
        k_gemm_q6<<<grid, 256>>>(w.d, w.row_bytes, n_in, g_xqb, g_dxqb, y, (int) w.shape[1], nt);
    CK(cudaGetLastError());
}

/// y[t][o] = W[o] . x[t] for nt tokens (x [nt][n_in], y [nt][n_out]); the same dot as a gemv per row.
void gemm_rows(const Tensor& w, const float* x, float* y, int nt) {
    // Prompt prefill on tensor cores through the kernel the other families share. It consumes standard
    // GGUF IQ4_XS, so the row-split repack (decode's layout) keeps the dp4a path.
    if (nt >= 17 && g_pf_half && g_pf_scratch && strata::kernels::dense_i8_tc_prefill_enabled() &&
        strata::kernels::dense_i8_tc_type_ok(w.type) && !(w.type == T_IQ4_XS && g_iq4rp)) {
        const int64_t n_in = w.shape[0], n_out = w.shape[1], rows = nt;
        k_f32_half<<<(int) ((rows * n_in + 255) / 256), 256>>>(x, g_pf_half, rows * n_in);
        const auto st = strata::kernels::dense_i8_tc_prefill_ex(
            (const uint16_t*) g_pf_half, w.type, w.d, y, rows, n_out, n_in, n_out, 0.0f, g_pf_scratch, g_pf_bytes,
            (void*) 0);
        if (st == strata::kernels::DenseI8PrefillStatus::Submitted) return;
    }
    if (can_gemm_q(w, nt)) {
        const int n_in = (int) w.shape[0];
        k_quant_xb<<<nt * (n_in / 32), 32>>>(x, g_xqb, g_dxqb, n_in);
        gemm_rows_q(w, y, nt);
        return;
    }
    const dim3 grid((nt + kGemvT - 1) / kGemvT, (int) ((w.shape[1] + kGemvR - 1) / kGemvR));
    if (w.type == T_IQ4_XS && g_iq4rp) {
        std::fprintf(stderr, "strata-muse: an IQ4_XS tensor in the row-split layout needs the dp4a batched scratch\n");
        muse_exit(1);
    }
    auto go = [&](auto tag) {
        constexpr int T = decltype(tag)::value;
        k_gemm<T><<<grid, 256>>>(w.d, w.row_bytes, (int) w.shape[0], x, y, (int) w.shape[1], nt);
        if (std::getenv("MUSE_GEMM_TRACE")) std::fprintf(stderr, "gemm t=%d rb=%zu in=%lld out=%lld nt=%d\n", T, w.row_bytes, (long long) w.shape[0], (long long) w.shape[1], nt);
    };
    switch (w.type) {
    case T_F32: go(std::integral_constant<int, T_F32>{}); break;
    case T_F16: go(std::integral_constant<int, T_F16>{}); break;
    case T_BF16: go(std::integral_constant<int, T_BF16>{}); break;
    case T_Q8_0: go(std::integral_constant<int, T_Q8_0>{}); break;
    case T_Q4_0: go(std::integral_constant<int, T_Q4_0>{}); break;
    case T_Q2_K: go(std::integral_constant<int, T_Q2_K>{}); break;
    case T_IQ2_XS: go(std::integral_constant<int, T_IQ2_XS>{}); break;
    case T_Q3_K: go(std::integral_constant<int, T_Q3_K>{}); break;
    case T_Q4_K: go(std::integral_constant<int, T_Q4_K>{}); break;
    case T_Q5_K: go(std::integral_constant<int, T_Q5_K>{}); break;
    case T_Q6_K: go(std::integral_constant<int, T_Q6_K>{}); break;
    case T_IQ4_XS: go(std::integral_constant<int, T_IQ4_XS>{}); break;
    case T_Q4_M: go(std::integral_constant<int, T_Q4_M>{}); break;
    default:
        std::fprintf(stderr, "strata-muse: no kernel for ggml type %d\n", w.type);
        muse_exit(1);
    }
    CK(cudaGetLastError());
}

/// y = W x.  A tiered tensor's bytes are copied from pinned host memory into the model's scratch first (the same
/// quantized bytes the resident copy would hold, so the numbers do not change).
void gemv(const Model& m, const Tensor& w, const float* x, float* y);

/// A 1-D tensor as f32 on the device (F32 as is, BF16/F16 widened at load).
struct Model {
    int64_t n_embd = 0, n_layers = 0, n_head = 0, n_head_kv = 0, head_dim = 0, n_ff = 0, n_vocab = 0;
    int64_t n_rot = 128, swa = 2048, mtp = 0, eos = -1;
    float eps = 1e-5f, post_eps = 1e-8f, rope_base = 500000.f, rope_base_swa = 500000.f, logit_scale = 1.f,
          softcap = 0.f;
    std::vector<char> swa_layer;   // the pack's attention.sliding_window_pattern; empty => every 4th layer full
    std::map<std::string, Tensor> t;
    std::map<std::string, float*> f32;
    // tiering: the FFN tensors of the chosen cold layers stream from pinned host memory, a whole layer's three
    // tensors into one of kSlots scratch blobs, so the next layer's copy runs under the current layer's multiplies.
    // MuseTier (#55) picks the cold set: contiguous layers at or past hot_ffn by default, or spread across the
    // model with MUSE_INTERLEAVE=1. The number of hot layers stays unchanged.
    static constexpr int kSlotsMax = 8;
    int kSlots = 2;   // scratch slots / prefetch depth for the tiered layers (MUSE_TIER_SLOTS); never below 2
    MuseTier tier;
    size_t scratch_bytes = 0;                   // per slot (the largest layer's ffn blob)
    std::map<std::string, size_t> off;          // a tiered tensor's byte offset in its layer's blob
    uint8_t* sbuf[kSlotsMax] = {};
    cudaStream_t cstream = nullptr;
    cudaEvent_t sready[kSlotsMax] = {}, sfree[kSlotsMax] = {};
    uint64_t tiered_bytes = 0;                  // what one token streams out of host memory

    // Muse's full-attention layers are NoPE. The SWA mask controls both
    // position encoding and the KV window, in prefill as well as decode.
    bool is_swa(int64_t l) const {
        return swa_layer.empty() ? (l % 4) != 3 : swa_layer[(size_t) l] != 0;
    }

    const Tensor& W(const std::string& n) const {
        auto it = t.find(n);
        if (it == t.end()) {
            std::fprintf(stderr, "muse-ref: missing tensor %s\n", n.c_str());
            muse_exit(1);
        }
        return it->second;
    }
    const float* F(const std::string& n) const {
        auto it = f32.find(n);
        if (it == f32.end()) {
            std::fprintf(stderr, "muse-ref: missing vector %s\n", n.c_str());
            muse_exit(1);
        }
        return it->second;
    }
};

void gemv(const Model& m, const Tensor& w, const float* x, float* y) {
    if (!w.h) {
        gemv_rows(w, x, y);
        return;
    }
    // the pipelined path (forward's FFN) uses the slot ring; this is the one-off fallback
    CK(cudaStreamSynchronize(m.cstream));
    CK(cudaMemcpyAsync(m.sbuf[0], w.h, w.bytes(), cudaMemcpyHostToDevice, m.cstream));
    CK(cudaStreamSynchronize(m.cstream));
    Tensor r = w;
    r.d = m.sbuf[0];
    gemv_rows(r, x, y);
}

// Host mirror of the device IQ4_XS codebook, kept for offline dumps and comparisons.
[[maybe_unused]] static const int8_t kvalues_iq4nl_host[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};

[[maybe_unused]] uint16_t f2h_host(float f) {
    __half h = __float2half(f);
    uint16_t u;
    std::memcpy(&u, &h, 2);
    return u;
}

float h2f_host(uint16_t h) {
    const uint32_t s = (uint32_t) (h >> 15) << 31, e = (h >> 10) & 0x1f, m = h & 0x3ff;
    if (e == 0) return (s ? -1.f : 1.f) * std::ldexp((float) m, -24);
    const uint32_t f = e == 31 ? (s | 0x7f800000u | (m << 13)) : (s | ((e + 112) << 23) | (m << 13));
    float r;
    std::memcpy(&r, &f, 4);
    return r;
}

int64_t meta_u(const strata::GgufFile& f, const std::string& k, bool& ok) {
    const strata::MetaValue* v = f.get(k);
    if (!v || !v->is_num()) {
        ok = false;
        return 0;
    }
    return (int64_t) v->u;
}

/// The FFN tensors of the selected cold layers go to pinned host memory (tiering); a negative hot_ffn keeps all
/// resident.  MUSE_INTERLEAVE=1 (#55) spreads the same cold count across the model instead of the tail.
bool load(const std::string& path, Model& m, std::string& err, int hot_ffn = -1, int slots = 4) {
    const auto t0 = std::chrono::steady_clock::now();
    m.kSlots = std::max(2, std::min(slots, Model::kSlotsMax));
    const strata::GgufModel gm = strata::GgufModel::open(path);
    const strata::GgufFile& f0 = gm.shard(0);
    if (!strata::check_architecture_muse_glimmer(f0).empty()) {
        err = strata::check_architecture_muse_glimmer(f0);
        return false;
    }
    bool ok = true;
    const std::string p = "muse-glimmer.";
    m.n_layers = meta_u(f0, p + "block_count", ok);
    m.n_embd = meta_u(f0, p + "embedding_length", ok);
    m.n_ff = meta_u(f0, p + "feed_forward_length", ok);
    m.n_head = meta_u(f0, p + "attention.head_count", ok);
    m.n_head_kv = meta_u(f0, p + "attention.head_count_kv", ok);
    m.head_dim = meta_u(f0, p + "attention.key_length", ok);
    bool rope_ok = true;
    m.n_rot = meta_u(f0, p + "rope.dimension_count", rope_ok);
    if (!rope_ok) m.n_rot = m.head_dim;   // its own flag: a missing rope.dimension_count says nothing about the rest
    m.swa = meta_u(f0, p + "attention.sliding_window", ok);
    if (const strata::MetaValue* pat = f0.get(p + "attention.sliding_window_pattern"); pat && pat->count > 0) {
        m.swa_layer.clear();
        for (size_t i = 0; i < pat->items.size(); ++i) m.swa_layer.push_back(pat->items[i].num() != 0 ? 1 : 0);
    }
    if (const strata::MetaValue* v = f0.get(p + "attention.layer_norm_rms_epsilon")) m.eps = (float) v->num();
    if (const strata::MetaValue* v = f0.get(p + "rope.freq_base")) m.rope_base = (float) v->num();
    m.rope_base_swa = m.rope_base;   // a pack with no SWA theta of its own ropes the window at the plain base
    if (const strata::MetaValue* v = f0.get(p + "rope.freq_base_swa")) m.rope_base_swa = (float) v->num();
    if (const strata::MetaValue* v = f0.get(p + "logit_scale")) m.logit_scale = (float) v->num();
    if (const strata::MetaValue* v = f0.get(p + "final_logit_softcapping")) m.softcap = (float) v->num();
    if (const strata::MetaValue* v = f0.get(p + "nextn_predict_layers")) m.mtp = (int64_t) v->u;
    if (const strata::MetaValue* v = f0.get("tokenizer.ggml.eos_token_id")) m.eos = (int64_t) v->u;
    if (!ok || m.n_layers <= 0 || m.n_embd <= 0 || m.n_ff <= 0 || m.n_head <= 0 || m.head_dim <= 0) {
        err = "muse-glimmer metadata incomplete";
        return false;
    }
    // the kernels' shape assumptions, checked once here so a malformed file is an error and not a silent wrong answer
    if (!m.swa_layer.empty() && (int64_t) m.swa_layer.size() < m.n_layers) {
        err = "attention.sliding_window_pattern is shorter than block_count";
        return false;
    }
    if (m.head_dim > 128 || m.head_dim % 32 != 0) {
        err = "attention.key_length " + std::to_string(m.head_dim) + ": the kernels take a multiple of 32 in 32..128";
        return false;
    }
    if (m.n_head_kv <= 0 || m.n_head % m.n_head_kv != 0 || m.n_rot <= 0 || m.n_rot > m.head_dim) {
        err = "attention head / rope metadata is inconsistent";
        return false;
    }
    const strata::MetaValue* value_len = f0.get(p + "attention.value_length");
    if (value_len && (int64_t) value_len->num() != m.head_dim) {
        err = "attention.value_length differs from attention.key_length; this engine requires equal Q/K/V head widths";
        return false;
    }
    const strata::MetaValue* tok = f0.get("tokenizer.ggml.tokens");
    m.n_vocab = tok ? (int64_t) tok->count : 0;
    if (m.n_vocab <= 0) {
        err = "missing tokenizer.ggml.tokens";
        return false;
    }
    // The cold set of #55: contiguous at or past hot_ffn, or spread with MUSE_INTERLEAVE=1. The slot
    // ordinal of each cold layer is what the prefetch ring follows, never the physical layer index.
    const char* spread = std::getenv("MUSE_INTERLEAVE");
    m.tier = MuseTier(m.n_layers, hot_ffn, spread && std::strcmp(spread, "1") == 0);
    size_t count = 0;
    uint64_t bytes = 0;
    const int64_t q_dim = m.n_head * m.head_dim;      // the Q / gate output width
    const int64_t kv_dim = m.n_head_kv * m.head_dim;  // the K / V output width
    CK(cudaMalloc(&g_xq, (size_t) m.n_ff));
    CK(cudaMalloc(&g_dxq, (size_t) (m.n_ff / 32) * 4));
    std::map<int64_t, size_t> blob_bytes;   // per tiered layer, its FFN blob's size so far
    for (size_t s = 0; s < gm.size(); ++s) {
        const strata::GgufFile& f = gm.shard(s);
        for (const strata::TensorInfo& ti : f.tensors()) {
            if (ti.name.rfind("blk." + std::to_string(m.n_layers) + ".", 0) == 0) continue;   // no MTP block in 30B
            const uint64_t nb = strata::tensor_payload_bytes(ti);
            // every path below copies `nb` bytes out of the mapping: a truncated shard must be an error, not a read
            // past EOF (the same guard the sibling loaders apply)
            if (!gm.in_bounds(ti, s)) {
                err = ti.name + ": payload does not fit inside " + f.path();
                return false;
            }
            const uint8_t* src = f.tensor_data(ti);
            bool one_d = true;
            for (size_t i = 1; i < ti.shape.size(); ++i)
                if (ti.shape[i] != 1) one_d = false;
            if (one_d) {
                std::vector<float> h(ti.elements());
                if (ti.type == T_F32) std::memcpy(h.data(), src, h.size() * 4);
                else if (ti.type == T_BF16)
                    for (size_t i = 0; i < h.size(); ++i) {
                        const uint32_t u = (uint32_t) (src[2 * i] | (src[2 * i + 1] << 8)) << 16;
                        std::memcpy(&h[i], &u, 4);
                    }
                else if (ti.type == T_F16)
                    for (size_t i = 0; i < h.size(); ++i) h[i] = h2f_host((uint16_t) (src[2 * i] | (src[2 * i + 1] << 8)));
                else {
                    err = ti.name + ": a 1-D tensor of type " + ti.type_name();
                    return false;
                }
                float* d = nullptr;
                CK(cudaMalloc(&d, h.size() * 4));
                CK(cudaMemcpy(d, h.data(), h.size() * 4, cudaMemcpyHostToDevice));
                m.f32[ti.name] = d;
                bytes += h.size() * 4;
                ++count;
                continue;
            }
            Tensor w;
            w.type = (int) ti.type;
            for (uint64_t dim : ti.shape) w.shape.push_back((int64_t) dim);
            w.row_bytes = row_bytes_of(w.type, w.shape[0]);
            if (w.row_bytes == 0) {
                err = ti.name + ": no row geometry for type " + ti.type_name();
                return false;
            }
            switch (w.type) {   // the projections' kernels (gemv and gemm) read exactly these types
            case T_F32: case T_F16: case T_BF16: case T_Q4_0: case T_Q8_0: case T_Q4_K: case T_Q5_K: case T_Q6_K:
            case T_IQ4_XS: case T_Q2_K: case T_Q3_K: case T_IQ2_XS: case T_Q4_M:
                break;
            default:
                err = ti.name + ": ggml type " + std::to_string(w.type) + " (" + ti.type_name() + ") has no kernel";
                return false;
            }
            // the shapes the forward assumes: a bad one is an error here, not a wrong answer (or an overrun) later.
            // Some exporters write rank 4 with trailing 1s ([n_embd, n_vocab, 1, 1]); the kernels only see the first two.
            const auto nd = [](const std::vector<int64_t>& sh) {
                size_t n = sh.size();
                while (n > 2 && sh[n - 1] == 1) --n;
                return n;
            };
            if (ti.name == "token_embd.weight" && (nd(w.shape) != 2 || w.shape[1] < (int64_t) m.n_vocab)) {
                err = "token_embd.weight: " +
                      (w.shape.size() > 1 ? std::to_string((long long) w.shape[1]) + " rows" : std::string("a non-2-D shape")) +
                      " for a vocabulary of " + std::to_string((long long) m.n_vocab);
                return false;
            }
            if (ti.name.rfind("blk.", 0) == 0 && nd(w.shape) == 2) {
                const size_t dot = ti.name.find('.', 4);
                const std::string proj = dot == std::string::npos ? std::string() : ti.name.substr(dot + 1);
                bool projection = false;
                for (const char* nm : {"attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_gate.weight",
                                       "attn_output.weight", "ffn_gate.weight", "ffn_up.weight", "ffn_down.weight"})
                    projection = projection || proj == nm;
                if (projection) {
                    const int64_t n_in = w.shape[0], n_out = w.shape[1];
                    const bool in_ok = n_in == m.n_embd || n_in == m.n_ff || n_in == q_dim || n_in == kv_dim;
                    const bool out_ok = n_out == m.n_embd || n_out == q_dim || n_out == kv_dim || n_out == m.n_ff;
                    if (!in_ok || !out_ok) {
                        err = ti.name + ": shape [" + std::to_string((long long) n_in) + ", " +
                              std::to_string((long long) n_out) + "] is not a projection of this model (input " +
                              std::to_string((long long) m.n_embd) + ", " + std::to_string((long long) m.n_ff) + ", " +
                              std::to_string((long long) q_dim) + " or " + std::to_string((long long) kv_dim) + "; output " + std::to_string((long long) m.n_embd) + ", " +
                              std::to_string((long long) q_dim) + ", " + std::to_string((long long) kv_dim) + " or " +
                              std::to_string((long long) m.n_ff) + ")";
                        return false;
                    }
                }
            }
            if (ti.name == "token_embd.weight" && w.type == T_F32) {
                err = std::string("token_embd.weight: type ") + ti.type_name() + " has no row reader";   // embed() reads the quantized rows
                return false;
            }
            if ((w.type == T_IQ4_XS || w.type == T_Q6_K || muse_q4_hip_enabled(w)) && w.shape[0] > m.n_ff) {
                err = ti.name + ": input width " + std::to_string((long long) w.shape[0]) +
                      " exceeds the dp4a scratch (" + std::to_string((long long) m.n_ff) + ")";
                return false;
            }
            if (ti.name == "output.weight" && w.shape[1] > m.n_vocab) {
                err = "output.weight has more rows than the vocabulary";
                return false;
            }
            uint8_t* d = nullptr;
            // the row-split IQ4_XS repack: qs of every chunk first (chunk c at 16*c, so a uint4 load), the 8-byte
            // headers after them; rows padded to 16 bytes.  Costs nothing on FF rows, 0.45% on N rows.
            std::vector<uint8_t> repacked;
            if (w.type == T_IQ4_XS && g_iq4rp && ti.name != "token_embd.weight") {
                if (w.shape[0] % 256 != 0) {
                    err = ti.name + ": its input width is not a multiple of 256, so the row-split layout has no row count";
                    return false;
                }
                const size_t bpr = (size_t) row_bytes_of(w.type, w.shape[0]) / 136;
                const size_t nrows = ti.elements() / (256 * bpr);
                const size_t rb = (size_t) (bpr * 136 + 15) & ~(size_t) 15;
                repacked.resize(nrows * rb);
                for (size_t r = 0; r < nrows; ++r) {
                    uint8_t* dst = repacked.data() + r * rb;
                    const uint8_t* src_row = src + r * bpr * 136;
                    for (size_t b = 0; b < bpr; ++b) {
                        std::memcpy(dst + 128 * b, src_row + 136 * b + 8, 128);
                        std::memcpy(dst + 128 * bpr + 8 * b, src_row + 136 * b, 8);
                    }
                }
                w.row_bytes = rb;
            }
            // a tiered tensor (the FFN of a cold layer): pinned host memory, streamed into the scratch
            bool cold = false;
            if (m.tier.cold_layers.size() > 0 && ti.name.rfind("blk.", 0) == 0 && ti.shape.size() >= 2 &&
                ti.shape[1] > 1) {
                const size_t dot = ti.name.find('.', 4);
                if (dot != std::string::npos && ti.name.compare(dot, 5, ".ffn_") == 0 &&
                    m.tier.cold(std::atol(ti.name.c_str() + 4)))
                    cold = true;
            }
            // MUSE_HOST_EMBED=1 (#55): map the input embedding in host memory so a 16 GiB card keeps
            // headroom.  Only the selected row crosses PCIe; output.weight stays on the GPU.  A mapped
            // tensor's device pointer is an alias of its host allocation: free it exactly once (free_model).
            if (ti.name == "token_embd.weight" && std::getenv("MUSE_HOST_EMBED") &&
                std::strcmp(std::getenv("MUSE_HOST_EMBED"), "1") == 0) {
                void *host = nullptr, *device = nullptr;
                CK(cudaHostAlloc(&host, nb, cudaHostAllocMapped));
                std::memcpy(host, src, nb);
                CK(cudaHostGetDevicePointer(&device, host, 0));
                w.d = static_cast<const uint8_t*>(device);
                w.h = static_cast<const uint8_t*>(host);
                std::fprintf(stderr, "strata-muse: %zu MiB host embedding\n", (size_t) nb >> 20);
            } else if (cold) {
                const uint8_t* hp = repacked.empty() ? src : repacked.data();
                const size_t hn = repacked.empty() ? (size_t) nb : repacked.size();
                void* h = nullptr;
                CK(cudaHostAlloc(&h, hn, cudaHostAllocDefault));
                std::memcpy(h, hp, hn);
                w.h = (const uint8_t*) h;
                const int64_t l = std::atol(ti.name.c_str() + 4);
                m.off[ti.name] = blob_bytes[l];
                blob_bytes[l] += hn;
                m.scratch_bytes = std::max(m.scratch_bytes, blob_bytes[l]);
                m.tiered_bytes += hn;
            } else {
                const uint8_t* up = repacked.empty() ? src : repacked.data();
                const size_t un = repacked.empty() ? nb : repacked.size();
                CK(cudaMalloc(&d, un));
                CK(cudaMemcpy(d, up, un, cudaMemcpyHostToDevice));
                w.d = d;
                bytes += un;
            }
            m.t[ti.name] = w;
            ++count;
        }
    }
    if (m.scratch_bytes > 0) {
        CK(cudaStreamCreateWithFlags(&m.cstream, cudaStreamNonBlocking));
        for (int i = 0; i < m.kSlots; ++i) {
            CK(cudaMalloc(&m.sbuf[i], m.scratch_bytes));
            CK(cudaEventCreateWithFlags(&m.sready[i], cudaEventDisableTiming));
            CK(cudaEventCreateWithFlags(&m.sfree[i], cudaEventDisableTiming));
            CK(cudaEventRecord(m.sfree[i], nullptr));
            CK(cudaEventRecord(m.sready[i], nullptr));
        }
    }
    std::fprintf(stderr, "strata-muse: %s: %zu tensors, %.2f GiB on the GPU%s in %.1f s\n", path.c_str(), count,
                 (double) bytes / (1 << 30),
                 m.tiered_bytes ? (", " + std::to_string(m.tiered_bytes / (1u << 20)) + " MiB tiered in host memory")
                                      .c_str()
                                : "",
                 std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    return true;
}

std::string L(int64_t l, const char* s);
#include "muse_graph.cuh"   // #55: MUSE_HIP_GRAPH=1 captures each resident Q4_K FFN as one HIP graph

struct State {
#ifdef __HIPCC__
    std::shared_ptr<MuseGraphs> graphs;
#endif
    int ctx = 4096, pos = 0;
    bool kv16 = false;   // the K / V caches are half width (the serve engine's default; the reference keeps f32)
    bool kv8 = false;    // int8 with an fp16 scale per 32 values: a quarter of f32, for the long contexts
    bool kv4 = false;    // 4-bit with an fp16 scale per 32: an eighth, for the longest
    float *x, *h, *y, *q, *k, *v, *gate, *att, *fg, *fu, *fh, *logits;
    // the batched-prefill workspace, batch rows of each (unused, one row deep, when the engine prefills per token)
    int batch = 1;
    float *xb, *hb, *yb, *qb, *kb, *vb, *gateb, *attb, *fgb, *fub, *fhb;
    // Split-KV scratch: [batch, n_head, splits] partial output / max / denominator
    float* kvp_o = nullptr;
    float* kvp_m = nullptr;
    float* kvp_l = nullptr;
    std::vector<void*> kc, vc;
    std::vector<int> ring;   // cells per layer (a sliding-window layer keeps its window only); 0 = all ctx positions
};

float* dalloc(size_t n) {
    float* p = nullptr;
    CK(cudaMalloc(&p, n * 4));
    CK(cudaMemset(p, 0, n * 4));
    return p;
}

void init_state(const Model& m, State& s, int batch = 1) {
    const int N = (int) m.n_embd, FF = (int) m.n_ff, H = (int) m.n_head, HKV = (int) m.n_head_kv, D = (int) m.head_dim;
#ifdef __HIPCC__
    // #55: graph capture is an opt-in experiment; debug timing and dumps keep ordinary launches.
    const char* graphs = std::getenv("MUSE_HIP_GRAPH");
    if (graphs && std::strcmp(graphs, "1") == 0 && !g_dump && !std::getenv("MUSE_BTIME"))
        s.graphs = std::make_shared<MuseGraphs>(m.n_layers);
#endif
    s.batch = std::max(1, batch);
    const size_t B = (size_t) s.batch;
    s.x = dalloc(N);
    s.h = dalloc(N);
    s.y = dalloc(N);
    s.q = dalloc((size_t) H * D);
    s.k = dalloc((size_t) HKV * D);
    s.v = dalloc((size_t) HKV * D);
    s.gate = dalloc((size_t) H * D);
    s.att = dalloc((size_t) H * D);
    s.fg = dalloc(FF);
    s.fu = dalloc(FF);
    s.fh = dalloc(FF);
    s.logits = dalloc((size_t) m.n_vocab);
    s.xb = dalloc(B * N);
    s.hb = dalloc(B * N);
    s.yb = dalloc(B * N);
    s.qb = dalloc(B * (size_t) H * D);
    s.kb = dalloc(B * (size_t) HKV * D);
    s.vb = dalloc(B * (size_t) HKV * D);
    s.gateb = dalloc(B * (size_t) H * D);
    s.attb = dalloc(B * (size_t) H * D);
    s.fgb = dalloc(B * FF);
    s.fub = dalloc(B * FF);
    s.fhb = dalloc(B * FF);
    const int max_k = (int) std::max<int64_t>(m.n_ff, m.n_embd * 5);
    CK(cudaMalloc(&g_pf_half, B * (size_t) max_k * sizeof(__half)));
    g_pf_bytes = strata::kernels::dense_i8_tc_prefill_scratch_bytes((int64_t) B, max_k);
    if (g_pf_bytes) CK(cudaMalloc(&g_pf_scratch, g_pf_bytes));
    const int kv_splits = std::max(kv_splits_max(H, HKV, D), 1);
    const size_t rows_s = std::min<size_t>(B, 16);   // the split path never runs wider than 16 rows
    s.kvp_o = dalloc(rows_s * (size_t) H * kv_splits * D);
    s.kvp_m = dalloc(rows_s * (size_t) H * kv_splits);
    s.kvp_l = dalloc(rows_s * (size_t) H * kv_splits);
    CK(cudaMalloc(&g_xqb, B * (size_t) m.n_ff));
    CK(cudaMalloc(&g_dxqb, B * (size_t) (m.n_ff / 32) * 4));
    g_xqb_rows = B;
    for (int64_t l = 0; l < m.n_layers; ++l) {
        const bool full = !m.is_swa(l);
        const int ring = full || m.swa <= 0 ? 0 : (int) std::min<int64_t>(s.ctx, m.swa + s.batch - 1);
        void* k = nullptr;
        void* v = nullptr;
        const size_t cells = (size_t) HKV * (size_t) (ring ? ring : s.ctx) * D;
        if (s.kv4 || s.kv8) {
            const size_t nb = (size_t) (ring ? ring : s.ctx) * (s.kv4 ? kv4_stride(HKV, D) : kv8_stride(HKV, D));
            CK(cudaMalloc(&k, nb));
            CK(cudaMalloc(&v, nb));
            CK(cudaMemset(k, 0, nb));
            CK(cudaMemset(v, 0, nb));
        } else if (s.kv16) {
            CK(cudaMalloc(&k, cells * 2));
            CK(cudaMalloc(&v, cells * 2));
            CK(cudaMemset(k, 0, cells * 2));
            CK(cudaMemset(v, 0, cells * 2));
        } else {
            k = dalloc(cells);
            v = dalloc(cells);
        }
        s.kc.push_back(k);
        s.vc.push_back(v);
        s.ring.push_back(ring);
    }
    // the attention row is read in tiles of kTile scores, so only one tile of shared memory is ever needed
    CK(cudaFuncSetAttribute((const void*) k_attn, cudaFuncAttributeMaxDynamicSharedMemorySize, kTile * 4));
    CK(cudaFuncSetAttribute((const void*) k_attn16, cudaFuncAttributeMaxDynamicSharedMemorySize, kTile * 4));
    CK(cudaFuncSetAttribute((const void*) k_attn8, cudaFuncAttributeMaxDynamicSharedMemorySize, kTile * 4));
    CK(cudaFuncSetAttribute((const void*) k_attn8_b, cudaFuncAttributeMaxDynamicSharedMemorySize, kTile * 4));
    CK(cudaFuncSetAttribute((const void*) k_attn4, cudaFuncAttributeMaxDynamicSharedMemorySize, kTile * 4));
    CK(cudaFuncSetAttribute((const void*) k_attn4_b, cudaFuncAttributeMaxDynamicSharedMemorySize, kTile * 4));
    CK(cudaFuncSetAttribute((const void*) k_attn_b<float>, cudaFuncAttributeMaxDynamicSharedMemorySize, kTile * 4));
    CK(cudaFuncSetAttribute((const void*) k_attn_b<__half>, cudaFuncAttributeMaxDynamicSharedMemorySize, kTile * 4));
}

std::string L(int64_t l, const char* s) { return "blk." + std::to_string(l) + "." + s; }

void embed(const Model& m, int tok, float* dst) {
    const Tensor& e = m.W("token_embd.weight");
    const int N = (int) m.n_embd;
    switch (e.type) {
    case T_Q8_0: k_row<T_Q8_0><<<4, 128>>>(e.d, e.row_bytes, tok, N, dst); break;
    case T_Q4_0: k_row<T_Q4_0><<<4, 128>>>(e.d, e.row_bytes, tok, N, dst); break;
    case T_Q4_K: k_row<T_Q4_K><<<4, 128>>>(e.d, e.row_bytes, tok, N, dst); break;
    case T_Q2_K: k_row<T_Q2_K><<<4, 128>>>(e.d, e.row_bytes, tok, N, dst); break;
    case T_Q3_K: k_row<T_Q3_K><<<4, 128>>>(e.d, e.row_bytes, tok, N, dst); break;
    case T_Q5_K: k_row<T_Q5_K><<<4, 128>>>(e.d, e.row_bytes, tok, N, dst); break;
    case T_Q6_K: k_row<T_Q6_K><<<4, 128>>>(e.d, e.row_bytes, tok, N, dst); break;
    case T_IQ4_XS: k_row<T_IQ4_XS><<<4, 128>>>(e.d, e.row_bytes, tok, N, dst); break;
    case T_Q4_M: k_row<T_Q4_M><<<4, 128>>>(e.d, e.row_bytes, tok, N, dst); break;
    case T_BF16: k_row<T_BF16><<<4, 128>>>(e.d, e.row_bytes, tok, N, dst); break;
    case T_F16: k_row<T_F16><<<4, 128>>>(e.d, e.row_bytes, tok, N, dst); break;
    default:
        std::fprintf(stderr, "muse-ref: token_embd type %d has no row reader\n", e.type);
        muse_exit(1);
    }
    CK(cudaGetLastError());
}

/// The same walk as k_gemv_iq4 over one tensor, with the dequant stripped: separates bytes/t from unpack ALU.
[[maybe_unused]] __global__ void k_gemv_iq4_raw(const uint8_t* W, size_t row_bytes, int n_in, float* y, int n_out, int rp) {
    const int rowi = blockIdx.x * kGemvRows + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (rowi >= n_out) return;
    const uint8_t* row = W + (size_t) rowi * row_bytes;
    uint32_t acc = 0;
    for (int c = lane; c < n_in / 32; c += 32) {
        const uint8_t* hb = rp ? row + n_in / 2 + 8 * (c >> 3) : row + 136 * (c >> 3);
        uint32_t s4 = 0;
        if (rp) {
            const uint4 qv = __ldg((const uint4*) (row + 16 * c));
            s4 = qv.x + qv.y + qv.z + qv.w;
        } else {
            const uint2* q2 = (const uint2*) (hb + 8 + 16 * (c & 7));
            const uint2 a = __ldg(q2), b = __ldg(q2 + 1);
            s4 = a.x + a.y + b.x + b.y;
        }
        acc += s4 + ld16(hb);
    }
    if (acc == 0xdeadbeefu && lane == 0) y[rowi] = 1.f;
}

int g_btime = -1;   // MUSE_BTIME=1: the engine reports its sections
#if defined(STRATA_MUSE_DFLASH)
#include "muse_dflash.cuh"
#endif
static inline bool btime_on() {
    if (g_btime < 0) g_btime = std::getenv("MUSE_BTIME") ? 1 : 0;
    return g_btime > 0;
}

/// One token through the model at position s.pos; the token's logits in s.logits (skipped, with want_logits false,
/// for prompt rows whose logits nothing reads).
void forward(const Model& m, State& s, int tok, bool want_logits = true) {
    const int N = (int) m.n_embd, H = (int) m.n_head, HKV = (int) m.n_head_kv, D = (int) m.head_dim,
              FF = (int) m.n_ff;
    const int B = 256;
    // the tiered layers, in order: each layer's three FFN tensors land in one scratch blob, and the next layer's
    // copy runs under the current layer's multiplies
    const auto& tl = m.tier.cold_layers;
    bool cpu = false;
#ifdef STRATA_MUSE_CPU_FFN
    const char* mode = std::getenv("MUSE_CPU_FFN");
    cpu = mode && std::strcmp(mode, "1") == 0 && !tl.empty();
#endif
    auto off_of = [&](const std::string& n) { return m.off.find(n) != m.off.end() ? m.off.find(n)->second : 0; };
    auto prefetch = [&](size_t li) {
        if (cpu || li >= tl.size()) return;
        const int sl = (int) (li % (size_t) m.kSlots);
        CK(cudaStreamWaitEvent(m.cstream, m.sfree[sl], 0));
        for (const char* s : {"ffn_gate.weight", "ffn_up.weight", "ffn_down.weight"}) {
            const std::string n = L(tl[li], s);
            const Tensor& w = m.W(n);
            CK(cudaMemcpyAsync(m.sbuf[sl] + off_of(n), w.h, w.bytes(), cudaMemcpyHostToDevice, m.cstream));
        }
        CK(cudaEventRecord(m.sready[sl], m.cstream));
    };
    for (size_t i = 0; i < (size_t) m.kSlots - 1; ++i) prefetch(i);
    const bool bt = btime_on();
    cudaEvent_t ev[5];
    double tacc[4] = {0, 0, 0, 0};
    if (bt) for (auto& e : ev) (void) cudaEventCreate(&e);   // MUSE_BTIME: best-effort timing instrumentation
    auto seg = [&](int i, int j, int k) {
        if (!bt) return;
        float ms = 0;
        if (cudaEventElapsedTime(&ms, ev[i], ev[j]) == cudaSuccess) tacc[k] += ms;
    };
    embed(m, tok, s.x);
    k_rms<<<1, kThreads>>>(s.x, nullptr, s.x, N, m.eps);   // the embedding norm
    dump3("embd_norm", -1, s.x);
    for (int64_t l = 0; l < m.n_layers; ++l) {
        const bool btl = bt && l == m.n_layers - 1;   // one layer's sections stand for all (read after the sync)
        if (btl) (void) cudaEventRecord(ev[0]);   // MUSE_BTIME: best-effort timing
        k_rms<<<1, kThreads>>>(s.x, m.F(L(l, "attn_norm.weight")), s.h, N, m.eps);
        dump3("attn_norm", (int) l, s.h);
        Tensor wq = m.W(L(l, "attn_q.weight")), wk = m.W(L(l, "attn_k.weight"));
        Tensor wv = m.W(L(l, "attn_v.weight")), wg = m.W(L(l, "attn_gate.weight"));
        const int nq = can_gemv_q(wq) + can_gemv_q(wk) + can_gemv_q(wv) + can_gemv_q(wg);
        if (nq >= 2) {
            k_quant_x<<<N / 32, 32>>>(s.h, g_xq, g_dxq, N);
            auto proj = [&](const Tensor& w, float* y) {
                if (can_gemv_q(w)) gemv_rows_q(w, y);
                else gemv(m, w, s.h, y);
            };
            proj(wq, s.q);
            proj(wk, s.k);
            proj(wv, s.v);
            proj(wg, s.gate);
        } else {
            gemv(m, wq, s.h, s.q);
            gemv(m, wk, s.h, s.k);
            gemv(m, wv, s.h, s.v);
            gemv(m, wg, s.h, s.gate);
        }
        if (btl) (void) cudaEventRecord(ev[1]);
        dump3("Qcur", (int) l, s.q);
        dump3("Kcur", (int) l, s.k);
        dump3("Vcur", (int) l, s.v);
        k_qk_norm<<<H, kThreads>>>(s.q, m.F(L(l, "attn_q_norm.weight")), D, m.eps);
        k_qk_norm<<<HKV, kThreads>>>(s.k, m.F(L(l, "attn_k_norm.weight")), D, m.eps);
        const bool windowed = m.is_swa(l);
        // a windowed layer ropes at the SWA theta, a full-attention layer at the plain one; only the
        // windowed layers rotate (the full ones are NoPE — docs/MUSE_GLIMMER.md)
        const float rbase = windowed ? m.rope_base_swa : m.rope_base;
        if (windowed) {
            k_rope<<<H, kThreads>>>(s.q, D, (int) m.n_rot, s.pos, rbase);
            k_rope<<<HKV, kThreads>>>(s.k, D, (int) m.n_rot, s.pos, rbase);
        }
        dump3("Qcur_rope", (int) l, s.q);
        dump3("Kcur_rope", (int) l, s.k);
        const int ring = s.ring[(size_t) l];
        if (s.kv4)
            k_append4<<<HKV * D / 32, 32>>>((uint8_t*) s.kc[l], (uint8_t*) s.vc[l], s.k, s.v, ring ? s.pos % ring : s.pos,
                                            HKV, D);
        else if (s.kv8)
            k_append8<<<HKV * D / 32, 32>>>((int8_t*) s.kc[l], (int8_t*) s.vc[l], s.k, s.v, ring ? s.pos % ring : s.pos,
                                            HKV, D);
        else if (s.kv16)
            k_append16<<<(HKV * D + B - 1) / B, B>>>((__half*) s.kc[l], (__half*) s.vc[l], s.k, s.v,
                                                     ring ? s.pos % ring : s.pos, HKV, D);
        else
            k_append<<<(HKV * D + B - 1) / B, B>>>((float*) s.kc[l], (float*) s.vc[l], s.k, s.v,
                                                   ring ? s.pos % ring : s.pos, s.ctx, HKV, D);
        const int p0 = windowed && m.swa > 0 ? (int) std::max<int64_t>(0, (int64_t) s.pos + 1 - m.swa) : 0;
        const size_t sc_bytes = (size_t) std::min<int64_t>(s.pos + 1 - p0, kTile) * sizeof(float);
        if (s.kv4)
            k_attn4<<<H, kThreads, sc_bytes>>>((const float*) s.q, (const uint8_t*) s.kc[l], (const uint8_t*) s.vc[l],
                                               s.gate, s.att, H, HKV, D, s.pos, p0, s.ctx, ring, 1.0f / sqrtf((float) D));
        else if (s.kv8 && D == 128 && kv_split_enabled(H, HKV, D)) {
            const int splits = kv_splits_max(H, HKV, D);
            const int sw = windowed && m.swa > 0 ? (int) m.swa : 0;
            k_gqa_attention_q8_split_s1<<<dim3(HKV, 1, splits), 256>>>(
                (const float*) s.q, (const int8_t*) s.kc[l], (const int8_t*) s.vc[l], s.kvp_o, s.kvp_m, s.kvp_l,
                s.pos, 1, H, HKV, D, sw, ring, true, 1.0f / sqrtf((float) D), splits);
            k_gqa_attention_q8_split_s2<<<dim3(H, 1), 128>>>(s.kvp_o, s.kvp_m, s.kvp_l, s.att, s.gate, H, D, splits);
        }
        else if (s.kv8 && D == 128)
            k_attn8_w<<<H, 256>>>((const float*) s.q, (const int8_t*) s.kc[l], (const int8_t*) s.vc[l], s.gate,
                                  s.att, H, HKV, D, s.pos, windowed && m.swa > 0 ? (int) m.swa : 0, ring,
                                  1.0f / sqrtf((float) D));
        else if (s.kv8)
            k_attn8<<<H, kThreads, sc_bytes>>>((const float*) s.q, (const int8_t*) s.kc[l], (const int8_t*) s.vc[l],
                                               s.gate, s.att, H, HKV, D, s.pos, p0, s.ctx, ring, 1.0f / sqrtf((float) D));
        else if (s.kv16)
            k_attn16<<<H, kThreads, sc_bytes>>>((const float*) s.q, (const __half*) s.kc[l], (const __half*) s.vc[l],
                                                s.gate, s.att, H, HKV, D, s.pos, p0, s.ctx, ring, 1.0f / sqrtf((float) D));
        else
            k_attn<<<H, kThreads, sc_bytes>>>((const float*) s.q, (const float*) s.kc[l], (const float*) s.vc[l],
                                              s.gate, s.att, H, HKV, D, s.pos, p0, s.ctx, ring, 1.0f / sqrtf((float) D));
        dump3("attn_raw", (int) l, s.att);
        if (btl) (void) cudaEventRecord(ev[2]);
        gemv(m, m.W(L(l, "attn_output.weight")), s.att, s.y);
        dump3("attn_out", (int) l, s.y);
        k_rms<<<1, kThreads>>>(s.y, m.F(L(l, "post_attention_norm.weight")), s.y, N, m.post_eps);
        k_add<<<(N + B - 1) / B, B>>>(s.x, s.y, N);
        dump3("ffn_inp", (int) l, s.x);
        if (btl) (void) cudaEventRecord(ev[3]);
        k_rms<<<1, kThreads>>>(s.x, m.F(L(l, "ffn_norm.weight")), s.h, N, m.eps);
#ifdef STRATA_MUSE_CPU_FFN
        if (cpu && m.tier.cold(l)) {
            // The #55 CPU experiment: one cold Q4_K FFN per token on the host. Only the activation and
            // the result cross PCIe; post-FFN norm and the residual stay on the GPU.
            const auto& gate = m.W(L(l, "ffn_gate.weight"));
            const auto& up = m.W(L(l, "ffn_up.weight"));
            const auto& down = m.W(L(l, "ffn_down.weight"));
            if (gate.type != T_Q4_K || up.type != T_Q4_K || down.type != T_Q4_K || !gate.h || !up.h || !down.h ||
                N % 256 || FF % 256) {
                std::fprintf(stderr, "MUSE_CPU_FFN requires block-aligned Q4_K weights\n");
                muse_exit(1);
            }
            std::vector<float> x(N), y(N);
            CK(cudaMemcpy(x.data(), s.h, N * sizeof(float), cudaMemcpyDeviceToHost));
            muse_cpu_ffn(gate.h, up.h, down.h, x.data(), y.data(), N, FF);
            CK(cudaMemcpy(s.y, y.data(), N * sizeof(float), cudaMemcpyHostToDevice));
        } else
#endif
#ifdef __HIPCC__
        if (s.graphs && s.graphs->run(m, s, (int) l)) {
            // The graph wrote s.y on the compute stream.
        } else
#endif
        {
            const bool tiered = m.tier.cold(l);
            const int sl = tiered ? (int) ((size_t) m.tier.ordinal[l] % (size_t) m.kSlots) : 0;
            if (tiered) {
                CK(cudaStreamWaitEvent(nullptr, m.sready[sl], 0));
                prefetch((size_t) m.tier.ordinal[l] + m.kSlots - 1);
            }
            auto gv = [&](const char* name, const Tensor& w, const float* x, float* y, bool quantized) {
                if (!tiered) {
                    if (quantized) gemv_rows_q(w, y);
                    else gemv_rows(w, x, y);
                    return;
                }
                const std::string n = L(l, name);
                Tensor r = w;
                r.d = m.sbuf[sl] + off_of(n);
                if (quantized) gemv_rows_q(r, y);
                else gemv_rows(r, x, y);
            };
            Tensor wfg = m.W(L(l, "ffn_gate.weight")), wfu = m.W(L(l, "ffn_up.weight"));
            const bool pair_q = can_gemv_q(wfg) && can_gemv_q(wfu);
            if (pair_q) k_quant_x<<<N / 32, 32>>>(s.h, g_xq, g_dxq, N);
            gv("ffn_gate.weight", wfg, s.h, s.fg, pair_q);
            gv("ffn_up.weight", wfu, s.h, s.fu, pair_q);
            k_swiglu<<<(FF + B - 1) / B, B>>>(s.fg, s.fu, s.fh, FF);
            gv("ffn_down.weight", m.W(L(l, "ffn_down.weight")), s.fh, s.y, false);
            if (tiered) CK(cudaEventRecord(m.sfree[sl], nullptr));
        }
        k_rms<<<1, kThreads>>>(s.y, m.F(L(l, "post_ffw_norm.weight")), s.y, N, m.post_eps);
        k_add<<<(N + B - 1) / B, B>>>(s.x, s.y, N);
        dump3("l_out", (int) l, s.x);
#if defined(STRATA_MUSE_DFLASH)
        if (g_dflash) g_dflash->tap((int) l, s.x, s.pos, 1);
#endif
        if (btl) (void) cudaEventRecord(ev[4]);
        CK(cudaGetLastError());
    }
#ifdef __HIPCC__
    if (s.graphs) s.graphs->warm = true;   // capture only after one ordinary token has launched
#endif
    if (want_logits) {
        k_rms<<<1, kThreads>>>(s.x, m.F("output_norm.weight"), s.h, N, m.eps);
        gemv(m, m.W("output.weight"), s.h, s.logits);
        k_scale<<<((int) m.n_vocab + B - 1) / B, B>>>(s.logits, (int) m.n_vocab, m.logit_scale);
        if (m.softcap > 0.f) k_softcap<<<((int) m.n_vocab + B - 1) / B, B>>>(s.logits, (int) m.n_vocab, m.softcap);
    }
    CK(cudaDeviceSynchronize());
    if (bt) {
        seg(0, 1, 0);
        seg(1, 2, 1);
        seg(2, 3, 2);
        seg(3, 4, 3);
        std::fprintf(stderr, "muse-ref: dtok %d: qkv %.1f attn %.1f out %.1f ffn %.1f ms (%.1f)\n", tok, tacc[0],
                     tacc[1], tacc[2], tacc[3], tacc[0] + tacc[1] + tacc[2] + tacc[3]);
    }
    ++s.pos;
}

struct BTime {
    cudaEvent_t e[4];
    BTime() {
        if (g_btime < 0) g_btime = std::getenv("MUSE_BTIME") ? 1 : 0;
        if (g_btime) for (auto& x : e) (void) cudaEventCreate(&x);   // MUSE_BTIME: best-effort timing
    }
    void mark(int i) { if (g_btime) (void) cudaEventRecord(e[i]); }
    void report(int n) {
        if (!g_btime) return;
        (void) cudaEventSynchronize(e[3]);   // MUSE_BTIME: timing is diagnostic only
        float a = 0, b = 0, c = 0, t = 0;
        (void) cudaEventElapsedTime(&a, e[0], e[1]);
        (void) cudaEventElapsedTime(&b, e[1], e[2]);
        (void) cudaEventElapsedTime(&c, e[2], e[3]);
        (void) cudaEventElapsedTime(&t, e[0], e[3]);
        std::fprintf(stderr, "muse-ref: batch %d rows: %.1f ms total, last layer attn %.2f, ffn %.2f, rest %.2f\n", n,
                     t, a, b, c);
    }
};

/// n tokens at positions s.pos .. s.pos+n-1 in one pass (the batched-prefill form of forward): every projection is
/// a GEMM over the rows, attention one row at a time against the cache; the last row's logits in s.logits.
[[maybe_unused]] void forward_batch(const Model& m, State& s, const int* toks, int n, bool want_logits = true,
                                    const float* emb = nullptr) {
    if (n <= 0) return;
    if (n > s.batch) {
        std::fprintf(stderr, "muse-ref: forward_batch of %d rows into a %d-row workspace\n", n, s.batch);
        muse_exit(1);
    }
    const int N = (int) m.n_embd, H = (int) m.n_head, HKV = (int) m.n_head_kv, D = (int) m.head_dim,
              FF = (int) m.n_ff;
    const int B = 256, pos0 = s.pos;
    const auto& tl = m.tier.cold_layers;
    auto off_of = [&](const std::string& nm) { return m.off.find(nm) != m.off.end() ? m.off.find(nm)->second : 0; };
    auto prefetch = [&](size_t li) {
        if (li >= tl.size()) return;
        const int sl = (int) (li % (size_t) m.kSlots);
        CK(cudaStreamWaitEvent(m.cstream, m.sfree[sl], 0));
        for (const char* nm : {"ffn_gate.weight", "ffn_up.weight", "ffn_down.weight"}) {
            const std::string fn = L(tl[li], nm);
            const Tensor& w = m.W(fn);
            CK(cudaMemcpyAsync(m.sbuf[sl] + off_of(fn), w.h, w.bytes(), cudaMemcpyHostToDevice, m.cstream));
        }
        CK(cudaEventRecord(m.sready[sl], m.cstream));
    };
    for (size_t i = 0; i < (size_t) m.kSlots - 1; ++i) prefetch(i);
    BTime bt;
    bt.mark(0);
    if (emb) CK(cudaMemcpyAsync(s.xb, emb, (size_t) n * N * sizeof(float), cudaMemcpyHostToDevice));
    else for (int t = 0; t < n; ++t) embed(m, toks[t], s.xb + (size_t) t * N);
    k_rms<<<n, kThreads>>>(s.xb, nullptr, s.xb, N, m.eps);
    for (int64_t l = 0; l < m.n_layers; ++l) {
        k_rms<<<n, kThreads>>>(s.xb, m.F(L(l, "attn_norm.weight")), s.hb, N, m.eps);
        Tensor wq = m.W(L(l, "attn_q.weight")), wk = m.W(L(l, "attn_k.weight"));
        Tensor wv = m.W(L(l, "attn_v.weight")), wg = m.W(L(l, "attn_gate.weight"));
        const int nq = can_gemm_q(wq, n) + can_gemm_q(wk, n) + can_gemm_q(wv, n) + can_gemm_q(wg, n);
        if (nq >= 2) {
            k_quant_xb<<<n * (N / 32), 32>>>(s.hb, g_xqb, g_dxqb, N);
            auto proj = [&](const Tensor& w, float* y) {
                if (can_gemm_q(w, n)) gemm_rows_q(w, y, n);
                else gemm_rows(w, s.hb, y, n);
            };
            proj(wq, s.qb);
            proj(wk, s.kb);
            proj(wv, s.vb);
            proj(wg, s.gateb);
        } else {
            gemm_rows(wq, s.hb, s.qb, n);
            gemm_rows(wk, s.hb, s.kb, n);
            gemm_rows(wv, s.hb, s.vb, n);
            gemm_rows(wg, s.hb, s.gateb, n);
        }
        k_qk_norm_b<<<dim3(H, n), kThreads>>>(s.qb, m.F(L(l, "attn_q_norm.weight")), D, H, m.eps);
        k_qk_norm_b<<<dim3(HKV, n), kThreads>>>(s.kb, m.F(L(l, "attn_k_norm.weight")), D, HKV, m.eps);
        const bool windowed = m.is_swa(l);
        // as in the decode path: SWA theta on windowed layers, plain theta on full ones (NoPE here)
        const float rbase = windowed ? m.rope_base_swa : m.rope_base;
        if (windowed) {
            k_rope_b<<<dim3(H, n), kThreads>>>(s.qb, D, (int) m.n_rot, H, pos0, rbase);
            k_rope_b<<<dim3(HKV, n), kThreads>>>(s.kb, D, (int) m.n_rot, HKV, pos0, rbase);
        }
        const int ring = s.ring[(size_t) l];
        if (s.kv4)
            k_append4_b<<<dim3(HKV * D / 32, n), 32>>>((uint8_t*) s.kc[l], (uint8_t*) s.vc[l], s.kb, s.vb, pos0, HKV, D,
                                                       ring);
        else if (s.kv8)
            k_append8_b<<<dim3(HKV * D / 32, n), 32>>>((int8_t*) s.kc[l], (int8_t*) s.vc[l], s.kb, s.vb, pos0, HKV, D,
                                                            ring);
        else if (s.kv16)
            k_append16_b<<<dim3((HKV * D + B - 1) / B, n), B>>>((__half*) s.kc[l], (__half*) s.vc[l], s.kb, s.vb,
                                                                pos0, HKV, D, ring);
        else
            k_append_b<<<dim3((HKV * D + B - 1) / B, n), B>>>((float*) s.kc[l], (float*) s.vc[l], s.kb, s.vb, pos0,
                                                              HKV, D, ring);
        const int swa = windowed && m.swa > 0 ? (int) m.swa : 0;
        const size_t sc_bytes = (size_t) std::min<int64_t>(std::min<int64_t>(swa ? swa : s.pos + n, s.ctx), kTile) * sizeof(float);
        if (s.kv4)
            k_attn4_b<<<dim3(H, n), kThreads, sc_bytes>>>((const float*) s.qb, (const uint8_t*) s.kc[l],
                                                          (const uint8_t*) s.vc[l], s.gateb, s.attb, H, HKV, D, pos0, swa,
                                                          ring, 1.0f / sqrtf((float) D));
        else if (s.kv8 && D == 128 && kv_split_enabled(H, HKV, D) && n <= 16) {
            const int splits = std::min(32, kv_splits_max(H, HKV, D));
            k_gqa_attention_q8_split_s1<<<dim3(HKV, (n + 3) / 4, splits), 256>>>(
                (const float*) s.qb, (const int8_t*) s.kc[l], (const int8_t*) s.vc[l], s.kvp_o, s.kvp_m, s.kvp_l,
                pos0, n, H, HKV, D, swa, ring, true, 1.0f / sqrtf((float) D), splits);
            k_gqa_attention_q8_split_s2<<<dim3(H, n), 128>>>(s.kvp_o, s.kvp_m, s.kvp_l, s.attb, s.gateb, H, D, splits);
        }
        else if (s.kv8 && D == 128)
            k_attn8_w<<<dim3(H, n), 256>>>((const float*) s.qb, (const int8_t*) s.kc[l], (const int8_t*) s.vc[l],
                                           s.gateb, s.attb, H, HKV, D, pos0, swa, ring, 1.0f / sqrtf((float) D));
        else if (s.kv8)
            k_attn8_b<<<dim3(H, n), kThreads, sc_bytes>>>((const float*) s.qb, (const int8_t*) s.kc[l],
                                                          (const int8_t*) s.vc[l], s.gateb, s.attb, H, HKV, D, pos0, swa, ring, 1.0f / sqrtf((float) D));
        else if (s.kv16)
            k_attn_b<__half><<<dim3(H, n), kThreads, sc_bytes>>>((const float*) s.qb, (const __half*) s.kc[l],
                                                                 (const __half*) s.vc[l], s.gateb, s.attb, H, HKV, D,
                                                                 pos0, swa, ring, 1.0f / sqrtf((float) D));
        else
            k_attn_b<float><<<dim3(H, n), kThreads, sc_bytes>>>((const float*) s.qb, (const float*) s.kc[l],
                                                                (const float*) s.vc[l], s.gateb, s.attb, H, HKV, D,
                                                                pos0, swa, ring, 1.0f / sqrtf((float) D));
        gemm_rows(m.W(L(l, "attn_output.weight")), s.attb, s.yb, n);
        k_rms<<<n, kThreads>>>(s.yb, m.F(L(l, "post_attention_norm.weight")), s.yb, N, m.post_eps);
        k_add<<<(n * N + B - 1) / B, B>>>(s.xb, s.yb, n * N);
        if (l + 1 == m.n_layers) bt.mark(1);
        k_rms<<<n, kThreads>>>(s.xb, m.F(L(l, "ffn_norm.weight")), s.hb, N, m.eps);
        const bool tiered = m.tier.cold(l);
        const int sl = tiered ? (int) ((size_t) m.tier.ordinal[l] % (size_t) m.kSlots) : 0;
        if (tiered) {
            CK(cudaStreamWaitEvent(nullptr, m.sready[sl], 0));
            prefetch((size_t) m.tier.ordinal[l] + m.kSlots - 1);
        }
        auto gv = [&](const char* name, const Tensor& w, const float* x, float* y, bool quantized) {
            if (!tiered) {
                if (quantized) gemm_rows_q(w, y, n);
                else gemm_rows(w, x, y, n);
                return;
            }
            const std::string fn = L(l, name);
            Tensor r = w;
            r.d = m.sbuf[sl] + off_of(fn);
            if (quantized) gemm_rows_q(r, y, n);
            else gemm_rows(r, x, y, n);
        };
        Tensor wfg = m.W(L(l, "ffn_gate.weight")), wfu = m.W(L(l, "ffn_up.weight"));
        const bool pair_q = can_gemm_q(wfg, n) && can_gemm_q(wfu, n);
        if (pair_q) k_quant_xb<<<n * (N / 32), 32>>>(s.hb, g_xqb, g_dxqb, N);
        gv("ffn_gate.weight", wfg, s.hb, s.fgb, pair_q);
        gv("ffn_up.weight", wfu, s.hb, s.fub, pair_q);
        k_swiglu<<<(n * FF + B - 1) / B, B>>>(s.fgb, s.fub, s.fhb, n * FF);
        gv("ffn_down.weight", m.W(L(l, "ffn_down.weight")), s.fhb, s.yb, false);
        if (tiered) CK(cudaEventRecord(m.sfree[sl], nullptr));
        k_rms<<<n, kThreads>>>(s.yb, m.F(L(l, "post_ffw_norm.weight")), s.yb, N, m.post_eps);
        k_add<<<(n * N + B - 1) / B, B>>>(s.xb, s.yb, n * N);
#if defined(STRATA_MUSE_DFLASH)
        if (g_dflash) g_dflash->tap((int) l, s.xb, pos0, n);
#endif
        if (l + 1 == m.n_layers) bt.mark(2);
        CK(cudaGetLastError());
    }
    bt.mark(3);
    bt.report(n);
    if (want_logits) {
        k_rms<<<1, kThreads>>>(s.xb + (size_t) (n - 1) * N, m.F("output_norm.weight"), s.hb, N, m.eps);
        gemv_rows(m.W("output.weight"), s.hb, s.logits);
        k_scale<<<((int) m.n_vocab + B - 1) / B, B>>>(s.logits, (int) m.n_vocab, m.logit_scale);
        if (m.softcap > 0.f) k_softcap<<<((int) m.n_vocab + B - 1) / B, B>>>(s.logits, (int) m.n_vocab, m.softcap);
    }
    CK(cudaDeviceSynchronize());
    s.pos += n;
}

std::vector<int> parse_ids(const std::string& s) {
    std::vector<int> v;
    size_t i = 0;
    while (i < s.size()) {
        while (i < s.size() && (std::isspace((unsigned char) s[i]) || s[i] == ',')) ++i;
        if (i >= s.size()) break;
        errno = 0;
        char* end = nullptr;
        const long val = std::strtol(s.c_str() + i, &end, 10);
        if (end == s.c_str() + i) {
            std::fprintf(stderr, "strata-muse: --tokens: no digits at offset %zu\n", i);
            muse_exit(2);
        }
        if (errno == ERANGE || val < INT_MIN || val > INT_MAX) {
            std::fprintf(stderr, "strata-muse: --tokens: the id at offset %zu does not fit an int\n", i);
            muse_exit(2);
        }
        v.push_back((int) val);
        i = (size_t) (end - s.c_str());
        if (i < s.size() && !std::isspace((unsigned char) s[i]) && s[i] != ',') {
            std::fprintf(stderr, "strata-muse: --tokens: unexpected '%c' at offset %zu\n", s[i], i);
            muse_exit(2);
        }
    }
    return v;
}

}  // namespace
