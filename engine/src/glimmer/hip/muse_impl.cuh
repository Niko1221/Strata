// src/museglimmer/muse_impl.cuh - the Muse Glimmer 30B load, state and one-token forward that the exactness reference
// (muse_ref.cu) and the serve engine (muse_engine.cu) share.  Included by one translation unit each.
#pragma once
#include "../glimmer_config.hpp"
#if defined(__HIPCC__) && !defined(STRATA_USE_HIP)
#define STRATA_USE_HIP
#endif
#include "../nc_iq_tables.hpp"
#include "strata/artifact/gguf_reader.hpp"

#include "muse_tier.hpp"
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#define CK(x)                                                                  \
    do {                                                                       \
        const cudaError_t e_ = (x);                                            \
        if (e_ != cudaSuccess) {                                               \
            throw strata::glimmer::CudaError(                                  \
                std::string("strata-muse: ") + __FILE__ + ":" +                \
                std::to_string(__LINE__) + ": " + cudaGetErrorString(e_));     \
        }                                                                      \
    } while (0)

#ifdef STRATA_MUSE_CPU_FFN
void muse_cpu_ffn(const uint8_t*, const uint8_t*, const uint8_t*, const float*, float*, int, int);
#endif

namespace {

enum : int { T_F32 = 0, T_F16 = 1, T_Q8_0 = 8, T_Q4_K = 12, T_Q5_K = 13, T_Q6_K = 14, T_IQ4_XS = 23, T_BF16 = 30 };

struct DevBuf {
    void* p = nullptr;
    DevBuf() = default;
    explicit DevBuf(void* ptr) noexcept : p(ptr) {}
    DevBuf(const DevBuf&) = delete;
    DevBuf& operator=(const DevBuf&) = delete;
    DevBuf(DevBuf&& o) noexcept : p(o.p) { o.p = nullptr; }
    DevBuf& operator=(DevBuf&& o) noexcept {
        if (this != &o) {
            reset();
            p = o.p;
            o.p = nullptr;
        }
        return *this;
    }
    ~DevBuf() { reset(); }
    void reset() noexcept {
        if (p) {
            (void)cudaFree(p);
            p = nullptr;
        }
    }
    void* get() const noexcept { return p; }
    template <typename T> T* as() const noexcept { return static_cast<T*>(p); }
    void* release() noexcept {
        void* out = p;
        p = nullptr;
        return out;
    }
};

struct HostBuf {
    void* p = nullptr;
    HostBuf() = default;
    explicit HostBuf(void* ptr) noexcept : p(ptr) {}
    HostBuf(const HostBuf&) = delete;
    HostBuf& operator=(const HostBuf&) = delete;
    HostBuf(HostBuf&& o) noexcept : p(o.p) { o.p = nullptr; }
    HostBuf& operator=(HostBuf&& o) noexcept {
        if (this != &o) {
            reset();
            p = o.p;
            o.p = nullptr;
        }
        return *this;
    }
    ~HostBuf() { reset(); }
    void reset() noexcept {
        if (p) {
            (void)cudaFreeHost(p);
            p = nullptr;
        }
    }
    void* get() const noexcept { return p; }
    template <typename T> T* as() const noexcept { return static_cast<T*>(p); }
    void* release() noexcept {
        void* out = p;
        p = nullptr;
        return out;
    }
};

DevBuf dev_alloc_bytes(size_t bytes, bool zero = false) {
    void* raw = nullptr;
    CK(cudaMalloc(&raw, bytes));
    DevBuf buf(raw);
    if (zero && bytes > 0) CK(cudaMemset(buf.get(), 0, bytes));
    return buf;
}

HostBuf host_alloc_bytes(size_t bytes, unsigned int flags) {
    void* raw = nullptr;
    CK(cudaHostAlloc(&raw, bytes, flags));
    return HostBuf(raw);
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

using strata::nemochonk::iq::c_kvalues_iq4nl;

/// The 32 values of chunk `c` of one row (`row` = the row's first byte).
template <int T> __device__ void deq32(const uint8_t* row, int c, float* out) {
    if constexpr (T == T_F32) {
        const float* r = (const float*) row + 32 * c;
        for (int l = 0; l < 32; ++l) out[l] = r[l];
    } else if constexpr (T == T_F16) {
        const uint8_t* r = row + 64 * c;
        for (int l = 0; l < 32; ++l) out[l] = h2f(ld16(r + 2 * l));
    } else if constexpr (T == T_BF16) {
        const uint8_t* r = row + 64 * c;
        for (int l = 0; l < 32; ++l) out[l] = __uint_as_float((uint32_t) ld16(r + 2 * l) << 16);
    } else if constexpr (T == T_Q8_0) {
        const uint8_t* b = row + 34 * c;
        const float d = h2f(ld16(b));
        const int8_t* q = (const int8_t*) (b + 2);
        for (int l = 0; l < 32; ++l) out[l] = d * (float) q[l];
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
            out[j] = dl * (float) c_kvalues_iq4nl[qs[j] & 0xf];
            out[j + 16] = dl * (float) c_kvalues_iq4nl[qs[j] >> 4];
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
/// When xsum is non-null, writes two signed int16 16-element half-sums per group (never merged in FP32).
__global__ void k_quant_x(const float* x, int8_t* q, float* dx, int n, int16_t* xsum = nullptr) {
    const int c = blockIdx.x;
    float amax = 0.f;
    int nonfinite = 0;
    for (int i = threadIdx.x; i < 32; i += blockDim.x) {
        const float v = x[(size_t) c * 32 + i];
        if (!isfinite(v)) nonfinite = 1;
        else amax = fmaxf(amax, fabsf(v));
    }
    for (int s = 16; s; s >>= 1) {
        amax = fmaxf(amax, __shfl_down_sync(0xffffffffu, amax, s));
        nonfinite |= __shfl_down_sync(0xffffffffu, nonfinite, s);
    }
    amax = __shfl_sync(0xffffffffu, amax, 0);
    nonfinite = __shfl_sync(0xffffffffu, nonfinite, 0);
    const float d = nonfinite ? NAN : (amax / 127.f);
    if (threadIdx.x == 0) dx[c] = d;
    const float inv_scale = (!nonfinite && d > 0.f) ? (127.f / amax) : 0.f;
    const bool valid_scale = isfinite(inv_scale) && inv_scale > 0.f;
    int hs = 0;
    for (int i = threadIdx.x; i < 32; i += blockDim.x) {
        const int8_t qv = static_cast<int8_t>(valid_scale ? lrintf(x[(size_t) c * 32 + i] * inv_scale) : 0);
        q[(size_t) c * 32 + i] = qv;
        hs += (int) qv;
    }
    if (xsum && blockDim.x == 32) {
        for (int s = 8; s; s >>= 1) hs += __shfl_down_sync(0xffffffffu, hs, s, 16);
        if (threadIdx.x == 0) xsum[(size_t) c * 2] = static_cast<int16_t>(hs);
        if (threadIdx.x == 16) xsum[(size_t) c * 2 + 1] = static_cast<int16_t>(hs);
    }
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
            wv[j] = c_kvalues_iq4nl[qb & 0xf];
            wv[j + 16] = c_kvalues_iq4nl[qb >> 4];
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
    if (threadIdx.x < half) {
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
    if (threadIdx.x < half) {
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
    extern __shared__ float sc[];   // one tile of scores
    __shared__ float sh[kThreads];
    const int h = blockIdx.x, kvh = h / (H / HKV);
    const float* qh = q + (size_t) h * D;
    const int n_pos = pos + 1 - p0;
    const bool has = threadIdx.x < D;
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
    extern __shared__ float sc[];
    __shared__ float sh[kThreads];
    const int h = blockIdx.x, kvh = h / (H / HKV);
    const float* qh = q + (size_t) h * D;
    const int n_pos = pos + 1 - p0;
    const bool has = threadIdx.x < D;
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
        int nonfinite = !isfinite(x);
        float ax = nonfinite ? 0.f : fabsf(x);
#pragma unroll
        for (int o = 16; o; o >>= 1) {
            ax = fmaxf(ax, __shfl_xor_sync(0xffffffffu, ax, o));
            nonfinite |= __shfl_xor_sync(0xffffffffu, nonfinite, o);
        }
        const float d = nonfinite ? NAN : (fmaxf(ax, 1e-8f) / 127.f);
        cell[g * 32 + lane] = nonfinite ? (int8_t) 0 : (int8_t) lrintf(x / d);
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
        int nonfinite = !isfinite(x);
        float ax = nonfinite ? 0.f : fabsf(x);
#pragma unroll
        for (int o = 16; o; o >>= 1) {
            ax = fmaxf(ax, __shfl_xor_sync(0xffffffffu, ax, o));
            nonfinite |= __shfl_xor_sync(0xffffffffu, nonfinite, o);
        }
        const float d = nonfinite ? NAN : (fmaxf(ax, 1e-8f) / 127.f);
        cell[g * 32 + lane] = nonfinite ? (int8_t) 0 : (int8_t) lrintf(x / d);
        if (lane == 0) ((__half*) (cell + nv))[g] = __float2half(d);
    }
}

/// k_attn16 for the q8 cache.
__global__ void k_attn8(const float* q, const int8_t* kc, const int8_t* vc, const float* gate, float* out, int H,
                        int HKV, int D, int pos, int p0, int ctx, int ring, float scale) {
    extern __shared__ float sc[];
    __shared__ float sh[kThreads];
    const int h = blockIdx.x, kvh = h / (H / HKV), nv = HKV * D;
    const float* qh = q + (size_t) h * D;
    const int n_pos = pos + 1 - p0;
    const bool has = threadIdx.x < D;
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
    const bool has = threadIdx.x < D;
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
    const bool has = threadIdx.x < D;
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
        int nonfinite = !isfinite(x);
        float ax = nonfinite ? 0.f : fabsf(x);
#pragma unroll
        for (int o = 16; o; o >>= 1) {
            ax = fmaxf(ax, __shfl_xor_sync(0xffffffffu, ax, o));
            nonfinite |= __shfl_xor_sync(0xffffffffu, nonfinite, o);
        }
        const float d = nonfinite ? NAN : (fmaxf(ax, 1e-8f) / 7.f);
        const int q = nonfinite ? 8 : min(15, max(0, (int) lrintf(x / d) + 8));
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
        int nonfinite = !isfinite(x);
        float ax = nonfinite ? 0.f : fabsf(x);
#pragma unroll
        for (int o = 16; o; o >>= 1) {
            ax = fmaxf(ax, __shfl_xor_sync(0xffffffffu, ax, o));
            nonfinite |= __shfl_xor_sync(0xffffffffu, nonfinite, o);
        }
        const float d = nonfinite ? NAN : (fmaxf(ax, 1e-8f) / 7.f);
        const int q = nonfinite ? 8 : min(15, max(0, (int) lrintf(x / d) + 8));
        const int hi = __shfl_down_sync(0xffffffffu, q, 1);   // the pair's odd value
        if ((lane & 1) == 0) cell[g * 16 + lane / 2] = (uint8_t) (q | (hi << 4));
        if (lane == 0) ((__half*) (cell + nv / 2))[g] = __float2half(d);
    }
}

/// k_attn16 for the q4 cache.
__global__ void k_attn4(const float* q, const uint8_t* kc, const uint8_t* vc, const float* gate, float* out, int H,
                        int HKV, int D, int pos, int p0, int ctx, int ring, float scale) {
    extern __shared__ float sc[];
    __shared__ float sh[kThreads];
    const int h = blockIdx.x, kvh = h / (H / HKV), nv = HKV * D, st = kv4_stride(HKV, D);
    const float* qh = q + (size_t) h * D;
    const int n_pos = pos + 1 - p0;
    const bool has = threadIdx.x < D;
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
    const bool has = threadIdx.x < D;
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
struct Scratch {
    int iq4rp = 0;
    int8_t* xq = nullptr;     // int8 activation scratch of the dp4a gemv (n_ff values)
    float* dxq = nullptr;
    int16_t* xsum = nullptr;  // two signed int16 16-element half-sums per 32-element group
    int8_t* xqb = nullptr;    // batched form: xqb_rows rows of n_ff, with their 32-value scales
    float* dxqb = nullptr;
    int16_t* xsumb = nullptr;
    size_t xqb_rows = 0;
};

template <int T> void gemv_t(const uint8_t* w, size_t row_bytes, int64_t n_in, int64_t n_out, const float* x,
                             float* y) {
    k_gemv<T><<<(int) n_out, kThreads>>>(w, row_bytes, (int) n_in, x, y, (int) n_out);
}

#include "muse_q4_hip.cuh"

bool can_gemv_q(const Scratch& sc, const Tensor& w) {
    return (w.type == T_IQ4_XS || w.type == T_Q6_K || muse_q4_hip_enabled(w)) && sc.xq;
}

/// A projection whose activation is already in sc.xq/sc.dxq. Keeping this separate from gemv_rows lets Q/K/V/gate and
/// the two FFN input projections share one quantization without changing the generic-type fallback.
void gemv_rows_q(const Scratch& sc, const Tensor& w, float* y) {
    if (w.type == T_Q4_K) return muse_q4_hip(w, sc.xq, sc.dxq, sc.xsum, y, 1);
    const int n_in = (int) w.shape[0];
    if (w.type == T_IQ4_XS)
        k_gemv_iq4<<<((int) w.shape[1] + kGemvRows - 1) / kGemvRows, 32 * kGemvRows>>>(w.d, w.row_bytes, n_in, sc.xq,
                                                                                      sc.dxq, y, (int) w.shape[1],
                                                                                      sc.iq4rp);
    else
        k_gemv_q6<<<((int) w.shape[1] + kGemvRows - 1) / kGemvRows, 32 * kGemvRows>>>(w.d, w.row_bytes, n_in, sc.xq,
                                                                                     sc.dxq, y, (int) w.shape[1]);
    CK(cudaGetLastError());
}

void gemv_rows(const Scratch& sc, const Tensor& w, const float* x, float* y) {
    if (can_gemv_q(sc, w)) {
        const int n_in = (int) w.shape[0];
        k_quant_x<<<n_in / 32, 32>>>(x, sc.xq, sc.dxq, n_in, sc.xsum);
        gemv_rows_q(sc, w, y);
        return;
    }
    if (w.type == T_IQ4_XS && sc.iq4rp) {
        // the generic kernels read the standard 136-byte block layout: a repacked tensor would decode as garbage
        throw std::runtime_error("strata-muse: an IQ4_XS tensor in the row-split layout needs the dp4a scratch");
    }
    switch (w.type) {
    case T_F32: gemv_t<T_F32>(w.d, w.row_bytes, w.shape[0], w.shape[1], x, y); break;
    case T_F16: gemv_t<T_F16>(w.d, w.row_bytes, w.shape[0], w.shape[1], x, y); break;
    case T_BF16: gemv_t<T_BF16>(w.d, w.row_bytes, w.shape[0], w.shape[1], x, y); break;
    case T_Q8_0: gemv_t<T_Q8_0>(w.d, w.row_bytes, w.shape[0], w.shape[1], x, y); break;
    case T_Q4_K: gemv_t<T_Q4_K>(w.d, w.row_bytes, w.shape[0], w.shape[1], x, y); break;
    case T_Q5_K: gemv_t<T_Q5_K>(w.d, w.row_bytes, w.shape[0], w.shape[1], x, y); break;
    case T_Q6_K: gemv_t<T_Q6_K>(w.d, w.row_bytes, w.shape[0], w.shape[1], x, y); break;
    case T_IQ4_XS: gemv_t<T_IQ4_XS>(w.d, w.row_bytes, w.shape[0], w.shape[1], x, y); break;
    default:
        throw std::runtime_error("strata-muse: no kernel for ggml type " + std::to_string(w.type));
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
        wv[j] = c_kvalues_iq4nl[qb & 0xf];
        wv[j + 16] = c_kvalues_iq4nl[qb >> 4];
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
__global__ void k_quant_xb(const float* x, int8_t* q, float* dx, int n, int16_t* xsum = nullptr) {
    const size_t c = blockIdx.x;
    float amax = 0.f;
    int nonfinite = 0;
    for (int i = threadIdx.x; i < 32; i += blockDim.x) {
        const float v = x[c * 32 + i];
        if (!isfinite(v)) nonfinite = 1;
        else amax = fmaxf(amax, fabsf(v));
    }
    for (int s = 16; s; s >>= 1) {
        amax = fmaxf(amax, __shfl_down_sync(0xffffffffu, amax, s));
        nonfinite |= __shfl_down_sync(0xffffffffu, nonfinite, s);
    }
    amax = __shfl_sync(0xffffffffu, amax, 0);
    nonfinite = __shfl_sync(0xffffffffu, nonfinite, 0);
    if (threadIdx.x == 0) dx[c] = nonfinite ? NAN : (amax / 127.f);
    const float inv_scale = (!nonfinite && amax > 0.f) ? (127.f / amax) : 0.f;
    const bool valid_scale = isfinite(inv_scale) && inv_scale > 0.f;
    int hs = 0;
    for (int i = threadIdx.x; i < 32; i += blockDim.x) {
        const int8_t qv = static_cast<int8_t>(valid_scale ? lrintf(x[c * 32 + i] * inv_scale) : 0);
        q[c * 32 + i] = qv;
        hs += (int) qv;
    }
    if (xsum && blockDim.x == 32) {
        for (int s = 8; s; s >>= 1) hs += __shfl_down_sync(0xffffffffu, hs, s, 16);
        if (threadIdx.x == 0) xsum[c * 2] = static_cast<int16_t>(hs);
        if (threadIdx.x == 16) xsum[c * 2 + 1] = static_cast<int16_t>(hs);
    }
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
    if (threadIdx.x < kGemmRows && o0 + threadIdx.x < n_out)
        iq4_deq_i(W + (size_t) (o0 + threadIdx.x) * row_bytes, n_in, 0, ws[0][threadIdx.x], wsp[0][threadIdx.x], rp);
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    const int8_t* xbase = xq + (size_t) (t0 + tok) * n_in;
    const float* dbase = dx + (size_t) (t0 + tok) * nc;
    for (int c = 0; c < nc; ++c) {
        __syncthreads();
        if (threadIdx.x < kGemmRows && o0 + threadIdx.x < n_out && c + 1 < nc)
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
    if (threadIdx.x < kGemmRows && o0 + threadIdx.x < n_out)
        q6_deq_i(W + (size_t) (o0 + threadIdx.x) * row_bytes, 0, ws[0][threadIdx.x], ws0[0][threadIdx.x],
                 ws1[0][threadIdx.x]);
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    const int8_t* xbase = xq + (size_t) (t0 + tok) * n_in;
    const float* dbase = dx + (size_t) (t0 + tok) * nc;
    for (int c = 0; c < nc; ++c) {
        __syncthreads();
        if (threadIdx.x < kGemmRows && o0 + threadIdx.x < n_out && c + 1 < nc)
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

bool can_gemm_q(const Scratch& sc, const Tensor& w, int nt) {
    return (w.type == T_IQ4_XS || w.type == T_Q6_K || muse_q4_hip_enabled(w)) && nt >= 1 && sc.xqb && (size_t) nt <= sc.xqb_rows;
}

/// The batched form of gemv_rows_q: sc.xqb/sc.dxqb already contain all nt rows of the activation.
void gemm_rows_q(const Scratch& sc, const Tensor& w, float* y, int nt) {
    if (w.type == T_Q4_K) return muse_q4_hip(w, sc.xqb, sc.dxqb, sc.xsumb, y, nt);
    const int n_in = (int) w.shape[0];
    const dim3 grid((nt + kGemmToks - 1) / kGemmToks, (int) ((w.shape[1] + kGemmRows - 1) / kGemmRows));
    if (w.type == T_IQ4_XS)
        k_gemm_iq4<<<grid, 256>>>(w.d, w.row_bytes, n_in, sc.xqb, sc.dxqb, y, (int) w.shape[1], nt, sc.iq4rp);
    else
        k_gemm_q6<<<grid, 256>>>(w.d, w.row_bytes, n_in, sc.xqb, sc.dxqb, y, (int) w.shape[1], nt);
    CK(cudaGetLastError());
}

/// y[t][o] = W[o] . x[t] for nt tokens (x [nt][n_in], y [nt][n_out]); the same dot as a gemv per row.
void gemm_rows(const Scratch& sc, const Tensor& w, const float* x, float* y, int nt) {
    if (can_gemm_q(sc, w, nt)) {
        const int n_in = (int) w.shape[0];
        k_quant_xb<<<nt * (n_in / 32), 32>>>(x, sc.xqb, sc.dxqb, n_in, sc.xsumb);
        gemm_rows_q(sc, w, y, nt);
        return;
    }
    const dim3 grid((nt + kGemvT - 1) / kGemvT, (int) ((w.shape[1] + kGemvR - 1) / kGemvR));
    if (w.type == T_IQ4_XS && sc.iq4rp) {
        throw std::runtime_error("strata-muse: an IQ4_XS tensor in the row-split layout needs the dp4a batched scratch");
    }
    auto go = [&](auto tag) {
        constexpr int T = decltype(tag)::value;
        k_gemm<T><<<grid, 256>>>(w.d, w.row_bytes, (int) w.shape[0], x, y, (int) w.shape[1], nt);
    };
    switch (w.type) {
    case T_F32: go(std::integral_constant<int, T_F32>{}); break;
    case T_F16: go(std::integral_constant<int, T_F16>{}); break;
    case T_BF16: go(std::integral_constant<int, T_BF16>{}); break;
    case T_Q8_0: go(std::integral_constant<int, T_Q8_0>{}); break;
    case T_Q4_K: go(std::integral_constant<int, T_Q4_K>{}); break;
    case T_Q5_K: go(std::integral_constant<int, T_Q5_K>{}); break;
    case T_Q6_K: go(std::integral_constant<int, T_Q6_K>{}); break;
    case T_IQ4_XS: go(std::integral_constant<int, T_IQ4_XS>{}); break;
    default:
        throw std::runtime_error("strata-muse: no kernel for ggml type " + std::to_string(w.type));
    }
    CK(cudaGetLastError());
}

/// y = W x.  A tiered tensor's bytes are copied from pinned host memory into the model's scratch first (the same
/// quantized bytes the resident copy would hold, so the numbers do not change).
void gemv(const Model& m, const Scratch& sc, const Tensor& w, const float* x, float* y);

/// A 1-D tensor as f32 on the device (F32 as is, BF16/F16 widened at load).
struct Model {
    int64_t n_embd = 0, n_layers = 0, n_head = 0, n_head_kv = 0, head_dim = 0, n_ff = 0, n_vocab = 0;
    int64_t n_rot = 128, swa = 2048, mtp = 0, bos = -1, eos = -1, eot = -1;
    float eps = 1e-5f, rope_base = 500000.f, logit_scale = 1.f, softcap = 0.f;
    int iq4rp = 0;
    std::vector<char> swa_layer;   // the pack's attention.sliding_window_pattern; empty => every 4th layer full
    std::map<std::string, Tensor> t;
    std::map<std::string, float*> f32;
    // tiering: the FFN tensors of the chosen cold layers stream from pinned host memory, a whole layer's three
    // tensors into one of kSlots scratch blobs, so the next layer's copy runs under the current layer's multiplies.
    static constexpr int kSlotsMax = 8;
    int kSlots = 2;   // scratch slots / prefetch depth for the tiered layers (MUSE_TIER_SLOTS); never below 2
    MuseTier tier;
    size_t scratch_bytes = 0;                   // per slot (the largest layer's ffn blob)
    std::map<std::string, size_t> off;          // a tiered tensor's byte offset in its layer's blob
    uint8_t* sbuf[kSlotsMax] = {};
    cudaStream_t cstream = nullptr;
    cudaEvent_t sready[kSlotsMax] = {}, sfree[kSlotsMax] = {};
    uint64_t tiered_bytes = 0;                  // what one token streams out of host memory

    Model() = default;
    Model(const Model&) = delete;
    Model& operator=(const Model&) = delete;
    ~Model() { reset(); }

    void reset() {
        for (auto& kv : t) {
            if (kv.second.h) (void)cudaFreeHost(const_cast<uint8_t*>(kv.second.h));
            else if (kv.second.d) (void)cudaFree(const_cast<uint8_t*>(kv.second.d));
        }
        t.clear();
        for (auto& kv : f32) {
            if (kv.second) (void)cudaFree(kv.second);
        }
        f32.clear();
        for (int i = 0; i < kSlotsMax; ++i) {
            if (sbuf[i]) { (void)cudaFree(sbuf[i]); sbuf[i] = nullptr; }
            if (sready[i]) { (void)cudaEventDestroy(sready[i]); sready[i] = nullptr; }
            if (sfree[i]) { (void)cudaEventDestroy(sfree[i]); sfree[i] = nullptr; }
        }
        if (cstream) { (void)cudaStreamDestroy(cstream); cstream = nullptr; }
        off.clear();
        scratch_bytes = 0;
        tiered_bytes = 0;
        iq4rp = 0;
        swa_layer.clear();
    }

    // Muse's full-attention layers are NoPE. The SWA mask controls both
    // position encoding and the KV window, in prefill as well as decode.
    bool is_swa(int64_t l) const {
        return swa_layer.empty() ? (l % 4) != 3 : swa_layer[(size_t) l] != 0;
    }

    const Tensor& W(const std::string& n) const {
        auto it = t.find(n);
        if (it == t.end()) throw std::runtime_error("muse-ref: missing tensor " + n);
        return it->second;
    }
    const float* F(const std::string& n) const {
        auto it = f32.find(n);
        if (it == f32.end()) throw std::runtime_error("muse-ref: missing vector " + n);
        return it->second;
    }
};

void gemv(const Model& m, const Scratch& sc, const Tensor& w, const float* x, float* y) {
    if (!w.h) {
        gemv_rows(sc, w, x, y);
        return;
    }
    // the pipelined path (forward's FFN) uses the slot ring; this is the one-off fallback
    CK(cudaStreamSynchronize(m.cstream));
    CK(cudaMemcpyAsync(m.sbuf[0], w.h, w.bytes(), cudaMemcpyHostToDevice, m.cstream));
    CK(cudaStreamSynchronize(m.cstream));
    Tensor r = w;
    r.d = m.sbuf[0];
    gemv_rows(sc, r, x, y);
}

uint16_t f2h_host(float f) {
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

bool read_meta_int(const strata::MetaValue& mv, const std::string& key,
                   int64_t lo, int64_t hi, int64_t& out, std::string& err) {
    if (!strata::meta_is_int_type(mv.type)) {
        err = "GGUF metadata key '" + key + "' must be an integer";
        return false;
    }
    int64_t val = 0;
    if (mv.type == strata::MetaType::U64) {
        if (mv.u > static_cast<uint64_t>(INT64_MAX)) {
            err = "GGUF metadata key '" + key + "' overflows int64";
            return false;
        }
        val = static_cast<int64_t>(mv.u);
    } else {
        val = static_cast<int64_t>(mv.u);
    }
    if (val < lo || val > hi) {
        err = "GGUF metadata key '" + key + "' out of range: " + std::to_string(val);
        return false;
    }
    out = val;
    return true;
}

bool meta_req_int(const strata::GgufFile& f, const std::string& key,
                  int64_t lo, int64_t hi, int64_t& out, std::string& err) {
    const strata::MetaValue* v = f.get(key);
    if (!v) {
        err = "missing required GGUF metadata key '" + key + "'";
        return false;
    }
    if (v->type == strata::MetaType::ARRAY) {
        if (v->items.empty()) {
            err = "GGUF metadata array key '" + key + "' is empty";
            return false;
        }
        return read_meta_int(v->items[0], key, lo, hi, out, err);
    }
    return read_meta_int(*v, key, lo, hi, out, err);
}

bool meta_opt_int(const strata::GgufFile& f, const std::string& key,
                  int64_t def, int64_t lo, int64_t hi, int64_t& out, std::string& err) {
    const strata::MetaValue* v = f.get(key);
    if (!v) {
        out = def;
        return true;
    }
    if (v->type == strata::MetaType::ARRAY) {
        if (v->items.empty()) {
            err = "GGUF metadata array key '" + key + "' is empty";
            return false;
        }
        return read_meta_int(v->items[0], key, lo, hi, out, err);
    }
    return read_meta_int(*v, key, lo, hi, out, err);
}

std::string L(int64_t l, const char* s);

/// The FFN tensors of the selected cold layers go to pinned host memory (tiering); a negative hot_ffn keeps all resident.
bool load(const std::string& path, Model& m, std::string& err, int hot_ffn = -1, int slots = 4) {
    const auto t0 = std::chrono::steady_clock::now();
    m.reset();
    m.kSlots = std::max(2, std::min(slots, Model::kSlotsMax));
    const strata::GgufModel gm = strata::GgufModel::open(path);
    const strata::GgufFile& f0 = gm.shard(0);
    if (!strata::check_architecture_muse_glimmer(f0).empty()) {
        err = strata::check_architecture_muse_glimmer(f0);
        return false;
    }
    const strata::MetaValue* arch = f0.get("general.architecture");
    const std::string p = ((arch && arch->type == strata::MetaType::STRING && !arch->s.empty())
                               ? arch->s
                               : std::string("muse-glimmer")) + ".";
    if (!meta_req_int(f0, p + "block_count", 1, 1024, m.n_layers, err) ||
        !meta_req_int(f0, p + "embedding_length", 32, 1 << 20, m.n_embd, err) ||
        !meta_req_int(f0, p + "feed_forward_length", 32, 1 << 22, m.n_ff, err) ||
        !meta_req_int(f0, p + "attention.head_count", 1, 1024, m.n_head, err) ||
        !meta_req_int(f0, p + "attention.head_count_kv", 1, 1024, m.n_head_kv, err) ||
        !meta_req_int(f0, p + "attention.key_length", 1, 1024, m.head_dim, err) ||
        !meta_opt_int(f0, p + "rope.dimension_count", m.head_dim, 1, m.head_dim, m.n_rot, err) ||
        !meta_req_int(f0, p + "attention.sliding_window", 0, INT32_MAX, m.swa, err) ||
        !meta_opt_int(f0, p + "nextn_predict_layers", 0, 0, INT32_MAX, m.mtp, err) ||
        !meta_opt_int(f0, "tokenizer.ggml.bos_token_id", -1, 0, INT32_MAX, m.bos, err) ||
        !meta_opt_int(f0, "tokenizer.ggml.eos_token_id", -1, 0, INT32_MAX, m.eos, err) ||
        !meta_opt_int(f0, "tokenizer.ggml.eot_token_id", -1, 0, INT32_MAX, m.eot, err)) {
        return false;
    }
    if (const strata::MetaValue* pat = f0.get(p + "attention.sliding_window_pattern"); pat && pat->count > 0) {
        m.swa_layer.clear();
        for (size_t i = 0; i < pat->items.size(); ++i) m.swa_layer.push_back(pat->items[i].num() != 0 ? 1 : 0);
    }
    auto read_opt_f32 = [&](const std::string& key, float& out, bool positive) -> bool {
        const strata::MetaValue* v = f0.get(key);
        if (!v) return true;
        if (!v->is_num() || v->type == strata::MetaType::BOOL) {
            err = "GGUF metadata key '" + key + "' must be numeric";
            return false;
        }
        const double dv = v->num();
        if (!std::isfinite(dv)) {
            err = "GGUF metadata key '" + key + "' must be finite";
            return false;
        }
        const float fv = static_cast<float>(dv);
        if (!std::isfinite(fv) || (positive && fv <= 0.0f)) {
            err = "GGUF metadata key '" + key + "' out of valid float range";
            return false;
        }
        out = fv;
        return true;
    };
    if (!read_opt_f32(p + "attention.layer_norm_rms_epsilon", m.eps, true) ||
        !read_opt_f32(p + "rope.freq_base", m.rope_base, true) ||
        !read_opt_f32(p + "rope.freq_base_swa", m.rope_base, true) ||
        !read_opt_f32(p + "logit_scale", m.logit_scale, false) ||
        !read_opt_f32(p + "final_logit_softcapping", m.softcap, false)) {
        return false;
    }
    if (m.n_embd % 32 != 0 || m.n_ff % 32 != 0) {
        err = "muse-glimmer metadata dimensions invalid or unaligned";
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
    if (m.n_head > INT32_MAX / m.head_dim || m.n_head_kv > INT32_MAX / m.head_dim) {
        err = "attention dimensions overflow int32";
        return false;
    }
    int64_t value_len = m.head_dim;
    if (!meta_opt_int(f0, p + "attention.value_length", m.head_dim, 1, 1024, value_len, err)) {
        return false;
    }
    if (value_len != m.head_dim) {
        err = "attention.value_length differs from attention.key_length; this engine requires equal Q/K/V head widths";
        return false;
    }
    const strata::MetaValue* tok = f0.get("tokenizer.ggml.tokens");
    m.n_vocab = tok ? (int64_t) tok->count : 0;
    if (m.n_vocab <= 0 || m.n_vocab > INT32_MAX) {
        err = "missing or invalid tokenizer.ggml.tokens";
        return false;
    }
    const char* spread = std::getenv("MUSE_INTERLEAVE");
    m.tier = MuseTier(m.n_layers, hot_ffn, spread && !std::strcmp(spread, "1"));
    size_t count = 0;
    uint64_t bytes = 0;
    std::map<std::string, uint64_t> vec_lens;
    std::map<int64_t, size_t> blob_bytes;   // per tiered layer, its FFN blob's size so far
    auto fail_load = [&](const std::string& msg) -> bool {
        m.reset();
        err = msg;
        return false;
    };
    const char* host_embed_env = std::getenv("MUSE_HOST_EMBED");
    const bool host_embed = host_embed_env && std::strcmp(host_embed_env, "1") == 0;
    for (size_t s = 0; s < gm.size(); ++s) {
        const strata::GgufFile& f = gm.shard(s);
        for (const strata::TensorInfo& ti : f.tensors()) {
            if (ti.name.rfind("blk." + std::to_string(m.n_layers) + ".", 0) == 0) continue;   // no MTP block in 30B
            if (!gm.in_bounds(ti, s)) {
                return fail_load(ti.name + ": tensor payload exceeds GGUF file bounds or has zero size");
            }
            const uint64_t nb = strata::tensor_payload_bytes(ti);
            if (nb == 0) {
                return fail_load(ti.name + ": zero tensor payload size");
            }
            const uint8_t* src = f.tensor_data(ti);
            bool one_d = !ti.shape.empty();
            for (size_t i = 1; i < ti.shape.size(); ++i)
                if (ti.shape[i] != 1) one_d = false;
            if (one_d) {
                uint64_t ne = 1;
                for (uint64_t dim : ti.shape) {
                    if (dim == 0 || dim > (uint64_t) INT64_MAX / ne)
                        return fail_load(ti.name + ": invalid 1-D tensor shape");
                    ne *= dim;
                }
                const uint64_t elem_bytes = (ti.type == T_F32) ? 4u : ((ti.type == T_BF16 || ti.type == T_F16) ? 2u : 0u);
                if (elem_bytes == 0) {
                    return fail_load(ti.name + ": a 1-D tensor of type " + ti.type_name());
                }
                if (ne > UINT64_MAX / elem_bytes || nb != ne * elem_bytes) {
                    return fail_load(ti.name + ": 1-D tensor payload size mismatch");
                }
                std::vector<float> h((size_t) ne);
                if (ti.type == T_F32) std::memcpy(h.data(), src, h.size() * 4);
                else if (ti.type == T_BF16)
                    for (size_t i = 0; i < h.size(); ++i) {
                        const uint32_t u = (uint32_t) (src[2 * i] | (src[2 * i + 1] << 8)) << 16;
                        std::memcpy(&h[i], &u, 4);
                    }
                else
                    for (size_t i = 0; i < h.size(); ++i) h[i] = h2f_host((uint16_t) (src[2 * i] | (src[2 * i + 1] << 8)));
                DevBuf db = dev_alloc_bytes(h.size() * 4, false);
                CK(cudaMemcpy(db.get(), h.data(), h.size() * 4, cudaMemcpyHostToDevice));
                auto ins = m.f32.emplace(ti.name, nullptr);
                if (!ins.second) return fail_load(ti.name + ": duplicate 1-D tensor");
                ins.first->second = static_cast<float*>(db.release());
                vec_lens[ti.name] = ne;
                bytes += h.size() * 4;
                ++count;
                continue;
            }
            if (ti.shape.size() < 2) {
                return fail_load(ti.name + ": expected 2-D matrix");
            }
            for (size_t d = 2; d < ti.shape.size(); ++d) {
                if (ti.shape[d] != 1) return fail_load(ti.name + ": trailing dimension != 1");
            }
            if (ti.shape[0] == 0 || ti.shape[1] == 0 ||
                ti.shape[0] > (uint64_t) INT32_MAX || ti.shape[1] > (uint64_t) INT32_MAX) {
                return fail_load(ti.name + ": matrix dimension out of range");
            }
            Tensor w;
            w.type = (int) ti.type;
            for (uint64_t dim : ti.shape) w.shape.push_back((int64_t) dim);
            w.row_bytes = row_bytes_of(w.type, w.shape[0]);
            if (w.row_bytes == 0) {
                return fail_load(ti.name + ": no row geometry or unaligned width for type " + ti.type_name());
            }
            switch (w.type) {   // the projections' kernels (gemv and gemm) read exactly these types
            case T_F32: case T_F16: case T_BF16: case T_Q8_0: case T_Q4_K: case T_Q5_K: case T_Q6_K:
            case T_IQ4_XS:
                break;
            default:
                return fail_load(ti.name + ": ggml type " + std::to_string(w.type) + " (" + ti.type_name() + ") has no kernel");
            }
            if (ti.name == "token_embd.weight" && w.type == T_F32) {
                return fail_load(std::string("token_embd.weight: type ") + ti.type_name() + " has no row reader");
            }
            if ((uint64_t) w.shape[1] > UINT64_MAX / w.row_bytes ||
                nb != (uint64_t) w.row_bytes * (uint64_t) w.shape[1]) {
                return fail_load(ti.name + ": tensor payload size does not match row geometry");
            }
            if ((w.type == T_IQ4_XS || w.type == T_Q6_K || muse_q4_hip_enabled(w)) && w.shape[0] > m.n_ff) {
                return fail_load(ti.name + ": input width " + std::to_string((long long) w.shape[0]) +
                                 " exceeds the dp4a scratch (" + std::to_string((long long) m.n_ff) + ")");
            }
            if (ti.name == "output.weight" && w.shape[1] != m.n_vocab) {
                return fail_load("output.weight row count does not match vocabulary size");
            }
            if (ti.name == "token_embd.weight" && (w.shape[0] != m.n_embd || w.shape[1] != m.n_vocab)) {
                return fail_load("token_embd.weight shape does not match [n_embd, vocab_size]");
            }
            uint8_t* d = nullptr;
            // the row-split IQ4_XS repack: qs of every chunk first (chunk c at 16*c, so a uint4 load), the 8-byte
            // headers after them; rows padded to 16 bytes.  Costs nothing on FF rows, 0.45% on N rows.
            std::vector<uint8_t> repacked;
            if (w.type == T_IQ4_XS && m.iq4rp && ti.name != "token_embd.weight") {
                if (w.shape[0] % 256 != 0) {
                    return fail_load(ti.name + ": its input width is not a multiple of 256, so the row-split layout has no row count");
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
            if (hot_ffn >= 0 && ti.name.rfind("blk.", 0) == 0 && ti.shape.size() >= 2 && ti.shape[1] > 1) {
                const size_t dot = ti.name.find('.', 4);
                if (dot != std::string::npos && ti.name.compare(dot, 5, ".ffn_") == 0 &&
                    m.tier.cold(std::atol(ti.name.c_str() + 4)))
                    cold = true;
            }
            // Only the selected row is fetched over PCIe. Keep output.weight on the GPU.
            if (ti.name == "token_embd.weight" && host_embed) {
                HostBuf hb = host_alloc_bytes(nb, cudaHostAllocMapped);
                std::memcpy(hb.get(), src, nb);
                void* device = nullptr;
                CK(cudaHostGetDevicePointer(&device, hb.get(), 0));
                w.h = nullptr;
                w.d = nullptr;
                auto ins = m.t.emplace(ti.name, w);
                if (!ins.second) return fail_load(ti.name + ": duplicate matrix tensor");
                ins.first->second.h = static_cast<const uint8_t*>(hb.release());
                ins.first->second.d = static_cast<const uint8_t*>(device);
                std::fprintf(stderr, "strata-muse: %zu MiB host embedding\n", (size_t) nb >> 20);
            } else if (cold) {
                const uint8_t* hp = repacked.empty() ? src : repacked.data();
                const size_t hn = repacked.empty() ? (size_t) nb : repacked.size();
                HostBuf hb = host_alloc_bytes(hn, cudaHostAllocDefault);
                std::memcpy(hb.get(), hp, hn);
                const int64_t l = std::atol(ti.name.c_str() + 4);
                m.off[ti.name] = blob_bytes[l];
                blob_bytes[l] += hn;
                m.scratch_bytes = std::max(m.scratch_bytes, blob_bytes[l]);
                m.tiered_bytes += hn;
                auto ins = m.t.emplace(ti.name, w);
                if (!ins.second) return fail_load(ti.name + ": duplicate matrix tensor");
                ins.first->second.h = static_cast<const uint8_t*>(hb.release());
            } else {
                const uint8_t* up = repacked.empty() ? src : repacked.data();
                const size_t un = repacked.empty() ? nb : repacked.size();
                DevBuf db = dev_alloc_bytes(un, false);
                CK(cudaMemcpy(db.get(), up, un, cudaMemcpyHostToDevice));
                auto ins = m.t.emplace(ti.name, w);
                if (!ins.second) return fail_load(ti.name + ": duplicate matrix tensor");
                ins.first->second.d = static_cast<const uint8_t*>(db.release());
                bytes += un;
            }
            (void) d;
            ++count;
        }
    }
    auto require_vec = [&](const std::string& name, int64_t expected_len) -> bool {
        auto it = vec_lens.find(name);
        if (it == vec_lens.end()) {
            return fail_load("missing required 1-D tensor " + name);
        }
        if ((int64_t) it->second != expected_len) {
            return fail_load(name + ": expected length " + std::to_string(expected_len) +
                             ", got " + std::to_string((long long) it->second));
        }
        return true;
    };
    auto require_mat = [&](const std::string& name, int64_t expected_in, int64_t expected_out) -> bool {
        auto it = m.t.find(name);
        if (it == m.t.end()) {
            return fail_load("missing required matrix " + name);
        }
        const Tensor& w = it->second;
        if (w.shape.size() < 2 || w.shape[0] != expected_in || w.shape[1] != expected_out) {
            return fail_load(name + ": expected shape [" + std::to_string(expected_in) + ", " +
                             std::to_string(expected_out) + "], got [" +
                             (w.shape.size() > 0 ? std::to_string(w.shape[0]) : "?") + ", " +
                             (w.shape.size() > 1 ? std::to_string(w.shape[1]) : "?") + "]");
        }
        return true;
    };
    const int64_t q_dim = m.n_head * m.head_dim;
    const int64_t kv_dim = m.n_head_kv * m.head_dim;
    if (!require_mat("token_embd.weight", m.n_embd, m.n_vocab) ||
        !require_mat("output.weight", m.n_embd, m.n_vocab) ||
        !require_vec("output_norm.weight", m.n_embd)) {
        return false;
    }
    for (int64_t l = 0; l < m.n_layers; ++l) {
        if (!require_vec(L(l, "attn_norm.weight"), m.n_embd) ||
            !require_vec(L(l, "post_attention_norm.weight"), m.n_embd) ||
            !require_vec(L(l, "ffn_norm.weight"), m.n_embd) ||
            !require_vec(L(l, "post_ffw_norm.weight"), m.n_embd) ||
            !require_vec(L(l, "attn_q_norm.weight"), m.head_dim) ||
            !require_vec(L(l, "attn_k_norm.weight"), m.head_dim) ||
            !require_mat(L(l, "attn_q.weight"), m.n_embd, q_dim) ||
            !require_mat(L(l, "attn_k.weight"), m.n_embd, kv_dim) ||
            !require_mat(L(l, "attn_v.weight"), m.n_embd, kv_dim) ||
            !require_mat(L(l, "attn_gate.weight"), m.n_embd, q_dim) ||
            !require_mat(L(l, "attn_output.weight"), q_dim, m.n_embd) ||
            !require_mat(L(l, "ffn_gate.weight"), m.n_embd, m.n_ff) ||
            !require_mat(L(l, "ffn_up.weight"), m.n_embd, m.n_ff) ||
            !require_mat(L(l, "ffn_down.weight"), m.n_ff, m.n_embd)) {
            return false;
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

#include "muse_graph.cuh"

struct DFlash;

struct State : Scratch {
#ifdef __HIPCC__
    std::shared_ptr<MuseGraphs> graphs;
#endif
    DFlash* dflash = nullptr;
    int ctx = 4096, pos = 0;
    bool kv16 = false;   // the K / V caches are half width (the serve engine's default; the reference keeps f32)
    bool kv8 = false;    // int8 with an fp16 scale per 32 values: a quarter of f32, for the long contexts
    bool kv4 = false;    // 4-bit with an fp16 scale per 32: an eighth, for the longest
    float *x = nullptr, *h = nullptr, *y = nullptr, *q = nullptr, *k = nullptr, *v = nullptr;
    float *gate = nullptr, *att = nullptr, *fg = nullptr, *fu = nullptr, *fh = nullptr, *logits = nullptr;
    // the batched-prefill workspace, batch rows of each (unused, one row deep, when the engine prefills per token)
    int batch = 1;
    float *xb = nullptr, *hb = nullptr, *yb = nullptr, *qb = nullptr, *kb = nullptr, *vb = nullptr;
    float *gateb = nullptr, *attb = nullptr, *fgb = nullptr, *fub = nullptr, *fhb = nullptr;
    std::vector<void*> kc, vc;
    std::vector<int> ring;   // cells per layer (a sliding-window layer keeps its window only); 0 = all ctx positions
    std::vector<DevBuf> owned;
    bool btime = false;

    State() = default;
    State(const State&) = delete;
    State& operator=(const State&) = delete;
    ~State() { reset(); }

    void reset() {
#ifdef __HIPCC__
        graphs.reset();
#endif
        dflash = nullptr;
        x = h = y = q = k = v = nullptr;
        gate = att = fg = fu = fh = logits = nullptr;
        xb = hb = yb = qb = kb = vb = nullptr;
        gateb = attb = fgb = fub = fhb = nullptr;
        xq = xqb = nullptr;
        dxq = dxqb = nullptr;
        xsum = xsumb = nullptr;
        xqb_rows = 0;
        btime = false;
        kc.clear();
        vc.clear();
        ring.clear();
        owned.clear();
    }
};

DevBuf dalloc_buf(size_t n) {
    return dev_alloc_bytes(n * 4, true);
}

void init_state(const Model& m, State& s, int batch = 1) {
    s.reset();
    s.iq4rp = m.iq4rp;
    s.btime = std::getenv("MUSE_BTIME") != nullptr;
    const int N = (int) m.n_embd, FF = (int) m.n_ff, H = (int) m.n_head, HKV = (int) m.n_head_kv, D = (int) m.head_dim;
#ifdef __HIPCC__
    const char* graphs = std::getenv("MUSE_HIP_GRAPH");
    if (graphs && !std::strcmp(graphs, "1") && !s.btime)
        s.graphs = std::make_shared<MuseGraphs>(m.n_layers);
#endif
    s.batch = std::max(1, batch);
    if (m.swa < 0 || m.swa > INT32_MAX) {
        throw std::runtime_error("strata-muse: invalid sliding_window metadata");
    }
    const size_t B = (size_t) s.batch;
    s.owned.reserve((size_t) m.n_layers * 2 + 29);
    auto take = [&](DevBuf buf) -> void* {
        void* raw = buf.get();
        s.owned.push_back(std::move(buf));
        return raw;
    };
    auto dallocf = [&](size_t n) -> float* { return static_cast<float*>(take(dalloc_buf(n))); };
    s.x = dallocf(N);
    s.h = dallocf(N);
    s.y = dallocf(N);
    s.q = dallocf((size_t) H * D);
    s.k = dallocf((size_t) HKV * D);
    s.v = dallocf((size_t) HKV * D);
    s.gate = dallocf((size_t) H * D);
    s.att = dallocf((size_t) H * D);
    s.fg = dallocf(FF);
    s.fu = dallocf(FF);
    s.fh = dallocf(FF);
    s.logits = dallocf((size_t) m.n_vocab);
    s.xb = dallocf(B * N);
    s.hb = dallocf(B * N);
    s.yb = dallocf(B * N);
    s.qb = dallocf(B * (size_t) H * D);
    s.kb = dallocf(B * (size_t) HKV * D);
    s.vb = dallocf(B * (size_t) HKV * D);
    s.gateb = dallocf(B * (size_t) H * D);
    s.attb = dallocf(B * (size_t) H * D);
    s.fgb = dallocf(B * FF);
    s.fub = dallocf(B * FF);
    s.fhb = dallocf(B * FF);
    s.xq = static_cast<int8_t*>(take(dev_alloc_bytes((size_t) m.n_ff, false)));
    s.dxq = static_cast<float*>(take(dev_alloc_bytes((size_t) (m.n_ff / 32) * 4, false)));
    s.xsum = static_cast<int16_t*>(take(dev_alloc_bytes((size_t) (m.n_ff / 32) * 2 * sizeof(int16_t), false)));
    s.xqb = static_cast<int8_t*>(take(dev_alloc_bytes(B * (size_t) m.n_ff, false)));
    s.dxqb = static_cast<float*>(take(dev_alloc_bytes(B * (size_t) (m.n_ff / 32) * 4, false)));
    s.xsumb = static_cast<int16_t*>(take(dev_alloc_bytes(B * (size_t) (m.n_ff / 32) * 2 * sizeof(int16_t), false)));
    s.xqb_rows = B;
    s.kc.reserve((size_t) m.n_layers);
    s.vc.reserve((size_t) m.n_layers);
    s.ring.reserve((size_t) m.n_layers);
    for (int64_t l = 0; l < m.n_layers; ++l) {
        const bool full = !m.is_swa(l);
        const int64_t ring64 = full || m.swa <= 0 ? 0 : std::min<int64_t>(s.ctx, m.swa + (int64_t) s.batch - 1);
        const int ring = (int) ring64;
        const size_t cells = (size_t) HKV * (size_t) (ring ? ring : s.ctx) * D;
        DevBuf kb, vb;
        if (s.kv4 || s.kv8) {
            const size_t nb = (size_t) (ring ? ring : s.ctx) * (s.kv4 ? kv4_stride(HKV, D) : kv8_stride(HKV, D));
            kb = dev_alloc_bytes(nb, true);
            vb = dev_alloc_bytes(nb, true);
        } else if (s.kv16) {
            kb = dev_alloc_bytes(cells * 2, true);
            vb = dev_alloc_bytes(cells * 2, true);
        } else {
            kb = dalloc_buf(cells);
            vb = dalloc_buf(cells);
        }
        s.kc.push_back(take(std::move(kb)));
        s.vc.push_back(take(std::move(vb)));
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
    if (tok < 0 || tok >= m.n_vocab) {
        throw std::invalid_argument("muse-ref: token id out of embedding bounds");
    }
    const Tensor& e = m.W("token_embd.weight");
    const int N = (int) m.n_embd;
    switch (e.type) {
    case T_Q8_0: k_row<T_Q8_0><<<4, 128>>>(e.d, e.row_bytes, tok, N, dst); break;
    case T_Q4_K: k_row<T_Q4_K><<<4, 128>>>(e.d, e.row_bytes, tok, N, dst); break;
    case T_Q5_K: k_row<T_Q5_K><<<4, 128>>>(e.d, e.row_bytes, tok, N, dst); break;
    case T_Q6_K: k_row<T_Q6_K><<<4, 128>>>(e.d, e.row_bytes, tok, N, dst); break;
    case T_IQ4_XS: k_row<T_IQ4_XS><<<4, 128>>>(e.d, e.row_bytes, tok, N, dst); break;
    case T_BF16: k_row<T_BF16><<<4, 128>>>(e.d, e.row_bytes, tok, N, dst); break;
    case T_F16: k_row<T_F16><<<4, 128>>>(e.d, e.row_bytes, tok, N, dst); break;
    default:
        throw std::runtime_error("muse-ref: token_embd type " + std::to_string(e.type) + " has no row reader");
    }
    CK(cudaGetLastError());
}

/// The same walk as k_gemv_iq4 over one tensor, with the dequant stripped: separates bytes/t from unpack ALU.
__global__ void k_gemv_iq4_raw(const uint8_t* W, size_t row_bytes, int n_in, float* y, int n_out, int rp) {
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

#if defined(__HIPCC__) && defined(STRATA_MUSE_DFLASH)
#include "muse_dflash.cuh"
#endif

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
        const int sl = MuseTier::prefetch_slot(li, m.kSlots);
        CK(cudaStreamWaitEvent(m.cstream, m.sfree[sl], 0));
        for (const char* s : {"ffn_gate.weight", "ffn_up.weight", "ffn_down.weight"}) {
            const std::string n = L(tl[li], s);
            const Tensor& w = m.W(n);
            CK(cudaMemcpyAsync(m.sbuf[sl] + off_of(n), w.h, w.bytes(), cudaMemcpyHostToDevice, m.cstream));
        }
        CK(cudaEventRecord(m.sready[sl], m.cstream));
    };
    for (size_t i = 0; i < MuseTier::initial_prefetch_count(tl.size(), m.kSlots); ++i) prefetch(i);
    struct DTime {
        cudaEvent_t ev[5] = {};
        bool on = false;
        explicit DTime(bool enable) : on(enable) {
            if (!on) return;
            for (auto& e : ev) {
                if (cudaEventCreate(&e) != cudaSuccess) {
                    e = nullptr;
                    destroy();
                    on = false;
                    return;
                }
            }
        }
        void destroy() noexcept {
            for (auto& e : ev) {
                if (e) { (void)cudaEventDestroy(e); e = nullptr; }
            }
        }
        ~DTime() { destroy(); }
        void record(int i) {
            if (on && ev[i] && cudaEventRecord(ev[i]) != cudaSuccess) on = false;
        }
        float elapsed(int i, int j) const {
            float ms = 0;
            if (on && ev[i] && ev[j] && cudaEventElapsedTime(&ms, ev[i], ev[j]) == cudaSuccess) return ms;
            return 0;
        }
    };
    DTime dtime(s.btime);
    const bool bt = dtime.on;
    double tacc[4] = {0, 0, 0, 0};
    auto seg = [&](int i, int j, int k) {
        if (dtime.on) tacc[k] += dtime.elapsed(i, j);
    };
    embed(m, tok, s.x);
    k_rms<<<1, kThreads>>>(s.x, nullptr, s.x, N, m.eps);   // the embedding norm
    for (int64_t l = 0; l < m.n_layers; ++l) {
        const bool btl = dtime.on && l == m.n_layers - 1;   // one layer's sections stand for all (read after the sync)
        if (btl) dtime.record(0);
        k_rms<<<1, kThreads>>>(s.x, m.F(L(l, "attn_norm.weight")), s.h, N, m.eps);
        Tensor wq = m.W(L(l, "attn_q.weight")), wk = m.W(L(l, "attn_k.weight"));
        Tensor wv = m.W(L(l, "attn_v.weight")), wg = m.W(L(l, "attn_gate.weight"));
        const int nq = can_gemv_q(s, wq) + can_gemv_q(s, wk) + can_gemv_q(s, wv) + can_gemv_q(s, wg);
        if (nq >= 2) {
            k_quant_x<<<N / 32, 32>>>(s.h, s.xq, s.dxq, N, s.xsum);
            auto proj = [&](const Tensor& w, float* y) {
                if (can_gemv_q(s, w)) gemv_rows_q(s, w, y);
                else gemv(m, s, w, s.h, y);
            };
            proj(wq, s.q);
            proj(wk, s.k);
            proj(wv, s.v);
            proj(wg, s.gate);
        } else {
            gemv(m, s, wq, s.h, s.q);
            gemv(m, s, wk, s.h, s.k);
            gemv(m, s, wv, s.h, s.v);
            gemv(m, s, wg, s.h, s.gate);
        }
        if (btl) dtime.record(1);
        k_qk_norm<<<H, kThreads>>>(s.q, m.F(L(l, "attn_q_norm.weight")), D, m.eps);
        k_qk_norm<<<HKV, kThreads>>>(s.k, m.F(L(l, "attn_k_norm.weight")), D, m.eps);
        const bool windowed = m.is_swa(l);
        if (windowed) {
            k_rope<<<H, kThreads>>>(s.q, D, (int) m.n_rot, s.pos, m.rope_base);
            k_rope<<<HKV, kThreads>>>(s.k, D, (int) m.n_rot, s.pos, m.rope_base);
        }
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
        if (btl) dtime.record(2);
        gemv(m, s, m.W(L(l, "attn_output.weight")), s.att, s.y);
        k_rms<<<1, kThreads>>>(s.y, m.F(L(l, "post_attention_norm.weight")), s.y, N, m.eps);
        k_add<<<(N + B - 1) / B, B>>>(s.x, s.y, N);
        if (btl) dtime.record(3);
        k_rms<<<1, kThreads>>>(s.x, m.F(L(l, "ffn_norm.weight")), s.h, N, m.eps);
#ifdef STRATA_MUSE_CPU_FFN
        if (cpu && m.tier.cold(l)) {
            const auto& gate = m.W(L(l, "ffn_gate.weight"));
            const auto& up = m.W(L(l, "ffn_up.weight"));
            const auto& down = m.W(L(l, "ffn_down.weight"));
            if (gate.type != T_Q4_K || up.type != T_Q4_K || down.type != T_Q4_K ||
                !gate.h || !up.h || !down.h || N % 256 || FF % 256) {
                throw std::runtime_error("MUSE_CPU_FFN requires block-aligned Q4_K weights");
            }
            std::vector<float> x(N), y(N);
            CK(cudaMemcpy(x.data(), s.h, N*sizeof(float), cudaMemcpyDeviceToHost));
            muse_cpu_ffn(gate.h, up.h, down.h, x.data(), y.data(), N, FF);
            CK(cudaMemcpy(s.y, y.data(), N*sizeof(float), cudaMemcpyHostToDevice));
        } else
#endif
#ifdef __HIPCC__
        if (s.graphs && s.graphs->run(m, s, (int)l)) {
            // The graph wrote s.y on the compute stream.
        } else
#endif
        {
            const bool tiered = m.tier.cold(l);
            const int sl = tiered ? MuseTier::prefetch_slot((size_t) m.tier.ordinal[l], m.kSlots) : 0;
            if (tiered) {
                CK(cudaStreamWaitEvent(nullptr, m.sready[sl], 0));
                if (MuseTier::has_next_prefetch((size_t) m.tier.ordinal[l], tl.size(), m.kSlots))
                    prefetch(MuseTier::next_prefetch_ord((size_t) m.tier.ordinal[l], m.kSlots));
            }
            auto gv = [&](const char* name, const Tensor& w, const float* x, float* y, bool quantized) {
                if (!tiered) {
                    if (quantized) gemv_rows_q(s, w, y);
                    else gemv_rows(s, w, x, y);
                    return;
                }
                const std::string n = L(l, name);
                Tensor r = w;
                r.d = m.sbuf[sl] + off_of(n);
                if (quantized) gemv_rows_q(s, r, y);
                else gemv_rows(s, r, x, y);
            };
            Tensor wfg = m.W(L(l, "ffn_gate.weight")), wfu = m.W(L(l, "ffn_up.weight"));
            const bool pair_q = can_gemv_q(s, wfg) && can_gemv_q(s, wfu);
            if (pair_q) k_quant_x<<<N / 32, 32>>>(s.h, s.xq, s.dxq, N, s.xsum);
            gv("ffn_gate.weight", wfg, s.h, s.fg, pair_q);
            gv("ffn_up.weight", wfu, s.h, s.fu, pair_q);
            k_swiglu<<<(FF + B - 1) / B, B>>>(s.fg, s.fu, s.fh, FF);
            gv("ffn_down.weight", m.W(L(l, "ffn_down.weight")), s.fh, s.y, false);
            if (tiered) CK(cudaEventRecord(m.sfree[sl], nullptr));
        }
        k_rms<<<1, kThreads>>>(s.y, m.F(L(l, "post_ffw_norm.weight")), s.y, N, m.eps);
        k_add<<<(N + B - 1) / B, B>>>(s.x, s.y, N);
#if defined(__HIPCC__) && defined(STRATA_MUSE_DFLASH)
        if (s.dflash) s.dflash->tap((int) l, s.x, s.pos, 1);
#endif
        if (btl) dtime.record(4);
        CK(cudaGetLastError());
    }
#ifdef __HIPCC__
    if (s.graphs) s.graphs->warm = true;
#endif
    if (want_logits) {
        k_rms<<<1, kThreads>>>(s.x, m.F("output_norm.weight"), s.h, N, m.eps);
        gemv(m, s, m.W("output.weight"), s.h, s.logits);
        k_scale<<<((int) m.n_vocab + B - 1) / B, B>>>(s.logits, (int) m.n_vocab, m.logit_scale);
        if (m.softcap > 0.f) k_softcap<<<((int) m.n_vocab + B - 1) / B, B>>>(s.logits, (int) m.n_vocab, m.softcap);
    }
    CK(cudaDeviceSynchronize());
    if (bt && dtime.on) {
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
    cudaEvent_t e[4] = {};
    bool on = false;
    explicit BTime(bool enable) : on(enable) {
        if (!on) return;
        for (auto& x : e) {
            if (cudaEventCreate(&x) != cudaSuccess) {
                x = nullptr;
                destroy();
                on = false;
                return;
            }
        }
    }
    void destroy() noexcept {
        for (auto& x : e) {
            if (x) { (void)cudaEventDestroy(x); x = nullptr; }
        }
    }
    ~BTime() { destroy(); }
    void mark(int i) {
        if (on && e[i] && cudaEventRecord(e[i]) != cudaSuccess) on = false;
    }
    void report(int n) {
        if (!on || !e[0] || !e[1] || !e[2] || !e[3]) return;
        if (cudaEventSynchronize(e[3]) != cudaSuccess) return;
        float a = 0, b = 0, c = 0, t = 0;
        if (cudaEventElapsedTime(&a, e[0], e[1]) != cudaSuccess ||
            cudaEventElapsedTime(&b, e[1], e[2]) != cudaSuccess ||
            cudaEventElapsedTime(&c, e[2], e[3]) != cudaSuccess ||
            cudaEventElapsedTime(&t, e[0], e[3]) != cudaSuccess) {
            return;
        }
        std::fprintf(stderr, "muse-ref: batch %d rows: %.1f ms total, last layer attn %.2f, ffn %.2f, rest %.2f\n", n,
                     t, a, b, c);
    }
};

/// n tokens at positions s.pos .. s.pos+n-1 in one pass (the batched-prefill form of forward): every projection is
/// a GEMM over the rows, attention one row at a time against the cache; the last row's logits in s.logits.
void forward_batch(const Model& m, State& s, const int* toks, int n, bool want_logits = true,
                   const float **image_rows = nullptr) {
    if (n <= 0) return;
    if (n > s.batch) {
        throw std::invalid_argument("muse-ref: forward_batch of " + std::to_string(n) +
                                    " rows into a " + std::to_string(s.batch) + "-row workspace");
    }
    const int N = (int) m.n_embd, H = (int) m.n_head, HKV = (int) m.n_head_kv, D = (int) m.head_dim,
              FF = (int) m.n_ff;
    const int B = 256, pos0 = s.pos;
    const auto& tl = m.tier.cold_layers;

    auto off_of = [&](const std::string& nm) { return m.off.find(nm) != m.off.end() ? m.off.find(nm)->second : 0; };
    auto prefetch = [&](size_t li) {
        if (li >= tl.size()) return;
        const int sl = MuseTier::prefetch_slot(li, m.kSlots);
        CK(cudaStreamWaitEvent(m.cstream, m.sfree[sl], 0));
        for (const char* nm : {"ffn_gate.weight", "ffn_up.weight", "ffn_down.weight"}) {
            const std::string fn = L(tl[li], nm);
            const Tensor& w = m.W(fn);
            CK(cudaMemcpyAsync(m.sbuf[sl] + off_of(fn), w.h, w.bytes(), cudaMemcpyHostToDevice, m.cstream));
        }
        CK(cudaEventRecord(m.sready[sl], m.cstream));
    };
    for (size_t i = 0; i < MuseTier::initial_prefetch_count(tl.size(), m.kSlots); ++i) prefetch(i);
    BTime bt(s.btime);
    bt.mark(0);
    // Match CUDA's projector contract: normalize token embeddings, but leave
    // projected image embeddings unnormalized as they enter the residual stream.
    for (int t = 0; t < n;) {
        if (toks[t] != -1 || !image_rows) {
            const int begin = t;
            while (t < n && (toks[t] != -1 || !image_rows)) {
                embed(m, toks[t], s.xb + (size_t) t * N);
                ++t;
            }
            k_rms<<<t - begin, kThreads>>>(s.xb + (size_t) begin * N, nullptr,
                                           s.xb + (size_t) begin * N, N, m.eps);
            continue;
        }
        const int begin = t;
        while (t < n && toks[t] == -1) ++t;
        const size_t count = (size_t)(t - begin) * N;
        CK(cudaMemcpy(s.xb + (size_t) begin * N, *image_rows, count * sizeof(float), cudaMemcpyHostToDevice));
        *image_rows += count;
    }
    for (int64_t l = 0; l < m.n_layers; ++l) {
        k_rms<<<n, kThreads>>>(s.xb, m.F(L(l, "attn_norm.weight")), s.hb, N, m.eps);
        Tensor wq = m.W(L(l, "attn_q.weight")), wk = m.W(L(l, "attn_k.weight"));
        Tensor wv = m.W(L(l, "attn_v.weight")), wg = m.W(L(l, "attn_gate.weight"));
        const int nq = can_gemm_q(s, wq, n) + can_gemm_q(s, wk, n) + can_gemm_q(s, wv, n) + can_gemm_q(s, wg, n);
        if (nq >= 2) {
            k_quant_xb<<<n * (N / 32), 32>>>(s.hb, s.xqb, s.dxqb, N, s.xsumb);
            auto proj = [&](const Tensor& w, float* y) {
                if (can_gemm_q(s, w, n)) gemm_rows_q(s, w, y, n);
                else gemm_rows(s, w, s.hb, y, n);
            };
            proj(wq, s.qb);
            proj(wk, s.kb);
            proj(wv, s.vb);
            proj(wg, s.gateb);
        } else {
            gemm_rows(s, wq, s.hb, s.qb, n);
            gemm_rows(s, wk, s.hb, s.kb, n);
            gemm_rows(s, wv, s.hb, s.vb, n);
            gemm_rows(s, wg, s.hb, s.gateb, n);
        }
        k_qk_norm_b<<<dim3(H, n), kThreads>>>(s.qb, m.F(L(l, "attn_q_norm.weight")), D, H, m.eps);
        k_qk_norm_b<<<dim3(HKV, n), kThreads>>>(s.kb, m.F(L(l, "attn_k_norm.weight")), D, HKV, m.eps);
        const bool windowed = m.is_swa(l);
        if (windowed) {
            k_rope_b<<<dim3(H, n), kThreads>>>(s.qb, D, (int) m.n_rot, H, pos0, m.rope_base);
            k_rope_b<<<dim3(HKV, n), kThreads>>>(s.kb, D, (int) m.n_rot, HKV, pos0, m.rope_base);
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
        gemm_rows(s, m.W(L(l, "attn_output.weight")), s.attb, s.yb, n);
        k_rms<<<n, kThreads>>>(s.yb, m.F(L(l, "post_attention_norm.weight")), s.yb, N, m.eps);
        k_add<<<(n * N + B - 1) / B, B>>>(s.xb, s.yb, n * N);
        if (l + 1 == m.n_layers) bt.mark(1);
        k_rms<<<n, kThreads>>>(s.xb, m.F(L(l, "ffn_norm.weight")), s.hb, N, m.eps);
        const bool tiered = m.tier.cold(l);
        const int sl = tiered ? MuseTier::prefetch_slot((size_t) m.tier.ordinal[l], m.kSlots) : 0;
        if (tiered) {
            CK(cudaStreamWaitEvent(nullptr, m.sready[sl], 0));
            if (MuseTier::has_next_prefetch((size_t) m.tier.ordinal[l], tl.size(), m.kSlots))
                prefetch(MuseTier::next_prefetch_ord((size_t) m.tier.ordinal[l], m.kSlots));
        }
        auto gv = [&](const char* name, const Tensor& w, const float* x, float* y, bool quantized) {
            if (!tiered) {
                if (quantized) gemm_rows_q(s, w, y, n);
                else gemm_rows(s, w, x, y, n);
                return;
            }
            const std::string fn = L(l, name);
            Tensor r = w;
            r.d = m.sbuf[sl] + off_of(fn);
            if (quantized) gemm_rows_q(s, r, y, n);
            else gemm_rows(s, r, x, y, n);
        };
        Tensor wfg = m.W(L(l, "ffn_gate.weight")), wfu = m.W(L(l, "ffn_up.weight"));
        const bool pair_q = can_gemm_q(s, wfg, n) && can_gemm_q(s, wfu, n);
        if (pair_q) k_quant_xb<<<n * (N / 32), 32>>>(s.hb, s.xqb, s.dxqb, N, s.xsumb);
        gv("ffn_gate.weight", wfg, s.hb, s.fgb, pair_q);
        gv("ffn_up.weight", wfu, s.hb, s.fub, pair_q);
        k_swiglu<<<(n * FF + B - 1) / B, B>>>(s.fgb, s.fub, s.fhb, n * FF);
        gv("ffn_down.weight", m.W(L(l, "ffn_down.weight")), s.fhb, s.yb, false);
        if (tiered) CK(cudaEventRecord(m.sfree[sl], nullptr));
        k_rms<<<n, kThreads>>>(s.yb, m.F(L(l, "post_ffw_norm.weight")), s.yb, N, m.eps);
        k_add<<<(n * N + B - 1) / B, B>>>(s.xb, s.yb, n * N);
        if (l + 1 == m.n_layers) bt.mark(2);
#if defined(__HIPCC__) && defined(STRATA_MUSE_DFLASH)
        if (s.dflash) s.dflash->tap((int) l, s.xb, pos0, n);
#endif
        CK(cudaGetLastError());
    }
    bt.mark(3);
    bt.report(n);
    if (want_logits) {
        k_rms<<<1, kThreads>>>(s.xb + (size_t) (n - 1) * N, m.F("output_norm.weight"), s.hb, N, m.eps);
        gemv_rows(s, m.W("output.weight"), s.hb, s.logits);
        k_scale<<<((int) m.n_vocab + B - 1) / B, B>>>(s.logits, (int) m.n_vocab, m.logit_scale);
        if (m.softcap > 0.f) k_softcap<<<((int) m.n_vocab + B - 1) / B, B>>>(s.logits, (int) m.n_vocab, m.softcap);
    }
    CK(cudaDeviceSynchronize());
    s.pos += n;
}

// Exact lossless on-GPU greedy argmax reduction for penalty-free greedy paths.
// Preserves std::max_element lowest-index tie-breaking (including -0.0f == +0.0f)
// and propagates any NaN / +/-Inf entry in a row via nonfinite != 0.
struct GreedyRow {
    float score;
    int id;
    int nonfinite;
};

__host__ __device__ __forceinline__ GreedyRow greedy_merge(GreedyRow a, GreedyRow b) {
    if (a.nonfinite | b.nonfinite) return {0.f, -1, 1};
    if (a.id < 0) return b;
    if (b.id < 0) return a;
    if (b.score > a.score || (b.score == a.score && b.id < a.id)) return b;
    return a;
}

constexpr int kGreedyChunks = 32;

template <bool First>
__global__ void k_greedy_argmax(const float* scores, const GreedyRow* parts,
                                GreedyRow* out, int limit) {
    constexpr int Threads = 256;
    __shared__ GreedyRow sh[Threads];
    const int t = threadIdx.x;
    const int row = blockIdx.y;
    GreedyRow best{0.f, -1, 0};
    for (int i = blockIdx.x * Threads + t; i < limit; i += gridDim.x * Threads) {
        GreedyRow v;
        if constexpr (First) {
            const float x = scores[(size_t) row * limit + i];
            v = isfinite(x) ? GreedyRow{x, i, 0} : GreedyRow{0.f, -1, 1};
        } else {
            v = parts[(size_t) row * limit + i];
        }
        best = greedy_merge(best, v);
    }
    sh[t] = best;
    __syncthreads();
    for (int step = Threads / 2; step > 0; step >>= 1) {
        if (t < step) sh[t] = greedy_merge(sh[t], sh[t + step]);
        __syncthreads();
    }
    if (t == 0) out[(size_t) row * gridDim.x + blockIdx.x] = sh[0];
}

std::vector<int> parse_ids(const std::string& s) {
    std::vector<int> v;
    size_t i = 0;
    while (i < s.size()) {
        while (i < s.size() && (s[i] == ',' || s[i] == ' ' || s[i] == '\n' || s[i] == '\r')) ++i;
        if (i >= s.size()) break;
        v.push_back(std::atoi(s.c_str() + i));
        while (i < s.size() && s[i] != ',' && s[i] != ' ' && s[i] != '\n') ++i;
    }
    return v;
}

}  // namespace
