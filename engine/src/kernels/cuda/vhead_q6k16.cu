// src/kernels/cuda/vhead_q6k16.cu - the verify head's Q6_K matvec for 9..16 columns in one pass (dec2); see the header.
//
// The pieces below are native_mmvq.cu's, copied so the dense kernels' file is not touched: Q6KBlock, Q6KTraits::load,
// q6_q8_dot_sc, IlQ6K::apply, native_mmvq_il_kernel's loop and reduction.  The activations come from a 16-column
// block-major interleaved copy (the same ints and scales as native_q8_1_interleave's copy, 16 to a row).
#include "strata/kernels/vhead_q6k16.hpp"
#include "strata/kernels/dp4a.hpp"
#include "strata/kernels/window_limits.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdlib>

namespace strata::kernels {
#if !defined(__HIPCC__)
namespace {

constexpr int WARP = 32;
constexpr int Q8K = 32;
constexpr int CP = 16;   // columns a row of the interleaved copy

struct Q6KBlock {
    uint8_t ql[128];
    uint8_t qh[64];
    int8_t scales[16];
    half d;
};
struct Q81Block {
    half2 ds;
    int8_t qs[32];
};

__device__ __forceinline__ int load_int_b2(const void* ptr, int i32) {
    const auto* x = static_cast<const uint16_t*>(ptr);
    int value = x[2 * i32] << 0;
    value |= x[2 * i32 + 1] << 16;
    return value;
}
__device__ __forceinline__ float warp_sum(float x) {
#pragma unroll
    for (int offset = WARP / 2; offset > 0; offset >>= 1) x += __shfl_xor_sync(0xffffffff, x, offset, WARP);
    return x;
}
__device__ __forceinline__ float q6_q8_dot_sc(int vl, int vh, const int* __restrict__ u, int sc0, int sc1, float d,
                                              const float* __restrict__ d8) {
    float sumf = 0.0f;
    const int scs[2] = {sc0, sc1};
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int sc = scs[i];
        const int vil = (vl >> (4 * i)) & 0x0f0f0f0f;
        const int vih = ((vh >> (4 * i)) << 4) & 0x30303030;
        const int vi = __vsubss4(vil | vih, 0x20202020);
        sumf += d8[i] * (STRATA_DP4A(vi, u[i], 0) * sc);
    }
    return d * sumf;
}
struct W6 { int vl, vh, sc0, sc1; float d; int bq8_offset; };
__device__ __forceinline__ W6 load6(const Q6KBlock* __restrict__ w, int iqs) {
    W6 r;
    r.bq8_offset = 4 * (iqs / 16) + (iqs % 16) / 8;
    const int scale_offset = 8 * (iqs / 16) + (iqs % 16) / 4;
    const int vh_shift = 2 * ((iqs % 16) / 8);
    r.vl = load_int_b2(w->ql, iqs);
    r.vh = load_int_b2(w->qh, 8 * (iqs / 16) + iqs % 8) >> vh_shift;
    r.sc0 = w->scales[scale_offset];
    r.sc1 = w->scales[scale_offset + 4];
    r.d = w->d;
    return r;
}
// 16 columns, block-major: u(b, p) = int p of block b of every column, scales(b) = the blocks' d
template <int NC> struct X16 {
    const int* __restrict__ q;
    const float* __restrict__ d;
    __device__ __forceinline__ void u(int b, int p, int (&o)[NC]) const {
        const int* s = q + (std::size_t(b) * 8 + p) * CP;
#pragma unroll
        for (int j = 0; j < NC; j += 4) {
            const int4 a = *reinterpret_cast<const int4*>(s + j);
            o[j] = a.x;
            if (j + 1 < NC) o[j + 1] = a.y;
            if (j + 2 < NC) o[j + 2] = a.z;
            if (j + 3 < NC) o[j + 3] = a.w;
        }
    }
    __device__ __forceinline__ void scales(int b, float (&o)[NC]) const {
        const float* s = d + std::size_t(b) * CP;
#pragma unroll
        for (int j = 0; j < NC; j += 4) {
            const float4 a = *reinterpret_cast<const float4*>(s + j);
            o[j] = a.x;
            if (j + 1 < NC) o[j + 1] = a.y;
            if (j + 2 < NC) o[j + 2] = a.z;
            if (j + 3 < NC) o[j + 3] = a.w;
        }
    }
};

__global__ void il16_interleave_kernel(const Q81Block* __restrict__ y, int* __restrict__ q, float* __restrict__ dl, int nb,
                                       int n_total) {
    const int i = int(blockIdx.x) * 256 + int(threadIdx.x);
    if (i >= n_total) return;
    const int c = i / (nb * 8), r = i - c * nb * 8, b = r / 8, p = r % 8;
    const Q81Block& blk = y[std::size_t(c) * nb + b];
    q[(std::size_t(b) * 8 + p) * CP + c] = reinterpret_cast<const int*>(blk.qs)[p];
    if (p == 0) dl[std::size_t(b) * CP + c] = __low2float(blk.ds);
}

// native_mmvq_il_kernel<IlQ6K, NC, R> (Q6KTraits: T = 32, so SUB = 1, KBY = 8, kqs = lane), its four partial sums a
// lane computed one after the other instead of interleaved: partial v still takes blocks v, v + 4, ... in that order
// from 0, and s = p0, s += p1, s += p2, s += p3 as before, so every value is the same; two sets of NC x R accumulators
// live instead of four (the registers for more rows a warp)
template <int NC, int R, int MINB = 1>
__launch_bounds__(4 * WARP, MINB)
__global__ void il16_q6k_kernel(const Q6KBlock* __restrict__ w, const int* __restrict__ xq, const float* __restrict__ xd,
                                float* __restrict__ y, int n_in, int n_out) {
    const int lane = int(threadIdx.x) & (WARP - 1);
    const X16<NC> x{xq, xd};
    const int bpr = n_in / 256;
    const int kqs = lane;
    const int nm = bpr;
    for (int grp = int(blockIdx.x) * 4 + (int(threadIdx.x) >> 5); grp * R < n_out; grp += int(gridDim.x) * 4) {
        const int row0 = grp * R;
        float sum[R][NC];
#pragma unroll
        for (int v = 0; v < 4; ++v) {
            float acc[R][NC];
#pragma unroll
            for (int i = 0; i < R; ++i)
#pragma unroll
                for (int c = 0; c < NC; ++c) acc[i][c] = 0.0f;
            for (int m0 = 0; m0 < nm; m0 += 4) {
                const int kbx = m0 + v;
                if (kbx < bpr) {
#pragma unroll
                    for (int i = 0; i < R; ++i) {
                        const int row = min(row0 + i, n_out - 1);
                        const W6 r = load6(w + std::size_t(row) * bpr + kbx, kqs);
                        const int kby = kbx * 8;
                        int u[2][NC];
                        float d8[2][NC];
#pragma unroll
                        for (int i2 = 0; i2 < 2; ++i2) {
                            x.u(kby + r.bq8_offset + 2 * i2, kqs % 8, u[i2]);
                            x.scales(kby + r.bq8_offset + 2 * i2, d8[i2]);
                        }
#pragma unroll
                        for (int c = 0; c < NC; ++c) {
                            const int uc[2] = {u[0][c], u[1][c]};
                            const float dc[2] = {d8[0][c], d8[1][c]};
                            acc[i][c] += q6_q8_dot_sc(r.vl, r.vh, uc, r.sc0, r.sc1, r.d, dc);
                        }
                    }
                }
            }
#pragma unroll
            for (int i = 0; i < R; ++i)
#pragma unroll
                for (int c = 0; c < NC; ++c) {
                    if (v == 0) sum[i][c] = acc[i][c];
                    else sum[i][c] += acc[i][c];
                }
        }
#pragma unroll
        for (int i = 0; i < R; ++i)
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                const float s = warp_sum(sum[i][c]);
                if (lane == 0 && row0 + i < n_out) y[std::size_t(c) * n_out + row0 + i] = s;
            }
    }
}

int il16_rows() {
    static const int r = [] { const char* v = std::getenv("STRATA_HEAD_IL16_ROWS"); const int x = v ? std::atoi(v) : 2; return x == 1 || x == 3 || x == 4 ? x : 2; }();
    return r;
}

int il16_minb() {
    static const int m = [] { const char* v = std::getenv("STRATA_HEAD_IL16_MINB"); const int x = v ? std::atoi(v) : 4; return x == 1 || x == 5 ? x : 4; }();
    return m;
}

template <int R>
void launch_r(const Q6KBlock* w, const int* xq, const float* xd, float* y, int n_in, int n_out, int ncols, cudaStream_t s) {
    const unsigned blocks = unsigned(((n_out + R - 1) / R + 3) / 4);
    switch (ncols) {
#define STRATA_IL16(N) case N: \
            if (R == 2 && il16_minb() == 4) il16_q6k_kernel<N, R, 4><<<blocks, 4 * WARP, 0, s>>>(w, xq, xd, y, n_in, n_out); \
            else if (R == 2 && il16_minb() == 5) il16_q6k_kernel<N, R, 5><<<blocks, 4 * WARP, 0, s>>>(w, xq, xd, y, n_in, n_out); \
            else il16_q6k_kernel<N, R><<<blocks, 4 * WARP, 0, s>>>(w, xq, xd, y, n_in, n_out); \
            break;
        STRATA_IL16(9) STRATA_IL16(10) STRATA_IL16(11) STRATA_IL16(12)
        STRATA_IL16(13) STRATA_IL16(14) STRATA_IL16(15) STRATA_IL16(16)
#undef STRATA_IL16
        default: break;
    }
}

}  // namespace

bool vhead_q6k16_supported() {
#if !defined(STRATA_Q4_OPT) || STRATA_VERIFY_MAX_T <= 8
    return false;
#else
    static const bool env_off = [] { const char* v = std::getenv("STRATA_HEAD_IL16"); return v != nullptr && v[0] == '0'; }();
    if (env_off) return false;
    static int ok[64] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { (void) cudaGetLastError(); return false; }
    if (ok[dev] == 0) {
        int ma = 0, mi = 0;
        const bool good = cudaDeviceGetAttribute(&ma, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                          cudaDeviceGetAttribute(&mi, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess && ma == 8 && mi == 6;
        if (!good) (void) cudaGetLastError();
        ok[dev] = good ? 1 : -1;
    }
    return ok[dev] > 0;
#endif
}

std::size_t vhead_q6k16_il_bytes(int n_in) {
    const std::size_t nb = std::size_t(n_in / Q8K);
    return nb * 8 * CP * sizeof(int) + nb * CP * sizeof(float);
}

bool vhead_q6k16(const void* w, const void* x_q8_1, void* x_il, float* y, int n_in, int n_out, int ncols, void* stream) {
    if (ncols < 9 || ncols > 16 || n_in % 256 != 0 || n_out <= 0 || !vhead_q6k16_supported()) return false;
    const cudaStream_t s = static_cast<cudaStream_t>(stream);
    const int nb = n_in / Q8K;
    int* q = static_cast<int*>(x_il);
    float* d = reinterpret_cast<float*>(q + std::size_t(nb) * 8 * CP);
    const int n_total = nb * 8 * ncols;
    il16_interleave_kernel<<<unsigned((n_total + 255) / 256), 256, 0, s>>>(static_cast<const Q81Block*>(x_q8_1), q, d, nb, n_total);
    const auto* wb = static_cast<const Q6KBlock*>(w);
    switch (il16_rows()) {   // rows a warp (STRATA_HEAD_IL16_ROWS, default 2): every choice is the same bits, only speed
        case 1: launch_r<1>(wb, q, d, y, n_in, n_out, ncols, s); break;
        case 3: launch_r<3>(wb, q, d, y, n_in, n_out, ncols, s); break;
        case 4: launch_r<4>(wb, q, d, y, n_in, n_out, ncols, s); break;
        default: launch_r<2>(wb, q, d, y, n_in, n_out, ncols, s); break;
    }
    return cudaGetLastError() == cudaSuccess;
}
#else   // HIP: the groups of 8 (the stand-ins)
bool vhead_q6k16_supported() { return false; }
std::size_t vhead_q6k16_il_bytes(int) { return 0; }
bool vhead_q6k16(const void*, const void*, void*, float*, int, int, int, void*) { return false; }
#endif

}  // namespace strata::kernels
