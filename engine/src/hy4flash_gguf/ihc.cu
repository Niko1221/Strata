#include "strata/hy4flash_gguf/ihc.hpp"

#include "strata/kernels/elementwise.hpp"
#include "strata/hy4flash_gguf/own.hpp"
#include "strata/hy4flash_gguf/own_decode.hpp"
#include "own/act_quant.cuh"
#include "own/dense_packed_hc_v2.cuh"
#include "strata/kernels/pdl.hpp"

#include <cstdint>
#include <stdexcept>
#include <string>

#if defined(__HIP_PLATFORM_AMD__) || defined(STRATA_USE_HIP)
#include <hip/hip_runtime.h>
#else
#include <cuda_runtime.h>
#endif

namespace strata::hy4_flash {
namespace {

using strata::kernels::launch_pdl;
using strata::kernels::pdl_trigger;
using strata::kernels::pdl_wait;

constexpr int kBlock = 256;
/// `reduce_streams_gated` holds the gates in shared memory; above this it falls back to two launches.
constexpr int kMaxGated = 64;

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int m = 16; m; m >>= 1) v += __shfl_xor_sync(0xffffffffu, v, m, 32);
    return v;
}

/// pre and post from one mixes column. The orders differ deliberately: post multiplies by `magnitude` BEFORE
/// adding hc_eps, pre has no magnitude at all.
__global__ void gates(const float* __restrict__ mixes, const float* __restrict__ scale,
                      const float* __restrict__ base, int hc, int n_tok, int n_out, float hc_eps,
                      float magnitude, float* __restrict__ pre, float* __restrict__ post) {
    const int i = (int) (blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= hc * n_tok) return;
    const int ih = i % hc, t = i / hc;
    const float* col = mixes + (long long) t * n_out;

    // c50 rounds the scale and the add separately and takes a fast-math sigmoid. Written as intrinsics
    // because `a * b + c` would otherwise contract to one FMA, which is a different (closer) result.
    const float p = __fadd_rn(__fmul_rn(col[ih], scale[0]), base[ih]);
    pre[i] = __fdividef(1.f, 1.f + __expf(-p)) + hc_eps;
    if (post != nullptr) {
        const float q = __fadd_rn(__fmul_rn(col[hc + ih], scale[1]), base[hc + ih]);
        post[i] = __fdividef(1.f, 1.f + __expf(-q)) * magnitude + hc_eps;
    }
}

/// reduced[d, t] = sum_ih x[d, ih, t] * w[ih, t]
__global__ void reduce_streams(const float* __restrict__ x, const float* __restrict__ w, int hidden, int hc,
                              int n_tok, float* __restrict__ reduced) {
    const long long n = (long long) hidden * n_tok;
    for (long long i = blockIdx.x * (long long) blockDim.x + threadIdx.x; i < n;
         i += (long long) gridDim.x * blockDim.x) {
        const int d = (int) (i % hidden);
        const long long t = i / hidden;
        const float* xr = x + t * (long long) hidden * hc + d;
        const float* wr = w + t * hc;
        float acc = 0.f;
        for (int ih = 0; ih < hc; ++ih) acc += xr[(long long) ih * hidden] * wr[ih];
        reduced[i] = acc;
    }
}

/// Fuse gate computation and reduction over the residual streams.
__global__ void reduce_streams_gated(const float* x_, const float* mixes_,
                                     const float* scale_, const float* base_,
                                     int hidden, int hc, int n_tok, int n_out, float hc_eps, float magnitude,
                                     float* post_, float* reduced_) {
    const float* STRATA_PDL_RESTRICT x = x_;
    const float* STRATA_PDL_RESTRICT mixes = mixes_;
    const float* STRATA_PDL_RESTRICT scale = scale_;   // a weight, but tiny: keep it behind the wait too
    const float* STRATA_PDL_RESTRICT base = base_;
    float* STRATA_PDL_RESTRICT post = post_;
    float* STRATA_PDL_RESTRICT reduced = reduced_;
    pdl_trigger();
    pdl_wait();
    __shared__ float s_pre[kMaxGated];
    for (int i = (int) threadIdx.x; i < hc * n_tok; i += (int) blockDim.x) {
        const int ih = i % hc, t = i / hc;
        const float* col = mixes + (long long) t * n_out;
        const float p = __fadd_rn(__fmul_rn(col[ih], scale[0]), base[ih]);
        s_pre[i] = __fdividef(1.f, 1.f + __expf(-p)) + hc_eps;
        if (post != nullptr && blockIdx.x == 0) {
            const float q = __fadd_rn(__fmul_rn(col[hc + ih], scale[1]), base[hc + ih]);
            post[i] = __fdividef(1.f, 1.f + __expf(-q)) * magnitude + hc_eps;
        }
    }
    __syncthreads();

    const long long n = (long long) hidden * n_tok;
    for (long long i = blockIdx.x * (long long) blockDim.x + threadIdx.x; i < n;
         i += (long long) gridDim.x * blockDim.x) {
        const int d = (int) (i % hidden);
        const long long t = i / hidden;
        const float* xr = x + t * (long long) hidden * hc + d;
        const float* wr = s_pre + t * hc;
        float acc = 0.f;
        for (int ih = 0; ih < hc; ++ih) acc += xr[(long long) ih * hidden] * wr[ih];
        reduced[i] = acc;
    }
}

/// out[d, ih, t] = residual[d, ih, t] + y[d, t] * post[ih, t]
__global__ void post_streams(const float* y_, const float* residual_,
                            const float* post_, int hidden, int hc, int n_tok,
                            float* out_) {
    const float* STRATA_PDL_RESTRICT y = y_;
    const float* STRATA_PDL_RESTRICT residual = residual_;
    const float* STRATA_PDL_RESTRICT post = post_;
    float* STRATA_PDL_RESTRICT out = out_;
    pdl_trigger();
    pdl_wait();
    const long long n = (long long) hidden * hc * n_tok;
    for (long long i = blockIdx.x * (long long) blockDim.x + threadIdx.x; i < n;
         i += (long long) gridDim.x * blockDim.x) {
        const int d = (int) (i % hidden);
        const long long rest = i / hidden;
        const int ih = (int) (rest % hc);
        const long long t = rest / hc;
        out[i] = residual[i] + y[t * hidden + d] * post[t * hc + ih];
    }
}

constexpr int kHcSplits = 32;

__global__ void __launch_bounds__(128, 8) hc_pre_partial_k(
    const float* __restrict__ x, const float* __restrict__ fn, float* __restrict__ partials,
    int hc_width, int n_out) {
    const int bid = blockIdx.x;
    const int tok = blockIdx.y;
    x += static_cast<long long>(tok) * hc_width;
    partials += static_cast<long long>(tok) * kHcSplits * 9;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const int n4 = hc_width >> 2;
    const int per_blk = (n4 + kHcSplits - 1) / kHcSplits;
    const int i0 = bid * per_blk;
    const int i1 = min(n4, i0 + per_blk);

    const float4* x4 = reinterpret_cast<const float4*>(x);
    float ssq = 0.0f;
    float dot[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    for (int i = i0 + tid; i < i1; i += 128) {
        const float4 xv = __ldg(x4 + i);
        ssq = __fmaf_rn(xv.x, xv.x, ssq);
        ssq = __fmaf_rn(xv.y, xv.y, ssq);
        ssq = __fmaf_rn(xv.z, xv.z, ssq);
        ssq = __fmaf_rn(xv.w, xv.w, ssq);
#pragma unroll
        for (int o = 0; o < 8; ++o) {
            if (o < n_out) {
                const float4 wv = __ldg(reinterpret_cast<const float4*>(fn + (long long) o * hc_width) + i);
                dot[o] = __fmaf_rn(wv.x, xv.x, dot[o]);
                dot[o] = __fmaf_rn(wv.y, xv.y, dot[o]);
                dot[o] = __fmaf_rn(wv.z, xv.z, dot[o]);
                dot[o] = __fmaf_rn(wv.w, xv.w, dot[o]);
            }
        }
    }
    __shared__ float sw[4][9];
    ssq = warp_sum(ssq);
#pragma unroll
    for (int o = 0; o < 8; ++o) dot[o] = warp_sum(dot[o]);
    if (lane == 0) {
        sw[wid][8] = ssq;
#pragma unroll
        for (int o = 0; o < 8; ++o) sw[wid][o] = dot[o];
    }
    __syncthreads();
    if (tid < 9) {
        partials[bid * 9 + tid] = sw[0][tid] + sw[1][tid] + sw[2][tid] + sw[3][tid];
    }
}

__global__ void __launch_bounds__(512) hc_pre_finish_norm_q8_k(
    const float* __restrict__ x, const float* __restrict__ partials,
    const float* __restrict__ scale, const float* __restrict__ base,
    const float* __restrict__ norm_w,
    float* __restrict__ mixes_out, float* __restrict__ post_out,
    float* __restrict__ reduced_out, char* __restrict__ q8_out,
    int hidden, int hc, int n_out, float rms_eps, float hc_eps, float magnitude,
    size_t row_bytes, size_t dsz) {
    __shared__ float s_mx[9];
    __shared__ float s_pre[4];
    __shared__ float s_wsum[16];
    const int tok = blockIdx.x;
    x += static_cast<long long>(tok) * hidden * hc;
    partials += static_cast<long long>(tok) * kHcSplits * 9;
    if (mixes_out) mixes_out += static_cast<long long>(tok) * n_out;
    if (post_out) post_out += static_cast<long long>(tok) * hc;
    reduced_out += static_cast<long long>(tok) * hidden;
    q8_out += static_cast<size_t>(tok) * row_bytes;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    if (wid < 9) {
        float v = partials[lane * 9 + wid];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
        if (lane == 0) s_mx[wid] = v;
    }
    __syncthreads();
    if (tid < 4) {
        const float inv = __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(__fdiv_rn(s_mx[8], (float) (hidden * hc)), rms_eps)));
        const float mpre = __fmul_rn(s_mx[tid], inv);
        if (mixes_out) mixes_out[tid] = mpre;
        const float p = __fadd_rn(__fmul_rn(mpre, scale[0]), base[tid]);
        s_pre[tid] = __fdividef(1.f, 1.f + __expf(-p)) + hc_eps;
        if (post_out && n_out >= 2 * hc) {
            const float mpost = __fmul_rn(s_mx[hc + tid], inv);
            if (mixes_out) mixes_out[hc + tid] = mpost;
            const float q = __fadd_rn(__fmul_rn(mpost, scale[1]), base[hc + tid]);
            post_out[tid] = __fdividef(1.f, 1.f + __expf(-q)) * magnitude + hc_eps;
        }
    }
    __syncthreads();
    const float p0 = s_pre[0], p1 = s_pre[1], p2 = s_pre[2], p3 = s_pre[3];
    const int nblk = hidden >> 5;
    float rv[12];
    float acc = 0.0f;
    int k = 0;
    for (int b = wid; b < nblk; b += 16) {
        const int c = (b << 5) + lane;
        const float v = __fmaf_rn(__ldg(x + c), p0,
                        __fmaf_rn(__ldg(x + hidden + c), p1,
                        __fmaf_rn(__ldg(x + 2 * hidden + c), p2,
                        __fmul_rn(__ldg(x + 3 * hidden + c), p3))));
        rv[k++] = v;
        acc = __fmaf_rn(v, v, acc);
    }
    acc = __fadd_rn(acc, __shfl_xor_sync(0xffffffffu, acc, 16));
    acc = __fadd_rn(acc, __shfl_xor_sync(0xffffffffu, acc, 8));
    acc = __fadd_rn(acc, __shfl_xor_sync(0xffffffffu, acc, 4));
    acc = __fadd_rn(acc, __shfl_xor_sync(0xffffffffu, acc, 2));
    acc = __fadd_rn(acc, __shfl_xor_sync(0xffffffffu, acc, 1));
    if (lane == 0) s_wsum[wid] = acc;
    __syncthreads();
    float tot = 0.0f;
#pragma unroll
    for (int i = 0; i < 16; ++i) tot = __fadd_rn(tot, s_wsum[i]);
    const float inv2 = __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(__fdiv_rn(tot, (float) hidden), rms_eps)));
    k = 0;
    for (int b = wid; b < nblk; b += 16) {
        const int c = (b << 5) + lane;
        float v = __fmul_rn(rv[k++], inv2);
        if (norm_w) v = __fmul_rn(v, __ldg(norm_w + c));
        reduced_out[c] = v;
        float amax = fabsf(v);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        const bool live = amax >= own::kActFlush;
        const float id = live ? __fdiv_rn(127.0f, amax) : 0.0f;
        float rf = own::round_half_away_dev(__fmul_rn(v, id));
        rf = fminf(127.0f, fmaxf(-127.0f, rf));
        const int qi = static_cast<int>(rf);
        int sum_q = qi;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) sum_q += __shfl_xor_sync(0xffffffffu, sum_q, o);
        q8_out[c] = static_cast<char>(qi);
        if (lane == 0) {
            const float d = live ? __fdiv_rn(amax, 127.0f) : 0.0f;
            reinterpret_cast<float*>(q8_out + hidden)[b] = d;
            reinterpret_cast<float*>(q8_out + hidden + dsz)[b] = __fmul_rn(d, static_cast<float>(sum_q));
        }
    }
}

constexpr int kHcReduceMaxHidden = 4096;
constexpr int kHcReduceRegs = kHcReduceMaxHidden / 512;
static_assert(kHcReduceRegs == 8, "hc_reduce_norm_q8_k expects 8 scalar registers per thread");

/// 0-ULP bit-exact fusion of reduce_streams_gated + rms_norm_quant_reg_k<16, 12> for nt=1, hc=4, 2048 < hidden <= 4096.
__global__ void __launch_bounds__(512) hc_reduce_norm_q8_k(
    const float* __restrict__ x, const float* __restrict__ mixes,
    const float* __restrict__ scale, const float* __restrict__ base,
    const float* __restrict__ norm_w,
    float* __restrict__ post_out, float* __restrict__ reduced_out, char* __restrict__ q8_out,
    int hidden, int n_out, float rms_eps, float hc_eps, float magnitude, size_t dsz) {
    __shared__ float s_pre[4];
    __shared__ float s_wsum[16];
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    if (hidden > kHcReduceMaxHidden) return;
    if (tid < 4) {
        const float p = __fadd_rn(__fmul_rn(mixes[tid], scale[0]), base[tid]);
        s_pre[tid] = __fdividef(1.f, 1.f + __expf(-p)) + hc_eps;
        if (post_out != nullptr && n_out >= 8) {
            const float q = __fadd_rn(__fmul_rn(mixes[4 + tid], scale[1]), base[4 + tid]);
            post_out[tid] = __fdividef(1.f, 1.f + __expf(-q)) * magnitude + hc_eps;
        }
    }
    __syncthreads();
    const float pr[4] = {s_pre[0], s_pre[1], s_pre[2], s_pre[3]};
    const int nblk = hidden >> 5;
    float rv[kHcReduceRegs];
    float acc = 0.0f;
#pragma unroll
    for (int k = 0; k < kHcReduceRegs; ++k) {
        const int b = wid + k * 16;
        if (b < nblk) {
            const int c = (b << 5) + lane;
            float v = 0.f;
#pragma unroll
            for (int ih = 0; ih < 4; ++ih) v += __ldg(x + (long long) ih * hidden + c) * pr[ih];
            rv[k] = v;
            acc = __fmaf_rn(v, v, acc);
        }
    }
    acc = __fadd_rn(acc, __shfl_xor_sync(0xffffffffu, acc, 16));
    acc = __fadd_rn(acc, __shfl_xor_sync(0xffffffffu, acc, 8));
    acc = __fadd_rn(acc, __shfl_xor_sync(0xffffffffu, acc, 4));
    acc = __fadd_rn(acc, __shfl_xor_sync(0xffffffffu, acc, 2));
    acc = __fadd_rn(acc, __shfl_xor_sync(0xffffffffu, acc, 1));
    if (lane == 0) s_wsum[wid] = acc;
    __syncthreads();
    float tot = 0.0f;
#pragma unroll
    for (int i = 0; i < 16; ++i) tot = __fadd_rn(tot, s_wsum[i]);
    const float inv = __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(__fdiv_rn(tot, (float) hidden), rms_eps)));
#pragma unroll
    for (int k = 0; k < kHcReduceRegs; ++k) {
        const int b = wid + k * 16;
        if (b < nblk) {
            const int c = (b << 5) + lane;
            float v = __fmul_rn(rv[k], inv);
            if (norm_w != nullptr) v = __fmul_rn(v, __ldg(norm_w + c));
            reduced_out[c] = v;
            float amax = fabsf(v);
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
            const bool live = amax >= own::kActFlush;
            const float id = live ? __fdiv_rn(127.0f, amax) : 0.0f;
            float rf = own::round_half_away_dev(__fmul_rn(v, id));
            rf = fminf(127.0f, fmaxf(-127.0f, rf));
            const int qi = static_cast<int>(rf);
            int sum_q = qi;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) sum_q += __shfl_xor_sync(0xffffffffu, sum_q, o);
            q8_out[c] = static_cast<char>(qi);
            if (lane == 0) {
                const float d = live ? __fdiv_rn(amax, 127.0f) : 0.0f;
                reinterpret_cast<float*>(q8_out + hidden)[b] = d;
                reinterpret_cast<float*>(q8_out + hidden + dsz)[b] = __fmul_rn(d, static_cast<float>(sum_q));
            }
        }
    }
}

/// Exact scalar stride-512 reduction matching own::rms_norm_k + post_streams (0-ULP bit-exact).
__global__ void __launch_bounds__(512) post_rms_streams_k(
    const float* __restrict__ y, const float* __restrict__ norm_w,
    const float* __restrict__ residual, const float* __restrict__ post,
    float* __restrict__ out, int hidden, float eps) {
    __shared__ float s_wsum[16];
    const int tok = blockIdx.x;
    y += static_cast<long long>(tok) * hidden;
    residual += static_cast<long long>(tok) * 4 * hidden;
    post += static_cast<long long>(tok) * 4;
    out += static_cast<long long>(tok) * 4 * hidden;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    float rv[8];
    float acc = 0.0f;
    int k = 0;
    for (int c = tid; c < hidden; c += 512) {
        const float v = __ldg(y + c);
        rv[k++] = v;
        acc = __fmaf_rn(v, v, acc);
    }
    acc = __fadd_rn(acc, __shfl_xor_sync(0xffffffffu, acc, 16));
    acc = __fadd_rn(acc, __shfl_xor_sync(0xffffffffu, acc, 8));
    acc = __fadd_rn(acc, __shfl_xor_sync(0xffffffffu, acc, 4));
    acc = __fadd_rn(acc, __shfl_xor_sync(0xffffffffu, acc, 2));
    acc = __fadd_rn(acc, __shfl_xor_sync(0xffffffffu, acc, 1));
    if (lane == 0) s_wsum[wid] = acc;
    __syncthreads();
    float tot = 0.0f;
#pragma unroll
    for (int i = 0; i < 16; ++i) tot = __fadd_rn(tot, s_wsum[i]);
    const float inv = __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(__fdiv_rn(tot, (float) hidden), eps)));
    const float p0 = __ldg(post + 0), p1 = __ldg(post + 1), p2 = __ldg(post + 2), p3 = __ldg(post + 3);
    const float* r0 = residual;
    const float* r1 = residual + hidden;
    const float* r2 = residual + 2 * hidden;
    const float* r3 = residual + 3 * hidden;
    float* o0 = out;
    float* o1 = out + hidden;
    float* o2 = out + 2 * hidden;
    float* o3 = out + 3 * hidden;
    k = 0;
    for (int c = tid; c < hidden; c += 512) {
        float v = __fmul_rn(rv[k++], inv);
        if (norm_w != nullptr) v = __fmul_rn(v, __ldg(norm_w + c));
        o0[c] = __ldg(r0 + c) + v * p0;
        o1[c] = __ldg(r1 + c) + v * p1;
        o2[c] = __ldg(r2 + c) + v * p2;
        o3[c] = __ldg(r3 + c) + v * p3;
    }
}

void launched(const char* what) {
    const auto e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

unsigned grid_for(long long n) {
    const long long g = (n + kBlock - 1) / kBlock;
    return (unsigned) (g < 65535 ? (g < 1 ? 1 : g) : 65535);
}

}  // namespace

std::size_t hc_scratch_bytes(int hc_width, int n_tok) {
    if (hc_width <= 0 || n_tok <= 0) return 0;
    const std::size_t norm = (std::size_t) hc_width * (std::size_t) n_tok * sizeof(float);
    return norm + own::act_size(hc_width, n_tok);
}

void hc_flat_rms(const float* x, float* out, int hc_width, int n_tok, float eps, void* stream) {
    if (x == nullptr || out == nullptr || hc_width <= 0 || n_tok <= 0 || stream == nullptr)
        throw std::invalid_argument("hc_flat_rms: a stream, positive extents and non-null buffers");
    // The shared block-per-row RMS (kernels/elementwise): same shape, same butterfly reduction, same 256
    // threads, so this is bitwise what `flat_rms` produced - it WAS this kernel, generalised and moved so
    // that the weighted in-place form the decode path needs is not a second copy of it.
    own::rms_norm_block(x, nullptr, out, n_tok, hc_width, eps, stream);
}

void hc_gates(const float* mixes, const float* scale, const float* base, int hc, int n_tok, int n_out,
              float hc_eps, float magnitude, float* pre, float* post, void* stream) {
    if (mixes == nullptr || scale == nullptr || base == nullptr || pre == nullptr || hc <= 0 || n_tok <= 0 ||
        stream == nullptr)
        throw std::invalid_argument("hc_gates: a stream, positive extents and non-null buffers");
    // With a post the matrix must carry both halves; without one it carries only the pre coefficients.
    if (n_out != (post != nullptr ? 2 * hc : hc))
        throw std::invalid_argument("hc_gates: n_out must be 2 * hc with a post gate and hc without one");
    const long long n = (long long) hc * n_tok;
    gates<<<grid_for(n), kBlock, 0, static_cast<cudaStream_t>(stream)>>>(mixes, scale, base, hc, n_tok, n_out,
                                                                        hc_eps, magnitude, pre, post);
    launched("hc_gates");
}

void hc_reduce(const float* x, const float* w, int hidden, int hc, int n_tok, float* reduced, void* stream) {
    if (x == nullptr || w == nullptr || reduced == nullptr || hidden <= 0 || hc <= 0 || n_tok <= 0 ||
        stream == nullptr)
        throw std::invalid_argument("hc_reduce: a stream, positive extents and non-null buffers");
    reduce_streams<<<grid_for((long long) hidden * n_tok), kBlock, 0, static_cast<cudaStream_t>(stream)>>>(
        x, w, hidden, hc, n_tok, reduced);
    launched("hc_reduce");
}

void hc_post(const float* y, const float* residual, const float* post, int hidden, int hc, int n_tok,
             float* out, void* stream) {
    if (y == nullptr || residual == nullptr || post == nullptr || out == nullptr || hidden <= 0 || hc <= 0 ||
        n_tok <= 0 || stream == nullptr)
        throw std::invalid_argument("hc_post: a stream, positive extents and non-null buffers");
    launch_pdl(post_streams, grid_for((long long) hidden * hc * n_tok), kBlock, 0,
               static_cast<cudaStream_t>(stream), y, residual, post, hidden, hc, n_tok, out);
    launched("hc_post");
}

void hc_pre(const float* x, const void* fn, const float* scale, const float* base, int hidden, int hc,
            int n_tok, int n_out, float rms_eps, float hc_eps, float magnitude, void* scratch, float* mixes,
            float* pre, float* post, float* reduced, void* stream, MatCtx* mc, int fn_type) {
    if (x == nullptr || fn == nullptr || scratch == nullptr || mixes == nullptr || reduced == nullptr ||
        hidden <= 0 || hc <= 0 || n_tok <= 0 || stream == nullptr)
        throw std::invalid_argument("hc_pre: a stream, positive extents and non-null buffers");
    const int hc_width = hidden * hc;

    float* norm = static_cast<float*>(scratch);
    void* q8 = static_cast<void*>(norm + (std::size_t) hc_width * n_tok);

    // The norm in F32, then the activation image from it. Under STRATA_HY4_FLASH_FUSED_NORM_QUANT=1:
    // - F32 (0) / BF16 (30) hc_*_fn never reads q8 (mat.cu), eliminating 85 dead quantize_act(12288) launches/tok.
    // - Quantised hc_*_fn fuses RMS norm + Rule-E quantisation into a single 0-ULP bit-exact launch.
    // F32 (0) / BF16 (30) hc_*_fn never reads q8 (mat.cu), so skipping the dead quantize_act is 0-ULP identical.
    if (fn_type == 0 || fn_type == 30) {
        hc_flat_rms(x, norm, hc_width, n_tok, rms_eps, stream);
        q8 = nullptr;
    } else if (own::fused_norm_quant_enabled()) {
        own::rms_norm_quantize_act(x, nullptr, norm, q8, n_tok, hc_width, rms_eps, stream);
    } else {
        hc_flat_rms(x, norm, hc_width, n_tok, rms_eps, stream);
        own::quantize_act(norm, q8, hc_width, n_tok, stream);
    }
    float* normed = norm;
    // The shared pair, not a matvec of our own: Q4_K is type 12 in the engine's stable-id table. The Q8_1
    // came from the fused kernel above, so only the FP16 image is made here.
    const MatIn flat = mat_staged(mc, normed, q8, hc_width, n_tok, stream, kSiteMixes);
    mat_apply(flat, fn_type, fn, mixes, hc_width, n_out, n_tok, stream, kSiteMixes);
    // The ORIGINAL x: `norm` exists only to produce the mixes.
    if (hc * n_tok <= kMaxGated) {
        launch_pdl(reduce_streams_gated, grid_for((long long) hidden * n_tok), kBlock, 0,
                   static_cast<cudaStream_t>(stream),
                   x, mixes, scale, base, hidden, hc, n_tok, n_out, hc_eps, magnitude, post, reduced);
        launched("hc_pre gated reduce");
    } else {
        hc_gates(mixes, scale, base, hc, n_tok, n_out, hc_eps, magnitude, pre, post, stream);
        hc_reduce(x, pre, hidden, hc, n_tok, reduced, stream);
    }
}

void hc_pre_norm_q8(const float* x, const void* fn, const float* scale, const float* base,
                    const float* norm_w, int hidden, int hc, int n_tok, int n_out, float rms_eps,
                    float hc_eps, float magnitude, void* scratch, float* mixes, float* pre,
                    float* post, float* reduced, void* q8_out, void* stream, MatCtx* mc, int fn_type) {
    const int hc_width = hidden * hc;
    // ARCH-5: Fused HC pre-norm + linear (BOTH F32 fn_type=0 AND BF16 fn_type=30!) + gates + reduce + norm + Q8!
    if (n_tok >= 1 && n_tok <= 16 && (fn_type == 0 || fn_type == 30) && hc == 4 && n_out == 8 &&
        own::hc_pre_norm_q8_v2(x, fn, fn_type, scale, base, norm_w, hidden, n_tok, n_out,
                               rms_eps, hc_eps, magnitude, scratch, mixes, post, reduced, q8_out, stream)) {
        return;
    }
    const bool ok_fused = n_tok >= 1 && n_tok <= 16 && fn_type == 0 && hc == 4 && n_out == 8 &&
                          (hidden & 31) == 0 && hidden <= 6144 && (hc_width & 3) == 0 &&
                          (((reinterpret_cast<std::uintptr_t>(x) | reinterpret_cast<std::uintptr_t>(fn)) & 15u) == 0);
    if (ok_fused) {
        const auto st = static_cast<cudaStream_t>(stream);
        float* partials = static_cast<float*>(scratch);
        hc_pre_partial_k<<<dim3(kHcSplits, static_cast<unsigned>(n_tok)), 128, 0, st>>>(
            x, static_cast<const float*>(fn), partials, hc_width, n_out);
        hc_pre_finish_norm_q8_k<<<static_cast<unsigned>(n_tok), 512, 0, st>>>(
            x, partials, scale, base, norm_w, mixes, post, reduced, static_cast<char*>(q8_out),
            hidden, hc, n_out, rms_eps, hc_eps, magnitude, own::act_row_size(hidden), own::row_dsz(hidden));
        launched("hc_pre_norm_q8");
        return;
    }
    if (n_tok > 16 && hc == 4 && n_out == 8 && (hidden & 31) == 0) {
        // ARCH-5: Prefill fused gates + 4-stream reduce + weighted RMS norm + Rule-E Q8_1 quant in ONE float4 pass!
        float* norm = static_cast<float*>(scratch);
        void* q8 = static_cast<void*>(norm + (std::size_t) hc_width * n_tok);
        if (fn_type == 0 || fn_type == 30) {
            hc_flat_rms(x, norm, hc_width, n_tok, rms_eps, stream);
            q8 = nullptr;
        } else if (own::fused_norm_quant_enabled()) {
            own::rms_norm_quantize_act(x, nullptr, norm, q8, n_tok, hc_width, rms_eps, stream);
        } else {
            hc_flat_rms(x, norm, hc_width, n_tok, rms_eps, stream);
            own::quantize_act(norm, q8, hc_width, n_tok, stream);
        }
        const MatIn flat = mat_staged(mc, norm, q8, hc_width, n_tok, stream, kSiteMixes);
        mat_apply(flat, fn_type, fn, mixes, hc_width, n_out, n_tok, stream, kSiteMixes);
        if (own::hc_reduce_norm_prefill_v2(x, mixes, scale, base, norm_w, hidden, n_tok, n_out,
                                           rms_eps, hc_eps, magnitude, post, reduced, q8_out, stream)) {
            return;
        }
    }
    if (n_tok == 1 && hc == 4 && n_out == 8 && (hidden & 31) == 0 &&
        hidden > 2048 && hidden <= kHcReduceMaxHidden) {
        float* norm = static_cast<float*>(scratch);
        void* q8 = static_cast<void*>(norm + (std::size_t) hc_width);
        if (fn_type == 0 || fn_type == 30) {
            hc_flat_rms(x, norm, hc_width, 1, rms_eps, stream);
            q8 = nullptr;
        } else if (own::fused_norm_quant_enabled()) {
            own::rms_norm_quantize_act(x, nullptr, norm, q8, 1, hc_width, rms_eps, stream);
        } else {
            hc_flat_rms(x, norm, hc_width, 1, rms_eps, stream);
            own::quantize_act(norm, q8, hc_width, 1, stream);
        }
        const MatIn flat = mat_staged(mc, norm, q8, hc_width, 1, stream, kSiteMixes);
        mat_apply(flat, fn_type, fn, mixes, hc_width, n_out, 1, stream, kSiteMixes);
        hc_reduce_norm_q8_k<<<1, 512, 0, static_cast<cudaStream_t>(stream)>>>(
            x, mixes, scale, base, norm_w, post, reduced, static_cast<char*>(q8_out),
            hidden, n_out, rms_eps, hc_eps, magnitude, own::row_dsz(hidden));
        launched("hc_reduce_norm_q8");
        return;
    }
    hc_pre(x, fn, scale, base, hidden, hc, n_tok, n_out, rms_eps, hc_eps, magnitude, scratch,
           mixes, pre, post, reduced, stream, mc, fn_type);
    own::rms_norm_quantize_act(reduced, norm_w, reduced, q8_out, n_tok, hidden, rms_eps, stream);
}

void hc_post_rms(const float* y, const float* norm_w, const float* residual, const float* post,
                 int hidden, int hc, int n_tok, float rms_eps, float* out, void* stream) {
    // Keep 0-ULP stride-512 fused post_rms_streams_k for decode/verify windows (n_tok <= 16);
    // use ARCH-5 vectorized float4 hc_post_rms_v2 for prefill (n_tok > 16) & other hidden widths!
    const bool ok_fused = n_tok >= 1 && n_tok <= 16 && hc == 4 && hidden > 2048 && hidden <= 4096;
    if (ok_fused) {
        post_rms_streams_k<<<static_cast<unsigned>(n_tok), 512, 0, static_cast<cudaStream_t>(stream)>>>(
            y, norm_w, residual, post, out, hidden, rms_eps);
        launched("hc_post_rms");
        return;
    }
    if (hc == 4 && n_tok >= 1 && own::hc_post_rms_v2(y, norm_w, residual, post, hidden, n_tok, rms_eps, out, stream)) {
        return;
    }
    own::rms_norm_block(y, norm_w, const_cast<float*>(y), n_tok, hidden, rms_eps, stream);
    hc_post(y, residual, post, hidden, hc, n_tok, out, stream);
}

}  // namespace strata::hy4_flash
