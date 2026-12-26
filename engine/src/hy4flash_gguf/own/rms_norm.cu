// Strata's own RMS norm for the Hy4-Flash GGUF engine, written from the contract in own.hpp alone:
//   out[r][c] = x[r][c] * rsqrt(mean_c(x[r][c]^2) + eps) * (w ? w[c] : 1).
// One block a row. The sum of squares is a fixed-shape reduction: thread t adds elements t, t+T, t+2T, ... with fma in
// that order (T a function of `cols` only), the warp partials are added by an xor butterfly and the warp sums in warp
// order, so a row's bits depend on neither `rows` nor the launch. `out` may be `x`: every element is read by the thread
// that later writes it, after the reduction.
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdlib>
#include <stdexcept>

#include "own/act_quant.cuh"
#include "strata/hy4flash_gguf/own.hpp"
#include "strata/hy4flash_gguf/own_decode.hpp"

namespace strata::hy4_flash::own {
namespace {

int threads_for(std::int64_t cols) { return cols <= 256 ? 64 : cols <= 2048 ? 256 : 512; }

__device__ __forceinline__ float rms_inv_row(const float* xr, long long cols, float eps, float* warp_sum) {
    float acc = 0.0f;
    for (long long c = threadIdx.x; c < cols; c += blockDim.x) {
        const float v = xr[c];
        acc = __fmaf_rn(v, v, acc);
    }
    acc = __fadd_rn(acc, __shfl_xor_sync(0xffffffffu, acc, 16));
    acc = __fadd_rn(acc, __shfl_xor_sync(0xffffffffu, acc, 8));
    acc = __fadd_rn(acc, __shfl_xor_sync(0xffffffffu, acc, 4));
    acc = __fadd_rn(acc, __shfl_xor_sync(0xffffffffu, acc, 2));
    acc = __fadd_rn(acc, __shfl_xor_sync(0xffffffffu, acc, 1));
    if ((threadIdx.x & 31) == 0) warp_sum[threadIdx.x >> 5] = acc;
    __syncthreads();
    float total = 0.0f;
    for (int i = 0; i < (int) (blockDim.x >> 5); ++i) total = __fadd_rn(total, warp_sum[i]);
    const float mean = __fdiv_rn(total, (float) cols);
    return __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(mean, eps)));
}

__global__ void rms_norm_k(const float* x, const float* w, float* out, long long cols, float eps) {
    own_pdl_trigger();
    own_pdl_wait();
    __shared__ float warp_sum[32];
    const long long r = blockIdx.x;
    const float* xr = x + r * cols;
    float* orow = out + r * cols;
    const float inv = rms_inv_row(xr, cols, eps, warp_sum);
    for (long long c = threadIdx.x; c < cols; c += blockDim.x) {
        float v = __fmul_rn(xr[c], inv);
        if (w != nullptr) v = __fmul_rn(v, w[c]);
        orow[c] = v;
    }
}

__global__ void rms_norm_strided_k(const float* x, const float* w, float* out, long long cols,
                                   long long group_rows, long long src_group_stride, long long dst_group_stride,
                                   float eps) {
    own_pdl_trigger();
    own_pdl_wait();
    __shared__ float warp_sum[32];
    const long long r = blockIdx.x;
    const long long g = r / group_rows;
    const long long local = r - g * group_rows;
    const float* xr = x + g * src_group_stride + local * cols;
    float* orow = out + g * dst_group_stride + local * cols;
    const float inv = rms_inv_row(xr, cols, eps, warp_sum);
    for (long long c = threadIdx.x; c < cols; c += blockDim.x) {
        float v = __fmul_rn(xr[c], inv);
        if (w != nullptr) v = __fmul_rn(v, w[c]);
        orow[c] = v;
    }
}

__global__ void rms_norm_quant_k(const float* x, const float* w, float* out_f32, char* out_q8,
                                 long long cols, size_t act_row, size_t dsz, float eps) {
    own_pdl_trigger();
    own_pdl_wait();
    __shared__ float warp_sum[32];
    const long long r = blockIdx.x;
    const float* xr = x + r * cols;
    float* orow = out_f32 != nullptr ? out_f32 + r * cols : nullptr;
    const float inv = rms_inv_row(xr, cols, eps, warp_sum);
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nwarps = blockDim.x >> 5;
    const long long nb = cols >> 5;
    char* qcol = out_q8 + static_cast<size_t>(r) * act_row;
    for (long long b = warp; b < nb; b += nwarps) {
        const long long c = (b << 5) + lane;
        float v = __fmul_rn(xr[c], inv);
        if (w != nullptr) v = __fmul_rn(v, w[c]);
        if (orow != nullptr) orow[c] = v;
        float amax = fabsf(v);
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 16));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 8));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
        const bool live = amax >= kActFlush;
        const float id = live ? __fdiv_rn(127.0f, amax) : 0.0f;
        float rq = round_half_away_dev(__fmul_rn(v, id));
        rq = fminf(127.0f, fmaxf(-127.0f, rq));
        const int qi = static_cast<int>(rq);
        qcol[(b << 5) + lane] = static_cast<char>(static_cast<int8_t>(qi));
        int sum_q = qi;
        sum_q += __shfl_xor_sync(0xffffffffu, sum_q, 16);
        sum_q += __shfl_xor_sync(0xffffffffu, sum_q, 8);
        sum_q += __shfl_xor_sync(0xffffffffu, sum_q, 4);
        sum_q += __shfl_xor_sync(0xffffffffu, sum_q, 2);
        sum_q += __shfl_xor_sync(0xffffffffu, sum_q, 1);
        if (lane == 0) {
            const float d = live ? __fdiv_rn(amax, 127.0f) : 0.0f;
            reinterpret_cast<float*>(qcol + cols)[b] = d;
            reinterpret_cast<float*>(qcol + cols + dsz)[b] = __fmul_rn(d, static_cast<float>(sum_q));
        }
    }
}


template <int NW, int MAX_B_PER_W>
__global__ void __launch_bounds__(NW * 32)
    rms_norm_quant_reg_k(const float* __restrict__ x, const float* __restrict__ w,
                         float* __restrict__ out_f32, char* __restrict__ out_q8,
                         int cols, size_t rowb, size_t dsz, float eps) {
    own_pdl_trigger();
    own_pdl_wait();
    __shared__ float warp_sum[NW];
    const long long r = blockIdx.x;
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nblk = cols >> 5;
    const float* xr = x + r * cols;
    float* orow = out_f32 ? (out_f32 + r * cols) : nullptr;
    char* dst = out_q8 + (size_t) r * rowb;

    float rv[MAX_B_PER_W];
    float acc = 0.0f;
#pragma unroll
    for (int k = 0; k < MAX_B_PER_W; ++k) {
        const int b = wid + k * NW;
        if (b < nblk) {
            const float v = __ldg(xr + (b << 5) + lane);
            rv[k] = v;
            acc = __fmaf_rn(v, v, acc);
        }
    }
    acc = __fadd_rn(acc, __shfl_xor_sync(0xffffffffu, acc, 16));
    acc = __fadd_rn(acc, __shfl_xor_sync(0xffffffffu, acc, 8));
    acc = __fadd_rn(acc, __shfl_xor_sync(0xffffffffu, acc, 4));
    acc = __fadd_rn(acc, __shfl_xor_sync(0xffffffffu, acc, 2));
    acc = __fadd_rn(acc, __shfl_xor_sync(0xffffffffu, acc, 1));
    if (lane == 0) warp_sum[wid] = acc;
    __syncthreads();

    float total = 0.0f;
#pragma unroll
    for (int i = 0; i < NW; ++i) total = __fadd_rn(total, warp_sum[i]);
    const float inv = __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(__fdiv_rn(total, (float) cols), eps)));

#pragma unroll
    for (int k = 0; k < MAX_B_PER_W; ++k) {
        const int b = wid + k * NW;
        if (b < nblk) {
            const int c = (b << 5) + lane;
            float v = __fmul_rn(rv[k], inv);
            if (w != nullptr) v = __fmul_rn(v, __ldg(w + c));
            if (orow != nullptr) orow[c] = v;

            float amax = fabsf(v);
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
            const bool live = amax >= kActFlush;
            const float id = live ? __fdiv_rn(127.0f, amax) : 0.0f;
            float rf = round_half_away_dev(__fmul_rn(v, id));
            rf = fminf(127.0f, fmaxf(-127.0f, rf));
            const int qi = static_cast<int>(rf);
            int sum_q = qi;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) sum_q += __shfl_xor_sync(0xffffffffu, sum_q, o);
            dst[c] = static_cast<char>(qi);
            if (lane == 0) {
                const float d = live ? __fdiv_rn(amax, 127.0f) : 0.0f;
                reinterpret_cast<float*>(dst + cols)[b] = d;
                reinterpret_cast<float*>(dst + cols + dsz)[b] = __fmul_rn(d, static_cast<float>(sum_q));
            }
        }
    }
}

}  // namespace

bool fused_norm_quant_enabled() noexcept {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_HY4_FLASH_FUSED_NORM_QUANT");
        return v != nullptr && std::atoi(v) != 0;
    }();
    return on;
}

bool fused_launch_enabled() noexcept {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_HY4_FLASH_FUSED_LAUNCH");
        return v != nullptr && std::atoi(v) != 0;
    }();
    return on;
}

void rms_norm_block(const float* x, const float* w, float* out, std::int64_t rows, std::int64_t cols, float eps,
                    void* stream) {
    if (stream == nullptr) throw std::invalid_argument("rms_norm_block: a non-null stream is required");
    if (rows < 0 || cols < 1) throw std::invalid_argument("rms_norm_block: bad shape");
    if (rows == 0) return;
    own_launch_pdl(rms_norm_k, dim3((unsigned) rows), dim3((unsigned) threads_for(cols)), 0,
                   static_cast<cudaStream_t>(stream), x, w, out, (long long) cols, eps);
}

void rms_norm_weighted_wide(float* x, const float* w, std::int64_t rows, std::int64_t cols, float eps, void* stream) {
    rms_norm_block(x, w, x, rows, cols, eps, stream);
}

void rms_norm_quantize_act(const float* x, const float* w, float* out_f32, void* out_q8,
                           std::int64_t rows, std::int64_t cols, float eps, void* stream) {
    if (stream == nullptr || x == nullptr || out_q8 == nullptr)
        throw std::invalid_argument("rms_norm_quantize_act: a non-null stream and buffers are required");
    if (rows < 0 || cols <= 0 || cols % 32 != 0)
        throw std::invalid_argument("rms_norm_quantize_act: cols must be a positive multiple of 32");
    if (rows == 0) return;
    own_launch_pdl(rms_norm_quant_k, dim3((unsigned) rows), dim3((unsigned) threads_for(cols)), 0,
                   static_cast<cudaStream_t>(stream), x, w, out_f32, static_cast<char*>(out_q8),
                   (long long) cols, act_row_size((int) cols), row_dsz((int) cols), eps);
}

void rms_norm_strided(const float* x, const float* w, float* out, std::int64_t rows, std::int64_t cols,
                      std::int64_t group_rows, std::int64_t src_group_stride_elems,
                      std::int64_t dst_group_stride_elems, float eps, void* stream) {
    if (stream == nullptr || x == nullptr || out == nullptr)
        throw std::invalid_argument("rms_norm_strided: a non-null stream and buffers are required");
    if (rows < 0 || cols < 1 || group_rows < 1)
        throw std::invalid_argument("rms_norm_strided: bad shape");
    if (rows == 0) return;
    own_launch_pdl(rms_norm_strided_k, dim3((unsigned) rows), dim3((unsigned) threads_for(cols)), 0,
                   static_cast<cudaStream_t>(stream), x, w, out, (long long) cols,
                   (long long) group_rows, (long long) src_group_stride_elems,
                   (long long) dst_group_stride_elems, eps);
}


void rms_norm_quant_block(const float* x, const float* w, float* out_f32, void* out_q8,
                          std::int64_t rows, std::int64_t cols, float eps, void* stream) {
    if (stream == nullptr || x == nullptr || out_q8 == nullptr)
        throw std::invalid_argument("rms_norm_quant_block: non-null stream, x, and out_q8 required");
    if (rows < 0 || cols < 32 || (cols & 31) != 0)
        throw std::invalid_argument("rms_norm_quant_block: bad shape");
    if (rows == 0) return;
    const auto st = static_cast<cudaStream_t>(stream);
    const size_t rowb = act_row_size(static_cast<int>(cols));
    const size_t dsz = row_dsz(static_cast<int>(cols));
    if (cols <= 2048) {
        rms_norm_quant_reg_k<8, 8><<<(unsigned) rows, 256, 0, st>>>(x, w, out_f32, static_cast<char*>(out_q8), (int) cols, rowb, dsz, eps);
    } else if (cols <= 6144) {
        rms_norm_quant_reg_k<16, 12><<<(unsigned) rows, 512, 0, st>>>(x, w, out_f32, static_cast<char*>(out_q8), (int) cols, rowb, dsz, eps);
    } else {
        if (out_f32 == nullptr) throw std::invalid_argument("rms_norm_quant_block: cols > 6144 requires out_f32");
        rms_norm_block(x, w, out_f32, rows, cols, eps, stream);
        quantize_act(out_f32, out_q8, (int) cols, (int) rows, stream);
    }
}

}  // namespace strata::hy4_flash::own
