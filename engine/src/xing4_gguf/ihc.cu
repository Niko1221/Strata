#include "strata/xing4_gguf/ihc.hpp"

#include "strata/xing4_gguf/own.hpp"
#include "strata/xing4_gguf/own_decode.hpp"
#include "strata/kernels/pdl.hpp"

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <stdexcept>
#include <string>

#if defined(__HIP_PLATFORM_AMD__) || defined(STRATA_USE_HIP)
#include <hip/hip_runtime.h>
#else
#include <cuda_runtime.h>
#endif

namespace strata::xing4_0 {
namespace {

using strata::kernels::launch_pdl;
using strata::kernels::pdl_trigger;
using strata::kernels::pdl_wait;
using xing4_0::MatCtx;
using xing4_0::MatIn;
using xing4_0::kSiteMixes;
using xing4_0::mat_apply;
using xing4_0::mat_staged;

constexpr int kBlock = 256;
constexpr int kMaxHc = 16;

void launched(const char* where) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string(where) + ": " + cudaGetErrorString(e));
}

unsigned grid_for(long long n) {
    const long long g = (n + kBlock - 1) / kBlock;
    return (unsigned) (g < 1 ? 1 : (g > 65535 ? 65535 : g));
}

/// No epsilon: Xing4's pre and post gates are the bare sigmoid, with post's reference magnitude fixed at 2.
__global__ void gates(const float* __restrict__ mixes, const float* __restrict__ scale,
                      const float* __restrict__ base, int hc, int n_tok, int n_out,
                      float* __restrict__ pre, float* __restrict__ post) {
    const int i = (int) (blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= hc * n_tok) return;
    const int ih = i % hc, t = i / hc;
    const float* col = mixes + (long long) t * n_out;
    const float p = col[ih] * scale[0] + base[ih];
    pre[i] = 1.0f / (1.0f + expf(-p));
    if (post != nullptr) {
        const float q = col[hc + ih] * scale[1] + base[hc + ih];
        post[i] = 2.0f / (1.0f + expf(-q));
    }
}

/// One thread per token: hc is tiny (4 in the shipped model), and this makes the row/column order explicit.
/// The local array is capped at the same hc the rest of the file accepts; a larger file is refused below.
__global__ void hc_comb_sinkhorn_kernel(const float* __restrict__ mixes, const float* __restrict__ scale,
                         const float* __restrict__ base, int hc, int n_tok, int n_out, int iters, float eps,
                         float clamp_min, float clamp_max, float* __restrict__ comb) {
    const int t = (int) (blockIdx.x * blockDim.x + threadIdx.x);
    if (t >= n_tok) return;
    float c[kMaxHc * kMaxHc];
    const float* logits = mixes + (long long) t * n_out + 2 * hc;
    for (int k = 0; k < hc; ++k) {
        float top = -INFINITY;
        for (int j = 0; j < hc; ++j) {
            const int at = k * hc + j;
            float v = logits[at] * scale[2] + base[2 * hc + at];
            v = v < clamp_min ? clamp_min : (v > clamp_max ? clamp_max : v);
            c[at] = v;
            top = v > top ? v : top;
        }
        for (int j = 0; j < hc; ++j) c[k * hc + j] = expf(c[k * hc + j] - top);
    }
    for (int it = 0; it < iters; ++it) {
        for (int k = 0; k < hc; ++k) {
            float sum = 0.0f;
            for (int j = 0; j < hc; ++j) sum += c[k * hc + j];
            const float den = sum + eps;
            for (int j = 0; j < hc; ++j) c[k * hc + j] /= den;
        }
        for (int j = 0; j < hc; ++j) {
            float sum = 0.0f;
            for (int k = 0; k < hc; ++k) sum += c[k * hc + j];
            const float den = sum + eps;
            for (int k = 0; k < hc; ++k) c[k * hc + j] /= den;
        }
    }
    float* out = comb + (long long) t * hc * hc;
    for (int i = 0, n = hc * hc; i < n; ++i) out[i] = c[i];
}

/// Same one-thread-per-token Sinkhorn as above, but with hc fixed at compile time so the 16 comb cells stay in
/// registers instead of the generic kernel's 1 KiB local array.  Every loop is fully unrolled in the reference's
/// exact order (row max, expf, row-normalise, column-normalise), so the arithmetic is unchanged.
template <int HC>
__global__ void hc_comb_sinkhorn_small_kernel(const float* __restrict__ mixes, const float* __restrict__ scale,
                                              const float* __restrict__ base, int n_tok, int n_out, int iters,
                                              float eps, float clamp_min, float clamp_max,
                                              float* __restrict__ comb) {
    const int t = (int) (blockIdx.x * blockDim.x + threadIdx.x);
    if (t >= n_tok) return;
    float c[HC * HC];
    const float* logits = mixes + (long long) t * n_out + 2 * HC;
#pragma unroll
    for (int k = 0; k < HC; ++k) {
        float top = -INFINITY;
#pragma unroll
        for (int j = 0; j < HC; ++j) {
            const int at = k * HC + j;
            float v = logits[at] * scale[2] + base[2 * HC + at];
            v = v < clamp_min ? clamp_min : (v > clamp_max ? clamp_max : v);
            c[at] = v;
            top = v > top ? v : top;
        }
#pragma unroll
        for (int j = 0; j < HC; ++j) c[k * HC + j] = expf(c[k * HC + j] - top);
    }
    for (int it = 0; it < iters; ++it) {
#pragma unroll
        for (int k = 0; k < HC; ++k) {
            float sum = 0.0f;
#pragma unroll
            for (int j = 0; j < HC; ++j) sum += c[k * HC + j];
            const float den = sum + eps;
#pragma unroll
            for (int j = 0; j < HC; ++j) c[k * HC + j] /= den;
        }
#pragma unroll
        for (int j = 0; j < HC; ++j) {
            float sum = 0.0f;
#pragma unroll
            for (int k = 0; k < HC; ++k) sum += c[k * HC + j];
            const float den = sum + eps;
#pragma unroll
            for (int k = 0; k < HC; ++k) c[k * HC + j] /= den;
        }
    }
    float* out = comb + (long long) t * HC * HC;
#pragma unroll
    for (int i = 0; i < HC * HC; ++i) out[i] = c[i];
}

/// One warp per token for the shipped hc=4 shape.  Every lane keeps one of the 16 cells; row and column sums are
/// still accumulated in the reference's j/k order, so this is a parallelisation of the same arithmetic rather than
/// a changed Sinkhorn.  The one-thread kernel stays for every other hc.
template <int HC>
__global__ void hc_comb_sinkhorn_warp_kernel(const float* __restrict__ mixes, const float* __restrict__ scale,
                                             const float* __restrict__ base, int n_tok, int n_out, int iters,
                                             float eps, float clamp_min, float clamp_max,
                                             float* __restrict__ comb) {
    constexpr unsigned mask = 0xffffffffu;
    const int lane = threadIdx.x & 31;
    const int t = (int) ((blockIdx.x * blockDim.x + threadIdx.x) >> 5);
    if (t >= n_tok) return;
    const int at = lane & (HC * HC - 1);
    const int k = at / HC, j = at % HC;
    const float* logits = mixes + (long long) t * n_out + 2 * HC;
    float top = -INFINITY;
    for (int jj = 0; jj < HC; ++jj) {
        float v = logits[k * HC + jj] * scale[2] + base[2 * HC + k * HC + jj];
        v = v < clamp_min ? clamp_min : (v > clamp_max ? clamp_max : v);
        top = v > top ? v : top;
    }
    float v = logits[at] * scale[2] + base[2 * HC + at];
    v = v < clamp_min ? clamp_min : (v > clamp_max ? clamp_max : v);
    float c = expf(v - top);
    for (int it = 0; it < iters; ++it) {
        float sum = 0.0f;
#pragma unroll
        for (int jj = 0; jj < HC; ++jj) sum += __shfl_sync(mask, c, k * HC + jj);
        c = c / (sum + eps);
        sum = 0.0f;
#pragma unroll
        for (int kk = 0; kk < HC; ++kk) sum += __shfl_sync(mask, c, kk * HC + j);
        c = c / (sum + eps);
    }
    if (lane < HC * HC) comb[(long long) t * HC * HC + at] = c;
}

bool warp_sinkhorn_on() {
    static const bool v = [] {
        const char* e = std::getenv("STRATA_XING4_SINKHORN_WARP");
        return e == nullptr || *e != '0';
    }();
    return v;
}

bool small_sinkhorn_on() {
    static const bool v = [] {
        const char* e = std::getenv("STRATA_XING4_SINKHORN_SMALL");
        return e == nullptr || *e != '0';
    }();
    return v;
}

__global__ void reduce_streams(const float* __restrict__ x, const float* __restrict__ pre, int hidden, int hc,
                              int n_tok, float* __restrict__ reduced) {
    const long long n = (long long) hidden * n_tok;
    for (long long i = blockIdx.x * (long long) blockDim.x + threadIdx.x; i < n;
         i += (long long) gridDim.x * blockDim.x) {
        const int d = (int) (i % hidden);
        const long long t = i / hidden;
        const float* xr = x + t * (long long) hidden * hc + d;
        const float* pr = pre + t * hc;
        float acc = 0.0f;
        for (int k = 0; k < hc; ++k) acc += xr[(long long) k * hidden] * pr[k];
        reduced[i] = acc;
    }
}

__global__ void post_streams(const float* y_, const float* residual_, const float* post_, const float* comb_,
                             int hidden, int hc, int n_tok, float* out_) {
    const float* STRATA_PDL_RESTRICT y = y_;
    const float* STRATA_PDL_RESTRICT residual = residual_;
    const float* STRATA_PDL_RESTRICT post = post_;
    const float* STRATA_PDL_RESTRICT comb = comb_;
    float* STRATA_PDL_RESTRICT out = out_;
    pdl_trigger();
    pdl_wait();
    const long long n = (long long) hidden * hc * n_tok;
    for (long long i = blockIdx.x * (long long) blockDim.x + threadIdx.x; i < n;
         i += (long long) gridDim.x * blockDim.x) {
        const int d = (int) (i % hidden);
        const long long rest = i / hidden;
        const int k = (int) (rest % hc);
        const long long t = rest / hc;
        const float* rr = residual + t * (long long) hidden * hc + d;
        const float* cr = comb + t * (long long) hc * hc + k * hc;
        float acc = post[t * hc + k] * y[t * hidden + d];
        for (int j = 0; j < hc; ++j) acc += cr[j] * rr[(long long) j * hidden];
        out[i] = acc;
    }
}

}  // namespace

std::size_t hc_scratch_bytes(int hc_width, int n_tok) {
    if (hc_width <= 0 || n_tok <= 0) return 0;
    const std::size_t norm = (std::size_t) hc_width * (std::size_t) n_tok * sizeof(float);
    return norm + xing4_0::own::act_size(hc_width, n_tok);
}

void hc_flat_rms(const float* x, float* out, int hc_width, int n_tok, float eps, void* stream) {
    if (x == nullptr || out == nullptr || hc_width <= 0 || n_tok <= 0 || stream == nullptr)
        throw std::invalid_argument("xing4 hc_flat_rms: a stream, positive extents and non-null buffers");
    xing4_0::own::rms_norm_block(x, nullptr, out, n_tok, hc_width, eps, stream);
}

void hc_gates(const float* mixes, const float* scale, const float* base, int hc, int n_tok, int n_out,
              float* pre, float* post, void* stream) {
    if (mixes == nullptr || scale == nullptr || base == nullptr || pre == nullptr || post == nullptr ||
        hc <= 0 || hc > kMaxHc || n_tok <= 0 || n_out != 2 * hc + hc * hc || stream == nullptr)
        throw std::invalid_argument(
            "xing4 hc_gates: a stream, 1 <= hc <= 16, n_out == 2*hc + hc*hc and non-null buffers");
    const long long n = (long long) hc * n_tok;
    gates<<<grid_for(n), kBlock, 0, static_cast<cudaStream_t>(stream)>>>(mixes, scale, base, hc, n_tok, n_out,
                                                                        pre, post);
    launched("xing4 hc_gates");
}

void hc_comb_sinkhorn(const float* mixes, const float* scale, const float* base, int hc, int n_tok, int n_out,
                      int iters, float eps, float clamp_min, float clamp_max, float* comb, void* stream) {
    if (mixes == nullptr || scale == nullptr || base == nullptr || comb == nullptr || hc <= 0 || hc > kMaxHc ||
        n_tok <= 0 || n_out != 2 * hc + hc * hc || iters < 0 || stream == nullptr)
        throw std::invalid_argument(
            "xing4 hc_comb_sinkhorn: a stream, 1 <= hc <= 16, n_out == 2*hc + hc*hc and non-null buffers");
    if (hc == 4 && warp_sinkhorn_on()) {
        const unsigned blocks = (unsigned) ((n_tok + 7) / 8);
        hc_comb_sinkhorn_warp_kernel<4><<<blocks, kBlock, 0, static_cast<cudaStream_t>(stream)>>>(
            mixes, scale, base, n_tok, n_out, iters, eps, clamp_min, clamp_max, comb);
    } else if (hc == 4 && small_sinkhorn_on()) {
        hc_comb_sinkhorn_small_kernel<4><<<grid_for(n_tok), kBlock, 0, static_cast<cudaStream_t>(stream)>>>(
            mixes, scale, base, n_tok, n_out, iters, eps, clamp_min, clamp_max, comb);
    } else {
        hc_comb_sinkhorn_kernel<<<grid_for(n_tok), kBlock, 0, static_cast<cudaStream_t>(stream)>>>(
            mixes, scale, base, hc, n_tok, n_out, iters, eps, clamp_min, clamp_max, comb);
    }
    launched("xing4 hc_comb_sinkhorn");
}

void hc_reduce(const float* x, const float* pre, int hidden, int hc, int n_tok, float* reduced, void* stream) {
    if (x == nullptr || pre == nullptr || reduced == nullptr || hidden <= 0 || hc <= 0 || n_tok <= 0 ||
        stream == nullptr)
        throw std::invalid_argument("xing4 hc_reduce: a stream, positive extents and non-null buffers");
    reduce_streams<<<grid_for((long long) hidden * n_tok), kBlock, 0, static_cast<cudaStream_t>(stream)>>>(
        x, pre, hidden, hc, n_tok, reduced);
    launched("xing4 hc_reduce");
}

void hc_post_streams(const float* post, const float* comb, const float* y, const float* residual, int hc,
                     int hidden, int n_tok, float* out, void* stream) {
    if (post == nullptr || comb == nullptr || y == nullptr || residual == nullptr || out == nullptr || hc <= 0 ||
        hidden <= 0 || n_tok <= 0 || stream == nullptr)
        throw std::invalid_argument("xing4 hc_post_streams: a stream, positive extents and non-null buffers");
    launch_pdl(post_streams, grid_for((long long) hidden * hc * n_tok), kBlock, 0,
               static_cast<cudaStream_t>(stream), y, residual, post, comb, hidden, hc, n_tok, out);
    launched("xing4 hc_post_streams");
}

void hc_pre_streams(const float* x, const void* fn, int fn_type, const float* scale, const float* base, int hidden,
                    int hc, int n_tok, int n_out, float rms_eps, int sinkhorn_iters, float sink_eps,
                    float clamp_min, float clamp_max, void* scratch, float* mixes, float* pre, float* post,
                    float* comb, float* reduced, void* stream, MatCtx* mc) {
    if (x == nullptr || fn == nullptr || scale == nullptr || base == nullptr || scratch == nullptr ||
        mixes == nullptr || pre == nullptr || post == nullptr || comb == nullptr || reduced == nullptr ||
        hidden <= 0 || hc <= 0 || hc > kMaxHc || n_tok <= 0 || n_out != 2 * hc + hc * hc ||
        sinkhorn_iters < 0 || stream == nullptr)
        throw std::invalid_argument(
            "xing4 hc_pre_streams: a stream, 1 <= hc <= 16, n_out == 2*hc + hc*hc and non-null buffers");
    const int hc_width = hidden * hc;
    float* norm = static_cast<float*>(scratch);
    void* q8 = static_cast<void*>(norm + (std::size_t) hc_width * n_tok);

    hc_flat_rms(x, norm, hc_width, n_tok, rms_eps, stream);
    xing4_0::own::quantize_act(norm, q8, hc_width, n_tok, stream);
    const MatIn flat = mat_staged(mc, norm, q8, hc_width, n_tok, stream, kSiteMixes);
    mat_apply(flat, fn_type, fn, mixes, hc_width, n_out, n_tok, stream, kSiteMixes);

    hc_gates(mixes, scale, base, hc, n_tok, n_out, pre, post, stream);
    hc_comb_sinkhorn(mixes, scale, base, hc, n_tok, n_out, sinkhorn_iters, sink_eps, clamp_min, clamp_max, comb,
                     stream);
    // The collapsed row reads the ORIGINAL residual, not its normalised image.
    hc_reduce(x, pre, hidden, hc, n_tok, reduced, stream);
}

}  // namespace strata::xing4_0
