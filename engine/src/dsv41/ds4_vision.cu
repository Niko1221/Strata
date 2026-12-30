// Copyright (c) 2026 Peasant Smith and the Project Maya contributors (MIT; https://github.com/mw00/project-maya, v1.1.17).
// Ported into Strata (third_party/project-maya/NOTICE.md, LICENSE); changes are in the git history of this file.
// src/ds4/ds4_vision.cu - DeepSeek-V4.1's vision tower (see ds4_vision.cuh).
//
// One encode, N patches on a gh x gw grid:
//   patchify (the reference's (x / 255 - 0.5) / 0.5, BF16) -> x = patch_embed(patches)               FP32 [N][1024]
//   per block, its weights in slot (b % 2) while block b + 1's copy runs:
//     xn = norm1(x); qkv = rope(wqkv(xn) + bias)                       (rows in pieces of rb_: the FP32 GEMM output)
//     per query piece of qb_ rows, per head: S = Q K^T / 8 (FP32), P = softmax(S) (BF16), O[:, head] = P V;
//       x[piece] += wo(O) + bias
//     xn = norm2(x); per row piece: x += w2(silu(gate) * up), gate | up = w1(xn)
//   xn = norm(x); the 3 x 3 unfold; GELU(w1 + b1); w2 + b2 -> BF16 rows (the aligner's weights stream in pieces too)
#include "ds4_launch.h"   // strata_ds4_launch: <<<>>> on CUDA and HIP, a dispatch on Metal
#include "ds4_vision.cuh"

#include <cublas_v2.h>
#include "ds4_numerics.cuh"
#if defined(STRATA_GPU_METAL)
#include "ds4_vision_metal.h"   // the tower as Metal dispatches (metal/src/engine/ds4_vision_metal.cpp)
#endif
#include <cuda_runtime.h>

#include <algorithm>
#include <cfloat>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <thread>

namespace strata::ds4 {
namespace {

#define VK(call)                                                                      \
    do {                                                                              \
        cudaError_t e_ = (call);                                                      \
        if (e_ != cudaSuccess) {                                                      \
            err = std::string("vision: ") + #call + ": " + cudaGetErrorString(e_);    \
            return false;                                                             \
        }                                                                             \
    } while (0)
#define VB(call)                                                                                      \
    do {                                                                                              \
        cublasStatus_t e_ = (call);                                                                   \
        if (e_ != CUBLAS_STATUS_SUCCESS) {                                                            \
            err = std::string("vision: ") + #call + ": cuBLAS status " + std::to_string((int) e_);   \
            return false;                                                                             \
        }                                                                                             \
    } while (0)

constexpr int kT = 256;                  // threads of the row kernels
constexpr int kSmT = 512, kSmPer = 20;   // softmax: a row of up to 10240 keys in registers
constexpr size_t kWs = 16u << 20;        // cuBLAS workspace

__device__ __forceinline__ float bf(uint16_t b) { return __uint_as_float((uint32_t) b << 16); }
__device__ __forceinline__ uint16_t bfr(float f) { return bf16_rn(f); }
__device__ __forceinline__ uint16_t to16(float f, int fp16) {
#if !defined(STRATA_USE_HIP)
    return fp16 ? __half_as_ushort(__float2half_rn(f)) : bfr(f);
#else
    (void) fp16;
    return bfr(f);
#endif
}

__device__ __forceinline__ float vis_expf(float x) {
#if !defined(STRATA_USE_HIP) && !defined(STRATA_GPU_METAL) && defined(__CUDA_ARCH__)
    return __expf(x);
#else
    return expf(x);
#endif
}

__device__ __forceinline__ float vis_fdivf(float a, float b) {
#if !defined(STRATA_USE_HIP) && !defined(STRATA_GPU_METAL) && defined(__CUDA_ARCH__)
    return __fdividef(a, b);
#else
    return a / b;
#endif
}

__device__ __forceinline__ void vis_sincosf(float x, float* sn, float* cs) {
#if !defined(STRATA_USE_HIP) && !defined(STRATA_GPU_METAL) && defined(__CUDA_ARCH__)
    __sincosf(x, sn, cs);
#else
    sincosf(x, sn, cs);
#endif
}

inline float host_bf16_to_f32(uint16_t b) {
    uint32_t u = (uint32_t) b << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

inline uint16_t host_f32_to_bf16(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t) ((u >> 16) | 0x40u);
    return (uint16_t) ((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

inline uint16_t host_f32_to_f16(float x) {
    uint32_t bits = 0;
    std::memcpy(&bits, &x, 4);
    const uint32_t sign = (bits >> 16) & 0x8000u;
    const uint32_t abs_b = bits & 0x7fffffffu;
    if (abs_b >= 0x7f800000u) {
        const uint32_t mant = (bits & 0x007fffffu) ? (0x0200u | ((bits & 0x007fffffu) >> 13)) : 0u;
        return (uint16_t) (sign | 0x7c00u | mant);
    }
    if (abs_b > 0x477fe000u) return (uint16_t) (sign | 0x7c00u);
    if (abs_b < 0x38800000u) {
        const float scaled = std::fabs(x) * 16777216.0f;
        const uint32_t m = (uint32_t) std::nearbyintf(scaled);
        return (uint16_t) (sign | (m & 0x3ffu));
    }
    const uint32_t rounded = abs_b + 0x00000fffu + ((abs_b >> 13) & 1u);
    return (uint16_t) (sign | (((rounded >> 23) - 112u) << 10) | ((rounded >> 13) & 0x3ffu));
}

// Multi-threaded cleanroom CPU GEMM: y[r][o] = sum_k x[r][k] * bf16(W[o][k])
void cpu_gemm_bf16(const uint16_t* W, int ldw, const float* x, int ldx, float* y, int ldy,
                   int rows, int in, int out, int nthr) {
    auto worker = [&](int t0, int t1) {
        for (int o = t0; o < t1; ++o) {
            const uint16_t* wr = W + (size_t) o * ldw;
            for (int r = 0; r < rows; ++r) {
                const float* xr = x + (size_t) r * ldx;
                float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
                int k = 0;
                for (; k + 4 <= in; k += 4) {
                    s0 += xr[k + 0] * host_bf16_to_f32(wr[k + 0]);
                    s1 += xr[k + 1] * host_bf16_to_f32(wr[k + 1]);
                    s2 += xr[k + 2] * host_bf16_to_f32(wr[k + 2]);
                    s3 += xr[k + 3] * host_bf16_to_f32(wr[k + 3]);
                }
                float sum = (s0 + s1) + (s2 + s3);
                for (; k < in; ++k) sum += xr[k] * host_bf16_to_f32(wr[k]);
                y[(size_t) r * ldy + o] = sum;
            }
        }
    };
    const int nt = std::max(1, std::min(nthr, out));
    if (nt == 1) {
        worker(0, out);
        return;
    }
    std::vector<std::thread> ths;
    ths.reserve((size_t) nt);
    for (int t = 0; t < nt; ++t) {
        const int a = (int) ((int64_t) out * t / nt);
        const int b = (int) ((int64_t) out * (t + 1) / nt);
        ths.emplace_back(worker, a, b);
    }
    for (auto& th : ths) th.join();
}

__device__ float block_reduce(float v, bool is_max) {
    __shared__ float red[32];
    __shared__ float tot;
    for (int o = 16; o > 0; o >>= 1) {
        const float u = __shfl_xor_sync(0xffffffffu, v, o);
        v = is_max ? fmaxf(v, u) : v + u;
    }
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, nw = (blockDim.x + 31) >> 5;
    __syncthreads();   // (an earlier call's readers of red / tot are done)
    if (lane == 0) red[w] = v;
    __syncthreads();
    if (w == 0) {
        v = lane < nw ? red[lane] : (is_max ? -FLT_MAX : 0.0f);
        for (int o = 16; o > 0; o >>= 1) {
            const float u = __shfl_xor_sync(0xffffffffu, v, o);
            v = is_max ? fmaxf(v, u) : v + u;
        }
        if (lane == 0) tot = v;
    }
    __syncthreads();
    return tot;
}

// patch i of the gh x gw grid: its 3 x p x p values, channel-major (the reference's reshape / permute)
__global__ void patchify_kernel(const uint8_t* __restrict__ rgb, int width, int gw, int p, uint16_t* __restrict__ out, int fp16) {
    const int i = blockIdx.x, e = threadIdx.x, pp = p * p;
    if (e >= 3 * pp) return;
    const int c = e / pp, r = e % pp, y = (i / gw) * p + r / p, x = (i % gw) * p + r % p;
    const float u = (float) rgb[((size_t) y * width + x) * 3 + c];
    out[(size_t) i * 3 * pp + e] = to16(fmaf(u, 2.0f / 255.0f, -1.0f), fp16);
}

// x[r] += y[r] (y null: nothing) + bias
__global__ void add_rows_kernel(float* __restrict__ x, const float* __restrict__ y, int ldy,
                                const uint16_t* __restrict__ bias, int dim) {
    const int r = blockIdx.x;
    float* xr = x + (size_t) r * dim;
    const float* yr = y != nullptr ? (y + (size_t) r * ldy) : nullptr;
    if (((dim & 3) == 0) && (yr == nullptr || (ldy & 3) == 0) &&
        (((uintptr_t) xr & 15u) == 0u) && (yr == nullptr || ((uintptr_t) yr & 15u) == 0u) &&
        (bias == nullptr || ((uintptr_t) bias & 7u) == 0u)) {
        const int dim4 = dim >> 2;
        float4* x4 = reinterpret_cast<float4*>(xr);
        const float4* y4 = reinterpret_cast<const float4*>(yr);
        const uint2* b4 = reinterpret_cast<const uint2*>(bias);
        for (int e4 = threadIdx.x; e4 < dim4; e4 += blockDim.x) {
            float4 v = x4[e4];
            if (y4 != nullptr) {
                const float4 yv = y4[e4];
                v.x += yv.x;
                v.y += yv.y;
                v.z += yv.z;
                v.w += yv.w;
            }
            if (b4 != nullptr) {
                const uint2 bv = b4[e4];
                v.x += bf((uint16_t) (bv.x & 0xffffu));
                v.y += bf((uint16_t) (bv.x >> 16));
                v.z += bf((uint16_t) (bv.y & 0xffffu));
                v.w += bf((uint16_t) (bv.y >> 16));
            }
            x4[e4] = v;
        }
        return;
    }
    for (int e = threadIdx.x; e < dim; e += blockDim.x) {
        float v = xr[e];
        if (yr != nullptr) v += yr[e];
        if (bias != nullptr) v += bf(bias[e]);
        xr[e] = v;
    }
}

__global__ void rmsnorm_kernel(const float* __restrict__ x, const uint16_t* __restrict__ w, int dim, float eps,
                               uint16_t* __restrict__ out, int fp16) {
    const int r = blockIdx.x;
    const float* xr = x + (size_t) r * dim;
    uint16_t* orow = out + (size_t) r * dim;
    const bool vec4 = ((dim & 3) == 0) && (((uintptr_t) xr & 15u) == 0u) &&
                      (((uintptr_t) w & 7u) == 0u) && (((uintptr_t) orow & 7u) == 0u);
    float ss = 0.0f;
    if (vec4) {
        const int dim4 = dim >> 2;
        const float4* x4 = reinterpret_cast<const float4*>(xr);
        for (int e4 = threadIdx.x; e4 < dim4; e4 += blockDim.x) {
            const float4 v = x4[e4];
            ss = fmaf(v.x, v.x, ss);
            ss = fmaf(v.y, v.y, ss);
            ss = fmaf(v.z, v.z, ss);
            ss = fmaf(v.w, v.w, ss);
        }
    } else {
        for (int e = threadIdx.x; e < dim; e += blockDim.x) ss += xr[e] * xr[e];
    }
    ss = block_reduce(ss, false);
    const float rs = rsqrtf(vis_fdivf(ss, (float) dim) + eps);
    if (vec4) {
        const int dim4 = dim >> 2;
        const float4* x4 = reinterpret_cast<const float4*>(xr);
        const uint2* w4 = reinterpret_cast<const uint2*>(w);
        uint2* o4 = reinterpret_cast<uint2*>(orow);
        for (int e4 = threadIdx.x; e4 < dim4; e4 += blockDim.x) {
            const float4 v = x4[e4];
            const uint2 wv = w4[e4];
            const uint32_t o0 = to16(bf((uint16_t) (wv.x & 0xffffu)) * (v.x * rs), fp16);
            const uint32_t o1 = to16(bf((uint16_t) (wv.x >> 16)) * (v.y * rs), fp16);
            const uint32_t o2 = to16(bf((uint16_t) (wv.y & 0xffffu)) * (v.z * rs), fp16);
            const uint32_t o3 = to16(bf((uint16_t) (wv.y >> 16)) * (v.w * rs), fp16);
            o4[e4] = make_uint2(o0 | (o1 << 16), o2 | (o3 << 16));
        }
    } else {
        for (int e = threadIdx.x; e < dim; e += blockDim.x) orow[e] = to16(bf(w[e]) * (xr[e] * rs), fp16);
    }
}

// a piece's rows of wqkv's output (+ bias, rounded to BF16/FP16 as the reference's linear) into qkv, q and k rotated: the
// head's first half pairs with its second; frequency j < hd / 4 turns with the patch's row, the rest with its column
__global__ void qkv_rope_kernel(const float* __restrict__ y, const uint16_t* __restrict__ bias, int r0, int gw,
                                const float* __restrict__ inv_freq, int heads, int hd, uint16_t* __restrict__ qkv, int fp16) {
    const int r = blockIdx.x, gr = r0 + r, dim = heads * hd, half = hd / 2, nf = hd / 4;
    const int row = gr / gw, col = gr % gw;
    const float* yr = y + (size_t) r * 3 * dim;
    uint16_t* o = qkv + (size_t) gr * 3 * dim;
    for (int i = threadIdx.x; i < 2 * heads * half; i += blockDim.x) {
        const int base = (i / half) * hd, d = i % half;
        const float x1 = bf(bfr(yr[base + d] + bf(bias[base + d])));
        const float x2 = bf(bfr(yr[base + d + half] + bf(bias[base + d + half])));
        float sn, cs;
        vis_sincosf((float) (d < nf ? row : col) * inv_freq[d % nf], &sn, &cs);
        o[base + d] = to16(x1 * cs - x2 * sn, fp16);
        o[base + d + half] = to16(x2 * cs + x1 * sn, fp16);
    }
    for (int e = 2 * dim + threadIdx.x; e < 3 * dim; e += blockDim.x) o[e] = to16(yr[e] + bf(bias[e]), fp16);
}

__global__ void __launch_bounds__(kSmT) softmax_kernel(const float* __restrict__ s, int n, uint16_t* __restrict__ p, int fp16) {
    const float* sr = s + (size_t) blockIdx.x * n;
    uint16_t* pr = p + (size_t) blockIdx.x * n;
    float v[kSmPer];
    float m = -FLT_MAX;
#pragma unroll
    for (int k = 0; k < kSmPer; ++k) {
        const int e = threadIdx.x + k * kSmT;
        v[k] = e < n ? sr[e] : -FLT_MAX;
        m = fmaxf(m, v[k]);
    }
    m = block_reduce(m, true);
    float sum = 0.0f;
#pragma unroll
    for (int k = 0; k < kSmPer; ++k) {
        const int e = threadIdx.x + k * kSmT;
        v[k] = e < n ? vis_expf(v[k] - m) : 0.0f;
        sum += v[k];
    }
    const float inv = vis_fdivf(1.0f, block_reduce(sum, false));
#pragma unroll
    for (int k = 0; k < kSmPer; ++k) {
        const int e = threadIdx.x + k * kSmT;
        if (e < n) pr[e] = to16(v[k] * inv, fp16);
    }
}

// mid = silu(gate) * up, gate | up the halves of w1's row (BF16 steps, as the reference's)
__global__ void silu_mul_kernel(const float* __restrict__ y, int inter, uint16_t* __restrict__ mid, int fp16) {
    const int r = blockIdx.y, e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= inter) return;
    const float gt = bf(bfr(y[(size_t) r * 2 * inter + e])), up = bf(bfr(y[(size_t) r * 2 * inter + inter + e]));
    mid[(size_t) r * inter + e] = to16(bf(bfr(vis_fdivf(gt, 1.0f + vis_expf(-gt)))) * up, fp16);
}

// the aligner's input: block (bi, bj) of the m x m patches as one row, value c * m * m + kh * m + kw (F.unfold's
// order), zero past the grid
__global__ void unfold_kernel(const uint16_t* __restrict__ xn, int gh, int gw, int m, int dim, int lw,
                              uint16_t* __restrict__ un) {
    const int l = blockIdx.x, bi = l / lw, bj = l % lw, mm = m * m;
    for (int f = threadIdx.x; f < dim * mm; f += blockDim.x) {
        const int c = f / mm, k = f % mm, y = bi * m + k / m, x = bj * m + k % m;
        un[(size_t) l * dim * mm + f] = y < gh && x < gw ? xn[((size_t) y * gw + x) * dim + c] : (uint16_t) 0;
    }
}

// out = act(bf16(y + bias)): GELU (erf) or none
__global__ void bias_act_kernel(const float* __restrict__ y, const uint16_t* __restrict__ bias, int n, int gelu,
                                uint16_t* __restrict__ out, int fp16) {
    const int r = blockIdx.y, e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= n) return;
    float v = bf(bfr(y[(size_t) r * n + e] + bf(bias[e])));
    if (gelu) v = 0.5f * v * (1.0f + erff(v * 0.70710678118654752f));
    out[(size_t) r * n + e] = to16(v, fp16);
}

int cdiv(int a, int b) { return (a + b - 1) / b; }

__global__ void bf16_strided_to_f32_kernel(const uint16_t* __restrict__ src, int lds,
                                           float* __restrict__ dst, int ldd, int rows, int cols) {
    const size_t total = (size_t) rows * (size_t) cols;
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < total;
         i += (size_t) gridDim.x * blockDim.x) {
        const int r = (int) (i / (size_t) cols);
        const int c = (int) (i - (size_t) r * (size_t) cols);
        dst[(size_t) r * ldd + c] = bf(src[(size_t) r * lds + c]);
    }
}

__global__ void f32_to_bf16_strided_kernel(const float* __restrict__ src, int lds,
                                           uint16_t* __restrict__ dst, int ldd, int rows, int cols) {
    const size_t total = (size_t) rows * (size_t) cols;
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < total;
         i += (size_t) gridDim.x * blockDim.x) {
        const int r = (int) (i / (size_t) cols);
        const int c = (int) (i - (size_t) r * (size_t) cols);
        dst[(size_t) r * ldd + c] = bfr(src[(size_t) r * lds + c]);
    }
}

unsigned grid_for_elems(size_t n) {
    return (unsigned) std::max<size_t>(1, std::min<size_t>(4096, (n + kT - 1) / kT));
}

// y[r][o] = alpha * sum_k x[r][k] W[o][k] (row-major W [out][in] with row stride ldw, x [rows][ldx], y [rows][ldy])
bool gemm(cublasHandle_t h, const uint16_t* W, int ldw, const uint16_t* x, int ldx, void* y, cudaDataType yt, int ldy,
          int rows, int in, int out, float alpha, bool use_fp16, bool use_fp32, float* f32_w, float* f32_x,
          cudaStream_t s, std::string& err) {
    const float beta = 0.0f;
    if (use_fp32) {
        strata_ds4_launch(bf16_strided_to_f32_kernel, grid_for_elems((size_t) out * (size_t) in), kT, 0, s,
                          W, ldw, f32_w, in, out, in);
        strata_ds4_launch(bf16_strided_to_f32_kernel, grid_for_elems((size_t) rows * (size_t) in), kT, 0, s,
                          x, ldx, f32_x, in, rows, in);
        VB(cublasSgemm(h, CUBLAS_OP_T, CUBLAS_OP_N, out, rows, in, &alpha, f32_w, in, f32_x, in, &beta,
                       (float*) y, ldy));
        return true;
    }
    const cudaDataType dt = use_fp16 ? CUDA_R_16F : CUDA_R_16BF;
    const cublasGemmAlgo_t algo = use_fp16 ? CUBLAS_GEMM_DEFAULT_TENSOR_OP : CUBLAS_GEMM_DEFAULT;
    VB(cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, out, rows, in, &alpha, W, dt, ldw, x, dt, ldx, &beta,
                    y, yt, ldy, CUBLAS_COMPUTE_32F, algo));
    return true;
}

}  // namespace

template <class T>
bool VisionTower::dalloc(T*& p, size_t n, std::string& err) {
    void* v = nullptr;
    const size_t b = (n * sizeof(T) + 255) / 256 * 256;
    if (arena_ != nullptr) {   // lent room: handed out in order, never cudaFree'd
        if (arena_used_ + b > arena_cap_) {
            err = "vision: the lent room is " + std::to_string(arena_cap_ >> 20) + " MiB, the tower needs more";
            return false;
        }
        p = (T*) (arena_ + arena_used_);
        arena_used_ += b;
        dev_bytes_ += b;
        return true;
    }
    if (cudaMalloc(&v, b) != cudaSuccess) {
        err = "vision: cudaMalloc " + std::to_string(b >> 20) + " MiB on CUDA" + std::to_string(at_) + " failed";
        return false;
    }
    dallocs_.push_back(v);
    dev_bytes_ += b;
    p = (T*) v;
    return true;
}

VisionTower::~VisionTower() { release(); }

// The device side back to the driver (the host side stays): the work buffers, the small weights, the two slots, cuBLAS, the
// streams and events.  Also what a failed acquire leaves.
void VisionTower::free_device() {
    if (at_ < 0) return;
    int cur = 0;
    cudaGetDevice(&cur);
    cudaSetDevice(at_);
    for (int i = 0; i < 2; ++i) {
        if (copied_[i]) cudaEventDestroy((cudaEvent_t) copied_[i]);
        if (used_[i]) cudaEventDestroy((cudaEvent_t) used_[i]);
        copied_[i] = used_[i] = nullptr;
    }
    if (blas_) cublasDestroy((cublasHandle_t) blas_);
    if (st_) cudaStreamDestroy((cudaStream_t) st_);
    if (cs_) cudaStreamDestroy((cudaStream_t) cs_);
    if (lent_) cudaDeviceSynchronize();   // (the loan's memory is the experts' again once this returns)
    for (void* p : dallocs_) cudaFree(p);
    cudaSetDevice(cur);
    blas_ = st_ = cs_ = nullptr;
    dallocs_.clear();
    if (lent_) {
        arena_ = nullptr;
        arena_cap_ = arena_used_ = 0;
        lent_ = false;
        if (give_back_) give_back_();
    }
    pe_w_ = pe_b_ = norm_ = al1_b_ = al2_b_ = nullptr;
    for (auto* v : {&n1_, &n2_, &bqkv_, &bo_})
        for (uint16_t*& q : *v) q = nullptr;
    rgb_ = nullptr;
    patch_ = xn_ = qkv_ = o_ = mid_ = p_ = un_ = a16_ = outb_ = nullptr;
    x_ = y_ = s_ = inv_freq_ = nullptr;
    f32_w_ = f32_x_ = nullptr;
    f32_w_cap_ = f32_x_cap_ = 0;
    slot_[0] = slot_[1] = nullptr;
    ws_ = nullptr;
    ready_ = false;
}

void VisionTower::release_device() {
    if (lazy_ && ready_) free_device();
}

void VisionTower::release() {
    if (cpu_mode_) {
        host_cpu_.clear();
        host_cpu_.shrink_to_fit();
        small_host_.clear();
        small_host_.shrink_to_fit();
        smalls_.clear();
        n1_off_.clear();
        n2_off_.clear();
        bqkv_off_.clear();
        bo_off_.clear();
        cpu_mode_ = false;
        use_fp16_ = false;
        use_fp32_ = false;
        lazy_ = false;
        dev_ = at_ = -1;
        dev_bytes_ = 0;
        return;
    }
    if (at_ < 0) return;
    free_device();
    int cur = 0;
    cudaGetDevice(&cur);
    cudaSetDevice(at_);
    if (host_) cudaFreeHost(host_);
    cudaSetDevice(cur);
    host_ = nullptr;
    small_host_.clear();
    small_host_.shrink_to_fit();
    smalls_.clear();
    n1_.clear();
    n2_.clear();
    bqkv_.clear();
    bo_.clear();
    lazy_ = false;
    use_fp16_ = false;
    use_fp32_ = false;
    dev_ = at_ = -1;
    dev_bytes_ = 0;
}

bool VisionTower::load(const VisionGeo& g, int device, const Reader& read, std::string& err, int64_t lazy_reserve_mib,
                       bool cpu_mode) {
    g_ = g;
    cpu_mode_ = cpu_mode;
    use_fp16_ = false;
    use_fp32_ = false;
    const int D = g.dim, I = g.inter, P = g.patch, M = g.merge, hd = g.heads > 0 ? g.dim / g.heads : 0;
    if (g.layers <= 0 || hd * g.heads != D || hd % 4 != 0 || P <= 0 || M <= 0 || g.max_tokens < 5) {
        err = "vision: geometry not covered";
        return false;
    }
    // the largest aligner grid within max_tokens (n_h * (n_w + 1) + 2): the work buffers' size
    int cells = 0;
    for (int h = 1; h <= g.max_tokens - 2; ++h) {
        const int w = (g.max_tokens - 2) / h - 1;
        if (w >= 1) cells = std::max(cells, h * w);
    }
    cells_ = cells;
    max_n_ = cells * M * M;
    if (max_n_ > kSmT * kSmPer) {
        err = "vision: " + std::to_string(max_n_) + " patches are more than the attention covers";
        return false;
    }
    if (!cpu_mode_) {
        cudaSetDevice(device);
        at_ = device;
#if !defined(STRATA_USE_HIP) && !defined(STRATA_GPU_METAL)
        int cc_major = 0;
        if (cudaDeviceGetAttribute(&cc_major, cudaDevAttrComputeCapabilityMajor, device) == cudaSuccess &&
            cc_major > 0 && cc_major < 8) {
            if (cc_major < 7) {
                // Pascal (sm_60/61/62): no Tensor Cores and 1:64 FP16 rate; use native FP32 cublasSgemm.
                use_fp32_ = true;
            } else {
                // Volta (sm_70) / Turing (sm_75): cuBLAS BF16 GEMM is unavailable; use native FP16 Tensor Cores.
                use_fp16_ = true;
            }
        }
#endif
    } else {
        at_ = -1;
    }
    dev_bytes_ = 0;
    // the checkpoint's tensors, checked before anything is read
    struct Want {
        std::string name;
        std::vector<int64_t> shape;
    };
    std::vector<Want> want = {{"vision.patch_embed.proj.weight", {D, 3 * P * P}},
                              {"vision.patch_embed.proj.bias", {D}},
                              {"vision.norm.weight", {D}},
                              {"aligner.w1.weight", {g.out, (int64_t) D * M * M}},
                              {"aligner.w1.bias", {g.out}},
                              {"aligner.w2.weight", {g.out, g.out}},
                              {"aligner.w2.bias", {g.out}}};
    for (int l = 0; l < g.layers; ++l) {
        const std::string B = "vision.blocks." + std::to_string(l) + ".";
        want.push_back({B + "norm1.weight", {D}});
        want.push_back({B + "norm2.weight", {D}});
        want.push_back({B + "attn.wqkv.weight", {3 * D, D}});
        want.push_back({B + "attn.wqkv.bias", {3 * D}});
        want.push_back({B + "attn.wo.weight", {D, D}});
        want.push_back({B + "attn.wo.bias", {D}});
        want.push_back({B + "mlp.w1.weight", {2 * I, D}});
        want.push_back({B + "mlp.w2.weight", {D, I}});
    }
    for (const Want& w : want) {
        std::vector<int64_t> s;
        if (!read(w.name, s, nullptr)) {
            err = "vision: " + w.name + " is not in the checkpoint";
            return false;
        }
        if (s != w.shape) {
            err = "vision: " + w.name + " has another shape than the config's";
            return false;
        }
    }
    // the streamed weights, pinned (or plain host vector in CPU mode -> 0 VRAM)
    block_n_ = (size_t) 3 * D * D + (size_t) D * D + (size_t) 2 * I * D + (size_t) D * I;
    al1_off_ = block_n_ * g.layers;
    al2_off_ = al1_off_ + (size_t) g.out * D * M * M;
    const size_t host_n = al2_off_ + (size_t) g.out * g.out;
    uint16_t* wbuf = nullptr;
    if (cpu_mode_) {
        host_cpu_.resize(host_n);
        wbuf = host_cpu_.data();
    } else {
        if (cudaHostAlloc((void**) &host_, host_n * 2, cudaHostAllocDefault) != cudaSuccess) {
            host_ = nullptr;
            err = "vision: pinning " + std::to_string((host_n * 2) >> 20) + " MiB of host memory failed";
            return false;
        }
        wbuf = host_;
    }
    std::vector<int64_t> s;
    for (int l = 0; l < g.layers; ++l) {
        const std::string B = "vision.blocks." + std::to_string(l) + ".";
        uint16_t* b = wbuf + (size_t) l * block_n_;
        if (!read(B + "attn.wqkv.weight", s, b) || !read(B + "attn.wo.weight", s, b + (size_t) 3 * D * D) ||
            !read(B + "mlp.w1.weight", s, b + (size_t) 4 * D * D) ||
            !read(B + "mlp.w2.weight", s, b + (size_t) 4 * D * D + (size_t) 2 * I * D)) {
            err = "vision: block " + std::to_string(l) + ": read failed";
            return false;
        }
    }
    if (!read("aligner.w1.weight", s, wbuf + al1_off_) || !read("aligner.w2.weight", s, wbuf + al2_off_)) {
        err = "vision: the aligner: read failed";
        return false;
    }
    // the small ones: into host memory now, onto the device by acquire
    n1_.assign(g.layers, nullptr);
    n2_.assign(g.layers, nullptr);
    bqkv_.assign(g.layers, nullptr);
    bo_.assign(g.layers, nullptr);
    n1_off_.assign(g.layers, 0);
    n2_off_.assign(g.layers, 0);
    bqkv_off_.assign(g.layers, 0);
    bo_off_.assign(g.layers, 0);
    smalls_.clear();
    small_host_.clear();
    auto stage = [&](const std::string& name, size_t n, uint16_t** slot, size_t* off_out) -> bool {
        const size_t off = small_host_.size();
        small_host_.resize(off + n);
        std::vector<int64_t> sh;
        if (!read(name, sh, small_host_.data() + off)) {
            err = "vision: " + name + ": read failed";
            return false;
        }
        if (off_out) *off_out = off;
        smalls_.push_back({slot, off, n});
        return true;
    };
    bool ok = stage("vision.patch_embed.proj.weight", (size_t) D * 3 * P * P, &pe_w_, &pe_w_off_) &&
              stage("vision.patch_embed.proj.bias", D, &pe_b_, &pe_b_off_) &&
              stage("vision.norm.weight", D, &norm_, &norm_off_) &&
              stage("aligner.w1.bias", g.out, &al1_b_, &al1_b_off_) &&
              stage("aligner.w2.bias", g.out, &al2_b_, &al2_b_off_);
    for (int l = 0; l < g.layers && ok; ++l) {
        const std::string B = "vision.blocks." + std::to_string(l) + ".";
        ok = stage(B + "norm1.weight", D, &n1_[l], &n1_off_[l]) &&
             stage(B + "norm2.weight", D, &n2_[l], &n2_off_[l]) &&
             stage(B + "attn.wqkv.bias", 3 * D, &bqkv_[l], &bqkv_off_[l]) &&
             stage(B + "attn.wo.bias", D, &bo_[l], &bo_off_[l]);
    }
    if (!ok) return false;
    if (cpu_mode_) {
        dev_ = -1;
        lazy_ = false;
        dev_bytes_ = 0;
        need_bytes_ = 0;
        return true;
    }
    if (use_fp16_) {
        // Convert GEMM weight matrices (host_ and patch_embed.proj.weight) from BF16 to FP16 on host.
        // Norms and biases stay BF16 (decoded via bf() in our own CUDA kernels).
        for (size_t i = 0; i < host_n; ++i) host_[i] = host_f32_to_f16(host_bf16_to_f32(host_[i]));
        const size_t pew_n = (size_t) D * 3 * P * P;
        for (size_t i = 0; i < pew_n; ++i)
            small_host_[pe_w_off_ + i] = host_f32_to_f16(host_bf16_to_f32(small_host_[pe_w_off_ + i]));
    }
    // Analytical device-memory footprint of acquire() so lazy towers reserve 0 MiB at startup (ALL GPUs 6..96 GB).
    auto estimate_need_bytes = [&]() -> size_t {
        const int L = cells_, hd = D / g.heads;
        const int rb_e = 2048;
        const int qb_e = std::max(16, (int) ((48u << 20) / ((size_t) max_n_ * 4)) / 16 * 16);
        const size_t slot_e = std::max(block_n_, (size_t) 1 << 22);
        const size_t y_n = (size_t) rb_e * std::max({3 * D, 2 * I, D});
        const size_t qkv_n = std::max({(size_t) max_n_ * 3 * D,
                                       (size_t) max_n_ * 3 * P * P + ((size_t) max_n_ * 3 * P * P + 1) / 2,
                                       (size_t) L * D * M * M + (size_t) 2 * L * g.out});
        auto a256 = [](size_t b) { return (b + 255u) & ~(size_t) 255u; };
        size_t tot = a256(small_host_.size() * 2) + a256((size_t) (hd / 4) * 4);
        tot += a256((size_t) max_n_ * D * sizeof(float));
        tot += a256((size_t) max_n_ * D * sizeof(uint16_t));
        tot += a256(qkv_n * sizeof(uint16_t));
        tot += a256(y_n * sizeof(float));
        tot += a256((size_t) max_n_ * D * sizeof(uint16_t));
        tot += a256((size_t) rb_e * I * sizeof(uint16_t));
        tot += a256((size_t) qb_e * max_n_ * sizeof(float));
        tot += a256((size_t) qb_e * max_n_ * sizeof(uint16_t));
        tot += 2 * a256(slot_e * sizeof(uint16_t));
        tot += a256(kWs);
        if (use_fp32_) {
            const size_t fw = std::max({(size_t) 3 * D * D, (size_t) 2 * I * D, (size_t) D * 3 * P * P, slot_e});
            const size_t fx = std::max({(size_t) max_n_ * 3 * P * P, (size_t) rb_e * std::max(D, I),
                                        (size_t) L * D * M * M, (size_t) L * g.out, (size_t) qb_e * max_n_});
            tot += a256(fw * sizeof(float)) + a256(fx * sizeof(float));
        }
        return tot + (4ull << 20);  // alignment slack across small tensors
    };
    if (lazy_reserve_mib >= 0) {
        // Universal ALL-GPU elastic lazy mode: 0 MiB VRAM at startup; acquire() or expert-tail lend runs on demand.
        dev_ = device;
        lazy_ = true;
        need_bytes_ = estimate_need_bytes();
        dev_bytes_ = need_bytes_;
        return true;
    }
    // Non-lazy (UMA or explicit --vision-resident): acquire once up front.
    if (!acquire(err)) return false;
    dev_ = device;
    lazy_ = false;
    need_bytes_ = dev_bytes_;
    return true;
}

bool VisionTower::acquire(std::string& err) {
    if (ready_) return true;
    const VisionGeo& g = g_;
    const int D = g.dim, I = g.inter, P = g.patch, M = g.merge, hd = D / g.heads;
    cudaSetDevice(at_);
    dev_bytes_ = 0;
    auto fail = [&]() {
        free_device();
        (void) cudaGetLastError();   // (a failed cudaMalloc leaves its error to be read by the next cudaGetLastError: not this tower's next encode)
        return false;
    };
    for (const Small& sm : smalls_) {
        if (!dalloc(*sm.slot, sm.n, err)) return fail();
        const cudaError_t e = cudaMemcpy(*sm.slot, small_host_.data() + sm.off, sm.n * 2, cudaMemcpyHostToDevice);
        if (e != cudaSuccess) {
            err = std::string("vision: cudaMemcpy: ") + cudaGetErrorString(e);
            return fail();
        }
    }
    {   // the rotary's frequencies: theta ^ -(2i / (hd / 2)), hd / 4 of them
        const int nf = hd / 4;
        std::vector<float> f(nf);
        for (int i = 0; i < nf; ++i) f[i] = 1.0f / std::pow(g.theta, (float) (2 * i) / (float) (hd / 2));
        if (!dalloc(inv_freq_, nf, err)) return fail();
        const cudaError_t e = cudaMemcpy(inv_freq_, f.data(), nf * 4, cudaMemcpyHostToDevice);
        if (e != cudaSuccess) {
            err = std::string("vision: cudaMemcpy: ") + cudaGetErrorString(e);
            return fail();
        }
    }
    // the work buffers: the patch grid's rows whole (the residual, its norm, q / k / v), the GEMM outputs a piece of
    // rows at a time, the attention's scores a piece of queries at a time (~48 MB)
    const int L = cells_;
    rb_ = 2048;
    qb_ = std::max(16, (int) ((48u << 20) / ((size_t) max_n_ * 4)) / 16 * 16);
    slot_n_ = std::max(block_n_, (size_t) 1 << 22);
    const size_t y_n = (size_t) rb_ * std::max({3 * D, 2 * I, D});
    const size_t qkv_n = std::max({(size_t) max_n_ * 3 * D,
                                   (size_t) max_n_ * 3 * P * P + ((size_t) max_n_ * 3 * P * P + 1) / 2,   // patches, pixels
                                   (size_t) L * D * M * M + (size_t) 2 * L * g.out});                      // the aligner's
    if ((size_t) L * g.out > y_n || (size_t) max_n_ * D > y_n) {
        err = "vision: work buffer sizes";
        return fail();
    }
    const bool ok = dalloc(x_, (size_t) max_n_ * D, err) && dalloc(xn_, (size_t) max_n_ * D, err) && dalloc(qkv_, qkv_n, err) &&
                    dalloc(y_, y_n, err) && dalloc(o_, (size_t) max_n_ * D, err) && dalloc(mid_, (size_t) rb_ * I, err) &&
                    dalloc(s_, (size_t) qb_ * max_n_, err) && dalloc(p_, (size_t) qb_ * max_n_, err) &&
                    dalloc(slot_[0], slot_n_, err) && dalloc(slot_[1], slot_n_, err) && dalloc(ws_, kWs, err);
    if (!ok) return fail();
    if (use_fp32_) {
        f32_w_cap_ = std::max({(size_t) 3 * D * D, (size_t) 2 * I * D, (size_t) D * 3 * P * P, slot_n_});
        f32_x_cap_ = std::max({(size_t) max_n_ * 3 * P * P, (size_t) rb_ * std::max(D, I),
                               (size_t) L * D * M * M, (size_t) L * g.out, (size_t) qb_ * max_n_});
        if (!dalloc(f32_w_, f32_w_cap_, err) || !dalloc(f32_x_, f32_x_cap_, err)) return fail();
    }
    patch_ = qkv_;   // (before block 0's qkv)
    rgb_ = (uint8_t*) (qkv_ + (size_t) max_n_ * 3 * P * P);
    un_ = qkv_;      // (after the last block's attention)
    a16_ = un_ + (size_t) L * D * M * M;
    outb_ = a16_ + (size_t) L * g.out;
    auto bad = [&](cudaError_t e, const char* what) {
        if (e == cudaSuccess) return false;
        err = std::string("vision: ") + what + ": " + cudaGetErrorString(e);
        return true;
    };
    cublasHandle_t h = nullptr;
    if (cublasCreate(&h) != CUBLAS_STATUS_SUCCESS) {
        err = "vision: cublasCreate failed";
        return fail();
    }
    blas_ = h;
    cudaStream_t st = nullptr, cs = nullptr;
    if (bad(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking), "cudaStreamCreate")) return fail();
    st_ = st;
    if (bad(cudaStreamCreateWithFlags(&cs, cudaStreamNonBlocking), "cudaStreamCreate")) return fail();
    cs_ = cs;
    if (cublasSetStream(h, st) != CUBLAS_STATUS_SUCCESS || cublasSetWorkspace(h, ws_, kWs) != CUBLAS_STATUS_SUCCESS) {
        err = "vision: cuBLAS setup failed";
        return fail();
    }
    for (int i = 0; i < 2; ++i) {
        cudaEvent_t a = nullptr, b = nullptr;
        if (bad(cudaEventCreateWithFlags(&a, cudaEventDisableTiming), "cudaEventCreate")) return fail();
        copied_[i] = a;
        if (bad(cudaEventCreateWithFlags(&b, cudaEventDisableTiming), "cudaEventCreate")) return fail();
        used_[i] = b;
    }
    ready_ = true;
    return true;
}

bool VisionTower::encode_cpu(const uint8_t* rgb, int width, int height, std::vector<uint16_t>& rows, int& n_h, int& n_w,
                             std::string& err) {
    if (host_cpu_.empty()) {
        err = "vision: CPU tower not loaded";
        return false;
    }
    const VisionGeo& g = g_;
    const int D = g.dim, I = g.inter, P = g.patch, M = g.merge, hd = D / g.heads, H3 = 3 * D;
    if (width <= 0 || height <= 0 || width % P != 0 || height % P != 0) {
        err = "vision: an image of " + std::to_string(width) + " x " + std::to_string(height) +
              " pixels (both sides must be multiples of " + std::to_string(P) + ")";
        return false;
    }
    const int gh = height / P, gw = width / P, N = gh * gw;
    n_h = cdiv(gh, M);
    n_w = cdiv(gw, M);
    const int L = n_h * n_w;
    if (N > max_n_ || n_h * (n_w + 1) + 2 > g.max_tokens) {
        err = "vision: an image of " + std::to_string(width) + " x " + std::to_string(height) + " pixels is more than " +
              std::to_string(g.max_tokens) + " image tokens";
        return false;
    }
    const int nthr = (int) std::min<unsigned>(16u, std::max<unsigned>(1u, std::thread::hardware_concurrency()));
    const int nf = hd / 4;
    std::vector<float> inv_freq((size_t) nf);
    for (int i = 0; i < nf; ++i) inv_freq[(size_t) i] = 1.0f / std::pow(g.theta, (float) (2 * i) / (float) (hd / 2));

    auto rmsnorm = [&](const std::vector<float>& x, const uint16_t* w, std::vector<float>& out) {
        out.resize((size_t) N * D);
        for (int r = 0; r < N; ++r) {
            const float* xr = x.data() + (size_t) r * D;
            float* orow = out.data() + (size_t) r * D;
            float ss = 0.0f;
            for (int e = 0; e < D; ++e) ss += xr[e] * xr[e];
            const float rs = 1.0f / std::sqrt(ss / (float) D + g.eps);
            for (int e = 0; e < D; ++e) orow[e] = host_bf16_to_f32(host_f32_to_bf16(host_bf16_to_f32(w[e]) * (xr[e] * rs)));
        }
    };

    // Patchify + patch_embed
    const int pp = P * P, pdim = 3 * pp;
    std::vector<float> patches((size_t) N * pdim);
    for (int i = 0; i < N; ++i) {
        const int py = (i / gw) * P, px = (i % gw) * P;
        for (int e = 0; e < pdim; ++e) {
            const int c = e / pp, r = e % pp;
            const float u = (float) rgb[((size_t) (py + r / P) * width + (px + r % P)) * 3 + c];
            patches[(size_t) i * pdim + e] = host_bf16_to_f32(host_f32_to_bf16((u / 255.0f - 0.5f) / 0.5f));
        }
    }
    std::vector<float> x((size_t) N * D), xn((size_t) N * D), qkv((size_t) N * H3), o((size_t) N * D);
    std::vector<float> y((size_t) N * std::max({H3, 2 * I, D})), mid((size_t) N * I);
    cpu_gemm_bf16(small_host_.data() + pe_w_off_, pdim, patches.data(), pdim, x.data(), D, N, pdim, D, nthr);
    const uint16_t* pe_b = small_host_.data() + pe_b_off_;
    for (int r = 0; r < N; ++r)
        for (int e = 0; e < D; ++e) x[(size_t) r * D + e] += host_bf16_to_f32(pe_b[e]);

    const float scale = 1.0f / std::sqrt((float) hd);
    for (int l = 0; l < g.layers; ++l) {
        const uint16_t* wqkv = host_cpu_.data() + (size_t) l * block_n_;
        const uint16_t* wo = wqkv + (size_t) H3 * D;
        const uint16_t* w1 = wo + (size_t) D * D;
        const uint16_t* w2 = w1 + (size_t) 2 * I * D;
        const uint16_t* n1 = small_host_.data() + n1_off_[l];
        const uint16_t* n2 = small_host_.data() + n2_off_[l];
        const uint16_t* bqkv = small_host_.data() + bqkv_off_[l];
        const uint16_t* bo = small_host_.data() + bo_off_[l];

        rmsnorm(x, n1, xn);
        cpu_gemm_bf16(wqkv, D, xn.data(), D, y.data(), H3, N, D, H3, nthr);
        // 2D RoPE on Q, K + bias on Q, K, V
        const int half = hd / 2;
        for (int r = 0; r < N; ++r) {
            const int row = r / gw, col = r % gw;
            const float* yr = y.data() + (size_t) r * H3;
            float* qo = qkv.data() + (size_t) r * H3;
            for (int i = 0; i < 2 * g.heads * half; ++i) {
                const int base = (i / half) * hd, d = i % half;
                const float x1 = host_bf16_to_f32(host_f32_to_bf16(yr[base + d] + host_bf16_to_f32(bqkv[base + d])));
                const float x2 = host_bf16_to_f32(host_f32_to_bf16(yr[base + d + half] + host_bf16_to_f32(bqkv[base + d + half])));
                const float ang = (float) (d < nf ? row : col) * inv_freq[(size_t) (d % nf)];
                const float sn = std::sin(ang), cs = std::cos(ang);
                qo[base + d] = host_bf16_to_f32(host_f32_to_bf16(x1 * cs - x2 * sn));
                qo[base + d + half] = host_bf16_to_f32(host_f32_to_bf16(x2 * cs + x1 * sn));
            }
            for (int e = 2 * D; e < H3; ++e) qo[e] = host_bf16_to_f32(host_f32_to_bf16(yr[e] + host_bf16_to_f32(bqkv[e])));
        }
        // Multi-head bidirectional attention across threads (one head or slice per thread)
        auto attn_worker = [&](int h0, int h1) {
            std::vector<float> scores((size_t) N);
            for (int hh = h0; hh < h1; ++hh) {
                for (int q = 0; q < N; ++q) {
                    const float* qp = qkv.data() + (size_t) q * H3 + hh * hd;
                    float mx = -FLT_MAX;
                    for (int k = 0; k < N; ++k) {
                        const float* kp = qkv.data() + (size_t) k * H3 + D + hh * hd;
                        float dot = 0.0f;
                        for (int d = 0; d < hd; ++d) dot += qp[d] * kp[d];
                        dot *= scale;
                        scores[(size_t) k] = dot;
                        if (dot > mx) mx = dot;
                    }
                    float sum = 0.0f;
                    for (int k = 0; k < N; ++k) {
                        scores[(size_t) k] = std::exp(scores[(size_t) k] - mx);
                        sum += scores[(size_t) k];
                    }
                    const float inv = 1.0f / sum;
                    for (int k = 0; k < N; ++k) scores[(size_t) k] = host_bf16_to_f32(host_f32_to_bf16(scores[(size_t) k] * inv));
                    float* op = o.data() + (size_t) q * D + hh * hd;
                    for (int d = 0; d < hd; ++d) op[d] = 0.0f;
                    for (int k = 0; k < N; ++k) {
                        const float p = scores[(size_t) k];
                        const float* vp = qkv.data() + (size_t) k * H3 + 2 * D + hh * hd;
                        for (int d = 0; d < hd; ++d) op[d] += p * vp[d];
                    }
                    for (int d = 0; d < hd; ++d) op[d] = host_bf16_to_f32(host_f32_to_bf16(op[d]));
                }
            }
        };
        {
            const int nt = std::min(nthr, g.heads);
            std::vector<std::thread> ths;
            for (int t = 0; t < nt; ++t)
                ths.emplace_back(attn_worker, g.heads * t / nt, g.heads * (t + 1) / nt);
            for (auto& th : ths) th.join();
        }
        cpu_gemm_bf16(wo, D, o.data(), D, y.data(), D, N, D, D, nthr);
        for (int r = 0; r < N; ++r)
            for (int e = 0; e < D; ++e) x[(size_t) r * D + e] += y[(size_t) r * D + e] + host_bf16_to_f32(bo[e]);

        rmsnorm(x, n2, xn);
        cpu_gemm_bf16(w1, D, xn.data(), D, y.data(), 2 * I, N, D, 2 * I, nthr);
        for (int r = 0; r < N; ++r) {
            const float* yr = y.data() + (size_t) r * 2 * I;
            float* mr = mid.data() + (size_t) r * I;
            for (int e = 0; e < I; ++e) {
                const float gt = host_bf16_to_f32(host_f32_to_bf16(yr[e]));
                const float up = host_bf16_to_f32(host_f32_to_bf16(yr[I + e]));
                const float sg = host_bf16_to_f32(host_f32_to_bf16(gt / (1.0f + std::exp(-gt))));
                mr[e] = host_bf16_to_f32(host_f32_to_bf16(sg * up));
            }
        }
        cpu_gemm_bf16(w2, I, mid.data(), I, y.data(), D, N, I, D, nthr);
        for (int r = 0; r < N; ++r)
            for (int e = 0; e < D; ++e) x[(size_t) r * D + e] += y[(size_t) r * D + e];
    }

    rmsnorm(x, small_host_.data() + norm_off_, xn);
    const int mm = M * M, in1 = D * mm;
    std::vector<float> un((size_t) L * in1, 0.0f);
    for (int l = 0; l < L; ++l) {
        const int bi = l / n_w, bj = l % n_w;
        for (int f = 0; f < in1; ++f) {
            const int c = f / mm, k = f % mm, yy = bi * M + k / M, xx = bj * M + k % M;
            if (yy < gh && xx < gw) un[(size_t) l * in1 + f] = xn[((size_t) yy * gw + xx) * D + c];
        }
    }
    std::vector<float> a1((size_t) L * g.out), a2((size_t) L * g.out);
    cpu_gemm_bf16(host_cpu_.data() + al1_off_, in1, un.data(), in1, a1.data(), g.out, L, in1, g.out, nthr);
    const uint16_t* al1_b = small_host_.data() + al1_b_off_;
    for (int r = 0; r < L; ++r)
        for (int e = 0; e < g.out; ++e) {
            float v = host_bf16_to_f32(host_f32_to_bf16(a1[(size_t) r * g.out + e] + host_bf16_to_f32(al1_b[e])));
            v = 0.5f * v * (1.0f + std::erff(v * 0.70710678118654752f));
            a1[(size_t) r * g.out + e] = host_bf16_to_f32(host_f32_to_bf16(v));
        }
    cpu_gemm_bf16(host_cpu_.data() + al2_off_, g.out, a1.data(), g.out, a2.data(), g.out, L, g.out, g.out, nthr);
    const uint16_t* al2_b = small_host_.data() + al2_b_off_;
    rows.resize((size_t) L * g.out);
    for (int r = 0; r < L; ++r)
        for (int e = 0; e < g.out; ++e) {
            const float v = host_bf16_to_f32(host_f32_to_bf16(a2[(size_t) r * g.out + e] + host_bf16_to_f32(al2_b[e])));
            rows[(size_t) r * g.out + e] = host_f32_to_bf16(v);
        }
    return true;
}

bool VisionTower::encode(const uint8_t* rgb, int width, int height, std::vector<uint16_t>& rows, int& n_h, int& n_w,
                         std::string& err) {
    if (cpu_mode_) return encode_cpu(rgb, width, height, rows, n_h, n_w, err);
    if (dev_ < 0) {
        err = "vision: not loaded";
        return false;
    }
    // a lazy tower takes its graphics memory now (or borrows expert-tail VRAM via lend_); if neither fits,
    // falls back cleanly to multi-threaded CPU vision (70% CPU cap) instead of failing the request.
    for (int tries = 0; !ready_; ++tries) {
        if (acquire(err)) break;
        if (lend_ && !lent_) {   // no free graphics memory: the experts' slots lend the room for this picture turn
            std::string e2;
            uint8_t* base = nullptr;
            const size_t cap = need_bytes_ + 4096;
            if (lend_(cap, base, e2)) {
                arena_ = base;
                arena_cap_ = cap;
                arena_used_ = 0;
                lent_ = true;
                std::string e3;
                if (acquire(e3)) break;   // (a failed acquire hands the loan back through free_device)
                err = e3;
                if (lent_) {
                    arena_ = nullptr;
                    lent_ = false;
                    if (give_back_) give_back_();
                }
            } else {
                err += " (lending the experts' slots: " + e2 + ")";
            }
        }
        if (tries >= 2) {
            // Automatic CPU fallback when free VRAM + lendable tail < ViT_min (never OOMs on tight 6 GB cards)
            if (host_ != nullptr) {
                std::fprintf(stderr, "ds4: GPU vision could not acquire %.0f MiB (%s); falling back to CPU vision\n",
                             (double) need_bytes_ / 1048576.0, err.c_str());
                const size_t host_n = al2_off_ + (size_t) g_.out * (size_t) g_.out;
                if (host_cpu_.empty()) {
                    host_cpu_.resize(host_n);
                    if (use_fp16_) {
                        auto f16_to_bf16 = [](uint16_t h) -> uint16_t {
                            const uint32_t sign = ((uint32_t) (h & 0x8000u)) << 16;
                            const uint32_t exp = (h >> 10) & 0x1Fu;
                            const uint32_t man = h & 0x3FFu;
                            float f = 0.0f;
                            if (exp == 0) {
                                f = std::ldexp((float) man, -24) * (sign ? -1.0f : 1.0f);
                            } else if (exp == 31) {
                                const uint32_t u = sign | 0x7F800000u | (man << 13);
                                std::memcpy(&f, &u, 4);
                            } else {
                                const uint32_t u = sign | ((exp + 112u) << 23) | (man << 13);
                                std::memcpy(&f, &u, 4);
                            }
                            return host_f32_to_bf16(f);
                        };
                        for (size_t i = 0; i < host_n; ++i) host_cpu_[i] = f16_to_bf16(host_[i]);
                    } else {
                        std::memcpy(host_cpu_.data(), host_, host_n * sizeof(uint16_t));
                    }
                }
                std::string cerr;
                if (encode_cpu(rgb, width, height, rows, n_h, n_w, cerr)) {
                    err.clear();
                    return true;
                }
                err = cerr;
                return false;
            }
            err = "vision: no graphics memory free for the picture tower (it takes " + std::to_string(need_bytes_ >> 20) +
                  " MiB for a picture turn: " + err + "); --vision-resident keeps it on the card";
            return false;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(150));
    }
    const VisionGeo& g = g_;
    const int D = g.dim, I = g.inter, P = g.patch, M = g.merge, hd = D / g.heads, H3 = 3 * D;
    if (width <= 0 || height <= 0 || width % P != 0 || height % P != 0) {
        err = "vision: an image of " + std::to_string(width) + " x " + std::to_string(height) +
              " pixels (both sides must be multiples of " + std::to_string(P) + ")";
        return false;
    }
    const int gh = height / P, gw = width / P, N = gh * gw;
    n_h = cdiv(gh, M);
    n_w = cdiv(gw, M);
    const int L = n_h * n_w;
    if (N > max_n_ || n_h * (n_w + 1) + 2 > g.max_tokens) {
        err = "vision: an image of " + std::to_string(width) + " x " + std::to_string(height) + " pixels is more than " +
              std::to_string(g.max_tokens) + " image tokens";
        return false;
    }
    cudaSetDevice(dev_);
    cublasHandle_t h = (cublasHandle_t) blas_;
    cudaStream_t s = (cudaStream_t) st_, cs = (cudaStream_t) cs_;
#if defined(STRATA_GPU_METAL)
    {   // Metal: the whole tower as dispatches of msl/ds4_vision.metal; the weights are read in place from the pinned block
        uint16_t* wdev = nullptr;
        VK(cudaHostGetDevicePointer(&wdev, (void*) host_, 0));
        auto A = [](const void* p) { return (uint64_t) (uintptr_t) p; };
        strata::ds4::vismetal::Args a;
        a.width = width, a.height = height, a.gh = gh, a.gw = gw, a.n = N, a.l = L, a.nw = n_w;
        a.dim = D, a.inter = I, a.patch = P, a.merge = M, a.heads = g.heads, a.hd = hd, a.layers = g.layers, a.out = g.out;
        a.rb = rb_, a.qb = (int) std::max<size_t>(1, std::min<size_t>((size_t) N, (size_t) qb_ * max_n_ / (size_t) N));
        a.eps = g.eps, a.scale = 1.0f / std::sqrt((float) hd);
        a.rgb = A(rgb_), a.patches = A(patch_), a.x = A(x_), a.xn = A(xn_), a.qkv = A(qkv_), a.y = A(y_), a.o = A(o_), a.mid = A(mid_);
        a.s = A(s_), a.p = A(p_), a.un = A(un_), a.a16 = A(a16_), a.outb = A(outb_), a.inv_freq = A(inv_freq_);
        a.weights = A(wdev), a.block_n = block_n_, a.al1_off = al1_off_, a.al2_off = al2_off_;
        a.pe_w = A(pe_w_), a.pe_b = A(pe_b_), a.norm = A(norm_), a.al1_b = A(al1_b_), a.al2_b = A(al2_b_);
        for (int l = 0; l < g.layers; ++l) {
            a.n1.push_back(A(n1_[l])), a.n2.push_back(A(n2_[l])), a.bqkv.push_back(A(bqkv_[l])), a.bo.push_back(A(bo_[l]));
        }
        VK(cudaMemcpy(rgb_, rgb, (size_t) N * 3 * P * P, cudaMemcpyHostToDevice));
        if (!strata::ds4::vismetal::encode(a, err)) return false;
        rows.resize((size_t) L * g.out);
        VK(cudaMemcpy(rows.data(), outb_, rows.size() * 2, cudaMemcpyDeviceToHost));
        return true;
    }
#endif
    // the weights in the order the encode takes them: the blocks, then the aligner's in pieces of a slot
    std::vector<Piece> pcs;
    for (int l = 0; l < g.layers; ++l) pcs.push_back({host_ + (size_t) l * block_n_, block_n_});
    const int in1 = D * M * M, r1 = (int) std::min<size_t>(g.out, slot_n_ / in1), r2 = (int) std::min<size_t>(g.out, slot_n_ / g.out);
    for (int o0 = 0; o0 < g.out; o0 += r1)
        pcs.push_back({host_ + al1_off_ + (size_t) o0 * in1, (size_t) std::min(r1, g.out - o0) * in1});
    for (int o0 = 0; o0 < g.out; o0 += r2)
        pcs.push_back({host_ + al2_off_ + (size_t) o0 * g.out, (size_t) std::min(r2, g.out - o0) * g.out});
    auto fetch = [&](size_t i) -> bool {
        const int k = (int) (i % 2);
        VK(cudaStreamWaitEvent(cs, (cudaEvent_t) used_[k], 0));
        VK(cudaMemcpyAsync(slot_[k], pcs[i].host, pcs[i].n * 2, cudaMemcpyHostToDevice, cs));
        VK(cudaEventRecord((cudaEvent_t) copied_[k], cs));
        return true;
    };
    size_t pi = 0;   // the piece being used
    auto take = [&]() -> const uint16_t* {   // the next piece's slot, once its copy is in (the one after it started)
        const int k = (int) (pi % 2);
        if (pi + 1 < pcs.size() && !fetch(pi + 1)) return nullptr;
        if (cudaStreamWaitEvent(s, (cudaEvent_t) copied_[k], 0) != cudaSuccess) {
            err = "vision: waiting for a weight copy failed";
            return nullptr;
        }
        return slot_[k];
    };
    auto done = [&]() {   // the piece's work is queued: its slot is free once that ran
        cudaEventRecord((cudaEvent_t) used_[pi % 2], s);
        ++pi;
    };
    if (!fetch(0)) return false;

    // the patches
    const int fp16 = use_fp16_ ? 1 : 0;
    const cudaDataType dt16 = use_fp16_ ? CUDA_R_16F : CUDA_R_16BF;
    const cublasGemmAlgo_t algo16 = use_fp16_ ? CUBLAS_GEMM_DEFAULT_TENSOR_OP : CUBLAS_GEMM_DEFAULT;
    VK(cudaMemcpyAsync(rgb_, rgb, (size_t) N * 3 * P * P, cudaMemcpyHostToDevice, s));
    strata_ds4_launch(patchify_kernel, N, 3 * P * P, 0, s, rgb_, width, gw, P, patch_, fp16);
    if (!gemm(h, pe_w_, 3 * P * P, patch_, 3 * P * P, x_, CUDA_R_32F, D, N, 3 * P * P, D, 1.0f, use_fp16_, use_fp32_,
              f32_w_, f32_x_, s, err)) return false;
    strata_ds4_launch(add_rows_kernel, N, kT, 0, s, x_, nullptr, 0, pe_b_, D);

    const float scale = 1.0f / std::sqrt((float) hd);
    const int qb = (int) std::max<size_t>(1, std::min<size_t>((size_t) N, (size_t) qb_ * max_n_ / (size_t) N));
    for (int l = 0; l < g.layers; ++l) {
        const uint16_t* wqkv = take();
        if (wqkv == nullptr) return false;
        const uint16_t *wo = wqkv + (size_t) H3 * D, *w1 = wo + (size_t) D * D, *w2 = w1 + (size_t) 2 * I * D;
        strata_ds4_launch(rmsnorm_kernel, N, kT, 0, s, x_, n1_[l], D, g.eps, xn_, fp16);
        for (int r0 = 0; r0 < N; r0 += rb_) {
            const int nr = std::min(rb_, N - r0);
            if (!gemm(h, wqkv, D, xn_ + (size_t) r0 * D, D, y_, CUDA_R_32F, H3, nr, D, H3, 1.0f, use_fp16_, use_fp32_,
                      f32_w_, f32_x_, s, err)) return false;
            strata_ds4_launch(qkv_rope_kernel, nr, kT, 0, s, y_, bqkv_[l], r0, gw, inv_freq_, g.heads, hd, qkv_, fp16);
        }
        for (int q0 = 0; q0 < N; q0 += qb) {
            const int nq = std::min(qb, N - q0);
            const float one = 1.0f, zero = 0.0f;
            for (int hh = 0; hh < g.heads; ++hh) {
                if (use_fp32_) {
                    // Pascal (sm_61): FP32 cublasSgemm attention (no FP16/BF16 Tensor Cores)
                    strata_ds4_launch(bf16_strided_to_f32_kernel, grid_for_elems((size_t) N * (size_t) hd), kT, 0, s,
                                      qkv_ + D + hh * hd, H3, f32_w_, hd, N, hd);
                    strata_ds4_launch(bf16_strided_to_f32_kernel, grid_for_elems((size_t) nq * (size_t) hd), kT, 0, s,
                                      qkv_ + (size_t) q0 * H3 + hh * hd, H3, f32_x_, hd, nq, hd);
                    VB(cublasSgemm(h, CUBLAS_OP_T, CUBLAS_OP_N, N, nq, hd, &scale, f32_w_, hd, f32_x_, hd, &zero, s_, N));
                    strata_ds4_launch(softmax_kernel, nq, kSmT, 0, s, s_, N, p_, 0);
                    strata_ds4_launch(bf16_strided_to_f32_kernel, grid_for_elems((size_t) N * (size_t) hd), kT, 0, s,
                                      qkv_ + 2 * D + hh * hd, H3, f32_w_, hd, N, hd);
                    strata_ds4_launch(bf16_strided_to_f32_kernel, grid_for_elems((size_t) nq * (size_t) N), kT, 0, s,
                                      p_, N, f32_x_, N, nq, N);
                    VB(cublasSgemm(h, CUBLAS_OP_N, CUBLAS_OP_N, hd, nq, N, &one, f32_w_, hd, f32_x_, N, &zero, y_, hd));
                    strata_ds4_launch(f32_to_bf16_strided_kernel, grid_for_elems((size_t) nq * (size_t) hd), kT, 0, s,
                                      y_, hd, o_ + hh * hd, D, nq, hd);
                } else {
                    // S^T (keys x queries, column-major) = K Q^T: row-major S [query][key]
                    VB(cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, N, nq, hd, &scale, qkv_ + D + hh * hd, dt16, H3,
                                    qkv_ + (size_t) q0 * H3 + hh * hd, dt16, H3, &zero, s_, CUDA_R_32F, N,
                                    CUBLAS_COMPUTE_32F, algo16));
                    strata_ds4_launch(softmax_kernel, nq, kSmT, 0, s, s_, N, p_, fp16);
                    // O^T (hd x queries) = V^T P^T: row-major O [query][head's hd] at column hh * hd
                    VB(cublasGemmEx(h, CUBLAS_OP_N, CUBLAS_OP_N, hd, nq, N, &one, qkv_ + 2 * D + hh * hd, dt16, H3,
                                    p_, dt16, N, &zero, o_ + hh * hd, dt16, D, CUBLAS_COMPUTE_32F,
                                    algo16));
                }
            }
            if (!gemm(h, wo, D, o_, D, y_, CUDA_R_32F, D, nq, D, D, 1.0f, use_fp16_, use_fp32_,
                      f32_w_, f32_x_, s, err)) return false;
            strata_ds4_launch(add_rows_kernel, nq, kT, 0, s, x_ + (size_t) q0 * D, y_, D, bo_[l], D);
        }
        strata_ds4_launch(rmsnorm_kernel, N, kT, 0, s, x_, n2_[l], D, g.eps, xn_, fp16);
        for (int r0 = 0; r0 < N; r0 += rb_) {
            const int nr = std::min(rb_, N - r0);
            if (!gemm(h, w1, D, xn_ + (size_t) r0 * D, D, y_, CUDA_R_32F, 2 * I, nr, D, 2 * I, 1.0f, use_fp16_, use_fp32_,
                      f32_w_, f32_x_, s, err)) return false;
            strata_ds4_launch(silu_mul_kernel, dim3(cdiv(I, kT), nr), kT, 0, s, y_, I, mid_, fp16);
            if (!gemm(h, w2, I, mid_, I, y_, CUDA_R_32F, D, nr, I, D, 1.0f, use_fp16_, use_fp32_,
                      f32_w_, f32_x_, s, err)) return false;
            strata_ds4_launch(add_rows_kernel, nr, kT, 0, s, x_ + (size_t) r0 * D, y_, D, nullptr, D);
        }
        done();
    }
    strata_ds4_launch(rmsnorm_kernel, N, kT, 0, s, x_, norm_, D, g.eps, xn_, fp16);

    // the aligner
    strata_ds4_launch(unfold_kernel, L, kT, 0, s, xn_, gh, gw, M, D, n_w, un_);
    for (int o0 = 0; o0 < g.out; o0 += r1) {
        const uint16_t* w = take();
        if (w == nullptr) return false;
        if (!gemm(h, w, in1, un_, in1, y_ + o0, CUDA_R_32F, g.out, L, in1, std::min(r1, g.out - o0), 1.0f, use_fp16_,
                  use_fp32_, f32_w_, f32_x_, s, err))
            return false;
        done();
    }
    strata_ds4_launch(bias_act_kernel, dim3(cdiv(g.out, kT), L), kT, 0, s, y_, al1_b_, g.out, 1, a16_, fp16);
    for (int o0 = 0; o0 < g.out; o0 += r2) {
        const uint16_t* w = take();
        if (w == nullptr) return false;
        if (!gemm(h, w, g.out, a16_, g.out, y_ + o0, CUDA_R_32F, g.out, L, g.out, std::min(r2, g.out - o0), 1.0f, use_fp16_,
                  use_fp32_, f32_w_, f32_x_, s, err))
            return false;
        done();
    }
    // Final output outb_ is ALWAYS BF16 (as consumed by ds4_model.cu).
    strata_ds4_launch(bias_act_kernel, dim3(cdiv(g.out, kT), L), kT, 0, s, y_, al2_b_, g.out, 0, outb_, 0);
    rows.resize((size_t) L * g.out);
    VK(cudaMemcpyAsync(rows.data(), outb_, rows.size() * 2, cudaMemcpyDeviceToHost, s));
    VK(cudaStreamSynchronize(s));
    VK(cudaGetLastError());
    return true;
}

}  // namespace strata::ds4
