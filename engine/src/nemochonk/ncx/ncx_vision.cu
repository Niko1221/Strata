// ncx_vision.cu - GPU path of the Pixtral vision encoder + the NcxVision front end (see ncx_vision.hpp).
// S8_K matrices stay in VRAM in the pack's own encoding (262 B per 256 weights) and are decoded with the inverse
// FWHT128 (launch_decode_bf16 / launch_decode_f32 of ncx_kernels) into one scratch right before their cuBLAS GEMM;
// BF16 matrices are uploaded as they are.  Activations are bf16 (reference numerics) or fp32 (precise mode).
#include "ncx_vision.hpp"

#include "ncx_kernels.hpp"
#include "ncx_pack.hpp"
#include "ncx_vision_cpu.hpp"
#include "strata/core/vision_layer_stream.hpp"

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#if defined(STRATA_USE_HIP) && defined(hipblasVersionMajor) && (hipblasVersionMajor == 0)
// PR #10429: hipBLAS 0.54 (Ubuntu ROCm) maps through rocBLAS in hip_compat/cublas_v2.h without compute/data type aliases or strided batched ex.
using cublasComputeType_t = rocblas_datatype;
using cudaDataType_t = rocblas_datatype;
#ifndef CUBLAS_COMPUTE_32F_FAST_TF32
#define CUBLAS_COMPUTE_32F_FAST_TF32 CUBLAS_COMPUTE_32F
#endif
static inline rocblas_status cublasGemmStridedBatchedEx(
    rocblas_handle h, rocblas_operation trans_a, rocblas_operation trans_b, int m, int n, int k,
    const void* alpha, const void* a, rocblas_datatype a_type, int lda, long long stride_a,
    const void* b, rocblas_datatype b_type, int ldb, long long stride_b, const void* beta,
    void* c, rocblas_datatype c_type, int ldc, long long stride_c, int batch_count,
    rocblas_datatype compute_type, rocblas_gemm_algo algo) {
    return rocblas_gemm_strided_batched_ex(h, trans_a, trans_b, m, n, k, alpha,
        a, a_type, lda, stride_a, b, b_type, ldb, stride_b, beta,
        c, c_type, ldc, stride_c, c, c_type, ldc, stride_c, batch_count,
        compute_type, algo, 0, 0);
}
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>

namespace {

typedef __nv_bfloat16 bf16;

#define VCK(x)                                                                                           \
    do {                                                                                                 \
        cudaError_t e_ = (x);                                                                            \
        if (e_ != cudaSuccess) {                                                                         \
            (void)cudaGetLastError();                                                                    \
            err = std::string("CUDA: ") + cudaGetErrorString(e_) + " at " + #x;                          \
            return false;                                                                                \
        }                                                                                                \
    } while (0)
#define VCB(x)                                                                                           \
    do {                                                                                                 \
        cublasStatus_t s_ = (x);                                                                         \
        if (s_ != CUBLAS_STATUS_SUCCESS) {                                                               \
            err = std::string("cuBLAS status ") + std::to_string((int)s_) + " at " + #x;                 \
            return false;                                                                                \
        }                                                                                                \
    } while (0)

template <typename T> __device__ __forceinline__ float ld(const T* p);
template <> __device__ __forceinline__ float ld<float>(const float* p) { return *p; }
template <> __device__ __forceinline__ float ld<bf16>(const bf16* p) { return __bfloat162float(*p); }
template <typename T> __device__ __forceinline__ T cv(float v);
template <> __device__ __forceinline__ float cv<float>(float v) { return v; }
template <> __device__ __forceinline__ bf16 cv<bf16>(float v) { return __float2bfloat16_rn(v); }
// value as stored in T (bf16 rounding in bf16 mode)
template <typename T> __device__ __forceinline__ float rt(float v);
template <> __device__ __forceinline__ float rt<float>(float v) { return v; }
template <> __device__ __forceinline__ float rt<bf16>(float v) { return __bfloat162float(__float2bfloat16_rn(v)); }

// patches [n, 588]: element c*196 + ky*14 + kx of patch (py, px)
template <typename T>
__global__ void k_im2col(const float* __restrict__ img, int h, int w, int wp, T* __restrict__ out) {
    const int p = blockIdx.x;
    const int py = p / wp, px = p % wp;
    for (int e = threadIdx.x; e < 588; e += blockDim.x) {
        const int c = e / 196, r = e % 196, ky = r / 14, kx = r % 14;
        out[(size_t)p * 588 + e] = cv<T>(img[((size_t)c * h + py * 14 + ky) * w + px * 14 + kx]);
    }
}

__device__ __forceinline__ float block_sum(float v, float* red) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    __syncthreads();
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = v;
    __syncthreads();
    if (threadIdx.x < 32) {
        float t = threadIdx.x < (blockDim.x >> 5) ? red[threadIdx.x] : 0.f;
        for (int o = 16; o > 0; o >>= 1) t += __shfl_xor_sync(0xffffffffu, t, o);
        if (threadIdx.x == 0) red[0] = t;
    }
    __syncthreads();
    return red[0];
}
__device__ __forceinline__ float block_max(float v, float* red) {
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    __syncthreads();
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = v;
    __syncthreads();
    if (threadIdx.x < 32) {
        float t = threadIdx.x < (blockDim.x >> 5) ? red[threadIdx.x] : -__int_as_float(0x7f800000);   // -inf (MSVC's INFINITY is (float)1e300: nvcc #221 warning)
        for (int o = 16; o > 0; o >>= 1) t = fmaxf(t, __shfl_xor_sync(0xffffffffu, t, o));
        if (threadIdx.x == 0) red[0] = t;
    }
    __syncthreads();
    return red[0];
}

// y = x * rsqrt(mean(x^2) + eps) * w, one block (256) per row
template <typename T>
__global__ void k_rmsnorm(const T* __restrict__ x, const float* __restrict__ w, int D, float eps, T* __restrict__ y) {
    __shared__ float red[32];
    const size_t r = blockIdx.x;
    const T* xr = x + r * D;
    float ss = 0.f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        const float v = ld<T>(xr + i);
        ss += v * v;
    }
    ss = block_sum(ss, red);
    const float inv = rsqrtf(ss / (float)D + eps);
    for (int i = threadIdx.x; i < D; i += blockDim.x) y[r * D + i] = cv<T>(ld<T>(xr + i) * inv * w[i]);
}

// 2D RoPE in place on [n, 16*128]: pair i < 32 uses row * f[2i], i >= 32 uses col * f[2(i-32)+1]
template <typename T>
__global__ void k_rope(T* __restrict__ t, int n, int wp, const float* __restrict__ fr) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;  // over n * 16 * 64
    if (idx >= n * 1024) return;
    const int p = idx >> 10, hh = (idx >> 6) & 15, i = idx & 63;
    const float pos = i < 32 ? (float)(p / wp) : (float)(p % wp);
    const float ang = pos * (i < 32 ? fr[2 * i] : fr[2 * (i - 32) + 1]);
    float s, c;
    sincosf(ang, &s, &c);
    T* e = t + (size_t)p * 2048 + hh * 128 + 2 * i;
    const float a = ld<T>(e), b = ld<T>(e + 1);
    e[0] = cv<T>(a * c - b * s);
    e[1] = cv<T>(a * s + b * c);
}

// P[row] = softmax(scale * S[row]), one block (256) per row of length n
template <typename T>
__global__ void k_softmax(const float* __restrict__ S, int n, float scale, T* __restrict__ P) {
    __shared__ float red[32];
    const size_t r = blockIdx.x;
    const float* s = S + r * n;
    float mx = -__int_as_float(0x7f800000);   // -inf (MSVC's INFINITY is (float)1e300: nvcc #221 warning)
    for (int j = threadIdx.x; j < n; j += blockDim.x) mx = fmaxf(mx, s[j] * scale);
    mx = block_max(mx, red);
    float l = 0.f;
    for (int j = threadIdx.x; j < n; j += blockDim.x) l += expf(s[j] * scale - mx);
    l = block_sum(l, red);
    const float il = 1.0f / l;
    for (int j = threadIdx.x; j < n; j += blockDim.x) P[r * n + j] = cv<T>(expf(s[j] * scale - mx) * il);
}

template <typename T>
__global__ void k_add(T* __restrict__ h, const T* __restrict__ y, size_t cnt) {
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < cnt; i += (size_t)gridDim.x * blockDim.x)
        h[i] = cv<T>(ld<T>(h + i) + ld<T>(y + i));
}

template <typename T>
__global__ void k_swiglu(T* __restrict__ a, const T* __restrict__ b, size_t cnt) {
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < cnt; i += (size_t)gridDim.x * blockDim.x) {
        const float x = ld<T>(a + i);
        const float sl = rt<T>(x / (1.0f + expf(-x)));  // F.silu output stored in T
        a[i] = cv<T>(sl * ld<T>(b + i));
    }
}

template <typename T>
__global__ void k_gelu(T* __restrict__ a, size_t cnt) {
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < cnt; i += (size_t)gridDim.x * blockDim.x) {
        const float x = ld<T>(a + i);
        a[i] = cv<T>(0.5f * x * (1.0f + tanhf(0.7978845608028654f * (x + 0.044715f * x * x * x))));
    }
}

// F.unfold(kernel 2, stride 2) of [hp, wp, D] -> [gh*gw, 4D], column c*4 + ky*2 + kx
template <typename T>
__global__ void k_unfold(const T* __restrict__ x, int wp, int gw, int D, T* __restrict__ out) {
    const int l = blockIdx.x;
    const int i = l / gw, j = l % gw;
    for (int e = threadIdx.x; e < 4 * D; e += blockDim.x) {
        const int c = e >> 2, ky = (e >> 1) & 1, kx = e & 1;
        out[(size_t)l * 4 * D + e] = x[((size_t)(2 * i + ky) * wp + 2 * j + kx) * D + c];
    }
}

__global__ void k_bf16_to_f32(const bf16* __restrict__ a, float* __restrict__ b, size_t cnt) {
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < cnt; i += (size_t)gridDim.x * blockDim.x)
        b[i] = __bfloat162float(a[i]);
}

#if defined(STRATA_USE_HIP)
#include "ncx_hip_vision.cuh"
#endif

inline unsigned grid_for(size_t cnt) { return (unsigned)std::min<size_t>((cnt + 255) / 256, 65535 * 4); }

// Issue #12046: Windows WDDM (and WSL2) enforce a 2s TDR timeout on long un-yielded GPU command queues;
// syncing after each of the 30 Pixtral vision layers yields cleanly (~10-50 ms/layer) with zero overhead on native Linux.
bool ncxv_need_layer_sync() {
#if defined(_WIN32)
    return true;
#elif defined(__linux__)
    static const bool is_wsl = []() {
        FILE* f = std::fopen("/proc/version", "rb");
        if (!f) return false;
        char buf[512] = {};
        const size_t n = std::fread(buf, 1, sizeof(buf) - 1, f);
        std::fclose(f);
        buf[n] = '\0';
        return std::strstr(buf, "Microsoft") != nullptr || std::strstr(buf, "microsoft") != nullptr ||
               std::strstr(buf, "WSL") != nullptr;
    }();
    return is_wsl;
#else
    return false;
#endif
}

double now_ms() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

template <typename T> struct DT;
template <> struct DT<bf16> { static constexpr cudaDataType_t v = CUDA_R_16BF; };
template <> struct DT<float> { static constexpr cudaDataType_t v = CUDA_R_32F; };

}  // namespace

// ------------------------------------------------------------------------------------------------
// GPU encoder
// ------------------------------------------------------------------------------------------------
struct GpuVision {
    struct QMat {  // S8_K bytes as stored in the pack
        const uint8_t* raw = nullptr;
        int N = 0, K = 0;
        bool fwht = false;
    };
    struct BMat {
        bf16* w = nullptr;
        int N = 0, K = 0;
    };
    struct Layer {
        float *attn_norm = nullptr, *ffn_norm = nullptr;
        QMat wq, wk, wv, wo, w1, w2, w3;
    };
    struct LayerOff {
        size_t an = 0, fn = 0, wq = 0, wk = 0, wv = 0, wo = 0, w1 = 0, w2 = 0, w3 = 0;
    } loff;
    strata::core::VisionLayerStream vstream;
    Layer layer_at(int l, uint8_t* sp) const {
        Layer L = layers[(size_t)l];
        L.attn_norm = reinterpret_cast<float*>(sp + loff.an);
        L.ffn_norm = reinterpret_cast<float*>(sp + loff.fn);
        L.wq.raw = sp + loff.wq; L.wk.raw = sp + loff.wk; L.wv.raw = sp + loff.wv; L.wo.raw = sp + loff.wo;
        L.w1.raw = sp + loff.w1; L.w2.raw = sp + loff.w2; L.w3.raw = sp + loff.w3;
        return L;
    }
    int dev = 0;
    bool fp32 = false, tf32 = false;
    cublasComputeType_t ctype() const { return (fp32 && tf32) ? CUBLAS_COMPUTE_32F_FAST_TF32 : CUBLAS_COMPUTE_32F; }
    cudaStream_t st = nullptr;
    cublasHandle_t cb = nullptr;
    std::vector<void*> allocs;
    size_t weight_bytes = 0;
    BMat patch, merger, w_in, w_out;
    float *ln_pre = nullptr, *pre_mm = nullptr, *d_fr = nullptr;
    std::vector<Layer> layers;
    void* wscr = nullptr;  // decoded weight scratch (largest matrix, bf16 or f32)
    size_t wscr_elems = 0;
    void* act = nullptr;  // activations (grown on demand)
    size_t act_bytes = 0;
    bool act_from_arena = false;
    uint8_t* arena_base = nullptr;
    size_t arena_bytes = 0;
    size_t arena_off = 0;
    bool strict_arena = false;

    ~GpuVision() {
        cudaSetDevice(dev);
        vstream.reset();
        for (void* p : allocs) cudaFree(p);
        if (act && !act_from_arena) cudaFree(act);
        if (cb) { (void)cublasSetWorkspace(cb, nullptr, 0); cublasDestroy(cb); }
        if (st) cudaStreamDestroy(st);
    }
    bool dalloc(void** p, size_t bytes, std::string& err) {
        const size_t aligned = (bytes + 255u) & ~(size_t)255u;
        if (arena_base) {
            if (arena_off + aligned <= arena_bytes) {
                *p = arena_base + arena_off;
                arena_off += aligned;
                weight_bytes += bytes;
                return true;
            }
            if (strict_arena) {
                err = "CUDA: out of memory (vision borrow arena exhausted)";
                return false;
            }
        }
        VCK(cudaMalloc(p, bytes));
        allocs.push_back(*p);
        weight_bytes += bytes;
        return true;
    }

    bool load(const ncx::Pack& pk, std::string& err) {
        VCK(cudaSetDevice(dev));
        VCK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
        VCB(cublasCreate(&cb));
        VCB(cublasSetStream(cb, st));
        if (arena_base && arena_bytes >= (32ull << 20)) {
            void* cb_ws = nullptr;
            if (dalloc(&cb_ws, 32ull << 20, err)) {
                (void)cublasSetWorkspace(cb, cb_ws, 32ull << 20);
            }
        }
        auto get = [&](const std::string& name, int code) -> const ncx::Tensor* {
            const ncx::Tensor* t = pk.find(name);
            if (!t) err = "vision pack: missing tensor " + name;
            else if (t->code != code) {
                err = "vision pack: " + name + " has format " + t->fmt;
                t = nullptr;
            }
            return t;
        };
        auto upload = [&](const ncx::Tensor* t, void** dst) -> bool {
            if (!dalloc(dst, t->bytes, err)) return false;
            VCK(cudaMemcpy(*dst, pk.ptr(*t), t->bytes, cudaMemcpyHostToDevice));
            return true;
        };
        auto f32 = [&](const std::string& name, float** dst) -> bool {
            const ncx::Tensor* t = get(name, ncx::C_F32);
            return t && upload(t, (void**)dst);
        };
        auto bmat = [&](const std::string& name, BMat& m) -> bool {
            const ncx::Tensor* t = get(name, ncx::C_BF16);
            if (!t) return false;
            m.N = (int)t->shape[0];
            m.K = (int)(t->numel() / m.N);
            wscr_elems = std::max(wscr_elems, (size_t)m.N * m.K);
            return upload(t, (void**)&m.w);
        };
        bool ok = bmat("vision_encoder.patch_conv.weight", patch) && f32("vision_encoder.ln_pre.weight", &ln_pre);
        layers.resize(30);
        // Gather layer tensor descriptors first so we can decide resident vs 2-slot streaming cleanly.
        struct LRef { const ncx::Tensor *an, *fn, *wq, *wk, *wv, *wo, *w1, *w2, *w3; };
        std::vector<LRef> lrefs(30);
        auto prep_q = [&](const std::string& name, QMat& m, const ncx::Tensor*& out_t) -> bool {
            out_t = get(name, ncx::C_S8_K);
            if (!out_t) return false;
            m.N = (int)out_t->shape[0]; m.K = (int)out_t->shape[1]; m.fwht = out_t->fwht;
            const size_t n = (size_t)m.N * m.K;
            if (n % 256 || m.K % 128 || out_t->bytes != n / 256 * 262) { err = "vision pack: " + name + " has an unexpected S8_K size"; return false; }
            wscr_elems = std::max(wscr_elems, n);
            return true;
        };
        for (int l = 0; ok && l < 30; ++l) {
            const std::string p = "vision_encoder.transformer.layers." + std::to_string(l) + ".";
            Layer& L = layers[(size_t)l];
            LRef& R = lrefs[(size_t)l];
            R.an = get(p + "attention_norm.weight", ncx::C_F32);
            R.fn = get(p + "ffn_norm.weight", ncx::C_F32);
            ok = R.an && R.fn &&
                 prep_q(p + "attention.wq.weight", L.wq, R.wq) && prep_q(p + "attention.wk.weight", L.wk, R.wk) &&
                 prep_q(p + "attention.wv.weight", L.wv, R.wv) && prep_q(p + "attention.wo.weight", L.wo, R.wo) &&
                 prep_q(p + "feed_forward.w1.weight", L.w1, R.w1) && prep_q(p + "feed_forward.w2.weight", L.w2, R.w2) &&
                 prep_q(p + "feed_forward.w3.weight", L.w3, R.w3);
        }
        ok = ok && f32("pre_mm_projector_norm.weight", &pre_mm) && bmat("patch_merger.merging_layer.weight", merger) &&
             bmat("vision_language_adapter.w_in.weight", w_in) && bmat("vision_language_adapter.w_out.weight", w_out);
        if (!ok) return false;
        size_t lbytes = 0;
        auto bump = [&](size_t b) { const size_t o = lbytes; lbytes += (b + 255u) & ~(size_t)255u; return o; };
        const LRef& R0 = lrefs[0];
        loff = {bump(R0.an->bytes), bump(R0.fn->bytes), bump(R0.wq->bytes), bump(R0.wk->bytes), bump(R0.wv->bytes),
                bump(R0.wo->bytes), bump(R0.w1->bytes), bump(R0.w2->bytes), bump(R0.w3->bytes)};
        const uint64_t full_lbytes = static_cast<uint64_t>(lbytes) * 30ull;
        bool want_stream = strata::core::vision_should_stream(full_lbytes, 30);
        if (!want_stream && arena_base && arena_off + full_lbytes + (256ull << 20) > arena_bytes &&
            strata::core::vision_stream_env() != strata::core::VisionStreamPolicy::Resident) {
            want_stream = true;
        }
        if (want_stream) {
            void *s0 = nullptr, *s1 = nullptr;
            if (!dalloc(&s0, lbytes, err) || !dalloc(&s1, lbytes, err)) return false;
            if (!vstream.init(30, lbytes, reinterpret_cast<uint8_t*>(s0), reinterpret_cast<uint8_t*>(s1), err)) return false;
            for (int l = 0; l < 30; ++l) {
                uint8_t* dst = vstream.host_layer(l);
                const LRef& R = lrefs[(size_t)l];
                std::memcpy(dst + loff.an, pk.ptr(*R.an), R.an->bytes); std::memcpy(dst + loff.fn, pk.ptr(*R.fn), R.fn->bytes);
                std::memcpy(dst + loff.wq, pk.ptr(*R.wq), R.wq->bytes); std::memcpy(dst + loff.wk, pk.ptr(*R.wk), R.wk->bytes);
                std::memcpy(dst + loff.wv, pk.ptr(*R.wv), R.wv->bytes); std::memcpy(dst + loff.wo, pk.ptr(*R.wo), R.wo->bytes);
                std::memcpy(dst + loff.w1, pk.ptr(*R.w1), R.w1->bytes); std::memcpy(dst + loff.w2, pk.ptr(*R.w2), R.w2->bytes);
                std::memcpy(dst + loff.w3, pk.ptr(*R.w3), R.w3->bytes);
            }
        } else {
            for (int l = 0; ok && l < 30; ++l) {
                Layer& L = layers[(size_t)l];
                const LRef& R = lrefs[(size_t)l];
                ok = upload(R.an, (void**)&L.attn_norm) && upload(R.fn, (void**)&L.ffn_norm) &&
                     upload(R.wq, (void**)&L.wq.raw) && upload(R.wk, (void**)&L.wk.raw) &&
                     upload(R.wv, (void**)&L.wv.raw) && upload(R.wo, (void**)&L.wo.raw) &&
                     upload(R.w1, (void**)&L.w1.raw) && upload(R.w2, (void**)&L.w2.raw) && upload(R.w3, (void**)&L.w3.raw);
            }
            if (!ok) return false;
        }
        if (patch.N != 2048 || patch.K != 588 || merger.K != 8192 || w_in.N != 3072 || w_out.N != 3072) {
            err = "vision pack: unexpected projector shapes";
            return false;
        }
        if (!dalloc(&wscr, wscr_elems * (fp32 ? 4 : 2), err)) return false;
        float fr[64];
        for (int j = 0; j < 64; ++j) fr[j] = 1.0f / std::pow(10000.0f, (float)(2 * j) / 128.0f);
        if (!dalloc((void**)&d_fr, sizeof(fr), err)) return false;
        VCK(cudaMemcpy(d_fr, fr, sizeof(fr), cudaMemcpyHostToDevice));
#if defined(STRATA_USE_HIP)
        // Universal ALL-GPU Dynamic Elastic Vision (#12486): enable the 0.35 GiB WMMA small-scratch path
        // on RDNA3/RDNA4 without static idle cudaMalloc; encode_small() sub-allocates from the borrowed arena on demand.
        small = (fp32 && attn_wmma_device(dev));
#endif
        VCK(cudaGetLastError());
        return true;
    }

    // Y[M, N] = X[M, K] W^T, fp32 accumulate (no TF32)
    template <typename T>
    bool gemm(const T* W, int N, int K, const T* X, int M, size_t ldx, T* Y, std::string& err) {
        const float one = 1.f, zero = 0.f;
        VCB(cublasGemmEx(cb, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &one, W, DT<T>::v, K, X, DT<T>::v, (int)ldx, &zero, Y, DT<T>::v, N,
                         ctype(), CUBLAS_GEMM_DEFAULT));
        return true;
    }
    template <typename T>
    bool qlinear(const QMat& m, const T* X, int M, T* Y, std::string& err) {
        if (sizeof(T) == 2) ncx::launch_decode_bf16(ncx::C_S8_K, m.raw, m.N, m.K, m.fwht, nullptr, (bf16*)wscr, st);
        else ncx::launch_decode_f32(ncx::C_S8_K, m.raw, m.N, m.K, m.fwht, nullptr, (float*)wscr, st);
        return gemm<T>((const T*)wscr, m.N, m.K, X, M, (size_t)m.K, Y, err);
    }
    template <typename T>
    bool blinear(const BMat& m, const T* X, int M, size_t ldx, T* Y, std::string& err) {
        const T* w = (const T*)m.w;
        if (sizeof(T) == 4) {
            const size_t cnt = (size_t)m.N * m.K;
            k_bf16_to_f32<<<grid_for(cnt), 256, 0, st>>>(m.w, (float*)wscr, cnt);
            w = (const T*)wscr;
        }
        return gemm<T>(w, m.N, m.K, X, M, ldx, Y, err);
    }

#if defined(STRATA_USE_HIP)
    // The encoder in little memory (RDNA3/RDNA4, fp32, #12486): the WMMA flash attention keeps no [n, n] scores,
    // q, k, v and the FFN are computed kRows patches at a time and non-overlapping buffers share one ~0.33 GiB slab.
    static constexpr int kRows = 1024, kMaxPatches = 110 * 110;   // 1540 x 1540, the most ncx_load_image_rgb makes
    bool small = false;
    static constexpr size_t up(size_t b) { return (b + 255) / 256 * 256; }
    static constexpr size_t kWBytes = (size_t)6144 * 2048 * 4, kYBytes = (size_t)kRows * 2048 * 4;
    static size_t small_bytes(int n) {
        const size_t nd = up((size_t)n * 2048 * 4), nt = (size_t)n / 4;
        return 2 * nd + std::max({(size_t)n * 588 * 2 * 4, 3 * attn_pack_bytes(n) + kYBytes, 2 * kWBytes + 7 * kYBytes, 3 * up(nt * 3072 * 4) + up(nt * 2048 * 4)});
    }
    bool encode_small(const float* chw, int h, int w, std::vector<uint16_t>& out, double ms[4], std::string& err, const std::function<bool()>& cancel_fn) {
        VCK(cudaSetDevice(dev));
        const int hp = h / 14, wp = w / 14, n = hp * wp, D = 2048, FF = 6144, gw = wp / 2, nt = hp / 2 * gw;
        const float eps = 1e-5f;
        const size_t need = small_bytes(n);
        if (need > act_bytes) {
            release_act();
            const size_t arena_rem = (arena_base && arena_bytes > arena_off) ? (arena_bytes - arena_off) : 0;
            if (arena_rem >= need) {
                act = arena_base + arena_off;
                act_bytes = need;
                act_from_arena = true;
            } else if (strict_arena) {
                err = "CUDA: out of memory (vision borrow arena activation overflow)";
                return false;
            } else {
                VCK(cudaMalloc(&act, need));
                act_bytes = need;
                act_from_arena = false;
            }
        }
        std::fprintf(stderr, "[ncx] GPU vision WMMA fast path (%dx%d, %d patches, scratch %.1f MiB, %s)\n",
                     w, h, n, (double)need / 1048576.0, act_from_arena ? "in-place borrow arena" : "hipMalloc");
        float *hid = (float*)act, *xn = hid + up((size_t)n * D * 4) / 4, *part = xn + up((size_t)n * D * 4) / 4;
        const double t0 = now_ms();
        float* pt = part + (size_t)3 * h * w;   // as many values as the picture
        VCK(cudaMemcpyAsync(part, chw, (size_t)3 * h * w * 4, cudaMemcpyHostToDevice, st));
        k_im2col<float><<<n, 128, 0, st>>>(part, h, w, wp, pt);
        if (!blinear<float>(patch, pt, n, 588, xn, err)) return false;
        k_rmsnorm<float><<<n, 256, 0, st>>>(xn, ln_pre, D, eps, hid);
        VCK(cudaGetLastError());
        VCK(cudaStreamSynchronize(st));
        const double t1 = now_ms();
        const int np = (int)attn_rows(n);
        _Float16* qkv = (_Float16*)part;
        float *y3 = part + 3 * attn_pack_bytes(n) / 4;                                   // attention: a product
        float *W2 = part, *W3 = W2 + kWBytes / 4, *a = W3 + kWBytes / 4, *b = a + (size_t)kRows * FF, *y = b + (size_t)kRows * FF;   // FFN
        auto decode = [&](const QMat& m, float* to) { ncx::launch_decode_f32(ncx::C_S8_K, m.raw, m.N, m.K, m.fwht, nullptr, to, st); };
        const bool layer_sync = ncxv_need_layer_sync();
        auto run_small_layer = [&](const Layer& L) -> bool {
            if (cancel_fn && cancel_fn()) {
                (void)cudaStreamSynchronize(st);
                (void)cudaGetLastError();
                err = "cancelled";
                return false;
            }
            float* W1 = (float*)wscr;
            k_rmsnorm<float><<<n, 256, 0, st>>>(hid, L.attn_norm, D, eps, xn);
            const QMat* in[3] = {&L.wq, &L.wk, &L.wv};
            for (int i = 0; i < 3; ++i) {
                decode(*in[i], W1);
                for (int r = 0; r < n; r += kRows) {
                    const int m = std::min(kRows, n - r);
                    if (!gemm<float>(W1, D, D, xn + (size_t)r * D, m, D, y3, err)) return false;
                    k_attn_pack<<<dim3(r + m == n ? np - r : m, 16), 128, 0, st>>>(y3, r, n, np, wp, i < 2 ? d_fr : nullptr, qkv + i * (size_t)np * D);
                }
            }
            k_attn_wmma<<<dim3(np / 128, 16), 256, 0, st>>>(qkv, qkv + (size_t)np * D, qkv + 2 * (size_t)np * D, n, np, 1.0f / std::sqrt(128.0f), xn);
            decode(L.wo, W1);
            for (int r = 0; r < n; r += kRows) {
                const int m = std::min(kRows, n - r);
                if (!gemm<float>(W1, D, D, xn + (size_t)r * D, m, D, y3, err)) return false;
                k_add<float><<<grid_for((size_t)m * D), 256, 0, st>>>(hid + (size_t)r * D, y3, (size_t)m * D);
            }
            k_rmsnorm<float><<<n, 256, 0, st>>>(hid, L.ffn_norm, D, eps, xn);
            decode(L.w1, W1);
            decode(L.w2, W2);
            decode(L.w3, W3);
            for (int r = 0; r < n; r += kRows) {
                const int m = std::min(kRows, n - r);
                const float* x = xn + (size_t)r * D;
                if (!gemm<float>(W1, FF, D, x, m, D, a, err) || !gemm<float>(W3, FF, D, x, m, D, b, err)) return false;
                k_swiglu<float><<<grid_for((size_t)m * FF), 256, 0, st>>>(a, b, (size_t)m * FF);
                if (!gemm<float>(W2, D, FF, a, m, FF, y, err)) return false;
                k_add<float><<<grid_for((size_t)m * D), 256, 0, st>>>(hid + (size_t)r * D, y, (size_t)m * D);
            }
            if (layer_sync) VCK(cudaStreamSynchronize(st));
            return true;
        };
        if (vstream.active()) {
            if (!vstream.for_each_layer(st, [&](int l, uint8_t* sp, cudaStream_t) { return run_small_layer(layer_at(l, sp)); }, err)) return false;
        } else {
            for (const Layer& L : layers) if (!run_small_layer(L)) return false;
        }
        VCK(cudaGetLastError());
        VCK(cudaStreamSynchronize(st));
        const double t2 = now_ms();
        k_rmsnorm<float><<<n, 256, 0, st>>>(hid, pre_mm, D, eps, xn);
        float *mg = part, *ai = mg + up((size_t)nt * D * 4) / 4, *yo = ai + up((size_t)nt * 3072 * 4) / 4, *ob = yo + up((size_t)nt * 3072 * 4) / 4;
        k_unfold<float><<<nt, 256, 0, st>>>(xn, wp, gw, D, hid);
        if (!blinear<float>(merger, hid, nt, 8192, mg, err) || !blinear<float>(w_in, mg, nt, 2048, ai, err)) return false;
        k_gelu<float><<<grid_for((size_t)nt * 3072), 256, 0, st>>>(ai, (size_t)nt * 3072);
        if (!blinear<float>(w_out, ai, nt, 3072, yo, err)) return false;
        ncxv_f32_to_bf16(yo, (bf16*)ob, (size_t)nt * 3072);
        out.resize((size_t)nt * 3072);
        VCK(cudaMemcpyAsync(out.data(), ob, out.size() * 2, cudaMemcpyDeviceToHost, st));
        VCK(cudaStreamSynchronize(st));
        VCK(cudaGetLastError());
        const double t3 = now_ms();
        ms[0] = t1 - t0, ms[1] = t2 - t1, ms[2] = t3 - t2, ms[3] = t3 - t0;
        return true;
    }
#endif

    static size_t estimate_act_bytes(int h, int w, size_t E) {
        if (h <= 0 || w <= 0 || h % 28 || w % 28) return 0;
        const int hp = h / 14, wp = w / 14, n = hp * wp, D = 2048, FF = 6144;
        const int gh = hp / 2, gw = wp / 2, nt = gh * gw;
        constexpr size_t SP_MAX = 640ull << 20;
        const size_t nn = (size_t)n * (size_t)n;
        int hc = (int)std::max<size_t>(1, std::min<size_t>(16, SP_MAX / (nn * (4 + E))));
        while (16 % hc) --hc;
        const int rc = hc > 1 ? n : (int)std::min<size_t>((size_t)n, std::max<size_t>(256, SP_MAX / ((size_t)n * (4 + E)) / 256 * 256));
        const size_t sn = (size_t)n * (size_t)rc;
        size_t off = 0;
        auto take = [&](size_t b) {
            size_t o = off;
            off += (b + 255) / 256 * 256;
            return o;
        };
        const size_t nd = (size_t)n * D * E, nf = (size_t)n * FF * E;
        (void)take((size_t)3 * h * w * 4); (void)take((size_t)n * 588 * E); (void)take(nd); (void)take(nd); (void)take(nd);
        const size_t shared = off;
        (void)take(nd); (void)take(nd); (void)take(nd); (void)take(sn * (size_t)hc * 4); (void)take(sn * (size_t)hc * E);
        const size_t attn_end = off;
        off = shared;
        (void)take(nf); (void)take(nf);
        const size_t ffn_end = off;
        off = shared;
        (void)take((size_t)nt * 4 * D * E); (void)take((size_t)nt * D * E); (void)take((size_t)nt * 3072 * E);
        (void)take((size_t)nt * 3072 * E); (void)take((size_t)nt * 3072 * 2);
        return std::max(off, std::max(attn_end, ffn_end));
    }

    size_t scratch_bytes_for(int h, int w) const {
        return estimate_act_bytes(h, w, fp32 ? sizeof(float) : sizeof(bf16));
    }

    void release_act() {
        if (act) {
            if (!act_from_arena) {
                (void)cudaSetDevice(dev);
                (void)cudaFree(act);
                (void)cudaGetLastError();
            }
            act = nullptr;
            act_bytes = 0;
            act_from_arena = false;
        }
    }

    bool encode(const float* chw, int h, int w, std::vector<uint16_t>& out, double ms[4], std::string& err,
                const std::function<bool()>& cancel_fn = {}) {
#if defined(STRATA_USE_HIP)
        if (small && encode_small(chw, h, w, out, ms, err, cancel_fn)) return true;
        if (small && err.find("out of memory") == std::string::npos) return false;
#endif
        if (fp32) {
            if (encode_t<float>(chw, h, w, out, ms, err, cancel_fn)) return true;
            if (err == "cancelled") return false;
            // Issue #11378 / #11586: if fp32 activations OOM on tight VRAM, clear sticky error and retry bf16 (~50% VRAM).
            if (err.find("out of memory") != std::string::npos) {
                (void)cudaGetLastError();
                release_act();
                std::fprintf(stderr, "[ncx] GPU vision fp32 OOM for %dx%d; retrying bf16 activations\n", w, h);
                std::string err_bf;
                if (encode_t<bf16>(chw, h, w, out, ms, err_bf, cancel_fn)) return true;
                err = err_bf;
            }
            return false;
        }
        return encode_t<bf16>(chw, h, w, out, ms, err, cancel_fn);
    }

    template <typename T>
    bool encode_t(const float* chw, int h, int w, std::vector<uint16_t>& out, double ms[4], std::string& err,
                  const std::function<bool()>& cancel_fn = {}) {
        VCK(cudaSetDevice(dev));
        const int hp = h / 14, wp = w / 14, n = hp * wp, D = 2048, FF = 6144;
        const int gh = hp / 2, gw = wp / 2, nt = gh * gw;
        const float eps = 1e-5f;
        const size_t E = sizeof(T);
        // Attention runs in chunks of hc heads x rc query rows, so that S (fp32) + P stay under SP_MAX for every picture
        // size, and the buffers that are never live together share memory: the FFN's a / b lie over the attention's
        // k, v, ao / S, P, and the merger's buffers over both. A 1540 x 1540 picture needs 1.25 GiB instead of 2.5 (#11496).
        constexpr size_t SP_MAX = 640ull << 20;
        const size_t nn = (size_t)n * n;
        int hc = (int)std::max<size_t>(1, std::min<size_t>(16, SP_MAX / (nn * (4 + E))));
        while (16 % hc) --hc;
        int rc = hc > 1 ? n : (int)std::min<size_t>((size_t)n, std::max<size_t>(256, SP_MAX / ((size_t)n * (4 + E)) / 256 * 256));
        size_t sn = (size_t)n * (size_t)rc;  // elements of S (and of P) per head and pass
        size_t off = 0, o_img = 0, o_pt = 0, o_hid = 0, o_xn = 0, o_q = 0, o_k = 0, o_v = 0, o_ao = 0, o_a = 0, o_b = 0,
               o_s = 0, o_p = 0, o_unf = 0, o_mg = 0, o_ai = 0, o_yo = 0, o_ob = 0;
        const size_t nd = (size_t)n * D * E, nf = (size_t)n * FF * E;
        auto compute_layout = [&](int cur_hc, int cur_rc) {
            sn = (size_t)n * (size_t)cur_rc;
            off = 0;
            auto take = [&](size_t b) {
                size_t o = off;
                off += (b + 255) / 256 * 256;
                return o;
            };
            o_img = take((size_t)3 * h * w * 4); o_pt = take((size_t)n * 588 * E); o_hid = take(nd); o_xn = take(nd);
            o_q = take(nd);
            const size_t shared = off;
            o_k = take(nd); o_v = take(nd); o_ao = take(nd); o_s = take(sn * (size_t)cur_hc * 4); o_p = take(sn * (size_t)cur_hc * E);
            const size_t attn_end = off;
            off = shared;
            o_a = take(nf); o_b = take(nf);
            const size_t ffn_end = off;
            off = shared;
            o_unf = take((size_t)nt * 4 * D * E); o_mg = take((size_t)nt * D * E); o_ai = take((size_t)nt * 3072 * E);
            o_yo = take((size_t)nt * 3072 * E); o_ob = take((size_t)nt * 3072 * 2);
            off = std::max(off, std::max(attn_end, ffn_end));
        };
        compute_layout(hc, rc);
        if (off > act_bytes) {
            if (act && !act_from_arena) cudaFree(act);
            act = nullptr;
            act_bytes = 0;
            act_from_arena = false;
            const size_t arena_rem = (arena_base && arena_bytes > arena_off) ? (arena_bytes - arena_off) : 0;
            if (arena_rem > 0) {
                int ahc = hc, arc = rc;
                while (off > arena_rem && (ahc > 1 || arc > 256)) {
                    if (ahc > 1) {
                        ahc /= 2;
                        while (ahc > 1 && (16 % ahc)) --ahc;
                    } else {
                        arc = std::max(256, (arc / 2) & ~255);
                    }
                    compute_layout(ahc, arc);
                }
                if (off <= arena_rem) {
                    hc = ahc;
                    rc = arc;
                    act = arena_base + arena_off;
                    act_bytes = off;
                    act_from_arena = true;
                } else {
                    compute_layout(hc, rc);
                }
            }
            if (!act) {
                if (strict_arena) {
                    err = "CUDA: out of memory (vision borrow arena activation overflow)";
                    return false;
                }
                cudaError_t me = cudaMalloc(&act, off);
                while (me == cudaErrorMemoryAllocation && (hc > 1 || rc > 256)) {
                    (void)cudaGetLastError();
                    if (hc > 1) {
                        hc /= 2;
                        while (hc > 1 && (16 % hc)) --hc;
                    } else {
                        rc = std::max(256, (rc / 2) & ~255);
                    }
                    compute_layout(hc, rc);
                    me = cudaMalloc(&act, off);
                }
                if (me != cudaSuccess) {
                    (void)cudaGetLastError();
                    err = std::string("CUDA: ") + cudaGetErrorString(me) + " at cudaMalloc(&act, off)";
                    return false;
                }
                act_bytes = off;
            }
        }
        uint8_t* base = (uint8_t*)act;
        float* d_img = (float*)(base + o_img);
        T *pt = (T*)(base + o_pt), *hid = (T*)(base + o_hid), *xn = (T*)(base + o_xn), *q = (T*)(base + o_q), *k = (T*)(base + o_k),
          *v = (T*)(base + o_v), *ao = (T*)(base + o_ao), *a = (T*)(base + o_a), *b = (T*)(base + o_b), *P = (T*)(base + o_p),
          *unf = (T*)(base + o_unf), *mg = (T*)(base + o_mg), *ai = (T*)(base + o_ai), *yo = (T*)(base + o_yo);
        float* S = (float*)(base + o_s);
        bf16* ob = (bf16*)(base + o_ob);

        const double t0 = now_ms();
        VCK(cudaMemcpyAsync(d_img, chw, (size_t)3 * h * w * 4, cudaMemcpyHostToDevice, st));
        k_im2col<T><<<n, 128, 0, st>>>(d_img, h, w, wp, pt);
        if (!blinear<T>(patch, pt, n, 588, a, err)) return false;
        k_rmsnorm<T><<<n, 256, 0, st>>>(a, ln_pre, D, eps, hid);
        VCK(cudaGetLastError());
        VCK(cudaStreamSynchronize(st));
        const double t1 = now_ms();
        const float scale = 1.0f / std::sqrt(128.0f), one = 1.f, zero = 0.f;
        const unsigned g_nd = grid_for((size_t)n * D), g_nf = grid_for((size_t)n * FF);
        const cudaDataType_t dt = DT<T>::v;
        const bool layer_sync = ncxv_need_layer_sync();
        auto run_layer = [&](const Layer& L) -> bool {
            if (cancel_fn && cancel_fn()) {
                (void)cudaStreamSynchronize(st);
                (void)cudaGetLastError();
                err = "cancelled";
                return false;
            }
            k_rmsnorm<T><<<n, 256, 0, st>>>(hid, L.attn_norm, D, eps, xn);
            if (!qlinear<T>(L.wq, xn, n, q, err) || !qlinear<T>(L.wk, xn, n, k, err) || !qlinear<T>(L.wv, xn, n, v, err)) return false;
            k_rope<T><<<(n * 1024 + 255) / 256, 256, 0, st>>>(q, n, wp, d_fr);
            k_rope<T><<<(n * 1024 + 255) / 256, 256, 0, st>>>(k, n, wp, d_fr);
            for (int h0 = 0; h0 < 16; h0 += hc) {
                for (int r0 = 0; r0 < n; r0 += rc) {
                    const int rows = std::min(rc, n - r0);
                    const size_t at = (size_t)r0 * D + h0 * 128;
                    VCB(cublasGemmStridedBatchedEx(cb, CUBLAS_OP_T, CUBLAS_OP_N, n, rows, 128, &one, k + h0 * 128, dt, 2048, 128,
                                                   q + at, dt, 2048, 128, &zero, S, CUDA_R_32F, n, (long long)sn, hc, ctype(),
                                                   CUBLAS_GEMM_DEFAULT));
                    k_softmax<T><<<(unsigned)(rows * hc), 256, 0, st>>>(S, n, scale, P);
                    VCB(cublasGemmStridedBatchedEx(cb, CUBLAS_OP_N, CUBLAS_OP_N, 128, rows, n, &one, v + h0 * 128, dt, 2048, 128, P,
                                                   dt, n, (long long)sn, &zero, ao + at, dt, 2048, 128, hc, ctype(),
                                                   CUBLAS_GEMM_DEFAULT));
                }
            }
            if (!qlinear<T>(L.wo, ao, n, q, err)) return false;
            k_add<T><<<g_nd, 256, 0, st>>>(hid, q, (size_t)n * D);
            k_rmsnorm<T><<<n, 256, 0, st>>>(hid, L.ffn_norm, D, eps, xn);
            if (!qlinear<T>(L.w1, xn, n, a, err) || !qlinear<T>(L.w3, xn, n, b, err)) return false;
            k_swiglu<T><<<g_nf, 256, 0, st>>>(a, b, (size_t)n * FF);
            if (!qlinear<T>(L.w2, a, n, q, err)) return false;
            k_add<T><<<g_nd, 256, 0, st>>>(hid, q, (size_t)n * D);
            if (layer_sync) VCK(cudaStreamSynchronize(st));
            return true;
        };
        if (vstream.active()) {
            if (!vstream.for_each_layer(st, [&](int l, uint8_t* sp, cudaStream_t) { return run_layer(layer_at(l, sp)); }, err)) return false;
        } else {
            for (const Layer& L : layers) if (!run_layer(L)) return false;
        }
        VCK(cudaGetLastError());
        VCK(cudaStreamSynchronize(st));
        const double t2 = now_ms();
        k_rmsnorm<T><<<n, 256, 0, st>>>(hid, pre_mm, D, eps, xn);
        k_unfold<T><<<nt, 256, 0, st>>>(xn, wp, gw, D, unf);
        if (!blinear<T>(merger, unf, nt, 8192, mg, err)) return false;
        if (!blinear<T>(w_in, mg, nt, 2048, ai, err)) return false;
        k_gelu<T><<<grid_for((size_t)nt * 3072), 256, 0, st>>>(ai, (size_t)nt * 3072);
        if (!blinear<T>(w_out, ai, nt, 3072, yo, err)) return false;
        const bf16* res = (const bf16*)yo;
        if (sizeof(T) == 4) {
            ncxv_f32_to_bf16((const float*)yo, ob, (size_t)nt * 3072);
            res = ob;
        }
        out.resize((size_t)nt * 3072);
        VCK(cudaMemcpyAsync(out.data(), res, out.size() * 2, cudaMemcpyDeviceToHost, st));
        VCK(cudaStreamSynchronize(st));
        VCK(cudaGetLastError());
        const double t3 = now_ms();
        ms[0] = t1 - t0, ms[1] = t2 - t1, ms[2] = t3 - t2, ms[3] = t3 - t0;
        return true;
    }
    void ncxv_f32_to_bf16(const float* a, bf16* b, size_t cnt);
};

namespace {
__global__ void k_f32_to_bf16(const float* __restrict__ a, bf16* __restrict__ b, size_t cnt) {
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < cnt; i += (size_t)gridDim.x * blockDim.x)
        b[i] = __float2bfloat16_rn(a[i]);
}
}  // namespace
void GpuVision::ncxv_f32_to_bf16(const float* a, bf16* b, size_t cnt) { k_f32_to_bf16<<<grid_for(cnt), 256, 0, st>>>(a, b, cnt); }

// ------------------------------------------------------------------------------------------------
// front end
// ------------------------------------------------------------------------------------------------
struct NcxVisionImpl {
    bool gpu = false;
    bool ondemand_gpu = false;
    bool warm_keep = false;
    std::string pack_path;
    size_t est_weight_bytes = 0;
    uint8_t* borrow_base = nullptr;
    size_t borrow_bytes = 0;
    bool borrow_strict = false;
    std::unique_ptr<GpuVision> g;
    std::unique_ptr<ncxv::CpuVision> c;
};

NcxVision::NcxVision() {}
NcxVision::~NcxVision() {}

bool NcxVision::prepare_ondemand(const std::string& vision_pack, bool allow_gpu, std::string& err) {
    err.clear();
    impl.reset(new NcxVisionImpl());
    impl->pack_path = vision_pack;
    ncx::Pack pk;
    if (!pk.open(vision_pack, err)) {
        impl.reset();
        return false;
    }
    if (!pk.find("vision_encoder.patch_conv.weight")) {
        err = "not a Vision pack (no vision_encoder.patch_conv.weight): " + vision_pack;
        impl.reset();
        return false;
    }
    size_t wb = 0, max_elems = 0;
    for (const auto& t : pk.tensors) {
        wb += (size_t)((t.bytes + 255u) & ~uint64_t{255});
        max_elems = std::max<size_t>(max_elems, (size_t)t.numel());
    }
    // Include GpuVision decode scratch + cuBLAS workspace headroom.
    impl->est_weight_bytes = wb + max_elems * (fp32_activations ? 4u : 2u) + (128ull << 20);
    impl->gpu = allow_gpu;
    impl->ondemand_gpu = allow_gpu;
    impl->warm_keep = false;
    return true;
}

bool NcxVision::ensure_gpu_loaded(std::string& err) {
    err.clear();
    if (!impl || impl->pack_path.empty()) {
        err = "vision encoder not prepared";
        return false;
    }
    if (impl->g) return true;
    ncx::Pack pk;
    if (!pk.open(impl->pack_path, err)) return false;
    auto g = std::make_unique<GpuVision>();
    g->dev = cuda_device;
    g->fp32 = fp32_activations;
    g->tf32 = allow_tf32;
    g->arena_base = impl->borrow_base;
    g->arena_bytes = impl->borrow_bytes;
    g->strict_arena = impl->borrow_strict;
    if (!g->load(pk, err)) {
        (void)cudaGetLastError();
        return false;
    }
    // Preserve aligned arena footprint including 32 MiB cuBLAS/hipBLAS workspace + 16 MiB slack so
    // subsequent on-demand in-place borrows never under-size the arena and spill to cudaMalloc (#12592).
    impl->est_weight_bytes = g->arena_base ? (g->arena_off + (16ull << 20))
                                           : (g->weight_bytes + (48ull << 20));
    impl->g = std::move(g);
    impl->gpu = true;
    return true;
}

void NcxVision::set_borrow_arena(void* dev_ptr, size_t bytes, bool strict) {
    if (!impl) return;
    impl->borrow_base = static_cast<uint8_t*>(dev_ptr);
    impl->borrow_bytes = dev_ptr ? bytes : 0;
    impl->borrow_strict = (dev_ptr != nullptr) && strict;
}

size_t NcxVision::arena_act_capacity() const {
    if (!impl || !impl->gpu || !impl->g || !impl->g->arena_base) return 0;
    return (impl->g->arena_bytes > impl->g->arena_off) ? (impl->g->arena_bytes - impl->g->arena_off) : 0;
}

void NcxVision::unload_gpu() {
    if (impl) {
        if (impl->g) {
            impl->g.reset();
            (void)cudaGetLastError();
        }
        impl->borrow_base = nullptr;
        impl->borrow_bytes = 0;
        impl->borrow_strict = false;
    }
}

bool NcxVision::encode_cpu_fallback(const float* chw, int h, int w, std::vector<uint16_t>& out, int& grid_h, int& grid_w,
                                    std::string& err, const std::function<bool()>& cancel_fn) {
    err.clear();
    if (!impl || impl->pack_path.empty()) {
        err = "vision encoder not prepared";
        return false;
    }
    if (h <= 0 || w <= 0 || h % 28 || w % 28) {
        err = "image size must be a positive multiple of 28 (got " + std::to_string(h) + "x" + std::to_string(w) + ")";
        return false;
    }
    grid_h = h / 28, grid_w = w / 28;
    if (!impl->c) {
        ncx::Pack pk;
        if (!pk.open(impl->pack_path, err)) return false;
        auto cpu = std::make_unique<ncxv::CpuVision>();
        cpu->threads = threads;
        cpu->cap_70_default = true;
        cpu->round_bf16 = !fp32_activations;
        if (!cpu->load(pk, err)) return false;
        impl->c = std::move(cpu);
    }
    return impl->c->encode(chw, h, w, out, last_ms, err, cancel_fn);
}

bool NcxVision::is_ondemand_gpu() const { return impl && impl->ondemand_gpu; }
bool NcxVision::is_warm_keep() const { return impl && impl->warm_keep; }
void NcxVision::set_warm_keep(bool w) { if (impl) impl->warm_keep = w; }
size_t NcxVision::estimated_weight_bytes() const {
    if (!impl) return 0;
    if (impl->g) return impl->g->weight_bytes;
    return impl->est_weight_bytes;
}

bool NcxVision::load(const std::string& vision_pack, bool use_gpu, std::string& err) {
    err.clear();
    impl.reset(new NcxVisionImpl());
    impl->pack_path = vision_pack;
    ncx::Pack pk;
    if (!pk.open(vision_pack, err)) {
        impl.reset();
        return false;
    }
    if (!pk.find("vision_encoder.patch_conv.weight")) {
        err = "not a Vision pack (no vision_encoder.patch_conv.weight): " + vision_pack;
        impl.reset();
        return false;
    }
    size_t tot_w = 0, max_elems = 0;
    for (const auto& t : pk.tensors) {
        tot_w += (size_t)t.bytes;
        max_elems = std::max<size_t>(max_elems, (size_t)t.numel());
    }
    impl->est_weight_bytes = tot_w + max_elems * (fp32_activations ? 4u : 2u) + (128ull << 20);
    impl->gpu = use_gpu;
    impl->ondemand_gpu = false;
    impl->warm_keep = use_gpu;
    if (use_gpu) {
        impl->g.reset(new GpuVision());
        impl->g->dev = cuda_device;
        impl->g->fp32 = fp32_activations;
        impl->g->tf32 = allow_tf32;
        if (!impl->g->load(pk, err)) {
            (void)cudaGetLastError();
            impl.reset();
            return false;
        }
        impl->est_weight_bytes = impl->g->weight_bytes;
    } else {
        impl->c.reset(new ncxv::CpuVision());
        impl->c->threads = threads;
        impl->c->cap_70_default = true;
        impl->c->round_bf16 = !fp32_activations;
        if (!impl->c->load(pk, err)) {
            impl.reset();
            return false;
        }
    }
    return true;
}

void NcxVision::release_scratch() {
    if (impl && impl->g) impl->g->release_act();
}

bool NcxVision::encode(const float* chw, int h, int w, std::vector<uint16_t>& out, int& grid_h, int& grid_w, std::string& err,
                       const std::function<bool()>& cancel_fn) {
    err.clear();
    if (!impl) {
        err = "vision encoder not loaded";
        return false;
    }
    if (h <= 0 || w <= 0 || h % 28 || w % 28) {
        err = "image size must be a positive multiple of 28 (got " + std::to_string(h) + "x" + std::to_string(w) + ")";
        return false;
    }
    grid_h = h / 28, grid_w = w / 28;
    if (!impl->gpu) {
        if (!impl->c) return encode_cpu_fallback(chw, h, w, out, grid_h, grid_w, err, cancel_fn);
        return impl->c->encode(chw, h, w, out, last_ms, err, cancel_fn);
    }
    if (!impl->g) {
        if (!ensure_gpu_loaded(err)) {
            (void)cudaGetLastError();
            const bool no_cpu_fb = std::getenv("NCX_VISION_NO_CPU_FALLBACK") && std::atoi(std::getenv("NCX_VISION_NO_CPU_FALLBACK")) != 0;
            if (!no_cpu_fb && (err.find("out of memory") != std::string::npos || err.find("CUDA:") != std::string::npos)) {
                std::fprintf(stderr, "[ncx] GPU vision weight load OOM/unavailable (%s); falling back to CPU vision (70%% cap) for %dx%d\n", err.c_str(), w, h);
                std::string cerr;
                if (encode_cpu_fallback(chw, h, w, out, grid_h, grid_w, cerr, cancel_fn)) { err.clear(); return true; }
                err = cerr;
            }
            return false;
        }
    }
    if (impl->g->encode(chw, h, w, out, last_ms, err, cancel_fn)) return true;
    (void)cudaGetLastError();  // Issue #11586: never leave a sticky CUDA/HIP error after vision failure
    if (err == "cancelled") return false;
    // Issue #11378: automatic CPU fallback (70% thread cap) if GPU vision OOMs on a large image (disable via NCX_VISION_NO_CPU_FALLBACK=1)
    const bool no_cpu_fb = std::getenv("NCX_VISION_NO_CPU_FALLBACK") && std::atoi(std::getenv("NCX_VISION_NO_CPU_FALLBACK")) != 0;
    if (!no_cpu_fb && (err.find("out of memory") != std::string::npos || err.find("CUDA:") != std::string::npos) && !impl->pack_path.empty()) {
        impl->g->release_act();
        std::fprintf(stderr, "[ncx] GPU vision OOM (%s); falling back to CPU vision (70%% cap) for %dx%d\n", err.c_str(), w, h);
        std::string cerr;
        if (encode_cpu_fallback(chw, h, w, out, grid_h, grid_w, cerr, cancel_fn)) {
            err.clear();
            return true;
        }
        err = cerr;
    }
    return false;
}

size_t NcxVision::vram_bytes() const {
    if (!impl || !impl->gpu || !impl->g) return 0;
    return impl->g->weight_bytes + impl->g->act_bytes;
}
size_t NcxVision::ram_bytes() const {
    if (!impl || !impl->c) return 0;
    return impl->c->ram_bytes();
}
bool NcxVision::on_gpu() const { return impl && impl->gpu; }
size_t NcxVision::scratch_bytes_for(int h, int w) const {
    if (!impl || !impl->gpu) return 0;
    if (h <= 0 || w <= 0 || h % 28 || w % 28) return 0;
#if defined(STRATA_USE_HIP)
    if (fp32_activations && attn_wmma_device(cuda_device))
        return GpuVision::small_bytes((h / 14) * (w / 14));
#endif
    return GpuVision::estimate_act_bytes(h, w, fp32_activations ? sizeof(float) : sizeof(bf16));
}
size_t NcxVision::scratch_bytes_held() const {
    if (!impl || !impl->gpu || !impl->g) return 0;
    return impl->g->act_bytes;
}

bool ncx_vision_pick_gpu(const std::string& mode, int dev, std::string* why) {
    if (mode == "cpu") {
        if (why) *why = "forced cpu";
        return false;
    }
    int nd = 0;
    if (cudaGetDeviceCount(&nd) != cudaSuccess || nd <= dev) {
        cudaGetLastError();
        if (why) *why = "no CUDA device -> cpu";
        return false;
    }
    if (mode == "gpu") {
        if (why) *why = "forced gpu";
        return true;
    }
    cudaDeviceProp pr;
    if (cudaGetDeviceProperties(&pr, dev) != cudaSuccess) {
        if (why) *why = "cannot query device -> cpu";
        return false;
    }
    const double gib = (double)pr.totalGlobalMem / (1024.0 * 1024.0 * 1024.0);
    // Universal ALL-GPU Dynamic Elastic Vision (v0.2.47): ALL GPUs (6-96 GB + UMA) run GPU Vision on demand
    // with 0 MiB idle VRAM and immediate post-encode release; CPU fallback (70% cap) activates only on OOM or --vision-mode cpu.
    if (why) {
        char b[192];
        std::snprintf(b, sizeof b, "%s %.1f GiB%s -> gpu (dynamic elastic)", pr.name, gib, pr.integrated ? " (integrated/UMA)" : "");
        *why = b;
    }
    return true;
}

void ncx_vision_image_tokens(int grid_h, int grid_w, std::vector<int>& ids, std::vector<int>& emb_row) {
    ids.clear();
    emb_row.clear();
    for (int r = 0; r < grid_h; ++r) {
        for (int c = 0; c < grid_w; ++c) {
            ids.push_back(10);
            emb_row.push_back(r * grid_w + c);
        }
        ids.push_back(r + 1 == grid_h ? 13 : 12);
        emb_row.push_back(-1);
    }
}

bool ncx_vision_attention_check(int dev, double* worst, std::string* why) {
#if defined(STRATA_USE_HIP)
    int nd = 0;
    if (cudaGetDeviceCount(&nd) != cudaSuccess || nd <= dev || !attn_wmma_device(dev)) {
        (void)cudaGetLastError();
        *why = "no RDNA3/RDNA4 device";
        return false;
    }
    // one patch more than two of the kernel's groups, packed in two parts, and scores that grow with the key: every block brings a new maximum
    const int n = 257, D = 2048, wp = 16, np = (int)attn_rows(n), cut = 128;
    const size_t cnt = (size_t)n * D, pk = (size_t)np * D;
    std::vector<float> x[3], y(cnt);
    uint32_t s = 1;
    auto rnd = [&] { s = s * 1664525u + 1013904223u; return (float)(int32_t)s / 2147483648.0f; };
    for (auto& t : x) t.resize(cnt);
    for (size_t i = 0; i < cnt; ++i) x[0][i] = rnd() + 0.2f, x[1][i] = 2.0f * rnd() + 0.01f * (float)(i / D), x[2][i] = 3.0f * rnd();
    float fr[64];
    for (int j = 0; j < 64; ++j) fr[j] = 1.0f / std::pow(10000.0f, (float)(2 * j) / 128.0f);
    const float scale = 1.0f / std::sqrt(128.0f);
    float *d = nullptr, *dfr = nullptr;
    _Float16* t = nullptr;
    cudaStream_t st = nullptr;
    bool ok = cudaSetDevice(dev) == cudaSuccess && cudaMalloc((void**)&d, cnt * 4) == cudaSuccess && cudaMalloc((void**)&t, 3 * attn_pack_bytes(n)) == cudaSuccess &&
              cudaMalloc((void**)&dfr, sizeof fr) == cudaSuccess && cudaMemcpy(dfr, fr, sizeof fr, cudaMemcpyHostToDevice) == cudaSuccess && cudaStreamCreate(&st) == cudaSuccess;
    for (int i = 0; ok && i < 3; ++i) {
        ok = cudaMemcpy(d, x[i].data(), cnt * 4, cudaMemcpyHostToDevice) == cudaSuccess;
        k_attn_pack<<<dim3(cut, 16), 128, 0, st>>>(d, 0, n, np, wp, i < 2 ? dfr : nullptr, t + i * pk);
        k_attn_pack<<<dim3(np - cut, 16), 128, 0, st>>>(d + (size_t)cut * D, cut, n, np, wp, i < 2 ? dfr : nullptr, t + i * pk);
        ok = ok && cudaStreamSynchronize(st) == cudaSuccess;
    }
    if (ok) {
        k_attn_wmma<<<dim3(np / 128, 16), 256, 0, st>>>(t, t + pk, t + 2 * pk, n, np, scale, d);
        ok = cudaStreamSynchronize(st) == cudaSuccess && cudaMemcpy(y.data(), d, cnt * 4, cudaMemcpyDeviceToHost) == cudaSuccess && cudaGetLastError() == cudaSuccess;
    }
    *worst = 0;
    std::vector<double> p((size_t)n);
    for (int i = 0; ok && i < 2; ++i)   // the RoPE of k_rope
        for (int r = 0; r < n; ++r)
            for (int j = 0; j < 1024; ++j) {
                const int c = j & 63;
                const double g = (c < 32 ? r / wp : r % wp) * (double)(c < 32 ? fr[2 * c] : fr[2 * (c - 32) + 1]);
                float* e = &x[i][(size_t)r * D + 2 * j];
                const double a = e[0], b = e[1];
                e[0] = (float)(a * std::cos(g) - b * std::sin(g)), e[1] = (float)(a * std::sin(g) + b * std::cos(g));
            }
    for (int h = 0; ok && h < 16; ++h)
        for (int r = 0; r < n; ++r) {
            double mx = -1e300, sum = 0;
            for (int j = 0; j < n; ++j) {
                double a = 0;
                for (int c = 0; c < 128; ++c) a += (double)x[0][(size_t)r * D + h * 128 + c] * x[1][(size_t)j * D + h * 128 + c];
                mx = std::max(mx, p[(size_t)j] = a * scale);
            }
            for (double& v : p) sum += v = std::exp(v - mx);
            for (int c = 0; c < 128; ++c) {
                double a = 0;
                for (int j = 0; j < n; ++j) a += p[(size_t)j] * x[2][(size_t)j * D + h * 128 + c];
                *worst = std::max(*worst, std::fabs(a / sum - y[(size_t)r * D + h * 128 + c]));
            }
        }
    for (void* m : {(void*)d, (void*)t, (void*)dfr})
        if (m) cudaFree(m);
    if (st) cudaStreamDestroy(st);
    if (!ok) *worst = 1e300, *why = "device error";
    return true;
#else
    (void)dev, (void)worst;
    *why = "not a HIP build";
    return false;
#endif
}
