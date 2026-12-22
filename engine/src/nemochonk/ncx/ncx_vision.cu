// ncx_vision.cu - GPU path of the Pixtral vision encoder + the NcxVision front end (see ncx_vision.hpp).
// S8_K matrices stay in VRAM in the pack's own encoding (262 B per 256 weights) and are decoded with the inverse
// FWHT128 (launch_decode_bf16 / launch_decode_f32 of ncx_kernels) into one scratch right before their cuBLAS GEMM;
// BF16 matrices are uploaded as they are.  Activations are bf16 (reference numerics) or fp32 (precise mode).
#include "ncx_vision.hpp"

#include "ncx_kernels.hpp"
#include "ncx_pack.hpp"
#include "ncx_vision_cpu.hpp"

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

inline unsigned grid_for(size_t cnt) { return (unsigned)std::min<size_t>((cnt + 255) / 256, 65535 * 4); }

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

    ~GpuVision() {
        cudaSetDevice(dev);
        for (void* p : allocs) cudaFree(p);
        if (act) cudaFree(act);
        if (cb) cublasDestroy(cb);
        if (st) cudaStreamDestroy(st);
    }
    bool dalloc(void** p, size_t bytes, std::string& err) {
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
        auto qmat = [&](const std::string& name, QMat& m) -> bool {
            const ncx::Tensor* t = get(name, ncx::C_S8_K);
            if (!t) return false;
            m.N = (int)t->shape[0];
            m.K = (int)t->shape[1];
            m.fwht = t->fwht;
            const size_t n = (size_t)m.N * m.K;
            if (n % 256 || m.K % 128 || t->bytes != n / 256 * 262) {
                err = "vision pack: " + name + " has an unexpected S8_K size";
                return false;
            }
            wscr_elems = std::max(wscr_elems, n);
            return upload(t, (void**)&m.raw);
        };
        bool ok = bmat("vision_encoder.patch_conv.weight", patch) && f32("vision_encoder.ln_pre.weight", &ln_pre);
        layers.resize(30);
        for (int l = 0; ok && l < 30; ++l) {
            const std::string p = "vision_encoder.transformer.layers." + std::to_string(l) + ".";
            Layer& L = layers[(size_t)l];
            ok = f32(p + "attention_norm.weight", &L.attn_norm) && f32(p + "ffn_norm.weight", &L.ffn_norm) &&
                 qmat(p + "attention.wq.weight", L.wq) && qmat(p + "attention.wk.weight", L.wk) &&
                 qmat(p + "attention.wv.weight", L.wv) && qmat(p + "attention.wo.weight", L.wo) &&
                 qmat(p + "feed_forward.w1.weight", L.w1) && qmat(p + "feed_forward.w2.weight", L.w2) &&
                 qmat(p + "feed_forward.w3.weight", L.w3);
        }
        ok = ok && f32("pre_mm_projector_norm.weight", &pre_mm) && bmat("patch_merger.merging_layer.weight", merger) &&
             bmat("vision_language_adapter.w_in.weight", w_in) && bmat("vision_language_adapter.w_out.weight", w_out);
        if (!ok) return false;
        if (patch.N != 2048 || patch.K != 588 || merger.K != 8192 || w_in.N != 3072 || w_out.N != 3072) {
            err = "vision pack: unexpected projector shapes";
            return false;
        }
        if (!dalloc(&wscr, wscr_elems * (fp32 ? 4 : 2), err)) return false;
        float fr[64];
        for (int j = 0; j < 64; ++j) fr[j] = 1.0f / std::pow(10000.0f, (float)(2 * j) / 128.0f);
        if (!dalloc((void**)&d_fr, sizeof(fr), err)) return false;
        VCK(cudaMemcpy(d_fr, fr, sizeof(fr), cudaMemcpyHostToDevice));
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

    bool encode(const float* chw, int h, int w, std::vector<uint16_t>& out, double ms[4], std::string& err) {
        return fp32 ? encode_t<float>(chw, h, w, out, ms, err) : encode_t<bf16>(chw, h, w, out, ms, err);
    }

    template <typename T>
    bool encode_t(const float* chw, int h, int w, std::vector<uint16_t>& out, double ms[4], std::string& err) {
        VCK(cudaSetDevice(dev));
        const int hp = h / 14, wp = w / 14, n = hp * wp, D = 2048, FF = 6144;
        const int gh = hp / 2, gw = wp / 2, nt = gh * gw;
        const float eps = 1e-5f;
        const size_t E = sizeof(T);
        // attention score chunk: heads per pass so that S (fp32) + P stay under ~1 GiB
        const size_t nn = (size_t)n * n;
        int hc = (int)std::max<size_t>(1, std::min<size_t>(16, (size_t)(1ull << 30) / (nn * (4 + E))));
        while (16 % hc) --hc;
        size_t off = 0;
        auto take = [&](size_t b) {
            size_t o = off;
            off += (b + 255) / 256 * 256;
            return o;
        };
        const size_t nd = (size_t)n * D * E, nf = (size_t)n * FF * E;
        const size_t o_img = take((size_t)3 * h * w * 4), o_pt = take((size_t)n * 588 * E), o_hid = take(nd), o_xn = take(nd),
                     o_q = take(nd), o_k = take(nd), o_v = take(nd), o_ao = take(nd), o_a = take(nf), o_b = take(nf),
                     o_s = take(nn * hc * 4), o_p = take(nn * hc * E), o_unf = take((size_t)nt * 4 * D * E),
                     o_mg = take((size_t)nt * D * E), o_ai = take((size_t)nt * 3072 * E), o_yo = take((size_t)nt * 3072 * E),
                     o_ob = take((size_t)nt * 3072 * 2);
        if (off > act_bytes) {
            if (act) cudaFree(act);
            act = nullptr;
            act_bytes = 0;
            VCK(cudaMalloc(&act, off));
            act_bytes = off;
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
        for (const Layer& L : layers) {
            k_rmsnorm<T><<<n, 256, 0, st>>>(hid, L.attn_norm, D, eps, xn);
            if (!qlinear<T>(L.wq, xn, n, q, err) || !qlinear<T>(L.wk, xn, n, k, err) || !qlinear<T>(L.wv, xn, n, v, err)) return false;
            k_rope<T><<<(n * 1024 + 255) / 256, 256, 0, st>>>(q, n, wp, d_fr);
            k_rope<T><<<(n * 1024 + 255) / 256, 256, 0, st>>>(k, n, wp, d_fr);
            for (int h0 = 0; h0 < 16; h0 += hc) {
                VCB(cublasGemmStridedBatchedEx(cb, CUBLAS_OP_T, CUBLAS_OP_N, n, n, 128, &one, k + h0 * 128, dt, 2048, 128, q + h0 * 128,
                                               dt, 2048, 128, &zero, S, CUDA_R_32F, n, (long long)nn, hc, ctype(),
                                               CUBLAS_GEMM_DEFAULT));
                k_softmax<T><<<(unsigned)(n * hc), 256, 0, st>>>(S, n, scale, P);
                VCB(cublasGemmStridedBatchedEx(cb, CUBLAS_OP_N, CUBLAS_OP_N, 128, n, n, &one, v + h0 * 128, dt, 2048, 128, P, dt, n,
                                               (long long)nn, &zero, ao + h0 * 128, dt, 2048, 128, hc, ctype(),
                                               CUBLAS_GEMM_DEFAULT));
            }
            if (!qlinear<T>(L.wo, ao, n, q, err)) return false;
            k_add<T><<<g_nd, 256, 0, st>>>(hid, q, (size_t)n * D);
            k_rmsnorm<T><<<n, 256, 0, st>>>(hid, L.ffn_norm, D, eps, xn);
            if (!qlinear<T>(L.w1, xn, n, a, err) || !qlinear<T>(L.w3, xn, n, b, err)) return false;
            k_swiglu<T><<<g_nf, 256, 0, st>>>(a, b, (size_t)n * FF);
            if (!qlinear<T>(L.w2, a, n, q, err)) return false;
            k_add<T><<<g_nd, 256, 0, st>>>(hid, q, (size_t)n * D);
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
    ncx::Pack pk;
    std::unique_ptr<GpuVision> g;
    std::unique_ptr<ncxv::CpuVision> c;
    uint8_t* h_stage_pin = nullptr;
    size_t h_stage_cap = 0;
    cudaEvent_t stage_ev[2] = {nullptr, nullptr};
    bool stage_ev_ready = false;

    ~NcxVisionImpl() {
        if (stage_ev_ready) {
            for (int i = 0; i < 2; ++i) {
                if (stage_ev[i]) (void)cudaEventDestroy(stage_ev[i]);
                stage_ev[i] = nullptr;
            }
            stage_ev_ready = false;
        }
        if (h_stage_pin) { (void)cudaFreeHost(h_stage_pin); h_stage_pin = nullptr; h_stage_cap = 0; }
    }
};

namespace {
struct BorrowVisionLayout {
    size_t max_raw_bytes = 0, max_w_elems = 0;
    int hp = 0, wp = 0, n = 0, gh = 0, gw = 0, nt = 0, hc = 1;
    size_t E = 4, nn = 0, total = 0;
    size_t o_fr = 0, o_norm = 0, o_raw = 0, o_wscr = 0, o_img = 0, o_pt = 0, o_hid = 0, o_xn = 0;
    size_t o_q = 0, o_k = 0, o_v = 0, o_ao = 0, o_a = 0, o_b = 0, o_s = 0, o_p = 0;
    size_t o_unf = 0, o_mg = 0, o_ai = 0, o_yo = 0, o_ob = 0;
};

static bool build_borrow_layout(const ncx::Pack& pk, int h, int w, bool fp32_act, BorrowVisionLayout& lo) {
    if (!pk.map || h <= 0 || w <= 0 || (h % 28) != 0 || (w % 28) != 0) return false;
    lo = BorrowVisionLayout{};
    for (const auto& t : pk.tensors) {
        if (t.code == ncx::C_S8_K || t.code == ncx::C_BF16) {
            lo.max_raw_bytes = std::max<size_t>(lo.max_raw_bytes, (size_t)t.bytes);
            lo.max_w_elems = std::max<size_t>(lo.max_w_elems, (size_t)t.numel());
        }
    }
    if (lo.max_raw_bytes == 0 || lo.max_w_elems == 0) return false;
    constexpr int D = 2048, FF = 6144;
    lo.hp = h / 14; lo.wp = w / 14; lo.n = lo.hp * lo.wp;
    lo.gh = lo.hp / 2; lo.gw = lo.wp / 2; lo.nt = lo.gh * lo.gw;
    lo.E = fp32_act ? 4 : 2;
    lo.nn = (size_t)lo.n * (size_t)lo.n;
    lo.hc = (int)std::max<size_t>(1, std::min<size_t>(16, (size_t)(256ull << 20) / std::max<size_t>(1, lo.nn * (4 + lo.E))));
    while (16 % lo.hc) --lo.hc;
    size_t off = 0;
    auto take = [&](size_t b) { const size_t o = off; off += (b + 255) / 256 * 256; return o; };
    const size_t nd = (size_t)lo.n * D * lo.E, nf = (size_t)lo.n * FF * lo.E;
    lo.o_fr = take(64 * 4); lo.o_norm = take(8192 * 4);
    lo.o_raw = take(lo.max_raw_bytes); lo.o_wscr = take(lo.max_w_elems * lo.E);
    lo.o_img = take((size_t)3 * h * w * 4); lo.o_pt = take((size_t)lo.n * 588 * lo.E);
    lo.o_hid = take(nd); lo.o_xn = take(nd); lo.o_q = take(nd); lo.o_k = take(nd);
    lo.o_v = take(nd); lo.o_ao = take(nd); lo.o_a = take(nf); lo.o_b = take(nf);
    lo.o_s = take(lo.nn * (size_t)lo.hc * 4); lo.o_p = take(lo.nn * (size_t)lo.hc * lo.E);
    lo.o_unf = take((size_t)lo.nt * 4 * D * lo.E); lo.o_mg = take((size_t)lo.nt * D * lo.E);
    lo.o_ai = take((size_t)lo.nt * 3072 * lo.E); lo.o_yo = take((size_t)lo.nt * 3072 * lo.E);
    lo.o_ob = take((size_t)lo.nt * 3072 * 2);
    lo.total = off + 4096;
    return true;
}

struct CublasStreamGuard {
    cublasHandle_t cb = nullptr;
    cudaStream_t prev = nullptr;
    bool restore = false;
    CublasStreamGuard(cublasHandle_t h, cudaStream_t s) : cb(h) {
#if !defined(STRATA_USE_HIP)
        if (cb && cublasGetStream(cb, &prev) == CUBLAS_STATUS_SUCCESS) restore = true;
#endif
        if (cb) (void)cublasSetStream(cb, s);
    }
    ~CublasStreamGuard() { if (restore && cb) (void)cublasSetStream(cb, prev); }
};

template <typename T>
static bool encode_borrowed_t(NcxVisionImpl& impl, const BorrowVisionLayout& lo, bool allow_tf32,
                              const float* chw, int h, int w, void* d_arena, cudaStream_t st, cublasHandle_t cb,
                              std::vector<uint16_t>& out, double ms[4], std::string& err) {
    const ncx::Pack& pk = impl.pk;
    const size_t stage_need = std::max<size_t>({lo.max_raw_bytes, (size_t)3 * h * w * 4, 34ull << 20});
    if (!impl.h_stage_pin || impl.h_stage_cap < stage_need) {
        if (impl.h_stage_pin) { (void)cudaFreeHost(impl.h_stage_pin); impl.h_stage_pin = nullptr; impl.h_stage_cap = 0; }
        cudaError_t rc = cudaMallocHost((void**)&impl.h_stage_pin, 2 * stage_need);
        if (rc != cudaSuccess) {
            impl.h_stage_pin = nullptr; (void)cudaGetLastError();
            err = std::string("CUDA: borrowed vision staging alloc failed: ") + cudaGetErrorString(rc);
            return false;
        }
        impl.h_stage_cap = stage_need;
    }
    if (!impl.stage_ev_ready) {
        for (int i = 0; i < 2; ++i) {
            cudaError_t rc = cudaEventCreateWithFlags(&impl.stage_ev[i], cudaEventDisableTiming);
            if (rc != cudaSuccess) {
                if (i > 0 && impl.stage_ev[0]) (void)cudaEventDestroy(impl.stage_ev[0]);
                impl.stage_ev[0] = impl.stage_ev[1] = nullptr; (void)cudaGetLastError();
                err = std::string("CUDA: borrowed vision event init failed: ") + cudaGetErrorString(rc);
                return false;
            }
        }
        impl.stage_ev_ready = true;
    }

    int si = 0;
    bool ev_used[2] = {false, false};
    auto stage_upload = [&](const void* src, size_t bytes, void* dst) -> bool {
        if (bytes > impl.h_stage_cap) { err = "borrowed vision staging overflow"; return false; }
        if (ev_used[si]) VCK(cudaEventSynchronize(impl.stage_ev[si]));
        uint8_t* hb = impl.h_stage_pin + (size_t)si * impl.h_stage_cap;
        std::memcpy(hb, src, bytes);
        VCK(cudaMemcpyAsync(dst, hb, bytes, cudaMemcpyHostToDevice, st));
        VCK(cudaEventRecord(impl.stage_ev[si], st));
        ev_used[si] = true;
        si ^= 1;
        return true;
    };
    auto get_t = [&](const std::string& name, int code) -> const ncx::Tensor* {
        const ncx::Tensor* t = pk.find(name);
        if (!t) err = "vision pack: missing tensor " + name;
        else if (t->code != code) { err = "vision pack: " + name + " has format " + t->fmt; t = nullptr; }
        return t;
    };

    uint8_t* base = static_cast<uint8_t*>(d_arena);
    float* d_fr = reinterpret_cast<float*>(base + lo.o_fr);
    float* d_norm = reinterpret_cast<float*>(base + lo.o_norm);
    uint8_t* d_raw = base + lo.o_raw;
    void* wscr = base + lo.o_wscr;
    float* d_img = reinterpret_cast<float*>(base + lo.o_img);
    T *pt = reinterpret_cast<T*>(base + lo.o_pt), *hid = reinterpret_cast<T*>(base + lo.o_hid),
      *xn = reinterpret_cast<T*>(base + lo.o_xn), *q = reinterpret_cast<T*>(base + lo.o_q),
      *k = reinterpret_cast<T*>(base + lo.o_k), *v = reinterpret_cast<T*>(base + lo.o_v),
      *ao = reinterpret_cast<T*>(base + lo.o_ao), *a = reinterpret_cast<T*>(base + lo.o_a),
      *b = reinterpret_cast<T*>(base + lo.o_b), *P = reinterpret_cast<T*>(base + lo.o_p),
      *unf = reinterpret_cast<T*>(base + lo.o_unf), *mg = reinterpret_cast<T*>(base + lo.o_mg),
      *ai = reinterpret_cast<T*>(base + lo.o_ai), *yo = reinterpret_cast<T*>(base + lo.o_yo);
    float* S = reinterpret_cast<float*>(base + lo.o_s);
    bf16* ob = reinterpret_cast<bf16*>(base + lo.o_ob);

    const cublasComputeType_t ctype = (sizeof(T) == 4 && allow_tf32) ? CUBLAS_COMPUTE_32F_FAST_TF32 : CUBLAS_COMPUTE_32F;
    const cudaDataType_t dt = DT<T>::v;
    const float one = 1.f, zero = 0.f;
    auto gemm = [&](const T* W, int N, int K, const T* X, int M, size_t ldx, T* Y) -> bool {
        VCB(cublasGemmEx(cb, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &one, W, dt, K, X, dt, (int)ldx, &zero, Y, dt, N, ctype, CUBLAS_GEMM_DEFAULT));
        return true;
    };
    auto qlinear_stream = [&](const std::string& name, const T* X, int M, T* Y) -> bool {
        const ncx::Tensor* t = get_t(name, ncx::C_S8_K);
        if (!t) return false;
        const int N = (int)t->shape[0], K = (int)t->shape[1];
        if ((size_t)N * K % 256 || K % 128 || t->bytes != (size_t)N * K / 256 * 262) {
            err = "vision pack: " + name + " has an unexpected S8_K size"; return false;
        }
        if (!stage_upload(pk.ptr(*t), (size_t)t->bytes, d_raw)) return false;
        if (sizeof(T) == 2) ncx::launch_decode_bf16(ncx::C_S8_K, d_raw, N, K, t->fwht, nullptr, (bf16*)wscr, st);
        else ncx::launch_decode_f32(ncx::C_S8_K, d_raw, N, K, t->fwht, nullptr, (float*)wscr, st);
        return gemm((const T*)wscr, N, K, X, M, (size_t)K, Y);
    };
    auto blinear_stream = [&](const std::string& name, const T* X, int M, size_t ldx, T* Y) -> bool {
        const ncx::Tensor* t = get_t(name, ncx::C_BF16);
        if (!t) return false;
        const int N = (int)t->shape[0], K = (int)(t->numel() / N);
        if (!stage_upload(pk.ptr(*t), (size_t)t->bytes, d_raw)) return false;
        const T* wt = reinterpret_cast<const T*>(d_raw);
        if (sizeof(T) == 4) {
            const size_t cnt = (size_t)N * K;
            k_bf16_to_f32<<<grid_for(cnt), 256, 0, st>>>(reinterpret_cast<const bf16*>(d_raw), reinterpret_cast<float*>(wscr), cnt);
            wt = reinterpret_cast<const T*>(wscr);
        }
        return gemm(wt, N, K, X, M, ldx, Y);
    };
    auto norm_stream = [&](const std::string& name, const T* x, int rows, int D, float eps, T* y) -> bool {
        const ncx::Tensor* t = get_t(name, ncx::C_F32);
        if (!t) return false;
        if (t->bytes > 8192 * 4) { err = "vision pack: norm too large: " + name; return false; }
        if (!stage_upload(pk.ptr(*t), (size_t)t->bytes, d_norm)) return false;
        k_rmsnorm<T><<<rows, 256, 0, st>>>(x, d_norm, D, eps, y);
        return true;
    };

    CublasStreamGuard guard(cb, st);
    constexpr int D = 2048, FF = 6144;
    const float eps = 1e-5f;
    const int n = lo.n, wp = lo.wp, gw = lo.gw, nt = lo.nt, hc = lo.hc;
    const size_t nn = lo.nn;
    const double t0 = now_ms();
    float fr[64];
    for (int j = 0; j < 64; ++j) fr[j] = 1.0f / std::pow(10000.0f, (float)(2 * j) / 128.0f);
    if (!stage_upload(fr, sizeof(fr), d_fr) || !stage_upload(chw, (size_t)3 * h * w * 4, d_img)) return false;
    k_im2col<T><<<n, 128, 0, st>>>(d_img, h, w, wp, pt);
    if (!blinear_stream("vision_encoder.patch_conv.weight", pt, n, 588, a) ||
        !norm_stream("vision_encoder.ln_pre.weight", a, n, D, eps, hid)) return false;
    VCK(cudaGetLastError());
    VCK(cudaStreamSynchronize(st));
    const double t1 = now_ms();

    const float scale = 1.0f / std::sqrt(128.0f);
    const unsigned g_nd = grid_for((size_t)n * D), g_nf = grid_for((size_t)n * FF);
    for (int l = 0; l < 30; ++l) {
        const std::string p = "vision_encoder.transformer.layers." + std::to_string(l) + ".";
        if (!norm_stream(p + "attention_norm.weight", hid, n, D, eps, xn) ||
            !qlinear_stream(p + "attention.wq.weight", xn, n, q) ||
            !qlinear_stream(p + "attention.wk.weight", xn, n, k) ||
            !qlinear_stream(p + "attention.wv.weight", xn, n, v)) return false;
        k_rope<T><<<(n * 1024 + 255) / 256, 256, 0, st>>>(q, n, wp, d_fr);
        k_rope<T><<<(n * 1024 + 255) / 256, 256, 0, st>>>(k, n, wp, d_fr);
        for (int h0 = 0; h0 < 16; h0 += hc) {
            VCB(cublasGemmStridedBatchedEx(cb, CUBLAS_OP_T, CUBLAS_OP_N, n, n, 128, &one, k + h0 * 128, dt, 2048, 128, q + h0 * 128,
                                           dt, 2048, 128, &zero, S, CUDA_R_32F, n, (long long)nn, hc, ctype, CUBLAS_GEMM_DEFAULT));
            k_softmax<T><<<(unsigned)(n * hc), 256, 0, st>>>(S, n, scale, P);
            VCB(cublasGemmStridedBatchedEx(cb, CUBLAS_OP_N, CUBLAS_OP_N, 128, n, n, &one, v + h0 * 128, dt, 2048, 128, P, dt, n,
                                           (long long)nn, &zero, ao + h0 * 128, dt, 2048, 128, hc, ctype, CUBLAS_GEMM_DEFAULT));
        }
        if (!qlinear_stream(p + "attention.wo.weight", ao, n, q)) return false;
        k_add<T><<<g_nd, 256, 0, st>>>(hid, q, (size_t)n * D);
        if (!norm_stream(p + "ffn_norm.weight", hid, n, D, eps, xn) ||
            !qlinear_stream(p + "feed_forward.w1.weight", xn, n, a) ||
            !qlinear_stream(p + "feed_forward.w3.weight", xn, n, b)) return false;
        k_swiglu<T><<<g_nf, 256, 0, st>>>(a, b, (size_t)n * FF);
        if (!qlinear_stream(p + "feed_forward.w2.weight", a, n, q)) return false;
        k_add<T><<<g_nd, 256, 0, st>>>(hid, q, (size_t)n * D);
    }
    VCK(cudaGetLastError());
    VCK(cudaStreamSynchronize(st));
    const double t2 = now_ms();

    if (!norm_stream("pre_mm_projector_norm.weight", hid, n, D, eps, xn)) return false;
    k_unfold<T><<<nt, 256, 0, st>>>(xn, wp, gw, D, unf);
    if (!blinear_stream("patch_merger.merging_layer.weight", unf, nt, 8192, mg) ||
        !blinear_stream("vision_language_adapter.w_in.weight", mg, nt, 2048, ai)) return false;
    k_gelu<T><<<grid_for((size_t)nt * 3072), 256, 0, st>>>(ai, (size_t)nt * 3072);
    if (!blinear_stream("vision_language_adapter.w_out.weight", ai, nt, 3072, yo)) return false;
    const bf16* res = reinterpret_cast<const bf16*>(yo);
    if (sizeof(T) == 4) {
        k_f32_to_bf16<<<grid_for((size_t)nt * 3072), 256, 0, st>>>(reinterpret_cast<const float*>(yo), ob, (size_t)nt * 3072);
        res = ob;
    }
    out.resize((size_t)nt * 3072);
    VCK(cudaMemcpyAsync(out.data(), res, out.size() * 2, cudaMemcpyDeviceToHost, st));
    VCK(cudaStreamSynchronize(st));
    VCK(cudaGetLastError());
    const double t3 = now_ms();
    ms[0] = t1 - t0; ms[1] = t2 - t1; ms[2] = t3 - t2; ms[3] = t3 - t0;
    return true;
}
}  // namespace

NcxVision::NcxVision() {}
NcxVision::~NcxVision() {}

bool NcxVision::load(const std::string& vision_pack, bool use_gpu, std::string& err) {
    err.clear();
    impl.reset(new NcxVisionImpl());
    if (!impl->pk.open(vision_pack, err)) { impl.reset(); return false; }
    if (!impl->pk.find("vision_encoder.patch_conv.weight")) {
        err = "not a Vision pack (no vision_encoder.patch_conv.weight): " + vision_pack;
        impl.reset(); return false;
    }
    impl->gpu = use_gpu;
    if (use_gpu) {
        impl->g.reset(new GpuVision());
        impl->g->dev = cuda_device;
        impl->g->fp32 = fp32_activations;
        impl->g->tf32 = allow_tf32;
        if (!impl->g->load(impl->pk, err)) { impl.reset(); return false; }
    } else {
        impl->c.reset(new ncxv::CpuVision());
        impl->c->threads = threads;
        impl->c->round_bf16 = !fp32_activations;
        if (!impl->c->load(impl->pk, err)) { impl.reset(); return false; }
    }
    return true;
}

size_t NcxVision::gpu_borrow_need_bytes(int h, int w) const {
    if (!impl) return 0;
    BorrowVisionLayout lo;
    return build_borrow_layout(impl->pk, h, w, fp32_activations, lo) ? lo.total : 0;
}

bool NcxVision::encode_borrowed(const float* chw, int h, int w, void* d_arena, size_t arena_bytes, void* cuda_stream,
                                void* cublas_handle, std::vector<uint16_t>& out, int& grid_h, int& grid_w, std::string& err) {
    err.clear();
    if (!impl || !impl->pk.map) { err = "vision encoder not loaded"; return false; }
    BorrowVisionLayout lo;
    if (!build_borrow_layout(impl->pk, h, w, fp32_activations, lo)) {
        err = "invalid image size or vision pack for borrowed GPU encode"; return false;
    }
    if (!d_arena || !cuda_stream || !cublas_handle || lo.total > arena_bytes) {
        err = "borrowed GPU vision arena too small or null handle"; return false;
    }
    grid_h = lo.gh; grid_w = lo.gw;
    return fp32_activations ? encode_borrowed_t<float>(*impl, lo, allow_tf32, chw, h, w, d_arena, (cudaStream_t)cuda_stream, (cublasHandle_t)cublas_handle, out, last_ms, err)
                            : encode_borrowed_t<bf16>(*impl, lo, allow_tf32, chw, h, w, d_arena, (cudaStream_t)cuda_stream, (cublasHandle_t)cublas_handle, out, last_ms, err);
}

bool NcxVision::encode(const float* chw, int h, int w, std::vector<uint16_t>& out, int& grid_h, int& grid_w, std::string& err) {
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
    return impl->gpu ? impl->g->encode(chw, h, w, out, last_ms, err) : impl->c->encode(chw, h, w, out, last_ms, err);
}

size_t NcxVision::vram_bytes() const {
    if (!impl || !impl->gpu) return 0;
    return impl->g->weight_bytes + impl->g->act_bytes;
}
size_t NcxVision::ram_bytes() const {
    if (!impl) return 0;
    return impl->gpu ? 0 : impl->c->ram_bytes();
}
bool NcxVision::on_gpu() const { return impl && impl->gpu; }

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
    const bool g = pr.integrated || gib >= 22.0;
    if (why) {
        char b[160];
        std::snprintf(b, sizeof b, "%s %.1f GiB%s -> %s", pr.name, gib, pr.integrated ? " (integrated/UMA)" : "", g ? "gpu" : "cpu");
        *why = b;
    }
    return g;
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
