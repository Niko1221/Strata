// ncx_vision.cu - GPU path of the Pixtral vision encoder + the NcxVision front end (see ncx_vision.hpp).
// S8_K matrices stay int8 + per-64 scales in VRAM (launch_relayout_s8) and are dequantised with the inverse FWHT128
// (launch_dequant_q8) into one BF16 scratch right before their cuBLAS GEMM; BF16 matrices are uploaded as they are.
#include "ncx_vision.hpp"

#include "ncx_kernels.hpp"
#include "ncx_pack.hpp"
#include "ncx_vision_cpu.hpp"

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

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

__device__ __forceinline__ float rbf(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }

// patches [n, 588]: element c*196 + ky*14 + kx of patch (py, px); pixels rounded to bf16 (img.to(bf16))
__global__ void k_im2col(const float* __restrict__ img, int h, int w, int wp, bf16* __restrict__ out) {
    const int p = blockIdx.x;
    const int py = p / wp, px = p % wp;
    for (int e = threadIdx.x; e < 588; e += blockDim.x) {
        const int c = e / 196, r = e % 196, ky = r / 14, kx = r % 14;
        out[(size_t)p * 588 + e] = __float2bfloat16_rn(img[((size_t)c * h + py * 14 + ky) * w + px * 14 + kx]);
    }
}

// y = bf16(x * rsqrt(mean(x^2) + eps) * w), one block (256) per row
__global__ void k_rmsnorm(const bf16* __restrict__ x, const float* __restrict__ w, int D, float eps, bf16* __restrict__ y) {
    const size_t r = blockIdx.x;
    const bf16* xr = x + r * D;
    float ss = 0.f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        const float v = __bfloat162float(xr[i]);
        ss += v * v;
    }
    __shared__ float red[32];
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = ss;
    __syncthreads();
    if (threadIdx.x < 32) {
        float t = threadIdx.x < (blockDim.x >> 5) ? red[threadIdx.x] : 0.f;
        for (int o = 16; o > 0; o >>= 1) t += __shfl_xor_sync(0xffffffffu, t, o);
        if (threadIdx.x == 0) red[0] = t;
    }
    __syncthreads();
    const float inv = rsqrtf(red[0] / (float)D + eps);
    for (int i = threadIdx.x; i < D; i += blockDim.x) y[r * D + i] = __float2bfloat16_rn(__bfloat162float(xr[i]) * inv * w[i]);
}

// 2D RoPE in place on [n, 16*128]: pair i < 32 uses row * f[2i], i >= 32 uses col * f[2(i-32)+1]
__global__ void k_rope(bf16* __restrict__ t, int n, int wp, const float* __restrict__ fr) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;  // over n * 16 * 64
    if (idx >= n * 1024) return;
    const int p = idx >> 10, hh = (idx >> 6) & 15, i = idx & 63;
    const float pos = i < 32 ? (float)(p / wp) : (float)(p % wp);
    const float ang = pos * (i < 32 ? fr[2 * i] : fr[2 * (i - 32) + 1]);
    float s, c;
    sincosf(ang, &s, &c);
    bf16* e = t + (size_t)p * 2048 + hh * 128 + 2 * i;
    const float a = __bfloat162float(e[0]), b = __bfloat162float(e[1]);
    e[0] = __float2bfloat16_rn(a * c - b * s);
    e[1] = __float2bfloat16_rn(a * s + b * c);
}

// P[row] = bf16(softmax(scale * S[row])), one block (256) per row of length n
__global__ void k_softmax(const float* __restrict__ S, int n, float scale, bf16* __restrict__ P) {
    const size_t r = blockIdx.x;
    const float* s = S + r * n;
    __shared__ float red[32];
    float mx = -INFINITY;
    for (int j = threadIdx.x; j < n; j += blockDim.x) mx = fmaxf(mx, s[j] * scale);
    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = mx;
    __syncthreads();
    if (threadIdx.x < 32) {
        float t = threadIdx.x < (blockDim.x >> 5) ? red[threadIdx.x] : -INFINITY;
        for (int o = 16; o > 0; o >>= 1) t = fmaxf(t, __shfl_xor_sync(0xffffffffu, t, o));
        if (threadIdx.x == 0) red[0] = t;
    }
    __syncthreads();
    mx = red[0];
    __syncthreads();
    float l = 0.f;
    for (int j = threadIdx.x; j < n; j += blockDim.x) l += expf(s[j] * scale - mx);
    for (int o = 16; o > 0; o >>= 1) l += __shfl_xor_sync(0xffffffffu, l, o);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = l;
    __syncthreads();
    if (threadIdx.x < 32) {
        float t = threadIdx.x < (blockDim.x >> 5) ? red[threadIdx.x] : 0.f;
        for (int o = 16; o > 0; o >>= 1) t += __shfl_xor_sync(0xffffffffu, t, o);
        if (threadIdx.x == 0) red[0] = t;
    }
    __syncthreads();
    const float il = 1.0f / red[0];
    for (int j = threadIdx.x; j < n; j += blockDim.x) P[r * n + j] = __float2bfloat16_rn(expf(s[j] * scale - mx) * il);
}

__global__ void k_add(bf16* __restrict__ h, const bf16* __restrict__ y, size_t cnt) {
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < cnt; i += (size_t)gridDim.x * blockDim.x)
        h[i] = __float2bfloat16_rn(__bfloat162float(h[i]) + __bfloat162float(y[i]));
}

__global__ void k_swiglu(bf16* __restrict__ a, const bf16* __restrict__ b, size_t cnt) {
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < cnt; i += (size_t)gridDim.x * blockDim.x) {
        const float x = __bfloat162float(a[i]);
        const float sl = rbf(x / (1.0f + expf(-x)));
        a[i] = __float2bfloat16_rn(sl * __bfloat162float(b[i]));
    }
}

__global__ void k_gelu(bf16* __restrict__ a, size_t cnt) {
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < cnt; i += (size_t)gridDim.x * blockDim.x) {
        const float x = __bfloat162float(a[i]);
        a[i] = __float2bfloat16_rn(0.5f * x * (1.0f + tanhf(0.7978845608028654f * (x + 0.044715f * x * x * x))));
    }
}

// F.unfold(kernel 2, stride 2) of [hp, wp, D] -> [gh*gw, 4D], column c*4 + ky*2 + kx
__global__ void k_unfold(const bf16* __restrict__ x, int wp, int gw, int D, bf16* __restrict__ out) {
    const int l = blockIdx.x;
    const int i = l / gw, j = l % gw;
    for (int e = threadIdx.x; e < 4 * D; e += blockDim.x) {
        const int c = e >> 2, ky = (e >> 1) & 1, kx = e & 1;
        out[(size_t)l * 4 * D + e] = x[((size_t)(2 * i + ky) * wp + 2 * j + kx) * D + c];
    }
}

inline unsigned grid_for(size_t cnt) { return (unsigned)std::min<size_t>((cnt + 255) / 256, 65535 * 4); }

double now_ms() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

}  // namespace

// ------------------------------------------------------------------------------------------------
// GPU encoder
// ------------------------------------------------------------------------------------------------
struct GpuVision {
    struct QMat {
        int8_t* q = nullptr;
        float* s = nullptr;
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
    cudaStream_t st = nullptr;
    cublasHandle_t cb = nullptr;
    std::vector<void*> allocs;
    size_t weight_bytes = 0, scratch_bytes = 0;
    BMat patch, merger, w_in, w_out;
    float *ln_pre = nullptr, *pre_mm = nullptr, *d_fr = nullptr;
    std::vector<Layer> layers;
    bf16* wscr = nullptr;  // dequantised weight scratch (largest S8_K matrix)
    size_t wscr_elems = 0;
    // activations (grown on demand)
    int cap_n = 0;
    void* act = nullptr;
    size_t act_bytes = 0;

    ~GpuVision() {
        if (dev >= 0) cudaSetDevice(dev);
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
        uint8_t* stage = nullptr;
        size_t stage_cap = 0;
        auto get = [&](const std::string& name) -> const ncx::Tensor* {
            const ncx::Tensor* t = pk.find(name);
            if (!t && err.empty()) err = "vision pack: missing tensor " + name;
            return t;
        };
        auto f32 = [&](const std::string& name, float** dst) -> bool {
            const ncx::Tensor* t = get(name);
            if (!t) return false;
            if (t->code != ncx::C_F32) {
                err = "vision pack: " + name + " is not F32";
                return false;
            }
            if (!dalloc((void**)dst, t->bytes, err)) return false;
            VCK(cudaMemcpy(*dst, pk.ptr(*t), t->bytes, cudaMemcpyHostToDevice));
            return true;
        };
        auto bmat = [&](const std::string& name, BMat& m) -> bool {
            const ncx::Tensor* t = get(name);
            if (!t) return false;
            if (t->code != ncx::C_BF16) {
                err = "vision pack: " + name + " is not BF16";
                return false;
            }
            m.N = (int)t->shape[0];
            m.K = (int)(t->numel() / m.N);
            if (!dalloc((void**)&m.w, t->bytes, err)) return false;
            VCK(cudaMemcpy(m.w, pk.ptr(*t), t->bytes, cudaMemcpyHostToDevice));
            return true;
        };
        auto qmat = [&](const std::string& name, QMat& m) -> bool {
            const ncx::Tensor* t = get(name);
            if (!t) return false;
            if (t->code != ncx::C_S8_K) {
                err = "vision pack: " + name + " is not S8_K";
                return false;
            }
            m.N = (int)t->shape[0];
            m.K = (int)t->shape[1];
            m.fwht = t->fwht;
            const size_t n = (size_t)m.N * m.K, nsb = n / 256;
            if (n % 256 || m.K % 128 || t->bytes != nsb * 262) {
                err = "vision pack: " + name + " has an unexpected S8_K size";
                return false;
            }
            if (t->bytes > stage_cap) {
                if (stage) cudaFree(stage);
                stage = nullptr;
                VCK(cudaMalloc((void**)&stage, t->bytes));
                stage_cap = t->bytes;
            }
            if (!dalloc((void**)&m.q, n, err)) return false;
            if (!dalloc((void**)&m.s, n / 64 * 4, err)) return false;
            VCK(cudaMemcpyAsync(stage, pk.ptr(*t), t->bytes, cudaMemcpyHostToDevice, st));
            ncx::launch_relayout_s8(stage, nsb, m.q, m.s, st);
            VCK(cudaGetLastError());
            wscr_elems = std::max(wscr_elems, n);
            return true;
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
        cudaStreamSynchronize(st);
        if (stage) cudaFree(stage);
        if (!ok) return false;
        if (patch.N != 2048 || patch.K != 588 || merger.K != 8192 || w_in.N != 3072 || w_out.N != 3072) {
            err = "vision pack: unexpected projector shapes";
            return false;
        }
        if (!dalloc((void**)&wscr, wscr_elems * 2, err)) return false;
        float fr[64];
        for (int j = 0; j < 64; ++j) fr[j] = 1.0f / std::pow(10000.0f, (float)(2 * j) / 128.0f);
        if (!dalloc((void**)&d_fr, sizeof(fr), err)) return false;
        VCK(cudaMemcpy(d_fr, fr, sizeof(fr), cudaMemcpyHostToDevice));
        VCK(cudaGetLastError());
        return true;
    }

    // Y[M, N] = X[M, K] W^T, bf16 in/out, fp32 accumulate
    bool gemm(const bf16* W, int N, int K, const bf16* X, int M, size_t ldx, bf16* Y, std::string& err) {
        const float one = 1.f, zero = 0.f;
        VCB(cublasGemmEx(cb, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &one, W, CUDA_R_16BF, K, X, CUDA_R_16BF, (int)ldx, &zero, Y,
                         CUDA_R_16BF, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
        return true;
    }
    bool qlinear(const QMat& m, const bf16* X, int M, bf16* Y, std::string& err) {
        ncx::launch_dequant_q8(m.q, m.s, m.N, m.K, m.fwht, wscr, st);
        return gemm(wscr, m.N, m.K, X, M, (size_t)m.K, Y, err);
    }

    bool encode(const float* chw, int h, int w, std::vector<uint16_t>& out, double ms[4], std::string& err) {
        VCK(cudaSetDevice(dev));
        const int hp = h / 14, wp = w / 14, n = hp * wp, D = 2048, FF = 6144;
        const int gh = hp / 2, gw = wp / 2, nt = gh * gw;
        const float eps = 1e-5f;
        // attention score chunk: heads per pass so that S (fp32) + P (bf16) stay under ~1 GiB
        const size_t nn = (size_t)n * n;
        int hc = (int)std::max<size_t>(1, std::min<size_t>(16, (size_t)(1ull << 30) / (nn * 6)));
        while (16 % hc) --hc;
        // activation layout
        const size_t img_b = (size_t)3 * h * w * 4, pt_b = (size_t)n * 588 * 2, nd = (size_t)n * D * 2, nf = (size_t)n * FF * 2;
        const size_t s_b = nn * hc * 4, p_b = nn * hc * 2;
        const size_t unf_b = (size_t)nt * 4 * D * 2, o3 = (size_t)nt * 3072 * 2;
        size_t off = 0;
        auto take = [&](size_t b) {
            size_t o = off;
            off += (b + 255) / 256 * 256;
            return o;
        };
        const size_t o_img = take(img_b), o_pt = take(pt_b), o_hid = take(nd), o_xn = take(nd), o_q = take(nd), o_k = take(nd),
                     o_v = take(nd), o_ao = take(nd), o_a = take(nf), o_b = take(nf), o_s = take(s_b), o_p = take(p_b),
                     o_unf = take(unf_b), o_mg = take((size_t)nt * D * 2), o_ai = take(o3), o_yo = take(o3);
        if (off > act_bytes) {
            if (act) cudaFree(act);
            act = nullptr;
            act_bytes = 0;
            VCK(cudaMalloc(&act, off));
            act_bytes = off;
        }
        scratch_bytes = act_bytes + wscr_elems * 2;
        uint8_t* base = (uint8_t*)act;
        float* d_img = (float*)(base + o_img);
        bf16 *pt = (bf16*)(base + o_pt), *hid = (bf16*)(base + o_hid), *xn = (bf16*)(base + o_xn), *q = (bf16*)(base + o_q),
             *k = (bf16*)(base + o_k), *v = (bf16*)(base + o_v), *ao = (bf16*)(base + o_ao), *a = (bf16*)(base + o_a),
             *b = (bf16*)(base + o_b), *P = (bf16*)(base + o_p), *unf = (bf16*)(base + o_unf), *mg = (bf16*)(base + o_mg),
             *ai = (bf16*)(base + o_ai), *yo = (bf16*)(base + o_yo);
        float* S = (float*)(base + o_s);

        const double t0 = now_ms();
        VCK(cudaMemcpyAsync(d_img, chw, img_b, cudaMemcpyHostToDevice, st));
        k_im2col<<<n, 128, 0, st>>>(d_img, h, w, wp, pt);
        if (!gemm(patch.w, 2048, 588, pt, n, 588, a, err)) return false;
        k_rmsnorm<<<n, 256, 0, st>>>(a, ln_pre, D, eps, hid);
        VCK(cudaGetLastError());
        VCK(cudaStreamSynchronize(st));
        const double t1 = now_ms();
        const float scale = 1.0f / std::sqrt(128.0f), one = 1.f, zero = 0.f;
        const unsigned g_nd = grid_for((size_t)n * D), g_nf = grid_for((size_t)n * FF);
        for (const Layer& L : layers) {
            k_rmsnorm<<<n, 256, 0, st>>>(hid, L.attn_norm, D, eps, xn);
            if (!qlinear(L.wq, xn, n, q, err) || !qlinear(L.wk, xn, n, k, err) || !qlinear(L.wv, xn, n, v, err)) return false;
            k_rope<<<(n * 1024 + 255) / 256, 256, 0, st>>>(q, n, wp, d_fr);
            k_rope<<<(n * 1024 + 255) / 256, 256, 0, st>>>(k, n, wp, d_fr);
            for (int h0 = 0; h0 < 16; h0 += hc) {
                VCB(cublasGemmStridedBatchedEx(cb, CUBLAS_OP_T, CUBLAS_OP_N, n, n, 128, &one, k + h0 * 128, CUDA_R_16BF, 2048, 128,
                                               q + h0 * 128, CUDA_R_16BF, 2048, 128, &zero, S, CUDA_R_32F, n, (long long)nn, hc,
                                               CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
                k_softmax<<<(unsigned)(n * hc), 256, 0, st>>>(S, n, scale, P);
                VCB(cublasGemmStridedBatchedEx(cb, CUBLAS_OP_N, CUBLAS_OP_N, 128, n, n, &one, v + h0 * 128, CUDA_R_16BF, 2048, 128, P,
                                               CUDA_R_16BF, n, (long long)nn, &zero, ao + h0 * 128, CUDA_R_16BF, 2048, 128, hc,
                                               CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
            }
            if (!qlinear(L.wo, ao, n, q, err)) return false;
            k_add<<<g_nd, 256, 0, st>>>(hid, q, (size_t)n * D);
            k_rmsnorm<<<n, 256, 0, st>>>(hid, L.ffn_norm, D, eps, xn);
            if (!qlinear(L.w1, xn, n, a, err) || !qlinear(L.w3, xn, n, b, err)) return false;
            k_swiglu<<<g_nf, 256, 0, st>>>(a, b, (size_t)n * FF);
            if (!qlinear(L.w2, a, n, q, err)) return false;
            k_add<<<g_nd, 256, 0, st>>>(hid, q, (size_t)n * D);
        }
        VCK(cudaGetLastError());
        VCK(cudaStreamSynchronize(st));
        const double t2 = now_ms();
        k_rmsnorm<<<n, 256, 0, st>>>(hid, pre_mm, D, eps, xn);
        k_unfold<<<nt, 256, 0, st>>>(xn, wp, gw, D, unf);
        if (!gemm(merger.w, 2048, 8192, unf, nt, 8192, mg, err)) return false;
        if (!gemm(w_in.w, 3072, 2048, mg, nt, 2048, ai, err)) return false;
        k_gelu<<<grid_for((size_t)nt * 3072), 256, 0, st>>>(ai, (size_t)nt * 3072);
        if (!gemm(w_out.w, 3072, 3072, ai, nt, 3072, yo, err)) return false;
        out.resize((size_t)nt * 3072);
        VCK(cudaMemcpyAsync(out.data(), yo, out.size() * 2, cudaMemcpyDeviceToHost, st));
        VCK(cudaStreamSynchronize(st));
        VCK(cudaGetLastError());
        const double t3 = now_ms();
        ms[0] = t1 - t0, ms[1] = t2 - t1, ms[2] = t3 - t2, ms[3] = t3 - t0;
        return true;
    }
};

// ------------------------------------------------------------------------------------------------
// front end
// ------------------------------------------------------------------------------------------------
struct NcxVisionImpl {
    bool gpu = false;
    std::unique_ptr<GpuVision> g;
    std::unique_ptr<ncxv::CpuVision> c;
};

NcxVision::NcxVision() {}
NcxVision::~NcxVision() {}

bool NcxVision::load(const std::string& vision_pack, bool use_gpu, std::string& err) {
    err.clear();
    impl.reset(new NcxVisionImpl());
    ncx::Pack pk;
    if (!pk.open(vision_pack, err)) return false;
    if (!pk.find("vision_encoder.patch_conv.weight")) {
        err = "not a Vision pack (no vision_encoder.patch_conv.weight): " + vision_pack;
        return false;
    }
    impl->gpu = use_gpu;
    if (use_gpu) {
        impl->g.reset(new GpuVision());
        impl->g->dev = cuda_device;
        if (!impl->g->load(pk, err)) {
            impl.reset();
            return false;
        }
    } else {
        impl->c.reset(new ncxv::CpuVision());
        impl->c->threads = threads;
        if (!impl->c->load(pk, err)) {
            impl.reset();
            return false;
        }
    }
    return true;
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
