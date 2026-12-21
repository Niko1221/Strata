// engine/src/glimmer/glimmer_vision.cpp - Native CPU/RAM vision encoder for Muse-Glimmer 1.5 mmproj GGUF

#include "glimmer_vision.hpp"
#if defined(STRATA_VISION_CUDA)
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#endif

#define STB_IMAGE_IMPLEMENTATION
#define STBI_ONLY_PNG
#define STBI_ONLY_JPEG
#define STBI_ONLY_BMP
#include "../../third_party/stb/stb_image.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <unordered_map>
#if defined(__AVX2__)
#include <immintrin.h>
#endif

namespace strata::glimmer {
VisionGemm g_device_gemm = nullptr;   // set by the embedding engine: its own BF16 GEMM, no cuBLAS in this process
void GlimmerVision::set_gemm(VisionGemm fn) { g_device_gemm = fn; }

namespace {

inline float f16_to_f32(uint16_t h) {
    const uint32_t sign = (static_cast<uint32_t>(h) & 0x8000u) << 16;
    const uint32_t exp  = (static_cast<uint32_t>(h) >> 10) & 0x1Fu;
    const uint32_t mant = static_cast<uint32_t>(h) & 0x3FFu;
    uint32_t u = 0;
    if (exp == 0) {
        if (mant == 0) {
            u = sign;
        } else {
            uint32_t m = mant;
            int e = -14;
            while ((m & 0x400u) == 0) { m <<= 1; --e; }
            m &= 0x3FFu;
            u = sign | (static_cast<uint32_t>(e + 127) << 23) | (m << 13);
        }
    } else if (exp == 31) {
        u = sign | 0x7F800000u | (mant << 13);
    } else {
        u = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

inline float bf16_to_f32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

inline float gelu_f32(float x) {
    return 0.5f * x * (1.0f + std::erff(x * 0.70710678118654752440f));
}

inline size_t ggml_row_bytes(int type, int n_in) {
    if (n_in <= 0) return 0;
    switch (type) {
    case 0:  return static_cast<size_t>(n_in) * 4;              // F32
    case 1:  return static_cast<size_t>(n_in) * 2;              // F16
    case 30: return static_cast<size_t>(n_in) * 2;              // BF16
    case 3:  return ((n_in % 32) == 0) ? (static_cast<size_t>(n_in / 32) * 20) : 0; // Q4_1
    case 8:  return ((n_in % 32) == 0) ? (static_cast<size_t>(n_in / 32) * 34) : 0; // Q8_0
    default: return 0;
    }
}

#if defined(__AVX2__)
inline float hsum256(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    lo = _mm_add_ps(lo, hi);
    __m128 sh = _mm_movehdup_ps(lo);
    lo = _mm_add_ps(lo, sh);
    sh = _mm_movehl_ps(sh, lo);
    lo = _mm_add_ss(lo, sh);
    return _mm_cvtss_f32(lo);
}
#endif

float dot_row(int type, const uint8_t* wrow, const float* x, int n_in) {
    float acc = 0.0f;
#if defined(__AVX2__)
    if (type == 0) {
        __m256 vsum = _mm256_setzero_ps();
        const float* wf = reinterpret_cast<const float*>(wrow);
        int i = 0;
        for (; i + 7 < n_in; i += 8) {
            vsum = _mm256_fmadd_ps(_mm256_loadu_ps(wf + i), _mm256_loadu_ps(x + i), vsum);
        }
        acc = hsum256(vsum);
        for (; i < n_in; ++i) acc += wf[i] * x[i];
        return acc;
    } else if (type == 8) {
        const int nb = n_in >> 5;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = wrow + static_cast<size_t>(b) * 34;
            uint16_t dh;
            std::memcpy(&dh, blk, 2);
            const float d = f16_to_f32(dh);
            const __m128i q0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk + 2));
            const __m128i q1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk + 18));
            const float* xb = x + b * 32;
            __m256 s = _mm256_setzero_ps();
            s = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q0)), _mm256_loadu_ps(xb + 0), s);
            s = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q0, 8))), _mm256_loadu_ps(xb + 8), s);
            s = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q1)), _mm256_loadu_ps(xb + 16), s);
            s = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q1, 8))), _mm256_loadu_ps(xb + 24), s);
            acc += d * hsum256(s);
        }
        return acc;
    } else if (type == 3) {
        const __m128i mask0f = _mm_set1_epi8(0x0F);
        const int nb = n_in >> 5;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = wrow + static_cast<size_t>(b) * 20;
            uint16_t dh, mh;
            std::memcpy(&dh, blk, 2);
            std::memcpy(&mh, blk + 2, 2);
            const float d = f16_to_f32(dh);
            const float m = f16_to_f32(mh);
            const __m128i qb = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk + 4));
            const __m128i lo = _mm_and_si128(qb, mask0f);
            const __m128i hi = _mm_and_si128(_mm_srli_epi16(qb, 4), mask0f);
            const float* xb = x + b * 32;
            const __m256 x0 = _mm256_loadu_ps(xb + 0);
            const __m256 x1 = _mm256_loadu_ps(xb + 8);
            const __m256 x2 = _mm256_loadu_ps(xb + 16);
            const __m256 x3 = _mm256_loadu_ps(xb + 24);
            __m256 s = _mm256_setzero_ps();
            s = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(lo)), x0, s);
            s = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(lo, 8))), x1, s);
            s = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(hi)), x2, s);
            s = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(hi, 8))), x3, s);
            const __m256 sx = _mm256_add_ps(_mm256_add_ps(x0, x1), _mm256_add_ps(x2, x3));
            acc += d * hsum256(s) + m * hsum256(sx);
        }
        return acc;
    } else if (type == 30) {
        __m256 vsum = _mm256_setzero_ps();
        const uint16_t* wb = reinterpret_cast<const uint16_t*>(wrow);
        int i = 0;
        for (; i + 7 < n_in; i += 8) {
            const __m128i b16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(wb + i));
            const __m256i f32i = _mm256_slli_epi32(_mm256_cvtepu16_epi32(b16), 16);
            vsum = _mm256_fmadd_ps(_mm256_castsi256_ps(f32i), _mm256_loadu_ps(x + i), vsum);
        }
        acc = hsum256(vsum);
        for (; i < n_in; ++i) acc += bf16_to_f32(wb[i]) * x[i];
        return acc;
    }
#endif
    if (type == 0) {
        const float* wf = reinterpret_cast<const float*>(wrow);
        for (int i = 0; i < n_in; ++i) acc += wf[i] * x[i];
    } else if (type == 30) {
        const uint16_t* wb = reinterpret_cast<const uint16_t*>(wrow);
        for (int i = 0; i < n_in; ++i) acc += bf16_to_f32(wb[i]) * x[i];
    } else if (type == 1) {
        const uint16_t* wh = reinterpret_cast<const uint16_t*>(wrow);
        for (int i = 0; i < n_in; ++i) acc += f16_to_f32(wh[i]) * x[i];
    } else if (type == 8) {
        const int nb = n_in >> 5;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = wrow + static_cast<size_t>(b) * 34;
            uint16_t dh;
            std::memcpy(&dh, blk, 2);
            const float d = f16_to_f32(dh);
            const int8_t* qs = reinterpret_cast<const int8_t*>(blk + 2);
            const float* xb = x + b * 32;
            float s = 0.0f;
            for (int j = 0; j < 32; ++j) s += static_cast<float>(qs[j]) * xb[j];
            acc += d * s;
        }
    } else if (type == 3) {
        const int nb = n_in >> 5;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = wrow + static_cast<size_t>(b) * 20;
            uint16_t dh, mh;
            std::memcpy(&dh, blk, 2);
            std::memcpy(&mh, blk + 2, 2);
            const float d = f16_to_f32(dh);
            const float m = f16_to_f32(mh);
            const uint8_t* qs = blk + 4;
            const float* xb = x + b * 32;
            float s = 0.0f, sx = 0.0f;
            for (int j = 0; j < 16; ++j) {
                const uint8_t qb = qs[j];
                const float x0 = xb[j];
                const float x1 = xb[j + 16];
                s  += static_cast<float>(qb & 0xF) * x0 + static_cast<float>(qb >> 4) * x1;
                sx += x0 + x1;
            }
            acc += d * s + m * sx;
        }
    }
    return acc;
}

struct TensorInfo {
    std::vector<int64_t> dims;
    int type = 0;
    uint64_t offset = 0;
    size_t nbytes = 0;
};

struct RawTensor {
    const uint8_t* data = nullptr;
    int type = 0;
    int n_in = 0;
    int n_out = 0;
    size_t row_bytes = 0;
};

struct LayerWeights {
    RawTensor ln1_w, ln1_b, ln2_w, ln2_b;
    RawTensor q_w, q_b, k_w, k_b, v_w, v_b, out_w, out_b;
    RawTensor ffn_up_w, ffn_up_b, ffn_down_w, ffn_down_b;
};

#if defined(STRATA_VISION_CUDA)
// The projector's matrix products run on the card when the build carries CUDA: the BF16 weights upload
// once (half the f32 footprint) and a tiled kernel does the product against the float activations; the
// host adds the bias.  F16 tensors are rare and always take the host path.  Everything else in the
// encoder stays on the host; a GPU failure falls back to the CPU path rather than failing the request.
namespace gpu {
// The encoder's device staging buffers live for the process lifetime and are shared by every call, so
// one projector product or attention pass runs on the card at a time even if two encodes ever overlap.
std::mutex proj_mu;
// y[t][o] = sum_k x[t][k] * bf16_w[o][k], 32x32 output tiles with the K slices staged in shared.
__global__ void bf16_gemm_tiled(const __nv_bfloat16* W, const float* x, float* y, int K, int N, int T) {
    constexpr int TO = 32, TT = 32, TK = 32;
    __shared__ float sw[TO][TK];
    __shared__ float sx[TT][TK];
    const int o0 = blockIdx.y * TO, t0 = blockIdx.x * TT;
    const int r = threadIdx.x >> 5, l = threadIdx.x & 31;   // 8 warps: o-slice r/ r+8/... , lane over 32 o or t
    float acc[4] = {0, 0, 0, 0};                            // 4 outputs per thread: o = r + 8*i, t pair
    const int my_t = t0 + r + 24 * (l >> 3);                // unused shape guard below
    (void) my_t;
    for (int k0 = 0; k0 < K; k0 += TK) {
        for (int i = threadIdx.x; i < TO * TK; i += blockDim.x) {
            const int o = i / TK, kk = i % TK;
            sw[o][kk] = (o0 + o < N && k0 + kk < K) ? __bfloat162float(W[(size_t) (o0 + o) * K + k0 + kk]) : 0.f;
        }
        for (int i = threadIdx.x; i < TT * TK; i += blockDim.x) {
            const int t = i / TK, kk = i % TK;
            sx[t][kk] = (t0 + t < T && k0 + kk < K) ? x[(size_t) (t0 + t) * K + k0 + kk] : 0.f;
        }
        __syncthreads();
        for (int oi = 0; oi < 4; ++oi) {
            const int o = r + 8 * oi;
            for (int t = l; t < TT; t += 32) {   // each lane takes one t; replace with 2 accumulators below
            }
        }
        // 8 o per warp, 32 t lanes: thread (r, l) computes o = r + 8*o and t = l
        for (int oi = 0; oi < 4; ++oi) {
            const int o = r + 8 * oi;
            float a = 0.f;
            for (int kk = 0; kk < TK; ++kk) a += sw[o][kk] * sx[l][kk];
            acc[oi] += a;
        }
        __syncthreads();
    }
    for (int oi = 0; oi < 4; ++oi) {
        const int o = o0 + r + 8 * oi, t = t0 + (threadIdx.x & 31);
        if (o < N && t < T) y[(size_t) t * N + o] = acc[oi];
    }
}
// One encoder layer's multi-head attention: an 8-lane group owns one (head, query) and the lanes split
// the head slice, so a warp carries four queries.  K/V stream from global and stay in L1/L2 (a head's
// slice is 1.5 MB, more than shared holds), and the three passes - row max, sum of exp, weighted V -
// follow the CPU loop's order so the card's rows agree with the host reference to float rounding.
__global__ void __launch_bounds__(256) attn_heads_kernel(const float* __restrict__ Q, const float* __restrict__ K,
                                                         const float* __restrict__ V, float* __restrict__ O,
                                                         int P, int H, int D, float scale) {
    constexpr int LQ = 8, E = 16;   // lanes per query, values per lane (D <= 128)
    const int lane = threadIdx.x & (LQ - 1);
    const int t = blockIdx.x * ((int) blockDim.x / LQ) + (int) (threadIdx.x / LQ);
    const bool active = t < P;   // padding groups keep computing so every lane joins the shuffles
    const int tt = active ? t : 0;
    const int d0 = blockIdx.y * D;
    const float* qp = Q + (size_t) tt * H + d0;
    float q[E], o[E];
#pragma unroll
    for (int i = 0; i < E; ++i) {
        q[i] = (lane + LQ * i < D) ? qp[lane + LQ * i] : 0.f;
        o[i] = 0.f;
    }
    auto dot = [&](const float* row) {   // score of (query, row): lane partials, butterfly sum, scale
        float s = 0.f;
#pragma unroll
        for (int i = 0; i < E; ++i)
            if (lane + LQ * i < D) s += q[i] * row[lane + LQ * i];
#pragma unroll
        for (int off = LQ / 2; off; off >>= 1) s += __shfl_xor_sync(0xffffffffu, s, off, LQ);
        return s * scale;
    };
    float mx = -1e30f;
    for (int s = 0; s < P; ++s) { const float d = dot(K + (size_t) s * H + d0); if (d > mx) mx = d; }
    float sum = 0.f;
    for (int s = 0; s < P; ++s) sum += expf(dot(K + (size_t) s * H + d0) - mx);
    const float inv = (sum > 0.f) ? (1.0f / sum) : 0.0f;
    for (int s = 0; s < P; ++s) {
        const float w = expf(dot(K + (size_t) s * H + d0) - mx) * inv;
        const float* row = V + (size_t) s * H + d0;
#pragma unroll
        for (int i = 0; i < E; ++i)
            if (lane + LQ * i < D) o[i] += w * row[lane + LQ * i];
    }
    if (active) {
        float* op = O + (size_t) tt * H + d0;
#pragma unroll
        for (int i = 0; i < E; ++i)
            if (lane + LQ * i < D) op[lane + LQ * i] = o[i];
    }
}
bool use_gpu() {   // MUSE_VISION_CPU=1 keeps every projector product and the attention loop on the host
    static const bool on = [] { const char* e = std::getenv("MUSE_VISION_CPU"); return !(e && *e && *e != '0'); }();
    return on;
}
// Runs one layer's attention on the card.  Staging is kept and grown like the projector's, and any
// device failure returns false so the caller falls back to the host loop with attn_out still writable.
bool attention_heads(const float* q, const float* k, const float* v, float* out,
                     int P, int H, int D, int n_head, float scale) {
    if (P <= 0 || H <= 0 || D <= 0 || D > 8 * 16 || n_head <= 0 || n_head * D != H) return false;
    std::lock_guard<std::mutex> lock(proj_mu);
    static float *qd = nullptr, *kd = nullptr, *vd = nullptr, *od = nullptr;
    static size_t qcap = 0, kcap = 0, vcap = 0, ocap = 0;
    const size_t n = (size_t) P * H;
    auto grow = [](float*& p, size_t& cap, size_t need) -> bool {
        if (need <= cap) return true;
        if (p) cudaFree(p);
        p = nullptr; cap = 0;
        if (cudaMalloc(&p, need * sizeof(float)) != cudaSuccess) return false;
        cap = need;
        return true;
    };
    if (!grow(qd, qcap, n) || !grow(kd, kcap, n) || !grow(vd, vcap, n) || !grow(od, ocap, n)) return false;
    if (cudaMemcpy(qd, (const void*) q, n * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(kd, (const void*) k, n * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(vd, (const void*) v, n * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) return false;
    constexpr int LQ = 8, threads = 256, per_block = threads / LQ;
    attn_heads_kernel<<<dim3((P + per_block - 1) / per_block, n_head), threads>>>(qd, kd, vd, od, P, H, D, scale);
    return cudaMemcpy(out, od, n * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess;
}
}  // namespace gpu
#endif



// x_staged is a caller promise that x still holds the bytes the previous product staged on the card:
// true only for a linear_batch run back to back on the same untouched host buffer (q/k/v share one norm).
void linear_batch(const RawTensor& w, const float* bias, const float* x, float* y, int T, int n_threads,
                  bool x_staged = false) {
    (void) x_staged;
#if defined(STRATA_VISION_CUDA)
    static const bool use_gpu = gpu::use_gpu();
    if (use_gpu && w.type == 30 && w.row_bytes == (size_t) 2 * w.n_in && T > 0) {
        // Weights upload once and stay.  x/y staging buffers persist and grow to the largest product seen,
        // so no call pays cudaMalloc/cudaFree; consecutive products on the same host buffer keep the
        // activation on the card, and the blocking D2H copy that returns y is the only sync in the loop.
        std::lock_guard<std::mutex> lock(gpu::proj_mu);
        static std::unordered_map<const void*, __nv_bfloat16*> wcache;
        static float* xd = nullptr;
        static float* yd = nullptr;
        static size_t xcap = 0, ycap = 0;        // capacity in floats
        static const float* staged_x = nullptr;  // host buffer whose bytes xd currently holds
        static size_t staged_n = 0;
        auto wit = wcache.find(w.data);
        bool ok = wit != wcache.end();
        if (!ok) {
            __nv_bfloat16* d = nullptr;
            const size_t wn = (size_t) w.n_in * w.n_out;
            ok = cudaMalloc(&d, wn * 2) == cudaSuccess &&
                 cudaMemcpy(d, w.data, wn * 2, cudaMemcpyHostToDevice) == cudaSuccess;
            if (ok) wit = wcache.emplace(w.data, d).first;
            else if (d) cudaFree(d);
        }
        const size_t xn = (size_t) T * w.n_in, yn = (size_t) T * w.n_out;
        if (ok && xn > xcap) {
            if (xd) cudaFree(xd);
            xd = nullptr; xcap = 0; staged_x = nullptr; staged_n = 0;
            ok = cudaMalloc(&xd, xn * 4) == cudaSuccess;
            if (ok) xcap = xn;
        }
        if (ok && yn > ycap) {
            if (yd) cudaFree(yd);
            yd = nullptr; ycap = 0;
            ok = cudaMalloc(&yd, yn * 4) == cudaSuccess;
            if (ok) ycap = yn;
        }
        if (ok && !(x_staged && x == staged_x && xn == staged_n)) {
            ok = cudaMemcpy(xd, (const void*) x, xn * 4, cudaMemcpyHostToDevice) == cudaSuccess;
            if (ok) { staged_x = x; staged_n = xn; }
            else { staged_x = nullptr; staged_n = 0; }
        }
        if (ok) {
            gpu::bf16_gemm_tiled<<<dim3((T + 31) / 32, (w.n_out + 31) / 32), 256>>>(wit->second, xd, yd, w.n_in, w.n_out, T);
            ok = cudaMemcpy(y, yd, yn * 4, cudaMemcpyDeviceToHost) == cudaSuccess;
        }
        if (ok) {
            if (bias)
                for (int t = 0; t < T; ++t)
                    for (int o = 0; o < w.n_out; ++o) y[(size_t) t * w.n_out + o] += bias[o];
            return;
        }
        // A device failure drops to the CPU path with y still unwritten rather than half-answering.
    }
    // f16 weights have no device path: they fall through to the CPU loop below.
#endif
    const int N = w.n_out;
    const int K = w.n_in;
    if (T <= 0 || N <= 0) return;
    const int workers = std::max(1, std::min(n_threads, N));
    auto run_range = [&](int r0, int r1) {
        for (int n = r0; n < r1; ++n) {
            const uint8_t* wrow = w.data + static_cast<size_t>(n) * w.row_bytes;
            const float b = bias ? bias[n] : 0.0f;
            for (int t = 0; t < T; ++t) {
                y[static_cast<size_t>(t) * N + n] = dot_row(w.type, wrow, x + static_cast<size_t>(t) * K, K) + b;
            }
        }
    };
    if (workers <= 1) {
        run_range(0, N);
        return;
    }
    std::vector<std::thread> pool;
    pool.reserve(workers);
    const int per = (N + workers - 1) / workers;
    for (int i = 0; i < workers; ++i) {
        const int r0 = i * per;
        const int r1 = std::min(N, r0 + per);
        if (r0 < r1) pool.emplace_back(run_range, r0, r1);
    }
    for (auto& th : pool) th.join();
}

void layer_norm_batch(const float* x, const float* w, const float* b, float* y, int T, int H, float eps) {
    for (int t = 0; t < T; ++t) {
        const float* xr = x + static_cast<size_t>(t) * H;
        float* yr = y + static_cast<size_t>(t) * H;
        double mean = 0.0;
        for (int i = 0; i < H; ++i) mean += xr[i];
        mean /= static_cast<double>(H);
        double var = 0.0;
        for (int i = 0; i < H; ++i) {
            const double d = xr[i] - mean;
            var += d * d;
        }
        const float inv = 1.0f / std::sqrt(static_cast<float>(var / static_cast<double>(H)) + eps);
        for (int i = 0; i < H; ++i) {
            yr[i] = (xr[i] - static_cast<float>(mean)) * inv * w[i] + (b ? b[i] : 0.0f);
        }
    }
}

} // namespace

struct GlimmerVision::Impl {
    std::vector<uint8_t> file_buf;
    std::unordered_map<std::string, TensorInfo> tensors;
    uint64_t data_offset = 0;

    int image_size = 896;
    int patch_size = 14;
    int merge_size = 2;
    int n_embd = 1536;
    int n_ff = 8960;
    int n_layers = 50;
    int n_head = 16;
    int proj_dim = 6656;
    float eps = 1e-5f;
    float mean[3] = {0.5f, 0.5f, 0.5f};
    float std_v[3] = {0.5f, 0.5f, 0.5f};

    RawTensor patch_w0, patch_w1, pos_embd;
    RawTensor pre_ln_w, pre_ln_b, post_ln_w, post_ln_b;
    RawTensor mm0, mm1, mm2;
    std::vector<LayerWeights> layers;

    RawTensor get_tensor(const std::string& name, bool required = true) const {
        auto it = tensors.find(name);
        if (it == tensors.end()) {
            if (required) throw std::runtime_error("mmproj missing tensor: " + name);
            return RawTensor{};
        }
        const auto& ti = it->second;
        if (data_offset > file_buf.size() || ti.offset > file_buf.size() - data_offset) {
            throw std::runtime_error("mmproj tensor out of bounds: " + name);
        }
        const size_t avail = file_buf.size() - data_offset - ti.offset;
        RawTensor r;
        r.data = file_buf.data() + data_offset + ti.offset;
        r.type = ti.type;
        constexpr int64_t kMaxInt = static_cast<int64_t>(std::numeric_limits<int>::max());
        if (ti.dims.size() == 1) {
            if (ti.dims[0] <= 0 || ti.dims[0] > kMaxInt) {
                throw std::runtime_error("mmproj tensor has invalid shape: " + name);
            }
            r.n_in = static_cast<int>(ti.dims[0]);
            r.n_out = 1;
        } else if (ti.dims.size() >= 2) {
            if (ti.dims[0] <= 0 || ti.dims[0] > kMaxInt ||
                ti.dims[1] <= 0 || ti.dims[1] > kMaxInt) {
                throw std::runtime_error("mmproj tensor has invalid shape: " + name);
            }
            r.n_in = static_cast<int>(ti.dims[0]);
            r.n_out = static_cast<int>(ti.dims[1]);
        }
        r.row_bytes = ggml_row_bytes(r.type, r.n_in);
        if (r.n_in <= 0 || r.n_out <= 0) {
            throw std::runtime_error("mmproj tensor has invalid shape: " + name);
        }
        if (ti.dims.size() <= 2) {
            if (r.row_bytes == 0 || static_cast<size_t>(r.n_out) > avail / r.row_bytes) {
                throw std::runtime_error("mmproj tensor exceeds file bounds: " + name);
            }
        } else {
            if (r.row_bytes == 0) {
                throw std::runtime_error("mmproj tensor has unsupported type: " + name);
            }
            const size_t max_rows = avail / r.row_bytes;
            size_t n_rows = 1;
            for (size_t d = 1; d < ti.dims.size(); ++d) {
                if (ti.dims[d] <= 0) {
                    throw std::runtime_error("mmproj tensor has invalid shape: " + name);
                }
                const size_t dim = static_cast<size_t>(ti.dims[d]);
                if (dim > max_rows / n_rows) {
                    throw std::runtime_error("mmproj tensor exceeds file bounds: " + name);
                }
                n_rows *= dim;
            }
        }
        return r;
    }

    static const float* as_f32(const RawTensor& t, const std::string& label) {
        if (!t.data || t.type != 0) {
            throw std::runtime_error("mmproj expected F32 tensor for " + label +
                                     " (got type " + std::to_string(t.type) + ")");
        }
        return reinterpret_cast<const float*>(t.data);
    }

    const float* get_f32(const std::string& name) const {
        return as_f32(get_tensor(name), name);
    }
};

GlimmerVision::GlimmerVision() : impl_(std::make_unique<Impl>()) {}
GlimmerVision::~GlimmerVision() = default;

bool GlimmerVision::load(const std::string& mmproj_gguf, std::string& err) {
    auto next = std::make_unique<Impl>();

    FILE* raw_f = std::fopen(mmproj_gguf.c_str(), "rb");
    if (!raw_f) { err = "cannot open mmproj: " + mmproj_gguf; return false; }
    struct FileCloser { void operator()(FILE* p) const noexcept { if (p) std::fclose(p); } };
    std::unique_ptr<FILE, FileCloser> f_owner(raw_f);
    FILE* f = f_owner.get();
#ifdef _WIN32
    _fseeki64(f, 0, SEEK_END);
    const int64_t fsz = _ftelli64(f);
    _fseeki64(f, 0, SEEK_SET);
#else
    fseeko(f, 0, SEEK_END);
    const int64_t fsz = ftello(f);
    fseeko(f, 0, SEEK_SET);
#endif
    if (fsz <= 24) { err = "mmproj too small"; return false; }
    const size_t fsz_u = static_cast<size_t>(fsz);
    next->file_buf.resize(fsz_u);
    const size_t nread = std::fread(next->file_buf.data(), 1, fsz_u, f);
    f_owner.reset();
    if (nread != fsz_u) { err = "short read on mmproj"; return false; }

    size_t p = 0;
    auto rd_bytes = [&](void* dst, size_t n) -> bool {
        if (n > next->file_buf.size() - p) return false;
        std::memcpy(dst, next->file_buf.data() + p, n);
        p += n;
        return true;
    };
    auto rd_skip = [&](uint64_t n) -> bool {
        if (n > static_cast<uint64_t>(next->file_buf.size() - p)) return false;
        p += static_cast<size_t>(n);
        return true;
    };
    auto rd_u32 = [&](uint32_t& v) { return rd_bytes(&v, 4); };
    auto rd_i32 = [&](int32_t& v) { return rd_bytes(&v, 4); };
    auto rd_f32 = [&](float& v) { return rd_bytes(&v, 4); };
    auto rd_u64 = [&](uint64_t& v) { return rd_bytes(&v, 8); };
    auto rd_str = [&](std::string& s) -> bool {
        uint64_t n = 0;
        if (!rd_u64(n) || n > static_cast<uint64_t>(next->file_buf.size() - p)) return false;
        s.assign(reinterpret_cast<const char*>(next->file_buf.data() + p), static_cast<size_t>(n));
        p += static_cast<size_t>(n);
        return true;
    };
    auto val_sz = [](uint32_t ty) -> size_t {
        switch (ty) {
        case 0: case 1: case 7: return 1;
        case 2: case 3: return 2;
        case 4: case 5: case 6: return 4;
        case 10: case 11: case 12: return 8;
        default: return 0;
        }
    };

    char magic[4];
    uint32_t ver = 0;
    uint64_t nt = 0, nkv = 0;
    if (!rd_bytes(magic, 4) || std::memcmp(magic, "GGUF", 4) != 0 ||
        !rd_u32(ver) || !rd_u64(nt) || !rd_u64(nkv)) {
        err = "invalid GGUF header in mmproj";
        return false;
    }

    for (uint64_t i = 0; i < nkv; ++i) {
        std::string k;
        uint32_t ty = 0;
        if (!rd_str(k) || !rd_u32(ty)) { err = "truncated mmproj metadata"; return false; }
        if (ty == 8) {
            std::string s;
            if (!rd_str(s)) { err = "truncated mmproj string"; return false; }
        } else if (ty == 9) {
            uint32_t et = 0;
            uint64_t n = 0;
            if (!rd_u32(et) || !rd_u64(n)) { err = "truncated mmproj array"; return false; }
            if (et == 8) {
                for (uint64_t j = 0; j < n; ++j) {
                    std::string s;
                    if (!rd_str(s)) { err = "truncated mmproj string array"; return false; }
                }
            } else if (et == 6 && n == 3 && (k == "clip.vision.image_mean" || k == "clip.vision.image_std")) {
                float arr[3] = {};
                if (!rd_bytes(arr, 12)) { err = "truncated mmproj float array"; return false; }
                if (k == "clip.vision.image_mean") std::memcpy(next->mean, arr, 12);
                else std::memcpy(next->std_v, arr, 12);
            } else {
                const size_t esz = val_sz(et);
                if (esz == 0) { err = "unsupported mmproj array element type"; return false; }
                const size_t rem = next->file_buf.size() - p;
                if (n > static_cast<uint64_t>(rem / esz)) { err = "truncated mmproj array payload"; return false; }
                p += static_cast<size_t>(n) * esz;
            }
        } else if (ty == 4) {
            uint32_t v = 0;
            if (!rd_u32(v)) { err = "truncated mmproj u32"; return false; }
            if (k == "clip.vision.projection_dim") next->proj_dim = static_cast<int>(v);
            else if (k == "clip.vision.image_size") next->image_size = static_cast<int>(v);
            else if (k == "clip.vision.patch_size") next->patch_size = static_cast<int>(v);
            else if (k == "clip.vision.embedding_length") next->n_embd = static_cast<int>(v);
            else if (k == "clip.vision.feed_forward_length") next->n_ff = static_cast<int>(v);
            else if (k == "clip.vision.block_count") next->n_layers = static_cast<int>(v);
            else if (k == "clip.vision.attention.head_count") next->n_head = static_cast<int>(v);
            else if (k == "clip.vision.spatial_merge_size") next->merge_size = static_cast<int>(v);
        } else if (ty == 5) {
            int32_t v = 0;
            if (!rd_i32(v)) { err = "truncated mmproj i32"; return false; }
        } else if (ty == 6) {
            float v = 0.0f;
            if (!rd_f32(v)) { err = "truncated mmproj f32"; return false; }
            if (k == "clip.vision.attention.layer_norm_epsilon") next->eps = v;
        } else {
            const size_t esz = val_sz(ty);
            if (esz == 0 || !rd_skip(esz)) { err = "truncated or unsupported mmproj metadata value"; return false; }
        }
    }

    next->tensors.clear();
    for (uint64_t i = 0; i < nt; ++i) {
        std::string name;
        uint32_t nd = 0, tt = 0;
        uint64_t off = 0;
        if (!rd_str(name) || !rd_u32(nd)) { err = "truncated mmproj tensor info"; return false; }
        if (nd == 0 || nd > 4) { err = "mmproj invalid tensor rank"; return false; }
        const size_t rem = next->file_buf.size() - p;
        if (static_cast<uint64_t>(nd) > static_cast<uint64_t>(rem / 8u)) {
            err = "truncated mmproj tensor dims";
            return false;
        }
        TensorInfo ti;
        ti.dims.resize(nd);
        for (uint32_t d = 0; d < nd; ++d) {
            uint64_t dv = 0;
            if (!rd_u64(dv)) { err = "truncated mmproj tensor dim"; return false; }
            ti.dims[d] = static_cast<int64_t>(dv);
        }
        if (!rd_u32(tt) || !rd_u64(off)) { err = "truncated mmproj tensor footer"; return false; }
        ti.type = static_cast<int>(tt);
        ti.offset = off;
        next->tensors.emplace(std::move(name), std::move(ti));
    }

    // GGUF data section starts aligned to 32 bytes
    if (p > std::numeric_limits<size_t>::max() - 31u) { err = "mmproj data offset overflow"; return false; }
    next->data_offset = (static_cast<uint64_t>(p) + 31ULL) & ~31ULL;

    Impl* cur = next.get();
    try {
        constexpr int64_t kMaxDim = 65536;
        if (cur->image_size <= 0 || cur->image_size > kMaxDim ||
            cur->patch_size <= 0 || cur->patch_size > 1024 ||
            cur->merge_size <= 0 || cur->merge_size > 64 ||
            cur->n_embd <= 0 || cur->n_embd > kMaxDim ||
            cur->n_ff <= 0 || cur->n_ff > 262144 ||
            cur->n_layers <= 0 || cur->n_layers > 512 ||
            cur->n_head <= 0 || cur->n_head > 1024 ||
            cur->proj_dim <= 0 || cur->proj_dim > kMaxDim) {
            throw std::runtime_error("mmproj invalid vision geometry dimensions");
        }
        if ((cur->n_embd % cur->n_head) != 0) {
            throw std::runtime_error("mmproj embedding_length must be divisible by head_count");
        }
        const int head_dim = cur->n_embd / cur->n_head;
        if (head_dim <= 0 || (head_dim % 4) != 0) {
            throw std::runtime_error("mmproj head_dim must be positive and divisible by 4");
        }
        if (cur->patch_size > std::numeric_limits<int>::max() / cur->merge_size) {
            throw std::runtime_error("mmproj align overflow");
        }
        const int align = cur->patch_size * cur->merge_size;
        const int64_t max_grid = static_cast<int64_t>(cur->image_size) / cur->patch_size;
        if (max_grid <= 0 || max_grid > 1024 || max_grid * max_grid > (1LL << 20)) {
            throw std::runtime_error("mmproj patch grid exceeds safe limit");
        }
        if (static_cast<size_t>(cur->patch_size) >
            std::numeric_limits<size_t>::max() / (static_cast<size_t>(3) * cur->patch_size)) {
            throw std::runtime_error("mmproj patch element count overflow");
        }
        const size_t patch_k = static_cast<size_t>(3) * cur->patch_size * cur->patch_size;
        const int mm = cur->merge_size * cur->merge_size;
        if (static_cast<size_t>(mm) > std::numeric_limits<size_t>::max() / static_cast<size_t>(cur->n_embd)) {
            throw std::runtime_error("mmproj merged_dim overflow");
        }
        const int merged_dim = mm * cur->n_embd;

        auto elem_count = [&](const std::string& name, const RawTensor& t) -> size_t {
            auto it = cur->tensors.find(name);
            if (it == cur->tensors.end()) {
                throw std::runtime_error("mmproj missing tensor: " + name);
            }
            size_t total = 1;
            for (int64_t d : it->second.dims) {
                if (d <= 0) throw std::runtime_error("mmproj invalid dim in " + name);
                const size_t ds = static_cast<size_t>(d);
                if (ds > std::numeric_limits<size_t>::max() / total) {
                    throw std::runtime_error("mmproj tensor element count overflow: " + name);
                }
                total *= ds;
            }
            (void)t;
            return total;
        };
        auto check_vec = [&](const RawTensor& t, const std::string& name, int expected_len) {
            if (t.type != 0 || elem_count(name, t) != static_cast<size_t>(expected_len) ||
                t.n_in != expected_len || t.n_out != 1) {
                throw std::runtime_error("mmproj vector shape/type mismatch for " + name +
                                         " (expected F32[" + std::to_string(expected_len) + "])");
            }
        };
        auto check_mat = [&](const RawTensor& t, const std::string& name, int expected_in, int expected_out) {
            auto it = cur->tensors.find(name);
            if (it == cur->tensors.end() || it->second.dims.size() != 2 ||
                t.n_in != expected_in || t.n_out != expected_out || t.row_bytes == 0) {
                throw std::runtime_error("mmproj matrix shape/type mismatch for " + name +
                                         " (expected [" + std::to_string(expected_in) + ", " +
                                         std::to_string(expected_out) + "])");
            }
        };

        cur->patch_w0 = cur->get_tensor("v.patch_embd.weight");
        cur->patch_w1 = cur->get_tensor("v.patch_embd.weight.1", false);
        if (static_cast<size_t>(cur->n_embd) > std::numeric_limits<size_t>::max() / patch_k) {
            throw std::runtime_error("mmproj patch weight size overflow");
        }
        const size_t want_patch_elems = static_cast<size_t>(cur->n_embd) * patch_k;
        if (cur->patch_w0.type != 0 || elem_count("v.patch_embd.weight", cur->patch_w0) != want_patch_elems) {
            throw std::runtime_error("mmproj v.patch_embd.weight shape/type mismatch");
        }
        if (cur->patch_w1.data &&
            (cur->patch_w1.type != 0 || elem_count("v.patch_embd.weight.1", cur->patch_w1) != want_patch_elems)) {
            throw std::runtime_error("mmproj v.patch_embd.weight.1 shape/type mismatch");
        }
        if (cur->image_size < align * 8) {
            throw std::runtime_error("mmproj image_size too small for patch*merge*8");
        }

        cur->pos_embd = cur->get_tensor("v.position_embd.weight");
        {
            auto it = cur->tensors.find("v.position_embd.weight");
            if (it == cur->tensors.end() || it->second.dims.size() != 2 ||
                cur->pos_embd.type != 0 || cur->pos_embd.n_in != cur->n_embd) {
                throw std::runtime_error("mmproj v.position_embd.weight shape/type mismatch");
            }
            const int64_t pos_n = cur->pos_embd.n_out;
            const int64_t pos_g = static_cast<int64_t>(std::llround(std::sqrt(static_cast<double>(pos_n))));
            if (pos_g <= 0 || pos_g * pos_g != pos_n) {
                throw std::runtime_error("mmproj v.position_embd.weight row count is not an exact square: " +
                                         std::to_string(pos_n));
            }
        }

        cur->pre_ln_w = cur->get_tensor("v.pre_ln.weight");
        cur->pre_ln_b = cur->get_tensor("v.pre_ln.bias");
        cur->post_ln_w = cur->get_tensor("v.post_ln.weight");
        cur->post_ln_b = cur->get_tensor("v.post_ln.bias");
        check_vec(cur->pre_ln_w, "v.pre_ln.weight", cur->n_embd);
        check_vec(cur->pre_ln_b, "v.pre_ln.bias", cur->n_embd);
        check_vec(cur->post_ln_w, "v.post_ln.weight", cur->n_embd);
        check_vec(cur->post_ln_b, "v.post_ln.bias", cur->n_embd);

        cur->mm0 = cur->get_tensor("mm.0.weight");
        cur->mm1 = cur->get_tensor("mm.1.weight");
        cur->mm2 = cur->get_tensor("mm.2.weight");
        if (cur->mm0.n_in != merged_dim || cur->mm0.row_bytes == 0 ||
            cur->mm1.n_in != cur->mm0.n_out || cur->mm1.row_bytes == 0 ||
            cur->mm2.n_in != cur->mm1.n_out || cur->mm2.row_bytes == 0 ||
            cur->mm2.n_out != cur->proj_dim) {
            throw std::runtime_error("mmproj projector matrix dimension mismatch (mm.0/mm.1/mm.2)");
        }
        check_mat(cur->mm0, "mm.0.weight", merged_dim, cur->mm0.n_out);
        check_mat(cur->mm1, "mm.1.weight", cur->mm0.n_out, cur->mm1.n_out);
        check_mat(cur->mm2, "mm.2.weight", cur->mm1.n_out, cur->proj_dim);

        cur->layers.resize(cur->n_layers);
        for (int l = 0; l < cur->n_layers; ++l) {
            const std::string pfx = "v.blk." + std::to_string(l) + ".";
            auto& lw = cur->layers[l];
            lw.ln1_w = cur->get_tensor(pfx + "ln1.weight");
            lw.ln1_b = cur->get_tensor(pfx + "ln1.bias");
            lw.ln2_w = cur->get_tensor(pfx + "ln2.weight");
            lw.ln2_b = cur->get_tensor(pfx + "ln2.bias");
            lw.q_w = cur->get_tensor(pfx + "attn_q.weight");
            lw.q_b = cur->get_tensor(pfx + "attn_q.bias");
            lw.k_w = cur->get_tensor(pfx + "attn_k.weight");
            lw.k_b = cur->get_tensor(pfx + "attn_k.bias");
            lw.v_w = cur->get_tensor(pfx + "attn_v.weight");
            lw.v_b = cur->get_tensor(pfx + "attn_v.bias");
            lw.out_w = cur->get_tensor(pfx + "attn_out.weight");
            lw.out_b = cur->get_tensor(pfx + "attn_out.bias");
            lw.ffn_up_w = cur->get_tensor(pfx + "ffn_up.weight");
            lw.ffn_up_b = cur->get_tensor(pfx + "ffn_up.bias");
            lw.ffn_down_w = cur->get_tensor(pfx + "ffn_down.weight");
            lw.ffn_down_b = cur->get_tensor(pfx + "ffn_down.bias");
            check_vec(lw.ln1_w, pfx + "ln1.weight", cur->n_embd);
            check_vec(lw.ln1_b, pfx + "ln1.bias", cur->n_embd);
            check_vec(lw.ln2_w, pfx + "ln2.weight", cur->n_embd);
            check_vec(lw.ln2_b, pfx + "ln2.bias", cur->n_embd);
            check_mat(lw.q_w, pfx + "attn_q.weight", cur->n_embd, cur->n_embd);
            check_vec(lw.q_b, pfx + "attn_q.bias", cur->n_embd);
            check_mat(lw.k_w, pfx + "attn_k.weight", cur->n_embd, cur->n_embd);
            check_vec(lw.k_b, pfx + "attn_k.bias", cur->n_embd);
            check_mat(lw.v_w, pfx + "attn_v.weight", cur->n_embd, cur->n_embd);
            check_vec(lw.v_b, pfx + "attn_v.bias", cur->n_embd);
            check_mat(lw.out_w, pfx + "attn_out.weight", cur->n_embd, cur->n_embd);
            check_vec(lw.out_b, pfx + "attn_out.bias", cur->n_embd);
            check_mat(lw.ffn_up_w, pfx + "ffn_up.weight", cur->n_embd, cur->n_ff);
            check_vec(lw.ffn_up_b, pfx + "ffn_up.bias", cur->n_ff);
            check_mat(lw.ffn_down_w, pfx + "ffn_down.weight", cur->n_ff, cur->n_embd);
            check_vec(lw.ffn_down_b, pfx + "ffn_down.bias", cur->n_embd);
        }
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }

    impl_ = std::move(next);
    proj_dim_ = impl_->proj_dim;
    image_size_ = impl_->image_size;
    patch_size_ = impl_->patch_size;
    merge_size_ = impl_->merge_size;
    loaded_ = true;
    return true;
}

bool GlimmerVision::encode_image_file(const std::string& image_path, VisionImageResult& out, std::string& err) const {
    if (!loaded_) { err = "vision encoder not loaded"; return false; }

    int n_threads = std::max(1, static_cast<int>(std::thread::hardware_concurrency()));
    if (const char* lim = std::getenv("NCXV_THREADS")) {
        char* end = nullptr;
        const long v = std::strtol(lim, &end, 10);
        if (end == lim || *end != '\0' || v <= 0) {
            err = "NCXV_THREADS must be a positive integer";
            return false;
        }
        const long max_i = static_cast<long>(std::numeric_limits<int>::max());
        n_threads = std::min(n_threads, static_cast<int>(std::min(v, max_i)));
    }

    int img_w = 0, img_h = 0, img_c = 0;
    unsigned char* raw_ptr = stbi_load(image_path.c_str(), &img_w, &img_h, &img_c, 3);
    if (!raw_ptr) { err = "failed to decode image: " + image_path; return false; }
    std::unique_ptr<unsigned char, decltype(&stbi_image_free)> raw_owner(raw_ptr, &stbi_image_free);
    const unsigned char* raw = raw_owner.get();

    const int P = impl_->patch_size;
    const int H = impl_->n_embd;
    const int I = impl_->n_ff;
    const int n_head = impl_->n_head;
    const int head_dim = H / n_head;
    const int M = impl_->merge_size;
    const int align = P * M; // 28 for P=14, M=2
    const int64_t req64 = static_cast<int64_t>(std::max(img_w, img_h));
    const int64_t aligned_req = ((req64 + align - 1) / align) * align;
    const int64_t S64 = std::max<int64_t>(static_cast<int64_t>(align) * 8,
                                          std::min<int64_t>(impl_->image_size, aligned_req));
    const int64_t grid64 = S64 / P;
    if (S64 <= 0 || grid64 <= 0 || grid64 > 1024 || grid64 * grid64 > (1LL << 20)) {
        err = "vision image grid exceeds safe limit";
        return false;
    }
    const int S = static_cast<int>(S64);
    const int grid = static_cast<int>(grid64);
    const int n_patches = static_cast<int>(grid64 * grid64);

    // Bilinear resize to S x S and normalize with (x/255 - mean) / std
    std::vector<float> pix(static_cast<size_t>(3) * S * S);
    for (int y = 0; y < S; ++y) {
        const float sy = (static_cast<float>(y) + 0.5f) * static_cast<float>(img_h) / static_cast<float>(S) - 0.5f;
        const int y0 = std::max(0, std::min(img_h - 1, static_cast<int>(std::floor(sy))));
        const int y1 = std::min(img_h - 1, y0 + 1);
        const float fy = std::max(0.0f, std::min(1.0f, sy - static_cast<float>(y0)));
        for (int x = 0; x < S; ++x) {
            const float sx = (static_cast<float>(x) + 0.5f) * static_cast<float>(img_w) / static_cast<float>(S) - 0.5f;
            const int x0 = std::max(0, std::min(img_w - 1, static_cast<int>(std::floor(sx))));
            const int x1 = std::min(img_w - 1, x0 + 1);
            const float fx = std::max(0.0f, std::min(1.0f, sx - static_cast<float>(x0)));
            for (int c = 0; c < 3; ++c) {
                const float v00 = raw[(y0 * img_w + x0) * 3 + c];
                const float v01 = raw[(y0 * img_w + x1) * 3 + c];
                const float v10 = raw[(y1 * img_w + x0) * 3 + c];
                const float v11 = raw[(y1 * img_w + x1) * 3 + c];
                const float v0 = v00 + (v01 - v00) * fx;
                const float v1 = v10 + (v11 - v10) * fx;
                const float v = (v0 + (v1 - v0) * fy) / 255.0f;
                pix[(static_cast<size_t>(c) * S + y) * S + x] = (v - impl_->mean[c]) / impl_->std_v[c];
            }
        }
    }
    raw_owner.reset();

    // Patch embedding: [n_patches, H]
    const int patch_k = 3 * P * P;
    const float* pw0 = Impl::as_f32(impl_->patch_w0, "patch_w0");
    const float* pw1 = impl_->patch_w1.data ? Impl::as_f32(impl_->patch_w1, "patch_w1") : nullptr;
    std::vector<float> x(static_cast<size_t>(n_patches) * H, 0.0f);
    std::vector<float> patch_buf(static_cast<size_t>(patch_k));

    for (int py = 0; py < grid; ++py) {
        for (int px = 0; px < grid; ++px) {
            const int pid = py * grid + px;
            for (int c = 0; c < 3; ++c) {
                for (int dy = 0; dy < P; ++dy) {
                    const size_t src = (static_cast<size_t>(c) * S + (py * P + dy)) * S + (px * P);
                    std::memcpy(patch_buf.data() + (c * P + dy) * P, pix.data() + src, P * sizeof(float));
                }
            }
            float* dst = x.data() + static_cast<size_t>(pid) * H;
            for (int h = 0; h < H; ++h) {
                const float* w0 = pw0 + static_cast<size_t>(h) * patch_k;
                float acc = 0.0f;
                for (int k = 0; k < patch_k; ++k) acc += w0[k] * patch_buf[k];
                if (pw1) {
                    const float* w1 = pw1 + static_cast<size_t>(h) * patch_k;
                    for (int k = 0; k < patch_k; ++k) acc += w1[k] * patch_buf[k];
                }
                dst[h] = acc;
            }
        }
    }

    // Add learned position embeddings (bilinearly interpolated from 32x32 if grid != 32)
    const int pos_n = impl_->pos_embd.n_out;
    const int pos_g = static_cast<int>(std::round(std::sqrt(static_cast<double>(pos_n))));
    const float* pe = Impl::as_f32(impl_->pos_embd, "pos_embd");
    for (int py = 0; py < grid; ++py) {
        const float sy = (static_cast<float>(py) + 0.5f) * static_cast<float>(pos_g) / static_cast<float>(grid) - 0.5f;
        const int y0 = std::max(0, std::min(pos_g - 1, static_cast<int>(std::floor(sy))));
        const int y1 = std::min(pos_g - 1, y0 + 1);
        const float fy = std::max(0.0f, std::min(1.0f, sy - static_cast<float>(y0)));
        for (int px = 0; px < grid; ++px) {
            const float sx = (static_cast<float>(px) + 0.5f) * static_cast<float>(pos_g) / static_cast<float>(grid) - 0.5f;
            const int x0 = std::max(0, std::min(pos_g - 1, static_cast<int>(std::floor(sx))));
            const int x1 = std::min(pos_g - 1, x0 + 1);
            const float fx = std::max(0.0f, std::min(1.0f, sx - static_cast<float>(x0)));
            const float* p00 = pe + static_cast<size_t>(y0 * pos_g + x0) * H;
            const float* p01 = pe + static_cast<size_t>(y0 * pos_g + x1) * H;
            const float* p10 = pe + static_cast<size_t>(y1 * pos_g + x0) * H;
            const float* p11 = pe + static_cast<size_t>(y1 * pos_g + x1) * H;
            float* dst = x.data() + static_cast<size_t>(py * grid + px) * H;
            for (int h = 0; h < H; ++h) {
                const float v0 = p00[h] + (p01[h] - p00[h]) * fx;
                const float v1 = p10[h] + (p11[h] - p10[h]) * fx;
                dst[h] += v0 + (v1 - v0) * fy;
            }
        }
    }

    // Pre-LN
    std::vector<float> norm(static_cast<size_t>(n_patches) * H);
    std::vector<float> q(static_cast<size_t>(n_patches) * H);
    std::vector<float> k(static_cast<size_t>(n_patches) * H);
    std::vector<float> v(static_cast<size_t>(n_patches) * H);
    std::vector<float> attn_out(static_cast<size_t>(n_patches) * H);
    std::vector<float> branch(static_cast<size_t>(n_patches) * H);
    std::vector<float> ffn(static_cast<size_t>(n_patches) * I);

    layer_norm_batch(x.data(), Impl::as_f32(impl_->pre_ln_w, "pre_ln_w"),
                     Impl::as_f32(impl_->pre_ln_b, "pre_ln_b"),
                     x.data(), n_patches, H, impl_->eps);

    const float attn_scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
    for (int l = 0; l < impl_->n_layers; ++l) {
        const auto& lw = impl_->layers[l];
        layer_norm_batch(x.data(), Impl::as_f32(lw.ln1_w, "ln1_w"),
                         Impl::as_f32(lw.ln1_b, "ln1_b"),
                         norm.data(), n_patches, H, impl_->eps);
        linear_batch(lw.q_w, Impl::as_f32(lw.q_b, "q_b"), norm.data(), q.data(), n_patches, n_threads);
        // k and v read the same norm the q product just staged on the card: no second upload.
        linear_batch(lw.k_w, Impl::as_f32(lw.k_b, "k_b"), norm.data(), k.data(), n_patches, n_threads, true);
        linear_batch(lw.v_w, Impl::as_f32(lw.v_b, "v_b"), norm.data(), v.data(), n_patches, n_threads, true);

        // 2D RoPE (rope_base=10000): first half of head_dim uses 1-indexed width pos, second half uses height pos.
        const int half_d = head_dim >> 1;
        const int qtr_d = half_d >> 1;
        auto apply_rope_2d = [&](float* buf) {
            for (int t = 0; t < n_patches; ++t) {
                const float pos_w = static_cast<float>((t % grid) + 1);
                const float pos_h = static_cast<float>((t / grid) + 1);
                for (int hd = 0; hd < n_head; ++hd) {
                    float* vptr = buf + static_cast<size_t>(t) * H + hd * head_dim;
                    for (int i = 0; i < qtr_d; ++i) {
                        const float freq = std::pow(10000.0f, -static_cast<float>(2 * i) / static_cast<float>(half_d));
                        const float aw = pos_w * freq;
                        const float cw = std::cos(aw), sw = std::sin(aw);
                        const float x0 = vptr[2 * i], x1 = vptr[2 * i + 1];
                        vptr[2 * i]     = x0 * cw - x1 * sw;
                        vptr[2 * i + 1] = x0 * sw + x1 * cw;

                        const float ah = pos_h * freq;
                        const float ch = std::cos(ah), sh = std::sin(ah);
                        const float y0 = vptr[half_d + 2 * i], y1 = vptr[half_d + 2 * i + 1];
                        vptr[half_d + 2 * i]     = y0 * ch - y1 * sh;
                        vptr[half_d + 2 * i + 1] = y0 * sh + y1 * ch;
                    }
                }
            }
        };
        apply_rope_2d(q.data());
        apply_rope_2d(k.data());

        // Multi-head bidirectional self-attention: the card runs it in a CUDA build; MUSE_VISION_CPU=1
        // or a device failure runs the same loop on the host.
        bool attn_done = false;
#if defined(STRATA_VISION_CUDA)
        if (gpu::use_gpu())
            attn_done = gpu::attention_heads(q.data(), k.data(), v.data(), attn_out.data(),
                                             n_patches, H, head_dim, n_head, attn_scale);
#endif
        if (!attn_done) {
            std::vector<std::thread> pool;
            const int heads_per = std::max(1, (n_head + n_threads - 1) / n_threads);
            for (int th = 0; th < n_threads; ++th) {
                const int h0 = th * heads_per;
                const int h1 = std::min(n_head, h0 + heads_per);
                if (h0 >= h1) break;
                pool.emplace_back([&, h0, h1]() {
                    std::vector<float> scores(static_cast<size_t>(n_patches));
                    for (int hd = h0; hd < h1; ++hd) {
                        const int d0 = hd * head_dim;
                        for (int t = 0; t < n_patches; ++t) {
                            const float* qt = q.data() + static_cast<size_t>(t) * H + d0;
                            float mx = -1e30f;
                            for (int s = 0; s < n_patches; ++s) {
                                const float* ks = k.data() + static_cast<size_t>(s) * H + d0;
                                float dot = 0.0f;
                                for (int d = 0; d < head_dim; ++d) dot += qt[d] * ks[d];
                                dot *= attn_scale;
                                scores[s] = dot;
                                if (dot > mx) mx = dot;
                            }
                            float sum = 0.0f;
                            for (int s = 0; s < n_patches; ++s) {
                                scores[s] = std::exp(scores[s] - mx);
                                sum += scores[s];
                            }
                            const float inv = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
                            float* ot = attn_out.data() + static_cast<size_t>(t) * H + d0;
                            for (int d = 0; d < head_dim; ++d) ot[d] = 0.0f;
                            for (int s = 0; s < n_patches; ++s) {
                                const float w = scores[s] * inv;
                                const float* vs = v.data() + static_cast<size_t>(s) * H + d0;
                                for (int d = 0; d < head_dim; ++d) ot[d] += w * vs[d];
                            }
                        }
                    }
                });
            }
            for (auto& th : pool) th.join();
        }

        linear_batch(lw.out_w, Impl::as_f32(lw.out_b, "out_b"), attn_out.data(), branch.data(), n_patches, n_threads);
        for (size_t i = 0; i < x.size(); ++i) x[i] += branch[i];

        layer_norm_batch(x.data(), Impl::as_f32(lw.ln2_w, "ln2_w"),
                         Impl::as_f32(lw.ln2_b, "ln2_b"),
                         norm.data(), n_patches, H, impl_->eps);
        linear_batch(lw.ffn_up_w, Impl::as_f32(lw.ffn_up_b, "ffn_up_b"), norm.data(), ffn.data(), n_patches, n_threads);
        for (float& val : ffn) val = gelu_f32(val);
        linear_batch(lw.ffn_down_w, Impl::as_f32(lw.ffn_down_b, "ffn_down_b"), ffn.data(), branch.data(), n_patches, n_threads);
        for (size_t i = 0; i < x.size(); ++i) x[i] += branch[i];
    }

    // Post-LN
    layer_norm_batch(x.data(), Impl::as_f32(impl_->post_ln_w, "post_ln_w"),
                     Impl::as_f32(impl_->post_ln_b, "post_ln_b"),
                     x.data(), n_patches, H, impl_->eps);

    // 2x2 pixel-shuffle downsample -> [nx * ny, H * 4] CHANNEL-OUTER: out[c*(ds*ds)+s]
    const int nx = grid / M;
    const int ny = grid / M;
    const int n_tok = nx * ny;
    const int mm = M * M;
    const int merged_dim = mm * H;
    std::vector<float> merged(static_cast<size_t>(n_tok) * merged_dim);
    for (int my = 0; my < ny; ++my) {
        for (int mx = 0; mx < nx; ++mx) {
            float* dst = merged.data() + static_cast<size_t>(my * nx + mx) * merged_dim;
            int s = 0;
            for (int dy = 0; dy < M; ++dy) {
                for (int dx = 0; dx < M; ++dx) {
                    const float* src = x.data() + static_cast<size_t>((my * M + dy) * grid + (mx * M + dx)) * H;
                    for (int c = 0; c < H; ++c) {
                        dst[c * mm + s] = src[c];
                    }
                    ++s;
                }
            }
        }
    }

    // Projector: mm.0 (GELU) -> mm.1 (GELU) -> mm.2
    std::vector<float> h0(static_cast<size_t>(n_tok) * impl_->mm0.n_out);
    std::vector<float> h1(static_cast<size_t>(n_tok) * impl_->mm1.n_out);
    out.n_tokens = n_tok;
    out.nx = nx;
    out.ny = ny;
    out.proj_dim = impl_->mm2.n_out;
    out.emb.resize(static_cast<size_t>(n_tok) * out.proj_dim);

    linear_batch(impl_->mm0, nullptr, merged.data(), h0.data(), n_tok, n_threads);
    for (float& val : h0) val = gelu_f32(val);
    linear_batch(impl_->mm1, nullptr, h0.data(), h1.data(), n_tok, n_threads);
    for (float& val : h1) val = gelu_f32(val);
    linear_batch(impl_->mm2, nullptr, h1.data(), out.emb.data(), n_tok, n_threads);
    return true;
}

} // namespace strata::glimmer
