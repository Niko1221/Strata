// SPDX-License-Identifier: MIT
// engine/src/glimmer/glimmer_vision_cuda.cu - Cleanroom zero-cuBLAS CUDA Vision encoder kernels
// Persistent BF16 weight cache (high-VRAM) + automatic low-VRAM streaming mode +
// 64x64 register-tiled BF16 GEMM + single-pass online-softmax ViT multi-head attention,
// with strict OOM/error fallback to the CPU path.

#include "glimmer_host_dequant.hpp"
#include "glimmer_vision.hpp"
#include "glimmer_vision_cuda.hpp"

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace strata::glimmer::vision_cuda {

namespace {

std::mutex g_vis_mu;
std::unordered_map<const void*, uint16_t*> g_wcache;
uint16_t* g_w_stream = nullptr;
size_t g_w_stream_cap = 0;
bool g_used_streaming = false;

float* g_xd = nullptr;
float* g_yd = nullptr;
size_t g_xcap = 0;
size_t g_ycap = 0;
const float* g_staged_x = nullptr;
size_t g_staged_n = 0;

float* g_qd = nullptr;
float* g_kd = nullptr;
float* g_vd = nullptr;
float* g_od = nullptr;
size_t g_qcap = 0;
size_t g_kcap = 0;
size_t g_vcap = 0;
size_t g_ocap = 0;

#ifdef _WIN32
constexpr size_t kStreamReserveBytes  = 384ull << 20;
constexpr size_t kPersistReserveBytes = 1536ull << 20;
#else
constexpr size_t kStreamReserveBytes  = 192ull << 20;
constexpr size_t kPersistReserveBytes = 1024ull << 20;
#endif

__device__ __forceinline__ float bf16_u16_to_f32(uint16_t h) {
    return __uint_as_float(static_cast<uint32_t>(h) << 16);
}

// y[t][o] = sum_k x[t][k] * bf16_w[o][k], 64x64 output tiles (4x4 per thread, 256 threads), TK=32.
__global__ void __launch_bounds__(256) bf16_gemm_tiled(
    const uint16_t* __restrict__ W,
    const float* __restrict__ x,
    float* __restrict__ y,
    int K, int N, int T) {
    constexpr int TO = 64;
    constexpr int TT = 64;
    constexpr int TK = 32;
    __shared__ float sw[TO][TK + 1];
    __shared__ float sx[TT][TK + 1];

    const int o0 = static_cast<int>(blockIdx.y) * TO;
    const int t0 = static_cast<int>(blockIdx.x) * TT;
    const int tid = static_cast<int>(threadIdx.x);
    const int tx = tid & 15;   // 16 lanes along O (coalesced stores)
    const int ty = tid >> 4;   // 16 lanes along T

    float acc[4][4];
#pragma unroll
    for (int ti = 0; ti < 4; ++ti) {
#pragma unroll
        for (int oi = 0; oi < 4; ++oi) {
            acc[ti][oi] = 0.f;
        }
    }

    for (int k0 = 0; k0 < K; k0 += TK) {
#pragma unroll
        for (int i = tid; i < TO * TK; i += 256) {
            const int o = i >> 5;
            const int kk = i & 31;
            sw[o][kk] = (o0 + o < N && k0 + kk < K)
                            ? bf16_u16_to_f32(W[static_cast<size_t>(o0 + o) * static_cast<size_t>(K) + k0 + kk])
                            : 0.f;
        }
#pragma unroll
        for (int i = tid; i < TT * TK; i += 256) {
            const int t = i >> 5;
            const int kk = i & 31;
            sx[t][kk] = (t0 + t < T && k0 + kk < K)
                            ? x[static_cast<size_t>(t0 + t) * static_cast<size_t>(K) + k0 + kk]
                            : 0.f;
        }
        __syncthreads();

#pragma unroll
        for (int kk = 0; kk < TK; ++kk) {
            float xv[4];
            float wv[4];
#pragma unroll
            for (int ti = 0; ti < 4; ++ti) xv[ti] = sx[ti * 16 + ty][kk];
#pragma unroll
            for (int oi = 0; oi < 4; ++oi) wv[oi] = sw[oi * 16 + tx][kk];
#pragma unroll
            for (int ti = 0; ti < 4; ++ti) {
#pragma unroll
                for (int oi = 0; oi < 4; ++oi) {
                    acc[ti][oi] = fmaf(xv[ti], wv[oi], acc[ti][oi]);
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int ti = 0; ti < 4; ++ti) {
        const int t = t0 + ti * 16 + ty;
        if (t < T) {
            float* yrow = y + static_cast<size_t>(t) * static_cast<size_t>(N);
#pragma unroll
            for (int oi = 0; oi < 4; ++oi) {
                const int o = o0 + oi * 16 + tx;
                if (o < N) yrow[o] = acc[ti][oi];
            }
        }
    }
}

// One ViT encoder layer's bidirectional multi-head self-attention (single-pass online softmax):
// 8-lane sub-warp owns one (head, query), splitting head_dim <= 128 across 8 lanes x 16 elems.
__global__ void __launch_bounds__(256) attn_heads_kernel(
    const float* __restrict__ Q,
    const float* __restrict__ K,
    const float* __restrict__ V,
    float* __restrict__ O,
    int P, int H, int D, float scale) {
    constexpr int LQ = 8;
    constexpr int E = 16;
    const int lane = static_cast<int>(threadIdx.x) & (LQ - 1);
    const int t = static_cast<int>(blockIdx.x) * (static_cast<int>(blockDim.x) / LQ) +
                  (static_cast<int>(threadIdx.x) / LQ);
    const bool active = (t < P);
    const int tt = active ? t : 0;
    const int d0 = static_cast<int>(blockIdx.y) * D;
    const float* qp = Q + static_cast<size_t>(tt) * static_cast<size_t>(H) + d0;

    float q[E];
    float o[E];
#pragma unroll
    for (int i = 0; i < E; ++i) {
        q[i] = (lane + LQ * i < D) ? qp[lane + LQ * i] : 0.f;
        o[i] = 0.f;
    }

    auto dot = [&](const float* row) {
        float s = 0.f;
#pragma unroll
        for (int i = 0; i < E; ++i) {
            if (lane + LQ * i < D) s = fmaf(q[i], row[lane + LQ * i], s);
        }
#pragma unroll
        for (int off = LQ / 2; off > 0; off >>= 1) {
            s += __shfl_xor_sync(0xffffffffu, s, off, LQ);
        }
        return s * scale;
    };

    float mx = -3.402823466e+38f;
    float sum = 0.f;
    for (int s = 0; s < P; ++s) {
        const float d = dot(K + static_cast<size_t>(s) * static_cast<size_t>(H) + d0);
        const float mx_new = fmaxf(mx, d);
        const float alpha = (mx > -1e30f) ? expf(mx - mx_new) : 0.f;
        const float w = expf(d - mx_new);
        sum = sum * alpha + w;
        const float* row = V + static_cast<size_t>(s) * static_cast<size_t>(H) + d0;
#pragma unroll
        for (int i = 0; i < E; ++i) {
            if (lane + LQ * i < D) {
                o[i] = fmaf(w, row[lane + LQ * i], o[i] * alpha);
            }
        }
        mx = mx_new;
    }

    const float inv = (sum > 0.f) ? (1.0f / sum) : 0.0f;
    if (active) {
        float* op = O + static_cast<size_t>(tt) * static_cast<size_t>(H) + d0;
#pragma unroll
        for (int i = 0; i < E; ++i) {
            if (lane + LQ * i < D) op[lane + LQ * i] = o[i] * inv;
        }
    }
}

size_t query_free_vram() {
    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) {
        (void)cudaGetLastError();
        return 0;
    }
    return free_b;
}

bool grow_f32_buf(float*& p, size_t& cap, size_t need, size_t reserve_bytes) {
    if (need <= cap) return true;
    const size_t bytes = need * sizeof(float);
    const size_t old_bytes = cap * sizeof(float);
    const size_t free_b = query_free_vram();
    if (free_b + old_bytes < bytes + reserve_bytes) return false;
    if (p) {
        (void)cudaFree(p);
        p = nullptr;
        cap = 0;
    }
    if (cudaMalloc(&p, bytes) != cudaSuccess) {
        (void)cudaGetLastError();
        p = nullptr;
        cap = 0;
        return false;
    }
    cap = need;
    return true;
}

bool grow_u16_buf(uint16_t*& p, size_t& cap, size_t need, size_t reserve_bytes) {
    if (need <= cap) return true;
    const size_t bytes = need * sizeof(uint16_t);
    const size_t old_bytes = cap * sizeof(uint16_t);
    const size_t free_b = query_free_vram();
    if (free_b + old_bytes < bytes + reserve_bytes) return false;
    if (p) {
        (void)cudaFree(p);
        p = nullptr;
        cap = 0;
    }
    if (cudaMalloc(&p, bytes) != cudaSuccess) {
        (void)cudaGetLastError();
        p = nullptr;
        cap = 0;
        return false;
    }
    cap = need;
    return true;
}

void free_attn_scratch_locked() {
    if (g_qd) { (void)cudaFree(g_qd); g_qd = nullptr; g_qcap = 0; }
    if (g_kd) { (void)cudaFree(g_kd); g_kd = nullptr; g_kcap = 0; }
    if (g_vd) { (void)cudaFree(g_vd); g_vd = nullptr; g_vcap = 0; }
    if (g_od) { (void)cudaFree(g_od); g_od = nullptr; g_ocap = 0; }
}

void free_gemm_scratch_locked() {
    if (g_w_stream) { (void)cudaFree(g_w_stream); g_w_stream = nullptr; g_w_stream_cap = 0; }
    if (g_xd) { (void)cudaFree(g_xd); g_xd = nullptr; g_xcap = 0; }
    if (g_yd) { (void)cudaFree(g_yd); g_yd = nullptr; g_ycap = 0; }
    g_staged_x = nullptr;
    g_staged_n = 0;
}

void free_scratch_locked() {
    free_gemm_scratch_locked();
    free_attn_scratch_locked();
}

// The matrix on the card: kept there while memory allows, else sent into the one reused buffer. nullptr on failure.
template <class HostRows>
const uint16_t* card_weight_locked(const void* key, int n_in, int n_out, HostRows&& host_rows) {
    const uint16_t* d_w = nullptr;
    auto wit = g_wcache.find(key);
    if (wit != g_wcache.end()) {
        d_w = wit->second;
    } else {
        const uint16_t* w_bf16_host = host_rows();
        if (!w_bf16_host) return nullptr;
        const size_t wn = static_cast<size_t>(n_in) * static_cast<size_t>(n_out);
        const size_t wbytes = wn * sizeof(uint16_t);
        const size_t free_b = query_free_vram();
        if (!g_used_streaming && free_b >= wbytes + kPersistReserveBytes) {
            uint16_t* d = nullptr;
            if (cudaMalloc(&d, wbytes) == cudaSuccess) {
                if (cudaMemcpy(d, w_bf16_host, wbytes, cudaMemcpyHostToDevice) == cudaSuccess) {
                    wit = g_wcache.emplace(key, d).first;
                    d_w = wit->second;
                } else {
                    (void)cudaFree(d);
                    (void)cudaGetLastError();
                }
            } else {
                (void)cudaGetLastError();
            }
        }
        if (!d_w) {
            // Low-VRAM streaming mode: single reusable BF16 weight buffer (~28 MiB max), freed after encode.
            g_used_streaming = true;
            if (!grow_u16_buf(g_w_stream, g_w_stream_cap, wn, kStreamReserveBytes)) {
                free_attn_scratch_locked();
                if (!grow_u16_buf(g_w_stream, g_w_stream_cap, wn, kStreamReserveBytes)) {
                    return nullptr;
                }
            }
            if (cudaMemcpy(g_w_stream, w_bf16_host, wbytes, cudaMemcpyHostToDevice) != cudaSuccess) {
                (void)cudaGetLastError();
                return nullptr;
            }
            d_w = g_w_stream;
        }
    }
    return d_w;
}

} // namespace

bool has_cached_weight(const void* cache_key) {
    if (!cache_key) return false;
    std::lock_guard<std::mutex> lock(g_vis_mu);
    return g_wcache.find(cache_key) != g_wcache.end();
}

bool linear_bf16(const void* cache_key, const uint16_t* w_bf16_host,
                 int n_in, int n_out, const float* x_host, float* y_host,
                 int T, bool x_staged) {
    if (!cache_key || !x_host || !y_host || n_in <= 0 || n_out <= 0 || T <= 0) return false;
    std::lock_guard<std::mutex> lock(g_vis_mu);
    (void)cudaSetDevice(0);

    const uint16_t* d_w = card_weight_locked(cache_key, n_in, n_out, [&] { return w_bf16_host; });
    if (!d_w) return false;

    // Choose T_chunk so X + Y staging fits safely within available VRAM headroom.
    int t_chunk = T;
    const size_t full_xy_bytes = static_cast<size_t>(T) * static_cast<size_t>(n_in + n_out) * sizeof(float);
    const size_t cur_xy_bytes = (g_xcap + g_ycap) * sizeof(float);
    const size_t free_b = query_free_vram();
    const size_t avail_for_xy = (free_b + cur_xy_bytes > kStreamReserveBytes)
                                    ? (free_b + cur_xy_bytes - kStreamReserveBytes)
                                    : 0u;
    if (full_xy_bytes > avail_for_xy || (g_used_streaming && full_xy_bytes > (96ull << 20))) {
        const size_t target_bytes = std::min(avail_for_xy, static_cast<size_t>(64ull << 20));
        const size_t row_bytes = static_cast<size_t>(n_in + n_out) * sizeof(float);
        if (target_bytes < row_bytes * 64u) {
            t_chunk = static_cast<int>(target_bytes / row_bytes);
        } else {
            t_chunk = static_cast<int>((target_bytes / row_bytes) & ~63u);
        }
        t_chunk = std::clamp(t_chunk, 1, T);
    }

    const size_t xn_chunk = static_cast<size_t>(t_chunk) * static_cast<size_t>(n_in);
    const size_t yn_chunk = static_cast<size_t>(t_chunk) * static_cast<size_t>(n_out);
    if (xn_chunk > g_xcap) {
        g_staged_x = nullptr;
        g_staged_n = 0;
        if (!grow_f32_buf(g_xd, g_xcap, xn_chunk, kStreamReserveBytes)) return false;
    }
    if (!grow_f32_buf(g_yd, g_ycap, yn_chunk, kStreamReserveBytes)) return false;

    for (int t0 = 0; t0 < T; t0 += t_chunk) {
        const int cur_t = std::min(t_chunk, T - t0);
        const size_t xn = static_cast<size_t>(cur_t) * static_cast<size_t>(n_in);
        const size_t yn = static_cast<size_t>(cur_t) * static_cast<size_t>(n_out);
        const float* x_src = x_host + static_cast<size_t>(t0) * static_cast<size_t>(n_in);
        float* y_dst = y_host + static_cast<size_t>(t0) * static_cast<size_t>(n_out);

        const bool reuse_staged = (t_chunk == T && x_staged && x_src == g_staged_x && xn == g_staged_n);
        if (!reuse_staged) {
            if (cudaMemcpy(g_xd, x_src, xn * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) {
                g_staged_x = nullptr;
                g_staged_n = 0;
                (void)cudaGetLastError();
                return false;
            }
            if (t_chunk == T) {
                g_staged_x = x_src;
                g_staged_n = xn;
            } else {
                g_staged_x = nullptr;
                g_staged_n = 0;
            }
        }

        const dim3 grid(static_cast<unsigned>((cur_t + 63) / 64),
                        static_cast<unsigned>((n_out + 63) / 64));
        bf16_gemm_tiled<<<grid, 256>>>(d_w, g_xd, g_yd, n_in, n_out, cur_t);
        if (cudaGetLastError() != cudaSuccess) return false;
        if (cudaMemcpy(y_dst, g_yd, yn * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) {
            (void)cudaGetLastError();
            return false;
        }
    }
    return true;
}

bool attention_heads(const float* q_host, const float* k_host,
                     const float* v_host, float* out_host,
                     int P, int H, int D, int n_head, float scale) {
    if (!q_host || !k_host || !v_host || !out_host ||
        P <= 0 || H <= 0 || D <= 0 || D > 128 || n_head <= 0 || n_head * D != H) {
        return false;
    }
    std::lock_guard<std::mutex> lock(g_vis_mu);
    (void)cudaSetDevice(0);

    const size_t full_n = static_cast<size_t>(P) * static_cast<size_t>(H);
    const size_t full_bytes = 4u * full_n * sizeof(float);
    const size_t cur_bytes = (g_qcap + g_kcap + g_vcap + g_ocap) * sizeof(float);
    const size_t free_b = query_free_vram();
    const size_t avail = (free_b + cur_bytes > kStreamReserveBytes)
                             ? (free_b + cur_bytes - kStreamReserveBytes)
                             : 0u;

    int heads_chunk = n_head;
    if (full_bytes > avail) {
        const size_t per_head_bytes = 4u * static_cast<size_t>(P) * static_cast<size_t>(D) * sizeof(float);
        size_t avail_retry = avail;
        if (avail_retry < per_head_bytes) {
            free_gemm_scratch_locked();
            const size_t free2 = query_free_vram();
            avail_retry = (free2 + cur_bytes > kStreamReserveBytes)
                              ? (free2 + cur_bytes - kStreamReserveBytes)
                              : 0u;
        }
        if (avail_retry < per_head_bytes) return false;
        heads_chunk = std::clamp(static_cast<int>(avail_retry / per_head_bytes), 1, n_head);
    }

    constexpr int LQ = 8;
    constexpr int kThreads = 256;
    constexpr int kPerBlock = kThreads / LQ;

    if (heads_chunk == n_head) {
        if (!grow_f32_buf(g_qd, g_qcap, full_n, kStreamReserveBytes) ||
            !grow_f32_buf(g_kd, g_kcap, full_n, kStreamReserveBytes) ||
            !grow_f32_buf(g_vd, g_vcap, full_n, kStreamReserveBytes) ||
            !grow_f32_buf(g_od, g_ocap, full_n, kStreamReserveBytes)) {
            return false;
        }
        if (cudaMemcpy(g_qd, q_host, full_n * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemcpy(g_kd, k_host, full_n * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemcpy(g_vd, v_host, full_n * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) {
            (void)cudaGetLastError();
            return false;
        }
        const dim3 grid(static_cast<unsigned>((P + kPerBlock - 1) / kPerBlock), static_cast<unsigned>(n_head));
        attn_heads_kernel<<<grid, kThreads>>>(g_qd, g_kd, g_vd, g_od, P, H, D, scale);
        if (cudaGetLastError() != cudaSuccess) return false;
        if (cudaMemcpy(out_host, g_od, full_n * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) {
            (void)cudaGetLastError();
            return false;
        }
        return true;
    }

    // Tight-VRAM head-chunked path (~6.3 MiB per head for P=4096, D=96).
    g_used_streaming = true;
    const size_t chunk_h = static_cast<size_t>(heads_chunk) * static_cast<size_t>(D);
    const size_t chunk_n = static_cast<size_t>(P) * chunk_h;
    if (!grow_f32_buf(g_qd, g_qcap, chunk_n, kStreamReserveBytes) ||
        !grow_f32_buf(g_kd, g_kcap, chunk_n, kStreamReserveBytes) ||
        !grow_f32_buf(g_vd, g_vcap, chunk_n, kStreamReserveBytes) ||
        !grow_f32_buf(g_od, g_ocap, chunk_n, kStreamReserveBytes)) {
        return false;
    }
    std::vector<float> hq(chunk_n), hk(chunk_n), hv(chunk_n), ho(chunk_n);
    for (int h0 = 0; h0 < n_head; h0 += heads_chunk) {
        const int hc = std::min(heads_chunk, n_head - h0);
        const int cur_h = hc * D;
        const size_t cur_n = static_cast<size_t>(P) * static_cast<size_t>(cur_h);
        const size_t src_off = static_cast<size_t>(h0) * static_cast<size_t>(D);
        for (int p = 0; p < P; ++p) {
            const size_t sbase = static_cast<size_t>(p) * static_cast<size_t>(H) + src_off;
            const size_t dbase = static_cast<size_t>(p) * static_cast<size_t>(cur_h);
            std::memcpy(hq.data() + dbase, q_host + sbase, static_cast<size_t>(cur_h) * sizeof(float));
            std::memcpy(hk.data() + dbase, k_host + sbase, static_cast<size_t>(cur_h) * sizeof(float));
            std::memcpy(hv.data() + dbase, v_host + sbase, static_cast<size_t>(cur_h) * sizeof(float));
        }
        if (cudaMemcpy(g_qd, hq.data(), cur_n * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemcpy(g_kd, hk.data(), cur_n * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemcpy(g_vd, hv.data(), cur_n * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) {
            (void)cudaGetLastError();
            return false;
        }
        const dim3 grid(static_cast<unsigned>((P + kPerBlock - 1) / kPerBlock), static_cast<unsigned>(hc));
        attn_heads_kernel<<<grid, kThreads>>>(g_qd, g_kd, g_vd, g_od, P, cur_h, D, scale);
        if (cudaGetLastError() != cudaSuccess) return false;
        if (cudaMemcpy(ho.data(), g_od, cur_n * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) {
            (void)cudaGetLastError();
            return false;
        }
        for (int p = 0; p < P; ++p) {
            const size_t dbase = static_cast<size_t>(p) * static_cast<size_t>(H) + src_off;
            const size_t sbase = static_cast<size_t>(p) * static_cast<size_t>(cur_h);
            std::memcpy(out_host + dbase, ho.data() + sbase, static_cast<size_t>(cur_h) * sizeof(float));
        }
    }
    return true;
}

namespace {

cublasHandle_t g_blas = nullptr;

__global__ void bf16_to_f32(const uint16_t* w, float* out, size_t n) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) out[i] = bf16_u16_to_f32(w[i]);
}

// y[t][o] = sum_k x[t][k] * w[o][k] in FP32, with `f32` for the expanded matrix; without it the kernel above.
bool tower_multiply(const uint16_t* w, float* f32, const float* x, float* y, int K, int N, int T) {
    if (!f32 || (!g_blas && cublasCreate(&g_blas) != CUBLAS_STATUS_SUCCESS)) {
        bf16_gemm_tiled<<<dim3(static_cast<unsigned>((T + 63) / 64), static_cast<unsigned>((N + 63) / 64)), 256>>>(w, x, y, K, N, T);
        return true;
    }
    const size_t n = static_cast<size_t>(K) * static_cast<size_t>(N);
    const float one = 1.0f, zero = 0.0f;
    bf16_to_f32<<<static_cast<unsigned>((n + 255) / 256), 256>>>(w, f32, n);
    return cublasSgemm(g_blas, CUBLAS_OP_T, CUBLAS_OP_N, N, T, K, &one, f32, K, x, K, &zero, y, N) == CUBLAS_STATUS_SUCCESS;
}
constexpr bool kTowerExpands = true;

// One row of scores per block -> its probabilities.
__global__ void __launch_bounds__(256) tower_softmax(float* scores, int n) {
    float* row = scores + static_cast<size_t>(blockIdx.x) * static_cast<size_t>(n);
    __shared__ float red[256];
    const int tid = static_cast<int>(threadIdx.x);
    float v = -INFINITY;
    for (int i = tid; i < n; i += 256) v = fmaxf(v, row[i]);
    for (const bool sum : {false, true}) {
        red[tid] = v;
        __syncthreads();
        for (int s = 128; s > 0; s >>= 1) {
            if (tid < s) red[tid] = sum ? red[tid] + red[tid + s] : fmaxf(red[tid], red[tid + s]);
            __syncthreads();
        }
        const float r = red[0];
        __syncthreads();
        v = 0.0f;
        for (int i = tid; i < n; i += 256) {
            row[i] = sum ? row[i] / r : expf(row[i] - r);
            v += row[i];
        }
    }
}

// Every head of [P, H] rows, as many queries at a time as `room` floats hold scores for.
bool tower_attention(const float* q, const float* k, const float* v, float* o, float* scores, size_t room,
                     int P, int H, int D, int heads, float scale) {
    const int step = static_cast<int>(std::min<size_t>(static_cast<size_t>(P), room / (static_cast<size_t>(heads) * static_cast<size_t>(P))));
    if (step < std::min(P, 32) || !g_blas) {
        attn_heads_kernel<<<dim3(static_cast<unsigned>((P + 31) / 32), static_cast<unsigned>(heads)), 256>>>(q, k, v, o, P, H, D, scale);
        return true;
    }
    const float one = 1.0f, zero = 0.0f;
    for (int t = 0; t < P; t += step) {
        const int T = std::min(step, P - t);
        const size_t at = static_cast<size_t>(t) * static_cast<size_t>(H);
        const long long each = static_cast<long long>(P) * T;
        if (cublasSgemmStridedBatched(g_blas, CUBLAS_OP_T, CUBLAS_OP_N, P, T, D, &scale, k, H, D, q + at, H, D,
                                      &zero, scores, P, each, heads) != CUBLAS_STATUS_SUCCESS) return false;
        tower_softmax<<<static_cast<unsigned>(heads * T), 256>>>(scores, P);
        if (cublasSgemmStridedBatched(g_blas, CUBLAS_OP_N, CUBLAS_OP_N, D, T, P, &one, v, H, D, scores, P, each,
                                      &zero, o + at, H, D, heads) != CUBLAS_STATUS_SUCCESS) return false;
    }
    return true;
}

} // namespace

#include "glimmer_vision_tower.cuh"

void end_image_encode() {
    std::lock_guard<std::mutex> lock(g_vis_mu);
    if (g_used_streaming) {
        free_scratch_locked();
        g_used_streaming = false;
    } else {
        g_staged_x = nullptr;
        g_staged_n = 0;
    }
}

void clear_cache() {
    std::lock_guard<std::mutex> lock(g_vis_mu);
    for (auto& kv : g_wcache) {
        if (kv.second) (void)cudaFree(kv.second);
    }
    g_wcache.clear();
    if (g_blas) { (void)cublasDestroy(g_blas); g_blas = nullptr; }
    free_scratch_locked();
    g_used_streaming = false;
}

} // namespace strata::glimmer::vision_cuda

// ============================================================================
// Opt-in two-mode cuBLAS BF16 ViT encoder (GLIMMER_VISION_GPU_FAST=1).
// Strictly inactive unless explicitly requested; zero impact on vision_cuda
// or the default CPU path above.
// Supports 2-slot double-buffered layer streaming (~148 MiB VRAM at H=1536, I=8960)
// and opt-in full-tower VRAM residency (GLIMMER_VISION_GPU_RESIDENT=1).
// BF16 cuBLAS Tensor Core execution requires compute capability >= 8.0 (sm_80..sm_120a);
// custom kernels use portable uint16_t bit conversions valid across sm_61..sm_120a.
// ============================================================================
namespace strata::glimmer::vision_detail {

namespace {

inline std::string cuda_err_str(const char* what, cudaError_t e) {
    return std::string("glimmer_vision_cuda: ") + what + ": " + cudaGetErrorString(e);
}

inline std::string cublas_err_str(const char* what, cublasStatus_t st) {
    return std::string("glimmer_vision_cuda: ") + what + ": cuBLAS status " +
           std::to_string(static_cast<int>(st));
}

template <typename T>
struct DeviceBuf {
    T* ptr = nullptr;
    size_t count = 0;

    DeviceBuf() = default;
    ~DeviceBuf() { reset(); }
    DeviceBuf(const DeviceBuf&) = delete;
    DeviceBuf& operator=(const DeviceBuf&) = delete;
    DeviceBuf(DeviceBuf&& o) noexcept : ptr(o.ptr), count(o.count) {
        o.ptr = nullptr;
        o.count = 0;
    }
    DeviceBuf& operator=(DeviceBuf&& o) noexcept {
        if (this != &o) {
            reset();
            ptr = o.ptr;
            count = o.count;
            o.ptr = nullptr;
            o.count = 0;
        }
        return *this;
    }
    void reset() noexcept {
        if (ptr) {
            (void)cudaFree(ptr);
            ptr = nullptr;
            count = 0;
        }
    }
    bool alloc(size_t n, const char* label, std::string& err) {
        reset();
        if (n == 0) return true;
        if (n > std::numeric_limits<size_t>::max() / sizeof(T)) {
            err = std::string("glimmer_vision_cuda: byte size overflow for ") + label;
            return false;
        }
        const cudaError_t e = cudaMalloc(reinterpret_cast<void**>(&ptr), n * sizeof(T));
        if (e != cudaSuccess) {
            err = cuda_err_str(label, e);
            return false;
        }
        count = n;
        return true;
    }
};

template <typename T>
struct PinnedBuf {
    T* ptr = nullptr;
    size_t count = 0;

    PinnedBuf() = default;
    ~PinnedBuf() { reset(); }
    PinnedBuf(const PinnedBuf&) = delete;
    PinnedBuf& operator=(const PinnedBuf&) = delete;

    void reset() noexcept {
        if (ptr) {
            (void)cudaFreeHost(ptr);
            ptr = nullptr;
            count = 0;
        }
    }
    bool alloc(size_t n, const char* label, std::string& err) {
        reset();
        if (n == 0) return true;
        if (n > std::numeric_limits<size_t>::max() / sizeof(T)) {
            err = std::string("glimmer_vision_cuda: pinned byte size overflow for ") + label;
            return false;
        }
        const cudaError_t e = cudaHostAlloc(reinterpret_cast<void**>(&ptr),
                                            n * sizeof(T), cudaHostAllocDefault);
        if (e != cudaSuccess) {
            err = cuda_err_str(label, e);
            return false;
        }
        count = n;
        return true;
    }
};

struct CudaStream {
    cudaStream_t s = nullptr;
    CudaStream() = default;
    ~CudaStream() {
        if (s) (void)cudaStreamDestroy(s);
    }
    CudaStream(const CudaStream&) = delete;
    CudaStream& operator=(const CudaStream&) = delete;
    bool create(const char* label, std::string& err) {
        const cudaError_t e = cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking);
        if (e != cudaSuccess) {
            err = cuda_err_str(label, e);
            return false;
        }
        return true;
    }
};

struct CudaEvent {
    cudaEvent_t ev = nullptr;
    CudaEvent() = default;
    ~CudaEvent() {
        if (ev) (void)cudaEventDestroy(ev);
    }
    CudaEvent(const CudaEvent&) = delete;
    CudaEvent& operator=(const CudaEvent&) = delete;
    bool create(const char* label, std::string& err) {
        const cudaError_t e = cudaEventCreateWithFlags(&ev, cudaEventDisableTiming);
        if (e != cudaSuccess) {
            err = cuda_err_str(label, e);
            return false;
        }
        return true;
    }
};

struct CublasHandle {
    cublasHandle_t h = nullptr;
    CublasHandle() = default;
    ~CublasHandle() {
        if (h) (void)cublasDestroy(h);
    }
    CublasHandle(const CublasHandle&) = delete;
    CublasHandle& operator=(const CublasHandle&) = delete;
    bool create(std::string& err) {
        const cublasStatus_t st = cublasCreate(&h);
        if (st != CUBLAS_STATUS_SUCCESS) {
            err = cublas_err_str("cublasCreate", st);
            return false;
        }
        return true;
    }
};

inline float host_f16_to_f32(uint16_t h) noexcept {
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
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

inline uint16_t host_f32_to_bf16_rn(float x) noexcept {
    uint32_t u = 0;
    std::memcpy(&u, &x, sizeof(u));
    if ((u & 0x7F800000u) == 0x7F800000u && (u & 0x007FFFFFu) != 0u) {
        return static_cast<uint16_t>((u >> 16) | 0x0040u);
    }
    const uint32_t lsb = (u >> 16) & 1u;
    return static_cast<uint16_t>((u + 0x7FFFu + lsb) >> 16);
}

__device__ __forceinline__ float dev_bf16_to_f32(uint16_t b) {
    return __uint_as_float(static_cast<uint32_t>(b) << 16);
}

__device__ __forceinline__ uint16_t dev_f32_to_bf16_rn(float x) {
    const uint32_t u = __float_as_uint(x);
    if ((u & 0x7F800000u) == 0x7F800000u && (u & 0x007FFFFFu) != 0u) {
        return static_cast<uint16_t>((u >> 16) | 0x0040u);
    }
    const uint32_t lsb = (u >> 16) & 1u;
    return static_cast<uint16_t>((u + 0x7FFFu + lsb) >> 16);
}

__device__ __forceinline__ float dev_gelu_f32(float x) {
    return 0.5f * x * (1.0f + erff(x * 0.70710678118654752440f));
}

// #11779 + universal GGUF quant staging (F32, F16, BF16, Q8_0 fast path, and all other GGUF quants via host_dequant).
constexpr size_t kQ8BlockElems = 32;
constexpr size_t kQ8BlockBytes = sizeof(uint16_t) + kQ8BlockElems;

bool validate_weight_type(const TensorView& t, const char* label, std::string& err) {
    if (!t.data || t.n_in <= 0 || t.n_out <= 0) {
        err = std::string("glimmer_vision_cuda: invalid weight tensor for ") + label;
        return false;
    }
    if (t.type == 30 || t.type == 0 || t.type == 1) {
        return true;
    }
    if (t.type == 8) {
        if ((static_cast<size_t>(t.n_in) % kQ8BlockElems) != 0u ||
            t.row_bytes != (static_cast<size_t>(t.n_in) / kQ8BlockElems) * kQ8BlockBytes) {
            err = std::string("glimmer_vision_cuda: invalid Q8_0 row layout for ") + label;
            return false;
        }
        return true;
    }
    if (t.row_bytes == 0u) {
        err = std::string("glimmer_vision_cuda: invalid quantized row_bytes for ") + label +
              " (type " + std::to_string(t.type) + ")";
        return false;
    }
    return true;
}

bool stage_tensor_bf16(const TensorView& t, uint16_t* dst, const char* label, std::string& err) {
    if (!validate_weight_type(t, label, err)) return false;
    const size_t elems = static_cast<size_t>(t.n_in) * static_cast<size_t>(t.n_out);
    if (t.type == 30) {
        std::memcpy(dst, t.data, elems * sizeof(uint16_t));
        return true;
    }
    if (t.type == 0) {
        const float* src = reinterpret_cast<const float*>(t.data);
        for (size_t i = 0; i < elems; ++i) {
            dst[i] = host_f32_to_bf16_rn(src[i]);
        }
        return true;
    }
    if (t.type == 1) {
        const uint16_t* src = reinterpret_cast<const uint16_t*>(t.data);
        for (size_t i = 0; i < elems; ++i) {
            dst[i] = host_f32_to_bf16_rn(host_f16_to_f32(src[i]));
        }
        return true;
    }
    if (t.type == 8) {
        // #11779 Q8_0 fast path: expand each FP16 scale and 32 signed bytes directly into BF16.
        for (size_t i = 0; i < elems; i += kQ8BlockElems) {
            const uint8_t* block = t.data + (i / kQ8BlockElems) * kQ8BlockBytes;
            uint16_t scale_bits;
            std::memcpy(&scale_bits, block, sizeof(scale_bits));
            const float scale = host_f16_to_f32(scale_bits);
            const auto* values = reinterpret_cast<const int8_t*>(block + sizeof(scale_bits));
            for (size_t j = 0; j < kQ8BlockElems; ++j) {
                dst[i + j] = host_f32_to_bf16_rn(scale * static_cast<float>(values[j]));
            }
        }
        return true;
    }
    // Generic GGUF quant staging (Q4_K, Q4_1, Q4_0, Q6_K, Q5_K, etc., e.g. mmproj-INT4.gguf).
    std::vector<float> row_f32(static_cast<size_t>(t.n_in));
    for (int r = 0; r < t.n_out; ++r) {
        const uint8_t* src_row = t.data + static_cast<size_t>(r) * t.row_bytes;
        if (!strata::glimmer::dequant_row(t.type, src_row, row_f32.data(), t.n_in)) {
            err = std::string("glimmer_vision_cuda: unsupported GGUF weight qtype ") +
                  std::to_string(t.type) + " for " + label;
            return false;
        }
        uint16_t* dst_row = dst + static_cast<size_t>(r) * static_cast<size_t>(t.n_in);
        for (int k = 0; k < t.n_in; ++k) {
            dst_row[k] = host_f32_to_bf16_rn(row_f32[static_cast<size_t>(k)]);
        }
    }
    return true;
}

struct LayerOffsets {
    size_t q = 0;
    size_t k = 0;
    size_t v = 0;
    size_t out = 0;
    size_t up = 0;
    size_t down = 0;
    size_t total_elems = 0;
};

LayerOffsets compute_layer_offsets(int H, int I) noexcept {
    LayerOffsets o;
    const size_t hh = static_cast<size_t>(H) * static_cast<size_t>(H);
    const size_t ih = static_cast<size_t>(I) * static_cast<size_t>(H);
    o.q = 0;
    o.k = o.q + hh;
    o.v = o.k + hh;
    o.out = o.v + hh;
    o.up = o.out + hh;
    o.down = o.up + ih;
    o.total_elems = o.down + ih;
    return o;
}

bool stage_layer_bf16(const LayerView& lv, const LayerOffsets& off, uint16_t* dst, std::string& err) {
    return stage_tensor_bf16(lv.q_w, dst + off.q, "attn_q.weight", err) &&
           stage_tensor_bf16(lv.k_w, dst + off.k, "attn_k.weight", err) &&
           stage_tensor_bf16(lv.v_w, dst + off.v, "attn_v.weight", err) &&
           stage_tensor_bf16(lv.out_w, dst + off.out, "attn_out.weight", err) &&
           stage_tensor_bf16(lv.ffn_up_w, dst + off.up, "ffn_up.weight", err) &&
           stage_tensor_bf16(lv.ffn_down_w, dst + off.down, "ffn_down.weight", err);
}

// Each block handles one token row (t = blockIdx.x) with 256 threads.
__global__ void k_layer_norm_f32(const float* __restrict__ x,
                                 const float* __restrict__ w,
                                 const float* __restrict__ b,
                                 uint16_t* __restrict__ out_bf16,
                                 float* __restrict__ out_f32,
                                 int H, float eps) {
    const int t = static_cast<int>(blockIdx.x);
    const float* xr = x + static_cast<size_t>(t) * static_cast<size_t>(H);
    __shared__ double s_red[256];

    double sum = 0.0;
    for (int i = static_cast<int>(threadIdx.x); i < H; i += 256) {
        sum += static_cast<double>(xr[i]);
    }
    s_red[threadIdx.x] = sum;
    __syncthreads();
    for (int stride = 128; stride > 0; stride >>= 1) {
        if (threadIdx.x < static_cast<unsigned>(stride)) {
            s_red[threadIdx.x] += s_red[threadIdx.x + stride];
        }
        __syncthreads();
    }
    const double mean = s_red[0] / static_cast<double>(H);
    __syncthreads();

    double var = 0.0;
    for (int i = static_cast<int>(threadIdx.x); i < H; i += 256) {
        const double d = static_cast<double>(xr[i]) - mean;
        var += d * d;
    }
    s_red[threadIdx.x] = var;
    __syncthreads();
    for (int stride = 128; stride > 0; stride >>= 1) {
        if (threadIdx.x < static_cast<unsigned>(stride)) {
            s_red[threadIdx.x] += s_red[threadIdx.x + stride];
        }
        __syncthreads();
    }
    const float inv = 1.0f / sqrtf(static_cast<float>(s_red[0] / static_cast<double>(H)) + eps);
    const float mean_f = static_cast<float>(mean);

    uint16_t* ybf = out_bf16 ? (out_bf16 + static_cast<size_t>(t) * static_cast<size_t>(H)) : nullptr;
    float* yf = out_f32 ? (out_f32 + static_cast<size_t>(t) * static_cast<size_t>(H)) : nullptr;
    for (int i = static_cast<int>(threadIdx.x); i < H; i += 256) {
        const float val = (xr[i] - mean_f) * inv * w[i] + (b ? b[i] : 0.0f);
        if (ybf) ybf[i] = dev_f32_to_bf16_rn(val);
        if (yf) yf[i] = val;
    }
}

// Weight-less in-place RMSNorm for perception_emb_norm (matches CPU rms_norm_inplace_no_weight).
__global__ void k_rms_norm_no_weight_f32(float* __restrict__ x, int H, float eps) {
    const int t = static_cast<int>(blockIdx.x);
    float* row = x + static_cast<size_t>(t) * static_cast<size_t>(H);
    __shared__ double s_red[256];

    double sum_sq = 0.0;
    for (int i = static_cast<int>(threadIdx.x); i < H; i += 256) {
        const double v = static_cast<double>(row[i]);
        sum_sq += v * v;
    }
    s_red[threadIdx.x] = sum_sq;
    __syncthreads();
    for (int stride = 128; stride > 0; stride >>= 1) {
        if (threadIdx.x < static_cast<unsigned>(stride)) {
            s_red[threadIdx.x] += s_red[threadIdx.x + stride];
        }
        __syncthreads();
    }
    const float inv = 1.0f / sqrtf(static_cast<float>(s_red[0] / static_cast<double>(H)) + eps);
    for (int i = static_cast<int>(threadIdx.x); i < H; i += 256) {
        row[i] *= inv;
    }
}

// Fuses bias add + 2D RoPE (raster-aware for 32x32 window attention, #11287) + [T, n_head, D] -> [n_head, T, D].
__global__ void k_bias_rope2d_transpose_bf16(const uint16_t* __restrict__ in,
                                             const float* __restrict__ bias,
                                             const int* __restrict__ win_to_raster,
                                             uint16_t* __restrict__ out,
                                             int T, int grid_w, int n_head, int head_dim) {
    const int half_d = head_dim >> 1;
    const int qtr_d = half_d >> 1;
    const int H = n_head * head_dim;
    const size_t total_pairs = static_cast<size_t>(T) * static_cast<size_t>(n_head) *
                               static_cast<size_t>(qtr_d);
    const size_t idx = static_cast<size_t>(blockIdx.x) * static_cast<size_t>(blockDim.x) +
                       static_cast<size_t>(threadIdx.x);
    if (idx >= total_pairs) return;

    const int i = static_cast<int>(idx % static_cast<size_t>(qtr_d));
    const size_t th = idx / static_cast<size_t>(qtr_d);
    const int hd = static_cast<int>(th % static_cast<size_t>(n_head));
    const int t = static_cast<int>(th / static_cast<size_t>(n_head));
    const int r = win_to_raster ? win_to_raster[t] : t;

    const float pos_w = static_cast<float>((r % grid_w) + 1);
    const float pos_h = static_cast<float>((r / grid_w) + 1);
    const float freq = powf(10000.0f, -static_cast<float>(2 * i) / static_cast<float>(half_d));

    const size_t src_base = static_cast<size_t>(t) * static_cast<size_t>(H) +
                            static_cast<size_t>(hd) * static_cast<size_t>(head_dim);
    const size_t dst_base = (static_cast<size_t>(hd) * static_cast<size_t>(T) +
                             static_cast<size_t>(t)) * static_cast<size_t>(head_dim);
    const int b_base = hd * head_dim;

    const float aw = pos_w * freq;
    const float cw = cosf(aw);
    const float sw = sinf(aw);
    const float x0 = dev_bf16_to_f32(in[src_base + 2 * i]) + (bias ? bias[b_base + 2 * i] : 0.0f);
    const float x1 = dev_bf16_to_f32(in[src_base + 2 * i + 1]) + (bias ? bias[b_base + 2 * i + 1] : 0.0f);
    out[dst_base + 2 * i]     = dev_f32_to_bf16_rn(x0 * cw - x1 * sw);
    out[dst_base + 2 * i + 1] = dev_f32_to_bf16_rn(x0 * sw + x1 * cw);

    const float ah = pos_h * freq;
    const float ch = cosf(ah);
    const float sh = sinf(ah);
    const int hi0 = half_d + 2 * i;
    const int hi1 = hi0 + 1;
    const float y0 = dev_bf16_to_f32(in[src_base + hi0]) + (bias ? bias[b_base + hi0] : 0.0f);
    const float y1 = dev_bf16_to_f32(in[src_base + hi1]) + (bias ? bias[b_base + hi1] : 0.0f);
    out[dst_base + hi0] = dev_f32_to_bf16_rn(y0 * ch - y1 * sh);
    out[dst_base + hi1] = dev_f32_to_bf16_rn(y0 * sh + y1 * ch);
}

// Fuses bias add + [T, n_head, D] -> [n_head, T, D] transpose (for V).
__global__ void k_bias_transpose_bf16(const uint16_t* __restrict__ in,
                                      const float* __restrict__ bias,
                                      uint16_t* __restrict__ out,
                                      int T, int n_head, int head_dim) {
    const int H = n_head * head_dim;
    const size_t total = static_cast<size_t>(T) * static_cast<size_t>(H);
    const size_t idx = static_cast<size_t>(blockIdx.x) * static_cast<size_t>(blockDim.x) +
                       static_cast<size_t>(threadIdx.x);
    if (idx >= total) return;

    const int col = static_cast<int>(idx % static_cast<size_t>(H));
    const int t = static_cast<int>(idx / static_cast<size_t>(H));
    const int hd = col / head_dim;
    const int d = col % head_dim;
    const float val = dev_bf16_to_f32(in[idx]) + (bias ? bias[col] : 0.0f);
    const size_t dst = (static_cast<size_t>(hd) * static_cast<size_t>(T) +
                        static_cast<size_t>(t)) * static_cast<size_t>(head_dim) +
                       static_cast<size_t>(d);
    out[dst] = dev_f32_to_bf16_rn(val);
}

// Row-wise softmax over scores [n_head * qt, T] FP32 -> probabilities BF16.
__global__ void k_softmax_f32_to_bf16(const float* __restrict__ scores,
                                      uint16_t* __restrict__ probs,
                                      int T) {
    const size_t row = static_cast<size_t>(blockIdx.x);
    const float* sr = scores + row * static_cast<size_t>(T);
    uint16_t* pr = probs + row * static_cast<size_t>(T);
    __shared__ float s_red[256];

    float mx = -INFINITY;
    for (int s = static_cast<int>(threadIdx.x); s < T; s += 256) {
        const float val = sr[s];
        if (val > mx) mx = val;
    }
    s_red[threadIdx.x] = mx;
    __syncthreads();
    for (int stride = 128; stride > 0; stride >>= 1) {
        if (threadIdx.x < static_cast<unsigned>(stride)) {
            if (s_red[threadIdx.x + stride] > s_red[threadIdx.x]) {
                s_red[threadIdx.x] = s_red[threadIdx.x + stride];
            }
        }
        __syncthreads();
    }
    mx = s_red[0];
    __syncthreads();

    float sum = 0.0f;
    for (int s = static_cast<int>(threadIdx.x); s < T; s += 256) {
        sum += expf(sr[s] - mx);
    }
    s_red[threadIdx.x] = sum;
    __syncthreads();
    for (int stride = 128; stride > 0; stride >>= 1) {
        if (threadIdx.x < static_cast<unsigned>(stride)) {
            s_red[threadIdx.x] += s_red[threadIdx.x + stride];
        }
        __syncthreads();
    }
    const float inv = (s_red[0] > 0.0f) ? (1.0f / s_red[0]) : 0.0f;
    for (int s = static_cast<int>(threadIdx.x); s < T; s += 256) {
        pr[s] = dev_f32_to_bf16_rn(expf(sr[s] - mx) * inv);
    }
}

__global__ void k_transpose_bh_to_th_bf16(const uint16_t* __restrict__ in,
                                          uint16_t* __restrict__ out,
                                          int T, int n_head, int head_dim) {
    const int H = n_head * head_dim;
    const size_t total = static_cast<size_t>(T) * static_cast<size_t>(H);
    const size_t idx = static_cast<size_t>(blockIdx.x) * static_cast<size_t>(blockDim.x) +
                       static_cast<size_t>(threadIdx.x);
    if (idx >= total) return;

    const int col = static_cast<int>(idx % static_cast<size_t>(H));
    const int t = static_cast<int>(idx / static_cast<size_t>(H));
    const int hd = col / head_dim;
    const int d = col % head_dim;
    const size_t src = (static_cast<size_t>(hd) * static_cast<size_t>(T) +
                        static_cast<size_t>(t)) * static_cast<size_t>(head_dim) +
                       static_cast<size_t>(d);
    out[idx] = in[src];
}

__global__ void k_add_bias_residual_f32(float* __restrict__ x,
                                        const uint16_t* __restrict__ branch_bf16,
                                        const float* __restrict__ bias,
                                        int T, int H) {
    const size_t total = static_cast<size_t>(T) * static_cast<size_t>(H);
    const size_t idx = static_cast<size_t>(blockIdx.x) * static_cast<size_t>(blockDim.x) +
                       static_cast<size_t>(threadIdx.x);
    if (idx >= total) return;
    const int col = static_cast<int>(idx % static_cast<size_t>(H));
    x[idx] += dev_bf16_to_f32(branch_bf16[idx]) + (bias ? bias[col] : 0.0f);
}

__global__ void k_add_bias_gelu_bf16(uint16_t* __restrict__ buf,
                                     const float* __restrict__ bias,
                                     int T, int N) {
    const size_t total = static_cast<size_t>(T) * static_cast<size_t>(N);
    const size_t idx = static_cast<size_t>(blockIdx.x) * static_cast<size_t>(blockDim.x) +
                       static_cast<size_t>(threadIdx.x);
    if (idx >= total) return;
    const int col = static_cast<int>(idx % static_cast<size_t>(N));
    const float val = dev_bf16_to_f32(buf[idx]) + (bias ? bias[col] : 0.0f);
    buf[idx] = dev_f32_to_bf16_rn(dev_gelu_f32(val));
}

__global__ void k_gelu_bf16(uint16_t* __restrict__ buf, size_t total) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * static_cast<size_t>(blockDim.x) +
                       static_cast<size_t>(threadIdx.x);
    if (idx >= total) return;
    buf[idx] = dev_f32_to_bf16_rn(dev_gelu_f32(dev_bf16_to_f32(buf[idx])));
}

// 2x2 (MxM) pixel-shuffle downsample: channel-outer out[c*(M*M)+s], optionally unpermuting window order (#11287).
__global__ void k_pixel_shuffle_f32_to_bf16(const float* __restrict__ x,
                                            const int* __restrict__ raster_to_win,
                                            uint16_t* __restrict__ out_bf16,
                                            float* __restrict__ out_f32,
                                            int grid_w, int grid_h, int H, int M) {
    const int nx = grid_w / M;
    const int ny = grid_h / M;
    const int mm = M * M;
    const int merged_dim = mm * H;
    const size_t total = static_cast<size_t>(nx) * static_cast<size_t>(ny) *
                         static_cast<size_t>(merged_dim);
    const size_t idx = static_cast<size_t>(blockIdx.x) * static_cast<size_t>(blockDim.x) +
                       static_cast<size_t>(threadIdx.x);
    if (idx >= total) return;

    const int dst_col = static_cast<int>(idx % static_cast<size_t>(merged_dim));
    const int tok = static_cast<int>(idx / static_cast<size_t>(merged_dim));
    const int mx = tok % nx;
    const int my = tok / nx;
    const int c = dst_col / mm;
    const int s = dst_col % mm;
    const int dy = s / M;
    const int dx = s % M;
    const int raster_row = (my * M + dy) * grid_w + (mx * M + dx);
    const size_t src_row = static_cast<size_t>(raster_to_win ? raster_to_win[raster_row] : raster_row);
    const size_t src = src_row * static_cast<size_t>(H) + static_cast<size_t>(c);
    const float val = x[src];
    out_bf16[idx] = dev_f32_to_bf16_rn(val);
    if (out_f32) out_f32[idx] = val;
}

inline unsigned grid_for(size_t n, int block = 256) {
    return static_cast<unsigned>((n + static_cast<size_t>(block) - 1u) / static_cast<size_t>(block));
}

// Computes Y[T, N] = X[T, K] * W[N, K]^T in row-major order via column-major cuBLAS:
// Y_cm[N, T] = W_cm[K, N]^T * X_cm[K, T].
// Caller must verify compute capability >= 8.0 for CUDA_R_16BF Tensor Core support.
bool gemm_bf16_nt(cublasHandle_t blas,
                  const uint16_t* d_x,
                  const uint16_t* d_w,
                  void* d_y, cudaDataType_t y_type,
                  int T, int N, int K,
                  const char* label, std::string& err) {
    const float one = 1.0f;
    const float zero = 0.0f;
    const cublasStatus_t st = cublasGemmEx(
        blas,
        CUBLAS_OP_T, CUBLAS_OP_N,
        N, T, K,
        &one,
        d_w, CUDA_R_16BF, K,
        d_x, CUDA_R_16BF, K,
        &zero,
        d_y, y_type, N,
        CUBLAS_COMPUTE_32F,
        CUBLAS_GEMM_DEFAULT);
    if (st != CUBLAS_STATUS_SUCCESS) {
        err = cublas_err_str(label, st);
        return false;
    }
    return true;
}

bool upload_f32_async(DeviceBuf<float>& dst, const float* src, size_t n,
                      cudaStream_t stream, const char* label, std::string& err) {
    if (!dst.alloc(n, label, err)) return false;
    if (n == 0) return true;
    const cudaError_t e = cudaMemcpyAsync(dst.ptr, src, n * sizeof(float),
                                          cudaMemcpyHostToDevice, stream);
    if (e != cudaSuccess) {
        err = cuda_err_str(label, e);
        return false;
    }
    return true;
}

bool download_f32(std::vector<float>& dst, const float* d_src, size_t n,
                  cudaStream_t stream, const char* label, std::string& err) {
    dst.resize(n);
    if (n == 0) return true;
    cudaError_t e = cudaMemcpyAsync(dst.data(), d_src, n * sizeof(float),
                                    cudaMemcpyDeviceToHost, stream);
    if (e != cudaSuccess) {
        err = cuda_err_str(label, e);
        return false;
    }
    e = cudaStreamSynchronize(stream);
    if (e != cudaSuccess) {
        err = cuda_err_str(label, e);
        return false;
    }
    return true;
}

} // namespace

struct CudaVisionState {
    int device = -1;
    int H = 0;
    int I = 0;
    int L = 0;
    int mm0_in = 0;
    int mm0_out = 0;
    int mm1_out = 0;
    int proj_dim = 0;
    size_t layer_elems = 0;
    size_t vec_stride = 0;
    size_t resident_bytes = 0;
    bool ready = false;

    CublasHandle blas;
    CudaStream compute_stream;
    DeviceBuf<float> d_pre_w, d_pre_b, d_post_w, d_post_b, d_vecs;
    DeviceBuf<uint16_t> d_all_layers, d_mm0, d_mm1, d_mm2;

    ~CudaVisionState() {
        int prev_dev = -1;
        const bool switch_dev = (device >= 0 && cudaGetDevice(&prev_dev) == cudaSuccess && prev_dev != device);
        if (switch_dev) {
            (void)cudaSetDevice(device);
        }
        if (compute_stream.s) {
            (void)cudaStreamSynchronize(compute_stream.s);
        }
        d_mm2.reset();
        d_mm1.reset();
        d_mm0.reset();
        d_all_layers.reset();
        d_vecs.reset();
        d_post_b.reset();
        d_post_w.reset();
        d_pre_b.reset();
        d_pre_w.reset();
        if (blas.h) {
            (void)cublasDestroy(blas.h);
            blas.h = nullptr;
        }
        if (compute_stream.s) {
            (void)cudaStreamDestroy(compute_stream.s);
            compute_stream.s = nullptr;
        }
        if (switch_dev && prev_dev >= 0) {
            (void)cudaSetDevice(prev_dev);
        }
    }
};

void CudaVisionStateDeleter::operator()(CudaVisionState* p) const noexcept {
    delete p;
}

bool cuda_vision_available() noexcept {
    return true;
}

namespace {

bool upload_vecs_buffer(const ModelView& model, DeviceBuf<float>& d_vecs,
                        size_t vec_stride, cudaStream_t stream, std::string& err) {
    const int H = model.n_embd;
    const int I = model.n_ff;
    const int L = model.n_layers;
    PinnedBuf<float> h_vecs;
    if (!h_vecs.alloc(static_cast<size_t>(L) * vec_stride, "h_vecs", err) ||
        !d_vecs.alloc(static_cast<size_t>(L) * vec_stride, "d_vecs", err)) {
        return false;
    }
    for (int l = 0; l < L; ++l) {
        const LayerView& lv = model.layers[l];
        float* dst = h_vecs.ptr + static_cast<size_t>(l) * vec_stride;
        std::memcpy(dst + 0 * H, lv.ln1_w, static_cast<size_t>(H) * sizeof(float));
        std::memcpy(dst + 1 * H, lv.ln1_b, static_cast<size_t>(H) * sizeof(float));
        std::memcpy(dst + 2 * H, lv.ln2_w, static_cast<size_t>(H) * sizeof(float));
        std::memcpy(dst + 3 * H, lv.ln2_b, static_cast<size_t>(H) * sizeof(float));
        std::memcpy(dst + 4 * H, lv.q_b, static_cast<size_t>(H) * sizeof(float));
        std::memcpy(dst + 5 * H, lv.k_b, static_cast<size_t>(H) * sizeof(float));
        std::memcpy(dst + 6 * H, lv.v_b, static_cast<size_t>(H) * sizeof(float));
        std::memcpy(dst + 7 * H, lv.out_b, static_cast<size_t>(H) * sizeof(float));
        std::memcpy(dst + 8 * H, lv.ffn_up_b, static_cast<size_t>(I) * sizeof(float));
        std::memcpy(dst + 8 * H + I, lv.ffn_down_b, static_cast<size_t>(H) * sizeof(float));
    }
    const cudaError_t e = cudaMemcpyAsync(
        d_vecs.ptr, h_vecs.ptr,
        static_cast<size_t>(L) * vec_stride * sizeof(float),
        cudaMemcpyHostToDevice, stream);
    if (e != cudaSuccess) {
        err = cuda_err_str("d_vecs upload", e);
        return false;
    }
    const cudaError_t se = cudaStreamSynchronize(stream);
    if (se != cudaSuccess) {
        err = cuda_err_str("d_vecs sync", se);
        return false;
    }
    return true;
}

bool upload_projector_bf16(const ModelView& model,
                           DeviceBuf<uint16_t>& d_mm0,
                           DeviceBuf<uint16_t>& d_mm1,
                           DeviceBuf<uint16_t>& d_mm2,
                           std::string& err) {
    const size_t mm0_elems = static_cast<size_t>(model.mm0.n_in) * static_cast<size_t>(model.mm0.n_out);
    const size_t mm1_elems = static_cast<size_t>(model.mm1.n_in) * static_cast<size_t>(model.mm1.n_out);
    const size_t mm2_elems = static_cast<size_t>(model.mm2.n_in) * static_cast<size_t>(model.mm2.n_out);
    std::vector<uint16_t> h_mm0(mm0_elems), h_mm1(mm1_elems), h_mm2(mm2_elems);
    if (!stage_tensor_bf16(model.mm0, h_mm0.data(), "mm.0.weight", err) ||
        !stage_tensor_bf16(model.mm1, h_mm1.data(), "mm.1.weight", err) ||
        !stage_tensor_bf16(model.mm2, h_mm2.data(), "mm.2.weight", err)) {
        return false;
    }
    if (!d_mm0.alloc(mm0_elems, "d_mm0", err) ||
        !d_mm1.alloc(mm1_elems, "d_mm1", err) ||
        !d_mm2.alloc(mm2_elems, "d_mm2", err)) {
        return false;
    }
    cudaError_t e = cudaMemcpy(d_mm0.ptr, h_mm0.data(), mm0_elems * sizeof(uint16_t),
                               cudaMemcpyHostToDevice);
    if (e != cudaSuccess) { err = cuda_err_str("mm0 H2D", e); return false; }
    e = cudaMemcpy(d_mm1.ptr, h_mm1.data(), mm1_elems * sizeof(uint16_t),
                   cudaMemcpyHostToDevice);
    if (e != cudaSuccess) { err = cuda_err_str("mm1 H2D", e); return false; }
    e = cudaMemcpy(d_mm2.ptr, h_mm2.data(), mm2_elems * sizeof(uint16_t),
                   cudaMemcpyHostToDevice);
    if (e != cudaSuccess) { err = cuda_err_str("mm2 H2D", e); return false; }
    return true;
}

bool ensure_resident_state(const ModelView& model, int cur_dev, const LayerOffsets& loff,
                           size_t vec_stride, CudaVisionStatePtr& state, bool& did_upload,
                           std::string& err) {
    const int H = model.n_embd;
    const int I = model.n_ff;
    const int L = model.n_layers;
    if (state && state->ready &&
        state->device == cur_dev &&
        state->H == H && state->I == I && state->L == L &&
        state->mm0_in == model.mm0.n_in && state->mm0_out == model.mm0.n_out &&
        state->mm1_out == model.mm1.n_out && state->proj_dim == model.proj_dim &&
        state->layer_elems == loff.total_elems && state->vec_stride == vec_stride) {
        did_upload = false;
        return true;
    }
    // Release any prior resident allocation before building the new one so peak VRAM never doubles.
    state.reset();

    const auto t_up0 = std::chrono::steady_clock::now();
    CudaVisionStatePtr next(new CudaVisionState());
    next->device = cur_dev;
    next->H = H;
    next->I = I;
    next->L = L;
    next->mm0_in = model.mm0.n_in;
    next->mm0_out = model.mm0.n_out;
    next->mm1_out = model.mm1.n_out;
    next->proj_dim = model.proj_dim;
    next->layer_elems = loff.total_elems;
    next->vec_stride = vec_stride;

    if (!next->blas.create(err) ||
        !next->compute_stream.create("vision_res_stream", err)) {
        return false;
    }
    const cublasStatus_t s_st = cublasSetStream(next->blas.h, next->compute_stream.s);
    if (s_st != CUBLAS_STATUS_SUCCESS) {
        err = cublas_err_str("cublasSetStream", s_st);
        return false;
    }
    if (!upload_f32_async(next->d_pre_w, model.pre_ln_w, static_cast<size_t>(H), next->compute_stream.s, "d_pre_w", err) ||
        !upload_f32_async(next->d_pre_b, model.pre_ln_b, static_cast<size_t>(H), next->compute_stream.s, "d_pre_b", err) ||
        !upload_f32_async(next->d_post_w, model.post_ln_w, static_cast<size_t>(H), next->compute_stream.s, "d_post_w", err) ||
        !upload_f32_async(next->d_post_b, model.post_ln_b, static_cast<size_t>(H), next->compute_stream.s, "d_post_b", err) ||
        !upload_vecs_buffer(model, next->d_vecs, vec_stride, next->compute_stream.s, err)) {
        return false;
    }
    const size_t layer_bytes = loff.total_elems * sizeof(uint16_t);
    PinnedBuf<uint16_t> h_stage;
    if (!next->d_all_layers.alloc(static_cast<size_t>(L) * loff.total_elems, "d_all_layers", err) ||
        !h_stage.alloc(loff.total_elems, "h_stage_res", err)) {
        return false;
    }
    for (int l = 0; l < L; ++l) {
        if (!stage_layer_bf16(model.layers[l], loff, h_stage.ptr, err)) return false;
        const cudaError_t e = cudaMemcpyAsync(
            next->d_all_layers.ptr + static_cast<size_t>(l) * loff.total_elems,
            h_stage.ptr, layer_bytes, cudaMemcpyHostToDevice, next->compute_stream.s);
        if (e != cudaSuccess) { err = cuda_err_str("resident layer H2D", e); return false; }
        const cudaError_t se = cudaStreamSynchronize(next->compute_stream.s);
        if (se != cudaSuccess) { err = cuda_err_str("resident layer sync", se); return false; }
    }
    if (!upload_projector_bf16(model, next->d_mm0, next->d_mm1, next->d_mm2, err)) {
        return false;
    }
    const cudaError_t se = cudaStreamSynchronize(next->compute_stream.s);
    if (se != cudaSuccess) {
        err = cuda_err_str("resident init sync", se);
        return false;
    }
    next->resident_bytes =
        (next->d_pre_w.count + next->d_pre_b.count + next->d_post_w.count + next->d_post_b.count +
         next->d_vecs.count) * sizeof(float) +
        (next->d_all_layers.count + next->d_mm0.count + next->d_mm1.count + next->d_mm2.count) * sizeof(uint16_t);
    next->ready = true;
    state = std::move(next);
    did_upload = true;
    const double up_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t_up0).count();
    std::fprintf(stderr,
                 "[glimmer] vision_gpu (resident): uploaded %d BF16 layers + projector in %.2f ms "
                 "(holding %.1f MiB persistent VRAM until unload/mode-change)\n",
                 L, up_ms, static_cast<double>(state->resident_bytes) / (1024.0 * 1024.0));
    return true;
}

} // namespace

bool cuda_vision_encode(const ModelView& model, const float* patch_plus_pos_f32, int grid_w, int grid_h,
                        VisionGpuMode mode, bool capture_trace,
                        CudaVisionStatePtr& state, GpuResult& out, std::string& err,
                        int device, const std::function<bool()>* should_cancel) {
    if (mode == VisionGpuMode::Off) {
        err = "glimmer_vision_cuda: called with VisionGpuMode::Off";
        return false;
    }
    const bool resident = (mode == VisionGpuMode::Resident);
    if (!patch_plus_pos_f32 || !model.layers || model.n_layers <= 0 ||
        model.n_embd <= 0 || model.n_ff <= 0 || model.n_head <= 0 ||
        model.merge_size <= 0 || model.proj_dim <= 0 || grid_w <= 0 || grid_h <= 0) {
        err = "glimmer_vision_cuda: invalid model or input geometry";
        return false;
    }
    const int H = model.n_embd;
    const int I = model.n_ff;
    const int L = model.n_layers;
    const int n_head = model.n_head;
    if ((H % n_head) != 0 || ((H / n_head) % 4) != 0) {
        err = "glimmer_vision_cuda: invalid head geometry";
        return false;
    }
    const int head_dim = H / n_head;
    const int M = model.merge_size;
    if ((grid_w % M) != 0 || (grid_h % M) != 0) {
        err = "glimmer_vision_cuda: grid dimensions must be divisible by merge_size";
        return false;
    }
    const int T = grid_w * grid_h;
    const int nx = grid_w / M;
    const int ny = grid_h / M;
    const int n_tok = nx * ny;
    const int merged_dim = M * M * H;

    if (model.mm0.n_in != merged_dim ||
        model.mm1.n_in != model.mm0.n_out ||
        model.mm2.n_in != model.mm1.n_out ||
        model.mm2.n_out != model.proj_dim) {
        err = "glimmer_vision_cuda: projector shape mismatch";
        return false;
    }

    for (int l = 0; l < L; ++l) {
        const LayerView& lv = model.layers[l];
        if (!validate_weight_type(lv.q_w, "attn_q.weight", err) ||
            !validate_weight_type(lv.k_w, "attn_k.weight", err) ||
            !validate_weight_type(lv.v_w, "attn_v.weight", err) ||
            !validate_weight_type(lv.out_w, "attn_out.weight", err) ||
            !validate_weight_type(lv.ffn_up_w, "ffn_up.weight", err) ||
            !validate_weight_type(lv.ffn_down_w, "ffn_down.weight", err)) {
            return false;
        }
        // Validate layer weight geometry against model dimensions (#11779).
        const auto matches = [](const TensorView& w, int in, int out) {
            return w.n_in == in && w.n_out == out;
        };
        if (!matches(lv.q_w, H, H) || !matches(lv.k_w, H, H) || !matches(lv.v_w, H, H) ||
            !matches(lv.out_w, H, H) || !matches(lv.ffn_up_w, H, I) || !matches(lv.ffn_down_w, I, H)) {
            err = "glimmer_vision_cuda: layer weight shape mismatch";
            return false;
        }
    }
    if (!validate_weight_type(model.mm0, "mm.0.weight", err) ||
        !validate_weight_type(model.mm1, "mm.1.weight", err) ||
        !validate_weight_type(model.mm2, "mm.2.weight", err)) {
        return false;
    }

    int prev_dev = -1;
    int cur_dev = 0;
    {
        const cudaError_t ge = cudaGetDevice(&prev_dev);
        if (ge != cudaSuccess) { err = cuda_err_str("cudaGetDevice", ge); return false; }
        cur_dev = (device >= 0) ? device : prev_dev;
        if (cur_dev != prev_dev) {
            const cudaError_t se = cudaSetDevice(cur_dev);
            if (se != cudaSuccess) { err = cuda_err_str("cudaSetDevice", se); return false; }
        }
    }
    struct DevRestoreGuard {
        int prev = -1;
        int cur = -1;
        ~DevRestoreGuard() {
            if (prev >= 0 && prev != cur) (void)cudaSetDevice(prev);
        }
    } dev_restore{prev_dev, cur_dev};
    {
        int cc_major = 0;
        const cudaError_t ae = cudaDeviceGetAttribute(&cc_major, cudaDevAttrComputeCapabilityMajor, cur_dev);
        if (ae != cudaSuccess) { err = cuda_err_str("cudaDeviceGetAttribute", ae); return false; }
        if (cc_major < 8) {
            err = "glimmer_vision_cuda: cuBLAS BF16 vision requires compute capability >= 8.0 "
                  "(got sm_" + std::to_string(cc_major) + "x)";
            return false;
        }
    }

    // #11287 cleanroom 32x32 window attention grouping for high-res grids (> 32x32 patches = > 448x448 px).
    constexpr int kVisionWindow = 32;
    const bool use_windows = (grid_w > kVisionWindow || grid_h > kVisionWindow);
    std::vector<int> win_to_raster;
    std::vector<int> raster_to_win;
    std::vector<std::pair<int, int>> windows;
    std::vector<float> patch_win_f32;
    if (use_windows) {
        win_to_raster.reserve(static_cast<size_t>(T));
        raster_to_win.resize(static_cast<size_t>(T), 0);
        for (int wy = 0; wy < grid_h; wy += kVisionWindow) {
            const int wh = std::min(kVisionWindow, grid_h - wy);
            for (int wx = 0; wx < grid_w; wx += kVisionWindow) {
                const int ww = std::min(kVisionWindow, grid_w - wx);
                const int woff = static_cast<int>(win_to_raster.size());
                for (int dy = 0; dy < wh; ++dy) {
                    for (int dx = 0; dx < ww; ++dx) {
                        const int r = (wy + dy) * grid_w + (wx + dx);
                        raster_to_win[static_cast<size_t>(r)] = static_cast<int>(win_to_raster.size());
                        win_to_raster.push_back(r);
                    }
                }
                windows.push_back({woff, wh * ww});
            }
        }
        patch_win_f32.resize(static_cast<size_t>(T) * static_cast<size_t>(H));
        for (int i = 0; i < T; ++i) {
            std::memcpy(patch_win_f32.data() + static_cast<size_t>(i) * static_cast<size_t>(H),
                        patch_plus_pos_f32 + static_cast<size_t>(win_to_raster[static_cast<size_t>(i)]) * static_cast<size_t>(H),
                        static_cast<size_t>(H) * sizeof(float));
        }
    }
    auto unpermute_trace = [&](std::vector<float>& buf) {
        if (!use_windows || buf.size() != static_cast<size_t>(T) * static_cast<size_t>(H)) return;
        std::vector<float> raster(buf.size());
        for (int i = 0; i < T; ++i) {
            std::memcpy(raster.data() + static_cast<size_t>(win_to_raster[static_cast<size_t>(i)]) * static_cast<size_t>(H),
                        buf.data() + static_cast<size_t>(i) * static_cast<size_t>(H),
                        static_cast<size_t>(H) * sizeof(float));
        }
        buf.swap(raster);
    };

    const auto t_start = std::chrono::steady_clock::now();
    const LayerOffsets loff = compute_layer_offsets(H, I);
    const size_t layer_bytes = loff.total_elems * sizeof(uint16_t);
    const size_t vec_stride = static_cast<size_t>(H) * 9u + static_cast<size_t>(I);

    // Mode switch from Resident -> Stream2Slot immediately releases persistent VRAM.
    if (!resident && state) {
        state.reset();
    }

    bool resident_did_upload = false;
    CublasHandle local_blas;
    CudaStream local_compute_stream;
    CudaStream copy_stream;
    DeviceBuf<float> local_pre_w, local_pre_b, local_post_w, local_post_b, local_vecs;
    DeviceBuf<uint16_t> local_mm0, local_mm1, local_mm2;

    cublasHandle_t blas_h = nullptr;
    cudaStream_t compute_s = nullptr;
    const float* pre_w_ptr = nullptr;
    const float* pre_b_ptr = nullptr;
    const float* post_w_ptr = nullptr;
    const float* post_b_ptr = nullptr;
    const float* vecs_ptr = nullptr;
    const uint16_t* mm0_ptr = nullptr;
    const uint16_t* mm1_ptr = nullptr;
    const uint16_t* mm2_ptr = nullptr;

    if (resident) {
        if (!ensure_resident_state(model, cur_dev, loff, vec_stride, state, resident_did_upload, err)) {
            return false;
        }
        blas_h = state->blas.h;
        compute_s = state->compute_stream.s;
        pre_w_ptr = state->d_pre_w.ptr;
        pre_b_ptr = state->d_pre_b.ptr;
        post_w_ptr = state->d_post_w.ptr;
        post_b_ptr = state->d_post_b.ptr;
        vecs_ptr = state->d_vecs.ptr;
        mm0_ptr = state->d_mm0.ptr;
        mm1_ptr = state->d_mm1.ptr;
        mm2_ptr = state->d_mm2.ptr;
    } else {
        if (!local_blas.create(err) ||
            !local_compute_stream.create("compute_stream", err) ||
            !copy_stream.create("copy_stream", err)) {
            return false;
        }
        const cublasStatus_t s_st = cublasSetStream(local_blas.h, local_compute_stream.s);
        if (s_st != CUBLAS_STATUS_SUCCESS) {
            err = cublas_err_str("cublasSetStream", s_st);
            return false;
        }
        blas_h = local_blas.h;
        compute_s = local_compute_stream.s;
        if (!upload_f32_async(local_pre_w, model.pre_ln_w, static_cast<size_t>(H), compute_s, "d_pre_w", err) ||
            !upload_f32_async(local_pre_b, model.pre_ln_b, static_cast<size_t>(H), compute_s, "d_pre_b", err) ||
            !upload_f32_async(local_post_w, model.post_ln_w, static_cast<size_t>(H), compute_s, "d_post_w", err) ||
            !upload_f32_async(local_post_b, model.post_ln_b, static_cast<size_t>(H), compute_s, "d_post_b", err) ||
            !upload_vecs_buffer(model, local_vecs, vec_stride, compute_s, err)) {
            return false;
        }
        pre_w_ptr = local_pre_w.ptr;
        pre_b_ptr = local_pre_b.ptr;
        post_w_ptr = local_post_w.ptr;
        post_b_ptr = local_post_b.ptr;
        vecs_ptr = local_vecs.ptr;
    }

    const size_t th_elems = static_cast<size_t>(T) * static_cast<size_t>(H);
    const size_t ti_elems = static_cast<size_t>(T) * static_cast<size_t>(I);
    size_t free_vram_now = 0, total_vram_now = 0;
    (void)cudaMemGetInfo(&free_vram_now, &total_vram_now);
    const int q_chunk = std::min(T, (free_vram_now < (512ull << 20)) ? 64 : 256);

    DeviceBuf<float> d_x, d_s_chunk;
    DeviceBuf<int> d_win_to_raster, d_raster_to_win;
    DeviceBuf<uint16_t> d_norm, d_q, d_k, d_v, d_q_bh, d_k_bh, d_v_bh;
    DeviceBuf<uint16_t> d_attn_bh, d_attn_th, d_branch, d_ffn, d_p_chunk;
    DeviceBuf<uint16_t> d_merged_bf16, d_h0, d_h1;
    DeviceBuf<float> d_merged_f32, d_proj;
    DeviceBuf<uint16_t> d_slot[2];
    PinnedBuf<uint16_t> h_stage[2];
    CudaEvent copied_ev[2];
    CudaEvent done_ev[2];
    bool stage_in_flight[2] = {false, false};
    bool slot_used[2] = {false, false};

    // Ensure streams finish before any transient buffer is freed, even on early return.
    struct StreamSyncGuard {
        cudaStream_t s1;
        cudaStream_t s2;
        ~StreamSyncGuard() {
            if (s1) (void)cudaStreamSynchronize(s1);
            if (s2) (void)cudaStreamSynchronize(s2);
        }
    } sync_guard{compute_s, copy_stream.s};

    const float* x_init_host = use_windows ? patch_win_f32.data() : patch_plus_pos_f32;
    if (!upload_f32_async(d_x, x_init_host, th_elems, compute_s, "d_x", err) ||
        !d_norm.alloc(th_elems, "d_norm", err) ||
        !d_q.alloc(th_elems, "d_q", err) ||
        !d_k.alloc(th_elems, "d_k", err) ||
        !d_v.alloc(th_elems, "d_v", err) ||
        !d_q_bh.alloc(th_elems, "d_q_bh", err) ||
        !d_k_bh.alloc(th_elems, "d_k_bh", err) ||
        !d_v_bh.alloc(th_elems, "d_v_bh", err) ||
        !d_attn_bh.alloc(th_elems, "d_attn_bh", err) ||
        !d_attn_th.alloc(th_elems, "d_attn_th", err) ||
        !d_branch.alloc(th_elems, "d_branch", err) ||
        !d_ffn.alloc(ti_elems, "d_ffn", err) ||
        !d_s_chunk.alloc(static_cast<size_t>(n_head) * static_cast<size_t>(q_chunk) * static_cast<size_t>(T),
                         "d_s_chunk", err) ||
        !d_p_chunk.alloc(static_cast<size_t>(n_head) * static_cast<size_t>(q_chunk) * static_cast<size_t>(T),
                         "d_p_chunk", err)) {
        return false;
    }
    if (use_windows) {
        if (!d_win_to_raster.alloc(static_cast<size_t>(T), "d_win_to_raster", err) ||
            !d_raster_to_win.alloc(static_cast<size_t>(T), "d_raster_to_win", err)) {
            return false;
        }
        cudaError_t e1 = cudaMemcpyAsync(d_win_to_raster.ptr, win_to_raster.data(),
                                         static_cast<size_t>(T) * sizeof(int), cudaMemcpyHostToDevice, compute_s);
        cudaError_t e2 = cudaMemcpyAsync(d_raster_to_win.ptr, raster_to_win.data(),
                                         static_cast<size_t>(T) * sizeof(int), cudaMemcpyHostToDevice, compute_s);
        if (e1 != cudaSuccess || e2 != cudaSuccess) {
            err = cuda_err_str("window perm upload", e1 != cudaSuccess ? e1 : e2);
            return false;
        }
    }

    // Pre-LN in place on d_x
    k_layer_norm_f32<<<static_cast<unsigned>(T), 256, 0, compute_s>>>(
        d_x.ptr, pre_w_ptr, pre_b_ptr, nullptr, d_x.ptr, H, model.eps);
    {
        const cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess) { err = cuda_err_str("pre_ln", e); return false; }
    }

    if (!resident) {
        if (!d_slot[0].alloc(loff.total_elems, "d_slot0", err) ||
            !d_slot[1].alloc(loff.total_elems, "d_slot1", err) ||
            !h_stage[0].alloc(loff.total_elems, "h_stage0", err) ||
            !h_stage[1].alloc(loff.total_elems, "h_stage1", err) ||
            !copied_ev[0].create("copied_ev0", err) ||
            !copied_ev[1].create("copied_ev1", err) ||
            !done_ev[0].create("done_ev0", err) ||
            !done_ev[1].create("done_ev1", err)) {
            return false;
        }
        if (!stage_layer_bf16(model.layers[0], loff, h_stage[0].ptr, err)) return false;
        cudaError_t e = cudaMemcpyAsync(d_slot[0].ptr, h_stage[0].ptr, layer_bytes,
                                        cudaMemcpyHostToDevice, copy_stream.s);
        if (e != cudaSuccess) { err = cuda_err_str("layer0 H2D", e); return false; }
        e = cudaEventRecord(copied_ev[0].ev, copy_stream.s);
        if (e != cudaSuccess) { err = cuda_err_str("record copied_ev0", e); return false; }
        stage_in_flight[0] = true;
    }

    const int mid_layer = L / 2;
    const float attn_scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
    const float one = 1.0f;
    const float zero = 0.0f;
    const int qtr_d = (head_dim >> 1) >> 1;
    const size_t total_rope_pairs = static_cast<size_t>(T) * static_cast<size_t>(n_head) *
                                    static_cast<size_t>(qtr_d);

    for (int l = 0; l < L; ++l) {
        if (should_cancel && (*should_cancel) && (*should_cancel)()) {
            err = "cancelled";
            return false;
        }
        const uint16_t* lw_base = nullptr;
        const int cur = l & 1;
        if (resident) {
            lw_base = state->d_all_layers.ptr + static_cast<size_t>(l) * loff.total_elems;
        } else {
            const int nxt = cur ^ 1;
            if (l + 1 < L) {
                if (stage_in_flight[nxt]) {
                    const cudaError_t e = cudaEventSynchronize(copied_ev[nxt].ev);
                    if (e != cudaSuccess) { err = cuda_err_str("wait h_stage", e); return false; }
                }
                if (!stage_layer_bf16(model.layers[l + 1], loff, h_stage[nxt].ptr, err)) {
                    return false;
                }
                if (slot_used[nxt]) {
                    const cudaError_t e = cudaStreamWaitEvent(copy_stream.s, done_ev[nxt].ev, 0);
                    if (e != cudaSuccess) { err = cuda_err_str("copy wait done_ev", e); return false; }
                }
                cudaError_t e = cudaMemcpyAsync(d_slot[nxt].ptr, h_stage[nxt].ptr, layer_bytes,
                                                cudaMemcpyHostToDevice, copy_stream.s);
                if (e != cudaSuccess) { err = cuda_err_str("layer H2D", e); return false; }
                e = cudaEventRecord(copied_ev[nxt].ev, copy_stream.s);
                if (e != cudaSuccess) { err = cuda_err_str("record copied_ev", e); return false; }
                stage_in_flight[nxt] = true;
            }
            const cudaError_t e = cudaStreamWaitEvent(compute_s, copied_ev[cur].ev, 0);
            if (e != cudaSuccess) { err = cuda_err_str("compute wait copied_ev", e); return false; }
            lw_base = d_slot[cur].ptr;
        }

        const float* lv_vec = vecs_ptr + static_cast<size_t>(l) * vec_stride;
        const float* d_ln1_w = lv_vec + 0 * H;
        const float* d_ln1_b = lv_vec + 1 * H;
        const float* d_ln2_w = lv_vec + 2 * H;
        const float* d_ln2_b = lv_vec + 3 * H;
        const float* d_q_b = lv_vec + 4 * H;
        const float* d_k_b = lv_vec + 5 * H;
        const float* d_v_b = lv_vec + 6 * H;
        const float* d_out_b = lv_vec + 7 * H;
        const float* d_up_b = lv_vec + 8 * H;
        const float* d_down_b = lv_vec + 8 * H + I;

        k_layer_norm_f32<<<static_cast<unsigned>(T), 256, 0, compute_s>>>(
            d_x.ptr, d_ln1_w, d_ln1_b, d_norm.ptr, nullptr, H, model.eps);

        if (!gemm_bf16_nt(blas_h, d_norm.ptr, lw_base + loff.q, d_q.ptr, CUDA_R_16BF, T, H, H, "q_proj", err) ||
            !gemm_bf16_nt(blas_h, d_norm.ptr, lw_base + loff.k, d_k.ptr, CUDA_R_16BF, T, H, H, "k_proj", err) ||
            !gemm_bf16_nt(blas_h, d_norm.ptr, lw_base + loff.v, d_v.ptr, CUDA_R_16BF, T, H, H, "v_proj", err)) {
            return false;
        }

        k_bias_rope2d_transpose_bf16<<<grid_for(total_rope_pairs), 256, 0, compute_s>>>(
            d_q.ptr, d_q_b, use_windows ? d_win_to_raster.ptr : nullptr, d_q_bh.ptr, T, grid_w, n_head, head_dim);
        k_bias_rope2d_transpose_bf16<<<grid_for(total_rope_pairs), 256, 0, compute_s>>>(
            d_k.ptr, d_k_b, use_windows ? d_win_to_raster.ptr : nullptr, d_k_bh.ptr, T, grid_w, n_head, head_dim);
        k_bias_transpose_bf16<<<grid_for(th_elems), 256, 0, compute_s>>>(
            d_v.ptr, d_v_b, d_v_bh.ptr, T, n_head, head_dim);

        const long long stride_qkv = static_cast<long long>(T) * static_cast<long long>(head_dim);
        const bool is_global_layer = !use_windows || (((l + 1) % 4) == 0) || (l == L - 1);
        auto run_attn_span = [&](int woff, int wlen) -> bool {
            for (int qb = 0; qb < wlen; qb += q_chunk) {
                const int qt = std::min(q_chunk, wlen - qb);
                const long long stride_s = static_cast<long long>(wlen) * static_cast<long long>(qt);
                cublasStatus_t st = cublasGemmStridedBatchedEx(
                    blas_h,
                    CUBLAS_OP_T, CUBLAS_OP_N,
                    wlen, qt, head_dim,
                    &attn_scale,
                    d_k_bh.ptr + static_cast<size_t>(woff) * static_cast<size_t>(head_dim),
                    CUDA_R_16BF, head_dim, stride_qkv,
                    d_q_bh.ptr + static_cast<size_t>(woff + qb) * static_cast<size_t>(head_dim),
                    CUDA_R_16BF, head_dim, stride_qkv,
                    &zero,
                    d_s_chunk.ptr, CUDA_R_32F, wlen, stride_s,
                    n_head,
                    CUBLAS_COMPUTE_32F,
                    CUBLAS_GEMM_DEFAULT);
                if (st != CUBLAS_STATUS_SUCCESS) {
                    err = cublas_err_str("attn_qk", st);
                    return false;
                }
                k_softmax_f32_to_bf16<<<static_cast<unsigned>(n_head * qt), 256, 0, compute_s>>>(
                    d_s_chunk.ptr, d_p_chunk.ptr, wlen);
                st = cublasGemmStridedBatchedEx(
                    blas_h,
                    CUBLAS_OP_N, CUBLAS_OP_N,
                    head_dim, qt, wlen,
                    &one,
                    d_v_bh.ptr + static_cast<size_t>(woff) * static_cast<size_t>(head_dim),
                    CUDA_R_16BF, head_dim, stride_qkv,
                    d_p_chunk.ptr, CUDA_R_16BF, wlen, stride_s,
                    &zero,
                    d_attn_bh.ptr + static_cast<size_t>(woff + qb) * static_cast<size_t>(head_dim),
                    CUDA_R_16BF, head_dim, stride_qkv,
                    n_head,
                    CUBLAS_COMPUTE_32F,
                    CUBLAS_GEMM_DEFAULT);
                if (st != CUBLAS_STATUS_SUCCESS) {
                    err = cublas_err_str("attn_pv", st);
                    return false;
                }
            }
            return true;
        };
        if (is_global_layer) {
            if (!run_attn_span(0, T)) return false;
        } else {
            for (const auto& win : windows) {
                if (!run_attn_span(win.first, win.second)) return false;
            }
        }

        k_transpose_bh_to_th_bf16<<<grid_for(th_elems), 256, 0, compute_s>>>(
            d_attn_bh.ptr, d_attn_th.ptr, T, n_head, head_dim);
        if (!gemm_bf16_nt(blas_h, d_attn_th.ptr, lw_base + loff.out, d_branch.ptr, CUDA_R_16BF,
                          T, H, H, "out_proj", err)) {
            return false;
        }
        k_add_bias_residual_f32<<<grid_for(th_elems), 256, 0, compute_s>>>(
            d_x.ptr, d_branch.ptr, d_out_b, T, H);

        k_layer_norm_f32<<<static_cast<unsigned>(T), 256, 0, compute_s>>>(
            d_x.ptr, d_ln2_w, d_ln2_b, d_norm.ptr, nullptr, H, model.eps);
        if (!gemm_bf16_nt(blas_h, d_norm.ptr, lw_base + loff.up, d_ffn.ptr, CUDA_R_16BF,
                          T, I, H, "ffn_up", err)) {
            return false;
        }
        k_add_bias_gelu_bf16<<<grid_for(ti_elems), 256, 0, compute_s>>>(
            d_ffn.ptr, d_up_b, T, I);
        if (!gemm_bf16_nt(blas_h, d_ffn.ptr, lw_base + loff.down, d_branch.ptr, CUDA_R_16BF,
                          T, H, I, "ffn_down", err)) {
            return false;
        }
        k_add_bias_residual_f32<<<grid_for(th_elems), 256, 0, compute_s>>>(
            d_x.ptr, d_branch.ptr, d_down_b, T, H);

        if (!resident) {
            const cudaError_t e = cudaEventRecord(done_ev[cur].ev, compute_s);
            if (e != cudaSuccess) { err = cuda_err_str("record done_ev", e); return false; }
            slot_used[cur] = true;
        }

        if (capture_trace) {
            if (l == 0) {
                if (!download_f32(out.layer0_out, d_x.ptr, th_elems, compute_s, "trace_layer0", err)) return false;
                unpermute_trace(out.layer0_out);
            }
            if (l == mid_layer) {
                if (!download_f32(out.mid_out, d_x.ptr, th_elems, compute_s, "trace_mid", err)) return false;
                unpermute_trace(out.mid_out);
            }
        }
    }

    // Post-LN in place on d_x
    k_layer_norm_f32<<<static_cast<unsigned>(T), 256, 0, compute_s>>>(
        d_x.ptr, post_w_ptr, post_b_ptr, nullptr, d_x.ptr, H, model.eps);
    if (capture_trace) {
        if (!download_f32(out.final_out, d_x.ptr, th_elems, compute_s, "trace_final", err)) return false;
        unpermute_trace(out.final_out);
    }

    // 2x2 pixel-shuffle merge (unpermuting window order back to raster if use_windows)
    const size_t merged_elems = static_cast<size_t>(n_tok) * static_cast<size_t>(merged_dim);
    if (!d_merged_bf16.alloc(merged_elems, "d_merged_bf16", err)) return false;
    if (capture_trace && !d_merged_f32.alloc(merged_elems, "d_merged_f32", err)) return false;
    k_pixel_shuffle_f32_to_bf16<<<grid_for(merged_elems), 256, 0, compute_s>>>(
        d_x.ptr, use_windows ? d_raster_to_win.ptr : nullptr,
        d_merged_bf16.ptr, capture_trace ? d_merged_f32.ptr : nullptr, grid_w, grid_h, H, M);
    if (capture_trace && !download_f32(out.merged_out, d_merged_f32.ptr, merged_elems, compute_s, "trace_merged", err)) {
        return false;
    }

    // Projector: mm.0 (GELU) -> mm.1 (GELU) -> mm.2 (FP32) -> perception_emb_norm (RMSNorm eps=1e-5)
    const size_t h0_elems = static_cast<size_t>(n_tok) * static_cast<size_t>(model.mm0.n_out);
    const size_t h1_elems = static_cast<size_t>(n_tok) * static_cast<size_t>(model.mm1.n_out);
    const size_t proj_elems = static_cast<size_t>(n_tok) * static_cast<size_t>(model.proj_dim);
    if (!resident) {
        if (!upload_projector_bf16(model, local_mm0, local_mm1, local_mm2, err)) {
            return false;
        }
        mm0_ptr = local_mm0.ptr;
        mm1_ptr = local_mm1.ptr;
        mm2_ptr = local_mm2.ptr;
    }
    if (!d_h0.alloc(h0_elems, "d_h0", err) ||
        !d_h1.alloc(h1_elems, "d_h1", err) ||
        !d_proj.alloc(proj_elems, "d_proj", err)) {
        return false;
    }
    if (!gemm_bf16_nt(blas_h, d_merged_bf16.ptr, mm0_ptr, d_h0.ptr, CUDA_R_16BF,
                      n_tok, model.mm0.n_out, model.mm0.n_in, "mm0", err)) {
        return false;
    }
    k_gelu_bf16<<<grid_for(h0_elems), 256, 0, compute_s>>>(d_h0.ptr, h0_elems);
    if (!gemm_bf16_nt(blas_h, d_h0.ptr, mm1_ptr, d_h1.ptr, CUDA_R_16BF,
                      n_tok, model.mm1.n_out, model.mm1.n_in, "mm1", err)) {
        return false;
    }
    k_gelu_bf16<<<grid_for(h1_elems), 256, 0, compute_s>>>(d_h1.ptr, h1_elems);
    if (!gemm_bf16_nt(blas_h, d_h1.ptr, mm2_ptr, d_proj.ptr, CUDA_R_32F,
                      n_tok, model.mm2.n_out, model.mm2.n_in, "mm2", err)) {
        return false;
    }
    constexpr float kPerceptionEmbNormEps = 1e-5f;
    k_rms_norm_no_weight_f32<<<static_cast<unsigned>(n_tok), 256, 0, compute_s>>>(
        d_proj.ptr, model.mm2.n_out, kPerceptionEmbNormEps);
    {
        const cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess) { err = cuda_err_str("post-projector kernels", e); return false; }
    }

    if (!download_f32(out.proj_out, d_proj.ptr, proj_elems, compute_s, "proj_out D2H", err)) {
        return false;
    }
    if (!resident) {
        const cudaError_t e = cudaStreamSynchronize(copy_stream.s);
        if (e != cudaSuccess) { err = cuda_err_str("copy_stream sync", e); return false; }
    }

    const auto t_end = std::chrono::steady_clock::now();
    const double total_ms = std::chrono::duration<double, std::milli>(t_end - t_start).count();
    if (resident) {
        std::fprintf(stderr,
                     "[glimmer] vision_gpu (resident %s): grid=%dx%d tokens=%d layers=%d total=%.2f ms (persistent=%.1f MiB)\n",
                     resident_did_upload ? "cold-upload" : "cached",
                     grid_w, grid_h, n_tok, L, total_ms,
                     static_cast<double>(state->resident_bytes) / (1024.0 * 1024.0));
    } else {
        std::fprintf(stderr,
                     "[glimmer] vision_gpu (stream-2slot): grid=%dx%d tokens=%d layers=%d total=%.2f ms (transient_layer_buf=%.1f MiB, persistent=0.0 MiB)\n",
                     grid_w, grid_h, n_tok, L, total_ms,
                     2.0 * static_cast<double>(layer_bytes) / (1024.0 * 1024.0));
    }
    return true;
}

} // namespace strata::glimmer::vision_detail
