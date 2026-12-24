// SPDX-License-Identifier: MIT
// engine/src/glimmer/hip/glimmer_vision_hip.cu - Cleanroom zero-BLAS AMD HIP Vision encoder kernels
// Persistent BF16 weight cache (high-VRAM) + automatic low-VRAM streaming mode +
// 64x64 register-tiled BF16 GEMM + single-pass online-softmax ViT multi-head attention,
// with strict OOM/WDDM-budget fallback to the CPU path.

#include "../glimmer_vision_cuda.hpp"
#include "glimmer_hip_compat.hpp"

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <unordered_map>
#include <vector>

namespace strata::glimmer::vision_cuda {

namespace {

std::mutex g_vis_mu;
std::unordered_map<const void*, uint16_t*> g_wcache;
std::unordered_map<const void*, uint8_t*> g_wcache_q8;
uint16_t* g_w_stream = nullptr;
uint8_t* g_w_stream_q8 = nullptr;
size_t g_w_stream_cap = 0;
size_t g_w_stream_q8_cap = 0;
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
float* g_bd = nullptr;
size_t g_qcap = 0;
size_t g_kcap = 0;
size_t g_vcap = 0;
size_t g_ocap = 0;
size_t g_bcap = 0;

#ifdef _WIN32
// Allow small transient streaming allocations via hipMalloc even when WDDM reports 0 free VRAM;
// hipMalloc still returns OOM cleanly for fallback without starving persistent model caches.
constexpr size_t kStreamReserveBytes  = 0;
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

__device__ __forceinline__ float fp16_u16_to_f32(uint16_t h) {
    __half hv;
    *reinterpret_cast<uint16_t*>(&hv) = h;
    return __half2float(hv);
}

// Direct Q8_0 (34B / 32 elems) GEMM: zero host dequant, ~2x less PCIe traffic, 128x64 tile (8x4 reg/thread).
__global__ void __launch_bounds__(256) q8_0_gemm_tiled(
    const uint8_t* __restrict__ W,
    const float* __restrict__ x,
    float* __restrict__ y,
    int K, int N, int T) {
    constexpr int TO = 128;
    constexpr int TT = 64;
    constexpr int TK = 16;
    __shared__ float sw[TK][TO + 1];
    __shared__ float sx[TK][TT + 1];

    const int tid = static_cast<int>(threadIdx.x);
    const int o0 = static_cast<int>(blockIdx.y) * TO;
    const int t0 = static_cast<int>(blockIdx.x) * TT;
    const int tx = tid & 15;
    const int ty = tid >> 4;
    const size_t row_bytes = static_cast<size_t>(K >> 5) * 34u;
    const int x_t = tid >> 2;
    const int x_g = (tid & 3) * 4;

    float acc[8][4];
#pragma unroll
    for (int oi = 0; oi < 8; ++oi)
#pragma unroll
        for (int ti = 0; ti < 4; ++ti) acc[oi][ti] = 0.f;

    for (int k0 = 0; k0 < K; k0 += TK) {
        const int blk_idx = k0 >> 5;
        const int blk_off = k0 & 31;
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int w_o = (tid >> 2) + p * 64;
            const int w_g = (tid & 3) * 4;
            if (o0 + w_o < N && k0 + w_g < K) {
                const uint8_t* blk = W + static_cast<size_t>(o0 + w_o) * row_bytes + static_cast<size_t>(blk_idx) * 34u;
                const uint16_t d_bits = static_cast<uint16_t>(blk[0]) | (static_cast<uint16_t>(blk[1]) << 8);
                const float d = fp16_u16_to_f32(d_bits);
                const int8_t* qp = reinterpret_cast<const int8_t*>(blk + 2) + blk_off + w_g;
                sw[w_g + 0][w_o] = d * static_cast<float>(qp[0]);
                sw[w_g + 1][w_o] = d * static_cast<float>(qp[1]);
                sw[w_g + 2][w_o] = d * static_cast<float>(qp[2]);
                sw[w_g + 3][w_o] = d * static_cast<float>(qp[3]);
            } else {
                sw[w_g + 0][w_o] = sw[w_g + 1][w_o] = sw[w_g + 2][w_o] = sw[w_g + 3][w_o] = 0.f;
            }
        }
        if (t0 + x_t < T && k0 + x_g < K) {
            const float* xp = x + static_cast<size_t>(t0 + x_t) * static_cast<size_t>(K) + k0 + x_g;
            const float4 xv4 = *reinterpret_cast<const float4*>(xp);
            sx[x_g + 0][x_t] = xv4.x;
            sx[x_g + 1][x_t] = xv4.y;
            sx[x_g + 2][x_t] = xv4.z;
            sx[x_g + 3][x_t] = xv4.w;
        } else {
            sx[x_g + 0][x_t] = sx[x_g + 1][x_t] = sx[x_g + 2][x_t] = sx[x_g + 3][x_t] = 0.f;
        }
        __syncthreads();

#pragma unroll
        for (int kk = 0; kk < TK; ++kk) {
            float wv[8], xv[4];
#pragma unroll
            for (int oi = 0; oi < 8; ++oi) wv[oi] = sw[kk][ty * 8 + oi];
#pragma unroll
            for (int ti = 0; ti < 4; ++ti) xv[ti] = sx[kk][tx * 4 + ti];
#pragma unroll
            for (int oi = 0; oi < 8; ++oi)
#pragma unroll
                for (int ti = 0; ti < 4; ++ti) acc[oi][ti] = fmaf(wv[oi], xv[ti], acc[oi][ti]);
        }
        __syncthreads();
    }

#pragma unroll
    for (int ti = 0; ti < 4; ++ti) {
        const int t = t0 + tx * 4 + ti;
        if (t < T) {
            float* yt = y + static_cast<size_t>(t) * static_cast<size_t>(N);
#pragma unroll
            for (int oi = 0; oi < 8; ++oi) {
                const int o = o0 + ty * 8 + oi;
                if (o < N) yt[o] = acc[oi][ti];
            }
        }
    }
}

__global__ void __launch_bounds__(256) gelu_inplace_kernel(
    float* __restrict__ x, const float* __restrict__ bias, int N, size_t n) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        const float v = bias ? (x[i] + bias[i % static_cast<size_t>(N)]) : x[i];
        const float c = 0.7978845608f * (v + 0.044715f * v * v * v);
        x[i] = 0.5f * v * (1.0f + tanhf(c));
    }
}

// SMEM-tiled (TK=16) online-softmax bidirectional ViT multi-head self-attention.
__global__ void __launch_bounds__(256) attn_heads_kernel(
    const float* __restrict__ Q,
    const float* __restrict__ K,
    const float* __restrict__ V,
    float* __restrict__ O,
    int P, int H, int D, float scale) {
    constexpr int LQ = 8;
    constexpr int E = 16;
    constexpr int TK = 16;
    __shared__ float sk[TK][128];
    __shared__ float sv[TK][128];

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & (LQ - 1);
    const int t = static_cast<int>(blockIdx.x) * (static_cast<int>(blockDim.x) / LQ) + (tid / LQ);
    const bool active = (t < P);
    const int tt = active ? t : 0;
    const int d0 = static_cast<int>(blockIdx.y) * D;
    const float* qp = Q + static_cast<size_t>(tt) * static_cast<size_t>(H) + d0;

    float q[E], o[E];
#pragma unroll
    for (int i = 0; i < E; ++i) {
        const int idx = lane + LQ * i;
        q[i] = (idx < D) ? qp[idx] : 0.f;
        o[i] = 0.f;
    }

    float mx = -3.402823466e+38f;
    float sum = 0.f;
    const int tile_elems = TK * D;

    for (int s0 = 0; s0 < P; s0 += TK) {
        const int valid = (s0 + TK <= P) ? TK : (P - s0);
        for (int i = tid; i < tile_elems; i += 256) {
            const int sr = i / D;
            const int dd = i % D;
            if (sr < valid) {
                const size_t goff = static_cast<size_t>(s0 + sr) * static_cast<size_t>(H) + d0 + dd;
                sk[sr][dd] = K[goff];
                sv[sr][dd] = V[goff];
            }
        }
        __syncthreads();

        for (int sr = 0; sr < valid; ++sr) {
            float d = 0.f;
#pragma unroll
            for (int i = 0; i < E; ++i) {
                const int idx = lane + LQ * i;
                if (idx < D) d = fmaf(q[i], sk[sr][idx], d);
            }
#pragma unroll
            for (int off = LQ / 2; off > 0; off >>= 1) d += __shfl_xor(d, off, LQ);
            d *= scale;
            if (d > mx) {
                const float corr = __expf(mx - d);
                sum = sum * corr + 1.0f;
#pragma unroll
                for (int i = 0; i < E; ++i) {
                    const int idx = lane + LQ * i;
                    if (idx < D) o[i] = fmaf(o[i], corr, sv[sr][idx]);
                }
                mx = d;
            } else {
                const float w = __expf(d - mx);
                sum += w;
#pragma unroll
                for (int i = 0; i < E; ++i) {
                    const int idx = lane + LQ * i;
                    if (idx < D) o[i] = fmaf(w, sv[sr][idx], o[i]);
                }
            }
        }
        __syncthreads();
    }

    const float inv = (sum > 0.f) ? (1.0f / sum) : 0.0f;
    if (active) {
        float* op = O + static_cast<size_t>(tt) * static_cast<size_t>(H) + d0;
#pragma unroll
        for (int i = 0; i < E; ++i) {
            const int idx = lane + LQ * i;
            if (idx < D) op[idx] = o[i] * inv;
        }
    }
}

size_t query_free_vram() {
    size_t free_b = 0, total_b = 0;
    if (strata::glimmer::hip_compat::mem_get_info(&free_b, &total_b) != hipSuccess) {
        (void)hipGetLastError();
        return 0;
    }
    return free_b;
}

bool grow_f32_buf(float*& p, size_t& cap, size_t need, size_t reserve_bytes) {
    if (need <= cap) return true;
    const size_t bytes = need * sizeof(float);
    const size_t old_bytes = cap * sizeof(float);
    if (reserve_bytes > 0) {
        const size_t free_b = query_free_vram();
        if (free_b + old_bytes < bytes + reserve_bytes) return false;
    }
    if (p) { (void)hipFree(p); p = nullptr; cap = 0; }
    if (hipMalloc(&p, bytes) != hipSuccess) { (void)hipGetLastError(); p = nullptr; cap = 0; return false; }
    cap = need;
    return true;
}

bool grow_u16_buf(uint16_t*& p, size_t& cap, size_t need, size_t reserve_bytes) {
    if (need <= cap) return true;
    const size_t bytes = need * sizeof(uint16_t);
    const size_t old_bytes = cap * sizeof(uint16_t);
    if (reserve_bytes > 0) {
        const size_t free_b = query_free_vram();
        if (free_b + old_bytes < bytes + reserve_bytes) return false;
    }
    if (p) { (void)hipFree(p); p = nullptr; cap = 0; }
    if (hipMalloc(&p, bytes) != hipSuccess) { (void)hipGetLastError(); p = nullptr; cap = 0; return false; }
    cap = need;
    return true;
}

bool grow_u8_buf(uint8_t*& p, size_t& cap, size_t need) {
    if (need <= cap) return true;
    if (p) { (void)hipFree(p); p = nullptr; cap = 0; }
    if (hipMalloc(&p, need) != hipSuccess) { (void)hipGetLastError(); p = nullptr; cap = 0; return false; }
    cap = need;
    return true;
}

void free_attn_scratch_locked() {
    if (g_qd) { (void)hipFree(g_qd); g_qd = nullptr; g_qcap = 0; }
    if (g_kd) { (void)hipFree(g_kd); g_kd = nullptr; g_kcap = 0; }
    if (g_vd) { (void)hipFree(g_vd); g_vd = nullptr; g_vcap = 0; }
    if (g_od) { (void)hipFree(g_od); g_od = nullptr; g_ocap = 0; }
    if (g_bd) { (void)hipFree(g_bd); g_bd = nullptr; g_bcap = 0; }
}

void free_gemm_scratch_locked() {
    if (g_w_stream) { (void)hipFree(g_w_stream); g_w_stream = nullptr; g_w_stream_cap = 0; }
    if (g_w_stream_q8) { (void)hipFree(g_w_stream_q8); g_w_stream_q8 = nullptr; g_w_stream_q8_cap = 0; }
    if (g_xd) { (void)hipFree(g_xd); g_xd = nullptr; g_xcap = 0; }
    if (g_yd) { (void)hipFree(g_yd); g_yd = nullptr; g_ycap = 0; }
    g_staged_x = nullptr;
    g_staged_n = 0;
}

void free_scratch_locked() {
    free_gemm_scratch_locked();
    free_attn_scratch_locked();
}

} // namespace

bool has_cached_weight(const void* cache_key) {
    if (!cache_key) return false;
    std::lock_guard<std::mutex> lock(g_vis_mu);
    return g_wcache.find(cache_key) != g_wcache.end() || g_wcache_q8.find(cache_key) != g_wcache_q8.end();
}

bool linear_q8_0(const void* cache_key, const uint8_t* w_q8_host,
                 int n_in, int n_out, const float* x_host, float* y_host,
                 int T, bool x_staged) {
    if (!cache_key || !y_host || n_in <= 0 || (n_in & 31) != 0 || n_out <= 0 || T <= 0) return false;
    if (!x_host && !x_staged) return false;
    std::lock_guard<std::mutex> lock(g_vis_mu);
    (void)hipSetDevice(0);

    const uint8_t* d_w = nullptr;
    auto wit = g_wcache_q8.find(cache_key);
    if (wit != g_wcache_q8.end()) {
        d_w = wit->second;
    } else {
        if (!w_q8_host) return false;
        const size_t wbytes = static_cast<size_t>(n_out) * static_cast<size_t>(n_in >> 5) * 34u;
        const size_t free_b = query_free_vram();
        if (!g_used_streaming && free_b >= wbytes + kPersistReserveBytes) {
            uint8_t* d = nullptr;
            if (hipMalloc(&d, wbytes) == hipSuccess) {
                if (hipMemcpy(d, w_q8_host, wbytes, hipMemcpyHostToDevice) == hipSuccess) {
                    wit = g_wcache_q8.emplace(cache_key, d).first;
                    d_w = wit->second;
                } else {
                    (void)hipFree(d);
                    (void)hipGetLastError();
                }
            } else {
                (void)hipGetLastError();
            }
        }
        if (!d_w) {
            g_used_streaming = true;
            if (!grow_u8_buf(g_w_stream_q8, g_w_stream_q8_cap, wbytes)) {
                free_attn_scratch_locked();
                if (!grow_u8_buf(g_w_stream_q8, g_w_stream_q8_cap, wbytes)) return false;
            }
            if (hipMemcpy(g_w_stream_q8, w_q8_host, wbytes, hipMemcpyHostToDevice) != hipSuccess) {
                (void)hipGetLastError();
                return false;
            }
            d_w = g_w_stream_q8;
        }
    }

    const size_t xn = static_cast<size_t>(T) * static_cast<size_t>(n_in);
    const size_t yn = static_cast<size_t>(T) * static_cast<size_t>(n_out);
    if (!(x_staged && xn == g_staged_n && (x_host == nullptr || x_host == g_staged_x))) {
        if (!x_host) return false;
        if (!grow_f32_buf(g_xd, g_xcap, xn, 0)) return false;
        if (hipMemcpy(g_xd, x_host, xn * sizeof(float), hipMemcpyHostToDevice) != hipSuccess) {
            g_staged_x = nullptr; g_staged_n = 0;
            (void)hipGetLastError(); return false;
        }
        g_staged_x = x_host; g_staged_n = xn;
    }
    if (!grow_f32_buf(g_yd, g_ycap, yn, 0)) return false;
    const dim3 grid(static_cast<unsigned>((T + 63) / 64), static_cast<unsigned>((n_out + 127) / 128));
    hipLaunchKernelGGL(q8_0_gemm_tiled, grid, dim3(256), 0, 0, d_w, g_xd, g_yd, n_in, n_out, T);
    if (hipGetLastError() != hipSuccess) return false;
    if (hipMemcpy(y_host, g_yd, yn * sizeof(float), hipMemcpyDeviceToHost) != hipSuccess) {
        (void)hipGetLastError(); return false;
    }
    return true;
}

bool linear_q8_0_gelu_stage(const void* cache_key, const uint8_t* w_q8_host,
                            const float* bias_host,
                            int n_in, int n_out, const float* x_host, int T) {
    if (!cache_key || !x_host || n_in <= 0 || (n_in & 31) != 0 || n_out <= 0 || T <= 0) return false;
    std::lock_guard<std::mutex> lock(g_vis_mu);
    (void)hipSetDevice(0);

    const uint8_t* d_w = nullptr;
    auto wit = g_wcache_q8.find(cache_key);
    if (wit != g_wcache_q8.end()) {
        d_w = wit->second;
    } else {
        if (!w_q8_host) return false;
        const size_t wbytes = static_cast<size_t>(n_out) * static_cast<size_t>(n_in >> 5) * 34u;
        const size_t free_b = query_free_vram();
        if (!g_used_streaming && free_b >= wbytes + kPersistReserveBytes) {
            uint8_t* d = nullptr;
            if (hipMalloc(&d, wbytes) == hipSuccess) {
                if (hipMemcpy(d, w_q8_host, wbytes, hipMemcpyHostToDevice) == hipSuccess) {
                    wit = g_wcache_q8.emplace(cache_key, d).first;
                    d_w = wit->second;
                } else { (void)hipFree(d); (void)hipGetLastError(); }
            } else { (void)hipGetLastError(); }
        }
        if (!d_w) {
            g_used_streaming = true;
            if (!grow_u8_buf(g_w_stream_q8, g_w_stream_q8_cap, wbytes)) {
                free_attn_scratch_locked();
                if (!grow_u8_buf(g_w_stream_q8, g_w_stream_q8_cap, wbytes)) return false;
            }
            if (hipMemcpy(g_w_stream_q8, w_q8_host, wbytes, hipMemcpyHostToDevice) != hipSuccess) {
                (void)hipGetLastError(); return false;
            }
            d_w = g_w_stream_q8;
        }
    }

    const size_t xn = static_cast<size_t>(T) * static_cast<size_t>(n_in);
    const size_t yn = static_cast<size_t>(T) * static_cast<size_t>(n_out);
    if (!grow_f32_buf(g_xd, g_xcap, xn, 0) || !grow_f32_buf(g_yd, g_ycap, yn, 0)) return false;
    if (bias_host) {
        if (!grow_f32_buf(g_bd, g_bcap, static_cast<size_t>(n_out), 0)) return false;
        if (hipMemcpy(g_bd, bias_host, static_cast<size_t>(n_out) * sizeof(float), hipMemcpyHostToDevice) != hipSuccess) {
            (void)hipGetLastError(); return false;
        }
    }
    if (hipMemcpy(g_xd, x_host, xn * sizeof(float), hipMemcpyHostToDevice) != hipSuccess) {
        g_staged_x = nullptr; g_staged_n = 0; (void)hipGetLastError(); return false;
    }
    const dim3 grid(static_cast<unsigned>((T + 63) / 64), static_cast<unsigned>((n_out + 127) / 128));
    hipLaunchKernelGGL(q8_0_gemm_tiled, grid, dim3(256), 0, 0, d_w, g_xd, g_yd, n_in, n_out, T);
    if (hipGetLastError() != hipSuccess) return false;
    const unsigned gblocks = static_cast<unsigned>((yn + 255) / 256);
    hipLaunchKernelGGL(gelu_inplace_kernel, dim3(gblocks), dim3(256), 0, 0, g_yd, bias_host ? g_bd : nullptr, n_out, yn);
    if (hipGetLastError() != hipSuccess) return false;
    std::swap(g_xd, g_yd);
    std::swap(g_xcap, g_ycap);
    g_staged_x = nullptr; g_staged_n = yn;
    return true;
}

bool linear_bf16(const void* cache_key, const uint16_t* w_bf16_host,
                 int n_in, int n_out, const float* x_host, float* y_host,
                 int T, bool x_staged) {
    if (!cache_key || !x_host || !y_host || n_in <= 0 || n_out <= 0 || T <= 0) return false;
    std::lock_guard<std::mutex> lock(g_vis_mu);
    (void)hipSetDevice(0);

    const uint16_t* d_w = nullptr;
    auto wit = g_wcache.find(cache_key);
    if (wit != g_wcache.end()) {
        d_w = wit->second;
    } else {
        if (!w_bf16_host) return false;
        const size_t wn = static_cast<size_t>(n_in) * static_cast<size_t>(n_out);
        const size_t wbytes = wn * sizeof(uint16_t);
        const size_t free_b = query_free_vram();
        if (!g_used_streaming && free_b >= wbytes + kPersistReserveBytes) {
            uint16_t* d = nullptr;
            if (hipMalloc(&d, wbytes) == hipSuccess) {
                if (hipMemcpy(d, w_bf16_host, wbytes, hipMemcpyHostToDevice) == hipSuccess) {
                    wit = g_wcache.emplace(cache_key, d).first;
                    d_w = wit->second;
                } else {
                    (void)hipFree(d);
                    (void)hipGetLastError();
                }
            } else {
                (void)hipGetLastError();
            }
        }
        if (!d_w) {
            // Low-VRAM streaming mode: single reusable BF16 weight buffer (~28 MiB max), freed after encode.
            g_used_streaming = true;
            if (!grow_u16_buf(g_w_stream, g_w_stream_cap, wn, kStreamReserveBytes)) {
                free_attn_scratch_locked();
                if (!grow_u16_buf(g_w_stream, g_w_stream_cap, wn, kStreamReserveBytes)) {
                    return false;
                }
            }
            if (hipMemcpy(g_w_stream, w_bf16_host, wbytes, hipMemcpyHostToDevice) != hipSuccess) {
                (void)hipGetLastError();
                return false;
            }
            d_w = g_w_stream;
        }
    }

    // Choose T_chunk so X + Y staging fits safely within available VRAM/WDDM headroom.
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
            if (hipMemcpy(g_xd, x_src, xn * sizeof(float), hipMemcpyHostToDevice) != hipSuccess) {
                g_staged_x = nullptr;
                g_staged_n = 0;
                (void)hipGetLastError();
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
        hipLaunchKernelGGL(bf16_gemm_tiled, grid, dim3(256), 0, 0, d_w, g_xd, g_yd, n_in, n_out, cur_t);
        if (hipGetLastError() != hipSuccess) return false;
        if (hipMemcpy(y_dst, g_yd, yn * sizeof(float), hipMemcpyDeviceToHost) != hipSuccess) {
            (void)hipGetLastError();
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
    (void)hipSetDevice(0);

    const size_t full_n = static_cast<size_t>(P) * static_cast<size_t>(H);
    const size_t full_bytes = 4u * full_n * sizeof(float);
    const size_t cur_bytes = (g_qcap + g_kcap + g_vcap + g_ocap) * sizeof(float);
    const size_t free_b = query_free_vram();
    const size_t avail = (free_b + cur_bytes > kStreamReserveBytes)
                             ? (free_b + cur_bytes - kStreamReserveBytes)
                             : 0u;

    int heads_chunk = n_head;
    if (kStreamReserveBytes > 0 && full_bytes > avail) {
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
        if (hipMemcpy(g_qd, q_host, full_n * sizeof(float), hipMemcpyHostToDevice) != hipSuccess ||
            hipMemcpy(g_kd, k_host, full_n * sizeof(float), hipMemcpyHostToDevice) != hipSuccess ||
            hipMemcpy(g_vd, v_host, full_n * sizeof(float), hipMemcpyHostToDevice) != hipSuccess) {
            (void)hipGetLastError();
            return false;
        }
        const dim3 grid(static_cast<unsigned>((P + kPerBlock - 1) / kPerBlock), static_cast<unsigned>(n_head));
        hipLaunchKernelGGL(attn_heads_kernel, grid, dim3(kThreads), 0, 0, g_qd, g_kd, g_vd, g_od, P, H, D, scale);
        if (hipGetLastError() != hipSuccess) return false;
        if (hipMemcpy(out_host, g_od, full_n * sizeof(float), hipMemcpyDeviceToHost) != hipSuccess) {
            (void)hipGetLastError();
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
        if (hipMemcpy(g_qd, hq.data(), cur_n * sizeof(float), hipMemcpyHostToDevice) != hipSuccess ||
            hipMemcpy(g_kd, hk.data(), cur_n * sizeof(float), hipMemcpyHostToDevice) != hipSuccess ||
            hipMemcpy(g_vd, hv.data(), cur_n * sizeof(float), hipMemcpyHostToDevice) != hipSuccess) {
            (void)hipGetLastError();
            return false;
        }
        const dim3 grid(static_cast<unsigned>((P + kPerBlock - 1) / kPerBlock), static_cast<unsigned>(hc));
        hipLaunchKernelGGL(attn_heads_kernel, grid, dim3(kThreads), 0, 0, g_qd, g_kd, g_vd, g_od, P, cur_h, D, scale);
        if (hipGetLastError() != hipSuccess) return false;
        if (hipMemcpy(ho.data(), g_od, cur_n * sizeof(float), hipMemcpyDeviceToHost) != hipSuccess) {
            (void)hipGetLastError();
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
        if (kv.second) (void)hipFree(kv.second);
    }
    g_wcache.clear();
    for (auto& kv : g_wcache_q8) {
        if (kv.second) (void)hipFree(kv.second);
    }
    g_wcache_q8.clear();
    free_scratch_locked();
    g_used_streaming = false;
}

} // namespace strata::glimmer::vision_cuda
