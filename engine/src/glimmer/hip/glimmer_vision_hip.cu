// SPDX-License-Identifier: MIT
// engine/src/glimmer/hip/glimmer_vision_hip.cu - Cleanroom zero-BLAS AMD HIP Vision encoder kernels
// Persistent BF16 weight cache + tiled BF16 GEMM + lane-shuffle ViT multi-head attention,
// with strict OOM/WDDM-budget fallback to the CPU path.

#include "../glimmer_vision_cuda.hpp"
#include "glimmer_hip_compat.hpp"

#include <hip/hip_runtime.h>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <unordered_map>

namespace strata::glimmer::vision_cuda {

namespace {

std::mutex g_vis_mu;
std::unordered_map<const void*, uint16_t*> g_wcache;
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

__device__ __forceinline__ float bf16_u16_to_f32(uint16_t h) {
    return __uint_as_float(static_cast<uint32_t>(h) << 16);
}

// y[t][o] = sum_k x[t][k] * bf16_w[o][k], 32x32 output tiles with K=32 staged in LDS.
__global__ void __launch_bounds__(256) bf16_gemm_tiled(
    const uint16_t* __restrict__ W,
    const float* __restrict__ x,
    float* __restrict__ y,
    int K, int N, int T) {
    constexpr int TO = 32;
    constexpr int TT = 32;
    constexpr int TK = 32;
    __shared__ float sw[TO][TK];
    __shared__ float sx[TT][TK];

    const int o0 = static_cast<int>(blockIdx.y) * TO;
    const int t0 = static_cast<int>(blockIdx.x) * TT;
    const int r = static_cast<int>(threadIdx.x) >> 5;   // 8 groups -> o = r + 8*oi
    const int l = static_cast<int>(threadIdx.x) & 31;   // 32 lanes -> t = t0 + l
    float acc[4] = {0.f, 0.f, 0.f, 0.f};

    for (int k0 = 0; k0 < K; k0 += TK) {
        for (int i = static_cast<int>(threadIdx.x); i < TO * TK; i += static_cast<int>(blockDim.x)) {
            const int o = i / TK;
            const int kk = i % TK;
            sw[o][kk] = (o0 + o < N && k0 + kk < K)
                            ? bf16_u16_to_f32(W[static_cast<size_t>(o0 + o) * static_cast<size_t>(K) + k0 + kk])
                            : 0.f;
        }
        for (int i = static_cast<int>(threadIdx.x); i < TT * TK; i += static_cast<int>(blockDim.x)) {
            const int t = i / TK;
            const int kk = i % TK;
            sx[t][kk] = (t0 + t < T && k0 + kk < K)
                            ? x[static_cast<size_t>(t0 + t) * static_cast<size_t>(K) + k0 + kk]
                            : 0.f;
        }
        __syncthreads();

#pragma unroll
        for (int oi = 0; oi < 4; ++oi) {
            const int o = r + 8 * oi;
            float a = 0.f;
#pragma unroll
            for (int kk = 0; kk < TK; ++kk) {
                a = fmaf(sw[o][kk], sx[l][kk], a);
            }
            acc[oi] += a;
        }
        __syncthreads();
    }

    const int t = t0 + l;
    if (t < T) {
#pragma unroll
        for (int oi = 0; oi < 4; ++oi) {
            const int o = o0 + r + 8 * oi;
            if (o < N) {
                y[static_cast<size_t>(t) * static_cast<size_t>(N) + o] = acc[oi];
            }
        }
    }
}

// One ViT encoder layer's bidirectional multi-head self-attention:
// 8-lane sub-group owns one (head, query), splitting head_dim <= 128 across 8 lanes x 16 elems.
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
            s += __shfl_xor(s, off, LQ);
        }
        return s * scale;
    };

    float mx = -INFINITY;
    for (int s = 0; s < P; ++s) {
        const float d = dot(K + static_cast<size_t>(s) * static_cast<size_t>(H) + d0);
        if (d > mx) mx = d;
    }
    float sum = 0.f;
    for (int s = 0; s < P; ++s) {
        sum += expf(dot(K + static_cast<size_t>(s) * static_cast<size_t>(H) + d0) - mx);
    }
    const float inv = (sum > 0.f) ? (1.0f / sum) : 0.0f;
    for (int s = 0; s < P; ++s) {
        const float w = expf(dot(K + static_cast<size_t>(s) * static_cast<size_t>(H) + d0) - mx) * inv;
        const float* row = V + static_cast<size_t>(s) * static_cast<size_t>(H) + d0;
#pragma unroll
        for (int i = 0; i < E; ++i) {
            if (lane + LQ * i < D) o[i] = fmaf(w, row[lane + LQ * i], o[i]);
        }
    }

    if (active) {
        float* op = O + static_cast<size_t>(tt) * static_cast<size_t>(H) + d0;
#pragma unroll
        for (int i = 0; i < E; ++i) {
            if (lane + LQ * i < D) op[lane + LQ * i] = o[i];
        }
    }
}

bool has_safe_vram_headroom(size_t need_bytes) {
    size_t free_b = 0, total_b = 0;
    if (strata::glimmer::hip_compat::mem_get_info(&free_b, &total_b) != hipSuccess) {
        (void)hipGetLastError();
        return false;
    }
    // Preserve >= 512 MiB of dedicated VRAM/WDDM budget so lazy GPU vision never triggers WDDM spill.
    return free_b >= need_bytes + (512ull << 20);
}

bool grow_f32_buf(float*& p, size_t& cap, size_t need) {
    if (need <= cap) return true;
    const size_t bytes = need * sizeof(float);
    if (!has_safe_vram_headroom(bytes)) return false;
    if (p) {
        (void)hipFree(p);
        p = nullptr;
        cap = 0;
    }
    if (hipMalloc(&p, bytes) != hipSuccess) {
        (void)hipGetLastError();
        p = nullptr;
        cap = 0;
        return false;
    }
    cap = need;
    return true;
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
    (void)hipSetDevice(0);

    auto wit = g_wcache.find(cache_key);
    if (wit == g_wcache.end()) {
        if (!w_bf16_host) return false;
        const size_t wn = static_cast<size_t>(n_in) * static_cast<size_t>(n_out);
        const size_t wbytes = wn * sizeof(uint16_t);
        if (!has_safe_vram_headroom(wbytes)) return false;
        uint16_t* d = nullptr;
        if (hipMalloc(&d, wbytes) != hipSuccess) {
            (void)hipGetLastError();
            return false;
        }
        if (hipMemcpy(d, w_bf16_host, wbytes, hipMemcpyHostToDevice) != hipSuccess) {
            (void)hipFree(d);
            (void)hipGetLastError();
            return false;
        }
        wit = g_wcache.emplace(cache_key, d).first;
    }

    const size_t xn = static_cast<size_t>(T) * static_cast<size_t>(n_in);
    const size_t yn = static_cast<size_t>(T) * static_cast<size_t>(n_out);
    if (xn > g_xcap) {
        g_staged_x = nullptr;
        g_staged_n = 0;
        if (!grow_f32_buf(g_xd, g_xcap, xn)) return false;
    }
    if (!grow_f32_buf(g_yd, g_ycap, yn)) return false;

    if (!(x_staged && x_host == g_staged_x && xn == g_staged_n)) {
        if (hipMemcpy(g_xd, x_host, xn * sizeof(float), hipMemcpyHostToDevice) != hipSuccess) {
            g_staged_x = nullptr;
            g_staged_n = 0;
            (void)hipGetLastError();
            return false;
        }
        g_staged_x = x_host;
        g_staged_n = xn;
    }

    const dim3 grid(static_cast<unsigned>((T + 31) / 32), static_cast<unsigned>((n_out + 31) / 32));
    hipLaunchKernelGGL(bf16_gemm_tiled, grid, dim3(256), 0, 0, wit->second, g_xd, g_yd, n_in, n_out, T);
    if (hipGetLastError() != hipSuccess) return false;
    if (hipMemcpy(y_host, g_yd, yn * sizeof(float), hipMemcpyDeviceToHost) != hipSuccess) {
        (void)hipGetLastError();
        return false;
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

    const size_t n = static_cast<size_t>(P) * static_cast<size_t>(H);
    if (!grow_f32_buf(g_qd, g_qcap, n) || !grow_f32_buf(g_kd, g_kcap, n) ||
        !grow_f32_buf(g_vd, g_vcap, n) || !grow_f32_buf(g_od, g_ocap, n)) {
        return false;
    }
    if (hipMemcpy(g_qd, q_host, n * sizeof(float), hipMemcpyHostToDevice) != hipSuccess ||
        hipMemcpy(g_kd, k_host, n * sizeof(float), hipMemcpyHostToDevice) != hipSuccess ||
        hipMemcpy(g_vd, v_host, n * sizeof(float), hipMemcpyHostToDevice) != hipSuccess) {
        (void)hipGetLastError();
        return false;
    }
    constexpr int LQ = 8;
    constexpr int kThreads = 256;
    constexpr int kPerBlock = kThreads / LQ;
    const dim3 grid(static_cast<unsigned>((P + kPerBlock - 1) / kPerBlock), static_cast<unsigned>(n_head));
    hipLaunchKernelGGL(attn_heads_kernel, grid, dim3(kThreads), 0, 0, g_qd, g_kd, g_vd, g_od, P, H, D, scale);
    if (hipGetLastError() != hipSuccess) return false;
    if (hipMemcpy(out_host, g_od, n * sizeof(float), hipMemcpyDeviceToHost) != hipSuccess) {
        (void)hipGetLastError();
        return false;
    }
    return true;
}

void clear_cache() {
    std::lock_guard<std::mutex> lock(g_vis_mu);
    for (auto& kv : g_wcache) {
        if (kv.second) (void)hipFree(kv.second);
    }
    g_wcache.clear();
    if (g_xd) { (void)hipFree(g_xd); g_xd = nullptr; g_xcap = 0; }
    if (g_yd) { (void)hipFree(g_yd); g_yd = nullptr; g_ycap = 0; }
    if (g_qd) { (void)hipFree(g_qd); g_qd = nullptr; g_qcap = 0; }
    if (g_kd) { (void)hipFree(g_kd); g_kd = nullptr; g_kcap = 0; }
    if (g_vd) { (void)hipFree(g_vd); g_vd = nullptr; g_vcap = 0; }
    if (g_od) { (void)hipFree(g_od); g_od = nullptr; g_ocap = 0; }
    g_staged_x = nullptr;
    g_staged_n = 0;
}

} // namespace strata::glimmer::vision_cuda
