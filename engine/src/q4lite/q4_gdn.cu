// src/q4lite/q4_gdn.cu - see q4_gdn.hpp.  The recurrence kernels are Flash-Next's (fused_gdn.cu, verify_kernels.cu, prefill/gdn_chunk.cu) compiled at the
// q4_lite geometry with STRATA_GDN_PAIR_GROUPED; this file adds the small glue kernels whose contract differs from the GGUF engine's (gates from raw projections,
// a prefill-form conv + silu + l2 kernel, the gated norm of the chunk path).  Plain CUDA: no tensor cores, no PTX, warp size 32 only in the reductions.
#include "q4_gdn.hpp"
#include "q4_arch_switches.hpp"
#include "q4_gdn_tc.hpp"
#include "q4_bw.hpp"
#include "q4_r9700.hpp"
#include "q4_halo.hpp"
#include "q4_r9700_pf.hpp"
#include "q4_gdn_halo.cuh"

#include "strata/core/geometry.hpp"
#include "strata/core/q4_arch_switch.hpp"
#include "strata/kernels/fused_gdn.hpp"
#include "strata/kernels/gdn_pairing.hpp"
#include "strata/kernels/verify_kernels.hpp"
#include "strata/prefill/gdn_chunk.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace strata::q4lite {
namespace {

constexpr int S = 128;       // head dim == the kernels' compile-time state size
constexpr int kWarp = 32;    // reduction width (the kernels below only need a power of two <= 32)
constexpr float kEps = 1e-6f;

// ssm_a = -exp(A_log)
__global__ void ssm_a_kernel(const float* __restrict__ A_log, float* __restrict__ out, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = -expf(A_log[i]);
}

// gate = ssm_a * softplus(a + dt_bias)  (ssm_a = -exp(A_log)),  beta = sigmoid(b);  F.softplus: x > 20 ? x : log1p(exp(x))
__global__ void gates_kernel(const float* __restrict__ a, const float* __restrict__ b, const float* __restrict__ dt,
                             const float* __restrict__ ssm_a, float* __restrict__ gate, float* __restrict__ beta, int hv, int total) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const int h = i % hv;
    const float v = a[i] + dt[h];
    const float sp = (v > 20.0f) ? v : ((v < -20.0f) ? 0.0f : log1pf(__expf(v)));
    gate[i] = sp * ssm_a[h];
    beta[i] = __fdividef(1.0f, 1.0f + __expf(-b[i]));
}

// Prefill-form conv: for token t and channel c, out = silu(sum_k w[c][k] * x[t - 3 + k]) with x = [hist(3) | qkv_0 .. qkv_{N-1}] (tap 0 = oldest);
// the first qk_heads 128-channel blocks (q then k) are then l2-normalised (x / sqrt(sum + eps), eps 1e-6).  Grid (N, conv_dim / 128), block 128.
// History is read, NOT written (conv_hist_kernel does that after every block has read it).
__global__ void __launch_bounds__(S) conv_l2_kernel(const float* __restrict__ hist, const float* __restrict__ qkv, const float* __restrict__ w,
                                                    float* __restrict__ h, int C, int qk_heads, float eps) {
    __shared__ float part[S / kWarp];
    const int t = blockIdx.x;
    const int c = blockIdx.y * S + threadIdx.x;
    float x[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int j = t - 3 + k;   // index into the new inputs; negative: the history (j + 3 is its slot)
        x[k] = j >= 0 ? qkv[(size_t) j * C + c] : hist[(size_t) c * 3 + (j + 3)];
    }
    float sum;
    if ((reinterpret_cast<uintptr_t>(w) & 15u) == 0u) {
        const float4 w4 = *reinterpret_cast<const float4*>(w + (size_t) c * 4);
        sum = fmaf(x[0], w4.x, fmaf(x[1], w4.y, fmaf(x[2], w4.z, x[3] * w4.w)));
    } else {
        const float* wc = w + (size_t) c * 4;
        sum = fmaf(x[0], wc[0], fmaf(x[1], wc[1], fmaf(x[2], wc[2], x[3] * wc[3])));
    }
    float y = __fdividef(sum, 1.0f + __expf(-sum));
    if ((int) blockIdx.y < qk_heads) {
        float sq = y * y;
        for (int o = kWarp / 2; o > 0; o >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, o);
        if ((threadIdx.x & (kWarp - 1)) == 0) part[threadIdx.x / kWarp] = sq;
        __syncthreads();
        float ss = 0.0f;
#pragma unroll
        for (int i = 0; i < S / kWarp; ++i) ss += part[i];
        y *= rsqrtf(ss + eps);
    }
    h[(size_t) t * C + c] = y;
}

// hist <- the last 3 entries of [hist | qkv_0 .. qkv_{N-1}] (each thread owns one channel, in place)
__global__ void conv_hist_kernel(float* __restrict__ hist, const float* __restrict__ qkv, int N, int C) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    float nh[3];
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        const int i = N + j;   // index in [hist(3) | inputs]
        nh[j] = i < 3 ? hist[(size_t) c * 3 + i] : qkv[(size_t) (i - 3) * C + c];
    }
#pragma unroll
    for (int j = 0; j < 3; ++j) hist[(size_t) c * 3 + j] = nh[j];
}

// y[r] = oc[r] * rsqrt(mean(oc[r]^2) + eps) * gamma * sigmoid(z[r]) for rows of S (one block of S threads per row)
__global__ void __launch_bounds__(S) out_norm_kernel(const float* __restrict__ oc, const float* __restrict__ z, const float* __restrict__ gamma,
                                                     float* __restrict__ y, float eps) {
    __shared__ float part[S / kWarp];
    const size_t row = blockIdx.x;
    const float o = oc[row * S + threadIdx.x];
    float sq = o * o;
    for (int k = kWarp / 2; k > 0; k >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, k);
    if ((threadIdx.x & (kWarp - 1)) == 0) part[threadIdx.x / kWarp] = sq;
    __syncthreads();
    float ss = 0.0f;
#pragma unroll
    for (int i = 0; i < S / kWarp; ++i) ss += part[i];
    const float zz = z[row * S + threadIdx.x];
    y[row * S + threadIdx.x] = o * rsqrtf(ss * (1.0f / (float) S) + eps) * gamma[threadIdx.x] * __fdividef(1.0f, 1.0f + __expf(-zz));
}

bool fail(std::string& err, const char* what) {
    err = what;
    return false;
}
bool launch_ok(std::string& err, const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e == cudaSuccess) return true;
    err = std::string(what) + ": " + cudaGetErrorString(e);
    return false;
}
bool shape_ok(const GdnShape& s, std::string& err) {
    const auto& g = strata::core::kCompiledGeometry;
    if (s.S != g.ssm_state_size || s.hk != g.ssm_k_heads || s.hv != g.ssm_v_heads || s.conv_k != 4 || s.S != S) {
        err = "gdn: the shape differs from the compiled geometry (core/geometry.hpp)";
        return false;
    }
    return true;
}
inline size_t al16(size_t x) { return (x + 15) & ~size_t(15); }

void gates(const GdnShape& s, const GdnWeights& w, const float* a, const float* b, float* gate, float* beta, int N, cudaStream_t st) {
    const int total = N * s.hv;
    gates_kernel<<<(total + 127) / 128, 128, 0, st>>>(a, b, w.dt_bias, w.ssm_a, gate, beta, s.hv, total);
}

__global__ void set_keep_kernel(int32_t* keep, int n) { keep[0] = n; }
void set_keep(GdnScratch& sc, int n, cudaStream_t st) { set_keep_kernel<<<1, 1, 0, st>>>(sc.keep, n); }   // no host copy: nothing synchronises the stream

#if !defined(STRATA_HIP_GFX906)
// 16-way single-warp split-CTA GDN recurrence (h_v * 16 = 512 CTAs, 0-ULP bitwise exact on CUDA & RDNA4 wave32).
// Single-warp (32 threads = 8 cols x 4 row-groups) eliminates all __syncthreads() and uses exact warp-shuffle reductions.
// Each column's arithmetic is 100% bitwise identical to fused_gdn_step_norm / gdn_step_norm_multi.
constexpr int kBwGdnRg = 4;
constexpr int kBwGdnRpg = S / kBwGdnRg;      // 32 rows/thread
constexpr int kBwGdnCols = 8;                // 16 column-blocks per 128-col head -> 512 CTAs for h_v=32

__device__ __forceinline__ void bw_gdn_cp16(void* smem_dst, const void* gmem_src) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::
                 "r"(static_cast<unsigned>(__cvta_generic_to_shared(smem_dst))), "l"(gmem_src) : "memory");
#else
    *reinterpret_cast<float4*>(smem_dst) = *reinterpret_cast<const float4*>(gmem_src);
#endif
}
__device__ __forceinline__ void bw_gdn_cp_commit() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}
template <int W>
__device__ __forceinline__ void bw_gdn_cp_wait() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.wait_group %0;\n" :: "n"(W) : "memory");
#endif
}

// Strict FP32 decay (IEEE 754 expf + non-positive log-decay clamp + non-finite guard)
// prevents long-context recurrence drift and exponential state blow-up.
__device__ __forceinline__ float q4_gdn_strict_decay(float raw_gate) {
    if (!isfinite(raw_gate)) return 0.0f;
    return expf(raw_gate > 0.0f ? 0.0f : raw_gate);
}

__device__ __forceinline__ float q4_gdn_sanitize_state(float v) {
    return isfinite(v) ? v : 0.0f;
}

template <bool OUT, bool WRITE_STATE>
__global__ void __launch_bounds__(32)
k_bw_gdn_step_split(float* __restrict__ state, const float* __restrict__ hbuf, int C,
                    const float* __restrict__ gate, const float* __restrict__ beta,
                    float* __restrict__ y, int h_k, int h_v, int T,
                    const int32_t* __restrict__ n_keep) {
    const int n = n_keep ? *n_keep : T;
    if (n <= 0) return;
    __shared__ __align__(16) float sk[2][S];
    __shared__ __align__(16) float sq[2][OUT ? S : 4];
    const int head = blockIdx.x;
    const int lane = threadIdx.x;            // 0..31 (1 single warp!)
    const int lc = lane & 7;                 // 0..7
    const int rg = lane >> 3;                // 0..3
    const int col = blockIdx.y * kBwGdnCols + lc;
    const int qh = STRATA_GDN_QH(head, h_k, h_v);
    const int qk = S * h_k;
    const int value_dim = S * h_v;
    const float inv_sqrt_s = rsqrtf(static_cast<float>(S));

    // Double-buffered cp.async.cg: stage token 0 k/q while loading 32 state floats!
    auto stage_tok = [&](int buf, int tok) {
        const float* ht = hbuf + static_cast<size_t>(tok) * C;
        bw_gdn_cp16(&sk[buf][lane * 4], ht + qk + qh * S + lane * 4);
        if constexpr (OUT) bw_gdn_cp16(&sq[buf][lane * 4], ht + qh * S + lane * 4);
        bw_gdn_cp_commit();
    };
    stage_tok(0, 0);

    float s[kBwGdnRpg];
    float* base = state + ((static_cast<size_t>(rg * kBwGdnRpg) * h_v) + head) * S + col;
    const size_t row_stride = static_cast<size_t>(h_v) * S;
#pragma unroll
    for (int r = 0; r < kBwGdnRpg; ++r) {
        s[r] = WRITE_STATE ? base[r * row_stride] : __ldg(&base[r * row_stride]);
    }
    int cur = 0;
    for (int t = 0; t < n; ++t) {
        const int nxt = cur ^ 1;
        if (t + 1 < n) {
            stage_tok(nxt, t + 1);
            bw_gdn_cp_wait<1>();
        } else {
            bw_gdn_cp_wait<0>();
        }
        __syncwarp();
        const float* ht = hbuf + static_cast<size_t>(t) * C;
        const float g = q4_gdn_strict_decay(gate[static_cast<size_t>(t) * h_v + head]);
        const float* k_ptr = &sk[cur][rg * kBwGdnRpg];
        float kv = 0.0f;
#pragma unroll
        for (int r4 = 0; r4 < kBwGdnRpg / 4; ++r4) {
            const float4 kv4 = *reinterpret_cast<const float4*>(k_ptr + r4 * 4);
            kv = fmaf(s[r4 * 4 + 0], kv4.x, kv);
            kv = fmaf(s[r4 * 4 + 1], kv4.y, kv);
            kv = fmaf(s[r4 * 4 + 2], kv4.z, kv);
            kv = fmaf(s[r4 * 4 + 3], kv4.w, kv);
        }
        const float kv0 = __shfl_sync(0xffffffffu, kv, lc + 0);
        const float kv1 = __shfl_sync(0xffffffffu, kv, lc + 8);
        const float kv2 = __shfl_sync(0xffffffffu, kv, lc + 16);
        const float kv3 = __shfl_sync(0xffffffffu, kv, lc + 24);
        const float kv_col = ((kv0 + kv1) + kv2) + kv3;
        const float delta = (ht[2 * qk + head * S + col] - g * kv_col) * beta[static_cast<size_t>(t) * h_v + head];
        if constexpr (!OUT) {
#pragma unroll
            for (int r4 = 0; r4 < kBwGdnRpg / 4; ++r4) {
                const float4 kv4 = *reinterpret_cast<const float4*>(k_ptr + r4 * 4);
                s[r4 * 4 + 0] = q4_gdn_sanitize_state(fmaf(g, s[r4 * 4 + 0], kv4.x * delta));
                s[r4 * 4 + 1] = q4_gdn_sanitize_state(fmaf(g, s[r4 * 4 + 1], kv4.y * delta));
                s[r4 * 4 + 2] = q4_gdn_sanitize_state(fmaf(g, s[r4 * 4 + 2], kv4.z * delta));
                s[r4 * 4 + 3] = q4_gdn_sanitize_state(fmaf(g, s[r4 * 4 + 3], kv4.w * delta));
            }
        } else {
            const float* q_ptr = &sq[cur][rg * kBwGdnRpg];
            float o = 0.0f;
#pragma unroll
            for (int r4 = 0; r4 < kBwGdnRpg / 4; ++r4) {
                const float4 kv4 = *reinterpret_cast<const float4*>(k_ptr + r4 * 4);
                const float4 qv4 = *reinterpret_cast<const float4*>(q_ptr + r4 * 4);
                s[r4 * 4 + 0] = q4_gdn_sanitize_state(fmaf(g, s[r4 * 4 + 0], kv4.x * delta));
                o = fmaf(s[r4 * 4 + 0], qv4.x, o);
                s[r4 * 4 + 1] = q4_gdn_sanitize_state(fmaf(g, s[r4 * 4 + 1], kv4.y * delta));
                o = fmaf(s[r4 * 4 + 1], qv4.y, o);
                s[r4 * 4 + 2] = q4_gdn_sanitize_state(fmaf(g, s[r4 * 4 + 2], kv4.z * delta));
                o = fmaf(s[r4 * 4 + 2], qv4.z, o);
                s[r4 * 4 + 3] = q4_gdn_sanitize_state(fmaf(g, s[r4 * 4 + 3], kv4.w * delta));
                o = fmaf(s[r4 * 4 + 3], qv4.w, o);
            }
            const float o0 = __shfl_sync(0xffffffffu, o, lc + 0);
            const float o1 = __shfl_sync(0xffffffffu, o, lc + 8);
            const float o2 = __shfl_sync(0xffffffffu, o, lc + 16);
            const float o3 = __shfl_sync(0xffffffffu, o, lc + 24);
            if (rg == 0) {
                const float oc = (((o0 + o1) + o2) + o3) * inv_sqrt_s;
                y[static_cast<size_t>(t) * value_dim + head * S + col] = oc;
            }
        }
        cur = nxt;
    }
    if constexpr (WRITE_STATE) {
#pragma unroll
        for (int r = 0; r < kBwGdnRpg; ++r) base[r * row_stride] = s[r];
    }
}

__device__ __forceinline__ float bw_gdn_sq_warp_sum(float oc) {
#if defined(__HIPCC__)
    // Prevent hipcc/LLVM from contracting `oc * oc + __shfl_xor_sync(..., 16)` into v_fma_f32 (0-ULP exact match).
#pragma clang fp contract(off)
#endif
    float sq_part = oc * oc;
#pragma unroll
    for (int o2 = 16; o2 > 0; o2 >>= 1) sq_part += __shfl_xor_sync(0xffffffffu, sq_part, o2);
    return sq_part;
}

__global__ void __launch_bounds__(S)
k_bw_gdn_out_norm(const float* __restrict__ z, const float* __restrict__ gamma,
                  float eps, float* __restrict__ y, int h_v) {
    __shared__ float wsum[S / 32];
    const int head = blockIdx.x, t = blockIdx.y, col = threadIdx.x;
    const int value_dim = S * h_v;
    const float oc = y[(size_t)t * value_dim + head * S + col];
    const float sq_part = bw_gdn_sq_warp_sum(oc);
    if ((col & 31) == 0) wsum[col >> 5] = sq_part;
    __syncthreads();
    const float ss = ((wsum[0] + wsum[1]) + wsum[2]) + wsum[3];
    const float scale = rsqrtf(ss / (float)S + eps);
    const float zz = z[(size_t)t * value_dim + head * S + col];
    y[(size_t)t * value_dim + head * S + col] = oc * scale * gamma[col] * (1.0f / (1.0f + __expf(-zz)));
}

inline bool bw_gdn_split_active() {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return false;
#if defined(STRATA_USE_HIP)
    return r9700::gdn_split_on(dev);
#else
    return bw::gdn_split_on(dev);
#endif
}

// =====================================================================================================================
// Blackwell Tree16 GDN Verify & Commit Kernels (100% bit-exact along every root-to-leaf path, 0 spills)
// =====================================================================================================================
__global__ void __launch_bounds__(S) k_bw_gdn_conv_l2_tree(
    const float* __restrict__ hist, const float* __restrict__ qkv, const float* __restrict__ w,
    const int32_t* __restrict__ d_parent, float* __restrict__ h, int C, int qk_heads, float eps) {
    __shared__ float part[S / kWarp];
    const int t = static_cast<int>(blockIdx.x);
    const int c = static_cast<int>(blockIdx.y) * S + threadIdx.x;
    // Walk 3 steps backwards along d_parent to get exact 4-tap causal conv inputs [x0, x1, x2, x3]
    const int a3 = t;
    const int a2 = d_parent[a3];
    const int a1 = (a2 >= 0) ? d_parent[a2] : -2;
    const int a0 = (a1 >= 0) ? d_parent[a1] : (a2 >= 0 ? -2 : -3);
    float x[4];
    x[3] = qkv[static_cast<size_t>(a3) * C + c];
    x[2] = (a2 >= 0) ? qkv[static_cast<size_t>(a2) * C + c] : hist[static_cast<size_t>(c) * 3 + 2];
    x[1] = (a1 >= 0) ? qkv[static_cast<size_t>(a1) * C + c] : hist[static_cast<size_t>(c) * 3 + (a1 == -1 ? 2 : 1)];
    x[0] = (a0 >= 0) ? qkv[static_cast<size_t>(a0) * C + c] : hist[static_cast<size_t>(c) * 3 + (a0 == -1 ? 2 : (a0 == -2 ? 1 : 0))];
    const float sum = x[0] * w[static_cast<size_t>(c) * 4] + x[1] * w[static_cast<size_t>(c) * 4 + 1] +
                      x[2] * w[static_cast<size_t>(c) * 4 + 2] + x[3] * w[static_cast<size_t>(c) * 4 + 3];
#if defined(__HIPCC__)
    float y = sum / (1.0f + __expf(-sum));   // R9700 branch: HIP form (Ultra GDN expf parity)
#else
    float y = sum / (1.0f + expf(-sum));     // CUDA: the v0.2.31 form
#endif
    if (static_cast<int>(blockIdx.y) < qk_heads) {
        float sq = bw_gdn_sq_warp_sum(y);
        if ((threadIdx.x & (kWarp - 1)) == 0) part[threadIdx.x / kWarp] = sq;
        __syncthreads();
        float ss = 0.0f;
#pragma unroll
        for (int i = 0; i < S / kWarp; ++i) ss += part[i];
        y *= rsqrtf(ss + eps);
    }
    h[static_cast<size_t>(t) * C + c] = y;
}

__global__ void __launch_bounds__(128) k_bw_gdn_conv_commit_tree(
    float* __restrict__ hist, const float* __restrict__ qkv, int C,
    const int32_t* __restrict__ d_win_slots, const int32_t* __restrict__ keep_dev) {
    const int c = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (c >= C) return;
    const int k = *keep_dev;
    if (k <= 0) return;
    float nh[3];
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        const int i = k + j;
        nh[j] = (i < 3) ? hist[static_cast<size_t>(c) * 3 + i]
                        : qkv[static_cast<size_t>(d_win_slots[i - 3]) * C + c];
    }
#pragma unroll
    for (int j = 0; j < 3; ++j) hist[static_cast<size_t>(c) * 3 + j] = nh[j];
}

// Single-warp 16-way split-CTA GDN tree verify with bank-conflict-free SMEM checkpoints (up to 6 branch parents)
// + double-buffered cp.async.cg k/q staging + float4 SMEM loads (0-ULP bitwise exact, 0 spills).
__global__ void __launch_bounds__(32) k_bw_gdn_step_split_tree(
    const float* __restrict__ state, const float* __restrict__ hbuf, int C,
    const float* __restrict__ gate, const float* __restrict__ beta,
    const int32_t* __restrict__ d_gdn_save, const int32_t* __restrict__ d_gdn_load,
    float* __restrict__ y, int h_k, int h_v, int T) {
    if (T <= 0) return;
    __shared__ __align__(16) float s_save[8][kBwGdnRpg][32];   // 24 KiB, 0 bank conflicts (32 lanes x 32 consecutive floats)
    __shared__ __align__(16) float sk[2][S];
    __shared__ __align__(16) float sq[2][S];
    const int head = static_cast<int>(blockIdx.x);
    const int lane = threadIdx.x;
    const int lc = lane & 7;
    const int rg = lane >> 3;
    const int col = static_cast<int>(blockIdx.y) * kBwGdnCols + lc;
    const int qh = STRATA_GDN_QH(head, h_k, h_v);
    const int qk = S * h_k;
    const int value_dim = S * h_v;
    const float inv_sqrt_s = rsqrtf(static_cast<float>(S));

    auto stage_tok = [&](int buf, int tok) {
        const float* ht = hbuf + static_cast<size_t>(tok) * C;
        bw_gdn_cp16(&sk[buf][lane * 4], ht + qk + qh * S + lane * 4);
        bw_gdn_cp16(&sq[buf][lane * 4], ht + qh * S + lane * 4);
        bw_gdn_cp_commit();
    };
    stage_tok(0, 0);

    float s[kBwGdnRpg];
    const float* base = state + ((static_cast<size_t>(rg * kBwGdnRpg) * h_v) + head) * S + col;
    const size_t row_stride = static_cast<size_t>(h_v) * S;
#pragma unroll
    for (int r = 0; r < kBwGdnRpg; ++r) s[r] = __ldg(&base[r * row_stride]);

    int cur = 0;
    for (int t = 0; t < T; ++t) {
        const int nxt = cur ^ 1;
        if (t + 1 < T) {
            stage_tok(nxt, t + 1);
            bw_gdn_cp_wait<1>();
        } else {
            bw_gdn_cp_wait<0>();
        }
        __syncthreads();
        const int ld_slot = d_gdn_load[t];
        if (ld_slot >= 0 && ld_slot < 8) {
#pragma unroll
            for (int r = 0; r < kBwGdnRpg; ++r) s[r] = s_save[ld_slot][r][lane];
        }
        const float* ht = hbuf + static_cast<size_t>(t) * C;
        const float g = q4_gdn_strict_decay(gate[static_cast<size_t>(t) * h_v + head]);
        const float* k_ptr = &sk[cur][rg * kBwGdnRpg];
        const float* q_ptr = &sq[cur][rg * kBwGdnRpg];
        float kv = 0.0f;
#pragma unroll
        for (int r4 = 0; r4 < kBwGdnRpg / 4; ++r4) {
            const float4 kv4 = *reinterpret_cast<const float4*>(k_ptr + r4 * 4);
            kv = fmaf(s[r4 * 4 + 0], kv4.x, kv);
            kv = fmaf(s[r4 * 4 + 1], kv4.y, kv);
            kv = fmaf(s[r4 * 4 + 2], kv4.z, kv);
            kv = fmaf(s[r4 * 4 + 3], kv4.w, kv);
        }
        const float kv0 = __shfl_sync(0xffffffffu, kv, lc + 0);
        const float kv1 = __shfl_sync(0xffffffffu, kv, lc + 8);
        const float kv2 = __shfl_sync(0xffffffffu, kv, lc + 16);
        const float kv3 = __shfl_sync(0xffffffffu, kv, lc + 24);
        const float kv_col = ((kv0 + kv1) + kv2) + kv3;
        const float delta = (ht[2 * qk + head * S + col] - g * kv_col) * beta[static_cast<size_t>(t) * h_v + head];
        float o = 0.0f;
#pragma unroll
        for (int r4 = 0; r4 < kBwGdnRpg / 4; ++r4) {
            const float4 kv4 = *reinterpret_cast<const float4*>(k_ptr + r4 * 4);
            const float4 qv4 = *reinterpret_cast<const float4*>(q_ptr + r4 * 4);
            s[r4 * 4 + 0] = fmaf(g, s[r4 * 4 + 0], kv4.x * delta);
            o = fmaf(s[r4 * 4 + 0], qv4.x, o);
            s[r4 * 4 + 1] = fmaf(g, s[r4 * 4 + 1], kv4.y * delta);
            o = fmaf(s[r4 * 4 + 1], qv4.y, o);
            s[r4 * 4 + 2] = fmaf(g, s[r4 * 4 + 2], kv4.z * delta);
            o = fmaf(s[r4 * 4 + 2], qv4.z, o);
            s[r4 * 4 + 3] = fmaf(g, s[r4 * 4 + 3], kv4.w * delta);
            o = fmaf(s[r4 * 4 + 3], qv4.w, o);
        }
        const float o0 = __shfl_sync(0xffffffffu, o, lc + 0);
        const float o1 = __shfl_sync(0xffffffffu, o, lc + 8);
        const float o2 = __shfl_sync(0xffffffffu, o, lc + 16);
        const float o3 = __shfl_sync(0xffffffffu, o, lc + 24);
        if (rg == 0) {
            const float oc = (((o0 + o1) + o2) + o3) * inv_sqrt_s;
            y[static_cast<size_t>(t) * value_dim + head * S + col] = oc;
        }
        const int sv_slot = d_gdn_save[t];
        if (sv_slot >= 0 && sv_slot < 8) {
#pragma unroll
            for (int r = 0; r < kBwGdnRpg; ++r) s_save[sv_slot][r][lane] = s[r];
        }
        cur = nxt;
    }
}

// Single-warp 16-way split-CTA GDN tree commit: replays ONLY the winning path d_win_slots[0..*keep_dev-1] into st.S!
__global__ void __launch_bounds__(32) k_bw_gdn_step_split_commit_tree(
    float* __restrict__ state, const float* __restrict__ hbuf, int C,
    const float* __restrict__ gate, const float* __restrict__ beta,
    const int32_t* __restrict__ d_win_slots, const int32_t* __restrict__ n_keep,
    int h_k, int h_v) {
    const int n = *n_keep;
    if (n <= 0) return;
    __shared__ __align__(16) float sk[2][S];
    const int head = static_cast<int>(blockIdx.x);
    const int lane = threadIdx.x;
    const int lc = lane & 7;
    const int rg = lane >> 3;
    const int col = static_cast<int>(blockIdx.y) * kBwGdnCols + lc;
    const int qh = STRATA_GDN_QH(head, h_k, h_v);
    const int qk = S * h_k;

    auto stage_slot = [&](int buf, int idx) {
        const int t = d_win_slots[idx];
        const float* ht = hbuf + static_cast<size_t>(t) * C;
        bw_gdn_cp16(&sk[buf][lane * 4], ht + qk + qh * S + lane * 4);
        bw_gdn_cp_commit();
    };
    stage_slot(0, 0);

    float s[kBwGdnRpg];
    float* base = state + ((static_cast<size_t>(rg * kBwGdnRpg) * h_v) + head) * S + col;
    const size_t row_stride = static_cast<size_t>(h_v) * S;
#pragma unroll
    for (int r = 0; r < kBwGdnRpg; ++r) s[r] = base[r * row_stride];
    int cur = 0;
    for (int i = 0; i < n; ++i) {
        const int nxt = cur ^ 1;
        if (i + 1 < n) {
            stage_slot(nxt, i + 1);
            bw_gdn_cp_wait<1>();
        } else {
            bw_gdn_cp_wait<0>();
        }
        __syncwarp();
        const int t = d_win_slots[i];
        const float* ht = hbuf + static_cast<size_t>(t) * C;
        const float g = q4_gdn_strict_decay(gate[static_cast<size_t>(t) * h_v + head]);
        const float* k_ptr = &sk[cur][rg * kBwGdnRpg];
        float kv = 0.0f;
#pragma unroll
        for (int r4 = 0; r4 < kBwGdnRpg / 4; ++r4) {
            const float4 kv4 = *reinterpret_cast<const float4*>(k_ptr + r4 * 4);
            kv = fmaf(s[r4 * 4 + 0], kv4.x, kv);
            kv = fmaf(s[r4 * 4 + 1], kv4.y, kv);
            kv = fmaf(s[r4 * 4 + 2], kv4.z, kv);
            kv = fmaf(s[r4 * 4 + 3], kv4.w, kv);
        }
        const float kv0 = __shfl_sync(0xffffffffu, kv, lc + 0);
        const float kv1 = __shfl_sync(0xffffffffu, kv, lc + 8);
        const float kv2 = __shfl_sync(0xffffffffu, kv, lc + 16);
        const float kv3 = __shfl_sync(0xffffffffu, kv, lc + 24);
        const float kv_col = ((kv0 + kv1) + kv2) + kv3;
        const float delta = (ht[2 * qk + head * S + col] - g * kv_col) * beta[static_cast<size_t>(t) * h_v + head];
#pragma unroll
        for (int r4 = 0; r4 < kBwGdnRpg / 4; ++r4) {
            const float4 kv4 = *reinterpret_cast<const float4*>(k_ptr + r4 * 4);
            s[r4 * 4 + 0] = q4_gdn_sanitize_state(fmaf(g, s[r4 * 4 + 0], kv4.x * delta));
            s[r4 * 4 + 1] = q4_gdn_sanitize_state(fmaf(g, s[r4 * 4 + 1], kv4.y * delta));
            s[r4 * 4 + 2] = q4_gdn_sanitize_state(fmaf(g, s[r4 * 4 + 2], kv4.z * delta));
            s[r4 * 4 + 3] = q4_gdn_sanitize_state(fmaf(g, s[r4 * 4 + 3], kv4.w * delta));
        }
        cur = nxt;
    }
#pragma unroll
    for (int r = 0; r < kBwGdnRpg; ++r) base[r * row_stride] = s[r];
}
#endif

// Device-count linear conv history commit for Wide-32/64 windows (0-ULP identical to conv_hist_kernel).
__global__ void k_bw_gdn_conv_commit_lin(float* __restrict__ hist, const float* __restrict__ qkv,
                                         int C, const int32_t* __restrict__ n_keep) {
    const int c = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (c >= C) return;
    const int n = *n_keep;
    if (n <= 0) return;
    float nh[3];
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        const int i = n + j;
        nh[j] = (i < 3) ? hist[static_cast<size_t>(c) * 3 + i] : qkv[static_cast<size_t>(i - 3) * C + c];
    }
#pragma unroll
    for (int j = 0; j < 3; ++j) hist[static_cast<size_t>(c) * 3 + j] = nh[j];
}

}  // namespace

bool gdn_bf16_enabled() {
    static const bool sub = halo_q4_env_sub("STRATA_HALO_Q4_GDN_BF16", true);
    return sub && halo_q4_fast();
}

size_t gdn_state_bytes_for(const GdnShape& s, bool bf16) {
    return (size_t) s.hv * s.S * s.S * (bf16 ? sizeof(uint16_t) : sizeof(float));
}
size_t gdn_state_bytes(const GdnShape& s) {
    return (size_t) s.hv * s.S * s.S * sizeof(float);
}
size_t gdn_state_bytes_bf16(const GdnShape& s) {
    return (size_t) s.hv * s.S * s.S * sizeof(uint16_t);
}
size_t gdn_hist_bytes(const GdnShape& s) { return (size_t) s.conv_dim() * (s.conv_k - 1) * sizeof(float); }

size_t gdn_scratch_bytes(const GdnShape& s, int max_n) {
    const size_t stmp = (max_n >= 2 && gdn_bf16_enabled()) ? al16((size_t) s.hv * s.S * s.S * sizeof(float)) : 0;
    return al16((size_t) max_n * s.conv_dim() * 4) + 2 * al16((size_t) max_n * s.hv * 4) + al16((size_t) max_n * s.val_dim() * 4) + stmp + 16;
}
bool gdn_scratch_assign(const GdnShape& s, int max_n, void* base, GdnScratch& o) {
    if (!base) return false;
    uint8_t* p = (uint8_t*) base;
    o.max_n = max_n;
    o.h = (float*) p;    p += al16((size_t) max_n * s.conv_dim() * 4);
    o.gate = (float*) p; p += al16((size_t) max_n * s.hv * 4);
    o.beta = (float*) p; p += al16((size_t) max_n * s.hv * 4);
    o.oc = (float*) p;   p += al16((size_t) max_n * s.val_dim() * 4);
    if (max_n >= 2 && gdn_bf16_enabled()) {
        o.S_tmp = (float*) p; p += al16((size_t) s.hv * s.S * s.S * sizeof(float));
    } else {
        o.S_tmp = nullptr;
    }
    o.keep = (int32_t*) p;
    return true;
}
size_t gdn_verify_bytes(const GdnShape& s, int max_n) {
    const size_t n = static_cast<size_t>(std::max(kGdnVerifyMax, max_n));
    return 2 * al16(n * s.conv_dim() * 4) + 2 * al16(n * s.hv * 4) + al16(static_cast<size_t>(kGdnVerifyMax) * s.val_dim() * 4);
}
bool gdn_verify_assign(const GdnShape& s, void* base, GdnVerifyBuf& o, int max_n) {
    if (!base) return false;
    const int cap = std::max(kGdnVerifyMax, max_n);
    const size_t n = static_cast<size_t>(cap);
    uint8_t* p = (uint8_t*) base;
    o.qkv = (float*) p;  p += al16(n * s.conv_dim() * 4);
    o.h = (float*) p;    p += al16(n * s.conv_dim() * 4);
    o.gate = (float*) p; p += al16(n * s.hv * 4);
    o.beta = (float*) p; p += al16(n * s.hv * 4);
    o.z = (float*) p;
    o.n = 0;
    o.cap = cap;
    return true;
}

void gdn_ssm_a_from_alog(const float* A_log, float* ssm_a, int hv, cudaStream_t st) { ssm_a_kernel<<<(hv + 127) / 128, 128, 0, st>>>(A_log, ssm_a, hv); }

void gdn_state_reset(const GdnShape& s, const GdnState& st, cudaStream_t stream) {
    if (st.S_bf16) cudaMemsetAsync(st.S_bf16, 0, (size_t) s.hv * s.S * s.S * sizeof(uint16_t), stream);
    else if (st.S) cudaMemsetAsync(st.S, 0, (size_t) s.hv * s.S * s.S * sizeof(float), stream);
    cudaMemsetAsync(st.hist, 0, gdn_hist_bytes(s), stream);
}

bool gdn_run_batch(const GdnShape& s, const GdnWeights& w, const GdnState* const* sts, int B, GdnScratch& sc, const float* qkv, const float* z, const float* a,
                   const float* b, float* y, cudaStream_t stream, std::string& err) {
    if (!shape_ok(s, err)) return false;
    if (B < 1 || B > sc.max_n) return fail(err, "gdn_run_batch: B out of range of the scratch");
    const int C = s.conv_dim(), qk_heads = 2 * s.hk;
    const bool bf16 = sts[0]->S_bf16 != nullptr;
    for (int off = 0; off < B; off += halo_gdn::kMaxBatch) {
        const int nb = std::min(halo_gdn::kMaxBatch, B - off);
        halo_gdn::BatchPtrs ptrs{};
        for (int i = 0; i < nb; ++i) {
            const GdnState* st = sts[off + i];
            ptrs.state[i] = bf16 ? static_cast<void*>(st->S_bf16) : static_cast<void*>(st->S);
            ptrs.hist[i] = st->hist;
        }
        const float* qkv_p = qkv + (size_t) off * C;
        const float* z_p = z + (size_t) off * s.val_dim();
        const float* a_p = a + (size_t) off * s.hv;
        const float* b_p = b + (size_t) off * s.hv;
        float* h_p = sc.h + (size_t) off * C;
        float* g_p = sc.gate + (size_t) off * s.hv;
        float* bt_p = sc.beta + (size_t) off * s.hv;
        float* y_p = y + (size_t) off * s.val_dim();
        halo_gdn::k_halo_gdn_gates_conv_batch<<<dim3(static_cast<unsigned>(C / S), static_cast<unsigned>(nb)), S, 0, stream>>>(
            ptrs, qkv_p, w.conv, a_p, b_p, w.dt_bias, w.ssm_a, h_p, g_p, bt_p, C, qk_heads, s.hv, kEps);
        if (bf16) {
            halo_gdn::k_halo_gdn_step_norm_batch<true><<<dim3(static_cast<unsigned>(s.hv), static_cast<unsigned>(nb)), dim3(S, halo_gdn::kRG), 0, stream>>>(
                ptrs, h_p, g_p, bt_p, z_p, w.norm, kEps, y_p, C, s.hk, s.hv);
        } else {
            halo_gdn::k_halo_gdn_step_norm_batch<false><<<dim3(static_cast<unsigned>(s.hv), static_cast<unsigned>(nb)), dim3(S, halo_gdn::kRG), 0, stream>>>(
                ptrs, h_p, g_p, bt_p, z_p, w.norm, kEps, y_p, C, s.hk, s.hv);
        }
    }
    return launch_ok(err, "gdn_run_batch");
}

bool gdn_run(const GdnShape& s, const GdnWeights& w, const GdnState& st, GdnScratch& sc, const float* qkv, const float* z, const float* a, const float* b,
             int N, float* y, cudaStream_t stream, std::string& err) {
    if (!shape_ok(s, err)) return false;
    if (N < 1 || N > sc.max_n) return fail(err, "gdn_run: N out of range of the scratch");
    if (st.S_bf16 && N == 1) {
        const GdnState* stp = &st;
        return gdn_run_batch(s, w, &stp, 1, sc, qkv, z, a, b, y, stream, err);
    }
    float* state_f32 = st.S;
    const size_t n_state = (size_t) s.hv * s.S * s.S;
    if (st.S_bf16) {
        if (!sc.S_tmp) return fail(err, "gdn_run: BF16 state requires S_tmp scratch");
        halo_gdn::k_halo_gdn_bf16_to_f32<<<static_cast<unsigned>((n_state / 4 + 255) / 256), 256, 0, stream>>>(st.S_bf16, sc.S_tmp, n_state);
        state_f32 = sc.S_tmp;
    }
    const int C = s.conv_dim(), qk_heads = 2 * s.hk;
    namespace K = strata::kernels;
    gates(s, w, a, b, sc.gate, sc.beta, N, stream);
    if (N == 1) {   // decode: the fused Flash-Next kernels (or Blackwell 8-way split-CTA 256-CTA recurrence)
        K::fused_gdn_conv_l2(st.hist, qkv, w.conv, sc.h, C, qk_heads, kEps, stream);
#if !defined(STRATA_HIP_GFX906)
        if (bw_gdn_split_active()) {
            k_bw_gdn_step_split<true, true><<<dim3((unsigned)s.hv, S / kBwGdnCols), 32, 0, stream>>>(
                st.S, sc.h, C, sc.gate, sc.beta, y, s.hk, s.hv, 1, nullptr);
            k_bw_gdn_out_norm<<<dim3((unsigned)s.hv, 1u), S, 0, stream>>>(z, w.norm, kEps, y, s.hv);
            return launch_ok(err, "gdn_run(decode_bw)");
        }
#endif
        K::fused_gdn_step_norm(state_f32, sc.h, sc.h + (size_t) s.hk * S, sc.h + (size_t) 2 * s.hk * S, sc.gate, sc.beta, z, w.norm, kEps, y, s.hk, s.hv, stream);
        return launch_ok(err, "gdn_run(decode)");
    }
    conv_l2_kernel<<<dim3(N, C / S), S, 0, stream>>>(st.hist, qkv, w.conv, sc.h, C, qk_heads, kEps);
    conv_hist_kernel<<<(C + 127) / 128, 128, 0, stream>>>(st.hist, qkv, N, C);
    if (!launch_ok(err, "gdn_run(conv)")) return false;
    // the 64-token chunks (FP32 chunk-parallel scan, prefill/gdn_chunk.cu) then the remainder through the window kernels in groups of <= 16
#if defined(STRATA_USE_HIP)
    // HIP: the FP32 chunk scan of prefill/gdn_chunk.cu runs too (its wmma variant is CUDA-only); STRATA_Q4_HIP_NO_CHUNK=1 sends every token through the window kernels (A/B)
    static const bool no_chunk = std::getenv("STRATA_Q4_HIP_NO_CHUNK") != nullptr;
    const int T64 = no_chunk ? 0 : N / 64 * 64;
#else
    // Pascal (sm_60 / sm_61) cannot give prefill/gdn_chunk.cu its dynamic shared memory (> 48 KB per block: "gdn_chunk kkt: invalid argument"): below compute capability 7 every token goes through the
    // window kernels, as on HIP.  STRATA_Q4_NO_CHUNK=1 forces that path on any card (A/B)
    static const bool no_chunk = [] {
        if (std::getenv("STRATA_Q4_NO_CHUNK") != nullptr) return true;
        int dev = 0, major = 0;
        if (cudaGetDevice(&dev) == cudaSuccess && cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess) return major < 7;
        return false;
    }();
    const int T64 = no_chunk ? 0 : N / 64 * 64;
#endif
    if (T64 > 0) {
        // STRATA_Q4_PF_GDN_TC (0.2.27): the scan on the tensor cores (q4_gdn_tc.cu, sm_80+, f16x3 products); 0 = the FP32 chunk scan below (default until the gates are done)
#if defined(STRATA_USE_HIP)
        // HIP (gfx11 / gfx12): the WMMA chunk scan with the norm fused (q4_gdn_wmma.cu), default ON (gdn_wmma_scan itself declines on other targets); STRATA_Q4_PF_GDN_TC=0 is the kill switch
        static const bool tc_scan = [] { const char* v = std::getenv("STRATA_Q4_PF_GDN_TC"); return v == nullptr || std::atoi(v) != 0; }();
        if (tc_scan && gdn_wmma_scan(state_f32, sc.h, sc.gate, sc.beta, z, w.norm, kEps, sc.oc, T64, y, stream)) {
            if (!launch_ok(err, "gdn_run(wmma chunk)")) return false;
        } else {
            strata::prefill::gdn_chunk_recurrence(state_f32, sc.h, sc.gate, sc.beta, sc.oc, T64, stream);
            out_norm_kernel<<<T64 * s.hv, S, 0, stream>>>(sc.oc, z, w.norm, y, kEps);
            if (!launch_ok(err, "gdn_run(chunk)")) return false;
        }
#else
        static const bool tc_scan = [] { const char* v = std::getenv("STRATA_Q4_PF_GDN_TC"); return v == nullptr || std::atoi(v) != 0; }();   // default ON (gdn_tc_scan itself declines below sm_80); STRATA_Q4_PF_GDN_TC=0 is the kill switch
        bool norm_done = false;
        if (!(tc_scan && gdn_tc_scan(state_f32, sc.h, sc.gate, sc.beta, sc.oc, T64, stream, z, w.norm, kEps, y, &norm_done)))
            strata::prefill::gdn_chunk_recurrence(state_f32, sc.h, sc.gate, sc.beta, sc.oc, T64, stream);
        if (!norm_done) out_norm_kernel<<<T64 * s.hv, S, 0, stream>>>(sc.oc, z, w.norm, y, kEps);
        if (!launch_ok(err, "gdn_run(chunk)")) return false;
#endif
    }
    static const bool single_tail = strata::core::q4_arch_flag("STRATA_Q4_M_NORM_FUSE");
    for (int t0 = T64; t0 < N; t0 += kGdnVerifyMax) {
        const int n = std::min(kGdnVerifyMax, N - t0);
#if !defined(STRATA_HIP_GFX906)
        if (bw_gdn_split_active()) {
            k_bw_gdn_step_split<true, true><<<dim3((unsigned)s.hv, S / kBwGdnCols), 32, 0, stream>>>(
                st.S, sc.h + (size_t) t0 * C, C, sc.gate + (size_t) t0 * s.hv, sc.beta + (size_t) t0 * s.hv,
                y + (size_t) t0 * s.val_dim(), s.hk, s.hv, n, nullptr);
            k_bw_gdn_out_norm<<<dim3((unsigned)s.hv, (unsigned)n), S, 0, stream>>>(
                z + (size_t) t0 * s.val_dim(), w.norm, kEps, y + (size_t) t0 * s.val_dim(), s.hv);
            continue;
        }
#endif
        set_keep(sc, n, stream);
        int gdn_dev = 0;
        const bool fuse_tail = single_tail || ((cudaGetDevice(&gdn_dev) == cudaSuccess) && arch::gdn_fuse_in_on(gdn_dev));
        if (fuse_tail) {
            // Single launch with t_out_begin = 0: computes y for all n tail tokens AND commits st.S in one pass (halves 6 MiB/layer state traffic).
            K::gdn_step_norm_multi(state_f32, sc.h + (size_t) t0 * C, C, sc.gate + (size_t) t0 * s.hv, sc.beta + (size_t) t0 * s.hv, z + (size_t) t0 * s.val_dim(), w.norm,
                                   kEps, y + (size_t) t0 * s.val_dim(), s.hk, s.hv, n, sc.keep, stream, 0);
        } else {
            K::gdn_step_norm_multi(state_f32, sc.h + (size_t) t0 * C, C, sc.gate + (size_t) t0 * s.hv, sc.beta + (size_t) t0 * s.hv, z + (size_t) t0 * s.val_dim(), w.norm,
                                   kEps, y + (size_t) t0 * s.val_dim(), s.hk, s.hv, n, nullptr, stream);       // outputs, state untouched
            K::gdn_step_norm_multi(state_f32, sc.h + (size_t) t0 * C, C, sc.gate + (size_t) t0 * s.hv, sc.beta + (size_t) t0 * s.hv, z + (size_t) t0 * s.val_dim(), w.norm,
                                   kEps, y + (size_t) t0 * s.val_dim(), s.hk, s.hv, n, sc.keep, stream);       // commit: state advances n tokens
        }
    }
    if (st.S_bf16) {
        halo_gdn::k_halo_gdn_f32_to_bf16<<<static_cast<unsigned>((n_state / 4 + 255) / 256), 256, 0, stream>>>(state_f32, st.S_bf16, n_state);
    }
    return launch_ok(err, "gdn_run(tail)");
}

bool gdn_run_prefill_y16(const GdnShape& s, const GdnWeights& w, const GdnState& st, GdnScratch& sc, const float* qkv,
                         const float* z, const float* a, const float* b, int N, const uint16_t*& y16_out,
                         cudaStream_t stream, std::string& err) {
    y16_out = nullptr;
#if defined(STRATA_USE_HIP)
    static const bool tc_scan = [] { const char* v = std::getenv("STRATA_Q4_PF_GDN_TC"); return v == nullptr || std::atoi(v) != 0; }();
    static const bool r9700_y16_on = r9700_pf_env_sub("STRATA_R9700_Q4_PF_GDN_Y16", true);
    if (tc_scan && r9700_y16_on && r9700_pf_on() && N >= 64 && (N & 63) == 0 && N <= sc.max_n && s.hk == 16 && s.hv == 32 && s.S == 128 && s.conv_k == 4) {
        if (!shape_ok(s, err)) return false;
        static const bool r9700_h16 = r9700_pf_env_sub("STRATA_R9700_Q4_PF_GDN_H16", true);
        const bool use_h16 = r9700_pf_fast() && r9700_h16;
        const int C = s.conv_dim(), qk_heads = 2 * s.hk;
        gates(s, w, a, b, sc.gate, sc.beta, N, stream);
        if (!use_h16) conv_l2_kernel<<<dim3(N, C / S), S, 0, stream>>>(st.hist, qkv, w.conv, sc.h, C, qk_heads, kEps);
        if (!gdn_wmma_scan_y16_r9700(st.S, st.hist, qkv, w.conv, sc.h, sc.gate, sc.beta, z, w.norm, kEps, sc.h, sc.oc, N, use_h16, y16_out, stream)) return false;
        conv_hist_kernel<<<(C + 127) / 128, 128, 0, stream>>>(st.hist, qkv, N, C);
        if (!launch_ok(err, "gdn_run_prefill_y16(r9700)")) return false;
        return true;
    }
    static const bool h16_on = halo_q4_env_sub("STRATA_HALO_Q4_GDN_H16", true);
    if (!h16_on || !tc_scan || !halo_q4_fast() || N < 64 || (N & 63) != 0 || N > sc.max_n) return false;
    if (s.hk != 16 || s.hv != 32 || s.S != 128 || s.conv_k != 4) return false;
    if (!shape_ok(s, err)) return false;
    float* state_f32 = st.S;
    const size_t n_state = (size_t) s.hv * s.S * s.S;
    if (st.S_bf16) {
        if (!sc.S_tmp) return false;
        halo_gdn::k_halo_gdn_bf16_to_f32<<<static_cast<unsigned>((n_state / 4 + 255) / 256), 256, 0, stream>>>(st.S_bf16, sc.S_tmp, n_state);
        state_f32 = sc.S_tmp;
    }
    constexpr int kHK = 16, kHV = 32, kC = 8192;
    const int qk_heads = 2 * kHK;
    gates(s, w, a, b, sc.gate, sc.beta, N, stream);
    _Float16* h16 = reinterpret_cast<_Float16*>(sc.h);
    halo_gdn::k_halo_gdn_conv_l2_h16<<<dim3(static_cast<unsigned>((N + 15) / 16), static_cast<unsigned>(kC / S)), S, 0, stream>>>(
        st.hist, qkv, w.conv, h16, N, kC, qk_heads, kEps);
    conv_hist_kernel<<<(kC + 127) / 128, 128, 0, stream>>>(st.hist, qkv, N, kC);
    unsigned char* base = reinterpret_cast<unsigned char*>(sc.oc);
    _Float16* tp = reinterpret_cast<_Float16*>(base);
    uint16_t* y16 = reinterpret_cast<uint16_t*>(base + static_cast<size_t>(N) * (kHV * S) * 2);
    const int64_t nch = N / halo_gdn::kGwCk;
    halo_gdn::k_halo_gdn_wmma_prep_h16<kHK, kHV, kC><<<dim3(kHK, static_cast<unsigned>(nch)), 32 * (kHV / kHK), 0, stream>>>(
        h16, sc.gate, sc.beta, tp, N);
    halo_gdn::k_halo_gdn_wmma_scan_h16<kHK, kHV, kC><<<kHV, halo_gdn::kGwNw * 32, 0, stream>>>(
        state_f32, h16, sc.gate, sc.beta, z, w.norm, reinterpret_cast<const unsigned*>(tp), kEps, y16, N, static_cast<int64_t>(kHV * S));
    if (st.S_bf16) {
        halo_gdn::k_halo_gdn_f32_to_bf16<<<static_cast<unsigned>((n_state / 4 + 255) / 256), 256, 0, stream>>>(state_f32, st.S_bf16, n_state);
    }
    if (!launch_ok(err, "gdn_run_prefill_y16")) return false;
    y16_out = y16;
    return true;
#else
    (void) s; (void) w; (void) st; (void) sc; (void) qkv; (void) z; (void) a; (void) b; (void) N; (void) stream; (void) err;
    return false;
#endif
}

bool gdn_verify(const GdnShape& s, const GdnWeights& w, const GdnState& st, GdnScratch& sc, GdnVerifyBuf& vb, const float* qkv, const float* z, const float* a,
                const float* b, int N, float* y, cudaStream_t stream, std::string& err) {
    if (!shape_ok(s, err)) return false;
    if (N < 1 || N > vb.cap) return fail(err, "gdn_verify: N out of range");
    const int C = s.conv_dim(), qk_heads = 2 * s.hk;
    namespace K = strata::kernels;
    float* state_f32 = st.S;
    if (st.S_bf16) {
        if (!sc.S_tmp) return fail(err, "gdn_verify: BF16 state requires S_tmp scratch");
        const size_t n_state = (size_t) s.hv * s.S * s.S;
        halo_gdn::k_halo_gdn_bf16_to_f32<<<static_cast<unsigned>((n_state / 4 + 255) / 256), 256, 0, stream>>>(st.S_bf16, sc.S_tmp, n_state);
        state_f32 = sc.S_tmp;
    }
    gates(s, w, a, b, vb.gate, vb.beta, N, stream);
    cudaMemcpyAsync(vb.qkv, qkv, (size_t) N * C * sizeof(float), cudaMemcpyDeviceToDevice, stream);
    if (N <= kGdnVerifyMax) {
        K::gdn_conv_l2_multi(st.hist, qkv, w.conv, vb.h, C, qk_heads, kEps, N, stream);     // history NOT written
    } else {
        conv_l2_kernel<<<dim3(static_cast<unsigned>(N), static_cast<unsigned>(C / S)), S, 0, stream>>>(
            st.hist, qkv, w.conv, vb.h, C, qk_heads, kEps);                                 // history NOT written
    }
#if !defined(STRATA_HIP_GFX906)
    if (bw_gdn_split_active()) {
        k_bw_gdn_step_split<true, false><<<dim3((unsigned)s.hv, S / kBwGdnCols), 32, 0, stream>>>(
            st.S, vb.h, C, vb.gate, vb.beta, y, s.hk, s.hv, N, nullptr);
        k_bw_gdn_out_norm<<<dim3((unsigned)s.hv, (unsigned)N), S, 0, stream>>>(z, w.norm, kEps, y, s.hv);
        vb.n = N;
        (void) sc;
        return launch_ok(err, "gdn_verify(bw)");
    }
#endif
    if (N > kGdnVerifyMax) return fail(err, "gdn_verify: wide window requires Blackwell split GDN");
    cudaMemcpyAsync(vb.z, z, (size_t) N * s.val_dim() * sizeof(float), cudaMemcpyDeviceToDevice, stream);
    K::gdn_step_norm_multi(state_f32, vb.h, C, vb.gate, vb.beta, z, w.norm, kEps, y, s.hk, s.hv, N, nullptr, stream);   // state NOT written
    vb.n = N;
    return launch_ok(err, "gdn_verify");
}

// graph form of the commit: the window size n is a constant of the graph, the accepted count is read from DEVICE memory (0 .. n leaves nothing to do for 0)
bool gdn_commit_dev(const GdnShape& s, const GdnWeights& w, const GdnState& st, GdnScratch& sc, const GdnVerifyBuf& vb, int n, const int32_t* keep_dev, cudaStream_t stream,
                    std::string& err) {
    if (!shape_ok(s, err)) return false;
    if (n < 1 || n > vb.cap) return fail(err, "gdn_commit_dev: n out of range");
    namespace K = strata::kernels;
    const int C = s.conv_dim();
    float* state_f32 = st.S;
    const size_t n_state = (size_t) s.hv * s.S * s.S;
    if (st.S_bf16) {
        if (!sc.S_tmp) return fail(err, "gdn_commit_dev: BF16 state requires S_tmp scratch");
        halo_gdn::k_halo_gdn_bf16_to_f32<<<static_cast<unsigned>((n_state / 4 + 255) / 256), 256, 0, stream>>>(st.S_bf16, sc.S_tmp, n_state);
        state_f32 = sc.S_tmp;
    }
    if (n <= kGdnVerifyMax) {
        K::gdn_conv_commit(st.hist, vb.qkv, C, keep_dev, stream);
    } else {
        k_bw_gdn_conv_commit_lin<<<(C + 127) / 128, 128, 0, stream>>>(st.hist, vb.qkv, C, keep_dev);
    }
#if !defined(STRATA_HIP_GFX906)
    if (bw_gdn_split_active()) {
        k_bw_gdn_step_split<false, true><<<dim3((unsigned)s.hv, S / kBwGdnCols), 32, 0, stream>>>(
            st.S, vb.h, C, vb.gate, vb.beta, nullptr, s.hk, s.hv, n, keep_dev);
        return launch_ok(err, "gdn_commit_dev(bw)");
    }
#endif
    if (n > kGdnVerifyMax) return fail(err, "gdn_commit_dev: wide window requires Blackwell split GDN");
    K::gdn_step_norm_multi(state_f32, vb.h, C, vb.gate, vb.beta, vb.z, w.norm, kEps, sc.oc, s.hk, s.hv, n, keep_dev, stream);
    if (st.S_bf16) {
        halo_gdn::k_halo_gdn_f32_to_bf16<<<static_cast<unsigned>((n_state / 4 + 255) / 256), 256, 0, stream>>>(state_f32, st.S_bf16, n_state);
    }
    return launch_ok(err, "gdn_commit_dev");
}

bool gdn_commit(const GdnShape& s, const GdnWeights& w, const GdnState& st, GdnScratch& sc, GdnVerifyBuf& vb, int n_keep, cudaStream_t stream, std::string& err) {
    if (!shape_ok(s, err)) return false;
    if (n_keep < 0 || n_keep > vb.n) return fail(err, "gdn_commit: n_keep out of range");
    if (n_keep == 0) { vb.n = 0; return true; }
    namespace K = strata::kernels;
    const int C = s.conv_dim();
    float* state_f32 = st.S;
    const size_t n_state = (size_t) s.hv * s.S * s.S;
    if (st.S_bf16) {
        if (!sc.S_tmp) return fail(err, "gdn_commit: BF16 state requires S_tmp scratch");
        halo_gdn::k_halo_gdn_bf16_to_f32<<<static_cast<unsigned>((n_state / 4 + 255) / 256), 256, 0, stream>>>(st.S_bf16, sc.S_tmp, n_state);
        state_f32 = sc.S_tmp;
    }
    set_keep(sc, n_keep, stream);
    K::gdn_conv_commit(st.hist, vb.qkv, C, sc.keep, stream);
#if !defined(STRATA_HIP_GFX906)
    if (bw_gdn_split_active()) {
        k_bw_gdn_step_split<false, true><<<dim3((unsigned)s.hv, S / kBwGdnCols), 32, 0, stream>>>(
            st.S, vb.h, C, vb.gate, vb.beta, nullptr, s.hk, s.hv, vb.n, sc.keep);
        vb.n = 0;
        return launch_ok(err, "gdn_commit(bw)");
    }
#endif
    K::gdn_step_norm_multi(state_f32, vb.h, C, vb.gate, vb.beta, vb.z, w.norm, kEps, sc.oc, s.hk, s.hv, vb.n, sc.keep, stream);
    if (st.S_bf16) {
        halo_gdn::k_halo_gdn_f32_to_bf16<<<static_cast<unsigned>((n_state / 4 + 255) / 256), 256, 0, stream>>>(state_f32, st.S_bf16, n_state);
    }
    vb.n = 0;
    return launch_ok(err, "gdn_commit");
}

bool gdn_verify_tree(const GdnShape& s, const GdnWeights& w, const GdnState& st, GdnScratch& sc, GdnVerifyBuf& vb,
                     const float* qkv, const float* z, const float* a, const float* b, int N,
                     const int32_t* d_parent, const int32_t* d_gdn_save, const int32_t* d_gdn_load,
                     float* y, cudaStream_t stream, std::string& err) {
#if defined(STRATA_HIP_GFX906)
    (void)s; (void)w; (void)st; (void)sc; (void)vb; (void)qkv; (void)z; (void)a; (void)b;
    (void)N; (void)d_parent; (void)d_gdn_save; (void)d_gdn_load; (void)y; (void)stream;
    return fail(err, "gdn_verify_tree: unsupported on gfx906");
#else
    if (!shape_ok(s, err)) return false;
    if (N < 1 || N > kGdnVerifyMax) return fail(err, "gdn_verify_tree: N out of range");
    const int C = s.conv_dim(), qk_heads = 2 * s.hk;
    gates(s, w, a, b, vb.gate, vb.beta, N, stream);
    cudaMemcpyAsync(vb.qkv, qkv, static_cast<size_t>(N) * C * sizeof(float), cudaMemcpyDeviceToDevice, stream);
    k_bw_gdn_conv_l2_tree<<<dim3(static_cast<unsigned>(N), static_cast<unsigned>(C / S)), S, 0, stream>>>(
        st.hist, qkv, w.conv, d_parent, vb.h, C, qk_heads, kEps);
    k_bw_gdn_step_split_tree<<<dim3(static_cast<unsigned>(s.hv), S / kBwGdnCols), 32, 0, stream>>>(
        st.S, vb.h, C, vb.gate, vb.beta, d_gdn_save, d_gdn_load, y, s.hk, s.hv, N);
    k_bw_gdn_out_norm<<<dim3(static_cast<unsigned>(s.hv), static_cast<unsigned>(N)), S, 0, stream>>>(
        z, w.norm, kEps, y, s.hv);
    vb.n = N;
    (void)sc;
    return launch_ok(err, "gdn_verify_tree");
#endif
}

bool gdn_commit_tree_dev(const GdnShape& s, const GdnWeights& w, const GdnState& st, GdnScratch& sc, const GdnVerifyBuf& vb,
                         int n, const int32_t* d_win_slots, const int32_t* keep_dev, cudaStream_t stream, std::string& err) {
#if defined(STRATA_HIP_GFX906)
    (void)s; (void)w; (void)st; (void)sc; (void)vb; (void)n; (void)d_win_slots; (void)keep_dev; (void)stream;
    return fail(err, "gdn_commit_tree_dev: unsupported on gfx906");
#else
    if (!shape_ok(s, err)) return false;
    if (n < 1 || n > kGdnVerifyMax) return fail(err, "gdn_commit_tree_dev: n out of range");
    (void)w; (void)sc;
    const int C = s.conv_dim();
    k_bw_gdn_conv_commit_tree<<<(C + 127) / 128, 128, 0, stream>>>(st.hist, vb.qkv, C, d_win_slots, keep_dev);
    k_bw_gdn_step_split_commit_tree<<<dim3(static_cast<unsigned>(s.hv), S / kBwGdnCols), 32, 0, stream>>>(
        st.S, vb.h, C, vb.gate, vb.beta, d_win_slots, keep_dev, s.hk, s.hv);
    return launch_ok(err, "gdn_commit_tree_dev");
#endif
}

}  // namespace strata::q4lite
