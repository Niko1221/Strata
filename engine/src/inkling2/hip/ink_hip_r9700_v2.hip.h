// engine/src/inkling2/hip/ink_hip_r9700_v2.hip.h
// AMD Radeon AI PRO R9700 32 GB (gfx1201, RDNA 4) v2 Roofline Kernels:
//   1. Outlier-Protected Per-32 Q8_g32 + Exact Col-P Trunk (wmma_i8_k32 383 TOPS & sdot4_i32)
//   2. 3-Channel Batched WMMA Loop Controllers (deletes 288 launches + 48 D2D copies/step)
//   3. GQA-4 Shared-KV Prefill, Decode Split-KV & Tree Attention + Fused SConv/QRKV/KVStore (4x less KV DRAM)
//   4. Register-Perm SF4 Direct MoE & Hybrid K-Coalesced m_e<=8 Active-Expert MoE (>500 GB/s at C1/Tree/C64)
//   5. Full-200K Q4_g32 Unembed Screen + Exact S6_K Top-512 Rescore (Decode, CandRows, Tree, & DFlash 2 Head)
// ALL __global__ kernels are strictly guarded by #if INK_R9700_DEV for clean 5-arch HIP compilation.
// MIT License - Copyright (c) 2026 Niko1221 and the Strata contributors.
#pragma once

#include "ink_hip_r9700_attn.hip.h"
#include "ink_hip_r9700_fp8.hip.h"
#include "ink_hip_r9700_spec.hip.h"

namespace strata::inkling2::hip::r9700 {

using strata::hip_uma::GpuBuffer;
using strata::hip_uma::alloc_gpu_buffer;
using strata::hip_uma::free_gpu_buffer;
using strata::inkling2::hip::iv4;
using strata::inkling2::hip::iv8;
using strata::inkling2::hip::iv8_zero;
using strata::inkling2::hip::sdot4_i32;
using strata::inkling2::hip::wave32_max;
#if INK_HAS_WMMA
using strata::inkling2::hip::wmma_acc_m;
using strata::inkling2::hip::wmma_acc_n;
#endif

// =================================================================================================
// 0. Pure-Register Bit-Exact FP8 Scale/Weight Decoders & Load-Time MX8 -> SF4 Transcoder
// =================================================================================================

// Bit-exact unsigned E4M3FN [0..126] -> IEEE FP32 in 2 ALU ops (zero LDS, zero bank conflicts!)
__device__ __forceinline__ float ue4m3_pos_f32(uint32_t u) {
    return (u < 8u) ? (static_cast<float>(u) * 0.001953125f)
                    : ((u < 127u) ? __uint_as_float((u << 20) + 0x3C000000u) : 0.0f);
}

// Bit-exact signed E4M3FN byte [0..255] -> IEEE FP16 bits (uint16 in low 16 bits)
__device__ __forceinline__ uint32_t e4m3_byte_to_f16_bits(uint32_t b) {
    const uint32_t s = (b & 0x80u) << 8;
    const uint32_t u = b & 0x7Fu;
    if (u >= 127u) return 0u;
    const uint32_t mag = (u < 8u)
        ? (static_cast<uint32_t>((0x232221201E1C1800ULL >> (u << 3)) & 0xFFULL) << 8)
        : ((u << 7) + 0x2000u);
    return s | mag;
}

__device__ __forceinline__ uint32_t e4m3x2_to_f16x2_u32(uint32_t b0, uint32_t b1) {
    return e4m3_byte_to_f16_bits(b0) | (e4m3_byte_to_f16_bits(b1) << 16);
}

// Opt-in load-time MX8 -> CODE_SF4 transcoder Pass 1: find max abs weight across [N, K]
__global__ void __launch_bounds__(256) k_r9700_mx8_find_max(
    const uint8_t* __restrict__ W_mx8,
    const uint8_t* __restrict__ S_mx8,
    uint32_t* __restrict__ max_bits_out,
    int N, int K) {
#if INK_R9700_DEV
    const int n = blockIdx.x;
    if (n >= N) return;
    const int tid = threadIdx.x;
    const int nblk32 = K >> 5;
    const uint8_t* wr = W_mx8 + static_cast<size_t>(n) * K;
    const uint8_t* sr = S_mx8 + static_cast<size_t>(n) * nblk32;
    float mx = 0.0f;
    for (int b = tid; b < nblk32; b += 256) {
        const float sc = ue8m0_to_f32(sr[b]);
        const uint8_t* wb = wr + (b << 5);
        float bm = 0.0f;
#pragma unroll
        for (int i = 0; i < 32; ++i) bm = fmaxf(bm, ue4m3_pos_f32(wb[i] & 0x7Fu));
        mx = fmaxf(mx, bm * sc);
    }
    mx = wave32_max(mx);
    if ((tid & 31) == 0 && mx > 0.0f) atomicMax(max_bits_out, __float_as_uint(mx));
#else
    (void)W_mx8; (void)S_mx8; (void)max_bits_out; (void)N; (void)K;
#endif
}

// Opt-in load-time MX8 -> CODE_SF4 transcoder Pass 2: binary-search exact E4M3FN block scale + E2M1 nibbles
__global__ void __launch_bounds__(256) k_r9700_mx8_to_sf4(
    const uint8_t* __restrict__ W_mx8,
    const uint8_t* __restrict__ S_mx8,
    const uint32_t* __restrict__ max_bits_in,
    float* __restrict__ hdr_pair,
    uint8_t* __restrict__ sf4_p,
    uint8_t* __restrict__ sf4_s,
    int N, int K) {
#if INK_R9700_DEV
    const int n = blockIdx.x;
    if (n >= N) return;
    const int tid = threadIdx.x;
    __shared__ float s_pos_e4m3[127];
    if (tid < 127) s_pos_e4m3[tid] = ue4m3_pos_f32(static_cast<uint32_t>(tid));
    __syncthreads();

    const float gmax = __uint_as_float(*max_bits_in);
    const float outer = (gmax > 1e-12f) ? (gmax / (6.0f * 240.0f)) : 1.0f;
    if (n == 0 && tid == 0) {
        hdr_pair[0] = outer;
        hdr_pair[1] = 1.0f;
    }
    const int ng16 = K >> 4;
    const int nb32 = K >> 5;
    const uint8_t* wr = W_mx8 + static_cast<size_t>(n) * K;
    const uint8_t* sr = S_mx8 + static_cast<size_t>(n) * nb32;
    uint8_t* dp = sf4_p + static_cast<size_t>(n) * (K >> 1);
    uint8_t* ds = sf4_s + static_cast<size_t>(n) * ng16;

    const int sub16 = tid >> 4;
    const int l16 = tid & 15;
    for (int g = sub16; g < ng16; g += 16) {
        const int col = (g << 4) + l16;
        const uint8_t wb = wr[col];
        const float sc32 = ue8m0_to_f32(sr[g >> 1]);
        const float v = ((wb & 0x80u) ? -ue4m3_pos_f32(wb & 0x7Fu) : ue4m3_pos_f32(wb & 0x7Fu)) * sc32;
        float bm = fabsf(v);
        bm = fmaxf(bm, __shfl_xor(bm, 8, 32));
        bm = fmaxf(bm, __shfl_xor(bm, 4, 32));
        bm = fmaxf(bm, __shfl_xor(bm, 2, 32));
        bm = fmaxf(bm, __shfl_xor(bm, 1, 32));
        const float sw = (bm > 0.0f) ? (bm / (6.0f * outer)) : 0.0f;
        int lo = 0, hi = 126;
        while (lo < hi) {
            const int mid = (lo + hi) >> 1;
            if (s_pos_e4m3[mid] < sw) lo = mid + 1;
            else hi = mid;
        }
        int sb = lo;
        if (sb > 0 && fabsf(s_pos_e4m3[sb - 1] - sw) < fabsf(s_pos_e4m3[sb] - sw)) --sb;
        if (l16 == 0) ds[g] = static_cast<uint8_t>(sb);

        const float denom = s_pos_e4m3[sb] * outer;
        const float av = (denom > 0.0f) ? (fabsf(v) / denom) : 0.0f;
        const uint32_t mag = (av < 0.25f) ? 0u : (av < 0.75f) ? 1u : (av < 1.25f) ? 2u :
                             (av < 1.75f) ? 3u : (av < 2.50f) ? 4u : (av < 3.50f) ? 5u :
                             (av < 5.00f) ? 6u : 7u;
        const uint32_t nib = ((v < 0.0f && mag > 0u) ? 8u : 0u) | mag;
        const uint32_t hi_nib = __shfl_down(nib, 1, 32);
        if ((l16 & 1) == 0) {
            dp[g * 8 + (l16 >> 1)] = static_cast<uint8_t>((nib & 0xFu) | ((hi_nib & 0xFu) << 4));
        }
    }
#else
    (void)W_mx8; (void)S_mx8; (void)max_bits_in; (void)hdr_pair; (void)sf4_p; (void)sf4_s; (void)N; (void)K;
#endif
}

// =================================================================================================
// 1. Outlier-Protected Per-32 Q8_g32 + Exact Col-P Dense Trunk (1.06 B/w, <0.00005 KLD!)
// =================================================================================================

struct Q8PinMatrix {
    GpuBuffer d_q8;    // int8_t[N, K] (col == pin_col zeroed!)
    GpuBuffer d_sc;    // half_t[N, K / 32]
    GpuBuffer d_pin;   // float[N] (exact FP32 weight at pin_col, or 0 if pin_col < 0)
    int N = 0;
    int K = 0;
    int pin_col = -1;
    bool ready = false;

    void release() noexcept {
        free_gpu_buffer(d_q8);
        free_gpu_buffer(d_sc);
        free_gpu_buffer(d_pin);
        N = K = 0;
        pin_col = -1;
        ready = false;
    }

    size_t bytes() const noexcept { return d_q8.bytes + d_sc.bytes + d_pin.bytes; }
};

// Grid: (N,), Block: 256 (8 waves = 8 groups of 32 per iteration)
__global__ void __launch_bounds__(256) k_r9700_quant_bf16_to_q8_pin(
    const uint16_t* __restrict__ W_bf16,
    int8_t* __restrict__ W_q8,
    half_t* __restrict__ W_sc,
    float* __restrict__ W_pin,
    int N, int K, int pin_col) {
#if INK_R9700_DEV
    const int n = blockIdx.x;
    if (n >= N) return;
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int nb32 = K >> 5;
    const uint16_t* row = W_bf16 + static_cast<size_t>(n) * K;
    if (tid == 0) {
        W_pin[n] = (pin_col >= 0 && pin_col < K) ? bf16_to_f32(row[pin_col]) : 0.0f;
    }
    for (int b = wave; b < nb32; b += 8) {
        const int col = (b << 5) + lane;
        const float v = (col == pin_col) ? 0.0f : bf16_to_f32(row[col]);
        const float am = wave32_max(fabsf(v));
        const float sc = (am > 0.0f) ? (am * (1.0f / 127.0f)) : 0.0f;
        const float inv = (am > 0.0f) ? (127.0f / am) : 0.0f;
        int q = __float2int_rn(v * inv);
        q = q < -127 ? -127 : (q > 127 ? 127 : q);
        W_q8[static_cast<size_t>(n) * K + col] = static_cast<int8_t>(q);
        if (lane == 0) W_sc[static_cast<size_t>(n) * nb32 + b] = static_cast<half_t>(sc);
    }
#else
    (void)W_bf16; (void)W_q8; (void)W_sc; (void)W_pin; (void)N; (void)K; (void)pin_col;
#endif
}

// Quantize 1 or 3 FP32 activation matrices [M, K] -> int8 X_q8 + float X_sc[M, K/32] + float X_pin[M]
// Grid: (((K/32) + 7) / 8, M, n_ins), Block: 256
__global__ void __launch_bounds__(256) k_r9700_quant_act_q8_pin(
    const float* __restrict__ X0,
    const float* __restrict__ X1,
    const float* __restrict__ X2,
    int8_t* __restrict__ X_q8,
    float* __restrict__ X_sc,
    float* __restrict__ X_pin,
    int M, int K, int pin_col) {
#if INK_R9700_DEV
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nb32 = K >> 5;
    const int b = blockIdx.x * 8 + wave;
    const int m = blockIdx.y;
    const int in_id = blockIdx.z;
    if (m >= M || b >= nb32) return;

    const float* src = (in_id == 0 ? X0 : (in_id == 1 ? X1 : X2)) + static_cast<size_t>(m) * K;
    const size_t row_out = static_cast<size_t>(in_id * M + m);
    const int col = (b << 5) + lane;
    float v = src[col];
    if (col == pin_col) {
        X_pin[row_out] = v;
        v = 0.0f;
    } else if (pin_col < 0 && b == 0 && lane == 0) {
        X_pin[row_out] = 0.0f;
    }
    const float am = wave32_max(fabsf(v));
    const float sc = (am > 0.0f) ? (am * (1.0f / 127.0f)) : 0.0f;
    const float inv = (am > 0.0f) ? (127.0f / am) : 0.0f;
    int q = __float2int_rn(v * inv);
    q = q < -127 ? -127 : (q > 127 ? 127 : q);
    X_q8[row_out * K + col] = static_cast<int8_t>(q);
    if (lane == 0) X_sc[row_out * nb32 + b] = sc;
#else
    (void)X0; (void)X1; (void)X2; (void)X_q8; (void)X_sc; (void)X_pin; (void)M; (void)K; (void)pin_col;
#endif
}

// Fused QKVRG + Sink + Global k_dyn/v_dyn Skinny GEMV (M <= 16, K = 2304):
// 16-lane half-warps (8 output rows per CTA, Block=128): nc16 = 2304/16 = 144 -> 9 EXACT iterations of 16 lanes (0% tail waste, 1094 CTAs!).
// Section boundaries (qrg_n=6528, kv_dim=1024, tot_n=8576) are all multiples of 8 -> 1 stream in LDS!
// Grid: ((tot_n + 7) / 8 + (ns + 2*ndyn + 3) / 4, n_mchunks), Block: 128
template <int MC, bool THREE_IN, bool NT_LOAD = false>
__global__ void __launch_bounds__(128, (MC <= 4) ? 4 : 2) k_r9700_q8pin_gemv_qkvrg(
    const int8_t* __restrict__ W_q8,
    const half_t* __restrict__ W_sc,
    const float* __restrict__ W_pin,
    const int8_t* __restrict__ X_q8,       // [THREE_IN ? 3*M : M, K]
    const float* __restrict__ X_sc,        // [THREE_IN ? 3*M : M, K/32]
    const float* __restrict__ X_pin,       // [THREE_IN ? 3*M : M]
    const float* __restrict__ q_in_f32,    // for exact FP32 sinks
    const float* __restrict__ k_in_f32,    // for exact FP32 k_dyn
    const float* __restrict__ v_in_f32,    // for exact FP32 v_dyn
    const float* __restrict__ W_sink,      // [ns, K] or nullptr
    const float* __restrict__ W_kdyn,      // [ndyn, K] or nullptr
    const float* __restrict__ W_vdyn,      // [ndyn, K] or nullptr
    float* __restrict__ q_out,
    float* __restrict__ r_out,
    float* __restrict__ g_out,
    float* __restrict__ k_out,
    float* __restrict__ v_out,
    float* __restrict__ sinks_out,
    float* __restrict__ kdyn_out,
    float* __restrict__ vdyn_out,
    int M, int q_dim, int r_dim, int kv_dim, int ns, int ndyn, int K) {
#if INK_R9700_DEV
    const int tid = threadIdx.x;
    const int wave = tid >> 5;   // 0..3
    const int lane = tid & 31;
    const int m0 = blockIdx.y * MC;
    const int mrows = min(MC, M - m0);
    if (mrows <= 0) return;

    const int qrg_n = 2 * q_dim + r_dim;
    const int tot_n = qrg_n + 2 * kv_dim;
    const int aux_blks = (ns + 2 * ndyn + 3) >> 2;

    // FP32 auxiliary rows (sinks, k_dyn, v_dyn) launched FIRST so Wave 1 hides them completely!
    if (static_cast<int>(blockIdx.x) < aux_blks) {
        const int aux = static_cast<int>(blockIdx.x) * 4 + wave;
        if (aux >= ns + 2 * ndyn) return;
        const float* w_f32 = nullptr;
        const float* x_f32 = nullptr;
        float* y_f32 = nullptr;
        int out_stride = 0, out_col = 0;
        if (aux < ns) {
            if (!W_sink || !sinks_out) return;
            out_col = aux;
            out_stride = ns;
            w_f32 = W_sink + static_cast<size_t>(out_col) * K;
            x_f32 = q_in_f32;
            y_f32 = sinks_out;
        } else if (aux < ns + ndyn) {
            if (!W_kdyn || !kdyn_out) return;
            out_col = aux - ns;
            out_stride = ndyn;
            w_f32 = W_kdyn + static_cast<size_t>(out_col) * K;
            x_f32 = THREE_IN ? k_in_f32 : q_in_f32;
            y_f32 = kdyn_out;
        } else {
            if (!W_vdyn || !vdyn_out) return;
            out_col = aux - (ns + ndyn);
            out_stride = ndyn;
            w_f32 = W_vdyn + static_cast<size_t>(out_col) * K;
            x_f32 = THREE_IN ? v_in_f32 : q_in_f32;
            y_f32 = vdyn_out;
        }
        const int k4 = K >> 2;
        const float4* w4 = reinterpret_cast<const float4*>(w_f32);
        float acc[MC];
#pragma unroll
        for (int m = 0; m < MC; ++m) acc[m] = 0.0f;
        for (int i = lane; i < k4; i += 32) {
            const float4 wv = w4[i];
#pragma unroll
            for (int m = 0; m < MC; ++m) {
                if (m < mrows) {
                    const float4 xv = reinterpret_cast<const float4*>(x_f32 + static_cast<size_t>(m0 + m) * K)[i];
                    acc[m] = fmaf(wv.x, xv.x, fmaf(wv.y, xv.y, fmaf(wv.z, xv.z, fmaf(wv.w, xv.w, acc[m]))));
                }
            }
        }
#pragma unroll
        for (int m = 0; m < MC; ++m) {
            const float s = wave32_sum(acc[m]);
            if (lane == 0 && m < mrows) {
                y_f32[static_cast<size_t>(m0 + m) * out_stride + out_col] = s;
            }
        }
        return;
    }

    __shared__ alignas(16) int8_t sXq[MC * 2304];
    __shared__ float sXs[MC * 72];
    __shared__ float sXp[MC];

    const int main_bx = static_cast<int>(blockIdx.x) - aux_blks;
    const int row0 = main_bx * 8;
    const int sub8 = tid >> 4;   // 0..7
    const int sl = tid & 15;     // 0..15
    const int row = row0 + sub8;

    int in_sel = 0;
    if constexpr (THREE_IN) {
        if (row0 >= qrg_n + kv_dim) in_sel = 2;
        else if (row0 >= qrg_n) in_sel = 1;
    }
    const int nb32 = K >> 5;
    const size_t x_row0 = static_cast<size_t>(in_sel * M + m0);
    {
        const uint4* src = reinterpret_cast<const uint4*>(X_q8 + x_row0 * K);
        uint4* dst = reinterpret_cast<uint4*>(sXq);
        const int n16 = (mrows * K) >> 4;
        for (int i = tid; i < n16; i += 128) dst[i] = src[i];
        for (int i = tid; i < mrows * nb32; i += 128) sXs[i] = X_sc[x_row0 * nb32 + i];
        if (tid < mrows) sXp[tid] = X_pin[x_row0 + tid];
    }
    __syncthreads();
    if (row >= tot_n) return;

    const uint4* w16 = reinterpret_cast<const uint4*>(W_q8 + static_cast<size_t>(row) * K);
    const half_t* wsc = W_sc + static_cast<size_t>(row) * nb32;
    const float wpin = W_pin[row];

    float acc[MC];
#pragma unroll
    for (int m = 0; m < MC; ++m) acc[m] = 0.0f;

    const int nc16 = K >> 4;
    if (K == 2304 && !NT_LOAD) {
#pragma unroll 3
        for (int it = 0; it < 9; ++it) {
            const int c = sl + it * 16;
            const uint4 w = w16[c];
            const int b = c >> 1;
            const float ws = static_cast<float>(wsc[b]);
#pragma unroll
            for (int m = 0; m < MC; ++m) {
                if (m < mrows) {
                    const uint4 a = *reinterpret_cast<const uint4*>(sXq + m * 2304 + (c << 4));
                    int p = sdot4_i32(static_cast<int>(w.x), static_cast<int>(a.x), 0);
                    p = sdot4_i32(static_cast<int>(w.y), static_cast<int>(a.y), p);
                    p = sdot4_i32(static_cast<int>(w.z), static_cast<int>(a.z), p);
                    p = sdot4_i32(static_cast<int>(w.w), static_cast<int>(a.w), p);
                    acc[m] = fmaf(static_cast<float>(p), ws * sXs[m * 72 + b], acc[m]);
                }
            }
        }
    } else {
        for (int c = sl; c < nc16; c += 16) {
            const uint4 w = NT_LOAD ? load_u128_nt(w16 + c) : w16[c];
            const int b = c >> 1;
            const float ws = static_cast<float>(wsc[b]);
#pragma unroll
            for (int m = 0; m < MC; ++m) {
                if (m < mrows) {
                    const uint4 a = *reinterpret_cast<const uint4*>(sXq + m * K + (c << 4));
                    int p = sdot4_i32(static_cast<int>(w.x), static_cast<int>(a.x), 0);
                    p = sdot4_i32(static_cast<int>(w.y), static_cast<int>(a.y), p);
                    p = sdot4_i32(static_cast<int>(w.z), static_cast<int>(a.z), p);
                    p = sdot4_i32(static_cast<int>(w.w), static_cast<int>(a.w), p);
                    acc[m] = fmaf(static_cast<float>(p), ws * sXs[m * nb32 + b], acc[m]);
                }
            }
        }
    }

    float* dst_ptr = nullptr;
    int dst_stride = 0, dst_col = 0;
    if (row < q_dim) { dst_ptr = q_out; dst_stride = q_dim; dst_col = row; }
    else if (row < q_dim + r_dim) { dst_ptr = r_out; dst_stride = r_dim; dst_col = row - q_dim; }
    else if (row < qrg_n) { dst_ptr = g_out; dst_stride = q_dim; dst_col = row - (q_dim + r_dim); }
    else if (row < qrg_n + kv_dim) { dst_ptr = k_out; dst_stride = kv_dim; dst_col = row - qrg_n; }
    else { dst_ptr = v_out; dst_stride = kv_dim; dst_col = row - (qrg_n + kv_dim); }

#pragma unroll
    for (int m = 0; m < MC; ++m) {
        float s = acc[m];
        s += __shfl_xor(s, 8, 32);
        s += __shfl_xor(s, 4, 32);
        s += __shfl_xor(s, 2, 32);
        s += __shfl_xor(s, 1, 32);
        if (sl == 0 && m < mrows) {
            dst_ptr[static_cast<size_t>(m0 + m) * dst_stride + dst_col] = fmaf(wpin, sXp[m], s);
        }
    }
#else
    (void)W_q8; (void)W_sc; (void)W_pin; (void)X_q8; (void)X_sc; (void)X_pin;
    (void)q_in_f32; (void)k_in_f32; (void)v_in_f32; (void)W_sink; (void)W_kdyn; (void)W_vdyn;
    (void)q_out; (void)r_out; (void)g_out; (void)k_out; (void)v_out;
    (void)sinks_out; (void)kdyn_out; (void)vdyn_out;
    (void)M; (void)q_dim; (void)r_dim; (void)kv_dim; (void)ns; (void)ndyn; (void)K;
#endif
}

// Zero-Wave-Tail 64-thread WO Skinny GEMV (4 rows/CTA x 16 lanes/row -> 576 CTAs = 9.000 CTAs/CU across all 64 CUs!)
// Grid: ((N + 3) / 4, n_mchunks), Block: 64
template <int MC, bool FUSE_POST, int MAX_K = 3072, bool NT_LOAD = false>
__global__ void __launch_bounds__(64, (MC * MAX_K <= 12288) ? 8 : 4) k_r9700_q8pin_gemv_wo(
    const int8_t* __restrict__ W_q8,
    const half_t* __restrict__ W_sc,
    const float* __restrict__ W_pin,
    const int8_t* __restrict__ X_q8,
    const float* __restrict__ X_sc,
    const float* __restrict__ X_pin,
    float* __restrict__ oproj_out,         // used when !FUSE_POST
    const float* __restrict__ sconv_w,     // [N, 4] used when FUSE_POST
    const int32_t* __restrict__ slot_ids,  // [M] used when FUSE_POST
    uint16_t* __restrict__ hist_visit,     // [max_slots, 3, N] used when FUSE_POST
    float* __restrict__ cur_inout,         // [M, N] used when FUSE_POST
    float* __restrict__ bsave_out,         // [M, N] or nullptr (non-null on ip % block_size == 0)
    int M, int N, int K) {
#if INK_R9700_DEV
    __shared__ alignas(16) int8_t sXq[MC * MAX_K];
    __shared__ float sXs[MC * (MAX_K >> 5)];
    __shared__ float sXp[MC];

    const int tid = threadIdx.x;
    const int sub4 = tid >> 4;   // 0..3
    const int sl = tid & 15;     // 0..15
    const int m0 = blockIdx.y * MC;
    const int mrows = min(MC, M - m0);
    if (mrows <= 0) return;

    const int nb32 = K >> 5;
    {
        const uint4* src = reinterpret_cast<const uint4*>(X_q8 + static_cast<size_t>(m0) * K);
        uint4* dst = reinterpret_cast<uint4*>(sXq);
        const int n16 = (mrows * K) >> 4;
        for (int i = tid; i < n16; i += 64) dst[i] = src[i];
        for (int i = tid; i < mrows * nb32; i += 64) sXs[i] = X_sc[static_cast<size_t>(m0) * nb32 + i];
        if (tid < mrows) sXp[tid] = X_pin[m0 + tid];
    }
    __syncthreads();

    const int row = blockIdx.x * 4 + sub4;
    if (row >= N) return;

    const uint4* w16 = reinterpret_cast<const uint4*>(W_q8 + static_cast<size_t>(row) * K);
    const half_t* wsc = W_sc + static_cast<size_t>(row) * nb32;
    const float wpin = W_pin[row];

    float acc[MC];
#pragma unroll
    for (int m = 0; m < MC; ++m) acc[m] = 0.0f;

    const int nc16 = K >> 4;
    if (K == 3072 && !NT_LOAD) {
#pragma unroll 4
        for (int it = 0; it < 12; ++it) {
            const int c = sl + it * 16;
            const uint4 w = w16[c];
            const int b = c >> 1;
            const float ws = static_cast<float>(wsc[b]);
#pragma unroll
            for (int m = 0; m < MC; ++m) {
                if (m < mrows) {
                    const uint4 a = *reinterpret_cast<const uint4*>(sXq + m * 3072 + (c << 4));
                    int p = sdot4_i32(static_cast<int>(w.x), static_cast<int>(a.x), 0);
                    p = sdot4_i32(static_cast<int>(w.y), static_cast<int>(a.y), p);
                    p = sdot4_i32(static_cast<int>(w.z), static_cast<int>(a.z), p);
                    p = sdot4_i32(static_cast<int>(w.w), static_cast<int>(a.w), p);
                    acc[m] = fmaf(static_cast<float>(p), ws * sXs[m * 96 + b], acc[m]);
                }
            }
        }
    } else if (K == 2304 && !NT_LOAD) {
#pragma unroll 3
        for (int it = 0; it < 9; ++it) {
            const int c = sl + it * 16;
            const uint4 w = w16[c];
            const int b = c >> 1;
            const float ws = static_cast<float>(wsc[b]);
#pragma unroll
            for (int m = 0; m < MC; ++m) {
                if (m < mrows) {
                    const uint4 a = *reinterpret_cast<const uint4*>(sXq + m * 2304 + (c << 4));
                    int p = sdot4_i32(static_cast<int>(w.x), static_cast<int>(a.x), 0);
                    p = sdot4_i32(static_cast<int>(w.y), static_cast<int>(a.y), p);
                    p = sdot4_i32(static_cast<int>(w.z), static_cast<int>(a.z), p);
                    p = sdot4_i32(static_cast<int>(w.w), static_cast<int>(a.w), p);
                    acc[m] = fmaf(static_cast<float>(p), ws * sXs[m * 72 + b], acc[m]);
                }
            }
        }
    } else {
        for (int c = sl; c < nc16; c += 16) {
            const uint4 w = NT_LOAD ? load_u128_nt(w16 + c) : w16[c];
            const int b = c >> 1;
            const float ws = static_cast<float>(wsc[b]);
#pragma unroll
            for (int m = 0; m < MC; ++m) {
                if (m < mrows) {
                    const uint4 a = *reinterpret_cast<const uint4*>(sXq + m * K + (c << 4));
                    int p = sdot4_i32(static_cast<int>(w.x), static_cast<int>(a.x), 0);
                    p = sdot4_i32(static_cast<int>(w.y), static_cast<int>(a.y), p);
                    p = sdot4_i32(static_cast<int>(w.z), static_cast<int>(a.z), p);
                    p = sdot4_i32(static_cast<int>(w.w), static_cast<int>(a.w), p);
                    acc[m] = fmaf(static_cast<float>(p), ws * sXs[m * nb32 + b], acc[m]);
                }
            }
        }
    }

    float4 sw4 = make_float4(0, 0, 0, 0);
    if constexpr (FUSE_POST) {
        if (sl == 0) sw4 = *reinterpret_cast<const float4*>(sconv_w + static_cast<size_t>(row) * 4);
    }

#pragma unroll
    for (int m = 0; m < MC; ++m) {
        float s = acc[m];
        s += __shfl_xor(s, 8, 32);
        s += __shfl_xor(s, 4, 32);
        s += __shfl_xor(s, 2, 32);
        s += __shfl_xor(s, 1, 32);
        if (sl == 0 && m < mrows) {
            const int gm = m0 + m;
            const float x0 = fmaf(wpin, sXp[m], s);
            if constexpr (FUSE_POST) {
                const int slot = slot_ids[gm];
                uint16_t* h = hist_visit + static_cast<size_t>(slot) * 3 * N + row;
                const uint16_t b0 = h[0], b1 = h[N], b2 = h[2 * N];
                const float h0 = bf16_to_f32(b0);
                const float h1 = bf16_to_f32(b1);
                const float h2 = bf16_to_f32(b2);
                const float y = (x0 + sw4.x * h0 + sw4.y * h1 + sw4.z * h2 + sw4.w * x0) * 0.44721359549995793f;
                h[0] = b1;
                h[N] = b2;
                h[2 * N] = strata::inkling2::hip::f32_to_bf16(x0);
                const size_t idx = static_cast<size_t>(gm) * N + row;
                if (bsave_out != nullptr) {
                    bsave_out[idx] = cur_inout[idx];
                    cur_inout[idx] = y;
                } else {
                    cur_inout[idx] += y;
                }
            } else {
                oproj_out[static_cast<size_t>(gm) * N + row] = x0;
            }
        }
    }
#else
    (void)W_q8; (void)W_sc; (void)W_pin; (void)X_q8; (void)X_sc; (void)X_pin;
    (void)oproj_out; (void)sconv_w; (void)slot_ids; (void)hist_visit; (void)cur_inout; (void)bsave_out;
    (void)M; (void)N; (void)K;
#endif
}

// =================================================================================================
// 1a. Outlier-Protected Per-32 Q6_g32 + Exact Col-P Dense Trunk for Non-Tapped Layers (B <= 16)
//     63 uniform levels [-31..+31] with 5-point MSE clip: 16x lower quantization noise than Q4
//     while cutting trunk DRAM by 24% and unpacking in 3 bitwise VALU ops to exact 4*q in sdot4_i32!
// =================================================================================================
struct Q6PinMatrix {
    GpuBuffer d_lo;    // uint8_t[N, K / 2] (top 4 bits of q[0..15] in lo nibble, q[16..31] in hi nibble)
    GpuBuffer d_hi;    // uint8_t[N, K / 4] (low 2 bits of 4 sub-groups of 4 packed into 1 byte)
    GpuBuffer d_sc;    // half_t[N, K / 32] (MSE-optimal group scale)
    GpuBuffer d_pin;   // float[N] (exact FP32 weight at pin_col, or 0)
    int N = 0;
    int K = 0;
    int pin_col = -1;
    bool ready = false;

    void release() noexcept {
        free_gpu_buffer(d_lo);
        free_gpu_buffer(d_hi);
        free_gpu_buffer(d_sc);
        free_gpu_buffer(d_pin);
        N = K = 0;
        pin_col = -1;
        ready = false;
    }

    size_t bytes() const noexcept { return d_lo.bytes + d_hi.bytes + d_sc.bytes + d_pin.bytes; }
};

// Grid: (N,), Block: 256 (8 waves = 8 groups of 32 per iteration; 5-point MSE scale search over [-31..+31])
// Parameterized super-tile [rblk(ROWS_CTA), kstep(LANES_ROW), tid64] so Block=64 GEMVs coalesce 100% with 0 wave tail!
template <int ROWS_CTA, int LANES_ROW>
__global__ void __launch_bounds__(256) k_r9700_quant_bf16_to_q6_pin_tiled(
    const uint16_t* __restrict__ W_bf16,
    uint8_t* __restrict__ W_lo,
    uint8_t* __restrict__ W_hi,
    half_t* __restrict__ W_sc,
    float* __restrict__ W_pin,
    int N, int K, int pin_col,
    int q4_row_lo = -1, int q4_row_hi = -1) {
#if INK_R9700_DEV
    static_assert(ROWS_CTA * LANES_ROW == 64, "Q6 super-tile expects 64 threads/CTA");
    const int n = blockIdx.x;
    if (n >= N) return;
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int nb32 = K >> 5;
    const int n_kstep = (nb32 + LANES_ROW - 1) / LANES_ROW;
    const int rblk = n / ROWS_CTA;
    const int sub = n % ROWS_CTA;
    const bool is_q4_row = (q4_row_hi > q4_row_lo && n >= q4_row_lo && n < q4_row_hi);
    const int hi_rblk = (q4_row_hi > q4_row_lo && n >= q4_row_hi)
        ? (rblk - (q4_row_hi - q4_row_lo) / ROWS_CTA)
        : rblk;
    const uint16_t* row = W_bf16 + static_cast<size_t>(n) * K;
    if (tid == 0) {
        W_pin[n] = (pin_col >= 0 && pin_col < K) ? bf16_to_f32(row[pin_col]) : 0.0f;
    }
    for (int b = wave; b < nb32; b += 8) {
        const int col = (b << 5) + lane;
        const float v = (col == pin_col) ? 0.0f : bf16_to_f32(row[col]);
        const float am = wave32_max(fabsf(v));
        const int ks = b / LANES_ROW;
        const int sl = b % LANES_ROW;
        const size_t cell = (static_cast<size_t>(rblk) * n_kstep + ks) * 64u + static_cast<size_t>(sub * LANES_ROW + sl);
        if (is_q4_row) {
            const float sc0 = (am > 0.0f) ? (am * (1.0f / 7.5f)) : 0.0f;
            float best_sc = 0.0f;
            if (sc0 > 0.0f) {
                float best_err = 1e30f;
                constexpr float kClips4[5] = {0.90f, 0.94f, 0.97f, 0.99f, 1.00f};
#pragma unroll
                for (int ci = 0; ci < 5; ++ci) {
                    const float sc_c = static_cast<float>(static_cast<half_t>(sc0 * kClips4[ci]));
                    if (sc_c <= 0.0f) continue;
                    const float inv_c = 1.0f / sc_c;
                    int qc = __float2int_rn(v * inv_c);
                    qc = qc < -8 ? -8 : (qc > 7 ? 7 : qc);
                    const float df = v - static_cast<float>(qc) * sc_c;
                    const float mse = wave32_sum(df * df);
                    if (mse < best_err) { best_err = mse; best_sc = sc_c; }
                }
            }
            const float inv = (best_sc > 0.0f) ? (1.0f / best_sc) : 0.0f;
            int q = __float2int_rn(v * inv);
            q = q < -8 ? -8 : (q > 7 ? 7 : q);
            const uint32_t u4 = static_cast<uint32_t>(q) & 0xFu;
            const uint32_t u4_top = __shfl_down(u4, 16, 32);
            if (lane < 16) {
                W_lo[cell * 16u + lane] = static_cast<uint8_t>(u4 | (u4_top << 4));
            }
            if (lane == 0) W_sc[cell] = static_cast<half_t>(best_sc);
            continue;
        }
        const float sc0 = (am > 0.0f) ? (am * (1.0f / 31.0f)) : 0.0f;
        float best_sc = 0.0f;
        if (sc0 > 0.0f) {
            float best_err = 1e30f;
            constexpr float kClips[5] = {0.92f, 0.95f, 0.975f, 0.99f, 1.00f};
#pragma unroll
            for (int ci = 0; ci < 5; ++ci) {
                const float sc_c = static_cast<float>(static_cast<half_t>(sc0 * kClips[ci]));
                if (sc_c <= 0.0f) continue;
                const float inv_c = 1.0f / sc_c;
                int qc = __float2int_rn(v * inv_c);
                qc = qc < -31 ? -31 : (qc > 31 ? 31 : qc);
                const float df = v - static_cast<float>(qc) * sc_c;
                const float mse = wave32_sum(df * df);
                if (mse < best_err) { best_err = mse; best_sc = sc_c; }
            }
        }
        const float inv = (best_sc > 0.0f) ? (1.0f / best_sc) : 0.0f;
        int q = __float2int_rn(v * inv);
        q = q < -31 ? -31 : (q > 31 ? 31 : q);
        const uint32_t u6 = static_cast<uint32_t>(q) & 0x3Fu;
        const uint32_t hi4 = (u6 >> 2) & 0xFu;
        const uint32_t lo2 = u6 & 0x3u;
        const uint32_t hi4_top = __shfl_down(hi4, 16, 32);
        const size_t hi_cell = (static_cast<size_t>(hi_rblk) * n_kstep + ks) * 64u + static_cast<size_t>(sub * LANES_ROW + sl);
        if (lane < 16) {
            W_lo[cell * 16u + lane] = static_cast<uint8_t>(hi4 | (hi4_top << 4));
        }
        const uint32_t lo2_p4  = __shfl_down(lo2,  4, 32);
        const uint32_t lo2_p16 = __shfl_down(lo2, 16, 32);
        const uint32_t lo2_p20 = __shfl_down(lo2, 20, 32);
        const uint8_t packed_hi = static_cast<uint8_t>(lo2 | (lo2_p4 << 2) | (lo2_p16 << 4) | (lo2_p20 << 6));
        if (lane < 4) {
            W_hi[hi_cell * 8u + lane] = packed_hi;
        } else if (lane >= 8 && lane < 12) {
            W_hi[hi_cell * 8u + 4u + (lane - 8)] = packed_hi;
        }
        if (lane == 0) W_sc[cell] = static_cast<half_t>(best_sc);
    }
#else
    (void)W_bf16; (void)W_lo; (void)W_hi; (void)W_sc; (void)W_pin; (void)N; (void)K; (void)pin_col;
    (void)q4_row_lo; (void)q4_row_hi;
#endif
}

// Zero-Wave-Tail 64-thread (8 WGs/CU = 32 waves/WGP!) Q6_g32 (+ Optional Q4_g32 gate_attn) + Exact Col-P QKVRG Skinny GEMV:
// 8 sub-warps of 8 lanes = 8 rows/CTA (1072+44 = 1116 CTAs across 64 CUs, 128B cache lines on W_lo, 9 exact iters on K=2304!).
// Grid: ((tot_n + 7) / 8 + (ns + 2*ndyn + 1) / 2, n_mchunks), Block: 64
template <int MC, bool THREE_IN, bool NT_LOAD = false, bool GA_Q4 = false>
__global__ void __launch_bounds__(64, (MC <= 4) ? 8 : 4) k_r9700_q6pin_gemv_qkvrg(
    const uint8_t* __restrict__ W_lo,
    const uint8_t* __restrict__ W_hi,
    const half_t* __restrict__ W_sc,
    const float* __restrict__ W_pin,
    const int8_t* __restrict__ X_q8,
    const float* __restrict__ X_sc,
    const float* __restrict__ X_pin,
    const float* __restrict__ q_in_f32,
    const float* __restrict__ k_in_f32,
    const float* __restrict__ v_in_f32,
    const float* __restrict__ W_sink,
    const float* __restrict__ W_kdyn,
    const float* __restrict__ W_vdyn,
    float* __restrict__ q_out,
    float* __restrict__ r_out,
    float* __restrict__ g_out,
    float* __restrict__ k_out,
    float* __restrict__ v_out,
    float* __restrict__ sinks_out,
    float* __restrict__ kdyn_out,
    float* __restrict__ vdyn_out,
    int M, int q_dim, int r_dim, int kv_dim, int ns, int ndyn, int K) {
#if INK_R9700_DEV
    const int tid = threadIdx.x;
    const int wave = tid >> 5;   // 0..1
    const int lane = tid & 31;
    const int m0 = blockIdx.y * MC;
    const int mrows = min(MC, M - m0);
    if (mrows <= 0) return;

    const int qrg_n = 2 * q_dim + r_dim;
    const int tot_n = qrg_n + 2 * kv_dim;
    const int aux_blks = (ns + 2 * ndyn + 1) >> 1;

    if (static_cast<int>(blockIdx.x) < aux_blks) {
        const int aux = static_cast<int>(blockIdx.x) * 2 + wave;
        if (aux >= ns + 2 * ndyn) return;
        const float* w_f32 = nullptr;
        const float* x_f32 = nullptr;
        float* y_f32 = nullptr;
        int out_stride = 0, out_col = 0;
        if (aux < ns) {
            if (!W_sink || !sinks_out) return;
            out_col = aux; out_stride = ns;
            w_f32 = W_sink + static_cast<size_t>(out_col) * K;
            x_f32 = q_in_f32; y_f32 = sinks_out;
        } else if (aux < ns + ndyn) {
            if (!W_kdyn || !kdyn_out) return;
            out_col = aux - ns; out_stride = ndyn;
            w_f32 = W_kdyn + static_cast<size_t>(out_col) * K;
            x_f32 = THREE_IN ? k_in_f32 : q_in_f32; y_f32 = kdyn_out;
        } else {
            if (!W_vdyn || !vdyn_out) return;
            out_col = aux - (ns + ndyn); out_stride = ndyn;
            w_f32 = W_vdyn + static_cast<size_t>(out_col) * K;
            x_f32 = THREE_IN ? v_in_f32 : q_in_f32; y_f32 = vdyn_out;
        }
        const int k4 = K >> 2;
        const float4* w4 = reinterpret_cast<const float4*>(w_f32);
        float acc[MC];
#pragma unroll
        for (int m = 0; m < MC; ++m) acc[m] = 0.0f;
        for (int i = lane; i < k4; i += 32) {
            const float4 wv = w4[i];
#pragma unroll
            for (int m = 0; m < MC; ++m) {
                if (m < mrows) {
                    const float4 xv = reinterpret_cast<const float4*>(x_f32 + static_cast<size_t>(m0 + m) * K)[i];
                    acc[m] = fmaf(wv.x, xv.x, fmaf(wv.y, xv.y, fmaf(wv.z, xv.z, fmaf(wv.w, xv.w, acc[m]))));
                }
            }
        }
#pragma unroll
        for (int m = 0; m < MC; ++m) {
            const float s = wave32_sum(acc[m]);
            if (lane == 0 && m < mrows) y_f32[static_cast<size_t>(m0 + m) * out_stride + out_col] = s;
        }
        return;
    }

    __shared__ alignas(16) int8_t sXq[MC * 2304];
    __shared__ float sXs[MC * 72];
    __shared__ float sXp[MC];

    const int main_bx = static_cast<int>(blockIdx.x) - aux_blks;
    const int row0 = main_bx * 8;
    const int sub8 = tid >> 3;   // 0..7
    const int sl = tid & 7;      // 0..7
    const int row = row0 + sub8;

    int in_sel = 0;
    if constexpr (THREE_IN) {
        if (row0 >= qrg_n + kv_dim) in_sel = 2;
        else if (row0 >= qrg_n) in_sel = 1;
    }
    const int nb32 = K >> 5;
    const size_t x_row0 = static_cast<size_t>(in_sel * M + m0);
    {
        const uint4* src = reinterpret_cast<const uint4*>(X_q8 + x_row0 * K);
        uint4* dst = reinterpret_cast<uint4*>(sXq);
        const int n16 = (mrows * K) >> 4;
        for (int i = tid; i < n16; i += 64) dst[i] = src[i];
        for (int i = tid; i < mrows * nb32; i += 64) sXs[i] = X_sc[x_row0 * nb32 + i] * 0.25f;
        if (tid < mrows) sXp[tid] = X_pin[x_row0 + tid];
    }
    __syncthreads();
    if (row >= tot_n) return;

    const int n_kstep8 = (nb32 + 7) >> 3;
    const int ga_bx0 = (q_dim + r_dim) >> 3;
    const int ga_bx1 = qrg_n >> 3;
    const bool is_ga_q4 = GA_Q4 && (main_bx >= ga_bx0 && main_bx < ga_bx1);
    const int hi_bx = (GA_Q4 && main_bx >= ga_bx1) ? (main_bx - (ga_bx1 - ga_bx0)) : main_bx;
    const size_t tile_base = static_cast<size_t>(main_bx) * n_kstep8 * 64u;
    const size_t hi_base   = static_cast<size_t>(hi_bx) * n_kstep8 * 64u;
    const uint4* wp16 = reinterpret_cast<const uint4*>(W_lo) + tile_base;
    const uint2* wh8  = reinterpret_cast<const uint2*>(W_hi) + hi_base;
    const half_t* wsc = W_sc + tile_base;
    const float wpin = W_pin[row];

    float acc[MC];
#pragma unroll
    for (int m = 0; m < MC; ++m) acc[m] = 0.0f;

    if (is_ga_q4 && K == 2304 && !NT_LOAD) {
#pragma unroll 3
        for (int ks = 0; ks < 9; ++ks) {
            const int blk = (ks << 3) | sl;
            const size_t idx = static_cast<size_t>(ks) * 64u + static_cast<size_t>(tid);
            const uint4 w = wp16[idx];
            const float ws = static_cast<float>(wsc[idx]) * 0.25f;
            const int d0 = static_cast<int>((w.x << 4) & 0xF0F0F0F0u);
            const int d1 = static_cast<int>((w.y << 4) & 0xF0F0F0F0u);
            const int d2 = static_cast<int>((w.z << 4) & 0xF0F0F0F0u);
            const int d3 = static_cast<int>((w.w << 4) & 0xF0F0F0F0u);
            const int d4 = static_cast<int>( w.x       & 0xF0F0F0F0u);
            const int d5 = static_cast<int>( w.y       & 0xF0F0F0F0u);
            const int d6 = static_cast<int>( w.z       & 0xF0F0F0F0u);
            const int d7 = static_cast<int>( w.w       & 0xF0F0F0F0u);
#pragma unroll
            for (int m = 0; m < MC; ++m) {
                if (m < mrows) {
                    const uint4 a0 = *reinterpret_cast<const uint4*>(sXq + m * 2304 + (blk << 5));
                    const uint4 a1 = *reinterpret_cast<const uint4*>(sXq + m * 2304 + (blk << 5) + 16);
                    int p = sdot4_i32(d0, static_cast<int>(a0.x), 0);
                    p = sdot4_i32(d1, static_cast<int>(a0.y), p);
                    p = sdot4_i32(d2, static_cast<int>(a0.z), p);
                    p = sdot4_i32(d3, static_cast<int>(a0.w), p);
                    p = sdot4_i32(d4, static_cast<int>(a1.x), p);
                    p = sdot4_i32(d5, static_cast<int>(a1.y), p);
                    p = sdot4_i32(d6, static_cast<int>(a1.z), p);
                    p = sdot4_i32(d7, static_cast<int>(a1.w), p);
                    acc[m] = fmaf(static_cast<float>(p), ws * sXs[m * 72 + blk], acc[m]);
                }
            }
        }
    } else if (is_ga_q4) {
        for (int ks = 0; ks < n_kstep8; ++ks) {
            const int blk = (ks << 3) | sl;
            if (blk < nb32) {
                const size_t idx = static_cast<size_t>(ks) * 64u + static_cast<size_t>(tid);
                const uint4 w = NT_LOAD ? load_u128_nt(wp16 + idx) : wp16[idx];
                const float ws = static_cast<float>(wsc[idx]) * 0.25f;
                const int d0 = static_cast<int>((w.x << 4) & 0xF0F0F0F0u);
                const int d1 = static_cast<int>((w.y << 4) & 0xF0F0F0F0u);
                const int d2 = static_cast<int>((w.z << 4) & 0xF0F0F0F0u);
                const int d3 = static_cast<int>((w.w << 4) & 0xF0F0F0F0u);
                const int d4 = static_cast<int>( w.x       & 0xF0F0F0F0u);
                const int d5 = static_cast<int>( w.y       & 0xF0F0F0F0u);
                const int d6 = static_cast<int>( w.z       & 0xF0F0F0F0u);
                const int d7 = static_cast<int>( w.w       & 0xF0F0F0F0u);
#pragma unroll
                for (int m = 0; m < MC; ++m) {
                    if (m < mrows) {
                        const uint4 a0 = *reinterpret_cast<const uint4*>(sXq + m * K + (blk << 5));
                        const uint4 a1 = *reinterpret_cast<const uint4*>(sXq + m * K + (blk << 5) + 16);
                        int p = sdot4_i32(d0, static_cast<int>(a0.x), 0);
                        p = sdot4_i32(d1, static_cast<int>(a0.y), p);
                        p = sdot4_i32(d2, static_cast<int>(a0.z), p);
                        p = sdot4_i32(d3, static_cast<int>(a0.w), p);
                        p = sdot4_i32(d4, static_cast<int>(a1.x), p);
                        p = sdot4_i32(d5, static_cast<int>(a1.y), p);
                        p = sdot4_i32(d6, static_cast<int>(a1.z), p);
                        p = sdot4_i32(d7, static_cast<int>(a1.w), p);
                        acc[m] = fmaf(static_cast<float>(p), ws * sXs[m * nb32 + blk], acc[m]);
                    }
                }
            }
        }
    } else if (K == 2304 && !NT_LOAD) {
#pragma unroll 3
        for (int ks = 0; ks < 9; ++ks) {
            const int blk = (ks << 3) | sl;
            const size_t idx = static_cast<size_t>(ks) * 64u + static_cast<size_t>(tid);
            const uint4 w  = wp16[idx];
            const uint2 wh = wh8[idx];
            const float ws = static_cast<float>(wsc[idx]);
            const int d0 = static_cast<int>(((w.x << 4) & 0xF0F0F0F0u) | ((wh.x << 2) & 0x0C0C0C0Cu));
            const int d1 = static_cast<int>(((w.y << 4) & 0xF0F0F0F0u) | ( wh.x       & 0x0C0C0C0Cu));
            const int d2 = static_cast<int>(((w.z << 4) & 0xF0F0F0F0u) | ((wh.y << 2) & 0x0C0C0C0Cu));
            const int d3 = static_cast<int>(((w.w << 4) & 0xF0F0F0F0u) | ( wh.y       & 0x0C0C0C0Cu));
            const int d4 = static_cast<int>(( w.x       & 0xF0F0F0F0u) | ((wh.x >> 2) & 0x0C0C0C0Cu));
            const int d5 = static_cast<int>(( w.y       & 0xF0F0F0F0u) | ((wh.x >> 4) & 0x0C0C0C0Cu));
            const int d6 = static_cast<int>(( w.z       & 0xF0F0F0F0u) | ((wh.y >> 2) & 0x0C0C0C0Cu));
            const int d7 = static_cast<int>(( w.w       & 0xF0F0F0F0u) | ((wh.y >> 4) & 0x0C0C0C0Cu));
#pragma unroll
            for (int m = 0; m < MC; ++m) {
                if (m < mrows) {
                    const uint4 a0 = *reinterpret_cast<const uint4*>(sXq + m * 2304 + (blk << 5));
                    const uint4 a1 = *reinterpret_cast<const uint4*>(sXq + m * 2304 + (blk << 5) + 16);
                    int p = sdot4_i32(d0, static_cast<int>(a0.x), 0);
                    p = sdot4_i32(d1, static_cast<int>(a0.y), p);
                    p = sdot4_i32(d2, static_cast<int>(a0.z), p);
                    p = sdot4_i32(d3, static_cast<int>(a0.w), p);
                    p = sdot4_i32(d4, static_cast<int>(a1.x), p);
                    p = sdot4_i32(d5, static_cast<int>(a1.y), p);
                    p = sdot4_i32(d6, static_cast<int>(a1.z), p);
                    p = sdot4_i32(d7, static_cast<int>(a1.w), p);
                    acc[m] = fmaf(static_cast<float>(p), ws * sXs[m * 72 + blk], acc[m]);
                }
            }
        }
    } else {
        for (int ks = 0; ks < n_kstep8; ++ks) {
            const int blk = (ks << 3) | sl;
            if (blk < nb32) {
                const size_t idx = static_cast<size_t>(ks) * 64u + static_cast<size_t>(tid);
                const uint4 w  = NT_LOAD ? load_u128_nt(wp16 + idx) : wp16[idx];
                const uint2 wh = NT_LOAD ? load_u64_nt(wh8 + idx)   : wh8[idx];
                const float ws = static_cast<float>(wsc[idx]);
                const int d0 = static_cast<int>(((w.x << 4) & 0xF0F0F0F0u) | ((wh.x << 2) & 0x0C0C0C0Cu));
                const int d1 = static_cast<int>(((w.y << 4) & 0xF0F0F0F0u) | ( wh.x       & 0x0C0C0C0Cu));
                const int d2 = static_cast<int>(((w.z << 4) & 0xF0F0F0F0u) | ((wh.y << 2) & 0x0C0C0C0Cu));
                const int d3 = static_cast<int>(((w.w << 4) & 0xF0F0F0F0u) | ( wh.y       & 0x0C0C0C0Cu));
                const int d4 = static_cast<int>(( w.x       & 0xF0F0F0F0u) | ((wh.x >> 2) & 0x0C0C0C0Cu));
                const int d5 = static_cast<int>(( w.y       & 0xF0F0F0F0u) | ((wh.x >> 4) & 0x0C0C0C0Cu));
                const int d6 = static_cast<int>(( w.z       & 0xF0F0F0F0u) | ((wh.y >> 2) & 0x0C0C0C0Cu));
                const int d7 = static_cast<int>(( w.w       & 0xF0F0F0F0u) | ((wh.y >> 4) & 0x0C0C0C0Cu));
#pragma unroll
                for (int m = 0; m < MC; ++m) {
                    if (m < mrows) {
                        const uint4 a0 = *reinterpret_cast<const uint4*>(sXq + m * K + (blk << 5));
                        const uint4 a1 = *reinterpret_cast<const uint4*>(sXq + m * K + (blk << 5) + 16);
                        int p = sdot4_i32(d0, static_cast<int>(a0.x), 0);
                        p = sdot4_i32(d1, static_cast<int>(a0.y), p);
                        p = sdot4_i32(d2, static_cast<int>(a0.z), p);
                        p = sdot4_i32(d3, static_cast<int>(a0.w), p);
                        p = sdot4_i32(d4, static_cast<int>(a1.x), p);
                        p = sdot4_i32(d5, static_cast<int>(a1.y), p);
                        p = sdot4_i32(d6, static_cast<int>(a1.z), p);
                        p = sdot4_i32(d7, static_cast<int>(a1.w), p);
                        acc[m] = fmaf(static_cast<float>(p), ws * sXs[m * nb32 + blk], acc[m]);
                    }
                }
            }
        }
    }

    float* dst_ptr = nullptr;
    int dst_stride = 0, dst_col = 0;
    if (row < q_dim) { dst_ptr = q_out; dst_stride = q_dim; dst_col = row; }
    else if (row < q_dim + r_dim) { dst_ptr = r_out; dst_stride = r_dim; dst_col = row - q_dim; }
    else if (row < qrg_n) { dst_ptr = g_out; dst_stride = q_dim; dst_col = row - (q_dim + r_dim); }
    else if (row < qrg_n + kv_dim) { dst_ptr = k_out; dst_stride = kv_dim; dst_col = row - qrg_n; }
    else { dst_ptr = v_out; dst_stride = kv_dim; dst_col = row - (qrg_n + kv_dim); }

#pragma unroll
    for (int m = 0; m < MC; ++m) {
        float s = acc[m];
        s += __shfl_xor(s, 4, 32);
        s += __shfl_xor(s, 2, 32);
        s += __shfl_xor(s, 1, 32);
        if (sl == 0 && m < mrows) {
            dst_ptr[static_cast<size_t>(m0 + m) * dst_stride + dst_col] = fmaf(wpin, sXp[m], s);
        }
    }
#else
    (void)W_lo; (void)W_hi; (void)W_sc; (void)W_pin; (void)X_q8; (void)X_sc; (void)X_pin;
    (void)q_in_f32; (void)k_in_f32; (void)v_in_f32; (void)W_sink; (void)W_kdyn; (void)W_vdyn;
    (void)q_out; (void)r_out; (void)g_out; (void)k_out; (void)v_out;
    (void)sinks_out; (void)kdyn_out; (void)vdyn_out;
    (void)M; (void)q_dim; (void)r_dim; (void)kv_dim; (void)ns; (void)ndyn; (void)K;
#endif
}

__device__ __forceinline__ uint32_t load_u32_nt(const uint32_t* p) {
#if defined(__HIP_DEVICE_COMPILE__) && INK_GFX12
    return __builtin_nontemporal_load(p);
#else
    return *p;
#endif
}

// Single-GPU-Wave 288-CTA Block=64 (<8, 8> super-tiled) Q5_g32 WO Skinny GEMV (N=2304 -> 288 <= 512 WGs = 1.000 wave, 12 exact iters!):
// Grid: ((N + 7) / 8, n_mchunks), Block: 64
template <int MC, bool FUSE_POST, int MAX_K = 3072, bool NT_LOAD = false>
__global__ void __launch_bounds__(64, (MC * MAX_K <= 6144) ? 8 : 4) k_r9700_q5pin_gemv_wo_8x8(
    const uint8_t* __restrict__ W_lo,
    const uint8_t* __restrict__ W_hi,
    const half_t* __restrict__ W_sc,
    const float* __restrict__ W_pin,
    const int8_t* __restrict__ X_q8,
    const float* __restrict__ X_sc,
    const float* __restrict__ X_pin,
    float* __restrict__ oproj_out,
    const float* __restrict__ sconv_w,
    const int32_t* __restrict__ slot_ids,
    uint16_t* __restrict__ hist_visit,
    float* __restrict__ cur_inout,
    float* __restrict__ bsave_out,
    int M, int N, int K) {
#if INK_R9700_DEV
    __shared__ alignas(16) int8_t sXq[MC * MAX_K];
    __shared__ float sXs[MC * (MAX_K >> 5)];
    __shared__ float sXp[MC];

    const int tid = threadIdx.x;
    const int sub8 = tid >> 3;   // 0..7
    const int sl = tid & 7;      // 0..7
    const int m0 = blockIdx.y * MC;
    const int mrows = min(MC, M - m0);
    if (mrows <= 0) return;

    const int nb32 = K >> 5;
    {
        const uint4* src = reinterpret_cast<const uint4*>(X_q8 + static_cast<size_t>(m0) * K);
        uint4* dst = reinterpret_cast<uint4*>(sXq);
        const int n16 = (mrows * K) >> 4;
        for (int i = tid; i < n16; i += 64) dst[i] = src[i];
        for (int i = tid; i < mrows * nb32; i += 64) sXs[i] = X_sc[static_cast<size_t>(m0) * nb32 + i] * 0.125f;
        if (tid < mrows) sXp[tid] = X_pin[m0 + tid];
    }
    __syncthreads();

    const int row = blockIdx.x * 8 + sub8;
    if (row >= N) return;

    const int n_kstep8 = (nb32 + 7) >> 3;
    const size_t tile_base = static_cast<size_t>(blockIdx.x) * n_kstep8 * 64u;
    const uint4* wp16   = reinterpret_cast<const uint4*>(W_lo) + tile_base;
    const uint32_t* wh4 = reinterpret_cast<const uint32_t*>(W_hi) + tile_base;
    const half_t* wsc   = W_sc + tile_base;
    const float wpin = W_pin[row];

    float acc[MC];
#pragma unroll
    for (int m = 0; m < MC; ++m) acc[m] = 0.0f;

    for (int ks = 0; ks < n_kstep8; ++ks) {
        const int blk = (ks << 3) | sl;
        if (blk < nb32) {
            const size_t idx = static_cast<size_t>(ks) * 64u + static_cast<size_t>(tid);
            const uint4 w     = NT_LOAD ? load_u128_nt(wp16 + idx) : wp16[idx];
            const uint32_t wh = NT_LOAD ? load_u32_nt(wh4 + idx)   : wh4[idx];
            const float ws = static_cast<float>(wsc[idx]);
            const int d0 = static_cast<int>(( wh       & 0x80808080u) | ((w.x << 3) & 0x78787878u));
            const int d1 = static_cast<int>(((wh << 1) & 0x80808080u) | ((w.y << 3) & 0x78787878u));
            const int d2 = static_cast<int>(((wh << 2) & 0x80808080u) | ((w.z << 3) & 0x78787878u));
            const int d3 = static_cast<int>(((wh << 3) & 0x80808080u) | ((w.w << 3) & 0x78787878u));
            const int d4 = static_cast<int>(((wh << 4) & 0x80808080u) | ((w.x >> 1) & 0x78787878u));
            const int d5 = static_cast<int>(((wh << 5) & 0x80808080u) | ((w.y >> 1) & 0x78787878u));
            const int d6 = static_cast<int>(((wh << 6) & 0x80808080u) | ((w.z >> 1) & 0x78787878u));
            const int d7 = static_cast<int>(((wh << 7) & 0x80808080u) | ((w.w >> 1) & 0x78787878u));
#pragma unroll
            for (int m = 0; m < MC; ++m) {
                if (m < mrows) {
                    const uint4 a0 = *reinterpret_cast<const uint4*>(sXq + m * K + (blk << 5));
                    const uint4 a1 = *reinterpret_cast<const uint4*>(sXq + m * K + (blk << 5) + 16);
                    int p = sdot4_i32(d0, static_cast<int>(a0.x), 0);
                    p = sdot4_i32(d1, static_cast<int>(a0.y), p);
                    p = sdot4_i32(d2, static_cast<int>(a0.z), p);
                    p = sdot4_i32(d3, static_cast<int>(a0.w), p);
                    p = sdot4_i32(d4, static_cast<int>(a1.x), p);
                    p = sdot4_i32(d5, static_cast<int>(a1.y), p);
                    p = sdot4_i32(d6, static_cast<int>(a1.z), p);
                    p = sdot4_i32(d7, static_cast<int>(a1.w), p);
                    acc[m] = fmaf(static_cast<float>(p), ws * sXs[m * nb32 + blk], acc[m]);
                }
            }
        }
    }

    float4 sw4 = make_float4(0, 0, 0, 0);
    if constexpr (FUSE_POST) {
        if (sl == 0) sw4 = *reinterpret_cast<const float4*>(sconv_w + static_cast<size_t>(row) * 4);
    }

#pragma unroll
    for (int m = 0; m < MC; ++m) {
        float s = acc[m];
        s += __shfl_xor(s, 4, 32);
        s += __shfl_xor(s, 2, 32);
        s += __shfl_xor(s, 1, 32);
        if (sl == 0 && m < mrows) {
            const int gm = m0 + m;
            const float x0 = fmaf(wpin, sXp[m], s);
            if constexpr (FUSE_POST) {
                const int slot = slot_ids[gm];
                uint16_t* h = hist_visit + static_cast<size_t>(slot) * 3 * N + row;
                const uint16_t b0 = h[0], b1 = h[N], b2 = h[2 * N];
                const float y = (x0 + sw4.x * bf16_to_f32(b0) + sw4.y * bf16_to_f32(b1) + sw4.z * bf16_to_f32(b2) + sw4.w * x0) * 0.44721359549995793f;
                h[0] = b1;
                h[N] = b2;
                h[2 * N] = strata::inkling2::hip::f32_to_bf16(x0);
                const size_t idx = static_cast<size_t>(gm) * N + row;
                if (bsave_out != nullptr) {
                    bsave_out[idx] = cur_inout[idx];
                    cur_inout[idx] = y;
                } else {
                    cur_inout[idx] += y;
                }
            } else {
                oproj_out[static_cast<size_t>(gm) * N + row] = x0;
            }
        }
    }
#else
    (void)W_lo; (void)W_hi; (void)W_sc; (void)W_pin; (void)X_q8; (void)X_sc; (void)X_pin;
    (void)oproj_out; (void)sconv_w; (void)slot_ids; (void)hist_visit; (void)cur_inout; (void)bsave_out;
    (void)M; (void)N; (void)K;
#endif
}

// Single-GPU-Wave 288-CTA Block=64 (<8, 8> super-tiled) Q6_g32 WO Skinny GEMV (N=2304 -> 288 <= 512 WGs = 1.000 wave, 12 exact iters!):
// Grid: ((N + 7) / 8, n_mchunks), Block: 64
template <int MC, bool FUSE_POST, int MAX_K = 3072, bool NT_LOAD = false>
__global__ void __launch_bounds__(64, (MC * MAX_K <= 6144) ? 8 : 4) k_r9700_q6pin_gemv_wo_8x8(
    const uint8_t* __restrict__ W_lo,
    const uint8_t* __restrict__ W_hi,
    const half_t* __restrict__ W_sc,
    const float* __restrict__ W_pin,
    const int8_t* __restrict__ X_q8,
    const float* __restrict__ X_sc,
    const float* __restrict__ X_pin,
    float* __restrict__ oproj_out,
    const float* __restrict__ sconv_w,
    const int32_t* __restrict__ slot_ids,
    uint16_t* __restrict__ hist_visit,
    float* __restrict__ cur_inout,
    float* __restrict__ bsave_out,
    int M, int N, int K) {
#if INK_R9700_DEV
    __shared__ alignas(16) int8_t sXq[MC * MAX_K];
    __shared__ float sXs[MC * (MAX_K >> 5)];
    __shared__ float sXp[MC];

    const int tid = threadIdx.x;
    const int sub8 = tid >> 3;   // 0..7
    const int sl = tid & 7;      // 0..7
    const int m0 = blockIdx.y * MC;
    const int mrows = min(MC, M - m0);
    if (mrows <= 0) return;

    const int nb32 = K >> 5;
    {
        const uint4* src = reinterpret_cast<const uint4*>(X_q8 + static_cast<size_t>(m0) * K);
        uint4* dst = reinterpret_cast<uint4*>(sXq);
        const int n16 = (mrows * K) >> 4;
        for (int i = tid; i < n16; i += 64) dst[i] = src[i];
        for (int i = tid; i < mrows * nb32; i += 64) sXs[i] = X_sc[static_cast<size_t>(m0) * nb32 + i] * 0.25f;
        if (tid < mrows) sXp[tid] = X_pin[m0 + tid];
    }
    __syncthreads();

    const int row = blockIdx.x * 8 + sub8;
    if (row >= N) return;

    const int n_kstep8 = (nb32 + 7) >> 3;
    const size_t tile_base = static_cast<size_t>(blockIdx.x) * n_kstep8 * 64u;
    const uint4* wp16 = reinterpret_cast<const uint4*>(W_lo) + tile_base;
    const uint2* wh8  = reinterpret_cast<const uint2*>(W_hi) + tile_base;
    const half_t* wsc = W_sc + tile_base;
    const float wpin = W_pin[row];

    float acc[MC];
#pragma unroll
    for (int m = 0; m < MC; ++m) acc[m] = 0.0f;

    if (K == 3072 && !NT_LOAD) {
#pragma unroll 4
        for (int ks = 0; ks < 12; ++ks) {
            const int blk = (ks << 3) | sl;
            const size_t idx = static_cast<size_t>(ks) * 64u + static_cast<size_t>(tid);
            const uint4 w  = wp16[idx];
            const uint2 wh = wh8[idx];
            const float ws = static_cast<float>(wsc[idx]);
            const int d0 = static_cast<int>(((w.x << 4) & 0xF0F0F0F0u) | ((wh.x << 2) & 0x0C0C0C0Cu));
            const int d1 = static_cast<int>(((w.y << 4) & 0xF0F0F0F0u) | ( wh.x       & 0x0C0C0C0Cu));
            const int d2 = static_cast<int>(((w.z << 4) & 0xF0F0F0F0u) | ((wh.y << 2) & 0x0C0C0C0Cu));
            const int d3 = static_cast<int>(((w.w << 4) & 0xF0F0F0F0u) | ( wh.y       & 0x0C0C0C0Cu));
            const int d4 = static_cast<int>(( w.x       & 0xF0F0F0F0u) | ((wh.x >> 2) & 0x0C0C0C0Cu));
            const int d5 = static_cast<int>(( w.y       & 0xF0F0F0F0u) | ((wh.x >> 4) & 0x0C0C0C0Cu));
            const int d6 = static_cast<int>(( w.z       & 0xF0F0F0F0u) | ((wh.y >> 2) & 0x0C0C0C0Cu));
            const int d7 = static_cast<int>(( w.w       & 0xF0F0F0F0u) | ((wh.y >> 4) & 0x0C0C0C0Cu));
#pragma unroll
            for (int m = 0; m < MC; ++m) {
                if (m < mrows) {
                    const uint4 a0 = *reinterpret_cast<const uint4*>(sXq + m * 3072 + (blk << 5));
                    const uint4 a1 = *reinterpret_cast<const uint4*>(sXq + m * 3072 + (blk << 5) + 16);
                    int p = sdot4_i32(d0, static_cast<int>(a0.x), 0);
                    p = sdot4_i32(d1, static_cast<int>(a0.y), p);
                    p = sdot4_i32(d2, static_cast<int>(a0.z), p);
                    p = sdot4_i32(d3, static_cast<int>(a0.w), p);
                    p = sdot4_i32(d4, static_cast<int>(a1.x), p);
                    p = sdot4_i32(d5, static_cast<int>(a1.y), p);
                    p = sdot4_i32(d6, static_cast<int>(a1.z), p);
                    p = sdot4_i32(d7, static_cast<int>(a1.w), p);
                    acc[m] = fmaf(static_cast<float>(p), ws * sXs[m * 96 + blk], acc[m]);
                }
            }
        }
    } else {
        for (int ks = 0; ks < n_kstep8; ++ks) {
            const int blk = (ks << 3) | sl;
            if (blk < nb32) {
                const size_t idx = static_cast<size_t>(ks) * 64u + static_cast<size_t>(tid);
                const uint4 w  = NT_LOAD ? load_u128_nt(wp16 + idx) : wp16[idx];
                const uint2 wh = NT_LOAD ? load_u64_nt(wh8 + idx)   : wh8[idx];
                const float ws = static_cast<float>(wsc[idx]);
                const int d0 = static_cast<int>(((w.x << 4) & 0xF0F0F0F0u) | ((wh.x << 2) & 0x0C0C0C0Cu));
                const int d1 = static_cast<int>(((w.y << 4) & 0xF0F0F0F0u) | ( wh.x       & 0x0C0C0C0Cu));
                const int d2 = static_cast<int>(((w.z << 4) & 0xF0F0F0F0u) | ((wh.y << 2) & 0x0C0C0C0Cu));
                const int d3 = static_cast<int>(((w.w << 4) & 0xF0F0F0F0u) | ( wh.y       & 0x0C0C0C0Cu));
                const int d4 = static_cast<int>(( w.x       & 0xF0F0F0F0u) | ((wh.x >> 2) & 0x0C0C0C0Cu));
                const int d5 = static_cast<int>(( w.y       & 0xF0F0F0F0u) | ((wh.x >> 4) & 0x0C0C0C0Cu));
                const int d6 = static_cast<int>(( w.z       & 0xF0F0F0F0u) | ((wh.y >> 2) & 0x0C0C0C0Cu));
                const int d7 = static_cast<int>(( w.w       & 0xF0F0F0F0u) | ((wh.y >> 4) & 0x0C0C0C0Cu));
#pragma unroll
                for (int m = 0; m < MC; ++m) {
                    if (m < mrows) {
                        const uint4 a0 = *reinterpret_cast<const uint4*>(sXq + m * K + (blk << 5));
                        const uint4 a1 = *reinterpret_cast<const uint4*>(sXq + m * K + (blk << 5) + 16);
                        int p = sdot4_i32(d0, static_cast<int>(a0.x), 0);
                        p = sdot4_i32(d1, static_cast<int>(a0.y), p);
                        p = sdot4_i32(d2, static_cast<int>(a0.z), p);
                        p = sdot4_i32(d3, static_cast<int>(a0.w), p);
                        p = sdot4_i32(d4, static_cast<int>(a1.x), p);
                        p = sdot4_i32(d5, static_cast<int>(a1.y), p);
                        p = sdot4_i32(d6, static_cast<int>(a1.z), p);
                        p = sdot4_i32(d7, static_cast<int>(a1.w), p);
                        acc[m] = fmaf(static_cast<float>(p), ws * sXs[m * nb32 + blk], acc[m]);
                    }
                }
            }
        }
    }

    float4 sw4 = make_float4(0, 0, 0, 0);
    if constexpr (FUSE_POST) {
        if (sl == 0) sw4 = *reinterpret_cast<const float4*>(sconv_w + static_cast<size_t>(row) * 4);
    }

#pragma unroll
    for (int m = 0; m < MC; ++m) {
        float s = acc[m];
        s += __shfl_xor(s, 4, 32);
        s += __shfl_xor(s, 2, 32);
        s += __shfl_xor(s, 1, 32);
        if (sl == 0 && m < mrows) {
            const int gm = m0 + m;
            const float x0 = fmaf(wpin, sXp[m], s);
            if constexpr (FUSE_POST) {
                const int slot = slot_ids[gm];
                uint16_t* h = hist_visit + static_cast<size_t>(slot) * 3 * N + row;
                const uint16_t b0 = h[0], b1 = h[N], b2 = h[2 * N];
                const float y = (x0 + sw4.x * bf16_to_f32(b0) + sw4.y * bf16_to_f32(b1) + sw4.z * bf16_to_f32(b2) + sw4.w * x0) * 0.44721359549995793f;
                h[0] = b1;
                h[N] = b2;
                h[2 * N] = strata::inkling2::hip::f32_to_bf16(x0);
                const size_t idx = static_cast<size_t>(gm) * N + row;
                if (bsave_out != nullptr) {
                    bsave_out[idx] = cur_inout[idx];
                    cur_inout[idx] = y;
                } else {
                    cur_inout[idx] += y;
                }
            } else {
                oproj_out[static_cast<size_t>(gm) * N + row] = x0;
            }
        }
    }
#else
    (void)W_lo; (void)W_hi; (void)W_sc; (void)W_pin; (void)X_q8; (void)X_sc; (void)X_pin;
    (void)oproj_out; (void)sconv_w; (void)slot_ids; (void)hist_visit; (void)cur_inout; (void)bsave_out;
    (void)M; (void)N; (void)K;
#endif
}

// Full-Occupancy 576-CTA Block=64 (<4, 16> super-tiled) Q6_g32 WO Skinny GEMV (4 rows/CTA x 16 lanes/row -> 1,152 waves = 32 waves/WGP, 6 exact iters!):
// Grid: ((N + 3) / 4, n_mchunks), Block: 64
template <int MC, bool FUSE_POST, int MAX_K = 3072, bool NT_LOAD = false>
__global__ void __launch_bounds__(64, (MC * MAX_K <= 12288) ? 8 : 4) k_r9700_q6pin_gemv_wo_4x16(
    const uint8_t* __restrict__ W_lo,
    const uint8_t* __restrict__ W_hi,
    const half_t* __restrict__ W_sc,
    const float* __restrict__ W_pin,
    const int8_t* __restrict__ X_q8,
    const float* __restrict__ X_sc,
    const float* __restrict__ X_pin,
    float* __restrict__ oproj_out,
    const float* __restrict__ sconv_w,
    const int32_t* __restrict__ slot_ids,
    uint16_t* __restrict__ hist_visit,
    float* __restrict__ cur_inout,
    float* __restrict__ bsave_out,
    int M, int N, int K) {
#if INK_R9700_DEV
    __shared__ alignas(16) int8_t sXq[MC * MAX_K];
    __shared__ float sXs[MC * (MAX_K >> 5)];
    __shared__ float sXp[MC];

    const int tid = threadIdx.x;
    const int sub4 = tid >> 4;   // 0..3
    const int sl = tid & 15;     // 0..15
    const int m0 = blockIdx.y * MC;
    const int mrows = min(MC, M - m0);
    if (mrows <= 0) return;

    const int nb32 = K >> 5;
    {
        const uint4* src = reinterpret_cast<const uint4*>(X_q8 + static_cast<size_t>(m0) * K);
        uint4* dst = reinterpret_cast<uint4*>(sXq);
        const int n16 = (mrows * K) >> 4;
        for (int i = tid; i < n16; i += 64) dst[i] = src[i];
        for (int i = tid; i < mrows * nb32; i += 64) sXs[i] = X_sc[static_cast<size_t>(m0) * nb32 + i] * 0.25f;
        if (tid < mrows) sXp[tid] = X_pin[m0 + tid];
    }
    __syncthreads();

    const int row = blockIdx.x * 4 + sub4;
    if (row >= N) return;

    const int n_kstep16 = (nb32 + 15) >> 4;
    const size_t tile_base = static_cast<size_t>(blockIdx.x) * n_kstep16 * 64u;
    const uint4* wp16 = reinterpret_cast<const uint4*>(W_lo) + tile_base;
    const uint2* wh8  = reinterpret_cast<const uint2*>(W_hi) + tile_base;
    const half_t* wsc = W_sc + tile_base;
    const float wpin = W_pin[row];

    float acc[MC];
#pragma unroll
    for (int m = 0; m < MC; ++m) acc[m] = 0.0f;

    if (K == 3072 && !NT_LOAD) {
#pragma unroll 3
        for (int ks = 0; ks < 6; ++ks) {
            const int blk = (ks << 4) | sl;
            const size_t idx = static_cast<size_t>(ks) * 64u + static_cast<size_t>(tid);
            const uint4 w  = wp16[idx];
            const uint2 wh = wh8[idx];
            const float ws = static_cast<float>(wsc[idx]);
            const int d0 = static_cast<int>(((w.x << 4) & 0xF0F0F0F0u) | ((wh.x << 2) & 0x0C0C0C0Cu));
            const int d1 = static_cast<int>(((w.y << 4) & 0xF0F0F0F0u) | ( wh.x       & 0x0C0C0C0Cu));
            const int d2 = static_cast<int>(((w.z << 4) & 0xF0F0F0F0u) | ((wh.y << 2) & 0x0C0C0C0Cu));
            const int d3 = static_cast<int>(((w.w << 4) & 0xF0F0F0F0u) | ( wh.y       & 0x0C0C0C0Cu));
            const int d4 = static_cast<int>(( w.x       & 0xF0F0F0F0u) | ((wh.x >> 2) & 0x0C0C0C0Cu));
            const int d5 = static_cast<int>(( w.y       & 0xF0F0F0F0u) | ((wh.x >> 4) & 0x0C0C0C0Cu));
            const int d6 = static_cast<int>(( w.z       & 0xF0F0F0F0u) | ((wh.y >> 2) & 0x0C0C0C0Cu));
            const int d7 = static_cast<int>(( w.w       & 0xF0F0F0F0u) | ((wh.y >> 4) & 0x0C0C0C0Cu));
#pragma unroll
            for (int m = 0; m < MC; ++m) {
                if (m < mrows) {
                    const uint4 a0 = *reinterpret_cast<const uint4*>(sXq + m * 3072 + (blk << 5));
                    const uint4 a1 = *reinterpret_cast<const uint4*>(sXq + m * 3072 + (blk << 5) + 16);
                    int p = sdot4_i32(d0, static_cast<int>(a0.x), 0);
                    p = sdot4_i32(d1, static_cast<int>(a0.y), p);
                    p = sdot4_i32(d2, static_cast<int>(a0.z), p);
                    p = sdot4_i32(d3, static_cast<int>(a0.w), p);
                    p = sdot4_i32(d4, static_cast<int>(a1.x), p);
                    p = sdot4_i32(d5, static_cast<int>(a1.y), p);
                    p = sdot4_i32(d6, static_cast<int>(a1.z), p);
                    p = sdot4_i32(d7, static_cast<int>(a1.w), p);
                    acc[m] = fmaf(static_cast<float>(p), ws * sXs[m * 96 + blk], acc[m]);
                }
            }
        }
    } else {
        for (int ks = 0; ks < n_kstep16; ++ks) {
            const int blk = (ks << 4) | sl;
            if (blk < nb32) {
                const size_t idx = static_cast<size_t>(ks) * 64u + static_cast<size_t>(tid);
                const uint4 w  = NT_LOAD ? load_u128_nt(wp16 + idx) : wp16[idx];
                const uint2 wh = NT_LOAD ? load_u64_nt(wh8 + idx)   : wh8[idx];
                const float ws = static_cast<float>(wsc[idx]);
                const int d0 = static_cast<int>(((w.x << 4) & 0xF0F0F0F0u) | ((wh.x << 2) & 0x0C0C0C0Cu));
                const int d1 = static_cast<int>(((w.y << 4) & 0xF0F0F0F0u) | ( wh.x       & 0x0C0C0C0Cu));
                const int d2 = static_cast<int>(((w.z << 4) & 0xF0F0F0F0u) | ((wh.y << 2) & 0x0C0C0C0Cu));
                const int d3 = static_cast<int>(((w.w << 4) & 0xF0F0F0F0u) | ( wh.y       & 0x0C0C0C0Cu));
                const int d4 = static_cast<int>(( w.x       & 0xF0F0F0F0u) | ((wh.x >> 2) & 0x0C0C0C0Cu));
                const int d5 = static_cast<int>(( w.y       & 0xF0F0F0F0u) | ((wh.x >> 4) & 0x0C0C0C0Cu));
                const int d6 = static_cast<int>(( w.z       & 0xF0F0F0F0u) | ((wh.y >> 2) & 0x0C0C0C0Cu));
                const int d7 = static_cast<int>(( w.w       & 0xF0F0F0F0u) | ((wh.y >> 4) & 0x0C0C0C0Cu));
#pragma unroll
                for (int m = 0; m < MC; ++m) {
                    if (m < mrows) {
                        const uint4 a0 = *reinterpret_cast<const uint4*>(sXq + m * K + (blk << 5));
                        const uint4 a1 = *reinterpret_cast<const uint4*>(sXq + m * K + (blk << 5) + 16);
                        int p = sdot4_i32(d0, static_cast<int>(a0.x), 0);
                        p = sdot4_i32(d1, static_cast<int>(a0.y), p);
                        p = sdot4_i32(d2, static_cast<int>(a0.z), p);
                        p = sdot4_i32(d3, static_cast<int>(a0.w), p);
                        p = sdot4_i32(d4, static_cast<int>(a1.x), p);
                        p = sdot4_i32(d5, static_cast<int>(a1.y), p);
                        p = sdot4_i32(d6, static_cast<int>(a1.z), p);
                        p = sdot4_i32(d7, static_cast<int>(a1.w), p);
                        acc[m] = fmaf(static_cast<float>(p), ws * sXs[m * nb32 + blk], acc[m]);
                    }
                }
            }
        }
    }

    float4 sw4 = make_float4(0, 0, 0, 0);
    if constexpr (FUSE_POST) {
        if (sl == 0) sw4 = *reinterpret_cast<const float4*>(sconv_w + static_cast<size_t>(row) * 4);
    }

#pragma unroll
    for (int m = 0; m < MC; ++m) {
        float s = acc[m];
        s += __shfl_xor(s, 8, 32);
        s += __shfl_xor(s, 4, 32);
        s += __shfl_xor(s, 2, 32);
        s += __shfl_xor(s, 1, 32);
        if (sl == 0 && m < mrows) {
            const int gm = m0 + m;
            const float x0 = fmaf(wpin, sXp[m], s);
            if constexpr (FUSE_POST) {
                const int slot = slot_ids[gm];
                uint16_t* h = hist_visit + static_cast<size_t>(slot) * 3 * N + row;
                const uint16_t b0 = h[0], b1 = h[N], b2 = h[2 * N];
                const float y = (x0 + sw4.x * bf16_to_f32(b0) + sw4.y * bf16_to_f32(b1) + sw4.z * bf16_to_f32(b2) + sw4.w * x0) * 0.44721359549995793f;
                h[0] = b1;
                h[N] = b2;
                h[2 * N] = strata::inkling2::hip::f32_to_bf16(x0);
                const size_t idx = static_cast<size_t>(gm) * N + row;
                if (bsave_out != nullptr) {
                    bsave_out[idx] = cur_inout[idx];
                    cur_inout[idx] = y;
                } else {
                    cur_inout[idx] += y;
                }
            } else {
                oproj_out[static_cast<size_t>(gm) * N + row] = x0;
            }
        }
    }
#else
    (void)W_lo; (void)W_hi; (void)W_sc; (void)W_pin; (void)X_q8; (void)X_sc; (void)X_pin;
    (void)oproj_out; (void)sconv_w; (void)slot_ids; (void)hist_visit; (void)cur_inout; (void)bsave_out;
    (void)M; (void)N; (void)K;
#endif
}

// 1.000-GPU-Wave 256-CTA Block=128 Q8_g32 WO Skinny GEMV (N==2304, K==3072: 9 rows/CTA x 256 CTAs = 1,024 waves = 1.000 wave, 0 tail!):
//   Eliminates the 576 > 512 WG-ceiling 2nd-wave stall of 4-row/CTA Block=64 WO across all 48 visits!
// Grid: (256, n_mchunks), Block: 128
template <int MC, bool FUSE_POST>
__global__ void __launch_bounds__(128, (MC <= 4) ? 4 : 2) k_r9700_q8pin_gemv_wo_256cta(
    const int8_t* __restrict__ W_q8,
    const half_t* __restrict__ W_sc,
    const float* __restrict__ W_pin,
    const int8_t* __restrict__ X_q8,
    const float* __restrict__ X_sc,
    const float* __restrict__ X_pin,
    float* __restrict__ oproj_out,
    const float* __restrict__ sconv_w,
    const int32_t* __restrict__ slot_ids,
    uint16_t* __restrict__ hist_visit,
    float* __restrict__ cur_inout,
    float* __restrict__ bsave_out,
    int M, int N, int K) {
#if INK_R9700_DEV
    __shared__ alignas(16) int8_t sXq[MC * 3072];
    __shared__ float sXs[MC * 96];
    __shared__ float sXp[MC];
    __shared__ float s_out[MC][9];
    __shared__ float s_tail[MC][4];

    const int tid = threadIdx.x;    // 0..127
    const int wave = tid >> 5;      // 0..3
    const int lane = tid & 31;
    const int sub8 = tid >> 4;      // 0..7
    const int sl = tid & 15;        // 0..15
    const int m0 = blockIdx.y * MC;
    const int mrows = min(MC, M - m0);
    if (mrows <= 0) return;

    {
        const uint4* src = reinterpret_cast<const uint4*>(X_q8 + static_cast<size_t>(m0) * 3072u);
        uint4* dst = reinterpret_cast<uint4*>(sXq);
        const int n16 = (mrows * 3072) >> 4;
        for (int i = tid; i < n16; i += 128) dst[i] = src[i];
        for (int i = tid; i < mrows * 96; i += 128) sXs[i] = X_sc[static_cast<size_t>(m0) * 96u + i];
        if (tid < mrows) sXp[tid] = X_pin[m0 + tid];
    }
    __syncthreads();

    const int cta_r0 = blockIdx.x * 9;
    // Pass 1: rows 0..7 (8 half-warps x 16 lanes = 256B coalesced reads, 12 exact iterations!)
    {
        const int row = cta_r0 + sub8;
        const uint4* w16 = reinterpret_cast<const uint4*>(W_q8 + static_cast<size_t>(row) * 3072u);
        const half_t* wsc = W_sc + static_cast<size_t>(row) * 96u;
        const float wpin = W_pin[row];
        float acc[MC];
#pragma unroll
        for (int m = 0; m < MC; ++m) acc[m] = 0.0f;
#pragma unroll 4
        for (int it = 0; it < 12; ++it) {
            const int c = sl + (it << 4);
            const uint4 w = w16[c];
            const int b = c >> 1;
            const float ws = static_cast<float>(wsc[b]);
#pragma unroll
            for (int m = 0; m < MC; ++m) {
                if (m < mrows) {
                    const uint4 a = *reinterpret_cast<const uint4*>(sXq + m * 3072 + (c << 4));
                    int p = sdot4_i32(static_cast<int>(w.x), static_cast<int>(a.x), 0);
                    p = sdot4_i32(static_cast<int>(w.y), static_cast<int>(a.y), p);
                    p = sdot4_i32(static_cast<int>(w.z), static_cast<int>(a.z), p);
                    p = sdot4_i32(static_cast<int>(w.w), static_cast<int>(a.w), p);
                    acc[m] = fmaf(static_cast<float>(p), ws * sXs[m * 96 + b], acc[m]);
                }
            }
        }
#pragma unroll
        for (int m = 0; m < MC; ++m) {
            float s = acc[m];
            s += __shfl_xor(s, 8, 32);
            s += __shfl_xor(s, 4, 32);
            s += __shfl_xor(s, 2, 32);
            s += __shfl_xor(s, 1, 32);
            if (sl == 0 && m < mrows) s_out[m][sub8] = fmaf(wpin, sXp[m], s);
        }
    }

    // Pass 2: row 8 (192 uint4s = 3,072 contiguous bytes across all 128 threads in 2 coalesced loads!)
    {
        const int row8 = cta_r0 + 8;
        const uint4* w16 = reinterpret_cast<const uint4*>(W_q8 + static_cast<size_t>(row8) * 3072u);
        const half_t* wsc = W_sc + static_cast<size_t>(row8) * 96u;
        float acc8[MC];
#pragma unroll
        for (int m = 0; m < MC; ++m) acc8[m] = 0.0f;
        {
            const int c = tid;
            const uint4 w = w16[c];
            const int b = c >> 1;
            const float ws = static_cast<float>(wsc[b]);
#pragma unroll
            for (int m = 0; m < MC; ++m) {
                if (m < mrows) {
                    const uint4 a = *reinterpret_cast<const uint4*>(sXq + m * 3072 + (c << 4));
                    int p = sdot4_i32(static_cast<int>(w.x), static_cast<int>(a.x), 0);
                    p = sdot4_i32(static_cast<int>(w.y), static_cast<int>(a.y), p);
                    p = sdot4_i32(static_cast<int>(w.z), static_cast<int>(a.z), p);
                    p = sdot4_i32(static_cast<int>(w.w), static_cast<int>(a.w), p);
                    acc8[m] = fmaf(static_cast<float>(p), ws * sXs[m * 96 + b], acc8[m]);
                }
            }
        }
        if (tid < 64) {
            const int c = 128 + tid;
            const uint4 w = w16[c];
            const int b = c >> 1;
            const float ws = static_cast<float>(wsc[b]);
#pragma unroll
            for (int m = 0; m < MC; ++m) {
                if (m < mrows) {
                    const uint4 a = *reinterpret_cast<const uint4*>(sXq + m * 3072 + (c << 4));
                    int p = sdot4_i32(static_cast<int>(w.x), static_cast<int>(a.x), 0);
                    p = sdot4_i32(static_cast<int>(w.y), static_cast<int>(a.y), p);
                    p = sdot4_i32(static_cast<int>(w.z), static_cast<int>(a.z), p);
                    p = sdot4_i32(static_cast<int>(w.w), static_cast<int>(a.w), p);
                    acc8[m] = fmaf(static_cast<float>(p), ws * sXs[m * 96 + b], acc8[m]);
                }
            }
        }
#pragma unroll
        for (int m = 0; m < MC; ++m) {
            const float ws32 = wave32_sum(acc8[m]);
            if (lane == 0 && m < mrows) s_tail[m][wave] = ws32;
        }
        __syncthreads();
        if (tid == 0) {
            const float wpin8 = W_pin[row8];
#pragma unroll
            for (int m = 0; m < MC; ++m) {
                if (m < mrows) {
                    const float s = s_tail[m][0] + s_tail[m][1] + s_tail[m][2] + s_tail[m][3];
                    s_out[m][8] = fmaf(wpin8, sXp[m], s);
                }
            }
        }
        __syncthreads();
    }

    if (tid < 9) {
        const int row = cta_r0 + tid;
        float4 sw4 = make_float4(0, 0, 0, 0);
        if constexpr (FUSE_POST) {
            sw4 = *reinterpret_cast<const float4*>(sconv_w + static_cast<size_t>(row) * 4u);
        }
#pragma unroll
        for (int m = 0; m < MC; ++m) {
            if (m < mrows) {
                const int gm = m0 + m;
                const float x0 = s_out[m][tid];
                if constexpr (FUSE_POST) {
                    const int slot = slot_ids[gm];
                    uint16_t* h = hist_visit + static_cast<size_t>(slot) * 3u * N + row;
                    const uint16_t b0 = h[0], b1 = h[N], b2 = h[2 * N];
                    const float y = (x0 + sw4.x * bf16_to_f32(b0) + sw4.y * bf16_to_f32(b1) + sw4.z * bf16_to_f32(b2) + sw4.w * x0) * 0.44721359549995793f;
                    h[0] = b1;
                    h[N] = b2;
                    h[2 * N] = strata::inkling2::hip::f32_to_bf16(x0);
                    const size_t idx = static_cast<size_t>(gm) * N + row;
                    if (bsave_out != nullptr) {
                        bsave_out[idx] = cur_inout[idx];
                        cur_inout[idx] = y;
                    } else {
                        cur_inout[idx] += y;
                    }
                } else {
                    oproj_out[static_cast<size_t>(gm) * N + row] = x0;
                }
            }
        }
    }
#else
    (void)W_q8; (void)W_sc; (void)W_pin; (void)X_q8; (void)X_sc; (void)X_pin;
    (void)oproj_out; (void)sconv_w; (void)slot_ids; (void)hist_visit; (void)cur_inout; (void)bsave_out;
    (void)M; (void)N; (void)K;
#endif
}

// Single-GPU-Wave 288-CTA Block=64 Q8_g32 WO Skinny GEMV (8 rows/CTA x 8 lanes/row -> 288 <= 512 WGs = 1.000 wave, 24 exact iters!):
// Grid: ((N + 7) / 8, n_mchunks), Block: 64
template <int MC, bool FUSE_POST, int MAX_K = 3072, bool NT_LOAD = false>
__global__ void __launch_bounds__(64, (MC * MAX_K <= 6144) ? 8 : 4) k_r9700_q8pin_gemv_wo_8x8(
    const int8_t* __restrict__ W_q8,
    const half_t* __restrict__ W_sc,
    const float* __restrict__ W_pin,
    const int8_t* __restrict__ X_q8,
    const float* __restrict__ X_sc,
    const float* __restrict__ X_pin,
    float* __restrict__ oproj_out,
    const float* __restrict__ sconv_w,
    const int32_t* __restrict__ slot_ids,
    uint16_t* __restrict__ hist_visit,
    float* __restrict__ cur_inout,
    float* __restrict__ bsave_out,
    int M, int N, int K) {
#if INK_R9700_DEV
    __shared__ alignas(16) int8_t sXq[MC * MAX_K];
    __shared__ float sXs[MC * (MAX_K >> 5)];
    __shared__ float sXp[MC];

    const int tid = threadIdx.x;
    const int sub8 = tid >> 3;   // 0..7
    const int sl = tid & 7;      // 0..7
    const int m0 = blockIdx.y * MC;
    const int mrows = min(MC, M - m0);
    if (mrows <= 0) return;

    const int nb32 = K >> 5;
    {
        const uint4* src = reinterpret_cast<const uint4*>(X_q8 + static_cast<size_t>(m0) * K);
        uint4* dst = reinterpret_cast<uint4*>(sXq);
        const int n16 = (mrows * K) >> 4;
        for (int i = tid; i < n16; i += 64) dst[i] = src[i];
        for (int i = tid; i < mrows * nb32; i += 64) sXs[i] = X_sc[static_cast<size_t>(m0) * nb32 + i];
        if (tid < mrows) sXp[tid] = X_pin[m0 + tid];
    }
    __syncthreads();

    const int row = blockIdx.x * 8 + sub8;
    if (row >= N) return;

    const uint4* w16 = reinterpret_cast<const uint4*>(W_q8 + static_cast<size_t>(row) * K);
    const half_t* wsc = W_sc + static_cast<size_t>(row) * nb32;
    const float wpin = W_pin[row];

    float acc[MC];
#pragma unroll
    for (int m = 0; m < MC; ++m) acc[m] = 0.0f;

    const int nc16 = K >> 4;
    if (K == 3072 && !NT_LOAD) {
#pragma unroll 4
        for (int it = 0; it < 24; ++it) {
            const int c = sl + it * 8;
            const uint4 w = w16[c];
            const int b = c >> 1;
            const float ws = static_cast<float>(wsc[b]);
#pragma unroll
            for (int m = 0; m < MC; ++m) {
                if (m < mrows) {
                    const uint4 a = *reinterpret_cast<const uint4*>(sXq + m * 3072 + (c << 4));
                    int p = sdot4_i32(static_cast<int>(w.x), static_cast<int>(a.x), 0);
                    p = sdot4_i32(static_cast<int>(w.y), static_cast<int>(a.y), p);
                    p = sdot4_i32(static_cast<int>(w.z), static_cast<int>(a.z), p);
                    p = sdot4_i32(static_cast<int>(w.w), static_cast<int>(a.w), p);
                    acc[m] = fmaf(static_cast<float>(p), ws * sXs[m * 96 + b], acc[m]);
                }
            }
        }
    } else {
        for (int c = sl; c < nc16; c += 8) {
            const uint4 w = NT_LOAD ? load_u128_nt(w16 + c) : w16[c];
            const int b = c >> 1;
            const float ws = static_cast<float>(wsc[b]);
#pragma unroll
            for (int m = 0; m < MC; ++m) {
                if (m < mrows) {
                    const uint4 a = *reinterpret_cast<const uint4*>(sXq + m * K + (c << 4));
                    int p = sdot4_i32(static_cast<int>(w.x), static_cast<int>(a.x), 0);
                    p = sdot4_i32(static_cast<int>(w.y), static_cast<int>(a.y), p);
                    p = sdot4_i32(static_cast<int>(w.z), static_cast<int>(a.z), p);
                    p = sdot4_i32(static_cast<int>(w.w), static_cast<int>(a.w), p);
                    acc[m] = fmaf(static_cast<float>(p), ws * sXs[m * nb32 + b], acc[m]);
                }
            }
        }
    }

    float4 sw4 = make_float4(0, 0, 0, 0);
    if constexpr (FUSE_POST) {
        if (sl == 0) sw4 = *reinterpret_cast<const float4*>(sconv_w + static_cast<size_t>(row) * 4);
    }

#pragma unroll
    for (int m = 0; m < MC; ++m) {
        float s = acc[m];
        s += __shfl_xor(s, 4, 32);
        s += __shfl_xor(s, 2, 32);
        s += __shfl_xor(s, 1, 32);
        if (sl == 0 && m < mrows) {
            const int gm = m0 + m;
            const float x0 = fmaf(wpin, sXp[m], s);
            if constexpr (FUSE_POST) {
                const int slot = slot_ids[gm];
                uint16_t* h = hist_visit + static_cast<size_t>(slot) * 3 * N + row;
                const uint16_t b0 = h[0], b1 = h[N], b2 = h[2 * N];
                const float y = (x0 + sw4.x * bf16_to_f32(b0) + sw4.y * bf16_to_f32(b1) + sw4.z * bf16_to_f32(b2) + sw4.w * x0) * 0.44721359549995793f;
                h[0] = b1;
                h[N] = b2;
                h[2 * N] = strata::inkling2::hip::f32_to_bf16(x0);
                const size_t idx = static_cast<size_t>(gm) * N + row;
                if (bsave_out != nullptr) {
                    bsave_out[idx] = cur_inout[idx];
                    cur_inout[idx] = y;
                } else {
                    cur_inout[idx] += y;
                }
            } else {
                oproj_out[static_cast<size_t>(gm) * N + row] = x0;
            }
        }
    }
#else
    (void)W_q8; (void)W_sc; (void)W_pin; (void)X_q8; (void)X_sc; (void)X_pin;
    (void)oproj_out; (void)sconv_w; (void)slot_ids; (void)hist_visit; (void)cur_inout; (void)bsave_out;
    (void)M; (void)N; (void)K;
#endif
}

// Row-major Q6_g32 + Exact Col-P quantizer (enables 1.000-GPU-wave 18-row/CTA 128-CTA WO GEMV with 100% 256B coalescing!)
__global__ void __launch_bounds__(256) k_r9700_quant_bf16_to_q6_pin_rowmajor(
    const uint16_t* __restrict__ W_bf16,
    uint8_t* __restrict__ W_lo,
    uint8_t* __restrict__ W_hi,
    half_t* __restrict__ W_sc,
    float* __restrict__ W_pin,
    int N, int K, int pin_col) {
#if INK_R9700_DEV
    const int n = blockIdx.x;
    if (n >= N) return;
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int nb32 = K >> 5;
    const uint16_t* row = W_bf16 + static_cast<size_t>(n) * K;
    if (tid == 0) {
        W_pin[n] = (pin_col >= 0 && pin_col < K) ? bf16_to_f32(row[pin_col]) : 0.0f;
    }
    for (int b = wave; b < nb32; b += 8) {
        const int col = (b << 5) + lane;
        const float v = (col == pin_col) ? 0.0f : bf16_to_f32(row[col]);
        const float am = wave32_max(fabsf(v));
        const float sc0 = (am > 0.0f) ? (am * (1.0f / 31.0f)) : 0.0f;
        float best_sc = 0.0f;
        if (sc0 > 0.0f) {
            float best_err = 1e30f;
            constexpr float kClips[5] = {0.92f, 0.95f, 0.975f, 0.99f, 1.00f};
#pragma unroll
            for (int ci = 0; ci < 5; ++ci) {
                const float sc_c = static_cast<float>(static_cast<half_t>(sc0 * kClips[ci]));
                if (sc_c <= 0.0f) continue;
                const float inv_c = 1.0f / sc_c;
                int qc = __float2int_rn(v * inv_c);
                qc = qc < -31 ? -31 : (qc > 31 ? 31 : qc);
                const float df = v - static_cast<float>(qc) * sc_c;
                const float mse = wave32_sum(df * df);
                if (mse < best_err) { best_err = mse; best_sc = sc_c; }
            }
        }
        const float inv = (best_sc > 0.0f) ? (1.0f / best_sc) : 0.0f;
        int q = __float2int_rn(v * inv);
        q = q < -31 ? -31 : (q > 31 ? 31 : q);
        const uint32_t u6 = static_cast<uint32_t>(q) & 0x3Fu;
        const uint32_t hi4 = (u6 >> 2) & 0xFu;
        const uint32_t lo2 = u6 & 0x3u;
        const uint32_t hi4_top = __shfl_down(hi4, 16, 32);
        const size_t cell = static_cast<size_t>(n) * nb32 + static_cast<size_t>(b);
        if (lane < 16) {
            W_lo[cell * 16u + lane] = static_cast<uint8_t>(hi4 | (hi4_top << 4));
        }
        const uint32_t lo2_p4  = __shfl_down(lo2,  4, 32);
        const uint32_t lo2_p16 = __shfl_down(lo2, 16, 32);
        const uint32_t lo2_p20 = __shfl_down(lo2, 20, 32);
        const uint8_t packed_hi = static_cast<uint8_t>(lo2 | (lo2_p4 << 2) | (lo2_p16 << 4) | (lo2_p20 << 6));
        if (lane < 4) {
            W_hi[cell * 8u + lane] = packed_hi;
        } else if (lane >= 8 && lane < 12) {
            W_hi[cell * 8u + 4u + (lane - 8)] = packed_hi;
        }
        if (lane == 0) W_sc[cell] = static_cast<half_t>(best_sc);
    }
#else
    (void)W_bf16; (void)W_lo; (void)W_hi; (void)W_sc; (void)W_pin; (void)N; (void)K; (void)pin_col;
#endif
}

// 1.000-GPU-Wave 128-CTA 256-Thread Q6_g32 WO Skinny GEMV (18 rows/CTA = 128 CTAs across 32 WGPs x 4 WGs/WGP, ZERO 2nd wave, coalesced epilogue!):
// Grid: (128, n_mchunks) when N == 2304 && K == 3072, Block: 256
template <int MC, bool FUSE_POST, bool NT_LOAD = false>
__global__ void __launch_bounds__(256, 2) k_r9700_q6pin_gemv_wo_128cta(
    const uint8_t* __restrict__ W_lo,
    const uint8_t* __restrict__ W_hi,
    const half_t* __restrict__ W_sc,
    const float* __restrict__ W_pin,
    const int8_t* __restrict__ X_q8,
    const float* __restrict__ X_sc,
    const float* __restrict__ X_pin,
    float* __restrict__ oproj_out,
    const float* __restrict__ sconv_w,
    const int32_t* __restrict__ slot_ids,
    uint16_t* __restrict__ hist_visit,
    float* __restrict__ cur_inout,
    float* __restrict__ bsave_out,
    int M, int N, int K) {
#if INK_R9700_DEV
    __shared__ alignas(16) int8_t sXq[MC * 3072];
    __shared__ float sXs[MC * 96];
    __shared__ float sXp[MC];
    __shared__ float s_out[MC][18];
    __shared__ float s_tail[MC][6];

    const int tid = threadIdx.x;
    const int wave = tid >> 5;    // 0..7
    const int lane = tid & 31;
    const int sub16 = tid >> 4;   // 0..15
    const int sl = tid & 15;      // 0..15
    const int m0 = blockIdx.y * MC;
    const int mrows = min(MC, M - m0);
    if (mrows <= 0) return;

    constexpr int nb32 = 96;
    {
        const uint4* src = reinterpret_cast<const uint4*>(X_q8 + static_cast<size_t>(m0) * K);
        uint4* dst = reinterpret_cast<uint4*>(sXq);
        const int n16 = (mrows * K) >> 4;
        for (int i = tid; i < n16; i += 256) dst[i] = src[i];
        for (int i = tid; i < mrows * nb32; i += 256) sXs[i] = X_sc[static_cast<size_t>(m0) * nb32 + i] * 0.25f;
        if (tid < mrows) sXp[tid] = X_pin[m0 + tid];
    }
    __syncthreads();

    const int cta_r0 = blockIdx.x * 18;
    // Pass 1: rows 0..15 (16 half-warps x 16 lanes = 256B coalesced reads, 6 exact iterations!)
    {
        const int row = cta_r0 + sub16;
        if (row < N) {
            const size_t rbase = static_cast<size_t>(row) * nb32;
            const uint4* wp16 = reinterpret_cast<const uint4*>(W_lo) + rbase;
            const uint2* wh8  = reinterpret_cast<const uint2*>(W_hi) + rbase;
            const half_t* wsc = W_sc + rbase;
            const float wpin = W_pin[row];
            float acc[MC];
#pragma unroll
            for (int m = 0; m < MC; ++m) acc[m] = 0.0f;
#pragma unroll
            for (int ks = 0; ks < 6; ++ks) {
                const int blk = (ks << 4) | sl;
                const uint4 w  = NT_LOAD ? load_u128_nt(wp16 + blk) : wp16[blk];
                const uint2 wh = NT_LOAD ? load_u64_nt(wh8 + blk)   : wh8[blk];
                const float ws = static_cast<float>(wsc[blk]);
                const int d0 = static_cast<int>(((w.x << 4) & 0xF0F0F0F0u) | ((wh.x << 2) & 0x0C0C0C0Cu));
                const int d1 = static_cast<int>(((w.y << 4) & 0xF0F0F0F0u) | ( wh.x       & 0x0C0C0C0Cu));
                const int d2 = static_cast<int>(((w.z << 4) & 0xF0F0F0F0u) | ((wh.y << 2) & 0x0C0C0C0Cu));
                const int d3 = static_cast<int>(((w.w << 4) & 0xF0F0F0F0u) | ( wh.y       & 0x0C0C0C0Cu));
                const int d4 = static_cast<int>(( w.x       & 0xF0F0F0F0u) | ((wh.x >> 2) & 0x0C0C0C0Cu));
                const int d5 = static_cast<int>(( w.y       & 0xF0F0F0F0u) | ((wh.x >> 4) & 0x0C0C0C0Cu));
                const int d6 = static_cast<int>(( w.z       & 0xF0F0F0F0u) | ((wh.y >> 2) & 0x0C0C0C0Cu));
                const int d7 = static_cast<int>(( w.w       & 0xF0F0F0F0u) | ((wh.y >> 4) & 0x0C0C0C0Cu));
#pragma unroll
                for (int m = 0; m < MC; ++m) {
                    if (m < mrows) {
                        const uint4 a0 = *reinterpret_cast<const uint4*>(sXq + m * 3072 + (blk << 5));
                        const uint4 a1 = *reinterpret_cast<const uint4*>(sXq + m * 3072 + (blk << 5) + 16);
                        int p = sdot4_i32(d0, static_cast<int>(a0.x), 0);
                        p = sdot4_i32(d1, static_cast<int>(a0.y), p);
                        p = sdot4_i32(d2, static_cast<int>(a0.z), p);
                        p = sdot4_i32(d3, static_cast<int>(a0.w), p);
                        p = sdot4_i32(d4, static_cast<int>(a1.x), p);
                        p = sdot4_i32(d5, static_cast<int>(a1.y), p);
                        p = sdot4_i32(d6, static_cast<int>(a1.z), p);
                        p = sdot4_i32(d7, static_cast<int>(a1.w), p);
                        acc[m] = fmaf(static_cast<float>(p), ws * sXs[m * nb32 + blk], acc[m]);
                    }
                }
            }
#pragma unroll
            for (int m = 0; m < MC; ++m) {
                float s = acc[m];
                s += __shfl_xor(s, 8, 32); s += __shfl_xor(s, 4, 32);
                s += __shfl_xor(s, 2, 32); s += __shfl_xor(s, 1, 32);
                if (sl == 0 && m < mrows) s_out[m][sub16] = fmaf(wpin, sXp[m], s);
            }
        }
    }

    // Pass 2: rows 16..17 (192 contiguous cells across waves 0..5 in ONE coalesced read!)
    if (tid < 192) {
        const int tr = (tid >= 96) ? 1 : 0;
        const int blk = tid - tr * 96;
        const int row = cta_r0 + 16 + tr;
        float acc[MC];
#pragma unroll
        for (int m = 0; m < MC; ++m) acc[m] = 0.0f;
        if (row < N) {
            const size_t cell = static_cast<size_t>(cta_r0 + 16) * nb32 + static_cast<size_t>(tid);
            const uint4 w  = NT_LOAD ? load_u128_nt(reinterpret_cast<const uint4*>(W_lo) + cell) : reinterpret_cast<const uint4*>(W_lo)[cell];
            const uint2 wh = NT_LOAD ? load_u64_nt(reinterpret_cast<const uint2*>(W_hi) + cell)   : reinterpret_cast<const uint2*>(W_hi)[cell];
            const float ws = static_cast<float>(W_sc[cell]);
            const int d0 = static_cast<int>(((w.x << 4) & 0xF0F0F0F0u) | ((wh.x << 2) & 0x0C0C0C0Cu));
            const int d1 = static_cast<int>(((w.y << 4) & 0xF0F0F0F0u) | ( wh.x       & 0x0C0C0C0Cu));
            const int d2 = static_cast<int>(((w.z << 4) & 0xF0F0F0F0u) | ((wh.y << 2) & 0x0C0C0C0Cu));
            const int d3 = static_cast<int>(((w.w << 4) & 0xF0F0F0F0u) | ( wh.y       & 0x0C0C0C0Cu));
            const int d4 = static_cast<int>(( w.x       & 0xF0F0F0F0u) | ((wh.x >> 2) & 0x0C0C0C0Cu));
            const int d5 = static_cast<int>(( w.y       & 0xF0F0F0F0u) | ((wh.x >> 4) & 0x0C0C0C0Cu));
            const int d6 = static_cast<int>(( w.z       & 0xF0F0F0F0u) | ((wh.y >> 2) & 0x0C0C0C0Cu));
            const int d7 = static_cast<int>(( w.w       & 0xF0F0F0F0u) | ((wh.y >> 4) & 0x0C0C0C0Cu));
#pragma unroll
            for (int m = 0; m < MC; ++m) {
                if (m < mrows) {
                    const uint4 a0 = *reinterpret_cast<const uint4*>(sXq + m * 3072 + (blk << 5));
                    const uint4 a1 = *reinterpret_cast<const uint4*>(sXq + m * 3072 + (blk << 5) + 16);
                    int p = sdot4_i32(d0, static_cast<int>(a0.x), 0);
                    p = sdot4_i32(d1, static_cast<int>(a0.y), p);
                    p = sdot4_i32(d2, static_cast<int>(a0.z), p);
                    p = sdot4_i32(d3, static_cast<int>(a0.w), p);
                    p = sdot4_i32(d4, static_cast<int>(a1.x), p);
                    p = sdot4_i32(d5, static_cast<int>(a1.y), p);
                    p = sdot4_i32(d6, static_cast<int>(a1.z), p);
                    p = sdot4_i32(d7, static_cast<int>(a1.w), p);
                    acc[m] = static_cast<float>(p) * ws * sXs[m * nb32 + blk];
                }
            }
        }
#pragma unroll
        for (int m = 0; m < MC; ++m) {
            const float ws32 = wave32_sum(acc[m]);
            if (lane == 0 && m < mrows) s_tail[m][wave] = ws32;
        }
    }
    __syncthreads();

    if (tid < 2) {
        const int row = cta_r0 + 16 + tid;
        if (row < N) {
            const float wpin = W_pin[row];
#pragma unroll
            for (int m = 0; m < MC; ++m) {
                if (m < mrows) {
                    const float s = s_tail[m][tid * 3 + 0] + s_tail[m][tid * 3 + 1] + s_tail[m][tid * 3 + 2];
                    s_out[m][16 + tid] = fmaf(wpin, sXp[m], s);
                }
            }
        }
    }
    __syncthreads();

    if (tid < 18) {
        const int row = cta_r0 + tid;
        if (row < N) {
            float4 sw4 = make_float4(0, 0, 0, 0);
            if constexpr (FUSE_POST) {
                sw4 = *reinterpret_cast<const float4*>(sconv_w + static_cast<size_t>(row) * 4);
            }
#pragma unroll
            for (int m = 0; m < MC; ++m) {
                if (m < mrows) {
                    const int gm = m0 + m;
                    const float x0 = s_out[m][tid];
                    if constexpr (FUSE_POST) {
                        const int slot = slot_ids[gm];
                        uint16_t* h = hist_visit + static_cast<size_t>(slot) * 3 * N + row;
                        const uint16_t b0 = h[0], b1 = h[N], b2 = h[2 * N];
                        const float y = (x0 + sw4.x * bf16_to_f32(b0) + sw4.y * bf16_to_f32(b1) + sw4.z * bf16_to_f32(b2) + sw4.w * x0) * 0.44721359549995793f;
                        h[0] = b1;
                        h[N] = b2;
                        h[2 * N] = strata::inkling2::hip::f32_to_bf16(x0);
                        const size_t idx = static_cast<size_t>(gm) * N + row;
                        if (bsave_out != nullptr) {
                            bsave_out[idx] = cur_inout[idx];
                            cur_inout[idx] = y;
                        } else {
                            cur_inout[idx] += y;
                        }
                    } else {
                        oproj_out[static_cast<size_t>(gm) * N + row] = x0;
                    }
                }
            }
        }
    }
#else
    (void)W_lo; (void)W_hi; (void)W_sc; (void)W_pin; (void)X_q8; (void)X_sc; (void)X_pin;
    (void)oproj_out; (void)sconv_w; (void)slot_ids; (void)hist_visit; (void)cur_inout; (void)bsave_out;
    (void)M; (void)N; (void)K;
#endif
}

// 1.000-GPU-Wave 128-CTA 256-Thread Q8_g32 WO Skinny GEMV (18 rows/CTA = 128 CTAs for tapped layers L5,11,17,23 at B<=4!)
template <int MC, bool FUSE_POST, bool NT_LOAD = false>
__global__ void __launch_bounds__(256, 2) k_r9700_q8pin_gemv_wo_128cta(
    const int8_t* __restrict__ W_q8,
    const half_t* __restrict__ W_sc,
    const float* __restrict__ W_pin,
    const int8_t* __restrict__ X_q8,
    const float* __restrict__ X_sc,
    const float* __restrict__ X_pin,
    float* __restrict__ oproj_out,
    const float* __restrict__ sconv_w,
    const int32_t* __restrict__ slot_ids,
    uint16_t* __restrict__ hist_visit,
    float* __restrict__ cur_inout,
    float* __restrict__ bsave_out,
    int M, int N, int K) {
#if INK_R9700_DEV
    __shared__ alignas(16) int8_t sXq[MC * 3072];
    __shared__ float sXs[MC * 96];
    __shared__ float sXp[MC];
    __shared__ float s_out[MC][18];
    __shared__ float s_tail[MC][6];

    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int sub16 = tid >> 4;
    const int sl = tid & 15;
    const int m0 = blockIdx.y * MC;
    const int mrows = min(MC, M - m0);
    if (mrows <= 0) return;

    constexpr int nb32 = 96;
    {
        const uint4* src = reinterpret_cast<const uint4*>(X_q8 + static_cast<size_t>(m0) * K);
        uint4* dst = reinterpret_cast<uint4*>(sXq);
        const int n16 = (mrows * K) >> 4;
        for (int i = tid; i < n16; i += 256) dst[i] = src[i];
        for (int i = tid; i < mrows * nb32; i += 256) sXs[i] = X_sc[static_cast<size_t>(m0) * nb32 + i];
        if (tid < mrows) sXp[tid] = X_pin[m0 + tid];
    }
    __syncthreads();

    const int cta_r0 = blockIdx.x * 18;
    // Pass 1: rows 0..15 (16 half-warps x 16 lanes = 256B coalesced reads, 12 exact iterations!)
    {
        const int row = cta_r0 + sub16;
        if (row < N) {
            const uint4* w16 = reinterpret_cast<const uint4*>(W_q8 + static_cast<size_t>(row) * 3072u);
            const half_t* wsc = W_sc + static_cast<size_t>(row) * nb32;
            const float wpin = W_pin[row];
            float acc[MC];
#pragma unroll
            for (int m = 0; m < MC; ++m) acc[m] = 0.0f;
#pragma unroll
            for (int ks = 0; ks < 12; ++ks) {
                const int c = (ks << 4) | sl;
                const uint4 w = NT_LOAD ? load_u128_nt(w16 + c) : w16[c];
                const int b = c >> 1;
                const float ws = static_cast<float>(wsc[b]);
#pragma unroll
                for (int m = 0; m < MC; ++m) {
                    if (m < mrows) {
                        const uint4 a = *reinterpret_cast<const uint4*>(sXq + m * 3072 + (c << 4));
                        int p = sdot4_i32(static_cast<int>(w.x), static_cast<int>(a.x), 0);
                        p = sdot4_i32(static_cast<int>(w.y), static_cast<int>(a.y), p);
                        p = sdot4_i32(static_cast<int>(w.z), static_cast<int>(a.z), p);
                        p = sdot4_i32(static_cast<int>(w.w), static_cast<int>(a.w), p);
                        acc[m] = fmaf(static_cast<float>(p), ws * sXs[m * nb32 + b], acc[m]);
                    }
                }
            }
#pragma unroll
            for (int m = 0; m < MC; ++m) {
                float s = acc[m];
                s += __shfl_xor(s, 8, 32); s += __shfl_xor(s, 4, 32);
                s += __shfl_xor(s, 2, 32); s += __shfl_xor(s, 1, 32);
                if (sl == 0 && m < mrows) s_out[m][sub16] = fmaf(wpin, sXp[m], s);
            }
        }
    }

    // Pass 2: rows 16..17 (2 * 192 = 384 uint4s across waves 0..5: 2 coalesced passes of 192 threads!)
    if (tid < 192) {
        for (int tr = 0; tr < 2; ++tr) {
            const int row = cta_r0 + 16 + tr;
            float acc[MC];
#pragma unroll
            for (int m = 0; m < MC; ++m) acc[m] = 0.0f;
            if (row < N) {
                const uint4* w16 = reinterpret_cast<const uint4*>(W_q8 + static_cast<size_t>(row) * 3072u);
                const uint4 w = NT_LOAD ? load_u128_nt(w16 + tid) : w16[tid];
                const int b = tid >> 1;
                const float ws = static_cast<float>(W_sc[static_cast<size_t>(row) * nb32 + b]);
#pragma unroll
                for (int m = 0; m < MC; ++m) {
                    if (m < mrows) {
                        const uint4 a = *reinterpret_cast<const uint4*>(sXq + m * 3072 + (tid << 4));
                        int p = sdot4_i32(static_cast<int>(w.x), static_cast<int>(a.x), 0);
                        p = sdot4_i32(static_cast<int>(w.y), static_cast<int>(a.y), p);
                        p = sdot4_i32(static_cast<int>(w.z), static_cast<int>(a.z), p);
                        p = sdot4_i32(static_cast<int>(w.w), static_cast<int>(a.w), p);
                        acc[m] = static_cast<float>(p) * ws * sXs[m * nb32 + b];
                    }
                }
            }
            if (tr == 0) {
#pragma unroll
                for (int m = 0; m < MC; ++m) {
                    const float ws32 = wave32_sum(acc[m]);
                    if (lane == 0 && m < mrows) s_tail[m][wave] = ws32;
                }
                __syncthreads();
                if (tid == 0 && row < N) {
                    const float wpin = W_pin[row];
#pragma unroll
                    for (int m = 0; m < MC; ++m) {
                        if (m < mrows) {
                            const float s = s_tail[m][0] + s_tail[m][1] + s_tail[m][2] + s_tail[m][3] + s_tail[m][4] + s_tail[m][5];
                            s_out[m][16] = fmaf(wpin, sXp[m], s);
                        }
                    }
                }
                __syncthreads();
            } else {
#pragma unroll
                for (int m = 0; m < MC; ++m) {
                    const float ws32 = wave32_sum(acc[m]);
                    if (lane == 0 && m < mrows) s_tail[m][wave] = ws32;
                }
            }
        }
    } else {
        __syncthreads();
        __syncthreads();
    }
    __syncthreads();

    if (tid == 0 && cta_r0 + 17 < N) {
        const float wpin = W_pin[cta_r0 + 17];
#pragma unroll
        for (int m = 0; m < MC; ++m) {
            if (m < mrows) {
                const float s = s_tail[m][0] + s_tail[m][1] + s_tail[m][2] + s_tail[m][3] + s_tail[m][4] + s_tail[m][5];
                s_out[m][17] = fmaf(wpin, sXp[m], s);
            }
        }
    }
    __syncthreads();

    if (tid < 18) {
        const int row = cta_r0 + tid;
        if (row < N) {
            float4 sw4 = make_float4(0, 0, 0, 0);
            if constexpr (FUSE_POST) {
                sw4 = *reinterpret_cast<const float4*>(sconv_w + static_cast<size_t>(row) * 4);
            }
#pragma unroll
            for (int m = 0; m < MC; ++m) {
                if (m < mrows) {
                    const int gm = m0 + m;
                    const float x0 = s_out[m][tid];
                    if constexpr (FUSE_POST) {
                        const int slot = slot_ids[gm];
                        uint16_t* h = hist_visit + static_cast<size_t>(slot) * 3 * N + row;
                        const uint16_t b0 = h[0], b1 = h[N], b2 = h[2 * N];
                        const float y = (x0 + sw4.x * bf16_to_f32(b0) + sw4.y * bf16_to_f32(b1) + sw4.z * bf16_to_f32(b2) + sw4.w * x0) * 0.44721359549995793f;
                        h[0] = b1;
                        h[N] = b2;
                        h[2 * N] = strata::inkling2::hip::f32_to_bf16(x0);
                        const size_t idx = static_cast<size_t>(gm) * N + row;
                        if (bsave_out != nullptr) {
                            bsave_out[idx] = cur_inout[idx];
                            cur_inout[idx] = y;
                        } else {
                            cur_inout[idx] += y;
                        }
                    } else {
                        oproj_out[static_cast<size_t>(gm) * N + row] = x0;
                    }
                }
            }
        }
    }
#else
    (void)W_q8; (void)W_sc; (void)W_pin; (void)X_q8; (void)X_sc; (void)X_pin;
    (void)oproj_out; (void)sconv_w; (void)slot_ids; (void)hist_visit; (void)cur_inout; (void)bsave_out;
    (void)M; (void)N; (void)K;
#endif
}

// Zero-Wave-Tail 64-thread (8 WGs/CU = 32 waves/WGP!) Q6_g32 + Exact Col-P WO Skinny GEMV:
// 4 sub-warps of 16 lanes = 4 rows/CTA (576 CTAs = EXACTLY 9.000 CTAs/CU across all 64 CUs, 6 exact iters on K=3072!).
// Grid: ((N + 3) / 4, n_mchunks), Block: 64
template <int MC, bool FUSE_POST, int MAX_K = 3072, bool NT_LOAD = false>
__global__ void __launch_bounds__(64, (MC * MAX_K <= 12288) ? 8 : 4) k_r9700_q6pin_gemv_wo(
    const uint8_t* __restrict__ W_lo,
    const uint8_t* __restrict__ W_hi,
    const half_t* __restrict__ W_sc,
    const float* __restrict__ W_pin,
    const int8_t* __restrict__ X_q8,
    const float* __restrict__ X_sc,
    const float* __restrict__ X_pin,
    float* __restrict__ oproj_out,
    const float* __restrict__ sconv_w,
    const int32_t* __restrict__ slot_ids,
    uint16_t* __restrict__ hist_visit,
    float* __restrict__ cur_inout,
    float* __restrict__ bsave_out,
    int M, int N, int K) {
#if INK_R9700_DEV
    __shared__ alignas(16) int8_t sXq[MC * MAX_K];
    __shared__ float sXs[MC * (MAX_K >> 5)];
    __shared__ float sXp[MC];

    const int tid = threadIdx.x;
    const int sub4 = tid >> 4;   // 0..3
    const int sl = tid & 15;     // 0..15
    const int m0 = blockIdx.y * MC;
    const int mrows = min(MC, M - m0);
    if (mrows <= 0) return;

    const int nb32 = K >> 5;
    {
        const uint4* src = reinterpret_cast<const uint4*>(X_q8 + static_cast<size_t>(m0) * K);
        uint4* dst = reinterpret_cast<uint4*>(sXq);
        const int n16 = (mrows * K) >> 4;
        for (int i = tid; i < n16; i += 64) dst[i] = src[i];
        for (int i = tid; i < mrows * nb32; i += 64) sXs[i] = X_sc[static_cast<size_t>(m0) * nb32 + i] * 0.25f;
        if (tid < mrows) sXp[tid] = X_pin[m0 + tid];
    }
    __syncthreads();

    const int row = blockIdx.x * 4 + sub4;
    if (row >= N) return;

    const int n_kstep16 = (nb32 + 15) >> 4;
    const size_t tile_base = static_cast<size_t>(blockIdx.x) * n_kstep16 * 64u;
    const uint4* wp16 = reinterpret_cast<const uint4*>(W_lo) + tile_base;
    const uint2* wh8  = reinterpret_cast<const uint2*>(W_hi) + tile_base;
    const half_t* wsc = W_sc + tile_base;
    const float wpin = W_pin[row];

    float acc[MC];
#pragma unroll
    for (int m = 0; m < MC; ++m) acc[m] = 0.0f;

    for (int ks = 0; ks < n_kstep16; ++ks) {
        const int blk = (ks << 4) | sl;
        if (blk < nb32) {
            const size_t idx = static_cast<size_t>(ks) * 64u + static_cast<size_t>(tid);
            const uint4 w  = NT_LOAD ? load_u128_nt(wp16 + idx) : wp16[idx];
            const uint2 wh = NT_LOAD ? load_u64_nt(wh8 + idx)   : wh8[idx];
            const float ws = static_cast<float>(wsc[idx]);
            const int d0 = static_cast<int>(((w.x << 4) & 0xF0F0F0F0u) | ((wh.x << 2) & 0x0C0C0C0Cu));
            const int d1 = static_cast<int>(((w.y << 4) & 0xF0F0F0F0u) | ( wh.x       & 0x0C0C0C0Cu));
            const int d2 = static_cast<int>(((w.z << 4) & 0xF0F0F0F0u) | ((wh.y << 2) & 0x0C0C0C0Cu));
            const int d3 = static_cast<int>(((w.w << 4) & 0xF0F0F0F0u) | ( wh.y       & 0x0C0C0C0Cu));
            const int d4 = static_cast<int>(( w.x       & 0xF0F0F0F0u) | ((wh.x >> 2) & 0x0C0C0C0Cu));
            const int d5 = static_cast<int>(( w.y       & 0xF0F0F0F0u) | ((wh.x >> 4) & 0x0C0C0C0Cu));
            const int d6 = static_cast<int>(( w.z       & 0xF0F0F0F0u) | ((wh.y >> 2) & 0x0C0C0C0Cu));
            const int d7 = static_cast<int>(( w.w       & 0xF0F0F0F0u) | ((wh.y >> 4) & 0x0C0C0C0Cu));
#pragma unroll
            for (int m = 0; m < MC; ++m) {
                if (m < mrows) {
                    const uint4 a0 = *reinterpret_cast<const uint4*>(sXq + m * K + (blk << 5));
                    const uint4 a1 = *reinterpret_cast<const uint4*>(sXq + m * K + (blk << 5) + 16);
                    int p = sdot4_i32(d0, static_cast<int>(a0.x), 0);
                    p = sdot4_i32(d1, static_cast<int>(a0.y), p);
                    p = sdot4_i32(d2, static_cast<int>(a0.z), p);
                    p = sdot4_i32(d3, static_cast<int>(a0.w), p);
                    p = sdot4_i32(d4, static_cast<int>(a1.x), p);
                    p = sdot4_i32(d5, static_cast<int>(a1.y), p);
                    p = sdot4_i32(d6, static_cast<int>(a1.z), p);
                    p = sdot4_i32(d7, static_cast<int>(a1.w), p);
                    acc[m] = fmaf(static_cast<float>(p), ws * sXs[m * nb32 + blk], acc[m]);
                }
            }
        }
    }

    float4 sw4 = make_float4(0, 0, 0, 0);
    if constexpr (FUSE_POST) {
        if (sl == 0) sw4 = *reinterpret_cast<const float4*>(sconv_w + static_cast<size_t>(row) * 4);
    }

#pragma unroll
    for (int m = 0; m < MC; ++m) {
        float s = acc[m];
        s += __shfl_xor(s, 8, 32);
        s += __shfl_xor(s, 4, 32);
        s += __shfl_xor(s, 2, 32);
        s += __shfl_xor(s, 1, 32);
        if (sl == 0 && m < mrows) {
            const int gm = m0 + m;
            const float x0 = fmaf(wpin, sXp[m], s);
            if constexpr (FUSE_POST) {
                const int slot = slot_ids[gm];
                uint16_t* h = hist_visit + static_cast<size_t>(slot) * 3 * N + row;
                const uint16_t b0 = h[0], b1 = h[N], b2 = h[2 * N];
                const float h0 = bf16_to_f32(b0);
                const float h1 = bf16_to_f32(b1);
                const float h2 = bf16_to_f32(b2);
                const float y = (x0 + sw4.x * h0 + sw4.y * h1 + sw4.z * h2 + sw4.w * x0) * 0.44721359549995793f;
                h[0] = b1;
                h[N] = b2;
                h[2 * N] = strata::inkling2::hip::f32_to_bf16(x0);
                const size_t idx = static_cast<size_t>(gm) * N + row;
                if (bsave_out != nullptr) {
                    bsave_out[idx] = cur_inout[idx];
                    cur_inout[idx] = y;
                } else {
                    cur_inout[idx] += y;
                }
            } else {
                oproj_out[static_cast<size_t>(gm) * N + row] = x0;
            }
        }
    }
#else
    (void)W_lo; (void)W_hi; (void)W_sc; (void)W_pin; (void)X_q8; (void)X_sc; (void)X_pin;
    (void)oproj_out; (void)sconv_w; (void)slot_ids; (void)hist_visit; (void)cur_inout; (void)bsave_out;
    (void)M; (void)N; (void)K;
#endif
}

// =================================================================================================
// 1a-bis. Outlier-Protected Per-32 Q5_g32 + Exact Col-P QKVRG Skinny GEMV (B <= 4, 0.6875 B/w!)
//         31 symmetric levels [-15..+15] + 5-point MSE scale + 2-op exact two's-complement 8*q unpack!
// =================================================================================================
struct Q5PinMatrix {
    GpuBuffer d_lo;    // uint8_t[n_cells * 16] (low 4 bits of q[0..15] in lo nibble, q[16..31] in hi nibble)
    GpuBuffer d_hi;    // uint8_t[n_cells * 4]  (sign bit4 of 8 sub-groups of 4 packed into 4 bytes)
    GpuBuffer d_sc;    // half_t[n_cells]       (MSE-optimal group scale)
    GpuBuffer d_pin;   // float[N]              (exact FP32 weight at pin_col, or 0)
    int N = 0;
    int K = 0;
    int pin_col = -1;
    bool ready = false;

    void release() noexcept {
        free_gpu_buffer(d_lo);
        free_gpu_buffer(d_hi);
        free_gpu_buffer(d_sc);
        free_gpu_buffer(d_pin);
        N = K = 0;
        pin_col = -1;
        ready = false;
    }

    size_t bytes() const noexcept { return d_lo.bytes + d_hi.bytes + d_sc.bytes + d_pin.bytes; }
};

template <int ROWS_CTA, int LANES_ROW>
__global__ void __launch_bounds__(256) k_r9700_quant_bf16_to_q5_pin_tiled(
    const uint16_t* __restrict__ W_bf16,
    uint8_t* __restrict__ W_lo,
    uint8_t* __restrict__ W_hi,
    half_t* __restrict__ W_sc,
    float* __restrict__ W_pin,
    int N, int K, int pin_col) {
#if INK_R9700_DEV
    static_assert(ROWS_CTA * LANES_ROW == 64, "Q5 super-tile expects 64 threads/CTA");
    const int n = blockIdx.x;
    if (n >= N) return;
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int nb32 = K >> 5;
    const int n_kstep = (nb32 + LANES_ROW - 1) / LANES_ROW;
    const int rblk = n / ROWS_CTA;
    const int sub = n % ROWS_CTA;
    const uint16_t* row = W_bf16 + static_cast<size_t>(n) * K;
    if (tid == 0) {
        W_pin[n] = (pin_col >= 0 && pin_col < K) ? bf16_to_f32(row[pin_col]) : 0.0f;
    }
    for (int b = wave; b < nb32; b += 8) {
        const int col = (b << 5) + lane;
        const float v = (col == pin_col) ? 0.0f : bf16_to_f32(row[col]);
        const float am = wave32_max(fabsf(v));
        const float sc0 = (am > 0.0f) ? (am * (1.0f / 15.0f)) : 0.0f;
        float best_sc = 0.0f;
        if (sc0 > 0.0f) {
            float best_err = 1e30f;
            constexpr float kClips[5] = {0.91f, 0.94f, 0.965f, 0.985f, 1.00f};
#pragma unroll
            for (int ci = 0; ci < 5; ++ci) {
                const float sc_c = static_cast<float>(static_cast<half_t>(sc0 * kClips[ci]));
                if (sc_c <= 0.0f) continue;
                const float inv_c = 1.0f / sc_c;
                int qc = __float2int_rn(v * inv_c);
                qc = qc < -15 ? -15 : (qc > 15 ? 15 : qc);
                const float df = v - static_cast<float>(qc) * sc_c;
                const float mse = wave32_sum(df * df);
                if (mse < best_err) { best_err = mse; best_sc = sc_c; }
            }
        }
        const float inv = (best_sc > 0.0f) ? (1.0f / best_sc) : 0.0f;
        int q = __float2int_rn(v * inv);
        q = q < -15 ? -15 : (q > 15 ? 15 : q);
        const uint32_t u5 = static_cast<uint32_t>(q) & 0x1Fu;
        const uint32_t lo4 = u5 & 0xFu;
        const uint32_t b4  = (u5 >> 4) & 1u;
        const uint32_t lo4_top = __shfl_down(lo4, 16, 32);
        const int ks = b / LANES_ROW;
        const int sl = b % LANES_ROW;
        const size_t cell = (static_cast<size_t>(rblk) * n_kstep + ks) * 64u + static_cast<size_t>(sub * LANES_ROW + sl);
        if (lane < 16) {
            W_lo[cell * 16u + lane] = static_cast<uint8_t>(lo4 | (lo4_top << 4));
        }
        const uint32_t sbyte = (b4 << 7)
                             | (__shfl_down(b4,  4, 32) << 6)
                             | (__shfl_down(b4,  8, 32) << 5)
                             | (__shfl_down(b4, 12, 32) << 4)
                             | (__shfl_down(b4, 16, 32) << 3)
                             | (__shfl_down(b4, 20, 32) << 2)
                             | (__shfl_down(b4, 24, 32) << 1)
                             |  __shfl_down(b4, 28, 32);
        if (lane < 4) {
            W_hi[cell * 4u + lane] = static_cast<uint8_t>(sbyte);
        }
        if (lane == 0) W_sc[cell] = static_cast<half_t>(best_sc);
    }
#else
    (void)W_bf16; (void)W_lo; (void)W_hi; (void)W_sc; (void)W_pin; (void)N; (void)K; (void)pin_col;
#endif
}

template <int MC, bool THREE_IN, bool NT_LOAD = false>
__global__ void __launch_bounds__(64, 8) k_r9700_q5pin_gemv_qkvrg(
    const uint8_t* __restrict__ W_lo,
    const uint8_t* __restrict__ W_hi,
    const half_t* __restrict__ W_sc,
    const float* __restrict__ W_pin,
    const int8_t* __restrict__ X_q8,
    const float* __restrict__ X_sc,
    const float* __restrict__ X_pin,
    const float* __restrict__ q_in_f32,
    const float* __restrict__ k_in_f32,
    const float* __restrict__ v_in_f32,
    const float* __restrict__ W_sink,
    const float* __restrict__ W_kdyn,
    const float* __restrict__ W_vdyn,
    float* __restrict__ q_out,
    float* __restrict__ r_out,
    float* __restrict__ g_out,
    float* __restrict__ k_out,
    float* __restrict__ v_out,
    float* __restrict__ sinks_out,
    float* __restrict__ kdyn_out,
    float* __restrict__ vdyn_out,
    int M, int q_dim, int r_dim, int kv_dim, int ns, int ndyn, int K) {
#if INK_R9700_DEV
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int m0 = blockIdx.y * MC;
    const int mrows = min(MC, M - m0);
    if (mrows <= 0) return;

    const int qrg_n = 2 * q_dim + r_dim;
    const int tot_n = qrg_n + 2 * kv_dim;
    const int main_blks = (tot_n + 7) >> 3;

    if (static_cast<int>(blockIdx.x) >= main_blks) {
        const int aux = (static_cast<int>(blockIdx.x) - main_blks) * 2 + wave;
        if (aux >= ns + 2 * ndyn) return;
        const float* w_f32 = nullptr;
        const float* x_f32 = nullptr;
        float* y_f32 = nullptr;
        int out_stride = 0, out_col = 0;
        if (aux < ns) {
            if (!W_sink || !sinks_out) return;
            out_col = aux; out_stride = ns;
            w_f32 = W_sink + static_cast<size_t>(out_col) * K;
            x_f32 = q_in_f32; y_f32 = sinks_out;
        } else if (aux < ns + ndyn) {
            if (!W_kdyn || !kdyn_out) return;
            out_col = aux - ns; out_stride = ndyn;
            w_f32 = W_kdyn + static_cast<size_t>(out_col) * K;
            x_f32 = THREE_IN ? k_in_f32 : q_in_f32; y_f32 = kdyn_out;
        } else {
            if (!W_vdyn || !vdyn_out) return;
            out_col = aux - (ns + ndyn); out_stride = ndyn;
            w_f32 = W_vdyn + static_cast<size_t>(out_col) * K;
            x_f32 = THREE_IN ? v_in_f32 : q_in_f32; y_f32 = vdyn_out;
        }
        const int k4 = K >> 2;
        const float4* w4 = reinterpret_cast<const float4*>(w_f32);
        float acc[MC];
#pragma unroll
        for (int m = 0; m < MC; ++m) acc[m] = 0.0f;
        for (int i = lane; i < k4; i += 32) {
            const float4 wv = w4[i];
#pragma unroll
            for (int m = 0; m < MC; ++m) {
                if (m < mrows) {
                    const float4 xv = reinterpret_cast<const float4*>(x_f32 + static_cast<size_t>(m0 + m) * K)[i];
                    acc[m] = fmaf(wv.x, xv.x, fmaf(wv.y, xv.y, fmaf(wv.z, xv.z, fmaf(wv.w, xv.w, acc[m]))));
                }
            }
        }
#pragma unroll
        for (int m = 0; m < MC; ++m) {
            const float s = wave32_sum(acc[m]);
            if (lane == 0 && m < mrows) y_f32[static_cast<size_t>(m0 + m) * out_stride + out_col] = s;
        }
        return;
    }

    __shared__ alignas(16) int8_t sXq[MC * 2304];
    __shared__ float sXs[MC * 72];
    __shared__ float sXp[MC];

    const int row0 = blockIdx.x * 8;
    const int sub8 = tid >> 3;
    const int sl = tid & 7;
    const int row = row0 + sub8;

    int in_sel = 0;
    if constexpr (THREE_IN) {
        if (row0 >= qrg_n + kv_dim) in_sel = 2;
        else if (row0 >= qrg_n) in_sel = 1;
    }
    const int nb32 = K >> 5;
    const size_t x_row0 = static_cast<size_t>(in_sel * M + m0);
    {
        const uint4* src = reinterpret_cast<const uint4*>(X_q8 + x_row0 * K);
        uint4* dst = reinterpret_cast<uint4*>(sXq);
        const int n16 = (mrows * K) >> 4;
        for (int i = tid; i < n16; i += 64) dst[i] = src[i];
        for (int i = tid; i < mrows * nb32; i += 64) sXs[i] = X_sc[x_row0 * nb32 + i] * 0.125f;
        if (tid < mrows) sXp[tid] = X_pin[x_row0 + tid];
    }
    __syncthreads();
    if (row >= tot_n) return;

    const int n_kstep8 = (nb32 + 7) >> 3;
    const size_t tile_base = static_cast<size_t>(blockIdx.x) * n_kstep8 * 64u;
    const uint4* wp16   = reinterpret_cast<const uint4*>(W_lo) + tile_base;
    const uint32_t* wh4 = reinterpret_cast<const uint32_t*>(W_hi) + tile_base;
    const half_t* wsc   = W_sc + tile_base;
    const float wpin = W_pin[row];

    float acc[MC];
#pragma unroll
    for (int m = 0; m < MC; ++m) acc[m] = 0.0f;

    for (int ks = 0; ks < n_kstep8; ++ks) {
        const int blk = (ks << 3) | sl;
        if (blk < nb32) {
            const size_t idx = static_cast<size_t>(ks) * 64u + static_cast<size_t>(tid);
            const uint4 w     = NT_LOAD ? load_u128_nt(wp16 + idx) : wp16[idx];
            const uint32_t wh = NT_LOAD ? load_u32_nt(wh4 + idx)   : wh4[idx];
            const float ws = static_cast<float>(wsc[idx]);
            const int d0 = static_cast<int>(( wh       & 0x80808080u) | ((w.x << 3) & 0x78787878u));
            const int d1 = static_cast<int>(((wh << 1) & 0x80808080u) | ((w.y << 3) & 0x78787878u));
            const int d2 = static_cast<int>(((wh << 2) & 0x80808080u) | ((w.z << 3) & 0x78787878u));
            const int d3 = static_cast<int>(((wh << 3) & 0x80808080u) | ((w.w << 3) & 0x78787878u));
            const int d4 = static_cast<int>(((wh << 4) & 0x80808080u) | ((w.x >> 1) & 0x78787878u));
            const int d5 = static_cast<int>(((wh << 5) & 0x80808080u) | ((w.y >> 1) & 0x78787878u));
            const int d6 = static_cast<int>(((wh << 6) & 0x80808080u) | ((w.z >> 1) & 0x78787878u));
            const int d7 = static_cast<int>(((wh << 7) & 0x80808080u) | ((w.w >> 1) & 0x78787878u));
#pragma unroll
            for (int m = 0; m < MC; ++m) {
                if (m < mrows) {
                    const uint4 a0 = *reinterpret_cast<const uint4*>(sXq + m * K + (blk << 5));
                    const uint4 a1 = *reinterpret_cast<const uint4*>(sXq + m * K + (blk << 5) + 16);
                    int p = sdot4_i32(d0, static_cast<int>(a0.x), 0);
                    p = sdot4_i32(d1, static_cast<int>(a0.y), p);
                    p = sdot4_i32(d2, static_cast<int>(a0.z), p);
                    p = sdot4_i32(d3, static_cast<int>(a0.w), p);
                    p = sdot4_i32(d4, static_cast<int>(a1.x), p);
                    p = sdot4_i32(d5, static_cast<int>(a1.y), p);
                    p = sdot4_i32(d6, static_cast<int>(a1.z), p);
                    p = sdot4_i32(d7, static_cast<int>(a1.w), p);
                    acc[m] = fmaf(static_cast<float>(p), ws * sXs[m * nb32 + blk], acc[m]);
                }
            }
        }
    }

    float* dst_ptr = nullptr;
    int dst_stride = 0, dst_col = 0;
    if (row < q_dim) { dst_ptr = q_out; dst_stride = q_dim; dst_col = row; }
    else if (row < q_dim + r_dim) { dst_ptr = r_out; dst_stride = r_dim; dst_col = row - q_dim; }
    else if (row < qrg_n) { dst_ptr = g_out; dst_stride = q_dim; dst_col = row - (q_dim + r_dim); }
    else if (row < qrg_n + kv_dim) { dst_ptr = k_out; dst_stride = kv_dim; dst_col = row - qrg_n; }
    else { dst_ptr = v_out; dst_stride = kv_dim; dst_col = row - (qrg_n + kv_dim); }

#pragma unroll
    for (int m = 0; m < MC; ++m) {
        float s = acc[m];
        s += __shfl_xor(s, 4, 32);
        s += __shfl_xor(s, 2, 32);
        s += __shfl_xor(s, 1, 32);
        if (sl == 0 && m < mrows) {
            dst_ptr[static_cast<size_t>(m0 + m) * dst_stride + dst_col] = fmaf(wpin, sXp[m], s);
        }
    }
#else
    (void)W_lo; (void)W_hi; (void)W_sc; (void)W_pin; (void)X_q8; (void)X_sc; (void)X_pin;
    (void)q_in_f32; (void)k_in_f32; (void)v_in_f32; (void)W_sink; (void)W_kdyn; (void)W_vdyn;
    (void)q_out; (void)r_out; (void)g_out; (void)k_out; (void)v_out;
    (void)sinks_out; (void)kdyn_out; (void)vdyn_out;
    (void)M; (void)q_dim; (void)r_dim; (void)kv_dim; (void)ns; (void)ndyn; (void)K;
#endif
}

// =================================================================================================
// 1b. Outlier-Protected Per-16 SF4_g16 + Exact Col-P Dense Trunk for Non-Tapped Layers (B <= 16)
//     Cuts decode & tree-verify trunk DRAM by 47% (0.5625 B/w vs 1.06 B/w) with 0% sub-warp tail waste!
// =================================================================================================
struct Sf4PinMatrix {
    GpuBuffer d_p;      // uint8_t[N, K / 2] (packed E2M1 nibbles, col == pin_col zeroed!)
    GpuBuffer d_s;      // uint8_t[N, K / 16] (positive E4M3FN scales 0..126)
    GpuBuffer d_outer;  // float[N] (row outer * 0.5f pre-multiplied!)
    GpuBuffer d_pin;    // float[N] (exact FP32 weight at pin_col, or 0)
    int N = 0;
    int K = 0;
    int pin_col = -1;
    bool ready = false;

    void release() noexcept {
        free_gpu_buffer(d_p);
        free_gpu_buffer(d_s);
        free_gpu_buffer(d_outer);
        free_gpu_buffer(d_pin);
        N = K = 0;
        pin_col = -1;
        ready = false;
    }

    size_t bytes() const noexcept { return d_p.bytes + d_s.bytes + d_outer.bytes + d_pin.bytes; }
};

// Load-time BF16 -> SF4_g16 + Exact Col-P quantizer (exact binary-search E4M3FN scale + nearest E2M1):
// Grid: (N,), Block: 256
__global__ void __launch_bounds__(256) k_r9700_quant_bf16_to_sf4_pin(
    const uint16_t* __restrict__ W_bf16,
    uint8_t* __restrict__ W_p,
    uint8_t* __restrict__ W_s,
    float* __restrict__ W_outer05,
    float* __restrict__ W_pin,
    int N, int K, int pin_col) {
#if INK_R9700_DEV
    const int n = blockIdx.x;
    if (n >= N) return;
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;

    __shared__ float s_wmax[8];
    __shared__ float s_outer;
    __shared__ float s_pos_e4m3[127];
    if (tid < 127) s_pos_e4m3[tid] = e4m3fn_to_f32(static_cast<uint8_t>(tid));

    const uint16_t* row = W_bf16 + static_cast<size_t>(n) * K;
    if (tid == 0) {
        W_pin[n] = (pin_col >= 0 && pin_col < K) ? bf16_to_f32(row[pin_col]) : 0.0f;
    }
    float rmax = 0.0f;
    for (int c = tid; c < K; c += 256) {
        if (c != pin_col) rmax = fmaxf(rmax, fabsf(bf16_to_f32(row[c])));
    }
    rmax = wave32_max(rmax);
    if (lane == 0) s_wmax[wave] = rmax;
    __syncthreads();
    if (tid == 0) {
        float gm = s_wmax[0];
        for (int w = 1; w < 8; ++w) gm = fmaxf(gm, s_wmax[w]);
        const float outer = (gm > 0.0f) ? (gm / (6.0f * 240.0f)) : 1.0f;
        s_outer = outer;
        W_outer05[n] = outer * 0.5f;
    }
    __syncthreads();

    const float outer = s_outer;
    const int ng16 = K >> 4;
    const int sub16 = tid >> 4;   // 0..15
    const int l16 = tid & 15;     // 0..15
    for (int g = sub16; g < ng16; g += 16) {
        const int col = (g << 4) + l16;
        const float v = (col == pin_col) ? 0.0f : bf16_to_f32(row[col]);
        float bm = fabsf(v);
        bm = fmaxf(bm, __shfl_xor(bm, 8, 32));
        bm = fmaxf(bm, __shfl_xor(bm, 4, 32));
        bm = fmaxf(bm, __shfl_xor(bm, 2, 32));
        bm = fmaxf(bm, __shfl_xor(bm, 1, 32));
        const float sw = (bm > 0.0f) ? (bm / (6.0f * outer)) : 0.0f;
        int lo = 0, hi = 126;
        while (lo < hi) {
            const int mid = (lo + hi) >> 1;
            if (s_pos_e4m3[mid] < sw) lo = mid + 1;
            else hi = mid;
        }
        int sb = lo;
        if (sb > 0 && fabsf(s_pos_e4m3[sb - 1] - sw) < fabsf(s_pos_e4m3[sb] - sw)) --sb;
        if (l16 == 0) W_s[static_cast<size_t>(n) * ng16 + g] = static_cast<uint8_t>(sb);

        const float denom = s_pos_e4m3[sb] * outer;
        const float av = (denom > 0.0f) ? (fabsf(v) / denom) : 0.0f;
        const uint32_t mag = (av < 0.25f) ? 0u : (av < 0.75f) ? 1u : (av < 1.25f) ? 2u :
                             (av < 1.75f) ? 3u : (av < 2.50f) ? 4u : (av < 3.50f) ? 5u :
                             (av < 5.00f) ? 6u : 7u;
        const uint32_t nib = ((v < 0.0f && mag > 0u) ? 8u : 0u) | mag;
        const uint32_t hi_nib = __shfl_down(nib, 1, 32);
        if ((l16 & 1) == 0) {
            W_p[static_cast<size_t>(n) * (K >> 1) + (g << 3) + (l16 >> 1)] =
                static_cast<uint8_t>(nib | (hi_nib << 4));
        }
    }
#else
    (void)W_bf16; (void)W_p; (void)W_s; (void)W_outer05; (void)W_pin; (void)N; (void)K; (void)pin_col;
#endif
}

// 10-instruction register v_perm_b32 unpacker (forward-declared here so SF4 trunk & MoE share it!):
__device__ __forceinline__ void sf4_u32_to_i8x8_perm(uint32_t raw4, uint32_t& lo4, uint32_t& hi4);

// Fused SF4_g16 + Exact Col-P QKVRG + Sink + Global k_dyn/v_dyn Skinny GEMV (M <= 16, K = 2304):
// 32 sub-warps of 8 lanes (32 output rows per CTA!): nb32 = 72 -> 9 EXACT iterations of 8 lanes (0% tail waste!).
// Grid: ((tot_n + 31) / 32 + (ns + 2*ndyn + 7) / 8, n_mchunks), Block: 256
template <int MC, bool THREE_IN>
__global__ void __launch_bounds__(256, (MC <= 8) ? 2 : 1) k_r9700_sf4pin_gemv_qkvrg(
    const uint8_t* __restrict__ W_p,
    const uint8_t* __restrict__ W_s,
    const float* __restrict__ W_outer05,
    const float* __restrict__ W_pin,
    const int8_t* __restrict__ X_q8,
    const float* __restrict__ X_sc,
    const float* __restrict__ X_pin,
    const float* __restrict__ q_in_f32,
    const float* __restrict__ k_in_f32,
    const float* __restrict__ v_in_f32,
    const float* __restrict__ W_sink,
    const float* __restrict__ W_kdyn,
    const float* __restrict__ W_vdyn,
    float* __restrict__ q_out,
    float* __restrict__ r_out,
    float* __restrict__ g_out,
    float* __restrict__ k_out,
    float* __restrict__ v_out,
    float* __restrict__ sinks_out,
    float* __restrict__ kdyn_out,
    float* __restrict__ vdyn_out,
    int M, int q_dim, int r_dim, int kv_dim, int ns, int ndyn, int K) {
#if INK_R9700_DEV
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int m0 = blockIdx.y * MC;
    const int mrows = min(MC, M - m0);
    if (mrows <= 0) return;

    const int qrg_n = 2 * q_dim + r_dim;
    const int tot_n = qrg_n + 2 * kv_dim;
    const int main_blks = (tot_n + 31) >> 5;

    if (static_cast<int>(blockIdx.x) >= main_blks) {
        const int aux = (static_cast<int>(blockIdx.x) - main_blks) * 8 + wave;
        if (aux >= ns + 2 * ndyn) return;
        const float* w_f32 = nullptr;
        const float* x_f32 = nullptr;
        float* y_f32 = nullptr;
        int out_stride = 0, out_col = 0;
        if (aux < ns) {
            if (!W_sink || !sinks_out) return;
            out_col = aux; out_stride = ns;
            w_f32 = W_sink + static_cast<size_t>(out_col) * K; x_f32 = q_in_f32; y_f32 = sinks_out;
        } else if (aux < ns + ndyn) {
            if (!W_kdyn || !kdyn_out) return;
            out_col = aux - ns; out_stride = ndyn;
            w_f32 = W_kdyn + static_cast<size_t>(out_col) * K; x_f32 = THREE_IN ? k_in_f32 : q_in_f32; y_f32 = kdyn_out;
        } else {
            if (!W_vdyn || !vdyn_out) return;
            out_col = aux - (ns + ndyn); out_stride = ndyn;
            w_f32 = W_vdyn + static_cast<size_t>(out_col) * K; x_f32 = THREE_IN ? v_in_f32 : q_in_f32; y_f32 = vdyn_out;
        }
        const int k4 = K >> 2;
        const float4* w4 = reinterpret_cast<const float4*>(w_f32);
        float acc[MC];
#pragma unroll
        for (int m = 0; m < MC; ++m) acc[m] = 0.0f;
        for (int i = lane; i < k4; i += 32) {
            const float4 wv = w4[i];
#pragma unroll
            for (int m = 0; m < MC; ++m) {
                if (m < mrows) {
                    const float4 xv = reinterpret_cast<const float4*>(x_f32 + static_cast<size_t>(m0 + m) * K)[i];
                    acc[m] = fmaf(wv.x, xv.x, fmaf(wv.y, xv.y, fmaf(wv.z, xv.z, fmaf(wv.w, xv.w, acc[m]))));
                }
            }
        }
#pragma unroll
        for (int m = 0; m < MC; ++m) {
            const float s = wave32_sum(acc[m]);
            if (lane == 0 && m < mrows) y_f32[static_cast<size_t>(m0 + m) * out_stride + out_col] = s;
        }
        return;
    }

    __shared__ alignas(16) int8_t sXq[MC * 2304];
    __shared__ float sXs[MC * 72];
    __shared__ float sXp[MC];
    __shared__ float s_e4m3[256];

    const int row0 = blockIdx.x * 32;
    const int sub32 = tid >> 3;   // 0..31
    const int sl = tid & 7;       // 0..7
    const int row = row0 + sub32;

    int in_sel = 0;
    if constexpr (THREE_IN) {
        if (row0 >= qrg_n + kv_dim) in_sel = 2;
        else if (row0 >= qrg_n) in_sel = 1;
    }
    const int nb32 = K >> 5;
    const size_t x_row0 = static_cast<size_t>(in_sel * M + m0);
    {
        const uint4* src = reinterpret_cast<const uint4*>(X_q8 + x_row0 * K);
        uint4* dst = reinterpret_cast<uint4*>(sXq);
        const int n16 = (mrows * K) >> 4;
        for (int i = tid; i < n16; i += 256) dst[i] = src[i];
        for (int i = tid; i < mrows * nb32; i += 256) sXs[i] = X_sc[x_row0 * nb32 + i];
        if (tid < mrows) sXp[tid] = X_pin[x_row0 + tid];
        s_e4m3[tid] = e4m3fn_to_f32(static_cast<uint8_t>(tid));
    }
    __syncthreads();
    if (row >= tot_n) return;

    const uint4* wp16 = reinterpret_cast<const uint4*>(W_p + static_cast<size_t>(row) * (K >> 1));
    const uint16_t* ws2 = reinterpret_cast<const uint16_t*>(W_s + static_cast<size_t>(row) * (K >> 4));
    const float out05 = W_outer05[row];
    const float wpin = W_pin[row];

    float acc[MC];
#pragma unroll
    for (int m = 0; m < MC; ++m) acc[m] = 0.0f;

    for (int blk = sl; blk < nb32; blk += 8) {
        const uint4 w = wp16[blk];
        const uint16_t sp2 = ws2[blk];
        const float s0 = s_e4m3[sp2 & 0xFFu];
        const float s1 = s_e4m3[sp2 >> 8];
        uint32_t d0, d1, d2, d3, d4, d5, d6, d7;
        sf4_u32_to_i8x8_perm(w.x, d0, d1);
        sf4_u32_to_i8x8_perm(w.y, d2, d3);
        sf4_u32_to_i8x8_perm(w.z, d4, d5);
        sf4_u32_to_i8x8_perm(w.w, d6, d7);
#pragma unroll
        for (int m = 0; m < MC; ++m) {
            if (m < mrows) {
                const uint4 a0 = *reinterpret_cast<const uint4*>(sXq + m * K + (blk << 5));
                const uint4 a1 = *reinterpret_cast<const uint4*>(sXq + m * K + (blk << 5) + 16);
                int p0 = sdot4_i32(static_cast<int>(d0), static_cast<int>(a0.x), 0);
                p0 = sdot4_i32(static_cast<int>(d1), static_cast<int>(a0.y), p0);
                p0 = sdot4_i32(static_cast<int>(d2), static_cast<int>(a0.z), p0);
                p0 = sdot4_i32(static_cast<int>(d3), static_cast<int>(a0.w), p0);
                int p1 = sdot4_i32(static_cast<int>(d4), static_cast<int>(a1.x), 0);
                p1 = sdot4_i32(static_cast<int>(d5), static_cast<int>(a1.y), p1);
                p1 = sdot4_i32(static_cast<int>(d6), static_cast<int>(a1.z), p1);
                p1 = sdot4_i32(static_cast<int>(d7), static_cast<int>(a1.w), p1);
                acc[m] = fmaf(static_cast<float>(p0) * s0 + static_cast<float>(p1) * s1, sXs[m * nb32 + blk], acc[m]);
            }
        }
    }

    float* dst_ptr = nullptr;
    int dst_stride = 0, dst_col = 0;
    if (row < q_dim) { dst_ptr = q_out; dst_stride = q_dim; dst_col = row; }
    else if (row < q_dim + r_dim) { dst_ptr = r_out; dst_stride = r_dim; dst_col = row - q_dim; }
    else if (row < qrg_n) { dst_ptr = g_out; dst_stride = q_dim; dst_col = row - (q_dim + r_dim); }
    else if (row < qrg_n + kv_dim) { dst_ptr = k_out; dst_stride = kv_dim; dst_col = row - qrg_n; }
    else { dst_ptr = v_out; dst_stride = kv_dim; dst_col = row - (qrg_n + kv_dim); }

#pragma unroll
    for (int m = 0; m < MC; ++m) {
        float s = acc[m];
        s += __shfl_xor(s, 4, 32);
        s += __shfl_xor(s, 2, 32);
        s += __shfl_xor(s, 1, 32);
        if (sl == 0 && m < mrows) {
            dst_ptr[static_cast<size_t>(m0 + m) * dst_stride + dst_col] = fmaf(wpin, sXp[m], s * out05);
        }
    }
#else
    (void)W_p; (void)W_s; (void)W_outer05; (void)W_pin; (void)X_q8; (void)X_sc; (void)X_pin;
    (void)q_in_f32; (void)k_in_f32; (void)v_in_f32; (void)W_sink; (void)W_kdyn; (void)W_vdyn;
    (void)q_out; (void)r_out; (void)g_out; (void)k_out; (void)v_out;
    (void)sinks_out; (void)kdyn_out; (void)vdyn_out;
    (void)M; (void)q_dim; (void)r_dim; (void)kv_dim; (void)ns; (void)ndyn; (void)K;
#endif
}

// Fused SF4_g16 + Exact Col-P WO Skinny GEMV (M <= 16, K <= 4096):
// 32 sub-warps of 8 lanes (32 output rows per CTA!): nb32 = 96 (K=3072) -> 12 EXACT iterations of 8 lanes!
// Grid: ((N + 31) / 32, n_mchunks), Block: 256
template <int MC, bool FUSE_POST, int MAX_K = 3072>
__global__ void __launch_bounds__(256, (MC * MAX_K <= 24576) ? 2 : 1) k_r9700_sf4pin_gemv_wo(
    const uint8_t* __restrict__ W_p,
    const uint8_t* __restrict__ W_s,
    const float* __restrict__ W_outer05,
    const float* __restrict__ W_pin,
    const int8_t* __restrict__ X_q8,
    const float* __restrict__ X_sc,
    const float* __restrict__ X_pin,
    float* __restrict__ oproj_out,
    const float* __restrict__ sconv_w,
    const int32_t* __restrict__ slot_ids,
    uint16_t* __restrict__ hist_visit,
    float* __restrict__ cur_inout,
    float* __restrict__ bsave_out,
    int M, int N, int K) {
#if INK_R9700_DEV
    __shared__ alignas(16) int8_t sXq[MC * MAX_K];
    __shared__ float sXs[MC * (MAX_K >> 5)];
    __shared__ float sXp[MC];
    __shared__ float s_e4m3[256];

    const int tid = threadIdx.x;
    const int sub32 = tid >> 3;
    const int sl = tid & 7;
    const int m0 = blockIdx.y * MC;
    const int mrows = min(MC, M - m0);
    if (mrows <= 0) return;

    const int nb32 = K >> 5;
    {
        const uint4* src = reinterpret_cast<const uint4*>(X_q8 + static_cast<size_t>(m0) * K);
        uint4* dst = reinterpret_cast<uint4*>(sXq);
        const int n16 = (mrows * K) >> 4;
        for (int i = tid; i < n16; i += 256) dst[i] = src[i];
        for (int i = tid; i < mrows * nb32; i += 256) sXs[i] = X_sc[static_cast<size_t>(m0) * nb32 + i];
        if (tid < mrows) sXp[tid] = X_pin[m0 + tid];
        s_e4m3[tid] = e4m3fn_to_f32(static_cast<uint8_t>(tid));
    }
    __syncthreads();

    const int row = blockIdx.x * 32 + sub32;
    if (row >= N) return;

    const uint4* wp16 = reinterpret_cast<const uint4*>(W_p + static_cast<size_t>(row) * (K >> 1));
    const uint16_t* ws2 = reinterpret_cast<const uint16_t*>(W_s + static_cast<size_t>(row) * (K >> 4));
    const float out05 = W_outer05[row];
    const float wpin = W_pin[row];

    float acc[MC];
#pragma unroll
    for (int m = 0; m < MC; ++m) acc[m] = 0.0f;

    for (int blk = sl; blk < nb32; blk += 8) {
        const uint4 w = wp16[blk];
        const uint16_t sp2 = ws2[blk];
        const float s0 = s_e4m3[sp2 & 0xFFu];
        const float s1 = s_e4m3[sp2 >> 8];
        uint32_t d0, d1, d2, d3, d4, d5, d6, d7;
        sf4_u32_to_i8x8_perm(w.x, d0, d1);
        sf4_u32_to_i8x8_perm(w.y, d2, d3);
        sf4_u32_to_i8x8_perm(w.z, d4, d5);
        sf4_u32_to_i8x8_perm(w.w, d6, d7);
#pragma unroll
        for (int m = 0; m < MC; ++m) {
            if (m < mrows) {
                const uint4 a0 = *reinterpret_cast<const uint4*>(sXq + m * K + (blk << 5));
                const uint4 a1 = *reinterpret_cast<const uint4*>(sXq + m * K + (blk << 5) + 16);
                int p0 = sdot4_i32(static_cast<int>(d0), static_cast<int>(a0.x), 0);
                p0 = sdot4_i32(static_cast<int>(d1), static_cast<int>(a0.y), p0);
                p0 = sdot4_i32(static_cast<int>(d2), static_cast<int>(a0.z), p0);
                p0 = sdot4_i32(static_cast<int>(d3), static_cast<int>(a0.w), p0);
                int p1 = sdot4_i32(static_cast<int>(d4), static_cast<int>(a1.x), 0);
                p1 = sdot4_i32(static_cast<int>(d5), static_cast<int>(a1.y), p1);
                p1 = sdot4_i32(static_cast<int>(d6), static_cast<int>(a1.z), p1);
                p1 = sdot4_i32(static_cast<int>(d7), static_cast<int>(a1.w), p1);
                acc[m] = fmaf(static_cast<float>(p0) * s0 + static_cast<float>(p1) * s1, sXs[m * nb32 + blk], acc[m]);
            }
        }
    }

    float4 sw4 = make_float4(0, 0, 0, 0);
    if constexpr (FUSE_POST) {
        if (sl == 0) sw4 = *reinterpret_cast<const float4*>(sconv_w + static_cast<size_t>(row) * 4);
    }

#pragma unroll
    for (int m = 0; m < MC; ++m) {
        float s = acc[m];
        s += __shfl_xor(s, 4, 32);
        s += __shfl_xor(s, 2, 32);
        s += __shfl_xor(s, 1, 32);
        if (sl == 0 && m < mrows) {
            const int gm = m0 + m;
            const float x0 = fmaf(wpin, sXp[m], s * out05);
            if constexpr (FUSE_POST) {
                const int slot = slot_ids[gm];
                uint16_t* h = hist_visit + static_cast<size_t>(slot) * 3 * N + row;
                const uint16_t b0 = h[0], b1 = h[N], b2 = h[2 * N];
                const float h0 = bf16_to_f32(b0);
                const float h1 = bf16_to_f32(b1);
                const float h2 = bf16_to_f32(b2);
                const float y = (x0 + sw4.x * h0 + sw4.y * h1 + sw4.z * h2 + sw4.w * x0) * 0.44721359549995793f;
                h[0] = b1;
                h[N] = b2;
                h[2 * N] = strata::inkling2::hip::f32_to_bf16(x0);
                const size_t idx = static_cast<size_t>(gm) * N + row;
                if (bsave_out != nullptr) {
                    bsave_out[idx] = cur_inout[idx];
                    cur_inout[idx] = y;
                } else {
                    cur_inout[idx] += y;
                }
            } else {
                oproj_out[static_cast<size_t>(gm) * N + row] = x0;
            }
        }
    }
#else
    (void)W_p; (void)W_s; (void)W_outer05; (void)W_pin; (void)X_q8; (void)X_sc; (void)X_pin;
    (void)oproj_out; (void)sconv_w; (void)slot_ids; (void)hist_visit; (void)cur_inout; (void)bsave_out;
    (void)M; (void)N; (void)K;
#endif
}

// =================================================================================================
// 1c. MSE-Clipped Uniform INT4_g32 + Exact Col-P Trunk on Non-Tapped gate_attn / wv_dv / wo_ud
//     Keeps wq_du, wr_du, wk_dv in Q8_g32 everywhere (preserving KLD & DFlash 2 acceptance!) while
//     halving gate_attn + wv_dv + wo_ud weight bytes with 8-op shift-mask nibble unpack & 0% tail!
// =================================================================================================
struct Q4PinMatrix {
    GpuBuffer d_q4;    // uint8_t[N, K / 2] (byte l in 16B group holds lo=q[l], hi=q[l+16] in two's complement [-8..7])
    GpuBuffer d_sc;    // half_t[N, K / 32] (MSE-optimal group scale)
    GpuBuffer d_pin;   // float[N] (exact FP32 weight at pin_col, or 0)
    int N = 0;
    int K = 0;
    int pin_col = -1;
    bool ready = false;

    void release() noexcept {
        free_gpu_buffer(d_q4);
        free_gpu_buffer(d_sc);
        free_gpu_buffer(d_pin);
        N = K = 0;
        pin_col = -1;
        ready = false;
    }

    size_t bytes() const noexcept { return d_q4.bytes + d_sc.bytes + d_pin.bytes; }
};

// Grid: (N,), Block: 256 (8 waves = 8 groups of 32 per iteration; 5-point MSE scale search)
__global__ void __launch_bounds__(256) k_r9700_quant_bf16_to_q4_pin(
    const uint16_t* __restrict__ W_bf16,
    uint8_t* __restrict__ W_q4,
    half_t* __restrict__ W_sc,
    float* __restrict__ W_pin,
    int N, int K, int pin_col) {
#if INK_R9700_DEV
    const int n = blockIdx.x;
    if (n >= N) return;
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int nb32 = K >> 5;
    const uint16_t* row = W_bf16 + static_cast<size_t>(n) * K;
    if (tid == 0) {
        W_pin[n] = (pin_col >= 0 && pin_col < K) ? bf16_to_f32(row[pin_col]) : 0.0f;
    }
    for (int b = wave; b < nb32; b += 8) {
        const int col = (b << 5) + lane;
        const float v = (col == pin_col) ? 0.0f : bf16_to_f32(row[col]);
        const float max_p = fmaxf(0.0f, wave32_max(v));
        const float max_n = fmaxf(0.0f, wave32_max(-v));
        const float sc0 = fmaxf(max_p * (1.0f / 7.0f), max_n * (1.0f / 8.0f));
        float best_sc = 0.0f;
        if (sc0 > 0.0f) {
            float best_err = 1e30f;
            constexpr float kClips[5] = {0.85f, 0.89f, 0.93f, 0.965f, 1.00f};
#pragma unroll
            for (int ci = 0; ci < 5; ++ci) {
                const float sc_c = static_cast<float>(static_cast<half_t>(sc0 * kClips[ci]));
                if (sc_c <= 0.0f) continue;
                const float inv_c = 1.0f / sc_c;
                int qc = __float2int_rn(v * inv_c);
                qc = qc < -8 ? -8 : (qc > 7 ? 7 : qc);
                const float df = v - static_cast<float>(qc) * sc_c;
                const float mse = wave32_sum(df * df);
                if (mse < best_err) { best_err = mse; best_sc = sc_c; }
            }
        }
        const float inv = (best_sc > 0.0f) ? (1.0f / best_sc) : 0.0f;
        int q = __float2int_rn(v * inv);
        q = q < -8 ? -8 : (q > 7 ? 7 : q);
        const int q_hi = __shfl_down(q, 16, 32);
        if (lane < 16) {
            W_q4[static_cast<size_t>(n) * (K >> 1) + (b << 4) + lane] =
                static_cast<uint8_t>((q & 0xFu) | ((q_hi & 0xFu) << 4));
        }
        if (lane == 0) W_sc[static_cast<size_t>(n) * nb32 + b] = static_cast<half_t>(best_sc);
    }
#else
    (void)W_bf16; (void)W_q4; (void)W_sc; (void)W_pin; (void)N; (void)K; (void)pin_col;
#endif
}

// Hybrid Q8(wq, wr, wk) + Q4(gate_attn, wv) + FP32(sinks, kdyn, vdyn) Skinny GEMV (M <= 16, K = 2304):
//   Blocks [0, q8_qr_blks):                      wq_du + wr_du (Q8, 16 rows/CTA, in_sel = 0)
//   Blocks [q8_qr_blks, q8_blks):                wk_dv         (Q8, 16 rows/CTA, in_sel = THREE_IN ? 1 : 0)
//   Blocks [q8_blks, q8_blks + q4_g_blks):       gate_attn     (Q4, 32 rows/CTA, in_sel = 0)
//   Blocks [q8_blks + q4_g_blks, main_blks):     wv_dv         (Q4, 32 rows/CTA, in_sel = THREE_IN ? 2 : 0)
//   Blocks [main_blks, ...):                     sinks + k_dyn + v_dyn (exact FP32, 8 rows/CTA)
template <int MC, bool THREE_IN>
__global__ void __launch_bounds__(256, (MC <= 8) ? 2 : 1) k_r9700_q8q4pin_gemv_qkvrg(
    const int8_t* __restrict__ W_q8,       // q8_qkvrg [tot_n, K]
    const half_t* __restrict__ W_q8_sc,    // [tot_n, K/32]
    const float* __restrict__ W_q8_pin,    // [tot_n]
    const uint8_t* __restrict__ W_gv_q4,   // q4_gv [q_dim + kv_dim, K/2]
    const half_t* __restrict__ W_gv_sc,    // [q_dim + kv_dim, K/32]
    const float* __restrict__ W_gv_pin,    // [q_dim + kv_dim]
    const int8_t* __restrict__ X_q8,
    const float* __restrict__ X_sc,
    const float* __restrict__ X_pin,
    const float* __restrict__ q_in_f32,
    const float* __restrict__ k_in_f32,
    const float* __restrict__ v_in_f32,
    const float* __restrict__ W_sink,
    const float* __restrict__ W_kdyn,
    const float* __restrict__ W_vdyn,
    float* __restrict__ q_out,
    float* __restrict__ r_out,
    float* __restrict__ g_out,
    float* __restrict__ k_out,
    float* __restrict__ v_out,
    float* __restrict__ sinks_out,
    float* __restrict__ kdyn_out,
    float* __restrict__ vdyn_out,
    int M, int q_dim, int r_dim, int kv_dim, int ns, int ndyn, int K) {
#if INK_R9700_DEV
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int m0 = blockIdx.y * MC;
    const int mrows = min(MC, M - m0);
    if (mrows <= 0) return;

    const int qr_n = q_dim + r_dim;
    const int qrg_n = 2 * q_dim + r_dim;
    const int q8_qr_blks = (qr_n + 15) >> 4;
    const int q8_k_blks  = (kv_dim + 15) >> 4;
    const int q8_blks    = q8_qr_blks + q8_k_blks;
    const int q4_g_blks  = (q_dim + 31) >> 5;
    const int q4_v_blks  = (kv_dim + 31) >> 5;
    const int main_blks  = q8_blks + q4_g_blks + q4_v_blks;
    const int bx = static_cast<int>(blockIdx.x);

    if (bx >= main_blks) {
        const int aux = (bx - main_blks) * 8 + wave;
        if (aux >= ns + 2 * ndyn) return;
        const float* w_f32 = nullptr;
        const float* x_f32 = nullptr;
        float* y_f32 = nullptr;
        int out_stride = 0, out_col = 0;
        if (aux < ns) {
            if (!W_sink || !sinks_out) return;
            out_col = aux; out_stride = ns;
            w_f32 = W_sink + static_cast<size_t>(out_col) * K;
            x_f32 = q_in_f32; y_f32 = sinks_out;
        } else if (aux < ns + ndyn) {
            if (!W_kdyn || !kdyn_out) return;
            out_col = aux - ns; out_stride = ndyn;
            w_f32 = W_kdyn + static_cast<size_t>(out_col) * K;
            x_f32 = THREE_IN ? k_in_f32 : q_in_f32; y_f32 = kdyn_out;
        } else {
            if (!W_vdyn || !vdyn_out) return;
            out_col = aux - (ns + ndyn); out_stride = ndyn;
            w_f32 = W_vdyn + static_cast<size_t>(out_col) * K;
            x_f32 = THREE_IN ? v_in_f32 : q_in_f32; y_f32 = vdyn_out;
        }
        const int k4 = K >> 2;
        const float4* w4 = reinterpret_cast<const float4*>(w_f32);
        float acc[MC];
#pragma unroll
        for (int m = 0; m < MC; ++m) acc[m] = 0.0f;
        for (int i = lane; i < k4; i += 32) {
            const float4 wv = w4[i];
#pragma unroll
            for (int m = 0; m < MC; ++m) {
                if (m < mrows) {
                    const float4 xv = reinterpret_cast<const float4*>(x_f32 + static_cast<size_t>(m0 + m) * K)[i];
                    acc[m] = fmaf(wv.x, xv.x, fmaf(wv.y, xv.y, fmaf(wv.z, xv.z, fmaf(wv.w, xv.w, acc[m]))));
                }
            }
        }
#pragma unroll
        for (int m = 0; m < MC; ++m) {
            const float s = wave32_sum(acc[m]);
            if (lane == 0 && m < mrows) y_f32[static_cast<size_t>(m0 + m) * out_stride + out_col] = s;
        }
        return;
    }

    __shared__ alignas(16) int8_t sXq[MC * 2304];
    __shared__ float sXs[MC * 72];
    __shared__ float sXp[MC];

    const bool is_q4 = (bx >= q8_blks);
    int in_sel = 0;
    if constexpr (THREE_IN) {
        if (!is_q4 && bx >= q8_qr_blks) in_sel = 1;
        else if (is_q4 && bx >= q8_blks + q4_g_blks) in_sel = 2;
    }
    const int nb32 = K >> 5;
    const size_t x_row0 = static_cast<size_t>(in_sel * M + m0);
    const float sc_mul = is_q4 ? 0.0625f : 1.0f;
    {
        const uint4* src = reinterpret_cast<const uint4*>(X_q8 + x_row0 * K);
        uint4* dst = reinterpret_cast<uint4*>(sXq);
        const int n16 = (mrows * K) >> 4;
        for (int i = tid; i < n16; i += 256) dst[i] = src[i];
        for (int i = tid; i < mrows * nb32; i += 256) sXs[i] = X_sc[x_row0 * nb32 + i] * sc_mul;
        if (tid < mrows) sXp[tid] = X_pin[x_row0 + tid];
    }
    __syncthreads();

    if (!is_q4) {
        const int sub16 = tid >> 4;
        const int sl = tid & 15;
        int w_row = 0, dst_stride = 0, dst_col = 0;
        float* dst_ptr = nullptr;
        if (bx < q8_qr_blks) {
            const int r = bx * 16 + sub16;
            if (r >= qr_n) return;
            w_row = r;
            if (r < q_dim) { dst_ptr = q_out; dst_stride = q_dim; dst_col = r; }
            else { dst_ptr = r_out; dst_stride = r_dim; dst_col = r - q_dim; }
        } else {
            const int r = (bx - q8_qr_blks) * 16 + sub16;
            if (r >= kv_dim) return;
            w_row = qrg_n + r;
            dst_ptr = k_out; dst_stride = kv_dim; dst_col = r;
        }
        const uint4* w16 = reinterpret_cast<const uint4*>(W_q8 + static_cast<size_t>(w_row) * K);
        const half_t* wsc = W_q8_sc + static_cast<size_t>(w_row) * nb32;
        const float wpin = W_q8_pin[w_row];
        float acc[MC];
#pragma unroll
        for (int m = 0; m < MC; ++m) acc[m] = 0.0f;
        const int nc16 = K >> 4;
        for (int c = sl; c < nc16; c += 16) {
            const uint4 w = w16[c];
            const int b = c >> 1;
            const float ws = static_cast<float>(wsc[b]);
#pragma unroll
            for (int m = 0; m < MC; ++m) {
                if (m < mrows) {
                    const uint4 a = *reinterpret_cast<const uint4*>(sXq + m * K + (c << 4));
                    int p = sdot4_i32(static_cast<int>(w.x), static_cast<int>(a.x), 0);
                    p = sdot4_i32(static_cast<int>(w.y), static_cast<int>(a.y), p);
                    p = sdot4_i32(static_cast<int>(w.z), static_cast<int>(a.z), p);
                    p = sdot4_i32(static_cast<int>(w.w), static_cast<int>(a.w), p);
                    acc[m] = fmaf(static_cast<float>(p), ws * sXs[m * nb32 + b], acc[m]);
                }
            }
        }
#pragma unroll
        for (int m = 0; m < MC; ++m) {
            float s = acc[m];
            s += __shfl_xor(s, 8, 32);
            s += __shfl_xor(s, 4, 32);
            s += __shfl_xor(s, 2, 32);
            s += __shfl_xor(s, 1, 32);
            if (sl == 0 && m < mrows) dst_ptr[static_cast<size_t>(m0 + m) * dst_stride + dst_col] = fmaf(wpin, sXp[m], s);
        }
    } else {
        const int sub32 = tid >> 3;
        const int sl = tid & 7;
        int w_row = 0, dst_stride = 0, dst_col = 0;
        float* dst_ptr = nullptr;
        if (bx < q8_blks + q4_g_blks) {
            const int r = (bx - q8_blks) * 32 + sub32;
            if (r >= q_dim) return;
            w_row = r;
            dst_ptr = g_out; dst_stride = q_dim; dst_col = r;
        } else {
            const int r = (bx - q8_blks - q4_g_blks) * 32 + sub32;
            if (r >= kv_dim) return;
            w_row = q_dim + r;
            dst_ptr = v_out; dst_stride = kv_dim; dst_col = r;
        }
        const uint4* wp16 = reinterpret_cast<const uint4*>(W_gv_q4 + static_cast<size_t>(w_row) * (K >> 1));
        const half_t* wsc = W_gv_sc + static_cast<size_t>(w_row) * nb32;
        const float wpin = W_gv_pin[w_row];
        float acc[MC];
#pragma unroll
        for (int m = 0; m < MC; ++m) acc[m] = 0.0f;
        for (int blk = sl; blk < nb32; blk += 8) {
            const uint4 w = wp16[blk];
            const float ws = static_cast<float>(wsc[blk]);
            const int d0 = static_cast<int>((w.x << 4) & 0xF0F0F0F0u);
            const int d1 = static_cast<int>((w.y << 4) & 0xF0F0F0F0u);
            const int d2 = static_cast<int>((w.z << 4) & 0xF0F0F0F0u);
            const int d3 = static_cast<int>((w.w << 4) & 0xF0F0F0F0u);
            const int d4 = static_cast<int>(w.x & 0xF0F0F0F0u);
            const int d5 = static_cast<int>(w.y & 0xF0F0F0F0u);
            const int d6 = static_cast<int>(w.z & 0xF0F0F0F0u);
            const int d7 = static_cast<int>(w.w & 0xF0F0F0F0u);
#pragma unroll
            for (int m = 0; m < MC; ++m) {
                if (m < mrows) {
                    const uint4 a0 = *reinterpret_cast<const uint4*>(sXq + m * K + (blk << 5));
                    const uint4 a1 = *reinterpret_cast<const uint4*>(sXq + m * K + (blk << 5) + 16);
                    int p = sdot4_i32(d0, static_cast<int>(a0.x), 0);
                    p = sdot4_i32(d1, static_cast<int>(a0.y), p);
                    p = sdot4_i32(d2, static_cast<int>(a0.z), p);
                    p = sdot4_i32(d3, static_cast<int>(a0.w), p);
                    p = sdot4_i32(d4, static_cast<int>(a1.x), p);
                    p = sdot4_i32(d5, static_cast<int>(a1.y), p);
                    p = sdot4_i32(d6, static_cast<int>(a1.z), p);
                    p = sdot4_i32(d7, static_cast<int>(a1.w), p);
                    acc[m] = fmaf(static_cast<float>(p), ws * sXs[m * nb32 + blk], acc[m]);
                }
            }
        }
#pragma unroll
        for (int m = 0; m < MC; ++m) {
            float s = acc[m];
            s += __shfl_xor(s, 4, 32);
            s += __shfl_xor(s, 2, 32);
            s += __shfl_xor(s, 1, 32);
            if (sl == 0 && m < mrows) dst_ptr[static_cast<size_t>(m0 + m) * dst_stride + dst_col] = fmaf(wpin, sXp[m], s);
        }
    }
#else
    (void)W_q8; (void)W_q8_sc; (void)W_q8_pin; (void)W_gv_q4; (void)W_gv_sc; (void)W_gv_pin;
    (void)X_q8; (void)X_sc; (void)X_pin; (void)q_in_f32; (void)k_in_f32; (void)v_in_f32;
    (void)W_sink; (void)W_kdyn; (void)W_vdyn;
    (void)q_out; (void)r_out; (void)g_out; (void)k_out; (void)v_out;
    (void)sinks_out; (void)kdyn_out; (void)vdyn_out;
    (void)M; (void)q_dim; (void)r_dim; (void)kv_dim; (void)ns; (void)ndyn; (void)K;
#endif
}

// Mixed Q8 (wq/wr/wk/wv) + Q4_g32 (gate_attn ONLY, sigmoid-saturated!) Skinny GEMV:
// Grid: ((q_dim+r_dim+15)/16 + (kv_dim+15)/16 + (kv_dim+15)/16 + (q_dim+31)/32 + (ns+2*ndyn+7)/8, n_mchunks), Block: 256
template <int MC, bool THREE_IN>
__global__ void __launch_bounds__(256, (MC <= 8) ? 2 : 1) k_r9700_q8q4g_gemv_qkvrg(
    const int8_t* __restrict__ W_q8,
    const half_t* __restrict__ W_q8_sc,
    const float* __restrict__ W_q8_pin,
    const uint8_t* __restrict__ W_ga_q4,
    const half_t* __restrict__ W_ga_sc,
    const float* __restrict__ W_ga_pin,
    const int8_t* __restrict__ X_q8,
    const float* __restrict__ X_sc,
    const float* __restrict__ X_pin,
    const float* __restrict__ q_in_f32,
    const float* __restrict__ k_in_f32,
    const float* __restrict__ v_in_f32,
    const float* __restrict__ W_sink,
    const float* __restrict__ W_kdyn,
    const float* __restrict__ W_vdyn,
    float* __restrict__ q_out,
    float* __restrict__ r_out,
    float* __restrict__ g_out,
    float* __restrict__ k_out,
    float* __restrict__ v_out,
    float* __restrict__ sinks_out,
    float* __restrict__ kdyn_out,
    float* __restrict__ vdyn_out,
    int M, int q_dim, int r_dim, int kv_dim, int ns, int ndyn, int K) {
#if INK_R9700_DEV
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int m0 = blockIdx.y * MC;
    const int mrows = min(MC, M - m0);
    if (mrows <= 0) return;

    const int qr_n = q_dim + r_dim;
    const int qrg_n = 2 * q_dim + r_dim;
    const int q8_qr_blks = (qr_n + 15) >> 4;
    const int q8_k_blks  = (kv_dim + 15) >> 4;
    const int q8_v_blks  = (kv_dim + 15) >> 4;
    const int q8_blks    = q8_qr_blks + q8_k_blks + q8_v_blks;
    const int q4_g_blks  = (q_dim + 31) >> 5;
    const int main_blks  = q8_blks + q4_g_blks;
    const int bx = static_cast<int>(blockIdx.x);

    if (bx >= main_blks) {
        const int aux = (bx - main_blks) * 8 + wave;
        if (aux >= ns + 2 * ndyn) return;
        const float* w_f32 = nullptr;
        const float* x_f32 = nullptr;
        float* y_f32 = nullptr;
        int out_stride = 0, out_col = 0;
        if (aux < ns) {
            if (!W_sink || !sinks_out) return;
            out_col = aux; out_stride = ns;
            w_f32 = W_sink + static_cast<size_t>(out_col) * K;
            x_f32 = q_in_f32; y_f32 = sinks_out;
        } else if (aux < ns + ndyn) {
            if (!W_kdyn || !kdyn_out) return;
            out_col = aux - ns; out_stride = ndyn;
            w_f32 = W_kdyn + static_cast<size_t>(out_col) * K;
            x_f32 = THREE_IN ? k_in_f32 : q_in_f32; y_f32 = kdyn_out;
        } else {
            if (!W_vdyn || !vdyn_out) return;
            out_col = aux - (ns + ndyn); out_stride = ndyn;
            w_f32 = W_vdyn + static_cast<size_t>(out_col) * K;
            x_f32 = THREE_IN ? v_in_f32 : q_in_f32; y_f32 = vdyn_out;
        }
        const int k4 = K >> 2;
        const float4* w4 = reinterpret_cast<const float4*>(w_f32);
        float acc[MC];
#pragma unroll
        for (int m = 0; m < MC; ++m) acc[m] = 0.0f;
        for (int i = lane; i < k4; i += 32) {
            const float4 wv = w4[i];
#pragma unroll
            for (int m = 0; m < MC; ++m) {
                if (m < mrows) {
                    const float4 xv = reinterpret_cast<const float4*>(x_f32 + static_cast<size_t>(m0 + m) * K)[i];
                    acc[m] = fmaf(wv.x, xv.x, fmaf(wv.y, xv.y, fmaf(wv.z, xv.z, fmaf(wv.w, xv.w, acc[m]))));
                }
            }
        }
#pragma unroll
        for (int m = 0; m < MC; ++m) {
            const float s = wave32_sum(acc[m]);
            if (lane == 0 && m < mrows) y_f32[static_cast<size_t>(m0 + m) * out_stride + out_col] = s;
        }
        return;
    }

    __shared__ alignas(16) int8_t sXq[MC * 2304];
    __shared__ float sXs[MC * 72];
    __shared__ float sXp[MC];

    const bool is_q4 = (bx >= q8_blks);
    int in_sel = 0;
    if constexpr (THREE_IN) {
        if (!is_q4) {
            if (bx >= q8_qr_blks + q8_k_blks) in_sel = 2;
            else if (bx >= q8_qr_blks) in_sel = 1;
        }
    }
    const int nb32 = K >> 5;
    const size_t x_row0 = static_cast<size_t>(in_sel * M + m0);
    const float sc_mul = is_q4 ? 0.0625f : 1.0f;
    {
        const uint4* src = reinterpret_cast<const uint4*>(X_q8 + x_row0 * K);
        uint4* dst = reinterpret_cast<uint4*>(sXq);
        const int n16 = (mrows * K) >> 4;
        for (int i = tid; i < n16; i += 256) dst[i] = src[i];
        for (int i = tid; i < mrows * nb32; i += 256) sXs[i] = X_sc[x_row0 * nb32 + i] * sc_mul;
        if (tid < mrows) sXp[tid] = X_pin[x_row0 + tid];
    }
    __syncthreads();

    if (!is_q4) {
        const int sub16 = tid >> 4;
        const int sl = tid & 15;
        int w_row = 0, dst_stride = 0, dst_col = 0;
        float* dst_ptr = nullptr;
        if (bx < q8_qr_blks) {
            const int r = bx * 16 + sub16;
            if (r >= qr_n) return;
            w_row = r;
            if (r < q_dim) { dst_ptr = q_out; dst_stride = q_dim; dst_col = r; }
            else { dst_ptr = r_out; dst_stride = r_dim; dst_col = r - q_dim; }
        } else if (bx < q8_qr_blks + q8_k_blks) {
            const int r = (bx - q8_qr_blks) * 16 + sub16;
            if (r >= kv_dim) return;
            w_row = qrg_n + r;
            dst_ptr = k_out; dst_stride = kv_dim; dst_col = r;
        } else {
            const int r = (bx - q8_qr_blks - q8_k_blks) * 16 + sub16;
            if (r >= kv_dim) return;
            w_row = qrg_n + kv_dim + r;
            dst_ptr = v_out; dst_stride = kv_dim; dst_col = r;
        }
        const uint4* w16 = reinterpret_cast<const uint4*>(W_q8 + static_cast<size_t>(w_row) * K);
        const half_t* wsc = W_q8_sc + static_cast<size_t>(w_row) * nb32;
        const float wpin = W_q8_pin[w_row];
        float acc[MC];
#pragma unroll
        for (int m = 0; m < MC; ++m) acc[m] = 0.0f;
        const int nc16 = K >> 4;
        for (int c = sl; c < nc16; c += 16) {
            const uint4 w = w16[c];
            const int b = c >> 1;
            const float ws = static_cast<float>(wsc[b]);
#pragma unroll
            for (int m = 0; m < MC; ++m) {
                if (m < mrows) {
                    const uint4 a = *reinterpret_cast<const uint4*>(sXq + m * K + (c << 4));
                    int p = sdot4_i32(static_cast<int>(w.x), static_cast<int>(a.x), 0);
                    p = sdot4_i32(static_cast<int>(w.y), static_cast<int>(a.y), p);
                    p = sdot4_i32(static_cast<int>(w.z), static_cast<int>(a.z), p);
                    p = sdot4_i32(static_cast<int>(w.w), static_cast<int>(a.w), p);
                    acc[m] = fmaf(static_cast<float>(p), ws * sXs[m * nb32 + b], acc[m]);
                }
            }
        }
#pragma unroll
        for (int m = 0; m < MC; ++m) {
            float s = acc[m];
            s += __shfl_xor(s, 8, 32);
            s += __shfl_xor(s, 4, 32);
            s += __shfl_xor(s, 2, 32);
            s += __shfl_xor(s, 1, 32);
            if (sl == 0 && m < mrows) dst_ptr[static_cast<size_t>(m0 + m) * dst_stride + dst_col] = fmaf(wpin, sXp[m], s);
        }
    } else {
        const int sub32 = tid >> 3;
        const int sl = tid & 7;
        const int r = (bx - q8_blks) * 32 + sub32;
        if (r >= q_dim) return;
        const uint4* wp16 = reinterpret_cast<const uint4*>(W_ga_q4 + static_cast<size_t>(r) * (K >> 1));
        const half_t* wsc = W_ga_sc + static_cast<size_t>(r) * nb32;
        const float wpin = W_ga_pin[r];
        float acc[MC];
#pragma unroll
        for (int m = 0; m < MC; ++m) acc[m] = 0.0f;
        for (int blk = sl; blk < nb32; blk += 8) {
            const uint4 w = wp16[blk];
            const float ws = static_cast<float>(wsc[blk]);
            const int d0 = static_cast<int>((w.x << 4) & 0xF0F0F0F0u);
            const int d1 = static_cast<int>((w.y << 4) & 0xF0F0F0F0u);
            const int d2 = static_cast<int>((w.z << 4) & 0xF0F0F0F0u);
            const int d3 = static_cast<int>((w.w << 4) & 0xF0F0F0F0u);
            const int d4 = static_cast<int>(w.x & 0xF0F0F0F0u);
            const int d5 = static_cast<int>(w.y & 0xF0F0F0F0u);
            const int d6 = static_cast<int>(w.z & 0xF0F0F0F0u);
            const int d7 = static_cast<int>(w.w & 0xF0F0F0F0u);
#pragma unroll
            for (int m = 0; m < MC; ++m) {
                if (m < mrows) {
                    const uint4 a0 = *reinterpret_cast<const uint4*>(sXq + m * K + (blk << 5));
                    const uint4 a1 = *reinterpret_cast<const uint4*>(sXq + m * K + (blk << 5) + 16);
                    int p = sdot4_i32(d0, static_cast<int>(a0.x), 0);
                    p = sdot4_i32(d1, static_cast<int>(a0.y), p);
                    p = sdot4_i32(d2, static_cast<int>(a0.z), p);
                    p = sdot4_i32(d3, static_cast<int>(a0.w), p);
                    p = sdot4_i32(d4, static_cast<int>(a1.x), p);
                    p = sdot4_i32(d5, static_cast<int>(a1.y), p);
                    p = sdot4_i32(d6, static_cast<int>(a1.z), p);
                    p = sdot4_i32(d7, static_cast<int>(a1.w), p);
                    acc[m] = fmaf(static_cast<float>(p), ws * sXs[m * nb32 + blk], acc[m]);
                }
            }
        }
#pragma unroll
        for (int m = 0; m < MC; ++m) {
            float s = acc[m];
            s += __shfl_xor(s, 4, 32);
            s += __shfl_xor(s, 2, 32);
            s += __shfl_xor(s, 1, 32);
            if (sl == 0 && m < mrows) g_out[static_cast<size_t>(m0 + m) * q_dim + r] = fmaf(wpin, sXp[m], s);
        }
    }
#else
    (void)W_q8; (void)W_q8_sc; (void)W_q8_pin; (void)W_ga_q4; (void)W_ga_sc; (void)W_ga_pin;
    (void)X_q8; (void)X_sc; (void)X_pin; (void)q_in_f32; (void)k_in_f32; (void)v_in_f32;
    (void)W_sink; (void)W_kdyn; (void)W_vdyn;
    (void)q_out; (void)r_out; (void)g_out; (void)k_out; (void)v_out;
    (void)sinks_out; (void)kdyn_out; (void)vdyn_out;
    (void)M; (void)q_dim; (void)r_dim; (void)kv_dim; (void)ns; (void)ndyn; (void)K;
#endif
}

// Fused Q4_g32 WO Skinny GEMV (M <= 16, K <= 4096): 32 sub-warps of 8 lanes (32 rows/CTA, 0% tail waste on K=3072!)
// Grid: ((N + 31) / 32, n_mchunks), Block: 256
template <int MC, bool FUSE_POST, int MAX_K = 3072>
__global__ void __launch_bounds__(256, (MC * MAX_K <= 24576) ? 2 : 1) k_r9700_q4pin_gemv_wo(
    const uint8_t* __restrict__ W_q4,
    const half_t* __restrict__ W_sc,
    const float* __restrict__ W_pin,
    const int8_t* __restrict__ X_q8,
    const float* __restrict__ X_sc,
    const float* __restrict__ X_pin,
    float* __restrict__ oproj_out,
    const float* __restrict__ sconv_w,
    const int32_t* __restrict__ slot_ids,
    uint16_t* __restrict__ hist_visit,
    float* __restrict__ cur_inout,
    float* __restrict__ bsave_out,
    int M, int N, int K) {
#if INK_R9700_DEV
    __shared__ alignas(16) int8_t sXq[MC * MAX_K];
    __shared__ float sXs[MC * (MAX_K >> 5)];
    __shared__ float sXp[MC];

    const int tid = threadIdx.x;
    const int sub32 = tid >> 3;
    const int sl = tid & 7;
    const int m0 = blockIdx.y * MC;
    const int mrows = min(MC, M - m0);
    if (mrows <= 0) return;

    const int nb32 = K >> 5;
    {
        const uint4* src = reinterpret_cast<const uint4*>(X_q8 + static_cast<size_t>(m0) * K);
        uint4* dst = reinterpret_cast<uint4*>(sXq);
        const int n16 = (mrows * K) >> 4;
        for (int i = tid; i < n16; i += 256) dst[i] = src[i];
        for (int i = tid; i < mrows * nb32; i += 256) sXs[i] = X_sc[static_cast<size_t>(m0) * nb32 + i] * 0.0625f;
        if (tid < mrows) sXp[tid] = X_pin[m0 + tid];
    }
    __syncthreads();

    const int row = blockIdx.x * 32 + sub32;
    if (row >= N) return;

    const uint4* wp16 = reinterpret_cast<const uint4*>(W_q4 + static_cast<size_t>(row) * (K >> 1));
    const half_t* wsc = W_sc + static_cast<size_t>(row) * nb32;
    const float wpin = W_pin[row];

    float acc[MC];
#pragma unroll
    for (int m = 0; m < MC; ++m) acc[m] = 0.0f;

    for (int blk = sl; blk < nb32; blk += 8) {
        const uint4 w = wp16[blk];
        const float ws = static_cast<float>(wsc[blk]);
        const int d0 = static_cast<int>((w.x << 4) & 0xF0F0F0F0u);
        const int d1 = static_cast<int>((w.y << 4) & 0xF0F0F0F0u);
        const int d2 = static_cast<int>((w.z << 4) & 0xF0F0F0F0u);
        const int d3 = static_cast<int>((w.w << 4) & 0xF0F0F0F0u);
        const int d4 = static_cast<int>(w.x & 0xF0F0F0F0u);
        const int d5 = static_cast<int>(w.y & 0xF0F0F0F0u);
        const int d6 = static_cast<int>(w.z & 0xF0F0F0F0u);
        const int d7 = static_cast<int>(w.w & 0xF0F0F0F0u);
#pragma unroll
        for (int m = 0; m < MC; ++m) {
            if (m < mrows) {
                const uint4 a0 = *reinterpret_cast<const uint4*>(sXq + m * K + (blk << 5));
                const uint4 a1 = *reinterpret_cast<const uint4*>(sXq + m * K + (blk << 5) + 16);
                int p = sdot4_i32(d0, static_cast<int>(a0.x), 0);
                p = sdot4_i32(d1, static_cast<int>(a0.y), p);
                p = sdot4_i32(d2, static_cast<int>(a0.z), p);
                p = sdot4_i32(d3, static_cast<int>(a0.w), p);
                p = sdot4_i32(d4, static_cast<int>(a1.x), p);
                p = sdot4_i32(d5, static_cast<int>(a1.y), p);
                p = sdot4_i32(d6, static_cast<int>(a1.z), p);
                p = sdot4_i32(d7, static_cast<int>(a1.w), p);
                acc[m] = fmaf(static_cast<float>(p), ws * sXs[m * nb32 + blk], acc[m]);
            }
        }
    }

    float4 sw4 = make_float4(0, 0, 0, 0);
    if constexpr (FUSE_POST) {
        if (sl == 0) sw4 = *reinterpret_cast<const float4*>(sconv_w + static_cast<size_t>(row) * 4);
    }

#pragma unroll
    for (int m = 0; m < MC; ++m) {
        float s = acc[m];
        s += __shfl_xor(s, 4, 32);
        s += __shfl_xor(s, 2, 32);
        s += __shfl_xor(s, 1, 32);
        if (sl == 0 && m < mrows) {
            const int gm = m0 + m;
            const float x0 = fmaf(wpin, sXp[m], s);
            if constexpr (FUSE_POST) {
                const int slot = slot_ids[gm];
                uint16_t* h = hist_visit + static_cast<size_t>(slot) * 3 * N + row;
                const uint16_t b0 = h[0], b1 = h[N], b2 = h[2 * N];
                const float h0 = bf16_to_f32(b0);
                const float h1 = bf16_to_f32(b1);
                const float h2 = bf16_to_f32(b2);
                const float y = (x0 + sw4.x * h0 + sw4.y * h1 + sw4.z * h2 + sw4.w * x0) * 0.44721359549995793f;
                h[0] = b1;
                h[N] = b2;
                h[2 * N] = strata::inkling2::hip::f32_to_bf16(x0);
                const size_t idx = static_cast<size_t>(gm) * N + row;
                if (bsave_out != nullptr) {
                    bsave_out[idx] = cur_inout[idx];
                    cur_inout[idx] = y;
                } else {
                    cur_inout[idx] += y;
                }
            } else {
                oproj_out[static_cast<size_t>(gm) * N + row] = x0;
            }
        }
    }
#else
    (void)W_q4; (void)W_sc; (void)W_pin; (void)X_q8; (void)X_sc; (void)X_pin;
    (void)oproj_out; (void)sconv_w; (void)slot_ids; (void)hist_visit; (void)cur_inout; (void)bsave_out;
    (void)M; (void)N; (void)K;
#endif
}

// Single-Launch Multi-Channel RMSNorm + Optional FP32 Out + Q8_pin / FP16 Quantization (D <= 4096):
//   MODE == 0: writes dst_f32.p[ch] (if non-null) + X_q8 / X_sc / X_pin
//   MODE == 1: writes dst_f32.p[ch] (if non-null) + dst_f16 (for N_CH == 1 MX8 MoE)
// Grid: (N_CH, M), Block: 256 (MODE: 0 = Q8_pin only, 1 = FP16 only, 2 = BOTH Q8_pin and FP16!)
template <int N_CH, int MODE = 0>
__global__ void __launch_bounds__(256) k_r9700_rms_norm_quant_q8pin(
    strata::inkling2::hip::FPtr3 src_p,
    strata::inkling2::hip::FPtr3 nw_p,
    strata::inkling2::hip::MutFPtr3 dst_f32,
    int8_t* __restrict__ X_q8,
    float* __restrict__ X_sc,
    float* __restrict__ X_pin,
    half_t* __restrict__ dst_f16,
    int M, int D, int pin_col, float eps) {
#if INK_R9700_DEV
    const int ch = blockIdx.x;
    const int m = blockIdx.y;
    if (ch >= N_CH || m >= M) return;
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const float* src = src_p.p[ch] + static_cast<size_t>(m) * D;
    const float* nw  = nw_p.p[ch];
    float* out_f = dst_f32.p[ch] ? (dst_f32.p[ch] + static_cast<size_t>(m) * D) : nullptr;

    __shared__ float s_ws[8];
    __shared__ float s_inv;
    float ss = 0.0f;
    const int d4 = D >> 2;
    const float4* s4 = reinterpret_cast<const float4*>(src);
    for (int i = tid; i < d4; i += 256) {
        const float4 x = s4[i];
        ss = fmaf(x.x, x.x, fmaf(x.y, x.y, fmaf(x.z, x.z, fmaf(x.w, x.w, ss))));
    }
    ss = wave32_sum(ss);
    if (lane == 0) s_ws[wave] = ss;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int w = 0; w < 8; ++w) tot += s_ws[w];
        s_inv = rsqrtf(tot / static_cast<float>(D) + eps);
    }
    __syncthreads();

    const float inv_rms = s_inv;
    const int nb32 = D >> 5;
    const size_t row_out = static_cast<size_t>(ch * M + m);
    for (int b = wave; b < nb32; b += 8) {
        const int col = (b << 5) + lane;
        const float y = src[col] * inv_rms * nw[col];
        if (out_f != nullptr) out_f[col] = y;
        if constexpr (MODE == 0 || MODE == 2) {
            float v = y;
            if (col == pin_col) {
                X_pin[row_out] = v;
                v = 0.0f;
            } else if (pin_col < 0 && b == 0 && lane == 0) {
                X_pin[row_out] = 0.0f;
            }
            const float am = wave32_max(fabsf(v));
            const float sc = (am > 0.0f) ? (am * (1.0f / 127.0f)) : 0.0f;
            const float inv = (am > 0.0f) ? (127.0f / am) : 0.0f;
            int q = __float2int_rn(v * inv);
            q = q < -127 ? -127 : (q > 127 ? 127 : q);
            X_q8[row_out * D + col] = static_cast<int8_t>(q);
            if (lane == 0) X_sc[row_out * nb32 + b] = sc;
        }
        if constexpr (MODE == 1 || MODE == 2) {
            dst_f16[row_out * D + col] = static_cast<half_t>(y);
        }
    }
#else
    (void)src_p; (void)nw_p; (void)dst_f32; (void)X_q8; (void)X_sc; (void)X_pin; (void)dst_f16;
    (void)M; (void)D; (void)pin_col; (void)eps;
#endif
}

// Single-Read Register-Resident 576-Thread AttnRes + RMSNorm + Q8_pin / FP16 Quantization (D = 2304):
//   Each of 576 threads holds 1 float4 per depth state in registers (xs[13] = 52 VGPRs) -> reads depth states ONCE (2x less L2/DRAM!).
// Grid: (N_CH, M), Block: 576
template <int N_CH, int MODE = 0>
__global__ void __launch_bounds__(576, 1) k_r9700_attnres_norm_quant_q8pin(
    strata::inkling2::hip::BlockPtrs12 bp,
    int n_blocks,
    const float* __restrict__ cur,
    const float* __restrict__ queries,  // [N_CH, D]
    strata::inkling2::hip::FPtr3 nw_p,
    strata::inkling2::hip::MutFPtr3 dst_f32,
    int8_t* __restrict__ X_q8,
    float* __restrict__ X_sc,
    float* __restrict__ X_pin,
    half_t* __restrict__ dst_f16,
    int M, int D, int pin_col, float eps) {
#if INK_R9700_DEV
    const int ch = blockIdx.x;
    const int m = blockIdx.y;
    if (ch >= N_CH || m >= M) return;
    const int tid = threadIdx.x;     // 0..575
    const int wave = tid >> 5;       // 0..17
    const int lane = tid & 31;
    const int n_states = min(13, n_blocks + 1);
    const float inv_sqrt_d = rsqrtf(static_cast<float>(D));
    const float4 qv = reinterpret_cast<const float4*>(queries + static_cast<size_t>(ch) * D)[tid];

    __shared__ float s_ss_all[16][18];
    __shared__ float s_dot_all[16][18];
    __shared__ float s_scores[16];
    __shared__ alignas(16) float s_y[2304];

    float4 xs[13];
#pragma unroll
    for (int s = 0; s < 13; ++s) {
        if (s < n_states) {
            const float4 x = reinterpret_cast<const float4*>(
                (s < n_blocks) ? (bp.p[s] + static_cast<size_t>(m) * D)
                               : (cur + static_cast<size_t>(m) * D))[tid];
            xs[s] = x;
            float ss = fmaf(x.x, x.x, fmaf(x.y, x.y, fmaf(x.z, x.z, x.w * x.w)));
            float dot = fmaf(x.x, qv.x, fmaf(x.y, qv.y, fmaf(x.z, qv.z, x.w * qv.w)));
            ss = wave32_sum(ss);
            dot = wave32_sum(dot);
            if (lane == 0) {
                s_ss_all[s][wave] = ss;
                s_dot_all[s][wave] = dot;
            }
        } else {
            xs[s] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
    }
    __syncthreads();

    if (wave == 0) {
        float sc = -1e30f;
        float ir = 0.0f;
        if (lane < n_states) {
            float tss = 0.0f, tdot = 0.0f;
#pragma unroll
            for (int w = 0; w < 18; ++w) {
                tss += s_ss_all[lane][w];
                tdot += s_dot_all[lane][w];
            }
            ir = rsqrtf(tss / static_cast<float>(D) + strata::inkling2::hip::kRmsEps);
            sc = tdot * ir * inv_sqrt_d;
        }
        const float mx = wave32_max(sc);
        const float ex = (lane < n_states) ? __expf(sc - mx) : 0.0f;
        const float sm = wave32_sum(ex);
        if (lane < n_states) {
            s_scores[lane] = (ex / fmaxf(sm, 1e-30f)) * ir;
        }
    }
    __syncthreads();

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
#pragma unroll
    for (int s = 0; s < 13; ++s) {
        if (s < n_states) {
            const float w = s_scores[s];
            const float4 x = xs[s];
            a0 = fmaf(w, x.x, a0); a1 = fmaf(w, x.y, a1);
            a2 = fmaf(w, x.z, a2); a3 = fmaf(w, x.w, a3);
        }
    }
    float oss = fmaf(a0, a0, fmaf(a1, a1, fmaf(a2, a2, a3 * a3)));
    oss = wave32_sum(oss);
    if (lane == 0) s_ss_all[0][wave] = oss;
    __syncthreads();

    float tot = 0.0f;
#pragma unroll
    for (int w = 0; w < 18; ++w) tot += s_ss_all[0][w];
    const float oinv = rsqrtf(tot / static_cast<float>(D) + eps);
    const float4 nw4 = reinterpret_cast<const float4*>(nw_p.p[ch])[tid];
    const float4 y4 = make_float4(a0 * oinv * nw4.x, a1 * oinv * nw4.y, a2 * oinv * nw4.z, a3 * oinv * nw4.w);
    if (dst_f32.p[ch] != nullptr) {
        reinterpret_cast<float4*>(dst_f32.p[ch] + static_cast<size_t>(m) * D)[tid] = y4;
    }
    reinterpret_cast<float4*>(s_y)[tid] = y4;
    __syncthreads();

    const int nb32 = D >> 5;   // 72 = 18 * 4!
    const size_t row_out = static_cast<size_t>(ch * M + m);
    for (int b = wave; b < nb32; b += 18) {
        const int col = (b << 5) + lane;
        const float y = s_y[col];
        if constexpr (MODE == 0 || MODE == 2) {
            float v = y;
            if (col == pin_col) {
                X_pin[row_out] = v;
                v = 0.0f;
            } else if (pin_col < 0 && b == 0 && lane == 0) {
                X_pin[row_out] = 0.0f;
            }
            const float am = wave32_max(fabsf(v));
            const float sc = (am > 0.0f) ? (am * (1.0f / 127.0f)) : 0.0f;
            const float inv = (am > 0.0f) ? (127.0f / am) : 0.0f;
            int q = __float2int_rn(v * inv);
            q = q < -127 ? -127 : (q > 127 ? 127 : q);
            X_q8[row_out * D + col] = static_cast<int8_t>(q);
            if (lane == 0) X_sc[row_out * nb32 + b] = sc;
        }
        if constexpr (MODE == 1 || MODE == 2) {
            dst_f16[row_out * D + col] = static_cast<half_t>(y);
        }
    }
#else
    (void)bp; (void)n_blocks; (void)cur; (void)queries; (void)nw_p; (void)dst_f32;
    (void)X_q8; (void)X_sc; (void)X_pin; (void)dst_f16;
    (void)M; (void)D; (void)pin_col; (void)eps;
#endif
}

// Single-Read Register-Resident 576-Thread Cross-Pass AttnRes Mix (D = 2304):
// Grid: (4, M), Block: 576
__global__ void __launch_bounds__(576, 1) k_r9700_attnres_mix4(
    strata::inkling2::hip::BlockPtrs12 bp,
    int n_blocks,
    const float* __restrict__ cur,
    const float* __restrict__ queries,  // [4, D]
    float* __restrict__ out,            // [M, 4, D]
    int M, int D) {
#if INK_R9700_DEV
    const int ch = blockIdx.x;
    const int m = blockIdx.y;
    if (ch >= 4 || m >= M) return;
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int n_states = min(13, n_blocks + 1);
    const float inv_sqrt_d = rsqrtf(static_cast<float>(D));
    const float4 qv = reinterpret_cast<const float4*>(queries + static_cast<size_t>(ch) * D)[tid];

    __shared__ float s_ss_all[16][18];
    __shared__ float s_dot_all[16][18];
    __shared__ float s_scores[16];

    float4 xs[13];
#pragma unroll
    for (int s = 0; s < 13; ++s) {
        if (s < n_states) {
            const float4 x = reinterpret_cast<const float4*>(
                (s < n_blocks) ? (bp.p[s] + static_cast<size_t>(m) * D)
                               : (cur + static_cast<size_t>(m) * D))[tid];
            xs[s] = x;
            float ss = fmaf(x.x, x.x, fmaf(x.y, x.y, fmaf(x.z, x.z, x.w * x.w)));
            float dot = fmaf(x.x, qv.x, fmaf(x.y, qv.y, fmaf(x.z, qv.z, x.w * qv.w)));
            ss = wave32_sum(ss);
            dot = wave32_sum(dot);
            if (lane == 0) {
                s_ss_all[s][wave] = ss;
                s_dot_all[s][wave] = dot;
            }
        } else {
            xs[s] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
    }
    __syncthreads();

    if (wave == 0) {
        float sc = -1e30f;
        float ir = 0.0f;
        if (lane < n_states) {
            float tss = 0.0f, tdot = 0.0f;
#pragma unroll
            for (int w = 0; w < 18; ++w) {
                tss += s_ss_all[lane][w];
                tdot += s_dot_all[lane][w];
            }
            ir = rsqrtf(tss / static_cast<float>(D) + strata::inkling2::hip::kRmsEps);
            sc = tdot * ir * inv_sqrt_d;
        }
        const float mx = wave32_max(sc);
        const float ex = (lane < n_states) ? __expf(sc - mx) : 0.0f;
        const float sm = wave32_sum(ex);
        if (lane < n_states) {
            s_scores[lane] = (ex / fmaxf(sm, 1e-30f)) * ir;
        }
    }
    __syncthreads();

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
#pragma unroll
    for (int s = 0; s < 13; ++s) {
        if (s < n_states) {
            const float w = s_scores[s];
            const float4 x = xs[s];
            a0 = fmaf(w, x.x, a0); a1 = fmaf(w, x.y, a1);
            a2 = fmaf(w, x.z, a2); a3 = fmaf(w, x.w, a3);
        }
    }
    reinterpret_cast<float4*>(out + (static_cast<size_t>(m) * 4u + ch) * D)[tid] = make_float4(a0, a1, a2, a3);
#else
    (void)bp; (void)n_blocks; (void)cur; (void)queries; (void)out; (void)M; (void)D;
#endif
}

// Graph-coalesced compute copy (replaces hipMemcpyAsync D2D nodes so ROCm AQL dispatches never split!):
__global__ void __launch_bounds__(256) k_r9700_copy_f32(
    float* __restrict__ dst,
    const float* __restrict__ src,
    int n_f32) {
#if INK_R9700_DEV
    const int n4 = n_f32 >> 2;
    const int idx = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (idx < n4) {
        reinterpret_cast<float4*>(dst)[idx] = reinterpret_cast<const float4*>(src)[idx];
    }
    const int rem_base = n4 << 2;
    if (idx == 0) {
        for (int i = rem_base; i < n_f32; ++i) dst[i] = src[i];
    }
#else
    (void)dst; (void)src; (void)n_f32;
#endif
}

inline void launch_r9700_copy_f32(void* dst, const void* src, size_t n_f32, hipStream_t stream) noexcept {
    if (n_f32 == 0 || dst == src) return;
    const int n = static_cast<int>(n_f32);
    const int n4 = (n + 3) >> 2;
    k_r9700_copy_f32<<<(n4 + 255) / 256, 256, 0, stream>>>(
        reinterpret_cast<float*>(dst), reinterpret_cast<const float*>(src), n);
}

// All-32-WGP Single-Launch Pass Cross-Loop Messages + Pre-Quantized Q8_g32 m*inv_m for ALL 12 Core Layers (48 channels):
//   Eliminates 8 sc_bank D2D copies, collapses 12 under-occupied dim3(4, B) launches into 1 dim3(48, B) launch across all 32 WGPs,
//   and pre-quantizes m*inv_m ONCE instead of re-reducing/quantizing it across redundant SWA CTAs!
// Grid: (48, M), Block: 576 (D == 2304)
__global__ void __launch_bounds__(576, 2) k_r9700_pass_msgs_all12(
    strata::inkling2::hip::BlockPtrs12 bp,
    int n_blocks,
    const float* __restrict__ cur,
    const float* __restrict__ queries48,   // [48, D] = [12, 4, D]
    float* __restrict__ pass_msgs,         // [12, M, 4, D]
    int8_t* __restrict__ pass_mq8,         // [12, M, 4, D]
    float* __restrict__ pass_msc,          // [12, M, 4, 72]
    int M, int D) {
#if INK_R9700_DEV
    const int q_idx = blockIdx.x;    // 0..47
    const int ip_rel = q_idx >> 2;   // 0..11
    const int ch = q_idx & 3;        // 0..3
    const int m = blockIdx.y;
    if (q_idx >= 48 || m >= M) return;
    const int tid = threadIdx.x;     // 0..575
    const int wave = tid >> 5;       // 0..17
    const int lane = tid & 31;
    const int n_states = min(13, n_blocks + 1);
    const float inv_sqrt_d = rsqrtf(static_cast<float>(D));

    __shared__ float s_ss_all[16][18];
    __shared__ float s_dot_all[16][18];
    __shared__ float s_scores[16];
    __shared__ float s_ss_m[18];
    __shared__ float s_im;
    __shared__ alignas(16) float s_u[2304];

    const float4 qv = reinterpret_cast<const float4*>(queries48 + static_cast<size_t>(q_idx) * D)[tid];
    float4 xs[13];
#pragma unroll
    for (int s = 0; s < 13; ++s) {
        if (s < n_states) {
            const float4 x = reinterpret_cast<const float4*>(
                (s < n_blocks) ? (bp.p[s] + static_cast<size_t>(m) * D)
                               : (cur + static_cast<size_t>(m) * D))[tid];
            xs[s] = x;
            float ss = fmaf(x.x, x.x, fmaf(x.y, x.y, fmaf(x.z, x.z, x.w * x.w)));
            float dot = fmaf(x.x, qv.x, fmaf(x.y, qv.y, fmaf(x.z, qv.z, x.w * qv.w)));
            ss = wave32_sum(ss);
            dot = wave32_sum(dot);
            if (lane == 0) {
                s_ss_all[s][wave] = ss;
                s_dot_all[s][wave] = dot;
            }
        } else {
            xs[s] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
    }
    __syncthreads();

    if (wave == 0) {
        float sc = -1e30f;
        float ir = 0.0f;
        if (lane < n_states) {
            float tss = 0.0f, tdot = 0.0f;
#pragma unroll
            for (int w = 0; w < 18; ++w) {
                tss += s_ss_all[lane][w];
                tdot += s_dot_all[lane][w];
            }
            ir = rsqrtf(tss / static_cast<float>(D) + strata::inkling2::hip::kRmsEps);
            sc = tdot * ir * inv_sqrt_d;
        }
        const float mx = wave32_max(sc);
        const float ex = (lane < n_states) ? __expf(sc - mx) : 0.0f;
        const float sm = wave32_sum(ex);
        if (lane < n_states) {
            s_scores[lane] = (ex / fmaxf(sm, 1e-30f)) * ir;
        }
    }
    __syncthreads();

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
#pragma unroll
    for (int s = 0; s < 13; ++s) {
        if (s < n_states) {
            const float w = s_scores[s];
            const float4 x = xs[s];
            a0 = fmaf(w, x.x, a0); a1 = fmaf(w, x.y, a1);
            a2 = fmaf(w, x.z, a2); a3 = fmaf(w, x.w, a3);
        }
    }
    const size_t slot4 = (static_cast<size_t>(ip_rel) * static_cast<size_t>(M) + static_cast<size_t>(m)) * 4u + static_cast<size_t>(ch);
    reinterpret_cast<float4*>(pass_msgs + slot4 * 2304u)[tid] = make_float4(a0, a1, a2, a3);

    float ssm = fmaf(a0, a0, fmaf(a1, a1, fmaf(a2, a2, a3 * a3)));
    ssm = wave32_sum(ssm);
    if (lane == 0) s_ss_m[wave] = ssm;
    __syncthreads();
    if (tid == 0) {
        float tm = 0.0f;
#pragma unroll
        for (int w = 0; w < 18; ++w) tm += s_ss_m[w];
        s_im = rsqrtf(tm / static_cast<float>(D) + strata::inkling2::hip::kRmsEps);
    }
    __syncthreads();

    const float im = s_im;
    reinterpret_cast<float4*>(s_u)[tid] = make_float4(a0 * im, a1 * im, a2 * im, a3 * im);
    __syncthreads();

    int8_t* q_dst = pass_mq8 + slot4 * 2304u;
    float*  s_dst = pass_msc + slot4 * 72u;
#pragma unroll
    for (int it = 0; it < 4; ++it) {
        const int b = wave + it * 18;
        const int col = (b << 5) + lane;
        const float v = s_u[col];
        const float am = wave32_max(fabsf(v));
        const float sc = (am > 0.0f) ? (am * (1.0f / 127.0f)) : 0.0f;
        const float inv = (am > 0.0f) ? (127.0f / am) : 0.0f;
        int q = __float2int_rn(v * inv);
        q = q < -127 ? -127 : (q > 127 ? 127 : q);
        q_dst[col] = static_cast<int8_t>(q);
        if (lane == 0) s_dst[b] = sc;
    }
#else
    (void)bp; (void)n_blocks; (void)cur; (void)queries48;
    (void)pass_msgs; (void)pass_mq8; (void)pass_msc; (void)M; (void)D;
#endif
}

// =================================================================================================
// Q8_g32 Loop Controllers & Q8_g32 Router (eliminates 96 ACQ_REL agent-scope cache invalidations/step!)
// =================================================================================================
struct Q8CtrlGf {
    GpuBuffer d_q8;   // int8_t[D, 128] (gain[0..63] followed by forget[0..63] per col d)
    GpuBuffer d_sc;   // float4[D] (.x=g_sc0, .y=g_sc1, .z=f_sc0, .w=f_sc1)
    int D = 0;
    int rank = 0;
    bool ready = false;

    void release() noexcept {
        free_gpu_buffer(d_q8);
        free_gpu_buffer(d_sc);
        D = rank = 0;
        ready = false;
    }

    size_t bytes() const noexcept { return d_q8.bytes + d_sc.bytes; }
};

// Grid: (D,), Block: 64 (rank == 64: wave 0 quantizes gain[d, 0..63] in 2x32, wave 1 quantizes forget[d, 0..63] in 2x32)
__global__ void __launch_bounds__(64) k_r9700_quant_ctrl_gf_q8(
    const uint16_t* __restrict__ W_gain_bf16,    // [D, 64]
    const uint16_t* __restrict__ W_forget_bf16,  // [D, 64]
    int8_t* __restrict__ W_gf_q8,                // [D, 128]
    float4* __restrict__ W_gf_sc,                // [D]
    int D) {
#if INK_R9700_DEV
    const int d = blockIdx.x;
    if (d >= D) return;
    const int tid = threadIdx.x;     // 0..63
    const int wave = tid >> 5;       // 0 = gain, 1 = forget
    const int lane = tid & 31;
    __shared__ float s_sc[4];

    const uint16_t* src = (wave == 0 ? W_gain_bf16 : W_forget_bf16) + static_cast<size_t>(d) * 64u;
    int8_t* dst = W_gf_q8 + static_cast<size_t>(d) * 128u + wave * 64;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        const float v = bf16_to_f32(src[h * 32 + lane]);
        const float am = wave32_max(fabsf(v));
        const float sc = (am > 0.0f) ? (am * (1.0f / 127.0f)) : 0.0f;
        const float inv = (am > 0.0f) ? (127.0f / am) : 0.0f;
        int q = __float2int_rn(v * inv);
        q = q < -127 ? -127 : (q > 127 ? 127 : q);
        dst[h * 32 + lane] = static_cast<int8_t>(q);
        if (lane == 0) s_sc[wave * 2 + h] = sc;
    }
    __syncthreads();
    if (tid == 0) {
        W_gf_sc[d] = make_float4(s_sc[0], s_sc[1], s_sc[2], s_sc[3]);
    }
#else
    (void)W_gain_bf16; (void)W_forget_bf16; (void)W_gf_q8; (void)W_gf_sc; (void)D;
#endif
}

// Single-Read 576-Thread AttnRes + Loop-Controller RMS + Direct Q8_g32 Input Pack [c*inv_c, m*inv_m] (D == 2304):
// Grid: (N_CH, M), Block: 576
template <int N_CH, bool IS_SWA>
__global__ void __launch_bounds__(576, 1) k_r9700_attnres_and_ctrl_q8(
    strata::inkling2::hip::BlockPtrs12 bp,
    int n_blocks,
    const float* __restrict__ cur,
    const float* __restrict__ queries,   // [IS_SWA ? 1 : N_CH, D]
    strata::inkling2::hip::MutFPtr3 dst_f32,
    const float* __restrict__ msg_base,  // [M, 4, D]
    int msg_ch_base,                     // 0 for attn/k/v, 3 for mlp
    int8_t* __restrict__ cin_q8,         // [N_CH * M, 4608]
    float* __restrict__ cin_sc,          // [N_CH * M, 144]
    int M, int D) {
#if INK_R9700_DEV
    const int ch = blockIdx.x;
    const int m = blockIdx.y;
    if (ch >= N_CH || m >= M) return;
    const int tid = threadIdx.x;     // 0..575
    const int wave = tid >> 5;       // 0..17
    const int lane = tid & 31;
    const int n_states = min(13, n_blocks + 1);
    const float inv_sqrt_d = rsqrtf(static_cast<float>(D));

    __shared__ float s_ss_m[18];
    __shared__ float s_ss_all[16][18];
    __shared__ float s_dot_all[16][18];
    __shared__ float s_scores[16];
    __shared__ float s_ic, s_im;
    __shared__ alignas(16) float s_cm[4608];   // 18 KB LDS ([0..2303]=c*ic, [2304..4607]=m*im)

    const float4 mv = reinterpret_cast<const float4*>(msg_base + (static_cast<size_t>(m) * 4u + (msg_ch_base + ch)) * D)[tid];
    float ssm = fmaf(mv.x, mv.x, fmaf(mv.y, mv.y, fmaf(mv.z, mv.z, mv.w * mv.w)));
    ssm = wave32_sum(ssm);
    if (lane == 0) s_ss_m[wave] = ssm;

    const float4 qv = reinterpret_cast<const float4*>(queries + static_cast<size_t>(IS_SWA ? 0 : ch) * D)[tid];
    float4 xs[13];
#pragma unroll
    for (int s = 0; s < 13; ++s) {
        if (s < n_states) {
            const float4 x = reinterpret_cast<const float4*>(
                (s < n_blocks) ? (bp.p[s] + static_cast<size_t>(m) * D)
                               : (cur + static_cast<size_t>(m) * D))[tid];
            xs[s] = x;
            float ss = fmaf(x.x, x.x, fmaf(x.y, x.y, fmaf(x.z, x.z, x.w * x.w)));
            float dot = fmaf(x.x, qv.x, fmaf(x.y, qv.y, fmaf(x.z, qv.z, x.w * qv.w)));
            ss = wave32_sum(ss);
            dot = wave32_sum(dot);
            if (lane == 0) {
                s_ss_all[s][wave] = ss;
                s_dot_all[s][wave] = dot;
            }
        } else {
            xs[s] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
    }
    __syncthreads();

    if (wave == 0) {
        if (lane == 0) {
            float tm = 0.0f;
#pragma unroll
            for (int w = 0; w < 18; ++w) tm += s_ss_m[w];
            s_im = rsqrtf(tm / static_cast<float>(D) + strata::inkling2::hip::kRmsEps);
        }
        float sc = -1e30f;
        float ir = 0.0f;
        if (lane < n_states) {
            float tss = 0.0f, tdot = 0.0f;
#pragma unroll
            for (int w = 0; w < 18; ++w) {
                tss += s_ss_all[lane][w];
                tdot += s_dot_all[lane][w];
            }
            ir = rsqrtf(tss / static_cast<float>(D) + strata::inkling2::hip::kRmsEps);
            sc = tdot * ir * inv_sqrt_d;
        }
        const float mx = wave32_max(sc);
        const float ex = (lane < n_states) ? __expf(sc - mx) : 0.0f;
        const float sm = wave32_sum(ex);
        if (lane < n_states) {
            s_scores[lane] = (ex / fmaxf(sm, 1e-30f)) * ir;
        }
    }
    __syncthreads();

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
#pragma unroll
    for (int s = 0; s < 13; ++s) {
        if (s < n_states) {
            const float w = s_scores[s];
            const float4 x = xs[s];
            a0 = fmaf(w, x.x, a0); a1 = fmaf(w, x.y, a1);
            a2 = fmaf(w, x.z, a2); a3 = fmaf(w, x.w, a3);
        }
    }
    if (dst_f32.p[ch] != nullptr) {
        reinterpret_cast<float4*>(dst_f32.p[ch] + static_cast<size_t>(m) * D)[tid] = make_float4(a0, a1, a2, a3);
    }
    float oss = fmaf(a0, a0, fmaf(a1, a1, fmaf(a2, a2, a3 * a3)));
    oss = wave32_sum(oss);
    if (lane == 0) s_ss_m[wave] = oss;
    __syncthreads();
    if (tid == 0) {
        float tc = 0.0f;
#pragma unroll
        for (int w = 0; w < 18; ++w) tc += s_ss_m[w];
        s_ic = rsqrtf(tc / static_cast<float>(D) + strata::inkling2::hip::kRmsEps);
    }
    __syncthreads();

    const float ic = s_ic, im = s_im;
    reinterpret_cast<float4*>(s_cm)[tid] = make_float4(a0 * ic, a1 * ic, a2 * ic, a3 * ic);
    reinterpret_cast<float4*>(s_cm + 2304)[tid] = make_float4(mv.x * im, mv.y * im, mv.z * im, mv.w * im);
    __syncthreads();

    const size_t row_out = static_cast<size_t>(ch * M + m);
    int8_t* q_dst = cin_q8 + row_out * 4608u;
    float*  s_dst = cin_sc + row_out * 144u;
    for (int b = wave; b < 144; b += 18) {
        const int col = (b << 5) + lane;
        const float v = s_cm[col];
        const float am = wave32_max(fabsf(v));
        const float sc = (am > 0.0f) ? (am * (1.0f / 127.0f)) : 0.0f;
        const float inv = (am > 0.0f) ? (127.0f / am) : 0.0f;
        int q = __float2int_rn(v * inv);
        q = q < -127 ? -127 : (q > 127 ? 127 : q);
        q_dst[col] = static_cast<int8_t>(q);
        if (lane == 0) s_dst[b] = sc;
    }
#else
    (void)bp; (void)n_blocks; (void)cur; (void)queries; (void)dst_f32;
    (void)msg_base; (void)msg_ch_base; (void)cin_q8; (void)cin_sc; (void)M; (void)D;
#endif
}

// High-Occupancy Q8_g32 Loop-Controller Down-Projection [64, 4608] (2 rows/CTA x 32 lanes/row -> 32..96 CTAs, 9 exact iters!):
// Grid: (32, M, N_CH), Block: 64
template <int N_CH>
__global__ void __launch_bounds__(64, 8) k_r9700_loop_ctrl_down_q8(
    const int8_t* __restrict__ cin_q8,   // [N_CH * M, 4608]
    const float* __restrict__ cin_sc,    // [N_CH * M, 144]
    strata::inkling2::hip::Ptr3 w_down_q8,
    strata::inkling2::hip::Ptr3 w_down_sc,
    float* __restrict__ gate_out,        // [N_CH, M, 64]
    int M) {
#if INK_R9700_DEV
    const int m = blockIdx.y;
    const int ch = blockIdx.z;
    if (m >= M || ch >= N_CH) return;
    const int tid = threadIdx.x;
    const int wave = tid >> 5;   // 0..1
    const int lane = tid & 31;   // 0..31
    const int r = blockIdx.x * 2 + wave;

    __shared__ alignas(16) int8_t sXq[4608];
    __shared__ float sXs[144];

    const size_t row_in = static_cast<size_t>(ch * M + m);
    {
        const uint4* src = reinterpret_cast<const uint4*>(cin_q8 + row_in * 4608u);
        uint4* dst = reinterpret_cast<uint4*>(sXq);
        for (int i = tid; i < 288; i += 64) dst[i] = src[i];
        for (int i = tid; i < 144; i += 64) sXs[i] = cin_sc[row_in * 144u + i];
    }
    __syncthreads();
    if (r >= 64) return;

    const uint4* w16 = reinterpret_cast<const uint4*>(static_cast<const int8_t*>(w_down_q8.p[ch]) + static_cast<size_t>(r) * 4608u);
    const half_t* wsc = static_cast<const half_t*>(w_down_sc.p[ch]) + static_cast<size_t>(r) * 144u;
    float acc = 0.0f;
#pragma unroll
    for (int ks = 0; ks < 9; ++ks) {
        const int c = (ks << 5) | lane;
        const uint4 w = w16[c];
        const uint4 a = *reinterpret_cast<const uint4*>(sXq + (c << 4));
        const int b = c >> 1;
        int p = sdot4_i32(static_cast<int>(w.x), static_cast<int>(a.x), 0);
        p = sdot4_i32(static_cast<int>(w.y), static_cast<int>(a.y), p);
        p = sdot4_i32(static_cast<int>(w.z), static_cast<int>(a.z), p);
        p = sdot4_i32(static_cast<int>(w.w), static_cast<int>(a.w), p);
        acc = fmaf(static_cast<float>(p), static_cast<float>(wsc[b]) * sXs[b], acc);
    }
    acc = wave32_sum(acc);
    if (lane == 0) {
        gate_out[row_in * 64u + r] = acc;
    }
#else
    (void)cin_q8; (void)cin_sc; (void)w_down_q8; (void)w_down_sc; (void)gate_out; (void)M;
#endif
}

// Single-Channel/3-Channel AttnRes + c*inv_c Q8_g32 Pack ONLY (11.4 KB LDS = 2 CTAs/CU = 100% occupancy!):
//   On SWA Attn (N_C=1) + MLP (N_C=1) (44 of 48 sublayers!), computes AttnRes ONCE per token instead of 3x!
// Grid: (N_C, M), Block: 576 (D == 2304)
template <int N_C>
__global__ void __launch_bounds__(576, 2) k_r9700_attnres_c_q8(
    strata::inkling2::hip::BlockPtrs12 bp,
    int n_blocks,
    const float* __restrict__ cur,
    const float* __restrict__ queries,   // [N_C, D]
    strata::inkling2::hip::MutFPtr3 dst_f32,
    int8_t* __restrict__ c_q8_out,       // [N_C * M, 2304]
    float* __restrict__ c_sc_out,        // [N_C * M, 72]
    int M, int D) {
#if INK_R9700_DEV
    const int ch = blockIdx.x;
    const int m = blockIdx.y;
    if (ch >= N_C || m >= M) return;
    const int tid = threadIdx.x;     // 0..575
    const int wave = tid >> 5;       // 0..17
    const int lane = tid & 31;
    const int n_states = min(13, n_blocks + 1);
    const float inv_sqrt_d = rsqrtf(static_cast<float>(D));

    __shared__ float s_ss_all[16][18];
    __shared__ float s_dot_all[16][18];
    __shared__ float s_scores[16];
    __shared__ float s_ss_c[18];
    __shared__ float s_ic;
    __shared__ alignas(16) float s_c[2304];

    const float4 qv = reinterpret_cast<const float4*>(queries + static_cast<size_t>(ch) * D)[tid];
    float4 xs[13];
#pragma unroll
    for (int s = 0; s < 13; ++s) {
        if (s < n_states) {
            const float4 x = reinterpret_cast<const float4*>(
                (s < n_blocks) ? (bp.p[s] + static_cast<size_t>(m) * D)
                               : (cur + static_cast<size_t>(m) * D))[tid];
            xs[s] = x;
            float ss = fmaf(x.x, x.x, fmaf(x.y, x.y, fmaf(x.z, x.z, x.w * x.w)));
            float dot = fmaf(x.x, qv.x, fmaf(x.y, qv.y, fmaf(x.z, qv.z, x.w * qv.w)));
            ss = wave32_sum(ss);
            dot = wave32_sum(dot);
            if (lane == 0) {
                s_ss_all[s][wave] = ss;
                s_dot_all[s][wave] = dot;
            }
        } else {
            xs[s] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
    }
    __syncthreads();

    if (wave == 0) {
        float sc = -1e30f;
        float ir = 0.0f;
        if (lane < n_states) {
            float tss = 0.0f, tdot = 0.0f;
#pragma unroll
            for (int w = 0; w < 18; ++w) {
                tss += s_ss_all[lane][w];
                tdot += s_dot_all[lane][w];
            }
            ir = rsqrtf(tss / static_cast<float>(D) + strata::inkling2::hip::kRmsEps);
            sc = tdot * ir * inv_sqrt_d;
        }
        const float mx = wave32_max(sc);
        const float ex = (lane < n_states) ? __expf(sc - mx) : 0.0f;
        const float sm = wave32_sum(ex);
        if (lane < n_states) {
            s_scores[lane] = (ex / fmaxf(sm, 1e-30f)) * ir;
        }
    }
    __syncthreads();

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
#pragma unroll
    for (int s = 0; s < 13; ++s) {
        if (s < n_states) {
            const float w = s_scores[s];
            const float4 x = xs[s];
            a0 = fmaf(w, x.x, a0); a1 = fmaf(w, x.y, a1);
            a2 = fmaf(w, x.z, a2); a3 = fmaf(w, x.w, a3);
        }
    }
    if (dst_f32.p[ch] != nullptr) {
        reinterpret_cast<float4*>(dst_f32.p[ch] + static_cast<size_t>(m) * D)[tid] = make_float4(a0, a1, a2, a3);
    }
    float oss = fmaf(a0, a0, fmaf(a1, a1, fmaf(a2, a2, a3 * a3)));
    oss = wave32_sum(oss);
    if (lane == 0) s_ss_c[wave] = oss;
    __syncthreads();
    if (tid == 0) {
        float tc = 0.0f;
#pragma unroll
        for (int w = 0; w < 18; ++w) tc += s_ss_c[w];
        s_ic = rsqrtf(tc / static_cast<float>(D) + strata::inkling2::hip::kRmsEps);
    }
    __syncthreads();

    const float ic = s_ic;
    reinterpret_cast<float4*>(s_c)[tid] = make_float4(a0 * ic, a1 * ic, a2 * ic, a3 * ic);
    __syncthreads();

    const size_t row_out = static_cast<size_t>(ch * M + m);
    int8_t* q_dst = c_q8_out + row_out * 2304u;
    float*  s_dst = c_sc_out + row_out * 72u;
#pragma unroll
    for (int it = 0; it < 4; ++it) {
        const int b = wave + it * 18;
        const int col = (b << 5) + lane;
        const float v = s_c[col];
        const float am = wave32_max(fabsf(v));
        const float sc = (am > 0.0f) ? (am * (1.0f / 127.0f)) : 0.0f;
        const float inv = (am > 0.0f) ? (127.0f / am) : 0.0f;
        int q = __float2int_rn(v * inv);
        q = q < -127 ? -127 : (q > 127 ? 127 : q);
        q_dst[col] = static_cast<int8_t>(q);
        if (lane == 0) s_dst[b] = sc;
    }
#else
    (void)bp; (void)n_blocks; (void)cur; (void)queries; (void)dst_f32;
    (void)c_q8_out; (void)c_sc_out; (void)M; (void)D;
#endif
}

// 4x-Wave-Occupancy Batched-MC Q8_g32 Loop-Controller Down-Projection [64, 4608] reading split (c_q8, pass_mq8):
//   1 row/CTA x 128 threads (4 waves -> 256..768 waves at M=1, 4x weight reuse at M=4..8!).
// Grid: (64, (M + MC - 1) / MC, N_CH), Block: 128
template <int N_CH, bool SHARED_C, int MC = 1>
__global__ void __launch_bounds__(128, (MC == 1) ? 8 : 2) k_r9700_loop_ctrl_down_q8_splitcm(
    const int8_t* __restrict__ c_q8,     // [(SHARED_C ? 1 : N_CH) * M, 2304]
    const float* __restrict__ c_sc,      // [(SHARED_C ? 1 : N_CH) * M, 72]
    const int8_t* __restrict__ m_q8,     // [M, 4, 2304]
    const float* __restrict__ m_sc,      // [M, 4, 72]
    int msg_ch_base,                     // 0 for attn/k/v, 3 for mlp
    strata::inkling2::hip::Ptr3 w_down_q8,
    strata::inkling2::hip::Ptr3 w_down_sc,
    float* __restrict__ gate_out,        // [N_CH, M, 64]
    int M) {
#if INK_R9700_DEV
    const int r = blockIdx.x;
    const int m0 = blockIdx.y * MC;
    const int ch = blockIdx.z;
    const int mrows = min(MC, M - m0);
    if (r >= 64 || mrows <= 0 || ch >= N_CH) return;
    const int tid = threadIdx.x;   // 0..127
    const int wave = tid >> 5;     // 0..3
    const int lane = tid & 31;     // 0..31

    __shared__ alignas(16) int8_t sXq[MC * 4608];
    __shared__ float sXs[MC * 144];
    __shared__ float s_wsum[MC][4];

#pragma unroll
    for (int m = 0; m < MC; ++m) {
        if (m < mrows) {
            const int gm = m0 + m;
            const size_t c_row = static_cast<size_t>(SHARED_C ? gm : (ch * M + gm));
            const size_t m_row = static_cast<size_t>(gm) * 4u + static_cast<size_t>(msg_ch_base + ch);
            const uint4* sc_src = reinterpret_cast<const uint4*>(c_q8 + c_row * 2304u);
            const uint4* sm_src = reinterpret_cast<const uint4*>(m_q8 + m_row * 2304u);
            uint4* dst_c = reinterpret_cast<uint4*>(sXq + m * 4608);
            uint4* dst_m = reinterpret_cast<uint4*>(sXq + m * 4608 + 2304);
            for (int i = tid; i < 144; i += 128) {
                dst_c[i] = sc_src[i];
                dst_m[i] = sm_src[i];
            }
            if (tid < 72) {
                sXs[m * 144 + tid]      = c_sc[c_row * 72u + tid];
                sXs[m * 144 + 72 + tid] = m_sc[m_row * 72u + tid];
            }
        }
    }
    __syncthreads();

    const uint4* w16 = reinterpret_cast<const uint4*>(static_cast<const int8_t*>(w_down_q8.p[ch]) + static_cast<size_t>(r) * 4608u);
    const half_t* wsc = static_cast<const half_t*>(w_down_sc.p[ch]) + static_cast<size_t>(r) * 144u;
    float acc[MC];
#pragma unroll
    for (int m = 0; m < MC; ++m) acc[m] = 0.0f;

    for (int c = tid; c < 288; c += 128) {
        const uint4 w = w16[c];
        const int b = c >> 1;
        const float ws = static_cast<float>(wsc[b]);
#pragma unroll
        for (int m = 0; m < MC; ++m) {
            if (m < mrows) {
                const uint4 a = *reinterpret_cast<const uint4*>(sXq + m * 4608 + (c << 4));
                int p = sdot4_i32(static_cast<int>(w.x), static_cast<int>(a.x), 0);
                p = sdot4_i32(static_cast<int>(w.y), static_cast<int>(a.y), p);
                p = sdot4_i32(static_cast<int>(w.z), static_cast<int>(a.z), p);
                p = sdot4_i32(static_cast<int>(w.w), static_cast<int>(a.w), p);
                acc[m] = fmaf(static_cast<float>(p), ws * sXs[m * 144 + b], acc[m]);
            }
        }
    }

#pragma unroll
    for (int m = 0; m < MC; ++m) {
        const float ws32 = wave32_sum(acc[m]);
        if (lane == 0 && m < mrows) s_wsum[m][wave] = ws32;
    }
    __syncthreads();
    if (tid < mrows) {
        gate_out[(static_cast<size_t>(ch) * static_cast<size_t>(M) + static_cast<size_t>(m0 + tid)) * 64u + r] =
            s_wsum[tid][0] + s_wsum[tid][1] + s_wsum[tid][2] + s_wsum[tid][3];
    }
#else
    (void)c_q8; (void)c_sc; (void)m_q8; (void)m_sc; (void)msg_ch_base;
    (void)w_down_q8; (void)w_down_sc; (void)gate_out; (void)M;
#endif
}

// Zero-Atomic 36-CTA All-CU Q8 Loop-Controller Up-Projection + Gated Mix (D == 2304, rank == 64):
//   64 cols/CTA x 4 lanes/col -> 36..108 CTAs across all 64 CUs with normal MALL stores (ZERO AGENT atomics / cache flushes!).
// Grid: (36, M, N_CH), Block: 256
template <int N_CH>
__global__ void __launch_bounds__(256, 4) k_r9700_loop_ctrl_up_q8_noatomic(
    strata::inkling2::hip::FPtr3 cur_in,
    const float* __restrict__ msg_base,
    int msg_ch_base,
    const float* __restrict__ gate_in,
    strata::inkling2::hip::Ptr3 w_gf_q8,
    strata::inkling2::hip::Ptr3 w_gf_sc,
    strata::inkling2::hip::MutFPtr3 out_ptrs,
    int M, int D) {
#if INK_R9700_DEV
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int col_sub = tid >> 2;
    const int rl = tid & 3;
    const int d = blockIdx.x * 64 + col_sub;
    const int m = blockIdx.y;
    const int ch = blockIdx.z;
    if (m >= M || ch >= N_CH) return;

    __shared__ alignas(16) int8_t s_gq8[64];
    __shared__ float s_gsc[2];

    if (wave < 2) {
        const float gv = gate_in[(static_cast<size_t>(ch) * M + m) * 64u + wave * 32 + lane];
        const float am = wave32_max(fabsf(gv));
        const float sc = (am > 0.0f) ? (am * (1.0f / 127.0f)) : 0.0f;
        const float inv = (am > 0.0f) ? (127.0f / am) : 0.0f;
        int q = __float2int_rn(gv * inv);
        q = q < -127 ? -127 : (q > 127 ? 127 : q);
        s_gq8[wave * 32 + lane] = static_cast<int8_t>(q);
        if (lane == 0) s_gsc[wave] = sc;
    }
    __syncthreads();

    if (d < D) {
        const uint4 gq16 = *reinterpret_cast<const uint4*>(s_gq8 + rl * 16);
        const float gsc_half = s_gsc[rl >> 1];
        const int8_t* row_w = static_cast<const int8_t*>(w_gf_q8.p[ch]) + static_cast<size_t>(d) * 128u;
        const uint4 wg = *reinterpret_cast<const uint4*>(row_w + rl * 16);
        const uint4 wf = *reinterpret_cast<const uint4*>(row_w + 64 + rl * 16);
        const float4 wsc = static_cast<const float4*>(w_gf_sc.p[ch])[d];
        int pg = sdot4_i32(static_cast<int>(wg.x), static_cast<int>(gq16.x), 0);
        pg = sdot4_i32(static_cast<int>(wg.y), static_cast<int>(gq16.y), pg);
        pg = sdot4_i32(static_cast<int>(wg.z), static_cast<int>(gq16.z), pg);
        pg = sdot4_i32(static_cast<int>(wg.w), static_cast<int>(gq16.w), pg);
        int pf = sdot4_i32(static_cast<int>(wf.x), static_cast<int>(gq16.x), 0);
        pf = sdot4_i32(static_cast<int>(wf.y), static_cast<int>(gq16.y), pf);
        pf = sdot4_i32(static_cast<int>(wf.z), static_cast<int>(gq16.z), pf);
        pf = sdot4_i32(static_cast<int>(wf.w), static_cast<int>(gq16.w), pf);
        float g_acc = static_cast<float>(pg) * ((rl < 2) ? wsc.x : wsc.y) * gsc_half;
        float f_acc = static_cast<float>(pf) * ((rl < 2) ? wsc.z : wsc.w) * gsc_half;
        g_acc += __shfl_xor(g_acc, 2, 32);
        g_acc += __shfl_xor(g_acc, 1, 32);
        f_acc += __shfl_xor(f_acc, 2, 32);
        f_acc += __shfl_xor(f_acc, 1, 32);
        if (rl == 0) {
            const float c = cur_in.p[ch][static_cast<size_t>(m) * D + d];
            const float mv = msg_base[(static_cast<size_t>(m) * 4u + (msg_ch_base + ch)) * D + d];
            out_ptrs.p[ch][static_cast<size_t>(m) * D + d] = fmaf(1.0f - tanhf(f_acc), c, tanhf(g_acc) * mv);
        }
    }
#else
    (void)cur_in; (void)msg_base; (void)msg_ch_base; (void)gate_in;
    (void)w_gf_q8; (void)w_gf_sc; (void)out_ptrs; (void)M; (void)D;
#endif
}

// 36-CTA All-CU Fused Q8 Loop-Controller Up + RMSNorm + Q8_pin/FP16 Quantization (M <= 16, D == 2304, rank == 64):
//   64 cols/CTA x 4 lanes/col -> 36..108 CTAs across all 64 CUs in 1 pass instead of 16 serial passes on 1 WGP!
// Grid: (36, M, N_CH), Block: 256
template <int N_CH, int MODE = 0>
__global__ void __launch_bounds__(256, 2) k_r9700_loop_ctrl_up_norm_quant_q8_36cta(
    strata::inkling2::hip::FPtr3 cur_in,
    const float* __restrict__ msg_base,
    int msg_ch_base,
    const float* __restrict__ gate_in,
    strata::inkling2::hip::Ptr3 w_gf_q8,
    strata::inkling2::hip::Ptr3 w_gf_sc,
    strata::inkling2::hip::MutFPtr3 out_ptrs,
    strata::inkling2::hip::FPtr3 nw_p,
    int8_t* __restrict__ X_q8,
    float* __restrict__ X_sc,
    float* __restrict__ X_pin,
    half_t* __restrict__ dst_f16,
    float* __restrict__ ctrl_ss,        // float[64]
    uint32_t* __restrict__ sync_cnt,    // uint32_t[256] (uses offset 64 + ch * M + m)
    int M, int D, int pin_col, float eps) {
#if INK_R9700_DEV
    const int tid = threadIdx.x;
    const int wave = tid >> 5;       // 0..7
    const int lane = tid & 31;
    const int col_sub = tid >> 2;    // 0..63
    const int rl = tid & 3;          // 0..3
    const int d = blockIdx.x * 64 + col_sub;
    const int m = blockIdx.y;
    const int ch = blockIdx.z;
    if (m >= M || ch >= N_CH) return;

    __shared__ alignas(16) int8_t s_gq8[64];
    __shared__ float s_gsc[2];
    __shared__ float s_wss[8];
    __shared__ float s_oinv;
    __shared__ uint32_t s_is_last;

    if (wave < 2) {
        const float gv = gate_in[(static_cast<size_t>(ch) * M + m) * 64u + wave * 32 + lane];
        const float am = wave32_max(fabsf(gv));
        const float sc = (am > 0.0f) ? (am * (1.0f / 127.0f)) : 0.0f;
        const float inv = (am > 0.0f) ? (127.0f / am) : 0.0f;
        int q = __float2int_rn(gv * inv);
        q = q < -127 ? -127 : (q > 127 ? 127 : q);
        s_gq8[wave * 32 + lane] = static_cast<int8_t>(q);
        if (lane == 0) s_gsc[wave] = sc;
    }
    __syncthreads();

    float y_sq = 0.0f;
    float* row_buf = out_ptrs.p[ch] + static_cast<size_t>(m) * D;
    if (d < D) {
        const uint4 gq16 = *reinterpret_cast<const uint4*>(s_gq8 + rl * 16);
        const float gsc_half = s_gsc[rl >> 1];
        const int8_t* row_w = static_cast<const int8_t*>(w_gf_q8.p[ch]) + static_cast<size_t>(d) * 128u;
        const uint4 wg = *reinterpret_cast<const uint4*>(row_w + rl * 16);
        const uint4 wf = *reinterpret_cast<const uint4*>(row_w + 64 + rl * 16);
        const float4 wsc = static_cast<const float4*>(w_gf_sc.p[ch])[d];
        int pg = sdot4_i32(static_cast<int>(wg.x), static_cast<int>(gq16.x), 0);
        pg = sdot4_i32(static_cast<int>(wg.y), static_cast<int>(gq16.y), pg);
        pg = sdot4_i32(static_cast<int>(wg.z), static_cast<int>(gq16.z), pg);
        pg = sdot4_i32(static_cast<int>(wg.w), static_cast<int>(gq16.w), pg);
        int pf = sdot4_i32(static_cast<int>(wf.x), static_cast<int>(gq16.x), 0);
        pf = sdot4_i32(static_cast<int>(wf.y), static_cast<int>(gq16.y), pf);
        pf = sdot4_i32(static_cast<int>(wf.z), static_cast<int>(gq16.z), pf);
        pf = sdot4_i32(static_cast<int>(wf.w), static_cast<int>(gq16.w), pf);
        float g_acc = static_cast<float>(pg) * ((rl < 2) ? wsc.x : wsc.y) * gsc_half;
        float f_acc = static_cast<float>(pf) * ((rl < 2) ? wsc.z : wsc.w) * gsc_half;
        g_acc += __shfl_xor(g_acc, 2, 32);
        g_acc += __shfl_xor(g_acc, 1, 32);
        f_acc += __shfl_xor(f_acc, 2, 32);
        f_acc += __shfl_xor(f_acc, 1, 32);
        if (rl == 0) {
            const float c = cur_in.p[ch][static_cast<size_t>(m) * D + d];
            const float mv = msg_base[(static_cast<size_t>(m) * 4u + (msg_ch_base + ch)) * D + d];
            const float y_raw = fmaf(1.0f - tanhf(f_acc), c, tanhf(g_acc) * mv);
            __hip_atomic_store(row_buf + d, y_raw, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            y_sq = y_raw * y_raw;
        }
    }
    y_sq = wave32_sum(y_sq);
    if (lane == 0) s_wss[wave] = y_sq;
    __syncthreads();

    const int slot_idx = ch * M + m;
    if (tid == 0) {
        const float cta_ss = s_wss[0] + s_wss[1] + s_wss[2] + s_wss[3] +
                             s_wss[4] + s_wss[5] + s_wss[6] + s_wss[7];
        atomicAdd(&ctrl_ss[slot_idx], cta_ss);
        const uint32_t prev = __hip_atomic_fetch_add(&sync_cnt[64 + slot_idx], 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
        if (prev + 1u == gridDim.x) {
            const float tot_ss = atomicExch(&ctrl_ss[slot_idx], 0.0f);
            __hip_atomic_store(&sync_cnt[64 + slot_idx], 0u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
            s_oinv = rsqrtf(tot_ss / static_cast<float>(D) + eps);
            s_is_last = 1u;
        } else {
            s_is_last = 0u;
        }
    }
    __syncthreads();
    if (!s_is_last) return;

    const float oinv = s_oinv;
    const float* nw = nw_p.p[ch];
    const int nb32 = D >> 5;
    const size_t row_out = static_cast<size_t>(slot_idx);
    for (int b = wave; b < nb32; b += 8) {
        const int col = (b << 5) + lane;
        const float raw_v = __hip_atomic_load(row_buf + col, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        const float y = raw_v * oinv * nw[col];
        row_buf[col] = y;
        if constexpr (MODE == 0 || MODE == 2) {
            float v = y;
            if (col == pin_col) {
                X_pin[row_out] = v;
                v = 0.0f;
            } else if (pin_col < 0 && b == 0 && lane == 0) {
                X_pin[row_out] = 0.0f;
            }
            const float am = wave32_max(fabsf(v));
            const float sc = (am > 0.0f) ? (am * (1.0f / 127.0f)) : 0.0f;
            const float inv = (am > 0.0f) ? (127.0f / am) : 0.0f;
            int q = __float2int_rn(v * inv);
            q = q < -127 ? -127 : (q > 127 ? 127 : q);
            X_q8[row_out * D + col] = static_cast<int8_t>(q);
            if (lane == 0) X_sc[row_out * nb32 + b] = sc;
        }
        if constexpr (MODE == 1 || MODE == 2) {
            dst_f16[row_out * D + col] = static_cast<half_t>(y);
        }
    }
#else
    (void)cur_in; (void)msg_base; (void)msg_ch_base; (void)gate_in;
    (void)w_gf_q8; (void)w_gf_sc; (void)out_ptrs; (void)nw_p;
    (void)X_q8; (void)X_sc; (void)X_pin; (void)dst_f16;
    (void)ctrl_ss; (void)sync_cnt; (void)M; (void)D; (void)pin_col; (void)eps;
#endif
}

// Zero-ACQ_REL 1-CTA-per-(ch, row) Fused Q8 Loop-Controller Up + RMSNorm + Q8_pin/FP16 Quantization (D == 2304, rank == 64):
//   576 threads = 144 cols/pass x 4 lanes/col -> 16 EXACT passes = 2304 cols with ZERO cross-CTA atomics or cache flushes!
// Grid: (N_CH, M), Block: 576
template <int N_CH, int MODE = 0>
__global__ void __launch_bounds__(576, 1) k_r9700_loop_ctrl_up_norm_quant_q8(
    strata::inkling2::hip::FPtr3 cur_in,
    const float* __restrict__ msg_base, // [M, 4, D]
    int msg_ch_base,                    // 0 for attn/k/v, 3 for mlp
    const float* __restrict__ gate_in,  // [N_CH, M, 64]
    strata::inkling2::hip::Ptr3 w_gf_q8,
    strata::inkling2::hip::Ptr3 w_gf_sc,
    strata::inkling2::hip::MutFPtr3 out_ptrs,
    strata::inkling2::hip::FPtr3 nw_p,
    int8_t* __restrict__ X_q8,
    float* __restrict__ X_sc,
    float* __restrict__ X_pin,
    half_t* __restrict__ dst_f16,
    int M, int D, int pin_col, float eps) {
#if INK_R9700_DEV
    const int ch = blockIdx.x;
    const int m = blockIdx.y;
    if (ch >= N_CH || m >= M) return;
    const int tid = threadIdx.x;     // 0..575
    const int wave = tid >> 5;       // 0..17
    const int lane = tid & 31;
    const int sub144 = tid >> 2;     // 0..143
    const int rl = tid & 3;          // 0..3

    __shared__ alignas(16) int8_t s_gq8[64];
    __shared__ float s_gsc[2];
    __shared__ float s_wss[18];
    __shared__ alignas(16) float s_y[2304];

    if (wave < 2) {
        const float gv = gate_in[(static_cast<size_t>(ch) * M + m) * 64u + wave * 32 + lane];
        const float am = wave32_max(fabsf(gv));
        const float sc = (am > 0.0f) ? (am * (1.0f / 127.0f)) : 0.0f;
        const float inv = (am > 0.0f) ? (127.0f / am) : 0.0f;
        int q = __float2int_rn(gv * inv);
        q = q < -127 ? -127 : (q > 127 ? 127 : q);
        s_gq8[wave * 32 + lane] = static_cast<int8_t>(q);
        if (lane == 0) s_gsc[wave] = sc;
    }
    __syncthreads();

    const uint4 gq16 = *reinterpret_cast<const uint4*>(s_gq8 + rl * 16);
    const float gsc_half = s_gsc[rl >> 1];
    const int8_t* gf_q8 = static_cast<const int8_t*>(w_gf_q8.p[ch]);
    const float4* gf_sc = static_cast<const float4*>(w_gf_sc.p[ch]);
    const float* c_row = cur_in.p[ch] + static_cast<size_t>(m) * D;
    const float* m_row = msg_base + (static_cast<size_t>(m) * 4u + (msg_ch_base + ch)) * D;

    float y_sq = 0.0f;
#pragma unroll 4
    for (int p = 0; p < 16; ++p) {
        const int d = p * 144 + sub144;
        const int8_t* row_w = gf_q8 + static_cast<size_t>(d) * 128u;
        const uint4 wg = *reinterpret_cast<const uint4*>(row_w + rl * 16);
        const uint4 wf = *reinterpret_cast<const uint4*>(row_w + 64 + rl * 16);
        const float4 wsc = gf_sc[d];
        int pg = sdot4_i32(static_cast<int>(wg.x), static_cast<int>(gq16.x), 0);
        pg = sdot4_i32(static_cast<int>(wg.y), static_cast<int>(gq16.y), pg);
        pg = sdot4_i32(static_cast<int>(wg.z), static_cast<int>(gq16.z), pg);
        pg = sdot4_i32(static_cast<int>(wg.w), static_cast<int>(gq16.w), pg);
        int pf = sdot4_i32(static_cast<int>(wf.x), static_cast<int>(gq16.x), 0);
        pf = sdot4_i32(static_cast<int>(wf.y), static_cast<int>(gq16.y), pf);
        pf = sdot4_i32(static_cast<int>(wf.z), static_cast<int>(gq16.z), pf);
        pf = sdot4_i32(static_cast<int>(wf.w), static_cast<int>(gq16.w), pf);
        float g_acc = static_cast<float>(pg) * ((rl < 2) ? wsc.x : wsc.y) * gsc_half;
        float f_acc = static_cast<float>(pf) * ((rl < 2) ? wsc.z : wsc.w) * gsc_half;
        g_acc += __shfl_xor(g_acc, 2, 32);
        g_acc += __shfl_xor(g_acc, 1, 32);
        f_acc += __shfl_xor(f_acc, 2, 32);
        f_acc += __shfl_xor(f_acc, 1, 32);
        if (rl == 0) {
            const float y_raw = fmaf(1.0f - tanhf(f_acc), c_row[d], tanhf(g_acc) * m_row[d]);
            s_y[d] = y_raw;
            y_sq = fmaf(y_raw, y_raw, y_sq);
        }
    }
    y_sq = wave32_sum(y_sq);
    if (lane == 0) s_wss[wave] = y_sq;
    __syncthreads();

    float tot_ss = 0.0f;
#pragma unroll
    for (int w = 0; w < 18; ++w) tot_ss += s_wss[w];
    const float oinv = rsqrtf(tot_ss / static_cast<float>(D) + eps);
    float* out_f = out_ptrs.p[ch] + static_cast<size_t>(m) * D;
    const float4 nw4 = reinterpret_cast<const float4*>(nw_p.p[ch])[tid];
    const float4 r4 = reinterpret_cast<const float4*>(s_y)[tid];
    const float4 y4 = make_float4(r4.x * oinv * nw4.x, r4.y * oinv * nw4.y, r4.z * oinv * nw4.z, r4.w * oinv * nw4.w);
    reinterpret_cast<float4*>(out_f)[tid] = y4;
    reinterpret_cast<float4*>(s_y)[tid] = y4;
    __syncthreads();

    const int nb32 = D >> 5;
    const size_t row_out = static_cast<size_t>(ch * M + m);
    for (int b = wave; b < nb32; b += 18) {
        const int col = (b << 5) + lane;
        const float y = s_y[col];
        if constexpr (MODE == 0 || MODE == 2) {
            float v = y;
            if (col == pin_col) {
                X_pin[row_out] = v;
                v = 0.0f;
            } else if (pin_col < 0 && b == 0 && lane == 0) {
                X_pin[row_out] = 0.0f;
            }
            const float am = wave32_max(fabsf(v));
            const float sc = (am > 0.0f) ? (am * (1.0f / 127.0f)) : 0.0f;
            const float inv = (am > 0.0f) ? (127.0f / am) : 0.0f;
            int q = __float2int_rn(v * inv);
            q = q < -127 ? -127 : (q > 127 ? 127 : q);
            X_q8[row_out * D + col] = static_cast<int8_t>(q);
            if (lane == 0) X_sc[row_out * nb32 + b] = sc;
        }
        if constexpr (MODE == 1 || MODE == 2) {
            dst_f16[row_out * D + col] = static_cast<half_t>(y);
        }
    }
#else
    (void)cur_in; (void)msg_base; (void)msg_ch_base; (void)gate_in;
    (void)w_gf_q8; (void)w_gf_sc; (void)out_ptrs; (void)nw_p;
    (void)X_q8; (void)X_sc; (void)X_pin; (void)dst_f16;
    (void)M; (void)D; (void)pin_col; (void)eps;
#endif
}

// 128-CTA 256-Wave Q8_g32 + Exact Col-2027 Router GEMV [128, 2304] (1 expert/CTA x 64 lanes/expert -> 8 waves/WGP, 3 iters!):
// Grid: (128, (M + MC - 1) / MC), Block: 64
template <int MC>
__global__ void __launch_bounds__(64, (MC <= 4) ? 8 : 4) k_r9700_router_q8pin(
    const int8_t* __restrict__ W_q8,   // [128, 2304]
    const half_t* __restrict__ W_sc,   // [128, 72]
    const float* __restrict__ W_pin,   // [128]
    const int8_t* __restrict__ X_q8,   // [M, 2304]
    const float* __restrict__ X_sc,    // [M, 72]
    const float* __restrict__ X_pin,   // [M]
    float* __restrict__ logits_out,    // [M, 128]
    int M, int D) {
#if INK_R9700_DEV
    __shared__ alignas(16) int8_t sXq[MC * 2304];
    __shared__ float sXs[MC * 72];
    __shared__ float sXp[MC];
    __shared__ float s_wsum[MC][2];

    const int tid = threadIdx.x;   // 0..63
    const int wave = tid >> 5;     // 0..1
    const int lane = tid & 31;     // 0..31
    const int eid = blockIdx.x;    // 0..127
    const int m0 = blockIdx.y * MC;
    const int mrows = min(MC, M - m0);
    if (eid >= 128 || mrows <= 0) return;

    const int nb32 = D >> 5;
    {
        const uint4* src = reinterpret_cast<const uint4*>(X_q8 + static_cast<size_t>(m0) * D);
        uint4* dst = reinterpret_cast<uint4*>(sXq);
        const int n16 = (mrows * D) >> 4;
        for (int i = tid; i < n16; i += 64) dst[i] = src[i];
        for (int i = tid; i < mrows * nb32; i += 64) sXs[i] = X_sc[static_cast<size_t>(m0) * nb32 + i];
        if (tid < mrows) sXp[tid] = X_pin[m0 + tid];
    }
    __syncthreads();

    const uint4* w16 = reinterpret_cast<const uint4*>(W_q8 + static_cast<size_t>(eid) * D);
    const half_t* wsc = W_sc + static_cast<size_t>(eid) * nb32;
    const float wpin = W_pin[eid];

    float acc[MC];
#pragma unroll
    for (int m = 0; m < MC; ++m) acc[m] = 0.0f;

    const int nc16 = D >> 4;
    for (int c = tid; c < nc16; c += 64) {
        const uint4 w = w16[c];
        const int b = c >> 1;
        const float ws = static_cast<float>(wsc[b]);
#pragma unroll
        for (int m = 0; m < MC; ++m) {
            if (m < mrows) {
                const uint4 a = *reinterpret_cast<const uint4*>(sXq + m * D + (c << 4));
                int p = sdot4_i32(static_cast<int>(w.x), static_cast<int>(a.x), 0);
                p = sdot4_i32(static_cast<int>(w.y), static_cast<int>(a.y), p);
                p = sdot4_i32(static_cast<int>(w.z), static_cast<int>(a.z), p);
                p = sdot4_i32(static_cast<int>(w.w), static_cast<int>(a.w), p);
                acc[m] = fmaf(static_cast<float>(p), ws * sXs[m * nb32 + b], acc[m]);
            }
        }
    }

#pragma unroll
    for (int m = 0; m < MC; ++m) {
        const float s = wave32_sum(acc[m]);
        if (lane == 0 && m < mrows) s_wsum[m][wave] = s;
    }
    __syncthreads();
    if (tid < mrows) {
        logits_out[static_cast<size_t>(m0 + tid) * 128u + eid] =
            fmaf(wpin, sXp[tid], s_wsum[tid][0] + s_wsum[tid][1]);
    }
#else
    (void)W_q8; (void)W_sc; (void)W_pin; (void)X_q8; (void)X_sc; (void)X_pin;
    (void)logits_out; (void)M; (void)D;
#endif
}

// Single-Launch Fused 64-CU Q8_g32 + Col-2027 Router GEMV + Exact Top-8 Sigmoid Selection (-48 launches/step!):
// Grid: (64, (M + MC - 1) / MC), Block: 64
template <int MC>
__global__ void __launch_bounds__(64, (MC <= 4) ? 8 : 4) k_r9700_router_q8pin_topk8(
    const int8_t* __restrict__ W_q8,       // [128, 2304]
    const half_t* __restrict__ W_sc,       // [128, 72]
    const float* __restrict__ W_pin,       // [128]
    const int8_t* __restrict__ X_q8,       // [M, 2304]
    const float* __restrict__ X_sc,        // [M, 72]
    const float* __restrict__ X_pin,       // [M]
    const float* __restrict__ bias,        // [128] or nullptr
    float* __restrict__ logits_buf,        // [M, 128]
    int32_t* __restrict__ topk_ids,        // [M, K_top]
    float* __restrict__ topk_weights,      // [M, K_top]
    uint32_t* __restrict__ sync_cnt,       // uint32_t[256] (uses offset blockIdx.y)
    int M, int D, int K_top, float route_scale,
    strata::inkling2::hip::HipTailArgs ta) {
#if INK_R9700_DEV
    union RouterLds {
        struct {
            alignas(16) int8_t q8[MC * 2304];
            float sc[MC * 72];
            float xp[MC];
        } in;
        struct {
            float prob[2][128];
            int32_t chosen[2][8];
        } tail;
    };
    __shared__ RouterLds u;
    __shared__ uint32_t s_is_last;

    const int tid = threadIdx.x;
    const int wave = tid >> 5;   // 0..1
    const int lane = tid & 31;   // 0..31
    const int m0 = blockIdx.y * MC;
    const int mrows = min(MC, M - m0);
    if (mrows <= 0) return;

    const int nb32 = D >> 5;
    {
        const uint4* src = reinterpret_cast<const uint4*>(X_q8 + static_cast<size_t>(m0) * D);
        uint4* dst = reinterpret_cast<uint4*>(u.in.q8);
        const int n16 = (mrows * D) >> 4;
        for (int i = tid; i < n16; i += 64) dst[i] = src[i];
        for (int i = tid; i < mrows * nb32; i += 64) u.in.sc[i] = X_sc[static_cast<size_t>(m0) * nb32 + i];
        if (tid < mrows) u.in.xp[tid] = X_pin[m0 + tid];
    }
    __syncthreads();

    const int eid = blockIdx.x * 2 + wave;
    if (eid < 128) {
        const uint4* w16 = reinterpret_cast<const uint4*>(W_q8 + static_cast<size_t>(eid) * D);
        const half_t* wsc = W_sc + static_cast<size_t>(eid) * nb32;
        const float wpin = W_pin[eid];
        float acc[MC];
#pragma unroll
        for (int m = 0; m < MC; ++m) acc[m] = 0.0f;
        const int nc16 = D >> 4;
        for (int c = lane; c < nc16; c += 32) {
            const uint4 w = w16[c];
            const int b = c >> 1;
            const float ws = static_cast<float>(wsc[b]);
#pragma unroll
            for (int m = 0; m < MC; ++m) {
                if (m < mrows) {
                    const uint4 a = *reinterpret_cast<const uint4*>(u.in.q8 + m * D + (c << 4));
                    int p = sdot4_i32(static_cast<int>(w.x), static_cast<int>(a.x), 0);
                    p = sdot4_i32(static_cast<int>(w.y), static_cast<int>(a.y), p);
                    p = sdot4_i32(static_cast<int>(w.z), static_cast<int>(a.z), p);
                    p = sdot4_i32(static_cast<int>(w.w), static_cast<int>(a.w), p);
                    acc[m] = fmaf(static_cast<float>(p), ws * u.in.sc[m * nb32 + b], acc[m]);
                }
            }
        }
#pragma unroll
        for (int m = 0; m < MC; ++m) {
            const float s = wave32_sum(acc[m]);
            if (lane == 0 && m < mrows) {
                __hip_atomic_store(logits_buf + static_cast<size_t>(m0 + m) * 128u + eid,
                                   fmaf(wpin, u.in.xp[m], s),
                                   __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            }
        }
    }
    __syncthreads();

    if (tid == 0) {
        const uint32_t prev = __hip_atomic_fetch_add(&sync_cnt[blockIdx.y], 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
        if (prev == 63u) {
            __hip_atomic_store(&sync_cnt[blockIdx.y], 0u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
            s_is_last = 1u;
        } else {
            s_is_last = 0u;
        }
    }
    __syncthreads();
    if (!s_is_last) return;

    for (int m = wave; m < mrows; m += 2) {
        const int gm = m0 + m;
        float prob[4], sc[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int e = j * 32 + lane;
            const float lg = __hip_atomic_load(logits_buf + static_cast<size_t>(gm) * 128u + e,
                                               __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            float p = 1.0f / (1.0f + __expf(-lg));
            if (!(p == p)) p = 0.0f;
            prob[j] = p;
            if (ta.on) u.tail.prob[wave][e] = p;
            float s = p + (bias ? bias[e] : 0.0f);
            if (!(s == s)) s = -1e29f;
            sc[j] = s;
        }
        int32_t my_win_id = 0;
        float my_win_p = 0.0f;
        float wsum = 0.0f;
        for (int k = 0; k < K_top; ++k) {
            float bv = sc[0];
            int32_t bi = lane;
#pragma unroll
            for (int j = 1; j < 4; ++j) {
                if (sc[j] > bv) { bv = sc[j]; bi = j * 32 + lane; }
            }
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const float ov = __shfl_xor(bv, off, 32);
                const int32_t oi = __shfl_xor(bi, off, 32);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
            }
            float win_p = 0.0f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                if (j * 32 + lane == bi) {
                    win_p = prob[j];
                    sc[j] = -1e30f;
                }
            }
            win_p = __shfl(win_p, bi & 31, 32);
            wsum += win_p;
            if (lane == k) { my_win_id = bi; my_win_p = win_p; }
            if (ta.on && lane == 0) u.tail.chosen[wave][k] = bi;
        }
        if (ta.on) {
            if (lane == 0) {
                strata::inkling2::hip::hip_tail_apply(u.tail.prob[wave], u.tail.chosen[wave], K_top, wsum, route_scale, ta, gm, topk_ids, topk_weights);
            }
        } else if (lane < K_top) {
            const float inv_w = route_scale / (wsum + 1e-20f);
            topk_ids[gm * K_top + lane] = my_win_id;
            topk_weights[gm * K_top + lane] = my_win_p * inv_w;
        }
    }
#else
    (void)W_q8; (void)W_sc; (void)W_pin; (void)X_q8; (void)X_sc; (void)X_pin;
    (void)bias; (void)logits_buf; (void)topk_ids; (void)topk_weights; (void)sync_cnt;
    (void)M; (void)D; (void)K_top; (void)route_scale; (void)ta;
#endif
}

// Single-Launch Fused AttnRes Depth Mix + Direct Split + Loop-Controller RMS (c & msg) for Pass-2 Visits!
// 3-Barrier Wave-0 Parallel Softmax (deletes 25 serial barriers + 42 launches + 864 KB DRAM round-trips/step)!
// Grid: (N_CH, M), Block: 256
template <int N_CH, bool IS_SWA>
__global__ void __launch_bounds__(256, 2) k_r9700_attnres_and_ctrl_rms(
    strata::inkling2::hip::BlockPtrs12 bp,
    int n_blocks,
    const float* __restrict__ cur,
    const float* __restrict__ queries,   // [IS_SWA ? 1 : N_CH, D]
    strata::inkling2::hip::MutFPtr3 dst_f32,
    const float* __restrict__ msg_base,  // [M, 4, D]
    int msg_ch_base,                     // 0 for attn/k/v, 3 for mlp
    float* __restrict__ inv_c_out,       // [N_CH, M]
    float* __restrict__ inv_m_out,       // [N_CH, M]
    int M, int D) {
#if INK_R9700_DEV
    const int ch = blockIdx.x;
    const int m = blockIdx.y;
    if (ch >= N_CH || m >= M) return;
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int d4 = D >> 2;

    __shared__ float s_ss_m[8];
    __shared__ float s_ss_all[16][8];
    __shared__ float s_dot_all[16][8];
    __shared__ float s_scores[16];

    const float4* m4 = reinterpret_cast<const float4*>(msg_base + (static_cast<size_t>(m) * 4 + (msg_ch_base + ch)) * D);
    float ssm = 0.0f;
    for (int i = tid; i < d4; i += 256) {
        const float4 mv = m4[i];
        ssm = fmaf(mv.x, mv.x, fmaf(mv.y, mv.y, fmaf(mv.z, mv.z, fmaf(mv.w, mv.w, ssm))));
    }
    ssm = wave32_sum(ssm);
    if (lane == 0) s_ss_m[wave] = ssm;

    if constexpr (IS_SWA && N_CH == 3) {
        if (ch > 0) {
            __syncthreads();
            if (tid == 0) {
                const float tm = s_ss_m[0] + s_ss_m[1] + s_ss_m[2] + s_ss_m[3] +
                                 s_ss_m[4] + s_ss_m[5] + s_ss_m[6] + s_ss_m[7];
                inv_m_out[ch * M + m] = rsqrtf(tm / static_cast<float>(D) + strata::inkling2::hip::kRmsEps);
            }
            return;
        }
    }

    const int n_states = n_blocks + 1;
    const float inv_sqrt_d = rsqrtf(static_cast<float>(D));
    const float4* q4 = reinterpret_cast<const float4*>(queries + static_cast<size_t>(IS_SWA ? 0 : ch) * D);
    const float4 qv0 = q4[tid];
    const float4 qv1 = q4[tid + 256];
    const float4 qv2 = (tid + 512 < d4) ? q4[tid + 512] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    for (int s = 0; s < n_states; ++s) {
        const float4* sv4 = reinterpret_cast<const float4*>(
            (s < n_blocks) ? (bp.p[s] + static_cast<size_t>(m) * D)
                           : (cur + static_cast<size_t>(m) * D));
        const float4 x0 = sv4[tid];
        const float4 x1 = sv4[tid + 256];
        float ss = fmaf(x0.x, x0.x, fmaf(x0.y, x0.y, fmaf(x0.z, x0.z, x0.w * x0.w)));
        float dot = fmaf(x0.x, qv0.x, fmaf(x0.y, qv0.y, fmaf(x0.z, qv0.z, x0.w * qv0.w)));
        ss = fmaf(x1.x, x1.x, fmaf(x1.y, x1.y, fmaf(x1.z, x1.z, fmaf(x1.w, x1.w, ss))));
        dot = fmaf(x1.x, qv1.x, fmaf(x1.y, qv1.y, fmaf(x1.z, qv1.z, fmaf(x1.w, qv1.w, dot))));
        if (tid + 512 < d4) {
            const float4 x2 = sv4[tid + 512];
            ss = fmaf(x2.x, x2.x, fmaf(x2.y, x2.y, fmaf(x2.z, x2.z, fmaf(x2.w, x2.w, ss))));
            dot = fmaf(x2.x, qv2.x, fmaf(x2.y, qv2.y, fmaf(x2.z, qv2.z, fmaf(x2.w, qv2.w, dot))));
        }
        ss = wave32_sum(ss);
        dot = wave32_sum(dot);
        if (lane == 0) {
            s_ss_all[s][wave] = ss;
            s_dot_all[s][wave] = dot;
        }
    }
    __syncthreads();

    if (wave == 0) {
        if (lane == 0) {
            const float tm = s_ss_m[0] + s_ss_m[1] + s_ss_m[2] + s_ss_m[3] +
                             s_ss_m[4] + s_ss_m[5] + s_ss_m[6] + s_ss_m[7];
            inv_m_out[ch * M + m] = rsqrtf(tm / static_cast<float>(D) + strata::inkling2::hip::kRmsEps);
        }
        float sc = -1e30f;
        float ir = 0.0f;
        if (lane < n_states) {
            const float tss = s_ss_all[lane][0] + s_ss_all[lane][1] + s_ss_all[lane][2] + s_ss_all[lane][3] +
                              s_ss_all[lane][4] + s_ss_all[lane][5] + s_ss_all[lane][6] + s_ss_all[lane][7];
            const float tdot = s_dot_all[lane][0] + s_dot_all[lane][1] + s_dot_all[lane][2] + s_dot_all[lane][3] +
                               s_dot_all[lane][4] + s_dot_all[lane][5] + s_dot_all[lane][6] + s_dot_all[lane][7];
            ir = rsqrtf(tss / static_cast<float>(D) + strata::inkling2::hip::kRmsEps);
            sc = tdot * ir * inv_sqrt_d;
        }
        const float mx = wave32_max(sc);
        const float ex = (lane < n_states) ? __expf(sc - mx) : 0.0f;
        const float sm = wave32_sum(ex);
        if (lane < n_states) {
            s_scores[lane] = (ex / fmaxf(sm, 1e-30f)) * ir;
        }
    }
    __syncthreads();

    float oss = 0.0f;
    float4* out4 = reinterpret_cast<float4*>(dst_f32.p[ch] + static_cast<size_t>(m) * D);
    for (int i = tid; i < d4; i += 256) {
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (int s = 0; s < n_states; ++s) {
            const float4* sv4 = reinterpret_cast<const float4*>(
                (s < n_blocks) ? (bp.p[s] + static_cast<size_t>(m) * D)
                               : (cur + static_cast<size_t>(m) * D));
            const float4 x = sv4[i];
            const float w = s_scores[s];
            a0 = fmaf(w, x.x, a0); a1 = fmaf(w, x.y, a1);
            a2 = fmaf(w, x.z, a2); a3 = fmaf(w, x.w, a3);
        }
        out4[i] = make_float4(a0, a1, a2, a3);
        oss = fmaf(a0, a0, fmaf(a1, a1, fmaf(a2, a2, fmaf(a3, a3, oss))));
    }
    oss = wave32_sum(oss);
    if (lane == 0) s_ss_m[wave] = oss;
    __syncthreads();
    if (tid == 0) {
        const float tot = s_ss_m[0] + s_ss_m[1] + s_ss_m[2] + s_ss_m[3] +
                          s_ss_m[4] + s_ss_m[5] + s_ss_m[6] + s_ss_m[7];
        const float ic = rsqrtf(tot / static_cast<float>(D) + strata::inkling2::hip::kRmsEps);
        if constexpr (IS_SWA && N_CH == 3) {
            inv_c_out[0 * M + m] = ic;
            inv_c_out[1 * M + m] = ic;
            inv_c_out[2 * M + m] = ic;
        } else {
            inv_c_out[ch * M + m] = ic;
        }
    }
#else
    (void)bp; (void)n_blocks; (void)cur; (void)queries; (void)dst_f32;
    (void)msg_base; (void)msg_ch_base; (void)inv_c_out; (void)inv_m_out; (void)M; (void)D;
#endif
}

// High-Occupancy 256-thread 4-lane/col Loop Controller Up-Projection (64 cols/CTA -> 36/108 CTAs at B=1, saturating all 64 CUs!)
// Grid: ((D + 63) / 64, M, N_CH), Block: 256
template <bool BF16_W, int N_CH>
__global__ void __launch_bounds__(256) k_r9700_loop_ctrl_up_fast(
    strata::inkling2::hip::FPtr3 cur_in,
    const float* __restrict__ msg_base, // [M, 4, D]
    int msg_ch_base,                    // 0 for attn/k/v, 3 for mlp
    const float* __restrict__ gate_in,  // [N_CH, M, rank]
    strata::inkling2::hip::Ptr3 w_gain,
    strata::inkling2::hip::Ptr3 w_forget,
    strata::inkling2::hip::MutFPtr3 out_ptrs,
    int M, int D, int rank) {
#if INK_R9700_DEV
    const int tid = threadIdx.x;
    const int col_sub = tid >> 2;   // 0..63
    const int rl = tid & 3;         // 0..3
    const int d = blockIdx.x * 64 + col_sub;
    const int m = blockIdx.y;
    const int ch = blockIdx.z;
    if (m >= M || ch >= N_CH) return;

    __shared__ alignas(16) float s_gate[64];
    if (tid < rank) {
        s_gate[tid] = gate_in[(static_cast<size_t>(ch) * M + m) * rank + tid];
    }
    __syncthreads();
    if (d >= D) return;

    float g_acc = 0.0f, f_acc = 0.0f;
    if constexpr (BF16_W) {
        const uint16_t* wg = static_cast<const uint16_t*>(w_gain.p[ch]) + static_cast<size_t>(d) * rank;
        const uint16_t* wf = static_cast<const uint16_t*>(w_forget.p[ch]) + static_cast<size_t>(d) * rank;
        for (int r = rl * 8; r < rank; r += 32) {
            const uint4 g8 = *reinterpret_cast<const uint4*>(wg + r);
            const uint4 f8 = *reinterpret_cast<const uint4*>(wf + r);
            const float4 gr0 = *reinterpret_cast<const float4*>(s_gate + r);
            const float4 gr1 = *reinterpret_cast<const float4*>(s_gate + r + 4);
            g_acc = fmaf(bf16_to_f32(g8.x & 0xFFFFu), gr0.x, fmaf(bf16_to_f32(g8.x >> 16), gr0.y,
                    fmaf(bf16_to_f32(g8.y & 0xFFFFu), gr0.z, fmaf(bf16_to_f32(g8.y >> 16), gr0.w, g_acc))));
            g_acc = fmaf(bf16_to_f32(g8.z & 0xFFFFu), gr1.x, fmaf(bf16_to_f32(g8.z >> 16), gr1.y,
                    fmaf(bf16_to_f32(g8.w & 0xFFFFu), gr1.z, fmaf(bf16_to_f32(g8.w >> 16), gr1.w, g_acc))));
            f_acc = fmaf(bf16_to_f32(f8.x & 0xFFFFu), gr0.x, fmaf(bf16_to_f32(f8.x >> 16), gr0.y,
                    fmaf(bf16_to_f32(f8.y & 0xFFFFu), gr0.z, fmaf(bf16_to_f32(f8.y >> 16), gr0.w, f_acc))));
            f_acc = fmaf(bf16_to_f32(f8.z & 0xFFFFu), gr1.x, fmaf(bf16_to_f32(f8.z >> 16), gr1.y,
                    fmaf(bf16_to_f32(f8.w & 0xFFFFu), gr1.z, fmaf(bf16_to_f32(f8.w >> 16), gr1.w, f_acc))));
        }
    } else {
        const float* wg = static_cast<const float*>(w_gain.p[ch]) + static_cast<size_t>(d) * rank;
        const float* wf = static_cast<const float*>(w_forget.p[ch]) + static_cast<size_t>(d) * rank;
        for (int r = rl; r < rank; r += 4) {
            const float gr = s_gate[r];
            g_acc = fmaf(wg[r], gr, g_acc);
            f_acc = fmaf(wf[r], gr, f_acc);
        }
    }
    g_acc += __shfl_xor(g_acc, 2, 32);
    g_acc += __shfl_xor(g_acc, 1, 32);
    f_acc += __shfl_xor(f_acc, 2, 32);
    f_acc += __shfl_xor(f_acc, 1, 32);
    if (rl == 0) {
        const float c = cur_in.p[ch][static_cast<size_t>(m) * D + d];
        const float mv = msg_base[(static_cast<size_t>(m) * 4 + (msg_ch_base + ch)) * D + d];
        out_ptrs.p[ch][static_cast<size_t>(m) * D + d] = fmaf(1.0f - tanhf(f_acc), c, tanhf(g_acc) * mv);
    }
#else
    (void)cur_in; (void)msg_base; (void)msg_ch_base; (void)gate_in;
    (void)w_gain; (void)w_forget; (void)out_ptrs; (void)M; (void)D; (void)rank;
#endif
}

// Non-Blocking 36-CTA Fused Loop-Controller Up-Projection + RMSNorm + Q8_pin / FP16 Quantization (D == 2304):
//   Self-resetting L2 atomic completion counter + sum-of-squares (100% HIP-Graph replayable, zero spin/deadlock, -48 launches/tok!).
// Grid: (36, M, N_CH), Block: 256
template <bool BF16_W, int N_CH, int MODE = 0>
__global__ void __launch_bounds__(256, 2) k_r9700_loop_ctrl_up_norm_quant(
    strata::inkling2::hip::FPtr3 cur_in,
    const float* __restrict__ msg_base, // [M, 4, D]
    int msg_ch_base,                    // 0 for attn/k/v, 3 for mlp
    const float* __restrict__ gate_in,  // [N_CH, M, rank]
    strata::inkling2::hip::Ptr3 w_gain,
    strata::inkling2::hip::Ptr3 w_forget,
    strata::inkling2::hip::MutFPtr3 out_ptrs,
    strata::inkling2::hip::FPtr3 nw_p,
    int8_t* __restrict__ X_q8,
    float* __restrict__ X_sc,
    float* __restrict__ X_pin,
    half_t* __restrict__ dst_f16,
    float* __restrict__ ctrl_ss,        // float[64] (zeroed at init & self-reset via atomicExch!)
    uint32_t* __restrict__ sync_cnt,    // uint32_t[256] (uses offset 64 + ch * M + m)
    int M, int D, int rank, int pin_col, float eps) {
#if INK_R9700_DEV
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int col_sub = tid >> 2;   // 0..63
    const int rl = tid & 3;         // 0..3
    const int d = blockIdx.x * 64 + col_sub;
    const int m = blockIdx.y;
    const int ch = blockIdx.z;
    if (m >= M || ch >= N_CH) return;

    __shared__ alignas(16) float s_gate[64];
    __shared__ float s_wss[8];
    __shared__ float s_oinv;
    __shared__ uint32_t s_is_last;

    if (tid < rank) {
        s_gate[tid] = gate_in[(static_cast<size_t>(ch) * M + m) * rank + tid];
    }
    __syncthreads();

    float g_acc = 0.0f, f_acc = 0.0f;
    if (d < D) {
        if constexpr (BF16_W) {
            const uint16_t* wg = static_cast<const uint16_t*>(w_gain.p[ch]) + static_cast<size_t>(d) * rank;
            const uint16_t* wf = static_cast<const uint16_t*>(w_forget.p[ch]) + static_cast<size_t>(d) * rank;
            for (int r = rl * 8; r < rank; r += 32) {
                const uint4 g8 = *reinterpret_cast<const uint4*>(wg + r);
                const uint4 f8 = *reinterpret_cast<const uint4*>(wf + r);
                const float4 gr0 = *reinterpret_cast<const float4*>(s_gate + r);
                const float4 gr1 = *reinterpret_cast<const float4*>(s_gate + r + 4);
                g_acc = fmaf(bf16_to_f32(g8.x & 0xFFFFu), gr0.x, fmaf(bf16_to_f32(g8.x >> 16), gr0.y,
                        fmaf(bf16_to_f32(g8.y & 0xFFFFu), gr0.z, fmaf(bf16_to_f32(g8.y >> 16), gr0.w, g_acc))));
                g_acc = fmaf(bf16_to_f32(g8.z & 0xFFFFu), gr1.x, fmaf(bf16_to_f32(g8.z >> 16), gr1.y,
                        fmaf(bf16_to_f32(g8.w & 0xFFFFu), gr1.z, fmaf(bf16_to_f32(g8.w >> 16), gr1.w, g_acc))));
                f_acc = fmaf(bf16_to_f32(f8.x & 0xFFFFu), gr0.x, fmaf(bf16_to_f32(f8.x >> 16), gr0.y,
                        fmaf(bf16_to_f32(f8.y & 0xFFFFu), gr0.z, fmaf(bf16_to_f32(f8.y >> 16), gr0.w, f_acc))));
                f_acc = fmaf(bf16_to_f32(f8.z & 0xFFFFu), gr1.x, fmaf(bf16_to_f32(f8.z >> 16), gr1.y,
                        fmaf(bf16_to_f32(f8.w & 0xFFFFu), gr1.z, fmaf(bf16_to_f32(f8.w >> 16), gr1.w, f_acc))));
            }
        } else {
            const float* wg = static_cast<const float*>(w_gain.p[ch]) + static_cast<size_t>(d) * rank;
            const float* wf = static_cast<const float*>(w_forget.p[ch]) + static_cast<size_t>(d) * rank;
            for (int r = rl; r < rank; r += 4) {
                const float gr = s_gate[r];
                g_acc = fmaf(wg[r], gr, g_acc);
                f_acc = fmaf(wf[r], gr, f_acc);
            }
        }
    }
    g_acc += __shfl_xor(g_acc, 2, 32);
    g_acc += __shfl_xor(g_acc, 1, 32);
    f_acc += __shfl_xor(f_acc, 2, 32);
    f_acc += __shfl_xor(f_acc, 1, 32);

    float y_sq = 0.0f;
    float* row_buf = out_ptrs.p[ch] + static_cast<size_t>(m) * D;
    if (rl == 0 && d < D) {
        const float c = cur_in.p[ch][static_cast<size_t>(m) * D + d];
        const float mv = msg_base[(static_cast<size_t>(m) * 4 + (msg_ch_base + ch)) * D + d];
        const float y_raw = fmaf(1.0f - tanhf(f_acc), c, tanhf(g_acc) * mv);
        __hip_atomic_store(row_buf + d, y_raw, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        y_sq = y_raw * y_raw;
    }
    y_sq = wave32_sum(y_sq);
    if (lane == 0) s_wss[wave] = y_sq;
    __syncthreads();

    const int slot_idx = ch * M + m;
    if (tid == 0) {
        const float cta_ss = s_wss[0] + s_wss[1] + s_wss[2] + s_wss[3] +
                             s_wss[4] + s_wss[5] + s_wss[6] + s_wss[7];
        atomicAdd(&ctrl_ss[slot_idx], cta_ss);
        const uint32_t prev = __hip_atomic_fetch_add(&sync_cnt[64 + slot_idx], 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
        if (prev + 1u == gridDim.x) {
            const float tot_ss = atomicExch(&ctrl_ss[slot_idx], 0.0f);
            __hip_atomic_store(&sync_cnt[64 + slot_idx], 0u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
            s_oinv = rsqrtf(tot_ss / static_cast<float>(D) + eps);
            s_is_last = 1u;
        } else {
            s_is_last = 0u;
        }
    }
    __syncthreads();
    if (!s_is_last) return;

    const float oinv = s_oinv;
    const float* nw = nw_p.p[ch];
    const int nb32 = D >> 5;
    const size_t row_out = static_cast<size_t>(slot_idx);
    for (int b = wave; b < nb32; b += 8) {
        const int col = (b << 5) + lane;
        const float raw_v = __hip_atomic_load(row_buf + col, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        const float y = raw_v * oinv * nw[col];
        row_buf[col] = y;
        if constexpr (MODE == 0) {
            float v = y;
            if (col == pin_col) {
                X_pin[row_out] = v;
                v = 0.0f;
            } else if (pin_col < 0 && b == 0 && lane == 0) {
                X_pin[row_out] = 0.0f;
            }
            const float am = wave32_max(fabsf(v));
            const float sc = (am > 0.0f) ? (am * (1.0f / 127.0f)) : 0.0f;
            const float inv = (am > 0.0f) ? (127.0f / am) : 0.0f;
            int q = __float2int_rn(v * inv);
            q = q < -127 ? -127 : (q > 127 ? 127 : q);
            X_q8[row_out * D + col] = static_cast<int8_t>(q);
            if (lane == 0) X_sc[row_out * nb32 + b] = sc;
        } else {
            dst_f16[row_out * D + col] = static_cast<half_t>(y);
        }
    }
#else
    (void)cur_in; (void)msg_base; (void)msg_ch_base; (void)gate_in;
    (void)w_gain; (void)w_forget; (void)out_ptrs; (void)nw_p;
    (void)X_q8; (void)X_sc; (void)X_pin; (void)dst_f16;
    (void)ctrl_ss; (void)sync_cnt; (void)M; (void)D; (void)rank; (void)pin_col; (void)eps;
#endif
}

// Fused Tree Post-ShortConv + Residual Add / Block-Save (64 threads/CTA -> 4x CTAs across 64 CUs!)
// Grid: ((D + 63) / 64, B), Block: 64
__global__ void __launch_bounds__(64, 8) k_r9700_shortconv4_tree_post(
    const float* __restrict__ in_ptr,               // [B, D]
    const float* __restrict__ sconv_w,              // [D, 4]
    const strata::inkling2::hip::TreeMetaDev* __restrict__ tmeta,
    const uint16_t* __restrict__ hist_visit,        // [max_slots, 3, D]
    uint16_t* __restrict__ tree_rec,                // [kTreeMaxM, D]
    float* __restrict__ cur_inout,                  // [B, D]
    float* __restrict__ bsave_out,                  // [B, D] or nullptr
    int B, int D) {
#if INK_R9700_DEV
    const int d = blockIdx.x * 64 + threadIdx.x;
    const int m = blockIdx.y;
    if (m >= B || d >= D) return;
    const int slot = tmeta->slot;
    const uint16_t* h_slot = hist_visit + static_cast<size_t>(slot) * 3 * D;

    const float x0 = in_ptr[static_cast<size_t>(m) * D + d];
    tree_rec[static_cast<size_t>(m) * D + d] = strata::inkling2::hip::f32_to_bf16(x0);

    auto get_lag = [&](int anc) -> float {
        if (anc >= 0) return bf16_to_f32(f32_to_bf16(in_ptr[static_cast<size_t>(anc) * D + d]));
        const int idx = anc + 3;  // -1 -> 2, -2 -> 1, -3 -> 0
        return (idx >= 0) ? bf16_to_f32(h_slot[static_cast<size_t>(idx) * D + d]) : 0.0f;
    };
    const float h2 = get_lag(tmeta->anc1[m]);
    const float h1 = get_lag(tmeta->anc2[m]);
    const float h0 = get_lag(tmeta->anc3[m]);
    const float4 sw = *reinterpret_cast<const float4*>(sconv_w + static_cast<size_t>(d) * 4);
    const float y = (x0 + sw.x * h0 + sw.y * h1 + sw.z * h2 + sw.w * x0) * 0.44721359549995793f;

    const size_t idx = static_cast<size_t>(m) * D + d;
    if (bsave_out != nullptr) {
        bsave_out[idx] = cur_inout[idx];
        cur_inout[idx] = y;
    } else {
        cur_inout[idx] += y;
    }
#else
    (void)in_ptr; (void)sconv_w; (void)tmeta; (void)hist_visit; (void)tree_rec;
    (void)cur_inout; (void)bsave_out; (void)B; (void)D;
#endif
}

// 64-CU Saturating BF16 Router GEMV [128, 2304] (2 experts per CTA x 4 waves/expert across ALL 64 CUs!)
// Grid: (64, (M + MC - 1) / MC), Block: 256
template <int MC>
__global__ void __launch_bounds__(256, (MC <= 2) ? 2 : 1) k_r9700_router_bf16_64cu(
    const uint16_t* __restrict__ W_bf16,   // [128, 2304]
    const float* __restrict__ X_f32,       // [M, 2304]
    float* __restrict__ logits_out,        // [M, 128]
    int M, int D) {
#if INK_R9700_DEV
    __shared__ alignas(16) float sX[MC * 2304];
    __shared__ float s_part[2][4][MC];

    const int tid = threadIdx.x;
    const int wave = tid >> 5;   // 0..7
    const int lane = tid & 31;
    const int m0 = blockIdx.y * MC;
    const int mrows = min(MC, M - m0);
    if (mrows <= 0) return;

    {
        const float4* src = reinterpret_cast<const float4*>(X_f32 + static_cast<size_t>(m0) * D);
        float4* dst = reinterpret_cast<float4*>(sX);
        const int n4 = (mrows * D) >> 2;
        for (int i = tid; i < n4; i += 256) dst[i] = src[i];
    }
    __syncthreads();

    const int exp_loc = wave >> 2;      // 0..1 (2 experts per CTA)
    const int w_sub   = wave & 3;       // 0..3 (4 waves cooperate on 1 expert!)
    const int eid = blockIdx.x * 2 + exp_loc;
    if (eid >= 128) return;

    const uint4* w8 = reinterpret_cast<const uint4*>(W_bf16 + static_cast<size_t>(eid) * D);
    float acc[MC];
#pragma unroll
    for (int m = 0; m < MC; ++m) acc[m] = 0.0f;

    // D = 2304 = 288 uint4 (8 BF16s); 4 waves * 32 lanes = 128 threads -> 3 passes!
    const int n8 = D >> 3;
    for (int i = w_sub * 32 + lane; i < n8; i += 128) {
        const uint4 wv = w8[i];
        const float wf[8] = {
            bf16_to_f32(wv.x & 0xFFFFu), bf16_to_f32(wv.x >> 16),
            bf16_to_f32(wv.y & 0xFFFFu), bf16_to_f32(wv.y >> 16),
            bf16_to_f32(wv.z & 0xFFFFu), bf16_to_f32(wv.z >> 16),
            bf16_to_f32(wv.w & 0xFFFFu), bf16_to_f32(wv.w >> 16)
        };
#pragma unroll
        for (int m = 0; m < MC; ++m) {
            if (m < mrows) {
                const float4 x0 = *reinterpret_cast<const float4*>(sX + m * D + i * 8);
                const float4 x1 = *reinterpret_cast<const float4*>(sX + m * D + i * 8 + 4);
                acc[m] = fmaf(wf[0], x0.x, fmaf(wf[1], x0.y, fmaf(wf[2], x0.z, fmaf(wf[3], x0.w, acc[m]))));
                acc[m] = fmaf(wf[4], x1.x, fmaf(wf[5], x1.y, fmaf(wf[6], x1.z, fmaf(wf[7], x1.w, acc[m]))));
            }
        }
    }
#pragma unroll
    for (int m = 0; m < MC; ++m) {
        const float s = wave32_sum(acc[m]);
        if (lane == 0 && m < mrows) s_part[exp_loc][w_sub][m] = s;
    }
    __syncthreads();
    if (w_sub == 0 && lane < mrows) {
        logits_out[static_cast<size_t>(m0 + lane) * 128 + eid] =
            s_part[exp_loc][0][lane] + s_part[exp_loc][1][lane] +
            s_part[exp_loc][2][lane] + s_part[exp_loc][3][lane];
    }
#else
    (void)W_bf16; (void)X_f32; (void)logits_out; (void)M; (void)D;
#endif
}

// Zero-Barrier 1-Wave32 Exact Top-8 Sigmoid Router (replaces 16-barrier 128-thread k4_moe_router_topk!):
// Grid: (M,), Block: 32
__global__ void __launch_bounds__(32) k_r9700_router_topk8_w32(
    const float* __restrict__ logits,       // [M, 128]
    const float* __restrict__ bias,         // [128] or nullptr
    int32_t* __restrict__ topk_ids,         // [M, K_top]
    float* __restrict__ topk_weights,       // [M, K_top]
    int M, int K_top, float route_scale,
    strata::inkling2::hip::HipTailArgs ta) {
#if INK_R9700_DEV
    const int m = blockIdx.x;
    if (m >= M) return;
    const int lane = threadIdx.x;
    __shared__ float s_prob[128];
    __shared__ int32_t s_chosen[8];

    float prob[4];
    float sc[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int e = j * 32 + lane;
        const float lg = logits[static_cast<size_t>(m) * 128 + e];
        float p = 1.0f / (1.0f + __expf(-lg));
        if (!(p == p)) p = 0.0f;
        prob[j] = p;
        if (ta.on) s_prob[e] = p;
        float s = p + (bias ? bias[e] : 0.0f);
        if (!(s == s)) s = -1e29f;
        sc[j] = s;
    }

    int32_t my_win_id = 0;
    float my_win_p = 0.0f;
    float wsum = 0.0f;
    for (int k = 0; k < K_top; ++k) {
        float bv = sc[0];
        int32_t bi = lane;
#pragma unroll
        for (int j = 1; j < 4; ++j) {
            if (sc[j] > bv) { bv = sc[j]; bi = j * 32 + lane; }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor(bv, off, 32);
            const int32_t oi = __shfl_xor(bi, off, 32);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        float win_p = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (j * 32 + lane == bi) {
                win_p = prob[j];
                sc[j] = -1e30f;
            }
        }
        win_p = __shfl(win_p, bi & 31, 32);
        wsum += win_p;
        if (lane == k) { my_win_id = bi; my_win_p = win_p; }
        if (ta.on && lane == 0) s_chosen[k] = bi;
    }

    if (ta.on) {
        if (lane == 0) {
            strata::inkling2::hip::hip_tail_apply(s_prob, s_chosen, K_top, wsum, route_scale, ta, m, topk_ids, topk_weights);
        }
    } else if (lane < K_top) {
        const float inv_w = route_scale / (wsum + 1e-20f);
        topk_ids[m * K_top + lane] = my_win_id;
        topk_weights[m * K_top + lane] = my_win_p * inv_w;
    }
#else
    (void)logits; (void)bias; (void)topk_ids; (void)topk_weights;
    (void)M; (void)K_top; (void)route_scale; (void)ta;
#endif
}

// Non-Blocking Single-Launch 64-CU Fused BF16 Router GEMV + Exact Top-8 Sigmoid Selection (-48 launches/tok!):
//   Self-resetting L2 atomic completion counter (100% HIP-Graph replayable, zero spin/deadlock, GL0-cache-safe!).
// Grid: (64, (M + MC - 1) / MC), Block: 256
template <int MC>
__global__ void __launch_bounds__(256, (MC <= 2) ? 2 : 1) k_r9700_router_bf16_topk8_64cu(
    const uint16_t* __restrict__ W_bf16,   // [128, 2304]
    const float* __restrict__ X_f32,       // [M, 2304]
    const float* __restrict__ bias,        // [128] or nullptr
    float* __restrict__ logits_buf,        // [M, 128]
    int32_t* __restrict__ topk_ids,        // [M, K_top]
    float* __restrict__ topk_weights,      // [M, K_top]
    uint32_t* __restrict__ sync_cnt,       // uint32_t[256] (uses offset 0 + blockIdx.y)
    int M, int D, int K_top, float route_scale,
    strata::inkling2::hip::HipTailArgs ta) {
#if INK_R9700_DEV
    __shared__ alignas(16) float sX[MC * 2304];
    __shared__ float s_part[2][4][MC];
    __shared__ uint32_t s_is_last;
    __shared__ float s_prob[MC][128];
    __shared__ int32_t s_chosen[MC][8];

    const int tid = threadIdx.x;
    const int wave = tid >> 5;   // 0..7
    const int lane = tid & 31;
    const int m0 = blockIdx.y * MC;
    const int mrows = min(MC, M - m0);
    if (mrows <= 0) return;

    {
        const float4* src = reinterpret_cast<const float4*>(X_f32 + static_cast<size_t>(m0) * D);
        float4* dst = reinterpret_cast<float4*>(sX);
        const int n4 = (mrows * D) >> 2;
        for (int i = tid; i < n4; i += 256) dst[i] = src[i];
    }
    __syncthreads();

    const int exp_loc = wave >> 2;      // 0..1 (2 experts per CTA)
    const int w_sub   = wave & 3;       // 0..3 (4 waves cooperate on 1 expert!)
    const int eid = blockIdx.x * 2 + exp_loc;

    if (eid < 128) {
        const uint4* w8 = reinterpret_cast<const uint4*>(W_bf16 + static_cast<size_t>(eid) * D);
        float acc[MC];
#pragma unroll
        for (int m = 0; m < MC; ++m) acc[m] = 0.0f;

        const int n8 = D >> 3;
        for (int i = w_sub * 32 + lane; i < n8; i += 128) {
            const uint4 wv = w8[i];
            const float wf[8] = {
                bf16_to_f32(wv.x & 0xFFFFu), bf16_to_f32(wv.x >> 16),
                bf16_to_f32(wv.y & 0xFFFFu), bf16_to_f32(wv.y >> 16),
                bf16_to_f32(wv.z & 0xFFFFu), bf16_to_f32(wv.z >> 16),
                bf16_to_f32(wv.w & 0xFFFFu), bf16_to_f32(wv.w >> 16)
            };
#pragma unroll
            for (int m = 0; m < MC; ++m) {
                if (m < mrows) {
                    const float4 x0 = *reinterpret_cast<const float4*>(sX + m * D + i * 8);
                    const float4 x1 = *reinterpret_cast<const float4*>(sX + m * D + i * 8 + 4);
                    acc[m] = fmaf(wf[0], x0.x, fmaf(wf[1], x0.y, fmaf(wf[2], x0.z, fmaf(wf[3], x0.w, acc[m]))));
                    acc[m] = fmaf(wf[4], x1.x, fmaf(wf[5], x1.y, fmaf(wf[6], x1.z, fmaf(wf[7], x1.w, acc[m]))));
                }
            }
        }
#pragma unroll
        for (int m = 0; m < MC; ++m) {
            const float s = wave32_sum(acc[m]);
            if (lane == 0 && m < mrows) s_part[exp_loc][w_sub][m] = s;
        }
    }
    __syncthreads();

    if (eid < 128 && w_sub == 0 && lane < mrows) {
        const float lg = s_part[exp_loc][0][lane] + s_part[exp_loc][1][lane] +
                         s_part[exp_loc][2][lane] + s_part[exp_loc][3][lane];
        __hip_atomic_store(logits_buf + static_cast<size_t>(m0 + lane) * 128u + eid, lg,
                           __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    }
    __syncthreads();

    if (tid == 0) {
        const uint32_t prev = __hip_atomic_fetch_add(&sync_cnt[blockIdx.y], 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
        if (prev == 63u) {
            __hip_atomic_store(&sync_cnt[blockIdx.y], 0u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
            s_is_last = 1u;
        } else {
            s_is_last = 0u;
        }
    }
    __syncthreads();
    if (!s_is_last || wave >= mrows) return;

    const int gm = m0 + wave;
    float prob[4];
    float sc[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int e = j * 32 + lane;
        const float lg = __hip_atomic_load(logits_buf + static_cast<size_t>(gm) * 128u + e,
                                           __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        float p = 1.0f / (1.0f + __expf(-lg));
        if (!(p == p)) p = 0.0f;
        prob[j] = p;
        if (ta.on) s_prob[wave][e] = p;
        float s = p + (bias ? bias[e] : 0.0f);
        if (!(s == s)) s = -1e29f;
        sc[j] = s;
    }

    int32_t my_win_id = 0;
    float my_win_p = 0.0f;
    float wsum = 0.0f;
    for (int k = 0; k < K_top; ++k) {
        float bv = sc[0];
        int32_t bi = lane;
#pragma unroll
        for (int j = 1; j < 4; ++j) {
            if (sc[j] > bv) { bv = sc[j]; bi = j * 32 + lane; }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor(bv, off, 32);
            const int32_t oi = __shfl_xor(bi, off, 32);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        float win_p = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (j * 32 + lane == bi) {
                win_p = prob[j];
                sc[j] = -1e30f;
            }
        }
        win_p = __shfl(win_p, bi & 31, 32);
        wsum += win_p;
        if (lane == k) { my_win_id = bi; my_win_p = win_p; }
        if (ta.on && lane == 0) s_chosen[wave][k] = bi;
    }

    if (ta.on) {
        if (lane == 0) {
            strata::inkling2::hip::hip_tail_apply(s_prob[wave], s_chosen[wave], K_top, wsum, route_scale, ta, gm, topk_ids, topk_weights);
        }
    } else if (lane < K_top) {
        const float inv_w = route_scale / (wsum + 1e-20f);
        topk_ids[gm * K_top + lane] = my_win_id;
        topk_weights[gm * K_top + lane] = my_win_p * inv_w;
    }
#else
    (void)W_bf16; (void)X_f32; (void)bias; (void)logits_buf;
    (void)topk_ids; (void)topk_weights; (void)sync_cnt;
    (void)M; (void)D; (void)K_top; (void)route_scale; (void)ta;
#endif
}

// Single-Launch Concurrent Top-8 Sigmoid Router + mlpin Q8_pin / FP16 Quantization (D = 2304):
//   blockIdx.x == 0: exact Top-8 Sigmoid selection (+ HipTailArgs) for token m
//   blockIdx.x == 1..9: 9 CTAs x 8 waves = 72 blocks of 32 -> quantize mlpin[m] -> X_q8/X_sc/X_pin (IS_SF4) or mlpf16 (!IS_SF4)!
// Grid: (10, M), Block: 256
template <bool IS_SF4>
__global__ void __launch_bounds__(256) k_r9700_topk8_and_quant_act(
    const float* __restrict__ logits,      // [M, 128]
    const float* __restrict__ bias,        // [128] or nullptr
    const float* __restrict__ mlpin,       // [M, D]
    int8_t* __restrict__ X_q8,             // [M, D] (when IS_SF4)
    float* __restrict__ X_sc,              // [M, D/32] (when IS_SF4)
    float* __restrict__ X_pin,             // [M] (when IS_SF4)
    half_t* __restrict__ mlpf16,           // [M, D] (when !IS_SF4)
    int32_t* __restrict__ topk_ids,        // [M, K_top]
    float* __restrict__ topk_weights,      // [M, K_top]
    int M, int D, int K_top, int pin_col, float route_scale,
    strata::inkling2::hip::HipTailArgs ta) {
#if INK_R9700_DEV
    const int m = blockIdx.y;
    if (m >= M) return;
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;

    if (blockIdx.x == 0) {
        __shared__ float s_prob[128];
        __shared__ float s_wmax[4];
        __shared__ int32_t s_wid[4];
        __shared__ int32_t s_chosen[8];

        float my_sc = -1e30f;
        if (tid < 128) {
            const float lg = logits[static_cast<size_t>(m) * 128 + tid];
            float p = 1.0f / (1.0f + __expf(-lg));
            if (!(p == p)) p = 0.0f;
            s_prob[tid] = p;
            my_sc = p + (bias ? bias[tid] : 0.0f);
            if (!(my_sc == my_sc)) my_sc = -1e29f;
        }
        __syncthreads();

        for (int k = 0; k < K_top; ++k) {
            if (tid < 128) {
                float bv = my_sc;
                int32_t bi = tid;
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    const float ov = __shfl_xor(bv, off, 32);
                    const int32_t oi = __shfl_xor(bi, off, 32);
                    if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
                }
                if (lane == 0) { s_wmax[wave] = bv; s_wid[wave] = bi; }
            }
            __syncthreads();
            if (tid == 0) {
                float gv = s_wmax[0]; int32_t gi = s_wid[0];
                for (int w = 1; w < 4; ++w) {
                    if (s_wmax[w] > gv || (s_wmax[w] == gv && s_wid[w] < gi)) { gv = s_wmax[w]; gi = s_wid[w]; }
                }
                s_chosen[k] = gi;
            }
            __syncthreads();
            if (tid == s_chosen[k]) my_sc = -1e30f;
        }
        if (tid == 0) {
            float wsum = 0.0f;
            for (int k = 0; k < K_top; ++k) wsum += s_prob[s_chosen[k]];
            if (ta.on) {
                strata::inkling2::hip::hip_tail_apply(s_prob, s_chosen, K_top, wsum, route_scale, ta, m, topk_ids, topk_weights);
            } else {
                const float inv_w = route_scale / (wsum + 1e-20f);
                for (int k = 0; k < K_top; ++k) {
                    const int best_e = s_chosen[k];
                    topk_ids[m * K_top + k] = best_e;
                    topk_weights[m * K_top + k] = s_prob[best_e] * inv_w;
                }
            }
        }
        return;
    }

    const int qb = static_cast<int>(blockIdx.x) - 1;  // 0..8
    const float* src = mlpin + static_cast<size_t>(m) * D;
    if constexpr (IS_SF4) {
        const int nb32 = D >> 5;
        const int b = qb * 8 + wave;
        if (b >= nb32) return;
        const int col = (b << 5) + lane;
        float v = src[col];
        if (col == pin_col) {
            X_pin[m] = v;
            v = 0.0f;
        } else if (pin_col < 0 && b == 0 && lane == 0) {
            X_pin[m] = 0.0f;
        }
        const float am = wave32_max(fabsf(v));
        const float sc = (am > 0.0f) ? (am * (1.0f / 127.0f)) : 0.0f;
        const float inv = (am > 0.0f) ? (127.0f / am) : 0.0f;
        int q = __float2int_rn(v * inv);
        q = q < -127 ? -127 : (q > 127 ? 127 : q);
        X_q8[static_cast<size_t>(m) * D + col] = static_cast<int8_t>(q);
        if (lane == 0) X_sc[static_cast<size_t>(m) * nb32 + b] = sc;
    } else {
        const int col = qb * 256 + tid;
        if (col < D) mlpf16[static_cast<size_t>(m) * D + col] = static_cast<half_t>(src[col]);
    }
#else
    (void)logits; (void)bias; (void)mlpin; (void)X_q8; (void)X_sc; (void)X_pin; (void)mlpf16;
    (void)topk_ids; (void)topk_weights; (void)M; (void)D; (void)K_top; (void)pin_col; (void)route_scale; (void)ta;
#endif
}

// Double-Buffered 26 KB LDS 2x-Rate wmma_i8_k32 (383 TOPS!) Trunk GEMM (BM=64, BN=128, BK=64)
// With 8-wide M-group MALL swizzle + optional direct (q, r, gatea, k_raw, v_raw) scatter!
// Grid: (((M + 63)/64) * ((N + 127)/128),), Block: 256 (2 WG/CU = 16 waves/CU!)
template <bool SPLIT_QKVRG>
__global__ void __launch_bounds__(256, 2) k_r9700_q8pin_wmma_64x128(
    const int8_t* __restrict__ W_q8,
    const half_t* __restrict__ W_sc,
    const float* __restrict__ W_pin,
    const int8_t* __restrict__ X_q8,
    const float* __restrict__ X_sc,
    const float* __restrict__ X_pin,
    float* __restrict__ Y_out,
    float* __restrict__ q_out,
    float* __restrict__ r_out,
    float* __restrict__ g_out,
    float* __restrict__ k_out,
    float* __restrict__ v_out,
    int M, int N, int K, int q_dim, int r_dim, int kv_dim) {
#if INK_R9700_DEV && INK_GFX12
    constexpr int BM = 64, BN = 128, BK = 64;
    const int n_mb = (M + BM - 1) / BM;
    const int n_nb = (N + BN - 1) / BN;
    const int bid = blockIdx.x;
    if (bid >= n_mb * n_nb) return;

    constexpr int G = 8;
    const int grp_id = bid / (G * n_nb);
    const int first_m = grp_id * G;
    const int grp_m = min(n_mb - first_m, G);
    const int in_grp = bid % (grp_m * n_nb);
    const int m_blk = (first_m + (in_grp % grp_m)) * BM;
    const int n_blk = (in_grp / grp_m) * BN;

    __shared__ alignas(16) int8_t sAq[2][BM * BK];   //  8 KB
    __shared__ alignas(16) int8_t sBq[2][BN * BK];   // 16 KB
    __shared__ float  sAs[2][BM * 2];                //  1 KB
    __shared__ half_t sBs[2][BN * 2];                //  1 KB -> 26 KB total!

    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int l16 = lane & 15;
    const int hi = lane >> 4;
    const int wm = wave >> 1;  // 0..3
    const int wn = wave & 1;   // 0..1
    const int nb32 = K >> 5;
    const int r_x = tid >> 2, b4_x = tid & 3;
    const int gm_x = m_blk + r_x;
    const int gn0_w = n_blk + r_x, gn1_w = n_blk + r_x + 64;
    const int gn_s = n_blk + (tid >> 1), g2_s = tid & 1;

    auto prefetch = [&](int k0, uint4& rx, float& rxs, uint4& rw0, uint4& rw1, half_t& rws) {
        if (gm_x < M) {
            rx = *reinterpret_cast<const uint4*>(X_q8 + static_cast<size_t>(gm_x) * K + k0 + b4_x * 16);
            rxs = ((b4_x & 1) == 0) ? X_sc[static_cast<size_t>(gm_x) * nb32 + (k0 >> 5) + (b4_x >> 1)] : 0.0f;
        } else {
            rx = make_uint4(0, 0, 0, 0);
            rxs = 0.0f;
        }
        rw0 = (gn0_w < N) ? *reinterpret_cast<const uint4*>(W_q8 + static_cast<size_t>(gn0_w) * K + k0 + b4_x * 16) : make_uint4(0, 0, 0, 0);
        rw1 = (gn1_w < N) ? *reinterpret_cast<const uint4*>(W_q8 + static_cast<size_t>(gn1_w) * K + k0 + b4_x * 16) : make_uint4(0, 0, 0, 0);
        rws = (gn_s < N) ? W_sc[static_cast<size_t>(gn_s) * nb32 + (k0 >> 5) + g2_s] : static_cast<half_t>(0.0f);
    };
    auto commit = [&](int buf, const uint4& rx, float rxs, const uint4& rw0, const uint4& rw1, half_t rws) {
        *reinterpret_cast<uint4*>(&sAq[buf][swz64(r_x, b4_x)]) = rx;
        if ((b4_x & 1) == 0) sAs[buf][r_x * 2 + (b4_x >> 1)] = rxs;
        *reinterpret_cast<uint4*>(&sBq[buf][swz64(r_x +  0, b4_x)]) = rw0;
        *reinterpret_cast<uint4*>(&sBq[buf][swz64(r_x + 64, b4_x)]) = rw1;
        sBs[buf][(tid >> 1) * 2 + g2_s] = rws;
    };

    uint4 rx_p, rw0_p, rw1_p;
    float rxs_p;
    half_t rws_p;
    prefetch(0, rx_p, rxs_p, rw0_p, rw1_p, rws_p);
    commit(0, rx_p, rxs_p, rw0_p, rw1_p, rws_p);
    sync_lds();

    fv8 acc[4] = {fv8_zero(), fv8_zero(), fv8_zero(), fv8_zero()};
    int buf = 0;
    for (int k0 = 0; k0 < K; k0 += BK) {
        const int kn = k0 + BK;
        if (kn < K) prefetch(kn, rx_p, rxs_p, rw0_p, rw1_p, rws_p);

#pragma unroll
        for (int s = 0; s < 2; ++s) {
            float xd[8];
#pragma unroll
            for (int r = 0; r < 8; ++r) xd[r] = sAs[buf][(wm * 16 + 8 * hi + r) * 2 + s];
            const iv4 a = __builtin_bit_cast(iv4, *reinterpret_cast<const uint4*>(&sAq[buf][swz64(wm * 16 + l16, 2 * s + hi)]));
            iv4 b[4];
            float ws[4];
#pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const int n_row = wn * 64 + ni * 16 + l16;
                b[ni] = __builtin_bit_cast(iv4, *reinterpret_cast<const uint4*>(&sBq[buf][swz64(n_row, 2 * s + hi)]));
                ws[ni] = static_cast<float>(sBs[buf][n_row * 2 + s]);
            }
            const iv8 p0 = strata::inkling2::hip::wmma_i8_k32(a, b[0], iv8_zero());
            const iv8 p1 = strata::inkling2::hip::wmma_i8_k32(a, b[1], iv8_zero());
            const iv8 p2 = strata::inkling2::hip::wmma_i8_k32(a, b[2], iv8_zero());
            const iv8 p3 = strata::inkling2::hip::wmma_i8_k32(a, b[3], iv8_zero());
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                acc[0][r] = fmaf(static_cast<float>(p0[r]), xd[r] * ws[0], acc[0][r]);
                acc[1][r] = fmaf(static_cast<float>(p1[r]), xd[r] * ws[1], acc[1][r]);
                acc[2][r] = fmaf(static_cast<float>(p2[r]), xd[r] * ws[2], acc[2][r]);
                acc[3][r] = fmaf(static_cast<float>(p3[r]), xd[r] * ws[3], acc[3][r]);
            }
        }
        if (kn < K) {
            const int nb = buf ^ 1;
            commit(nb, rx_p, rxs_p, rw0_p, rw1_p, rws_p);
            sync_lds();
            buf = nb;
        }
    }

    float xp[8];
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        const int gm = m_blk + wm * 16 + 8 * hi + r;
        xp[r] = (gm < M) ? X_pin[gm] : 0.0f;
    }
    const int qrg_n = 2 * q_dim + r_dim;
#pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
        const int gn = n_blk + wn * 64 + ni * 16 + l16;
        if (gn < N) {
            const float wp = W_pin[gn];
            float* dst_ptr = Y_out;
            int dst_stride = N, dst_col = gn;
            if constexpr (SPLIT_QKVRG) {
                if (gn < q_dim) { dst_ptr = q_out; dst_stride = q_dim; dst_col = gn; }
                else if (gn < q_dim + r_dim) { dst_ptr = r_out; dst_stride = r_dim; dst_col = gn - q_dim; }
                else if (gn < qrg_n) { dst_ptr = g_out; dst_stride = q_dim; dst_col = gn - (q_dim + r_dim); }
                else if (gn < qrg_n + kv_dim) { dst_ptr = k_out; dst_stride = kv_dim; dst_col = gn - qrg_n; }
                else { dst_ptr = v_out; dst_stride = kv_dim; dst_col = gn - (qrg_n + kv_dim); }
            }
            if (dst_ptr != nullptr) {
#pragma unroll
                for (int r = 0; r < 8; ++r) {
                    const int gm = m_blk + wm * 16 + 8 * hi + r;
                    if (gm < M) {
                        dst_ptr[static_cast<size_t>(gm) * dst_stride + dst_col] = fmaf(wp, xp[r], acc[ni][r]);
                    }
                }
            }
        }
    }
#else
    (void)W_q8; (void)W_sc; (void)W_pin; (void)X_q8; (void)X_sc; (void)X_pin;
    (void)Y_out; (void)q_out; (void)r_out; (void)g_out; (void)k_out; (void)v_out;
    (void)M; (void)N; (void)K; (void)q_dim; (void)r_dim; (void)kv_dim;
#endif
}

// High-Batch (B >= 256: 4K/32K Prefill & C64 Prefill!) 128x128 2x-Rate wmma_i8_k32 Trunk GEMM:
// 17.5 KB LDS + Register Global Prefetch -> 2 WGs/CU (100% 32-wave/WGP occupancy!) & 2.0x fewer W_q8 DRAM reads!
// Grid: (((M + 127)/128) * ((N + 127)/128),), Block: 256
template <bool SPLIT_QKVRG>
__global__ void __launch_bounds__(256, 2) k_r9700_q8pin_wmma_128x128(
    const int8_t* __restrict__ W_q8,
    const half_t* __restrict__ W_sc,
    const float* __restrict__ W_pin,
    const int8_t* __restrict__ X_q8,
    const float* __restrict__ X_sc,
    const float* __restrict__ X_pin,
    float* __restrict__ Y_out,
    float* __restrict__ q_out,
    float* __restrict__ r_out,
    float* __restrict__ g_out,
    float* __restrict__ k_out,
    float* __restrict__ v_out,
    int M, int N, int K, int q_dim, int r_dim, int kv_dim) {
#if INK_R9700_DEV && INK_GFX12
    constexpr int BM = 128, BN = 128, BK = 64;
    const int n_mb = (M + BM - 1) / BM;
    const int n_nb = (N + BN - 1) / BN;
    const int bid = blockIdx.x;
    if (bid >= n_mb * n_nb) return;

    constexpr int G = 8;
    const int grp_id = bid / (G * n_nb);
    const int first_m = grp_id * G;
    const int grp_m = min(n_mb - first_m, G);
    const int in_grp = bid % (grp_m * n_nb);
    const int m_blk = (first_m + (in_grp % grp_m)) * BM;
    const int n_blk = (in_grp / grp_m) * BN;

    __shared__ alignas(16) int8_t sAq[BM * BK];   // 8.0 KB
    __shared__ alignas(16) int8_t sBq[BN * BK];   // 8.0 KB
    __shared__ float  sAs[BM * 2];                // 1.0 KB
    __shared__ half_t sBs[BN * 2];                // 0.5 KB -> 17.5 KB total (2 WGs/CU = 100% occ!)

    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int l16 = lane & 15;
    const int hi = lane >> 4;
    const int wm = wave >> 1;  // 0..3 (32 M-rows per wm)
    const int wn = wave & 1;   // 0..1 (64 N-cols per wn)
    const int nb32 = K >> 5;
    const int r_x = tid >> 2, b4_x = tid & 3;
    const int gm0_x = m_blk + r_x, gm1_x = m_blk + r_x + 64;
    const int gn0_w = n_blk + r_x, gn1_w = n_blk + r_x + 64;
    const int sr_id = tid >> 1, g2_s = tid & 1;
    const int gm_s = m_blk + sr_id, gn_s = n_blk + sr_id;

    auto prefetch = [&](int k0, uint4& rx0, uint4& rx1, float& rxs, uint4& rw0, uint4& rw1, half_t& rws) {
        rx0 = (gm0_x < M) ? *reinterpret_cast<const uint4*>(X_q8 + static_cast<size_t>(gm0_x) * K + k0 + b4_x * 16) : make_uint4(0, 0, 0, 0);
        rx1 = (gm1_x < M) ? *reinterpret_cast<const uint4*>(X_q8 + static_cast<size_t>(gm1_x) * K + k0 + b4_x * 16) : make_uint4(0, 0, 0, 0);
        rxs = (gm_s < M) ? X_sc[static_cast<size_t>(gm_s) * nb32 + (k0 >> 5) + g2_s] : 0.0f;
        rw0 = (gn0_w < N) ? *reinterpret_cast<const uint4*>(W_q8 + static_cast<size_t>(gn0_w) * K + k0 + b4_x * 16) : make_uint4(0, 0, 0, 0);
        rw1 = (gn1_w < N) ? *reinterpret_cast<const uint4*>(W_q8 + static_cast<size_t>(gn1_w) * K + k0 + b4_x * 16) : make_uint4(0, 0, 0, 0);
        rws = (gn_s < N) ? W_sc[static_cast<size_t>(gn_s) * nb32 + (k0 >> 5) + g2_s] : static_cast<half_t>(0.0f);
    };
    auto commit = [&](const uint4& rx0, const uint4& rx1, float rxs, const uint4& rw0, const uint4& rw1, half_t rws) {
        *reinterpret_cast<uint4*>(&sAq[swz64(r_x +  0, b4_x)]) = rx0;
        *reinterpret_cast<uint4*>(&sAq[swz64(r_x + 64, b4_x)]) = rx1;
        sAs[sr_id * 2 + g2_s] = rxs;
        *reinterpret_cast<uint4*>(&sBq[swz64(r_x +  0, b4_x)]) = rw0;
        *reinterpret_cast<uint4*>(&sBq[swz64(r_x + 64, b4_x)]) = rw1;
        sBs[sr_id * 2 + g2_s] = rws;
    };

    uint4 rx0_p, rx1_p, rw0_p, rw1_p;
    float rxs_p;
    half_t rws_p;
    prefetch(0, rx0_p, rx1_p, rxs_p, rw0_p, rw1_p, rws_p);
    commit(rx0_p, rx1_p, rxs_p, rw0_p, rw1_p, rws_p);
    sync_lds();

    fv8 acc[2][4];
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) acc[mi][ni] = fv8_zero();
    }

    for (int k0 = 0; k0 < K; k0 += BK) {
        const int kn = k0 + BK;
        if (kn < K) prefetch(kn, rx0_p, rx1_p, rxs_p, rw0_p, rw1_p, rws_p);

#pragma unroll
        for (int s = 0; s < 2; ++s) {
            iv4 b[4];
            float ws[4];
#pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const int n_row = wn * 64 + ni * 16 + l16;
                b[ni] = __builtin_bit_cast(iv4, *reinterpret_cast<const uint4*>(&sBq[swz64(n_row, 2 * s + hi)]));
                ws[ni] = static_cast<float>(sBs[n_row * 2 + s]);
            }
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                const int m_base = wm * 32 + mi * 16;
                float xd[8];
#pragma unroll
                for (int r = 0; r < 8; ++r) xd[r] = sAs[(m_base + 8 * hi + r) * 2 + s];
                const iv4 a = __builtin_bit_cast(iv4, *reinterpret_cast<const uint4*>(&sAq[swz64(m_base + l16, 2 * s + hi)]));
                const iv8 p0 = strata::inkling2::hip::wmma_i8_k32(a, b[0], iv8_zero());
                const iv8 p1 = strata::inkling2::hip::wmma_i8_k32(a, b[1], iv8_zero());
                const iv8 p2 = strata::inkling2::hip::wmma_i8_k32(a, b[2], iv8_zero());
                const iv8 p3 = strata::inkling2::hip::wmma_i8_k32(a, b[3], iv8_zero());
#pragma unroll
                for (int r = 0; r < 8; ++r) {
                    acc[mi][0][r] = fmaf(static_cast<float>(p0[r]), xd[r] * ws[0], acc[mi][0][r]);
                    acc[mi][1][r] = fmaf(static_cast<float>(p1[r]), xd[r] * ws[1], acc[mi][1][r]);
                    acc[mi][2][r] = fmaf(static_cast<float>(p2[r]), xd[r] * ws[2], acc[mi][2][r]);
                    acc[mi][3][r] = fmaf(static_cast<float>(p3[r]), xd[r] * ws[3], acc[mi][3][r]);
                }
            }
        }
        if (kn < K) {
            sync_lds();
            commit(rx0_p, rx1_p, rxs_p, rw0_p, rw1_p, rws_p);
            sync_lds();
        }
    }

    float xp[2][8];
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int gm = m_blk + wm * 32 + mi * 16 + 8 * hi + r;
            xp[mi][r] = (gm < M) ? X_pin[gm] : 0.0f;
        }
    }
    const int qrg_n = 2 * q_dim + r_dim;
#pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
        const int gn = n_blk + wn * 64 + ni * 16 + l16;
        if (gn < N) {
            const float wp = W_pin[gn];
            float* dst_ptr = Y_out;
            int dst_stride = N, dst_col = gn;
            if constexpr (SPLIT_QKVRG) {
                if (gn < q_dim) { dst_ptr = q_out; dst_stride = q_dim; dst_col = gn; }
                else if (gn < q_dim + r_dim) { dst_ptr = r_out; dst_stride = r_dim; dst_col = gn - q_dim; }
                else if (gn < qrg_n) { dst_ptr = g_out; dst_stride = q_dim; dst_col = gn - (q_dim + r_dim); }
                else if (gn < qrg_n + kv_dim) { dst_ptr = k_out; dst_stride = kv_dim; dst_col = gn - qrg_n; }
                else { dst_ptr = v_out; dst_stride = kv_dim; dst_col = gn - (qrg_n + kv_dim); }
            }
            if (dst_ptr != nullptr) {
#pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
                    for (int r = 0; r < 8; ++r) {
                        const int gm = m_blk + wm * 32 + mi * 16 + 8 * hi + r;
                        if (gm < M) {
                            dst_ptr[static_cast<size_t>(gm) * dst_stride + dst_col] = fmaf(wp, xp[mi][r], acc[mi][ni][r]);
                        }
                    }
                }
            }
        }
    }
#else
    (void)W_q8; (void)W_sc; (void)W_pin; (void)X_q8; (void)X_sc; (void)X_pin;
    (void)Y_out; (void)q_out; (void)r_out; (void)g_out; (void)k_out; (void)v_out;
    (void)M; (void)N; (void)K; (void)q_dim; (void)r_dim; (void)kv_dim;
#endif
}

// 100%-Occupancy Small-Batch (B = 5..16: DFlash 2 Tree Verify M=5..8!) 16x32 wmma_i8_k32 Trunk GEMM:
//   3.25 KB LDS -> ALL 16 WGs/WGP (32 waves/WGP = 100% occupancy vs 25% in MC=8 GEMV!)
//   Supports 3-input QKVRG + FP32 sinks/kdyn/vdyn in 1 launch AND fused WO ShortConv+bsave!
// Grid: (((N + 31) / 32) + ((ns + 2*ndyn + 1) / 2), (M + 15) / 16), Block: 64
template <bool SPLIT_QKVRG, bool THREE_IN, bool FUSE_WO_POST>
__global__ void __launch_bounds__(64, 8) k_r9700_q8pin_wmma_16x32(
    const int8_t* __restrict__ W_q8,
    const half_t* __restrict__ W_sc,
    const float* __restrict__ W_pin,
    const int8_t* __restrict__ X_q8,
    const float* __restrict__ X_sc,
    const float* __restrict__ X_pin,
    const float* __restrict__ q_in_f32,
    const float* __restrict__ k_in_f32,
    const float* __restrict__ v_in_f32,
    const float* __restrict__ W_sink,
    const float* __restrict__ W_kdyn,
    const float* __restrict__ W_vdyn,
    float* __restrict__ Y_out,
    float* __restrict__ q_out,
    float* __restrict__ r_out,
    float* __restrict__ g_out,
    float* __restrict__ k_out,
    float* __restrict__ v_out,
    float* __restrict__ sinks_out,
    float* __restrict__ kdyn_out,
    float* __restrict__ vdyn_out,
    const float* __restrict__ sconv_w,
    const int32_t* __restrict__ slot_ids,
    uint16_t* __restrict__ hist_visit,
    float* __restrict__ cur_inout,
    float* __restrict__ bsave_out,
    int M, int N, int K, int q_dim, int r_dim, int kv_dim, int ns, int ndyn) {
#if INK_R9700_DEV && INK_GFX12
    constexpr int BM = 16, BN = 32, BK = 64;
    const int tid = threadIdx.x;
    const int wn = tid >> 5;
    const int lane = tid & 31;
    const int l16 = lane & 15;
    const int hi = lane >> 4;
    const int m_blk = blockIdx.y * BM;
    if (m_blk >= M) return;

    const int main_blks = (N + BN - 1) / BN;
    if constexpr (SPLIT_QKVRG) {
        if (static_cast<int>(blockIdx.x) >= main_blks) {
            const int aux = (static_cast<int>(blockIdx.x) - main_blks) * 2 + wn;
            if (aux >= ns + 2 * ndyn) return;
            const float* w_f32 = nullptr;
            const float* x_f32 = nullptr;
            float* y_f32 = nullptr;
            int out_stride = 0, out_col = 0;
            if (aux < ns) {
                if (!W_sink || !sinks_out) return;
                out_col = aux; out_stride = ns;
                w_f32 = W_sink + static_cast<size_t>(out_col) * K;
                x_f32 = q_in_f32; y_f32 = sinks_out;
            } else if (aux < ns + ndyn) {
                if (!W_kdyn || !kdyn_out) return;
                out_col = aux - ns; out_stride = ndyn;
                w_f32 = W_kdyn + static_cast<size_t>(out_col) * K;
                x_f32 = THREE_IN ? k_in_f32 : q_in_f32; y_f32 = kdyn_out;
            } else {
                if (!W_vdyn || !vdyn_out) return;
                out_col = aux - (ns + ndyn); out_stride = ndyn;
                w_f32 = W_vdyn + static_cast<size_t>(out_col) * K;
                x_f32 = THREE_IN ? v_in_f32 : q_in_f32; y_f32 = vdyn_out;
            }
            const int mrows = min(BM, M - m_blk);
            const int k4 = K >> 2;
            const float4* w4 = reinterpret_cast<const float4*>(w_f32);
            float a_aux[16];
#pragma unroll
            for (int m = 0; m < 16; ++m) a_aux[m] = 0.0f;
            for (int i = lane; i < k4; i += 32) {
                const float4 wv = w4[i];
#pragma unroll
                for (int m = 0; m < 16; ++m) {
                    if (m < mrows) {
                        const float4 xv = reinterpret_cast<const float4*>(x_f32 + static_cast<size_t>(m_blk + m) * K)[i];
                        a_aux[m] = fmaf(wv.x, xv.x, fmaf(wv.y, xv.y, fmaf(wv.z, xv.z, fmaf(wv.w, xv.w, a_aux[m]))));
                    }
                }
            }
#pragma unroll
            for (int m = 0; m < 16; ++m) {
                const float s = wave32_sum(a_aux[m]);
                if (lane == 0 && m < mrows) y_f32[static_cast<size_t>(m_blk + m) * out_stride + out_col] = s;
            }
            return;
        }
    }

    const int n_blk = blockIdx.x * BN;
    if (n_blk >= N) return;

    __shared__ alignas(16) int8_t sAq[BM * BK];   // 1 KB
    __shared__ alignas(16) int8_t sBq[BN * BK];   // 2 KB
    __shared__ float  sAs[BM * 2];                // 128 B
    __shared__ half_t sBs[BN * 2];                // 128 B -> 3.25 KB total!

    const int qrg_n = 2 * q_dim + r_dim;
    int in_sel = 0;
    if constexpr (SPLIT_QKVRG && THREE_IN) {
        if (n_blk >= qrg_n + kv_dim) in_sel = 2;
        else if (n_blk >= qrg_n) in_sel = 1;
    }
    const size_t x_base_row = static_cast<size_t>(in_sel * M);
    const int nb32 = K >> 5;
    const int r_x = tid >> 2, b4_x = tid & 3;
    const int gm_x = m_blk + r_x;
    const int gn0_w = n_blk + r_x, gn1_w = n_blk + r_x + 16;
    const int sr_id = tid >> 1, g2_s = tid & 1;

    fv8 acc = fv8_zero();
    for (int k0 = 0; k0 < K; k0 += BK) {
        *reinterpret_cast<uint4*>(&sAq[swz64(r_x, b4_x)]) = (gm_x < M)
            ? *reinterpret_cast<const uint4*>(X_q8 + (x_base_row + gm_x) * K + k0 + b4_x * 16)
            : make_uint4(0, 0, 0, 0);
        if (tid < 32) {
            const int gm_s = m_blk + sr_id;
            sAs[tid] = (gm_s < M) ? X_sc[(x_base_row + gm_s) * nb32 + (k0 >> 5) + g2_s] : 0.0f;
        }
        *reinterpret_cast<uint4*>(&sBq[swz64(r_x +  0, b4_x)]) = (gn0_w < N)
            ? *reinterpret_cast<const uint4*>(W_q8 + static_cast<size_t>(gn0_w) * K + k0 + b4_x * 16)
            : make_uint4(0, 0, 0, 0);
        *reinterpret_cast<uint4*>(&sBq[swz64(r_x + 16, b4_x)]) = (gn1_w < N)
            ? *reinterpret_cast<const uint4*>(W_q8 + static_cast<size_t>(gn1_w) * K + k0 + b4_x * 16)
            : make_uint4(0, 0, 0, 0);
        const int gn_s = n_blk + sr_id;
        sBs[tid] = (gn_s < N) ? W_sc[static_cast<size_t>(gn_s) * nb32 + (k0 >> 5) + g2_s] : static_cast<half_t>(0.0f);
        sync_lds();

#pragma unroll
        for (int s = 0; s < 2; ++s) {
            float xd[8];
#pragma unroll
            for (int r = 0; r < 8; ++r) xd[r] = sAs[(8 * hi + r) * 2 + s];
            const iv4 a = __builtin_bit_cast(iv4, *reinterpret_cast<const uint4*>(&sAq[swz64(l16, 2 * s + hi)]));
            const int n_row = wn * 16 + l16;
            const iv4 b = __builtin_bit_cast(iv4, *reinterpret_cast<const uint4*>(&sBq[swz64(n_row, 2 * s + hi)]));
            const float ws = static_cast<float>(sBs[n_row * 2 + s]);
            const iv8 p = strata::inkling2::hip::wmma_i8_k32(a, b, iv8_zero());
#pragma unroll
            for (int r = 0; r < 8; ++r) acc[r] = fmaf(static_cast<float>(p[r]), xd[r] * ws, acc[r]);
        }
        sync_lds();
    }

    const int gn = n_blk + wn * 16 + l16;
    if (gn < N) {
        const float wp = W_pin[gn];
        if constexpr (FUSE_WO_POST) {
            const float4 sw4 = *reinterpret_cast<const float4*>(sconv_w + static_cast<size_t>(gn) * 4);
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int gm = m_blk + 8 * hi + r;
                if (gm < M) {
                    const float x0 = fmaf(wp, X_pin[x_base_row + gm], acc[r]);
                    const int slot = slot_ids[gm];
                    uint16_t* h = hist_visit + static_cast<size_t>(slot) * 3 * N + gn;
                    const uint16_t b0 = h[0], b1 = h[N], b2 = h[2 * N];
                    const float y = (x0 + sw4.x * bf16_to_f32(b0) + sw4.y * bf16_to_f32(b1) + sw4.z * bf16_to_f32(b2) + sw4.w * x0) * 0.44721359549995793f;
                    h[0] = b1;
                    h[N] = b2;
                    h[2 * N] = strata::inkling2::hip::f32_to_bf16(x0);
                    const size_t idx = static_cast<size_t>(gm) * N + gn;
                    if (bsave_out != nullptr) {
                        bsave_out[idx] = cur_inout[idx];
                        cur_inout[idx] = y;
                    } else {
                        cur_inout[idx] += y;
                    }
                }
            }
        } else {
            float* dst_ptr = Y_out;
            int dst_stride = N, dst_col = gn;
            if constexpr (SPLIT_QKVRG) {
                if (gn < q_dim) { dst_ptr = q_out; dst_stride = q_dim; dst_col = gn; }
                else if (gn < q_dim + r_dim) { dst_ptr = r_out; dst_stride = r_dim; dst_col = gn - q_dim; }
                else if (gn < qrg_n) { dst_ptr = g_out; dst_stride = q_dim; dst_col = gn - (q_dim + r_dim); }
                else if (gn < qrg_n + kv_dim) { dst_ptr = k_out; dst_stride = kv_dim; dst_col = gn - qrg_n; }
                else { dst_ptr = v_out; dst_stride = kv_dim; dst_col = gn - (qrg_n + kv_dim); }
            }
            if (dst_ptr != nullptr) {
#pragma unroll
                for (int r = 0; r < 8; ++r) {
                    const int gm = m_blk + 8 * hi + r;
                    if (gm < M) {
                        dst_ptr[static_cast<size_t>(gm) * dst_stride + dst_col] = fmaf(wp, X_pin[x_base_row + gm], acc[r]);
                    }
                }
            }
        }
    }
#else
    (void)W_q8; (void)W_sc; (void)W_pin; (void)X_q8; (void)X_sc; (void)X_pin;
    (void)q_in_f32; (void)k_in_f32; (void)v_in_f32; (void)W_sink; (void)W_kdyn; (void)W_vdyn;
    (void)Y_out; (void)q_out; (void)r_out; (void)g_out; (void)k_out; (void)v_out;
    (void)sinks_out; (void)kdyn_out; (void)vdyn_out;
    (void)sconv_w; (void)slot_ids; (void)hist_visit; (void)cur_inout; (void)bsave_out;
    (void)M; (void)N; (void)K; (void)q_dim; (void)r_dim; (void)kv_dim; (void)ns; (void)ndyn;
#endif
}

// Medium-Batch (B = 17..255: C64 B=64 Plain & B=192 bspec!) 32x64 wmma_i8_k32 WO GEMM + Optional Fused SConv+bsave:
//   6.5 KB LDS -> 8 WGs/WGP (100% 32-wave/WGP occupancy!) & 4x more CTAs than 64x128 (72..288 CTAs across 64 CUs!)
// Grid: (((M + 31) / 32) * ((N + 63) / 64),), Block: 128
template <bool FUSE_POST>
__global__ void __launch_bounds__(128, 4) k_r9700_q8pin_wmma_32x64_wo(
    const int8_t* __restrict__ W_q8,
    const half_t* __restrict__ W_sc,
    const float* __restrict__ W_pin,
    const int8_t* __restrict__ X_q8,
    const float* __restrict__ X_sc,
    const float* __restrict__ X_pin,
    float* __restrict__ Y_out,
    const float* __restrict__ sconv_w,
    const int32_t* __restrict__ slot_ids,
    uint16_t* __restrict__ hist_visit,
    float* __restrict__ cur_inout,
    float* __restrict__ bsave_out,
    int M, int N, int K) {
#if INK_R9700_DEV && INK_GFX12
    constexpr int BM = 32, BN = 64, BK = 64;
    const int n_mb = (M + BM - 1) / BM;
    const int n_nb = (N + BN - 1) / BN;
    const int bid = blockIdx.x;
    if (bid >= n_mb * n_nb) return;
    const int m_blk = (bid % n_mb) * BM;
    const int n_blk = (bid / n_mb) * BN;

    __shared__ alignas(16) int8_t sAq[BM * BK];   // 2.0 KB
    __shared__ alignas(16) int8_t sBq[BN * BK];   // 4.0 KB
    __shared__ float  sAs[BM * 2];                // 256 B
    __shared__ half_t sBs[BN * 2];                // 256 B -> 6.5 KB total!

    const int tid = threadIdx.x;   // 0..127
    const int wave = tid >> 5;     // 0..3
    const int lane = tid & 31;
    const int l16 = lane & 15;
    const int hi = lane >> 4;
    const int wm = wave >> 1;      // 0..1
    const int wn = wave & 1;       // 0..1
    const int nb32 = K >> 5;
    const int r_x = tid >> 2, b4_x = tid & 3;
    const int gm_x = m_blk + r_x;
    const int gn0_w = n_blk + r_x, gn1_w = n_blk + r_x + 32;
    const int sr_id = tid >> 1, g2_s = tid & 1;

    fv8 acc[2] = {fv8_zero(), fv8_zero()};
    for (int k0 = 0; k0 < K; k0 += BK) {
        *reinterpret_cast<uint4*>(&sAq[swz64(r_x, b4_x)]) = (gm_x < M)
            ? *reinterpret_cast<const uint4*>(X_q8 + static_cast<size_t>(gm_x) * K + k0 + b4_x * 16)
            : make_uint4(0, 0, 0, 0);
        if (tid < 64) {
            const int gm_s = m_blk + sr_id;
            sAs[tid] = (gm_s < M) ? X_sc[static_cast<size_t>(gm_s) * nb32 + (k0 >> 5) + g2_s] : 0.0f;
        }
        *reinterpret_cast<uint4*>(&sBq[swz64(r_x +  0, b4_x)]) = (gn0_w < N)
            ? *reinterpret_cast<const uint4*>(W_q8 + static_cast<size_t>(gn0_w) * K + k0 + b4_x * 16)
            : make_uint4(0, 0, 0, 0);
        *reinterpret_cast<uint4*>(&sBq[swz64(r_x + 32, b4_x)]) = (gn1_w < N)
            ? *reinterpret_cast<const uint4*>(W_q8 + static_cast<size_t>(gn1_w) * K + k0 + b4_x * 16)
            : make_uint4(0, 0, 0, 0);
        const int gn_s = n_blk + sr_id;
        sBs[tid] = (gn_s < N) ? W_sc[static_cast<size_t>(gn_s) * nb32 + (k0 >> 5) + g2_s] : static_cast<half_t>(0.0f);
        sync_lds();

#pragma unroll
        for (int s = 0; s < 2; ++s) {
            float xd[8];
#pragma unroll
            for (int r = 0; r < 8; ++r) xd[r] = sAs[(wm * 16 + 8 * hi + r) * 2 + s];
            const iv4 a = __builtin_bit_cast(iv4, *reinterpret_cast<const uint4*>(&sAq[swz64(wm * 16 + l16, 2 * s + hi)]));
#pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
                const int n_row = wn * 32 + ni * 16 + l16;
                const iv4 b = __builtin_bit_cast(iv4, *reinterpret_cast<const uint4*>(&sBq[swz64(n_row, 2 * s + hi)]));
                const float ws = static_cast<float>(sBs[n_row * 2 + s]);
                const iv8 p = strata::inkling2::hip::wmma_i8_k32(a, b, iv8_zero());
#pragma unroll
                for (int r = 0; r < 8; ++r) acc[ni][r] = fmaf(static_cast<float>(p[r]), xd[r] * ws, acc[ni][r]);
            }
        }
        sync_lds();
    }

    float xp[8];
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        const int gm = m_blk + wm * 16 + 8 * hi + r;
        xp[r] = (gm < M) ? X_pin[gm] : 0.0f;
    }
#pragma unroll
    for (int ni = 0; ni < 2; ++ni) {
        const int gn = n_blk + wn * 32 + ni * 16 + l16;
        if (gn < N) {
            const float wp = W_pin[gn];
            if constexpr (FUSE_POST) {
                const float4 sw4 = *reinterpret_cast<const float4*>(sconv_w + static_cast<size_t>(gn) * 4);
#pragma unroll
                for (int r = 0; r < 8; ++r) {
                    const int gm = m_blk + wm * 16 + 8 * hi + r;
                    if (gm < M) {
                        const float x0 = fmaf(wp, xp[r], acc[ni][r]);
                        const int slot = slot_ids[gm];
                        uint16_t* h = hist_visit + static_cast<size_t>(slot) * 3 * N + gn;
                        const uint16_t b0 = h[0], b1 = h[N], b2 = h[2 * N];
                        const float y = (x0 + sw4.x * bf16_to_f32(b0) + sw4.y * bf16_to_f32(b1) + sw4.z * bf16_to_f32(b2) + sw4.w * x0) * 0.44721359549995793f;
                        h[0] = b1;
                        h[N] = b2;
                        h[2 * N] = strata::inkling2::hip::f32_to_bf16(x0);
                        const size_t idx = static_cast<size_t>(gm) * N + gn;
                        if (bsave_out != nullptr) {
                            bsave_out[idx] = cur_inout[idx];
                            cur_inout[idx] = y;
                        } else {
                            cur_inout[idx] += y;
                        }
                    }
                }
            } else {
#pragma unroll
                for (int r = 0; r < 8; ++r) {
                    const int gm = m_blk + wm * 16 + 8 * hi + r;
                    if (gm < M) {
                        Y_out[static_cast<size_t>(gm) * N + gn] = fmaf(wp, xp[r], acc[ni][r]);
                    }
                }
            }
        }
    }
#else
    (void)W_q8; (void)W_sc; (void)W_pin; (void)X_q8; (void)X_sc; (void)X_pin;
    (void)Y_out; (void)sconv_w; (void)slot_ids; (void)hist_visit; (void)cur_inout; (void)bsave_out;
    (void)M; (void)N; (void)K;
#endif
}

// =================================================================================================
// 2. 3-Channel Batched WMMA Loop Controllers (B >= 13: C64 Decode & 4K/32K Prefill)
//    Deletes 288 kernel launches + 48 D2D hipMemcpyAsync calls per step!
// =================================================================================================

// Grid: (1, (B + 63) / 64, 3), Block: 128
__global__ void __launch_bounds__(128, 2) k_r9700_loop_ctrl_down3_wmma(
    strata::inkling2::hip::FPtr3 src_p,
    const float* __restrict__ msgs,        // [B, 4, D]
    const float* __restrict__ inv_c3,      // [3, B]
    const float* __restrict__ inv_m3,      // [3, B]
    strata::inkling2::hip::Ptr3 wd_p,      // uint16_t*[3] each [64, 2*D] BF16
    float* __restrict__ gate3,             // [3, B, 64]
    int B, int D) {
#if INK_R9700_DEV && INK_GFX12
    constexpr int BM = 64, BN = 64, BK = 32;
    const int ch = blockIdx.z;
    const int m_blk = blockIdx.y * BM;
    if (ch >= 3 || m_blk >= B) return;

    __shared__ alignas(16) uint16_t sA[BM * (BK + 8)];  // 5.1 KB
    __shared__ alignas(16) uint16_t sB[BN * (BK + 8)];  // 5.1 KB
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int l16 = lane & 15;
    const int hi = lane >> 4;
    const int wm = wave;  // 4 waves = 4x16 = 64 M-rows, each wave covers 4x16 = 64 N-cols!

    const float* cur_in = src_p.p[ch];
    const float* ic = inv_c3 + static_cast<size_t>(ch) * B;
    const float* im = inv_m3 + static_cast<size_t>(ch) * B;
    const uint16_t* W = reinterpret_cast<const uint16_t*>(wd_p.p[ch]);
    const int K2 = 2 * D;

    fv8 acc[4] = {fv8_zero(), fv8_zero(), fv8_zero(), fv8_zero()};
    for (int k0 = 0; k0 < K2; k0 += BK) {
        const bool in_msg = (k0 >= D);
        const int kd = in_msg ? (k0 - D) : k0;
        for (int idx = tid; idx < BM * (BK / 4); idx += 128) {
            const int r = idx >> 3;
            const int c4 = (idx & 7) * 4;
            const int gm = m_blk + r;
            uint16_t* dst = &sA[r * (BK + 8) + c4];
            if (gm < B) {
                const float scale = in_msg ? im[gm] : ic[gm];
                const float4 v = in_msg
                    ? *reinterpret_cast<const float4*>(msgs + (static_cast<size_t>(gm) * 4 + ch) * D + kd + c4)
                    : *reinterpret_cast<const float4*>(cur_in + static_cast<size_t>(gm) * D + kd + c4);
                dst[0] = strata::inkling2::hip::f32_to_bf16(v.x * scale);
                dst[1] = strata::inkling2::hip::f32_to_bf16(v.y * scale);
                dst[2] = strata::inkling2::hip::f32_to_bf16(v.z * scale);
                dst[3] = strata::inkling2::hip::f32_to_bf16(v.w * scale);
            } else {
                *reinterpret_cast<uint2*>(dst) = make_uint2(0, 0);
            }
        }
        for (int idx = tid; idx < BN * (BK / 8); idx += 128) {
            const int r = idx >> 2;
            const int c8 = (idx & 3) * 8;
            *reinterpret_cast<uint4*>(&sB[r * (BK + 8) + c8]) =
                *reinterpret_cast<const uint4*>(W + static_cast<size_t>(r) * K2 + k0 + c8);
        }
        sync_lds();
#pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
            const auto a = strata::inkling2::hip::wmma_ld_bf(&sA[(wm * 16 + l16) * (BK + 8) + kk * 16], hi);
#pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const auto b = strata::inkling2::hip::wmma_ld_bf(&sB[(ni * 16 + l16) * (BK + 8) + kk * 16], hi);
                acc[ni] = strata::inkling2::hip::wmma_bf16(a, b, acc[ni]);
            }
        }
        sync_lds();
    }

    float* g_dst = gate3 + static_cast<size_t>(ch) * B * 64;
#pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
        const int gn = ni * 16 + l16;
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int gm = m_blk + wm * 16 + 8 * hi + r;
            if (gm < B) {
                g_dst[static_cast<size_t>(gm) * 64 + gn] = acc[ni][r];
            }
        }
    }
#else
    (void)src_p; (void)msgs; (void)inv_c3; (void)inv_m3; (void)wd_p; (void)gate3; (void)B; (void)D;
#endif
}

// Grid: ((D + 63) / 64, (B + 63) / 64, 3), Block: 128
__global__ void __launch_bounds__(128, 2) k_r9700_loop_ctrl_up3_wmma(
    strata::inkling2::hip::FPtr3 src_p,
    const float* __restrict__ msgs,        // [B, 4, D]
    const float* __restrict__ gate3,       // [3, B, 64]
    strata::inkling2::hip::Ptr3 wg_p,      // uint16_t*[3] [D, 64] BF16
    strata::inkling2::hip::Ptr3 wf_p,      // uint16_t*[3] [D, 64] BF16
    strata::inkling2::hip::MutFPtr3 dst_p,
    int B, int D) {
#if INK_R9700_DEV && INK_GFX12
    constexpr int BM = 64, BN = 64, BK = 64;
    const int ch = blockIdx.z;
    const int n_blk = blockIdx.x * BN;
    const int m_blk = blockIdx.y * BM;
    if (ch >= 3 || n_blk >= D || m_blk >= B) return;

    __shared__ alignas(16) uint16_t sG[BM * (BK + 8)];  // 9.2 KB
    __shared__ alignas(16) uint16_t sW[BN * (BK + 8)];  // 9.2 KB -> 18.4 KB!
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int l16 = lane & 15;
    const int hi = lane >> 4;
    const int wm = wave;

    const float* g_src = gate3 + static_cast<size_t>(ch) * B * 64;
    const uint16_t* Wg = reinterpret_cast<const uint16_t*>(wg_p.p[ch]);
    const uint16_t* Wf = reinterpret_cast<const uint16_t*>(wf_p.p[ch]);

    for (int idx = tid; idx < BM * (BK / 4); idx += 128) {
        const int r = idx >> 4;
        const int c4 = (idx & 15) * 4;
        const int gm = m_blk + r;
        uint16_t* dst = &sG[r * (BK + 8) + c4];
        if (gm < B) {
            const float4 v = *reinterpret_cast<const float4*>(g_src + static_cast<size_t>(gm) * 64 + c4);
            dst[0] = strata::inkling2::hip::f32_to_bf16(v.x);
            dst[1] = strata::inkling2::hip::f32_to_bf16(v.y);
            dst[2] = strata::inkling2::hip::f32_to_bf16(v.z);
            dst[3] = strata::inkling2::hip::f32_to_bf16(v.w);
        } else {
            *reinterpret_cast<uint2*>(dst) = make_uint2(0, 0);
        }
    }
    for (int idx = tid; idx < BN * (BK / 8); idx += 128) {
        const int r = idx >> 3;
        const int c8 = (idx & 7) * 8;
        const int gn = n_blk + r;
        *reinterpret_cast<uint4*>(&sW[r * (BK + 8) + c8]) = (gn < D)
            ? *reinterpret_cast<const uint4*>(Wg + static_cast<size_t>(gn) * 64 + c8)
            : make_uint4(0, 0, 0, 0);
    }
    sync_lds();

    fv8 acc_g[4] = {fv8_zero(), fv8_zero(), fv8_zero(), fv8_zero()};
    fv8 acc_f[4] = {fv8_zero(), fv8_zero(), fv8_zero(), fv8_zero()};
#pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
        const auto a = strata::inkling2::hip::wmma_ld_bf(&sG[(wm * 16 + l16) * (BK + 8) + kk * 16], hi);
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const auto b = strata::inkling2::hip::wmma_ld_bf(&sW[(ni * 16 + l16) * (BK + 8) + kk * 16], hi);
            acc_g[ni] = strata::inkling2::hip::wmma_bf16(a, b, acc_g[ni]);
        }
    }
    sync_lds();

    for (int idx = tid; idx < BN * (BK / 8); idx += 128) {
        const int r = idx >> 3;
        const int c8 = (idx & 7) * 8;
        const int gn = n_blk + r;
        *reinterpret_cast<uint4*>(&sW[r * (BK + 8) + c8]) = (gn < D)
            ? *reinterpret_cast<const uint4*>(Wf + static_cast<size_t>(gn) * 64 + c8)
            : make_uint4(0, 0, 0, 0);
    }
    sync_lds();

#pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
        const auto a = strata::inkling2::hip::wmma_ld_bf(&sG[(wm * 16 + l16) * (BK + 8) + kk * 16], hi);
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const auto b = strata::inkling2::hip::wmma_ld_bf(&sW[(ni * 16 + l16) * (BK + 8) + kk * 16], hi);
            acc_f[ni] = strata::inkling2::hip::wmma_bf16(a, b, acc_f[ni]);
        }
    }

    const float* cur_in = src_p.p[ch];
    float* dst_out = dst_p.p[ch];
#pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
        const int gn = n_blk + ni * 16 + l16;
        if (gn < D) {
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int gm = m_blk + wm * 16 + 8 * hi + r;
                if (gm < B) {
                    const float c_v = cur_in[static_cast<size_t>(gm) * D + gn];
                    const float m_v = msgs[(static_cast<size_t>(gm) * 4 + ch) * D + gn];
                    dst_out[static_cast<size_t>(gm) * D + gn] =
                        fmaf(1.0f - tanhf(acc_f[ni][r]), c_v, tanhf(acc_g[ni][r]) * m_v);
                }
            }
        }
    }
#else
    (void)src_p; (void)msgs; (void)gate3; (void)wg_p; (void)wf_p; (void)dst_p; (void)B; (void)D;
#endif
}

// =================================================================================================
// 3. GQA-4 Shared-KV Attention Suite (Prefill, Decode Split-KV, & Tree Verify) + Fused SConv/QRKV
// =================================================================================================

// Fused K/V ShortConv (for distinct slots) + Q/R/K/V Norm+Clip + r_clip_f16 + Direct FP16 KV Store!
// Grid: (2 * n_head + 2 * n_kv, B), Block: 128
template <bool DO_SCONV, bool STORE_FP16_KV>
__global__ void __launch_bounds__(128) k_r9700_sconv_qrkv_kvstore_fused(
    float* __restrict__ Q,                    // [B, n_head, 128] in-place
    const float* __restrict__ q_sc, int q_sc_stride,
    const float* __restrict__ R_in,           // [B, n_head, d_rel]
    const float* __restrict__ r_sc, int r_sc_stride,
    half_t* __restrict__ r_clip_f16,          // [B, n_head, 16]
    const float* __restrict__ k_raw,          // [B, kv_dim] (when DO_SCONV) or k_cv (!DO_SCONV)
    const float* __restrict__ v_raw,          // [B, kv_dim] (when DO_SCONV) or v_cv (!DO_SCONV)
    const float* __restrict__ k_sconv_w,      // [kv_dim, 4]
    const float* __restrict__ v_sconv_w,      // [kv_dim, 4]
    const float* __restrict__ k_dyn,          // [B, n_kv * 4] or nullptr
    const float* __restrict__ v_dyn,          // [B, n_kv * 4] or nullptr
    uint16_t* __restrict__ k_hist_visit,      // [max_slots, 3, kv_dim]
    uint16_t* __restrict__ v_hist_visit,      // [max_slots, 3, kv_dim]
    float* __restrict__ k_cv_out,             // written when !STORE_FP16_KV
    float* __restrict__ v_cv_out,             // written when !STORE_FP16_KV
    const int32_t* __restrict__ slot_ids,     // [B]
    const int32_t* __restrict__ pos_arr,      // [B]
    const int32_t* __restrict__ page_table,
    int max_pages_per_slot,
    half_t* __restrict__ k_pool_f16,
    half_t* __restrict__ v_pool_f16,
    bool apply_tau, float qk_clip, float rel_clip, float rms_eps,
    int B, int n_head, int n_kv, int head_dim, int d_rel, int swa_ring) {
#if INK_R9700_DEV
    const int bx = blockIdx.x;
    const int b = blockIdx.y;
    if (b >= B) return;
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    __shared__ float s_wave[4];
    __shared__ float s_fac;

    const int cur_pos = pos_arr[b];
    if (bx < n_head) {
        float* xv = Q + (static_cast<size_t>(b) * n_head + bx) * head_dim;
        const float* sc = q_sc + static_cast<size_t>(bx) * q_sc_stride;
        const float v = (tid < head_dim) ? (xv[tid] * sc[tid]) : 0.0f;
        const float ss = wave32_sum(v * v);
        if (lane == 0) s_wave[wave] = ss;
        __syncthreads();
        if (tid == 0) {
            float fac = fminf(1.0f, qk_clip / (sqrtf(s_wave[0] + s_wave[1] + s_wave[2] + s_wave[3]) + 1e-6f));
            if (apply_tau) {
                const float r = static_cast<float>(cur_pos + 1) / static_cast<float>(strata::inkling2::hip::kLogScaleFloor);
                fac *= (1.0f + strata::inkling2::hip::kLogScaleAlpha * logf(fmaxf(1.0f, r)));
            }
            s_fac = fac;
        }
        __syncthreads();
        if (tid < head_dim) xv[tid] = v * s_fac;
    } else if (bx < 2 * n_head) {
        if (tid < 32) {
            const int h = bx - n_head;
            const float* xv = R_in + (static_cast<size_t>(b) * n_head + h) * d_rel;
            const float* sc = r_sc + static_cast<size_t>(h) * r_sc_stride;
            const float v = (tid < d_rel) ? (xv[tid] * sc[tid]) : 0.0f;
            const float tot = wave32_sum(v * v);
            float fac = fminf(1.0f, rel_clip / (sqrtf(tot) + 1e-6f));
            if (apply_tau) {
                const float r = static_cast<float>(cur_pos + 1) / static_cast<float>(strata::inkling2::hip::kLogScaleFloor);
                fac *= (1.0f + strata::inkling2::hip::kLogScaleAlpha * logf(fmaxf(1.0f, r)));
            }
            if (tid < 16) {
                r_clip_f16[(static_cast<size_t>(b) * n_head + h) * 16 + tid] =
                    (tid < d_rel) ? static_cast<half_t>(v * fac) : static_cast<half_t>(0.0f);
            }
        }
    } else {
        const bool is_k = (bx < 2 * n_head + n_kv);
        const int h = is_k ? (bx - 2 * n_head) : (bx - 2 * n_head - n_kv);
        if (h >= n_kv) return;
        const int kv_dim = n_kv * head_dim;
        const int c = h * head_dim + tid;
        const int slot = slot_ids[b];
        float v = 0.0f;
        if (tid < head_dim) {
            if constexpr (DO_SCONV) {
                const float x0 = (is_k ? k_raw : v_raw)[static_cast<size_t>(b) * kv_dim + c];
                const float4 sw = *reinterpret_cast<const float4*>((is_k ? k_sconv_w : v_sconv_w) + static_cast<size_t>(c) * 4);
                uint16_t* hp = (is_k ? k_hist_visit : v_hist_visit) + static_cast<size_t>(slot) * 3 * kv_dim + c;
                const uint16_t b0 = hp[0], b1 = hp[kv_dim], b2 = hp[2 * kv_dim];
                const float h0 = bf16_to_f32(b0);
                const float h1 = bf16_to_f32(b1);
                const float h2 = bf16_to_f32(b2);
                float y = x0 + sw.x * h0 + sw.y * h1 + sw.z * h2 + sw.w * x0;
                const float* dp = is_k ? k_dyn : v_dyn;
                if (dp != nullptr) {
                    const float4 dt = *reinterpret_cast<const float4*>(dp + (static_cast<size_t>(b) * n_kv + h) * 4);
                    y += dt.x * x0 + dt.y * h2 + dt.z * h1 + dt.w * h0;
                    y *= (1.0f / 3.0f);
                } else {
                    y *= 0.44721359549995793f;
                }
                v = y;
                hp[0] = b1;
                hp[kv_dim] = b2;
                hp[2 * kv_dim] = strata::inkling2::hip::f32_to_bf16(x0);
            } else {
                v = (is_k ? k_raw : v_raw)[static_cast<size_t>(b) * kv_dim + c];
            }
        }
        const float ss = wave32_sum(v * v);
        if (lane == 0) s_wave[wave] = ss;
        __syncthreads();
        if (tid == 0) {
            const float sum2 = s_wave[0] + s_wave[1] + s_wave[2] + s_wave[3];
            s_fac = is_k ? fminf(1.0f, qk_clip / (sqrtf(sum2) + 1e-6f))
                         : rsqrtf(sum2 / static_cast<float>(head_dim) + rms_eps);
        }
        __syncthreads();
        if (tid < head_dim) {
            const float out_v = v * s_fac;
            if constexpr (STORE_FP16_KV) {
                const int ring_p = (swa_ring > 0) ? (cur_pos % swa_ring) : cur_pos;
                const int phys = page_table[slot * max_pages_per_slot + (ring_p >> 6)];
                const size_t dst = (static_cast<size_t>(phys) * 64 + (ring_p & 63)) * kv_dim + c;
                (is_k ? k_pool_f16 : v_pool_f16)[dst] = static_cast<half_t>(out_v);
            } else {
                (is_k ? k_cv_out : v_cv_out)[static_cast<size_t>(b) * kv_dim + c] = out_v;
            }
        }
    }
#else
    (void)Q; (void)q_sc; (void)q_sc_stride; (void)R_in; (void)r_sc; (void)r_sc_stride; (void)r_clip_f16;
    (void)k_raw; (void)v_raw; (void)k_sconv_w; (void)v_sconv_w; (void)k_dyn; (void)v_dyn;
    (void)k_hist_visit; (void)v_hist_visit; (void)k_cv_out; (void)v_cv_out;
    (void)slot_ids; (void)pos_arr; (void)page_table; (void)max_pages_per_slot; (void)k_pool_f16; (void)v_pool_f16;
    (void)apply_tau; (void)qk_clip; (void)rel_clip; (void)rms_eps;
    (void)B; (void)n_head; (void)n_kv; (void)head_dim; (void)d_rel; (void)swa_ring;
#endif
}

// GQA-3 / GQA-4 Shared-KV WMMA FlashAttention-2 Prefill (4*GQA waves = GQA heads x 4 M-tiles of 16!)
// Loads K[64, 128] & V[64, 128] ONCE per KV head instead of GQA times!
//   GQA=3 (24/8, SQ-20): Block=384 (12 waves), 48.0 KB LDS -> 2 WG/WGP = 24 waves/WGP, 96 KB LDS/WGP!
//   GQA=4 (32/8):        Block=512 (16 waves), 58.0 KB LDS -> 2 WG/WGP = 32 waves/WGP, 116 KB LDS/WGP!
// Grid: (n_kv_heads = 8, (M + 63) / 64), Block: 32 * 4 * GQA
template <bool FP8_KV, int GQA = 4, bool QUANT_AOUT = false>
__global__ void __launch_bounds__(32 * 4 * GQA, 2) k_r9700_flash_gqa4_prefill_fused(
    const float* __restrict__ Q,                // [M, n_q_heads, 128]
    const float* __restrict__ gate_attn,        // [M, n_q_heads, 128]
    const half_t* __restrict__ r_clip_f16,      // [M, n_q_heads, 16]
    const half_t* __restrict__ rel_proj_t_f16,  // [max_rel, 16]
    const float* __restrict__ sink_logit,       // [M, n_q_heads]
    int slot, int base_pos,
    const int32_t* __restrict__ page_table, int max_pages_per_slot,
    const void* __restrict__ k_pool, const void* __restrict__ v_pool,
    const float* __restrict__ k_scales, const float* __restrict__ v_scales,
    const half_t* __restrict__ k_chunk_f16, const half_t* __restrict__ v_chunk_f16,
    float* __restrict__ O_out,
    int M, int n_q_heads, int n_kv_heads, int swa_window, int swa_ring, int max_rel,
    int8_t* __restrict__ X_q8 = nullptr,
    float* __restrict__ X_sc = nullptr,
    float* __restrict__ X_pin = nullptr) {
#if INK_R9700_DEV && INK_HAS_WMMA
    constexpr int BQ = 64, BK = 64, HD = 128;
    constexpr int N_WAVES = 4 * GQA;
    constexpr int N_THREADS = 32 * N_WAVES;
    constexpr int LDK = HD + 8;   // 17,408 B
    constexpr int LDV = BK + 8;   // 18,432 B
    constexpr int LDP = 80;       // 16 * 80 * 2 = 2,560 B/wave

    union KvShared {
        alignas(16) half_t sK[BQ * LDK];
        alignas(16) half_t sVt[HD * LDV];
        alignas(16) half_t sRelP[144 * 16];
    };
    __shared__ KvShared kv;                                 // 18,432 B
    __shared__ alignas(16) half_t sPW[N_WAVES][16 * LDP];   // 30,720 B (GQA=3) or 40,960 B (GQA=4)

    const int tid = threadIdx.x;
    const int wave = tid >> 5;   // 0..N_WAVES-1
    const int lane = tid & 31;
    const int l16 = lane & 15;
    const int hi = lane >> 4;
    const int kvh = blockIdx.x;
    const int q_blk = blockIdx.y * BQ;
    if (kvh >= n_kv_heads || q_blk >= M) return;

    const int g = wave % GQA;     // GQA head 0..GQA-1 within KV head kvh
    const int qm = wave / GQA;    // M-tile 0..3 (16 rows per M-tile)
    const int qh = kvh * GQA + g;
    const int elems = n_kv_heads * HD;
    const int kv_off = kvh * HD;
    const int32_t* pt_row = page_table + slot * max_pages_per_slot;
    const float scale = rsqrtf(128.0f);

    // 1A. Load Q[16, 128] per wave via kv.sK (one GQA head at a time across N_THREADS -> coalesced!)
    strata::inkling2::hip::wmma_h_t q_frag[8];
    for (int gg = 0; gg < GQA; ++gg) {
        const int cur_qh = kvh * GQA + gg;
        for (int idx = tid; idx < BQ * (HD / 4); idx += N_THREADS) {
            const int r = idx >> 5;
            const int c4 = idx & 31;
            const int gm = q_blk + r;
            half_t* dst = &kv.sK[r * LDK + c4 * 4];
            if (gm < M) {
                const float4 qv = *reinterpret_cast<const float4*>(
                    Q + (static_cast<size_t>(gm) * n_q_heads + cur_qh) * HD + c4 * 4);
                dst[0] = static_cast<half_t>(qv.x * scale);
                dst[1] = static_cast<half_t>(qv.y * scale);
                dst[2] = static_cast<half_t>(qv.z * scale);
                dst[3] = static_cast<half_t>(qv.w * scale);
            } else {
                *reinterpret_cast<uint2*>(dst) = make_uint2(0u, 0u);
            }
        }
        sync_lds();
        if (g == gg) {
#pragma unroll
            for (int d = 0; d < 8; ++d) {
                q_frag[d] = strata::inkling2::hip::wmma_ld_h(&kv.sK[(qm * 16 + l16) * LDK + d * 16], hi);
            }
        }
        sync_lds();
    }

    // 1B. Load r_clip[16, 16] per wave via wave-private sPW[wave] (zero cross-wave sync needed!)
    strata::inkling2::hip::wmma_h_t r_frag{};
    if (r_clip_f16 != nullptr) {
        const int r_in_w = lane >> 1;   // 0..15
        const int h8 = lane & 1;        // 0..1 (8 half_t = 16 B)
        const int gm = q_blk + qm * 16 + r_in_w;
        half_t* dst = &sPW[wave][r_in_w * 16 + h8 * 8];
        if (gm < M) {
            *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(
                r_clip_f16 + (static_cast<size_t>(gm) * n_q_heads + qh) * 16 + h8 * 8);
        } else {
            *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
        }
        r_frag = strata::inkling2::hip::wmma_ld_h(&sPW[wave][l16 * 16], hi);
    }

    fv8 o_acc[8];
#pragma unroll
    for (int d = 0; d < 8; ++d) o_acc[d] = fv8_zero();

    float row_max[8], row_sum[8];
    const int q_w_base = q_blk + qm * 16;
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        const int gm = q_w_base + wmma_acc_m(r, lane);
        if (sink_logit && gm < M) {
            row_max[r] = sink_logit[static_cast<size_t>(gm) * n_q_heads + qh];
            row_sum[r] = 1.0f;
        } else {
            row_max[r] = -1e30f;
            row_sum[r] = 0.0f;
        }
    }

    const int q_min_pos = base_pos + q_blk;
    const int q_max_pos = base_pos + min(q_blk + BQ - 1, M - 1);
    const int k_begin = (swa_window > 0 && q_min_pos >= swa_window) ? (q_min_pos - swa_window + 1) : 0;
    const int k_blk_start = (k_begin / BK) * BK;

    for (int kb = k_blk_start; kb <= q_max_pos; kb += BK) {
        // 3A. Cooperative N_THREADS load of K[64, 128] ONCE for all GQA heads!
        const bool all_in_chunk = (kb >= base_pos && k_chunk_f16 != nullptr);
        if (all_in_chunk) {
            for (int idx = tid; idx < BK * (HD / 8); idx += N_THREADS) {
                const int r = idx >> 4;
                const int c8 = idx & 15;
                const int kp = kb + r;
                half_t* dst = &kv.sK[r * LDK + c8 * 8];
                if (kp <= q_max_pos) {
                    const size_t base = static_cast<size_t>(kp - base_pos) * elems + kv_off + c8 * 8;
                    *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(k_chunk_f16 + base);
                } else {
                    *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
                }
            }
        } else {
            for (int idx = tid; idx < BK * (HD / 4); idx += N_THREADS) {
                const int r = idx >> 5;
                const int c4 = idx & 31;
                const int kp = kb + r;
                half_t* dst = &kv.sK[r * LDK + c4 * 4];
                if (kp <= q_max_pos) {
                    if (kp >= base_pos && k_chunk_f16 != nullptr) {
                        const size_t base = static_cast<size_t>(kp - base_pos) * elems + kv_off + c4 * 4;
                        *reinterpret_cast<uint2*>(dst) = *reinterpret_cast<const uint2*>(k_chunk_f16 + base);
                    } else {
                        const int ring_p = (swa_window > 0) ? (kp % swa_ring) : kp;
                        const int phys = pt_row[ring_p >> 6];
                        const size_t tok_base = static_cast<size_t>(phys) * 64 + (ring_p & 63);
                        const size_t base = tok_base * elems + kv_off + c4 * 4;
                        if constexpr (FP8_KV) {
                            const float ks = k_scales ? k_scales[tok_base] : 1.0f;
                            const uint32_t kw = *reinterpret_cast<const uint32_t*>(static_cast<const uint8_t*>(k_pool) + base);
                            dst[0] = static_cast<half_t>(e4m3fn_to_f32(static_cast<uint8_t>(kw & 0xFFu)) * ks);
                            dst[1] = static_cast<half_t>(e4m3fn_to_f32(static_cast<uint8_t>((kw >> 8) & 0xFFu)) * ks);
                            dst[2] = static_cast<half_t>(e4m3fn_to_f32(static_cast<uint8_t>((kw >> 16) & 0xFFu)) * ks);
                            dst[3] = static_cast<half_t>(e4m3fn_to_f32(static_cast<uint8_t>((kw >> 24) & 0xFFu)) * ks);
                        } else {
                            *reinterpret_cast<uint2*>(dst) = *reinterpret_cast<const uint2*>(static_cast<const half_t*>(k_pool) + base);
                        }
                    }
                } else {
                    *reinterpret_cast<uint2*>(dst) = make_uint2(0u, 0u);
                }
            }
        }
        sync_lds();

        // 3B. S[16, 64] = Q_wave @ K^T
        fv8 s_acc[4] = {fv8_zero(), fv8_zero(), fv8_zero(), fv8_zero()};
#pragma unroll
        for (int d = 0; d < 8; ++d) {
#pragma unroll
            for (int kt = 0; kt < 4; ++kt) {
                const auto k_f = strata::inkling2::hip::wmma_ld_h(&kv.sK[(kt * 16 + l16) * LDK + d * 16], hi);
                s_acc[kt] = strata::inkling2::hip::wmma_f16(q_frag[d], k_f, s_acc[kt]);
            }
        }
        sync_lds();

        // 3B2. Shared RelPos table in kv.sRelP -> wave-private w_rb in sPW[wave]
        const bool blk_has_rb = (r_clip_f16 != nullptr && rel_proj_t_f16 != nullptr && (kb + BK - 1) > (q_min_pos - max_rel));
        int d_wave0 = 0;
        if (blk_has_rb) {
            const int d_blk0 = max(0, q_min_pos - (kb + BK - 1));
            const int d_blk_end = min(max_rel, q_max_pos - kb + 1);
            const int n_d = max(0, d_blk_end - d_blk0);
            const int n_pad = min(144, ((n_d + 15) & ~15));
            if (tid < n_pad * 2) {
                const int dr = tid >> 1;
                const int h8 = tid & 1;
                const int gd = d_blk0 + dr;
                half_t* dst = &kv.sRelP[dr * 16 + h8 * 8];
                if (gd < max_rel) {
                    // 32-bit byte offset from the (uniform) table base, written with tid so no separate per-lane h8 value stays live across
                    // the K loop: (d_blk0 + (tid >> 1)) * 32 + (tid & 1) * 16 == d_blk0 * 32 + tid * 16. The compiler then uses the
                    // saddr form instead of hoisting a per-lane 64-bit address, which cost 2 spilled VGPRs in the QUANT_AOUT variants.
                    *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(
                        reinterpret_cast<const char*>(rel_proj_t_f16) + (static_cast<uint32_t>(d_blk0) * 32u + static_cast<uint32_t>(tid) * 16u));
                } else {
                    *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
                }
            }
            sync_lds();

            const int q_w0 = q_min_pos + qm * 16;
            d_wave0 = max(d_blk0, q_w0 - (kb + BK - 1));
            const int rel_off = d_wave0 - d_blk0;
            const int col16 = wmma_acc_n(0, lane);
            half_t* w_rb = sPW[wave];
#pragma unroll
            for (int dt = 0; dt < 5; ++dt) {
                const int row_base = rel_off + dt * 16;
                if (row_base < n_pad) {
                    const int ridx = min(row_base + l16, 143);
                    const auto p_f = strata::inkling2::hip::wmma_ld_h(&kv.sRelP[ridx * 16], hi);
                    const fv8 rba = strata::inkling2::hip::wmma_f16(r_frag, p_f, fv8_zero());
#pragma unroll
                    for (int r = 0; r < 8; ++r) {
                        const int rm = wmma_acc_m(r, lane);
                        w_rb[rm * LDP + dt * 16 + col16] = static_cast<half_t>(rba[r]);
                    }
                }
            }
            sync_lds();  // free kv union for sVt load below!
        }

        // 3C. Online softmax per wave -> overwrites sPW[wave][rm * LDP + 0..63] AFTER reading w_rb[rm * LDP + dd]!
        const int col16 = wmma_acc_n(0, lane);
        const bool blk_full_causal = (kb + BK - 1 <= q_min_pos) && (swa_window <= 0 || (q_max_pos - kb < swa_window));
        half_t* w_pw = sPW[wave];
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int rm = wmma_acc_m(r, lane);
            const int gm = q_w_base + rm;
            const int qp = base_pos + gm;
            float sv[4];
            float lmax = -1e30f;
            if (blk_full_causal && gm < M && !blk_has_rb) {
#pragma unroll
                for (int kt = 0; kt < 4; ++kt) {
                    const float val = s_acc[kt][r];
                    sv[kt] = val;
                    lmax = fmaxf(lmax, val);
                }
            } else {
#pragma unroll
                for (int kt = 0; kt < 4; ++kt) {
                    const int kp = kb + kt * 16 + col16;
                    const int dist = qp - kp;
                    if (gm < M && kp <= qp && (swa_window <= 0 || dist < swa_window)) {
                        float val = s_acc[kt][r];
                        if (blk_has_rb && dist < max_rel) {
                            const int dd = dist - d_wave0;
                            if (dd >= 0 && dd < 80) val += static_cast<float>(w_pw[rm * LDP + dd]);
                        }
                        sv[kt] = val;
                        lmax = fmaxf(lmax, val);
                    } else {
                        sv[kt] = -1e30f;
                    }
                }
            }
            lmax = fmaxf(lmax, __shfl_xor(lmax, 8, 32));
            lmax = fmaxf(lmax, __shfl_xor(lmax, 4, 32));
            lmax = fmaxf(lmax, __shfl_xor(lmax, 2, 32));
            lmax = fmaxf(lmax, __shfl_xor(lmax, 1, 32));

            const float nm = fmaxf(row_max[r], lmax);
            const float alpha = (row_sum[r] > 0.0f) ? __expf(row_max[r] - nm) : 0.0f;
#pragma unroll
            for (int d = 0; d < 8; ++d) o_acc[d][r] *= alpha;
            row_sum[r] *= alpha;
            row_max[r] = nm;

            float lsum = 0.0f;
#pragma unroll
            for (int kt = 0; kt < 4; ++kt) {
                const float pv = (sv[kt] > -1e20f) ? __expf(sv[kt] - nm) : 0.0f;
                lsum += pv;
                w_pw[rm * LDP + kt * 16 + col16] = static_cast<half_t>(pv);
            }
            lsum += __shfl_xor(lsum, 8, 32);
            lsum += __shfl_xor(lsum, 4, 32);
            lsum += __shfl_xor(lsum, 2, 32);
            lsum += __shfl_xor(lsum, 1, 32);
            row_sum[r] += lsum;
        }

        // 3D. Cooperative N_THREADS load of V[64, 128]^T ONCE for all GQA heads!
        if (all_in_chunk && v_chunk_f16 != nullptr) {
            for (int idx = tid; idx < BK * (HD / 8); idx += N_THREADS) {
                const int r = idx >> 4;
                const int c8 = idx & 15;
                const int kp = kb + r;
                const int d0 = c8 * 8;
                if (kp <= q_max_pos) {
                    const size_t base = static_cast<size_t>(kp - base_pos) * elems + kv_off + d0;
                    const uint4 vw = *reinterpret_cast<const uint4*>(v_chunk_f16 + base);
                    const hv2 v01 = __builtin_bit_cast(hv2, vw.x);
                    const hv2 v23 = __builtin_bit_cast(hv2, vw.y);
                    const hv2 v45 = __builtin_bit_cast(hv2, vw.z);
                    const hv2 v67 = __builtin_bit_cast(hv2, vw.w);
                    kv.sVt[(d0 + 0) * LDV + r] = v01[0]; kv.sVt[(d0 + 1) * LDV + r] = v01[1];
                    kv.sVt[(d0 + 2) * LDV + r] = v23[0]; kv.sVt[(d0 + 3) * LDV + r] = v23[1];
                    kv.sVt[(d0 + 4) * LDV + r] = v45[0]; kv.sVt[(d0 + 5) * LDV + r] = v45[1];
                    kv.sVt[(d0 + 6) * LDV + r] = v67[0]; kv.sVt[(d0 + 7) * LDV + r] = v67[1];
                } else {
#pragma unroll
                    for (int j = 0; j < 8; ++j) kv.sVt[(d0 + j) * LDV + r] = static_cast<half_t>(0.0f);
                }
            }
        } else {
            for (int idx = tid; idx < BK * (HD / 4); idx += N_THREADS) {
                const int r = idx >> 5;
                const int c4 = idx & 31;
                const int kp = kb + r;
                const int d0 = c4 * 4;
                if (kp <= q_max_pos) {
                    if (kp >= base_pos && v_chunk_f16 != nullptr) {
                        const size_t base = static_cast<size_t>(kp - base_pos) * elems + kv_off + d0;
                        const uint2 vw = *reinterpret_cast<const uint2*>(v_chunk_f16 + base);
                        const hv2 v01 = __builtin_bit_cast(hv2, vw.x);
                        const hv2 v23 = __builtin_bit_cast(hv2, vw.y);
                        kv.sVt[(d0 + 0) * LDV + r] = v01[0]; kv.sVt[(d0 + 1) * LDV + r] = v01[1];
                        kv.sVt[(d0 + 2) * LDV + r] = v23[0]; kv.sVt[(d0 + 3) * LDV + r] = v23[1];
                    } else {
                        const int ring_p = (swa_window > 0) ? (kp % swa_ring) : kp;
                        const int phys = pt_row[ring_p >> 6];
                        const size_t tok_base = static_cast<size_t>(phys) * 64 + (ring_p & 63);
                        const size_t base = tok_base * elems + kv_off + d0;
                        if constexpr (FP8_KV) {
                            const float vs = v_scales ? v_scales[tok_base] : 1.0f;
                            const uint32_t vw = *reinterpret_cast<const uint32_t*>(static_cast<const uint8_t*>(v_pool) + base);
                            kv.sVt[(d0 + 0) * LDV + r] = static_cast<half_t>(e4m3fn_to_f32(static_cast<uint8_t>(vw & 0xFFu)) * vs);
                            kv.sVt[(d0 + 1) * LDV + r] = static_cast<half_t>(e4m3fn_to_f32(static_cast<uint8_t>((vw >> 8) & 0xFFu)) * vs);
                            kv.sVt[(d0 + 2) * LDV + r] = static_cast<half_t>(e4m3fn_to_f32(static_cast<uint8_t>((vw >> 16) & 0xFFu)) * vs);
                            kv.sVt[(d0 + 3) * LDV + r] = static_cast<half_t>(e4m3fn_to_f32(static_cast<uint8_t>((vw >> 24) & 0xFFu)) * vs);
                        } else {
                            const uint2 vw = *reinterpret_cast<const uint2*>(static_cast<const half_t*>(v_pool) + base);
                            const hv2 v01 = __builtin_bit_cast(hv2, vw.x);
                            const hv2 v23 = __builtin_bit_cast(hv2, vw.y);
                            kv.sVt[(d0 + 0) * LDV + r] = v01[0]; kv.sVt[(d0 + 1) * LDV + r] = v01[1];
                            kv.sVt[(d0 + 2) * LDV + r] = v23[0]; kv.sVt[(d0 + 3) * LDV + r] = v23[1];
                        }
                    }
                } else {
                    kv.sVt[(d0 + 0) * LDV + r] = static_cast<half_t>(0.0f);
                    kv.sVt[(d0 + 1) * LDV + r] = static_cast<half_t>(0.0f);
                    kv.sVt[(d0 + 2) * LDV + r] = static_cast<half_t>(0.0f);
                    kv.sVt[(d0 + 3) * LDV + r] = static_cast<half_t>(0.0f);
                }
            }
        }
        sync_lds();

        // 3E. O[16, 128] += P_wave[16, 64] @ V[64, 128]
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            const auto p_f = strata::inkling2::hip::wmma_ld_h(&sPW[wave][l16 * LDP + kk * 16], hi);
#pragma unroll
            for (int d = 0; d < 8; ++d) {
                const auto v_f = strata::inkling2::hip::wmma_ld_h(&kv.sVt[(d * 16 + l16) * LDV + kk * 16], hi);
                o_acc[d] = strata::inkling2::hip::wmma_f16(p_f, v_f, o_acc[d]);
            }
        }
        sync_lds();
    }

    // 4. Normalize + sigmoid(gate_attn) -> O_out (+ optional zero-LDS half-wave QUANT_AOUT -> X_q8/X_sc/X_pin!)
    const int d_col = wmma_acc_n(0, lane);
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        const int gm = q_w_base + wmma_acc_m(r, lane);
        const float inv_s = 1.0f / fmaxf(row_sum[r], 1e-30f);
        const size_t row_off = (static_cast<size_t>(gm) * n_q_heads + qh) * HD;
        if constexpr (QUANT_AOUT) {
            if (gm < M && kvh == 0 && g == 0 && d_col == 0) X_pin[gm] = 0.0f;
#pragma unroll
            for (int b32 = 0; b32 < 4; ++b32) {
                const int d0 = 2 * b32, d1 = 2 * b32 + 1;
                const int c0 = d0 * 16 + d_col, c1 = d1 * 16 + d_col;
                float v0 = 0.0f, v1 = 0.0f;
                if (gm < M) {
                    v0 = o_acc[d0][r] * inv_s;
                    v1 = o_acc[d1][r] * inv_s;
                    if (gate_attn != nullptr) {
                        v0 *= 1.0f / (1.0f + __expf(-gate_attn[row_off + c0]));
                        v1 *= 1.0f / (1.0f + __expf(-gate_attn[row_off + c1]));
                    }
                    if (O_out != nullptr) {
                        O_out[row_off + c0] = v0;
                        O_out[row_off + c1] = v1;
                    }
                }
                float am = fmaxf(fabsf(v0), fabsf(v1));
                am = fmaxf(am, __shfl_xor(am, 8, 32));
                am = fmaxf(am, __shfl_xor(am, 4, 32));
                am = fmaxf(am, __shfl_xor(am, 2, 32));
                am = fmaxf(am, __shfl_xor(am, 1, 32));
                if (gm < M) {
                    const float sc = (am > 0.0f) ? (am * (1.0f / 127.0f)) : 0.0f;
                    const float inv = (am > 0.0f) ? (127.0f / am) : 0.0f;
                    int q0 = __float2int_rn(v0 * inv);
                    int q1 = __float2int_rn(v1 * inv);
                    q0 = q0 < -127 ? -127 : (q0 > 127 ? 127 : q0);
                    q1 = q1 < -127 ? -127 : (q1 > 127 ? 127 : q1);
                    X_q8[row_off + c0] = static_cast<int8_t>(q0);
                    X_q8[row_off + c1] = static_cast<int8_t>(q1);
                    if (d_col == 0) {
                        X_sc[(static_cast<size_t>(gm) * n_q_heads + qh) * 4 + b32] = sc;
                    }
                }
            }
        } else if (gm < M) {
#pragma unroll
            for (int d = 0; d < 8; ++d) {
                const int col = d * 16 + d_col;
                float val = o_acc[d][r] * inv_s;
                if (gate_attn != nullptr) {
                    const float gv = gate_attn[row_off + col];
                    val *= 1.0f / (1.0f + __expf(-gv));
                }
                O_out[row_off + col] = val;
            }
        }
    }
#else
    (void)Q; (void)gate_attn; (void)r_clip_f16; (void)rel_proj_t_f16; (void)sink_logit;
    (void)slot; (void)base_pos; (void)page_table; (void)max_pages_per_slot;
    (void)k_pool; (void)v_pool; (void)k_scales; (void)v_scales; (void)k_chunk_f16; (void)v_chunk_f16;
    (void)O_out; (void)M; (void)n_q_heads; (void)n_kv_heads; (void)swa_window; (void)swa_ring; (void)max_rel;
    (void)X_q8; (void)X_sc; (void)X_pin;
#endif
}

// Multi-Slot Grouped WMMA FlashAttention-2 Tile Descriptor (16 B aligned) for C64 Prefill & C64 bspec!
struct MultiSlotAttnTile {
    int32_t row0;
    int32_t n_rows;
    int32_t base_pos;
    int16_t slot;
    int16_t q_blk64;
};
static_assert(sizeof(MultiSlotAttnTile) == 16, "MultiSlotAttnTile must be 16 bytes");

// Multi-Slot Grouped Shared-KV WMMA FlashAttention-2 (collapses 11,551-token C64 prefill attn from 455 ms -> ~20 ms,
// and C64 bspec L=3 attn from 15.9 ms -> ~3 ms by sharing KV across all Q rows of each slot!):
// Grid: (n_kv_heads = 8, n_tiles), Block: 32 * 4 * GQA
template <bool FP8_KV, int GQA = 4>
__global__ void __launch_bounds__(32 * 4 * GQA, 2) k_r9700_flash_gqa4_multislot_wmma(
    const float* __restrict__ Q,
    const float* __restrict__ gate_attn,
    const half_t* __restrict__ r_clip_f16,
    const half_t* __restrict__ rel_proj_t_f16,
    const float* __restrict__ sink_logit,
    const MultiSlotAttnTile* __restrict__ tiles,
    const int32_t* __restrict__ page_table, int max_pages_per_slot,
    const void* __restrict__ k_pool, const void* __restrict__ v_pool,
    const float* __restrict__ k_scales, const float* __restrict__ v_scales,
    float* __restrict__ O_out,
    int n_tiles, int n_q_heads, int n_kv_heads, int swa_window, int swa_ring, int max_rel) {
#if INK_R9700_DEV && INK_HAS_WMMA
    constexpr int BQ = 64, BK = 64, HD = 128;
    constexpr int N_WAVES = 4 * GQA;
    constexpr int N_THREADS = 32 * N_WAVES;
    constexpr int LDK = HD + 8;
    constexpr int LDV = BK + 8;
    constexpr int LDP = 80;

    if (static_cast<int>(blockIdx.y) >= n_tiles || static_cast<int>(blockIdx.x) >= n_kv_heads) return;
    const MultiSlotAttnTile tl = tiles[blockIdx.y];
    const int slot = tl.slot;
    const int base_pos = tl.base_pos;
    const int M = tl.n_rows;
    const int q_blk = static_cast<int>(tl.q_blk64) * BQ;
    if (q_blk >= M) return;

    const float* Q_s = Q + static_cast<size_t>(tl.row0) * n_q_heads * HD;
    const float* gate_s = gate_attn ? (gate_attn + static_cast<size_t>(tl.row0) * n_q_heads * HD) : nullptr;
    const half_t* r_s = r_clip_f16 ? (r_clip_f16 + static_cast<size_t>(tl.row0) * n_q_heads * 16) : nullptr;
    const float* sink_s = sink_logit ? (sink_logit + static_cast<size_t>(tl.row0) * n_q_heads) : nullptr;
    float* O_s = O_out + static_cast<size_t>(tl.row0) * n_q_heads * HD;

    union KvShared {
        alignas(16) half_t sK[BQ * LDK];
        alignas(16) half_t sVt[HD * LDV];
        alignas(16) half_t sRelP[144 * 16];
    };
    __shared__ KvShared kv;
    __shared__ alignas(16) half_t sPW[N_WAVES][16 * LDP];

    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int l16 = lane & 15;
    const int hi = lane >> 4;
    const int kvh = blockIdx.x;
    const int g = wave % GQA;
    const int qm = wave / GQA;
    const int qh = kvh * GQA + g;
    const int elems = n_kv_heads * HD;
    const int kv_off = kvh * HD;
    const int32_t* pt_row = page_table + slot * max_pages_per_slot;
    const float scale = rsqrtf(128.0f);
    const int q_rows = min(BQ, M - q_blk);
    const int q_w_base = q_blk + qm * 16;
    const bool wave_active = (q_w_base < M);

    strata::inkling2::hip::wmma_h_t q_frag[8];
    for (int gg = 0; gg < GQA; ++gg) {
        const int cur_qh = kvh * GQA + gg;
        for (int idx = tid; idx < q_rows * (HD / 4); idx += N_THREADS) {
            const int r = idx >> 5;
            const int c4 = idx & 31;
            const int gm = q_blk + r;
            half_t* dst = &kv.sK[r * LDK + c4 * 4];
            const float4 qv = *reinterpret_cast<const float4*>(
                Q_s + (static_cast<size_t>(gm) * n_q_heads + cur_qh) * HD + c4 * 4);
            dst[0] = static_cast<half_t>(qv.x * scale);
            dst[1] = static_cast<half_t>(qv.y * scale);
            dst[2] = static_cast<half_t>(qv.z * scale);
            dst[3] = static_cast<half_t>(qv.w * scale);
        }
        for (int idx = q_rows * (HD / 4) + tid; idx < BQ * (HD / 4); idx += N_THREADS) {
            const int r = idx >> 5;
            const int c4 = idx & 31;
            *reinterpret_cast<uint2*>(&kv.sK[r * LDK + c4 * 4]) = make_uint2(0u, 0u);
        }
        sync_lds();
        if (g == gg && wave_active) {
#pragma unroll
            for (int d = 0; d < 8; ++d) {
                q_frag[d] = strata::inkling2::hip::wmma_ld_h(&kv.sK[(qm * 16 + l16) * LDK + d * 16], hi);
            }
        }
        sync_lds();
    }

    strata::inkling2::hip::wmma_h_t r_frag{};
    if (r_s != nullptr && wave_active) {
        const int r_in_w = lane >> 1;
        const int h8 = lane & 1;
        const int gm = q_w_base + r_in_w;
        half_t* dst = &sPW[wave][r_in_w * 16 + h8 * 8];
        if (gm < M) {
            *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(
                r_s + (static_cast<size_t>(gm) * n_q_heads + qh) * 16 + h8 * 8);
        } else {
            *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
        }
        r_frag = strata::inkling2::hip::wmma_ld_h(&sPW[wave][l16 * 16], hi);
    }

    fv8 o_acc[8];
#pragma unroll
    for (int d = 0; d < 8; ++d) o_acc[d] = fv8_zero();

    float row_max[8], row_sum[8];
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        const int gm = q_w_base + wmma_acc_m(r, lane);
        if (sink_s && gm < M) {
            row_max[r] = sink_s[static_cast<size_t>(gm) * n_q_heads + qh];
            row_sum[r] = 1.0f;
        } else {
            row_max[r] = -1e30f;
            row_sum[r] = 0.0f;
        }
    }

    const int q_min_pos = base_pos + q_blk;
    const int q_max_pos = base_pos + min(q_blk + BQ - 1, M - 1);
    const int k_begin = (swa_window > 0 && q_min_pos >= swa_window) ? (q_min_pos - swa_window + 1) : 0;
    const int k_blk_start = (k_begin / BK) * BK;

    for (int kb = k_blk_start; kb <= q_max_pos; kb += BK) {
        for (int idx = tid; idx < BK * (HD / 4); idx += N_THREADS) {
            const int r = idx >> 5;
            const int c4 = idx & 31;
            const int kp = kb + r;
            half_t* dst = &kv.sK[r * LDK + c4 * 4];
            if (kp <= q_max_pos) {
                const int ring_p = (swa_window > 0) ? (kp % swa_ring) : kp;
                const int phys = pt_row[ring_p >> 6];
                const size_t tok_base = static_cast<size_t>(phys) * 64 + (ring_p & 63);
                const size_t base = tok_base * elems + kv_off + c4 * 4;
                if constexpr (FP8_KV) {
                    const float ks = k_scales ? k_scales[tok_base] : 1.0f;
                    const uint32_t kw = *reinterpret_cast<const uint32_t*>(static_cast<const uint8_t*>(k_pool) + base);
                    *reinterpret_cast<uint2*>(dst) = make_uint2(
                        __builtin_bit_cast(uint32_t, hv2{static_cast<half_t>(e4m3fn_to_f32(static_cast<uint8_t>(kw & 0xFFu)) * ks),
                                                         static_cast<half_t>(e4m3fn_to_f32(static_cast<uint8_t>((kw >> 8) & 0xFFu)) * ks)}),
                        __builtin_bit_cast(uint32_t, hv2{static_cast<half_t>(e4m3fn_to_f32(static_cast<uint8_t>((kw >> 16) & 0xFFu)) * ks),
                                                         static_cast<half_t>(e4m3fn_to_f32(static_cast<uint8_t>((kw >> 24) & 0xFFu)) * ks)}));
                } else {
                    *reinterpret_cast<uint2*>(dst) = *reinterpret_cast<const uint2*>(static_cast<const half_t*>(k_pool) + base);
                }
            } else {
                *reinterpret_cast<uint2*>(dst) = make_uint2(0u, 0u);
            }
        }
        sync_lds();

        fv8 s_acc[4] = {fv8_zero(), fv8_zero(), fv8_zero(), fv8_zero()};
        if (wave_active) {
#pragma unroll
            for (int d = 0; d < 8; ++d) {
#pragma unroll
                for (int kt = 0; kt < 4; ++kt) {
                    const auto k_f = strata::inkling2::hip::wmma_ld_h(&kv.sK[(kt * 16 + l16) * LDK + d * 16], hi);
                    s_acc[kt] = strata::inkling2::hip::wmma_f16(q_frag[d], k_f, s_acc[kt]);
                }
            }
        }
        sync_lds();

        const bool blk_has_rb = (r_s != nullptr && rel_proj_t_f16 != nullptr && (kb + BK - 1) > (q_min_pos - max_rel));
        int d_wave0 = 0;
        if (blk_has_rb) {
            const int d_blk0 = max(0, q_min_pos - (kb + BK - 1));
            const int d_blk_end = min(max_rel, q_max_pos - kb + 1);
            const int n_d = max(0, d_blk_end - d_blk0);
            const int n_pad = min(144, ((n_d + 15) & ~15));
            if (tid < n_pad * 2) {
                const int dr = tid >> 1;
                const int h8 = tid & 1;
                const int gd = d_blk0 + dr;
                half_t* dst = &kv.sRelP[dr * 16 + h8 * 8];
                if (gd < max_rel) {
                    *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(
                        rel_proj_t_f16 + static_cast<size_t>(gd) * 16 + h8 * 8);
                } else {
                    *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
                }
            }
            sync_lds();

            if (wave_active) {
                const int q_w0 = q_min_pos + qm * 16;
                d_wave0 = max(d_blk0, q_w0 - (kb + BK - 1));
                const int rel_off = d_wave0 - d_blk0;
                const int col16 = wmma_acc_n(0, lane);
                half_t* w_rb = sPW[wave];
#pragma unroll
                for (int dt = 0; dt < 5; ++dt) {
                    const int row_base = rel_off + dt * 16;
                    fv8 rba = fv8_zero();
                    if (row_base < n_pad) {
                        const int ridx = min(row_base + l16, 143);
                        const auto p_f = strata::inkling2::hip::wmma_ld_h(&kv.sRelP[ridx * 16], hi);
                        rba = strata::inkling2::hip::wmma_f16(r_frag, p_f, rba);
                    }
#pragma unroll
                    for (int r = 0; r < 8; ++r) {
                        const int rm = wmma_acc_m(r, lane);
                        w_rb[rm * LDP + dt * 16 + col16] = static_cast<half_t>(rba[r]);
                    }
                }
            }
            sync_lds();
        }

        if (wave_active) {
            const int col16 = wmma_acc_n(0, lane);
            const bool blk_full_causal = (kb + BK - 1 <= q_min_pos) && (swa_window <= 0 || (q_max_pos - kb < swa_window));
            half_t* w_pw = sPW[wave];
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int rm = wmma_acc_m(r, lane);
                const int gm = q_w_base + rm;
                const int qp = base_pos + gm;
                float sv[4];
                float lmax = -1e30f;
                if (blk_full_causal && gm < M && !blk_has_rb) {
#pragma unroll
                    for (int kt = 0; kt < 4; ++kt) {
                        const float val = s_acc[kt][r];
                        sv[kt] = val;
                        lmax = fmaxf(lmax, val);
                    }
                } else {
#pragma unroll
                    for (int kt = 0; kt < 4; ++kt) {
                        const int kp = kb + kt * 16 + col16;
                        const int dist = qp - kp;
                        if (gm < M && kp <= qp && (swa_window <= 0 || dist < swa_window)) {
                            float val = s_acc[kt][r];
                            if (blk_has_rb && dist < max_rel) {
                                const int dd = dist - d_wave0;
                                if (dd >= 0 && dd < 80) val += static_cast<float>(w_pw[rm * LDP + dd]);
                            }
                            sv[kt] = val;
                            lmax = fmaxf(lmax, val);
                        } else {
                            sv[kt] = -1e30f;
                        }
                    }
                }
                lmax = fmaxf(lmax, __shfl_xor(lmax, 8, 32));
                lmax = fmaxf(lmax, __shfl_xor(lmax, 4, 32));
                lmax = fmaxf(lmax, __shfl_xor(lmax, 2, 32));
                lmax = fmaxf(lmax, __shfl_xor(lmax, 1, 32));

                const float nm = fmaxf(row_max[r], lmax);
                const float alpha = (row_sum[r] > 0.0f) ? __expf(row_max[r] - nm) : 0.0f;
#pragma unroll
                for (int d = 0; d < 8; ++d) o_acc[d][r] *= alpha;
                row_sum[r] *= alpha;
                row_max[r] = nm;

                float lsum = 0.0f;
#pragma unroll
                for (int kt = 0; kt < 4; ++kt) {
                    const float pv = (sv[kt] > -1e20f) ? __expf(sv[kt] - nm) : 0.0f;
                    lsum += pv;
                    w_pw[rm * LDP + kt * 16 + col16] = static_cast<half_t>(pv);
                }
                lsum += __shfl_xor(lsum, 8, 32);
                lsum += __shfl_xor(lsum, 4, 32);
                lsum += __shfl_xor(lsum, 2, 32);
                lsum += __shfl_xor(lsum, 1, 32);
                row_sum[r] += lsum;
            }
        }

        for (int idx = tid; idx < BK * (HD / 4); idx += N_THREADS) {
            const int r = idx >> 5;
            const int c4 = idx & 31;
            const int kp = kb + r;
            const int d0 = c4 * 4;
            if (kp <= q_max_pos) {
                const int ring_p = (swa_window > 0) ? (kp % swa_ring) : kp;
                const int phys = pt_row[ring_p >> 6];
                const size_t tok_base = static_cast<size_t>(phys) * 64 + (ring_p & 63);
                const size_t base = tok_base * elems + kv_off + d0;
                if constexpr (FP8_KV) {
                    const float vs = v_scales ? v_scales[tok_base] : 1.0f;
                    const uint32_t vw = *reinterpret_cast<const uint32_t*>(static_cast<const uint8_t*>(v_pool) + base);
                    kv.sVt[(d0 + 0) * LDV + r] = static_cast<half_t>(e4m3fn_to_f32(static_cast<uint8_t>(vw & 0xFFu)) * vs);
                    kv.sVt[(d0 + 1) * LDV + r] = static_cast<half_t>(e4m3fn_to_f32(static_cast<uint8_t>((vw >> 8) & 0xFFu)) * vs);
                    kv.sVt[(d0 + 2) * LDV + r] = static_cast<half_t>(e4m3fn_to_f32(static_cast<uint8_t>((vw >> 16) & 0xFFu)) * vs);
                    kv.sVt[(d0 + 3) * LDV + r] = static_cast<half_t>(e4m3fn_to_f32(static_cast<uint8_t>((vw >> 24) & 0xFFu)) * vs);
                } else {
                    const uint2 vw = *reinterpret_cast<const uint2*>(static_cast<const half_t*>(v_pool) + base);
                    const hv2 v01 = __builtin_bit_cast(hv2, vw.x);
                    const hv2 v23 = __builtin_bit_cast(hv2, vw.y);
                    kv.sVt[(d0 + 0) * LDV + r] = v01[0]; kv.sVt[(d0 + 1) * LDV + r] = v01[1];
                    kv.sVt[(d0 + 2) * LDV + r] = v23[0]; kv.sVt[(d0 + 3) * LDV + r] = v23[1];
                }
            } else {
                kv.sVt[(d0 + 0) * LDV + r] = static_cast<half_t>(0.0f);
                kv.sVt[(d0 + 1) * LDV + r] = static_cast<half_t>(0.0f);
                kv.sVt[(d0 + 2) * LDV + r] = static_cast<half_t>(0.0f);
                kv.sVt[(d0 + 3) * LDV + r] = static_cast<half_t>(0.0f);
            }
        }
        sync_lds();

        if (wave_active) {
#pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                const auto p_f = strata::inkling2::hip::wmma_ld_h(&sPW[wave][l16 * LDP + kk * 16], hi);
#pragma unroll
                for (int d = 0; d < 8; ++d) {
                    const auto v_f = strata::inkling2::hip::wmma_ld_h(&kv.sVt[(d * 16 + l16) * LDV + kk * 16], hi);
                    o_acc[d] = strata::inkling2::hip::wmma_f16(p_f, v_f, o_acc[d]);
                }
            }
        }
        sync_lds();
    }

    if (wave_active) {
        const int d_col = wmma_acc_n(0, lane);
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int gm = q_w_base + wmma_acc_m(r, lane);
            if (gm < M) {
                const float inv_s = 1.0f / fmaxf(row_sum[r], 1e-30f);
                const size_t row_off = (static_cast<size_t>(gm) * n_q_heads + qh) * HD;
#pragma unroll
                for (int d = 0; d < 8; ++d) {
                    const int col = d * 16 + d_col;
                    float val = o_acc[d][r] * inv_s;
                    if (gate_s != nullptr) {
                        const float gv = gate_s[row_off + col];
                        val *= 1.0f / (1.0f + __expf(-gv));
                    }
                    O_s[row_off + col] = val;
                }
            }
        }
    }
#else
    (void)Q; (void)gate_attn; (void)r_clip_f16; (void)rel_proj_t_f16; (void)sink_logit; (void)tiles;
    (void)page_table; (void)max_pages_per_slot; (void)k_pool; (void)v_pool; (void)k_scales; (void)v_scales;
    (void)O_out; (void)n_tiles; (void)n_q_heads; (void)n_kv_heads; (void)swa_window; (void)swa_ring; (void)max_rel;
#endif
}

// GQA-3 / GQA-4 Shared-KV Decode / C64 Split-KV Partials (GQA-fold less KV DRAM + in-register RelPos, ZERO sc_rel_bias_!)
// Grid: (n_kv_heads = 8, B, n_splits), Block: 256 (<=16.25 KB LDS -> 100% 32-wave/WGP occupancy!)
// Output layout: part[((b * n_kv_heads + kvh) * n_splits + sp) * GQA * 130 + g * 130 + {0=m, 1=l, 2..129=o}]
template <bool FP8_KV, int GQA = 4>
__global__ void __launch_bounds__(256, 2) k_r9700_flash_gqa4_splitkv_part(
    const float* __restrict__ Q,                // [B, n_q_heads, 128]
    const half_t* __restrict__ r_clip_f16,      // [B, n_q_heads, 16]
    const half_t* __restrict__ rel_proj_t_f16,  // [max_rel, 16]
    const float* __restrict__ sink_logit,       // [B, n_q_heads]
    const int32_t* __restrict__ slot_ids,       // [B]
    const int32_t* __restrict__ pos_arr,        // [B]
    const int32_t* __restrict__ page_table, int max_pages_per_slot,
    const void* __restrict__ k_pool, const void* __restrict__ v_pool,
    const float* __restrict__ k_scales, const float* __restrict__ v_scales,
    float* __restrict__ part_out,
    int B, int n_q_heads, int n_kv_heads, int n_splits, int swa_window, int swa_ring, int max_rel) {
#if INK_R9700_DEV
    const int kvh = blockIdx.x;
    const int b = blockIdx.y;
    const int sp = blockIdx.z;
    if (kvh >= n_kv_heads || b >= B || sp >= n_splits) return;

    __shared__ float s_o[8][GQA][128];
    __shared__ float s_m[8][GQA];
    __shared__ float s_l[8][GQA];

    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int d4 = lane * 4;
    const int slot = slot_ids[b];
    const int qp = pos_arr[b];
    const int k_min = (swa_window > 0 && qp >= swa_window) ? (qp - swa_window + 1) : 0;
    const int n_keys = qp - k_min + 1;
    const int chunk = (n_keys + n_splits - 1) / n_splits;
    const int k_start = k_min + sp * chunk;
    const int k_end = min(qp + 1, k_start + chunk);

    const float scale = rsqrtf(128.0f);
    float4 q_reg[GQA];
    float r_reg[GQA];
#pragma unroll
    for (int g = 0; g < GQA; ++g) {
        const int qh = kvh * GQA + g;
        const float4 qv = *reinterpret_cast<const float4*>(Q + (static_cast<size_t>(b) * n_q_heads + qh) * 128 + d4);
        q_reg[g] = make_float4(qv.x * scale, qv.y * scale, qv.z * scale, qv.w * scale);
        r_reg[g] = (r_clip_f16 != nullptr && lane < 16)
            ? static_cast<float>(r_clip_f16[(static_cast<size_t>(b) * n_q_heads + qh) * 16 + lane])
            : 0.0f;
    }

    float m_run[GQA], l_run[GQA];
    float4 o_acc[GQA];
#pragma unroll
    for (int g = 0; g < GQA; ++g) {
        if (sp == 0 && wave == 0 && sink_logit != nullptr) {
            m_run[g] = sink_logit[static_cast<size_t>(b) * n_q_heads + kvh * GQA + g];
            l_run[g] = 1.0f;
        } else {
            m_run[g] = -1e30f;
            l_run[g] = 0.0f;
        }
        o_acc[g] = make_float4(0, 0, 0, 0);
    }

    const int elems = n_kv_heads * 128;
    const int kv_off = kvh * 128 + d4;
    const int32_t* pt_row = page_table + slot * max_pages_per_slot;

    for (int kp = k_start + wave; kp < k_end; kp += 8) {
        const int ring_p = (swa_window > 0) ? (kp % swa_ring) : kp;
        const int phys = pt_row[ring_p >> 6];
        const size_t tok_base = static_cast<size_t>(phys) * 64 + (ring_p & 63);
        const size_t base = tok_base * elems + kv_off;

        float4 kv;
        if constexpr (FP8_KV) {
            const float ks = k_scales ? k_scales[tok_base] : 1.0f;
            const uint32_t kw = *reinterpret_cast<const uint32_t*>(static_cast<const uint8_t*>(k_pool) + base);
            kv = make_float4(
                e4m3fn_to_f32(static_cast<uint8_t>(kw & 0xFFu)) * ks,
                e4m3fn_to_f32(static_cast<uint8_t>((kw >> 8) & 0xFFu)) * ks,
                e4m3fn_to_f32(static_cast<uint8_t>((kw >> 16) & 0xFFu)) * ks,
                e4m3fn_to_f32(static_cast<uint8_t>((kw >> 24) & 0xFFu)) * ks);
        } else {
            const uint2 kw = *reinterpret_cast<const uint2*>(static_cast<const half_t*>(k_pool) + base);
            const hv2 h0 = __builtin_bit_cast(hv2, kw.x);
            const hv2 h1 = __builtin_bit_cast(hv2, kw.y);
            kv = make_float4(static_cast<float>(h0[0]), static_cast<float>(h0[1]),
                             static_cast<float>(h1[0]), static_cast<float>(h1[1]));
        }

        const int dist = qp - kp;
        float rp = 0.0f;
        if (rel_proj_t_f16 != nullptr && dist >= 0 && dist < max_rel && lane < 16) {
            rp = static_cast<float>(rel_proj_t_f16[static_cast<size_t>(dist) * 16 + lane]);
        }

        float p_w[GQA], al_w[GQA];
#pragma unroll
        for (int g = 0; g < GQA; ++g) {
            float dot = q_reg[g].x * kv.x + q_reg[g].y * kv.y + q_reg[g].z * kv.z + q_reg[g].w * kv.w;
            dot = wave32_sum(dot);
            if (rel_proj_t_f16 != nullptr && dist >= 0 && dist < max_rel) {
                float rb = r_reg[g] * rp;
                rb += __shfl_xor(rb, 8, 32);
                rb += __shfl_xor(rb, 4, 32);
                rb += __shfl_xor(rb, 2, 32);
                rb += __shfl_xor(rb, 1, 32);
                rb = __shfl(rb, 0, 32);
                dot += rb;
            }
            const float nm = fmaxf(m_run[g], dot);
            const float al = (l_run[g] > 0.0f) ? __expf(m_run[g] - nm) : 0.0f;
            const float pv = __expf(dot - nm);
            l_run[g] = l_run[g] * al + pv;
            m_run[g] = nm;
            al_w[g] = al;
            p_w[g] = pv;
        }

        float4 vv;
        if constexpr (FP8_KV) {
            const float vs = v_scales ? v_scales[tok_base] : 1.0f;
            const uint32_t vw = *reinterpret_cast<const uint32_t*>(static_cast<const uint8_t*>(v_pool) + base);
            vv = make_float4(
                e4m3fn_to_f32(static_cast<uint8_t>(vw & 0xFFu)) * vs,
                e4m3fn_to_f32(static_cast<uint8_t>((vw >> 8) & 0xFFu)) * vs,
                e4m3fn_to_f32(static_cast<uint8_t>((vw >> 16) & 0xFFu)) * vs,
                e4m3fn_to_f32(static_cast<uint8_t>((vw >> 24) & 0xFFu)) * vs);
        } else {
            const uint2 vw = *reinterpret_cast<const uint2*>(static_cast<const half_t*>(v_pool) + base);
            const hv2 h0 = __builtin_bit_cast(hv2, vw.x);
            const hv2 h1 = __builtin_bit_cast(hv2, vw.y);
            vv = make_float4(static_cast<float>(h0[0]), static_cast<float>(h0[1]),
                             static_cast<float>(h1[0]), static_cast<float>(h1[1]));
        }

#pragma unroll
        for (int g = 0; g < GQA; ++g) {
            o_acc[g].x = fmaf(p_w[g], vv.x, o_acc[g].x * al_w[g]);
            o_acc[g].y = fmaf(p_w[g], vv.y, o_acc[g].y * al_w[g]);
            o_acc[g].z = fmaf(p_w[g], vv.z, o_acc[g].z * al_w[g]);
            o_acc[g].w = fmaf(p_w[g], vv.w, o_acc[g].w * al_w[g]);
        }
    }

#pragma unroll
    for (int g = 0; g < GQA; ++g) {
        *reinterpret_cast<float4*>(&s_o[wave][g][d4]) = o_acc[g];
        if (lane == 0) {
            s_m[wave][g] = m_run[g];
            s_l[wave][g] = l_run[g];
        }
    }
    __syncthreads();

    // Merge the 8 waves per GQA head g (2 waves of 32 threads = 64 threads per head g -> 2 dims/thread!)
    const int g_id = tid >> 6;     // 0..3
    const int sub = tid & 63;      // 0..63
    if (g_id < GQA) {
        float gm = -1e30f;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (s_l[w][g_id] > 0.0f) gm = fmaxf(gm, s_m[w][g_id]);
        }
        float gl = 0.0f, o0 = 0.0f, o1 = 0.0f;
        if (gm > -1e25f) {
#pragma unroll
            for (int w = 0; w < 8; ++w) {
                if (s_l[w][g_id] > 0.0f) {
                    const float wt = __expf(s_m[w][g_id] - gm);
                    gl += s_l[w][g_id] * wt;
                    o0 += s_o[w][g_id][sub] * wt;
                    o1 += s_o[w][g_id][sub + 64] * wt;
                }
            }
        }
        float* dst = part_out + (((static_cast<size_t>(b) * n_kv_heads + kvh) * n_splits + sp) * GQA + g_id) * 130;
        if (sub == 0) {
            dst[0] = gm;
            dst[1] = gl;
        }
        dst[2 + sub] = o0;
        dst[2 + sub + 64] = o1;
    }
#else
    (void)Q; (void)r_clip_f16; (void)rel_proj_t_f16; (void)sink_logit; (void)slot_ids; (void)pos_arr;
    (void)page_table; (void)max_pages_per_slot; (void)k_pool; (void)v_pool; (void)k_scales; (void)v_scales;
    (void)part_out; (void)B; (void)n_q_heads; (void)n_kv_heads; (void)n_splits; (void)swa_window; (void)swa_ring; (void)max_rel;
#endif
}

// Zero-Barrier Zero-LDS 1-Wave-Per-Q-Head Short-Context Decode Attention (eff_keys <= 256, B <= 2):
// Grid: (n_q_heads = 24, B), Block: 32
template <bool FP8_KV, int GQA = 3, bool QUANT_AOUT = false>
__global__ void __launch_bounds__(32, 16) k_r9700_flash_gqa4_1wave_short(
    const float* __restrict__ Q,
    const float* __restrict__ gate_attn,
    const half_t* __restrict__ r_clip_f16,
    const half_t* __restrict__ rel_proj_t_f16,
    const float* __restrict__ sink_logit,
    const int32_t* __restrict__ slot_ids,
    const int32_t* __restrict__ pos_arr,
    const int32_t* __restrict__ page_table, int max_pages_per_slot,
    const void* __restrict__ k_pool, const void* __restrict__ v_pool,
    const float* __restrict__ k_scales, const float* __restrict__ v_scales,
    float* __restrict__ O_out,
    int8_t* __restrict__ X_q8,
    float* __restrict__ X_sc,
    float* __restrict__ X_pin,
    int B, int n_q_heads, int n_kv_heads, int swa_window, int swa_ring, int max_rel) {
#if INK_R9700_DEV
    const int qh = blockIdx.x;
    const int b = blockIdx.y;
    if (qh >= n_q_heads || b >= B) return;
    const int lane = threadIdx.x;
    const int d4 = lane * 4;
    const int kvh = qh / GQA;
    const int slot = slot_ids[b];
    const int qp = pos_arr[b];
    const int k_start = (swa_window > 0 && qp >= swa_window) ? (qp - swa_window + 1) : 0;

    const float scale = rsqrtf(128.0f);
    const size_t qbase = (static_cast<size_t>(b) * n_q_heads + qh) * 128 + d4;
    const float4 qv = *reinterpret_cast<const float4*>(Q + qbase);
    const float4 q_reg = make_float4(qv.x * scale, qv.y * scale, qv.z * scale, qv.w * scale);
    const float r_reg = (r_clip_f16 != nullptr && lane < 16)
        ? static_cast<float>(r_clip_f16[(static_cast<size_t>(b) * n_q_heads + qh) * 16 + lane])
        : 0.0f;

    float m_run = (sink_logit != nullptr) ? sink_logit[static_cast<size_t>(b) * n_q_heads + qh] : -1e30f;
    float l_run = (sink_logit != nullptr) ? 1.0f : 0.0f;
    float4 o_acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    const int elems = n_kv_heads * 128;
    const int kv_off = kvh * 128 + d4;
    const int32_t* pt_row = page_table + slot * max_pages_per_slot;

    for (int kp = k_start; kp <= qp; ++kp) {
        const int ring_p = (swa_window > 0) ? (kp % swa_ring) : kp;
        const int phys = pt_row[ring_p >> 6];
        const size_t tok_base = static_cast<size_t>(phys) * 64u + static_cast<size_t>(ring_p & 63);
        const size_t base = tok_base * elems + kv_off;

        float4 kv, vv;
        if constexpr (FP8_KV) {
            const float ks = k_scales ? k_scales[tok_base] : 1.0f;
            const float vs = v_scales ? v_scales[tok_base] : 1.0f;
            const uint32_t kw = *reinterpret_cast<const uint32_t*>(static_cast<const uint8_t*>(k_pool) + base);
            const uint32_t vw = *reinterpret_cast<const uint32_t*>(static_cast<const uint8_t*>(v_pool) + base);
            kv = make_float4(
                e4m3fn_to_f32(static_cast<uint8_t>(kw & 0xFFu)) * ks,
                e4m3fn_to_f32(static_cast<uint8_t>((kw >> 8) & 0xFFu)) * ks,
                e4m3fn_to_f32(static_cast<uint8_t>((kw >> 16) & 0xFFu)) * ks,
                e4m3fn_to_f32(static_cast<uint8_t>((kw >> 24) & 0xFFu)) * ks);
            vv = make_float4(
                e4m3fn_to_f32(static_cast<uint8_t>(vw & 0xFFu)) * vs,
                e4m3fn_to_f32(static_cast<uint8_t>((vw >> 8) & 0xFFu)) * vs,
                e4m3fn_to_f32(static_cast<uint8_t>((vw >> 16) & 0xFFu)) * vs,
                e4m3fn_to_f32(static_cast<uint8_t>((vw >> 24) & 0xFFu)) * vs);
        } else {
            const uint2 kw = *reinterpret_cast<const uint2*>(static_cast<const half_t*>(k_pool) + base);
            const uint2 vw = *reinterpret_cast<const uint2*>(static_cast<const half_t*>(v_pool) + base);
            const hv2 kh0 = __builtin_bit_cast(hv2, kw.x), kh1 = __builtin_bit_cast(hv2, kw.y);
            const hv2 vh0 = __builtin_bit_cast(hv2, vw.x), vh1 = __builtin_bit_cast(hv2, vw.y);
            kv = make_float4(static_cast<float>(kh0[0]), static_cast<float>(kh0[1]),
                             static_cast<float>(kh1[0]), static_cast<float>(kh1[1]));
            vv = make_float4(static_cast<float>(vh0[0]), static_cast<float>(vh0[1]),
                             static_cast<float>(vh1[0]), static_cast<float>(vh1[1]));
        }

        float dot = fmaf(q_reg.x, kv.x, fmaf(q_reg.y, kv.y, fmaf(q_reg.z, kv.z, q_reg.w * kv.w)));
        dot = wave32_sum(dot);
        const int dist = qp - kp;
        if (rel_proj_t_f16 != nullptr && dist >= 0 && dist < max_rel) {
            float rb = (lane < 16)
                ? (r_reg * static_cast<float>(rel_proj_t_f16[static_cast<size_t>(dist) * 16 + lane]))
                : 0.0f;
            rb += __shfl_xor(rb, 8, 32);
            rb += __shfl_xor(rb, 4, 32);
            rb += __shfl_xor(rb, 2, 32);
            rb += __shfl_xor(rb, 1, 32);
            dot += __shfl(rb, 0, 32);
        }
        const float nm = fmaxf(m_run, dot);
        const float al = (l_run > 0.0f) ? __expf(m_run - nm) : 0.0f;
        const float pv = __expf(dot - nm);
        l_run = fmaf(l_run, al, pv);
        m_run = nm;
        o_acc.x = fmaf(pv, vv.x, o_acc.x * al);
        o_acc.y = fmaf(pv, vv.y, o_acc.y * al);
        o_acc.z = fmaf(pv, vv.z, o_acc.z * al);
        o_acc.w = fmaf(pv, vv.w, o_acc.w * al);
    }

    const float inv_l = (l_run > 0.0f) ? (1.0f / l_run) : 0.0f;
    float4 val = make_float4(o_acc.x * inv_l, o_acc.y * inv_l, o_acc.z * inv_l, o_acc.w * inv_l);
    if (gate_attn != nullptr) {
        const float4 gv = *reinterpret_cast<const float4*>(gate_attn + qbase);
        val.x *= 1.0f / (1.0f + __expf(-gv.x));
        val.y *= 1.0f / (1.0f + __expf(-gv.y));
        val.z *= 1.0f / (1.0f + __expf(-gv.z));
        val.w *= 1.0f / (1.0f + __expf(-gv.w));
    }
    if (O_out != nullptr) *reinterpret_cast<float4*>(O_out + qbase) = val;
    if constexpr (QUANT_AOUT) {
        float am = fmaxf(fmaxf(fabsf(val.x), fabsf(val.y)), fmaxf(fabsf(val.z), fabsf(val.w)));
        am = fmaxf(am, __shfl_xor(am, 4, 32));
        am = fmaxf(am, __shfl_xor(am, 2, 32));
        am = fmaxf(am, __shfl_xor(am, 1, 32));
        const float sc = (am > 0.0f) ? (am * (1.0f / 127.0f)) : 0.0f;
        const float inv = (am > 0.0f) ? (127.0f / am) : 0.0f;
        auto q8b = [&](float v) -> uint32_t {
            int q = __float2int_rn(v * inv);
            q = q < -127 ? -127 : (q > 127 ? 127 : q);
            return static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q)));
        };
        *reinterpret_cast<uint32_t*>(X_q8 + qbase) = q8b(val.x) | (q8b(val.y) << 8) | (q8b(val.z) << 16) | (q8b(val.w) << 24);
        if ((lane & 7) == 0) {
            X_sc[(static_cast<size_t>(b) * n_q_heads + qh) * 4 + (lane >> 3)] = sc;
            if (qh == 0 && lane == 0) X_pin[b] = 0.0f;
        }
    }
#else
    (void)Q; (void)gate_attn; (void)r_clip_f16; (void)rel_proj_t_f16; (void)sink_logit;
    (void)slot_ids; (void)pos_arr; (void)page_table; (void)max_pages_per_slot;
    (void)k_pool; (void)v_pool; (void)k_scales; (void)v_scales;
    (void)O_out; (void)X_q8; (void)X_sc; (void)X_pin;
    (void)B; (void)n_q_heads; (void)n_kv_heads; (void)swa_window; (void)swa_ring; (void)max_rel;
#endif
}

// Zero-Spill LDS Shared-KV Split-KV Attention for C64 Batched Speculative Decode (bspec, L = 2..4):
//   1 Wave per (l, g) query head (~32 VGPRs, 0 spills!) + 8 KB LDS cooperative 8-token KV tile shared across all L*GQA heads!
// Grid: (n_kv_heads = 8, P, n_splits), Block: 32 * MAX_L * GQA (384 for GQA=3, 512 for GQA=4; 2 WGs/CU!)
template <bool FP8_KV, int GQA = 4, int MAX_L = 4>
__global__ void __launch_bounds__(32 * MAX_L * GQA, 2) k_r9700_flash_gqa4_bspec_lds_part(
    const float* __restrict__ Q,                // [P * L, n_q_heads, 128]
    const half_t* __restrict__ r_clip_f16,      // [P * L, n_q_heads, 16]
    const half_t* __restrict__ rel_proj_t_f16,  // [max_rel, 16]
    const float* __restrict__ sink_logit,       // [P * L, n_q_heads]
    const int32_t* __restrict__ slot_ids,       // [P * L]
    const int32_t* __restrict__ pos_arr,        // [P * L]
    const int32_t* __restrict__ page_table, int max_pages_per_slot,
    const void* __restrict__ k_pool, const void* __restrict__ v_pool,
    const float* __restrict__ k_scales, const float* __restrict__ v_scales,
    float* __restrict__ part_out,
    int P, int L, int n_q_heads, int n_kv_heads, int n_splits, int swa_window, int swa_ring, int max_rel) {
#if INK_R9700_DEV
    constexpr int BK = 8;
    const int kvh = blockIdx.x;
    const int p = blockIdx.y;
    const int sp = blockIdx.z;
    if (kvh >= n_kv_heads || p >= P || sp >= n_splits || L <= 0 || L > MAX_L) return;

    __shared__ alignas(16) float sK[BK][128];   // 4 KB
    __shared__ alignas(16) float sV[BK][128];   // 4 KB -> 8 KB total LDS!

    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int d4 = lane * 4;
    const int l = wave / GQA;
    const int g = wave - l * GQA;
    const int qh = kvh * GQA + g;

    const int row0 = p * L;
    const int slot = slot_ids[row0];
    const int qp_min = pos_arr[row0];
    const int qp_max = pos_arr[row0 + L - 1];
    const int k_min = (swa_window > 0 && qp_min >= swa_window) ? (qp_min - swa_window + 1) : 0;
    const int n_keys = qp_max - k_min + 1;
    const int chunk = (n_keys + n_splits - 1) / n_splits;
    const int k_start = k_min + sp * chunk;
    const int k_end = min(qp_max + 1, k_start + chunk);

    const bool active_q = (l < L);
    const int b = row0 + l;
    const int qp = active_q ? pos_arr[b] : 0;
    const float scale = rsqrtf(128.0f);

    float4 q_reg = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float r_reg = 0.0f;
    float m_run = -1e30f;
    float l_run = 0.0f;
    float4 o_acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (active_q) {
        const float4 qv = *reinterpret_cast<const float4*>(Q + (static_cast<size_t>(b) * n_q_heads + qh) * 128 + d4);
        q_reg = make_float4(qv.x * scale, qv.y * scale, qv.z * scale, qv.w * scale);
        if (r_clip_f16 != nullptr && lane < 16) {
            r_reg = static_cast<float>(r_clip_f16[(static_cast<size_t>(b) * n_q_heads + qh) * 16 + lane]);
        }
        if (sp == 0 && sink_logit != nullptr) {
            m_run = sink_logit[static_cast<size_t>(b) * n_q_heads + qh];
            l_run = 1.0f;
        }
    }

    const int elems = n_kv_heads * 128;
    const int kv_off = kvh * 128 + d4;
    const int32_t* pt_row = page_table + slot * max_pages_per_slot;

    for (int kb = k_start; kb < k_end; kb += BK) {
        const int valid_k = min(BK, k_end - kb);
        if (wave < valid_k) {
            const int kp = kb + wave;
            const int ring_p = (swa_window > 0) ? (kp % swa_ring) : kp;
            const int phys = pt_row[ring_p >> 6];
            const size_t tok_base = static_cast<size_t>(phys) * 64u + static_cast<size_t>(ring_p & 63);
            const size_t base = tok_base * elems + kv_off;
            float4 kv, vv;
            if constexpr (FP8_KV) {
                const float ks = k_scales ? k_scales[tok_base] : 1.0f;
                const uint32_t kw = *reinterpret_cast<const uint32_t*>(static_cast<const uint8_t*>(k_pool) + base);
                kv = make_float4(
                    e4m3fn_to_f32(static_cast<uint8_t>(kw & 0xFFu)) * ks,
                    e4m3fn_to_f32(static_cast<uint8_t>((kw >> 8) & 0xFFu)) * ks,
                    e4m3fn_to_f32(static_cast<uint8_t>((kw >> 16) & 0xFFu)) * ks,
                    e4m3fn_to_f32(static_cast<uint8_t>((kw >> 24) & 0xFFu)) * ks);
                const float vs = v_scales ? v_scales[tok_base] : 1.0f;
                const uint32_t vw = *reinterpret_cast<const uint32_t*>(static_cast<const uint8_t*>(v_pool) + base);
                vv = make_float4(
                    e4m3fn_to_f32(static_cast<uint8_t>(vw & 0xFFu)) * vs,
                    e4m3fn_to_f32(static_cast<uint8_t>((vw >> 8) & 0xFFu)) * vs,
                    e4m3fn_to_f32(static_cast<uint8_t>((vw >> 16) & 0xFFu)) * vs,
                    e4m3fn_to_f32(static_cast<uint8_t>((vw >> 24) & 0xFFu)) * vs);
            } else {
                const uint2 kw = *reinterpret_cast<const uint2*>(static_cast<const half_t*>(k_pool) + base);
                const hv2 kh0 = __builtin_bit_cast(hv2, kw.x), kh1 = __builtin_bit_cast(hv2, kw.y);
                kv = make_float4(static_cast<float>(kh0[0]), static_cast<float>(kh0[1]),
                                 static_cast<float>(kh1[0]), static_cast<float>(kh1[1]));
                const uint2 vw = *reinterpret_cast<const uint2*>(static_cast<const half_t*>(v_pool) + base);
                const hv2 vh0 = __builtin_bit_cast(hv2, vw.x), vh1 = __builtin_bit_cast(hv2, vw.y);
                vv = make_float4(static_cast<float>(vh0[0]), static_cast<float>(vh0[1]),
                                 static_cast<float>(vh1[0]), static_cast<float>(vh1[1]));
            }
            *reinterpret_cast<float4*>(&sK[wave][d4]) = kv;
            *reinterpret_cast<float4*>(&sV[wave][d4]) = vv;
        }
        __syncthreads();

        if (active_q) {
            for (int t = 0; t < valid_k; ++t) {
                const int dist = qp - (kb + t);
                if (dist < 0 || (swa_window > 0 && dist >= swa_window)) continue;
                const float4 kv = *reinterpret_cast<const float4*>(&sK[t][d4]);
                const float4 vv = *reinterpret_cast<const float4*>(&sV[t][d4]);
                float dot = fmaf(q_reg.x, kv.x, fmaf(q_reg.y, kv.y, fmaf(q_reg.z, kv.z, q_reg.w * kv.w)));
                dot = wave32_sum(dot);
                if (rel_proj_t_f16 != nullptr && dist < max_rel) {
                    float rb = (lane < 16)
                        ? (r_reg * static_cast<float>(rel_proj_t_f16[static_cast<size_t>(dist) * 16 + lane]))
                        : 0.0f;
                    rb += __shfl_xor(rb, 8, 32);
                    rb += __shfl_xor(rb, 4, 32);
                    rb += __shfl_xor(rb, 2, 32);
                    rb += __shfl_xor(rb, 1, 32);
                    rb = __shfl(rb, 0, 32);
                    dot += rb;
                }
                const float nm = fmaxf(m_run, dot);
                const float al = (l_run > 0.0f) ? __expf(m_run - nm) : 0.0f;
                const float pv = __expf(dot - nm);
                l_run = fmaf(l_run, al, pv);
                m_run = nm;
                o_acc.x = fmaf(pv, vv.x, o_acc.x * al);
                o_acc.y = fmaf(pv, vv.y, o_acc.y * al);
                o_acc.z = fmaf(pv, vv.z, o_acc.z * al);
                o_acc.w = fmaf(pv, vv.w, o_acc.w * al);
            }
        }
        __syncthreads();
    }

    if (active_q) {
        float* dst = part_out + (((static_cast<size_t>(b) * n_kv_heads + kvh) * n_splits + sp) * GQA + g) * 130;
        if (lane == 0) {
            dst[0] = (l_run > 0.0f) ? m_run : -1e30f;
            dst[1] = l_run;
        }
        dst[2 + d4 + 0] = o_acc.x;
        dst[2 + d4 + 1] = o_acc.y;
        dst[2 + d4 + 2] = o_acc.z;
        dst[2 + d4 + 3] = o_acc.w;
    }
#else
    (void)Q; (void)r_clip_f16; (void)rel_proj_t_f16; (void)sink_logit; (void)slot_ids; (void)pos_arr;
    (void)page_table; (void)max_pages_per_slot; (void)k_pool; (void)v_pool; (void)k_scales; (void)v_scales;
    (void)part_out; (void)P; (void)L; (void)n_q_heads; (void)n_kv_heads; (void)n_splits; (void)swa_window; (void)swa_ring; (void)max_rel;
#endif
}

// Single-Launch Zero-Partials LDS Shared-KV Attention for C64 bspec (eff_keys <= 512 -> 512 CTAs across 64 CUs!):
//   Deletes splitkv_reduce + d_gqa_part + FP32 aout DRAM traffic via register QUANT_AOUT!
// Grid: (n_kv_heads = 8, P), Block: 32 * MAX_L * GQA
template <bool FP8_KV, int GQA = 4, int MAX_L = 4, bool QUANT_AOUT = false>
__global__ void __launch_bounds__(32 * MAX_L * GQA, 2) k_r9700_flash_gqa4_bspec_lds_1split(
    const float* __restrict__ Q,
    const float* __restrict__ gate_attn,
    const half_t* __restrict__ r_clip_f16,
    const half_t* __restrict__ rel_proj_t_f16,
    const float* __restrict__ sink_logit,
    const int32_t* __restrict__ slot_ids,
    const int32_t* __restrict__ pos_arr,
    const int32_t* __restrict__ page_table, int max_pages_per_slot,
    const void* __restrict__ k_pool, const void* __restrict__ v_pool,
    const float* __restrict__ k_scales, const float* __restrict__ v_scales,
    float* __restrict__ O_out,
    int8_t* __restrict__ X_q8,
    float* __restrict__ X_sc,
    float* __restrict__ X_pin,
    int P, int L, int n_q_heads, int n_kv_heads, int swa_window, int swa_ring, int max_rel) {
#if INK_R9700_DEV
    constexpr int BK = 16;
    const int kvh = blockIdx.x;
    const int p = blockIdx.y;
    if (kvh >= n_kv_heads || p >= P || L <= 0 || L > MAX_L) return;

    __shared__ alignas(16) half_t sK[BK][128];   // 4 KB
    __shared__ alignas(16) half_t sV[BK][128];   // 4 KB -> 8 KB total LDS!

    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int d4 = lane * 4;
    const int l = wave / GQA;
    const int g = wave - l * GQA;
    const int qh = kvh * GQA + g;

    const int row0 = p * L;
    const int slot = slot_ids[row0];
    const int qp_min = pos_arr[row0];
    const int qp_max = pos_arr[row0 + L - 1];
    const int k_start = (swa_window > 0 && qp_min >= swa_window) ? (qp_min - swa_window + 1) : 0;
    const int k_end = qp_max + 1;

    const bool active_q = (l < L);
    const int b = row0 + l;
    const int qp = active_q ? pos_arr[b] : 0;
    const float scale = rsqrtf(128.0f);

    float4 q_reg = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float r_reg = 0.0f;
    float m_run = -1e30f;
    float l_run = 0.0f;
    float4 o_acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (active_q) {
        const float4 qv = *reinterpret_cast<const float4*>(Q + (static_cast<size_t>(b) * n_q_heads + qh) * 128 + d4);
        q_reg = make_float4(qv.x * scale, qv.y * scale, qv.z * scale, qv.w * scale);
        if (r_clip_f16 != nullptr && lane < 16) {
            r_reg = static_cast<float>(r_clip_f16[(static_cast<size_t>(b) * n_q_heads + qh) * 16 + lane]);
        }
        if (sink_logit != nullptr) {
            m_run = sink_logit[static_cast<size_t>(b) * n_q_heads + qh];
            l_run = 1.0f;
        }
    }

    const int elems = n_kv_heads * 128;
    const int kv_off = kvh * 128 + d4;
    const int32_t* pt_row = page_table + slot * max_pages_per_slot;
    constexpr int N_WAVES = MAX_L * GQA;

    for (int kb = k_start; kb < k_end; kb += BK) {
        const int valid_k = min(BK, k_end - kb);
        for (int w = wave; w < valid_k; w += N_WAVES) {
            const int kp = kb + w;
            const int ring_p = (swa_window > 0) ? (kp % swa_ring) : kp;
            const int phys = pt_row[ring_p >> 6];
            const size_t tok_base = static_cast<size_t>(phys) * 64u + static_cast<size_t>(ring_p & 63);
            const size_t base = tok_base * elems + kv_off;
            if constexpr (FP8_KV) {
                const float ks = k_scales ? k_scales[tok_base] : 1.0f;
                const float vs = v_scales ? v_scales[tok_base] : 1.0f;
                const uint32_t kw = *reinterpret_cast<const uint32_t*>(static_cast<const uint8_t*>(k_pool) + base);
                const uint32_t vw = *reinterpret_cast<const uint32_t*>(static_cast<const uint8_t*>(v_pool) + base);
                sK[w][d4 + 0] = static_cast<half_t>(e4m3fn_to_f32(static_cast<uint8_t>(kw & 0xFFu)) * ks);
                sK[w][d4 + 1] = static_cast<half_t>(e4m3fn_to_f32(static_cast<uint8_t>((kw >> 8) & 0xFFu)) * ks);
                sK[w][d4 + 2] = static_cast<half_t>(e4m3fn_to_f32(static_cast<uint8_t>((kw >> 16) & 0xFFu)) * ks);
                sK[w][d4 + 3] = static_cast<half_t>(e4m3fn_to_f32(static_cast<uint8_t>((kw >> 24) & 0xFFu)) * ks);
                sV[w][d4 + 0] = static_cast<half_t>(e4m3fn_to_f32(static_cast<uint8_t>(vw & 0xFFu)) * vs);
                sV[w][d4 + 1] = static_cast<half_t>(e4m3fn_to_f32(static_cast<uint8_t>((vw >> 8) & 0xFFu)) * vs);
                sV[w][d4 + 2] = static_cast<half_t>(e4m3fn_to_f32(static_cast<uint8_t>((vw >> 16) & 0xFFu)) * vs);
                sV[w][d4 + 3] = static_cast<half_t>(e4m3fn_to_f32(static_cast<uint8_t>((vw >> 24) & 0xFFu)) * vs);
            } else {
                *reinterpret_cast<uint2*>(&sK[w][d4]) = *reinterpret_cast<const uint2*>(static_cast<const half_t*>(k_pool) + base);
                *reinterpret_cast<uint2*>(&sV[w][d4]) = *reinterpret_cast<const uint2*>(static_cast<const half_t*>(v_pool) + base);
            }
        }
        __syncthreads();

        if (active_q) {
            for (int t = 0; t < valid_k; ++t) {
                const int dist = qp - (kb + t);
                if (dist < 0 || (swa_window > 0 && dist >= swa_window)) continue;
                const uint2 kw = *reinterpret_cast<const uint2*>(&sK[t][d4]);
                const uint2 vw = *reinterpret_cast<const uint2*>(&sV[t][d4]);
                const hv2 kh0 = __builtin_bit_cast(hv2, kw.x), kh1 = __builtin_bit_cast(hv2, kw.y);
                const hv2 vh0 = __builtin_bit_cast(hv2, vw.x), vh1 = __builtin_bit_cast(hv2, vw.y);
                const float4 kv = make_float4(static_cast<float>(kh0[0]), static_cast<float>(kh0[1]),
                                              static_cast<float>(kh1[0]), static_cast<float>(kh1[1]));
                const float4 vv = make_float4(static_cast<float>(vh0[0]), static_cast<float>(vh0[1]),
                                              static_cast<float>(vh1[0]), static_cast<float>(vh1[1]));
                float dot = fmaf(q_reg.x, kv.x, fmaf(q_reg.y, kv.y, fmaf(q_reg.z, kv.z, q_reg.w * kv.w)));
                dot = wave32_sum(dot);
                if (rel_proj_t_f16 != nullptr && dist < max_rel) {
                    float rb = (lane < 16)
                        ? (r_reg * static_cast<float>(rel_proj_t_f16[static_cast<size_t>(dist) * 16 + lane]))
                        : 0.0f;
                    rb += __shfl_xor(rb, 8, 32);
                    rb += __shfl_xor(rb, 4, 32);
                    rb += __shfl_xor(rb, 2, 32);
                    rb += __shfl_xor(rb, 1, 32);
                    dot += __shfl(rb, 0, 32);
                }
                const float nm = fmaxf(m_run, dot);
                const float al = (l_run > 0.0f) ? __expf(m_run - nm) : 0.0f;
                const float pv = __expf(dot - nm);
                l_run = fmaf(l_run, al, pv);
                m_run = nm;
                o_acc.x = fmaf(pv, vv.x, o_acc.x * al);
                o_acc.y = fmaf(pv, vv.y, o_acc.y * al);
                o_acc.z = fmaf(pv, vv.z, o_acc.z * al);
                o_acc.w = fmaf(pv, vv.w, o_acc.w * al);
            }
        }
        __syncthreads();
    }

    if (active_q) {
        const float inv_l = (l_run > 0.0f) ? (1.0f / l_run) : 0.0f;
        const size_t idx = (static_cast<size_t>(b) * n_q_heads + qh) * 128 + d4;
        float4 val = make_float4(o_acc.x * inv_l, o_acc.y * inv_l, o_acc.z * inv_l, o_acc.w * inv_l);
        if (gate_attn != nullptr) {
            const float4 gv = *reinterpret_cast<const float4*>(gate_attn + idx);
            val.x *= 1.0f / (1.0f + __expf(-gv.x));
            val.y *= 1.0f / (1.0f + __expf(-gv.y));
            val.z *= 1.0f / (1.0f + __expf(-gv.z));
            val.w *= 1.0f / (1.0f + __expf(-gv.w));
        }
        if (O_out != nullptr) *reinterpret_cast<float4*>(O_out + idx) = val;
        if constexpr (QUANT_AOUT) {
            float am = fmaxf(fmaxf(fabsf(val.x), fabsf(val.y)), fmaxf(fabsf(val.z), fabsf(val.w)));
            am = fmaxf(am, __shfl_xor(am, 4, 32));
            am = fmaxf(am, __shfl_xor(am, 2, 32));
            am = fmaxf(am, __shfl_xor(am, 1, 32));
            const float sc = (am > 0.0f) ? (am * (1.0f / 127.0f)) : 0.0f;
            const float inv = (am > 0.0f) ? (127.0f / am) : 0.0f;
            auto q8b = [&](float v) -> uint32_t {
                int q = __float2int_rn(v * inv);
                q = q < -127 ? -127 : (q > 127 ? 127 : q);
                return static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q)));
            };
            *reinterpret_cast<uint32_t*>(X_q8 + idx) = q8b(val.x) | (q8b(val.y) << 8) | (q8b(val.z) << 16) | (q8b(val.w) << 24);
            if ((lane & 7) == 0) {
                X_sc[(static_cast<size_t>(b) * n_q_heads + qh) * 4 + (lane >> 3)] = sc;
                if (kvh == 0 && g == 0 && lane == 0) X_pin[b] = 0.0f;
            }
        }
    }
#else
    (void)Q; (void)gate_attn; (void)r_clip_f16; (void)rel_proj_t_f16; (void)sink_logit;
    (void)slot_ids; (void)pos_arr; (void)page_table; (void)max_pages_per_slot;
    (void)k_pool; (void)v_pool; (void)k_scales; (void)v_scales;
    (void)O_out; (void)X_q8; (void)X_sc; (void)X_pin;
    (void)P; (void)L; (void)n_q_heads; (void)n_kv_heads; (void)swa_window; (void)swa_ring; (void)max_rel;
#endif
}

// Zero-Loop-Barrier Register-Shared-KV C64 bspec 1-Split Attention (0 loop __syncthreads(), 100% 32-wave/WGP MLP!):
// Grid: (n_kv_heads = 8, P), Block: 256
template <bool FP8_KV, int GQA = 3, int MAX_L = 3, bool QUANT_AOUT = false>
__global__ void __launch_bounds__(256, (MAX_L * GQA <= 9) ? 2 : 1) k_r9700_flash_gqa4_bspec_1split_fast(
    const float* __restrict__ Q,
    const float* __restrict__ gate_attn,
    const half_t* __restrict__ r_clip_f16,
    const half_t* __restrict__ rel_proj_t_f16,
    const float* __restrict__ sink_logit,
    const int32_t* __restrict__ slot_ids,
    const int32_t* __restrict__ pos_arr,
    const int32_t* __restrict__ page_table, int max_pages_per_slot,
    const void* __restrict__ k_pool, const void* __restrict__ v_pool,
    const float* __restrict__ k_scales, const float* __restrict__ v_scales,
    float* __restrict__ O_out,
    int8_t* __restrict__ X_q8,
    float* __restrict__ X_sc,
    float* __restrict__ X_pin,
    int P, int L, int n_q_heads, int n_kv_heads, int swa_window, int swa_ring, int max_rel) {
#if INK_R9700_DEV
    const int kvh = blockIdx.x;
    const int p = blockIdx.y;
    if (kvh >= n_kv_heads || p >= P || L <= 0 || L > MAX_L) return;

    union SharedBuf {
        struct {
            float q[MAX_L][GQA][128];
            float r[MAX_L][GQA][16];
        } in;
        float o[8][GQA][128];
    };
    __shared__ SharedBuf u;
    __shared__ float s_m[8][GQA];
    __shared__ float s_l[8][GQA];

    const int tid = threadIdx.x;
    const int wave = tid >> 5;   // 0..7
    const int lane = tid & 31;
    const int d4 = lane * 4;
    const int row0 = p * L;
    const int slot = slot_ids[row0];
    const float scale = rsqrtf(128.0f);

    for (int idx = tid; idx < L * GQA * 32; idx += 256) {
        const int lg = idx >> 5;
        const int ln = idx & 31;
        const int l = lg / GQA;
        const int g = lg - l * GQA;
        const int qh = kvh * GQA + g;
        const int b = row0 + l;
        const float4 qv = *reinterpret_cast<const float4*>(Q + (static_cast<size_t>(b) * n_q_heads + qh) * 128 + ln * 4);
        *reinterpret_cast<float4*>(&u.in.q[l][g][ln * 4]) = make_float4(qv.x * scale, qv.y * scale, qv.z * scale, qv.w * scale);
        if (ln < 16) {
            u.in.r[l][g][ln] = (r_clip_f16 != nullptr)
                ? static_cast<float>(r_clip_f16[(static_cast<size_t>(b) * n_q_heads + qh) * 16 + ln])
                : 0.0f;
        }
    }
    __syncthreads();

    int qp_l[MAX_L];
    float m_run[MAX_L][GQA], l_run[MAX_L][GQA];
    float4 o_acc[MAX_L][GQA];
#pragma unroll
    for (int l = 0; l < MAX_L; ++l) {
        qp_l[l] = (l < L) ? pos_arr[row0 + l] : 0;
#pragma unroll
        for (int g = 0; g < GQA; ++g) {
            if (l < L && wave == 0 && sink_logit != nullptr) {
                m_run[l][g] = sink_logit[static_cast<size_t>(row0 + l) * n_q_heads + kvh * GQA + g];
                l_run[l][g] = 1.0f;
            } else {
                m_run[l][g] = -1e30f;
                l_run[l][g] = 0.0f;
            }
            o_acc[l][g] = make_float4(0, 0, 0, 0);
        }
    }

    const int qp_min = qp_l[0];
    const int qp_max = pos_arr[row0 + L - 1];
    const int k_start = (swa_window > 0 && qp_min >= swa_window) ? (qp_min - swa_window + 1) : 0;
    const int k_end = qp_max + 1;
    const int elems = n_kv_heads * 128;
    const int kv_off = kvh * 128 + d4;
    const int32_t* pt_row = page_table + slot * max_pages_per_slot;

    for (int kp = k_start + wave; kp < k_end; kp += 8) {
        const int ring_p = (swa_window > 0) ? (kp % swa_ring) : kp;
        const int phys = pt_row[ring_p >> 6];
        const size_t tok_base = static_cast<size_t>(phys) * 64u + static_cast<size_t>(ring_p & 63);
        const size_t base = tok_base * elems + kv_off;
        float4 kv, vv;
        if constexpr (FP8_KV) {
            const float ks = k_scales ? k_scales[tok_base] : 1.0f;
            const float vs = v_scales ? v_scales[tok_base] : 1.0f;
            const uint32_t kw = *reinterpret_cast<const uint32_t*>(static_cast<const uint8_t*>(k_pool) + base);
            const uint32_t vw = *reinterpret_cast<const uint32_t*>(static_cast<const uint8_t*>(v_pool) + base);
            kv = make_float4(e4m3fn_to_f32(static_cast<uint8_t>(kw & 0xFFu)) * ks,
                             e4m3fn_to_f32(static_cast<uint8_t>((kw >> 8) & 0xFFu)) * ks,
                             e4m3fn_to_f32(static_cast<uint8_t>((kw >> 16) & 0xFFu)) * ks,
                             e4m3fn_to_f32(static_cast<uint8_t>((kw >> 24) & 0xFFu)) * ks);
            vv = make_float4(e4m3fn_to_f32(static_cast<uint8_t>(vw & 0xFFu)) * vs,
                             e4m3fn_to_f32(static_cast<uint8_t>((vw >> 8) & 0xFFu)) * vs,
                             e4m3fn_to_f32(static_cast<uint8_t>((vw >> 16) & 0xFFu)) * vs,
                             e4m3fn_to_f32(static_cast<uint8_t>((vw >> 24) & 0xFFu)) * vs);
        } else {
            const uint2 kw = *reinterpret_cast<const uint2*>(static_cast<const half_t*>(k_pool) + base);
            const uint2 vw = *reinterpret_cast<const uint2*>(static_cast<const half_t*>(v_pool) + base);
            const hv2 kh0 = __builtin_bit_cast(hv2, kw.x), kh1 = __builtin_bit_cast(hv2, kw.y);
            const hv2 vh0 = __builtin_bit_cast(hv2, vw.x), vh1 = __builtin_bit_cast(hv2, vw.y);
            kv = make_float4(static_cast<float>(kh0[0]), static_cast<float>(kh0[1]),
                             static_cast<float>(kh1[0]), static_cast<float>(kh1[1]));
            vv = make_float4(static_cast<float>(vh0[0]), static_cast<float>(vh0[1]),
                             static_cast<float>(vh1[0]), static_cast<float>(vh1[1]));
        }

#pragma unroll
        for (int l = 0; l < MAX_L; ++l) {
            if (l < L) {
                const int dist = qp_l[l] - kp;
                if (dist >= 0 && (swa_window <= 0 || dist < swa_window)) {
                    const float rp = (rel_proj_t_f16 != nullptr && dist < max_rel && lane < 16)
                        ? static_cast<float>(rel_proj_t_f16[static_cast<size_t>(dist) * 16 + lane])
                        : 0.0f;
#pragma unroll
                    for (int g = 0; g < GQA; ++g) {
                        const float4 qv = *reinterpret_cast<const float4*>(&u.in.q[l][g][d4]);
                        float dot = fmaf(qv.x, kv.x, fmaf(qv.y, kv.y, fmaf(qv.z, kv.z, qv.w * kv.w)));
                        dot = wave32_sum(dot);
                        if (rel_proj_t_f16 != nullptr && dist < max_rel) {
                            float rb = (lane < 16) ? (u.in.r[l][g][lane] * rp) : 0.0f;
                            rb += __shfl_xor(rb, 8, 32); rb += __shfl_xor(rb, 4, 32);
                            rb += __shfl_xor(rb, 2, 32); rb += __shfl_xor(rb, 1, 32);
                            dot += __shfl(rb, 0, 32);
                        }
                        const float nm = fmaxf(m_run[l][g], dot);
                        const float al = (l_run[l][g] > 0.0f) ? __expf(m_run[l][g] - nm) : 0.0f;
                        const float pv = __expf(dot - nm);
                        l_run[l][g] = fmaf(l_run[l][g], al, pv);
                        m_run[l][g] = nm;
                        o_acc[l][g].x = fmaf(pv, vv.x, o_acc[l][g].x * al);
                        o_acc[l][g].y = fmaf(pv, vv.y, o_acc[l][g].y * al);
                        o_acc[l][g].z = fmaf(pv, vv.z, o_acc[l][g].z * al);
                        o_acc[l][g].w = fmaf(pv, vv.w, o_acc[l][g].w * al);
                    }
                }
            }
        }
    }
    __syncthreads();

    for (int l = 0; l < L; ++l) {
        const int b = row0 + l;
#pragma unroll
        for (int g = 0; g < GQA; ++g) {
            *reinterpret_cast<float4*>(&u.o[wave][g][d4]) = o_acc[l][g];
            if (lane == 0) { s_m[wave][g] = m_run[l][g]; s_l[wave][g] = l_run[l][g]; }
        }
        __syncthreads();
        for (int grp = wave; grp < 4 * GQA; grp += 8) {
            const int g = grp >> 2;
            const int sub32 = grp & 3;
            const int d = (sub32 << 5) + lane;
            float gm = -1e30f;
#pragma unroll
            for (int w = 0; w < 8; ++w) if (s_l[w][g] > 0.0f) gm = fmaxf(gm, s_m[w][g]);
            float gl = 0.0f, go = 0.0f;
            if (gm > -1e25f) {
#pragma unroll
                for (int w = 0; w < 8; ++w) {
                    if (s_l[w][g] > 0.0f) {
                        const float wt = __expf(s_m[w][g] - gm);
                        gl += s_l[w][g] * wt;
                        go += u.o[w][g][d] * wt;
                    }
                }
            }
            float val = (gl > 0.0f) ? (go / gl) : 0.0f;
            const int qh = kvh * GQA + g;
            const size_t idx = (static_cast<size_t>(b) * n_q_heads + qh) * 128 + d;
            if (gate_attn != nullptr) val *= 1.0f / (1.0f + __expf(-gate_attn[idx]));
            if (O_out != nullptr) O_out[idx] = val;
            if constexpr (QUANT_AOUT) {
                const float am = wave32_max(fabsf(val));
                const float sc = (am > 0.0f) ? (am * (1.0f / 127.0f)) : 0.0f;
                const float inv = (am > 0.0f) ? (127.0f / am) : 0.0f;
                int q = __float2int_rn(val * inv);
                q = q < -127 ? -127 : (q > 127 ? 127 : q);
                X_q8[idx] = static_cast<int8_t>(q);
                if (lane == 0) {
                    X_sc[(static_cast<size_t>(b) * n_q_heads + qh) * 4 + sub32] = sc;
                    if (kvh == 0 && grp == 0) X_pin[b] = 0.0f;
                }
            }
        }
        if (l + 1 < L) __syncthreads();
    }
#else
    (void)Q; (void)gate_attn; (void)r_clip_f16; (void)rel_proj_t_f16; (void)sink_logit;
    (void)slot_ids; (void)pos_arr; (void)page_table; (void)max_pages_per_slot;
    (void)k_pool; (void)v_pool; (void)k_scales; (void)v_scales;
    (void)O_out; (void)X_q8; (void)X_sc; (void)X_pin;
    (void)P; (void)L; (void)n_q_heads; (void)n_kv_heads; (void)swa_window; (void)swa_ring; (void)max_rel;
#endif
}

// Zero-Loop-Barrier Register-Shared-KV C64 bspec Split-KV Partials:
// Grid: (n_kv_heads = 8, P, n_splits), Block: 256
template <bool FP8_KV, int GQA = 3, int MAX_L = 3>
__global__ void __launch_bounds__(256, (MAX_L * GQA <= 9) ? 2 : 1) k_r9700_flash_gqa4_bspec_part_fast(
    const float* __restrict__ Q,
    const half_t* __restrict__ r_clip_f16,
    const half_t* __restrict__ rel_proj_t_f16,
    const float* __restrict__ sink_logit,
    const int32_t* __restrict__ slot_ids,
    const int32_t* __restrict__ pos_arr,
    const int32_t* __restrict__ page_table, int max_pages_per_slot,
    const void* __restrict__ k_pool, const void* __restrict__ v_pool,
    const float* __restrict__ k_scales, const float* __restrict__ v_scales,
    float* __restrict__ part_out,
    int P, int L, int n_q_heads, int n_kv_heads, int n_splits, int swa_window, int swa_ring, int max_rel) {
#if INK_R9700_DEV
    const int kvh = blockIdx.x;
    const int p = blockIdx.y;
    const int sp = blockIdx.z;
    if (kvh >= n_kv_heads || p >= P || sp >= n_splits || L <= 0 || L > MAX_L) return;

    union SharedBuf {
        struct {
            float q[MAX_L][GQA][128];
            float r[MAX_L][GQA][16];
        } in;
        float o[8][GQA][128];
    };
    __shared__ SharedBuf u;
    __shared__ float s_m[8][GQA];
    __shared__ float s_l[8][GQA];

    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int d4 = lane * 4;
    const int row0 = p * L;
    const int slot = slot_ids[row0];
    const float scale = rsqrtf(128.0f);

    for (int idx = tid; idx < L * GQA * 32; idx += 256) {
        const int lg = idx >> 5;
        const int ln = idx & 31;
        const int l = lg / GQA;
        const int g = lg - l * GQA;
        const int qh = kvh * GQA + g;
        const int b = row0 + l;
        const float4 qv = *reinterpret_cast<const float4*>(Q + (static_cast<size_t>(b) * n_q_heads + qh) * 128 + ln * 4);
        *reinterpret_cast<float4*>(&u.in.q[l][g][ln * 4]) = make_float4(qv.x * scale, qv.y * scale, qv.z * scale, qv.w * scale);
        if (ln < 16) {
            u.in.r[l][g][ln] = (r_clip_f16 != nullptr)
                ? static_cast<float>(r_clip_f16[(static_cast<size_t>(b) * n_q_heads + qh) * 16 + ln])
                : 0.0f;
        }
    }
    __syncthreads();

    int qp_l[MAX_L];
    float m_run[MAX_L][GQA], l_run[MAX_L][GQA];
    float4 o_acc[MAX_L][GQA];
#pragma unroll
    for (int l = 0; l < MAX_L; ++l) {
        qp_l[l] = (l < L) ? pos_arr[row0 + l] : 0;
#pragma unroll
        for (int g = 0; g < GQA; ++g) {
            if (l < L && sp == 0 && wave == 0 && sink_logit != nullptr) {
                m_run[l][g] = sink_logit[static_cast<size_t>(row0 + l) * n_q_heads + kvh * GQA + g];
                l_run[l][g] = 1.0f;
            } else {
                m_run[l][g] = -1e30f;
                l_run[l][g] = 0.0f;
            }
            o_acc[l][g] = make_float4(0, 0, 0, 0);
        }
    }

    const int qp_min = qp_l[0];
    const int qp_max = pos_arr[row0 + L - 1];
    const int k_min = (swa_window > 0 && qp_min >= swa_window) ? (qp_min - swa_window + 1) : 0;
    const int n_keys = qp_max - k_min + 1;
    const int chunk = (n_keys + n_splits - 1) / n_splits;
    const int k_start = k_min + sp * chunk;
    const int k_end = min(qp_max + 1, k_start + chunk);
    const int elems = n_kv_heads * 128;
    const int kv_off = kvh * 128 + d4;
    const int32_t* pt_row = page_table + slot * max_pages_per_slot;

    for (int kp = k_start + wave; kp < k_end; kp += 8) {
        const int ring_p = (swa_window > 0) ? (kp % swa_ring) : kp;
        const int phys = pt_row[ring_p >> 6];
        const size_t tok_base = static_cast<size_t>(phys) * 64u + static_cast<size_t>(ring_p & 63);
        const size_t base = tok_base * elems + kv_off;
        float4 kv, vv;
        if constexpr (FP8_KV) {
            const float ks = k_scales ? k_scales[tok_base] : 1.0f;
            const float vs = v_scales ? v_scales[tok_base] : 1.0f;
            const uint32_t kw = *reinterpret_cast<const uint32_t*>(static_cast<const uint8_t*>(k_pool) + base);
            const uint32_t vw = *reinterpret_cast<const uint32_t*>(static_cast<const uint8_t*>(v_pool) + base);
            kv = make_float4(e4m3fn_to_f32(static_cast<uint8_t>(kw & 0xFFu)) * ks,
                             e4m3fn_to_f32(static_cast<uint8_t>((kw >> 8) & 0xFFu)) * ks,
                             e4m3fn_to_f32(static_cast<uint8_t>((kw >> 16) & 0xFFu)) * ks,
                             e4m3fn_to_f32(static_cast<uint8_t>((kw >> 24) & 0xFFu)) * ks);
            vv = make_float4(e4m3fn_to_f32(static_cast<uint8_t>(vw & 0xFFu)) * vs,
                             e4m3fn_to_f32(static_cast<uint8_t>((vw >> 8) & 0xFFu)) * vs,
                             e4m3fn_to_f32(static_cast<uint8_t>((vw >> 16) & 0xFFu)) * vs,
                             e4m3fn_to_f32(static_cast<uint8_t>((vw >> 24) & 0xFFu)) * vs);
        } else {
            const uint2 kw = *reinterpret_cast<const uint2*>(static_cast<const half_t*>(k_pool) + base);
            const uint2 vw = *reinterpret_cast<const uint2*>(static_cast<const half_t*>(v_pool) + base);
            const hv2 kh0 = __builtin_bit_cast(hv2, kw.x), kh1 = __builtin_bit_cast(hv2, kw.y);
            const hv2 vh0 = __builtin_bit_cast(hv2, vw.x), vh1 = __builtin_bit_cast(hv2, vw.y);
            kv = make_float4(static_cast<float>(kh0[0]), static_cast<float>(kh0[1]),
                             static_cast<float>(kh1[0]), static_cast<float>(kh1[1]));
            vv = make_float4(static_cast<float>(vh0[0]), static_cast<float>(vh0[1]),
                             static_cast<float>(vh1[0]), static_cast<float>(vh1[1]));
        }

#pragma unroll
        for (int l = 0; l < MAX_L; ++l) {
            if (l < L) {
                const int dist = qp_l[l] - kp;
                if (dist >= 0 && (swa_window <= 0 || dist < swa_window)) {
                    const float rp = (rel_proj_t_f16 != nullptr && dist < max_rel && lane < 16)
                        ? static_cast<float>(rel_proj_t_f16[static_cast<size_t>(dist) * 16 + lane])
                        : 0.0f;
#pragma unroll
                    for (int g = 0; g < GQA; ++g) {
                        const float4 qv = *reinterpret_cast<const float4*>(&u.in.q[l][g][d4]);
                        float dot = fmaf(qv.x, kv.x, fmaf(qv.y, kv.y, fmaf(qv.z, kv.z, qv.w * kv.w)));
                        dot = wave32_sum(dot);
                        if (rel_proj_t_f16 != nullptr && dist < max_rel) {
                            float rb = (lane < 16) ? (u.in.r[l][g][lane] * rp) : 0.0f;
                            rb += __shfl_xor(rb, 8, 32); rb += __shfl_xor(rb, 4, 32);
                            rb += __shfl_xor(rb, 2, 32); rb += __shfl_xor(rb, 1, 32);
                            dot += __shfl(rb, 0, 32);
                        }
                        const float nm = fmaxf(m_run[l][g], dot);
                        const float al = (l_run[l][g] > 0.0f) ? __expf(m_run[l][g] - nm) : 0.0f;
                        const float pv = __expf(dot - nm);
                        l_run[l][g] = fmaf(l_run[l][g], al, pv);
                        m_run[l][g] = nm;
                        o_acc[l][g].x = fmaf(pv, vv.x, o_acc[l][g].x * al);
                        o_acc[l][g].y = fmaf(pv, vv.y, o_acc[l][g].y * al);
                        o_acc[l][g].z = fmaf(pv, vv.z, o_acc[l][g].z * al);
                        o_acc[l][g].w = fmaf(pv, vv.w, o_acc[l][g].w * al);
                    }
                }
            }
        }
    }
    __syncthreads();

    const int g_id = tid >> 6;
    const int sub = tid & 63;
    for (int l = 0; l < L; ++l) {
        const int b = row0 + l;
#pragma unroll
        for (int g = 0; g < GQA; ++g) {
            *reinterpret_cast<float4*>(&u.o[wave][g][d4]) = o_acc[l][g];
            if (lane == 0) { s_m[wave][g] = m_run[l][g]; s_l[wave][g] = l_run[l][g]; }
        }
        __syncthreads();
        if (g_id < GQA) {
            float gm = -1e30f;
#pragma unroll
            for (int w = 0; w < 8; ++w) if (s_l[w][g_id] > 0.0f) gm = fmaxf(gm, s_m[w][g_id]);
            float gl = 0.0f, o0 = 0.0f, o1 = 0.0f;
            if (gm > -1e25f) {
#pragma unroll
                for (int w = 0; w < 8; ++w) {
                    if (s_l[w][g_id] > 0.0f) {
                        const float wt = __expf(s_m[w][g_id] - gm);
                        gl += s_l[w][g_id] * wt;
                        o0 += u.o[w][g_id][sub] * wt;
                        o1 += u.o[w][g_id][sub + 64] * wt;
                    }
                }
            }
            float* dst = part_out + (((static_cast<size_t>(b) * n_kv_heads + kvh) * n_splits + sp) * GQA + g_id) * 130;
            if (sub == 0) { dst[0] = gm; dst[1] = gl; }
            dst[2 + sub] = o0;
            dst[2 + sub + 64] = o1;
        }
        if (l + 1 < L) __syncthreads();
    }
#else
    (void)Q; (void)r_clip_f16; (void)rel_proj_t_f16; (void)sink_logit; (void)slot_ids; (void)pos_arr;
    (void)page_table; (void)max_pages_per_slot; (void)k_pool; (void)v_pool; (void)k_scales; (void)v_scales;
    (void)part_out; (void)P; (void)L; (void)n_q_heads; (void)n_kv_heads; (void)n_splits; (void)swa_window; (void)swa_ring; (void)max_rel;
#endif
}

// Single-Launch Super-Fused K/V ShortConv + Q/R/K/V Norm+Clip + FP16 KV Pool Store + 1-Split GQA FlashAttn + QUANT_AOUT (-48 launches & Q/R/KV round-trips/step!):
// Grid: (n_kv_heads = 8, B), Block: 256 (requires head_dim == 128, d_rel <= 16, distinct slots, FP16 KV)
template <int GQA = 3, bool QUANT_AOUT = false>
__global__ void __launch_bounds__(256, 2) k_r9700_fused_sconv_kv_gqa_1split(
    const float* __restrict__ Q_in,
    const float* __restrict__ q_sc, int q_sc_stride,
    const float* __restrict__ R_in,
    const float* __restrict__ r_sc, int r_sc_stride,
    const float* __restrict__ gate_attn,
    const half_t* __restrict__ rel_proj_t_f16,
    const float* __restrict__ sink_logit,
    const float* __restrict__ k_raw,
    const float* __restrict__ v_raw,
    const float* __restrict__ k_sconv_w,
    const float* __restrict__ v_sconv_w,
    const float* __restrict__ k_dyn,
    const float* __restrict__ v_dyn,
    uint16_t* __restrict__ k_hist_visit,
    uint16_t* __restrict__ v_hist_visit,
    const int32_t* __restrict__ slot_ids,
    const int32_t* __restrict__ pos_arr,
    const int32_t* __restrict__ page_table, int max_pages_per_slot,
    half_t* __restrict__ k_pool_f16,
    half_t* __restrict__ v_pool_f16,
    float* __restrict__ O_out,
    int8_t* __restrict__ X_q8,
    float* __restrict__ X_sc,
    float* __restrict__ X_pin,
    bool apply_tau, float qk_clip, float rel_clip, float rms_eps,
    int B, int n_q_heads, int n_kv_heads, int d_rel, int swa_window, int swa_ring, int max_rel) {
#if INK_R9700_DEV
    const int kvh = blockIdx.x;
    const int b = blockIdx.y;
    if (kvh >= n_kv_heads || b >= B) return;

    union SharedLds {
        struct {
            float q[GQA][128];
            float r[GQA][16];
            half_t kv_cur[2][128];
            float w8[8];
            float fac[4];
        } prep;
        struct {
            float o[8][GQA][128];
            float m[8][GQA];
            float l[8][GQA];
        } red;
    };
    __shared__ SharedLds u;

    const int tid = threadIdx.x;
    const int wave = tid >> 5;   // 0..7
    const int lane = tid & 31;
    const int d4 = lane * 4;
    const int slot = slot_ids[b];
    const int qp = pos_arr[b];
    const int kv_dim = n_kv_heads * 128;

    // 1. K (waves 0..3, tid 0..127) and V (waves 4..7, tid 128..255) ShortConv + Norm/Clip + FP16 KV Store
    {
        const bool is_k = (tid < 128);
        const int hd_idx = tid & 127;
        const int c = kvh * 128 + hd_idx;
        const float x0 = (is_k ? k_raw : v_raw)[static_cast<size_t>(b) * kv_dim + c];
        const float4 sw = *reinterpret_cast<const float4*>((is_k ? k_sconv_w : v_sconv_w) + static_cast<size_t>(c) * 4);
        uint16_t* hp = (is_k ? k_hist_visit : v_hist_visit) + static_cast<size_t>(slot) * 3 * kv_dim + c;
        const uint16_t b0 = hp[0], b1 = hp[kv_dim], b2 = hp[2 * kv_dim];
        const float h0 = bf16_to_f32(b0), h1 = bf16_to_f32(b1), h2 = bf16_to_f32(b2);
        float y = x0 + sw.x * h0 + sw.y * h1 + sw.z * h2 + sw.w * x0;
        const float* dp = is_k ? k_dyn : v_dyn;
        if (dp != nullptr) {
            const float4 dt = *reinterpret_cast<const float4*>(dp + (static_cast<size_t>(b) * n_kv_heads + kvh) * 4);
            y += dt.x * x0 + dt.y * h2 + dt.z * h1 + dt.w * h0;
            y *= (1.0f / 3.0f);
        } else {
            y *= 0.44721359549995793f;
        }
        hp[0] = b1;
        hp[kv_dim] = b2;
        hp[2 * kv_dim] = strata::inkling2::hip::f32_to_bf16(x0);

        const float ss = wave32_sum(y * y);
        if (lane == 0) u.prep.w8[wave] = ss;
        __syncthreads();
        if (tid == 0) {
            const float sk = u.prep.w8[0] + u.prep.w8[1] + u.prep.w8[2] + u.prep.w8[3];
            const float sv = u.prep.w8[4] + u.prep.w8[5] + u.prep.w8[6] + u.prep.w8[7];
            u.prep.fac[0] = fminf(1.0f, qk_clip / (sqrtf(sk) + 1e-6f));
            u.prep.fac[1] = rsqrtf(sv * (1.0f / 128.0f) + rms_eps);
        }
        __syncthreads();
        const half_t hv = static_cast<half_t>(y * u.prep.fac[is_k ? 0 : 1]);
        u.prep.kv_cur[is_k ? 0 : 1][hd_idx] = hv;
        const int ring_p = (swa_ring > 0) ? (qp % swa_ring) : qp;
        const int phys = page_table[slot * max_pages_per_slot + (ring_p >> 6)];
        const size_t dst = (static_cast<size_t>(phys) * 64u + static_cast<size_t>(ring_p & 63)) * kv_dim + c;
        (is_k ? k_pool_f16 : v_pool_f16)[dst] = hv;
    }

    // 2. Q & R Norm/Clip for all GQA heads of kvh -> registers!
    const float tau_mul = apply_tau
        ? (1.0f + strata::inkling2::hip::kLogScaleAlpha * logf(fmaxf(1.0f, static_cast<float>(qp + 1) / static_cast<float>(strata::inkling2::hip::kLogScaleFloor))))
        : 1.0f;
    const float q_scale = rsqrtf(128.0f);
    if (wave >= 4 && (wave - 4) < GQA) {
        const int g = wave - 4;
        const int qh = kvh * GQA + g;
        const float* rv = R_in + (static_cast<size_t>(b) * n_q_heads + qh) * d_rel;
        const float* rsc = r_sc + static_cast<size_t>(qh) * r_sc_stride;
        const float v = (lane < d_rel) ? (rv[lane] * rsc[lane]) : 0.0f;
        const float tot = wave32_sum(v * v);
        const float fac = fminf(1.0f, rel_clip / (sqrtf(tot) + 1e-6f)) * tau_mul;
        if (lane < 16) {
            u.prep.r[g][lane] = (lane < d_rel) ? static_cast<float>(static_cast<half_t>(v * fac)) : 0.0f;
        }
    }
#pragma unroll
    for (int g = 0; g < GQA; ++g) {
        const int qh = kvh * GQA + g;
        float qv = 0.0f;
        if (tid < 128) {
            qv = Q_in[(static_cast<size_t>(b) * n_q_heads + qh) * 128 + tid] * q_sc[static_cast<size_t>(qh) * q_sc_stride + tid];
            const float ss = wave32_sum(qv * qv);
            if (lane == 0) u.prep.w8[wave] = ss;
        }
        __syncthreads();
        if (tid == 0) {
            const float sq = u.prep.w8[0] + u.prep.w8[1] + u.prep.w8[2] + u.prep.w8[3];
            u.prep.fac[0] = fminf(1.0f, qk_clip / (sqrtf(sq) + 1e-6f)) * tau_mul * q_scale;
        }
        __syncthreads();
        if (tid < 128) u.prep.q[g][tid] = qv * u.prep.fac[0];
    }
    __syncthreads();

    float4 q_reg[GQA], o_acc[GQA];
    float r_reg[GQA], m_run[GQA], l_run[GQA];
    half_t k_self_h[4], v_self_h[4];
    *reinterpret_cast<uint2*>(k_self_h) = *reinterpret_cast<const uint2*>(&u.prep.kv_cur[0][d4]);
    *reinterpret_cast<uint2*>(v_self_h) = *reinterpret_cast<const uint2*>(&u.prep.kv_cur[1][d4]);
    const float4 k_self = make_float4(static_cast<float>(k_self_h[0]), static_cast<float>(k_self_h[1]),
                                      static_cast<float>(k_self_h[2]), static_cast<float>(k_self_h[3]));
    const float4 v_self = make_float4(static_cast<float>(v_self_h[0]), static_cast<float>(v_self_h[1]),
                                      static_cast<float>(v_self_h[2]), static_cast<float>(v_self_h[3]));
#pragma unroll
    for (int g = 0; g < GQA; ++g) {
        q_reg[g] = *reinterpret_cast<const float4*>(&u.prep.q[g][d4]);
        r_reg[g] = (lane < 16) ? u.prep.r[g][lane] : 0.0f;
        if (wave == 0 && sink_logit != nullptr) {
            m_run[g] = sink_logit[static_cast<size_t>(b) * n_q_heads + kvh * GQA + g];
            l_run[g] = 1.0f;
        } else {
            m_run[g] = -1e30f;
            l_run[g] = 0.0f;
        }
        o_acc[g] = make_float4(0, 0, 0, 0);
    }
    __syncthreads();

    // 3. Zero-Barrier 8-Wave GQA-3/4 Attention over [k_min, qp]
    const int k_min = (swa_window > 0 && qp >= swa_window) ? (qp - swa_window + 1) : 0;
    const int kv_off = kvh * 128 + d4;
    const int32_t* pt_row = page_table + slot * max_pages_per_slot;
    for (int kp = k_min + wave; kp <= qp; kp += 8) {
        float4 kv, vv;
        if (kp == qp) {
            kv = k_self;
            vv = v_self;
        } else {
            const int ring_p = (swa_window > 0) ? (kp % swa_ring) : kp;
            const int phys = pt_row[ring_p >> 6];
            const size_t base = (static_cast<size_t>(phys) * 64u + static_cast<size_t>(ring_p & 63)) * kv_dim + kv_off;
            const uint2 kw = *reinterpret_cast<const uint2*>(k_pool_f16 + base);
            const uint2 vw = *reinterpret_cast<const uint2*>(v_pool_f16 + base);
            const hv2 kh0 = __builtin_bit_cast(hv2, kw.x), kh1 = __builtin_bit_cast(hv2, kw.y);
            const hv2 vh0 = __builtin_bit_cast(hv2, vw.x), vh1 = __builtin_bit_cast(hv2, vw.y);
            kv = make_float4(static_cast<float>(kh0[0]), static_cast<float>(kh0[1]),
                             static_cast<float>(kh1[0]), static_cast<float>(kh1[1]));
            vv = make_float4(static_cast<float>(vh0[0]), static_cast<float>(vh0[1]),
                             static_cast<float>(vh1[0]), static_cast<float>(vh1[1]));
        }
        const int dist = qp - kp;
        const float rp = (rel_proj_t_f16 != nullptr && dist >= 0 && dist < max_rel && lane < 16)
            ? static_cast<float>(rel_proj_t_f16[static_cast<size_t>(dist) * 16 + lane])
            : 0.0f;
#pragma unroll
        for (int g = 0; g < GQA; ++g) {
            float dot = fmaf(q_reg[g].x, kv.x, fmaf(q_reg[g].y, kv.y, fmaf(q_reg[g].z, kv.z, q_reg[g].w * kv.w)));
            dot = wave32_sum(dot);
            if (rel_proj_t_f16 != nullptr && dist >= 0 && dist < max_rel) {
                float rb = r_reg[g] * rp;
                rb += __shfl_xor(rb, 8, 32); rb += __shfl_xor(rb, 4, 32);
                rb += __shfl_xor(rb, 2, 32); rb += __shfl_xor(rb, 1, 32);
                dot += __shfl(rb, 0, 32);
            }
            const float nm = fmaxf(m_run[g], dot);
            const float al = (l_run[g] > 0.0f) ? __expf(m_run[g] - nm) : 0.0f;
            const float pv = __expf(dot - nm);
            l_run[g] = fmaf(l_run[g], al, pv);
            m_run[g] = nm;
            o_acc[g].x = fmaf(pv, vv.x, o_acc[g].x * al);
            o_acc[g].y = fmaf(pv, vv.y, o_acc[g].y * al);
            o_acc[g].z = fmaf(pv, vv.z, o_acc[g].z * al);
            o_acc[g].w = fmaf(pv, vv.w, o_acc[g].w * al);
        }
    }

#pragma unroll
    for (int g = 0; g < GQA; ++g) {
        *reinterpret_cast<float4*>(&u.red.o[wave][g][d4]) = o_acc[g];
        if (lane == 0) { u.red.m[wave][g] = m_run[g]; u.red.l[wave][g] = l_run[g]; }
    }
    __syncthreads();

    for (int grp = wave; grp < 4 * GQA; grp += 8) {
        const int g = grp >> 2;
        const int sub32 = grp & 3;
        const int d = (sub32 << 5) + lane;
        float gm = -1e30f;
#pragma unroll
        for (int w = 0; w < 8; ++w) if (u.red.l[w][g] > 0.0f) gm = fmaxf(gm, u.red.m[w][g]);
        float gl = 0.0f, go = 0.0f;
        if (gm > -1e25f) {
#pragma unroll
            for (int w = 0; w < 8; ++w) {
                if (u.red.l[w][g] > 0.0f) {
                    const float wt = __expf(u.red.m[w][g] - gm);
                    gl += u.red.l[w][g] * wt;
                    go += u.red.o[w][g][d] * wt;
                }
            }
        }
        float val = (gl > 0.0f) ? (go / gl) : 0.0f;
        const int qh = kvh * GQA + g;
        const size_t idx = (static_cast<size_t>(b) * n_q_heads + qh) * 128 + d;
        if (gate_attn != nullptr) val *= 1.0f / (1.0f + __expf(-gate_attn[idx]));
        if (O_out != nullptr) O_out[idx] = val;
        if constexpr (QUANT_AOUT) {
            const float am = wave32_max(fabsf(val));
            const float sc = (am > 0.0f) ? (am * (1.0f / 127.0f)) : 0.0f;
            const float inv = (am > 0.0f) ? (127.0f / am) : 0.0f;
            int q = __float2int_rn(val * inv);
            q = q < -127 ? -127 : (q > 127 ? 127 : q);
            X_q8[idx] = static_cast<int8_t>(q);
            if (lane == 0) {
                X_sc[(static_cast<size_t>(b) * n_q_heads + qh) * 4 + sub32] = sc;
                if (kvh == 0 && grp == 0) X_pin[b] = 0.0f;
            }
        }
    }
#else
    (void)Q_in; (void)q_sc; (void)q_sc_stride; (void)R_in; (void)r_sc; (void)r_sc_stride;
    (void)gate_attn; (void)rel_proj_t_f16; (void)sink_logit; (void)k_raw; (void)v_raw;
    (void)k_sconv_w; (void)v_sconv_w; (void)k_dyn; (void)v_dyn; (void)k_hist_visit; (void)v_hist_visit;
    (void)slot_ids; (void)pos_arr; (void)page_table; (void)max_pages_per_slot;
    (void)k_pool_f16; (void)v_pool_f16; (void)O_out; (void)X_q8; (void)X_sc; (void)X_pin;
    (void)apply_tau; (void)qk_clip; (void)rel_clip; (void)rms_eps;
    (void)B; (void)n_q_heads; (void)n_kv_heads; (void)d_rel; (void)swa_window; (void)swa_ring; (void)max_rel;
#endif
}

// Single-Launch GQA-3 / GQA-4 Shared-KV Attention (for short-context eff_keys <= 256 AND multi-slot B > 256 prefill!):
// Deletes splitkv_reduce + d_gqa_part + sc_rel_bias_, and optionally quantizes aout -> X_q8/X_sc/X_pin in registers!
// Grid: (n_kv_heads = 8, B), Block: 256
template <bool FP8_KV, int GQA = 4, bool QUANT_AOUT = false>
__global__ void __launch_bounds__(256, 2) k_r9700_flash_gqa4_1split(
    const float* __restrict__ Q,
    const float* __restrict__ gate_attn,
    const half_t* __restrict__ r_clip_f16,
    const half_t* __restrict__ rel_proj_t_f16,
    const float* __restrict__ sink_logit,
    const int32_t* __restrict__ slot_ids,
    const int32_t* __restrict__ pos_arr,
    const int32_t* __restrict__ page_table, int max_pages_per_slot,
    const void* __restrict__ k_pool, const void* __restrict__ v_pool,
    const float* __restrict__ k_scales, const float* __restrict__ v_scales,
    float* __restrict__ O_out,
    int8_t* __restrict__ X_q8,
    float* __restrict__ X_sc,
    float* __restrict__ X_pin,
    int B, int n_q_heads, int n_kv_heads, int swa_window, int swa_ring, int max_rel) {
#if INK_R9700_DEV
    const int kvh = blockIdx.x;
    const int b = blockIdx.y;
    if (kvh >= n_kv_heads || b >= B) return;

    __shared__ float s_o[8][GQA][128];
    __shared__ float s_m[8][GQA];
    __shared__ float s_l[8][GQA];

    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int d4 = lane * 4;
    const int slot = slot_ids[b];
    const int qp = pos_arr[b];
    const int k_min = (swa_window > 0 && qp >= swa_window) ? (qp - swa_window + 1) : 0;

    const float scale = rsqrtf(128.0f);
    float4 q_reg[GQA];
    float r_reg[GQA];
#pragma unroll
    for (int g = 0; g < GQA; ++g) {
        const int qh = kvh * GQA + g;
        const float4 qv = *reinterpret_cast<const float4*>(Q + (static_cast<size_t>(b) * n_q_heads + qh) * 128 + d4);
        q_reg[g] = make_float4(qv.x * scale, qv.y * scale, qv.z * scale, qv.w * scale);
        r_reg[g] = (r_clip_f16 != nullptr && lane < 16)
            ? static_cast<float>(r_clip_f16[(static_cast<size_t>(b) * n_q_heads + qh) * 16 + lane])
            : 0.0f;
    }

    float m_run[GQA], l_run[GQA];
    float4 o_acc[GQA];
#pragma unroll
    for (int g = 0; g < GQA; ++g) {
        if (wave == 0 && sink_logit != nullptr) {
            m_run[g] = sink_logit[static_cast<size_t>(b) * n_q_heads + kvh * GQA + g];
            l_run[g] = 1.0f;
        } else {
            m_run[g] = -1e30f;
            l_run[g] = 0.0f;
        }
        o_acc[g] = make_float4(0, 0, 0, 0);
    }

    const int elems = n_kv_heads * 128;
    const int kv_off = kvh * 128 + d4;
    const int32_t* pt_row = page_table + slot * max_pages_per_slot;

    for (int kp = k_min + wave; kp <= qp; kp += 8) {
        const int ring_p = (swa_window > 0) ? (kp % swa_ring) : kp;
        const int phys = pt_row[ring_p >> 6];
        const size_t tok_base = static_cast<size_t>(phys) * 64 + (ring_p & 63);
        const size_t base = tok_base * elems + kv_off;

        float4 kv;
        if constexpr (FP8_KV) {
            const float ks = k_scales ? k_scales[tok_base] : 1.0f;
            const uint32_t kw = *reinterpret_cast<const uint32_t*>(static_cast<const uint8_t*>(k_pool) + base);
            kv = make_float4(
                e4m3fn_to_f32(static_cast<uint8_t>(kw & 0xFFu)) * ks,
                e4m3fn_to_f32(static_cast<uint8_t>((kw >> 8) & 0xFFu)) * ks,
                e4m3fn_to_f32(static_cast<uint8_t>((kw >> 16) & 0xFFu)) * ks,
                e4m3fn_to_f32(static_cast<uint8_t>((kw >> 24) & 0xFFu)) * ks);
        } else {
            const uint2 kw = *reinterpret_cast<const uint2*>(static_cast<const half_t*>(k_pool) + base);
            const hv2 h0 = __builtin_bit_cast(hv2, kw.x);
            const hv2 h1 = __builtin_bit_cast(hv2, kw.y);
            kv = make_float4(static_cast<float>(h0[0]), static_cast<float>(h0[1]),
                             static_cast<float>(h1[0]), static_cast<float>(h1[1]));
        }

        const int dist = qp - kp;
        float rp = 0.0f;
        if (rel_proj_t_f16 != nullptr && dist >= 0 && dist < max_rel && lane < 16) {
            rp = static_cast<float>(rel_proj_t_f16[static_cast<size_t>(dist) * 16 + lane]);
        }

        float p_w[GQA], al_w[GQA];
#pragma unroll
        for (int g = 0; g < GQA; ++g) {
            float dot = q_reg[g].x * kv.x + q_reg[g].y * kv.y + q_reg[g].z * kv.z + q_reg[g].w * kv.w;
            dot = wave32_sum(dot);
            if (rel_proj_t_f16 != nullptr && dist >= 0 && dist < max_rel) {
                float rb = r_reg[g] * rp;
                rb += __shfl_xor(rb, 8, 32);
                rb += __shfl_xor(rb, 4, 32);
                rb += __shfl_xor(rb, 2, 32);
                rb += __shfl_xor(rb, 1, 32);
                rb = __shfl(rb, 0, 32);
                dot += rb;
            }
            const float nm = fmaxf(m_run[g], dot);
            const float al = (l_run[g] > 0.0f) ? __expf(m_run[g] - nm) : 0.0f;
            const float pv = __expf(dot - nm);
            l_run[g] = l_run[g] * al + pv;
            m_run[g] = nm;
            al_w[g] = al;
            p_w[g] = pv;
        }

        float4 vv;
        if constexpr (FP8_KV) {
            const float vs = v_scales ? v_scales[tok_base] : 1.0f;
            const uint32_t vw = *reinterpret_cast<const uint32_t*>(static_cast<const uint8_t*>(v_pool) + base);
            vv = make_float4(
                e4m3fn_to_f32(static_cast<uint8_t>(vw & 0xFFu)) * vs,
                e4m3fn_to_f32(static_cast<uint8_t>((vw >> 8) & 0xFFu)) * vs,
                e4m3fn_to_f32(static_cast<uint8_t>((vw >> 16) & 0xFFu)) * vs,
                e4m3fn_to_f32(static_cast<uint8_t>((vw >> 24) & 0xFFu)) * vs);
        } else {
            const uint2 vw = *reinterpret_cast<const uint2*>(static_cast<const half_t*>(v_pool) + base);
            const hv2 h0 = __builtin_bit_cast(hv2, vw.x);
            const hv2 h1 = __builtin_bit_cast(hv2, vw.y);
            vv = make_float4(static_cast<float>(h0[0]), static_cast<float>(h0[1]),
                             static_cast<float>(h1[0]), static_cast<float>(h1[1]));
        }

#pragma unroll
        for (int g = 0; g < GQA; ++g) {
            o_acc[g].x = fmaf(p_w[g], vv.x, o_acc[g].x * al_w[g]);
            o_acc[g].y = fmaf(p_w[g], vv.y, o_acc[g].y * al_w[g]);
            o_acc[g].z = fmaf(p_w[g], vv.z, o_acc[g].z * al_w[g]);
            o_acc[g].w = fmaf(p_w[g], vv.w, o_acc[g].w * al_w[g]);
        }
    }

#pragma unroll
    for (int g = 0; g < GQA; ++g) {
        *reinterpret_cast<float4*>(&s_o[wave][g][d4]) = o_acc[g];
        if (lane == 0) { s_m[wave][g] = m_run[g]; s_l[wave][g] = l_run[g]; }
    }
    __syncthreads();

    for (int grp = wave; grp < 4 * GQA; grp += 8) {
        const int g = grp >> 2;
        const int sub32 = grp & 3;
        const int d = (sub32 << 5) + lane;
        float gm = -1e30f;
#pragma unroll
        for (int w = 0; w < 8; ++w) if (s_l[w][g] > 0.0f) gm = fmaxf(gm, s_m[w][g]);
        float gl = 0.0f, go = 0.0f;
        if (gm > -1e25f) {
#pragma unroll
            for (int w = 0; w < 8; ++w) {
                if (s_l[w][g] > 0.0f) {
                    const float wt = __expf(s_m[w][g] - gm);
                    gl += s_l[w][g] * wt;
                    go += s_o[w][g][d] * wt;
                }
            }
        }
        float val = (gl > 0.0f) ? (go / gl) : 0.0f;
        const int qh = kvh * GQA + g;
        const size_t idx = (static_cast<size_t>(b) * n_q_heads + qh) * 128 + d;
        if (gate_attn != nullptr) {
            const float gv = gate_attn[idx];
            val *= 1.0f / (1.0f + __expf(-gv));
        }
        if (O_out != nullptr) O_out[idx] = val;
        if constexpr (QUANT_AOUT) {
            const float am = wave32_max(fabsf(val));
            const float sc = (am > 0.0f) ? (am * (1.0f / 127.0f)) : 0.0f;
            const float inv = (am > 0.0f) ? (127.0f / am) : 0.0f;
            int q = __float2int_rn(val * inv);
            q = q < -127 ? -127 : (q > 127 ? 127 : q);
            X_q8[idx] = static_cast<int8_t>(q);
            if (lane == 0) {
                X_sc[(static_cast<size_t>(b) * n_q_heads + qh) * 4 + sub32] = sc;
                if (kvh == 0 && grp == 0) X_pin[b] = 0.0f;
            }
        }
    }
#else
    (void)Q; (void)gate_attn; (void)r_clip_f16; (void)rel_proj_t_f16; (void)sink_logit;
    (void)slot_ids; (void)pos_arr; (void)page_table; (void)max_pages_per_slot;
    (void)k_pool; (void)v_pool; (void)k_scales; (void)v_scales;
    (void)O_out; (void)X_q8; (void)X_sc; (void)X_pin;
    (void)B; (void)n_q_heads; (void)n_kv_heads; (void)swa_window; (void)swa_ring; (void)max_rel;
#endif
}

// 24-CU Short-Context 1-Split Decode Attention (B <= 2, eff_keys <= 256 -> 3x active CUs & 6x smaller LDS vs gqa4_1split!):
// Grid: (n_q_heads = 24, B), Block: 128 (4 waves/head, 2.1 KB LDS!)
template <bool FP8_KV, int GQA = 4, bool QUANT_AOUT = false>
__global__ void __launch_bounds__(128, 4) k_r9700_flash_gqa4_1split_fast(
    const float* __restrict__ Q,
    const float* __restrict__ gate_attn,
    const half_t* __restrict__ r_clip_f16,
    const half_t* __restrict__ rel_proj_t_f16,
    const float* __restrict__ sink_logit,
    const int32_t* __restrict__ slot_ids,
    const int32_t* __restrict__ pos_arr,
    const int32_t* __restrict__ page_table, int max_pages_per_slot,
    const void* __restrict__ k_pool, const void* __restrict__ v_pool,
    const float* __restrict__ k_scales, const float* __restrict__ v_scales,
    float* __restrict__ O_out,
    int8_t* __restrict__ X_q8,
    float* __restrict__ X_sc,
    float* __restrict__ X_pin,
    int B, int n_q_heads, int n_kv_heads, int swa_window, int swa_ring, int max_rel) {
#if INK_R9700_DEV
    const int qh = blockIdx.x;
    const int b = blockIdx.y;
    if (qh >= n_q_heads || b >= B) return;
    const int kvh = qh / GQA;

    __shared__ float s_o[4][128];
    __shared__ float s_m[4];
    __shared__ float s_l[4];

    const int tid = threadIdx.x;
    const int wave = tid >> 5;   // 0..3
    const int lane = tid & 31;
    const int d4 = lane * 4;
    const int slot = slot_ids[b];
    const int qp = pos_arr[b];
    const int k_min = (swa_window > 0 && qp >= swa_window) ? (qp - swa_window + 1) : 0;

    const float scale = rsqrtf(128.0f);
    const float4 qv = *reinterpret_cast<const float4*>(Q + (static_cast<size_t>(b) * n_q_heads + qh) * 128 + d4);
    const float4 q_reg = make_float4(qv.x * scale, qv.y * scale, qv.z * scale, qv.w * scale);
    const float r_reg = (r_clip_f16 != nullptr && lane < 16)
        ? static_cast<float>(r_clip_f16[(static_cast<size_t>(b) * n_q_heads + qh) * 16 + lane])
        : 0.0f;

    float m_run = (wave == 0 && sink_logit != nullptr) ? sink_logit[static_cast<size_t>(b) * n_q_heads + qh] : -1e30f;
    float l_run = (wave == 0 && sink_logit != nullptr) ? 1.0f : 0.0f;
    float4 o_acc = make_float4(0, 0, 0, 0);

    const int elems = n_kv_heads * 128;
    const int kv_off = kvh * 128 + d4;
    const int32_t* pt_row = page_table + slot * max_pages_per_slot;

    for (int kp = k_min + wave; kp <= qp; kp += 4) {
        const int ring_p = (swa_window > 0) ? (kp % swa_ring) : kp;
        const int phys = pt_row[ring_p >> 6];
        const size_t tok_base = static_cast<size_t>(phys) * 64 + (ring_p & 63);
        const size_t base = tok_base * elems + kv_off;

        float4 kv, vv;
        if constexpr (FP8_KV) {
            const float ks = k_scales ? k_scales[tok_base] : 1.0f;
            const float vs = v_scales ? v_scales[tok_base] : 1.0f;
            const uint32_t kw = *reinterpret_cast<const uint32_t*>(static_cast<const uint8_t*>(k_pool) + base);
            const uint32_t vw = *reinterpret_cast<const uint32_t*>(static_cast<const uint8_t*>(v_pool) + base);
            kv = make_float4(e4m3fn_to_f32(static_cast<uint8_t>(kw & 0xFFu)) * ks,
                             e4m3fn_to_f32(static_cast<uint8_t>((kw >> 8) & 0xFFu)) * ks,
                             e4m3fn_to_f32(static_cast<uint8_t>((kw >> 16) & 0xFFu)) * ks,
                             e4m3fn_to_f32(static_cast<uint8_t>((kw >> 24) & 0xFFu)) * ks);
            vv = make_float4(e4m3fn_to_f32(static_cast<uint8_t>(vw & 0xFFu)) * vs,
                             e4m3fn_to_f32(static_cast<uint8_t>((vw >> 8) & 0xFFu)) * vs,
                             e4m3fn_to_f32(static_cast<uint8_t>((vw >> 16) & 0xFFu)) * vs,
                             e4m3fn_to_f32(static_cast<uint8_t>((vw >> 24) & 0xFFu)) * vs);
        } else {
            const uint2 kw = *reinterpret_cast<const uint2*>(static_cast<const half_t*>(k_pool) + base);
            const uint2 vw = *reinterpret_cast<const uint2*>(static_cast<const half_t*>(v_pool) + base);
            const hv2 kh0 = __builtin_bit_cast(hv2, kw.x), kh1 = __builtin_bit_cast(hv2, kw.y);
            const hv2 vh0 = __builtin_bit_cast(hv2, vw.x), vh1 = __builtin_bit_cast(hv2, vw.y);
            kv = make_float4(static_cast<float>(kh0[0]), static_cast<float>(kh0[1]),
                             static_cast<float>(kh1[0]), static_cast<float>(kh1[1]));
            vv = make_float4(static_cast<float>(vh0[0]), static_cast<float>(vh0[1]),
                             static_cast<float>(vh1[0]), static_cast<float>(vh1[1]));
        }

        float dot = fmaf(q_reg.x, kv.x, fmaf(q_reg.y, kv.y, fmaf(q_reg.z, kv.z, q_reg.w * kv.w)));
        dot = wave32_sum(dot);
        const int dist = qp - kp;
        if (rel_proj_t_f16 != nullptr && dist >= 0 && dist < max_rel) {
            float rb = (lane < 16) ? (r_reg * static_cast<float>(rel_proj_t_f16[static_cast<size_t>(dist) * 16 + lane])) : 0.0f;
            rb += __shfl_xor(rb, 8, 32);
            rb += __shfl_xor(rb, 4, 32);
            rb += __shfl_xor(rb, 2, 32);
            rb += __shfl_xor(rb, 1, 32);
            dot += __shfl(rb, 0, 32);
        }
        const float nm = fmaxf(m_run, dot);
        const float al = (l_run > 0.0f) ? __expf(m_run - nm) : 0.0f;
        const float pv = __expf(dot - nm);
        l_run = fmaf(l_run, al, pv);
        m_run = nm;
        o_acc.x = fmaf(pv, vv.x, o_acc.x * al);
        o_acc.y = fmaf(pv, vv.y, o_acc.y * al);
        o_acc.z = fmaf(pv, vv.z, o_acc.z * al);
        o_acc.w = fmaf(pv, vv.w, o_acc.w * al);
    }

    *reinterpret_cast<float4*>(&s_o[wave][d4]) = o_acc;
    if (lane == 0) { s_m[wave] = m_run; s_l[wave] = l_run; }
    __syncthreads();

    float gm = -1e30f;
#pragma unroll
    for (int w = 0; w < 4; ++w) if (s_l[w] > 0.0f) gm = fmaxf(gm, s_m[w]);
    float gl = 0.0f, go = 0.0f;
    if (gm > -1e25f) {
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            if (s_l[w] > 0.0f) {
                const float wt = __expf(s_m[w] - gm);
                gl += s_l[w] * wt;
                go += s_o[w][tid] * wt;
            }
        }
    }
    float val = (gl > 0.0f) ? (go / gl) : 0.0f;
    const size_t idx = (static_cast<size_t>(b) * n_q_heads + qh) * 128 + tid;
    if (gate_attn != nullptr) {
        val *= 1.0f / (1.0f + __expf(-gate_attn[idx]));
    }
    if (O_out != nullptr) O_out[idx] = val;
    if constexpr (QUANT_AOUT) {
        const float am = wave32_max(fabsf(val));
        const float sc = (am > 0.0f) ? (am * (1.0f / 127.0f)) : 0.0f;
        const float inv = (am > 0.0f) ? (127.0f / am) : 0.0f;
        int q = __float2int_rn(val * inv);
        q = q < -127 ? -127 : (q > 127 ? 127 : q);
        X_q8[idx] = static_cast<int8_t>(q);
        if (lane == 0) {
            X_sc[(static_cast<size_t>(b) * n_q_heads + qh) * 4 + wave] = sc;
            if (qh == 0 && wave == 0) X_pin[b] = 0.0f;
        }
    }
#else
    (void)Q; (void)gate_attn; (void)r_clip_f16; (void)rel_proj_t_f16; (void)sink_logit;
    (void)slot_ids; (void)pos_arr; (void)page_table; (void)max_pages_per_slot;
    (void)k_pool; (void)v_pool; (void)k_scales; (void)v_scales;
    (void)O_out; (void)X_q8; (void)X_sc; (void)X_pin;
    (void)B; (void)n_q_heads; (void)n_kv_heads; (void)swa_window; (void)swa_ring; (void)max_rel;
#endif
}

// Grid: (n_q_heads, B), Block: 128 (LDS-precomputed split weights -> zero redundant __expf or scalar loads across 128 threads!)
template <int GQA = 4, bool QUANT_AOUT = false>
__global__ void __launch_bounds__(128, 4) k_r9700_flash_gqa4_splitkv_reduce(
    const float* __restrict__ part_in,
    const float* __restrict__ gate_attn,
    float* __restrict__ O_out,
    int B, int n_q_heads, int n_kv_heads, int n_splits,
    int8_t* __restrict__ X_q8 = nullptr,
    float* __restrict__ X_sc = nullptr,
    float* __restrict__ X_pin = nullptr) {
#if INK_R9700_DEV
    const int qh = blockIdx.x;
    const int b = blockIdx.y;
    const int d = threadIdx.x;
    if (qh >= n_q_heads || b >= B) return;
    const int kvh = qh / GQA;
    const int g = qh % GQA;
    const size_t base = (static_cast<size_t>(b) * n_kv_heads + kvh) * n_splits;
    const int wave = d >> 5;
    const int lane = d & 31;

    __shared__ float s_wt[64];
    __shared__ float s_wmax[4];
    __shared__ float s_gm, s_gl;

    float m_sp = -1e30f, l_sp = 0.0f;
    if (d < n_splits) {
        const float* p = part_in + ((base + d) * GQA + g) * 130;
        l_sp = p[1];
        if (l_sp > 0.0f) m_sp = p[0];
    }
    const float wm = wave32_max(m_sp);
    if (lane == 0) s_wmax[wave] = wm;
    __syncthreads();
    if (d == 0) {
        s_gm = fmaxf(fmaxf(s_wmax[0], s_wmax[1]), fmaxf(s_wmax[2], s_wmax[3]));
    }
    __syncthreads();

    const float gm = s_gm;
    float wt = 0.0f, wl_term = 0.0f;
    if (d < n_splits) {
        if (gm > -1e25f && l_sp > 0.0f) {
            wt = __expf(m_sp - gm);
            wl_term = l_sp * wt;
        }
        s_wt[d] = wt;
    }
    const float wsum = wave32_sum(wl_term);
    if (lane == 0) s_wmax[wave] = wsum;
    __syncthreads();
    if (d == 0) {
        s_gl = s_wmax[0] + s_wmax[1] + s_wmax[2] + s_wmax[3];
    }
    __syncthreads();

    const float gl = s_gl;
    float go = 0.0f;
    if (gl > 0.0f) {
        for (int sp = 0; sp < n_splits; ++sp) {
            const float wsp = s_wt[sp];
            if (wsp > 0.0f) {
                const float* p = part_in + ((base + sp) * GQA + g) * 130;
                go = fmaf(p[2 + d], wsp, go);
            }
        }
    }
    float val = (gl > 0.0f) ? (go / gl) : 0.0f;
    const size_t idx = (static_cast<size_t>(b) * n_q_heads + qh) * 128 + d;
    if (gate_attn != nullptr) {
        const float gv = gate_attn[idx];
        val *= 1.0f / (1.0f + __expf(-gv));
    }
    if (O_out != nullptr) O_out[idx] = val;
    if constexpr (QUANT_AOUT) {
        const float am = wave32_max(fabsf(val));
        const float sc = (am > 0.0f) ? (am * (1.0f / 127.0f)) : 0.0f;
        const float inv = (am > 0.0f) ? (127.0f / am) : 0.0f;
        int q = __float2int_rn(val * inv);
        q = q < -127 ? -127 : (q > 127 ? 127 : q);
        X_q8[idx] = static_cast<int8_t>(q);
        if (lane == 0) {
            X_sc[(static_cast<size_t>(b) * n_q_heads + qh) * 4 + wave] = sc;
            if (qh == 0 && wave == 0) X_pin[b] = 0.0f;
        }
    }
#else
    (void)part_in; (void)gate_attn; (void)O_out; (void)B; (void)n_q_heads; (void)n_kv_heads; (void)n_splits;
    (void)X_q8; (void)X_sc; (void)X_pin;
#endif
}

// Super-Fused Tree ShortConv (K & V) + QRKV Norm/Clip + r_clip_f16 + Direct Tree KV Store (2 rows/CTA + folded R clip -> <=160 CTAs = 1 GPU wave!)
// Grid: (n_head + 2 * n_kv, (B + 1) / 2), Block: 128 (requires head_dim == 128)
__global__ void __launch_bounds__(128, 4) k_r9700_sconv_qrkv_treestore_rclip(
    float* __restrict__ Q,
    const float* __restrict__ q_sc, int q_sc_stride,
    const float* __restrict__ R_in,
    const float* __restrict__ r_sc, int r_sc_stride,
    half_t* __restrict__ r_clip_f16,
    const float* __restrict__ K_raw,
    const float* __restrict__ V_raw,
    const float* __restrict__ k_sconv_w,
    const float* __restrict__ v_sconv_w,
    const float* __restrict__ k_dyn,
    const float* __restrict__ v_dyn,
    const strata::inkling2::hip::TreeMetaDev* __restrict__ tmeta,
    const uint16_t* __restrict__ hist_k_visit,
    const uint16_t* __restrict__ hist_v_visit,
    uint16_t* __restrict__ rec_k_visit,
    uint16_t* __restrict__ rec_v_visit,
    const int32_t* __restrict__ pos_arr,
    half_t* __restrict__ tree_k_visit,
    half_t* __restrict__ tree_v_visit,
    bool apply_tau, float qk_clip, float rel_clip, float rms_eps,
    int B, int n_head, int n_kv, int head_dim, int d_rel) {
#if INK_R9700_DEV
#pragma clang fp contract(off)
    const int bx = blockIdx.x;
    const int b0 = blockIdx.y * 2;
    if (b0 >= B) return;
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    __shared__ float s_wave[4];
    __shared__ float s_fac;

    if (bx < n_head) {
        const float* sc = q_sc + static_cast<size_t>(bx) * q_sc_stride;
        const float* rsc = r_sc + static_cast<size_t>(bx) * r_sc_stride;
        for (int bi = 0; bi < 2; ++bi) {
            const int b = b0 + bi;
            if (b >= B) break;
            if (bi > 0) __syncthreads();
            const int cur_pos = pos_arr[b];
            const float tau = apply_tau
                ? (1.0f + strata::inkling2::hip::kLogScaleAlpha *
                          logf(fmaxf(1.0f, static_cast<float>(cur_pos + 1) / static_cast<float>(strata::inkling2::hip::kLogScaleFloor))))
                : 1.0f;
            float* xv = Q + (static_cast<size_t>(b) * n_head + bx) * head_dim;
            const float v = (tid < head_dim) ? (xv[tid] * sc[tid]) : 0.0f;
            const float ss = wave32_sum(v * v);
            if (lane == 0) s_wave[wave] = ss;
            __syncthreads();
            if (tid == 0) {
                s_fac = fminf(1.0f, qk_clip / (sqrtf(s_wave[0] + s_wave[1] + s_wave[2] + s_wave[3]) + 1e-6f)) * tau;
            }
            __syncthreads();
            if (tid < head_dim) xv[tid] = v * s_fac;
            if (tid < 32) {
                const float* rxv = R_in + (static_cast<size_t>(b) * n_head + bx) * d_rel;
                const float rv = (tid < d_rel) ? (rxv[tid] * rsc[tid]) : 0.0f;
                const float rtot = wave32_sum(rv * rv);
                const float rfac = fminf(1.0f, rel_clip / (sqrtf(rtot) + 1e-6f)) * tau;
                if (tid < 16) {
                    r_clip_f16[(static_cast<size_t>(b) * n_head + bx) * 16 + tid] =
                        (tid < d_rel) ? static_cast<half_t>(rv * rfac) : static_cast<half_t>(0.0f);
                }
            }
        }
    } else {
        const bool is_k = (bx < n_head + n_kv);
        const int h = is_k ? (bx - n_head) : (bx - n_head - n_kv);
        if (h >= n_kv) return;
        const int kv_dim = n_kv * head_dim;
        const int c = h * head_dim + tid;
        const int slot = tmeta->slot;
        const float* raw_p = is_k ? K_raw : V_raw;
        const float* sw_p  = is_k ? k_sconv_w : v_sconv_w;
        const float* dyn_p = is_k ? k_dyn : v_dyn;
        const uint16_t* h_slot = (is_k ? hist_k_visit : hist_v_visit) + static_cast<size_t>(slot) * 3u * kv_dim;
        uint16_t* rec_p = is_k ? rec_k_visit : rec_v_visit;
        const float4 sw = (tid < head_dim) ? *reinterpret_cast<const float4*>(sw_p + static_cast<size_t>(c) * 4u) : make_float4(0, 0, 0, 0);

        for (int bi = 0; bi < 2; ++bi) {
            const int b = b0 + bi;
            if (b >= B) break;
            if (bi > 0) __syncthreads();
            const int a1 = tmeta->anc1[b];
            const int a2 = tmeta->anc2[b];
            const int a3 = tmeta->anc3[b];

            float y = 0.0f;
            if (tid < head_dim) {
                const float x0 = raw_p[static_cast<size_t>(b) * kv_dim + c];
                rec_p[static_cast<size_t>(b) * kv_dim + c] = strata::inkling2::hip::f32_to_bf16(x0);
                const float h2 = (a1 >= 0) ? bf16_to_f32(f32_to_bf16(raw_p[static_cast<size_t>(a1) * kv_dim + c]))
                                           : bf16_to_f32(h_slot[2u * kv_dim + c]);
                const float h1 = (a2 >= 0) ? bf16_to_f32(f32_to_bf16(raw_p[static_cast<size_t>(a2) * kv_dim + c]))
                                           : bf16_to_f32(h_slot[static_cast<size_t>(3 + a2) * kv_dim + c]);
                const float h0 = (a3 >= 0) ? bf16_to_f32(f32_to_bf16(raw_p[static_cast<size_t>(a3) * kv_dim + c]))
                                           : bf16_to_f32(h_slot[static_cast<size_t>(3 + a3) * kv_dim + c]);
                y = x0 + sw.x * h0 + sw.y * h1 + sw.z * h2 + sw.w * x0;
                if (dyn_p != nullptr) {
                    const float4 dt = *reinterpret_cast<const float4*>(dyn_p + (static_cast<size_t>(b) * n_kv + h) * 4u);
                    y += dt.x * x0 + dt.y * h2 + dt.z * h1 + dt.w * h0;
                    y *= (1.0f / 3.0f);
                } else {
                    y *= 0.44721359549995793f;
                }
            }
            const float ss = wave32_sum(y * y);
            if (lane == 0) s_wave[wave] = ss;
            __syncthreads();
            if (tid == 0) {
                const float tot = s_wave[0] + s_wave[1] + s_wave[2] + s_wave[3];
                s_fac = is_k ? fminf(1.0f, qk_clip / (sqrtf(tot) + 1e-6f))
                             : rsqrtf(tot / static_cast<float>(head_dim) + rms_eps);
            }
            __syncthreads();
            if (tid < head_dim) {
                half_t* dst = is_k ? tree_k_visit : tree_v_visit;
                dst[static_cast<size_t>(b) * kv_dim + c] = static_cast<half_t>(y * s_fac);
            }
        }
    }
#else
    (void)Q; (void)q_sc; (void)q_sc_stride; (void)R_in; (void)r_sc; (void)r_sc_stride; (void)r_clip_f16;
    (void)K_raw; (void)V_raw; (void)k_sconv_w; (void)v_sconv_w; (void)k_dyn; (void)v_dyn;
    (void)tmeta; (void)hist_k_visit; (void)hist_v_visit; (void)rec_k_visit; (void)rec_v_visit;
    (void)pos_arr; (void)tree_k_visit; (void)tree_v_visit;
    (void)apply_tau; (void)qk_clip; (void)rel_clip; (void)rms_eps;
    (void)B; (void)n_head; (void)n_kv; (void)head_dim; (void)d_rel;
#endif
}

// Zero-Spill LDS Shared-Prefix-KV Tree Attention Split-KV Partials (BM_TREE=8 -> reads 32K KV ONCE for all B<=8!):
//   1 Wave per (bm, g) query head (~32 VGPRs, 0 spills) + 8 KB FP16 LDS cooperative 16-token KV tile!
// Grid: (n_kv_heads = 8, (B + BM_TREE - 1) / BM_TREE, n_splits), Block: 32 * BM_TREE * GQA
template <bool FP8_KV, int GQA = 4, int BM_TREE = 4>
__global__ void __launch_bounds__(32 * BM_TREE * GQA, (BM_TREE <= 4) ? 2 : 1) k_r9700_flash_gqa4_tree_lds_part(
    const float* __restrict__ Q,
    const half_t* __restrict__ r_clip_f16,
    const half_t* __restrict__ rel_proj_t_f16,
    const float* __restrict__ sink_logit,
    const strata::inkling2::hip::TreeMetaDev* __restrict__ tmeta,
    const int32_t* __restrict__ pos_arr,
    const int32_t* __restrict__ page_table, int max_pages_per_slot,
    const void* __restrict__ k_pool, const void* __restrict__ v_pool,
    const float* __restrict__ k_scales, const float* __restrict__ v_scales,
    const half_t* __restrict__ tree_k_visit, const half_t* __restrict__ tree_v_visit,
    float* __restrict__ part_out,
    int B, int n_q_heads, int n_kv_heads, int n_splits, int swa_window, int swa_ring, int max_rel) {
#if INK_R9700_DEV
    constexpr int BK = 16;
    constexpr int N_WAVES = BM_TREE * GQA;
    const int kvh = blockIdx.x;
    const int b0 = blockIdx.y * BM_TREE;
    const int sp = blockIdx.z;
    if (kvh >= n_kv_heads || b0 >= B || sp >= n_splits) return;

    __shared__ alignas(16) half_t sK[BK][128];   // 4 KB
    __shared__ alignas(16) half_t sV[BK][128];   // 4 KB -> 8 KB total LDS!

    const int tid = threadIdx.x;
    const int wave = tid >> 5;       // 0 .. BM_TREE * GQA - 1
    const int lane = tid & 31;
    const int d4 = lane * 4;
    const int bm = wave / GQA;
    const int g  = wave % GQA;
    const int b  = b0 + bm;
    const bool active_q = (bm < BM_TREE && b < B);
    const int qh = kvh * GQA + g;

    const int slot = tmeta->slot;
    const int base_pos = tmeta->base_pos;
    const int k_min = (swa_window > 0 && base_pos >= swa_window) ? (base_pos - swa_window + 1) : 0;
    const int n_pref = max(0, base_pos - k_min);
    const int chunk = (n_pref + n_splits - 1) / n_splits;
    const int k_start = k_min + sp * chunk;
    const int k_end = min(base_pos, k_start + chunk);

    int qp = base_pos;
    uint32_t mask = 0u;
    float4 q_reg = make_float4(0, 0, 0, 0);
    float r_reg = 0.0f;
    float m_run = -1e30f, l_run = 0.0f;
    float4 o_acc = make_float4(0, 0, 0, 0);

    if (active_q) {
        qp = pos_arr[b];
        mask = tmeta->mask[b];
        const float scale = rsqrtf(128.0f);
        const float4 qv = *reinterpret_cast<const float4*>(Q + (static_cast<size_t>(b) * n_q_heads + qh) * 128 + d4);
        q_reg = make_float4(qv.x * scale, qv.y * scale, qv.z * scale, qv.w * scale);
        if (r_clip_f16 != nullptr && lane < 16) {
            r_reg = static_cast<float>(r_clip_f16[(static_cast<size_t>(b) * n_q_heads + qh) * 16 + lane]);
        }
        if (sp == 0 && sink_logit != nullptr) {
            m_run = sink_logit[static_cast<size_t>(b) * n_q_heads + qh];
            l_run = 1.0f;
        }
    }

    const int elems = n_kv_heads * 128;
    const int kv_off = kvh * 128 + d4;
    const int32_t* pt_row = page_table + slot * max_pages_per_slot;

    for (int kb = k_start; kb < k_end; kb += BK) {
        const int valid_k = min(BK, k_end - kb);
        for (int w = wave; w < valid_k; w += N_WAVES) {
            const int kp = kb + w;
            const int ring_p = (swa_window > 0) ? (kp % swa_ring) : kp;
            const int phys = pt_row[ring_p >> 6];
            const size_t tok_base = static_cast<size_t>(phys) * 64 + (ring_p & 63);
            const size_t base = tok_base * elems + kv_off;
            if constexpr (FP8_KV) {
                const float ks = k_scales ? k_scales[tok_base] : 1.0f;
                const float vs = v_scales ? v_scales[tok_base] : 1.0f;
                const uint32_t kw = *reinterpret_cast<const uint32_t*>(static_cast<const uint8_t*>(k_pool) + base);
                const uint32_t vw = *reinterpret_cast<const uint32_t*>(static_cast<const uint8_t*>(v_pool) + base);
                sK[w][d4 + 0] = static_cast<half_t>(e4m3fn_to_f32(static_cast<uint8_t>(kw & 0xFFu)) * ks);
                sK[w][d4 + 1] = static_cast<half_t>(e4m3fn_to_f32(static_cast<uint8_t>((kw >> 8) & 0xFFu)) * ks);
                sK[w][d4 + 2] = static_cast<half_t>(e4m3fn_to_f32(static_cast<uint8_t>((kw >> 16) & 0xFFu)) * ks);
                sK[w][d4 + 3] = static_cast<half_t>(e4m3fn_to_f32(static_cast<uint8_t>((kw >> 24) & 0xFFu)) * ks);
                sV[w][d4 + 0] = static_cast<half_t>(e4m3fn_to_f32(static_cast<uint8_t>(vw & 0xFFu)) * vs);
                sV[w][d4 + 1] = static_cast<half_t>(e4m3fn_to_f32(static_cast<uint8_t>((vw >> 8) & 0xFFu)) * vs);
                sV[w][d4 + 2] = static_cast<half_t>(e4m3fn_to_f32(static_cast<uint8_t>((vw >> 16) & 0xFFu)) * vs);
                sV[w][d4 + 3] = static_cast<half_t>(e4m3fn_to_f32(static_cast<uint8_t>((vw >> 24) & 0xFFu)) * vs);
            } else {
                *reinterpret_cast<uint2*>(&sK[w][d4]) = *reinterpret_cast<const uint2*>(static_cast<const half_t*>(k_pool) + base);
                *reinterpret_cast<uint2*>(&sV[w][d4]) = *reinterpret_cast<const uint2*>(static_cast<const half_t*>(v_pool) + base);
            }
        }
        __syncthreads();

        if (active_q) {
            for (int t = 0; t < valid_k; ++t) {
                const int dist = qp - (kb + t);
                if (dist < 0 || (swa_window > 0 && dist >= swa_window)) continue;
                const uint2 kw = *reinterpret_cast<const uint2*>(&sK[t][d4]);
                const uint2 vw = *reinterpret_cast<const uint2*>(&sV[t][d4]);
                const hv2 kh0 = __builtin_bit_cast(hv2, kw.x), kh1 = __builtin_bit_cast(hv2, kw.y);
                const hv2 vh0 = __builtin_bit_cast(hv2, vw.x), vh1 = __builtin_bit_cast(hv2, vw.y);
                const float4 kv = make_float4(static_cast<float>(kh0[0]), static_cast<float>(kh0[1]),
                                              static_cast<float>(kh1[0]), static_cast<float>(kh1[1]));
                const float4 vv = make_float4(static_cast<float>(vh0[0]), static_cast<float>(vh0[1]),
                                              static_cast<float>(vh1[0]), static_cast<float>(vh1[1]));
                float dot = fmaf(q_reg.x, kv.x, fmaf(q_reg.y, kv.y, fmaf(q_reg.z, kv.z, q_reg.w * kv.w)));
                dot = wave32_sum(dot);
                if (rel_proj_t_f16 != nullptr && dist < max_rel) {
                    float rb = (lane < 16)
                        ? (r_reg * static_cast<float>(rel_proj_t_f16[static_cast<size_t>(dist) * 16 + lane]))
                        : 0.0f;
                    rb += __shfl_xor(rb, 8, 32);
                    rb += __shfl_xor(rb, 4, 32);
                    rb += __shfl_xor(rb, 2, 32);
                    rb += __shfl_xor(rb, 1, 32);
                    dot += __shfl(rb, 0, 32);
                }
                const float nm = fmaxf(m_run, dot);
                const float al = (l_run > 0.0f) ? __expf(m_run - nm) : 0.0f;
                const float pv = __expf(dot - nm);
                l_run = fmaf(l_run, al, pv);
                m_run = nm;
                o_acc.x = fmaf(pv, vv.x, o_acc.x * al);
                o_acc.y = fmaf(pv, vv.y, o_acc.y * al);
                o_acc.z = fmaf(pv, vv.z, o_acc.z * al);
                o_acc.w = fmaf(pv, vv.w, o_acc.w * al);
            }
        }
        __syncthreads();
    }

    if (sp == 0 && active_q) {
        for (int tn = 0; tn <= b; ++tn) {
            if ((mask & (1u << tn)) == 0u) continue;
            const int kp = pos_arr[tn];
            const int dist = qp - kp;
            if (dist < 0 || (swa_window > 0 && dist >= swa_window)) continue;
            const size_t tbase = static_cast<size_t>(tn) * elems + kv_off;
            const uint2 kw = *reinterpret_cast<const uint2*>(tree_k_visit + tbase);
            const uint2 vw = *reinterpret_cast<const uint2*>(tree_v_visit + tbase);
            const hv2 kh0 = __builtin_bit_cast(hv2, kw.x), kh1 = __builtin_bit_cast(hv2, kw.y);
            const hv2 vh0 = __builtin_bit_cast(hv2, vw.x), vh1 = __builtin_bit_cast(hv2, vw.y);
            const float4 kv = make_float4(static_cast<float>(kh0[0]), static_cast<float>(kh0[1]),
                                          static_cast<float>(kh1[0]), static_cast<float>(kh1[1]));
            const float4 vv = make_float4(static_cast<float>(vh0[0]), static_cast<float>(vh0[1]),
                                          static_cast<float>(vh1[0]), static_cast<float>(vh1[1]));
            float dot = fmaf(q_reg.x, kv.x, fmaf(q_reg.y, kv.y, fmaf(q_reg.z, kv.z, q_reg.w * kv.w)));
            dot = wave32_sum(dot);
            if (rel_proj_t_f16 != nullptr && dist < max_rel) {
                float rb = (lane < 16)
                    ? (r_reg * static_cast<float>(rel_proj_t_f16[static_cast<size_t>(dist) * 16 + lane]))
                    : 0.0f;
                rb += __shfl_xor(rb, 8, 32);
                rb += __shfl_xor(rb, 4, 32);
                rb += __shfl_xor(rb, 2, 32);
                rb += __shfl_xor(rb, 1, 32);
                dot += __shfl(rb, 0, 32);
            }
            const float nm = fmaxf(m_run, dot);
            const float al = (l_run > 0.0f) ? __expf(m_run - nm) : 0.0f;
            const float pv = __expf(dot - nm);
            l_run = fmaf(l_run, al, pv);
            m_run = nm;
            o_acc.x = fmaf(pv, vv.x, o_acc.x * al);
            o_acc.y = fmaf(pv, vv.y, o_acc.y * al);
            o_acc.z = fmaf(pv, vv.z, o_acc.z * al);
            o_acc.w = fmaf(pv, vv.w, o_acc.w * al);
        }
    }

    if (active_q) {
        float* dst = part_out + (((static_cast<size_t>(b) * n_kv_heads + kvh) * n_splits + sp) * GQA + g) * 130;
        if (lane == 0) {
            dst[0] = (l_run > 0.0f) ? m_run : -1e30f;
            dst[1] = l_run;
        }
        dst[2 + d4 + 0] = o_acc.x;
        dst[2 + d4 + 1] = o_acc.y;
        dst[2 + d4 + 2] = o_acc.z;
        dst[2 + d4 + 3] = o_acc.w;
    }
#else
    (void)Q; (void)r_clip_f16; (void)rel_proj_t_f16; (void)sink_logit; (void)tmeta; (void)pos_arr;
    (void)page_table; (void)max_pages_per_slot; (void)k_pool; (void)v_pool; (void)k_scales; (void)v_scales;
    (void)tree_k_visit; (void)tree_v_visit; (void)part_out;
    (void)B; (void)n_q_heads; (void)n_kv_heads; (void)n_splits; (void)swa_window; (void)swa_ring; (void)max_rel;
#endif
}

// Zero-Loop-Barrier Shared-Prefix-KV Tree Attention Split-KV Partials (reads 32K KV ONCE per 4 tree nodes at 540+ GB/s, 0 spills!):
// Grid: (n_kv_heads = 8, (B + BM_TREE - 1) / BM_TREE, n_splits), Block: 256
template <bool FP8_KV, int GQA = 3, int BM_TREE = 4>
__global__ void __launch_bounds__(256, 2) k_r9700_flash_gqa4_tree_shared_part(
    const float* __restrict__ Q,
    const half_t* __restrict__ r_clip_f16,
    const half_t* __restrict__ rel_proj_t_f16,
    const float* __restrict__ sink_logit,
    const strata::inkling2::hip::TreeMetaDev* __restrict__ tmeta,
    const int32_t* __restrict__ pos_arr,
    const int32_t* __restrict__ page_table, int max_pages_per_slot,
    const void* __restrict__ k_pool, const void* __restrict__ v_pool,
    const float* __restrict__ k_scales, const float* __restrict__ v_scales,
    const half_t* __restrict__ tree_k_visit, const half_t* __restrict__ tree_v_visit,
    float* __restrict__ part_out,
    int B, int n_q_heads, int n_kv_heads, int n_splits, int swa_window, int swa_ring, int max_rel) {
#if INK_R9700_DEV
    const int kvh = blockIdx.x;
    const int b0 = blockIdx.y * BM_TREE;
    const int sp = blockIdx.z;
    if (kvh >= n_kv_heads || b0 >= B || sp >= n_splits) return;

    union SharedTreeBuf {
        struct {
            float q[BM_TREE][GQA][128];
            float r[BM_TREE][GQA][16];
        } in;
        float o[8][GQA][128];
    };
    __shared__ SharedTreeBuf u;
    __shared__ float s_m[8][GQA];
    __shared__ float s_l[8][GQA];

    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int d4 = lane * 4;
    const int mrows = min(BM_TREE, B - b0);
    const float scale = rsqrtf(128.0f);

    for (int idx = tid; idx < mrows * GQA * 32; idx += 256) {
        const int bg = idx >> 5;
        const int ln = idx & 31;
        const int bm = bg / GQA;
        const int g  = bg - bm * GQA;
        const int qh = kvh * GQA + g;
        const int b  = b0 + bm;
        const float4 qv = *reinterpret_cast<const float4*>(Q + (static_cast<size_t>(b) * n_q_heads + qh) * 128 + ln * 4);
        *reinterpret_cast<float4*>(&u.in.q[bm][g][ln * 4]) = make_float4(qv.x * scale, qv.y * scale, qv.z * scale, qv.w * scale);
        if (ln < 16) {
            u.in.r[bm][g][ln] = (r_clip_f16 != nullptr)
                ? static_cast<float>(r_clip_f16[(static_cast<size_t>(b) * n_q_heads + qh) * 16 + ln])
                : 0.0f;
        }
    }
    __syncthreads();

    const int slot = tmeta->slot;
    const int base_pos = tmeta->base_pos;
    const int k_min = (swa_window > 0 && base_pos >= swa_window) ? (base_pos - swa_window + 1) : 0;
    const int n_pref = max(0, base_pos - k_min);
    const int chunk = (n_pref + n_splits - 1) / n_splits;
    const int k_start = k_min + sp * chunk;
    const int k_end = min(base_pos, k_start + chunk);

    int qp_bm[BM_TREE];
    uint32_t mask_bm[BM_TREE];
    float m_run[BM_TREE][GQA], l_run[BM_TREE][GQA];
    float4 o_acc[BM_TREE][GQA];
#pragma unroll
    for (int bm = 0; bm < BM_TREE; ++bm) {
        const int b = b0 + bm;
        qp_bm[bm] = (bm < mrows) ? pos_arr[b] : base_pos;
        mask_bm[bm] = (bm < mrows) ? tmeta->mask[b] : 0u;
#pragma unroll
        for (int g = 0; g < GQA; ++g) {
            if (bm < mrows && sp == 0 && wave == 0 && sink_logit != nullptr) {
                m_run[bm][g] = sink_logit[static_cast<size_t>(b) * n_q_heads + kvh * GQA + g];
                l_run[bm][g] = 1.0f;
            } else {
                m_run[bm][g] = -1e30f;
                l_run[bm][g] = 0.0f;
            }
            o_acc[bm][g] = make_float4(0, 0, 0, 0);
        }
    }

    const int elems = n_kv_heads * 128;
    const int kv_off = kvh * 128 + d4;
    const int32_t* pt_row = page_table + slot * max_pages_per_slot;

    for (int kp = k_start + wave; kp < k_end; kp += 8) {
        const int ring_p = (swa_window > 0) ? (kp % swa_ring) : kp;
        const int phys = pt_row[ring_p >> 6];
        const size_t tok_base = static_cast<size_t>(phys) * 64u + static_cast<size_t>(ring_p & 63);
        const size_t base = tok_base * elems + kv_off;
        float4 kv, vv;
        if constexpr (FP8_KV) {
            const float ks = k_scales ? k_scales[tok_base] : 1.0f;
            const float vs = v_scales ? v_scales[tok_base] : 1.0f;
            const uint32_t kw = *reinterpret_cast<const uint32_t*>(static_cast<const uint8_t*>(k_pool) + base);
            const uint32_t vw = *reinterpret_cast<const uint32_t*>(static_cast<const uint8_t*>(v_pool) + base);
            kv = make_float4(e4m3fn_to_f32(static_cast<uint8_t>(kw & 0xFFu)) * ks,
                             e4m3fn_to_f32(static_cast<uint8_t>((kw >> 8) & 0xFFu)) * ks,
                             e4m3fn_to_f32(static_cast<uint8_t>((kw >> 16) & 0xFFu)) * ks,
                             e4m3fn_to_f32(static_cast<uint8_t>((kw >> 24) & 0xFFu)) * ks);
            vv = make_float4(e4m3fn_to_f32(static_cast<uint8_t>(vw & 0xFFu)) * vs,
                             e4m3fn_to_f32(static_cast<uint8_t>((vw >> 8) & 0xFFu)) * vs,
                             e4m3fn_to_f32(static_cast<uint8_t>((vw >> 16) & 0xFFu)) * vs,
                             e4m3fn_to_f32(static_cast<uint8_t>((vw >> 24) & 0xFFu)) * vs);
        } else {
            const uint2 kw = *reinterpret_cast<const uint2*>(static_cast<const half_t*>(k_pool) + base);
            const uint2 vw = *reinterpret_cast<const uint2*>(static_cast<const half_t*>(v_pool) + base);
            const hv2 kh0 = __builtin_bit_cast(hv2, kw.x), kh1 = __builtin_bit_cast(hv2, kw.y);
            const hv2 vh0 = __builtin_bit_cast(hv2, vw.x), vh1 = __builtin_bit_cast(hv2, vw.y);
            kv = make_float4(static_cast<float>(kh0[0]), static_cast<float>(kh0[1]),
                             static_cast<float>(kh1[0]), static_cast<float>(kh1[1]));
            vv = make_float4(static_cast<float>(vh0[0]), static_cast<float>(vh0[1]),
                             static_cast<float>(vh1[0]), static_cast<float>(vh1[1]));
        }

#pragma unroll
        for (int bm = 0; bm < BM_TREE; ++bm) {
            if (bm < mrows) {
                const int dist = qp_bm[bm] - kp;
                if (dist >= 0 && (swa_window <= 0 || dist < swa_window)) {
                    const float rp = (rel_proj_t_f16 != nullptr && dist < max_rel && lane < 16)
                        ? static_cast<float>(rel_proj_t_f16[static_cast<size_t>(dist) * 16 + lane])
                        : 0.0f;
#pragma unroll
                    for (int g = 0; g < GQA; ++g) {
                        const float4 qv = *reinterpret_cast<const float4*>(&u.in.q[bm][g][d4]);
                        float dot = fmaf(qv.x, kv.x, fmaf(qv.y, kv.y, fmaf(qv.z, kv.z, qv.w * kv.w)));
                        dot = wave32_sum(dot);
                        if (rel_proj_t_f16 != nullptr && dist < max_rel) {
                            float rb = (lane < 16) ? (u.in.r[bm][g][lane] * rp) : 0.0f;
                            rb += __shfl_xor(rb, 8, 32); rb += __shfl_xor(rb, 4, 32);
                            rb += __shfl_xor(rb, 2, 32); rb += __shfl_xor(rb, 1, 32);
                            dot += __shfl(rb, 0, 32);
                        }
                        const float nm = fmaxf(m_run[bm][g], dot);
                        const float al = (l_run[bm][g] > 0.0f) ? __expf(m_run[bm][g] - nm) : 0.0f;
                        const float pv = __expf(dot - nm);
                        l_run[bm][g] = fmaf(l_run[bm][g], al, pv);
                        m_run[bm][g] = nm;
                        o_acc[bm][g].x = fmaf(pv, vv.x, o_acc[bm][g].x * al);
                        o_acc[bm][g].y = fmaf(pv, vv.y, o_acc[bm][g].y * al);
                        o_acc[bm][g].z = fmaf(pv, vv.z, o_acc[bm][g].z * al);
                        o_acc[bm][g].w = fmaf(pv, vv.w, o_acc[bm][g].w * al);
                    }
                }
            }
        }
    }

    if (sp == 0) {
        const int max_b = b0 + mrows - 1;
        for (int tn = wave; tn <= max_b; tn += 8) {
            const int kp = pos_arr[tn];
            const size_t tbase = static_cast<size_t>(tn) * elems + kv_off;
            const uint2 kw = *reinterpret_cast<const uint2*>(tree_k_visit + tbase);
            const uint2 vw = *reinterpret_cast<const uint2*>(tree_v_visit + tbase);
            const hv2 kh0 = __builtin_bit_cast(hv2, kw.x), kh1 = __builtin_bit_cast(hv2, kw.y);
            const hv2 vh0 = __builtin_bit_cast(hv2, vw.x), vh1 = __builtin_bit_cast(hv2, vw.y);
            const float4 kv = make_float4(static_cast<float>(kh0[0]), static_cast<float>(kh0[1]),
                                          static_cast<float>(kh1[0]), static_cast<float>(kh1[1]));
            const float4 vv = make_float4(static_cast<float>(vh0[0]), static_cast<float>(vh0[1]),
                                          static_cast<float>(vh1[0]), static_cast<float>(vh1[1]));
#pragma unroll
            for (int bm = 0; bm < BM_TREE; ++bm) {
                if (bm < mrows && tn <= (b0 + bm) && (mask_bm[bm] & (1u << tn)) != 0u) {
                    const int dist = qp_bm[bm] - kp;
                    if (dist >= 0 && (swa_window <= 0 || dist < swa_window)) {
                        const float rp = (rel_proj_t_f16 != nullptr && dist < max_rel && lane < 16)
                            ? static_cast<float>(rel_proj_t_f16[static_cast<size_t>(dist) * 16 + lane])
                            : 0.0f;
#pragma unroll
                        for (int g = 0; g < GQA; ++g) {
                            const float4 qv = *reinterpret_cast<const float4*>(&u.in.q[bm][g][d4]);
                            float dot = fmaf(qv.x, kv.x, fmaf(qv.y, kv.y, fmaf(qv.z, kv.z, qv.w * kv.w)));
                            dot = wave32_sum(dot);
                            if (rel_proj_t_f16 != nullptr && dist < max_rel) {
                                float rb = (lane < 16) ? (u.in.r[bm][g][lane] * rp) : 0.0f;
                                rb += __shfl_xor(rb, 8, 32); rb += __shfl_xor(rb, 4, 32);
                                rb += __shfl_xor(rb, 2, 32); rb += __shfl_xor(rb, 1, 32);
                                dot += __shfl(rb, 0, 32);
                            }
                            const float nm = fmaxf(m_run[bm][g], dot);
                            const float al = (l_run[bm][g] > 0.0f) ? __expf(m_run[bm][g] - nm) : 0.0f;
                            const float pv = __expf(dot - nm);
                            l_run[bm][g] = fmaf(l_run[bm][g], al, pv);
                            m_run[bm][g] = nm;
                            o_acc[bm][g].x = fmaf(pv, vv.x, o_acc[bm][g].x * al);
                            o_acc[bm][g].y = fmaf(pv, vv.y, o_acc[bm][g].y * al);
                            o_acc[bm][g].z = fmaf(pv, vv.z, o_acc[bm][g].z * al);
                            o_acc[bm][g].w = fmaf(pv, vv.w, o_acc[bm][g].w * al);
                        }
                    }
                }
            }
        }
    }
    __syncthreads();

    const int g_id = tid >> 6;
    const int sub = tid & 63;
    for (int bm = 0; bm < mrows; ++bm) {
        const int b = b0 + bm;
#pragma unroll
        for (int g = 0; g < GQA; ++g) {
            *reinterpret_cast<float4*>(&u.o[wave][g][d4]) = o_acc[bm][g];
            if (lane == 0) { s_m[wave][g] = m_run[bm][g]; s_l[wave][g] = l_run[bm][g]; }
        }
        __syncthreads();
        if (g_id < GQA) {
            float gm = -1e30f;
#pragma unroll
            for (int w = 0; w < 8; ++w) if (s_l[w][g_id] > 0.0f) gm = fmaxf(gm, s_m[w][g_id]);
            float gl = 0.0f, o0 = 0.0f, o1 = 0.0f;
            if (gm > -1e25f) {
#pragma unroll
                for (int w = 0; w < 8; ++w) {
                    if (s_l[w][g_id] > 0.0f) {
                        const float wt = __expf(s_m[w][g_id] - gm);
                        gl += s_l[w][g_id] * wt;
                        o0 += u.o[w][g_id][sub] * wt;
                        o1 += u.o[w][g_id][sub + 64] * wt;
                    }
                }
            }
            float* dst = part_out + (((static_cast<size_t>(b) * n_kv_heads + kvh) * n_splits + sp) * GQA + g_id) * 130;
            if (sub == 0) { dst[0] = gm; dst[1] = gl; }
            dst[2 + sub] = o0;
            dst[2 + sub + 64] = o1;
        }
        if (bm + 1 < mrows) __syncthreads();
    }
#else
    (void)Q; (void)r_clip_f16; (void)rel_proj_t_f16; (void)sink_logit; (void)tmeta; (void)pos_arr;
    (void)page_table; (void)max_pages_per_slot; (void)k_pool; (void)v_pool; (void)k_scales; (void)v_scales;
    (void)tree_k_visit; (void)tree_v_visit; (void)part_out;
    (void)B; (void)n_q_heads; (void)n_kv_heads; (void)n_splits; (void)swa_window; (void)swa_ring; (void)max_rel;
#endif
}

// Zero-Loop-Barrier Wave-Private-LDS 16x16x16 FP16 WMMA Shared-KV Split-KV Partials (B=1..8 Decode & Tree Verify!):
// Packs up to BM_Q * GQA <= 16 query heads into ONE 16x16x16 WMMA M-tile (37x fewer ds_bpermute_b32, 256B coalesced KV, 0 spills!):
// Grid: (n_kv_heads = 8, (B + BM_Q - 1) / BM_Q, n_splits), Block: 128 (4 waves, 2 CTAs/CU = 4 CTAs/WGP)
template <bool FP8_KV, bool IS_TREE, int GQA = 3, int BM_Q = 5>
__global__ void __launch_bounds__(128, 2) k_r9700_flash_gqa4_wmma16_part(
    const float* __restrict__ Q,
    const half_t* __restrict__ r_clip_f16,
    const half_t* __restrict__ rel_proj_t_f16,
    const float* __restrict__ sink_logit,
    const strata::inkling2::hip::TreeMetaDev* __restrict__ tmeta,
    const int32_t* __restrict__ slot_ids,
    const int32_t* __restrict__ pos_arr,
    const int32_t* __restrict__ page_table, int max_pages_per_slot,
    const void* __restrict__ k_pool, const void* __restrict__ v_pool,
    const float* __restrict__ k_scales, const float* __restrict__ v_scales,
    const half_t* __restrict__ tree_k_visit, const half_t* __restrict__ tree_v_visit,
    float* __restrict__ part_out,
    int B, int n_q_heads, int n_kv_heads, int n_splits, int swa_window, int swa_ring, int max_rel) {
#if INK_R9700_DEV && INK_HAS_WMMA
    static_assert(BM_Q * GQA <= 16, "BM_Q * GQA must fit in 16 WMMA rows");
    constexpr int LDK = 136;
    constexpr int LDV = 24;
    constexpr int LDP = 16;

    const int kvh = blockIdx.x;
    const int b0 = blockIdx.y * BM_Q;
    const int sp = blockIdx.z;
    if (kvh >= n_kv_heads || b0 >= B || sp >= n_splits) return;

    union SharedWmmaPart {
        struct {
            alignas(16) half_t sQ[16 * LDK];          // 4,352 B
            alignas(16) half_t sR[16][16];            //   512 B
            alignas(16) half_t sKV[4][128 * LDV];     // 24,576 B (K[16*136] then V^T[128*24] per wave)
            alignas(16) half_t sP[4][16 * LDP];       // 2,048 B
            int qp[16];
            uint32_t mask[16];
        } run;
        struct {
            float o[4][8][128];                       // 16,384 B
            float m[4][8];
            float l[4][8];
        } red;
    };
    __shared__ SharedWmmaPart u;

    const int tid = threadIdx.x;
    const int wave = tid >> 5;   // 0..3
    const int lane = tid & 31;
    const int l16 = lane & 15;
    const int hi = lane >> 4;
    const int mrows = min(BM_Q, B - b0);
    const int valid_q = mrows * GQA;
    const float scale = rsqrtf(128.0f);

    // 1. Load Q[valid_q, 128] (scaled by 1/sqrt(128)) + r_clip_f16[valid_q, 16] + qp/mask into LDS
    for (int idx = tid; idx < 16 * 32; idx += 128) {
        const int rq = idx >> 5;
        const int ln = idx & 31;
        half_t* qdst = &u.run.sQ[rq * LDK + ln * 4];
        if (rq < valid_q) {
            const int bm = rq / GQA;
            const int g  = rq - bm * GQA;
            const int qh = kvh * GQA + g;
            const int b  = b0 + bm;
            const float4 qv = *reinterpret_cast<const float4*>(Q + (static_cast<size_t>(b) * n_q_heads + qh) * 128 + ln * 4);
            qdst[0] = static_cast<half_t>(qv.x * scale);
            qdst[1] = static_cast<half_t>(qv.y * scale);
            qdst[2] = static_cast<half_t>(qv.z * scale);
            qdst[3] = static_cast<half_t>(qv.w * scale);
            if (ln < 16) {
                u.run.sR[rq][ln] = (r_clip_f16 != nullptr)
                    ? r_clip_f16[(static_cast<size_t>(b) * n_q_heads + qh) * 16 + ln]
                    : static_cast<half_t>(0.0f);
            }
        } else {
            *reinterpret_cast<uint2*>(qdst) = make_uint2(0u, 0u);
            if (ln < 16) u.run.sR[rq][ln] = static_cast<half_t>(0.0f);
        }
    }
    if (tid < 16) {
        if (tid < valid_q) {
            const int b = b0 + (tid / GQA);
            u.run.qp[tid] = pos_arr[b];
            u.run.mask[tid] = IS_TREE ? tmeta->mask[b] : 0u;
        } else {
            u.run.qp[tid] = 0;
            u.run.mask[tid] = 0u;
        }
    }
    __syncthreads();

    const int slot = IS_TREE ? tmeta->slot : slot_ids[b0];
    const int end_pos_excl = IS_TREE ? tmeta->base_pos : (u.run.qp[0] + 1);
    const int min_q_pos = IS_TREE ? tmeta->base_pos : u.run.qp[0];
    const int k_min = (swa_window > 0 && min_q_pos >= swa_window) ? (min_q_pos - swa_window + 1) : 0;
    const int n_pref = max(0, end_pos_excl - k_min);
    const int chunk = (n_pref + n_splits - 1) / n_splits;
    const int k_start = k_min + sp * chunk;
    const int k_end = min(end_pos_excl, k_start + chunk);

    fv8 o_acc[8];
#pragma unroll
    for (int d = 0; d < 8; ++d) o_acc[d] = fv8_zero();

    float row_max[8];
    float row_sum[8];
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        const int rm = wmma_acc_m(r, lane);
        if (sp == 0 && wave == 0 && rm < valid_q && sink_logit != nullptr) {
            const int bm = rm / GQA;
            const int g  = rm - bm * GQA;
            row_max[r] = sink_logit[static_cast<size_t>(b0 + bm) * n_q_heads + kvh * GQA + g];
            row_sum[r] = 1.0f;
        } else {
            row_max[r] = -1e30f;
            row_sum[r] = 0.0f;
        }
    }

    const int elems = n_kv_heads * 128;
    const int kv_off = kvh * 128;
    const int32_t* pt_row = page_table + slot * max_pages_per_slot;
    half_t* sK_w  = u.run.sKV[wave];
    half_t* sVt_w = u.run.sKV[wave];
    half_t* sP_w  = u.run.sP[wave];
    const int col16 = wmma_acc_n(0, lane);

    // 2. Zero-Cross-Wave-Barrier 4-Wave Stride-64 Prefix KV Loop (each wave processes 16 keys in wave-private LDS!)
    for (int kb = k_start + wave * 16; kb < k_end; kb += 64) {
#pragma unroll
        for (int it = 0; it < 8; ++it) {
            const int idx = it * 32 + lane;
            const int kr = idx >> 4;          // 0..15
            const int d0 = (idx & 15) * 8;    // 0..120 (16 lanes x 16B = 256B coalesced per key!)
            const int kp = kb + kr;
            half_t* kdst = &sK_w[kr * LDK + d0];
            if (kp < k_end) {
                const int ring_p = (swa_window > 0) ? (kp % swa_ring) : kp;
                const int phys = pt_row[ring_p >> 6];
                const size_t tok_base = static_cast<size_t>(phys) * 64u + static_cast<size_t>(ring_p & 63);
                const size_t base = tok_base * elems + kv_off + d0;
                if constexpr (FP8_KV) {
                    const float ks = k_scales ? k_scales[tok_base] : 1.0f;
                    const uint2 kw = *reinterpret_cast<const uint2*>(static_cast<const uint8_t*>(k_pool) + base);
                    kdst[0] = static_cast<half_t>(e4m3fn_to_f32(static_cast<uint8_t>(kw.x & 0xFFu)) * ks);
                    kdst[1] = static_cast<half_t>(e4m3fn_to_f32(static_cast<uint8_t>((kw.x >> 8) & 0xFFu)) * ks);
                    kdst[2] = static_cast<half_t>(e4m3fn_to_f32(static_cast<uint8_t>((kw.x >> 16) & 0xFFu)) * ks);
                    kdst[3] = static_cast<half_t>(e4m3fn_to_f32(static_cast<uint8_t>((kw.x >> 24) & 0xFFu)) * ks);
                    kdst[4] = static_cast<half_t>(e4m3fn_to_f32(static_cast<uint8_t>(kw.y & 0xFFu)) * ks);
                    kdst[5] = static_cast<half_t>(e4m3fn_to_f32(static_cast<uint8_t>((kw.y >> 8) & 0xFFu)) * ks);
                    kdst[6] = static_cast<half_t>(e4m3fn_to_f32(static_cast<uint8_t>((kw.y >> 16) & 0xFFu)) * ks);
                    kdst[7] = static_cast<half_t>(e4m3fn_to_f32(static_cast<uint8_t>((kw.y >> 24) & 0xFFu)) * ks);
                } else {
                    *reinterpret_cast<uint4*>(kdst) = *reinterpret_cast<const uint4*>(static_cast<const half_t*>(k_pool) + base);
                }
            } else {
                *reinterpret_cast<uint4*>(kdst) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");

        fv8 s_acc = fv8_zero();
#pragma unroll
        for (int d = 0; d < 8; ++d) {
            wmma_h_t q_f = wmma_ld_h(&u.run.sQ[l16 * LDK + d * 16], hi);
            wmma_h_t k_f = wmma_ld_h(&sK_w[l16 * LDK + d * 16], hi);
            s_acc = wmma_f16(q_f, k_f, s_acc);
        }

        const int kp_lane = kb + col16;
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int rm = wmma_acc_m(r, lane);
            float sv = -1e30f;
            if (rm < valid_q && kp_lane < k_end) {
                const int dist = u.run.qp[rm] - kp_lane;
                if (dist >= 0 && (swa_window <= 0 || dist < swa_window)) {
                    float val = s_acc[r];
                    if (rel_proj_t_f16 != nullptr && dist < max_rel) {
                        const uint4 rv0 = *reinterpret_cast<const uint4*>(&u.run.sR[rm][0]);
                        const uint4 rv1 = *reinterpret_cast<const uint4*>(&u.run.sR[rm][8]);
                        const uint4 pv0 = *reinterpret_cast<const uint4*>(rel_proj_t_f16 + static_cast<size_t>(dist) * 16);
                        const uint4 pv1 = *reinterpret_cast<const uint4*>(rel_proj_t_f16 + static_cast<size_t>(dist) * 16 + 8);
                        float rb = fdot2_f32(rv0.x, pv0.x, 0.0f);
                        rb = fdot2_f32(rv0.y, pv0.y, rb);
                        rb = fdot2_f32(rv0.z, pv0.z, rb);
                        rb = fdot2_f32(rv0.w, pv0.w, rb);
                        rb = fdot2_f32(rv1.x, pv1.x, rb);
                        rb = fdot2_f32(rv1.y, pv1.y, rb);
                        rb = fdot2_f32(rv1.z, pv1.z, rb);
                        val += fdot2_f32(rv1.w, pv1.w, rb);
                    }
                    sv = val;
                }
            }
            float lmax = sv;
            lmax = fmaxf(lmax, __shfl_xor(lmax, 8, 32));
            lmax = fmaxf(lmax, __shfl_xor(lmax, 4, 32));
            lmax = fmaxf(lmax, __shfl_xor(lmax, 2, 32));
            lmax = fmaxf(lmax, __shfl_xor(lmax, 1, 32));

            const float nm = fmaxf(row_max[r], lmax);
            const float alpha = (row_sum[r] > 0.0f) ? __expf(row_max[r] - nm) : 0.0f;
#pragma unroll
            for (int d = 0; d < 8; ++d) o_acc[d][r] *= alpha;
            row_sum[r] *= alpha;
            row_max[r] = nm;

            const float pv = (sv > -1e20f) ? __expf(sv - nm) : 0.0f;
            sP_w[rm * LDP + col16] = static_cast<half_t>(pv);
            float lsum = pv;
            lsum += __shfl_xor(lsum, 8, 32);
            lsum += __shfl_xor(lsum, 4, 32);
            lsum += __shfl_xor(lsum, 2, 32);
            lsum += __shfl_xor(lsum, 1, 32);
            row_sum[r] += lsum;
        }
        asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");

#pragma unroll
        for (int it = 0; it < 8; ++it) {
            const int idx = it * 32 + lane;
            const int kr = idx >> 4;
            const int d0 = (idx & 15) * 8;
            const int kp = kb + kr;
            if (kp < k_end) {
                const int ring_p = (swa_window > 0) ? (kp % swa_ring) : kp;
                const int phys = pt_row[ring_p >> 6];
                const size_t tok_base = static_cast<size_t>(phys) * 64u + static_cast<size_t>(ring_p & 63);
                const size_t base = tok_base * elems + kv_off + d0;
                if constexpr (FP8_KV) {
                    const float vs = v_scales ? v_scales[tok_base] : 1.0f;
                    const uint2 vw = *reinterpret_cast<const uint2*>(static_cast<const uint8_t*>(v_pool) + base);
                    sVt_w[(d0 + 0) * LDV + kr] = static_cast<half_t>(e4m3fn_to_f32(static_cast<uint8_t>(vw.x & 0xFFu)) * vs);
                    sVt_w[(d0 + 1) * LDV + kr] = static_cast<half_t>(e4m3fn_to_f32(static_cast<uint8_t>((vw.x >> 8) & 0xFFu)) * vs);
                    sVt_w[(d0 + 2) * LDV + kr] = static_cast<half_t>(e4m3fn_to_f32(static_cast<uint8_t>((vw.x >> 16) & 0xFFu)) * vs);
                    sVt_w[(d0 + 3) * LDV + kr] = static_cast<half_t>(e4m3fn_to_f32(static_cast<uint8_t>((vw.x >> 24) & 0xFFu)) * vs);
                    sVt_w[(d0 + 4) * LDV + kr] = static_cast<half_t>(e4m3fn_to_f32(static_cast<uint8_t>(vw.y & 0xFFu)) * vs);
                    sVt_w[(d0 + 5) * LDV + kr] = static_cast<half_t>(e4m3fn_to_f32(static_cast<uint8_t>((vw.y >> 8) & 0xFFu)) * vs);
                    sVt_w[(d0 + 6) * LDV + kr] = static_cast<half_t>(e4m3fn_to_f32(static_cast<uint8_t>((vw.y >> 16) & 0xFFu)) * vs);
                    sVt_w[(d0 + 7) * LDV + kr] = static_cast<half_t>(e4m3fn_to_f32(static_cast<uint8_t>((vw.y >> 24) & 0xFFu)) * vs);
                } else {
                    const uint4 vw = *reinterpret_cast<const uint4*>(static_cast<const half_t*>(v_pool) + base);
                    const hv2 v01 = __builtin_bit_cast(hv2, vw.x);
                    const hv2 v23 = __builtin_bit_cast(hv2, vw.y);
                    const hv2 v45 = __builtin_bit_cast(hv2, vw.z);
                    const hv2 v67 = __builtin_bit_cast(hv2, vw.w);
                    sVt_w[(d0 + 0) * LDV + kr] = v01[0];
                    sVt_w[(d0 + 1) * LDV + kr] = v01[1];
                    sVt_w[(d0 + 2) * LDV + kr] = v23[0];
                    sVt_w[(d0 + 3) * LDV + kr] = v23[1];
                    sVt_w[(d0 + 4) * LDV + kr] = v45[0];
                    sVt_w[(d0 + 5) * LDV + kr] = v45[1];
                    sVt_w[(d0 + 6) * LDV + kr] = v67[0];
                    sVt_w[(d0 + 7) * LDV + kr] = v67[1];
                }
            } else {
#pragma unroll
                for (int j = 0; j < 8; ++j) sVt_w[(d0 + j) * LDV + kr] = static_cast<half_t>(0.0f);
            }
        }
        asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");

        wmma_h_t p_f = wmma_ld_h(&sP_w[l16 * LDP], hi);
#pragma unroll
        for (int d = 0; d < 8; ++d) {
            wmma_h_t v_f = wmma_ld_h(&sVt_w[(d * 16 + l16) * LDV], hi);
            o_acc[d] = wmma_f16(p_f, v_f, o_acc[d]);
        }
        asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
    }

    // 3. Intra-tree keys [0 .. b0 + mrows - 1] via WMMA-16 on sp == 0, wave == 0
    if constexpr (IS_TREE) {
        if (sp == 0 && wave == 0) {
            const int max_b = b0 + mrows - 1;
            for (int tb = 0; tb <= max_b; tb += 16) {
#pragma unroll
                for (int it = 0; it < 8; ++it) {
                    const int idx = it * 32 + lane;
                    const int kr = idx >> 4;
                    const int d0 = (idx & 15) * 8;
                    const int tn = tb + kr;
                    half_t* kdst = &sK_w[kr * LDK + d0];
                    if (tn <= max_b) {
                        *reinterpret_cast<uint4*>(kdst) = *reinterpret_cast<const uint4*>(tree_k_visit + static_cast<size_t>(tn) * elems + kv_off + d0);
                    } else {
                        *reinterpret_cast<uint4*>(kdst) = make_uint4(0u, 0u, 0u, 0u);
                    }
                }
                asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");

                fv8 s_acc = fv8_zero();
#pragma unroll
                for (int d = 0; d < 8; ++d) {
                    wmma_h_t q_f = wmma_ld_h(&u.run.sQ[l16 * LDK + d * 16], hi);
                    wmma_h_t k_f = wmma_ld_h(&sK_w[l16 * LDK + d * 16], hi);
                    s_acc = wmma_f16(q_f, k_f, s_acc);
                }

                const int tn_lane = tb + col16;
                const int kp_lane = (tn_lane <= max_b) ? pos_arr[tn_lane] : 0;
#pragma unroll
                for (int r = 0; r < 8; ++r) {
                    const int rm = wmma_acc_m(r, lane);
                    const int b_q = b0 + (rm / GQA);
                    float sv = -1e30f;
                    if (rm < valid_q && tn_lane <= max_b && tn_lane <= b_q && tn_lane < 32 && (u.run.mask[rm] & (1u << tn_lane)) != 0u) {
                        const int dist = u.run.qp[rm] - kp_lane;
                        if (dist >= 0 && (swa_window <= 0 || dist < swa_window)) {
                            float val = s_acc[r];
                            if (rel_proj_t_f16 != nullptr && dist < max_rel) {
                                const uint4 rv0 = *reinterpret_cast<const uint4*>(&u.run.sR[rm][0]);
                                const uint4 rv1 = *reinterpret_cast<const uint4*>(&u.run.sR[rm][8]);
                                const uint4 pv0 = *reinterpret_cast<const uint4*>(rel_proj_t_f16 + static_cast<size_t>(dist) * 16);
                                const uint4 pv1 = *reinterpret_cast<const uint4*>(rel_proj_t_f16 + static_cast<size_t>(dist) * 16 + 8);
                                float rb = fdot2_f32(rv0.x, pv0.x, 0.0f);
                                rb = fdot2_f32(rv0.y, pv0.y, rb);
                                rb = fdot2_f32(rv0.z, pv0.z, rb);
                                rb = fdot2_f32(rv0.w, pv0.w, rb);
                                rb = fdot2_f32(rv1.x, pv1.x, rb);
                                rb = fdot2_f32(rv1.y, pv1.y, rb);
                                rb = fdot2_f32(rv1.z, pv1.z, rb);
                                val += fdot2_f32(rv1.w, pv1.w, rb);
                            }
                            sv = val;
                        }
                    }
                    float lmax = sv;
                    lmax = fmaxf(lmax, __shfl_xor(lmax, 8, 32));
                    lmax = fmaxf(lmax, __shfl_xor(lmax, 4, 32));
                    lmax = fmaxf(lmax, __shfl_xor(lmax, 2, 32));
                    lmax = fmaxf(lmax, __shfl_xor(lmax, 1, 32));

                    const float nm = fmaxf(row_max[r], lmax);
                    const float alpha = (row_sum[r] > 0.0f) ? __expf(row_max[r] - nm) : 0.0f;
#pragma unroll
                    for (int d = 0; d < 8; ++d) o_acc[d][r] *= alpha;
                    row_sum[r] *= alpha;
                    row_max[r] = nm;

                    const float pv = (sv > -1e20f) ? __expf(sv - nm) : 0.0f;
                    sP_w[rm * LDP + col16] = static_cast<half_t>(pv);
                    float lsum = pv;
                    lsum += __shfl_xor(lsum, 8, 32);
                    lsum += __shfl_xor(lsum, 4, 32);
                    lsum += __shfl_xor(lsum, 2, 32);
                    lsum += __shfl_xor(lsum, 1, 32);
                    row_sum[r] += lsum;
                }
                asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");

#pragma unroll
                for (int it = 0; it < 8; ++it) {
                    const int idx = it * 32 + lane;
                    const int kr = idx >> 4;
                    const int d0 = (idx & 15) * 8;
                    const int tn = tb + kr;
                    if (tn <= max_b) {
                        const uint4 vw = *reinterpret_cast<const uint4*>(tree_v_visit + static_cast<size_t>(tn) * elems + kv_off + d0);
                        const hv2 v01 = __builtin_bit_cast(hv2, vw.x);
                        const hv2 v23 = __builtin_bit_cast(hv2, vw.y);
                        const hv2 v45 = __builtin_bit_cast(hv2, vw.z);
                        const hv2 v67 = __builtin_bit_cast(hv2, vw.w);
                        sVt_w[(d0 + 0) * LDV + kr] = v01[0];
                        sVt_w[(d0 + 1) * LDV + kr] = v01[1];
                        sVt_w[(d0 + 2) * LDV + kr] = v23[0];
                        sVt_w[(d0 + 3) * LDV + kr] = v23[1];
                        sVt_w[(d0 + 4) * LDV + kr] = v45[0];
                        sVt_w[(d0 + 5) * LDV + kr] = v45[1];
                        sVt_w[(d0 + 6) * LDV + kr] = v67[0];
                        sVt_w[(d0 + 7) * LDV + kr] = v67[1];
                    } else {
#pragma unroll
                        for (int j = 0; j < 8; ++j) sVt_w[(d0 + j) * LDV + kr] = static_cast<half_t>(0.0f);
                    }
                }
                asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");

                wmma_h_t p_f = wmma_ld_h(&sP_w[l16 * LDP], hi);
#pragma unroll
                for (int d = 0; d < 8; ++d) {
                    wmma_h_t v_f = wmma_ld_h(&sVt_w[(d * 16 + l16) * LDV], hi);
                    o_acc[d] = wmma_f16(p_f, v_f, o_acc[d]);
                }
                asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
            }
        }
    }
    __syncthreads();

    // 4. Reduce across 4 waves into part_out [B, n_kv_heads, n_splits, GQA, 130]
    for (int pass = 0; pass < valid_q; pass += 8) {
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int rm = wmma_acc_m(r, lane);
            const int loc = rm - pass;
            if (loc >= 0 && loc < 8) {
                if (col16 == 0) {
                    u.red.m[wave][loc] = row_max[r];
                    u.red.l[wave][loc] = row_sum[r];
                }
#pragma unroll
                for (int d = 0; d < 8; ++d) {
                    u.red.o[wave][loc][d * 16 + col16] = o_acc[d][r];
                }
            }
        }
        __syncthreads();

        const int n_loc = min(8, valid_q - pass);
        for (int loc = 0; loc < n_loc; ++loc) {
            const int rq = pass + loc;
            const int bm = rq / GQA;
            const int g  = rq - bm * GQA;
            const int b  = b0 + bm;
            float gm = -1e30f;
#pragma unroll
            for (int w = 0; w < 4; ++w) if (u.red.l[w][loc] > 0.0f) gm = fmaxf(gm, u.red.m[w][loc]);
            float gl = 0.0f, go = 0.0f;
            if (gm > -1e25f) {
#pragma unroll
                for (int w = 0; w < 4; ++w) {
                    if (u.red.l[w][loc] > 0.0f) {
                        const float wt = __expf(u.red.m[w][loc] - gm);
                        gl += u.red.l[w][loc] * wt;
                        go += u.red.o[w][loc][tid] * wt;
                    }
                }
            }
            float* dst = part_out + (((static_cast<size_t>(b) * n_kv_heads + kvh) * n_splits + sp) * GQA + g) * 130;
            if (tid == 0) { dst[0] = gm; dst[1] = gl; }
            dst[2 + tid] = go;
        }
        if (pass + 8 < valid_q) __syncthreads();
    }
#else
    (void)Q; (void)r_clip_f16; (void)rel_proj_t_f16; (void)sink_logit; (void)tmeta; (void)slot_ids; (void)pos_arr;
    (void)page_table; (void)max_pages_per_slot; (void)k_pool; (void)v_pool; (void)k_scales; (void)v_scales;
    (void)tree_k_visit; (void)tree_v_visit; (void)part_out;
    (void)B; (void)n_q_heads; (void)n_kv_heads; (void)n_splits; (void)swa_window; (void)swa_ring; (void)max_rel;
#endif
}

// Tree Verify QRKV Norm+Clip + r_clip_f16 + Direct Tree KV Store (ZERO sc_rel_bias_!)
// Grid: (2 * n_head + 2 * n_kv, B), Block: 128
__global__ void __launch_bounds__(128) k_r9700_qrkv_treestore_rclip(
    float* __restrict__ Q,
    const float* __restrict__ q_sc, int q_sc_stride,
    const float* __restrict__ R_in,
    const float* __restrict__ r_sc, int r_sc_stride,
    half_t* __restrict__ r_clip_f16,
    const float* __restrict__ K_in,
    const float* __restrict__ V_in,
    const int32_t* __restrict__ pos_arr,
    half_t* __restrict__ tree_k_visit,
    half_t* __restrict__ tree_v_visit,
    bool apply_tau, float qk_clip, float rel_clip, float rms_eps,
    int B, int n_head, int n_kv, int head_dim, int d_rel) {
#if INK_R9700_DEV
    const int bx = blockIdx.x;
    const int b = blockIdx.y;
    if (b >= B) return;
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    __shared__ float s_wave[4];
    __shared__ float s_fac;

    const int cur_pos = pos_arr[b];
    if (bx < n_head) {
        float* xv = Q + (static_cast<size_t>(b) * n_head + bx) * head_dim;
        const float* sc = q_sc + static_cast<size_t>(bx) * q_sc_stride;
        const float v = (tid < head_dim) ? (xv[tid] * sc[tid]) : 0.0f;
        const float ss = wave32_sum(v * v);
        if (lane == 0) s_wave[wave] = ss;
        __syncthreads();
        if (tid == 0) {
            float fac = fminf(1.0f, qk_clip / (sqrtf(s_wave[0] + s_wave[1] + s_wave[2] + s_wave[3]) + 1e-6f));
            if (apply_tau) {
                const float r = static_cast<float>(cur_pos + 1) / static_cast<float>(strata::inkling2::hip::kLogScaleFloor);
                fac *= (1.0f + strata::inkling2::hip::kLogScaleAlpha * logf(fmaxf(1.0f, r)));
            }
            s_fac = fac;
        }
        __syncthreads();
        if (tid < head_dim) xv[tid] = v * s_fac;
    } else if (bx < 2 * n_head) {
        if (tid < 32) {
            const int h = bx - n_head;
            const float* xv = R_in + (static_cast<size_t>(b) * n_head + h) * d_rel;
            const float* sc = r_sc + static_cast<size_t>(h) * r_sc_stride;
            const float v = (tid < d_rel) ? (xv[tid] * sc[tid]) : 0.0f;
            const float tot = wave32_sum(v * v);
            float fac = fminf(1.0f, rel_clip / (sqrtf(tot) + 1e-6f));
            if (apply_tau) {
                const float r = static_cast<float>(cur_pos + 1) / static_cast<float>(strata::inkling2::hip::kLogScaleFloor);
                fac *= (1.0f + strata::inkling2::hip::kLogScaleAlpha * logf(fmaxf(1.0f, r)));
            }
            if (tid < 16) {
                r_clip_f16[(static_cast<size_t>(b) * n_head + h) * 16 + tid] =
                    (tid < d_rel) ? static_cast<half_t>(v * fac) : static_cast<half_t>(0.0f);
            }
        }
    } else if (bx < 2 * n_head + n_kv) {
        const int h = bx - 2 * n_head;
        const float* xv = K_in + (static_cast<size_t>(b) * n_kv + h) * head_dim;
        const float v = (tid < head_dim) ? xv[tid] : 0.0f;
        const float ss = wave32_sum(v * v);
        if (lane == 0) s_wave[wave] = ss;
        __syncthreads();
        if (tid == 0) s_fac = fminf(1.0f, qk_clip / (sqrtf(s_wave[0] + s_wave[1] + s_wave[2] + s_wave[3]) + 1e-6f));
        __syncthreads();
        if (tid < head_dim) tree_k_visit[(static_cast<size_t>(b) * n_kv + h) * head_dim + tid] = static_cast<half_t>(v * s_fac);
    } else {
        const int h = bx - 2 * n_head - n_kv;
        if (h >= n_kv) return;
        const float* xv = V_in + (static_cast<size_t>(b) * n_kv + h) * head_dim;
        const float v = (tid < head_dim) ? xv[tid] : 0.0f;
        const float ss = wave32_sum(v * v);
        if (lane == 0) s_wave[wave] = ss;
        __syncthreads();
        if (tid == 0) s_fac = rsqrtf((s_wave[0] + s_wave[1] + s_wave[2] + s_wave[3]) / static_cast<float>(head_dim) + rms_eps);
        __syncthreads();
        if (tid < head_dim) tree_v_visit[(static_cast<size_t>(b) * n_kv + h) * head_dim + tid] = static_cast<half_t>(v * s_fac);
    }
#else
    (void)Q; (void)q_sc; (void)q_sc_stride; (void)R_in; (void)r_sc; (void)r_sc_stride; (void)r_clip_f16;
    (void)K_in; (void)V_in; (void)pos_arr; (void)tree_k_visit; (void)tree_v_visit;
    (void)apply_tau; (void)qk_clip; (void)rel_clip; (void)rms_eps;
    (void)B; (void)n_head; (void)n_kv; (void)head_dim; (void)d_rel;
#endif
}

// GQA-3 / GQA-4 Shared-KV Tree Attention Split-KV Partials (GQA-fold less KV DRAM during post-4K/32K DFlash 2 verify!)
// Grid: (n_kv_heads = 8, B, n_splits), Block: 256
template <bool FP8_KV, int GQA = 4>
__global__ void __launch_bounds__(256, 2) k_r9700_flash_gqa4_tree_part(
    const float* __restrict__ Q,
    const half_t* __restrict__ r_clip_f16,
    const half_t* __restrict__ rel_proj_t_f16,
    const float* __restrict__ sink_logit,
    const strata::inkling2::hip::TreeMetaDev* __restrict__ tmeta,
    const int32_t* __restrict__ pos_arr,
    const int32_t* __restrict__ page_table, int max_pages_per_slot,
    const void* __restrict__ k_pool, const void* __restrict__ v_pool,
    const float* __restrict__ k_scales, const float* __restrict__ v_scales,
    const half_t* __restrict__ tree_k_visit, const half_t* __restrict__ tree_v_visit,
    float* __restrict__ part_out,
    int B, int n_q_heads, int n_kv_heads, int n_splits, int swa_window, int swa_ring, int max_rel) {
#if INK_R9700_DEV
    const int kvh = blockIdx.x;
    const int b = blockIdx.y;
    const int sp = blockIdx.z;
    if (kvh >= n_kv_heads || b >= B || sp >= n_splits) return;

    __shared__ float s_o[8][GQA][128];
    __shared__ float s_m[8][GQA];
    __shared__ float s_l[8][GQA];

    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int d4 = lane * 4;
    const int slot = tmeta->slot;
    const int base_pos = tmeta->base_pos;
    const int qp = pos_arr[b];
    const uint32_t mask = tmeta->mask[b];

    const int k_min = (swa_window > 0 && qp >= swa_window) ? (qp - swa_window + 1) : 0;
    const int n_pref = max(0, base_pos - k_min);
    const int chunk = (n_pref + n_splits - 1) / n_splits;
    const int k_start = k_min + sp * chunk;
    const int k_end = min(base_pos, k_start + chunk);

    const float scale = rsqrtf(128.0f);
    float4 q_reg[GQA];
    float r_reg[GQA];
#pragma unroll
    for (int g = 0; g < GQA; ++g) {
        const int qh = kvh * GQA + g;
        const float4 qv = *reinterpret_cast<const float4*>(Q + (static_cast<size_t>(b) * n_q_heads + qh) * 128 + d4);
        q_reg[g] = make_float4(qv.x * scale, qv.y * scale, qv.z * scale, qv.w * scale);
        r_reg[g] = (r_clip_f16 != nullptr && lane < 16)
            ? static_cast<float>(r_clip_f16[(static_cast<size_t>(b) * n_q_heads + qh) * 16 + lane])
            : 0.0f;
    }

    float m_run[GQA], l_run[GQA];
    float4 o_acc[GQA];
#pragma unroll
    for (int g = 0; g < GQA; ++g) {
        if (sp == 0 && wave == 0 && sink_logit != nullptr) {
            m_run[g] = sink_logit[static_cast<size_t>(b) * n_q_heads + kvh * GQA + g];
            l_run[g] = 1.0f;
        } else {
            m_run[g] = -1e30f;
            l_run[g] = 0.0f;
        }
        o_acc[g] = make_float4(0, 0, 0, 0);
    }

    const int elems = n_kv_heads * 128;
    const int kv_off = kvh * 128 + d4;
    const int32_t* pt_row = page_table + slot * max_pages_per_slot;

    auto step_kv = [&](const float4& kv, const float4& vv, int kp) {
        const int dist = qp - kp;
        float rp = 0.0f;
        if (rel_proj_t_f16 != nullptr && dist >= 0 && dist < max_rel && lane < 16) {
            rp = static_cast<float>(rel_proj_t_f16[static_cast<size_t>(dist) * 16 + lane]);
        }
#pragma unroll
        for (int g = 0; g < GQA; ++g) {
            float dot = q_reg[g].x * kv.x + q_reg[g].y * kv.y + q_reg[g].z * kv.z + q_reg[g].w * kv.w;
            dot = wave32_sum(dot);
            if (rel_proj_t_f16 != nullptr && dist >= 0 && dist < max_rel) {
                float rb = r_reg[g] * rp;
                rb += __shfl_xor(rb, 8, 32);
                rb += __shfl_xor(rb, 4, 32);
                rb += __shfl_xor(rb, 2, 32);
                rb += __shfl_xor(rb, 1, 32);
                dot += __shfl(rb, 0, 32);
            }
            const float nm = fmaxf(m_run[g], dot);
            const float al = (l_run[g] > 0.0f) ? __expf(m_run[g] - nm) : 0.0f;
            const float pv = __expf(dot - nm);
            l_run[g] = l_run[g] * al + pv;
            m_run[g] = nm;
            o_acc[g].x = fmaf(pv, vv.x, o_acc[g].x * al);
            o_acc[g].y = fmaf(pv, vv.y, o_acc[g].y * al);
            o_acc[g].z = fmaf(pv, vv.z, o_acc[g].z * al);
            o_acc[g].w = fmaf(pv, vv.w, o_acc[g].w * al);
        }
    };

    for (int kp = k_start + wave; kp < k_end; kp += 8) {
        const int ring_p = (swa_window > 0) ? (kp % swa_ring) : kp;
        const int phys = pt_row[ring_p >> 6];
        const size_t tok_base = static_cast<size_t>(phys) * 64 + (ring_p & 63);
        const size_t base = tok_base * elems + kv_off;
        float4 kv, vv;
        if constexpr (FP8_KV) {
            const float ks = k_scales ? k_scales[tok_base] : 1.0f;
            const float vs = v_scales ? v_scales[tok_base] : 1.0f;
            const uint32_t kw = *reinterpret_cast<const uint32_t*>(static_cast<const uint8_t*>(k_pool) + base);
            const uint32_t vw = *reinterpret_cast<const uint32_t*>(static_cast<const uint8_t*>(v_pool) + base);
            kv = make_float4(e4m3fn_to_f32(static_cast<uint8_t>(kw & 0xFFu)) * ks,
                             e4m3fn_to_f32(static_cast<uint8_t>((kw >> 8) & 0xFFu)) * ks,
                             e4m3fn_to_f32(static_cast<uint8_t>((kw >> 16) & 0xFFu)) * ks,
                             e4m3fn_to_f32(static_cast<uint8_t>((kw >> 24) & 0xFFu)) * ks);
            vv = make_float4(e4m3fn_to_f32(static_cast<uint8_t>(vw & 0xFFu)) * vs,
                             e4m3fn_to_f32(static_cast<uint8_t>((vw >> 8) & 0xFFu)) * vs,
                             e4m3fn_to_f32(static_cast<uint8_t>((vw >> 16) & 0xFFu)) * vs,
                             e4m3fn_to_f32(static_cast<uint8_t>((vw >> 24) & 0xFFu)) * vs);
        } else {
            const uint2 kw = *reinterpret_cast<const uint2*>(static_cast<const half_t*>(k_pool) + base);
            const uint2 vw = *reinterpret_cast<const uint2*>(static_cast<const half_t*>(v_pool) + base);
            const hv2 kh0 = __builtin_bit_cast(hv2, kw.x), kh1 = __builtin_bit_cast(hv2, kw.y);
            const hv2 vh0 = __builtin_bit_cast(hv2, vw.x), vh1 = __builtin_bit_cast(hv2, vw.y);
            kv = make_float4(static_cast<float>(kh0[0]), static_cast<float>(kh0[1]),
                             static_cast<float>(kh1[0]), static_cast<float>(kh1[1]));
            vv = make_float4(static_cast<float>(vh0[0]), static_cast<float>(vh0[1]),
                             static_cast<float>(vh1[0]), static_cast<float>(vh1[1]));
        }
        step_kv(kv, vv, kp);
    }

    // Split 0 also attends to tree ancestors in tree_k_visit / tree_v_visit!
    if (sp == 0) {
        for (int tn = wave; tn <= b; tn += 8) {
            if ((mask & (1u << tn)) == 0u) continue;
            const int kp = pos_arr[tn];
            if (swa_window > 0 && (qp - kp) >= swa_window) continue;
            const size_t tbase = static_cast<size_t>(tn) * elems + kv_off;
            const uint2 kw = *reinterpret_cast<const uint2*>(tree_k_visit + tbase);
            const uint2 vw = *reinterpret_cast<const uint2*>(tree_v_visit + tbase);
            const hv2 kh0 = __builtin_bit_cast(hv2, kw.x), kh1 = __builtin_bit_cast(hv2, kw.y);
            const hv2 vh0 = __builtin_bit_cast(hv2, vw.x), vh1 = __builtin_bit_cast(hv2, vw.y);
            const float4 kv = make_float4(static_cast<float>(kh0[0]), static_cast<float>(kh0[1]),
                                          static_cast<float>(kh1[0]), static_cast<float>(kh1[1]));
            const float4 vv = make_float4(static_cast<float>(vh0[0]), static_cast<float>(vh0[1]),
                                          static_cast<float>(vh1[0]), static_cast<float>(vh1[1]));
            step_kv(kv, vv, kp);
        }
    }

#pragma unroll
    for (int g = 0; g < GQA; ++g) {
        *reinterpret_cast<float4*>(&s_o[wave][g][d4]) = o_acc[g];
        if (lane == 0) { s_m[wave][g] = m_run[g]; s_l[wave][g] = l_run[g]; }
    }
    __syncthreads();

    const int g_id = tid >> 6;
    const int sub = tid & 63;
    if (g_id < GQA) {
        float gm = -1e30f;
#pragma unroll
        for (int w = 0; w < 8; ++w) if (s_l[w][g_id] > 0.0f) gm = fmaxf(gm, s_m[w][g_id]);
        float gl = 0.0f, o0 = 0.0f, o1 = 0.0f;
        if (gm > -1e25f) {
#pragma unroll
            for (int w = 0; w < 8; ++w) {
                if (s_l[w][g_id] > 0.0f) {
                    const float wt = __expf(s_m[w][g_id] - gm);
                    gl += s_l[w][g_id] * wt;
                    o0 += s_o[w][g_id][sub] * wt;
                    o1 += s_o[w][g_id][sub + 64] * wt;
                }
            }
        }
        float* dst = part_out + (((static_cast<size_t>(b) * n_kv_heads + kvh) * n_splits + sp) * GQA + g_id) * 130;
        if (sub == 0) { dst[0] = gm; dst[1] = gl; }
        dst[2 + sub] = o0;
        dst[2 + sub + 64] = o1;
    }
#else
    (void)Q; (void)r_clip_f16; (void)rel_proj_t_f16; (void)sink_logit; (void)tmeta; (void)pos_arr;
    (void)page_table; (void)max_pages_per_slot; (void)k_pool; (void)v_pool; (void)k_scales; (void)v_scales;
    (void)tree_k_visit; (void)tree_v_visit; (void)part_out;
    (void)B; (void)n_q_heads; (void)n_kv_heads; (void)n_splits; (void)swa_window; (void)swa_ring; (void)max_rel;
#endif
}

// =================================================================================================
// 4. Register-Perm SF4 Direct MoE (B=1) & Hybrid K-Coalesced Active-Expert MoE (B=2..256)
// =================================================================================================

// 10-instruction register v_perm_b32 unpacker: 8 packed E2M1 nibbles -> 8 exact signed int8 (2 * E2M1)!
__device__ __forceinline__ void sf4_u32_to_i8x8_perm(uint32_t raw4, uint32_t& lo4, uint32_t& hi4) {
#if INK_R9700_DEV
    constexpr uint32_t kPosLo = 0x03020100u, kPosHi = 0x0C080604u;
    constexpr uint32_t kNegLo = 0xFDFEFF00u, kNegHi = 0xF4F8FAFCu;
    const uint32_t ev = raw4 & 0x0F0F0F0Fu;
    const uint32_t od = (raw4 >> 4) & 0x0F0F0F0Fu;
    const uint32_t em = ev & 0x07070707u;
    const uint32_t om = od & 0x07070707u;
    const uint32_t ep = __builtin_amdgcn_perm(kPosHi, kPosLo, em);
    const uint32_t en = __builtin_amdgcn_perm(kNegHi, kNegLo, em);
    const uint32_t ev_i8 = __builtin_amdgcn_perm(en, ep, 0x03020100u | ((ev & 0x08080808u) >> 1));
    const uint32_t op = __builtin_amdgcn_perm(kPosHi, kPosLo, om);
    const uint32_t on = __builtin_amdgcn_perm(kNegHi, kNegLo, om);
    const uint32_t od_i8 = __builtin_amdgcn_perm(on, op, 0x03020100u | ((od & 0x08080808u) >> 1));
    lo4 = __builtin_amdgcn_perm(od_i8, ev_i8, 0x05010400u);
    hi4 = __builtin_amdgcn_perm(od_i8, ev_i8, 0x07030602u);
#else
    (void)raw4; lo4 = hi4 = 0u;
#endif
}

// Decode a single weight at column `col` in exact FP32 (used for exact Col-2027 outlier bypass!)
__device__ __forceinline__ float decode_exp_col_f32(
    const GpuExpertDesc& desc, bool is_w13, int row, int col, int K, int N) {
#if INK_R9700_DEV
    const uint8_t code = is_w13 ? desc.gu_code : desc.dn_code;
    if (code == strata::inkling2::hip::CODE_SF4) {
        const float* hdr = reinterpret_cast<const float*>(desc.body);
        const float outer = is_w13 ? (hdr[0] / hdr[1]) : (hdr[2] / hdr[3]);
        const uint8_t* p = desc.body + (is_w13 ? 16u : desc.dn_offset);
        const uint8_t* s = p + static_cast<size_t>(N) * (K >> 1);
        const uint8_t byte_v = p[static_cast<size_t>(row) * (K >> 1) + (col >> 1)];
        const uint32_t nib = (col & 1) ? (byte_v >> 4) : (byte_v & 15u);
        const float sc = e4m3fn_to_f32(s[static_cast<size_t>(row) * (K >> 4) + (col >> 4)]);
        return strata::inkling2::hip::sf4_e2m1_f32(nib) * sc * outer;
    } else {
        const uint8_t* w = desc.body + (is_w13 ? 0u : desc.dn_offset);
        const uint8_t* s = w + static_cast<size_t>(N) * K;
        return e4m3fn_to_f32(w[static_cast<size_t>(row) * K + col]) *
               ue8m0_to_f32(s[static_cast<size_t>(row) * (K >> 5) + (col >> 5)]);
    }
#else
    (void)desc; (void)is_w13; (void)row; (void)col; (void)K; (void)N;
    return 0.0f;
#endif
}

// Direct B=1..6 MoE w13: 32 sub-warps of 8 lanes (16 inter pairs = 32 w13 rows per CTA, nb32=72 -> 9 EXACT iters, 100% 32-wave/WGP occ!)
// Pure-register FP8 scales/weights + zero-global-load in-register Col-2027 pin + optional NT_LOAD MALL bypass!
// Grid: ((inter + 15) / 16, B * top_k), Block: 256
template <bool NT_LOAD = false>
__global__ void __launch_bounds__(256, 2) k_r9700_moe_direct_w13_q8(
    const GpuExpertDesc* __restrict__ exps,
    const int32_t* __restrict__ topk_ids,
    const int8_t* __restrict__ X_q8,       // [B, D] (col 2027 zeroed!)
    const float* __restrict__ X_sc,        // [B, D/32]
    const float* __restrict__ X_pin,       // [B] (exact X[b, 2027])
    const half_t* __restrict__ X_f16,      // [B, D] (for lossless Coda MX8!)
    int8_t* __restrict__ act_q8,           // [B * top_k, inter]
    float* __restrict__ act_d16,           // [B * top_k, inter/16]
    half_t* __restrict__ act_f16,          // [B * top_k, inter]
    int B, int top_k, int D, int inter, int pin_col, float beta, float lb,
    const float* __restrict__ router_logits = nullptr,
    const float* __restrict__ router_bias = nullptr,
    int32_t* __restrict__ topk_ids_out = nullptr,
    float* __restrict__ topk_w_out = nullptr,
    float route_scale = 1.0f) {
#if INK_R9700_DEV
    const int slot_k = blockIdx.y;
    if (slot_k >= B * top_k) return;
    const int b = slot_k / top_k;
    const int tid = threadIdx.x;
    __shared__ int32_t s_fused_eid;
    if (router_logits != nullptr) {
        if (tid < 32) {
            const int lane = tid;
            const int k_want = slot_k - b * top_k;
            float prob[4], sc[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int e = j * 32 + lane;
                const float lg = router_logits[static_cast<size_t>(b) * 128u + e];
                float p = 1.0f / (1.0f + __expf(-lg));
                if (!(p == p)) p = 0.0f;
                prob[j] = p;
                float s = p + (router_bias ? router_bias[e] : 0.0f);
                if (!(s == s)) s = -1e29f;
                sc[j] = s;
            }
            int32_t my_win_id = 0;
            float my_win_p = 0.0f;
            float wsum = 0.0f;
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                float bv = sc[0];
                int32_t bi = lane;
#pragma unroll
                for (int j = 1; j < 4; ++j) {
                    if (sc[j] > bv) { bv = sc[j]; bi = j * 32 + lane; }
                }
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    const float ov = __shfl_xor(bv, off, 32);
                    const int32_t oi = __shfl_xor(bi, off, 32);
                    if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
                }
                float win_p = 0.0f;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    if (j * 32 + lane == bi) {
                        win_p = prob[j];
                        sc[j] = -1e30f;
                    }
                }
                win_p = __shfl(win_p, bi & 31, 32);
                wsum += win_p;
                if (lane == k) { my_win_id = bi; my_win_p = win_p; }
            }
            if (lane == k_want) s_fused_eid = my_win_id;
            if (blockIdx.x == 0 && k_want == 0 && lane < 8) {
                const float inv_w = route_scale / (wsum + 1e-20f);
                topk_ids_out[b * 8 + lane] = my_win_id;
                topk_w_out[b * 8 + lane] = my_win_p * inv_w;
            }
        }
        __syncthreads();
    }
    const int eid = (router_logits != nullptr) ? s_fused_eid : topk_ids[slot_k];
    if (eid < 0) return;
    const GpuExpertDesc desc = exps[eid];
    if (!desc.body) return;

    const int sub32 = tid >> 3;   // 0..31 (32 w13 rows = 16 inter pairs per CTA!)
    const int sl = tid & 7;       // 0..7
    const int j_cta = blockIdx.x * 16;
    if (j_cta >= inter) return;

    union ActLds {
        struct {
            alignas(16) int8_t q8[2304];
            float sc[72];
            float xpin;
        } sf4;
        struct {
            alignas(16) half_t f16[2304];
        } mx8;
    };
    __shared__ ActLds u;
    __shared__ float s_act16[16];

    const int N = 2 * inter;
    const int nb32 = D >> 5;
    const int row = j_cta * 2 + sub32;
    float row_val = 0.0f;

    if (desc.gu_code == strata::inkling2::hip::CODE_SF4) {
        const float* hdr = reinterpret_cast<const float*>(desc.body);
        const float outer = hdr[0] / hdr[1];
        const float outer05 = outer * 0.5f;
        const uint8_t* packed = desc.body + 16;
        const uint8_t* scales = packed + static_cast<size_t>(N) * (D >> 1);
        {
            const uint4* src = reinterpret_cast<const uint4*>(X_q8 + static_cast<size_t>(b) * D);
            uint4* dst = reinterpret_cast<uint4*>(u.sf4.q8);
            for (int i = tid; i < (D >> 4); i += 256) dst[i] = src[i];
            if (tid < nb32) u.sf4.sc[tid] = X_sc[static_cast<size_t>(b) * nb32 + tid];
            if (tid == 0) u.sf4.xpin = X_pin[b];
        }
        __syncthreads();

        float acc = 0.0f;
        float pin_term = 0.0f;
        const int pin_blk = (pin_col >= 0 && pin_col < D) ? (pin_col >> 5) : -1;
        if (row < N) {
            const uint4* wp16 = reinterpret_cast<const uint4*>(packed + static_cast<size_t>(row) * (D >> 1));
            const uint16_t* ws2 = reinterpret_cast<const uint16_t*>(scales + static_cast<size_t>(row) * (D >> 4));
            if (D == 2304 && !NT_LOAD) {
#pragma unroll 3
                for (int it = 0; it < 9; ++it) {
                    const int blk = sl + it * 8;
                    const uint4 a0 = *reinterpret_cast<const uint4*>(u.sf4.q8 + (blk << 5));
                    const uint4 a1 = *reinterpret_cast<const uint4*>(u.sf4.q8 + (blk << 5) + 16);
                    const uint4 w = wp16[blk];
                    const uint32_t sp2 = ws2[blk];
                    const float s0 = ue4m3_pos_f32(sp2 & 0xFFu);
                    const float s1 = ue4m3_pos_f32(sp2 >> 8);
                    if (blk == pin_blk) {
                        const int sub_c = pin_col & 31;
                        const uint32_t ww = (sub_c < 8) ? w.x : ((sub_c < 16) ? w.y : ((sub_c < 24) ? w.z : w.w));
                        const uint32_t nib = (ww >> ((sub_c & 7) * 4)) & 0xFu;
                        pin_term = strata::inkling2::hip::sf4_e2m1_f32(nib) * ((sub_c < 16) ? s0 : s1) * outer * u.sf4.xpin;
                    }
                    uint32_t d0, d1, d2, d3, d4, d5, d6, d7;
                    sf4_u32_to_i8x8_perm(w.x, d0, d1);
                    sf4_u32_to_i8x8_perm(w.y, d2, d3);
                    sf4_u32_to_i8x8_perm(w.z, d4, d5);
                    sf4_u32_to_i8x8_perm(w.w, d6, d7);
                    int p0 = sdot4_i32(static_cast<int>(d0), static_cast<int>(a0.x), 0);
                    p0 = sdot4_i32(static_cast<int>(d1), static_cast<int>(a0.y), p0);
                    p0 = sdot4_i32(static_cast<int>(d2), static_cast<int>(a0.z), p0);
                    p0 = sdot4_i32(static_cast<int>(d3), static_cast<int>(a0.w), p0);
                    int p1 = sdot4_i32(static_cast<int>(d4), static_cast<int>(a1.x), 0);
                    p1 = sdot4_i32(static_cast<int>(d5), static_cast<int>(a1.y), p1);
                    p1 = sdot4_i32(static_cast<int>(d6), static_cast<int>(a1.z), p1);
                    p1 = sdot4_i32(static_cast<int>(d7), static_cast<int>(a1.w), p1);
                    acc = fmaf(static_cast<float>(p0) * s0 + static_cast<float>(p1) * s1, u.sf4.sc[blk], acc);
                }
            } else {
                for (int blk = sl; blk < nb32; blk += 8) {
                    const uint4 a0 = *reinterpret_cast<const uint4*>(u.sf4.q8 + (blk << 5));
                    const uint4 a1 = *reinterpret_cast<const uint4*>(u.sf4.q8 + (blk << 5) + 16);
                    const uint4 w = NT_LOAD ? load_u128_nt(wp16 + blk) : wp16[blk];
                    const uint32_t sp2 = ws2[blk];
                    const float s0 = ue4m3_pos_f32(sp2 & 0xFFu);
                    const float s1 = ue4m3_pos_f32(sp2 >> 8);
                    if (blk == pin_blk) {
                        const int sub_c = pin_col & 31;
                        const uint32_t ww = (sub_c < 8) ? w.x : ((sub_c < 16) ? w.y : ((sub_c < 24) ? w.z : w.w));
                        const uint32_t nib = (ww >> ((sub_c & 7) * 4)) & 0xFu;
                        pin_term = strata::inkling2::hip::sf4_e2m1_f32(nib) * ((sub_c < 16) ? s0 : s1) * outer * u.sf4.xpin;
                    }
                    uint32_t d0, d1, d2, d3, d4, d5, d6, d7;
                    sf4_u32_to_i8x8_perm(w.x, d0, d1);
                    sf4_u32_to_i8x8_perm(w.y, d2, d3);
                    sf4_u32_to_i8x8_perm(w.z, d4, d5);
                    sf4_u32_to_i8x8_perm(w.w, d6, d7);
                    int p0 = sdot4_i32(static_cast<int>(d0), static_cast<int>(a0.x), 0);
                    p0 = sdot4_i32(static_cast<int>(d1), static_cast<int>(a0.y), p0);
                    p0 = sdot4_i32(static_cast<int>(d2), static_cast<int>(a0.z), p0);
                    p0 = sdot4_i32(static_cast<int>(d3), static_cast<int>(a0.w), p0);
                    int p1 = sdot4_i32(static_cast<int>(d4), static_cast<int>(a1.x), 0);
                    p1 = sdot4_i32(static_cast<int>(d5), static_cast<int>(a1.y), p1);
                    p1 = sdot4_i32(static_cast<int>(d6), static_cast<int>(a1.z), p1);
                    p1 = sdot4_i32(static_cast<int>(d7), static_cast<int>(a1.w), p1);
                    acc = fmaf(static_cast<float>(p0) * s0 + static_cast<float>(p1) * s1, u.sf4.sc[blk], acc);
                }
            }
        }
        acc += __shfl_xor(acc, 4, 32);
        acc += __shfl_xor(acc, 2, 32);
        acc += __shfl_xor(acc, 1, 32);
        row_val = acc * outer05;
        if (pin_blk >= 0) {
            const float p_lane = __shfl(pin_term, ((sub32 & 3) << 3) | (pin_blk & 7), 32);
            if (sl == 0 && row < N) row_val += p_lane;
        }
    } else {
        {
            const uint4* src = reinterpret_cast<const uint4*>(X_f16 + static_cast<size_t>(b) * D);
            uint4* dst = reinterpret_cast<uint4*>(u.mx8.f16);
            for (int i = tid; i < (D >> 3); i += 256) dst[i] = src[i];
        }
        __syncthreads();

        const uint8_t* W = desc.body;
        const uint8_t* S = W + static_cast<size_t>(N) * D;
        float acc = 0.0f;
        if (row < N) {
            if (D == 2304 && !NT_LOAD) {
#pragma unroll 3
                for (int it = 0; it < 9; ++it) {
                    const int blk = sl + it * 8;
                    const uint4* xp = reinterpret_cast<const uint4*>(u.mx8.f16 + (blk << 5));
                    const float sc = ue8m0_to_f32(S[static_cast<size_t>(row) * 72 + blk]);
                    const uint4* wb = reinterpret_cast<const uint4*>(W + static_cast<size_t>(row) * 2304 + (blk << 5));
                    const uint4 wv0 = wb[0];
                    const uint4 wv1 = wb[1];
                    const uint32_t ww[8] = {wv0.x, wv0.y, wv0.z, wv0.w, wv1.x, wv1.y, wv1.z, wv1.w};
                    float d = 0.0f;
#pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        const uint4 xv = xp[q];
                        const uint32_t a = ww[q * 2 + 0], c = ww[q * 2 + 1];
                        d = fdot2_f32(e4m3x2_to_f16x2_u32(a & 0xFFu, (a >> 8) & 0xFFu), xv.x, d);
                        d = fdot2_f32(e4m3x2_to_f16x2_u32((a >> 16) & 0xFFu, (a >> 24) & 0xFFu), xv.y, d);
                        d = fdot2_f32(e4m3x2_to_f16x2_u32(c & 0xFFu, (c >> 8) & 0xFFu), xv.z, d);
                        d = fdot2_f32(e4m3x2_to_f16x2_u32((c >> 16) & 0xFFu, (c >> 24) & 0xFFu), xv.w, d);
                    }
                    acc = fmaf(d, sc, acc);
                }
            } else {
                for (int blk = sl; blk < nb32; blk += 8) {
                    const uint4* xp = reinterpret_cast<const uint4*>(u.mx8.f16 + (blk << 5));
                    const float sc = ue8m0_to_f32(S[static_cast<size_t>(row) * nb32 + blk]);
                    const uint4* wb = reinterpret_cast<const uint4*>(W + static_cast<size_t>(row) * D + (blk << 5));
                    const uint4 wv0 = NT_LOAD ? load_u128_nt(wb + 0) : wb[0];
                    const uint4 wv1 = NT_LOAD ? load_u128_nt(wb + 1) : wb[1];
                    const uint32_t ww[8] = {wv0.x, wv0.y, wv0.z, wv0.w, wv1.x, wv1.y, wv1.z, wv1.w};
                    float d = 0.0f;
#pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        const uint4 xv = xp[q];
                        const uint32_t a = ww[q * 2 + 0], c = ww[q * 2 + 1];
                        d = fdot2_f32(e4m3x2_to_f16x2_u32(a & 0xFFu, (a >> 8) & 0xFFu), xv.x, d);
                        d = fdot2_f32(e4m3x2_to_f16x2_u32((a >> 16) & 0xFFu, (a >> 24) & 0xFFu), xv.y, d);
                        d = fdot2_f32(e4m3x2_to_f16x2_u32(c & 0xFFu, (c >> 8) & 0xFFu), xv.z, d);
                        d = fdot2_f32(e4m3x2_to_f16x2_u32((c >> 16) & 0xFFu, (c >> 24) & 0xFFu), xv.w, d);
                    }
                    acc = fmaf(d, sc, acc);
                }
            }
        }
        acc += __shfl_xor(acc, 4, 32);
        acc += __shfl_xor(acc, 2, 32);
        acc += __shfl_xor(acc, 1, 32);
        row_val = acc;
    }

    // Even sub32 (lane 0, 16) holds gate; odd sub32 (lane 8, 24) in the SAME wave holds up!
    const float up_val = __shfl_down(row_val, 8, 32);
    if (sl == 0 && (sub32 & 1) == 0) {
        s_act16[sub32 >> 1] = situ_f32(row_val, up_val, beta, lb);
    }
    __syncthreads();

    if (tid < 16) {
        const int j = j_cta + tid;
        const float v = (j < inter) ? s_act16[tid] : 0.0f;
        if (desc.dn_code == strata::inkling2::hip::CODE_SF4) {
            float am = fabsf(v);
            am = fmaxf(am, __shfl_xor(am, 1, 32));
            am = fmaxf(am, __shfl_xor(am, 2, 32));
            am = fmaxf(am, __shfl_xor(am, 4, 32));
            am = fmaxf(am, __shfl_xor(am, 8, 32));
            const float inv = (am > 0.0f) ? (127.0f / am) : 0.0f;
            if (j < inter) {
                int q = __float2int_rn(v * inv);
                q = q < -127 ? -127 : (q > 127 ? 127 : q);
                act_q8[static_cast<size_t>(slot_k) * inter + j] = static_cast<int8_t>(q);
            }
            const int g16 = static_cast<int>(blockIdx.x);
            if (tid == 0 && g16 < (inter >> 4)) {
                act_d16[static_cast<size_t>(slot_k) * (inter >> 4) + g16] = am * (1.0f / 127.0f);
            }
        } else {
            if (j < inter) act_f16[static_cast<size_t>(slot_k) * inter + j] = static_cast<half_t>(v);
        }
    }
#else
    (void)exps; (void)topk_ids; (void)X_q8; (void)X_sc; (void)X_pin; (void)X_f16;
    (void)act_q8; (void)act_d16; (void)act_f16;
    (void)B; (void)top_k; (void)D; (void)inter; (void)pin_col; (void)beta; (void)lb;
    (void)router_logits; (void)router_bias; (void)topk_ids_out; (void)topk_w_out; (void)route_scale;
#endif
}

// Fused Direct B=1..6 MoE w2 + Top-8 Reduce + Post-MLP ShortConv + Residual Add:
// Row-Pair Zero-Idle 8-lane sub-warps: pairs (2r, 2r+1) -> 2*36 = 72 uint4s = 9 EXACT 128B-aligned iterations (0% idle lanes!).
// Grid: ((D + 7) / 8, B), Block: 256 (requires top_k == 8, inter <= 1536)
template <bool FUSE_POST, bool NT_LOAD = false>
__global__ void __launch_bounds__(256, 2) k_r9700_moe_direct_w2_fused(
    const GpuExpertDesc* __restrict__ exps,
    const int32_t* __restrict__ topk_ids,    // [B * 8]
    const float* __restrict__ topk_w,        // [B * 8]
    const int8_t* __restrict__ act_q8,       // [B * 8, inter]
    const float* __restrict__ act_d16,       // [B * 8, inter / 16]
    const half_t* __restrict__ act_f16,      // [B * 8, inter]
    float* __restrict__ moeout,              // [B, D] used when !FUSE_POST
    const float* __restrict__ sconv_w,       // [D, 4] used when FUSE_POST
    const int32_t* __restrict__ slot_ids,    // [B]    used when FUSE_POST
    uint16_t* __restrict__ hist_visit,       // [max_slots, 3, D] used when FUSE_POST
    float* __restrict__ cur_inout,           // [B, D] used when FUSE_POST
    int B, int D, int inter) {
#if INK_R9700_DEV
    const int b = blockIdx.y;
    if (b >= B) return;
    const int tid = threadIdx.x;
    const int wave = tid >> 5;        // k = 0..7 (1 wave per top_k expert!)
    const int lane = tid & 31;
    const int pair_loc = lane >> 3;   // 0..3 (4 row-pairs = 8 D-rows per CTA!)
    const int sl = lane & 7;          // 0..7 (8 lanes per row-pair = 128 B full cache line!)
    const int row0 = blockIdx.x * 8 + pair_loc * 2;
    const int row1 = row0 + 1;
    const int slot_k = b * 8 + wave;

    union WaveAct {
        struct {
            alignas(16) int8_t q8[1536];
            float d16[96];
        } sf4;
        alignas(16) half_t f16[1536];
    };
    __shared__ WaveAct u[8];          // 24.25 KB total across all 8 waves (2 WGs/CU = 32 waves/WGP!)
    __shared__ float s_red[8][8];     // 256 B

    const int eid = topk_ids[slot_k];
    const GpuExpertDesc desc = (eid >= 0) ? exps[eid] : GpuExpertDesc{};
    const int nb32 = inter >> 5;
    const int nb16 = inter >> 4;
    const int cta_r0 = blockIdx.x * 8;

    if (eid >= 0 && desc.body != nullptr) {
        if (desc.dn_code == strata::inkling2::hip::CODE_SF4) {
            const uint4* src = reinterpret_cast<const uint4*>(act_q8 + static_cast<size_t>(slot_k) * inter);
            uint4* dst = reinterpret_cast<uint4*>(u[wave].sf4.q8);
            for (int i = lane; i < nb16; i += 32) dst[i] = src[i];
            for (int i = lane; i < nb16; i += 32) u[wave].sf4.d16[i] = act_d16[static_cast<size_t>(slot_k) * nb16 + i];
        } else {
            const uint4* src = reinterpret_cast<const uint4*>(act_f16 + static_cast<size_t>(slot_k) * inter);
            uint4* dst = reinterpret_cast<uint4*>(u[wave].f16);
            for (int i = lane; i < (inter >> 3); i += 32) dst[i] = src[i];
        }
    }
    __syncthreads();

    float w_res0 = 0.0f, w_res1 = 0.0f;
    if (eid >= 0 && desc.body != nullptr && row0 < D) {
        const bool has_r1 = (row1 < D);
        const int tot_blks = has_r1 ? (2 * nb32) : nb32;
        if (desc.dn_code == strata::inkling2::hip::CODE_SF4) {
            const float* hdr = reinterpret_cast<const float*>(desc.body);
            const float outer05 = (hdr[2] / hdr[3]) * 0.5f;
            const uint8_t* packed = desc.body + desc.dn_offset;
            const uint8_t* scales = packed + static_cast<size_t>(D) * (inter >> 1);
            const uint4* wp16 = reinterpret_cast<const uint4*>(packed + static_cast<size_t>(row0) * (inter >> 1));
            const uint16_t* ws2 = reinterpret_cast<const uint16_t*>(scales + static_cast<size_t>(row0) * nb16);
            float acc0 = 0.0f, acc1 = 0.0f;
            if (inter == 1152 && has_r1 && !NT_LOAD) {
#pragma unroll 3
                for (int it = 0; it < 9; ++it) {
                    const int idx = sl + it * 8;
                    const bool is_r1 = (idx >= 36);
                    const int blk = is_r1 ? (idx - 36) : idx;
                    const uint4 a0 = *reinterpret_cast<const uint4*>(u[wave].sf4.q8 + (blk << 5));
                    const uint4 a1 = *reinterpret_cast<const uint4*>(u[wave].sf4.q8 + (blk << 5) + 16);
                    const float xs0 = u[wave].sf4.d16[blk * 2 + 0];
                    const float xs1 = u[wave].sf4.d16[blk * 2 + 1];
                    const uint4 w = wp16[idx];
                    const uint32_t sp2 = ws2[idx];
                    const float s0 = ue4m3_pos_f32(sp2 & 0xFFu) * xs0;
                    const float s1 = ue4m3_pos_f32(sp2 >> 8) * xs1;
                    uint32_t d0, d1, d2, d3, d4, d5, d6, d7;
                    sf4_u32_to_i8x8_perm(w.x, d0, d1);
                    sf4_u32_to_i8x8_perm(w.y, d2, d3);
                    sf4_u32_to_i8x8_perm(w.z, d4, d5);
                    sf4_u32_to_i8x8_perm(w.w, d6, d7);
                    int p0 = sdot4_i32(static_cast<int>(d0), static_cast<int>(a0.x), 0);
                    p0 = sdot4_i32(static_cast<int>(d1), static_cast<int>(a0.y), p0);
                    p0 = sdot4_i32(static_cast<int>(d2), static_cast<int>(a0.z), p0);
                    p0 = sdot4_i32(static_cast<int>(d3), static_cast<int>(a0.w), p0);
                    int p1 = sdot4_i32(static_cast<int>(d4), static_cast<int>(a1.x), 0);
                    p1 = sdot4_i32(static_cast<int>(d5), static_cast<int>(a1.y), p1);
                    p1 = sdot4_i32(static_cast<int>(d6), static_cast<int>(a1.z), p1);
                    p1 = sdot4_i32(static_cast<int>(d7), static_cast<int>(a1.w), p1);
                    const float term = fmaf(static_cast<float>(p0), s0, static_cast<float>(p1) * s1);
                    if (is_r1) acc1 += term;
                    else       acc0 += term;
                }
            } else {
                for (int idx = sl; idx < tot_blks; idx += 8) {
                    const bool is_r1 = (idx >= nb32);
                    const int blk = is_r1 ? (idx - nb32) : idx;
                    const uint4 a0 = *reinterpret_cast<const uint4*>(u[wave].sf4.q8 + (blk << 5));
                    const uint4 a1 = *reinterpret_cast<const uint4*>(u[wave].sf4.q8 + (blk << 5) + 16);
                    const float xs0 = u[wave].sf4.d16[blk * 2 + 0];
                    const float xs1 = u[wave].sf4.d16[blk * 2 + 1];
                    const uint4 w = NT_LOAD ? load_u128_nt(wp16 + idx) : wp16[idx];
                    const uint32_t sp2 = ws2[idx];
                    const float s0 = ue4m3_pos_f32(sp2 & 0xFFu) * xs0;
                    const float s1 = ue4m3_pos_f32(sp2 >> 8) * xs1;
                    uint32_t d0, d1, d2, d3, d4, d5, d6, d7;
                    sf4_u32_to_i8x8_perm(w.x, d0, d1);
                    sf4_u32_to_i8x8_perm(w.y, d2, d3);
                    sf4_u32_to_i8x8_perm(w.z, d4, d5);
                    sf4_u32_to_i8x8_perm(w.w, d6, d7);
                    int p0 = sdot4_i32(static_cast<int>(d0), static_cast<int>(a0.x), 0);
                    p0 = sdot4_i32(static_cast<int>(d1), static_cast<int>(a0.y), p0);
                    p0 = sdot4_i32(static_cast<int>(d2), static_cast<int>(a0.z), p0);
                    p0 = sdot4_i32(static_cast<int>(d3), static_cast<int>(a0.w), p0);
                    int p1 = sdot4_i32(static_cast<int>(d4), static_cast<int>(a1.x), 0);
                    p1 = sdot4_i32(static_cast<int>(d5), static_cast<int>(a1.y), p1);
                    p1 = sdot4_i32(static_cast<int>(d6), static_cast<int>(a1.z), p1);
                    p1 = sdot4_i32(static_cast<int>(d7), static_cast<int>(a1.w), p1);
                    const float term = fmaf(static_cast<float>(p0), s0, static_cast<float>(p1) * s1);
                    if (is_r1) acc1 += term;
                    else       acc0 += term;
                }
            }
            acc0 += __shfl_xor(acc0, 4, 32); acc0 += __shfl_xor(acc0, 2, 32); acc0 += __shfl_xor(acc0, 1, 32);
            acc1 += __shfl_xor(acc1, 4, 32); acc1 += __shfl_xor(acc1, 2, 32); acc1 += __shfl_xor(acc1, 1, 32);
            w_res0 = acc0 * outer05;
            w_res1 = acc1 * outer05;
        } else {
            const uint8_t* W = desc.body + desc.dn_offset;
            const uint8_t* S = W + static_cast<size_t>(D) * inter;
            float acc0 = 0.0f, acc1 = 0.0f;
            if (inter == 1152 && has_r1 && !NT_LOAD) {
#pragma unroll 3
                for (int it = 0; it < 9; ++it) {
                    const int idx = sl + it * 8;
                    const bool is_r1 = (idx >= 36);
                    const int blk = is_r1 ? (idx - 36) : idx;
                    const uint4* xp = reinterpret_cast<const uint4*>(u[wave].f16 + (blk << 5));
                    const float sc = ue8m0_to_f32(S[static_cast<size_t>(row0) * 36 + idx]);
                    const uint4* wb = reinterpret_cast<const uint4*>(W + static_cast<size_t>(row0) * 1152 + (idx << 5));
                    const uint4 wv0 = wb[0];
                    const uint4 wv1 = wb[1];
                    const uint32_t ww[8] = {wv0.x, wv0.y, wv0.z, wv0.w, wv1.x, wv1.y, wv1.z, wv1.w};
                    float d = 0.0f;
#pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        const uint4 xv = xp[q];
                        const uint32_t a = ww[q * 2 + 0], c = ww[q * 2 + 1];
                        d = fdot2_f32(e4m3x2_to_f16x2_u32(a & 0xFFu, (a >> 8) & 0xFFu), xv.x, d);
                        d = fdot2_f32(e4m3x2_to_f16x2_u32((a >> 16) & 0xFFu, (a >> 24) & 0xFFu), xv.y, d);
                        d = fdot2_f32(e4m3x2_to_f16x2_u32(c & 0xFFu, (c >> 8) & 0xFFu), xv.z, d);
                        d = fdot2_f32(e4m3x2_to_f16x2_u32((c >> 16) & 0xFFu, (c >> 24) & 0xFFu), xv.w, d);
                    }
                    if (is_r1) acc1 = fmaf(d, sc, acc1);
                    else       acc0 = fmaf(d, sc, acc0);
                }
            } else {
                for (int idx = sl; idx < tot_blks; idx += 8) {
                    const bool is_r1 = (idx >= nb32);
                    const int blk = is_r1 ? (idx - nb32) : idx;
                    const uint4* xp = reinterpret_cast<const uint4*>(u[wave].f16 + (blk << 5));
                    const float sc = ue8m0_to_f32(S[static_cast<size_t>(row0) * nb32 + idx]);
                    const uint4* wb = reinterpret_cast<const uint4*>(W + static_cast<size_t>(row0) * inter + (idx << 5));
                    const uint4 wv0 = NT_LOAD ? load_u128_nt(wb + 0) : wb[0];
                    const uint4 wv1 = NT_LOAD ? load_u128_nt(wb + 1) : wb[1];
                    const uint32_t ww[8] = {wv0.x, wv0.y, wv0.z, wv0.w, wv1.x, wv1.y, wv1.z, wv1.w};
                    float d = 0.0f;
#pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        const uint4 xv = xp[q];
                        const uint32_t a = ww[q * 2 + 0], c = ww[q * 2 + 1];
                        d = fdot2_f32(e4m3x2_to_f16x2_u32(a & 0xFFu, (a >> 8) & 0xFFu), xv.x, d);
                        d = fdot2_f32(e4m3x2_to_f16x2_u32((a >> 16) & 0xFFu, (a >> 24) & 0xFFu), xv.y, d);
                        d = fdot2_f32(e4m3x2_to_f16x2_u32(c & 0xFFu, (c >> 8) & 0xFFu), xv.z, d);
                        d = fdot2_f32(e4m3x2_to_f16x2_u32((c >> 16) & 0xFFu, (c >> 24) & 0xFFu), xv.w, d);
                    }
                    if (is_r1) acc1 = fmaf(d, sc, acc1);
                    else       acc0 = fmaf(d, sc, acc0);
                }
            }
            acc0 += __shfl_xor(acc0, 4, 32); acc0 += __shfl_xor(acc0, 2, 32); acc0 += __shfl_xor(acc0, 1, 32);
            acc1 += __shfl_xor(acc1, 4, 32); acc1 += __shfl_xor(acc1, 2, 32); acc1 += __shfl_xor(acc1, 1, 32);
            w_res0 = acc0;
            w_res1 = acc1;
        }
    }
    if (sl == 0) {
        const float tw = topk_w[slot_k];
        s_red[wave][pair_loc * 2 + 0] = tw * w_res0;
        s_red[wave][pair_loc * 2 + 1] = tw * w_res1;
    }
    __syncthreads();

    if (tid < 8) {
        const int d = cta_r0 + tid;
        if (d < D) {
            const float x0 = s_red[0][tid] + s_red[1][tid] + s_red[2][tid] + s_red[3][tid] +
                             s_red[4][tid] + s_red[5][tid] + s_red[6][tid] + s_red[7][tid];
            if constexpr (FUSE_POST) {
                const int slot = slot_ids[b];
                uint16_t* h = hist_visit + static_cast<size_t>(slot) * 3 * D + d;
                const uint16_t b0 = h[0], b1 = h[D], b2 = h[2 * D];
                const float4 sw = *reinterpret_cast<const float4*>(sconv_w + static_cast<size_t>(d) * 4);
                const float y = (x0 + sw.x * bf16_to_f32(b0) + sw.y * bf16_to_f32(b1) + sw.z * bf16_to_f32(b2) + sw.w * x0) * 0.44721359549995793f;
                h[0] = b1;
                h[D] = b2;
                h[2 * D] = strata::inkling2::hip::f32_to_bf16(x0);
                cur_inout[static_cast<size_t>(b) * D + d] += y;
            } else {
                moeout[static_cast<size_t>(b) * D + d] = x0;
            }
        }
    }
#else
    (void)exps; (void)topk_ids; (void)topk_w; (void)act_q8; (void)act_d16; (void)act_f16;
    (void)moeout; (void)sconv_w; (void)slot_ids; (void)hist_visit; (void)cur_inout;
    (void)B; (void)D; (void)inter;
#endif
}

// 2.000-GPU-Wave Zero-Tail 256-CTA Direct MoE w2 + Top-8 Reduce + Post-MLP ShortConv + Residual Add (D == 2304, inter == 1152):
//   9 D-rows/CTA x 256 CTAs = 2.000 EXACT GPU waves of 128 CTAs (deletes 75%-empty 3rd wave & 4.5 KB wsc LDS copy!):
// Grid: (256, B), Block: 256
template <bool FUSE_POST>
__global__ void __launch_bounds__(256, 2) k_r9700_moe_direct_w2_fused_256cta(
    const GpuExpertDesc* __restrict__ exps,
    const int32_t* __restrict__ topk_ids,    // [B * 8]
    const float* __restrict__ topk_w,        // [B * 8]
    const int8_t* __restrict__ act_q8,       // [B * 8, 1152]
    const float* __restrict__ act_d16,       // [B * 8, 72]
    const half_t* __restrict__ act_f16,      // [B * 8, 1152]
    float* __restrict__ moeout,
    const float* __restrict__ sconv_w,
    const int32_t* __restrict__ slot_ids,
    uint16_t* __restrict__ hist_visit,
    float* __restrict__ cur_inout,
    int B, int D, int inter) {
#if INK_R9700_DEV
    const int b = blockIdx.y;
    if (b >= B) return;
    const int tid = threadIdx.x;
    const int wave = tid >> 5;        // k = 0..7 (1 wave per top_k expert!)
    const int lane = tid & 31;
    const int pair_loc = lane >> 3;   // 0..3 (4 row-pairs = rows 0..7, 8 lanes/pair = 128B coalesced!)
    const int sl  = lane & 7;         // 0..7
    const int cta_r0 = blockIdx.x * 9;
    const int slot_k = b * 8 + wave;

    union WaveAct9 {
        struct {
            alignas(16) int8_t q8[1152];
            float d16[72];
        } sf4;
        alignas(16) half_t f16[1152];
    };
    __shared__ WaveAct9 u[8];         // 12.6 KB total LDS!
    __shared__ float s_red[8][9];

    const int eid = topk_ids[slot_k];
    const GpuExpertDesc desc = (eid >= 0) ? exps[eid] : GpuExpertDesc{};
    if (lane < 9) s_red[wave][lane] = 0.0f;
    if (eid >= 0 && desc.body != nullptr) {
        if (desc.dn_code == strata::inkling2::hip::CODE_SF4) {
            const uint4* src = reinterpret_cast<const uint4*>(act_q8 + static_cast<size_t>(slot_k) * 1152u);
            uint4* dst = reinterpret_cast<uint4*>(u[wave].sf4.q8);
            for (int i = lane; i < 72; i += 32) dst[i] = src[i];
            for (int i = lane; i < 72; i += 32) u[wave].sf4.d16[i] = act_d16[static_cast<size_t>(slot_k) * 72u + i];
        } else {
            const uint4* src = reinterpret_cast<const uint4*>(act_f16 + static_cast<size_t>(slot_k) * 1152u);
            uint4* dst = reinterpret_cast<uint4*>(u[wave].f16);
            for (int i = lane; i < 144; i += 32) dst[i] = src[i];
        }
    }
    __syncthreads();

    if (eid >= 0 && desc.body != nullptr) {
        const float tw = topk_w[slot_k];
        if (desc.dn_code == strata::inkling2::hip::CODE_SF4) {
            const float* hdr = reinterpret_cast<const float*>(desc.body);
            const float scale_tw = (hdr[2] / hdr[3]) * 0.5f * tw;
            const uint8_t* packed = desc.body + desc.dn_offset;
            const uint8_t* scales = packed + static_cast<size_t>(D) * 576u;
            {
                const int row0 = cta_r0 + pair_loc * 2;
                const uint4* wp16 = reinterpret_cast<const uint4*>(packed + static_cast<size_t>(row0) * 576u);
                const uint16_t* ws2 = reinterpret_cast<const uint16_t*>(scales + static_cast<size_t>(row0) * 72u);
                float acc0 = 0.0f, acc1 = 0.0f;
#pragma unroll 3
                for (int it = 0; it < 9; ++it) {
                    const int idx = sl + it * 8;
                    const bool is_r1 = (idx >= 36);
                    const int blk = is_r1 ? (idx - 36) : idx;
                    const uint4 a0 = *reinterpret_cast<const uint4*>(u[wave].sf4.q8 + (blk << 5));
                    const uint4 a1 = *reinterpret_cast<const uint4*>(u[wave].sf4.q8 + (blk << 5) + 16);
                    const uint4 w = wp16[idx];
                    const uint32_t sp2 = ws2[idx];
                    const float s0 = ue4m3_pos_f32(sp2 & 0xFFu) * u[wave].sf4.d16[blk * 2 + 0];
                    const float s1 = ue4m3_pos_f32(sp2 >> 8) * u[wave].sf4.d16[blk * 2 + 1];
                    uint32_t d0, d1, d2, d3, d4, d5, d6, d7;
                    sf4_u32_to_i8x8_perm(w.x, d0, d1); sf4_u32_to_i8x8_perm(w.y, d2, d3);
                    sf4_u32_to_i8x8_perm(w.z, d4, d5); sf4_u32_to_i8x8_perm(w.w, d6, d7);
                    int p0 = sdot4_i32(static_cast<int>(d0), static_cast<int>(a0.x), 0);
                    p0 = sdot4_i32(static_cast<int>(d1), static_cast<int>(a0.y), p0);
                    p0 = sdot4_i32(static_cast<int>(d2), static_cast<int>(a0.z), p0);
                    p0 = sdot4_i32(static_cast<int>(d3), static_cast<int>(a0.w), p0);
                    int p1 = sdot4_i32(static_cast<int>(d4), static_cast<int>(a1.x), 0);
                    p1 = sdot4_i32(static_cast<int>(d5), static_cast<int>(a1.y), p1);
                    p1 = sdot4_i32(static_cast<int>(d6), static_cast<int>(a1.z), p1);
                    p1 = sdot4_i32(static_cast<int>(d7), static_cast<int>(a1.w), p1);
                    const float term = fmaf(static_cast<float>(p0), s0, static_cast<float>(p1) * s1);
                    if (is_r1) acc1 += term;
                    else       acc0 += term;
                }
                acc0 += __shfl_xor(acc0, 4, 32); acc0 += __shfl_xor(acc0, 2, 32); acc0 += __shfl_xor(acc0, 1, 32);
                acc1 += __shfl_xor(acc1, 4, 32); acc1 += __shfl_xor(acc1, 2, 32); acc1 += __shfl_xor(acc1, 1, 32);
                if (sl == 0) {
                    s_red[wave][pair_loc * 2 + 0] = acc0 * scale_tw;
                    s_red[wave][pair_loc * 2 + 1] = acc1 * scale_tw;
                }
            }
            {
                const int row8 = cta_r0 + 8;
                const uint4* wp16 = reinterpret_cast<const uint4*>(packed + static_cast<size_t>(row8) * 576u);
                const uint16_t* ws2 = reinterpret_cast<const uint16_t*>(scales + static_cast<size_t>(row8) * 72u);
                float acc8 = 0.0f;
                for (int blk = lane; blk < 36; blk += 32) {
                    const uint4 a0 = *reinterpret_cast<const uint4*>(u[wave].sf4.q8 + (blk << 5));
                    const uint4 a1 = *reinterpret_cast<const uint4*>(u[wave].sf4.q8 + (blk << 5) + 16);
                    const uint4 w = wp16[blk];
                    const uint32_t sp2 = ws2[blk];
                    const float s0 = ue4m3_pos_f32(sp2 & 0xFFu) * u[wave].sf4.d16[blk * 2 + 0];
                    const float s1 = ue4m3_pos_f32(sp2 >> 8) * u[wave].sf4.d16[blk * 2 + 1];
                    uint32_t d0, d1, d2, d3, d4, d5, d6, d7;
                    sf4_u32_to_i8x8_perm(w.x, d0, d1); sf4_u32_to_i8x8_perm(w.y, d2, d3);
                    sf4_u32_to_i8x8_perm(w.z, d4, d5); sf4_u32_to_i8x8_perm(w.w, d6, d7);
                    int p0 = sdot4_i32(static_cast<int>(d0), static_cast<int>(a0.x), 0);
                    p0 = sdot4_i32(static_cast<int>(d1), static_cast<int>(a0.y), p0);
                    p0 = sdot4_i32(static_cast<int>(d2), static_cast<int>(a0.z), p0);
                    p0 = sdot4_i32(static_cast<int>(d3), static_cast<int>(a0.w), p0);
                    int p1 = sdot4_i32(static_cast<int>(d4), static_cast<int>(a1.x), 0);
                    p1 = sdot4_i32(static_cast<int>(d5), static_cast<int>(a1.y), p1);
                    p1 = sdot4_i32(static_cast<int>(d6), static_cast<int>(a1.z), p1);
                    p1 = sdot4_i32(static_cast<int>(d7), static_cast<int>(a1.w), p1);
                    acc8 = fmaf(static_cast<float>(p0), s0, fmaf(static_cast<float>(p1), s1, acc8));
                }
                acc8 = wave32_sum(acc8);
                if (lane == 0) s_red[wave][8] = acc8 * scale_tw;
            }
        } else {
            const uint8_t* W = desc.body + desc.dn_offset;
            const uint8_t* S = W + static_cast<size_t>(D) * 1152u;
            {
                const int row0 = cta_r0 + pair_loc * 2;
                float acc0 = 0.0f, acc1 = 0.0f;
#pragma unroll 3
                for (int it = 0; it < 9; ++it) {
                    const int idx = sl + it * 8;
                    const bool is_r1 = (idx >= 36);
                    const int blk = is_r1 ? (idx - 36) : idx;
                    const uint4* xp = reinterpret_cast<const uint4*>(u[wave].f16 + (blk << 5));
                    const float sc = ue8m0_to_f32(S[static_cast<size_t>(row0) * 36u + idx]);
                    const uint4* wb = reinterpret_cast<const uint4*>(W + static_cast<size_t>(row0) * 1152u + (idx << 5));
                    const uint4 wv0 = wb[0], wv1 = wb[1];
                    const uint32_t ww[8] = {wv0.x, wv0.y, wv0.z, wv0.w, wv1.x, wv1.y, wv1.z, wv1.w};
                    float d = 0.0f;
#pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        const uint4 xv = xp[q];
                        const uint32_t a = ww[q * 2 + 0], c = ww[q * 2 + 1];
                        d = fdot2_f32(e4m3x2_to_f16x2_u32(a & 0xFFu, (a >> 8) & 0xFFu), xv.x, d);
                        d = fdot2_f32(e4m3x2_to_f16x2_u32((a >> 16) & 0xFFu, (a >> 24) & 0xFFu), xv.y, d);
                        d = fdot2_f32(e4m3x2_to_f16x2_u32(c & 0xFFu, (c >> 8) & 0xFFu), xv.z, d);
                        d = fdot2_f32(e4m3x2_to_f16x2_u32((c >> 16) & 0xFFu, (c >> 24) & 0xFFu), xv.w, d);
                    }
                    if (is_r1) acc1 = fmaf(d, sc, acc1);
                    else       acc0 = fmaf(d, sc, acc0);
                }
                acc0 += __shfl_xor(acc0, 4, 32); acc0 += __shfl_xor(acc0, 2, 32); acc0 += __shfl_xor(acc0, 1, 32);
                acc1 += __shfl_xor(acc1, 4, 32); acc1 += __shfl_xor(acc1, 2, 32); acc1 += __shfl_xor(acc1, 1, 32);
                if (sl == 0) {
                    s_red[wave][pair_loc * 2 + 0] = acc0 * tw;
                    s_red[wave][pair_loc * 2 + 1] = acc1 * tw;
                }
            }
            {
                const int row8 = cta_r0 + 8;
                float acc8 = 0.0f;
                for (int blk = lane; blk < 36; blk += 32) {
                    const uint4* xp = reinterpret_cast<const uint4*>(u[wave].f16 + (blk << 5));
                    const float sc = ue8m0_to_f32(S[static_cast<size_t>(row8) * 36u + blk]);
                    const uint4* wb = reinterpret_cast<const uint4*>(W + static_cast<size_t>(row8) * 1152u + (blk << 5));
                    const uint4 wv0 = wb[0], wv1 = wb[1];
                    const uint32_t ww[8] = {wv0.x, wv0.y, wv0.z, wv0.w, wv1.x, wv1.y, wv1.z, wv1.w};
                    float d = 0.0f;
#pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        const uint4 xv = xp[q];
                        const uint32_t a = ww[q * 2 + 0], c = ww[q * 2 + 1];
                        d = fdot2_f32(e4m3x2_to_f16x2_u32(a & 0xFFu, (a >> 8) & 0xFFu), xv.x, d);
                        d = fdot2_f32(e4m3x2_to_f16x2_u32((a >> 16) & 0xFFu, (a >> 24) & 0xFFu), xv.y, d);
                        d = fdot2_f32(e4m3x2_to_f16x2_u32(c & 0xFFu, (c >> 8) & 0xFFu), xv.z, d);
                        d = fdot2_f32(e4m3x2_to_f16x2_u32((c >> 16) & 0xFFu, (c >> 24) & 0xFFu), xv.w, d);
                    }
                    acc8 = fmaf(d, sc, acc8);
                }
                acc8 = wave32_sum(acc8);
                if (lane == 0) s_red[wave][8] = acc8 * tw;
            }
        }
    }
    __syncthreads();

    if (tid < 9) {
        const int d = cta_r0 + tid;
        if (d < D) {
            const float x0 = s_red[0][tid] + s_red[1][tid] + s_red[2][tid] + s_red[3][tid] +
                             s_red[4][tid] + s_red[5][tid] + s_red[6][tid] + s_red[7][tid];
            if constexpr (FUSE_POST) {
                const int slot = slot_ids[b];
                uint16_t* h = hist_visit + static_cast<size_t>(slot) * 3 * D + d;
                const uint16_t b0 = h[0], b1 = h[D], b2 = h[2 * D];
                const float4 sw = *reinterpret_cast<const float4*>(sconv_w + static_cast<size_t>(d) * 4);
                const float y = (x0 + sw.x * bf16_to_f32(b0) + sw.y * bf16_to_f32(b1) + sw.z * bf16_to_f32(b2) + sw.w * x0) * 0.44721359549995793f;
                h[0] = b1;
                h[D] = b2;
                h[2 * D] = strata::inkling2::hip::f32_to_bf16(x0);
                cur_inout[static_cast<size_t>(b) * D + d] += y;
            } else {
                moeout[static_cast<size_t>(b) * D + d] = x0;
            }
        }
    }
#else
    (void)exps; (void)topk_ids; (void)topk_w; (void)act_q8; (void)act_d16; (void)act_f16;
    (void)moeout; (void)sconv_w; (void)slot_ids; (void)hist_visit; (void)cur_inout;
    (void)B; (void)D; (void)inter;
#endif
}

// Single-GPU-Wave 1-Expert-Per-CTA Block=64 Direct MoE w2 (48 contiguous D-rows/CTA -> 48*8 = 384 <= 512 WGs at B=1, 1.8 KB LDS!):
// Grid: ((D + 47) / 48, B * 8), Block: 64
template <bool NT_LOAD = false>
__global__ void __launch_bounds__(64, 8) k_r9700_moe_direct_w2_1exp(
    const GpuExpertDesc* __restrict__ exps,
    const int32_t* __restrict__ topk_ids,    // [B * 8]
    const float* __restrict__ topk_w,        // [B * 8]
    const int8_t* __restrict__ act_q8,       // [B * 8, inter]
    const float* __restrict__ act_d16,       // [B * 8, inter / 16]
    const half_t* __restrict__ act_f16,      // [B * 8, inter]
    float* __restrict__ y_part,              // [B * 8, D] (pre-weighted by topk_w, stays in 64 MiB MALL!)
    int B, int D, int inter) {
#if INK_R9700_DEV
    const int slot_k = blockIdx.y;
    if (slot_k >= B * 8) return;
    const int tid = threadIdx.x;
    const int cta_r0 = blockIdx.x * 48;
    if (cta_r0 >= D) return;

    const int eid = topk_ids[slot_k];
    const GpuExpertDesc desc = (eid >= 0) ? exps[eid] : GpuExpertDesc{};
    if (eid < 0 || desc.body == nullptr) {
        if (tid < 48 && cta_r0 + tid < D) {
            y_part[static_cast<size_t>(slot_k) * D + cta_r0 + tid] = 0.0f;
        }
        return;
    }

    union ExpActLds {
        struct {
            alignas(16) int8_t q8[1536];
            float d16[96];
        } sf4;
        alignas(16) half_t f16[1536];
    };
    __shared__ ExpActLds u;

    const int nb32 = inter >> 5;
    const int nb16 = inter >> 4;
    if (desc.dn_code == strata::inkling2::hip::CODE_SF4) {
        const uint4* src = reinterpret_cast<const uint4*>(act_q8 + static_cast<size_t>(slot_k) * inter);
        uint4* dst = reinterpret_cast<uint4*>(u.sf4.q8);
        for (int i = tid; i < nb16; i += 64) dst[i] = src[i];
        for (int i = tid; i < nb16; i += 64) u.sf4.d16[i] = act_d16[static_cast<size_t>(slot_k) * nb16 + i];
    } else {
        const uint4* src = reinterpret_cast<const uint4*>(act_f16 + static_cast<size_t>(slot_k) * inter);
        uint4* dst = reinterpret_cast<uint4*>(u.f16);
        for (int i = tid; i < (inter >> 3); i += 64) dst[i] = src[i];
    }
    __syncthreads();

    const int sub8 = tid >> 3;   // 0..7 (8 row-pairs = 16 D-rows per pass)
    const int sl = tid & 7;      // 0..7 (8 lanes per row-pair = 128 B cache line!)
    const float tw = topk_w[slot_k];

    if (desc.dn_code == strata::inkling2::hip::CODE_SF4) {
        const float* hdr = reinterpret_cast<const float*>(desc.body);
        const float tw_outer05 = tw * (hdr[2] / hdr[3]) * 0.5f;
        const uint8_t* packed = desc.body + desc.dn_offset;
        const uint8_t* scales = packed + static_cast<size_t>(D) * (inter >> 1);
#pragma unroll
        for (int pass = 0; pass < 3; ++pass) {
            const int row0 = cta_r0 + pass * 16 + sub8 * 2;
            if (row0 < D) {
                const int row1 = row0 + 1;
                const int tot_blks = (row1 < D) ? (2 * nb32) : nb32;
                const uint4* wp16 = reinterpret_cast<const uint4*>(packed + static_cast<size_t>(row0) * (inter >> 1));
                const uint16_t* ws2 = reinterpret_cast<const uint16_t*>(scales + static_cast<size_t>(row0) * nb16);
                float acc0 = 0.0f, acc1 = 0.0f;
                for (int idx = sl; idx < tot_blks; idx += 8) {
                    const bool is_r1 = (idx >= nb32);
                    const int blk = is_r1 ? (idx - nb32) : idx;
                    const uint4 a0 = *reinterpret_cast<const uint4*>(u.sf4.q8 + (blk << 5));
                    const uint4 a1 = *reinterpret_cast<const uint4*>(u.sf4.q8 + (blk << 5) + 16);
                    const float xs0 = u.sf4.d16[blk * 2 + 0];
                    const float xs1 = u.sf4.d16[blk * 2 + 1];
                    const uint4 w = NT_LOAD ? load_u128_nt(wp16 + idx) : wp16[idx];
                    const uint32_t sp2 = ws2[idx];
                    const float s0 = ue4m3_pos_f32(sp2 & 0xFFu) * xs0;
                    const float s1 = ue4m3_pos_f32(sp2 >> 8) * xs1;
                    uint32_t d0, d1, d2, d3, d4, d5, d6, d7;
                    sf4_u32_to_i8x8_perm(w.x, d0, d1);
                    sf4_u32_to_i8x8_perm(w.y, d2, d3);
                    sf4_u32_to_i8x8_perm(w.z, d4, d5);
                    sf4_u32_to_i8x8_perm(w.w, d6, d7);
                    int p0 = sdot4_i32(static_cast<int>(d0), static_cast<int>(a0.x), 0);
                    p0 = sdot4_i32(static_cast<int>(d1), static_cast<int>(a0.y), p0);
                    p0 = sdot4_i32(static_cast<int>(d2), static_cast<int>(a0.z), p0);
                    p0 = sdot4_i32(static_cast<int>(d3), static_cast<int>(a0.w), p0);
                    int p1 = sdot4_i32(static_cast<int>(d4), static_cast<int>(a1.x), 0);
                    p1 = sdot4_i32(static_cast<int>(d5), static_cast<int>(a1.y), p1);
                    p1 = sdot4_i32(static_cast<int>(d6), static_cast<int>(a1.z), p1);
                    p1 = sdot4_i32(static_cast<int>(d7), static_cast<int>(a1.w), p1);
                    const float term = fmaf(static_cast<float>(p0), s0, static_cast<float>(p1) * s1);
                    if (is_r1) acc1 += term;
                    else       acc0 += term;
                }
                acc0 += __shfl_xor(acc0, 4, 32); acc0 += __shfl_xor(acc0, 2, 32); acc0 += __shfl_xor(acc0, 1, 32);
                acc1 += __shfl_xor(acc1, 4, 32); acc1 += __shfl_xor(acc1, 2, 32); acc1 += __shfl_xor(acc1, 1, 32);
                if (sl == 0) {
                    y_part[static_cast<size_t>(slot_k) * D + row0] = acc0 * tw_outer05;
                    if (row1 < D) y_part[static_cast<size_t>(slot_k) * D + row1] = acc1 * tw_outer05;
                }
            }
        }
    } else {
        const uint8_t* W = desc.body + desc.dn_offset;
        const uint8_t* S = W + static_cast<size_t>(D) * inter;
#pragma unroll
        for (int pass = 0; pass < 3; ++pass) {
            const int row0 = cta_r0 + pass * 16 + sub8 * 2;
            if (row0 < D) {
                const int row1 = row0 + 1;
                const int tot_blks = (row1 < D) ? (2 * nb32) : nb32;
                float acc0 = 0.0f, acc1 = 0.0f;
                for (int idx = sl; idx < tot_blks; idx += 8) {
                    const bool is_r1 = (idx >= nb32);
                    const int blk = is_r1 ? (idx - nb32) : idx;
                    const uint4* xp = reinterpret_cast<const uint4*>(u.f16 + (blk << 5));
                    const float sc = ue8m0_to_f32(S[static_cast<size_t>(row0) * nb32 + idx]);
                    const uint4* wb = reinterpret_cast<const uint4*>(W + static_cast<size_t>(row0) * inter + (idx << 5));
                    const uint4 wv0 = NT_LOAD ? load_u128_nt(wb + 0) : wb[0];
                    const uint4 wv1 = NT_LOAD ? load_u128_nt(wb + 1) : wb[1];
                    const uint32_t ww[8] = {wv0.x, wv0.y, wv0.z, wv0.w, wv1.x, wv1.y, wv1.z, wv1.w};
                    float d = 0.0f;
#pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        const uint4 xv = xp[q];
                        const uint32_t a = ww[q * 2 + 0], c = ww[q * 2 + 1];
                        d = fdot2_f32(e4m3x2_to_f16x2_u32(a & 0xFFu, (a >> 8) & 0xFFu), xv.x, d);
                        d = fdot2_f32(e4m3x2_to_f16x2_u32((a >> 16) & 0xFFu, (a >> 24) & 0xFFu), xv.y, d);
                        d = fdot2_f32(e4m3x2_to_f16x2_u32(c & 0xFFu, (c >> 8) & 0xFFu), xv.z, d);
                        d = fdot2_f32(e4m3x2_to_f16x2_u32((c >> 16) & 0xFFu, (c >> 24) & 0xFFu), xv.w, d);
                    }
                    if (is_r1) acc1 = fmaf(d, sc, acc1);
                    else       acc0 = fmaf(d, sc, acc0);
                }
                acc0 += __shfl_xor(acc0, 4, 32); acc0 += __shfl_xor(acc0, 2, 32); acc0 += __shfl_xor(acc0, 1, 32);
                acc1 += __shfl_xor(acc1, 4, 32); acc1 += __shfl_xor(acc1, 2, 32); acc1 += __shfl_xor(acc1, 1, 32);
                if (sl == 0) {
                    y_part[static_cast<size_t>(slot_k) * D + row0] = acc0 * tw;
                    if (row1 < D) y_part[static_cast<size_t>(slot_k) * D + row1] = acc1 * tw;
                }
            }
        }
    }
#else
    (void)exps; (void)topk_ids; (void)topk_w; (void)act_q8; (void)act_d16; (void)act_f16;
    (void)y_part; (void)B; (void)D; (void)inter;
#endif
}

// Fast MALL-Resident Top-8 Reduce + Optional Post-MLP ShortConv + Residual Add (Grid: ((D + 63)/64, B), Block: 64):
template <bool FUSE_POST>
__global__ void __launch_bounds__(64, 8) k_r9700_moe_reduce8_sconv_add(
    const float* __restrict__ y_part,       // [B * 8, D] (already weighted by topk_w)
    float* __restrict__ moeout,             // [B, D] used when !FUSE_POST
    const float* __restrict__ sconv_w,      // [D, 4] used when FUSE_POST
    const int32_t* __restrict__ slot_ids,   // [B]    used when FUSE_POST
    uint16_t* __restrict__ hist_visit,      // [max_slots, 3, D] used when FUSE_POST
    float* __restrict__ cur_inout,          // [B, D] used when FUSE_POST
    int B, int D) {
#if INK_R9700_DEV
    const int d = blockIdx.x * 64 + threadIdx.x;
    const int b = blockIdx.y;
    if (b >= B || d >= D) return;
    const float* yp = y_part + static_cast<size_t>(b * 8) * D + d;
    const float x0 = yp[0 * D] + yp[1 * D] + yp[2 * D] + yp[3 * D] +
                     yp[4 * D] + yp[5 * D] + yp[6 * D] + yp[7 * D];
    if constexpr (FUSE_POST) {
        const int slot = slot_ids[b];
        uint16_t* h = hist_visit + static_cast<size_t>(slot) * 3 * D + d;
        const uint16_t b0 = h[0], b1 = h[D], b2 = h[2 * D];
        const float4 sw = *reinterpret_cast<const float4*>(sconv_w + static_cast<size_t>(d) * 4);
        const float y = (x0 + sw.x * bf16_to_f32(b0) + sw.y * bf16_to_f32(b1) + sw.z * bf16_to_f32(b2) + sw.w * x0) * 0.44721359549995793f;
        h[0] = b1;
        h[D] = b2;
        h[2 * D] = strata::inkling2::hip::f32_to_bf16(x0);
        cur_inout[static_cast<size_t>(b) * D + d] += y;
    } else {
        moeout[static_cast<size_t>(b) * D + d] = x0;
    }
#else
    (void)y_part; (void)moeout; (void)sconv_w; (void)slot_ids; (void)hist_visit; (void)cur_inout;
    (void)B; (void)D;
#endif
}

// 1.000-GPU-Wave 128-CTA Direct MoE w2 + Top-8 Reduce + Post-MLP ShortConv + Residual Add (D == 2304, inter == 1152):
//   18 D-rows/CTA x 128 CTAs = 1.000 GPU wave across 32 WGPs x 4 WGs/WGP (eliminates 75%-empty 3rd wave of 288-CTA kernel!)
// Grid: (128, B), Block: 256
template <bool FUSE_POST, bool NT_LOAD = false>
__global__ void __launch_bounds__(256, 2) k_r9700_moe_direct_w2_fused_128cta(
    const GpuExpertDesc* __restrict__ exps,
    const int32_t* __restrict__ topk_ids,    // [B * 8]
    const float* __restrict__ topk_w,        // [B * 8]
    const int8_t* __restrict__ act_q8,       // [B * 8, 1152]
    const float* __restrict__ act_d16,       // [B * 8, 72]
    const half_t* __restrict__ act_f16,      // [B * 8, 1152]
    float* __restrict__ moeout,
    const float* __restrict__ sconv_w,
    const int32_t* __restrict__ slot_ids,
    uint16_t* __restrict__ hist_visit,
    float* __restrict__ cur_inout,
    int B, int D, int inter) {
#if INK_R9700_DEV
    const int b = blockIdx.y;
    if (b >= B) return;
    const int tid = threadIdx.x;
    const int wave = tid >> 5;        // k = 0..7
    const int lane = tid & 31;
    const int pair_loc = lane >> 3;   // 0..3
    const int sl = lane & 7;          // 0..7
    const int cta_r0 = blockIdx.x * 18;
    const int slot_k = b * 8 + wave;

    union WaveAct18 {
        struct {
            alignas(16) int8_t q8[1152];
            float d16[72];
        } sf4;
        alignas(16) half_t f16[1152];
    };
    __shared__ WaveAct18 u[8];        // 11.5 KB total -> 4 WGs/WGP = 128 CTAs (zero cold-DRAM pre-barrier stall!)
    __shared__ float s_red[8][18];

    const int eid = topk_ids[slot_k];
    const GpuExpertDesc desc = (eid >= 0) ? exps[eid] : GpuExpertDesc{};
    constexpr int nb32 = 36;
    constexpr int nb16 = 72;

    if (eid >= 0 && desc.body != nullptr) {
        if (desc.dn_code == strata::inkling2::hip::CODE_SF4) {
            const uint4* src = reinterpret_cast<const uint4*>(act_q8 + static_cast<size_t>(slot_k) * 1152u);
            uint4* dst = reinterpret_cast<uint4*>(u[wave].sf4.q8);
            for (int i = lane; i < nb16; i += 32) dst[i] = src[i];
            for (int i = lane; i < nb16; i += 32) u[wave].sf4.d16[i] = act_d16[static_cast<size_t>(slot_k) * nb16 + i];
        } else {
            const uint4* src = reinterpret_cast<const uint4*>(act_f16 + static_cast<size_t>(slot_k) * 1152u);
            uint4* dst = reinterpret_cast<uint4*>(u[wave].f16);
            for (int i = lane; i < 144; i += 32) dst[i] = src[i];
        }
    } else if (lane < 18) {
        s_red[wave][lane] = 0.0f;
    }
    __syncthreads();

    if (eid >= 0 && desc.body != nullptr) {
        const float tw = topk_w[slot_k];
        if (desc.dn_code == strata::inkling2::hip::CODE_SF4) {
            const float* hdr = reinterpret_cast<const float*>(desc.body);
            const float scale_tw = (hdr[2] / hdr[3]) * 0.5f * tw;
            const uint8_t* packed = desc.body + desc.dn_offset;
            const uint8_t* scales = packed + static_cast<size_t>(D) * 576u;
#pragma unroll
            for (int pass = 0; pass < 2; ++pass) {
                const int r_off = pass * 8 + pair_loc * 2;
                const int row0 = cta_r0 + r_off;
                const uint4* wp16 = reinterpret_cast<const uint4*>(packed + static_cast<size_t>(row0) * 576u);
                const uint16_t* ws2 = reinterpret_cast<const uint16_t*>(scales + static_cast<size_t>(row0) * nb16);
                float acc0 = 0.0f, acc1 = 0.0f;
// unroll 3 (not 9): the full unroll of both passes spilled 74-77 VGPRs at the 256 cap on gfx1201; 127 VGPRs and 0 spills now (summation order unchanged)
#pragma unroll 3
                for (int it = 0; it < 9; ++it) {
                    const int idx = (it << 3) | sl;
                    const bool is_r1 = (idx >= nb32);
                    const int blk = is_r1 ? (idx - nb32) : idx;
                    const uint4 a0 = *reinterpret_cast<const uint4*>(u[wave].sf4.q8 + (blk << 5));
                    const uint4 a1 = *reinterpret_cast<const uint4*>(u[wave].sf4.q8 + (blk << 5) + 16);
                    const float xs0 = u[wave].sf4.d16[blk * 2 + 0];
                    const float xs1 = u[wave].sf4.d16[blk * 2 + 1];
                    const uint4 w = NT_LOAD ? load_u128_nt(wp16 + idx) : wp16[idx];
                    const uint32_t sp2 = ws2[idx];
                    const float s0 = ue4m3_pos_f32(sp2 & 0xFFu) * xs0;
                    const float s1 = ue4m3_pos_f32(sp2 >> 8) * xs1;
                    uint32_t d0, d1, d2, d3, d4, d5, d6, d7;
                    sf4_u32_to_i8x8_perm(w.x, d0, d1); sf4_u32_to_i8x8_perm(w.y, d2, d3);
                    sf4_u32_to_i8x8_perm(w.z, d4, d5); sf4_u32_to_i8x8_perm(w.w, d6, d7);
                    int p0 = sdot4_i32(static_cast<int>(d0), static_cast<int>(a0.x), 0);
                    p0 = sdot4_i32(static_cast<int>(d1), static_cast<int>(a0.y), p0);
                    p0 = sdot4_i32(static_cast<int>(d2), static_cast<int>(a0.z), p0);
                    p0 = sdot4_i32(static_cast<int>(d3), static_cast<int>(a0.w), p0);
                    int p1 = sdot4_i32(static_cast<int>(d4), static_cast<int>(a1.x), 0);
                    p1 = sdot4_i32(static_cast<int>(d5), static_cast<int>(a1.y), p1);
                    p1 = sdot4_i32(static_cast<int>(d6), static_cast<int>(a1.z), p1);
                    p1 = sdot4_i32(static_cast<int>(d7), static_cast<int>(a1.w), p1);
                    const float term = fmaf(static_cast<float>(p0), s0, static_cast<float>(p1) * s1);
                    if (is_r1) acc1 += term;
                    else       acc0 += term;
                }
                acc0 += __shfl_xor(acc0, 4, 32); acc0 += __shfl_xor(acc0, 2, 32); acc0 += __shfl_xor(acc0, 1, 32);
                acc1 += __shfl_xor(acc1, 4, 32); acc1 += __shfl_xor(acc1, 2, 32); acc1 += __shfl_xor(acc1, 1, 32);
                if (sl == 0) {
                    s_red[wave][r_off + 0] = acc0 * scale_tw;
                    s_red[wave][r_off + 1] = acc1 * scale_tw;
                }
            }
            // Rows 16..17 across all 32 lanes (72 contiguous uint4s = 3 coalesced passes!)
            {
                const uint4* wp16 = reinterpret_cast<const uint4*>(packed + static_cast<size_t>(cta_r0 + 16) * 576u);
                const uint16_t* ws2 = reinterpret_cast<const uint16_t*>(scales + static_cast<size_t>(cta_r0 + 16) * nb16);
                float acc16 = 0.0f, acc17 = 0.0f;
                for (int idx = lane; idx < 72; idx += 32) {
                    const bool is_r1 = (idx >= nb32);
                    const int blk = is_r1 ? (idx - nb32) : idx;
                    const uint4 a0 = *reinterpret_cast<const uint4*>(u[wave].sf4.q8 + (blk << 5));
                    const uint4 a1 = *reinterpret_cast<const uint4*>(u[wave].sf4.q8 + (blk << 5) + 16);
                    const float xs0 = u[wave].sf4.d16[blk * 2 + 0];
                    const float xs1 = u[wave].sf4.d16[blk * 2 + 1];
                    const uint4 w = NT_LOAD ? load_u128_nt(wp16 + idx) : wp16[idx];
                    const uint32_t sp2 = ws2[idx];
                    const float s0 = ue4m3_pos_f32(sp2 & 0xFFu) * xs0;
                    const float s1 = ue4m3_pos_f32(sp2 >> 8) * xs1;
                    uint32_t d0, d1, d2, d3, d4, d5, d6, d7;
                    sf4_u32_to_i8x8_perm(w.x, d0, d1); sf4_u32_to_i8x8_perm(w.y, d2, d3);
                    sf4_u32_to_i8x8_perm(w.z, d4, d5); sf4_u32_to_i8x8_perm(w.w, d6, d7);
                    int p0 = sdot4_i32(static_cast<int>(d0), static_cast<int>(a0.x), 0);
                    p0 = sdot4_i32(static_cast<int>(d1), static_cast<int>(a0.y), p0);
                    p0 = sdot4_i32(static_cast<int>(d2), static_cast<int>(a0.z), p0);
                    p0 = sdot4_i32(static_cast<int>(d3), static_cast<int>(a0.w), p0);
                    int p1 = sdot4_i32(static_cast<int>(d4), static_cast<int>(a1.x), 0);
                    p1 = sdot4_i32(static_cast<int>(d5), static_cast<int>(a1.y), p1);
                    p1 = sdot4_i32(static_cast<int>(d6), static_cast<int>(a1.z), p1);
                    p1 = sdot4_i32(static_cast<int>(d7), static_cast<int>(a1.w), p1);
                    const float term = fmaf(static_cast<float>(p0), s0, static_cast<float>(p1) * s1);
                    if (is_r1) acc17 += term;
                    else       acc16 += term;
                }
                acc16 = wave32_sum(acc16);
                acc17 = wave32_sum(acc17);
                if (lane == 0) {
                    s_red[wave][16] = acc16 * scale_tw;
                    s_red[wave][17] = acc17 * scale_tw;
                }
            }
        } else {
            const uint8_t* W = desc.body + desc.dn_offset;
            const uint8_t* S = W + static_cast<size_t>(D) * 1152u;
#pragma unroll
            for (int pass = 0; pass < 2; ++pass) {
                const int r_off = pass * 8 + pair_loc * 2;
                const int row0 = cta_r0 + r_off;
                float acc0 = 0.0f, acc1 = 0.0f;
// unroll 3: see the SF4 path above
#pragma unroll 3
                for (int it = 0; it < 9; ++it) {
                    const int idx = (it << 3) | sl;
                    const bool is_r1 = (idx >= nb32);
                    const int blk = is_r1 ? (idx - nb32) : idx;
                    const uint4* xp = reinterpret_cast<const uint4*>(u[wave].f16 + (blk << 5));
                    const float sc = ue8m0_to_f32(S[static_cast<size_t>(row0) * nb32 + idx]);
                    const uint4* wb = reinterpret_cast<const uint4*>(W + static_cast<size_t>(row0) * 1152u + (idx << 5));
                    const uint4 wv0 = NT_LOAD ? load_u128_nt(wb + 0) : wb[0];
                    const uint4 wv1 = NT_LOAD ? load_u128_nt(wb + 1) : wb[1];
                    const uint32_t ww[8] = {wv0.x, wv0.y, wv0.z, wv0.w, wv1.x, wv1.y, wv1.z, wv1.w};
                    float d = 0.0f;
#pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        const uint4 xv = xp[q];
                        const uint32_t a = ww[q * 2 + 0], c = ww[q * 2 + 1];
                        d = fdot2_f32(e4m3x2_to_f16x2_u32(a & 0xFFu, (a >> 8) & 0xFFu), xv.x, d);
                        d = fdot2_f32(e4m3x2_to_f16x2_u32((a >> 16) & 0xFFu, (a >> 24) & 0xFFu), xv.y, d);
                        d = fdot2_f32(e4m3x2_to_f16x2_u32(c & 0xFFu, (c >> 8) & 0xFFu), xv.z, d);
                        d = fdot2_f32(e4m3x2_to_f16x2_u32((c >> 16) & 0xFFu, (c >> 24) & 0xFFu), xv.w, d);
                    }
                    if (is_r1) acc1 = fmaf(d, sc, acc1);
                    else       acc0 = fmaf(d, sc, acc0);
                }
                acc0 += __shfl_xor(acc0, 4, 32); acc0 += __shfl_xor(acc0, 2, 32); acc0 += __shfl_xor(acc0, 1, 32);
                acc1 += __shfl_xor(acc1, 4, 32); acc1 += __shfl_xor(acc1, 2, 32); acc1 += __shfl_xor(acc1, 1, 32);
                if (sl == 0) {
                    s_red[wave][r_off + 0] = acc0 * tw;
                    s_red[wave][r_off + 1] = acc1 * tw;
                }
            }
            {
                const int row16 = cta_r0 + 16;
                float acc16 = 0.0f, acc17 = 0.0f;
                for (int idx = lane; idx < 72; idx += 32) {
                    const bool is_r1 = (idx >= nb32);
                    const int blk = is_r1 ? (idx - nb32) : idx;
                    const uint4* xp = reinterpret_cast<const uint4*>(u[wave].f16 + (blk << 5));
                    const float sc = ue8m0_to_f32(S[static_cast<size_t>(row16) * nb32 + idx]);
                    const uint4* wb = reinterpret_cast<const uint4*>(W + static_cast<size_t>(row16) * 1152u + (idx << 5));
                    const uint4 wv0 = NT_LOAD ? load_u128_nt(wb + 0) : wb[0];
                    const uint4 wv1 = NT_LOAD ? load_u128_nt(wb + 1) : wb[1];
                    const uint32_t ww[8] = {wv0.x, wv0.y, wv0.z, wv0.w, wv1.x, wv1.y, wv1.z, wv1.w};
                    float d = 0.0f;
#pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        const uint4 xv = xp[q];
                        const uint32_t a = ww[q * 2 + 0], c = ww[q * 2 + 1];
                        d = fdot2_f32(e4m3x2_to_f16x2_u32(a & 0xFFu, (a >> 8) & 0xFFu), xv.x, d);
                        d = fdot2_f32(e4m3x2_to_f16x2_u32((a >> 16) & 0xFFu, (a >> 24) & 0xFFu), xv.y, d);
                        d = fdot2_f32(e4m3x2_to_f16x2_u32(c & 0xFFu, (c >> 8) & 0xFFu), xv.z, d);
                        d = fdot2_f32(e4m3x2_to_f16x2_u32((c >> 16) & 0xFFu, (c >> 24) & 0xFFu), xv.w, d);
                    }
                    if (is_r1) acc17 = fmaf(d, sc, acc17);
                    else       acc16 = fmaf(d, sc, acc16);
                }
                acc16 = wave32_sum(acc16);
                acc17 = wave32_sum(acc17);
                if (lane == 0) {
                    s_red[wave][16] = acc16 * tw;
                    s_red[wave][17] = acc17 * tw;
                }
            }
        }
    }
    __syncthreads();

    if (tid < 18) {
        const int d = cta_r0 + tid;
        if (d < D) {
            const float x0 = s_red[0][tid] + s_red[1][tid] + s_red[2][tid] + s_red[3][tid] +
                             s_red[4][tid] + s_red[5][tid] + s_red[6][tid] + s_red[7][tid];
            if constexpr (FUSE_POST) {
                const int slot = slot_ids[b];
                uint16_t* h = hist_visit + static_cast<size_t>(slot) * 3 * D + d;
                const uint16_t b0 = h[0], b1 = h[D], b2 = h[2 * D];
                const float4 sw = *reinterpret_cast<const float4*>(sconv_w + static_cast<size_t>(d) * 4);
                const float y = (x0 + sw.x * bf16_to_f32(b0) + sw.y * bf16_to_f32(b1) + sw.z * bf16_to_f32(b2) + sw.w * x0) * 0.44721359549995793f;
                h[0] = b1;
                h[D] = b2;
                h[2 * D] = strata::inkling2::hip::f32_to_bf16(x0);
                cur_inout[static_cast<size_t>(b) * D + d] += y;
            } else {
                moeout[static_cast<size_t>(b) * D + d] = x0;
            }
        }
    }
#else
    (void)exps; (void)topk_ids; (void)topk_w; (void)act_q8; (void)act_d16; (void)act_f16;
    (void)moeout; (void)sconv_w; (void)slot_ids; (void)hist_visit; (void)cur_inout;
    (void)B; (void)D; (void)inter;
#endif
}

// Legacy un-fused Direct MoE w2 (retained as fallback when top_k != 8)
__global__ void __launch_bounds__(384, 1) k_r9700_moe_direct_w2_q8(
    const GpuExpertDesc* __restrict__ exps,
    const int32_t* __restrict__ topk_ids,
    const int8_t* __restrict__ act_q8,
    const float* __restrict__ act_d16,     // [B * top_k, inter / 16]
    const half_t* __restrict__ act_f16,
    float* __restrict__ y_part,
    int B, int top_k, int D, int inter) {
#if INK_R9700_DEV
    const int slot_k = blockIdx.y;
    if (slot_k >= B * top_k) return;
    const int eid = topk_ids[slot_k];
    const int tid = threadIdx.x;
    const int sub96 = tid >> 2;   // 0..95 (96 D rows per CTA!)
    const int sl = tid & 3;       // 0..3
    const int row = blockIdx.x * 96 + sub96;
    if (eid < 0) {
        if (sl == 0 && row < D) y_part[static_cast<size_t>(slot_k) * D + row] = 0.0f;
        return;
    }
    const GpuExpertDesc desc = exps[eid];
    if (!desc.body) {
        if (sl == 0 && row < D) y_part[static_cast<size_t>(slot_k) * D + row] = 0.0f;
        return;
    }

    union Act2Lds {
        struct {
            alignas(16) int8_t q8[1536];
            float d16[96];
            float e4m3[256];
        } sf4;
        struct {
            alignas(16) half_t f16[1536];
            half_t e4m3[256];
        } mx8;
    };
    __shared__ Act2Lds u;

    const int nb32 = inter >> 5;
    const int nb16 = inter >> 4;

    if (desc.dn_code == strata::inkling2::hip::CODE_SF4) {
        {
            const uint4* src = reinterpret_cast<const uint4*>(act_q8 + static_cast<size_t>(slot_k) * inter);
            uint4* dst = reinterpret_cast<uint4*>(u.sf4.q8);
            for (int i = tid; i < nb16; i += 384) dst[i] = src[i];
            if (tid < nb16) u.sf4.d16[tid] = act_d16[static_cast<size_t>(slot_k) * nb16 + tid];
            if (tid < 256) u.sf4.e4m3[tid] = e4m3fn_to_f32(static_cast<uint8_t>(tid));
        }
        __syncthreads();

        const float* hdr = reinterpret_cast<const float*>(desc.body);
        const float outer05 = (hdr[2] / hdr[3]) * 0.5f;
        const uint8_t* packed = desc.body + desc.dn_offset;
        const uint8_t* scales = packed + static_cast<size_t>(D) * (inter >> 1);
        float acc = 0.0f;
        if (row < D) {
            const uint4* wp16 = reinterpret_cast<const uint4*>(packed + static_cast<size_t>(row) * (inter >> 1));
            const uint16_t* ws2 = reinterpret_cast<const uint16_t*>(scales + static_cast<size_t>(row) * nb16);
            for (int blk = sl; blk < nb32; blk += 4) {
                const uint4 a0 = *reinterpret_cast<const uint4*>(u.sf4.q8 + (blk << 5));
                const uint4 a1 = *reinterpret_cast<const uint4*>(u.sf4.q8 + (blk << 5) + 16);
                const float xs0 = u.sf4.d16[blk * 2 + 0];
                const float xs1 = u.sf4.d16[blk * 2 + 1];
                const uint4 w = wp16[blk];
                const uint16_t sp2 = ws2[blk];
                const float s0 = u.sf4.e4m3[sp2 & 0xFFu] * xs0;
                const float s1 = u.sf4.e4m3[sp2 >> 8] * xs1;
                uint32_t d0, d1, d2, d3, d4, d5, d6, d7;
                sf4_u32_to_i8x8_perm(w.x, d0, d1);
                sf4_u32_to_i8x8_perm(w.y, d2, d3);
                sf4_u32_to_i8x8_perm(w.z, d4, d5);
                sf4_u32_to_i8x8_perm(w.w, d6, d7);
                int p0 = sdot4_i32(static_cast<int>(d0), static_cast<int>(a0.x), 0);
                p0 = sdot4_i32(static_cast<int>(d1), static_cast<int>(a0.y), p0);
                p0 = sdot4_i32(static_cast<int>(d2), static_cast<int>(a0.z), p0);
                p0 = sdot4_i32(static_cast<int>(d3), static_cast<int>(a0.w), p0);
                int p1 = sdot4_i32(static_cast<int>(d4), static_cast<int>(a1.x), 0);
                p1 = sdot4_i32(static_cast<int>(d5), static_cast<int>(a1.y), p1);
                p1 = sdot4_i32(static_cast<int>(d6), static_cast<int>(a1.z), p1);
                p1 = sdot4_i32(static_cast<int>(d7), static_cast<int>(a1.w), p1);
                acc = fmaf(static_cast<float>(p0), s0, fmaf(static_cast<float>(p1), s1, acc));
            }
        }
        acc += __shfl_xor(acc, 2, 32);
        acc += __shfl_xor(acc, 1, 32);
        if (sl == 0 && row < D) y_part[static_cast<size_t>(slot_k) * D + row] = acc * outer05;
    } else {
        {
            const uint4* src = reinterpret_cast<const uint4*>(act_f16 + static_cast<size_t>(slot_k) * inter);
            uint4* dst = reinterpret_cast<uint4*>(u.mx8.f16);
            for (int i = tid; i < (inter >> 3); i += 384) dst[i] = src[i];
            if (tid < 256) u.mx8.e4m3[tid] = static_cast<half_t>(e4m3fn_to_f32(static_cast<uint8_t>(tid)));
        }
        __syncthreads();

        const uint8_t* W = desc.body + desc.dn_offset;
        const uint8_t* S = W + static_cast<size_t>(D) * inter;
        float acc = 0.0f;
        if (row < D) {
            for (int blk = sl; blk < nb32; blk += 4) {
                const uint4* xp = reinterpret_cast<const uint4*>(u.mx8.f16 + (blk << 5));
                const float sc = ue8m0_to_f32(S[static_cast<size_t>(row) * nb32 + blk]);
                const uint4* wb = reinterpret_cast<const uint4*>(W + static_cast<size_t>(row) * inter + (blk << 5));
                const uint4 wv0 = wb[0], wv1 = wb[1];
                const uint32_t ww[8] = {wv0.x, wv0.y, wv0.z, wv0.w, wv1.x, wv1.y, wv1.z, wv1.w};
                float d = 0.0f;
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const uint4 xv = xp[q];
                    const uint32_t a = ww[q * 2 + 0], c = ww[q * 2 + 1];
                    const hv2 h0 = {u.mx8.e4m3[a & 0xFFu], u.mx8.e4m3[(a >> 8) & 0xFFu]};
                    const hv2 h1 = {u.mx8.e4m3[(a >> 16) & 0xFFu], u.mx8.e4m3[(a >> 24) & 0xFFu]};
                    const hv2 h2 = {u.mx8.e4m3[c & 0xFFu], u.mx8.e4m3[(c >> 8) & 0xFFu]};
                    const hv2 h3 = {u.mx8.e4m3[(c >> 16) & 0xFFu], u.mx8.e4m3[(c >> 24) & 0xFFu]};
                    d = fdot2_f32(__builtin_bit_cast(uint32_t, h0), xv.x, d);
                    d = fdot2_f32(__builtin_bit_cast(uint32_t, h1), xv.y, d);
                    d = fdot2_f32(__builtin_bit_cast(uint32_t, h2), xv.z, d);
                    d = fdot2_f32(__builtin_bit_cast(uint32_t, h3), xv.w, d);
                }
                acc = fmaf(d, sc, acc);
            }
        }
        acc += __shfl_xor(acc, 2, 32);
        acc += __shfl_xor(acc, 1, 32);
        if (sl == 0 && row < D) y_part[static_cast<size_t>(slot_k) * D + row] = acc;
    }
#else
    (void)exps; (void)topk_ids; (void)act_q8; (void)act_d16; (void)act_f16; (void)y_part;
    (void)B; (void)top_k; (void)D; (void)inter;
#endif
}

// High-CU Direct MoE Reduce + Post-MLP ShortConv + Residual Add (Grid = ((D + 63)/64, B), Block = 64 -> 36 CTAs vs 9 at B=1!)
__global__ void __launch_bounds__(64) k_r9700_moe_reduce_sconv_add(
    const float* __restrict__ y_part,       // [B * top_k, D]
    const float* __restrict__ topk_w,       // [B * top_k]
    const float* __restrict__ sconv_w,      // [D, 4]
    const int32_t* __restrict__ slot_ids,   // [B]
    uint16_t* __restrict__ hist_visit,      // [max_slots, 3, D]
    float* __restrict__ cur_inout,          // [B, D]
    int B, int top_k, int D) {
#if INK_R9700_DEV
    const int d = blockIdx.x * 64 + threadIdx.x;
    const int b = blockIdx.y;
    if (b >= B || d >= D) return;
    float x0 = 0.0f;
    const size_t sk0 = static_cast<size_t>(b) * top_k;
    for (int k = 0; k < top_k; ++k) {
        x0 = fmaf(topk_w[sk0 + k], y_part[(sk0 + k) * D + d], x0);
    }
    const int slot = slot_ids[b];
    uint16_t* h = hist_visit + static_cast<size_t>(slot) * 3 * D + d;
    const uint16_t b0 = h[0], b1 = h[D], b2 = h[2 * D];
    const float4 sw = *reinterpret_cast<const float4*>(sconv_w + static_cast<size_t>(d) * 4);
    const float y = (x0 + sw.x * bf16_to_f32(b0) + sw.y * bf16_to_f32(b1) + sw.z * bf16_to_f32(b2) + sw.w * x0) * 0.44721359549995793f;
    h[0] = b1;
    h[D] = b2;
    h[2 * D] = strata::inkling2::hip::f32_to_bf16(x0);
    cur_inout[static_cast<size_t>(b) * D + d] += y;
#else
    (void)y_part; (void)topk_w; (void)sconv_w; (void)slot_ids; (void)hist_visit; (void)cur_inout;
    (void)B; (void)top_k; (void)D;
#endif
}

// Partition 128 experts on GPU into:
//   - small_eids[0 .. n_small-1] for 1 <= m_e <= MAX_KCOAL  (meta[3]=n_small)
//   - big_tiles[0 .. n_big-1]    for m_e > MAX_KCOAL        (meta[0]=n_big, meta[1]=0 w13 cur, meta[2]=0 w2 cur)
// Grid: (1,), Block: 128
template <int MAX_KCOAL>
__global__ void __launch_bounds__(128) k_r9700_moe_build_hybrid_queues(
    const int32_t* __restrict__ exp_off,
    int32_t* __restrict__ small_eids,
    MoeTile16* __restrict__ big_tiles,
    int32_t* __restrict__ meta,            // int32_t[8]
    int max_tiles) {
#if INK_R9700_DEV
    __shared__ int32_t s_small_cnt;
    __shared__ int32_t s_big_cnt;
    const int eid = threadIdx.x;
    if (eid == 0) {
        s_small_cnt = 0;
        s_big_cnt = 0;
    }
    __syncthreads();

    const int m_e = exp_off[eid + 1] - exp_off[eid];
    if (m_e > 0 && m_e <= MAX_KCOAL) {
        const int pos = atomicAdd(&s_small_cnt, 1);
        small_eids[pos] = eid;
    } else if (m_e > MAX_KCOAL) {
        const int nt = (m_e + 15) >> 4;
        const int pos = atomicAdd(&s_big_cnt, nt);
        for (int t = 0; t < nt; ++t) {
            if (pos + t < max_tiles) {
                big_tiles[pos + t] = MoeTile16{static_cast<int16_t>(eid), static_cast<int16_t>(t)};
            }
        }
    }
    __syncthreads();
    if (eid == 0) {
        meta[0] = min(s_big_cnt, max_tiles);
        meta[1] = 0;
        meta[2] = 0;
        meta[3] = s_small_cnt;
        meta[4] = 0;
        meta[5] = 0;
    }
#else
    (void)exp_off; (void)small_eids; (void)big_tiles; (void)meta; (void)max_tiles;
#endif
}

// Single-Launch Fused Top-8 Sigmoid Selection + Deterministic Bucket Build + Hybrid Queue Partition (B <= 16, !tail_skip):
//   Eliminates 2 * 48 = 96 serial 1-CTA kernel launches (-0.52 ms/step!) and replaces 128-iter thread-0 prefix sum with 6-op wave scan!
// Grid: (1,), Block: 256
template <int MAX_KCOAL>
__global__ void __launch_bounds__(256) k_r9700_router_topk8_buckets_hybrid(
    const float* __restrict__ logits,       // [B, 128]
    const float* __restrict__ bias,         // [128] or nullptr
    int32_t* __restrict__ topk_ids,         // [B * 8]
    float* __restrict__ topk_weights,       // [B * 8]
    int32_t* __restrict__ exp_off,          // [129]
    int32_t* __restrict__ bucket_tok,       // [B * 8]
    int32_t* __restrict__ slotk_to_bidx,    // [B * 8]
    int32_t* __restrict__ small_eids,       // [128]
    MoeTile16* __restrict__ big_tiles,      // [max_tiles]
    int32_t* __restrict__ meta,             // [8]
    int B, float route_scale, int max_tiles) {
#if INK_R9700_DEV
    const int tid = threadIdx.x;    // 0..255
    const int wave = tid >> 5;      // 0..7
    const int lane = tid & 31;

    __shared__ int32_t s_tki[128];  // up to 16 * 8 = 128
    __shared__ int32_t s_wsum4[4];
    __shared__ int32_t s_small_cnt;
    __shared__ int32_t s_big_cnt;

    if (tid == 0) {
        s_small_cnt = 0;
        s_big_cnt = 0;
    }

    for (int m = wave; m < B; m += 8) {
        float prob[4], sc[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int e = j * 32 + lane;
            const float lg = logits[static_cast<size_t>(m) * 128u + e];
            float p = 1.0f / (1.0f + __expf(-lg));
            if (!(p == p)) p = 0.0f;
            prob[j] = p;
            float s = p + (bias ? bias[e] : 0.0f);
            if (!(s == s)) s = -1e29f;
            sc[j] = s;
        }
        int32_t my_win_id = 0;
        float my_win_p = 0.0f;
        float wsum = 0.0f;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            float bv = sc[0];
            int32_t bi = lane;
#pragma unroll
            for (int j = 1; j < 4; ++j) {
                if (sc[j] > bv) { bv = sc[j]; bi = j * 32 + lane; }
            }
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const float ov = __shfl_xor(bv, off, 32);
                const int32_t oi = __shfl_xor(bi, off, 32);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
            }
            float win_p = 0.0f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                if (j * 32 + lane == bi) {
                    win_p = prob[j];
                    sc[j] = -1e30f;
                }
            }
            win_p = __shfl(win_p, bi & 31, 32);
            wsum += win_p;
            if (lane == k) { my_win_id = bi; my_win_p = win_p; }
        }
        if (lane < 8) {
            const float inv_w = route_scale / (wsum + 1e-20f);
            s_tki[m * 8 + lane] = my_win_id;
            topk_ids[m * 8 + lane] = my_win_id;
            topk_weights[m * 8 + lane] = my_win_p * inv_w;
        }
    }
    __syncthreads();

    int cnt = 0;
    int scan = 0;
    const int total = B * 8;
    if (tid < 128) {
        for (int i = 0; i < total; ++i) {
            if (s_tki[i] == tid) ++cnt;
        }
        scan = cnt;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const int prev = __shfl_up(scan, off, 32);
            if (lane >= off) scan += prev;
        }
        if (lane == 31) s_wsum4[wave] = scan;
    }
    __syncthreads();

    if (tid < 128) {
        int wbase = 0;
        if (wave >= 1) wbase += s_wsum4[0];
        if (wave >= 2) wbase += s_wsum4[1];
        if (wave >= 3) wbase += s_wsum4[2];
        const int my_off = wbase + scan - cnt;
        exp_off[tid] = my_off;
        if (tid == 127) exp_off[128] = wbase + scan;

        int cur = my_off;
        for (int i = 0; i < total; ++i) {
            if (s_tki[i] == tid) {
                bucket_tok[cur] = i >> 3;
                slotk_to_bidx[i] = cur;
                ++cur;
            }
        }
        if (cnt > 0 && cnt <= MAX_KCOAL) {
            const int pos = atomicAdd(&s_small_cnt, 1);
            small_eids[pos] = tid;
        } else if (cnt > MAX_KCOAL) {
            const int nt = (cnt + 15) >> 4;
            const int pos = atomicAdd(&s_big_cnt, nt);
            for (int t = 0; t < nt; ++t) {
                if (pos + t < max_tiles) {
                    big_tiles[pos + t] = MoeTile16{static_cast<int16_t>(tid), static_cast<int16_t>(t)};
                }
            }
        }
    }
    __syncthreads();

    if (tid == 0) {
        meta[0] = min(s_big_cnt, max_tiles);
        meta[1] = 0;
        meta[2] = 0;
        meta[3] = s_small_cnt;
        meta[4] = 0;
        meta[5] = 0;
    }
#else
    (void)logits; (void)bias; (void)topk_ids; (void)topk_weights;
    (void)exp_off; (void)bucket_tok; (void)slotk_to_bidx;
    (void)small_eids; (void)big_tiles; (void)meta;
    (void)B; (void)route_scale; (void)max_tiles;
#endif
}

// Zero-Tail, Zero-Atomic, Zero-Spill Multi-Row Active-Expert w13 (1 <= m_e <= MAX_M):
// 32 sub-warps of 8 lanes (16 inter cols = 32 w13 rows per CTA, nb32=72 -> 9 EXACT iterations!).
// Non-persistent 2D Grid: ((inter + 15) / 16, max_small), Block: 256 (inactive CTAs exit on instruction #1!)
template <int CODEC_KIND, int MAX_M>
__global__ void __launch_bounds__(256, (CODEC_KIND == 1 || MAX_M <= 4) ? 2 : 1) k_r9700_moe_active_w13_kcoal(
    const GpuExpertDesc* __restrict__ exps,
    const int32_t* __restrict__ exp_off,
    const int32_t* __restrict__ bucket_tok,
    const int32_t* __restrict__ small_eids,
    const int32_t* __restrict__ meta,      // [3]=n_small
    const int8_t* __restrict__ X_q8,       // [B, D]
    const float* __restrict__ X_sc,        // [B, D/32]
    const float* __restrict__ X_pin,       // [B]
    const half_t* __restrict__ X_f16,      // [B, D] (used when CODEC_KIND == 2)
    int8_t* __restrict__ act_q8,           // [B * top_k, inter]
    float* __restrict__ act_d16,           // [B * top_k, inter/16]
    half_t* __restrict__ act_f16,          // [B * top_k, inter]
    int D, int inter, int pin_col, float beta, float lb) {
#if INK_R9700_DEV
    const int s_idx = blockIdx.y;
    if (s_idx >= meta[3]) return;
    const int j_cta = blockIdx.x * 16;
    if (j_cta >= inter) return;

    const int eid = small_eids[s_idx];
    const GpuExpertDesc desc = exps[eid];
    if (!desc.body) return;
    const int beg = exp_off[eid];
    const int m_e = min(MAX_M, exp_off[eid + 1] - beg);
    if (m_e <= 0) return;

    using ActT = typename std::conditional<CODEC_KIND == 1, int8_t, half_t>::type;
    __shared__ alignas(16) ActT sX[MAX_M * 2304];
    __shared__ alignas(16) uint8_t sWsc[(CODEC_KIND == 1) ? (32 * 144) : 16];
    __shared__ float sXs[MAX_M * 72];
    __shared__ float sXp[MAX_M];
    __shared__ float s_act[MAX_M][16];

    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int sub32 = tid >> 3;   // 0..31
    const int sl = tid & 7;       // 0..7
    const int nb32 = D >> 5;
    const int N = 2 * inter;

    for (int m = 0; m < m_e; ++m) {
        const int tok = bucket_tok[beg + m];
        if constexpr (CODEC_KIND == 1) {
            const uint4* src = reinterpret_cast<const uint4*>(X_q8 + static_cast<size_t>(tok) * D);
            uint4* dst = reinterpret_cast<uint4*>(sX + m * D);
            for (int i = tid; i < (D >> 4); i += 256) dst[i] = src[i];
            if (tid < nb32) sXs[m * nb32 + tid] = X_sc[static_cast<size_t>(tok) * nb32 + tid];
            if (tid == 0) sXp[m] = X_pin[tok];
        } else {
            const uint4* src = reinterpret_cast<const uint4*>(X_f16 + static_cast<size_t>(tok) * D);
            uint4* dst = reinterpret_cast<uint4*>(sX + m * D);
            for (int i = tid; i < (D >> 3); i += 256) dst[i] = src[i];
        }
    }
    if constexpr (CODEC_KIND == 1) {
        if (D == 2304) {
            const uint8_t* packed = desc.body + 16;
            const uint8_t* scales = packed + static_cast<size_t>(N) * (D >> 1);
            const int rows_cta = min(32, max(0, N - j_cta * 2));
            const int n_sc16 = rows_cta * 9;
            const uint4* s_src = reinterpret_cast<const uint4*>(scales + static_cast<size_t>(j_cta * 2) * 144u);
            uint4* s_dst = reinterpret_cast<uint4*>(sWsc);
            for (int i = tid; i < n_sc16; i += 256) s_dst[i] = s_src[i];
        }
    }
    __syncthreads();

    const int row = j_cta * 2 + sub32;
    float acc[MAX_M];
#pragma unroll
    for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;

    if constexpr (CODEC_KIND == 1) {
        const float* hdr = reinterpret_cast<const float*>(desc.body);
        const float outer = hdr[0] / hdr[1];
        const float outer05 = outer * 0.5f;
        const uint8_t* packed = desc.body + 16;
        const uint8_t* scales = packed + static_cast<size_t>(N) * (D >> 1);
        const int pin_blk = (pin_col >= 0 && pin_col < D) ? (pin_col >> 5) : -1;
        float wpin_lane = 0.0f;
        if (row < N) {
            const uint4* wp16 = reinterpret_cast<const uint4*>(packed + static_cast<size_t>(row) * (D >> 1));
            const uint16_t* ws2 = (D == 2304)
                ? reinterpret_cast<const uint16_t*>(sWsc + sub32 * 144)
                : reinterpret_cast<const uint16_t*>(scales + static_cast<size_t>(row) * (D >> 4));
            if (D == 2304) {
#pragma unroll 3
                for (int it = 0; it < 9; ++it) {
                    const int blk = sl + it * 8;
                    const uint4 w = wp16[blk];
                    const uint32_t sp2 = ws2[blk];
                    const float s0 = ue4m3_pos_f32(sp2 & 0xFFu);
                    const float s1 = ue4m3_pos_f32(sp2 >> 8);
                    if (blk == pin_blk) {
                        const int sub_c = pin_col & 31;
                        const uint32_t ww = (sub_c < 8) ? w.x : ((sub_c < 16) ? w.y : ((sub_c < 24) ? w.z : w.w));
                        const uint32_t nib = (ww >> ((sub_c & 7) * 4)) & 0xFu;
                        wpin_lane = strata::inkling2::hip::sf4_e2m1_f32(nib) * ((sub_c < 16) ? s0 : s1) * outer;
                    }
                    uint32_t d0, d1, d2, d3, d4, d5, d6, d7;
                    sf4_u32_to_i8x8_perm(w.x, d0, d1);
                    sf4_u32_to_i8x8_perm(w.y, d2, d3);
                    sf4_u32_to_i8x8_perm(w.z, d4, d5);
                    sf4_u32_to_i8x8_perm(w.w, d6, d7);
#pragma unroll
                    for (int m = 0; m < MAX_M; ++m) {
                        if (m < m_e) {
                            const uint4 a0 = *reinterpret_cast<const uint4*>(sX + m * 2304 + (blk << 5));
                            const uint4 a1 = *reinterpret_cast<const uint4*>(sX + m * 2304 + (blk << 5) + 16);
                            int p0 = sdot4_i32(static_cast<int>(d0), static_cast<int>(a0.x), 0);
                            p0 = sdot4_i32(static_cast<int>(d1), static_cast<int>(a0.y), p0);
                            p0 = sdot4_i32(static_cast<int>(d2), static_cast<int>(a0.z), p0);
                            p0 = sdot4_i32(static_cast<int>(d3), static_cast<int>(a0.w), p0);
                            int p1 = sdot4_i32(static_cast<int>(d4), static_cast<int>(a1.x), 0);
                            p1 = sdot4_i32(static_cast<int>(d5), static_cast<int>(a1.y), p1);
                            p1 = sdot4_i32(static_cast<int>(d6), static_cast<int>(a1.z), p1);
                            p1 = sdot4_i32(static_cast<int>(d7), static_cast<int>(a1.w), p1);
                            acc[m] = fmaf(static_cast<float>(p0) * s0 + static_cast<float>(p1) * s1, sXs[m * 72 + blk], acc[m]);
                        }
                    }
                }
            } else {
                for (int blk = sl; blk < nb32; blk += 8) {
                    const uint4 w = wp16[blk];
                    const uint32_t sp2 = ws2[blk];
                    const float s0 = ue4m3_pos_f32(sp2 & 0xFFu);
                    const float s1 = ue4m3_pos_f32(sp2 >> 8);
                    if (blk == pin_blk) {
                        const int sub_c = pin_col & 31;
                        const uint32_t ww = (sub_c < 8) ? w.x : ((sub_c < 16) ? w.y : ((sub_c < 24) ? w.z : w.w));
                        const uint32_t nib = (ww >> ((sub_c & 7) * 4)) & 0xFu;
                        wpin_lane = strata::inkling2::hip::sf4_e2m1_f32(nib) * ((sub_c < 16) ? s0 : s1) * outer;
                    }
                    uint32_t d0, d1, d2, d3, d4, d5, d6, d7;
                    sf4_u32_to_i8x8_perm(w.x, d0, d1);
                    sf4_u32_to_i8x8_perm(w.y, d2, d3);
                    sf4_u32_to_i8x8_perm(w.z, d4, d5);
                    sf4_u32_to_i8x8_perm(w.w, d6, d7);
#pragma unroll
                    for (int m = 0; m < MAX_M; ++m) {
                        if (m < m_e) {
                            const uint4 a0 = *reinterpret_cast<const uint4*>(sX + m * D + (blk << 5));
                            const uint4 a1 = *reinterpret_cast<const uint4*>(sX + m * D + (blk << 5) + 16);
                            int p0 = sdot4_i32(static_cast<int>(d0), static_cast<int>(a0.x), 0);
                            p0 = sdot4_i32(static_cast<int>(d1), static_cast<int>(a0.y), p0);
                            p0 = sdot4_i32(static_cast<int>(d2), static_cast<int>(a0.z), p0);
                            p0 = sdot4_i32(static_cast<int>(d3), static_cast<int>(a0.w), p0);
                            int p1 = sdot4_i32(static_cast<int>(d4), static_cast<int>(a1.x), 0);
                            p1 = sdot4_i32(static_cast<int>(d5), static_cast<int>(a1.y), p1);
                            p1 = sdot4_i32(static_cast<int>(d6), static_cast<int>(a1.z), p1);
                            p1 = sdot4_i32(static_cast<int>(d7), static_cast<int>(a1.w), p1);
                            acc[m] = fmaf(static_cast<float>(p0) * s0 + static_cast<float>(p1) * s1, sXs[m * nb32 + blk], acc[m]);
                        }
                    }
                }
            }
        }
        const float wpin = (pin_blk >= 0) ? __shfl(wpin_lane, ((sub32 & 3) << 3) | (pin_blk & 7), 32) : 0.0f;
#pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            float s = acc[m];
            s += __shfl_xor(s, 4, 32);
            s += __shfl_xor(s, 2, 32);
            s += __shfl_xor(s, 1, 32);
            s = fmaf(wpin, sXp[m], s * outer05);
            const float up_v = __shfl_down(s, 8, 32);
            if (sl == 0 && (sub32 & 1) == 0 && m < m_e) {
                s_act[m][sub32 >> 1] = situ_f32(s, up_v, beta, lb);
            }
        }
    } else {
        const uint8_t* W = desc.body;
        const uint8_t* S = W + static_cast<size_t>(N) * D;
        if (row < N) {
            if (D == 2304) {
#pragma unroll 2
                for (int it = 0; it < 9; ++it) {
                    const int blk = sl + it * 8;
                    const float sc = ue8m0_to_f32(S[static_cast<size_t>(row) * 72 + blk]);
                    const uint4* wb = reinterpret_cast<const uint4*>(W + static_cast<size_t>(row) * 2304 + (blk << 5));
                    const uint4 wv0 = wb[0], wv1 = wb[1];
                    const uint32_t ww[8] = {wv0.x, wv0.y, wv0.z, wv0.w, wv1.x, wv1.y, wv1.z, wv1.w};
                    uint32_t wh[16];
#pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        const uint32_t a = ww[q * 2 + 0], c = ww[q * 2 + 1];
                        wh[q * 4 + 0] = e4m3x2_to_f16x2_u32(a & 0xFFu, (a >> 8) & 0xFFu);
                        wh[q * 4 + 1] = e4m3x2_to_f16x2_u32((a >> 16) & 0xFFu, (a >> 24) & 0xFFu);
                        wh[q * 4 + 2] = e4m3x2_to_f16x2_u32(c & 0xFFu, (c >> 8) & 0xFFu);
                        wh[q * 4 + 3] = e4m3x2_to_f16x2_u32((c >> 16) & 0xFFu, (c >> 24) & 0xFFu);
                    }
#pragma unroll
                    for (int m = 0; m < MAX_M; ++m) {
                        if (m < m_e) {
                            const uint4* xp = reinterpret_cast<const uint4*>(sX + m * 2304 + (blk << 5));
                            float d = 0.0f;
#pragma unroll
                            for (int q = 0; q < 4; ++q) {
                                const uint4 xv = xp[q];
                                d = fdot2_f32(wh[q * 4 + 0], xv.x, d);
                                d = fdot2_f32(wh[q * 4 + 1], xv.y, d);
                                d = fdot2_f32(wh[q * 4 + 2], xv.z, d);
                                d = fdot2_f32(wh[q * 4 + 3], xv.w, d);
                            }
                            acc[m] = fmaf(d, sc, acc[m]);
                        }
                    }
                }
            } else {
                for (int blk = sl; blk < nb32; blk += 8) {
                    const float sc = ue8m0_to_f32(S[static_cast<size_t>(row) * nb32 + blk]);
                    const uint4* wb = reinterpret_cast<const uint4*>(W + static_cast<size_t>(row) * D + (blk << 5));
                    const uint4 wv0 = wb[0], wv1 = wb[1];
                    const uint32_t ww[8] = {wv0.x, wv0.y, wv0.z, wv0.w, wv1.x, wv1.y, wv1.z, wv1.w};
                    uint32_t wh[16];
#pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        const uint32_t a = ww[q * 2 + 0], c = ww[q * 2 + 1];
                        wh[q * 4 + 0] = e4m3x2_to_f16x2_u32(a & 0xFFu, (a >> 8) & 0xFFu);
                        wh[q * 4 + 1] = e4m3x2_to_f16x2_u32((a >> 16) & 0xFFu, (a >> 24) & 0xFFu);
                        wh[q * 4 + 2] = e4m3x2_to_f16x2_u32(c & 0xFFu, (c >> 8) & 0xFFu);
                        wh[q * 4 + 3] = e4m3x2_to_f16x2_u32((c >> 16) & 0xFFu, (c >> 24) & 0xFFu);
                    }
#pragma unroll
                    for (int m = 0; m < MAX_M; ++m) {
                        if (m < m_e) {
                            const uint4* xp = reinterpret_cast<const uint4*>(sX + m * D + (blk << 5));
                            float d = 0.0f;
#pragma unroll
                            for (int q = 0; q < 4; ++q) {
                                const uint4 xv = xp[q];
                                d = fdot2_f32(wh[q * 4 + 0], xv.x, d);
                                d = fdot2_f32(wh[q * 4 + 1], xv.y, d);
                                d = fdot2_f32(wh[q * 4 + 2], xv.z, d);
                                d = fdot2_f32(wh[q * 4 + 3], xv.w, d);
                            }
                            acc[m] = fmaf(d, sc, acc[m]);
                        }
                    }
                }
            }
        }
#pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            float s = acc[m];
            s += __shfl_xor(s, 4, 32);
            s += __shfl_xor(s, 2, 32);
            s += __shfl_xor(s, 1, 32);
            const float up_v = __shfl_down(s, 8, 32);
            if (sl == 0 && (sub32 & 1) == 0 && m < m_e) {
                s_act[m][sub32 >> 1] = situ_f32(s, up_v, beta, lb);
            }
        }
    }
    __syncthreads();

    if (wave < m_e && lane < 16) {
        const int j = j_cta + lane;
        const float v = (j < inter) ? s_act[wave][lane] : 0.0f;
        const size_t row_out = static_cast<size_t>(beg + wave);
        if constexpr (CODEC_KIND == 1) {
            float am = fabsf(v);
            am = fmaxf(am, __shfl_xor(am, 1, 32));
            am = fmaxf(am, __shfl_xor(am, 2, 32));
            am = fmaxf(am, __shfl_xor(am, 4, 32));
            am = fmaxf(am, __shfl_xor(am, 8, 32));
            const float inv = (am > 0.0f) ? (127.0f / am) : 0.0f;
            if (j < inter) {
                int q = __float2int_rn(v * inv);
                q = q < -127 ? -127 : (q > 127 ? 127 : q);
                act_q8[row_out * inter + j] = static_cast<int8_t>(q);
            }
            if (lane == 0) {
                act_d16[row_out * (inter >> 4) + blockIdx.x] = am * (1.0f / 127.0f);
            }
        } else {
            if (j < inter) act_f16[row_out * inter + j] = static_cast<half_t>(v);
        }
    }
#else
    (void)exps; (void)exp_off; (void)bucket_tok; (void)small_eids; (void)meta;
    (void)X_q8; (void)X_sc; (void)X_pin; (void)X_f16; (void)act_q8; (void)act_d16; (void)act_f16;
    (void)D; (void)inter; (void)pin_col; (void)beta; (void)lb;
#endif
}

// Row-Pair Zero-Idle, Full-128B-Cache-Line Multi-Row Active-Expert w2 (1 <= m_e <= MAX_M):
// 32 sub-warps of 8 lanes = 32 row-pairs (64 D rows/CTA!): inter=1152 -> 2*nb32=72 -> 9 EXACT 128B iterations (0% idle lanes!).
// Non-persistent 2D Grid: ((D + 63) / 64, max_small), Block: 256
template <int CODEC_KIND, int MAX_M>
__global__ void __launch_bounds__(256, 2) k_r9700_moe_active_w2_kcoal(
    const GpuExpertDesc* __restrict__ exps,
    const int32_t* __restrict__ exp_off,
    const int32_t* __restrict__ small_eids,
    const int32_t* __restrict__ meta,      // [3]=n_small
    const int8_t* __restrict__ act_q8,
    const float* __restrict__ act_d16,
    const half_t* __restrict__ act_f16,
    float* __restrict__ bucket_y,
    int D, int inter) {
#if INK_R9700_DEV
    const int s_idx = blockIdx.y;
    if (s_idx >= meta[3]) return;
    const int r_cta = blockIdx.x * 64;
    if (r_cta >= D) return;

    const int eid = small_eids[s_idx];
    const GpuExpertDesc desc = exps[eid];
    if (!desc.body) return;
    const int beg = exp_off[eid];
    const int m_e = min(MAX_M, exp_off[eid + 1] - beg);
    if (m_e <= 0) return;

    using ActT = typename std::conditional<CODEC_KIND == 1, int8_t, half_t>::type;
    __shared__ alignas(16) ActT sA[MAX_M * 1536];
    __shared__ alignas(16) uint8_t sWsc[(CODEC_KIND == 1) ? (64 * 96) : 16];
    __shared__ float sAd[MAX_M * 96];

    const int tid = threadIdx.x;
    const int sub32 = tid >> 3;   // 0..31 (32 row-pairs = 64 D-rows per CTA!)
    const int sl = tid & 7;       // 0..7  (8 lanes per row-pair = 128B full cache line!)
    const int nb32 = inter >> 5;
    const int nb16 = inter >> 4;
    const bool use_lds_wsc = ((nb16 & 3) == 0 && nb16 <= 96);

    for (int m = 0; m < m_e; ++m) {
        const size_t row_i = static_cast<size_t>(beg + m);
        if constexpr (CODEC_KIND == 1) {
            const uint4* src = reinterpret_cast<const uint4*>(act_q8 + row_i * inter);
            uint4* dst = reinterpret_cast<uint4*>(sA + m * inter);
            for (int i = tid; i < nb16; i += 256) dst[i] = src[i];
            if (tid < nb16) sAd[m * nb16 + tid] = act_d16[row_i * nb16 + tid];
        } else {
            const uint4* src = reinterpret_cast<const uint4*>(act_f16 + row_i * inter);
            uint4* dst = reinterpret_cast<uint4*>(sA + m * inter);
            for (int i = tid; i < (inter >> 3); i += 256) dst[i] = src[i];
        }
    }
    if constexpr (CODEC_KIND == 1) {
        if (use_lds_wsc) {
            const int rows_cta = min(64, max(0, D - r_cta));
            const uint8_t* packed = desc.body + desc.dn_offset;
            const uint8_t* scales = packed + static_cast<size_t>(D) * (inter >> 1);
            const uint32_t* s_src = reinterpret_cast<const uint32_t*>(scales + static_cast<size_t>(r_cta) * nb16);
            uint32_t* s_dst = reinterpret_cast<uint32_t*>(sWsc);
            const int n_u32 = (rows_cta * nb16) >> 2;
            for (int i = tid; i < n_u32; i += 256) s_dst[i] = s_src[i];
        }
    }
    __syncthreads();

    const int row0 = r_cta + sub32 * 2;
    const int row1 = row0 + 1;
    if (row0 >= D) return;
    const bool has_r1 = (row1 < D);
    const int tot_blks = has_r1 ? (2 * nb32) : nb32;

    float acc0[MAX_M], acc1[MAX_M];
#pragma unroll
    for (int m = 0; m < MAX_M; ++m) { acc0[m] = 0.0f; acc1[m] = 0.0f; }

    if constexpr (CODEC_KIND == 1) {
        const float* hdr = reinterpret_cast<const float*>(desc.body);
        const float outer05 = (hdr[2] / hdr[3]) * 0.5f;
        const uint8_t* packed = desc.body + desc.dn_offset;
        const uint8_t* scales = packed + static_cast<size_t>(D) * (inter >> 1);
        const uint4* wp16 = reinterpret_cast<const uint4*>(packed + static_cast<size_t>(row0) * (inter >> 1));
        const uint16_t* ws2 = use_lds_wsc
            ? reinterpret_cast<const uint16_t*>(sWsc + (sub32 * 2) * nb16)
            : reinterpret_cast<const uint16_t*>(scales + static_cast<size_t>(row0) * nb16);
        if (inter == 1152 && has_r1) {
#pragma unroll 3
            for (int it = 0; it < 9; ++it) {
                const int idx = sl + it * 8;
                const bool is_r1 = (idx >= 36);
                const int blk = is_r1 ? (idx - 36) : idx;
                const uint4 w = wp16[idx];
                const uint32_t sp2 = ws2[idx];
                const float s0 = ue4m3_pos_f32(sp2 & 0xFFu);
                const float s1 = ue4m3_pos_f32(sp2 >> 8);
                uint32_t d0, d1, d2, d3, d4, d5, d6, d7;
                sf4_u32_to_i8x8_perm(w.x, d0, d1);
                sf4_u32_to_i8x8_perm(w.y, d2, d3);
                sf4_u32_to_i8x8_perm(w.z, d4, d5);
                sf4_u32_to_i8x8_perm(w.w, d6, d7);
#pragma unroll
                for (int m = 0; m < MAX_M; ++m) {
                    if (m < m_e) {
                        const uint4 a0 = *reinterpret_cast<const uint4*>(sA + m * 1152 + (blk << 5));
                        const uint4 a1 = *reinterpret_cast<const uint4*>(sA + m * 1152 + (blk << 5) + 16);
                        int p0 = sdot4_i32(static_cast<int>(d0), static_cast<int>(a0.x), 0);
                        p0 = sdot4_i32(static_cast<int>(d1), static_cast<int>(a0.y), p0);
                        p0 = sdot4_i32(static_cast<int>(d2), static_cast<int>(a0.z), p0);
                        p0 = sdot4_i32(static_cast<int>(d3), static_cast<int>(a0.w), p0);
                        int p1 = sdot4_i32(static_cast<int>(d4), static_cast<int>(a1.x), 0);
                        p1 = sdot4_i32(static_cast<int>(d5), static_cast<int>(a1.y), p1);
                        p1 = sdot4_i32(static_cast<int>(d6), static_cast<int>(a1.z), p1);
                        p1 = sdot4_i32(static_cast<int>(d7), static_cast<int>(a1.w), p1);
                        const float term = fmaf(static_cast<float>(p0), s0 * sAd[m * 72 + blk * 2 + 0],
                                                static_cast<float>(p1) * s1 * sAd[m * 72 + blk * 2 + 1]);
                        if (is_r1) acc1[m] += term;
                        else       acc0[m] += term;
                    }
                }
            }
        } else {
            for (int idx = sl; idx < tot_blks; idx += 8) {
                const bool is_r1 = (idx >= nb32);
                const int blk = is_r1 ? (idx - nb32) : idx;
                const uint4 w = wp16[idx];
                const uint32_t sp2 = ws2[idx];
                const float s0 = ue4m3_pos_f32(sp2 & 0xFFu);
                const float s1 = ue4m3_pos_f32(sp2 >> 8);
                uint32_t d0, d1, d2, d3, d4, d5, d6, d7;
                sf4_u32_to_i8x8_perm(w.x, d0, d1);
                sf4_u32_to_i8x8_perm(w.y, d2, d3);
                sf4_u32_to_i8x8_perm(w.z, d4, d5);
                sf4_u32_to_i8x8_perm(w.w, d6, d7);
#pragma unroll
                for (int m = 0; m < MAX_M; ++m) {
                    if (m < m_e) {
                        const uint4 a0 = *reinterpret_cast<const uint4*>(sA + m * inter + (blk << 5));
                        const uint4 a1 = *reinterpret_cast<const uint4*>(sA + m * inter + (blk << 5) + 16);
                        int p0 = sdot4_i32(static_cast<int>(d0), static_cast<int>(a0.x), 0);
                        p0 = sdot4_i32(static_cast<int>(d1), static_cast<int>(a0.y), p0);
                        p0 = sdot4_i32(static_cast<int>(d2), static_cast<int>(a0.z), p0);
                        p0 = sdot4_i32(static_cast<int>(d3), static_cast<int>(a0.w), p0);
                        int p1 = sdot4_i32(static_cast<int>(d4), static_cast<int>(a1.x), 0);
                        p1 = sdot4_i32(static_cast<int>(d5), static_cast<int>(a1.y), p1);
                        p1 = sdot4_i32(static_cast<int>(d6), static_cast<int>(a1.z), p1);
                        p1 = sdot4_i32(static_cast<int>(d7), static_cast<int>(a1.w), p1);
                        const float term = fmaf(static_cast<float>(p0), s0 * sAd[m * nb16 + blk * 2 + 0],
                                                static_cast<float>(p1) * s1 * sAd[m * nb16 + blk * 2 + 1]);
                        if (is_r1) acc1[m] += term;
                        else       acc0[m] += term;
                    }
                }
            }
        }
#pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            float s0 = acc0[m], s1 = acc1[m];
            s0 += __shfl_xor(s0, 4, 32); s0 += __shfl_xor(s0, 2, 32); s0 += __shfl_xor(s0, 1, 32);
            s1 += __shfl_xor(s1, 4, 32); s1 += __shfl_xor(s1, 2, 32); s1 += __shfl_xor(s1, 1, 32);
            if (sl == 0 && m < m_e) {
                bucket_y[static_cast<size_t>(beg + m) * D + row0] = s0 * outer05;
                if (has_r1) bucket_y[static_cast<size_t>(beg + m) * D + row1] = s1 * outer05;
            }
        }
    } else {
        const uint8_t* W = desc.body + desc.dn_offset;
        const uint8_t* S = W + static_cast<size_t>(D) * inter;
        if (inter == 1152 && has_r1) {
#pragma unroll 2
            for (int it = 0; it < 9; ++it) {
                const int idx = sl + it * 8;
                const bool is_r1 = (idx >= 36);
                const int blk = is_r1 ? (idx - 36) : idx;
                const float sc = ue8m0_to_f32(S[static_cast<size_t>(row0) * 36 + idx]);
                const uint4* wb = reinterpret_cast<const uint4*>(W + static_cast<size_t>(row0) * 1152 + (idx << 5));
                const uint4 wv0 = wb[0], wv1 = wb[1];
                const uint32_t ww[8] = {wv0.x, wv0.y, wv0.z, wv0.w, wv1.x, wv1.y, wv1.z, wv1.w};
                uint32_t wh[16];
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const uint32_t a = ww[q * 2 + 0], c = ww[q * 2 + 1];
                    wh[q * 4 + 0] = e4m3x2_to_f16x2_u32(a & 0xFFu, (a >> 8) & 0xFFu);
                    wh[q * 4 + 1] = e4m3x2_to_f16x2_u32((a >> 16) & 0xFFu, (a >> 24) & 0xFFu);
                    wh[q * 4 + 2] = e4m3x2_to_f16x2_u32(c & 0xFFu, (c >> 8) & 0xFFu);
                    wh[q * 4 + 3] = e4m3x2_to_f16x2_u32((c >> 16) & 0xFFu, (c >> 24) & 0xFFu);
                }
#pragma unroll
                for (int m = 0; m < MAX_M; ++m) {
                    if (m < m_e) {
                        const uint4* xp = reinterpret_cast<const uint4*>(sA + m * 1152 + (blk << 5));
                        float d = 0.0f;
#pragma unroll
                        for (int q = 0; q < 4; ++q) {
                            const uint4 xv = xp[q];
                            d = fdot2_f32(wh[q * 4 + 0], xv.x, d);
                            d = fdot2_f32(wh[q * 4 + 1], xv.y, d);
                            d = fdot2_f32(wh[q * 4 + 2], xv.z, d);
                            d = fdot2_f32(wh[q * 4 + 3], xv.w, d);
                        }
                        if (is_r1) acc1[m] = fmaf(d, sc, acc1[m]);
                        else       acc0[m] = fmaf(d, sc, acc0[m]);
                    }
                }
            }
        } else {
            for (int idx = sl; idx < tot_blks; idx += 8) {
                const bool is_r1 = (idx >= nb32);
                const int blk = is_r1 ? (idx - nb32) : idx;
                const float sc = ue8m0_to_f32(S[static_cast<size_t>(row0) * nb32 + idx]);
                const uint4* wb = reinterpret_cast<const uint4*>(W + static_cast<size_t>(row0) * inter + (idx << 5));
                const uint4 wv0 = wb[0], wv1 = wb[1];
                const uint32_t ww[8] = {wv0.x, wv0.y, wv0.z, wv0.w, wv1.x, wv1.y, wv1.z, wv1.w};
                uint32_t wh[16];
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const uint32_t a = ww[q * 2 + 0], c = ww[q * 2 + 1];
                    wh[q * 4 + 0] = e4m3x2_to_f16x2_u32(a & 0xFFu, (a >> 8) & 0xFFu);
                    wh[q * 4 + 1] = e4m3x2_to_f16x2_u32((a >> 16) & 0xFFu, (a >> 24) & 0xFFu);
                    wh[q * 4 + 2] = e4m3x2_to_f16x2_u32(c & 0xFFu, (c >> 8) & 0xFFu);
                    wh[q * 4 + 3] = e4m3x2_to_f16x2_u32((c >> 16) & 0xFFu, (c >> 24) & 0xFFu);
                }
#pragma unroll
                for (int m = 0; m < MAX_M; ++m) {
                    if (m < m_e) {
                        const uint4* xp = reinterpret_cast<const uint4*>(sA + m * inter + (blk << 5));
                        float d = 0.0f;
#pragma unroll
                        for (int q = 0; q < 4; ++q) {
                            const uint4 xv = xp[q];
                            d = fdot2_f32(wh[q * 4 + 0], xv.x, d);
                            d = fdot2_f32(wh[q * 4 + 1], xv.y, d);
                            d = fdot2_f32(wh[q * 4 + 2], xv.z, d);
                            d = fdot2_f32(wh[q * 4 + 3], xv.w, d);
                        }
                        if (is_r1) acc1[m] = fmaf(d, sc, acc1[m]);
                        else       acc0[m] = fmaf(d, sc, acc0[m]);
                    }
                }
            }
        }
#pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            float s0 = acc0[m], s1 = acc1[m];
            s0 += __shfl_xor(s0, 4, 32); s0 += __shfl_xor(s0, 2, 32); s0 += __shfl_xor(s0, 1, 32);
            s1 += __shfl_xor(s1, 4, 32); s1 += __shfl_xor(s1, 2, 32); s1 += __shfl_xor(s1, 1, 32);
            if (sl == 0 && m < m_e) {
                bucket_y[static_cast<size_t>(beg + m) * D + row0] = s0;
                if (has_r1) bucket_y[static_cast<size_t>(beg + m) * D + row1] = s1;
            }
        }
    }
#else
    (void)exps; (void)exp_off; (void)small_eids; (void)meta;
    (void)act_q8; (void)act_d16; (void)act_f16; (void)bucket_y; (void)D; (void)inter;
#endif
}

// =================================================================================================
// 5. Full-200K Q4_g32 Unembed Screen (259 MiB) + Exact S6_K Top-512 Rescore (0.45 ms vs 1.78 ms!)
//    Used across: M=1..16 Decode/Verify, C64 CandRows (wmma_i8_k32!), and DFlash 2 Head!
// =================================================================================================

// Build two's-complement Q4_g32 [V, D/2] + half_t scales [V, D/32] from packed unembed (S6_K / BF16 / Q8 / F32).
// Nibble layout matches hdf2: byte j holds element j (low nibble) and element j+16 (high nibble), signed [-8..+7]!
// Grid: ((V + 7) / 8,), Block: 256 (1 wave per vocab row)
__global__ void __launch_bounds__(256) k_r9700_build_unembed_q4_g32(
    const uint8_t* __restrict__ unemb_raw,
    int fmt, int vocab_rows,
    uint8_t* __restrict__ dst_q4,          // [V, D / 2]
    half_t* __restrict__ dst_sc32,         // [V, D / 32]
    int V, int D) {
#if INK_R9700_DEV
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int v = blockIdx.x * 8 + wave;
    if (v >= V) return;

    const int nb32 = D >> 5;
    uint8_t* q_row = dst_q4 + static_cast<size_t>(v) * (D >> 1);
    half_t* s_row = dst_sc32 + static_cast<size_t>(v) * nb32;

    const int sb_b = (fmt == strata::inkling2::hip::CODE_S6_K) ? 198 : strata::inkling2::hip::sk_sb_bytes(fmt);
    const int nsb = D >> 8;

    for (int b = 0; b < nb32; ++b) {
        const int col = (b << 5) + lane;
        float w = 0.0f;
        if (fmt == 102) {
            w = bf16_to_f32(reinterpret_cast<const uint16_t*>(unemb_raw)[static_cast<size_t>(v) * D + col]);
        } else if (fmt == 101) {
            w = reinterpret_cast<const float*>(unemb_raw)[static_cast<size_t>(v) * D + col];
        } else if (fmt == 100) {
            const float rsc = reinterpret_cast<const float*>(unemb_raw)[v];
            const int8_t qw = reinterpret_cast<const int8_t*>(unemb_raw + static_cast<size_t>(vocab_rows) * 4)[static_cast<size_t>(v) * D + col];
            w = static_cast<float>(qw) * rsc;
        } else {
            const int sb = col >> 8;
            const int in_sb = col & 255;
            const int j8 = in_sb & ~7;
            const uint8_t* blk = unemb_raw + (static_cast<size_t>(v) * nsb + sb) * sb_b;
            const float eff = strata::inkling2::hip::decode_sk_sub_eff_i8(blk, fmt, j8 >> 6);
            const uint4 wv = strata::inkling2::hip::decode_sk_8_unscaled_f16(blk + 6, fmt, j8);
            const half_t* hp = reinterpret_cast<const half_t*>(&wv);
            w = static_cast<float>(hp[in_sb & 7]) * eff;
        }
        const float am = wave32_max(fabsf(w));
        const float sc = (am > 0.0f) ? (am * (1.0f / 7.0f)) : 1.0f;
        const float inv = (am > 0.0f) ? (7.0f / am) : 0.0f;
        int q = __float2int_rn(w * inv);
        q = q < -8 ? -8 : (q > 7 ? 7 : q);
        const int hi_q = __shfl_down(q, 16, 32);
        if (lane < 16) {
            q_row[b * 16 + lane] = static_cast<uint8_t>((q & 0xF) | ((hi_q & 0xF) << 4));
        }
        if (lane == 0) s_row[b] = static_cast<half_t>(sc);
    }
#else
    (void)unemb_raw; (void)fmt; (void)vocab_rows; (void)dst_q4; (void)dst_sc32; (void)V; (void)D;
#endif
}

// Fast Zero-Tail 1-Pass Full-200K Q4_g32 Screen for M = 1..16 rows:
// 32 sub-warps of 8 lanes (32 vocab rows/CTA, nb32=72 -> 9 EXACT iterations = 0% tail waste, 4x parallel SFU LSE!).
// Grid: (256, n_mchunks), Block: 256
template <int MC, bool WANT_LSE, bool NT_LOAD = false>
__global__ void __launch_bounds__(256, 2) k_r9700_screen_q4_top2(
    const uint8_t* __restrict__ W_q4,      // [V, D/2]
    const half_t* __restrict__ W_sc32,     // [V, D/32]
    const int8_t* __restrict__ X_q8,       // [M, D]
    const float* __restrict__ X_sc32,      // [M, D/32]
    const int32_t* __restrict__ want_idx,  // [M] or nullptr (maps row m -> X_q8 row want_idx[m])
    int32_t* __restrict__ cand_idx_out,    // [M, 512]
    float2* __restrict__ part_lse_out,     // [M, 256] when WANT_LSE (x=max_cap, y=sum_exp)
    int M, int V, int D, float softcap) {
#if INK_R9700_DEV
    __shared__ alignas(16) int8_t sXq[MC * 2304];
    __shared__ float sXs[MC * 72];
    __shared__ float s_v1[32], s_v2[32];
    __shared__ int32_t s_i1[32], s_i2[32];
    __shared__ float s_lse_m[32], s_lse_s[32];

    const int tid = threadIdx.x;
    const int sub32 = tid >> 3;            // 0..31
    const int sl = tid & 7;                // 0..7
    const int blk_id = blockIdx.x;         // 0..255
    const int m0 = blockIdx.y * MC;
    const int mrows = min(MC, M - m0);
    if (mrows <= 0) return;

    const int nb32 = D >> 5;
    for (int m = 0; m < mrows; ++m) {
        const int src_r = want_idx ? want_idx[m0 + m] : (m0 + m);
        const uint4* src = reinterpret_cast<const uint4*>(X_q8 + static_cast<size_t>(src_r) * D);
        uint4* dst = reinterpret_cast<uint4*>(sXq + m * D);
        for (int i = tid; i < (D >> 4); i += 256) dst[i] = src[i];
        if (tid < nb32) sXs[m * nb32 + tid] = X_sc32[static_cast<size_t>(src_r) * nb32 + tid];
    }
    __syncthreads();

    float bv1[MC], bv2[MC];
    int32_t bi1[MC], bi2[MC];
    float lse_m[MC], lse_s[MC];
#pragma unroll
    for (int m = 0; m < MC; ++m) {
        bv1[m] = bv2[m] = -1e38f;
        bi1[m] = bi2[m] = 0;
        lse_m[m] = -1e38f;
        lse_s[m] = 0.0f;
    }

    const float inv_cap = (softcap > 0.0f) ? (1.0f / softcap) : 0.0f;
    for (int v = blk_id * 32 + sub32; v < V; v += 256 * 32) {
        const uint4* w16 = reinterpret_cast<const uint4*>(W_q4 + static_cast<size_t>(v) * (D >> 1));
        const half_t* wsr = W_sc32 + static_cast<size_t>(v) * nb32;
        float acc[MC];
#pragma unroll
        for (int m = 0; m < MC; ++m) acc[m] = 0.0f;

        for (int b = sl; b < nb32; b += 8) {
            const uint4 w = NT_LOAD ? load_u128_nt(w16 + b) : w16[b];
            const float ws = static_cast<float>(wsr[b]) * (1.0f / 16.0f);
            const uint32_t lo0 = (w.x << 4) & 0xF0F0F0F0u, lo1 = (w.y << 4) & 0xF0F0F0F0u;
            const uint32_t lo2 = (w.z << 4) & 0xF0F0F0F0u, lo3 = (w.w << 4) & 0xF0F0F0F0u;
            const uint32_t hi0 = w.x & 0xF0F0F0F0u, hi1 = w.y & 0xF0F0F0F0u;
            const uint32_t hi2 = w.z & 0xF0F0F0F0u, hi3 = w.w & 0xF0F0F0F0u;
#pragma unroll
            for (int m = 0; m < MC; ++m) {
                if (m < mrows) {
                    const uint4 a0 = *reinterpret_cast<const uint4*>(sXq + m * D + (b << 5));
                    const uint4 a1 = *reinterpret_cast<const uint4*>(sXq + m * D + (b << 5) + 16);
                    int p = sdot4_i32(static_cast<int>(lo0), static_cast<int>(a0.x), 0);
                    p = sdot4_i32(static_cast<int>(lo1), static_cast<int>(a0.y), p);
                    p = sdot4_i32(static_cast<int>(lo2), static_cast<int>(a0.z), p);
                    p = sdot4_i32(static_cast<int>(lo3), static_cast<int>(a0.w), p);
                    p = sdot4_i32(static_cast<int>(hi0), static_cast<int>(a1.x), p);
                    p = sdot4_i32(static_cast<int>(hi1), static_cast<int>(a1.y), p);
                    p = sdot4_i32(static_cast<int>(hi2), static_cast<int>(a1.z), p);
                    p = sdot4_i32(static_cast<int>(hi3), static_cast<int>(a1.w), p);
                    acc[m] = fmaf(static_cast<float>(p), ws * sXs[m * nb32 + b], acc[m]);
                }
            }
        }

#pragma unroll
        for (int m = 0; m < MC; ++m) {
            if (m < mrows) {
                float z = acc[m];
                z += __shfl_xor(z, 4, 32);
                z += __shfl_xor(z, 2, 32);
                z += __shfl_xor(z, 1, 32);
                if (sl == 0) {
                    if (z > bv1[m]) { bv2[m] = bv1[m]; bi2[m] = bi1[m]; bv1[m] = z; bi1[m] = v; }
                    else if (z > bv2[m]) { bv2[m] = z; bi2[m] = v; }
                    if constexpr (WANT_LSE) {
                        const float cz = (softcap > 0.0f) ? (softcap * tanhf(z * inv_cap)) : z;
                        const float nm = fmaxf(lse_m[m], cz);
                        const float al = (lse_s[m] > 0.0f) ? __expf(lse_m[m] - nm) : 0.0f;
                        lse_s[m] = lse_s[m] * al + __expf(cz - nm);
                        lse_m[m] = nm;
                    }
                }
            }
        }
    }

    for (int m = 0; m < mrows; ++m) {
        if (sl == 0) {
            s_v1[sub32] = bv1[m]; s_i1[sub32] = bi1[m];
            s_v2[sub32] = bv2[m]; s_i2[sub32] = bi2[m];
            if constexpr (WANT_LSE) { s_lse_m[sub32] = lse_m[m]; s_lse_s[sub32] = lse_s[m]; }
        }
        __syncthreads();
        if (tid < 32) {
            float v1 = s_v1[tid], v2 = s_v2[tid];
            int32_t i1 = s_i1[tid], i2 = s_i2[tid];
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const float ov1 = __shfl_xor(v1, off, 32), ov2 = __shfl_xor(v2, off, 32);
                const int32_t oi1 = __shfl_xor(i1, off, 32), oi2 = __shfl_xor(i2, off, 32);
                if (ov1 > v1 || (ov1 == v1 && oi1 < i1)) { v2 = v1; i2 = i1; v1 = ov1; i1 = oi1; }
                else if (ov1 > v2 || (ov1 == v2 && oi1 < i2)) { v2 = ov1; i2 = oi1; }
                if (ov2 > v1 || (ov2 == v1 && oi2 < i1)) { v2 = v1; i2 = i1; v1 = ov2; i1 = oi2; }
                else if (ov2 > v2 || (ov2 == v2 && oi2 < i2)) { v2 = ov2; i2 = oi2; }
            }
            float gm = -1e38f, gs = 0.0f;
            if constexpr (WANT_LSE) {
                const float lm = (s_lse_s[tid] > 0.0f) ? s_lse_m[tid] : -1e38f;
                gm = wave32_max(lm);
                gs = wave32_sum((gm > -1e30f && s_lse_s[tid] > 0.0f) ? (s_lse_s[tid] * __expf(s_lse_m[tid] - gm)) : 0.0f);
            }
            if (tid == 0) {
                const size_t base = static_cast<size_t>(m0 + m) * 512 + blk_id * 2;
                cand_idx_out[base + 0] = i1;
                cand_idx_out[base + 1] = i2;
                if constexpr (WANT_LSE) {
                    part_lse_out[static_cast<size_t>(m0 + m) * 256 + blk_id] = make_float2(gm, gs);
                }
            }
        }
        __syncthreads();
    }
#else
    (void)W_q4; (void)W_sc32; (void)X_q8; (void)X_sc32; (void)want_idx;
    (void)cand_idx_out; (void)part_lse_out; (void)M; (void)V; (void)D; (void)softcap;
#endif
}

// High-Batch (M >= 17, e.g. C64 B=64..192) Q4_g32 WMMA Unembed Screen (383 TOPS wmma_i8_k32!):
// Scores 512-vocab slices per CTA across BM=64 query rows and writes Top-2 candidate ids per slice (= 784 <= 1024 cands/row,
// or 784->512)! Let's use S_COLS = 768 (261 slices <= 262 -> 524 cands? Even cleaner: 256 slices of ceil(V/256) = 800 cols = 5 tiles of 160?
// Simplest & fastest: 256 slices of 64*13 = 832 cols (241 slices cover V=200058! Pad 241..255 with id 0 -> exact 512 cands/row!).
// Grid: (256, (M + 63) / 64), Block: 256 (BM=64, BN=64 per inner pass x 13 passes = 832 vocab rows/CTA!)
template <bool WANT_LSE = false>
__global__ void __launch_bounds__(256, 2) k_r9700_screen_q4_wmma_64(
    const uint8_t* __restrict__ W_q4,      // [V, D/2]
    const half_t* __restrict__ W_sc32,     // [V, D/32]
    const int8_t* __restrict__ X_q8,       // [B_src, D]
    const float* __restrict__ X_sc32,      // [B_src, D/32]
    const int32_t* __restrict__ want_idx,  // [M] or nullptr
    int32_t* __restrict__ cand_idx_out,    // [M, 512]
    int M, int V, int D,
    float2* __restrict__ part_lse_out = nullptr,
    float softcap = 0.0f) {
#if INK_R9700_DEV && INK_GFX12
    constexpr int BM = 64, BN = 64, BK = 64, SLICES_PER_CTA = 13;  // 256 * 13 * 64 = 212,992 >= 200,058!
    const int slice_id = blockIdx.x;       // 0..255
    const int m_blk = blockIdx.y * BM;
    if (m_blk >= M) return;

    __shared__ alignas(16) int8_t sAq[BM * BK];     // 4 KB
    __shared__ alignas(16) int8_t sBq[BN * BK];     // 4 KB
    __shared__ float  sAs[BM * 2];                  // 512 B
    __shared__ half_t sBs[BN * 2];                  // 256 B
    __shared__ int32_t sSrcRow[BM];                 // 256 B -> 9 KB LDS!

    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int l16 = lane & 15;
    const int hi = lane >> 4;
    const int wm = wave >> 1;  // 0..3 (4x16 = 64 M-rows)
    const int wn = wave & 1;   // 0..1 (2x32 = 64 N-cols)
    const int nb32 = D >> 5;

    if (tid < BM) {
        const int gm = m_blk + tid;
        sSrcRow[tid] = (gm < M) ? (want_idx ? want_idx[gm] : gm) : 0;
    }
    sync_lds();

    const int v_cta0 = slice_id * (SLICES_PER_CTA * BN);
    if (v_cta0 >= V) {
        if (tid < BM) {
            const int gm = m_blk + tid;
            if (gm < M) {
                cand_idx_out[static_cast<size_t>(gm) * 512 + slice_id * 2 + 0] = 0;
                cand_idx_out[static_cast<size_t>(gm) * 512 + slice_id * 2 + 1] = 0;
                if constexpr (WANT_LSE) {
                    part_lse_out[static_cast<size_t>(gm) * 256 + slice_id] = make_float2(-1e38f, 0.0f);
                }
            }
        }
        return;
    }

    float best_v1[8], best_v2[8];
    int32_t best_i1[8], best_i2[8];
    float lse_m[8], lse_s[8];
    const float inv_cap = (softcap > 0.0f) ? (1.0f / softcap) : 0.0f;
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        best_v1[r] = best_v2[r] = -1e38f;
        best_i1[r] = best_i2[r] = 0;
        lse_m[r] = -1e38f;
        lse_s[r] = 0.0f;
    }

    const int r_x = tid >> 2, b4_x = tid & 3;
    const int r_w = tid >> 1, b32_w = tid & 1;  // 64 rows x 2 blocks of 32 = 128 threads; upper 128 idle on W load

    for (int pass = 0; pass < SLICES_PER_CTA; ++pass) {
        const int n_blk = v_cta0 + pass * BN;
        if (n_blk >= V) break;

        fv8 acc[2] = {fv8_zero(), fv8_zero()};
        for (int k0 = 0; k0 < D; k0 += BK) {
            const int gm = m_blk + r_x;
            if (gm < M) {
                const int sr = sSrcRow[r_x];
                *reinterpret_cast<uint4*>(&sAq[swz64(r_x, b4_x)]) =
                    *reinterpret_cast<const uint4*>(X_q8 + static_cast<size_t>(sr) * D + k0 + b4_x * 16);
                if ((b4_x & 1) == 0) sAs[r_x * 2 + (b4_x >> 1)] = X_sc32[static_cast<size_t>(sr) * nb32 + (k0 >> 5) + (b4_x >> 1)];
            } else {
                *reinterpret_cast<uint4*>(&sAq[swz64(r_x, b4_x)]) = make_uint4(0, 0, 0, 0);
                if ((b4_x & 1) == 0) sAs[r_x * 2 + (b4_x >> 1)] = 0.0f;
            }
            if (tid < 128) {
                const int gv = n_blk + r_w;
                if (gv < V) {
                    const int g32 = (k0 >> 5) + b32_w;
                    const uint4 w = reinterpret_cast<const uint4*>(W_q4 + static_cast<size_t>(gv) * (D >> 1))[g32];
                    const uint4 lo = make_uint4((w.x << 4) & 0xF0F0F0F0u, (w.y << 4) & 0xF0F0F0F0u,
                                                (w.z << 4) & 0xF0F0F0F0u, (w.w << 4) & 0xF0F0F0F0u);
                    const uint4 hiw = make_uint4(w.x & 0xF0F0F0F0u, w.y & 0xF0F0F0F0u,
                                                 w.z & 0xF0F0F0F0u, w.w & 0xF0F0F0F0u);
                    *reinterpret_cast<uint4*>(&sBq[swz64(r_w, b32_w * 2 + 0)]) = lo;
                    *reinterpret_cast<uint4*>(&sBq[swz64(r_w, b32_w * 2 + 1)]) = hiw;
                    sBs[r_w * 2 + b32_w] = W_sc32[static_cast<size_t>(gv) * nb32 + g32];
                } else {
                    *reinterpret_cast<uint4*>(&sBq[swz64(r_w, b32_w * 2 + 0)]) = make_uint4(0, 0, 0, 0);
                    *reinterpret_cast<uint4*>(&sBq[swz64(r_w, b32_w * 2 + 1)]) = make_uint4(0, 0, 0, 0);
                    sBs[r_w * 2 + b32_w] = static_cast<half_t>(0.0f);
                }
            }
            sync_lds();

#pragma unroll
            for (int s = 0; s < 2; ++s) {
                float xd[8];
#pragma unroll
                for (int r = 0; r < 8; ++r) xd[r] = sAs[(wm * 16 + 8 * hi + r) * 2 + s] * (1.0f / 16.0f);
                const iv4 a = __builtin_bit_cast(iv4, *reinterpret_cast<const uint4*>(&sAq[swz64(wm * 16 + l16, 2 * s + hi)]));
                const int nr0 = wn * 32 + l16;
                const int nr1 = wn * 32 + 16 + l16;
                const iv4 b0 = __builtin_bit_cast(iv4, *reinterpret_cast<const uint4*>(&sBq[swz64(nr0, 2 * s + hi)]));
                const iv4 b1 = __builtin_bit_cast(iv4, *reinterpret_cast<const uint4*>(&sBq[swz64(nr1, 2 * s + hi)]));
                const float ws0 = static_cast<float>(sBs[nr0 * 2 + s]);
                const float ws1 = static_cast<float>(sBs[nr1 * 2 + s]);
                const iv8 p0 = strata::inkling2::hip::wmma_i8_k32(a, b0, iv8_zero());
                const iv8 p1 = strata::inkling2::hip::wmma_i8_k32(a, b1, iv8_zero());
#pragma unroll
                for (int r = 0; r < 8; ++r) {
                    acc[0][r] = fmaf(static_cast<float>(p0[r]), xd[r] * ws0, acc[0][r]);
                    acc[1][r] = fmaf(static_cast<float>(p1[r]), xd[r] * ws1, acc[1][r]);
                }
            }
            sync_lds();
        }

#pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            const int gv = n_blk + wn * 32 + ni * 16 + l16;
            if (gv < V) {
#pragma unroll
                for (int r = 0; r < 8; ++r) {
                    const float z = acc[ni][r];
                    if (z > best_v1[r]) { best_v2[r] = best_v1[r]; best_i2[r] = best_i1[r]; best_v1[r] = z; best_i1[r] = gv; }
                    else if (z > best_v2[r]) { best_v2[r] = z; best_i2[r] = gv; }
                    if constexpr (WANT_LSE) {
                        const float cz = (softcap > 0.0f) ? (softcap * tanhf(z * inv_cap)) : z;
                        const float nm = fmaxf(lse_m[r], cz);
                        const float al = (lse_s[r] > 0.0f) ? __expf(lse_m[r] - nm) : 0.0f;
                        lse_s[r] = lse_s[r] * al + __expf(cz - nm);
                        lse_m[r] = nm;
                    }
                }
            }
        }
    }

    // Reduce top-2 per M-row across the 16 N-lanes of each half-wave AND across wn=0 vs wn=1 via LDS!
    __shared__ float s_rv[2][64][2];
    __shared__ int32_t s_ri[2][64][2];
    __shared__ float s_lm[2][64];
    __shared__ float s_ls[2][64];
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        float v1 = best_v1[r], v2 = best_v2[r];
        int32_t i1 = best_i1[r], i2 = best_i2[r];
#pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            const float ov1 = __shfl_xor(v1, off, 32), ov2 = __shfl_xor(v2, off, 32);
            const int32_t oi1 = __shfl_xor(i1, off, 32), oi2 = __shfl_xor(i2, off, 32);
            if (ov1 > v1) { v2 = v1; i2 = i1; v1 = ov1; i1 = oi1; }
            else if (ov1 > v2) { v2 = ov1; i2 = oi1; }
            if (ov2 > v1) { v2 = v1; i2 = i1; v1 = ov2; i1 = oi2; }
            else if (ov2 > v2) { v2 = ov2; i2 = oi2; }
        }
        const int lm_row = wm * 16 + 8 * hi + r;
        if (l16 == 0) {
            s_rv[wn][lm_row][0] = v1; s_ri[wn][lm_row][0] = i1;
            s_rv[wn][lm_row][1] = v2; s_ri[wn][lm_row][1] = i2;
        }
        if constexpr (WANT_LSE) {
            float hm = (lse_s[r] > 0.0f) ? lse_m[r] : -1e38f;
#pragma unroll
            for (int off = 8; off > 0; off >>= 1) hm = fmaxf(hm, __shfl_xor(hm, off, 32));
            float hs = (hm > -1e30f && lse_s[r] > 0.0f) ? (lse_s[r] * __expf(lse_m[r] - hm)) : 0.0f;
#pragma unroll
            for (int off = 8; off > 0; off >>= 1) hs += __shfl_xor(hs, off, 32);
            if (l16 == 0) {
                s_lm[wn][lm_row] = hm;
                s_ls[wn][lm_row] = hs;
            }
        }
    }
    sync_lds();

    if (tid < BM) {
        const int gm = m_blk + tid;
        if (gm < M) {
            float g1 = s_rv[0][tid][0], g2 = s_rv[0][tid][1];
            int32_t id1 = s_ri[0][tid][0], id2 = s_ri[0][tid][1];
            for (int k = 0; k < 2; ++k) {
                const float b = s_rv[1][tid][k];
                const int32_t ib = s_ri[1][tid][k];
                if (b > g1) { g2 = g1; id2 = id1; g1 = b; id1 = ib; }
                else if (b > g2) { g2 = b; id2 = ib; }
            }
            cand_idx_out[static_cast<size_t>(gm) * 512 + slice_id * 2 + 0] = id1;
            cand_idx_out[static_cast<size_t>(gm) * 512 + slice_id * 2 + 1] = id2;
            if constexpr (WANT_LSE) {
                const float m0 = s_lm[0][tid], s0 = s_ls[0][tid];
                const float m1 = s_lm[1][tid], s1 = s_ls[1][tid];
                const float gm_lse = fmaxf((s0 > 0.0f) ? m0 : -1e38f, (s1 > 0.0f) ? m1 : -1e38f);
                float gs_lse = 0.0f;
                if (gm_lse > -1e30f) {
                    if (s0 > 0.0f) gs_lse += s0 * __expf(m0 - gm_lse);
                    if (s1 > 0.0f) gs_lse += s1 * __expf(m1 - gm_lse);
                }
                part_lse_out[static_cast<size_t>(gm) * 256 + slice_id] = make_float2(gm_lse, gs_lse);
            }
        }
    }
#else
    (void)W_q4; (void)W_sc32; (void)X_q8; (void)X_sc32; (void)want_idx; (void)cand_idx_out;
    (void)M; (void)V; (void)D; (void)part_lse_out; (void)softcap;
#endif
}

// 1.000-GPU-Wave (1,024 waves = 32 waves/WGP!) BM=16 Q4_g32 WMMA Unembed Screen for M=4..16 (DFlash 2 M=8 head + tree verify!):
//   BM=16, BN=64, BK=64, SLICES_PER_CTA=13 (256 * 13 * 64 = 212,992 >= 200,058!), 5.4 KB LDS = 100% occupancy, 0 idle W-load threads!
//   TOP_PER_SLICE == 1: writes 256 disjoint slice winners/row (for DFlash 2 Top-16, halving S6_K gathers & eliminating O(N^2) dedup!)
//   TOP_PER_SLICE == 2: writes 512 candidates/row (for CandRows Top-128 & greedy argmax)
// Grid: (256, (M + 15) / 16), Block: 128
template <bool WANT_LSE = false, int TOP_PER_SLICE = 2>
__global__ void __launch_bounds__(128, 4) k_r9700_screen_q4_wmma_16(
    const uint8_t* __restrict__ W_q4,      // [V, D/2]
    const half_t* __restrict__ W_sc32,     // [V, D/32]
    const int8_t* __restrict__ X_q8,       // [B_src, D]
    const float* __restrict__ X_sc32,      // [B_src, D/32]
    const int32_t* __restrict__ want_idx,  // [M] or nullptr
    int32_t* __restrict__ cand_idx_out,    // [M, 256 * TOP_PER_SLICE]
    int M, int V, int D,
    float2* __restrict__ part_lse_out = nullptr,
    float softcap = 0.0f) {
#if INK_R9700_DEV && INK_GFX12
    constexpr int BM = 16, BN = 64, BK = 64, SLICES_PER_CTA = 13;
    const int slice_id = blockIdx.x;       // 0..255
    const int m_blk = blockIdx.y * BM;
    if (m_blk >= M) return;

    __shared__ alignas(16) int8_t sAq[BM * BK];     // 1 KB
    __shared__ alignas(16) int8_t sBq[BN * BK];     // 4 KB
    __shared__ float  sAs[BM * 2];                  // 128 B
    __shared__ half_t sBs[BN * 2];                  // 256 B
    __shared__ int32_t sSrcRow[BM];                 // 64 B -> 5.4 KB LDS!

    const int tid = threadIdx.x;    // 0..127
    const int wave = tid >> 5;      // 0..3 (wn = 0..3 -> 4x16 = 64 N-cols!)
    const int lane = tid & 31;
    const int l16 = lane & 15;
    const int hi = lane >> 4;
    const int nb32 = D >> 5;

    if (tid < BM) {
        const int gm = m_blk + tid;
        sSrcRow[tid] = (gm < M) ? (want_idx ? want_idx[gm] : gm) : 0;
    }
    sync_lds();

    const int v_cta0 = slice_id * (SLICES_PER_CTA * BN);
    if (v_cta0 >= V) {
        if (tid < BM) {
            const int gm = m_blk + tid;
            if (gm < M) {
                if constexpr (TOP_PER_SLICE == 1) {
                    cand_idx_out[static_cast<size_t>(gm) * 256 + slice_id] = -1;
                } else {
                    const int32_t pad_id = WANT_LSE ? -1 : 0;
                    cand_idx_out[static_cast<size_t>(gm) * 512 + slice_id * 2 + 0] = pad_id;
                    cand_idx_out[static_cast<size_t>(gm) * 512 + slice_id * 2 + 1] = pad_id;
                }
                if constexpr (WANT_LSE) {
                    part_lse_out[static_cast<size_t>(gm) * 256 + slice_id] = make_float2(-1e38f, 0.0f);
                }
            }
        }
        return;
    }

    float best_v1[8], best_v2[8];
    int32_t best_i1[8], best_i2[8];
    float lse_m[8], lse_s[8];
    const float inv_cap = (softcap > 0.0f) ? (1.0f / softcap) : 0.0f;
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        best_v1[r] = best_v2[r] = -1e38f;
        best_i1[r] = (TOP_PER_SLICE == 1 || WANT_LSE) ? -1 : 0;
        best_i2[r] = WANT_LSE ? -1 : 0;
        lse_m[r] = -1e38f;
        lse_s[r] = 0.0f;
    }

    const int r_x = tid >> 2, b4_x = tid & 3;   // tid < 64: 16 M-rows x 4 uint4s
    const int r_w = tid >> 1, b32_w = tid & 1;  // all 128 threads: 64 N-rows x 2 blocks of 32!

    for (int pass = 0; pass < SLICES_PER_CTA; ++pass) {
        const int n_blk = v_cta0 + pass * BN;
        if (n_blk >= V) break;

        fv8 acc = fv8_zero();
        for (int k0 = 0; k0 < D; k0 += BK) {
            if (tid < 64) {
                const int gm = m_blk + r_x;
                if (gm < M) {
                    const int sr = sSrcRow[r_x];
                    *reinterpret_cast<uint4*>(&sAq[swz64(r_x, b4_x)]) =
                        *reinterpret_cast<const uint4*>(X_q8 + static_cast<size_t>(sr) * D + k0 + b4_x * 16);
                    if ((b4_x & 1) == 0) sAs[r_x * 2 + (b4_x >> 1)] = X_sc32[static_cast<size_t>(sr) * nb32 + (k0 >> 5) + (b4_x >> 1)];
                } else {
                    *reinterpret_cast<uint4*>(&sAq[swz64(r_x, b4_x)]) = make_uint4(0, 0, 0, 0);
                    if ((b4_x & 1) == 0) sAs[r_x * 2 + (b4_x >> 1)] = 0.0f;
                }
            }
            {
                const int gv = n_blk + r_w;
                if (gv < V) {
                    const int g32 = (k0 >> 5) + b32_w;
                    const uint4 w = reinterpret_cast<const uint4*>(W_q4 + static_cast<size_t>(gv) * (D >> 1))[g32];
                    const uint4 lo = make_uint4((w.x << 4) & 0xF0F0F0F0u, (w.y << 4) & 0xF0F0F0F0u,
                                                (w.z << 4) & 0xF0F0F0F0u, (w.w << 4) & 0xF0F0F0F0u);
                    const uint4 hiw = make_uint4(w.x & 0xF0F0F0F0u, w.y & 0xF0F0F0F0u,
                                                 w.z & 0xF0F0F0F0u, w.w & 0xF0F0F0F0u);
                    *reinterpret_cast<uint4*>(&sBq[swz64(r_w, b32_w * 2 + 0)]) = lo;
                    *reinterpret_cast<uint4*>(&sBq[swz64(r_w, b32_w * 2 + 1)]) = hiw;
                    sBs[r_w * 2 + b32_w] = W_sc32[static_cast<size_t>(gv) * nb32 + g32];
                } else {
                    *reinterpret_cast<uint4*>(&sBq[swz64(r_w, b32_w * 2 + 0)]) = make_uint4(0, 0, 0, 0);
                    *reinterpret_cast<uint4*>(&sBq[swz64(r_w, b32_w * 2 + 1)]) = make_uint4(0, 0, 0, 0);
                    sBs[r_w * 2 + b32_w] = static_cast<half_t>(0.0f);
                }
            }
            sync_lds();

#pragma unroll
            for (int s = 0; s < 2; ++s) {
                float xd[8];
#pragma unroll
                for (int r = 0; r < 8; ++r) xd[r] = sAs[(8 * hi + r) * 2 + s] * (1.0f / 16.0f);
                const iv4 a = __builtin_bit_cast(iv4, *reinterpret_cast<const uint4*>(&sAq[swz64(l16, 2 * s + hi)]));
                const int nr = wave * 16 + l16;
                const iv4 b0 = __builtin_bit_cast(iv4, *reinterpret_cast<const uint4*>(&sBq[swz64(nr, 2 * s + hi)]));
                const float ws0 = static_cast<float>(sBs[nr * 2 + s]);
                const iv8 p0 = strata::inkling2::hip::wmma_i8_k32(a, b0, iv8_zero());
#pragma unroll
                for (int r = 0; r < 8; ++r) {
                    acc[r] = fmaf(static_cast<float>(p0[r]), xd[r] * ws0, acc[r]);
                }
            }
            sync_lds();
        }

        const int gv = n_blk + wave * 16 + l16;
        if (gv < V) {
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                const float z = acc[r];
                if constexpr (TOP_PER_SLICE == 1) {
                    if (z > best_v1[r]) { best_v1[r] = z; best_i1[r] = gv; }
                } else {
                    if (z > best_v1[r]) { best_v2[r] = best_v1[r]; best_i2[r] = best_i1[r]; best_v1[r] = z; best_i1[r] = gv; }
                    else if (z > best_v2[r]) { best_v2[r] = z; best_i2[r] = gv; }
                }
                if constexpr (WANT_LSE) {
                    float cz = z;
                    if (softcap > 0.0f) {
                        const float ax = fminf(fabsf(z * inv_cap), 12.0f);
                        const float e2 = __expf(-2.0f * ax);
                        cz = copysignf(softcap * (1.0f - e2) / (1.0f + e2), z);
                    }
                    if (cz > lse_m[r]) {
                        lse_s[r] = (lse_s[r] > 0.0f) ? fmaf(lse_s[r], __expf(lse_m[r] - cz), 1.0f) : 1.0f;
                        lse_m[r] = cz;
                    } else {
                        lse_s[r] += __expf(cz - lse_m[r]);
                    }
                }
            }
        }
    }

    __shared__ float s_rv[4][16][2];
    __shared__ int32_t s_ri[4][16][2];
    __shared__ float s_lm[4][16];
    __shared__ float s_ls[4][16];
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        float v1 = best_v1[r], v2 = best_v2[r];
        int32_t i1 = best_i1[r], i2 = best_i2[r];
        if constexpr (TOP_PER_SLICE == 1) {
#pragma unroll
            for (int off = 8; off > 0; off >>= 1) {
                const float ov1 = __shfl_xor(v1, off, 32);
                const int32_t oi1 = __shfl_xor(i1, off, 32);
                if (ov1 > v1 || (ov1 == v1 && oi1 >= 0 && (i1 < 0 || oi1 < i1))) { v1 = ov1; i1 = oi1; }
            }
        } else {
#pragma unroll
            for (int off = 8; off > 0; off >>= 1) {
                const float ov1 = __shfl_xor(v1, off, 32), ov2 = __shfl_xor(v2, off, 32);
                const int32_t oi1 = __shfl_xor(i1, off, 32), oi2 = __shfl_xor(i2, off, 32);
                if (ov1 > v1 || (ov1 == v1 && oi1 < i1)) { v2 = v1; i2 = i1; v1 = ov1; i1 = oi1; }
                else if (ov1 > v2 || (ov1 == v2 && oi1 < i2)) { v2 = ov1; i2 = oi1; }
                if (ov2 > v1 || (ov2 == v1 && oi2 < i1)) { v2 = v1; i2 = i1; v1 = ov2; i1 = oi2; }
                else if (ov2 > v2 || (ov2 == v2 && oi2 < i2)) { v2 = ov2; i2 = oi2; }
            }
        }
        const int lm_row = 8 * hi + r;
        if (l16 == 0) {
            s_rv[wave][lm_row][0] = v1; s_ri[wave][lm_row][0] = i1;
            if constexpr (TOP_PER_SLICE == 2) {
                s_rv[wave][lm_row][1] = v2; s_ri[wave][lm_row][1] = i2;
            }
        }
        if constexpr (WANT_LSE) {
            float hm = (lse_s[r] > 0.0f) ? lse_m[r] : -1e38f;
#pragma unroll
            for (int off = 8; off > 0; off >>= 1) hm = fmaxf(hm, __shfl_xor(hm, off, 32));
            float hs = (hm > -1e30f && lse_s[r] > 0.0f) ? (lse_s[r] * __expf(lse_m[r] - hm)) : 0.0f;
#pragma unroll
            for (int off = 8; off > 0; off >>= 1) hs += __shfl_xor(hs, off, 32);
            if (l16 == 0) {
                s_lm[wave][lm_row] = hm;
                s_ls[wave][lm_row] = hs;
            }
        }
    }
    sync_lds();

    if (tid < BM) {
        const int gm = m_blk + tid;
        if (gm < M) {
            if constexpr (TOP_PER_SLICE == 1) {
                float g1 = s_rv[0][tid][0];
                int32_t id1 = s_ri[0][tid][0];
#pragma unroll
                for (int w = 1; w < 4; ++w) {
                    const float b = s_rv[w][tid][0];
                    const int32_t ib = s_ri[w][tid][0];
                    if (b > g1 || (b == g1 && ib >= 0 && (id1 < 0 || ib < id1))) { g1 = b; id1 = ib; }
                }
                cand_idx_out[static_cast<size_t>(gm) * 256 + slice_id] = id1;
            } else {
                float g1 = s_rv[0][tid][0], g2 = s_rv[0][tid][1];
                int32_t id1 = s_ri[0][tid][0], id2 = s_ri[0][tid][1];
#pragma unroll
                for (int w = 1; w < 4; ++w) {
#pragma unroll
                    for (int k = 0; k < 2; ++k) {
                        const float b = s_rv[w][tid][k];
                        const int32_t ib = s_ri[w][tid][k];
                        if (b > g1 || (b == g1 && ib < id1)) { g2 = g1; id2 = id1; g1 = b; id1 = ib; }
                        else if (b > g2 || (b == g2 && ib < id2)) { g2 = b; id2 = ib; }
                    }
                }
                cand_idx_out[static_cast<size_t>(gm) * 512 + slice_id * 2 + 0] = id1;
                cand_idx_out[static_cast<size_t>(gm) * 512 + slice_id * 2 + 1] = id2;
            }
            if constexpr (WANT_LSE) {
                float gm_lse = -1e38f;
#pragma unroll
                for (int w = 0; w < 4; ++w) {
                    if (s_ls[w][tid] > 0.0f) gm_lse = fmaxf(gm_lse, s_lm[w][tid]);
                }
                float gs_lse = 0.0f;
                if (gm_lse > -1e30f) {
#pragma unroll
                    for (int w = 0; w < 4; ++w) {
                        if (s_ls[w][tid] > 0.0f) gs_lse += s_ls[w][tid] * __expf(s_lm[w][tid] - gm_lse);
                    }
                }
                part_lse_out[static_cast<size_t>(gm) * 256 + slice_id] = make_float2(gm_lse, gs_lse);
            }
        }
    }
#else
    (void)W_q4; (void)W_sc32; (void)X_q8; (void)X_sc32; (void)want_idx; (void)cand_idx_out;
    (void)M; (void)V; (void)D; (void)part_lse_out; (void)softcap;
#endif
}

// Exact S6_K Rescore of the 512 Screened Candidates per Row (<0.02 ms!):
//   MODE == 0: writes exact softcapped Top-128 (out_val, out_idx, out_finite) for CandRows / sampled decode!
//   MODE == 1: writes exact Top-1 argmax_out[row] for greedy decode / greedy tree verify!
//   MODE == 2: writes DFlash 2 exact Top-16 raw logits cand_df2[row, 32] + softcapped tail_df2[row, 2] from part_lse[row, 256]!
// Grid: (M,), Block: 256 (8 waves -> 64 waves/row, 8 candidates/wave = 512 exact S6_K dot products!)
template <int MODE>
__global__ void __launch_bounds__(256) k_r9700_rescore_exact_512(
    const uint8_t* __restrict__ unemb_raw,
    int fmt, int vocab_rows,
    const float* __restrict__ h_norm,          // [B_src, D]
    const int32_t* __restrict__ want_idx,      // [M] or nullptr
    const int32_t* __restrict__ cand_in_512,   // [M, 512]
    const float2* __restrict__ part_lse_256,   // [M, 256] used when MODE == 2
    float* __restrict__ out_val_128,           // [M, 128] used when MODE == 0
    int32_t* __restrict__ out_idx_128,         // [M, 128] used when MODE == 0
    uint8_t* __restrict__ out_finite,          // [M]      used when MODE == 0
    int32_t* __restrict__ out_argmax,          // [M]      used when MODE == 1
    int32_t* __restrict__ out_df2_cand,        // [M, 32]  used when MODE == 2
    float* __restrict__ out_df2_tail,          // [M, 2]   used when MODE == 2
    int M, int V, int D, float softcap) {
#if INK_R9700_DEV
    const int row = blockIdx.x;
    if (row >= M) return;
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;

    __shared__ alignas(16) float s_x_f32[2304];
    __shared__ alignas(16) half_t s_x_f16[2304];
    __shared__ float s_scores[512];
    __shared__ int32_t s_ids[512];
    __shared__ float s_wmax[8];
    __shared__ int32_t s_wid[8];
    __shared__ int32_t s_wpos[8];

    const int src_r = want_idx ? want_idx[row] : row;
    const float* xr = h_norm + static_cast<size_t>(src_r) * D;
    for (int i = tid; i < D; i += 256) {
        const float v = xr[i];
        s_x_f32[i] = v;
        s_x_f16[i] = static_cast<half_t>(v);
    }
    __syncthreads();

    const int32_t* c_in = cand_in_512 + static_cast<size_t>(row) * 512;
    const int sb_b = (fmt == strata::inkling2::hip::CODE_S6_K) ? 198 : strata::inkling2::hip::sk_sb_bytes(fmt);
    const int nsb = D >> 8;

    // Deduplicate identical candidate IDs in LDS first
    for (int c = tid; c < 512; c += 256) {
        int32_t id = c_in[c];
        if (id < 0 || id >= V) id = 0;
        s_ids[c] = id;
    }
    __syncthreads();
    for (int c = tid; c < 512; c += 256) {
        const int32_t my_id = s_ids[c];
        for (int p = 0; p < c; ++p) {
            if (s_ids[p] == my_id) { s_ids[c] = -1; break; }
        }
    }
    __syncthreads();

    // Exact S6_K / BF16 / Q8 / F32 dot product for all 512 candidates (64 waves = 8 passes of 8 waves!)
    for (int c = wave; c < 512; c += 8) {
        const int32_t v = s_ids[c];
        if (v < 0) {
            if (lane == 0) s_scores[c] = -1e38f;
            continue;
        }
        float acc = 0.0f;
        if (fmt == 102) {
            const uint16_t* wr = reinterpret_cast<const uint16_t*>(unemb_raw) + static_cast<size_t>(v) * D;
            for (int k = lane * 4; k < D; k += 128) {
                const uint2 w4 = *reinterpret_cast<const uint2*>(wr + k);
                const float4 xv = *reinterpret_cast<const float4*>(s_x_f32 + k);
                acc = fmaf(bf16_to_f32(w4.x & 0xFFFFu), xv.x,
                      fmaf(bf16_to_f32(w4.x >> 16), xv.y,
                      fmaf(bf16_to_f32(w4.y & 0xFFFFu), xv.z,
                      fmaf(bf16_to_f32(w4.y >> 16), xv.w, acc))));
            }
        } else if (fmt == 101) {
            const float* wr = reinterpret_cast<const float*>(unemb_raw) + static_cast<size_t>(v) * D;
            for (int k = lane * 4; k < D; k += 128) {
                const float4 wv = *reinterpret_cast<const float4*>(wr + k);
                const float4 xv = *reinterpret_cast<const float4*>(s_x_f32 + k);
                acc = fmaf(wv.x, xv.x, fmaf(wv.y, xv.y, fmaf(wv.z, xv.z, fmaf(wv.w, xv.w, acc))));
            }
        } else if (fmt == 100) {
            const float rsc = reinterpret_cast<const float*>(unemb_raw)[v];
            const int8_t* wr = reinterpret_cast<const int8_t*>(unemb_raw + static_cast<size_t>(vocab_rows) * 4) + static_cast<size_t>(v) * D;
            for (int k = lane * 4; k < D; k += 128) {
                const uint32_t w4 = *reinterpret_cast<const uint32_t*>(wr + k);
                const float4 xv = *reinterpret_cast<const float4*>(s_x_f32 + k);
                acc = fmaf(static_cast<float>(static_cast<int8_t>(w4 & 0xFFu)), xv.x,
                      fmaf(static_cast<float>(static_cast<int8_t>((w4 >> 8) & 0xFFu)), xv.y,
                      fmaf(static_cast<float>(static_cast<int8_t>((w4 >> 16) & 0xFFu)), xv.z,
                      fmaf(static_cast<float>(static_cast<int8_t>((w4 >> 24) & 0xFFu)), xv.w, acc))));
            }
            acc *= rsc;
        } else {
            const uint8_t* wr = unemb_raw + static_cast<size_t>(v) * nsb * sb_b;
            const int j0 = lane * 8;
            const int sub = j0 >> 6;
            for (int s = 0; s < nsb; ++s) {
                const uint8_t* blk = wr + static_cast<size_t>(s) * sb_b;
                const float eff = strata::inkling2::hip::decode_sk_sub_eff_i8(blk, fmt, sub);
                const uint4 wv = strata::inkling2::hip::decode_sk_8_unscaled_f16(blk + 6, fmt, j0);
                const uint4 xv = *reinterpret_cast<const uint4*>(s_x_f16 + (s << 8) + j0);
                float d = fdot2_f32(wv.x, xv.x, 0.0f);
                d = fdot2_f32(wv.y, xv.y, d);
                d = fdot2_f32(wv.z, xv.z, d);
                d = fdot2_f32(wv.w, xv.w, d);
                acc = fmaf(d, eff, acc);
            }
        }
        float raw = wave32_sum(acc);
        if (lane == 0) {
            if constexpr (MODE == 0) {
                s_scores[c] = (softcap > 0.0f) ? (softcap * tanhf(raw / softcap)) : raw;
            } else {
                s_scores[c] = raw;
            }
        }
    }
    __syncthreads();

    constexpr int kExtract = (MODE == 0) ? 128 : ((MODE == 1) ? 1 : 16);
    __shared__ float s_win16[16];
    for (int out_k = 0; out_k < kExtract; ++out_k) {
        const float v0 = s_scores[tid], v1 = s_scores[tid + 256];
        const int32_t i0 = s_ids[tid], i1 = s_ids[tid + 256];
        float bv = v0;
        int32_t bi = (i0 >= 0) ? i0 : V;
        int32_t bp = tid;
        if (i1 >= 0 && (v1 > bv || (v1 == bv && i1 < bi))) { bv = v1; bi = i1; bp = tid + 256; }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor(bv, off, 32);
            const int32_t oi = __shfl_xor(bi, off, 32);
            const int32_t op = __shfl_xor(bp, off, 32);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; bp = op; }
        }
        if (lane == 0) { s_wmax[wave] = bv; s_wid[wave] = bi; s_wpos[wave] = bp; }
        __syncthreads();
        if (tid == 0) {
            float gv = s_wmax[0]; int32_t gi = s_wid[0]; int32_t gp = s_wpos[0];
            for (int w = 1; w < 8; ++w) {
                if (s_wmax[w] > gv || (s_wmax[w] == gv && s_wid[w] < gi)) {
                    gv = s_wmax[w]; gi = s_wid[w]; gp = s_wpos[w];
                }
            }
            if constexpr (MODE == 0) {
                out_val_128[static_cast<size_t>(row) * 128 + out_k] = gv;
                out_idx_128[static_cast<size_t>(row) * 128 + out_k] = (gi < V) ? gi : 0;
            } else if constexpr (MODE == 1) {
                out_argmax[row] = (gi < V) ? gi : 0;
            } else {
                int32_t* dst = out_df2_cand + static_cast<size_t>(row) * 32;
                dst[out_k] = (gi < V) ? gi : 0;
                dst[16 + out_k] = __float_as_int(gv);
                s_win16[out_k] = gv;
            }
            s_scores[gp] = -1e38f;
            s_ids[gp] = -1;
        }
        __syncthreads();
    }

    if constexpr (MODE == 0) {
        if (tid == 0) {
            out_finite[row] = isfinite(out_val_128[static_cast<size_t>(row) * 128]) ? 1u : 0u;
        }
    } else if constexpr (MODE == 2) {
        // Merge the 256 slice LSEs into (m_all, tail_lse = max(0, l_all - sum_top16))!
        const float2 pr = part_lse_256[static_cast<size_t>(row) * 256 + tid];
        const float wm = wave32_max(pr.x);
        if (lane == 0) s_wmax[wave] = wm;
        __syncthreads();
        float m_all = s_wmax[0];
#pragma unroll
        for (int w = 1; w < 8; ++w) m_all = fmaxf(m_all, s_wmax[w]);
        const float term = (isfinite(pr.x) && isfinite(m_all) && pr.y > 0.0f) ? (pr.y * __expf(pr.x - m_all)) : 0.0f;
        const float ws = wave32_sum(term);
        if (lane == 0) s_wmax[wave] = ws;
        __syncthreads();
        if (wave == 0) {
            float l_all = 0.0f;
#pragma unroll
            for (int w = 0; w < 8; ++w) l_all += s_wmax[w];
            const float u16 = (lane < 16) ? s_win16[lane] : -1e38f;
            const float cap_u = (lane < 16 && isfinite(u16)) ? ((softcap > 0.0f) ? (softcap * tanhf(u16 / softcap)) : u16) : -1e38f;
            const float s16 = wave32_sum((lane < 16 && isfinite(cap_u) && isfinite(m_all)) ? __expf(cap_u - m_all) : 0.0f);
            if (lane == 0) {
                out_df2_tail[2 * row + 0] = m_all;
                out_df2_tail[2 * row + 1] = fmaxf(0.0f, l_all - s16);
            }
        }
    }
#else
    (void)unemb_raw; (void)fmt; (void)vocab_rows; (void)h_norm; (void)want_idx;
    (void)cand_in_512; (void)part_lse_256; (void)out_val_128; (void)out_idx_128;
    (void)out_finite; (void)out_argmax; (void)out_df2_cand; (void)out_df2_tail;
    (void)M; (void)V; (void)D; (void)softcap;
#endif
}

// 64-CU Parallel S6_K Rescore Partials (8 candidates per CTA x (N_CAND / 8) CTAs across ALL 64 CUs!):
// Grid: (N_CAND / 8, M), Block: 256
template <int N_CAND = 512, bool SKIP_NEG = false>
__global__ void __launch_bounds__(256, 2) k_r9700_rescore_s6k_part(
    const uint8_t* __restrict__ unemb_raw,
    int fmt, int vocab_rows,
    const float* __restrict__ h_norm,          // [B_src, D]
    const int32_t* __restrict__ want_idx,      // [M] or nullptr
    const int32_t* __restrict__ cand_in_512,   // [M, N_CAND]
    float* __restrict__ scores_out_512,        // [M, N_CAND]
    int M, int V, int D) {
#if INK_R9700_DEV
    constexpr int N_BLKS = N_CAND >> 3;
    const int blk = blockIdx.x;
    const int row = blockIdx.y;
    if (blk >= N_BLKS || row >= M) return;
    const int tid = threadIdx.x;
    const int wave = tid >> 5;   // 0..7
    const int lane = tid & 31;

    __shared__ alignas(16) float s_x_f32[2304];
    __shared__ alignas(16) half_t s_x_f16[2304];

    const int src_r = want_idx ? want_idx[row] : row;
    const float* xr = h_norm + static_cast<size_t>(src_r) * D;
    for (int i = tid; i < D; i += 256) {
        const float v = xr[i];
        s_x_f32[i] = v;
        s_x_f16[i] = static_cast<half_t>(v);
    }
    __syncthreads();

    const int32_t* c_in = cand_in_512 + static_cast<size_t>(row) * N_CAND;
    float* s_out = scores_out_512 + static_cast<size_t>(row) * N_CAND;
    const int sb_b = (fmt == strata::inkling2::hip::CODE_S6_K) ? 198 : strata::inkling2::hip::sk_sb_bytes(fmt);
    const int nsb = D >> 8;

    {
        const int c = blk * 8 + wave;
        int32_t v = c_in[c];
        if constexpr (SKIP_NEG || N_CAND == 256) {
            if (v < 0 || v >= V) {
                if (lane == 0) s_out[c] = -1e38f;
                return;
            }
        } else {
            if (v < 0 || v >= V) v = 0;
        }
        float acc = 0.0f;
        if (fmt == 102) {
            const uint16_t* wr = reinterpret_cast<const uint16_t*>(unemb_raw) + static_cast<size_t>(v) * D;
            for (int k = lane * 4; k < D; k += 128) {
                const uint2 w4 = *reinterpret_cast<const uint2*>(wr + k);
                const float4 xv = *reinterpret_cast<const float4*>(s_x_f32 + k);
                acc = fmaf(bf16_to_f32(w4.x & 0xFFFFu), xv.x,
                      fmaf(bf16_to_f32(w4.x >> 16), xv.y,
                      fmaf(bf16_to_f32(w4.y & 0xFFFFu), xv.z,
                      fmaf(bf16_to_f32(w4.y >> 16), xv.w, acc))));
            }
        } else if (fmt == 101) {
            const float* wr = reinterpret_cast<const float*>(unemb_raw) + static_cast<size_t>(v) * D;
            for (int k = lane * 4; k < D; k += 128) {
                const float4 wv = *reinterpret_cast<const float4*>(wr + k);
                const float4 xv = *reinterpret_cast<const float4*>(s_x_f32 + k);
                acc = fmaf(wv.x, xv.x, fmaf(wv.y, xv.y, fmaf(wv.z, xv.z, fmaf(wv.w, xv.w, acc))));
            }
        } else if (fmt == 100) {
            const float rsc = reinterpret_cast<const float*>(unemb_raw)[v];
            const int8_t* wr = reinterpret_cast<const int8_t*>(unemb_raw + static_cast<size_t>(vocab_rows) * 4) + static_cast<size_t>(v) * D;
            for (int k = lane * 4; k < D; k += 128) {
                const uint32_t w4 = *reinterpret_cast<const uint32_t*>(wr + k);
                const float4 xv = *reinterpret_cast<const float4*>(s_x_f32 + k);
                acc = fmaf(static_cast<float>(static_cast<int8_t>(w4 & 0xFFu)), xv.x,
                      fmaf(static_cast<float>(static_cast<int8_t>((w4 >> 8) & 0xFFu)), xv.y,
                      fmaf(static_cast<float>(static_cast<int8_t>((w4 >> 16) & 0xFFu)), xv.z,
                      fmaf(static_cast<float>(static_cast<int8_t>((w4 >> 24) & 0xFFu)), xv.w, acc))));
            }
            acc *= rsc;
        } else {
            const uint8_t* wr = unemb_raw + static_cast<size_t>(v) * nsb * sb_b;
            const int j0 = lane * 8;
            const int sub = j0 >> 6;
            for (int s = 0; s < nsb; ++s) {
                const uint8_t* blk_p = wr + static_cast<size_t>(s) * sb_b;
                const float eff = strata::inkling2::hip::decode_sk_sub_eff_i8(blk_p, fmt, sub);
                const uint4 wv = strata::inkling2::hip::decode_sk_8_unscaled_f16(blk_p + 6, fmt, j0);
                const uint4 xv = *reinterpret_cast<const uint4*>(s_x_f16 + (s << 8) + j0);
                float d = fdot2_f32(wv.x, xv.x, 0.0f);
                d = fdot2_f32(wv.y, xv.y, d);
                d = fdot2_f32(wv.z, xv.z, d);
                d = fdot2_f32(wv.w, xv.w, d);
                acc = fmaf(d, eff, acc);
            }
        }
        const float raw = wave32_sum(acc);
        if (lane == 0) s_out[c] = raw;
    }
#else
    (void)unemb_raw; (void)fmt; (void)vocab_rows; (void)h_norm; (void)want_idx;
    (void)cand_in_512; (void)scores_out_512; (void)M; (void)V; (void)D;
#endif
}

// Zero-Loop Parallel 512-Thread Dedup + Rank Merge (eliminates 256 serial __syncthreads() barriers!):
// Grid: (M,), Block: 512
template <int MODE>
__global__ void __launch_bounds__(512, 1) k_r9700_rescore_merge(
    const int32_t* __restrict__ cand_in_512,   // [M, 512]
    const float* __restrict__ scores_in_512,   // [M, 512]
    const float2* __restrict__ part_lse_256,   // [M, 256] used when MODE == 2
    float* __restrict__ out_val_128,           // [M, 128] used when MODE == 0
    int32_t* __restrict__ out_idx_128,         // [M, 128] used when MODE == 0
    uint8_t* __restrict__ out_finite,          // [M]      used when MODE == 0
    int32_t* __restrict__ out_argmax,          // [M]      used when MODE == 1
    int32_t* __restrict__ out_df2_cand,        // [M, 32]  used when MODE == 2
    float* __restrict__ out_df2_tail,          // [M, 2]   used when MODE == 2
    int M, int V, float softcap) {
#if INK_R9700_DEV
    const int row = blockIdx.x;
    if (row >= M) return;
    const int tid = threadIdx.x;     // 0..511
    const int wave = tid >> 5;       // 0..15
    const int lane = tid & 31;

    __shared__ int32_t s_ids[512];
    __shared__ float s_scores[512];
    __shared__ float s_wmax[16];
    __shared__ int32_t s_wid[16];
    __shared__ float s_win16[16];
    __shared__ int32_t s_has_nan;

    int32_t id = cand_in_512[static_cast<size_t>(row) * 512 + tid];
    if (id < 0 || id >= V) id = 0;
    s_ids[tid] = id;
    if (tid == 0) s_has_nan = 0;
    if constexpr (MODE == 0) {
        if (tid < 128) {
            out_val_128[static_cast<size_t>(row) * 128 + tid] = -1e38f;
            out_idx_128[static_cast<size_t>(row) * 128 + tid] = 0;
        }
    } else if constexpr (MODE == 2) {
        if (tid < 16) {
            int32_t* dst = out_df2_cand + static_cast<size_t>(row) * 32;
            dst[tid] = 0;
            dst[16 + tid] = __float_as_int(-1e38f);
            s_win16[tid] = -1e38f;
        }
    }
    __syncthreads();

    float raw = scores_in_512[static_cast<size_t>(row) * 512 + tid];
    for (int p = 0; p < tid; ++p) {
        if (s_ids[p] == id) {
            id = -1;
            raw = -1e38f;
            break;
        }
    }
    float sc = raw;
    if constexpr (MODE == 0) {
        if (id >= 0 && softcap > 0.0f) sc = softcap * tanhf(raw / softcap);
    }
    if (id >= 0 && !(sc == sc)) atomicExch(&s_has_nan, 1);
    __syncthreads();
    s_ids[tid] = id;
    s_scores[tid] = sc;
    __syncthreads();

    if constexpr (MODE == 1) {
        float bv = (id >= 0 && (sc == sc)) ? sc : -1e38f;
        int32_t bi = (id >= 0 && (sc == sc)) ? id : V;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor(bv, off, 32);
            const int32_t oi = __shfl_xor(bi, off, 32);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) { s_wmax[wave] = bv; s_wid[wave] = bi; }
        __syncthreads();
        if (wave == 0) {
            bv = (lane < 16) ? s_wmax[lane] : -1e38f;
            bi = (lane < 16) ? s_wid[lane] : V;
#pragma unroll
            for (int off = 8; off > 0; off >>= 1) {
                const float ov = __shfl_xor(bv, off, 32);
                const int32_t oi = __shfl_xor(bi, off, 32);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
            }
            if (lane == 0) out_argmax[row] = (bi < V) ? bi : 0;
        }
    } else if (s_has_nan != 0) {
        if (tid == 0) {
            if constexpr (MODE == 0) {
                out_val_128[static_cast<size_t>(row) * 128] = nanf("");
                out_finite[row] = 0u;
            } else if constexpr (MODE == 2) {
                out_df2_tail[2 * row + 0] = -1e38f;
                out_df2_tail[2 * row + 1] = 0.0f;
            }
        }
    } else {
        constexpr int kKeep = (MODE == 0) ? 128 : 16;
        if (id >= 0) {
            int rk = 0;
            for (int j = 0; j < 512; ++j) {
                const int32_t oid = s_ids[j];
                if (oid >= 0) {
                    const float os = s_scores[j];
                    if (os > sc || (os == sc && oid < id)) {
                        if (++rk >= kKeep) break;
                    }
                }
            }
            if (rk < kKeep) {
                if constexpr (MODE == 0) {
                    out_val_128[static_cast<size_t>(row) * 128 + rk] = sc;
                    out_idx_128[static_cast<size_t>(row) * 128 + rk] = id;
                } else {
                    int32_t* dst = out_df2_cand + static_cast<size_t>(row) * 32;
                    dst[rk] = id;
                    dst[16 + rk] = __float_as_int(sc);
                    s_win16[rk] = sc;
                }
            }
        }
        __syncthreads();
        if constexpr (MODE == 0) {
            if (tid == 0) {
                out_finite[row] = isfinite(out_val_128[static_cast<size_t>(row) * 128]) ? 1u : 0u;
            }
        } else {
            const float2 pr = (tid < 256) ? part_lse_256[static_cast<size_t>(row) * 256 + tid] : make_float2(-1e38f, 0.0f);
            if (wave < 8) {
                const float wm = wave32_max(pr.x);
                if (lane == 0) s_wmax[wave] = wm;
            }
            __syncthreads();
            float m_all = s_wmax[0];
#pragma unroll
            for (int w = 1; w < 8; ++w) m_all = fmaxf(m_all, s_wmax[w]);
            if (wave < 8) {
                const float term = (isfinite(pr.x) && isfinite(m_all) && pr.y > 0.0f) ? (pr.y * __expf(pr.x - m_all)) : 0.0f;
                const float ws = wave32_sum(term);
                if (lane == 0) s_wmax[wave] = ws;
            }
            __syncthreads();
            if (wave == 0) {
                float l_all = 0.0f;
#pragma unroll
                for (int w = 0; w < 8; ++w) l_all += s_wmax[w];
                const float u16 = (lane < 16) ? s_win16[lane] : -1e38f;
                const float cap_u = (lane < 16 && isfinite(u16)) ? ((softcap > 0.0f) ? (softcap * tanhf(u16 / softcap)) : u16) : -1e38f;
                const float s16 = wave32_sum((lane < 16 && isfinite(cap_u) && isfinite(m_all)) ? __expf(cap_u - m_all) : 0.0f);
                if (lane == 0) {
                    out_df2_tail[2 * row + 0] = m_all;
                    out_df2_tail[2 * row + 1] = fmaxf(0.0f, l_all - s16);
                }
            }
        }
    }
#else
    (void)cand_in_512; (void)scores_in_512; (void)part_lse_256;
    (void)out_val_128; (void)out_idx_128; (void)out_finite;
    (void)out_argmax; (void)out_df2_cand; (void)out_df2_tail;
    (void)M; (void)V; (void)softcap;
#endif
}

// Fast Register-Resident 256-Thread Duplicate-Safe 512-Candidate DFlash 2 Top-16 + Tail LSE Merge (~0.009 ms vs 0.14 ms!):
//   Preserves full Top-2-per-slice recall (512 candidates, zero BPE slice collisions!) and erases all copies of each winner ID in 2 cycles!
// Grid: (M,), Block: 256
__global__ void __launch_bounds__(256, 2) k_r9700_rescore_df2_top16_512(
    const int32_t* __restrict__ cand_in_512,   // [M, 512]
    const float* __restrict__ scores_in_512,   // [M, 512]
    const float2* __restrict__ part_lse_256,   // [M, 256]
    int32_t* __restrict__ out_df2_cand,        // [M, 32]
    float* __restrict__ out_df2_tail,          // [M, 2]
    int M, int V, float softcap) {
#if INK_R9700_DEV
    const int row = blockIdx.x;
    if (row >= M) return;
    const int tid = threadIdx.x;     // 0..255
    const int wave = tid >> 5;       // 0..7
    const int lane = tid & 31;

    __shared__ float s_wmax[8];
    __shared__ int32_t s_wid[8];
    __shared__ float s_win16[16];
    __shared__ int32_t s_picked_id;
    __shared__ int32_t s_has_nan;

    if (tid == 0) s_has_nan = 0;
    __syncthreads();

    const size_t base = static_cast<size_t>(row) * 512u;
    int32_t id0 = cand_in_512[base + tid];
    int32_t id1 = cand_in_512[base + tid + 256];
    float sc0 = scores_in_512[base + tid];
    float sc1 = scores_in_512[base + tid + 256];
    if ((id0 >= 0 && id0 < V && !(sc0 == sc0)) || (id1 >= 0 && id1 < V && !(sc1 == sc1))) {
        atomicExch(&s_has_nan, 1);
    }
    if (id0 < 0 || id0 >= V || !(sc0 == sc0)) { id0 = -1; sc0 = -1e38f; }
    if (id1 < 0 || id1 >= V || !(sc1 == sc1)) { id1 = -1; sc1 = -1e38f; }
    __syncthreads();

    int32_t* dst = out_df2_cand + static_cast<size_t>(row) * 32u;
    if (s_has_nan != 0) {
        if (tid < 16) {
            dst[tid] = 0;
            dst[16 + tid] = __float_as_int(-1e38f);
        }
        if (tid == 0) {
            out_df2_tail[2 * row + 0] = -1e38f;
            out_df2_tail[2 * row + 1] = 0.0f;
        }
        return;
    }

    for (int k = 0; k < 16; ++k) {
        float bv = (id0 >= 0) ? sc0 : -1e38f;
        int32_t bi = (id0 >= 0) ? id0 : V;
        if (id1 >= 0 && (sc1 > bv || (sc1 == bv && id1 < bi))) {
            bv = sc1;
            bi = id1;
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor(bv, off, 32);
            const int32_t oi = __shfl_xor(bi, off, 32);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) {
            s_wmax[wave] = bv;
            s_wid[wave] = bi;
        }
        __syncthreads();
        if (wave == 0) {
            float gv = (lane < 8) ? s_wmax[lane] : -1e38f;
            int32_t gi = (lane < 8) ? s_wid[lane] : V;
#pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                const float ov = __shfl_xor(gv, off, 32);
                const int32_t oi = __shfl_xor(gi, off, 32);
                if (ov > gv || (ov == gv && oi < gi)) { gv = ov; gi = oi; }
            }
            if (lane == 0) {
                const int32_t win_id = (gi < V) ? gi : 0;
                dst[k] = win_id;
                dst[16 + k] = __float_as_int(gv);
                s_win16[k] = gv;
                s_picked_id = (gi < V) ? gi : -2;
            }
        }
        __syncthreads();
        if (id0 == s_picked_id) { id0 = -1; sc0 = -1e38f; }
        if (id1 == s_picked_id) { id1 = -1; sc1 = -1e38f; }
    }

    const float2 pr = part_lse_256[static_cast<size_t>(row) * 256u + tid];
    const float wm = wave32_max(pr.x);
    if (lane == 0) s_wmax[wave] = wm;
    __syncthreads();
    float m_all = s_wmax[0];
#pragma unroll
    for (int w = 1; w < 8; ++w) m_all = fmaxf(m_all, s_wmax[w]);
    const float term = (isfinite(pr.x) && isfinite(m_all) && pr.y > 0.0f) ? (pr.y * __expf(pr.x - m_all)) : 0.0f;
    const float ws = wave32_sum(term);
    if (lane == 0) s_wmax[wave] = ws;
    __syncthreads();
    if (wave == 0) {
        float l_all = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) l_all += s_wmax[w];
        const float u16 = (lane < 16) ? s_win16[lane] : -1e38f;
        const float cap_u = (lane < 16 && isfinite(u16)) ? ((softcap > 0.0f) ? (softcap * tanhf(u16 / softcap)) : u16) : -1e38f;
        const float s16 = wave32_sum((lane < 16 && isfinite(cap_u) && isfinite(m_all)) ? __expf(cap_u - m_all) : 0.0f);
        if (lane == 0) {
            out_df2_tail[2 * row + 0] = m_all;
            out_df2_tail[2 * row + 1] = fmaxf(0.0f, l_all - s16);
        }
    }
#else
    (void)cand_in_512; (void)scores_in_512; (void)part_lse_256;
    (void)out_df2_cand; (void)out_df2_tail; (void)M; (void)V; (void)softcap;
#endif
}

// Dedicated Zero-Divergence 256-Thread Exact Argmax over 512 Rescored Candidates (idempotent under duplicate IDs!):
// Grid: (M,), Block: 256
__global__ void __launch_bounds__(256, 2) k_r9700_rescore_argmax_512(
    const int32_t* __restrict__ cand_in_512,   // [M, 512]
    const float* __restrict__ scores_in_512,   // [M, 512]
    int32_t* __restrict__ out_argmax,          // [M]
    int M, int V) {
#if INK_R9700_DEV
    const int row = blockIdx.x;
    if (row >= M) return;
    const int tid = threadIdx.x;     // 0..255
    const int wave = tid >> 5;       // 0..7
    const int lane = tid & 31;

    __shared__ float s_wmax[8];
    __shared__ int32_t s_wid[8];

    const size_t base = static_cast<size_t>(row) * 512u;
    int32_t i0 = cand_in_512[base + tid];
    int32_t i1 = cand_in_512[base + tid + 256];
    if (i0 < 0 || i0 >= V) i0 = 0;
    if (i1 < 0 || i1 >= V) i1 = 0;
    const float s0 = scores_in_512[base + tid];
    const float s1 = scores_in_512[base + tid + 256];

    float bv = (s0 == s0) ? s0 : -1e38f;
    int32_t bi = (s0 == s0) ? i0 : V;
    if ((s1 == s1) && (s1 > bv || (s1 == bv && i1 < bi))) {
        bv = s1;
        bi = i1;
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor(bv, off, 32);
        const int32_t oi = __shfl_xor(bi, off, 32);
        if (ov > bv || (ov == bv && oi < bi)) {
            bv = ov;
            bi = oi;
        }
    }
    if (lane == 0) {
        s_wmax[wave] = bv;
        s_wid[wave] = bi;
    }
    __syncthreads();
    if (tid == 0) {
        float gv = s_wmax[0];
        int32_t gi = s_wid[0];
        for (int w = 1; w < 8; ++w) {
            const float wv = s_wmax[w];
            const int32_t wi = s_wid[w];
            if (wv > gv || (wv == gv && wi < gi)) {
                gv = wv;
                gi = wi;
            }
        }
        out_argmax[row] = (gi < V) ? gi : 0;
    }
#else
    (void)cand_in_512; (void)scores_in_512; (void)out_argmax; (void)M; (void)V;
#endif
}

}  // namespace strata::inkling2::hip::r9700
