#pragma once
// engine/src/glimmer/hip/glimmer_hip_flash_attn.cuh
// Cleanroom AMD Wave32 FP16 WMMA FlashAttention-2 Prefill for Muse-Glimmer 1.5 (GQA 16:1, head_dim=128).
//
// Strict LDS safety: total static LDS = 13.6 KiB (<< 64 KiB RDNA2/3/3.5/4 hardware ceiling, 0 WDDM TDR risk).
// Supports FP16 (0), Q8_0 (1), Q5_0 (2), Q4_0 (3), Q4_1 (4) KV caches + compact modulo SWA rings.
// Compiles cleanly across gfx103x/gfx11xx/gfx12xx; runtime-dispatched on WMMA-capable RDNA3/3.5/4.

#include "glimmer_hip_compat.hpp"
#include "glimmer_hip_wmma.cuh"

#include <cstdint>

namespace strata::glimmer::hip_fa {

namespace detail {

namespace hip_dev = strata::glimmer::hip_dev;
using WmmaF16 = strata::glimmer::hip_wmma::detail::WmmaWave32<_Float16>;
using f16_frag_t = typename WmmaF16::frag_t;
using f32x8_t = strata::glimmer::hip_wmma::detail::f32x8_t;

__device__ __forceinline__ int fa_sw_slot(int abs_pos, int ring_cap, int sw_mask) {
    if (ring_cap <= 0) return abs_pos;
    if (sw_mask > 0) return abs_pos & sw_mask;
    if (ring_cap == 1) return 0;
    return static_cast<int>(static_cast<uint32_t>(abs_pos) % static_cast<uint32_t>(ring_cap));
}

// 16-lane half-wave DPP max/sum (lanes 0..15 reduce independently of lanes 16..31).
__device__ __forceinline__ float dpp16_max(float v) {
#if GLIMMER_HIP_IS_RDNA_W32
    v = fmaxf(v, __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x161, 0xf, 0xf, false)));
    v = fmaxf(v, __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x162, 0xf, 0xf, false)));
    v = fmaxf(v, __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x164, 0xf, 0xf, false)));
    v = fmaxf(v, __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x168, 0xf, 0xf, false)));
    return v;
#else
#pragma unroll
    for (int o = 8; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor(v, o, 16));
    return v;
#endif
}

__device__ __forceinline__ float dpp16_sum(float v) {
#if GLIMMER_HIP_IS_RDNA_W32
    v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x161, 0xf, 0xf, false));
    v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x162, 0xf, 0xf, false));
    v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x164, 0xf, 0xf, false));
    v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x168, 0xf, 0xf, false));
    return v;
#else
#pragma unroll
    for (int o = 8; o > 0; o >>= 1) v += __shfl_xor(v, o, 16);
    return v;
#endif
}

// Dequantize one KV element (kv_h, d in 0..127) at physical slot `slot` into float.
template <int KV_FMT>
__device__ __forceinline__ float load_kv_elem(
    const void* __restrict__ cache, int slot, int kv_h, int d, int n_kv) {
    constexpr int D = 128;
    const int elem_off = kv_h * D + d;
    if constexpr (KV_FMT == 0) {
        // FP16
        const auto* p = static_cast<const __half*>(cache);
        return __half2float(__ldg(p + static_cast<size_t>(slot) * (n_kv * D) + elem_off));
    } else if constexpr (KV_FMT == 1) {
        // Q8_0: [n_kv*D int8 qs][n_kv*D/32 fp16 scales]
        const int stride = n_kv * D + (n_kv * D / 32) * 2;
        const uint8_t* row = static_cast<const uint8_t*>(cache) + static_cast<size_t>(slot) * stride;
        const int8_t q = static_cast<int8_t>(__ldg(row + elem_off));
        const int grp = elem_off >> 5;
        const uint16_t sb = __ldg(reinterpret_cast<const uint16_t*>(row + n_kv * D + grp * 2));
        return static_cast<float>(q) * __half2float(__ushort_as_half(sb));
    } else if constexpr (KV_FMT == 2) {
        // Q5_0: per 32-elem block (22 B: fp16 d, 4 B qh, 16 B qs)
        const int stride = (n_kv * D / 32) * 22;
        const uint8_t* row = static_cast<const uint8_t*>(cache) + static_cast<size_t>(slot) * stride;
        const int grp = elem_off >> 5;
        const int loc = elem_off & 31;
        const uint8_t* blk = row + grp * 22;
        const float sc = __half2float(__ushort_as_half(__ldg(reinterpret_cast<const uint16_t*>(blk))));
        const uint32_t qh = hip_dev::ld_u32_a2(blk + 2);
        const int j = loc & 15;
        const uint8_t qb = __ldg(blk + 6 + j);
        const uint32_t nib = (loc < 16) ? (qb & 0x0Fu) : (qb >> 4);
        const uint32_t hb = ((qh >> loc) & 1u) << 4;
        return static_cast<float>(static_cast<int>(nib | hb) - 16) * sc;
    } else if constexpr (KV_FMT == 3) {
        // Q4_0: per 32-elem block (18 B: fp16 d, 16 B qs)
        const int stride = (n_kv * D / 32) * 18;
        const uint8_t* row = static_cast<const uint8_t*>(cache) + static_cast<size_t>(slot) * stride;
        const int grp = elem_off >> 5;
        const int loc = elem_off & 31;
        const uint8_t* blk = row + grp * 18;
        const float sc = __half2float(__ushort_as_half(__ldg(reinterpret_cast<const uint16_t*>(blk))));
        const uint8_t qb = __ldg(blk + 2 + (loc & 15));
        const int nib = (loc < 16) ? static_cast<int>(qb & 0x0Fu) : static_cast<int>(qb >> 4);
        return static_cast<float>(nib - 8) * sc;
    } else {
        // Q4_1 (KV_FMT == 4): per 32-elem block (20 B: fp16 d, fp16 m, 16 B qs)
        const int stride = (n_kv * D / 32) * 20;
        const uint8_t* row = static_cast<const uint8_t*>(cache) + static_cast<size_t>(slot) * stride;
        const int grp = elem_off >> 5;
        const int loc = elem_off & 31;
        const uint8_t* blk = row + grp * 20;
        const float sc = __half2float(__ushort_as_half(__ldg(reinterpret_cast<const uint16_t*>(blk))));
        const float mn = __half2float(__ushort_as_half(__ldg(reinterpret_cast<const uint16_t*>(blk + 2))));
        const uint8_t qb = __ldg(blk + 4 + (loc & 15));
        const int nib = (loc < 16) ? static_cast<int>(qb & 0x0Fu) : static_cast<int>(qb >> 4);
        return static_cast<float>(nib) * sc + mn;
    }
}

// Wave32 FP16 WMMA FlashAttention-2 Prefill:
//   Grid: ((T + 3) / 4, n_kv), Block: 128 threads (4 waves = 4 query tokens x 16 Q heads each).
//   Static LDS: s_k[16][136] (4.35 KiB) + s_vt[128][24] (6.14 KiB) + s_p[4][16][24] (3.07 KiB) = 13.6 KiB!
template <int KV_FMT>
__global__ void __launch_bounds__(128) k_hip_flash_prefill_gqa16_wmma(
    const float* __restrict__ q,
    const void* __restrict__ cache_k,
    const void* __restrict__ cache_v,
    float* __restrict__ out,
    const int* __restrict__ d_pos,
    int T, int n_head, int n_kv, int sw_win, int kv_cap, int sw_mask, float scale) {
#if GLIMMER_HIP_HAS_WMMA
    constexpr int D = 128;
    constexpr int GQA = 16;
    constexpr int Q_WAVES = 4;
    constexpr int K_TILE = 16;

    const int pos0 = *d_pos;
    const int tid  = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int l16  = lane & 15;
    const int hi   = lane >> 4;
    const int k_sub = strata::glimmer::hip_wmma::detail::wmma_k_offset(hi);

    const int row_base = static_cast<int>(blockIdx.x) * Q_WAVES;
    const int row = row_base + wave;
    const bool row_ok = (row < T);
    const int kv_h = static_cast<int>(blockIdx.y);
    const int h_base = kv_h * GQA;

    // Shared KV tiles + per-wave probability staging (13.6 KiB total LDS << 64 KiB!)
    __shared__ alignas(16) _Float16 s_k[K_TILE][D + 8];
    __shared__ alignas(16) _Float16 s_vt[D][K_TILE + 8];
    __shared__ alignas(16) _Float16 s_p[Q_WAVES][GQA][K_TILE + 8];

    // Load Q[row, h_base + l16, 0..127] into FP16 WMMA fragments (8 fragments per lane, zero LDS!)
    f16_frag_t q_frag[8];
    if (row_ok) {
        const float* qr = q + (static_cast<size_t>(row) * static_cast<size_t>(n_head) +
                               static_cast<size_t>(h_base + l16)) * D;
#pragma unroll
        for (int dk = 0; dk < 8; ++dk) {
            const int d0 = dk * 16 + k_sub;
#if GLIMMER_HIP_IS_GFX12
            f16_frag_t qf;
#pragma unroll
            for (int j = 0; j < 8; ++j) qf[j] = static_cast<_Float16>(__ldg(qr + d0 + j) * scale);
            q_frag[dk] = qf;
#else
            f16_frag_t qf;
#pragma unroll
            for (int j = 0; j < 16; ++j) qf[j] = static_cast<_Float16>(__ldg(qr + d0 + j) * scale);
            q_frag[dk] = qf;
#endif
        }
    } else {
#pragma unroll
        for (int dk = 0; dk < 8; ++dk) q_frag[dk] = WmmaF16::zero_frag();
    }

    // Online softmax state for the 8 heads owned by this lane half (h = wmma_d_row(i, hi)).
    float m_max[8];
    float l_sum[8];
    f32x8_t o_acc[8];  // 8 tiles of 16 output dims -> full 128 head_dim!
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        m_max[i] = -1e30f;
        l_sum[i] = 0.0f;
        o_acc[i] = f32x8_t{0, 0, 0, 0, 0, 0, 0, 0};
    }

    const int my_abs = pos0 + row;
    const int min_k_block = (sw_win > 0) ? max(0, (pos0 + row_base) - sw_win + 1) : 0;
    const int max_k_block = pos0 + min(T - 1, row_base + Q_WAVES - 1);
    const int my_k_start  = (sw_win > 0) ? max(0, my_abs - sw_win + 1) : 0;

    for (int k0 = min_k_block; k0 <= max_k_block; k0 += K_TILE) {
        // Cooperatively load K_TILE x 128 K and transposed V into LDS (128 threads -> 16 elems/thread).
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            const int idx = tid + i * 128;  // 0..2047
            const int kt = idx >> 7;        // 0..15
            const int d  = idx & 127;       // 0..127
            const int kp = k0 + kt;
            if (kp <= max_k_block) {
                const int slot = fa_sw_slot(kp, kv_cap, sw_mask);
                s_k[kt][d]  = static_cast<_Float16>(load_kv_elem<KV_FMT>(cache_k, slot, kv_h, d, n_kv));
                s_vt[d][kt] = static_cast<_Float16>(load_kv_elem<KV_FMT>(cache_v, slot, kv_h, d, n_kv));
            } else {
                s_k[kt][d]  = static_cast<_Float16>(0.0f);
                s_vt[d][kt] = static_cast<_Float16>(0.0f);
            }
        }
        hip_dev::lds_barrier();

        if (row_ok && k0 <= my_abs) {
            // 1. QK^T via 8 FP16 WMMA ops: S[h = wmma_d_row(i, hi), k = l16]
            f32x8_t s_vec = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
            for (int dk = 0; dk < 8; ++dk) {
                const f16_frag_t kf = WmmaF16::load_frag(&s_k[l16][dk * 16 + k_sub]);
                s_vec = WmmaF16::mma(q_frag[dk], kf, s_vec);
            }

            // 2. Causal + SWA mask & 16-lane DPP online softmax -> stage P into s_p[wave][h][l16]
            const int kp_lane = k0 + l16;
            const bool k_valid = (kp_lane >= my_k_start) && (kp_lane <= my_abs);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int h = strata::glimmer::hip_wmma::detail::wmma_d_row(i, hi);
                const float sc = k_valid ? s_vec[i] : -1e30f;
                const float tile_m = dpp16_max(sc);
                const float new_m  = fmaxf(m_max[i], tile_m);
                const float alpha  = (m_max[i] > -1e29f) ? expf(m_max[i] - new_m) : 0.0f;
                const float p_val  = k_valid ? expf(sc - new_m) : 0.0f;
                const float tile_l = dpp16_sum(p_val);
                // Rescale previous output accumulators across all 8 d-tiles for row i!
#pragma unroll
                for (int dt = 0; dt < 8; ++dt) {
                    o_acc[dt][i] *= alpha;
                }
                l_sum[i] = l_sum[i] * alpha + tile_l;
                m_max[i] = new_m;
                s_p[wave][h][l16] = static_cast<_Float16>(p_val);
            }

            // Wave-local LDS fence so s_p writes are visible before PV WMMA reads.
            __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
            __builtin_amdgcn_wave_barrier();
            __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");

            // 3. PV via 8 FP16 WMMA ops: O[h = wmma_d_row(i, hi), d = dt*16 + l16] += P[h, 0..15] * V[0..15, d]
            const f16_frag_t pf = WmmaF16::load_frag(&s_p[wave][l16][k_sub]);
#pragma unroll
            for (int dt = 0; dt < 8; ++dt) {
                const f16_frag_t vf = WmmaF16::load_frag(&s_vt[dt * 16 + l16][k_sub]);
                o_acc[dt] = WmmaF16::mma(pf, vf, o_acc[dt]);
            }
        }
        hip_dev::lds_barrier();
    }

    // Write normalized output O[row, h_base + h, d] in FP32.
    if (row_ok) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int h = strata::glimmer::hip_wmma::detail::wmma_d_row(i, hi);
            const float inv_l = (l_sum[i] > 0.0f) ? (1.0f / l_sum[i]) : 0.0f;
            float* out_r = out + (static_cast<size_t>(row) * static_cast<size_t>(n_head) +
                                  static_cast<size_t>(h_base + h)) * D;
#pragma unroll
            for (int dt = 0; dt < 8; ++dt) {
                out_r[dt * 16 + l16] = o_acc[dt][i] * inv_l;
            }
        }
    }
#else
    (void)q; (void)cache_k; (void)cache_v; (void)out; (void)d_pos;
    (void)T; (void)n_head; (void)n_kv; (void)sw_win; (void)kv_cap; (void)sw_mask; (void)scale;
#endif
}

}  // namespace detail

// Dispatch Wave32 FP16 WMMA FlashAttention-2 Prefill for GQA 16:1 (head_dim=128).
// Returns false on RDNA2 (no WMMA) or unsupported shapes so caller uses scalar Wave32 FlashPrefill.
inline bool launch_flash_prefill_wmma(
    int kv_fmt, const float* q, const void* cache_k, const void* cache_v, float* out,
    const int* d_pos, int T, int n_head, int n_kv, int head_dim,
    int sw_win, int kv_cap, float scale, hipStream_t stream) {
    if (!strata::glimmer::hip_wmma::device_has_wmma() ||
        head_dim != 128 || n_kv <= 0 || (n_head / n_kv) != 16 || (n_head % n_kv) != 0 || T < 16) {
        return false;
    }
    const int sw_mask = (kv_cap <= 0) ? -1 : (((kv_cap & (kv_cap - 1)) == 0) ? (kv_cap - 1) : 0);
    const dim3 grid(static_cast<unsigned>((T + 3) / 4), static_cast<unsigned>(n_kv));
    switch (kv_fmt) {
        case 0:
            detail::k_hip_flash_prefill_gqa16_wmma<0><<<grid, 128, 0, stream>>>(
                q, cache_k, cache_v, out, d_pos, T, n_head, n_kv, sw_win, kv_cap, sw_mask, scale);
            return hipGetLastError() == hipSuccess;
        case 1:
            detail::k_hip_flash_prefill_gqa16_wmma<1><<<grid, 128, 0, stream>>>(
                q, cache_k, cache_v, out, d_pos, T, n_head, n_kv, sw_win, kv_cap, sw_mask, scale);
            return hipGetLastError() == hipSuccess;
        case 2:
            detail::k_hip_flash_prefill_gqa16_wmma<2><<<grid, 128, 0, stream>>>(
                q, cache_k, cache_v, out, d_pos, T, n_head, n_kv, sw_win, kv_cap, sw_mask, scale);
            return hipGetLastError() == hipSuccess;
        case 3:
            detail::k_hip_flash_prefill_gqa16_wmma<3><<<grid, 128, 0, stream>>>(
                q, cache_k, cache_v, out, d_pos, T, n_head, n_kv, sw_win, kv_cap, sw_mask, scale);
            return hipGetLastError() == hipSuccess;
        case 4:
            detail::k_hip_flash_prefill_gqa16_wmma<4><<<grid, 128, 0, stream>>>(
                q, cache_k, cache_v, out, d_pos, T, n_head, n_kv, sw_win, kv_cap, sw_mask, scale);
            return hipGetLastError() == hipSuccess;
        default:
            return false;
    }
}

namespace detail {

// Vectorized 4-element Q4_1 / FP16 KV loader -> 4 _Float16 values (48x fewer loads than scalar load_kv_elem!).
__device__ __forceinline__ void load_kv4_q4_1_f16(
    const uint8_t* __restrict__ cache, int slot, int kv_h, int lane, int n_kv,
    _Float16& o0, _Float16& o1, _Float16& o2, _Float16& o3) {
    const int stride = (n_kv * 4) * 20;  // n_kv * (128/32) * 20 bytes
    const int grp = (4 * lane) >> 5;
    const int elem0 = (4 * lane) & 31;
    const uint8_t* blk = cache + static_cast<size_t>(slot) * stride + (kv_h * 4 + grp) * 20;
    const uint32_t dm = __ldg(reinterpret_cast<const uint32_t*>(blk));
    const float sc = __half2float(__ushort_as_half(static_cast<uint16_t>(dm & 0xFFFFu)));
    const float mn = __half2float(__ushort_as_half(static_cast<uint16_t>(dm >> 16)));
    const int j = elem0 & 15;
    const uint32_t q4 = __ldg(reinterpret_cast<const uint32_t*>(blk + 4 + j));
    if (elem0 < 16) {
        o0 = static_cast<_Float16>(static_cast<float>(q4 & 0x0Fu) * sc + mn);
        o1 = static_cast<_Float16>(static_cast<float>((q4 >> 8) & 0x0Fu) * sc + mn);
        o2 = static_cast<_Float16>(static_cast<float>((q4 >> 16) & 0x0Fu) * sc + mn);
        o3 = static_cast<_Float16>(static_cast<float>((q4 >> 24) & 0x0Fu) * sc + mn);
    } else {
        o0 = static_cast<_Float16>(static_cast<float>((q4 >> 4) & 0x0Fu) * sc + mn);
        o1 = static_cast<_Float16>(static_cast<float>((q4 >> 12) & 0x0Fu) * sc + mn);
        o2 = static_cast<_Float16>(static_cast<float>((q4 >> 20) & 0x0Fu) * sc + mn);
        o3 = static_cast<_Float16>(static_cast<float>((q4 >> 28) & 0x0Fu) * sc + mn);
    }
}

// Vectorized 4-element Q8_0 KV loader -> 4 _Float16 values.
__device__ __forceinline__ void load_kv4_q8_0_f16(
    const uint8_t* __restrict__ cache, int slot, int kv_h, int lane, int n_kv,
    _Float16& o0, _Float16& o1, _Float16& o2, _Float16& o3) {
    const int nv = n_kv * 128;
    const int stride = nv + (nv / 32) * 2;
    const uint8_t* row = cache + static_cast<size_t>(slot) * stride;
    const int elem_off = kv_h * 128 + 4 * lane;
    const char4 q = __ldg(reinterpret_cast<const char4*>(row + elem_off));
    const int grp = elem_off >> 5;
    const uint16_t sb = __ldg(reinterpret_cast<const uint16_t*>(row + nv + grp * 2));
    const float sc = __half2float(__ushort_as_half(sb));
    o0 = static_cast<_Float16>(static_cast<float>(q.x) * sc);
    o1 = static_cast<_Float16>(static_cast<float>(q.y) * sc);
    o2 = static_cast<_Float16>(static_cast<float>(q.z) * sc);
    o3 = static_cast<_Float16>(static_cast<float>(q.w) * sc);
}

// Vectorized Wave32 FP16 WMMA Split-KV Decode/Verify Attention (Stage 1, T=4..16, GQA 16:1, head_dim=128).
// Q_WAVES=8  (256 threads): 8 query tokens/CTA (grid.y=1 for T<=8, 16.6 KiB LDS).
// Q_WAVES=16 (512 threads): ALL 16 query tokens in ONE CTA (grid.y=1 for T=9..16, 1x KV read instead of 2x, 22.8 KiB LDS!).
template <int KV_FMT, int Q_WAVES = 8>
__global__ void __launch_bounds__(Q_WAVES * 32) k_hip_flash_decode_gqa16_wmma_split_s1(
    const float* __restrict__ q,
    const void* __restrict__ cache_k,
    const void* __restrict__ cache_v,
    float* __restrict__ part_o,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    const int* __restrict__ d_pos,
    int T, int n_head, int n_kv, int sw_win, int kv_cap, int sw_mask,
    float scale, int num_splits,
    const uint32_t* __restrict__ d_tree_mask = nullptr,
    const int8_t* __restrict__ d_tree_depth = nullptr) {
#if GLIMMER_HIP_HAS_WMMA
    constexpr int D = 128;
    constexpr int GQA = 16;
    constexpr int K_TILE = 16;
    constexpr int KV_SUBS = K_TILE / Q_WAVES;  // 2 for Q_WAVES=8, 1 for Q_WAVES=16!
    constexpr float kLog2e = 1.4426950408889634074f;
    constexpr float kLn2   = 0.6931471805599453094f;

    const int pos0 = *d_pos;
    const int tid  = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;   // 0..7 (1 wave = 1 query token x 16 heads)
    const int lane = tid & 31;
    const int l16  = lane & 15;
    const int hi   = lane >> 4;
    const int k_sub = strata::glimmer::hip_wmma::detail::wmma_k_offset(hi);

    const int kv_h     = static_cast<int>(blockIdx.x);
    const int row_base = static_cast<int>(blockIdx.y) * Q_WAVES;
    const int sp       = static_cast<int>(blockIdx.z);
    const int row      = row_base + wave;
    const bool row_ok  = (row < T);
    const int tile_r   = min(Q_WAVES, T - row_base);
    const int h_base   = kv_h * GQA;

    const int min_k_block = (sw_win > 0)
        ? max(0, (d_tree_mask ? pos0 : (pos0 + row_base)) - sw_win + 1) : 0;
    const int max_k_full  = pos0 + row_base + tile_r - 1;
    const int total_k     = max(0, max_k_full - min_k_block + 1);
    const int chunk_sz    = (total_k + num_splits - 1) / num_splits;
    const int sp_k0       = min_k_block + sp * chunk_sz;
    const int sp_k1       = min(max_k_full + 1, sp_k0 + chunk_sz);  // exclusive

    if (sp_k0 >= sp_k1) {
        if (row_ok && l16 == 0) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int h = strata::glimmer::hip_wmma::detail::wmma_d_row(i, hi);
                const size_t ml = (static_cast<size_t>(row) * n_head + h_base + h) * num_splits + sp;
                part_m[ml] = -INFINITY;
                part_l[ml] = 0.0f;
            }
        }
        return;
    }

    __shared__ alignas(16) _Float16 s_k[K_TILE][D + 8];
    __shared__ alignas(16) _Float16 s_vt[D][K_TILE + 8];
    __shared__ alignas(16) _Float16 s_p[Q_WAVES][GQA][K_TILE + 8];

    const float scale2 = scale * kLog2e;
    f16_frag_t q_frag[8];
    if (row_ok) {
        const float* qr = q + (static_cast<size_t>(row) * static_cast<size_t>(n_head) +
                               static_cast<size_t>(h_base + l16)) * D;
#pragma unroll
        for (int dk = 0; dk < 8; ++dk) {
            const int d0 = dk * 16 + k_sub;
#if GLIMMER_HIP_IS_GFX12
            f16_frag_t qf;
#pragma unroll
            for (int j = 0; j < 8; ++j) qf[j] = static_cast<_Float16>(__ldg(qr + d0 + j) * scale2);
            q_frag[dk] = qf;
#else
            f16_frag_t qf;
#pragma unroll
            for (int j = 0; j < 16; ++j) qf[j] = static_cast<_Float16>(__ldg(qr + d0 + j) * scale2);
            q_frag[dk] = qf;
#endif
        }
    } else {
#pragma unroll
        for (int dk = 0; dk < 8; ++dk) q_frag[dk] = WmmaF16::zero_frag();
    }

    float m_max[8];
    float l_sum[8];
    f32x8_t o_acc[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        m_max[i] = -1e30f;
        l_sum[i] = 0.0f;
        o_acc[i] = f32x8_t{0, 0, 0, 0, 0, 0, 0, 0};
    }

    const int my_abs     = pos0 + row;
    const int my_depth   = (d_tree_depth != nullptr && row_ok) ? static_cast<int>(d_tree_depth[row]) : row;
    const int my_k_start = (sw_win > 0) ? max(0, (pos0 + my_depth) - sw_win + 1) : 0;
    const uint32_t my_tree_mask = (d_tree_mask != nullptr && row_ok) ? d_tree_mask[row] : 0xFFFFFFFFu;
    const int d4         = 4 * lane;

    for (int k0 = sp_k0; k0 < sp_k1; k0 += K_TILE) {
        // Q_WAVES * KV_SUBS = 16 KV tokens, 32 lanes x 4 dims = 128 dims!
#pragma unroll
        for (int sub = 0; sub < KV_SUBS; ++sub) {
            const int kt = sub * Q_WAVES + wave;
            const int kp = k0 + kt;
            _Float16 k0h = 0, k1h = 0, k2h = 0, k3h = 0;
            _Float16 v0h = 0, v1h = 0, v2h = 0, v3h = 0;
            if (kp < sp_k1) {
                const int slot = fa_sw_slot(kp, kv_cap, sw_mask);
                if constexpr (KV_FMT == 4) {
                    load_kv4_q4_1_f16(static_cast<const uint8_t*>(cache_k), slot, kv_h, lane, n_kv, k0h, k1h, k2h, k3h);
                    load_kv4_q4_1_f16(static_cast<const uint8_t*>(cache_v), slot, kv_h, lane, n_kv, v0h, v1h, v2h, v3h);
                } else if constexpr (KV_FMT == 1) {
                    load_kv4_q8_0_f16(static_cast<const uint8_t*>(cache_k), slot, kv_h, lane, n_kv, k0h, k1h, k2h, k3h);
                    load_kv4_q8_0_f16(static_cast<const uint8_t*>(cache_v), slot, kv_h, lane, n_kv, v0h, v1h, v2h, v3h);
                } else if constexpr (KV_FMT == 0) {
                    const size_t off = (static_cast<size_t>(slot) * n_kv + kv_h) * D + d4;
                    const uint2 ku = __ldg(reinterpret_cast<const uint2*>(static_cast<const __half*>(cache_k) + off));
                    const uint2 vu = __ldg(reinterpret_cast<const uint2*>(static_cast<const __half*>(cache_v) + off));
                    const _Float16* kp16 = reinterpret_cast<const _Float16*>(&ku);
                    const _Float16* vp16 = reinterpret_cast<const _Float16*>(&vu);
                    k0h = kp16[0]; k1h = kp16[1]; k2h = kp16[2]; k3h = kp16[3];
                    v0h = vp16[0]; v1h = vp16[1]; v2h = vp16[2]; v3h = vp16[3];
                } else {
                    k0h = static_cast<_Float16>(load_kv_elem<KV_FMT>(cache_k, slot, kv_h, d4 + 0, n_kv));
                    k1h = static_cast<_Float16>(load_kv_elem<KV_FMT>(cache_k, slot, kv_h, d4 + 1, n_kv));
                    k2h = static_cast<_Float16>(load_kv_elem<KV_FMT>(cache_k, slot, kv_h, d4 + 2, n_kv));
                    k3h = static_cast<_Float16>(load_kv_elem<KV_FMT>(cache_k, slot, kv_h, d4 + 3, n_kv));
                    v0h = static_cast<_Float16>(load_kv_elem<KV_FMT>(cache_v, slot, kv_h, d4 + 0, n_kv));
                    v1h = static_cast<_Float16>(load_kv_elem<KV_FMT>(cache_v, slot, kv_h, d4 + 1, n_kv));
                    v2h = static_cast<_Float16>(load_kv_elem<KV_FMT>(cache_v, slot, kv_h, d4 + 2, n_kv));
                    v3h = static_cast<_Float16>(load_kv_elem<KV_FMT>(cache_v, slot, kv_h, d4 + 3, n_kv));
                }
            }
            struct F16x4 { _Float16 a, b, c, d; };
            *reinterpret_cast<uint2*>(&s_k[kt][d4]) = __builtin_bit_cast(uint2, F16x4{k0h, k1h, k2h, k3h});
            s_vt[d4 + 0][kt] = v0h; s_vt[d4 + 1][kt] = v1h; s_vt[d4 + 2][kt] = v2h; s_vt[d4 + 3][kt] = v3h;
        }
        hip_dev::lds_barrier();

        if (row_ok && k0 <= my_abs) {
            f32x8_t s_vec = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
            for (int dk = 0; dk < 8; ++dk) {
                const f16_frag_t kf = WmmaF16::load_frag(&s_k[l16][dk * 16 + k_sub]);
                s_vec = WmmaF16::mma(q_frag[dk], kf, s_vec);
            }

            const bool all_valid = (k0 >= my_k_start) && (k0 + 15 < pos0) && (k0 + 15 < sp_k1);
            const int kp_lane = k0 + l16;
            bool k_valid = all_valid;
            if (!all_valid) {
                k_valid = (kp_lane >= my_k_start) && (kp_lane <= my_abs) && (kp_lane < sp_k1);
                if (d_tree_mask != nullptr && k_valid && kp_lane >= pos0) {
                    k_valid = ((my_tree_mask >> (kp_lane - pos0)) & 1u) != 0u;
                }
            }
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int h = strata::glimmer::hip_wmma::detail::wmma_d_row(i, hi);
                const float sc = k_valid ? s_vec[i] : -1e30f;
                const float tile_m = dpp16_max(sc);
                const float prev_m = m_max[i];
                const float new_m  = fmaxf(prev_m, tile_m);
                const float p_val  = k_valid ? exp2f(sc - new_m) : 0.0f;
                const float tile_l = dpp16_sum(p_val);
                if (new_m > prev_m) {
                    const float alpha = (prev_m > -1e29f) ? exp2f(prev_m - new_m) : 0.0f;
#pragma unroll
                    for (int dt = 0; dt < 8; ++dt) o_acc[dt][i] *= alpha;
                    l_sum[i] = l_sum[i] * alpha + tile_l;
                    m_max[i] = new_m;
                } else {
                    l_sum[i] += tile_l;
                }
                s_p[wave][h][l16] = static_cast<_Float16>(p_val);
            }

            __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
            __builtin_amdgcn_wave_barrier();
            __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");

            const f16_frag_t pf = WmmaF16::load_frag(&s_p[wave][l16][k_sub]);
#pragma unroll
            for (int dt = 0; dt < 8; ++dt) {
                const f16_frag_t vf = WmmaF16::load_frag(&s_vt[dt * 16 + l16][k_sub]);
                o_acc[dt] = WmmaF16::mma(pf, vf, o_acc[dt]);
            }
        }
        hip_dev::lds_barrier();
    }

    if (row_ok) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int h = strata::glimmer::hip_wmma::detail::wmma_d_row(i, hi);
            const size_t ml = (static_cast<size_t>(row) * n_head + h_base + h) * num_splits + sp;
            if (l16 == 0) {
                part_m[ml] = (l_sum[i] > 0.0f) ? (m_max[i] * kLn2) : -INFINITY;
                part_l[ml] = l_sum[i];
            }
#pragma unroll
            for (int dt = 0; dt < 8; ++dt) {
                part_o[ml * D + dt * 16 + l16] = o_acc[dt][i];
            }
        }
    }
#else
    (void)q; (void)cache_k; (void)cache_v; (void)part_o; (void)part_m; (void)part_l;
    (void)d_pos; (void)T; (void)n_head; (void)n_kv; (void)sw_win; (void)kv_cap; (void)sw_mask;
    (void)scale; (void)num_splits;
#endif
}

// V17-2: Double-Tile K_TILE=32 Wave32 FP16 WMMA Split-KV Decode Attention supporting Q_WAVES=16 AND Q_WAVES=8!
// Q_WAVES=8 (256 threads, 28.1 KiB <= 32 KiB -> 2 WGs/CU!) doubles SWA CU utilization (32 -> 64 CUs) with 0 extra kv_part_o!
template <int KV_FMT, int Q_WAVES = 16>
__global__ void __launch_bounds__(Q_WAVES * 32) k_hip_flash_decode_gqa16_wmma_split_s1_k32(
    const float* __restrict__ q,
    const void* __restrict__ cache_k,
    const void* __restrict__ cache_v,
    float* __restrict__ part_o,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    const int* __restrict__ d_pos,
    int T, int n_head, int n_kv, int sw_win, int kv_cap, int sw_mask,
    float scale, int num_splits,
    const uint32_t* __restrict__ d_tree_mask = nullptr,
    const int8_t* __restrict__ d_tree_depth = nullptr) {
#if GLIMMER_HIP_HAS_WMMA
    constexpr int D = 128;
    constexpr int GQA = 16;
    constexpr int K_TILE = 32;
    constexpr int SUB_ITERS = K_TILE / Q_WAVES;  // 2 for Q_WAVES=16, 4 for Q_WAVES=8
    constexpr float kLog2e = 1.4426950408889634074f;
    constexpr float kLn2   = 0.6931471805599453094f;

    const int pos0 = *d_pos;
    const int tid  = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int l16  = lane & 15;
    const int hi   = lane >> 4;
    const int k_sub = strata::glimmer::hip_wmma::detail::wmma_k_offset(hi);

    const int kv_h     = static_cast<int>(blockIdx.x);
    const int row_base = static_cast<int>(blockIdx.y) * Q_WAVES;
    const int sp       = static_cast<int>(blockIdx.z);
    const int row      = row_base + wave;
    const bool row_ok  = (row < T);
    const int tile_r   = min(Q_WAVES, T - row_base);
    const int h_base   = kv_h * GQA;

    const int min_k_block = (sw_win > 0)
        ? max(0, (d_tree_mask ? pos0 : (pos0 + row_base)) - sw_win + 1) : 0;
    const int max_k_full  = pos0 + row_base + tile_r - 1;
    const int total_k     = max(0, max_k_full - min_k_block + 1);
    const int chunk_sz    = (total_k + num_splits - 1) / num_splits;
    const int sp_k0       = min_k_block + sp * chunk_sz;
    const int sp_k1       = min(max_k_full + 1, sp_k0 + chunk_sz);

    if (sp_k0 >= sp_k1) {
        if (row_ok && l16 == 0) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int h = strata::glimmer::hip_wmma::detail::wmma_d_row(i, hi);
                const size_t ml = (static_cast<size_t>(row) * n_head + h_base + h) * num_splits + sp;
                part_m[ml] = -INFINITY;
                part_l[ml] = 0.0f;
            }
        }
        return;
    }

    __shared__ alignas(16) _Float16 s_k[K_TILE][D + 8];
    __shared__ alignas(8)  _Float16 s_vt[D][K_TILE + 4];
    __shared__ alignas(16) _Float16 s_p[Q_WAVES][GQA][K_TILE + 8];

    auto load_vf_a8 = [](const _Float16* p) __attribute__((always_inline)) -> f16_frag_t {
#if GLIMMER_HIP_IS_GFX12
        const uint2 v0 = *reinterpret_cast<const uint2*>(p);
        const uint2 v1 = *reinterpret_cast<const uint2*>(p + 4);
        struct Pair2 { uint2 a, b; } pr{v0, v1};
        return __builtin_bit_cast(f16_frag_t, pr);
#else
        const uint2 v0 = *reinterpret_cast<const uint2*>(p);
        const uint2 v1 = *reinterpret_cast<const uint2*>(p + 4);
        const uint2 v2 = *reinterpret_cast<const uint2*>(p + 8);
        const uint2 v3 = *reinterpret_cast<const uint2*>(p + 12);
        struct Pair4 { uint2 a, b, c, d; } pr{v0, v1, v2, v3};
        return __builtin_bit_cast(f16_frag_t, pr);
#endif
    };

    const float scale2 = scale * kLog2e;
    f16_frag_t q_frag[8];
    if (row_ok) {
        const float* qr = q + (static_cast<size_t>(row) * static_cast<size_t>(n_head) +
                               static_cast<size_t>(h_base + l16)) * D;
#pragma unroll
        for (int dk = 0; dk < 8; ++dk) {
            const int d0 = dk * 16 + k_sub;
#if GLIMMER_HIP_IS_GFX12
            f16_frag_t qf;
#pragma unroll
            for (int j = 0; j < 8; ++j) qf[j] = static_cast<_Float16>(__ldg(qr + d0 + j) * scale2);
            q_frag[dk] = qf;
#else
            f16_frag_t qf;
#pragma unroll
            for (int j = 0; j < 16; ++j) qf[j] = static_cast<_Float16>(__ldg(qr + d0 + j) * scale2);
            q_frag[dk] = qf;
#endif
        }
    } else {
#pragma unroll
        for (int dk = 0; dk < 8; ++dk) q_frag[dk] = WmmaF16::zero_frag();
    }

    float m_max[8];
    float l_sum[8];
    f32x8_t o_acc[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        m_max[i] = -1e30f;
        l_sum[i] = 0.0f;
        o_acc[i] = f32x8_t{0, 0, 0, 0, 0, 0, 0, 0};
    }

    const int my_abs     = pos0 + row;
    const int my_depth   = (d_tree_depth != nullptr && row_ok) ? static_cast<int>(d_tree_depth[row]) : row;
    const int my_k_start = (sw_win > 0) ? max(0, (pos0 + my_depth) - sw_win + 1) : 0;
    const uint32_t my_tree_mask = (d_tree_mask != nullptr && row_ok) ? d_tree_mask[row] : 0xFFFFFFFFu;
    const int d4         = 4 * lane;

    struct F16x4 { _Float16 a, b, c, d; };
    uint2    pk[SUB_ITERS];
    _Float16 pv[SUB_ITERS][4];

    auto prefetch_kv32 = [&](int k_base) __attribute__((always_inline)) {
#pragma unroll
        for (int sub = 0; sub < SUB_ITERS; ++sub) {
            const int kp = k_base + sub * Q_WAVES + wave;
            _Float16 k0h = 0, k1h = 0, k2h = 0, k3h = 0;
            _Float16 v0h = 0, v1h = 0, v2h = 0, v3h = 0;
            if (kp < sp_k1) {
                const int slot = fa_sw_slot(kp, kv_cap, sw_mask);
                if constexpr (KV_FMT == 4) {
                    load_kv4_q4_1_f16(static_cast<const uint8_t*>(cache_k), slot, kv_h, lane, n_kv, k0h, k1h, k2h, k3h);
                    load_kv4_q4_1_f16(static_cast<const uint8_t*>(cache_v), slot, kv_h, lane, n_kv, v0h, v1h, v2h, v3h);
                } else if constexpr (KV_FMT == 1) {
                    load_kv4_q8_0_f16(static_cast<const uint8_t*>(cache_k), slot, kv_h, lane, n_kv, k0h, k1h, k2h, k3h);
                    load_kv4_q8_0_f16(static_cast<const uint8_t*>(cache_v), slot, kv_h, lane, n_kv, v0h, v1h, v2h, v3h);
                } else if constexpr (KV_FMT == 0) {
                    const size_t off = (static_cast<size_t>(slot) * n_kv + kv_h) * D + d4;
                    const uint2 ku = __ldg(reinterpret_cast<const uint2*>(static_cast<const __half*>(cache_k) + off));
                    const uint2 vu = __ldg(reinterpret_cast<const uint2*>(static_cast<const __half*>(cache_v) + off));
                    const _Float16* kp16 = reinterpret_cast<const _Float16*>(&ku);
                    const _Float16* vp16 = reinterpret_cast<const _Float16*>(&vu);
                    k0h = kp16[0]; k1h = kp16[1]; k2h = kp16[2]; k3h = kp16[3];
                    v0h = vp16[0]; v1h = vp16[1]; v2h = vp16[2]; v3h = vp16[3];
                }
            }
            pk[sub]    = __builtin_bit_cast(uint2, F16x4{k0h, k1h, k2h, k3h});
            pv[sub][0] = v0h; pv[sub][1] = v1h; pv[sub][2] = v2h; pv[sub][3] = v3h;
        }
    };

    auto commit_kv32 = [&]() __attribute__((always_inline)) {
#pragma unroll
        for (int sub = 0; sub < SUB_ITERS; ++sub) {
            const int kt = sub * Q_WAVES + wave;
            *reinterpret_cast<uint2*>(&s_k[kt][d4]) = pk[sub];
            s_vt[d4 + 0][kt] = pv[sub][0];
            s_vt[d4 + 1][kt] = pv[sub][1];
            s_vt[d4 + 2][kt] = pv[sub][2];
            s_vt[d4 + 3][kt] = pv[sub][3];
        }
    };

    prefetch_kv32(sp_k0);
    commit_kv32();
    hip_dev::lds_barrier();

    for (int k0 = sp_k0; k0 < sp_k1; k0 += K_TILE) {
        const bool has_next = (k0 + K_TILE < sp_k1);
        if (has_next) {
            // V16-2: Software-pipeline next 32 KV tokens from GDDR6 BEFORE all 32 FP16 WMMAs + softmax!
            prefetch_kv32(k0 + K_TILE);
        }

        if (row_ok && k0 <= my_abs) {
            const bool has_hi = (k0 + 16 < sp_k1) && (k0 + 16 <= my_abs);
            f32x8_t s_vec0 = {0, 0, 0, 0, 0, 0, 0, 0};
            f32x8_t s_vec1 = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
            for (int dk = 0; dk < 8; ++dk) {
                const f16_frag_t kf0 = WmmaF16::load_frag(&s_k[l16][dk * 16 + k_sub]);
                s_vec0 = WmmaF16::mma(q_frag[dk], kf0, s_vec0);
            }
            if (has_hi) {
#pragma unroll
                for (int dk = 0; dk < 8; ++dk) {
                    const f16_frag_t kf1 = WmmaF16::load_frag(&s_k[16 + l16][dk * 16 + k_sub]);
                    s_vec1 = WmmaF16::mma(q_frag[dk], kf1, s_vec1);
                }
            }

            const bool all_valid0 = (k0 >= my_k_start) && (k0 + 15 < pos0) && (k0 + 15 < sp_k1);
            const int kp0 = k0 + l16;
            bool kv0 = all_valid0;
            if (!all_valid0) {
                kv0 = (kp0 >= my_k_start) && (kp0 <= my_abs) && (kp0 < sp_k1);
                if (d_tree_mask != nullptr && kv0 && kp0 >= pos0) kv0 = ((my_tree_mask >> (kp0 - pos0)) & 1u) != 0u;
            }
            bool kv1 = false;
            if (has_hi) {
                const bool all_valid1 = (k0 + 16 >= my_k_start) && (k0 + 31 < pos0) && (k0 + 31 < sp_k1);
                const int kp1 = k0 + 16 + l16;
                kv1 = all_valid1;
                if (!all_valid1) {
                    kv1 = (kp1 >= my_k_start) && (kp1 <= my_abs) && (kp1 < sp_k1);
                    if (d_tree_mask != nullptr && kv1 && kp1 >= pos0) kv1 = ((my_tree_mask >> (kp1 - pos0)) & 1u) != 0u;
                }
            }

#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int h = strata::glimmer::hip_wmma::detail::wmma_d_row(i, hi);
                const float sc0 = kv0 ? s_vec0[i] : -1e30f;
                const float sc1 = kv1 ? s_vec1[i] : -1e30f;
                const float tile_m = dpp16_max(fmaxf(sc0, sc1));
                const float prev_m = m_max[i];
                const float new_m  = fmaxf(prev_m, tile_m);
                const float p0     = kv0 ? exp2f(sc0 - new_m) : 0.0f;
                const float p1     = kv1 ? exp2f(sc1 - new_m) : 0.0f;
                const float tile_l = dpp16_sum(p0 + p1);
                if (new_m > prev_m) {
                    const float alpha = (prev_m > -1e29f) ? exp2f(prev_m - new_m) : 0.0f;
#pragma unroll
                    for (int dt = 0; dt < 8; ++dt) o_acc[dt][i] *= alpha;
                    l_sum[i] = l_sum[i] * alpha + tile_l;
                    m_max[i] = new_m;
                } else {
                    l_sum[i] += tile_l;
                }
                s_p[wave][h][l16]      = static_cast<_Float16>(p0);
                s_p[wave][h][16 + l16] = static_cast<_Float16>(p1);
            }

            __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
            __builtin_amdgcn_wave_barrier();
            __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");

            const f16_frag_t pf0 = WmmaF16::load_frag(&s_p[wave][l16][k_sub]);
#pragma unroll
            for (int dt = 0; dt < 8; ++dt) {
                const f16_frag_t vf0 = load_vf_a8(&s_vt[dt * 16 + l16][k_sub]);
                o_acc[dt] = WmmaF16::mma(pf0, vf0, o_acc[dt]);
            }
            if (has_hi) {
                const f16_frag_t pf1 = WmmaF16::load_frag(&s_p[wave][l16][16 + k_sub]);
#pragma unroll
                for (int dt = 0; dt < 8; ++dt) {
                    const f16_frag_t vf1 = load_vf_a8(&s_vt[dt * 16 + l16][16 + k_sub]);
                    o_acc[dt] = WmmaF16::mma(pf1, vf1, o_acc[dt]);
                }
            }
        }
        if (has_next) {
            hip_dev::lds_barrier();
            commit_kv32();
            hip_dev::lds_barrier();
        }
    }

    if (row_ok) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int h = strata::glimmer::hip_wmma::detail::wmma_d_row(i, hi);
            const size_t ml = (static_cast<size_t>(row) * n_head + h_base + h) * num_splits + sp;
            if (l16 == 0) {
                part_m[ml] = (l_sum[i] > 0.0f) ? (m_max[i] * kLn2) : -INFINITY;
                part_l[ml] = l_sum[i];
            }
#pragma unroll
            for (int dt = 0; dt < 8; ++dt) {
                part_o[ml * D + dt * 16 + l16] = o_acc[dt][i];
            }
        }
    }
#else
    (void)q; (void)cache_k; (void)cache_v; (void)part_o; (void)part_m; (void)part_l;
    (void)d_pos; (void)T; (void)n_head; (void)n_kv; (void)sw_win; (void)kv_cap; (void)sw_mask;
    (void)scale; (void)num_splits; (void)d_tree_mask; (void)d_tree_depth;
#endif
}

}  // namespace detail

inline bool launch_flash_decode_wmma_split(
    int kv_fmt, const float* q, const void* cache_k, const void* cache_v,
    float* part_o, float* part_m, float* part_l,
    const int* d_pos, int T, int n_head, int n_kv, int head_dim,
    int sw_win, int kv_cap, float scale, int num_splits, hipStream_t stream,
    const uint32_t* d_tree_mask = nullptr, const int8_t* d_tree_depth = nullptr) {
    if (!strata::glimmer::hip_wmma::device_has_wmma() ||
        head_dim != 128 || n_kv <= 0 || (n_head / n_kv) != 16 || (n_head % n_kv) != 0 ||
        T < 2 || T > 32 || num_splits <= 0) {
        return false;
    }
    const int sw_mask = (kv_cap <= 0) ? -1 : (((kv_cap & (kv_cap - 1)) == 0) ? (kv_cap - 1) : 0);
    static const bool use_16w_env = []() {
        const char* e = std::getenv("GLIMMER_WMMA_ATTN_16W");
        return (e == nullptr || std::atoi(e) != 0);
    }();
    static const bool use_k32_env = []() {
        const char* e = std::getenv("GLIMMER_WMMA_ATTN_K32");
        return (e && std::atoi(e) != 0);
    }();
    static const int swa_8w_mode = []() {
        const char* e = std::getenv("GLIMMER_WMMA_ATTN_K32_8W");
        return (e && *e) ? std::atoi(e) : 0;  // 0=16W both, 1=8W SWA only, 2=8W both!
    }();
    const bool want_8w_k32 = use_k32_env && ((swa_8w_mode == 2) || (swa_8w_mode == 1 && sw_win > 0));
    if (want_8w_k32) {
        const dim3 grid(static_cast<unsigned>(n_kv), static_cast<unsigned>((T + 7) / 8), static_cast<unsigned>(num_splits));
        switch (kv_fmt) {
            case 0:
                detail::k_hip_flash_decode_gqa16_wmma_split_s1_k32<0, 8><<<grid, 256, 0, stream>>>(
                    q, cache_k, cache_v, part_o, part_m, part_l, d_pos, T, n_head, n_kv, sw_win, kv_cap, sw_mask, scale, num_splits, d_tree_mask, d_tree_depth);
                return hipGetLastError() == hipSuccess;
            case 1:
                detail::k_hip_flash_decode_gqa16_wmma_split_s1_k32<1, 8><<<grid, 256, 0, stream>>>(
                    q, cache_k, cache_v, part_o, part_m, part_l, d_pos, T, n_head, n_kv, sw_win, kv_cap, sw_mask, scale, num_splits, d_tree_mask, d_tree_depth);
                return hipGetLastError() == hipSuccess;
            case 4:
                detail::k_hip_flash_decode_gqa16_wmma_split_s1_k32<4, 8><<<grid, 256, 0, stream>>>(
                    q, cache_k, cache_v, part_o, part_m, part_l, d_pos, T, n_head, n_kv, sw_win, kv_cap, sw_mask, scale, num_splits, d_tree_mask, d_tree_depth);
                return hipGetLastError() == hipSuccess;
            default:
                return false;
        }
    }
    const bool use_16w = use_16w_env && (T > 8);
    if (use_16w) {
        const dim3 grid(static_cast<unsigned>(n_kv), static_cast<unsigned>((T + 15) / 16), static_cast<unsigned>(num_splits));
        if (use_k32_env) {
            switch (kv_fmt) {
                case 0:
                    detail::k_hip_flash_decode_gqa16_wmma_split_s1_k32<0, 16><<<grid, 512, 0, stream>>>(
                        q, cache_k, cache_v, part_o, part_m, part_l, d_pos, T, n_head, n_kv, sw_win, kv_cap, sw_mask, scale, num_splits, d_tree_mask, d_tree_depth);
                    return hipGetLastError() == hipSuccess;
                case 1:
                    detail::k_hip_flash_decode_gqa16_wmma_split_s1_k32<1, 16><<<grid, 512, 0, stream>>>(
                        q, cache_k, cache_v, part_o, part_m, part_l, d_pos, T, n_head, n_kv, sw_win, kv_cap, sw_mask, scale, num_splits, d_tree_mask, d_tree_depth);
                    return hipGetLastError() == hipSuccess;
                case 4:
                    detail::k_hip_flash_decode_gqa16_wmma_split_s1_k32<4, 16><<<grid, 512, 0, stream>>>(
                        q, cache_k, cache_v, part_o, part_m, part_l, d_pos, T, n_head, n_kv, sw_win, kv_cap, sw_mask, scale, num_splits, d_tree_mask, d_tree_depth);
                    return hipGetLastError() == hipSuccess;
                default:
                    return false;
            }
        }
        switch (kv_fmt) {
            case 0:
                detail::k_hip_flash_decode_gqa16_wmma_split_s1<0, 16><<<grid, 512, 0, stream>>>(
                    q, cache_k, cache_v, part_o, part_m, part_l, d_pos, T, n_head, n_kv, sw_win, kv_cap, sw_mask, scale, num_splits, d_tree_mask, d_tree_depth);
                return hipGetLastError() == hipSuccess;
            case 1:
                detail::k_hip_flash_decode_gqa16_wmma_split_s1<1, 16><<<grid, 512, 0, stream>>>(
                    q, cache_k, cache_v, part_o, part_m, part_l, d_pos, T, n_head, n_kv, sw_win, kv_cap, sw_mask, scale, num_splits, d_tree_mask, d_tree_depth);
                return hipGetLastError() == hipSuccess;
            case 4:
                detail::k_hip_flash_decode_gqa16_wmma_split_s1<4, 16><<<grid, 512, 0, stream>>>(
                    q, cache_k, cache_v, part_o, part_m, part_l, d_pos, T, n_head, n_kv, sw_win, kv_cap, sw_mask, scale, num_splits, d_tree_mask, d_tree_depth);
                return hipGetLastError() == hipSuccess;
            default:
                return false;
        }
    }
    const dim3 grid(static_cast<unsigned>(n_kv), static_cast<unsigned>((T + 7) / 8), static_cast<unsigned>(num_splits));
    switch (kv_fmt) {
        case 0:
            detail::k_hip_flash_decode_gqa16_wmma_split_s1<0, 8><<<grid, 256, 0, stream>>>(
                q, cache_k, cache_v, part_o, part_m, part_l, d_pos, T, n_head, n_kv, sw_win, kv_cap, sw_mask, scale, num_splits, d_tree_mask, d_tree_depth);
            return hipGetLastError() == hipSuccess;
        case 1:
            detail::k_hip_flash_decode_gqa16_wmma_split_s1<1, 8><<<grid, 256, 0, stream>>>(
                q, cache_k, cache_v, part_o, part_m, part_l, d_pos, T, n_head, n_kv, sw_win, kv_cap, sw_mask, scale, num_splits, d_tree_mask, d_tree_depth);
            return hipGetLastError() == hipSuccess;
        case 4:
            detail::k_hip_flash_decode_gqa16_wmma_split_s1<4, 8><<<grid, 256, 0, stream>>>(
                q, cache_k, cache_v, part_o, part_m, part_l, d_pos, T, n_head, n_kv, sw_win, kv_cap, sw_mask, scale, num_splits, d_tree_mask, d_tree_depth);
            return hipGetLastError() == hipSuccess;
        default:
            return false;
    }
}

namespace detail {

// Wave32 FP16 WMMA Split-KV Bidirectional Attention for DFlash-2 Draft (GQA 4:1, n_head=32, n_kv=8, M=16, D=128).
// Packs 4 rows x 4 heads = 16 queries per wave (4 waves = all 16 rows x 4 heads per KV head in ONE block!).
// Grid: (n_kv=8, 1, num_splits=8) = 64 CTAs (1x KV read instead of 8x!). Static LDS = 13.6 KiB.
__global__ void __launch_bounds__(128) k_hip_flash_draft_gqa4_wmma_split_s1(
    const float* __restrict__ q,
    const __half* __restrict__ cache_k,
    const __half* __restrict__ cache_v,
    float* __restrict__ part_o,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    const int* __restrict__ d_kv_len,
    int T, int n_head, int n_kv, int sw_win, int kv_cap, int sw_mask,
    float scale, int num_splits, const int* __restrict__ d_min_pos) {
#if GLIMMER_HIP_HAS_WMMA
    constexpr int D = 128;
    constexpr int Q_WAVES = 4;
    constexpr int K_TILE = 16;
    constexpr float kLog2e = 1.4426950408889634074f;
    constexpr float kLn2   = 0.6931471805599453094f;

    const int end_p = *d_kv_len;
    const int tid   = static_cast<int>(threadIdx.x);
    const int wave  = tid >> 5;   // 0..3 -> 4 rows per wave (rows wave*4 + 0..3)
    const int lane  = tid & 31;
    const int l16   = lane & 15;  // 0..15 -> 4 rows x 4 heads
    const int hi    = lane >> 4;
    const int k_sub = strata::glimmer::hip_wmma::detail::wmma_k_offset(hi);

    const int kv_h   = static_cast<int>(blockIdx.x);
    const int sp     = static_cast<int>(blockIdx.z);
    const int h_base = kv_h * 4;

    int p0 = (sw_win > 0 && end_p > sw_win) ? (end_p - sw_win) : 0;
    if (d_min_pos != nullptr) {
        const int mp = min(*d_min_pos, max(0, end_p - 1));
        if (mp > p0) p0 = mp;
    }
    const int n_pos    = max(0, end_p - p0);
    const int chunk_sz = (n_pos + num_splits - 1) / num_splits;
    const int sp_start = sp * chunk_sz;
    const int sp_end   = min(sp_start + chunk_sz, n_pos);

    if (sp_start >= sp_end) {
        if (l16 == 0) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int qi = strata::glimmer::hip_wmma::detail::wmma_d_row(i, hi);
                const int r  = wave * 4 + (qi >> 2);
                const int h  = h_base + (qi & 3);
                if (r < T) {
                    const size_t ml = (static_cast<size_t>(r) * n_head + h) * num_splits + sp;
                    part_m[ml] = -INFINITY;
                    part_l[ml] = 0.0f;
                }
            }
        }
        return;
    }

    __shared__ alignas(16) _Float16 s_k[K_TILE][D + 8];
    __shared__ alignas(16) _Float16 s_vt[D][K_TILE + 8];
    __shared__ alignas(16) _Float16 s_p[Q_WAVES][16][K_TILE + 8];

    const int q_row = wave * 4 + (l16 >> 2);
    const int q_h   = h_base + (l16 & 3);
    const float scale2 = scale * kLog2e;
    f16_frag_t q_frag[8];
    if (q_row < T) {
        const float* qr = q + (static_cast<size_t>(q_row) * n_head + q_h) * D;
#pragma unroll
        for (int dk = 0; dk < 8; ++dk) {
            const int d0 = dk * 16 + k_sub;
#if GLIMMER_HIP_IS_GFX12
            f16_frag_t qf;
#pragma unroll
            for (int j = 0; j < 8; ++j) qf[j] = static_cast<_Float16>(__ldg(qr + d0 + j) * scale2);
            q_frag[dk] = qf;
#else
            f16_frag_t qf;
#pragma unroll
            for (int j = 0; j < 16; ++j) qf[j] = static_cast<_Float16>(__ldg(qr + d0 + j) * scale2);
            q_frag[dk] = qf;
#endif
        }
    } else {
#pragma unroll
        for (int dk = 0; dk < 8; ++dk) q_frag[dk] = WmmaF16::zero_frag();
    }

    float m_max[8];
    float l_sum[8];
    f32x8_t o_acc[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        m_max[i] = -1e30f;
        l_sum[i] = 0.0f;
        o_acc[i] = f32x8_t{0, 0, 0, 0, 0, 0, 0, 0};
    }

    const int d4 = 4 * lane;
    for (int p_base = sp_start; p_base < sp_end; p_base += K_TILE) {
        const int tile_n = min(K_TILE, sp_end - p_base);
        // 4 waves x 4 sub-iters = 16 KV tokens, 32 lanes x 4 dims = 128 dims!
#pragma unroll
        for (int sub = 0; sub < 4; ++sub) {
            const int kt = sub * Q_WAVES + wave;
            _Float16 k0h = 0, k1h = 0, k2h = 0, k3h = 0;
            _Float16 v0h = 0, v1h = 0, v2h = 0, v3h = 0;
            if (kt < tile_n) {
                const int abs_k = p0 + p_base + kt;
                const int slot = fa_sw_slot(abs_k, kv_cap, sw_mask);
                const size_t off = (static_cast<size_t>(slot) * n_kv + kv_h) * D + d4;
                const uint2 ku = __ldg(reinterpret_cast<const uint2*>(cache_k + off));
                const uint2 vu = __ldg(reinterpret_cast<const uint2*>(cache_v + off));
                const _Float16* kp16 = reinterpret_cast<const _Float16*>(&ku);
                const _Float16* vp16 = reinterpret_cast<const _Float16*>(&vu);
                k0h = kp16[0]; k1h = kp16[1]; k2h = kp16[2]; k3h = kp16[3];
                v0h = vp16[0]; v1h = vp16[1]; v2h = vp16[2]; v3h = vp16[3];
            }
            struct F16x4 { _Float16 a, b, c, d; };
            *reinterpret_cast<uint2*>(&s_k[kt][d4]) = __builtin_bit_cast(uint2, F16x4{k0h, k1h, k2h, k3h});
            s_vt[d4 + 0][kt] = v0h; s_vt[d4 + 1][kt] = v1h; s_vt[d4 + 2][kt] = v2h; s_vt[d4 + 3][kt] = v3h;
        }
        hip_dev::lds_barrier();

        f32x8_t s_vec = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
        for (int dk = 0; dk < 8; ++dk) {
            const f16_frag_t kf = WmmaF16::load_frag(&s_k[l16][dk * 16 + k_sub]);
            s_vec = WmmaF16::mma(q_frag[dk], kf, s_vec);
        }

        const bool k_valid = (l16 < tile_n);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int qi = strata::glimmer::hip_wmma::detail::wmma_d_row(i, hi);
            const float sc = k_valid ? s_vec[i] : -1e30f;
            const float tile_m = dpp16_max(sc);
            const float prev_m = m_max[i];
            const float new_m  = fmaxf(prev_m, tile_m);
            const float p_val  = k_valid ? exp2f(sc - new_m) : 0.0f;
            const float tile_l = dpp16_sum(p_val);
            if (new_m > prev_m) {
                const float alpha = (prev_m > -1e29f) ? exp2f(prev_m - new_m) : 0.0f;
#pragma unroll
                for (int dt = 0; dt < 8; ++dt) o_acc[dt][i] *= alpha;
                l_sum[i] = l_sum[i] * alpha + tile_l;
                m_max[i] = new_m;
            } else {
                l_sum[i] += tile_l;
            }
            s_p[wave][qi][l16] = static_cast<_Float16>(p_val);
        }

        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
        __builtin_amdgcn_wave_barrier();
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");

        const f16_frag_t pf = WmmaF16::load_frag(&s_p[wave][l16][k_sub]);
#pragma unroll
        for (int dt = 0; dt < 8; ++dt) {
            const f16_frag_t vf = WmmaF16::load_frag(&s_vt[dt * 16 + l16][k_sub]);
            o_acc[dt] = WmmaF16::mma(pf, vf, o_acc[dt]);
        }
        hip_dev::lds_barrier();
    }

#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int qi = strata::glimmer::hip_wmma::detail::wmma_d_row(i, hi);
        const int r  = wave * 4 + (qi >> 2);
        const int h  = h_base + (qi & 3);
        if (r < T) {
            const size_t ml = (static_cast<size_t>(r) * n_head + h) * num_splits + sp;
            if (l16 == 0) {
                part_m[ml] = (l_sum[i] > 0.0f) ? (m_max[i] * kLn2) : -INFINITY;
                part_l[ml] = l_sum[i];
            }
#pragma unroll
            for (int dt = 0; dt < 8; ++dt) {
                part_o[ml * D + dt * 16 + l16] = o_acc[dt][i];
            }
        }
    }
#else
    (void)q; (void)cache_k; (void)cache_v; (void)part_o; (void)part_m; (void)part_l;
    (void)d_kv_len; (void)T; (void)n_head; (void)n_kv; (void)sw_win; (void)kv_cap; (void)sw_mask;
    (void)scale; (void)num_splits; (void)d_min_pos;
#endif
}

}  // namespace detail

inline bool launch_flash_draft_gqa4_wmma_split(
    const float* q, const __half* cache_k, const __half* cache_v,
    float* part_o, float* part_m, float* part_l,
    const int* d_kv_len, int T, int n_head, int n_kv, int head_dim,
    int sw_win, int kv_cap, float scale, int num_splits, const int* d_min_pos, hipStream_t stream) {
    if (!strata::glimmer::hip_wmma::device_has_wmma() ||
        head_dim != 128 || n_kv <= 0 || (n_head / n_kv) != 4 || (n_head % n_kv) != 0 ||
        T <= 0 || T > 16 || num_splits <= 0) {
        return false;
    }
    const int sw_mask = (kv_cap <= 0) ? -1 : (((kv_cap & (kv_cap - 1)) == 0) ? (kv_cap - 1) : 0);
    const dim3 grid(static_cast<unsigned>(n_kv), 1u, static_cast<unsigned>(num_splits));
    detail::k_hip_flash_draft_gqa4_wmma_split_s1<<<grid, 128, 0, stream>>>(
        q, cache_k, cache_v, part_o, part_m, part_l,
        d_kv_len, T, n_head, n_kv, sw_win, kv_cap, sw_mask, scale, num_splits, d_min_pos);
    return hipGetLastError() == hipSuccess;
}

}  // namespace strata::glimmer::hip_fa
