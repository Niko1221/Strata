#pragma once
// engine/src/glimmer/hip/glimmer_hip_flash_attn.cuh
// Cleanroom AMD Wave32 FP16 WMMA FlashAttention-2 Prefill for Muse-Glimmer 1.5 (GQA 16:1, head_dim=128).
//
// Strict LDS safety: total static LDS = 13.6 KiB, 30.5 KiB for the RDNA4 16-row kernel (<< 64 KiB RDNA2/3/3.5/4 hardware ceiling, 0 WDDM TDR risk).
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

// Loads 8 KV elements into LDS with one 4-byte (Q4_1), 8-byte (Q8_0) or 16-byte (FP16) read instead of 8 single reads.
// Q4_1 packs elements j and j + 16 in one byte, so its 8 elements are two runs of 4.
template <int FMT>
__device__ __forceinline__ void load_kv_vec8(
    const void* __restrict__ cache, int slot, int kv_h, int grp, int sub, int n_kv,
    int kt, _Float16 (&s_k)[32][136], _Float16 (&s_vt)[128][40], bool is_k) {
    constexpr int D = 128;
    const int d_grp = grp * 32;
    if constexpr (FMT == 4) {
        // Q4_1: 20 bytes/block (fp16 d, fp16 m, 16 B qs), 4-byte aligned!
        const int stride = (n_kv * D / 32) * 20;
        const uint8_t* blk = static_cast<const uint8_t*>(cache) + static_cast<size_t>(slot) * stride + (kv_h * 4 + grp) * 20;
        const uint32_t dm = __ldg(reinterpret_cast<const uint32_t*>(blk));
        const float sc = __half2float(__ushort_as_half(dm & 0xFFFFu));
        const float mn = __half2float(__ushort_as_half(dm >> 16));
        const uint32_t q4 = __ldg(reinterpret_cast<const uint32_t*>(blk + 4 + sub * 4));
        const int d_lo = d_grp + sub * 4;
        const int d_hi = d_lo + 16;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t qb = (q4 >> (j * 8)) & 0xFFu;
            const _Float16 vlo = static_cast<_Float16>(static_cast<float>(qb & 0x0Fu) * sc + mn);
            const _Float16 vhi = static_cast<_Float16>(static_cast<float>(qb >> 4) * sc + mn);
            if (is_k) {
                s_k[kt][d_lo + j] = vlo;
                s_k[kt][d_hi + j] = vhi;
            } else {
                s_vt[d_lo + j][kt] = vlo;
                s_vt[d_hi + j][kt] = vhi;
            }
        }
    } else if constexpr (FMT == 1) {
        // Q8_0: [n_kv*D int8 qs][n_kv*4 fp16 scales], 8-byte aligned qs!
        const int stride = n_kv * D + (n_kv * D / 32) * 2;
        const uint8_t* row = static_cast<const uint8_t*>(cache) + static_cast<size_t>(slot) * stride;
        const float sc = __half2float(__ushort_as_half(
            __ldg(reinterpret_cast<const uint16_t*>(row + n_kv * D + (kv_h * 4 + grp) * 2))));
        const int d0 = d_grp + sub * 8;
        const uint2 q8 = __ldg(reinterpret_cast<const uint2*>(row + kv_h * D + d0));
        const uint32_t words[2] = {q8.x, q8.y};
#pragma unroll
        for (int w = 0; w < 2; ++w) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int8_t q = static_cast<int8_t>((words[w] >> (j * 8)) & 0xFFu);
                const _Float16 v = static_cast<_Float16>(static_cast<float>(q) * sc);
                if (is_k) s_k[kt][d0 + w * 4 + j] = v;
                else      s_vt[d0 + w * 4 + j][kt] = v;
            }
        }
    } else {
        static_assert(FMT == 0, "Q5_0 / Q4_0 use the 4-row kernel");
        // FP16: 8 halves per read, 16-byte aligned!
        const int d0 = d_grp + sub * 8;
        const auto* p = static_cast<const __half*>(cache) + static_cast<size_t>(slot) * (n_kv * D) + kv_h * D + d0;
        const uint4 h8 = __ldg(reinterpret_cast<const uint4*>(p));
        const uint32_t words[4] = {h8.x, h8.y, h8.z, h8.w};
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const uint32_t bits = (words[j >> 1] >> ((j & 1) * 16)) & 0xFFFFu;
            const _Float16 v = static_cast<_Float16>(__half2float(__ushort_as_half(bits)));
            if (is_k) s_k[kt][d0 + j] = v;
            else      s_vt[d0 + j][kt] = v;
        }
    }
}

// Same attention as k_hip_flash_prefill_gqa16_wmma below, for 16 query rows per workgroup instead of 4:
// one dequantized K/V tile in LDS serves 16 rows, so the KV cache is read a quarter as often.
//   Grid: ((T + 15) / 16, n_kv), Block: 512 threads (16 waves, one query row x 16 Q heads each).
//   Static LDS: s_k[32][136] (8.5 KiB) + s_vt[128][40] (10 KiB) + s_p[16][16][24] (12 KiB) = 30.5 KiB.
// The softmax still advances in steps of 16 keys from the same start, so the result is bit-identical.
template <int KV_FMT>
__global__ void __launch_bounds__(512) k_hip_flash_prefill_gqa16_wmma_q16(
    const float* __restrict__ q,
    const void* __restrict__ cache_k,
    const void* __restrict__ cache_v,
    float* __restrict__ out,
    const int* __restrict__ d_pos,
    int T, int n_head, int n_kv, int kv_cap, int sw_mask, float scale) {
#if GLIMMER_HIP_IS_GFX12
    constexpr int D = 128;
    constexpr int GQA = 16;
    constexpr int Q_WAVES = 16;
    constexpr int K_BATCH = 32;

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

    __shared__ alignas(16) _Float16 s_k[K_BATCH][D + 8];
    __shared__ alignas(16) _Float16 s_vt[D][K_BATCH + 8];
    __shared__ alignas(16) _Float16 s_p[Q_WAVES][GQA][16 + 8];

    f16_frag_t q_frag[8];
    if (row_ok) {
        const float* qr = q + (static_cast<size_t>(row) * static_cast<size_t>(n_head) +
                               static_cast<size_t>(h_base + l16)) * D;
#pragma unroll
        for (int dk = 0; dk < 8; ++dk) {
            const int d0 = dk * 16 + k_sub;
            f16_frag_t qf;
#pragma unroll
            for (int j = 0; j < 8; ++j) qf[j] = static_cast<_Float16>(__ldg(qr + d0 + j) * scale);
            q_frag[dk] = qf;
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

    const int my_abs = pos0 + row;
    const int max_k_block = pos0 + min(T - 1, row_base + Q_WAVES - 1);
    const int max_k_row4  = pos0 + min(T - 1, (row | 3));  // last key the 4-row kernel loads for this row

    const int ld_kt  = tid >> 4;
    const int ld_grp = (tid >> 2) & 3;
    const int ld_sub = tid & 3;

    for (int k0 = 0; k0 <= max_k_block; k0 += K_BATCH) {
        const int kp = k0 + ld_kt;
        if (kp <= max_k_block) {
            const int slot = fa_sw_slot(kp, kv_cap, sw_mask);
            load_kv_vec8<KV_FMT>(cache_k, slot, kv_h, ld_grp, ld_sub, n_kv, ld_kt, s_k, s_vt, true);
            load_kv_vec8<KV_FMT>(cache_v, slot, kv_h, ld_grp, ld_sub, n_kv, ld_kt, s_k, s_vt, false);
        } else {
            const int d0 = ld_grp * 32 + ld_sub * 8;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                s_k[ld_kt][d0 + j]  = static_cast<_Float16>(0.0f);
                s_vt[d0 + j][ld_kt] = static_cast<_Float16>(0.0f);
            }
        }
        hip_dev::lds_barrier();

#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int kt_off = ks * 16;
            const int k_cur  = k0 + kt_off;
            if (row_ok && k_cur <= my_abs) {
                f32x8_t s_vec = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
                for (int dk = 0; dk < 8; ++dk) {
                    const f16_frag_t kf = WmmaF16::load_frag(&s_k[kt_off + l16][dk * 16 + k_sub]);
                    s_vec = WmmaF16::mma(q_frag[dk], kf, s_vec);
                }

                const int kp_lane = k_cur + l16;
                const bool k_valid = kp_lane <= my_abs;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int h = strata::glimmer::hip_wmma::detail::wmma_d_row(i, hi);
                    const float sc = k_valid ? s_vec[i] : -1e30f;
                    const float tile_m = dpp16_max(sc);
                    const float new_m  = fmaxf(m_max[i], tile_m);
                    const float alpha  = (m_max[i] > -1e29f) ? expf(m_max[i] - new_m) : 0.0f;
                    const float p_val  = k_valid ? expf(sc - new_m) : 0.0f;
                    const float tile_l = dpp16_sum(p_val);
                    if (alpha != 1.0f) {
#pragma unroll
                        for (int dt = 0; dt < 8; ++dt) {
                            o_acc[dt][i] *= alpha;
                        }
                    }
                    l_sum[i] = l_sum[i] * alpha + tile_l;
                    m_max[i] = new_m;
                    s_p[wave][h][l16] = static_cast<_Float16>(p_val);
                }

                // Only this wave wrote s_p[wave], so waiting for its own LDS stores is enough.
                asm volatile("s_wait_dscnt 0x0" ::: "memory");
                __builtin_amdgcn_wave_barrier();

                const f16_frag_t pf = WmmaF16::load_frag(&s_p[wave][l16][k_sub]);
                if (k_cur + 15 <= max_k_row4) {
#pragma unroll
                    for (int dt = 0; dt < 8; ++dt) {
                        const f16_frag_t vf = WmmaF16::load_frag(&s_vt[dt * 16 + l16][kt_off + k_sub]);
                        o_acc[dt] = WmmaF16::mma(pf, vf, o_acc[dt]);
                    }
                } else {
                    // This row's last tile: later rows' V must be 0 as in the 4-row kernel (0 * inf is NaN, 0 * -v is -0).
#pragma unroll
                    for (int dt = 0; dt < 8; ++dt) {
                        f16_frag_t vf = WmmaF16::load_frag(&s_vt[dt * 16 + l16][kt_off + k_sub]);
#pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            if (k_cur + k_sub + j > max_k_row4) vf[j] = static_cast<_Float16>(0.0f);
                        }
                        o_acc[dt] = WmmaF16::mma(pf, vf, o_acc[dt]);
                    }
                }
            }
        }
        hip_dev::lds_barrier();
    }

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
    (void)T; (void)n_head; (void)n_kv; (void)kv_cap; (void)sw_mask; (void)scale;
#endif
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
    int dev = 0;
    hipDeviceProp_t prop{};
    if (hipGetDevice(&dev) != hipSuccess || hipGetDeviceProperties(&prop, dev) != hipSuccess ||
        !hip_compat::gcn_has_wmma(prop.gcnArchName) ||
        head_dim != 128 || n_kv <= 0 || (n_head / n_kv) != 16 || (n_head % n_kv) != 0 || T < 16) {
        return false;
    }
    const int sw_mask = (kv_cap <= 0) ? -1 : (((kv_cap & (kv_cap - 1)) == 0) ? (kv_cap - 1) : 0);
    // Global layers on RDNA4. Sliding-window layers start their key loop at a row-dependent position, so grouping
    // 16 rows there would move the softmax steps and change the rounding.
    if (T >= 256 && sw_win == 0 && hip_compat::gcn_is_rdna4(prop.gcnArchName)) {
        const dim3 grid16(static_cast<unsigned>((T + 15) / 16), static_cast<unsigned>(n_kv));
        switch (kv_fmt) {
            case 0:
                detail::k_hip_flash_prefill_gqa16_wmma_q16<0><<<grid16, 512, 0, stream>>>(
                    q, cache_k, cache_v, out, d_pos, T, n_head, n_kv, kv_cap, sw_mask, scale);
                return hipGetLastError() == hipSuccess;
            case 1:
                detail::k_hip_flash_prefill_gqa16_wmma_q16<1><<<grid16, 512, 0, stream>>>(
                    q, cache_k, cache_v, out, d_pos, T, n_head, n_kv, kv_cap, sw_mask, scale);
                return hipGetLastError() == hipSuccess;
            case 4:
                detail::k_hip_flash_prefill_gqa16_wmma_q16<4><<<grid16, 512, 0, stream>>>(
                    q, cache_k, cache_v, out, d_pos, T, n_head, n_kv, kv_cap, sw_mask, scale);
                return hipGetLastError() == hipSuccess;
            default:
                break;  // Q5_0 / Q4_0: 4-row kernel below
        }
    }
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

}  // namespace strata::glimmer::hip_fa
