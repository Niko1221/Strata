// engine/src/glimmer/sycl/glimmer_sycl_kernels.dp.cpp
// Core SYCL kernels for Muse-Glimmer 1.5 + DFlash-2 + C1..C64 continuous batching.
// Tuned for Intel Xe2 Battlemage (bmg-g31 B70 / bmg-g21 B580) with 0 B register spills
// and 100% Linux + Windows SYCL portability.

#include "glimmer_sycl_kernels.hpp"

#include <sycl/sycl.hpp>
#include <sycl/ext/oneapi/experimental/group_load_store.hpp>
#if __has_include(<sycl/ext/intel/experimental/grf_size_properties.hpp>)
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#define GLIMMER_HAVE_GRF_PROP 1
#else
#define GLIMMER_HAVE_GRF_PROP 0
#endif

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <type_traits>

namespace strata::glimmer::sycl_kernels {

namespace {

inline float q81_finite_clamp(float v) {
    return sycl::fabs(v) > 65504.0f ? sycl::copysign(65504.0f, v) : v;
}

inline float sg32_sum(sycl::sub_group sg, float v) {
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) {
        v += sycl::permute_group_by_xor(sg, v, static_cast<uint32_t>(d));
    }
    return v;
}

inline float sg32_max(sycl::sub_group sg, float v) {
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) {
        v = sycl::fmax(v, sycl::permute_group_by_xor(sg, v, static_cast<uint32_t>(d)));
    }
    return v;
}

inline float sg32_min(sycl::sub_group sg, float v) {
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) {
        v = sycl::fmin(v, sycl::permute_group_by_xor(sg, v, static_cast<uint32_t>(d)));
    }
    return v;
}

template <typename Block>
inline void q81_quant_sg32_write(sycl::sub_group sg, float v, int lane, Block* dst_blk, int row = 0) {
    float amax = sycl::fabs(v);
    float sum = v;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = sycl::fmax(amax, sycl::permute_group_by_xor(sg, amax, static_cast<uint32_t>(off)));
        sum += sycl::permute_group_by_xor(sg, sum, static_cast<uint32_t>(off));
    }
    float d = 0.0f;
    float inv_d = 0.0f;
    if (lane == 0) {
        d = q81_finite_clamp(amax / 127.0f);
        inv_d = (amax != 0.0f && d != 0.0f) ? (1.0f / d) : 0.0f;
    }
    inv_d = sycl::group_broadcast(sg, inv_d, 0);
    int8_t q = 0;
    if (amax != 0.0f) {
        const float qf = sycl::round(v * inv_d);
        q = static_cast<int8_t>(qf > 127.0f ? 127.0f : (qf < -127.0f ? -127.0f : qf));
    }
    if constexpr (std::is_same_v<Block, Q81Tile16>) {
        reinterpret_cast<int8_t*>(dst_blk->qs)[row * 32 + lane] = q;
        if (lane == 0) {
            // Match both half-precision round trips in quantize + pack.
            dst_blk->d[row] = fp16_bits_to_f32_dev(f32_to_fp16_bits_dev(d));
            dst_blk->s[row] = fp16_bits_to_f32_dev(f32_to_fp16_bits_dev(q81_finite_clamp(sum)));
        }
    } else {
        dst_blk->qs[lane] = q;
        if (lane == 0) {
            dst_blk->d_bits = f32_to_fp16_bits_dev(d);
            dst_blk->s_bits = f32_to_fp16_bits_dev(q81_finite_clamp(sum));
        }
    }
}

// Quantize 4 consecutive floats per lane (8 lanes = 32 floats = 1 Q8_1 block) across a 32-lane subgroup (4 blocks = 128 dims!).
inline void q81_quant_sg8_vec4_write(sycl::sub_group sg, sycl::float4 v, int lane, Q81BlockRaw* dst_head_blks) {
    const int blk = lane >> 3;      // 0..3
    const int sub_lane = lane & 7;  // 0..7
    float amax = sycl::fmax(sycl::fmax(sycl::fabs(v.x()), sycl::fabs(v.y())),
                            sycl::fmax(sycl::fabs(v.z()), sycl::fabs(v.w())));
    float sum = (v.x() + v.y()) + (v.z() + v.w());
#pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
        amax = sycl::fmax(amax, sycl::permute_group_by_xor(sg, amax, static_cast<uint32_t>(off)));
        sum += sycl::permute_group_by_xor(sg, sum, static_cast<uint32_t>(off));
    }
    const float d = q81_finite_clamp(amax / 127.0f);
    const float inv_d = (amax != 0.0f && d != 0.0f) ? (1.0f / d) : 0.0f;
    auto q1 = [&](float f) -> int8_t {
        if (amax == 0.0f) return 0;
        const float qf = sycl::round(f * inv_d);
        return static_cast<int8_t>(qf > 127.0f ? 127.0f : (qf < -127.0f ? -127.0f : qf));
    };
    Q81BlockRaw* dst = dst_head_blks + blk;
    dst->qs[4 * sub_lane + 0] = q1(v.x());
    dst->qs[4 * sub_lane + 1] = q1(v.y());
    dst->qs[4 * sub_lane + 2] = q1(v.z());
    dst->qs[4 * sub_lane + 3] = q1(v.w());
    if (sub_lane == 0) {
        dst->d_bits = f32_to_fp16_bits_dev(d);
        dst->s_bits = f32_to_fp16_bits_dev(q81_finite_clamp(sum));
    }
}

static constexpr float kRopeInvFreq500k[64] = {
    0x1.0000000000000p+0f, 0x1.a115820000000p-1f, 0x1.53c38a0000000p-1f, 0x1.14c7080000000p-1f,
    0x1.c2ef760000000p-2f, 0x1.6f56fa0000000p-2f, 0x1.2b3dc60000000p-2f, 0x1.e788c20000000p-3f,
    0x1.8d275e0000000p-3f, 0x1.4387400000000p-3f, 0x1.078d3e0000000p-3f, 0x1.ad63380000000p-4f,
    0x1.5dc95a0000000p-4f, 0x1.1cf1300000000p-4f, 0x1.d03cd00000000p-5f, 0x1.7a2d080000000p-5f,
    0x1.3411900000000p-5f, 0x1.f5ea7e0000000p-6f, 0x1.98de920000000p-6f, 0x1.4d12740000000p-6f,
    0x1.0f53860000000p-6f, 0x1.ba0dd80000000p-7f, 0x1.681ad80000000p-7f, 0x1.2558fe0000000p-7f,
    0x1.ddee9c0000000p-8f, 0x1.8554ea0000000p-8f, 0x1.3d28040000000p-8f, 0x1.025c6a0000000p-8f,
    0x1.a4ee400000000p-9f, 0x1.56e5ba0000000p-9f, 0x1.1754820000000p-9f, 0x1.c718200000000p-10f,
    0x1.72ba440000000p-10f, 0x1.2e00480000000p-10f, 0x1.ec07d40000000p-11f, 0x1.90d10c0000000p-11f,
    0x1.46831a0000000p-11f, 0x1.09fb7e0000000p-11f, 0x1.b159020000000p-12f, 0x1.6103320000000p-12f,
    0x1.1f91f00000000p-12f, 0x1.d484e00000000p-13f, 0x1.7da9e80000000p-13f, 0x1.36e8ea0000000p-13f,
    0x1.fa8b840000000p-14f, 0x1.9ca3ea0000000p-14f, 0x1.5024d60000000p-14f, 0x1.11d4200000000p-14f,
    0x1.be21880000000p-15f, 0x1.6b6d0e0000000p-15f, 0x1.280d960000000p-15f, 0x1.e257020000000p-16f,
    0x1.88ec220000000p-16f, 0x1.4014d20000000p-16f, 0x1.04be680000000p-16f, 0x1.a8d0100000000p-17f,
    0x1.5a0f4e0000000p-17f, 0x1.19e8020000000p-17f, 0x1.cb4a9a0000000p-18f, 0x1.76258e0000000p-18f,
    0x1.30c94e0000000p-18f, 0x1.f091840000000p-19f, 0x1.9483600000000p-19f, 0x1.4985fe0000000p-19f,
};

inline float rope_inv_freq(int tid, int head_dim, float rope_base) {
    if (rope_base == 500000.0f && head_dim == 128) return kRopeInvFreq500k[tid];
    return 1.0f / sycl::pow(rope_base, static_cast<float>(2 * tid) / static_cast<float>(head_dim));
}

inline void rope_sincos(int abs_pos, float freq, float& sn, float& cs) {
    constexpr double kTwoPi    = 6.283185307179586476925286766559;
    constexpr double kInvTwoPi = 0.15915494309189533576888376337251;
    const double ang = static_cast<double>(abs_pos) * static_cast<double>(freq);
    const double k   = sycl::rint(ang * kInvTwoPi);
    const float red  = static_cast<float>(sycl::fma(-k, kTwoPi, ang));
    sn = sycl::sin(red);
    cs = sycl::cos(red);
}

// ---- NVFP4 (1x16 UE4M3 + E2M1) KV helpers ----

inline uint8_t nvfp4_f32_to_e4m3(float v) {
    if (!(v > 0.0f)) return 0u;
    if (v >= 448.0f) return 0x7Eu;
    const uint32_t bits = sycl::bit_cast<uint32_t>(v);
    int exp = static_cast<int>((bits >> 23) & 0xFFu) - 127 + 7;
    const uint32_t frac = bits & 0x7FFFFFu;
    if (exp <= 0) {
        const float scaled = v * 512.0f;
        int m = static_cast<int>(sycl::rint(scaled));
        if (m < 0) m = 0;
        if (m > 7) return 0x08u;
        return static_cast<uint8_t>(m);
    }
    int man = static_cast<int>((frac + 0x80000u) >> 20);
    if (man >= 8) { man = 0; ++exp; }
    if (exp >= 15) return 0x7Eu;
    return static_cast<uint8_t>((exp << 3) | man);
}

inline uint8_t nvfp4_f32_to_e2m1(float v) {
    const uint8_t sgn = (v < 0.0f) ? 8u : 0u;
    const float a = sycl::fabs(v);
    uint8_t mag = 0u;
    if (a < 0.25f) mag = 0u;
    else if (a < 0.75f) mag = 1u;
    else if (a < 1.25f) mag = 2u;
    else if (a < 1.75f) mag = 3u;
    else if (a < 2.5f) mag = 4u;
    else if (a < 3.5f) mag = 5u;
    else if (a < 5.0f) mag = 6u;
    else mag = 7u;
    return static_cast<uint8_t>(sgn | mag);
}

inline float nvfp4_e2m1_deq(uint8_t code, float half_scale) {
    constexpr int8_t kE2M1x2[16] = {
        0, 1, 2, 3, 4, 6, 8, 12,
        0, -1, -2, -3, -4, -6, -8, -12
    };
    return static_cast<float>(kE2M1x2[code & 15u]) * half_scale;
}

// Unified KV vec4 loader (head_dim=128, lane in 0..31 -> 4 elements at 4*lane..4*lane+3).
template <KvCacheFmt FMT>
inline void kv_load_vec4(const void* cache_k, const void* cache_v,
                         size_t phys_tok, int kvh, int n_kv, int head_dim, int lane,
                         sycl::float4& out_k, sycl::float4& out_v) {
    if constexpr (FMT == KvCacheFmt::Fp16) {
        const auto* ck = static_cast<const sycl::half*>(cache_k);
        const auto* cv = static_cast<const sycl::half*>(cache_v);
        const size_t off = (phys_tok * static_cast<size_t>(n_kv) + static_cast<size_t>(kvh)) * head_dim + 4 * lane;
        const auto kh = *reinterpret_cast<const sycl::vec<sycl::half, 4>*>(ck + off);
        const auto vh = *reinterpret_cast<const sycl::vec<sycl::half, 4>*>(cv + off);
        out_k = sycl::float4(static_cast<float>(kh[0]), static_cast<float>(kh[1]),
                             static_cast<float>(kh[2]), static_cast<float>(kh[3]));
        out_v = sycl::float4(static_cast<float>(vh[0]), static_cast<float>(vh[1]),
                             static_cast<float>(vh[2]), static_cast<float>(vh[3]));
    } else if constexpr (FMT == KvCacheFmt::Q8_0) {
        const int nv = n_kv * head_dim;
        const int stride = kv8_stride(n_kv, head_dim);
        const auto* kcell = static_cast<const int8_t*>(cache_k) + phys_tok * static_cast<size_t>(stride);
        const auto* vcell = static_cast<const int8_t*>(cache_v) + phys_tok * static_cast<size_t>(stride);
        const int elem = kvh * head_dim + 4 * lane;
        const int grp = elem >> 5;
        const float ks = static_cast<float>(reinterpret_cast<const sycl::half*>(kcell + nv)[grp]);
        const float vs = static_cast<float>(reinterpret_cast<const sycl::half*>(vcell + nv)[grp]);
        const auto kq = *reinterpret_cast<const sycl::vec<int8_t, 4>*>(kcell + elem);
        const auto vq = *reinterpret_cast<const sycl::vec<int8_t, 4>*>(vcell + elem);
        out_k = sycl::float4(kq[0] * ks, kq[1] * ks, kq[2] * ks, kq[3] * ks);
        out_v = sycl::float4(vq[0] * vs, vq[1] * vs, vq[2] * vs, vq[3] * vs);
    } else if constexpr (FMT == KvCacheFmt::Q5_0 || FMT == KvCacheFmt::Q4_0) {
        constexpr bool IS_Q5 = (FMT == KvCacheFmt::Q5_0);
        constexpr int BLK_BYTES = IS_Q5 ? 22 : 18;
        const int stride = kvq_stride(n_kv, head_dim, IS_Q5);
        const int blk_idx = kvh * (head_dim >> 5) + ((4 * lane) >> 5);
        const int j0 = (4 * lane) & 31;
        const auto* kblk = static_cast<const uint8_t*>(cache_k) + phys_tok * static_cast<size_t>(stride) + blk_idx * BLK_BYTES;
        const auto* vblk = static_cast<const uint8_t*>(cache_v) + phys_tok * static_cast<size_t>(stride) + blk_idx * BLK_BYTES;
        auto load4 = [&](const uint8_t* blk) -> sycl::float4 {
            const float d = fp16_bits_to_f32_dev(rd_u16_le_dev(blk));
            float vals[4];
            if constexpr (IS_Q5) {
                const uint32_t qh = rd_u32_le_dev(blk + 2);
                const uint8_t* qs = blk + 6;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int jj = j0 + j;
                    const uint8_t qb = qs[jj & 15];
                    const int nib = (jj < 16) ? (qb & 0xF) : (qb >> 4);
                    const int hi = static_cast<int>((qh >> jj) & 1u) << 4;
                    vals[j] = static_cast<float>((nib | hi) - 16) * d;
                }
            } else {
                const uint8_t* qs = blk + 2;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int jj = j0 + j;
                    const uint8_t qb = qs[jj & 15];
                    const int nib = (jj < 16) ? (qb & 0xF) : (qb >> 4);
                    vals[j] = static_cast<float>(nib - 8) * d;
                }
            }
            return sycl::float4(vals[0], vals[1], vals[2], vals[3]);
        };
        out_k = load4(kblk);
        out_v = load4(vblk);
    } else if constexpr (FMT == KvCacheFmt::Q4_1) {
        const int stride = kv_q4_1_stride(n_kv, head_dim);
        const int blk_idx = kvh * (head_dim >> 5) + ((4 * lane) >> 5);
        const int j0 = (4 * lane) & 31;
        const auto* kblk = static_cast<const uint8_t*>(cache_k) + phys_tok * static_cast<size_t>(stride) + blk_idx * 20;
        const auto* vblk = static_cast<const uint8_t*>(cache_v) + phys_tok * static_cast<size_t>(stride) + blk_idx * 20;
        auto load4 = [&](const uint8_t* blk) -> sycl::float4 {
            const float d = fp16_bits_to_f32_dev(rd_u16_le_dev(blk));
            const float m = fp16_bits_to_f32_dev(rd_u16_le_dev(blk + 2));
            const uint8_t* qs = blk + 4;
            float vals[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int jj = j0 + j;
                const uint8_t qb = qs[jj & 15];
                const int nib = (jj < 16) ? (qb & 0xF) : (qb >> 4);
                vals[j] = static_cast<float>(nib) * d + m;
            }
            return sycl::float4(vals[0], vals[1], vals[2], vals[3]);
        };
        out_k = load4(kblk);
        out_v = load4(vblk);
    } else { // NvFp4 (64-elem superblock = 4 x 16: 4 B UE4M3 scales + 32 B E2M1)
        const int stride = kv_nvfp4_stride(n_kv, head_dim);
        const int elem = 4 * lane;
        const int sb_idx = kvh * (head_dim >> 6) + (elem >> 6);
        const int sub = (elem >> 4) & 3;
        const int j0 = elem & 15;
        const auto* ksb = static_cast<const uint8_t*>(cache_k) + phys_tok * static_cast<size_t>(stride) + sb_idx * 36;
        const auto* vsb = static_cast<const uint8_t*>(cache_v) + phys_tok * static_cast<size_t>(stride) + sb_idx * 36;
        auto load4 = [&](const uint8_t* sb) -> sycl::float4 {
            const float hs = ue4m3_to_f32_half_dev(sb[sub]);
            const uint8_t* qs = sb + 4 + sub * 8;
            float vals[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int jj = j0 + j;
                const uint8_t qb = qs[jj & 7];
                const uint8_t code = (jj < 8) ? (qb & 0xFu) : (qb >> 4);
                vals[j] = nvfp4_e2m1_deq(code, hs);
            }
            return sycl::float4(vals[0], vals[1], vals[2], vals[3]);
        };
        out_k = load4(ksb);
        out_v = load4(vsb);
    }
}

// Unified KV writer from 128-element SLM arrays (64 threads = 2 subgroups of 32).
template <KvCacheFmt FMT>
inline void kv_store_from_slm(sycl::nd_item<2> it, sycl::sub_group sg,
                              const float* s_kbuf, const float* s_vbuf,
                              void* cache_k, void* cache_v,
                              size_t phys_tok, int kv_h, int n_kv, int head_dim) {
    const int tid = static_cast<int>(it.get_local_id(1));
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if constexpr (FMT == KvCacheFmt::Fp16) {
        auto* ck = static_cast<sycl::half*>(cache_k);
        auto* cv = static_cast<sycl::half*>(cache_v);
        const size_t dst_off = (phys_tok * static_cast<size_t>(n_kv) + static_cast<size_t>(kv_h)) * head_dim;
        ck[dst_off + 2 * tid]     = static_cast<sycl::half>(s_kbuf[2 * tid]);
        ck[dst_off + 2 * tid + 1] = static_cast<sycl::half>(s_kbuf[2 * tid + 1]);
        cv[dst_off + 2 * tid]     = static_cast<sycl::half>(s_vbuf[2 * tid]);
        cv[dst_off + 2 * tid + 1] = static_cast<sycl::half>(s_vbuf[2 * tid + 1]);
    } else if constexpr (FMT == KvCacheFmt::Q8_0) {
        const int nv = n_kv * head_dim;
        const int stride = kv8_stride(n_kv, head_dim);
        auto* kcell = static_cast<int8_t*>(cache_k) + phys_tok * static_cast<size_t>(stride);
        auto* vcell = static_cast<int8_t*>(cache_v) + phys_tok * static_cast<size_t>(stride);
        const int base = kv_h * head_dim;
#pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int grp = warp * 2 + pass; // 0..3
            const int idx = grp * 32 + lane;
            const float kx = s_kbuf[idx];
            const float vx = s_vbuf[idx];
            const float ak = sg32_max(sg, sycl::fabs(kx));
            const float av = sg32_max(sg, sycl::fabs(vx));
            const float dk = sycl::fmax(ak, 1e-8f) / 127.0f;
            const float dv = sycl::fmax(av, 1e-8f) / 127.0f;
            kcell[base + idx] = static_cast<int8_t>(sycl::rint(kx / dk));
            vcell[base + idx] = static_cast<int8_t>(sycl::rint(vx / dv));
            if (lane == 0) {
                const int g_abs = (base >> 5) + grp;
                reinterpret_cast<sycl::half*>(kcell + nv)[g_abs] = static_cast<sycl::half>(dk);
                reinterpret_cast<sycl::half*>(vcell + nv)[g_abs] = static_cast<sycl::half>(dv);
            }
        }
    } else if constexpr (FMT == KvCacheFmt::Q5_0 || FMT == KvCacheFmt::Q4_0) {
        constexpr bool IS_Q5 = (FMT == KvCacheFmt::Q5_0);
        constexpr int BLK_BYTES = IS_Q5 ? 22 : 18;
        const int stride = kvq_stride(n_kv, head_dim, IS_Q5);
        const int b_base = kv_h * (head_dim >> 5);
        auto* kcell = static_cast<uint8_t*>(cache_k) + phys_tok * static_cast<size_t>(stride);
        auto* vcell = static_cast<uint8_t*>(cache_v) + phys_tok * static_cast<size_t>(stride);
#pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int grp = warp * 2 + pass;
            auto quant_blk = [&](const float* sbuf, uint8_t* cell) {
                const float xf = sbuf[grp * 32 + lane];
                float vmax = xf;
                int vidx = lane;
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    const float o = sycl::permute_group_by_xor(sg, vmax, static_cast<uint32_t>(off));
                    const int oi = sycl::permute_group_by_xor(sg, vidx, static_cast<uint32_t>(off));
                    if constexpr (IS_Q5) {
                        if (sycl::fabs(o) > sycl::fabs(vmax) || (sycl::fabs(o) == sycl::fabs(vmax) && oi < vidx)) {
                            vmax = o; vidx = oi;
                        }
                    } else {
                        if (sycl::fabs(o) > sycl::fabs(vmax) || (sycl::fabs(o) == sycl::fabs(vmax) && o > vmax)) {
                            vmax = o; vidx = oi;
                        }
                    }
                }
                const float d = IS_Q5 ? (vmax / -16.0f) : (vmax * -0.125f);
                const float id = (d != 0.0f) ? (1.0f / d) : 0.0f;
                int xi;
                if constexpr (IS_Q5) {
                    xi = sycl::min(31, sycl::max(0, static_cast<int>(xf * id + 16.5f)));
                } else {
                    xi = sycl::min(15, sycl::max(0, static_cast<int>(sycl::rint(xf * id + 8.0f))));
                }
                const int xi_hi = sycl::shift_group_left(sg, xi, 16);
                uint8_t* dst = cell + (b_base + grp) * BLK_BYTES;
                if (lane == 0) {
                    const uint16_t dh = f32_to_fp16_bits_dev(d);
                    dst[0] = static_cast<uint8_t>(dh & 0xFFu);
                    dst[1] = static_cast<uint8_t>(dh >> 8);
                }
                if constexpr (IS_Q5) {
                    uint32_t qh = (static_cast<uint32_t>(xi >> 4) & 1u) << lane;
#pragma unroll
                    for (int off = 16; off > 0; off >>= 1) {
                        qh |= sycl::permute_group_by_xor(sg, qh, static_cast<uint32_t>(off));
                    }
                    if (lane < 4) dst[2 + lane] = static_cast<uint8_t>(qh >> (8 * lane));
                    if (lane < 16) dst[6 + lane] = static_cast<uint8_t>((xi & 0xF) | ((xi_hi & 0xF) << 4));
                } else {
                    if (lane < 16) dst[2 + lane] = static_cast<uint8_t>((xi & 0xF) | ((xi_hi & 0xF) << 4));
                }
            };
            quant_blk(s_kbuf, kcell);
            quant_blk(s_vbuf, vcell);
        }
    } else if constexpr (FMT == KvCacheFmt::Q4_1) {
        const int stride = kv_q4_1_stride(n_kv, head_dim);
        const int b_base = kv_h * (head_dim >> 5);
        auto* kcell = static_cast<uint8_t*>(cache_k) + phys_tok * static_cast<size_t>(stride);
        auto* vcell = static_cast<uint8_t*>(cache_v) + phys_tok * static_cast<size_t>(stride);
#pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int grp = warp * 2 + pass;
            auto quant_blk = [&](const float* sbuf, uint8_t* cell) {
                const float xf = sbuf[grp * 32 + lane];
                const float vmin = sg32_min(sg, xf);
                const float vmax = sg32_max(sg, xf);
                const sycl::half m_h = static_cast<sycl::half>(q81_finite_clamp(vmin));
                const float m_f = static_cast<float>(m_h);
                const float range = sycl::fmax(0.0f, vmax - m_f);
                const sycl::half d_h = static_cast<sycl::half>(q81_finite_clamp(range * (1.0f / 15.0f)));
                const float d_f = static_cast<float>(d_h);
                const float id = (d_f > 0.0f) ? (1.0f / d_f) : 0.0f;
                const int xi = (d_f > 0.0f) ? sycl::min(15, sycl::max(0, static_cast<int>(sycl::rint((xf - m_f) * id)))) : 0;
                const int xi_hi = sycl::shift_group_left(sg, xi, 16);
                uint8_t* dst = cell + (b_base + grp) * 20;
                if (lane == 0) {
                    const uint16_t dh = sycl::bit_cast<uint16_t>(d_h);
                    const uint16_t mh = sycl::bit_cast<uint16_t>(m_h);
                    dst[0] = static_cast<uint8_t>(dh & 0xFFu);
                    dst[1] = static_cast<uint8_t>(dh >> 8);
                    dst[2] = static_cast<uint8_t>(mh & 0xFFu);
                    dst[3] = static_cast<uint8_t>(mh >> 8);
                }
                if (lane < 16) dst[4 + lane] = static_cast<uint8_t>((xi & 0xF) | ((xi_hi & 0xF) << 4));
            };
            quant_blk(s_kbuf, kcell);
            quant_blk(s_vbuf, vcell);
        }
    } else { // NvFp4
        const int stride = kv_nvfp4_stride(n_kv, head_dim);
        const int sb_base = kv_h * (head_dim >> 6);
        auto* kcell = static_cast<uint8_t*>(cache_k) + phys_tok * static_cast<size_t>(stride);
        auto* vcell = static_cast<uint8_t*>(cache_v) + phys_tok * static_cast<size_t>(stride);
        // 2 warps: each warp handles 1 superblock of 64 elements (4 sub-blocks of 16)
        const int sb = warp; // 0..1
        const int half_w = lane >> 4; // 0..1
        const int gl = lane & 15;     // 0..15
#pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int sub = pass * 2 + half_w; // 0..3
            auto quant_sub = [&](const float* sbuf, uint8_t* cell) {
                const float xf = sbuf[sb * 64 + sub * 16 + gl];
                float amax = sycl::fabs(xf);
#pragma unroll
                for (int o = 8; o > 0; o >>= 1) {
                    amax = sycl::fmax(amax, sycl::permute_group_by_xor(sg, amax, static_cast<uint32_t>(o)));
                }
                uint8_t s_raw = nvfp4_f32_to_e4m3(amax * (1.0f / 6.0f));
                if (amax > 0.0f && s_raw == 0u) s_raw = 1u;
                const float sf = ue4m3_to_f32_half_dev(s_raw) * 2.0f;
                const float inv_sf = (sf > 0.0f) ? (1.0f / sf) : 0.0f;
                const uint8_t qv = nvfp4_f32_to_e2m1(xf * inv_sf);
                const uint8_t qv_hi = static_cast<uint8_t>(sycl::shift_group_left(sg, static_cast<int>(qv), 8));
                uint8_t* dst = cell + (sb_base + sb) * 36;
                if (gl == 0) dst[sub] = s_raw;
                if (gl < 8) dst[4 + sub * 8 + gl] = static_cast<uint8_t>((qv & 0xFu) | ((qv_hi & 0xFu) << 4));
            };
            quant_sub(s_kbuf, kcell);
            quant_sub(s_vbuf, vcell);
        }
    }
}

// Kernel tag classes for clean per-kernel AOT splitting & spill auditing.
class KSetInt;
class KAddF32;
class KScaleF32;
class KF32ToBf16;
class KF32ToF16;
class KInterleaveKv;
class KCopyTap2D;
class KRmsNorm;
class KRmsNormQ81;
class KResidualRmsNorm;
class KResidualRmsNormQ81;
class KQuantizeQ81;
class KAttnGate;
class KAttnGateQuantQ81;
class KSwigluInplace;
class KSwigluQuantQ81;
template <KvCacheFmt FMT, bool STACKED, bool PAGED> class KQkNormRopeKv;
template <bool STACKED> class KQkNormRopeOnly;
template <KvCacheFmt FMT> class KGqaSplitS1;
enum class SplitInput { Target, Expanded, Draft, Draft8 };
template <int Heads, SplitInput Input, bool Batch> class KGqaBmgSplitFp16;
class KGqaSplitReduce;
template <KvCacheFmt FMT> class KGqaFlashPrefill;
class KDflashGqa4SplitS1;
template <KvCacheFmt FMT> class KGqaPagedBatched;
template <KvCacheFmt FMT> class KGqaPagedSplitS1;
class KFillMaskRows;
class KDflashConvQ81;
class KDflashConvAddRmsNormQ81;
class KDflashSelectorChain15;
class KSoftcapScale;
class KLogitsEpilogueArgmaxS1;
class KArgmaxPlainS1;
class KArgmaxS2;
class KLogitsEpilogueTopk16S1;
class KTopk16S2;
class KApplyPenaltiesSparse;

} // namespace

// ============================================================================
// Utility Kernels
// ============================================================================

void launch_set_int(sycl::queue& q, int* dst, int val) {
    q.single_task<KSetInt>([=]() { *dst = val; });
}

void launch_add_f32(sycl::queue& q, float* dst, const float* src, int64_t n) {
    if (n <= 0) return;
    const size_t wg = 256;
    const size_t gs = ((static_cast<size_t>(n) + wg - 1) / wg) * wg;
    q.parallel_for<KAddF32>(sycl::nd_range<1>(gs, wg), [=](sycl::nd_item<1> it) {
        const int64_t i = static_cast<int64_t>(it.get_global_id(0));
        if (i < n) dst[i] += src[i];
    });
}

void launch_scale_f32(sycl::queue& q, float* y, int64_t n, float scale) {
    if (n <= 0) return;
    const size_t wg = 256;
    const size_t gs = ((static_cast<size_t>(n) + wg - 1) / wg) * wg;
    q.parallel_for<KScaleF32>(sycl::nd_range<1>(gs, wg), [=](sycl::nd_item<1> it) {
        const int64_t i = static_cast<int64_t>(it.get_global_id(0));
        if (i < n) y[i] *= scale;
    });
}

void launch_f32_to_bf16(sycl::queue& q, const float* src, uint16_t* dst, int64_t n) {
    if (n <= 0) return;
    const size_t wg = 256;
    const size_t gs = ((static_cast<size_t>(n) + wg - 1) / wg) * wg;
    q.parallel_for<KF32ToBf16>(sycl::nd_range<1>(gs, wg), [=](sycl::nd_item<1> it) {
        const int64_t i = static_cast<int64_t>(it.get_global_id(0));
        if (i < n) dst[i] = f32_to_bf16_bits_dev(src[i]);
    });
}

void launch_f32_to_f16(sycl::queue& q, const float* src, uint16_t* dst, int64_t n) {
    if (n <= 0) return;
    const size_t wg = 256;
    const size_t gs = ((static_cast<size_t>(n) + wg - 1) / wg) * wg;
    q.parallel_for<KF32ToF16>(sycl::nd_range<1>(gs, wg), [=](sycl::nd_item<1> it) {
        const int64_t i = static_cast<int64_t>(it.get_global_id(0));
        if (i < n) dst[i] = f32_to_fp16_bits_dev(src[i]);
    });
}

void launch_interleave_kv_rows(sycl::queue& q, const float* k, const float* v, float* kv_out, int T, int kv_dim) {
    if (T <= 0 || kv_dim <= 0) return;
    const size_t wg = 256;
    const size_t gx = ((static_cast<size_t>(kv_dim) + wg - 1) / wg) * wg;
    q.parallel_for<KInterleaveKv>(sycl::nd_range<2>({static_cast<size_t>(T), gx}, {1, wg}),
        [=](sycl::nd_item<2> it) {
            const int t = static_cast<int>(it.get_group(0));
            const int c = static_cast<int>(it.get_global_id(1));
            if (c >= kv_dim) return;
            const size_t src_off = static_cast<size_t>(t) * static_cast<size_t>(kv_dim) + c;
            const size_t dst_row = static_cast<size_t>(t) * static_cast<size_t>(2 * kv_dim);
            kv_out[dst_row + c] = k[src_off];
            kv_out[dst_row + kv_dim + c] = v[src_off];
        });
}

void launch_copy_tap_2d(sycl::queue& q, float* taps_dst, int tap_idx, const float* res_src, int T, int H) {
    if (T <= 0 || H <= 0) return;
    const size_t wg = 256;
    const size_t gx = ((static_cast<size_t>(H) + wg - 1) / wg) * wg;
    q.parallel_for<KCopyTap2D>(sycl::nd_range<2>({static_cast<size_t>(T), gx}, {1, wg}),
        [=](sycl::nd_item<2> it) {
            const int t = static_cast<int>(it.get_group(0));
            const int c = static_cast<int>(it.get_global_id(1));
            if (c >= H) return;
            taps_dst[(static_cast<size_t>(t) * 5u + static_cast<size_t>(tap_idx)) * static_cast<size_t>(H) + c] =
                res_src[static_cast<size_t>(t) * static_cast<size_t>(H) + c];
        });
}

// ============================================================================
// RMSNorm, Residual+RMSNorm, Q8_1 Quantize, AttnGate, SwiGLU
// ============================================================================

// The SG32 norm fallback must retain SG32 rounding even if the flattened
// tensor is large enough for the standalone Wave-2 quantizer.
static void launch_quantize_q8_1_sg32(sycl::queue& q, const float* x, Q81BlockRaw* y, size_t n_total) {
    constexpr int kWg = 256;
    const size_t n_wgs = (n_total + kWg - 1) / kWg;
    q.parallel_for<KQuantizeQ81>(sycl::nd_range<1>(n_wgs * kWg, kWg),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
            const size_t i = it.get_global_id(0);
            if ((i & ~size_t{31}) >= n_total) return;
            const float xi = (i < n_total) ? x[i] : 0.0f;
            q81_quant_sg32_write(it.get_sub_group(), xi, i & 31, y + (i >> 5));
        });
}

static void launch_rmsnorm_sg32(sycl::queue& q, const float* x, const float* w, float* y,
                                int T, int n_embd, float eps) {
    constexpr int kWg = 256;
    constexpr int kWarps = kWg / 32;
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> wsum(kWarps, h);
        h.parallel_for<KRmsNorm>(sycl::nd_range<1>(static_cast<size_t>(T) * kWg, kWg),
            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
                auto sg = it.get_sub_group();
                const int row = static_cast<int>(it.get_group(0));
                const int tid = static_cast<int>(it.get_local_id(0));
                const int warp = tid >> 5;
                const int lane = tid & 31;
                const float* xr = x + static_cast<size_t>(row) * n_embd;
                float* yr = y + static_cast<size_t>(row) * n_embd;

                float sum = 0.0f;
                for (int i = tid; i < n_embd; i += kWg) {
                    const float v = xr[i];
                    sum = sycl::fma(v, v, sum);
                }
                sum = sg32_sum(sg, sum);
                if (lane == 0) wsum[warp] = sum;
                it.barrier(sycl::access::fence_space::local_space);
                if (warp == 0) {
                    float tot = (lane < kWarps) ? wsum[lane] : 0.0f;
                    tot = sg32_sum(sg, tot);
                    if (lane == 0) wsum[0] = sycl::rsqrt(tot / static_cast<float>(n_embd) + eps);
                }
                it.barrier(sycl::access::fence_space::local_space);
                const float inv = wsum[0];
                for (int i = tid; i < n_embd; i += kWg) {
                    yr[i] = xr[i] * inv * w[i];
                }
            });
    });
}

void launch_rmsnorm(sycl::queue& q, const float* x, const float* w, float* y, int T, int n_embd, float eps,
                    VerifyWindow verify) {
    launch_rmsnorm_q8_1(q, x, w, y, nullptr, T, n_embd, eps, verify);
}

void launch_rmsnorm_q8_1(sycl::queue& q, const float* x, const float* w, float* y,
                         Q81BlockRaw* y_q8, int T, int n_embd, float eps, VerifyWindow verify) {
    if (T <= 0 || n_embd <= 0) return;
    if (verify.rows == 0 &&
        launch_w2_rmsnorm_q8_1(q, x, w, y, y_q8, T, n_embd, eps)) return;
    // On 6656-wide rows, the second read stops paying for itself above 120 rows.
    constexpr int kMaxSplitRows = 120;
    const bool pack = y_q8 && (n_embd & 31) == 0;
    if (!pack || T <= kMaxSplitRows) {
        launch_rmsnorm_sg32(q, x, w, y, T, n_embd, eps);
        if (pack) launch_quantize_q8_1_sg32(q, y, y_q8, static_cast<size_t>(T) * n_embd);
        return;
    }
    constexpr int kWg = 256;
    constexpr int kWarps = kWg / 32;
    const int n_blks = n_embd >> 5;
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> wsum(kWarps, h);
        h.parallel_for<KRmsNormQ81>(sycl::nd_range<1>(static_cast<size_t>(T) * kWg, kWg),
            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
                auto sg = it.get_sub_group();
                const int row = static_cast<int>(it.get_group(0));
                const int tid = static_cast<int>(it.get_local_id(0));
                const int warp = tid >> 5;
                const int lane = tid & 31;
                const float* xr = x + static_cast<size_t>(row) * n_embd;
                float* yr = y + static_cast<size_t>(row) * n_embd;

                float sum = 0.0f;
                for (int i = tid; i < n_embd; i += kWg) {
                    const float v = xr[i];
                    sum = sycl::fma(v, v, sum);
                }
                sum = sg32_sum(sg, sum);
                if (lane == 0) wsum[warp] = sum;
                it.barrier(sycl::access::fence_space::local_space);
                if (warp == 0) {
                    float tot = (lane < kWarps) ? wsum[lane] : 0.0f;
                    tot = sg32_sum(sg, tot);
                    if (lane == 0) wsum[0] = sycl::rsqrt(tot / static_cast<float>(n_embd) + eps);
                }
                it.barrier(sycl::access::fence_space::local_space);
                const float inv = wsum[0];

                for (int blk = warp; blk < n_blks; blk += kWarps) {
                    const int c = (blk << 5) + lane;
                    const float v = xr[c] * inv * w[c];
                    yr[c] = v;
                    q81_quant_sg32_write(sg, v, lane, y_q8 + static_cast<size_t>(row) * n_blks + blk);
                }
            });
    });
}

static void launch_residual_rmsnorm_sg32(sycl::queue& q, float* res, const float* branch,
                                         const float* post_w, const float* next_w, float* out_norm,
                                         int T, int n_embd, float post_eps, float pre_eps) {
    constexpr int kWg = 256;
    constexpr int kWarps = kWg / 32;
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> wsum(kWarps, h);
        h.parallel_for<KResidualRmsNorm>(sycl::nd_range<1>(static_cast<size_t>(T) * kWg, kWg),
            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
                auto sg = it.get_sub_group();
                const int row = static_cast<int>(it.get_group(0));
                const int tid = static_cast<int>(it.get_local_id(0));
                const int warp = tid >> 5;
                const int lane = tid & 31;
                float* rr = res + static_cast<size_t>(row) * n_embd;
                const float* br = branch + static_cast<size_t>(row) * n_embd;
                float* yr = out_norm + static_cast<size_t>(row) * n_embd;

                float bsum = 0.0f;
                for (int i = tid; i < n_embd; i += kWg) {
                    const float v = br[i];
                    bsum = sycl::fma(v, v, bsum);
                }
                bsum = sg32_sum(sg, bsum);
                if (lane == 0) wsum[warp] = bsum;
                it.barrier(sycl::access::fence_space::local_space);
                if (warp == 0) {
                    float tot = (lane < kWarps) ? wsum[lane] : 0.0f;
                    tot = sg32_sum(sg, tot);
                    if (lane == 0) wsum[0] = sycl::rsqrt(tot / static_cast<float>(n_embd) + post_eps);
                }
                it.barrier(sycl::access::fence_space::local_space);
                const float binv = wsum[0];

                float rsum = 0.0f;
                for (int i = tid; i < n_embd; i += kWg) {
                    const float u = rr[i] + br[i] * binv * post_w[i];
                    rr[i] = u;
                    rsum = sycl::fma(u, u, rsum);
                }
                rsum = sg32_sum(sg, rsum);
                if (lane == 0) wsum[warp] = rsum;
                it.barrier(sycl::access::fence_space::local_space);
                if (warp == 0) {
                    float tot = (lane < kWarps) ? wsum[lane] : 0.0f;
                    tot = sg32_sum(sg, tot);
                    if (lane == 0) wsum[0] = sycl::rsqrt(tot / static_cast<float>(n_embd) + pre_eps);
                }
                it.barrier(sycl::access::fence_space::local_space);
                const float rinv = wsum[0];

                for (int i = tid; i < n_embd; i += kWg) {
                    yr[i] = rr[i] * rinv * next_w[i];
                }
            });
    });
}

void launch_residual_rmsnorm(sycl::queue& q, float* res, const float* branch,
                             const float* post_w, const float* next_w, float* out_norm,
                             int T, int n_embd, float post_eps, float pre_eps,
                             VerifyWindow verify) {
    launch_residual_rmsnorm_q8_1(q, res, branch, post_w, next_w, out_norm, nullptr, T, n_embd, post_eps, pre_eps, verify);
}

// 6656 = 26 columns per lane in the existing 256-work-item reduction.
// Retain both reductions and the residual in FP32. For prefill the next
// projection can consume BF16 directly. Small verification windows keep
// FP32 and quantize all 32-element blocks in parallel.
template <bool Bf16> class KBmgResidual6656;
template <typename Output>
static void launch_bmg_residual_6656(sycl::queue& q, float* res, const float* branch,
                                     const float* post_w, const float* next_w,
                                     Output* dst, int T, float post_eps, float pre_eps) {
    // Keep the two output formats distinct at compile time. The FP32 path
    // preloads the residual and weights before the two workgroup reductions.
    static_assert(std::is_same_v<Output, float> || std::is_same_v<Output, uint16_t>);
    constexpr bool Bf16 = std::is_same_v<Output, uint16_t>;
    constexpr int H = 6656, WG = 256, Count = H / WG;
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> sums(16, h);
        h.parallel_for<KBmgResidual6656<Bf16>>(sycl::nd_range<1>(static_cast<size_t>(T) * WG, WG),
#if GLIMMER_HAVE_GRF_PROP
            sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<256>},
#endif
            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
                const auto sg = it.get_sub_group();
                const int tid = it.get_local_linear_id();
                const int row = it.get_group_linear_id() * H;
                const int lane = tid & 31, warp = tid >> 5;
                auto inv_rms = [&](float sum, float eps, int base) {
                    sum = sg32_sum(sg, sum);
                    if (lane == 0) sums[base + warp] = sum;
                    it.barrier(sycl::access::fence_space::local_space);
                    if (warp == 0) {
                        float total = lane < 8 ? sums[base + lane] : 0.0f;
                        total = sg32_sum(sg, total);
                        if (lane == 0) sums[base] = sycl::rsqrt(total / H + eps);
                    }
                    it.barrier(sycl::access::fence_space::local_space);
                    return float(sums[base]);
                };
                float value[Count];
                float bsum = 0.0f;
#pragma unroll
                for (int j = 0; j < Count; ++j) {
                    value[j] = branch[row + tid + j * WG];
                    bsum = sycl::fma(value[j], value[j], bsum);
                }
                const float binv = inv_rms(bsum, post_eps, 0);
                float rsum = 0.0f;
#pragma unroll
                for (int j = 0; j < Count; ++j) {
                    const int i = tid + j * WG;
                    value[j] = res[row + i] + value[j] * binv * post_w[i];
                    res[row + i] = value[j];
                    rsum = sycl::fma(value[j], value[j], rsum);
                }
                const float rinv = inv_rms(rsum, pre_eps, 8);
#pragma unroll
                for (int j = 0; j < Count; ++j) {
                    const int i = tid + j * WG;
                    if constexpr (Bf16) {
                        dst[row + i] = f32_to_bf16_bits_dev(value[j] * rinv * next_w[i]);
                    } else {
                        dst[row + i] = value[j] * rinv * next_w[i];
                    }
                }
        });
    });
}

// Q4_K reads only qs, d and s from a full 16-row tile. Map consecutive
// subgroups to adjacent rows of the same tile and skip the raw Q8_1 store.
template <bool Swi> class KBmgQ4KPack16;
template <bool Swi>
static void pack_q4k_16(sycl::queue& q, const float* input, const float* up, Q81Tile16* tiles) {
    constexpr int K = Swi ? 19968 : 6656;
    q.parallel_for<KBmgQ4KPack16<Swi>>(sycl::nd_range<1>(16 * K, 128),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
            const int gid = it.get_global_linear_id();
            const int row = (gid >> 5) & 15;
            const int block = gid >> 9;
            const int i = row * K + 32 * block + (gid & 31);
            float v = input[i];
            if constexpr (Swi) v = (v / (1.0f + sycl::exp(-v))) * up[i];
            q81_quant_sg32_write(it.get_sub_group(), v, gid & 31, tiles + block, row);
        });
}

void launch_bmg_q4k_pack16(sycl::queue& q, const float* input, const float* up, Q81Tile16* tiles,
                           VerifyWindow verify) {
    // Full-width SwiGLU qualifies for Wave-2 even at one row. The
    // 6656-wide input to QKVG and Gate/Up uses subgroup rounding.
    if (verify.allow_w2_quant(16 * (up ? 19968 : 6656)) &&
        launch_w2_q4k_pack16(q, input, up, tiles)) return;
    if (up) pack_q4k_16<true>(q, input, up, tiles);
    else pack_q4k_16<false>(q, input, nullptr, tiles);
}

void launch_bmg_residual_f32_16(sycl::queue& q, float* res, const float* branch,
                                const float* post_w, const float* next_w, float* dst,
                                float post_eps, float pre_eps,
                                VerifyWindow verify) {
    if (verify.rows == 0 &&
        launch_w2_residual_rmsnorm_q8_1(q, res, branch, post_w, next_w, dst, nullptr,
                                        16, 6656, post_eps, pre_eps)) return;
    launch_bmg_residual_6656(q, res, branch, post_w, next_w, dst, 16, post_eps, pre_eps);
}

void launch_bmg_residual_bf16_6656(sycl::queue& q, float* res, const float* branch,
                                    const float* post_w, const float* next_w, uint16_t* dst, float* scratch,
                                    int T, float post_eps, float pre_eps) {
    if (launch_w2_residual_rmsnorm_q8_1(q, res, branch, post_w, next_w, scratch, nullptr,
                                         T, 6656, post_eps, pre_eps)) {
        launch_f32_to_bf16(q, scratch, dst, static_cast<int64_t>(T) * 6656);
        return;
    }
    launch_bmg_residual_6656(q, res, branch, post_w, next_w, dst, T, post_eps, pre_eps);
}

void launch_residual_rmsnorm_q8_1(sycl::queue& q, float* res, const float* branch,
                                  const float* post_w, const float* next_w, float* out_norm,
                                  Q81BlockRaw* out_q8, int T, int n_embd, float post_eps, float pre_eps,
                                  VerifyWindow verify) {
    if (T <= 0 || n_embd <= 0) return;
    if (verify.rows == 0 &&
        launch_w2_residual_rmsnorm_q8_1(q, res, branch, post_w, next_w, out_norm, out_q8, T, n_embd, post_eps, pre_eps)) return;
    if (out_q8 && n_embd == 6656 && T <= 64 && sycl_rt::device_info(sycl_rt::current_device()).is_bmg) {
        launch_bmg_residual_6656(q, res, branch, post_w, next_w, out_norm, T, post_eps, pre_eps);
        launch_quantize_q8_1_sg32(q, out_norm, out_q8, T * n_embd);
        return;
    }
    // The residual path reaches the same crossover earlier than input RMSNorm.
    constexpr int kMaxSplitRows = 109;
    const bool pack = out_q8 && (n_embd & 31) == 0;
    if (!pack || T <= kMaxSplitRows) {
        launch_residual_rmsnorm_sg32(q, res, branch, post_w, next_w, out_norm,
                                      T, n_embd, post_eps, pre_eps);
        if (pack) launch_quantize_q8_1_sg32(q, out_norm, out_q8, static_cast<size_t>(T) * n_embd);
        return;
    }
    constexpr int kWg = 256;
    constexpr int kWarps = kWg / 32;
    const int n_blks = n_embd >> 5;
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> wsum(kWarps, h);
        h.parallel_for<KResidualRmsNormQ81>(sycl::nd_range<1>(static_cast<size_t>(T) * kWg, kWg),
            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
                auto sg = it.get_sub_group();
                const int row = static_cast<int>(it.get_group(0));
                const int tid = static_cast<int>(it.get_local_id(0));
                const int warp = tid >> 5;
                const int lane = tid & 31;
                float* rr = res + static_cast<size_t>(row) * n_embd;
                const float* br = branch + static_cast<size_t>(row) * n_embd;
                float* yr = out_norm + static_cast<size_t>(row) * n_embd;

                float bsum = 0.0f;
                for (int i = tid; i < n_embd; i += kWg) {
                    const float v = br[i];
                    bsum = sycl::fma(v, v, bsum);
                }
                bsum = sg32_sum(sg, bsum);
                if (lane == 0) wsum[warp] = bsum;
                it.barrier(sycl::access::fence_space::local_space);
                if (warp == 0) {
                    float tot = (lane < kWarps) ? wsum[lane] : 0.0f;
                    tot = sg32_sum(sg, tot);
                    if (lane == 0) wsum[0] = sycl::rsqrt(tot / static_cast<float>(n_embd) + post_eps);
                }
                it.barrier(sycl::access::fence_space::local_space);
                const float binv = wsum[0];

                float rsum = 0.0f;
                for (int i = tid; i < n_embd; i += kWg) {
                    const float u = rr[i] + br[i] * binv * post_w[i];
                    rr[i] = u;
                    rsum = sycl::fma(u, u, rsum);
                }
                rsum = sg32_sum(sg, rsum);
                if (lane == 0) wsum[warp] = rsum;
                it.barrier(sycl::access::fence_space::local_space);
                if (warp == 0) {
                    float tot = (lane < kWarps) ? wsum[lane] : 0.0f;
                    tot = sg32_sum(sg, tot);
                    if (lane == 0) wsum[0] = sycl::rsqrt(tot / static_cast<float>(n_embd) + pre_eps);
                }
                it.barrier(sycl::access::fence_space::local_space);
                const float rinv = wsum[0];

                for (int blk = warp; blk < n_blks; blk += kWarps) {
                    const int c = (blk << 5) + lane;
                    const float v = rr[c] * rinv * next_w[c];
                    yr[c] = v;
                    q81_quant_sg32_write(sg, v, lane, out_q8 + static_cast<size_t>(row) * n_blks + blk);
                }
            });
    });
}

void launch_quantize_q8_1(sycl::queue& q, const float* x, Q81BlockRaw* y, int n_total, VerifyWindow verify) {
    if (n_total <= 0) return;
    if (verify.allow_w2_quant(n_total) &&
        launch_w2_quantize_q8_1(q, x, y, n_total)) return;
    launch_quantize_q8_1_sg32(q, x, y, n_total);
}

void launch_attn_gate(sycl::queue& q, float* attn_out, const float* gate, int n_total) {
    if (n_total <= 0) return;
    constexpr size_t kWg = 256;
    const size_t gs = ((static_cast<size_t>(n_total) + kWg - 1) / kWg) * kWg;
    q.parallel_for<KAttnGate>(sycl::nd_range<1>(gs, kWg), [=](sycl::nd_item<1> it) {
        const int i = static_cast<int>(it.get_global_id(0));
        if (i < n_total) {
            const float g = gate[i];
            attn_out[i] *= 1.0f / (1.0f + sycl::exp(-g));
        }
    });
}

void launch_attn_gate_quant_q8_1(sycl::queue& q, const float* attn_out, const float* gate,
                                 Q81BlockRaw* y_q8, int n_total, VerifyWindow verify) {
    if (n_total <= 0) return;
    if (verify.allow_w2_quant(n_total) &&
        launch_w2_attn_gate_quant_q8_1(q, attn_out, gate, y_q8, n_total)) return;
    constexpr int kWg = 256;
    const size_t n_wgs = (static_cast<size_t>(n_total) + kWg - 1) / kWg;
    q.parallel_for<KAttnGateQuantQ81>(sycl::nd_range<1>(n_wgs * kWg, kWg),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
            const int i = static_cast<int>(it.get_global_id(0));
            if ((i & ~31) >= n_total) return;
            float v = 0.0f;
            if (i < n_total) {
                const float g = gate[i];
                v = attn_out[i] * (1.0f / (1.0f + sycl::exp(-g)));
            }
            q81_quant_sg32_write(it.get_sub_group(), v, i & 31, y_q8 + (i >> 5));
        });
}

class KSwigluBf16;
void launch_swiglu_bf16(sycl::queue& q, const float* gate, const float* up, uint16_t* dst, int n_total) {
    if (n_total <= 0) return;
    constexpr size_t wg = 256;
    const size_t gs = ((static_cast<size_t>(n_total) + wg - 1) / wg) * wg;
    q.parallel_for<KSwigluBf16>(sycl::nd_range<1>(gs, wg), [=](sycl::nd_item<1> it) {
        const int i = static_cast<int>(it.get_global_linear_id());
        if (i < n_total) {
            const float g = gate[i];
            dst[i] = f32_to_bf16_bits_dev((g / (1.0f + sycl::exp(-g))) * up[i]);
        }
    });
}

void launch_swiglu_inplace(sycl::queue& q, float* gate_io, const float* up, int n_total) {
    if (n_total <= 0) return;
    constexpr size_t kWg = 256;
    const size_t gs = ((static_cast<size_t>(n_total) + kWg - 1) / kWg) * kWg;
    q.parallel_for<KSwigluInplace>(sycl::nd_range<1>(gs, kWg), [=](sycl::nd_item<1> it) {
        const int i = static_cast<int>(it.get_global_id(0));
        if (i < n_total) {
            const float g = gate_io[i];
            gate_io[i] = (g / (1.0f + sycl::exp(-g))) * up[i];
        }
    });
}

void launch_swiglu_quant_q8_1(sycl::queue& q, float* gate_io, const float* up,
                              Q81BlockRaw* y_q8, int n_total, bool write_f32, VerifyWindow verify) {
    if (n_total <= 0) return;
    if (verify.allow_w2_quant(n_total) &&
        launch_w2_swiglu_quant_q8_1(q, gate_io, up, y_q8, n_total, write_f32)) return;
    constexpr int kWg = 256;
    const size_t n_wgs = (static_cast<size_t>(n_total) + kWg - 1) / kWg;
    q.parallel_for<KSwigluQuantQ81>(sycl::nd_range<1>(n_wgs * kWg, kWg),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
            const int i = static_cast<int>(it.get_global_id(0));
            if ((i & ~31) >= n_total) return;
            float v = 0.0f;
            if (i < n_total) {
                const float g = gate_io[i];
                v = (g / (1.0f + sycl::exp(-g))) * up[i];
                if (write_f32) gate_io[i] = v;
            }
            q81_quant_sg32_write(it.get_sub_group(), v, i & 31, y_q8 + (i >> 5));
        });
}

// ============================================================================
// QK-Norm + RoPE + KV Cache Writers (All 6 KV Formats, Solo & Paged)
// ============================================================================

namespace {

template <KvCacheFmt FMT, bool STACKED, bool PAGED>
void launch_qk_norm_rope_kv_impl(sycl::queue& q,
                                 float* q_buf, const float* k_buf, const float* v_buf,
                                 const float* q_norm, const float* k_norm,
                                 void* cache_k, void* cache_v,
                                 const int* d_pos, const int32_t* d_slot_ids, const int32_t* d_slot_pos,
                                 const int32_t* d_page_tables, int max_pages_per_slot, int page_size,
                                 int T, int n_head, int n_kv, int head_dim,
                                 float eps, float rope_base, bool use_rope, int kv_cap,
                                 bool interleaved_rope) {
    const int n_blocks_h = (q_buf != nullptr ? n_head : 0) + n_kv;
    const size_t wg = static_cast<size_t>(head_dim >> 1); // 64 threads = 2 x SG32
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> warp_sq(2, h);
        sycl::local_accessor<float, 1> s_kbuf(128, h);
        sycl::local_accessor<float, 1> s_vbuf(128, h);
        h.parallel_for<KQkNormRopeKv<FMT, STACKED, PAGED>>(
            sycl::nd_range<2>({static_cast<size_t>(T), static_cast<size_t>(n_blocks_h) * wg}, {1, wg}),
            [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(32)]] {
                auto sg = it.get_sub_group();
                const int row = static_cast<int>(it.get_group(0));
                const int h_idx = static_cast<int>(it.get_group(1));
                const int tid = static_cast<int>(it.get_local_id(1));
                const int lane = tid & 31;
                const int warp = tid >> 5;

                int abs_pos = 0;
                int slot_id = 0;
                if constexpr (PAGED) {
                    slot_id = d_slot_ids[row];
                    abs_pos = d_slot_pos[row];
                    if (slot_id < 0 || abs_pos < 0) return;
                } else {
                    abs_pos = (*d_pos) + row;
                }

                const bool is_q = (q_buf != nullptr && h_idx < n_head);
                const int kv_h = (q_buf != nullptr) ? (h_idx - n_head) : h_idx;
                const int kv_dim = n_kv * head_dim;
                const int half_d = head_dim >> 1;
                const int i0 = interleaved_rope ? (2 * tid) : tid;
                const int i1 = interleaved_rope ? (2 * tid + 1) : (tid + half_d);

                float x0, x1;
                if (is_q) {
                    float* qr = q_buf + (static_cast<size_t>(row) * n_head + h_idx) * head_dim;
                    x0 = qr[i0];
                    x1 = qr[i1];
                } else {
                    const float* kr = STACKED
                        ? (k_buf + static_cast<size_t>(row) * (2u * kv_dim) + static_cast<size_t>(kv_h) * head_dim)
                        : (k_buf + (static_cast<size_t>(row) * n_kv + kv_h) * head_dim);
                    x0 = kr[i0];
                    x1 = kr[i1];
                }

                float sq = sg32_sum(sg, x0 * x0 + x1 * x1);
                if (lane == 0) warp_sq[warp] = sq;
                it.barrier(sycl::access::fence_space::local_space);
                if (tid == 0) warp_sq[0] = sycl::rsqrt((warp_sq[0] + warp_sq[1]) / static_cast<float>(head_dim) + eps);
                it.barrier(sycl::access::fence_space::local_space);
                const float inv = warp_sq[0];

                const float* nw = is_q ? q_norm : k_norm;
                x0 = x0 * inv * nw[i0];
                x1 = x1 * inv * nw[i1];

                if (use_rope) {
                    const float freq = rope_inv_freq(tid, head_dim, rope_base);
                    float sn = 0.0f, cs = 1.0f;
                    rope_sincos(abs_pos, freq, sn, cs);
                    const float rx0 = x0 * cs - x1 * sn;
                    const float rx1 = x0 * sn + x1 * cs;
                    x0 = rx0;
                    x1 = rx1;
                }

                if (is_q) {
                    float* qr = q_buf + (static_cast<size_t>(row) * n_head + h_idx) * head_dim;
                    qr[i0] = x0;
                    qr[i1] = x1;
                } else {
                    const float* vr = STACKED
                        ? (k_buf + static_cast<size_t>(row) * (2u * kv_dim) + static_cast<size_t>(kv_dim) + static_cast<size_t>(kv_h) * head_dim)
                        : (v_buf + (static_cast<size_t>(row) * n_kv + kv_h) * head_dim);
                    s_kbuf[i0] = x0;
                    s_kbuf[i1] = x1;
                    s_vbuf[i0] = vr[i0];
                    s_vbuf[i1] = vr[i1];
                    it.barrier(sycl::access::fence_space::local_space);

                    size_t phys_tok = 0;
                    if constexpr (PAGED) {
                        if (kv_cap > 0) {
                            const int ring_slot = sw_slot_fast(abs_pos, kv_cap, sw_pow2_mask(kv_cap));
                            phys_tok = static_cast<size_t>(slot_id) * static_cast<size_t>(kv_cap) + static_cast<size_t>(ring_slot);
                        } else {
                            const int pg_idx = abs_pos / page_size;
                            const int pg_off = abs_pos % page_size;
                            const int32_t phys_pg = d_page_tables[static_cast<size_t>(slot_id) * max_pages_per_slot + pg_idx];
                            if (phys_pg < 0) return;
                            phys_tok = static_cast<size_t>(phys_pg) * static_cast<size_t>(page_size) + static_cast<size_t>(pg_off);
                        }
                    } else {
                        phys_tok = static_cast<size_t>(sw_slot_fast(abs_pos, kv_cap, sw_pow2_mask(kv_cap)));
                    }

                    kv_store_from_slm<FMT>(it, sg,
                                           s_kbuf.template get_multi_ptr<sycl::access::decorated::no>().get(),
                                           s_vbuf.template get_multi_ptr<sycl::access::decorated::no>().get(),
                                           cache_k, cache_v, phys_tok, kv_h, n_kv, head_dim);
                }
            });
    });
}

} // namespace

void launch_qk_norm_rope_kv(sycl::queue& q, KvCacheFmt fmt,
                            float* q_buf, const float* k_buf, const float* v_buf, bool kv_stacked,
                            const float* q_norm, const float* k_norm,
                            void* cache_k, void* cache_v,
                            const int* d_pos, int T, int n_head, int n_kv, int head_dim,
                            float eps, float rope_base, bool use_rope, int kv_cap,
                            bool interleaved_rope) {
    if (T <= 0) return;
    auto dispatch = [&](auto stacked_tag) {
        constexpr bool S = decltype(stacked_tag)::value;
        switch (fmt) {
            case KvCacheFmt::Q8_0:
                launch_qk_norm_rope_kv_impl<KvCacheFmt::Q8_0, S, false>(
                    q, q_buf, k_buf, v_buf, q_norm, k_norm, cache_k, cache_v,
                    d_pos, nullptr, nullptr, nullptr, 0, 64, T, n_head, n_kv, head_dim,
                    eps, rope_base, use_rope, kv_cap, interleaved_rope);
                break;
            case KvCacheFmt::Q5_0:
                launch_qk_norm_rope_kv_impl<KvCacheFmt::Q5_0, S, false>(
                    q, q_buf, k_buf, v_buf, q_norm, k_norm, cache_k, cache_v,
                    d_pos, nullptr, nullptr, nullptr, 0, 64, T, n_head, n_kv, head_dim,
                    eps, rope_base, use_rope, kv_cap, interleaved_rope);
                break;
            case KvCacheFmt::Q4_0:
                launch_qk_norm_rope_kv_impl<KvCacheFmt::Q4_0, S, false>(
                    q, q_buf, k_buf, v_buf, q_norm, k_norm, cache_k, cache_v,
                    d_pos, nullptr, nullptr, nullptr, 0, 64, T, n_head, n_kv, head_dim,
                    eps, rope_base, use_rope, kv_cap, interleaved_rope);
                break;
            case KvCacheFmt::Q4_1:
                launch_qk_norm_rope_kv_impl<KvCacheFmt::Q4_1, S, false>(
                    q, q_buf, k_buf, v_buf, q_norm, k_norm, cache_k, cache_v,
                    d_pos, nullptr, nullptr, nullptr, 0, 64, T, n_head, n_kv, head_dim,
                    eps, rope_base, use_rope, kv_cap, interleaved_rope);
                break;
            case KvCacheFmt::NvFp4:
                launch_qk_norm_rope_kv_impl<KvCacheFmt::NvFp4, S, false>(
                    q, q_buf, k_buf, v_buf, q_norm, k_norm, cache_k, cache_v,
                    d_pos, nullptr, nullptr, nullptr, 0, 64, T, n_head, n_kv, head_dim,
                    eps, rope_base, use_rope, kv_cap, interleaved_rope);
                break;
            case KvCacheFmt::Fp16:
            default:
                launch_qk_norm_rope_kv_impl<KvCacheFmt::Fp16, S, false>(
                    q, q_buf, k_buf, v_buf, q_norm, k_norm, cache_k, cache_v,
                    d_pos, nullptr, nullptr, nullptr, 0, 64, T, n_head, n_kv, head_dim,
                    eps, rope_base, use_rope, kv_cap, interleaved_rope);
                break;
        }
    };
    if (kv_stacked) dispatch(std::true_type{});
    else dispatch(std::false_type{});
}

void launch_qk_norm_rope_only(sycl::queue& q, float* q_buf, float* k_buf, bool kv_stacked,
                              const float* q_norm, const float* k_norm,
                              const int* d_pos, int T, int n_head, int n_kv, int head_dim,
                              float eps, float rope_base, bool use_rope, bool interleaved_rope) {
    if (T <= 0) return;
    auto run_t = [&](auto stacked_tag) {
        constexpr bool STACKED = decltype(stacked_tag)::value;
        const int n_blocks_h = (q_buf != nullptr ? n_head : 0) + n_kv;
        const size_t wg = static_cast<size_t>(head_dim >> 1);
        q.submit([&](sycl::handler& h) {
            sycl::local_accessor<float, 1> warp_sq(2, h);
            h.parallel_for<KQkNormRopeOnly<STACKED>>(
                sycl::nd_range<2>({static_cast<size_t>(T), static_cast<size_t>(n_blocks_h) * wg}, {1, wg}),
                [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(32)]] {
                    auto sg = it.get_sub_group();
                    const int row = static_cast<int>(it.get_group(0));
                    const int h_idx = static_cast<int>(it.get_group(1));
                    const int tid = static_cast<int>(it.get_local_id(1));
                    const int lane = tid & 31;
                    const int warp = tid >> 5;
                    const int abs_pos = (*d_pos) + row;
                    const bool is_q = (q_buf != nullptr && h_idx < n_head);
                    const int kv_h = (q_buf != nullptr) ? (h_idx - n_head) : h_idx;
                    const int kv_dim = n_kv * head_dim;
                    const int half_d = head_dim >> 1;
                    const int i0 = interleaved_rope ? (2 * tid) : tid;
                    const int i1 = interleaved_rope ? (2 * tid + 1) : (tid + half_d);

                    float* ptr = is_q
                        ? (q_buf + (static_cast<size_t>(row) * n_head + h_idx) * head_dim)
                        : (STACKED
                            ? (k_buf + static_cast<size_t>(row) * (2u * kv_dim) + static_cast<size_t>(kv_h) * head_dim)
                            : (k_buf + (static_cast<size_t>(row) * n_kv + kv_h) * head_dim));
                    float x0 = ptr[i0], x1 = ptr[i1];
                    float sq = sg32_sum(sg, x0 * x0 + x1 * x1);
                    if (lane == 0) warp_sq[warp] = sq;
                    it.barrier(sycl::access::fence_space::local_space);
                    if (tid == 0) warp_sq[0] = sycl::rsqrt((warp_sq[0] + warp_sq[1]) / static_cast<float>(head_dim) + eps);
                    it.barrier(sycl::access::fence_space::local_space);
                    const float inv = warp_sq[0];
                    const float* nw = is_q ? q_norm : k_norm;
                    x0 = x0 * inv * nw[i0];
                    x1 = x1 * inv * nw[i1];
                    if (use_rope) {
                        const float freq = rope_inv_freq(tid, head_dim, rope_base);
                        float sn = 0.0f, cs = 1.0f;
                        rope_sincos(abs_pos, freq, sn, cs);
                        const float rx0 = x0 * cs - x1 * sn;
                        const float rx1 = x0 * sn + x1 * cs;
                        x0 = rx0; x1 = rx1;
                    }
                    ptr[i0] = x0;
                    ptr[i1] = x1;
                });
        });
    };
    if (kv_stacked) run_t(std::true_type{});
    else run_t(std::false_type{});
}

void launch_qk_norm_rope_kv_paged(sycl::queue& q, KvCacheFmt fmt,
                                  float* q_buf, const float* kv_stacked_buf,
                                  const float* q_norm, const float* k_norm,
                                  void* cache_k, void* cache_v,
                                  const int32_t* d_slot_ids, const int32_t* d_slot_pos,
                                  const int32_t* d_page_tables, int max_pages_per_slot, int page_size,
                                  int B, int n_head, int n_kv, int head_dim,
                                  float eps, float rope_base, bool use_rope, int swa_cap) {
    if (B <= 0) return;
    switch (fmt) {
        case KvCacheFmt::Q8_0:
            launch_qk_norm_rope_kv_impl<KvCacheFmt::Q8_0, true, true>(
                q, q_buf, kv_stacked_buf, nullptr, q_norm, k_norm, cache_k, cache_v,
                nullptr, d_slot_ids, d_slot_pos, d_page_tables, max_pages_per_slot, page_size,
                B, n_head, n_kv, head_dim, eps, rope_base, use_rope, swa_cap, true);
            break;
        case KvCacheFmt::Q5_0:
            launch_qk_norm_rope_kv_impl<KvCacheFmt::Q5_0, true, true>(
                q, q_buf, kv_stacked_buf, nullptr, q_norm, k_norm, cache_k, cache_v,
                nullptr, d_slot_ids, d_slot_pos, d_page_tables, max_pages_per_slot, page_size,
                B, n_head, n_kv, head_dim, eps, rope_base, use_rope, swa_cap, true);
            break;
        case KvCacheFmt::Q4_0:
            launch_qk_norm_rope_kv_impl<KvCacheFmt::Q4_0, true, true>(
                q, q_buf, kv_stacked_buf, nullptr, q_norm, k_norm, cache_k, cache_v,
                nullptr, d_slot_ids, d_slot_pos, d_page_tables, max_pages_per_slot, page_size,
                B, n_head, n_kv, head_dim, eps, rope_base, use_rope, swa_cap, true);
            break;
        case KvCacheFmt::Q4_1:
            launch_qk_norm_rope_kv_impl<KvCacheFmt::Q4_1, true, true>(
                q, q_buf, kv_stacked_buf, nullptr, q_norm, k_norm, cache_k, cache_v,
                nullptr, d_slot_ids, d_slot_pos, d_page_tables, max_pages_per_slot, page_size,
                B, n_head, n_kv, head_dim, eps, rope_base, use_rope, swa_cap, true);
            break;
        case KvCacheFmt::NvFp4:
            launch_qk_norm_rope_kv_impl<KvCacheFmt::NvFp4, true, true>(
                q, q_buf, kv_stacked_buf, nullptr, q_norm, k_norm, cache_k, cache_v,
                nullptr, d_slot_ids, d_slot_pos, d_page_tables, max_pages_per_slot, page_size,
                B, n_head, n_kv, head_dim, eps, rope_base, use_rope, swa_cap, true);
            break;
        case KvCacheFmt::Fp16:
        default:
            launch_qk_norm_rope_kv_impl<KvCacheFmt::Fp16, true, true>(
                q, q_buf, kv_stacked_buf, nullptr, q_norm, k_norm, cache_k, cache_v,
                nullptr, d_slot_ids, d_slot_pos, d_page_tables, max_pages_per_slot, page_size,
                B, n_head, n_kv, head_dim, eps, rope_base, use_rope, swa_cap, true);
            break;
    }
}

// ============================================================================
// Attention Suite: Split-KV GQA-16, Flash Prefill GQA-16, DFlash GQA-4, Paged C1..C64
// ============================================================================

namespace {

// One subgroup writes a block of 32 activations. All its lanes see the
// same split weights. Keep both reductions in increasing split order.
template <int Splits> class KAttnTile16;
template <int Splits>
void launch_bmg_reduce_tile16(sycl::queue& q, const float* part_o, const float* part_m, const float* part_l,
                              const float* gate, Q81Tile16* out) {
    static_assert(Splits == 2 || Splits == 8);
    q.parallel_for<KAttnTile16<Splits>>(sycl::nd_range<1>(16 * 4096, 128),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
            const int i = it.get_global_linear_id();
            const int row = i >> 12;
            const int block = (i >> 5) & 127;
            const int d = (block & 3) * 32 + (i & 31);
            const int rh = row * 32 + (block >> 2);
            const int base = rh * Splits;
            float m[Splits], l[Splits];
            float peak = -INFINITY;
#pragma unroll
            for (int s = 0; s < Splits; ++s) {
                m[s] = part_m[base + s];
                l[s] = part_l[base + s];
                if (m[s] > -INFINITY && !sycl::isnan(m[s]) && l[s] > 0.0f)
                    peak = sycl::fmax(peak, m[s]);
            }
            float sum = 0.0f, v = 0.0f;
#pragma unroll
            for (int s = 0; s < Splits; ++s) {
                const float w = (peak > -INFINITY && m[s] > -INFINITY && !sycl::isnan(m[s]) && l[s] > 0.0f)
                    ? sycl::exp(m[s] - peak) : 0.0f;
                sum = sycl::fma(l[s], w, sum);
                if (w != 0.0f) v = sycl::fma(part_o[(base + s) * 128 + d], w, v);
            }
            const float inv_sum = sum > 0.0f ? 1.0f / sum : 0.0f;
            const float y = v * inv_sum * (1.0f / (1.0f + sycl::exp(-gate[rh * 128 + d])));
            q81_quant_sg32_write(it.get_sub_group(), y, i & 31, out + block, row);
        });
}

void launch_gqa_split_reduce_impl(sycl::queue& q,
                                  const float* part_o, const float* part_m, const float* part_l,
                                  float* out, int T, int n_head, int head_dim, int num_splits,
                                  const float* fused_attn_gate = nullptr,
                                  Q81BlockRaw* fused_out_q8_1 = nullptr) {
    constexpr int kWg = 128;
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> sm(64, h);
        sycl::local_accessor<float, 1> sl(64, h);
        sycl::local_accessor<float, 1> sw(64, h);
        sycl::local_accessor<float, 1> s_inv(1, h);
        h.parallel_for<KGqaSplitReduce>(
            sycl::nd_range<2>({static_cast<size_t>(T), static_cast<size_t>(n_head) * kWg}, {1, kWg}),
            [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(32)]] {
                const int row = static_cast<int>(it.get_group(0));
                const int h_idx = static_cast<int>(it.get_group(1));
                const int d = static_cast<int>(it.get_local_id(1));
                const int n_sp = sycl::min(num_splits, 64);
                const size_t rh = static_cast<size_t>(row) * static_cast<size_t>(n_head) + h_idx;
                const size_t base = rh * static_cast<size_t>(num_splits);
                if (d < n_sp) {
                    sm[d] = part_m[base + d];
                    sl[d] = part_l[base + d];
                }
                it.barrier(sycl::access::fence_space::local_space);
                if (d == 0) {
                    float mx = -INFINITY;
                    for (int s = 0; s < n_sp; ++s) {
                        if (sm[s] > -INFINITY && !sycl::isnan(sm[s]) && sl[s] > 0.0f) {
                            mx = sycl::fmax(mx, sm[s]);
                        }
                    }
                    float denom = 0.0f;
                    for (int s = 0; s < n_sp; ++s) {
                        const float ws = (mx > -INFINITY && sm[s] > -INFINITY && !sycl::isnan(sm[s]) && sl[s] > 0.0f)
                            ? sycl::exp(sm[s] - mx) : 0.0f;
                        sw[s] = ws;
                        denom = sycl::fma(sl[s], ws, denom);
                    }
                    s_inv[0] = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
                }
                it.barrier(sycl::access::fence_space::local_space);
                float v = 0.0f;
                for (int s = 0; s < n_sp; ++s) {
                    const float ws = sw[s];
                    if (ws != 0.0f) v = sycl::fma(part_o[(base + s) * head_dim + d], ws, v);
                }
                float y = v * s_inv[0];
                if (fused_attn_gate != nullptr) {
                    const float g = fused_attn_gate[rh * head_dim + d];
                    y *= 1.0f / (1.0f + sycl::exp(-g));
                }
                if (fused_out_q8_1 != nullptr) {
                    q81_quant_sg32_write(it.get_sub_group(), y, d & 31,
                                         fused_out_q8_1 + rh * static_cast<size_t>(head_dim >> 5) + static_cast<size_t>(d >> 5));
                } else {
                    out[rh * head_dim + d] = y;
                }
            });
    });
}

// Lane i owns the two float4s combined by XOR 16 in the SIMD32 reduction.
// Neighboring query heads in the same GQA group can share their K/V loads.
// Draft rows all attend to the same end position and use the draft's exp.
template <int Heads, SplitInput Input, bool Batch = false>
void launch_bmg_split_fp16(sycl::queue& q, const float* q_buf, const void* cache_k, const void* cache_v,
                           float* part_o, float* part_m, float* part_l, const int* d_pos,
                           int T, int n_head, int n_kv, int sw_win, int kv_cap, float scale, int splits, int first = 0, int length = 0) {
    constexpr bool Expanded = Input == SplitInput::Expanded;
    constexpr bool Draft8 = Input == SplitInput::Draft8;
    constexpr bool Draft = Draft8 || Input == SplitInput::Draft;
    const size_t groups = static_cast<size_t>(T) * n_head / Heads * splits;
    // With one head per subgroup, keep four neighboring heads together
    // and schedule all rows of a split while its KV span is hot.
    constexpr bool grouped = !Draft && Heads == 1;
    constexpr int subgroups = grouped ? 4 : (Expanded ? 8 : 1);
    static_assert(!Batch || grouped);
    constexpr int unroll = Batch ? 8 : 4;
#if GLIMMER_HAVE_GRF_PROP
    auto props = [] {
        namespace xp = sycl::ext::oneapi::experimental;
        if constexpr (Batch || Heads > 1)
            return xp::properties{sycl::ext::intel::experimental::grf_size<256>};
        else
            return xp::properties{};
    }();
#endif
    q.parallel_for<KGqaBmgSplitFp16<Heads, Input, Batch>>(sycl::nd_range<1>(groups * 16, subgroups * 16),
#if GLIMMER_HAVE_GRF_PROP
        props,
#endif
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            const auto sg = it.get_sub_group();
            const int lane = sg.get_local_linear_id();
            const int group = static_cast<int>(it.get_group_linear_id());
            const int gid = (group * subgroups + static_cast<int>(sg.get_group_linear_id())) * Heads;
            const int h = gid % n_head;
            const int split = grouped ? gid / (n_head * T) : (gid / n_head) % splits;
            const int row = grouped ? (gid / n_head) % T : gid / (n_head * splits);
            const size_t rh = static_cast<size_t>(row) * n_head + h;
            const int end = *d_pos + (Draft ? 0 : row + 1);
            const int start = sw_win > 0 ? sycl::max(0, end - sw_win) : 0;
            const int stride = (end - start + splits - 1) / splits;
            const int begin = start + split * stride;
            int remaining = sycl::min(end - begin, stride);
            if (remaining <= 0) {
                if (lane == 0) {
                    for (int a = 0; a < Heads; ++a) {
                        part_m[(rh + a) * splits + split] = -INFINITY;
                        part_l[(rh + a) * splits + split] = 0.0f;
                    }
                }
                return;
            }

            // Expanded rows lie next to one another within each KV head.
            using Vec = std::conditional_t<Expanded, sycl::float4, sycl::vec<sycl::half, 4>>;
            const int offset = (h / (Draft ? 4 : 16)) * (Expanded ? length : 1) * 32 + lane;
            const auto* k = static_cast<const Vec*>(cache_k) + offset;
            const auto* v = static_cast<const Vec*>(cache_v) + offset;
            const auto* query = reinterpret_cast<const sycl::float4*>(q_buf) + rh * 32 + lane;
            sycl::float4 qv[Heads][2], acc[Heads][2];
            float m[Heads], l[Heads];
#pragma unroll
            for (int a = 0; a < Heads; ++a) {
                qv[a][0] = query[a * 32] * scale;
                qv[a][1] = query[a * 32 + 16] * scale;
                acc[a][0] = acc[a][1] = sycl::float4(0.0f);
                m[a] = -INFINITY;
                l[a] = 0.0f;
            }

            auto step = [&](int slot, auto size) {
                constexpr int N = decltype(size)::value;
                Vec keys[N][2], values[N][2];
                float score[N][Heads];
#pragma unroll
                for (int i = 0; i < N; ++i) {
#pragma unroll
                    for (int j = 0; j < 2; ++j) {
                        const size_t pitch = Expanded ? 1 : (Draft8 ? 8 : n_kv);
                        const size_t index = static_cast<size_t>(slot + i) * pitch * 32 + j * 16;
                        keys[i][j] = k[index];
                        if constexpr (!Expanded) values[i][j] = v[index];
                    }
                    if constexpr (Expanded) {
                        // V is stored as groups of 16 components for a subgroup load.
                        namespace xp = sycl::ext::oneapi::experimental;
                        constexpr auto props = xp::properties{
                            xp::data_placement_striped, xp::contiguous_memory, xp::full_group};
                        const auto* p = static_cast<const float*>(cache_v) +
                                        ((h / 16) * length + slot + i) * 128;
                        sycl::float8 data;
                        xp::group_load(sg, sycl::address_space_cast<sycl::access::address_space::global_space,
                                                                    sycl::access::decorated::yes>(p), data, props);
                        values[i][0] = data.lo();
                        values[i][1] = data.hi();
                    }
                }
#pragma unroll
                for (int i = 0; i < N; ++i) {
#pragma unroll
                    for (int a = 0; a < Heads; ++a) {
                        float dot[2];
#pragma unroll
                        for (int j = 0; j < 2; ++j) {
                            const auto x = qv[a][j];
                            const auto y = keys[i][j].template convert<float>();
                            dot[j] = sycl::fma(x.x(), y.x(), sycl::fma(x.y(), y.y(), sycl::fma(x.z(), y.z(), x.w() * y.w())));
                        }
                        score[i][a] = dot[0] + dot[1];
                    }
                }
                if constexpr (N >= 4 && (Draft8 || (!Draft && (Batch || Heads == 2)))) {
                    // Fold four consecutive scores onto different lanes. For XOR
                    // distances 8 and 4, each lane retains one sum for each pair.
                    // XOR 2 and 1 then finish the same four-level reduction as
                    // before. The two high bits of the lane ID identify the score.
                    static_assert(N % 4 == 0);
                    constexpr int kept = N / 4;
#pragma unroll
                    for (int stage = 0; stage < 4; ++stage) {
                        const int d = 8 >> stage;
                        if (stage < 2) {
#pragma unroll
                            for (int i = 0; i < (N >> (stage + 1)); ++i) {
#pragma unroll
                                for (int a = 0; a < Heads; ++a) {
                                    const float x = score[2 * i][a], y = score[2 * i + 1][a];
                                    const bool odd = (lane & d) != 0;
                                    score[i][a] = (odd ? y : x) +
                                        sycl::permute_group_by_xor(sg, odd ? x : y, static_cast<uint32_t>(d));
                                }
                            }
                        } else {
#pragma unroll
                            for (int i = 0; i < kept; ++i)
#pragma unroll
                                for (int a = 0; a < Heads; ++a)
                                    score[i][a] += sycl::permute_group_by_xor(sg, score[i][a], static_cast<uint32_t>(d));
                        }
                    }
                    auto source_lane = [](int i) { return ((i & 1) << 3) | ((i & 2) << 1); };

                    // A stable running maximum makes every prior scale exactly
                    // one. Distribute the exp work, then consume the weights
                    // in the original position order with the original exp function.
                    bool stable = true;
#pragma unroll
                    for (int a = 0; a < Heads; ++a) {
                        stable &= m[a] > -INFINITY;
#pragma unroll
                        for (int i = 0; i < kept; ++i) stable &= score[i][a] <= m[a];
                    }
                    if (sycl::all_of_group(sg, stable)) {
                        float prob[kept][Heads];
#pragma unroll
                        for (int i = 0; i < kept; ++i)
#pragma unroll
                            for (int a = 0; a < Heads; ++a) {
                                const float delta = score[i][a] - m[a];
                                if constexpr (Draft) prob[i][a] = sycl::exp(delta);
                                else prob[i][a] = sycl::native::exp2(delta * 1.4426950408889634f);
                            }
#pragma unroll
                        for (int i = 0; i < N; ++i) {
#pragma unroll
                            for (int a = 0; a < Heads; ++a) {
                                const float p = sycl::select_from_group(sg, prob[i >> 2][a], source_lane(i));
                                l[a] += p;
#pragma unroll
                                for (int j = 0; j < 2; ++j)
                                    acc[a][j] += values[i][j].template convert<float>() * p;
                            }
                        }
                        return;
                    }

                    // Restore the scores backwards to avoid overwriting a source.
#pragma unroll
                    for (int i = N - 1; i >= 0; --i)
#pragma unroll
                        for (int a = 0; a < Heads; ++a)
                            score[i][a] = sycl::select_from_group(sg, score[i >> 2][a], source_lane(i));
                } else {
#pragma unroll
                    for (int d = 8; d > 0; d >>= 1)
#pragma unroll
                        for (int i = 0; i < N; ++i)
#pragma unroll
                            for (int a = 0; a < Heads; ++a)
                                score[i][a] += sycl::permute_group_by_xor(sg, score[i][a], static_cast<uint32_t>(d));
                }

                // Keep the original softmax update order and arithmetic of each path.
                float prev[N][Heads], next[N][Heads];
#pragma unroll
                for (int i = 0; i < N; ++i) {
#pragma unroll
                    for (int a = 0; a < Heads; ++a) {
                        const float s = score[i][a];
                        if constexpr (Draft) {
                            if (s > m[a]) {
                                const float c = m[a] > -INFINITY ? sycl::exp(m[a] - s) : 0.0f;
                                l[a] = l[a] * c + 1.0f;
                                m[a] = s;
#pragma unroll
                                for (int j = 0; j < 2; ++j)
                                    acc[a][j] = acc[a][j] * c + values[i][j].template convert<float>();
                            } else {
                                const float e = sycl::exp(s - m[a]);
                                l[a] += e;
#pragma unroll
                                for (int j = 0; j < 2; ++j)
                                    acc[a][j] += values[i][j].template convert<float>() * e;
                            }
                        } else {
                            constexpr float kLog2E = 1.4426950408889634f;
                            const float e = m[a] > -INFINITY ? sycl::native::exp2(-sycl::fabs(s - m[a]) * kLog2E) : 0.0f;
                            prev[i][a] = s > m[a] ? e : 1.0f;
                            next[i][a] = s > m[a] ? 1.0f : e;
                            m[a] = s > m[a] ? s : m[a];
                        }
                    }
                }
                if constexpr (!Draft) {
#pragma unroll
                    for (int i = 0; i < N; ++i) {
#pragma unroll
                        for (int a = 0; a < Heads; ++a) {
                            l[a] = l[a] * prev[i][a] + next[i][a];
#pragma unroll
                            for (int j = 0; j < 2; ++j)
                                acc[a][j] = acc[a][j] * prev[i][a] + values[i][j].template convert<float>() * next[i][a];
                        }
                    }
                }
            };

            // Split only at physical ring boundaries. Never load across the end of the cache.
            int slot = Expanded ? begin - first : sw_slot_fast(begin, kv_cap, sw_pow2_mask(kv_cap));
            while (remaining > 0) {
                const int n = !Expanded && kv_cap > 0 ? sycl::min(remaining, kv_cap - slot) : remaining;
                const int limit = slot + n;
                for (; slot + unroll <= limit; slot += unroll)
                    step(slot, std::integral_constant<int, unroll>{});
                for (; slot < limit; ++slot) step(slot, std::integral_constant<int, 1>{});
                remaining -= n;
                slot = 0;
            }
#pragma unroll
            for (int a = 0; a < Heads; ++a) {
                const size_t out = (rh + a) * splits + split;
                if (lane == 0) {
                    part_m[out] = m[a];
                    part_l[out] = l[a];
                }
                auto* dst = reinterpret_cast<sycl::float4*>(part_o) + out * 32 + lane;
                dst[0] = acc[a][0];
                dst[16] = acc[a][1];
            }
        });
}

// Split-KV GQA-16 Stage 1 (8 warps = 256 threads, 2 heads/warp, 1 row/WG -> zero register spill!).
template <KvCacheFmt FMT>
void launch_gqa16_split_s1(sycl::queue& q,
                           const float* q_buf, const void* cache_k, const void* cache_v,
                           float* part_o, float* part_m, float* part_l,
                           const int* d_pos, int T, int n_head, int n_kv, int head_dim,
                           int sw_win, int kv_cap, float scale, int num_splits) {
    constexpr int kWarps = 8;
    constexpr int kWg = kWarps * 32;
    constexpr int kTileP = 16;
    const size_t n_groups = static_cast<size_t>(n_kv) * static_cast<size_t>(T) * static_cast<size_t>(num_splits);
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> s_k(kTileP * 128, h);
        sycl::local_accessor<float, 1> s_v(kTileP * 128, h);
#if GLIMMER_HAVE_GRF_PROP
        auto props = sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<128>};
        h.parallel_for<KGqaSplitS1<FMT>>(sycl::nd_range<1>(n_groups * kWg, kWg), props,
#else
        h.parallel_for<KGqaSplitS1<FMT>>(sycl::nd_range<1>(n_groups * kWg, kWg),
#endif
            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
                auto sg = it.get_sub_group();
                const int gid = static_cast<int>(it.get_group(0));
                const int sp = gid % num_splits;
                const int tmp = gid / num_splits;
                const int row = tmp % T;
                const int kvh = tmp / T;
                const int tid = static_cast<int>(it.get_local_id(0));
                const int warp = tid >> 5;
                const int lane = tid & 31;

                const int pos0 = *d_pos;
                const int end_p = pos0 + row + 1;
                const int p0 = (sw_win > 0 && end_p > sw_win) ? (end_p - sw_win) : 0;
                const int n_pos = sycl::max(0, end_p - p0);
                const int chunk_sz = (n_pos + num_splits - 1) / num_splits;
                const int sp_start = sp * chunk_sz;
                const int sp_end = sycl::min(sp_start + chunk_sz, n_pos);

                const int h0 = kvh * 16 + warp * 2;
                const int h1 = h0 + 1;

                if (sp_start >= sp_end) {
                    if (lane == 0) {
                        const size_t o0 = (static_cast<size_t>(row) * n_head + h0) * num_splits + sp;
                        const size_t o1 = (static_cast<size_t>(row) * n_head + h1) * num_splits + sp;
                        part_m[o0] = -INFINITY; part_l[o0] = 0.0f;
                        part_m[o1] = -INFINITY; part_l[o1] = 0.0f;
                    }
                    return;
                }

                const auto q0v = *reinterpret_cast<const sycl::float4*>(q_buf + (static_cast<size_t>(row) * n_head + h0) * 128 + 4 * lane) * scale;
                const auto q1v = *reinterpret_cast<const sycl::float4*>(q_buf + (static_cast<size_t>(row) * n_head + h1) * 128 + 4 * lane) * scale;
                sycl::float4 a0(0.0f), a1(0.0f);
                float m0 = -INFINITY, l0 = 0.0f;
                float m1 = -INFINITY, l1 = 0.0f;
                const int kv_mask = sw_pow2_mask(kv_cap);

                float* sk = s_k.template get_multi_ptr<sycl::access::decorated::no>().get();
                float* sv = s_v.template get_multi_ptr<sycl::access::decorated::no>().get();

                for (int pb = sp_start; pb < sp_end; pb += kTileP) {
                    const int tn = sycl::min(kTileP, sp_end - pb);
#pragma unroll
                    for (int sub = 0; sub < 2; ++sub) {
                        const int tp = sub * kWarps + warp;
                        if (tp < tn) {
                            const int abs_k = p0 + pb + tp;
                            const size_t slot = static_cast<size_t>(sw_slot_fast(abs_k, kv_cap, kv_mask));
                            sycl::float4 kf, vf;
                            kv_load_vec4<FMT>(cache_k, cache_v, slot, kvh, n_kv, head_dim, lane, kf, vf);
                            *reinterpret_cast<sycl::float4*>(sk + tp * 128 + 4 * lane) = kf;
                            *reinterpret_cast<sycl::float4*>(sv + tp * 128 + 4 * lane) = vf;
                        }
                    }
                    it.barrier(sycl::access::fence_space::local_space);

                    for (int tp = 0; tp < tn; ++tp) {
                        const sycl::float4 kf = *reinterpret_cast<const sycl::float4*>(sk + tp * 128 + 4 * lane);
                        const sycl::float4 vf = *reinterpret_cast<const sycl::float4*>(sv + tp * 128 + 4 * lane);
                        constexpr float kLog2E = 1.4426950408889634f;

                        const float d0 = sycl::fma(q0v.x(), kf.x(), sycl::fma(q0v.y(), kf.y(), sycl::fma(q0v.z(), kf.z(), q0v.w() * kf.w())));
                        const float s0 = sg32_sum(sg, d0);
                        if (s0 > m0) {
                            const float c = (m0 > -INFINITY) ? sycl::native::exp2((m0 - s0) * kLog2E) : 0.0f;
                            l0 = l0 * c + 1.0f;
                            m0 = s0;
                            a0 = a0 * c + vf;
                        } else {
                            const float e = sycl::native::exp2((s0 - m0) * kLog2E);
                            l0 += e;
                            a0 += vf * e;
                        }

                        const float d1 = sycl::fma(q1v.x(), kf.x(), sycl::fma(q1v.y(), kf.y(), sycl::fma(q1v.z(), kf.z(), q1v.w() * kf.w())));
                        const float s1 = sg32_sum(sg, d1);
                        if (s1 > m1) {
                            const float c = (m1 > -INFINITY) ? sycl::native::exp2((m1 - s1) * kLog2E) : 0.0f;
                            l1 = l1 * c + 1.0f;
                            m1 = s1;
                            a1 = a1 * c + vf;
                        } else {
                            const float e = sycl::native::exp2((s1 - m1) * kLog2E);
                            l1 += e;
                            a1 += vf * e;
                        }
                    }
                    it.barrier(sycl::access::fence_space::local_space);
                }

                const size_t o0 = (static_cast<size_t>(row) * n_head + h0) * num_splits + sp;
                const size_t o1 = (static_cast<size_t>(row) * n_head + h1) * num_splits + sp;
                if (lane == 0) {
                    part_m[o0] = m0; part_l[o0] = l0;
                    part_m[o1] = m1; part_l[o1] = l1;
                }
                *reinterpret_cast<sycl::float4*>(part_o + o0 * 128 + 4 * lane) = a0;
                *reinterpret_cast<sycl::float4*>(part_o + o1 * 128 + 4 * lane) = a1;
            });
    });
}

// Tiled Flash-style GQA-16 Prefill (T > 16): 4 query rows x 16 heads share 1 KV tile in SLM!
// 8 warps = 256 threads (2 warps per row x 4 rows, each warp computes 8 heads -> 16:1 GQA KV reuse!).
template <KvCacheFmt FMT>
void launch_gqa16_flash_prefill(sycl::queue& q,
                                const float* q_buf, const void* cache_k, const void* cache_v,
                                float* out, const int* d_pos, int T, int n_head, int n_kv, int head_dim,
                                int sw_win, int kv_cap, float scale) {
    constexpr int kWarps = 8;
    constexpr int kWg = kWarps * 32;
    constexpr int kTileP = 32;
    const int n_row_tiles = (T + 3) / 4;
    const int n_kv_halves = n_kv * 2; // split 16 heads into 2 halves of 8 -> 2 warps per row, 4 heads/warp -> 0 B spill!
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> s_k(kTileP * 128, h);
        sycl::local_accessor<float, 1> s_v(kTileP * 128, h);
#if GLIMMER_HAVE_GRF_PROP
        auto props = sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<256>};
        h.parallel_for<KGqaFlashPrefill<FMT>>(
            sycl::nd_range<2>({static_cast<size_t>(n_kv_halves), static_cast<size_t>(n_row_tiles) * kWg}, {1, kWg}),
            props,
#else
        h.parallel_for<KGqaFlashPrefill<FMT>>(
            sycl::nd_range<2>({static_cast<size_t>(n_kv_halves), static_cast<size_t>(n_row_tiles) * kWg}, {1, kWg}),
#endif
            [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(32)]] {
                auto sg = it.get_sub_group();
                const int kv_half = static_cast<int>(it.get_group(0));
                const int row_base = static_cast<int>(it.get_group(1)) * 4;
                const int tid = static_cast<int>(it.get_local_id(1));
                const int warp = tid >> 5;
                const int lane = tid & 31;

                const int kvh = kv_half >> 1;
                const int h_base = kvh * 16 + (kv_half & 1) * 8;
                const int row = row_base + (warp >> 1);
                const int h_sub = (warp & 1) * 4;
                const bool row_ok = (row < T);
                const int pos0 = *d_pos;

                sycl::float4 qv[4];
                sycl::float4 ov[4];
                float mv[4], lv[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    ov[j] = sycl::float4(0.0f);
                    mv[j] = -INFINITY;
                    lv[j] = 0.0f;
                    if (row_ok) {
                        const float* qp = q_buf + (static_cast<size_t>(row) * n_head + (h_base + h_sub + j)) * 128 + 4 * lane;
                        qv[j] = (*reinterpret_cast<const sycl::float4*>(qp)) * scale;
                    } else {
                        qv[j] = sycl::float4(0.0f);
                    }
                }

                const int my_k_end = pos0 + row + 1;
                const int my_k_beg = (sw_win > 0 && my_k_end > sw_win) ? (my_k_end - sw_win) : 0;
                const int tile_k_end = pos0 + sycl::min(T - 1, row_base + 3) + 1;
                const int min_q_pos = pos0 + row_base + 1;
                const int tile_k_beg = (sw_win > 0 && min_q_pos > sw_win) ? (min_q_pos - sw_win) : 0;
                const int kv_mask = sw_pow2_mask(kv_cap);

                float* sk = s_k.template get_multi_ptr<sycl::access::decorated::no>().get();
                float* sv = s_v.template get_multi_ptr<sycl::access::decorated::no>().get();

                for (int kt0 = tile_k_beg; kt0 < tile_k_end; kt0 += kTileP) {
                    const int kt_len = sycl::min(kTileP, tile_k_end - kt0);
#pragma unroll
                    for (int sub = 0; sub < 4; ++sub) {
                        const int lt = sub * kWarps + warp;
                        if (lt < kt_len) {
                            const size_t slot = static_cast<size_t>(sw_slot_fast(kt0 + lt, kv_cap, kv_mask));
                            sycl::float4 kf, vf;
                            kv_load_vec4<FMT>(cache_k, cache_v, slot, kvh, n_kv, head_dim, lane, kf, vf);
                            *reinterpret_cast<sycl::float4*>(sk + lt * 128 + 4 * lane) = kf;
                            *reinterpret_cast<sycl::float4*>(sv + lt * 128 + 4 * lane) = vf;
                        }
                    }
                    it.barrier(sycl::access::fence_space::local_space);

                    if (row_ok) {
                        for (int lt = 0; lt < kt_len; ++lt) {
                            const int t_abs = kt0 + lt;
                            if (t_abs < my_k_beg || t_abs >= my_k_end) continue;
                            const sycl::float4 kf = *reinterpret_cast<const sycl::float4*>(sk + lt * 128 + 4 * lane);
                            const sycl::float4 vf = *reinterpret_cast<const sycl::float4*>(sv + lt * 128 + 4 * lane);
#pragma unroll
                            for (int j = 0; j < 4; ++j) {
                                const float d = sycl::fma(qv[j].x(), kf.x(), sycl::fma(qv[j].y(), kf.y(), sycl::fma(qv[j].z(), kf.z(), qv[j].w() * kf.w())));
                                const float s = sg32_sum(sg, d);
                                if (s > mv[j]) {
                                    const float c = (mv[j] > -INFINITY) ? sycl::exp(mv[j] - s) : 0.0f;
                                    lv[j] = lv[j] * c + 1.0f;
                                    mv[j] = s;
                                    ov[j] = ov[j] * c + vf;
                                } else {
                                    const float e = sycl::exp(s - mv[j]);
                                    lv[j] += e;
                                    ov[j] += vf * e;
                                }
                            }
                        }
                    }
                    it.barrier(sycl::access::fence_space::local_space);
                }

                if (row_ok) {
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const float inv_l = (lv[j] > 0.0f) ? (1.0f / lv[j]) : 0.0f;
                        float* out_p = out + (static_cast<size_t>(row) * n_head + (h_base + h_sub + j)) * 128 + 4 * lane;
                        *reinterpret_cast<sycl::float4*>(out_p) = ov[j] * inv_l;
                    }
                }
            });
    });
}

template <KvCacheFmt FMT>
void launch_gqa_paged_batched_impl(sycl::queue& q,
                                   const float* q_buf, const void* cache_k, const void* cache_v,
                                   const float* attn_gate, float* out,
                                   const int32_t* d_slot_ids, const int32_t* d_slot_pos,
                                   const int32_t* d_page_tables, int max_pages_per_slot, int page_size,
                                   int B, int n_head, int n_kv, int head_dim,
                                   int sw_win, int swa_cap, float scale,
                                   Q81BlockRaw* fused_out_q8_1) {
    constexpr int kWarps = 8;
    constexpr int kWg = kWarps * 32;
    constexpr int kTileP = 16;
    const size_t n_groups = static_cast<size_t>(n_kv) * static_cast<size_t>(B);
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> s_k(kTileP * 128, h);
        sycl::local_accessor<float, 1> s_v(kTileP * 128, h);
#if GLIMMER_HAVE_GRF_PROP
        constexpr int kPagedGrf = (FMT == KvCacheFmt::Q5_0 || FMT == KvCacheFmt::NvFp4) ? 256 : 128;
        auto props = sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<kPagedGrf>};
        h.parallel_for<KGqaPagedBatched<FMT>>(sycl::nd_range<1>(n_groups * kWg, kWg), props,
#else
        h.parallel_for<KGqaPagedBatched<FMT>>(sycl::nd_range<1>(n_groups * kWg, kWg),
#endif
            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
                auto sg = it.get_sub_group();
                const int gid = static_cast<int>(it.get_group(0));
                const int row = gid % B;
                const int kvh = gid / B;
                const int tid = static_cast<int>(it.get_local_id(0));
                const int warp = tid >> 5;
                const int lane = tid & 31;

                const int slot_id = d_slot_ids[row];
                const int q_pos = d_slot_pos[row];
                const int h0 = kvh * 16 + warp * 2;
                const int h1 = h0 + 1;
                if (slot_id < 0 || q_pos < 0) {
                    if (fused_out_q8_1 != nullptr) {
                        q81_quant_sg8_vec4_write(sg, sycl::float4(0.0f), lane,
                                                 fused_out_q8_1 + (static_cast<size_t>(row) * n_head + h0) * 4u);
                        q81_quant_sg8_vec4_write(sg, sycl::float4(0.0f), lane,
                                                 fused_out_q8_1 + (static_cast<size_t>(row) * n_head + h1) * 4u);
                    } else {
                        *reinterpret_cast<sycl::float4*>(out + (static_cast<size_t>(row) * n_head + h0) * 128 + 4 * lane) = sycl::float4(0.0f);
                        *reinterpret_cast<sycl::float4*>(out + (static_cast<size_t>(row) * n_head + h1) * 128 + 4 * lane) = sycl::float4(0.0f);
                    }
                    return;
                }

                const int end_p = q_pos + 1;
                const int p0 = (sw_win > 0 && end_p > sw_win) ? (end_p - sw_win) : 0;
                const int n_pos = sycl::max(0, end_p - p0);
                const int swa_mask = sw_pow2_mask(swa_cap);

                const auto q0v = *reinterpret_cast<const sycl::float4*>(q_buf + (static_cast<size_t>(row) * n_head + h0) * 128 + 4 * lane) * scale;
                const auto q1v = *reinterpret_cast<const sycl::float4*>(q_buf + (static_cast<size_t>(row) * n_head + h1) * 128 + 4 * lane) * scale;
                sycl::float4 a0(0.0f), a1(0.0f);
                float m0 = -INFINITY, l0 = 0.0f;
                float m1 = -INFINITY, l1 = 0.0f;

                float* sk = s_k.template get_multi_ptr<sycl::access::decorated::no>().get();
                float* sv = s_v.template get_multi_ptr<sycl::access::decorated::no>().get();

                for (int pb = 0; pb < n_pos; pb += kTileP) {
                    const int tn = sycl::min(kTileP, n_pos - pb);
#pragma unroll
                    for (int sub = 0; sub < 2; ++sub) {
                        const int tp = sub * kWarps + warp;
                        if (tp < tn) {
                            const int abs_k = p0 + pb + tp;
                            size_t phys_tok = 0;
                            if (swa_cap > 0) {
                                const int rs = sw_slot_fast(abs_k, swa_cap, swa_mask);
                                phys_tok = static_cast<size_t>(slot_id) * static_cast<size_t>(swa_cap) + static_cast<size_t>(rs);
                            } else {
                                const int pg_idx = abs_k / page_size;
                                const int pg_off = abs_k % page_size;
                                const int32_t phys_pg = d_page_tables[static_cast<size_t>(slot_id) * max_pages_per_slot + pg_idx];
                                phys_tok = static_cast<size_t>(phys_pg) * static_cast<size_t>(page_size) + static_cast<size_t>(pg_off);
                            }
                            sycl::float4 kf, vf;
                            kv_load_vec4<FMT>(cache_k, cache_v, phys_tok, kvh, n_kv, head_dim, lane, kf, vf);
                            *reinterpret_cast<sycl::float4*>(sk + tp * 128 + 4 * lane) = kf;
                            *reinterpret_cast<sycl::float4*>(sv + tp * 128 + 4 * lane) = vf;
                        }
                    }
                    it.barrier(sycl::access::fence_space::local_space);

                    for (int tp = 0; tp < tn; ++tp) {
                        const sycl::float4 kf = *reinterpret_cast<const sycl::float4*>(sk + tp * 128 + 4 * lane);
                        const sycl::float4 vf = *reinterpret_cast<const sycl::float4*>(sv + tp * 128 + 4 * lane);
                        constexpr float kLog2E = 1.4426950408889634f;

                        const float d0 = sycl::fma(q0v.x(), kf.x(), sycl::fma(q0v.y(), kf.y(), sycl::fma(q0v.z(), kf.z(), q0v.w() * kf.w())));
                        const float s0 = sg32_sum(sg, d0);
                        if (s0 > m0) {
                            const float c = (m0 > -INFINITY) ? sycl::native::exp2((m0 - s0) * kLog2E) : 0.0f;
                            l0 = l0 * c + 1.0f; m0 = s0; a0 = a0 * c + vf;
                        } else {
                            const float e = sycl::native::exp2((s0 - m0) * kLog2E);
                            l0 += e; a0 += vf * e;
                        }

                        const float d1 = sycl::fma(q1v.x(), kf.x(), sycl::fma(q1v.y(), kf.y(), sycl::fma(q1v.z(), kf.z(), q1v.w() * kf.w())));
                        const float s1 = sg32_sum(sg, d1);
                        if (s1 > m1) {
                            const float c = (m1 > -INFINITY) ? sycl::native::exp2((m1 - s1) * kLog2E) : 0.0f;
                            l1 = l1 * c + 1.0f; m1 = s1; a1 = a1 * c + vf;
                        } else {
                            const float e = sycl::native::exp2((s1 - m1) * kLog2E);
                            l1 += e; a1 += vf * e;
                        }
                    }
                    it.barrier(sycl::access::fence_space::local_space);
                }

                const float inv0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
                const float inv1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
                sycl::float4 y0 = a0 * inv0;
                sycl::float4 y1 = a1 * inv1;
                if (attn_gate != nullptr) {
                    const auto g0 = *reinterpret_cast<const sycl::float4*>(attn_gate + (static_cast<size_t>(row) * n_head + h0) * 128 + 4 * lane);
                    const auto g1 = *reinterpret_cast<const sycl::float4*>(attn_gate + (static_cast<size_t>(row) * n_head + h1) * 128 + 4 * lane);
                    y0 = sycl::float4(y0.x() / (1.0f + sycl::exp(-g0.x())), y0.y() / (1.0f + sycl::exp(-g0.y())),
                                      y0.z() / (1.0f + sycl::exp(-g0.z())), y0.w() / (1.0f + sycl::exp(-g0.w())));
                    y1 = sycl::float4(y1.x() / (1.0f + sycl::exp(-g1.x())), y1.y() / (1.0f + sycl::exp(-g1.y())),
                                      y1.z() / (1.0f + sycl::exp(-g1.z())), y1.w() / (1.0f + sycl::exp(-g1.w())));
                }
                if (fused_out_q8_1 != nullptr) {
                    q81_quant_sg8_vec4_write(sg, y0, lane,
                                             fused_out_q8_1 + (static_cast<size_t>(row) * n_head + h0) * 4u);
                    q81_quant_sg8_vec4_write(sg, y1, lane,
                                             fused_out_q8_1 + (static_cast<size_t>(row) * n_head + h1) * 4u);
                } else {
                    *reinterpret_cast<sycl::float4*>(out + (static_cast<size_t>(row) * n_head + h0) * 128 + 4 * lane) = y0;
                    *reinterpret_cast<sycl::float4*>(out + (static_cast<size_t>(row) * n_head + h1) * 128 + 4 * lane) = y1;
                }
            });
    });
}

} // namespace

// Expand only the live span. Query heads reuse the FP32 values,
// including when the active window crosses the end of the ring.
class KStageGqa16;
static void stage_kv(sycl::queue& q, const void* cache_k, const void* cache_v, float* scratch,
                     int first, int length, int kv_cap) {
    using Half4 = sycl::vec<sycl::half, 4>;
    q.parallel_for<KStageGqa16>(sycl::range<1>(length * 64), [=](sycl::id<1> id) {
        const int i = static_cast<int>(id[0]);
        const int pos = first + i / 64;
        const int slot = kv_cap > 0 ? pos % kv_cap : pos;
        const size_t src = static_cast<size_t>(slot) * 64 + (i & 63);
        const int dst = (((i / 32) & 1) * length + i / 64) * 32 + (i & 31);
        auto* buf = reinterpret_cast<sycl::float4*>(scratch);
        buf[dst] = static_cast<const Half4*>(cache_k)[src].convert<float>();
        // In each 64-element half-head, lane i needs components 4*i..4*i+3.
        // Store one component from each lane contiguously for a striped read.
        const auto val = static_cast<const Half4*>(cache_v)[src].convert<float>();
        float* stripe = scratch + length * 256 + (dst / 16) * 64 + dst % 16;
#pragma unroll
        for (int j = 0; j < 4; ++j) stripe[j * 16] = val[j];
    });
}

void launch_solo_attention(sycl::queue& q, KvCacheFmt fmt,
                           const float* q_buf, const void* cache_k, const void* cache_v,
                           float* out, float* part_o, float* part_m, float* part_l,
                           const int* d_pos, int T, int n_head, int n_kv, int head_dim,
                           int sw_win, int kv_cap, float scale, int num_splits,
                           const float* fused_attn_gate,
                           Q81BlockRaw* fused_out_q8_1,
                           float* stage, int first, int length, Q81Tile16* tiles) {
    if (T <= 0) return;
    // Support split-KV + fused attn_gate+Q8_1 all the way up to T=64 (Wide-32 & Wide-64 Suffix verify == bit-exact T=1!).
    if (T <= 64 && part_o != nullptr && num_splits >= 1) {
        const int sp = std::clamp(num_splits, 1, 16);
        switch (fmt) {
            case KvCacheFmt::Q8_0:  launch_gqa16_split_s1<KvCacheFmt::Q8_0>(q, q_buf, cache_k, cache_v, part_o, part_m, part_l, d_pos, T, n_head, n_kv, head_dim, sw_win, kv_cap, scale, sp); break;
            case KvCacheFmt::Q5_0:  launch_gqa16_split_s1<KvCacheFmt::Q5_0>(q, q_buf, cache_k, cache_v, part_o, part_m, part_l, d_pos, T, n_head, n_kv, head_dim, sw_win, kv_cap, scale, sp); break;
            case KvCacheFmt::Q4_0:  launch_gqa16_split_s1<KvCacheFmt::Q4_0>(q, q_buf, cache_k, cache_v, part_o, part_m, part_l, d_pos, T, n_head, n_kv, head_dim, sw_win, kv_cap, scale, sp); break;
            case KvCacheFmt::Q4_1:  launch_gqa16_split_s1<KvCacheFmt::Q4_1>(q, q_buf, cache_k, cache_v, part_o, part_m, part_l, d_pos, T, n_head, n_kv, head_dim, sw_win, kv_cap, scale, sp); break;
            case KvCacheFmt::NvFp4: launch_gqa16_split_s1<KvCacheFmt::NvFp4>(q, q_buf, cache_k, cache_v, part_o, part_m, part_l, d_pos, T, n_head, n_kv, head_dim, sw_win, kv_cap, scale, sp); break;
            default:
                if (fmt == KvCacheFmt::Fp16 && head_dim == 128 && n_head == n_kv * 16 &&
                    sycl_rt::device_info(sycl_rt::current_device()).is_bmg) {
                    // Keep enough subgroups in flight for single-token decode and short windows.
                    if (stage && n_kv == 2 && length > 0) {
                        stage_kv(q, cache_k, cache_v, stage, first, length, kv_cap);
                        const float* v = stage + length * 256;
                        if (sw_win > 0) {
                            launch_bmg_split_fp16<1, SplitInput::Expanded, true>(
                                q, q_buf, stage, v, part_o, part_m, part_l, d_pos,
                                T, n_head, n_kv, sw_win, kv_cap, scale, sp, first, length);
                        } else {
                            launch_bmg_split_fp16<2, SplitInput::Expanded>(
                                q, q_buf, stage, v, part_o, part_m, part_l, d_pos,
                                T, n_head, n_kv, sw_win, kv_cap, scale, sp, first, length);
                        }
                    } else if (T * sp >= 64) {
                        launch_bmg_split_fp16<2, SplitInput::Target>(
                            q, q_buf, cache_k, cache_v, part_o, part_m, part_l, d_pos,
                            T, n_head, n_kv, sw_win, kv_cap, scale, sp);
                    } else {
                        if (GLIMMER_HAVE_GRF_PROP && (T == 1 || T == 16) && sw_win == 2048 && n_kv == 2 && sp == 2) {
                            launch_bmg_split_fp16<1, SplitInput::Target, true>(
                                q, q_buf, cache_k, cache_v, part_o, part_m, part_l, d_pos,
                                T, n_head, n_kv, sw_win, kv_cap, scale, sp);
                        } else {
                            launch_bmg_split_fp16<1, SplitInput::Target>(
                                q, q_buf, cache_k, cache_v, part_o, part_m, part_l, d_pos,
                                T, n_head, n_kv, sw_win, kv_cap, scale, sp);
                        }
                    }
                } else {
                    launch_gqa16_split_s1<KvCacheFmt::Fp16>(q, q_buf, cache_k, cache_v, part_o, part_m, part_l,
                                                            d_pos, T, n_head, n_kv, head_dim, sw_win, kv_cap, scale, sp);
                }
                break;
        }
        if (tiles && fused_attn_gate && T == 16 && n_head == 32 && head_dim == 128 && (sp == 2 || sp == 8)) {
            if (sp == 2)
                launch_bmg_reduce_tile16<2>(q, part_o, part_m, part_l, fused_attn_gate, tiles);
            else
                launch_bmg_reduce_tile16<8>(q, part_o, part_m, part_l, fused_attn_gate, tiles);
        } else {
            launch_gqa_split_reduce_impl(q, part_o, part_m, part_l, out, T, n_head, head_dim, sp,
                                         fused_attn_gate, fused_out_q8_1);
        }
        return;
    }
    // Fast Xe2 ESIMD FP16 XMX FlashAttention-2 Prefill (T > 64, FP16 KV, GQA-16, head_dim=128)!
    if (launch_esimd_flash_prefill_gqa16(q, fmt, q_buf, cache_k, cache_v, out, d_pos, T,
                                         n_head, n_kv, head_dim, sw_win, kv_cap, scale)) {
        return;
    }
    switch (fmt) {
        case KvCacheFmt::Q8_0:  launch_gqa16_flash_prefill<KvCacheFmt::Q8_0>(q, q_buf, cache_k, cache_v, out, d_pos, T, n_head, n_kv, head_dim, sw_win, kv_cap, scale); break;
        case KvCacheFmt::Q5_0:  launch_gqa16_flash_prefill<KvCacheFmt::Q5_0>(q, q_buf, cache_k, cache_v, out, d_pos, T, n_head, n_kv, head_dim, sw_win, kv_cap, scale); break;
        case KvCacheFmt::Q4_0:  launch_gqa16_flash_prefill<KvCacheFmt::Q4_0>(q, q_buf, cache_k, cache_v, out, d_pos, T, n_head, n_kv, head_dim, sw_win, kv_cap, scale); break;
        case KvCacheFmt::Q4_1:  launch_gqa16_flash_prefill<KvCacheFmt::Q4_1>(q, q_buf, cache_k, cache_v, out, d_pos, T, n_head, n_kv, head_dim, sw_win, kv_cap, scale); break;
        case KvCacheFmt::NvFp4: launch_gqa16_flash_prefill<KvCacheFmt::NvFp4>(q, q_buf, cache_k, cache_v, out, d_pos, T, n_head, n_kv, head_dim, sw_win, kv_cap, scale); break;
        default:                launch_gqa16_flash_prefill<KvCacheFmt::Fp16>(q, q_buf, cache_k, cache_v, out, d_pos, T, n_head, n_kv, head_dim, sw_win, kv_cap, scale); break;
    }
}

void launch_dflash_attention_fp16(sycl::queue& q,
                                  const float* q_buf, const void* cache_k, const void* cache_v,
                                  float* out, float* part_o, float* part_m, float* part_l,
                                  const int* d_kv_len, int T, int n_head, int n_kv, int head_dim,
                                  int sw_win, int kv_cap, float scale, int num_splits) {
    if (T <= 0) return;
    constexpr int kWarps = 8; // 4 heads x 2 rows = 1 vector/warp
    constexpr int kWg = kWarps * 32;
    constexpr int kTileP = 32;
    const int sp = std::clamp(num_splits, 1, 16);
    if (T == 16 && sp == 8 && head_dim == 128 && n_head == n_kv * 4 &&
        sycl_rt::device_info(sycl_rt::current_device()).is_bmg) {
        if (n_kv == 8) {
            launch_bmg_split_fp16<2, SplitInput::Draft8>(
                q, q_buf, cache_k, cache_v, part_o, part_m, part_l, d_kv_len,
                T, n_head, n_kv, sw_win, kv_cap, scale, sp);
        } else {
            launch_bmg_split_fp16<2, SplitInput::Draft>(
                q, q_buf, cache_k, cache_v, part_o, part_m, part_l, d_kv_len,
                T, n_head, n_kv, sw_win, kv_cap, scale, sp);
        }
        launch_gqa_split_reduce_impl(q, part_o, part_m, part_l, out, T, n_head, head_dim, sp);
        return;
    }
    const int n_row_pairs = (T + 1) / 2;
    const size_t n_groups = static_cast<size_t>(n_kv) * static_cast<size_t>(n_row_pairs) * static_cast<size_t>(sp);
    const auto* ck = static_cast<const sycl::half*>(cache_k);
    const auto* cv = static_cast<const sycl::half*>(cache_v);
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<sycl::half, 1> s_k(kTileP * 128, h);
        sycl::local_accessor<sycl::half, 1> s_v(kTileP * 128, h);
#if GLIMMER_HAVE_GRF_PROP
        auto props = sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<128>};
        h.parallel_for<KDflashGqa4SplitS1>(sycl::nd_range<1>(n_groups * kWg, kWg), props,
#else
        h.parallel_for<KDflashGqa4SplitS1>(sycl::nd_range<1>(n_groups * kWg, kWg),
#endif
            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
                auto sg = it.get_sub_group();
                const int gid = static_cast<int>(it.get_group(0));
                const int s_idx = gid % sp;
                const int tmp = gid / sp;
                const int row0 = (tmp % n_row_pairs) * 2;
                const int kvh = tmp / n_row_pairs;
                const int tid = static_cast<int>(it.get_local_id(0));
                const int warp = tid >> 5;
                const int lane = tid & 31;
                const int hq = warp & 3;
                const int r = warp >> 2;
                const int row = row0 + r;
                const int h_idx = kvh * 4 + hq;
                const bool row_ok = (row < T);

                const int end_p = *d_kv_len;
                const int p0 = (sw_win > 0 && end_p > sw_win) ? (end_p - sw_win) : 0;
                const int n_pos = sycl::max(0, end_p - p0);
                const int chunk_sz = (n_pos + sp - 1) / sp;
                const int sp_start = s_idx * chunk_sz;
                const int sp_end = sycl::min(sp_start + chunk_sz, n_pos);

                if (sp_start >= sp_end) {
                    if (lane == 0 && row_ok) {
                        const size_t ml_off = (static_cast<size_t>(row) * n_head + h_idx) * sp + s_idx;
                        part_m[ml_off] = -INFINITY;
                        part_l[ml_off] = 0.0f;
                    }
                    return;
                }

                sycl::float4 qv(0.0f);
                if (row_ok) {
                    qv = (*reinterpret_cast<const sycl::float4*>(q_buf + (static_cast<size_t>(row) * n_head + h_idx) * 128 + 4 * lane)) * scale;
                }
                sycl::float4 acc(0.0f);
                float cur_m = -INFINITY, cur_l = 0.0f;
                const int kv_mask = sw_pow2_mask(kv_cap);
                sycl::half* sk = s_k.template get_multi_ptr<sycl::access::decorated::no>().get();
                sycl::half* sv = s_v.template get_multi_ptr<sycl::access::decorated::no>().get();

                for (int pb = sp_start; pb < sp_end; pb += kTileP) {
                    const int tn = sycl::min(kTileP, sp_end - pb);
#pragma unroll
                    for (int sub = 0; sub < 4; ++sub) {
                        const int tp = sub * kWarps + warp;
                        if (tp < tn) {
                            const int slot = sw_slot_fast(p0 + pb + tp, kv_cap, kv_mask);
                            const size_t off = (static_cast<size_t>(slot) * n_kv + kvh) * 128 + 4 * lane;
                            *reinterpret_cast<sycl::vec<sycl::half, 4>*>(sk + tp * 128 + 4 * lane) =
                                *reinterpret_cast<const sycl::vec<sycl::half, 4>*>(ck + off);
                            *reinterpret_cast<sycl::vec<sycl::half, 4>*>(sv + tp * 128 + 4 * lane) =
                                *reinterpret_cast<const sycl::vec<sycl::half, 4>*>(cv + off);
                        }
                    }
                    it.barrier(sycl::access::fence_space::local_space);

                    if (row_ok) {
                        for (int tp = 0; tp < tn; ++tp) {
                            const auto kh = *reinterpret_cast<const sycl::vec<sycl::half, 4>*>(sk + tp * 128 + 4 * lane);
                            const auto vh = *reinterpret_cast<const sycl::vec<sycl::half, 4>*>(sv + tp * 128 + 4 * lane);
                            const sycl::float4 kf(static_cast<float>(kh[0]), static_cast<float>(kh[1]),
                                                  static_cast<float>(kh[2]), static_cast<float>(kh[3]));
                            const sycl::float4 vf(static_cast<float>(vh[0]), static_cast<float>(vh[1]),
                                                  static_cast<float>(vh[2]), static_cast<float>(vh[3]));
                            const float d = sycl::fma(qv.x(), kf.x(), sycl::fma(qv.y(), kf.y(), sycl::fma(qv.z(), kf.z(), qv.w() * kf.w())));
                            const float s = sg32_sum(sg, d);
                            if (s > cur_m) {
                                const float c = (cur_m > -INFINITY) ? sycl::exp(cur_m - s) : 0.0f;
                                cur_l = cur_l * c + 1.0f; cur_m = s; acc = acc * c + vf;
                            } else {
                                const float e = sycl::exp(s - cur_m);
                                cur_l += e; acc += vf * e;
                            }
                        }
                    }
                    it.barrier(sycl::access::fence_space::local_space);
                }

                if (row_ok) {
                    const size_t ml_off = (static_cast<size_t>(row) * n_head + h_idx) * sp + s_idx;
                    if (lane == 0) { part_m[ml_off] = cur_m; part_l[ml_off] = cur_l; }
                    *reinterpret_cast<sycl::float4*>(part_o + ml_off * 128 + 4 * lane) = acc;
                }
            });
    });
    launch_gqa_split_reduce_impl(q, part_o, part_m, part_l, out, T, n_head, head_dim, sp);
}

template <KvCacheFmt FMT>
void launch_gqa_paged_split_impl(sycl::queue& q,
                                 const float* q_buf, const void* cache_k, const void* cache_v,
                                 const float* attn_gate, float* out,
                                 float* part_o, float* part_m, float* part_l,
                                 const int32_t* d_slot_ids, const int32_t* d_slot_pos,
                                 const int32_t* d_page_tables, int max_pages_per_slot, int page_size,
                                 int B, int n_head, int n_kv, int head_dim,
                                 float scale, int num_splits,
                                 Q81BlockRaw* fused_out_q8_1) {
    constexpr int kWarps = 8;
    constexpr int kWg = kWarps * 32;
    constexpr int kTileP = 16;
    const int sp = std::clamp(num_splits, 1, 16);
    const size_t n_groups = static_cast<size_t>(n_kv) * static_cast<size_t>(B) * static_cast<size_t>(sp);
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> s_k(kTileP * 128, h);
        sycl::local_accessor<float, 1> s_v(kTileP * 128, h);
#if GLIMMER_HAVE_GRF_PROP
        constexpr int kPagedGrf = (FMT == KvCacheFmt::Q5_0 || FMT == KvCacheFmt::NvFp4) ? 256 : 128;
        auto props = sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<kPagedGrf>};
        h.parallel_for<KGqaPagedSplitS1<FMT>>(sycl::nd_range<1>(n_groups * kWg, kWg), props,
#else
        h.parallel_for<KGqaPagedSplitS1<FMT>>(sycl::nd_range<1>(n_groups * kWg, kWg),
#endif
            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
                auto sg = it.get_sub_group();
                const int gid = static_cast<int>(it.get_group(0));
                const int s_idx = gid % sp;
                const int tmp = gid / sp;
                const int row = tmp % B;
                const int kvh = tmp / B;
                const int tid = static_cast<int>(it.get_local_id(0));
                const int warp = tid >> 5;
                const int lane = tid & 31;

                const int slot_id = d_slot_ids[row];
                const int q_pos = d_slot_pos[row];
                const int h0 = kvh * 16 + warp * 2;
                const int h1 = h0 + 1;
                const size_t ml0 = (static_cast<size_t>(row) * static_cast<size_t>(n_head) + h0) * sp + s_idx;
                const size_t ml1 = (static_cast<size_t>(row) * static_cast<size_t>(n_head) + h1) * sp + s_idx;

                if (slot_id < 0 || q_pos < 0) {
                    if (lane == 0) {
                        part_m[ml0] = -INFINITY; part_l[ml0] = 0.0f;
                        part_m[ml1] = -INFINITY; part_l[ml1] = 0.0f;
                    }
                    return;
                }

                const int n_pos = q_pos + 1;
                const int chunk_sz = (n_pos + sp - 1) / sp;
                const int sp_start = s_idx * chunk_sz;
                const int sp_end = sycl::min(sp_start + chunk_sz, n_pos);
                if (sp_start >= sp_end) {
                    if (lane == 0) {
                        part_m[ml0] = -INFINITY; part_l[ml0] = 0.0f;
                        part_m[ml1] = -INFINITY; part_l[ml1] = 0.0f;
                    }
                    return;
                }

                const auto q0v = *reinterpret_cast<const sycl::float4*>(q_buf + (static_cast<size_t>(row) * n_head + h0) * 128 + 4 * lane) * scale;
                const auto q1v = *reinterpret_cast<const sycl::float4*>(q_buf + (static_cast<size_t>(row) * n_head + h1) * 128 + 4 * lane) * scale;
                sycl::float4 a0(0.0f), a1(0.0f);
                float m0 = -INFINITY, l0 = 0.0f;
                float m1 = -INFINITY, l1 = 0.0f;

                float* sk = s_k.template get_multi_ptr<sycl::access::decorated::no>().get();
                float* sv = s_v.template get_multi_ptr<sycl::access::decorated::no>().get();

                for (int pb = sp_start; pb < sp_end; pb += kTileP) {
                    const int tn = sycl::min(kTileP, sp_end - pb);
#pragma unroll
                    for (int sub = 0; sub < 2; ++sub) {
                        const int tp = sub * kWarps + warp;
                        if (tp < tn) {
                            const int abs_k = pb + tp;
                            const int pg_idx = abs_k / page_size;
                            const int pg_off = abs_k % page_size;
                            const int32_t phys_pg = d_page_tables[static_cast<size_t>(slot_id) * max_pages_per_slot + pg_idx];
                            const size_t phys_tok = static_cast<size_t>(phys_pg) * static_cast<size_t>(page_size) + static_cast<size_t>(pg_off);
                            sycl::float4 kf, vf;
                            kv_load_vec4<FMT>(cache_k, cache_v, phys_tok, kvh, n_kv, head_dim, lane, kf, vf);
                            *reinterpret_cast<sycl::float4*>(sk + tp * 128 + 4 * lane) = kf;
                            *reinterpret_cast<sycl::float4*>(sv + tp * 128 + 4 * lane) = vf;
                        }
                    }
                    it.barrier(sycl::access::fence_space::local_space);

                    for (int tp = 0; tp < tn; ++tp) {
                        const sycl::float4 kf = *reinterpret_cast<const sycl::float4*>(sk + tp * 128 + 4 * lane);
                        const sycl::float4 vf = *reinterpret_cast<const sycl::float4*>(sv + tp * 128 + 4 * lane);
                        constexpr float kLog2E = 1.4426950408889634f;

                        const float d0 = sycl::fma(q0v.x(), kf.x(), sycl::fma(q0v.y(), kf.y(), sycl::fma(q0v.z(), kf.z(), q0v.w() * kf.w())));
                        const float s0 = sg32_sum(sg, d0);
                        if (s0 > m0) {
                            const float c = (m0 > -INFINITY) ? sycl::native::exp2((m0 - s0) * kLog2E) : 0.0f;
                            l0 = l0 * c + 1.0f; m0 = s0; a0 = a0 * c + vf;
                        } else {
                            const float e = sycl::native::exp2((s0 - m0) * kLog2E);
                            l0 += e; a0 += vf * e;
                        }

                        const float d1 = sycl::fma(q1v.x(), kf.x(), sycl::fma(q1v.y(), kf.y(), sycl::fma(q1v.z(), kf.z(), q1v.w() * kf.w())));
                        const float s1 = sg32_sum(sg, d1);
                        if (s1 > m1) {
                            const float c = (m1 > -INFINITY) ? sycl::native::exp2((m1 - s1) * kLog2E) : 0.0f;
                            l1 = l1 * c + 1.0f; m1 = s1; a1 = a1 * c + vf;
                        } else {
                            const float e = sycl::native::exp2((s1 - m1) * kLog2E);
                            l1 += e; a1 += vf * e;
                        }
                    }
                    it.barrier(sycl::access::fence_space::local_space);
                }

                if (lane == 0) {
                    part_m[ml0] = m0; part_l[ml0] = l0;
                    part_m[ml1] = m1; part_l[ml1] = l1;
                }
                *reinterpret_cast<sycl::float4*>(part_o + ml0 * 128 + 4 * lane) = a0;
                *reinterpret_cast<sycl::float4*>(part_o + ml1 * 128 + 4 * lane) = a1;
            });
    });
    launch_gqa_split_reduce_impl(q, part_o, part_m, part_l, out, B, n_head, head_dim, sp, attn_gate, fused_out_q8_1);
}

void launch_gqa_paged_batched_decode(sycl::queue& q, KvCacheFmt fmt,
                                     const float* q_buf, const void* cache_k, const void* cache_v,
                                     const float* attn_gate, float* out,
                                     const int32_t* d_slot_ids, const int32_t* d_slot_pos,
                                     const int32_t* d_page_tables, int max_pages_per_slot, int page_size,
                                     int B, int n_head, int n_kv, int head_dim,
                                     int sw_win, int swa_cap, float scale,
                                     Q81BlockRaw* fused_out_q8_1,
                                     float* part_o, float* part_m, float* part_l,
                                     int num_splits) {
    if (B <= 0) return;
    if (part_o != nullptr && part_m != nullptr && part_l != nullptr &&
        sw_win == 0 && swa_cap == 0 && B <= 64 && num_splits > 1) {
        switch (fmt) {
            case KvCacheFmt::Q8_0:  launch_gqa_paged_split_impl<KvCacheFmt::Q8_0>(q, q_buf, cache_k, cache_v, attn_gate, out, part_o, part_m, part_l, d_slot_ids, d_slot_pos, d_page_tables, max_pages_per_slot, page_size, B, n_head, n_kv, head_dim, scale, num_splits, fused_out_q8_1); return;
            case KvCacheFmt::Q5_0:  launch_gqa_paged_split_impl<KvCacheFmt::Q5_0>(q, q_buf, cache_k, cache_v, attn_gate, out, part_o, part_m, part_l, d_slot_ids, d_slot_pos, d_page_tables, max_pages_per_slot, page_size, B, n_head, n_kv, head_dim, scale, num_splits, fused_out_q8_1); return;
            case KvCacheFmt::Q4_0:  launch_gqa_paged_split_impl<KvCacheFmt::Q4_0>(q, q_buf, cache_k, cache_v, attn_gate, out, part_o, part_m, part_l, d_slot_ids, d_slot_pos, d_page_tables, max_pages_per_slot, page_size, B, n_head, n_kv, head_dim, scale, num_splits, fused_out_q8_1); return;
            case KvCacheFmt::Q4_1:  launch_gqa_paged_split_impl<KvCacheFmt::Q4_1>(q, q_buf, cache_k, cache_v, attn_gate, out, part_o, part_m, part_l, d_slot_ids, d_slot_pos, d_page_tables, max_pages_per_slot, page_size, B, n_head, n_kv, head_dim, scale, num_splits, fused_out_q8_1); return;
            case KvCacheFmt::NvFp4: launch_gqa_paged_split_impl<KvCacheFmt::NvFp4>(q, q_buf, cache_k, cache_v, attn_gate, out, part_o, part_m, part_l, d_slot_ids, d_slot_pos, d_page_tables, max_pages_per_slot, page_size, B, n_head, n_kv, head_dim, scale, num_splits, fused_out_q8_1); return;
            default:                launch_gqa_paged_split_impl<KvCacheFmt::Fp16>(q, q_buf, cache_k, cache_v, attn_gate, out, part_o, part_m, part_l, d_slot_ids, d_slot_pos, d_page_tables, max_pages_per_slot, page_size, B, n_head, n_kv, head_dim, scale, num_splits, fused_out_q8_1); return;
        }
    }
    switch (fmt) {
        case KvCacheFmt::Q8_0:  launch_gqa_paged_batched_impl<KvCacheFmt::Q8_0>(q, q_buf, cache_k, cache_v, attn_gate, out, d_slot_ids, d_slot_pos, d_page_tables, max_pages_per_slot, page_size, B, n_head, n_kv, head_dim, sw_win, swa_cap, scale, fused_out_q8_1); break;
        case KvCacheFmt::Q5_0:  launch_gqa_paged_batched_impl<KvCacheFmt::Q5_0>(q, q_buf, cache_k, cache_v, attn_gate, out, d_slot_ids, d_slot_pos, d_page_tables, max_pages_per_slot, page_size, B, n_head, n_kv, head_dim, sw_win, swa_cap, scale, fused_out_q8_1); break;
        case KvCacheFmt::Q4_0:  launch_gqa_paged_batched_impl<KvCacheFmt::Q4_0>(q, q_buf, cache_k, cache_v, attn_gate, out, d_slot_ids, d_slot_pos, d_page_tables, max_pages_per_slot, page_size, B, n_head, n_kv, head_dim, sw_win, swa_cap, scale, fused_out_q8_1); break;
        case KvCacheFmt::Q4_1:  launch_gqa_paged_batched_impl<KvCacheFmt::Q4_1>(q, q_buf, cache_k, cache_v, attn_gate, out, d_slot_ids, d_slot_pos, d_page_tables, max_pages_per_slot, page_size, B, n_head, n_kv, head_dim, sw_win, swa_cap, scale, fused_out_q8_1); break;
        case KvCacheFmt::NvFp4: launch_gqa_paged_batched_impl<KvCacheFmt::NvFp4>(q, q_buf, cache_k, cache_v, attn_gate, out, d_slot_ids, d_slot_pos, d_page_tables, max_pages_per_slot, page_size, B, n_head, n_kv, head_dim, sw_win, swa_cap, scale, fused_out_q8_1); break;
        default:                launch_gqa_paged_batched_impl<KvCacheFmt::Fp16>(q, q_buf, cache_k, cache_v, attn_gate, out, d_slot_ids, d_slot_pos, d_page_tables, max_pages_per_slot, page_size, B, n_head, n_kv, head_dim, sw_win, swa_cap, scale, fused_out_q8_1); break;
    }
}

// ============================================================================
// DFlash-2 Mask Fill, Dynamic 2-Tap Grouped Conv, & Exact 32-Lane Selector Chain15
// ============================================================================

void launch_fill_mask_rows(sycl::queue& q, float* df_x, const float* df_mask_emb, int M, int H) {
    if (M <= 1 || H <= 0) return;
    constexpr size_t kWg = 256;
    const size_t gs = ((static_cast<size_t>(H) + kWg - 1) / kWg) * kWg;
    q.parallel_for<KFillMaskRows>(sycl::nd_range<1>(gs, kWg), [=](sycl::nd_item<1> it) {
        const int c = static_cast<int>(it.get_global_id(0));
        if (c >= H) return;
        const float mv = df_mask_emb[c];
        for (int r = 1; r < M; ++r) {
            df_x[static_cast<size_t>(r) * static_cast<size_t>(H) + c] = mv;
        }
    });
}

void launch_dflash_conv_q8_1(sycl::queue& q, const float* x, const float* delta, const float* base,
                             float* out_f32, Q81BlockRaw* out_q8_1, int rows, int H, int side) {
    if (rows <= 0 || H <= 0) return;
    constexpr int kWarps = 8;
    constexpr int kWg = kWarps * 32;
    const int n_blks = H >> 5;
    // The quantization blocks are independent. Let each workgroup handle
    // eight blocks of a row instead of serializing all 208 in the same group.
    const int parts = H == 6656 && rows == 16 && out_q8_1 && !out_f32 &&
                      sycl_rt::device_info(sycl_rt::current_device()).is_bmg ? 26 : 1;
    q.parallel_for<KDflashConvQ81>(sycl::nd_range<1>(static_cast<size_t>(rows) * kWg * parts, kWg),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
            auto sg = it.get_sub_group();
            const int group = it.get_group_linear_id();
            const int b = group / parts;
            const int tid = static_cast<int>(it.get_local_id(0));
            const int warp = tid >> 5;
            const int lane = tid & 31;
            const size_t row_off = static_cast<size_t>(b) * H;
            const float* delta_b = delta + static_cast<size_t>(b) * 1664 + side * 832;
            const float* bk_cur = base + side * 2 * H;
            const float* bk_prev = bk_cur + H;
            const bool emit_q8 = (out_q8_1 != nullptr && (H & 31) == 0);

            for (int blk = (group % parts) * kWarps + warp; blk < n_blks; blk += parts * kWarps) {
                const int c = (blk << 5) + lane;
                const int g = c >> 4;
                const float a = (bk_cur[c] + delta_b[g]) * x[row_off + c];
                const float p = (b == 0) ? 0.0f : ((bk_prev[c] + delta_b[416 + g]) * x[row_off - H + c]);
                const float v = a + p;
                if (out_f32 != nullptr) out_f32[row_off + c] = v;
                if (emit_q8) q81_quant_sg32_write(sg, v, lane, out_q8_1 + static_cast<size_t>(b) * n_blks + blk);
            }
        });
}

// Preserve the eight subgroup sums and both the residual and
// normalization order. Reuse the updated residual in registers.
class KBmgDraftConvNorm;
static void launch_bmg_draft_conv_norm(sycl::queue& q, float* res, const float* branch, const float* delta,
                                        const float* base, const float* norm_w, float* out, Q81BlockRaw* q8,
                                        int rows, int side, float eps, int first) {
    constexpr int H = 6656, WG = 256, Count = H / WG;
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> sums(8, h);
        h.parallel_for<KBmgDraftConvNorm>(sycl::nd_range<1>(static_cast<size_t>(rows) * WG, WG),
#if GLIMMER_HAVE_GRF_PROP
            sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<256>},
#endif
            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
                const auto sg = it.get_sub_group();
                const int tid = it.get_local_linear_id();
                const int row = it.get_group_linear_id();
                const int lane = tid & 31, warp = tid >> 5;
                const float* coeff = delta + row * 1664 + side * 832;
                const float* w = base + side * 2 * H;
                float tmp[Count], old[Count], weight[Count];
#pragma unroll
                for (int j = 0; j < Count; ++j) {
                    const int c = tid + j * WG;
                    old[j] = res[row * H + c];
                }
                float ss = 0.0f;
#pragma unroll
                for (int j = 0; j < Count; ++j) {
                    const int c = tid + j * WG;
                    const int i = row * H + c;
                    const float a = (w[c] + coeff[c / 16]) * branch[i];
                    const float p = row ? (w[H + c] + coeff[416 + c / 16]) * branch[i - H] : 0.0f;
                    const float v = old[j] + (a + p);
                    tmp[j] = v;
                    res[i] = v;
                    ss = sycl::fma(v, v, ss);
                }
                if (row < first) return;
                // Load the scale after consuming old[] to keep the two vectors' live ranges disjoint.
#pragma unroll
                for (int j = 0; j < Count; ++j) weight[j] = norm_w[tid + j * WG];
                ss = sg32_sum(sg, ss);
                if (lane == 0) sums[warp] = ss;
                it.barrier(sycl::access::fence_space::local_space);
                if (warp == 0) {
                    float sum = lane < 8 ? sums[lane] : 0.0f;
                    sum = sg32_sum(sg, sum);
                    if (lane == 0) sums[0] = sycl::rsqrt(sum / H + eps);
                }
                it.barrier(sycl::access::fence_space::local_space);
                const float inv = sums[0];
#pragma unroll
                for (int j = 0; j < Count; ++j) {
                    const int c = tid + j * WG;
                    out[(row - first) * H + c] = tmp[j] * inv * weight[j];
                }
            });
    });
    if (q8) launch_quantize_q8_1_sg32(q, out, q8, (rows - first) * H);
}

void launch_dflash_conv_add_rmsnorm_q8_1(sycl::queue& q, float* res_io, const float* branch,
                                         const float* delta, const float* base, const float* norm_w,
                                         float* out_norm, Q81BlockRaw* out_q8_1,
                                         int rows, int H, int side, float eps, int norm_row_start) {
    if (rows <= 0 || H <= 0) return;
    if (rows == 16 && H == 6656 && side == 1 && norm_w && out_norm &&
        (norm_row_start == 0 || norm_row_start == 1) && sycl_rt::device_info(sycl_rt::current_device()).is_bmg) {
        launch_bmg_draft_conv_norm(q, res_io, branch, delta, base, norm_w, out_norm, out_q8_1,
                                   rows, side, eps, norm_row_start);
        return;
    }
    constexpr int kWarps = 8;
    constexpr int kWg = kWarps * 32;
    const int n_blks = H >> 5;
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> wsum(kWarps, h);
        h.parallel_for<KDflashConvAddRmsNormQ81>(sycl::nd_range<1>(static_cast<size_t>(rows) * kWg, kWg),
            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
                auto sg = it.get_sub_group();
                const int b = static_cast<int>(it.get_group(0));
                const int tid = static_cast<int>(it.get_local_id(0));
                const int warp = tid >> 5;
                const int lane = tid & 31;
                const size_t row_off = static_cast<size_t>(b) * H;
                const float* delta_b = delta + static_cast<size_t>(b) * 1664 + side * 832;
                const float* bk_cur = base + side * 2 * H;
                const float* bk_prev = bk_cur + H;
                const bool do_norm = (norm_w != nullptr && b >= norm_row_start);

                float sq_sum = 0.0f;
                for (int blk = warp; blk < n_blks; blk += kWarps) {
                    const int c = (blk << 5) + lane;
                    const int g = c >> 4;
                    const float a = (bk_cur[c] + delta_b[g]) * branch[row_off + c];
                    const float p = (b == 0) ? 0.0f : ((bk_prev[c] + delta_b[416 + g]) * branch[row_off - H + c]);
                    const float u = res_io[row_off + c] + (a + p);
                    res_io[row_off + c] = u;
                    if (do_norm) sq_sum = sycl::fma(u, u, sq_sum);
                }
                if (!do_norm) return;

                sq_sum = sg32_sum(sg, sq_sum);
                if (lane == 0) wsum[warp] = sq_sum;
                it.barrier(sycl::access::fence_space::local_space);
                if (warp == 0) {
                    float tot = (lane < kWarps) ? wsum[lane] : 0.0f;
                    tot = sg32_sum(sg, tot);
                    if (lane == 0) wsum[0] = sycl::rsqrt(tot / static_cast<float>(H) + eps);
                }
                it.barrier(sycl::access::fence_space::local_space);
                const float inv = wsum[0];

                const int out_b = b - norm_row_start;
                const size_t out_row_off = static_cast<size_t>(out_b) * H;
                const bool emit_q8 = (out_q8_1 != nullptr && (H & 31) == 0);
                for (int blk = warp; blk < n_blks; blk += kWarps) {
                    const int c = (blk << 5) + lane;
                    const float v = res_io[row_off + c] * inv * norm_w[c];
                    if (out_norm != nullptr) out_norm[out_row_off + c] = v;
                    if (emit_q8) q81_quant_sg32_write(sg, v, lane, out_q8_1 + static_cast<size_t>(out_b) * n_blks + blk);
                }
            });
    });
}

void launch_dflash_selector_chain15(sycl::queue& q,
                                    const uint16_t* pred_cb_bf16, const uint16_t* succ_cb_bf16,
                                    const DraftCand* cand, const float* gate,
                                    int32_t* out_ids, float* out_cand_q, const int32_t* d_anchor,
                                    int rank, int vocab, const uint8_t* cand_cnt) {
    // 16 warps x 32 lanes = 512 threads (matches CUDA k_dflash_selector_chain15 & HostDFlashSelector bit-for-bit!)
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> s_scores(32, h);
        sycl::local_accessor<int32_t, 1> s_cand_id(32, h);
        sycl::local_accessor<uint8_t, 1> s_cand_real(32, h);
        h.parallel_for<KDflashSelectorChain15>(sycl::nd_range<1>(512, 512),
            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
                auto sg = it.get_sub_group();
                const int tid = static_cast<int>(it.get_local_id(0));
                const int warp = tid >> 5;
                const int lane = tid & 31;

                int32_t pred_id = *d_anchor;
                if (pred_id < 0 || pred_id >= vocab) pred_id = 0;
                if (warp == 0 && lane == 0) out_ids[0] = pred_id;

                for (int r = 0; r < 15; ++r) {
                    const int buf = (r & 1) * 16;
                    const int row_cnt = cand_cnt ? static_cast<int>(cand_cnt[r]) : 16;
                    const DraftCand succ = cand[r * 16 + warp];
                    const bool real_cand = (warp < row_cnt && succ.id >= 0 && succ.id < vocab && !sycl::isnan(succ.score));
                    float v = 0.0f;
                    if (real_cand) {
                        const uint16_t* p_row = pred_cb_bf16 + static_cast<size_t>(pred_id) * rank;
                        const uint16_t* s_row = succ_cb_bf16 + static_cast<size_t>(succ.id) * rank;
                        const float* g_row = gate + static_cast<size_t>(r) * rank;
                        for (int k = lane; k < rank; k += 32) {
                            const float a = bf16_bits_to_f32_dev(p_row[k]) * g_row[k];
                            v = sycl::fma(a, bf16_bits_to_f32_dev(s_row[k]), v);
                        }
                        v = sg32_sum(sg, v);
                    }
                    if (lane == 0) {
                        s_scores[buf + warp] = real_cand ? (succ.score + v) : -INFINITY;
                        s_cand_id[buf + warp] = real_cand ? succ.id : 0;
                        s_cand_real[buf + warp] = real_cand ? 1u : 0u;
                    }
                    it.barrier(sycl::access::fence_space::local_space);

                    const bool l_real = (lane < 16) && (s_cand_real[buf + lane] != 0u);
                    const float l_score = (lane < 16) ? s_scores[buf + lane] : -INFINITY;
                    const int l_id = (lane < 16) ? s_cand_id[buf + lane] : 0;
                    int bval = (l_real && !sycl::isnan(l_score)) ? 1 : 0;
                    float bv = bval ? l_score : -INFINITY;
                    int bi = bval ? lane : 0;
                    int bid = bval ? l_id : 0;
#pragma unroll
                    for (int off = 8; off > 0; off >>= 1) {
                        const int oval = sycl::permute_group_by_xor(sg, bval, static_cast<uint32_t>(off));
                        const float ov = sycl::permute_group_by_xor(sg, bv, static_cast<uint32_t>(off));
                        const int oi = sycl::permute_group_by_xor(sg, bi, static_cast<uint32_t>(off));
                        const int oid = sycl::permute_group_by_xor(sg, bid, static_cast<uint32_t>(off));
                        if (oval && (!bval || ov > bv || (ov == bv && oid < bid))) {
                            bval = oval; bv = ov; bi = oi; bid = oid;
                        }
                    }
                    const int win_valid = sycl::group_broadcast(sg, bval, 0);
                    int final_lane = sycl::group_broadcast(sg, bi, 0);
                    int final_id = sycl::group_broadcast(sg, bid, 0);
                    bool has_q = (win_valid != 0);
                    if (!win_valid) {
                        int first_real = l_real ? lane : 32;
#pragma unroll
                        for (int off = 8; off > 0; off >>= 1) {
                            first_real = sycl::min(first_real, sycl::permute_group_by_xor(sg, first_real, static_cast<uint32_t>(off)));
                        }
                        first_real = sycl::group_broadcast(sg, first_real, 0);
                        if (first_real < 16) {
                            final_lane = first_real;
                            final_id = s_cand_id[buf + first_real];
                            has_q = true;
                        } else {
                            final_lane = -1;
                            final_id = 0;
                            has_q = false;
                        }
                    }
                    const int safe_win_id = (has_q && final_id >= 0 && final_id < vocab) ? final_id : 0;
                    if (warp == 0) {
                        if (out_cand_q && lane < 16) {
                            out_cand_q[r * 16 + lane] = (has_q && lane == final_lane) ? 1.0f : 0.0f;
                        }
                        if (lane == 0) out_ids[r + 1] = safe_win_id;
                    }
                    pred_id = safe_win_id;
                }
            });
    });
}

// ============================================================================
// Logits Epilogue, Argmax, TopK-16, Sparse Penalties
// ============================================================================

void launch_softcap_scale(sycl::queue& q, float* logits, int64_t total, float scale, float softcap) {
    if (total <= 0) return;
    constexpr size_t kWg = 256;
    const size_t gs = ((static_cast<size_t>(total) + kWg - 1) / kWg) * kWg;
    q.parallel_for<KSoftcapScale>(sycl::nd_range<1>(gs, kWg), [=](sycl::nd_item<1> it) {
        const int64_t i = static_cast<int64_t>(it.get_global_id(0));
        if (i < total) logits[i] = glimmer_logit_epilogue(logits[i], scale, softcap);
    });
}

namespace {

template <bool APPLY_EPILOGUE, class Name>
void launch_argmax_s1(sycl::queue& q, const float* logits, DraftCand* part_scratch,
                      int T, int vocab, int splits, float scale, float softcap) {
    constexpr int kWg = 256;
    constexpr int kWarps = kWg / 32;
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> s_val(kWarps, h);
        sycl::local_accessor<int, 1> s_idx(kWarps, h);
        h.parallel_for<Name>(
            sycl::nd_range<2>({static_cast<size_t>(T), static_cast<size_t>(splits) * kWg}, {1, kWg}),
            [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(32)]] {
                auto sg = it.get_sub_group();
                const int row = static_cast<int>(it.get_group(0));
                const int sp = static_cast<int>(it.get_group(1));
                const int tid = static_cast<int>(it.get_local_id(1));
                const int lane = tid & 31;
                const int warp = tid >> 5;
                const float* lr = logits + static_cast<size_t>(row) * vocab;

                const int chunk = (vocab + splits - 1) / splits;
                const int s0 = sp * chunk;
                const int e0 = sycl::min(vocab, s0 + chunk);

                float best_v = -INFINITY;
                int best_i = 0x7fffffff;
                for (int i = s0 + tid; i < e0; i += kWg) {
                    const float v = APPLY_EPILOGUE ? glimmer_logit_epilogue(lr[i], scale, softcap) : lr[i];
                    if (!sycl::isnan(v) && (v > best_v || (v == best_v && i < best_i))) {
                        best_v = v; best_i = i;
                    }
                }
#pragma unroll
                for (int d = 16; d > 0; d >>= 1) {
                    const float ov = sycl::permute_group_by_xor(sg, best_v, static_cast<uint32_t>(d));
                    const int oi = sycl::permute_group_by_xor(sg, best_i, static_cast<uint32_t>(d));
                    if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
                }
                if (lane == 0) { s_val[warp] = best_v; s_idx[warp] = best_i; }
                it.barrier(sycl::access::fence_space::local_space);
                if (warp == 0) {
                    float fv = (lane < kWarps) ? s_val[lane] : -INFINITY;
                    int fi = (lane < kWarps) ? s_idx[lane] : 0x7fffffff;
#pragma unroll
                    for (int d = 4; d > 0; d >>= 1) {
                        const float ov = sycl::permute_group_by_xor(sg, fv, static_cast<uint32_t>(d));
                        const int oi = sycl::permute_group_by_xor(sg, fi, static_cast<uint32_t>(d));
                        if (ov > fv || (ov == fv && oi < fi)) { fv = ov; fi = oi; }
                    }
                    if (lane == 0) part_scratch[row * splits + sp] = DraftCand{fv, fi};
                }
            });
    });
}

void launch_argmax_s2(sycl::queue& q, const DraftCand* part_scratch, int32_t* out_ids, int T, int vocab, int splits) {
    q.parallel_for<KArgmaxS2>(sycl::nd_range<1>(static_cast<size_t>(T) * 32, 32),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
            auto sg = it.get_sub_group();
            const int row = static_cast<int>(it.get_group(0));
            const int lane = static_cast<int>(it.get_local_id(0));
            float fv = (lane < splits) ? part_scratch[row * splits + lane].score : -INFINITY;
            int fi = (lane < splits) ? part_scratch[row * splits + lane].id : 0x7fffffff;
#pragma unroll
            for (int d = 16; d > 0; d >>= 1) {
                const float ov = sycl::permute_group_by_xor(sg, fv, static_cast<uint32_t>(d));
                const int oi = sycl::permute_group_by_xor(sg, fi, static_cast<uint32_t>(d));
                if (ov > fv || (ov == fv && oi < fi)) { fv = ov; fi = oi; }
            }
            if (lane == 0) out_ids[row] = (fi >= 0 && fi < vocab) ? fi : 0;
        });
}

} // namespace

void launch_logits_epilogue_argmax(sycl::queue& q, const float* raw_logits, DraftCand* part_scratch,
                                   int32_t* out_ids, int T, int vocab, float scale, float softcap) {
    if (T <= 0 || vocab <= 0) return;
    const int splits = (T <= 4) ? 32 : 20;
    launch_argmax_s1<true, KLogitsEpilogueArgmaxS1>(q, raw_logits, part_scratch, T, vocab, splits, scale, softcap);
    launch_argmax_s2(q, part_scratch, out_ids, T, vocab, splits);
}

void launch_argmax_plain(sycl::queue& q, const float* logits, DraftCand* part_scratch,
                         int32_t* out_ids, int T, int vocab) {
    if (T <= 0 || vocab <= 0) return;
    const int splits = (T <= 4) ? 32 : 20;
    launch_argmax_s1<false, KArgmaxPlainS1>(q, logits, part_scratch, T, vocab, splits, 1.0f, 0.0f);
    launch_argmax_s2(q, part_scratch, out_ids, T, vocab, splits);
}

void launch_logits_epilogue_topk16(sycl::queue& q, const float* raw_logits,
                                   DraftCand* part_scratch, uint8_t* part_cnt_scratch,
                                   DraftCand* out_cands, uint8_t* out_cnt,
                                   int T, int vocab, float scale, float softcap) {
    if (T <= 0 || vocab <= 0) return;
    constexpr int kSplits = 16;
    constexpr int kWg = 256;
    constexpr int kWarps = 8;

    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<DraftCand, 1> w_cand(kWarps * 16, h);
        sycl::local_accessor<uint8_t, 1> w_cnt(kWarps, h);
        sycl::local_accessor<float, 1> s_lv(kWg, h);
        sycl::local_accessor<int, 1> s_li(kWg, h);
        h.parallel_for<KLogitsEpilogueTopk16S1>(
            sycl::nd_range<2>({static_cast<size_t>(T), static_cast<size_t>(kSplits) * kWg}, {1, kWg}),
            [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(32)]] {
                auto sg = it.get_sub_group();
                const int row = static_cast<int>(it.get_group(0));
                const int sp = static_cast<int>(it.get_group(1));
                const int tid = static_cast<int>(it.get_local_id(1));
                const int lane = tid & 31;
                const int warp = tid >> 5;
                const float* lr = raw_logits + static_cast<size_t>(row) * vocab;

                if (lane < 16) w_cand[warp * 16 + lane] = DraftCand{-INFINITY, 0};
                if (lane == 0) w_cnt[warp] = 0;
                sycl::group_barrier(sg);

                const int chunk = (vocab + kSplits - 1) / kSplits;
                const int s0 = sp * chunk;
                const int e0 = sycl::min(vocab, s0 + chunk);

                uint8_t cnt = 0;
                float thresh = -INFINITY;
                int last_id = 0;

                for (int base = s0; base < e0; base += kWg) {
                    const int i = base + tid;
                    const float v = (i < e0) ? glimmer_logit_epilogue(lr[i], scale, softcap) : -INFINITY;
                    const bool hit = (i < e0) && !sycl::isnan(v) && (cnt < 16 || v > thresh || (v == thresh && i < last_id));
                    const bool any_hit = sycl::any_of_group(sg, hit);
                    if (any_hit) {
                        s_lv[tid] = hit ? v : -INFINITY;
                        s_li[tid] = hit ? i : -1;
                        sycl::group_barrier(sg);
                        if (lane == 0) {
                            DraftCand* wc = w_cand.template get_multi_ptr<sycl::access::decorated::no>().get() + warp * 16;
                            for (int l = 0; l < 32; ++l) {
                                const int ci = s_li[warp * 32 + l];
                                if (ci < 0) continue;
                                const float cv = s_lv[warp * 32 + l];
                                const int cur_n = static_cast<int>(w_cnt[warp]);
                                if (cur_n == 16 && (cv < wc[15].score || (cv == wc[15].score && ci >= wc[15].id))) continue;
                                int pos = cur_n;
                                if (cur_n < 16) w_cnt[warp] = static_cast<uint8_t>(cur_n + 1);
                                else pos = 16;
                                while (pos > 0 && (cv > wc[pos - 1].score || (cv == wc[pos - 1].score && ci < wc[pos - 1].id))) {
                                    if (pos < 16) wc[pos] = wc[pos - 1];
                                    --pos;
                                }
                                if (pos < 16) wc[pos] = DraftCand{cv, ci};
                            }
                        }
                        sycl::group_barrier(sg);
                        cnt = static_cast<uint8_t>(sycl::group_broadcast(sg, static_cast<int>(w_cnt[warp]), 0));
                        if (cnt == 16) {
                            thresh = sycl::group_broadcast(sg, w_cand[warp * 16 + 15].score, 0);
                            last_id = sycl::group_broadcast(sg, w_cand[warp * 16 + 15].id, 0);
                        }
                    }
                }
                it.barrier(sycl::access::fence_space::local_space);

                if (warp == 0) {
                    const int my_cnt = (lane < kWarps) ? static_cast<int>(w_cnt[lane]) : 0;
                    int ptr = 0;
                    bool cur_valid = (lane < kWarps) && (ptr < my_cnt);
                    DraftCand cur = cur_valid ? w_cand[lane * 16] : DraftCand{-INFINITY, 0};
                    DraftCand* dst = part_scratch + (row * kSplits + sp) * 16;
                    uint8_t merged_cnt = 0;
                    for (int k = 0; k < 16; ++k) {
                        int bval = cur_valid ? 1 : 0;
                        float bv = cur.score;
                        int bi = cur.id;
                        int bw = lane;
#pragma unroll
                        for (int off = 4; off > 0; off >>= 1) {
                            const int oval = sycl::permute_group_by_xor(sg, bval, static_cast<uint32_t>(off));
                            const float ov = sycl::permute_group_by_xor(sg, bv, static_cast<uint32_t>(off));
                            const int oi = sycl::permute_group_by_xor(sg, bi, static_cast<uint32_t>(off));
                            const int ow = sycl::permute_group_by_xor(sg, bw, static_cast<uint32_t>(off));
                            if (oval && (!bval || ov > bv || (ov == bv && oi < bi))) {
                                bval = oval; bv = ov; bi = oi; bw = ow;
                            }
                        }
                        if (lane == 0) {
                            if (bval) { dst[k] = DraftCand{bv, bi}; ++merged_cnt; }
                            else { dst[k] = DraftCand{-INFINITY, 0}; }
                        }
                        if (bval && cur_valid && lane == bw) {
                            ++ptr;
                            cur_valid = (ptr < my_cnt);
                            cur = cur_valid ? w_cand[lane * 16 + ptr] : DraftCand{-INFINITY, 0};
                        }
                    }
                    if (lane == 0) part_cnt_scratch[row * kSplits + sp] = merged_cnt;
                }
            });
    });

    q.parallel_for<KTopk16S2>(sycl::nd_range<1>(static_cast<size_t>(T) * 32, 32),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
            auto sg = it.get_sub_group();
            const int row = static_cast<int>(it.get_group(0));
            const int lane = static_cast<int>(it.get_local_id(0));
            const int my_cnt = (lane < kSplits) ? static_cast<int>(part_cnt_scratch[row * kSplits + lane]) : 0;
            int ptr = 0;
            bool cur_valid = (lane < kSplits) && (ptr < my_cnt);
            DraftCand cur = cur_valid ? part_scratch[(row * kSplits + lane) * 16] : DraftCand{-INFINITY, 0};
            uint8_t valid_n = 0;
            for (int k = 0; k < 16; ++k) {
                int bval = cur_valid ? 1 : 0;
                float bv = cur.score;
                int bi = cur.id;
                int bw = lane;
#pragma unroll
                for (int off = 8; off > 0; off >>= 1) {
                    const int oval = sycl::permute_group_by_xor(sg, bval, static_cast<uint32_t>(off));
                    const float ov = sycl::permute_group_by_xor(sg, bv, static_cast<uint32_t>(off));
                    const int oi = sycl::permute_group_by_xor(sg, bi, static_cast<uint32_t>(off));
                    const int ow = sycl::permute_group_by_xor(sg, bw, static_cast<uint32_t>(off));
                    if (oval && (!bval || ov > bv || (ov == bv && oi < bi))) {
                        bval = oval; bv = ov; bi = oi; bw = ow;
                    }
                }
                if (lane == 0) {
                    const bool ok = (bval != 0 && bi >= 0 && bi < vocab && !sycl::isnan(bv));
                    out_cands[row * 16 + k] = ok ? DraftCand{bv, bi} : DraftCand{-INFINITY, 0};
                    if (ok) ++valid_n;
                }
                if (bval && cur_valid && lane == bw) {
                    ++ptr;
                    cur_valid = (ptr < my_cnt);
                    cur = cur_valid ? part_scratch[(row * kSplits + lane) * 16 + ptr] : DraftCand{-INFINITY, 0};
                }
            }
            if (lane == 0 && out_cnt) out_cnt[row] = valid_n;
        });
}

void launch_apply_penalties_sparse(sycl::queue& q, float* logits, int vocab,
                                   const int32_t* rows, const int32_t* ids, const int32_t* cnts,
                                   int n_entries, float pen_rep, float pen_freq, float pen_pres) {
    if (n_entries <= 0) return;
    constexpr size_t kWg = 256;
    const size_t gs = ((static_cast<size_t>(n_entries) + kWg - 1) / kWg) * kWg;
    q.parallel_for<KApplyPenaltiesSparse>(sycl::nd_range<1>(gs, kWg), [=](sycl::nd_item<1> it) {
        const int idx = static_cast<int>(it.get_global_id(0));
        if (idx >= n_entries) return;
        const int r = rows[idx];
        const int id = ids[idx];
        const int c = cnts[idx];
        if (id < 0 || id >= vocab || c <= 0) return;
        float& v = logits[static_cast<size_t>(r) * static_cast<size_t>(vocab) + id];
        if (pen_rep != 1.0f) {
            v = (v > 0.0f) ? (v / pen_rep) : (v * pen_rep);
        }
        v -= static_cast<float>(c) * pen_freq + pen_pres;
    });
}

} // namespace strata::glimmer::sycl_kernels
