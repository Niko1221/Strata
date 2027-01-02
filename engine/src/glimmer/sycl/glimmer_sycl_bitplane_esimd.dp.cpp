// engine/src/glimmer/sycl/glimmer_sycl_bitplane_esimd.dp.cpp
// Cleanroom Pure-ESIMD Xe2 Exact 2-Stage Bitplane LM Head for Q8_0 (8) and Q6_K (14).
// Uses contiguous 256-byte LSC es::block_load + INT8 XMX DPAS (8x16x32) Stage 1 + exact Stage 2 refiner.
// Mathematically exact greedy argmax over 202,048 vocab with ~2x less LM-head memory traffic and 0 B spill.

#include "glimmer_sycl_kernels.hpp"
#include "glimmer_sycl_tables.hpp"
#include "sycl_rt.hpp"

#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#if __has_include(<sycl/ext/intel/experimental/grf_size_properties.hpp>)
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#define STRATA_BP_GRF_PROPS 1
#else
#define STRATA_BP_GRF_PROPS 0
#endif

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>

namespace strata::glimmer::sycl_kernels {
namespace {

namespace es = sycl::ext::intel::esimd;
namespace xmx = sycl::ext::intel::esimd::xmx;

constexpr float kBoundSafety = 1.01f;
constexpr int kRhoGroups = SyclBitplaneHead::kRhoGroups;

inline int32_t float_to_ordered_i32(float f) {
    const int32_t i = sycl::bit_cast<int32_t>(f);
    return i >= 0 ? i : (i ^ 0x7fffffff);
}

inline float ordered_to_float_i32(int32_t o) {
    return sycl::bit_cast<float>(o >= 0 ? o : (o ^ 0x7fffffff));
}

inline uint32_t float_to_ordered_u32(float f) {
    return static_cast<uint32_t>(float_to_ordered_i32(f)) ^ 0x80000000u;
}

inline uint64_t pack_val_row_u64(float val, uint32_t row) {
    return (static_cast<uint64_t>(float_to_ordered_u32(val)) << 32) |
           static_cast<uint64_t>(0xFFFFFFFFu - row);
}

inline uint16_t f32_to_f16_round_up(float v) {
    if (!(v > 0.0f)) return 0u;
    if (v >= 65504.0f) return 0x7C00u;
    uint16_t h = sycl::bit_cast<uint16_t>(static_cast<sycl::half>(v));
    if (static_cast<float>(sycl::bit_cast<sycl::half>(h)) < v && h < 0x7BFFu) ++h;
    return h;
}

inline int decode_q6k_elem(const uint8_t* ql, const uint8_t* qh, int sub, int j) {
    const int n = sub >> 3;
    const int rem = sub & 7;
    const int l = (rem & 1) * 16 + j;
    const int qid = rem >> 1;
    const uint8_t* ql_n = ql + 64 * n;
    const uint8_t* qh_n = qh + 32 * n;
    uint8_t low4 = 0;
    if (qid == 0) low4 = ql_n[l] & 0x0Fu;
    else if (qid == 1) low4 = ql_n[l + 32] & 0x0Fu;
    else if (qid == 2) low4 = ql_n[l] >> 4;
    else low4 = ql_n[l + 32] >> 4;
    const uint8_t hi2 = (qh_n[l] >> (2 * qid)) & 0x03u;
    return static_cast<int>(low4 | (hi2 << 4)) - 32;
}

inline float exact_dot_q8_0_sg(sycl::sub_group sg, const uint8_t* row_ptr,
                               const Q81BlockRaw* xrow, int nb32, int lane) {
    float acc = 0.0f;
    for (int b = lane; b < nb32; b += 32) {
        const uint8_t* blk = row_ptr + static_cast<size_t>(b) * 34u;
        const float dw = f16_to_f32(rd_u16_le(blk));
        const int8_t* wq = reinterpret_cast<const int8_t*>(blk + 2);
        const Q81BlockRaw& xb = xrow[b];
        const float dx = f16_to_f32(xb.d_bits);
        int32_t dot = 0;
#pragma unroll
        for (int j = 0; j < 32; ++j) dot += static_cast<int32_t>(wq[j]) * static_cast<int32_t>(xb.qs[j]);
        acc += (dw * dx) * static_cast<float>(dot);
    }
    return sycl::reduce_over_group(sg, acc, sycl::plus<float>());
}

inline float exact_dot_q6_k_sg(sycl::sub_group sg, const uint8_t* base_w,
                               size_t row, int nsb, const Q81BlockRaw* xrow, int lane) {
    float acc = 0.0f;
    const int nb32 = nsb * 8;
    for (int b = lane; b < nb32; b += 32) {
        const int sb = b >> 3;
        const int g32 = b & 7;
        const int sub0 = 2 * g32;
        const int sub1 = sub0 + 1;
        const uint8_t* blk = base_w + (row * static_cast<size_t>(nsb) + static_cast<size_t>(sb)) * 210u;
        const uint8_t* ql = blk;
        const uint8_t* qh = blk + 128u;
        const int8_t sc0 = reinterpret_cast<const int8_t*>(blk + 192u)[sub0];
        const int8_t sc1 = reinterpret_cast<const int8_t*>(blk + 192u)[sub1];
        const float d_all = f16_to_f32(rd_u16_le(blk + 208));
        const Q81BlockRaw& xb = xrow[b];
        const float dx = f16_to_f32(xb.d_bits);
        int32_t dot0 = 0, dot1 = 0;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            dot0 += decode_q6k_elem(ql, qh, sub0, j) * static_cast<int32_t>(xb.qs[j]);
            dot1 += decode_q6k_elem(ql, qh, sub1, j) * static_cast<int32_t>(xb.qs[16 + j]);
        }
        acc += (d_all * dx) * (static_cast<float>(sc0) * static_cast<float>(dot0) +
                               static_cast<float>(sc1) * static_cast<float>(dot1));
    }
    return sycl::reduce_over_group(sg, acc, sycl::plus<float>());
}

SYCL_ESIMD_FUNCTION ESIMD_INLINE es::simd<int, 128> bp_dpas_s8(es::simd<uint32_t, 128> b, es::simd<int, 64> a) {
    es::simd<int, 128> bi = b.template bit_cast_view<int>();
    return xmx::dpas<8, 8, int, int, int, int, xmx::dpas_argument_type::s8, xmx::dpas_argument_type::s8>(
        es::simd<int, 128>(0), bi, a);
}

template <bool IS_Q8, int NT> class KBpStage1Esimd;
class KBpRepackQ8;
class KBpRepackQ6;
class KBpPrepX;
class KBpSeed;
class KBpStage2;
class KBpFinish;

template <bool IS_Q8, int NT>
void launch_bp_stage1(sycl::queue& q,
                      const uint32_t* hi_tiled, const uint16_t* d_tiled, const uint16_t* rho_sb,
                      const Q81BlockRaw* acts, const float* x_norm_sb, const float* x_sum,
                      int n_tiles, int nb32, int n_out, int T,
                      float* d_tile_hi, float* d_tile_lo, float* d_tile_val, uint32_t* d_tile_row) {
    static_assert(NT == 1 || NT == 4 || NT == 8 || NT == 16);
    constexpr int kChunk = (NT >= 8) ? 8 : NT;
    constexpr int WG = 32;
    const size_t n_wgs = (static_cast<size_t>(n_tiles) + WG - 1u) / WG;
#if STRATA_BP_GRF_PROPS
    auto props = sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<128>};
#endif
    q.parallel_for<KBpStage1Esimd<IS_Q8, NT>>(
        sycl::nd_range<1>(n_wgs * WG, WG),
#if STRATA_BP_GRF_PROPS
        props,
#endif
        [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
            const int tile = static_cast<int>(it.get_global_id(0));
            if (tile >= n_tiles) return;

            const int base_row = tile * 16;
            const es::simd<uint32_t, 16> rows(static_cast<uint32_t>(base_row), 1u);
            const auto valid = rows < static_cast<uint32_t>(n_out);

            es::simd<float, 16> acc[NT];
#pragma unroll
            for (int t = 0; t < NT; ++t) acc[t] = 0.0f;

            const size_t tile_blk_base = static_cast<size_t>(tile) * static_cast<size_t>(nb32);
            const uint32_t* hi_ptr = hi_tiled + tile_blk_base * 64u;
            const uint16_t* d_ptr = d_tiled + tile_blk_base * 16u;

            for (int b = 0; b < nb32; ++b) {
                es::simd<uint32_t, 64> hp = es::block_load<uint32_t, 64>(hi_ptr + static_cast<size_t>(b) * 64u);
                es::simd<uint16_t, 16> dh = es::block_load<uint16_t, 16>(d_ptr + static_cast<size_t>(b) * 16u);
                es::simd<sycl::half, 16> dh_h = dh.template bit_cast_view<sycl::half>();
                es::simd<float, 16> dw = dh_h;

                es::simd<uint32_t, 128> bw;
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    es::simd<uint32_t, 16> p = hp.template select<16, 1>(c * 16);
                    es::simd<uint32_t, 16> p_sh = p << 4;
                    es::simd<int8_t, 64> p_lo_i8 = p_sh.template bit_cast_view<int8_t>();
                    es::simd<int8_t, 64> p_hi_i8 = p.template bit_cast_view<int8_t>();
                    es::simd<int8_t, 64> b_lo = p_lo_i8 >> 4;
                    es::simd<int8_t, 64> b_hi = p_hi_i8 >> 4;
                    bw.template select<16, 1>((2 * c + 0) * 16) = b_lo.template bit_cast_view<uint32_t>();
                    bw.template select<16, 1>((2 * c + 1) * 16) = b_hi.template bit_cast_view<uint32_t>();
                }

#pragma unroll
                for (int t0 = 0; t0 < NT; t0 += 8) {
                    if (t0 >= T) break;
                    es::simd<int, 64> aw = 0;
                    float act_d[8] = {};
                    float act_s[8] = {};
#pragma unroll
                    for (int e = 0; e < kChunk; ++e) {
                        const int tok = t0 + e;
                        if (tok < T) {
                            const uint8_t* raw = reinterpret_cast<const uint8_t*>(acts + static_cast<size_t>(tok) * nb32 + b);
                            aw.template select<8, 1>(e * 8) = es::block_load<int, 8>(reinterpret_cast<const int*>(raw + 4));
                            act_d[e] = static_cast<float>(*reinterpret_cast<const sycl::half*>(raw));
                            if constexpr (IS_Q8) act_s[e] = x_sum[static_cast<size_t>(tok) * nb32 + b];
                        }
                    }
                    es::simd<int, 128> dots = bp_dpas_s8(bw, aw);
#pragma unroll
                    for (int e = 0; e < kChunk; ++e) {
                        const int tok = t0 + e;
                        if (tok < T) {
                            es::simd<float, 16> di = dots.template select<16, 1>(e * 16);
                            if constexpr (IS_Q8) {
                                acc[tok] += dw * ((16.0f * act_d[e]) * di + 8.0f * act_s[e]);
                            } else {
                                acc[tok] += (dw * act_d[e]) * di;
                            }
                        }
                    }
                }
            }

            es::simd<float, 16> rho_v[kRhoGroups];
            const uint16_t* rho_ptr = rho_sb + static_cast<size_t>(tile) * kRhoGroups * 16u;
#pragma unroll
            for (int g = 0; g < kRhoGroups; ++g) {
                es::simd<uint16_t, 16> rh = es::block_load<uint16_t, 16>(rho_ptr + g * 16);
                es::simd<sycl::half, 16> rh_h = rh.template bit_cast_view<sycl::half>();
                rho_v[g] = rh_h;
            }

#pragma unroll
            for (int t = 0; t < NT; ++t) {
                if (t >= T) break;
                es::simd<float, 16> rad = 0.0f;
                const float* xn = x_norm_sb + static_cast<size_t>(t) * kRhoGroups;
#pragma unroll
                for (int g = 0; g < kRhoGroups; ++g) rad += rho_v[g] * xn[g];
                es::simd<float, 16> val = acc[t];
                es::simd<float, 16> lo = val - rad;
                es::simd<float, 16> hi = val + rad;
                val.merge(-1e30f, !valid);
                lo.merge(-1e30f, !valid);
                hi.merge(-1e30f, !valid);

                const float tile_hi = es::hmax<float>(hi);
                const float tile_lo = es::hmax<float>(lo);
                const float tile_val = es::hmax<float>(val);
                int best_lane = 0;
#pragma unroll
                for (int r = 15; r >= 0; --r) {
                    if (val[r] == tile_val) best_lane = r;
                }
                const size_t idx = static_cast<size_t>(t) * n_tiles + tile;
                d_tile_hi[idx] = tile_hi;
                d_tile_lo[idx] = tile_lo;
                d_tile_val[idx] = tile_val;
                d_tile_row[idx] = static_cast<uint32_t>(base_row + best_lane);
            }
        });
}

void launch_repack_q8(sycl::queue& q, const uint8_t* src, uint32_t* hi_tiled, uint16_t* d_tiled,
                      uint16_t* rho_sb, int K, int N) {
    const int n_tiles = (N + 15) / 16;
    const int nb = K / 32;
    const int bpg = nb / kRhoGroups;
    const size_t total = static_cast<size_t>(n_tiles) * 16u;
    const size_t grid = (total + 255u) / 256u * 256u;
    q.parallel_for<KBpRepackQ8>(sycl::nd_range<1>(grid, 256), [=](sycl::nd_item<1> it) {
        const size_t gid = it.get_global_id(0);
        const int tile = static_cast<int>(gid >> 4);
        const int r = static_cast<int>(gid & 15u);
        if (tile >= n_tiles) return;
        const int row = tile * 16 + r;
        const bool valid = row < N;
        const uint8_t* rsrc = valid ? (src + static_cast<size_t>(row) * static_cast<size_t>(nb) * 34u) : nullptr;
        for (int grp = 0; grp < kRhoGroups; ++grp) {
            double err_sq = 0.0;
            const int b0 = grp * bpg;
            const int b1 = b0 + bpg;
            for (int b = b0; b < b1; ++b) {
                const size_t tb = static_cast<size_t>(tile) * static_cast<size_t>(nb) + static_cast<size_t>(b);
                if (!valid) {
                    d_tiled[tb * 16u + r] = 0u;
#pragma unroll
                    for (int c = 0; c < 4; ++c) hi_tiled[(tb * 4u + c) * 16u + r] = 0u;
                    continue;
                }
                const uint8_t* blk = rsrc + static_cast<size_t>(b) * 34u;
                const uint16_t d_bits = rd_u16_le(blk);
                d_tiled[tb * 16u + r] = d_bits;
                const float d = f16_to_f32(d_bits);
                const int8_t* qs = reinterpret_cast<const int8_t*>(blk + 2);
                int lsq = 0;
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    uint32_t packed = 0u;
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const int8_t v_lo = qs[c * 8 + j];
                        const int8_t v_hi = qs[c * 8 + 4 + j];
                        const uint32_t q_lo = static_cast<uint32_t>(v_lo >> 4) & 0xFu;
                        const uint32_t q_hi = static_cast<uint32_t>(v_hi >> 4) & 0xFu;
                        packed |= (q_lo | (q_hi << 4)) << (8 * j);
                        const int c_lo = (static_cast<int>(v_lo) & 15) - 8;
                        const int c_hi = (static_cast<int>(v_hi) & 15) - 8;
                        lsq += c_lo * c_lo + c_hi * c_hi;
                    }
                    hi_tiled[(tb * 4u + c) * 16u + r] = packed;
                }
                err_sq += static_cast<double>(d) * static_cast<double>(d) * static_cast<double>(lsq);
            }
            rho_sb[(static_cast<size_t>(tile) * kRhoGroups + grp) * 16u + r] =
                valid ? f32_to_f16_round_up(static_cast<float>(sycl::sqrt(err_sq)) * kBoundSafety) : 0u;
        }
    });
}

void launch_repack_q6(sycl::queue& q, const uint8_t* src, uint32_t* hi_tiled, uint16_t* d_tiled,
                      uint16_t* rho_sb, int K, int N) {
    const int n_tiles = (N + 15) / 16;
    const int nb = K / 32;
    const int nsb = K / 256;
    const int bpg = nb / kRhoGroups;
    const size_t total = static_cast<size_t>(n_tiles) * 16u;
    const size_t grid = (total + 255u) / 256u * 256u;
#if STRATA_BP_GRF_PROPS
    auto props = sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<256>};
    q.parallel_for<KBpRepackQ6>(sycl::nd_range<1>(grid, 256), props, [=](sycl::nd_item<1> it) {
#else
    q.parallel_for<KBpRepackQ6>(sycl::nd_range<1>(grid, 256), [=](sycl::nd_item<1> it) {
#endif
        const size_t gid = it.get_global_id(0);
        const int tile = static_cast<int>(gid >> 4);
        const int r = static_cast<int>(gid & 15u);
        if (tile >= n_tiles) return;
        const int row = tile * 16 + r;
        const bool valid = row < N;
        for (int grp = 0; grp < kRhoGroups; ++grp) {
            double err_sq = 0.0;
            const int b0 = grp * bpg;
            const int b1 = b0 + bpg;
            for (int b = b0; b < b1; ++b) {
                const size_t tb = static_cast<size_t>(tile) * static_cast<size_t>(nb) + static_cast<size_t>(b);
                if (!valid) {
                    d_tiled[tb * 16u + r] = 0u;
#pragma unroll
                    for (int c = 0; c < 4; ++c) hi_tiled[(tb * 4u + c) * 16u + r] = 0u;
                    continue;
                }
                const int sb = b >> 3;
                const int g32 = b & 7;
                const int sub0 = 2 * g32;
                const int sub1 = sub0 + 1;
                const uint8_t* blk = src + (static_cast<size_t>(row) * static_cast<size_t>(nsb) + static_cast<size_t>(sb)) * 210u;
                const uint8_t* ql = blk;
                const uint8_t* qh = blk + 128u;
                const int8_t sc0 = reinterpret_cast<const int8_t*>(blk + 192u)[sub0];
                const int8_t sc1 = reinterpret_cast<const int8_t*>(blk + 192u)[sub1];
                const float d_all = f16_to_f32(rd_u16_le(blk + 208));
                const float ds0 = d_all * static_cast<float>(sc0);
                const float ds1 = d_all * static_cast<float>(sc1);
                float w[32];
                float mn = 0.0f, mx = 0.0f;
#pragma unroll
                for (int j = 0; j < 16; ++j) {
                    const float v0 = ds0 * static_cast<float>(decode_q6k_elem(ql, qh, sub0, j));
                    const float v1 = ds1 * static_cast<float>(decode_q6k_elem(ql, qh, sub1, j));
                    w[j] = v0;
                    w[16 + j] = v1;
                    mn = sycl::fmin(mn, sycl::fmin(v0, v1));
                    mx = sycl::fmax(mx, sycl::fmax(v0, v1));
                }
                const float d32 = sycl::fmax(-mn / 8.0f, mx / 7.0f);
                const sycl::half d_h = static_cast<sycl::half>(d32);
                const float d_q = static_cast<float>(d_h);
                d_tiled[tb * 16u + r] = sycl::bit_cast<uint16_t>(d_h);
                const float inv_d = (d_q > 0.0f) ? (1.0f / d_q) : 0.0f;
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    uint32_t packed = 0u;
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const int k0 = c * 8 + j;
                        const int k1 = k0 + 4;
                        const int q0 = (d_q > 0.0f) ? sycl::clamp(static_cast<int>(sycl::rint(w[k0] * inv_d)), -8, 7) : 0;
                        const int q1 = (d_q > 0.0f) ? sycl::clamp(static_cast<int>(sycl::rint(w[k1] * inv_d)), -8, 7) : 0;
                        packed |= ((static_cast<uint32_t>(q0) & 0xFu) | ((static_cast<uint32_t>(q1) & 0xFu) << 4)) << (8 * j);
                        const double e0 = static_cast<double>(w[k0]) - static_cast<double>(d_q) * static_cast<double>(q0);
                        const double e1 = static_cast<double>(w[k1]) - static_cast<double>(d_q) * static_cast<double>(q1);
                        err_sq += e0 * e0 + e1 * e1;
                    }
                    hi_tiled[(tb * 4u + c) * 16u + r] = packed;
                }
            }
            rho_sb[(static_cast<size_t>(tile) * kRhoGroups + grp) * 16u + r] =
                valid ? f32_to_f16_round_up(static_cast<float>(sycl::sqrt(err_sq)) * kBoundSafety) : 0u;
        }
    });
}

} // namespace

void SyclBitplaneHead::reset() {
    if (!q_) return;
    auto fr = [&](auto*& p) {
        if (p) {
            sycl::free(p, *q_);
            p = nullptr;
        }
    };
    fr(hi_tiled_);
    fr(d_tiled_);
    fr(rho_sb_);
    fr(x_norm_sb_);
    fr(x_sum_);
    fr(tile_hi_);
    fr(tile_lo_);
    fr(tile_val_);
    fr(tile_row_);
    fr(best_lo_);
    fr(best_row_);
    fr(surv_tiles_);
    fr(surv_cnt_);
    fr(local_q8_);
    built_ = false;
    alloc_bytes_ = 0;
    q_ = nullptr;
}

bool SyclBitplaneHead::build(sycl::queue& q, int qtype, const void* W, int K, int N,
                             const sycl_rt::SyclIqTables& tbl) {
    (void)tbl;
    reset();
    if (!sycl_rt::device_info(sycl_rt::current_device()).is_xe2_plus) return false;
    if (!W || !supports_qtype(qtype) || K <= 0 || N <= 0 || (K % 256) != 0) return false;
    const int n_tiles = (N + 15) / 16;
    const int nb32 = K / 32;
    if ((nb32 % kRhoGroups) != 0) return false;

    try {
        q_ = &q;
        const size_t hi_sz = static_cast<size_t>(n_tiles) * nb32 * 64u * sizeof(uint32_t);
        const size_t d_sz  = static_cast<size_t>(n_tiles) * nb32 * 16u * sizeof(uint16_t);
        const size_t r_sz  = static_cast<size_t>(n_tiles) * kRhoGroups * 16u * sizeof(uint16_t);
        hi_tiled_   = sycl::aligned_alloc_device<uint32_t>(256, static_cast<size_t>(n_tiles) * nb32 * 64u, q);
        d_tiled_    = sycl::aligned_alloc_device<uint16_t>(256, static_cast<size_t>(n_tiles) * nb32 * 16u, q);
        rho_sb_     = sycl::aligned_alloc_device<uint16_t>(256, static_cast<size_t>(n_tiles) * kRhoGroups * 16u, q);
        x_norm_sb_  = sycl::malloc_device<float>(static_cast<size_t>(kMaxT) * kRhoGroups, q);
        x_sum_      = sycl::malloc_device<float>(static_cast<size_t>(kMaxT) * nb32, q);
        tile_hi_    = sycl::malloc_device<float>(static_cast<size_t>(kMaxT) * n_tiles, q);
        tile_lo_    = sycl::malloc_device<float>(static_cast<size_t>(kMaxT) * n_tiles, q);
        tile_val_   = sycl::malloc_device<float>(static_cast<size_t>(kMaxT) * n_tiles, q);
        tile_row_   = sycl::malloc_device<uint32_t>(static_cast<size_t>(kMaxT) * n_tiles, q);
        // Reuse best_lo_ as int32_t ordered threshold, best_row_ as uint64_t packed best (alloc 2*kMaxT u32),
        // surv_cnt_ as x_finite[kMaxT]
        best_lo_    = sycl::malloc_device<float>(kMaxT, q);
        best_row_   = sycl::malloc_device<uint32_t>(static_cast<size_t>(kMaxT) * 2u, q);
        surv_cnt_   = sycl::malloc_device<uint32_t>(kMaxT, q);
        if (!hi_tiled_ || !d_tiled_ || !rho_sb_ || !x_norm_sb_ || !x_sum_ ||
            !tile_hi_ || !tile_lo_ || !tile_val_ || !tile_row_ || !best_lo_ || !best_row_ || !surv_cnt_) {
            reset();
            return false;
        }
        if (qtype == 8) {
            launch_repack_q8(q, static_cast<const uint8_t*>(W), hi_tiled_, d_tiled_, rho_sb_, K, N);
        } else {
            launch_repack_q6(q, static_cast<const uint8_t*>(W), hi_tiled_, d_tiled_, rho_sb_, K, N);
        }
        q.wait();
        is_q8_ = (qtype == 8);
        K_ = K;
        N_ = N;
        n_tiles_ = n_tiles;
        nb32_ = nb32;
        alloc_bytes_ = hi_sz + d_sz + r_sz + static_cast<size_t>(kMaxT) * n_tiles * 16u;
        built_ = true;
        return true;
    } catch (...) {
        reset();
        return false;
    }
}

bool SyclBitplaneHead::exact_argmax(sycl::queue& q, const void* W, int qtype,
                                    const float* x_f32, const Q81BlockRaw* x_q8_1,
                                    int T, int32_t* out_ids, const sycl_rt::SyclIqTables& tbl) {
    (void)x_f32;
    (void)tbl;
    if (!built_ || !W || !x_q8_1 || !out_ids || T <= 0) return false;
    if ((qtype == 8) != is_q8_) return false;
    if (T > kMaxT) {
        for (int t0 = 0; t0 < T; t0 += kMaxT) {
            const int cn = std::min(kMaxT, T - t0);
            if (!exact_argmax(q, W, qtype, nullptr, x_q8_1 + static_cast<size_t>(t0) * nb32_,
                              cn, out_ids + t0, tbl)) return false;
        }
        return true;
    }

    const int nb = nb32_;
    const int bpg = nb / kRhoGroups;
    const int n_tiles = n_tiles_;
    const int n_out = N_;
    const int nsb = K_ / 256;
    const bool is_q8 = is_q8_;
    const uint8_t* raw_w = static_cast<const uint8_t*>(W);

    float* x_norm_sb = x_norm_sb_;
    float* x_sum = x_sum_;
    int32_t* x_finite = reinterpret_cast<int32_t*>(surv_cnt_);
    int32_t* max_lo = reinterpret_cast<int32_t*>(best_lo_);
    uint64_t* best = reinterpret_cast<uint64_t*>(best_row_);
    float* tile_hi = tile_hi_;
    float* tile_lo = tile_lo_;
    float* tile_val = tile_val_;
    uint32_t* tile_row = tile_row_;

    // Step 0: Prepare per-group L2 norms, per-block sums, finiteness
    q.parallel_for<KBpPrepX>(
        sycl::nd_range<1>(static_cast<size_t>(T) * 64u, 64),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
            const int t = static_cast<int>(it.get_group(0));
            const int tid = static_cast<int>(it.get_local_id(0));
            const Q81BlockRaw* xrow = x_q8_1 + static_cast<size_t>(t) * nb;
            if (tid == 0) {
                max_lo[t] = std::numeric_limits<int32_t>::min();
                best[t] = 0ull;
                x_finite[t] = 1;
            }
            it.barrier(sycl::access::fence_space::local_space);
            int local_fin = 1;
            for (int b = tid; b < nb; b += 64) {
                const float dx = f16_to_f32(xrow[b].d_bits);
                if (!sycl::isfinite(dx)) local_fin = 0;
                int32_t s = 0;
#pragma unroll
                for (int j = 0; j < 32; ++j) s += static_cast<int32_t>(xrow[b].qs[j]);
                x_sum[static_cast<size_t>(t) * nb + b] = dx * static_cast<float>(s);
            }
            if (!local_fin) {
                sycl::atomic_ref<int32_t, sycl::memory_order::relaxed, sycl::memory_scope::device,
                                 sycl::access::address_space::global_space>(x_finite[t]).store(0);
            }
            if (tid < kRhoGroups) {
                const int grp = tid;
                double sum_sq = 0.0;
                for (int b = grp * bpg; b < (grp + 1) * bpg; ++b) {
                    const float dx = f16_to_f32(xrow[b].d_bits);
                    int32_t qsq = 0;
#pragma unroll
                    for (int j = 0; j < 32; ++j) {
                        const int32_t v = static_cast<int32_t>(xrow[b].qs[j]);
                        qsq += v * v;
                    }
                    sum_sq += static_cast<double>(dx) * static_cast<double>(dx) * static_cast<double>(qsq);
                }
                x_norm_sb[static_cast<size_t>(t) * kRhoGroups + grp] = static_cast<float>(sycl::sqrt(sum_sq));
            }
        });

    // Step 1: Pure-ESIMD INT8 DPAS Stage 1 (chunked by 16 tokens max)
    for (int t0 = 0; t0 < T; t0 += 16) {
        const int cn = std::min(16, T - t0);
        const Q81BlockRaw* a_off = x_q8_1 + static_cast<size_t>(t0) * nb;
        const float* xn_off = x_norm_sb + static_cast<size_t>(t0) * kRhoGroups;
        const float* xs_off = x_sum + static_cast<size_t>(t0) * nb;
        float* hi_off = tile_hi + static_cast<size_t>(t0) * n_tiles;
        float* lo_off = tile_lo + static_cast<size_t>(t0) * n_tiles;
        float* val_off = tile_val + static_cast<size_t>(t0) * n_tiles;
        uint32_t* row_off = tile_row + static_cast<size_t>(t0) * n_tiles;
        if (is_q8) {
            if (cn <= 1) launch_bp_stage1<true, 1>(q, hi_tiled_, d_tiled_, rho_sb_, a_off, xn_off, xs_off, n_tiles, nb, n_out, cn, hi_off, lo_off, val_off, row_off);
            else if (cn <= 4) launch_bp_stage1<true, 4>(q, hi_tiled_, d_tiled_, rho_sb_, a_off, xn_off, xs_off, n_tiles, nb, n_out, cn, hi_off, lo_off, val_off, row_off);
            else if (cn <= 8) launch_bp_stage1<true, 8>(q, hi_tiled_, d_tiled_, rho_sb_, a_off, xn_off, xs_off, n_tiles, nb, n_out, cn, hi_off, lo_off, val_off, row_off);
            else launch_bp_stage1<true, 16>(q, hi_tiled_, d_tiled_, rho_sb_, a_off, xn_off, xs_off, n_tiles, nb, n_out, cn, hi_off, lo_off, val_off, row_off);
        } else {
            if (cn <= 1) launch_bp_stage1<false, 1>(q, hi_tiled_, d_tiled_, rho_sb_, a_off, xn_off, xs_off, n_tiles, nb, n_out, cn, hi_off, lo_off, val_off, row_off);
            else if (cn <= 4) launch_bp_stage1<false, 4>(q, hi_tiled_, d_tiled_, rho_sb_, a_off, xn_off, xs_off, n_tiles, nb, n_out, cn, hi_off, lo_off, val_off, row_off);
            else if (cn <= 8) launch_bp_stage1<false, 8>(q, hi_tiled_, d_tiled_, rho_sb_, a_off, xn_off, xs_off, n_tiles, nb, n_out, cn, hi_off, lo_off, val_off, row_off);
            else launch_bp_stage1<false, 16>(q, hi_tiled_, d_tiled_, rho_sb_, a_off, xn_off, xs_off, n_tiles, nb, n_out, cn, hi_off, lo_off, val_off, row_off);
        }
    }

    // Step 2: Reduce per-tile bounds & evaluate exact dot of top seed row
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> s_lo(8, h);
        sycl::local_accessor<uint64_t, 1> s_key(8, h);
        sycl::local_accessor<uint32_t, 1> s_row(1, h);
        sycl::local_accessor<float, 1> s_best_lo(1, h);
        h.parallel_for<KBpSeed>(
            sycl::nd_range<1>(static_cast<size_t>(T) * 256u, 256),
            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
                const int t = static_cast<int>(it.get_group(0));
                const int tid = static_cast<int>(it.get_local_id(0));
                const int warp = tid >> 5;
                const int lane = tid & 31;
                auto sg = it.get_sub_group();
                const size_t base = static_cast<size_t>(t) * n_tiles;
                float best_lo = -1e30f;
                uint64_t best_key = 0ull;
                for (int tile = tid; tile < n_tiles; tile += 256) {
                    const float lo = tile_lo[base + tile];
                    if (lo > best_lo) best_lo = lo;
                    const float v = tile_val[base + tile];
                    const uint64_t k = pack_val_row_u64(v, tile_row[base + tile]);
                    if (k > best_key) best_key = k;
                }
                best_lo = sycl::reduce_over_group(sg, best_lo, sycl::maximum<float>());
                best_key = sycl::reduce_over_group(sg, best_key, sycl::maximum<uint64_t>());
                if (lane == 0) {
                    s_lo[warp] = best_lo;
                    s_key[warp] = best_key;
                }
                it.barrier(sycl::access::fence_space::local_space);
                if (tid == 0) {
                    float glo = s_lo[0];
                    uint64_t gkey = s_key[0];
                    for (int w = 1; w < 8; ++w) {
                        if (s_lo[w] > glo) glo = s_lo[w];
                        if (s_key[w] > gkey) gkey = s_key[w];
                    }
                    const uint32_t r = 0xFFFFFFFFu - static_cast<uint32_t>(gkey & 0xFFFFFFFFull);
                    s_row[0] = (r < static_cast<uint32_t>(n_out)) ? r : 0u;
                    s_best_lo[0] = glo;
                }
                it.barrier(sycl::access::fence_space::local_space);
                if (warp == 0) {
                    const uint32_t safe_row = s_row[0];
                    const Q81BlockRaw* xrow = x_q8_1 + static_cast<size_t>(t) * nb;
                    const float val = is_q8
                        ? exact_dot_q8_0_sg(sg, raw_w + static_cast<size_t>(safe_row) * nb * 34u, xrow, nb, lane)
                        : exact_dot_q6_k_sg(sg, raw_w, static_cast<size_t>(safe_row), nsb, xrow, lane);
                    if (lane == 0) {
                        float thr = s_best_lo[0];
                        if (sycl::isfinite(val)) {
                            if (val > thr) thr = val;
                            best[t] = pack_val_row_u64(val, safe_row);
                        }
                        max_lo[t] = float_to_ordered_i32(thr);
                    }
                }
            });
    });

    // Step 3: Stage 2 exact refinement on surviving tiles
    constexpr int kStage2Wgs = 256;
    constexpr int kStage2Threads = 128;
    q.parallel_for<KBpStage2>(
        sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(T), static_cast<size_t>(kStage2Wgs) * kStage2Threads),
                          sycl::range<2>(1, kStage2Threads)),
        [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(32)]] {
            const int t = static_cast<int>(it.get_group(0));
            const int wg = static_cast<int>(it.get_group(1));
            const int warp = static_cast<int>(it.get_local_id(1)) >> 5;
            const int lane = static_cast<int>(it.get_local_id(1)) & 31;
            auto sg = it.get_sub_group();
            const int total_warps = kStage2Wgs * 4;
            const int wid = wg * 4 + warp;

            const bool fin = (x_finite[t] != 0);
            const float thresh = fin ? ordered_to_float_i32(max_lo[t]) : -std::numeric_limits<float>::infinity();
            const float* th_row = tile_hi + static_cast<size_t>(t) * n_tiles;
            const Q81BlockRaw* xrow = x_q8_1 + static_cast<size_t>(t) * nb;

            uint64_t local_best = 0ull;
            for (int tile = wid; tile < n_tiles; tile += total_warps) {
                if (fin && !(th_row[tile] >= thresh)) continue;
                const int r0 = tile * 16;
                const int r1 = sycl::min(n_out, r0 + 16);
                for (int r = r0; r < r1; ++r) {
                    const float val = is_q8
                        ? exact_dot_q8_0_sg(sg, raw_w + static_cast<size_t>(r) * nb * 34u, xrow, nb, lane)
                        : exact_dot_q6_k_sg(sg, raw_w, static_cast<size_t>(r), nsb, xrow, lane);
                    if (lane == 0 && sycl::isfinite(val)) {
                        const uint64_t key = pack_val_row_u64(val, static_cast<uint32_t>(r));
                        if (key > local_best) local_best = key;
                    }
                }
            }
            if (lane == 0 && local_best > 0ull) {
                sycl::atomic_ref<uint64_t, sycl::memory_order::relaxed, sycl::memory_scope::device,
                                 sycl::access::address_space::global_space>(best[t]).fetch_max(local_best);
            }
        });

    // Step 4: Write exact argmax token IDs
    q.parallel_for<KBpFinish>(
        sycl::nd_range<1>(64, 64),
        [=](sycl::nd_item<1> it) {
            const int t = static_cast<int>(it.get_local_id(0));
            if (t < T) {
                const uint64_t b = best[t];
                out_ids[t] = (b == 0ull) ? 0 : static_cast<int32_t>(0xFFFFFFFFu - static_cast<uint32_t>(b & 0xFFFFFFFFull));
            }
        });
    return true;
}

} // namespace strata::glimmer::sycl_kernels
