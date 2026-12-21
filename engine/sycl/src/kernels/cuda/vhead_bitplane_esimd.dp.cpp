// engine/sycl/src/kernels/cuda/vhead_bitplane_esimd.dp.cpp
// Pure-ESIMD Xe2 INT8 DPAS (8x16x32) Stage 1 kernel for SyclBitplaneHead.
// Isolated in a pure-ESIMD TU for clean Xe2 AOT SPIR-V splitting and zero register spills.
#include "strata/kernels/vhead_bitplane_sycl.hpp"
#include "strata/sycl_queue.hpp"

#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#if __has_include(<sycl/ext/intel/experimental/grf_size_properties.hpp>)
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#endif

#include <cstdint>

namespace strata::kernels {
namespace {

namespace es = sycl::ext::intel::esimd;
namespace xmx = sycl::ext::intel::esimd::xmx;

struct Q81BlockRaw {
    uint16_t ds[2];
    int8_t qs[32];
};
static_assert(sizeof(Q81BlockRaw) == 36);

SYCL_ESIMD_FUNCTION ESIMD_INLINE es::simd<int, 128> dpas_s8(es::simd<uint32_t, 128> b, es::simd<int, 64> a) {
    es::simd<int, 128> bi = b.template bit_cast_view<int>();
    return xmx::dpas<8, 8, int, int, int, int, xmx::dpas_argument_type::s8, xmx::dpas_argument_type::s8>(
        es::simd<int, 128>(0), bi, a);
}

template <bool IS_Q8, int NT> class VheadStage1EsimdKernel;

template <bool IS_Q8, int NT>
void launch_stage1(const uint32_t* hi_tiled,
                   const uint16_t* d_tiled,
                   const uint16_t* rho_sb,
                   const Q81BlockRaw* acts,
                   const float* x_norm_sb,
                   const float* x_sum,
                   int n_tiles,
                   int nb32,
                   int n_out,
                   int T,
                   float* d_tile_hi,
                   float* d_tile_lo,
                   float* d_tile_val,
                   uint32_t* d_tile_row,
                   sycl::queue* q) {
    static_assert(NT == 1 || NT == 4 || NT == 8 || NT == 16);
    constexpr int kRhoGroups = SyclBitplaneHead::kRhoGroups;
    constexpr int kChunk = (NT >= 8) ? 8 : NT;
    constexpr int WG = 32;  // 32 HW threads per WG -> coalesced across neighboring tiles
    const size_t n_wgs = (static_cast<size_t>(n_tiles) + WG - 1) / WG;
    q->parallel_for<VheadStage1EsimdKernel<IS_Q8, NT>>(
        sycl::nd_range<1>(n_wgs * WG, WG),
#if __has_include(<sycl/ext/intel/experimental/grf_size_properties.hpp>)
        sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<128>},
#endif
        [=](sycl::nd_item<1> it) [[intel::sycl_explicit_simd]] {
            const int tile = static_cast<int>(it.get_global_id(0));
            if (tile >= n_tiles) return;

            const int base_row = tile * 16;
            const es::simd<uint32_t, 16> rows(static_cast<uint32_t>(base_row), 1u);
            const auto valid = rows < static_cast<uint32_t>(n_out);

            es::simd<float, 16> acc[NT];
#pragma unroll
            for (int t = 0; t < NT; ++t) acc[t] = 0.f;

            const size_t tile_blk_base = static_cast<size_t>(tile) * static_cast<size_t>(nb32);
            const uint32_t* hi_ptr = hi_tiled + tile_blk_base * 64u;
            const uint16_t* d_ptr = d_tiled + tile_blk_base * 16u;

            for (int b = 0; b < nb32; ++b) {
                // Single 256-byte coalesced LSC block load for 16 rows x 32 4-bit nibbles
                es::simd<uint32_t, 64> hp = es::block_load<uint32_t, 64>(hi_ptr + static_cast<size_t>(b) * 64u);
                es::simd<uint16_t, 16> dh = es::block_load<uint16_t, 16>(d_ptr + static_cast<size_t>(b) * 16u);
                es::simd<sycl::half, 16> dh_h = dh.template bit_cast_view<sycl::half>();
                es::simd<float, 16> dw = dh_h;

                // Unpack 4 x 16 uint32 packed nibble chunks -> 8 x 16 uint32 VNNI-4 signed int8 B tile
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

                // Process up to 8 tokens per single Xe2 INT8 DPAS (8x16x32)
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
                            aw.template select<8, 1>(e * 8) =
                                es::block_load<int, 8>(reinterpret_cast<const int*>(raw + 4));
                            act_d[e] = static_cast<float>(*reinterpret_cast<const sycl::half*>(raw));
                            if constexpr (IS_Q8) act_s[e] = x_sum[static_cast<size_t>(tok) * nb32 + b];
                        }
                    }
                    es::simd<int, 128> dots = dpas_s8(bw, aw);
#pragma unroll
                    for (int e = 0; e < kChunk; ++e) {
                        const int tok = t0 + e;
                        if (tok < T) {
                            es::simd<float, 16> di = dots.template select<16, 1>(e * 16);
                            if constexpr (IS_Q8) {
                                // Q8_0: w_approx = dw * (16 * hi4 + 8), so w_approx . x = dw * (16 * act_d * di + 8 * act_s)
                                acc[tok] += dw * ((16.0f * act_d[e]) * di + 8.0f * act_s[e]);
                            } else {
                                // Q6_K: centered 4-bit hi4, w_approx = dw * hi4, zero offset
                                acc[tok] += (dw * act_d[e]) * di;
                            }
                        }
                    }
                }
            }

            // Compute exact 8-group Cauchy-Schwarz per-row radius and tile bounds (zero global atomics!)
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
                es::simd<float, 16> rad = 0.f;
                const float* xn = x_norm_sb + static_cast<size_t>(t) * kRhoGroups;
#pragma unroll
                for (int g = 0; g < kRhoGroups; ++g) {
                    rad += rho_v[g] * xn[g];
                }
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

}  // namespace

void vhead_bitplane_stage1_esimd(bool is_q8,
                                 const uint32_t* hi_tiled,
                                 const uint16_t* d_tiled,
                                 const uint16_t* rho_sb,
                                 const void* x_q8_1,
                                 const float* x_norm_sb,
                                 const float* x_sum,
                                 int n_tiles,
                                 int nb32,
                                 int n_out,
                                 int T,
                                 float* d_tile_hi,
                                 float* d_tile_lo,
                                 float* d_tile_val,
                                 uint32_t* d_tile_row,
                                 void* stream) {
    auto* q = strata::q_of(stream);
    const auto* acts = static_cast<const Q81BlockRaw*>(x_q8_1);
    if (is_q8) {
        if (T <= 1) launch_stage1<true, 1>(hi_tiled, d_tiled, rho_sb, acts, x_norm_sb, x_sum, n_tiles, nb32, n_out, T, d_tile_hi, d_tile_lo, d_tile_val, d_tile_row, q);
        else if (T <= 4) launch_stage1<true, 4>(hi_tiled, d_tiled, rho_sb, acts, x_norm_sb, x_sum, n_tiles, nb32, n_out, T, d_tile_hi, d_tile_lo, d_tile_val, d_tile_row, q);
        else if (T <= 8) launch_stage1<true, 8>(hi_tiled, d_tiled, rho_sb, acts, x_norm_sb, x_sum, n_tiles, nb32, n_out, T, d_tile_hi, d_tile_lo, d_tile_val, d_tile_row, q);
        else launch_stage1<true, 16>(hi_tiled, d_tiled, rho_sb, acts, x_norm_sb, x_sum, n_tiles, nb32, n_out, T, d_tile_hi, d_tile_lo, d_tile_val, d_tile_row, q);
    } else {
        if (T <= 1) launch_stage1<false, 1>(hi_tiled, d_tiled, rho_sb, acts, x_norm_sb, x_sum, n_tiles, nb32, n_out, T, d_tile_hi, d_tile_lo, d_tile_val, d_tile_row, q);
        else if (T <= 4) launch_stage1<false, 4>(hi_tiled, d_tiled, rho_sb, acts, x_norm_sb, x_sum, n_tiles, nb32, n_out, T, d_tile_hi, d_tile_lo, d_tile_val, d_tile_row, q);
        else if (T <= 8) launch_stage1<false, 8>(hi_tiled, d_tiled, rho_sb, acts, x_norm_sb, x_sum, n_tiles, nb32, n_out, T, d_tile_hi, d_tile_lo, d_tile_val, d_tile_row, q);
        else launch_stage1<false, 16>(hi_tiled, d_tiled, rho_sb, acts, x_norm_sb, x_sum, n_tiles, nb32, n_out, T, d_tile_hi, d_tile_lo, d_tile_val, d_tile_row, q);
    }
}

}  // namespace strata::kernels
