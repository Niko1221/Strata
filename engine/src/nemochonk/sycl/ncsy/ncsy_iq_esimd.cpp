// =============================================================================
// ncsy_iq_esimd.cpp - Cleanroom Pure-ESIMD Xe2 INT8 XMX DPAS (8x16x32) kernels
// for NemoChonk GSQ-RCO GGUF models on Intel Arc Battlemage (bmg-g31 / bmg-g21).
//
// Covers all 9 SOA-16 GGUF formats (IQ1_M..Q8_0) + all 5 lossless R4 SOA-16
// formats (140 B / 256 weights, zero LUTs), with:
//   - SLM-cached codebooks (1-16 KB/WG, zero L1 thrashing)
//   - Zero-load algebraic ksigns_7bit_16 & 3-op branchless sign negation
//   - Xe2 BFN 16-entry LUT for IQ4_XS
//   - Exact 100% bit-exact parity across T=1 plain decode & T=2..8 DMTP-5 verify
//   - ReLU^2 zero-subblock skip on MoE W2 (bit-exact, 2-4x fewer W2 decodes!)
//   - grf_size<128> -> 0 B AOT register spill on both bmg-g31 and bmg-g21!
// =============================================================================
#include "ncsy_iq_esimd.hpp"

#include <sycl/ext/intel/esimd.hpp>
#if __has_include(<sycl/ext/intel/experimental/grf_size_properties.hpp>)
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#define NCSY_HAVE_GRF_PROPS 1
#else
#define NCSY_HAVE_GRF_PROPS 0
#endif

namespace ncsy {

namespace es = sycl::ext::intel::esimd;
namespace xmx = sycl::ext::intel::esimd::xmx;

namespace {

// =============================================================================
// 1. Activation Quantizers (F32 -> Q81Blk + optional Q81Tile8/Q81Tile8Split)
// =============================================================================
template <bool DO_RELU2>
void iq_quant_impl(sycl::queue& q, const float* X, int M, int K,
                   Q81Blk* q_raw, Q81Tile8* q_tile8, Q81Tile8Split* q_split8) {
    const int nb32 = K >> 5;
    const size_t nblk = static_cast<size_t>(M) * static_cast<size_t>(nb32);
    const size_t gsz = (nblk * 16 + 63) / 64 * 64;
    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>(gsz, 64), [=](sycl::nd_item<1> it) NCSY_SG16 {
            auto sg = it.get_sub_group();
            const size_t bi = it.get_global_id(0) >> 4;
            const int l = static_cast<int>(sg.get_local_linear_id());  // 0..15 -> 2 elems/lane
            if (bi >= nblk) return;
            const float* xp = X + bi * 32u + l * 2;
            float v0 = xp[0], v1 = xp[1];
            if constexpr (DO_RELU2) {
                const float c0 = 16.0f * sycl::tanh(v0 * (1.0f / 16.0f));
                const float r0 = c0 > 0.f ? c0 : 0.f;
                v0 = r0 * r0;
                const float c1 = 16.0f * sycl::tanh(v1 * (1.0f / 16.0f));
                const float r1 = c1 > 0.f ? c1 : 0.f;
                v1 = r1 * r1;
            }
            float mx = sycl::fmax(sycl::fabs(v0), sycl::fabs(v1));
            mx = sycl::reduce_over_group(sg, mx, sycl::maximum<float>());
            const float d = mx * (1.0f / 127.0f);
            const float inv = (mx > 0.f) ? (127.0f / mx) : 0.f;
            const int q0 = sycl::clamp(static_cast<int>(sycl::rint(v0 * inv)), -127, 127);
            const int q1 = sycl::clamp(static_cast<int>(sycl::rint(v1 * inv)), -127, 127);
            Q81Blk& dst = q_raw[bi];
            dst.qs[l * 2 + 0] = static_cast<int8_t>(q0);
            dst.qs[l * 2 + 1] = static_cast<int8_t>(q1);
            int s_half = q0 + q1;
            // Half-sums over lanes 0..7 (elems 0..15) and lanes 8..15 (elems 16..31)
            s_half += sycl::permute_group_by_xor(sg, s_half, 1u);
            s_half += sycl::permute_group_by_xor(sg, s_half, 2u);
            s_half += sycl::permute_group_by_xor(sg, s_half, 4u);
            const int s0_i = sycl::select_from_group(sg, s_half, 0u);
            const int s1_i = sycl::select_from_group(sg, s_half, 8u);
            if (l == 0) {
                dst.d = d;
                dst.s0 = d * static_cast<float>(s0_i);
                dst.s1 = d * static_cast<float>(s1_i);
                dst.s  = dst.s0 + dst.s1;
            }
        });
    });

    if (M >= 2 && q_tile8 != nullptr) {
        const int ntiles = (M + 7) >> 3;
        const size_t tot = static_cast<size_t>(ntiles) * static_cast<size_t>(nb32);
        const size_t gsz2 = (tot * 16 + 63) / 64 * 64;
        q.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::nd_range<1>(gsz2, 64), [=](sycl::nd_item<1> it) NCSY_SG16 {
                auto sg = it.get_sub_group();
                const size_t ti = it.get_global_id(0) >> 4;
                const int l = static_cast<int>(sg.get_local_linear_id());
                if (ti >= tot) return;
                const int tt = static_cast<int>(ti / static_cast<size_t>(nb32));
                const int kb = static_cast<int>(ti % static_cast<size_t>(nb32));
                Q81Tile8& dst = q_tile8[ti];
                const int e = l >> 1;      // 0..7 (row inside tile)
                const int h4 = l & 1;      // 0..1 (4 int32 words = 16 bytes)
                const int row = tt * 8 + e;
                const bool valid = (row < M);
                if (valid) {
                    const Q81Blk& src = q_raw[static_cast<size_t>(row) * static_cast<size_t>(nb32) + static_cast<size_t>(kb)];
                    const int32_t* s32 = reinterpret_cast<const int32_t*>(src.qs) + h4 * 4;
#pragma unroll
                    for (int j = 0; j < 4; ++j) dst.qs[e * 8 + h4 * 4 + j] = s32[j];
                    if (h4 == 0) {
                        dst.d[e] = src.d;
                        dst.s0[e] = src.s0;
                        dst.s1[e] = src.s1;
                        dst.s[e] = src.s;
                    }
                    if (q_split8) {
                        Q81Tile8Split& sp = q_split8[ti];
                        const int quad = e >> 2;
                        const int qe = e & 3;
                        if (h4 == 0) {
#pragma unroll
                            for (int j = 0; j < 4; ++j) {
                                sp.qs[quad][(2 * qe + 0) * 8 + j]     = s32[j];
                                sp.qs[quad][(2 * qe + 0) * 8 + 4 + j] = 0;
                            }
                        } else {
#pragma unroll
                            for (int j = 0; j < 4; ++j) {
                                sp.qs[quad][(2 * qe + 1) * 8 + j]     = 0;
                                sp.qs[quad][(2 * qe + 1) * 8 + 4 + j] = s32[j];
                            }
                        }
                    }
                } else {
#pragma unroll
                    for (int j = 0; j < 4; ++j) dst.qs[e * 8 + h4 * 4 + j] = 0;
                    if (h4 == 0) { dst.d[e] = 0.f; dst.s0[e] = 0.f; dst.s1[e] = 0.f; dst.s[e] = 0.f; }
                    if (q_split8) {
                        Q81Tile8Split& sp = q_split8[ti];
                        const int quad = e >> 2;
                        const int qe = e & 3;
#pragma unroll
                        for (int j = 0; j < 8; ++j) sp.qs[quad][(2 * qe + h4) * 8 + j] = 0;
                    }
                }
            });
        });
    }
}

// =============================================================================
// 2. ESIMD Xe2 Primitives (Zero-LUT R4 Unpack, SLM Grids, BFN IQ4, XMX DPAS)
// =============================================================================
SYCL_ESIMD_FUNCTION ESIMD_INLINE es::simd<int, 128> dpas_s8(es::simd<uint32_t, 128> b, es::simd<int, 64> a) {
    es::simd<int, 128> bi = b.template bit_cast_view<int>();
    return xmx::dpas<8, 8, int, int, int, int, xmx::dpas_argument_type::s8, xmx::dpas_argument_type::s8>(
        es::simd<int, 128>(0), bi, a);
}

SYCL_ESIMD_FUNCTION ESIMD_INLINE es::simd<float, 16> u16_vec_to_f32(es::simd<uint16_t, 16> h) {
    return h.template bit_cast_view<sycl::half>().read();
}
SYCL_ESIMD_FUNCTION ESIMD_INLINE es::simd<float, 16> u16_lo_to_f32(es::simd<uint32_t, 16> v) {
    es::simd<uint16_t, 16> h = v.template bit_cast_view<uint16_t>().template select<16, 2>(0);
    return h.template bit_cast_view<sycl::half>().read();
}
SYCL_ESIMD_FUNCTION ESIMD_INLINE es::simd<float, 16> u16_hi_to_f32(es::simd<uint32_t, 16> v) {
    es::simd<uint16_t, 16> h = v.template bit_cast_view<uint16_t>().template select<16, 2>(1);
    return h.template bit_cast_view<sycl::half>().read();
}

// Branchless 16-bit-mul 16-wide 4-byte sign negation
SYCL_ESIMD_FUNCTION ESIMD_INLINE es::simd<uint32_t, 16> apply_4signs_16(
    es::simd<uint32_t, 16> g, es::simd<uint32_t, 16> nib4) {
    es::simd<uint32_t, 16> m = ((nib4 * 0x4081u) & 0x00010101u) | ((nib4 & 8u) << 21);
    es::simd<uint32_t, 16> mask = (m << 8) - m;
    return (g ^ mask) + m;
}

// Exact algebraic ksigns_iq2xs[s] = s | (parity(s) << 7) in 4 Xe2 ALU ops (ZERO loads!)
SYCL_ESIMD_FUNCTION ESIMD_INLINE es::simd<uint32_t, 16> ksigns_7bit_16(es::simd<uint32_t, 16> s) {
    es::simd<uint32_t, 16> p = s ^ (s >> 4);
    p ^= (p >> 2);
    p ^= (p >> 1);
    return s | ((p & 1u) << 7);
}

SYCL_ESIMD_FUNCTION ESIMD_INLINE void slm_gather_u64_16(
    es::simd<uint32_t, 16> byte_off, es::simd<uint32_t, 16>& g0, es::simd<uint32_t, 16>& g1) {
    es::simd<uint64_t, 16> v = es::slm_gather<uint64_t, 16>(byte_off);
    auto v32 = v.template bit_cast_view<uint32_t>();
    g0 = v32.template select<16, 2>(0);
    g1 = v32.template select<16, 2>(1);
}

// Xe2 BFN 16-entry LUT for IQ4_XS (64 lanes = 256 nibbles in 15 BFN ops!)
template <int L>
SYCL_ESIMD_FUNCTION ESIMD_INLINE es::simd<uint32_t, L> iq4_lut_bfn(es::simd<uint32_t, L> q) {
    constexpr uint32_t table[16] = {
        0x81818181u, 0x98989898u, 0xadadadadu, 0xbfbfbfbfu,
        0xcfcfcfcfu, 0xddddddddu, 0xeaeaeaeau, 0xf6f6f6f6u,
        0x01010101u, 0x0d0d0d0du, 0x19191919u, 0x26262626u,
        0x35353535u, 0x45454545u, 0x59595959u, 0x71717171u};
    constexpr auto sel = (es::bfn_t::x & ~es::bfn_t::z) | (es::bfn_t::y & es::bfn_t::z);
    es::simd<uint32_t, L> mask[4], a[8], b[4], c[2];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        es::simd<uint32_t, L> bit = (q >> i) & 0x01010101u;
        mask[i] = (bit << 8) - bit;
    }
#pragma unroll
    for (int i = 0; i < 8; ++i)
        a[i] = es::bfn<sel>(es::simd<uint32_t, L>(table[2 * i]), es::simd<uint32_t, L>(table[2 * i + 1]), mask[0]);
#pragma unroll
    for (int i = 0; i < 4; ++i)
        b[i] = es::bfn<sel>(a[2 * i], a[2 * i + 1], mask[1]);
#pragma unroll
    for (int i = 0; i < 2; ++i)
        c[i] = es::bfn<sel>(b[2 * i], b[2 * i + 1], mask[2]);
    return es::bfn<sel>(c[0], c[1], mask[3]);
}

// Branchless 4-byte R4 nibble -> signed int8 unpack (64 lanes = 256 weights, ZERO LUT!)
template <int CODE>
SYCL_ESIMD_FUNCTION ESIMD_INLINE es::simd<uint32_t, 64> r4_unpack64_s8(es::simd<uint32_t, 64> u) {
    es::simd<uint32_t, 64> mag;
    if constexpr (CODE == C_R4_IQ3S) {
        // m in 0..7 -> {1,3,5,7,9,11,13,15}
        mag = ((u & 0x07070707u) << 1) | 0x01010101u;
    } else if constexpr (CODE == C_R4_IQ3XXS) {
        // m in 0..7 -> {2,6,10,14,18,22,26,31}
        es::simd<uint32_t, 64> m = u & 0x07070707u;
        mag = (m << 2) + 0x02020202u + (((m + 0x01010101u) >> 3) & 0x01010101u);
    } else if constexpr (CODE == C_R4_IQ2_32 || CODE == C_R4_IQ2_16) {
        // m in 0..2 -> {8,25,43}
        es::simd<uint32_t, 64> m = u & 0x03030303u;
        mag = (m << 4) + m + 0x08080808u + ((m >> 1) & 0x01010101u);
    } else { // C_R4_IQ1_16
        // m in 0..2 -> {1,7,9}
        es::simd<uint32_t, 64> m0 = u & 0x01010101u;
        es::simd<uint32_t, 64> m1 = (u >> 1) & 0x01010101u;
        mag = 0x01010101u + (m1 << 3) + (m0 << 2) + (m0 << 1);
    }
    es::simd<uint32_t, 64> sgn = (u >> 3) & 0x01010101u;
    es::simd<uint32_t, 64> mask = (sgn << 8) - sgn;
    return (mag ^ mask) + sgn;
}

template <int CODE>
constexpr uint32_t code_grid_bytes() {
    if constexpr (CODE == C_SOA_IQ2_XXS) return 256u * 8u;
    else if constexpr (CODE == C_SOA_IQ2_XS) return 512u * 8u;
    else if constexpr (CODE == C_SOA_IQ2_S) return 1024u * 8u;
    else if constexpr (CODE == C_SOA_IQ3_XXS) return 256u * 4u;
    else if constexpr (CODE == C_SOA_IQ3_S) return 512u * 4u;
    else if constexpr (CODE == C_SOA_IQ1_M) return 2048u * 8u;
    else return 0u;
}

template <int CODE>
constexpr bool code_is_split16() {
    return CODE == C_SOA_IQ1_M || CODE == C_SOA_IQ2_XS || CODE == C_SOA_IQ2_S ||
           CODE == C_R4_IQ2_16 || CODE == C_R4_IQ1_16;
}

template <int CODE>
constexpr bool code_has_min() {
    return CODE == C_SOA_Q4_K;
}

template <int CODE>
SYCL_ESIMD_FUNCTION ESIMD_INLINE void load_grid_slm16(int lid, const IqTables& tbl) {
    constexpr uint32_t kGB = code_grid_bytes<CODE>();
    if constexpr (kGB > 0u) {
        const uint32_t* src = nullptr;
        if constexpr (CODE == C_SOA_IQ2_XXS) src = reinterpret_cast<const uint32_t*>(tbl.iq2xxs_grid);
        else if constexpr (CODE == C_SOA_IQ2_XS) src = reinterpret_cast<const uint32_t*>(tbl.iq2xs_grid);
        else if constexpr (CODE == C_SOA_IQ2_S) src = reinterpret_cast<const uint32_t*>(tbl.iq2s_grid);
        else if constexpr (CODE == C_SOA_IQ3_XXS) src = tbl.iq3xxs_grid;
        else if constexpr (CODE == C_SOA_IQ3_S) src = tbl.iq3s_grid;
        else if constexpr (CODE == C_SOA_IQ1_M) src = reinterpret_cast<const uint32_t*>(tbl.iq1s_grid);
        constexpr uint32_t kWordsPerThread = (kGB >> 2) / 16u;
        const uint32_t w0 = static_cast<uint32_t>(lid) * kWordsPerThread;
        if constexpr (kWordsPerThread == 16u) {
            es::slm_block_store<uint32_t, 16>(w0 * 4u, es::block_load<uint32_t, 16>(src + w0));
        } else if constexpr (kWordsPerThread == 32u) {
            es::slm_block_store<uint32_t, 32>(w0 * 4u, es::block_load<uint32_t, 32>(src + w0));
        } else {
#pragma unroll
            for (uint32_t off = 0; off < kWordsPerThread; off += 64u) {
                es::slm_block_store<uint32_t, 64>((w0 + off) * 4u, es::block_load<uint32_t, 64>(src + w0 + off));
            }
        }
        es::barrier();
    }
}

// =============================================================================
// 3. Single-Subblock Decoder (ib = 0..7 of one 16x256 SOA-16 or R4_SOA16 tile)
//    Produces bw[128] (VNNI-4 32x16 int8 for dpas_s8), dw0/dw1 (16 scales), mn0 (Q4_K min).
// =============================================================================
template <int CODE>
SYCL_ESIMD_FUNCTION ESIMD_INLINE void decode_sub32_soa16(
    const uint8_t* tile_u8, int ib,
    es::simd<uint32_t, 128>& bw,
    es::simd<float, 16>& dw0, es::simd<float, 16>& dw1, es::simd<float, 16>& mn0) {

    if constexpr (CODE == C_R4_IQ3S || CODE == C_R4_IQ3XXS || CODE == C_R4_IQ2_32 ||
                  CODE == C_R4_IQ2_16 || CODE == C_R4_IQ1_16) {
        es::simd<float, 16> dsup = es::block_load<float, 16>(reinterpret_cast<const float*>(tile_u8));
        const uint32_t* sc_p = reinterpret_cast<const uint32_t*>(tile_u8 + (ib < 4 ? 64u : 128u));
        es::simd<uint32_t, 16> scb = (es::block_load<uint32_t, 16>(sc_p) >> ((ib & 3) * 8)) & 0xFFu;
        if constexpr (CODE == C_R4_IQ2_16 || CODE == C_R4_IQ1_16) {
            dw0 = dsup * es::simd<float, 16>(1u + 2u * (scb & 0x0Fu));
            dw1 = dsup * es::simd<float, 16>(1u + 2u * (scb >> 4));
        } else {
            dw0 = dsup * es::simd<float, 16>(scb);
        }
        const uint32_t* qp = reinterpret_cast<const uint32_t*>(tile_u8 + 192u) + ib * 64;
        es::simd<uint32_t, 64> q64 = es::block_load<uint32_t, 64>(qp);
        bw.template select<64, 1>(0)  = r4_unpack64_s8<CODE>(q64 & 0x0F0F0F0Fu);
        bw.template select<64, 1>(64) = r4_unpack64_s8<CODE>((q64 >> 4) & 0x0F0F0F0Fu);
    } else if constexpr (CODE == C_SOA_Q8_0) {
        const uint8_t* sp = tile_u8 + ib * 544u;
        dw0 = u16_vec_to_f32(es::block_load<uint16_t, 16>(reinterpret_cast<const uint16_t*>(sp)));
        const uint32_t* qp = reinterpret_cast<const uint32_t*>(sp + 32u);
        bw.template select<64, 1>(0)  = es::block_load<uint32_t, 64>(qp);
        bw.template select<64, 1>(64) = es::block_load<uint32_t, 64>(qp + 64u);
    } else if constexpr (CODE == C_SOA_IQ4_XS) {
        const uint32_t* w32 = reinterpret_cast<const uint32_t*>(tile_u8);
        es::simd<uint32_t, 32> hdr = es::block_load<uint32_t, 32>(w32);
        es::simd<uint32_t, 16> dh = hdr.template select<16, 1>(0);
        es::simd<uint32_t, 16> sl = hdr.template select<16, 1>(16);
        es::simd<float, 16> d = u16_lo_to_f32(dh);
        es::simd<uint32_t, 16> ls = ((sl >> (4 * ib)) & 0x0Fu) | (((dh >> (16 + 2 * ib)) & 3u) << 4);
        dw0 = d * es::simd<float, 16>(es::simd<int32_t, 16>(ls) - 32);
        es::simd<uint32_t, 64> packed = es::block_load<uint32_t, 64>(w32 + (2 + ib * 4) * 16);
        bw.template select<64, 1>(0)  = iq4_lut_bfn<64>(packed & 0x0F0F0F0Fu);
        bw.template select<64, 1>(64) = iq4_lut_bfn<64>((packed >> 4) & 0x0F0F0F0Fu);
    } else if constexpr (CODE == C_SOA_Q4_K) {
        const uint32_t* w32 = reinterpret_cast<const uint32_t*>(tile_u8);
        es::simd<uint32_t, 64> hdr = es::block_load<uint32_t, 64>(w32);
        es::simd<uint32_t, 16> dm  = hdr.template select<16, 1>(0);
        es::simd<uint32_t, 16> sc0 = hdr.template select<16, 1>(16);
        es::simd<uint32_t, 16> sc1 = hdr.template select<16, 1>(32);
        es::simd<uint32_t, 16> sc2 = hdr.template select<16, 1>(48);
        es::simd<float, 16> d = u16_lo_to_f32(dm);
        es::simd<float, 16> dmin = u16_hi_to_f32(dm);
        es::simd<uint32_t, 16> sc, mn;
        if (ib < 4) {
            sc = (sc0 >> (ib * 8)) & 63u;
            mn = (sc1 >> (ib * 8)) & 63u;
        } else {
            const int k = ib - 4;
            sc = ((sc2 >> (k * 8)) & 0x0Fu) | (((sc0 >> (k * 8 + 6)) & 3u) << 4);
            mn = ((sc2 >> (k * 8 + 4)) & 0x0Fu) | (((sc1 >> (k * 8 + 6)) & 3u) << 4);
        }
        dw0 = d * es::simd<float, 16>(sc);
        mn0 = dmin * es::simd<float, 16>(mn);
        const int g = ib >> 1;
        es::simd<uint32_t, 64> qv0 = es::block_load<uint32_t, 64>(w32 + (4 + g * 8) * 16);
        es::simd<uint32_t, 64> qv1 = es::block_load<uint32_t, 64>(w32 + (4 + g * 8 + 4) * 16);
        if (ib & 1) {
            bw.template select<64, 1>(0)  = (qv0 >> 4) & 0x0F0F0F0Fu;
            bw.template select<64, 1>(64) = (qv1 >> 4) & 0x0F0F0F0Fu;
        } else {
            bw.template select<64, 1>(0)  = qv0 & 0x0F0F0F0Fu;
            bw.template select<64, 1>(64) = qv1 & 0x0F0F0F0Fu;
        }
    } else if constexpr (CODE == C_SOA_IQ2_XXS) {
        es::simd<float, 16> d = u16_vec_to_f32(es::block_load<uint16_t, 16>(reinterpret_cast<const uint16_t*>(tile_u8)));
        const uint32_t* w32 = reinterpret_cast<const uint32_t*>(tile_u8 + 32u);
        es::simd<uint32_t, 32> ga = es::block_load<uint32_t, 32>(w32 + 2 * ib * 16);
        es::simd<uint32_t, 16> gw  = ga.template select<16, 1>(0);
        es::simd<uint32_t, 16> aux = ga.template select<16, 1>(16);
        dw0 = d * (0.5f + es::simd<float, 16>(aux >> 28)) * 0.25f;
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            es::simd<uint32_t, 16> g0, g1;
            slm_gather_u64_16(((gw >> (l * 8)) & 0xFFu) << 3, g0, g1);
            es::simd<uint32_t, 16> sgn = ksigns_7bit_16((aux >> (7 * l)) & 127u);
            bw.template select<16, 1>((2 * l + 0) * 16) = apply_4signs_16(g0, sgn & 0x0Fu);
            bw.template select<16, 1>((2 * l + 1) * 16) = apply_4signs_16(g1, (sgn >> 4) & 0x0Fu);
        }
    } else if constexpr (CODE == C_SOA_IQ2_XS) {
        es::simd<float, 16> d = u16_vec_to_f32(es::block_load<uint16_t, 16>(reinterpret_cast<const uint16_t*>(tile_u8)));
        const uint32_t* w32 = reinterpret_cast<const uint32_t*>(tile_u8 + 32u);
        es::simd<uint32_t, 16> scw = es::block_load<uint32_t, 16>(w32 + (16 + (ib >> 2)) * 16);
        es::simd<uint32_t, 16> scb = (scw >> ((ib & 3) * 8)) & 0xFFu;
        dw0 = d * (0.5f + es::simd<float, 16>(scb & 0x0Fu)) * 0.25f;
        dw1 = d * (0.5f + es::simd<float, 16>(scb >> 4)) * 0.25f;
        es::simd<uint32_t, 32> q01 = es::block_load<uint32_t, 32>(w32 + 2 * ib * 16);
        es::simd<uint32_t, 16> q0 = q01.template select<16, 1>(0);
        es::simd<uint32_t, 16> q1 = q01.template select<16, 1>(16);
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            es::simd<uint32_t, 16> qw = ((l < 2) ? q0 : q1) >> ((l & 1) * 16);
            es::simd<uint32_t, 16> g0, g1;
            slm_gather_u64_16((qw & 511u) << 3, g0, g1);
            es::simd<uint32_t, 16> sgn = ksigns_7bit_16((qw >> 9) & 127u);
            bw.template select<16, 1>((2 * l + 0) * 16) = apply_4signs_16(g0, sgn & 0x0Fu);
            bw.template select<16, 1>((2 * l + 1) * 16) = apply_4signs_16(g1, (sgn >> 4) & 0x0Fu);
        }
    } else if constexpr (CODE == C_SOA_IQ2_S) {
        es::simd<float, 16> d = u16_vec_to_f32(es::block_load<uint16_t, 16>(reinterpret_cast<const uint16_t*>(tile_u8)));
        const uint32_t* w32 = reinterpret_cast<const uint32_t*>(tile_u8 + 32u);
        es::simd<uint32_t, 16> scw = es::block_load<uint32_t, 16>(w32 + (18 + (ib >> 2)) * 16);
        es::simd<uint32_t, 16> scb = (scw >> ((ib & 3) * 8)) & 0xFFu;
        dw0 = d * (0.5f + es::simd<float, 16>(scb & 0x0Fu)) * 0.25f;
        dw1 = d * (0.5f + es::simd<float, 16>(scb >> 4)) * 0.25f;
        es::simd<uint32_t, 16> qhw = es::block_load<uint32_t, 16>(w32 + (16 + (ib >> 2)) * 16);
        es::simd<uint32_t, 16> hb = (qhw >> ((ib & 3) * 8)) & 0xFFu;
        es::simd<uint32_t, 16> qword = es::block_load<uint32_t, 16>(w32 + ib * 16);
        es::simd<uint32_t, 16> sword = es::block_load<uint32_t, 16>(w32 + (8 + ib) * 16);
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            es::simd<uint32_t, 16> gidx = ((qword >> (8 * l)) & 0xFFu) | ((hb << (8 - 2 * l)) & 0x300u);
            es::simd<uint32_t, 16> g0, g1;
            slm_gather_u64_16(gidx << 3, g0, g1);
            es::simd<uint32_t, 16> sgn = (sword >> (8 * l)) & 0xFFu;
            bw.template select<16, 1>((2 * l + 0) * 16) = apply_4signs_16(g0, sgn & 0x0Fu);
            bw.template select<16, 1>((2 * l + 1) * 16) = apply_4signs_16(g1, (sgn >> 4) & 0x0Fu);
        }
    } else if constexpr (CODE == C_SOA_IQ3_XXS) {
        es::simd<float, 16> d = u16_vec_to_f32(es::block_load<uint16_t, 16>(reinterpret_cast<const uint16_t*>(tile_u8)));
        const uint32_t* w32 = reinterpret_cast<const uint32_t*>(tile_u8 + 32u);
        es::simd<uint32_t, 32> q01 = es::block_load<uint32_t, 32>(w32 + 2 * ib * 16);
        es::simd<uint32_t, 16> q0 = q01.template select<16, 1>(0);
        es::simd<uint32_t, 16> q1 = q01.template select<16, 1>(16);
        es::simd<uint32_t, 16> aux = es::block_load<uint32_t, 16>(w32 + (16 + ib) * 16);
        dw0 = d * (0.5f + es::simd<float, 16>(aux >> 28)) * 0.5f;
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            es::simd<uint32_t, 16> sgn = ksigns_7bit_16((aux >> (7 * l)) & 127u);
            es::simd<uint32_t, 16> qw2 = (l < 2) ? q0 : q1;
            const int bsh = (l & 1) * 16;
            es::simd<uint32_t, 16> g0 = es::slm_gather<uint32_t, 16>(((qw2 >> bsh) & 0xFFu) << 2);
            es::simd<uint32_t, 16> g1 = es::slm_gather<uint32_t, 16>(((qw2 >> (bsh + 8)) & 0xFFu) << 2);
            bw.template select<16, 1>((2 * l + 0) * 16) = apply_4signs_16(g0, sgn & 0x0Fu);
            bw.template select<16, 1>((2 * l + 1) * 16) = apply_4signs_16(g1, (sgn >> 4) & 0x0Fu);
        }
    } else if constexpr (CODE == C_SOA_IQ3_S) {
        es::simd<float, 16> d = u16_vec_to_f32(es::block_load<uint16_t, 16>(reinterpret_cast<const uint16_t*>(tile_u8)));
        const uint32_t* w32 = reinterpret_cast<const uint32_t*>(tile_u8 + 32u);
        es::simd<uint32_t, 16> scw = es::block_load<uint32_t, 16>(w32 + 26 * 16);
        es::simd<uint32_t, 16> scb = (scw >> ((ib >> 1) * 8)) & 0xFFu;
        es::simd<uint32_t, 16> sc4 = (ib & 1) ? (scb >> 4) : (scb & 0x0Fu);
        dw0 = d * es::simd<float, 16>(1u + 2u * sc4);
        es::simd<uint32_t, 16> qhw = es::block_load<uint32_t, 16>(w32 + (16 + (ib >> 2)) * 16);
        es::simd<uint32_t, 16> hb = (qhw >> ((ib & 3) * 8)) & 0xFFu;
        es::simd<uint32_t, 32> q01 = es::block_load<uint32_t, 32>(w32 + 2 * ib * 16);
        es::simd<uint32_t, 16> q0 = q01.template select<16, 1>(0);
        es::simd<uint32_t, 16> q1 = q01.template select<16, 1>(16);
        es::simd<uint32_t, 16> sword = es::block_load<uint32_t, 16>(w32 + (18 + ib) * 16);
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            es::simd<uint32_t, 16> qw2 = (l < 2) ? q0 : q1;
            const int bsh = (l & 1) * 16;
            es::simd<uint32_t, 16> i0 = ((qw2 >> bsh) & 0xFFu) | ((hb << (8 - 2 * l)) & 256u);
            es::simd<uint32_t, 16> i1 = ((qw2 >> (bsh + 8)) & 0xFFu) | ((hb << (7 - 2 * l)) & 256u);
            es::simd<uint32_t, 16> g0 = es::slm_gather<uint32_t, 16>(i0 << 2);
            es::simd<uint32_t, 16> g1 = es::slm_gather<uint32_t, 16>(i1 << 2);
            es::simd<uint32_t, 16> sgn = (sword >> (8 * l)) & 0xFFu;
            bw.template select<16, 1>((2 * l + 0) * 16) = apply_4signs_16(g0, sgn & 0x0Fu);
            bw.template select<16, 1>((2 * l + 1) * 16) = apply_4signs_16(g1, (sgn >> 4) & 0x0Fu);
        }
    } else if constexpr (CODE == C_SOA_IQ1_M) {
        const uint32_t* w32 = reinterpret_cast<const uint32_t*>(tile_u8);
        es::simd<uint32_t, 32> sc01 = es::block_load<uint32_t, 32>(w32 + 12 * 16);
        es::simd<uint32_t, 16> w12 = sc01.template select<16, 1>(0);
        es::simd<uint32_t, 16> w13 = sc01.template select<16, 1>(16);
        es::simd<uint32_t, 16> s0 = w12 & 0xFFFFu, s1 = w12 >> 16;
        es::simd<uint32_t, 16> s2 = w13 & 0xFFFFu, s3 = w13 >> 16;
        es::simd<uint32_t, 16> d_u32 = (s0 >> 12) | ((s1 >> 8) & 0x00F0u) | ((s2 >> 4) & 0x0F00u) | (s3 & 0xF000u);
        es::simd<float, 16> d = u16_vec_to_f32(es::simd<uint16_t, 16>(d_u32)) * 0.125f;
        es::simd<uint32_t, 16> sw = (ib < 2) ? s0 : (ib < 4) ? s1 : (ib < 6) ? s2 : s3;
        const int sh0 = 6 * (ib & 1);
        dw0 = d * es::simd<float, 16>(2u * ((sw >> sh0) & 7u) + 1u);
        dw1 = d * es::simd<float, 16>(2u * ((sw >> (sh0 + 3)) & 7u) + 1u);
        es::simd<uint32_t, 16> qword = es::block_load<uint32_t, 16>(w32 + ib * 16);
        es::simd<uint32_t, 16> qhw = es::block_load<uint32_t, 16>(w32 + (8 + (ib >> 1)) * 16);
        es::simd<uint32_t, 16> hb2 = (ib & 1) ? (qhw >> 16) : (qhw & 0xFFFFu);
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            es::simd<uint32_t, 16> hb = (l < 2) ? (hb2 & 0xFFu) : (hb2 >> 8);
            es::simd<uint32_t, 16> gidx = ((qword >> (8 * l)) & 0xFFu) |
                                          ((l & 1) ? ((hb << 4) & 0x700u) : ((hb << 8) & 0x700u));
            es::simd<uint32_t, 16> g0, g1;
            slm_gather_u64_16(gidx << 3, g0, g1);
            es::simd<uint32_t, 16> d4(0x01010101u);
            d4.merge(0xFFFFFFFFu, (hb & ((l & 1) ? 0x80u : 0x08u)) != 0u);
            es::simd<int8_t, 64> d8 = d4.template bit_cast_view<int8_t>();
            es::simd<int8_t, 64> r0 = g0.template bit_cast_view<int8_t>() + d8;
            es::simd<int8_t, 64> r1 = g1.template bit_cast_view<int8_t>() + d8;
            bw.template select<16, 1>((2 * l + 0) * 16) = r0.template bit_cast_view<uint32_t>();
            bw.template select<16, 1>((2 * l + 1) * 16) = r1.template bit_cast_view<uint32_t>();
        }
    }
}

// =============================================================================
// 4. Accumulators (NT=1, NT=8, NT=16 for Dense; CNT=1..4 for MoE Verify/Prefill)
// =============================================================================
template <int CODE, int NT>
SYCL_ESIMD_FUNCTION ESIMD_INLINE void dpas_accum_dense(
    const es::simd<uint32_t, 128>& bw,
    const es::simd<float, 16>& dw0, const es::simd<float, 16>& dw1, const es::simd<float, 16>& mn0,
    const Q81Blk* X_raw, const Q81Tile8* X_t8, const Q81Tile8Split* X_sp8,
    int t_tile, int nb32, int kb32,
    es::simd<float, 16> acc[NT]) {

    constexpr bool kSp = code_is_split16<CODE>();
    constexpr bool kMn = code_has_min<CODE>();

    if constexpr (NT == 1) {
        const Q81Blk* xb = X_raw + kb32;
        const float dx = xb->d;
        es::simd<int, 8> xv = es::block_load<int, 8>(reinterpret_cast<const int*>(xb->qs));
        es::simd<int, 64> aw = 0;
        if constexpr (!kSp) {
            aw.template select<8, 1>(0) = xv;
            es::simd<int, 128> dots = dpas_s8(bw, aw);
            acc[0] += (dw0 * dx) * es::simd<float, 16>(dots.template select<16, 1>(0));
            if constexpr (kMn) acc[0] -= mn0 * xb->s;
        } else {
            aw.template select<4, 1>(0)  = xv.template select<4, 1>(0);
            aw.template select<4, 1>(12) = xv.template select<4, 1>(4);
            es::simd<int, 128> dots = dpas_s8(bw, aw);
            es::simd<float, 16> d0 = dots.template select<16, 1>(0);
            es::simd<float, 16> d1 = dots.template select<16, 1>(16);
            acc[0] += dx * (dw0 * d0 + dw1 * d1);
        }
    } else if constexpr (NT == 16) {
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            dpas_accum_dense<CODE, 8>(bw, dw0, dw1, mn0, X_raw, X_t8, X_sp8, t_tile * 2 + half, nb32, kb32, acc + half * 8);
        }
    } else { // NT == 8
        const size_t x_idx = static_cast<size_t>(t_tile) * static_cast<size_t>(nb32) + static_cast<size_t>(kb32);
        const Q81Tile8* xt = X_t8 + x_idx;
        es::simd<float, 8> vd = es::block_load<float, 8>(xt->d);
        if constexpr (!kSp) {
            es::simd<float, 8> vs;
            if constexpr (kMn) vs = es::block_load<float, 8>(xt->s);
            es::simd<int, 64> aw = es::block_load<int, 64>(xt->qs);
            es::simd<int, 128> dots = dpas_s8(bw, aw);
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                es::simd<float, 16> di = dots.template select<16, 1>(e * 16);
                acc[e] += (dw0 * static_cast<float>(vd[e])) * di;
                if constexpr (kMn) acc[e] -= mn0 * static_cast<float>(vs[e]);
            }
        } else {
            const Q81Tile8Split* xsp = X_sp8 + x_idx;
#pragma unroll
            for (int quad = 0; quad < 2; ++quad) {
                es::simd<int, 64> aw = es::block_load<int, 64>(xsp->qs[quad]);
                es::simd<int, 128> dots = dpas_s8(bw, aw);
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const int idx = quad * 4 + e;
                    es::simd<float, 16> d0 = dots.template select<16, 1>((2 * e + 0) * 16);
                    es::simd<float, 16> d1 = dots.template select<16, 1>((2 * e + 1) * 16);
                    acc[idx] += static_cast<float>(vd[idx]) * (dw0 * d0 + dw1 * d1);
                }
            }
        }
    }
}

// =============================================================================
// 5. Dense Trunk & LM-Head Kernel (Bit-Exact Across NT=1, 8, 16!)
//    - K_SPLIT=true  (WG=16 K-split): optimal for N <= 32768 (full XVE saturation + SLM grid sharing!)
//    - K_SPLIT=false (WG=16 tile-parallel): optimal for huge N (e.g. output.weight N=262144, ZERO reduction!)
// =============================================================================
template <int CODE, int NT, bool K_SPLIT>
void launch_esimd_dense_k(sycl::queue& q, const uint8_t* W, int N, int K, int M,
                          const Q81Blk* q_raw, const Q81Tile8* q_tile8, const Q81Tile8Split* q_split8,
                          float* Y, const IqTables& tbl) {
    constexpr int WG = 16;
    constexpr uint32_t kGB = code_grid_bytes<CODE>();
    constexpr size_t kTileBytes = iq_soa16_tile_bytes(CODE);
    const int nsb = K >> 8;
    const int nb32 = K >> 5;
    const int n_tiles_n = (N + 15) >> 4;
    const int n_tiles_t = (NT == 1) ? 1 : ((M + NT - 1) / NT);
    const size_t nwg_n = K_SPLIT ? static_cast<size_t>(n_tiles_n) : static_cast<size_t>((n_tiles_n + WG - 1) / WG);
    const size_t total_wg = nwg_n * static_cast<size_t>(n_tiles_t);

#if NCSY_HAVE_GRF_PROPS
    auto props = sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<128>};
#endif
    q.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::nd_range<1>(total_wg * WG, WG),
#if NCSY_HAVE_GRF_PROPS
            props,
#endif
            [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                // Parallel multi-token K-split reduction: 1 barrier total instead of 2*NT barriers!
                constexpr uint32_t kParRed = (K_SPLIT && NT <= 8) ? static_cast<uint32_t>(NT) : 1u;
                constexpr uint32_t kRedBytes = K_SPLIT ? (kParRed * static_cast<uint32_t>(WG) * 16u * 4u) : 0u;
                constexpr uint32_t kSlmBytes = kGB + kRedBytes;
                if constexpr (kSlmBytes > 0u) es::slm_init<kSlmBytes>();

                const int wg_id = static_cast<int>(it.get_group(0));
                const int lid = static_cast<int>(it.get_local_id(0));
                const int t_tile = wg_id / static_cast<int>(nwg_n);
                const int nw = wg_id % static_cast<int>(nwg_n);

                load_grid_slm16<CODE>(lid, tbl);

                const int nt = K_SPLIT ? nw : (nw * WG + lid);
                const bool valid_nt = (nt < n_tiles_n);

                es::simd<float, 16> acc[NT];
#pragma unroll
                for (int t = 0; t < NT; ++t) acc[t] = 0.0f;

                if (valid_nt) {
                    const uint8_t* w_tile_base = W + static_cast<size_t>(nt) * static_cast<size_t>(nsb) * kTileBytes;
                    const int sb_beg = K_SPLIT ? lid : 0;
                    const int sb_step = K_SPLIT ? WG : 1;
                    for (int sb = sb_beg; sb < nsb; sb += sb_step) {
                        const uint8_t* tp = w_tile_base + static_cast<size_t>(sb) * kTileBytes;
                        for (int ib = 0; ib < 8; ++ib) {
                            es::simd<uint32_t, 128> bw;
                            es::simd<float, 16> dw0, dw1, mn0;
                            decode_sub32_soa16<CODE>(tp, ib, bw, dw0, dw1, mn0);
                            dpas_accum_dense<CODE, NT>(bw, dw0, dw1, mn0, q_raw, q_tile8, q_split8, t_tile, nb32, sb * 8 + ib, acc);
                        }
                    }
                }

                if constexpr (K_SPLIT) {
                    const int n0 = nt * 16;
                    const int t0 = t_tile * NT;
                    if constexpr (NT <= 8) {
#pragma unroll
                        for (int t = 0; t < NT; ++t) {
                            es::slm_block_store<float, 16>(kGB + (static_cast<uint32_t>(t) * static_cast<uint32_t>(WG) + static_cast<uint32_t>(lid)) * 64u, acc[t]);
                        }
                        es::barrier();
                        if (lid < NT && (t0 + lid) < M) {
                            es::simd<float, 16> sum = 0.0f;
                            const uint32_t base = kGB + static_cast<uint32_t>(lid) * static_cast<uint32_t>(WG) * 64u;
#pragma unroll
                            for (int p = 0; p < WG; ++p)
                                sum += es::slm_block_load<float, 16>(base + static_cast<uint32_t>(p) * 64u);
                            float* yp = Y + static_cast<size_t>(t0 + lid) * static_cast<size_t>(N) + n0;
                            if (n0 + 16 <= N) es::block_store<float, 16>(yp, sum);
                            else for (int rr = 0; rr < N - n0; ++rr) yp[rr] = sum[rr];
                        }
                    } else {
#pragma unroll
                        for (int t = 0; t < NT; ++t) {
                            es::slm_block_store<float, 16>(kGB + static_cast<uint32_t>(lid) * 64u, acc[t]);
                            es::barrier();
                            if (lid == 0 && (t0 + t) < M) {
                                es::simd<float, 16> sum = 0.0f;
#pragma unroll
                                for (int p = 0; p < WG; ++p)
                                    sum += es::slm_block_load<float, 16>(kGB + static_cast<uint32_t>(p) * 64u);
                                float* yp = Y + static_cast<size_t>(t0 + t) * static_cast<size_t>(N) + n0;
                                if (n0 + 16 <= N) es::block_store<float, 16>(yp, sum);
                                else for (int rr = 0; rr < N - n0; ++rr) yp[rr] = sum[rr];
                            }
                            es::barrier();
                        }
                    }
                } else {
                    if (valid_nt) {
                        const int n0 = nt * 16;
                        const int t0 = t_tile * NT;
#pragma unroll
                        for (int t = 0; t < NT; ++t) {
                            if (t0 + t < M) {
                                float* yp = Y + static_cast<size_t>(t0 + t) * static_cast<size_t>(N) + n0;
                                if (n0 + 16 <= N) es::block_store<float, 16>(yp, acc[t]);
                                else for (int rr = 0; rr < N - n0; ++rr) yp[rr] = acc[t][rr];
                            }
                        }
                    }
                }
            });
    });
}

// =============================================================================
// 6. MoE Expert ESIMD Kernels (T=1 Multi, T=2..8 Deduplicated Batch, T>=9 Grouped)
//    - W1 (nsb=3, K=768, N=4096):  K_SPLIT=false (WG=16 processes 256 rows/WG, zero reduction!)
//    - W2 (nsb=16, K=4096, N=768): K_SPLIT=true  (WG=16 K-split 1 sb/thread + ReLU^2 zero-skip!)
//    Both T=1 and T=2..8 use the EXACT same K_SPLIT & reduction order -> 100% BIT-EXACT!
// =============================================================================
template <int CODE, bool K_SPLIT, bool ZERO_SKIP>
void launch_esimd_moe_multi_k(sycl::queue& q, const MultiItem* items_d, int nitems, int N, int K,
                              const Q81Blk* q_raw, bool shared_x, const IqTables& tbl) {
    constexpr int WG = 16;
    constexpr uint32_t kGB = code_grid_bytes<CODE>();
    constexpr size_t kTileBytes = iq_soa16_tile_bytes(CODE);
    const int nsb = K >> 8;
    const int nb32 = K >> 5;
    const int n_tiles_n = N >> 4;
    const size_t nwg_per_item = K_SPLIT ? static_cast<size_t>(n_tiles_n) : static_cast<size_t>((n_tiles_n + WG - 1) / WG);
    const size_t total_wg = static_cast<size_t>(nitems) * nwg_per_item;

#if NCSY_HAVE_GRF_PROPS
    auto props = sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<128>};
#endif
    q.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::nd_range<1>(total_wg * WG, WG),
#if NCSY_HAVE_GRF_PROPS
            props,
#endif
            [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                constexpr uint32_t kRedBytes = K_SPLIT ? (static_cast<uint32_t>(WG) * 16u * 4u) : 0u;
                constexpr uint32_t kSlmBytes = kGB + kRedBytes;
                if constexpr (kSlmBytes > 0u) es::slm_init<kSlmBytes>();

                const int wg_id = static_cast<int>(it.get_group(0));
                const int lid = static_cast<int>(it.get_local_id(0));
                const int idx = wg_id / static_cast<int>(nwg_per_item);
                const int nw = wg_id % static_cast<int>(nwg_per_item);

                load_grid_slm16<CODE>(lid, tbl);

                const MultiItem m = items_d[idx];
                const Q81Blk* xr = shared_x ? q_raw : (q_raw + static_cast<size_t>(idx) * static_cast<size_t>(nb32));
                const int nt = K_SPLIT ? nw : (nw * WG + lid);
                const bool valid_nt = (nt < n_tiles_n);

                es::simd<float, 16> acc[1];
                acc[0] = 0.0f;

                if (valid_nt) {
                    const uint8_t* w_tile_base = m.W + static_cast<size_t>(nt) * static_cast<size_t>(nsb) * kTileBytes;
                    const int sb_beg = K_SPLIT ? lid : 0;
                    const int sb_step = K_SPLIT ? WG : 1;
                    for (int sb = sb_beg; sb < nsb; sb += sb_step) {
                        const uint8_t* tp = w_tile_base + static_cast<size_t>(sb) * kTileBytes;
                        for (int ib = 0; ib < 8; ++ib) {
                            const int kb32 = sb * 8 + ib;
                            if constexpr (ZERO_SKIP) {
                                if (xr[kb32].d == 0.0f) continue;
                            }
                            es::simd<uint32_t, 128> bw;
                            es::simd<float, 16> dw0, dw1, mn0;
                            decode_sub32_soa16<CODE>(tp, ib, bw, dw0, dw1, mn0);
                            dpas_accum_dense<CODE, 1>(bw, dw0, dw1, mn0, xr, nullptr, nullptr, 0, nb32, kb32, acc);
                        }
                    }
                }

                if constexpr (K_SPLIT) {
                    es::slm_block_store<float, 16>(kGB + static_cast<uint32_t>(lid) * 64u, acc[0]);
                    es::barrier();
                    if (lid == 0) {
                        es::simd<float, 16> sum = 0.0f;
#pragma unroll
                        for (int p = 0; p < WG; ++p)
                            sum += es::slm_block_load<float, 16>(kGB + static_cast<uint32_t>(p) * 64u);
                        es::block_store<float, 16>(m.y + nt * 16, sum);
                    }
                } else {
                    if (valid_nt) es::block_store<float, 16>(m.y + nt * 16, acc[0]);
                }
            });
    });
}

// Deduplicated T=2..8 verify MoE kernel: cnt=1..4 tokens sharing an expert run in ONE DPAS instruction!
template <int CODE, bool K_SPLIT, bool ZERO_SKIP>
void launch_esimd_moe_batch_k(sycl::queue& q, const BatchMultiItem* bitems_d, int max_items,
                              const int32_t* d_nitems, int N, int K, const float* x_base,
                              const Q81Blk* q_raw, const IqTables& tbl) {
    constexpr int WG = 16;
    constexpr uint32_t kGB = code_grid_bytes<CODE>();
    constexpr size_t kTileBytes = iq_soa16_tile_bytes(CODE);
    constexpr bool kSp = code_is_split16<CODE>();
    constexpr bool kMn = code_has_min<CODE>();
    const int nsb = K >> 8;
    const int nb32 = K >> 5;
    const int n_tiles_n = N >> 4;
    const size_t nwg_per_item = K_SPLIT ? static_cast<size_t>(n_tiles_n) : static_cast<size_t>((n_tiles_n + WG - 1) / WG);
    const size_t total_wg = static_cast<size_t>(max_items) * nwg_per_item;

#if NCSY_HAVE_GRF_PROPS
    auto props = sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<128>};
#endif
    q.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::nd_range<1>(total_wg * WG, WG),
#if NCSY_HAVE_GRF_PROPS
            props,
#endif
            [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                constexpr uint32_t kRedBytes = K_SPLIT ? (4u * static_cast<uint32_t>(WG) * 16u * 4u) : 0u;
                constexpr uint32_t kSlmBytes = kGB + kRedBytes;
                if constexpr (kSlmBytes > 0u) es::slm_init<kSlmBytes>();

                const int wg_id = static_cast<int>(it.get_group(0));
                const int lid = static_cast<int>(it.get_local_id(0));
                const int idx = wg_id / static_cast<int>(nwg_per_item);
                const int nw = wg_id % static_cast<int>(nwg_per_item);

                // idx is uniform across all 16 threads in this WG -> exit BEFORE loading SLM codebook!
                if (d_nitems && idx >= d_nitems[0]) return;
                const BatchMultiItem m = bitems_d[idx];
                const int cnt = m.cnt;
                if (cnt <= 0) return;

                load_grid_slm16<CODE>(lid, tbl);

                const Q81Blk* xr[4];
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    const int cc = (c < cnt) ? c : 0;
                    const size_t row_idx = static_cast<size_t>(m.x[cc] - x_base) / static_cast<size_t>(K);
                    xr[c] = q_raw + row_idx * static_cast<size_t>(nb32);
                }

                const int nt = K_SPLIT ? nw : (nw * WG + lid);
                const bool valid_nt = (nt < n_tiles_n);

                es::simd<float, 16> acc[4];
#pragma unroll
                for (int c = 0; c < 4; ++c) acc[c] = 0.0f;

                if (valid_nt) {
                    const uint8_t* w_tile_base = m.W + static_cast<size_t>(nt) * static_cast<size_t>(nsb) * kTileBytes;
                    const int sb_beg = K_SPLIT ? lid : 0;
                    const int sb_step = K_SPLIT ? WG : 1;
                    for (int sb = sb_beg; sb < nsb; sb += sb_step) {
                        const uint8_t* tp = w_tile_base + static_cast<size_t>(sb) * kTileBytes;
                        for (int ib = 0; ib < 8; ++ib) {
                            const int kb32 = sb * 8 + ib;
                            float d_c[4];
                            bool any_nz = false;
#pragma unroll
                            for (int c = 0; c < 4; ++c) {
                                d_c[c] = (c < cnt) ? xr[c][kb32].d : 0.0f;
                                if (d_c[c] != 0.0f) any_nz = true;
                            }
                            if constexpr (ZERO_SKIP) {
                                if (!any_nz) continue;
                            }
                            es::simd<uint32_t, 128> bw;
                            es::simd<float, 16> dw0, dw1, mn0;
                            decode_sub32_soa16<CODE>(tp, ib, bw, dw0, dw1, mn0);

                            es::simd<int, 64> aw = 0;
                            if constexpr (!kSp) {
#pragma unroll
                                for (int c = 0; c < 4; ++c) {
                                    if (c < cnt)
                                        aw.template select<8, 1>(c * 8) = es::block_load<int, 8>(reinterpret_cast<const int*>(xr[c][kb32].qs));
                                }
                                es::simd<int, 128> dots = dpas_s8(bw, aw);
#pragma unroll
                                for (int c = 0; c < 4; ++c) {
                                    if (c < cnt && d_c[c] != 0.0f) {
                                        acc[c] += (dw0 * d_c[c]) * es::simd<float, 16>(dots.template select<16, 1>(c * 16));
                                        if constexpr (kMn) acc[c] -= mn0 * xr[c][kb32].s;
                                    }
                                }
                            } else {
                                // 4 tokens x 2 halves = 8 rows = ONE single dpas_s8!
#pragma unroll
                                for (int c = 0; c < 4; ++c) {
                                    if (c < cnt) {
                                        es::simd<int, 8> xv = es::block_load<int, 8>(reinterpret_cast<const int*>(xr[c][kb32].qs));
                                        aw.template select<4, 1>((2 * c + 0) * 8)     = xv.template select<4, 1>(0);
                                        aw.template select<4, 1>((2 * c + 1) * 8 + 4) = xv.template select<4, 1>(4);
                                    }
                                }
                                es::simd<int, 128> dots = dpas_s8(bw, aw);
#pragma unroll
                                for (int c = 0; c < 4; ++c) {
                                    if (c < cnt && d_c[c] != 0.0f) {
                                        es::simd<float, 16> d0 = dots.template select<16, 1>((2 * c + 0) * 16);
                                        es::simd<float, 16> d1 = dots.template select<16, 1>((2 * c + 1) * 16);
                                        acc[c] += d_c[c] * (dw0 * d0 + dw1 * d1);
                                    }
                                }
                            }
                        }
                    }
                }

                if constexpr (K_SPLIT) {
                    for (int c = 0; c < cnt; ++c) {
                        es::slm_block_store<float, 16>(kGB + (static_cast<uint32_t>(c) * static_cast<uint32_t>(WG) + static_cast<uint32_t>(lid)) * 64u, acc[c]);
                    }
                    es::barrier();
                    if (lid < cnt) {
                        es::simd<float, 16> sum = 0.0f;
                        const uint32_t base = kGB + static_cast<uint32_t>(lid) * static_cast<uint32_t>(WG) * 64u;
#pragma unroll
                        for (int p = 0; p < WG; ++p)
                            sum += es::slm_block_load<float, 16>(base + static_cast<uint32_t>(p) * 64u);
                        es::block_store<float, 16>(m.y[lid] + nt * 16, sum);
                    }
                } else {
                    if (valid_nt) {
                        for (int c = 0; c < cnt; ++c) es::block_store<float, 16>(m.y[c] + nt * 16, acc[c]);
                    }
                }
            });
    });
}

// Prefill grouped MoE kernel: each Tile holds up to 8 rows (processes 1..8 rows in 1-2 DPAS calls per subblock!).
template <int CODE, bool K_SPLIT>
void launch_esimd_moe_grouped_k(sycl::queue& q, const Tile* tiles_d, int ntiles, int N, int K,
                                const Q81Blk* q_raw, float* Y, const int32_t* ymap, const IqTables& tbl) {
    constexpr int WG = 16;
    constexpr uint32_t kGB = code_grid_bytes<CODE>();
    constexpr size_t kTileBytes = iq_soa16_tile_bytes(CODE);
    constexpr bool kSp = code_is_split16<CODE>();
    constexpr bool kMn = code_has_min<CODE>();
    const int nsb = K >> 8;
    const int nb32 = K >> 5;
    const int n_tiles_n = N >> 4;
    const size_t nwg_per_tile = K_SPLIT ? static_cast<size_t>(n_tiles_n) : static_cast<size_t>((n_tiles_n + WG - 1) / WG);
    const size_t total_wg = static_cast<size_t>(ntiles) * nwg_per_tile;

#if NCSY_HAVE_GRF_PROPS
    auto props = sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<128>};
#endif
    q.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::nd_range<1>(total_wg * WG, WG),
#if NCSY_HAVE_GRF_PROPS
            props,
#endif
            [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                constexpr uint32_t kRedBytes = K_SPLIT ? (static_cast<uint32_t>(WG) * 16u * 4u) : 0u;
                constexpr uint32_t kSlmBytes = kGB + kRedBytes;
                if constexpr (kSlmBytes > 0u) es::slm_init<kSlmBytes>();

                const int wg_id = static_cast<int>(it.get_group(0));
                const int lid = static_cast<int>(it.get_local_id(0));
                const int ti = wg_id / static_cast<int>(nwg_per_tile);
                const int nw = wg_id % static_cast<int>(nwg_per_tile);

                load_grid_slm16<CODE>(lid, tbl);

                const Tile tl = tiles_d[ti];
                const int nr = tl.nrows;  // <= 8
                const int nt = K_SPLIT ? nw : (nw * WG + lid);
                const bool valid_nt = (nt < n_tiles_n);

                es::simd<float, 16> acc[8];
#pragma unroll
                for (int r = 0; r < 8; ++r) acc[r] = 0.0f;

                if (valid_nt && nr > 0) {
                    const uint8_t* w_tile_base = tl.W + static_cast<size_t>(nt) * static_cast<size_t>(nsb) * kTileBytes;
                    const int sb_beg = K_SPLIT ? lid : 0;
                    const int sb_step = K_SPLIT ? WG : 1;
                    for (int sb = sb_beg; sb < nsb; sb += sb_step) {
                        const uint8_t* tp = w_tile_base + static_cast<size_t>(sb) * kTileBytes;
                        for (int ib = 0; ib < 8; ++ib) {
                            const int kb32 = sb * 8 + ib;
                            es::simd<uint32_t, 128> bw;
                            es::simd<float, 16> dw0, dw1, mn0;
                            decode_sub32_soa16<CODE>(tp, ib, bw, dw0, dw1, mn0);

                            if constexpr (!kSp) {
                                es::simd<int, 64> aw = 0;
                                for (int r = 0; r < nr; ++r) {
                                    const Q81Blk* xb = q_raw + static_cast<size_t>(tl.row0 + r) * static_cast<size_t>(nb32) + kb32;
                                    aw.template select<8, 1>(r * 8) = es::block_load<int, 8>(reinterpret_cast<const int*>(xb->qs));
                                }
                                es::simd<int, 128> dots = dpas_s8(bw, aw);
                                for (int r = 0; r < nr; ++r) {
                                    const Q81Blk* xb = q_raw + static_cast<size_t>(tl.row0 + r) * static_cast<size_t>(nb32) + kb32;
                                    acc[r] += (dw0 * xb->d) * es::simd<float, 16>(dots.template select<16, 1>(r * 16));
                                    if constexpr (kMn) acc[r] -= mn0 * xb->s;
                                }
                            } else {
                                for (int q0 = 0; q0 < nr; q0 += 4) {
                                    const int qc = (nr - q0 < 4) ? (nr - q0) : 4;
                                    es::simd<int, 64> aw = 0;
                                    for (int e = 0; e < qc; ++e) {
                                        const Q81Blk* xb = q_raw + static_cast<size_t>(tl.row0 + q0 + e) * static_cast<size_t>(nb32) + kb32;
                                        es::simd<int, 8> xv = es::block_load<int, 8>(reinterpret_cast<const int*>(xb->qs));
                                        aw.template select<4, 1>((2 * e + 0) * 8)     = xv.template select<4, 1>(0);
                                        aw.template select<4, 1>((2 * e + 1) * 8 + 4) = xv.template select<4, 1>(4);
                                    }
                                    es::simd<int, 128> dots = dpas_s8(bw, aw);
                                    for (int e = 0; e < qc; ++e) {
                                        const Q81Blk* xb = q_raw + static_cast<size_t>(tl.row0 + q0 + e) * static_cast<size_t>(nb32) + kb32;
                                        es::simd<float, 16> d0 = dots.template select<16, 1>((2 * e + 0) * 16);
                                        es::simd<float, 16> d1 = dots.template select<16, 1>((2 * e + 1) * 16);
                                        acc[q0 + e] += xb->d * (dw0 * d0 + dw1 * d1);
                                    }
                                }
                            }
                        }
                    }
                }

                if constexpr (K_SPLIT) {
                    for (int r = 0; r < nr; ++r) {
                        es::slm_block_store<float, 16>(kGB + static_cast<uint32_t>(lid) * 64u, acc[r]);
                        es::barrier();
                        if (lid == 0) {
                            es::simd<float, 16> sum = 0.0f;
#pragma unroll
                            for (int p = 0; p < WG; ++p)
                                sum += es::slm_block_load<float, 16>(kGB + static_cast<uint32_t>(p) * 64u);
                            const int yr = ymap ? ymap[tl.row0 + r] : (tl.row0 + r);
                            es::block_store<float, 16>(Y + static_cast<size_t>(yr) * static_cast<size_t>(N) + nt * 16, sum);
                        }
                        es::barrier();
                    }
                } else {
                    if (valid_nt) {
                        for (int r = 0; r < nr; ++r) {
                            const int yr = ymap ? ymap[tl.row0 + r] : (tl.row0 + r);
                            es::block_store<float, 16>(Y + static_cast<size_t>(yr) * static_cast<size_t>(N) + nt * 16, acc[r]);
                        }
                    }
                }
            });
    });
}

template <int CODE>
void dispatch_dense_code(sycl::queue& q, const uint8_t* W, int N, int K, int M,
                         const Q81Blk* q_raw, const Q81Tile8* q_tile8, const Q81Tile8Split* q_split8,
                         float* Y, const IqTables& tbl) {
    // Use K_SPLIT=true for decode/verify (M <= 8) when N <= 32768 and nsb >= 8 (100% bit-exact across M=1 and M=2..8!).
    // For prefill (M >= 9), N*M/16 already saturates all Xe2 cores -> K_SPLIT=false eliminates all SLM reduction barriers!
    const bool ks = (M <= 8) && (N <= 32768) && ((K >> 8) >= 8);
    if (M == 1) {
        if (ks) launch_esimd_dense_k<CODE, 1, true>(q, W, N, K, M, q_raw, q_tile8, q_split8, Y, tbl);
        else    launch_esimd_dense_k<CODE, 1, false>(q, W, N, K, M, q_raw, q_tile8, q_split8, Y, tbl);
    } else if (M <= 8) {
        if (ks) launch_esimd_dense_k<CODE, 8, true>(q, W, N, K, M, q_raw, q_tile8, q_split8, Y, tbl);
        else    launch_esimd_dense_k<CODE, 8, false>(q, W, N, K, M, q_raw, q_tile8, q_split8, Y, tbl);
    } else {
        launch_esimd_dense_k<CODE, 16, false>(q, W, N, K, M, q_raw, q_tile8, q_split8, Y, tbl);
    }
}

}  // namespace

void iq_quant_x(sycl::queue& q, const float* X, int M, int K,
                Q81Blk* q_raw, Q81Tile8* q_tile8, Q81Tile8Split* q_split8) {
    iq_quant_impl<false>(q, X, M, K, q_raw, q_tile8, q_split8);
}

void iq_relu2_quant_x(sycl::queue& q, const float* H, int M, int K,
                      Q81Blk* q_raw, Q81Tile8* q_tile8, Q81Tile8Split* q_split8) {
    iq_quant_impl<true>(q, H, M, K, q_raw, q_tile8, q_split8);
}

#define NCSY_DISPATCH_IQ_CODE(CODE_VAR, FN) \
    switch (CODE_VAR) { \
        case C_R4_IQ3S:     FN(C_R4_IQ3S);     return true; \
        case C_R4_IQ3XXS:   FN(C_R4_IQ3XXS);   return true; \
        case C_R4_IQ2_32:   FN(C_R4_IQ2_32);   return true; \
        case C_R4_IQ2_16:   FN(C_R4_IQ2_16);   return true; \
        case C_R4_IQ1_16:   FN(C_R4_IQ1_16);   return true; \
        case C_SOA_IQ1_M:   FN(C_SOA_IQ1_M);   return true; \
        case C_SOA_IQ2_XXS: FN(C_SOA_IQ2_XXS); return true; \
        case C_SOA_IQ2_XS:  FN(C_SOA_IQ2_XS);  return true; \
        case C_SOA_IQ2_S:   FN(C_SOA_IQ2_S);   return true; \
        case C_SOA_IQ3_XXS: FN(C_SOA_IQ3_XXS); return true; \
        case C_SOA_IQ3_S:   FN(C_SOA_IQ3_S);   return true; \
        case C_SOA_IQ4_XS:  FN(C_SOA_IQ4_XS);  return true; \
        case C_SOA_Q4_K:    FN(C_SOA_Q4_K);    return true; \
        case C_SOA_Q8_0:    FN(C_SOA_Q8_0);    return true; \
        default:            return false; \
    }

bool iq_esimd_dense(sycl::queue& q, int code, const uint8_t* W, int N, int K, int M,
                    const Q81Blk* q_raw, const Q81Tile8* q_tile8, const Q81Tile8Split* q_split8,
                    float* Y, const IqTables& tbl) {
    if (N <= 0 || (K & 255) != 0 || M <= 0) return false;
#define DO_DENSE(C) dispatch_dense_code<C>(q, W, N, K, M, q_raw, q_tile8, q_split8, Y, tbl)
    NCSY_DISPATCH_IQ_CODE(code, DO_DENSE)
#undef DO_DENSE
}

bool iq_esimd_moe_multi(sycl::queue& q, int code, const MultiItem* items_d, int nitems, int N, int K,
                        const Q81Blk* q_raw, bool shared_x, const IqTables& tbl) {
    if (nitems <= 0 || (N & 15) != 0 || (K & 255) != 0) return false;
    const bool ks = ((K >> 8) >= 8);
    if (ks) {
#define DO_MULTI_W2(C) launch_esimd_moe_multi_k<C, true, true>(q, items_d, nitems, N, K, q_raw, shared_x, tbl)
        NCSY_DISPATCH_IQ_CODE(code, DO_MULTI_W2)
#undef DO_MULTI_W2
    } else {
#define DO_MULTI_W1(C) launch_esimd_moe_multi_k<C, false, false>(q, items_d, nitems, N, K, q_raw, shared_x, tbl)
        NCSY_DISPATCH_IQ_CODE(code, DO_MULTI_W1)
#undef DO_MULTI_W1
    }
}

bool iq_esimd_moe_batch(sycl::queue& q, int code, const BatchMultiItem* bitems_d, int max_items,
                        const int32_t* d_nitems, int N, int K, const float* x_base,
                        const Q81Blk* q_raw, const IqTables& tbl) {
    if (max_items <= 0 || (N & 15) != 0 || (K & 255) != 0) return false;
    const bool ks = ((K >> 8) >= 8);
    if (ks) {
#define DO_BATCH_W2(C) launch_esimd_moe_batch_k<C, true, true>(q, bitems_d, max_items, d_nitems, N, K, x_base, q_raw, tbl)
        NCSY_DISPATCH_IQ_CODE(code, DO_BATCH_W2)
#undef DO_BATCH_W2
    } else {
#define DO_BATCH_W1(C) launch_esimd_moe_batch_k<C, false, false>(q, bitems_d, max_items, d_nitems, N, K, x_base, q_raw, tbl)
        NCSY_DISPATCH_IQ_CODE(code, DO_BATCH_W1)
#undef DO_BATCH_W1
    }
}

bool iq_esimd_moe_grouped(sycl::queue& q, int code, const Tile* tiles_d, int ntiles, int N, int K,
                          const Q81Blk* q_raw, float* Y, const int32_t* ymap, const IqTables& tbl) {
    if (ntiles <= 0 || (N & 15) != 0 || (K & 255) != 0) return false;
    // Eliminate SLM reduction barriers when tile count already saturates all Xe2 cores!
    const bool ks = ((K >> 8) >= 8) && (ntiles < 32);
    if (ks) {
#define DO_GRP_W2(C) launch_esimd_moe_grouped_k<C, true>(q, tiles_d, ntiles, N, K, q_raw, Y, ymap, tbl)
        NCSY_DISPATCH_IQ_CODE(code, DO_GRP_W2)
#undef DO_GRP_W2
    } else {
#define DO_GRP_W1(C) launch_esimd_moe_grouped_k<C, false>(q, tiles_d, ntiles, N, K, q_raw, Y, ymap, tbl)
        NCSY_DISPATCH_IQ_CODE(code, DO_GRP_W1)
#undef DO_GRP_W1
    }
}

}  // namespace ncsy
