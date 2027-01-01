// =============================================================================
// ncsy_iq_esimd.cpp - Cleanroom Wave-2 Pure-ESIMD Xe2 INT8 XMX DPAS kernels
// for NemoChonk GSQ-RCO GGUF models on Intel Arc Battlemage (bmg-g31 / bmg-g21).
//
// Wave-2 Upgrades:
//   - Single-pass ESIMD GRF128 activation quantizers (dense + fused MoE gather/ReLU^2)
//   - Hoisted superblock headers (1 load per 256 weights instead of 8x per subblock)
//   - L1-bypassing weight loads (ld_past) + L1-cached activations (ld_cached)
//   - In-register in_halves split-16 DPAS (zero Q81Tile8Split buffer/pass!)
//   - Hardware DPAS kBiasBits (0x4B400000) FMA scaling (zero int->float conversion!)
//   - Balanced K-split verify GEMM (zero idle threads, 4x-10x less SLM grid traffic)
//   - Wave-2 NT=16/32 prefill v2 dense + bucketed NT=8/16/32 grouped MoE prefill
//   - Single-launch ESIMD GRF128 F32 GEMM/GEMV for gate/wdecay/wbeta
//   - 100% bit-exact parity across T=1 plain decode & T=2..8 DMTP-5 verify
//   - grf_size<128> -> 0 B AOT register spills on both bmg-g31 and bmg-g21!
// =============================================================================
#include "ncsy_iq_esimd.hpp"

#include <sycl/ext/intel/esimd.hpp>
#if __has_include(<sycl/ext/intel/experimental/grf_size_properties.hpp>)
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#define NCSY_HAVE_GRF_PROPS 1
#else
#define NCSY_HAVE_GRF_PROPS 0
#endif

#include <utility>

namespace ncsy {

namespace es = sycl::ext::intel::esimd;
namespace sx = sycl::ext::oneapi::experimental;
namespace xmx = sycl::ext::intel::esimd::xmx;

namespace {

constexpr float kBias = 12582912.0f;
constexpr int kBiasBits = 0x4B400000;

template <class F, int... I>
SYCL_ESIMD_FUNCTION ESIMD_INLINE void urange_(F&& f, std::integer_sequence<int, I...>) {
    (f(std::integral_constant<int, I>{}), ...);
}
template <int N, class F>
SYCL_ESIMD_FUNCTION ESIMD_INLINE void urange(F&& f) {
    urange_(f, std::make_integer_sequence<int, N>{});
}

// =============================================================================
// 0. Xe2 ESIMD Memory & Math Primitives (ld_past, ld_cached, FMA, DPAS)
// =============================================================================
template <class T, int N, int Al = 16>
SYCL_ESIMD_FUNCTION ESIMD_INLINE es::simd<T, N> ld_past(const void* p) {
    constexpr sx::properties h{
        es::cache_hint_L1<es::cache_hint::uncached>,
        es::cache_hint_L2<es::cache_hint::cached>,
        es::alignment<Al>};
    return es::block_load<T, N>(reinterpret_cast<const T*>(p), h);
}

template <class T, int N, int Al = 16>
SYCL_ESIMD_FUNCTION ESIMD_INLINE es::simd<T, N> ld_cached(const void* p) {
    constexpr sx::properties h{
        es::cache_hint_L1<es::cache_hint::cached>,
        es::cache_hint_L2<es::cache_hint::cached>,
        es::alignment<Al>};
    return es::block_load<T, N>(reinterpret_cast<const T*>(p), h);
}

template <class T, int N, int Al = 4>
SYCL_ESIMD_FUNCTION ESIMD_INLINE void st_vec(void* p, es::simd<T, N> v) {
    constexpr sx::properties h{es::alignment<Al>};
    es::block_store<T, N>(reinterpret_cast<T*>(p), v, h);
}

template <int DW>
SYCL_ESIMD_FUNCTION ESIMD_INLINE void pf_l1(const void* p) {
    constexpr sx::properties h{
        es::cache_hint_L1<es::cache_hint::cached>,
        es::cache_hint_L2<es::cache_hint::cached>,
        es::alignment<4>};
    es::prefetch<uint32_t, DW>(reinterpret_cast<const uint32_t*>(p), h);
}

template <int N>
SYCL_ESIMD_FUNCTION ESIMD_INLINE es::simd<float, N> mul_add(es::simd<float, N> a, es::simd<float, N> b, es::simd<float, N> c) {
    return es::simd<float, N>(__builtin_elementwise_fma(a.data(), b.data(), c.data()));
}

template <int R>
SYCL_ESIMD_FUNCTION ESIMD_INLINE es::simd<int, 16 * R> dpas_s8_bias(es::simd<uint32_t, 128> b, es::simd<int, 8 * R> a) {
    es::simd<int, 128> bi = b.template bit_cast_view<int>();
#ifdef NCSY_DG2
    // Split each packed 16-column row, not the flat vector. Keep the
    // external SOA16 layout and the bias used by downstream float FMAs.
    es::simd<int, 16 * R> result;
    urange<2>([&](auto half_idx) SYCL_ESIMD_FUNCTION {
        es::simd<int, 64> part;
        urange<8>([&](auto k) SYCL_ESIMD_FUNCTION {
            part.template select<8, 1>(8*k) = bi.template select<8, 1>(16*k + 8*half_idx);
        });
        es::simd<int, 8 * R> dots = xmx::dpas<8, R, int, int, int, int,
            xmx::dpas_argument_type::s8, xmx::dpas_argument_type::s8>(
            es::simd<int, 8 * R>(kBiasBits), part, a);
        urange<R>([&](auto r) SYCL_ESIMD_FUNCTION {
            result.template select<8, 1>(16*r + 8*half_idx) = dots.template select<8, 1>(8*r);
        });
    });
    return result;
#else
    return xmx::dpas<8, R, int, int, int, int, xmx::dpas_argument_type::s8, xmx::dpas_argument_type::s8>(
        es::simd<int, 16 * R>(kBiasBits), bi, a);
#endif
}

// Subnormal-safe fp16 -> fp32 conversion (independent of ESIMD FTZ mode)
template <int N>
SYCL_ESIMD_FUNCTION ESIMD_INLINE es::simd<float, N> fp16_to_f32_safe(es::simd<uint16_t, N> d16) {
    es::simd<uint32_t, N> h = d16;
    es::simd<uint32_t, N> m = h & 0x7FFFu;
    es::simd<uint32_t, N> sub = m | 0x3F000000u;
    es::simd<float, N> fs = es::simd<float, N>(sub.template bit_cast_view<float>()) - 0.5f;
    es::simd<uint32_t, N> bits = (m << 13) + 0x38000000u;
    bits.merge(es::simd<uint32_t, N>(fs.template bit_cast_view<uint32_t>()), m < 0x400u);
    bits = bits | ((h & 0x8000u) << 16);
    return es::simd<float, N>(bits.template bit_cast_view<float>());
}

SYCL_ESIMD_FUNCTION ESIMD_INLINE es::simd<float, 16> u16_lo_to_f32(es::simd<uint32_t, 16> v) {
    es::simd<uint16_t, 16> h = v.template bit_cast_view<uint16_t>().template select<16, 2>(0);
    return fp16_to_f32_safe<16>(h);
}

SYCL_ESIMD_FUNCTION ESIMD_INLINE es::simd<float, 16> u16_hi_to_f32(es::simd<uint32_t, 16> v) {
    es::simd<uint16_t, 16> h = v.template bit_cast_view<uint16_t>().template select<16, 2>(1);
    return fp16_to_f32_safe<16>(h);
}

// =============================================================================
// 1. Single-Pass Pure-ESIMD GRF128 Activation Quantizers
//    Exact per-32 Q8_1 quantization: d = amax / 127, q = clamp(rnde(v * (127/amax)), -127, 127), s = d * sum(q).
// =============================================================================
template <bool DO_RELU2>
SYCL_ESIMD_FUNCTION ESIMD_INLINE void quant32_esimd(
    const float* xp, es::simd<int8_t, 32>& q_out, float& d_out, float& s_out) {
    es::simd<float, 32> v = ld_cached<float, 32, 16>(xp);
    if constexpr (DO_RELU2) {
        // Clamped ReLU^2: r = max(0, 16 * tanh(v / 16)); v = r * r.
        // For v > 0: tanh(z) = (1 - exp(-2z)) / (1 + exp(-2z)) avoids overflow for all z > 0.
        es::simd<float, 32> vp = es::max<float>(v, 0.0f);
        es::simd<float, 32> e = es::exp(vp * (-0.125f));
        es::simd<float, 32> c = 16.0f * (1.0f - e) * es::inv(1.0f + e);
        v = c * c;
        v.merge(0.0f, vp == 0.0f);
    }
    const float mx = es::hmax<float>(es::abs(v));
    const float d = mx * (1.0f / 127.0f);
    const float inv = (mx > 0.0f) ? (127.0f / mx) : 0.0f;
    es::simd<int, 32> qi = es::rnde<float>(es::simd<float, 32>(v * inv));
    qi = es::max<int>(es::min<int>(qi, 127), -127);
    q_out = qi;
    const int sum_i = es::reduce<int>(qi, std::plus<>());
    d_out = d;
    s_out = d * static_cast<float>(sum_i);
}

template <bool DO_RELU2>
void iq_quant_qraw_esimd(sycl::queue& q, const float* X, int M, int K, Q81Blk* q_raw) {
    const int nb32 = K >> 5;
    const int nblk = M * nb32;
    constexpr int WG = 32;
    const int gs = (nblk + WG - 1) / WG * WG;
#if NCSY_HAVE_GRF_PROPS
    auto props = sx::properties{sycl::ext::intel::experimental::grf_size<128>};
#endif
    q.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::nd_range<1>(static_cast<size_t>(gs), static_cast<size_t>(WG)),
#if NCSY_HAVE_GRF_PROPS
            props,
#endif
            [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                const int bi = static_cast<int>(it.get_global_id(0));
                if (bi >= nblk) return;
                es::simd<int8_t, 32> qv;
                float dv = 0.0f, sv = 0.0f;
                quant32_esimd<DO_RELU2>(X + static_cast<size_t>(bi) * 32u, qv, dv, sv);
                Q81Blk* dst = q_raw + bi;
                es::simd<float, 4> hdr(0.0f);
                hdr[0] = dv;
                hdr[3] = sv;
                st_vec<float, 4, 16>(dst, hdr);
                st_vec<uint32_t, 8, 16>(dst->qs, qv.template bit_cast_view<uint32_t>());
            });
    });
}

// Single-pass ESIMD quantizer writing Q81Tile8[ntiles_t * nb32] directly (1 thread = 8 tokens x 32 elems)!
template <bool DO_RELU2>
void iq_quant_qt8_esimd(sycl::queue& q, const float* X, int M, int K, Q81Tile8* q_tile8) {
    const int nb32 = K >> 5;
    const int ntiles = (M + 7) >> 3;
    const int tot = ntiles * nb32;
    constexpr int WG = 32;
    const int gs = (tot + WG - 1) / WG * WG;
#if NCSY_HAVE_GRF_PROPS
    auto props = sx::properties{sycl::ext::intel::experimental::grf_size<128>};
#endif
    q.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::nd_range<1>(static_cast<size_t>(gs), static_cast<size_t>(WG)),
#if NCSY_HAVE_GRF_PROPS
            props,
#endif
            [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                const int ti = static_cast<int>(it.get_global_id(0));
                if (ti >= tot) return;
                const int tt = ti / nb32;
                const int kb = ti % nb32;
                const int row0 = tt * 8;
                es::simd<uint32_t, 64> qs_all(0u);
                es::simd<float, 8> d_all(0.0f);
                es::simd<float, 8> s_all(0.0f);
                urange<8>([&](auto e) SYCL_ESIMD_FUNCTION {
                    const int r = row0 + e;
                    if (r < M) {
                        es::simd<int8_t, 32> qv;
                        float dv = 0.0f, sv = 0.0f;
                        quant32_esimd<DO_RELU2>(X + static_cast<size_t>(r) * static_cast<size_t>(K) + kb * 32, qv, dv, sv);
                        qs_all.template select<8, 1>(e * 8) = qv.template bit_cast_view<uint32_t>();
                        d_all[e] = dv;
                        s_all[e] = sv;
                    }
                });
                Q81Tile8* dst = q_tile8 + ti;
                st_vec<uint32_t, 64, 64>(dst->qs, qs_all);
                st_vec<float, 8, 32>(dst->d, d_all);
                st_vec<float, 8, 32>(dst->s, s_all);
            });
    });
}

// Fused MoE Prefill Tile Quantizer: quantizes `ntiles` bucketed tiles (each NT in {8, 16, 32})
// directly into contiguous Q81Tile8[ntiles * (NT/8) * nb32], optionally gathering from `gather_rows`
// (fusing gather_rows for W1!) or applying clamped ReLU^2 (fusing relu2 for W2!).
template <bool DO_RELU2, bool HAS_GATHER>
void iq_quant_moe_tiles_impl(sycl::queue& q, const float* X, const int32_t* gather_rows,
                             const Tile* tiles_d, int ntiles, int NT, int K, Q81Tile8* qt8_out) {
    const int nb32 = K >> 5;
    const int G = NT >> 3;
    const int tot = ntiles * G * nb32;
    if (tot <= 0) return;
    constexpr int WG = 32;
    const int gs = (tot + WG - 1) / WG * WG;
#if NCSY_HAVE_GRF_PROPS
    auto props = sx::properties{sycl::ext::intel::experimental::grf_size<128>};
#endif
    q.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::nd_range<1>(static_cast<size_t>(gs), static_cast<size_t>(WG)),
#if NCSY_HAVE_GRF_PROPS
            props,
#endif
            [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                const int idx = static_cast<int>(it.get_global_id(0));
                if (idx >= tot) return;
                const int kb = idx % nb32;
                const int tg = idx / nb32;
                const int ti = tg / G;
                const int g = tg % G;
                const Tile tl = tiles_d[ti];
                const int nr = tl.nrows;
                const int r_base = g * 8;
                es::simd<uint32_t, 64> qs_all(0u);
                es::simd<float, 8> d_all(0.0f);
                es::simd<float, 8> s_all(0.0f);
                if (r_base < nr) {
                    urange<8>([&](auto e) SYCL_ESIMD_FUNCTION {
                        const int rl = r_base + e;
                        if (rl < nr) {
                            const int src_row = HAS_GATHER ? gather_rows[tl.row0 + rl] : (tl.row0 + rl);
                            es::simd<int8_t, 32> qv;
                            float dv = 0.0f, sv = 0.0f;
                            quant32_esimd<DO_RELU2>(X + static_cast<size_t>(src_row) * static_cast<size_t>(K) + kb * 32, qv, dv, sv);
                            qs_all.template select<8, 1>(e * 8) = qv.template bit_cast_view<uint32_t>();
                            d_all[e] = dv;
                            s_all[e] = sv;
                        }
                    });
                }
                Q81Tile8* dst = qt8_out + static_cast<size_t>(ti) * static_cast<size_t>(G * nb32)
                              + static_cast<size_t>(kb) * static_cast<size_t>(G) + g;
                st_vec<uint32_t, 64, 64>(dst->qs, qs_all);
                st_vec<float, 8, 32>(dst->d, d_all);
                st_vec<float, 8, 32>(dst->s, s_all);
            });
    });
}

// =============================================================================
// 2. ESIMD Xe2 Codec Primitives (Zero-LUT R4, SLM Grids, BFN IQ4, Hoisted Headers)
// =============================================================================
SYCL_ESIMD_FUNCTION ESIMD_INLINE es::simd<uint32_t, 16> apply_4signs_16(
    es::simd<uint32_t, 16> g, es::simd<uint32_t, 16> nib4) {
    // The four low bits go to bits 0, 8, 16 and 24.
    es::simd<uint32_t, 16> m = (nib4 * 0x204081u) & 0x01010101u;
    es::simd<uint32_t, 16> mask = (m << 8) - m;
    return (g ^ mask) + m;
}

SYCL_ESIMD_FUNCTION ESIMD_INLINE es::simd<uint32_t, 16> ksigns_7bit_16(es::simd<uint32_t, 16> s) {
    return s | ((es::cbit(s) & 1u) << 7);
}

SYCL_ESIMD_FUNCTION ESIMD_INLINE void slm_gather_u64_16(
    es::simd<uint32_t, 16> byte_off, es::simd<uint32_t, 16>& g0, es::simd<uint32_t, 16>& g1) {
    es::simd<uint64_t, 16> v = es::slm_gather<uint64_t, 16>(byte_off);
    auto v32 = v.template bit_cast_view<uint32_t>();
    g0 = v32.template select<16, 2>(0);
    g1 = v32.template select<16, 2>(1);
}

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

template <int CODE>
SYCL_ESIMD_FUNCTION ESIMD_INLINE es::simd<uint32_t, 64> r4_unpack64_s8(es::simd<uint32_t, 64> u) {
    es::simd<uint32_t, 64> mag;
    if constexpr (CODE == C_R4_IQ3S) {
        mag = ((u & 0x07070707u) << 1) | 0x01010101u;
    } else if constexpr (CODE == C_R4_IQ3XXS) {
        es::simd<uint32_t, 64> m = u & 0x07070707u;
        mag = (m << 2) + 0x02020202u + (((m + 0x01010101u) >> 3) & 0x01010101u);
    } else if constexpr (CODE == C_R4_IQ2_32 || CODE == C_R4_IQ2_16) {
        es::simd<uint32_t, 64> m = u & 0x03030303u;
        mag = (m << 4) + m + 0x08080808u + ((m >> 1) & 0x01010101u);
    } else { // C_R4_IQ1_16 || C_R4_IQ1_32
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
    else if constexpr (CODE == C_SOA_IQ1_S || CODE == C_SOA_IQ1_M) return 2048u * 8u;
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

// Cooperative SLM codebook loader working for ANY work-group size `wg_size`!
template <int CODE>
SYCL_ESIMD_FUNCTION ESIMD_INLINE void load_grid_slm_any(int lid, int wg_size, const IqTables& tbl) {
    constexpr uint32_t kGB = code_grid_bytes<CODE>();
    if constexpr (kGB > 0u) {
        const uint32_t* src = nullptr;
        if constexpr (CODE == C_SOA_IQ2_XXS) src = reinterpret_cast<const uint32_t*>(tbl.iq2xxs_grid);
        else if constexpr (CODE == C_SOA_IQ2_XS) src = reinterpret_cast<const uint32_t*>(tbl.iq2xs_grid);
        else if constexpr (CODE == C_SOA_IQ2_S) src = reinterpret_cast<const uint32_t*>(tbl.iq2s_grid);
        else if constexpr (CODE == C_SOA_IQ3_XXS) src = tbl.iq3xxs_grid;
        else if constexpr (CODE == C_SOA_IQ3_S) src = tbl.iq3s_grid;
        else if constexpr (CODE == C_SOA_IQ1_S || CODE == C_SOA_IQ1_M) src = reinterpret_cast<const uint32_t*>(tbl.iq1s_grid);
        constexpr uint32_t kWords = kGB >> 2;
        for (uint32_t w = static_cast<uint32_t>(lid) * 16u; w < kWords; w += static_cast<uint32_t>(wg_size) * 16u) {
            es::slm_block_store<uint32_t, 16>(w * 4u, ld_cached<uint32_t, 16, 16>(src + w));
        }
        es::barrier();
    }
}

// =============================================================================
// 3. Hoisted Superblock Header (loaded ONCE per 256 weights via ld_past!)
// =============================================================================
template <int CODE>
struct SbHeader {
    es::simd<float, 16> d;
};

template <> struct SbHeader<C_R4_IQ3S>   { es::simd<float, 16> d; es::simd<uint32_t, 16> sc0, sc1; };
template <> struct SbHeader<C_R4_IQ3XXS> { es::simd<float, 16> d; es::simd<uint32_t, 16> sc0, sc1; };
template <> struct SbHeader<C_R4_IQ2_32> { es::simd<float, 16> d; es::simd<uint32_t, 16> sc0, sc1; };
template <> struct SbHeader<C_R4_IQ2_16> { es::simd<float, 16> d; es::simd<uint32_t, 16> sc0, sc1; };
template <> struct SbHeader<C_R4_IQ1_16> { es::simd<float, 16> d; es::simd<uint32_t, 16> sc0, sc1; };
template <> struct SbHeader<C_R4_IQ1_32> { es::simd<float, 16> d; es::simd<uint32_t, 16> sc0, sc1; };
template <> struct SbHeader<C_SOA_IQ4_XS>{ es::simd<float, 16> d; es::simd<uint32_t, 16> dh, sl; };
template <> struct SbHeader<C_SOA_Q4_K>  { es::simd<float, 16> d, dmin; es::simd<uint32_t, 16> sc0, sc1, sc2; };
template <> struct SbHeader<C_SOA_IQ2_XS>{ es::simd<float, 16> d; es::simd<uint32_t, 16> sc0, sc1; };
template <> struct SbHeader<C_SOA_IQ2_S> { es::simd<float, 16> d; es::simd<uint32_t, 16> qh0, qh1, sc0, sc1; };
template <> struct SbHeader<C_SOA_IQ3_S> { es::simd<float, 16> d; es::simd<uint32_t, 16> qh0, qh1, scw; };
template <> struct SbHeader<C_SOA_IQ1_M> { es::simd<float, 16> d; es::simd<uint32_t, 16> s0, s1, s2, s3; };
template <> struct SbHeader<C_SOA_Q8_0>  { int dummy; };

template <int CODE>
SYCL_ESIMD_FUNCTION ESIMD_INLINE SbHeader<CODE> load_sb_header(const uint8_t* tile_u8) {
    SbHeader<CODE> h;
    if constexpr (CODE == C_R4_IQ3S || CODE == C_R4_IQ3XXS || CODE == C_R4_IQ2_32 ||
                  CODE == C_R4_IQ2_16 || CODE == C_R4_IQ1_16 || CODE == C_R4_IQ1_32) {
        h.d   = ld_past<float, 16, 16>(tile_u8);
        h.sc0 = ld_past<uint32_t, 16, 16>(tile_u8 + 64u);
        h.sc1 = ld_past<uint32_t, 16, 16>(tile_u8 + 128u);
    } else if constexpr (CODE == C_SOA_Q8_0) {
        h.dummy = 0;
    } else if constexpr (CODE == C_SOA_IQ4_XS) {
        es::simd<uint32_t, 32> hdr = ld_past<uint32_t, 32, 16>(tile_u8);
        h.dh = hdr.template select<16, 1>(0);
        h.sl = hdr.template select<16, 1>(16);
        h.d  = u16_lo_to_f32(h.dh);
    } else if constexpr (CODE == C_SOA_Q4_K) {
        es::simd<uint32_t, 64> hdr = ld_past<uint32_t, 64, 16>(tile_u8);
        es::simd<uint32_t, 16> dm = hdr.template select<16, 1>(0);
        h.d    = u16_lo_to_f32(dm);
        h.dmin = u16_hi_to_f32(dm);
        h.sc0  = hdr.template select<16, 1>(16);
        h.sc1  = hdr.template select<16, 1>(32);
        h.sc2  = hdr.template select<16, 1>(48);
    } else if constexpr (CODE == C_SOA_IQ2_XXS) {
        h.d = fp16_to_f32_safe<16>(ld_past<uint16_t, 16, 16>(tile_u8)) * 0.25f;
    } else if constexpr (CODE == C_SOA_IQ2_XS) {
        h.d = fp16_to_f32_safe<16>(ld_past<uint16_t, 16, 16>(tile_u8)) * 0.25f;
        const uint32_t* w32 = reinterpret_cast<const uint32_t*>(tile_u8 + 32u);
        es::simd<uint32_t, 32> sc01 = ld_past<uint32_t, 32, 16>(w32 + 16 * 16);
        h.sc0 = sc01.template select<16, 1>(0);
        h.sc1 = sc01.template select<16, 1>(16);
    } else if constexpr (CODE == C_SOA_IQ2_S) {
        h.d = fp16_to_f32_safe<16>(ld_past<uint16_t, 16, 16>(tile_u8)) * 0.25f;
        const uint32_t* w32 = reinterpret_cast<const uint32_t*>(tile_u8 + 32u);
        es::simd<uint32_t, 64> qs = ld_past<uint32_t, 64, 16>(w32 + 16 * 16);
        h.qh0 = qs.template select<16, 1>(0);
        h.qh1 = qs.template select<16, 1>(16);
        h.sc0 = qs.template select<16, 1>(32);
        h.sc1 = qs.template select<16, 1>(48);
    } else if constexpr (CODE == C_SOA_IQ3_XXS) {
        h.d = fp16_to_f32_safe<16>(ld_past<uint16_t, 16, 16>(tile_u8)) * 0.5f;
    } else if constexpr (CODE == C_SOA_IQ3_S) {
        h.d = fp16_to_f32_safe<16>(ld_past<uint16_t, 16, 16>(tile_u8));
        const uint32_t* w32 = reinterpret_cast<const uint32_t*>(tile_u8 + 32u);
        es::simd<uint32_t, 32> qh = ld_past<uint32_t, 32, 16>(w32 + 16 * 16);
        h.qh0 = qh.template select<16, 1>(0);
        h.qh1 = qh.template select<16, 1>(16);
        h.scw = ld_past<uint32_t, 16, 16>(w32 + 26 * 16);
    } else if constexpr (CODE == C_SOA_IQ1_S) {
        h.d = fp16_to_f32_safe<16>(ld_past<uint16_t, 16, 16>(tile_u8)) * 0.125f;
    } else if constexpr (CODE == C_SOA_IQ1_M) {
        const uint32_t* w32 = reinterpret_cast<const uint32_t*>(tile_u8);
        es::simd<uint32_t, 32> sc01 = ld_past<uint32_t, 32, 16>(w32 + 12 * 16);
        es::simd<uint32_t, 16> w12 = sc01.template select<16, 1>(0);
        es::simd<uint32_t, 16> w13 = sc01.template select<16, 1>(16);
        h.s0 = w12 & 0xFFFFu; h.s1 = w12 >> 16;
        h.s2 = w13 & 0xFFFFu; h.s3 = w13 >> 16;
        es::simd<uint32_t, 16> d_u32 = (h.s0 >> 12) | ((h.s1 >> 8) & 0x00F0u) | ((h.s2 >> 4) & 0x0F00u) | (h.s3 & 0xF000u);
        h.d = fp16_to_f32_safe<16>(es::simd<uint16_t, 16>(d_u32)) * 0.125f;
    }
    return h;
}

template <int CODE>
SYCL_ESIMD_FUNCTION ESIMD_INLINE void decode_sub32_hdr(
    const uint8_t* tile_u8, int ib, const SbHeader<CODE>& h,
    es::simd<uint32_t, 128>& bw,
    es::simd<float, 16>& dw0, es::simd<float, 16>& dw1, es::simd<float, 16>& mn0) {

    if constexpr (CODE == C_R4_IQ3S || CODE == C_R4_IQ3XXS || CODE == C_R4_IQ2_32 ||
                  CODE == C_R4_IQ2_16 || CODE == C_R4_IQ1_16 || CODE == C_R4_IQ1_32) {
        es::simd<uint32_t, 16> scb = (((ib < 4) ? h.sc0 : h.sc1) >> ((ib & 3) * 8)) & 0xFFu;
        if constexpr (CODE == C_R4_IQ2_16 || CODE == C_R4_IQ1_16) {
            dw0 = h.d * es::simd<float, 16>(1u + 2u * (scb & 0x0Fu));
            dw1 = h.d * es::simd<float, 16>(1u + 2u * (scb >> 4));
        } else {
            dw0 = h.d * es::simd<float, 16>(scb);
        }
        const uint32_t* qp = reinterpret_cast<const uint32_t*>(tile_u8 + 192u) + ib * 64;
        es::simd<uint32_t, 64> q64 = ld_past<uint32_t, 64, 16>(qp);
        bw.template select<64, 1>(0)  = r4_unpack64_s8<CODE>(q64 & 0x0F0F0F0Fu);
        bw.template select<64, 1>(64) = r4_unpack64_s8<CODE>((q64 >> 4) & 0x0F0F0F0Fu);
    } else if constexpr (CODE == C_SOA_Q8_0) {
        const uint8_t* sp = tile_u8 + ib * 544u;
        dw0 = fp16_to_f32_safe<16>(ld_past<uint16_t, 16, 16>(sp));
        const uint32_t* qp = reinterpret_cast<const uint32_t*>(sp + 32u);
        bw.template select<64, 1>(0)  = ld_past<uint32_t, 64, 16>(qp);
        bw.template select<64, 1>(64) = ld_past<uint32_t, 64, 16>(qp + 64u);
    } else if constexpr (CODE == C_SOA_IQ4_XS) {
        const uint32_t* w32 = reinterpret_cast<const uint32_t*>(tile_u8);
        es::simd<uint32_t, 16> ls = ((h.sl >> (4 * ib)) & 0x0Fu) | (((h.dh >> (16 + 2 * ib)) & 3u) << 4);
        dw0 = h.d * es::simd<float, 16>(es::simd<int32_t, 16>(ls) - 32);
        es::simd<uint32_t, 64> packed = ld_past<uint32_t, 64, 16>(w32 + (2 + ib * 4) * 16);
        bw.template select<64, 1>(0)  = iq4_lut_bfn<64>(packed & 0x0F0F0F0Fu);
        bw.template select<64, 1>(64) = iq4_lut_bfn<64>((packed >> 4) & 0x0F0F0F0Fu);
    } else if constexpr (CODE == C_SOA_Q4_K) {
        const uint32_t* w32 = reinterpret_cast<const uint32_t*>(tile_u8);
        es::simd<uint32_t, 16> sc, mn;
        if (ib < 4) {
            sc = (h.sc0 >> (ib * 8)) & 63u;
            mn = (h.sc1 >> (ib * 8)) & 63u;
        } else {
            const int k = ib - 4;
            sc = ((h.sc2 >> (k * 8)) & 0x0Fu) | (((h.sc0 >> (k * 8 + 6)) & 3u) << 4);
            mn = ((h.sc2 >> (k * 8 + 4)) & 0x0Fu) | (((h.sc1 >> (k * 8 + 6)) & 3u) << 4);
        }
        dw0 = h.d * es::simd<float, 16>(sc);
        mn0 = h.dmin * es::simd<float, 16>(mn);
        const int g = ib >> 1;
        es::simd<uint32_t, 64> qv0 = ld_past<uint32_t, 64, 16>(w32 + (4 + g * 8) * 16);
        es::simd<uint32_t, 64> qv1 = ld_past<uint32_t, 64, 16>(w32 + (4 + g * 8 + 4) * 16);
        if (ib & 1) {
            bw.template select<64, 1>(0)  = (qv0 >> 4) & 0x0F0F0F0Fu;
            bw.template select<64, 1>(64) = (qv1 >> 4) & 0x0F0F0F0Fu;
        } else {
            bw.template select<64, 1>(0)  = qv0 & 0x0F0F0F0Fu;
            bw.template select<64, 1>(64) = qv1 & 0x0F0F0F0Fu;
        }
    } else if constexpr (CODE == C_SOA_IQ2_XXS) {
        const uint32_t* w32 = reinterpret_cast<const uint32_t*>(tile_u8 + 32u);
        es::simd<uint32_t, 32> ga = ld_past<uint32_t, 32, 16>(w32 + 2 * ib * 16);
        es::simd<uint32_t, 16> gw  = ga.template select<16, 1>(0);
        es::simd<uint32_t, 16> aux = ga.template select<16, 1>(16);
        dw0 = h.d * (0.5f + es::simd<float, 16>(aux >> 28));
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            es::simd<uint32_t, 16> g0, g1;
            slm_gather_u64_16(((gw >> (l * 8)) & 0xFFu) << 3, g0, g1);
            es::simd<uint32_t, 16> sgn = ksigns_7bit_16((aux >> (7 * l)) & 127u);
            bw.template select<16, 1>((2 * l + 0) * 16) = apply_4signs_16(g0, sgn & 0x0Fu);
            bw.template select<16, 1>((2 * l + 1) * 16) = apply_4signs_16(g1, (sgn >> 4) & 0x0Fu);
        }
    } else if constexpr (CODE == C_SOA_IQ2_XS) {
        const uint32_t* w32 = reinterpret_cast<const uint32_t*>(tile_u8 + 32u);
        es::simd<uint32_t, 16> scb = (((ib < 4) ? h.sc0 : h.sc1) >> ((ib & 3) * 8)) & 0xFFu;
        dw0 = h.d * (0.5f + es::simd<float, 16>(scb & 0x0Fu));
        dw1 = h.d * (0.5f + es::simd<float, 16>(scb >> 4));
        es::simd<uint32_t, 32> q01 = ld_past<uint32_t, 32, 16>(w32 + 2 * ib * 16);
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
        const uint32_t* w32 = reinterpret_cast<const uint32_t*>(tile_u8 + 32u);
        es::simd<uint32_t, 16> scb = (((ib < 4) ? h.sc0 : h.sc1) >> ((ib & 3) * 8)) & 0xFFu;
        dw0 = h.d * (0.5f + es::simd<float, 16>(scb & 0x0Fu));
        dw1 = h.d * (0.5f + es::simd<float, 16>(scb >> 4));
        es::simd<uint32_t, 16> hb = (((ib < 4) ? h.qh0 : h.qh1) >> ((ib & 3) * 8)) & 0xFFu;
        es::simd<uint32_t, 16> qword = ld_past<uint32_t, 16, 16>(w32 + ib * 16);
        es::simd<uint32_t, 16> sword = ld_past<uint32_t, 16, 16>(w32 + (8 + ib) * 16);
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
        const uint32_t* w32 = reinterpret_cast<const uint32_t*>(tile_u8 + 32u);
        es::simd<uint32_t, 32> q01 = ld_past<uint32_t, 32, 16>(w32 + 2 * ib * 16);
        es::simd<uint32_t, 16> q0 = q01.template select<16, 1>(0);
        es::simd<uint32_t, 16> q1 = q01.template select<16, 1>(16);
        es::simd<uint32_t, 16> aux = ld_past<uint32_t, 16, 16>(w32 + (16 + ib) * 16);
        dw0 = h.d * (0.5f + es::simd<float, 16>(aux >> 28));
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
        const uint32_t* w32 = reinterpret_cast<const uint32_t*>(tile_u8 + 32u);
        es::simd<uint32_t, 16> scb = (h.scw >> ((ib >> 1) * 8)) & 0xFFu;
        es::simd<uint32_t, 16> sc4 = (ib & 1) ? (scb >> 4) : (scb & 0x0Fu);
        dw0 = h.d * es::simd<float, 16>(1u + 2u * sc4);
        es::simd<uint32_t, 16> hb = (((ib < 4) ? h.qh0 : h.qh1) >> ((ib & 3) * 8)) & 0xFFu;
        es::simd<uint32_t, 32> q01 = ld_past<uint32_t, 32, 16>(w32 + 2 * ib * 16);
        es::simd<uint32_t, 16> q0 = q01.template select<16, 1>(0);
        es::simd<uint32_t, 16> q1 = q01.template select<16, 1>(16);
        es::simd<uint32_t, 16> sword = ld_past<uint32_t, 16, 16>(w32 + (18 + ib) * 16);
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
    } else if constexpr (CODE == C_SOA_IQ1_S) {
        const uint32_t* w32 = reinterpret_cast<const uint32_t*>(tile_u8 + 32u);
        es::simd<uint32_t, 16> qword = ld_past<uint32_t, 16, 16>(w32 + ib * 16);
        es::simd<uint32_t, 16> qhw   = ld_past<uint32_t, 16, 16>(w32 + (8 + (ib >> 1)) * 16);
        es::simd<uint32_t, 16> hw    = (ib & 1) ? (qhw >> 16) : (qhw & 0xFFFFu);
        dw0 = h.d * es::simd<float, 16>(2u * ((hw >> 12) & 7u) + 1u);
        es::simd<uint32_t, 16> d4(0x01010101u);
        d4.merge(0xFFFFFFFFu, (hw & 0x8000u) != 0u);
        es::simd<int8_t, 64> d8 = d4.template bit_cast_view<int8_t>();
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            es::simd<uint32_t, 16> gidx = ((qword >> (8 * l)) & 0xFFu) | (((hw >> (3 * l)) & 7u) << 8);
            es::simd<uint32_t, 16> g0, g1;
            slm_gather_u64_16(gidx << 3, g0, g1);
            es::simd<int8_t, 64> r0 = g0.template bit_cast_view<int8_t>() + d8;
            es::simd<int8_t, 64> r1 = g1.template bit_cast_view<int8_t>() + d8;
            bw.template select<16, 1>((2 * l + 0) * 16) = r0.template bit_cast_view<uint32_t>();
            bw.template select<16, 1>((2 * l + 1) * 16) = r1.template bit_cast_view<uint32_t>();
        }
    } else if constexpr (CODE == C_SOA_IQ1_M) {
        const uint32_t* w32 = reinterpret_cast<const uint32_t*>(tile_u8);
        es::simd<uint32_t, 16> sw = (ib < 2) ? h.s0 : (ib < 4) ? h.s1 : (ib < 6) ? h.s2 : h.s3;
        const int sh0 = 6 * (ib & 1);
        dw0 = h.d * es::simd<float, 16>(2u * ((sw >> sh0) & 7u) + 1u);
        dw1 = h.d * es::simd<float, 16>(2u * ((sw >> (sh0 + 3)) & 7u) + 1u);
        es::simd<uint32_t, 16> qword = ld_past<uint32_t, 16, 16>(w32 + ib * 16);
        es::simd<uint32_t, 16> qhw = ld_past<uint32_t, 16, 16>(w32 + (8 + (ib >> 1)) * 16);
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
// 4. Unified Wave-2 DPAS Accumulators (in_halves + kBiasBits FMA, Bit-Exact R=1..8!)
// =============================================================================
template <int CODE, int R>
SYCL_ESIMD_FUNCTION ESIMD_INLINE void dpas_accum_r(
    es::simd<uint32_t, 128> bw,
    es::simd<float, 16> dw0, es::simd<float, 16> dw1, es::simd<float, 16> mn0,
    es::simd<int, 8 * R> aw, es::simd<float, R> vd, es::simd<float, R> vs,
    es::simd<float, 16>* acc, int active_r) {

    constexpr bool kSp = code_is_split16<CODE>();
    constexpr bool kMn = code_has_min<CODE>();

    if constexpr (!kSp) {
        es::simd<float, 16> nb0 = dw0 * (-kBias);
        es::simd<int, 16 * R> dots = dpas_s8_bias<R>(bw, aw);
        es::simd<float, 16 * R> f = dots.template bit_cast_view<float>();
        urange<R>([&](auto e) SYCL_ESIMD_FUNCTION {
            if (e < active_r) {
                const float de = vd[e];
                acc[e] += mul_add<16>(f.template select<16, 1>(e * 16), dw0, nb0) * de;
                if constexpr (kMn) acc[e] -= mn0 * static_cast<float>(vs[e]);
            }
        });
    } else {
        // Wave-2 in_halves: [bw[0..63], 0] and [0, bw[64..127]] — zero Q81Tile8Split, 100% bit-exact!
        es::simd<uint32_t, 128> bh(0u);
        bh.template select<64, 1>(0) = bw.template select<64, 1>(0);
        es::simd<int, 16 * R> dots0 = dpas_s8_bias<R>(bh, aw);
        bh.template select<64, 1>(0) = 0u;
        bh.template select<64, 1>(64) = bw.template select<64, 1>(64);
        es::simd<int, 16 * R> dots1 = dpas_s8_bias<R>(bh, aw);

        es::simd<float, 16> nb0 = dw0 * (-kBias);
        es::simd<float, 16> nb1 = dw1 * (-kBias);
        es::simd<float, 16 * R> f0 = dots0.template bit_cast_view<float>();
        es::simd<float, 16 * R> f1 = dots1.template bit_cast_view<float>();
        urange<R>([&](auto e) SYCL_ESIMD_FUNCTION {
            if (e < active_r) {
                const float de = vd[e];
                es::simd<float, 16> p0 = mul_add<16>(f0.template select<16, 1>(e * 16), dw0, nb0);
                es::simd<float, 16> p1 = mul_add<16>(f1.template select<16, 1>(e * 16), dw1, nb1);
                acc[e] += (p0 + p1) * de;
            }
        });
    }
}

template <int CODE, int G>
SYCL_ESIMD_FUNCTION ESIMD_INLINE void dpas_accum_qt8_groups(
    es::simd<uint32_t, 128> bw,
    es::simd<float, 16> dw0, es::simd<float, 16> dw1, es::simd<float, 16> mn0,
    const Q81Tile8* qt8_base, int stride_g, es::simd<float, 16>* acc) {
    // Hoist bw_lo/bw_hi ONCE across all G groups of 8 tokens (G=1, 2, or 4)!
    constexpr bool kSp = code_is_split16<CODE>();
    constexpr bool kMn = code_has_min<CODE>();
    es::simd<float, 16> nb0 = dw0 * (-kBias);
    if constexpr (!kSp) {
        urange<G>([&](auto g) SYCL_ESIMD_FUNCTION {
            const Q81Tile8* xt = qt8_base + static_cast<size_t>(g) * static_cast<size_t>(stride_g);
            es::simd<int, 64> aw = ld_cached<int, 64, 64>(xt->qs);
            es::simd<float, 8> vd = ld_cached<float, 8, 32>(xt->d);
            es::simd<float, 8> vs(0.0f);
            if constexpr (kMn) vs = ld_cached<float, 8, 32>(xt->s);
            es::simd<int, 128> dots = dpas_s8_bias<8>(bw, aw);
            es::simd<float, 128> f = dots.template bit_cast_view<float>();
            urange<8>([&](auto e) SYCL_ESIMD_FUNCTION {
                const float de = vd[e];
                acc[g * 8 + e] += mul_add<16>(f.template select<16, 1>(e * 16), dw0, nb0) * de;
                if constexpr (kMn) acc[g * 8 + e] -= mn0 * static_cast<float>(vs[e]);
            });
        });
    } else {
        es::simd<float, 16> nb1 = dw1 * (-kBias);
        es::simd<uint32_t, 128> bh0(0u);
        bh0.template select<64, 1>(0) = bw.template select<64, 1>(0);
        es::simd<uint32_t, 128> bh1(0u);
        bh1.template select<64, 1>(64) = bw.template select<64, 1>(64);
        urange<G>([&](auto g) SYCL_ESIMD_FUNCTION {
            const Q81Tile8* xt = qt8_base + static_cast<size_t>(g) * static_cast<size_t>(stride_g);
            es::simd<int, 64> aw = ld_cached<int, 64, 64>(xt->qs);
            es::simd<float, 8> vd = ld_cached<float, 8, 32>(xt->d);
            es::simd<int, 128> dots0 = dpas_s8_bias<8>(bh0, aw);
            es::simd<int, 128> dots1 = dpas_s8_bias<8>(bh1, aw);
            es::simd<float, 128> f0 = dots0.template bit_cast_view<float>();
            es::simd<float, 128> f1 = dots1.template bit_cast_view<float>();
            urange<8>([&](auto e) SYCL_ESIMD_FUNCTION {
                const float de = vd[e];
                es::simd<float, 16> p0 = mul_add<16>(f0.template select<16, 1>(e * 16), dw0, nb0);
                es::simd<float, 16> p1 = mul_add<16>(f1.template select<16, 1>(e * 16), dw1, nb1);
                acc[g * 8 + e] += (p0 + p1) * de;
            });
        });
    }
}

SYCL_ESIMD_FUNCTION ESIMD_INLINE void store_rows16(float* y, es::simd<float, 16> v, int n0, int N) {
    if (n0 + 16 <= N) {
        st_vec<float, 16, 4>(y + n0, v);
    } else {
        for (int rr = 0; rr < N - n0; ++rr) y[n0 + rr] = v[rr];
    }
}

// =============================================================================
// 5. Wave-2 Dense Verify (M=1..8, Balanced K-Split, 100% Bit-Exact!) & Prefill v2 (M>=9, NT=16/32)
// =============================================================================
inline int choose_verify_split(int N, int K) {
    if (N > 32768) return 1;
    const int nsb = K >> 8;
    if (nsb <= 1) return 1;
    if (nsb == 3) return 3;
    if (nsb == 6) return 6;
    if (nsb == 10) return 10;
    if (nsb == 12) return 12;
    if (nsb == 16) return 16;
    if (nsb == 18) return 9;
    for (int s : {16, 12, 10, 8, 6, 5, 4, 3, 2}) {
        if (nsb % s == 0) return s;
    }
    return (nsb < 16) ? nsb : 16;
}

template <int CODE, int NT, bool K_SPLIT>
void launch_esimd_dense_v2(sycl::queue& q, const uint8_t* W, int N, int K, int M,
                           const Q81Blk* q_raw, const Q81Tile8* q_tile8,
                           float* Y, const IqTables& tbl, int S_in) {
    constexpr uint32_t kGB = code_grid_bytes<CODE>();
    constexpr size_t kTileBytes = iq_soa16_tile_bytes(CODE);
    const int nsb = K >> 8;
    const int nb32 = K >> 5;
    const int n_tiles_n = (N + 15) >> 4;
    const int n_tiles_t = (NT == 1) ? 1 : ((M + NT - 1) / NT);
    const int S = K_SPLIT ? S_in : 1;
    // On M<=8 verify/decode, saturate all 32 Xe2 cores with 1 tile/WG (rows=1) when kGB==0 (all R4/Q4K/Q8/IQ4XS trunk!)
    // and only pack multiple tiles/WG if SLM grid is large (>0) AND n_tiles_n is huge.
    const int rows = K_SPLIT ? ((kGB == 0u || n_tiles_n <= 512) ? 1 : std::max(1, std::min(n_tiles_n, 32 / S))) : 32;
    const int wg_size = rows * S;
    const size_t nwg_n = static_cast<size_t>((n_tiles_n + rows - 1) / rows);
    const size_t total_wg = nwg_n * static_cast<size_t>(n_tiles_t);

#if NCSY_HAVE_GRF_PROPS
    auto props = sx::properties{sycl::ext::intel::experimental::grf_size<128>};
#endif
    q.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::nd_range<1>(total_wg * static_cast<size_t>(wg_size), static_cast<size_t>(wg_size)),
#if NCSY_HAVE_GRF_PROPS
            props,
#endif
            [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                // Static SLM sizing: kGB + max 32 threads x NT tokens x 64 B (2 KB for NT=1, 16 KB for NT=8)
                constexpr uint32_t kRedBytes = K_SPLIT ? (32u * static_cast<uint32_t>(NT) * 64u) : 0u;
                constexpr uint32_t kSlmBytes = kGB + kRedBytes;
                if constexpr (kSlmBytes > 0u) es::slm_init<kSlmBytes>();

                const int wg_id = static_cast<int>(it.get_group(0));
                const int lid = static_cast<int>(it.get_local_id(0));
                const int t_tile = wg_id / static_cast<int>(nwg_n);
                const int nw = wg_id % static_cast<int>(nwg_n);

                load_grid_slm_any<CODE>(lid, wg_size, tbl);

                const int row_in_wg = K_SPLIT ? (lid / S) : lid;
                const int part = K_SPLIT ? (lid % S) : 0;
                const int nt = nw * rows + row_in_wg;
                const bool valid_nt = (nt < n_tiles_n);

                es::simd<float, 16> acc[NT];
                urange<NT>([&](auto t) SYCL_ESIMD_FUNCTION { acc[t] = 0.0f; });

                if (valid_nt) {
                    const uint8_t* w_tile_base = W + static_cast<size_t>(nt) * static_cast<size_t>(nsb) * kTileBytes;
                    const int sb_beg = K_SPLIT ? ((nsb * part) / S) : 0;
                    const int sb_end = K_SPLIT ? ((nsb * (part + 1)) / S) : nsb;

                    for (int sb = sb_beg; sb < sb_end; ++sb) {
                        const uint8_t* tp = w_tile_base + static_cast<size_t>(sb) * kTileBytes;
                        const SbHeader<CODE> hdr = load_sb_header<CODE>(tp);
                        for (int ib = 0; ib < 8; ++ib) {
                            const int kb32 = sb * 8 + ib;
                            es::simd<uint32_t, 128> bw;
                            es::simd<float, 16> dw0, dw1, mn0;
                            decode_sub32_hdr<CODE>(tp, ib, hdr, bw, dw0, dw1, mn0);

                            if constexpr (NT == 1) {
                                es::simd<int, 8> aw1;
                                es::simd<float, 1> vd1, vs1(0.0f);
                                if (q_tile8 != nullptr) {
                                    const Q81Tile8* xt = q_tile8 + kb32;
                                    aw1 = ld_cached<int, 8, 16>(xt->qs);
                                    vd1[0] = xt->d[0];
                                    if constexpr (code_has_min<CODE>()) vs1[0] = xt->s[0];
                                } else {
                                    const Q81Blk* xb = q_raw + kb32;
                                    aw1 = ld_cached<int, 8, 16>(xb->qs);
                                    vd1[0] = xb->d;
                                    if constexpr (code_has_min<CODE>()) vs1[0] = xb->s;
                                }
                                dpas_accum_r<CODE, 1>(bw, dw0, dw1, mn0, aw1, vd1, vs1, acc, 1);
                            } else if constexpr (NT == 2 || NT == 4) {
                                const Q81Tile8* xt = q_tile8 + kb32;
                                es::simd<int, 8 * NT> aw = ld_cached<int, 8 * NT, 64>(xt->qs);
                                es::simd<float, 4> vd4 = ld_cached<float, 4, 16>(xt->d);
                                es::simd<float, NT> vd = vd4.template select<NT, 1>(0);
                                es::simd<float, NT> vs(0.0f);
                                if constexpr (code_has_min<CODE>()) {
                                    es::simd<float, 4> vs4 = ld_cached<float, 4, 16>(xt->s);
                                    vs = vs4.template select<NT, 1>(0);
                                }
                                dpas_accum_r<CODE, NT>(bw, dw0, dw1, mn0, aw, vd, vs, acc, NT);
                            } else {
                                constexpr int G = NT >> 3;
                                const Q81Tile8* qt_base = q_tile8 + static_cast<size_t>(t_tile * G) * static_cast<size_t>(nb32) + kb32;
                                if constexpr (G >= 2) {
                                    if (row_in_wg == 0 && (ib < 7 || sb + 1 < sb_end)) {
                                        const Q81Tile8* nxt = qt_base + 1;
                                        urange<G>([&](auto g) SYCL_ESIMD_FUNCTION {
                                            pf_l1<64>(nxt + static_cast<size_t>(g) * static_cast<size_t>(nb32));
                                        });
                                    }
                                }
                                dpas_accum_qt8_groups<CODE, G>(bw, dw0, dw1, mn0, qt_base, nb32, acc);
                            }
                        }
                    }
                }

                const int n0 = nt * 16;
                const int t0 = t_tile * NT;
                if constexpr (K_SPLIT) {
                    const uint32_t row_base = kGB + static_cast<uint32_t>(row_in_wg * S * NT) * 64u;
                    urange<NT>([&](auto t) SYCL_ESIMD_FUNCTION {
                        es::slm_block_store<float, 16>(row_base + static_cast<uint32_t>(part * NT + t) * 64u, acc[t]);
                    });
                    es::barrier();
                    if (valid_nt) {
                        for (int t = part; t < NT; t += S) {
                            if (t0 + t < M) {
                                es::simd<float, 16> sum = es::slm_block_load<float, 16>(row_base + static_cast<uint32_t>(t) * 64u);
                                for (int p = 1; p < S; ++p) {
                                    sum += es::slm_block_load<float, 16>(row_base + static_cast<uint32_t>(p * NT + t) * 64u);
                                }
                                store_rows16(Y + static_cast<size_t>(t0 + t) * static_cast<size_t>(N), sum, n0, N);
                            }
                        }
                    }
                } else {
                    if (valid_nt) {
                        urange<NT>([&](auto t) SYCL_ESIMD_FUNCTION {
                            if (t0 + t < M) {
                                store_rows16(Y + static_cast<size_t>(t0 + t) * static_cast<size_t>(N), acc[t], n0, N);
                            }
                        });
                    }
                }
            });
    });
}

// =============================================================================
// 6. MoE decode and verification, with identical split-K and summation order.
// =============================================================================

// A single routed row occurs both during decode and in verification
// batches where no other token chose the same expert. Keep its split-K
// reduction contiguous and independent of the four-row accumulator.
template <int CODE, int ROWS, int SPLIT, bool ZERO_SKIP>
SYCL_ESIMD_FUNCTION ESIMD_INLINE void moe_one_row(const uint8_t* weights, const Q81Blk* xr, float* y,
                                                int lid, int nw, int n_tiles_n, int nsb) {
    constexpr uint32_t kGB = code_grid_bytes<CODE>();
    constexpr size_t kTileBytes = iq_soa16_tile_bytes(CODE);
    const int row_in_wg = (SPLIT > 1) ? (lid / SPLIT) : lid;
    const int part = (SPLIT > 1) ? (lid % SPLIT) : 0;
    const int nt = nw * ROWS + row_in_wg;
    const bool valid_nt = (nt < n_tiles_n);

    es::simd<float, 16> acc[1];
    acc[0] = 0.0f;

    if (valid_nt) {
        const uint8_t* w_tile_base = weights + static_cast<size_t>(nt) * static_cast<size_t>(nsb) * kTileBytes;
        const int sb_beg = (SPLIT > 1) ? ((nsb * part) / SPLIT) : 0;
        const int sb_end = (SPLIT > 1) ? ((nsb * (part + 1)) / SPLIT) : nsb;

        for (int sb = sb_beg; sb < sb_end; ++sb) {
            const uint8_t* tp = w_tile_base + static_cast<size_t>(sb) * kTileBytes;
            bool hdr_loaded = false;
            SbHeader<CODE> hdr{};
            for (int ib = 0; ib < 8; ++ib) {
                const int kb32 = sb * 8 + ib;
                const float dx = xr[kb32].d;
                if constexpr (ZERO_SKIP) {
                    if (dx == 0.0f) continue;
                }
                if (!hdr_loaded) {
                    hdr = load_sb_header<CODE>(tp);
                    hdr_loaded = true;
                }
                es::simd<uint32_t, 128> bw;
                es::simd<float, 16> dw0, dw1, mn0;
                decode_sub32_hdr<CODE>(tp, ib, hdr, bw, dw0, dw1, mn0);
                es::simd<int, 8> aw1 = ld_cached<int, 8, 16>(xr[kb32].qs);
                es::simd<float, 1> vd1(dx), vs1(0.0f);
                if constexpr (code_has_min<CODE>()) vs1[0] = xr[kb32].s;
                dpas_accum_r<CODE, 1>(bw, dw0, dw1, mn0, aw1, vd1, vs1, acc, 1);
            }
        }
    }

    if constexpr (SPLIT > 1) {
        const uint32_t base = kGB + static_cast<uint32_t>(row_in_wg * SPLIT) * 64u;
        es::slm_block_store<float, 16>(base + static_cast<uint32_t>(part) * 64u, acc[0]);
        es::barrier();
        if (part == 0 && valid_nt) {
            es::simd<float, 16> sum = es::slm_block_load<float, 16>(base);
            urange<SPLIT - 1>([&](auto p) SYCL_ESIMD_FUNCTION {
                sum += es::slm_block_load<float, 16>(base + static_cast<uint32_t>(p + 1) * 64u);
            });
            st_vec<float, 16, 16>(y + nt * 16, sum);
        }
    } else {
        if (valid_nt) st_vec<float, 16, 16>(y + nt * 16, acc[0]);
    }
}

template <int CODE, int ROWS, int SPLIT, bool ZERO_SKIP>
void launch_esimd_moe_multi_v2(sycl::queue& q, const MultiItem* items_d, int nitems, int N, int K,
                               const Q81Blk* q_raw, bool shared_x, const IqTables& tbl) {
    constexpr int WG = ROWS * SPLIT;
    constexpr uint32_t kGB = code_grid_bytes<CODE>();
    const int nsb = K >> 8;
    const int nb32 = K >> 5;
    const int n_tiles_n = N >> 4;
    const size_t nwg_per_item = static_cast<size_t>((n_tiles_n + ROWS - 1) / ROWS);
    const size_t total_wg = static_cast<size_t>(nitems) * nwg_per_item;

#if NCSY_HAVE_GRF_PROPS
    auto props = sx::properties{sycl::ext::intel::experimental::grf_size<128>};
#endif
    q.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::nd_range<1>(total_wg * WG, WG),
#if NCSY_HAVE_GRF_PROPS
            props,
#endif
            [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                constexpr uint32_t kRedBytes = (SPLIT > 1) ? (static_cast<uint32_t>(ROWS * SPLIT) * 64u) : 0u;
                constexpr uint32_t kSlmBytes = kGB + kRedBytes;
                if constexpr (kSlmBytes > 0u) es::slm_init<kSlmBytes>();

                const int wg_id = static_cast<int>(it.get_group(0));
                const int lid = static_cast<int>(it.get_local_id(0));
                const int idx = wg_id / static_cast<int>(nwg_per_item);
                const int nw = wg_id % static_cast<int>(nwg_per_item);

                load_grid_slm_any<CODE>(lid, WG, tbl);

                const MultiItem m = items_d[idx];
                if (!m.W || !m.y) return;
                const Q81Blk* xr = shared_x ? q_raw : (q_raw + static_cast<size_t>(idx) * static_cast<size_t>(nb32));
                moe_one_row<CODE, ROWS, SPLIT, ZERO_SKIP>(m.W, xr, m.y, lid, nw, n_tiles_n, nsb);
            });
    });
}

template <int CODE, int ROWS, int SPLIT, bool ZERO_SKIP>
void launch_esimd_moe_batch_v2(sycl::queue& q, const BatchMultiItem* bitems_d, int max_items,
                               const int32_t* d_nitems, int N, int K, const float* x_base,
                               const Q81Blk* q_raw, const IqTables& tbl) {
    constexpr int WG = ROWS * SPLIT;
    constexpr uint32_t kGB = code_grid_bytes<CODE>();
    constexpr size_t kTileBytes = iq_soa16_tile_bytes(CODE);
    const int nsb = K >> 8;
    const int nb32 = K >> 5;
    const int n_tiles_n = N >> 4;
    const size_t nwg_per_item = static_cast<size_t>((n_tiles_n + ROWS - 1) / ROWS);
    const size_t total_wg = static_cast<size_t>(max_items) * nwg_per_item;

#if NCSY_HAVE_GRF_PROPS
    auto props = sx::properties{sycl::ext::intel::experimental::grf_size<128>};
#endif
    q.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::nd_range<1>(total_wg * WG, WG),
#if NCSY_HAVE_GRF_PROPS
            props,
#endif
            [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                constexpr uint32_t kRedBytes = (SPLIT > 1) ? (static_cast<uint32_t>(ROWS * SPLIT * 4) * 64u) : 0u;
                constexpr uint32_t kSlmBytes = kGB + kRedBytes;
                if constexpr (kSlmBytes > 0u) es::slm_init<kSlmBytes>();

                const int wg_id = static_cast<int>(it.get_group(0));
                const int lid = static_cast<int>(it.get_local_id(0));
                const int idx = wg_id / static_cast<int>(nwg_per_item);
                const int nw = wg_id % static_cast<int>(nwg_per_item);

                if (d_nitems && idx >= d_nitems[0]) return;
                const BatchMultiItem m = bitems_d[idx];
                const int cnt = m.cnt;
                if (cnt <= 0 || !m.W) return;

                load_grid_slm_any<CODE>(lid, WG, tbl);

                // cnt is uniform across the work-group, including the barrier in moe_one_row.
                if (cnt == 1) {
                    const size_t row = static_cast<size_t>(m.x[0] - x_base) / static_cast<size_t>(K);
                    const Q81Blk* x = q_raw + row * static_cast<size_t>(nb32);
                    moe_one_row<CODE, ROWS, SPLIT, ZERO_SKIP>(m.W, x, m.y[0], lid, nw, n_tiles_n, nsb);
                    return;
                }

                const Q81Blk* xr[4];
                urange<4>([&](auto c) SYCL_ESIMD_FUNCTION {
                    const int cc = (c < cnt) ? c : 0;
                    const size_t row_idx = static_cast<size_t>(m.x[cc] - x_base) / static_cast<size_t>(K);
                    xr[c] = q_raw + row_idx * static_cast<size_t>(nb32);
                });

                const int row_in_wg = (SPLIT > 1) ? (lid / SPLIT) : lid;
                const int part = (SPLIT > 1) ? (lid % SPLIT) : 0;
                const int nt = nw * ROWS + row_in_wg;
                const bool valid_nt = (nt < n_tiles_n);

                es::simd<float, 16> acc[4];
                urange<4>([&](auto c) SYCL_ESIMD_FUNCTION { acc[c] = 0.0f; });

                if (valid_nt) {
                    const uint8_t* w_tile_base = m.W + static_cast<size_t>(nt) * static_cast<size_t>(nsb) * kTileBytes;
                    const int sb_beg = (SPLIT > 1) ? ((nsb * part) / SPLIT) : 0;
                    const int sb_end = (SPLIT > 1) ? ((nsb * (part + 1)) / SPLIT) : nsb;

                    if (cnt == 2) {
                        const Q81Blk* xr0 = xr[0];
                        const Q81Blk* xr1 = xr[1];
                        for (int sb = sb_beg; sb < sb_end; ++sb) {
                            const uint8_t* tp = w_tile_base + static_cast<size_t>(sb) * kTileBytes;
                            bool hdr_loaded = false;
                            SbHeader<CODE> hdr{};
                            for (int ib = 0; ib < 8; ++ib) {
                                const int kb32 = sb * 8 + ib;
                                const float d0 = xr0[kb32].d;
                                const float d1 = xr1[kb32].d;
                                if constexpr (ZERO_SKIP) { if (d0 == 0.0f && d1 == 0.0f) continue; }
                                if (!hdr_loaded) { hdr = load_sb_header<CODE>(tp); hdr_loaded = true; }
                                es::simd<uint32_t, 128> bw;
                                es::simd<float, 16> dw0, dw1, mn0;
                                decode_sub32_hdr<CODE>(tp, ib, hdr, bw, dw0, dw1, mn0);
                                es::simd<int, 16> aw2;
                                aw2.template select<8, 1>(0) = ld_cached<int, 8, 16>(xr0[kb32].qs);
                                aw2.template select<8, 1>(8) = ld_cached<int, 8, 16>(xr1[kb32].qs);
                                es::simd<float, 2> vd2, vs2(0.0f);
                                vd2[0] = d0; vd2[1] = d1;
                                if constexpr (code_has_min<CODE>()) { vs2[0] = xr0[kb32].s; vs2[1] = xr1[kb32].s; }
                                dpas_accum_r<CODE, 2>(bw, dw0, dw1, mn0, aw2, vd2, vs2, acc, 2);
                            }
                        }
                    } else {
                        for (int sb = sb_beg; sb < sb_end; ++sb) {
                            const uint8_t* tp = w_tile_base + static_cast<size_t>(sb) * kTileBytes;
                            bool hdr_loaded = false;
                            SbHeader<CODE> hdr{};
                            for (int ib = 0; ib < 8; ++ib) {
                                const int kb32 = sb * 8 + ib;
                                es::simd<float, 4> vd(0.0f), vs(0.0f);
                                bool any_nz = false;
                                urange<4>([&](auto c) SYCL_ESIMD_FUNCTION {
                                    if (c < cnt) {
                                        const float dc = xr[c][kb32].d;
                                        vd[c] = dc;
                                        if constexpr (code_has_min<CODE>()) vs[c] = xr[c][kb32].s;
                                        if (dc != 0.0f) any_nz = true;
                                    }
                                });
                                if constexpr (ZERO_SKIP) {
                                    if (!any_nz) continue;
                                }
                                if (!hdr_loaded) {
                                    hdr = load_sb_header<CODE>(tp);
                                    hdr_loaded = true;
                                }
                                es::simd<uint32_t, 128> bw;
                                es::simd<float, 16> dw0, dw1, mn0;
                                decode_sub32_hdr<CODE>(tp, ib, hdr, bw, dw0, dw1, mn0);

                                es::simd<int, 32> aw(0);
                                urange<4>([&](auto c) SYCL_ESIMD_FUNCTION {
                                    if (c < cnt) aw.template select<8, 1>(c * 8) = ld_cached<int, 8, 16>(xr[c][kb32].qs);
                                });
                                dpas_accum_r<CODE, 4>(bw, dw0, dw1, mn0, aw, vd, vs, acc, cnt);
                            }
                        }
                    }
                }

                if constexpr (SPLIT > 1) {
                    const uint32_t base = kGB + static_cast<uint32_t>(row_in_wg * SPLIT * 4) * 64u;
                    urange<4>([&](auto c) SYCL_ESIMD_FUNCTION {
                        if (c < cnt) {
                            es::slm_block_store<float, 16>(base + static_cast<uint32_t>(part * 4 + c) * 64u, acc[c]);
                        }
                    });
                    es::barrier();
                    if (part < cnt && valid_nt) {
                        es::simd<float, 16> sum = es::slm_block_load<float, 16>(base + static_cast<uint32_t>(part) * 64u);
                        urange<SPLIT - 1>([&](auto p) SYCL_ESIMD_FUNCTION {
                            sum += es::slm_block_load<float, 16>(base + static_cast<uint32_t>((p + 1) * 4 + part) * 64u);
                        });
                        st_vec<float, 16, 16>(m.y[part] + nt * 16, sum);
                    }
                } else {
                    if (valid_nt) {
                        urange<4>([&](auto c) SYCL_ESIMD_FUNCTION {
                            if (c < cnt) st_vec<float, 16, 16>(m.y[c] + nt * 16, acc[c]);
                        });
                    }
                }
            });
    });
}

// =============================================================================
// 7. Wave-2 Bucketed Grouped MoE Prefill (NT in {8, 16, 32}, ZERO_SKIP on W2!)
// =============================================================================
template <int CODE, int NT, bool ZERO_SKIP>
void launch_esimd_moe_grouped_v2(sycl::queue& q, const Tile* tiles_d, int ntiles, int N, int K,
                                 const Q81Tile8* qt8, float* Y, const int32_t* ymap, const IqTables& tbl) {
    constexpr int WG = 16;
    constexpr int G = NT >> 3;
    constexpr uint32_t kGB = code_grid_bytes<CODE>();
    constexpr size_t kTileBytes = iq_soa16_tile_bytes(CODE);
    const int nsb = K >> 8;
    const int nb32 = K >> 5;
    const int n_tiles_n = N >> 4;
    const size_t nwg_per_tile = static_cast<size_t>((n_tiles_n + WG - 1) / WG);
    const size_t total_wg = static_cast<size_t>(ntiles) * nwg_per_tile;

#if NCSY_HAVE_GRF_PROPS
    auto props = sx::properties{sycl::ext::intel::experimental::grf_size<128>};
#endif
    q.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::nd_range<1>(total_wg * WG, WG),
#if NCSY_HAVE_GRF_PROPS
            props,
#endif
            [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                if constexpr (kGB > 0u) es::slm_init<kGB>();

                const int wg_id = static_cast<int>(it.get_group(0));
                const int lid = static_cast<int>(it.get_local_id(0));
                const int ti = wg_id / static_cast<int>(nwg_per_tile);
                const int nw = wg_id % static_cast<int>(nwg_per_tile);

                load_grid_slm_any<CODE>(lid, WG, tbl);

                const Tile tl = tiles_d[ti];
                const int nr = tl.nrows;
                const int nt = nw * WG + lid;
                const bool valid_nt = (nt < n_tiles_n) && (nr > 0);

                es::simd<float, 16> acc[NT];
                urange<NT>([&](auto r) SYCL_ESIMD_FUNCTION { acc[r] = 0.0f; });

                if (valid_nt) {
                    const uint8_t* w_tile_base = tl.W + static_cast<size_t>(nt) * static_cast<size_t>(nsb) * kTileBytes;
                    const Q81Tile8* tile_qt8 = qt8 + static_cast<size_t>(ti) * static_cast<size_t>(G * nb32);

                    for (int sb = 0; sb < nsb; ++sb) {
                        const uint8_t* tp = w_tile_base + static_cast<size_t>(sb) * kTileBytes;
                        bool hdr_loaded = false;
                        SbHeader<CODE> hdr{};
                        for (int ib = 0; ib < 8; ++ib) {
                            const int kb32 = sb * 8 + ib;
                            const Q81Tile8* qt_base = tile_qt8 + static_cast<size_t>(kb32) * static_cast<size_t>(G);
                            if constexpr (ZERO_SKIP) {
                                float mx_d = 0.0f;
                                urange<G>([&](auto g) SYCL_ESIMD_FUNCTION {
                                    es::simd<float, 8> vd = ld_cached<float, 8, 32>(qt_base[g].d);
                                    float hv = es::hmax<float>(vd);
                                    if (hv > mx_d) mx_d = hv;
                                });
                                if (mx_d == 0.0f) continue;
                            }
                            if (!hdr_loaded) {
                                hdr = load_sb_header<CODE>(tp);
                                hdr_loaded = true;
                            }
                            es::simd<uint32_t, 128> bw;
                            es::simd<float, 16> dw0, dw1, mn0;
                            decode_sub32_hdr<CODE>(tp, ib, hdr, bw, dw0, dw1, mn0);
                            dpas_accum_qt8_groups<CODE, G>(bw, dw0, dw1, mn0, qt_base, 1, acc);
                        }
                    }

                    for (int r = 0; r < nr; ++r) {
                        const int yr = ymap ? ymap[tl.row0 + r] : (tl.row0 + r);
                        st_vec<float, 16, 16>(Y + static_cast<size_t>(yr) * static_cast<size_t>(N) + nt * 16, acc[r]);
                    }
                }
            });
    });
}

// =============================================================================
// 8. Single-Launch ESIMD GRF128 F32 GEMM / Verify GEMV (gate, wdecay, wbeta)
//    1 output row per thread, 64-wide vector FMA (mul_add<64>), 1 reduction at end!
//    Bit-exact across M=1 and M=2..8 verify (identical K-split reduction)!
// =============================================================================
SYCL_ESIMD_FUNCTION ESIMD_INLINE float hsum64(es::simd<float, 64> v) {
    es::simd<float, 32> s32 = v.template select<32, 1>(0) + v.template select<32, 1>(32);
    es::simd<float, 16> s16 = s32.template select<16, 1>(0) + s32.template select<16, 1>(16);
    es::simd<float, 8>  s8  = s16.template select<8, 1>(0)  + s16.template select<8, 1>(8);
    es::simd<float, 4>  s4  = s8.template select<4, 1>(0)   + s8.template select<4, 1>(4);
    es::simd<float, 2>  s2  = s4.template select<2, 1>(0)   + s4.template select<2, 1>(2);
    return static_cast<float>(s2[0]) + static_cast<float>(s2[1]);
}

SYCL_ESIMD_FUNCTION ESIMD_INLINE float hsum128(es::simd<float, 128> v) {
    es::simd<float, 64> s64 = v.template select<64, 1>(0) + v.template select<64, 1>(64);
    return hsum64(s64);
}

SYCL_ESIMD_FUNCTION ESIMD_INLINE es::simd<uint32_t, 8> f32x16_to_bf16_u32(es::simd<float, 16> f) {
    es::simd<uint32_t, 16> u = f.template bit_cast_view<uint32_t>();
    u = (u + 0x7FFFu + ((u >> 16) & 1u)) >> 16;
    es::simd<uint16_t, 16> h = u;
    return h.template bit_cast_view<uint32_t>();
}

SYCL_ESIMD_FUNCTION ESIMD_INLINE es::simd<float, 64> bf16x64_to_f32(es::simd<uint16_t, 64> h) {
    es::simd<uint32_t, 64> u = h;
    u = u << 16;
    return u.template bit_cast_view<float>();
}

// For K=3072, keep four independent 768-column parts in the same
// reduction order as the general ESIMD path. K=768 has just one part.
template <int Parts, int Rows>
void compact_bf_decode(sycl::queue& q, const uint16_t* w, int N, const float* x, float* y) {
    static_assert(Parts == 1 || Parts == 4);
    constexpr int size = Parts * Rows;
    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(N) * Parts, size),
#if NCSY_HAVE_GRF_PROPS
                       sx::properties{sycl::ext::intel::experimental::grf_size<128>},
#endif
                       [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
            if constexpr (Parts == 4) es::slm_init<4 * size>();
            const int g = it.get_global_id(0);
            const int row = g / Parts;
            const int part = g % Parts;
            es::simd<float, 64> acc(0.f);
#pragma unroll 4
            for (int i = 0; i < 12; ++i) {
                const auto a = ld_cached<float, 64, 16>(x + part * 768 + i * 64);
                const auto t = ld_past<uint16_t, 64, 16>(w + g * 768 + i * 64);
                acc = mul_add<64>(bf16x64_to_f32(t), a, acc);
            }
            const float sum = hsum64(acc);
            if constexpr (Parts == 4) {
                const uint32_t offset = it.get_local_id(0) * 4;
                es::slm_scalar_store<float>(offset, sum);
                es::barrier();
                if (part == 0) {
                    auto v = es::slm_block_load<float, 4>(offset);
                    y[row] = ((sum + static_cast<float>(v[1])) + static_cast<float>(v[2])) + static_cast<float>(v[3]);
                }
            } else {
                y[row] = sum;
            }
        });
    });
}

template <bool IS_BF16, int NT, bool K_SPLIT>
void launch_esimd_raw_decode(sycl::queue& q, const void* W_ptr, int N, int K, int M,
                             const float* X, float* Y, int S_in) {
    const int S = K_SPLIT ? S_in : 1;
    const int n_tiles_t = (NT == 1) ? 1 : ((M + NT - 1) / NT);
    const int rows = K_SPLIT ? std::max(1, std::min(N, 32 / S)) : std::min(N, 16);
    const int wg_size = rows * S;
    const size_t nwg_n = static_cast<size_t>((N + rows - 1) / rows);
    const size_t total_wg = nwg_n * static_cast<size_t>(n_tiles_t);

#if NCSY_HAVE_GRF_PROPS
    auto props = sx::properties{sycl::ext::intel::experimental::grf_size<128>};
#endif
    q.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::nd_range<1>(total_wg * static_cast<size_t>(wg_size), static_cast<size_t>(wg_size)),
#if NCSY_HAVE_GRF_PROPS
            props,
#endif
            [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                constexpr uint32_t kRedBytes = K_SPLIT ? (32u * static_cast<uint32_t>(NT) * 4u) : 0u;
                if constexpr (kRedBytes > 0u) es::slm_init<kRedBytes>();

                const int wg_id = static_cast<int>(it.get_group(0));
                const int lid = static_cast<int>(it.get_local_id(0));
                const int t_tile = wg_id / static_cast<int>(nwg_n);
                const int nw = wg_id % static_cast<int>(nwg_n);

                const int row_in_wg = K_SPLIT ? (lid / S) : lid;
                const int part = K_SPLIT ? (lid % S) : 0;
                const int row = nw * rows + row_in_wg;
                const int t0 = t_tile * NT;
                const bool valid_row = (row < N);

                es::simd<float, 64> vacc[NT];
                urange<NT>([&](auto t) SYCL_ESIMD_FUNCTION { vacc[t] = 0.0f; });

                if (valid_row) {
                    const int nk64 = K >> 6;
                    const int b0 = K_SPLIT ? ((nk64 * part) / S) : 0;
                    const int b1 = K_SPLIT ? ((nk64 * (part + 1)) / S) : nk64;

                    for (int kb = b0; kb < b1; ++kb) {
                        const int k0 = kb * 64;
                        es::simd<float, 64> wv;
                        if constexpr (IS_BF16) {
                            const uint16_t* wr = static_cast<const uint16_t*>(W_ptr) + static_cast<size_t>(row) * static_cast<size_t>(K) + k0;
                            wv = bf16x64_to_f32(ld_past<uint16_t, 64, 16>(wr));
                        } else {
                            const float* wr = static_cast<const float*>(W_ptr) + static_cast<size_t>(row) * static_cast<size_t>(K) + k0;
                            wv = ld_past<float, 64, 16>(wr);
                        }
                        urange<NT>([&](auto t) SYCL_ESIMD_FUNCTION {
                            if (t0 + t < M) {
                                es::simd<float, 64> xv = ld_cached<float, 64, 16>(X + static_cast<size_t>(t0 + t) * static_cast<size_t>(K) + k0);
                                vacc[t] = mul_add<64>(wv, xv, vacc[t]);
                            }
                        });
                    }
                }

                es::simd<float, NT> res(0.0f);
                if (valid_row) {
                    urange<NT>([&](auto t) SYCL_ESIMD_FUNCTION {
                        if (t0 + t < M) res[t] = hsum64(vacc[t]);
                    });
                }

                if constexpr (K_SPLIT) {
                    const uint32_t row_base = static_cast<uint32_t>(row_in_wg * S * NT) * 4u;
                    if constexpr (NT == 1) {
                        es::slm_scalar_store<float>(row_base + static_cast<uint32_t>(part) * 4u, static_cast<float>(res[0]));
                    } else {
                        es::slm_block_store<float, NT>(row_base + static_cast<uint32_t>(part * NT) * 4u, res);
                    }
                    es::barrier();
                    if (part == 0 && valid_row) {
                        es::simd<float, NT> sum = res;
                        for (int p = 1; p < S; ++p) {
                            if constexpr (NT == 1) {
                                sum[0] = static_cast<float>(sum[0]) + es::slm_scalar_load<float>(row_base + static_cast<uint32_t>(p) * 4u);
                            } else {
                                sum += es::slm_block_load<float, NT>(row_base + static_cast<uint32_t>(p * NT) * 4u);
                            }
                        }
                        urange<NT>([&](auto t) SYCL_ESIMD_FUNCTION {
                            if (t0 + t < M) Y[static_cast<size_t>(t0 + t) * static_cast<size_t>(N) + row] = sum[t];
                        });
                    }
                } else {
                    if (valid_row) {
                        urange<NT>([&](auto t) SYCL_ESIMD_FUNCTION {
                            if (t0 + t < M) Y[static_cast<size_t>(t0 + t) * static_cast<size_t>(N) + row] = res[t];
                        });
                    }
                }
            });
    });
}

// Xe2 XMX DPAS prefill GEMM for C_BF16 (bf16 DPAS, 180 TF) and C_F32 (tf32 DPAS, 90 TF)!
// Handles ANY N >= 1 (including N=24 wdecay, N=72 wbeta, N=512 gate.weight) with 0 B spills!
template <bool IS_BF16>
void launch_esimd_raw_xmx_prefill(sycl::queue& q, const void* W_ptr, int N, int K, int M,
                                  const float* X, float* Y) {
    constexpr int MT = 2;              // 16 tokens per thread (2 x 8 DPAS)
    constexpr int TM = MT * 8;         // 16 tokens
    const int n_tiles_n = (N + 15) >> 4;
    const int n_tiles_m = (M + TM - 1) / TM;
    const int wg_n = (n_tiles_n >= 16) ? 16 : n_tiles_n;
    const size_t nwg_n = static_cast<size_t>((n_tiles_n + wg_n - 1) / wg_n);
    const size_t total_wg = nwg_n * static_cast<size_t>(n_tiles_m);

#if NCSY_HAVE_GRF_PROPS
    auto props = sx::properties{sycl::ext::intel::experimental::grf_size<128>};
#endif
    q.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::nd_range<1>(total_wg * static_cast<size_t>(wg_n), static_cast<size_t>(wg_n)),
#if NCSY_HAVE_GRF_PROPS
            props,
#endif
            [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                const int wg_id = static_cast<int>(it.get_group(0));
                const int lid = static_cast<int>(it.get_local_id(0));
                const int mt = wg_id / static_cast<int>(nwg_n);
                const int nw = wg_id % static_cast<int>(nwg_n);
                const int nt = nw * wg_n + lid;
                const int n0 = nt * 16;
                const int m0 = mt * TM;
                if (n0 >= N || m0 >= M) return;

                es::simd<float, 128> acc[MT];
                acc[0] = 0.0f;
                acc[1] = 0.0f;

                if constexpr (IS_BF16) {
                    const uint16_t* Wb = static_cast<const uint16_t*>(W_ptr);
                    for (int k = 0; k < K; k += 16) {
                        es::simd<uint32_t, 128> bw(0u);
                        urange<16>([&](auto r) SYCL_ESIMD_FUNCTION {
                            const int rr = n0 + r;
                            if (rr < N) {
                                es::simd<uint32_t, 8> wrow = ld_past<uint32_t, 8, 4>(
                                    reinterpret_cast<const uint32_t*>(Wb + static_cast<size_t>(rr) * static_cast<size_t>(K) + k));
                                bw.template select<8, 16>(r) = wrow;
                            }
                        });
                        es::simd<int, 128> bi = bw.template bit_cast_view<int>();
                        urange<MT>([&](auto mi) SYCL_ESIMD_FUNCTION {
                            es::simd<uint32_t, 64> aw(0u);
                            urange<8>([&](auto t) SYCL_ESIMD_FUNCTION {
                                const int tm = m0 + mi * 8 + t;
                                if (tm < M) {
                                    es::simd<float, 16> xf = ld_cached<float, 16, 16>(X + static_cast<size_t>(tm) * static_cast<size_t>(K) + k);
                                    aw.template select<8, 1>(t * 8) = f32x16_to_bf16_u32(xf);
                                }
                            });
                            es::simd<int, 64> ai = aw.template bit_cast_view<int>();
#ifdef NCSY_DG2
                            urange<2>([&](auto half_idx) SYCL_ESIMD_FUNCTION {
                                es::simd<int, 64> part;
                                es::simd<float, 64> sums;
                                urange<8>([&](auto r) SYCL_ESIMD_FUNCTION {
                                    part.template select<8, 1>(8*r) = bi.template select<8, 1>(16*r + 8*half_idx);
                                    sums.template select<8, 1>(8*r) = acc[mi].template select<8, 1>(16*r + 8*half_idx);
                                });
                                sums = es::xmx::dpas<8, 8, float, float, int, int,
                                    es::xmx::dpas_argument_type::bf16,
                                    es::xmx::dpas_argument_type::bf16>(sums, part, ai);
                                urange<8>([&](auto r) SYCL_ESIMD_FUNCTION {
                                    acc[mi].template select<8, 1>(16*r + 8*half_idx) = sums.template select<8, 1>(8*r);
                                });
                            });
#else
                            acc[mi] = es::xmx::dpas<8, 8, float, float, int, int,
                                                    es::xmx::dpas_argument_type::bf16,
                                                    es::xmx::dpas_argument_type::bf16>(acc[mi], bi, ai);
#endif
                        });
                    }
                } else {
                    const float* Wf = static_cast<const float*>(W_ptr);
                    for (int k = 0; k < K; k += 8) {
                        es::simd<float, 128> bw(0.0f);
                        urange<16>([&](auto r) SYCL_ESIMD_FUNCTION {
                            const int rr = n0 + r;
                            if (rr < N) {
                                es::simd<float, 8> wrow = ld_past<float, 8, 16>(Wf + static_cast<size_t>(rr) * static_cast<size_t>(K) + k);
                                bw.template select<8, 16>(r) = wrow;
                            }
                        });
                        urange<MT>([&](auto mi) SYCL_ESIMD_FUNCTION {
                            es::simd<float, 64> aw(0.0f);
                            urange<8>([&](auto t) SYCL_ESIMD_FUNCTION {
                                const int tm = m0 + mi * 8 + t;
                                if (tm < M) {
                                    aw.template select<8, 1>(t * 8) = ld_cached<float, 8, 16>(X + static_cast<size_t>(tm) * static_cast<size_t>(K) + k);
                                }
                            });
                            acc[mi] = es::xmx::dpas<8, 8, float, float, float, float,
                                                    es::xmx::dpas_argument_type::tf32,
                                                    es::xmx::dpas_argument_type::tf32>(acc[mi], bw, aw);
                        });
                    }
                }

                urange<MT>([&](auto mi) SYCL_ESIMD_FUNCTION {
                    urange<8>([&](auto t) SYCL_ESIMD_FUNCTION {
                        const int tm = m0 + mi * 8 + t;
                        if (tm < M) {
                            store_rows16(Y + static_cast<size_t>(tm) * static_cast<size_t>(N),
                                         acc[mi].template select<16, 1>(t * 16), n0, N);
                        }
                    });
                });
            });
    });
}

// =============================================================================
// 9. Pure-ESIMD GRF128 Gated DeltaProduct (P=3) Recurrence Scan
//    96 WGs (4 WGs/head x 24 heads = exact 3.0 WGs/core on 32-core B70!) x 16 threads/WG.
//    Each thread owns 1 V-row (simd<float, 128> = 16 GRFs) -> ZERO subgroup shuffles, 0 B spills!
// =============================================================================
void gdp_scan_esimd_prefill(sycl::queue& q, float* S, const float* qn, const float* kn, const float* co,
                            const float* beta, const float* decay, float* out, int T) {
    constexpr int BT = 16;
    constexpr int WG = 16;
    // SLM layout (36,160 B total -> 3 WGs/core fit easily in 128 KB SLM):
    constexpr uint32_t kOffK = 0u;                               // BT * 3 * 128 * 4 = 24576 B
    constexpr uint32_t kOffQ = kOffK + BT * 3 * 128 * 4;         // BT * 128 * 4     =  8192 B
    constexpr uint32_t kOffV = kOffQ + BT * 128 * 4;             // BT * 3 * 16 * 4  =  3072 B
    constexpr uint32_t kOffB = kOffV + BT * 3 * 16 * 4;          // BT * 4 * 4       =   256 B (padded to 4 floats/tok)
    constexpr uint32_t kOffD = kOffB + BT * 16;                  // BT * 4           =    64 B
    constexpr uint32_t kSlmBytes = kOffD + BT * 4;               // 36160 B

#if NCSY_HAVE_GRF_PROPS
    auto props = sx::properties{sycl::ext::intel::experimental::grf_size<128>};
#endif
    q.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::nd_range<1>(static_cast<size_t>(96 * WG), static_cast<size_t>(WG)),
#if NCSY_HAVE_GRF_PROPS
            props,
#endif
            [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                es::slm_init<kSlmBytes>();
                const int gid = static_cast<int>(it.get_group(0));
                const int hh = gid >> 2;             // 0..23
                const int vq = gid & 3;              // 0..3 (quarter of 64 V-rows -> 16 V-rows/WG)
                const int lid = static_cast<int>(it.get_local_id(0));  // 0..15
                const int v_row = vq * 16 + lid;

                float* Sr = S + static_cast<size_t>(hh * 64 + v_row) * 128u;
                es::simd<float, 128> sv;
                sv.template select<64, 1>(0)  = ld_cached<float, 64, 16>(Sr);
                sv.template select<64, 1>(64) = ld_cached<float, 64, 16>(Sr + 64);

                for (int t0 = 0; t0 < T; t0 += BT) {
                    const int cnt = (T - t0 < BT) ? (T - t0) : BT;
                    // Cooperative load of BT=16 tokens: thread lid loads token lid!
                    if (lid < cnt) {
                        const int tok = t0 + lid;
                        const float* kp = kn + (static_cast<size_t>(tok) * 72u + static_cast<size_t>(hh) * 3u) * 128u;
                        urange<6>([&](auto c) SYCL_ESIMD_FUNCTION {
                            es::simd<float, 64> tmp = ld_cached<float, 64, 16>(kp + c * 64);
                            es::slm_block_store<float, 64>(kOffK + static_cast<uint32_t>((lid * 6 + c) * 256), tmp);
                        });
                        const float* qp = qn + (static_cast<size_t>(tok) * 24u + static_cast<size_t>(hh)) * 128u;
                        urange<2>([&](auto c) SYCL_ESIMD_FUNCTION {
                            es::simd<float, 64> tmp = ld_cached<float, 64, 16>(qp + c * 64);
                            es::slm_block_store<float, 64>(kOffQ + static_cast<uint32_t>((lid * 2 + c) * 256), tmp);
                        });
                        const float* vp_base = co + static_cast<size_t>(tok) * 16896u + 12288u + static_cast<size_t>(hh) * 192u + static_cast<size_t>(vq) * 16u;
                        urange<3>([&](auto p) SYCL_ESIMD_FUNCTION {
                            es::simd<float, 16> vtmp = ld_cached<float, 16, 16>(vp_base + p * 64);
                            es::slm_block_store<float, 16>(kOffV + static_cast<uint32_t>((lid * 3 + p) * 64), vtmp);
                        });
                        es::simd<float, 4> bv(0.0f);
                        const float* bp = beta + static_cast<size_t>(tok) * 72u + static_cast<size_t>(hh) * 3u;
                        bv[0] = bp[0]; bv[1] = bp[1]; bv[2] = bp[2];
                        es::slm_block_store<float, 4>(kOffB + static_cast<uint32_t>(lid) * 16u, bv);
                        es::slm_scalar_store<float>(kOffD + static_cast<uint32_t>(lid) * 4u, decay[static_cast<size_t>(tok) * 24u + static_cast<size_t>(hh)]);
                    }
                    es::barrier();

                    for (int tt = 0; tt < cnt; ++tt) {
                        const float dc = es::slm_scalar_load<float>(kOffD + static_cast<uint32_t>(tt) * 4u);
                        sv = sv * dc;
                        es::simd<float, 4> bv = es::slm_block_load<float, 4>(kOffB + static_cast<uint32_t>(tt) * 16u);
                        urange<3>([&](auto p) SYCL_ESIMD_FUNCTION {
                            const uint32_t koff = kOffK + static_cast<uint32_t>((tt * 3 + p) * 512);
                            es::simd<float, 128> kv;
                            kv.template select<64, 1>(0)  = es::slm_block_load<float, 64>(koff);
                            kv.template select<64, 1>(64) = es::slm_block_load<float, 64>(koff + 256u);
                            const float proj_v = hsum128(sv * kv);
                            const float vv = es::slm_scalar_load<float>(kOffV + static_cast<uint32_t>((tt * 3 + p) * 64 + lid * 4));
                            const float delta = (vv - proj_v) * bv[p];
                            sv = mul_add<128>(kv, es::simd<float, 128>(delta), sv);
                        });
                        const uint32_t qoff = kOffQ + static_cast<uint32_t>(tt) * 512u;
                        es::simd<float, 128> qv;
                        qv.template select<64, 1>(0)  = es::slm_block_load<float, 64>(qoff);
                        qv.template select<64, 1>(64) = es::slm_block_load<float, 64>(qoff + 256u);
                        const float ov = hsum128(sv * qv);
                        out[(static_cast<size_t>(t0 + tt) * 24u + static_cast<size_t>(hh)) * 64u + static_cast<size_t>(v_row)] = ov;
                    }
                    es::barrier();
                }

                st_vec<float, 64, 16>(Sr, sv.template select<64, 1>(0));
                st_vec<float, 64, 16>(Sr + 64, sv.template select<64, 1>(64));
            });
    });
}

void gdp_scan_esimd_short(sycl::queue& q, float* S, float* S_hist, const float* qn, const float* kn, const float* co,
                          const float* beta, const float* decay, float* out, int T) {
    constexpr int WG = 16;
#if NCSY_HAVE_GRF_PROPS
    auto props = sx::properties{sycl::ext::intel::experimental::grf_size<128>};
#endif
    q.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::nd_range<1>(static_cast<size_t>(96 * WG), static_cast<size_t>(WG)),
#if NCSY_HAVE_GRF_PROPS
            props,
#endif
            [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                const int gid = static_cast<int>(it.get_group(0));
                const int hh = gid >> 2;
                const int vq = gid & 3;
                const int lid = static_cast<int>(it.get_local_id(0));
                const int v_row = vq * 16 + lid;
                const int row = hh * 64 + v_row;

                float* Sr = S + static_cast<size_t>(row) * 128u;
                es::simd<float, 128> sv;
                sv.template select<64, 1>(0)  = ld_cached<float, 64, 16>(Sr);
                sv.template select<64, 1>(64) = ld_cached<float, 64, 16>(Sr + 64);

                for (int t = 0; t < T; ++t) {
                    sv = sv * decay[static_cast<size_t>(t) * 24u + static_cast<size_t>(hh)];
                    const float* kp_base = kn + (static_cast<size_t>(t) * 72u + static_cast<size_t>(hh) * 3u) * 128u;
                    const float* vp_base = co + static_cast<size_t>(t) * 16896u + 12288u + static_cast<size_t>(hh) * 192u + static_cast<size_t>(v_row);
                    const float* bp = beta + static_cast<size_t>(t) * 72u + static_cast<size_t>(hh) * 3u;
                    urange<3>([&](auto p) SYCL_ESIMD_FUNCTION {
                        const float* kp = kp_base + p * 128;
                        es::simd<float, 128> kv;
                        kv.template select<64, 1>(0)  = ld_cached<float, 64, 16>(kp);
                        kv.template select<64, 1>(64) = ld_cached<float, 64, 16>(kp + 64);
                        const float proj_v = hsum128(sv * kv);
                        const float delta = (vp_base[p * 64] - proj_v) * bp[p];
                        sv = mul_add<128>(kv, es::simd<float, 128>(delta), sv);
                    });
                    const float* qp = qn + (static_cast<size_t>(t) * 24u + static_cast<size_t>(hh)) * 128u;
                    es::simd<float, 128> qv;
                    qv.template select<64, 1>(0)  = ld_cached<float, 64, 16>(qp);
                    qv.template select<64, 1>(64) = ld_cached<float, 64, 16>(qp + 64);
                    out[(static_cast<size_t>(t) * 24u + static_cast<size_t>(hh)) * 64u + static_cast<size_t>(v_row)] = hsum128(sv * qv);
                    if (S_hist) {
                        float* Sh = S_hist + static_cast<size_t>(t) * (24u * 64u * 128u) + static_cast<size_t>(row) * 128u;
                        st_vec<float, 64, 16>(Sh, sv.template select<64, 1>(0));
                        st_vec<float, 64, 16>(Sh + 64, sv.template select<64, 1>(64));
                    }
                }

                st_vec<float, 64, 16>(Sr, sv.template select<64, 1>(0));
                st_vec<float, 64, 16>(Sr + 64, sv.template select<64, 1>(64));
            });
    });
}

// One 16-output tile per group and one superblock per work item, as in
// choose_verify_split for these widths. Only the local reduction is shared.
template <int CODE, int NT, int Parts>
void launch_bmg_dense(sycl::queue& q, const uint8_t* W, int N, int M,
                      const Q81Blk* raw, const Q81Tile8* tile, float* Y) {
    static_assert(code_grid_bytes<CODE>() == 0 && (NT == 1 || NT == 2 || NT == 4));
    constexpr size_t bytes = iq_soa16_tile_bytes(CODE);
#if NCSY_HAVE_GRF_PROPS
    auto props = sx::properties{sycl::ext::intel::experimental::grf_size<128>};
#endif
    q.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::nd_range<1>(static_cast<size_t>(N / 16) * Parts, Parts),
#if NCSY_HAVE_GRF_PROPS
            props,
#endif
            [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                es::slm_init<Parts * NT * 64u>();
                const int part = static_cast<int>(it.get_local_id(0));
                const int n = static_cast<int>(it.get_group(0)) * 16;
                const uint8_t* wp = W + it.get_global_id(0) * bytes;
                const SbHeader<CODE> hdr = load_sb_header<CODE>(wp);
                es::simd<float, 16> acc[NT];
                urange<NT>([&](auto t) SYCL_ESIMD_FUNCTION { acc[t] = 0.0f; });
#pragma unroll 8
                for (int ib = 0; ib < 8; ++ib) {
                    const int k = part * 8 + ib;
                    es::simd<uint32_t, 128> bw;
                    es::simd<float, 16> d0, d1, mn;
                    decode_sub32_hdr<CODE>(wp, ib, hdr, bw, d0, d1, mn);
                    es::simd<int, 8 * NT> x;
                    es::simd<float, NT> d, s(0.0f);
                    if constexpr (NT == 1) {
                        x = ld_cached<int, 8, 16>(raw[k].qs);
                        d[0] = raw[k].d;
                        if constexpr (code_has_min<CODE>()) s[0] = raw[k].s;
                    } else {
                        x = ld_cached<int, 8 * NT, 64>(tile[k].qs);
                        d = ld_cached<float, 4, 16>(tile[k].d).template select<NT, 1>(0);
                        if constexpr (code_has_min<CODE>()) s = ld_cached<float, 4, 16>(tile[k].s).template select<NT, 1>(0);
                    }
                    dpas_accum_r<CODE, NT>(bw, d0, d1, mn, x, d, s, acc, NT);
                }
                urange<NT>([&](auto t) SYCL_ESIMD_FUNCTION {
                    es::slm_block_store<float, 16>((part * NT + t) * 64u, acc[t]);
                });
                es::barrier();
                // Match the generic kernel's ascending FP32 addition order.
                for (int t = part; t < M; t += Parts) {
                    auto sum = es::slm_block_load<float, 16>(t * 64u);
#pragma unroll
                    for (int p = 1; p < Parts; ++p)
                        sum += es::slm_block_load<float, 16>((p * NT + t) * 64u);
                    store_rows16(Y + static_cast<size_t>(t) * N, sum, n, N);
                }
            });
    });
}

template <int CODE>
void dispatch_dense_code(sycl::queue& q, const uint8_t* W, int N, int K, int M,
                         const Q81Blk* q_raw, const Q81Tile8* q_tile8,
                         float* Y, const IqTables& tbl, bool bmg) {
    if (M <= 8) {
        const int S = choose_verify_split(N, K);
        // Use the original path for partial output tiles, codebooks in
        // local memory and any split with more than one block per thread.
        constexpr bool q4 = CODE == C_SOA_IQ4_XS || CODE == C_SOA_Q4_K;
        constexpr bool q8 = CODE == C_SOA_Q8_0;
        constexpr bool iq3 = CODE == C_R4_IQ3S;
        if constexpr (q4 || q8 || iq3 || CODE == C_R4_IQ3XXS || CODE == C_R4_IQ2_16) {
            if (bmg && M <= 4 && N % 16 == 0 && S * 256 == K && (M > 1 || q_tile8 == nullptr)) {
                auto launch = [&]<int Parts>() {
                    if (M == 1) return launch_bmg_dense<CODE, 1, Parts>(q, W, N, M, q_raw, q_tile8, Y);
                    if (M == 2) return launch_bmg_dense<CODE, 2, Parts>(q, W, N, M, q_raw, q_tile8, Y);
                    return launch_bmg_dense<CODE, 4, Parts>(q, W, N, M, q_raw, q_tile8, Y);
                };
                if (S == 12) return launch.template operator()<12>();
                if constexpr (q8) {
                    if (S == 3) return launch.template operator()<3>();
                }
                if constexpr (q4 || iq3) {
                    if (S == 6) return launch.template operator()<6>();
                }
                if constexpr (q4 || q8 || iq3) {
                    if (S == 16) return launch.template operator()<16>();
                }
            }
        }
        if (M == 1) {
            if (S > 1) launch_esimd_dense_v2<CODE, 1, true>(q, W, N, K, M, q_raw, q_tile8, Y, tbl, S);
            else       launch_esimd_dense_v2<CODE, 1, false>(q, W, N, K, M, q_raw, q_tile8, Y, tbl, 1);
        } else if (M == 2) {
            if (S > 1) launch_esimd_dense_v2<CODE, 2, true>(q, W, N, K, M, q_raw, q_tile8, Y, tbl, S);
            else       launch_esimd_dense_v2<CODE, 2, false>(q, W, N, K, M, q_raw, q_tile8, Y, tbl, 1);
        } else if (M <= 4) {
            if (S > 1) launch_esimd_dense_v2<CODE, 4, true>(q, W, N, K, M, q_raw, q_tile8, Y, tbl, S);
            else       launch_esimd_dense_v2<CODE, 4, false>(q, W, N, K, M, q_raw, q_tile8, Y, tbl, 1);
        } else {
            if (S > 1) launch_esimd_dense_v2<CODE, 8, true>(q, W, N, K, M, q_raw, q_tile8, Y, tbl, S);
            else       launch_esimd_dense_v2<CODE, 8, false>(q, W, N, K, M, q_raw, q_tile8, Y, tbl, 1);
        }
    } else if (M <= 16) {
        launch_esimd_dense_v2<CODE, 16, false>(q, W, N, K, M, q_raw, q_tile8, Y, tbl, 1);
    } else {
        launch_esimd_dense_v2<CODE, 32, false>(q, W, N, K, M, q_raw, q_tile8, Y, tbl, 1);
    }
}

}  // namespace

void iq_quant_x(sycl::queue& q, const float* X, int M, int K,
                Q81Blk* q_raw, Q81Tile8* q_tile8, Q81Tile8Split*) {
    if (q_tile8 != nullptr) {
        iq_quant_qt8_esimd<false>(q, X, M, K, q_tile8);
    } else if (q_raw != nullptr) {
        iq_quant_qraw_esimd<false>(q, X, M, K, q_raw);
    }
}

void iq_relu2_quant_x(sycl::queue& q, const float* H, int M, int K,
                      Q81Blk* q_raw, Q81Tile8* q_tile8, Q81Tile8Split*) {
    if (q_tile8 != nullptr) {
        iq_quant_qt8_esimd<true>(q, H, M, K, q_tile8);
    } else if (q_raw != nullptr) {
        iq_quant_qraw_esimd<true>(q, H, M, K, q_raw);
    }
}

void iq_quant_moe_tiles(sycl::queue& q, const float* X, const int32_t* gather_rows,
                        const Tile* tiles_d, int ntiles, int NT, int K,
                        bool do_relu2, Q81Tile8* qt8_out) {
    if (do_relu2) {
        if (gather_rows) iq_quant_moe_tiles_impl<true, true>(q, X, gather_rows, tiles_d, ntiles, NT, K, qt8_out);
        else             iq_quant_moe_tiles_impl<true, false>(q, X, nullptr, tiles_d, ntiles, NT, K, qt8_out);
    } else {
        if (gather_rows) iq_quant_moe_tiles_impl<false, true>(q, X, gather_rows, tiles_d, ntiles, NT, K, qt8_out);
        else             iq_quant_moe_tiles_impl<false, false>(q, X, nullptr, tiles_d, ntiles, NT, K, qt8_out);
    }
}

#define NCSY_DISPATCH_IQ_CODE(CODE_VAR, FN) \
    switch (CODE_VAR) { \
        case C_R4_IQ3S:     FN(C_R4_IQ3S);     return true; \
        case C_R4_IQ3XXS:   FN(C_R4_IQ3XXS);   return true; \
        case C_R4_IQ2_32:   FN(C_R4_IQ2_32);   return true; \
        case C_R4_IQ2_16:   FN(C_R4_IQ2_16);   return true; \
        case C_R4_IQ1_16:   FN(C_R4_IQ1_16);   return true; \
        case C_R4_IQ1_32:   FN(C_R4_IQ1_32);   return true; \
        case C_SOA_IQ1_S:   FN(C_SOA_IQ1_S);   return true; \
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
                    const Q81Blk* q_raw, const Q81Tile8* q_tile8, const Q81Tile8Split*,
                    float* Y, const IqTables& tbl, bool bmg) {
    if (N <= 0 || (K & 255) != 0 || M <= 0) return false;
#define DO_DENSE(C) dispatch_dense_code<C>(q, W, N, K, M, q_raw, q_tile8, Y, tbl, bmg)
    NCSY_DISPATCH_IQ_CODE(code, DO_DENSE)
#undef DO_DENSE
}

bool f32_esimd_dense(sycl::queue& q, const float* W, int N, int K, int M,
                     const float* X, float* Y) {
    if (N <= 0 || (K & 63) != 0 || M <= 0) return false;
    if (M <= 8) {
        const int nk64 = K >> 6;
        const int S = (nk64 >= 8 && N <= 1024) ? 4 : 1;
        if (M == 1) {
            if (S > 1) launch_esimd_raw_decode<false, 1, true>(q, W, N, K, M, X, Y, S);
            else       launch_esimd_raw_decode<false, 1, false>(q, W, N, K, M, X, Y, 1);
        } else if (M <= 4) {
            if (S > 1) launch_esimd_raw_decode<false, 4, true>(q, W, N, K, M, X, Y, S);
            else       launch_esimd_raw_decode<false, 4, false>(q, W, N, K, M, X, Y, 1);
        } else {
            if (S > 1) launch_esimd_raw_decode<false, 8, true>(q, W, N, K, M, X, Y, S);
            else       launch_esimd_raw_decode<false, 8, false>(q, W, N, K, M, X, Y, 1);
        }
    } else {
#ifdef NCSY_DG2
        // Let Engine::mm use its full-precision F32 GEMV path on DG2.
        return false;
#else
        launch_esimd_raw_xmx_prefill<false>(q, W, N, K, M, X, Y);
#endif
    }
    return true;
}

bool bf16_esimd_dense(sycl::queue& q, const uint16_t* W, int N, int K, int M,
                      const float* X, float* Y, bool native_bmg) {
    if (native_bmg && M == 1) {
        if (K == 3072 && (N == 128 || N == 256 || N == 512 || N == 768)) {
            compact_bf_decode<4, 1>(q, W, N, X, Y);
            return true;
        }
        if (K == 768 && (N == 3072)) {
            compact_bf_decode<1, 4>(q, W, N, X, Y);
            return true;
        }
    }
    if (N <= 0 || (K & 63) != 0 || M <= 0) return false;
    if (M <= 8) {
        const int nk64 = K >> 6;
        const int S = (nk64 >= 8 && N <= 1024) ? 4 : 1;
        if (M == 1) {
            if (S > 1) launch_esimd_raw_decode<true, 1, true>(q, W, N, K, M, X, Y, S);
            else       launch_esimd_raw_decode<true, 1, false>(q, W, N, K, M, X, Y, 1);
        } else if (M <= 4) {
            if (S > 1) launch_esimd_raw_decode<true, 4, true>(q, W, N, K, M, X, Y, S);
            else       launch_esimd_raw_decode<true, 4, false>(q, W, N, K, M, X, Y, 1);
        } else {
            if (S > 1) launch_esimd_raw_decode<true, 8, true>(q, W, N, K, M, X, Y, S);
            else       launch_esimd_raw_decode<true, 8, false>(q, W, N, K, M, X, Y, 1);
        }
    } else {
        launch_esimd_raw_xmx_prefill<true>(q, W, N, K, M, X, Y);
    }
    return true;
}

// Leave the K partitions unchanged. The smaller group shares the
// dictionary across fewer tiles and reduces the per-group SLM footprint.
template <int C>
constexpr int moe_rows(int n) {
    return C == C_SOA_IQ3_S || C == C_SOA_IQ3_XXS || C == C_SOA_IQ2_S ? n / 2 : n;
}

bool iq_esimd_moe_multi(sycl::queue& q, int code, const MultiItem* items_d, int nitems, int N, int K,
                        const Q81Blk* q_raw, bool shared_x, const IqTables& tbl) {
    if (nitems <= 0 || (N & 15) != 0 || (K & 255) != 0) return false;
    const int nsb = K >> 8;
    if (nsb >= 8) {
#define DO_MULTI_W2(C) launch_esimd_moe_multi_v2<C, moe_rows<C>(2), 16, true>(q, items_d, nitems, N, K, q_raw, shared_x, tbl)
        NCSY_DISPATCH_IQ_CODE(code, DO_MULTI_W2)
#undef DO_MULTI_W2
    } else {
#define DO_MULTI_W1(C) launch_esimd_moe_multi_v2<C, moe_rows<C>(16), 1, false>(q, items_d, nitems, N, K, q_raw, shared_x, tbl)
        NCSY_DISPATCH_IQ_CODE(code, DO_MULTI_W1)
#undef DO_MULTI_W1
    }
}

bool iq_esimd_moe_batch(sycl::queue& q, int code, const BatchMultiItem* bitems_d, int max_items,
                        const int32_t* d_nitems, int N, int K, const float* x_base,
                        const Q81Blk* q_raw, const IqTables& tbl) {
    if (max_items <= 0 || (N & 15) != 0 || (K & 255) != 0) return false;
    const int nsb = K >> 8;
    if (nsb >= 8) {
#define DO_BATCH_W2(C) launch_esimd_moe_batch_v2<C, moe_rows<C>(2), 16, true>(q, bitems_d, max_items, d_nitems, N, K, x_base, q_raw, tbl)
        NCSY_DISPATCH_IQ_CODE(code, DO_BATCH_W2)
#undef DO_BATCH_W2
    } else {
#define DO_BATCH_W1(C) launch_esimd_moe_batch_v2<C, moe_rows<C>(16), 1, false>(q, bitems_d, max_items, d_nitems, N, K, x_base, q_raw, tbl)
        NCSY_DISPATCH_IQ_CODE(code, DO_BATCH_W1)
#undef DO_BATCH_W1
    }
}

bool iq_esimd_moe_grouped_bucket(sycl::queue& q, int code, const Tile* tiles_d, int ntiles, int NT,
                                 int N, int K, const Q81Tile8* qt8, float* Y, const int32_t* ymap,
                                 bool zero_skip, const IqTables& tbl) {
    if (ntiles <= 0 || (N & 15) != 0 || (K & 255) != 0) return false;
    if (NT <= 8) {
        if (zero_skip) {
#define DO_GRP_8Z(C) launch_esimd_moe_grouped_v2<C, 8, true>(q, tiles_d, ntiles, N, K, qt8, Y, ymap, tbl)
            NCSY_DISPATCH_IQ_CODE(code, DO_GRP_8Z)
#undef DO_GRP_8Z
        } else {
#define DO_GRP_8(C) launch_esimd_moe_grouped_v2<C, 8, false>(q, tiles_d, ntiles, N, K, qt8, Y, ymap, tbl)
            NCSY_DISPATCH_IQ_CODE(code, DO_GRP_8)
#undef DO_GRP_8
        }
    } else if (NT <= 16) {
        if (zero_skip) {
#define DO_GRP_16Z(C) launch_esimd_moe_grouped_v2<C, 16, true>(q, tiles_d, ntiles, N, K, qt8, Y, ymap, tbl)
            NCSY_DISPATCH_IQ_CODE(code, DO_GRP_16Z)
#undef DO_GRP_16Z
        } else {
#define DO_GRP_16(C) launch_esimd_moe_grouped_v2<C, 16, false>(q, tiles_d, ntiles, N, K, qt8, Y, ymap, tbl)
            NCSY_DISPATCH_IQ_CODE(code, DO_GRP_16)
#undef DO_GRP_16
        }
    } else {
        if (zero_skip) {
#define DO_GRP_32Z(C) launch_esimd_moe_grouped_v2<C, 32, true>(q, tiles_d, ntiles, N, K, qt8, Y, ymap, tbl)
            NCSY_DISPATCH_IQ_CODE(code, DO_GRP_32Z)
#undef DO_GRP_32Z
        } else {
#define DO_GRP_32(C) launch_esimd_moe_grouped_v2<C, 32, false>(q, tiles_d, ntiles, N, K, qt8, Y, ymap, tbl)
            NCSY_DISPATCH_IQ_CODE(code, DO_GRP_32)
#undef DO_GRP_32
        }
    }
}

bool iq_esimd_moe_grouped(sycl::queue&, int, const Tile*, int, int, int,
                          const Q81Blk*, float*, const int32_t*, const IqTables&) {
    return false;
}

void gdp_scan_esimd(sycl::queue& q, float* S, const float* qn, const float* kn, const float* co,
                    const float* beta, const float* decay, float* out, int T) {
    if (T <= 0) return;
    if (T >= 16) {
        gdp_scan_esimd_prefill(q, S, qn, kn, co, beta, decay, out, T);
    } else {
        gdp_scan_esimd_short(q, S, nullptr, qn, kn, co, beta, decay, out, T);
    }
}

void gdp_scan_hist_esimd(sycl::queue& q, float* S, float* S_hist, const float* qn, const float* kn, const float* co,
                         const float* beta, const float* decay, float* out, int T) {
    if (T <= 0) return;
    gdp_scan_esimd_short(q, S, S_hist, qn, kn, co, beta, decay, out, T);
}

}  // namespace ncsy
