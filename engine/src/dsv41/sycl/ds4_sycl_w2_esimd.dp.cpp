// engine/src/dsv41/sycl/ds4_sycl_w2_esimd.dp.cpp
// Cleanroom Wave-2 Intel Xe2 Battlemage (bmg-g31 / bmg-g21) ESIMD XMX DPAS kernels (GRF128, 0 B spills)
// directly on raw GGUF weight bytes: IQ4_NL (RawPlanes bit-slicing, 0 LUT loads), MXFP4 (bit-sliced FP4 + DSpark MoE),
// Q8_0, Q4_K, Q5_K, BF16, plus 1-pass ESIMD Q8_0 activation quantizer.
// Zero ggml / zero llama.cpp / zero MMQ / zero MITNC-1.0.

#include "ds4_sycl_w2_esimd.hpp"
#include "ds4_sycl_rt.hpp"

#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#if __has_include(<sycl/ext/intel/experimental/grf_size_properties.hpp>)
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#define DS4_W2_GRF_PROP 1
#else
#define DS4_W2_GRF_PROP 0
#endif

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <utility>

namespace strata::ds4::sycl_w2 {
namespace {

namespace es = sycl::ext::intel::esimd;
namespace sx = sycl::ext::oneapi::experimental;

#define W2_FN inline __attribute__((always_inline)) SYCL_ESIMD_FUNCTION
#define W2_LAMBDA SYCL_ESIMD_FUNCTION

constexpr int kTypeQ8_0 = 8;
constexpr int kTypeQ4_K = 12;
constexpr int kTypeQ5_K = 13;
constexpr int kTypeIQ4_NL = 20;
constexpr int kTypeMXFP4 = 39;

constexpr float kBias = 12582912.0f;
constexpr int kBiasBits = 0x4B400000;

bool w2_esimd_enabled(int dev) {
    static const bool env_on = [] {
        const char* v = std::getenv("DS4_SYCL_NO_W2_ESIMD");
        return v == nullptr || v[0] == '0';
    }();
    return env_on && sycl_rt::device_info(dev).is_xe2_plus;
}

template <class F, int... I>
W2_FN void urange_(F&& f, std::integer_sequence<int, I...>) {
    (f(std::integral_constant<int, I>{}), ...);
}
template <int N, class F>
W2_FN void urange(F&& f) {
    urange_(f, std::make_integer_sequence<int, N>{});
}

template <class T, int N, int Al = 4>
W2_FN es::simd<T, N> ld_cached(const uint8_t* p) {
    constexpr sx::properties h{
        es::cache_hint_L1<es::cache_hint::cached>,
        es::cache_hint_L2<es::cache_hint::cached>,
        es::alignment<Al>};
    return es::block_load<T, N>(reinterpret_cast<const T*>(p), h);
}

template <class T, int N, int Al = 4>
W2_FN es::simd<T, N> ld_past(const uint8_t* p) {
    constexpr sx::properties h{
        es::cache_hint_L1<es::cache_hint::uncached>,
        es::cache_hint_L2<es::cache_hint::cached>,
        es::alignment<Al>};
    return es::block_load<T, N>(reinterpret_cast<const T*>(p), h);
}

template <class T, int N, int Al = 4>
W2_FN void st_vec(uint8_t* p, es::simd<T, N> v) {
    constexpr sx::properties h{es::alignment<Al>};
    es::block_store<T, N>(reinterpret_cast<T*>(p), v, h);
}

W2_FN void store_rows16(float* y, es::simd<float, 16> v, int r0, int N) {
    if (r0 + 16 <= N) {
        st_vec<float, 16, 4>(reinterpret_cast<uint8_t*>(y + r0), v);
    } else {
        urange<16>([&](auto i) W2_LAMBDA {
            if (r0 + i < N) y[r0 + i] = v[i];
        });
    }
}

template <int N>
W2_FN es::simd<float, N> mul_add(es::simd<float, N> a, es::simd<float, N> b, es::simd<float, N> c) {
    return es::simd<float, N>(__builtin_elementwise_fma(a.data(), b.data(), c.data()));
}

template <int N>
W2_FN es::simd<float, N> fp16_to_f32(es::simd<uint16_t, N> d16) {
    es::simd<uint32_t, N> h = d16;
    es::simd<uint32_t, N> m = h & 0x7FFFu;
    es::simd<uint32_t, N> sub = m | 0x3F000000u;
    es::simd<float, N> fs = es::simd<float, N>(sub.template bit_cast_view<float>()) - 0.5f;
    es::simd<uint32_t, N> bits = (m << 13) + 0x38000000u;
    bits.merge(es::simd<uint32_t, N>(fs.template bit_cast_view<uint32_t>()), m < 0x400u);
    bits = bits | ((h & 0x8000u) << 16);
    return es::simd<float, N>(bits.template bit_cast_view<float>());
}

W2_FN es::simd<float, 16> e8m0_half_v16(es::simd<uint32_t, 16> e) {
    es::simd<uint32_t, 16> bits = (e - 1u) << 23;
    es::simd<uint32_t, 16> sub = es::simd<uint32_t, 16>(0x00200000u) << e;
    bits.merge(sub, e < 2u);
    return es::simd<float, 16>(bits.template bit_cast_view<float>());
}

W2_FN es::simd<float, 16> swiglu_clamped_v16(es::simd<float, 16> g, es::simd<float, 16> u, float lim) {
    if (lim > 0.0f) {
        g = es::min<float>(g, es::simd<float, 16>(lim));
        u = es::min<float>(es::max<float>(u, es::simd<float, 16>(-lim)), es::simd<float, 16>(lim));
    }
    return (g / (1.0f + es::exp(-g))) * u;
}

template <int R, bool WUnsigned>
W2_FN es::simd<int, 16 * R> dpas_i8_bias(es::simd<uint32_t, 128> w, es::simd<int8_t, 32 * R> a) {
    using T = es::xmx::dpas_argument_type;
    if constexpr (WUnsigned) {
        return es::xmx::dpas<8, R, int, int, uint32_t, int8_t, T::u8, T::s8>(es::simd<int, 16 * R>(kBiasBits), w, a);
    } else {
        return es::xmx::dpas<8, R, int, int, uint32_t, int8_t, T::s8, T::s8>(es::simd<int, 16 * R>(kBiasBits), w, a);
    }
}

using Row = es::simd<uint32_t, 16>;

// Wave-2 RawPlanes: 4-bit codebook -> int8 via 4x4 bit-plane transpose & boolean mux (0 LUT loads!).
// Codebook entries are passed via Codes::at(c) (Strata's own cleanroom int8 tables).
struct Iq4NlCodes {
    static constexpr int8_t at(int i) {
        constexpr int8_t k[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
        return k[i];
    }
};

struct MxFp4Codes {
    static constexpr int8_t at(int i) {
        constexpr int8_t k[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};
        return k[i];
    }
};

template <class Codes>
struct RawPlanes {
    W2_FN static Row mux(Row m, Row a, Row b) { return (m & a) | (~m & b); }
    W2_FN static Row mux(uint32_t m, Row a, Row b) { return (a & m) | (b & ~m); }
    W2_FN static void transpose(Row& a, Row& b, Row& c, Row& d) {
        Row a1 = mux(0x33333333u, a, c << 2), c1 = mux(0x33333333u, a >> 2, c);
        Row b1 = mux(0x33333333u, b, d << 2), d1 = mux(0x33333333u, b >> 2, d);
        a = mux(0x55555555u, a1, b1 << 1); b = mux(0x55555555u, a1 >> 1, b1);
        c = mux(0x55555555u, c1, d1 << 1); d = mux(0x55555555u, c1 >> 1, d1);
    }
    // Maps 16 rows x 4 dwords (16 bytes of packed low/high nibbles -> 32 weights per row,
    // low nibbles = weights 0..15, high nibbles = weights 16..31) into DPAS operand [8 dwords][16 rows]!
    W2_FN static es::simd<uint32_t, 128> lookup_split(Row x0, Row x1, Row x2, Row x3) {
        transpose(x0, x1, x2, x3);
        auto bit = [&](auto k) W2_LAMBDA {
            auto leaf = [&](auto c) W2_LAMBDA {
                return Row(((static_cast<unsigned>(static_cast<uint8_t>(Codes::at(c))) >> k) & 1u) ? 0xFFFFFFFFu : 0u);
            };
            auto two   = [&](auto c) W2_LAMBDA { return mux(x0, leaf(std::integral_constant<int, c + 1>{}), leaf(std::integral_constant<int, c>{})); };
            auto four  = [&](auto c) W2_LAMBDA { return mux(x1, two(std::integral_constant<int, c + 2>{}), two(std::integral_constant<int, c>{})); };
            auto eight = [&](auto c) W2_LAMBDA { return mux(x2, four(std::integral_constant<int, c + 4>{}), four(std::integral_constant<int, c>{})); };
            return mux(x3, eight(std::integral_constant<int, 8>{}), eight(std::integral_constant<int, 0>{}));
        };
        Row l0 = bit(std::integral_constant<int, 0>{}), l1 = bit(std::integral_constant<int, 1>{});
        Row l2 = bit(std::integral_constant<int, 2>{}), l3 = bit(std::integral_constant<int, 3>{});
        Row h0 = bit(std::integral_constant<int, 4>{}), h1 = bit(std::integral_constant<int, 5>{});
        Row h2 = bit(std::integral_constant<int, 6>{}), h3 = bit(std::integral_constant<int, 7>{});
        transpose(l0, l1, l2, l3);
        transpose(h0, h1, h2, h3);
        es::simd<uint32_t, 128> w;
        auto out = [&](auto i, Row lo, Row hi) W2_LAMBDA {
            w.template select<16, 1>(16 * i)      = mux(0x0F0F0F0Fu, lo, hi << 4);
            w.template select<16, 1>(64 + 16 * i) = mux(0x0F0F0F0Fu, lo >> 4, hi);
        };
        out(std::integral_constant<int, 0>{}, l0, h0);
        out(std::integral_constant<int, 1>{}, l1, h1);
        out(std::integral_constant<int, 2>{}, l2, h2);
        out(std::integral_constant<int, 3>{}, l3, h3);
        return w;
    }
};

// Load 4 unaligned dwords (16 bytes) starting at byte address `p` safely (never reads past the 4B dword containing p[15]!).
W2_FN es::simd<uint32_t, 4> ld_u32x4_unaligned(const uint8_t* p) {
    const uintptr_t addr = reinterpret_cast<uintptr_t>(p);
    const uint32_t mis = static_cast<uint32_t>(addr & 3u);
    const uint8_t* base = reinterpret_cast<const uint8_t*>(addr & ~uintptr_t(3u));
    es::simd<uint32_t, 4> lo = ld_past<uint32_t, 4, 4>(base);
    if (mis == 0u) return lo;
    const uint32_t tail = *reinterpret_cast<const uint32_t*>(base + 16);
    es::simd<uint32_t, 4> hi;
    hi[0] = lo[1]; hi[1] = lo[2]; hi[2] = lo[3]; hi[3] = tail;
    const uint32_t sh = mis * 8u;
    return (lo >> sh) | (hi << (32u - sh));
}

// Load 8 unaligned dwords (32 bytes) safely (never reads past the 4B dword containing p[31]!).
W2_FN es::simd<uint32_t, 8> ld_u32x8_unaligned(const uint8_t* p) {
    const uintptr_t addr = reinterpret_cast<uintptr_t>(p);
    const uint32_t mis = static_cast<uint32_t>(addr & 3u);
    const uint8_t* base = reinterpret_cast<const uint8_t*>(addr & ~uintptr_t(3u));
    es::simd<uint32_t, 8> lo = ld_past<uint32_t, 8, 4>(base);
    if (mis == 0u) return lo;
    const uint32_t tail = *reinterpret_cast<const uint32_t*>(base + 32);
    es::simd<uint32_t, 8> hi;
    hi.template select<7, 1>(0) = lo.template select<7, 1>(1);
    hi[7] = tail;
    const uint32_t sh = mis * 8u;
    return (lo >> sh) | (hi << (32u - sh));
}

W2_FN uint16_t ld_u16_unaligned(const uint8_t* p) {
    return static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8);
}

// =============================================================================
// 1. Single-Pass ESIMD GRF128 Q8_0 Quantizer
// =============================================================================
class KW2Q8Quant;

void launch_q8_quant_esimd(sycl::queue& q, const float* x, size_t ldx, int rows, int k,
                           int8_t* xq, float* xd) {
    const int nb = k >> 5;
    const size_t total = static_cast<size_t>(rows) * static_cast<size_t>(nb);
    constexpr int WG = 32;
    const size_t gs = ((total + WG - 1u) / WG) * WG;
#if DS4_W2_GRF_PROP
    sx::properties props{sycl::ext::intel::experimental::grf_size<128>};
#endif
    q.submit([&](sycl::handler& h) {
        h.parallel_for<KW2Q8Quant>(
            sycl::nd_range<1>(gs, WG),
#if DS4_W2_GRF_PROP
            props,
#endif
            [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                const size_t idx = it.get_global_id(0);
                if (idx >= total) return;
                const int r = static_cast<int>(idx / static_cast<size_t>(nb));
                const int kb = static_cast<int>(idx % static_cast<size_t>(nb));
                es::simd<float, 32> v = ld_cached<float, 32, 4>(
                    reinterpret_cast<const uint8_t*>(x + static_cast<size_t>(r) * ldx + static_cast<size_t>(kb) * 32u));
                const float amax = es::hmax<float>(es::abs(v));
                const float d = amax / 127.0f;
                es::simd<int, 32> qi(0);
                if (amax > 0.0f) {
                    qi = es::rnde<float>(es::simd<float, 32>(v / d));
                    qi = es::max<int>(es::min<int>(qi, 127), -127);
                }
                es::simd<int8_t, 32> qb = qi;
                st_vec<uint32_t, 8, 4>(reinterpret_cast<uint8_t*>(xq + idx * 32u),
                                       es::simd<uint32_t, 8>(qb.template bit_cast_view<uint32_t>()));
                xd[idx] = d;
            });
    });
}

// =============================================================================
// 2. Unified Raw Quantized 16-Row XMX DPAS Core (IQ4_NL, MXFP4, Q8_0, Q4_K, Q5_K)
//    Directly reads raw GGUF weight rows -> zero repacking, zero LUT loads, 0 B spills!
// =============================================================================
template <int TYPE, int R>
W2_FN es::simd<float, 16 * R> gemv16_raw_type(const uint8_t* w, size_t ld, int N, int K, int r0,
                                              const es::simd<uint64_t, R> xq_ptrs,
                                              const es::simd<uint64_t, R> xd_ptrs,
                                              int part, int parts) {
    es::simd<float, 16 * R> acc(0.0f);
    if constexpr (TYPE == kTypeIQ4_NL || TYPE == kTypeMXFP4 || TYPE == kTypeQ8_0) {
        constexpr int kBlkB = (TYPE == kTypeQ8_0) ? 34 : ((TYPE == kTypeIQ4_NL) ? 18 : 17);
        const int nb = K >> 5;
        const int b0 = (nb * part) / parts;
        const int b1 = (nb * (part + 1)) / parts;
        for (int kb = b0; kb < b1; ++kb) {
            es::simd<int8_t, 32 * R> a;
            es::simd<float, R> da;
            urange<R>([&](auto c) W2_LAMBDA {
                const uint8_t* xqp = reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(static_cast<uint64_t>(xq_ptrs[c]))) + static_cast<size_t>(kb) * 32u;
                const float* xdp = reinterpret_cast<const float*>(static_cast<uintptr_t>(static_cast<uint64_t>(xd_ptrs[c]))) + kb;
                es::simd<uint32_t, 8> qw = ld_cached<uint32_t, 8, 4>(xqp);
                a.template select<32, 1>(32 * c) = qw.template bit_cast_view<int8_t>();
                da[c] = *xdp;
            });

            es::simd<uint32_t, 128> bw;
            es::simd<float, 16> dw;
            if constexpr (TYPE == kTypeQ8_0) {
                es::simd<uint16_t, 16> d16;
                urange<16>([&](auto i) W2_LAMBDA {
                    const int row = (r0 + i < N) ? (r0 + i) : (N - 1);
                    const uint8_t* bp = w + static_cast<size_t>(row) * ld + static_cast<size_t>(kb) * kBlkB;
                    d16[i] = ld_u16_unaligned(bp);
                    es::simd<uint32_t, 8> qw = ld_u32x8_unaligned(bp + 2);
                    bw.template select<8, 16>(i) = qw;
                });
                dw = fp16_to_f32<16>(d16);
            } else if constexpr (TYPE == kTypeIQ4_NL) {
                es::simd<uint16_t, 16> d16;
                Row x0, x1, x2, x3;
                urange<16>([&](auto i) W2_LAMBDA {
                    const int row = (r0 + i < N) ? (r0 + i) : (N - 1);
                    const uint8_t* bp = w + static_cast<size_t>(row) * ld + static_cast<size_t>(kb) * kBlkB;
                    d16[i] = ld_u16_unaligned(bp);
                    es::simd<uint32_t, 4> qs = ld_u32x4_unaligned(bp + 2);
                    x0[i] = qs[0]; x1[i] = qs[1]; x2[i] = qs[2]; x3[i] = qs[3];
                });
                dw = fp16_to_f32<16>(d16);
                bw = RawPlanes<Iq4NlCodes>::lookup_split(x0, x1, x2, x3);
            } else { // kTypeMXFP4
                es::simd<uint32_t, 16> e8;
                Row x0, x1, x2, x3;
                urange<16>([&](auto i) W2_LAMBDA {
                    const int row = (r0 + i < N) ? (r0 + i) : (N - 1);
                    const uint8_t* bp = w + static_cast<size_t>(row) * ld + static_cast<size_t>(kb) * kBlkB;
                    e8[i] = static_cast<uint32_t>(bp[0]);
                    es::simd<uint32_t, 4> qs = ld_u32x4_unaligned(bp + 1);
                    x0[i] = qs[0]; x1[i] = qs[1]; x2[i] = qs[2]; x3[i] = qs[3];
                });
                dw = e8m0_half_v16(e8);
                bw = RawPlanes<MxFp4Codes>::lookup_split(x0, x1, x2, x3);
            }

            es::simd<int, 16 * R> dots = dpas_i8_bias<R, false>(bw, a);
            es::simd<float, 16 * R> df = dots.template bit_cast_view<float>();
            es::simd<float, 16> nb_w = dw * (-kBias);
            urange<R>([&](auto c) W2_LAMBDA {
                acc.template select<16, 1>(16 * c) += mul_add<16>(df.template select<16, 1>(16 * c), dw, nb_w) * static_cast<float>(da[c]);
            });
        }
    } else if constexpr (TYPE == kTypeQ4_K || TYPE == kTypeQ5_K) {
        constexpr bool kIsQ5 = (TYPE == kTypeQ5_K);
        constexpr int kSbBytes = kIsQ5 ? 176 : 144;
        const int nsb = K >> 8;
        const int sb0 = (nsb * part) / parts;
        const int sb1 = (nsb * (part + 1)) / parts;
        for (int sb = sb0; sb < sb1; ++sb) {
            // Load headers (d, dmin, 12B scales) once per 256-weight superblock across 16 rows
            es::simd<uint16_t, 16> hd, hdm;
            es::simd<uint32_t, 48> scw; // 3 dwords (12 bytes) x 16 rows
            urange<16>([&](auto i) W2_LAMBDA {
                const int row = (r0 + i < N) ? (r0 + i) : (N - 1);
                const uint8_t* bp = w + static_cast<size_t>(row) * ld + static_cast<size_t>(sb) * kSbBytes;
                es::simd<uint32_t, 4> hdr4 = ld_u32x4_unaligned(bp);
                hd[i]  = static_cast<uint16_t>(hdr4[0] & 0xFFFFu);
                hdm[i] = static_cast<uint16_t>(hdr4[0] >> 16);
                scw[i]      = hdr4[1];
                scw[16 + i] = hdr4[2];
                scw[32 + i] = hdr4[3];
            });
            es::simd<float, 16> fd  = fp16_to_f32<16>(hd);
            es::simd<float, 16> fdm = fp16_to_f32<16>(hdm);

            for (int ib = 0; ib < 8; ++ib) {
                const int kb = sb * 8 + ib;
                // Decode sc & mn for sub-block ib across all 16 rows in vector registers
                es::simd<uint32_t, 16> sc_i, mn_i;
                if (ib < 4) {
                    const uint32_t sh = static_cast<uint32_t>(ib * 8);
                    sc_i = (scw.template select<16, 1>(0)  >> sh) & 63u;
                    mn_i = (scw.template select<16, 1>(16) >> sh) & 63u;
                } else {
                    const uint32_t sh = static_cast<uint32_t>((ib - 4) * 8);
                    const Row b2 = (scw.template select<16, 1>(32) >> sh) & 0xFFu;
                    const Row b0 = (scw.template select<16, 1>(0)  >> sh) & 0xFFu;
                    const Row b1 = (scw.template select<16, 1>(16) >> sh) & 0xFFu;
                    sc_i = (b2 & 0x0Fu) | ((b0 >> 6) << 4);
                    mn_i = (b2 >> 4)    | ((b1 >> 6) << 4);
                }
                es::simd<float, 16> dw = fd  * es::simd<float, 16>(sc_i);
                es::simd<float, 16> mn = fdm * es::simd<float, 16>(mn_i);

                es::simd<int8_t, 32 * R> a;
                es::simd<float, R> da, sa;
                urange<R>([&](auto c) W2_LAMBDA {
                    const uint8_t* xqp = reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(static_cast<uint64_t>(xq_ptrs[c]))) + static_cast<size_t>(kb) * 32u;
                    const float* xdp = reinterpret_cast<const float*>(static_cast<uintptr_t>(static_cast<uint64_t>(xd_ptrs[c]))) + kb;
                    es::simd<uint32_t, 8> qw = ld_cached<uint32_t, 8, 4>(xqp);
                    es::simd<int8_t, 32> qb = qw.template bit_cast_view<int8_t>();
                    a.template select<32, 1>(32 * c) = qb;
                    const float dc = *xdp;
                    da[c] = dc;
                    const int s_i = es::reduce<int>(es::simd<int, 32>(qb), std::plus<>());
                    sa[c] = dc * static_cast<float>(s_i);
                });

                es::simd<uint32_t, 128> bw;
                const uint32_t qs_off = (kIsQ5 ? 48u : 16u) + static_cast<uint32_t>(32 * (ib >> 1));
                const uint32_t nib_sh = static_cast<uint32_t>((ib & 1) * 4);
                urange<16>([&](auto i) W2_LAMBDA {
                    const int row = (r0 + i < N) ? (r0 + i) : (N - 1);
                    const uint8_t* bp = w + static_cast<size_t>(row) * ld + static_cast<size_t>(sb) * kSbBytes;
                    es::simd<uint32_t, 8> qraw = ld_u32x8_unaligned(bp + qs_off);
                    es::simd<uint32_t, 8> u4 = (qraw >> nib_sh) & 0x0F0F0F0Fu;
                    if constexpr (kIsQ5) {
                        es::simd<uint32_t, 8> qh = ld_u32x8_unaligned(bp + 16);
                        es::simd<uint32_t, 8> hi = ((qh >> static_cast<uint32_t>(ib)) & 0x01010101u) << 4;
                        u4 = u4 | hi;
                    }
                    bw.template select<8, 16>(i) = u4;
                });

                es::simd<int, 16 * R> dots = dpas_i8_bias<R, true>(bw, a);
                es::simd<float, 16 * R> df = dots.template bit_cast_view<float>();
                es::simd<float, 16> nb_w = dw * (-kBias);
                urange<R>([&](auto c) W2_LAMBDA {
                    acc.template select<16, 1>(16 * c) += mul_add<16>(df.template select<16, 1>(16 * c), dw, nb_w) * static_cast<float>(da[c]) - mn * static_cast<float>(sa[c]);
                });
            }
        }
    }
    return acc;
}

template <int TYPE, int R, int S> class KW2QuantMv;
template <int R, int S> class KW2MxMoeGu;
template <int R, int S> class KW2MxMoeDn;
template <int R, int S> class KW2Bf16Mv;

template <int TYPE, int R, int S>
void launch_quant_mv_t(sycl::queue& q, const uint8_t* w, size_t ld,
                       const int8_t* xq, const float* xd,
                       float* y, size_t ycs, const float* bias, float alpha,
                       int N, int K, int ncol) {
    const size_t nt = static_cast<size_t>((N + 15) / 16);
    const size_t nb32 = static_cast<size_t>(K >> 5);
    const size_t wg = static_cast<size_t>(S);
#if DS4_W2_GRF_PROP
    sx::properties props{sycl::ext::intel::experimental::grf_size<128>};
#endif
    q.submit([&](sycl::handler& cg) {
        cg.parallel_for<KW2QuantMv<TYPE, R, S>>(
            sycl::nd_range<1>(nt * wg, wg),
#if DS4_W2_GRF_PROP
            props,
#endif
            [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                const int r0 = static_cast<int>(it.get_group(0)) * 16;
                const int part = (S > 1) ? static_cast<int>(it.get_local_id(0)) : 0;
                es::simd<uint64_t, R> xqp, xdp;
                urange<R>([&](auto c) W2_LAMBDA {
                    const int ci = (static_cast<int>(c) < ncol) ? static_cast<int>(c) : (ncol - 1);
                    xqp[c] = reinterpret_cast<uintptr_t>(xq + static_cast<size_t>(ci) * static_cast<size_t>(K));
                    xdp[c] = reinterpret_cast<uintptr_t>(xd + static_cast<size_t>(ci) * nb32);
                });
                es::simd<float, 16 * R> acc = gemv16_raw_type<TYPE, R>(w, ld, N, K, r0, xqp, xdp, part, S);
                if constexpr (S > 1) {
                    es::slm_init<S * 16 * R * 4>();
                    constexpr sx::properties sh{es::alignment<64>};
                    urange<R>([&](auto c) W2_LAMBDA {
                        es::slm_block_store<float, 16>(static_cast<uint32_t>((part * R + c) * 64),
                                                       acc.template select<16, 1>(16 * c), sh);
                    });
                    es::barrier();
                    if (part != 0) return;
                    for (int p = 1; p < S; ++p) {
                        urange<R>([&](auto c) W2_LAMBDA {
                            acc.template select<16, 1>(16 * c) +=
                                es::slm_block_load<float, 16>(static_cast<uint32_t>((p * R + c) * 64), sh);
                        });
                    }
                }
                es::simd<float, 16> bv(0.0f);
                if (bias != nullptr) {
                    if (r0 + 16 <= N) {
                        bv = ld_cached<float, 16, 4>(reinterpret_cast<const uint8_t*>(bias + r0));
                    } else {
                        urange<16>([&](auto i) W2_LAMBDA { if (r0 + i < N) bv[i] = bias[r0 + i]; });
                    }
                }
                urange<R>([&](auto c) W2_LAMBDA {
                    if (static_cast<int>(c) < ncol) {
                        es::simd<float, 16> out = acc.template select<16, 1>(16 * c) * alpha + bv;
                        store_rows16(y + static_cast<size_t>(c) * ycs, out, r0, N);
                    }
                });
            });
    });
}

template <int TYPE>
void dispatch_quant_mv(sycl::queue& q, const uint8_t* w, size_t ld,
                       const int8_t* xq, const float* xd,
                       float* y, size_t ycs, const float* bias, float alpha,
                       int N, int K, int ncol) {
    const int nt = (N + 15) / 16;
    const int min_blks = (TYPE == kTypeQ4_K || TYPE == kTypeQ5_K) ? (K >> 8) : (K >> 5);
    const bool use_split4 = (nt < 512) && (min_blks >= 8);
    const size_t nb32 = static_cast<size_t>(K >> 5);
    for (int c0 = 0; c0 < ncol; ) {
        const int rem = ncol - c0;
        const int8_t* xqc = xq + static_cast<size_t>(c0) * static_cast<size_t>(K);
        const float* xdc  = xd + static_cast<size_t>(c0) * nb32;
        float* yc         = y  + static_cast<size_t>(c0) * ycs;
        if (rem == 1) {
            if (use_split4) launch_quant_mv_t<TYPE, 1, 4>(q, w, ld, xqc, xdc, yc, ycs, bias, alpha, N, K, 1);
            else            launch_quant_mv_t<TYPE, 1, 1>(q, w, ld, xqc, xdc, yc, ycs, bias, alpha, N, K, 1);
            c0 += 1;
        } else if (rem <= 4) {
            if (use_split4) launch_quant_mv_t<TYPE, 4, 4>(q, w, ld, xqc, xdc, yc, ycs, bias, alpha, N, K, rem);
            else            launch_quant_mv_t<TYPE, 4, 1>(q, w, ld, xqc, xdc, yc, ycs, bias, alpha, N, K, rem);
            c0 += rem;
        } else {
            const int take = (rem >= 8) ? 8 : rem;
            if (use_split4) launch_quant_mv_t<TYPE, 8, 4>(q, w, ld, xqc, xdc, yc, ycs, bias, alpha, N, K, take);
            else            launch_quant_mv_t<TYPE, 8, 1>(q, w, ld, xqc, xdc, yc, ycs, bias, alpha, N, K, take);
            c0 += take;
        }
    }
}

// =============================================================================
// 3. MXFP4 MoE Gate+Up & Down ESIMD XMX DPAS (DSpark-3 Drafter Accelerator!)
// =============================================================================
template <int R, int S>
void launch_mxfp4_moe_gu_t(sycl::queue& q,
                           const unsigned long long* plan_ptr,
                           const unsigned long long* grp_ptr,
                           const int* grp_start, const int* grp_ent, const int* n_groups,
                           size_t tr0, size_t tr1,
                           int groups, int n_embd, int n_ff, float limit,
                           const int8_t* xq, const float* xd, float* h) {
    const size_t nt = static_cast<size_t>((n_ff + 15) / 16);
    const size_t ld = static_cast<size_t>(n_embd >> 5) * 17u;
    const size_t nb32 = static_cast<size_t>(n_embd >> 5);
    const size_t wg = static_cast<size_t>(S);
#if DS4_W2_GRF_PROP
    sx::properties props{sycl::ext::intel::experimental::grf_size<128>};
#endif
    q.submit([&](sycl::handler& cg) {
        cg.parallel_for<KW2MxMoeGu<R, S>>(
            sycl::nd_range<2>({static_cast<size_t>(groups), nt * wg}, {1u, wg}),
#if DS4_W2_GRF_PROP
            props,
#endif
            [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
                const int grp = static_cast<int>(it.get_group(0));
                const int r0 = static_cast<int>(it.get_group(1)) * 16;
                const int part = (S > 1) ? static_cast<int>(it.get_local_id(1)) : 0;
                const uint8_t* blob = nullptr;
                int m0 = 0, m1 = 0;
                if (grp_ptr == nullptr) {
                    const unsigned long long p = plan_ptr[grp];
                    if (p == 0ull) return;
                    blob = reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(p));
                    m0 = grp; m1 = grp + 1;
                } else {
                    if (grp >= *n_groups) return;
                    blob = reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(grp_ptr[grp]));
                    m0 = grp_start[grp]; m1 = grp_start[grp + 1];
                }
                const uint8_t* gw = blob + tr0;
                const uint8_t* uw = blob + tr1;
                if constexpr (S > 1) es::slm_init<S * 2 * 16 * R * 4>();
                for (int mm = m0; mm < m1; mm += R) {
                    const int ne = (m1 - mm < R) ? (m1 - mm) : R;
                    int es_idx[R];
                    es::simd<uint64_t, R> xqp, xdp;
                    urange<R>([&](auto c) W2_LAMBDA {
                        const int k = (static_cast<int>(c) < ne) ? (mm + static_cast<int>(c)) : mm;
                        const int e = (grp_ptr != nullptr) ? grp_ent[k] : k;
                        const int xi = (grp_ptr != nullptr) ? (e >> 3) : 0;
                        es_idx[c] = e;
                        xqp[c] = reinterpret_cast<uintptr_t>(xq + static_cast<size_t>(xi) * static_cast<size_t>(n_embd));
                        xdp[c] = reinterpret_cast<uintptr_t>(xd + static_cast<size_t>(xi) * nb32);
                    });
                    es::simd<float, 16 * R> ag = gemv16_raw_type<kTypeMXFP4, R>(gw, ld, n_ff, n_embd, r0, xqp, xdp, part, S);
                    es::simd<float, 16 * R> au = gemv16_raw_type<kTypeMXFP4, R>(uw, ld, n_ff, n_embd, r0, xqp, xdp, part, S);
                    if constexpr (S > 1) {
                        constexpr sx::properties sh{es::alignment<64>};
                        urange<R>([&](auto c) W2_LAMBDA {
                            es::slm_block_store<float, 16>(static_cast<uint32_t>((part * 2 * R + c) * 64), ag.template select<16, 1>(16 * c), sh);
                            es::slm_block_store<float, 16>(static_cast<uint32_t>((part * 2 * R + R + c) * 64), au.template select<16, 1>(16 * c), sh);
                        });
                        es::barrier();
                        if (part == 0) {
                            for (int p = 1; p < S; ++p) {
                                urange<R>([&](auto c) W2_LAMBDA {
                                    ag.template select<16, 1>(16 * c) += es::slm_block_load<float, 16>(static_cast<uint32_t>((p * 2 * R + c) * 64), sh);
                                    au.template select<16, 1>(16 * c) += es::slm_block_load<float, 16>(static_cast<uint32_t>((p * 2 * R + R + c) * 64), sh);
                                });
                            }
                            urange<R>([&](auto c) W2_LAMBDA {
                                if (static_cast<int>(c) < ne) {
                                    es::simd<float, 16> out = swiglu_clamped_v16(ag.template select<16, 1>(16 * c), au.template select<16, 1>(16 * c), limit);
                                    store_rows16(h + static_cast<size_t>(es_idx[c]) * static_cast<size_t>(n_ff), out, r0, n_ff);
                                }
                            });
                        }
                        if (mm + R < m1) es::barrier();
                    } else {
                        urange<R>([&](auto c) W2_LAMBDA {
                            if (static_cast<int>(c) < ne) {
                                es::simd<float, 16> out = swiglu_clamped_v16(ag.template select<16, 1>(16 * c), au.template select<16, 1>(16 * c), limit);
                                store_rows16(h + static_cast<size_t>(es_idx[c]) * static_cast<size_t>(n_ff), out, r0, n_ff);
                            }
                        });
                    }
                }
            });
    });
}

template <int R, int S>
void launch_mxfp4_moe_dn_t(sycl::queue& q,
                           const unsigned long long* plan_ptr,
                           const unsigned long long* grp_ptr,
                           const int* grp_start, const int* grp_ent, const int* n_groups,
                           size_t tr2,
                           int groups, int n_embd, int n_ff,
                           const int8_t* hq, const float* hd, float* part_out) {
    const size_t nt = static_cast<size_t>((n_embd + 15) / 16);
    const size_t ld = static_cast<size_t>(n_ff >> 5) * 17u;
    const size_t nb32 = static_cast<size_t>(n_ff >> 5);
    const size_t wg = static_cast<size_t>(S);
#if DS4_W2_GRF_PROP
    sx::properties props{sycl::ext::intel::experimental::grf_size<128>};
#endif
    q.submit([&](sycl::handler& cg) {
        cg.parallel_for<KW2MxMoeDn<R, S>>(
            sycl::nd_range<2>({static_cast<size_t>(groups), nt * wg}, {1u, wg}),
#if DS4_W2_GRF_PROP
            props,
#endif
            [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
                const int grp = static_cast<int>(it.get_group(0));
                const int r0 = static_cast<int>(it.get_group(1)) * 16;
                const int part = (S > 1) ? static_cast<int>(it.get_local_id(1)) : 0;
                const uint8_t* blob = nullptr;
                int m0 = 0, m1 = 0;
                if (grp_ptr == nullptr) {
                    const unsigned long long p = plan_ptr[grp];
                    if (p == 0ull) return;
                    blob = reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(p));
                    m0 = grp; m1 = grp + 1;
                } else {
                    if (grp >= *n_groups) return;
                    blob = reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(grp_ptr[grp]));
                    m0 = grp_start[grp]; m1 = grp_start[grp + 1];
                }
                const uint8_t* dw = blob + tr2;
                if constexpr (S > 1) es::slm_init<S * 16 * R * 4>();
                for (int mm = m0; mm < m1; mm += R) {
                    const int ne = (m1 - mm < R) ? (m1 - mm) : R;
                    int es_idx[R];
                    es::simd<uint64_t, R> hqp, hdp;
                    urange<R>([&](auto c) W2_LAMBDA {
                        const int k = (static_cast<int>(c) < ne) ? (mm + static_cast<int>(c)) : mm;
                        const int e = (grp_ptr != nullptr) ? grp_ent[k] : k;
                        es_idx[c] = e;
                        hqp[c] = reinterpret_cast<uintptr_t>(hq + static_cast<size_t>(e) * static_cast<size_t>(n_ff));
                        hdp[c] = reinterpret_cast<uintptr_t>(hd + static_cast<size_t>(e) * nb32);
                    });
                    es::simd<float, 16 * R> ad = gemv16_raw_type<kTypeMXFP4, R>(dw, ld, n_embd, n_ff, r0, hqp, hdp, part, S);
                    if constexpr (S > 1) {
                        constexpr sx::properties sh{es::alignment<64>};
                        urange<R>([&](auto c) W2_LAMBDA {
                            es::slm_block_store<float, 16>(static_cast<uint32_t>((part * R + c) * 64), ad.template select<16, 1>(16 * c), sh);
                        });
                        es::barrier();
                        if (part == 0) {
                            for (int p = 1; p < S; ++p) {
                                urange<R>([&](auto c) W2_LAMBDA {
                                    ad.template select<16, 1>(16 * c) += es::slm_block_load<float, 16>(static_cast<uint32_t>((p * R + c) * 64), sh);
                                });
                            }
                            urange<R>([&](auto c) W2_LAMBDA {
                                if (static_cast<int>(c) < ne) {
                                    store_rows16(part_out + static_cast<size_t>(es_idx[c]) * static_cast<size_t>(n_embd),
                                                 ad.template select<16, 1>(16 * c), r0, n_embd);
                                }
                            });
                        }
                        if (mm + R < m1) es::barrier();
                    } else {
                        urange<R>([&](auto c) W2_LAMBDA {
                            if (static_cast<int>(c) < ne) {
                                store_rows16(part_out + static_cast<size_t>(es_idx[c]) * static_cast<size_t>(n_embd),
                                             ad.template select<16, 1>(16 * c), r0, n_embd);
                            }
                        });
                    }
                }
            });
    });
}

// =============================================================================
// 4. Fast 64-wide Vector-FMA ESIMD BF16 GEMV/Verify (DSpark-3 + 1.25.gguf BF16)
// =============================================================================
W2_FN float hsum64(es::simd<float, 64> v) {
    es::simd<float, 32> s32 = v.template select<32, 1>(0) + v.template select<32, 1>(32);
    es::simd<float, 16> s16 = s32.template select<16, 1>(0) + s32.template select<16, 1>(16);
    es::simd<float, 8>  s8  = s16.template select<8, 1>(0)  + s16.template select<8, 1>(8);
    es::simd<float, 4>  s4  = s8.template select<4, 1>(0)   + s8.template select<4, 1>(4);
    es::simd<float, 2>  s2  = s4.template select<2, 1>(0)   + s4.template select<2, 1>(2);
    return static_cast<float>(s2[0]) + static_cast<float>(s2[1]);
}

template <int R, int S>
void launch_bf16_mv_t(sycl::queue& q, const uint16_t* w, size_t ld_elems,
                      const float* x, size_t xcs,
                      float* y, size_t ycs, const float* bias, float alpha,
                      int N, int K, int ncol) {
    const int rows = (S > 1) ? std::max(1, std::min(N, 32 / S)) : std::min(N, 16);
    const int wg = rows * S;
    const size_t nwg = static_cast<size_t>((N + rows - 1) / rows);
#if DS4_W2_GRF_PROP
    sx::properties props{sycl::ext::intel::experimental::grf_size<128>};
#endif
    q.submit([&](sycl::handler& cg) {
        cg.parallel_for<KW2Bf16Mv<R, S>>(
            sycl::nd_range<1>(nwg * static_cast<size_t>(wg), static_cast<size_t>(wg)),
#if DS4_W2_GRF_PROP
            props,
#endif
            [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                if constexpr (S > 1) es::slm_init<32 * R * 4>();
                const int gid = static_cast<int>(it.get_group(0));
                const int lid = static_cast<int>(it.get_local_id(0));
                const int row_in_wg = (S > 1) ? (lid / S) : lid;
                const int part = (S > 1) ? (lid % S) : 0;
                const int row = gid * rows + row_in_wg;
                const bool valid = (row < N);

                es::simd<float, 64> vacc[R];
                urange<R>([&](auto c) W2_LAMBDA { vacc[c] = 0.0f; });

                if (valid) {
                    const int nk64 = K >> 6;
                    const int b0 = (S > 1) ? ((nk64 * part) / S) : 0;
                    const int b1 = (S > 1) ? ((nk64 * (part + 1)) / S) : nk64;
                    const uint16_t* wr = w + static_cast<size_t>(row) * ld_elems;
                    for (int kb = b0; kb < b1; ++kb) {
                        const int k0 = kb * 64;
                        es::simd<uint16_t, 64> wb = ld_past<uint16_t, 64, 4>(reinterpret_cast<const uint8_t*>(wr + k0));
                        es::simd<uint32_t, 64> wu = wb;
                        wu = wu << 16;
                        es::simd<float, 64> wf = wu.template bit_cast_view<float>();
                        urange<R>([&](auto c) W2_LAMBDA {
                            if (static_cast<int>(c) < ncol) {
                                es::simd<float, 64> xf = ld_cached<float, 64, 4>(
                                    reinterpret_cast<const uint8_t*>(x + static_cast<size_t>(c) * xcs + k0));
                                vacc[c] = mul_add<64>(wf, xf, vacc[c]);
                            }
                        });
                    }
                }

                es::simd<float, R> res(0.0f);
                if (valid) {
                    urange<R>([&](auto c) W2_LAMBDA {
                        if (static_cast<int>(c) < ncol) res[c] = hsum64(vacc[c]);
                    });
                }

                if constexpr (S > 1) {
                    const uint32_t base = static_cast<uint32_t>(row_in_wg * S * R) * 4u;
                    if constexpr (R == 1) {
                        es::slm_scalar_store<float>(base + static_cast<uint32_t>(part) * 4u, static_cast<float>(res[0]));
                    } else {
                        es::slm_block_store<float, R>(base + static_cast<uint32_t>(part * R) * 4u, res);
                    }
                    es::barrier();
                    if (part != 0 || !valid) return;
                    for (int p = 1; p < S; ++p) {
                        if constexpr (R == 1) {
                            res[0] = static_cast<float>(res[0]) + es::slm_scalar_load<float>(base + static_cast<uint32_t>(p) * 4u);
                        } else {
                            res += es::slm_block_load<float, R>(base + static_cast<uint32_t>(p * R) * 4u);
                        }
                    }
                }
                if (valid) {
                    const float bv = bias ? bias[row] : 0.0f;
                    urange<R>([&](auto c) W2_LAMBDA {
                        if (static_cast<int>(c) < ncol) {
                            y[static_cast<size_t>(c) * ycs + row] = alpha * static_cast<float>(res[c]) + bv;
                        }
                    });
                }
            });
    });
}

}  // namespace

bool w2_q8_quant_esimd(sycl::queue& q, int dev, const float* x, size_t ldx, int rows, int k,
                       int8_t* xq, float* xd) {
    if (!w2_esimd_enabled(dev) || !x || !xq || !xd || rows < 2 || k <= 0 || (k & 31) != 0) return false;
    launch_q8_quant_esimd(q, x, ldx, rows, k, xq, xd);
    return true;
}

bool w2_quant_mv_esimd(sycl::queue& q, int dev, int type,
                       const uint8_t* w, size_t ld,
                       const int8_t* xq, const float* xd,
                       float* y, size_t ycs, const float* bias, float alpha,
                       int N, int K, int ncol) {
    // At ncol == 1 (M=1 decode), batched coalesced SG32 kernels saturate GDDR6 BW in 1 launch;
    // at ncol >= 2 (DSpark verify / multi-token), Xe2 XMX DPAS amortizes weight decode across R=4..8 tokens!
    if (!w2_esimd_enabled(dev) || !w || !xq || !xd || !y || N <= 0 || K <= 0 || ncol < 2) return false;
    if (type == kTypeIQ4_NL || type == kTypeMXFP4 || type == kTypeQ8_0) {
        if ((K & 31) != 0) return false;
        if (type == kTypeIQ4_NL) { dispatch_quant_mv<kTypeIQ4_NL>(q, w, ld, xq, xd, y, ycs, bias, alpha, N, K, ncol); return true; }
        if (type == kTypeMXFP4)  { dispatch_quant_mv<kTypeMXFP4>(q, w, ld, xq, xd, y, ycs, bias, alpha, N, K, ncol); return true; }
        dispatch_quant_mv<kTypeQ8_0>(q, w, ld, xq, xd, y, ycs, bias, alpha, N, K, ncol);
        return true;
    }
    if (type == kTypeQ4_K || type == kTypeQ5_K) {
        if ((K & 255) != 0) return false;
        if (type == kTypeQ4_K) dispatch_quant_mv<kTypeQ4_K>(q, w, ld, xq, xd, y, ycs, bias, alpha, N, K, ncol);
        else                   dispatch_quant_mv<kTypeQ5_K>(q, w, ld, xq, xd, y, ycs, bias, alpha, N, K, ncol);
        return true;
    }
    return false;
}

bool w2_mxfp4_moe_gu_esimd(sycl::queue& q, int dev,
                           const unsigned long long* plan_ptr,
                           const unsigned long long* grp_ptr,
                           const int* grp_start, const int* grp_ent, const int* n_groups,
                           size_t tr0, size_t tr1,
                           int groups, int ne_max, int n_embd, int n_ff, float limit,
                           const int8_t* xq, const float* xd, float* h) {
    if (!w2_esimd_enabled(dev) || groups <= 0 || n_ff <= 0 || n_embd <= 0 || (n_embd & 31) != 0) return false;
    const bool use_split4 = (groups * ((n_ff + 15) / 16) < 512) && ((n_embd >> 5) >= 8);
    if (ne_max <= 1) {
        if (use_split4) launch_mxfp4_moe_gu_t<1, 4>(q, plan_ptr, grp_ptr, grp_start, grp_ent, n_groups, tr0, tr1, groups, n_embd, n_ff, limit, xq, xd, h);
        else            launch_mxfp4_moe_gu_t<1, 1>(q, plan_ptr, grp_ptr, grp_start, grp_ent, n_groups, tr0, tr1, groups, n_embd, n_ff, limit, xq, xd, h);
    } else if (ne_max <= 4) {
        if (use_split4) launch_mxfp4_moe_gu_t<4, 4>(q, plan_ptr, grp_ptr, grp_start, grp_ent, n_groups, tr0, tr1, groups, n_embd, n_ff, limit, xq, xd, h);
        else            launch_mxfp4_moe_gu_t<4, 1>(q, plan_ptr, grp_ptr, grp_start, grp_ent, n_groups, tr0, tr1, groups, n_embd, n_ff, limit, xq, xd, h);
    } else {
        if (use_split4) launch_mxfp4_moe_gu_t<8, 4>(q, plan_ptr, grp_ptr, grp_start, grp_ent, n_groups, tr0, tr1, groups, n_embd, n_ff, limit, xq, xd, h);
        else            launch_mxfp4_moe_gu_t<8, 1>(q, plan_ptr, grp_ptr, grp_start, grp_ent, n_groups, tr0, tr1, groups, n_embd, n_ff, limit, xq, xd, h);
    }
    return true;
}

bool w2_mxfp4_moe_dn_esimd(sycl::queue& q, int dev,
                           const unsigned long long* plan_ptr,
                           const unsigned long long* grp_ptr,
                           const int* grp_start, const int* grp_ent, const int* n_groups,
                           size_t tr2,
                           int groups, int ne_max, int n_embd, int n_ff,
                           const int8_t* hq, const float* hd, float* part) {
    if (!w2_esimd_enabled(dev) || groups <= 0 || n_embd <= 0 || n_ff <= 0 || (n_ff & 31) != 0) return false;
    const bool use_split4 = (groups * ((n_embd + 15) / 16) < 512) && ((n_ff >> 5) >= 8);
    if (ne_max <= 1) {
        if (use_split4) launch_mxfp4_moe_dn_t<1, 4>(q, plan_ptr, grp_ptr, grp_start, grp_ent, n_groups, tr2, groups, n_embd, n_ff, hq, hd, part);
        else            launch_mxfp4_moe_dn_t<1, 1>(q, plan_ptr, grp_ptr, grp_start, grp_ent, n_groups, tr2, groups, n_embd, n_ff, hq, hd, part);
    } else if (ne_max <= 4) {
        if (use_split4) launch_mxfp4_moe_dn_t<4, 4>(q, plan_ptr, grp_ptr, grp_start, grp_ent, n_groups, tr2, groups, n_embd, n_ff, hq, hd, part);
        else            launch_mxfp4_moe_dn_t<4, 1>(q, plan_ptr, grp_ptr, grp_start, grp_ent, n_groups, tr2, groups, n_embd, n_ff, hq, hd, part);
    } else {
        if (use_split4) launch_mxfp4_moe_dn_t<8, 4>(q, plan_ptr, grp_ptr, grp_start, grp_ent, n_groups, tr2, groups, n_embd, n_ff, hq, hd, part);
        else            launch_mxfp4_moe_dn_t<8, 1>(q, plan_ptr, grp_ptr, grp_start, grp_ent, n_groups, tr2, groups, n_embd, n_ff, hq, hd, part);
    }
    return true;
}

bool w2_bf16_mv_esimd(sycl::queue& q, int dev,
                      const uint16_t* w, size_t ld_elems,
                      const float* x, size_t xcs,
                      float* y, size_t ycs, const float* bias, float alpha,
                      int N, int K, int ncol) {
    // Keep ncol == 1 on batched multi-job launch_bf16_mv; use 64-wide ESIMD FMA for ncol >= 2 (verify / DSpark).
    if (!w2_esimd_enabled(dev) || !w || !x || !y || N <= 0 || K <= 0 || (K & 63) != 0 || ncol < 2) return false;
    if ((reinterpret_cast<uintptr_t>(w) & 3u) != 0u || (ld_elems & 1u) != 0u) return false;
    const bool use_split4 = (N <= 2048) && ((K >> 6) >= 8);
    for (int c0 = 0; c0 < ncol; ) {
        const int rem = ncol - c0;
        const float* xc = x + static_cast<size_t>(c0) * xcs;
        float* yc       = y + static_cast<size_t>(c0) * ycs;
        if (rem == 1) {
            if (use_split4) launch_bf16_mv_t<1, 4>(q, w, ld_elems, xc, xcs, yc, ycs, bias, alpha, N, K, 1);
            else            launch_bf16_mv_t<1, 1>(q, w, ld_elems, xc, xcs, yc, ycs, bias, alpha, N, K, 1);
            c0 += 1;
        } else if (rem <= 4) {
            if (use_split4) launch_bf16_mv_t<4, 4>(q, w, ld_elems, xc, xcs, yc, ycs, bias, alpha, N, K, rem);
            else            launch_bf16_mv_t<4, 1>(q, w, ld_elems, xc, xcs, yc, ycs, bias, alpha, N, K, rem);
            c0 += rem;
        } else {
            const int take = (rem >= 8) ? 8 : rem;
            if (use_split4) launch_bf16_mv_t<8, 4>(q, w, ld_elems, xc, xcs, yc, ycs, bias, alpha, N, K, take);
            else            launch_bf16_mv_t<8, 1>(q, w, ld_elems, xc, xcs, yc, ycs, bias, alpha, N, K, take);
            c0 += take;
        }
    }
    return true;
}

}  // namespace strata::ds4::sycl_w2
