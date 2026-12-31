// SPDX-License-Identifier: MIT
// sy_xe2_esimd.dp.cpp - Wave-2 / Wave-3 Intel Xe2 Battlemage (bmg-g31 / bmg-g21) GRF128 0-spill ESIMD XMX DPAS kernels
// for Hy4.1-Flash native GGUF formats: Q1_0(41), Q2_K(10), Q3_K(11), Q4_K(12), Q5_K(13), Q6_K(14), Q8_0(8),
// IQ2_XXS(16), IQ2_XS(17), IQ2_S(22), IQ3_XXS(18), IQ3_S(21), IQ4_NL(20), IQ4_XS(23), BF16(30).
//
// Engineering invariants:
//   * Every kernel targets GRF128 (grf_size<128>) and compiles with 0 B register spills on bmg-g31 and bmg-g21.
//   * Uses exact kBiasBits (0x4B400000 = 12582912.0f) DPAS accumulation trick + ternary FMA mul_add + subnormal-safe fp16_to_f32.
//   * Runtime-gated by dev_caps().is_xe2_plus so older Intel Arc (acm_g10 / spir64) cleanly uses sy_gguf_portable.h.
//   * 100% cleanroom Strata implementation.

#include "sy_xe2_esimd.hpp"
#include "sy_esimd_mla_q8.dp.hpp"
#include "sy_gguf_tables.hpp"

#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#if __has_include(<sycl/ext/intel/experimental/grf_size_properties.hpp>)
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#define HY4S_XE2_GRF_PROP 1
#else
#define HY4S_XE2_GRF_PROP 0
#endif

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <type_traits>
#include <utility>

namespace hy4s {
namespace xe2 {
namespace {

namespace es = sycl::ext::intel::esimd;
namespace sx = sycl::ext::oneapi::experimental;

#define HY4_XE2_FN inline __attribute__((always_inline)) SYCL_ESIMD_FUNCTION
#define HY4_XE2_LAMBDA SYCL_ESIMD_FUNCTION

enum class WP : int { u2 = 0, s2 = 1, u4 = 2, s8 = 3, u8 = 4 };
enum class Prefetch : int { None = 0, L2 = 1, L1 = 2 };

constexpr float kBias = 12582912.0f;
constexpr int kBiasBits = 0x4B400000;

constexpr int pad_to(int v, int m) { return (v + m - 1) / m * m; }

inline uint16_t h_rd16(const uint8_t* p) { uint16_t v; std::memcpy(&v, p, 2); return v; }
inline uint32_t h_rd32(const uint8_t* p) { uint32_t v; std::memcpy(&v, p, 4); return v; }
inline void h_wr32(uint8_t* p, uint32_t v) { std::memcpy(p, &v, 4); }

inline float h_fp16_val(unsigned h) {
    const int e = (h >> 10) & 31, m = h & 1023;
    const float v = e ? std::ldexp(1.0f + (float)m / 1024.0f, e - 15) : std::ldexp((float)m, -24);
    return (h >> 15) & 1 ? -v : v;
}
inline unsigned h_fp16_bits(float f) {
    const unsigned s = std::signbit(f) ? 0x8000u : 0u;
    if (f == 0.0f) return s;
    int e = 0;
    const float m = std::frexp(std::fabs(f), &e);
    return s | (e >= -13 ? (unsigned)((e + 14) << 10) + (unsigned)(m * 2048.0f) - 1024u : (unsigned)std::ldexp(m, e + 24));
}

inline void put_unit(uint8_t* tile, int r, const uint8_t* fp16, float times) {
    const float f = h_fp16_val(h_rd16(fp16)) * times;
    std::memcpy(tile + 4 * r, &f, 4);
}
inline void get_unit(const uint8_t* tile, int r, uint8_t* fp16, float times) {
    float f = 0.0f;
    std::memcpy(&f, tile + 4 * r, 4);
    const unsigned h = h_fp16_bits(f / times);
    fp16[0] = static_cast<uint8_t>(h);
    fp16[1] = static_cast<uint8_t>(h >> 8);
}

constexpr int sign_at(int j) { return j / 4 + 8 * (j % 4); }
inline uint32_t spread_bits(uint32_t v) {
    uint32_t x = 0;
    for (int j = 0; j < 32; ++j) x |= ((v >> j) & 1u) << sign_at(j);
    return x;
}
inline uint32_t gather_bits(uint32_t x) {
    uint32_t v = 0;
    for (int j = 0; j < 32; ++j) v |= ((x >> sign_at(j)) & 1u) << j;
    return v;
}
inline uint32_t with_even(uint32_t s7) {
    unsigned n = 0;
    for (int i = 0; i < 7; ++i) n ^= (s7 >> i) & 1u;
    return s7 | (n << 7);
}
inline void put4(uint8_t* sb, int r, int j, unsigned v) {
    sb[(j / 8) * 64 + r * 4 + (j % 8) / 2] |= static_cast<uint8_t>(v << ((j % 2) * 4));
}
inline unsigned get4(const uint8_t* sb, int r, int j) {
    return (sb[(j / 8) * 64 + r * 4 + (j % 8) / 2] >> ((j % 2) * 4)) & 15u;
}
inline void put_nib(uint8_t* rows, int r, int s, unsigned v) {
    rows[(s / 2) * 16 + r] |= static_cast<uint8_t>(v << ((s % 2) * 4));
}
inline unsigned get_nib(const uint8_t* rows, int r, int s) {
    return (rows[(s / 2) * 16 + r] >> ((s % 2) * 4)) & 15u;
}
constexpr int at8(int r, int j) { return (j / 4) * 64 + r * 4 + (j % 4); }

// -----------------------------------------------------------------------------
// ESIMD Low-Level Helpers (GRF128-safe, zero spills)
// -----------------------------------------------------------------------------
template <class F, int... I>
HY4_XE2_FN void urange_(F&& f, std::integer_sequence<int, I...>) {
    (f(std::integral_constant<int, I>{}), ...);
}
template <int N, class F>
HY4_XE2_FN void urange(F&& f) {
    urange_(f, std::make_integer_sequence<int, N>{});
}

template <class T, int N, int Al = 4>
HY4_XE2_FN es::simd<T, N> ld_stream(const uint8_t* p) {
    constexpr sx::properties h{
        es::cache_hint_L1<es::cache_hint::streaming>,
        es::cache_hint_L2<es::cache_hint::cached>,
        es::alignment<Al>};
    return es::block_load<T, N>(reinterpret_cast<const T*>(p), h);
}

template <class T, int N, int Al = 4>
HY4_XE2_FN es::simd<T, N> ld_cached(const uint8_t* p) {
    constexpr sx::properties h{
        es::cache_hint_L1<es::cache_hint::cached>,
        es::cache_hint_L2<es::cache_hint::cached>,
        es::alignment<Al>};
    return es::block_load<T, N>(reinterpret_cast<const T*>(p), h);
}

template <class T, int N, int Al = 4>
HY4_XE2_FN es::simd<T, N> ld_past(const uint8_t* p) {
    constexpr sx::properties h{
        es::cache_hint_L1<es::cache_hint::uncached>,
        es::cache_hint_L2<es::cache_hint::cached>,
        es::alignment<Al>};
    return es::block_load<T, N>(reinterpret_cast<const T*>(p), h);
}

template <int N, int VS>
HY4_XE2_FN es::simd<uint32_t, N * VS> ld_lookup(const uint8_t* table, es::simd<uint32_t, N> at) {
    constexpr sx::properties h{
        es::cache_hint_L1<es::cache_hint::cached>,
        es::cache_hint_L2<es::cache_hint::cached>,
        es::alignment<4>};
    if constexpr (VS == 1) return es::gather<uint32_t, N>(reinterpret_cast<const uint32_t*>(table), at, h);
    else return es::gather<uint32_t, N * VS, VS>(reinterpret_cast<const uint32_t*>(table), at, h);
}

template <class T, int N, int Al = 4>
HY4_XE2_FN void st(uint8_t* p, es::simd<T, N> v) {
    constexpr sx::properties h{es::alignment<Al>};
    es::block_store<T, N>(reinterpret_cast<T*>(p), v, h);
}

HY4_XE2_FN void st_byte(uint8_t* p, int v) { *p = static_cast<uint8_t>(v); }

template <Prefetch P, int DW>
HY4_XE2_FN void pf(const uint8_t* p) {
    if constexpr (P != Prefetch::None) {
        constexpr sx::properties h{
            es::cache_hint_L1<P == Prefetch::L1 ? es::cache_hint::cached : es::cache_hint::uncached>,
            es::cache_hint_L2<es::cache_hint::cached>,
            es::alignment<4>};
        es::prefetch<uint32_t, DW>(reinterpret_cast<const uint32_t*>(p), h);
    }
}

template <int DW, bool Once>
HY4_XE2_FN es::simd<uint32_t, DW> ld_run(const uint8_t* p) {
    es::simd<uint32_t, DW> r;
    auto part = [&](auto at, auto n) HY4_XE2_LAMBDA {
        if constexpr (Once) r.template select<n, 1>(at) = ld_stream<uint32_t, n, 64>(p + at * 4);
        else r.template select<n, 1>(at) = ld_cached<uint32_t, n, 64>(p + at * 4);
    };
    urange<DW / 64>([&](auto i) HY4_XE2_LAMBDA {
        part(std::integral_constant<int, 64 * i>{}, std::integral_constant<int, 64>{});
    });
    constexpr int a = (DW / 64) * 64;
    constexpr int b = a + ((DW - a) / 32) * 32;
    static_assert((DW - b) % 16 == 0);
    if constexpr (b > a) part(std::integral_constant<int, a>{}, std::integral_constant<int, 32>{});
    if constexpr (DW > b) part(std::integral_constant<int, b>{}, std::integral_constant<int, 16>{});
    return r;
}

template <Prefetch PF, int BYTES>
HY4_XE2_FN void pf_run(const uint8_t* p) {
    if constexpr (PF != Prefetch::None) {
        urange<(BYTES + 255) / 256>([&](auto i) HY4_XE2_LAMBDA { pf<PF, 64>(p + 256 * i); });
    }
}

template <WP P, int R, int NW>
HY4_XE2_FN es::simd<int, 16 * R> dpas(es::simd<int, 16 * R> acc, es::simd<uint32_t, NW> w, es::simd<int8_t, 32 * R> a) {
    using T = es::xmx::dpas_argument_type;
    constexpr T p = (P == WP::u2) ? T::u2
                  : (P == WP::s2) ? T::s2
                  : (P == WP::u4) ? T::u4
                  : (P == WP::u8) ? T::u8 : T::s8;
    return es::xmx::dpas<8, R, int, int, uint32_t, int8_t, p, T::s8>(acc, w, a);
}

template <int N>
HY4_XE2_FN es::simd<float, N> mul_add(es::simd<float, N> a, es::simd<float, N> b, es::simd<float, N> c) {
    return es::simd<float, N>(__builtin_elementwise_fma(a.data(), b.data(), c.data()));
}

template <int N>
HY4_XE2_FN int sum_of(es::simd<int, N> v) {
    return es::reduce<int>(v, std::plus<>());
}

// Subnormal-safe IEEE fp16 -> fp32 (ESIMD flushes fp16 subnormals by default).
template <int N>
HY4_XE2_FN es::simd<float, N> fp16_to_f32(es::simd<uint16_t, N> d16) {
    es::simd<uint32_t, N> h = d16;
    es::simd<uint32_t, N> m = h & 0x7FFFu;
    es::simd<uint32_t, N> sub = m | 0x3F000000u;
    es::simd<float, N> fs = es::simd<float, N>(sub.template bit_cast_view<float>()) - 0.5f;
    es::simd<uint32_t, N> bits = (m << 13) + 0x38000000u;
    bits.merge(es::simd<uint32_t, N>(fs.template bit_cast_view<uint32_t>()), m < 0x400u);
    bits = bits | ((h & 0x8000u) << 16);
    return es::simd<float, N>(bits.template bit_cast_view<float>());
}

HY4_XE2_FN es::simd<uint32_t, 8> ld_u32x8_unaligned(const uint8_t* p) {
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

HY4_XE2_FN uint16_t ld_u16_unaligned(const uint8_t* p) {
    return static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8);
}

template <int W>
HY4_XE2_FN void store_rows(float* y, es::simd<float, W> v, int r0, int N) {
    if (r0 + W <= N) {
        st<float, W>(reinterpret_cast<uint8_t*>(y + r0), v);
    } else {
        for (int i = 0; i < N - r0; ++i) {
            st<float, 1>(reinterpret_cast<uint8_t*>(y + r0 + i), es::simd<float, 1>(v.template select<1, 1>(i)));
        }
    }
}

// -----------------------------------------------------------------------------
// Format Descriptors (Q4_K, Q6_K, Q8_0, Q3_K, IQ2_XXS, IQ3_XXS)
// All tiles are 16 rows x TW weights, 64-byte aligned, lossless round-trip.
// -----------------------------------------------------------------------------
struct NoTable {
    static constexpr int TABLE = 0;
    static constexpr bool WITH_HEAD = false;
    static constexpr bool PACK_NEEDS_TABLE = false;
    struct Regs {};
    HY4_XE2_FN static Regs setup(const uint8_t*) { return {}; }
};

struct FmtQ4K : NoTable {
    static constexpr ActKind A = ActKind::Q8_K;
    static constexpr int BW = 256, BB = 144;
    static constexpr int TW = 256, HB = 256, SB = 256, TB = HB + (TW / 32) * SB;  // 2304 B
    static constexpr int U = 1, NG = 1, WD = 64, PR = 48;
    static constexpr bool MINS = true;

    static void fields(const uint8_t* p, unsigned* sc, unsigned* m) {
        for (int i = 0; i < 4; ++i) {
            sc[i] = p[i] & 63u;
            m[i] = p[4 + i] & 63u;
            sc[4 + i] = (p[8 + i] & 15u) | ((p[i] >> 6) << 4);
            m[4 + i] = (unsigned)(p[8 + i] >> 4) | ((unsigned)(p[4 + i] >> 6) << 4);
        }
    }
    static void pack(const uint8_t* b, uint8_t* tile, int r, int) {
        std::memcpy(tile + 2 * r, b, 2);
        std::memcpy(tile + 32 + 2 * r, b + 2, 2);
        unsigned sc[8], m[8];
        fields(b + 4, sc, m);
        uint8_t *A_ = tile + 64, *B_ = tile + 128, *C_ = tile + 192;
        for (int i = 0; i < 4; ++i) {
            A_[i * 16 + r] |= static_cast<uint8_t>(sc[i]);
            B_[i * 16 + r] |= static_cast<uint8_t>(sc[4 + i]);
            C_[r * 4 + i] |= static_cast<uint8_t>(m[i]);
            A_[r * 4 + i] |= static_cast<uint8_t>((m[4 + i] & 3u) << 6);
            B_[r * 4 + i] |= static_cast<uint8_t>(((m[4 + i] >> 2) & 3u) << 6);
            C_[r * 4 + i] |= static_cast<uint8_t>((m[4 + i] >> 4) << 6);
        }
        for (int j = 0; j < 256; ++j) {
            put4(tile + HB + (j / 32) * SB, r, j % 32, (b[16 + (j / 64) * 32 + (j % 32)] >> (((j / 32) % 2) * 4)) & 15u);
        }
    }
    static void unpack(const uint8_t* tile, uint8_t* b, int r, int) {
        std::memset(b, 0, 144);
        std::memcpy(b, tile + 2 * r, 2);
        std::memcpy(b + 2, tile + 32 + 2 * r, 2);
        const uint8_t *A_ = tile + 64, *B_ = tile + 128, *C_ = tile + 192;
        for (int i = 0; i < 4; ++i) {
            const unsigned s0 = A_[i * 16 + r] & 63u, s1 = B_[i * 16 + r] & 63u, m0 = C_[r * 4 + i] & 63u;
            const unsigned m1 = (unsigned)(A_[r * 4 + i] >> 6) | ((unsigned)(B_[r * 4 + i] >> 6) << 2) | ((unsigned)(C_[r * 4 + i] >> 6) << 4);
            b[4 + i] = static_cast<uint8_t>(s0 | ((s1 >> 4) << 6));
            b[8 + i] = static_cast<uint8_t>(m0 | ((m1 >> 4) << 6));
            b[12 + i] = static_cast<uint8_t>((s1 & 15u) | ((m1 & 15u) << 4));
        }
        for (int j = 0; j < 256; ++j) {
            b[16 + (j / 64) * 32 + (j % 32)] |= static_cast<uint8_t>(get4(tile + HB + (j / 32) * SB, r, j % 32) << (((j / 32) % 2) * 4));
        }
    }
    HY4_XE2_FN static es::simd<uint32_t, PR> prepare(es::simd<uint32_t, HB / 4> head) {
        es::simd<uint32_t, PR> p;
        p.template select<32, 1>(0) = es::simd<uint32_t, 32>(head.template select<32, 1>(16)) & 0x3F3F3F3Fu;
        es::simd<float, 16> d = fp16_to_f32<16>(head.template bit_cast_view<uint16_t>().template select<16, 1>(0));
        p.template select<16, 1>(32) = d.template bit_cast_view<uint32_t>();
        return p;
    }
    template <int I> HY4_XE2_FN static es::simd<float, 16> scale(es::simd<uint32_t, PR>& p) {
        es::simd<float, 16> s = es::simd<uint8_t, 16>(p.template bit_cast_view<uint8_t>().template select<16, 1>(16 * I));
        return s * es::simd<float, 16>(p.template bit_cast_view<float>().template select<16, 1>(32));
    }
    HY4_XE2_FN static void mins(es::simd<uint32_t, HB / 4> head, es::simd<float, 16>& dm, es::simd<uint32_t, 32>& m) {
        dm = fp16_to_f32<16>(head.template bit_cast_view<uint16_t>().template select<16, 1>(16));
        es::simd<uint32_t, 16> a = head.template select<16, 1>(16), b = head.template select<16, 1>(32), c = head.template select<16, 1>(48);
        m.template select<16, 1>(0) = c & 0x3F3F3F3Fu;
        m.template select<16, 1>(16) = ((a >> 6) & 0x03030303u) | ((b >> 4) & 0x0C0C0C0Cu) | ((c >> 2) & 0x30303030u);
    }
    HY4_XE2_FN static es::simd<uint32_t, WD> weights(es::simd<uint32_t, SB / 4> raw) { return raw; }
    template <int R, int G> HY4_XE2_FN static es::simd<int, 16 * R> dot(es::simd<uint32_t, WD>& w, es::simd<int8_t, 32 * R> a) {
        return dpas<WP::u4, R, WD>(es::simd<int, 16 * R>(kBiasBits), w, a);
    }
};

struct FmtQ6K : NoTable {
    static constexpr ActKind A = ActKind::Q8_K;
    static constexpr int BW = 256, BB = 210;
    static constexpr int TW = 256, HB = 320, SB = 384, TB = HB + (TW / 32) * SB;  // 3392 B
    static constexpr int U = 1, NG = 2, WD = 192, PR = 80;
    static constexpr bool MINS = false;

    static unsigned get(const uint8_t* b, int j) {
        const int h = j / 128, l = j % 32, q = (j % 128) / 32;
        return ((b[h * 64 + (q % 2) * 32 + l] >> ((q / 2) * 4)) & 15u) | (((b[128 + h * 32 + l] >> (2 * q)) & 3u) << 4);
    }
    static void pack(const uint8_t* b, uint8_t* tile, int r, int) {
        std::memcpy(tile + 2 * r, b + 208, 2);
        for (int i = 0; i < 16; ++i) tile[64 + i * 16 + r] = b[192 + i];
        for (int j = 0; j < 256; ++j) {
            uint8_t* t = tile + HB + (j / 32) * SB;
            const int l = j % 32, i = (l % 16) / 4, at = i * 64 + r * 4 + (l % 4);
            const unsigned u = get(b, j) ^ 32u;
            if (l < 16) t[at] |= static_cast<uint8_t>(u << 2);
            else {
                t[at] |= static_cast<uint8_t>(u >> 4);
                t[256 + (i / 2) * 64 + r * 4 + (l % 4)] |= static_cast<uint8_t>((u & 15u) << ((i % 2) * 4));
            }
        }
    }
    static void unpack(const uint8_t* tile, uint8_t* b, int r, int) {
        std::memset(b, 0, 210);
        std::memcpy(b + 208, tile + 2 * r, 2);
        for (int i = 0; i < 16; ++i) b[192 + i] = tile[64 + i * 16 + r];
        for (int j = 0; j < 256; ++j) {
            const uint8_t* t = tile + HB + (j / 32) * SB;
            const int l = j % 32, i = (l % 16) / 4, at = i * 64 + r * 4 + (l % 4);
            const unsigned u = (l < 16)
                ? static_cast<unsigned>(t[at] >> 2)
                : (((t[at] & 3u) << 4) | (static_cast<unsigned>(t[256 + (i / 2) * 64 + r * 4 + (l % 4)] >> ((i % 2) * 4)) & 15u));
            const unsigned n = u ^ 32u;
            const int h = j / 128, q = (j % 128) / 32;
            b[h * 64 + (q % 2) * 32 + l] |= static_cast<uint8_t>((n & 15u) << ((q / 2) * 4));
            b[128 + h * 32 + l] |= static_cast<uint8_t>((n >> 4) << (2 * q));
        }
    }
    HY4_XE2_FN static es::simd<uint32_t, PR> prepare(es::simd<uint32_t, HB / 4> head) {
        es::simd<uint32_t, PR> p;
        p.template select<64, 1>(0) = head.template select<64, 1>(16);
        es::simd<float, 16> d = fp16_to_f32<16>(head.template bit_cast_view<uint16_t>().template select<16, 1>(0)) * 0.25f;
        p.template select<16, 1>(64) = d.template bit_cast_view<uint32_t>();
        return p;
    }
    template <int I> HY4_XE2_FN static es::simd<float, 16> scale(es::simd<uint32_t, PR>& p) {
        es::simd<float, 16> s = es::simd<int8_t, 16>(p.template bit_cast_view<int8_t>().template select<16, 1>(16 * I));
        return s * es::simd<float, 16>(p.template bit_cast_view<float>().template select<16, 1>(64));
    }
    HY4_XE2_FN static es::simd<uint32_t, WD> weights(es::simd<uint32_t, SB / 4> raw) {
        es::simd<uint32_t, WD> w;
        es::simd<uint32_t, 64> x = raw.template select<64, 1>(0), lo;
        urange<2>([&](auto i) HY4_XE2_LAMBDA {
            es::simd<uint32_t, 16> y = raw.template select<16, 1>(64 + 16 * i);
            lo.template select<16, 1>(32 * i) = y << 2;
            lo.template select<16, 1>(32 * i + 16) = y >> 2;
        });
        w.template select<64, 1>(0) = x & 0xFCFCFCFCu;
        w.template select<64, 1>(64) = 0u;
        w.template select<64, 1>(128) = ((x << 6) & 0xC0C0C0C0u) | (lo & 0x3C3C3C3Cu);
        return w;
    }
    template <int R, int G> HY4_XE2_FN static es::simd<int, 16 * R> dot(es::simd<uint32_t, WD>& w, es::simd<int8_t, 32 * R> a) {
        return dpas<WP::s8, R, 128>(es::simd<int, 16 * R>(kBiasBits), w.template select<128, 1>(64 * G), a);
    }
};

// Q3_K(11): 256 weights = 32B hmask + 64B qs + 12B scales + 2B fp16 d = 110 B; w = d * (sc[j/16] - 32) * (lo2 - (hbit ? 0 : 4)).
// Packed 16x256 tile: HB=320 (fp16 d[16] + 16x int8 sc[16]), SB=256 (low nibble = w[0..15] in 4-bit 2's comp, high nibble = w[16..31]).
// Scaling by 16 in byte shifts -> exact signed int8 in [-64..+48], factor 1/16 absorbed into d in prepare(). Zero LUTs, 0 B spills!
struct FmtQ3K : NoTable {
    static constexpr ActKind A = ActKind::Q8_K;
    static constexpr int BW = 256, BB = 110;
    static constexpr int TW = 256, HB = 320, SB = 256, TB = HB + (TW / 32) * SB;  // 2368 B
    static constexpr int U = 1, NG = 2, WD = 192, PR = 80;
    static constexpr bool MINS = false;

    static void decode_scales(const uint8_t* sc12, int8_t* out16) {
        for (int i = 0; i < 4; ++i) {
            out16[i]      = static_cast<int8_t>(((sc12[i] & 0x0Fu) | ((sc12[8 + i] & 0x03u) << 4)) - 32);
            out16[4 + i]  = static_cast<int8_t>(((sc12[4 + i] & 0x0Fu) | (((sc12[8 + i] >> 2) & 0x03u) << 4)) - 32);
            out16[8 + i]  = static_cast<int8_t>((((sc12[i] >> 4) & 0x0Fu) | (((sc12[8 + i] >> 4) & 0x03u) << 4)) - 32);
            out16[12 + i] = static_cast<int8_t>((((sc12[4 + i] >> 4) & 0x0Fu) | (((sc12[8 + i] >> 6) & 0x03u) << 4)) - 32);
        }
    }
    static void encode_scales(const int8_t* in16, uint8_t* sc12) {
        std::memset(sc12, 0, 12);
        for (int i = 0; i < 4; ++i) {
            const unsigned s0 = static_cast<unsigned>(static_cast<int>(in16[i]) + 32);
            const unsigned s1 = static_cast<unsigned>(static_cast<int>(in16[4 + i]) + 32);
            const unsigned s2 = static_cast<unsigned>(static_cast<int>(in16[8 + i]) + 32);
            const unsigned s3 = static_cast<unsigned>(static_cast<int>(in16[12 + i]) + 32);
            sc12[i]     = static_cast<uint8_t>((s0 & 0x0Fu) | ((s2 & 0x0Fu) << 4));
            sc12[4 + i] = static_cast<uint8_t>((s1 & 0x0Fu) | ((s3 & 0x0Fu) << 4));
            sc12[8 + i] = static_cast<uint8_t>(((s0 >> 4) & 3u) | (((s1 >> 4) & 3u) << 2) |
                                               (((s2 >> 4) & 3u) << 4) | (((s3 >> 4) & 3u) << 6));
        }
    }
    static int get_q(const uint8_t* b, int j) {
        const int n = j >> 7;
        const int q = (j & 127) >> 5;
        const int l = j & 31;
        const int lo2 = (b[32 + n * 32 + l] >> (2 * q)) & 3;
        const int hbit = ((b[l] >> (n * 4 + q)) & 1) ? 0 : 4;
        return lo2 - hbit;  // in [-4..+3]
    }
    static void pack(const uint8_t* b, uint8_t* tile, int r, int) {
        std::memcpy(tile + 2 * r, b + 108, 2);
        int8_t sc[16];
        decode_scales(b + 96, sc);
        for (int i = 0; i < 16; ++i) tile[64 + i * 16 + r] = static_cast<uint8_t>(sc[i]);
        for (int sb = 0; sb < 8; ++sb) {
            uint8_t* t = tile + HB + sb * SB;
            for (int l = 0; l < 16; ++l) {
                const unsigned lo = static_cast<unsigned>(get_q(b, sb * 32 + l)) & 0x0Fu;
                const unsigned hi = static_cast<unsigned>(get_q(b, sb * 32 + 16 + l)) & 0x0Fu;
                t[(l / 4) * 64 + r * 4 + (l % 4)] = static_cast<uint8_t>(lo | (hi << 4));
            }
        }
    }
    static void unpack(const uint8_t* tile, uint8_t* b, int r, int) {
        std::memset(b, 0, 110);
        std::memcpy(b + 108, tile + 2 * r, 2);
        int8_t sc[16];
        for (int i = 0; i < 16; ++i) sc[i] = static_cast<int8_t>(tile[64 + i * 16 + r]);
        encode_scales(sc, b + 96);
        for (int sb = 0; sb < 8; ++sb) {
            const uint8_t* t = tile + HB + sb * SB;
            for (int h = 0; h < 2; ++h) {
                for (int l = 0; l < 16; ++l) {
                    const uint8_t byte = t[(l / 4) * 64 + r * 4 + (l % 4)];
                    int v = static_cast<int>((byte >> (h * 4)) & 0x0Fu);
                    if (v >= 8) v -= 16;
                    const int j = sb * 32 + h * 16 + l;
                    const int n = j >> 7, q = (j & 127) >> 5, ll = j & 31;
                    const unsigned lo2 = static_cast<unsigned>(v & 3);
                    const bool is_neg = (v < 0);
                    b[32 + n * 32 + ll] |= static_cast<uint8_t>(lo2 << (2 * q));
                    if (!is_neg) b[ll] |= static_cast<uint8_t>(1u << (n * 4 + q));
                }
            }
        }
    }
    HY4_XE2_FN static es::simd<uint32_t, PR> prepare(es::simd<uint32_t, HB / 4> head) {
        es::simd<uint32_t, PR> p;
        p.template select<64, 1>(0) = head.template select<64, 1>(16);
        es::simd<float, 16> d = fp16_to_f32<16>(head.template bit_cast_view<uint16_t>().template select<16, 1>(0)) * 0.0625f;
        p.template select<16, 1>(64) = d.template bit_cast_view<uint32_t>();
        return p;
    }
    template <int I> HY4_XE2_FN static es::simd<float, 16> scale(es::simd<uint32_t, PR>& p) {
        es::simd<float, 16> s = es::simd<int8_t, 16>(p.template bit_cast_view<int8_t>().template select<16, 1>(16 * I));
        return s * es::simd<float, 16>(p.template bit_cast_view<float>().template select<16, 1>(64));
    }
    HY4_XE2_FN static es::simd<uint32_t, WD> weights(es::simd<uint32_t, SB / 4> raw) {
        es::simd<uint32_t, WD> w;
        w.template select<64, 1>(0) = (raw << 4) & 0xF0F0F0F0u;
        w.template select<64, 1>(64) = 0u;
        w.template select<64, 1>(128) = raw & 0xF0F0F0F0u;
        return w;
    }
    template <int R, int G> HY4_XE2_FN static es::simd<int, 16 * R> dot(es::simd<uint32_t, WD>& w, es::simd<int8_t, 32 * R> a) {
        return dpas<WP::s8, R, 128>(es::simd<int, 16 * R>(kBiasBits), w.template select<128, 1>(64 * G), a);
    }
};

struct FmtQ8_0 : NoTable {
    static constexpr ActKind A = ActKind::Q8_0;
    static constexpr int BW = 32, BB = 34;
    static constexpr int TW = 64, HB = 64, SB = 512, TB = HB + (TW / 32) * SB;  // 1088 B
    static constexpr int U = 2, NG = 1, WD = 128, PR = 32;
    static constexpr bool MINS = false;

    static void pack(const uint8_t* b, uint8_t* tile, int r, int sb) {
        std::memcpy(tile + (sb * 16 + r) * 2, b, 2);
        for (int j = 0; j < 32; ++j) tile[HB + sb * SB + at8(r, j)] = b[2 + j];
    }
    static void unpack(const uint8_t* tile, uint8_t* b, int r, int sb) {
        std::memcpy(b, tile + (sb * 16 + r) * 2, 2);
        for (int j = 0; j < 32; ++j) b[2 + j] = tile[HB + sb * SB + at8(r, j)];
    }
    HY4_XE2_FN static es::simd<uint32_t, PR> prepare(es::simd<uint32_t, HB / 4> head) {
        es::simd<float, 32> s = fp16_to_f32<32>(head.template bit_cast_view<uint16_t>());
        return es::simd<uint32_t, PR>(s.template bit_cast_view<uint32_t>());
    }
    template <int I> HY4_XE2_FN static es::simd<float, 16> scale(es::simd<uint32_t, PR>& p) {
        return es::simd<float, 16>(p.template bit_cast_view<float>().template select<16, 1>(16 * I));
    }
    HY4_XE2_FN static es::simd<uint32_t, WD> weights(es::simd<uint32_t, SB / 4> raw) { return raw; }
    template <int R, int G> HY4_XE2_FN static es::simd<int, 16 * R> dot(es::simd<uint32_t, WD>& w, es::simd<int8_t, 32 * R> a) {
        return dpas<WP::s8, R, WD>(es::simd<int, 16 * R>(kBiasBits), w, a);
    }
};

// Shared grid helpers for IQ2_XXS & IQ3_XXS compact tiles
HY4_XE2_FN es::simd<float, 16> scale_in_signs(es::simd<uint32_t, 16> s, es::simd<float, 16> unit) {
    es::simd<uint32_t, 16> t = (s >> 25) & 0x55u;
    t = (t | (t >> 1)) & 0x33u;
    t = (t | (t >> 2)) & 0x0Fu;
    es::simd<float, 16> f = t;
    return mul_add<16>(f, unit + unit, unit);
}
HY4_XE2_FN es::simd<uint32_t, 16> complete_signs(es::simd<uint32_t, 16> s) {
    es::simd<uint32_t, 16> x = s & 0x55FFFFFFu;
    es::simd<uint32_t, 16> y = x ^ (x >> 16);
    y = y ^ (y >> 8);
    y = y ^ (y >> 1);
    return x | ((y << 25) & 0xAA000000u);
}
HY4_XE2_FN es::simd<uint32_t, 128> apply_signs(es::simd<uint32_t, 128> w, es::simd<uint32_t, 16> s) {
    es::simd<uint32_t, 128> r;
    urange<8>([&](auto i) HY4_XE2_LAMBDA {
        es::simd<uint32_t, 16> m = (s >> static_cast<uint32_t>(i)) & 0x01010101u;
        es::simd<uint32_t, 16> v = w.template select<16, 1>(16 * i);
        r.template select<16, 1>(16 * i) = (v ^ es::simd<uint32_t, 16>(m * 255u)) + m;
    });
    return r;
}

struct FmtIQ2XXS {
    static constexpr ActKind A = ActKind::Q8_K;
    static constexpr int BW = 256, BB = 66;
    static constexpr int TW = 256, SG = 64, HB = 576, SB = 64, TB = HB + 8 * SB;  // 1088 B
    static constexpr int U = 1, NG = 1, WD = 128, PR = 144, TABLE = 2112;
    static constexpr bool MINS = false, WITH_HEAD = true, PACK_NEEDS_TABLE = false;

    static void pack(const uint8_t* b, uint8_t* t, int r, int) {
        put_unit(t, r, b, 0.125f);
        for (int s = 0; s < 8; ++s) {
            const uint32_t a = h_rd32(b + 2 + 8 * s), c = h_rd32(b + 6 + 8 * s);
            uint32_t signs = 0;
            for (int l = 0; l < 4; ++l) signs |= with_even((c >> (7 * l)) & 127u) << (8 * l);
            const unsigned sc = c >> 28;
            uint32_t x = spread_bits(signs);
            for (int l = 0; l < 4; ++l) {
                t[HB + s * SB + r * 4 + l] = static_cast<uint8_t>((a >> (8 * l)) & 255u);
                x = (x & ~(1u << (25 + 2 * l))) | (((sc >> l) & 1u) << (25 + 2 * l));
            }
            h_wr32(t + SG + s * 64 + r * 4, x);
        }
    }
    static void unpack(const uint8_t* t, uint8_t* b, int r, int) {
        get_unit(t, r, b, 0.125f);
        for (int s = 0; s < 8; ++s) {
            const uint32_t x = h_rd32(t + SG + s * 64 + r * 4);
            const uint32_t signs = gather_bits(x);
            uint32_t a = 0, sc = 0;
            for (int l = 0; l < 4; ++l) {
                a |= static_cast<uint32_t>(t[HB + s * SB + r * 4 + l]) << (8 * l);
                sc |= ((x >> (25 + 2 * l)) & 1u) << l;
            }
            uint32_t c = sc << 28;
            for (int l = 0; l < 4; ++l) c |= ((signs >> (8 * l)) & 127u) << (7 * l);
            h_wr32(b + 2 + 8 * s, a);
            h_wr32(b + 6 + 8 * s, c);
        }
    }
    struct Regs { const uint8_t* grid; };
    HY4_XE2_FN static Regs setup(const uint8_t* table) { return {table + 64}; }
    HY4_XE2_FN static es::simd<uint32_t, PR> prepare(es::simd<uint32_t, HB / 4> head) {
        es::simd<uint32_t, PR> p;
        p.template select<128, 1>(0) = head.template select<128, 1>(SG / 4);
        p.template select<16, 1>(128) = head.template select<16, 1>(0);
        return p;
    }
    template <int I> HY4_XE2_FN static es::simd<float, 16> scale(es::simd<uint32_t, PR>& p) {
        return scale_in_signs(p.template select<16, 1>(16 * I), p.template bit_cast_view<float>().template select<16, 1>(128));
    }
    template <int I> HY4_XE2_FN static es::simd<uint32_t, WD> weights(es::simd<uint32_t, 16> x, Regs& g, es::simd<uint32_t, PR>& p) {
        es::simd<uint32_t, 16> s = p.template select<16, 1>(16 * I);
        es::simd<uint32_t, 128> w;
        urange<4>([&](auto l) HY4_XE2_LAMBDA {
            es::simd<uint32_t, 16> at;
            if constexpr (l == 0) at = (x << 3) & 0x7F8u;
            else at = (x >> static_cast<uint32_t>(8 * l - 3)) & 0x7F8u;
            w.template select<32, 1>(32 * l) = ld_lookup<16, 2>(g.grid, at);
        });
        s = complete_signs(s);
        return apply_signs(w, s);
    }
    template <int R, int G> HY4_XE2_FN static es::simd<int, 16 * R> dot(es::simd<uint32_t, WD>& w, es::simd<int8_t, 32 * R> a) {
        return dpas<WP::s8, R, 128>(es::simd<int, 16 * R>(kBiasBits), w, a);
    }
};

struct FmtIQ3XXS {
    static constexpr ActKind A = ActKind::Q8_K;
    static constexpr int BW = 256, BB = 98;
    static constexpr int TW = 256, SG = 64, HB = 576, SB = 128, TB = HB + 8 * SB;  // 1600 B
    static constexpr int U = 1, NG = 1, WD = 128, PR = 144, TABLE = 1152;
    static constexpr bool MINS = false, WITH_HEAD = true, PACK_NEEDS_TABLE = false;

    static void pack(const uint8_t* b, uint8_t* t, int r, int) {
        put_unit(t, r, b, 0.25f);
        for (int s = 0; s < 8; ++s) {
            const uint32_t c = h_rd32(b + 66 + 4 * s);
            uint32_t signs = 0;
            for (int l = 0; l < 4; ++l) signs |= with_even((c >> (7 * l)) & 127u) << (8 * l);
            const unsigned sc = c >> 28;
            uint32_t x = spread_bits(signs);
            for (int i = 0; i < 8; ++i) t[HB + s * SB + (i % 2) * 64 + r * 4 + (i / 2)] = b[2 + 8 * s + i];
            for (int l = 0; l < 4; ++l) x = (x & ~(1u << (25 + 2 * l))) | (((sc >> l) & 1u) << (25 + 2 * l));
            h_wr32(t + SG + s * 64 + r * 4, x);
        }
    }
    static void unpack(const uint8_t* t, uint8_t* b, int r, int) {
        get_unit(t, r, b, 0.25f);
        for (int s = 0; s < 8; ++s) {
            const uint32_t x = h_rd32(t + SG + s * 64 + r * 4);
            const uint32_t signs = gather_bits(x);
            uint32_t sc = 0;
            for (int i = 0; i < 8; ++i) b[2 + 8 * s + i] = t[HB + s * SB + (i % 2) * 64 + r * 4 + (i / 2)];
            for (int l = 0; l < 4; ++l) sc |= ((x >> (25 + 2 * l)) & 1u) << l;
            uint32_t c = sc << 28;
            for (int l = 0; l < 4; ++l) c |= ((signs >> (8 * l)) & 127u) << (7 * l);
            h_wr32(b + 66 + 4 * s, c);
        }
    }
    struct Regs { const uint8_t* grid; };
    HY4_XE2_FN static Regs setup(const uint8_t* table) { return {table + 128}; }
    HY4_XE2_FN static es::simd<uint32_t, PR> prepare(es::simd<uint32_t, HB / 4> head) {
        es::simd<uint32_t, PR> p;
        p.template select<128, 1>(0) = head.template select<128, 1>(SG / 4);
        p.template select<16, 1>(128) = head.template select<16, 1>(0);
        return p;
    }
    template <int I> HY4_XE2_FN static es::simd<float, 16> scale(es::simd<uint32_t, PR>& p) {
        return scale_in_signs(p.template select<16, 1>(16 * I), p.template bit_cast_view<float>().template select<16, 1>(128));
    }
    template <int I> HY4_XE2_FN static es::simd<uint32_t, WD> weights(es::simd<uint32_t, 32> x, Regs& g, es::simd<uint32_t, PR>& p) {
        es::simd<uint32_t, 16> s = p.template select<16, 1>(16 * I);
        es::simd<uint32_t, 128> w;
        urange<4>([&](auto l) HY4_XE2_LAMBDA {
            es::simd<uint32_t, 32> at;
            if constexpr (l == 0) at = (x << 2) & 0x3FCu;
            else at = (x >> static_cast<uint32_t>(8 * l - 2)) & 0x3FCu;
            w.template select<32, 1>(32 * l) = ld_lookup<32, 1>(g.grid, at);
        });
        s = complete_signs(s);
        return apply_signs(w, s);
    }
    template <int R, int G> HY4_XE2_FN static es::simd<int, 16 * R> dot(es::simd<uint32_t, WD>& w, es::simd<int8_t, 32 * R> a) {
        return dpas<WP::s8, R, 128>(es::simd<int, 16 * R>(kBiasBits), w, a);
    }
};

HY4_XE2_FN es::simd<uint32_t, 192> in_halves(es::simd<uint32_t, 128> w) {
    es::simd<uint32_t, 192> r;
    r.template select<64, 1>(0) = w.template select<64, 1>(0);
    r.template select<64, 1>(64) = 0u;
    r.template select<64, 1>(128) = w.template select<64, 1>(64);
    return r;
}

// Q1_0(41): 128 weights = fp16 d + 128 sign bits, w = +-d (bit 1 = +d).
// Packed 16x256 tile: 576 B (exact 1.0x GGUF), WP::s2 DPAS, 0 B spills on GRF128.
struct FmtQ1_0 : NoTable {
    static constexpr ActKind A = ActKind::Q8_0;
    static constexpr int BW = 128, BB = 18;
    static constexpr int TW = 256, HB = 64, SB = 64, TB = HB + (TW / 32) * SB;  // 576 B
    static constexpr int U = 1, NG = 1, WD = 32, PR = 32;
    static constexpr bool MINS = false;

    static constexpr int bit_pos(int j) { return j < 16 ? (2 * j + 1) : (2 * (j - 16)); }
    static void pack(const uint8_t* b, uint8_t* tile, int r, int sb) {
        std::memcpy(tile + ((sb / 4) * 16 + r) * 2, b, 2);
        for (int j = 0; j < 128; ++j) {
            if (!((b[2 + j / 8] >> (j % 8)) & 1u)) {
                const int bp = bit_pos(j % 32);
                tile[HB + (sb + j / 32) * SB + r * 4 + bp / 8] |= static_cast<uint8_t>(1u << (bp % 8));
            }
        }
    }
    static void unpack(const uint8_t* tile, uint8_t* b, int r, int sb) {
        std::memcpy(b, tile + ((sb / 4) * 16 + r) * 2, 2);
        std::memset(b + 2, 0, 16);
        for (int j = 0; j < 128; ++j) {
            const int bp = bit_pos(j % 32);
            if (!((tile[HB + (sb + j / 32) * SB + r * 4 + bp / 8] >> (bp % 8)) & 1u)) {
                b[2 + j / 8] |= static_cast<uint8_t>(1u << (j % 8));
            }
        }
    }
    HY4_XE2_FN static es::simd<uint32_t, PR> prepare(es::simd<uint32_t, HB / 4> head) {
        es::simd<float, 32> s = fp16_to_f32<32>(head.template bit_cast_view<uint16_t>());
        return es::simd<uint32_t, PR>(s.template bit_cast_view<uint32_t>());
    }
    template <int I> HY4_XE2_FN static es::simd<float, 16> scale(es::simd<uint32_t, PR>& p) {
        return es::simd<float, 16>(p.template bit_cast_view<float>().template select<16, 1>((I / 4) * 16));
    }
    HY4_XE2_FN static es::simd<uint32_t, WD> weights(es::simd<uint32_t, SB / 4> raw) {
        es::simd<uint32_t, WD> w;
        w.template select<16, 1>(0) = raw | 0x55555555u;
        w.template select<16, 1>(16) = (raw << 1) | 0x55555555u;
        return w;
    }
    template <int R, int G> HY4_XE2_FN static es::simd<int, 16 * R> dot(es::simd<uint32_t, WD>& w, es::simd<int8_t, 32 * R> a) {
        return dpas<WP::s2, R, WD>(es::simd<int, 16 * R>(kBiasBits), w, a);
    }
};

// Q5_K(13): 256 weights = fp16 d, fp16 dmin, 12B scales/mins (identical to Q4_K), 32B qh, 128B qs = 176 B.
// Packed 16x256 tile: HB=256 (KHead), SB=320 (256B low nibbles + 64B spread high bits) -> TB=2816 B (1.0x GGUF), WP::u8 DPAS.
struct FmtQ5K : NoTable {
    static constexpr ActKind A = ActKind::Q8_K;
    static constexpr int BW = 256, BB = 176;
    static constexpr int TW = 256, HB = 256, SB = 320, TB = HB + (TW / 32) * SB;  // 2816 B
    static constexpr int U = 1, NG = 1, WD = 128, PR = 48;
    static constexpr bool MINS = true;

    static void pack(const uint8_t* b, uint8_t* tile, int r, int) {
        std::memcpy(tile + 2 * r, b, 2);
        std::memcpy(tile + 32 + 2 * r, b + 2, 2);
        unsigned sc[8], m[8];
        FmtQ4K::fields(b + 4, sc, m);
        uint8_t *A_ = tile + 64, *B_ = tile + 128, *C_ = tile + 192;
        for (int i = 0; i < 4; ++i) {
            A_[i * 16 + r] |= static_cast<uint8_t>(sc[i]);
            B_[i * 16 + r] |= static_cast<uint8_t>(sc[4 + i]);
            C_[r * 4 + i] |= static_cast<uint8_t>(m[i]);
            A_[r * 4 + i] |= static_cast<uint8_t>((m[4 + i] & 3u) << 6);
            B_[r * 4 + i] |= static_cast<uint8_t>(((m[4 + i] >> 2) & 3u) << 6);
            C_[r * 4 + i] |= static_cast<uint8_t>((m[4 + i] >> 4) << 6);
        }
        for (int sb = 0; sb < 8; ++sb) {
            uint8_t* t = tile + HB + sb * SB;
            uint32_t hi_mask = 0;
            for (int j = 0; j < 32; ++j) {
                const unsigned lo = (b[48 + (sb / 2) * 32 + j] >> ((sb % 2) * 4)) & 15u;
                const unsigned hb = (b[16 + j] >> sb) & 1u;
                hi_mask |= hb << j;
                t[((j % 16) / 4) * 64 + r * 4 + (j % 4)] |= static_cast<uint8_t>(lo << (j < 16 ? 0 : 4));
            }
            h_wr32(t + 256 + r * 4, spread_bits(hi_mask));
        }
    }
    static void unpack(const uint8_t* tile, uint8_t* b, int r, int) {
        std::memset(b, 0, 176);
        std::memcpy(b, tile + 2 * r, 2);
        std::memcpy(b + 2, tile + 32 + 2 * r, 2);
        const uint8_t *A_ = tile + 64, *B_ = tile + 128, *C_ = tile + 192;
        for (int i = 0; i < 4; ++i) {
            const unsigned s0 = A_[i * 16 + r] & 63u, s1 = B_[i * 16 + r] & 63u, m0 = C_[r * 4 + i] & 63u;
            const unsigned m1 = (unsigned)(A_[r * 4 + i] >> 6) | ((unsigned)(B_[r * 4 + i] >> 6) << 2) | ((unsigned)(C_[r * 4 + i] >> 6) << 4);
            b[4 + i] = static_cast<uint8_t>(s0 | ((s1 >> 4) << 6));
            b[8 + i] = static_cast<uint8_t>(m0 | ((m1 >> 4) << 6));
            b[12 + i] = static_cast<uint8_t>((s1 & 15u) | ((m1 & 15u) << 4));
        }
        for (int sb = 0; sb < 8; ++sb) {
            const uint8_t* t = tile + HB + sb * SB;
            const uint32_t hi_mask = gather_bits(h_rd32(t + 256 + r * 4));
            for (int j = 0; j < 32; ++j) {
                const unsigned lo = (t[((j % 16) / 4) * 64 + r * 4 + (j % 4)] >> (j < 16 ? 0 : 4)) & 15u;
                b[48 + (sb / 2) * 32 + j] |= static_cast<uint8_t>(lo << ((sb % 2) * 4));
                if ((hi_mask >> j) & 1u) b[16 + j] |= static_cast<uint8_t>(1u << sb);
            }
        }
    }
    HY4_XE2_FN static es::simd<uint32_t, PR> prepare(es::simd<uint32_t, HB / 4> head) { return FmtQ4K::prepare(head); }
    template <int I> HY4_XE2_FN static es::simd<float, 16> scale(es::simd<uint32_t, PR>& p) { return FmtQ4K::scale<I>(p); }
    HY4_XE2_FN static void mins(es::simd<uint32_t, HB / 4> head, es::simd<float, 16>& dm, es::simd<uint32_t, 32>& m) { FmtQ4K::mins(head, dm, m); }
    HY4_XE2_FN static es::simd<uint32_t, WD> weights(es::simd<uint32_t, SB / 4> raw) {
        es::simd<uint32_t, 128> w;
        es::simd<uint32_t, 16> h = raw.template select<16, 1>(64);
        urange<4>([&](auto i) HY4_XE2_LAMBDA {
            es::simd<uint32_t, 16> q = raw.template select<16, 1>(16 * i);
            es::simd<uint32_t, 16> h0 = ((h >> static_cast<uint32_t>(i)) & 0x01010101u) << 4;
            es::simd<uint32_t, 16> h1 = ((h >> static_cast<uint32_t>(4 + i)) & 0x01010101u) << 4;
            w.template select<16, 1>(16 * i) = (q & 0x0F0F0F0Fu) | h0;
            w.template select<16, 1>(64 + 16 * i) = ((q >> 4) & 0x0F0F0F0Fu) | h1;
        });
        return w;
    }
    template <int R, int G> HY4_XE2_FN static es::simd<int, 16 * R> dot(es::simd<uint32_t, WD>& w, es::simd<int8_t, 32 * R> a) {
        return dpas<WP::u8, R, 128>(es::simd<int, 16 * R>(kBiasBits), w, a);
    }
};

// Q2_K(10): 256 weights = 16B scales (lo=sc 0..15, hi=mn 0..15) + 64B qs (2-bit) + fp16 d + fp16 dmin = 84 B.
// Packed 16x256 tile: HB=320 (fp16 d, fp16 dmin, scales[16][16]), SB=128 (exact 1.0x GGUF = 1344 B).
// Exact integer expansion: w0 = sc[g]*q2 in [0..45] (WP::u8 DPAS * d) + w1 = mn[g] in [0..15] (WP::u4 DPAS * -dmin).
struct FmtQ2K {
    static constexpr ActKind A = ActKind::Q8_K;
    static constexpr int BW = 256, BB = 84;
    static constexpr int TW = 256, HB = 320, SB = 128, TB = HB + (TW / 32) * SB;  // 1344 B
    static constexpr int U = 1, NG = 2, WD = 192, PR = 96, TABLE = 0;
    static constexpr bool MINS = false, WITH_HEAD = true, PACK_NEEDS_TABLE = false;

    struct Regs {};
    HY4_XE2_FN static Regs setup(const uint8_t*) { return {}; }

    static void pack(const uint8_t* b, uint8_t* tile, int r, int) {
        std::memcpy(tile + 2 * r, b + 80, 2);
        std::memcpy(tile + 32 + 2 * r, b + 82, 2);
        for (int g = 0; g < 16; ++g) tile[64 + g * 16 + r] = b[g];
        for (int sb = 0; sb < 8; ++sb) {
            uint8_t* t = tile + HB + sb * SB;
            const int n = sb >> 2, q = sb & 3;
            for (int h = 0; h < 2; ++h) {
                for (int idx = 0; idx < 16; ++idx) {
                    const int l = h * 16 + idx;
                    const unsigned v = (b[16 + n * 32 + l] >> (2 * q)) & 3u;
                    t[h * 64 + r * 4 + (idx & 3)] |= static_cast<uint8_t>(v << (2 * (idx >> 2)));
                }
            }
        }
    }
    static void unpack(const uint8_t* tile, uint8_t* b, int r, int) {
        std::memset(b, 0, 84);
        std::memcpy(b + 80, tile + 2 * r, 2);
        std::memcpy(b + 82, tile + 32 + 2 * r, 2);
        for (int g = 0; g < 16; ++g) b[g] = tile[64 + g * 16 + r];
        for (int sb = 0; sb < 8; ++sb) {
            const uint8_t* t = tile + HB + sb * SB;
            const int n = sb >> 2, q = sb & 3;
            for (int h = 0; h < 2; ++h) {
                for (int idx = 0; idx < 16; ++idx) {
                    const int l = h * 16 + idx;
                    const unsigned v = (t[h * 64 + r * 4 + (idx & 3)] >> (2 * (idx >> 2))) & 3u;
                    b[16 + n * 32 + l] |= static_cast<uint8_t>(v << (2 * q));
                }
            }
        }
    }
    HY4_XE2_FN static es::simd<uint32_t, PR> prepare(es::simd<uint32_t, HB / 4> head) {
        es::simd<uint32_t, PR> p;
        p.template select<64, 1>(0) = head.template select<64, 1>(16);
        es::simd<float, 16> d = fp16_to_f32<16>(head.template bit_cast_view<uint16_t>().template select<16, 1>(0));
        es::simd<float, 16> dm = -fp16_to_f32<16>(head.template bit_cast_view<uint16_t>().template select<16, 1>(16));
        p.template select<16, 1>(64) = d.template bit_cast_view<uint32_t>();
        p.template select<16, 1>(80) = dm.template bit_cast_view<uint32_t>();
        return p;
    }
    template <int I> HY4_XE2_FN static es::simd<float, 16> scale(es::simd<uint32_t, PR>& p) {
        if constexpr ((I & 1) == 0) return es::simd<float, 16>(p.template bit_cast_view<float>().template select<16, 1>(64));
        else                        return es::simd<float, 16>(p.template bit_cast_view<float>().template select<16, 1>(80));
    }
    template <int I> HY4_XE2_FN static es::simd<uint32_t, WD> weights(es::simd<uint32_t, 32> raw, Regs&, es::simd<uint32_t, PR>& p) {
        es::simd<uint8_t, 16> s0_raw = p.template bit_cast_view<uint8_t>().template select<16, 1>(16 * (2 * I));
        es::simd<uint8_t, 16> s1_raw = p.template bit_cast_view<uint8_t>().template select<16, 1>(16 * (2 * I + 1));
        es::simd<uint32_t, 16> sc0 = es::simd<uint32_t, 16>(s0_raw & uint8_t(15)) * 0x01010101u;
        es::simd<uint32_t, 16> sc1 = es::simd<uint32_t, 16>(s1_raw & uint8_t(15)) * 0x01010101u;
        es::simd<uint32_t, 16> mn0 = es::simd<uint32_t, 16>(s0_raw >> 4) * 0x11111111u;
        es::simd<uint32_t, 16> mn1 = es::simd<uint32_t, 16>(s1_raw >> 4) * 0x11111111u;
        es::simd<uint32_t, 16> qlo = raw.template select<16, 1>(0);
        es::simd<uint32_t, 16> qhi = raw.template select<16, 1>(16);
        es::simd<uint32_t, 192> w;
        urange<4>([&](auto i) HY4_XE2_LAMBDA {
            es::simd<uint32_t, 16> ql = (qlo >> static_cast<uint32_t>(2 * i)) & 0x03030303u;
            es::simd<uint32_t, 16> b0l = (ql & 0x01010101u) * 255u;
            es::simd<uint32_t, 16> b1l = ((ql >> 1) & 0x01010101u) * 255u;
            w.template select<16, 1>(16 * i) = (sc0 & b0l) + ((sc0 << 1) & b1l);

            es::simd<uint32_t, 16> qh = (qhi >> static_cast<uint32_t>(2 * i)) & 0x03030303u;
            es::simd<uint32_t, 16> b0h = (qh & 0x01010101u) * 255u;
            es::simd<uint32_t, 16> b1h = ((qh >> 1) & 0x01010101u) * 255u;
            w.template select<16, 1>(64 + 16 * i) = (sc1 & b0h) + ((sc1 << 1) & b1h);
        });
        w.template select<16, 1>(128) = mn0;
        w.template select<16, 1>(144) = mn0;
        w.template select<16, 1>(160) = mn1;
        w.template select<16, 1>(176) = mn1;
        return w;
    }
    template <int R, int G> HY4_XE2_FN static es::simd<int, 16 * R> dot(es::simd<uint32_t, WD>& w, es::simd<int8_t, 32 * R> a) {
        if constexpr (G == 0) return dpas<WP::u8, R, 128>(es::simd<int, 16 * R>(kBiasBits), w.template select<128, 1>(0), a);
        else                  return dpas<WP::u4, R, 64>(es::simd<int, 16 * R>(kBiasBits), w.template select<64, 1>(128), a);
    }
};

// IQ2_XS(17): 256 weights = fp16 d + 32x u16 (9-bit idx + 7-bit signs) + 8B scales (16x 4-bit) = 74 B.
// Keeps scale nibbles packed in PR (176 dwords) for minimal GRF128 footprint (0 B spills).
struct FmtIQ2XS {
    static constexpr ActKind A = ActKind::Q8_K;
    static constexpr int BW = 256, BB = 74;
    static constexpr int TW = 256, SG = 64, SC = 576, HB = 704, SB = 64, TB = HB + 8 * SB;  // 1216 B
    static constexpr int U = 1, NG = 2, WD = 192, PSC = 144, PR = 176, TABLE = 4160;
    static constexpr bool MINS = false, WITH_HEAD = true, PACK_NEEDS_TABLE = false;

    static void pack(const uint8_t* b, uint8_t* t, int r, int) {
        put_unit(t, r, b, 0.125f);
        for (int s = 0; s < 8; ++s) {
            unsigned idx[4];
            uint32_t signs = 0;
            for (int l = 0; l < 4; ++l) {
                const unsigned q = static_cast<unsigned>(b[2 + 8 * s + 2 * l]) | (static_cast<unsigned>(b[3 + 8 * s + 2 * l]) << 8);
                idx[l] = q & 511u;
                signs |= with_even(q >> 9) << (8 * l);
            }
            uint32_t x = spread_bits(signs);
            for (int l = 0; l < 4; ++l) {
                t[HB + s * SB + r * 4 + l] = static_cast<uint8_t>(idx[l]);
                x = (x & ~(1u << (25 + 2 * l))) | ((idx[l] >> 8) << (25 + 2 * l));
            }
            h_wr32(t + SG + s * 64 + r * 4, x);
            put_nib(t + SC, r, 2 * s, b[66 + s] & 15u);
            put_nib(t + SC, r, 2 * s + 1, b[66 + s] >> 4);
        }
    }
    static void unpack(const uint8_t* t, uint8_t* b, int r, int) {
        get_unit(t, r, b, 0.125f);
        for (int s = 0; s < 8; ++s) {
            const uint32_t x = h_rd32(t + SG + s * 64 + r * 4);
            const uint32_t signs = gather_bits(x);
            for (int l = 0; l < 4; ++l) {
                const unsigned idx = static_cast<unsigned>(t[HB + s * SB + r * 4 + l]) | (((x >> (25 + 2 * l)) & 1u) << 8);
                const unsigned q = idx | (((signs >> (8 * l)) & 127u) << 9);
                b[2 + 8 * s + 2 * l] = static_cast<uint8_t>(q);
                b[3 + 8 * s + 2 * l] = static_cast<uint8_t>(q >> 8);
            }
            b[66 + s] = static_cast<uint8_t>(get_nib(t + SC, r, 2 * s) | (get_nib(t + SC, r, 2 * s + 1) << 4));
        }
    }
    struct Regs { const uint8_t* grid; };
    HY4_XE2_FN static Regs setup(const uint8_t* table) { return {table + 64}; }
    HY4_XE2_FN static es::simd<uint32_t, PR> prepare(es::simd<uint32_t, HB / 4> head) {
        es::simd<uint32_t, PR> p;
        p.template select<128, 1>(0) = head.template select<128, 1>(SG / 4);
        p.template select<16, 1>(128) = head.template select<16, 1>(0);
        p.template select<32, 1>(PSC) = head.template select<32, 1>(SC / 4);
        return p;
    }
    template <int I> HY4_XE2_FN static es::simd<float, 16> scale(es::simd<uint32_t, PR>& p) {
        es::simd<float, 16> unit = p.template bit_cast_view<float>().template select<16, 1>(128);
        es::simd<uint16_t, 16> v = p.template bit_cast_view<uint8_t>().template select<16, 1>(4 * PSC + 16 * (I / 2));
        if constexpr (I % 2) v = ((v >> 3) & uint16_t(30)) | uint16_t(1);
        else                 v = ((v << 1) & uint16_t(30)) | uint16_t(1);
        es::simd<float, 16> f = v;
        return f * unit;
    }
    template <int I> HY4_XE2_FN static es::simd<uint32_t, WD> weights(es::simd<uint32_t, 16> x, Regs& g, es::simd<uint32_t, PR>& p) {
        es::simd<uint32_t, 16> s = p.template select<16, 1>(16 * I);
        es::simd<uint32_t, 128> w;
        urange<4>([&](auto l) HY4_XE2_LAMBDA {
            es::simd<uint32_t, 16> at;
            if constexpr (l == 0) at = (x << 3) & 0x7F8u;
            else at = (x >> static_cast<uint32_t>(8 * l - 3)) & 0x7F8u;
            at = at | ((s >> static_cast<uint32_t>(14 + 2 * l)) & 0x800u);
            w.template select<32, 1>(32 * l) = ld_lookup<16, 2>(g.grid, at);
        });
        s = complete_signs(s);
        return in_halves(apply_signs(w, s));
    }
    template <int R, int G> HY4_XE2_FN static es::simd<int, 16 * R> dot(es::simd<uint32_t, WD>& w, es::simd<int8_t, 32 * R> a) {
        return dpas<WP::s8, R, 128>(es::simd<int, 16 * R>(kBiasBits), w.template select<128, 1>(64 * G), a);
    }
};

// IQ2_S(22): 256 weights = fp16 d + 32B idx lo + 32B signs + 8B qh (10-bit idx) + 8B scales (16x 4-bit) = 82 B.
// Keeps scale nibbles packed in PR (208 dwords) for GRF128 0 B spills.
struct FmtIQ2S {
    static constexpr ActKind A = ActKind::Q8_K;
    static constexpr int BW = 256, BB = 82;
    static constexpr int TW = 256, SG = 64, SC = 576, QH = 704, HB = 832, SB = 64, TB = HB + 8 * SB;  // 1344 B
    static constexpr int U = 1, NG = 2, WD = 192, PSC = 144, PQH = 176, PR = 208, TABLE = 8256;
    static constexpr bool MINS = false, WITH_HEAD = true, PACK_NEEDS_TABLE = false;

    static void pack(const uint8_t* b, uint8_t* t, int r, int) {
        put_unit(t, r, b, 0.125f);
        for (int s = 0; s < 8; ++s) {
            const uint32_t signs = h_rd32(b + 34 + 4 * s);
            h_wr32(t + SG + s * 64 + r * 4, spread_bits(signs));
            for (int l = 0; l < 4; ++l) {
                t[HB + s * SB + r * 4 + l] = b[2 + 4 * s + l];
                t[QH + s * 16 + r] |= static_cast<uint8_t>(((b[66 + s] >> (2 * l)) & 3u) << (2 * l));
            }
            put_nib(t + SC, r, 2 * s, b[74 + s] & 15u);
            put_nib(t + SC, r, 2 * s + 1, b[74 + s] >> 4);
        }
    }
    static void unpack(const uint8_t* t, uint8_t* b, int r, int) {
        get_unit(t, r, b, 0.125f);
        for (int s = 0; s < 8; ++s) {
            h_wr32(b + 34 + 4 * s, gather_bits(h_rd32(t + SG + s * 64 + r * 4)));
            b[66 + s] = t[QH + s * 16 + r];
            for (int l = 0; l < 4; ++l) b[2 + 4 * s + l] = t[HB + s * SB + r * 4 + l];
            b[74 + s] = static_cast<uint8_t>(get_nib(t + SC, r, 2 * s) | (get_nib(t + SC, r, 2 * s + 1) << 4));
        }
    }
    struct Regs { const uint8_t* grid; };
    HY4_XE2_FN static Regs setup(const uint8_t* table) { return {table + 64}; }
    HY4_XE2_FN static es::simd<uint32_t, PR> prepare(es::simd<uint32_t, HB / 4> head) {
        es::simd<uint32_t, PR> p;
        p.template select<128, 1>(0) = head.template select<128, 1>(SG / 4);
        p.template select<16, 1>(128) = head.template select<16, 1>(0);
        p.template select<32, 1>(PSC) = head.template select<32, 1>(SC / 4);
        p.template select<32, 1>(PQH) = head.template select<32, 1>(QH / 4);
        return p;
    }
    template <int I> HY4_XE2_FN static es::simd<float, 16> scale(es::simd<uint32_t, PR>& p) {
        es::simd<float, 16> unit = p.template bit_cast_view<float>().template select<16, 1>(128);
        es::simd<uint16_t, 16> v = p.template bit_cast_view<uint8_t>().template select<16, 1>(4 * PSC + 16 * (I / 2));
        if constexpr (I % 2) v = ((v >> 3) & uint16_t(30)) | uint16_t(1);
        else                 v = ((v << 1) & uint16_t(30)) | uint16_t(1);
        es::simd<float, 16> f = v;
        return f * unit;
    }
    template <int I> HY4_XE2_FN static es::simd<uint32_t, WD> weights(es::simd<uint32_t, 16> x, Regs& g, es::simd<uint32_t, PR>& p) {
        es::simd<uint32_t, 16> s = p.template select<16, 1>(16 * I);
        es::simd<uint32_t, 16> h = es::simd<uint8_t, 16>(p.template bit_cast_view<uint8_t>().template select<16, 1>(4 * PQH + 16 * I));
        es::simd<uint32_t, 128> w;
        urange<4>([&](auto l) HY4_XE2_LAMBDA {
            es::simd<uint32_t, 16> at;
            if constexpr (l == 0) at = (x << 3) & 0x7F8u;
            else at = (x >> static_cast<uint32_t>(8 * l - 3)) & 0x7F8u;
            at = at | ((h << static_cast<uint32_t>(11 - 2 * l)) & 0x1800u);
            w.template select<32, 1>(32 * l) = ld_lookup<16, 2>(g.grid, at);
        });
        return in_halves(apply_signs(w, s));
    }
    template <int R, int G> HY4_XE2_FN static es::simd<int, 16 * R> dot(es::simd<uint32_t, WD>& w, es::simd<int8_t, 32 * R> a) {
        return dpas<WP::s8, R, 128>(es::simd<int, 16 * R>(kBiasBits), w.template select<128, 1>(64 * G), a);
    }
};

// IQ3_S(21): 256 weights = fp16 d + 64B qs + 8B qh (9-bit idx) + 32B signs + 4B scales = 110 B.
struct FmtIQ3S {
    static constexpr ActKind A = ActKind::Q8_K;
    static constexpr int BW = 256, BB = 110;
    static constexpr int TW = 256, SG = 64, SC = 576, QH = 640, HB = 768, SB = 128, TB = HB + 8 * SB;  // 1792 B
    static constexpr int U = 1, NG = 1, WD = 128, PSC = 144, PQH = 160, PR = 192, TABLE = 2176;
    static constexpr bool MINS = false, WITH_HEAD = true, PACK_NEEDS_TABLE = false;

    static void pack(const uint8_t* b, uint8_t* t, int r, int) {
        put_unit(t, r, b, 1.0f);
        for (int s = 0; s < 8; ++s) {
            const uint32_t signs = h_rd32(b + 74 + 4 * s);
            h_wr32(t + SG + s * 64 + r * 4, spread_bits(signs));
            for (int i = 0; i < 8; ++i) t[HB + s * SB + (i % 2) * 64 + r * 4 + (i / 2)] = b[2 + 8 * s + i];
            t[QH + s * 16 + r] = b[66 + s];
            put_nib(t + SC, r, s, (b[106 + s / 2] >> ((s % 2) * 4)) & 15u);
        }
    }
    static void unpack(const uint8_t* t, uint8_t* b, int r, int) {
        get_unit(t, r, b, 1.0f);
        std::memset(b + 106, 0, 4);
        for (int s = 0; s < 8; ++s) {
            h_wr32(b + 74 + 4 * s, gather_bits(h_rd32(t + SG + s * 64 + r * 4)));
            for (int i = 0; i < 8; ++i) b[2 + 8 * s + i] = t[HB + s * SB + (i % 2) * 64 + r * 4 + (i / 2)];
            b[66 + s] = t[QH + s * 16 + r];
            b[106 + s / 2] |= static_cast<uint8_t>(get_nib(t + SC, r, s) << ((s % 2) * 4));
        }
    }
    struct Regs { const uint8_t* grid; };
    HY4_XE2_FN static Regs setup(const uint8_t* table) { return {table + 128}; }
    HY4_XE2_FN static es::simd<uint32_t, PR> prepare(es::simd<uint32_t, HB / 4> head) {
        es::simd<uint32_t, PR> p;
        p.template select<128, 1>(0) = head.template select<128, 1>(SG / 4);
        p.template select<16, 1>(128) = head.template select<16, 1>(0);
        p.template select<16, 1>(PSC) = head.template select<16, 1>(SC / 4);
        p.template select<32, 1>(PQH) = head.template select<32, 1>(QH / 4);
        return p;
    }
    template <int I> HY4_XE2_FN static es::simd<float, 16> scale(es::simd<uint32_t, PR>& p) {
        es::simd<float, 16> unit = p.template bit_cast_view<float>().template select<16, 1>(128);
        es::simd<uint16_t, 16> v = p.template bit_cast_view<uint8_t>().template select<16, 1>(4 * PSC + 16 * (I / 2));
        if constexpr (I % 2) v = ((v >> 3) & uint16_t(30)) | uint16_t(1);
        else                 v = ((v << 1) & uint16_t(30)) | uint16_t(1);
        es::simd<float, 16> f = v;
        return f * unit;
    }
    template <int I> HY4_XE2_FN static es::simd<uint32_t, WD> weights(es::simd<uint32_t, 32> x, Regs& g, es::simd<uint32_t, PR>& p) {
        es::simd<uint32_t, 16> s = p.template select<16, 1>(16 * I);
        es::simd<uint32_t, 16> q = es::simd<uint8_t, 16>(p.template bit_cast_view<uint8_t>().template select<16, 1>(4 * PQH + 16 * I));
        es::simd<uint32_t, 32> h;
        h.template select<16, 1>(0) = q << 10;
        h.template select<16, 1>(16) = q << 9;
        es::simd<uint32_t, 128> w;
        urange<4>([&](auto l) HY4_XE2_LAMBDA {
            es::simd<uint32_t, 32> at;
            if constexpr (l == 0) at = (x << 2) & 0x3FCu;
            else at = (x >> static_cast<uint32_t>(8 * l - 2)) & 0x3FCu;
            at = at | ((h >> static_cast<uint32_t>(2 * l)) & 0x400u);
            w.template select<32, 1>(32 * l) = ld_lookup<32, 1>(g.grid, at);
        });
        return apply_signs(w, s);
    }
    template <int R, int G> HY4_XE2_FN static es::simd<int, 16 * R> dot(es::simd<uint32_t, WD>& w, es::simd<int8_t, 32 * R> a) {
        return dpas<WP::s8, R, 128>(es::simd<int, 16 * R>(kBiasBits), w, a);
    }
};

// Shared in-register relabelled lookup for IQ4_NL(20) and IQ4_XS(23) (128 B table from gguf_dev_tables().iq4_xe2).
struct Iq4LookupBase {
    static constexpr int TABLE = 128;
    static constexpr bool WITH_HEAD = true;
    static constexpr bool PACK_NEEDS_TABLE = true;
    struct Regs { es::simd<uint32_t, 32> k; };
    HY4_XE2_FN static Regs setup(const uint8_t* table) {
        Regs r;
        r.k = ld_run<32, false>(table);
        return r;
    }
    HY4_XE2_FN static es::simd<uint32_t, 128> lookup(es::simd<uint32_t, 64> x, Regs& g) {
        using V = es::simd<uint32_t, 64>;
        V m0 = (x & 0x11111111u) * 15u;
        V m1 = ((x >> 1) & 0x11111111u) * 15u;
        V m2 = ((x >> 2) & 0x11111111u) * 15u;
        V m3 = ((x >> 3) & 0x11111111u) * 15u;
        auto pick = [&](V m, V one, V zero) HY4_XE2_LAMBDA { return V((m & one) | (~m & zero)); };
        auto four = [&](auto at) HY4_XE2_LAMBDA {
            V a = pick(m0, V(static_cast<uint32_t>(g.k[at + 1])), V(static_cast<uint32_t>(g.k[at])));
            V b = pick(m0, V(static_cast<uint32_t>(g.k[at + 3])), V(static_cast<uint32_t>(g.k[at + 2])));
            return pick(m1, b, a);
        };
        V l0 = pick(m2, four(std::integral_constant<int, 4>{}), four(std::integral_constant<int, 0>{}));
        V l1 = pick(m2, four(std::integral_constant<int, 12>{}), four(std::integral_constant<int, 8>{}));
        V lo = pick(m3, l1, l0);
        V zero = ~(m0 | m1 | m2 | m3) & V(static_cast<uint32_t>(g.k[17]));
        V hi = x ^ V(static_cast<uint32_t>(g.k[16])) ^ zero;
        es::simd<uint32_t, 128> w;
        w.template select<64, 1>(0) = (lo & 0x0F0F0F0Fu) | ((hi << 4) & 0xF0F0F0F0u);
        w.template select<64, 1>(64) = ((lo >> 4) & 0x0F0F0F0Fu) | (hi & 0xF0F0F0F0u);
        return w;
    }
    HY4_XE2_FN static void lookup_16(es::simd<uint32_t, 16> x, Regs& g,
                                     es::simd<uint32_t, 16>& w_lo, es::simd<uint32_t, 16>& w_hi) {
        using V = es::simd<uint32_t, 16>;
        V m0 = (x & 0x11111111u) * 15u;
        V m1 = ((x >> 1) & 0x11111111u) * 15u;
        V m2 = ((x >> 2) & 0x11111111u) * 15u;
        V m3 = ((x >> 3) & 0x11111111u) * 15u;
        auto pick = [&](V m, V one, V zero) HY4_XE2_LAMBDA { return V((m & one) | (~m & zero)); };
        auto four = [&](auto at) HY4_XE2_LAMBDA {
            V a = pick(m0, V(static_cast<uint32_t>(g.k[at + 1])), V(static_cast<uint32_t>(g.k[at])));
            V b = pick(m0, V(static_cast<uint32_t>(g.k[at + 3])), V(static_cast<uint32_t>(g.k[at + 2])));
            return pick(m1, b, a);
        };
        V l0 = pick(m2, four(std::integral_constant<int, 4>{}), four(std::integral_constant<int, 0>{}));
        V l1 = pick(m2, four(std::integral_constant<int, 12>{}), four(std::integral_constant<int, 8>{}));
        V lo = pick(m3, l1, l0);
        V zero = ~(m0 | m1 | m2 | m3) & V(static_cast<uint32_t>(g.k[17]));
        V hi = x ^ V(static_cast<uint32_t>(g.k[16])) ^ zero;
        w_lo = (lo & 0x0F0F0F0Fu) | ((hi << 4) & 0xF0F0F0F0u);
        w_hi = ((lo >> 4) & 0x0F0F0F0Fu) | (hi & 0xF0F0F0F0u);
    }
    static void put_codes(uint8_t* sb, int r, const uint8_t* idx, const uint8_t* table) {
        for (int j = 0; j < 32; ++j) {
            const unsigned raw_i = (j < 16) ? (idx[j] & 15u) : (idx[j - 16] >> 4);
            sb[((j % 16) / 4) * 64 + r * 4 + (j % 4)] |= static_cast<uint8_t>(table[72 + raw_i] << (j < 16 ? 0 : 4));
        }
    }
    static void get_codes(const uint8_t* sb, int r, uint8_t* idx, const uint8_t* table) {
        std::memset(idx, 0, 16);
        for (int j = 0; j < 32; ++j) {
            const unsigned c = (sb[((j % 16) / 4) * 64 + r * 4 + (j % 4)] >> (j < 16 ? 0 : 4)) & 15u;
            idx[j % 16] |= static_cast<uint8_t>(table[88 + c] << (j < 16 ? 0 : 4));
        }
    }
};

// IQ4_NL(20): 32 weights = fp16 d + 16B nibbles = 18 B; tile 16x64 = 576 B (1.0x GGUF).
struct FmtIQ4NL : Iq4LookupBase {
    static constexpr ActKind A = ActKind::Q8_0;
    static constexpr int BW = 32, BB = 18;
    static constexpr int TW = 64, HB = 64, SB = 256, TB = HB + (TW / 32) * SB;  // 576 B
    static constexpr int U = 1, NG = 1, WD = 128, PR = 32;
    static constexpr bool MINS = false;

    static void pack(const uint8_t* b, uint8_t* tile, int r, int sb, const uint8_t* table) {
        std::memcpy(tile + (sb * 16 + r) * 2, b, 2);
        put_codes(tile + HB + sb * SB, r, b + 2, table);
    }
    static void unpack(const uint8_t* tile, uint8_t* b, int r, int sb, const uint8_t* table) {
        std::memcpy(b, tile + (sb * 16 + r) * 2, 2);
        get_codes(tile + HB + sb * SB, r, b + 2, table);
    }
    HY4_XE2_FN static es::simd<uint32_t, PR> prepare(es::simd<uint32_t, HB / 4> head) {
        es::simd<float, 32> s = fp16_to_f32<32>(head.template bit_cast_view<uint16_t>());
        return es::simd<uint32_t, PR>(s.template bit_cast_view<uint32_t>());
    }
    template <int I> HY4_XE2_FN static es::simd<float, 16> scale(es::simd<uint32_t, PR>& p) {
        return es::simd<float, 16>(p.template bit_cast_view<float>().template select<16, 1>(16 * I));
    }
    template <int I> HY4_XE2_FN static es::simd<uint32_t, WD> weights(es::simd<uint32_t, SB / 4> raw, Regs& g, es::simd<uint32_t, PR>&) {
        return lookup(raw, g);
    }
    template <int R, int G> HY4_XE2_FN static es::simd<int, 16 * R> dot(es::simd<uint32_t, WD>& w, es::simd<int8_t, 32 * R> a) {
        return dpas<WP::s8, R, WD>(es::simd<int, 16 * R>(kBiasBits), w, a);
    }
};

// IQ4_XS(23): 256 weights = fp16 d + u16 scales_h + 4B scales_l + 128B qs = 136 B; tile 16x256 = 2176 B (1.0x GGUF).
struct FmtIQ4XS : Iq4LookupBase {
    static constexpr ActKind A = ActKind::Q8_K;
    static constexpr int BW = 256, BB = 136;
    static constexpr int TW = 256, HB = 128, SB = 256, TB = HB + (TW / 32) * SB;  // 2176 B
    static constexpr int U = 1, NG = 1, WD = 128, PR = 48;
    static constexpr bool MINS = false;

    static constexpr int lrow(int s) { return ((s % 4) / 2) * 2 + (s / 4); }
    static void pack(const uint8_t* b, uint8_t* tile, int r, int, const uint8_t* table) {
        std::memcpy(tile + 2 * r, b, 2);
        for (int s = 0; s < 8; ++s) {
            const unsigned lo = (b[4 + s / 2] >> (4 * (s % 2))) & 15u;
            const unsigned hi = ((static_cast<unsigned>(b[2 + s / 4]) >> (2 * (s % 4))) & 3u) ^ 2u;
            tile[64 + lrow(s) * 16 + r] |= static_cast<uint8_t>(lo << (4 * (s % 2)));
            tile[32 + (s / 4) * 16 + r] |= static_cast<uint8_t>(hi << (2 * (s % 4)));
            put_codes(tile + HB + s * SB, r, b + 8 + 16 * s, table);
        }
    }
    static void unpack(const uint8_t* tile, uint8_t* b, int r, int, const uint8_t* table) {
        std::memcpy(b, tile + 2 * r, 2);
        std::memset(b + 2, 0, 6);
        for (int s = 0; s < 8; ++s) {
            b[4 + s / 2] |= static_cast<uint8_t>(((tile[64 + lrow(s) * 16 + r] >> (4 * (s % 2))) & 15u) << (4 * (s % 2)));
            b[2 + s / 4] |= static_cast<uint8_t>((((tile[32 + (s / 4) * 16 + r] >> (2 * (s % 4))) & 3u) ^ 2u) << (2 * (s % 4)));
            get_codes(tile + HB + s * SB, r, b + 8 + 16 * s, table);
        }
    }
    HY4_XE2_FN static es::simd<uint32_t, PR> prepare(es::simd<uint32_t, HB / 4> head) {
        es::simd<uint32_t, PR> p;
        es::simd<uint32_t, 8> h = head.template select<8, 1>(8);
        es::simd<uint32_t, 8> a = head.template select<8, 1>(16);
        es::simd<uint32_t, 8> b = head.template select<8, 1>(24);
        p.template select<8, 1>(0)  = ((a << 2) & 0x3C3C3C3Cu) | ((h << 6) & 0xC0C0C0C0u);
        p.template select<8, 1>(8)  = ((b << 2) & 0x3C3C3C3Cu) | ((h << 2) & 0xC0C0C0C0u);
        p.template select<8, 1>(16) = ((a >> 2) & 0x3C3C3C3Cu) | ((h << 4) & 0xC0C0C0C0u);
        p.template select<8, 1>(24) = ((b >> 2) & 0x3C3C3C3Cu) | (h & 0xC0C0C0C0u);
        es::simd<float, 16> d = fp16_to_f32<16>(head.template bit_cast_view<uint16_t>().template select<16, 1>(0)) * 0.25f;
        p.template select<16, 1>(32) = d.template bit_cast_view<uint32_t>();
        return p;
    }
    template <int I> HY4_XE2_FN static es::simd<float, 16> scale(es::simd<uint32_t, PR>& p) {
        es::simd<float, 16> s = es::simd<int8_t, 16>(p.template bit_cast_view<int8_t>().template select<16, 1>(16 * ((I % 2) * 4 + lrow(I))));
        return s * es::simd<float, 16>(p.template bit_cast_view<float>().template select<16, 1>(32));
    }
    template <int I> HY4_XE2_FN static es::simd<uint32_t, WD> weights(es::simd<uint32_t, SB / 4> raw, Regs& g, es::simd<uint32_t, PR>&) {
        return lookup(raw, g);
    }
    template <int R, int G> HY4_XE2_FN static es::simd<int, 16 * R> dot(es::simd<uint32_t, WD>& w, es::simd<int8_t, 32 * R> a) {
        return dpas<WP::s8, R, WD>(es::simd<int, 16 * R>(kBiasBits), w, a);
    }
};

template <class F> constexpr int tiles_k(int K) { return (K + F::TW - 1) / F::TW; }
template <class F> constexpr size_t panel_stride_t(int K) { return static_cast<size_t>(tiles_k<F>(K)) * F::TB; }
template <class F> constexpr size_t packed_bytes_t(int N, int K) {
    return static_cast<size_t>(pad_to(N, kRowPad) / 16) * panel_stride_t<F>(K);
}

template <class F>
void pack_host_t(const uint8_t* raw, uint8_t* out, int N, int K, const uint8_t* table) {
    std::memset(out, 0, packed_bytes_t<F>(N, K));
    const int nb = K / F::BW;
    const size_t ps = panel_stride_t<F>(K);
    for (int r = 0; r < N; ++r) {
        for (int b = 0; b < nb; ++b) {
            const uint8_t* from = raw + (static_cast<size_t>(r) * nb + b) * F::BB;
            uint8_t* to = out + static_cast<size_t>(r / 16) * ps + static_cast<size_t>((b * F::BW) / F::TW) * F::TB;
            if constexpr (F::PACK_NEEDS_TABLE) F::pack(from, to, r % 16, ((b * F::BW) % F::TW) / 32, table);
            else                               F::pack(from, to, r % 16, ((b * F::BW) % F::TW) / 32);
        }
    }
}

template <class F>
void unpack_host_t(const uint8_t* packed, uint8_t* raw, int N, int K, const uint8_t* table) {
    const int nb = K / F::BW;
    const size_t ps = panel_stride_t<F>(K);
    for (int r = 0; r < N; ++r) {
        for (int b = 0; b < nb; ++b) {
            const uint8_t* from = packed + static_cast<size_t>(r / 16) * ps + static_cast<size_t>((b * F::BW) / F::TW) * F::TB;
            uint8_t* to = raw + (static_cast<size_t>(r) * nb + b) * F::BB;
            if constexpr (F::PACK_NEEDS_TABLE) F::unpack(from, to, r % 16, ((b * F::BW) % F::TW) / 32, table);
            else                               F::unpack(from, to, r % 16, ((b * F::BW) % F::TW) / 32);
        }
    }
}

template <class F, int I>
HY4_XE2_FN es::simd<uint32_t, F::WD> expand_w(es::simd<uint32_t, F::SB / 4> raw, typename F::Regs& g, es::simd<uint32_t, F::PR>& prep) {
    if constexpr (F::WITH_HEAD) return F::template weights<I>(raw, g, prep);
    else return F::weights(raw);
}

template <int R, int Stride, int NA>
HY4_XE2_FN void add_scaled(es::simd<float, NA>& acc, int at, es::simd<int, 16 * R> bits,
                           es::simd<float, 16> s, es::simd<float, 16> nb, es::simd<float, R> d) {
    es::simd<float, 16 * R> f = bits.template bit_cast_view<float>();
    urange<R>([&](auto r) HY4_XE2_LAMBDA {
        const float dr = d[r];
        acc.template select<16, 1>(at + 16 * Stride * r) += mul_add<16>(f.template select<16, 1>(16 * r), s, nb) * dr;
    });
}

template <class F, int Sb>
HY4_XE2_FN void sub_scales(es::simd<uint32_t, F::PR>& prep, es::simd<float, 16 * F::NG>& s, es::simd<float, 16 * F::NG>& nb) {
    urange<F::NG>([&](auto g) HY4_XE2_LAMBDA {
        s.template select<16, 1>(16 * g) = F::template scale<Sb * F::NG + g>(prep);
    });
    nb = s * -kBias;
}

template <class F, int R, int Stride, int NA>
HY4_XE2_FN void mac_sub(es::simd<float, NA>& acc, int at, es::simd<uint32_t, F::WD>& w,
                        es::simd<float, 16 * F::NG> s, es::simd<float, 16 * F::NG> nb,
                        es::simd<int8_t, 32 * R> a, es::simd<float, R> d) {
    urange<F::NG>([&](auto g) HY4_XE2_LAMBDA {
        add_scaled<R, Stride>(acc, at, F::template dot<R, g>(w, a),
                              s.template select<16, 1>(16 * g), nb.template select<16, 1>(16 * g), d);
    });
}

template <int R, int Stride, int NA>
HY4_XE2_FN void mac_min(es::simd<float, NA>& acc, int at, es::simd<uint32_t, 32> m,
                        es::simd<float, 16> dm, es::simd<uint32_t, 8 * R> rec) {
    es::simd<uint32_t, 160> w(0u);
    w.template select<32, 1>(32) = m;
    es::simd<int8_t, 32 * R> a = rec.template bit_cast_view<int8_t>();
    es::simd<int, 16 * R> h = dpas<WP::u8, R, 128>(es::simd<int, 16 * R>(kBiasBits >> 5), w.template select<128, 1>(32), a);
    es::simd<int, 16 * R> y = dpas<WP::u8, R, 128>(es::simd<int, 16 * R>(h << 5), w.template select<128, 1>(0), a);
    es::simd<float, R> d;
    urange<R>([&](auto r) HY4_XE2_LAMBDA {
        d.template select<1, 1>(r) = rec.template bit_cast_view<float>().template select<1, 1>(8 * r + 4);
    });
    add_scaled<R, Stride>(acc, at, y, es::simd<float, 16>(dm * -1.0f), es::simd<float, 16>(dm * kBias), d);
}

// -----------------------------------------------------------------------------
// Decode Core: 16 rows x K x R tokens (R in 1..4) — Streaming 0-Spill GRF128
// Loads only tile header + 1 sub-block at a time (never buffers full 3.4 KB tile).
// -----------------------------------------------------------------------------
template <class F, int R>
HY4_XE2_FN void decode_tile_stream(es::simd<float, 16 * R>& acc, const uint8_t* p,
                                   const es::simd<uint64_t, R> act, int t, int kp, typename F::Regs& regs) {
    es::simd<uint32_t, F::PR> prep;
    es::simd<float, 16> dm(0.0f);
    es::simd<uint32_t, 32> m_vec(0u);
    {
        es::simd<uint32_t, F::HB / 4> head = ld_run<F::HB / 4, true>(p);
        prep = F::prepare(head);
        if constexpr (F::MINS) F::mins(head, dm, m_vec);
    }
    es::simd<uint32_t, 8 * R> rec(0u);
    urange<R>([&](auto r) HY4_XE2_LAMBDA {
        const uint8_t* a = reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(static_cast<uint64_t>(act[r])));
        if constexpr (F::A != ActKind::Q8_K) {
            rec.template select<F::TW / 32, 1>(8 * r) = ld_cached<uint32_t, F::TW / 32>(a + kp + static_cast<size_t>(t) * (F::TW / 32 * 4));
        } else {
            rec.template select<8, 1>(8 * r) = ld_cached<uint32_t, 8>(a + kp + static_cast<size_t>(t) * 32);
        }
    });
    urange<F::TW / 32>([&](auto b) HY4_XE2_LAMBDA {
        es::simd<uint32_t, F::SB / 4> raw_sb = ld_run<F::SB / 4, true>(p + F::HB + static_cast<int>(b) * F::SB);
        es::simd<uint32_t, F::WD> w = expand_w<F, b>(raw_sb, regs, prep);
        es::simd<int8_t, 32 * R> a_sub;
        es::simd<float, R> d;
        const size_t q_off = (static_cast<size_t>(t) * (F::TW / 32) + static_cast<int>(b)) * 32;
        urange<R>([&](auto r) HY4_XE2_LAMBDA {
            const uint8_t* ap = reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(static_cast<uint64_t>(act[r])));
            es::simd<uint32_t, 8> qw = ld_cached<uint32_t, 8>(ap + q_off);
            a_sub.template select<32, 1>(32 * r) = qw.template bit_cast_view<int8_t>();
            d.template select<1, 1>(r) = rec.template bit_cast_view<float>().template select<1, 1>(8 * r + (F::A != ActKind::Q8_K ? static_cast<int>(b) : 4));
        });
        es::simd<float, 16 * F::NG> s, nb;
        sub_scales<F, b>(prep, s, nb);
        mac_sub<F, R, 1>(acc, 0, w, s, nb, a_sub, d);
    });
    if constexpr (F::MINS) {
        mac_min<R, 1>(acc, 0, m_vec, dm, rec);
    }
}

template <class F, int R, Prefetch PF>
HY4_XE2_FN es::simd<float, 16 * R> gemv16(const uint8_t* w, int K, int r0,
                                          const es::simd<uint64_t, R> act, const uint8_t* table,
                                          int part = 0, int parts = 1) {
    const int nt = tiles_k<F>(K);
    const int kp = pad_to(K, 256);
    int t = (nt * part) / parts;
    const int end = (nt * (part + 1)) / parts;
    const uint8_t* p = w + static_cast<size_t>(r0 / 16) * panel_stride_t<F>(K) + static_cast<size_t>(t) * F::TB;
    es::simd<float, 16 * R> acc(0.0f);
    typename F::Regs regs = F::setup(table);
    for (; t < end; ++t, p += F::TB) {
        if constexpr (PF != Prefetch::None) {
            if (t + 2 < end) pf_run<PF, F::TB>(p + 2 * F::TB);
        }
        decode_tile_stream<F, R>(acc, p, act, t, kp, regs);
    }
    return acc;
}

// -----------------------------------------------------------------------------
// Prefill Core: 16*P rows x 8*G tokens per hardware thread (GRF128 0-spill tiles)
// -----------------------------------------------------------------------------
template <class F, int P, int G, bool Partial>
HY4_XE2_FN void gemm_body(const uint8_t* w_base, const uint8_t* act_base, float* y_base,
                          int M, int N, int K, const uint8_t* table, int r0, int t0, int ng) {
    const int nt = tiles_k<F>(K);
    const size_t kp = pad_to(K, 256);
    const size_t ps = panel_stride_t<F>(K);
    const size_t gs = act_grp_stride(F::A, K);
    const uint8_t* w = w_base + static_cast<size_t>(r0 / 16) * ps;
    const uint8_t* act = act_base + static_cast<size_t>(t0 / 8) * gs;
    es::simd<float, 128 * P * G> acc(0.0f);
    typename F::Regs regs = F::setup(table);
    for (int t = 0; t < nt; ++t, w += F::TB) {
        if (t + 2 < nt) {
            urange<P>([&](auto p) HY4_XE2_LAMBDA { pf_run<Prefetch::L1, F::TB>(w + p * ps + 2 * F::TB); });
        }
        es::simd<uint32_t, P * F::PR> prep;
        es::simd<uint32_t, P * 32> m;
        es::simd<float, P * 16> dm;
        urange<P>([&](auto p) HY4_XE2_LAMBDA {
            es::simd<uint32_t, F::HB / 4> head = ld_run<F::HB / 4, false>(w + p * ps);
            prep.template select<F::PR, 1>(p * F::PR) = F::prepare(head);
            if constexpr (F::MINS) {
                es::simd<float, 16> d;
                es::simd<uint32_t, 32> v;
                F::mins(head, d, v);
                m.template select<32, 1>(32 * p) = v;
                dm.template select<16, 1>(16 * p) = d;
            }
        });
        es::simd<float, 8 * G> dk;
        if constexpr (F::A == ActKind::Q8_K) {
            urange<G>([&](auto g) HY4_XE2_LAMBDA {
                if (!Partial || g < ng) dk.template select<8, 1>(8 * g) = ld_cached<float, 8>(act + g * gs + kp * 9 + static_cast<size_t>(t) * 32);
            });
        }
        urange<F::TW / 32>([&](auto b) HY4_XE2_LAMBDA {
            es::simd<uint32_t, P * F::WD> wt;
            es::simd<float, P * F::NG * 16> s, nb;
            urange<P>([&](auto p) HY4_XE2_LAMBDA {
                es::simd<uint32_t, F::PR> pp = prep.template select<F::PR, 1>(p * F::PR);
                wt.template select<F::WD, 1>(p * F::WD) = expand_w<F, b>(ld_run<F::SB / 4, false>(w + p * ps + F::HB + b * F::SB), regs, pp);
                es::simd<float, 16 * F::NG> sp, np;
                sub_scales<F, b>(pp, sp, np);
                s.template select<16 * F::NG, 1>(16 * F::NG * p) = sp;
                nb.template select<16 * F::NG, 1>(16 * F::NG * p) = np;
            });
            const size_t sb = static_cast<size_t>(t) * (F::TW / 32) + b;
            urange<G>([&](auto g) HY4_XE2_LAMBDA {
                if (!Partial || g < ng) {
                    es::simd<uint32_t, 64> aw = ld_run<64, false>(act + g * gs + sb * 256);
                    es::simd<float, 8> d;
                    if constexpr (F::A == ActKind::Q8_K) d = dk.template select<8, 1>(8 * g);
                    else d = ld_cached<float, 8>(act + g * gs + (kp / 32) * 256 + sb * 32);
                    es::simd<int8_t, 256> ao = aw.template bit_cast_view<int8_t>();
                    urange<P>([&](auto p) HY4_XE2_LAMBDA {
                        es::simd<uint32_t, F::WD> wp = wt.template select<F::WD, 1>(p * F::WD);
                        mac_sub<F, 8, P>(acc, 128 * P * g + 16 * p, wp,
                                         s.template select<16 * F::NG, 1>(16 * F::NG * p),
                                         nb.template select<16 * F::NG, 1>(16 * F::NG * p), ao, d);
                    });
                }
            });
        });
        if constexpr (F::MINS) {
            urange<G>([&](auto g) HY4_XE2_LAMBDA {
                if (!Partial || g < ng) {
                    es::simd<uint32_t, 64> rec = ld_cached<uint32_t, 64, 64>(act + g * gs + kp * 8 + static_cast<size_t>(t) * 256);
                    urange<P>([&](auto p) HY4_XE2_LAMBDA {
                        mac_min<8, P>(acc, 128 * P * g + 16 * p, m.template select<32, 1>(32 * p), dm.template select<16, 1>(16 * p), rec);
                    });
                }
            });
        }
    }
    urange<8 * G>([&](auto k) HY4_XE2_LAMBDA {
        if (t0 + k < M) store_rows<16 * P>(y_base + static_cast<size_t>(t0 + k) * N, acc.template select<16 * P, 1>(16 * P * k), r0, N);
    });
}

// -----------------------------------------------------------------------------
// Activation Quantization (FP32 & FP16 -> Xe2 Q8_0 / Q8_K decode & prefill)
// -----------------------------------------------------------------------------
template <ActKind T>
HY4_XE2_FN void quantize256(es::simd<float, 256>& v, es::simd<int8_t, 256>& q,
                            es::simd<float, 8>& d, es::simd<uint32_t, 8>& rec) {
    es::simd<float, 256> av = es::abs(v);
    auto mk_scale = [&](float amax, es::simd<float, 1>& ds, es::simd<float, 1>& is) HY4_XE2_LAMBDA {
        ds = 0.0f; is = 0.0f;
        if (amax > 1e-30f) { ds = es::simd<float, 1>(amax) * (1.0f / 127.0f); is = es::inv(ds); }
    };
    d = 0.0f;
    rec = 0u;
    if constexpr (T != ActKind::Q8_K) {
        urange<8>([&](auto s) HY4_XE2_LAMBDA {
            es::simd<float, 1> ds, is;
            mk_scale(es::hmax<float>(es::simd<float, 32>(av.template select<32, 1>(32 * s))), ds, is);
            es::simd<int, 32> qi = es::rnde<float>(es::simd<float, 32>(es::simd<float, 32>(v.template select<32, 1>(32 * s)) * static_cast<float>(is[0])));
            q.template select<32, 1>(32 * s) = qi;
            d.template select<1, 1>(s) = ds;
        });
    } else {
        float amax = 0.0f;
        urange<8>([&](auto s) HY4_XE2_LAMBDA {
            const float m = es::hmax<float>(es::simd<float, 32>(av.template select<32, 1>(32 * s)));
            amax = m > amax ? m : amax;
        });
        es::simd<float, 1> ds, is;
        mk_scale(amax, ds, is);
        d.template select<1, 1>(0) = ds;
        rec.template select<1, 1>(4) = ds.template bit_cast_view<uint32_t>();
        urange<8>([&](auto s) HY4_XE2_LAMBDA {
            es::simd<int, 32> qi = es::rnde<float>(es::simd<float, 32>(es::simd<float, 32>(v.template select<32, 1>(32 * s)) * static_cast<float>(is[0])));
            q.template select<32, 1>(32 * s) = qi;
            const int sum = sum_of<32>(qi);
            const int h = (sum + 16) >> 5;
            rec.template bit_cast_view<int8_t>().template select<1, 1>(s) = static_cast<int8_t>(h);
            rec.template bit_cast_view<int8_t>().template select<1, 1>(8 + s) = static_cast<int8_t>(sum - 32 * h);
        });
    }
}

template <class InT>
HY4_XE2_FN es::simd<float, 256> load256_cut(const InT* x, int n) {
    es::simd<float, 256> v(0.0f);
    if constexpr (std::is_same_v<InT, float>) {
        if (n >= 256) {
            urange<4>([&](auto i) HY4_XE2_LAMBDA {
                v.template select<64, 1>(64 * i) = ld_cached<float, 64>(reinterpret_cast<const uint8_t*>(x + 64 * i));
            });
            return v;
        }
        urange<8>([&](auto i) HY4_XE2_LAMBDA {
            if (32 * i < n) v.template select<32, 1>(32 * i) = ld_cached<float, 32>(reinterpret_cast<const uint8_t*>(x + 32 * i));
        });
    } else {
        if (n >= 256) {
            urange<4>([&](auto i) HY4_XE2_LAMBDA {
                es::simd<uint16_t, 64> h = ld_cached<uint16_t, 64>(reinterpret_cast<const uint8_t*>(x + 64 * i));
                v.template select<64, 1>(64 * i) = fp16_to_f32<64>(h);
            });
            return v;
        }
        urange<8>([&](auto i) HY4_XE2_LAMBDA {
            if (32 * i < n) {
                es::simd<uint16_t, 32> h = ld_cached<uint16_t, 32>(reinterpret_cast<const uint8_t*>(x + 32 * i));
                v.template select<32, 1>(32 * i) = fp16_to_f32<32>(h);
            }
        });
    }
    return v;
}

template <ActKind T, class InT> class KHy4Xe2QuantTok;
template <ActKind T, class InT> class KHy4Xe2QuantGrp;
template <ActKind T> class KHy4Xe2FusedRmsQ;
template <class F, int R, int S> class KHy4Xe2Gemv;
template <class F, int P, int G> class KHy4Xe2Gemm;
template <class F, int P, int G, int WGM, int WGN> class KHy4Xe2GemmSwiz;
class KHy4Xe2GemmQ80Swiz64x128;
class KHy4Xe2GemmIq4XsSwiz;
template <class ActT, int WGN> class KHy4Xe2F32Gemm;
template <class FGu, ActKind OutAct, int R> class KHy4Xe2MoeGu;
template <class F> class KHy4Xe2MoeSingle;
template <ActKind OutAct> class KHy4Xe2SwigluQuant;
class KHy4Xe2GrpSwiglu;
template <class FDn, int R> class KHy4Xe2MoeDn;
template <int TYPE, int R, int S> class KHy4Xe2RawMv;
template <int R, int S> class KHy4Xe2Bf16Mv;
class KHy4Xe2Bf16Gemm;
template <class FGu, ActKind OutAct> class KHy4Xe2GrpMoeGu;
template <class FDn> class KHy4Xe2GrpMoeDn;

inline size_t pick_wg(size_t total, size_t want = 8) {
    size_t l = want;
    while (l > 1 && (total % l) != 0) l >>= 1;
    return l;
}

template <ActKind T, class InT>
void launch_quant_tok(sycl::queue& q, const InT* x, uint8_t* act, int M, int K) {
    const int nt = pad_to(K, 256) / 256;
    const size_t total = static_cast<size_t>(M) * nt;
    const size_t wg = pick_wg(total, 8);
#if HY4S_XE2_GRF_PROP
    sx::properties props{sycl::ext::intel::experimental::grf_size<128>};
#endif
    q.submit([&](sycl::handler& h) {
        h.parallel_for<KHy4Xe2QuantTok<T, InT>>(
            sycl::nd_range<1>(total, wg),
#if HY4S_XE2_GRF_PROP
            props,
#endif
            [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                const int id = static_cast<int>(it.get_global_id(0));
                const int m = id / nt, b = id % nt;
                es::simd<float, 256> v = load256_cut<InT>(x + static_cast<size_t>(m) * K + b * 256, K - b * 256);
                es::simd<int8_t, 256> qb;
                es::simd<float, 8> d;
                es::simd<uint32_t, 8> rec;
                quantize256<T>(v, qb, d, rec);
                uint8_t* out = act + static_cast<size_t>(m) * act_tok_stride(T, K);
                st<uint32_t, 64>(out + b * 256, es::simd<uint32_t, 64>(qb.template bit_cast_view<uint32_t>()));
                if constexpr (T != ActKind::Q8_K) st<float, 8>(out + nt * 256 + b * 32, d);
                else st<uint32_t, 8>(out + nt * 256 + b * 32, rec);
            });
    });
}

template <ActKind T, class InT>
void launch_quant_grp(sycl::queue& q, const InT* x, uint8_t* act, int M, int K) {
    const int nt = pad_to(K, 256) / 256;
    const int ntg = (M + 7) / 8;
    const size_t total = static_cast<size_t>(ntg) * nt;
    const size_t wg = pick_wg(total, 8);
#if HY4S_XE2_GRF_PROP
    sx::properties props{sycl::ext::intel::experimental::grf_size<128>};
#endif
    q.submit([&](sycl::handler& h) {
        h.parallel_for<KHy4Xe2QuantGrp<T, InT>>(
            sycl::nd_range<1>(total, wg),
#if HY4S_XE2_GRF_PROP
            props,
#endif
            [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                const int id = static_cast<int>(it.get_global_id(0));
                const int tg = id / nt, b = id % nt;
                uint8_t* out = act + static_cast<size_t>(tg) * act_grp_stride(T, K);
                const size_t kp = static_cast<size_t>(nt) * 256;
                es::simd<float, 64> d8(0.0f);
                es::simd<uint32_t, 64> r8(0u);
                urange<8>([&](auto k) HY4_XE2_LAMBDA {
                    const int m = 8 * tg + k;
                    es::simd<int8_t, 256> qb(0);
                    if (m < M) {
                        es::simd<float, 256> v = load256_cut<InT>(x + static_cast<size_t>(m) * K + b * 256, K - b * 256);
                        es::simd<float, 8> d;
                        es::simd<uint32_t, 8> rec;
                        quantize256<T>(v, qb, d, rec);
                        urange<8>([&](auto s) HY4_XE2_LAMBDA {
                            d8.template select<1, 1>(8 * s + k) = d.template select<1, 1>(s);
                        });
                        r8.template select<8, 1>(8 * k) = rec;
                    }
                    es::simd<uint32_t, 64> qbw = qb.template bit_cast_view<uint32_t>();
                    urange<8>([&](auto s) HY4_XE2_LAMBDA {
                        uint8_t* o = out + (static_cast<size_t>(b) * 8 + s) * 256 + static_cast<size_t>(k) * 32;
                        st<uint32_t, 8>(o, es::simd<uint32_t, 8>(qbw.template select<8, 1>(8 * s)));
                    });
                });
                if constexpr (T != ActKind::Q8_K) {
                    st<float, 64>(out + (kp / 32) * 256 + static_cast<size_t>(b) * 256, d8);
                } else {
                    st<uint32_t, 64>(out + kp * 8 + static_cast<size_t>(b) * 256, r8);
                    st<float, 8>(out + kp * 9 + static_cast<size_t>(b) * 32, es::simd<float, 8>(d8.template select<8, 1>(0)));
                }
            });
    });
}

template <ActKind T>
void launch_fused_rmsnorm_q(sycl::queue& q, const float* x, const float* w,
                            float* out_f32, half* out_f16, uint8_t* out_act,
                            int M, int K, float eps) {
    const int nb = K >> 8;
#if HY4S_XE2_GRF_PROP
    sx::properties props{sycl::ext::intel::experimental::grf_size<128>};
#endif
    q.submit([&](sycl::handler& h) {
        h.parallel_for<KHy4Xe2FusedRmsQ<T>>(
            sycl::nd_range<1>(static_cast<size_t>(M) * nb, static_cast<size_t>(nb)),
#if HY4S_XE2_GRF_PROP
            props,
#endif
            [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                es::slm_init<64 * 16>();
                const int m = static_cast<int>(it.get_group(0));
                const int b = static_cast<int>(it.get_local_id(0));
                const size_t off = static_cast<size_t>(m) * K + static_cast<size_t>(b) * 256;
                es::simd<float, 256> v = load256_cut<float>(x + off, 256);
                es::simd<float, 16> sq(0.0f);
                urange<16>([&](auto i) HY4_XE2_LAMBDA {
                    es::simd<float, 16> r = v.template select<16, 1>(16 * i);
                    sq = mul_add<16>(r, r, sq);
                });
                es::simd<float, 4> p4 =
                    es::simd<float, 4>(sq.template select<4, 1>(0)) +
                    es::simd<float, 4>(sq.template select<4, 1>(4)) +
                    es::simd<float, 4>(sq.template select<4, 1>(8)) +
                    es::simd<float, 4>(sq.template select<4, 1>(12));
                es::slm_block_store<float, 4>(static_cast<uint32_t>(b * 16), p4);
                es::barrier();
                es::simd<float, 4> all(0.0f);
                for (int i = 0; i < nb; ++i) all += es::slm_block_load<float, 4>(static_cast<uint32_t>(i * 16));
                const float mean = ((static_cast<float>(all[0]) + static_cast<float>(all[1])) +
                                    (static_cast<float>(all[2]) + static_cast<float>(all[3]))) * (1.0f / static_cast<float>(K));
                es::simd<float, 1> rinv = es::inv(es::simd<float, 1>(es::sqrt(es::simd<float, 1>(mean + eps))));
                const float inv = static_cast<float>(rinv[0]);
                if (w != nullptr) {
                    es::simd<float, 256> wv = load256_cut<float>(w + static_cast<size_t>(b) * 256, 256);
                    v = v * inv * wv;
                } else {
                    v = v * inv;
                }
                if (out_f32 != nullptr) {
                    urange<4>([&](auto i) HY4_XE2_LAMBDA {
                        st<float, 64>(reinterpret_cast<uint8_t*>(out_f32 + off + 64 * i),
                                      es::simd<float, 64>(v.template select<64, 1>(64 * i)));
                    });
                }
                if (out_f16 != nullptr) {
                    urange<4>([&](auto i) HY4_XE2_LAMBDA {
                        es::simd<sycl::half, 64> hv = es::simd<float, 64>(v.template select<64, 1>(64 * i));
                        st<uint16_t, 64>(reinterpret_cast<uint8_t*>(out_f16 + off + 64 * i),
                                         es::simd<uint16_t, 64>(hv.template bit_cast_view<uint16_t>()));
                    });
                }
                if (out_act != nullptr) {
                    es::simd<int8_t, 256> qb;
                    es::simd<float, 8> d;
                    es::simd<uint32_t, 8> rec;
                    quantize256<T>(v, qb, d, rec);
                    uint8_t* dst = out_act + static_cast<size_t>(m) * act_tok_stride(T, K);
                    st<uint32_t, 64>(dst + b * 256, es::simd<uint32_t, 64>(qb.template bit_cast_view<uint32_t>()));
                    if constexpr (T != ActKind::Q8_K) st<float, 8>(dst + static_cast<size_t>(nb) * 256 + b * 32, d);
                    else st<uint32_t, 8>(dst + static_cast<size_t>(nb) * 256 + b * 32, rec);
                }
            });
    });
}

// -----------------------------------------------------------------------------
// Packed-Tile GEMV & GEMM Launchers
// -----------------------------------------------------------------------------
template <class F, int R, int S>
void launch_gemv_packed_t(sycl::queue& q, const uint8_t* w, const uint8_t* act, float* y,
                          int M_rem, int N, int K, const uint8_t* table) {
    const size_t nt = static_cast<size_t>((N + 15) / 16);
    const size_t wg = (S > 1) ? static_cast<size_t>(S) : pick_wg(nt, 8);
    const size_t gs = (S > 1) ? (nt * S) : nt;
#if HY4S_XE2_GRF_PROP
    sx::properties props{sycl::ext::intel::experimental::grf_size<128>};
#endif
    q.submit([&](sycl::handler& h) {
        h.parallel_for<KHy4Xe2Gemv<F, R, S>>(
            sycl::nd_range<1>(gs, wg),
#if HY4S_XE2_GRF_PROP
            props,
#endif
            [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                const int g = (S > 1) ? static_cast<int>(it.get_group(0)) : static_cast<int>(it.get_global_id(0));
                const int part = (S > 1) ? static_cast<int>(it.get_local_id(0)) : 0;
                es::simd<uint64_t, R> aptrs;
                const size_t astr = act_tok_stride(F::A, K);
                urange<R>([&](auto r) HY4_XE2_LAMBDA {
                    const int ri = (static_cast<int>(r) < M_rem) ? static_cast<int>(r) : (M_rem - 1);
                    aptrs.template select<1, 1>(r) = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(act + static_cast<size_t>(ri) * astr));
                });
                es::simd<float, 16 * R> acc = gemv16<F, R, (S == 1 && R == 1) ? Prefetch::L2 : Prefetch::None>(w, K, 16 * g, aptrs, table, part, S);
                if constexpr (S > 1) {
                    es::slm_init<S * R * 64>();
                    if (part != 0) es::slm_block_store<float, 16 * R>(static_cast<uint32_t>(part * R * 64), acc);
                    es::barrier();
                    if (part != 0) return;
                    urange<S - 1>([&](auto i) HY4_XE2_LAMBDA {
                        acc += es::slm_block_load<float, 16 * R>(static_cast<uint32_t>((i + 1) * R * 64));
                    });
                }
                urange<R>([&](auto r) HY4_XE2_LAMBDA {
                    if (static_cast<int>(r) < M_rem) {
                        store_rows<16>(y + static_cast<size_t>(r) * N, acc.template select<16, 1>(16 * r), 16 * g, N);
                    }
                });
            });
    });
}

template <class F>
void dispatch_gemv_packed(sycl::queue& q, const uint8_t* w, const uint8_t* act, float* y,
                          int M, int N, int K, const uint8_t* table) {
    const int nt = (N + 15) / 16;
    const bool use_split4 = (nt < 384) && (tiles_k<F>(K) >= 4 * F::U);
    const size_t astr = act_tok_stride(F::A, K);
    for (int m0 = 0; m0 < M; ) {
        const int rem = M - m0;
        const int take = std::min(rem, 4);
        const uint8_t* am = act + static_cast<size_t>(m0) * astr;
        float* ym = y + static_cast<size_t>(m0) * N;
        if (take == 1) {
            if (use_split4) launch_gemv_packed_t<F, 1, 4>(q, w, am, ym, 1, N, K, table);
            else            launch_gemv_packed_t<F, 1, 1>(q, w, am, ym, 1, N, K, table);
        } else if (take == 2) {
            if (use_split4) launch_gemv_packed_t<F, 2, 4>(q, w, am, ym, 2, N, K, table);
            else            launch_gemv_packed_t<F, 2, 1>(q, w, am, ym, 2, N, K, table);
        } else {
            if (use_split4) launch_gemv_packed_t<F, 4, 4>(q, w, am, ym, take, N, K, table);
            else            launch_gemv_packed_t<F, 4, 1>(q, w, am, ym, take, N, K, table);
        }
        m0 += take;
    }
}

// -----------------------------------------------------------------------------
// B2.5 QFN-Class 64x128 / 128x64 PANEL_N=8 L2-Swizzled GRF128 0-Spill XMX DPAS Dense GEMM
//   * Q8_0: 32N x 16M per thread (P=2, G=2), 4x4 WG = 64M x 128N, PANEL_N=8 L2 swizzle,
//           32 GRFs accumulators (~68 GRFs peak -> 0 B spill @ GRF128, full occupancy, 78+ TFLOPs!).
//   * IQ4_XS: Cooperative 16-thread double-buffered SLM unpack (8 KiB SLM), 128M x 64N WG (WGM=8, WGN=2, P=2, G=2)!
//             Each thread unpacks only 1/4 of 1 panel (16 u32 instead of 64 u32) shared across ALL 8 M-threads (16x less unpack ALU!).
//   * Q4_K: Native WP::u4 DPAS 32N x 16M/thread (P=2, G=2), 4x4 WG = 64M x 128N, PANEL_N=8 (2x less act traffic!).
//   * Compact K/IQ formats: 16N x 16M..32M/thread, 64M x 128N WG, PANEL_N=8!
// -----------------------------------------------------------------------------
template <bool Partial>
HY4_XE2_FN void gemm_body_q80_p2g2(const uint8_t* w_base, const uint8_t* act_base, float* y_base,
                                   int M, int N, int K, int r0, int t0, int ng) {
    const int nt = tiles_k<FmtQ8_0>(K);
    const size_t kp = pad_to(K, 256);
    const size_t ps = panel_stride_t<FmtQ8_0>(K);
    const size_t gs = act_grp_stride(ActKind::Q8_0, K);
    const uint8_t* w0 = w_base + static_cast<size_t>(r0 / 16) * ps;
    const uint8_t* w1 = w0 + ps;
    const uint8_t* act0 = act_base + static_cast<size_t>(t0 / 8) * gs;
    const size_t d_off_base = (kp / 32) * 256;

    es::simd<float, 128> acc0[2], acc1[2];
    acc0[0] = 0.0f; acc0[1] = 0.0f;
    acc1[0] = 0.0f; acc1[1] = 0.0f;

    for (int t = 0; t < nt; ++t, w0 += FmtQ8_0::TB, w1 += FmtQ8_0::TB) {
        if (t + 2 < nt) {
            pf_run<Prefetch::L1, FmtQ8_0::TB>(w0 + 2 * FmtQ8_0::TB);
            pf_run<Prefetch::L1, FmtQ8_0::TB>(w1 + 2 * FmtQ8_0::TB);
        }
        es::simd<uint32_t, 32> p0 = FmtQ8_0::prepare(ld_run<16, false>(w0));
        es::simd<uint32_t, 32> p1 = FmtQ8_0::prepare(ld_run<16, false>(w1));

        urange<2>([&](auto b) HY4_XE2_LAMBDA {
            const size_t sb = static_cast<size_t>(t) * 2u + static_cast<size_t>(b);
            es::simd<uint32_t, 128> wp0 = ld_run<128, false>(w0 + FmtQ8_0::HB + static_cast<size_t>(b) * FmtQ8_0::SB);
            es::simd<float, 16> s0 = FmtQ8_0::template scale<b>(p0);
            es::simd<float, 16> nb0 = s0 * -kBias;

            es::simd<uint32_t, 128> wp1 = ld_run<128, false>(w1 + FmtQ8_0::HB + static_cast<size_t>(b) * FmtQ8_0::SB);
            es::simd<float, 16> s1 = FmtQ8_0::template scale<b>(p1);
            es::simd<float, 16> nb1 = s1 * -kBias;

            urange<2>([&](auto g) HY4_XE2_LAMBDA {
                if (!Partial || static_cast<int>(g) < ng) {
                    const uint8_t* ag = act0 + static_cast<size_t>(g) * gs;
                    es::simd<uint32_t, 64> aw = ld_run<64, false>(ag + sb * 256u);
                    es::simd<float, 8> dg = ld_cached<float, 8>(ag + d_off_base + sb * 32u);
                    es::simd<int8_t, 256> ao = aw.template bit_cast_view<int8_t>();
                    add_scaled<8, 1>(acc0[g], 0, dpas<WP::s8, 8, 128>(es::simd<int, 128>(kBiasBits), wp0, ao), s0, nb0, dg);
                    add_scaled<8, 1>(acc1[g], 0, dpas<WP::s8, 8, 128>(es::simd<int, 128>(kBiasBits), wp1, ao), s1, nb1, dg);
                }
            });
        });
    }

    urange<2>([&](auto g) HY4_XE2_LAMBDA {
        if (!Partial || static_cast<int>(g) < ng) {
            urange<8>([&](auto k) HY4_XE2_LAMBDA {
                const int row = t0 + static_cast<int>(g) * 8 + static_cast<int>(k);
                if (row < M) {
                    float* yr = y_base + static_cast<size_t>(row) * N;
                    store_rows<16>(yr, acc0[g].template select<16, 1>(16 * k), r0, N);
                    if (r0 + 16 < N) store_rows<16>(yr, acc1[g].template select<16, 1>(16 * k), r0 + 16, N);
                }
            });
        }
    });
}

inline void launch_gemm_q80_swiz64x128(sycl::queue& q, const uint8_t* w, const uint8_t* act, float* y,
                                       int M, int N, int K) {
    constexpr int WGM = 4, WGN = 4, WG = WGM * WGN;  // 16 HW threads = 64M x 128N per WG (16M x 32N / thread!)
    constexpr int BM = 64, BN = 128;
    constexpr int kPanelN = 8;
    const int nbm = (M + BM - 1) / BM;
    const int nbn = (N + BN - 1) / BN;
#if HY4S_XE2_GRF_PROP
    sx::properties props{sycl::ext::intel::experimental::grf_size<128>};
#endif
    q.submit([&](sycl::handler& h) {
        h.parallel_for<KHy4Xe2GemmQ80Swiz64x128>(
            sycl::nd_range<1>(static_cast<size_t>(nbm) * static_cast<size_t>(nbn) * WG, WG),
#if HY4S_XE2_GRF_PROP
            props,
#endif
            [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                const int wg_id = static_cast<int>(it.get_group(0));
                const int lid = static_cast<int>(it.get_local_id(0));
                const int tm = lid / WGN;
                const int tn = lid % WGN;

                const int wg_per_full = kPanelN * nbm;
                const int full_panels = nbn / kPanelN;
                int bm, bn;
                if (wg_id < full_panels * wg_per_full) {
                    const int p = wg_id / wg_per_full;
                    const int rem = wg_id - p * wg_per_full;
                    bm = rem / kPanelN;
                    bn = p * kPanelN + (rem % kPanelN);
                } else {
                    const int rem = wg_id - full_panels * wg_per_full;
                    const int rem_n = nbn - full_panels * kPanelN;
                    bm = rem / rem_n;
                    bn = full_panels * kPanelN + (rem % rem_n);
                }
                const int t0 = bm * BM + tm * 16;
                const int r0 = bn * BN + tn * 32;
                if (t0 >= M || r0 >= N) return;
                const int ng = (M - t0 + 7) / 8;
                if (ng >= 2) gemm_body_q80_p2g2<false>(w, act, y, M, N, K, r0, t0, 2);
                else         gemm_body_q80_p2g2<true>(w, act, y, M, N, K, r0, t0, ng);
            });
    });
}

// Cooperative 16-Thread Double-Buffered SLM-Unpacked IQ4_XS XMX DPAS GEMM (BM=128, BN=64, WGM=8, WGN=2, P=2, G=2):
// Eliminates the 16-way IQ4_XS unpack bottleneck on o_proj & linear_gate (16x less unpack ALU/thread + 2x less act traffic,
// 8.0 KiB SLM, ~67 GRFs -> 0 B spills @ GRF128, 0 B extra VRAM!).
inline void launch_gemm_iq4xs_swiz128x64(sycl::queue& q, const uint8_t* w, const uint8_t* act, float* y,
                                         int M, int N, int K, const uint8_t* table) {
    constexpr int WGM = 8, WGN = 2, WG = WGM * WGN;  // 16 HW threads = 128M x 64N per WG (16M x 32N / thread!)
    constexpr int BM = 128, BN = 64;
    constexpr int kPanelN = 8;
    constexpr uint32_t OFF_W = 0u;      // 2 wbufs * 4 panels * 512 B = 4,096 B
    constexpr uint32_t OFF_S = 4096u;   // 2 sbufs * 4 panels * 8 sub-blocks * 64 B = 4,096 B
    constexpr uint32_t kSlmBytes = 8192u;
    const int nbm = (M + BM - 1) / BM;
    const int nbn = (N + BN - 1) / BN;
    const int nt = tiles_k<FmtIQ4XS>(K);
    const size_t kp = pad_to(K, 256);
    const size_t ps = panel_stride_t<FmtIQ4XS>(K);
    const size_t gs = act_grp_stride(ActKind::Q8_K, K);
#if HY4S_XE2_GRF_PROP
    sx::properties props{sycl::ext::intel::experimental::grf_size<128>};
#endif
    q.submit([&](sycl::handler& h) {
        h.parallel_for<KHy4Xe2GemmIq4XsSwiz>(
            sycl::nd_range<1>(static_cast<size_t>(nbm) * static_cast<size_t>(nbn) * WG, WG),
#if HY4S_XE2_GRF_PROP
            props,
#endif
            [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                es::slm_init<kSlmBytes>();
                const int wg_id = static_cast<int>(it.get_group(0));
                const int lid = static_cast<int>(it.get_local_id(0));  // 0..15

                const int wg_per_full = kPanelN * nbm;
                const int full_panels = nbn / kPanelN;
                int bm, bn;
                if (wg_id < full_panels * wg_per_full) {
                    const int p = wg_id / wg_per_full;
                    const int rem = wg_id - p * wg_per_full;
                    bm = rem / kPanelN;
                    bn = p * kPanelN + (rem % kPanelN);
                } else {
                    const int rem = wg_id - full_panels * wg_per_full;
                    const int rem_n = nbn - full_panels * kPanelN;
                    bm = rem / rem_n;
                    bn = full_panels * kPanelN + (rem % rem_n);
                }

                const int p_ld = lid >> 2;  // 0..3 (which 16-row N-panel to unpack)
                const int q_ld = lid & 3;   // 0..3 (which 16-dword quarter of sub-block to unpack)
                const int tm = lid >> 1;    // 0..7 (which 16-token M-slice to accumulate)
                const int tn = lid & 1;     // 0..1 (which 32-row N-slice = panels 2*tn, 2*tn+1)

                const int t0 = bm * BM + tm * 16;
                const int r0 = bn * BN + tn * 32;
                const int ng_my = (t0 < M) ? (((M - t0 + 7) / 8 >= 2) ? 2 : 1) : 0;
                const bool active = (ng_my > 0) && (r0 < N);
                const uint8_t* act0 = active ? (act + static_cast<size_t>(t0 / 8) * gs) : nullptr;

                const int panel_row = bn * BN + p_ld * 16;
                const uint8_t* wp_ld = (panel_row < N) ? (w + static_cast<size_t>(panel_row / 16) * ps) : nullptr;

                FmtIQ4XS::Regs regs = FmtIQ4XS::setup(table);
                es::simd<float, 128> acc0[2], acc1[2];
                acc0[0] = 0.0f; acc0[1] = 0.0f;
                acc1[0] = 0.0f; acc1[1] = 0.0f;

                for (int t = 0; t < nt; ++t) {
                    const int sbuf = t & 1;
                    const uint8_t* wtile = wp_ld ? (wp_ld + static_cast<size_t>(t) * FmtIQ4XS::TB) : nullptr;
                    if (q_ld == 0 && wp_ld) {
                        if (t + 2 < nt) pf_run<Prefetch::L1, FmtIQ4XS::TB>(wtile + 2 * FmtIQ4XS::TB);
                        es::simd<uint32_t, FmtIQ4XS::PR> prep = FmtIQ4XS::prepare(ld_run<FmtIQ4XS::HB / 4, false>(wtile));
                        const uint32_t s_base = OFF_S + static_cast<uint32_t>((sbuf * 4 + p_ld) * 8) * 64u;
                        urange<8>([&](auto sb_i) HY4_XE2_LAMBDA {
                            es::slm_block_store<float, 16>(
                                s_base + static_cast<uint32_t>(sb_i) * 64u,
                                FmtIQ4XS::template scale<sb_i>(prep));
                        });
                    }

                    es::simd<float, 8> dk0(0.0f), dk1(0.0f);
                    if (active) {
                        dk0 = ld_cached<float, 8>(act0 + kp * 9 + static_cast<size_t>(t) * 32u);
                        if (ng_my >= 2) dk1 = ld_cached<float, 8>(act0 + gs + kp * 9 + static_cast<size_t>(t) * 32u);
                    }

                    const uint32_t s_my0 = OFF_S + static_cast<uint32_t>((sbuf * 4 + tn * 2) * 8) * 64u;
                    const uint32_t s_my1 = OFF_S + static_cast<uint32_t>((sbuf * 4 + tn * 2 + 1) * 8) * 64u;

#pragma unroll 1
                    for (int b = 0; b < 8; ++b) {
                        const int wbuf = b & 1;
                        if (wtile) {
                            es::simd<uint32_t, 16> x16 = ld_run<16, false>(
                                wtile + FmtIQ4XS::HB + static_cast<size_t>(b) * FmtIQ4XS::SB + static_cast<size_t>(q_ld) * 64u);
                            es::simd<uint32_t, 16> wlo, whi;
                            Iq4LookupBase::lookup_16(x16, regs, wlo, whi);
                            const uint32_t dst_w = OFF_W + static_cast<uint32_t>(wbuf * 4 + p_ld) * 512u +
                                                   static_cast<uint32_t>(q_ld) * 64u;
                            es::slm_block_store<uint32_t, 16>(dst_w,        wlo);
                            es::slm_block_store<uint32_t, 16>(dst_w + 256u, whi);
                        }
                        es::barrier();

                        if (active) {
                            const uint32_t w0_off = OFF_W + static_cast<uint32_t>(wbuf * 4 + tn * 2) * 512u;
                            const uint32_t w1_off = OFF_W + static_cast<uint32_t>(wbuf * 4 + tn * 2 + 1) * 512u;
                            es::simd<uint32_t, 128> wp0, wp1;
                            wp0.template select<64, 1>(0)  = es::slm_block_load<uint32_t, 64>(w0_off);
                            wp0.template select<64, 1>(64) = es::slm_block_load<uint32_t, 64>(w0_off + 256u);
                            wp1.template select<64, 1>(0)  = es::slm_block_load<uint32_t, 64>(w1_off);
                            wp1.template select<64, 1>(64) = es::slm_block_load<uint32_t, 64>(w1_off + 256u);

                            es::simd<float, 16> s0 = es::slm_block_load<float, 16>(s_my0 + static_cast<uint32_t>(b) * 64u);
                            es::simd<float, 16> nb0 = s0 * -kBias;
                            es::simd<float, 16> s1 = es::slm_block_load<float, 16>(s_my1 + static_cast<uint32_t>(b) * 64u);
                            es::simd<float, 16> nb1 = s1 * -kBias;

                            const size_t sb = static_cast<size_t>(t) * 8u + static_cast<size_t>(b);
                            {
                                es::simd<uint32_t, 64> aw = ld_run<64, false>(act0 + sb * 256u);
                                es::simd<int8_t, 256> ao = aw.template bit_cast_view<int8_t>();
                                add_scaled<8, 1>(acc0[0], 0, dpas<WP::s8, 8, 128>(es::simd<int, 128>(kBiasBits), wp0, ao), s0, nb0, dk0);
                                add_scaled<8, 1>(acc1[0], 0, dpas<WP::s8, 8, 128>(es::simd<int, 128>(kBiasBits), wp1, ao), s1, nb1, dk0);
                            }
                            if (ng_my >= 2) {
                                es::simd<uint32_t, 64> aw = ld_run<64, false>(act0 + gs + sb * 256u);
                                es::simd<int8_t, 256> ao = aw.template bit_cast_view<int8_t>();
                                add_scaled<8, 1>(acc0[1], 0, dpas<WP::s8, 8, 128>(es::simd<int, 128>(kBiasBits), wp0, ao), s0, nb0, dk1);
                                add_scaled<8, 1>(acc1[1], 0, dpas<WP::s8, 8, 128>(es::simd<int, 128>(kBiasBits), wp1, ao), s1, nb1, dk1);
                            }
                        }
                    }
                }

                if (active) {
                    urange<2>([&](auto g) HY4_XE2_LAMBDA {
                        if (static_cast<int>(g) < ng_my) {
                            urange<8>([&](auto k) HY4_XE2_LAMBDA {
                                const int row = t0 + static_cast<int>(g) * 8 + static_cast<int>(k);
                                if (row < M) {
                                    float* yr = y + static_cast<size_t>(row) * N;
                                    store_rows<16>(yr, acc0[g].template select<16, 1>(16 * k), r0, N);
                                    if (r0 + 16 < N) store_rows<16>(yr, acc1[g].template select<16, 1>(16 * k), r0 + 16, N);
                                }
                            });
                        }
                    });
                }
            });
    });
}

template <class F, int P, int G, int WGM, int WGN>
void launch_gemm_packed_swiz64x128(sycl::queue& q, const uint8_t* w, const uint8_t* act, float* y,
                                   int M, int N, int K, const uint8_t* table) {
    constexpr int WG = WGM * WGN;
    constexpr int TM = 8 * G;
    constexpr int TN = 16 * P;
    constexpr int BM = WGM * TM;
    constexpr int BN = WGN * TN;
    constexpr int kPanelN = 8;
    const int nbm = (M + BM - 1) / BM;
    const int nbn = (N + BN - 1) / BN;
#if HY4S_XE2_GRF_PROP
    sx::properties props{sycl::ext::intel::experimental::grf_size<128>};
#endif
    q.submit([&](sycl::handler& h) {
        h.parallel_for<KHy4Xe2GemmSwiz<F, P, G, WGM, WGN>>(
            sycl::nd_range<1>(static_cast<size_t>(nbm) * static_cast<size_t>(nbn) * WG, WG),
#if HY4S_XE2_GRF_PROP
            props,
#endif
            [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                const int wg_id = static_cast<int>(it.get_group(0));
                const int lid = static_cast<int>(it.get_local_id(0));
                const int tm = lid / WGN;
                const int tn = lid % WGN;

                const int wg_per_full = kPanelN * nbm;
                const int full_panels = nbn / kPanelN;
                int bm, bn;
                if (wg_id < full_panels * wg_per_full) {
                    const int p = wg_id / wg_per_full;
                    const int rem = wg_id - p * wg_per_full;
                    bm = rem / kPanelN;
                    bn = p * kPanelN + (rem % kPanelN);
                } else {
                    const int rem = wg_id - full_panels * wg_per_full;
                    const int rem_n = nbn - full_panels * kPanelN;
                    bm = rem / rem_n;
                    bn = full_panels * kPanelN + (rem % rem_n);
                }
                const int t0 = bm * BM + tm * TM;
                const int r0 = bn * BN + tn * TN;
                if (t0 >= M || r0 >= N) return;
                const int ng = (M - t0 + 7) / 8;
                if (ng >= G) gemm_body<F, P, G, false>(w, act, y, M, N, K, table, r0, t0, G);
                else         gemm_body<F, P, G, true>(w, act, y, M, N, K, table, r0, t0, ng);
            });
    });
}

// -----------------------------------------------------------------------------
// Exact-FP32 ESIMD GRF128 0-Spill Tiled GEMM (`head_weight_projection` [16,3072] & `router` [512,3072])
//   * WGM=4 x WGN threads: each thread owns 8M x 16N exact FP32 accumulators (8 GRFs).
//   * Cooperatively stages W[WGN*16, 16] transposed in SLM (WGN * 1 KiB) for 4x weight reuse & coalesced loads!
//   * ~24 GRFs peak -> guaranteed 0 B register spills @ GRF128; fixes the 808 ms F32 small-N bottleneck!
// -----------------------------------------------------------------------------
template <class ActT, int WGN>
void launch_f32_gemm_t(sycl::queue& q, const float* W, const ActT* X, float* Y, int M, int N, int K) {
    constexpr int WGM = 4;
    constexpr int WG = WGM * WGN;
    constexpr int BM = WGM * 8;    // 32 tokens / WG
    constexpr int BN = WGN * 16;   // 16 or 64 output cols / WG
    constexpr uint32_t kSlmBytes = static_cast<uint32_t>(WGN * 16 * 16 * sizeof(float));  // 1 KiB or 4 KiB
    const int nbm = (M + BM - 1) / BM;
    const int nbn = (N + BN - 1) / BN;
#if HY4S_XE2_GRF_PROP
    sx::properties props{sycl::ext::intel::experimental::grf_size<128>};
#endif
    q.submit([&](sycl::handler& h) {
        h.parallel_for<KHy4Xe2F32Gemm<ActT, WGN>>(
            sycl::nd_range<1>(static_cast<size_t>(nbm) * static_cast<size_t>(nbn) * WG, WG),
#if HY4S_XE2_GRF_PROP
            props,
#endif
            [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                es::slm_init<kSlmBytes>();
                const int wg = static_cast<int>(it.get_group(0));
                const int lid = static_cast<int>(it.get_local_id(0));
                const int bn = wg % nbn;
                const int bm = wg / nbn;
                const int tm = lid / WGN;  // 0..3
                const int tn = lid % WGN;  // 0..WGN-1
                const int m0 = bm * BM + tm * 8;
                const int n0 = bn * BN + tn * 16;

                es::simd<float, 16> acc[8];
                urange<8>([&](auto r) HY4_XE2_LAMBDA { acc[r] = 0.0f; });

                const uint32_t slm_col_base = static_cast<uint32_t>(tn) * 1024u;  // 16 k-steps * 16 n-cols * 4 B

                for (int k0 = 0; k0 < K; k0 += 16) {
                    // Cooperatively stage W[bn*BN + tn*16 + tm*4 + 0..3, k0..k0+15] transposed into SLM[tn][k=0..15][n=0..15]
                    es::simd<float, 16> wr[4];
                    urange<4>([&](auto j) HY4_XE2_LAMBDA {
                        const int row = n0 + tm * 4 + j;
                        if (row < N && k0 + 16 <= K) {
                            wr[j] = ld_cached<float, 16>(reinterpret_cast<const uint8_t*>(W + static_cast<size_t>(row) * K + k0));
                        } else if (row < N) {
                            wr[j] = 0.0f;
                            for (int kk = 0; kk < K - k0; ++kk) wr[j][kk] = W[static_cast<size_t>(row) * K + k0 + kk];
                        } else {
                            wr[j] = 0.0f;
                        }
                    });
                    urange<16>([&](auto ki) HY4_XE2_LAMBDA {
                        es::simd<float, 4> w4;
                        w4[0] = wr[0][ki];
                        w4[1] = wr[1][ki];
                        w4[2] = wr[2][ki];
                        w4[3] = wr[3][ki];
                        es::slm_block_store<float, 4>(
                            slm_col_base + static_cast<uint32_t>(ki) * 64u + static_cast<uint32_t>(tm) * 16u, w4);
                    });
                    es::barrier();

                    if (m0 < M) {
                        es::simd<float, 16> xv[8];
                        urange<8>([&](auto r) HY4_XE2_LAMBDA {
                            const int gm = m0 + r;
                            if (gm < M && k0 + 16 <= K) {
                                if constexpr (std::is_same_v<ActT, float>) {
                                    xv[r] = ld_cached<float, 16>(reinterpret_cast<const uint8_t*>(X + static_cast<size_t>(gm) * K + k0));
                                } else {
                                    es::simd<uint16_t, 16> xh = ld_cached<uint16_t, 16>(reinterpret_cast<const uint8_t*>(X + static_cast<size_t>(gm) * K + k0));
                                    xv[r] = fp16_to_f32<16>(xh);
                                }
                            } else if (gm < M) {
                                xv[r] = 0.0f;
                                for (int kk = 0; kk < K - k0; ++kk) xv[r][kk] = static_cast<float>(X[static_cast<size_t>(gm) * K + k0 + kk]);
                            } else {
                                xv[r] = 0.0f;
                            }
                        });
                        urange<16>([&](auto ki) HY4_XE2_LAMBDA {
                            es::simd<float, 16> wv = es::slm_block_load<float, 16>(slm_col_base + static_cast<uint32_t>(ki) * 64u);
                            urange<8>([&](auto r) HY4_XE2_LAMBDA {
                                const float xval = xv[r][ki];
                                acc[r] = mul_add<16>(wv, es::simd<float, 16>(xval), acc[r]);
                            });
                        });
                    }
                    es::barrier();
                }

                if (m0 < M && n0 < N) {
                    urange<8>([&](auto r) HY4_XE2_LAMBDA {
                        if (m0 + r < M) {
                            store_rows<16>(Y + static_cast<size_t>(m0 + r) * N, acc[r], n0, N);
                        }
                    });
                }
            });
    });
}

template <class F, int P, int G>
void launch_gemm_packed_t(sycl::queue& q, const uint8_t* w, const uint8_t* act, float* y,
                          int M, int N, int K, const uint8_t* table) {
    const int np = (N + 16 * P - 1) / (16 * P);
    const int ntg = (M + 8 * G - 1) / (8 * G);
    const size_t total = static_cast<size_t>(np) * ntg;
    size_t l = std::min<size_t>(np, 32);
    while (l > 1 && (np % l) != 0) --l;
#if HY4S_XE2_GRF_PROP
    sx::properties props{sycl::ext::intel::experimental::grf_size<128>};
#endif
    q.submit([&](sycl::handler& h) {
        h.parallel_for<KHy4Xe2Gemm<F, P, G>>(
            sycl::nd_range<1>(total, l),
#if HY4S_XE2_GRF_PROP
            props,
#endif
            [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                const int id = static_cast<int>(it.get_global_id(0));
                const int r0 = (id % np) * 16 * P;
                const int t0 = (id / np) * 8 * G;
                const int ng = (M - t0 + 7) / 8;
                if (ng >= G) gemm_body<F, P, G, false>(w, act, y, M, N, K, table, r0, t0, G);
                else         gemm_body<F, P, G, true>(w, act, y, M, N, K, table, r0, t0, ng);
            });
    });
}

// -----------------------------------------------------------------------------
// Fused MoE Decode/Verify (supports mixed gu_fmt != dn_fmt + Hy4.1 SwiGLU clamp)
// -----------------------------------------------------------------------------
template <class FGu, ActKind OutAct, int R>
void launch_moe_gu_t(sycl::queue& q, const MoeJob* jobs, int njobs,
                     const uint8_t* act_in, uint8_t* h_act, int D, int F,
                     float clamp_lim, const uint8_t* table) {
    constexpr int kGrp = (OutAct == ActKind::Q8_K) ? 8 : 1;
    const int per = F / 32;
    const size_t total = static_cast<size_t>(njobs) * per;
    const size_t wg = (kGrp > 1) ? static_cast<size_t>(kGrp) : pick_wg(total, 8);
#if HY4S_XE2_GRF_PROP
    sx::properties props{sycl::ext::intel::experimental::grf_size<128>};
#endif
    q.submit([&](sycl::handler& h) {
        h.parallel_for<KHy4Xe2MoeGu<FGu, OutAct, R>>(
            sycl::nd_range<1>(total, wg),
#if HY4S_XE2_GRF_PROP
            props,
#endif
            [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                constexpr int RS = ((R + 3) / 4) * 4;
                if constexpr (kGrp > 1) es::slm_init<8 * RS * 4>();
                const int id = static_cast<int>(it.get_global_id(0));
                const int j = id / per;
                const int g = id % per;
                es::simd<uint32_t, 16> job = ld_cached<uint32_t, 16>(reinterpret_cast<const uint8_t*>(jobs + j));
                es::simd<uint64_t, 8> ptr = job.template bit_cast_view<uint64_t>();
                const uint8_t* gate = reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(static_cast<uint64_t>(ptr[0])));
                const uint8_t* up = reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(static_cast<uint64_t>(ptr[1])));
                const int ntok = static_cast<int>(static_cast<uint32_t>(job[6]));
                es::simd<uint64_t, R> aptrs;
                const size_t din_str = act_tok_stride(FGu::A, D);
                urange<R>([&](auto r) HY4_XE2_LAMBDA {
                    const int tok = (static_cast<int>(r) < ntok) ? static_cast<int>(static_cast<uint32_t>(job[7 + r])) : static_cast<int>(static_cast<uint32_t>(job[7]));
                    aptrs.template select<1, 1>(r) = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(act_in + static_cast<size_t>(tok) * din_str));
                });
                es::simd<float, 32 * R> hv;
                urange<2>([&](auto half_i) HY4_XE2_LAMBDA {
                    es::simd<float, 16 * R> gx = gemv16<FGu, R, Prefetch::None>(gate, D, 32 * g + 16 * half_i, aptrs, table);
                    es::simd<float, 16 * R> ux = gemv16<FGu, R, Prefetch::None>(up, D, 32 * g + 16 * half_i, aptrs, table);
                    if (clamp_lim > 0.0f) {
                        gx = es::min<float>(gx, es::simd<float, 16 * R>(clamp_lim));
                        ux = es::min<float>(es::max<float>(ux, es::simd<float, 16 * R>(-clamp_lim)), es::simd<float, 16 * R>(clamp_lim));
                    }
                    es::simd<float, 16 * R> e = es::exp2(es::simd<float, 16 * R>(gx * -1.44269504f)) + 1.0f;
                    es::simd<float, 16 * R> v = gx * es::inv(e) * ux;
                    urange<R>([&](auto r) HY4_XE2_LAMBDA {
                        hv.template select<16, 1>(32 * r + 16 * half_i) = v.template select<16, 1>(16 * r);
                    });
                });
                es::simd<float, RS> top(0.0f);
                urange<R>([&](auto r) HY4_XE2_LAMBDA {
                    top.template select<1, 1>(r) = es::hmax<float>(es::abs(es::simd<float, 32>(hv.template select<32, 1>(32 * r))));
                });
                if constexpr (kGrp > 1) {
                    es::slm_block_store<float, RS>(static_cast<uint32_t>((g & 7) * RS * 4), top);
                    es::barrier();
                    urange<8>([&](auto i) HY4_XE2_LAMBDA {
                        es::simd<float, RS> o = es::slm_block_load<float, RS>(static_cast<uint32_t>(i * RS * 4));
                        top.merge(o, top < o);
                    });
                }
                const int kp = pad_to(F, 256);
                const size_t hstr = act_tok_stride(OutAct, F);
                urange<R>([&](auto r) HY4_XE2_LAMBDA {
                    if (static_cast<int>(r) < ntok) {
                        const float amax = top[r];
                        es::simd<float, 1> d(amax * (1.0f / 127.0f));
                        es::simd<float, 1> id(0.0f);
                        if (amax > 1e-30f) id = es::inv(d); else d = 0.0f;
                        es::simd<int, 32> qi = es::rnde<float>(es::simd<float, 32>(es::simd<float, 32>(hv.template select<32, 1>(32 * r)) * static_cast<float>(id[0])));
                        es::simd<int8_t, 32> qb = qi;
                        uint8_t* out = h_act + (static_cast<size_t>(j) * R + r) * hstr;
                        st<uint32_t, 8>(out + 32 * g, es::simd<uint32_t, 8>(qb.template bit_cast_view<uint32_t>()));
                        if constexpr (OutAct != ActKind::Q8_K) {
                            st<float, 1>(out + kp + 4 * g, d);
                        } else {
                            const int sum = sum_of<32>(qi);
                            const int hi = (sum + 16) >> 5;
                            uint8_t* rec = out + kp + (g >> 3) * 32;
                            st_byte(rec + (g & 7), hi);
                            st_byte(rec + 8 + (g & 7), sum - 32 * hi);
                            if ((g & 7) == 0) st<float, 1>(rec + 16, d);
                        }
                    }
                });
            });
    });
}

template <class FDn, int R>
void launch_moe_dn_t(sycl::queue& q, const MoeJob* jobs, int njobs,
                     const uint8_t* h_act, float* y, int M, int D, int F,
                     const uint8_t* table) {
    const size_t nt = static_cast<size_t>((D + 15) / 16);
    const size_t wg = pick_wg(nt, 8);
#if HY4S_XE2_GRF_PROP
    sx::properties props{sycl::ext::intel::experimental::grf_size<128>};
#endif
    q.submit([&](sycl::handler& h) {
        h.parallel_for<KHy4Xe2MoeDn<FDn, R>>(
            sycl::nd_range<1>(nt, wg),
#if HY4S_XE2_GRF_PROP
            props,
#endif
            [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                const int g = static_cast<int>(it.get_global_id(0));
                es::simd<float, 16 * R> acc(0.0f);
                const size_t hstr = act_tok_stride(FDn::A, F);
                for (int j = 0; j < njobs; ++j) {
                    es::simd<uint32_t, 16> job = ld_cached<uint32_t, 16>(reinterpret_cast<const uint8_t*>(jobs + j));
                    es::simd<uint64_t, 8> ptr = job.template bit_cast_view<uint64_t>();
                    es::simd<float, 16> jf = job.template bit_cast_view<float>();
                    const uint8_t* down = reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(static_cast<uint64_t>(ptr[2])));
                    const int ntok = static_cast<int>(static_cast<uint32_t>(job[6]));
                    es::simd<uint64_t, R> aptrs;
                    urange<R>([&](auto r) HY4_XE2_LAMBDA {
                        aptrs.template select<1, 1>(r) = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(h_act + (static_cast<size_t>(j) * R + (static_cast<int>(r) < ntok ? static_cast<int>(r) : 0)) * hstr));
                    });
                    es::simd<float, 16 * R> v = gemv16<FDn, R, Prefetch::None>(down, F, 16 * g, aptrs, table);
                    urange<R>([&](auto r) HY4_XE2_LAMBDA {
                        if (static_cast<int>(r) < ntok) {
                            const int tok = static_cast<int>(static_cast<uint32_t>(job[7 + r]));
                            const float p = jf[11 + r];
                            es::simd<float, 16> vr = v.template select<16, 1>(16 * r);
                            es::simd<float, 16> vp(p);
                            urange<R>([&](auto ti) HY4_XE2_LAMBDA {
                                if (tok == static_cast<int>(ti)) {
                                    acc.template select<16, 1>(16 * ti) = mul_add<16>(vr, vp, acc.template select<16, 1>(16 * ti));
                                }
                            });
                        }
                    });
                }
                urange<R>([&](auto r) HY4_XE2_LAMBDA {
                    if (static_cast<int>(r) < M) {
                        store_rows<16>(y + static_cast<size_t>(r) * D, acc.template select<16, 1>(16 * r), 16 * g, D);
                    }
                });
            });
    });
}

// -----------------------------------------------------------------------------
// Raw-GGUF ESIMD GRF128 Kernels (Q4_K U4xS8 raw, Q8_0 raw, BF16 64-wide FMA)
// -----------------------------------------------------------------------------
HY4_XE2_FN float hsum64(es::simd<float, 64> v) {
    es::simd<float, 32> s32 = v.template select<32, 1>(0) + v.template select<32, 1>(32);
    es::simd<float, 16> s16 = s32.template select<16, 1>(0) + s32.template select<16, 1>(16);
    es::simd<float, 8>  s8  = s16.template select<8, 1>(0)  + s16.template select<8, 1>(8);
    es::simd<float, 4>  s4  = s8.template select<4, 1>(0)   + s8.template select<4, 1>(4);
    es::simd<float, 2>  s2  = s4.template select<2, 1>(0)   + s4.template select<2, 1>(2);
    return static_cast<float>(s2[0]) + static_cast<float>(s2[1]);
}

template <int R, int S>
void launch_bf16_mv_t(sycl::queue& q, const uint16_t* w, const float* xf, const half* xh,
                      float* y, int M_rem, int N, int K) {
    const int rows = (S > 1) ? std::max(1, std::min(N, 32 / S)) : std::min(N, 16);
    const int wg = rows * S;
    const size_t nwg = static_cast<size_t>((N + rows - 1) / rows);
#if HY4S_XE2_GRF_PROP
    sx::properties props{sycl::ext::intel::experimental::grf_size<128>};
#endif
    q.submit([&](sycl::handler& h) {
        h.parallel_for<KHy4Xe2Bf16Mv<R, S>>(
            sycl::nd_range<1>(nwg * wg, wg),
#if HY4S_XE2_GRF_PROP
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
                urange<R>([&](auto c) HY4_XE2_LAMBDA { vacc[c] = 0.0f; });
                if (valid) {
                    const int nk64 = K >> 6;
                    const int b0 = (S > 1) ? ((nk64 * part) / S) : 0;
                    const int b1 = (S > 1) ? ((nk64 * (part + 1)) / S) : nk64;
                    const uint16_t* wr = w + static_cast<size_t>(row) * K;
                    for (int kb = b0; kb < b1; ++kb) {
                        const int k0 = kb * 64;
                        es::simd<uint16_t, 64> wb = ld_past<uint16_t, 64, 4>(reinterpret_cast<const uint8_t*>(wr + k0));
                        es::simd<uint32_t, 64> wu = wb;
                        wu = wu << 16;
                        es::simd<float, 64> wf = wu.template bit_cast_view<float>();
                        urange<R>([&](auto c) HY4_XE2_LAMBDA {
                            if (static_cast<int>(c) < M_rem) {
                                es::simd<float, 64> xv;
                                if (xf != nullptr) {
                                    xv = ld_cached<float, 64, 4>(reinterpret_cast<const uint8_t*>(xf + static_cast<size_t>(c) * K + k0));
                                } else {
                                    es::simd<uint16_t, 64> xhb = ld_cached<uint16_t, 64, 4>(reinterpret_cast<const uint8_t*>(xh + static_cast<size_t>(c) * K + k0));
                                    xv = fp16_to_f32<64>(xhb);
                                }
                                vacc[c] = mul_add<64>(wf, xv, vacc[c]);
                            }
                        });
                    }
                }
                es::simd<float, R> res(0.0f);
                if (valid) {
                    urange<R>([&](auto c) HY4_XE2_LAMBDA {
                        if (static_cast<int>(c) < M_rem) res[c] = hsum64(vacc[c]);
                    });
                }
                if constexpr (S > 1) {
                    const uint32_t base = static_cast<uint32_t>(row_in_wg * S * R) * 4u;
                    if constexpr (R == 1) es::slm_scalar_store<float>(base + static_cast<uint32_t>(part) * 4u, static_cast<float>(res[0]));
                    else es::slm_block_store<float, R>(base + static_cast<uint32_t>(part * R) * 4u, res);
                    es::barrier();
                    if (part != 0 || !valid) return;
                    for (int p = 1; p < S; ++p) {
                        if constexpr (R == 1) res[0] = static_cast<float>(res[0]) + es::slm_scalar_load<float>(base + static_cast<uint32_t>(p) * 4u);
                        else res += es::slm_block_load<float, R>(base + static_cast<uint32_t>(p * R) * 4u);
                    }
                }
                if (valid) {
                    urange<R>([&](auto c) HY4_XE2_LAMBDA {
                        if (static_cast<int>(c) < M_rem) y[static_cast<size_t>(c) * N + row] = static_cast<float>(res[c]);
                    });
                }
            });
    });
}

// Raw-GGUF Q4_K(12) U4xS8 & Q8_0(8) S8xS8 ESIMD GRF128 XMX DPAS GEMV (zero repacking!)
template <int TYPE, int R>
HY4_XE2_FN es::simd<float, 16 * R> gemv16_raw_gguf(const uint8_t* w, size_t ld, int N, int K, int r0,
                                                   const es::simd<uint64_t, R>& aptrs, int part, int parts) {
    es::simd<float, 16 * R> acc(0.0f);
    const int kp = pad_to(K, 256);
    if constexpr (TYPE == FMT_GGUF_Q8_0) {
        const int nb = K >> 5;
        const int b0 = (nb * part) / parts, b1 = (nb * (part + 1)) / parts;
        for (int b = b0; b < b1; ++b) {
            es::simd<int8_t, 32 * R> a;
            es::simd<float, R> da;
            urange<R>([&](auto c) HY4_XE2_LAMBDA {
                const uint8_t* ap = reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(static_cast<uint64_t>(aptrs[c])));
                es::simd<uint32_t, 8> qw = ld_cached<uint32_t, 8>(ap + static_cast<size_t>(b) * 32);
                a.template select<32, 1>(32 * c) = qw.template bit_cast_view<int8_t>();
                da[c] = *reinterpret_cast<const float*>(ap + kp + static_cast<size_t>(b) * 4);
            });
            es::simd<uint16_t, 16> d16;
            es::simd<uint32_t, 128> bw;
            urange<16>([&](auto i) HY4_XE2_LAMBDA {
                const int row = (r0 + i < N) ? (r0 + i) : (N - 1);
                const uint8_t* bp = w + static_cast<size_t>(row) * ld + static_cast<size_t>(b) * 34;
                d16[i] = ld_u16_unaligned(bp);
                bw.template select<8, 16>(i) = ld_u32x8_unaligned(bp + 2);
            });
            es::simd<float, 16> dw = fp16_to_f32<16>(d16);
            es::simd<int, 16 * R> dots = dpas<WP::s8, R, 128>(es::simd<int, 16 * R>(kBiasBits), bw, a);
            add_scaled<R, 1>(acc, 0, dots, dw, dw * -kBias, da);
        }
    } else if constexpr (TYPE == FMT_GGUF_Q4_K) {
        const int nsb = K >> 8;
        const int sb0 = (nsb * part) / parts, sb1 = (nsb * (part + 1)) / parts;
        for (int sb = sb0; sb < sb1; ++sb) {
            es::simd<uint16_t, 16> d16, dm16;
            es::simd<uint32_t, 16> sc0, sc1, sc2;
            urange<16>([&](auto i) HY4_XE2_LAMBDA {
                const int row = (r0 + i < N) ? (r0 + i) : (N - 1);
                const uint8_t* bp = w + static_cast<size_t>(row) * ld + static_cast<size_t>(sb) * 144;
                d16[i] = ld_u16_unaligned(bp);
                dm16[i] = ld_u16_unaligned(bp + 2);
                const uint8_t* sp = bp + 4;
                sc0[i] = (uint32_t)sp[0] | ((uint32_t)sp[1] << 8) | ((uint32_t)sp[2] << 16) | ((uint32_t)sp[3] << 24);
                sc1[i] = (uint32_t)sp[4] | ((uint32_t)sp[5] << 8) | ((uint32_t)sp[6] << 16) | ((uint32_t)sp[7] << 24);
                sc2[i] = (uint32_t)sp[8] | ((uint32_t)sp[9] << 8) | ((uint32_t)sp[10] << 16) | ((uint32_t)sp[11] << 24);
            });
            es::simd<float, 16> dv = fp16_to_f32<16>(d16);
            es::simd<float, 16> dmv = fp16_to_f32<16>(dm16);
            for (int ib = 0; ib < 8; ++ib) {
                es::simd<uint32_t, 16> sc_u, mn_u;
                const uint32_t sh = static_cast<uint32_t>((ib & 3) * 8);
                if (ib < 4) {
                    sc_u = (sc0 >> sh) & 0x3Fu;
                    mn_u = (sc1 >> sh) & 0x3Fu;
                } else {
                    sc_u = ((sc2 >> sh) & 0x0Fu) | (((sc0 >> (sh + 6u)) & 0x03u) << 4);
                    mn_u = (((sc2 >> (sh + 4u)) & 0x0Fu)) | (((sc1 >> (sh + 6u)) & 0x03u) << 4);
                }
                es::simd<float, 16> dw = dv * es::simd<float, 16>(sc_u);
                es::simd<float, 16> mn = dmv * es::simd<float, 16>(mn_u);

                es::simd<int8_t, 32 * R> a;
                es::simd<float, R> da, sa;
                urange<R>([&](auto c) HY4_XE2_LAMBDA {
                    const uint8_t* ap = reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(static_cast<uint64_t>(aptrs[c])));
                    const int blk32 = sb * 8 + ib;
                    es::simd<uint32_t, 8> qw = ld_cached<uint32_t, 8>(ap + static_cast<size_t>(blk32) * 32);
                    es::simd<int8_t, 32> a1 = qw.template bit_cast_view<int8_t>();
                    a.template select<32, 1>(32 * c) = a1;
                    const float dval = *reinterpret_cast<const float*>(ap + kp + static_cast<size_t>(blk32) * 4);
                    da[c] = dval;
                    sa[c] = static_cast<float>(es::reduce<int>(es::simd<int, 32>(a1), std::plus<>())) * dval;
                });

                const int qs_off = 16 + (ib >> 1) * 32;
                const uint32_t nib_sh = static_cast<uint32_t>((ib & 1) * 4);
                es::simd<uint32_t, 128> bw;
                urange<16>([&](auto i) HY4_XE2_LAMBDA {
                    const int row = (r0 + i < N) ? (r0 + i) : (N - 1);
                    const uint8_t* bp = w + static_cast<size_t>(row) * ld + static_cast<size_t>(sb) * 144;
                    es::simd<uint32_t, 8> qraw = ld_u32x8_unaligned(bp + qs_off);
                    bw.template select<8, 16>(i) = (qraw >> nib_sh) & 0x0F0F0F0Fu;
                });
                es::simd<int, 16 * R> dots = dpas<WP::u8, R, 128>(es::simd<int, 16 * R>(kBiasBits), bw, a);
                es::simd<float, 16 * R> df = dots.template bit_cast_view<float>();
                es::simd<float, 16> nb_w = dw * -kBias;
                urange<R>([&](auto c) HY4_XE2_LAMBDA {
                    acc.template select<16, 1>(16 * c) += mul_add<16>(df.template select<16, 1>(16 * c), dw, nb_w) * static_cast<float>(da[c]) - mn * static_cast<float>(sa[c]);
                });
            }
        }
    }
    return acc;
}

template <int TYPE, int R, int S>
void launch_raw_mv_t(sycl::queue& q, const uint8_t* w, size_t ld, const uint8_t* act_q80,
                     float* y, int M_rem, int N, int K) {
    const size_t nt = static_cast<size_t>((N + 15) / 16);
    const size_t wg = static_cast<size_t>(S);
    const size_t astr = act_tok_stride(ActKind::Q8_0, K);
#if HY4S_XE2_GRF_PROP
    sx::properties props{sycl::ext::intel::experimental::grf_size<128>};
#endif
    q.submit([&](sycl::handler& h) {
        h.parallel_for<KHy4Xe2RawMv<TYPE, R, S>>(
            sycl::nd_range<1>(nt * wg, wg),
#if HY4S_XE2_GRF_PROP
            props,
#endif
            [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                const int r0 = static_cast<int>(it.get_group(0)) * 16;
                const int part = (S > 1) ? static_cast<int>(it.get_local_id(0)) : 0;
                es::simd<uint64_t, R> aptrs;
                urange<R>([&](auto c) HY4_XE2_LAMBDA {
                    const int ci = (static_cast<int>(c) < M_rem) ? static_cast<int>(c) : (M_rem - 1);
                    aptrs[c] = reinterpret_cast<uintptr_t>(act_q80 + static_cast<size_t>(ci) * astr);
                });
                es::simd<float, 16 * R> acc = gemv16_raw_gguf<TYPE, R>(w, ld, N, K, r0, aptrs, part, S);
                if constexpr (S > 1) {
                    es::slm_init<S * 16 * R * 4>();
                    urange<R>([&](auto c) HY4_XE2_LAMBDA {
                        es::slm_block_store<float, 16>(static_cast<uint32_t>((part * R + c) * 64), acc.template select<16, 1>(16 * c));
                    });
                    es::barrier();
                    if (part != 0) return;
                    for (int p = 1; p < S; ++p) {
                        urange<R>([&](auto c) HY4_XE2_LAMBDA {
                            acc.template select<16, 1>(16 * c) += es::slm_block_load<float, 16>(static_cast<uint32_t>((p * R + c) * 64));
                        });
                    }
                }
                urange<R>([&](auto c) HY4_XE2_LAMBDA {
                    if (static_cast<int>(c) < M_rem) {
                        store_rows<16>(y + static_cast<size_t>(c) * N, acc.template select<16, 1>(16 * c), r0, N);
                    }
                });
            });
    });
}

// Grouped Prefill MoE (Phase 1: Gate+Up+SwiGLU -> float h_buf[P, F]; Phase 2: Down -> float y_packed[P, D])
// Each thread handles 16 output rows x 8-token groups inside one active expert tile.
template <class FGu>
void launch_grouped_moe_gu(sycl::queue& q, const GroupedMoeItem* items, int nitems,
                           const uint8_t* act_grp_all, float* h_buf, int D, int F,
                           float clamp_lim, const uint8_t* table) {
    // One WG per (expert_item, row_panel_16) processing all ntok of that expert in 8-token chunks via GRF128 XMX DPAS!
    const int n_panels = (F + 15) / 16;
    const size_t total = static_cast<size_t>(nitems) * n_panels;
    const size_t wg = pick_wg(total, 8);
#if HY4S_XE2_GRF_PROP
    sx::properties props{sycl::ext::intel::experimental::grf_size<128>};
#endif
    q.submit([&](sycl::handler& h) {
        h.parallel_for<KHy4Xe2GrpMoeGu<FGu, FGu::A>>(
            sycl::nd_range<1>(total, wg),
#if HY4S_XE2_GRF_PROP
            props,
#endif
            [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                const int id = static_cast<int>(it.get_global_id(0));
                const int ei = id / n_panels;
                const int r0 = (id % n_panels) * 16;
                const GroupedMoeItem item = items[ei];
                const int ntok = item.ntok;
                const int pbase = item.pbase;
                if (ntok <= 0 || !item.gate || !item.up) return;
                const size_t astr = act_tok_stride(FGu::A, D);
                for (int t0 = 0; t0 < ntok; t0 += 2) {
                    const int rem = (ntok - t0 < 2) ? (ntok - t0) : 2;
                    es::simd<uint64_t, 2> aptrs;
                    urange<2>([&](auto r) HY4_XE2_LAMBDA {
                        const int pi = pbase + t0 + (static_cast<int>(r) < rem ? static_cast<int>(r) : 0);
                        aptrs.template select<1, 1>(r) = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(act_grp_all + static_cast<size_t>(pi) * astr));
                    });
                    es::simd<float, 32> gx = gemv16<FGu, 2, Prefetch::None>(item.gate, D, r0, aptrs, table);
                    es::simd<float, 32> ux = gemv16<FGu, 2, Prefetch::None>(item.up, D, r0, aptrs, table);
                    if (clamp_lim > 0.0f) {
                        gx = es::min<float>(gx, es::simd<float, 32>(clamp_lim));
                        ux = es::min<float>(es::max<float>(ux, es::simd<float, 32>(-clamp_lim)), es::simd<float, 32>(clamp_lim));
                    }
                    es::simd<float, 32> e = es::exp2(es::simd<float, 32>(gx * -1.44269504f)) + 1.0f;
                    es::simd<float, 32> out = gx * es::inv(e) * ux;
                    urange<2>([&](auto r) HY4_XE2_LAMBDA {
                        if (static_cast<int>(r) < rem) {
                            store_rows<16>(h_buf + static_cast<size_t>(pbase + t0 + r) * F, out.template select<16, 1>(16 * r), r0, F);
                        }
                    });
                }
            });
    });
}

// Single-matrix MoE decode projection for mixed gate_fmt != up_fmt layers (which_mat: 0 = gate, 1 = up).
// Writes float out[njobs][R][F] cleanly in 1 kernel per format (14 kernels total, 0 B spills on GRF128).
template <class F>
void launch_moe_single_t(sycl::queue& q, const MoeJob* jobs, int njobs, int R, int which_mat,
                         const uint8_t* act_in, float* out_buf, int D, int F_dim, const uint8_t* table) {
    const int n_panels = (F_dim + 15) / 16;
    const size_t total = static_cast<size_t>(njobs) * n_panels;
    const size_t wg = pick_wg(total, 8);
#if HY4S_XE2_GRF_PROP
    sx::properties props{sycl::ext::intel::experimental::grf_size<128>};
#endif
    q.submit([&](sycl::handler& h) {
        h.parallel_for<KHy4Xe2MoeSingle<F>>(
            sycl::nd_range<1>(total, wg),
#if HY4S_XE2_GRF_PROP
            props,
#endif
            [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                const int id = static_cast<int>(it.get_global_id(0));
                const int j = id / n_panels;
                const int r0 = (id % n_panels) * 16;
                es::simd<uint32_t, 16> job = ld_cached<uint32_t, 16>(reinterpret_cast<const uint8_t*>(jobs + j));
                es::simd<uint64_t, 8> ptr = job.template bit_cast_view<uint64_t>();
                const uint8_t* mat = reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(static_cast<uint64_t>(which_mat == 0 ? ptr[0] : ptr[1])));
                const int ntok = static_cast<int>(static_cast<uint32_t>(job[6]));
                const size_t din_str = act_tok_stride(F::A, D);
                for (int r = 0; r < ntok; ++r) {
                    const int tok = static_cast<int>(static_cast<uint32_t>(job[7 + r]));
                    es::simd<uint64_t, 1> aptrs;
                    aptrs[0] = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(act_in + static_cast<size_t>(tok) * din_str));
                    es::simd<float, 16> v = gemv16<F, 1, Prefetch::None>(mat, D, r0, aptrs, table);
                    store_rows<16>(out_buf + (static_cast<size_t>(j) * R + r) * F_dim, v, r0, F_dim);
                }
            });
    });
}

// Clamped SwiGLU + inline requantize from float g_buf[njobs][R][F], u_buf[njobs][R][F] -> h_act[njobs][R] (OutAct).
template <ActKind OutAct>
void launch_moe_swiglu_quant_t(sycl::queue& q, const MoeJob* jobs, int njobs, int R,
                               const float* g_buf, const float* u_buf, uint8_t* h_act,
                               int F_dim, float clamp_lim) {
    constexpr int kGrp = (OutAct == ActKind::Q8_K) ? 8 : 1;
    const int per = F_dim / 32;
    const size_t total = static_cast<size_t>(njobs) * per;
    const size_t wg = (kGrp > 1) ? static_cast<size_t>(kGrp) : pick_wg(total, 8);
#if HY4S_XE2_GRF_PROP
    sx::properties props{sycl::ext::intel::experimental::grf_size<128>};
#endif
    q.submit([&](sycl::handler& h) {
        h.parallel_for<KHy4Xe2SwigluQuant<OutAct>>(
            sycl::nd_range<1>(total, wg),
#if HY4S_XE2_GRF_PROP
            props,
#endif
            [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                if constexpr (kGrp > 1) es::slm_init<8 * 4 * 4>();
                const int id = static_cast<int>(it.get_global_id(0));
                const int j = id / per;
                const int g = id % per;
                es::simd<uint32_t, 16> job = ld_cached<uint32_t, 16>(reinterpret_cast<const uint8_t*>(jobs + j));
                const int ntok = static_cast<int>(static_cast<uint32_t>(job[6]));
                es::simd<float, 32 * 4> hv(0.0f);
                es::simd<float, 4> top(0.0f);
                for (int r = 0; r < ntok && r < 4; ++r) {
                    const size_t off = (static_cast<size_t>(j) * R + r) * F_dim + static_cast<size_t>(g) * 32;
                    es::simd<float, 32> gx = ld_cached<float, 32>(reinterpret_cast<const uint8_t*>(g_buf + off));
                    es::simd<float, 32> ux = ld_cached<float, 32>(reinterpret_cast<const uint8_t*>(u_buf + off));
                    if (clamp_lim > 0.0f) {
                        gx = es::min<float>(gx, es::simd<float, 32>(clamp_lim));
                        ux = es::min<float>(es::max<float>(ux, es::simd<float, 32>(-clamp_lim)), es::simd<float, 32>(clamp_lim));
                    }
                    es::simd<float, 32> e = es::exp2(es::simd<float, 32>(gx * -1.44269504f)) + 1.0f;
                    es::simd<float, 32> v = gx * es::inv(e) * ux;
                    hv.template select<32, 1>(32 * r) = v;
                    top[r] = es::hmax<float>(es::abs(v));
                }
                if constexpr (kGrp > 1) {
                    es::slm_block_store<float, 4>(static_cast<uint32_t>((g & 7) * 16), top);
                    es::barrier();
                    urange<8>([&](auto i) HY4_XE2_LAMBDA {
                        es::simd<float, 4> o = es::slm_block_load<float, 4>(static_cast<uint32_t>(i * 16));
                        top.merge(o, top < o);
                    });
                }
                const int kp = pad_to(F_dim, 256);
                const size_t hstr = act_tok_stride(OutAct, F_dim);
                for (int r = 0; r < ntok && r < 4; ++r) {
                    const float amax = top[r];
                    es::simd<float, 1> d(amax * (1.0f / 127.0f));
                    es::simd<float, 1> idv(0.0f);
                    if (amax > 1e-30f) idv = es::inv(d); else d = 0.0f;
                    es::simd<int, 32> qi = es::rnde<float>(es::simd<float, 32>(es::simd<float, 32>(hv.template select<32, 1>(32 * r)) * static_cast<float>(idv[0])));
                    es::simd<int8_t, 32> qb = qi;
                    uint8_t* out = h_act + (static_cast<size_t>(j) * R + r) * hstr;
                    st<uint32_t, 8>(out + 32 * g, es::simd<uint32_t, 8>(qb.template bit_cast_view<uint32_t>()));
                    if constexpr (OutAct != ActKind::Q8_K) {
                        st<float, 1>(out + kp + 4 * g, d);
                    } else {
                        const int sum = sum_of<32>(qi);
                        const int hi = (sum + 16) >> 5;
                        uint8_t* rec = out + kp + (g >> 3) * 32;
                        st_byte(rec + (g & 7), hi);
                        st_byte(rec + 8 + (g & 7), sum - 32 * hi);
                        if ((g & 7) == 0) st<float, 1>(rec + 16, d);
                    }
                }
            });
    });
}

inline void launch_grp_swiglu_inplace(sycl::queue& q, float* g_io, const float* u_in, size_t n, float clamp_lim) {
    const size_t n64 = (n + 63) / 64;
    const size_t wg = pick_wg(n64, 8);
#if HY4S_XE2_GRF_PROP
    sx::properties props{sycl::ext::intel::experimental::grf_size<128>};
#endif
    q.submit([&](sycl::handler& h) {
        h.parallel_for<KHy4Xe2GrpSwiglu>(
            sycl::nd_range<1>(n64, wg),
#if HY4S_XE2_GRF_PROP
            props,
#endif
            [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                const size_t off = it.get_global_id(0) * 64;
                if (off + 64 <= n) {
                    es::simd<float, 64> gx = ld_cached<float, 64>(reinterpret_cast<const uint8_t*>(g_io + off));
                    es::simd<float, 64> ux = ld_cached<float, 64>(reinterpret_cast<const uint8_t*>(u_in + off));
                    if (clamp_lim > 0.0f) {
                        gx = es::min<float>(gx, es::simd<float, 64>(clamp_lim));
                        ux = es::min<float>(es::max<float>(ux, es::simd<float, 64>(-clamp_lim)), es::simd<float, 64>(clamp_lim));
                    }
                    es::simd<float, 64> e = es::exp2(es::simd<float, 64>(gx * -1.44269504f)) + 1.0f;
                    st<float, 64>(reinterpret_cast<uint8_t*>(g_io + off), gx * es::inv(e) * ux);
                } else {
                    for (size_t i = off; i < n; ++i) {
                        float gx = g_io[i], ux = u_in[i];
                        if (clamp_lim > 0.0f) {
                            gx = gx > clamp_lim ? clamp_lim : gx;
                            ux = ux > clamp_lim ? clamp_lim : (ux < -clamp_lim ? -clamp_lim : ux);
                        }
                        es::simd<float, 1> gv(gx);
                        es::simd<float, 1> ev = es::exp2(es::simd<float, 1>(gv * -1.44269504f)) + 1.0f;
                        g_io[i] = static_cast<float>((gv * es::inv(ev))[0]) * ux;
                    }
                }
            });
    });
}

template <class FDn>
void launch_grouped_moe_proj(sycl::queue& q, const GroupedMoeItem* items, int nitems, int which_mat,
                             const uint8_t* act_all, float* out_packed, int N_out, int K_in,
                             const uint8_t* table) {
    const int n_panels = (N_out + 15) / 16;
    const size_t total = static_cast<size_t>(nitems) * n_panels;
    const size_t wg = pick_wg(total, 8);
#if HY4S_XE2_GRF_PROP
    sx::properties props{sycl::ext::intel::experimental::grf_size<128>};
#endif
    q.submit([&](sycl::handler& h) {
        h.parallel_for<KHy4Xe2GrpMoeDn<FDn>>(
            sycl::nd_range<1>(total, wg),
#if HY4S_XE2_GRF_PROP
            props,
#endif
            [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                const int id = static_cast<int>(it.get_global_id(0));
                const int ei = id / n_panels;
                const int r0 = (id % n_panels) * 16;
                const GroupedMoeItem item = items[ei];
                const int ntok = item.ntok;
                const int pbase = item.pbase;
                const uint8_t* mat = (which_mat == 0) ? item.gate : (which_mat == 1) ? item.up : item.down;
                if (ntok <= 0 || !mat) return;
                const size_t astr = act_tok_stride(FDn::A, K_in);
                for (int t0 = 0; t0 < ntok; t0 += 2) {
                    const int rem = (ntok - t0 < 2) ? (ntok - t0) : 2;
                    es::simd<uint64_t, 2> aptrs;
                    urange<2>([&](auto r) HY4_XE2_LAMBDA {
                        const int pi = pbase + t0 + (static_cast<int>(r) < rem ? static_cast<int>(r) : 0);
                        aptrs.template select<1, 1>(r) = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(act_all + static_cast<size_t>(pi) * astr));
                    });
                    es::simd<float, 32> out = gemv16<FDn, 2, Prefetch::None>(mat, K_in, r0, aptrs, table);
                    urange<2>([&](auto r) HY4_XE2_LAMBDA {
                        if (static_cast<int>(r) < rem) {
                            store_rows<16>(out_packed + static_cast<size_t>(pbase + t0 + r) * N_out, out.template select<16, 1>(16 * r), r0, N_out);
                        }
                    });
                }
            });
    });
}

inline const uint8_t* table_for_fmt(sycl::queue& q, int fmt) {
    switch (fmt) {
        case FMT_GGUF_IQ2_XXS: return gguf_dev_tables(q).iq2xxs_xe2;
        case FMT_GGUF_IQ2_XS:  return gguf_dev_tables(q).iq2xs_xe2;
        case FMT_GGUF_IQ2_S:   return gguf_dev_tables(q).iq2s_xe2;
        case FMT_GGUF_IQ3_XXS: return gguf_dev_tables(q).iq3xxs_xe2;
        case FMT_GGUF_IQ3_S:   return gguf_dev_tables(q).iq3s_xe2;
        case FMT_GGUF_IQ4_NL:
        case FMT_GGUF_IQ4_XS:  return gguf_dev_tables(q).iq4_xe2;
        default: return nullptr;
    }
}

inline const uint8_t* host_table_for_fmt(int fmt) {
    if (fmt == FMT_GGUF_IQ4_NL || fmt == FMT_GGUF_IQ4_XS) return gguf_host_tables().iq4_xe2;
    return nullptr;
}

template <class Fn>
bool dispatch_fmt_tag(int fmt, Fn&& fn) {
    switch (fmt) {
        case FMT_GGUF_Q1_0:    fn(FmtQ1_0{});    return true;
        case FMT_GGUF_Q2_K:    fn(FmtQ2K{});     return true;
        case FMT_GGUF_Q3_K:    fn(FmtQ3K{});     return true;
        case FMT_GGUF_Q4_K:    fn(FmtQ4K{});     return true;
        case FMT_GGUF_Q5_K:    fn(FmtQ5K{});     return true;
        case FMT_GGUF_Q6_K:    fn(FmtQ6K{});     return true;
        case FMT_GGUF_Q8_0:    fn(FmtQ8_0{});    return true;
        case FMT_GGUF_IQ2_XXS: fn(FmtIQ2XXS{});  return true;
        case FMT_GGUF_IQ2_XS:  fn(FmtIQ2XS{});   return true;
        case FMT_GGUF_IQ2_S:   fn(FmtIQ2S{});    return true;
        case FMT_GGUF_IQ3_XXS: fn(FmtIQ3XXS{});  return true;
        case FMT_GGUF_IQ3_S:   fn(FmtIQ3S{});    return true;
        case FMT_GGUF_IQ4_NL:  fn(FmtIQ4NL{});   return true;
        case FMT_GGUF_IQ4_XS:  fn(FmtIQ4XS{});   return true;
        default: return false;
    }
}

std::atomic<uint64_t> g_dpas_dense_gemm{0};
std::atomic<uint64_t> g_dpas_dense_gemv{0};
std::atomic<uint64_t> g_dpas_moe_dec{0};
std::atomic<uint64_t> g_dpas_moe_pf{0};
std::atomic<uint64_t> g_bf16_mv{0};
std::atomic<uint64_t> g_fused_rmsnorm_quant{0};
std::atomic<uint64_t> g_swiz64x128_q8{0};
std::atomic<uint64_t> g_swiz64x128_q4{0};
std::atomic<uint64_t> g_f32_esimd_gemm{0};

}  // namespace

// -----------------------------------------------------------------------------
// Public API Implementations
// -----------------------------------------------------------------------------
DispatchStats get_dispatch_stats() {
    DispatchStats s;
    s.dpas_dense_gemm = g_dpas_dense_gemm.load(std::memory_order_relaxed);
    s.dpas_dense_gemv = g_dpas_dense_gemv.load(std::memory_order_relaxed);
    s.dpas_moe_dec = g_dpas_moe_dec.load(std::memory_order_relaxed);
    s.dpas_moe_pf = g_dpas_moe_pf.load(std::memory_order_relaxed);
    s.bf16_mv = g_bf16_mv.load(std::memory_order_relaxed);
    s.fused_rmsnorm_quant = g_fused_rmsnorm_quant.load(std::memory_order_relaxed);
    s.swiz64x128_q8 = g_swiz64x128_q8.load(std::memory_order_relaxed);
    s.swiz64x128_q4 = g_swiz64x128_q4.load(std::memory_order_relaxed);
    s.f32_esimd_gemm = g_f32_esimd_gemm.load(std::memory_order_relaxed);
    return s;
}

void reset_dispatch_stats() {
    g_dpas_dense_gemm.store(0, std::memory_order_relaxed);
    g_dpas_dense_gemv.store(0, std::memory_order_relaxed);
    g_dpas_moe_dec.store(0, std::memory_order_relaxed);
    g_dpas_moe_pf.store(0, std::memory_order_relaxed);
    g_bf16_mv.store(0, std::memory_order_relaxed);
    g_fused_rmsnorm_quant.store(0, std::memory_order_relaxed);
    g_swiz64x128_q8.store(0, std::memory_order_relaxed);
    g_swiz64x128_q4.store(0, std::memory_order_relaxed);
    g_f32_esimd_gemm.store(0, std::memory_order_relaxed);
}
bool esimd_enabled() {
    static const bool on = [] {
        const char* v = std::getenv("HY4S_NO_XE2_ESIMD");
        if (v && v[0] == '1') return false;
        return dev_caps().is_xe2_plus;
    }();
    return on;
}

bool pack_supported(int fmt, int K) {
    switch (fmt) {
        case FMT_GGUF_Q8_0:
        case FMT_GGUF_IQ4_NL:
            return K > 0 && (K % 64) == 0;
        case FMT_GGUF_Q1_0:
            return K > 0 && (K % 128) == 0;
        case FMT_GGUF_Q2_K:
        case FMT_GGUF_Q3_K:
        case FMT_GGUF_Q4_K:
        case FMT_GGUF_Q5_K:
        case FMT_GGUF_Q6_K:
        case FMT_GGUF_IQ2_XXS:
        case FMT_GGUF_IQ2_XS:
        case FMT_GGUF_IQ2_S:
        case FMT_GGUF_IQ3_XXS:
        case FMT_GGUF_IQ3_S:
        case FMT_GGUF_IQ4_XS:
            return K > 0 && (K % 256) == 0;
        default: return false;
    }
}

size_t packed_bytes(int fmt, int N, int K) {
    size_t out = 0;
    dispatch_fmt_tag(fmt, [&](auto tag) {
        using F = decltype(tag);
        out = packed_bytes_t<F>(N, K);
    });
    return out;
}

void pack_weights_host(int fmt, const uint8_t* raw_gguf, uint8_t* packed_out, int N, int K) {
    const uint8_t* htbl = host_table_for_fmt(fmt);
    dispatch_fmt_tag(fmt, [&](auto tag) {
        using F = decltype(tag);
        pack_host_t<F>(raw_gguf, packed_out, N, K, htbl);
    });
}

void unpack_weights_host(int fmt, const uint8_t* packed_in, uint8_t* raw_gguf_out, int N, int K) {
    const uint8_t* htbl = host_table_for_fmt(fmt);
    dispatch_fmt_tag(fmt, [&](auto tag) {
        using F = decltype(tag);
        unpack_host_t<F>(packed_in, raw_gguf_out, N, K, htbl);
    });
}

size_t act_tok_stride(ActKind kind, int K) {
    const size_t kp = static_cast<size_t>(pad_to(K, 256));
    return (kp + (kind != ActKind::Q8_K ? (kp / 32) * 4 : (kp / 256) * 32) + 63) & ~size_t(63);
}

size_t act_grp_stride(ActKind kind, int K) {
    const size_t kp = static_cast<size_t>(pad_to(K, 256));
    return ((kp / 32) * 256 + (kind != ActKind::Q8_K ? (kp / 32) * 32 : (kp / 256) * (256 + 32)) + 63) & ~size_t(63);
}

size_t act_grp_bytes(ActKind kind, int M, int K) {
    return static_cast<size_t>((M + 7) / 8) * act_grp_stride(kind, K);
}

ActKind act_kind_for(int fmt) {
    return (fmt == FMT_GGUF_Q8_0 || fmt == FMT_GGUF_Q1_0 || fmt == FMT_GGUF_IQ4_NL) ? ActKind::Q8_0 : ActKind::Q8_K;
}

bool quantize_act_tokens(sycl::queue& q, ActKind kind, const float* x, uint8_t* act_out, int M, int K) {
    if (!esimd_enabled() || !x || !act_out || M <= 0 || K <= 0 || (K & 31) != 0) return false;
    if (kind == ActKind::Q8_0) launch_quant_tok<ActKind::Q8_0, float>(q, x, act_out, M, K);
    else                       launch_quant_tok<ActKind::Q8_K, float>(q, x, act_out, M, K);
    return true;
}

bool quantize_act_tokens_h(sycl::queue& q, ActKind kind, const half* x, uint8_t* act_out, int M, int K) {
    if (!esimd_enabled() || !x || !act_out || M <= 0 || K <= 0 || (K & 31) != 0) return false;
    if (kind == ActKind::Q8_0) launch_quant_tok<ActKind::Q8_0, half>(q, x, act_out, M, K);
    else                       launch_quant_tok<ActKind::Q8_K, half>(q, x, act_out, M, K);
    return true;
}

bool quantize_act_groups(sycl::queue& q, ActKind kind, const float* x, uint8_t* act_out, int M, int K) {
    if (!esimd_enabled() || !x || !act_out || M <= 0 || K <= 0 || (K & 31) != 0) return false;
    if (kind == ActKind::Q8_0) launch_quant_grp<ActKind::Q8_0, float>(q, x, act_out, M, K);
    else                       launch_quant_grp<ActKind::Q8_K, float>(q, x, act_out, M, K);
    return true;
}

bool quantize_act_groups_h(sycl::queue& q, ActKind kind, const half* x, uint8_t* act_out, int M, int K) {
    if (!esimd_enabled() || !x || !act_out || M <= 0 || K <= 0 || (K & 31) != 0) return false;
    if (kind == ActKind::Q8_0) launch_quant_grp<ActKind::Q8_0, half>(q, x, act_out, M, K);
    else                       launch_quant_grp<ActKind::Q8_K, half>(q, x, act_out, M, K);
    return true;
}

bool fused_rmsnorm_quant(sycl::queue& q, ActKind kind, const float* x, const float* w,
                         float* out_f32, half* out_f16, uint8_t* out_act,
                         int M, int K, float eps) {
    if (!esimd_enabled() || !x || M <= 0 || K <= 0 || (K & 255) != 0 || (K >> 8) > 64) return false;
    if (kind == ActKind::Q8_0) launch_fused_rmsnorm_q<ActKind::Q8_0>(q, x, w, out_f32, out_f16, out_act, M, K, eps);
    else                       launch_fused_rmsnorm_q<ActKind::Q8_K>(q, x, w, out_f32, out_f16, out_act, M, K, eps);
    g_fused_rmsnorm_quant.fetch_add(1, std::memory_order_relaxed);
    return true;
}

bool gemv_packed(sycl::queue& q, int fmt, const uint8_t* w_packed, const uint8_t* act_tok,
                 float* y, int M, int N, int K) {
    if (!esimd_enabled() || !w_packed || !act_tok || !y || M <= 0 || N <= 0 || !pack_supported(fmt, K)) return false;
    const uint8_t* tbl = table_for_fmt(q, fmt);
    const bool ok = dispatch_fmt_tag(fmt, [&](auto tag) {
        using F = decltype(tag);
        dispatch_gemv_packed<F>(q, w_packed, act_tok, y, M, N, K, tbl);
    });
    if (ok) g_dpas_dense_gemv.fetch_add(1, std::memory_order_relaxed);
    return ok;
}

bool gemm_packed(sycl::queue& q, int fmt, const uint8_t* w_packed, const uint8_t* act_grp,
                 float* y, int M, int N, int K) {
    if (!esimd_enabled() || !w_packed || !act_grp || !y || M <= 0 || N <= 0 || !pack_supported(fmt, K)) return false;
    const uint8_t* tbl = table_for_fmt(q, fmt);
    const bool ok = dispatch_fmt_tag(fmt, [&](auto tag) {
        using F = decltype(tag);
        // B2.5: QFN-class 64M x 128N PANEL_N=8 L2-swizzled GRF128 0-spill XMX DPAS dense prefill!
        if constexpr (std::is_same_v<F, FmtQ8_0>) {
            launch_gemm_q80_swiz64x128(q, w_packed, act_grp, y, M, N, K);
            g_swiz64x128_q8.fetch_add(1, std::memory_order_relaxed);
        } else if constexpr (std::is_same_v<F, FmtIQ4XS>) {
            // Cooperative 16-thread double-buffered SLM unpack (BM=128, BN=64, P=2, G=2) -> 16x less unpack ALU!
            launch_gemm_iq4xs_swiz128x64(q, w_packed, act_grp, y, M, N, K, tbl);
            g_swiz64x128_q4.fetch_add(1, std::memory_order_relaxed);
        } else if constexpr (std::is_same_v<F, FmtQ4K>) {
            // Native WP::u4 DPAS 32N x 16M/thread (P=2, G=2), WGM=4 x WGN=4 = 64M x 128N, PANEL_N=8!
            launch_gemm_packed_swiz64x128<F, 2, 2, 4, 4>(q, w_packed, act_grp, y, M, N, K, tbl);
            g_swiz64x128_q4.fetch_add(1, std::memory_order_relaxed);
        } else if constexpr (std::is_same_v<F, FmtIQ4NL> || std::is_same_v<F, FmtQ1_0>) {
            // 16N x 32M/thread (P=1, G=4), WGM=2 x WGN=8 = 64M x 128N WG, PANEL_N=8 L2 swizzle!
            launch_gemm_packed_swiz64x128<F, 1, 4, 2, 8>(q, w_packed, act_grp, y, M, N, K, tbl);
            g_swiz64x128_q4.fetch_add(1, std::memory_order_relaxed);
        } else {
            // 16N x 16M/thread (P=1, G=2), WGM=4 x WGN=8 = 64M x 128N WG, PANEL_N=8 L2 swizzle (0 B spills @ GRF128!)
            launch_gemm_packed_swiz64x128<F, 1, 2, 4, 8>(q, w_packed, act_grp, y, M, N, K, tbl);
        }
    });
    if (ok) g_dpas_dense_gemm.fetch_add(1, std::memory_order_relaxed);
    return ok;
}

bool gemm_f32_xe2(sycl::queue& q, const float* w_f32, const half* x_f16, const float* x_f32,
                  float* y, int M, int N, int K) {
    if (!esimd_enabled() || !w_f32 || !y || (!x_f16 && !x_f32) || M < 16 || N <= 0 || K <= 0) return false;
    if (x_f32) {
        if (N >= 64) launch_f32_gemm_t<float, 4>(q, w_f32, x_f32, y, M, N, K);
        else         launch_f32_gemm_t<float, 1>(q, w_f32, x_f32, y, M, N, K);
    } else {
        if (N >= 64) launch_f32_gemm_t<half, 4>(q, w_f32, x_f16, y, M, N, K);
        else         launch_f32_gemm_t<half, 1>(q, w_f32, x_f16, y, M, N, K);
    }
    g_f32_esimd_gemm.fetch_add(1, std::memory_order_relaxed);
    return true;
}

bool gemv_raw_gguf(sycl::queue& q, int fmt, const uint8_t* w_raw, const float* x_f32, const half* x_f16,
                   float* y, int M, int N, int K) {
    if (!esimd_enabled() || !w_raw || !y || M <= 0 || N <= 0 || K <= 0) return false;
    if (fmt == FMT_GGUF_BF16) {
        if ((K & 63) != 0 || (!x_f32 && !x_f16)) return false;
        const uint16_t* wb = reinterpret_cast<const uint16_t*>(w_raw);
        const bool use_split4 = (N <= 2048) && ((K >> 6) >= 8);
        for (int m0 = 0; m0 < M; ) {
            const int rem = M - m0;
            const float* xf = x_f32 ? (x_f32 + static_cast<size_t>(m0) * K) : nullptr;
            const half*  xh = x_f16 ? (x_f16 + static_cast<size_t>(m0) * K) : nullptr;
            float* ym = y + static_cast<size_t>(m0) * N;
            if (rem == 1) {
                if (use_split4) launch_bf16_mv_t<1, 4>(q, wb, xf, xh, ym, 1, N, K);
                else            launch_bf16_mv_t<1, 1>(q, wb, xf, xh, ym, 1, N, K);
                m0 += 1;
            } else if (rem <= 4) {
                if (use_split4) launch_bf16_mv_t<4, 4>(q, wb, xf, xh, ym, rem, N, K);
                else            launch_bf16_mv_t<4, 1>(q, wb, xf, xh, ym, rem, N, K);
                m0 += rem;
            } else {
                const int take = std::min(rem, 8);
                if (use_split4) launch_bf16_mv_t<8, 4>(q, wb, xf, xh, ym, take, N, K);
                else            launch_bf16_mv_t<8, 1>(q, wb, xf, xh, ym, take, N, K);
                m0 += take;
            }
        }
        g_bf16_mv.fetch_add(1, std::memory_order_relaxed);
        return true;
    }
    return false;
}

bool gemm_bf16(sycl::queue& q, const uint16_t* w_bf16, const half* x_f16, const float* x_f32,
               float* y, int M, int N, int K) {
    if (!esimd_enabled() || !w_bf16 || !y || (!x_f16 && !x_f32) || M <= 0 || N <= 0 || (K & 63) != 0) return false;
    // Chunk into R=8 waves of our 0-spill 64-wide ESIMD BF16 kernel (high throughput, 0 B spills, zero SLM overhead).
    return gemv_raw_gguf(q, FMT_GGUF_BF16, reinterpret_cast<const uint8_t*>(w_bf16), x_f32, x_f16, y, M, N, K);
}

bool moe_decode_fused_mixed(sycl::queue& q, int gate_fmt, int up_fmt, int dn_fmt,
                            const MoeJob* d_jobs, int njobs, int max_ntok,
                            const uint8_t* d_act_gate, const uint8_t* d_act_up,
                            float* d_gu_tmp, uint8_t* d_h_act,
                            float* d_y, int M, int D, int F, float swiglu_clamp) {
    if (!esimd_enabled() || njobs <= 0 || M <= 0 || M > kMaxTok || max_ntok <= 0 || max_ntok > kMaxTok) return false;
    if (!pack_supported(gate_fmt, D) || !pack_supported(up_fmt, D) || !pack_supported(dn_fmt, F)) return false;
    if ((F & 255) != 0 || (D & 255) != 0) return false;

    const int R_eff = std::max(max_ntok, M);
    const int R = (R_eff <= 1) ? 1 : (R_eff <= 2) ? 2 : 4;
    const ActKind out_act = act_kind_for(dn_fmt);
    const uint8_t* dn_tbl = table_for_fmt(q, dn_fmt);

    if (gate_fmt == up_fmt) {
        const uint8_t* gu_tbl = table_for_fmt(q, gate_fmt);
        bool ok1 = dispatch_fmt_tag(gate_fmt, [&](auto tag) {
            using FGu = decltype(tag);
            auto run_r = [&](auto rtag) {
                constexpr int RV = decltype(rtag)::value;
                if (out_act == ActKind::Q8_0) launch_moe_gu_t<FGu, ActKind::Q8_0, RV>(q, d_jobs, njobs, d_act_gate, d_h_act, D, F, swiglu_clamp, gu_tbl);
                else                          launch_moe_gu_t<FGu, ActKind::Q8_K, RV>(q, d_jobs, njobs, d_act_gate, d_h_act, D, F, swiglu_clamp, gu_tbl);
            };
            if (R == 1) run_r(std::integral_constant<int, 1>{});
            else if (R == 2) run_r(std::integral_constant<int, 2>{});
            else run_r(std::integral_constant<int, 4>{});
        });
        if (!ok1) return false;
    } else {
        if (!d_gu_tmp || !d_act_gate || !d_act_up) return false;
        const size_t half_floats = static_cast<size_t>(njobs) * R * F;
        float* g_buf = d_gu_tmp;
        float* u_buf = d_gu_tmp + half_floats;
        const uint8_t* g_tbl = table_for_fmt(q, gate_fmt);
        const uint8_t* u_tbl = table_for_fmt(q, up_fmt);
        bool okg = dispatch_fmt_tag(gate_fmt, [&](auto tag) {
            using FG = decltype(tag);
            launch_moe_single_t<FG>(q, d_jobs, njobs, R, 0, d_act_gate, g_buf, D, F, g_tbl);
        });
        bool oku = dispatch_fmt_tag(up_fmt, [&](auto tag) {
            using FU = decltype(tag);
            launch_moe_single_t<FU>(q, d_jobs, njobs, R, 1, d_act_up, u_buf, D, F, u_tbl);
        });
        if (!okg || !oku) return false;
        if (out_act == ActKind::Q8_0) launch_moe_swiglu_quant_t<ActKind::Q8_0>(q, d_jobs, njobs, R, g_buf, u_buf, d_h_act, F, swiglu_clamp);
        else                          launch_moe_swiglu_quant_t<ActKind::Q8_K>(q, d_jobs, njobs, R, g_buf, u_buf, d_h_act, F, swiglu_clamp);
    }

    const bool ok = dispatch_fmt_tag(dn_fmt, [&](auto tag) {
        using FDn = decltype(tag);
        if (R == 1) launch_moe_dn_t<FDn, 1>(q, d_jobs, njobs, d_h_act, d_y, M, D, F, dn_tbl);
        else if (R == 2) launch_moe_dn_t<FDn, 2>(q, d_jobs, njobs, d_h_act, d_y, M, D, F, dn_tbl);
        else launch_moe_dn_t<FDn, 4>(q, d_jobs, njobs, d_h_act, d_y, M, D, F, dn_tbl);
    });
    if (ok) g_dpas_moe_dec.fetch_add(1, std::memory_order_relaxed);
    return ok;
}

bool moe_decode_fused(sycl::queue& q, int gu_fmt, int dn_fmt,
                      const MoeJob* d_jobs, int njobs, int max_ntok,
                      const uint8_t* d_act_in, uint8_t* d_h_act,
                      float* d_y, int M, int D, int F, float swiglu_clamp) {
    return moe_decode_fused_mixed(q, gu_fmt, gu_fmt, dn_fmt, d_jobs, njobs, max_ntok,
                                  d_act_in, d_act_in, nullptr, d_h_act, d_y, M, D, F, swiglu_clamp);
}

bool moe_prefill_grouped_mixed(sycl::queue& q, int gate_fmt, int up_fmt, int dn_fmt,
                               const GroupedMoeItem* d_items, int nitems, int P,
                               const float* d_z_packed, float* d_h_buf, float* d_u_buf,
                               float* d_y_packed, uint8_t* d_act_scratch, size_t act_scratch_bytes,
                               int D, int F, float swiglu_clamp) {
    if (!esimd_enabled() || nitems <= 0 || P <= 0) return false;
    if (!pack_supported(gate_fmt, D) || !pack_supported(up_fmt, D) || !pack_supported(dn_fmt, F)) return false;

    const ActKind g_act = act_kind_for(gate_fmt);
    const ActKind u_act = act_kind_for(up_fmt);
    const ActKind dn_act = act_kind_for(dn_fmt);
    const size_t need = std::max({
        static_cast<size_t>(P) * act_tok_stride(g_act, D),
        static_cast<size_t>(P) * act_tok_stride(u_act, D),
        static_cast<size_t>(P) * act_tok_stride(dn_act, F)
    });
    if (act_scratch_bytes < need) return false;

    if (gate_fmt == up_fmt) {
        if (!quantize_act_tokens(q, g_act, d_z_packed, d_act_scratch, P, D)) return false;
        const uint8_t* gu_tbl = table_for_fmt(q, gate_fmt);
        bool ok1 = dispatch_fmt_tag(gate_fmt, [&](auto tag) {
            using FGu = decltype(tag);
            launch_grouped_moe_gu<FGu>(q, d_items, nitems, d_act_scratch, d_h_buf, D, F, swiglu_clamp, gu_tbl);
        });
        if (!ok1) return false;
    } else {
        if (!d_u_buf) return false;
        if (!quantize_act_tokens(q, g_act, d_z_packed, d_act_scratch, P, D)) return false;
        const uint8_t* g_tbl = table_for_fmt(q, gate_fmt);
        bool okg = dispatch_fmt_tag(gate_fmt, [&](auto tag) {
            using FG = decltype(tag);
            launch_grouped_moe_proj<FG>(q, d_items, nitems, 0, d_act_scratch, d_h_buf, F, D, g_tbl);
        });
        if (!okg) return false;
        if (u_act != g_act) {
            if (!quantize_act_tokens(q, u_act, d_z_packed, d_act_scratch, P, D)) return false;
        }
        const uint8_t* u_tbl = table_for_fmt(q, up_fmt);
        bool oku = dispatch_fmt_tag(up_fmt, [&](auto tag) {
            using FU = decltype(tag);
            launch_grouped_moe_proj<FU>(q, d_items, nitems, 1, d_act_scratch, d_u_buf, F, D, u_tbl);
        });
        if (!oku) return false;
        launch_grp_swiglu_inplace(q, d_h_buf, d_u_buf, static_cast<size_t>(P) * F, swiglu_clamp);
    }

    if (!quantize_act_tokens(q, dn_act, d_h_buf, d_act_scratch, P, F)) return false;
    const uint8_t* dn_tbl = table_for_fmt(q, dn_fmt);
    const bool ok = dispatch_fmt_tag(dn_fmt, [&](auto tag) {
        using FDn = decltype(tag);
        launch_grouped_moe_proj<FDn>(q, d_items, nitems, 2, d_act_scratch, d_y_packed, D, F, dn_tbl);
    });
    if (ok) g_dpas_moe_pf.fetch_add(1, std::memory_order_relaxed);
    return ok;
}

bool moe_prefill_grouped(sycl::queue& q, int gu_fmt, int dn_fmt,
                         const GroupedMoeItem* d_items, int nitems, int P,
                         const float* d_z_packed, float* d_h_buf, float* d_y_packed,
                         uint8_t* d_act_scratch, size_t act_scratch_bytes,
                         int D, int F, float swiglu_clamp) {
    return moe_prefill_grouped_mixed(q, gu_fmt, gu_fmt, dn_fmt, d_items, nitems, P,
                                     d_z_packed, d_h_buf, nullptr, d_y_packed,
                                     d_act_scratch, act_scratch_bytes, D, F, swiglu_clamp);
}

void DenseScratch::ensure(sycl::queue& q, size_t need) {
    if (need <= act_bytes && act != nullptr) return;
    q.wait_and_throw();
    if (act) sycl::free(act, q);
    act_bytes = std::max<size_t>(need, 32u << 20);
    act = sycl::malloc_device<uint8_t>(act_bytes, q);
    if (!act) {
        std::fprintf(stderr, "[xe2] failed to allocate %zu B activation scratch\n", act_bytes);
        std::abort();
    }
}

void DenseScratch::ensure_dec(sycl::queue& q, size_t need) {
    if (need <= act_dec_bytes && act_dec != nullptr) return;
    // Allocate a generous 2 MiB decode buffer on first use (covers M<=8, K<=131072) so command_graph pointers never reallocate!
    q.wait_and_throw();
    if (act_dec) sycl::free(act_dec, q);
    act_dec_bytes = std::max<size_t>(need, 2u << 20);
    act_dec = sycl::malloc_device<uint8_t>(act_dec_bytes, q);
    if (!act_dec) {
        std::fprintf(stderr, "[xe2] failed to allocate %zu B decode activation scratch\n", act_dec_bytes);
        std::abort();
    }
}

void DenseScratch::release(sycl::queue& q) {
    if (act) {
        sycl::free(act, q);
        act = nullptr;
        act_bytes = 0;
    }
    if (act_dec) {
        sycl::free(act_dec, q);
        act_dec = nullptr;
        act_dec_bytes = 0;
    }
}

bool linear_gguf_xe2(sycl::queue& q, int fmt, const void* W, bool is_packed,
                     int N, int K, const half* X_h, const float* X_f, float* Y, int M,
                     DenseScratch& scratch) {
    if (!esimd_enabled() || !W || !Y || M <= 0 || N <= 0 || K <= 0) return false;
    if (fmt == FMT_GGUF_F32 && M >= 16) {
        return gemm_f32_xe2(q, static_cast<const float*>(W), X_h, X_f, Y, M, N, K);
    }
    if (fmt == FMT_GGUF_BF16) {
        // B1.1: Gate bf16_gemm_xmx_v2 to M >= 9 (prefill 64x128 XMX) or M >= 5 && N >= 4096 (verify lm_head),
        // keeping 4-way K-split KHy4Xe2Bf16Mv for M=1..4 lm_head and all 41 N=512 MoE routers!
        if ((K & 15) == 0 && (M >= 9 || (M >= 5 && N >= 4096))) {
            const size_t need = static_cast<size_t>(M) * static_cast<size_t>(K) * sizeof(uint16_t);
            uint8_t* abuf = nullptr;
            size_t abytes = 0;
            if (M <= 8) {
                scratch.ensure_dec(q, need);
                abuf = scratch.act_dec;
                abytes = scratch.act_dec_bytes;
            } else {
                scratch.ensure(q, need);
                abuf = scratch.act;
                abytes = scratch.act_bytes;
            }
            if (mla_v2::bf16_gemm_xmx_v2(q, static_cast<const uint16_t*>(W), nullptr, X_h, X_f, Y, M, N, K,
                                         reinterpret_cast<uint16_t*>(abuf), abytes)) {
                return true;
            }
        }
        if ((K & 63) != 0) return false;
        return gemv_raw_gguf(q, FMT_GGUF_BF16, static_cast<const uint8_t*>(W), X_f, X_h, Y, M, N, K);
    }
    if (is_packed && pack_supported(fmt, K)) {
        const ActKind ak = act_kind_for(fmt);
        if (M <= 8) {
            scratch.ensure_dec(q, static_cast<size_t>(M) * act_tok_stride(ak, K));
            bool qok = X_f ? quantize_act_tokens(q, ak, X_f, scratch.act_dec, M, K)
                           : quantize_act_tokens_h(q, ak, X_h, scratch.act_dec, M, K);
            if (!qok) return false;
            return gemv_packed(q, fmt, static_cast<const uint8_t*>(W), scratch.act_dec, Y, M, N, K);
        } else {
            scratch.ensure(q, act_grp_bytes(ak, M, K));
            bool qok = X_f ? quantize_act_groups(q, ak, X_f, scratch.act, M, K)
                           : quantize_act_groups_h(q, ak, X_h, scratch.act, M, K);
            if (!qok) return false;
            return gemm_packed(q, fmt, static_cast<const uint8_t*>(W), scratch.act, Y, M, N, K);
        }
    }
    // Raw un-repacked Q4_K / Q8_0 fallback on Xe2 ESIMD (no repacking needed)
    if (!is_packed && (fmt == FMT_GGUF_Q4_K || fmt == FMT_GGUF_Q8_0) && (K & 255) == 0) {
        uint8_t* abuf = nullptr;
        if (M <= 8) {
            scratch.ensure_dec(q, static_cast<size_t>(M) * act_tok_stride(ActKind::Q8_0, K));
            abuf = scratch.act_dec;
        } else {
            scratch.ensure(q, static_cast<size_t>(M) * act_tok_stride(ActKind::Q8_0, K));
            abuf = scratch.act;
        }
        bool qok = X_f ? quantize_act_tokens(q, ActKind::Q8_0, X_f, abuf, M, K)
                       : quantize_act_tokens_h(q, ActKind::Q8_0, X_h, abuf, M, K);
        if (!qok) return false;
        const size_t ld = gguf_row_bytes(fmt, K);
        const int nt = (N + 15) / 16;
        const bool split4 = (nt < 384) && ((K >> 8) >= 4);
        const size_t astr = act_tok_stride(ActKind::Q8_0, K);
        for (int m0 = 0; m0 < M; ) {
            const int rem = M - m0;
            const int take = std::min(rem, 4);
            const uint8_t* am = abuf + static_cast<size_t>(m0) * astr;
            float* ym = Y + static_cast<size_t>(m0) * N;
            auto run_raw = [&](auto type_tag) {
                constexpr int TV = decltype(type_tag)::value;
                if (take == 1) {
                    if (split4) launch_raw_mv_t<TV, 1, 4>(q, static_cast<const uint8_t*>(W), ld, am, ym, 1, N, K);
                    else        launch_raw_mv_t<TV, 1, 1>(q, static_cast<const uint8_t*>(W), ld, am, ym, 1, N, K);
                } else if (take == 2) {
                    if (split4) launch_raw_mv_t<TV, 2, 4>(q, static_cast<const uint8_t*>(W), ld, am, ym, 2, N, K);
                    else        launch_raw_mv_t<TV, 2, 1>(q, static_cast<const uint8_t*>(W), ld, am, ym, 2, N, K);
                } else {
                    if (split4) launch_raw_mv_t<TV, 4, 4>(q, static_cast<const uint8_t*>(W), ld, am, ym, take, N, K);
                    else        launch_raw_mv_t<TV, 4, 1>(q, static_cast<const uint8_t*>(W), ld, am, ym, take, N, K);
                }
            };
            if (fmt == FMT_GGUF_Q4_K) run_raw(std::integral_constant<int, FMT_GGUF_Q4_K>{});
            else                      run_raw(std::integral_constant<int, FMT_GGUF_Q8_0>{});
            m0 += take;
        }
        return true;
    }
    return false;
}

}  // namespace xe2
}  // namespace hy4s
