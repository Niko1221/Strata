// SPDX-License-Identifier: MIT
// sy_xe2_esimd.dp.cpp - Wave-2 / Wave-3 Intel Xe2 Battlemage (bmg-g31 / bmg-g21) GRF128 0-spill ESIMD XMX DPAS kernels
// for Hy4.1-Flash native GGUF formats: Q4_K(12), Q6_K(14), Q8_0(8), Q3_K(11), IQ2_XXS(16), IQ3_XXS(18), BF16(30).
//
// Engineering invariants:
//   * Use GRF128 by default and GRF256 for the 32 independent dot products in a prefill panel.
//   * Uses exact kBiasBits (0x4B400000 = 12582912.0f) DPAS accumulation trick + ternary FMA mul_add + subnormal-safe fp16_to_f32.
//   * Runtime-gated by dev_caps().is_xe2_plus so older Intel Arc (acm_g10 / spir64) cleanly uses sy_gguf_portable.h.
//   * 100% cleanroom Strata implementation.

#include "sy_xe2_esimd.hpp"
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
#include <array>
#include <cassert>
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

enum class WP : int { u4 = 0, s8 = 1, u8 = 2 };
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
// Each seven-bit sign group occupies two bits per byte in a Xe2 tile.
// The four omitted parity bits are reconstructed on device. Store the four
// scale bits directly in those positions instead of computing parity on the host.
inline uint32_t iq_signs_and_scale(uint32_t c) {
    static constexpr auto signs = [] {
        std::array<uint32_t, 128> table{};
        for (unsigned i = 0; i < table.size(); ++i)
            for (int j = 0; j < 7; ++j) table[i] |= ((i >> j) & 1u) << sign_at(j);
        return table;
    }();
    static constexpr auto scales = [] {
        std::array<uint32_t, 16> table{};
        for (unsigned i = 0; i < table.size(); ++i)
            for (int j = 0; j < 4; ++j) table[i] |= ((i >> j) & 1u) << (25 + 2 * j);
        return table;
    }();
    return signs[c & 127u] | (signs[(c >> 7) & 127u] << 2) |
           (signs[(c >> 14) & 127u] << 4) | (signs[(c >> 21) & 127u] << 6) | scales[c >> 28];
}
inline uint32_t gather_bits(uint32_t x) {
    uint32_t v = 0;
    for (int j = 0; j < 32; ++j) v |= ((x >> sign_at(j)) & 1u) << j;
    return v;
}
inline void put4(uint8_t* sb, int r, int j, unsigned v) {
    sb[(j / 8) * 64 + r * 4 + (j % 8) / 2] |= static_cast<uint8_t>(v << ((j % 2) * 4));
}
inline unsigned get4(const uint8_t* sb, int r, int j) {
    return (sb[(j / 8) * 64 + r * 4 + (j % 8) / 2] >> ((j % 2) * 4)) & 15u;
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
        // The final panel can end exactly at a device allocation boundary.
        // A Q8_0 tile, for example, has four full blocks and one cache line.
        static_assert(BYTES > 0 && BYTES % 64 == 0);
        constexpr int blocks = BYTES / 256;
        urange<blocks>([&](auto i) HY4_XE2_LAMBDA { pf<PF, 64>(p + 256 * i); });
        if constexpr (BYTES % 256 != 0) {
            urange<(BYTES % 256) / 64>([&](auto i) HY4_XE2_LAMBDA {
                pf<PF, 16>(p + 256 * blocks + 64 * i);
            });
        }
    }
}

template <WP P, int R, int NW>
HY4_XE2_FN es::simd<int, 16 * R> dpas(es::simd<int, 16 * R> acc, es::simd<uint32_t, NW> w, es::simd<int8_t, 32 * R> a) {
    using T = es::xmx::dpas_argument_type;
    constexpr T p = (P == WP::u4) ? T::u4 : (P == WP::u8) ? T::u8 : T::s8;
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
    static constexpr bool MINS = false, WITH_HEAD = true;

    static void pack(const uint8_t* b, uint8_t* t, int r, int) {
        put_unit(t, r, b, 0.125f);
        for (int s = 0; s < 8; ++s) {
            const uint32_t a = h_rd32(b + 2 + 8 * s), c = h_rd32(b + 6 + 8 * s);
            h_wr32(t + HB + s * SB + r * 4, a);
            h_wr32(t + SG + s * 64 + r * 4, iq_signs_and_scale(c));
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
    static constexpr bool MINS = false, WITH_HEAD = true;

    static void pack(const uint8_t* b, uint8_t* t, int r, int) {
        put_unit(t, r, b, 0.25f);
        for (int s = 0; s < 8; ++s) {
            const uint32_t c = h_rd32(b + 66 + 4 * s);
            for (int i = 0; i < 8; ++i) t[HB + s * SB + (i % 2) * 64 + r * 4 + (i / 2)] = b[2 + 8 * s + i];
            h_wr32(t + SG + s * 64 + r * 4, iq_signs_and_scale(c));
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

template <class F> constexpr int tiles_k(int K) { return (K + F::TW - 1) / F::TW; }
template <class F> constexpr size_t panel_stride_t(int K) { return static_cast<size_t>(tiles_k<F>(K)) * F::TB; }
template <class F> constexpr size_t packed_bytes_t(int N, int K) {
    return static_cast<size_t>(pad_to(N, kRowPad) / 16) * panel_stride_t<F>(K);
}

template <class F>
void pack_host_t(const uint8_t* raw, uint8_t* out, int N, int K) {
    // IQ tiles overwrite every byte when the panel has no padded rows.
    if (!(std::is_same_v<F, FmtIQ2XXS> || std::is_same_v<F, FmtIQ3XXS>) || N % kRowPad != 0)
        std::memset(out, 0, packed_bytes_t<F>(N, K));
    const int nb = K / F::BW;
    const size_t ps = panel_stride_t<F>(K);
    for (int r = 0; r < N; ++r) {
        for (int b = 0; b < nb; ++b) {
            const uint8_t* from = raw + (static_cast<size_t>(r) * nb + b) * F::BB;
            uint8_t* to = out + static_cast<size_t>(r / 16) * ps + static_cast<size_t>((b * F::BW) / F::TW) * F::TB;
            F::pack(from, to, r % 16, ((b * F::BW) % F::TW) / 32);
        }
    }
}

template <class F>
void unpack_host_t(const uint8_t* packed, uint8_t* raw, int N, int K) {
    const int nb = K / F::BW;
    const size_t ps = panel_stride_t<F>(K);
    for (int r = 0; r < N; ++r) {
        for (int b = 0; b < nb; ++b) {
            const uint8_t* from = packed + static_cast<size_t>(r / 16) * ps + static_cast<size_t>((b * F::BW) / F::TW) * F::TB;
            uint8_t* to = raw + (static_cast<size_t>(r) * nb + b) * F::BB;
            F::unpack(from, to, r % 16, ((b * F::BW) % F::TW) / 32);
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

// A 1536-column Q8_K activation has six 256-byte groups, then six
// 32-byte scale records. Each full tile starts on a 64-byte boundary.
HY4_XE2_FN es::simd<uint32_t, 128> iq_block_16(const uint8_t* src, int offset) {
    constexpr unsigned pitch = 1536 + 6 * 32;
    static_assert(pitch % 64 == 0);
    return es::load_2d<uint32_t, 8, 16, 1, false, false>(
        reinterpret_cast<const uint32_t*>(src), pitch - 1, 15, pitch - 1, offset / 4, 0);
}

// Use one codebook expansion for two DPAS groups. Both groups read ordinary
// token-major Q8_K records and accumulate in the original sub-block order.
template <class F, bool Block>
HY4_XE2_FN void iq_pair_tile(es::simd<float, 256>& acc, const uint8_t* p, const es::simd<uint64_t, 16> act,
                             int t, int kp, typename F::Regs& regs) {
    static_assert(F::A == ActKind::Q8_K && F::TW == 256 && F::NG == 1 && !F::MINS);
    auto prep = F::prepare(ld_run<F::HB / 4, true>(p));
    es::simd<float, 16> scale;
    const auto* first = reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(static_cast<uint64_t>(act[0])));
    if constexpr (Block) {
        auto rec = iq_block_16(first, kp + t * 32);
        scale = rec.template bit_cast_view<float>().template select<16, 8>(4);
    } else {
        urange<16>([&](auto r) HY4_XE2_LAMBDA {
            const uint8_t* x = reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(static_cast<uint64_t>(act[r])));
            auto rec = ld_cached<uint32_t, 8>(x + kp + static_cast<size_t>(t) * 32);
            scale.template select<1, 1>(r) = rec.template bit_cast_view<float>().template select<1, 1>(4);
        });
    }
    urange<8>([&](auto sub) HY4_XE2_LAMBDA {
        auto raw = ld_run<F::SB / 4, true>(p + F::HB + static_cast<int>(sub) * F::SB);
        auto w = expand_w<F, sub>(raw, regs, prep);
        es::simd<float, 16> s, bias;
        sub_scales<F, sub>(prep, s, bias);
        es::simd<uint32_t, 128> panel;
        if constexpr (Block) panel = iq_block_16(first, t * 256 + sub * 32);
        urange<2>([&](auto g) HY4_XE2_LAMBDA {
            es::simd<int8_t, 256> a;
            if constexpr (Block) {
                a = panel.template bit_cast_view<int8_t>().template select<256, 1>(g * 256);
            } else {
                urange<8>([&](auto r) HY4_XE2_LAMBDA {
                    auto* x = reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(static_cast<uint64_t>(act[g * 8 + r])));
                    auto v = ld_cached<uint32_t, 8>(x + (static_cast<size_t>(t) * 8 + sub) * 32);
                    a.template select<32, 1>(32 * r) = v.template bit_cast_view<int8_t>();
                });
            }
            const es::simd<float, 8> d = scale.template select<8, 1>(8 * g);
            mac_sub<F, 8, 1>(acc, g * 128, w, s, bias, a, d);
        });
    });
}

template <class F, int R, Prefetch PF, bool Block = false>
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
        if constexpr (R == 16) iq_pair_tile<F, Block>(acc, p, act, t, kp, regs);
        else decode_tile_stream<F, R>(acc, p, act, t, kp, regs);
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
        // The two-panel tile already has independent loads in flight.
        if (P == 1 && t + 2 < nt) {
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
template <class F, int P, int G, bool Stripe> class KHy4Xe2Gemm;
template <class FGu, ActKind OutAct, int R> class KHy4Xe2MoeGu;
template <class FDn, int R> class KHy4Xe2MoeDn;
template <int TYPE, int R, int S> class KHy4Xe2RawMv;
template <int R, int S, int Active> class KHy4Xe2Bf16Mv;
class KHy4Xe2PairDown;
class KHy4Xe2VerifyDown;
class KHy4ExpandPanel;
template <int S, class X> class KHy4Xe2Bf16Panel;
class KHy4Xe2Bf16Gemm;
template <class FGu, ActKind OutAct, int R, int Parts, bool Block> class KHy4Xe2GrpMoeGu;
template <class FDn, int R, int Parts, bool Block> class KHy4Xe2GrpMoeDn;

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

// Single-row attention output. Four 16-row tiles share a 256-value
// activation load. Each split visits the same 32-column blocks, in order.
class KHy4Q8Out;
inline void launch_q8_out(sycl::queue& q, const uint8_t* w, const uint8_t* act, float* y, int N, int K) {
    using F = FmtQ8_0;
    static_assert(F::TW == 64 && F::SB == 512);
#if HY4S_XE2_GRF_PROP
    sx::properties props{sycl::ext::intel::experimental::grf_size<128>};
#endif
    q.submit([&](sycl::handler& h) {
        h.parallel_for<KHy4Q8Out>(
            sycl::nd_range<1>((N / 16) * 4, 4),
#if HY4S_XE2_GRF_PROP
            props,
#endif
            [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                const int g = (int)it.get_group(0), part = (int)it.get_local_id(0);
                const int length = K / (F::TW * 4), first = part * length;
                const uint8_t* panel = w + (size_t)g * panel_stride_t<F>(K);
                es::simd<float, 16> acc(0.0f);
                for (int t = first; t < first + length; t += 4) {
                    auto x = ld_cached<uint32_t, 64>(act + t * 64);
                    auto d = ld_cached<uint32_t, 8>(act + K + t * 8);
                    urange<4>([&](auto i) HY4_XE2_LAMBDA {
                        const uint8_t* tile = panel + (size_t)(t + i) * F::TB;
                        auto prep = F::prepare(ld_run<F::HB / 4, true>(tile));
                        urange<2>([&](auto j) HY4_XE2_LAMBDA {
                            auto packed = ld_run<F::WD, true>(tile + F::HB + j * F::SB);
                            es::simd<int8_t, 32> a = x.template bit_cast_view<int8_t>().template select<32, 1>((2 * i + j) * 32);
                            es::simd<float, 1> scale = d.template bit_cast_view<float>().template select<1, 1>(2 * i + j);
                            es::simd<float, 16> s, nb;
                            sub_scales<F, j>(prep, s, nb);
                            mac_sub<F, 1, 1>(acc, 0, packed, s, nb, a, scale);
                        });
                    });
                }
                es::slm_init<4 * 64>();
                if (part != 0) es::slm_block_store<float, 16>(part * 64, acc);
                es::barrier();
                if (part != 0) return;
                urange<3>([&](auto i) HY4_XE2_LAMBDA {
                    acc += es::slm_block_load<float, 16>((i + 1) * 64);
                });
                store_rows<16>(y, acc, g * 16, N);
            });
    });
}


template <class F>
void dispatch_gemv_packed(sycl::queue& q, const uint8_t* w, const uint8_t* act, float* y,
                          int M, int N, int K, const uint8_t* table) {
    const int nt = (N + 15) / 16;
    const bool use_split4 = (nt < 384) && (tiles_k<F>(K) >= 4 * F::U);
    if constexpr (std::is_same_v<F, FmtQ8_0>) {
        if (M == 1 && N == 3072 && (K == 8192 || K == 16384) && dev_caps().is_bmg) {
            launch_q8_out(q, w, act, y, N, K);
            return;
        }
        // Process both halves of a verification window in one pass over
        // the packed weights, with the same split boundaries and sum order.
        if (M > 4 && M <= 8 && N >= 3072 && dev_caps().is_bmg) {
            if (use_split4) launch_gemv_packed_t<F, 8, 4>(q, w, act, y, M, N, K, table);
            else            launch_gemv_packed_t<F, 8, 1>(q, w, act, y, M, N, K, table);
            return;
        }
    }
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

template <class F, int P, int G, bool Stripe = false>
void launch_gemm_packed_t(sycl::queue& q, const uint8_t* w, const uint8_t* act, float* y,
                          int M, int N, int K, const uint8_t* table) {
    const int np = (N + 16 * P - 1) / (16 * P);
    const int ntg = (M + 8 * G - 1) / (8 * G);
    if constexpr (Stripe) {
        static_assert(G == 4 && (P == 1 || P == 2));
        assert(ntg % 32 == 0 && np % (4 / P) == 0);
    }
    const size_t total = static_cast<size_t>(np) * ntg;
    size_t l = std::min<size_t>(np, 32);
    while (l > 1 && (np % l) != 0) --l;
#if HY4S_XE2_GRF_PROP
    sx::properties props{sycl::ext::intel::experimental::grf_size<(P == 2 ? 256 : 128)>};
#endif
    q.submit([&](sycl::handler& h) {
        h.parallel_for<KHy4Xe2Gemm<F, P, G, Stripe>>(
            sycl::nd_range<1>(total, l),
#if HY4S_XE2_GRF_PROP
            props,
#endif
            [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                int id = static_cast<int>(it.get_global_id(0));
                if constexpr (Stripe) {
                    // Visit 32 consecutive token tiles for four weight panels
                    // before moving to the next panels. Each 1024-row block
                    // is complete, and every output tile has a single writer.
                    constexpr int columns = 4 / P;
                    const int base = id / (np * 32);
                    const int tile = id / columns;
                    const int col = ((tile / 32) * columns + id % columns) % np;
                    const int row = base * 32 + tile % 32;
                    id = row * np + col;
                }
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
                            acc.template select<16, 1>(16 * tok) += v.template select<16, 1>(16 * r) * p;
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

// Keep the exact subnormal handling of the original GEMV. The scratch
// holds ordinary row-major activations for a bounded range of tokens.
void expand_panel(sycl::queue& q, const half* x, float* y, size_t count) {
    q.submit([&](sycl::handler& h) {
        h.parallel_for<KHy4ExpandPanel>(sycl::range<1>(count / 64), [=](sycl::id<1> id) SYCL_ESIMD_KERNEL {
            const size_t offset = id[0] * 64;
            const auto v = ld_cached<uint16_t, 64, 4>(reinterpret_cast<const uint8_t*>(x + offset));
            auto f = fp16_to_f32<64>(v);
            f.copy_to(y + offset);
        });
    });
}

// A work item updates CM tokens by CN adjacent rows. Keep all 64 partial
// sums and the split boundaries of launch_bf16_mv_t.
template <int S, class X>
void launch_bf16_panel(sycl::queue& q, const uint16_t* w, const X* x, float* y,
                       int blocks, int N, int K) {
    constexpr int CM = 4, CN = std::is_same_v<X, float> ? 4 : 8;
    constexpr int results = CM * CN;
    constexpr int wg = 64 / CN;
    constexpr int rows = wg * CN;
    // Traverse all tokens for a strip of weights before moving to the next strip.
    const int span = (S == 1 && N > 2048 && N % 512 == 0) ? 512 : N;
#if HY4S_XE2_GRF_PROP
    sx::properties props{sycl::ext::intel::experimental::grf_size<(results > 16 ? 256 : 128)>};
#endif
    q.submit([&](sycl::handler& h) {
        h.parallel_for<KHy4Xe2Bf16Panel<S, X>>(
            sycl::nd_range<3>({static_cast<size_t>(N / span), static_cast<size_t>(blocks),
                               static_cast<size_t>(span / rows) * wg}, {1, 1, wg}),
#if HY4S_XE2_GRF_PROP
            props,
#endif
            [=](sycl::nd_item<3> it) SYCL_ESIMD_KERNEL {
                const int lid = static_cast<int>(it.get_local_id(2));
                const int row = static_cast<int>(it.get_group(0)) * span +
                                static_cast<int>(it.get_group(2)) * rows + lid * CN;
                const size_t m0 = it.get_group(1) * CM;
                const int nk = K / 64;
                // Keep split boundaries and add partial sums in increasing K order
                // in one work item. Initializing from part 0 preserves signed zero.
                es::simd<float, results> out;
#pragma nounroll
                for (int part = 0; part < S; ++part) {
                    es::simd<float, 64> acc[results];
                    urange<results>([&](auto i) HY4_XE2_LAMBDA { acc[i] = 0.0f; });
#pragma nounroll
                    for (int b = nk * part / S; b < nk * (part + 1) / S; ++b) {
                        es::simd<float, 64> xv[CM];
                        urange<CM>([&](auto c) HY4_XE2_LAMBDA {
                            const auto* a = reinterpret_cast<const uint8_t*>(x + (m0 + c) * K + 64 * b);
                            if constexpr (std::is_same_v<X, float>) xv[c] = ld_cached<float, 64, 4>(a);
                            else xv[c] = fp16_to_f32<64>(ld_cached<uint16_t, 64, 4>(a));
                        });
                        urange<CN>([&](auto r) HY4_XE2_LAMBDA {
                            const uint16_t* src = w + static_cast<size_t>(row + r) * K + 64 * b;
                            es::simd<uint32_t, 64> wb = ld_cached<uint16_t, 64, 4>(reinterpret_cast<const uint8_t*>(src));
                            wb <<= 16;
                            es::simd<float, 64> wf = wb.template bit_cast_view<float>();
                            urange<CM>([&](auto c) HY4_XE2_LAMBDA {
                                constexpr int i = decltype(c)::value * CN + decltype(r)::value;
                                acc[i] = mul_add<64>(wf, xv[c], acc[i]);
                            });
                        });
                    }
                    es::simd<float, results> partial;
                    urange<results>([&](auto i) HY4_XE2_LAMBDA { partial[i] = hsum64(acc[i]); });
                    if (part == 0) out = partial;
                    else out += partial;
                }
                urange<CM>([&](auto c) HY4_XE2_LAMBDA {
                    es::simd<float, CN> r = out.template select<CN, 1>(CN * c);
                    r.copy_to(y + (m0 + c) * N + row);
                });
            });
    });
}

template <int R, int S, int Active = 0>
void launch_bf16_mv_t(sycl::queue& q, const uint16_t* w, const float* xf, const half* xh,
                      float* y, int tail, int N, int K) {
    static_assert(Active >= 0 && Active <= R);
    const int M_rem = Active ? Active : tail;
    const int rows = (S > 1) ? std::max(1, std::min(N, 32 / S)) : std::min(N, 16);
    const int wg = rows * S;
    const size_t nwg = static_cast<size_t>((N + rows - 1) / rows);
#if HY4S_XE2_GRF_PROP
    sx::properties props{sycl::ext::intel::experimental::grf_size<128>};
#endif
    q.submit([&](sycl::handler& h) {
        h.parallel_for<KHy4Xe2Bf16Mv<R, S, Active>>(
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
                                if (Active > 1 || (Active == 0 && xf)) {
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
// Each thread owns 16 output rows. On IQ weights, amortize grid expansion
// over groups of 8 or 16 tokens. Partition long expert lists across independent threads.
// Only complete groups in the packed BMG prefill path use a block read.
// Partial groups retain the token pointers with lane-zero replication.
template <class F, int R, bool Block>
HY4_XE2_FN es::simd<float, 16 * R> iq_project(const uint8_t* w, int K, int row,
                                             const es::simd<uint64_t, R> act, const uint8_t* table, int live) {
    if constexpr (Block) {
        static_assert(R == 16 && F::A == ActKind::Q8_K);
        if (live == R) return gemv16<F, R, Prefetch::None, true>(w, K, row, act, table);
    }
    return gemv16<F, R, Prefetch::None>(w, K, row, act, table);
}

template <class FGu, int R, int Parts, bool Block = false>
void launch_grouped_moe_gu(sycl::queue& q, const GroupedMoeItem* items, int nitems,
                           const uint8_t* act_grp_all, float* h_buf, int D, int F,
                           float clamp_lim, const uint8_t* table) {
    const int n_panels = (F + 15) / 16;
    const size_t total = static_cast<size_t>(nitems) * n_panels * Parts;
    const size_t wg = pick_wg(total, 8);
#if HY4S_XE2_GRF_PROP
    sx::properties props{sycl::ext::intel::experimental::grf_size<128>};
#endif
    q.submit([&](sycl::handler& h) {
        h.parallel_for<KHy4Xe2GrpMoeGu<FGu, FGu::A, R, Parts, Block>>(
            sycl::nd_range<1>(total, wg),
#if HY4S_XE2_GRF_PROP
            props,
#endif
            [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                const int id = static_cast<int>(it.get_global_id(0));
                const int ei = id / (n_panels * Parts);
                const int part = (id / n_panels) % Parts;
                const int r0 = (id % n_panels) * 16;
                const GroupedMoeItem item = items[ei];
                const int ntok = item.ntok;
                const int pbase = item.pbase;
                if (ntok <= 0 || !item.gate || !item.up) return;
                const size_t astr = act_tok_stride(FGu::A, D);
                for (int t0 = part * R; t0 < ntok; t0 += Parts * R) {
                    const int rem = (ntok - t0 < R) ? (ntok - t0) : R;
                    es::simd<uint64_t, R> aptrs;
                    urange<R>([&](auto r) HY4_XE2_LAMBDA {
                        const int pi = pbase + t0 + (static_cast<int>(r) < rem ? static_cast<int>(r) : 0);
                        aptrs.template select<1, 1>(r) = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(act_grp_all + static_cast<size_t>(pi) * astr));
                    });
                    es::simd<float, 16 * R> gx = iq_project<FGu, R, Block>(item.gate, D, r0, aptrs, table, rem);
                    es::simd<float, 16 * R> ux = iq_project<FGu, R, Block>(item.up, D, r0, aptrs, table, rem);
                    if (clamp_lim > 0.0f) {
                        gx = es::min<float>(gx, es::simd<float, 16 * R>(clamp_lim));
                        ux = es::min<float>(es::max<float>(ux, es::simd<float, 16 * R>(-clamp_lim)), es::simd<float, 16 * R>(clamp_lim));
                    }
                    es::simd<float, 16 * R> e = es::exp2(es::simd<float, 16 * R>(gx * -1.44269504f)) + 1.0f;
                    es::simd<float, 16 * R> out = gx * es::inv(e) * ux;
                    urange<R>([&](auto r) HY4_XE2_LAMBDA {
                        if (static_cast<int>(r) < rem) {
                            store_rows<16>(h_buf + static_cast<size_t>(pbase + t0 + r) * F, out.template select<16, 1>(16 * r), r0, F);
                        }
                    });
                }
            });
    });
}

template <class FDn, int R, int Parts, bool Block = false>
void launch_grouped_moe_dn(sycl::queue& q, const GroupedMoeItem* items, int nitems,
                           const uint8_t* h_act_all, float* y_packed, int D, int F,
                           const uint8_t* table) {
    const int n_panels = (D + 15) / 16;
    const size_t total = static_cast<size_t>(nitems) * n_panels * Parts;
    const size_t wg = pick_wg(total, 8);
#if HY4S_XE2_GRF_PROP
    sx::properties props{sycl::ext::intel::experimental::grf_size<128>};
#endif
    q.submit([&](sycl::handler& h) {
        h.parallel_for<KHy4Xe2GrpMoeDn<FDn, R, Parts, Block>>(
            sycl::nd_range<1>(total, wg),
#if HY4S_XE2_GRF_PROP
            props,
#endif
            [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                const int id = static_cast<int>(it.get_global_id(0));
                const int ei = id / (n_panels * Parts);
                const int part = (id / n_panels) % Parts;
                const int r0 = (id % n_panels) * 16;
                const GroupedMoeItem item = items[ei];
                const int ntok = item.ntok;
                const int pbase = item.pbase;
                if (ntok <= 0 || !item.down) return;
                const size_t astr = act_tok_stride(FDn::A, F);
                for (int t0 = part * R; t0 < ntok; t0 += Parts * R) {
                    const int rem = (ntok - t0 < R) ? (ntok - t0) : R;
                    es::simd<uint64_t, R> aptrs;
                    urange<R>([&](auto r) HY4_XE2_LAMBDA {
                        const int pi = pbase + t0 + (static_cast<int>(r) < rem ? static_cast<int>(r) : 0);
                        aptrs.template select<1, 1>(r) = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(h_act_all + static_cast<size_t>(pi) * astr));
                    });
                    es::simd<float, 16 * R> out = iq_project<FDn, R, Block>(item.down, F, r0, aptrs, table, rem);
                    urange<R>([&](auto r) HY4_XE2_LAMBDA {
                        if (static_cast<int>(r) < rem) {
                            store_rows<16>(y_packed + static_cast<size_t>(pbase + t0 + r) * D, out.template select<16, 1>(16 * r), r0, D);
                        }
                    });
                }
            });
    });
}

inline const uint8_t* table_for_fmt(sycl::queue& q, int fmt) {
    if (fmt == FMT_GGUF_IQ2_XXS) return gguf_dev_tables(q).iq2xxs_xe2;
    if (fmt == FMT_GGUF_IQ3_XXS) return gguf_dev_tables(q).iq3xxs_xe2;
    return nullptr;
}

template <class Fn>
bool dispatch_fmt_tag(int fmt, Fn&& fn) {
    switch (fmt) {
        case FMT_GGUF_Q4_K:    fn(FmtQ4K{});    return true;
        case FMT_GGUF_Q6_K:    fn(FmtQ6K{});    return true;
        case FMT_GGUF_Q3_K:    fn(FmtQ3K{});    return true;
        case FMT_GGUF_Q8_0:    fn(FmtQ8_0{});   return true;
        case FMT_GGUF_IQ2_XXS: fn(FmtIQ2XXS{}); return true;
        case FMT_GGUF_IQ3_XXS: fn(FmtIQ3XXS{}); return true;
        default: return false;
    }
}

}  // namespace

// -----------------------------------------------------------------------------
// Public API Implementations
// -----------------------------------------------------------------------------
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
        case FMT_GGUF_Q8_0: return K > 0 && (K % 64) == 0;
        case FMT_GGUF_Q4_K:
        case FMT_GGUF_Q6_K:
        case FMT_GGUF_Q3_K:
        case FMT_GGUF_IQ2_XXS:
        case FMT_GGUF_IQ3_XXS:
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
    dispatch_fmt_tag(fmt, [&](auto tag) {
        using F = decltype(tag);
        pack_host_t<F>(raw_gguf, packed_out, N, K);
    });
}

void unpack_weights_host(int fmt, const uint8_t* packed_in, uint8_t* raw_gguf_out, int N, int K) {
    dispatch_fmt_tag(fmt, [&](auto tag) {
        using F = decltype(tag);
        unpack_host_t<F>(packed_in, raw_gguf_out, N, K);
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
    return (fmt == FMT_GGUF_Q8_0) ? ActKind::Q8_0 : ActKind::Q8_K;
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
    return true;
}

bool gemv_packed(sycl::queue& q, int fmt, const uint8_t* w_packed, const uint8_t* act_tok,
                 float* y, int M, int N, int K) {
    if (!esimd_enabled() || !w_packed || !act_tok || !y || M <= 0 || N <= 0 || !pack_supported(fmt, K)) return false;
    const uint8_t* tbl = table_for_fmt(q, fmt);
    return dispatch_fmt_tag(fmt, [&](auto tag) {
        using F = decltype(tag);
        dispatch_gemv_packed<F>(q, w_packed, act_tok, y, M, N, K, tbl);
    });
}

bool gemm_packed(sycl::queue& q, int fmt, const uint8_t* w_packed, const uint8_t* act_grp,
                 float* y, int M, int N, int K) {
    if (!esimd_enabled() || !w_packed || !act_grp || !y || M <= 0 || N <= 0 || !pack_supported(fmt, K)) return false;
    const uint8_t* tbl = table_for_fmt(q, fmt);
    return dispatch_fmt_tag(fmt, [&](auto tag) {
        using F = decltype(tag);
        // The Q8 attention projections reuse each input group for two adjacent weight panels.
        if constexpr (std::is_same_v<F, FmtQ8_0>) {
            const bool attention = (K == 3072 && (N == 8192 || N == 16384)) ||
                                   (N == 3072 && (K == 8192 || K == 16384));
            if (attention && M % 1024 == 0 && dev_caps().is_bmg) {
                // Retain the wider grid on short projections of the 32-head output.
                if (K == 8192 && M < 4096)
                    launch_gemm_packed_t<F, 1, 4, true>(q, w_packed, act_grp, y, M, N, K, tbl);
                else
                    launch_gemm_packed_t<F, 2, 4, true>(q, w_packed, act_grp, y, M, N, K, tbl);
            } else {
                launch_gemm_packed_t<F, 1, 4>(q, w_packed, act_grp, y, M, N, K, tbl);
            }
        } else {
            launch_gemm_packed_t<F, 1, 2>(q, w_packed, act_grp, y, M, N, K, tbl);
        }
    });
}

bool gemv_raw_gguf(sycl::queue& q, int fmt, const uint8_t* w_raw, const float* x_f32, const half* x_f16,
                   float* y, int M, int N, int K) {
    if (!esimd_enabled() || !w_raw || !y || M <= 0 || N <= 0 || K <= 0) return false;
    if (fmt == FMT_GGUF_BF16) {
        if ((K & 63) != 0 || (!x_f32 && !x_f16)) return false;
        const uint16_t* wb = reinterpret_cast<const uint16_t*>(w_raw);
        const bool use_split4 = (N <= 2048) && ((K >> 6) >= 8);
        // Use full prefill panels only. Keep the existing path for decode,
        // verification, FP32 activations, irregular widths and the tail.
        const int done = M >= 16 && x_f16 && !x_f32 && N % 64 == 0 && dev_caps().is_bmg ? M / 8 * 8 : 0;
        if (done) {
            if (use_split4) launch_bf16_panel<4>(q, wb, x_f16, y, done / 4, N, K);
            else            launch_bf16_panel<1>(q, wb, x_f16, y, done / 4, N, K);
        }
        for (int m0 = done; m0 < M; ) {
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

bool moe_decode_fused(sycl::queue& q, int gu_fmt, int dn_fmt,
                      const MoeJob* d_jobs, int njobs, int max_ntok,
                      const uint8_t* d_act_in, uint8_t* d_h_act,
                      float* d_y, int M, int D, int F, float swiglu_clamp) {
    if (!esimd_enabled() || njobs <= 0 || M <= 0 || M > kMaxTok || max_ntok <= 0 || max_ntok > kMaxTok) return false;
    if (!pack_supported(gu_fmt, D) || !pack_supported(dn_fmt, F)) return false;
    if ((F & 255) != 0 || (D & 255) != 0) return false;

    const int R = (max_ntok <= 1) ? 1 : (max_ntok <= 2) ? 2 : 4;
    const ActKind out_act = act_kind_for(dn_fmt);
    const uint8_t* gu_tbl = table_for_fmt(q, gu_fmt);
    const uint8_t* dn_tbl = table_for_fmt(q, dn_fmt);

    bool ok1 = dispatch_fmt_tag(gu_fmt, [&](auto tag) {
        using FGu = decltype(tag);
        auto run_r = [&](auto rtag) {
            constexpr int RV = decltype(rtag)::value;
            if (out_act == ActKind::Q8_0) launch_moe_gu_t<FGu, ActKind::Q8_0, RV>(q, d_jobs, njobs, d_act_in, d_h_act, D, F, swiglu_clamp, gu_tbl);
            else                          launch_moe_gu_t<FGu, ActKind::Q8_K, RV>(q, d_jobs, njobs, d_act_in, d_h_act, D, F, swiglu_clamp, gu_tbl);
        };
        if (R == 1) run_r(std::integral_constant<int, 1>{});
        else if (R == 2) run_r(std::integral_constant<int, 2>{});
        else run_r(std::integral_constant<int, 4>{});
    });
    if (!ok1) return false;

    return dispatch_fmt_tag(dn_fmt, [&](auto tag) {
        using FDn = decltype(tag);
        if (R == 1) launch_moe_dn_t<FDn, 1>(q, d_jobs, njobs, d_h_act, d_y, M, D, F, dn_tbl);
        else if (R == 2) launch_moe_dn_t<FDn, 2>(q, d_jobs, njobs, d_h_act, d_y, M, D, F, dn_tbl);
        else launch_moe_dn_t<FDn, 4>(q, d_jobs, njobs, d_h_act, d_y, M, D, F, dn_tbl);
    });
}

// The gate/up jobs each read one absolute token index. The down kernel
// runs independent rows concurrently, retaining each row's expert order.
void moe_verify_iq2_ch(sycl::queue& q, const MoeJob* jobs, const int* row_offset, int rows,
                       const uint8_t* act_in, uint8_t* hidden, float* partial, float* dst, float clamp) {
    constexpr int width = 1536;
    const int count = row_offset[rows];
    // Up to 8 tokens with 16 experts each. Empty rows repeat an endpoint.
    uint64_t ends = 0;
    for (int i = 0; i < rows; ++i) ends |= static_cast<uint64_t>(row_offset[i + 1]) << (8 * i);
    const uint8_t* table_gu = table_for_fmt(q, FMT_GGUF_IQ2_XXS);
    const uint8_t* table_dn = table_for_fmt(q, FMT_GGUF_IQ3_XXS);
    launch_moe_gu_t<FmtIQ2XXS, ActKind::Q8_K, 1>(
        q, jobs, count, act_in, hidden, width, width, clamp, table_gu);
    constexpr int blocks = width / 16;
    const size_t total = static_cast<size_t>(rows) * blocks;
    const size_t stride = act_tok_stride(ActKind::Q8_K, width);
#if HY4S_XE2_GRF_PROP
    sx::properties props{sycl::ext::intel::experimental::grf_size<128>};
#endif
    // Verification has at most 8 x 16 selected pairs. Use the spare
    // portable FP32 arena for one vector per pair so experts can run
    // concurrently. Do the weighted fold later in the original order.
    q.submit([&](sycl::handler& h) {
        h.parallel_for<KHy4Xe2PairDown>(
            sycl::nd_range<1>(size_t(count) * blocks, 8),
#if HY4S_XE2_GRF_PROP
            props,
#endif
            [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                const int id = static_cast<int>(it.get_global_id(0));
                const int j = id / blocks;
                const int col = (id % blocks) * 16;
                auto meta = ld_cached<uint32_t, 16>(reinterpret_cast<const uint8_t*>(jobs + j));
                es::simd<uint64_t, 8> ptr = meta.template bit_cast_view<uint64_t>();
                const auto* w = reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(static_cast<uint64_t>(ptr[2])));
                es::simd<uint64_t, 1> a(static_cast<uint64_t>(reinterpret_cast<uintptr_t>(hidden + j * stride)));
                auto v = gemv16<FmtIQ3XXS, 1, Prefetch::None>(w, width, col, a, table_dn);
                v.copy_to(partial + j * width + col);
            });
    });
    q.submit([&](sycl::handler& h) {
        h.parallel_for<KHy4Xe2VerifyDown>(
            sycl::nd_range<1>(total, 8),
#if HY4S_XE2_GRF_PROP
            props,
#endif
            [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                const int id = static_cast<int>(it.get_global_id(0));
                const int row = id / blocks;
                const int col = (id % blocks) * 16;
                const int first = row ? (ends >> (8 * (row - 1))) & 255 : 0;
                const int limit = (ends >> (8 * row)) & 255;
                es::simd<float, 16> acc(0.0f);
                for (int j = first; j < limit; ++j) {
                    auto meta = ld_cached<uint32_t, 16>(reinterpret_cast<const uint8_t*>(jobs + j));
                    es::simd<float, 16> vals = meta.template bit_cast_view<float>();
                    es::simd<float, 16> v;
                    v.copy_from(partial + j * width + col);
                    acc += v * static_cast<float>(vals[11]);
                }
                acc.copy_to(dst + row * width + col);
            });
    });
}

bool moe_prefill_grouped(sycl::queue& q, int gu_fmt, int dn_fmt,
                         const GroupedMoeItem* d_items, int nitems, int P,
                         const float* d_z_packed, float* d_h_buf, float* d_y_packed,
                         uint8_t* d_act_scratch, size_t act_scratch_bytes,
                         int D, int F, float swiglu_clamp) {
    if (!esimd_enabled() || nitems <= 0 || P <= 0) return false;
    if (!pack_supported(gu_fmt, D) || !pack_supported(dn_fmt, F)) return false;

    const ActKind gu_act = act_kind_for(gu_fmt);
    const ActKind dn_act = act_kind_for(dn_fmt);
    const size_t need_gu = static_cast<size_t>(P) * act_tok_stride(gu_act, D);
    const size_t need_dn = static_cast<size_t>(P) * act_tok_stride(dn_act, F);
    if (act_scratch_bytes < std::max(need_gu, need_dn)) return false;

    if (!quantize_act_tokens(q, gu_act, d_z_packed, d_act_scratch, P, D)) return false;
    const uint8_t* gu_tbl = table_for_fmt(q, gu_fmt);
    // Only use the wider IQ2/IQ3 tiles on 1536-wide Battlemage experts.
    // A zero mean keeps the original 2 x 1 tile on both projections.
    const int mean = dev_caps().is_bmg && D == 1536 && F == 1536 ? P / nitems : 0;
    const bool block = mean >= 16 && (reinterpret_cast<uintptr_t>(d_act_scratch) & 63) == 0;
    bool ok1 = dispatch_fmt_tag(gu_fmt, [&](auto tag) {
        using FGu = decltype(tag);
        if constexpr (std::is_same_v<FGu, FmtIQ2XXS>) {
            if (block) launch_grouped_moe_gu<FGu, 16, 16, true>(q, d_items, nitems, d_act_scratch, d_h_buf, D, F, swiglu_clamp, gu_tbl);
            else if (mean >= 64) launch_grouped_moe_gu<FGu, 16, 16>(q, d_items, nitems, d_act_scratch, d_h_buf, D, F, swiglu_clamp, gu_tbl);
            else if (mean >= 16) launch_grouped_moe_gu<FGu, 8, 16>(q, d_items, nitems, d_act_scratch, d_h_buf, D, F, swiglu_clamp, gu_tbl);
            else if (mean > 0) launch_grouped_moe_gu<FGu, 8, 8>(q, d_items, nitems, d_act_scratch, d_h_buf, D, F, swiglu_clamp, gu_tbl);
            else launch_grouped_moe_gu<FGu, 2, 1>(q, d_items, nitems, d_act_scratch, d_h_buf, D, F, swiglu_clamp, gu_tbl);
        } else {
            launch_grouped_moe_gu<FGu, 2, 1>(q, d_items, nitems, d_act_scratch, d_h_buf, D, F, swiglu_clamp, gu_tbl);
        }
    });
    if (!ok1) return false;

    if (!quantize_act_tokens(q, dn_act, d_h_buf, d_act_scratch, P, F)) return false;
    const uint8_t* dn_tbl = table_for_fmt(q, dn_fmt);
    return dispatch_fmt_tag(dn_fmt, [&](auto tag) {
        using FDn = decltype(tag);
        if constexpr (std::is_same_v<FDn, FmtIQ3XXS>) {
            if (block) launch_grouped_moe_dn<FDn, 16, 16, true>(q, d_items, nitems, d_act_scratch, d_y_packed, D, F, dn_tbl);
            else if (mean >= 16) launch_grouped_moe_dn<FDn, 16, 16>(q, d_items, nitems, d_act_scratch, d_y_packed, D, F, dn_tbl);
            else if (mean > 0) launch_grouped_moe_dn<FDn, 8, 8>(q, d_items, nitems, d_act_scratch, d_y_packed, D, F, dn_tbl);
            else launch_grouped_moe_dn<FDn, 2, 1>(q, d_items, nitems, d_act_scratch, d_y_packed, D, F, dn_tbl);
        } else {
            launch_grouped_moe_dn<FDn, 2, 1>(q, d_items, nitems, d_act_scratch, d_y_packed, D, F, dn_tbl);
        }
    });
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
    if (fmt == FMT_GGUF_BF16) {
        if ((K & 63) != 0) return false;
        if (M <= 8 && N >= 512 && K >= 512 && K <= 16384 && X_h && !X_f && dev_caps().is_bmg) {
            // A single token can load FP16 directly. For verification, convert
            // once per panel and specialize the inner loop on the live row count.
            const auto* w = static_cast<const uint16_t*>(W);
            float* tmp = nullptr;
            if (M > 1) {
                const size_t elems = static_cast<size_t>(M) * K;
                scratch.ensure_dec(q, elems * sizeof(float));
                tmp = reinterpret_cast<float*>(scratch.act_dec);
                expand_panel(q, X_h, tmp, elems);
            }
            auto run = [&](auto count) {
                constexpr int live = decltype(count)::value;
                constexpr int rows = live == 1 ? 1 : (live <= 4 ? 4 : 8);
                if (N <= 2048) launch_bf16_mv_t<rows, 4, live>(q, w, tmp, X_h, Y, live, N, K);
                else           launch_bf16_mv_t<rows, 1, live>(q, w, tmp, X_h, Y, live, N, K);
            };
            switch (M) {
                case 1: run(std::integral_constant<int, 1>{}); break;
                case 2: run(std::integral_constant<int, 2>{}); break;
                case 3: run(std::integral_constant<int, 3>{}); break;
                case 4: run(std::integral_constant<int, 4>{}); break;
                case 5: run(std::integral_constant<int, 5>{}); break;
                case 6: run(std::integral_constant<int, 6>{}); break;
                case 7: run(std::integral_constant<int, 7>{}); break;
                case 8: run(std::integral_constant<int, 8>{}); break;
            }
            return true;
        }
        if (M >= 256 && N >= 512 && N % 64 == 0 && K <= 16384 && X_h && !X_f && dev_caps().is_bmg) {
            // The existing prefill scratch starts at 32 MiB. Keep the decode
            // scratch (referenced by recorded graphs) separate and untouched.
            const int done = M / 8 * 8;
            const int tile = std::min(done, 512);
            scratch.ensure(q, static_cast<size_t>(tile) * K * sizeof(float));
            auto* tmp = reinterpret_cast<float*>(scratch.act);
            const auto* weights = static_cast<const uint16_t*>(W);
            for (int m = 0; m < done; m += tile) {
                const int count = std::min(tile, done - m);
                expand_panel(q, X_h + static_cast<size_t>(m) * K, tmp, static_cast<size_t>(count) * K);
                auto dst = Y + static_cast<size_t>(m) * N;
                if (N <= 2048 && K >= 512) launch_bf16_panel<4>(q, weights, tmp, dst, count / 4, N, K);
                else                        launch_bf16_panel<1>(q, weights, tmp, dst, count / 4, N, K);
            }
            if (done == M) return true;
            X_h += static_cast<size_t>(done) * K;
            Y += static_cast<size_t>(done) * N;
            M -= done;
        }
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
