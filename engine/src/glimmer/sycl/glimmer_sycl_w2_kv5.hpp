// SPDX-License-Identifier: MIT
// engine/src/glimmer/sycl/glimmer_sycl_w2_kv5.hpp
// Cleanroom Wave-2 Intel Xe2 Battlemage (bmg-g31 / bmg-g21) ESIMD Q5_0 Split-KV Flash Attention
// (GRF128, 0 B spills, 488 GB/s, D=128) ported from verified Strata-Kernel-Lab xe2_kv_q5_0_attn.
// Handles both decode/verify (T=1..64) and prefill (T>64) over Q5_0 linear solo KV cache.
// Zero ggml / zero llama.cpp / zero MMQ / zero MITNC-1.0.
#pragma once

#include "sycl_rt.hpp"

#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#if __has_include(<sycl/ext/intel/experimental/grf_size_properties.hpp>)
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#define GLIMMER_KV5_GRF_PROPS 1
#else
#define GLIMMER_KV5_GRF_PROPS 0
#endif

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <mutex>
#include <unordered_map>
#include <utility>

namespace strata::glimmer::sycl_kernels::w2_kv5 {

namespace es = sycl::ext::intel::esimd;
namespace sx = sycl::ext::oneapi::experimental;

#define KV5_FN inline __attribute__((always_inline)) SYCL_ESIMD_FUNCTION
#define KV5_LAMBDA SYCL_ESIMD_FUNCTION

constexpr int kCells = 32;
constexpr int kScalesB = 64;
constexpr int kCodesB = 640;
constexpr float kUnit = 0.125f;
constexpr uint32_t kStep = 8u;
constexpr float kNone = -1e30f;
constexpr float kMasked = -2e30f;
constexpr float kNothing = 0x1p-40f;
constexpr float kTiny = 0x1p-26f;

constexpr int pad_to(int v, int m) { return (v + m - 1) / m * m; }
constexpr size_t tile_bytes(int D) { return static_cast<size_t>(D / 32) * static_cast<size_t>(kScalesB + kCodesB); }
constexpr size_t head_stride(int D, int cap) { return static_cast<size_t>(pad_to(cap, kCells) / kCells) * tile_bytes(D); }
constexpr size_t kv5_cache_bytes(int HKV, int D, int cap) { return static_cast<size_t>(HKV) * head_stride(D, cap); }
constexpr size_t scales_at(int b) { return static_cast<size_t>(b) * kScalesB; }
constexpr size_t codes_at(int D, int b) { return static_cast<size_t>(D / 32) * kScalesB + static_cast<size_t>(b) * kCodesB; }

inline bool w2_kv5_enabled() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_GLIMMER_NO_W2_KV5");
        return v == nullptr || v[0] == '0';
    }();
    const auto& di = sycl_rt::device_info(sycl_rt::current_device());
    return on && (di.arch == sycl_rt::IntelArch::BmgG31 || di.arch == sycl_rt::IntelArch::BmgG21);
}

template <class F, int... I>
KV5_FN void urange_(F&& f, std::integer_sequence<int, I...>) {
    (f(std::integral_constant<int, I>{}), ...);
}
template <int N, class F>
KV5_FN void urange(F&& f) {
    urange_(f, std::make_integer_sequence<int, N>{});
}

template <class T, int N, int Al = 4>
KV5_FN es::simd<T, N> ld_cached(const uint8_t* p) {
    constexpr sx::properties h{
        es::cache_hint_L1<es::cache_hint::cached>,
        es::cache_hint_L2<es::cache_hint::cached>,
        es::alignment<Al>};
    return es::block_load<T, N>(reinterpret_cast<const T*>(p), h);
}

template <class T, int N, int Al = 4>
KV5_FN es::simd<T, N> ld_stream(const uint8_t* p) {
    constexpr sx::properties h{
        es::cache_hint_L1<es::cache_hint::streaming>,
        es::cache_hint_L2<es::cache_hint::uncached>,
        es::alignment<Al>};
    return es::block_load<T, N>(reinterpret_cast<const T*>(p), h);
}

template <class T, int N>
KV5_FN es::simd<T, N> ld_shared(const uint8_t* p) {
    constexpr sx::properties h{
        es::cache_hint_L1<es::cache_hint::uncached>,
        es::cache_hint_L2<es::cache_hint::cached>,
        es::alignment<4>};
    return es::block_load<T, N>(reinterpret_cast<const T*>(p), h);
}

template <class T, int N>
KV5_FN void st_vec(uint8_t* p, es::simd<T, N> v) {
    constexpr sx::properties h{es::alignment<4>};
    es::block_store<T, N>(reinterpret_cast<T*>(p), v, h);
}

template <class T, int N>
KV5_FN void st_shared(uint8_t* p, es::simd<T, N> v) {
    constexpr sx::properties h{
        es::cache_hint_L1<es::cache_hint::uncached>,
        es::cache_hint_L2<es::cache_hint::write_back>,
        es::alignment<4>};
    es::block_store<T, N>(reinterpret_cast<T*>(p), v, h);
}

template <int DW, bool Once>
KV5_FN es::simd<uint32_t, DW> ld_run(const uint8_t* p) {
    es::simd<uint32_t, DW> r;
    constexpr int a = DW / 64 * 64;
    constexpr int b = a + (DW - a) / 32 * 32;
    auto one = [&](auto n, uint32_t off) KV5_LAMBDA {
        if constexpr (Once) return ld_stream<uint32_t, n, 4>(p + off);
        else return ld_cached<uint32_t, n, 4>(p + off);
    };
    urange<DW / 64>([&](auto i) KV5_LAMBDA {
        r.template select<64, 1>(64 * i) = one(std::integral_constant<int, 64>{}, 256u * i);
    });
    if constexpr (b > a) r.template select<32, 1>(a) = one(std::integral_constant<int, 32>{}, static_cast<uint32_t>(a * 4));
    if constexpr (DW > b) r.template select<16, 1>(b) = one(std::integral_constant<int, 16>{}, static_cast<uint32_t>(b * 4));
    return r;
}

template <int DW>
KV5_FN es::simd<uint32_t, DW> ld_shared_run(const uint8_t* p) {
    es::simd<uint32_t, DW> r;
    constexpr int a = DW / 64 * 64;
    constexpr int b = a + (DW - a) / 32 * 32;
    urange<DW / 64>([&](auto i) KV5_LAMBDA { r.template select<64, 1>(64 * i) = ld_shared<uint32_t, 64>(p + 256u * i); });
    if constexpr (b > a) r.template select<32, 1>(a) = ld_shared<uint32_t, 32>(p + static_cast<uint32_t>(a * 4));
    if constexpr (DW > b) r.template select<16, 1>(b) = ld_shared<uint32_t, 16>(p + static_cast<uint32_t>(b * 4));
    return r;
}

template <int DW>
KV5_FN void st_run(uint8_t* p, es::simd<uint32_t, DW> v) {
    constexpr int a = DW / 64 * 64;
    constexpr int b = a + (DW - a) / 32 * 32;
    urange<DW / 64>([&](auto i) KV5_LAMBDA { st_vec<uint32_t, 64>(p + 256u * i, es::simd<uint32_t, 64>(v.template select<64, 1>(64 * i))); });
    if constexpr (b > a) st_vec<uint32_t, 32>(p + static_cast<uint32_t>(a * 4), es::simd<uint32_t, 32>(v.template select<32, 1>(a)));
    if constexpr (DW > b) st_vec<uint32_t, 16>(p + static_cast<uint32_t>(b * 4), es::simd<uint32_t, 16>(v.template select<16, 1>(b)));
}

template <int DW>
KV5_FN es::simd<uint32_t, DW> slm_ld(uint32_t off) {
    return es::slm_block_load<uint32_t, DW>(off, sx::properties{es::alignment<16>});
}
template <int DW>
KV5_FN void slm_st(uint32_t off, es::simd<uint32_t, DW> v) {
    es::slm_block_store<uint32_t, DW>(off, v, sx::properties{es::alignment<16>});
}
template <int DW>
KV5_FN es::simd<uint32_t, DW> slm_run(uint32_t off) {
    if constexpr (DW <= 64) return slm_ld<DW>(off);
    else {
        es::simd<uint32_t, DW> r;
        urange<DW / 64>([&](auto i) KV5_LAMBDA { r.template select<64, 1>(64 * i) = slm_ld<64>(off + 256u * i); });
        return r;
    }
}
template <int DW>
KV5_FN void slm_put(uint32_t off, es::simd<uint32_t, DW> v) {
    if constexpr (DW <= 64) slm_st<DW>(off, v);
    else urange<DW / 64>([&](auto i) KV5_LAMBDA { slm_st<64>(off + 256u * i, es::simd<uint32_t, 64>(v.template select<64, 1>(64 * i))); });
}
template <int N>
KV5_FN es::simd<float, N> slm_f32(uint32_t off) {
    es::simd<uint32_t, N> r = slm_run<N>(off);
    return es::simd<float, N>(r.template bit_cast_view<float>());
}
template <int N>
KV5_FN void slm_put_f32(uint32_t off, es::simd<float, N> v) {
    slm_put<N>(off, es::simd<uint32_t, N>(v.template bit_cast_view<uint32_t>()));
}

template <int N>
KV5_FN es::simd<float, N> mul_add(es::simd<float, N> a, es::simd<float, N> b, es::simd<float, N> c) {
    return es::simd<float, N>(__builtin_elementwise_fma(a.data(), b.data(), c.data()));
}

template <int N>
KV5_FN es::simd<float, N> fp16_to_f32(es::simd<uint16_t, N> d16) {
    es::simd<uint32_t, N> h = d16;
    es::simd<uint32_t, N> m = h & 0x7FFFu;
    es::simd<uint32_t, N> sub = m | 0x3F000000u;
    es::simd<float, N> fs = es::simd<float, N>(sub.template bit_cast_view<float>()) - 0.5f;
    es::simd<uint32_t, N> bits = (m << 13) + 0x38000000u;
    bits.merge(es::simd<uint32_t, N>(fs.template bit_cast_view<uint32_t>()), m < 0x400u);
    bits = bits | ((h & 0x8000u) << 16);
    return es::simd<float, N>(bits.template bit_cast_view<float>());
}

KV5_FN uint32_t bits_to_fp16(uint32_t bits) {
    const uint32_t f = bits & 0x7FFFFFFFu;
    const int e = static_cast<int>(f >> 23) - 112;
    const uint32_t m = (f & 0x7FFFFFu) | 0x800000u;
    const uint32_t sh = (e >= 1) ? 13u : static_cast<uint32_t>(14 - e > 25 ? 25 : 14 - e);
    const uint32_t r = (m >> sh) + ((((m >> (sh - 1)) & 1u) != 0u) &&
                                    (((m & ((1u << (sh - 1)) - 1u)) | ((m >> sh) & 1u)) != 0u) ? 1u : 0u);
    return ((bits >> 16) & 0x8000u) | (f == 0u ? 0u : (e >= 1 ? (static_cast<uint32_t>(e - 1) << 10) + r : r));
}

template <int N>
KV5_FN es::simd<uint32_t, N> pick_bits(uint32_t m, es::simd<uint32_t, N> a, es::simd<uint32_t, N> b) {
    constexpr es::bfn_t f = (es::bfn_t::x & es::bfn_t::y) | (~es::bfn_t::x & es::bfn_t::z);
    return es::bfn<f>(es::simd<uint32_t, N>(m), a, b);
}

template <int N>
KV5_FN es::simd<uint32_t, N> mask_flip(es::simd<uint32_t, N> a, uint32_t m, es::simd<uint32_t, N> x) {
    constexpr es::bfn_t f = (es::bfn_t::x & es::bfn_t::y) ^ es::bfn_t::z;
    return es::bfn<f>(a, es::simd<uint32_t, N>(m), x);
}

template <int N>
KV5_FN es::simd<uint32_t, N> rotate_right(es::simd<uint32_t, N> a, int n) {
    return es::ror<uint32_t>(a, es::simd<uint32_t, N>(static_cast<uint32_t>(n)));
}

template <class T, int N>
KV5_FN es::simd<T, N> larger(es::simd<T, N> a, es::simd<T, N> b) {
    return es::max<T>(a, b);
}

template <int N>
KV5_FN void raise(es::simd<float, N>& m, es::simd<float, N> v) {
    m.merge(v, m < v);
}

template <int N>
KV5_FN void scale_rows(es::simd<float, 16 * N>& a, es::simd<float, 16> f) {
    urange<N>([&](auto j) KV5_LAMBDA {
        a.template select<16, 1>(16 * j) = es::simd<float, 16>(a.template select<16, 1>(16 * j)) * f;
    });
}

KV5_FN void fence_shared() {
    es::fence<es::memory_kind::global, es::fence_flush_op::none, es::fence_scope::gpu>();
}

KV5_FN int fetch_inc(int32_t* p) {
    return es::atomic_update<es::atomic_op::inc, int32_t, 1>(p, es::simd<uint32_t, 1>(0u))[0];
}

template <bool WUnsigned, int R>
KV5_FN es::simd<int, 16 * R> dpas_i8(es::simd<int, 16 * R> acc, es::simd<uint32_t, 128> w, es::simd<int8_t, 32 * R> a) {
    using T = es::xmx::dpas_argument_type;
    if constexpr (WUnsigned) {
        return es::xmx::dpas<8, R, int, int, uint32_t, int8_t, T::u8, T::s8>(acc, w, a);
    } else {
        return es::xmx::dpas<8, R, int, int, uint32_t, int8_t, T::s8, T::s8>(acc, w, a);
    }
}

// Q5_0 packed cell-tile helpers
struct Kv5Codec {
    using Scales = es::simd<uint32_t, kScalesB / 4>;
    using Codes = es::simd<uint32_t, kCodesB / 4>;

    KV5_FN static es::simd<float, 32> to_float(Scales d) {
        return fp16_to_f32<32>(es::simd<uint16_t, 32>(d.template bit_cast_view<uint16_t>()));
    }

    KV5_FN static es::simd<uint32_t, 16> negative(Scales d) {
        es::simd<uint32_t, 16> m;
        es::simd<int8_t, 32> b = es::simd<int16_t, 32>(es::simd<int16_t, 32>(d.template bit_cast_view<int16_t>()) >> 15);
        m.template bit_cast_view<int8_t>().template select<32, 1>(0) = b;
        m.template bit_cast_view<int8_t>().template select<32, 1>(32) = b;
        return es::simd<uint32_t, 16>(m & 0xF8F8F8F8u);
    }

    KV5_FN static void parts(es::simd<uint32_t, 80> h, es::simd<uint32_t, 64>& hi, es::simd<uint32_t, 64>& lo) {
        es::simd<uint32_t, 64> x = h.template select<64, 1>(0);
        es::simd<uint32_t, 16> y = h.template select<16, 1>(64);
        hi = x << 5;
        lo.template select<16, 1>(0)  = y;
        lo.template select<16, 1>(16) = y << 2;
        lo.template select<16, 1>(32) = y >> 2;
        lo.template select<16, 1>(48) = rotate_right<16>(y, 4);
    }

    KV5_FN static es::simd<uint32_t, 128> expand(es::simd<uint32_t, 80> h) {
        es::simd<uint32_t, 128> w;
        es::simd<uint32_t, 64> x = h.template select<64, 1>(0), hi, lo;
        parts(h, hi, lo);
        w.template select<64, 1>(0)  = es::simd<uint32_t, 64>(x & 0xF8F8F8F8u);
        w.template select<64, 1>(64) = es::simd<uint32_t, 64>(pick_bits<64>(0xE0E0E0E0u, hi, lo) & 0xF8F8F8F8u);
        return w;
    }

    KV5_FN static es::simd<uint32_t, 80> pack(es::simd<uint32_t, 128> w) {
        es::simd<uint32_t, 80> h;
        es::simd<uint32_t, 64> first = w.template select<64, 1>(0);
        es::simd<uint32_t, 64> hi = w.template select<64, 1>(64);
        es::simd<uint32_t, 64> lo = hi & 0x18181818u;
        h.template select<64, 1>(0) = es::simd<uint32_t, 64>(first & 0xF8F8F8F8u) |
                                      es::simd<uint32_t, 64>(es::simd<uint32_t, 64>(hi >> 5) & 0x07070707u);
        es::simd<uint32_t, 16> y0 = lo.template select<16, 1>(0);
        es::simd<uint32_t, 16> y1 = lo.template select<16, 1>(16);
        es::simd<uint32_t, 16> y2 = lo.template select<16, 1>(32);
        es::simd<uint32_t, 16> y3 = lo.template select<16, 1>(48);
        h.template select<16, 1>(64) = es::simd<uint32_t, 16>(y0 | es::simd<uint32_t, 16>(y1 >> 2)) |
                                       es::simd<uint32_t, 16>(es::simd<uint32_t, 16>(y2 << 2) | rotate_right<16>(y3, 28));
        return h;
    }

    template <int H>
    KV5_FN static es::simd<int8_t, 512> operand(Codes& r) {
        es::simd<uint32_t, 128> w = expand(r.template select<80, 1>(80 * H));
        return es::simd<int8_t, 512>(w.template bit_cast_view<int8_t>());
    }

    template <int H>
    KV5_FN static es::simd<int8_t, 512> operand_flip(Codes& r, es::simd<uint32_t, 16> m) {
        es::simd<uint32_t, 128> w;
        es::simd<uint32_t, 64> hi, lo;
        es::simd<uint32_t, 80> h = r.template select<80, 1>(80 * H);
        parts(h, hi, lo);
        urange<4>([&](auto i) KV5_LAMBDA {
            w.template select<16, 1>(16 * i) = mask_flip<16>(h.template select<16, 1>(16 * i), 0xF8F8F8F8u, m);
            w.template select<16, 1>(64 + 16 * i) =
                mask_flip<16>(pick_bits<16>(0xE0E0E0E0u, hi.template select<16, 1>(16 * i), lo.template select<16, 1>(16 * i)), 0xF8F8F8F8u, m);
        });
        return es::simd<int8_t, 512>(w.template bit_cast_view<int8_t>());
    }
};

struct Kv5Args {
    const float* q;     // [M][H][128]
    const uint8_t* k;   // kv5_cache_bytes(HKV, 128, cap)
    const uint8_t* v;
    float* y;           // [M][H][128]
    uint8_t* part;      // split scratch
    int32_t* done;      // [HKV * lane_groups], zeroed
    int M, H, HKV, cap;
    int pos0, sw_win;   // causal window: token t sees [max(0, pos0+t+1 - sw_win), pos0+t+1)
    float scale;
    int splits;
};

constexpr int kv5_lane_tiles(const Kv5Args& a) { return (a.H / a.HKV * a.M + 15) / 16; }
constexpr int kv5_lane_groups(const Kv5Args& a, int L) { return (kv5_lane_tiles(a) + L - 1) / L; }
constexpr size_t kv5_part_stride(int D) { return static_cast<size_t>(D + 2) * 64u; }
constexpr size_t kv5_part_bytes(const Kv5Args& a, int L, int D) {
    return static_cast<size_t>(a.HKV) * static_cast<size_t>(kv5_lane_groups(a, L)) * static_cast<size_t>(L) *
           static_cast<size_t>(a.splits) * kv5_part_stride(D);
}

struct Kv5Lanes {
    int token, head, hg, M;
    constexpr Kv5Lanes(const Kv5Args& a, int tile)
        : token((16 * tile) / (a.H / a.HKV)),
          head((16 * tile) % (a.H / a.HKV)),
          hg(a.H / a.HKV),
          M(a.M) {}
    constexpr int tok() const { return (token < M && head < hg) ? token : -1; }
    constexpr void step() { if (++head == hg) { head = 0; ++token; } }
};

template <int D_, int W_, int L_, bool Gqa16_>
struct Kv5Cfg {
    static constexpr bool Gqa16 = Gqa16_;
    static constexpr int D = D_, W = W_, L = L_, B = D / 32;
    static constexpr int NB = W / L, CR = NB * 32;
    static constexpr int VT = L * B, S = W / VT;
    static constexpr int QS = 1024, QB = B * (QS + 64);
    static constexpr int P = 0;
    static constexpr int TOP = P + W * 1024;
    static constexpr int MAG = TOP + W * 128;
    static constexpr int QRY = MAG + NB * 128;
    static constexpr int WIN = QRY + L * QB;
    static constexpr int CNT = WIN + L * 16;
    static constexpr int SLM = (CNT + 16 + 63) / 64 * 64;
};

struct Kv5Win {
    es::simd<int, 16> lo, hi;
    int first, last, lo_max, hi_min;
};

KV5_FN Kv5Win kv5_lane_window(const Kv5Args& a, int tile) {
    Kv5Win w;
    w.lo = 0; w.hi = 0x7FFFFFFF;
    w.first = 0x7FFFFFFF; w.last = 0;
    w.lo_max = 0; w.hi_min = 0x7FFFFFFF;
    Kv5Lanes n(a, tile);
    urange<16>([&](auto i) KV5_LAMBDA {
        if (n.tok() >= 0) {
            const int hi = a.pos0 + n.token + 1;
            const int lo = (a.sw_win > 0 && hi > a.sw_win) ? (hi - a.sw_win) : 0;
            w.lo.template select<1, 1>(i) = lo;
            w.hi.template select<1, 1>(i) = hi;
            w.lo_max = lo > w.lo_max ? lo : w.lo_max;
            w.hi_min = hi < w.hi_min ? hi : w.hi_min;
            if (lo < hi) {
                w.first = lo < w.first ? lo : w.first;
                w.last  = hi > w.last  ? hi : w.last;
            }
        }
        n.step();
    });
    return w;
}

// Quantize a single 32-channel block identically for both query layouts.
KV5_FN es::simd<uint32_t, 16> kv5_query_block(const float* input, float qs, float& scale) {
    es::simd<float, 32> x = ld_cached<float, 32>(reinterpret_cast<const uint8_t*>(input));
    const float amax = es::hmax<float>(es::simd<float, 32>(es::abs(x)));
    es::simd<float, 1> d(amax * (1.0f / 32767.0f)), id(0.0f);
    if (amax > 1e-30f) id = es::inv(d);
    else d = 0.0f;
    es::simd<int, 32> q = es::rnde<float>(es::simd<float, 32>(x * static_cast<float>(id[0])));
    es::simd<int8_t, 32> hi = es::simd<int, 32>(q >> 8);
    es::simd<uint8_t, 32> lo = es::simd<int, 32>(q & 255);
    scale = static_cast<float>(d[0]) * qs;
    es::simd<uint32_t, 16> pack;
    pack.template select<8, 1>(0) = hi.template bit_cast_view<uint32_t>();
    pack.template select<8, 1>(8) = lo.template bit_cast_view<uint32_t>();
    return pack;
}

template <class C>
KV5_FN void kv5_pack_queries(const Kv5Args& a, int g, int tile, int lt, int b) {
    es::simd<uint32_t, 256> w(0u);
    es::simd<float, 16> dq(0.0f);
    const float qs = a.scale * 1.44269504f;
    Kv5Lanes n(a, tile);
    urange<16>([&](auto i) KV5_LAMBDA {
        if (n.tok() >= 0) {
            const auto* q = a.q + (static_cast<size_t>(n.token) * a.H + g * n.hg + n.head) * C::D;
            float scale;
            w.template select<16, 16>(i) = kv5_query_block(q + b * 32, qs, scale);
            dq[i] = scale;
        }
        n.step();
    });
    const uint32_t at = static_cast<uint32_t>(C::QRY + lt * C::QB);
    slm_put<256>(at + static_cast<uint32_t>(b * C::QS), w);
    slm_put_f32<16>(at + static_cast<uint32_t>(C::B * C::QS + b * 64), dq);
}

// All 16 heads in this tile belong to one token. Use all 32 work items
// to fill the same SLM layout as kv5_pack_queries. Each work item packs
// one 32-channel block for two heads.
template <class C>
KV5_FN void kv5_pack_gqa16(const Kv5Args& a, int g, int row, int id) {
    static_assert(C::D == 128 && C::W == 32 && C::L == 1);
    const int block = id % 4;
    const auto* q = a.q + (static_cast<size_t>(row) * a.H + g * 16) * C::D;
    urange<2>([&](auto i) KV5_LAMBDA {
        const int head = (id / 4) * 2 + i;
        float scale;
        auto pack = kv5_query_block(q + head * C::D + block * 32, a.scale * 1.44269504f, scale);
        const uint32_t col = C::QRY + block * C::QS + head * 4;
        es::slm_scatter<uint32_t, 16>(es::simd<uint32_t, 16>(col, 64), pack);
        es::slm_block_store<float, 1>(C::QRY + C::B * C::QS + block * 64 + head * 4,
                                      es::simd<float, 1>(scale));
    });
}

template <class C>
KV5_FN es::simd<float, 32> kv5_magnitudes(const uint8_t* tile) {
    es::simd<uint16_t, 32> m(static_cast<uint16_t>(0));
    urange<C::B / 4>([&](auto i) KV5_LAMBDA {
        es::simd<uint32_t, 64> r = ld_cached<uint32_t, 64>(tile + scales_at(4 * i)) & 0x7FFF7FFFu;
        urange<4>([&](auto j) KV5_LAMBDA {
            m = larger<uint16_t, 32>(m, es::simd<uint16_t, 32>(r.template bit_cast_view<uint16_t>().template select<32, 1>(32 * j)));
        });
    });
    es::simd<uint32_t, 16> bits = m.template bit_cast_view<uint32_t>();
    return larger<float, 32>(Kv5Codec::to_float(bits), es::simd<float, 32>(kTiny));
}

template <class C>
KV5_FN void kv5_scores(es::simd<float, 512>& s, const uint8_t* tile, int lt, es::simd<float, 32> from) {
    urange<32>([&](auto i) KV5_LAMBDA { s.template select<16, 1>(16 * i) = static_cast<float>(from[i]); });
    for (int b = 0; b < C::B; ++b) {
        const uint32_t at = static_cast<uint32_t>(C::QRY + lt * C::QB);
        es::simd<uint32_t, 256> qw = slm_run<256>(at + static_cast<uint32_t>(b * C::QS));
        es::simd<float, 16> dq = slm_f32<16>(at + static_cast<uint32_t>(C::B * C::QS + b * 64)) * kUnit;
        // Neighboring query rows reuse the same compressed K and V blocks.
        constexpr bool Once = (C::L == 1 && !C::Gqa16);
        es::simd<float, 32> sk = Kv5Codec::to_float(ld_run<16, Once>(tile + scales_at(b)));
        Kv5Codec::Codes codes = ld_run<kCodesB / 4, Once>(tile + codes_at(C::D, b));
        urange<2>([&](auto h) KV5_LAMBDA {
            es::simd<int8_t, 512> k = Kv5Codec::template operand<h>(codes);
            urange<2>([&](auto o) KV5_LAMBDA {
                es::simd<int8_t, 256> cells = k.template select<256, 1>(256 * o);
                es::simd<int, 128> z = dpas_i8<false, 8>(es::simd<int, 128>(0), es::simd<uint32_t, 128>(qw.template select<128, 1>(0)), cells);
                z = dpas_i8<true, 8>(es::simd<int, 128>(z << 8), es::simd<uint32_t, 128>(qw.template select<128, 1>(128)), cells);
                es::simd<float, 128> y = z;
                urange<8>([&](auto i) KV5_LAMBDA {
                    constexpr int c = 16 * h + 8 * o + i;
                    const float d = sk[c];
                    s.template select<16, 1>(16 * c) += es::simd<float, 16>(es::simd<float, 16>(y.template select<16, 1>(16 * i)) * dq) * d;
                });
            });
        });
    }
}

template <class C>
KV5_FN void kv5_score_block(const Kv5Win& w, const uint8_t* keys, const uint8_t* values, int at, int lt, int kb) {
    es::simd<float, 512> s;
    es::simd<float, 32> mag = kv5_magnitudes<C>(values);
    // A masked value must not set the scale for the visible part of a
    // 32-token tile. The cache can contain candidates beyond this query.
    kv5_scores<C>(s, keys, lt, es::log2(mag));
    es::simd<float, 32> one_over = es::inv(mag);
    if (lt == 0) {
        urange<2>([&](auto h) KV5_LAMBDA {
            es::simd<int, 16> cell(at + 16 * h, 1);
            one_over.template select<16, 1>(16 * h).merge(es::simd<float, 16>(0.0f), (cell < w.first) | (cell >= w.last));
        });
        slm_put_f32<32>(static_cast<uint32_t>(C::MAG + kb * 128), one_over);
    }
    if (at < w.lo_max || at + 32 > w.hi_min) {
        urange<32>([&](auto i) KV5_LAMBDA {
            es::simd<int, 16> cell(at + i);
            es::simd<float, 16> x = s.template select<16, 1>(16 * i), no(kMasked);
            x.merge(no, cell < w.lo);
            no.merge(x, cell < w.hi);
            s.template select<16, 1>(16 * i) = no;
        });
    }
    es::simd<float, 16> top(kMasked), total(0.0f);
    urange<32>([&](auto i) KV5_LAMBDA { top = larger<float, 16>(top, es::simd<float, 16>(s.template select<16, 1>(16 * i))); });
    es::simd<uint32_t, 256> pw;
    urange<32>([&](auto i) KV5_LAMBDA {
        es::simd<float, 16> p = es::exp2(es::simd<float, 16>(es::simd<float, 16>(s.template select<16, 1>(16 * i)) - top));
        const float r = one_over[i];
        total += p * r;
        es::simd<float, 16> t = mul_add<16>(p, es::simd<float, 16>(65535.0f), es::simd<float, 16>(8388608.0f));
        pw.template bit_cast_view<uint16_t>().template select<16, 2>(i / 2 * 32 + i % 2) =
            t.template bit_cast_view<uint16_t>().template select<16, 2>(0);
    });
    slm_put<256>(static_cast<uint32_t>(C::P + (lt * C::NB + kb) * 1024), pw);
    es::simd<float, 32> r;
    r.template select<16, 1>(0) = top;
    r.template select<16, 1>(16) = total;
    slm_put_f32<32>(static_cast<uint32_t>(C::TOP + (lt * C::NB + kb) * 128), r);
}

struct Kv5Weights {
    es::simd<uint32_t, 128> hi, lo;
    es::simd<uint32_t, 16> flip;
    float unit;
};

KV5_FN Kv5Weights kv5_weights(Kv5Codec::Scales sc, uint32_t p_at, uint32_t mag_at) {
    Kv5Weights r;
    r.flip = Kv5Codec::negative(sc);
    es::simd<float, 32> d = es::simd<float, 32>(es::abs(Kv5Codec::to_float(sc))) * slm_f32<32>(mag_at);
    const float top = es::hmax<float>(d);
    r.unit = top * (kUnit * 65536.0f / 65535.0f / 65535.0f);
    if (!(top > 0.0f)) { r.unit = 0.0f; return r; }
    es::simd<float, 1> f = es::inv(es::simd<float, 1>(top)) * 65535.0f;
    es::simd<float, 32> df = d * static_cast<float>(f[0]);
    es::simd<uint16_t, 32> dn = es::rnde<int>(df);
    df = df * (1.0f / 65536.0f);
    es::simd<uint32_t, 256> p = slm_run<256>(p_at);
    urange<8>([&](auto g) KV5_LAMBDA {
        auto in_float = [&](auto i) KV5_LAMBDA {
            constexpr int c = 4 * g + i;
            const float dc = df[c];
            es::simd<float, 16> x = p.template bit_cast_view<uint16_t>().template select<16, 2>(c / 2 * 32 + c % 2);
            es::simd<float, 16> t = mul_add<16>(x, es::simd<float, 16>(dc), es::simd<float, 16>(8388608.0f));
            return es::simd<uint32_t, 16>(t.template bit_cast_view<uint32_t>());
        };
        auto in_int = [&](auto i) KV5_LAMBDA {
            constexpr int c = 4 * g + i;
            const uint32_t dc = static_cast<uint16_t>(dn[c]);
            es::simd<uint32_t, 16> x = p.template bit_cast_view<uint16_t>().template select<16, 2>(c / 2 * 32 + c % 2);
            return es::simd<uint32_t, 16>(x * dc + 32768u);
        };
        es::simd<uint32_t, 16> a = in_float(std::integral_constant<int, 0>{});
        es::simd<uint32_t, 16> b = in_float(std::integral_constant<int, 1>{});
        es::simd<uint32_t, 16> even = in_int(std::integral_constant<int, 2>{});
        es::simd<uint32_t, 16> odd  = in_int(std::integral_constant<int, 3>{});
        even.template bit_cast_view<uint16_t>().template select<16, 2>(0) = a.template bit_cast_view<uint16_t>().template select<16, 2>(0);
        odd.template bit_cast_view<uint16_t>().template select<16, 2>(0)  = b.template bit_cast_view<uint16_t>().template select<16, 2>(0);
        r.lo.template select<16, 1>(16 * g) = pick_bits<16>(0x00FF00FFu, even, es::simd<uint32_t, 16>(odd << 8));
        r.hi.template select<16, 1>(16 * g) = pick_bits<16>(0x00FF00FFu, es::simd<uint32_t, 16>(even >> 8), odd);
    });
    return r;
}

KV5_FN void kv5_values(es::simd<float, 512>& acc, es::simd<float, 16>& all, Kv5Codec::Codes& codes, Kv5Weights& w, es::simd<float, 16> u) {
    {
        es::simd<uint32_t, 16> m = w.flip & (kStep * 0x01010101u);
        es::simd<int8_t, 32> row = m.template bit_cast_view<int8_t>().template select<32, 1>(0);
        es::simd<int, 16> z = dpas_i8<true, 1>(es::simd<int, 16>(0), w.hi, row);
        z = dpas_i8<true, 1>(es::simd<int, 16>(z << 8), w.lo, row);
        all += es::simd<float, 16>(z) * u;
    }
    urange<2>([&](auto h) KV5_LAMBDA {
        es::simd<int8_t, 512> v = Kv5Codec::template operand_flip<h>(codes, w.flip);
        urange<2>([&](auto o) KV5_LAMBDA {
            es::simd<int8_t, 256> dims = v.template select<256, 1>(256 * o);
            es::simd<int, 128> z = dpas_i8<true, 8>(es::simd<int, 128>(0), w.hi, dims);
            z = dpas_i8<true, 8>(es::simd<int, 128>(z << 8), w.lo, dims);
            es::simd<float, 128> y = z;
            urange<8>([&](auto i) KV5_LAMBDA {
                acc.template select<16, 1>(16 * (16 * h + 8 * o + i)) += es::simd<float, 16>(y.template select<16, 1>(16 * i)) * u;
            });
        });
    });
}

KV5_FN es::simd<float, 16> kv5_norm(es::simd<float, 16> sum) {
    es::simd<float, 16> n(0.0f), one = es::inv(sum);
    n.merge(one, es::simd<float, 16>(0.0f) < sum);
    return n;
}

template <int D, int Width = 32>
KV5_FN void kv5_emit(const Kv5Args& a, int g, int tile, int dv0, es::simd<float, 16 * Width> acc, es::simd<float, 16> norm) {
    Kv5Lanes n(a, tile);
    urange<16>([&](auto i) KV5_LAMBDA {
        if (n.tok() >= 0) {
            es::simd<float, Width> r = acc.template select<Width, 16>(i);
            const float f = norm[i];
            st_vec<float, Width>(reinterpret_cast<uint8_t*>(a.y + (static_cast<size_t>(n.token) * a.H + g * n.hg + n.head) * D + dv0),
                                 es::simd<float, Width>(r * f));
        }
        n.step();
    });
}

KV5_FN uint8_t* kv5_part_ptr(const Kv5Args& a, int D, int L, int g, int tile, int split) {
    return a.part + ((static_cast<size_t>(g * kv5_lane_groups(a, L) * L + tile)) * a.splits + split) * kv5_part_stride(D);
}

template <int D, int L, int Width = 32>
KV5_FN void kv5_merge_unit(const Kv5Args& a, int g, int tile, int b) {
    es::simd<float, 16> ref(kNone), sum(0.0f);
    for (int s = 0; s < a.splits; ++s) raise<16>(ref, ld_shared<float, 16>(kv5_part_ptr(a, D, L, g, tile, s)));
    es::simd<float, 16 * Width> acc(0.0f);
    for (int s = 0; s < a.splits; ++s) {
        const uint8_t* p = kv5_part_ptr(a, D, L, g, tile, s);
        es::simd<float, 32> h = ld_shared<float, 32>(p);
        es::simd<float, 16> f = es::exp2(es::simd<float, 16>(es::simd<float, 16>(h.template select<16, 1>(0)) - ref));
        sum += es::simd<float, 16>(h.template select<16, 1>(16)) * f;
        urange<Width / 4>([&](auto i) KV5_LAMBDA {
            es::simd<float, 64> x = ld_shared<float, 64>(p + 128 + b * Width * 64 + 256 * i);
            urange<4>([&](auto j) KV5_LAMBDA {
                acc.template select<16, 1>(64 * i + 16 * j) += es::simd<float, 16>(x.template select<16, 1>(16 * j)) * f;
            });
        });
    }
    kv5_emit<D, Width>(a, g, tile, b * Width, acc, kv5_norm(sum));
}

// For GQA-16, finish the segments on the same in-order queue. Each
// work item handles a disjoint set of channels in single-row split order.
class KW2Kv5Merge;
inline void launch_kv5_merge(sycl::queue& q, const Kv5Args& a) {
    constexpr int Width = 4, blocks = 128 / Width;
    const size_t n = static_cast<size_t>(a.HKV) * a.M * blocks;
    q.parallel_for<KW2Kv5Merge>(sycl::nd_range<1>(n, 8),
        [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
            const int id = static_cast<int>(it.get_global_linear_id());
            const int pair = id / blocks;
            kv5_merge_unit<128, 1, Width>(a, pair % a.HKV, pair / a.HKV, id % blocks);
        });
}

template <int D, int W, int L, bool Gqa16> class KW2Kv5Attn;
class KW2Kv5Append;

template <int D, int W, int L, bool Gqa16>
inline void launch_kv5_attn_t(sycl::queue& q, const Kv5Args& a) {
    using C = Kv5Cfg<D, W, L, Gqa16>;
    // splits_for produces powers of two. Keep the 64-bit products when
    // computing segment boundaries, even for long contexts.
    const int split_shift = std::countr_zero(static_cast<unsigned>(a.splits));
    const size_t n_groups = static_cast<size_t>(a.HKV) * static_cast<size_t>(kv5_lane_groups(a, L)) * static_cast<size_t>(a.splits);
#if GLIMMER_KV5_GRF_PROPS
    auto props = sx::properties{sycl::ext::intel::experimental::grf_size<128>};
#endif
    q.parallel_for<KW2Kv5Attn<D, W, L, Gqa16>>(
        sycl::nd_range<1>(n_groups * static_cast<size_t>(W), static_cast<size_t>(W)),
#if GLIMMER_KV5_GRF_PROPS
        props,
#endif
        [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
            es::slm_init<C::SLM>();
            const int wg = static_cast<int>(it.get_group(0));
            const int id = static_cast<int>(it.get_local_id(0));
            constexpr int B = C::B, NB = C::NB, VT = C::VT, S = C::S;
            const int nlg = Gqa16 ? a.M : kv5_lane_groups(a, L);
            const int lg = wg % nlg;
            const int split = (wg / nlg) & (a.splits - 1);
            const int g = (wg / nlg) >> split_shift;
            const int tile0 = lg * L, lt = id / NB, kb = id % NB;

            Kv5Win w;
            int first, last;
            if constexpr (Gqa16) {
                kv5_pack_gqa16<C>(a, g, tile0, id);
                last = a.pos0 + tile0 + 1;
                first = a.sw_win > 0 && last > a.sw_win ? last - a.sw_win : 0;
                w.first = w.lo_max = first;
                w.last = w.hi_min = last;
                w.lo = first;
                w.hi = last;
                es::barrier();
            } else {
                for (int u = id; u < L * B; u += W) kv5_pack_queries<C>(a, g, tile0 + u / B, u / B, u % B);
                w = kv5_lane_window(a, tile0 + lt);
                if (kb == 0) {
                    es::simd<int, 4> r(0);
                    r.template select<1, 1>(0) = w.first;
                    r.template select<1, 1>(1) = w.last;
                    slm_put<4>(static_cast<uint32_t>(C::WIN + lt * 16), es::simd<uint32_t, 4>(r.template bit_cast_view<uint32_t>()));
                }
                es::barrier();

                first = 0x7FFFFFFF;
                last = 0;
                for (int t = 0; t < L; ++t) {
                    es::simd<uint32_t, 4> r = slm_run<4>(static_cast<uint32_t>(C::WIN + t * 16));
                    const int lo = static_cast<int>(static_cast<uint32_t>(r[0]));
                    const int hi = static_cast<int>(static_cast<uint32_t>(r[1]));
                    first = lo < first ? lo : first;
                    last  = hi > last  ? hi : last;
                }
            }
            const int t0 = first < last ? first / 32 : 0;
            const int nt = first < last ? (last + 31) / 32 - t0 : 0;
            const int c0 = t0 + static_cast<int>((static_cast<int64_t>(nt) * split) >> split_shift);
            const int c1 = t0 + static_cast<int>((static_cast<int64_t>(nt) * (split + 1)) >> split_shift);
            const uint8_t* k = a.k + static_cast<size_t>(g) * head_stride(D, a.cap);
            const uint8_t* v = a.v + static_cast<size_t>(g) * head_stride(D, a.cap);
            const int s = id / VT, vt = id % VT, b = vt % B, lv = vt / B;

            es::simd<float, 16> ref(kNone), sum(0.0f), all(0.0f);
            es::simd<float, 512> acc(0.0f);
            for (int c = c0; c < c1; c += NB) {
                const int n = (c1 - c < NB) ? (c1 - c) : NB;
                if (kb < n) {
                    kv5_score_block<C>(w, k + static_cast<size_t>(c + kb) * tile_bytes(D),
                                       v + static_cast<size_t>(c + kb) * tile_bytes(D), 32 * (c + kb), lt, kb);
                }
                es::barrier();
                for (int j = n * s / S; j < n * (s + 1) / S; ++j) {
                    es::simd<float, 32> r = slm_f32<32>(static_cast<uint32_t>(C::TOP + (lv * NB + j) * 128));
                    es::simd<float, 16> top = r.template select<16, 1>(0);
                    if (es::hmax<float>(es::simd<float, 16>(top - ref)) > 0.0f) {
                        es::simd<float, 16> now = larger<float, 16>(ref, top);
                        es::simd<float, 16> f = es::exp2(es::simd<float, 16>(ref - now));
                        scale_rows<32>(acc, f);
                        sum = sum * f;
                        all = all * f;
                        ref = now;
                    }
                    es::simd<float, 16> e = es::exp2(es::simd<float, 16>(top - ref));
                    sum += es::simd<float, 16>(r.template select<16, 1>(16)) * e;
                    if (!(es::hmax<float>(e) > kNothing)) continue;
                    const uint8_t* tile = v + static_cast<size_t>(c + j) * tile_bytes(D);
                    Kv5Codec::Codes codes = ld_run<kCodesB / 4, L == 1 && !Gqa16>(tile + codes_at(D, b));
                    Kv5Weights x = kv5_weights(ld_cached<uint32_t, 16>(tile + scales_at(b)),
                                               static_cast<uint32_t>(C::P + (lv * NB + j) * 1024),
                                               static_cast<uint32_t>(C::MAG + j * 128));
                    if (x.unit > 0.0f) kv5_values(acc, all, codes, x, es::simd<float, 16>(e * x.unit));
                }
                es::barrier();
            }
            urange<32>([&](auto j) KV5_LAMBDA { acc.template select<16, 1>(16 * j) += all; });

            if constexpr (S > 1) {
                es::simd<float, 32> mine;
                mine.template select<16, 1>(0) = ref;
                mine.template select<16, 1>(16) = sum;
                slm_put_f32<32>(static_cast<uint32_t>(C::TOP + id * 128), mine);
                es::barrier();
                es::simd<float, 16> most(kNone);
                for (int h = 0; h < S; ++h) most = larger<float, 16>(most, slm_f32<16>(static_cast<uint32_t>(C::TOP + (h * VT + vt) * 128)));
                sum = 0.0f;
                for (int h = 0; h < S; ++h) {
                    es::simd<float, 32> r = slm_f32<32>(static_cast<uint32_t>(C::TOP + (h * VT + vt) * 128));
                    sum += es::simd<float, 16>(r.template select<16, 1>(16)) *
                           es::exp2(es::simd<float, 16>(es::simd<float, 16>(r.template select<16, 1>(0)) - most));
                }
                scale_rows<32>(acc, es::exp2(es::simd<float, 16>(ref - most)));
                ref = most;
                for (int h = S / 2; h >= 1; h /= 2) {
                    const uint32_t at = static_cast<uint32_t>(C::P + (s % h * VT + vt) * 2048);
                    if (s >= h && s < 2 * h) slm_put_f32<512>(at, acc);
                    es::barrier();
                    if (s < h) urange<8>([&](auto i) KV5_LAMBDA { acc.template select<64, 1>(64 * i) += slm_f32<64>(at + 256u * i); });
                    es::barrier();
                }
            }
            if (a.splits == 1) {
                if (s == 0) kv5_emit<D>(a, g, tile0 + lv, 32 * b, acc, kv5_norm(sum));
                return;
            }
            if (s == 0) {
                uint8_t* p = kv5_part_ptr(a, D, L, g, tile0 + lv, split);
                if (b == 0) {
                    st_shared<float, 16>(p, ref);
                    st_shared<float, 16>(p + 64, sum);
                }
                urange<8>([&](auto i) KV5_LAMBDA {
                    st_shared<float, 64>(p + 128 + b * 2048 + 256 * i, es::simd<float, 64>(acc.template select<64, 1>(64 * i)));
                });
                if constexpr (!Gqa16) fence_shared();
            }
            if constexpr (Gqa16) return;
            es::barrier();
            int32_t* done = a.done + g * nlg + lg;
            if (id == 0) {
                const int n = fetch_inc(done);
                es::simd<uint32_t, 4> r(static_cast<uint32_t>(n));
                slm_put<4>(static_cast<uint32_t>(C::CNT), r);
            }
            es::barrier();
            es::simd<uint32_t, 4> r = slm_run<4>(static_cast<uint32_t>(C::CNT));
            if (static_cast<int>(static_cast<uint32_t>(r[0])) != a.splits - 1) return;
            for (int u = id; u < L * B; u += W) kv5_merge_unit<D, L>(a, g, tile0 + u / B, u % B);
            if (id == 0) st_shared<int, 1>(reinterpret_cast<uint8_t*>(done), es::simd<int, 1>(0));
        });
}

// Append new K, V rows (pos .. pos + M - 1) into packed KvQ5_0 cache!
// Supports both separate (k, v) buffers and stacked kv_buf ([M][2 * HKV * D]).
inline void launch_kv5_append(sycl::queue& q, const float* k_buf, const float* v_buf, bool kv_stacked,
                              uint8_t* kc, uint8_t* vc, int M, int HKV, int D, int cap, int pos) {
    if (M <= 0 || HKV <= 0 || D != 128 || pos < 0 || pos + M > cap) return;
    const int t0 = pos / kCells;
    const int nt = (pos + M + kCells - 1) / kCells - t0;
    const int blocks = D / 32;
    const size_t total = static_cast<size_t>(2 * HKV * blocks * nt);
    const size_t kv_dim = static_cast<size_t>(HKV) * static_cast<size_t>(D);
    const size_t row_stride = kv_stacked ? (2u * kv_dim) : kv_dim;
    const float* v_base = kv_stacked ? (k_buf + kv_dim) : v_buf;
#if GLIMMER_KV5_GRF_PROPS
    auto props = sx::properties{sycl::ext::intel::experimental::grf_size<128>};
#endif
    q.parallel_for<KW2Kv5Append>(
        sycl::nd_range<1>(total, 1),
#if GLIMMER_KV5_GRF_PROPS
        props,
#endif
        [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
            const int id = static_cast<int>(it.get_global_id(0));
            const int is_v = id % 2;
            const int b = (id / 2) % blocks;
            const int u = id / 2 / blocks;
            const int g = u / nt;
            const int t = t0 + u % nt;
            const int lo = pos > kCells * t ? pos : kCells * t;
            const int end = pos + M;
            const int hi = end < kCells * t + kCells ? end : kCells * t + kCells;
            uint8_t* tile = (is_v ? vc : kc) + static_cast<size_t>(g) * head_stride(D, cap) + static_cast<size_t>(t) * tile_bytes(D);
            Kv5Codec::Scales sc = ld_shared<uint32_t, 16>(tile + scales_at(b));
            Kv5Codec::Codes codes = ld_shared_run<kCodesB / 4>(tile + codes_at(D, b));
            es::simd<uint32_t, 256> w;
            urange<2>([&](auto h) KV5_LAMBDA { w.template select<128, 1>(128 * h) = Kv5Codec::expand(codes.template select<80, 1>(80 * h)); });
            for (int c = lo; c < hi; ++c) {
                const float* src_row = (is_v ? v_base : k_buf) + static_cast<size_t>(c - pos) * row_stride + static_cast<size_t>(g) * D + b * 32;
                es::simd<float, 32> x = ld_cached<float, 32>(reinterpret_cast<const uint8_t*>(src_row));
                const float amax = es::hmax<float>(es::simd<float, 32>(es::abs(x)));
                es::simd<int, 32> plus, minus, none(0);
                urange<32>([&](auto i) KV5_LAMBDA { plus.template select<1, 1>(i) = 32 - i; });
                minus = plus;
                plus.merge(none, x < es::simd<float, 32>(amax));
                minus.merge(none, es::simd<float, 32>(-amax) < x);
                const float top = (es::hmax<int>(plus) >= es::hmax<int>(minus)) ? amax : -amax;
                es::simd<float, 1> d(top * -0.0625f), id1(0.0f);
                if (amax > 1e-30f) {
                    es::simd<float, 1> y = es::inv(d);
                    es::simd<float, 1> rest = mul_add<1>(es::simd<float, 1>(d * -1.0f), y, es::simd<float, 1>(1.0f));
                    id1 = mul_add<1>(y, rest, y);
                }
                es::simd<float, 32> f = x * static_cast<float>(id1[0]);
                es::simd<int, 32> qv = es::simd<float, 32>(f + 16.5f);
                qv.merge(es::simd<int, 32>(31), es::simd<int, 32>(31) < qv);
                qv.merge(es::simd<int, 32>(0), qv < es::simd<int, 32>(0));
                es::simd<uint8_t, 32> v8 = es::simd<int, 32>((qv << 3) ^ 128);
                es::simd<uint32_t, 1> bits = d.template bit_cast_view<uint32_t>();
                sc.template bit_cast_view<uint16_t>().template select<1, 1>(c % kCells) = static_cast<uint16_t>(bits_to_fp16(static_cast<uint32_t>(bits[0])));
                if (is_v) w.template bit_cast_view<uint8_t>().template select<32, 32>(c % kCells) = v8;
                else      w.template bit_cast_view<uint8_t>().template select<32, 1>((c % kCells) * 32) = v8;
            }
            urange<2>([&](auto h) KV5_LAMBDA { codes.template select<80, 1>(80 * h) = Kv5Codec::pack(w.template select<128, 1>(128 * h)); });
            st_vec<uint32_t, 16>(tile + scales_at(b), sc);
            st_run<kCodesB / 4>(tile + codes_at(D, b), codes);
        });
}

struct Kv5Scratch {
    uint8_t* part = nullptr;
    size_t part_cap = 0;
    int32_t* done = nullptr;
    size_t done_cap = 0;

    bool ensure(sycl::queue& q, size_t pbytes, size_t dints) {
        // A previous window may still be using these buffers on the in-order queue.
        if ((part && pbytes > part_cap) || (done && dints > done_cap)) q.wait_and_throw();
        if (pbytes > part_cap) {
            if (part) sycl::free(part, q);
            part = static_cast<uint8_t*>(sycl::aligned_alloc_device(64, pbytes, q));
            part_cap = part ? pbytes : 0;
            if (!part) return false;
        }
        if (dints > done_cap) {
            if (done) sycl::free(done, q);
            done = static_cast<int32_t*>(sycl::aligned_alloc_device(64, dints * sizeof(int32_t), q));
            done_cap = done ? dints : 0;
            if (!done) return false;
            q.memset(done, 0, dints * sizeof(int32_t)).wait();
        }
        return true;
    }
};

inline Kv5Scratch& scratch_of(int dev) {
    static std::mutex mu;
    static std::unordered_map<int, Kv5Scratch> map;
    std::lock_guard<std::mutex> lk(mu);
    return map[dev];
}

inline bool launch_kv5_solo_attention(sycl::queue& q,
                                      const float* q_buf, const void* cache_k, const void* cache_v,
                                      float* out, int pos0, int T, int n_head, int n_kv, int head_dim,
                                      int sw_win, int cap, float scale) {
    if (!w2_kv5_enabled() || head_dim != 128 || T <= 0 || n_kv <= 0 || (n_head % n_kv) != 0 || cap <= 0) return false;
    const int dev = sycl_rt::current_device();
    const int cores = (sycl_rt::device_info(dev).arch == sycl_rt::IntelArch::BmgG31) ? 32 : 20;

    Kv5Args a{};
    a.q = q_buf;
    a.k = static_cast<const uint8_t*>(cache_k);
    a.v = static_cast<const uint8_t*>(cache_v);
    a.y = out;
    a.M = T;
    a.H = n_head;
    a.HKV = n_kv;
    a.cap = cap;
    a.pos0 = pos0;
    a.sw_win = sw_win;
    a.scale = scale;

    constexpr int W = 32, L = 1;
    // With 16 query heads per KV head, a tile represents exactly one token.
    // Match the one-token split count so verification uses the same FP32
    // merge order regardless of the number of proposals.
    constexpr int min_cells = 512;
    const bool gqa16 = n_head == 16 * n_kv;
    const bool decode = T <= 64 && gqa16;
    const int groups = decode ? n_kv : n_kv * kv5_lane_groups(a, L);
    auto splits_for = [&](int end) {
        const int cells = sw_win > 0 ? std::min(end, sw_win) : end;
        int n = 1;
        while (groups * n < cores * (64 / W) && cells / (2 * n) >= min_cells) n *= 2;
        return n;
    };

    a.splits = splits_for(pos0 + T);
    if (a.splits > 1) {
        // Bound scratch to one 16-row draft block (8.125 MiB at 32 splits
        // and two KV heads). Smaller batches preserve each row's split count.
        if (decode) a.M = std::min(T, 16);
        Kv5Scratch& sc = scratch_of(dev);
        // Only the in-kernel merge needs a last-arrival counter.
        while (!sc.ensure(q, kv5_part_bytes(a, L, head_dim),
                          gqa16 ? 0 : static_cast<size_t>(n_kv) * kv5_lane_groups(a, L))) {
            if (!decode || a.M == 1) return false;
            a.M /= 2;
        }
        a.part = sc.part;
        a.done = sc.done;
    }

    const int batch = a.M;
    const int max_splits = a.splits;
    for (int row = 0; row < T; row += a.M) {
        a.M = std::min(batch, T - row);
        a.pos0 = pos0 + row;
        a.q = q_buf + static_cast<size_t>(row) * n_head * head_dim;
        a.y = out + static_cast<size_t>(row) * n_head * head_dim;
        if (decode) {
            a.splits = splits_for(a.pos0 + 1);
            // A window of at most 64 tokens can cross just one boundary.
            if (a.splits < max_splits) a.M = std::min(a.M, min_cells * max_splits - a.pos0 - 1);
        }
        if (gqa16) {
            launch_kv5_attn_t<128, W, L, true>(q, a);
            if (a.splits > 1) launch_kv5_merge(q, a);
        } else {
            launch_kv5_attn_t<128, W, L, false>(q, a);
        }
    }
    return true;
}

} // namespace strata::glimmer::sycl_kernels::w2_kv5
