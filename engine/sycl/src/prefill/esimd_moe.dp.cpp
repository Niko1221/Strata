// 151-b70: fused int8 DPAS expert products (ESIMD, Battlemage) - see include/strata/prefill/esimd_moe.hpp and
// docs/INTEL_INT8_EXPERTS.md (the behaviour note).
//
//  * Tile.  One hardware thread owns 16 output rows (a DPAS N tile; for gate/up the 16 virtual rows alternate gate/up) and up to
//    MT x 8 activation rows (MT = 2, 4 or 8, picked per group from the experts' mean row count).  It walks K in steps of 32:
//    decode the 16 weight rows' 32 values into the B operand (registers only), then for each of its row tiles one s8 DPAS 8x16x32
//    into a zeroed int32 tile, converted to float and scaled by (weight scale of the row and 32-block) x (activation scale of the
//    row and 32-block) into a float accumulator.  There is no shared memory and no barrier.
//  * Decode once per tile: the B operand is decoded once per thread and applied to all its MT row tiles.  An expert with more rows
//    than 8 x MT is split over row-block threads, each decoding again.  A thread's accumulators are MT tiles of 512 bytes in an
//    8 KB register file (256 GRF of 32 bytes): MT 12, or two output tiles per thread, spilled (3-15 KB) and ran 2-5x slower.
//  * Scales.  Activations: q8_1 as llama.cpp (d = amax / 127, q = round half away from zero), one float per row and 32 of K.
//    Weights: IQ3_S d (1 + 2 s), IQ3_XXS d (2 s + 1) / 4, IQ2_S d (2 s + 1) / 8 per 16 (two DPAS per 32 with the other half
//    zeroed), IQ4_NL d per 32, Q2_0 d per 64; the int8 values are the codebook entries with their signs, never rounded.  The int32
//    dot product of a 32-block is exact and exactly convertible to float.  The float accumulation order is fixed (K ascending).
//  * Edge cases.  Rows are padded to tiles of 8 with zeros (stores are masked to the real rows); a group of up to 16 experts per
//    launch; K a multiple of 256 (IQ3_S / IQ3_XXS / IQ2_S) / 64 (Q2_0) / 32 (IQ4_NL); output rows a multiple of 16.  Blob reads
//    never go past a matrix end.
//  * Fallback.  available() is false without the s8 8x16x32 DPAS (a non-Battlemage device) and the caller keeps the dequantize +
//    oneMKL path; gate_up()/down() return false for a type / shape they do not handle.
//  * ESIMD on this compiler (oneAPI 2026.1, bmg-g31): a dynamic index into the kernel-argument arrays, and `/` or `%` by a run-time
//    value, gave wrong values / garbage pointers (the first weight read faulted the GPU); the kernels use constant-index reads
//    (pick_expert) and 2-D grids.  gather<T, N, VS> with VS > 1 is not available on Battlemage.
#include <sycl/sycl.hpp>
#include "strata/kprof.hpp"
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#include <sycl/ext/oneapi/matrix/matrix.hpp>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <type_traits>
#include <string>
#include <vector>
#include <unordered_map>
#include "strata/sycl_queue.hpp"
#include "strata/core/geometry.hpp"
#include "strata/prefill/esimd_moe.hpp"
#include "../qwen4_bmg.hpp"

#ifdef STRATA_I8_NO_ESIMD
// an AOT build for a device without the s8 8x16x32 DPAS (Alchemist, Xe-HPC): no ESIMD kernels, available() is false
namespace strata::prefill::i8 {
void make_layout(Layout& lo, const int32_t* cnt, int n) {
    lo.n = n;
    int r = 0, t = 0;
    for (int i = 0; i < n; ++i) { lo.cnt[i] = cnt[i]; lo.row0[i] = r; lo.tile0[i] = t; r += cnt[i]; t += (cnt[i] + 7) / 8; }
    lo.row0[n] = r;
    lo.tile0[n] = t;
}
bool available(void*) { return false; }
bool battlemage(void*) { return false; }
bool any_battlemage() { return false; }
size_t xq_bytes(const Layout& lo, int K) { return (size_t) lo.tile0[lo.n] * 8 * K; }
size_t dx_bytes(const Layout& lo, int K) { return (size_t) lo.tile0[lo.n] * (K / 32) * 8 * sizeof(float); }
bool workspace(const Layout&, int, int, Workspace&, void*) { return false; }
void quantize_rows(const uint16_t*, const Layout&, int, int8_t*, float*, void*) {}
bool gate_up(int, const uint8_t* const*, size_t, int, const Layout&, int, const int8_t*, const float*, float*, void*) { return false; }
void swiglu_quantize(const float*, const Layout&, int, int8_t*, float*, void*) {}
bool down(int, const uint8_t* const*, size_t, int, const Layout&, int, const int8_t*, const float*, float*, void*) { return false; }
bool device_project_all(int, int, const uint8_t* const*, const int32_t*, const int32_t*, int, int, int,
                        size_t, size_t, int, int, const float*, float*, float*, void*, bool) { return false; }
}  // namespace strata::prefill::i8
#else
namespace strata::prefill::i8 {
namespace {
#define GGML_TABLE_BEGIN(type, name, size) static const type name[size] = {
#define GGML_TABLE_END() };
#include "iq_tables.inc"
#include "iq2xxs_grid.inc"
#undef GGML_TABLE_BEGIN
#undef GGML_TABLE_END
// the IQ2_XS codebook, from the header that already holds it
namespace quant_common {
#define GGML_COMMON_IMPL_CPP
#include "strata/quant/strata-quant-common.h"
#undef GGML_COMMON_IMPL_CPP
}  // namespace quant_common
using quant_common::iq2xs_grid;

using namespace sycl::ext::intel::esimd;
namespace xmx = sycl::ext::intel::esimd::xmx;
using half = sycl::half;

// ggml types handled
constexpr int T_Q5_1 = 7, T_Q8_0 = 8, T_Q2K = 10, T_Q3K = 11, T_Q4K = 12, T_Q5K = 13, T_Q6K = 14;
constexpr int T_IQ2XXS = 16, T_IQ2XS = 17, T_IQ3XXS = 18, T_IQ4NL = 20, T_IQ3S = 21, T_IQ2S = 22, T_IQ4XS = 23, T_Q2_0 = 42;
template <int F> constexpr int blk_bytes() {
    return F == T_Q6K ? 210 : F == T_Q5K ? 176 : F == T_Q4K ? 144 : F == T_IQ4XS ? 136 :
           F == T_Q3K ? 110 : F == T_Q2K ? 84 :
           F == T_IQ2XXS ? 66 : F == T_IQ2XS ? 74 : F == T_IQ3S ? 110 : F == T_IQ3XXS ? 98 : F == T_IQ2S ? 82 :
           F == T_Q8_0 ? 34 : F == T_Q5_1 ? 24 : 18;
}
constexpr int block_bytes_of(int f) {
    return f == T_Q6K ? 210 : f == T_Q5K ? 176 : f == T_Q4K ? 144 : f == T_IQ4XS ? 136 :
           f == T_Q3K ? 110 : f == T_Q2K ? 84 :
           f == T_IQ2XXS ? 66 : f == T_IQ2XS ? 74 : f == T_IQ3S ? 110 : f == T_IQ3XXS ? 98 : f == T_IQ2S ? 82 :
           f == T_Q8_0 ? 34 : f == T_Q5_1 ? 24 : 18;
}
constexpr int block_vals_of(int f) {
    return (f == T_Q2K || f == T_Q3K || f == T_Q4K || f == T_Q5K || f == T_Q6K || f == T_IQ4XS ||
            f == T_IQ2XXS || f == T_IQ2XS || f == T_IQ3S || f == T_IQ3XXS || f == T_IQ2S) ? 256
         : f == T_Q2_0 ? 64 : 32;
}

// One device table buffer (uint32 units): the codebooks the decoders gather from.
constexpr int O_IQ3S = 0;        // iq3s_grid[512]
constexpr int O_IQ3XXS = 512;    // iq3xxs_grid[256]
constexpr int O_IQ2S = 768;      // iq2s_grid[1024] as 2048 dwords (low dword of an entry first)
constexpr int O_KSIGNS = 2816;   // ksigns_iq2xs[128], one byte in the low byte of each dword
constexpr int O_IQ4 = 2944;      // [256]: byte b -> kvalues_iq4nl[b & 15] in byte 0, kvalues_iq4nl[b >> 4] in byte 1
constexpr int O_Q2 = 3200;       // [256]: byte b -> its four 2-bit codes minus 1, as four int8 (Q2_0 values)
constexpr int N_TABLE = 3456;
constexpr int O_IQ2XXS = N_TABLE; // 256 eight-byte grid entries, opt-in allocation only
constexpr int O_IQ2XS = O_IQ2XXS + 512;   // 512 eight-byte grid entries, the same opt-in

uint32_t* tables(sycl::queue& q) {
    static std::mutex mu;
    static std::unordered_map<sycl::device, uint32_t*> per_dev;   // a layer split has one prompt path per card
    std::lock_guard<std::mutex> lk(mu);
    uint32_t*& t = per_dev[q.get_device()];
    if (!t) {
        const int table_size = N_TABLE + (iq2_xxs_enabled() ? 512 + 1024 : 0);
        std::vector<uint32_t> h(table_size, 0);
        for (int i = 0; i < 512; ++i) h[O_IQ3S + i] = iq3s_grid[i];
        for (int i = 0; i < 256; ++i) h[O_IQ3XXS + i] = iq3xxs_grid[i];
        for (int i = 0; i < 1024; ++i) { h[O_IQ2S + 2 * i] = (uint32_t) iq2s_grid[i]; h[O_IQ2S + 2 * i + 1] = (uint32_t) (iq2s_grid[i] >> 32); }
        for (int i = 0; i < 128; ++i) h[O_KSIGNS + i] = ksigns_iq2xs[i];
        for (int b = 0; b < 256; ++b) {
            h[O_IQ4 + b] = (uint32_t) (uint8_t) kvalues_iq4nl[b & 15] | ((uint32_t) (uint8_t) kvalues_iq4nl[b >> 4] << 8);
            uint32_t q2 = 0;
            for (int k = 0; k < 4; ++k) q2 |= (uint32_t) (uint8_t) (int8_t) (((b >> (2 * k)) & 3) - 1) << (8 * k);
            h[O_Q2 + b] = q2;
        }
        if (iq2_xxs_enabled()) {
            for (int i = 0; i < 256; ++i) {
                h[O_IQ2XXS + 2 * i] = (uint32_t) iq2xxs_grid[i];
                h[O_IQ2XXS + 2 * i + 1] = (uint32_t) (iq2xxs_grid[i] >> 32);
            }
            for (int i = 0; i < 512; ++i) {
                h[O_IQ2XS + 2 * i] = (uint32_t) iq2xs_grid[i];
                h[O_IQ2XS + 2 * i + 1] = (uint32_t) (iq2xs_grid[i] >> 32);
            }
        }
        uint32_t* d = sycl::malloc_device<uint32_t>(table_size, q);
        q.memcpy(d, h.data(), table_size * 4);
        q.wait();
        t = d;
    }
    return t;
}

// unaligned 32-bit read at a 2-byte aligned byte offset (per lane) through two dword gathers
SYCL_ESIMD_FUNCTION inline simd<uint32_t, 16> ld32(const uint8_t* base, simd<uint32_t, 16> off) {
    simd<uint32_t, 16> a = off & ~3u;
    simd<uint32_t, 16> lo = gather<uint32_t, 16>(reinterpret_cast<const uint32_t*>(base), a);
    simd<uint32_t, 16> hi = gather<uint32_t, 16>(reinterpret_cast<const uint32_t*>(base), a + 4u);
    simd<uint32_t, 16> sh = (off & 2u) << 3;   // 0 or 16
    return (lo >> sh) | ((hi << 16) << (16u - sh));
}
// the same with the second dword clamped to byte offset `lim` (the last dword of the matrix): the down matrix ends the expert blob, and a block
// whose last field is not dword aligned would otherwise read up to 3 bytes past it
SYCL_ESIMD_FUNCTION inline simd<uint32_t, 16> ld32c(const uint8_t* base, simd<uint32_t, 16> off, uint32_t lim) {
    simd<uint32_t, 16> a = off & ~3u;
    simd<uint32_t, 16> a2 = a + 4u;
    a2.merge(simd<uint32_t, 16>(lim), a2 > lim);
    simd<uint32_t, 16> lo = gather<uint32_t, 16>(reinterpret_cast<const uint32_t*>(base), a);
    simd<uint32_t, 16> hi = gather<uint32_t, 16>(reinterpret_cast<const uint32_t*>(base), a2);
    simd<uint32_t, 16> sh = (off & 2u) << 3;
    return (lo >> sh) | ((hi << 16) << (16u - sh));
}
SYCL_ESIMD_FUNCTION inline simd<uint32_t, 16> ld16(const uint8_t* base, simd<uint32_t, 16> off) {
    simd<uint32_t, 16> a = off & ~3u;
    simd<uint32_t, 16> lo = gather<uint32_t, 16>(reinterpret_cast<const uint32_t*>(base), a);
    return (lo >> ((off & 2u) << 3)) & 0xffffu;
}
// 4-byte aligned 32-bit read (Q4_K / Q5_K / IQ4_XS superblocks are 144 / 176 / 136 B, 4-byte aligned throughout)
SYCL_ESIMD_FUNCTION inline simd<uint32_t, 16> ld32a(const uint8_t* base, simd<uint32_t, 16> off) {
    return gather<uint32_t, 16>(reinterpret_cast<const uint32_t*>(base), off);
}
SYCL_ESIMD_FUNCTION inline simd<uint32_t, 32> ld64a(const uint8_t* base, simd<uint32_t, 16> off) {
    return gather<uint32_t, 32, 2>(reinterpret_cast<const uint32_t*>(base), off, simd_mask<16>(1), simd<uint32_t, 32>(0));
}
SYCL_ESIMD_FUNCTION inline simd<uint32_t, 64> ld128a(const uint8_t* base, simd<uint32_t, 16> off) {
    return gather<uint32_t, 64, 4>(reinterpret_cast<const uint32_t*>(base), off, simd_mask<16>(1), simd<uint32_t, 64>(0));
}
SYCL_ESIMD_FUNCTION inline simd<uint32_t, 128> ld256a(const uint8_t* base, simd<uint32_t, 16> off) {
    return gather<uint32_t, 128, 8>(reinterpret_cast<const uint32_t*>(base), off, simd_mask<16>(1), simd<uint32_t, 128>(0));
}
// Unaligned 32-byte (8-dword) read at any 2-byte aligned offset per lane via 1x ld256a + 1x ld32a
// (2 LSC gather messages instead of 16 for 8x ld32). Safe whenever off + 36 <= matrix_end.
SYCL_ESIMD_FUNCTION inline simd<uint32_t, 128> ld256_u2(const uint8_t* base, simd<uint32_t, 16> off) {
    simd<uint32_t, 16> a = off & ~3u;
    simd<uint32_t, 128> v = ld256a(base, a);
    simd<uint32_t, 16> v8 = ld32a(base, a + 32u);
    simd<uint32_t, 16> sh = (off & 2u) << 3;   // 0 or 16
    simd<uint32_t, 128> out = 0u;
#pragma unroll
    for (int r = 0; r < 7; ++r) {
        simd<uint32_t, 16> lo = v.template select<16, 1>(16 * r);
        simd<uint32_t, 16> hi = v.template select<16, 1>(16 * (r + 1));
        out.template select<16, 1>(16 * r) = (lo >> sh) | ((hi << 16) << (16u - sh));
    }
    simd<uint32_t, 16> lo7 = v.template select<16, 1>(112);
    out.template select<16, 1>(112) = (lo7 >> sh) | ((v8 << 16) << (16u - sh));
    return out;
}
SYCL_ESIMD_FUNCTION inline simd<float, 16> half_of(simd<uint32_t, 16> h16) {
    simd<uint16_t, 16> lo = h16.template bit_cast_view<uint16_t>().template select<16, 2>(0);
    simd<half, 16> hh = lo.template bit_cast_view<half>();
    simd<float, 16> f = hh;
    return f;
}
constexpr int kBiasBits = 0x4B400000;
constexpr float kBiasVal = 12582912.0f;

SYCL_ESIMD_FUNCTION inline simd<int, 128> dpas_s8(simd<uint32_t, 128> b, simd<int, 64> a) {
    simd<int, 128> bi = b.template bit_cast_view<int>();
    return xmx::dpas<8, 8, int, int, int, int, xmx::dpas_argument_type::s8, xmx::dpas_argument_type::s8>(simd<int, 128>(0), bi, a);
}
// Wave-2 kBiasBits FMA DPAS: 0-ULP bit-exact to float(dpas_s8(b, a)) for every 32-element s8 dot product
// (|dot| <= 516,128 << 4,194,304) with zero int32->float conversion instructions!
SYCL_ESIMD_FUNCTION inline simd<float, 128> dpas_s8_f32(simd<uint32_t, 128> b, simd<int, 64> a) {
    simd<int, 128> bi = b.template bit_cast_view<int>();
    simd<int, 128> raw = xmx::dpas<8, 8, int, int, int, int, xmx::dpas_argument_type::s8, xmx::dpas_argument_type::s8>(simd<int, 128>(kBiasBits), bi, a);
    return simd<float, 128>(raw.template bit_cast_view<float>()) - kBiasVal;
}
// sign nibble -> four negation bytes: (g ^ mask) + m negates the bytes whose sign bit is set (g is never 0xFF per byte)
SYCL_ESIMD_FUNCTION inline simd<uint32_t, 16> apply_signs(simd<uint32_t, 16> g, simd<uint32_t, 16> nib) {
    simd<uint32_t, 16> m = ((nib * 0x00204081u) & 0x01010101u);
    simd<uint32_t, 16> mask = m * 255u;
    return (g ^ mask) + m;
}
SYCL_ESIMD_FUNCTION inline void k4_sc_min(int ib, simd<uint32_t, 16> w0, simd<uint32_t, 16> w1, simd<uint32_t, 16> w2,
                                          simd<uint32_t, 16>& sc, simd<uint32_t, 16>& mn) {
    if (ib < 4) {
        sc = (w0 >> (8 * ib)) & 0x3fu;
        mn = (w1 >> (8 * ib)) & 0x3fu;
    } else {
        const int sh = 8 * (ib & 3);
        simd<uint32_t, 16> b0 = (w0 >> sh) & 0xffu;
        simd<uint32_t, 16> b1 = (w1 >> sh) & 0xffu;
        simd<uint32_t, 16> b2 = (w2 >> sh) & 0xffu;
        sc = (b2 & 0xfu) | ((b0 >> 6) << 4);
        mn = (b2 >> 4) | ((b1 >> 6) << 4);
    }
}
SYCL_ESIMD_FUNCTION inline simd<uint32_t, 16> q6_sub32_esimd(simd<uint32_t, 16> u6) {
    return (u6 & 0x1f1f1f1fu) | (((u6 ^ 0x20202020u) >> 5 & 0x01010101u) * 0xe0u);
}
template <int F>
SYCL_ESIMD_FUNCTION inline void load_kq_sb(const uint8_t* We, simd<uint32_t, 16> ro, uint32_t lim, int sb,
                                           simd<float, 16>& d, simd<float, 16>& dmin,
                                           simd<uint32_t, 16>& w0, simd<uint32_t, 16>& w1,
                                           simd<uint32_t, 16>& w2, simd<uint32_t, 16>& w3,
                                           simd<uint32_t, 128>& qh_sb) {
    (void) lim;
    (void) w3;
    if constexpr (F == T_Q4K || F == T_Q5K) {
        const uint32_t P = (uint32_t) sb * blk_bytes<F>();
        simd<uint32_t, 64> hdr = ld128a(We, ro + P);
        const simd<uint32_t, 16> dm32 = hdr.template select<16, 1>(0);
        d = half_of(dm32 & 0xffffu);
        dmin = half_of(dm32 >> 16);
        w0 = hdr.template select<16, 1>(16);
        w1 = hdr.template select<16, 1>(32);
        w2 = hdr.template select<16, 1>(48);
        if constexpr (F == T_Q5K) {
            qh_sb = ld256a(We, ro + (P + 16u));
        }
    } else if constexpr (F == T_Q2K) {
        const uint32_t P = (uint32_t) sb * 84u;
        simd<uint32_t, 64> sc = ld128a(We, ro + P);
        w0 = sc.template select<16, 1>(0);
        w1 = sc.template select<16, 1>(16);
        w2 = sc.template select<16, 1>(32);
        w3 = sc.template select<16, 1>(48);
        const simd<uint32_t, 16> dm32 = ld32a(We, ro + (P + 80u));
        d = half_of(dm32 & 0xffffu);
        dmin = half_of(dm32 >> 16);
    } else if constexpr (F == T_Q3K) {
        const uint32_t P = (uint32_t) sb * 110u;
        d = half_of(ld16(We, ro + (P + 108u)));
        w0 = ld32(We, ro + (P + 96u));
        w1 = ld32(We, ro + (P + 100u));
        w2 = ld32c(We, ro + (P + 104u), lim);
        qh_sb = ld256_u2(We, ro + P);
    } else if constexpr (F == T_Q6K) {
        const uint32_t P = (uint32_t) sb * 210u;
        d = half_of(ld16(We, ro + (P + 208u)));
    }
}
template <int F>
SYCL_ESIMD_FUNCTION inline void decode_kq_ib(const uint8_t* We, simd<uint32_t, 16> ro, uint32_t lim, int sb, int ib,
                                             simd<float, 16> d, simd<float, 16> dmin,
                                             simd<uint32_t, 16> w0, simd<uint32_t, 16> w1,
                                             simd<uint32_t, 16> w2, simd<uint32_t, 16> w3,
                                             simd<uint32_t, 128>& qh_sb, simd<uint32_t, 128>& qs_pair,
                                             simd<uint32_t, 128>& fr0, simd<uint32_t, 128>& fr1,
                                             simd<float, 16>& sw0, simd<float, 16>& sw1,
                                             simd<float, 16>& mw0, simd<float, 16>& mw1) {
    (void) w3;
    (void) mw1;
    if constexpr (F == T_Q8_0) {
        const uint32_t P = (uint32_t) (sb * 8 + ib) * 34u;
        sw0 = half_of(ld16(We, ro + P));
#pragma unroll
        for (int r = 0; r < 8; ++r)
            fr0.template select<16, 1>(16 * r) = ld32c(We, ro + (P + 2u + 4u * (uint32_t) r), lim);
    } else if constexpr (F == T_Q5_1) {
        const uint32_t P = (uint32_t) (sb * 8 + ib) * 24u;
        const simd<uint32_t, 16> dm32 = ld32c(We, ro + P, lim);
        sw0 = half_of(dm32 & 0xffffu);
        mw0 = -half_of(dm32 >> 16);   // Q5_1 adds + m * sum(q_x), while HAS_MIN subtracts - mw0 * sum(q_x)
        const simd<uint32_t, 16> qh = ld32c(We, ro + (P + 4u), lim);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const simd<uint32_t, 16> vl = ld32c(We, ro + (P + 8u + 4u * (uint32_t) j), lim);
            const simd<uint32_t, 16> vh = qh >> (4 * j);
            simd<uint32_t, 16> vi0 = vl & 0x0f0f0f0fu;
            vi0 |= (vh << 4) & 0x00000010u;
            vi0 |= (vh << 11) & 0x00001000u;
            vi0 |= (vh << 18) & 0x00100000u;
            vi0 |= (vh << 25) & 0x10000000u;
            fr0.template select<16, 1>(16 * j) = vi0;
            simd<uint32_t, 16> vi1 = (vl >> 4) & 0x0f0f0f0fu;
            vi1 |= (vh >> 12) & 0x00000010u;
            vi1 |= (vh >> 5) & 0x00001000u;
            vi1 |= (vh << 2) & 0x00100000u;
            vi1 |= (vh << 9) & 0x10000000u;
            fr0.template select<16, 1>(16 * (j + 4)) = vi1;
        }
    } else if constexpr (F == T_Q2K) {
        // Q2_K: q in {0..3} and 4-bit scale in {0..15}, so q * sc <= 45 <= 127 fits cleanly in int8_t
        // with zero cross-byte carry -> single s8 DPAS per 32 values!
        const uint32_t P = (uint32_t) sb * 84u;
        simd<uint32_t, 16> scw = w0;
        if (ib >= 6) scw = w3;
        else if (ib >= 4) scw = w2;
        else if (ib >= 2) scw = w1;
        const simd<uint32_t, 16> sc16 = (scw >> (16 * (ib & 1))) & 0xffffu;
        const simd<uint32_t, 16> sc0_q = sc16 & 0xfu;
        const simd<uint32_t, 16> sc0_m = (sc16 >> 4) & 0xfu;
        const simd<uint32_t, 16> sc1_q = (sc16 >> 8) & 0xfu;
        const simd<uint32_t, 16> sc1_m = (sc16 >> 12) & 0xfu;
        sw0 = d;
        mw0 = dmin * simd<float, 16>(simd<int, 16>(sc0_m));
        mw1 = dmin * simd<float, 16>(simd<int, 16>(sc1_m));
        if ((ib & 3) == 0) {
            qs_pair = ld256a(We, ro + (P + 16u + 32u * (uint32_t) (ib >> 2)));
        }
        const uint32_t qsh = (uint32_t) ((ib & 3) * 2);
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            const simd<uint32_t, 16> q2 = (qs_pair.template select<16, 1>(16 * r) >> qsh) & 0x03030303u;
            fr0.template select<16, 1>(16 * r) = q2 * (r < 4 ? sc0_q : sc1_q);
        }
    } else if constexpr (F == T_Q3K) {
        const uint32_t P = (uint32_t) sb * 110u;
        simd<uint32_t, 16> w_lo = w0;
        if ((ib & 2) != 0) w_lo = w1;
        const uint32_t bsh = (uint32_t) (16 * (ib & 1));
        const uint32_t nsh = (uint32_t) (ib & 4);
        const uint32_t hsh = (uint32_t) (ib & 6);
        const simd<uint32_t, 16> lo0 = (w_lo >> (bsh + nsh)) & 0xfu;
        const simd<uint32_t, 16> lo1 = (w_lo >> (bsh + 8u + nsh)) & 0xfu;
        const simd<uint32_t, 16> hi0 = (w2 >> (bsh + hsh)) & 0x3u;
        const simd<uint32_t, 16> hi1 = (w2 >> (bsh + 8u + hsh)) & 0x3u;
        sw0 = d * simd<float, 16>(simd<int, 16>(lo0 | (hi0 << 4)) - 32);
        sw1 = d * simd<float, 16>(simd<int, 16>(lo1 | (hi1 << 4)) - 32);
        // Cache 32-byte qs half every 4 ibs via ld256_u2 (2 LSC gathers instead of 16x ld32 = 32 gathers/ib).
        if ((ib & 3) == 0) {
            qs_pair = ld256_u2(We, ro + (P + 32u + 32u * (uint32_t) (ib >> 2)));
        }
        const uint32_t qsh = (uint32_t) ((ib & 3) * 2);
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            const simd<uint32_t, 16> ql = (qs_pair.template select<16, 1>(16 * r) >> qsh) & 0x03030303u;
            const simd<uint32_t, 16> hm = (qh_sb.template select<16, 1>(16 * r) >> ib) & 0x01010101u;
            const simd<uint32_t, 16> s8 = ql | ((hm ^ 0x01010101u) * 0xfcu);
            if (r < 4) fr0.template select<16, 1>(16 * r) = s8;
            else       fr1.template select<16, 1>(16 * r) = s8;
        }
        fr0.template select<64, 1>(64) = 0u;
        fr1.template select<64, 1>(0) = 0u;
    } else if constexpr (F == T_Q4K || F == T_Q5K) {
        const uint32_t P = (uint32_t) sb * blk_bytes<F>();
        simd<uint32_t, 16> sc = 0, mn = 0;
        k4_sc_min(ib, w0, w1, w2, sc, mn);
        sw0 = d * simd<float, 16>(simd<int, 16>(sc));
        mw0 = dmin * simd<float, 16>(simd<int, 16>(mn));
        if ((ib & 1) == 0) {
            const uint32_t qoff = (F == T_Q5K ? 48u : 16u) + 32u * (uint32_t) (ib >> 1);
            qs_pair = ld256a(We, ro + (P + qoff));
        }
        const uint32_t qsh = (uint32_t) ((ib & 1) * 4);
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            simd<uint32_t, 16> qw = (qs_pair.template select<16, 1>(16 * r) >> qsh) & 0x0f0f0f0fu;
            if constexpr (F == T_Q5K) {
                simd<uint32_t, 16> qhw = qh_sb.template select<16, 1>(16 * r);
                qw |= ((qhw >> ib) & 0x01010101u) << 4;
            }
            fr0.template select<16, 1>(16 * r) = qw;
        }
    } else if constexpr (F == T_Q6K) {
        const uint32_t P = (uint32_t) sb * 210u;
        const simd<uint32_t, 16> sc16 = ld16(We, ro + (P + 192u + 2u * (uint32_t) ib));
        const simd<int, 16> sc0_i = (simd<int, 16>(sc16 & 0xffu) ^ 0x80) - 0x80;
        const simd<int, 16> sc1_i = (simd<int, 16>((sc16 >> 8) & 0xffu) ^ 0x80) - 0x80;
        sw0 = d * simd<float, 16>(sc0_i);
        sw1 = d * simd<float, 16>(sc1_i);
        const int ip = ib >> 2, q32 = ib & 3;
        if (q32 == 0) {
            const uint32_t qhoff = P + 128u + (uint32_t) (32 * ip);
#pragma unroll
            for (int r = 0; r < 8; ++r)
                qh_sb.template select<16, 1>(16 * r) = ld32(We, ro + (qhoff + 4u * (uint32_t) r));
        }
        const uint32_t qloff = P + (uint32_t) (64 * ip + (q32 & 1) * 32);
        const uint32_t qlsh = (uint32_t) ((q32 & 2) << 1);
        const uint32_t qhsh = (uint32_t) (2 * q32);
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            simd<uint32_t, 16> qlw = ld32(We, ro + (qloff + 4u * (uint32_t) r));
            simd<uint32_t, 16> qhw = qh_sb.template select<16, 1>(16 * r);
            simd<uint32_t, 16> u6 = ((qlw >> qlsh) & 0x0f0f0f0fu) | (((qhw >> qhsh) & 0x03030303u) << 4);
            simd<uint32_t, 16> s8 = q6_sub32_esimd(u6);
            if (r < 4) fr0.template select<16, 1>(16 * r) = s8;
            else       fr1.template select<16, 1>(16 * r) = s8;
        }
        fr0.template select<64, 1>(64) = 0u;
        fr1.template select<64, 1>(0) = 0u;
    }
}

// ---- the low-bit IQ formats of the STRATA_SYCL_IQ2_XXS_I8 switch: one 256-value superblock's shared fields, then 32 values.
// Every two-dword read is clamped to `lim`, the last dword of the matrix.  IQ2_XS / IQ2_S have a scale per 16 values: fr0 holds
// the first half (dwords 0..3), fr1 the second (dwords 4..7), the rest zero, for two DPAS.
template <int F> constexpr bool is_iq_low() { return F == T_IQ2XXS || F == T_IQ2XS || F == T_IQ2S || F == T_IQ3XXS; }
template <int F>
SYCL_ESIMD_FUNCTION inline void load_iq_sb(const uint8_t* We, simd<uint32_t, 16> ro, uint32_t lim, int sb, simd<float, 16>& d,
                                           simd<uint32_t, 16>& w0, simd<uint32_t, 16>& w1, simd<uint32_t, 16>& w2,
                                           simd<uint32_t, 16>& w3) {
    const uint32_t P = (uint32_t) sb * blk_bytes<F>();
    d = half_of(ld16(We, ro + P));
    if constexpr (F == T_IQ2XS) {
        w0 = ld32c(We, ro + (P + 66), lim);    // scales 0..3
        w1 = ld32c(We, ro + (P + 70), lim);    // scales 4..7
    } else if constexpr (F == T_IQ2S) {
        w0 = ld32c(We, ro + (P + 74), lim);    // scales 0..3
        w1 = ld32c(We, ro + (P + 78), lim);    // scales 4..7
        w2 = ld32c(We, ro + (P + 66), lim);    // qh 0..3
        w3 = ld32c(We, ro + (P + 70), lim);    // qh 4..7
    }
}
template <int F>
SYCL_ESIMD_FUNCTION inline void decode_iq_ib(const uint8_t* We, simd<uint32_t, 16> ro, uint32_t lim, int sb, int ib, const uint32_t* T,
                                             simd<float, 16> d, simd<uint32_t, 16> w0, simd<uint32_t, 16> w1, simd<uint32_t, 16> w2,
                                             simd<uint32_t, 16> w3, simd<uint32_t, 128>& fr0, simd<uint32_t, 128>& fr1,
                                             simd<float, 16>& sw0, simd<float, 16>& sw1) {
    const uint32_t P = (uint32_t) sb * blk_bytes<F>();
    if constexpr (F == T_IQ3XXS) {
        simd<uint32_t, 16> q0 = ld32c(We, ro + (P + 2 + 8 * ib), lim);
        simd<uint32_t, 16> q1 = ld32c(We, ro + (P + 6 + 8 * ib), lim);
        simd<uint32_t, 16> aux = ld32c(We, ro + (P + 66 + 4 * ib), lim);
        sw0 = d * simd<float, 16>(simd<int, 16>((aux >> 28) * 2u + 1u)) * 0.25f;
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            simd<uint32_t, 16> sbyte = gather<uint32_t, 16>(T + O_KSIGNS, ((aux >> (7 * (r >> 1))) & 127u) << 2);
            simd<uint32_t, 16> idx = ((r < 4 ? q0 : q1) >> (8 * (r & 3))) & 0xffu;
            fr0.template select<16, 1>(16 * r) = apply_signs(gather<uint32_t, 16>(T + O_IQ3XXS, idx << 2), (sbyte >> (4 * (r & 1))) & 0xfu);
        }
    } else if constexpr (F == T_IQ2XXS) {
        simd<uint32_t, 16> ids = ld32c(We, ro + (P + 2 + 8 * ib), lim);
        simd<uint32_t, 16> aux = ld32c(We, ro + (P + 6 + 8 * ib), lim);
        sw0 = d * simd<float, 16>(simd<int, 16>((aux >> 28) * 2u + 1u)) * 0.125f;
#pragma unroll
        for (int il = 0; il < 4; ++il) {
            simd<uint32_t, 16> idx = (ids >> (8 * il)) & 0xffu;
            simd<uint32_t, 16> sg = gather<uint32_t, 16>(T + O_KSIGNS, ((aux >> (7 * il)) & 127u) << 2);
            fr0.template select<16, 1>(16 * (2 * il)) = apply_signs(gather<uint32_t, 16>(T + O_IQ2XXS, idx << 3), sg & 0xfu);
            fr0.template select<16, 1>(16 * (2 * il + 1)) = apply_signs(gather<uint32_t, 16>(T + O_IQ2XXS, (idx << 3) + 4u), sg >> 4);
        }
    } else {   // IQ2_XS / IQ2_S
        constexpr int GRID = F == T_IQ2XS ? O_IQ2XS : O_IQ2S;
        simd<uint32_t, 16> scb = ((ib < 4 ? w0 : w1) >> (8 * (ib & 3))) & 0xffu;
        sw0 = d * simd<float, 16>(simd<int, 16>((scb & 0xfu) * 2u + 1u)) * 0.125f;
        sw1 = d * simd<float, 16>(simd<int, 16>((scb >> 4) * 2u + 1u)) * 0.125f;
        simd<uint32_t, 16> a = 0u, b = 0u, qhb = 0u;
        if constexpr (F == T_IQ2XS) {          // four 16-bit fields: a 9-bit grid ID, a 7-bit sign ID
            a = ld32c(We, ro + (P + 2 + 8 * ib), lim);
            b = ld32c(We, ro + (P + 6 + 8 * ib), lim);
        } else {                               // four grid ID bytes, their high bits in qh, four sign bytes
            a = ld32c(We, ro + (P + 2 + 4 * ib), lim);
            b = ld32c(We, ro + (P + 34 + 4 * ib), lim);
            qhb = ((ib < 4 ? w2 : w3) >> (8 * (ib & 3))) & 0xffu;
        }
#pragma unroll
        for (int il = 0; il < 4; ++il) {
            simd<uint32_t, 16> idx = 0u, sg = 0u;
            if constexpr (F == T_IQ2XS) {
                simd<uint32_t, 16> f = ((il < 2 ? a : b) >> (16 * (il & 1))) & 0xffffu;
                idx = f & 511u;
                sg = gather<uint32_t, 16>(T + O_KSIGNS, (f >> 9) << 2);
            } else {
                idx = ((a >> (8 * il)) & 0xffu) | ((qhb << (8 - 2 * il)) & 0x300u);
                sg = (b >> (8 * il)) & 0xffu;
            }
            simd<uint32_t, 16> vl = apply_signs(gather<uint32_t, 16>(T + GRID, idx << 3), sg & 0xfu);
            simd<uint32_t, 16> vh = apply_signs(gather<uint32_t, 16>(T + GRID, (idx << 3) + 4u), sg >> 4);
            if (il < 2) {
                fr0.template select<16, 1>(16 * (2 * il)) = vl;
                fr0.template select<16, 1>(16 * (2 * il + 1)) = vh;
            } else {
                fr1.template select<16, 1>(16 * (2 * il)) = vl;
                fr1.template select<16, 1>(16 * (2 * il + 1)) = vh;
            }
        }
        fr0.template select<64, 1>(64) = 0u;
        fr1.template select<64, 1>(0) = 0u;
    }
}

struct GArgs {
    const uint8_t* blob[kMaxGroup];
    uint32_t sec_off;                 // gate/up: byte offset of the up rows; down: byte offset of the down rows
    int n;
    int row0[kMaxGroup + 1];
    int tile0[kMaxGroup + 1];
    int rb0[kMaxGroup + 1];           // first row block of expert i
    const int8_t* Xq;
    const float* dx;
    float* Y;
    const uint32_t* tab;
    int ntiles;                       // output tiles of 16
    int nkb;                          // K / 32
    int rowb;                         // bytes per weight row
    int ldy;
    uint32_t lim;                     // byte offset of the last dword of the matrix the clamped reads (ld32c) stay inside
    int dbg;                          // bring-up switches (STRATA_I8_DBG): 1 skip the decode, 2 skip the activation loads, 4 skip the stores, 8 skip the K loop
    // Optional GPU-grouped all-expert descriptors (null in legacy 16-expert host-grouped calls)
    const uint8_t* const* dev_weights;
    const int32_t* dev_offsets;
    const int32_t* dev_tile0;
    const int32_t* dev_rb0;
    const int32_t* dev_rb_exp;
    const int32_t* dev_nrb;
};

// The Qwen4 device plan already contains the pointers and row starts. Passing
// the 16-expert host arrays as well costs registers in the 64-row kernels.
template <int F, bool Gate> struct Qwen4Args {
    static_assert(F == T_IQ4XS || F == T_Q4K || F == T_Q2_0);
    const int8_t* Xq;
    const float* dx;
    float* Y;
    const uint32_t* tab;
    uint32_t sec_off, lim;
    const uint8_t* const* dev_weights;
    const int32_t *dev_offsets, *dev_tile0, *dev_rb0, *dev_rb_exp, *dev_nrb;
    static constexpr int dbg = 0;
    static constexpr int nkb = Gate ? 64 : 16;
    static constexpr int ntiles = Gate ? 64 : 128;
    static constexpr int rowb = ((Gate ? 2048 : 512) / block_vals_of(F)) * blk_bytes<F>();
    static constexpr int ldy = Gate ? 1024 : 2048;

    explicit Qwen4Args(const GArgs& a)
        : Xq(a.Xq), dx(a.dx), Y(a.Y), tab(a.tab), sec_off(a.sec_off), lim(a.lim),
          dev_weights(a.dev_weights), dev_offsets(a.dev_offsets), dev_tile0(a.dev_tile0),
          dev_rb0(a.dev_rb0), dev_rb_exp(a.dev_rb_exp), dev_nrb(a.dev_nrb) {}
};

// The expert a work item belongs to, with constant-index reads of the kernel argument arrays.
struct Pick { int e, row0, cnt, tile0, rb0; const uint8_t* blob; };
template <typename Args>
ESIMD_INLINE Pick pick_device_expert(const Args& a, int rbg) {
    if (rbg >= a.dev_nrb[0]) return Pick{0, 0, 0, 0, 0, nullptr};
    const int e = a.dev_rb_exp[rbg];
    const int start = a.dev_offsets[e];
    return Pick{e, start, a.dev_offsets[e + 1] - start, a.dev_tile0[e], a.dev_rb0[e], a.dev_weights[e]};
}
template <int F, bool Gate>
ESIMD_INLINE Pick pick_expert(const Qwen4Args<F, Gate>& a, int rbg) {
    return pick_device_expert(a, rbg);
}
SYCL_ESIMD_FUNCTION inline Pick pick_expert(const GArgs& a, int rbg) {
    if (a.dev_rb_exp != nullptr) return pick_device_expert(a, rbg);
    Pick p{0, a.row0[0], a.row0[1] - a.row0[0], a.tile0[0], a.rb0[0], a.blob[0]};
#pragma unroll
    for (int i = 1; i < kMaxGroup; ++i)
        if (i < a.n && rbg >= a.rb0[i]) p = Pick{i, a.row0[i], a.row0[i + 1] - a.row0[i], a.tile0[i], a.rb0[i], a.blob[i]};
    return p;
}

int fill_args_mt(GArgs& a, const Layout& lo, int MT) {
    int rb = 0;
    for (int i = 0; i < lo.n; ++i) {
        a.row0[i] = lo.row0[i];
        a.tile0[i] = lo.tile0[i];
        a.rb0[i] = rb;
        const int ntl = (lo.cnt[i] + 7) / 8;
        rb += (ntl + MT - 1) / MT;
    }
    a.row0[lo.n] = lo.row0[lo.n];
    a.tile0[lo.n] = lo.tile0[lo.n];
    a.rb0[lo.n] = rb;
    a.n = lo.n;
    return rb;
}

template <int F, int MT, int G> struct TagGu;
template <int F, int MT, int G> struct TagDn;

// ------------------------------------------------------------------------------------------------ gate/up
template <int F, int MT, int G>
void launch_gu(sycl::queue& q, const GArgs a, int nrowblocks) {
    // On B70, both G31 AOT and JIT can misread fields spanning two dwords.
    // Capture GArgs::lim separately so the second read cannot use GArgs::rowb.
    const uint32_t last_dword = a.lim;
    auto props = sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<G>};
    constexpr bool IS_KQ = (F == T_Q2K || F == T_Q3K || F == T_Q4K || F == T_Q5K || F == T_Q6K || F == T_Q8_0 || F == T_Q5_1);
    constexpr int NS = (F == T_IQ2S || F == T_IQ2XS || F == T_Q6K || F == T_Q3K) ? 2 : 1;
    constexpr bool HAS_MIN = (F == T_Q4K || F == T_Q5K || F == T_Q5_1);
    constexpr bool HAS_MIN2 = (F == T_Q2K);
    strata::kprof::kp(&q, __FILE__, __func__, __LINE__)->submit([&](sycl::handler& h) {
        h.parallel_for<TagGu<F, MT, G>>(sycl::range<2>((size_t) nrowblocks, (size_t) a.ntiles), props, [=](sycl::id<2> id) SYCL_ESIMD_KERNEL {
            const int rbg = (int) id[0], nt = (int) id[1];
            const Pick pk = pick_expert(a, rbg);
            const int cnt = pk.cnt;
            if (cnt <= 0) return;
            const int ntl = (cnt + 7) >> 3;
            const int tl0 = (rbg - pk.rb0) * MT;
            const int nvalid = (ntl - tl0) < MT ? (ntl - tl0) : MT;
            const int tbase = pk.tile0 + tl0;
            const uint8_t* We = pk.blob;
            const uint32_t* T = a.tab;
            (void) T;
            simd<uint32_t, 16> lane(0, 1);
            simd<uint32_t, 16> ro = (lane & 1u) * a.sec_off + ((lane >> 1) + (uint32_t) (8 * nt)) * (uint32_t) a.rowb;
            simd<float, 128 * MT> acc = 0.f;
            const int* Xi = reinterpret_cast<const int*>(a.Xq);
            for (int sb = 0; sb < ((a.dbg & 8) ? 0 : (a.nkb >> 3)); ++sb) {
                const uint32_t P = (uint32_t) sb * blk_bytes<F>();
                simd<float, 16> d = 0.f, dmin = 0.f;
                simd<uint32_t, 16> w0 = 0, w1 = 0, w2 = 0, w3 = 0;   // sb-level fields
                simd<uint32_t, 128> qh_sb = 0, qs_pair = 0;
                if constexpr (IS_KQ) {
                    load_kq_sb<F>(We, ro, last_dword, sb, d, dmin, w0, w1, w2, w3, qh_sb);
                } else if constexpr (F == T_IQ2XS) {
                    load_iq_sb<F>(We, ro, last_dword, sb, d, w0, w1, w2, w3);
                } else if constexpr (F != T_Q2_0) {
                    d = half_of(ld16(We, ro + P));
                    if constexpr (F == T_IQ3S) {
                        w0 = ld32(We, ro + (P + 106));   // scales
                        w1 = ld32(We, ro + (P + 66));    // qh 0..3
                        w2 = ld32(We, ro + (P + 70));    // qh 4..7
                    } else if constexpr (F == T_IQ2S) {
                        w0 = ld32(We, ro + (P + 74));    // scales 0..3
                        w1 = ld32(We, ro + (P + 78));    // scales 4..7
                        w2 = ld32(We, ro + (P + 66));    // qh 0..3
                        w3 = ld32(We, ro + (P + 70));    // qh 4..7
                    } else if constexpr (F == T_IQ4XS) {
                        w0 = ld16(We, ro + (P + 2));     // scales_h
                        w1 = ld32(We, ro + (P + 4));     // scales_l
                    }
                }
#pragma unroll 1
                for (int ib = 0; ib < 8; ++ib) {
                    const int kb = sb * 8 + ib;
                    simd<uint32_t, 128> fr0 = 0x01010101u, fr1 = 0u;
                    simd<float, 16> sw0 = 1.f, sw1 = 1.f, mw0 = 0.f, mw1 = 0.f;
                    if (!(a.dbg & 1)) {
                        if constexpr (IS_KQ) {
                            uint32_t limit = a.lim;
                            if constexpr (F == T_Q8_0 || F == T_Q3K) limit = last_dword;  // 34-byte / 110-byte blocks
                            decode_kq_ib<F>(We, ro, limit, sb, ib, d, dmin, w0, w1, w2, w3, qh_sb, qs_pair, fr0, fr1, sw0, sw1, mw0, mw1);
                        } else if constexpr (F == T_IQ2XS) {
                            decode_iq_ib<F>(We, ro, last_dword, sb, ib, T, d, w0, w1, w2, w3, fr0, fr1, sw0, sw1);
                        } else if constexpr (F == T_Q2_0) {
                            const uint32_t P2 = (uint32_t) (kb >> 1) * 18u;
                            const int hb = kb & 1;
                            sw0 = half_of(ld16(We, ro + P2));
                            simd<uint32_t, 16> q0 = ld32c(We, ro + (P2 + 2u + 8u * hb), last_dword);
                            simd<uint32_t, 16> q1 = ld32c(We, ro + (P2 + 6u + 8u * hb), last_dword);
#pragma unroll
                            for (int r = 0; r < 8; ++r) {
                                simd<uint32_t, 16> qb = ((r < 4 ? q0 : q1) >> (8 * (r & 3))) & 0xffu;
                                fr0.template select<16, 1>(16 * r) = gather<uint32_t, 16>(T + O_Q2, qb << 2);
                            }
                        } else if constexpr (F == T_IQ4XS) {
                            simd<uint32_t, 16> ls = ((w1 >> (4 * ib)) & 0xfu) | (((w0 >> (2 * ib)) & 3u) << 4);
                            sw0 = d * simd<float, 16>(simd<int, 16>(ls) - 32);
#pragma unroll
                            for (int j = 0; j < 4; ++j) {
                                simd<uint32_t, 16> qd = ld32(We, ro + (P + 8 + 16 * ib + 4 * j));
                                simd<uint32_t, 16> t0 = gather<uint32_t, 16>(T + O_IQ4, (qd & 0xffu) << 2);
                                simd<uint32_t, 16> t1 = gather<uint32_t, 16>(T + O_IQ4, ((qd >> 8) & 0xffu) << 2);
                                simd<uint32_t, 16> t2 = gather<uint32_t, 16>(T + O_IQ4, ((qd >> 16) & 0xffu) << 2);
                                simd<uint32_t, 16> t3 = gather<uint32_t, 16>(T + O_IQ4, (qd >> 24) << 2);
                                fr0.template select<16, 1>(16 * j) = (t0 & 0xffu) | ((t1 & 0xffu) << 8) | ((t2 & 0xffu) << 16) | (t3 << 24);
                                fr0.template select<16, 1>(16 * (j + 4)) =
                                    ((t0 >> 8) & 0xffu) | (t1 & 0xff00u) | ((t2 & 0xff00u) << 8) | ((t3 & 0xff00u) << 16);
                            }
                        } else if constexpr (F == T_IQ3S) {
                            simd<uint32_t, 16> q0 = ld32(We, ro + (P + 2 + 8 * ib));
                            simd<uint32_t, 16> q1 = ld32(We, ro + (P + 6 + 8 * ib));
                            simd<uint32_t, 16> sg = ld32(We, ro + (P + 74 + 4 * ib));
                            simd<uint32_t, 16> qhv = (((ib < 4) ? w1 : w2) >> (8 * (ib & 3))) & 0xffu;
                            simd<uint32_t, 16> scn = ((w0 >> (8 * (ib >> 1))) >> (4 * (ib & 1))) & 0xfu;
                            sw0 = d * simd<float, 16>(simd<int, 16>(scn * 2u + 1u));
#pragma unroll
                            for (int r = 0; r < 8; ++r) {
                                simd<uint32_t, 16> qsw = r < 4 ? q0 : q1;
                                simd<uint32_t, 16> idx = ((qsw >> (8 * (r & 3))) & 0xffu) | (((qhv >> r) & 1u) << 8);
                                simd<uint32_t, 16> g = gather<uint32_t, 16>(T + O_IQ3S, idx << 2);
                                simd<uint32_t, 16> nib = ((sg >> (8 * (r >> 1))) >> (4 * (r & 1))) & 0xfu;
                                fr0.template select<16, 1>(16 * r) = apply_signs(g, nib);
                            }
                        } else if constexpr (F == T_IQ3XXS) {
                            simd<uint32_t, 16> q0 = ld32(We, ro + (P + 2 + 8 * ib));
                            simd<uint32_t, 16> q1 = ld32(We, ro + (P + 6 + 8 * ib));
                            simd<uint32_t, 16> aux = ld32(We, ro + (P + 66 + 4 * ib));
                            sw0 = d * simd<float, 16>(simd<int, 16>((aux >> 28) * 2u + 1u)) * 0.25f;
#pragma unroll
                            for (int il = 0; il < 4; ++il) {
                                simd<uint32_t, 16> sbyte = gather<uint32_t, 16>(T + O_KSIGNS, ((aux >> (7 * il)) & 127u) << 2);
#pragma unroll
                                for (int hh = 0; hh < 2; ++hh) {
                                    const int r = 2 * il + hh;
                                    simd<uint32_t, 16> qsw = r < 4 ? q0 : q1;
                                    simd<uint32_t, 16> idx = (qsw >> (8 * (r & 3))) & 0xffu;
                                    simd<uint32_t, 16> g = gather<uint32_t, 16>(T + O_IQ3XXS, idx << 2);
                                    fr0.template select<16, 1>(16 * r) = apply_signs(g, (sbyte >> (4 * hh)) & 0xfu);
                                }
                            }
                        } else if constexpr (F == T_IQ2XXS) {
                            // Each 32-value group has four eight-value grid IDs,
                            // four seven-bit sign IDs and one four-bit scale.
                            // Clamp the redundant high dword load at the last
                            // up-matrix field; no padding beyond gate/up is needed.
                            simd<uint32_t, 16> ids = ld32c(We, ro + (P + 2 + 8 * ib), last_dword);
                            simd<uint32_t, 16> aux = ld32c(We, ro + (P + 6 + 8 * ib), last_dword);
                            sw0 = d * simd<float, 16>(simd<int, 16>((aux >> 28) * 2u + 1u)) * 0.125f;
#pragma unroll
                            for (int il = 0; il < 4; ++il) {
                                simd<uint32_t, 16> idx = (ids >> (8 * il)) & 0xffu;
                                simd<uint32_t, 16> sg = gather<uint32_t, 16>(T + O_KSIGNS, ((aux >> (7 * il)) & 127u) << 2);
                                simd<uint32_t, 16> gl = gather<uint32_t, 16>(T + O_IQ2XXS, idx << 3);
                                simd<uint32_t, 16> gh = gather<uint32_t, 16>(T + O_IQ2XXS, (idx << 3) + 4u);
                                fr0.template select<16, 1>(16 * (2 * il)) = apply_signs(gl, sg & 0xfu);
                                fr0.template select<16, 1>(16 * (2 * il + 1)) = apply_signs(gh, sg >> 4);
                            }
                        } else if constexpr (F == T_IQ2S) {
                            simd<uint32_t, 16> idw = ld32(We, ro + (P + 2 + 4 * ib));
                            simd<uint32_t, 16> sgw = ld32(We, ro + (P + 34 + 4 * ib));
                            simd<uint32_t, 16> qhb = (((ib < 4) ? w2 : w3) >> (8 * (ib & 3))) & 0xffu;
                            simd<uint32_t, 16> scb = (((ib < 4) ? w0 : w1) >> (8 * (ib & 3))) & 0xffu;
                            sw0 = d * simd<float, 16>(simd<int, 16>((scb & 0xfu) * 2u + 1u)) * 0.125f;
                            sw1 = d * simd<float, 16>(simd<int, 16>((scb >> 4) * 2u + 1u)) * 0.125f;
#pragma unroll
                            for (int il = 0; il < 4; ++il) {
                                simd<uint32_t, 16> idx = ((idw >> (8 * il)) & 0xffu) | ((qhb << (8 - 2 * il)) & 0x300u);
                                simd<uint32_t, 16> gl = gather<uint32_t, 16>(T + O_IQ2S, (idx << 3));
                                simd<uint32_t, 16> gh = gather<uint32_t, 16>(T + O_IQ2S, (idx << 3) + 4u);
                                simd<uint32_t, 16> sbyte = (sgw >> (8 * il)) & 0xffu;
                                simd<uint32_t, 16> vl = apply_signs(gl, sbyte & 0xfu);
                                simd<uint32_t, 16> vh = apply_signs(gh, sbyte >> 4);
                                if (il < 2) {
                                    fr0.template select<16, 1>(16 * (2 * il)) = vl;
                                    fr0.template select<16, 1>(16 * (2 * il + 1)) = vh;
                                } else {
                                    fr1.template select<16, 1>(16 * (2 * il)) = vl;
                                    fr1.template select<16, 1>(16 * (2 * il + 1)) = vh;
                                }
                            }
                            // fr0 holds values 0..15 (dwords 0..3, the rest zero), fr1 values 16..31 (dwords 4..7)
                            fr0.template select<64, 1>(64) = 0u;
                            fr1.template select<64, 1>(0) = 0u;
                        }
                    }
#pragma unroll
                    for (int i = 0; i < MT; ++i) {
                        if (i < nvalid) {
                            simd<int, 64> av = 0x01010101;
                            simd<float, 8> dxv = 1.f;
                            if (!(a.dbg & 2)) {
                                av = block_load<int, 64>(Xi + ((size_t) (tbase + i) * a.nkb + kb) * 64);
                                dxv = block_load<float, 8>(a.dx + ((size_t) (tbase + i) * a.nkb + kb) * 8);
                            }
                            simd<float, 128> tf = dpas_s8_f32(fr0, av);
                            if constexpr (HAS_MIN) {
                                simd<float, 128> ts = dpas_s8_f32(simd<uint32_t, 128>(0x01010101u), av);
#pragma unroll
                                for (int r = 0; r < 8; ++r) {
                                    const float dxr = dxv[r];
                                    acc.template select<16, 1>(128 * i + 16 * r) +=
                                        tf.template select<16, 1>(16 * r) * (sw0 * dxr) - ts.template select<16, 1>(16 * r) * (mw0 * dxr);
                                }
                            } else if constexpr (HAS_MIN2) {
                                simd<uint32_t, 128> bm = 0u;
#pragma unroll
                                for (int g = 0; g < 4; ++g) bm[16 * g + 0] = 0x01010101u;
#pragma unroll
                                for (int g = 4; g < 8; ++g) bm[16 * g + 8] = 0x01010101u;
                                simd<int, 128> tsi = dpas_s8(bm, av);
                                simd<float, 8> sq0v = tsi.template select<8, 16>(0);
                                simd<float, 8> sq1v = tsi.template select<8, 16>(8);
#pragma unroll
                                for (int r = 0; r < 8; ++r) {
                                    const float dxr = dxv[r], sq0r = sq0v[r], sq1r = sq1v[r];
                                    acc.template select<16, 1>(128 * i + 16 * r) +=
                                        tf.template select<16, 1>(16 * r) * (sw0 * dxr) - (mw0 * sq0r + mw1 * sq1r) * dxr;
                                }
                            } else {
#pragma unroll
                                for (int r = 0; r < 8; ++r) {
                                    const float dxr = dxv[r];
                                    acc.template select<16, 1>(128 * i + 16 * r) += tf.template select<16, 1>(16 * r) * (sw0 * dxr);
                                }
                            }
                            if constexpr (NS == 2) {
                                simd<float, 128> tg = dpas_s8_f32(fr1, av);
#pragma unroll
                                for (int r = 0; r < 8; ++r) {
                                    const float dxr = dxv[r];
                                    acc.template select<16, 1>(128 * i + 16 * r) += tg.template select<16, 1>(16 * r) * (sw1 * dxr);
                                }
                            }
                        }
                    }
                }
            }
#pragma unroll
            for (int i = 0; i < MT; ++i) {
                if (i < nvalid) {
#pragma unroll
                    for (int r = 0; r < 8; ++r) {
                        const int rl = (tl0 + i) * 8 + r;
                        if (rl < cnt && !(a.dbg & 4))
                            block_store<float, 16>(a.Y + ((size_t) (pk.row0 + rl)) * a.ldy + 16 * nt, acc.template select<16, 1>(128 * i + 16 * r));
                    }
                }
            }
        });
    });
}

// ------------------------------------------------------------------------------------------------ down
template <int F, int MT, int G>
void launch_dn(sycl::queue& q, const GArgs a, int nrowblocks) {
    // Keep the clamped gather bound separate from GArgs, as in launch_gu.
    const uint32_t last_dword = a.lim;
    auto props = sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<G>};
    constexpr bool IS_KQ = (F == T_Q2K || F == T_Q3K || F == T_Q4K || F == T_Q5K || F == T_Q6K || F == T_Q8_0 || F == T_Q5_1);
    constexpr int NS = (F == T_Q6K || F == T_Q3K || F == T_IQ2S || F == T_IQ2XS) ? 2 : 1;
    constexpr bool HAS_MIN = (F == T_Q4K || F == T_Q5K || F == T_Q5_1);
    constexpr bool HAS_MIN2 = (F == T_Q2K);
    strata::kprof::kp(&q, __FILE__, __func__, __LINE__)->submit([&](sycl::handler& h) {
        h.parallel_for<TagDn<F, MT, G>>(sycl::range<2>((size_t) nrowblocks, (size_t) a.ntiles), props, [=](sycl::id<2> id) SYCL_ESIMD_KERNEL {
            const int rbg = (int) id[0], nt = (int) id[1];
            const Pick pk = pick_expert(a, rbg);
            const int cnt = pk.cnt;
            if (cnt <= 0) return;
            const int ntl = (cnt + 7) >> 3;
            const int tl0 = (rbg - pk.rb0) * MT;
            const int nvalid = (ntl - tl0) < MT ? (ntl - tl0) : MT;
            const int tbase = pk.tile0 + tl0;
            const uint8_t* We = pk.blob;
            const uint32_t* T = a.tab;
            (void) T;
            simd<uint32_t, 16> lane(0, 1);
            simd<uint32_t, 16> ro = (lane + (uint32_t) (16 * nt)) * (uint32_t) a.rowb + a.sec_off;
            simd<float, 128 * MT> acc = 0.f;
            const int* Xi = reinterpret_cast<const int*>(a.Xq);
            simd<float, 16> d_sb = 0.f, dmin_sb = 0.f;
            simd<uint32_t, 16> w0_sb = 0, w1_sb = 0, w2_sb = 0, w3_sb = 0;
            simd<uint32_t, 128> qh_sb = 0, qs_pair = 0;
            for (int kb = 0; kb < ((a.dbg & 8) ? 0 : a.nkb); ++kb) {
                simd<float, 16> sw0 = 1.f, sw1 = 1.f, mw0 = 0.f, mw1 = 0.f;
                simd<uint32_t, 128> fr0 = 0x01010101u, fr1 = 0u;
                if (!(a.dbg & 1)) {
                    if constexpr (IS_KQ) {
                        const int sb = kb >> 3, ib = kb & 7;
                        if (ib == 0) load_kq_sb<F>(We, ro, last_dword, sb, d_sb, dmin_sb, w0_sb, w1_sb, w2_sb, w3_sb, qh_sb);
                        uint32_t limit = a.lim;
                        if constexpr (F == T_Q8_0 || F == T_Q3K) limit = last_dword;
                        decode_kq_ib<F>(We, ro, limit, sb, ib, d_sb, dmin_sb, w0_sb, w1_sb, w2_sb, w3_sb, qh_sb, qs_pair, fr0, fr1, sw0, sw1, mw0, mw1);
                    } else if constexpr (is_iq_low<F>()) {
                        const int sb = kb >> 3, ib = kb & 7;
                        if (ib == 0) load_iq_sb<F>(We, ro, last_dword, sb, d_sb, w0_sb, w1_sb, w2_sb, w3_sb);
                        decode_iq_ib<F>(We, ro, last_dword, sb, ib, T, d_sb, w0_sb, w1_sb, w2_sb, w3_sb, fr0, fr1, sw0, sw1);
                    } else if constexpr (F == T_IQ4XS) {
                        const int sb = kb >> 3, ib = kb & 7;
                        const uint32_t P = (uint32_t) sb * 136u;
                        if (ib == 0) {
                            d_sb = half_of(ld16(We, ro + P));
                            w0_sb = ld16(We, ro + (P + 2u));
                            w1_sb = ld32c(We, ro + (P + 4u), a.lim);
                        }
                        simd<uint32_t, 16> ls = ((w1_sb >> (4 * ib)) & 0xfu) | (((w0_sb >> (2 * ib)) & 3u) << 4);
                        sw0 = d_sb * simd<float, 16>(simd<int, 16>(ls) - 32);
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            simd<uint32_t, 16> qd = ld32c(We, ro + (P + 8u + 16u * (uint32_t) ib + 4u * (uint32_t) j), a.lim);
                            simd<uint32_t, 16> t0 = gather<uint32_t, 16>(T + O_IQ4, (qd & 0xffu) << 2);
                            simd<uint32_t, 16> t1 = gather<uint32_t, 16>(T + O_IQ4, ((qd >> 8) & 0xffu) << 2);
                            simd<uint32_t, 16> t2 = gather<uint32_t, 16>(T + O_IQ4, ((qd >> 16) & 0xffu) << 2);
                            simd<uint32_t, 16> t3 = gather<uint32_t, 16>(T + O_IQ4, (qd >> 24) << 2);
                            fr0.template select<16, 1>(16 * j) = (t0 & 0xffu) | ((t1 & 0xffu) << 8) | ((t2 & 0xffu) << 16) | (t3 << 24);
                            fr0.template select<16, 1>(16 * (j + 4)) =
                                ((t0 >> 8) & 0xffu) | (t1 & 0xff00u) | ((t2 & 0xff00u) << 8) | ((t3 & 0xff00u) << 16);
                        }
                    } else if constexpr (F == T_IQ4NL) {
                        const uint32_t P = (uint32_t) kb * 18;
                        sw0 = half_of(ld16(We, ro + P));
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            simd<uint32_t, 16> qd = ld32c(We, ro + (P + 2 + 4 * j), last_dword);
                            // four byte-pair lookups (lo value in byte 0, hi value in byte 1), repacked into the two dwords
                            simd<uint32_t, 16> t0 = gather<uint32_t, 16>(T + O_IQ4, (qd & 0xffu) << 2);
                            simd<uint32_t, 16> t1 = gather<uint32_t, 16>(T + O_IQ4, ((qd >> 8) & 0xffu) << 2);
                            simd<uint32_t, 16> t2 = gather<uint32_t, 16>(T + O_IQ4, ((qd >> 16) & 0xffu) << 2);
                            simd<uint32_t, 16> t3 = gather<uint32_t, 16>(T + O_IQ4, (qd >> 24) << 2);
                            fr0.template select<16, 1>(16 * j) = (t0 & 0xffu) | ((t1 & 0xffu) << 8) | ((t2 & 0xffu) << 16) | (t3 << 24);
                            fr0.template select<16, 1>(16 * (j + 4)) =
                                ((t0 >> 8) & 0xffu) | (t1 & 0xff00u) | ((t2 & 0xff00u) << 8) | ((t3 & 0xff00u) << 16);
                        }
                    } else {   // T_Q2_0: 64 values per block (2 + 16 bytes), two 32-blocks per block, one table lookup per byte
                        const uint32_t P = (uint32_t) (kb >> 1) * 18;
                        const int hb = kb & 1;
                        sw0 = half_of(ld16(We, ro + P));
                        simd<uint32_t, 16> q0 = ld32c(We, ro + (P + 2 + 8 * hb), last_dword);
                        simd<uint32_t, 16> q1 = ld32c(We, ro + (P + 6 + 8 * hb), last_dword);
#pragma unroll
                        for (int r = 0; r < 8; ++r) {
                            simd<uint32_t, 16> qb = ((r < 4 ? q0 : q1) >> (8 * (r & 3))) & 0xffu;
                            fr0.template select<16, 1>(16 * r) = gather<uint32_t, 16>(T + O_Q2, qb << 2);
                        }
                    }
                }
#pragma unroll
                for (int i = 0; i < MT; ++i) {
                    if (i < nvalid) {
                        simd<int, 64> av = 0x01010101;
                        simd<float, 8> dxv = 1.f;
                        if (!(a.dbg & 2)) {
                            av = block_load<int, 64>(Xi + ((size_t) (tbase + i) * a.nkb + kb) * 64);
                            dxv = block_load<float, 8>(a.dx + ((size_t) (tbase + i) * a.nkb + kb) * 8);
                        }
                        simd<float, 128> tf = dpas_s8_f32(fr0, av);
                        if constexpr (HAS_MIN) {
                            simd<float, 128> ts = dpas_s8_f32(simd<uint32_t, 128>(0x01010101u), av);
#pragma unroll
                            for (int r = 0; r < 8; ++r) {
                                const float dxr = dxv[r];
                                acc.template select<16, 1>(128 * i + 16 * r) +=
                                    tf.template select<16, 1>(16 * r) * (sw0 * dxr) - ts.template select<16, 1>(16 * r) * (mw0 * dxr);
                            }
                        } else if constexpr (HAS_MIN2) {
                            simd<uint32_t, 128> bm = 0u;
#pragma unroll
                            for (int g = 0; g < 4; ++g) bm[16 * g + 0] = 0x01010101u;
#pragma unroll
                            for (int g = 4; g < 8; ++g) bm[16 * g + 8] = 0x01010101u;
                            simd<int, 128> tsi = dpas_s8(bm, av);
                            simd<float, 8> sq0v = tsi.template select<8, 16>(0);
                            simd<float, 8> sq1v = tsi.template select<8, 16>(8);
#pragma unroll
                            for (int r = 0; r < 8; ++r) {
                                const float dxr = dxv[r], sq0r = sq0v[r], sq1r = sq1v[r];
                                acc.template select<16, 1>(128 * i + 16 * r) +=
                                    tf.template select<16, 1>(16 * r) * (sw0 * dxr) - (mw0 * sq0r + mw1 * sq1r) * dxr;
                            }
                        } else {
#pragma unroll
                            for (int r = 0; r < 8; ++r) {
                                const float dxr = dxv[r];
                                acc.template select<16, 1>(128 * i + 16 * r) += tf.template select<16, 1>(16 * r) * (sw0 * dxr);
                            }
                        }
                        if constexpr (NS == 2) {
                            simd<float, 128> tg = dpas_s8_f32(fr1, av);
#pragma unroll
                            for (int r = 0; r < 8; ++r) {
                                const float dxr = dxv[r];
                                acc.template select<16, 1>(128 * i + 16 * r) += tg.template select<16, 1>(16 * r) * (sw1 * dxr);
                            }
                        }
                    }
                }
            }
#pragma unroll
            for (int i = 0; i < MT; ++i) {
                if (i < nvalid) {
#pragma unroll
                    for (int r = 0; r < 8; ++r) {
                        const int rl = (tl0 + i) * 8 + r;
                        if (rl < cnt && !(a.dbg & 4))
                            block_store<float, 16>(a.Y + ((size_t) (pk.row0 + rl)) * a.ldy + 16 * nt, acc.template select<16, 1>(128 * i + 16 * r));
                    }
                }
            }
        });
    });
}

// ------------------------------------------------------------------------------------------------ work-group versions
// A work group is WGT = 8 threads side by side on 8 consecutive output tiles (128 outputs) of the same row block.  The
// activation tiles of the row block are read from global memory ONCE per group, in chunks of 4 steps of 32 (128 of K), into local
// memory (double buffered, one barrier per chunk) and every thread reads them from there, instead of every thread reading all of
// them from L2 (80 threads per expert re-read the same ~200 KB: the activation loads were 8 of 19 us of gate/up).  The codebook
// the decoders gather from is copied into local memory by the group once (its gathers then cost ~nothing).
constexpr int WGT = 8;
constexpr auto kAl16 = sycl::ext::oneapi::experimental::properties{sycl::ext::oneapi::experimental::alignment<16>};

// bytes of the tables a format gathers from (local memory), and the segments copied from the global table buffer
template <int F> constexpr int tab_bytes() {
    return F == T_IQ3S ? 2048 : F == T_IQ3XXS ? 1536 : F == T_IQ2S ? 8192
         : (F == T_IQ4NL || F == T_IQ4XS || F == T_Q2_0) ? 1024 : 0;   // IQ3XXS: grid 1024 + ksigns 512; K-quants / Q8_0 / Q5_1: pure ALU, 0 table bytes
}

template <int F, int MT>
struct WgLayout {
    static constexpr bool HAS_MIN = (F == T_Q4K || F == T_Q5K || F == T_Q5_1);
    static constexpr bool HAS_MIN2 = (F == T_Q2K);
    static constexpr int TB = tab_bytes<F>();
    static constexpr int ASZ = MT * 1024;   // activation tiles of one stage: MT tiles x 4 steps x 256 bytes
    static constexpr int DSZ = MT * 128;    // their scales: MT tiles x 4 steps x 32 bytes
    static constexpr int SSZ = HAS_MIN2 ? 2 * MT * 128 : (HAS_MIN ? MT * 128 : 0);   // quantized row sums sum(q_x) (two 16-value halves for Q2_K)
    static constexpr int STAGE = ASZ + DSZ + SSZ;
    static constexpr int TOTAL = TB + 2 * STAGE;
    static constexpr int SPLIT = 8 / MT;    // threads per tile in the staging load
    static constexpr int PART = 1024 / SPLIT;   // bytes of one tile's activations a thread stages
};

// Staging of one chunk's activation tiles: global -> registers (LOAD_CHUNK) -> local memory stage SS (STORE_CHUNK).  Macros, not
// lambdas: a lambda capturing the staging registers by reference put them in private memory.
#define LOAD_CHUNK(CC)                                                                                                         \
    if (s_tile < nvalid) {                                                                                                     \
        const int* src_ = Xi + ((size_t) (tbase + s_tile) * a.nkb + (CC) * 4) * 64 + s_part * (L::PART / 4);                  \
        _Pragma("unroll")                                                                                                      \
        for (int k = 0; k < L::PART / 256; ++k) stg.template select<64, 1>(64 * k) = block_load<int, 64>(src_ + 64 * k, kAl16); \
        if (s_part == 0) stg_dx = block_load<float, 32>(a.dx + ((size_t) (tbase + s_tile) * a.nkb + (CC) * 4) * 8, kAl16);    \
    }
#define STORE_CHUNK(SS)                                                                                                        \
    if (s_tile < nvalid) {                                                                                                     \
        const uint32_t base_ = L::TB + (SS) * L::STAGE;                                                                        \
        _Pragma("unroll")                                                                                                      \
        for (int k = 0; k < L::PART / 256; ++k) {                                                                              \
            slm_block_store<int, 64>(base_ + s_tile * 1024 + s_part * L::PART + 256 * k, stg.template select<64, 1>(64 * k), kAl16); \
            if constexpr (L::HAS_MIN) {                                                                                        \
                simd<int, 128> tsi_ = dpas_s8(simd<uint32_t, 128>(0x01010101u), stg.template select<64, 1>(64 * k));           \
                simd<float, 8> sq_ = tsi_.template select<8, 16>(0);                                                           \
                slm_block_store<float, 8>(base_ + L::ASZ + L::DSZ + s_tile * 128 + (s_part * (L::PART / 256) + k) * 32, sq_, kAl16); \
            } else if constexpr (L::HAS_MIN2) {                                                                                \
                simd<uint32_t, 128> bm_ = 0u;                                                                                  \
                _Pragma("unroll")                                                                                              \
                for (int g_ = 0; g_ < 4; ++g_) bm_[16 * g_ + 0] = 0x01010101u;                                                 \
                _Pragma("unroll")                                                                                              \
                for (int g_ = 4; g_ < 8; ++g_) bm_[16 * g_ + 8] = 0x01010101u;                                                 \
                simd<int, 128> tsi_ = dpas_s8(bm_, stg.template select<64, 1>(64 * k));                                        \
                simd<float, 8> sq0_ = tsi_.template select<8, 16>(0);                                                          \
                simd<float, 8> sq1_ = tsi_.template select<8, 16>(8);                                                          \
                const uint32_t moff_ = s_tile * 128 + (s_part * (L::PART / 256) + k) * 32;                                     \
                slm_block_store<float, 8>(base_ + L::ASZ + L::DSZ + moff_, sq0_, kAl16);                                       \
                slm_block_store<float, 8>(base_ + L::ASZ + 2 * L::DSZ + moff_, sq1_, kAl16);                                   \
            }                                                                                                                  \
        }                                                                                                                      \
        if (s_part == 0) slm_block_store<float, 32>(base_ + L::ASZ + s_tile * 128, stg_dx, kAl16);                             \
    }

template <int F, int MT, int G, bool Fused> struct TagGuW;
template <int F, int MT, int G, bool Qwen4> struct TagDnW;

// One quantization block contains 32 SwiGLU values. Keep rounding and the
// zero-block scale identical for the separate and fused paths.
SYCL_ESIMD_FUNCTION inline simd<uint32_t, 8> quantize_hidden(simd<float, 32> x, float& scale) {
    const float amax = hmax<float>(abs(x));
    scale = amax / 127.f;
    const float inv = amax > 0.f ? 127.f / amax : 0.f;
    simd<float, 32> y = x * inv;
    simd<float, 32> adj = 0.5f;
    adj.merge(simd<float, 32>(-0.5f), y < 0.f);
    simd<int, 32> qi = convert<int>(y + adj);
    simd<int8_t, 32> q8 = convert<int8_t>(qi);
    return q8.template bit_cast_view<uint32_t>();
}

template <int F, int MT, int G, bool Fused = false>
void launch_gu_wg(sycl::queue& q, const GArgs args, int nrowblocks, uint32_t* packed = nullptr, float* scale = nullptr) {
    const std::conditional_t<Fused, Qwen4Args<F, true>, GArgs> a(args);
    using L = WgLayout<F, MT>;
    auto props = sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<G>};
    constexpr bool IS_KQ = (F == T_Q2K || F == T_Q3K || F == T_Q4K || F == T_Q5K || F == T_Q6K || F == T_Q8_0 || F == T_Q5_1);
    constexpr int NS = (F == T_IQ2S || F == T_Q6K || F == T_Q3K) ? 2 : 1;
    constexpr bool HAS_MIN = (F == T_Q4K || F == T_Q5K || F == T_Q5_1);
    constexpr bool HAS_MIN2 = (F == T_Q2K);
    strata::kprof::kp(&q, __FILE__, __func__, __LINE__)->submit([&](sycl::handler& h) {
        h.parallel_for<TagGuW<F, MT, G, Fused>>(sycl::nd_range<2>(sycl::range<2>((size_t) nrowblocks, (size_t) a.ntiles), sycl::range<2>(1, WGT)), props,
                                         [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
            slm_init<L::TOTAL>();
            const int rbg = (int) it.get_group(0), lt = (int) it.get_local_id(1), nt = (int) it.get_global_id(1);
            const Pick pk = pick_expert(a, rbg);
            const int cnt = pk.cnt;
            if (cnt <= 0) return;
            const int ntl = (cnt + 7) >> 3;
            const int tl0 = (rbg - pk.rb0) * MT;
            const int nvalid = (ntl - tl0) < MT ? (ntl - tl0) : MT;
            const int tbase = pk.tile0 + tl0;
            const uint8_t* We = pk.blob;
            const uint32_t* T = a.tab;
            (void) T;
            const int* Xi = reinterpret_cast<const int*>(a.Xq);
            // the codebook into local memory: thread lt copies its eighth of each segment
            if constexpr (F == T_IQ3S) {
#pragma unroll
                for (int k = 0; k < tab_bytes<F>() / WGT / 64; ++k)
                    slm_block_store<uint32_t, 16>(lt * (tab_bytes<F>() / WGT) + 64 * k, block_load<uint32_t, 16>(T + O_IQ3S + (lt * (tab_bytes<F>() / WGT) + 64 * k) / 4, kAl16), kAl16);
            } else if constexpr (F == T_IQ4XS) {
#pragma unroll
                for (int k = 0; k < tab_bytes<F>() / WGT / 64; ++k)
                    slm_block_store<uint32_t, 16>(lt * (tab_bytes<F>() / WGT) + 64 * k, block_load<uint32_t, 16>(T + O_IQ4 + (lt * (tab_bytes<F>() / WGT) + 64 * k) / 4, kAl16), kAl16);
            } else if constexpr (F == T_IQ3XXS) {
#pragma unroll
                for (int k = 0; k < 1024 / WGT / 64; ++k)
                    slm_block_store<uint32_t, 16>(lt * (1024 / WGT) + 64 * k, block_load<uint32_t, 16>(T + O_IQ3XXS + (lt * (1024 / WGT) + 64 * k) / 4, kAl16), kAl16);
                slm_block_store<uint32_t, 16>(1024 + lt * (512 / WGT), block_load<uint32_t, 16>(T + O_KSIGNS + lt * (512 / WGT) / 4, kAl16), kAl16);
            } else if constexpr (F == T_IQ2S) {   // IQ2_S
#pragma unroll
                for (int k = 0; k < tab_bytes<F>() / WGT / 64; ++k)
                    slm_block_store<uint32_t, 16>(lt * (tab_bytes<F>() / WGT) + 64 * k, block_load<uint32_t, 16>(T + O_IQ2S + (lt * (tab_bytes<F>() / WGT) + 64 * k) / 4, kAl16), kAl16);
            } else if constexpr (F == T_Q2_0) {
#pragma unroll
                for (int k = 0; k < tab_bytes<F>() / WGT / 64; ++k)
                    slm_block_store<uint32_t, 16>(lt * (tab_bytes<F>() / WGT) + 64 * k, block_load<uint32_t, 16>(T + O_Q2 + (lt * (tab_bytes<F>() / WGT) + 64 * k) / 4, kAl16), kAl16);
            }
            // staging: this thread's piece of the chunk c (tile, part) into registers, then into stage s
            const int s_tile = lt / L::SPLIT, s_part = lt % L::SPLIT;
            simd<int, L::PART / 4> stg;
            simd<float, 32> stg_dx;
            simd<uint32_t, 16> lane(0, 1);
            simd<uint32_t, 16> ro = (lane & 1u) * a.sec_off + ((lane >> 1) + (uint32_t) (8 * nt)) * (uint32_t) a.rowb;
            simd<float, 128 * MT> acc = 0.f;
            const int nchunks = (a.dbg & 8) ? 0 : (a.nkb >> 2);
            if (nchunks > 0) { LOAD_CHUNK(0); STORE_CHUNK(0); }
            barrier();   // the codebook and chunk 0 are in local memory
            simd<float, 16> d = 0.f, dmin = 0.f;
            simd<uint32_t, 16> w0 = 0, w1 = 0, w2 = 0, w3 = 0;
            simd<uint32_t, 128> qh_sb = 0, qs_pair = 0;
            for (int c = 0; c < nchunks; ++c) {
                const int sb = c >> 1;
                const int stage_off = L::TB + (c & 1) * L::STAGE;
                if (c + 1 < nchunks) {
                    LOAD_CHUNK(c + 1);
                    // The preceding barrier released the other SLM stage. Store
                    // now to keep its 1 KiB staging vector out of the DPAS loop.
                    if constexpr (Fused) { STORE_CHUNK((c + 1) & 1); }
                }
                if ((c & 1) == 0) {   // new superblock: its scale and the fields shared by its 8 steps
                    if constexpr (IS_KQ) {
                        load_kq_sb<F>(We, ro, a.lim, sb, d, dmin, w0, w1, w2, w3, qh_sb);
                    } else if constexpr (F != T_Q2_0) {
                        const uint32_t P = (uint32_t) sb * blk_bytes<F>();
                        if constexpr (F == T_IQ4XS) {
                            simd<uint32_t, 32> hdr = ld64a(We, ro + P);
                            const simd<uint32_t, 16> h0 = hdr.template select<16, 1>(0);
                            d = half_of(h0 & 0xffffu);
                            w0 = h0 >> 16;
                            w1 = hdr.template select<16, 1>(16);
                        } else {
                            d = half_of(ld16(We, ro + P));
                            if constexpr (F == T_IQ3S) {
                                w0 = ld32(We, ro + (P + 106)); w1 = ld32(We, ro + (P + 66)); w2 = ld32(We, ro + (P + 70));
                            } else if constexpr (F == T_IQ2S) {
                                w0 = ld32(We, ro + (P + 74)); w1 = ld32(We, ro + (P + 78)); w2 = ld32(We, ro + (P + 66)); w3 = ld32(We, ro + (P + 70));
                            }
                        }
                    }
                }
                const uint32_t P = (uint32_t) sb * blk_bytes<F>();
                (void) P;
#pragma unroll 1
                for (int ib4 = 0; ib4 < 4; ++ib4) {
                    const int ib = ((c & 1) << 2) + ib4;
                    const int kb = c * 4 + ib4;
                    (void) kb;
                    simd<uint32_t, 128> fr0 = 0x01010101u, fr1 = 0u;
                    simd<float, 16> sw0 = 1.f, sw1 = 1.f, mw0 = 0.f, mw1 = 0.f;
                    if (!(a.dbg & 1)) {
                        if constexpr (IS_KQ) {
                            decode_kq_ib<F>(We, ro, a.lim, sb, ib, d, dmin, w0, w1, w2, w3, qh_sb, qs_pair, fr0, fr1, sw0, sw1, mw0, mw1);
                        } else if constexpr (F == T_Q2_0) {
                            const uint32_t P2 = (uint32_t) (kb >> 1) * 18u;
                            const int hb = kb & 1;
                            sw0 = half_of(ld16(We, ro + P2));
                            simd<uint32_t, 16> q0 = ld32c(We, ro + (P2 + 2u + 8u * hb), a.lim);
                            simd<uint32_t, 16> q1 = ld32c(We, ro + (P2 + 6u + 8u * hb), a.lim);
#pragma unroll
                            for (int r = 0; r < 8; ++r) {
                                simd<uint32_t, 16> qb = ((r < 4 ? q0 : q1) >> (8 * (r & 3))) & 0xffu;
                                fr0.template select<16, 1>(16 * r) = slm_gather<uint32_t, 16>(qb << 2);
                            }
                        } else if constexpr (F == T_IQ4XS) {
                            simd<uint32_t, 16> ls = ((w1 >> (4 * ib)) & 0xfu) | (((w0 >> (2 * ib)) & 3u) << 4);
                            sw0 = d * simd<float, 16>(simd<int, 16>(ls) - 32);
                            simd<uint32_t, 64> q4 = ld128a(We, ro + (P + 8u + 16u * (uint32_t) ib));
#pragma unroll
                            for (int j = 0; j < 4; ++j) {
                                simd<uint32_t, 16> qd = q4.template select<16, 1>(16 * j);
#ifdef STRATA_Q4_LITE
                                if constexpr (Fused) {
                                    // Each lookup gives the low and high nibble in two
                                    // successive bytes. Scatter into the two DPAS vectors.
#pragma unroll
                                    for (int h = 0; h < 2; ++h) {
                                        // Pairs are adjacent in the IQ4 codebook. Gather bytes in
                                        // VNNI order instead of interleaving four strided vectors.
                                        simd<uint8_t, 32> qbytes = qd.template bit_cast_view<uint8_t>().template select<32, 1>(h * 32);
                                        const auto idx = convert<uint32_t>(qbytes) << 2;
                                        simd<uint32_t, 32> pair = slm_gather<uint32_t, 32>(idx);
                                        auto bytes = pair.template bit_cast_view<uint8_t>();
                                        auto out = fr0.template bit_cast_view<uint8_t>();
                                        out.template select<32, 1>(j * 64 + h * 32) = bytes.template select<32, 4>(0);
                                        out.template select<32, 1>((j + 4) * 64 + h * 32) = bytes.template select<32, 4>(1);
                                    }
                                } else {
                                    simd<uint32_t, 16> t0 = slm_gather<uint32_t, 16>((qd & 0xffu) << 2);
                                    simd<uint32_t, 16> t1 = slm_gather<uint32_t, 16>(((qd >> 8) & 0xffu) << 2);
                                    simd<uint32_t, 16> t2 = slm_gather<uint32_t, 16>(((qd >> 16) & 0xffu) << 2);
                                    simd<uint32_t, 16> t3 = slm_gather<uint32_t, 16>((qd >> 24) << 2);
                                    fr0.template select<16, 1>(16 * j) = (t0 & 0xffu) | ((t1 & 0xffu) << 8) | ((t2 & 0xffu) << 16) | (t3 << 24);
                                    fr0.template select<16, 1>(16 * (j + 4)) =
                                        ((t0 >> 8) & 0xffu) | (t1 & 0xff00u) | ((t2 & 0xff00u) << 8) | ((t3 & 0xff00u) << 16);
                                }
#else
                                simd<uint32_t, 16> t0 = slm_gather<uint32_t, 16>((qd & 0xffu) << 2);
                                simd<uint32_t, 16> t1 = slm_gather<uint32_t, 16>(((qd >> 8) & 0xffu) << 2);
                                simd<uint32_t, 16> t2 = slm_gather<uint32_t, 16>(((qd >> 16) & 0xffu) << 2);
                                simd<uint32_t, 16> t3 = slm_gather<uint32_t, 16>((qd >> 24) << 2);
                                fr0.template select<16, 1>(16 * j) = (t0 & 0xffu) | ((t1 & 0xffu) << 8) | ((t2 & 0xffu) << 16) | (t3 << 24);
                                fr0.template select<16, 1>(16 * (j + 4)) =
                                    ((t0 >> 8) & 0xffu) | (t1 & 0xff00u) | ((t2 & 0xff00u) << 8) | ((t3 & 0xff00u) << 16);
#endif
                            }
                        } else if constexpr (F == T_IQ3S) {
                            simd<uint32_t, 16> q0 = ld32(We, ro + (P + 2 + 8 * ib));
                            simd<uint32_t, 16> q1 = ld32(We, ro + (P + 6 + 8 * ib));
                            simd<uint32_t, 16> sg = ld32(We, ro + (P + 74 + 4 * ib));
                            simd<uint32_t, 16> qhv = (((ib < 4) ? w1 : w2) >> (8 * (ib & 3))) & 0xffu;
                            simd<uint32_t, 16> scn = ((w0 >> (8 * (ib >> 1))) >> (4 * (ib & 1))) & 0xfu;
                            sw0 = d * simd<float, 16>(simd<int, 16>(scn * 2u + 1u));
#pragma unroll
                            for (int r = 0; r < 8; ++r) {
                                simd<uint32_t, 16> qsw = r < 4 ? q0 : q1;
                                simd<uint32_t, 16> idx = ((qsw >> (8 * (r & 3))) & 0xffu) | (((qhv >> r) & 1u) << 8);
                                simd<uint32_t, 16> g = slm_gather<uint32_t, 16>(idx << 2);
                                simd<uint32_t, 16> nib = ((sg >> (8 * (r >> 1))) >> (4 * (r & 1))) & 0xfu;
                                fr0.template select<16, 1>(16 * r) = apply_signs(g, nib);
                            }
                        } else if constexpr (F == T_IQ3XXS) {
                            simd<uint32_t, 16> q0 = ld32(We, ro + (P + 2 + 8 * ib));
                            simd<uint32_t, 16> q1 = ld32(We, ro + (P + 6 + 8 * ib));
                            simd<uint32_t, 16> aux = ld32(We, ro + (P + 66 + 4 * ib));
                            sw0 = d * simd<float, 16>(simd<int, 16>((aux >> 28) * 2u + 1u)) * 0.25f;
#pragma unroll
                            for (int il = 0; il < 4; ++il) {
                                simd<uint32_t, 16> sbyte = slm_gather<uint32_t, 16>(1024u + (((aux >> (7 * il)) & 127u) << 2));
#pragma unroll
                                for (int hh = 0; hh < 2; ++hh) {
                                    const int r = 2 * il + hh;
                                    simd<uint32_t, 16> qsw = r < 4 ? q0 : q1;
                                    simd<uint32_t, 16> idx = (qsw >> (8 * (r & 3))) & 0xffu;
                                    simd<uint32_t, 16> g = slm_gather<uint32_t, 16>(idx << 2);
                                    fr0.template select<16, 1>(16 * r) = apply_signs(g, (sbyte >> (4 * hh)) & 0xfu);
                                }
                            }
                        } else if constexpr (F == T_IQ2S) {
                            simd<uint32_t, 16> idw = ld32(We, ro + (P + 2 + 4 * ib));
                            simd<uint32_t, 16> sgw = ld32(We, ro + (P + 34 + 4 * ib));
                            simd<uint32_t, 16> qhb = (((ib < 4) ? w2 : w3) >> (8 * (ib & 3))) & 0xffu;
                            simd<uint32_t, 16> scb = (((ib < 4) ? w0 : w1) >> (8 * (ib & 3))) & 0xffu;
                            sw0 = d * simd<float, 16>(simd<int, 16>((scb & 0xfu) * 2u + 1u)) * 0.125f;
                            sw1 = d * simd<float, 16>(simd<int, 16>((scb >> 4) * 2u + 1u)) * 0.125f;
#pragma unroll
                            for (int il = 0; il < 4; ++il) {
                                simd<uint32_t, 16> idx = ((idw >> (8 * il)) & 0xffu) | ((qhb << (8 - 2 * il)) & 0x300u);
                                simd<uint32_t, 16> gl = slm_gather<uint32_t, 16>(idx << 3);
                                simd<uint32_t, 16> gh = slm_gather<uint32_t, 16>((idx << 3) + 4u);
                                simd<uint32_t, 16> sbyte = (sgw >> (8 * il)) & 0xffu;
                                simd<uint32_t, 16> vl = apply_signs(gl, sbyte & 0xfu);
                                simd<uint32_t, 16> vh = apply_signs(gh, sbyte >> 4);
                                if (il < 2) {
                                    fr0.template select<16, 1>(16 * (2 * il)) = vl;
                                    fr0.template select<16, 1>(16 * (2 * il + 1)) = vh;
                                } else {
                                    fr1.template select<16, 1>(16 * (2 * il)) = vl;
                                    fr1.template select<16, 1>(16 * (2 * il + 1)) = vh;
                                }
                            }
                            fr0.template select<64, 1>(64) = 0u;
                            fr1.template select<64, 1>(0) = 0u;
                        }
                    }
#pragma unroll
                    for (int i = 0; i < MT; ++i) {
                        if (i < nvalid) {
                            simd<int, 64> av = 0x01010101;
                            simd<float, 8> dxv = 1.f;
                            if (!(a.dbg & 2)) {
                                av = slm_block_load<int, 64>(stage_off + i * 1024 + ib4 * 256, kAl16);
                                dxv = slm_block_load<float, 8>(stage_off + L::ASZ + i * 128 + ib4 * 32, kAl16);
                            }
#ifdef STRATA_Q4_LITE
                            // A signed 32-element dot fits exactly in FP32. The resident
                            // Qwen4 IQ4_XS tile can use a direct conversion without the
                            // floating-point bias in the DPAS accumulator.
                            simd<float, 128> tf;
                            if constexpr (Fused && F == T_IQ4XS) tf = dpas_s8(fr0, av);
                            else tf = dpas_s8_f32(fr0, av);
#else
                            simd<float, 128> tf = dpas_s8_f32(fr0, av);
#endif
                            if constexpr (HAS_MIN) {
                                simd<float, 8> sqv = 32.f;
                                if (!(a.dbg & 2))
                                    sqv = slm_block_load<float, 8>(stage_off + L::ASZ + L::DSZ + i * 128 + ib4 * 32, kAl16);
#pragma unroll
                                for (int r = 0; r < 8; ++r) {
                                    const float dxr = dxv[r], sqr = sqv[r];
                                    acc.template select<16, 1>(128 * i + 16 * r) +=
                                        tf.template select<16, 1>(16 * r) * (sw0 * dxr) - mw0 * (dxr * sqr);
                                }
                            } else if constexpr (HAS_MIN2) {
                                simd<float, 8> sq0v = 16.f, sq1v = 16.f;
                                if (!(a.dbg & 2)) {
                                    sq0v = slm_block_load<float, 8>(stage_off + L::ASZ + L::DSZ + i * 128 + ib4 * 32, kAl16);
                                    sq1v = slm_block_load<float, 8>(stage_off + L::ASZ + 2 * L::DSZ + i * 128 + ib4 * 32, kAl16);
                                }
#pragma unroll
                                for (int r = 0; r < 8; ++r) {
                                    const float dxr = dxv[r], sq0r = sq0v[r], sq1r = sq1v[r];
                                    acc.template select<16, 1>(128 * i + 16 * r) +=
                                        tf.template select<16, 1>(16 * r) * (sw0 * dxr) - (mw0 * sq0r + mw1 * sq1r) * dxr;
                                }
                            } else {
#pragma unroll
                                for (int r = 0; r < 8; ++r) {
                                    const float dxr = dxv[r];
                                    acc.template select<16, 1>(128 * i + 16 * r) += tf.template select<16, 1>(16 * r) * (sw0 * dxr);
                                }
                            }
                            if constexpr (NS == 2) {
                                simd<float, 128> tg = dpas_s8_f32(fr1, av);
#pragma unroll
                                for (int r = 0; r < 8; ++r) {
                                    const float dxr = dxv[r];
                                    acc.template select<16, 1>(128 * i + 16 * r) += tg.template select<16, 1>(16 * r) * (sw1 * dxr);
                                }
                            }
                        }
                    }
                }
                if constexpr (!Fused) {
                    if (c + 1 < nchunks) { STORE_CHUNK((c + 1) & 1); }
                }
                barrier();
            }
            if constexpr (Fused) {
                // The last DPAS barrier releases the two input stages. Each of
                // eight work items contributes eight adjacent FP32 values per
                // row. Repartition these 64 columns into two 32-value blocks.
                static_assert(WGT == 8 && L::TOTAL >= MT * 8 * 64 * sizeof(float));
                constexpr int row_bytes = 64 * sizeof(float);
#pragma unroll
                for (int i = 0; i < MT * 8; ++i) {
                    simd<float, 8> gate = acc.template select<8, 2>(16 * i);
                    simd<float, 8> up = acc.template select<8, 2>(16 * i + 1);
                    simd<float, 8> x = gate * up / (1.f + exp(-gate));
                    slm_block_store<float, 8>(i * row_bytes + lt * 32, x, kAl16);
                }
                barrier();
                for (int j = lt; j < 2 * nvalid; j += WGT) {
                    const int i = j / 2, part = j % 2;
                    const int kb = (nt / WGT) * 2 + part;
                    simd<float, 8> dxv = 0.f;
                    simd<uint32_t, 64> qall = 0u;
#pragma unroll
                    for (int r = 0; r < 8; ++r) {
                        if ((tl0 + i) * 8 + r < cnt) {
                            const int off = (8 * i + r) * row_bytes + part * 128;
                            simd<float, 32> x = slm_block_load<float, 32>(off, kAl16);
                            float d;
                            qall.template select<8, 1>(r * 8) = quantize_hidden(x, d);
                            dxv[r] = d;
                        }
                    }
                    const size_t block = size_t(tbase + i) * (a.ldy / 64) + kb;
                    block_store<uint32_t, 64>(packed + block * 64, qall);
                    block_store<float, 8>(scale + block * 8, dxv);
                }
            } else {
#pragma unroll
                for (int i = 0; i < MT; ++i) {
                    if (i < nvalid) {
#pragma unroll
                        for (int r = 0; r < 8; ++r) {
                            const int rl = (tl0 + i) * 8 + r;
                            if (rl < cnt && !(a.dbg & 4))
                                block_store<float, 16>(a.Y + ((size_t) (pk.row0 + rl)) * a.ldy + 16 * nt, acc.template select<16, 1>(128 * i + 16 * r));
                        }
                    }
                }
            }
        });
    });
}

template <int F, int MT, int G, bool Qwen4 = false>
void launch_dn_wg(sycl::queue& q, const GArgs args, int nrowblocks) {
    const std::conditional_t<Qwen4, Qwen4Args<F, false>, GArgs> a(args);
    using L = WgLayout<F, MT>;
    auto props = sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<G>};
    constexpr bool IS_KQ = (F == T_Q2K || F == T_Q3K || F == T_Q4K || F == T_Q5K || F == T_Q6K || F == T_Q8_0 || F == T_Q5_1);
    constexpr int NS = (F == T_Q6K || F == T_Q3K) ? 2 : 1;
    constexpr bool HAS_MIN = (F == T_Q4K || F == T_Q5K || F == T_Q5_1);
    constexpr bool HAS_MIN2 = (F == T_Q2K);
    strata::kprof::kp(&q, __FILE__, __func__, __LINE__)->submit([&](sycl::handler& h) {
        h.parallel_for<TagDnW<F, MT, G, Qwen4>>(sycl::nd_range<2>(sycl::range<2>((size_t) nrowblocks, (size_t) a.ntiles), sycl::range<2>(1, WGT)), props,
                                         [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
            slm_init<L::TOTAL>();
            const int rbg = (int) it.get_group(0), lt = (int) it.get_local_id(1), nt = (int) it.get_global_id(1);
            const Pick pk = pick_expert(a, rbg);
            const int cnt = pk.cnt;
            if (cnt <= 0) return;
            const int ntl = (cnt + 7) >> 3;
            const int tl0 = (rbg - pk.rb0) * MT;
            const int nvalid = (ntl - tl0) < MT ? (ntl - tl0) : MT;
            const int tbase = pk.tile0 + tl0;
            const uint8_t* We = pk.blob;
            const uint32_t* T = a.tab;
            (void) T;
            const int* Xi = reinterpret_cast<const int*>(a.Xq);
            if constexpr (F == T_IQ4NL || F == T_IQ4XS || F == T_Q2_0) {
                constexpr uint32_t TOFF = (F == T_Q2_0) ? O_Q2 : O_IQ4;
#pragma unroll
                for (int k = 0; k < tab_bytes<F>() / WGT / 64; ++k)
                    slm_block_store<uint32_t, 16>(lt * (tab_bytes<F>() / WGT) + 64 * k, block_load<uint32_t, 16>(T + TOFF + (lt * (tab_bytes<F>() / WGT) + 64 * k) / 4, kAl16), kAl16);
            }
            const int s_tile = lt / L::SPLIT, s_part = lt % L::SPLIT;
            simd<int, L::PART / 4> stg;
            simd<float, 32> stg_dx;
            simd<uint32_t, 16> lane(0, 1);
            simd<uint32_t, 16> ro = (lane + (uint32_t) (16 * nt)) * (uint32_t) a.rowb + a.sec_off;
            simd<float, 128 * MT> acc = 0.f;
            const int nchunks = (a.dbg & 8) ? 0 : (a.nkb >> 2);
            if (nchunks > 0) { LOAD_CHUNK(0); STORE_CHUNK(0); }
            barrier();
            simd<float, 16> d_sb = 0.f, dmin_sb = 0.f;
            simd<uint32_t, 16> w0_sb = 0, w1_sb = 0, w2_sb = 0, w3_sb = 0;
            simd<uint32_t, 128> qh_sb = 0, qs_pair = 0;
            for (int c = 0; c < nchunks; ++c) {
                const int stage_off = L::TB + (c & 1) * L::STAGE;
                if (c + 1 < nchunks) {
                    LOAD_CHUNK(c + 1);
                    // The preceding barrier released the other SLM stage. Store
                    // now to keep its 1 KiB staging vector out of the DPAS loop.
                    if constexpr (Qwen4) { STORE_CHUNK((c + 1) & 1); }
                }
                if constexpr (IS_KQ) {
                    if ((c & 1) == 0) load_kq_sb<F>(We, ro, a.lim, c >> 1, d_sb, dmin_sb, w0_sb, w1_sb, w2_sb, w3_sb, qh_sb);
                } else if constexpr (F == T_IQ4XS) {
                    if ((c & 1) == 0) {
                        const uint32_t P = (uint32_t) (c >> 1) * 136u;
                        simd<uint32_t, 32> hdr = ld64a(We, ro + P);
                        const simd<uint32_t, 16> h0 = hdr.template select<16, 1>(0);
                        d_sb = half_of(h0 & 0xffffu);
                        w0_sb = h0 >> 16;
                        w1_sb = hdr.template select<16, 1>(16);
                    }
                }
#pragma unroll 1
                for (int ib4 = 0; ib4 < 4; ++ib4) {
                    const int kb = c * 4 + ib4;
                    simd<float, 16> sw0 = 1.f, sw1 = 1.f, mw0 = 0.f, mw1 = 0.f;
                    simd<uint32_t, 128> fr0 = 0x01010101u, fr1 = 0u;
                    if (!(a.dbg & 1)) {
                        if constexpr (IS_KQ) {
                            decode_kq_ib<F>(We, ro, a.lim, kb >> 3, kb & 7, d_sb, dmin_sb, w0_sb, w1_sb, w2_sb, w3_sb, qh_sb, qs_pair, fr0, fr1, sw0, sw1, mw0, mw1);
                        } else if constexpr (F == T_IQ4XS) {
                            const int sb = kb >> 3, ib = kb & 7;
                            const uint32_t P = (uint32_t) sb * 136u;
                            simd<uint32_t, 16> ls = ((w1_sb >> (4 * ib)) & 0xfu) | (((w0_sb >> (2 * ib)) & 3u) << 4);
                            sw0 = d_sb * simd<float, 16>(simd<int, 16>(ls) - 32);
                            simd<uint32_t, 64> q4 = ld128a(We, ro + (P + 8u + 16u * (uint32_t) ib));
#pragma unroll
                            for (int j = 0; j < 4; ++j) {
                                simd<uint32_t, 16> qd = q4.template select<16, 1>(16 * j);
                                simd<uint32_t, 16> t0 = slm_gather<uint32_t, 16>((qd & 0xffu) << 2);
                                simd<uint32_t, 16> t1 = slm_gather<uint32_t, 16>(((qd >> 8) & 0xffu) << 2);
                                simd<uint32_t, 16> t2 = slm_gather<uint32_t, 16>(((qd >> 16) & 0xffu) << 2);
                                simd<uint32_t, 16> t3 = slm_gather<uint32_t, 16>((qd >> 24) << 2);
                                fr0.template select<16, 1>(16 * j) = (t0 & 0xffu) | ((t1 & 0xffu) << 8) | ((t2 & 0xffu) << 16) | (t3 << 24);
                                fr0.template select<16, 1>(16 * (j + 4)) =
                                    ((t0 >> 8) & 0xffu) | (t1 & 0xff00u) | ((t2 & 0xff00u) << 8) | ((t3 & 0xff00u) << 16);
                            }
                        } else if constexpr (F == T_IQ4NL) {
                            const uint32_t P = (uint32_t) kb * 18;
                            sw0 = half_of(ld16(We, ro + P));
#pragma unroll
                            for (int j = 0; j < 4; ++j) {
                                simd<uint32_t, 16> qd = ld32c(We, ro + (P + 2 + 4 * j), a.lim);
                                simd<uint32_t, 16> t0 = slm_gather<uint32_t, 16>((qd & 0xffu) << 2);
                                simd<uint32_t, 16> t1 = slm_gather<uint32_t, 16>(((qd >> 8) & 0xffu) << 2);
                                simd<uint32_t, 16> t2 = slm_gather<uint32_t, 16>(((qd >> 16) & 0xffu) << 2);
                                simd<uint32_t, 16> t3 = slm_gather<uint32_t, 16>((qd >> 24) << 2);
                                fr0.template select<16, 1>(16 * j) = (t0 & 0xffu) | ((t1 & 0xffu) << 8) | ((t2 & 0xffu) << 16) | (t3 << 24);
                                fr0.template select<16, 1>(16 * (j + 4)) =
                                    ((t0 >> 8) & 0xffu) | (t1 & 0xff00u) | ((t2 & 0xff00u) << 8) | ((t3 & 0xff00u) << 16);
                            }
                        } else {   // T_Q2_0
                            const uint32_t P = (uint32_t) (kb >> 1) * 18;
                            const int hb = kb & 1;
                            sw0 = half_of(ld16(We, ro + P));
                            simd<uint32_t, 16> q0 = ld32c(We, ro + (P + 2 + 8 * hb), a.lim);
                            simd<uint32_t, 16> q1 = ld32c(We, ro + (P + 6 + 8 * hb), a.lim);
#pragma unroll
                            for (int r = 0; r < 8; ++r) {
                                simd<uint32_t, 16> qb = ((r < 4 ? q0 : q1) >> (8 * (r & 3))) & 0xffu;
                                fr0.template select<16, 1>(16 * r) = slm_gather<uint32_t, 16>(qb << 2);
                            }
                        }
                    }
#pragma unroll
                    for (int i = 0; i < MT; ++i) {
                        if (i < nvalid) {
                            simd<int, 64> av = 0x01010101;
                            simd<float, 8> dxv = 1.f;
                            if (!(a.dbg & 2)) {
                                av = slm_block_load<int, 64>(stage_off + i * 1024 + ib4 * 256, kAl16);
                                dxv = slm_block_load<float, 8>(stage_off + L::ASZ + i * 128 + ib4 * 32, kAl16);
                            }
                            simd<float, 128> tf = dpas_s8_f32(fr0, av);
                            if constexpr (HAS_MIN) {
                                simd<float, 8> sqv = 32.f;
                                if (!(a.dbg & 2))
                                    sqv = slm_block_load<float, 8>(stage_off + L::ASZ + L::DSZ + i * 128 + ib4 * 32, kAl16);
#pragma unroll
                                for (int r = 0; r < 8; ++r) {
                                    const float dxr = dxv[r], sqr = sqv[r];
                                    acc.template select<16, 1>(128 * i + 16 * r) +=
                                        tf.template select<16, 1>(16 * r) * (sw0 * dxr) - mw0 * (dxr * sqr);
                                }
                            } else if constexpr (HAS_MIN2) {
                                simd<float, 8> sq0v = 16.f, sq1v = 16.f;
                                if (!(a.dbg & 2)) {
                                    sq0v = slm_block_load<float, 8>(stage_off + L::ASZ + L::DSZ + i * 128 + ib4 * 32, kAl16);
                                    sq1v = slm_block_load<float, 8>(stage_off + L::ASZ + 2 * L::DSZ + i * 128 + ib4 * 32, kAl16);
                                }
#pragma unroll
                                for (int r = 0; r < 8; ++r) {
                                    const float dxr = dxv[r], sq0r = sq0v[r], sq1r = sq1v[r];
                                    acc.template select<16, 1>(128 * i + 16 * r) +=
                                        tf.template select<16, 1>(16 * r) * (sw0 * dxr) - (mw0 * sq0r + mw1 * sq1r) * dxr;
                                }
                            } else {
#pragma unroll
                                for (int r = 0; r < 8; ++r) {
                                    const float dxr = dxv[r];
                                    acc.template select<16, 1>(128 * i + 16 * r) += tf.template select<16, 1>(16 * r) * (sw0 * dxr);
                                }
                            }
                            if constexpr (NS == 2) {
                                simd<float, 128> tg = dpas_s8_f32(fr1, av);
#pragma unroll
                                for (int r = 0; r < 8; ++r) {
                                    const float dxr = dxv[r];
                                    acc.template select<16, 1>(128 * i + 16 * r) += tg.template select<16, 1>(16 * r) * (sw1 * dxr);
                                }
                            }
                        }
                    }
                }
                if constexpr (!Qwen4) {
                    if (c + 1 < nchunks) { STORE_CHUNK((c + 1) & 1); }
                }
                barrier();
            }
#pragma unroll
            for (int i = 0; i < MT; ++i) {
                if (i < nvalid) {
#pragma unroll
                    for (int r = 0; r < 8; ++r) {
                        const int rl = (tl0 + i) * 8 + r;
                        if (rl < cnt && !(a.dbg & 4))
                            block_store<float, 16>(a.Y + ((size_t) (pk.row0 + rl)) * a.ldy + 16 * nt, acc.template select<16, 1>(128 * i + 16 * r));
                    }
                }
            }
        });
    });
}

// MT from the group's mean number of 8-row tiles per expert.
int pick_mt(const Layout& lo) {
    const double mean = lo.n ? (double) lo.tile0[lo.n] / lo.n : 0;
    if (mean <= 2.0) return 2;
    if (mean <= 4.0) return 4;
    return 8;
}
int dbg_flags() {
    static const int v = [] { const char* s = std::getenv("STRATA_I8_DBG"); return s ? std::atoi(s) : 0; }();
    return v;
}
int mt_for(const Layout& lo) {
    static const int mo = [] { const char* s = std::getenv("STRATA_I8_MT"); return s ? std::atoi(s) : 0; }();
    return mo ? mo : pick_mt(lo);
}

// register mode per tile height: STRATA_I8_GRF=128 (more threads per EU, spills at MT 8) or 256; default 256
int wg_for() {
    static const int v = [] { const char* s = std::getenv("STRATA_I8_WG"); return s ? std::atoi(s) : 2; }();
    return v;
}
int grf_for(int mt) {
    static const int g = [] { const char* s = std::getenv("STRATA_I8_GRF"); return s ? std::atoi(s) : 256; }();
    (void) mt;
    return g == 128 ? 128 : 256;
}

template <class F>
bool dispatch_mt(int mt, F&& f) {
    switch (mt) {
        case 2: f(std::integral_constant<int, 2>{}); return true;
        case 4: f(std::integral_constant<int, 4>{}); return true;
        case 8: f(std::integral_constant<int, 8>{}); return true;
        default: return false;
    }
}

struct QArgs {
    int n;
    int row0[kMaxGroup + 1];
    int tile0[kMaxGroup + 1];
    int nkb;
    int ld;   // row length in elements of the source
};
class QuantTag;
class SwigluTag;

}  // namespace

void make_layout(Layout& lo, const int32_t* cnt, int n) {
    lo.n = n;
    int r = 0, t = 0;
    for (int i = 0; i < n; ++i) {
        lo.cnt[i] = cnt[i];
        lo.row0[i] = r;
        lo.tile0[i] = t;
        r += cnt[i];
        t += (cnt[i] + 7) / 8;
    }
    lo.row0[n] = r;
    lo.tile0[n] = t;
}

namespace {
bool bmg_arch(const sycl::device& d) {
    namespace ex = sycl::ext::oneapi::experimental;
    if (!d.is_gpu()) return false;
    if (strata::intel_gpu_gen_override() >= 0) return strata::intel_gpu_gen(d) == strata::IntelGpuGen::Battlemage;
    // #8448 (U6): Xe3 Panther Lake iGPUs (B390) SIGFPE in IGC on INT8 DPAS ESIMD prefill, so default
    // STRATA_PREFILL_MMQ off on Xe3 (discrete Battlemage bmg-g21 / bmg-g31 keep auto).
    if (strata::intel_gpu_xe3(d)) return false;
    const auto a = d.get_info<ex::info::device::architecture>();
    return a == ex::architecture::intel_gpu_bmg_g21 || a == ex::architecture::intel_gpu_bmg_g31;
}
}  // namespace

bool battlemage(void* stream) {
    sycl::queue& q = *strata::q_of(stream);
    return bmg_arch(q.get_device());
}

bool any_battlemage() {
    static const bool v = [] {
        try {
            for (const auto& d : sycl::device::get_devices(sycl::info::device_type::gpu))
                if (bmg_arch(d)) return true;
        } catch (...) {}
        return false;
    }();
    return v;
}

bool available(void* stream) {
    sycl::queue& q = *strata::q_of(stream);
    static std::mutex mu;
    static std::unordered_map<sycl::device, bool> per_dev;
    std::lock_guard<std::mutex> lk(mu);
    const sycl::device d = q.get_device();
    if (auto it = per_dev.find(d); it != per_dev.end()) return it->second;
    const bool ok = [&] {
        const char* v = std::getenv("STRATA_I8_FORCE");
        if (v && v[0] == '0') return false;
        if (!d.has(sycl::aspect::ext_intel_esimd)) return false;
        namespace mx = sycl::ext::oneapi::experimental::matrix;
        bool s8 = false;
        for (const auto& c : d.get_info<sycl::ext::oneapi::experimental::info::device::matrix_combinations>())
            if (c.atype == mx::matrix_type::sint8 && c.btype == mx::matrix_type::sint8 && c.nsize == 16 && c.ksize == 32) s8 = true;
        return s8;
    }();
    per_dev[d] = ok;
    return ok;
}

size_t xq_bytes(const Layout& lo, int K) { return (size_t) lo.tile0[lo.n] * 8 * K; }
size_t dx_bytes(const Layout& lo, int K) { return (size_t) lo.tile0[lo.n] * (K / 32) * 8 * sizeof(float); }

bool workspace(const Layout& lo, int K, int n_ff, Workspace& ws, void* stream) {
    sycl::queue& q = *strata::q_of(stream);
    static std::mutex mu;
    struct St { Workspace cur; size_t cap_x = 0, cap_h = 0; };
    static std::unordered_map<sycl::device, St> per_dev;
    std::lock_guard<std::mutex> lk(mu);
    St& st = per_dev[q.get_device()];
    Workspace& cur = st.cur;
    size_t& cap_x = st.cap_x;
    size_t& cap_h = st.cap_h;
    const size_t nx = xq_bytes(lo, K), nh = xq_bytes(lo, n_ff);
    if (nx > cap_x || nh > cap_h) {
        q.wait();
        if (cur.xq) { sycl::free(cur.xq, q); sycl::free(cur.dx, q); sycl::free(cur.hq, q); sycl::free(cur.dh, q); }
        cap_x = std::max(nx, cap_x + cap_x / 4);
        cap_h = std::max(nh, cap_h + cap_h / 4);
        cur.xq = sycl::malloc_device<int8_t>(cap_x, q);
        cur.dx = sycl::malloc_device<float>(cap_x / 32 / 8 * 8 + 64, q);   // rows * K/32 floats = bytes / 32
        cur.hq = sycl::malloc_device<int8_t>(cap_h, q);
        cur.dh = sycl::malloc_device<float>(cap_h / 32 + 64, q);
        if (!cur.xq || !cur.dx || !cur.hq || !cur.dh) { cap_x = cap_h = 0; cur = Workspace{}; ws = Workspace{}; return false; }
    }
    ws = cur;
    return true;
}

void quantize_rows(const uint16_t* X, const Layout& lo, int K, int8_t* Xq, float* dx, void* stream) {
    if (lo.tile0[lo.n] == 0) return;
    sycl::queue& q = *strata::q_of(stream);
    QArgs a{};
    a.n = lo.n;
    for (int i = 0; i <= lo.n; ++i) { a.row0[i] = lo.row0[i]; a.tile0[i] = lo.tile0[i]; }
    a.nkb = K / 32;
    a.ld = K;
    const size_t nthreads = (size_t) lo.tile0[lo.n] * a.nkb;
    const half* Xh = reinterpret_cast<const half*>(X);
    uint32_t* Xd = reinterpret_cast<uint32_t*>(Xq);
    strata::kprof::kp(&q, __FILE__, __func__, __LINE__)->submit([&](sycl::handler& h) {
        h.parallel_for<QuantTag>(sycl::range<2>((size_t) lo.tile0[lo.n], (size_t) a.nkb), [=](sycl::id<2> id) SYCL_ESIMD_KERNEL {
            const int T = (int) id[0], kb = (int) id[1];
            // the expert of tile T, by constant-index reads of the argument arrays (see pick_expert)
            int t0e = a.tile0[0], r0e = a.row0[0], r1e = a.row0[1];
#pragma unroll
            for (int i = 1; i < kMaxGroup; ++i)
                if (i < a.n && T >= a.tile0[i]) { t0e = a.tile0[i]; r0e = a.row0[i]; r1e = a.row0[i + 1]; }
            const int cnt = r1e - r0e;
            simd<float, 8> dxv = 0.f;
            simd<uint32_t, 64> qall = 0u;
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int rl = (T - t0e) * 8 + r;
                if (rl < cnt) {
                    simd<half, 32> xh = block_load<half, 32>(Xh + ((size_t) (r0e + rl)) * a.ld + kb * 32);
                    simd<float, 32> x = xh;
                    float amax = hmax<float>(abs(x));
                    const float dd = amax / 127.f;
                    const float id127 = amax > 0.f ? 127.f / amax : 0.f;
                    simd<float, 32> y = x * id127;
                    simd<float, 32> adj = 0.5f;
                    adj.merge(simd<float, 32>(-0.5f), y < 0.f);
                    simd<int, 32> qi = convert<int>(y + adj);
                    simd<int8_t, 32> q8 = convert<int8_t>(qi);
                    qall.template select<8, 1>(r * 8) = q8.template bit_cast_view<uint32_t>();
                    dxv[r] = dd;
                }
            }
            block_store<uint32_t, 64>(Xd + ((size_t) T * a.nkb + kb) * 64, qall);
            block_store<float, 8>(dx + ((size_t) T * a.nkb + kb) * 8, dxv);
        });
    });
}

void swiglu_quantize(const float* GU, const Layout& lo, int n_ff, int8_t* Hq, float* dh, void* stream) {
    if (lo.tile0[lo.n] == 0) return;
    sycl::queue& q = *strata::q_of(stream);
    QArgs a{};
    a.n = lo.n;
    for (int i = 0; i <= lo.n; ++i) { a.row0[i] = lo.row0[i]; a.tile0[i] = lo.tile0[i]; }
    a.nkb = n_ff / 32;
    a.ld = 2 * n_ff;
    const size_t nthreads = (size_t) lo.tile0[lo.n] * a.nkb;
    uint32_t* Hd = reinterpret_cast<uint32_t*>(Hq);
    strata::kprof::kp(&q, __FILE__, __func__, __LINE__)->submit([&](sycl::handler& h) {
        h.parallel_for<SwigluTag>(sycl::range<2>((size_t) lo.tile0[lo.n], (size_t) a.nkb), [=](sycl::id<2> id) SYCL_ESIMD_KERNEL {
            const int T = (int) id[0], kb = (int) id[1];
            // the expert of tile T, by constant-index reads of the argument arrays (see pick_expert)
            int t0e = a.tile0[0], r0e = a.row0[0], r1e = a.row0[1];
#pragma unroll
            for (int i = 1; i < kMaxGroup; ++i)
                if (i < a.n && T >= a.tile0[i]) { t0e = a.tile0[i]; r0e = a.row0[i]; r1e = a.row0[i + 1]; }
            const int cnt = r1e - r0e;
            simd<float, 8> dxv = 0.f;
            simd<uint32_t, 64> qall = 0u;
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int rl = (T - t0e) * 8 + r;
                if (rl < cnt) {
                    simd<float, 64> v = block_load<float, 64>(GU + ((size_t) (r0e + rl)) * a.ld + kb * 64);
                    simd<float, 32> g = v.template select<32, 2>(0);
                    simd<float, 32> u = v.template select<32, 2>(1);
                    simd<float, 32> x = g * u / (1.f + exp(-g));
                    float amax = hmax<float>(abs(x));
                    const float dd = amax / 127.f;
                    const float id127 = amax > 0.f ? 127.f / amax : 0.f;
                    simd<float, 32> y = x * id127;
                    simd<float, 32> adj = 0.5f;
                    adj.merge(simd<float, 32>(-0.5f), y < 0.f);
                    simd<int, 32> qi = convert<int>(y + adj);
                    simd<int8_t, 32> q8 = convert<int8_t>(qi);
                    qall.template select<8, 1>(r * 8) = q8.template bit_cast_view<uint32_t>();
                    dxv[r] = dd;
                }
            }
            block_store<uint32_t, 64>(Hd + ((size_t) T * a.nkb + kb) * 64, qall);
            block_store<float, 8>(dh + ((size_t) T * a.nkb + kb) * 8, dxv);
        });
    });
}

bool gate_up(int gu_type, const uint8_t* const* blob, size_t up_off, int n_ff, const Layout& lo, int K, const int8_t* Xq,
             const float* dx, float* GU, void* stream) {
    if (lo.n == 0 || lo.tile0[lo.n] == 0) return true;
    const bool ok_iq = (gu_type == T_IQ3S || gu_type == T_IQ3XXS || gu_type == T_IQ2S) ||
                       ((gu_type == T_IQ2XXS || gu_type == T_IQ2XS) && iq2_xxs_enabled()) ||
                       (strata::core::kCompiledGeometry.n_embd != 2560 && gu_type == T_IQ4XS);
    const bool ok_kq = strata::core::kCompiledGeometry.n_embd != 2560 &&
                       (gu_type == T_Q4K || gu_type == T_Q5K || gu_type == T_Q6K || gu_type == T_Q8_0 || gu_type == T_Q5_1 ||
                        (kq_i8_enabled() && (gu_type == T_Q2K || gu_type == T_Q3K || gu_type == T_Q2_0)));
    if ((!ok_iq && !ok_kq) || K % 256 != 0 || (2 * n_ff) % 16 != 0 ||
        (up_off & 3) != 0 || lo.n > kMaxGroup)
        return false;
    if (gu_type == T_Q3K && ((K / 32) % 4 != 0 || (2 * n_ff / 16) % WGT != 0))
        return false;
    sycl::queue& q = *strata::q_of(stream);
    GArgs a{};
    for (int i = 0; i < lo.n; ++i) a.blob[i] = blob[i];
    a.sec_off = (uint32_t) up_off;
    a.Xq = Xq; a.dx = dx; a.Y = GU;
    a.tab = tables(q);
    a.ntiles = 2 * n_ff / 16;
    a.nkb = K / 32;
    a.rowb = (K / block_vals_of(gu_type)) * block_bytes_of(gu_type);
    a.lim = (uint32_t) (up_off + (size_t) n_ff * (size_t) a.rowb) - 4u;
    a.ldy = 2 * n_ff;
    a.dbg = dbg_flags();
    const int mt = (gu_type == T_Q2K || gu_type == T_Q3K) ? std::min(mt_for(lo), 4) : mt_for(lo);
    const int rb = fill_args_mt(a, lo, mt);
    return dispatch_mt(mt, [&](auto mtc) {
        constexpr int MT = decltype(mtc)::value;
        if (gu_type == T_IQ2XXS) {
            // Keep the experimental format out of the separate local-memory
            // decoder until that variant has its own correctness measurements.
            if (grf_for(MT) == 128) launch_gu<T_IQ2XXS, MT, 128>(q, a, rb);
            else launch_gu<T_IQ2XXS, MT, 256>(q, a, rb);
        } else if (gu_type == T_IQ2XS) {
            launch_gu<T_IQ2XS, MT, 256>(q, a, rb);
        } else if ((wg_for() || gu_type == T_Q3K) && gu_type != T_IQ2S && a.nkb % 4 == 0 && a.ntiles % WGT == 0) {   // IQ2_S: its 8 KB codebook copied into local memory by every group costs more than it saves (35 vs 16 us)
            if (gu_type == T_IQ3S) launch_gu_wg<T_IQ3S, MT, 256>(q, a, rb);
            else if (gu_type == T_IQ3XXS) launch_gu_wg<T_IQ3XXS, MT, 256>(q, a, rb);
            else if (gu_type == T_IQ2S) launch_gu_wg<T_IQ2S, MT, 256>(q, a, rb);
            else if constexpr (strata::core::kCompiledGeometry.n_embd != 2560) {
                if (gu_type == T_IQ4XS) launch_gu_wg<T_IQ4XS, MT, 256>(q, a, rb);
                else if (gu_type == T_Q2K) { if constexpr (MT <= 4) launch_gu_wg<T_Q2K, MT, 256>(q, a, rb); }
                else if (gu_type == T_Q3K) { if constexpr (MT <= 4) launch_gu_wg<T_Q3K, MT, 256>(q, a, rb); }
                else if (gu_type == T_Q2_0) launch_gu_wg<T_Q2_0, MT, 256>(q, a, rb);
                else if (gu_type == T_Q4K) launch_gu_wg<T_Q4K, MT, 256>(q, a, rb);
                else if (gu_type == T_Q5K) launch_gu_wg<T_Q5K, MT, 256>(q, a, rb);
                else if (gu_type == T_Q6K) launch_gu_wg<T_Q6K, MT, 256>(q, a, rb);
                else if (gu_type == T_Q5_1) launch_gu_wg<T_Q5_1, MT, 256>(q, a, rb);
                else launch_gu_wg<T_Q8_0, MT, 256>(q, a, rb);
            }
        } else if (grf_for(MT) == 128 && gu_type != T_Q2K && gu_type != T_Q3K && gu_type != T_Q2_0) {
            if (gu_type == T_IQ3S) launch_gu<T_IQ3S, MT, 128>(q, a, rb);
            else if (gu_type == T_IQ3XXS) launch_gu<T_IQ3XXS, MT, 128>(q, a, rb);
            else if (gu_type == T_IQ2S) launch_gu<T_IQ2S, MT, 128>(q, a, rb);
            else if constexpr (strata::core::kCompiledGeometry.n_embd != 2560) {
                if (gu_type == T_IQ4XS) launch_gu<T_IQ4XS, MT, 128>(q, a, rb);
                else if (gu_type == T_Q4K) launch_gu<T_Q4K, MT, 128>(q, a, rb);
                else if (gu_type == T_Q5K) launch_gu<T_Q5K, MT, 128>(q, a, rb);
                else if (gu_type == T_Q6K) launch_gu<T_Q6K, MT, 128>(q, a, rb);
                else if (gu_type == T_Q5_1) launch_gu<T_Q5_1, MT, 128>(q, a, rb);
                else launch_gu<T_Q8_0, MT, 128>(q, a, rb);
            }
        } else {
            if (gu_type == T_IQ3S) launch_gu<T_IQ3S, MT, 256>(q, a, rb);
            else if (gu_type == T_IQ3XXS) launch_gu<T_IQ3XXS, MT, 256>(q, a, rb);
            else if (gu_type == T_IQ2S) launch_gu<T_IQ2S, MT, 256>(q, a, rb);
            else if constexpr (strata::core::kCompiledGeometry.n_embd != 2560) {
                if (gu_type == T_IQ4XS) launch_gu<T_IQ4XS, MT, 256>(q, a, rb);
                else if (gu_type == T_Q2K) { if constexpr (MT <= 4) launch_gu<T_Q2K, MT, 256>(q, a, rb); }
                else if (gu_type == T_Q2_0) launch_gu<T_Q2_0, MT, 256>(q, a, rb);
                else if (gu_type == T_Q4K) launch_gu<T_Q4K, MT, 256>(q, a, rb);
                else if (gu_type == T_Q5K) launch_gu<T_Q5K, MT, 256>(q, a, rb);
                else if (gu_type == T_Q6K) launch_gu<T_Q6K, MT, 256>(q, a, rb);
                else if (gu_type == T_Q5_1) launch_gu<T_Q5_1, MT, 256>(q, a, rb);
                else launch_gu<T_Q8_0, MT, 256>(q, a, rb);
            }
        }
    });
}

bool down(int d_type, const uint8_t* const* blob, size_t down_off, int n_embd, const Layout& lo, int n_ff, const int8_t* Hq,
          const float* dh, float* Dm, void* stream) {
    if (lo.n == 0 || lo.tile0[lo.n] == 0) return true;
    const bool ok_iq = (d_type == T_IQ4NL || d_type == T_Q2_0) ||
                       (strata::core::kCompiledGeometry.n_embd != 2560 && d_type == T_IQ4XS);
    const bool ok_kq = strata::core::kCompiledGeometry.n_embd != 2560 &&
                       (d_type == T_Q4K || d_type == T_Q5K || d_type == T_Q6K || d_type == T_Q8_0 || d_type == T_Q5_1 ||
                        (kq_i8_enabled() && (d_type == T_Q2K || d_type == T_Q3K)));
    const bool ok_low = strata::core::kCompiledGeometry.n_embd != 2560 && iq2_xxs_enabled() && iq_low_down(d_type);
    if ((!ok_iq && !ok_kq && !ok_low) || n_ff % block_vals_of(d_type) != 0 || n_embd % 16 != 0 || (down_off & 3) != 0 ||
        lo.n > kMaxGroup)
        return false;
    if (d_type == T_Q3K && ((n_ff / 32) % 4 != 0 || (n_embd / 16) % WGT != 0))
        return false;
    sycl::queue& q = *strata::q_of(stream);
    GArgs a{};
    for (int i = 0; i < lo.n; ++i) a.blob[i] = blob[i];
    a.sec_off = (uint32_t) down_off;
    a.Xq = Hq; a.dx = dh; a.Y = Dm;
    a.tab = tables(q);
    a.ntiles = n_embd / 16;
    a.nkb = n_ff / 32;
    a.rowb = (n_ff / block_vals_of(d_type)) * block_bytes_of(d_type);
    a.lim = (uint32_t) (down_off + (size_t) n_embd * (size_t) a.rowb) - 4u;
    a.ldy = n_embd;
    a.dbg = dbg_flags();
    const int mt = (d_type == T_Q2K || d_type == T_Q3K) ? std::min(mt_for(lo), 4) : mt_for(lo);
    const int rb = fill_args_mt(a, lo, mt);
    return dispatch_mt(mt, [&](auto mtc) {
        constexpr int MT = decltype(mtc)::value;
        if (ok_low) {
            if constexpr (strata::core::kCompiledGeometry.n_embd != 2560) {
                if (d_type == T_IQ2XXS) launch_dn<T_IQ2XXS, MT, 256>(q, a, rb);
                else if (d_type == T_IQ2XS) launch_dn<T_IQ2XS, MT, 256>(q, a, rb);
                else if (d_type == T_IQ2S) launch_dn<T_IQ2S, MT, 256>(q, a, rb);
                else launch_dn<T_IQ3XXS, MT, 256>(q, a, rb);
            }
            return;
        }
        const bool wg_ok = (wg_for() || d_type == T_Q3K) && a.nkb % 4 == 0 && a.ntiles % WGT == 0 &&
                           (ok_iq || d_type == T_Q5_1 || d_type == T_Q8_0 || n_ff % 256 == 0);
        if (wg_ok) {
            if (d_type == T_IQ4NL) launch_dn_wg<T_IQ4NL, MT, 256>(q, a, rb);
            else if (d_type == T_Q2_0) launch_dn_wg<T_Q2_0, MT, 256>(q, a, rb);
            else if constexpr (strata::core::kCompiledGeometry.n_embd != 2560) {
                if (d_type == T_IQ4XS) launch_dn_wg<T_IQ4XS, MT, 256>(q, a, rb);
                else if (d_type == T_Q2K) { if constexpr (MT <= 4) launch_dn_wg<T_Q2K, MT, 256>(q, a, rb); }
                else if (d_type == T_Q3K) { if constexpr (MT <= 4) launch_dn_wg<T_Q3K, MT, 256>(q, a, rb); }
                else if (d_type == T_Q4K) launch_dn_wg<T_Q4K, MT, 256>(q, a, rb);
                else if (d_type == T_Q5K) launch_dn_wg<T_Q5K, MT, 256>(q, a, rb);
                else if (d_type == T_Q6K) launch_dn_wg<T_Q6K, MT, 256>(q, a, rb);
                else if (d_type == T_Q5_1) launch_dn_wg<T_Q5_1, MT, 256>(q, a, rb);
                else launch_dn_wg<T_Q8_0, MT, 256>(q, a, rb);
            }
        } else if (grf_for(MT) == 128 && d_type != T_Q2K && d_type != T_Q3K) {
            if (d_type == T_IQ4NL) launch_dn<T_IQ4NL, MT, 128>(q, a, rb);
            else if (d_type == T_Q2_0) launch_dn<T_Q2_0, MT, 128>(q, a, rb);
            else if constexpr (strata::core::kCompiledGeometry.n_embd != 2560) {
                if (d_type == T_IQ4XS) launch_dn<T_IQ4XS, MT, 128>(q, a, rb);
                else if (d_type == T_Q4K) launch_dn<T_Q4K, MT, 128>(q, a, rb);
                else if (d_type == T_Q5K) launch_dn<T_Q5K, MT, 128>(q, a, rb);
                else if (d_type == T_Q6K) launch_dn<T_Q6K, MT, 128>(q, a, rb);
                else if (d_type == T_Q5_1) launch_dn<T_Q5_1, MT, 128>(q, a, rb);
                else launch_dn<T_Q8_0, MT, 128>(q, a, rb);
            }
        } else {
            if (d_type == T_IQ4NL) launch_dn<T_IQ4NL, MT, 256>(q, a, rb);
            else if (d_type == T_Q2_0) launch_dn<T_Q2_0, MT, 256>(q, a, rb);
            else if constexpr (strata::core::kCompiledGeometry.n_embd != 2560) {
                if (d_type == T_IQ4XS) launch_dn<T_IQ4XS, MT, 256>(q, a, rb);
                else if (d_type == T_Q2K) { if constexpr (MT <= 4) launch_dn<T_Q2K, MT, 256>(q, a, rb); }
                else if (d_type == T_Q4K) launch_dn<T_Q4K, MT, 256>(q, a, rb);
                else if (d_type == T_Q5K) launch_dn<T_Q5K, MT, 256>(q, a, rb);
                else if (d_type == T_Q6K) launch_dn<T_Q6K, MT, 256>(q, a, rb);
                else if (d_type == T_Q5_1) launch_dn<T_Q5_1, MT, 256>(q, a, rb);
                else launch_dn<T_Q8_0, MT, 256>(q, a, rb);
            }
        }
    });
}

// ---- All-resident GPU-grouped ESIMD INT8 DPAS projection across all experts in 1 pass ----
struct DevLayoutTag;
struct DevQuantTokTag;
struct DevPackTileTag;
#ifdef STRATA_Q4_LITE
struct Qwen4PackTile4;
struct Qwen4QuantTok4;
#endif
struct DevSwigluTag;

struct DevProjWs {
    int8_t* xq_tok = nullptr;    // [n_tokens][K]
    float* dx_tok = nullptr;     // [n_tokens][K/32]
    int8_t* xq = nullptr;        // [max_tiles][K/32][8*32]
    float* dx = nullptr;         // [max_tiles][K/32][8]
    int8_t* hq = nullptr;        // [max_tiles][n_ff/32][8*32]
    float* dh = nullptr;         // [max_tiles][n_ff/32][8]
    int32_t* tile0 = nullptr;    // [n_experts + 1]
    int32_t* rb0 = nullptr;      // [n_experts + 1]
    int32_t* rb_exp = nullptr;   // [max_rb]
    int32_t* tile_exp = nullptr; // [max_tiles]
    int32_t* nrb = nullptr;      // [2]: [0]=total_rb, [1]=total_tiles
    size_t cap_tok_x = 0, cap_tile_x = 0, cap_tile_h = 0, cap_meta_t = 0, cap_meta_rb = 0;
};

#ifdef STRATA_XMX_SG16
// Each of the eight work items stages the activations for eight tokens.
// All 128 output columns reuse the scaled activation sums for Q4_K's minimum.
using DownStage = WgLayout<T_Q4K, 8>;
ESIMD_INLINE void stage_q4k(const int8_t* h, const float* dh, int tile, int step, int lane) {
    const int at = tile * 16 + step * 4;
    const int base = (step & 1) * DownStage::STAGE;
    // Issue the four loads before consuming the first block.
    simd<int, 256> stage;
#pragma unroll
    for (int j = 0; j < 4; ++j)
        stage.select<64, 1>(64 * j) = block_load<int, 64>(reinterpret_cast<const int*>(h) + (at + j) * 64, kAl16);
    auto dx = block_load<float, 32>(dh + at * 8, kAl16);
    slm_block_store<float, 32>(base + DownStage::ASZ + lane * 128, dx, kAl16);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        simd<int, 64> a = stage.select<64, 1>(64 * j);
        slm_block_store<int, 64>(base + lane * 1024 + j * 256, a, kAl16);
        auto dot = dpas_s8(simd<uint32_t, 128>(0x01010101u), a);
        simd<float, 8> sums = dot.select<8, 16>(0);
        sums *= dx.select<8, 1>(j * 8);
        slm_block_store<float, 8>(base + DownStage::ASZ + DownStage::DSZ + lane * 128 + j * 32, sums, kAl16);
    }
}

static void q4k_down(sycl::queue& q, const DevProjWs& ws, const uint8_t* const* w, const int32_t* offsets,
                     size_t off, float* out, int groups) {
    constexpr int N = 2048, K = 512, pitch = K / 256 * blk_bytes<T_Q4K>();
    const auto props = sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<256>};
    strata::kprof::kp(&q, __FILE__, __func__, __LINE__)->parallel_for(
        sycl::nd_range<2>{{size_t(groups), N / 16}, {1, 8}}, props,
        [w, offsets, off, out, tiles = ws.tile0, first = ws.rb0, index = ws.rb_exp, count = ws.nrb,
         h = ws.hq, dh = ws.dh](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
            slm_init<DownStage::TOTAL>();
            const int block = it.get_group(0), lane = it.get_local_id(1), col = it.get_global_id(1) * 16;
            if (block >= count[0]) return;
            const int e = index[block], start = offsets[e], rows = offsets[e + 1] - start;
            const int tile = (block - first[e]) * 8, left = (rows + 7) / 8 - tile, valid = left < 8 ? left : 8;
            const int at = tiles[e] + tile;
            const auto* weights = w[e] + off;
            simd<uint32_t, 16> ro = (simd<uint32_t, 16>(0, 1) + uint32_t(col)) * uint32_t(pitch);
            simd<float, 1024> acc = 0.f;
            simd<float, 16> d = 0.f, dmin = 0.f, scale = 0.f, minimum = 0.f, unused = 0.f, unused_mw1 = 0.f;
            simd<uint32_t, 16> w0 = 0, w1 = 0, w2 = 0, w3 = 0;
            simd<uint32_t, 128> hi = 0, pair = 0, fr = 0, aux = 0;
            if (lane < valid) stage_q4k(h, dh, at + lane, 0, lane);
            barrier();
            for (int step = 0; step < 4; ++step) {
                if (lane < valid && step < 3) stage_q4k(h, dh, at + lane, step + 1, lane);
                if (!(step & 1)) load_kq_sb<T_Q4K>(weights, ro, N * pitch - 4, step / 2, d, dmin, w0, w1, w2, w3, hi);
                // Consecutive K blocks use the low and high nibbles of the same bytes.
#pragma unroll 2
                for (int j = 0; j < 4; ++j) {
                    decode_kq_ib<T_Q4K>(weights, ro, N * pitch - 4, step / 2, (step & 1) * 4 + j,
                                        d, dmin, w0, w1, w2, w3, hi, pair, fr, aux, scale, unused, minimum, unused_mw1);
                    const int base = (step & 1) * DownStage::STAGE;
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        if (i >= valid) continue;
                        const auto x = slm_block_load<int, 64>(base + i * 1024 + j * 256, kAl16);
                        const int p = base + DownStage::ASZ + i * 128 + j * 32;
                        const auto dx = slm_block_load<float, 8>(p, kAl16);
                        const auto sums = slm_block_load<float, 8>(p + DownStage::DSZ, kAl16);
#ifdef STRATA_Q4_LITE
                        simd<float, 128> dots = dpas_s8(fr, x);
#else
                        simd<float, 128> dots = dpas_s8_f32(fr, x);
#endif
#pragma unroll
                        for (int r = 0; r < 8; ++r)
                            acc.select<16, 1>(i * 128 + r * 16) +=
                                dots.select<16, 1>(r * 16) * (scale * float(dx[r])) - minimum * float(sums[r]);
                    }
                }
                barrier();
            }
            // The output surface ends at the expert's last row, including partial tiles.
#pragma unroll
            for (int i = 0; i < 8; ++i)
                if (i < valid)
                    store_2d<float, 16, 8>(out + size_t(start) * N, N * 4 - 1, rows - 1, N * 4 - 1, col,
                                           (tile + i) * 8, simd<float, 128>(acc.select<128, 1>(i * 128)));
        });
}
#endif

static bool ensure_dev_ws(sycl::queue& q, int n_experts, int n_tokens, int max_tiles, int max_rb,
                          int K, int n_ff, DevProjWs& out) {
    static std::mutex mu;
    static std::unordered_map<sycl::device, DevProjWs> per_dev;
    std::lock_guard<std::mutex> lk(mu);
    DevProjWs& ws = per_dev[q.get_device()];
    const size_t need_tok = static_cast<size_t>(n_tokens) * K;
    const size_t need_tx = static_cast<size_t>(max_tiles) * 8u * K;
    const size_t need_th = static_cast<size_t>(max_tiles) * 8u * n_ff;
    const size_t need_mt = static_cast<size_t>(max_tiles) + 64u;
    const size_t need_mrb = static_cast<size_t>(max_rb) + 64u;
    if (need_tok > ws.cap_tok_x || need_tx > ws.cap_tile_x || need_th > ws.cap_tile_h ||
        need_mt > ws.cap_meta_t || need_mrb > ws.cap_meta_rb) {
        q.wait();
        auto fr = [&](auto*& p) { if (p) { sycl::free(p, q); p = nullptr; } };
        fr(ws.xq_tok); fr(ws.dx_tok); fr(ws.xq); fr(ws.dx); fr(ws.hq); fr(ws.dh);
        fr(ws.tile0); fr(ws.rb0); fr(ws.rb_exp); fr(ws.tile_exp); fr(ws.nrb);
        ws.cap_tok_x = std::max(need_tok, ws.cap_tok_x + ws.cap_tok_x / 4);
        ws.cap_tile_x = std::max(need_tx, ws.cap_tile_x + ws.cap_tile_x / 4);
        ws.cap_tile_h = std::max(need_th, ws.cap_tile_h + ws.cap_tile_h / 4);
        ws.cap_meta_t = std::max(need_mt, ws.cap_meta_t + ws.cap_meta_t / 4);
        ws.cap_meta_rb = std::max(need_mrb, ws.cap_meta_rb + ws.cap_meta_rb / 4);
        ws.xq_tok = sycl::malloc_device<int8_t>(ws.cap_tok_x, q);
        ws.dx_tok = sycl::malloc_device<float>(ws.cap_tok_x / 32u + 64u, q);
        ws.xq = sycl::malloc_device<int8_t>(ws.cap_tile_x, q);
        ws.dx = sycl::malloc_device<float>(ws.cap_tile_x / 32u + 64u, q);
        ws.hq = sycl::malloc_device<int8_t>(ws.cap_tile_h, q);
        ws.dh = sycl::malloc_device<float>(ws.cap_tile_h / 32u + 64u, q);
        ws.tile0 = sycl::malloc_device<int32_t>(static_cast<size_t>(std::max(n_experts, 512)) + 16u, q);
        ws.rb0 = sycl::malloc_device<int32_t>(static_cast<size_t>(std::max(n_experts, 512)) + 16u, q);
        ws.rb_exp = sycl::malloc_device<int32_t>(ws.cap_meta_rb, q);
        ws.tile_exp = sycl::malloc_device<int32_t>(ws.cap_meta_t, q);
        ws.nrb = sycl::malloc_device<int32_t>(4, q);
        if (!ws.xq_tok || !ws.dx_tok || !ws.xq || !ws.dx || !ws.hq || !ws.dh ||
            !ws.tile0 || !ws.rb0 || !ws.rb_exp || !ws.tile_exp || !ws.nrb) {
            fr(ws.xq_tok); fr(ws.dx_tok); fr(ws.xq); fr(ws.dx); fr(ws.hq); fr(ws.dh);
            fr(ws.tile0); fr(ws.rb0); fr(ws.rb_exp); fr(ws.tile_exp); fr(ws.nrb);
            ws.cap_tok_x = ws.cap_tile_x = ws.cap_tile_h = ws.cap_meta_t = ws.cap_meta_rb = 0;
            return false;
        }
    }
    out = ws;
    return true;
}

bool device_project_all(int gu_type, int d_type,
                        const uint8_t* const* weights_dev, const int32_t* offsets_dev, const int32_t* tokens_dev,
                        int n_experts, int n_tokens, int n_entries,
                        size_t up_off, size_t down_off, int n_embd, int n_ff,
                        const float* mixed_f32, float* gu_f32, float* dm_f32, void* stream, bool fuse) {
    if (n_experts <= 0 || n_tokens <= 0 || n_entries <= 0 || !weights_dev || !offsets_dev || !tokens_dev) return false;
    if ((n_embd % 256) != 0 || (n_ff % 256) != 0 || (up_off & 3) != 0 || (down_off & 3) != 0) return false;
    auto ok_gu = [&](int t) {
        return t == T_Q4K || t == T_Q5K || t == T_Q6K || t == T_IQ4XS || t == T_Q8_0 || t == T_Q5_1 ||
               t == T_IQ3S || t == T_IQ3XXS || t == T_IQ2S ||
               (kq_i8_enabled() && (t == T_Q2K || t == T_Q3K || t == T_Q2_0));
    };
    auto ok_dn = [&](int t) {
        return t == T_Q4K || t == T_Q5K || t == T_Q6K || t == T_IQ4XS || t == T_Q8_0 || t == T_Q5_1 ||
               t == T_IQ4NL || t == T_Q2_0 ||
               (kq_i8_enabled() && (t == T_Q2K || t == T_Q3K));
    };
    if (!ok_gu(gu_type) || !ok_dn(d_type)) return false;

    sycl::queue& q = *strata::q_of(stream);
    const int avg_rows = n_entries / std::max(1, n_experts);
    const bool cap_mt4 = (gu_type == T_Q2K || gu_type == T_Q3K || d_type == T_Q2K || d_type == T_Q3K);
    const int mt = (avg_rows <= 16) ? 2 : ((avg_rows <= 32 || cap_mt4) ? 4 : 8);
    const int max_tiles = (n_entries + 7) / 8 + n_experts;
    const int max_rb = (max_tiles + mt - 1) / mt + n_experts;
    DevProjWs ws{};
    if (!ensure_dev_ws(q, n_experts, n_tokens, max_tiles, max_rb, n_embd, n_ff, ws)) return false;

    // Only resident Qwen4 on Battlemage uses this path. Keep short windows,
    // non-work-group kernels and the debug modes on the existing implementation.
    auto ok_fused = [&](int t) {
        return t == T_IQ4XS || t == T_Q4K || (kq_i8_enabled() && t == T_Q2_0);
    };
    const bool fused = strata::core::kCompiledGeometry.n_embd == 2048 &&
                       fuse && n_experts == 256 && n_embd == 2048 && n_ff == 512 && mt == 8 &&
                       ok_fused(gu_type) && ok_fused(d_type) &&
                       wg_for() && !dbg_flags() && battlemage(stream);

    // Build the expert lookup for each eight-row tile and each group of MT tiles.
    {
        int32_t* tile0 = ws.tile0;
        int32_t* rb0 = ws.rb0;
        int32_t* rb_exp = ws.rb_exp;
        int32_t* tile_exp = ws.tile_exp;
        int32_t* nrb = ws.nrb;
        strata::kprof::kp(&q, __FILE__, "esimd_dev_layout", __LINE__)->submit([&](sycl::handler& h) {
            if (fused) {
                h.parallel_for(sycl::nd_range<1>{256, 256}, [=](sycl::nd_item<1> it) {
                    const int e = int(it.get_local_linear_id());
                    const int tiles = (offsets_dev[e + 1] - offsets_dev[e] + 7) / 8;
                    const int blocks = (tiles + mt - 1) / mt;
                    const int t = sycl::exclusive_scan_over_group(it.get_group(), tiles, sycl::plus<int>{});
                    const int b = sycl::exclusive_scan_over_group(it.get_group(), blocks, sycl::plus<int>{});
                    tile0[e] = t;
                    rb0[e] = b;
                    if (e == 255) {
                        nrb[0] = rb0[256] = b + blocks;
                        nrb[1] = tile0[256] = t + tiles;
                    }
                    for (int i = 0; i < tiles; ++i) tile_exp[t + i] = e;
                    for (int i = 0; i < blocks; ++i) rb_exp[b + i] = e;
                });
                return;
            }
            h.parallel_for<DevLayoutTag>(sycl::range<1>(1), [=](sycl::id<1>) SYCL_ESIMD_KERNEL {
                int tl = 0, rb = 0;
                for (int e = 0; e < n_experts; ++e) {
                    const int c = offsets_dev[e + 1] - offsets_dev[e];
                    tile0[e] = tl;
                    rb0[e] = rb;
                    if (c > 0) {
                        const int ntl = (c + 7) >> 3;
                        const int n_rb = (ntl + mt - 1) / mt;
                        for (int k = 0; k < ntl; ++k) tile_exp[tl + k] = e;
                        for (int k = 0; k < n_rb; ++k) rb_exp[rb + k] = e;
                        tl += ntl;
                        rb += n_rb;
                    }
                }
                tile0[n_experts] = tl;
                rb0[n_experts] = rb;
                nrb[0] = rb;
                nrb[1] = tl;
            });
        });
    }

    // 2. Quantize T unique input tokens ONCE (mixed_f32 -> xq_tok, dx_tok)
    const int nkb_in = n_embd / 32;
    {
        uint32_t* xq_u32 = reinterpret_cast<uint32_t*>(ws.xq_tok);
        float* dx_tok = ws.dx_tok;
#ifdef STRATA_Q4_LITE
        if (fused && gu_type == T_IQ4XS && d_type == T_Q4K) {
            strata::kprof::kp(&q, __FILE__, "qwen4_quant_tok4", __LINE__)->submit([&](sycl::handler& h) {
                h.parallel_for<Qwen4QuantTok4>(sycl::range<2>{size_t(n_tokens), 16},
                    [=](sycl::id<2> id) SYCL_ESIMD_KERNEL {
                        const size_t start = id[0] * 64 + id[1] * 4;
                        simd<float, 4> scales;
                        simd<uint32_t, 32> packed;
#pragma unroll
                        for (int k = 0; k < 4; ++k) {
                            auto x = block_load<float, 32>(mixed_f32 + (start + k) * 32);
                            const float amax = hmax<float>(abs(x));
                            scales[k] = amax / 127.f;
                            const float inv = amax > 0.f ? 127.f / amax : 0.f;
                            simd<float, 32> y = x * inv;
                            simd<float, 32> adj = 0.5f;
                            adj.merge(simd<float, 32>(-0.5f), y < 0.f);
                            simd<int8_t, 32> codes = convert<int8_t>(convert<int>(y + adj));
                            packed.template select<8, 1>(8 * k) = codes.template bit_cast_view<uint32_t>();
                        }
                        block_store<uint32_t, 32>(xq_u32 + start * 8, packed);
                        block_store<float, 4>(dx_tok + start, scales);
                    });
            });
        } else
#endif
        strata::kprof::kp(&q, __FILE__, "esimd_dev_quant_tok", __LINE__)->submit([&](sycl::handler& h) {
            h.parallel_for<DevQuantTokTag>(
                sycl::range<2>(static_cast<size_t>(n_tokens), static_cast<size_t>(nkb_in)),
                [=](sycl::id<2> id) SYCL_ESIMD_KERNEL {
                    const int t = static_cast<int>(id[0]);
                    const int kb = static_cast<int>(id[1]);
                    simd<float, 32> x = block_load<float, 32>(mixed_f32 + static_cast<size_t>(t) * n_embd + kb * 32);
                    const float amax = hmax<float>(abs(x));
                    const float dd = amax / 127.f;
                    const float id127 = amax > 0.f ? 127.f / amax : 0.f;
                    simd<float, 32> y = x * id127;
                    simd<float, 32> adj = 0.5f;
                    adj.merge(simd<float, 32>(-0.5f), y < 0.f);
                    simd<int, 32> qi = convert<int>(y + adj);
                    simd<int8_t, 32> q8 = convert<int8_t>(qi);
                    block_store<uint32_t, 8>(xq_u32 + (static_cast<size_t>(t) * nkb_in + kb) * 8,
                                             q8.template bit_cast_view<uint32_t>());
                    dx_tok[static_cast<size_t>(t) * nkb_in + kb] = dd;
                });
        });
    }

    // 3. Gather & pack quantized token blocks into padded 8-row DPAS A-tiles across all active tiles
    {
        const uint32_t* xq_tok = reinterpret_cast<const uint32_t*>(ws.xq_tok);
        const float* dx_tok = ws.dx_tok;
        uint32_t* xq_dst = reinterpret_cast<uint32_t*>(ws.xq);
        float* dx_dst = ws.dx;
        const int32_t* tile0 = ws.tile0;
        const int32_t* tile_exp = ws.tile_exp;
        const int32_t* nrb = ws.nrb;
#ifdef STRATA_Q4_LITE
        if (fused && gu_type == T_IQ4XS && d_type == T_Q4K) {
            // Four consecutive K blocks share the same eight source row IDs.
            // Transpose in registers so the DPAS input layout and padding stay identical.
            strata::kprof::kp(&q, __FILE__, "qwen4_pack_tiles4", __LINE__)->submit([&](sycl::handler& h) {
                h.parallel_for<Qwen4PackTile4>(sycl::range<2>{size_t(max_tiles), 16},
                    [=](sycl::id<2> id) SYCL_ESIMD_KERNEL {
                        const int tile = int(id[0]);
                        if (tile >= nrb[1]) return;
                        const int e = tile_exp[tile], first = offsets_dev[e] + (tile - tile0[e]) * 8;
                        const int stop = offsets_dev[e + 1], kb = int(id[1]) * 4;
                        simd<uint32_t, 4 * 64> codes = 0u;
                        simd<float, 4 * 8> scales = 0.f;
#pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            if (first + j < stop) {
                                const size_t start = size_t(tokens_dev[first + j]) * 64 + kb;
                                auto line = block_load<uint32_t, 32>(xq_tok + start * 8);
                                auto factors = block_load<float, 4>(dx_tok + start);
#pragma unroll
                                for (int k = 0; k < 4; ++k) {
                                    codes.template select<8, 1>(64 * k + 8 * j) = line.template select<8, 1>(k * 8);
                                    scales[8 * k + j] = factors[k];
                                }
                            }
                        }
                        const size_t dst = size_t(tile) * 64 + kb;
#pragma unroll
                        for (int k = 0; k < 4; ++k)
                            block_store<uint32_t, 64>(xq_dst + (dst + k) * 64, codes.template select<64, 1>(k * 64));
                        block_store<float, 32>(dx_dst + dst * 8, scales);
                    });
            });
        } else
#endif
        strata::kprof::kp(&q, __FILE__, "esimd_dev_pack_tiles", __LINE__)->submit([&](sycl::handler& h) {
            h.parallel_for<DevPackTileTag>(
                sycl::range<2>(static_cast<size_t>(max_tiles), static_cast<size_t>(nkb_in)),
                [=](sycl::id<2> id) SYCL_ESIMD_KERNEL {
                    const int T = static_cast<int>(id[0]);
                    if (T >= nrb[1]) return;
                    const int kb = static_cast<int>(id[1]);
                    const int e = tile_exp[T];
                    const int r0e = offsets_dev[e];
                    const int cnt = offsets_dev[e + 1] - r0e;
                    const int t0e = tile0[e];
                    simd<float, 8> dxv = 0.f;
                    simd<uint32_t, 64> qall = 0u;
#pragma unroll
                    for (int r = 0; r < 8; ++r) {
                        const int rl = (T - t0e) * 8 + r;
                        if (rl < cnt) {
                            const int tok = tokens_dev[r0e + rl];
                            qall.template select<8, 1>(r * 8) =
                                block_load<uint32_t, 8>(xq_tok + (static_cast<size_t>(tok) * nkb_in + kb) * 8);
                            dxv[r] = dx_tok[static_cast<size_t>(tok) * nkb_in + kb];
                        }
                    }
                    block_store<uint32_t, 64>(xq_dst + (static_cast<size_t>(T) * nkb_in + kb) * 64, qall);
                    block_store<float, 8>(dx_dst + (static_cast<size_t>(T) * nkb_in + kb) * 8, dxv);
                });
        });
    }

    // 4. Gate and up projections across all experts.
    {
        GArgs a{};
        a.sec_off = static_cast<uint32_t>(up_off);
        a.Xq = ws.xq;
        a.dx = ws.dx;
        a.Y = gu_f32;
        a.tab = tables(q);
        a.ntiles = 2 * n_ff / 16;
        a.nkb = nkb_in;
        a.rowb = (n_embd / block_vals_of(gu_type)) * block_bytes_of(gu_type);
        a.lim = static_cast<uint32_t>(up_off + static_cast<size_t>(n_ff) * static_cast<size_t>(a.rowb)) - 4u;
        a.ldy = 2 * n_ff;
        a.dbg = dbg_flags();
        a.dev_weights = weights_dev;
        a.dev_offsets = offsets_dev;
        a.dev_tile0 = ws.tile0;
        a.dev_rb0 = ws.rb0;
        a.dev_rb_exp = ws.rb_exp;
        a.dev_nrb = ws.nrb;
        const bool use_wg = (wg_for() || gu_type == T_Q3K) && gu_type != T_IQ2S && a.nkb % 4 == 0 && a.ntiles % WGT == 0;
        if (fused) {
            static std::once_flag announce;
            std::call_once(announce, [] {
                if (std::getenv("STRATA_TRACE"))
                    std::fputs("strata trace: Qwen4 resident GGUF INT8 gate/up with fused SwiGLU and hidden quantization\n", stderr);
            });
            auto* packed = reinterpret_cast<uint32_t*>(ws.hq);
            if (gu_type == T_IQ4XS) launch_gu_wg<T_IQ4XS, 8, 256, true>(q, a, max_rb, packed, ws.dh);
            else if (gu_type == T_Q2_0) launch_gu_wg<T_Q2_0, 8, 256, true>(q, a, max_rb, packed, ws.dh);
            else launch_gu_wg<T_Q4K, 8, 256, true>(q, a, max_rb, packed, ws.dh);
        } else dispatch_mt(mt, [&](auto mtc) {
            constexpr int MT = decltype(mtc)::value;
            if (use_wg) {
                if (gu_type == T_IQ3S) launch_gu_wg<T_IQ3S, MT, 256>(q, a, max_rb);
                else if (gu_type == T_IQ3XXS) launch_gu_wg<T_IQ3XXS, MT, 256>(q, a, max_rb);
                else if (gu_type == T_IQ2S) launch_gu<T_IQ2S, MT, 256>(q, a, max_rb);
                else if constexpr (strata::core::kCompiledGeometry.n_embd != 2560) {
                    if (gu_type == T_Q2K) { if constexpr (MT <= 4) launch_gu_wg<T_Q2K, MT, 256>(q, a, max_rb); }
                    else if (gu_type == T_Q3K) { if constexpr (MT <= 4) launch_gu_wg<T_Q3K, MT, 256>(q, a, max_rb); }
                    else if (gu_type == T_Q2_0) launch_gu_wg<T_Q2_0, MT, 256>(q, a, max_rb);
                    else if (gu_type == T_Q4K) launch_gu_wg<T_Q4K, MT, 256>(q, a, max_rb);
                    else if (gu_type == T_Q5K) launch_gu_wg<T_Q5K, MT, 256>(q, a, max_rb);
                    else if (gu_type == T_Q6K) launch_gu_wg<T_Q6K, MT, 256>(q, a, max_rb);
                    else if (gu_type == T_IQ4XS) launch_gu_wg<T_IQ4XS, MT, 256>(q, a, max_rb);
                    else if (gu_type == T_Q8_0) launch_gu_wg<T_Q8_0, MT, 256>(q, a, max_rb);
                    else if (gu_type == T_Q5_1) launch_gu_wg<T_Q5_1, MT, 256>(q, a, max_rb);
                }
            } else {
                if (gu_type == T_IQ3S) launch_gu<T_IQ3S, MT, 256>(q, a, max_rb);
                else if (gu_type == T_IQ3XXS) launch_gu<T_IQ3XXS, MT, 256>(q, a, max_rb);
                else if (gu_type == T_IQ2S) launch_gu<T_IQ2S, MT, 256>(q, a, max_rb);
                else if constexpr (strata::core::kCompiledGeometry.n_embd != 2560) {
                    if (gu_type == T_Q2K) { if constexpr (MT <= 4) launch_gu<T_Q2K, MT, 256>(q, a, max_rb); }
                    else if (gu_type == T_Q2_0) launch_gu<T_Q2_0, MT, 256>(q, a, max_rb);
                    else if (gu_type == T_Q4K) launch_gu<T_Q4K, MT, 256>(q, a, max_rb);
                    else if (gu_type == T_Q5K) launch_gu<T_Q5K, MT, 256>(q, a, max_rb);
                    else if (gu_type == T_Q6K) launch_gu<T_Q6K, MT, 256>(q, a, max_rb);
                    else if (gu_type == T_IQ4XS) launch_gu<T_IQ4XS, MT, 256>(q, a, max_rb);
                    else if (gu_type == T_Q8_0) launch_gu<T_Q8_0, MT, 256>(q, a, max_rb);
                    else if (gu_type == T_Q5_1) launch_gu<T_Q5_1, MT, 256>(q, a, max_rb);
                }
            }
        });
    }

    // 5. The fused gate kernel has already written the quantized hidden tiles.
    const int nkb_ff = n_ff / 32;
    if (!fused) {
        uint32_t* hd = reinterpret_cast<uint32_t*>(ws.hq);
        float* dh = ws.dh;
        const int32_t* tile0 = ws.tile0;
        const int32_t* tile_exp = ws.tile_exp;
        const int32_t* nrb = ws.nrb;
        const int ld_gu = 2 * n_ff;
        strata::kprof::kp(&q, __FILE__, "esimd_dev_swiglu", __LINE__)->submit([&](sycl::handler& h) {
            h.parallel_for<DevSwigluTag>(
                sycl::range<2>(static_cast<size_t>(max_tiles), static_cast<size_t>(nkb_ff)),
                [=](sycl::id<2> id) SYCL_ESIMD_KERNEL {
                    const int T = static_cast<int>(id[0]);
                    if (T >= nrb[1]) return;
                    const int kb = static_cast<int>(id[1]);
                    const int e = tile_exp[T];
                    const int r0e = offsets_dev[e];
                    const int cnt = offsets_dev[e + 1] - r0e;
                    const int t0e = tile0[e];
                    simd<float, 8> dxv = 0.f;
                    simd<uint32_t, 64> qall = 0u;
#pragma unroll
                    for (int r = 0; r < 8; ++r) {
                        const int rl = (T - t0e) * 8 + r;
                        if (rl < cnt) {
                            simd<float, 64> v = block_load<float, 64>(gu_f32 + static_cast<size_t>(r0e + rl) * ld_gu + kb * 64);
                            simd<float, 32> g = v.template select<32, 2>(0);
                            simd<float, 32> u = v.template select<32, 2>(1);
                            simd<float, 32> x = g * u / (1.f + exp(-g));
                            float dd;
                            qall.template select<8, 1>(r * 8) = quantize_hidden(x, dd);
                            dxv[r] = dd;
                        }
                    }
                    block_store<uint32_t, 64>(hd + (static_cast<size_t>(T) * nkb_ff + kb) * 64, qall);
                    block_store<float, 8>(dh + (static_cast<size_t>(T) * nkb_ff + kb) * 8, dxv);
                });
        });
    }

    // 6. Single-launch Down across ALL experts using proven 0-spill launch_dn_wg
    {
#ifdef STRATA_XMX_SG16
        if (d_type == T_Q4K && n_embd == 2048 && n_ff == 512 && n_experts == 256 && mt == 8 &&
            n_entries == int64_t(n_tokens) * 8 && dm_f32 && !(reinterpret_cast<uintptr_t>(dm_f32) & 63) &&
            wg_for() && !dbg_flags() && q.is_in_order() && qwen4_bmg::prompt_xmx() && qwen4_bmg::supported(q.get_device())) {
            static std::once_flag log;
            std::call_once(log, [] { std::fputs("strata prefill: Q4_K tiled INT8 down active\n", stderr); });
            q4k_down(q, ws, weights_dev, offsets_dev, down_off, dm_f32, max_rb);
            return true;
        }
#endif
        GArgs a{};
        a.sec_off = static_cast<uint32_t>(down_off);
        a.Xq = ws.hq;
        a.dx = ws.dh;
        a.Y = dm_f32;
        a.tab = tables(q);
        a.ntiles = n_embd / 16;
        a.nkb = nkb_ff;
        a.rowb = (n_ff / block_vals_of(d_type)) * block_bytes_of(d_type);
        a.lim = static_cast<uint32_t>(down_off + static_cast<size_t>(n_embd) * static_cast<size_t>(a.rowb)) - 4u;
        a.ldy = n_embd;
        a.dbg = dbg_flags();
        a.dev_weights = weights_dev;
        a.dev_offsets = offsets_dev;
        a.dev_tile0 = ws.tile0;
        a.dev_rb0 = ws.rb0;
        a.dev_rb_exp = ws.rb_exp;
        a.dev_nrb = ws.nrb;
        const bool use_wg = (wg_for() || d_type == T_Q3K) && a.nkb % 4 == 0 && a.ntiles % WGT == 0;
        if (fused) {
            if (d_type == T_IQ4XS) launch_dn_wg<T_IQ4XS, 8, 256, true>(q, a, max_rb);
            else if (d_type == T_Q2_0) launch_dn_wg<T_Q2_0, 8, 256, true>(q, a, max_rb);
            else launch_dn_wg<T_Q4K, 8, 256, true>(q, a, max_rb);
        } else dispatch_mt(mt, [&](auto mtc) {
            constexpr int MT = decltype(mtc)::value;
            if (use_wg) {
                if (d_type == T_IQ4NL) launch_dn_wg<T_IQ4NL, MT, 256>(q, a, max_rb);
                else if (d_type == T_Q2_0) launch_dn_wg<T_Q2_0, MT, 256>(q, a, max_rb);
                else if constexpr (strata::core::kCompiledGeometry.n_embd != 2560) {
                    if (d_type == T_Q2K) { if constexpr (MT <= 4) launch_dn_wg<T_Q2K, MT, 256>(q, a, max_rb); }
                    else if (d_type == T_Q3K) { if constexpr (MT <= 4) launch_dn_wg<T_Q3K, MT, 256>(q, a, max_rb); }
                    else if (d_type == T_Q4K) launch_dn_wg<T_Q4K, MT, 256>(q, a, max_rb);
                    else if (d_type == T_Q5K) launch_dn_wg<T_Q5K, MT, 256>(q, a, max_rb);
                    else if (d_type == T_Q6K) launch_dn_wg<T_Q6K, MT, 256>(q, a, max_rb);
                    else if (d_type == T_IQ4XS) launch_dn_wg<T_IQ4XS, MT, 256>(q, a, max_rb);
                    else if (d_type == T_Q8_0) launch_dn_wg<T_Q8_0, MT, 256>(q, a, max_rb);
                    else if (d_type == T_Q5_1) launch_dn_wg<T_Q5_1, MT, 256>(q, a, max_rb);
                }
            } else {
                if (d_type == T_IQ4NL) launch_dn<T_IQ4NL, MT, 256>(q, a, max_rb);
                else if (d_type == T_Q2_0) launch_dn<T_Q2_0, MT, 256>(q, a, max_rb);
                else if constexpr (strata::core::kCompiledGeometry.n_embd != 2560) {
                    if (d_type == T_Q2K) { if constexpr (MT <= 4) launch_dn<T_Q2K, MT, 256>(q, a, max_rb); }
                    else if (d_type == T_Q4K) launch_dn<T_Q4K, MT, 256>(q, a, max_rb);
                    else if (d_type == T_Q5K) launch_dn<T_Q5K, MT, 256>(q, a, max_rb);
                    else if (d_type == T_Q6K) launch_dn<T_Q6K, MT, 256>(q, a, max_rb);
                    else if (d_type == T_IQ4XS) launch_dn<T_IQ4XS, MT, 256>(q, a, max_rb);
                    else if (d_type == T_Q8_0) launch_dn<T_Q8_0, MT, 256>(q, a, max_rb);
                    else if (d_type == T_Q5_1) launch_dn<T_Q5_1, MT, 256>(q, a, max_rb);
                }
            }
        });
    }
    return true;
}

}  // namespace strata::prefill::i8
#endif  // STRATA_I8_NO_ESIMD
