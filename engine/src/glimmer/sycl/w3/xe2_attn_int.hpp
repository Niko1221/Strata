// SPDX-License-Identifier: MIT
// xe2_attn_int.hpp - split-KV softmax attention on Xe2 (bmg-g21, bmg-g31) with integer matrix instructions for keys and for values.  One kernel for prefill and decode.
//
//   y[t][h] = sum_c softmax_c(scale * q[t][h] . K[g][c]) * V[g][c]        g = the KV head of head h; c = the cells token t may see, one range [lo, hi) per token
//
// Arguments, lanes and the merge of a split context are those of xe2_attn.hpp (AttnArgs, Lanes): a query row is a SIMD lane, 16 lanes are a lane tile, a work-group
// takes L lane tiles and a range of cells.  The cell format Kv (xe2_kv_q4_0.hpp) gives scales and operands of a tile of 32 cells.
//
// 64 threads per work-group.  A round is 2048 / L cells:
//   1. a thread takes one lane tile and one tile of cells: scores, p * m relative to the largest one as 16-bit integers, and the sum of p, all to SLM               barrier
//   2. a thread takes one lane tile and 32 dimensions: sum p * V over its share of the round's tiles; the sums stay in registers                                 barrier
// Scores.  Queries are 16-bit integers with one scale per 32 dimensions, as a signed high and an unsigned low byte: two dpas.8x8 per 8 cells.  Keys are -8 .. 7, so the
//   result stays below 2^22 if the sum of the 32 magnitudes is at most 2^19.  Only blocks of nearly equal magnitudes have to give up a part of the 16 bits for that.
//   Below 2^22 an accumulator that starts at the bits of 1.5 * 2^23 reads as an exact float, and no conversion is needed.
// m is the largest V scale of a cell.  Without it, a token that draws nearly all attention but has tiny values would take the precision of all others in its tile.
//   It costs little: log2(m) is where the sum of a score starts.  The scales of a cell are divided by its m again when they meet p * m.
// Values.  p times the scale of its V block is a 16-bit integer relative to the largest one possible in the tile, again a high and a low byte, so V is the activation
//   operand as it lies in memory.  An fp16 matrix instruction covers 16 cells, an int8 one 32: a 16-bit integer costs as much as one fp16 number and is more accurate.
// Each thread of step 2 keeps its own reference exponent and rescales its sums when a larger score comes along, so the group never has to agree on one.
// Mode::fast: 8-bit queries and 8-bit p * scale, one matrix instruction each instead of two.
#pragma once
#include "xe2_attn.hpp"
#include "xe2_kv_q4_0.hpp"

namespace strata::xe2 {

/// largest number of lane tiles whose queries fit into shared local memory beside the probabilities
constexpr int max_lane_tiles(int D) { return D <= 128 ? 8 : D <= 256 ? 4 : 2; }

/// PF: where step 1 prefetches the V tiles of step 2 to, and step 2 the K tiles of the next round.  L2, because K and V of a round do not always fit into L1 (147 KB for D = 256,
/// L = 4).  Few lanes wait for memory most of the time and keep it busy anyway: no prefetch.
template <int D_, int L_, Mode M_, Prefetch PF_ = (L_ >= 4 ? Prefetch::L2 : Prefetch::None)> struct IntCfg {
    static constexpr int D = D_, L = L_, W = 64, B = D / 32;    // B: blocks of 32 dimensions
    static constexpr Mode mode = M_;
    static constexpr bool Q16 = M_ == Mode::exact;              // two bytes per query value and per p * scale, or one
    static constexpr Prefetch PF = PF_;
    static constexpr int NB = W / L, CR = 32 * NB;              // tiles and cells per round
    static constexpr int VT = L * B, S = W / VT;                // value tasks, and threads that share one of them
    static_assert(D % 32 == 0 && W % L == 0 && L <= max_lane_tiles(D) && W % VT == 0 && S >= 2);
    // shared local memory
    static constexpr int QS = Q16 ? 1024 : 512, QB = B * (QS + 64);                      // queries of one lane tile: 32 dimensions, all of them with scales
    static constexpr int P = 0, META = P + W * 1024, MAG = META + W * 128, QRY = MAG + NB * 128, WIN = QRY + L * QB, CNT = WIN + L * 16, SLM = CNT + 64;
    static_assert(SLM <= 128 * 1024, "at most 128 KiB of shared local memory");
};

// ---------------------------------------------------------------------------------------------------- step 0: queries of 16 lanes x 32 dimensions -> DPAS weights in SLM
template <class C> XE2_FN void int_pack_queries(const AttnArgs& a, int g, int tile, int lt, int b) {
    es::simd<float, 512> x; es::simd<float, 16> used(0.0f);
    {   // all loads first: a thread that waited for each lane in turn would wait 16 times
        Lanes n(a, tile);
        const float* q0 = a.q + ((size_t) n.token * a.H + g * n.hg + n.head) * C::D + b * 32;                                // lane 0 is always in use
        urange<16>([&](auto i) XE2_LAMBDA {
            const bool on = n.tok() >= 0;
            const float* p = on ? a.q + ((size_t) n.token * a.H + g * n.hg + n.head) * C::D + b * 32 : q0;
            x.template select<32, 1>(32 * i) = ld_cached<float, 32>(reinterpret_cast<const uint8_t*>(p));
            used.template select<1, 1>(i) = on ? 1.0f : 0.0f;
            n.step();
        });
    }
    es::simd<uint32_t, C::QS / 4> w;                            // [8 x 4 dimensions][lane]: high bytes, then low bytes; or the 8-bit values
    es::simd<float, 16> dq;
    constexpr float top = C::Q16 ? 32767.0f : 127.0f;
    const float qs = a.scale * 1.44269504f;                     // scores in powers of two
    urange<16>([&](auto i) XE2_LAMBDA {
        es::simd<float, 32> v = x.template select<32, 1>(32 * i);
        es::simd<float, 32> mag = es::abs(v);
        const float amax = es::hmax<float>(mag), on = used[i];
        es::simd<float, 1> d(amax * (1.0f / top)), id(0.0f);
        if constexpr (C::Q16) {                                 // the sum of the magnitudes: at most 2^19 with all rounding errors
            es::simd<float, 16> a = es::simd<float, 16>(mag.template select<16, 1>(0)) + es::simd<float, 16>(mag.template select<16, 1>(16));
            es::simd<float, 8> e = es::simd<float, 8>(a.template select<8, 1>(0)) + es::simd<float, 8>(a.template select<8, 1>(8));
            es::simd<float, 4> f = es::simd<float, 4>(e.template select<4, 1>(0)) + es::simd<float, 4>(e.template select<4, 1>(4));
            const float all = ((float) f[0] + (float) f[1] + (float) f[2] + (float) f[3]) * (1.0f / 524200.0f), one = d[0];
            d = all > one ? all : one;
        }
        if (amax * on > 1e-30f) id = es::inv(d); else d = 0.0f;
        es::simd<int, 32> q = es::rnde<float>(es::simd<float, 32>(v * (float) id[0]));
        if constexpr (C::Q16) {
            es::simd<int8_t, 32> hi = es::simd<int, 32>(q >> 8); es::simd<uint8_t, 32> lo = es::simd<int, 32>(q & 255);
            w.template select<8, 16>(i) = hi.template bit_cast_view<uint32_t>();
            w.template select<8, 16>(128 + i) = lo.template bit_cast_view<uint32_t>();
        } else {
            es::simd<int8_t, 32> qb = q;
            w.template select<8, 16>(i) = qb.template bit_cast_view<uint32_t>();
        }
        dq.template select<1, 1>(i) = es::simd<float, 1>(d * qs);
    });
    const uint32_t at = C::QRY + lt * C::QB;
    slm_put<C::QS / 4>(at + b * C::QS, w);
    slm_put_f32<16>(at + C::B * C::QS + b * 64, dq);
}

/// what the lanes of a lane tile may see.  Unused lanes see everything, so they never cause masking.
XE2_FN Windows<1> int_windows(const AttnArgs& a, int tile) {
    Windows<1> w; w.first = 0x7FFFFFFF; w.last = 0; w.lo_max = 0; w.hi_min = 0x7FFFFFFF;
    es::simd<uint32_t, 16> at(0u); es::simd<int, 16> used(0); es::simd<int, 32> r;
    Lanes n(a, tile);
    urange<16>([&](auto i) XE2_LAMBDA { const bool on = n.tok() >= 0; at.template select<1, 1>(i) = on ? (uint32_t) n.token * 8u : 0u; used.template select<1, 1>(i) = on ? 1 : 0; n.step(); });
    es::simd<uint32_t, 32> raw = ld_lookup<16, 2>(reinterpret_cast<const uint8_t*>(a.win), at);                                 // one message for all lanes
    r = raw.template bit_cast_view<int>();
    w.lo = 0; w.hi = 0x7FFFFFFF;
    w.lo.merge(r.template select<16, 1>(0), used > 0); w.hi.merge(r.template select<16, 1>(16), used > 0);
    urange<16>([&](auto i) XE2_LAMBDA {
        const int lo = w.lo[i], hi = w.hi[i], on = used[i];
        w.lo_max = lo > w.lo_max ? lo : w.lo_max; w.hi_min = hi < w.hi_min ? hi : w.hi_min;
        if (on && lo < hi) { w.first = lo < w.first ? lo : w.first; w.last = hi > w.last ? hi : w.last; }
    });
    return w;
}

// ---------------------------------------------------------------------------------------------------- step 1: scores [cell][lane] of a tile of 32 cells
/// scores in powers of two, plus log2(m), where m is the largest V scale of the cell (values: the V tile of the same cells).
/// 1 / m and the largest m go to `sizes` in SLM: 32 floats and one more.  They are needed after the loop only, and the loop needs every register: with them in registers
/// Intel's compilers up to ocloc 26.31 put 256 bytes into scratch memory.
template <class Kv, class C> XE2_FN void int_scores(es::simd<float, 512>& s, const uint8_t* tile, const uint8_t* values, int lt, uint32_t sizes) {
    const uint32_t at = C::QRY + lt * C::QB;
    es::simd<uint32_t, C::D / 2> sv = Kv::template all_scales<C::D>(values);                // asked for before the first keys and used after them: one wait for both
    auto block = [&](int b, auto first) XE2_LAMBDA {
        es::simd<uint32_t, C::QS / 4> qw = slm_run<C::QS / 4>(at + b * C::QS);
        es::simd<float, 16> dq = slm_f32<16>(at + C::B * C::QS + b * 64);
        es::simd<uint32_t, 128> k = Kv::template rows<C::L == 1>(tile, C::D, b);         // streaming if this thread is the only reader
        es::simd<float, 32> sk = Kv::template scales<C::L == 1>(tile, b);
        if constexpr (first) {
            es::simd<float, 32> m = Kv::template largest<C::D>(sv), from = log_two(m);
            slm_put_f32<32>(sizes, es::inv(m)); slm_put_f32<16>(sizes + 128, es::simd<float, 16>(es::hmax<float>(m)));
            urange<32>([&](auto i) XE2_LAMBDA { s.template select<16, 1>(16 * i) = (float) from[i]; });
        }
        urange<4>([&](auto o) XE2_LAMBDA {
            es::simd<uint32_t, 32> cells = k.template select<32, 1>(32 * o); es::simd<float, 8> nb = es::simd<float, 8>(sk.template select<8, 1>(8 * o)) * -kBias;
            es::simd<int, 128> z;
            if constexpr (C::Q16) {
                z = dpas_a4<WP::s8, 8>(es::simd<int, 128>(kBiasBits >> 8), es::simd<uint32_t, 128>(qw.template select<128, 1>(0)), cells);
                z = dpas_a4<WP::u8, 8>(es::simd<int, 128>(z << 8), es::simd<uint32_t, 128>(qw.template select<128, 1>(C::QS / 4 - 128)), cells);
            } else z = dpas_a4<WP::s8, 8>(es::simd<int, 128>(kBiasBits), es::simd<uint32_t, 128>(qw.template select<128, 1>(0)), cells);
            es::simd<float, 128> y = z.template bit_cast_view<float>();
            urange<8>([&](auto i) XE2_LAMBDA {
                es::simd<float, 16> d((float) sk[8 * o + i]), n((float) nb[i]);
                s.template select<16, 1>(16 * (8 * o + i)) += mul_add<16>(y.template select<16, 1>(16 * i), d, n) * dq;
            });
        });
    };
    block(0, std::true_type{});
    for (int b = 1; b < C::B; ++b) block(b, std::false_type{});
}
/// Lanes whose numbers p * m in a tile are nearly equal keep 15 bits of them instead of 16.  With two bytes a sum over 32 cells must stay below 2^22, like that of the
/// scores.  It is at most 8 * 32767 * (sum of p * m), and after the high bytes alone up to 8 * 32 * 255 more: so that sum, in units of the largest p * m, may be 15.75.
/// For such a lane an error of twice the size is still a small one.
constexpr float kFlat = 15.7f;
/// scores with log2(m) in them -> their maximum; p * m as integers (65535 = the largest one, or half of it: kFlat); the sum of p, negative for a lane with 15 bits.
/// [cell][lane] as in the scores.  Both the maximum and the sum are in units of 2^maximum
/// `at` holds what int_scores left there, and gets p * m
template <class C> XE2_FN void int_softmax(es::simd<float, 512>& s, uint32_t at, uint32_t meta) {
    es::simd<float, 32> one_over = slm_f32<32>(at); es::simd<float, 16> largest = slm_f32<16>(at + 128);
    es::simd<float, 16> top = s.template select<16, 1>(0), sum(0.0f);
    urange<31>([&](auto i) XE2_LAMBDA { top = vmax<16>(top, es::simd<float, 16>(s.template select<16, 1>(16 * i + 16))); });
    es::simd<uint32_t, 256> pw; auto p16 = pw.template bit_cast_view<uint16_t>();
    urange<32>([&](auto i) XE2_LAMBDA {
        es::simd<float, 16> p = es::exp2(es::simd<float, 16>(es::simd<float, 16>(s.template select<16, 1>(16 * i)) - top));
        sum = mul_add<16>(p, es::simd<float, 16>((float) one_over[i]), sum);
        es::simd<float, 16> f = mul_add<16>(p, es::simd<float, 16>(65535.0f), es::simd<float, 16>(kBias));                       // the low 16 bits are round(65535 p)
        p16.template select<16, 1>(16 * i) = f.template bit_cast_view<uint16_t>().template select<16, 2>(0);
    });
    if constexpr (C::Q16) if (any_less(es::simd<float, 16>(kFlat), es::simd<float, 16>(sum * largest))) {                                            // (sum of p) * (largest m) is an upper bound: look closer
        es::simd<uint32_t, 16> all(0u);
        urange<32>([&](auto i) XE2_LAMBDA { all += es::simd<uint16_t, 16>(p16.template select<16, 1>(16 * i)); });
        es::simd<uint16_t, 32> sh((uint16_t) 0); es::simd<uint16_t, 16> one((uint16_t) 0);
        one.merge(es::simd<uint16_t, 16>((uint16_t) 1), all > (uint32_t) (kFlat * 65535.0f)); sh.template select<16, 1>(0) = one; sh.template select<16, 1>(16) = one;
        urange<16>([&](auto i) XE2_LAMBDA { p16.template select<32, 1>(32 * i) = shift_down(es::simd<uint16_t, 32>(p16.template select<32, 1>(32 * i)), sh); });
        sum.merge(es::simd<float, 16>(sum * -1.0f), all > (uint32_t) (kFlat * 65535.0f));
    }
    urange<4>([&](auto o) XE2_LAMBDA { slm_put<64>(at + 256 * o, es::simd<uint32_t, 64>(pw.template select<64, 1>(64 * o))); });
    slm_put_f32<16>(meta, top); slm_put_f32<16>(meta + 64, sum);
}

// ---------------------------------------------------------------------------------------------------- step 2: 32 dimensions of sum p * V, one lane tile
struct Sums { es::simd<float, 512> acc; es::simd<float, 16> ref, sum; };                 // [dimension][lane], relative to 2^ref per lane; sum of p
/// a larger maximum than 2^ref: rescale.  Rare after the first few tiles, so it is a branch
XE2_FN void int_raise(Sums& v, es::simd<float, 16> top) {
    if (any_less(v.ref, top)) {
        es::simd<float, 16> now = vmax<16>(v.ref, top), f = es::exp2(es::simd<float, 16>(v.ref - now));
        v.ref = now; v.sum = v.sum * f;
        urange<32>([&](auto j) XE2_LAMBDA { v.acc.template select<16, 1>(16 * j) = es::simd<float, 16>(v.acc.template select<16, 1>(16 * j)) * f; });
    }
}
template <class Kv, class C> XE2_FN void int_values(Sums& v, const uint8_t* tile, uint32_t at, uint32_t meta, uint32_t mag, int b, es::simd<int, 16> half) {
    es::simd<uint32_t, 128> rows = Kv::template rows<C::L == 1>(tile, C::D, b);
    es::simd<float, 32> sv = Kv::template scales<false>(tile, b) * slm_f32<32>(mag);        // in units of the cell's m: 1 or less
    es::simd<uint32_t, 256> p = slm_run<256>(at);
    es::simd<float, 32> tops = slm_f32<32>(meta);
    es::simd<float, 16> top = tops.template select<16, 1>(0);
    int_raise(v, top);
    es::simd<float, 16> f = es::exp2(es::simd<float, 16>(top - v.ref)), sum = tops.template select<16, 1>(16);
    v.sum += es::simd<float, 16>(es::abs(sum)) * f;
    // scales of the 32 cells as 16-bit integers relative to the largest one
    constexpr float full = C::Q16 ? 32767.0f : 32512.0f;        // one byte: 65535 * full plus the rounding constant must fit into 32 bits
    es::simd<float, 1> big(es::hmax<float>(es::simd<float, 32>(es::abs(sv)))), inv(0.0f);
    if (big[0] > 1e-30f) inv = es::inv(big);
    es::simd<int, 32> si = es::rnde<float>(es::simd<float, 32>(sv * ((float) inv[0] * full)));
    es::simd<int16_t, 32> sw = si;
    f = f * ((float) big[0] * ((C::Q16 ? 65536.0f : 16777216.0f) / 65535.0f / full));
    if constexpr (C::Q16) f.merge(es::simd<float, 16>(f * (65535.0f / 32767.0f)), sum < 0.0f);
    es::simd<uint32_t, 128> hi, lo;                             // [4 cells][lane]: the high bytes of p * scale, and the low ones
    urange<8>([&](auto d) XE2_LAMBDA {
        es::simd<uint32_t, 64> x;
        urange<4>([&](auto i) XE2_LAMBDA {
            es::simd<int, 16> y = mul_round(es::simd<uint16_t, 16>(p.template bit_cast_view<uint16_t>().template select<16, 1>(16 * (4 * d + i))), (int) sw[4 * d + i], half);
            x.template select<16, 1>(16 * i) = y.template bit_cast_view<uint32_t>();
        });
        auto h = x.template bit_cast_view<uint16_t>();
        h.template select<16, 2>(64) = es::simd<uint16_t, 16>(h.template select<16, 2>(1));                 // cells 0 and 2 in one dword: low, high, low, high
        h.template select<16, 2>(96) = es::simd<uint16_t, 16>(h.template select<16, 2>(33));                // cells 1 and 3
        es::simd<uint32_t, 16> e = x.template select<16, 1>(32), o = x.template select<16, 1>(48);
        hi.template select<16, 1>(16 * d) = ((e >> 8) & 0x00FF00FFu) | (o & 0xFF00FF00u);
        if constexpr (C::Q16) lo.template select<16, 1>(16 * d) = (e & 0x00FF00FFu) | ((o & 0x00FF00FFu) << 8);
    });
    urange<4>([&](auto e) XE2_LAMBDA {
        es::simd<uint32_t, 32> r = rows.template select<32, 1>(32 * e);                                     // 8 dimensions x 32 cells
        es::simd<int, 128> z = dpas_a4<WP::s8, 8>(es::simd<int, 128>(kBiasBits), hi, r);                    // as a float: 1.5 * 2^23 + sum
        if constexpr (C::Q16) {                                 // times 256 without touching the bias: the integer pipe is the busiest one here, the float pipe has room
            es::simd<float, 128> s = z.template bit_cast_view<float>();
            urange<8>([&](auto i) XE2_LAMBDA { s.template select<16, 1>(16 * i) = mul_add<16>(s.template select<16, 1>(16 * i), es::simd<float, 16>(256.0f), es::simd<float, 16>(-255.0f * kBias)); });
            z = dpas_a4<WP::u8, 8>(es::simd<int, 128>(s.template bit_cast_view<int>()), lo, r);
        }
        es::simd<float, 128> y = z.template bit_cast_view<float>();
        urange<8>([&](auto i) XE2_LAMBDA { v.acc.template select<16, 1>(16 * (8 * e + i)) += es::simd<float, 16>(y.template select<16, 1>(16 * i) + -kBias) * f; });
    });
}

// ---------------------------------------------------------------------------------------------------- the merge of a split context
/// 4 dimensions of one lane tile.  Parts are asked for Batch at a time, so the thread waits once per batch and not once per part.
template <int D, int L> XE2_FN void int_merge_unit(const AttnArgs& a, int g, int tile, int j0) {
    constexpr int Batch = 8;
    es::simd<float, 16> ref(kNone), sum(0.0f);
    for (int s0 = 0; s0 < a.splits; s0 += 2 * Batch) {
        es::simd<float, 32 * Batch> h;
        urange<2 * Batch>([&](auto i) XE2_LAMBDA { h.template select<16, 1>(16 * i) = ld_shared<float, 16>(part_ptr(a, D, L, g, tile, s0 + i < a.splits ? s0 + i : s0)); });
        urange<2 * Batch>([&](auto i) XE2_LAMBDA { ref = vmax<16>(ref, es::simd<float, 16>(h.template select<16, 1>(16 * i))); });
    }
    es::simd<float, 64> acc(0.0f);
    for (int s0 = 0; s0 < a.splits; s0 += Batch) {
        es::simd<float, 32 * Batch> h; es::simd<float, 64 * Batch> x;
        urange<Batch>([&](auto i) XE2_LAMBDA {
            const uint8_t* p = part_ptr(a, D, L, g, tile, s0 + i < a.splits ? s0 + i : s0);
            h.template select<32, 1>(32 * i) = ld_shared<float, 32>(p);
            x.template select<64, 1>(64 * i) = ld_shared<float, 64>(p + 128 + j0 * 64);
        });
        urange<Batch>([&](auto i) XE2_LAMBDA {
            es::simd<float, 16> f = es::exp2(es::simd<float, 16>(es::simd<float, 16>(h.template select<16, 1>(32 * i)) - ref)) * (s0 + i < a.splits ? 1.0f : 0.0f);
            sum += es::simd<float, 16>(h.template select<16, 1>(32 * i + 16)) * f;
            urange<4>([&](auto j) XE2_LAMBDA { acc.template select<16, 1>(16 * j) += es::simd<float, 16>(x.template select<16, 1>(64 * i + 16 * j)) * f; });
        });
    }
    attn_emit<D, 4>(a, g, tile, j0, acc, attn_norm(sum, 1.0f));
}

// ---------------------------------------------------------------------------------------------------- the kernel
/// thread `id` of the 64 threads of work-group `wg`.  Launch attn_groups<C>(a) * 64 threads; the kernel must call slm_init<C::SLM>() first.
template <class Kv, class C> XE2_FN void int_attn_thread(const AttnArgs& a, int wg, int id) {
    constexpr int D = C::D, L = C::L, NB = C::NB, B = C::B;
    const int nlg = lane_groups(a, L), lg = wg % nlg, split = wg / nlg % a.splits, g = wg / nlg / a.splits;       // lane groups of the same cells run side by side
    const int tile0 = lg * L, have = lane_tiles(a) - tile0;     // lane tiles past `have` hold no lane: their threads only keep the barriers
    for (int u = id; u < L * B; u += C::W) if (u / B < have) int_pack_queries<C>(a, g, tile0 + u / B, u / B, u % B);
    const int kt = id / NB, kb = id % NB;                       // step 1: lane tile kt, tile kb of the round
    Windows<1> w; w.lo = 0; w.hi = 0; w.first = 0x7FFFFFFF; w.last = 0; w.lo_max = 0; w.hi_min = 0;
    if (kt < have) w = int_windows(a, tile0 + kt);
    if (kb == 0) { es::simd<int, 4> r(0); r.template select<1, 1>(0) = w.first; r.template select<1, 1>(1) = w.last; slm_put<4>(C::WIN + kt * 16, es::simd<uint32_t, 4>(r.template bit_cast_view<uint32_t>())); }
    es::barrier();
    int first = 0x7FFFFFFF, last = 0;
    for (int t = 0; t < L; ++t) {
        es::simd<uint32_t, 4> r = slm_run<4>(C::WIN + t * 16);
        const int lo = (int) (uint32_t) r[0], hi = (int) (uint32_t) r[1];
        first = lo < first ? lo : first; last = hi > last ? hi : last;
    }
    const int t0 = first < last ? first / 32 : 0, nt = first < last ? (last + 31) / 32 - t0 : 0;                  // the range in tiles
    const int c0 = t0 + (int) ((int64_t) nt * split / a.splits), c1 = t0 + (int) ((int64_t) nt * (split + 1) / a.splits);
    const uint8_t* k = a.k + (size_t) g * Kv::head_stride(D, a.cap);
    const uint8_t* v = a.v + (size_t) g * Kv::head_stride(D, a.cap);
    const int s = id / C::VT, vt = id % C::VT, b = vt % B, lv = vt / B;                                           // step 2: dimensions 32 b .., lane tile lv, share s
    const es::simd<int, 16> half = hidden_const(C::Q16 ? 0x8000 : 0x800000, a.M >> 31);                          // rounding; M > 0, so the second number is 0

    Sums m; m.acc = 0.0f; m.ref = kNone; m.sum = 0.0f;
    for (int c = c0; c < c1; c += NB) {
        const int nb = c1 - c < NB ? c1 - c : NB, j0 = nb * s / C::S, j1 = nb * (s + 1) / C::S;
        if (C::PF != Prefetch::None && lv == 0) for (int j = j0; j < j1; ++j) Kv::template fetch_codes<C::PF>(v + (size_t) (c + j) * Kv::tile_bytes(D), D, b);
        if (kb < nb && kt < have) {
            es::simd<float, 512> sc;
            const int cell = (c + kb) * 32;
            const uint32_t slot = C::P + (kt * NB + kb) * 1024;                      // of this thread; nobody reads it before the barrier
            int_scores<Kv, C>(sc, k + (size_t) (c + kb) * Kv::tile_bytes(D), v + (size_t) (c + kb) * Kv::tile_bytes(D), kt, slot);
            if (kt == 0) slm_put_f32<32>(C::MAG + kb * 128, slm_f32<32>(slot));
            if (cell < w.lo_max || cell + 32 > w.hi_min)
                urange<32>([&](auto i) XE2_LAMBDA {
                    es::simd<int, 16> at(cell + i);
                    es::simd<float, 16> x = sc.template select<16, 1>(16 * i), no(kMasked);
                    x.merge(no, at < w.lo);
                    no.merge(x, at < w.hi);
                    sc.template select<16, 1>(16 * i) = no;
                });
            int_softmax<C>(sc, slot, C::META + (kt * NB + kb) * 128);
        }
        es::barrier();
        if (C::PF != Prefetch::None && kt == 0 && c + NB + kb < c1) {
            Kv::template fetch_scales<C::PF, D>(v + (size_t) (c + NB + kb) * Kv::tile_bytes(D));
            for (int i = 0; i < B; ++i) Kv::template fetch<C::PF>(k + (size_t) (c + NB + kb) * Kv::tile_bytes(D), D, i);
        }
        if (lv < have) for (int j = j0; j < j1; ++j) int_values<Kv, C>(m, v + (size_t) (c + j) * Kv::tile_bytes(D), C::P + (lv * NB + j) * 1024, C::META + (lv * NB + j) * 128, C::MAG + j * 128, b, half);
        es::barrier();
    }

    // the S threads that share dimensions add up their sums, half of the rest at a time, in the SLM the probabilities used
    for (int h = C::S / 2; h >= 1; h /= 2) {
        const int slot = s % h * C::VT + vt;                    // at most 32 x (2048 + 128) bytes
        if (s >= h && s < 2 * h) { slm_put_f32<512>(C::P + slot * 2048, m.acc); slm_put_f32<16>(C::META + slot * 128, m.ref); slm_put_f32<16>(C::META + slot * 128 + 64, m.sum); }
        es::barrier();
        if (s < h) {
            es::simd<float, 32> o = slm_f32<32>(C::META + slot * 128); es::simd<float, 512> x = slm_f32<512>(C::P + slot * 2048);
            es::simd<float, 16> top = o.template select<16, 1>(0);
            int_raise(m, top);
            es::simd<float, 16> f = es::exp2(es::simd<float, 16>(top - m.ref));
            m.sum += es::simd<float, 16>(o.template select<16, 1>(16)) * f;
            urange<32>([&](auto j) XE2_LAMBDA { m.acc.template select<16, 1>(16 * j) += es::simd<float, 16>(x.template select<16, 1>(16 * j)) * f; });
        }
        es::barrier();
    }
    if (a.splits == 1) {
        if (s == 0 && lv < have) attn_emit<D, 32>(a, g, tile0 + lv, b * 32, m.acc, attn_norm(m.sum, 1.0f));
        return;
    }
    if (s == 0 && lv < have) {
        uint8_t* p = part_ptr(a, D, L, g, tile0 + lv, split);
        if (b == 0) { st_shared<float, 16>(p, m.ref); st_shared<float, 16>(p + 64, m.sum); }
        urange<8>([&](auto i) XE2_LAMBDA { st_shared<float, 64>(p + 128 + b * 2048 + 256 * i, es::simd<float, 64>(m.acc.template select<64, 1>(64 * i))); });
        fence_shared();
    }
    es::barrier();
    int32_t* done = a.done + g * nlg + lg;
    if (id == 0) { const int n = fetch_inc(done); es::simd<uint32_t, 4> r((uint32_t) n); slm_put<4>(C::CNT, r); }
    es::barrier();
    es::simd<uint32_t, 4> r = slm_run<4>(C::CNT);
    if ((int) (uint32_t) r[0] != a.splits - 1) return;
    for (int u = id; u < L * (D / 4); u += C::W) if (u / (D / 4) < have) int_merge_unit<D, L>(a, g, tile0 + u / (D / 4), u % (D / 4) * 4);
    if (id == 0) st_shared<int, 1>(reinterpret_cast<uint8_t*>(done), es::simd<int, 1>(0));
}

}  // namespace strata::xe2
