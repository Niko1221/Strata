// SPDX-License-Identifier: MIT
// xe2_iqa.hpp - matrix product for IQ3_XXS and IQ3_S with tiles that hold finished table addresses.  Same activations as xe2_gemm2.hpp, same bits in the result.
//
// Why: a vector engine of the B70 starts one instruction at a time, so unpacking adds to the time of the DPAS.  For 16 rows x 32 weights xe2_gemm2.hpp spends about 120 clocks on it:
//   it completes the signs, puts them into the right order, gives each of the 32 x 16 weights its sign, collects the scale and computes 64-bit addresses.  Here
//   - each work-group writes a table into local memory that holds every 4 weights of the codebook with all 16 combinations of signs: 16 KB (XXS) or 32 KB (S).  It is computed from
//     the codebook when the launch starts; a thread needs a few loads and stores for its part.  One lookup returns 4 finished weights;
//   - the tile holds the place in that table, entry + 256 or 512 x signs, where the address needs it: one AND, and the message can go.
// Tile, 16 rows x 256 weights, made from the GGUF rows by pack_weights<IQ3_XXS_A> and back by unpack_weights:                       bytes: XXS 1664 (GGUF 1568)   S 1792 (1760)
//   fp32 k d [16] | scale nibbles, byte[4][16 rows] | S: high 4 bits of the 7th and 8th place, byte[8][16 rows]
//   then per 32 weights 16-bit words [3][2][16 rows]: places of 4 weights each, at bit 2.  The places of the last 2 x 4 weights are in the bits that this leaves free.
#pragma once
#include "xe2_iqx.hpp"

namespace strata::xe2 {

using Words = es::simd<uint16_t, 32>;
#if defined(STRATA_XE2_HOST_MODEL)
template <int By> XE2_FN Words rotate_left(Words x) { Words r; for (int i = 0; i < 32; ++i) r.v[i] = (uint16_t) (x.v[i] << By | x.v[i] >> (16 - By)); return r; }
#else
template <int By> XE2_FN Words rotate_left(Words x) { return es::rol<uint16_t>(x, (uint16_t) By); }
#endif

/// B: Iq3XxsBlock or Iq3SBlock (xe2_iq3.hpp).  Place of 4 weights in the table: entry + ENTRIES * (their 4 signs), IDX + 4 bits
template <class B> struct Iq3Placed : Iq3Base<B> {
    static constexpr int BITS = B::IDX + 4, SIGNED = 4 << BITS, FREE = 14 - BITS + 2, EXTRA = BITS - 3 * FREE;       // FREE: spare bits per word.  EXTRA: bits of the last places outside the words
    static constexpr int SC = 64, XT = 128, HB = XT + (EXTRA ? 128 : 0), SB = 192, TB = HB + 8 * SB;
    static constexpr uint16_t PLACE = (uint16_t) ((1 << BITS) - 1);
    static_assert(FREE == 16 - BITS && (EXTRA == 0 || EXTRA == 4));

    /// spare bits k * FREE .. of a last place -> a word: the two highest go to bits 0 and 1 less, the others to the top, so that one rotation puts them where the address needs them
    static constexpr unsigned hide(unsigned v, int k) { const unsigned s = v >> (k * FREE) & ((1u << FREE) - 1); return s >> (FREE - 2) | (s & ((1u << (FREE - 2)) - 1)) << (18 - FREE); }
    static constexpr unsigned found(unsigned word, int k) { return ((word & 3u) << (FREE - 2) | word >> (18 - FREE)) << (k * FREE); }

    static void pack(const uint8_t* b, uint8_t* t, int r, int, const uint8_t*) {
        put_unit(t, r, b, B::UNIT);
        for (int s = 0; s < 8; ++s) {
            const Iq3Sub u = B::get(b, s); unsigned v[8]; put_nib(t + SC, r, s, u.sc);
            for (int i = 0; i < 8; ++i) v[i] = u.idx[i] | (u.signs >> (4 * i) & 15u) << B::IDX;
            for (int k = 0; k < 3; ++k) for (int i = 0; i < 2; ++i) { const uint16_t w = (uint16_t) (v[2 * k + i] << 2 | hide(v[6 + i], k)); std::memcpy(t + HB + s * SB + k * 64 + i * 32 + r * 2, &w, 2); }
            if (EXTRA) t[XT + s * 16 + r] = (uint8_t) (v[6] >> (3 * FREE) | v[7] >> (3 * FREE) << 4);
        }
    }
    static void unpack(const uint8_t* t, uint8_t* b, int r, int, const uint8_t*) {
        get_unit(t, r, b, B::UNIT);
        for (int s = 0; s < 8; ++s) {
            Iq3Sub u{}; unsigned v[8] = {}; u.sc = get_nib(t + SC, r, s);
            for (int k = 0; k < 3; ++k) for (int i = 0; i < 2; ++i) { uint16_t w; std::memcpy(&w, t + HB + s * SB + k * 64 + i * 32 + r * 2, 2); v[2 * k + i] = w >> 2 & PLACE; v[6 + i] |= found(w, k); }
            if (EXTRA) for (int i = 0; i < 2; ++i) v[6 + i] |= (t[XT + s * 16 + r] >> (4 * i) & 15u) << (3 * FREE);
            for (int i = 0; i < 8; ++i) { u.idx[i] = v[i] & (Iq3Base<B>::ENTRIES - 1); u.signs |= (v[i] >> B::IDX) << (4 * i); }
            B::put(b, s, u);
        }
    }

    // ---- for the loop of xe2_gemm2.hpp
    struct Regs { const Local* slm; };                                   // the table with signs; set when it is there
    XE2_FN static Regs setup(const uint8_t*) { return {nullptr}; }
    static constexpr int PR = EXTRA ? 80 : 48;                           // prepared header: k d, bytes 2 s + 1, extra bits
    XE2_FN static es::simd<uint32_t, PR> prepare(es::simd<uint32_t, HB / 4> head) {
        es::simd<uint32_t, PR> p;
        p.template select<16, 1>(0) = head.template select<16, 1>(0);
        p.template select<32, 1>(16) = odd_scales<16>(head.template select<16, 1>(16));
        if constexpr (EXTRA > 0) p.template select<32, 1>(48) = head.template select<32, 1>(XT / 4);
        return p;
    }
    template <int I> XE2_FN static es::simd<float, 16> scale(es::simd<uint32_t, PR>& p) { return odd_scale<16, I>(p.template select<32, 1>(16), p.template bit_cast_view<float>().template select<16, 1>(0)); }
    template <int I> XE2_FN static es::simd<uint32_t, 128> weights(es::simd<uint32_t, SB / 4> x, Regs& g, es::simd<uint32_t, PR>& p) {
        constexpr uint16_t bits = (uint16_t) ((1u << FREE) - 1);
        es::simd<uint32_t, 128> w; Words last;
        urange<3>([&](auto k) XE2_LAMBDA {                               // 32 lanes: weights 8 k .. 8 k + 3 of all rows, then 8 k + 4 .. 8 k + 7
            Words v = x.template bit_cast_view<uint16_t>().template select<32, 1>(32 * k), f = rotate_left<(k + 1) * FREE>(v);
            w.template select<32, 1>(32 * k) = g.slm->template pick<32, 1>(es::simd<uint32_t, 32>(Words(v & (uint16_t) (PLACE << 2))));
            f = f & (uint16_t) (bits << (2 + k * FREE)); if constexpr (k == 0) last = f; else last = last | f;
        });
        if constexpr (EXTRA > 0) {
            es::simd<uint16_t, 16> b = p.template bit_cast_view<uint8_t>().template select<16, 1>(4 * 48 + 16 * I); Words e;
            e.template select<16, 1>(0) = b << (uint16_t) (2 + 3 * FREE); e.template select<16, 1>(16) = b << (uint16_t) (2 + 3 * FREE - 4);
            last = last | (e & (uint16_t) (15u << (2 + 3 * FREE)));
        }
        w.template select<32, 1>(96) = g.slm->template pick<32, 1>(es::simd<uint32_t, 32>(last));
        return w;
    }
};
struct IQ3_XXS_A : Iq3Placed<Iq3XxsBlock> {};
struct IQ3_S_A : Iq3Placed<Iq3SBlock> {};
/// the tiles to pack a format into: the ones above for IQ3, those of xe2_gemm2.hpp for the others
template <class F> struct BestTiles { using Type = F; };
template <> struct BestTiles<IQ3_XXS> { using Type = IQ3_XXS_A; };
template <> struct BestTiles<IQ3_S> { using Type = IQ3_S_A; };
template <class F> using IqTiles = typename BestTiles<F>::Type;
template <class F, class = void> struct IsPlaced : std::false_type {};
template <class F> struct IsPlaced<F, std::void_t<decltype(F::SIGNED)>> : std::true_type {};

/// 256 bytes of the table: 64 entries with the signs n
template <class F> XE2_FN void put_signed(const Local& slm, const uint8_t* table, int part) {
    constexpr int BYTES = F::ENTRIES * 4; const uint32_t at = (uint32_t) (part * 256) % BYTES, n = (uint32_t) (part * 256) / BYTES, m = (n | n << 7 | n << 14 | n << 21) & 0x01010101u;
    es::simd<uint32_t, 64> v = ld_cached<uint32_t, 64, 64>(table + F::GRID + at);
    slm.template store<uint32_t, 64>((uint32_t) (part * 256), es::simd<uint32_t, 64>((v ^ (m * 255u)) + m));              // no byte is 0, so the + 1 never carries into the next one
}

/// local memory of a work-group: the table, then the partial sums if K is split
template <class F> constexpr int iqa_slm(int T, int rows, int split) { return F::SIGNED + (split > 1 ? rows * split * T * 64 : 0); }
/// thread lid of work-group grp.  Launch gemm2_groups<G>(a) groups of a.rows * a.split threads (at most 64) with iqa_slm<F> bytes of local memory
template <class F, int G> XE2_FN void iqa_thread(const Gemm2Args& a, int grp, int lid, const Local& slm) {
    using X = Shape2<F, G>; constexpr int T = 8 * G, ABS = act2_block(Act::Q8_K), ARING = X::ARING;
    const int nt = (a.M + T - 1) / T, row = lid / a.split, part = lid % a.split, panel = grp / nt * a.rows + row, t0 = grp % nt * T, nb = a.K / 256, c0 = nb * part / a.split, c1 = nb * (part + 1) / a.split;
    const bool mine = panel < gemm2_panels(a.N);
    es::simd<float, 16 * T> acc(0.0f); es::simd<uint32_t, ARING * 64> act; es::simd<float, T> d, dn;      // act: groups of 8 tokens x 32 values
    const uint8_t* q = a.act + (size_t) (t0 / kTokGroup) * act2_stride(Act::Q8_K, a.K) + (size_t) c0 * ABS + t0 % kTokGroup * 32;
    Packed2<F, G> src;
    auto load_act = [&](auto n) XE2_LAMBDA { act.template select<64, 1>(n % ARING * 64) = ld_cached<uint32_t, 64, 64>(q + n / X::SEQ * ABS + n % X::SEQ / G * 1024 + n % G * 256); };
    auto load_d = [&](int block) XE2_LAMBDA { return ld_cached<float, T>(q - t0 % kTokGroup * 32 + block * ABS + 9216 + t0 % kTokGroup * 4); };

    if (mine) { src.open(a, panel, c0, (nb - c0) * 8); urange<ARING>([&](auto n) XE2_LAMBDA { load_act(n); }); d = load_d(0); }           // on their way while the table is written
    for (int i = lid; i < F::SIGNED / 256; i += a.rows * a.split) put_signed<F>(slm, a.table, i);
    es::barrier();
    src.regs.slm = &slm;
    int turn = row;                                                      // sub-blocks until it is this thread's turn to prefetch
    if (mine) for (int c = c0; c < c1; ++c, q += ABS) {
        const int have = (nb - c) * 8; const bool more = c + 1 < c1;
        src.block(more);
        urange<8>([&](auto b) XE2_LAMBDA {
            src.template refill<b>(have, more);
            if constexpr (b == 3) if (more) dn = load_d(1);
            if (turn == 0) {
                constexpr int far = b + X::FAR; if (far < 8 || more) urange<G>([&](auto g) XE2_LAMBDA { pf<Prefetch::L1, 64>(q + far / 8 * ABS + far % 8 * 1024 + g * 256); });
                turn = a.rows;
            }
            --turn;
            es::simd<float, 16> s, nb16; es::simd<uint32_t, 128> wt = src.template operand<b>(s, nb16);
            urange<G>([&](auto g) XE2_LAMBDA {
                constexpr int n = b * G + g;
                es::simd<int8_t, 256> ao = act.template bit_cast_view<int8_t>().template select<256, 1>(n % ARING * 256);
                mac_sub<F, 8, 1>(acc, 128 * g, wt, s, nb16, ao, es::simd<float, 8>(d.template select<8, 1>(8 * g)));
                if (n + ARING < X::SEQ || more) load_act(std::integral_constant<int, n + ARING>{});
            });
        });
        src.close(); d = dn;
    }
    float* y = a.y + (size_t) t0 * a.N;
    if (a.split == 1) {
        if (mine) urange<T>([&](auto k) XE2_LAMBDA { if (t0 + k < a.M) store_rows<16>(y + (size_t) k * a.N, acc.template select<16, 1>(16 * k), panel * 16, a.N); });
        return;
    }
    // every thread leaves its part in local memory, then adds up all parts of its share of the tokens
    const uint32_t base = (uint32_t) (F::SIGNED + row * a.split * T * 64), step = (uint32_t) (T * 64);
    if (mine) urange<T / 4>([&](auto u) XE2_LAMBDA { slm.template store<float, 64>(base + (uint32_t) part * step + u * 256, acc.template select<64, 1>(64 * u)); });
    es::barrier();
    if (mine) for (int u = T / 4 * part / a.split; u < T / 4 * (part + 1) / a.split; ++u) {
        es::simd<float, 64> sum = slm.template load<float, 64>(base + (uint32_t) (u * 256));
        for (int p = 1; p < a.split; ++p) sum += slm.template load<float, 64>(base + (uint32_t) p * step + (uint32_t) (u * 256));
        urange<4>([&](auto k) XE2_LAMBDA { const int m = 4 * u + k; if (t0 + m < a.M) store_rows<16>(y + (size_t) m * a.N, sum.template select<16, 1>(16 * k), panel * 16, a.N); });
    }
}

/// Picks the cut (tokens per thread, split, rows) with the smallest estimated time, for every M.  Compute it once per shape and keep it: it takes some microseconds of CPU time.
/// The estimate is the one of plan_iqx with the numbers of this kernel, fitted to 268 cases of the timing model: 5% slower than the model's best cut on average.  Two rules come from the
/// card (see plan_gemm2): no small groups if there are several groups of tokens, and split K only for a clear gain once the tiles alone fill the cores.
template <class F> Plan2 plan_iqa(int M, int N, int K, int cores, int tokens = 0) {
    const double decode = F::EXTRA ? 44 : 40, bytes = F::TB / 8.0; const int np = gemm2_panels(N), nb = std::max(1, K / 256); double best[2] = {1e300, 1e300}; Plan2 p[2] = {{8, 1, 1}, {8, 1, 1}}; cores = std::max(1, cores);
    for (int T : {32, 16, 8}) for (int split : {1, 2, 3, 4, 6, 8}) for (int rows : {1, 2, 3, 4, 6, 8, 12, 16, 24, 32}) {
        const int nt = (M + T - 1) / T, G = T / 8, W = split * rows, slm = iqa_slm<F>(T, rows, split); if ((tokens && T != tokens) || W > 64 || split > nb || rows > np || slm > 128 * 1024) continue;
        const int per = groups_per_core(W, slm); const long n = ((long) ((np + rows - 1) / rows) * nt + cores - 1) / cores; const double subs = (nb + split - 1) / split * 8.0;
        const double busy = (double) ((n * W + 7) / 8) * subs * (decode + 34.0 * G), own = subs * (370 + 5.0 * G) * std::max(1.0, (double) n / per), l2 = n * nb * 8.0 * (bytes * rows + 290.0 * G) / 48;
        const double core = 2050 + 0.9 * busy + 0.4 * own + 1.5 * std::max(0.0, l2 - busy) + (split > 1 ? 900 + 9.0 * T * split : 0) + 75.0 * (F::SIGNED / 256) / W, vram = 2050 + np * nb * 8.0 * bytes / (6.5 * cores);
        const double t = (std::max(core, vram) + 0.15 * std::min(core, vram)) * (nt > 1 && W < kMinGroup && rows < np ? 2 : 1);
        if (t < best[split > 1]) best[split > 1] = t, p[split > 1] = {T, split, rows};
    }
    return p[best[1] < ((long) np * ((M + 31) / 32) >= (long) kMinGroup * cores ? kSplitGain : 1.0) * best[0]];
}

}  // namespace strata::xe2
