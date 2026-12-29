// SPDX-License-Identifier: MIT
// xe2_moe2.hpp - a mixture-of-experts layer with gated experts in two launches, for 1 to 32 tokens:
//   moe2_up:    per expert, h = silu(gate . x) * (up . x), quantized to int8 on the spot            (work-group: 32 threads, 256 hidden rows of one expert)
//   moe2_down:  y[token] = sum over its experts of p * (down . h)                                   (work-group: 4 tiles of 16 output rows, `parts` threads per tile)
// Nothing but the int8 hidden values (about one byte per value) leaves the registers and local memory in between.
// Works on packed tiles and, with a format of xe2_raw.hpp, on GGUF rows.
#pragma once
#include "xe2_gemm2.hpp"

namespace strata::xe2 {

/// One expert that at least one token uses
struct Moe2Job {
    const uint8_t *gate, *up, *down;
    const uint8_t* act;                // the expert's tokens in the layout of xe2_gemm2.hpp (one group of 32): shared by all experts if they serve the same tokens
    int32_t ntok, first;               // its slots: slots[first .. first + ntok), at most 8 G of them
    int32_t pad[6];
};
static_assert(sizeof(Moe2Job) == 64, "Moe2Job must be 64 bytes");
struct Moe2Slot { int32_t tok; float p; };                               // token index in y, router weight
struct Moe2Args {
    const Moe2Job* jobs; const Moe2Slot* slots;
    uint8_t* h;                        // njobs * act2_stride(F::A, H) bytes
    float* y;                          // [M][D], overwritten
    int njobs, M, D, H;                // D: model width, H: hidden width of an expert, both multiples of the format's block size
    const uint8_t* table = nullptr;
    int parts = 0;                     // moe2_down: threads that share the experts of a tile, 1 to 8.  0: moe2 takes moe2_parts
};
constexpr int kMoe2Up = 32;                                              // threads per work-group of moe2_up: gate and up of 16 tiles
constexpr int kMoe2Rows = 4;                                             // tiles per work-group of moe2_down
constexpr int moe2_up_groups(const Moe2Args& a) { return a.njobs * ((a.H + 255) / 256); }
template <int G> constexpr int moe2_up_slm = 16 * G * 512 + 8 * G * 64;                                                    // 16 tiles: gate sums, then h in their place; maxima
constexpr int moe2_down_groups(const Moe2Args& a) { return ((a.D + 15) / 16 + kMoe2Rows - 1) / kMoe2Rows; }                // of kMoe2Rows * parts threads
constexpr int moe2_down_slm(const Moe2Args& a) { return kMoe2Rows * a.parts * a.M * 64; }
/// The fewest threads per tile whose largest share of the experts is as small as with 8 threads.  At most 64 KB of local memory, so that two groups fit on a core.
constexpr int moe2_parts(const Moe2Args& a) {
    const int room = 256 / a.M < 1 ? 1 : 256 / a.M, most = std::min(std::min(8, room), a.njobs), share = (a.njobs + most - 1) / most;
    return (a.njobs + share - 1) / share;
}

XE2_FN const uint8_t* ptr_at(es::simd<uint32_t, 16>& j, int i) { es::simd<uint64_t, 8> p = j.template bit_cast_view<uint64_t>(); return reinterpret_cast<const uint8_t*>((uintptr_t) (uint64_t) p[i]); }

template <class F, int G> XE2_FN void moe2_up_thread(const Moe2Args& a, int grp, int lid, const Slm& slm) {
    constexpr int T = 8 * G; constexpr uint32_t kTile = T * 64, kTops = 16 * kTile;                                      // a tile: 16 rows x T tokens
    const int hb = (a.H + 255) / 256, e = grp / hb, b = grp % hb, tile = lid >> 1; const bool is_up = lid & 1;
    const uint32_t mine = (uint32_t) tile * kTile;
    es::simd<uint32_t, 16> job = ld_cached<uint32_t, 16>(reinterpret_cast<const uint8_t*>(a.jobs + e));
    const uint8_t *act = ptr_at(job, 3), *w = ptr_at(job, is_up ? 1 : 0); const int ntok = (int) (uint32_t) job[8];
    es::simd<float, 16 * T> acc(0.0f);                                   // stays zero for rows that only pad the last 256
    if (16 * (b * 16 + tile) < a.H) gemm2_tile<F, G, kLean<F, G>>(acc, Gemm2Args{w, act, nullptr, ntok, a.H, a.D, 1, 8, a.table}, b * 16 + tile, 0, 0, lid % 8);
    if (!is_up) urange<2 * G>([&](auto u) XE2_LAMBDA { slm.template store<float, 64>(mine + (uint32_t) (256 * u), acc.template select<64, 1>(64 * u)); });
    es::barrier();
    if (is_up) {
        urange<2 * G>([&](auto u) XE2_LAMBDA {                           // 4 tokens at a time: h = g / (1 + exp(-g)) * u takes the place of g
            es::simd<float, 64> g = slm.template load<float, 64>(mine + (uint32_t) (256 * u));
            es::simd<float, 64> n = es::exp2(es::simd<float, 64>(g * -1.44269504f)) + 1.0f;
            slm.template store<float, 64>(mine + (uint32_t) (256 * u), es::simd<float, 64>(g * es::inv(n) * acc.template select<64, 1>(64 * u)));
        });
        for (int k = 0; k < ntok; ++k) {                                 // largest value of each token in these 16 rows
            es::simd<float, 1> top(es::hmax<float>(es::simd<float, 16>(es::abs(slm.template load<float, 16>(mine + (uint32_t) (k * 64))))));
            slm.template store<float, 1>(kTops + (uint32_t) (k * 64 + tile * 4), top);
        }
    }
    es::barrier();
    // every 4 threads own 32 rows, each of them a quarter of the tokens
    const int rows = lid >> 2; uint8_t* out = a.h + (size_t) e * act2_stride(F::A, a.H) + (size_t) b * act2_block(F::A);
    for (int k = ntok * (lid & 3) / 4; k < ntok * ((lid & 3) + 1) / 4; ++k) {
        es::simd<float, 16> tops = slm.template load<float, 16>(kTops + (uint32_t) (k * 64));
        float amax;
        if constexpr (F::A == Act::Q8_K) amax = es::hmax<float>(tops);   // one scale per 256 rows
        else { const float t0 = tops[2 * rows], t1 = tops[2 * rows + 1]; amax = t0 > t1 ? t0 : t1; }
        es::simd<float, 1> d(amax * (1.0f / 127.0f)), id(0.0f);
        if (amax > 1e-30f) id = es::inv(d); else d = 0.0f;
        es::simd<float, 32> v;
        urange<2>([&](auto half) XE2_LAMBDA { v.template select<16, 1>(16 * half) = slm.template load<float, 16>((uint32_t) (2 * rows + half) * kTile + (uint32_t) (k * 64)); });
        es::simd<int, 32> q = es::rnde<float>(es::simd<float, 32>(v * (float) id[0]));
        es::simd<int8_t, 32> qb = q;
        st<uint32_t, 8>(out + rows * 1024 + k * 32, es::simd<uint32_t, 8>(qb.template bit_cast_view<uint32_t>()));
        if constexpr (F::A != Act::Q8_K) st<float, 1>(out + 8192 + rows * 128 + k * 4, d);                                // stays fp32: as fp16 it would flush small blocks
        else {
            es::simd<int, 1> sum(sum_of<32>(q)); es::simd<int, 1> s1 = sum >> 1, s2 = sum - s1;
            es::simd<uint32_t, 1> f1 = int_to_fp16<1>(s1), f2 = int_to_fp16<1>(s2);
            st<uint32_t, 1>(out + 8192 + k * 32 + rows * 4, es::simd<uint32_t, 1>(f1 | (f2 << 16)));
            if (rows == 0) st<float, 1>(out + 9216 + k * 4, d);
        }
    }
}

template <class F, int G> XE2_FN void moe2_down_thread(const Moe2Args& a, int grp, int lid, const Slm& slm) {
    constexpr int T = 8 * G; const int part = lid % a.parts, row = lid / a.parts, panel = grp * kMoe2Rows + row; const uint32_t base = (uint32_t) (lid * a.M * 64);
    const bool mine = 16 * panel < a.D;                                  // threads without a tile still have to reach the barrier
    if (mine) {
        for (int m = 0; m < a.M; ++m) slm.template store<float, 16>(base + (uint32_t) (64 * m), es::simd<float, 16>(0.0f));
        for (int e = a.njobs * part / a.parts; e < a.njobs * (part + 1) / a.parts; ++e) {
            es::simd<uint32_t, 16> job = ld_cached<uint32_t, 16>(reinterpret_cast<const uint8_t*>(a.jobs + e));
            const int ntok = (int) (uint32_t) job[8], first = (int) (uint32_t) job[9];
            const Gemm2Args down{ptr_at(job, 2), a.h + (size_t) e * act2_stride(F::A, a.H), nullptr, ntok, a.D, a.H, 1, kMoe2Rows, a.table};
            es::simd<float, 16 * T> acc(0.0f);
            gemm2_tile<F, G, kLean<F, G>>(acc, down, panel, 0, 0, row);
            urange<T>([&](auto k) XE2_LAMBDA {
                if (k < ntok) {
                    es::simd<uint32_t, 2> slot = ld_cached<uint32_t, 2>(reinterpret_cast<const uint8_t*>(a.slots + first + k));
                    const uint32_t at = base + (uint32_t) slot[0] * 64; const float p = es::simd<float, 2>(slot.template bit_cast_view<float>())[1];
                    es::simd<float, 16> y = slm.template load<float, 16>(at);
                    slm.template store<float, 16>(at, mul_add<16>(acc.template select<16, 1>(16 * k), es::simd<float, 16>(p), y));
                }
            });
        }
    }
    if (a.parts > 1) es::barrier();
    if (mine) for (int m = a.M * part / a.parts; m < a.M * (part + 1) / a.parts; ++m) {                                    // each thread adds up its share of the tokens
        const uint32_t from = (uint32_t) ((lid - part) * a.M + m) * 64; es::simd<float, 16> sum = slm.template load<float, 16>(from);
        for (int q = 1; q < a.parts; ++q) sum += slm.template load<float, 16>(from + (uint32_t) (q * a.M * 64));
        store_rows<16>(a.y + (size_t) m * a.D, sum, panel * 16, a.D);
    }
}

}  // namespace strata::xe2
