// SPDX-License-Identifier: MIT
// xe2_kvpack.hpp - everything between the q, k, v projection and the attention in ONE launch: split, optional norm per head, rotary embedding, conversion to the cache format, and the
// write into a ring or paged KV cache.  Nothing is written that is not wanted: rotated keys go from registers into the cache tile, only the queries come out as floats.
//
//   q[m][h] = rope(norm(Q[m][h]), pos m)       floats [M][H][Dk], what the attention kernels read
//   K[g][cell of m] = pack(rope(norm(K[m][g]), pos m))        V[g][cell of m] = pack(V[m][g])       fp16, Q8_0, Q5_0 or Q4_0, the tiles of the attention kernels of the same name
//
// Input: the output of one fused projection or of three; every one of q, k and v has its own address, step per token and step per head.
// Rotary embedding: on n_rot dimensions starting with rot_at, the others stay as they are.
//   Neox           (x[i], x[i + n_rot / 2]) turn by pos * freq[i]             Interleaved   (x[2i], x[2i + 1]) turn by pos * freq[i]
//   cos and sin come from two tables, made in double precision on the CPU for any frequencies: 256 fine steps and one coarse row per 256 positions.  cos(a + b) and sin(a + b) from them
//   are good to 2e-7 at any position, where pos * freq in fp32 is off by 0.004 at position 100,000.
// Who does what: a work-group is one head of 16 tokens of q, or one tile of one KV head for K or for V; a thread is 32 of its dimensions.  So every byte of the cache has one owner per launch.
#pragma once
#include "xe2_fetch.hpp"
#include "xe2_gemm2.hpp"
#include "xe2_kv_put.hpp"

#include <algorithm>
#include <cmath>
#include <vector>

namespace strata::xe2 {

enum class Rope : int { Off, Neox, Interleaved };
struct KvRun { int32_t tile, first, n, pad; };                           // tokens items[first .. first + n) go to this tile.  A tile may be in the list only once
struct KvPackArgs {
    const float *q, *k, *v;            // value d of head h of token m: q[(size_t) m * q_tok + (size_t) h * q_head + d]
    int q_tok, q_head, k_tok, k_head, v_tok, v_head;
    int M, H, HKV, Dk, Dv;             // H = 0: no queries; HKV = 0: queries only.  Dk, Dv: multiples of 32, up to 512
    int norm;                          // 1: q and k are divided by sqrt(mean(x^2) + eps) per head, then multiplied by qw and kw ([Dk] each, may be null)
    float eps; const float *qw, *kw;
    Rope rope; int rot_at, n_rot;      // multiples of 32
    const float *fine, *coarse;        // RopeTables on the device
    int pos0; const int32_t* pos;      // position of token m: pos[m], or pos0 + m without a list
    float* qo;                         // [M][H][Dk].  Not the memory of q
    uint8_t *kc, *vc;                  // the caches: F::bytes(HKV, D, cap) each, or rows of fp16
    float* vmax;                       // Q8_0 only: [HKV], zero when the cache is allocated (see AttnArgs)
    int cap, cell0;                    // ring: token m goes to cell (cell0 + m) % cap.  cap: a multiple of the cells of a tile, at least M
    const KvRun* runs; const uint32_t* items; int nruns;                 // any cells: from kvpack_plan.  Null: ring
    size_t k_cell, k_ghead, v_cell, v_ghead;                             // fp16 rows only: numbers from one cell to the next, and from one head to the next
    int tiles = 0;                     // set by the launcher
};
constexpr int kPackTokens = 16;                                          // of a q group
constexpr int kvpack_width(const KvPackArgs& a) { return std::max(a.H || a.HKV ? a.Dk : 0, a.HKV ? a.Dv : 0) / 32; }                  // threads per work-group
constexpr int kvpack_qgroups(const KvPackArgs& a) { return a.H * ((a.M + kPackTokens - 1) / kPackTokens); }
/// tiles that the new cells touch
template <class F> constexpr int kvpack_tiles(const KvPackArgs& a) { return a.runs ? a.nruns : std::min(a.cap / F::CELLS, (a.cell0 % F::CELLS + a.M + F::CELLS - 1) / F::CELLS); }

// ---------------------------------------------------------------------------------------------------- on the CPU, once
/// [256][2][P] cos and sin of pos * freq for pos = 0 .. 255, then [ctx / 256][2][P] for pos = 0, 256, 512 ..   freq: P = n_rot / 2 numbers.  scale: factor on cos and sin (YaRN's attention factor)
struct RopeTables { std::vector<float> data; size_t coarse_at; };
inline RopeTables rope_tables(const std::vector<double>& freq, int ctx, double scale = 1.0) {
    const int P = (int) freq.size(), nc = (ctx + 255) / 256; RopeTables t{std::vector<float>((size_t) (256 + nc) * 2 * P), (size_t) 256 * 2 * P};
    for (int r = 0; r < 256 + nc; ++r) for (int i = 0; i < P; ++i) {
        const double a = (r < 256 ? (double) r : (r - 256) * 256.0) * freq[i], f = r < 256 ? 1.0 : scale;
        t.data[((size_t) 2 * r) * P + i] = (float) (std::cos(a) * f); t.data[((size_t) 2 * r + 1) * P + i] = (float) (std::sin(a) * f);
    }
    return t;
}
/// the usual frequencies: base^(-2i / n_rot), times the linear scale of the positions
inline std::vector<double> rope_freqs(int n_rot, double base, double linear = 1.0) { std::vector<double> f(n_rot / 2); for (int i = 0; i < n_rot / 2; ++i) f[i] = std::pow(base, -2.0 * i / n_rot) * linear; return f; }
/// Token m goes to cell cells[m] of the cache, or nowhere if that is negative.  No cell twice in one step.  For paged caches, several users in one batch, or a ring with holes
struct KvPlan { std::vector<KvRun> runs; std::vector<uint32_t> items; };
template <class F> KvPlan kvpack_plan(const int32_t* cells, int M) {
    std::vector<std::pair<int, int>> o; for (int m = 0; m < M; ++m) if (cells[m] >= 0) o.push_back({cells[m], m});
    std::sort(o.begin(), o.end()); KvPlan p;
    for (auto [c, m] : o) { if (p.runs.empty() || p.runs.back().tile != c / F::CELLS) p.runs.push_back({c / F::CELLS, (int32_t) p.items.size(), 0, 0}); ++p.runs.back().n; p.items.push_back((uint32_t) m << 8 | (uint32_t) (c % F::CELLS)); }
    p.items.resize(p.items.size() + 4, 0); return p;                     // the kernel reads four at a time
}

// ---------------------------------------------------------------------------------------------------- the kernel
/// the tokens of a work-group and their cells in its tile
struct PackItems {
    int tile, n, c0, na, base, cap; const uint32_t* list;
    /// items i .. i + 3; behind the last one: the last one again
    XE2_FN void get(int i, es::simd<int, 4>& cell, es::simd<int, 4>& tok) const {
        if (list) { es::simd<uint32_t, 4> t = ld_cached<uint32_t, 4>(reinterpret_cast<const uint8_t*>(list + i)); cell = t & 255u; tok = t >> 8; }
        else urange<4>([&](auto j) XE2_LAMBDA { const int k = i + j, c = k < na ? c0 + k : k - na, m = base + c; cell.template select<1, 1>(j) = c; tok.template select<1, 1>(j) = m < 0 ? m + cap : m; });
        urange<3>([&](auto j) XE2_LAMBDA { if (i + j + 1 >= n) { cell.template select<1, 1>(j + 1) = (int) cell[j]; tok.template select<1, 1>(j + 1) = (int) tok[j]; } });
    }
};
/// t: number of the tile among those of this launch
template <class F> XE2_FN PackItems pack_items(const KvPackArgs& a, int t) {
    PackItems p{};
    if (a.runs) { es::simd<int32_t, 4> r = ld_cached<int32_t, 4>(reinterpret_cast<const uint8_t*>(a.runs + t)); p.tile = r[0]; p.n = r[2]; p.list = a.items + (int) r[1]; return p; }
    constexpr int C = F::CELLS; const int all = a.cap / C; p.tile = a.cell0 / C + t; if (p.tile >= all) p.tile -= all;
    p.cap = a.cap; p.base = p.tile * C - a.cell0; if (p.base <= -C) p.base += a.cap;                                             // token of the tile's first cell; negative if the ring starts inside this tile
    p.c0 = p.base < 0 ? -p.base : 0; const int end = a.M - p.base < C ? a.M - p.base : C, again = p.base < 0 ? a.M - p.base - a.cap : 0;                         // again: the ring came round to this tile
    p.na = end - p.c0; p.n = p.na + (again > 0 ? again : 0); p.list = nullptr;
    return p;
}

/// what is done to a head before it is stored
struct PackHead { const float* x; int step, b, D; const float* w; bool norm, turn; };      // x: value 0 of this head of token 0; b: the 32 dimensions of this thread; w: weights of the norm
/// 4 tokens x 16 cos, 4 tokens x 16 sin of frequencies i ..
XE2_FN void turn_by(const KvPackArgs& a, es::simd<int, 4> pos, int i, es::simd<float, 64>& c, es::simd<float, 64>& s) {
    const int P = a.n_rot / 2; es::simd<float, 64> cf, sf, cc, sc;
    urange<4>([&](auto k) XE2_LAMBDA {
        const int p = pos[k]; const uint8_t *f = reinterpret_cast<const uint8_t*>(a.fine + (size_t) (p & 255) * 2 * P + i), *g = reinterpret_cast<const uint8_t*>(a.coarse + (size_t) (p >> 8) * 2 * P + i);
        cf.template select<16, 1>(16 * k) = ld_cached<float, 16>(f); sf.template select<16, 1>(16 * k) = ld_cached<float, 16>(f + P * 4); cc.template select<16, 1>(16 * k) = ld_cached<float, 16>(g); sc.template select<16, 1>(16 * k) = ld_cached<float, 16>(g + P * 4);
    });
    c = cf * cc - sf * sc; s = sf * cc + cf * sc;
}
/// 4 tokens x 32 dimensions of a head: normalized and turned.  r: factor of the norm per token
XE2_FN es::simd<float, 128> pack_values(const KvPackArgs& a, const PackHead& h, es::simd<int, 4> tok, es::simd<float, 4> r) {
    es::simd<float, 128> x;
    urange<4>([&](auto k) XE2_LAMBDA { x.template select<32, 1>(32 * k) = ld_cached<float, 32>(reinterpret_cast<const uint8_t*>(h.x + (size_t) (int) tok[k] * h.step + h.b * 32)); });
    if (h.norm) {
        es::simd<float, 32> w(1.0f); if (h.w) w = ld_cached<float, 32>(reinterpret_cast<const uint8_t*>(h.w + h.b * 32));
        urange<4>([&](auto k) XE2_LAMBDA { x.template select<32, 1>(32 * k) = es::simd<float, 32>(x.template select<32, 1>(32 * k)) * (float) r[k] * w; });
    }
    if (!h.turn) return x;
    es::simd<int, 4> pos = tok + a.pos0;
    if (a.pos) urange<4>([&](auto k) XE2_LAMBDA { pos.template select<1, 1>(k) = ld_cached<int32_t, 1>(reinterpret_cast<const uint8_t*>(a.pos + (int) tok[k])); });
    es::simd<float, 64> c, s;
    if (a.rope == Rope::Interleaved) {
        turn_by(a, pos, (h.b * 32 - a.rot_at) / 2, c, s);
        es::simd<float, 64> e = x.template select<64, 2>(0), o = x.template select<64, 2>(1);
        x.template select<64, 2>(0) = es::simd<float, 64>(e * c - o * s); x.template select<64, 2>(1) = es::simd<float, 64>(e * s + o * c);
        return x;
    }
    const int P = a.n_rot / 2;
    urange<2>([&](auto u) XE2_LAMBDA {                                   // 16 dimensions at a time: the other half of their pairs is somewhere else in the head
        const int at = h.b * 32 + 16 * u - a.rot_at; const bool lower = at < P; const int i = lower ? at : at - P, other = a.rot_at + (lower ? at + P : at - P);
        es::simd<float, 64> y;
        urange<4>([&](auto k) XE2_LAMBDA { y.template select<16, 1>(16 * k) = ld_cached<float, 16>(reinterpret_cast<const uint8_t*>(h.x + (size_t) (int) tok[k] * h.step + other)); });
        if (h.norm) {
            es::simd<float, 16> w(1.0f); if (h.w) w = ld_cached<float, 16>(reinterpret_cast<const uint8_t*>(h.w + other));
            urange<4>([&](auto k) XE2_LAMBDA { y.template select<16, 1>(16 * k) = es::simd<float, 16>(y.template select<16, 1>(16 * k)) * (float) r[k] * w; });
        }
        turn_by(a, pos, i, c, s); if (lower) s = s * -1.0f;
        urange<4>([&](auto k) XE2_LAMBDA {
            es::simd<float, 16> own = x.template select<16, 1>(32 * k + 16 * u), ck = c.template select<16, 1>(16 * k), sk = s.template select<16, 1>(16 * k), yk = y.template select<16, 1>(16 * k);
            x.template select<16, 1>(32 * k + 16 * u) = es::simd<float, 16>(own * ck + yk * sk);
        });
    });
    return x;
}
/// all tokens of a group: put(cell, token, 32 values).  With a norm the threads of the group first add up the squares of the whole head
template <class Put> XE2_FN void pack_all_items(const KvPackArgs& a, const PackHead& h, const PackItems& it, const Slm& slm, Put&& put) {
    const bool mine = h.b * 32 < h.D; es::simd<int, 4> cell, tok; es::simd<float, 32> r(1.0f);
    if (mine) for (int i = 4; i < it.n; i += 4) {                        // the first four are asked for right away
        it.get(i, cell, tok); const int half = a.n_rot / 2, at = h.b * 32 - a.rot_at;
        urange<4>([&](auto k) XE2_LAMBDA { const float* p = h.x + (size_t) (int) tok[k] * h.step; fetch_l1<32>(p + h.b * 32); if (h.turn && a.rope == Rope::Neox && half >= 32) fetch_l1<32>(p + a.rot_at + (at < half ? at + half : at - half)); });
    }
    if (h.norm) {
        if (mine) {
            es::simd<float, 32> sq(0.0f);
            for (int i = 0; i < it.n; i += 4) {
                it.get(i, cell, tok); es::simd<float, 128> x;
                urange<4>([&](auto k) XE2_LAMBDA { x.template select<32, 1>(32 * k) = ld_cached<float, 32>(reinterpret_cast<const uint8_t*>(h.x + (size_t) (int) tok[k] * h.step + h.b * 32)); });
                urange<4>([&](auto k) XE2_LAMBDA {
                    es::simd<float, 32> t = x.template select<32, 1>(32 * k); t = t * t; es::simd<float, 16> t16 = es::simd<float, 16>(t.template select<16, 1>(0)) + es::simd<float, 16>(t.template select<16, 1>(16));
                    es::simd<float, 8> t8 = es::simd<float, 8>(t16.template select<8, 1>(0)) + es::simd<float, 8>(t16.template select<8, 1>(8)); es::simd<float, 4> t4 = es::simd<float, 4>(t8.template select<4, 1>(0)) + es::simd<float, 4>(t8.template select<4, 1>(4));
                    if (i + k < it.n) sq.template select<1, 1>(i + k) = (float) t4[0] + (float) t4[1] + ((float) t4[2] + (float) t4[3]);
                });
            }
            slm.template store<float, 32>((uint32_t) h.b * 128, sq);
        }
        es::barrier();
        if (!mine) return;
        es::simd<float, 32> all(0.0f); for (int j = 0; j < h.D / 32; ++j) all += slm.template load<float, 32>((uint32_t) j * 128);
        all = all * (1.0f / (float) h.D) + a.eps; r = es::inv(es::simd<float, 32>(es::sqrt(all)));
    }
    if (!mine) return;
    for (int i = 0; i < it.n; i += 4) {
        it.get(i, cell, tok); es::simd<float, 4> f = r.template select<4, 1>(i); es::simd<float, 128> x = pack_values(a, h, tok, f);
        urange<4>([&](auto k) XE2_LAMBDA { if (i + k < it.n) put((int) cell[k], (int) tok[k], es::simd<float, 32>(x.template select<32, 1>(32 * k))); });
    }
}
template <class F, bool V> XE2_FN void pack_tile(const KvPackArgs& a, int g, int t, int b, const Slm& slm) {
    const PackItems it = pack_items<F>(a, t); const int D = V ? a.Dv : a.Dk;
    PackHead h{(V ? a.v : a.k) + (size_t) g * (V ? a.v_head : a.k_head), V ? a.v_tok : a.k_tok, b, D, V ? nullptr : a.kw, !V && a.norm, !V && a.rope != Rope::Off && b * 32 >= a.rot_at && b * 32 < a.rot_at + a.n_rot};
    KvPut<F, V> p;
    if (b * 32 < D) {
        if constexpr (std::is_same_v<F, KvF16>) p.open({(V ? a.vc : a.kc) + (size_t) g * (V ? a.v_ghead : a.k_ghead) * 2, it.tile, b, D, it.n, (V ? a.v_cell : a.k_cell) * 2});
        else p.open({(V ? a.vc : a.kc) + (size_t) g * F::head_stride(D, a.cap) + (size_t) it.tile * F::tile_bytes(D), it.tile, b, D, it.n, 0});      // asks for the old bytes; the values are computed until they come
    }
    pack_all_items(a, h, it, slm, [&](int c, int, es::simd<float, 32> x) XE2_LAMBDA { p.put(c, x); });
    if (b * 32 >= D) return;
    p.close();
    if constexpr (V && std::is_same_v<F, KvQ8_0>) { es::simd<float, 1> top(p.top * 1.001f); es::simd<uint32_t, 1> bits = top.template bit_cast_view<uint32_t>(); fetch_umax(reinterpret_cast<uint32_t*>(a.vmax + g), bits[0]); }       // the stored scale may have been rounded up
}
/// one thread of the launch: kvpack_qgroups(a) + 2 * HKV * tiles groups of kvpack_width(a) threads, with kPackSlm bytes of local memory if there is a norm
constexpr int kvpack_slm(const KvPackArgs& a) { return a.norm ? kvpack_width(a) * 128 : 0; }
constexpr int kvpack_groups(const KvPackArgs& a) { return kvpack_qgroups(a) + 2 * a.HKV * a.tiles; }
template <class F> XE2_FN void kvpack_thread(const KvPackArgs& a, int grp, int b, const Slm& slm) {
    const int nq = kvpack_qgroups(a);
    if (grp < nq) {
        const int nb = (a.M + kPackTokens - 1) / kPackTokens, hd = grp / nb, m0 = (grp - hd * nb) * kPackTokens, n = a.M - m0 < kPackTokens ? a.M - m0 : kPackTokens;
        const PackItems it{0, n, 0, n, m0, 0, nullptr}; const PackHead h{a.q + (size_t) hd * a.q_head, a.q_tok, b, a.Dk, a.qw, a.norm != 0, a.rope != Rope::Off && b * 32 >= a.rot_at && b * 32 < a.rot_at + a.n_rot};
        float* out = a.qo + (size_t) hd * a.Dk + b * 32;
        pack_all_items(a, h, it, slm, [&](int, int m, es::simd<float, 32> x) XE2_LAMBDA { st<float, 32>(reinterpret_cast<uint8_t*>(out + (size_t) m * a.H * a.Dk), x); });
        return;
    }
    const int u = grp - nq, g = u / 2 % a.HKV, t = u / 2 / a.HKV;
    if (u % 2) pack_tile<F, true>(a, g, t, b, slm); else pack_tile<F, false>(a, g, t, b, slm);
}

}  // namespace strata::xe2
