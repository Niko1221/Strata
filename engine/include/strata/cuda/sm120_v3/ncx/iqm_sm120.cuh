#pragma once
// iqm_sm120.cuh — one matrix in a codebook format times M = 2, 3, 4 or 8 activation rows on Blackwell, x in 16 bits (ActQ16) or Q8_1 (ActQ81):
// IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_XS. The kernel for M = 1 is iqd_sm120.cuh; weights, codebooks, Config and PDL rules are the same.
//
//   iqm::Config c = iqm::default_config<ActQ16>(card, iqd::Format::kIQ3_XXS, 4, N, K);
//   GroupedGemv<ActQ16> g{};  g.dense = weights;  g.x = {q, meta};  g.y = y;  g.M = 4;  g.N = N;  g.K = K;
//   cudaError_t e = iqm::launch_as<iqd::Format::kIQ3_XXS, 4>(g, iqd::book_of(book), c, stream, /*pdl=*/true);
//
// SAME BITS AS M = 1: every row of y is bit for bit what iqd_sm120.cuh gives for that activation row alone, if both use the same `split`. rows, warps, burst and M do not
// matter: the order of the additions depends on split only.
//
// The inner loop is iqm::detail::add_chunk_rows<F, Act, M, R>(): it takes the loaded words of R rows and adds their product with M activation rows to an array of
// sums. It knows nothing about grids, blocks or launches, so a kernel for several matrices can use it with iqd's decoders (load, decode, half).
#include "iqd_sm120.cuh"
#include "mma16_sm120.cuh"

namespace strata::cuda::sm120_v3::iqm {

struct Config : iqd::Config {  // rows, split, warps, burst, ctas, loads_first, early_trigger as in iqd_sm120.cuh
    bool cores = false;        // the tensor-core kernel: x in 16 bits, M = 3, 4, 8; `rows` = 8 or 16 (16 only for M = 8) rows per tile, at most 8 warps per block, no burst
    bool small = false;        // the builds with at most 64 registers per thread, for cards with few SMs: rows = 1, or cores with rows = 8 and M = 3, 4; no burst
};
using iqd::Book;
using iqd::Format;

namespace detail {
using iqd::detail::Args;
using iqd::detail::Decoded;
using iqd::detail::kMaxWarps;

__device__ __forceinline__ std::uint32_t word(const uint4& v, int i) { return i == 0 ? v.x : i == 1 ? v.y : i == 2 ? v.z : v.w; }

template <int M> constexpr int kSlots = M == 3 ? 4 : M;  // sums per weight row: a power of two, because the sum over the lanes halves their number at every step

// acc[r * kSlots<M> + m] += (32 weights of row r) * (values 32 b .. 32 b + 31 of activation row m). x: row 0; row m starts K values and K / 32 metas later. unit: the codebook's
// factor. A lane without work passes live = false and any valid b. Every weight is decoded once. Only kStep activation rows are held at a time: the sums rotate, so that
// a step always works on the first kStep of each weight row, and everything is back in place at the end.
template <class F, class Act, int M, int R, int kStep = M == 3 ? 3 : M == 2 || std::is_same<Act, ActQ16>::value || R == 4 ? 2 : 4>
__device__ __forceinline__ void add_chunk_rows(const Act& x, int K, float unit, const typename F::Raw (&raw)[R], const int (&odd)[R], int b, bool live, const std::uint32_t* tab,
                                               const std::uint32_t* level, float (&acc)[R * kSlots<M>]) {
    static_assert(M % kStep == 0, "kStep divides M");
    constexpr bool kQ16 = std::is_same<Act, ActQ16>::value;
    Decoded d[R];
    float scale[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        d[r] = F::decode(raw[r], b & 7, odd[r], tab, level);
        scale[r] = q4::half_bits(F::half(raw[r]));
    }
#pragma unroll 1
    for (int m0 = 0; m0 < M; m0 += kStep) {
#pragma unroll
        for (int k = 0; k < kStep; ++k) {
            const auto* q = x.q + static_cast<std::size_t>(m0 + k) * K + 32 * b;
            const float xs = live ? x.meta[static_cast<std::size_t>(m0 + k) * (K >> 5) + b].scale * unit : 0.0f;  // the products in iqd's order: same bits
            uint4 v[kQ16 ? 4 : 2];
#pragma unroll
            for (int i = 0; i < (kQ16 ? 4 : 2); ++i) v[i] = reinterpret_cast<const uint4*>(q)[i];
#pragma unroll
            for (int r = 0; r < R; ++r) {
                int s[2] = {0, 0};  // weights 0-15 and 16-31
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    if constexpr (kQ16) s[i >> 2] = dp2a_hi_ss(word(v[i >> 1], 2 * (i & 1) + 1), d[r].w[i], dp2a_lo_ss(word(v[i >> 1], 2 * (i & 1)), d[r].w[i], s[i >> 2]));
                    else s[i >> 2] = dp4a_ss(d[r].w[i], word(v[i >> 2], i & 3), s[i >> 2]);
                }
                float f;  // k * sum stays below 2^31 with the levels of IQ1 to IQ3, but not with those of IQ4_XS and 16-bit x
                if constexpr (kQ16 && std::is_same<F, iqd::detail::IQ4_XS>::value) f = small_int_to_float(d[r].k0) * static_cast<float>(s[0] + s[1]);
                else f = static_cast<float>(F::kTwoScales ? d[r].k0 * s[0] + d[r].k1 * s[1] : d[r].k0 * (s[0] + s[1]));
                acc[r * kSlots<M> + k] = fmaf(xs * scale[r], f, acc[r * kSlots<M> + k]);
            }
        }
        if constexpr (kStep < M) {  // the first kStep sums of each row move behind the others
#pragma unroll
            for (int r = 0; r < R; ++r) {
                float turn[M];
#pragma unroll
                for (int m = 0; m < M; ++m) turn[m] = acc[r * kSlots<M> + (m + kStep) % M];
#pragma unroll
                for (int m = 0; m < M; ++m) acc[r * kSlots<M> + m] = turn[m];
            }
        }
    }
}

// The row streams of iqd_rows for M activation rows. kChunks = 0: a warp walks along its rows, the next chunk always under way, and may share a row group with other
// warps (kSplit). kChunks > 0: every warp owns R rows of exactly so many chunks and loads all of them before the wait.
// Registers: ptxas squeezes instances that need a little more than 64 into 64 and then spills a few bytes. 128 is what 16 warps per block leave.
// kRegs = 64: the build for small cards, which holds one activation row at a time.
template <class F, class Act, int M, int R, bool kSplit, int kChunks, int kRegs = 128>
__global__ __maxnreg__(kRegs) void iqm_rows(const Args<Act> a) {
    constexpr int kSlot = kSlots<M>, kOut = R * kSlot;
    __shared__ __align__(16) std::uint32_t s_table[F::kTable ? F::kTable / 4 : 4];
    __shared__ float s_part[kSplit ? kMaxWarps : 1][kOut];
    const bool triggers = iqd::detail::trigger_early_or_first(a);
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int team_warp = kSplit ? warp & ((1 << a.log2_split) - 1) : 0, teams_here = static_cast<int>(blockDim.x >> 5) >> a.log2_split;
    const int team = static_cast<int>(blockIdx.x) + static_cast<int>(gridDim.x) * (warp >> a.log2_split), stride = static_cast<int>(gridDim.x) * teams_here;
    const int chunks = kChunks ? kChunks : (a.units + 31) >> 5, lo = kSplit ? chunks * team_warp >> a.log2_split : 0, hi = kSplit ? chunks * (team_warp + 1) >> a.log2_split : chunks;
    const std::size_t row_bytes = static_cast<std::size_t>((a.units >> 3) * F::kBytes);
    const std::uint32_t base_low = static_cast<std::uint32_t>(reinterpret_cast<std::uintptr_t>(a.weights));

    using Raw = typename F::Raw;
    const auto odd_of = [&](int row, int b) {  // address & 2 of the fields that start 2 bytes after a multiple of 4 in the block
        return static_cast<int>((base_low + static_cast<std::uint32_t>(row) * static_cast<std::uint32_t>(row_bytes) + static_cast<std::uint32_t>((b >> 3) * F::kBytes) + 2u) & 2u);
    };
    const auto unit_of = [&](int c, bool& live) {  // lanes past the end of a row read unit 0 again and count it with weight 0
        const int b = 32 * c + lane;
        live = b < a.units;
        return live ? b : 0;
    };
    const auto stage = [&](Raw (&to)[R], int g, int c) {
        bool live;
        const int b = unit_of(c, live);
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const int row = min(g * R + r, a.N - 1);
            to[r] = F::load(a.weights + static_cast<std::size_t>(row) * row_bytes + (b >> 3) * F::kBytes, b & 7, odd_of(row, b));
        }
    };

    Raw raw[kChunks ? kChunks : 2][R];
    int g = team, c = lo;
    const bool busy = g < a.groups && lo < hi;
    if (busy) {  // on its way while the kernel in front finishes
#pragma unroll
        for (int i = 0; i < (kChunks ? kChunks : 1); ++i) stage(raw[i], g, c + i);
    }
    iqd::detail::copy_book<F>(s_table, a.table);
    if (!triggers) pdl_wait();
    else if (a.loads_first) pdl_wait_fence_trigger();

    const std::uint32_t level[4] = {a.level[0], a.level[1], a.level[2], a.level[3]};
    float acc[kOut];
#pragma unroll
    for (int i = 0; i < kOut; ++i) acc[i] = 0.0f;
    const auto multiply = [&](const Raw (&now)[R], int chunk) {
        bool live;
        const int b = unit_of(chunk, live);
        int odd[R];
#pragma unroll
        for (int r = 0; r < R; ++r) odd[r] = odd_of(min(g * R + r, a.N - 1), b);
        add_chunk_rows<F, Act, M, R, kRegs <= 64 ? 1 : M == 3 ? (kChunks >= 3 ? 1 : 3) : M == 2 || std::is_same<Act, ActQ16>::value || R == 4 || kChunks == 4 ? 2 : 4>(a.x, a.K, a.unit, now, odd, b, live, s_table, level, acc);
    };
    const auto finish = [&] {
        q4::fold<kOut, 32>(acc, lane);
        if (lane < kOut) {
            const int o = q4::fold_first<kOut, 32>(lane), row = g * R + o / kSlot;
            if constexpr (kSplit) s_part[warp][o] = acc[0];
            else if (row < a.N && o % kSlot < M) a.y[static_cast<std::size_t>(o % kSlot) * a.N + row] = acc[0];
        }
#pragma unroll
        for (int i = 0; i < kOut; ++i) acc[i] = 0.0f;
    };
    if (busy) {
        if constexpr (kChunks > 0) {
#pragma unroll
            for (int i = 0; i < kChunks; ++i) multiply(raw[i], i);
            finish();
        } else {
#pragma unroll 1
            for (;;) {
                const bool done = c + 1 >= hi;
                const int next_c = done ? lo : c + 1, next_g = done ? g + stride : g;
                const bool more = next_g < a.groups && !(kSplit && done);
                if (more) stage(raw[1], next_g, next_c);
                multiply(raw[0], c);
                if (done) finish();
                if (!more) break;
#pragma unroll
                for (int r = 0; r < R; ++r) raw[0][r] = raw[1][r];
                c = next_c;
                g = next_g;
            }
        }
    }
    if constexpr (kSplit) {  // every team had one row group: add its slices
        __syncthreads();
        if (team_warp == 0 && lane < kOut && team < a.groups) {
            const int row = team * R + lane / kSlot;
            float v = 0.0f;
#pragma unroll 1
            for (int s = 0; s < 1 << a.log2_split; ++s) v += s_part[warp + s][lane];
            if (row < a.N && lane % kSlot < M) a.y[static_cast<std::size_t>(lane % kSlot) * a.N + row] = v;
        }
    }
}

// ---- on the INT8 tensor cores ----
// Lane t of four takes weights 8 t .. 8 t + 7 of every unit of 32: one entry of the codebook (IQ3: two) and its signs, for the most part a byte or two of their own in the
// block. In the MMA they are columns 4 t .. 4 t + 3 and 4 t + 16 .. 4 t + 19; x goes through the same permutation, so nothing moves between lanes.
// load(p, q, t, odd): unit q of the block at p; words(): signed bytes; scale(half): the integer scale of weights 0-15 or 16-31; Head: what the whole block shares.
namespace cores {
using iqd::detail::Four;
using iqd::detail::join;
using iqd::detail::kOther;
using iqd::detail::load16;
using iqd::detail::load8;
using iqd::detail::negate4;
using iqd::detail::pick8;
// Four bytes at an even address, as in iqd. The second word is loaded only where it is needed (all rows of a tile agree on that if K / 256 is even).
__device__ __forceinline__ Four load_four(const std::uint8_t* p, int odd) {
    Four r;
    r.a = r.b = iqd::detail::load32(p - odd);
    if (odd) r.b = iqd::detail::load32(p + 2);
    return r;
}
// Table look-ups. The compiler likes to shift an index before it cuts it out, and then needs a third instruction for the base in shared memory. Cut out first, shift and
// base are one LEA. The inline assembly only keeps that order.
__device__ __forceinline__ std::uint32_t cut(std::uint32_t v, std::uint32_t mask) {
    std::uint32_t r;
    asm("and.b32 %0, %1, %2;" : "=r"(r) : "r"(v), "r"(mask));
    return r;
}
__device__ __forceinline__ std::uint32_t down(std::uint32_t v, std::uint32_t by) {
    std::uint32_t r;
    asm("shr.u32 %0, %1, %2;" : "=r"(r) : "r"(v), "r"(by));
    return r;
}
struct PlainHead {
    using Head = std::uint32_t;
    static __device__ __forceinline__ Head load_head(const std::uint8_t* p) { return load16(p); }
    static __device__ __forceinline__ std::uint32_t half_of(const Head& h) { return h; }
};
struct IQ2_XXS : PlainHead {
    using Base = iqd::detail::IQ2_XXS;
    struct Raw { std::uint32_t code; Four sign; };
    static __device__ __forceinline__ Raw load(const std::uint8_t* p, int q, int t, int odd) { return {load8(p + 2 + 8 * q + t), load_four(p + 6 + 8 * q, odd)}; }
    static __device__ __forceinline__ void words(const Raw& r, int t, int odd, const std::uint32_t* tab, const std::uint32_t* level, std::uint32_t (&w)[2]) {
        pick8(w, tab[128 + r.code] ^ tab[cut(join(r.sign.a, r.sign.b, odd) >> (7 * t), 127u)], level);
    }
    static __device__ __forceinline__ int scale(const Raw& r, const Head&, int, int odd, int) { return static_cast<int>(2 * (join(r.sign.a, r.sign.b, odd) >> 28) + 1); }
};
struct IQ2_XS : PlainHead {
    using Base = iqd::detail::IQ2_XS;
    struct Raw { std::uint32_t x, s; };
    static __device__ __forceinline__ Raw load(const std::uint8_t* p, int q, int t, int) { return {load16(p + 2 + 8 * q + 2 * t), load8(p + 66 + q)}; }
    static __device__ __forceinline__ void words(const Raw& r, int, int, const std::uint32_t* tab, const std::uint32_t* level, std::uint32_t (&w)[2]) { pick8(w, tab[128 + cut(r.x, 511u)] ^ tab[down(r.x, 9u)], level); }
    static __device__ __forceinline__ int scale(const Raw& r, const Head&, int, int, int half) { return static_cast<int>(2 * (r.s >> (4 * half) & 15u) + 1); }
};
struct IQ2_S : PlainHead {
    using Base = iqd::detail::IQ2_S;
    struct Raw { std::uint32_t code, sign, high, s; };
    static __device__ __forceinline__ Raw load(const std::uint8_t* p, int q, int t, int) { return {load8(p + 2 + 4 * q + t), load8(p + 34 + 4 * q + t), load8(p + 66 + q), load8(p + 74 + q)}; }
    static __device__ __forceinline__ void words(const Raw& r, int t, int, const std::uint32_t* tab, const std::uint32_t* level, std::uint32_t (&w)[2]) {
        pick8(w, tab[256 + (r.code | (r.high << (8 - 2 * t) & 0x300u))] ^ tab[r.sign], level);
    }
    static __device__ __forceinline__ int scale(const Raw& r, const Head&, int, int, int half) { return static_cast<int>(2 * (r.s >> (4 * half) & 15u) + 1); }
};
struct IQ3_XXS : PlainHead {
    using Base = iqd::detail::IQ3_XXS;
    struct Raw { std::uint32_t x; Four sign; };
    static __device__ __forceinline__ Raw load(const std::uint8_t* p, int q, int t, int odd) { return {load16(p + 2 + 8 * q + 2 * t), load_four(p + 66 + 4 * q, odd)}; }
    static __device__ __forceinline__ void words(const Raw& r, int t, int odd, const std::uint32_t* tab, const std::uint32_t*, std::uint32_t (&w)[2]) {
        const uint2 mask = reinterpret_cast<const uint2*>(tab)[cut(join(r.sign.a, r.sign.b, odd) >> (7 * t), 127u)];
        w[0] = negate4(tab[256 + cut(r.x, 255u)], mask.x);
        w[1] = negate4(tab[256 + down(r.x, 8u)], mask.y);
    }
    static __device__ __forceinline__ int scale(const Raw& r, const Head&, int, int odd, int) { return static_cast<int>(2 * (join(r.sign.a, r.sign.b, odd) >> 28) + 1); }
};
struct IQ3_S : PlainHead {
    using Base = iqd::detail::IQ3_S;
    struct Raw { std::uint32_t x, sign, high, s; };
    static __device__ __forceinline__ Raw load(const std::uint8_t* p, int q, int t, int) { return {load16(p + 2 + 8 * q + 2 * t), load8(p + 74 + 4 * q + t), load8(p + 66 + q), load8(p + 106 + (q >> 1))}; }
    static __device__ __forceinline__ void words(const Raw& r, int t, int, const std::uint32_t* tab, const std::uint32_t*, std::uint32_t (&w)[2]) {
        const uint2 mask = reinterpret_cast<const uint2*>(tab)[r.sign];
        w[0] = negate4(tab[512 + ((r.x & 255u) | (r.high << (8 - 2 * t) & 256u))], mask.x);
        w[1] = negate4(tab[512 + ((r.x >> 8) | (r.high << (7 - 2 * t) & 256u))], mask.y);
    }
    static __device__ __forceinline__ int scale(const Raw& r, const Head&, int q, int, int) { return static_cast<int>(2 * (r.s >> (4 * (q & 1)) & 15u) + 1); }
};
struct IQ1_S : PlainHead {
    using Base = iqd::detail::IQ1_S;
    struct Raw { std::uint32_t code, h; };
    static __device__ __forceinline__ Raw load(const std::uint8_t* p, int q, int t, int) { return {load8(p + 2 + 4 * q + t), load16(p + 34 + 2 * q)}; }
    static __device__ __forceinline__ void words(const Raw& r, int t, int, const std::uint32_t* tab, const std::uint32_t* level, std::uint32_t (&w)[2]) {
        pick8(w, tab[r.code | (r.h >> (3 * t) & 7u) << 8] ^ (r.h >> 15 ? kOther : 0u), level);
    }
    static __device__ __forceinline__ int scale(const Raw& r, const Head&, int, int, int) { return static_cast<int>(2 * (r.h >> 12 & 7u) + 1); }
};
struct IQ1_M {
    using Base = iqd::detail::IQ1_M;
    using Head = uint2;
    static __device__ __forceinline__ Head load_head(const std::uint8_t* p) { return __ldcs(reinterpret_cast<const uint2*>(p + 48)); }
    static __device__ __forceinline__ std::uint32_t half_of(const Head& h) { return Base::half({0u, 0u, h}); }
    struct Raw { std::uint32_t code, n; };
    static __device__ __forceinline__ Raw load(const std::uint8_t* p, int q, int t, int) { return {load8(p + 4 * q + t), load16(p + 32 + 2 * q)}; }
    static __device__ __forceinline__ void words(const Raw& r, int t, int, const std::uint32_t* tab, const std::uint32_t* level, std::uint32_t (&w)[2]) {
        const std::uint32_t v = r.n >> (4 * t);
        pick8(w, tab[r.code | (v & 7u) << 8] ^ (v & 8u ? kOther : 0u), level);
    }
    static __device__ __forceinline__ int scale(const Raw&, const Head& h, int q, int, int half) { return static_cast<int>(2 * ((q & 4 ? h.y : h.x) >> ((q & 2 ? 16 : 0) + 6 * (q & 1) + 3 * half) & 7u) + 1); }
};

// A stage: kUnits units, half a block or a whole one, of kTile rows: row grp of the tile, with 16 rows also row grp + 8.
template <class F, int kTile, int kUnits> struct Stage { typename F::Head head[kTile / 8]; typename F::Raw unit[kTile / 8][kUnits]; };

template <class F, int kTile, int kUnits>
__device__ __forceinline__ void load_stage(Stage<F, kTile, kUnits>& to, int j, const std::uint8_t* row, int st, int t, int odd) {
    const std::uint8_t* block = row + (kUnits * st >> 3) * F::Base::kBytes;
    to.head[j] = F::load_head(block);
#pragma unroll
    for (int s = 0; s < kUnits; ++s) to.unit[j][s] = F::load(block, (kUnits * st & 7) + s, t, odd);
}

template <int M> __device__ __forceinline__ int token_of(int i) { return M == 3 ? min(i & 3, 2) : i & (M - 1); }  // of column i; spare columns repeat a token
__device__ __forceinline__ void product(const std::uint32_t (&m)[4], const std::uint32_t (&high)[2], const std::uint32_t (&low)[2], int (&c)[4]) {  // exact: q = 256 * (q >> 8) + (q & 255)
    int l[4];
    mma16::detail::mma<false>(c, m, high[0], high[1]);
    mma16::detail::mma<true>(l, m, low[0], low[1]);
#pragma unroll
    for (int k = 0; k < 4; ++k) c[k] = (c[k] << 8) + l[k];
}

// acc[j][k] += the product of the stage's weights in row grp + 8 j with activation row 2 t + k (M = 4: (2 t + k) & 3; there lanes t and t ^ 2 each have a part of the sum
// if the format has two scales or the tile 8 rows, else the same sum).
// Tiles of 8 rows. M up to 4: rows 0-7 of the MMA have one unit and rows 8-15 the next one; columns 0-3 are x for the first, columns 4-7 for the second. M = 8: rows 0-7 have
// weights 0-15 of a unit, rows 8-15 weights 16-31.
template <class F, int M, int kUnits>
__device__ __forceinline__ void add_stage(const ActQ16& x, int K, float unit, const Stage<F, 8, kUnits>& now, const int (&odd)[1], int st, int grp, int t, const std::uint32_t* tab, const std::uint32_t* level, float (&acc)[1][2]) {
    constexpr bool kTwo = F::Base::kTwoScales;
    constexpr int kStep = M <= 4 ? 2 : 1;
    const std::int16_t* xq = x.q + static_cast<std::size_t>(token_of<M>(grp)) * K + 32 * (kUnits * st + (M <= 4 ? grp >> 2 : 0)) + 8 * t;
    const float d = q4::half_bits(F::half_of(now.head[0])) * unit;
    const int at = M <= 4 ? t >> 1 : 0;  // of each two units the one whose results this lane scales
    const Q81Meta* const e[2] = {x.meta + (static_cast<std::size_t>(token_of<M>(2 * t)) * (K >> 5) + (kUnits * st + at)), x.meta + (static_cast<std::size_t>(token_of<M>(2 * t + 1)) * (K >> 5) + (kUnits * st + at))};
#pragma unroll
    for (int s = 0; s < kUnits; s += kStep) {
        std::uint32_t w[2][2] = {{0u, 0u}, {0u, 0u}};
#pragma unroll
        for (int i = 0; i < kStep; ++i) F::words(now.unit[0][s + i], t, odd[0], tab, level, w[i]);
        const uint4 v = *reinterpret_cast<const uint4*>(xq + 32 * s);
        const std::uint32_t high[2] = {__byte_perm(v.x, v.y, 0x7531), __byte_perm(v.z, v.w, 0x7531)}, low[2] = {__byte_perm(v.x, v.y, 0x6420), __byte_perm(v.z, v.w, 0x6420)};
        const int q = (kUnits * st & 7) + s + at;
        const auto k_of = [&](int half) {
            const int k = F::scale(now.unit[0][s], now.head[0], q, odd[0], half);
            return M <= 4 && at ? F::scale(now.unit[0][s + kStep - 1], now.head[0], q, odd[0], half) : k;
        };
        int sum[2];
        if constexpr (M == 8) {
            const std::uint32_t m[4] = {t < 2 ? w[0][0] : 0u, t < 2 ? 0u : w[0][0], t < 2 ? w[0][1] : 0u, t < 2 ? 0u : w[0][1]};
            int c[4];
            product(m, high, low, c);
            const int k0 = k_of(0), k1 = kTwo ? k_of(1) : k0;
            sum[0] = k0 * c[0] + k1 * c[2];
            sum[1] = k0 * c[1] + k1 * c[3];
        } else {
            const std::uint32_t m[4] = {w[0][0], w[1][0], w[0][1], w[1][1]};
            sum[0] = sum[1] = 0;
#pragma unroll
            for (int half = 0; half < (kTwo ? 2 : 1); ++half) {
                const std::uint32_t keep = !kTwo || (t >> 1) == half ? 0xFFFFFFFFu : 0u, h[2] = {high[0] & keep, high[1] & keep}, l[2] = {low[0] & keep, low[1] & keep};
                int c[4];
                product(m, h, l, c);
                const int k = k_of(half);
                sum[0] += k * (at ? c[2] : c[0]);
                sum[1] += k * (at ? c[3] : c[1]);
            }
        }
#pragma unroll
        for (int k = 0; k < 2; ++k) acc[0][k] = fmaf(e[k][s].scale * d, static_cast<float>(sum[k]), acc[0][k]);
    }
}
// Tiles of 16 rows.
template <class F, int M, int kUnits>
__device__ __forceinline__ void add_stage(const ActQ16& x, int K, float unit, const Stage<F, 16, kUnits>& now, const int (&odd)[2], int st, int grp, int t, const std::uint32_t* tab, const std::uint32_t* level, float (&acc)[2][2]) {
    constexpr bool kTwo = F::Base::kTwoScales, kSpread = kTwo && M == 4;  // kSpread: columns 0-3 of the MMA see weights 0-15 only, columns 4-7 see weights 16-31
    const std::int16_t* xq = x.q + static_cast<std::size_t>(grp & (M - 1)) * K + 32 * kUnits * st + 8 * t;
    const float d[2] = {q4::half_bits(F::half_of(now.head[0])) * unit, q4::half_bits(F::half_of(now.head[1])) * unit};
    const Q81Meta* const e[2] = {x.meta + (static_cast<std::size_t>((2 * t) & (M - 1)) * (K >> 5) + kUnits * st), x.meta + (static_cast<std::size_t>((2 * t + 1) & (M - 1)) * (K >> 5) + kUnits * st)};
#pragma unroll
    for (int s = 0; s < kUnits; ++s) {
        const int q = (kUnits * st & 7) + s;
        std::uint32_t w[2][2];
#pragma unroll
        for (int j = 0; j < 2; ++j) F::words(now.unit[j][s], t, odd[j], tab, level, w[j]);
        uint4 v = *reinterpret_cast<const uint4*>(xq + 32 * s);
        if (kSpread && (t >> 1) != (grp >> 2)) v.x = v.y = v.z = v.w = 0u;
        const std::uint32_t high[2] = {__byte_perm(v.x, v.y, 0x7531), __byte_perm(v.z, v.w, 0x7531)}, low[2] = {__byte_perm(v.x, v.y, 0x6420), __byte_perm(v.z, v.w, 0x6420)};
        int sum[2][2];  // with the integer scales
        if constexpr (kTwo && !kSpread) {
#pragma unroll
            for (int j = 0; j < 2; ++j) {  // weights 0-15 of a row in row grp of the MMA, 16-31 in row grp + 8
                const std::uint32_t m[4] = {t < 2 ? w[j][0] : 0u, t < 2 ? 0u : w[j][0], t < 2 ? w[j][1] : 0u, t < 2 ? 0u : w[j][1]};
                int c[4];
                product(m, high, low, c);
                const int k0 = F::scale(now.unit[j][s], now.head[j], q, odd[j], 0), k1 = F::scale(now.unit[j][s], now.head[j], q, odd[j], 1);
                sum[j][0] = k0 * c[0] + k1 * c[2];
                sum[j][1] = k0 * c[1] + k1 * c[3];
            }
        } else {
            const std::uint32_t m[4] = {w[0][0], w[1][0], w[0][1], w[1][1]};
            int c[4];
            product(m, high, low, c);
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int k = F::scale(now.unit[j][s], now.head[j], q, odd[j], kSpread ? t >> 1 : 0);
                sum[j][0] = k * c[2 * j];
                sum[j][1] = k * c[2 * j + 1];
            }
        }
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            const float xs = e[k][s].scale;
#pragma unroll
            for (int j = 0; j < 2; ++j) acc[j][k] = fmaf(xs * d[j], static_cast<float>(sum[j][k]), acc[j][k]);
        }
    }
}
constexpr int kMaxCoreWarps = 8;
}  // namespace cores

// The walk of iqm_rows with tiles of 8 or 16 rows.
template <class F, int M, int kTile, int kUnits, bool kSplit, int kRegs = 128>
__global__ __maxnreg__(kRegs) void iqm_cores(const Args<ActQ16> a) {
    constexpr int kHeld = kTile / 8;  // rows per lane
    using B = typename F::Base;
    __shared__ __align__(16) std::uint32_t s_table[B::kTable / 4];
    __shared__ float s_part[kSplit ? cores::kMaxCoreWarps : 1][32][2 * kHeld];
    const bool triggers = iqd::detail::trigger_early_or_first(a);
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, grp = lane >> 2, t = lane & 3;
    const int team_warp = kSplit ? warp & ((1 << a.log2_split) - 1) : 0, teams_here = static_cast<int>(blockDim.x >> 5) >> a.log2_split;
    const int team = static_cast<int>(blockIdx.x) + static_cast<int>(gridDim.x) * (warp >> a.log2_split), stride = static_cast<int>(gridDim.x) * teams_here;
    const int stages = a.units / kUnits, lo = kSplit ? stages * team_warp >> a.log2_split : 0, hi = kSplit ? stages * (team_warp + 1) >> a.log2_split : stages;
    const std::size_t row_bytes = static_cast<std::size_t>((a.units >> 3) * B::kBytes);
    const std::uint32_t base_low = static_cast<std::uint32_t>(reinterpret_cast<std::uintptr_t>(a.weights));
    const auto row_of = [&](int g, int j) { return min(kTile * g + grp + 8 * j, a.N - 1); };
    const auto odd_of = [&](int row, int st) {
        return static_cast<int>((base_low + static_cast<std::uint32_t>(row) * static_cast<std::uint32_t>(row_bytes) + static_cast<std::uint32_t>((kUnits * st >> 3) * B::kBytes) + 2u) & 2u);
    };
    const auto stage = [&](cores::Stage<F, kTile, kUnits>& to, int g, int st) {
#pragma unroll
        for (int j = 0; j < kHeld; ++j) {
            const int row = row_of(g, j);
            cores::load_stage<F, kTile, kUnits>(to, j, a.weights + static_cast<std::size_t>(row) * row_bytes, st, t, odd_of(row, st));
        }
    };
    cores::Stage<F, kTile, kUnits> now, ahead;  // copied after every step: two buffers that swap their roles were 3 to 10% slower, although that saves the copies
    int g = team, c = lo;
    const bool busy = g < a.groups && lo < hi;
    if (busy) stage(now, g, c);  // on its way while the kernel in front finishes
    iqd::detail::copy_book<B>(s_table, a.table);
    if (!triggers) pdl_wait();
    else if (a.loads_first) pdl_wait_fence_trigger();

    const std::uint32_t level[4] = {a.level[0], a.level[1], a.level[2], a.level[3]};
    float acc[kHeld][2];
#pragma unroll
    for (int i = 0; i < 2 * kHeld; ++i) acc[i >> 1][i & 1] = 0.0f;
    const auto store = [&](int tile, int i, float v) {
        const int m = 2 * t + (i & 1), row = kTile * tile + grp + 8 * (i >> 1);
        if (m < M && row < a.N) a.y[static_cast<std::size_t>(m) * a.N + row] = v;
    };
    if (busy) {
#pragma unroll 1
        for (;;) {
            const bool done = c + 1 >= hi;
            const int next_c = done ? lo : c + 1, next_g = done ? g + stride : g;
            const bool more = next_g < a.groups && !(kSplit && done);
            if (more) stage(ahead, next_g, next_c);
            int odd[kHeld];
#pragma unroll
            for (int j = 0; j < kHeld; ++j) odd[j] = odd_of(row_of(g, j), c);
            cores::add_stage<F, M, kUnits>(a.x, a.K, a.unit, now, odd, c, grp, t, s_table, level, acc);
            if (done) {
#pragma unroll
                for (int i = 0; i < 2 * kHeld; ++i) {
                    float& v = acc[i >> 1][i & 1];
                    if (M <= 4 && (B::kTwoScales || kTile == 8)) v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
                    if constexpr (kSplit) s_part[warp][lane][i] = v;
                    else store(g, i, v);
                    v = 0.0f;
                }
            }
            if (!more) break;
            now = ahead;
            c = next_c;
            g = next_g;
        }
    }
    if constexpr (kSplit) {  // every team had one tile: add its slices
        __syncthreads();
        if (team_warp == 0 && team < a.groups) {
#pragma unroll
            for (int i = 0; i < 2 * kHeld; ++i) {
                float v = 0.0f;
#pragma unroll 1
                for (int s = 0; s < 1 << a.log2_split; ++s) v += s_part[warp + s][lane][i];
                store(team, i, v);
            }
        }
    }
}
}  // namespace detail

template <Format F> struct CoreOf;
template <> struct CoreOf<Format::kIQ1_S> { using type = detail::cores::IQ1_S; };
template <> struct CoreOf<Format::kIQ1_M> { using type = detail::cores::IQ1_M; };
template <> struct CoreOf<Format::kIQ2_XXS> { using type = detail::cores::IQ2_XXS; };
template <> struct CoreOf<Format::kIQ2_XS> { using type = detail::cores::IQ2_XS; };
template <> struct CoreOf<Format::kIQ2_S> { using type = detail::cores::IQ2_S; };
template <> struct CoreOf<Format::kIQ3_XXS> { using type = detail::cores::IQ3_XXS; };
template <> struct CoreOf<Format::kIQ3_S> { using type = detail::cores::IQ3_S; };

template <class Act> using KernelFn = void (*)(detail::Args<Act>);

// The compiled instances: rows 1, 2, 4 (4 only up to M = 4), each with and without split; burst with rows 1, 2 and up to 4 (rows 2: 3) chunks of 1024 columns.
template <Format F, int M, class Act>
inline KernelFn<Act> kernel_as(int rows, bool split, bool small = false) {
    using D = typename iqd::DecoderOf<F>::type;
    if (small) return rows != 1 ? nullptr : split ? detail::iqm_rows<D, Act, M, 1, true, 0, 64> : detail::iqm_rows<D, Act, M, 1, false, 0, 64>;
    if (rows == 1) return split ? detail::iqm_rows<D, Act, M, 1, true, 0> : detail::iqm_rows<D, Act, M, 1, false, 0>;
    if (rows == 2) return split ? detail::iqm_rows<D, Act, M, 2, true, 0> : detail::iqm_rows<D, Act, M, 2, false, 0>;
    if constexpr (M <= 4) {
        if (rows == 4) return split ? detail::iqm_rows<D, Act, M, 4, true, 0> : detail::iqm_rows<D, Act, M, 4, false, 0>;
    }
    return nullptr;
}
template <Format F, int M, class Act>
inline KernelFn<Act> burst_as(int rows, int chunks) {  // not for IQ4_XS: one of these instances would spill
  if constexpr (F == Format::kIQ4_XS) return nullptr;
  else {
    using D = typename iqd::DecoderOf<F>::type;
    if (rows == 1) return chunks == 1 ? detail::iqm_rows<D, Act, M, 1, false, 1> : chunks == 2 ? detail::iqm_rows<D, Act, M, 1, false, 2> : chunks == 3 ? detail::iqm_rows<D, Act, M, 1, false, 3> : chunks == 4 ? detail::iqm_rows<D, Act, M, 1, false, 4> : nullptr;
    if (rows == 2) return chunks == 1 ? detail::iqm_rows<D, Act, M, 2, false, 1> : chunks == 2 ? detail::iqm_rows<D, Act, M, 2, false, 2> : chunks == 3 ? detail::iqm_rows<D, Act, M, 2, false, 3> : nullptr;
    return nullptr;
  }
}

template <Format F, int M, class Act>
inline KernelFn<Act> cores_as(bool split, int tile, bool small = false) {  // IQ4_XS: mma16_sm120.cuh. M = 3, 4: tiles of 8 rows; M = 8: 8 or 16, IQ2_XXS only 16 (with 8 it would spill)
    if constexpr (F == Format::kIQ4_XS || !std::is_same<Act, ActQ16>::value || M == 2) return nullptr;  // M = 2: the direct loads win
    else {
        using C = typename CoreOf<F>::type;
        if (small) {
            constexpr int kUnits = F == Format::kIQ1_S || F == Format::kIQ2_XS || F == Format::kIQ3_XXS ? 4 : 2;  // with 4 the other formats would spill
            if constexpr (M <= 4) return tile != 8 ? nullptr : split ? detail::iqm_cores<C, M, 8, kUnits, true, 64> : detail::iqm_cores<C, M, 8, kUnits, false, 64>;
            else return nullptr;
        }
        if constexpr (M == 8) {
            if (tile == 16) return split ? detail::iqm_cores<C, M, 16, 4, true> : detail::iqm_cores<C, M, 16, 4, false>;
        }
        if constexpr (M <= 4 || F != Format::kIQ2_XXS) {
            if (tile == 8) return split ? detail::iqm_cores<C, M, 8, 8, true> : detail::iqm_cores<C, M, 8, 8, false>;
        }
        return nullptr;
    }
}

// Returns cudaErrorInvalidValue, and launches nothing, for anything but one matrix with this M, and for a bad configuration or alignment.
template <Format F, int M, class Act>
inline cudaError_t launch_as(const GroupedGemv<Act>& g, const Book& book, const Config& c, cudaStream_t stream, bool pdl) {
    static_assert(M == 2 || M == 3 || M == 4 || M == 8, "M is 2, 3, 4 or 8; M = 1: iqd::launch_as");
    static_assert(!std::is_same<Act, ActF32>::value, "x in 16 bits or Q8_1");
    const auto bad = [](const void* p) { return p == nullptr || (reinterpret_cast<std::uintptr_t>(p) & 15u) != 0; };
    if (g.M != M || g.sum || bad(g.dense) || bad(iqd::detail::x_pointer(g.x)) || !g.y || g.N < 1 || g.K < 256 || g.K % 256 != 0 || c.warps < 1 || c.warps > 16 || c.split < 1 || c.warps % c.split != 0 || (c.burst && c.split != 1) ||
        (iqd::DecoderOf<F>::type::kTable > 0 && !book.table)) {
        return cudaErrorInvalidValue;
    }
    const int chunks = (g.K + 1023) / 1024;
    if (c.cores && (c.burst || c.warps > detail::cores::kMaxCoreWarps)) return cudaErrorInvalidValue;
    const KernelFn<Act> kernel = c.cores ? cores_as<F, M, Act>(c.split > 1, c.rows, c.small) : c.burst ? (c.small ? nullptr : burst_as<F, M, Act>(c.rows, chunks)) : kernel_as<F, M, Act>(c.rows, c.split > 1, c.small);
    if (!kernel || c.split > (c.cores ? g.K / (c.rows == 8 && !c.small ? 256 : 128) : chunks)) return cudaErrorInvalidValue;
    detail::Args<Act> a{};
    a.weights = g.dense;
    a.x = g.x;
    a.table = book.table;
    a.y = g.y;
    for (int i = 0; i < 4; ++i) a.level[i] = book.level[i];
    a.unit = book.unit;
    a.N = g.N;
    a.K = g.K;
    a.units = g.K / 32;
    a.groups = (g.N + c.rows - 1) / c.rows;
    while ((1 << a.log2_split) < c.split) ++a.log2_split;
    if ((1 << a.log2_split) != c.split) return cudaErrorInvalidValue;
    a.trigger_first = c.early_trigger || !pdl;
    a.loads_first = c.loads_first;
    const int teams = c.warps / c.split, most = (a.groups + teams - 1) / teams;
    const int grid = c.burst || c.split > 1 ? most : c.ctas < 1 ? 0 : c.ctas < most ? c.ctas : most;
    if (grid < 1) return cudaErrorInvalidValue;
    return sm120_v3::launch(kernel, dim3(static_cast<unsigned>(grid)), dim3(static_cast<unsigned>(32 * c.warps)), 0, stream, pdl, a);
}

// Measured on an RTX 5090 (170 SMs) and an RTX 5070 (48 SMs), linked launches, safe trigger (test_bench_iqm.cu). exact_shape is true for these shapes on cards with these SM
// counts. Everything else gets the setting of the measured shape with the most similar number of weights, from the RTX 5090 for 100 SMs and more, else from the RTX 5070.
struct Measured {
    Format format;
    bool q16, big;  // ActQ16 or ActQ81; RTX 5090 or RTX 5070
    int M, N, K;
    unsigned char rows, split, warps, per_sm;
    bool burst, loads_first, cores;
};
inline constexpr Measured kMeasured[] = {
    // ---- written by make_defaults.py: iqm ----
    {Format::kIQ1_M, true, true, 2, 9216, 3072, 4, 1, 8, 2, false, false, false},
    {Format::kIQ1_M, true, true, 2, 4608, 3072, 4, 2, 8, 0, false, true, false},
    {Format::kIQ1_M, true, true, 2, 1536, 3072, 2, 1, 8, 0, true, false, false},
    {Format::kIQ1_M, true, true, 3, 9216, 3072, 4, 1, 8, 4, false, true, false},
    {Format::kIQ1_M, true, true, 3, 4608, 3072, 4, 2, 8, 0, false, true, false},
    {Format::kIQ1_M, true, true, 3, 1536, 3072, 8, 8, 8, 0, false, true, true},
    {Format::kIQ1_M, true, true, 4, 9216, 3072, 8, 2, 8, 0, false, false, true},
    {Format::kIQ1_M, true, true, 4, 4608, 3072, 8, 4, 8, 0, false, false, true},
    {Format::kIQ1_M, true, true, 4, 1536, 3072, 8, 8, 8, 0, false, false, true},
    {Format::kIQ1_M, true, true, 8, 9216, 3072, 16, 4, 8, 0, false, false, true},
    {Format::kIQ1_M, true, true, 8, 4608, 3072, 16, 8, 8, 0, false, false, true},
    {Format::kIQ1_M, true, true, 8, 1536, 3072, 8, 8, 8, 0, false, false, true},
    {Format::kIQ1_M, true, false, 2, 9216, 3072, 4, 1, 16, 1, false, true, false},
    {Format::kIQ1_M, true, false, 2, 4608, 3072, 4, 1, 8, 2, false, true, false},
    {Format::kIQ1_M, true, false, 2, 1536, 3072, 4, 2, 8, 0, false, true, false},
    {Format::kIQ1_M, true, false, 3, 9216, 3072, 4, 1, 16, 1, false, true, false},
    {Format::kIQ1_M, true, false, 3, 4608, 3072, 4, 1, 16, 1, false, false, false},
    {Format::kIQ1_M, true, false, 3, 1536, 3072, 4, 2, 8, 0, false, true, false},
    {Format::kIQ1_M, true, false, 4, 9216, 3072, 4, 1, 16, 1, false, true, false},
    {Format::kIQ1_M, true, false, 4, 4608, 3072, 4, 1, 8, 2, false, true, false},
    {Format::kIQ1_M, true, false, 4, 1536, 3072, 8, 4, 8, 0, false, true, true},
    {Format::kIQ1_M, true, false, 8, 9216, 3072, 16, 2, 8, 0, false, true, true},
    {Format::kIQ1_M, true, false, 8, 4608, 3072, 16, 4, 8, 0, false, true, true},
    {Format::kIQ1_M, true, false, 8, 1536, 3072, 16, 8, 8, 0, false, false, true},
    {Format::kIQ1_M, false, true, 2, 9216, 3072, 4, 1, 8, 2, false, true, false},
    {Format::kIQ1_M, false, true, 2, 4608, 3072, 2, 1, 8, 0, true, false, false},
    {Format::kIQ1_M, false, true, 2, 1536, 3072, 2, 1, 8, 0, true, false, false},
    {Format::kIQ1_M, false, true, 3, 9216, 3072, 4, 1, 8, 2, false, true, false},
    {Format::kIQ1_M, false, true, 3, 4608, 3072, 4, 2, 8, 0, false, true, false},
    {Format::kIQ1_M, false, true, 3, 1536, 3072, 4, 2, 8, 0, false, true, false},
    {Format::kIQ1_M, false, true, 4, 9216, 3072, 4, 1, 8, 6, false, false, false},
    {Format::kIQ1_M, false, true, 4, 4608, 3072, 4, 2, 8, 0, false, true, false},
    {Format::kIQ1_M, false, true, 4, 1536, 3072, 2, 1, 8, 0, true, false, false},
    {Format::kIQ1_M, false, true, 8, 9216, 3072, 2, 1, 16, 1, false, true, false},
    {Format::kIQ1_M, false, true, 8, 4608, 3072, 2, 1, 16, 1, false, true, false},
    {Format::kIQ1_M, false, true, 8, 1536, 3072, 2, 2, 4, 0, false, true, false},
    {Format::kIQ1_M, false, false, 2, 9216, 3072, 4, 1, 16, 1, false, true, false},
    {Format::kIQ1_M, false, false, 2, 4608, 3072, 4, 1, 8, 2, false, true, false},
    {Format::kIQ1_M, false, false, 2, 1536, 3072, 1, 1, 16, 2, false, true, false},
    {Format::kIQ1_M, false, false, 3, 9216, 3072, 4, 1, 16, 1, false, true, false},
    {Format::kIQ1_M, false, false, 3, 4608, 3072, 4, 1, 8, 2, false, true, false},
    {Format::kIQ1_M, false, false, 3, 1536, 3072, 4, 2, 8, 0, false, true, false},
    {Format::kIQ1_M, false, false, 4, 9216, 3072, 4, 1, 16, 1, false, true, false},
    {Format::kIQ1_M, false, false, 4, 4608, 3072, 4, 1, 16, 1, false, true, false},
    {Format::kIQ1_M, false, false, 4, 1536, 3072, 2, 1, 8, 2, false, true, false},
    {Format::kIQ1_M, false, false, 8, 9216, 3072, 2, 1, 16, 1, false, true, false},
    {Format::kIQ1_M, false, false, 8, 4608, 3072, 2, 1, 16, 1, false, true, false},
    {Format::kIQ1_M, false, false, 8, 1536, 3072, 2, 1, 8, 2, false, true, false},
    {Format::kIQ1_S, true, true, 2, 3072, 3072, 4, 2, 8, 0, false, false, false},
    {Format::kIQ1_S, true, true, 3, 3072, 3072, 8, 4, 4, 0, false, true, true},
    {Format::kIQ1_S, true, true, 4, 3072, 3072, 8, 4, 8, 0, false, true, true},
    {Format::kIQ1_S, true, true, 8, 3072, 3072, 16, 8, 8, 0, false, true, true},
    {Format::kIQ1_S, true, false, 2, 3072, 3072, 4, 1, 8, 6, false, true, false},
    {Format::kIQ1_S, true, false, 3, 3072, 3072, 4, 1, 8, 2, false, true, false},
    {Format::kIQ1_S, true, false, 4, 3072, 3072, 8, 2, 8, 0, false, true, true},
    {Format::kIQ1_S, true, false, 8, 3072, 3072, 16, 4, 8, 0, false, true, true},
    {Format::kIQ1_S, false, true, 2, 3072, 3072, 2, 1, 4, 0, true, false, false},
    {Format::kIQ1_S, false, true, 3, 3072, 3072, 4, 2, 8, 0, false, true, false},
    {Format::kIQ1_S, false, true, 4, 3072, 3072, 2, 1, 16, 0, true, false, false},
    {Format::kIQ1_S, false, true, 8, 3072, 3072, 2, 1, 8, 4, false, true, false},
    {Format::kIQ1_S, false, false, 2, 3072, 3072, 4, 1, 8, 2, false, true, false},
    {Format::kIQ1_S, false, false, 3, 3072, 3072, 4, 1, 8, 6, false, true, false},
    {Format::kIQ1_S, false, false, 4, 3072, 3072, 4, 1, 8, 2, false, true, false},
    {Format::kIQ1_S, false, false, 8, 3072, 3072, 2, 1, 16, 1, false, false, false},
    {Format::kIQ2_S, true, true, 2, 9216, 3072, 4, 1, 4, 6, false, true, false},
    {Format::kIQ2_S, true, true, 2, 4608, 3072, 4, 2, 4, 0, false, false, false},
    {Format::kIQ2_S, true, true, 2, 3072, 4096, 4, 2, 4, 0, false, true, false},
    {Format::kIQ2_S, true, true, 2, 3072, 3072, 4, 2, 4, 0, false, true, false},
    {Format::kIQ2_S, true, true, 2, 3072, 1536, 4, 2, 4, 0, false, false, false},
    {Format::kIQ2_S, true, true, 2, 1536, 3072, 2, 1, 8, 0, true, false, false},
    {Format::kIQ2_S, true, true, 3, 9216, 3072, 4, 1, 8, 2, false, true, false},
    {Format::kIQ2_S, true, true, 3, 4608, 3072, 4, 2, 4, 0, false, false, false},
    {Format::kIQ2_S, true, true, 3, 3072, 4096, 4, 2, 4, 0, false, true, false},
    {Format::kIQ2_S, true, true, 3, 3072, 3072, 4, 2, 4, 0, false, true, false},
    {Format::kIQ2_S, true, true, 3, 3072, 1536, 4, 2, 8, 0, false, true, false},
    {Format::kIQ2_S, true, true, 3, 1536, 3072, 8, 8, 8, 0, false, true, true},
    {Format::kIQ2_S, true, true, 4, 9216, 3072, 4, 1, 8, 2, false, true, false},
    {Format::kIQ2_S, true, true, 4, 4608, 3072, 8, 4, 8, 0, false, false, true},
    {Format::kIQ2_S, true, true, 4, 3072, 4096, 4, 2, 4, 0, false, true, false},
    {Format::kIQ2_S, true, true, 4, 3072, 3072, 8, 4, 4, 0, false, true, true},
    {Format::kIQ2_S, true, true, 4, 3072, 1536, 8, 4, 8, 0, false, true, true},
    {Format::kIQ2_S, true, true, 4, 1536, 3072, 8, 8, 8, 0, false, false, true},
    {Format::kIQ2_S, true, false, 2, 9216, 3072, 4, 1, 16, 1, false, true, false},
    {Format::kIQ2_S, true, false, 2, 4608, 3072, 4, 1, 8, 2, false, true, false},
    {Format::kIQ2_S, true, false, 2, 3072, 4096, 4, 1, 8, 2, false, true, false},
    {Format::kIQ2_S, true, false, 2, 3072, 3072, 4, 1, 4, 6, false, true, false},
    {Format::kIQ2_S, true, false, 2, 3072, 1536, 4, 1, 4, 4, false, true, false},
    {Format::kIQ2_S, true, false, 2, 1536, 3072, 4, 2, 4, 0, false, true, false},
    {Format::kIQ2_S, true, false, 3, 9216, 3072, 4, 1, 8, 2, false, true, false},
    {Format::kIQ2_S, true, false, 3, 4608, 3072, 4, 1, 8, 2, false, true, false},
    {Format::kIQ2_S, true, false, 3, 3072, 4096, 4, 1, 8, 2, false, true, false},
    {Format::kIQ2_S, true, false, 3, 3072, 3072, 4, 1, 8, 2, false, true, false},
    {Format::kIQ2_S, true, false, 3, 3072, 1536, 8, 2, 4, 0, false, false, true},
    {Format::kIQ2_S, true, false, 3, 1536, 3072, 4, 2, 4, 0, false, true, false},
    {Format::kIQ2_S, true, false, 4, 9216, 3072, 4, 1, 8, 2, false, true, false},
    {Format::kIQ2_S, true, false, 4, 4608, 3072, 4, 1, 8, 2, false, true, false},
    {Format::kIQ2_S, true, false, 4, 3072, 4096, 4, 1, 8, 6, false, true, false},
    {Format::kIQ2_S, true, false, 4, 3072, 3072, 4, 1, 8, 6, false, true, false},
    {Format::kIQ2_S, true, false, 4, 3072, 1536, 8, 2, 4, 0, false, true, true},
    {Format::kIQ2_S, true, false, 4, 1536, 3072, 8, 4, 8, 0, false, false, true},
    {Format::kIQ2_S, true, false, 8, 3072, 4096, 16, 4, 8, 0, false, false, true},
    {Format::kIQ2_S, true, false, 8, 3072, 1536, 16, 4, 8, 0, false, false, true},
    {Format::kIQ2_S, true, false, 8, 1536, 3072, 8, 4, 8, 0, false, false, true},
    {Format::kIQ2_S, false, true, 2, 3072, 4096, 4, 2, 8, 0, false, true, false},
    {Format::kIQ2_S, false, true, 2, 3072, 1536, 2, 1, 16, 0, true, false, false},
    {Format::kIQ2_S, false, true, 2, 1536, 3072, 2, 1, 8, 0, true, false, false},
    {Format::kIQ2_S, false, true, 3, 3072, 4096, 4, 2, 4, 0, false, true, false},
    {Format::kIQ2_S, false, true, 3, 3072, 1536, 2, 1, 8, 0, true, false, false},
    {Format::kIQ2_S, false, true, 3, 1536, 3072, 2, 2, 8, 0, false, true, false},
    {Format::kIQ2_S, false, false, 2, 3072, 4096, 4, 1, 8, 2, false, true, false},
    {Format::kIQ2_S, false, false, 2, 3072, 1536, 4, 1, 8, 2, false, true, false},
    {Format::kIQ2_S, false, false, 2, 1536, 3072, 2, 1, 16, 2, false, true, false},
    {Format::kIQ2_S, false, false, 3, 3072, 4096, 4, 1, 8, 4, false, true, false},
    {Format::kIQ2_S, false, false, 3, 3072, 1536, 4, 1, 4, 4, false, true, false},
    {Format::kIQ2_S, false, false, 3, 1536, 3072, 2, 1, 8, 4, false, true, false},
    {Format::kIQ2_S, false, false, 4, 3072, 4096, 2, 1, 8, 2, false, true, false},
    {Format::kIQ2_S, false, false, 4, 3072, 1536, 4, 1, 4, 4, false, false, false},
    {Format::kIQ2_S, false, false, 4, 1536, 3072, 2, 1, 8, 6, false, true, false},
    {Format::kIQ2_S, false, false, 8, 3072, 4096, 2, 1, 16, 1, false, false, false},
    {Format::kIQ2_S, false, false, 8, 3072, 1536, 2, 1, 8, 2, false, true, false},
    {Format::kIQ2_S, false, false, 8, 1536, 3072, 2, 1, 8, 6, false, true, false},
    {Format::kIQ2_XS, true, true, 2, 9216, 3072, 4, 1, 8, 2, false, true, false},
    {Format::kIQ2_XS, true, true, 2, 3072, 4096, 4, 2, 4, 0, false, true, false},
    {Format::kIQ2_XS, true, true, 2, 3072, 3072, 4, 2, 8, 0, false, true, false},
    {Format::kIQ2_XS, true, true, 2, 1536, 3072, 2, 1, 8, 0, true, false, false},
    {Format::kIQ2_XS, true, true, 3, 9216, 3072, 8, 2, 4, 0, false, false, true},
    {Format::kIQ2_XS, true, true, 3, 3072, 4096, 4, 2, 4, 0, false, true, false},
    {Format::kIQ2_XS, true, true, 3, 3072, 3072, 8, 4, 4, 0, false, true, true},
    {Format::kIQ2_XS, true, true, 3, 1536, 3072, 8, 8, 8, 0, false, true, true},
    {Format::kIQ2_XS, true, true, 4, 9216, 3072, 8, 2, 4, 0, false, false, true},
    {Format::kIQ2_XS, true, true, 4, 3072, 4096, 8, 4, 4, 0, false, true, true},
    {Format::kIQ2_XS, true, true, 4, 3072, 3072, 8, 4, 4, 0, false, true, true},
    {Format::kIQ2_XS, true, true, 4, 1536, 3072, 8, 8, 8, 0, false, false, true},
    {Format::kIQ2_XS, true, true, 8, 9216, 3072, 16, 4, 8, 0, false, false, true},
    {Format::kIQ2_XS, true, true, 8, 3072, 4096, 16, 8, 8, 0, false, false, true},
    {Format::kIQ2_XS, true, true, 8, 3072, 3072, 16, 8, 8, 0, false, false, true},
    {Format::kIQ2_XS, true, true, 8, 1536, 3072, 8, 4, 8, 0, false, true, true},
    {Format::kIQ2_XS, true, false, 2, 9216, 3072, 4, 1, 16, 1, false, true, false},
    {Format::kIQ2_XS, true, false, 2, 3072, 4096, 4, 1, 8, 4, false, true, false},
    {Format::kIQ2_XS, true, false, 2, 3072, 3072, 4, 1, 4, 4, false, true, false},
    {Format::kIQ2_XS, true, false, 2, 1536, 3072, 4, 2, 4, 0, false, true, false},
    {Format::kIQ2_XS, true, false, 3, 9216, 3072, 4, 1, 16, 1, false, true, false},
    {Format::kIQ2_XS, true, false, 3, 3072, 4096, 4, 1, 8, 4, false, true, false},
    {Format::kIQ2_XS, true, false, 3, 3072, 3072, 8, 2, 4, 0, false, true, true},
    {Format::kIQ2_XS, true, false, 3, 1536, 3072, 8, 4, 8, 0, false, true, true},
    {Format::kIQ2_XS, true, false, 4, 9216, 3072, 8, 2, 4, 0, false, true, true},
    {Format::kIQ2_XS, true, false, 4, 3072, 4096, 8, 2, 8, 0, false, true, true},
    {Format::kIQ2_XS, true, false, 4, 3072, 3072, 8, 2, 4, 0, false, true, true},
    {Format::kIQ2_XS, true, false, 4, 1536, 3072, 8, 4, 8, 0, false, true, true},
    {Format::kIQ2_XS, true, false, 8, 9216, 3072, 16, 4, 8, 0, false, true, true},
    {Format::kIQ2_XS, true, false, 8, 3072, 4096, 16, 4, 8, 0, false, true, true},
    {Format::kIQ2_XS, true, false, 8, 3072, 3072, 16, 4, 8, 0, false, true, true},
    {Format::kIQ2_XS, true, false, 8, 1536, 3072, 8, 4, 4, 0, false, false, true},
    {Format::kIQ2_XS, false, true, 2, 9216, 3072, 4, 1, 8, 2, false, true, false},
    {Format::kIQ2_XS, false, true, 2, 3072, 4096, 4, 2, 8, 0, false, true, false},
    {Format::kIQ2_XS, false, true, 2, 3072, 3072, 2, 1, 8, 0, true, false, false},
    {Format::kIQ2_XS, false, true, 2, 1536, 3072, 2, 1, 8, 0, true, false, false},
    {Format::kIQ2_XS, false, true, 3, 9216, 3072, 4, 1, 4, 4, false, true, false},
    {Format::kIQ2_XS, false, true, 3, 3072, 4096, 4, 2, 4, 0, false, true, false},
    {Format::kIQ2_XS, false, true, 3, 3072, 3072, 2, 2, 4, 0, false, false, false},
    {Format::kIQ2_XS, false, true, 3, 1536, 3072, 2, 2, 8, 0, false, true, false},
    {Format::kIQ2_XS, false, true, 4, 9216, 3072, 4, 1, 4, 4, false, true, false},
    {Format::kIQ2_XS, false, true, 4, 3072, 4096, 4, 2, 4, 0, false, true, false},
    {Format::kIQ2_XS, false, true, 4, 3072, 3072, 4, 2, 4, 0, false, true, false},
    {Format::kIQ2_XS, false, true, 4, 1536, 3072, 2, 1, 8, 0, true, false, false},
    {Format::kIQ2_XS, false, true, 8, 9216, 3072, 2, 1, 16, 1, false, true, false},
    {Format::kIQ2_XS, false, true, 8, 3072, 4096, 2, 1, 8, 4, false, true, false},
    {Format::kIQ2_XS, false, true, 8, 3072, 3072, 2, 1, 8, 4, false, true, false},
    {Format::kIQ2_XS, false, true, 8, 1536, 3072, 2, 2, 4, 0, false, true, false},
    {Format::kIQ2_XS, false, false, 2, 9216, 3072, 4, 1, 8, 2, false, true, false},
    {Format::kIQ2_XS, false, false, 2, 3072, 4096, 4, 1, 8, 2, false, true, false},
    {Format::kIQ2_XS, false, false, 2, 3072, 3072, 4, 1, 8, 2, false, true, false},
    {Format::kIQ2_XS, false, false, 2, 1536, 3072, 4, 2, 4, 0, false, false, false},
    {Format::kIQ2_XS, false, false, 3, 9216, 3072, 4, 1, 8, 2, false, true, false},
    {Format::kIQ2_XS, false, false, 3, 3072, 4096, 4, 1, 4, 8, false, true, false},
    {Format::kIQ2_XS, false, false, 3, 3072, 3072, 4, 1, 4, 4, false, true, false},
    {Format::kIQ2_XS, false, false, 3, 1536, 3072, 2, 1, 8, 4, false, true, false},
    {Format::kIQ2_XS, false, false, 4, 9216, 3072, 4, 1, 4, 4, false, true, false},
    {Format::kIQ2_XS, false, false, 4, 3072, 4096, 4, 1, 4, 6, false, true, false},
    {Format::kIQ2_XS, false, false, 4, 3072, 3072, 4, 1, 4, 4, false, true, false},
    {Format::kIQ2_XS, false, false, 4, 1536, 3072, 2, 1, 4, 4, false, true, false},
    {Format::kIQ2_XS, false, false, 8, 9216, 3072, 2, 1, 16, 1, false, true, false},
    {Format::kIQ2_XS, false, false, 8, 3072, 4096, 2, 1, 16, 1, false, false, false},
    {Format::kIQ2_XS, false, false, 8, 3072, 3072, 2, 1, 8, 2, false, true, false},
    {Format::kIQ2_XS, false, false, 8, 1536, 3072, 2, 1, 8, 2, false, true, false},
    {Format::kIQ2_XXS, true, true, 2, 9216, 3072, 4, 1, 4, 6, false, true, false},
    {Format::kIQ2_XXS, true, true, 2, 4608, 3072, 4, 2, 4, 0, false, false, false},
    {Format::kIQ2_XXS, true, true, 2, 4096, 3072, 4, 2, 8, 0, false, false, false},
    {Format::kIQ2_XXS, true, true, 2, 3072, 3072, 4, 2, 8, 0, false, true, false},
    {Format::kIQ2_XXS, true, true, 2, 1536, 3072, 2, 1, 8, 0, true, false, false},
    {Format::kIQ2_XXS, true, true, 3, 9216, 3072, 4, 1, 8, 2, false, false, false},
    {Format::kIQ2_XXS, true, true, 3, 4608, 3072, 4, 2, 4, 0, false, false, false},
    {Format::kIQ2_XXS, true, true, 3, 4096, 3072, 4, 2, 8, 0, false, false, false},
    {Format::kIQ2_XXS, true, true, 3, 3072, 3072, 4, 2, 8, 0, false, true, false},
    {Format::kIQ2_XXS, true, true, 3, 1536, 3072, 4, 2, 8, 0, false, true, false},
    {Format::kIQ2_XXS, true, true, 4, 9216, 3072, 8, 2, 4, 0, false, true, true},
    {Format::kIQ2_XXS, true, true, 4, 4608, 3072, 8, 4, 4, 0, false, true, true},
    {Format::kIQ2_XXS, true, true, 4, 4096, 3072, 8, 4, 4, 0, false, true, true},
    {Format::kIQ2_XXS, true, true, 4, 3072, 3072, 8, 4, 4, 0, false, true, true},
    {Format::kIQ2_XXS, true, true, 4, 1536, 3072, 8, 8, 8, 0, false, true, true},
    {Format::kIQ2_XXS, true, true, 8, 9216, 3072, 16, 4, 8, 0, false, false, true},
    {Format::kIQ2_XXS, true, true, 8, 4608, 3072, 16, 8, 8, 0, false, false, true},
    {Format::kIQ2_XXS, true, true, 8, 4096, 3072, 16, 8, 8, 0, false, false, true},
    {Format::kIQ2_XXS, true, true, 8, 3072, 3072, 16, 8, 8, 0, false, false, true},
    {Format::kIQ2_XXS, true, true, 8, 1536, 3072, 16, 8, 8, 0, false, true, true},
    {Format::kIQ2_XXS, true, false, 2, 9216, 3072, 4, 1, 16, 1, false, true, false},
    {Format::kIQ2_XXS, true, false, 2, 4608, 3072, 4, 1, 16, 1, false, true, false},
    {Format::kIQ2_XXS, true, false, 2, 4096, 3072, 4, 1, 4, 4, false, true, false},
    {Format::kIQ2_XXS, true, false, 2, 3072, 3072, 4, 1, 4, 4, false, true, false},
    {Format::kIQ2_XXS, true, false, 2, 1536, 3072, 4, 2, 4, 0, false, true, false},
    {Format::kIQ2_XXS, true, false, 3, 9216, 3072, 4, 1, 16, 1, false, true, false},
    {Format::kIQ2_XXS, true, false, 3, 4608, 3072, 4, 1, 8, 2, false, true, false},
    {Format::kIQ2_XXS, true, false, 3, 4096, 3072, 4, 1, 4, 4, false, true, false},
    {Format::kIQ2_XXS, true, false, 3, 3072, 3072, 4, 1, 4, 4, false, true, false},
    {Format::kIQ2_XXS, true, false, 3, 1536, 3072, 8, 4, 4, 0, false, true, true},
    {Format::kIQ2_XXS, true, false, 4, 9216, 3072, 8, 2, 4, 0, false, true, true},
    {Format::kIQ2_XXS, true, false, 4, 4608, 3072, 4, 1, 8, 2, false, true, false},
    {Format::kIQ2_XXS, true, false, 4, 4096, 3072, 4, 1, 8, 2, false, true, false},
    {Format::kIQ2_XXS, true, false, 4, 3072, 3072, 8, 2, 8, 0, false, true, true},
    {Format::kIQ2_XXS, true, false, 4, 1536, 3072, 8, 4, 4, 0, false, true, true},
    {Format::kIQ2_XXS, true, false, 8, 9216, 3072, 16, 4, 8, 0, false, true, true},
    {Format::kIQ2_XXS, true, false, 8, 4608, 3072, 16, 4, 4, 0, false, true, true},
    {Format::kIQ2_XXS, true, false, 8, 4096, 3072, 16, 4, 8, 0, false, true, true},
    {Format::kIQ2_XXS, true, false, 8, 3072, 3072, 16, 4, 8, 0, false, true, true},
    {Format::kIQ2_XXS, true, false, 8, 1536, 3072, 16, 8, 8, 0, false, false, true},
    {Format::kIQ2_XXS, false, true, 4, 9216, 3072, 4, 1, 4, 4, false, true, false},
    {Format::kIQ2_XXS, false, true, 4, 4608, 3072, 4, 2, 4, 0, false, true, false},
    {Format::kIQ2_XXS, false, true, 4, 4096, 3072, 4, 2, 4, 0, false, true, false},
    {Format::kIQ2_XXS, false, true, 4, 3072, 3072, 4, 2, 4, 0, false, true, false},
    {Format::kIQ2_XXS, false, true, 4, 1536, 3072, 2, 1, 8, 0, true, false, false},
    {Format::kIQ2_XXS, false, true, 8, 9216, 3072, 2, 1, 16, 1, false, true, false},
    {Format::kIQ2_XXS, false, true, 8, 4608, 3072, 2, 1, 8, 2, false, false, false},
    {Format::kIQ2_XXS, false, true, 8, 4096, 3072, 2, 1, 8, 4, false, true, false},
    {Format::kIQ2_XXS, false, true, 8, 3072, 3072, 2, 1, 4, 4, false, true, false},
    {Format::kIQ2_XXS, false, true, 8, 1536, 3072, 2, 2, 4, 0, false, true, false},
    {Format::kIQ2_XXS, false, false, 2, 9216, 3072, 4, 1, 8, 2, false, true, false},
    {Format::kIQ2_XXS, false, false, 2, 4608, 3072, 4, 1, 8, 2, false, false, false},
    {Format::kIQ2_XXS, false, false, 2, 4096, 3072, 4, 1, 8, 2, false, false, false},
    {Format::kIQ2_XXS, false, false, 2, 3072, 3072, 4, 1, 8, 6, false, true, false},
    {Format::kIQ2_XXS, false, false, 2, 1536, 3072, 4, 2, 4, 0, false, true, false},
    {Format::kIQ2_XXS, false, false, 3, 9216, 3072, 4, 1, 16, 1, false, true, false},
    {Format::kIQ2_XXS, false, false, 3, 4608, 3072, 4, 1, 8, 2, false, true, false},
    {Format::kIQ2_XXS, false, false, 3, 4096, 3072, 4, 1, 4, 4, false, true, false},
    {Format::kIQ2_XXS, false, false, 3, 3072, 3072, 4, 1, 4, 4, false, true, false},
    {Format::kIQ2_XXS, false, false, 3, 1536, 3072, 4, 2, 4, 0, false, true, false},
    {Format::kIQ2_XXS, false, false, 4, 9216, 3072, 4, 1, 8, 2, false, true, false},
    {Format::kIQ2_XXS, false, false, 4, 4608, 3072, 4, 1, 4, 4, false, true, false},
    {Format::kIQ2_XXS, false, false, 4, 4096, 3072, 4, 1, 4, 4, false, true, false},
    {Format::kIQ2_XXS, false, false, 4, 3072, 3072, 4, 1, 4, 4, false, true, false},
    {Format::kIQ2_XXS, false, false, 4, 1536, 3072, 4, 1, 4, 4, false, true, false},
    {Format::kIQ2_XXS, false, false, 8, 9216, 3072, 2, 1, 16, 1, false, false, false},
    {Format::kIQ2_XXS, false, false, 8, 4608, 3072, 2, 1, 16, 1, false, false, false},
    {Format::kIQ2_XXS, false, false, 8, 4096, 3072, 2, 1, 16, 1, false, true, false},
    {Format::kIQ2_XXS, false, false, 8, 3072, 3072, 2, 1, 8, 2, false, true, false},
    {Format::kIQ2_XXS, false, false, 8, 1536, 3072, 2, 1, 4, 4, false, true, false},
    {Format::kIQ3_S, true, true, 2, 262144, 3072, 4, 1, 8, 6, false, false, false},
    {Format::kIQ3_S, true, true, 2, 9216, 3072, 4, 1, 4, 4, false, true, false},
    {Format::kIQ3_S, true, true, 2, 4608, 3072, 4, 2, 4, 0, false, false, false},
    {Format::kIQ3_S, true, true, 2, 3072, 4096, 4, 2, 4, 0, false, true, false},
    {Format::kIQ3_S, true, true, 2, 4096, 3072, 4, 2, 4, 0, false, true, false},
    {Format::kIQ3_S, true, true, 2, 3072, 3072, 4, 2, 4, 0, false, true, false},
    {Format::kIQ3_S, true, true, 2, 3072, 1536, 4, 2, 4, 0, false, false, false},
    {Format::kIQ3_S, true, true, 2, 1536, 3072, 2, 2, 8, 0, false, false, false},
    {Format::kIQ3_S, true, true, 3, 262144, 3072, 4, 1, 16, 1, false, true, false},
    {Format::kIQ3_S, true, true, 3, 9216, 3072, 4, 1, 4, 8, false, true, false},
    {Format::kIQ3_S, true, true, 3, 4608, 3072, 4, 2, 4, 0, false, false, false},
    {Format::kIQ3_S, true, true, 3, 3072, 4096, 4, 2, 4, 0, false, true, false},
    {Format::kIQ3_S, true, true, 3, 4096, 3072, 4, 2, 4, 0, false, true, false},
    {Format::kIQ3_S, true, true, 3, 3072, 3072, 4, 2, 4, 0, false, true, false},
    {Format::kIQ3_S, true, true, 3, 3072, 1536, 8, 4, 8, 0, false, true, true},
    {Format::kIQ3_S, true, true, 3, 1536, 3072, 8, 8, 8, 0, false, true, true},
    {Format::kIQ3_S, true, true, 4, 262144, 3072, 8, 1, 4, 8, false, false, true},
    {Format::kIQ3_S, true, true, 4, 9216, 3072, 8, 2, 8, 0, false, false, true},
    {Format::kIQ3_S, true, true, 4, 4608, 3072, 8, 4, 4, 0, false, false, true},
    {Format::kIQ3_S, true, true, 4, 3072, 4096, 8, 4, 8, 0, false, true, true},
    {Format::kIQ3_S, true, true, 4, 4096, 3072, 8, 4, 4, 0, false, false, true},
    {Format::kIQ3_S, true, true, 4, 3072, 3072, 8, 4, 4, 0, false, true, true},
    {Format::kIQ3_S, true, true, 4, 3072, 1536, 8, 4, 4, 0, false, false, true},
    {Format::kIQ3_S, true, true, 4, 1536, 3072, 8, 8, 8, 0, false, true, true},
    {Format::kIQ3_S, true, true, 8, 262144, 3072, 16, 1, 8, 4, false, false, true},
    {Format::kIQ3_S, true, true, 8, 3072, 4096, 8, 4, 8, 0, false, true, true},
    {Format::kIQ3_S, true, true, 8, 4096, 3072, 8, 4, 8, 0, false, true, true},
    {Format::kIQ3_S, true, true, 8, 3072, 1536, 8, 4, 8, 0, false, true, true},
    {Format::kIQ3_S, true, true, 8, 1536, 3072, 8, 8, 8, 0, false, true, true},
    {Format::kIQ3_S, true, false, 2, 262144, 3072, 4, 1, 16, 1, false, true, false},
    {Format::kIQ3_S, true, false, 2, 9216, 3072, 4, 1, 4, 4, false, true, false},
    {Format::kIQ3_S, true, false, 2, 4608, 3072, 4, 1, 4, 4, false, true, false},
    {Format::kIQ3_S, true, false, 2, 3072, 4096, 4, 1, 4, 4, false, true, false},
    {Format::kIQ3_S, true, false, 2, 4096, 3072, 4, 1, 4, 4, false, true, false},
    {Format::kIQ3_S, true, false, 2, 3072, 3072, 4, 1, 4, 4, false, true, false},
    {Format::kIQ3_S, true, false, 2, 3072, 1536, 4, 1, 8, 2, false, false, false},
    {Format::kIQ3_S, true, false, 2, 1536, 3072, 4, 1, 4, 8, false, false, false},
    {Format::kIQ3_S, true, false, 3, 262144, 3072, 4, 1, 16, 1, false, true, false},
    {Format::kIQ3_S, true, false, 3, 9216, 3072, 4, 1, 8, 2, false, false, false},
    {Format::kIQ3_S, true, false, 3, 4608, 3072, 4, 1, 8, 2, false, false, false},
    {Format::kIQ3_S, true, false, 3, 3072, 4096, 4, 1, 4, 8, false, true, false},
    {Format::kIQ3_S, true, false, 3, 4096, 3072, 4, 1, 8, 2, false, false, false},
    {Format::kIQ3_S, true, false, 3, 3072, 3072, 4, 1, 4, 4, false, true, false},
    {Format::kIQ3_S, true, false, 3, 3072, 1536, 8, 2, 4, 0, false, true, true},
    {Format::kIQ3_S, true, false, 3, 1536, 3072, 8, 4, 4, 0, false, true, true},
    {Format::kIQ3_S, true, false, 4, 262144, 3072, 4, 1, 16, 1, false, true, false},
    {Format::kIQ3_S, true, false, 4, 9216, 3072, 8, 2, 4, 0, false, true, true},
    {Format::kIQ3_S, true, false, 4, 4608, 3072, 4, 1, 8, 2, false, true, false},
    {Format::kIQ3_S, true, false, 4, 3072, 4096, 8, 2, 8, 0, false, true, true},
    {Format::kIQ3_S, true, false, 4, 4096, 3072, 8, 4, 4, 0, false, true, true},
    {Format::kIQ3_S, true, false, 4, 3072, 3072, 8, 2, 4, 0, false, true, true},
    {Format::kIQ3_S, true, false, 4, 3072, 1536, 8, 2, 8, 0, false, true, true},
    {Format::kIQ3_S, true, false, 4, 1536, 3072, 8, 4, 4, 0, false, true, true},
    {Format::kIQ3_S, true, false, 8, 262144, 3072, 16, 1, 8, 4, false, true, true},
    {Format::kIQ3_S, true, false, 8, 3072, 4096, 16, 4, 8, 0, false, true, true},
    {Format::kIQ3_S, true, false, 8, 4096, 3072, 16, 4, 8, 0, false, true, true},
    {Format::kIQ3_S, true, false, 8, 3072, 1536, 16, 4, 8, 0, false, true, true},
    {Format::kIQ3_S, true, false, 8, 1536, 3072, 16, 8, 8, 0, false, true, true},
    {Format::kIQ3_S, false, true, 4, 262144, 3072, 2, 1, 8, 4, false, true, false},
    {Format::kIQ3_S, false, true, 4, 3072, 4096, 2, 1, 8, 4, false, true, false},
    {Format::kIQ3_S, false, true, 4, 4096, 3072, 2, 1, 8, 0, true, false, false},
    {Format::kIQ3_S, false, true, 4, 3072, 1536, 2, 1, 8, 0, true, false, false},
    {Format::kIQ3_S, false, true, 4, 1536, 3072, 2, 2, 4, 0, false, false, false},
    {Format::kIQ3_S, false, true, 8, 262144, 3072, 2, 1, 16, 1, false, false, false},
    {Format::kIQ3_S, false, true, 8, 3072, 4096, 2, 1, 8, 4, false, true, false},
    {Format::kIQ3_S, false, true, 8, 4096, 3072, 2, 1, 8, 4, false, true, false},
    {Format::kIQ3_S, false, true, 8, 3072, 1536, 2, 1, 4, 8, false, true, false},
    {Format::kIQ3_S, false, true, 8, 1536, 3072, 2, 2, 4, 0, false, true, false},
    {Format::kIQ3_S, false, false, 2, 262144, 3072, 4, 1, 8, 4, false, false, false},
    {Format::kIQ3_S, false, false, 2, 3072, 4096, 2, 1, 8, 2, false, true, false},
    {Format::kIQ3_S, false, false, 2, 4096, 3072, 2, 1, 16, 1, false, true, false},
    {Format::kIQ3_S, false, false, 2, 3072, 1536, 2, 1, 8, 2, false, true, false},
    {Format::kIQ3_S, false, false, 2, 1536, 3072, 2, 1, 8, 4, false, true, false},
    {Format::kIQ3_S, false, false, 3, 262144, 3072, 4, 1, 8, 6, false, false, false},
    {Format::kIQ3_S, false, false, 3, 3072, 4096, 4, 1, 8, 4, false, true, false},
    {Format::kIQ3_S, false, false, 3, 4096, 3072, 4, 1, 4, 4, false, true, false},
    {Format::kIQ3_S, false, false, 3, 3072, 1536, 2, 1, 8, 2, false, true, false},
    {Format::kIQ3_S, false, false, 3, 1536, 3072, 2, 1, 8, 4, false, true, false},
    {Format::kIQ3_S, false, false, 4, 262144, 3072, 4, 1, 8, 6, false, true, false},
    {Format::kIQ3_S, false, false, 4, 3072, 4096, 2, 1, 16, 1, false, true, false},
    {Format::kIQ3_S, false, false, 4, 4096, 3072, 2, 1, 16, 1, false, true, false},
    {Format::kIQ3_S, false, false, 4, 3072, 1536, 2, 1, 8, 2, false, true, false},
    {Format::kIQ3_S, false, false, 4, 1536, 3072, 2, 1, 8, 2, false, true, false},
    {Format::kIQ3_S, false, false, 8, 262144, 3072, 2, 1, 16, 1, false, false, false},
    {Format::kIQ3_S, false, false, 8, 3072, 4096, 2, 1, 16, 1, false, false, false},
    {Format::kIQ3_S, false, false, 8, 4096, 3072, 2, 1, 16, 1, false, false, false},
    {Format::kIQ3_S, false, false, 8, 3072, 1536, 2, 1, 8, 2, false, true, false},
    {Format::kIQ3_S, false, false, 8, 1536, 3072, 2, 1, 8, 4, false, true, false},
    {Format::kIQ3_XXS, true, true, 2, 9216, 3072, 4, 1, 8, 4, false, true, false},
    {Format::kIQ3_XXS, true, true, 2, 4608, 3072, 4, 2, 4, 0, false, false, false},
    {Format::kIQ3_XXS, true, true, 2, 4096, 3072, 4, 2, 4, 0, false, false, false},
    {Format::kIQ3_XXS, true, true, 2, 3072, 4096, 4, 2, 16, 0, false, true, false},
    {Format::kIQ3_XXS, true, true, 2, 3072, 3072, 4, 2, 4, 0, false, true, false},
    {Format::kIQ3_XXS, true, true, 2, 3072, 1536, 4, 1, 8, 2, false, true, false},
    {Format::kIQ3_XXS, true, true, 2, 1536, 3072, 2, 1, 8, 4, false, true, false},
    {Format::kIQ3_XXS, true, true, 3, 9216, 3072, 8, 2, 8, 0, false, true, true},
    {Format::kIQ3_XXS, true, true, 3, 4608, 3072, 4, 2, 4, 0, false, false, false},
    {Format::kIQ3_XXS, true, true, 3, 4096, 3072, 4, 2, 4, 0, false, false, false},
    {Format::kIQ3_XXS, true, true, 3, 3072, 4096, 8, 4, 4, 0, false, true, true},
    {Format::kIQ3_XXS, true, true, 3, 3072, 3072, 4, 2, 4, 0, false, true, false},
    {Format::kIQ3_XXS, true, true, 3, 3072, 1536, 8, 4, 4, 0, false, true, true},
    {Format::kIQ3_XXS, true, true, 3, 1536, 3072, 8, 8, 8, 0, false, true, true},
    {Format::kIQ3_XXS, true, true, 4, 9216, 3072, 8, 2, 8, 0, false, true, true},
    {Format::kIQ3_XXS, true, true, 4, 4608, 3072, 8, 4, 8, 0, false, true, true},
    {Format::kIQ3_XXS, true, true, 4, 4096, 3072, 8, 4, 8, 0, false, true, true},
    {Format::kIQ3_XXS, true, true, 4, 3072, 4096, 8, 4, 4, 0, false, true, true},
    {Format::kIQ3_XXS, true, true, 4, 3072, 3072, 8, 4, 4, 0, false, true, true},
    {Format::kIQ3_XXS, true, true, 4, 3072, 1536, 8, 4, 8, 0, false, true, true},
    {Format::kIQ3_XXS, true, true, 4, 1536, 3072, 8, 8, 8, 0, false, true, true},
    {Format::kIQ3_XXS, true, true, 8, 9216, 3072, 16, 4, 8, 0, false, false, true},
    {Format::kIQ3_XXS, true, true, 8, 4608, 3072, 8, 4, 4, 0, false, true, true},
    {Format::kIQ3_XXS, true, true, 8, 4096, 3072, 8, 4, 4, 0, false, true, true},
    {Format::kIQ3_XXS, true, true, 8, 3072, 4096, 16, 8, 8, 0, false, true, true},
    {Format::kIQ3_XXS, true, true, 8, 3072, 3072, 8, 4, 4, 0, false, true, true},
    {Format::kIQ3_XXS, true, true, 8, 3072, 1536, 8, 4, 4, 0, false, true, true},
    {Format::kIQ3_XXS, true, true, 8, 1536, 3072, 8, 8, 8, 0, false, true, true},
    {Format::kIQ3_XXS, true, false, 2, 9216, 3072, 4, 1, 4, 4, false, true, false},
    {Format::kIQ3_XXS, true, false, 2, 4608, 3072, 4, 1, 4, 4, false, true, false},
    {Format::kIQ3_XXS, true, false, 2, 4096, 3072, 4, 1, 4, 4, false, true, false},
    {Format::kIQ3_XXS, true, false, 2, 3072, 4096, 4, 1, 4, 6, false, true, false},
    {Format::kIQ3_XXS, true, false, 2, 3072, 3072, 4, 1, 4, 4, false, true, false},
    {Format::kIQ3_XXS, true, false, 2, 3072, 1536, 4, 1, 4, 4, false, true, false},
    {Format::kIQ3_XXS, true, false, 2, 1536, 3072, 4, 1, 4, 6, false, true, false},
    {Format::kIQ3_XXS, true, false, 3, 9216, 3072, 4, 1, 4, 4, false, true, false},
    {Format::kIQ3_XXS, true, false, 3, 4608, 3072, 4, 1, 4, 4, false, true, false},
    {Format::kIQ3_XXS, true, false, 3, 4096, 3072, 4, 1, 8, 2, false, true, false},
    {Format::kIQ3_XXS, true, false, 3, 3072, 4096, 4, 1, 4, 4, false, true, false},
    {Format::kIQ3_XXS, true, false, 3, 3072, 3072, 8, 2, 8, 0, false, true, true},
    {Format::kIQ3_XXS, true, false, 3, 3072, 1536, 8, 2, 4, 0, false, true, true},
    {Format::kIQ3_XXS, true, false, 3, 1536, 3072, 8, 4, 4, 0, false, true, true},
    {Format::kIQ3_XXS, true, false, 4, 9216, 3072, 8, 2, 4, 0, false, true, true},
    {Format::kIQ3_XXS, true, false, 4, 4608, 3072, 8, 2, 8, 0, false, true, true},
    {Format::kIQ3_XXS, true, false, 4, 4096, 3072, 8, 2, 4, 0, false, true, true},
    {Format::kIQ3_XXS, true, false, 4, 3072, 4096, 8, 2, 8, 0, false, true, true},
    {Format::kIQ3_XXS, true, false, 4, 3072, 3072, 8, 2, 8, 0, false, true, true},
    {Format::kIQ3_XXS, true, false, 4, 3072, 1536, 8, 2, 4, 0, false, true, true},
    {Format::kIQ3_XXS, true, false, 4, 1536, 3072, 8, 4, 4, 0, false, true, true},
    {Format::kIQ3_XXS, true, false, 8, 9216, 3072, 16, 4, 8, 0, false, true, true},
    {Format::kIQ3_XXS, true, false, 8, 4608, 3072, 8, 2, 8, 0, false, true, true},
    {Format::kIQ3_XXS, true, false, 8, 4096, 3072, 16, 4, 8, 0, false, true, true},
    {Format::kIQ3_XXS, true, false, 8, 3072, 4096, 16, 4, 8, 0, false, true, true},
    {Format::kIQ3_XXS, true, false, 8, 3072, 3072, 16, 4, 8, 0, false, true, true},
    {Format::kIQ3_XXS, true, false, 8, 3072, 1536, 16, 4, 8, 0, false, true, true},
    {Format::kIQ3_XXS, true, false, 8, 1536, 3072, 16, 8, 8, 0, false, true, true},
    {Format::kIQ3_XXS, false, true, 2, 9216, 3072, 4, 1, 8, 2, false, true, false},
    {Format::kIQ3_XXS, false, true, 2, 4608, 3072, 4, 2, 4, 0, false, false, false},
    {Format::kIQ3_XXS, false, true, 2, 4096, 3072, 4, 2, 4, 0, false, false, false},
    {Format::kIQ3_XXS, false, true, 2, 3072, 4096, 4, 2, 4, 0, false, true, false},
    {Format::kIQ3_XXS, false, true, 2, 3072, 3072, 4, 2, 8, 0, false, true, false},
    {Format::kIQ3_XXS, false, true, 2, 3072, 1536, 4, 1, 8, 2, false, true, false},
    {Format::kIQ3_XXS, false, true, 2, 1536, 3072, 2, 1, 8, 0, true, false, false},
    {Format::kIQ3_XXS, false, true, 3, 9216, 3072, 2, 1, 4, 4, false, false, false},
    {Format::kIQ3_XXS, false, true, 3, 4608, 3072, 2, 1, 8, 4, false, true, false},
    {Format::kIQ3_XXS, false, true, 3, 4096, 3072, 4, 2, 4, 0, false, false, false},
    {Format::kIQ3_XXS, false, true, 3, 3072, 4096, 4, 2, 4, 0, false, true, false},
    {Format::kIQ3_XXS, false, true, 3, 3072, 3072, 4, 2, 4, 0, false, true, false},
    {Format::kIQ3_XXS, false, true, 3, 3072, 1536, 2, 1, 8, 4, false, true, false},
    {Format::kIQ3_XXS, false, true, 3, 1536, 3072, 4, 2, 8, 0, false, true, false},
    {Format::kIQ3_XXS, false, true, 4, 9216, 3072, 2, 1, 4, 4, false, false, false},
    {Format::kIQ3_XXS, false, true, 4, 4608, 3072, 4, 2, 4, 0, false, false, false},
    {Format::kIQ3_XXS, false, true, 4, 4096, 3072, 4, 2, 4, 0, false, true, false},
    {Format::kIQ3_XXS, false, true, 4, 3072, 4096, 4, 2, 4, 0, false, true, false},
    {Format::kIQ3_XXS, false, true, 4, 3072, 3072, 4, 2, 4, 0, false, true, false},
    {Format::kIQ3_XXS, false, true, 4, 3072, 1536, 2, 1, 8, 4, false, true, false},
    {Format::kIQ3_XXS, false, true, 4, 1536, 3072, 2, 2, 8, 0, false, true, false},
    {Format::kIQ3_XXS, false, true, 8, 9216, 3072, 2, 1, 16, 1, false, true, false},
    {Format::kIQ3_XXS, false, true, 8, 4608, 3072, 2, 1, 8, 4, false, true, false},
    {Format::kIQ3_XXS, false, true, 8, 4096, 3072, 2, 1, 8, 4, false, true, false},
    {Format::kIQ3_XXS, false, true, 8, 3072, 4096, 2, 1, 8, 4, false, true, false},
    {Format::kIQ3_XXS, false, true, 8, 3072, 3072, 2, 1, 4, 6, false, true, false},
    {Format::kIQ3_XXS, false, true, 8, 3072, 1536, 2, 1, 4, 4, false, true, false},
    {Format::kIQ3_XXS, false, true, 8, 1536, 3072, 2, 2, 4, 0, false, true, false},
    {Format::kIQ3_XXS, false, false, 2, 9216, 3072, 4, 1, 4, 4, false, true, false},
    {Format::kIQ3_XXS, false, false, 2, 4608, 3072, 4, 1, 4, 4, false, false, false},
    {Format::kIQ3_XXS, false, false, 2, 4096, 3072, 4, 1, 4, 4, false, true, false},
    {Format::kIQ3_XXS, false, false, 2, 3072, 4096, 4, 1, 4, 4, false, true, false},
    {Format::kIQ3_XXS, false, false, 2, 3072, 3072, 2, 1, 8, 2, false, true, false},
    {Format::kIQ3_XXS, false, false, 2, 3072, 1536, 2, 1, 8, 2, false, true, false},
    {Format::kIQ3_XXS, false, false, 2, 1536, 3072, 2, 1, 8, 4, false, true, false},
    {Format::kIQ3_XXS, false, false, 3, 9216, 3072, 4, 1, 8, 2, false, true, false},
    {Format::kIQ3_XXS, false, false, 3, 4608, 3072, 4, 1, 8, 2, false, true, false},
    {Format::kIQ3_XXS, false, false, 3, 4096, 3072, 2, 1, 16, 1, false, true, false},
    {Format::kIQ3_XXS, false, false, 3, 3072, 4096, 4, 1, 4, 4, false, true, false},
    {Format::kIQ3_XXS, false, false, 3, 3072, 3072, 4, 1, 4, 6, false, true, false},
    {Format::kIQ3_XXS, false, false, 3, 3072, 1536, 4, 1, 4, 8, false, true, false},
    {Format::kIQ3_XXS, false, false, 3, 1536, 3072, 2, 1, 8, 4, false, true, false},
    {Format::kIQ3_XXS, false, false, 4, 9216, 3072, 4, 1, 4, 4, false, true, false},
    {Format::kIQ3_XXS, false, false, 4, 4608, 3072, 4, 1, 4, 4, false, true, false},
    {Format::kIQ3_XXS, false, false, 4, 4096, 3072, 4, 1, 4, 4, false, true, false},
    {Format::kIQ3_XXS, false, false, 4, 3072, 4096, 4, 1, 4, 6, false, true, false},
    {Format::kIQ3_XXS, false, false, 4, 3072, 3072, 4, 1, 4, 4, false, true, false},
    {Format::kIQ3_XXS, false, false, 4, 3072, 1536, 4, 1, 4, 4, false, false, false},
    {Format::kIQ3_XXS, false, false, 4, 1536, 3072, 2, 1, 8, 2, false, true, false},
    {Format::kIQ3_XXS, false, false, 8, 9216, 3072, 2, 1, 16, 1, false, false, false},
    {Format::kIQ3_XXS, false, false, 8, 4608, 3072, 2, 1, 8, 2, false, true, false},
    {Format::kIQ3_XXS, false, false, 8, 4096, 3072, 2, 1, 16, 1, false, false, false},
    {Format::kIQ3_XXS, false, false, 8, 3072, 4096, 2, 1, 8, 2, false, true, false},
    {Format::kIQ3_XXS, false, false, 8, 3072, 3072, 2, 1, 8, 2, false, true, false},
    {Format::kIQ3_XXS, false, false, 8, 1536, 3072, 2, 1, 4, 4, false, true, false},
    // ---- end: iqm ----
};
// The best setting with at most 64 registers per thread, measured on the RTX 5070 in the same run as the best larger one. wins: the larger one is less than 2% faster, and the
// setting in kMeasured needs more than 64; then default_config() returns this one on cards with fewer than 60 SMs.
struct Small {
    Format format;
    bool q16;
    int M, N, K;
    unsigned char split, warps, per_sm;
    bool loads_first, cores;
    bool wins;
};
inline constexpr Small kSmall[] = {
    // ---- written by make_defaults.py: iqm small ----
    {Format::kIQ1_M, true, 2, 9216, 3072, 1, 16, 2, true, false, false},
    {Format::kIQ1_M, true, 2, 4608, 3072, 1, 16, 2, true, false, false},
    {Format::kIQ1_M, true, 2, 1536, 3072, 1, 16, 2, true, false, false},
    {Format::kIQ1_M, true, 3, 9216, 3072, 1, 8, 4, false, true, false},
    {Format::kIQ1_M, true, 3, 4608, 3072, 4, 4, 0, false, true, false},
    {Format::kIQ1_M, true, 3, 1536, 3072, 8, 8, 0, false, true, false},
    {Format::kIQ1_M, true, 4, 9216, 3072, 2, 8, 0, true, true, false},
    {Format::kIQ1_M, true, 4, 4608, 3072, 4, 4, 0, false, true, false},
    {Format::kIQ1_M, true, 4, 1536, 3072, 8, 8, 0, true, true, false},
    {Format::kIQ1_S, true, 2, 3072, 3072, 1, 16, 2, true, false, false},
    {Format::kIQ1_S, true, 3, 3072, 3072, 4, 8, 0, true, true, false},
    {Format::kIQ1_S, true, 4, 3072, 3072, 4, 8, 0, true, true, false},
    {Format::kIQ2_S, true, 2, 9216, 3072, 1, 16, 2, true, false, false},
    {Format::kIQ2_S, true, 2, 4608, 3072, 1, 16, 2, true, false, false},
    {Format::kIQ2_S, true, 2, 3072, 4096, 1, 16, 2, true, false, false},
    {Format::kIQ2_S, true, 2, 3072, 3072, 1, 16, 2, true, false, false},
    {Format::kIQ2_S, true, 2, 3072, 1536, 1, 16, 2, true, false, false},
    {Format::kIQ2_S, true, 2, 1536, 3072, 1, 16, 2, true, false, false},
    {Format::kIQ2_S, true, 3, 9216, 3072, 4, 8, 0, false, true, false},
    {Format::kIQ2_S, true, 3, 4608, 3072, 8, 8, 0, false, true, false},
    {Format::kIQ2_S, true, 3, 3072, 4096, 4, 8, 0, true, true, false},
    {Format::kIQ2_S, true, 3, 3072, 3072, 4, 8, 0, false, true, false},
    {Format::kIQ2_S, true, 3, 3072, 1536, 4, 8, 0, false, true, false},
    {Format::kIQ2_S, true, 3, 1536, 3072, 8, 8, 0, false, true, false},
    {Format::kIQ2_S, true, 4, 9216, 3072, 4, 8, 0, false, true, false},
    {Format::kIQ2_S, true, 4, 4608, 3072, 8, 8, 0, false, true, false},
    {Format::kIQ2_S, true, 4, 3072, 4096, 4, 8, 0, true, true, false},
    {Format::kIQ2_S, true, 4, 3072, 3072, 4, 8, 0, false, true, false},
    {Format::kIQ2_S, true, 4, 3072, 1536, 4, 8, 0, false, true, false},
    {Format::kIQ2_S, true, 4, 1536, 3072, 8, 8, 0, false, true, false},
    {Format::kIQ2_XS, true, 2, 9216, 3072, 1, 16, 2, true, false, false},
    {Format::kIQ2_XS, true, 2, 3072, 4096, 1, 16, 2, true, false, false},
    {Format::kIQ2_XS, true, 2, 3072, 3072, 1, 16, 2, true, false, false},
    {Format::kIQ2_XS, true, 2, 1536, 3072, 1, 8, 4, true, false, false},
    {Format::kIQ2_XS, true, 3, 9216, 3072, 4, 8, 0, true, true, false},
    {Format::kIQ2_XS, true, 3, 3072, 4096, 4, 8, 0, true, true, false},
    {Format::kIQ2_XS, true, 3, 3072, 3072, 4, 8, 0, false, true, false},
    {Format::kIQ2_XS, true, 3, 1536, 3072, 8, 8, 0, true, true, false},
    {Format::kIQ2_XS, true, 4, 9216, 3072, 4, 8, 0, true, true, false},
    {Format::kIQ2_XS, true, 4, 3072, 4096, 4, 8, 0, true, true, false},
    {Format::kIQ2_XS, true, 4, 3072, 3072, 4, 8, 0, true, true, false},
    {Format::kIQ2_XS, true, 4, 1536, 3072, 8, 8, 0, false, true, false},
    {Format::kIQ2_XXS, true, 2, 9216, 3072, 1, 16, 2, true, false, false},
    {Format::kIQ2_XXS, true, 2, 4608, 3072, 1, 16, 2, true, false, false},
    {Format::kIQ2_XXS, true, 2, 4096, 3072, 1, 16, 2, true, false, false},
    {Format::kIQ2_XXS, true, 2, 3072, 3072, 1, 16, 2, true, false, false},
    {Format::kIQ2_XXS, true, 2, 1536, 3072, 1, 8, 4, true, false, false},
    {Format::kIQ2_XXS, true, 3, 9216, 3072, 4, 8, 0, true, true, false},
    {Format::kIQ2_XXS, true, 3, 4608, 3072, 8, 8, 0, true, true, false},
    {Format::kIQ2_XXS, true, 3, 4096, 3072, 8, 8, 0, true, true, false},
    {Format::kIQ2_XXS, true, 3, 3072, 3072, 4, 8, 0, true, true, false},
    {Format::kIQ2_XXS, true, 3, 1536, 3072, 8, 8, 0, true, true, false},
    {Format::kIQ2_XXS, true, 4, 9216, 3072, 4, 8, 0, true, true, false},
    {Format::kIQ2_XXS, true, 4, 4608, 3072, 8, 8, 0, true, true, false},
    {Format::kIQ2_XXS, true, 4, 4096, 3072, 8, 8, 0, true, true, false},
    {Format::kIQ2_XXS, true, 4, 3072, 3072, 4, 8, 0, true, true, false},
    {Format::kIQ2_XXS, true, 4, 1536, 3072, 8, 8, 0, true, true, false},
    {Format::kIQ3_S, true, 2, 262144, 3072, 1, 16, 2, false, false, false},
    {Format::kIQ3_S, true, 2, 9216, 3072, 1, 16, 2, true, false, false},
    {Format::kIQ3_S, true, 2, 4608, 3072, 1, 16, 2, true, false, false},
    {Format::kIQ3_S, true, 2, 3072, 4096, 1, 16, 2, true, false, false},
    {Format::kIQ3_S, true, 2, 4096, 3072, 1, 16, 2, true, false, false},
    {Format::kIQ3_S, true, 2, 3072, 3072, 1, 16, 2, true, false, false},
    {Format::kIQ3_S, true, 2, 3072, 1536, 1, 16, 2, true, false, false},
    {Format::kIQ3_S, true, 2, 1536, 3072, 1, 16, 2, true, false, false},
    {Format::kIQ3_S, true, 3, 262144, 3072, 2, 8, 0, false, true, false},
    {Format::kIQ3_S, true, 3, 9216, 3072, 4, 8, 0, true, true, false},
    {Format::kIQ3_S, true, 3, 4608, 3072, 8, 8, 0, false, true, false},
    {Format::kIQ3_S, true, 3, 3072, 4096, 4, 8, 0, true, true, false},
    {Format::kIQ3_S, true, 3, 4096, 3072, 8, 8, 0, false, true, false},
    {Format::kIQ3_S, true, 3, 3072, 3072, 4, 8, 0, true, true, false},
    {Format::kIQ3_S, true, 3, 3072, 1536, 4, 8, 0, false, true, false},
    {Format::kIQ3_S, true, 3, 1536, 3072, 8, 8, 0, false, true, false},
    {Format::kIQ3_S, true, 4, 262144, 3072, 2, 8, 0, false, true, false},
    {Format::kIQ3_S, true, 4, 9216, 3072, 4, 8, 0, true, true, false},
    {Format::kIQ3_S, true, 4, 4608, 3072, 8, 8, 0, false, true, false},
    {Format::kIQ3_S, true, 4, 3072, 4096, 4, 8, 0, true, true, false},
    {Format::kIQ3_S, true, 4, 4096, 3072, 8, 8, 0, false, true, false},
    {Format::kIQ3_S, true, 4, 3072, 3072, 4, 8, 0, true, true, false},
    {Format::kIQ3_S, true, 4, 3072, 1536, 4, 8, 0, false, true, false},
    {Format::kIQ3_S, true, 4, 1536, 3072, 8, 8, 0, false, true, false},
    {Format::kIQ3_XXS, true, 2, 9216, 3072, 1, 16, 2, true, false, false},
    {Format::kIQ3_XXS, true, 2, 4608, 3072, 1, 16, 2, true, false, false},
    {Format::kIQ3_XXS, true, 2, 4096, 3072, 1, 16, 2, true, false, false},
    {Format::kIQ3_XXS, true, 2, 3072, 4096, 1, 16, 2, true, false, false},
    {Format::kIQ3_XXS, true, 2, 3072, 3072, 1, 16, 2, true, false, false},
    {Format::kIQ3_XXS, true, 2, 3072, 1536, 1, 16, 2, true, false, false},
    {Format::kIQ3_XXS, true, 2, 1536, 3072, 1, 16, 2, true, false, false},
    {Format::kIQ3_XXS, true, 3, 9216, 3072, 4, 8, 0, true, true, false},
    {Format::kIQ3_XXS, true, 3, 4608, 3072, 8, 8, 0, true, true, false},
    {Format::kIQ3_XXS, true, 3, 4096, 3072, 8, 8, 0, false, true, false},
    {Format::kIQ3_XXS, true, 3, 3072, 4096, 4, 8, 0, true, true, false},
    {Format::kIQ3_XXS, true, 3, 3072, 3072, 4, 8, 0, true, true, false},
    {Format::kIQ3_XXS, true, 3, 3072, 1536, 4, 8, 0, true, true, false},
    {Format::kIQ3_XXS, true, 3, 1536, 3072, 8, 8, 0, true, true, false},
    {Format::kIQ3_XXS, true, 4, 9216, 3072, 4, 8, 0, false, true, false},
    {Format::kIQ3_XXS, true, 4, 4608, 3072, 8, 8, 0, true, true, false},
    {Format::kIQ3_XXS, true, 4, 4096, 3072, 8, 8, 0, false, true, false},
    {Format::kIQ3_XXS, true, 4, 3072, 4096, 4, 8, 0, true, true, false},
    {Format::kIQ3_XXS, true, 4, 3072, 3072, 4, 8, 0, true, true, false},
    {Format::kIQ3_XXS, true, 4, 3072, 1536, 4, 8, 0, true, true, false},
    {Format::kIQ3_XXS, true, 4, 1536, 3072, 8, 8, 0, true, true, false},
    {Format::kIQ4_XS, true, 4, 2048, 4096, 1, 16, 2, false, false, false},
    {Format::kIQ4_XS, true, 8, 2048, 4096, 1, 16, 2, false, false, false},
    {Format::kIQ4_XS, false, 4, 12288, 2048, 1, 16, 2, false, false, true},
    {Format::kIQ4_XS, false, 4, 2048, 4096, 1, 8, 4, false, false, true},
    {Format::kIQ4_XS, false, 8, 2048, 4096, 1, 8, 4, false, false, false},
    // ---- end: iqm small ----
};
namespace detail {
template <class Act>
inline const Small* small_entry(Format f, int M, int N, int K) {  // the most similar measured shape
    constexpr bool q16 = std::is_same<Act, ActQ16>::value;
    const Small* best = nullptr;
    double off = 0.0;
    for (int pass = 0; pass < 2 && !best; ++pass) {
        for (const Small& m : kSmall) {
            if ((pass == 0 && (m.format != f || m.q16 != q16 || m.M != M)) || (m.cores && (!q16 || M == 2 || M > 4 || f == Format::kIQ4_XS))) continue;
            const double a = static_cast<double>(m.N) * m.K, b = static_cast<double>(N) * K, d = (a > b ? a / b : b / a) + (m.K == K ? 0.0 : 0.25);
            if (!best || d < off) { best = &m; off = d; }
        }
    }
    return best;
}
}  // namespace detail
// At most 64 registers per thread, for any card; meant for cards with few SMs. Every format, M and activation type of this header has such a build.
template <class Act>
inline Config small_config(const Card& card, Format f, int M, int N, int K) {
    const int sms = card.sm_count > 0 ? card.sm_count : 1;
    Config c;
    c.small = true;
    c.rows = 1;
    c.warps = 16;
    c.ctas = 2 * sms;
    c.loads_first = true;
    const Small* s = detail::small_entry<Act>(f, M, N, K);
    if (!s) return c;
    c.cores = s->cores;
    c.rows = s->cores ? 8 : 1;
    c.split = s->split <= (s->cores ? K / 128 : (K + 1023) / 1024) ? s->split : 1;
    c.warps = s->warps;
    c.ctas = (s->per_sm > 0 ? s->per_sm : 32 / s->warps) * sms;
    c.loads_first = s->loads_first;
    c.exact_shape = s->format == f && s->q16 == std::is_same<Act, ActQ16>::value && s->M == M && s->N == N && s->K == K && sms == 48;
    return c;
}
// exact_shape = false in what default_config() returns means: this shape was not measured, search a setting before you rely on it.
// Such a shape starts from the most similar measured one; then the split follows the number of rows, so that a small matrix still gives every SM something to do.
// measured = false: as if this shape had not been measured (for tests of the rule).
template <class Act>
inline Config default_config(const Card& card, Format f, int M, int N, int K, bool measured = true) {
    static_assert(!std::is_same<Act, ActF32>::value, "x in 16 bits or Q8_1");
    constexpr bool q16 = std::is_same<Act, ActQ16>::value;
    const int sms = card.sm_count > 0 ? card.sm_count : 1;
    const Small* few = detail::small_entry<Act>(f, M, N, K);
    if (measured && sms < 60 && few && few->wins && few->format == f && few->q16 == q16 && few->M == M && few->N == N && few->K == K) return small_config<Act>(card, f, M, N, K);
    const Measured* best = nullptr;
    double off = 0.0;
    for (int pass = 0; pass < 2 && !best; ++pass) {  // first this format, activation type and M, then any that is compiled for them
        for (const Measured& m : kMeasured) {
            if (m.big != (sms >= 100) || (!measured && m.N == N && m.K == K) || (pass == 0 && (m.format != f || m.q16 != q16 || m.M != M)) || (m.cores && (!q16 || M == 2 || (m.M <= 4) != (M <= 4) || f == Format::kIQ4_XS || (f == Format::kIQ2_XXS && M == 8 && m.rows == 8))) || (m.rows == 4 && M > 4)) continue;
            const double a = static_cast<double>(m.N) * m.K, b = static_cast<double>(N) * K, d = (a > b ? a / b : b / a) + (m.K == K ? 0.0 : 0.25);
            if (!best || d < off) { best = &m; off = d; }
        }
    }
    Config c;
    c.ctas = 4 * sms;
    if (!best) return c;
    const int chunks = (K + 1023) / 1024;
    c.cores = best->cores;
    c.rows = best->rows;
    c.warps = best->warps;
    c.split = best->split <= (c.cores ? K / (best->rows == 8 ? 256 : 128) : chunks) ? best->split : 1;
    c.ctas = (best->per_sm > 0 ? best->per_sm : (c.cores ? 8 : 32) / best->warps) * sms;
    c.burst = best->burst && f != Format::kIQ4_XS && chunks <= (best->rows == 1 ? 4 : 3) && N <= 64 * best->rows * sms;
    c.loads_first = best->loads_first;
    c.exact_shape = best->format == f && best->q16 == q16 && best->M == M && best->N == N && best->K == K && (sms == 170 || sms == 48);
    if (!c.exact_shape && !c.burst) {
        const int most = c.cores ? (K / (c.rows == 8 ? 256 : 128) < 8 ? K / (c.rows == 8 ? 256 : 128) : 8) : chunks < 4 ? chunks : 4;  // warps that can share a group of rows
        const auto working = [&] { return static_cast<long long>((N + c.rows - 1) / c.rows) * c.split; };  // warps with work
        while (2 * c.split <= most && working() < 8 * sms) c.split *= 2;
        while (!c.cores && c.rows > 1 && working() < 3 * sms) c.rows /= 2;
        if (c.warps < c.split) c.warps = c.split;
    }
    return c;
}

}  // namespace strata::cuda::sm120_v3::iqm
