#pragma once
// mma16_sm120.cuh — one matrix times M = 2, 3, 4 or 8 activation rows on the INT8 tensor cores of Blackwell, for x in 16 bits (ActQ16) or in Q8_1 (ActQ81):
// Q5_K, Q4_K, IQ4_XS, Q6_K, Q8_0.
//
//   using namespace strata::cuda::sm120_v3;
//   GroupedGemv<ActQ16> g{};  g.dense = weights;  g.x = {q, meta};  g.y = y;  g.M = 4;  g.N = 12288;  g.K = 2048;
//   mma16::Config c = mma16::default_config(card, mma16::Format::kQ5_K, 4, 12288, 2048);        // IQ4_XS: also mma16::set_levels(c, levels)
//   cudaError_t e = mma16::launch_as<mma16::Format::kQ5_K, 4>(g, c, stream, /*pdl=*/true);
//
// WHERE IT WINS: Q5_K, Q4_K and IQ4_XS with 16-bit x on wide matrices such as 12288x2048 (SETTINGS_LIST.md). Not for Q8_0 with M = 2, 3 or 4: there the plain products are faster on
// both cards, by up to 1.55x (RTX 5090) and 2x (RTX 5070, 3072x16384) in a decoder. Use dense_m_sm120.cuh for these.
//
// Weights: the GGUF blocks as they are in the file. K is a multiple of 256; weights, x and meta are 16-byte aligned, and the weights are readable up to the next
// multiple of 16 bytes after their end.
// PDL: weights are read before the wait, so no kernel of the chain may write them; x is read and y written after it. The trigger comes after wait and fence.
// early_trigger (off by default) triggers before the own wait. It is allowed only if every later kernel executes its own wait before it reads
// anything that the chain has written since the last checkpoint. A checkpoint is a kernel that triggers after its own wait: when the next kernel starts,
// everything in front of the checkpoint is complete. Behind an early trigger that is not so, not even for kernels further back than the one in front.
// Constant data (weights, codebooks) may always be read before the wait.
//
// HOW IT WORKS
//   mma.m16n8k32 multiplies 32 weights of 16 rows by 8 columns of bytes, one per activation row. A 16-bit activation is q = 256 * (q >> 8) + (q & 255): a signed and an
//   UNSIGNED byte, so it takes two MMAs, s8 x s8 and s8 x u8. (Two signed bytes cannot hold every q: q >= 32640 would need a high byte of 128, and the largest value of a
//   block is 32767.) Everything up to the block's scale is exact in integers. Every lane loads just the bytes that its place in the MMA needs, so weights are not moved
//   between lanes. All M cost nearly the same: with M = 4 half of the columns are idle, with M = 2 three quarters. M = 2 and 3 are tested for Q8_0 only.
#include "iq_sm120.cuh"
#include "q4_sm120.cuh"
#include "q5k_sm120.cuh"

namespace strata::cuda::sm120_v3::mma16 {

enum class Format : std::uint8_t { kQ5_K, kQ4_K, kIQ4_XS, kQ6_K, kQ8_0 };

namespace detail {
struct Part {  // of one row and one group of 32 weights: value = scale * sum(w q) - off * sum(q)
    float scale, off;
};
__device__ __forceinline__ std::uint32_t load32(const std::uint8_t* p) { return __ldcs(reinterpret_cast<const unsigned int*>(p)); }
__device__ __forceinline__ std::uint32_t load16(const std::uint8_t* p) { return __ldcs(reinterpret_cast<const unsigned short*>(p)); }
struct Pair { std::uint32_t a, b; };  // four bytes at an even address, from aligned words; odd = address & 2
__device__ __forceinline__ Pair load_pair(const std::uint8_t* p, int odd) { return {load32(p - odd), load32(p + odd)}; }
__device__ __forceinline__ std::uint32_t join(const Pair& p, int odd) { return __funnelshift_rc(p.a, p.b, 8 * odd); }

// Two 6-bit fields of the scale header of Q4_K and Q5_K.
__device__ __forceinline__ Part k_part(const uint4& h, int s) {
    const int i = 8 * (s & 3);
    const std::uint32_t scale = s < 4 ? h.y >> i & 63u : (h.w >> i & 15u) | (h.y >> i >> 2 & 48u), min = s < 4 ? h.z >> i & 63u : (h.w >> i >> 4 & 15u) | (h.z >> i >> 2 & 48u);
    return {q4::half_bits(h.x & 0xFFFFu) * small_int_to_float(static_cast<int>(scale)), q4::half_bits(h.x >> 16) * small_int_to_float(static_cast<int>(min))};
}

// A stage is what a lane loads at once: kUnits groups of 32 weights of one row, kStage bytes of the row. Lane t of four needs weights 4 t .. 4 t + 3 (word 0) and
// 4 t + 16 .. 4 t + 19 (word 1) of every group s. kHalves: the two words have scales of their own.
struct Q5K {
    static constexpr int kUnits = 8, kStage = 176;
    static constexpr bool kAnyGroup = false;  // true: part() may get another s in every lane, which shares work at M = 4. Measured slower for Q5_K, faster for Q4_K and IQ4_XS
    static constexpr bool kHalves = false, kOffset = true;
    struct Raw { uint4 h; std::uint32_t f[2], n[4][2]; };
    static __device__ __forceinline__ Raw load(const std::uint8_t* p, int t, int) {
        Raw r;
        r.h = load_stream16(p);
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            r.f[i] = load32(p + 16 + 4 * t + 16 * i);
#pragma unroll
            for (int k = 0; k < 4; ++k) r.n[k][i] = load32(p + 48 + 32 * k + 4 * t + 16 * i);
        }
        return r;
    }
    static __device__ __forceinline__ void words(const Raw& r, int s, int, const std::uint32_t*, std::uint32_t (&w)[2]) {
#pragma unroll
        for (int i = 0; i < 2; ++i) w[i] = q5k::merge5(r.n[s >> 1][i] >> (4 * (s & 1)), r.f[i], 4 - s);
    }
    static __device__ __forceinline__ Part part(const Raw& r, int s, int, int) { return k_part(r.h, s); }
};
struct Q4K {
    static constexpr int kUnits = 8, kStage = 144;
    static constexpr bool kAnyGroup = true;
    static constexpr bool kHalves = false, kOffset = true;
    struct Raw { uint4 h; std::uint32_t n[4][2]; };
    static __device__ __forceinline__ Raw load(const std::uint8_t* p, int t, int) {
        Raw r;
        r.h = load_stream16(p);
#pragma unroll
        for (int i = 0; i < 2; ++i) {
#pragma unroll
            for (int k = 0; k < 4; ++k) r.n[k][i] = load32(p + 16 + 32 * k + 4 * t + 16 * i);
        }
        return r;
    }
    static __device__ __forceinline__ void words(const Raw& r, int s, int, const std::uint32_t*, std::uint32_t (&w)[2]) {
        w[0] = r.n[s >> 1][0] >> (4 * (s & 1)) & 0x0F0F0F0Fu;
        w[1] = r.n[s >> 1][1] >> (4 * (s & 1)) & 0x0F0F0F0Fu;
    }
    static __device__ __forceinline__ Part part(const Raw& r, int s, int, int) { return k_part(r.h, s); }
};
struct IQ4XS {
    static constexpr int kUnits = 8, kStage = 136;
    static constexpr bool kAnyGroup = true;
    static constexpr bool kHalves = false, kOffset = false;
    struct Raw { uint2 h; std::uint32_t n[8]; };
    static __device__ __forceinline__ Raw load(const std::uint8_t* p, int t, int) {
        Raw r;
        r.h = __ldcs(reinterpret_cast<const uint2*>(p));
#pragma unroll
        for (int s = 0; s < 8; ++s) r.n[s] = load32(p + 8 + 16 * s + 4 * t);
        return r;
    }
    static __device__ __forceinline__ void words(const Raw& r, int s, int, const std::uint32_t* level, std::uint32_t (&w)[2]) {  // low nibbles: word 0, high ones: word 1
        const std::uint32_t v = r.n[s], pick = v & 0x77777777u, up = v << 4;
        std::uint32_t p[2];
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const std::uint32_t mask = iq::detail::prmt(up, v, h ? 0xFBEAu : 0xD9C8u);  // 0xFF where bit 3 of the nibble is set
            p[h] = (__byte_perm(level[0], level[1], pick >> (16 * h)) & ~mask) | (__byte_perm(level[2], level[3], pick >> (16 * h)) & mask);
        }
        w[0] = __byte_perm(p[0], p[1], 0x6420);
        w[1] = __byte_perm(p[0], p[1], 0x7531);
    }
    static __device__ __forceinline__ Part part(const Raw& r, int s, int, int) {
        const int k = static_cast<int>((r.h.y >> (4 * s) & 15u) | (r.h.x >> (16 + 2 * s) & 3u) << 4) - 32;
        return {q4::half_bits(r.h.x & 0xFFFFu) * small_int_to_float(k), 0.0f};
    }
};
struct Q6K {  // 210 bytes, so every second block starts 2 bytes after a multiple of 4
    static constexpr int kUnits = 8, kStage = 210;
    static constexpr bool kAnyGroup = false;
    static constexpr bool kHalves = true, kOffset = false;
    struct Raw { Pair lo[4][2], hi[2][2]; std::uint32_t s[5], d; };
    static __device__ __forceinline__ Raw load(const std::uint8_t* p, int t, int odd) {
        Raw r;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
#pragma unroll
            for (int k = 0; k < 4; ++k) r.lo[k][i] = load_pair(p + 32 * k + 4 * t + 16 * i, odd);
#pragma unroll
            for (int k = 0; k < 2; ++k) r.hi[k][i] = load_pair(p + 128 + 32 * k + 4 * t + 16 * i, odd);
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) r.s[i] = load32(p + 192 - odd + 4 * i);
        r.s[4] = load32(p + 204 + odd);  // the last word of the 16 scales; with odd = 2 it also holds d
        r.d = load16(p + 208);
        return r;
    }
    static __device__ __forceinline__ void words(const Raw& r, int s, int odd, const std::uint32_t*, std::uint32_t (&w)[2]) {
        const int half = s >> 2, part = s & 3;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const std::uint32_t lo = join(r.lo[2 * half + (part & 1)][i], odd) >> (part & 2 ? 4 : 0), hi = join(r.hi[half][i], odd);
            const std::uint32_t top = part < 3 ? hi << (4 - 2 * part) : hi >> 2;
            const std::uint32_t n = (lo & 0x0F0F0F0Fu) | (top & 0x30303030u);
            w[i] = ((n | 0x80808080u) - 0x20202020u) ^ 0x80808080u;  // n - 32 as signed bytes; no borrow between them, because 128 + n - 32 lies in 96..159
        }
    }
    static __device__ __forceinline__ Part part(const Raw& r, int s, int odd, int half) {
        const int at = 2 * s + half;  // scale of 16 weights
        const int byte = at + odd, word = byte >> 2;
        const std::uint32_t v = word >= 4 || (odd == 0 && word == 3) ? (word >= 4 ? r.s[4] : r.s[3]) : r.s[word];
        const int k = static_cast<int>(v << (24 - 8 * (byte & 3))) >> 24;
        return {q4::half_bits(r.d) * small_int_to_float(k), 0.0f};
    }
};
struct Q80 {  // blocks of 34 bytes with 32 weights; a stage is four of them
    static constexpr int kUnits = 4, kStage = 136;
    static constexpr bool kAnyGroup = false;
    static constexpr bool kHalves = false, kOffset = false;
    struct Raw { Pair q[4][2]; std::uint32_t d[4]; };
    static __device__ __forceinline__ int odd_of(int s) { return s & 1 ? 0 : 2; }  // of the weights of block s; a stage starts at a multiple of 8
    static __device__ __forceinline__ Raw load(const std::uint8_t* p, int t, int) {
        Raw r;
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            r.d[s] = load16(p + 34 * s);
            r.q[s][0] = load_pair(p + 34 * s + 2 + 4 * t, odd_of(s));
            r.q[s][1] = load_pair(p + 34 * s + 18 + 4 * t, odd_of(s));
        }
        return r;
    }
    static __device__ __forceinline__ void words(const Raw& r, int s, int, const std::uint32_t*, std::uint32_t (&w)[2]) {
        w[0] = join(r.q[s][0], odd_of(s));
        w[1] = join(r.q[s][1], odd_of(s));
    }
    static __device__ __forceinline__ Part part(const Raw& r, int s, int, int) { return {q4::half_bits(r.d[s]), 0.0f}; }
};

template <class Act> struct Args {
    const std::uint8_t* weights;
    Act x;
    float* y;
    std::uint32_t level[4];
    int N, K, units, stages;  // units: K / 32
    int groups;               // tiles of 16 rows that a team of warps works on one after the other
    int log2_split;
    bool trigger_first, loads_first;
};
constexpr int kMaxHeld = 4;  // tiles whose parts a split team keeps in shared memory

template <bool kUnsigned>  // of the activations
__device__ __forceinline__ void mma(int (&c)[4], const std::uint32_t (&a)[4], std::uint32_t b0, std::uint32_t b1) {
    if constexpr (kUnsigned) asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.u8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};"
        : "=r"(c[0]), "=r"(c[1]), "=r"(c[2]), "=r"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(0));
    else asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};"
        : "=r"(c[0]), "=r"(c[1]), "=r"(c[2]), "=r"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(0));
}

// kHold = 0: a warp walks along its stages, the next one always under way. kHold = 1, 2: it has exactly so many stages, all loaded before the wait.
template <int M> __device__ __forceinline__ int token_of(int i) { return M == 3 ? min(i & 3, 2) : i & (M - 1); }  // of column i of the MMA; spare columns repeat a token
template <class F, class Act, int M, bool kSplit, int kHold>
__device__ __forceinline__ void mma16_body(const Args<Act>& a) {
    constexpr bool kQ16 = std::is_same<Act, ActQ16>::value;
    // With M up to 4 lanes t and t ^ 2 get the same results from the MMA. They share the work after it: lanes 0, 1 scale the groups with even s, lanes 2, 3 those with odd s.
    constexpr bool kShare = M <= 4 && F::kAnyGroup;
    __shared__ float held[kSplit ? 8 : 1][kSplit ? kMaxHeld : 1][32][4];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, grp = lane >> 2, t = lane & 3;
    if (a.trigger_first) pdl_trigger();
    const bool triggers = !a.trigger_first && warp == 0;
    if (triggers && !a.loads_first) pdl_wait_fence_trigger();

    const int index = blockIdx.x * (blockDim.x >> 5) + warp, owner = index >> a.log2_split, slice = index & ((1 << a.log2_split) - 1);
    const int lo = kSplit ? a.stages * slice >> a.log2_split : 0, hi = kSplit ? a.stages * (slice + 1) >> a.log2_split : a.stages;
    const int first_tile = owner * a.groups;
    const std::size_t row_bytes = static_cast<std::size_t>(a.stages) * F::kStage;
    const std::uint32_t base_low = static_cast<std::uint32_t>(reinterpret_cast<std::uintptr_t>(a.weights));
    const bool busy = 16 * first_tile < a.N && lo < hi;

    using Raw = typename F::Raw;
    const auto row_of = [&](int g, int j) { return min(16 * (first_tile + g) + grp + 8 * j, a.N - 1); };
    const auto odd_of = [&](int row, int st) { return static_cast<int>((base_low + static_cast<std::uint32_t>(row) * static_cast<std::uint32_t>(row_bytes) + static_cast<std::uint32_t>(st * F::kStage)) & 2u); };
    const auto stage = [&](Raw (&to)[2], int g, int st) {
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int row = row_of(g, j);
            to[j] = F::load(a.weights + static_cast<std::size_t>(row) * row_bytes + st * F::kStage, t, odd_of(row, st));
        }
    };
    Raw raw[2][2];  // kHold = 0: the stage under work and the next one
    if (busy) {     // on its way while the kernel in front finishes
        stage(raw[0], 0, lo);
        if (kHold == 2) stage(raw[1], 0, lo + 1);
    }
    if (!triggers) pdl_wait();
    else if (a.loads_first) pdl_wait_fence_trigger();

    const std::uint32_t level[4] = {a.level[0], a.level[1], a.level[2], a.level[3]};
    float acc[2][2] = {{0.0f, 0.0f}, {0.0f, 0.0f}};  // [weight row][activation row 2 t, 2 t + 1]
    const auto multiply = [&](const Raw (&now)[2], int g, int st) {
        const int odd[2] = {odd_of(row_of(g, 0), st), odd_of(row_of(g, 1), st)};
        const auto* xq = a.x.q + static_cast<std::size_t>(token_of<M>(grp)) * a.K + 32 * F::kUnits * st + 4 * t;  // this lane's part of x: column grp of the MMA
        int even[4] = {0, 0, 0, 0};  // kShare: the results of the last group with even s
#pragma unroll
        for (int s = 0; s < F::kUnits; ++s) {
            std::uint32_t w[2][2], x[2][2];  // [weight row][word], [plane][word]
#pragma unroll
            for (int j = 0; j < 2; ++j) F::words(now[j], s, odd[j], level, w[j]);
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                if constexpr (kQ16) {
                    const uint2 v = *reinterpret_cast<const uint2*>(xq + 32 * s + 16 * i);
                    x[0][i] = __byte_perm(v.x, v.y, 0x7531);
                    x[1][i] = __byte_perm(v.x, v.y, 0x6420);
                } else {
                    x[0][i] = *reinterpret_cast<const std::uint32_t*>(xq + 32 * s + 16 * i);
                }
            }
            int c[2][2][2];  // [weight row][half][column]
#pragma unroll
            for (int j = 0; j < (F::kHalves ? 2 : 1); ++j) {
                // rows g and g + 8 for columns 0-15, then for columns 16-31. kHalves: columns 0-15 of a weight row in row g, its columns 16-31 in row g + 8
                const std::uint32_t m[4] = {w[j][0], F::kHalves ? 0u : w[1][0], F::kHalves ? 0u : w[0][1], F::kHalves ? w[j][1] : w[1][1]};
                int r[4];
                mma<false>(r, m, x[0][0], x[0][1]);
                if constexpr (kQ16) {
                    int low[4];
                    mma<true>(low, m, x[1][0], x[1][1]);
#pragma unroll
                    for (int k = 0; k < 4; ++k) r[k] = (r[k] << 8) + low[k];
                }
                if constexpr (F::kHalves) { c[j][0][0] = r[0]; c[j][0][1] = r[1]; c[j][1][0] = r[2]; c[j][1][1] = r[3]; }
                else { c[0][0][0] = r[0]; c[0][0][1] = r[1]; c[1][0][0] = r[2]; c[1][0][1] = r[3]; }
            }
            if constexpr (kShare) {
                if (!(s & 1)) {
#pragma unroll
                    for (int k = 0; k < 4; ++k) even[k] = c[k >> 1][0][k & 1];
                    continue;
                }
#pragma unroll
                for (int k = 0; k < 4; ++k) c[k >> 1][0][k & 1] = t < 2 ? even[k] : c[k >> 1][0][k & 1];
            }
            const int mine = kShare ? s - (t < 2 ? 1 : 0) : s, u = st * F::kUnits + mine;
            uint2 e[2];
#pragma unroll
            for (int k = 0; k < 2; ++k) e[k] = *reinterpret_cast<const uint2*>(a.x.meta + static_cast<std::size_t>(token_of<M>(2 * t + k)) * a.units + u);
#pragma unroll
            for (int j = 0; j < 2; ++j) {
#pragma unroll
                for (int i = 0; i < (F::kHalves ? 2 : 1); ++i) {
                    const Part p = F::part(now[j], mine, odd[j], i);
#pragma unroll
                    for (int k = 0; k < 2; ++k) {
                        float v = p.scale * static_cast<float>(c[j][i][k]);
                        if (F::kOffset) v = fmaf(-p.off, small_int_to_float(static_cast<int>(e[k].y)), v);
                        acc[j][k] = fmaf(__uint_as_float(e[k].x), v, acc[j][k]);
                    }
                }
            }
        }
    };
    const auto store = [&](int g, int j, int k, float v) {
        const int m = 2 * t + k, row = 16 * (first_tile + g) + grp + 8 * j;
        if (m < M && row < a.N) a.y[static_cast<std::size_t>(m) * a.N + row] = v;
    };
    const auto finish = [&](int g) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            if constexpr (kShare) acc[i >> 1][i & 1] += __shfl_xor_sync(0xFFFFFFFFu, acc[i >> 1][i & 1], 2);
            if constexpr (kSplit) held[warp][g][lane][i] = acc[i >> 1][i & 1];
            else store(g, i >> 1, i & 1, acc[i >> 1][i & 1]);
            acc[i >> 1][i & 1] = 0.0f;
        }
    };

    if constexpr (kHold > 0) {
        if (busy) {
            multiply(raw[0], 0, lo);
            if (kHold == 2) multiply(raw[1], 0, lo + 1);
            finish(0);
        }
    } else if (busy) {
        int g = 0, st = lo;
#pragma unroll 1
        for (;;) {
            const bool done = st + 1 >= hi;
            const int next_st = done ? lo : st + 1, next_g = done ? g + 1 : g;
            const bool more = next_g < a.groups && 16 * (first_tile + next_g) < a.N;
            if (more) stage(raw[1], next_g, next_st);
            multiply(raw[0], g, st);
            if (done) finish(g);
            if (!more) break;
            raw[0][0] = raw[1][0];
            raw[0][1] = raw[1][1];
            st = next_st;
            g = next_g;
        }
    }
    if constexpr (kSplit) {
        __syncthreads();
        if (slice == 0) {
#pragma unroll 1
            for (int g = 0; g < a.groups && 16 * (first_tile + g) < a.N; ++g) {
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    float v = 0.0f;
#pragma unroll 1
                    for (int k = 0; k < 1 << a.log2_split; ++k) v += held[warp + k][g][lane][i];
                    store(g, i >> 1, i & 1, v);
                }
            }
        }
    }
}
template <class F, class Act, int M, bool kSplit, int kHold>
__global__ __launch_bounds__(256) void mma16_kernel(const Args<Act> a) { mma16_body<F, Act, M, kSplit, kHold>(a); }
}  // namespace detail

struct Config {
    int warps = 4;             // per block, 1 to 8
    int groups = 1;            // tiles of 16 rows per team of warps, one after the other
    int split = 1;             // warps that share a tile: 1, 2, 4, 8, at most `warps`
    // burst and early_trigger: the next kernel starts only when every block of this one has started. If the blocks do not all fit on the card at once (RTX 5070: 3072 rows), that
    // is after the wait of the first ones, and a later kernel that reads without waiting goes unnoticed; with 384 rows the same mistake showed in every run. So a chain that
    // runs without errors on a small card is no proof that its early triggers are allowed. On small cards default_config() takes burst only where it gained at least 2%.
    bool burst = false;        // every warp loads all its stages (256 weights; Q8_0: 128) before the wait: needs split > 1, groups = 1 and one or two stages per warp
    bool loads_first = false;  // the warp that triggers: its own first loads before (true) or after wait, fence, trigger. Both are safe; measured per shape
    bool early_trigger = false;
    bool small = false;        // at most 64 registers per thread. This kernel needs more, except with burst and one stage per warp (split = K / 256; not Q6_K). Without burst Q5_K and
                               // Q4_K go to the small build of q5k_sm120.cuh with the same warps, groups and split. Anything else is refused, never replaced by a larger build
    bool exact_shape = false;
    std::uint32_t level[4] = {0, 0, 0, 0};  // IQ4_XS
};
inline void set_levels(Config& c, const std::int8_t* levels16) {
    for (int i = 0; i < 4; ++i) c.level[i] = 0;
    for (int i = 0; i < 16; ++i) c.level[i / 4] |= static_cast<std::uint32_t>(static_cast<std::uint8_t>(levels16[i])) << (8 * (i % 4));
}

template <Format F> struct PartOf;
template <> struct PartOf<Format::kQ5_K> { using type = detail::Q5K; };
template <> struct PartOf<Format::kQ4_K> { using type = detail::Q4K; };
template <> struct PartOf<Format::kIQ4_XS> { using type = detail::IQ4XS; };
template <> struct PartOf<Format::kQ6_K> { using type = detail::Q6K; };
template <> struct PartOf<Format::kQ8_0> { using type = detail::Q80; };

template <class Act> using KernelFn = void (*)(detail::Args<Act>);
template <Format F, int M, class Act>
inline KernelFn<Act> kernel_as(bool split, int hold = 0) {  // hold: stages per warp if all of them are loaded before the wait, else 0
    using P = typename PartOf<F>::type;
    if (!split) return detail::mma16_kernel<P, Act, M, false, 0>;
    return hold == 1 ? detail::mma16_kernel<P, Act, M, true, 1> : hold == 2 ? detail::mma16_kernel<P, Act, M, true, 2> : detail::mma16_kernel<P, Act, M, true, 0>;
}
inline const void* x_pointer(const ActQ81& x) { return reinterpret_cast<std::uintptr_t>(x.meta) & 15u ? nullptr : x.q; }
inline const void* x_pointer(const ActQ16& x) { return reinterpret_cast<std::uintptr_t>(x.meta) & 15u ? nullptr : x.q; }

// Returns cudaErrorInvalidValue, and launches nothing, for anything but one matrix with this M, and for a bad configuration or alignment.
template <Format F, int M, class Act>
inline cudaError_t launch_as(const GroupedGemv<Act>& g, const Config& c, cudaStream_t stream, bool pdl) {
    static_assert(M == 4 || M == 8 || ((M == 2 || M == 3) && F == Format::kQ8_0), "M is 4 or 8; 2 and 3 only for Q8_0");
    using P = typename PartOf<F>::type;
    const auto bad = [](const void* p) { return p == nullptr || (reinterpret_cast<std::uintptr_t>(p) & 15u) != 0; };
    if (g.M != M || g.sum || bad(g.dense) || bad(x_pointer(g.x)) || !g.y || g.N < 1 || g.K < 256 || g.K % 256 != 0 || c.warps < 1 || c.warps > 8 || c.groups < 1 || c.split < 1 || c.warps % c.split != 0) return cudaErrorInvalidValue;
    detail::Args<Act> a{};
    a.weights = g.dense;
    a.x = g.x;
    a.y = g.y;
    for (int i = 0; i < 4; ++i) a.level[i] = c.level[i];
    if (F == Format::kIQ4_XS && (a.level[0] | a.level[1] | a.level[2] | a.level[3]) == 0) return cudaErrorInvalidValue;  // set_levels() was forgotten
    a.N = g.N;
    a.K = g.K;
    a.units = g.K / 32;
    a.stages = a.units / P::kUnits;
    a.groups = c.groups;
    while ((1 << a.log2_split) < c.split) ++a.log2_split;
    if ((1 << a.log2_split) != c.split || c.split > a.stages || (c.split > 1 && c.groups > detail::kMaxHeld)) return cudaErrorInvalidValue;
    const int hold = c.burst ? a.stages / c.split : 0;
    if (c.small && !(c.burst && hold == 1 && F != Format::kQ6_K)) {
        if constexpr ((F == Format::kQ5_K || F == Format::kQ4_K) && (M == 4 || M == 8)) {
            if (c.burst) return cudaErrorInvalidValue;
            q5k::Config q;
            q.small = true;
            q.groups = c.groups;
            q.split = c.split;
            q.warps = c.warps;
            q.early_trigger = c.early_trigger;
            return q5k::launch_m<M, F == Format::kQ5_K ? q5k::Format::kQ5_K : q5k::Format::kQ4_K>(g, q, stream, pdl);
        } else {
            return cudaErrorInvalidValue;
        }
    }
    if (c.burst && (c.split < 2 || c.groups != 1 || a.stages % c.split != 0 || hold > 2)) return cudaErrorInvalidValue;
    a.trigger_first = c.early_trigger || !pdl;
    a.loads_first = c.loads_first;
    const int tiles = (g.N + 15) / 16, teams = (tiles + c.groups - 1) / c.groups, per = c.warps / c.split;
    return sm120_v3::launch(kernel_as<F, M, Act>(c.split > 1, hold), dim3(static_cast<unsigned>((teams + per - 1) / per)), dim3(static_cast<unsigned>(32 * c.warps)), 0, stream, pdl, a);
}

// Measured on an RTX 5090 (170 SMs) and an RTX 5070 (48 SMs), linked launches, safe trigger (test_bench_m48.cu). exact_shape is true for these shapes on cards with these SM
// counts. Everything else gets the setting of the measured shape with the most similar number of weights, from the RTX 5090 for 100 SMs and more, else from the RTX 5070.
// This kernel is not the fastest one everywhere: with Q8_1 the row kernels often win at M = 4 (SETTINGS_LIST.md).
struct Measured {
    Format format;
    bool q16, big;  // ActQ16 or ActQ81; RTX 5090 or RTX 5070
    int M, N, K;
    unsigned char warps, groups, split;
    bool burst, loads_first;
};
inline constexpr Measured kMeasured[] = {
    // ---- written by make_defaults.py: mma16 ----
    {Format::kIQ4_XS, true, true, 4, 12288, 2048, 4, 1, 4, true, false},
    {Format::kIQ4_XS, true, true, 4, 8192, 2048, 8, 1, 4, true, false},
    {Format::kIQ4_XS, true, true, 8, 12288, 2048, 8, 1, 4, true, false},
    {Format::kIQ4_XS, true, true, 8, 8192, 2048, 4, 1, 4, true, false},
    {Format::kIQ4_XS, true, false, 4, 8192, 2048, 4, 1, 1, false, true},
    {Format::kIQ4_XS, true, false, 8, 12288, 2048, 2, 1, 1, false, false},
    {Format::kIQ4_XS, true, false, 8, 8192, 2048, 2, 1, 1, false, false},
    {Format::kIQ4_XS, true, false, 8, 2048, 4096, 8, 1, 8, true, true},
    {Format::kIQ4_XS, false, true, 8, 12288, 2048, 2, 1, 2, false, false},
    {Format::kIQ4_XS, false, true, 8, 8192, 2048, 4, 1, 4, true, false},
    {Format::kIQ4_XS, false, false, 8, 12288, 2048, 2, 1, 1, false, false},
    {Format::kIQ4_XS, false, false, 8, 8192, 2048, 2, 1, 1, false, true},
    {Format::kIQ4_XS, false, false, 8, 2048, 4096, 8, 1, 8, true, false},
    {Format::kQ4_K, true, true, 4, 12288, 2048, 4, 1, 4, true, false},
    {Format::kQ4_K, true, true, 8, 12288, 2048, 4, 1, 4, true, false},
    {Format::kQ4_K, true, true, 8, 2048, 4096, 8, 1, 8, true, false},
    {Format::kQ4_K, true, false, 4, 12288, 2048, 2, 1, 1, false, false},
    {Format::kQ4_K, true, false, 4, 2048, 4096, 8, 1, 4, false, true},
    {Format::kQ4_K, true, false, 8, 12288, 2048, 2, 1, 1, false, true},
    {Format::kQ4_K, true, false, 8, 2048, 4096, 8, 1, 4, false, true},
    {Format::kQ4_K, false, false, 8, 12288, 2048, 4, 1, 2, false, true},
    {Format::kQ5_K, true, true, 4, 12288, 2048, 2, 1, 2, false, true},
    {Format::kQ5_K, true, true, 4, 8192, 2048, 8, 1, 4, true, false},
    {Format::kQ5_K, true, true, 8, 12288, 2048, 2, 1, 2, false, true},
    {Format::kQ5_K, true, true, 8, 8192, 2048, 8, 1, 4, true, false},
    {Format::kQ5_K, true, true, 8, 2048, 4096, 8, 1, 4, false, true},
    {Format::kQ5_K, true, false, 4, 12288, 2048, 4, 1, 2, false, true},
    {Format::kQ5_K, true, false, 4, 8192, 2048, 4, 1, 2, false, true},
    {Format::kQ5_K, true, false, 4, 2048, 4096, 8, 1, 8, false, true},
    {Format::kQ5_K, true, false, 8, 12288, 2048, 2, 1, 1, false, true},
    {Format::kQ5_K, true, false, 8, 8192, 2048, 8, 1, 2, false, false},
    {Format::kQ5_K, true, false, 8, 2048, 4096, 8, 1, 8, false, true},
    {Format::kQ5_K, false, true, 8, 12288, 2048, 2, 1, 2, false, true},
    {Format::kQ5_K, false, true, 8, 8192, 2048, 8, 1, 4, true, false},
    {Format::kQ5_K, false, false, 8, 12288, 2048, 4, 1, 2, false, false},
    {Format::kQ5_K, false, false, 8, 8192, 2048, 8, 1, 2, false, false},
    {Format::kQ5_K, false, false, 8, 2048, 4096, 8, 1, 8, false, true},
    {Format::kQ8_0, true, true, 8, 8192, 256, 2, 1, 2, true, false},
    {Format::kQ8_0, true, false, 8, 8192, 256, 8, 1, 1, false, false},
    {Format::kQ8_0, false, false, 8, 8192, 256, 8, 1, 1, false, true},
    // ---- end: mma16 ----
};
template <Format F>
constexpr int stages_of(int K) { return K / 32 / PartOf<F>::type::kUnits; }
// At most 64 registers per thread, for any card; meant for cards with few SMs. Q5_K and Q4_K: every shape. The other formats: only up to 2048 columns (Q8_0: 1024), and Q6_K never;
// launch_as() refuses the rest. For Q8_0 and Q6_K dense_m_sm120.cuh has small builds, for IQ4_XS iqm_sm120.cuh. With 2048 columns the burst build with one stage per warp is the
// faster one, except for x in Q8_1 with M = 4 (measured with 12288x2048 on the RTX 5070).
inline Config small_config(const Card& card, Format f, int M, int N, int K, bool q16 = true) {
    Config c;
    c.small = true;
    const bool by_q5k = f == Format::kQ5_K || f == Format::kQ4_K;
    const int stages = K / 32 / (f == Format::kQ8_0 ? 4 : 8);
    if (by_q5k && (stages != 8 || (M == 4 && !q16))) {  // always with q5k's small build: this kernel has no other way to it
        const q5k::Config q = q5k::small_config(card, M, N, K, q16, f == Format::kQ5_K ? q5k::Format::kQ5_K : q5k::Format::kQ4_K);
        c.warps = q.warps;
        c.groups = q.groups;
        c.split = q.split;
        c.exact_shape = q.exact_shape;
        return c;
    }
    c.burst = true;
    c.warps = 8;
    c.split = stages < 8 ? stages : 8;
    c.exact_shape = card.sm_count == 48 && N == 12288 && K == 2048 && (by_q5k || (f == Format::kIQ4_XS && M == 8));
    return c;
}
inline Config default_config(const Card& card, Format f, int M, int N, int K, bool q16 = true) {
    if (card.sm_count > 0 && card.sm_count < 60 && (f == Format::kQ5_K || f == Format::kQ4_K)) {
        const q5k::Format qf = f == Format::kQ5_K ? q5k::Format::kQ5_K : q5k::Format::kQ4_K;
        const q5k::Small* few = q5k::detail::small_entry(qf, q16, M, N, K);
        if (few && few->wins && few->format == qf && few->q16 == q16 && few->M == M && few->N == N && few->K == K) return small_config(card, f, M, N, K, q16);
    }
    const int sms = card.sm_count > 0 ? card.sm_count : 1, stages = K / 32 / (f == Format::kQ8_0 ? 4 : 8);
    const bool big = sms >= 100;
    const Measured* best = nullptr;
    double off = 0.0;
    for (int pass = 0; pass < 2 && !best; ++pass) {
        for (const Measured& m : kMeasured) {
            if (m.big != big || (pass == 0 && (m.format != f || m.q16 != q16 || m.M != M))) continue;
            const double a = static_cast<double>(m.N) * m.K, b = static_cast<double>(N) * K, d = (a > b ? a / b : b / a) + (m.K == K ? 0.0 : 0.25);
            if (!best || d < off) { best = &m; off = d; }
        }
    }
    Config c;
    if (!best) return c;
    c.warps = best->warps;
    c.groups = best->groups;
    c.split = best->split <= stages ? best->split : 1;
    c.burst = best->burst && c.split > 1 && c.groups == 1 && stages % c.split == 0 && stages / c.split <= 2;
    c.loads_first = best->loads_first;
    c.exact_shape = best->format == f && best->q16 == q16 && best->M == M && best->N == N && best->K == K && (sms == 170 || sms == 48);
    return c;
}

}  // namespace strata::cuda::sm120_v3::mma16
