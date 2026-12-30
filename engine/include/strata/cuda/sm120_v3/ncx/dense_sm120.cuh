#pragma once
// dense_sm120.cuh — matrix-vector products for the dense matrices of a model on NVIDIA Blackwell (sm_120 / sm_120a), M = 1, 4, 8.
//
//   weights   activations
//   BF16      FP32               GroupedGemv<ActF32>
//   F32       FP32               GroupedGemv<ActF32>      router tables
//   Q8_0      FP32, Q8_1, Q16    GroupedGemv<ActF32>, GroupedGemv<ActQ81>, GroupedGemv<ActQ16>
//   Q6_K      Q8_1, Q16
//   IQ4_XS    Q8_1, Q16
//
// Usage
//   Card card;  query_card(&card);
//   Config cfg = default_config<ActF32>(card, Fmt::BF16, M, N, K);                  // once per matrix shape
//   set_levels(cfg, levels);                                                        // IQ4_XS only: the 16 int8 levels of the format
//   GroupedGemv<ActF32> g{};
//   g.experts.count = 1;  g.dense = weights;  g.x = {x};  g.y = y;  g.M = M;  g.N = N;  g.K = K;  g.shared_x = true;
//   launch(g, cfg, stream, /*pdl*/ true);                                           // picks the kernel that cfg describes
// launch() compiles the kernels of every format that Act allows. launch_as<Fmt::BF16>() compiles those of one format only.
// Several matrices in one launch (routed experts, grouped output projections): leave `dense` null and fill `experts`, see GroupedGemv.
//
// Requirements: K a multiple of 256; one matrix is smaller than 4 GiB, and so is x; weights, x and meta 16-byte aligned; the weight
// allocation extends to a multiple of 16 bytes, because blocks are fetched with aligned 16-byte loads. Layouts: BF16 and F32 row-major;
// Q8_0 34 bytes per 32 weights; Q6_K 210 bytes and IQ4_XS 136 bytes per 256 weights, fields in the order of the GGUF types 8, 14 and 23.
//
// How the work is cut: `lane_rows` groups of lanes times `fat_rows` rows make a tile. `split` warps share a tile and each takes every
// split-th step of K. A CTA works on warps / split tiles.
//
// What limits these kernels besides the DRAM: the L1 looks up one 128-byte line per clock and SM, and it merges only neighbouring lanes
// that hit the same line. A load of x therefore costs as many clocks as the lanes next to each other span lines. fat_rows divides that cost,
// lane_rows does not. Q8_0 with FP32 activations moves its weights between lanes so that eight neighbours share a line.

#include "sm120_common.cuh"

#include <type_traits>

namespace strata::cuda::sm120_v3::dense {

enum class Fmt : unsigned char { BF16, F32, Q8_0, Q6_K, IQ4_XS };

// Where this kernel stands among the readers of its x in a PDL chain (sm120_common.cuh explains the orders).
//   kFirstReader  the default, right in every chain: wait, fence, trigger, read x.
//   kLaterReader  a kFirstReader is in front, with nothing but kLaterReader kernels in between: fence, trigger, read x, wait before the first store.
//   kSolo         opt-in: trigger first, then wait, read x. ONLY if every kernel behind this one waits before it reads anything that a kernel in
//                 front of this one wrote. With a kLaterReader behind it, that kernel starts before x is complete and reads stale data; this
//                 does not show on every card and in every kernel, so a passed test does not prove that a chain is safe.
enum class Order : unsigned char { kSolo, kFirstReader, kLaterReader };

struct Config {
    Fmt fmt = Fmt::BF16;
    Order order = Order::kFirstReader;  // default_config() keeps it. kSolo is an opt-in with a condition, see above
    bool late_trigger = false;  // trigger after the last store instead of at the start; as safe as kFirstReader in every order
                                // Without the PDL attribute launch() ignores order and late_trigger and lets the kernel trigger first
    int warps = 8;              // per CTA, 1 to 16
    int split = 1;              // 1, 2, 4, 8 or 16 warps per tile
    int fat_rows = 1;           // 1, 2 or 4 rows whose weights one lane holds at the same time
    int lane_rows = 1;          // 1, 2 or 4 groups of lanes
    int ahead = 1;              // 1 or 2 steps of weights in flight per warp
    bool plain = false;         // the plain loop of Task 06: BF16 and Q8_0 only, no sum, lane_rows = 1
    int batch_rows = 0;         // 0: all M batch rows in one launch. 1 or 4: one launch after the other, each with this many rows. It reads the
                                // weights once per launch and is only meant for a limit on registers that no kernel for M rows keeps
    int max_ctas = 0;           // plain only: at most this many CTAs per matrix, which then take several tiles in turn; 0 = no limit
    std::uint32_t levels[4] = {0, 0, 0, 0};
};

inline void set_levels(Config& c, const std::int8_t* levels16) {
    for (int i = 0; i < 4; ++i) c.levels[i] = 0;
    for (int i = 0; i < 16; ++i) c.levels[i / 4] |= static_cast<std::uint32_t>(static_cast<std::uint8_t>(levels16[i])) << (8 * (i % 4));
}

inline std::size_t row_bytes(Fmt f, int K) {
    const std::size_t k = static_cast<std::size_t>(K);
    return f == Fmt::BF16 ? 2 * k : f == Fmt::F32 ? 4 * k : f == Fmt::Q8_0 ? k / 32 * 34 : f == Fmt::Q6_K ? k / 256 * 210 : k / 256 * 136;
}

struct Args {
    const std::uint8_t* dense;
    const std::uint8_t* const* ptr;
    const std::int32_t* ids;
    const void* x;
    const Q81Meta* meta;
    const float* gate;
    float* y;
    std::uint32_t row_bytes;
    int N, K, count, units, tiles;  // tiles of one matrix
    int ctas;                       // CTAs of one matrix
    int batch, m0;                  // batch rows of the whole operation, and the first one of this launch
    std::uint32_t levels[4];
    std::uint8_t split_log2, lanes_log2;
    Order order;
    bool late, shared_x, sum;
};

// ============================================================================
// Weights: what one lane loads per step and row ("unit")
// ============================================================================
__device__ __forceinline__ uint4 pick16(uint4 a, uint4 b, std::uint32_t mis) {  // bytes mis .. mis + 15 of a, b; mis even, 0 to 14
    const bool by8 = (mis & 8u) != 0, by4 = (mis & 4u) != 0;
    const std::uint32_t t0 = by8 ? a.z : a.x, t1 = by8 ? a.w : a.y, t2 = by8 ? b.x : a.z, t3 = by8 ? b.y : a.w, t4 = by8 ? b.z : b.x, t5 = by8 ? b.w : b.y;
    const std::uint32_t s0 = by4 ? t1 : t0, s1 = by4 ? t2 : t1, s2 = by4 ? t3 : t2, s3 = by4 ? t4 : t3, s4 = by4 ? t5 : t4;
    const std::uint32_t sh = (mis & 2u) << 3;
    return make_uint4(__funnelshift_r(s0, s1, sh), __funnelshift_r(s1, s2, sh), __funnelshift_r(s2, s3, sh), __funnelshift_r(s3, s4, sh));
}
// Hides a value from the optimiser. nvcc would otherwise move the constant part of every address out of the loop and keep one register or
// two for each of them, which is more than the data take. ptxas removes the move.
__device__ __forceinline__ std::uint32_t opaque(std::uint32_t v) {
    std::uint32_t r;
    asm("mov.b32 %0, %1;" : "=r"(r) : "r"(v));
    return r;
}
__device__ __forceinline__ float half_bits(std::uint32_t low16) { return __half2float(__ushort_as_half(static_cast<unsigned short>(low16))); }

struct Bf16Weights {
    static constexpr int kUnit = 8;
    struct W { uint4 v; };
    __device__ __forceinline__ static void load(W& w, const std::uint8_t* base, std::uint32_t row, std::uint32_t u) { w.v = load_stream16(base + (row + 16u * u)); }
    __device__ __forceinline__ static void exchange(W& w, bool high) {  // see FloatPolicy
        const std::uint32_t a = __shfl_xor_sync(0xFFFFFFFFu, high ? w.v.x : w.v.z, 4), b = __shfl_xor_sync(0xFFFFFFFFu, high ? w.v.y : w.v.w, 4);
        w.v = make_uint4(high ? a : w.v.x, high ? b : w.v.y, high ? w.v.z : a, high ? w.v.w : b);
    }
    __device__ __forceinline__ static void half(const W& w, int h, float* f) {  // weights 4h .. 4h + 3
        const std::uint32_t p = h ? w.v.z : w.v.x, q = h ? w.v.w : w.v.y;
        f[0] = __uint_as_float(p << 16);
        f[1] = __uint_as_float(p & 0xFFFF0000u);
        f[2] = __uint_as_float(q << 16);
        f[3] = __uint_as_float(q & 0xFFFF0000u);
    }
};

struct F32Weights {
    static constexpr int kUnit = 8;
    struct W { uint4 v[2]; };
    __device__ __forceinline__ static void load(W& w, const std::uint8_t* base, std::uint32_t row, std::uint32_t u) {
        const std::uint8_t* p = base + (row + 32u * u);
        w.v[0] = load_stream16(p);
        w.v[1] = load_stream16(p + 16);
    }
    __device__ __forceinline__ static void exchange(W& w, bool high) {
        const uint4 give = high ? w.v[0] : w.v[1];
        const uint4 got = make_uint4(__shfl_xor_sync(0xFFFFFFFFu, give.x, 4), __shfl_xor_sync(0xFFFFFFFFu, give.y, 4), __shfl_xor_sync(0xFFFFFFFFu, give.z, 4),
                                     __shfl_xor_sync(0xFFFFFFFFu, give.w, 4));
        if (high) w.v[0] = got;
        else w.v[1] = got;
    }
    __device__ __forceinline__ static void half(const W& w, int h, float* f) {
        f[0] = __uint_as_float(w.v[h].x);
        f[1] = __uint_as_float(w.v[h].y);
        f[2] = __uint_as_float(w.v[h].z);
        f[3] = __uint_as_float(w.v[h].w);
    }
};

// The integer formats decode 32 weights into two halves of 16 int8 each. kStride is the distance of the second half's activations from
// the first half's. kOneScale: both halves share s[0].
struct IntUnit {
    uint4 q[2];
    float s[2];
};

// 34-byte blocks: the block of lane u starts 2 * (u % 8) bytes behind a multiple of 16.
struct Q80Weights {
    static constexpr int kUnit = 32, kStride = 16, kLeanRows = 2;
    static constexpr bool kOneScale = true;
    struct W { uint4 v[3]; };
    __device__ __forceinline__ static std::uint32_t first(std::uint32_t u) { return 32u * u; }
    __device__ __forceinline__ static void load(W& w, const std::uint8_t* base, std::uint32_t row, std::uint32_t u) {
        const std::uint8_t* p = base + (row + 34u * (u & ~7u) + 32u * (u & 7u));
        w.v[0] = load_stream16(p);
        w.v[1] = load_stream16(p + 16);
        w.v[2] = load_stream16(p + 32);
    }
    __device__ __forceinline__ static void decode(IntUnit& o, const W& w, std::uint32_t u, std::uint32_t, const std::uint32_t*) {
        const std::uint32_t mis = 2u * (u & 7u);  // of the scale; the weights start 2 bytes later
        const std::uint32_t a = (mis & 8u) ? w.v[0].z : w.v[0].x, b = (mis & 8u) ? w.v[0].w : w.v[0].y, c = (mis & 4u) ? b : a;
        o.s[0] = half_bits((mis & 2u) ? c >> 16 : c);
        const std::uint32_t at = mis + 2u;  // 2 to 16
        const bool whole = at == 16u;
        const uint4 lo = pick16(w.v[0], w.v[1], at & 15u), hi = pick16(w.v[1], w.v[2], at & 15u);
        o.q[0].x = whole ? w.v[1].x : lo.x;
        o.q[0].y = whole ? w.v[1].y : lo.y;
        o.q[0].z = whole ? w.v[1].z : lo.z;
        o.q[0].w = whole ? w.v[1].w : lo.w;
        o.q[1].x = whole ? w.v[2].x : hi.x;
        o.q[1].y = whole ? w.v[2].y : hi.y;
        o.q[1].z = whole ? w.v[2].z : hi.z;
        o.q[1].w = whole ? w.v[2].w : hi.w;
    }
};

// 210 bytes per 256 weights. Lane u % 8 takes 16 bytes of low nibbles, which hold weights j .. j + 15 and j + 64 .. j + 79 of the block,
// and the 16 bytes of high bit pairs for the same positions. A byte 4 * (n - 32) is n's six bits moved up by two with the top bit flipped.
struct Q6KWeights {
    static constexpr int kUnit = 32, kStride = 64, kLeanRows = 1;
    static constexpr bool kOneScale = false;
    struct W { uint4 lo[2], hi[2]; std::uint32_t sc0, sc1, d; };
    __device__ __forceinline__ static std::uint32_t first(std::uint32_t u) {
        const std::uint32_t l = u & 7u;
        return 256u * (u >> 3) + 128u * (l >> 2) + 32u * ((l >> 1) & 1u) + 16u * (l & 1u);
    }
    __device__ __forceinline__ static void load(W& w, const std::uint8_t* base, std::uint32_t row, std::uint32_t u) {
        const std::uint32_t l = u & 7u, at = first(l), block = row + 210u * (u >> 3);  // at: first weight inside the block
        const std::uint8_t* b = base + block;
        const std::uint8_t* lo = base + ((block & ~15u) + 64u * (l >> 2) + 16u * (l & 3u));
        const std::uint8_t* hi = base + ((block & ~15u) + 128u + 32u * (l >> 2) + 16u * (l & 1u));
        w.lo[0] = load_stream16(lo);
        w.lo[1] = load_stream16(lo + 16);
        w.hi[0] = load_stream16(hi);
        w.hi[1] = load_stream16(hi + 16);
        w.sc0 = __ldcs(b + 192 + (at >> 4));
        w.sc1 = __ldcs(b + 196 + (at >> 4));
        w.d = __ldcs(reinterpret_cast<const unsigned short*>(b + 208));
    }
    __device__ __forceinline__ static std::uint32_t six(std::uint32_t nibbles_up2, std::uint32_t pairs_up6) {
        const std::uint32_t v = (pairs_up6 & 0xC0C0C0C0u) | (nibbles_up2 & ~0xC0C0C0C0u);
        return (v & 0xFCFCFCFCu) ^ 0x80808080u;
    }
    __device__ __forceinline__ static void decode(IntUnit& o, const W& w, std::uint32_t u, std::uint32_t row, const std::uint32_t*) {
        const std::uint32_t mis = (row + 210u * (u >> 3)) & 15u;  // the matrix starts at a multiple of 16
        const uint4 lo = pick16(w.lo[0], w.lo[1], mis), hi = pick16(w.hi[0], w.hi[1], mis);
        const std::uint32_t part = (u >> 1) & 1u, up0 = 6u - 2u * part, up1 = 2u - 2u * part;
        o.q[0] = make_uint4(six(lo.x << 2, hi.x << up0), six(lo.y << 2, hi.y << up0), six(lo.z << 2, hi.z << up0), six(lo.w << 2, hi.w << up0));
        o.q[1] = make_uint4(six(lo.x >> 2, hi.x << up1), six(lo.y >> 2, hi.y << up1), six(lo.z >> 2, hi.z << up1), six(lo.w >> 2, hi.w << up1));
        const float d = 0.25f * half_bits(w.d);
        o.s[0] = d * static_cast<float>(static_cast<int>(static_cast<signed char>(w.sc0)));
        o.s[1] = d * static_cast<float>(static_cast<int>(static_cast<signed char>(w.sc1)));
    }
};

// 136 bytes per 256 weights: 8 bytes of scales, then 16 bytes of nibbles per lane. PRMT looks up four levels at a time.
struct Iq4Weights {
    static constexpr int kUnit = 32, kStride = 16, kLeanRows = 2;
    static constexpr bool kOneScale = true;
    struct W { uint2 a, b, head; };
    __device__ __forceinline__ static std::uint32_t first(std::uint32_t u) { return 32u * u; }
    __device__ __forceinline__ static void load(W& w, const std::uint8_t* base, std::uint32_t row, std::uint32_t u) {
        const std::uint32_t block = row + 136u * (u >> 3);
        const std::uint8_t* p = base + (block + 16u * (u & 7u));
        w.a = __ldcs(reinterpret_cast<const uint2*>(p + 8));
        w.b = __ldcs(reinterpret_cast<const uint2*>(p + 16));
        w.head = __ldcs(reinterpret_cast<const uint2*>(base + block));
    }
    __device__ __forceinline__ static void word(std::uint32_t n, const std::uint32_t* t, std::uint32_t& low, std::uint32_t& high) {
        const std::uint32_t idx = n & 0x77777777u, top = (n >> 3) & 0x11111111u;  // PRMT takes one nibble per result byte
        const std::uint32_t m0 = __byte_perm(0xFF00u, 0u, top), m1 = __byte_perm(0xFF00u, 0u, top >> 16);
        const std::uint32_t a = (__byte_perm(t[0], t[1], idx) & ~m0) | (__byte_perm(t[2], t[3], idx) & m0);
        const std::uint32_t b = (__byte_perm(t[0], t[1], idx >> 16) & ~m1) | (__byte_perm(t[2], t[3], idx >> 16) & m1);
        low = __byte_perm(a, b, 0x6420);   // low nibbles: weights j .. j + 3
        high = __byte_perm(a, b, 0x7531);  // high nibbles: weights j + 16 .. j + 19
    }
    __device__ __forceinline__ static void decode(IntUnit& o, const W& w, std::uint32_t u, std::uint32_t, const std::uint32_t* levels) {
        word(w.a.x, levels, o.q[0].x, o.q[1].x);
        word(w.a.y, levels, o.q[0].y, o.q[1].y);
        word(w.b.x, levels, o.q[0].z, o.q[1].z);
        word(w.b.y, levels, o.q[0].w, o.q[1].w);
        const std::uint32_t l = u & 7u;
        const int ls = static_cast<int>(((w.head.y >> (4u * l)) & 15u) | ((w.head.x >> (16u + 2u * l)) & 3u) << 4) - 32;
        o.s[0] = half_bits(w.head.x) * static_cast<float>(ls);
    }
};

// ============================================================================
// Weights times activations: adds one unit of FR rows to acc[row * M + m]
// ============================================================================
// pos: byte offset of this unit's activations in batch row 0, hidden by opaque(). imm: a constant on top, which ends up in the load.
template <class T>
__device__ __forceinline__ const T* at_offset(const void* base, std::uint32_t pos, int imm) {
    return reinterpret_cast<const T*>(static_cast<const std::uint8_t*>(base) + static_cast<std::size_t>(pos) + imm);
}
template <int M, int FR>
__device__ __forceinline__ void fma4(float* acc, const float (&f)[FR][4], const Args& a, std::uint32_t pos, int imm) {
#pragma unroll
    for (int m = 0; m < M; ++m) {
        const float4 v = *at_offset<float4>(a.x, pos + 4u * static_cast<std::uint32_t>(m) * static_cast<std::uint32_t>(a.K), imm);
#pragma unroll
        for (int r = 0; r < FR; ++r) {
            float s = acc[r * M + m];
            s = fmaf(f[r][0], v.x, s);
            s = fmaf(f[r][1], v.y, s);
            s = fmaf(f[r][2], v.z, s);
            acc[r * M + m] = fmaf(f[r][3], v.w, s);
        }
    }
}

// Low-register instances take the batch rows in passes of C < M. ptxas issues the loads of x of all unrolled rows at once, 4 registers each, and
// only the edge of a real loop stops it. After each pass the sums rotate by C, so that every pass works on acc[0 .. C). A warp barrier would
// be no way to do this: in a policy without kAllLanes the lanes behind the end of the row never reach it, and the kernel hangs.
template <int M, int C>
__device__ __forceinline__ void rotate(float* acc) {
    if constexpr (C < M) {
        float t[M];
#pragma unroll
        for (int i = 0; i < M; ++i) t[i] = acc[(i + C) % M];
#pragma unroll
        for (int i = 0; i < M; ++i) acc[i] = t[i];
    }
}

// A lane holds eight weights in two halves, so a load of x reaches over eight 128-byte lines. With eight batch rows the lanes c and c + 4 of
// a group of eight first exchange halves (at M = 4 the exchange costs more than it saves): then the eight lanes read one line, and the load reaches over four. K is a multiple of 256, so
// every lane of a step has weights.
template <class Weights>
struct FloatPolicy {
    using W = typename Weights::W;
    static constexpr bool kInteger = false, kAllLanes = true;
    __device__ __forceinline__ static void load(W& w, const std::uint8_t* base, std::uint32_t row, std::uint32_t u) { Weights::load(w, base, row, u); }
    template <int M, int FR, bool LEAN>
    __device__ __forceinline__ static void mac(float* acc, const W* w, const std::uint32_t*, const Args& a, std::uint32_t x0, std::uint32_t u) {
        constexpr bool kExchange = M == 8;
        const bool high = (u & 4u) != 0;
        W v[FR];
#pragma unroll
        for (int r = 0; r < FR; ++r) {
            v[r] = w[r];
            if (kExchange) Weights::exchange(v[r], high);
        }
        const std::uint32_t pos = opaque(4u * x0 + (kExchange ? 32u * (u & ~4u) + (high ? 16u : 0u) : 32u * u));
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            float f[FR][4];
#pragma unroll
            for (int r = 0; r < FR; ++r) Weights::half(v[r], h, f[r]);
            fma4<M, FR>(acc, f, a, pos, (kExchange ? 128 : 16) * h);
        }
    }
};

// Exchanges words between the eight lanes of a group: before, lane c holds the words 0 .. 7 of block c; afterwards it holds word c of the
// blocks 0 .. 7.
__device__ __forceinline__ void transpose8(std::uint32_t* v, std::uint32_t c) {
#pragma unroll
    for (int bit = 1; bit < 8; bit <<= 1) {
        const bool high = (c & static_cast<std::uint32_t>(bit)) != 0;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            if (i & bit) continue;
            const int j = i | bit;
            const std::uint32_t got = __shfl_xor_sync(0xFFFFFFFFu, high ? v[i] : v[j], bit);
            v[i] = high ? got : v[i];
            v[j] = high ? v[j] : got;
        }
    }
}

// Q8_0 weights, FP32 activations. A lane that worked on its own block would read x 128 bytes away from its neighbour, 32 lines per load.
// After transpose8() eight neighbours read one line.
// A byte b in bits 8 to 15 of 0x47000000 is the float 32768 + b, so with b = q ^ 0x80 the weight q is that float minus 32768 + 128. The
// scale has 11 significant bits, so both products of the FMA below are exact: one PRMT and one FMA give the exact scaled weight, without
// an integer to float conversion.
struct Q80F32Policy {
    using Weights = Q80Weights;
    using W = Weights::W;
    static constexpr bool kInteger = true, kAllLanes = true;  // lanes behind the end of the row take part in the exchange, with weight 0
    __device__ __forceinline__ static void load(W& w, const std::uint8_t* base, std::uint32_t row, std::uint32_t u) { Weights::load(w, base, row, u); }
    template <int M, int FR, bool LEAN>
    __device__ __forceinline__ static void mac(float* acc, const W* w, const std::uint32_t*, const Args& a, std::uint32_t x0, std::uint32_t u) {
        constexpr float kOffset = 32896.0f;
        const bool valid = u < static_cast<std::uint32_t>(a.units);  // the same for all eight lanes, because K is a multiple of 256
        std::uint32_t q[FR][8];
        float s[FR];
#pragma unroll
        for (int r = 0; r < FR; ++r) {
            IntUnit d;
            Weights::decode(d, w[r], u, 0u, nullptr);
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                q[r][4 * h] = d.q[h].x ^ 0x80808080u;
                q[r][4 * h + 1] = d.q[h].y ^ 0x80808080u;
                q[r][4 * h + 2] = d.q[h].z ^ 0x80808080u;
                q[r][4 * h + 3] = d.q[h].w ^ 0x80808080u;
            }
            s[r] = valid ? d.s[0] : 0.0f;
            transpose8(q[r], u & 7u);
        }
        const std::uint32_t pos = opaque(4u * (x0 + (valid ? 32u * (u & ~7u) : 0u) + 4u * (u & 7u)));
#pragma unroll
        for (int i = 0; i < 8; ++i) {  // block i of the group
            float f[FR][4];
#pragma unroll
            for (int r = 0; r < FR; ++r) {
                const float si = __shfl_sync(0xFFFFFFFFu, s[r], i, 8), back = -kOffset * si;
                f[r][0] = fmaf(__uint_as_float(__byte_perm(q[r][i], 0x47000000u, 0x7504)), si, back);
                f[r][1] = fmaf(__uint_as_float(__byte_perm(q[r][i], 0x47000000u, 0x7514)), si, back);
                f[r][2] = fmaf(__uint_as_float(__byte_perm(q[r][i], 0x47000000u, 0x7524)), si, back);
                f[r][3] = fmaf(__uint_as_float(__byte_perm(q[r][i], 0x47000000u, 0x7534)), si, back);
            }
            fma4<M, FR>(acc, f, a, pos, 128 * i);
        }
    }
};

template <class Act> struct Dot16;  // 16 activations and their product with 16 int8 weights
template <> struct Dot16<ActQ81> {
    static constexpr int kBytes = 1;  // per activation
    uint4 v;
    __device__ __forceinline__ Dot16(const void* x, std::uint32_t pos, int imm) : v(*at_offset<uint4>(x, pos, imm)) {}
    __device__ __forceinline__ int dot(const uint4& q, int s) const {
        s = dp4a_ss(q.x, v.x, s);
        s = dp4a_ss(q.y, v.y, s);
        s = dp4a_ss(q.z, v.z, s);
        return dp4a_ss(q.w, v.w, s);
    }
};
template <> struct Dot16<ActQ16> {
    static constexpr int kBytes = 2;
    uint4 v0, v1;
    __device__ __forceinline__ Dot16(const void* x, std::uint32_t pos, int imm) : v0(*at_offset<uint4>(x, pos, imm)), v1(*at_offset<uint4>(x, pos, imm + 16)) {}
    __device__ __forceinline__ int dot(const uint4& q, int s) const {
        s = dp2a_hi_ss(v0.y, q.x, dp2a_lo_ss(v0.x, q.x, s));
        s = dp2a_hi_ss(v0.w, q.y, dp2a_lo_ss(v0.z, q.y, s));
        s = dp2a_hi_ss(v1.y, q.z, dp2a_lo_ss(v1.x, q.z, s));
        return dp2a_hi_ss(v1.w, q.w, dp2a_lo_ss(v1.z, q.w, s));
    }
};

template <class Weights, class Act>
struct IntPolicy {
    using W = typename Weights::W;
    static constexpr bool kInteger = true, kAllLanes = false;
    __device__ __forceinline__ static void load(W& w, const std::uint8_t* base, std::uint32_t row, std::uint32_t u) { Weights::load(w, base, row, u); }
    template <int M, int FR, bool LEAN>
    __device__ __forceinline__ static void mac(float* acc, const W* w, const std::uint32_t* row, const Args& a, std::uint32_t x0, std::uint32_t u) {
        IntUnit d[FR];
#pragma unroll
        for (int r = 0; r < FR; ++r) Weights::decode(d[r], w[r], u, row[r], a.levels);
        constexpr int kB = Dot16<Act>::kBytes;
        const std::uint32_t at = x0 + Weights::first(u);
        constexpr int C = LEAN && M > 2 ? Weights::kLeanRows : M;
        std::uint32_t pos = opaque(static_cast<std::uint32_t>(kB) * at), meta_pos = opaque((at >> 5) * 8u);
#pragma unroll 1
        for (int pass = 0; pass < M / C; ++pass) {
#pragma unroll
            for (int m = 0; m < C; ++m) {
                const std::uint32_t skip = static_cast<std::uint32_t>(m) * static_cast<std::uint32_t>(a.K), x_pos = pos + kB * skip, m_pos = meta_pos + (skip >> 5) * 8u;
                const Dot16<Act> v0(a.x, x_pos, 0), v1(a.x, x_pos, kB * Weights::kStride);
                const float s0 = *at_offset<float>(a.meta, m_pos, 0);  // Q81Meta: the scale comes first
                if constexpr (Weights::kOneScale) {
#pragma unroll
                    for (int r = 0; r < FR; ++r)
                        acc[r * M + m] = fmaf(d[r].s[0] * s0, static_cast<float>(v1.dot(d[r].q[1], v0.dot(d[r].q[0], 0))), acc[r * M + m]);
                } else {
                    const float s1 = *at_offset<float>(a.meta, m_pos, Weights::kStride / 32 * 8);
#pragma unroll
                    for (int r = 0; r < FR; ++r) {
                        const float t = fmaf(d[r].s[0] * s0, static_cast<float>(v0.dot(d[r].q[0], 0)), acc[r * M + m]);
                        acc[r * M + m] = fmaf(d[r].s[1] * s1, static_cast<float>(v1.dot(d[r].q[1], 0)), t);
                    }
                }
            }
            rotate<M, C>(acc);
            const std::uint32_t skip = static_cast<std::uint32_t>(C) * static_cast<std::uint32_t>(a.K);
            pos += kB * skip;
            meta_pos += (skip >> 5) * 8u;
        }
    }
};

template <Fmt F> struct WeightsOf;
template <> struct WeightsOf<Fmt::BF16> { using type = Bf16Weights; };
template <> struct WeightsOf<Fmt::F32> { using type = F32Weights; };
template <> struct WeightsOf<Fmt::Q8_0> { using type = Q80Weights; };
template <> struct WeightsOf<Fmt::Q6_K> { using type = Q6KWeights; };
template <> struct WeightsOf<Fmt::IQ4_XS> { using type = Iq4Weights; };
constexpr bool is_float(Fmt f) { return f == Fmt::BF16 || f == Fmt::F32; }
template <Fmt F, class Act>
using PolicyOf = std::conditional_t<!std::is_same<Act, ActF32>::value, IntPolicy<typename WeightsOf<F>::type, Act>,
                                    std::conditional_t<is_float(F), FloatPolicy<typename WeightsOf<F>::type>, Q80F32Policy>>;

// ============================================================================
// The kernel
// ============================================================================
// Sums N values over groups of 2 * OFFSET lanes by recursive halving. Afterwards v[0 .. max(1, N / lanes)) are totals number `base` and
// following, on one `owner` lane each; result_place() says which.
template <int N, int OFFSET>
__device__ __forceinline__ void reduce_scatter(float* v, int lane) {
    if constexpr (OFFSET > 0) {
        if constexpr (N > 1) {
            constexpr int H = N / 2;
            const bool upper = (lane & OFFSET) != 0;
#pragma unroll
            for (int i = 0; i < H; ++i) {
                const float keep = upper ? v[i + H] : v[i], give = upper ? v[i] : v[i + H];
                v[i] = keep + __shfl_xor_sync(0xFFFFFFFFu, give, OFFSET);
            }
            reduce_scatter<H, OFFSET / 2>(v, lane);
        } else {
            v[0] += __shfl_xor_sync(0xFFFFFFFFu, v[0], OFFSET);
            reduce_scatter<1, OFFSET / 2>(v, lane);
        }
    }
}
__device__ __forceinline__ void result_place(int values, int lanes, int lane, int& base, bool& owner) {
    base = 0;
    owner = true;
    for (int o = lanes >> 1; o > 0; o >>= 1) {
        const bool upper = (lane & o) != 0;
        if (values > 1) {
            values >>= 1;
            if (upper) base += values;
        } else if (upper) {
            owner = false;
        }
    }
}

// Instances that exist. Eight batch rows times four matrix rows do not fit into the register file next to a block of an integer format.
template <class P, int M, int FR, int AHEAD>
constexpr bool built() {
    return FR * M <= 32 && !(P::kInteger && FR == 4 && (M == 8 || AHEAD == 2));
}

// No __maxnreg__: with it ptxas issues the loads of x earlier and spills at limits that it stays below on its own.
template <class P, int M, int FR, int AHEAD>
__global__ void gemv_kernel(Args a) {
    constexpr int NV = FR * M;                  // results per group of lanes
    constexpr int kKeep = NV > 8 ? NV / 8 : 1;  // most of them that one lane holds after the reduction
    static_assert(NV <= 32, "too many rows per lane");
    extern __shared__ float part[];             // [warp][group][value], only with split > 1

    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int lanes = 1 << a.lanes_log2, col = lane & (lanes - 1), group = lane >> a.lanes_log2, groups = 32 >> a.lanes_log2;
    const int split = 1 << a.split_log2, member = warp & (split - 1), team = warp >> a.split_log2;
    const int teams = (blockDim.x >> 5) >> a.split_log2;
    const int steps = (a.units + lanes - 1) >> a.lanes_log2, stride = split << a.lanes_log2;
    bool waited = false;
    if (a.order == Order::kSolo) {
        if (!a.late) pdl_trigger();
    } else if (warp == 0 && !a.late) {  // one trigger per CTA is enough. The fence comes before this warp has a load in flight
        if (a.order == Order::kFirstReader) {
            pdl_wait();
            waited = true;
        }
        __threadfence();
        pdl_trigger();
    }

    const int tile = blockIdx.x * teams + team, slot = blockIdx.y;  // the matrices are the rows of the grid; a sum has one row for all
    const bool has_work = tile < a.tiles;
    const int n0 = (tile * groups + group) * FR;

    float total[kKeep];
#pragma unroll
    for (int i = 0; i < kKeep; ++i) total[i] = 0.0f;
    bool store = has_work && a.sum;  // a sum over empty slots is 0; the rows of an empty slot are left alone

    const int last_slot = a.sum ? a.count : slot + 1;
    for (int e = slot; has_work && e < last_slot; ++e) {
        const std::uint8_t* w0 = a.dense;
        if (!w0) {
            if (!waited && a.order != Order::kLaterReader) {  // ids and pointers may be the previous kernel's output
                pdl_wait();
                waited = true;
            }
            const int id = a.ids[e];
            if (id < 0) continue;
            w0 = a.ptr[id];
        }
        store = true;
        std::uint32_t row[FR];  // byte offsets
#pragma unroll
        for (int r = 0; r < FR; ++r) row[r] = static_cast<std::uint32_t>(min(n0 + r, a.N - 1)) * a.row_bytes;

        float acc[NV];
#pragma unroll
        for (int i = 0; i < NV; ++i) acc[i] = 0.0f;

        // Step s of matrix e belongs to warp (e * steps + s) % split of the team, so that the warps get equal shares.
        const std::uint32_t x0 = static_cast<std::uint32_t>((a.shared_x ? 0 : e * a.batch) + a.m0) * static_cast<std::uint32_t>(a.K);
        int s = ((member - (e - slot) * steps) & (split - 1)) << a.lanes_log2, u = s + col;
        typename P::W w[AHEAD][FR];
#pragma unroll
        for (int i = 0; i < AHEAD; ++i) {
            if (u + i * stride < a.units) {
#pragma unroll
                for (int r = 0; r < FR; ++r) P::load(w[i][r], w0, row[r], static_cast<std::uint32_t>(u + i * stride));
            }
        }
        if (!waited && a.order != Order::kLaterReader) {  // the chain does not write weights, but it writes x
            pdl_wait();
            waited = true;
        }
        while (s < a.units) {
#pragma unroll
            for (int i = 0; i < AHEAD; ++i) {
                if (s < a.units) {
                    if (P::kAllLanes || u < a.units) P::template mac<M, FR, FR == 1 && AHEAD == 1>(acc, w[i], row, a, x0, opaque(static_cast<std::uint32_t>(u)));
                    if (u + AHEAD * stride < a.units) {
                        const std::uint32_t next = opaque(static_cast<std::uint32_t>(u + AHEAD * stride));
#pragma unroll
                        for (int r = 0; r < FR; ++r) P::load(w[i][r], w0, row[r], next);
                    }
                    s += stride;
                    u += stride;
                }
            }
        }

        int base;  // from hidden values: if these were known before the loop, each would take a register all the way through it
        bool owner;
        result_place(NV, lanes, static_cast<int>(opaque(threadIdx.x)) & 31, base, owner);
        const int keep = max(1, NV >> opaque(a.lanes_log2));
        if (lanes == 32) reduce_scatter<NV, 16>(acc, lane);
        else if (lanes == 16) reduce_scatter<NV, 8>(acc, lane);
        else reduce_scatter<NV, 4>(acc, lane);
#pragma unroll
        for (int i = 0; i < kKeep; ++i) {
            if (i < keep) {
                const float g = a.sum && a.gate ? a.gate[e * a.batch + a.m0 + ((base + i) & (M - 1))] : 1.0f;
                total[i] = fmaf(g, acc[i], total[i]);
            }
        }
    }

    int base;
    bool owner;
    result_place(NV, lanes, static_cast<int>(opaque(threadIdx.x)) & 31, base, owner);
    const int keep = max(1, NV >> opaque(a.lanes_log2));
    if (split > 1) {
        float* mine = part + (warp * groups + group) * NV + base;
        if (owner) {
#pragma unroll
            for (int i = 0; i < kKeep; ++i)
                if (i < keep) mine[i] = total[i];
        }
        __syncthreads();
        if (member == 0 && owner) {
#pragma unroll
            for (int i = 0; i < kKeep; ++i) {
                if (i < keep) {
                    for (int k = 1; k < split; ++k) total[i] += mine[k * groups * NV + i];
                }
            }
        }
    }
    if (!waited) {  // kLaterReader: nothing may be stored before the earlier kernels are done
        pdl_wait();
        waited = true;
    }
    if (member == 0 && owner && store) {
        const int n = ((static_cast<int>(opaque(blockIdx.x)) * teams + team) * groups + group) * FR;  // n0 again
#pragma unroll
        for (int i = 0; i < kKeep; ++i) {
            const int r = (base + i) / M, m = (base + i) & (M - 1);
            if (i < keep && n + r < a.N) a.y[static_cast<std::size_t>(slot * a.batch + a.m0 + m) * a.N + n + r] = total[i];
        }
    }
    if (!waited) pdl_wait();
    if (a.late && warp == 0) {
        __threadfence();
        pdl_trigger();
    }
}

// ============================================================================
// The plain loop (Config::plain), taken over from this lab's Task 06
// ============================================================================
// One warp group per tile, blocks realigned while they are loaded, no exchange between lanes. It is faster than gemv_kernel on some shapes.
struct PlainX { const std::uint8_t* x; const Q81Meta* meta; int K; };

template <int M_, int FR_>
struct PlainBf16 {
    static constexpr int M = M_, FR = FR_;
    struct W { uint4 v[FR]; };
    __device__ __forceinline__ static void load(W& w, const std::uint8_t* const* row, int u) {
#pragma unroll
        for (int r = 0; r < FR; ++r) w.v[r] = __ldcs(reinterpret_cast<const uint4*>(row[r]) + u);
    }
    __device__ __forceinline__ static void mac(float* acc, const W& w, const PlainX& in, int u) {
        const float4* x = reinterpret_cast<const float4*>(in.x) + 2 * u;
        const int stride = in.K >> 2;
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            float f[FR][4];
#pragma unroll
            for (int r = 0; r < FR; ++r) {
                const std::uint32_t p = h ? w.v[r].z : w.v[r].x, q = h ? w.v[r].w : w.v[r].y;
                f[r][0] = __uint_as_float(p << 16);
                f[r][1] = __uint_as_float(p & 0xFFFF0000u);
                f[r][2] = __uint_as_float(q << 16);
                f[r][3] = __uint_as_float(q & 0xFFFF0000u);
            }
#pragma unroll
            for (int m = 0; m < M; ++m) {
                const float4 v = x[m * stride + h];
#pragma unroll
                for (int r = 0; r < FR; ++r) acc[r * M + m] = fmaf(f[r][3], v.w, fmaf(f[r][2], v.z, fmaf(f[r][1], v.y, fmaf(f[r][0], v.x, acc[r * M + m]))));
            }
        }
    }
};

struct PlainBlock { std::uint32_t q[8]; float d; };
__device__ __forceinline__ void load_block(PlainBlock& b, const std::uint8_t* p) {
    const std::uintptr_t a = reinterpret_cast<std::uintptr_t>(p);
    const uint4* s = reinterpret_cast<const uint4*>(a & ~static_cast<std::uintptr_t>(15));
    const std::uint32_t mis = static_cast<std::uint32_t>(a) & 15u;
    const uint4 l0 = __ldcs(s), l1 = __ldcs(s + 1), l2 = __ldcs(s + 2);
    std::uint32_t t[12] = {l0.x, l0.y, l0.z, l0.w, l1.x, l1.y, l1.z, l1.w, l2.x, l2.y, l2.z, l2.w};
    const bool by8 = (mis & 8u) != 0, by4 = (mis & 4u) != 0, by2 = (mis & 2u) != 0;
#pragma unroll
    for (int i = 0; i < 10; ++i) t[i] = by8 ? t[i + 2] : t[i];
#pragma unroll
    for (int i = 0; i < 9; ++i) t[i] = by4 ? t[i + 1] : t[i];
    b.d = half_bits(by2 ? t[0] >> 16 : t[0]);
    const std::uint32_t sh = by2 ? 32u : 16u;
#pragma unroll
    for (int i = 0; i < 8; ++i) b.q[i] = __funnelshift_rc(t[i], t[i + 1], sh);
}

template <int M_, int FR_>
struct PlainQ80F32 {
    static constexpr int M = M_, FR = FR_;
    struct W { PlainBlock b[FR]; };
    __device__ __forceinline__ static void load(W& w, const std::uint8_t* const* row, int u) {
#pragma unroll
        for (int r = 0; r < FR; ++r) load_block(w.b[r], row[r] + 34 * u);
    }
    __device__ __forceinline__ static void mac(float* acc, const W& w, const PlainX& in, int u) {
        const float4* x = reinterpret_cast<const float4*>(in.x) + 8 * u;
        const int stride = in.K >> 2;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            float f[FR][4];
#pragma unroll
            for (int r = 0; r < FR; ++r) {
#pragma unroll
                for (int j = 0; j < 4; ++j) f[r][j] = w.b[r].d * static_cast<float>(static_cast<signed char>(w.b[r].q[i] >> (8 * j)));
            }
#pragma unroll
            for (int m = 0; m < M; ++m) {
                const float4 v = x[m * stride + i];
#pragma unroll
                for (int r = 0; r < FR; ++r) acc[r * M + m] = fmaf(f[r][3], v.w, fmaf(f[r][2], v.z, fmaf(f[r][1], v.y, fmaf(f[r][0], v.x, acc[r * M + m]))));
            }
        }
    }
};

template <int M_, int FR_>
struct PlainQ80Q81 {
    static constexpr int M = M_, FR = FR_;
    struct W { PlainBlock b[FR]; };
    __device__ __forceinline__ static void load(W& w, const std::uint8_t* const* row, int u) {
#pragma unroll
        for (int r = 0; r < FR; ++r) load_block(w.b[r], row[r] + 34 * u);
    }
    __device__ __forceinline__ static void mac(float* acc, const W& w, const PlainX& in, int u) {
        const uint4* x = reinterpret_cast<const uint4*>(in.x) + 2 * u;
        const int stride = in.K >> 4, blocks = in.K >> 5;
#pragma unroll
        for (int m = 0; m < M; ++m) {
            const uint4 lo = x[m * stride], hi = x[m * stride + 1];
            const float s = in.meta[m * blocks + u].scale;
#pragma unroll
            for (int r = 0; r < FR; ++r) {
                const std::uint32_t* q = w.b[r].q;
                int v = dp4a_ss(q[0], lo.x, 0);
                v = dp4a_ss(q[1], lo.y, v);
                v = dp4a_ss(q[2], lo.z, v);
                v = dp4a_ss(q[3], lo.w, v);
                v = dp4a_ss(q[4], hi.x, v);
                v = dp4a_ss(q[5], hi.y, v);
                v = dp4a_ss(q[6], hi.z, v);
                v = dp4a_ss(q[7], hi.w, v);
                acc[r * M + m] = fmaf(w.b[r].d * s, static_cast<float>(v), acc[r * M + m]);
            }
        }
    }
};

template <class P, bool AHEAD>
__global__ void plain_kernel(Args a) {
    constexpr int M = P::M, FR = P::FR, NV = FR * M, kLanesPerValue = 32 / NV;
    static_assert(NV <= 32, "one lane per result in the reduction");
    __shared__ float part[16][NV];

    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, slot = blockIdx.y;
    const int split = 1 << a.split_log2, team = warp >> a.split_log2, member = warp & (split - 1);
    const int per_cta = (blockDim.x >> 5) >> a.split_log2;

    bool waited = false;
    if (a.order == Order::kSolo) {
        if (!a.late) pdl_trigger();
    } else if (warp == 0 && !a.late) {  // the fence comes before this warp has a load in flight, which would hold the trigger back
        if (a.order == Order::kFirstReader) {
            pdl_wait();
            waited = true;
        }
        __threadfence();
        pdl_trigger();
    }
    const std::uint8_t* w0 = a.dense;
    if (!w0) {
        if (!waited && a.order != Order::kLaterReader) {
            pdl_wait();
            waited = true;
        }
        const int id = a.ids[slot];
        if (id >= 0) w0 = a.ptr[id];
    }
    const std::size_t x0 = static_cast<std::size_t>((a.shared_x ? 0 : slot * a.batch) + a.m0) * a.K;
    const PlainX in{static_cast<const std::uint8_t*>(a.x) + x0 * (a.meta ? 1 : 4), a.meta ? a.meta + (x0 >> 5) : nullptr, a.K};

    for (int base = blockIdx.x * per_cta; w0 && base < a.tiles; base += a.ctas * per_cta) {
        const int tile = base + team, n0 = tile * FR;
        const bool has_work = tile < a.tiles;
        const int rows = has_work ? min(FR, a.N - n0) : 0;
        float* y = a.y + static_cast<std::size_t>(slot * a.batch + a.m0) * a.N + n0;
        float acc[NV];
#pragma unroll
        for (int i = 0; i < NV; ++i) acc[i] = 0.0f;
        if (has_work) {
            const std::uint8_t* row[FR];
            row[0] = w0 + static_cast<std::size_t>(n0) * a.row_bytes;
#pragma unroll
            for (int r = 1; r < FR; ++r) row[r] = r < rows ? row[r - 1] + a.row_bytes : row[r - 1];  // behind the last row: that row again
            int u = member * 32 + lane;
            const int step = 32 * split;
            typename P::W w{};
            if (u < a.units) P::load(w, row, u);
            if (!waited && a.order != Order::kLaterReader) {
                pdl_wait();
                waited = true;
            }
            for (int s = member * 32; s < a.units; s += step, u += step) {
                if constexpr (AHEAD) {
                    typename P::W next{};
                    if (u + step < a.units) P::load(next, row, u + step);
                    if (u < a.units) P::mac(acc, w, in, u);
                    w = next;
                } else {
                    if (u < a.units) P::mac(acc, w, in, u);
                    if (u + step < a.units) P::load(w, row, u + step);
                }
            }
            reduce_scatter<NV, 16>(acc, lane);
        }
        if (!waited) {  // kLaterReader: before the first store
            pdl_wait();
            waited = true;
        }
        const int value = lane / kLanesPerValue, r = value / M, m = value % M;
        const bool owner = lane % kLanesPerValue == 0;
        if (split == 1) {
            if (owner && r < rows) y[static_cast<std::size_t>(m) * a.N + r] = acc[0];
        } else {
            if (owner) part[warp][value] = acc[0];
            __syncthreads();
            if (member == 0 && owner && r < rows) {
                float sum = 0.0f;
                for (int k = 0; k < split; ++k) sum += part[warp + k][value];
                y[static_cast<std::size_t>(m) * a.N + r] = sum;
            }
            __syncthreads();
        }
    }
    if (!waited) pdl_wait();
    if (a.late && warp == 0) {
        __threadfence();
        pdl_trigger();
    }
}

// ============================================================================
// Host side
// ============================================================================
using Kernel = void (*)(Args);

template <template <int, int> class P, int M, int FR>
inline Kernel pick_plain_ahead(int ahead) {
    return ahead == 1 ? plain_kernel<P<M, FR>, false> : ahead == 2 ? plain_kernel<P<M, FR>, true> : nullptr;
}
template <template <int, int> class P, int M>
inline Kernel pick_plain_rows(const Config& c) {
    return c.fat_rows == 1 ? pick_plain_ahead<P, M, 1>(c.ahead) : c.fat_rows == 2 ? pick_plain_ahead<P, M, 2>(c.ahead)
         : c.fat_rows == 4 ? pick_plain_ahead<P, M, 4>(c.ahead) : nullptr;
}
template <template <int, int> class P>
inline Kernel pick_plain(const Config& c, int M) {
    return M == 1 ? pick_plain_rows<P, 1>(c) : M == 4 ? pick_plain_rows<P, 4>(c) : M == 8 ? pick_plain_rows<P, 8>(c) : nullptr;
}

template <class P, int M, int FR>
inline Kernel pick_ahead(int ahead) {
    if constexpr (built<P, M, FR, 1>()) {
        if (ahead == 1) return gemv_kernel<P, M, FR, 1>;
    }
    if constexpr (built<P, M, FR, 2>()) {
        if (ahead == 2) return gemv_kernel<P, M, FR, 2>;
    }
    return nullptr;
}
template <class P, int M>
inline Kernel pick_rows(int fat_rows, int ahead) {
    return fat_rows == 1 ? pick_ahead<P, M, 1>(ahead) : fat_rows == 2 ? pick_ahead<P, M, 2>(ahead) : fat_rows == 4 ? pick_ahead<P, M, 4>(ahead) : nullptr;
}
// The kernel instance behind a configuration, or nullptr if there is none.
template <Fmt F, class Act>
inline Kernel find_kernel_as(const Config& c, int M) {  // M: of the whole operation
    using P = PolicyOf<F, Act>;
    if (c.fmt != F) return nullptr;
    if (c.batch_rows != 0) {
        if (c.batch_rows < 0 || M % c.batch_rows != 0) return nullptr;
        M = c.batch_rows;
    }
    if (c.plain) {
        if constexpr (F == Fmt::BF16 && std::is_same<Act, ActF32>::value) return pick_plain<PlainBf16>(c, M);
        else if constexpr (F == Fmt::Q8_0 && std::is_same<Act, ActF32>::value) return pick_plain<PlainQ80F32>(c, M);
        else if constexpr (F == Fmt::Q8_0 && std::is_same<Act, ActQ81>::value) return pick_plain<PlainQ80Q81>(c, M);
        else return nullptr;
    }
    return M == 1 ? pick_rows<P, 1>(c.fat_rows, c.ahead) : M == 4 ? pick_rows<P, 4>(c.fat_rows, c.ahead) : M == 8 ? pick_rows<P, 8>(c.fat_rows, c.ahead) : nullptr;
}
template <class Act>
inline Kernel find_kernel(const Config& c, int M) {
    if constexpr (std::is_same<Act, ActF32>::value) {
        return c.fmt == Fmt::BF16 ? find_kernel_as<Fmt::BF16, Act>(c, M) : c.fmt == Fmt::F32 ? find_kernel_as<Fmt::F32, Act>(c, M)
             : find_kernel_as<Fmt::Q8_0, Act>(c, M);
    } else {
        return c.fmt == Fmt::Q8_0 ? find_kernel_as<Fmt::Q8_0, Act>(c, M) : c.fmt == Fmt::Q6_K ? find_kernel_as<Fmt::Q6_K, Act>(c, M)
             : find_kernel_as<Fmt::IQ4_XS, Act>(c, M);
    }
}

inline int log2_of(int v) {  // -1 if v is not a power of two from 1 to 16
    return v == 1 ? 0 : v == 2 ? 1 : v == 4 ? 2 : v == 8 ? 3 : v == 16 ? 4 : -1;
}

// The configuration for a matrix shape. experts: matrices in one launch; sum: their results are added up (GroupedGemv::sum).
// It is meant for shapes without a measured table entry. The rules are fitted (fit_defaults.py) to short timings of the exact matrix shapes of
// config/strata_shapes.json, linked and unlinked: BW_SMALL on an RTX 5060 Ti and an RTX 5070, BW_MID on an RTX 5070 Ti and an RTX 5080, BW_BIG on an
// RTX 5090. No rule is shared between tiers; within a tier the worst card counted. In these timings 15% (small), 21% (mid) and 23% (big) of the cases
// stay more than 3% behind the fastest setting. The first rule that fits counts. rows: rows of all matrices per SM; 0 = no limit.
// The result can be the plain loop (Config::plain): launch it with launch() or launch_as(), which pick the kernel, and pass `sum` if you sum.
// On BW_SMALL some entries take more than 64 registers, because the instances within 64 are more than 1% slower there.
template <class Act = ActF32>
inline Config default_config(const Card& card, Fmt f, int M, int N, int K, int experts = 1, bool sum = false) {
    struct Rule {
        unsigned char tier, family, m;  // tier: 0 BW_SMALL, 1 BW_MID, 2 BW_BIG. family: BF16, F32, Q8_0 x FP32, Q8_0 x integers, Q6_K, IQ4_XS
        short max_k;
        float max_rows;
        signed char warps, fat_rows, ahead, lane_rows;  // lane_rows: only up to K = 1024
        bool plain;
        signed char ctas_per_sm, warps_per_sm;  // cap of the plain loop; split until this many warps per SM have work
    };
    static constexpr Rule kRules[] = {
    // ---- rules, written by fit_defaults.py ----
        {0, 0, 1, 3072, 13.1f, 8, 4, 1, 1, true, 0, 16},
        {0, 0, 1, 0, 13.1f, 16, 2, 1, 1, false, 0, 24},
        {0, 0, 1, 0, 15.1f, 8, 4, 1, 1, true, 0, 16},
        {0, 0, 1, 0, 27.5f, 16, 2, 1, 1, false, 0, 24},
        {0, 0, 1, 512, 0.0f, 4, 4, 1, 1, true, 0, 2},
        {0, 0, 1, 1536, 0.0f, 16, 2, 1, 1, false, 0, 24},
        {0, 0, 1, 0, 73.9f, 8, 4, 1, 1, true, 0, 24},
        {0, 0, 1, 0, 0.0f, 8, 4, 1, 1, true, 0, 24},
        {0, 0, 4, 1024, 49.3f, 8, 4, 2, 1, true, 2, 2},
        {0, 0, 4, 1536, 49.3f, 16, 2, 1, 1, false, 0, 24},
        {0, 0, 4, 1536, 482.7f, 4, 2, 1, 1, true, 0, 2},
        {0, 0, 4, 1536, 0.0f, 4, 2, 1, 4, false, 0, 2},
        {0, 0, 4, 0, 6.2f, 8, 4, 2, 1, true, 2, 6},
        {0, 0, 4, 0, 9.2f, 8, 4, 1, 1, true, 0, 12},
        {0, 0, 4, 0, 73.9f, 4, 4, 2, 1, true, 0, 12},
        {0, 0, 4, 0, 0.0f, 4, 4, 2, 1, true, 0, 24},
        {0, 0, 8, 1024, 49.3f, 4, 4, 1, 1, true, 6, 2},
        {0, 0, 8, 1536, 49.3f, 4, 4, 1, 1, false, 0, 2},
        {0, 0, 8, 0, 13.1f, 4, 4, 1, 1, true, 0, 8},
        {0, 0, 8, 0, 49.3f, 4, 4, 1, 1, true, 0, 6},
        {0, 0, 8, 768, 362.0f, 4, 4, 1, 1, true, 6, 16},
        {0, 0, 8, 0, 362.0f, 4, 4, 1, 1, true, 0, 24},
        {0, 0, 8, 256, 0.0f, 4, 4, 1, 4, false, 0, 2},
        {0, 0, 8, 0, 0.0f, 4, 4, 1, 1, true, 0, 2},
        {0, 1, 1, 0, 0.0f, 16, 2, 2, 1, false, 0, 16},
        {0, 1, 4, 0, 0.0f, 8, 2, 1, 1, false, 0, 16},
        {0, 1, 8, 3072, 0.0f, 4, 4, 1, 1, false, 0, 4},
        {0, 1, 8, 0, 0.0f, 16, 2, 1, 1, false, 0, 6},
        {0, 2, 1, 0, 6.2f, 8, 1, 1, 1, false, 0, 12},
        {0, 2, 1, 0, 8.7f, 8, 1, 1, 1, false, 0, 16},
        {0, 2, 1, 0, 13.1f, 4, 1, 1, 1, false, 0, 16},
        {0, 2, 1, 0, 18.5f, 4, 1, 1, 1, false, 0, 24},
        {0, 2, 1, 0, 73.9f, 4, 1, 1, 4, false, 0, 16},
        {0, 2, 1, 0, 0.0f, 4, 1, 1, 4, false, 0, 2},
        {0, 2, 4, 3072, 8.7f, 4, 4, 1, 1, false, 0, 4},
        {0, 2, 4, 0, 8.7f, 4, 2, 1, 1, false, 0, 8},
        {0, 2, 4, 0, 13.1f, 4, 2, 2, 1, false, 0, 8},
        {0, 2, 4, 0, 18.5f, 4, 2, 1, 1, false, 0, 12},
        {0, 2, 4, 512, 0.0f, 4, 2, 1, 4, false, 0, 8},
        {0, 2, 4, 0, 0.0f, 4, 2, 1, 1, false, 0, 2},
        {0, 2, 8, 0, 6.2f, 4, 1, 2, 1, false, 0, 6},
        {0, 2, 8, 0, 11.3f, 4, 2, 1, 1, false, 0, 6},
        {0, 2, 8, 0, 23.9f, 4, 2, 1, 1, false, 0, 8},
        {0, 2, 8, 0, 38.9f, 4, 2, 1, 1, false, 0, 24},
        {0, 2, 8, 0, 49.3f, 4, 2, 1, 4, false, 0, 6},
        {0, 2, 8, 0, 73.9f, 4, 2, 1, 4, false, 0, 16},
        {0, 2, 8, 0, 0.0f, 4, 2, 1, 4, false, 0, 2},
        {0, 3, 1, 3072, 8.7f, 4, 1, 2, 1, false, 0, 8},
        {0, 3, 1, 3072, 13.1f, 8, 1, 1, 1, false, 0, 16},
        {0, 3, 1, 0, 13.1f, 4, 2, 1, 1, false, 0, 12},
        {0, 3, 1, 2048, 49.3f, 4, 2, 1, 4, false, 0, 2},
        {0, 3, 1, 0, 49.3f, 8, 2, 1, 1, false, 0, 16},
        {0, 3, 1, 0, 73.9f, 8, 2, 1, 4, false, 0, 12},
        {0, 3, 1, 0, 0.0f, 8, 2, 1, 4, false, 0, 12},
        {0, 3, 4, 3072, 60.3f, 4, 4, 1, 4, false, 0, 6},
        {0, 3, 4, 3072, 73.9f, 4, 4, 1, 1, true, 6, 2},
        {0, 3, 4, 768, 0.0f, 4, 4, 1, 4, false, 0, 6},
        {0, 3, 4, 3072, 0.0f, 4, 4, 1, 1, true, 0, 2},
        {0, 3, 4, 5120, 30.8f, 8, 2, 1, 1, true, 0, 16},
        {0, 3, 4, 5120, 0.0f, 8, 4, 1, 1, true, 0, 2},
        {0, 3, 4, 0, 21.3f, 8, 2, 1, 1, true, 0, 16},
        {0, 3, 4, 0, 0.0f, 8, 4, 1, 1, true, 0, 24},
        {0, 3, 8, 0, 13.1f, 4, 2, 1, 1, false, 0, 8},
        {0, 3, 8, 512, 73.9f, 4, 2, 1, 4, false, 0, 8},
        {0, 3, 8, 0, 73.9f, 4, 4, 1, 1, true, 0, 8},
        {0, 3, 8, 768, 0.0f, 4, 2, 1, 4, false, 0, 2},
        {0, 3, 8, 0, 110.2f, 4, 4, 1, 1, true, 0, 24},
        {0, 3, 8, 0, 0.0f, 4, 4, 1, 1, true, 0, 2},
        {0, 4, 1, 1280, 0.0f, 4, 4, 1, 1, false, 0, 2},
        {0, 4, 1, 1536, 0.0f, 4, 2, 2, 1, false, 0, 24},
        {0, 4, 1, 0, 0.0f, 4, 1, 1, 1, false, 0, 2},
        {0, 4, 4, 0, 33.7f, 8, 2, 1, 1, false, 0, 2},
        {0, 4, 4, 0, 123.2f, 4, 2, 1, 1, false, 0, 24},
        {0, 4, 4, 0, 0.0f, 4, 2, 1, 1, false, 0, 2},
        {0, 4, 8, 0, 33.7f, 4, 2, 1, 1, false, 0, 2},
        {0, 4, 8, 0, 123.2f, 4, 2, 1, 1, false, 0, 24},
        {0, 4, 8, 0, 0.0f, 4, 2, 1, 1, false, 0, 2},
        {0, 5, 1, 0, 98.5f, 8, 2, 1, 1, false, 0, 2},
        {0, 5, 1, 0, 0.0f, 4, 1, 1, 1, false, 0, 2},
        {0, 5, 4, 0, 0.0f, 8, 4, 1, 1, false, 0, 2},
        {0, 5, 8, 0, 98.5f, 8, 2, 1, 1, false, 0, 2},
        {0, 5, 8, 0, 0.0f, 4, 2, 1, 1, false, 0, 2},
        {1, 0, 1, 512, 106.8f, 4, 4, 1, 1, true, 0, 2},
        {1, 0, 1, 512, 0.0f, 16, 2, 1, 4, false, 0, 16},
        {1, 0, 1, 1536, 26.7f, 4, 2, 1, 1, false, 0, 16},
        {1, 0, 1, 1536, 0.0f, 8, 4, 1, 1, true, 0, 12},
        {1, 0, 1, 3072, 7.1f, 8, 4, 1, 1, true, 0, 8},
        {1, 0, 1, 0, 7.1f, 16, 2, 2, 1, false, 0, 16},
        {1, 0, 1, 0, 103.4f, 8, 4, 1, 1, true, 0, 16},
        {1, 0, 1, 0, 0.0f, 4, 1, 2, 1, true, 0, 2},
        {1, 0, 4, 1024, 53.4f, 8, 4, 1, 1, true, 0, 2},
        {1, 0, 4, 1536, 53.4f, 8, 2, 1, 1, false, 0, 12},
        {1, 0, 4, 2048, 53.4f, 8, 4, 1, 1, true, 0, 8},
        {1, 0, 4, 0, 53.4f, 8, 4, 2, 1, true, 2, 8},
        {1, 0, 4, 256, 160.2f, 8, 4, 2, 1, true, 2, 2},
        {1, 0, 4, 256, 0.0f, 4, 4, 1, 4, false, 0, 2},
        {1, 0, 4, 0, 113.3f, 4, 4, 2, 1, true, 0, 24},
        {1, 0, 4, 0, 0.0f, 4, 4, 1, 1, true, 0, 2},
        {1, 0, 8, 1024, 32.7f, 4, 4, 1, 1, true, 0, 2},
        {1, 0, 8, 1536, 32.7f, 4, 4, 1, 1, false, 0, 6},
        {1, 0, 8, 0, 5.8f, 16, 2, 2, 1, false, 0, 8},
        {1, 0, 8, 0, 32.7f, 4, 4, 1, 1, true, 0, 6},
        {1, 0, 8, 768, 113.3f, 4, 4, 1, 1, true, 6, 2},
        {1, 0, 8, 0, 113.3f, 4, 4, 1, 1, true, 0, 16},
        {1, 0, 8, 0, 416.3f, 4, 4, 1, 1, true, 0, 2},
        {1, 0, 8, 0, 0.0f, 4, 4, 1, 4, false, 0, 2},
        {1, 1, 1, 3072, 0.0f, 4, 2, 2, 1, false, 0, 8},
        {1, 1, 1, 0, 0.0f, 16, 4, 2, 1, false, 0, 6},
        {1, 1, 4, 3072, 0.0f, 8, 2, 1, 1, false, 0, 16},
        {1, 1, 4, 0, 0.0f, 16, 4, 2, 1, false, 0, 6},
        {1, 1, 8, 3072, 0.0f, 4, 4, 1, 1, false, 0, 4},
        {1, 1, 8, 0, 0.0f, 8, 1, 2, 1, false, 0, 12},
        {1, 2, 1, 8192, 32.7f, 8, 1, 1, 4, false, 0, 16},
        {1, 2, 1, 8192, 40.1f, 4, 2, 1, 1, false, 0, 2},
        {1, 2, 1, 8192, 56.7f, 4, 4, 1, 1, true, 0, 16},
        {1, 2, 1, 8192, 0.0f, 8, 1, 1, 4, false, 0, 2},
        {1, 2, 1, 0, 40.1f, 4, 4, 1, 1, true, 0, 12},
        {1, 2, 1, 0, 0.0f, 4, 4, 1, 1, true, 0, 12},
        {1, 2, 4, 0, 7.1f, 8, 4, 1, 1, false, 0, 4},
        {1, 2, 4, 0, 10.0f, 4, 2, 2, 1, false, 0, 6},
        {1, 2, 4, 0, 23.1f, 4, 2, 1, 1, false, 0, 8},
        {1, 2, 4, 512, 0.0f, 4, 2, 1, 4, false, 0, 8},
        {1, 2, 4, 768, 0.0f, 4, 4, 1, 1, true, 6, 2},
        {1, 2, 4, 0, 40.1f, 4, 2, 1, 1, false, 0, 24},
        {1, 2, 4, 0, 0.0f, 4, 4, 1, 1, false, 0, 12},
        {1, 2, 8, 768, 65.4f, 4, 2, 1, 4, false, 0, 6},
        {1, 2, 8, 768, 106.8f, 4, 2, 1, 4, false, 0, 16},
        {1, 2, 8, 768, 0.0f, 4, 2, 1, 4, false, 0, 16},
        {1, 2, 8, 2048, 23.1f, 4, 1, 2, 1, false, 0, 8},
        {1, 2, 8, 0, 23.1f, 4, 2, 1, 1, false, 0, 6},
        {1, 2, 8, 0, 40.1f, 4, 2, 1, 1, false, 0, 24},
        {1, 2, 8, 0, 0.0f, 4, 2, 1, 1, false, 0, 2},
        {1, 3, 1, 512, 26.7f, 4, 2, 1, 4, false, 0, 8},
        {1, 3, 1, 2048, 26.7f, 8, 2, 1, 4, false, 0, 4},
        {1, 3, 1, 768, 0.0f, 8, 2, 1, 4, false, 0, 8},
        {1, 3, 1, 2048, 0.0f, 4, 2, 1, 1, false, 0, 2},
        {1, 3, 1, 0, 6.5f, 8, 1, 1, 1, true, 0, 16},
        {1, 3, 1, 0, 46.3f, 8, 1, 1, 1, true, 0, 24},
        {1, 3, 1, 0, 59.7f, 16, 2, 1, 1, false, 0, 2},
        {1, 3, 1, 0, 0.0f, 4, 1, 2, 1, false, 0, 2},
        {1, 3, 4, 5120, 4.7f, 8, 4, 1, 1, true, 6, 2},
        {1, 3, 4, 5120, 13.4f, 8, 4, 1, 1, false, 0, 4},
        {1, 3, 4, 0, 13.4f, 8, 4, 1, 1, true, 0, 4},
        {1, 3, 4, 512, 26.7f, 4, 4, 1, 4, false, 0, 4},
        {1, 3, 4, 512, 0.0f, 4, 4, 1, 4, false, 0, 4},
        {1, 3, 4, 5120, 0.0f, 4, 4, 1, 1, true, 0, 6},
        {1, 3, 4, 0, 0.0f, 4, 4, 1, 1, false, 0, 16},
        {1, 3, 8, 512, 26.7f, 8, 2, 1, 4, false, 0, 8},
        {1, 3, 8, 512, 106.8f, 8, 2, 1, 4, false, 0, 8},
        {1, 3, 8, 512, 0.0f, 4, 2, 1, 4, false, 0, 2},
        {1, 3, 8, 0, 7.1f, 16, 2, 1, 1, false, 0, 8},
        {1, 3, 8, 0, 14.9f, 4, 4, 2, 1, true, 0, 4},
        {1, 3, 8, 5120, 0.0f, 4, 4, 1, 1, true, 0, 8},
        {1, 3, 8, 0, 0.0f, 4, 4, 2, 1, true, 0, 16},
        {1, 4, 1, 1536, 0.0f, 4, 2, 1, 1, false, 0, 12},
        {1, 4, 1, 0, 33.4f, 8, 2, 1, 1, false, 0, 12},
        {1, 4, 1, 0, 424.4f, 4, 4, 1, 1, false, 0, 24},
        {1, 4, 1, 0, 0.0f, 16, 1, 2, 1, false, 0, 2},
        {1, 4, 4, 0, 66.8f, 4, 2, 1, 1, false, 0, 8},
        {1, 4, 4, 0, 106.8f, 4, 2, 1, 1, false, 0, 2},
        {1, 4, 4, 0, 848.8f, 4, 2, 1, 1, false, 0, 2},
        {1, 4, 4, 0, 0.0f, 8, 2, 1, 1, false, 0, 2},
        {1, 4, 8, 1536, 66.8f, 4, 2, 2, 1, false, 0, 2},
        {1, 4, 8, 0, 66.8f, 4, 2, 1, 1, false, 0, 8},
        {1, 4, 8, 0, 0.0f, 4, 2, 1, 1, false, 0, 2},
        {1, 5, 1, 0, 53.4f, 4, 4, 1, 1, false, 0, 16},
        {1, 5, 1, 0, 0.0f, 8, 2, 1, 1, false, 0, 2},
        {1, 5, 4, 0, 0.0f, 4, 4, 1, 1, false, 0, 2},
        {1, 5, 8, 0, 0.0f, 4, 2, 1, 1, false, 0, 24},
        {2, 0, 1, 256, 0.0f, 4, 2, 1, 4, false, 0, 8},
        {2, 0, 1, 1024, 0.0f, 8, 4, 1, 1, true, 0, 6},
        {2, 0, 1, 1536, 40.4f, 4, 2, 2, 1, false, 0, 12},
        {2, 0, 1, 1536, 0.0f, 8, 4, 1, 1, true, 0, 24},
        {2, 0, 1, 4096, 0.0f, 8, 4, 1, 1, true, 0, 16},
        {2, 0, 1, 0, 4.8f, 16, 2, 1, 1, false, 0, 16},
        {2, 0, 1, 0, 0.0f, 8, 4, 2, 1, true, 0, 16},
        {2, 0, 4, 256, 0.0f, 4, 2, 1, 4, false, 0, 8},
        {2, 0, 4, 1024, 0.0f, 8, 4, 1, 1, true, 0, 8},
        {2, 0, 4, 1536, 40.4f, 4, 4, 1, 1, false, 0, 12},
        {2, 0, 4, 1536, 0.0f, 4, 4, 2, 1, true, 0, 2},
        {2, 0, 4, 0, 2.6f, 8, 4, 1, 1, true, 0, 4},
        {2, 0, 4, 0, 3.9f, 8, 4, 2, 1, true, 2, 2},
        {2, 0, 4, 0, 8.2f, 8, 4, 2, 1, true, 2, 8},
        {2, 0, 4, 0, 0.0f, 4, 4, 2, 1, true, 0, 8},
        {2, 0, 8, 0, 5.2f, 16, 2, 2, 1, false, 0, 6},
        {2, 0, 8, 0, 6.7f, 4, 4, 1, 1, true, 6, 4},
        {2, 0, 8, 0, 10.4f, 4, 4, 1, 1, false, 0, 6},
        {2, 0, 8, 0, 26.9f, 4, 4, 1, 1, true, 6, 6},
        {2, 0, 8, 0, 0.0f, 4, 4, 1, 1, true, 0, 16},
        {2, 1, 1, 0, 0.0f, 16, 2, 1, 1, false, 0, 12},
        {2, 1, 4, 0, 0.0f, 16, 4, 2, 1, false, 0, 6},
        {2, 1, 8, 0, 0.0f, 16, 2, 1, 1, false, 0, 8},
        {2, 2, 1, 8192, 14.8f, 8, 1, 1, 4, false, 0, 16},
        {2, 2, 1, 8192, 20.9f, 4, 2, 1, 1, false, 0, 12},
        {2, 2, 1, 0, 20.9f, 4, 4, 1, 1, true, 0, 12},
        {2, 2, 1, 512, 0.0f, 4, 1, 1, 4, false, 0, 2},
        {2, 2, 1, 0, 51.1f, 4, 1, 1, 4, false, 0, 16},
        {2, 2, 1, 0, 0.0f, 4, 4, 1, 1, true, 0, 16},
        {2, 2, 4, 2048, 14.8f, 4, 1, 2, 4, false, 0, 8},
        {2, 2, 4, 8192, 14.8f, 8, 4, 1, 1, false, 0, 4},
        {2, 2, 4, 8192, 20.9f, 4, 2, 2, 1, false, 0, 2},
        {2, 2, 4, 8192, 0.0f, 4, 4, 1, 4, false, 0, 4},
        {2, 2, 4, 0, 0.0f, 4, 1, 2, 1, false, 0, 2},
        {2, 2, 8, 512, 20.9f, 4, 2, 1, 4, false, 0, 4},
        {2, 2, 8, 9216, 20.9f, 4, 2, 1, 1, false, 0, 6},
        {2, 2, 8, 0, 20.9f, 4, 2, 1, 1, false, 0, 12},
        {2, 2, 8, 512, 68.1f, 4, 2, 1, 4, false, 0, 2},
        {2, 2, 8, 512, 0.0f, 4, 2, 1, 4, false, 0, 16},
        {2, 2, 8, 0, 0.0f, 4, 2, 1, 1, false, 0, 16},
        {2, 3, 1, 3072, 3.9f, 16, 1, 1, 1, false, 0, 4},
        {2, 3, 1, 0, 3.9f, 16, 2, 1, 1, false, 0, 4},
        {2, 3, 1, 768, 0.0f, 8, 2, 1, 4, false, 0, 4},
        {2, 3, 1, 3072, 0.0f, 4, 1, 2, 4, false, 0, 8},
        {2, 3, 1, 0, 23.3f, 8, 1, 1, 1, true, 6, 24},
        {2, 3, 1, 0, 0.0f, 8, 2, 1, 1, true, 0, 16},
        {2, 3, 4, 8192, 102.2f, 8, 4, 1, 4, false, 0, 4},
        {2, 3, 4, 256, 0.0f, 4, 4, 1, 4, false, 0, 2},
        {2, 3, 4, 8192, 0.0f, 4, 4, 1, 1, true, 0, 2},
        {2, 3, 4, 12288, 0.0f, 4, 4, 1, 1, false, 0, 6},
        {2, 3, 4, 0, 0.0f, 4, 4, 1, 1, false, 0, 12},
        {2, 3, 8, 512, 14.8f, 8, 2, 1, 4, false, 0, 8},
        {2, 3, 8, 0, 10.4f, 16, 2, 1, 1, false, 0, 8},
        {2, 3, 8, 0, 14.8f, 4, 4, 1, 1, true, 0, 8},
        {2, 3, 8, 768, 68.1f, 16, 2, 1, 4, false, 0, 8},
        {2, 3, 8, 768, 0.0f, 4, 2, 1, 4, false, 0, 2},
        {2, 3, 8, 0, 20.9f, 4, 4, 2, 1, true, 0, 6},
        {2, 3, 8, 0, 0.0f, 4, 4, 1, 1, true, 0, 8},
        {2, 4, 1, 4096, 0.0f, 4, 4, 1, 1, false, 0, 6},
        {2, 4, 1, 0, 0.0f, 4, 2, 2, 1, false, 0, 8},
        {2, 4, 4, 0, 0.0f, 4, 2, 1, 1, false, 0, 8},
        {2, 4, 8, 0, 0.0f, 4, 2, 1, 1, false, 0, 8},
        {2, 5, 1, 0, 0.0f, 4, 2, 2, 1, false, 0, 16},
        {2, 5, 4, 0, 0.0f, 4, 4, 1, 1, false, 0, 8},
        {2, 5, 8, 0, 0.0f, 4, 2, 1, 1, false, 0, 12},
    // ---- rules, written by fit_defaults.py ----
    };
    static constexpr Rule kOther = {0, 0, 0, 0, 0.0f, 4, 1, 1, 4, false, 0, 6};
    const int tier = card.tier == Tier::BW_SMALL ? 0 : card.tier == Tier::BW_MID ? 1 : 2, sms = card.sm_count > 0 ? card.sm_count : 1;
    const int family = f == Fmt::BF16 ? 0 : f == Fmt::F32 ? 1 : f == Fmt::Q6_K ? 4 : f == Fmt::IQ4_XS ? 5 : std::is_same<Act, ActF32>::value ? 2 : 3;
    const bool may_be_plain = !sum && (std::is_same<Act, ActF32>::value || std::is_same<Act, ActQ81>::value);
    const float rows = static_cast<float>(N) * static_cast<float>(sum ? 1 : experts) / static_cast<float>(sms);
    Rule r = kOther;
    for (const Rule& x : kRules) {
        if (x.tier == tier && x.family == family && x.m == M && (x.max_k == 0 || K <= x.max_k) && (x.max_rows == 0.0f || rows <= x.max_rows) && (may_be_plain || !x.plain)) {
            r = x;
            break;
        }
    }
    Config c;
    c.fmt = f;
    c.warps = r.warps;
    c.fat_rows = r.fat_rows;
    c.ahead = r.ahead;
    c.plain = r.plain;
    c.max_ctas = r.ctas_per_sm * sms;
    if (!r.plain && K <= 1024) c.lane_rows = r.lane_rows;
    const int tile_rows = c.lane_rows * c.fat_rows, lanes = 32 / c.lane_rows, unit = is_float(f) ? 8 : 32;
    const long long tiles = static_cast<long long>((N + tile_rows - 1) / tile_rows) * (sum ? 1 : experts);
    const int steps = (K / unit + lanes - 1) / lanes * (sum ? experts : 1);
    while (c.split < c.warps && tiles * c.split < static_cast<long long>(r.warps_per_sm) * sms && c.split < steps) c.split *= 2;
    return c;
}

template <class Act>
inline cudaError_t launch_instance(Kernel kernel, const GroupedGemv<Act>& g, const Config& c, cudaStream_t stream, bool pdl) {
    const int split_log2 = log2_of(c.split), group_log2 = c.lane_rows <= 4 ? log2_of(c.lane_rows) : -1;
    if (!kernel || split_log2 < 0 || group_log2 < 0 || c.warps < 1 || c.warps > 16 || c.warps % c.split != 0) return cudaErrorInvalidConfiguration;
    if (c.plain ? g.sum || c.lane_rows != 1 || c.max_ctas < 0 : c.max_ctas != 0) return cudaErrorInvalidConfiguration;
    if (c.fmt == Fmt::IQ4_XS && (c.levels[0] | c.levels[1] | c.levels[2] | c.levels[3]) == 0) return cudaErrorInvalidValue;  // set_levels() was forgotten
    if (g.K < 256 || g.K % 256 != 0 || g.N < 1 || row_bytes(c.fmt, g.K) * static_cast<std::size_t>(g.N) >= (static_cast<std::size_t>(1) << 32)) return cudaErrorInvalidValue;
    if (g.experts.count < 1 || (g.dense ? g.experts.count != 1 : g.experts.ptr == nullptr || g.experts.ids == nullptr)) return cudaErrorInvalidValue;

    Args a{};
    a.dense = g.dense;
    a.ptr = g.experts.ptr;
    a.ids = g.experts.ids;
    if constexpr (std::is_same<Act, ActF32>::value) {
        a.x = g.x.x;
    } else {
        a.x = g.x.q;
        a.meta = g.x.meta;
    }
    a.gate = g.gate;
    a.y = g.y;
    a.row_bytes = static_cast<std::uint32_t>(row_bytes(c.fmt, g.K));
    a.N = g.N;
    a.K = g.K;
    a.count = g.experts.count;
    a.units = g.K / (is_float(c.fmt) ? 8 : 32);
    const int tile_rows = c.lane_rows * c.fat_rows;
    a.tiles = (g.N + tile_rows - 1) / tile_rows;
    for (int i = 0; i < 4; ++i) a.levels[i] = c.levels[i];
    a.split_log2 = static_cast<std::uint8_t>(split_log2);
    a.lanes_log2 = static_cast<std::uint8_t>(5 - group_log2);
    // Without the PDL attribute everything in front has completed before this kernel starts, so its trigger needs neither a wait nor a fence.
    a.order = pdl ? c.order : Order::kSolo;
    a.late = pdl && c.late_trigger;
    a.shared_x = g.shared_x;
    a.sum = g.sum;

    const int teams = c.warps / c.split;
    int blocks = (a.tiles + teams - 1) / teams;
    if (c.max_ctas > 0 && c.max_ctas < blocks) blocks = c.max_ctas;
    a.ctas = blocks;
    const std::size_t smem = c.split > 1 && !c.plain ? sizeof(float) * static_cast<std::size_t>(c.warps) * tile_rows * (c.batch_rows ? c.batch_rows : g.M) : 0;
    a.batch = g.M;
    const int step = c.batch_rows ? c.batch_rows : g.M;
    for (; a.m0 < g.M; a.m0 += step) {  // each launch waits before it stores, so the last one completes last
        const cudaError_t error = sm120_v3::launch(kernel, dim3(static_cast<unsigned>(blocks), static_cast<unsigned>(g.sum ? 1 : a.count)), dim3(static_cast<unsigned>(32 * c.warps)), smem, stream, pdl, a);
        if (error != cudaSuccess) return error;
    }
    return cudaSuccess;
}

template <class Act>
inline cudaError_t launch(const GroupedGemv<Act>& g, const Config& c, cudaStream_t stream, bool pdl) {
    return launch_instance(find_kernel<Act>(c, g.M), g, c, stream, pdl);
}
template <Fmt F, class Act>
inline cudaError_t launch_as(const GroupedGemv<Act>& g, const Config& c, cudaStream_t stream, bool pdl) {
    return launch_instance(find_kernel_as<F, Act>(c, g.M), g, c, stream, pdl);
}

}  // namespace strata::cuda::sm120_v3::dense
