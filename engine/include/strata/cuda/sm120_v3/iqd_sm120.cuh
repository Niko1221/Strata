#pragma once
// iqd_sm120.cuh — single matrices in codebook formats times one activation row (M = 1) on Blackwell, with direct loads:
// IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_XS; ActQ81, ActQ16 or ActF32.
//
// USAGE
//   iq::Book book;  iq::register_book(iq::Format::kIQ3_S, mag, 512, 4, unit, &book);        // or iq::register_levels(), or iq1::register_book()
//   iqd::Config c = iqd::default_config<ActQ81>(card, iqd::Format::kIQ3_S, N, K);         // the activation type of the launch
//   GroupedGemv<ActQ81> g{};  g.dense = weights;  g.x = {q, meta};  g.y = y;  g.M = 1;  g.N = N;  g.K = K;
//   cudaError_t e = iqd::launch_as<iqd::Format::kIQ3_S>(g, iqd::book_of(book), c, stream, /*pdl=*/true);
//
// CONTRACT
//   Weights   as in iq_sm120.cuh and iq1_sm120.cuh: rows of K / 256 blocks without padding, start at a multiple of 16 bytes, readable up to the next
//             multiple of 16 bytes after the end. K is a multiple of 256.
//   PDL       Weights and codebook are read before the wait, so no kernel of the chain may write them; x is read and y written after it. The trigger
//             comes after wait and fence, which is safe for every reader that sm120_common.cuh allows.
//             early_trigger (off by default) triggers before the own wait. It is allowed only if every later kernel executes its own wait before it reads
//             anything that the chain has written since the last checkpoint. A checkpoint is a kernel that triggers after its own wait: when the next kernel starts,
//             everything in front of the checkpoint is complete. Behind an early trigger that is not so, not even for kernels further back than the one in front.
//             Constant data (weights, codebooks) may always be read before the wait.
//
// HOW IT WORKS
//   A warp owns R neighbouring rows (or, with `split`, a share of their columns) and walks along K in chunks of 1024 weights, 32 per lane. Every lane loads
//   the few words of its own 32 weights into registers, and the next chunk is always under way. iq_sm120.cuh copies the blocks through a ring in shared
//   memory instead; keeping that ring costs more instructions than the decoding. The codebook is in shared memory, so the blocks are few and long-lived.
#include "iq1_sm120.cuh"
#include "q4_sm120.cuh"

namespace strata::cuda::sm120_v3::iqd {

enum class Format : std::uint8_t { kIQ1_S, kIQ1_M, kIQ2_XXS, kIQ2_XS, kIQ2_S, kIQ3_XXS, kIQ3_S, kIQ4_XS };

struct Book {
    const std::uint32_t* table = nullptr;
    std::uint32_t level[4] = {0, 0, 0, 0};
    float unit = 1.0f;
};
inline Book book_of(const iq::Book& b) { return {b.table, {b.level[0], b.level[1], b.level[2], b.level[3]}, b.unit}; }
inline Book book_of(const iq1::Book& b) { return {b.table, {b.level[0], b.level[1], 0, 0}, b.unit}; }

namespace detail {
using iq::detail::Decoded;
using iq::detail::negate4;
using iq::detail::pick8;
using iq1::detail::kOther;

__device__ __forceinline__ std::uint32_t load32(const std::uint8_t* p) { return __ldcs(reinterpret_cast<const unsigned int*>(p)); }
__device__ __forceinline__ std::uint32_t load16(const std::uint8_t* p) { return __ldcs(reinterpret_cast<const unsigned short*>(p)); }
__device__ __forceinline__ std::uint32_t load8(const std::uint8_t* p) { return __ldcs(p); }
// 4 or 8 bytes at an even address, from aligned words. `odd` is address & 2; the last word is only read if the bytes reach into it.
struct Four { std::uint32_t a, b; };
struct Eight { std::uint32_t a, b, c; };
__device__ __forceinline__ Four load_four(const std::uint8_t* p, int odd) { return {load32(p - odd), load32(p + odd)}; }
__device__ __forceinline__ Eight load_eight(const std::uint8_t* p, int odd) { return {load32(p - odd), load32(p - odd + 4), load32(p + 4 + odd)}; }
__device__ __forceinline__ std::uint32_t join(std::uint32_t lo, std::uint32_t hi, int odd) { return __funnelshift_rc(lo, hi, 8 * odd); }

// Every decoder: load(p, q, odd) fetches what one lane needs for weights 32 q .. 32 q + 31 of the block at p; decode() makes signed bytes and integer
// scales of it; half() is the block's d. tab: the codebook in shared memory, in the order of iq::register_book() or iq1::register_book().
struct IQ2_XXS {
    static constexpr int kBytes = 66, kTable = 4 * (128 + 256);
    static constexpr bool kTwoScales = false;
    struct Raw { Eight v; std::uint32_t d; };
    static __device__ __forceinline__ Raw load(const std::uint8_t* p, int q, int odd) { return {load_eight(p + 2 + 8 * q, odd), load16(p)}; }
    static __device__ __forceinline__ Decoded decode(const Raw& r, int, int odd, const std::uint32_t* tab, const std::uint32_t* level) {
        const std::uint32_t code = join(r.v.a, r.v.b, odd), sign = join(r.v.b, r.v.c, odd);
        Decoded d;
#pragma unroll
        for (int c = 0; c < 4; ++c) pick8(d.w + 2 * c, tab[128 + (code >> (8 * c) & 255u)] ^ tab[sign >> (7 * c) & 127u], level);
        d.k0 = d.k1 = static_cast<int>(2 * (sign >> 28) + 1);
        return d;
    }
    static __device__ __forceinline__ std::uint32_t half(const Raw& r) { return r.d; }
};
struct IQ2_XS {
    static constexpr int kBytes = 74, kTable = 4 * (128 + 512);
    static constexpr bool kTwoScales = true;
    struct Raw { Eight v; std::uint32_t s, d; };
    static __device__ __forceinline__ Raw load(const std::uint8_t* p, int q, int odd) { return {load_eight(p + 2 + 8 * q, odd), load8(p + 66 + q), load16(p)}; }
    static __device__ __forceinline__ Decoded decode(const Raw& r, int, int odd, const std::uint32_t* tab, const std::uint32_t* level) {
        const std::uint32_t v[2] = {join(r.v.a, r.v.b, odd), join(r.v.b, r.v.c, odd)};
        Decoded d;
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const std::uint32_t x = v[c >> 1] >> (16 * (c & 1));
            pick8(d.w + 2 * c, tab[128 + (x & 511u)] ^ tab[x >> 9 & 127u], level);
        }
        d.k0 = static_cast<int>(2 * (r.s & 15u) + 1);
        d.k1 = static_cast<int>(2 * (r.s >> 4) + 1);
        return d;
    }
    static __device__ __forceinline__ std::uint32_t half(const Raw& r) { return r.d; }
};
struct IQ2_S {
    static constexpr int kBytes = 82, kTable = 4 * (256 + 1024);
    static constexpr bool kTwoScales = true;
    struct Raw { Four code, sign; std::uint32_t high, s, d; };
    static __device__ __forceinline__ Raw load(const std::uint8_t* p, int q, int odd) {
        return {load_four(p + 2 + 4 * q, odd), load_four(p + 34 + 4 * q, odd), load8(p + 66 + q), load8(p + 74 + q), load16(p)};
    }
    static __device__ __forceinline__ Decoded decode(const Raw& r, int, int odd, const std::uint32_t* tab, const std::uint32_t* level) {
        const std::uint32_t code = join(r.code.a, r.code.b, odd), sign = join(r.sign.a, r.sign.b, odd);
        Decoded d;
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const std::uint32_t x = (code >> (8 * c) & 255u) | (r.high << (8 - 2 * c) & 0x300u);
            pick8(d.w + 2 * c, tab[256 + x] ^ tab[sign >> (8 * c) & 255u], level);
        }
        d.k0 = static_cast<int>(2 * (r.s & 15u) + 1);
        d.k1 = static_cast<int>(2 * (r.s >> 4) + 1);
        return d;
    }
    static __device__ __forceinline__ std::uint32_t half(const Raw& r) { return r.d; }
};
struct IQ3_XXS {
    static constexpr int kBytes = 98, kTable = 4 * (2 * 128 + 256);
    static constexpr bool kTwoScales = false;
    struct Raw { Eight code; Four sign; std::uint32_t d; };
    static __device__ __forceinline__ Raw load(const std::uint8_t* p, int q, int odd) { return {load_eight(p + 2 + 8 * q, odd), load_four(p + 66 + 4 * q, odd), load16(p)}; }
    static __device__ __forceinline__ Decoded decode(const Raw& r, int, int odd, const std::uint32_t* tab, const std::uint32_t*) {
        const std::uint32_t code[2] = {join(r.code.a, r.code.b, odd), join(r.code.b, r.code.c, odd)}, sign = join(r.sign.a, r.sign.b, odd);
        Decoded d;
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const uint2 mask = reinterpret_cast<const uint2*>(tab)[sign >> (7 * c) & 127u];
            const std::uint32_t x = code[c >> 1] >> (16 * (c & 1));
            d.w[2 * c] = negate4(tab[256 + (x & 255u)], mask.x);
            d.w[2 * c + 1] = negate4(tab[256 + (x >> 8 & 255u)], mask.y);
        }
        d.k0 = d.k1 = static_cast<int>(2 * (sign >> 28) + 1);
        return d;
    }
    static __device__ __forceinline__ std::uint32_t half(const Raw& r) { return r.d; }
};
struct IQ3_S {
    static constexpr int kBytes = 110, kTable = 4 * (2 * 256 + 512);
    static constexpr bool kTwoScales = false;
    struct Raw { Eight code; Four sign; std::uint32_t high, s, d; };
    static __device__ __forceinline__ Raw load(const std::uint8_t* p, int q, int odd) {
        return {load_eight(p + 2 + 8 * q, odd), load_four(p + 74 + 4 * q, odd), load8(p + 66 + q), load8(p + 106 + (q >> 1)), load16(p)};
    }
    static __device__ __forceinline__ Decoded decode(const Raw& r, int q, int odd, const std::uint32_t* tab, const std::uint32_t*) {
        const std::uint32_t code[2] = {join(r.code.a, r.code.b, odd), join(r.code.b, r.code.c, odd)}, sign = join(r.sign.a, r.sign.b, odd);
        Decoded d;
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const uint2 mask = reinterpret_cast<const uint2*>(tab)[sign >> (8 * c) & 255u];
            const std::uint32_t x = code[c >> 1] >> (16 * (c & 1));
            d.w[2 * c] = negate4(tab[512 + ((x & 255u) | (r.high << (8 - 2 * c) & 256u))], mask.x);
            d.w[2 * c + 1] = negate4(tab[512 + ((x >> 8 & 255u) | (r.high << (7 - 2 * c) & 256u))], mask.y);
        }
        d.k0 = d.k1 = static_cast<int>(2 * (r.s >> (4 * (q & 1)) & 15u) + 1);
        return d;
    }
    static __device__ __forceinline__ std::uint32_t half(const Raw& r) { return r.d; }
};
struct IQ4_XS {
    static constexpr int kBytes = 136, kTable = 0;
    static constexpr bool kTwoScales = false;
    struct Raw { uint2 a, b, h; };
    static __device__ __forceinline__ Raw load(const std::uint8_t* p, int q, int) {
        return {__ldcs(reinterpret_cast<const uint2*>(p + 8 + 16 * q)), __ldcs(reinterpret_cast<const uint2*>(p + 16 + 16 * q)), __ldcs(reinterpret_cast<const uint2*>(p))};
    }
    static __device__ __forceinline__ Decoded decode(const Raw& r, int q, int, const std::uint32_t*, const std::uint32_t* level) {
        const std::uint32_t raw[4] = {r.a.x, r.a.y, r.b.x, r.b.y};
        Decoded d;
#pragma unroll
        for (int i = 0; i < 4; ++i) {  // byte j: weight j in the low nibble, weight j + 16 in the high one
            const std::uint32_t v = raw[i], s = v & 0x77777777u, up = v << 4;
            std::uint32_t p[2];
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const std::uint32_t mask = iq::detail::prmt(up, v, h ? 0xFBEAu : 0xD9C8u);  // 0xFF where bit 3 of the nibble is set
                p[h] = (__byte_perm(level[0], level[1], s >> (16 * h)) & ~mask) | (__byte_perm(level[2], level[3], s >> (16 * h)) & mask);
            }
            d.w[i] = __byte_perm(p[0], p[1], 0x6420);
            d.w[i + 4] = __byte_perm(p[0], p[1], 0x7531);
        }
        const std::uint32_t high = r.h.x >> (16 + 2 * q), low = r.h.y >> (4 * q);  // h.x: d and the high scale bits, h.y: eight low nibbles
        d.k0 = d.k1 = static_cast<int>((low & 15u) | (high & 3u) << 4) - 32;
        return d;
    }
    static __device__ __forceinline__ std::uint32_t half(const Raw& r) { return r.h.x & 0xFFFFu; }
};
struct IQ1_S {
    static constexpr int kBytes = 50, kTable = 4 * iq1::kCodes;
    static constexpr bool kTwoScales = false;
    struct Raw { Four code; std::uint32_t h, d; };
    static __device__ __forceinline__ Raw load(const std::uint8_t* p, int q, int odd) { return {load_four(p + 2 + 4 * q, odd), load16(p + 34 + 2 * q), load16(p)}; }
    static __device__ __forceinline__ Decoded decode(const Raw& r, int, int odd, const std::uint32_t* tab, const std::uint32_t* level) {
        const std::uint32_t code = join(r.code.a, r.code.b, odd), flip = r.h >> 15 ? kOther : 0u;
        Decoded d;
#pragma unroll
        for (int c = 0; c < 4; ++c) pick8(d.w + 2 * c, tab[(code >> (8 * c) & 255u) | (r.h >> (3 * c) & 7u) << 8] ^ flip, level);
        d.k0 = d.k1 = static_cast<int>(2 * (r.h >> 12 & 7u) + 1);
        return d;
    }
    static __device__ __forceinline__ std::uint32_t half(const Raw& r) { return r.d; }
};
struct IQ1_M {
    static constexpr int kBytes = 56, kTable = 4 * iq1::kCodes;
    static constexpr bool kTwoScales = true;
    struct Raw { std::uint32_t code, n; uint2 u; };
    static __device__ __forceinline__ Raw load(const std::uint8_t* p, int q, int) { return {load32(p + 4 * q), load16(p + 32 + 2 * q), __ldcs(reinterpret_cast<const uint2*>(p + 48))}; }
    static __device__ __forceinline__ Decoded decode(const Raw& r, int q, int, const std::uint32_t* tab, const std::uint32_t* level) {
        Decoded d;
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const std::uint32_t v = r.n >> (4 * c);
            pick8(d.w + 2 * c, tab[(r.code >> (8 * c) & 255u) | (v & 7u) << 8] ^ (v & 8u ? kOther : 0u), level);
        }
        const std::uint32_t u = (q & 4 ? r.u.y : r.u.x) >> ((q & 2 ? 16 : 0) + 6 * (q & 1));
        d.k0 = static_cast<int>(2 * (u & 7u) + 1);
        d.k1 = static_cast<int>(2 * (u >> 3 & 7u) + 1);
        return d;
    }
    static __device__ __forceinline__ std::uint32_t half(const Raw& r) { return (r.u.x >> 12 & 0xFu) | (r.u.x >> 24 & 0xF0u) | (r.u.y >> 4 & 0xF00u) | (r.u.y >> 16 & 0xF000u); }
};

inline const void* x_pointer(const ActF32& x) { return x.x; }
inline const void* x_pointer(const ActQ81& x) { return reinterpret_cast<std::uintptr_t>(x.meta) & 15u ? nullptr : x.q; }
inline const void* x_pointer(const ActQ16& x) { return reinterpret_cast<std::uintptr_t>(x.meta) & 15u ? nullptr : x.q; }

template <class Act> struct Args {
    const std::uint8_t* weights;
    Act x;
    const std::uint32_t* table;
    float* y;
    std::uint32_t level[4];
    float unit;
    int N, K, units;  // units: K / 32
    int groups;       // row groups of R rows
    int log2_split;
    bool trigger_first, loads_first;
};
constexpr int kMaxWarps = 32;

// The next kernel may start when the last warp of every block has triggered. Two orders for this warp, both safe, chosen by Config::loads_first:
//   false  it waits, fences and triggers before anything else. Its fence has nothing to wait for, but it starts its own weight loads later than the others.
//   true   it starts its loads like every warp; its fence then waits for them.
// Which one is faster depends on card and shape (dev_burst.cu), so it is a measured setting. Returns true for this warp.
template <class Act>
__device__ __forceinline__ bool trigger_early_or_first(const Args<Act>& a) {
    if (a.trigger_first) {
        pdl_trigger();
        return false;
    }
    const bool triggers = threadIdx.x + 32 >= blockDim.x;
    if (triggers && !a.loads_first) pdl_wait_fence_trigger();
    return triggers;
}
// Copies the codebook to shared memory; the warp that triggers takes no part unless it is alone. Ends with a barrier.
template <class F>
__device__ __forceinline__ void copy_book(std::uint32_t* to, const std::uint32_t* from) {
    const int threads = blockDim.x > 32 ? blockDim.x - 32 : 32;
#pragma unroll 1
    for (int i = static_cast<int>(threadIdx.x) < threads ? static_cast<int>(threadIdx.x) : F::kTable / 16; i < F::kTable / 16; i += threads) reinterpret_cast<uint4*>(to)[i] = reinterpret_cast<const uint4*>(from)[i];
    if (F::kTable) __syncthreads();
}

// acc[r] += (32 weights of row r) * (activations 32 b .. 32 b + 31), for the unit b that this lane holds
template <class F, class Act, int R>
__device__ __forceinline__ void add_chunk(const Args<Act>& a, const typename F::Raw (&raw)[R], const int (&odd)[R], int b, bool live, const std::uint32_t* tab, const std::uint32_t* level, float (&acc)[R]) {
    constexpr bool kFloat = std::is_same<Act, ActF32>::value, kQ16 = std::is_same<Act, ActQ16>::value;
    const int q = b & 7;
    if constexpr (kFloat) {
        Decoded d[R];
        float k0[R], k1[R];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            d[r] = F::decode(raw[r], q, odd[r], tab, level);
            const float s = live ? __fmul_rn(q4::half_bits(F::half(raw[r])), a.unit) : 0.0f;
            k0[r] = s * small_int_to_float(d[r].k0);
            k1[r] = F::kTwoScales ? s * small_int_to_float(d[r].k1) : k0[r];
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float4 x = *reinterpret_cast<const float4*>(a.x.x + 32 * b + 4 * i);
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const std::uint32_t u = d[r].w[i] ^ 0x80808080u;  // the signed bytes plus 128
                float w[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) w[j] = (__uint_as_float(__byte_perm(u, kRoundBiasBits, 0x7650u + static_cast<unsigned>(j))) - (kRoundBias + 128.0f)) * (i < 4 ? k0[r] : k1[r]);
                acc[r] = fmaf(w[3], x.w, fmaf(w[2], x.z, fmaf(w[1], x.y, fmaf(w[0], x.x, acc[r]))));
            }
        }
    } else if constexpr (kQ16) {
        std::uint32_t x[16];  // two activations each
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint4 v = *reinterpret_cast<const uint4*>(a.x.q + 32 * b + 8 * i);
            x[4 * i] = v.x; x[4 * i + 1] = v.y; x[4 * i + 2] = v.z; x[4 * i + 3] = v.w;
        }
        const float xs = live ? a.x.meta[b].scale * a.unit : 0.0f;
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const Decoded d = F::decode(raw[r], q, odd[r], tab, level);
            int s[2] = {0, 0};
#pragma unroll
            for (int i = 0; i < 8; ++i) s[i >> 2] = dp2a_hi_ss(x[2 * i + 1], d.w[i], dp2a_lo_ss(x[2 * i], d.w[i], s[i >> 2]));
            // k * sum stays below 2^31 with the levels of IQ1 to IQ3 (at most 63 * 32767 * 32 * 31), but not with those of IQ4_XS
            float v;
            if constexpr (std::is_same<F, IQ4_XS>::value) v = small_int_to_float(d.k0) * static_cast<float>(s[0] + s[1]);
            else v = static_cast<float>(F::kTwoScales ? d.k0 * s[0] + d.k1 * s[1] : d.k0 * (s[0] + s[1]));
            acc[r] = fmaf(xs * q4::half_bits(F::half(raw[r])), v, acc[r]);
        }
    } else {
        const uint4 xa = *reinterpret_cast<const uint4*>(a.x.q + 32 * b), xb = *reinterpret_cast<const uint4*>(a.x.q + 32 * b + 16);
        const float xs = live ? a.x.meta[b].scale * a.unit : 0.0f;
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const Decoded d = F::decode(raw[r], q, odd[r], tab, level);
            const int i0 = dp4a_ss(d.w[3], xa.w, dp4a_ss(d.w[2], xa.z, dp4a_ss(d.w[1], xa.y, dp4a_ss(d.w[0], xa.x, 0))));
            const int i1 = dp4a_ss(d.w[7], xb.w, dp4a_ss(d.w[6], xb.z, dp4a_ss(d.w[5], xb.y, dp4a_ss(d.w[4], xb.x, F::kTwoScales ? 0 : i0))));
            const int v = F::kTwoScales ? d.k0 * i0 + d.k1 * i1 : d.k0 * i1;
            acc[r] = fmaf(xs * q4::half_bits(F::half(raw[r])), static_cast<float>(v), acc[r]);
        }
    }
}

template <class F, class Act, int R, bool kSplit>
__device__ __forceinline__ void iqd_rows_body(const Args<Act>& a) {
    __shared__ __align__(16) std::uint32_t s_table[F::kTable ? F::kTable / 4 : 4];
    __shared__ float s_part[kSplit ? kMaxWarps : 1][R];
    const bool triggers = trigger_early_or_first(a);
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    // Team t of all teams of the grid takes row groups t, t + teams, ...; each of its warps takes one slice of the chunks.
    const int team_warp = kSplit ? warp & ((1 << a.log2_split) - 1) : 0, teams_here = static_cast<int>(blockDim.x >> 5) >> a.log2_split;
    const int team = static_cast<int>(blockIdx.x) + static_cast<int>(gridDim.x) * (warp >> a.log2_split), stride = static_cast<int>(gridDim.x) * teams_here;
    const int chunks = (a.units + 31) >> 5, lo = kSplit ? chunks * team_warp >> a.log2_split : 0, hi = kSplit ? chunks * (team_warp + 1) >> a.log2_split : chunks;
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

    Raw now[R], ahead[R];
    int g = team, c = lo;
    const bool busy = g < a.groups && lo < hi;
    if (busy) stage(now, g, c);  // on its way while the kernel in front finishes
    copy_book<F>(s_table, a.table);
    if (!triggers) pdl_wait();
    else if (a.loads_first) pdl_wait_fence_trigger();

    const std::uint32_t level[4] = {a.level[0], a.level[1], a.level[2], a.level[3]};
    float acc[R];
#pragma unroll
    for (int r = 0; r < R; ++r) acc[r] = 0.0f;
    if (busy) {
#pragma unroll 1
        for (;;) {
            const bool done = c + 1 >= hi;
            const int next_c = done ? lo : c + 1, next_g = done ? g + stride : g;
            const bool more = next_g < a.groups && !(kSplit && done);
            if (more) stage(ahead, next_g, next_c);
            bool live;
            const int b = unit_of(c, live);
            int odd[R];
#pragma unroll
            for (int r = 0; r < R; ++r) odd[r] = odd_of(min(g * R + r, a.N - 1), b);
            add_chunk<F, Act, R>(a, now, odd, b, live, s_table, level, acc);
            if (done) {
                q4::fold<R, 32>(acc, lane);
                if (lane < R) {
                    const int o = q4::fold_first<R, 32>(lane);
                    if constexpr (kSplit) s_part[warp][o] = acc[0];
                    else if (g * R + o < a.N) a.y[g * R + o] = acc[0];
                }
#pragma unroll
                for (int r = 0; r < R; ++r) acc[r] = 0.0f;
            }
            if (!more) break;
#pragma unroll
            for (int r = 0; r < R; ++r) now[r] = ahead[r];
            c = next_c;
            g = next_g;
        }
    }
    if constexpr (kSplit) {  // every team had one row group: add its slices
        __syncthreads();
        if (team_warp == 0 && lane < R && team < a.groups && team * R + lane < a.N) {
            float v = 0.0f;
#pragma unroll 1
            for (int s = 0; s < 1 << a.log2_split; ++s) v += s_part[warp + s][lane];
            a.y[team * R + lane] = v;
        }
    }
}

template <class F, class Act, int R, bool kSplit>
__global__ __launch_bounds__(512) void iqd_rows(const Args<Act> a) { iqd_rows_body<F, Act, R, kSplit>(a); }
// At most 64 registers, for cards with few SMs.
template <class F, class Act, int R, bool kSplit>
__global__ __maxnreg__(64) void iqd_rows_small(const Args<Act> a) { iqd_rows_body<F, Act, R, kSplit>(a); }

// For matrices that fit into the registers of the card: every warp owns R rows and loads all of them before it waits for x. The rows of iqd_rows ask for
// their second and every later chunk only after the wait, and each of these requests costs a DRAM latency.
template <class F, class Act, int R, int kChunks>
__global__ __launch_bounds__(512) void iqd_burst(const Args<Act> a) {
    __shared__ __align__(16) std::uint32_t s_table[F::kTable ? F::kTable / 4 : 4];
    const bool triggers = trigger_early_or_first(a);
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = static_cast<int>(blockIdx.x * (blockDim.x >> 5)) + warp;
    const std::size_t row_bytes = static_cast<std::size_t>((a.units >> 3) * F::kBytes);
    const std::uint32_t base_low = static_cast<std::uint32_t>(reinterpret_cast<std::uintptr_t>(a.weights));
    const bool busy = g < a.groups;
    typename F::Raw raw[kChunks][R];
    int unit[kChunks], odd[kChunks][R];
    bool live[kChunks];
#pragma unroll
    for (int c = 0; c < kChunks; ++c) {
        const int b = 32 * c + lane;
        live[c] = b < a.units;
        unit[c] = live[c] ? b : 0;
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const int row = min(g * R + r, a.N - 1);
            odd[c][r] = static_cast<int>((base_low + static_cast<std::uint32_t>(row) * static_cast<std::uint32_t>(row_bytes) + static_cast<std::uint32_t>((unit[c] >> 3) * F::kBytes) + 2u) & 2u);
            if (busy) raw[c][r] = F::load(a.weights + static_cast<std::size_t>(row) * row_bytes + (unit[c] >> 3) * F::kBytes, unit[c] & 7, odd[c][r]);
        }
    }
    copy_book<F>(s_table, a.table);
    if (!triggers) pdl_wait();
    else if (a.loads_first) pdl_wait_fence_trigger();
    if (!busy) return;
    const std::uint32_t level[4] = {a.level[0], a.level[1], a.level[2], a.level[3]};
    float acc[R];
#pragma unroll
    for (int r = 0; r < R; ++r) acc[r] = 0.0f;
#pragma unroll
    for (int c = 0; c < kChunks; ++c) add_chunk<F, Act, R>(a, raw[c], odd[c], unit[c], live[c], s_table, level, acc);
    q4::fold<R, 32>(acc, lane);
    if (lane < R) {
        const int row = g * R + q4::fold_first<R, 32>(lane);
        if (row < a.N) a.y[row] = acc[0];
    }
}
}  // namespace detail

struct Config {
    int rows = 2;       // R: rows a warp works on at the same time: 1, 2, 4
    int split = 1;      // warps that share a row group: 1, 2, 4, 8. With more than 1 every team of warps works on one row group only
    int warps = 8;      // per CTA, 1..16
    // burst and early_trigger: the next kernel starts only when every block of this one has started. If the blocks do not all fit on the card at once (RTX 5070: 3072 rows), that
    // is after the wait of the first ones, and a later kernel that reads without waiting goes unnoticed; with 384 rows the same mistake showed in every run. So a chain that
    // runs without errors on a small card is no proof that its early triggers are allowed. On small cards default_config() takes burst only where it gained at least 2%.
    bool burst = false; // all weights are loaded before the wait: for matrices with at most about 48 * sm_count row groups. rows 1 or 2; split, ctas: no effect
    int ctas = 0;       // split = 1: grid size, a multiple of the SM count. Otherwise the grid follows from the number of rows
    bool loads_first = false;  // order in the warp that triggers, see trigger_early_or_first()
    bool early_trigger = false;  // only with the rule for later kernels under PDL at the top
    bool small = false;          // the builds with at most 64 registers per thread: rows 1 or 2, integer x, no burst. Anything else is refused, never replaced by a larger build
    bool exact_shape = false;
};
template <class Act> using KernelFn = void (*)(detail::Args<Act>);

template <Format F> struct DecoderOf;
template <> struct DecoderOf<Format::kIQ1_S> { using type = detail::IQ1_S; };
template <> struct DecoderOf<Format::kIQ1_M> { using type = detail::IQ1_M; };
template <> struct DecoderOf<Format::kIQ2_XXS> { using type = detail::IQ2_XXS; };
template <> struct DecoderOf<Format::kIQ2_XS> { using type = detail::IQ2_XS; };
template <> struct DecoderOf<Format::kIQ2_S> { using type = detail::IQ2_S; };
template <> struct DecoderOf<Format::kIQ3_XXS> { using type = detail::IQ3_XXS; };
template <> struct DecoderOf<Format::kIQ3_S> { using type = detail::IQ3_S; };
template <> struct DecoderOf<Format::kIQ4_XS> { using type = detail::IQ4_XS; };

// The compiled instances. ActF32 has the row kernel without split only (rows 1, 2): with split or burst some formats would spill.
template <class D, class Act>
inline KernelFn<Act> small_two() {  // IQ3_S with 16-bit x would spill 4 bytes
    if constexpr (std::is_same<D, detail::IQ3_S>::value && std::is_same<Act, ActQ16>::value) return nullptr;
    else return detail::iqd_rows_small<D, Act, 2, true>;
}
template <Format F, class Act>
inline KernelFn<Act> kernel_as(int rows, bool split, bool small = false) {
    using D = typename DecoderOf<F>::type;
    if (small) {
        if constexpr (std::is_same<Act, ActF32>::value) return nullptr;
        else return rows == 1 ? (split ? detail::iqd_rows_small<D, Act, 1, true> : detail::iqd_rows_small<D, Act, 1, false>) : rows == 2 ? (split ? small_two<D, Act>() : detail::iqd_rows_small<D, Act, 2, false>) : nullptr;
    }
    if constexpr (std::is_same<Act, ActF32>::value) {
        return split ? nullptr : rows == 1 ? detail::iqd_rows<D, Act, 1, false> : rows == 2 ? detail::iqd_rows<D, Act, 2, false> : nullptr;
    } else {
        if (rows == 1) return split ? detail::iqd_rows<D, Act, 1, true> : detail::iqd_rows<D, Act, 1, false>;
        if (rows == 2) return split ? detail::iqd_rows<D, Act, 2, true> : detail::iqd_rows<D, Act, 2, false>;
        return rows != 4 ? nullptr : split ? detail::iqd_rows<D, Act, 4, true> : detail::iqd_rows<D, Act, 4, false>;
    }
}

constexpr int kMaxChunks = 4;  // burst: K up to 4096
template <Format F, class Act>
inline KernelFn<Act> burst_as(int rows, int chunks) {
    using D = typename DecoderOf<F>::type;
    if constexpr (std::is_same<Act, ActF32>::value) return nullptr;
    else if (rows == 1) return chunks == 1 ? detail::iqd_burst<D, Act, 1, 1> : chunks == 2 ? detail::iqd_burst<D, Act, 1, 2> : chunks == 3 ? detail::iqd_burst<D, Act, 1, 3> : chunks == 4 ? detail::iqd_burst<D, Act, 1, 4> : nullptr;
    else if (rows == 2) return chunks == 1 ? detail::iqd_burst<D, Act, 2, 1> : chunks == 2 ? detail::iqd_burst<D, Act, 2, 2> : chunks == 3 ? detail::iqd_burst<D, Act, 2, 3> : nullptr;
    else return nullptr;
}

// Returns cudaErrorInvalidValue, and launches nothing, for anything but one matrix with M = 1, and for a bad configuration or alignment.
template <Format F, class Act>
inline cudaError_t launch_as(const GroupedGemv<Act>& g, const Book& book, const Config& c, cudaStream_t stream, bool pdl) {
    const auto bad = [](const void* p) { return p == nullptr || (reinterpret_cast<std::uintptr_t>(p) & 15u) != 0; };
    const KernelFn<Act> kernel = c.burst ? (c.small ? nullptr : burst_as<F, Act>(c.rows, (g.K + 1023) / 1024)) : kernel_as<F, Act>(c.rows, c.split > 1, c.small);
    if (!kernel || g.M != 1 || g.sum || bad(g.dense) || bad(detail::x_pointer(g.x)) || !g.y || g.N < 1 || g.K < 256 || g.K % 256 != 0 || c.warps < 1 || c.warps > 16 || c.split < 1 ||
        c.warps % c.split != 0 || (DecoderOf<F>::type::kTable > 0 && !book.table)) {
        return cudaErrorInvalidValue;
    }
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
    if ((1 << a.log2_split) != c.split || c.split > (a.units + 31) / 32) return cudaErrorInvalidValue;
    a.trigger_first = c.early_trigger || !pdl;
    a.loads_first = c.loads_first;
    const int teams = c.warps / c.split, most = (a.groups + teams - 1) / teams;
    const int grid = c.burst ? (a.groups + c.warps - 1) / c.warps : c.split > 1 ? most : c.ctas < 1 ? 0 : c.ctas < most ? c.ctas : most;
    if (grid < 1) return cudaErrorInvalidValue;
    return sm120_v3::launch(kernel, dim3(static_cast<unsigned>(grid)), dim3(static_cast<unsigned>(32 * c.warps)), 0, stream, pdl, a);
}

// Measured on an RTX 5090 (170 SMs) and an RTX 5070 (48 SMs), linked launches, safe trigger (test_bench.cu). exact_shape is true for these shapes on cards with these SM
// counts. Everything else gets the setting of the measured shape with the most similar number of weights, from the RTX 5090 for 100 SMs and more, else from the RTX 5070.
struct Measured {
    Format format;
    bool q16, big;  // ActQ16 or ActQ81; RTX 5090 or RTX 5070
    int N, K;
    unsigned char rows, split, warps, per_sm;
    bool burst, loads_first;
};
inline constexpr Measured kMeasured[] = {
    // ---- written by make_defaults.py: iqd ----
    {Format::kIQ1_M, true, true, 9216, 3072, 2, 1, 16, 2, false, true},
    {Format::kIQ1_M, true, true, 4608, 3072, 2, 1, 16, 0, true, false},
    {Format::kIQ1_M, true, true, 1536, 3072, 2, 1, 8, 0, true, false},
    {Format::kIQ1_M, true, false, 9216, 3072, 4, 1, 16, 1, false, false},
    {Format::kIQ1_M, true, false, 4608, 3072, 4, 1, 8, 6, false, true},
    {Format::kIQ1_M, true, false, 1536, 3072, 2, 1, 16, 0, true, false},
    {Format::kIQ1_M, false, true, 9216, 3072, 4, 2, 16, 0, false, true},
    {Format::kIQ1_M, false, true, 4608, 3072, 2, 1, 8, 0, true, false},
    {Format::kIQ1_M, false, true, 1536, 3072, 2, 1, 8, 0, true, false},
    {Format::kIQ1_M, false, false, 9216, 3072, 2, 1, 16, 2, false, true},
    {Format::kIQ1_M, false, false, 4608, 3072, 1, 1, 16, 2, false, true},
    {Format::kIQ1_M, false, false, 1536, 3072, 2, 1, 8, 0, true, false},
    {Format::kIQ1_S, true, true, 3072, 3072, 2, 1, 16, 1, false, true},
    {Format::kIQ1_S, true, false, 3072, 3072, 4, 1, 8, 2, false, true},
    {Format::kIQ1_S, false, true, 3072, 3072, 2, 2, 8, 0, false, false},
    {Format::kIQ1_S, false, false, 3072, 3072, 2, 1, 16, 2, false, false},
    {Format::kIQ2_S, true, true, 9216, 3072, 4, 1, 4, 8, false, true},
    {Format::kIQ2_S, true, true, 4608, 3072, 4, 2, 4, 0, false, false},
    {Format::kIQ2_S, true, true, 3072, 4096, 4, 2, 8, 0, false, true},
    {Format::kIQ2_S, true, true, 3072, 3072, 4, 2, 8, 0, false, false},
    {Format::kIQ2_S, true, true, 3072, 1536, 4, 2, 8, 0, false, false},
    {Format::kIQ2_S, true, true, 1536, 3072, 4, 2, 8, 0, false, true},
    {Format::kIQ2_S, true, false, 9216, 3072, 4, 1, 8, 2, false, true},
    {Format::kIQ2_S, true, false, 4608, 3072, 4, 1, 8, 2, false, true},
    {Format::kIQ2_S, true, false, 3072, 4096, 4, 1, 8, 2, false, true},
    {Format::kIQ2_S, true, false, 3072, 3072, 4, 1, 8, 2, false, true},
    {Format::kIQ2_S, true, false, 3072, 1536, 4, 1, 8, 4, false, true},
    {Format::kIQ2_S, true, false, 1536, 3072, 4, 2, 4, 0, false, false},
    {Format::kIQ2_S, false, true, 9216, 3072, 2, 1, 16, 2, false, false},
    {Format::kIQ2_S, false, true, 4608, 3072, 2, 2, 4, 0, false, false},
    {Format::kIQ2_S, false, true, 3072, 4096, 1, 1, 16, 0, true, false},
    {Format::kIQ2_S, false, true, 3072, 3072, 1, 1, 16, 0, true, false},
    {Format::kIQ2_S, false, true, 3072, 1536, 2, 1, 16, 0, true, false},
    {Format::kIQ2_S, false, true, 1536, 3072, 2, 1, 8, 0, true, false},
    {Format::kIQ2_S, false, false, 9216, 3072, 2, 1, 16, 2, false, true},
    {Format::kIQ2_S, false, false, 4608, 3072, 2, 1, 16, 2, false, false},
    {Format::kIQ2_S, false, false, 3072, 4096, 2, 1, 8, 6, false, false},
    {Format::kIQ2_S, false, false, 3072, 3072, 2, 1, 8, 6, false, false},
    {Format::kIQ2_S, false, false, 3072, 1536, 2, 1, 8, 6, false, true},
    {Format::kIQ2_S, false, false, 1536, 3072, 2, 1, 8, 2, false, true},
    {Format::kIQ2_XS, true, true, 9216, 3072, 4, 1, 8, 2, false, true},
    {Format::kIQ2_XS, true, true, 3072, 4096, 4, 2, 8, 0, false, true},
    {Format::kIQ2_XS, true, true, 3072, 3072, 4, 2, 8, 0, false, false},
    {Format::kIQ2_XS, true, true, 1536, 3072, 2, 2, 16, 0, false, true},
    {Format::kIQ2_XS, true, false, 9216, 3072, 4, 1, 8, 2, false, true},
    {Format::kIQ2_XS, true, false, 3072, 4096, 4, 1, 8, 4, false, true},
    {Format::kIQ2_XS, true, false, 3072, 3072, 4, 1, 8, 2, false, true},
    {Format::kIQ2_XS, true, false, 1536, 3072, 2, 1, 8, 0, true, false},
    {Format::kIQ2_XS, false, true, 9216, 3072, 2, 1, 8, 6, false, true},
    {Format::kIQ2_XS, false, true, 3072, 4096, 1, 1, 16, 0, true, false},
    {Format::kIQ2_XS, false, true, 3072, 3072, 1, 1, 4, 0, true, false},
    {Format::kIQ2_XS, false, true, 1536, 3072, 2, 1, 8, 0, true, false},
    {Format::kIQ2_XS, false, false, 9216, 3072, 2, 1, 8, 4, false, true},
    {Format::kIQ2_XS, false, false, 3072, 4096, 2, 1, 8, 4, false, true},
    {Format::kIQ2_XS, false, false, 3072, 3072, 2, 1, 4, 8, false, true},
    {Format::kIQ2_XS, false, false, 1536, 3072, 2, 1, 4, 0, true, false},
    {Format::kIQ2_XXS, true, true, 9216, 3072, 4, 1, 16, 2, false, true},
    {Format::kIQ2_XXS, true, true, 4608, 3072, 4, 2, 8, 0, false, false},
    {Format::kIQ2_XXS, true, true, 4096, 3072, 4, 2, 8, 0, false, true},
    {Format::kIQ2_XXS, true, true, 3072, 3072, 4, 2, 8, 0, false, true},
    {Format::kIQ2_XXS, true, true, 1536, 3072, 2, 2, 16, 0, false, true},
    {Format::kIQ2_XXS, true, false, 9216, 3072, 4, 1, 4, 6, false, true},
    {Format::kIQ2_XXS, true, false, 4608, 3072, 4, 1, 4, 6, false, true},
    {Format::kIQ2_XXS, true, false, 4096, 3072, 4, 1, 4, 6, false, true},
    {Format::kIQ2_XXS, true, false, 3072, 3072, 4, 1, 16, 1, false, true},
    {Format::kIQ2_XXS, true, false, 1536, 3072, 4, 2, 4, 0, false, true},
    {Format::kIQ2_XXS, false, true, 9216, 3072, 2, 1, 16, 2, false, true},
    {Format::kIQ2_XXS, false, true, 4608, 3072, 2, 1, 4, 0, true, false},
    {Format::kIQ2_XXS, false, true, 4096, 3072, 2, 1, 8, 0, true, false},
    {Format::kIQ2_XXS, false, true, 3072, 3072, 1, 1, 8, 0, true, false},
    {Format::kIQ2_XXS, false, true, 1536, 3072, 2, 1, 8, 0, true, false},
    {Format::kIQ2_XXS, false, false, 9216, 3072, 2, 1, 16, 2, false, false},
    {Format::kIQ2_XXS, false, false, 4608, 3072, 2, 1, 16, 2, false, false},
    {Format::kIQ2_XXS, false, false, 4096, 3072, 2, 1, 16, 2, false, false},
    {Format::kIQ2_XXS, false, false, 3072, 3072, 2, 1, 8, 4, false, true},
    {Format::kIQ2_XXS, false, false, 1536, 3072, 2, 1, 4, 0, true, false},
    {Format::kIQ3_S, true, true, 262144, 3072, 2, 1, 4, 4, false, false},
    {Format::kIQ3_S, true, true, 9216, 3072, 4, 1, 4, 6, false, true},
    {Format::kIQ3_S, true, true, 4608, 3072, 4, 2, 4, 0, false, false},
    {Format::kIQ3_S, true, true, 3072, 4096, 4, 2, 4, 0, false, true},
    {Format::kIQ3_S, true, true, 4096, 3072, 4, 2, 4, 0, false, false},
    {Format::kIQ3_S, true, true, 3072, 3072, 4, 2, 8, 0, false, true},
    {Format::kIQ3_S, true, true, 3072, 1536, 4, 2, 8, 0, false, false},
    {Format::kIQ3_S, true, true, 1536, 3072, 4, 2, 8, 0, false, true},
    {Format::kIQ3_S, true, false, 262144, 3072, 4, 1, 8, 6, false, true},
    {Format::kIQ3_S, true, false, 9216, 3072, 4, 1, 4, 4, false, true},
    {Format::kIQ3_S, true, false, 4608, 3072, 4, 1, 4, 4, false, true},
    {Format::kIQ3_S, true, false, 3072, 4096, 4, 1, 4, 8, false, true},
    {Format::kIQ3_S, true, false, 4096, 3072, 4, 1, 4, 4, false, true},
    {Format::kIQ3_S, true, false, 3072, 3072, 4, 1, 4, 4, false, true},
    {Format::kIQ3_S, true, false, 3072, 1536, 4, 1, 8, 2, false, true},
    {Format::kIQ3_S, true, false, 1536, 3072, 2, 1, 8, 2, false, true},
    {Format::kIQ3_S, false, true, 262144, 3072, 4, 2, 4, 0, false, false},
    {Format::kIQ3_S, false, true, 9216, 3072, 2, 1, 8, 4, false, true},
    {Format::kIQ3_S, false, true, 4608, 3072, 4, 2, 8, 0, false, false},
    {Format::kIQ3_S, false, true, 3072, 4096, 1, 1, 8, 0, true, false},
    {Format::kIQ3_S, false, true, 4096, 3072, 4, 2, 8, 0, false, false},
    {Format::kIQ3_S, false, true, 3072, 3072, 1, 1, 16, 0, true, false},
    {Format::kIQ3_S, false, true, 3072, 1536, 1, 1, 16, 0, true, false},
    {Format::kIQ3_S, false, true, 1536, 3072, 1, 2, 8, 0, false, true},
    {Format::kIQ3_S, false, false, 262144, 3072, 2, 1, 16, 2, false, true},
    {Format::kIQ3_S, false, false, 9216, 3072, 2, 1, 16, 2, false, true},
    {Format::kIQ3_S, false, false, 4608, 3072, 2, 1, 16, 2, false, true},
    {Format::kIQ3_S, false, false, 3072, 4096, 2, 1, 8, 4, false, true},
    {Format::kIQ3_S, false, false, 4096, 3072, 2, 1, 16, 2, false, true},
    {Format::kIQ3_S, false, false, 3072, 3072, 2, 1, 8, 6, false, true},
    {Format::kIQ3_S, false, false, 1536, 3072, 2, 1, 4, 0, true, false},
    {Format::kIQ3_XXS, true, true, 9216, 3072, 4, 1, 8, 2, false, true},
    {Format::kIQ3_XXS, true, true, 4608, 3072, 2, 2, 4, 0, false, false},
    {Format::kIQ3_XXS, true, true, 4096, 3072, 4, 2, 4, 0, false, false},
    {Format::kIQ3_XXS, true, true, 3072, 4096, 4, 2, 4, 0, false, true},
    {Format::kIQ3_XXS, true, true, 3072, 3072, 2, 2, 8, 0, false, true},
    {Format::kIQ3_XXS, true, true, 3072, 1536, 4, 2, 8, 0, false, false},
    {Format::kIQ3_XXS, true, true, 1536, 3072, 2, 2, 16, 0, false, false},
    {Format::kIQ3_XXS, true, false, 9216, 3072, 4, 1, 4, 4, false, true},
    {Format::kIQ3_XXS, true, false, 4608, 3072, 4, 1, 4, 4, false, true},
    {Format::kIQ3_XXS, true, false, 4096, 3072, 4, 1, 4, 4, false, true},
    {Format::kIQ3_XXS, true, false, 3072, 4096, 4, 1, 4, 4, false, true},
    {Format::kIQ3_XXS, true, false, 3072, 3072, 4, 1, 4, 4, false, true},
    {Format::kIQ3_XXS, true, false, 3072, 1536, 2, 1, 2, 0, true, false},
    {Format::kIQ3_XXS, true, false, 1536, 3072, 4, 2, 4, 0, false, true},
    {Format::kIQ3_XXS, false, true, 9216, 3072, 4, 1, 8, 2, false, true},
    {Format::kIQ3_XXS, false, true, 4608, 3072, 1, 1, 8, 0, true, false},
    {Format::kIQ3_XXS, false, true, 4096, 3072, 2, 2, 4, 0, false, false},
    {Format::kIQ3_XXS, false, true, 3072, 4096, 1, 1, 16, 0, true, false},
    {Format::kIQ3_XXS, false, true, 3072, 3072, 1, 1, 8, 0, true, false},
    {Format::kIQ3_XXS, false, true, 3072, 1536, 1, 1, 4, 0, true, false},
    {Format::kIQ3_XXS, false, true, 1536, 3072, 2, 1, 8, 0, true, false},
    {Format::kIQ3_XXS, false, false, 9216, 3072, 2, 1, 16, 2, false, true},
    {Format::kIQ3_XXS, false, false, 4608, 3072, 2, 1, 16, 2, false, false},
    {Format::kIQ3_XXS, false, false, 4096, 3072, 1, 1, 8, 6, false, true},
    {Format::kIQ3_XXS, false, false, 3072, 4096, 2, 1, 8, 6, false, true},
    {Format::kIQ3_XXS, false, false, 3072, 3072, 2, 1, 8, 4, false, true},
    {Format::kIQ3_XXS, false, false, 3072, 1536, 4, 1, 4, 6, false, true},
    {Format::kIQ3_XXS, false, false, 1536, 3072, 2, 1, 4, 0, true, false},
    {Format::kIQ4_XS, true, true, 12288, 2048, 2, 1, 4, 6, false, false},
    {Format::kIQ4_XS, true, true, 8192, 2048, 2, 1, 16, 2, false, false},
    {Format::kIQ4_XS, true, true, 2048, 4096, 2, 4, 4, 0, false, false},
    {Format::kIQ4_XS, true, false, 12288, 2048, 2, 1, 16, 2, false, false},
    {Format::kIQ4_XS, true, false, 8192, 2048, 2, 1, 16, 2, false, false},
    {Format::kIQ4_XS, true, false, 2048, 4096, 4, 2, 8, 0, false, true},
    {Format::kIQ4_XS, false, true, 8192, 2048, 4, 1, 16, 2, false, false},
    {Format::kIQ4_XS, false, true, 2048, 4096, 2, 4, 4, 0, false, false},
    {Format::kIQ4_XS, false, false, 12288, 2048, 2, 1, 16, 2, false, false},
    {Format::kIQ4_XS, false, false, 8192, 2048, 2, 1, 16, 2, false, false},
    {Format::kIQ4_XS, false, false, 2048, 4096, 1, 1, 8, 6, false, false},
    // ---- end: iqd ----
};
// The best setting with at most 64 registers per thread, measured on the RTX 5070 in the same run as the best larger one. wins: the larger one is less than 2% faster, and
// the setting in kMeasured needs more than 64; then default_config() returns this one on cards with fewer than 60 SMs.
struct Small {
    Format format;
    bool q16;
    int N, K;
    unsigned char rows, split, warps, per_sm;
    bool burst, loads_first;
    bool wins;
};
inline constexpr Small kSmall[] = {
    // ---- written by make_defaults.py: iqd small ----
    {Format::kIQ1_M, true, 9216, 3072, 2, 1, 16, 2, false, false, false},
    {Format::kIQ1_M, true, 4608, 3072, 2, 1, 16, 2, false, false, false},
    {Format::kIQ1_M, true, 1536, 3072, 2, 1, 16, 0, true, false, false},
    {Format::kIQ1_M, false, 4608, 3072, 1, 1, 16, 2, false, true, false},
    {Format::kIQ1_M, false, 1536, 3072, 2, 1, 16, 0, true, false, false},
    {Format::kIQ1_S, true, 3072, 3072, 2, 1, 16, 2, false, true, false},
    {Format::kIQ1_S, false, 3072, 3072, 2, 1, 16, 2, false, false, false},
    {Format::kIQ2_S, true, 9216, 3072, 2, 1, 8, 4, false, true, false},
    {Format::kIQ2_S, true, 4608, 3072, 2, 1, 16, 2, false, false, false},
    {Format::kIQ2_S, true, 3072, 4096, 2, 1, 8, 4, false, true, false},
    {Format::kIQ2_S, true, 3072, 3072, 2, 1, 8, 4, false, true, false},
    {Format::kIQ2_S, true, 3072, 1536, 2, 1, 8, 4, false, true, false},
    {Format::kIQ2_S, true, 1536, 3072, 2, 1, 8, 2, false, true, false},
    {Format::kIQ2_S, false, 9216, 3072, 2, 1, 16, 2, false, true, false},
    {Format::kIQ2_S, false, 4608, 3072, 2, 1, 8, 4, false, false, false},
    {Format::kIQ2_S, false, 3072, 4096, 2, 1, 8, 4, false, true, false},
    {Format::kIQ2_S, false, 3072, 3072, 2, 1, 8, 6, false, false, false},
    {Format::kIQ2_S, false, 3072, 1536, 2, 1, 8, 6, false, true, false},
    {Format::kIQ2_S, false, 1536, 3072, 2, 1, 8, 2, false, true, false},
    {Format::kIQ2_XS, true, 9216, 3072, 2, 1, 8, 4, false, true, false},
    {Format::kIQ2_XS, true, 3072, 4096, 2, 1, 8, 6, false, true, false},
    {Format::kIQ2_XS, true, 3072, 3072, 2, 1, 8, 6, false, true, false},
    {Format::kIQ2_XS, true, 1536, 3072, 2, 1, 8, 0, true, false, false},
    {Format::kIQ2_XS, false, 9216, 3072, 2, 1, 8, 4, false, true, false},
    {Format::kIQ2_XS, false, 3072, 4096, 2, 1, 8, 4, false, true, false},
    {Format::kIQ2_XS, false, 3072, 3072, 2, 1, 4, 8, false, true, false},
    {Format::kIQ2_XS, false, 1536, 3072, 2, 1, 4, 0, true, false, false},
    {Format::kIQ2_XXS, true, 9216, 3072, 2, 1, 16, 2, false, true, false},
    {Format::kIQ2_XXS, true, 4608, 3072, 2, 1, 16, 2, false, false, false},
    {Format::kIQ2_XXS, true, 4096, 3072, 2, 1, 8, 4, false, true, false},
    {Format::kIQ2_XXS, true, 3072, 3072, 2, 1, 8, 4, false, true, true},
    {Format::kIQ2_XXS, true, 1536, 3072, 2, 1, 4, 0, true, false, false},
    {Format::kIQ2_XXS, false, 9216, 3072, 2, 1, 16, 2, false, false, false},
    {Format::kIQ2_XXS, false, 4608, 3072, 2, 1, 16, 2, false, false, false},
    {Format::kIQ2_XXS, false, 4096, 3072, 2, 1, 16, 2, false, false, false},
    {Format::kIQ2_XXS, false, 3072, 3072, 2, 1, 8, 4, false, true, false},
    {Format::kIQ2_XXS, false, 1536, 3072, 2, 1, 4, 0, true, false, false},
    {Format::kIQ3_S, true, 262144, 3072, 2, 1, 16, 2, false, false, false},
    {Format::kIQ3_S, true, 9216, 3072, 2, 1, 8, 4, false, true, false},
    {Format::kIQ3_S, true, 4608, 3072, 2, 1, 8, 2, false, true, false},
    {Format::kIQ3_S, true, 3072, 4096, 2, 1, 8, 4, false, true, false},
    {Format::kIQ3_S, true, 4096, 3072, 2, 1, 16, 1, false, false, false},
    {Format::kIQ3_S, true, 3072, 3072, 2, 1, 8, 6, false, false, false},
    {Format::kIQ3_S, true, 3072, 1536, 2, 1, 8, 4, false, false, false},
    {Format::kIQ3_S, true, 1536, 3072, 2, 1, 8, 2, false, true, false},
    {Format::kIQ3_S, false, 262144, 3072, 2, 1, 16, 2, false, true, false},
    {Format::kIQ3_S, false, 9216, 3072, 2, 1, 16, 2, false, true, false},
    {Format::kIQ3_S, false, 4608, 3072, 2, 1, 16, 2, false, true, false},
    {Format::kIQ3_S, false, 3072, 4096, 2, 1, 8, 4, false, true, false},
    {Format::kIQ3_S, false, 4096, 3072, 2, 1, 16, 2, false, true, false},
    {Format::kIQ3_S, false, 3072, 3072, 2, 1, 8, 6, false, true, false},
    {Format::kIQ3_S, false, 1536, 3072, 2, 1, 8, 2, false, false, false},
    {Format::kIQ3_XXS, true, 9216, 3072, 2, 1, 8, 6, false, true, false},
    {Format::kIQ3_XXS, true, 4608, 3072, 2, 1, 8, 2, false, false, false},
    {Format::kIQ3_XXS, true, 4096, 3072, 2, 1, 8, 2, false, true, false},
    {Format::kIQ3_XXS, true, 3072, 4096, 2, 1, 8, 4, false, true, false},
    {Format::kIQ3_XXS, true, 3072, 3072, 2, 1, 8, 4, false, true, false},
    {Format::kIQ3_XXS, true, 3072, 1536, 2, 1, 2, 0, true, false, false},
    {Format::kIQ3_XXS, true, 1536, 3072, 2, 1, 4, 4, false, true, false},
    {Format::kIQ3_XXS, false, 9216, 3072, 2, 1, 16, 2, false, true, false},
    {Format::kIQ3_XXS, false, 4608, 3072, 2, 1, 16, 2, false, false, false},
    {Format::kIQ3_XXS, false, 4096, 3072, 1, 1, 8, 6, false, true, false},
    {Format::kIQ3_XXS, false, 3072, 4096, 2, 1, 8, 6, false, true, false},
    {Format::kIQ3_XXS, false, 3072, 3072, 2, 1, 8, 4, false, true, false},
    {Format::kIQ3_XXS, false, 3072, 1536, 2, 1, 4, 8, false, true, true},
    {Format::kIQ3_XXS, false, 1536, 3072, 2, 1, 4, 0, true, false, false},
    {Format::kIQ4_XS, true, 12288, 2048, 2, 1, 16, 2, false, false, false},
    {Format::kIQ4_XS, true, 8192, 2048, 2, 1, 16, 2, false, false, false},
    {Format::kIQ4_XS, true, 2048, 4096, 2, 2, 4, 0, false, false, false},
    {Format::kIQ4_XS, false, 12288, 2048, 2, 1, 16, 2, false, false, false},
    {Format::kIQ4_XS, false, 8192, 2048, 2, 1, 16, 2, false, false, false},
    {Format::kIQ4_XS, false, 2048, 4096, 1, 1, 8, 6, false, false, false},
    // ---- end: iqd small ----
};
namespace detail {
inline const Small* small_entry(Format f, bool q16, int N, int K, int sms) {
    const Small* best = nullptr;
    double off = 0.0;
    for (int pass = 0; pass < 2 && !best; ++pass) {
        for (const Small& m : kSmall) {
            if (pass == 0 && (m.format != f || m.q16 != q16)) continue;
            // burst: at most 64 registers is known for this format and activation type only, up to the K that was measured
            if (m.burst && (m.format != f || m.q16 != q16 || (K + 1023) / 1024 > (m.K + 1023) / 1024 || N > 64 * m.rows * sms)) continue;
            const double a = static_cast<double>(m.N) * m.K, b = static_cast<double>(N) * K, d = (a > b ? a / b : b / a) + (m.K == K ? 0.0 : 0.25);
            if (!best || d < off) { best = &m; off = d; }
        }
    }
    return best;
}
}  // namespace detail
// At most 64 registers per thread, for any card; meant for cards with few SMs. For integer x: Config::small, or a burst build that needs no more.
template <class Act>
inline Config small_config(const Card& card, Format f, int N, int K) {
    static_assert(!std::is_same<Act, ActF32>::value, "FP32 has no small build");
    constexpr bool q16 = std::is_same<Act, ActQ16>::value;
    const int sms = card.sm_count > 0 ? card.sm_count : 1, chunks = (K + 1023) / 1024;
    const Small* s = detail::small_entry(f, q16, N, K, sms);
    Config c;
    c.rows = 1;
    c.warps = 16;
    c.ctas = 2 * sms;
    c.small = true;
    if (!s) return c;
    c.rows = s->rows;
    c.split = s->split <= chunks ? s->split : 1;
    if (f == Format::kIQ3_S && q16 && c.rows == 2) c.split = 1;
    c.warps = s->warps;
    c.ctas = (s->per_sm > 0 ? s->per_sm : 32 / s->warps) * sms;
    c.burst = s->burst;
    c.small = !s->burst;
    c.loads_first = s->loads_first;
    c.exact_shape = s->format == f && s->q16 == q16 && s->N == N && s->K == K && sms == 48;
    return c;
}
// exact_shape = false in what default_config() returns means: this shape was not measured, search a setting before you rely on it.
// ActF32 was not measured: it gets the setting for ActQ81 within what is compiled for it (rows 1 or 2, no split, no burst), and exact_shape stays false.
template <class Act>
inline Config default_config(const Card& card, Format f, int N, int K) {
    constexpr bool q16 = std::is_same<Act, ActQ16>::value;
    const int sms = card.sm_count > 0 ? card.sm_count : 1;
    if constexpr (!std::is_same<Act, ActF32>::value) {
        const Small* few = detail::small_entry(f, q16, N, K, sms);
        if (sms < 60 && few && few->wins && few->format == f && few->q16 == q16 && few->N == N && few->K == K) return small_config<Act>(card, f, N, K);
    }
    const bool big = sms >= 100;
    const auto size = [](double n, double k) { return n * k; };
    const Measured* best = nullptr;
    double off = 0.0;
    for (int pass = 0; pass < 2 && !best; ++pass) {  // first this format and activation type, then any
        for (const Measured& m : kMeasured) {
            if (m.big != big || (pass == 0 && (m.format != f || m.q16 != q16))) continue;
            const double a = size(m.N, m.K), b = size(N, K), d = (a > b ? a / b : b / a) + (m.K == K ? 0.0 : 0.25);
            if (!best || d < off) { best = &m; off = d; }
        }
    }
    Config c;
    c.ctas = 4 * sms;
    if (!best) return c;
    const int chunks = (K + 1023) / 1024;
    c.rows = best->rows;
    c.warps = best->warps;
    c.split = best->split <= chunks ? best->split : 1;
    c.ctas = (best->per_sm > 0 ? best->per_sm : 32 / best->warps) * sms;
    c.burst = best->burst && chunks <= (best->rows == 1 ? 4 : 3) && N <= 64 * best->rows * sms;
    c.loads_first = best->loads_first;
    c.exact_shape = best->format == f && best->q16 == q16 && best->N == N && best->K == K && (sms == 170 || sms == 48);
    if constexpr (std::is_same<Act, ActF32>::value) {
        c.rows = c.rows < 2 ? c.rows : 2;
        c.split = 1;
        c.burst = c.exact_shape = false;
    }
    return c;
}
// For integer activations only: ActQ16 (true) or ActQ81 (false).
inline Config default_config(const Card& card, Format f, int N, int K, bool q16) { return q16 ? default_config<ActQ16>(card, f, N, K) : default_config<ActQ81>(card, f, N, K); }

}  // namespace strata::cuda::sm120_v3::iqd
