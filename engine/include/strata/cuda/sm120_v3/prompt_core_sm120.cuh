#pragma once
// prompt_core_sm120.cuh — the parts that the prompt kernels share: decoding packed weights from shared memory, and one tile of the product
// weights x activations on the INT8 tensor cores, with activations in 16 bits (ActQ16). Used by prompt_matrix_sm120.cuh and prompt_experts_sm120.cuh.
//
// THE TILE. A block of 8 warps multiplies 256 weight rows by up to 64 activation rows ("tokens"). All warps move along K, 64 columns ("stage") at a time:
//   weights   every warp owns 32 rows, two tiles of the tensor cores. It loads their packed blocks into registers one block ahead, copies them to shared memory, decodes one stage at a time to
//             signed bytes there, and reads them back in the order of the tensor cores.
//   x         every thread loads 2 x 16 bytes of a stage of x, splits them into high and low bytes and puts them into one of three slots. Two mbarriers per slot say
//             "full" and "free". There is no block-wide barrier: a warp may be up to one stage ahead of another one, so that some decode while others multiply.
//   products  q = 256 * (q >> 8) + (q & 255): one MMA with the signed high bytes, one with the unsigned low bytes. The accumulator operands are the constants
//             kHighBits and kLowBits, so that the integer results are floats already: B1 + high and B2 + low. With 256 * B1 + B2 = 3 * 2^30 one constant
//             removes both, and three FMAs per result and 32 columns do everything: weight scale (two of them) and activation scale. Q4_K and Q5_K: see kExactJoin.
#include "iq1_sm120.cuh"

namespace strata::cuda::sm120_v3::prompt {

enum class Format : std::uint8_t { kQ5_K, kQ4_K, kIQ4_XS, kQ6_K, kQ8_0, kIQ1_S, kIQ1_M, kIQ2_XXS, kIQ2_XS, kIQ2_S, kIQ3_XXS, kIQ3_S };

struct Book {  // copy it freely; the table stays with the handle of iq::register_book(), iq::register_levels() or iq1::register_book()
    const std::uint32_t* table = nullptr;
    std::uint32_t level[4] = {0, 0, 0, 0};
    float unit = 1.0f;
};
inline Book book_of(const iq::Book& b) { return {b.table, {b.level[0], b.level[1], b.level[2], b.level[3]}, b.unit}; }
inline Book book_of(const iq1::Book& b) { return {b.table, {b.level[0], b.level[1], 0, 0}, b.unit}; }

namespace detail {
using iq::detail::at;
using iq::detail::div_any;
using iq::detail::divider;

// ============================================================================
// Decoding
// ============================================================================
// What one lane makes of one row and one stage: two runs of 16 signed bytes and the numbers of one group of 32 weights.
struct Unit {
    uint4 a, b;
    float s0, s1;  // scale; and the scale of the second 16 weights (kHalves) or the offset (kOffset): value = s0 * sum(w q) - s1 * sum(q)
};
__device__ __forceinline__ float half_at(const std::uint8_t* mem, int offset) { return __half2float(at<__half>(mem, offset)); }

// Fields of a format:  kBytes, kCols   a fetch: bytes and columns of a row that are loaded together
//                      kTable          bytes of tables in shared memory, at `mem`
//                      kInterleaved    a lane decodes 16 weights of both groups of a stage; otherwise all 32 of one group
// head(mem, blk, unit): what stays the same for all stages of the fetch at mem + blk.
// decode(mem, head, q, h, level): stage q; h = 0, 1: which half of the lane pair of a row. s0, s1 belong to group 2 q + h.
struct Head {
    int blk;
    float d;  // scale of the block
};
struct KScales {
    static __device__ __forceinline__ void get(const uint4& head, int s, float& scale, float& off) {
        const int i = 8 * (s & 3);
        const std::uint32_t sc = s < 4 ? head.y >> i & 63u : (head.w >> i & 15u) | (head.y >> i >> 2 & 48u), mn = s < 4 ? head.z >> i & 63u : (head.w >> i >> 4 & 15u) | (head.z >> i >> 2 & 48u);
        scale = __half2float(__ushort_as_half(static_cast<unsigned short>(head.x & 0xFFFFu))) * small_int_to_float(static_cast<int>(sc));
        off = __half2float(__ushort_as_half(static_cast<unsigned short>(head.x >> 16))) * small_int_to_float(static_cast<int>(mn));
    }
};
__device__ __forceinline__ std::uint32_t low4(std::uint32_t v) { return v & 0x0F0F0F0Fu; }
__device__ __forceinline__ uint4 low4(const uint4& v, int shift) { return make_uint4(low4(v.x >> shift), low4(v.y >> shift), low4(v.z >> shift), low4(v.w >> shift)); }

struct Q4K {
    static __device__ __forceinline__ Head head(const std::uint8_t*, int blk, float) { return {blk, 0.0f}; }
    static constexpr int kBytes = 144, kCols = 256, kTable = 0;
    static constexpr bool kInterleaved = true, kHalves = false, kOffset = true;
    static __device__ __forceinline__ Unit decode(const std::uint8_t* mem, const Head& e, int q, int h, const std::uint32_t*) {
        const int blk = e.blk;
        const uint4 n = at<uint4>(mem, blk + 16 + 32 * q + 16 * h);
        Unit u;
        u.a = low4(n, 0);
        u.b = low4(n, 4);
        KScales::get(at<uint4>(mem, blk), 2 * q + h, u.s0, u.s1);
        return u;
    }
};
struct Q5K {
    static __device__ __forceinline__ Head head(const std::uint8_t*, int blk, float) { return {blk, 0.0f}; }
    static constexpr int kBytes = 176, kCols = 256, kTable = 0;
    static constexpr bool kInterleaved = true, kHalves = false, kOffset = true;
    static __device__ __forceinline__ std::uint32_t fifth(std::uint32_t f, int s) { return __funnelshift_r(f, f, static_cast<std::uint32_t>(s - 4) & 31u) & 0x10101010u; }  // bit s of every byte to bit 4
    static __device__ __forceinline__ uint4 merge(const uint4& n, const uint4& f, int s) {
        return make_uint4(n.x | fifth(f.x, s), n.y | fifth(f.y, s), n.z | fifth(f.z, s), n.w | fifth(f.w, s));
    }
    static __device__ __forceinline__ Unit decode(const std::uint8_t* mem, const Head& e, int q, int h, const std::uint32_t*) {
        const int blk = e.blk;
        const uint4 n = at<uint4>(mem, blk + 48 + 32 * q + 16 * h), f = at<uint4>(mem, blk + 16 + 16 * h);
        Unit u;
        u.a = merge(low4(n, 0), f, 2 * q);
        u.b = merge(low4(n, 4), f, 2 * q + 1);
        KScales::get(at<uint4>(mem, blk), 2 * q + h, u.s0, u.s1);
        return u;
    }
};
// How the high and the low byte plane are joined. The short way (false) needs three FMAs per result, but the first one rounds a number of about 3 * 2^22 * scale: an error of
// about 0.3 integer steps per 32 columns, however small the result is. With the small integers of Q4_K and Q5_K that was 5 to 15 times the error of the kernels for one token on
// real weights (rel_l2 up to 3.7e-6). The exact way takes one more operation per result: 1.8 to 2.3% of the time of a matrix in Q4_K and Q5_K on the RTX 5090, nothing that could be
// measured in Q6_K and IQ3_S (their specializations stand behind the decoders).
template <class F> constexpr bool kExactJoin = false;
template <> constexpr bool kExactJoin<Q4K> = true;
template <> constexpr bool kExactJoin<Q5K> = true;
struct Q6K {
    static __device__ __forceinline__ Head head(const std::uint8_t* mem, int blk, float) { return {blk, half_at(mem, blk + 208)}; }
    static constexpr int kBytes = 210, kCols = 256, kTable = 0;
    static constexpr bool kInterleaved = false, kHalves = true, kOffset = false;
    static __device__ __forceinline__ Unit decode(const std::uint8_t* mem, const Head& e, int q, int h, const std::uint32_t*) {
        const int blk = e.blk;
        const int half = q >> 1, part = 2 * (q & 1) + h, odd = blk & 2;  // 32 weights: 32 bytes of nibbles, 32 bytes of bit pairs, both at an even address
        const int lo = blk - odd + 64 * half + 32 * h, hi = blk - odd + 128 + 32 * half;
        std::uint32_t l0 = at<std::uint32_t>(mem, lo), t0 = at<std::uint32_t>(mem, hi), w[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const std::uint32_t l1 = at<std::uint32_t>(mem, lo + 4 * i + 4), t1 = at<std::uint32_t>(mem, hi + 4 * i + 4);
            const std::uint32_t n = low4(__funnelshift_r(l0, l1, 8 * odd) >> (part & 2 ? 4 : 0)), t = __funnelshift_r(t0, t1, 8 * odd);
            const std::uint32_t v = n | ((part < 3 ? t << (4 - 2 * part) : t >> 2) & 0x30303030u);
            w[i] = ((v | 0x80808080u) - 0x20202020u) ^ 0x80808080u;  // v - 32 as signed bytes, without a borrow between them
            l0 = l1;
            t0 = t1;
        }
        const float d = e.d;
        const int s = blk + 192 + 2 * (2 * q + h);
        return {make_uint4(w[0], w[1], w[2], w[3]), make_uint4(w[4], w[5], w[6], w[7]), d * small_int_to_float(at<std::int8_t>(mem, s)), d * small_int_to_float(at<std::int8_t>(mem, s + 1))};
    }
};
struct Q80 {  // four blocks of 34 bytes per fetch
    static __device__ __forceinline__ Head head(const std::uint8_t*, int blk, float) { return {blk, 0.0f}; }
    static constexpr int kBytes = 136, kCols = 128, kTable = 0;
    static constexpr bool kInterleaved = false, kHalves = false, kOffset = false;
    static __device__ __forceinline__ Unit decode(const std::uint8_t* mem, const Head& e, int q, int h, const std::uint32_t*) {
        const int blk = e.blk;
        const int p = blk + 34 * (2 * q + h), odd = (p + 2) & 2, from = p + 2 - odd;
        std::uint32_t v = at<std::uint32_t>(mem, from), w[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const std::uint32_t next = i < 7 || odd ? at<std::uint32_t>(mem, from + 4 * i + 4) : 0u;
            w[i] = __funnelshift_r(v, next, 8 * odd);
            v = next;
        }
        return {make_uint4(w[0], w[1], w[2], w[3]), make_uint4(w[4], w[5], w[6], w[7]), half_at(mem, p), 0.0f};
    }
};
struct Q80Short : Q80 { static constexpr int kBytes = 68, kCols = 64; };  // two blocks per fetch: for rows that are no multiple of 128 long
template <class D>  // IQ2_XXS to IQ4_XS: the decoders of iq_sm120.cuh
struct Iq {
    static constexpr int kBytes = D::kBytes, kCols = 256, kTable = D::kTable;
    static constexpr bool kInterleaved = false, kHalves = D::kTwoScales, kOffset = false;
    static __device__ __forceinline__ Head head(const std::uint8_t* mem, int blk, float unit) { return {blk, half_at(mem, blk) * unit}; }
    static __device__ __forceinline__ Unit decode(const std::uint8_t* mem, const Head& e, int q, int h, const std::uint32_t* level) {
        const iq::detail::Decoded d = D::decode(mem, e.blk, 2 * q + h, level);
        return {make_uint4(d.w[0], d.w[1], d.w[2], d.w[3]), make_uint4(d.w[4], d.w[5], d.w[6], d.w[7]), e.d * small_int_to_float(d.k0), kHalves ? e.d * small_int_to_float(d.k1) : 0.0f};
    }
};
// IQ3: as in iq_sm120.cuh, but the byte masks of the signs are computed instead of looked up. Shared memory, not arithmetic, is what the decoding waits for.
struct Iq3Common {
    static constexpr int kCols = 256;
    static constexpr bool kInterleaved = false, kHalves = false, kOffset = false;
    static __device__ __forceinline__ Head head(const std::uint8_t* mem, int blk, float unit) { return {blk, half_at(mem, blk) * unit}; }
    // Bits 0-3 or 4-7 of the sign byte that r repeats four times -> 0xFF in the bytes to be negated: the addition moves the tested bit of every byte to bit 7.
    static __device__ __forceinline__ std::uint32_t low_mask(std::uint32_t r) { return iq::detail::prmt((r & 0x08040201u) + 0x787C7E7Fu, 0u, 0xBA98u); }
    static __device__ __forceinline__ std::uint32_t high_mask(std::uint32_t r) { return iq::detail::prmt((r & 0x80402010u) + 0x00406070u, 0u, 0xBA98u); }
    static __device__ __forceinline__ void eight(std::uint32_t m0, std::uint32_t m1, std::uint32_t signs, int byte, std::uint32_t* w) {
        const std::uint32_t r = __byte_perm(signs, 0u, 0x1111u * static_cast<std::uint32_t>(byte));
        w[0] = iq::detail::negate4(m0, low_mask(r));
        w[1] = iq::detail::negate4(m1, high_mask(r));
    }
};
struct IQ3S : Iq3Common {
    static constexpr int kBytes = 110, kSigns = 4 * 2 * 256, kTable = iq::detail::IQ3_S::kTable;
    static __device__ __forceinline__ Unit decode(const std::uint8_t* mem, const Head& e, int q, int h, const std::uint32_t*) {
        const int b = 2 * q + h;
        const iq::detail::Words r(mem, e.blk);
        std::uint32_t code[2], w[8];
        r.two(2 + 8 * b, code[0], code[1]);
        const std::uint32_t signs = r.one(74 + 4 * b), high = at<std::uint8_t>(mem, e.blk + 66 + b), s = at<std::uint8_t>(mem, e.blk + 106 + q) >> (4 * h);
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const std::uint32_t x = code[c >> 1] >> (16 * (c & 1));
            eight(at<std::uint32_t>(mem, kSigns + static_cast<int>((x << 2 & 0x3FCu) | (high << (10 - 2 * c) & 0x400u))), at<std::uint32_t>(mem, kSigns + static_cast<int>((x >> 6 & 0x3FCu) | (high << (9 - 2 * c) & 0x400u))), signs, c, w + 2 * c);
        }
        return {make_uint4(w[0], w[1], w[2], w[3]), make_uint4(w[4], w[5], w[6], w[7]), e.d * small_int_to_float(static_cast<int>(2 * (s & 15u) + 1)), 0.0f};
    }
};
struct IQ3XXS : Iq3Common {
    static constexpr int kBytes = 98, kSigns = 4 * 2 * 128, kTable = iq::detail::IQ3_XXS::kTable;
    static __device__ __forceinline__ Unit decode(const std::uint8_t* mem, const Head& e, int q, int h, const std::uint32_t*) {
        const int b = 2 * q + h;
        const iq::detail::Words r(mem, e.blk);
        std::uint32_t code[2], w[8];
        r.two(2 + 8 * b, code[0], code[1]);
        const std::uint32_t v = r.one(66 + 4 * b);  // four fields of 7 sign bits; the eighth is the parity of the others
        std::uint32_t signs = (v & 0x7Fu) | (v << 1 & 0x7F00u) | (v << 2 & 0x7F0000u) | (v << 3 & 0x7F000000u), p = signs ^ signs >> 4;
        p ^= p >> 2;
        p ^= p >> 1;
        signs |= p << 7 & 0x80808080u;
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const std::uint32_t x = code[c >> 1] >> (16 * (c & 1));
            eight(at<std::uint32_t>(mem, kSigns + static_cast<int>(x << 2 & 0x3FCu)), at<std::uint32_t>(mem, kSigns + static_cast<int>(x >> 6 & 0x3FCu)), signs, c, w + 2 * c);
        }
        return {make_uint4(w[0], w[1], w[2], w[3]), make_uint4(w[4], w[5], w[6], w[7]), e.d * small_int_to_float(static_cast<int>(2 * (v >> 28) + 1)), 0.0f};
    }
};
// IQ1: w = d * shift * W with W = (n g +- 1)(2 s + 1), n = 1 / shift even. W is odd and at most 9 * 15 = 135 for n = 8, so V = (W - 1) / 2 is a signed byte and
// w = d * shift * (2 V + 1): one scale and one offset for all 256 weights of a block, although s changes every 16 weights in IQ1_M.
// Behind the codebook lie eight pairs of words: the bytes V for g = -1, 0, 1 with either sign of the shift, for s = 0..7.
struct Iq1Common {
    static constexpr int kCodebook = 4 * iq1::kCodes, kTable = kCodebook + 64;
    static __device__ __forceinline__ void eight(const std::uint8_t* mem, std::uint32_t code, bool flip, const uint2& v, std::uint32_t* w) {
        const std::uint32_t select = at<std::uint32_t>(mem, static_cast<int>(4 * code)) ^ (flip ? iq1::detail::kOther : 0u);
        w[0] = __byte_perm(v.x, v.y, select);
        w[1] = __byte_perm(v.x, v.y, select >> 16);
    }
    static __device__ __forceinline__ Unit pack(const std::uint32_t (&w)[8], float d) {
        return {make_uint4(w[0], w[1], w[2], w[3]), make_uint4(w[4], w[5], w[6], w[7]), 2.0f * d, -d};
    }
};
struct IQ1S : Iq1Common {
    static __device__ __forceinline__ Head head(const std::uint8_t* mem, int blk, float unit) { return {blk, half_at(mem, blk) * unit}; }
    static constexpr int kBytes = 50, kCols = 256;
    static constexpr bool kInterleaved = false, kHalves = false, kOffset = true;
    static __device__ __forceinline__ Unit decode(const std::uint8_t* mem, const Head& e, int q, int h, const std::uint32_t*) {
        const int blk = e.blk;
        const int b = 2 * q + h;
        const std::uint32_t code = iq::detail::Words(mem, blk).one(2 + 4 * b), x = at<std::uint16_t>(mem, blk + 34 + 2 * b);
        const uint2 v = at<uint2>(mem, kCodebook + static_cast<int>(8 * (x >> 12 & 7u)));
        std::uint32_t w[8];
#pragma unroll
        for (int c = 0; c < 4; ++c) eight(mem, (code >> (8 * c) & 255u) | (x >> (3 * c) & 7u) << 8, x >> 15, v, w + 2 * c);
        return pack(w, e.d);
    }
};
struct IQ1M : Iq1Common {
    static __device__ __forceinline__ Head head(const std::uint8_t* mem, int blk, float unit) {  // d is spread over the top nibbles of the four scale words
        const uint2 u = at<uint2>(mem, blk + 48);
        const std::uint32_t half = (u.x >> 12 & 0xFu) | (u.x >> 24 & 0xF0u) | (u.y >> 4 & 0xF00u) | (u.y >> 16 & 0xF000u);
        return {blk, __half2float(__ushort_as_half(static_cast<unsigned short>(half))) * unit};
    }
    static constexpr int kBytes = 56, kCols = 256;
    static constexpr bool kInterleaved = false, kHalves = false, kOffset = true;
    static __device__ __forceinline__ Unit decode(const std::uint8_t* mem, const Head& e, int q, int h, const std::uint32_t*) {
        const int blk = e.blk;
        const int b = 2 * q + h;
        const std::uint32_t code = at<std::uint32_t>(mem, blk + 4 * b), n = at<std::uint16_t>(mem, blk + 32 + 2 * b);
        const uint2 u = at<uint2>(mem, blk + 48);
        const std::uint32_t s = (b & 4 ? u.y : u.x) >> ((b & 2 ? 16 : 0) + 6 * (b & 1));
        const uint2 v[2] = {at<uint2>(mem, kCodebook + static_cast<int>(8 * (s & 7u))), at<uint2>(mem, kCodebook + static_cast<int>(8 * (s >> 3 & 7u)))};
        std::uint32_t w[8];
#pragma unroll
        for (int c = 0; c < 4; ++c) eight(mem, (code >> (8 * c) & 255u) | (n >> (4 * c) & 7u) << 8, n >> (4 * c) & 8u, v[c >> 1], w + 2 * c);
        return pack(w, e.d);
    }
};
template <> constexpr bool kExactJoin<Q6K> = true;
template <> constexpr bool kExactJoin<IQ3S> = true;
}  // namespace detail

template <Format F> struct CodecOf;
template <> struct CodecOf<Format::kQ5_K> { using type = detail::Q5K; };
template <> struct CodecOf<Format::kQ4_K> { using type = detail::Q4K; };
template <> struct CodecOf<Format::kQ6_K> { using type = detail::Q6K; };
template <> struct CodecOf<Format::kQ8_0> { using type = detail::Q80; };
template <> struct CodecOf<Format::kIQ4_XS> { using type = detail::Iq<iq::detail::IQ4_XS>; };
template <> struct CodecOf<Format::kIQ1_S> { using type = detail::IQ1S; };
template <> struct CodecOf<Format::kIQ1_M> { using type = detail::IQ1M; };
template <> struct CodecOf<Format::kIQ2_XXS> { using type = detail::Iq<iq::detail::IQ2_XXS>; };
template <> struct CodecOf<Format::kIQ2_XS> { using type = detail::Iq<iq::detail::IQ2_XS>; };
template <> struct CodecOf<Format::kIQ2_S> { using type = detail::Iq<iq::detail::IQ2_S>; };
template <> struct CodecOf<Format::kIQ3_XXS> { using type = detail::IQ3XXS; };
template <> struct CodecOf<Format::kIQ3_S> { using type = detail::IQ3S; };

namespace detail {
// ============================================================================
// The tile
// ============================================================================
constexpr int kWarps = 8, kTiles = 2, kThreads = 32 * kWarps, kWarpRows = 16 * kTiles, kRows = kWarpRows * kWarps, kTokens = 64, kGroups = kTokens / 8;
constexpr int kPieces = 8 * kTokens / kThreads;  // pieces of 16 bytes of x per thread and stage
constexpr std::uint32_t kHighBits = 0x4B3F4000u, kLowBits = 0x4B400000u;  // B1 = 3 * 2^22 - 3 * 2^14 and B2 = 3 * 2^22 as FP32: 256 * B1 + B2 = 3 * 2^30
constexpr float kBothBias = 3221225472.0f;                                 // 3 * 2^30

struct Tables {  // part of the kernel arguments
    const std::uint32_t* table;
    std::uint32_t level[4];
    std::uint32_t palette[16];  // IQ1
    float unit;
};
template <class F>
inline Tables make_tables(const Book& b) {
    Tables t{};
    t.table = b.table;
    for (int i = 0; i < 4; ++i) t.level[i] = b.level[i];
    t.unit = b.unit;
    if constexpr (std::is_base_of<Iq1Common, F>::value) {
        for (int s = 0; s < 8; ++s)
            for (int p = 0; p < 2; ++p)
                for (int g = 0; g < 3; ++g) {
                    const int w = static_cast<std::int8_t>(b.level[p] >> (8 * g)) * (2 * s + 1);  // odd
                    t.palette[2 * s + p] |= static_cast<std::uint32_t>(static_cast<std::uint8_t>((w - 1) / 2)) << (8 * g);
                }
    }
    return t;
}
template <class F>
inline bool tables_ok(const Book& b) {
    if constexpr (std::is_base_of<Iq1Common, F>::value) {
        const int top = static_cast<std::int8_t>(b.level[0] >> 16);  // n + 1
        return b.table && top % 2 != 0 && top * 15 <= 255;
    }
    if (F::kTable > 0) return b.table != nullptr;
    return !std::is_same<F, Iq<iq::detail::IQ4_XS>>::value || (b.level[0] | b.level[1] | b.level[2] | b.level[3]) != 0;
}

constexpr int kMostSlots = 3, kMaxSmem = 99 * 1024;
constexpr int gcd_of(int a, int b) { return b == 0 ? a : gcd_of(b, a % b); }
constexpr int align16(int v) { return (v + 15) & ~15; }

// Shared memory of a tile. Everything lies in one dynamic array.
template <class F>
struct Layout {
    static constexpr int kChunks = (F::kBytes + 15 + 16 - gcd_of(F::kBytes, 16)) / 16;  // pieces of 16 bytes that cover a block wherever it starts
    static constexpr int kWindow = 16 * (kChunks | 1);  // from row to row in shared memory. An odd number of pieces: with 128 bytes all rows would lie in the same bank
    static constexpr int kLoads = (kWarpRows * kChunks + 31) / 32;  // loads per lane for the rows of a warp
    static constexpr int kPlanes = F::kHalves || F::kOffset ? 2 : 1;
    static constexpr int kStages = F::kCols / 64;
    static constexpr int kPacked = align16(F::kTable);                     // [warp][row][kWindow]
    static constexpr int kBytesOf = kPacked + kRows * kWindow;             // [warp][row][64] decoded
    static constexpr int kScales = kBytesOf + kRows * 64;                  // [warp][tile][plane][8][4]
    static constexpr int kX = kScales + kWarps * kTiles * kPlanes * 128;   // [slot][64 tokens][2 blocks][4] pieces of 8 high and 8 low bytes
    static constexpr int kXPlanes = F::kOffset ? 2 : 1;
    static constexpr int kSlots = kX + kMostSlots * (128 + 8 * kXPlanes) * kTokens <= kMaxSmem - 3 * 1024 ? kMostSlots : 2;  // 2 for Q6_K, whose packed rows need the space
    static constexpr int kXScales = kX + kSlots * 128 * kTokens;                // [slot][plane][block][64 tokens]
        static constexpr int kBarriers = kXScales + kSlots * kXPlanes * 8 * kTokens;  // [slot] full, [slot] free
    static constexpr int kEnd = align16(kBarriers + 2 * kSlots * 8);
};

template <bool kUnsigned>  // of the activations
__device__ __forceinline__ void mma(int (&c)[4], const uint2& a0, const uint2& a8, std::uint32_t b0, std::uint32_t b1, std::uint32_t start) {
    if constexpr (kUnsigned) asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.u8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};"
        : "=r"(c[0]), "=r"(c[1]), "=r"(c[2]), "=r"(c[3]) : "r"(a0.x), "r"(a8.x), "r"(a0.y), "r"(a8.y), "r"(b0), "r"(b1), "r"(start));
    else asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};"
        : "=r"(c[0]), "=r"(c[1]), "=r"(c[2]), "=r"(c[3]) : "r"(a0.x), "r"(a8.x), "r"(a0.y), "r"(a8.y), "r"(b0), "r"(b1), "r"(start));
}

// Volatile, so that ptxas computes what follows from it here and does not keep it in registers through the loops.
__device__ __forceinline__ int thread_index() {
    int t;
    asm volatile("mov.u32 %0, %%tid.x;" : "=r"(t));
    return t;
}

// mbarriers. A phase is over when all warps have arrived; wait() returns when the phase with this parity is over.
__device__ __forceinline__ std::uint32_t smem_addr(const void* p) { return static_cast<std::uint32_t>(__cvta_generic_to_shared(p)); }
__device__ __forceinline__ void mbar_init(std::uint8_t* b) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(smem_addr(b)), "r"(kWarps) : "memory"); }
__device__ __forceinline__ void mbar_arrive(std::uint8_t* b) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(smem_addr(b)) : "memory"); }
__device__ __forceinline__ void mbar_wait(std::uint8_t* b, std::uint32_t parity) {
    std::uint32_t done;
    do {
        asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }" : "=r"(done) : "r"(smem_addr(b)), "r"(parity) : "memory");
    } while (!done);
}
// Where a warp is in the ring of slots.
template <class F>
struct Ring {
    int slot = 0;
    std::uint32_t round = 0;  // how often it went round
    __device__ __forceinline__ Ring next() const { return slot == Layout<F>::kSlots - 1 ? Ring{0, round + 1} : Ring{slot + 1, round}; }
    __device__ __forceinline__ void wait_full(std::uint8_t* sm) const { mbar_wait(sm + Layout<F>::kBarriers + 8 * slot, round & 1u); }
    __device__ __forceinline__ void wait_free(std::uint8_t* sm) const { if (round > 0) mbar_wait(sm + Layout<F>::kBarriers + 8 * (Layout<F>::kSlots + slot), (round - 1) & 1u); }
    __device__ __forceinline__ void filled(std::uint8_t* sm) const { __syncwarp(); if ((thread_index() & 31) == 0) mbar_arrive(sm + Layout<F>::kBarriers + 8 * slot); }
    __device__ __forceinline__ void done(std::uint8_t* sm) const { __syncwarp(); if ((thread_index() & 31) == 0) mbar_arrive(sm + Layout<F>::kBarriers + 8 * (Layout<F>::kSlots + slot)); }
};


// The packed bytes that a warp loads together: one fetch block of each of its rows.
template <class F>
struct Packed {
    using L = Layout<F>;
    uint4 v[L::kLoads];
    // from: offset of the block in the warp's first row (weights start at a multiple of 16, so its low bits are those of the address); last_row: rows behind it repeat the last one.
    // part, rest: only the loads that belong to stage part of a block, and with est all later ones too. A block that loads everything at once holds up its own
    // shared-memory accesses: 28 KB per SM are more than the L1 can have under way.
    // second: nullptr, or the matrix that rows 8 .. 15 of every tile come from. The tiles then hold rows 0 .. 7 and 8 .. 15 of both matrices.
    __device__ __forceinline__ void load(const std::uint8_t* weights, const std::uint8_t* second, std::uint32_t from, int last_row, std::uint32_t row_bytes, int part, bool rest) {
        const int lane = thread_index() & 31;
#pragma unroll
        for (int i = 0; i < L::kLoads; ++i) {
            const int turn = i * L::kStages / L::kLoads;
            if (turn != part && !(rest && turn > part)) continue;
            const int j = lane + 32 * i, row = j / L::kChunks, piece = j - row * L::kChunks;
            if (row >= kWarpRows) { v[i] = make_uint4(0u, 0u, 0u, 0u); continue; }
            const std::uint32_t at_block = from + static_cast<std::uint32_t>(second ? (row & 7) + (row >> 4) * 8 : min(row, last_row)) * row_bytes;
            v[i] = load_stream16((second && row & 8 ? second : weights) + min((at_block & ~15u) + static_cast<std::uint32_t>(16 * piece), (at_block + F::kBytes - 1) & ~15u));
        }
    }
    __device__ __forceinline__ void put(std::uint8_t* sm) const {
        const int tid = thread_index(), to = L::kPacked + (tid >> 5) * kWarpRows * L::kWindow;
#pragma unroll
        for (int i = 0; i < L::kLoads; ++i) {
            const int j = (tid & 31) + 32 * i, at_piece = j + ((L::kChunks | 1) - L::kChunks) * (j / L::kChunks);
            if (j < kWarpRows * L::kChunks) *reinterpret_cast<uint4*>(sm + to + 16 * at_piece) = v[i];
        }
    }
};
// What a lane keeps of a fetch block: the heads of the rows that it decodes, row lane % 16 of every tile. After put() and __syncwarp().
template <class F>
struct Heads {
    Head e[kTiles];
    __device__ __forceinline__ void read(const std::uint8_t* sm, bool two, std::uint32_t from, int last_row, std::uint32_t row_bytes, float unit) {
        using L = Layout<F>;
        const int tid = thread_index();
#pragma unroll
        for (int a = 0; a < kTiles; ++a) {
            const int row = 16 * a + (tid & 15);
            const std::uint32_t at_block = from + static_cast<std::uint32_t>(two ? (row & 7) + 8 * a : min(row, last_row)) * row_bytes;
            e[a] = F::head(sm, L::kPacked + ((tid >> 5) * kWarpRows + row) * L::kWindow + static_cast<int>(at_block & 15u), unit);
        }
    }
};

// One stage of x for the whole block. Thread i holds piece i % 8 of tokens i / 8 and i / 8 + kThreads / 8. at[]: offsets of its pieces in x.q, in bytes; they move on by
// 128 per stage. Places in a tile without a token repeat a valid row. kSum: the sums of 32 q's are computed here instead of read from x.meta.
template <class F, bool kSum>
struct Slice {
    using L = Layout<F>;
    std::uint32_t at[kPieces];
    uint4 q[kPieces];
    uint2 m[kPieces];
    __device__ __forceinline__ void aim(int j, int row, int K, int stage) { at[j] = static_cast<std::uint32_t>(row) * static_cast<std::uint32_t>(2 * K) + static_cast<std::uint32_t>(128 * stage + 16 * (thread_index() & 7)); }  // K: from row to row of x
    __device__ __forceinline__ void load(const ActQ16& x) {  // and moves on
        const bool first = (thread_index() & 3) == 0;  // of a block of 32: also fetches its scale
#pragma unroll
        for (int j = 0; j < kPieces; ++j) {
            q[j] = *reinterpret_cast<const uint4*>(reinterpret_cast<const std::uint8_t*>(x.q) + at[j]);
            m[j] = make_uint2(0u, 0u);
            if (first) m[j] = *reinterpret_cast<const uint2*>(reinterpret_cast<const std::uint8_t*>(x.meta) + (at[j] >> 3));  // 8 bytes of meta per 64 bytes of q
            at[j] += 128u;
        }
    }
    __device__ __forceinline__ void put(std::uint8_t* sm, int slot) const {
        const int tid = thread_index(), piece = tid & 7, block = piece >> 2;
#pragma unroll
        for (int j = 0; j < kPieces; ++j) {
            const int token = (tid >> 3) + j * (kThreads / 8);
            uint4 p;
            p.x = __byte_perm(q[j].x, q[j].y, 0x7531);
            p.y = __byte_perm(q[j].z, q[j].w, 0x7531);
            p.z = __byte_perm(q[j].x, q[j].y, 0x6420);
            p.w = __byte_perm(q[j].z, q[j].w, 0x6420);
            *reinterpret_cast<uint4*>(sm + L::kX + slot * 128 * kTokens + 128 * token + 64 * (block ^ (token & 1)) + 16 * (piece & 3)) = p;
            int sum = static_cast<int>(m[j].y);
            if constexpr (F::kOffset && kSum) {
                constexpr std::uint32_t ones = 0x00000101u;
                sum = dp2a_lo_ss(q[j].x, ones, dp2a_lo_ss(q[j].y, ones, dp2a_lo_ss(q[j].z, ones, dp2a_lo_ss(q[j].w, ones, 0))));
                sum += __shfl_xor_sync(0xFFFFFFFFu, sum, 1);
                sum += __shfl_xor_sync(0xFFFFFFFFu, sum, 2);
            }
            if ((piece & 3) == 0) {
                float* s = reinterpret_cast<float*>(sm + L::kXScales) + slot * L::kXPlanes * 2 * kTokens + block * kTokens + token;
                s[0] = __uint_as_float(m[j].x);
                if (F::kOffset) s[2 * kTokens] = __uint_as_float(m[j].x) * static_cast<float>(sum);
            }
        }
    }
};

// Lane 4 * grp + t holds weight rows grp, grp + 8 of tile a and tokens 8 c + 2 t, 8 c + 2 t + 1:
// v[a][c] = {row, token}, {row, token + 1}, {row + 8, token}, {row + 8, token + 1}.
struct Sums {
    float v[kTiles][kGroups][4];
    __device__ __forceinline__ void clear() {
#pragma unroll
        for (int a = 0; a < kTiles; ++a)
#pragma unroll
            for (int c = 0; c < kGroups; ++c)
#pragma unroll
                for (int i = 0; i < 4; ++i) v[a][c][i] = 0.0f;
    }
};

// Decodes stage q of the packed blocks in shared memory.
template <class F>
__device__ __forceinline__ void decode_stage(std::uint8_t* sm, const Heads<F>& heads, int q, const std::uint32_t* level) {
    using L = Layout<F>;
    const int tid = thread_index(), row = tid & 15, h = tid >> 4 & 1, warp = tid >> 5;
    const int swap = 32 * (row >> 1 & 1);  // keeps the eight rows that are read together in different banks
    std::uint8_t* to = sm + L::kBytesOf + (warp * kWarpRows + row) * 64;
    float* s = reinterpret_cast<float*>(sm + L::kScales + warp * kTiles * L::kPlanes * 128) + 4 * (row & 7) + 2 * h + (row >> 3);
#pragma unroll
    for (int a = 0; a < kTiles; ++a) {
        const Unit u = F::decode(sm, heads.e[a], q, h, level);
        *reinterpret_cast<uint4*>(to + 1024 * a + ((F::kInterleaved ? 16 * h : 32 * h) ^ swap)) = u.a;
        *reinterpret_cast<uint4*>(to + 1024 * a + ((F::kInterleaved ? 32 + 16 * h : 32 * h + 16) ^ swap)) = u.b;
        s[32 * L::kPlanes * a] = u.s0;
        if (L::kPlanes == 2) s[64 * a + 32] = u.s1;
    }
}

// Adds one stage: this warp's rows times the first 8 * groups tokens.
template <class F>
__device__ __forceinline__ void multiply_stage(const std::uint8_t* sm, Sums& sum, int groups, int slot) {
    using L = Layout<F>;
    constexpr int kSets = F::kHalves ? 2 : 1;  // of scales per 32 weights
    const int tid = thread_index(), warp = tid >> 5, lane = tid & 31, grp = lane >> 2, t = lane & 3, swap = 32 * (grp >> 1 & 1);
    const std::uint8_t *w = sm + L::kBytesOf + (warp * kWarpRows + grp) * 64, *ws = sm + L::kScales + warp * kTiles * L::kPlanes * 128 + 16 * grp;
    const std::uint8_t* xb = sm + L::kX + slot * 128 * kTokens + 128 * grp + 16 * t;
    const float* xs = reinterpret_cast<const float*>(sm + L::kXScales) + slot * L::kXPlanes * 2 * kTokens + 2 * t;
#pragma unroll
    for (int b = 0; b < 2; ++b) {
        uint2 a0[kTiles], a8[kTiles];
        float w0[kTiles][kSets], w8[kTiles][kSets], o0[kTiles], o8[kTiles], high0[kTiles][kSets], high8[kTiles][kSets], bias0[kTiles][kSets], bias8[kTiles][kSets];
#pragma unroll
        for (int a = 0; a < kTiles; ++a) {
            const std::uint8_t* row = w + 1024 * a + ((32 * b) ^ swap) + 8 * t;
            a0[a] = *reinterpret_cast<const uint2*>(row);
            a8[a] = *reinterpret_cast<const uint2*>(row + 512);
#pragma unroll
            for (int k = 0; k < L::kPlanes; ++k) {
                const float2 s = *reinterpret_cast<const float2*>(ws + 128 * (L::kPlanes * a + k) + 8 * b);
                if (k < kSets) {
                    w0[a][k] = s.x;
                    w8[a][k] = s.y;
                    high0[a][k] = 256.0f * s.x;
                    high8[a][k] = 256.0f * s.y;
                    bias0[a][k] = -kBothBias * s.x;
                    bias8[a][k] = -kBothBias * s.y;
                } else {
                    o0[a] = -s.x;
                    o8[a] = -s.y;
                }
            }
        }
#pragma unroll
        for (int c = 0; c < kGroups; ++c) {
            if (c >= groups) break;
            __syncwarp();
            const uint4 x = *reinterpret_cast<const uint4*>(xb + 1024 * c + 64 * (b ^ (grp & 1)));
            const float2 s = *reinterpret_cast<const float2*>(xs + b * kTokens + 8 * c);
            float2 o = make_float2(0.0f, 0.0f);
            if constexpr (F::kOffset) o = *reinterpret_cast<const float2*>(xs + 2 * kTokens + b * kTokens + 8 * c);
            int hi[kTiles][kSets][4], lo[kTiles][kSets][4];
#pragma unroll
            for (int a = 0; a < kTiles; ++a)
#pragma unroll
                for (int k = 0; k < kSets; ++k) {
                    const uint2 zero = make_uint2(0u, 0u);
                    const uint2 m0 = kSets == 2 && t >> 1 != k ? zero : a0[a], m8 = kSets == 2 && t >> 1 != k ? zero : a8[a];
                    mma<false>(hi[a][k], m0, m8, x.x, x.y, kHighBits);
                    mma<true>(lo[a][k], m0, m8, x.z, x.w, kLowBits);
                }
#pragma unroll
            for (int a = 0; a < kTiles; ++a)
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    float r = sum.v[a][c][i];
#pragma unroll
                    for (int k = 0; k < kSets; ++k) {
                        float v;
                        if constexpr (kExactJoin<F>) {
                            v = fmaf(__int_as_float(hi[a][k][i]), 256.0f, -kBothBias);  // 256 * high - 3 * 2^22, exact
                            v = (v + __int_as_float(lo[a][k][i])) * (i >> 1 ? w8[a][k] : w0[a][k]);
                        } else {
                            v = fmaf(__int_as_float(hi[a][k][i]), i >> 1 ? high8[a][k] : high0[a][k], i >> 1 ? bias8[a][k] : bias0[a][k]);
                            v = fmaf(__int_as_float(lo[a][k][i]), i >> 1 ? w8[a][k] : w0[a][k], v);
                        }
                        r = fmaf(v, i & 1 ? s.y : s.x, r);
                    }
                    if constexpr (F::kOffset) r = fmaf(i >> 1 ? o8[a] : o0[a], i & 1 ? o.y : o.x, r);
                    sum.v[a][c][i] = r;
                }
        }
    }
}

template <class F>
__device__ __forceinline__ void load_tables(std::uint8_t* sm, const Tables& tab, int first, int step) {
#pragma unroll 1
    for (int i = first; i < F::kTable / 16; i += step) {
        if constexpr (std::is_base_of<Iq1Common, F>::value) {
            const int over = i - Iq1Common::kCodebook / 16;
            reinterpret_cast<uint4*>(sm)[i] = over < 0 ? reinterpret_cast<const uint4*>(tab.table)[i] : make_uint4(tab.palette[4 * over], tab.palette[4 * over + 1], tab.palette[4 * over + 2], tab.palette[4 * over + 3]);
        } else {
            reinterpret_cast<uint4*>(sm)[i] = reinterpret_cast<const uint4*>(tab.table)[i];
        }
    }
}

constexpr int kPartFloats = kRows * kTokens;
// The work buffer: counters for kMaxTiles tiles, then the partial sums of every block. Neither place depends on the launch, so the partial sums of one launch never lie
// where the next one, of another shape, format or block length, expects its counters to be zero.
constexpr int kMaxTiles = 32768;
constexpr std::size_t kCounterBytes = static_cast<std::size_t>(kMaxTiles) * kWarps * 4;  // 1 MiB
}  // namespace detail

struct MatrixConfig {
    int ctas = 0;  // blocks of 8 warps, normally the SM count
    bool early_trigger = false;
    void* work = nullptr;       // matrix_work_bytes() bytes, zeroed ONCE. One buffer serves launches of any shape, format and block length one after the other, linked ones too
    std::size_t work_size = 0;  // its size in bytes. A launch with a buffer that is too small, or whose size is not given, returns cudaErrorInvalidValue
};
inline MatrixConfig default_matrix_config(const Card& card, int, int, int) {
    MatrixConfig c;
    c.ctas = card.sm_count;
    return c;
}
// Only the number of blocks counts; M and N are parameters because earlier versions needed them.
inline std::size_t matrix_work_bytes(int ctas, int /*M*/ = 0, int /*N*/ = 0) {
    return detail::kCounterBytes + static_cast<std::size_t>(ctas) * 2 * detail::kPartFloats * 4;
}
}  // namespace strata::cuda::sm120_v3::prompt
