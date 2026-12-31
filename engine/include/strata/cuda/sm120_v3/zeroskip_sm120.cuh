#pragma once
// zeroskip_sm120.cuh — the second feed-forward matrix (down, w2) when most of its input activations are exactly zero.
//
//   y = W x reads only the weight columns k with x[k] != 0. That needs weights stored by column, so the loader repacks each matrix once.
//   Nothing is requantised: codes, signs and scales are the same numbers in another order.
//
//   using namespace strata::cuda::sm120_v3;
//   zeroskip::Levels lv;                                                     // IQ formats: the codebook's magnitudes
//   zeroskip::make_levels(fmt, magnitudes, count, unit, &lv);                // false: codebook not supported
//   std::vector<uint8_t> w(zeroskip::packed_bytes(fmt, N, K));               // zero-initialised, upload 16-byte aligned
//   zeroskip::repack(fmt, blocks, N, K, magnitudes, lv, w.data());           // host, once per matrix
//   zeroskip::Config c = zeroskip::default_config(card, fmt, M, N, K, experts, fp32);  // c.exact_shape = false: not measured for this shape and card
//   c.levels = lv;
//   c.scratch = zeroed device memory of scratch_bytes(c, M, N, experts);     // only for sum = true or part_log2 > 0
//   zeroskip::launch(GroupedGemv<ActQ81>{...}, c, stream, pdl);              // or ActF32; experts.ptr / dense point to repacked weights
//   Repack a matrix only if its activations have at least dense_cutoff(card, fmt, M, N, K, experts) zeros; otherwise a dense kernel is faster.
//
// "Zero" means that the quantised activation q is 0, so the result is exactly W times the quantised row, whatever the zero fraction is
// (0% and 100% included). The kernel finds the nonzero columns itself: every lane owns 32 columns and turns their 32 q's into a bit mask.
//
// PACKED LAYOUT. Rows are padded to a multiple of 128 (R). K is a multiple of 256. For each superblock of 256 columns, in this order:
//   head     per row: IQ formats the half d (2 B); Q4_K d and dmin (4 B); Q8_0 nothing
//   8 groups of 32 columns, each:
//     scales   IQ2_XXS, IQ3_XXS, IQ3_S: 4 bits per row, row r in nibble r of the run.  IQ2_S: two such runs, for columns 0-15 and 16-31.
//              Q4_K: 12 bits per row, scale | min << 6. 16 rows are a bit string of six words; 32 rows are stored as words 0-3 of the
//              first 16 rows, words 0-3 of the second, words 4-5 of the first, words 4-5 of the second.   Q8_0: the half d (2 B).
//     32 column runs, one after the other: the weights of all rows in that column
//       Q8_0     8 bits, row r in byte r.       Q4_K     4 bits, row r in nibble r.
//       IQ3_*    4 bits, level | sign << 3, row r in nibble r.       level = index into the codebook's sorted distinct magnitudes
//       IQ2_*    3 bits, level | sign << 2. 32 rows are three words A, B, C: row r < 24 has the low 3 bits of nibble r & 7 of word r / 8;
//                row 24 + i has bit 3 of nibble i of A, B and C as its bits 0, 1, 2. 64 rows are stored as A0 B0 A1 B1 C0 C1.
// Size against the original: Q4_K and Q8_0 the same; IQ3_S 1.22x, IQ2_S 1.29x, IQ3_XXS 1.37x, IQ2_XXS 1.55x (a code covers 4 or 8 columns,
// so single columns can only be skipped after the codes are expanded to level indices).

#include "sm120_common.cuh"

#include <cmath>
#include <cstring>
#include <type_traits>

namespace strata::cuda::sm120_v3::zeroskip {

enum class Format : unsigned char { IQ2_XXS, IQ2_S, IQ3_XXS, IQ3_S, Q4_K, Q8_0 };

// ============================================================================
// Layout
// ============================================================================
constexpr int kRowPad = 128;

struct FormatInfo {
    int block_bytes;  // source: bytes per 256 weights of one row
    int head;         // bytes per row and superblock
    int scale_bits;   // per row and 32 columns
    int bits;         // per weight
    int max_levels;   // 0: no codebook
};
__host__ __device__ constexpr FormatInfo format_info(Format f) {
    return f == Format::IQ2_XXS ? FormatInfo{66, 2, 4, 3, 4} : f == Format::IQ2_S ? FormatInfo{82, 2, 8, 3, 4} : f == Format::IQ3_XXS ? FormatInfo{98, 2, 4, 4, 8}
         : f == Format::IQ3_S ? FormatInfo{110, 2, 4, 4, 8} : f == Format::Q4_K ? FormatInfo{144, 4, 12, 4, 0} : FormatInfo{272, 0, 16, 8, 0};
}

struct Geometry {
    int rows;                                     // padded
    std::uint32_t head, scales, column, group, super;  // bytes of each part
};
__host__ __device__ constexpr Geometry geometry(Format f, int N) {
    const FormatInfo i = format_info(f);
    const std::uint32_t r = static_cast<std::uint32_t>((N + kRowPad - 1) / kRowPad * kRowPad);
    const std::uint32_t scales = r * i.scale_bits / 8, column = r * i.bits / 8, group = scales + 32 * column;
    return {static_cast<int>(r), r * i.head, scales, column, group, r * i.head + 8 * group};
}
inline std::size_t packed_bytes(Format f, int N, int K) { return static_cast<std::size_t>(geometry(f, N).super) * static_cast<std::size_t>(K / 256); }

// The distinct magnitudes of a codebook as PRMT tables, and the format's constant factor.
struct Levels {
    std::uint32_t t[4] = {0, 0, 0, 0};
    float unit = 1.0f;
    std::uint8_t value[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    int count = 0;
};

// magnitudes: one byte per weight of every code. Fails if a value is outside 1..63 or there are more than 4 (IQ2) or 8 (IQ3) different ones.
inline bool make_levels(Format f, const std::uint8_t* magnitudes, std::size_t count, float unit, Levels* out) {
    const int limit = format_info(f).max_levels;
    bool seen[64] = {};
    Levels l;
    l.unit = unit;
    for (std::size_t i = 0; i < count; ++i) {
        if (magnitudes[i] < 1 || magnitudes[i] > 63) return false;
        seen[magnitudes[i]] = true;
    }
    for (int v = 1; v < 64; ++v) {
        if (!seen[v]) continue;
        if (l.count == limit) return false;
        l.value[l.count++] = static_cast<std::uint8_t>(v);
    }
    std::uint8_t b[16] = {};
    for (int i = 0; i < limit; ++i) {
        const int v = l.value[i];
        if (limit == 4) {  // entry = level | sign << 2
            b[i] = static_cast<std::uint8_t>(v);
            b[4 + i] = static_cast<std::uint8_t>(-v);
        } else {           // 64 + v for positive, 64 - v for negative weights: see Lookup below
            b[i] = static_cast<std::uint8_t>(64 + v);
            b[8 + i] = static_cast<std::uint8_t>(64 - v);
        }
    }
    std::memcpy(l.t, b, 16);
    *out = l;
    return limit > 0;
}

// Host repacker. src: N rows of K / 256 blocks in the file's own layout. dst: packed_bytes() zeroed bytes. Rows [first, last) are written;
// ranges that start and end at multiples of 64 rows touch different bytes, so several threads can share one matrix.
// (A template only because nvcc gives lambdas in plain functions unused typedefs, which -Wall reports.)
template <int = 0>
inline bool repack(Format f, const std::uint8_t* src, int N, int K, const std::uint8_t* magnitudes, const Levels& lv, std::uint8_t* dst, int first = 0,
                   int last = -1) {
    if (N < 1 || K < 256 || K % 256 != 0) return false;
    const FormatInfo info = format_info(f);
    const Geometry g = geometry(f, N);
    std::uint8_t level[64] = {};
    for (int i = 0; i < lv.count; ++i) level[lv.value[i]] = static_cast<std::uint8_t>(i);
    const auto or_word = [](std::uint8_t* p, std::uint32_t v) {
        std::uint32_t w;
        std::memcpy(&w, p, 4);
        w |= v;
        std::memcpy(p, &w, 4);
    };
    const auto parity8 = [](unsigned s7) {
        unsigned p = s7 ^ (s7 >> 4);
        p ^= p >> 2;
        p ^= p >> 1;
        return s7 | (p & 1u) << 7;
    };
    if (last < 0) last = N;
    for (int n = first; n < last; ++n) {
        for (int sb = 0; sb < K / 256; ++sb) {
            const std::uint8_t* b = src + (static_cast<std::size_t>(n) * (K / 256) + sb) * info.block_bytes;
            std::uint8_t* out = dst + static_cast<std::size_t>(sb) * g.super;
            std::memcpy(out + static_cast<std::size_t>(n) * info.head, b, info.head);
            for (int grp = 0; grp < 8; ++grp) {
                std::uint8_t* go = out + g.head + static_cast<std::size_t>(grp) * g.group;
                std::uint8_t idx[32];
                unsigned scale = 0;
                const auto coded = [&](int first_col, int count, const std::uint8_t* mag, unsigned sign, int sign_at) {
                    for (int j = 0; j < count; ++j) idx[first_col + j] = static_cast<std::uint8_t>(level[mag[j]] | ((sign >> j) & 1u) << sign_at);
                };
                if (f == Format::IQ2_XXS) {
                    const std::uint8_t* p = b + 2 + 8 * grp;
                    std::uint32_t v;
                    std::memcpy(&v, p + 4, 4);
                    for (int c = 0; c < 4; ++c) coded(8 * c, 8, magnitudes + 8 * p[c], parity8((v >> (7 * c)) & 127u), 2);
                    scale = v >> 28;
                } else if (f == Format::IQ2_S) {
                    for (int c = 0; c < 4; ++c) {
                        const int i = 4 * grp + c;
                        const unsigned code = b[2 + i] | ((b[66 + grp] >> (2 * c)) & 3u) << 8;
                        coded(8 * c, 8, magnitudes + 8 * code, b[34 + i], 2);
                    }
                    scale = b[74 + grp];  // low nibble: columns 0-15, high nibble: 16-31
                } else if (f == Format::IQ3_XXS) {
                    std::uint32_t v;
                    std::memcpy(&v, b + 66 + 4 * grp, 4);
                    for (int c = 0; c < 8; ++c) coded(4 * c, 4, magnitudes + 4 * b[2 + 8 * grp + c], parity8((v >> (7 * (c / 2))) & 127u) >> (4 * (c & 1)), 3);
                    scale = v >> 28;
                } else if (f == Format::IQ3_S) {
                    for (int c = 0; c < 8; ++c) {
                        const unsigned code = b[2 + 8 * grp + c] | ((b[66 + grp] >> c) & 1u) << 8;
                        coded(4 * c, 4, magnitudes + 4 * code, b[74 + 4 * grp + c / 2] >> (4 * (c & 1)), 3);
                    }
                    scale = (b[106 + grp / 2] >> (4 * (grp & 1))) & 15u;
                } else if (f == Format::Q4_K) {
                    const std::uint8_t *s = b + 4, *q = b + 16 + 32 * (grp / 2);
                    const int i = grp & 3;
                    const unsigned sc = grp < 4 ? s[i] & 63u : (s[8 + i] & 15u) | (s[i] >> 6) << 4;
                    const unsigned mn = grp < 4 ? s[4 + i] & 63u : (s[8 + i] >> 4) | (s[4 + i] >> 6) << 4;
                    scale = sc | mn << 6;
                    for (int j = 0; j < 32; ++j) idx[j] = (grp & 1) ? q[j] >> 4 : q[j] & 15;
                } else {
                    const std::uint8_t* p = b + 34 * grp;
                    scale = p[0] | p[1] << 8;
                    std::memcpy(idx, p + 2, 32);
                }
                // scales
                if (f == Format::Q8_0) {
                    std::memcpy(go + 2 * n, b + 34 * grp, 2);
                } else if (f == Format::Q4_K) {
                    std::uint8_t* pair = go + 48 * (n >> 5);
                    const int t = (n >> 4) & 1, at = 12 * (n & 15), w = at >> 5, sh = at & 31;
                    const auto word = [&](int i) { return i < 4 ? pair + 16 * t + 4 * i : pair + 32 + 8 * t + 4 * (i - 4); };
                    or_word(word(w), scale << sh);
                    if (sh > 20) or_word(word(w + 1), scale >> (32 - sh));
                } else {
                    go[n >> 1] |= static_cast<std::uint8_t>((scale & 15u) << (4 * (n & 1)));
                    if (f == Format::IQ2_S) go[g.rows / 2 + (n >> 1)] |= static_cast<std::uint8_t>((scale >> 4) << (4 * (n & 1)));
                }
                // columns
                for (int j = 0; j < 32; ++j) {
                    std::uint8_t* run = go + g.scales + static_cast<std::size_t>(j) * g.column;
                    if (info.bits == 8) {
                        run[n] = idx[j];
                    } else if (info.bits == 4) {
                        run[n >> 1] |= static_cast<std::uint8_t>(idx[j] << (4 * (n & 1)));
                    } else {
                        std::uint8_t* pair = run + 24 * (n >> 6);
                        const int t = (n >> 5) & 1, r = n & 31;
                        const auto word = [&](int i) { return i < 2 ? pair + 8 * t + 4 * i : pair + 16 + 4 * t; };
                        if (r < 24) {
                            or_word(word(r >> 3), static_cast<std::uint32_t>(idx[j]) << (4 * (r & 7)));
                        } else {
                            for (int i = 0; i < 3; ++i) or_word(word(i), ((idx[j] >> i) & 1u) << (4 * (r - 24) + 3));
                        }
                    }
                }
            }
        }
    }
    return true;
}

// ============================================================================
// Device: small helpers
// ============================================================================
// prmt with the sign mode spelled out: a selector nibble 8 + i gives 0x00 or 0xFF, the sign of byte i.
__device__ __forceinline__ std::uint32_t prmt(std::uint32_t a, std::uint32_t b, std::uint32_t sel) {
    std::uint32_t r;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(sel));
    return r;
}

// Starts a copy from global to shared memory. 16 bytes go through the L2 only; the smaller sizes exist only with the L1.
template <int BYTES>
__device__ __forceinline__ void copy_async(const void* dst, const void* src) {
    const std::uint32_t d = static_cast<std::uint32_t>(__cvta_generic_to_shared(dst));
    if constexpr (BYTES == 16) asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(d), "l"(src) : "memory");
    else if constexpr (BYTES == 8) asm volatile("cp.async.ca.shared.global [%0], [%1], 8;" ::"r"(d), "l"(src) : "memory");
    else asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" ::"r"(d), "l"(src) : "memory");
}
__device__ __forceinline__ void copy_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
// Waits for the calling thread's groups except the newest `newer`.
__device__ __forceinline__ void copy_wait(int newer) {
    if (newer == 0) asm volatile("cp.async.wait_group 0;" ::: "memory");
    else if (newer == 1) asm volatile("cp.async.wait_group 1;" ::: "memory");
    else if (newer == 2) asm volatile("cp.async.wait_group 2;" ::: "memory");
    else asm volatile("cp.async.wait_group 3;" ::: "memory");
}

// out[j] = byte j of each of the four words.
__device__ __forceinline__ void transpose4(const std::uint32_t (&x)[4], std::uint32_t (&out)[4]) {
    const std::uint32_t a = __byte_perm(x[0], x[1], 0x5140), b = __byte_perm(x[0], x[1], 0x7362);
    const std::uint32_t c = __byte_perm(x[2], x[3], 0x5140), d = __byte_perm(x[2], x[3], 0x7362);
    out[0] = __byte_perm(a, c, 0x5410);
    out[1] = __byte_perm(a, c, 0x7632);
    out[2] = __byte_perm(b, d, 0x5410);
    out[3] = __byte_perm(b, d, 0x7632);
}

// Eight rows of 4-bit entries from four columns: sel[i] holds the four entries of two rows, 16 bits each, ready to be a PRMT selector.
// Rows of sel[0..3]: (0, 2), (4, 6), (1, 3), (5, 7).
__device__ __forceinline__ void selectors(const std::uint32_t (&x)[4], std::uint32_t (&sel)[4]) {
    constexpr std::uint32_t lo = 0x0F0F0F0Fu;
    const std::uint32_t a = (x[0] & lo) | ((x[1] << 4) & ~lo), b = ((x[0] >> 4) & lo) | (x[1] & ~lo);
    const std::uint32_t c = (x[2] & lo) | ((x[3] << 4) & ~lo), d = ((x[2] >> 4) & lo) | (x[3] & ~lo);
    sel[0] = __byte_perm(a, c, 0x5140);
    sel[1] = __byte_perm(a, c, 0x7362);
    sel[2] = __byte_perm(b, d, 0x5140);
    sel[3] = __byte_perm(b, d, 0x7362);
}
__device__ __forceinline__ constexpr int selector_row(int i) { return (i & 4 ? 1 : 0) + (i & 2 ? 4 : 0) + (i & 1 ? 2 : 0); }

__device__ __forceinline__ float half_bits(std::uint32_t v) { return __half2float(__ushort_as_half(static_cast<unsigned short>(v))); }

// ============================================================================
// Device: formats
// ============================================================================
// They read a tile of ROWS rows from shared memory, kChunk rows at a time (chunk k: rows k * kChunk ...).
//   piece()    where piece p of a tile's part of a column run starts in the run (pieces lie one after the other in shared memory)
//   expand()   four columns, RUN bytes apart, to one word per row with the four weights as signed bytes, each plus kBias. Row i of the
//              result is row row_of(i) of the chunk
//   Scale      load() reads the raw fields of a chunk, get() gives scale and offset of its row i
struct IqScale {
    uint4 h;
    std::uint32_t s;
    __device__ __forceinline__ void load(const std::uint8_t* head, const std::uint8_t* scales, int k) {
        h = *reinterpret_cast<const uint4*>(head + 16 * k);
        s = *reinterpret_cast<const std::uint32_t*>(scales + 4 * k);
    }
    __device__ __forceinline__ void get(int i, const Levels& lv, float& scale, float& off) const {
        const std::uint32_t w = i < 2 ? h.x : i < 4 ? h.y : i < 6 ? h.z : h.w, n = (s >> (4 * i)) & 15u;
        scale = half_bits((i & 1) ? w >> 16 : w & 0xFFFFu) * lv.unit * static_cast<float>(static_cast<int>(2 * n + 1));
        off = 0.0f;
    }
};

struct Iq2Format {
    static constexpr int kChunk = 8, kBias = 0;
    using Scale = IqScale;
    template <int ROWS>
    static __device__ __forceinline__ std::uint32_t piece(int tile, int p, int bytes) {
        if constexpr (ROWS == 32) return 24 * (tile >> 1) + (p < 2 ? 8 * (tile & 1) + 4 * p : 16 + 4 * (tile & 1));
        else return static_cast<std::uint32_t>(tile * (ROWS * 3 / 8) + p * bytes);
    }
    template <int ROWS, int RUN>
    static __device__ __forceinline__ void expand(const std::uint8_t* run, int k, const Levels& lv, std::uint32_t (&row)[8]) {
        const int g = k >> 2, pair = ROWS == 32 ? 0 : 24 * (g >> 1), lo = ROWS == 32 ? 0 : 8 * (g & 1), hi = ROWS == 32 ? 8 : 16 + 4 * (g & 1), c = k & 3;
        std::uint32_t x[4], sel[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const std::uint8_t* p = run + i * RUN + pair;
            if (c < 3) {
                x[i] = *reinterpret_cast<const std::uint32_t*>(p + (c < 2 ? lo + 4 * c : hi));
            } else {
                const std::uint32_t *ab = reinterpret_cast<const std::uint32_t*>(p + lo), a = ab[0], b = ab[1];  // 4-byte aligned only
                const std::uint32_t t = ((a >> 3) & 0x11111111u) | ((b >> 2) & ~0x11111111u);
                x[i] = (t & 0x33333333u) | ((*reinterpret_cast<const std::uint32_t*>(p + hi) >> 1) & ~0x33333333u);
            }
        }
        selectors(x, sel);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const std::uint32_t s = sel[i] & 0x77777777u;
            row[2 * i] = prmt(lv.t[0], lv.t[1], s);
            row[2 * i + 1] = prmt(lv.t[0], lv.t[1], s >> 16);
        }
    }
    static __device__ __forceinline__ constexpr int row_of(int i) { return selector_row(i); }
};

template <int RUN>
__device__ __forceinline__ void load4(const std::uint8_t* run, int word, std::uint32_t (&x)[4]) {
#pragma unroll
    for (int i = 0; i < 4; ++i) x[i] = *reinterpret_cast<const std::uint32_t*>(run + i * RUN + 4 * word);
}

// Four index bits, the top one the sign. One PRMT looks up 64 + v where the sign bit is clear and gives 0 elsewhere (the selector's top bit
// asks for the sign of a table byte, and all table bytes are below 128); the other one, with the sign bits flipped, gives 64 - v for the
// negative weights. OR joins them to weight + 64.
struct Iq3Format {
    static constexpr int kChunk = 8, kBias = 64;
    using Scale = IqScale;
    template <int ROWS>
    static __device__ __forceinline__ std::uint32_t piece(int tile, int p, int bytes) { return static_cast<std::uint32_t>(tile * (ROWS / 2) + p * bytes); }
    template <int ROWS, int RUN>
    static __device__ __forceinline__ void expand(const std::uint8_t* run, int k, const Levels& lv, std::uint32_t (&row)[8]) {
        std::uint32_t x[4], sel[4];
        load4<RUN>(run, k, x);
        selectors(x, sel);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const std::uint32_t s = sel[i], f = s ^ 0x88888888u;
            row[2 * i] = prmt(lv.t[0], lv.t[1], s) | prmt(lv.t[2], lv.t[3], f);
            row[2 * i + 1] = prmt(lv.t[0], lv.t[1], s >> 16) | prmt(lv.t[2], lv.t[3], f >> 16);
        }
    }
    static __device__ __forceinline__ constexpr int row_of(int i) { return selector_row(i); }
};

struct Q4kFormat {
    static constexpr int kChunk = 8, kBias = 0;
    struct Scale {
        uint4 h[2];
        std::uint32_t p[3];
        __device__ __forceinline__ void load(const std::uint8_t* head, const std::uint8_t* scales, int k) {
            h[0] = reinterpret_cast<const uint4*>(head + 32 * k)[0];
            h[1] = reinterpret_cast<const uint4*>(head + 32 * k)[1];
            const std::uint8_t* pair = scales + 48 * (k >> 2);  // 8 rows are three words: 0-2 or 3-5 of their 16 rows
            const int t = (k >> 1) & 1;
            const bool odd = (k & 1) != 0;
            p[0] = *reinterpret_cast<const std::uint32_t*>(pair + 16 * t + (odd ? 12 : 0));
            p[1] = *reinterpret_cast<const std::uint32_t*>(pair + (odd ? 32 + 8 * t : 16 * t + 4));
            p[2] = *reinterpret_cast<const std::uint32_t*>(pair + (odd ? 36 + 8 * t : 16 * t + 8));
        }
        __device__ __forceinline__ void get(int i, const Levels&, float& scale, float& off) const {
            const int at = 12 * i, w = at >> 5, sh = at & 31;
            const std::uint32_t v = sh > 20 ? __funnelshift_rc(p[w], p[w < 2 ? w + 1 : w], sh) : p[w] >> sh;
            const uint4& q = h[i >> 2];
            const std::uint32_t d = (i & 3) == 0 ? q.x : (i & 3) == 1 ? q.y : (i & 3) == 2 ? q.z : q.w;
            scale = half_bits(d & 0xFFFFu) * static_cast<float>(static_cast<int>(v & 63u));
            off = half_bits(d >> 16) * static_cast<float>(static_cast<int>((v >> 6) & 63u));
        }
    };
    template <int ROWS>
    static __device__ __forceinline__ std::uint32_t piece(int tile, int p, int bytes) { return static_cast<std::uint32_t>(tile * (ROWS / 2) + p * bytes); }
    template <int ROWS, int RUN>
    static __device__ __forceinline__ void expand(const std::uint8_t* run, int k, const Levels&, std::uint32_t (&row)[8]) {
        std::uint32_t x[4], t[4];
        load4<RUN>(run, k, x);
        transpose4(x, t);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            row[2 * i] = t[i] & 0x0F0F0F0Fu;
            row[2 * i + 1] = (t[i] >> 4) & 0x0F0F0F0Fu;
        }
    }
    static __device__ __forceinline__ constexpr int row_of(int i) { return i; }
};

struct Q80Format {
    static constexpr int kChunk = 4, kBias = 0;
    struct Scale {
        uint2 h;
        __device__ __forceinline__ void load(const std::uint8_t*, const std::uint8_t* scales, int k) { h = *reinterpret_cast<const uint2*>(scales + 8 * k); }
        __device__ __forceinline__ void get(int i, const Levels&, float& scale, float& off) const {
            const std::uint32_t w = i < 2 ? h.x : h.y;
            scale = half_bits((i & 1) ? w >> 16 : w & 0xFFFFu);
            off = 0.0f;
        }
    };
    template <int ROWS>
    static __device__ __forceinline__ std::uint32_t piece(int tile, int p, int bytes) { return static_cast<std::uint32_t>(tile * ROWS + p * bytes); }
    template <int ROWS, int RUN>
    static __device__ __forceinline__ void expand(const std::uint8_t* run, int k, const Levels&, std::uint32_t (&row)[4]) {
        std::uint32_t x[4];
        load4<RUN>(run, k, x);
        transpose4(x, row);
    }
    static __device__ __forceinline__ constexpr int row_of(int i) { return i; }
};

template <Format F> struct DeviceFormat;
template <> struct DeviceFormat<Format::IQ2_XXS> : Iq2Format { static constexpr int kCols = 32; };
template <> struct DeviceFormat<Format::IQ2_S> : Iq2Format { static constexpr int kCols = 16; };  // one scale per 16 columns
template <> struct DeviceFormat<Format::IQ3_XXS> : Iq3Format { static constexpr int kCols = 32; };
template <> struct DeviceFormat<Format::IQ3_S> : Iq3Format { static constexpr int kCols = 32; };
template <> struct DeviceFormat<Format::Q4_K> : Q4kFormat { static constexpr int kCols = 32; };
template <> struct DeviceFormat<Format::Q8_0> : Q80Format { static constexpr int kCols = 32; };

// ============================================================================
// Device: activations
// ============================================================================
// load_group() reads 32 activations, stores them as integers q with their meta data in shared memory, and returns the mask of nonzero q's.
// A Quad holds the q's of four columns; Sum is an exact integer sum of weight * q.
template <typename Act> struct ActTraits;
template <> struct ActTraits<ActQ81> {
    using Elem = std::int8_t;
    struct Quad { std::uint32_t q; };
    using Sum = int;
    static const void* pointer(const ActQ81& x) { return (reinterpret_cast<std::uintptr_t>(x.meta) & 15u) != 0 ? nullptr : x.q; }
    static __device__ __forceinline__ std::uint32_t load_group(const ActQ81& x, std::size_t row, int K, int group, Elem* q, Q81Meta* meta) {
        const uint4* src = reinterpret_cast<const uint4*>(x.q + row * K + 32 * group);
        const uint4 v[2] = {src[0], src[1]};
        *meta = x.meta[row * (K >> 5) + group];
        std::uint32_t m = 0;
#pragma unroll
        for (int i = 1; i >= 0; --i) {
            reinterpret_cast<uint4*>(q)[i] = v[i];
            const std::uint32_t w[4] = {v[i].x, v[i].y, v[i].z, v[i].w};
#pragma unroll
            for (int k = 3; k >= 0; --k) {
                const std::uint32_t nonzero = (((w[k] & 0x7F7F7F7Fu) + 0x7F7F7F7Fu) | w[k]) & 0x80808080u;
                m = __funnelshift_lc(nonzero * 0x00204081u, m, 4);
            }
        }
        return m;
    }
    static __device__ __forceinline__ Quad quad(int a, int b, int c, int d) {
        return {__byte_perm(__byte_perm(static_cast<unsigned>(a), static_cast<unsigned>(b), 0x0040), __byte_perm(static_cast<unsigned>(c), static_cast<unsigned>(d), 0x0040), 0x5410)};
    }
    static __device__ __forceinline__ Sum zero() { return 0; }
    static __device__ __forceinline__ void add(Sum& s, std::uint32_t weights, const Quad& x) { s = dp4a_ss(weights, x.q, s); }
    static __device__ __forceinline__ float value(const Sum& s, const Sum& bias) { return static_cast<float>(s - bias); }
};

// FP32 activations become 22-bit integers relative to the largest one of their 32, so the rounding error is below 2^-22 of that maximum:
// q = 128 * hi + lo with 15-bit hi (dp2a) and 7-bit lo (dp4a). The kernel does this itself; no list of columns is needed from the caller.
template <> struct ActTraits<ActF32> {
    using Elem = std::int32_t;
    struct Quad { std::uint32_t hi0, hi1, lo; };
    struct Sum { int hi, lo; };
    static const void* pointer(const ActF32& x) { return x.x; }
    static __device__ __forceinline__ std::uint32_t load_group(const ActF32& x, std::size_t row, int K, int group, Elem* q, Q81Meta* meta) {
        const float4* src = reinterpret_cast<const float4*>(x.x + row * K + 32 * group);
        float4 v[8];
        float top = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) v[i] = src[i];
#pragma unroll
        for (int i = 0; i < 8; ++i) top = fmaxf(top, fmaxf(fmaxf(fabsf(v[i].x), fabsf(v[i].y)), fmaxf(fabsf(v[i].z), fabsf(v[i].w))));
        const float inv = top > 1e-30f ? 2097151.0f / top : 0.0f;
        std::uint32_t m = 0;
        int sum = 0;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int4 r = make_int4(round_to_int(v[i].x * inv), round_to_int(v[i].y * inv), round_to_int(v[i].z * inv), round_to_int(v[i].w * inv));
            reinterpret_cast<int4*>(q)[i] = r;
            sum += r.x + r.y + r.z + r.w;
            m |= ((r.x != 0 ? 1u : 0u) | (r.y != 0 ? 2u : 0u) | (r.z != 0 ? 4u : 0u) | (r.w != 0 ? 8u : 0u)) << (4 * i);
        }
        *meta = {top > 1e-30f ? top * (1.0f / 2097151.0f) : 0.0f, sum};
        return m;
    }
    static __device__ __forceinline__ Quad quad(int a, int b, int c, int d) {
        const auto hi = [](int v) { return static_cast<unsigned>((v + 64) >> 7); };
        const auto lo = [](int v) { return static_cast<unsigned>(((v + 64) & 127) - 64); };
        return {__byte_perm(hi(a), hi(b), 0x5410), __byte_perm(hi(c), hi(d), 0x5410), __byte_perm(__byte_perm(lo(a), lo(b), 0x0040), __byte_perm(lo(c), lo(d), 0x0040), 0x5410)};
    }
    static __device__ __forceinline__ Sum zero() { return {0, 0}; }
    static __device__ __forceinline__ void add(Sum& s, std::uint32_t weights, const Quad& x) {
        s.hi = dp2a_hi_ss(x.hi1, weights, dp2a_lo_ss(x.hi0, weights, s.hi));
        s.lo = dp4a_ss(weights, x.lo, s.lo);
    }
    static __device__ __forceinline__ float value(const Sum& s, const Sum& bias) {
        return fmaf(static_cast<float>(s.hi - bias.hi), 128.0f, static_cast<float>(s.lo - bias.lo));
    }
};

// ============================================================================
// Kernel
// ============================================================================
// Sums CNT values over lanes that differ in the bits OFF, OFF / 2, ..., LOW of their number: the lanes exchange halves, so each keeps
// CNT / 2 values after one step. Returns the index of the first value this lane ends with.
template <int CNT, int OFF, int LOW>
__device__ __forceinline__ int fold(float* v, int lane) {
    if constexpr (OFF >= LOW) {
        const bool upper = (lane & OFF) != 0;
        if constexpr (CNT > 1) {
#pragma unroll
            for (int i = 0; i < CNT / 2; ++i) {
                const float keep = upper ? v[i + CNT / 2] : v[i], give = upper ? v[i] : v[i + CNT / 2];
                v[i] = keep + __shfl_xor_sync(0xFFFFFFFFu, give, OFF);
            }
            return (upper ? CNT / 2 : 0) + fold<CNT / 2, OFF / 2, LOW>(v, lane);
        } else {
            v[0] += __shfl_xor_sync(0xFFFFFFFFu, v[0], OFF);
            return fold<1, OFF / 2, LOW>(v, lane);
        }
    } else {
        return 0;
    }
}

// What one warp keeps of a step in shared memory: for each of its 32 / LR units the q's, the active column runs and the scales, then the
// heads that the units share.
template <Format F, typename Act, int R, int LR, int SLOTS>
struct Stage {
    static constexpr FormatInfo kInfo = format_info(F);
    static constexpr int kCols = DeviceFormat<F>::kCols, kRows = R * LR, kUnits = 32 / LR;
    static constexpr int kRun = kRows * kInfo.bits / 8, kPiece = kRun % 16 == 0 ? 16 : kRows / 8, kPieces = kRun / kPiece;
    static constexpr int kScales = kRows * kInfo.scale_bits * kCols / 256, kHead = kRows * kInfo.head;
    static constexpr int kQuads = SLOTS / 4 * static_cast<int>(sizeof(typename ActTraits<Act>::Quad));
    static constexpr int kRunsAt = (kQuads + 15) / 16 * 16, kScalesAt = (kRunsAt + SLOTS * kRun + 15) / 16 * 16, kUnit = kScalesAt + kScales;
    static constexpr int kBytes = kUnits * kUnit + kHead;
    // Running sums per lane that stay in registers. The others live in shared memory, so that every variant fits into 64 registers.
    static constexpr int kInRegs = R > 8 && kInfo.max_levels > 0 && std::is_same<Act, ActF32>::value ? 8 : R == 32 ? 24 : R;
    static constexpr int kHeld = 32 * (R - kInRegs) * 4;
};

template <typename Act>
struct Args {
    GroupedGemv<Act> g;
    float* partial;          // nullptr: one block computes a whole result row and writes y itself
    std::uint32_t* arrived;  // per row tile of the result: blocks that have written their partial sums
    Geometry geo;
    Levels lv;
    int steps, part_steps;   // steps of 32 / LR column units in a row of W, and in one of its 1 << part_log2 parts
    int part_log2, stages, stage_bytes, off_stage;
    bool early;
};

// Grid: x = tile of R * LR rows, y = activation row m and part of K, z = expert slot. LR lanes share a unit of kCols columns and split its
// rows, so a warp works on 32 / LR neighbouring units per step. It copies the active columns of the next steps to shared memory while it
// multiplies the current one: loads in flight cost no registers. The M rows are independent problems, so M changes no bit of a result;
// columns that several rows need come from DRAM once and from the L2 afterwards.
// Loops with a run-time stride carry "unroll 1": an unrolled one would compute its trip count with an integer division, which needs F2I.
// With more than one part or sum = true the last block of a row tile to arrive adds all partial sums, in a fixed order.
template <Format F, typename Act, int R, int LR, int SLOTS, int REGS>
__global__ __maxnreg__(REGS) void zeroskip_kernel(const Args<Act> a) {
    using T = DeviceFormat<F>;
    using X = ActTraits<Act>;
    using S = Stage<F, Act, R, LR, SLOTS>;
    using Elem = typename X::Elem;
    using Quad = typename X::Quad;
    constexpr int kCols = T::kCols, kUnits = S::kUnits, kRows = S::kRows, kChunk = T::kChunk, kGroups = kUnits * kCols / 32;
    static_assert(SLOTS / 4 <= LR && kUnits * kCols <= 256);
    extern __shared__ unsigned char smem[];

    const int tid = static_cast<int>(threadIdx.x), threads = static_cast<int>(blockDim.x), lane = tid & 31, warp = tid >> 5, warps = threads >> 5;
    const int sub = lane & (LR - 1), ui = lane / LR;
    const int tile = static_cast<int>(blockIdx.x), m = static_cast<int>(blockIdx.y) >> a.part_log2, part = static_cast<int>(blockIdx.y) & ((1 << a.part_log2) - 1);
    const int e = static_cast<int>(blockIdx.z), slot_row = e * a.g.M + m;

    // Wait, fence, trigger: safe for a later kernel that reads the same inputs. This kernel never triggers before its own wait.
    pdl_wait();
    if (a.early && warp == 0) {  // before any load of this warp: a fence waits for the loads in flight
        __threadfence();
        pdl_trigger();
    }

    // Activations of this part and the expert's address: independent of each other, so requested together.
    const int step0 = part * a.part_steps, step1 = min(step0 + a.part_steps, a.steps), group0 = step0 * kGroups, groups = max(step1 - step0, 0) * kGroups;
    Elem* xs = reinterpret_cast<Elem*>(smem);  // first, because it is read 16 bytes at a time
    Q81Meta* metas = reinterpret_cast<Q81Meta*>(xs + 32 * a.part_steps * kGroups);
    std::uint32_t* masks = reinterpret_cast<std::uint32_t*>(metas + a.part_steps * kGroups);
#pragma unroll 1
    for (int i = tid; i < groups; i += threads) {
        const int k = group0 + i;
        if (k < a.g.K >> 5) masks[i] = X::load_group(a.g.x, a.g.shared_x ? m : slot_row, a.g.K, k, xs + 32 * i, metas + i);
        else masks[i] = 0;
    }
    bool run = true;
    const std::uint8_t* W = a.g.dense;
    if (a.g.experts.ptr != nullptr) {
        const int id = a.g.experts.ids[e];
        run = id >= 0;
        if (run) W = a.g.experts.ptr[id];
    }
    const bool empty = !run;
    if (run && a.g.sum && a.g.gate != nullptr) run = a.g.gate[slot_row] != 0.0f;  // the sum does not read this row

    float* red = reinterpret_cast<float*>(smem);
    if (run) {
        __syncthreads();
        std::uint8_t* const ring = smem + a.off_stage + warp * a.stages * a.stage_bytes;

        // Requests up to SLOTS columns of each unit of a step, starting with the lowest bit of mask, and with `scales` its scales.
        const auto request = [&](std::uint8_t* stage, int step, std::uint32_t mask, bool scales) {
            const int u = step * kUnits + ui, group = kCols == 32 ? u : u >> 1;
            const std::uint8_t* super = W + static_cast<std::size_t>(group >> 3) * a.geo.super;
            const std::uint8_t* grp = super + a.geo.head + static_cast<std::size_t>(group & 7) * a.geo.group;
            const std::uint8_t* cols = grp + a.geo.scales + (kCols == 16 ? static_cast<std::size_t>(u & 1) * 16 * a.geo.column : 0);
            const Elem* q = xs + 32 * (group - group0) + (kCols == 16 ? 16 * (u & 1) : 0);
            std::uint8_t* unit = stage + ui * S::kUnit;
#pragma unroll
            for (int b = 0; b < SLOTS / 4; ++b) {
                if (mask == 0) break;
                int v[4];
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    v[i] = 0;
                    if (mask != 0) {
                        const int j = __clz(__brev(mask));
                        mask &= mask - 1;
                        const std::uint8_t* src = cols + static_cast<std::size_t>(j) * a.geo.column;
#pragma unroll
                        for (int c = 0; c < (S::kPieces + LR - 1) / LR; ++c) {
                            const int p = c * LR + sub;
                            if (p < S::kPieces) copy_async<S::kPiece>(unit + S::kRunsAt + (4 * b + i) * S::kRun + p * S::kPiece, src + T::template piece<kRows>(tile, p, S::kPiece));
                        }
                        if (sub == b) v[i] = q[j];
                    }
                }
                if (sub == b) reinterpret_cast<Quad*>(unit)[b] = X::quad(v[0], v[1], v[2], v[3]);
            }
            if (scales) {
                const std::uint8_t* src = grp + (kCols == 16 ? (u & 1) * (a.geo.rows >> 1) : 0) + tile * S::kScales;
#pragma unroll
                for (int c = 0; c < (S::kScales / 16 + LR - 1) / LR; ++c) {
                    const int p = c * LR + sub;
                    if (p < S::kScales / 16) copy_async<16>(unit + S::kScalesAt + 16 * p, src + 16 * p);
                }
            }
        };
        const auto mask_of = [&](int step) {
            const int u = step * kUnits + ui - step0 * kUnits;
            return kCols == 32 ? masks[u] : (masks[u >> 1] >> (16 * (u & 1))) & 0xFFFFu;
        };
        const auto prefetch = [&](std::uint8_t* stage, int step) {
            if (step < step1) {
                const std::uint32_t mask = mask_of(step);
                request(stage, step, mask, mask != 0);
                if constexpr (S::kHead > 0) {
                    if (__any_sync(0xFFFFFFFFu, mask != 0)) {
                        const std::uint8_t* src = W + static_cast<std::size_t>((step * kGroups) >> 3) * a.geo.super + tile * S::kHead;
#pragma unroll
                        for (int c = 0; c < (S::kHead / 16 + 31) / 32; ++c) {
                            const int p = 32 * c + lane;
                            if (p < S::kHead / 16) copy_async<16>(stage + kUnits * S::kUnit + 16 * p, src + 16 * p);
                        }
                    }
                }
            }
            copy_commit();
        };

        float acc[R];
#pragma unroll
        for (int r = 0; r < R; ++r) acc[r] = 0.0f;
        float4* const held = reinterpret_cast<float4*>(smem + a.off_stage + warps * a.stages * a.stage_bytes + warp * S::kHeld) + lane * (R - S::kInRegs) / 4;
#pragma unroll
        for (int i = 0; i < (R - S::kInRegs) / 4; ++i) held[i] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (int s = 0; s < a.stages; ++s) prefetch(ring + s * a.stage_bytes, step0 + warp + s * warps);

        std::uint8_t* stage = ring;
#pragma unroll 1
        for (int step = step0 + warp; step < step1; step += warps) {
            copy_wait(a.stages - 1);
            __syncwarp();
            std::uint32_t mask = mask_of(step);
            const Q81Meta mt = metas[(step - step0) * kGroups + ui * kCols / 32];
            float offset_sum = static_cast<float>(mt.sum);
            const std::uint8_t *unit = stage + ui * S::kUnit, *head = stage + kUnits * S::kUnit;
            while (true) {
                const int n = __popc(mask);
                if (n != 0) {
#pragma unroll
                    for (int c = 0; c < R / kChunk; ++c) {
                        const int k = sub * (R / kChunk) + c;
                        typename X::Sum d[kChunk], bias = X::zero();
#pragma unroll
                        for (int i = 0; i < kChunk; ++i) d[i] = X::zero();
#pragma unroll
                        for (int b = 0; b < SLOTS / 4; ++b) {
                            if (n > 4 * b) {
                                const Quad x = reinterpret_cast<const Quad*>(unit)[b];
                                std::uint32_t row[kChunk];
                                T::template expand<kRows, S::kRun>(unit + S::kRunsAt + 4 * b * S::kRun, k, a.lv, row);
#pragma unroll
                                for (int i = 0; i < kChunk; ++i) X::add(d[i], row[i], x);
                                if constexpr (T::kBias != 0) X::add(bias, 0x01010101u * T::kBias, x);
                            }
                        }
                        typename T::Scale sc;
                        sc.load(head, unit + S::kScalesAt, k);
                        if constexpr (R > S::kInRegs) {
                            if (c * kChunk >= S::kInRegs) {
#pragma unroll
                                for (int i = 0; i < kChunk / 4; ++i) {
                                    const float4 v = held[(c * kChunk - S::kInRegs) / 4 + i];
                                    float* t = acc + c * kChunk + 4 * i;
                                    t[0] = v.x, t[1] = v.y, t[2] = v.z, t[3] = v.w;
                                }
                            }
                        }
#pragma unroll
                        for (int i = 0; i < kChunk; ++i) {
                            const int r = T::row_of(i);
                            float scale, off;
                            sc.get(r, a.lv, scale, off);
                            float t = scale * X::value(d[i], bias);
                            if constexpr (F == Format::Q4_K) t -= off * offset_sum;
                            acc[c * kChunk + r] = fmaf(mt.scale, t, acc[c * kChunk + r]);
                        }
                        if constexpr (R > S::kInRegs) {
                            if (c * kChunk >= S::kInRegs) {
#pragma unroll
                                for (int i = 0; i < kChunk / 4; ++i) {
                                    const float* t = acc + c * kChunk + 4 * i;
                                    held[(c * kChunk - S::kInRegs) / 4 + i] = make_float4(t[0], t[1], t[2], t[3]);
                                }
                            }
                        }
                    }
                }
                if (!__any_sync(0xFFFFFFFFu, n > SLOTS)) break;
                // More active columns than slots: fetch the next ones into the same stage.
#pragma unroll
                for (int i = 0; i < SLOTS; ++i) mask &= mask - 1;
                offset_sum = 0.0f;
                request(stage, step, mask, false);
                copy_commit();
                copy_wait(0);
                __syncwarp();
            }
            prefetch(stage, step + a.stages * warps);
            stage = stage + a.stage_bytes == ring + a.stages * a.stage_bytes ? ring : stage + a.stage_bytes;
        }

        // Over the units of the warp, then over the warps of the block.
#pragma unroll
        for (int i = 0; i < (R - S::kInRegs) / 4; ++i) {
            const float4 v = held[i];
            float* t = acc + S::kInRegs + 4 * i;
            t[0] = v.x, t[1] = v.y, t[2] = v.z, t[3] = v.w;
        }
        const int first = fold<R, 16, LR>(acc, lane);
        __syncthreads();
        constexpr int kKeep = R > kUnits ? R / kUnits : 1;
#pragma unroll
        for (int i = 0; i < kKeep; ++i) red[warp * kRows + sub * R + first + i] = acc[i];
        __syncthreads();
#pragma unroll 1
        for (int r = tid; r < kRows; r += threads) {
            const int n = tile * kRows + r;
            float s = 0.0f;
#pragma unroll 1
            for (int w = 0; w < warps; w += 4) {  // four loads in flight
                float v[4];
#pragma unroll
                for (int i = 0; i < 4; ++i) v[i] = w + i < warps ? red[(w + i) * kRows + r] : 0.0f;
                s += (v[0] + v[1]) + (v[2] + v[3]);
            }
            if (a.partial != nullptr) a.partial[static_cast<std::size_t>((slot_row << a.part_log2) + part) * a.geo.rows + n] = s;
            else if (n < a.g.N) a.g.y[static_cast<std::size_t>(slot_row) * a.g.N + n] = s;
        }
    }

    if (a.partial != nullptr && (a.g.sum || !empty)) {
        const int experts = a.g.sum ? static_cast<int>(gridDim.z) : 1, terms = experts << a.part_log2, y_row = a.g.sum ? m : slot_row;
        std::uint32_t* last = reinterpret_cast<std::uint32_t*>(smem);
        __syncthreads();
        if (tid == 0) {
            __threadfence();
            std::uint32_t* count = a.arrived + static_cast<std::size_t>(y_row) * gridDim.x + tile;
            *last = atomicAdd(count, 1u) + 1u == static_cast<std::uint32_t>(terms) ? 1u : 0u;
            if (*last != 0) *count = 0;
        }
        __syncthreads();
        if (*last != 0) {
            __threadfence();
            __syncthreads();
            float *weight = reinterpret_cast<float*>(smem), *all = weight + ((experts + 3) & ~3);
#pragma unroll 1
            for (int i = tid; i < experts; i += threads) {
                const int k = a.g.sum ? i : e;
                const bool filled = a.g.experts.ptr == nullptr || a.g.experts.ids[k] >= 0;
                weight[i] = !filled ? 0.0f : a.g.sum && a.g.gate != nullptr ? a.g.gate[k * a.g.M + m] : 1.0f;
            }
#pragma unroll 1
            for (int i = tid; i < terms * (kRows / 4); i += threads) {
                const int term = i / (kRows / 4), at = i & (kRows / 4 - 1), k = a.g.sum ? term >> a.part_log2 : e, p = term & ((1 << a.part_log2) - 1);
                copy_async<16>(all + 4 * i, a.partial + static_cast<std::size_t>(((k * a.g.M + m) << a.part_log2) + p) * a.geo.rows + tile * kRows + 4 * at);
            }
            copy_commit();
            copy_wait(0);
            __syncthreads();
#pragma unroll 1
            for (int r = tid; r < kRows; r += threads) {
                float s = 0.0f;
                for (int t = 0; t < terms; ++t) {
                    const float w = weight[t >> a.part_log2];
                    if (w != 0.0f) s = fmaf(w, all[t * kRows + r], s);
                }
                const int n = tile * kRows + r;
                if (n < a.g.N) a.g.y[static_cast<std::size_t>(y_row) * a.g.N + n] = s;
            }
        }
    }
    if (!a.early && warp == 0) {
        __threadfence();
        pdl_trigger();
    }
}

// ============================================================================
// Host: configuration and launch
// ============================================================================
struct Config {
    Format format = Format::Q4_K;
    Levels levels;              // IQ formats, from make_levels()
    int rows = 16;              // R: rows per lane
    int lanes = 4;              // LR: lanes that share a column unit; a block computes R * LR rows
    int warps = 8;              // per block; launch() may use fewer, see effective_config()
    int stages = 2;             // steps a warp has in shared memory, 1..4
    int part_log2 = 0;          // splits K over 1 << part_log2 blocks
    bool early_trigger = true;  // PDL: let the next kernel start as soon as the inputs are complete
    void* scratch = nullptr;    // scratch_bytes() of device memory, zeroed once, needed for sum = true or part_log2 > 0. All launches of one
                                // stream can share it, whatever their shapes: the counters have a fixed place and are left at zero
    bool exact_shape = false;   // set by default_config(): exactly this format, activation type, M, N, K, number of experts and SM count was measured
};
// Columns that one unit requests at once. At 86% zeros more than that are active in about 2 of 10000 units; those take a second round.
constexpr int slots_of(Format f) { return f == Format::IQ2_S ? 8 : 12; }
constexpr int kMaxSmem = 101376;  // bytes of shared memory one block can get on this architecture

constexpr std::size_t kCounters = 65536;  // at the start of the scratch memory: one per result row and tile of rows

inline std::size_t scratch_bytes(const Config& c, int M, int N, int experts) {
    const std::size_t rows = static_cast<std::size_t>((N + kRowPad - 1) / kRowPad * kRowPad);
    return 4 * kCounters + (static_cast<std::size_t>(M) * experts << c.part_log2) * rows * sizeof(float);
}

template <typename Act>
struct Variant {
    void (*kernel)(Args<Act>) = nullptr;
    int stage_bytes = 0, held_bytes = 0;
};

// The compiled (R, LR) pairs. 32 rows per lane pay only for the 3-bit IQ2 weights, on cards with few SMs.
template <Format F, typename Act>
inline Variant<Act> pick_format(int rows, int lanes) {
    const auto v = [](auto r, auto l) -> Variant<Act> {
        constexpr int R = decltype(r)::value, L = decltype(l)::value;
        return {zeroskip_kernel<F, Act, R, L, slots_of(F), 64>, Stage<F, Act, R, L, slots_of(F)>::kBytes, Stage<F, Act, R, L, slots_of(F)>::kHeld};
    };
    using I8 = std::integral_constant<int, 8>;
    using I4 = std::integral_constant<int, 4>;
    using I16 = std::integral_constant<int, 16>;
    using I32 [[maybe_unused]] = std::integral_constant<int, 32>;
    if (rows == 8 && lanes == 4) return v(I8{}, I4{});
    if (rows == 8 && lanes == 8) return v(I8{}, I8{});
    if (rows == 16 && lanes == 4) return v(I16{}, I4{});
    if (rows == 16 && lanes == 8) return v(I16{}, I8{});
    if constexpr (F == Format::IQ2_XXS || F == Format::IQ2_S) {
        if (rows == 32 && lanes == 4) return v(I32{}, I4{});
    }
    return {};
}
// Only: the formats to compile kernels for, all if empty.
template <typename Act, Format... Only>
inline Variant<Act> pick_kernel(const Config& c) {
    const auto pick = [&c](auto tag) -> Variant<Act> {
        constexpr Format F = decltype(tag)::value;
        if constexpr (sizeof...(Only) == 0 || ((F == Only) || ...)) return pick_format<F, Act>(c.rows, c.lanes);
        else return {};
    };
    switch (c.format) {
        case Format::IQ2_XXS: return pick(std::integral_constant<Format, Format::IQ2_XXS>{});
        case Format::IQ2_S: return pick(std::integral_constant<Format, Format::IQ2_S>{});
        case Format::IQ3_XXS: return pick(std::integral_constant<Format, Format::IQ3_XXS>{});
        case Format::IQ3_S: return pick(std::integral_constant<Format, Format::IQ3_S>{});
        case Format::Q4_K: return pick(std::integral_constant<Format, Format::Q4_K>{});
        case Format::Q8_0: return pick(std::integral_constant<Format, Format::Q8_0>{});
    }
    return {};
}
// Measured with independent zeros and linked launches (sum = false): {rows, lanes, warps, stages, part_log2}, of all configurations within 2% of the best
// one at 86% zeros the fastest one at 50%; and the percentage of zeros from which the kernel was at least 2% faster than the fastest dense kernel, at
// that kernel's best setting on the card, in both halves of an ABBA test (101 = not even at 88%).
struct Tuned {
    Format format;
    bool fp32;  // FP32 activations instead of ActQ81
    int N, K, experts, M;
    signed char pick[6][5];  // by SM count, see kMeasuredSms
    signed char dense_below[7];  // by SM count, see kCutoffSms
};
constexpr int kMeasuredSms[6] = {36, 48, 70, 84, 170, 188};  // RTX 5060 Ti, 5070, 5070 Ti, 5080, 5090, PRO 6000
constexpr int kCutoffSms[7] = {30, 36, 48, 70, 84, 170, 188};  // the same and the RTX 5060
inline constexpr Tuned kTuned[] = {
// TABLE BEGIN
    {Format::IQ2_XXS, false, 768, 4096, 10, 1, {{32, 4, 6, 1, 0}, {16, 4, 8, 1, 0}, {32, 4, 6, 2, 0}, {16, 8, 16, 2, 0}, {16, 4, 16, 1, 0}, {16, 4, 16, 1, 0}}, {41, 46, 61, 65, 64, 55, 64}},
    {Format::IQ2_S, false, 768, 4096, 10, 1, {{32, 4, 8, 1, 0}, {32, 4, 6, 1, 1}, {32, 4, 16, 1, 0}, {32, 4, 16, 1, 0}, {16, 4, 12, 2, 0}, {16, 4, 12, 2, 0}}, {33, 35, 47, 51, 53, 67, 70}},
    {Format::IQ2_S, false, 5120, 2304, 6, 1, {{32, 4, 4, 1, 0}, {16, 8, 6, 1, 0}, {32, 4, 4, 1, 0}, {32, 4, 4, 1, 0}, {32, 4, 6, 1, 0}, {32, 4, 6, 1, 0}}, {38, 43, 41, 51, 47, 45, 48}},
    {Format::IQ3_XXS, false, 1536, 1536, 16, 1, {{16, 8, 6, 1, 0}, {16, 8, 6, 1, 0}, {16, 8, 4, 2, 0}, {16, 8, 4, 2, 0}, {8, 8, 4, 2, 0}, {8, 8, 4, 2, 0}}, {24, 36, 29, 42, 41, 47, 48}},
    {Format::IQ3_S, false, 768, 4096, 10, 1, {{16, 8, 6, 2, 0}, {8, 4, 6, 1, 0}, {16, 8, 12, 2, 0}, {16, 8, 12, 2, 0}, {8, 8, 12, 2, 0}, {8, 8, 12, 2, 0}}, {17, 29, 29, 32, 35, 45, 46}},
    {Format::IQ3_S, false, 5120, 2304, 6, 1, {{16, 8, 6, 1, 0}, {16, 8, 4, 1, 0}, {16, 8, 12, 1, 0}, {16, 8, 4, 2, 0}, {16, 8, 4, 2, 0}, {8, 8, 4, 3, 0}}, {18, 26, 22, 30, 31, 37, 46}},
    {Format::Q4_K, false, 768, 4096, 10, 1, {{16, 8, 8, 1, 0}, {8, 4, 6, 1, 0}, {16, 8, 12, 1, 0}, {16, 8, 8, 2, 0}, {8, 8, 12, 2, 0}, {8, 8, 12, 2, 0}}, {15, 11, 28, 27, 28, 43, 39}},
    {Format::Q4_K, false, 1536, 1536, 16, 1, {{16, 8, 6, 1, 0}, {16, 8, 4, 1, 0}, {16, 8, 6, 1, 0}, {16, 8, 6, 1, 0}, {8, 8, 6, 1, 0}, {8, 8, 4, 2, 0}}, {24, 15, 14, 24, 21, 40, 39}},
    {Format::Q4_K, false, 5120, 2304, 6, 1, {{16, 8, 4, 1, 0}, {16, 8, 6, 1, 0}, {16, 8, 4, 1, 0}, {16, 8, 6, 1, 0}, {16, 8, 4, 2, 0}, {8, 8, 4, 1, 0}}, {12, 11, 11, 18, 16, 45, 32}},
    {Format::Q4_K, false, 3072, 4096, 1, 1, {{8, 8, 16, 1, 0}, {8, 8, 12, 2, 0}, {8, 8, 12, 2, 0}, {8, 8, 16, 2, 0}, {8, 4, 8, 2, 0}, {8, 4, 8, 2, 0}}, {47, 40, 45, 59, 56, 76, 78}},
    {Format::Q4_K, false, 3072, 12288, 1, 1, {{16, 8, 16, 1, 0}, {8, 8, 12, 2, 0}, {8, 8, 16, 2, 0}, {8, 8, 16, 2, 0}, {8, 4, 16, 2, 0}, {8, 4, 16, 2, 0}}, {21, 19, 29, 42, 35, 59, 54}},
    {Format::Q8_0, false, 768, 4096, 10, 1, {{16, 8, 4, 1, 0}, {16, 8, 6, 1, 0}, {16, 8, 12, 2, 0}, {16, 8, 12, 3, 0}, {8, 8, 12, 3, 0}, {8, 8, 12, 3, 0}}, {6, 5, 10, 9, 8, 17, 15}},
    {Format::Q8_0, false, 3072, 4096, 1, 1, {{8, 8, 6, 2, 0}, {8, 8, 6, 3, 0}, {8, 8, 12, 3, 0}, {8, 8, 12, 2, 0}, {8, 4, 8, 2, 0}, {8, 4, 8, 2, 0}}, {20, 20, 32, 30, 33, 51, 48}},
    {Format::Q8_0, false, 3072, 12288, 1, 1, {{16, 8, 12, 2, 0}, {8, 8, 16, 1, 0}, {8, 8, 16, 3, 0}, {8, 8, 16, 1, 0}, {8, 4, 6, 2, 0}, {8, 4, 8, 2, 0}}, {9, 7, 9, 16, 13, 37, 30}},
    {Format::IQ2_XXS, false, 768, 4096, 10, 4, {{32, 4, 4, 1, 0}, {16, 8, 8, 1, 0}, {32, 4, 6, 1, 0}, {32, 4, 4, 1, 0}, {16, 4, 8, 1, 0}, {32, 4, 6, 1, 0}}, {73, 77, 76, 77, 70, 77, 81}},
    {Format::IQ2_S, false, 768, 4096, 10, 4, {{32, 4, 8, 1, 0}, {32, 4, 8, 1, 0}, {32, 4, 8, 1, 0}, {32, 4, 4, 1, 0}, {32, 4, 8, 1, 0}, {32, 4, 6, 1, 1}}, {74, 74, 74, 76, 74, 80, 81}},
    {Format::IQ3_S, false, 768, 4096, 10, 4, {{16, 8, 12, 1, 0}, {16, 8, 12, 1, 0}, {16, 8, 12, 1, 0}, {16, 8, 12, 1, 0}, {16, 8, 4, 2, 1}, {16, 8, 8, 1, 1}}, {61, 63, 60, 67, 62, 66, 68}},
    {Format::Q4_K, false, 768, 4096, 10, 4, {{16, 8, 4, 1, 0}, {8, 8, 8, 1, 0}, {16, 8, 4, 1, 0}, {16, 8, 6, 1, 0}, {16, 8, 8, 1, 0}, {16, 4, 6, 1, 0}}, {74, 74, 75, 74, 74, 79, 78}},
    {Format::Q4_K, false, 3072, 12288, 1, 4, {{16, 8, 16, 2, 0}, {16, 8, 16, 3, 0}, {16, 8, 4, 1, 1}, {8, 8, 4, 1, 1}, {16, 8, 6, 1, 2}, {16, 8, 6, 1, 2}}, {86, 79, 78, 83, 81, 84, 84}},
    {Format::Q8_0, false, 768, 4096, 10, 4, {{8, 8, 12, 1, 0}, {8, 8, 12, 1, 0}, {16, 8, 6, 1, 0}, {8, 8, 12, 1, 0}, {8, 8, 6, 1, 0}, {8, 8, 6, 1, 0}}, {68, 64, 66, 66, 65, 71, 66}},
    {Format::Q8_0, false, 3072, 12288, 1, 4, {{16, 8, 12, 2, 0}, {16, 8, 4, 1, 0}, {8, 8, 4, 1, 0}, {8, 8, 4, 1, 0}, {16, 8, 12, 3, 0}, {16, 8, 12, 3, 0}}, {75, 70, 63, 69, 70, 72, 70}},
    {Format::IQ2_XXS, false, 768, 4096, 10, 8, {{32, 4, 4, 1, 0}, {32, 4, 4, 1, 0}, {32, 4, 4, 1, 0}, {32, 4, 4, 1, 0}, {32, 4, 4, 1, 0}, {32, 4, 4, 1, 0}}, {101, 85, 101, 101, 84, 84, 82}},
    {Format::IQ2_S, false, 768, 4096, 10, 8, {{32, 4, 8, 1, 0}, {32, 4, 8, 1, 0}, {32, 4, 8, 1, 0}, {32, 4, 8, 1, 0}, {32, 4, 4, 1, 0}, {32, 4, 4, 1, 0}}, {101, 101, 101, 101, 101, 101, 101}},
    {Format::IQ3_S, false, 768, 4096, 10, 8, {{16, 8, 12, 1, 0}, {16, 8, 12, 1, 0}, {16, 8, 12, 1, 0}, {16, 8, 12, 1, 0}, {16, 8, 12, 1, 0}, {16, 8, 12, 1, 0}}, {80, 76, 74, 76, 75, 74, 73}},
    {Format::Q4_K, false, 768, 4096, 10, 8, {{16, 4, 4, 1, 0}, {16, 4, 4, 1, 0}, {16, 8, 4, 1, 0}, {16, 8, 8, 1, 0}, {16, 8, 6, 1, 0}, {16, 8, 6, 1, 0}}, {101, 101, 101, 101, 101, 101, 101}},
    {Format::Q4_K, false, 3072, 12288, 1, 8, {{16, 8, 16, 1, 0}, {16, 8, 16, 1, 0}, {16, 8, 16, 1, 0}, {16, 8, 8, 1, 1}, {16, 8, 6, 1, 2}, {8, 8, 4, 1, 1}}, {101, 101, 101, 101, 101, 101, 101}},
    {Format::Q8_0, false, 768, 4096, 10, 8, {{16, 8, 6, 1, 0}, {16, 8, 6, 1, 0}, {8, 8, 12, 1, 0}, {16, 8, 6, 1, 0}, {16, 8, 4, 1, 1}, {8, 8, 6, 1, 0}}, {84, 81, 80, 84, 79, 83, 82}},
    {Format::Q8_0, false, 3072, 12288, 1, 8, {{8, 8, 8, 1, 0}, {16, 8, 4, 1, 0}, {16, 8, 16, 1, 0}, {8, 8, 16, 1, 0}, {8, 8, 4, 1, 0}, {8, 8, 4, 1, 0}}, {101, 87, 86, 86, 88, 87, 87}},
    {Format::IQ2_S, true, 768, 4096, 10, 1, {{32, 4, 12, 1, 0}, {16, 8, 4, 1, 2}, {32, 4, 16, 1, 0}, {16, 8, 8, 1, 2}, {32, 4, 4, 1, 3}, {32, 4, 4, 1, 3}}, {0, 0, 0, 0, 0, 0, 0}},
    {Format::IQ3_S, true, 768, 4096, 10, 1, {{16, 8, 6, 1, 0}, {16, 8, 4, 1, 1}, {16, 8, 8, 2, 0}, {16, 8, 8, 2, 0}, {8, 8, 12, 2, 0}, {8, 8, 16, 2, 0}}, {0, 0, 0, 0, 0, 0, 0}},
    {Format::Q4_K, true, 768, 4096, 10, 1, {{16, 8, 6, 1, 0}, {16, 8, 4, 1, 1}, {16, 8, 8, 2, 0}, {16, 8, 8, 2, 0}, {8, 8, 12, 2, 0}, {8, 8, 12, 2, 0}}, {0, 3, 0, 6, 19, 30, 28}},
    {Format::Q4_K, true, 3072, 4096, 1, 1, {{16, 8, 16, 1, 0}, {8, 8, 12, 2, 0}, {8, 8, 16, 2, 0}, {8, 8, 16, 2, 0}, {8, 8, 4, 1, 3}, {8, 4, 16, 1, 0}}, {21, 32, 40, 46, 48, 48, 63}},
    {Format::Q4_K, true, 3072, 12288, 1, 1, {{16, 8, 4, 1, 2}, {16, 8, 8, 1, 2}, {16, 8, 4, 1, 3}, {8, 8, 4, 1, 3}, {16, 8, 4, 2, 3}, {8, 8, 8, 1, 3}}, {42, 13, 17, 25, 42, 36, 35}},
    {Format::Q8_0, true, 768, 4096, 10, 1, {{16, 8, 4, 1, 0}, {8, 8, 4, 1, 0}, {16, 8, 8, 1, 0}, {16, 8, 12, 3, 0}, {8, 8, 16, 1, 0}, {8, 8, 8, 2, 0}}, {1, 2, 5, 4, 5, 11, 12}},
    {Format::Q8_0, true, 3072, 4096, 1, 1, {{16, 8, 12, 1, 0}, {8, 8, 8, 2, 0}, {8, 8, 16, 1, 0}, {8, 8, 8, 2, 0}, {8, 8, 4, 1, 3}, {8, 8, 4, 1, 3}}, {9, 14, 25, 27, 32, 55, 52}},
    {Format::Q8_0, true, 3072, 12288, 1, 1, {{16, 8, 4, 1, 3}, {16, 8, 12, 1, 1}, {16, 8, 4, 1, 2}, {8, 8, 4, 1, 2}, {8, 8, 6, 1, 3}, {8, 8, 6, 1, 3}}, {19, 8, 8, 12, 13, 21, 20}},
// TABLE END
};
constexpr int tuned_column(int sms) { return sms <= 42 ? 0 : sms <= 58 ? 1 : sms <= 76 ? 2 : sms <= 120 ? 3 : sms <= 179 ? 4 : 5; }
inline double octaves_apart(double a, double b) { return std::fabs(std::log2(a / b)); }
constexpr bool within_half(double a, double b) { return a <= 1.5 * b && b <= 1.5 * a; }
// The measured shape itself, or the nearest one with the same activations and M whose N, K and experts are all within a factor of 1.5. Otherwise nullptr.
inline const Tuned* nearest_tuned(Format f, int M, int N, int K, int experts, bool fp32) {
    const Tuned* best = nullptr;
    double least = 0;
    for (const Tuned& t : kTuned) {
        if (t.format != f || t.fp32 != fp32 || t.M != M || !within_half(N, t.N) || !within_half(K, t.K) || !within_half(experts, t.experts)) continue;
        const double d = octaves_apart(N, t.N) + octaves_apart(K, t.K) + octaves_apart(experts, t.experts);
        if (best == nullptr || d < least) best = &t, least = d;
    }
    return best;
}

// The configuration for a card and shape; fp32 = true for ActF32. The caller fills in levels (IQ formats) and scratch, which is needed if part_log2 > 0 or sum = true.
// Measured shapes and their close neighbours get a measured configuration. All others get a rule on K and the rows per SM, fitted to an earlier
// set of measurements; on shapes left out of the fit it was 4% (median) and up to 37% slower than the best configuration.
inline Config default_config(const Card& card, Format f, int M, int N, int K, int experts, bool fp32 = false) {
    Config c;
    c.format = f;
    if (const Tuned* t = nearest_tuned(f, M, N, K, experts, fp32)) {
        const signed char* p = t->pick[tuned_column(card.sm_count)];
        c.rows = p[0], c.lanes = p[1], c.warps = p[2], c.stages = p[3], c.part_log2 = p[4];
        c.exact_shape = t->N == N && t->K == K && t->experts == experts && kMeasuredSms[tuned_column(card.sm_count)] == card.sm_count;
        return c;
    }
    const double per_sm = static_cast<double>(N) * experts * M / (card.sm_count > 0 ? card.sm_count : 1);
    const bool iq2 = f == Format::IQ2_XXS || f == Format::IQ2_S;
    c.rows = iq2 && per_sm >= 100 ? 32 : per_sm < 60 ? 8 : 16;
    c.lanes = c.rows == 32 || per_sm < 20 ? 4 : 8;
    c.warps = K > 6144 ? 16 : K <= 3072 ? 6 : per_sm < 130 ? 12 : 8;
    if (f == Format::IQ2_XXS && c.rows == 32) c.warps = 4;  // more shared memory would leave one block per SM
    c.stages = per_sm < 130 ? 2 : 1;
    return c;
}

// Use launch() only for matrices whose activations have at least this share of zeros (0..1); below it a dense kernel is faster. Above 1: never use
// it for this shape. That is also the answer for every shape that is not close to a measured one (see nearest_tuned): a wrong yes costs more than
// a missed gain. The table holds the highest value of all runs on a card type, and at least one more than any measured share at which the kernel did not
// win; leave a margin all the same. The values hold for independent zeros. With M rows a
// column is read if any row needs it, so the share read is 1 - z^M: at z = 0.85 15% for M = 1, 48% for M = 4 and 73% for M = 8. Rows that have
// their zeros in the same columns read less. Nonzeros in runs of 128 columns made the kernel up to 2.4x slower at the same share of zeros.
// For an SM count that was not measured the more careful one of its two neighbours counts (below 30 SMs: of the two smallest).
inline double dense_cutoff(const Card& card, Format f, int M, int N, int K, int experts, bool fp32 = false) {
    const Tuned* t = nearest_tuned(f, M, N, K, experts, fp32);
    if (t == nullptr) return 1.01;
    int hi = 1;  // the pair of columns around this card
    while (hi < 6 && kCutoffSms[hi] < card.sm_count) ++hi;
    const int lo = hi - 1, a = t->dense_below[lo], b = t->dense_below[hi];
    const int percent = kCutoffSms[lo] == card.sm_count ? a : kCutoffSms[hi] == card.sm_count ? b : a > b ? a : b;
    return percent / 100.0;
}

struct Extent { int steps, part_steps, x_bytes; };  // steps of a row, steps of one of its parts, shared memory for the activations of a part
template <typename Act>
constexpr Extent extent_of(const Config& c, int K) {
    const int step_cols = 32 / c.lanes * (c.format == Format::IQ2_S ? 16 : 32), steps = (K + step_cols - 1) / step_cols, part_steps = (steps + (1 << c.part_log2) - 1) >> c.part_log2;
    return {steps, part_steps, (part_steps * step_cols * (12 + 32 * static_cast<int>(sizeof(typename ActTraits<Act>::Elem))) / 32 + 15) / 16 * 16};
}
// What launch() really runs when it is given c: no more warps than steps, no more stages than steps per warp, and fewer stages, then fewer warps, if one
// block would need more shared memory than it can get. Log this one.
template <typename Act, Format... Only>
inline Config effective_config(Config c, int K) {
    const Variant<Act> v = pick_kernel<Act, Only...>(c);
    if (v.kernel == nullptr || c.warps < 1 || c.stages < 1 || c.part_log2 < 0 || c.part_log2 > 6) return c;
    const Extent x = extent_of<Act>(c, K);
    if (c.warps > x.part_steps) c.warps = x.part_steps;
    const int rounds = (x.part_steps + c.warps - 1) / c.warps;
    if (c.stages > rounds) c.stages = rounds;
    while (x.x_bytes + c.warps * (c.stages * v.stage_bytes + v.held_bytes) > kMaxSmem && c.stages * c.warps > 1) {
        if (c.stages > 1) --c.stages;
        else --c.warps;
    }
    return c;
}

// Returns cudaErrorInvalidValue, and launches nothing, for an unsupported shape, configuration or alignment. launch<ActQ81, Format::Q4_K>(...)
// compiles the kernels of one format only.
template <typename Act, Format... Only>
inline cudaError_t launch(const GroupedGemv<Act>& g, const Config& c, cudaStream_t stream, bool pdl) {
    const auto bad = [](const void* p) { return p == nullptr || (reinterpret_cast<std::uintptr_t>(p) & 15u) != 0; };
    const Variant<Act> v = pick_kernel<Act, Only...>(c);
    const bool grouped = g.experts.ptr != nullptr;
    if (v.kernel == nullptr || g.M < 1 || g.N < 1 || g.K < 256 || g.K % 256 != 0 || c.warps < 1 || c.warps > 32 || c.stages < 1 || c.stages > 4 || c.part_log2 < 0 ||
        c.part_log2 > 6 || bad(ActTraits<Act>::pointer(g.x)) || g.y == nullptr || (grouped ? g.experts.ids == nullptr || g.experts.count < 1 : bad(g.dense)) ||
        c.rows * c.lanes > kRowPad || ((g.sum || c.part_log2 > 0) && bad(c.scratch)) || (format_info(c.format).max_levels > 0 && c.levels.count == 0)) {
        return cudaErrorInvalidValue;
    }
    const Config run = effective_config<Act, Only...>(c, g.K);
    const Extent x = extent_of<Act>(c, g.K);
    const int tile = c.rows * c.lanes, experts = grouped ? g.experts.count : 1, warps = run.warps;
    Args<Act> a{};
    a.g = g;
    a.geo = geometry(c.format, g.N);
    a.lv = c.levels;
    a.steps = x.steps;
    a.part_log2 = c.part_log2;
    a.part_steps = x.part_steps;
    a.early = c.early_trigger;
    const int tiles = (g.N + tile - 1) / tile;
    if (g.sum || c.part_log2 > 0) {
        a.arrived = static_cast<std::uint32_t*>(c.scratch);
        a.partial = reinterpret_cast<float*>(a.arrived + kCounters);
        if (static_cast<std::size_t>(g.M) * experts * tiles > kCounters) return cudaErrorInvalidValue;
    }
    a.stages = run.stages;
    a.stage_bytes = v.stage_bytes;
    a.off_stage = x.x_bytes;
    const int terms = (g.sum ? experts : 1) << c.part_log2;
    std::size_t smem = static_cast<std::size_t>(a.off_stage) + static_cast<std::size_t>(warps) * (a.stages * a.stage_bytes + v.held_bytes);
    const std::size_t sums = static_cast<std::size_t>(warps) * tile * 4, last = a.partial == nullptr ? 0 : 4 * static_cast<std::size_t>(((experts + 3) & ~3) + terms * tile);
    if (sums > smem) smem = sums;
    if (last > smem) smem = last;
    if (smem > static_cast<std::size_t>(kMaxSmem)) return cudaErrorInvalidValue;
    return sm120_v3::launch(v.kernel, dim3(static_cast<unsigned>(tiles), static_cast<unsigned>(g.M << c.part_log2), static_cast<unsigned>(experts)),
                         dim3(static_cast<unsigned>(32 * warps)), smem, stream, pdl, a);
}

// ============================================================================
// Exact block skip on the original layout (Q4_K, Q8_0)
// ============================================================================
// For an engine that keeps only the file's own row-major blocks. A part of a block is skipped when all activations it needs are zero: 32
// columns of Q8_0, 64 of Q4_K (two groups share their bytes). With independent zeros that almost never happens (32 zeros in a row: 0.6% at
// 85%, 1.7% at 88%), so this is a dense kernel that also gains when zeros come in runs. For real savings use the packed layout above.
struct SkipConfig {
    Format format = Format::Q4_K;
    int warps = 8;              // per block
    int split_log2 = 2;         // 1 << split_log2 warps share 8 rows and take turns on the superblocks that are not skipped
    bool early_trigger = true;
};
inline SkipConfig default_skip_config(const Card& card, Format f, int N, int K, int experts) {
    SkipConfig c;
    c.format = f;
    const bool big = card.sm_count > 120, small = card.sm_count <= 42;  // measured at most 5% behind the best one on seven cards
    c.warps = small || (big && N * experts > 3072) ? 8 : 16;
    c.split_log2 = small || (big && N * experts <= 3072) ? 2 : 1;
    while (c.split_log2 > 0 && (1 << c.split_log2) > K / 256) --c.split_log2;
    return c;
}
struct SkipArgs {
    GroupedGemv<ActQ81> g;
    int split_log2, supers;
    bool early;
};

// Grid: x = tile of 8 * (warps >> split_log2) rows, y = activation row, z = expert slot. Four lanes share a row, each has 64 of 256 columns.
template <Format F>
__global__ __maxnreg__(64) void blockskip_kernel(const SkipArgs a) {
    static_assert(F == Format::Q4_K || F == Format::Q8_0);
    using X = ActTraits<ActQ81>;
    constexpr int kVec = F == Format::Q4_K ? 3 : 5, kBytes = format_info(F).block_bytes;
    extern __shared__ unsigned char smem[];
    const int tid = static_cast<int>(threadIdx.x), threads = static_cast<int>(blockDim.x), lane = tid & 31, warp = tid >> 5, warps = threads >> 5;
    const int split = 1 << a.split_log2, part = warp & (split - 1), group = warp >> a.split_log2, r = lane >> 2, u = lane & 3;
    const int m = static_cast<int>(blockIdx.y), e = static_cast<int>(blockIdx.z), slot_row = e * a.g.M + m;

    pdl_wait();  // wait, fence, trigger, as above
    if (a.early && warp == 0) {
        __threadfence();
        pdl_trigger();
    }
    Q81Meta* metas = reinterpret_cast<Q81Meta*>(smem);
    std::uint32_t* masks = reinterpret_cast<std::uint32_t*>(metas + 8 * a.supers);
    std::int8_t* xs = reinterpret_cast<std::int8_t*>(masks + 8 * a.supers);
    std::uint32_t* list = reinterpret_cast<std::uint32_t*>(xs + 256 * a.supers);  // list[0]: how many; then superblock | parts << 16
    float* sums = reinterpret_cast<float*>(list + a.supers + 1);
#pragma unroll 1
    for (int i = tid; i < 8 * a.supers; i += threads) masks[i] = X::load_group(a.g.x, a.g.shared_x ? m : slot_row, a.g.K, i, xs + 32 * i, metas + i);
    const std::uint8_t* W = a.g.dense;
    if (a.g.experts.ptr != nullptr) {
        const int id = a.g.experts.ids[e];
        W = id >= 0 ? a.g.experts.ptr[id] : nullptr;
    }
    if (W != nullptr) {
        __syncthreads();
        if (warp == 0) {
            int found = 0;
#pragma unroll 1
            for (int base = 0; base < a.supers; base += 32) {
                const int sb = base + lane;
                std::uint32_t parts = 0;
                if (sb < a.supers) {
#pragma unroll
                    for (int i = 0; i < 8; ++i) parts |= masks[8 * sb + i] != 0 ? 1u << i : 0u;
                }
                const std::uint32_t live = __ballot_sync(0xFFFFFFFFu, parts != 0);
                if (parts != 0) list[1 + found + __popc(live & ((1u << lane) - 1u))] = static_cast<std::uint32_t>(sb) | parts << 16;
                found += __popc(live);
            }
            if (lane == 0) list[0] = static_cast<std::uint32_t>(found);
        }
        __syncthreads();

        const int n = static_cast<int>(list[0]), row = static_cast<int>(blockIdx.x) * 8 * (warps >> a.split_log2) + 8 * group + r;
        const std::uint8_t* base = W + static_cast<std::size_t>(row) * a.supers * kBytes;
        const auto parts_of = [&](std::uint32_t entry) { return row < a.g.N ? (entry >> (16 + 2 * u)) & 3u : 0u; };
        const auto fetch = [&](std::uint32_t entry, uint4 (&v)[kVec]) {
            const std::uint32_t p = parts_of(entry);
            const uint4* s = reinterpret_cast<const uint4*>(base + static_cast<std::size_t>(entry & 0xFFFFu) * kBytes);
            if constexpr (F == Format::Q4_K) {
                if (p != 0) {
                    v[0] = __ldcs(s);
                    v[1] = __ldcs(s + 1 + 2 * u);
                    v[2] = __ldcs(s + 2 + 2 * u);
                }
            } else {
                s += 4 * u;
                if (p != 0) v[2] = __ldcs(s + 2);
                if ((p & 1u) != 0) {
                    v[0] = __ldcs(s);
                    v[1] = __ldcs(s + 1);
                }
                if ((p & 2u) != 0) {
                    v[3] = __ldcs(s + 3);
                    v[4] = __ldcs(s + 4);
                }
            }
        };
        uint4 now[kVec], next[kVec];
#pragma unroll
        for (int i = 0; i < kVec; ++i) now[i] = next[i] = make_uint4(0, 0, 0, 0);
        float acc = 0.0f;
        std::uint32_t entry = part < n ? list[1 + part] : 0u;
        fetch(entry, now);
#pragma unroll 1
        for (int i = part; i < n; i += split) {
            const std::uint32_t after = i + split < n ? list[1 + i + split] : 0u;
            fetch(after, next);
            const std::uint32_t p = parts_of(entry);
            if (p != 0) {
                std::uint32_t w[4 * kVec];
#pragma unroll
                for (int k = 0; k < kVec; ++k) w[4 * k] = now[k].x, w[4 * k + 1] = now[k].y, w[4 * k + 2] = now[k].z, w[4 * k + 3] = now[k].w;
                if constexpr (F == Format::Q8_0) {  // the 68 bytes of this lane start at word u
#pragma unroll
                    for (int k = 0; k < 19; ++k) w[k] = (u & 1) != 0 ? w[k + 1] : w[k];
#pragma unroll
                    for (int k = 0; k < 17; ++k) w[k] = (u & 2) != 0 ? w[k + 2] : w[k];
                }
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int j = 8 * static_cast<int>(entry & 0xFFFFu) + 2 * u + h;
                    const uint4* q = reinterpret_cast<const uint4*>(xs + 32 * j);
                    const uint4 q0 = q[0], q1 = q[1];
                    const std::uint32_t x[8] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w};
                    int dot = 0;
#pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        const std::uint32_t c = F == Format::Q4_K ? (w[4 + k] >> (4 * h)) & 0x0F0F0F0Fu : h == 0 ? __funnelshift_rc(w[k], w[k + 1], 16) : w[(F == Format::Q4_K ? 0 : 9) + k];
                        dot = dp4a_ss(c, x[k], dot);
                    }
                    const Q81Meta mt = metas[j];
                    float t;
                    if constexpr (F == Format::Q4_K) {
                        const int s = 8 * (2 * (u & 1) + h);
                        const bool low = u < 2;
                        const std::uint32_t sc = low ? (w[1] >> s) & 63u : ((w[3] >> s) & 15u) | ((w[1] >> (s + 6)) & 3u) << 4;
                        const std::uint32_t mn = low ? (w[2] >> s) & 63u : ((w[3] >> (s + 4)) & 15u) | ((w[2] >> (s + 6)) & 3u) << 4;
                        t = half_bits(w[0] & 0xFFFFu) * static_cast<float>(static_cast<int>(sc) * dot) - half_bits(w[0] >> 16) * static_cast<float>(static_cast<int>(mn) * mt.sum);
                    } else {
                        t = half_bits(h == 0 ? w[0] & 0xFFFFu : w[8] >> 16) * static_cast<float>(dot);
                    }
                    acc = fmaf(mt.scale, t, acc);
                }
            }
#pragma unroll
            for (int k = 0; k < kVec; ++k) now[k] = next[k];
            entry = after;
        }
        acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 1);
        acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 2);
        if (u == 0) sums[8 * warp + r] = acc;
        __syncthreads();
        if (part == 0 && u == 0 && row < a.g.N) {
            float s = 0.0f;
#pragma unroll 1
            for (int i = 0; i < split; ++i) s += sums[8 * (warp + i) + r];
            a.g.y[static_cast<std::size_t>(slot_row) * a.g.N + row] = s;
        }
    }
    if (!a.early && warp == 0) {
        __threadfence();
        pdl_trigger();
    }
}

// Weights in the file's layout, 16-byte aligned, one y per expert (sum = false only).
template <int = 0>  // see repack()
inline cudaError_t launch_blockskip(const GroupedGemv<ActQ81>& g, const SkipConfig& c, cudaStream_t stream, bool pdl) {
    const auto bad = [](const void* p) { return p == nullptr || (reinterpret_cast<std::uintptr_t>(p) & 15u) != 0; };
    const bool grouped = g.experts.ptr != nullptr;
    if ((c.format != Format::Q4_K && c.format != Format::Q8_0) || g.sum || g.M < 1 || g.N < 1 || g.K < 256 || g.K % 256 != 0 || c.split_log2 < 0 || c.split_log2 > 5 ||
        c.warps < 1 || c.warps > 32 || c.warps % (1 << c.split_log2) != 0 || bad(g.x.q) || bad(g.x.meta) || g.y == nullptr ||
        (grouped ? g.experts.ids == nullptr || g.experts.count < 1 : bad(g.dense))) {
        return cudaErrorInvalidValue;
    }
    const SkipArgs a{g, c.split_log2, g.K / 256, c.early_trigger};
    const std::size_t smem = static_cast<std::size_t>(a.supers) * (8 * 12 + 256 + 4) + 4 + static_cast<std::size_t>(c.warps) * 32;
    if (smem > static_cast<std::size_t>(kMaxSmem)) return cudaErrorInvalidValue;
    const int rows = 8 * (c.warps >> c.split_log2);
    return sm120_v3::launch(c.format == Format::Q4_K ? blockskip_kernel<Format::Q4_K> : blockskip_kernel<Format::Q8_0>,
                         dim3(static_cast<unsigned>((g.N + rows - 1) / rows), static_cast<unsigned>(g.M), static_cast<unsigned>(grouped ? g.experts.count : 1)),
                         dim3(static_cast<unsigned>(32 * c.warps)), smem, stream, pdl, a);
}

}  // namespace strata::cuda::sm120_v3::zeroskip
