// See glimmer_volta_tc.hpp.
#include "glimmer_volta_tc.hpp"

#include <cublas_v2.h>
#include <mma.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <unordered_map>
#include <vector>

#include "nc_iq_tables.hpp"

namespace strata::glimmer::volta_tc {
namespace {

namespace iq = strata::nemochonk::iq;
using namespace nvcuda;

constexpr float kScale = 1024.0f;   // weights are held x1024 so small block scales stay normal FP16 numbers
// A projection always cuts K into the same kSeg pieces and adds their sums in the same order, so its result does not depend on how many
// warps share a CTA (1..kSeg), which is tuned per matrix shape.
constexpr int kSeg = 8;
constexpr size_t kRepackScratch = 64u << 20;

// GGUF type ids
enum : int { Q8_0 = 8, Q2_K = 10, Q3_K = 11, Q4_K = 12, Q6_K = 14, IQ2_XXS = 16, IQ2_XS = 17, IQ3_XXS = 18, IQ1_S = 19, IQ3_S = 21,
             IQ2_S = 22, IQ4_XS = 23, IQ1_M = 29, Q2_0 = 42 };

template <int QT> constexpr int block_bytes() {   // per 256 weights
    return QT == Q8_0 ? 272 : QT == Q2_K ? 84 : QT == Q3_K ? 110 : QT == Q4_K ? 144 : QT == Q6_K ? 210 : QT == IQ2_XXS ? 66 : QT == IQ2_XS ? 74
         : QT == IQ3_XXS ? 98 : QT == IQ1_S ? 50 : QT == IQ3_S ? 110 : QT == IQ2_S ? 82 : QT == IQ4_XS ? 136 : QT == IQ1_M ? 56 : 72;
}

// Decode tables: 32-bit words per table, staged into shared memory.
template <int QT> constexpr int table_words() {
    return QT == IQ2_XXS ? 1024 : QT == IQ2_XS ? 2048 : QT == IQ2_S ? 4096 : QT == IQ3_XXS ? 512 : QT == IQ3_S ? 1024
         : (QT == IQ1_S || QT == IQ1_M) ? 1024 : QT == IQ4_XS ? 256 : 0;
}
template <int QT> constexpr int table_offset() {   // in words, inside State::tab
    return QT == IQ2_XXS ? 0 : QT == IQ2_XS ? 1024 : QT == IQ2_S ? 3072 : QT == IQ3_XXS ? 7168 : QT == IQ3_S ? 7680
         : (QT == IQ1_S || QT == IQ1_M) ? 8704 : 9728;
}
constexpr int kTabWords = 9984;

struct State {
    int dev = -1;
    uint32_t* tab = nullptr;
};
State g;
int force_nw = 0;                          // tuning: warps per CTA of the next projections, 0 = the tuned count
std::unordered_map<uint64_t, int> tuned;   // (type, K, N, tokens / 16) -> warps per CTA
uint64_t tune_key(int qt, int K, int N, int nt) { return (static_cast<uint64_t>(qt) << 56) | (static_cast<uint64_t>(nt) << 48) | (static_cast<uint64_t>(K) << 24) | static_cast<uint64_t>(N); }

// ---- packed layout ------------------------------------------------------------------------------------------------
// A group is 16 rows x 256 weights = 16 * block_bytes: two half blocks (chunk c = 0, 1: 128 weights of every row), then the fields
// a whole block shares. Inside a half block each field is one contiguous run, so a warp reads whole cache lines and nothing it does
// not use (rows stored one after another cost a third more time in memory waits): a "lane" field has 32 entries, one per (row, half h)
// in the order of the multiply kernel's lanes; a "row" field has 16 entries shared by both halves of a row.
// Weight addressing inside a row: chunk c (128 weights), half h, step m: the 8 weights at c * 128 + m * 16 + h * 8.
// 1/2/4-bit codes of weight e (0..63 in (c, h) order m * 8 + k): the pair (2j, 2j+1) sits at bit j * width and 16 above it.
template <int QT> constexpr int half_bytes() {   // one chunk of a group
    return QT == Q8_0 ? 2176 : QT == Q2_K ? 640 : QT == Q3_K ? 864 : QT == Q4_K ? 1024 : QT == Q6_K ? 1664 : QT == IQ2_XXS ? 512 : QT == IQ2_XS ? 576
         : QT == IQ3_XXS ? 768 : QT == IQ1_S ? 384 : QT == IQ3_S ? 864 : QT == IQ2_S ? 640 : QT == IQ4_XS ? 1024 : QT == IQ1_M ? 384 : 576;
}
// Where Volta's HMMA keeps a 16x16 operand (measured, sm_70): a column-major matrix_b lane holds one whole column, lanes L and L ^ 4 the
// same one; a column-major matrix_a lane holds rows base..base+3 of the columns L % 4 + {0, 4, 8, 12}, lanes L and L ^ 8 the same.
// The kernel computes X (16 tokens x 16 inputs) * W^T (16 inputs x 16 output rows), so a matrix_b column is the 16 weights of one row.
__host__ __device__ constexpr int lane_row(int lane) { return (lane & 3) | ((lane >> 2) & 4) | (lane & 8); }   // output row of a lane's W column
__host__ __device__ constexpr int lane_half(int lane) { return (lane >> 2) & 1; }                               // which 8 of the 16 it decodes
__host__ __device__ constexpr int lane_xclass(int lane) { return (lane & 7) | ((lane >> 1) & 8); }              // 16 distinct X lanes
__host__ __device__ constexpr int lane_of(int row, int h) { return (row & 3) | (h << 2) | (row & 8) | ((row & 4) << 2); }

struct Src {
    const uint8_t* p;
    __device__ uint32_t u8(int o) const { return p[o]; }
    __device__ uint32_t u16(int o) const { return p[o] | (p[o + 1] << 8); }
};

struct Dst {
    uint8_t* g;
    int row, hb;
    __device__ uint8_t* lane(int ch, int off, int bytes) const { return g + (ch >> 1) * hb + off + lane_of(row, ch & 1) * bytes; }   // of (c, h)
    __device__ uint8_t* rowf(int c, int off, int bytes) const { return g + c * hb + off + row * bytes; }                             // of chunk c
    __device__ uint8_t* blk(int bytes) const { return g + 2 * hb + row * bytes; }                                                    // of the block
};
__device__ void put16(uint8_t* p, uint32_t v) { *reinterpret_cast<uint16_t*>(p) = static_cast<uint16_t>(v); }
__device__ void put32(uint8_t* p, uint32_t v) { *reinterpret_cast<uint32_t*>(p) = v; }

// width-bit codes of all 256 weights; field(ch) is where the 2 * width bytes of (c, h) go
template <int WIDTH, class P, class F>
__device__ void put_codes(P field, F code) {
    constexpr int per = 32 / WIDTH;   // codes per word
    for (int ch = 0; ch < 4; ++ch)
        for (int w = 0; w < 64 / per; ++w) {
            uint32_t v = 0;
            for (int i = 0; i < per; ++i) {
                const int e = w * per + i;
                v |= (code((ch >> 1) * 128 + (e >> 3) * 16 + (ch & 1) * 8 + (e & 7)) & ((1u << WIDTH) - 1u)) << ((i >> 1) * WIDTH + (i & 1) * 16);
            }
            put32(field(ch) + w * 4, v);
        }
}

template <int QT>
__device__ void repack_row(const Src s, const Dst d) {
    // o = index of an 8-weight group in the GGUF block (ib32 * 4 + l); i = its place in (c, h, m) order
    auto old_of = [](int i) { return (i >> 4) * 16 + (i & 7) * 2 + ((i >> 3) & 1); };
    auto bits_of = [&](int ch, int width, auto f) {   // width-bit field of the 8 groups of (c, h)
        uint32_t v = 0;
        for (int m = 0; m < 8; ++m) v |= (f(old_of(ch * 8 + m)) & ((1u << width) - 1u)) << (width * m);
        return v;
    };
    auto lane16 = [&](int ch) { return d.lane(ch, 0, 16); };
    auto lane32 = [&](int ch) { return d.lane(ch, 0, 32); };
    if constexpr (QT == IQ3_XXS) {            // lane: 16 B index pairs | row: 16 B signs + scales || block: 2 B scale
        for (int i = 0; i < 32; ++i) put16(d.lane(i >> 3, 0, 16) + (i & 7) * 2, s.u16(2 + old_of(i) * 2));
        for (int i = 0; i < 16; ++i) put16(d.rowf(i >> 3, 512, 16) + (i & 7) * 2, s.u16(66 + i * 2));
        put16(d.blk(2), s.u16(0));
    } else if constexpr (QT == IQ3_S) {       // lane: 16 B index pairs | lane: 8 B signs | lane: 2 B ninth bits | row: 2 B scales || 2 B scale
        for (int i = 0; i < 32; ++i) {
            put16(d.lane(i >> 3, 0, 16) + (i & 7) * 2, s.u16(2 + old_of(i) * 2));
            d.lane(i >> 3, 512, 8)[i & 7] = static_cast<uint8_t>(s.u8(74 + old_of(i)));
        }
        for (int ch = 0; ch < 4; ++ch) put16(d.lane(ch, 768, 2), bits_of(ch, 2, [&](int o) { return s.u8(66 + (o >> 2)) >> (2 * (o & 3)); }));
        for (int c = 0; c < 2; ++c) put16(d.rowf(c, 832, 2), s.u16(106 + c * 2));
        put16(d.blk(2), s.u16(0));
    } else if constexpr (QT == IQ2_S) {       // lane: 8 B indexes + 8 B signs | lane: 2 B high index bits | row: 4 B scales || 2 B scale
        for (int i = 0; i < 32; ++i) {
            d.lane(i >> 3, 0, 16)[i & 7] = static_cast<uint8_t>(s.u8(2 + old_of(i)));
            d.lane(i >> 3, 0, 16)[8 + (i & 7)] = static_cast<uint8_t>(s.u8(34 + old_of(i)));
        }
        for (int ch = 0; ch < 4; ++ch) put16(d.lane(ch, 512, 2), bits_of(ch, 2, [&](int o) { return s.u8(66 + (o >> 2)) >> (2 * (o & 3)); }));
        for (int i = 0; i < 4; ++i) put16(d.rowf(i >> 1, 576, 4) + (i & 1) * 2, s.u16(74 + i * 2));
        put16(d.blk(2), s.u16(0));
    } else if constexpr (QT == IQ2_XS) {      // lane: 16 B index + sign words | row: 4 B scales || 2 B scale
        for (int i = 0; i < 32; ++i) put16(d.lane(i >> 3, 0, 16) + (i & 7) * 2, s.u16(2 + old_of(i) * 2));
        for (int i = 0; i < 4; ++i) put16(d.rowf(i >> 1, 512, 4) + (i & 1) * 2, s.u16(66 + i * 2));
        put16(d.blk(2), s.u16(0));
    } else if constexpr (QT == IQ2_XXS) {     // lane: 8 B indexes | row: 16 B signs + scales || 2 B scale
        for (int i = 0; i < 32; ++i) d.lane(i >> 3, 0, 8)[i & 7] = static_cast<uint8_t>(s.u8(2 + (old_of(i) >> 2) * 8 + (old_of(i) & 3)));
        for (int i = 0; i < 8; ++i) put32(d.rowf(i >> 2, 256, 16) + (i & 3) * 4, s.u16(6 + i * 8) | (s.u16(8 + i * 8) << 16));
        put16(d.blk(2), s.u16(0));
    } else if constexpr (QT == IQ1_S) {       // lane: 8 B indexes | row: 8 B high bits + scales || 2 B scale
        for (int i = 0; i < 32; ++i) d.lane(i >> 3, 0, 8)[i & 7] = static_cast<uint8_t>(s.u8(2 + old_of(i)));
        for (int i = 0; i < 8; ++i) put16(d.rowf(i >> 2, 256, 8) + (i & 3) * 2, s.u16(34 + i * 2));
        put16(d.blk(2), s.u16(0));
    } else if constexpr (QT == IQ1_M) {       // lane: 8 B indexes | lane: 4 B high bits || block: 8 B scales
        for (int i = 0; i < 32; ++i) d.lane(i >> 3, 0, 8)[i & 7] = static_cast<uint8_t>(s.u8(old_of(i)));
        for (int ch = 0; ch < 4; ++ch) put32(d.lane(ch, 256, 4), bits_of(ch, 4, [&](int o) { return s.u8(32 + (o >> 1)) >> (4 * (o & 1)); }));
        for (int i = 0; i < 4; ++i) put16(d.blk(8) + i * 2, s.u16(48 + i * 2));
    } else if constexpr (QT == Q3_K) {        // lane: 16 B low code bits | lane: 8 B high code bits | row: 4 B + 2 B scales || 2 B scale
        put_codes<2>(lane16, [&](int e) { return s.u8(32 + 32 * (e >> 7) + (e & 31)) >> (2 * ((e >> 5) & 3)); });
        put_codes<1>([&](int ch) { return d.lane(ch, 512, 8); }, [&](int e) { return s.u8(e & 31) >> (e >> 5); });
        for (int c = 0; c < 2; ++c) {
            uint32_t lo = 0, hi = 0;
            for (int m = 0; m < 8; ++m) {
                const int t = c * 8 + m;
                lo |= ((s.u8(96 + (t & 7)) >> (t < 8 ? 0 : 4)) & 15u) << (4 * m);
                hi |= ((s.u8(104 + (t & 3)) >> (2 * (t >> 2))) & 3u) << (2 * m);
            }
            put32(d.rowf(c, 768, 4), lo);
            put16(d.rowf(c, 832, 2), hi);
        }
        put16(d.blk(2), s.u16(108));
    } else if constexpr (QT == Q2_K) {        // lane: 16 B codes | row: 8 B scales and minimums || block: 4 B scales
        put_codes<2>(lane16, [&](int e) { return s.u8(16 + 32 * (e >> 7) + (e & 31)) >> (2 * ((e >> 5) & 3)); });
        for (int i = 0; i < 8; ++i) put16(d.rowf(i >> 2, 512, 8) + (i & 3) * 2, s.u16(i * 2));
        put32(d.blk(4), s.u16(80) | (s.u16(82) << 16));
    } else if constexpr (QT == Q4_K) {        // lane: 32 B codes || block: 16 B scales
        put_codes<4>(lane32, [&](int e) { return s.u8(16 + 32 * (e >> 6) + (e & 31)) >> (4 * ((e >> 5) & 1)); });
        for (int i = 0; i < 8; ++i) put16(d.blk(16) + i * 2, s.u16(i * 2));
    } else if constexpr (QT == Q6_K) {        // lane: 32 B low code bits | lane: 16 B high code bits | row: 8 B scales || 2 B scale
        put_codes<4>(lane32, [&](int e) { return s.u8(64 * (e >> 7) + (e & 63)) >> (4 * ((e >> 6) & 1)); });
        put_codes<2>([&](int ch) { return d.lane(ch, 1024, 16); }, [&](int e) { return s.u8(128 + 32 * (e >> 7) + (e & 31)) >> (2 * ((e >> 5) & 3)); });
        for (int i = 0; i < 8; ++i) put16(d.rowf(i >> 2, 1536, 8) + (i & 3) * 2, s.u16(192 + i * 2));
        put16(d.blk(2), s.u16(208));
    } else if constexpr (QT == IQ4_XS) {      // lane: 32 B codes || block: 8 B scales
        put_codes<4>(lane32, [&](int e) { return s.u8(8 + 16 * (e >> 5) + (e & 15)) >> (4 * ((e >> 4) & 1)); });
        for (int i = 0; i < 4; ++i) put16(d.blk(8) + i * 2, s.u16(i * 2));
    } else if constexpr (QT == Q2_0) {        // lane: 16 B codes | row: 4 B scales
        put_codes<2>(lane16, [&](int e) { return s.u8(18 * (e >> 6) + 2 + ((e & 63) >> 2)) >> (2 * (e & 3)); });
        for (int i = 0; i < 4; ++i) put16(d.rowf(i >> 1, 512, 4) + (i & 1) * 2, s.u16(18 * i));
    } else {   // Q8_0: 4 x (lane: 16 B = two steps of biased bytes, weights 0..3 of a word in byte order 0, 2, 1, 3) | row: 8 B scales
        for (int i = 0; i < 256; ++i) {
            const int k = old_of(i >> 3) * 8 + (i & 7), j = i & 63;
            d.lane(i >> 6, (j >> 4) * 512, 16)[(j & 12) | ((j & 1) << 1) | ((j >> 1) & 1)] = static_cast<uint8_t>(s.u8(34 * (k >> 5) + 2 + (k & 31)) ^ 0x80u);
        }
        for (int i = 0; i < 8; ++i) put16(d.rowf(i >> 2, 2048, 8) + (i & 3) * 2, s.u16(34 * i));
    }
}

template <int QT>
__global__ void k_repack(const uint8_t* src, uint8_t* dst, int nb, int groups) {
    const int64_t n = static_cast<int64_t>(groups) * 16 * nb;
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        const int b = static_cast<int>(i % nb);
        const int64_t row = i / nb;
        repack_row<QT>(Src{src + (row * nb + b) * block_bytes<QT>()},
                       Dst{dst + ((row >> 4) * nb + b) * 16 * block_bytes<QT>(), static_cast<int>(row & 15), half_bytes<QT>()});
    }
}

// ---- decode -------------------------------------------------------------------------------------------------------
__device__ __forceinline__ half2 as_h2(uint32_t v) { half2 h; *reinterpret_cast<uint32_t*>(&h) = v; return h; }
__device__ __forceinline__ uint32_t as_u(half2 h) { return *reinterpret_cast<uint32_t*>(&h); }
__device__ __forceinline__ half2 dup(float v) { const half h = __float2half(v); return __halves2half2(h, h); }
__device__ __forceinline__ float h2f(uint32_t v) { return __half2float(__ushort_as_half(static_cast<uint16_t>(v))); }
// Sign bits 2j and 2j+1 of an 8-bit code -> bits 15 and 31: the product puts one copy of the code at bit 15 - 2j and one at bit 30 - 2j,
// the copies do not overlap, and the mask keeps the two wanted bits.
__device__ __forceinline__ uint32_t sgn2(uint32_t s8, int j) { return (s8 * ((1u << (15 - 2 * j)) + (1u << (30 - 2 * j)))) & 0x80008000u; }
__device__ __forceinline__ uint32_t parity8(uint32_t s7) { return s7 | ((__popc(s7) & 1u) << 7); }
// a pair of small codes (0..15, bits 0 and 16) minus a bias, exact
__device__ __forceinline__ half2 code_h2(uint32_t pair, half2 bias16) { return __hsub2(as_h2(0x4C004C00u | (pair << 6)), bias16); }
template <class T> __device__ __forceinline__ T ldp(const uint8_t* p) { return __ldg(reinterpret_cast<const T*>(p)); }
template <int QT> constexpr int smem_table_words() { return table_words<QT>() ? table_words<QT>() : 4; }
// The codebook a decoder reads, copied into shared memory (reads from global memory are slower). The caller synchronizes.
template <int QT>
__device__ __forceinline__ void stage_tables(uint32_t* sT, const uint32_t* tab) {
    constexpr int TW = table_words<QT>();
    if constexpr (TW > 0) {
        for (int i = threadIdx.x; i < TW / 4; i += blockDim.x)
            reinterpret_cast<uint4*>(sT)[i] = __ldg(reinterpret_cast<const uint4*>(tab + table_offset<QT>()) + i);
    }
}
__device__ __forceinline__ uint32_t word(const uint4& v, int i) { return i == 0 ? v.x : i == 1 ? v.y : i == 2 ? v.z : v.w; }
__device__ __forceinline__ uint32_t word(const uint2& v, int i) { return i == 0 ? v.x : v.y; }
__device__ __forceinline__ uint4 sign_mul(uint32_t a, uint32_t b, uint32_t c, uint32_t d, uint32_t s, half2 mul) {
    return make_uint4(as_u(__hmul2(as_h2(a ^ sgn2(s, 0)), mul)), as_u(__hmul2(as_h2(b ^ sgn2(s, 1)), mul)),
                      as_u(__hmul2(as_h2(c ^ sgn2(s, 2)), mul)), as_u(__hmul2(as_h2(d ^ sgn2(s, 3)), mul)));
}

// The fields of 64 weights (chunk c, half h) of one row; step(m) returns the 8 weights of step m as FP16. Steps run in order.
template <int QT>
struct Decoder {
    uint4 q = {}, r = {};
    uint2 u = {}, v = {};
    uint32_t a = 0, b = 0;
    float d, dm;
    half2 mul, add;
    int c, h;
    const uint8_t* p8;   // Q8_0: this lane's bytes of the chunk

    // gp: the group's block; lp = lane_of(row, h)
    __device__ __forceinline__ void load(const uint8_t* gp, int row, int lp, int c_, int h_) {
        c = c_; h = h_;
        constexpr int HB = half_bytes<QT>();
        const uint8_t* hp = gp + c * HB;    // this chunk
        const uint8_t* bp = gp + 2 * HB;    // fields of the whole block
        if constexpr (QT == IQ3_XXS) {
            q = ldp<uint4>(hp + lp * 16);
            r = ldp<uint4>(hp + 512 + row * 16);
            d = h2f(ldp<uint16_t>(bp + row * 2)) * (0.5f * kScale);
        } else if constexpr (QT == IQ3_S) {
            q = ldp<uint4>(hp + lp * 16);
            u = ldp<uint2>(hp + 512 + lp * 8);
            a = static_cast<uint32_t>(ldp<uint16_t>(hp + 768 + lp * 2)) << 8;   // ninth index bits, in place for the index
            b = ldp<uint16_t>(hp + 832 + row * 2);
            d = h2f(ldp<uint16_t>(bp + row * 2)) * kScale;
        } else if constexpr (QT == IQ2_S) {
            const uint4 t = ldp<uint4>(hp + lp * 16);
            u = make_uint2(t.x, t.y);
            v = make_uint2(t.z, t.w);
            a = static_cast<uint32_t>(ldp<uint16_t>(hp + 512 + lp * 2)) << 8;   // index bits 8 and 9, in place for the index
            b = ldp<uint32_t>(hp + 576 + row * 4);
            d = h2f(ldp<uint16_t>(bp + row * 2)) * (0.25f * kScale);
        } else if constexpr (QT == IQ2_XS) {
            q = ldp<uint4>(hp + lp * 16);
            b = ldp<uint32_t>(hp + 512 + row * 4);
            d = h2f(ldp<uint16_t>(bp + row * 2)) * (0.25f * kScale);
        } else if constexpr (QT == IQ2_XXS) {
            u = ldp<uint2>(hp + lp * 8);
            q = ldp<uint4>(hp + 256 + row * 16);
            d = h2f(ldp<uint16_t>(bp + row * 2)) * (0.25f * kScale);
        } else if constexpr (QT == IQ1_S) {
            u = ldp<uint2>(hp + lp * 8);
            v = ldp<uint2>(hp + 256 + row * 8);
            d = h2f(ldp<uint16_t>(bp + row * 2)) * kScale;
        } else if constexpr (QT == IQ1_M) {
            u = ldp<uint2>(hp + lp * 8);
            a = ldp<uint32_t>(hp + 256 + lp * 4);
            const uint2 t = ldp<uint2>(bp + row * 8);
            d = h2f(((t.x >> 12) & 0xFu) | ((t.x >> 24) & 0xF0u) | ((t.y >> 4) & 0xF00u) | ((t.y >> 16) & 0xF000u)) * kScale;
            b = c ? t.y : t.x;
        } else if constexpr (QT == Q3_K) {
            q = ldp<uint4>(hp + lp * 16);
            u = ldp<uint2>(hp + 512 + lp * 8);
            a = ldp<uint32_t>(hp + 768 + row * 4);
            b = ldp<uint16_t>(hp + 832 + row * 2);
            d = h2f(ldp<uint16_t>(bp + row * 2)) * kScale;
        } else if constexpr (QT == Q2_K) {
            q = ldp<uint4>(hp + lp * 16);
            u = ldp<uint2>(hp + 512 + row * 8);
            a = ldp<uint32_t>(bp + row * 4);
            d = h2f(a & 0xFFFFu) * kScale;
            dm = h2f(a >> 16) * -kScale;
        } else if constexpr (QT == Q2_0) {
            q = ldp<uint4>(hp + lp * 16);
            a = ldp<uint32_t>(hp + 512 + row * 4);
        } else if constexpr (QT == Q4_K) {
            q = ldp<uint4>(hp + lp * 32);
            r = ldp<uint4>(hp + lp * 32 + 16);
            const uint4 t = ldp<uint4>(bp + row * 16);
            d = h2f(t.x & 0xFFFFu) * kScale;
            dm = h2f(t.x >> 16) * -kScale;
            a = c ? ((t.w & 0x0F0F0F0Fu) | ((t.y >> 2) & 0x30303030u)) : (t.y & 0x3F3F3F3Fu);
            b = c ? (((t.w >> 4) & 0x0F0F0F0Fu) | ((t.z >> 2) & 0x30303030u)) : (t.z & 0x3F3F3F3Fu);
        } else if constexpr (QT == Q6_K) {
            q = ldp<uint4>(hp + lp * 32);
            r = ldp<uint4>(hp + lp * 32 + 16);
            const uint4 t = ldp<uint4>(hp + 1024 + lp * 16);
            u = make_uint2(t.x, t.y);
            v = make_uint2(t.z, t.w);
            const uint2 k = ldp<uint2>(hp + 1536 + row * 8);
            a = k.x; b = k.y;
            d = h2f(ldp<uint16_t>(bp + row * 2)) * kScale;
        } else if constexpr (QT == IQ4_XS) {
            q = ldp<uint4>(hp + lp * 32);
            r = ldp<uint4>(hp + lp * 32 + 16);
            u = ldp<uint2>(bp + row * 8);
            d = h2f(u.x & 0xFFFFu) * kScale;
        } else {   // Q8_0: one 16-byte load per two steps
            u = ldp<uint2>(hp + 2048 + row * 8);
            p8 = hp + lp * 16;
        }
    }

    __device__ __forceinline__ uint4 step(int m, const uint32_t* tab) {
        uint32_t o[4];
        if constexpr (QT == IQ3_XXS || QT == IQ3_S) {
            const uint32_t w = word(q, m >> 1) >> ((m & 1) * 16);
            uint32_t i0 = w & 0xFFu, i1 = (w >> 8) & 0xFFu, s;
            if constexpr (QT == IQ3_XXS) {
                const uint32_t x = word(r, m >> 1);
                if (!(m & 1)) mul = dup(d * (0.5f + static_cast<float>(x >> 28)));
                s = parity8((x >> (7 * ((m & 1) * 2 + h))) & 127u);
            } else {
                if (!(m & 1)) mul = dup(d * static_cast<float>(1u + 2u * ((b >> (4 * (m >> 1))) & 15u)));
                i0 |= (a >> (2 * m)) & 0x100u;
                i1 |= (a >> (2 * m + 1)) & 0x100u;
                s = (word(u, m >> 2) >> ((m & 3) * 8)) & 0xFFu;
            }
            const uint2 x = reinterpret_cast<const uint2*>(tab)[i0], y = reinterpret_cast<const uint2*>(tab)[i1];
            return sign_mul(x.x, x.y, y.x, y.y, s, mul);
        } else if constexpr (QT == IQ2_S || QT == IQ2_XS || QT == IQ2_XXS) {
            uint32_t i, s;
            if constexpr (QT == IQ2_XXS) {
                const uint32_t x = word(q, m >> 1);
                i = (word(u, m >> 2) >> ((m & 3) * 8)) & 0xFFu;
                s = parity8((x >> (7 * ((m & 1) * 2 + h))) & 127u);
                if (!(m & 1)) mul = dup(d * (0.5f + static_cast<float>(x >> 28)));
            } else {
                mul = dup(d * (0.5f + static_cast<float>((b >> (4 * m)) & 15u)));
                if constexpr (QT == IQ2_S) {
                    i = ((word(u, m >> 2) >> ((m & 3) * 8)) & 0xFFu) | ((a >> (2 * m)) & 0x300u);
                    s = (word(v, m >> 2) >> ((m & 3) * 8)) & 0xFFu;
                } else {
                    const uint32_t w = (word(q, m >> 1) >> ((m & 1) * 16)) & 0xFFFFu;
                    i = w & 511u;
                    s = parity8(w >> 9);
                }
            }
            const uint4 t = reinterpret_cast<const uint4*>(tab)[i];
            return sign_mul(t.x, t.y, t.z, t.w, s, mul);
        } else if constexpr (QT == IQ1_S || QT == IQ1_M) {
            const half2 bias = as_h2(0x4C404C40u);   // 16 + 1
            uint32_t i = (word(u, m >> 2) >> ((m & 3) * 8)) & 0xFFu;
            float dl;
            bool neg;
            if constexpr (QT == IQ1_S) {
                const uint32_t x = word(v, m >> 2) >> (((m >> 1) & 1) * 16);
                i |= ((x >> (3 * ((m & 1) * 2 + h))) & 7u) << 8;
                dl = d * static_cast<float>(2u * ((x >> 12) & 7u) + 1u);
                neg = (x & 0x8000u) != 0;
            } else {
                const uint32_t x = (b >> ((m >> 2) * 16)) >> (6 * ((m >> 1) & 1) + 3 * (m & 1)), n = a >> (4 * m);
                i |= (n & 7u) << 8;
                dl = d * static_cast<float>(2u * (x & 7u) + 1u);
                neg = (n & 8u) != 0;
            }
            uint32_t t = reinterpret_cast<const uint16_t*>(tab)[i];
            t |= t << 8;
            mul = dup(dl);
            add = dup(neg ? -0.125f * dl : 0.125f * dl);
#pragma unroll
            for (int j = 0; j < 4; ++j) o[j] = as_u(__hfma2(code_h2((t >> (2 * j)) & 0x00030003u, bias), mul, add));
        } else if constexpr (QT == Q3_K || QT == Q2_K || QT == Q2_0) {
            const half2 bias = as_h2(QT == Q3_K ? 0x4D004D00u : QT == Q2_K ? 0x4C004C00u : 0x4C404C40u);   // 16 + 4 | 16 | 16 + 1
            if constexpr (QT == Q3_K) {
                mul = dup(d * static_cast<float>(static_cast<int>(((a >> (4 * m)) & 15u) | (((b >> (2 * m)) & 3u) << 4)) - 32));
            } else if constexpr (QT == Q2_K) {
                const uint32_t x = word(u, m >> 2) >> ((m & 3) * 8);
                mul = dup(d * static_cast<float>(x & 15u));
                add = dup(dm * static_cast<float>((x >> 4) & 15u));
            } else if (!(m & 3)) {
                mul = dup(kScale * h2f((a >> ((m >> 2) * 16)) & 0xFFFFu));
            }
            const uint32_t w = word(q, m >> 1) >> ((m & 1) * 8);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                uint32_t x = (w >> (2 * j)) & 0x00030003u;
                if constexpr (QT == Q3_K) x |= ((word(u, m >> 2) >> ((m & 3) * 4 + j)) & 0x00010001u) << 2;
                if constexpr (QT == Q2_K) o[j] = as_u(__hfma2(code_h2(x, bias), mul, add));
                else o[j] = as_u(__hmul2(code_h2(x, bias), mul));
            }
        } else if constexpr (QT == Q4_K || QT == IQ4_XS || QT == Q6_K) {
            if constexpr (QT == Q6_K) {
                mul = dup(d * static_cast<float>(static_cast<int8_t>(((m < 4 ? a : b) >> ((m & 3) * 8)) & 0xFFu)));
            } else if (!(m & 1)) {
                const int e = m >> 1;
                if constexpr (QT == Q4_K) {
                    mul = dup(d * static_cast<float>((a >> (8 * e)) & 0xFFu));
                    add = dup(dm * static_cast<float>((b >> (8 * e)) & 0xFFu));
                } else {
                    const int ib = c * 4 + e;
                    mul = dup(d * static_cast<float>(static_cast<int>(((u.y >> (4 * ib)) & 15u) | (((u.x >> (16 + 2 * ib)) & 3u) << 4)) - 32));
                }
            }
            const uint32_t w = m < 4 ? word(q, m) : word(r, m - 4);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                uint32_t x = (w >> (4 * j)) & 0x000F000Fu;
                if constexpr (QT == Q4_K) {
                    o[j] = as_u(__hfma2(code_h2(x, as_h2(0x4C004C00u)), mul, add));
                } else if constexpr (QT == Q6_K) {   // 0..63: base 64, bias 64 + 32
                    x |= (((m < 4 ? word(u, m >> 1) : word(v, (m >> 1) & 1)) >> ((m & 1) * 8 + 2 * j)) & 0x00030003u) << 4;
                    o[j] = as_u(__hmul2(__hsub2(as_h2(0x54005400u | (x << 4)), as_h2(0x56005600u)), mul));
                } else {
                    o[j] = as_u(__hmul2(as_h2(tab[(x | (x >> 12)) & 0xFFu]), mul));
                }
            }
        } else {   // Q8_0
            const half2 bias = as_h2(0x5E005E00u);   // 256 + 128
            if (!(m & 1)) {
                q = ldp<uint4>(p8 + (m >> 1) * 512);
                mul = dup(h2f((word(u, m >> 2) >> (((m >> 1) & 1) * 16)) & 0xFFFFu) * kScale);
            }
            const uint32_t x = (m & 1) ? q.z : q.x, y = (m & 1) ? q.w : q.y;
            const uint32_t p[4] = {x, x >> 8, y, y >> 8};
#pragma unroll
            for (int j = 0; j < 4; ++j) o[j] = as_u(__hmul2(__hsub2(as_h2(0x5C005C00u | ((p[j] & 0x00FF00FFu) << 2)), bias), mul));
        }
        return make_uint4(o[0], o[1], o[2], o[3]);
    }
};

// FP32 activations -> FP16 tiles of 16 tokens x 16 inputs, stored as a matrix_a lane reads them: [T/16][K/16][class][16],
// class bits 0-1: k % 4, bit 2: t / 8 % 2, bit 3: t / 4 % 2; slot 4a + b = (token base + b, input k % 4 + 4a). 512 B per tile.
__global__ void __launch_bounds__(256) k_tile_x(const float* __restrict__ x, half* __restrict__ o, int K, int T, int TP) {
    const int n = TP * K, step = gridDim.x * 256;
    for (int i = blockIdx.x * 256 + threadIdx.x; i < n; i += step) {
        const int tt = i / (16 * K), r = i - tt * 16 * K, cls = (r >> 4) & 15, e = r & 15;
        const int t = tt * 16 + ((cls >> 2) & 1) * 8 + ((cls >> 3) & 1) * 4 + (e & 3), k = (r >> 8) * 16 + (cls & 3) + (e >> 2) * 4;
        o[i] = t < T ? __float2half(x[static_cast<size_t>(t) * K + k]) : __float2half(0.0f);
    }
}

template <class F>
__device__ __forceinline__ void set_frag(F& f, const uint4& lo, const uint4& hi) {   // 16 FP16 values = the 8 words HMMA reads
    uint32_t* p = reinterpret_cast<uint32_t*>(&f);
    p[0] = lo.x; p[1] = lo.y; p[2] = lo.z; p[3] = lo.w;
    p[4] = hi.x; p[5] = hi.y; p[6] = hi.z; p[7] = hi.w;
}

// One CTA owns G groups of 16 output rows. K is cut into kSeg pieces; each warp takes a run of them and leaves one sum per piece in
// shared memory, and the pieces are added in order at the end: nothing depends on timing or on the number of warps. Both operands are
// built in registers: the two lanes of an output row decode 8 weights each and trade them; the activation tile of a step serves all G
// groups.
template <int QT, int NT, int G>
__global__ void __launch_bounds__(kSeg * 32) k_volta_tc(const uint8_t* __restrict__ W, const half* __restrict__ X, float* __restrict__ Y,
                                                        const uint32_t* __restrict__ tab, int N, int K, int T) {
    __shared__ __align__(16) float sC[kSeg][G * NT][32][8];   // piece sums, as the lanes hold them
    __shared__ __align__(16) uint32_t sT[smem_table_words<QT>()];
    const int nw = blockDim.x >> 5, w = threadIdx.x >> 5, lane = threadIdx.x & 31, row = lane_row(lane), h = lane_half(lane);
    stage_tables<QT>(sT, tab);
    __syncthreads();
    const int nb = K >> 8, grp = static_cast<int>(blockIdx.x) * G, groups = N >> 4;
    constexpr int GB = 16 * block_bytes<QT>();
    const size_t gstep = static_cast<size_t>(nb) * GB;      // next group of 16 rows
    const size_t xt = static_cast<size_t>(K) << 4;          // next 16 tokens
    const uint8_t* g0[G];
#pragma unroll
    for (int g = 0; g < G; ++g) g0[g] = W + (grp + g < groups ? grp + g : grp) * gstep;

    const int nc = K >> 7;   // chunks of 128 inputs; the pieces are cut at chunk borders so the warps get nearly equal shares
    for (int piece = kSeg * w / nw; piece < kSeg * (w + 1) / nw; ++piece) {
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> C[G][NT];
#pragma unroll
        for (int g = 0; g < G; ++g)
#pragma unroll
            for (int i = 0; i < NT; ++i) wmma::fill_fragment(C[g][i], 0.0f);

        for (int cc = nc * piece / kSeg; cc < nc * (piece + 1) / kSeg; ++cc) {
            const int c = cc & 1;
            const half* xp = X + (static_cast<size_t>(cc) << 11) + lane_xclass(lane) * 16;
            Decoder<QT> dec[G];
#pragma unroll
            for (int g = 0; g < G; ++g) dec[g].load(g0[g] + static_cast<size_t>(cc >> 1) * GB, row, lane, c, h);
#pragma unroll
            for (int m = 0; m < 8; ++m) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::col_major> fx[NT];
#pragma unroll
                for (int i = 0; i < NT; ++i) {
                    const uint4* p = reinterpret_cast<const uint4*>(xp + i * xt + (m << 8));
                    set_frag(fx[i], __ldg(p), __ldg(p + 1));
                }
#pragma unroll
                for (int g = 0; g < G; ++g) {
                    const uint4 mine = dec[g].step(m, sT);
                    const uint4 other = make_uint4(__shfl_xor_sync(0xffffffffu, mine.x, 4), __shfl_xor_sync(0xffffffffu, mine.y, 4),
                                                   __shfl_xor_sync(0xffffffffu, mine.z, 4), __shfl_xor_sync(0xffffffffu, mine.w, 4));
                    wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> fw;
                    set_frag(fw, h ? other : mine, h ? mine : other);
#pragma unroll
                    for (int i = 0; i < NT; ++i) wmma::mma_sync(C[g][i], fx[i], fw, C[g][i]);
                }
            }
        }
#pragma unroll
        for (int g = 0; g < G; ++g)
#pragma unroll
            for (int i = 0; i < NT; ++i) {
                float4* o = reinterpret_cast<float4*>(&sC[piece][g * NT + i][lane][0]);
                o[0] = make_float4(C[g][i].x[0], C[g][i].x[1], C[g][i].x[2], C[g][i].x[3]);
                o[1] = make_float4(C[g][i].x[4], C[g][i].x[5], C[g][i].x[6], C[g][i].x[7]);
            }
    }
    __syncthreads();
    // accumulator slot e of lane L is (token, row) = (tr + 2 * (e / 2 % 2), rc + e % 2 + 4 * (e / 4))
    for (int j = threadIdx.x; j < G * NT * 256; j += blockDim.x) {
        float v = 0.0f;
#pragma unroll
        for (int piece = 0; piece < kSeg; ++piece) v += (&sC[piece][0][0][0])[j];
        const int e = j & 7, L = (j >> 3) & 31, gi = j >> 8, g = gi / NT;
        const int t = (gi % NT) * 16 + (L & 1) + ((L >> 2) & 1) * 8 + ((L >> 4) & 1) * 4 + ((e >> 1) & 1) * 2;
        const int n = ((L >> 1) & 1) * 2 + (L & 8) + (e & 1) + (e >> 2) * 4;
        if (grp + g < groups && t < T) Y[static_cast<size_t>(t) * N + (grp + g) * 16 + n] = v * (1.0f / kScale);
    }
}

template <int QT, int NT, int G>
void launch(const void* W, const __half* x, float* y, int K, int N, int T, cudaStream_t st) {
    const int ctas = ((N >> 4) + G - 1) / G;
    int nw = force_nw;
    if (nw <= 0) {
        const auto it = tuned.find(tune_key(QT, K, N, NT));
        nw = it != tuned.end() ? it->second : (1600 + ctas / 2) / ctas;
    }
    k_volta_tc<QT, NT, G><<<ctas, std::clamp(nw, 1, kSeg) * 32, 0, st>>>(static_cast<const uint8_t*>(W), x, y, g.tab, N, K, T);
}

// How many warps per CTA are fastest depends on how many CTAs fit on an SM and how evenly the work then spreads over the SMs, which
// differs per type and shape; it is measured once per shape when the first such matrix is repacked. Results do not depend on it.
template <int QT>
void tune(const void* W, int K, int N, cudaStream_t st) {
    if (tuned.count(tune_key(QT, K, N, 1))) return;
    __half* x = nullptr;
    float* y = nullptr;
    const bool ok = cudaMalloc(&x, static_cast<size_t>(K) * 32 * sizeof(__half)) == cudaSuccess && cudaMalloc(&y, static_cast<size_t>(N) * 32 * sizeof(float)) == cudaSuccess &&
                    cudaMemsetAsync(x, 0, static_cast<size_t>(K) * 32 * sizeof(__half), st) == cudaSuccess;
    for (int nt = 1; ok && nt <= 2; ++nt) {
        double best = 1e30;
        int best_nw = 1;
        for (int nw = 1; nw <= kSeg; ++nw) {
            force_nw = nw;
            double t = 1e30;
            for (int r = 0; r < 4; ++r) {   // the first run only warms up
                cudaStreamSynchronize(st);
                const auto t0 = std::chrono::steady_clock::now();
                if (nt == 1) launch<QT, 1, 2>(W, x, y, K, N, 16, st);
                else launch<QT, 2, 2>(W, x, y, K, N, 32, st);
                cudaStreamSynchronize(st);
                if (r) t = std::min(t, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
            }
            if (t < best * 0.98) {   // more warps only if clearly faster
                best = t;
                best_nw = nw;
            }
        }
        force_nw = 0;
        tuned[tune_key(QT, K, N, nt)] = best_nw;
    }
    if (x) cudaFree(x);
    if (y) cudaFree(y);
    (void)cudaGetLastError();
}

template <int QT>
void project_all(const void* W, const __half* x, float* y, int K, int N, int T, cudaStream_t st) {
    for (int t = 0; t < T; t += 32) {
        const int n = std::min(T - t, 32);
        const __half* xi = x + static_cast<size_t>(t) * K;
        float* yi = y + static_cast<size_t>(t) * N;
        if (n <= 16) launch<QT, 1, 2>(W, xi, yi, K, N, n, st);
        else launch<QT, 2, 2>(W, xi, yi, K, N, n, st);
    }
}

// ---- prompt chunks (T > 64): rows unpacked to FP16 for a cuBLAS GEMM, attention through cuBLAS ----------------------------
// grid (16-row groups, K splits); the 8 warps share the blocks of the split
template <int QT>
__global__ void __launch_bounds__(256) k_unpack(const uint8_t* __restrict__ W, half* __restrict__ out, const uint32_t* __restrict__ tab,
                                                int nb, int S) {
    constexpr int TW = table_words<QT>();
    __shared__ __align__(16) uint32_t sT[TW ? TW : 4];
    const int lane = threadIdx.x & 31, row = lane_row(lane), h = lane_half(lane);   // the lanes of the packed layout: whole-line loads
    if constexpr (TW > 0) {
        for (int i = threadIdx.x; i < TW / 4; i += 256)
            reinterpret_cast<uint4*>(sT)[i] = __ldg(reinterpret_cast<const uint4*>(tab + table_offset<QT>()) + i);
        __syncthreads();
    }
    constexpr int GB = 16 * block_bytes<QT>();
    const int b0 = nb * static_cast<int>(blockIdx.y) / S, b1 = nb * (static_cast<int>(blockIdx.y) + 1) / S;
    const uint8_t* base = W + static_cast<size_t>(blockIdx.x) * nb * GB;
    half* dst = out + (static_cast<size_t>(blockIdx.x) * 16 + row) * nb * 256;
    for (int b = b0 + static_cast<int>(threadIdx.x >> 5); b < b1; b += 8) {
        const uint8_t* gp = base + static_cast<size_t>(b) * GB;
        for (int c = 0; c < 2; ++c) {
            Decoder<QT> dec;
            dec.load(gp, row, lane, c, h);
#pragma unroll
            for (int m = 0; m < 8; ++m) *reinterpret_cast<uint4*>(dst + b * 256 + c * 128 + m * 16 + h * 8) = dec.step(m, sT);
        }
    }
}

template <int QT>
void unpack(const uint8_t* W, half* out, int row0, int rows, int nb, cudaStream_t st) {
    const int groups = rows / 16, S = std::max(1, std::min(nb / 8, 1024 / groups));
    k_unpack<QT><<<dim3(groups, S), 256, 0, st>>>(W + static_cast<size_t>(row0) * nb * block_bytes<QT>(), out, g.tab, nb, S);
}

constexpr int kHeadDim = 128, kGroup = 16;   // attention: head size, query heads per KV head
constexpr size_t kArenaBytes = 288u << 20;    // one scratch for both: a whole unpacked FFN matrix, or 48M scores (FP32) + their weights (FP16)
constexpr int kAttnTokens = 1024;            // most query tokens per tile

struct Scratch {
    half* panel = nullptr;   // unpacked rows of a matrix; attention keeps its scores [query][key] and their exp(score - max) * 2^14 here
    size_t panel_bytes = 0;
    half* qh = nullptr;      // queries of one KV head [token * 16 + head][128]
    float* o = nullptr;      // their outputs before the 1 / sum
    float* inv = nullptr;    // 1 / sum per query
    half* sk = nullptr;      // staged Q4_1 keys and values
    half* sv = nullptr;
    size_t stage_tokens = 0;
};
Scratch sc;

// queries of the 16 heads of one KV head, tokens [t0, t0 + nt), as FP16
__global__ void k_pack_q(const float* __restrict__ q, half* __restrict__ qh, int t0, int nt, int h0, int n_head) {
    const int n = nt * kGroup * kHeadDim;
    for (int i = blockIdx.x * 256 + threadIdx.x; i < n; i += gridDim.x * 256) {
        const int r = i >> 7, d = i & 127;
        qh[i] = __float2half(q[(static_cast<size_t>(t0 + (r >> 4)) * n_head + h0 + (r & 15)) * kHeadDim + d]);
    }
}

// One CTA per query: softmax over its keys. Keys are positions kb + row; the query of token t sees positions [beg, pos_first + t].
__global__ void __launch_bounds__(256) k_softmax(const float* __restrict__ S, half* __restrict__ P, float* __restrict__ inv,
                                                 int nk, int kb, int pos_first, int sw_win) {
    __shared__ float red[8];
    const int r = blockIdx.x, tid = threadIdx.x;
    const int end = pos_first + (r >> 4) + 1;
    const int beg = (sw_win > 0 && end > sw_win) ? end - sw_win : 0;
    const int lo = max(beg - kb, 0), hi = min(end - kb, nk);
    const float* s = S + static_cast<size_t>(r) * nk;
    half* p = P + static_cast<size_t>(r) * nk;
    float m = -INFINITY;
    for (int i = lo + tid; i < hi; i += 256) m = fmaxf(m, s[i]);
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, d));
    if ((tid & 31) == 0) red[tid >> 5] = m;
    __syncthreads();
    m = fmaxf(fmaxf(fmaxf(red[0], red[1]), fmaxf(red[2], red[3])), fmaxf(fmaxf(red[4], red[5]), fmaxf(red[6], red[7])));
    __syncthreads();
    float sum = 0.0f;
    for (int i = tid; i < nk; i += 256) {
        half e = __float2half(0.0f);
        if (i >= lo && i < hi) {
            e = __float2half(expf(s[i] - m) * 16384.0f);
            sum += __half2float(e);   // the rounded weight, so the weights sum to exactly 1 after the division
        }
        p[i] = e;
    }
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, d);
    if ((tid & 31) == 0) red[tid >> 5] = sum;
    __syncthreads();
    if (tid == 0) {
        sum = red[0] + red[1] + red[2] + red[3] + red[4] + red[5] + red[6] + red[7];
        inv[r] = sum > 0.0f ? 1.0f / sum : 0.0f;
    }
}

__global__ void k_scatter_o(const float* __restrict__ o, const float* __restrict__ inv, float* __restrict__ out, int t0, int nt, int h0,
                            int n_head) {
    const int n = nt * kGroup * kHeadDim;
    for (int i = blockIdx.x * 256 + threadIdx.x; i < n; i += gridDim.x * 256) {
        const int r = i >> 7, d = i & 127;
        out[(static_cast<size_t>(t0 + (r >> 4)) * n_head + h0 + (r & 15)) * kHeadDim + d] = o[i] * inv[r];
    }
}

// Q4_1 KV cache (20 bytes per 32 values: FP16 scale, FP16 minimum, 16 bytes of nibbles, low nibbles first) -> FP16
__global__ void k_stage_q4_1(const uint8_t* __restrict__ ck, const uint8_t* __restrict__ cv, half* __restrict__ k, half* __restrict__ v,
                             size_t blocks) {
    for (size_t i = static_cast<size_t>(blockIdx.x) * 256 + threadIdx.x; i < blocks * 2; i += static_cast<size_t>(gridDim.x) * 256) {
        const size_t blk = i >> 1;
        const uint8_t* src = ((i & 1) ? cv : ck) + blk * 20;
        half* dst = ((i & 1) ? v : k) + blk * 32;
        const float d = __half2float(*reinterpret_cast<const half*>(src)), m = __half2float(*reinterpret_cast<const half*>(src + 2));
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            const uint32_t qw = *reinterpret_cast<const uint32_t*>(src + 4 + w * 4);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                dst[w * 4 + j] = __float2half(fmaf(static_cast<float>((qw >> (8 * j)) & 15u), d, m));
                dst[16 + w * 4 + j] = __float2half(fmaf(static_cast<float>((qw >> (8 * j + 4)) & 15u), d, m));
            }
        }
    }
}

template <class T>
bool room(T*& p, size_t bytes) {
    if (p) return true;
    if (cudaMalloc(&p, bytes) == cudaSuccess) return true;
    (void)cudaGetLastError();
    p = nullptr;
    return false;
}

template <int QT>
bool repack_all(uint8_t* W, int K, int N, cudaStream_t st) {
    const int nb = K >> 8;
    const size_t gbytes = static_cast<size_t>(nb) * 16 * block_bytes<QT>();
    const int step = std::max(1, static_cast<int>(kRepackScratch / gbytes));
    uint8_t* tmp = nullptr;
    if (cudaMalloc(&tmp, step * gbytes) != cudaSuccess) return false;
    bool ok = true;
    for (int g0 = 0; ok && g0 < N / 16; g0 += step) {
        const int n = std::min(step, N / 16 - g0);
        ok = cudaMemcpyAsync(tmp, W + g0 * gbytes, n * gbytes, cudaMemcpyDeviceToDevice, st) == cudaSuccess;
        k_repack<QT><<<2560, 128, 0, st>>>(tmp, W + g0 * gbytes, nb, n);
        ok = ok && cudaGetLastError() == cudaSuccess;
    }
    ok = cudaStreamSynchronize(st) == cudaSuccess && ok;
    cudaFree(tmp);
    return ok;
}

uint16_t half_bits(int v) {   // exact for |v| <= 2048
    if (v == 0) return 0;
    const uint16_t s = v < 0 ? 0x8000u : 0u;
    const unsigned a = static_cast<unsigned>(v < 0 ? -v : v);
    int e = 31;
    while (!(a >> e)) --e;
    return static_cast<uint16_t>(s | ((e + 15) << 10) | ((e <= 10 ? a << (10 - e) : a >> (e - 10)) & 0x3FFu));
}

#define VTC_ALL(X) X(8) X(10) X(11) X(12) X(14) X(16) X(17) X(18) X(19) X(21) X(22) X(23) X(29) X(42)

}  // namespace

bool init() {
    int dev = -1;
    if (cudaGetDevice(&dev) != cudaSuccess) return false;
    if (g.dev == dev) return true;
    if (g.dev >= 0) return false;   // one Volta card
    std::vector<uint32_t> t(kTabWords, 0);
    auto* h = reinterpret_cast<uint16_t*>(t.data());
    auto grid8 = [&](int off, const uint64_t* grid, int n) {
        for (int i = 0; i < n; ++i)
            for (int k = 0; k < 8; ++k) h[off * 2 + i * 8 + k] = half_bits(static_cast<int8_t>(grid[i] >> (8 * k)));
    };
    auto grid4 = [&](int off, const uint32_t* grid, int n) {
        for (int i = 0; i < n; ++i)
            for (int k = 0; k < 4; ++k) h[off * 2 + i * 4 + k] = half_bits(static_cast<int8_t>(grid[i] >> (8 * k)));
    };
    grid8(table_offset<IQ2_XXS>(), iq::iq2xxs_grid, 256);
    grid8(table_offset<IQ2_XS>(), iq::iq2xs_grid, 512);
    grid8(table_offset<IQ2_S>(), iq::iq2s_grid, 1024);
    grid4(table_offset<IQ3_XXS>(), iq::iq3xxs_grid, 256);
    grid4(table_offset<IQ3_S>(), iq::iq3s_grid, 512);
    for (int i = 0; i < 2048; ++i) {   // ternary value + 1: even weights in the low byte, odd ones in the high byte
        uint32_t v = 0;
        for (int k = 0; k < 8; ++k) v |= static_cast<uint32_t>(static_cast<int8_t>(iq::iq1s_grid[i] >> (8 * k)) + 1) << ((k >> 1) * 2 + (k & 1) * 8);
        h[table_offset<IQ1_S>() * 2 + i] = static_cast<uint16_t>(v);
    }
    for (int i = 0; i < 256; ++i) {
        h[table_offset<IQ4_XS>() * 2 + i * 2] = half_bits(iq::kvalues_iq4nl[i & 15]);
        h[table_offset<IQ4_XS>() * 2 + i * 2 + 1] = half_bits(iq::kvalues_iq4nl[i >> 4]);
    }
    if (cudaMalloc(&g.tab, kTabWords * 4) != cudaSuccess ||
        cudaMemcpy(g.tab, t.data(), kTabWords * 4, cudaMemcpyHostToDevice) != cudaSuccess) return false;
    g.dev = dev;
    return true;
}

bool supported(int qt, int K, int N) noexcept {
    if (g.dev < 0 || (K & 255) != 0 || (N & 15) != 0) return false;
    switch (qt) {
#define VTC_X(Q) case Q:
        VTC_ALL(VTC_X) return true;
#undef VTC_X
        default: return false;
    }
}

bool repack(int qt, void* W, int K, int N, cudaStream_t st) {
    if (!supported(qt, K, N)) return false;
    switch (qt) {
#define VTC_X(Q) case Q: if (!repack_all<Q>(static_cast<uint8_t*>(W), K, N, st)) return false; tune<Q>(W, K, N, st); return true;
        VTC_ALL(VTC_X)
#undef VTC_X
        default: return false;
    }
}

bool on_device() {   // the tables and the scratch belong to the one card init() ran on
    int dev = -1;
    return g.dev >= 0 && cudaGetDevice(&dev) == cudaSuccess && dev == g.dev;
}

// The scratch both prompt-chunk paths use, as large as fits (they never run at the same time).
bool arena() {
    for (size_t bytes = kArenaBytes; bytes >= (32u << 20) && !sc.panel; bytes >>= 1) {
        if (room(sc.panel, bytes)) sc.panel_bytes = bytes;
    }
    return sc.panel != nullptr;
}

bool project_gemm(cublasHandle_t blas, int qt, const void* W, const __half* x, float* y, int K, int N, int T, cudaStream_t st) {
    if (!supported(qt, K, N)) return false;
    if (!arena()) return false;
    const int nb = K >> 8, step = static_cast<int>(std::min<size_t>(sc.panel_bytes / 2 / K, 1 << 20)) & ~15;
    if (step < 16) return false;
    const float alpha = 1.0f / kScale, beta = 0.0f;
    const auto* w = static_cast<const uint8_t*>(W);
    for (int r0 = 0; r0 < N; r0 += step) {
        const int rows = std::min(step, N - r0);
        switch (qt) {
#define VTC_X(Q) case Q: unpack<Q>(w, sc.panel, r0, rows, nb, st); break;
            VTC_ALL(VTC_X)
#undef VTC_X
        }
        if (cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, rows, T, K, &alpha, sc.panel, CUDA_R_16F, K, x, CUDA_R_16F, K, &beta, y + r0,
                         CUDA_R_32F, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT) != CUBLAS_STATUS_SUCCESS) return false;
    }
    return cudaGetLastError() == cudaSuccess;
}

bool stage_q4_1(const void* cache_k, const void* cache_v, int tokens, int n_kv, const __half** k, const __half** v, cudaStream_t st) {
    if (!on_device() || tokens <= 0) return false;
    const size_t per_tok = static_cast<size_t>(n_kv) * kHeadDim;
    if (static_cast<size_t>(tokens) > sc.stage_tokens) {
        if (sc.sk) cudaFree(sc.sk);
        if (sc.sv) cudaFree(sc.sv);
        sc.sk = sc.sv = nullptr;
        sc.stage_tokens = 0;
        size_t want = 16384;
        while (want < static_cast<size_t>(tokens)) want *= 2;
        if (!room(sc.sk, want * per_tok * 2) || !room(sc.sv, want * per_tok * 2)) return false;
        sc.stage_tokens = want;
    }
    const size_t blocks = static_cast<size_t>(tokens) * per_tok / 32;
    k_stage_q4_1<<<static_cast<unsigned>(std::min<size_t>((blocks * 2 + 255) / 256, 4096)), 256, 0, st>>>(
        static_cast<const uint8_t*>(cache_k), static_cast<const uint8_t*>(cache_v), sc.sk, sc.sv, blocks);
    *k = sc.sk;
    *v = sc.sv;
    return cudaGetLastError() == cudaSuccess;
}

bool attention(cublasHandle_t blas, const float* q, const __half* k, const __half* v, float* out, int pos0, int T, int n_head, int n_kv,
               int sw_win, int ring_cap, float scale, cudaStream_t st) {
    if (!on_device() || T <= 0 || n_head != n_kv * kGroup) return false;
    if (!arena() || !room(sc.qh, static_cast<size_t>(kAttnTokens) * kGroup * kHeadDim * 2) ||
        !room(sc.o, static_cast<size_t>(kAttnTokens) * kGroup * kHeadDim * 4) || !room(sc.inv, static_cast<size_t>(kAttnTokens) * kGroup * 4)) return false;
    const size_t elems = sc.panel_bytes / 6;   // scores of a tile: 4 B each, then 2 B each for their weights
    float* const sS = reinterpret_cast<float*>(sc.panel);
    half* const sP = reinterpret_cast<half*>(sS + elems);
    const int lda = n_kv * kHeadDim;
    const float zero = 0.0f, one = 1.0f;
    auto slot = [&](int pos) { return ring_cap > 0 ? pos % ring_cap : pos; };
    for (int t0 = 0; t0 < T;) {
        // a sliding window sees at most sw_win + tokens - 1 keys, so short tiles waste little; a full-attention tile is as long as the scores allow
        int tt = std::min(T - t0, sw_win > 0 ? 256 : kAttnTokens);
        auto keys = [&](int n) { return pos0 + t0 + n - (sw_win > 0 ? std::max(0, pos0 + t0 + 1 - sw_win) : 0); };
        while (tt > 1 && static_cast<size_t>(keys(tt)) * tt * kGroup > elems) tt = (tt + 1) / 2;
        const int ke = pos0 + t0 + tt, nk = keys(tt), kb = ke - nk, nq = tt * kGroup;
        if (static_cast<size_t>(nk) * nq > elems || (ring_cap > 0 && nk > ring_cap)) return false;
        const unsigned small = static_cast<unsigned>(std::min((nq * kHeadDim + 255) / 256, 1024));
        for (int h = 0; h < n_kv; ++h) {
            k_pack_q<<<small, 256, 0, st>>>(q, sc.qh, t0, tt, h * kGroup, n_head);
            // scores[query][key] = scale * K Q^T, one GEMM per stretch of the ring that is contiguous in memory
            for (int a = kb; a < ke;) {
                const int b = ring_cap > 0 ? std::min(ke, (a / ring_cap + 1) * ring_cap) : ke;
                if (cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, b - a, nq, kHeadDim, &scale, k + (static_cast<size_t>(slot(a)) * n_kv + h) * kHeadDim,
                                 CUDA_R_16F, lda, sc.qh, CUDA_R_16F, kHeadDim, &zero, sS + (a - kb), CUDA_R_32F, nk, CUBLAS_COMPUTE_32F,
                                 CUBLAS_GEMM_DEFAULT) != CUBLAS_STATUS_SUCCESS) return false;
                a = b;
            }
            k_softmax<<<nq, 256, 0, st>>>(sS, sP, sc.inv, nk, kb, pos0 + t0, sw_win);
            for (int a = kb; a < ke;) {
                const int b = ring_cap > 0 ? std::min(ke, (a / ring_cap + 1) * ring_cap) : ke;
                if (cublasGemmEx(blas, CUBLAS_OP_N, CUBLAS_OP_N, kHeadDim, nq, b - a, &one, v + (static_cast<size_t>(slot(a)) * n_kv + h) * kHeadDim,
                                 CUDA_R_16F, lda, sP + (a - kb), CUDA_R_16F, nk, a == kb ? &zero : &one, sc.o, CUDA_R_32F, kHeadDim,
                                 CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT) != CUBLAS_STATUS_SUCCESS) return false;
                a = b;
            }
            k_scatter_o<<<small, 256, 0, st>>>(sc.o, sc.inv, out, t0, tt, h * kGroup, n_head);
        }
        t0 += tt;
    }
    return cudaGetLastError() == cudaSuccess;
}

void debug_force_warps(int nw) { force_nw = nw; }
int debug_tuned_warps(int qt, int K, int N, int T) { const auto it = tuned.find(tune_key(qt, K, N, T > 16 ? 2 : 1)); return it == tuned.end() ? 0 : it->second; }

// Tuning aid: CTAs of the T <= 16 kernel that fit on one SM with nw warps each, 0 if the type is not built.
int debug_blocks_per_sm(int qt, int nw) {
    int n = 0;
    switch (qt) {
#define VTC_X(Q) case Q: cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n, k_volta_tc<Q, 1, 2>, nw * 32, 0); break;
        VTC_ALL(VTC_X)
#undef VTC_X
    }
    return n;
}

void tile_x(const float* x, __half* out, int K, int T, cudaStream_t st) {
    const int TP = (T + 15) & ~15;
    k_tile_x<<<std::min((TP * K + 255) / 256, 1280), 256, 0, st>>>(x, out, K, T, TP);
}

bool project(int qt, const void* W, const __half* x, float* y, int K, int N, int T, cudaStream_t st) {
    if (!supported(qt, K, N)) return false;
    switch (qt) {
#define VTC_X(Q) case Q: project_all<Q>(W, x, y, K, N, T, st); break;
        VTC_ALL(VTC_X)
#undef VTC_X
    }
    return cudaGetLastError() == cudaSuccess;
}

}  // namespace strata::glimmer::volta_tc
