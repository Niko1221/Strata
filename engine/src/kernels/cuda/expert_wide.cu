// src/kernels/cuda/expert_wide.cu - a layer's experts for checking steps of 9 to 32 tokens in one kernel, bit for bit the present kernels' results.
//
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Niko1221 and the Strata contributors
//
// STRATA_EXPERT_WIDE=1 (expert_wide.hpp).  The present path needs up to eleven launches a layer: tiles, gate and up, down, both again for the experts
// with few tokens, four for the shared expert beside them, two for its gate value.  Here one launch does all of it.
//
// One block of 512 threads stays on every shader unit and draws work from one queue: the shared expert's gate and up, its gate value, the experts' gate
// and up (32 hidden values of one expert at a time, for all its tokens), then the down rows.  A piece of work has pages of 256 blocks of 256 weights
// (28 to 37 KB).  A block has room for two pages; while it computes one, the next one is on its way (cp.async), so the bus never waits for arithmetic.
// Every weight is read once.  The down rows of the first experts load while gate and up of the last ones are still at work; a down piece waits until the
// 16 pieces of its hidden vector are written, which the queue's order makes rare.  No deadlock: all gate/up pieces are drawn before the first down piece,
// and they wait for nobody.
//
// Arithmetic.  All products run on the INT8 tensor cores, 16 rows x 8 tokens at once, whatever the number of tokens: unpacking the weights costs more
// than the products, and it is the same for one token and for eight.  The sums over 32 (IQ4_XS, Q3_K, Q2_K) or 8 (Q4_K, Q8_0) weights are integers and
// exact.  Everything after them is done in FP32 exactly as native_gu_fused_kernel, native_down_lds_kernel and moe_sh9_q4.cuh do it: the same products,
// the same fused multiply-adds, the same tree of additions (lane butterfly 16, 8, 4, 2, 1).  A warp computes one subtree; the warps' sums meet in shared
// memory.  An integer d below 2^22 becomes a float without a conversion: the tensor core adds it to the bits of 1.5 * 2^23.
//
// Two versions of the kernel with the same results.  Small cards: at most 64 registers a thread; Q4_K takes 4 tokens at a time.  Cards with 100 units and
// more: up to 128 registers, Q4_K unpacks its weights once for 8 tokens; the plan is read in one go; and the down rows of the experts with more than 8 tokens
// are drawn in the middle of the gate/up pieces instead of behind them, because they take longest and nothing should wait for them at the end.

#include "strata/kernels/expert_wide.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/pdl.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <mutex>
#include <type_traits>
#include <utility>

#if !defined(__HIPCC__) && !defined(STRATA_USE_HIP)

namespace strata::kernels {
namespace {

struct Q81 { half2 ds; int8_t qs[32]; };   // an activation block: the scale and the sum, 32 values
static_assert(sizeof(Q81) == 36);

constexpr int kMaxTok = 32, kMaxGroups = 256, kSlots = 16;
constexpr int kThreads = 512;
// shared memory behind the two pages
constexpr int kXRow = 2080;                                 // one token's 2048 values, and 32 bytes so that the tokens lie in different banks
constexpr int kXBytes = 8 * kXRow, kDxBytes = 64 * 8 * 2, kPartBytes = 8 * 512, kHalfBytes = 8 * 32 * 4, kSumBytes = 64 * 8 * 8;

enum Kind : int { kEnd = 0, kNothing, kGateValue, kSharedGu, kGu, kSharedDown, kDown };
struct Item {
    int kind, e0, n, at;             // entries (or tokens) e0 .. e0 + n - 1; at: which 32 hidden values, or which down rows
    int flag, chunks, m20, pages;    // chunks of 16 bytes a page; m20: 2^20 / (chunks a row) for the 16 bytes between rows, 0 = no gap
    const uint8_t* src[4];           // nullptr: a missing expert
};
struct alignas(16) Plan {
    Item item[2];
    unsigned long long ref;          // some expert's address; the others are within 32 GB of it
    unsigned epoch;
    int ng, heavy;                   // heavy: so many groups at the plan's beginning have more than 8 tokens (its order is: largest first)
    uint32_t lo[kMaxGroups];         // address / 16, low 32 bits
    uint16_t start[kMaxGroups + 2];  // first entry; bit 15: the expert is missing
    uint8_t tok[8 * kMaxTok], dst[8 * kMaxTok];
};
// Per verifier.  ticket: the queue; flag: gate/up piece t of group g is written (== epoch + 1).  A launch leaves the ticket at 0 and the epoch one higher.
struct Ctl { unsigned ticket, ticket2, epoch, pad[13]; unsigned flag[4 + kMaxGroups][16]; };
__device__ Ctl g_wide_ctl[kSlots];

struct Args {
    const unsigned long long* grp_ptr;
    const int32_t *grp_start, *n_groups, *ent_dst, *ent_tok;
    const Q81* x;
    Q81* hq;
    float* out;
    const uint8_t *sh_gate, *sh_up, *sh_down;
    Q81* sh_hq;
    float* sh_out;
    const uint16_t* gate_row;
    const float* gate_x;
    float* gate_value;
    unsigned* missing;               // the engine's counter of missing experts (mapped host memory) or nullptr
    long long up_off, down_off;
    int gu_type, d_type, gu_row, d_row, n_tok, page, slot, phase, early;   // phase: 1 gate and up, 2 down, 3 both
};

__host__ __device__ constexpr int row_gap_m20(int chunks_a_row) { return (1 << 20) / chunks_a_row + 1; }
constexpr int page_bytes_gu(int type) { return type == 23 ? 32 * 1104 : type == 12 ? 32 * 1168 : type == 11 ? 32 * 880 : 32 * 688; }
constexpr int page_bytes_down(int type) { return type == 23 ? 128 * 272 : 128 * 288; }

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900

constexpr int kMagic = 0x4B400000;   // 1.5 * 2^23
constexpr float kMagicF = 12582912.0f;

__device__ __forceinline__ uint32_t sm32(const uint8_t* p) { return *reinterpret_cast<const uint32_t*>(p); }
__device__ __forceinline__ uint2 sm64(const uint8_t* p) { return *reinterpret_cast<const uint2*>(p); }
__device__ __forceinline__ uint4 sm128(const uint8_t* p) { return *reinterpret_cast<const uint4*>(p); }
__device__ __forceinline__ uint32_t sm16(const uint8_t* p) { return *reinterpret_cast<const uint16_t*>(p); }
__device__ __forceinline__ uint32_t sm32_by2(const uint8_t* p) { return sm16(p) | (sm16(p + 2) << 16); }
__device__ __forceinline__ uint32_t fresh(const void* p) {   // from L2, never from L1, and never moved over a barrier
    uint32_t v;
    asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(v) : "l"(p));
    return v;
}
__device__ __forceinline__ float h2f(uint32_t bits) { return __half2float(__ushort_as_half((unsigned short) bits)); }
__device__ __forceinline__ float small_float(uint32_t v) { return __uint_as_float(v | 0x4B000000u) - 8388608.0f; }   // v < 2^23

// 16 rows (lane / 4 and + 8) x 8 columns (2 (lane % 4) and + 1), 32 or 16 values a sum; the sums come back as 1.5 * 2^23 + sum
__device__ __forceinline__ void tensor32(float (&f)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    int d0, d1, d2, d3;
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %10, %10, %10};"
        : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(kMagic));
    f[0] = __int_as_float(d0); f[1] = __int_as_float(d1); f[2] = __int_as_float(d2); f[3] = __int_as_float(d3);
}
__device__ __forceinline__ void tensor16(float (&f)[4], uint32_t a0, uint32_t a1, uint32_t b0) {
    int d0, d1, d2, d3;
    asm("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0, %1, %2, %3}, {%4, %5}, {%6}, {%7, %7, %7, %7};"
        : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3) : "r"(a0), "r"(a1), "r"(b0), "r"(kMagic));
    f[0] = __int_as_float(d0); f[1] = __int_as_float(d1); f[2] = __int_as_float(d2); f[3] = __int_as_float(d3);
}

// A tree of N leaves added pairwise, leaf 0 with 1 first (so bit 0 of the leaf's number is the first stage of the butterfly), never more than log2 N + 1
// partial sums alive.  leaf(integral_constant<int, i>, v) fills the NV values of a lane.
__host__ __device__ constexpr int ones_below(int i) { return (i & 1) ? 1 + ones_below(i >> 1) : 0; }
template <int I, int N, int NV, class Leaf>
__device__ __forceinline__ void tree(float (&st)[5][NV], const Leaf& leaf) {
    if constexpr (I < N) {
        float v[NV];
        leaf(std::integral_constant<int, I>{}, v);
        constexpr int m = ones_below(I);
#pragma unroll
        for (int l = 0; l < m; ++l)
#pragma unroll
            for (int k = 0; k < NV; ++k) v[k] = __fadd_rn(st[l][k], v[k]);
#pragma unroll
        for (int k = 0; k < NV; ++k) st[m][k] = v[k];
        tree<I + 1, N, NV>(st, leaf);
    }
}

// ---- IQ4_XS, Q3_K, Q2_K: one sum per 32 weights, 8 of them a block of 256
__host__ __device__ constexpr int block_bytes(int type) { return type == 23 ? 136 : type == 12 ? 144 : type == 11 ? 110 : 84; }
__host__ __device__ constexpr int gu_stride(int type) { return type == 23 ? 1104 : type == 12 ? 1168 : type == 11 ? 880 : 688; }   // bytes from row to row in shared memory
__host__ __device__ constexpr int down_stride(int type) { return type == 23 ? 272 : 288; }

struct Where {              // what a lane reads: its first row, its tokens' values and scales
    const uint8_t *row, *x, *dx, *sums;
    int lane, b;            // b: which 32 weights of a block of 256
};
__device__ __forceinline__ void unpack4(uint32_t q, uint32_t& a, uint32_t& b) {   // the 16 values of IQ4_XS, four a word: codes 0 .. 3, codes 4 .. 7
    const uint32_t at = q & 0x77777777u, half = ((q >> 1) & 0x44444444u) | 0x32103210u;
    a = __byte_perm(__byte_perm(0xBFAD9881u, 0xF6EADDCFu, at), __byte_perm(0x26190D01u, 0x71594535u, at), half);
    b = __byte_perm(__byte_perm(0xBFAD9881u, 0xF6EADDCFu, at >> 16), __byte_perm(0x26190D01u, 0x71594535u, at >> 16), half >> 16);
}
// Q3_K: -(w - 4) * s for four 3-bit values, -32 <= s <= 31 (the other sign would not fit into a byte)
__device__ __forceinline__ uint32_t times_scale3(uint32_t w, int s) {
    const uint32_t a = (uint32_t) (s < 0 ? -s : s), flip = s < 0 ? 0u : 0x07070707u, bias = 0x01010101u * (128u - (s < 0 ? 4u : 3u) * a);
    return ((w ^ flip) * a + bias) ^ 0x80808080u;
}
// v = the sums of block KB for the lane's 2 rows x 2 tokens, added to v with one rounding (FIRST: to zero)
template <int TYPE, int RS, int KB, bool FIRST>
__device__ __forceinline__ void sum32(const Where& p, float (&v)[4]) {
    const int tig = p.lane & 3, b = p.b;
    const uint8_t *r0 = p.row + KB * block_bytes(TYPE), *r1 = r0 + 8 * RS;
    const uint2 xx = sm64(p.x + KB * 256);
    const uint32_t hh = sm32(p.dx + KB * 128);
    const float dx0 = h2f(hh & 0xffffu), dx1 = h2f(hh >> 16);
    float f[4];
    if constexpr (TYPE == 23) {
        const int at = 8 + 16 * b + 4 * tig;
        uint32_t a0, a1, a2, a3;
        unpack4(sm32(r0 + at), a0, a2);
        unpack4(sm32(r1 + at), a1, a3);
        const uint2 h0 = sm64(r0), h1 = sm64(r1);          // scale | high bits of the 8 factors << 16, low bits of the factors
        tensor32(f, a0, a1, a2, a3, xx.x, xx.y);
        auto factor = [&](const uint2 h) {                 // 0 .. 63, minus 32
            const uint32_t u = (((h.y >> (4 * b)) & 0x0Fu) | ((h.x >> (12 + 2 * b)) & 0x30u)) | 0x4B000000u;
            return __uint_as_float(u) - 8388640.0f;
        };
        const float l0 = factor(h0), l1 = factor(h1), c0 = __fmul_rn(l0, -kMagicF), c1 = __fmul_rn(l1, -kMagicF);
        const float d0 = h2f(h0.x & 0xffffu), d1 = h2f(h1.x & 0xffffu);
        // (every product but the last is exact: a scale has 11 bits, sum x factor stays below 2^24)
        v[0] = __fmaf_rn(__fmul_rn(d0, dx0), __fmaf_rn(f[0], l0, c0), FIRST ? 0.0f : v[0]);
        v[1] = __fmaf_rn(__fmul_rn(d0, dx1), __fmaf_rn(f[1], l0, c0), FIRST ? 0.0f : v[1]);
        v[2] = __fmaf_rn(__fmul_rn(d1, dx0), __fmaf_rn(f[2], l1, c1), FIRST ? 0.0f : v[2]);
        v[3] = __fmaf_rn(__fmul_rn(d1, dx1), __fmaf_rn(f[3], l1, c1), FIRST ? 0.0f : v[3]);
    } else if constexpr (TYPE == 11) {
        const int q_at = 32 + 32 * (b >> 2) + 4 * tig, sh = 2 * (b & 3), turn = (b + 30) & 31;
        auto word = [&](const uint8_t* r, int half) {      // four 3-bit values
            const uint32_t q = (KB & 1) ? sm32_by2(r + q_at + 16 * half) : sm32(r + q_at + 16 * half);
            const uint32_t h = (KB & 1) ? sm32_by2(r + 4 * tig + 16 * half) : sm32(r + 4 * tig + 16 * half);
            return ((q >> sh) & 0x03030303u) | (__funnelshift_r(h, h, (uint32_t) turn) & 0x04040404u);
        };
        auto scales = [&](const uint8_t* r) {              // the factors of the two halves, + 32, one a byte
            const uint32_t lo = sm16(r + 96 + ((2 * b) & 7)) >> (4 * (b >> 2)), hi = sm16(r + 104 + ((2 * b) & 3)) >> (2 * (b >> 1));
            return (lo & 0x0F0Fu) | ((hi & 0x0303u) << 4);
        };
        const uint32_t s0 = scales(r0), s1 = scales(r1);
        const uint32_t a0 = times_scale3(word(r0, 0), (int) (s0 & 0xffu) - 32), a2 = times_scale3(word(r0, 1), (int) (s0 >> 8) - 32);
        const uint32_t a1 = times_scale3(word(r1, 0), (int) (s1 & 0xffu) - 32), a3 = times_scale3(word(r1, 1), (int) (s1 >> 8) - 32);
        tensor32(f, a0, a1, a2, a3, xx.x, xx.y);
        const float d0 = h2f(sm16(r0 + 108)), d1 = h2f(sm16(r1 + 108));
        v[0] = __fmaf_rn(__fmul_rn(d0, dx0), __fsub_rn(kMagicF, f[0]), FIRST ? 0.0f : v[0]);
        v[1] = __fmaf_rn(__fmul_rn(d0, dx1), __fsub_rn(kMagicF, f[1]), FIRST ? 0.0f : v[1]);
        v[2] = __fmaf_rn(__fmul_rn(d1, dx0), __fsub_rn(kMagicF, f[2]), FIRST ? 0.0f : v[2]);
        v[3] = __fmaf_rn(__fmul_rn(d1, dx1), __fsub_rn(kMagicF, f[3]), FIRST ? 0.0f : v[3]);
    } else {   // Q2_K
        const int q_at = 16 + 32 * (b >> 2) + 4 * tig, sh = 2 * (b & 3);
        const uint32_t s0 = sm16(r0 + 2 * b), s1 = sm16(r1 + 2 * b);   // a byte a half: factor, minimum << 4
        const uint32_t a0 = ((sm32(r0 + q_at) >> sh) & 0x03030303u) * (s0 & 15u), a2 = ((sm32(r0 + q_at + 16) >> sh) & 0x03030303u) * ((s0 >> 8) & 15u);
        const uint32_t a1 = ((sm32(r1 + q_at) >> sh) & 0x03030303u) * (s1 & 15u), a3 = ((sm32(r1 + q_at + 16) >> sh) & 0x03030303u) * ((s1 >> 8) & 15u);
        tensor32(f, a0, a1, a2, a3, xx.x, xx.y);
        const uint32_t dm0 = sm32(r0 + 80), dm1 = sm32(r1 + 80);
        const float4 u = *reinterpret_cast<const float4*>(p.sums + KB * 512);   // the sums of the two halves' activations, token 2 tig, then + 1
        auto one = [&](float fi, uint32_t dm, uint32_t s, float ua, float ub, float dx, float& to) {
            const float m0 = small_float((s >> 4) & 15u), m1 = small_float(s >> 12);
            const float sumu = __fmaf_rn(ua, m0, __fmul_rn(ub, m1)), sumi = __fsub_rn(fi, kMagicF);   // both exact
            const float dmx = h2f(dm & 0xffffu), dmy = h2f(dm >> 16);
            const float t = dmx * sumi - dmy * sumu;       // (left to the compiler as in the present kernels: it fuses the first product)
            to = __fmaf_rn(dx, t, FIRST ? 0.0f : to);
        };
        one(f[0], dm0, s0, u.x, u.y, dx0, v[0]);
        one(f[1], dm0, s0, u.z, u.w, dx1, v[1]);
        one(f[2], dm1, s1, u.x, u.y, dx0, v[2]);
        one(f[3], dm1, s1, u.z, u.w, dx1, v[3]);
    }
}
// gate or up rows: the 8 blocks of a row for one b.  Butterfly 16, 8 over the blocks k % 4, each the fused sum of blocks k and k + 4
template <int TYPE>
__device__ __forceinline__ void gu_32(const Where& p, float (&r)[4]) {
    float st[5][4];
    tree<0, 4, 4>(st, [&](auto i, float (&v)[4]) {
        constexpr int I = decltype(i)::value, k = ((I & 1) << 1) | (I >> 1);
        sum32<TYPE, gu_stride(TYPE), k, true>(p, v);
        sum32<TYPE, gu_stride(TYPE), k + 4, false>(p, v);
    });
#pragma unroll
    for (int k = 0; k < 4; ++k) r[k] = st[2][k];
}
// down rows: 2 blocks a row; the lane's four b (p.b, + 4, + 2, + 6)
template <int TYPE>
__device__ __forceinline__ void down_32(const Where& p, float (&r)[4]) {
    float st[5][4];
    tree<0, 8, 4>(st, [&](auto i, float (&v)[4]) {
        constexpr int I = decltype(i)::value, db = ((I >> 1) & 1) * 4 + ((I >> 2) & 1) * 2;
        Where q = p;
        q.b = p.b + db;
        q.x = p.x + db * 32;
        q.dx = p.dx + db * 16;
        sum32<TYPE, down_stride(TYPE), (I & 1), true>(q, v);
    });
#pragma unroll
    for (int k = 0; k < 4; ++k) r[k] = st[3][k];
}

// ---- Q4_K: a term is 16 weights, 8 of each of two neighbouring 32s; both sums come from one tensor core step (4 tokens, two columns a token)
// row: the lane's first row; word: where its 4 bytes of codes are; perm: which bytes of the header belong to j; x: the lane's token, x_col: its column's 4 bytes
struct Where4 {
    const uint8_t *row, *x, *dx;
    int word, x_col;         // bytes behind row and x
    uint32_t perm, col_mask;
    int nib;                 // 0 low codes (first 32), 4 high codes (second 32)
};
template <int RS, int KB, int J>   // block, and j (0 or 2) beyond what the lane's addresses hold already
__device__ __forceinline__ void term_q4k(const Where4& p, float (&v)[2]) {
    constexpr int K = KB * 144, W = K + 32 * J, X = KB * 256 + J * 64, D = KB * 128 + J * 32;
    float f[4];
    {
        const uint32_t c0 = (sm32(p.row + p.word + W) >> p.nib) & 0x0F0F0F0Fu, c1 = (sm32(p.row + p.word + W + 8 * RS) >> p.nib) & 0x0F0F0F0Fu;
        tensor16(f, c0, c1, sm32(p.x + p.x_col + X) & p.col_mask);
    }
    float ua, ub;                                        // the sums of the token's 8 values of the first and of the second 32
    {
        const uint4 w = sm128(p.x + X);
        ua = __fsub_rn(__int_as_float(__dp4a(0x01010101, (int) w.y, __dp4a(0x01010101, (int) w.x, kMagic))), kMagicF);
        ub = __fsub_rn(__int_as_float(__dp4a(0x01010101, (int) w.w, __dp4a(0x01010101, (int) w.z, kMagic))), kMagicF);
    }
    const float dx0 = h2f(sm16(p.dx + D)), dx1 = h2f(sm16(p.dx + D + 16));
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        const uint4 h = sm128(p.row + K + r * 8 * RS);   // scale and minimum's scale, 12 bytes of 6-bit factors
        uint32_t s;                                      // factor, factor, minimum, minimum
        if constexpr (J == 0) s = __byte_perm(h.y, h.z, p.perm) & 0x3F3F3F3Fu;
        else s = (__byte_perm(h.w, h.w >> 4, p.perm) & 0x0F0F0F0Fu) | ((__byte_perm(h.y, h.z, p.perm) >> 2) & 0x30303030u);
        auto part = [&](uint32_t sel) { return __fsub_rn(__uint_as_float(__byte_perm(s, 0x4B000000u, sel)), 8388608.0f); };
        float sd = __fmaf_rn(dx0, __fmul_rn(__fsub_rn(f[2 * r], kMagicF), part(0x7440u)), 0.0f);
        sd = __fmaf_rn(dx1, __fmul_rn(__fsub_rn(f[2 * r + 1], kMagicF), part(0x7441u)), sd);
        float sm = __fmaf_rn(dx0, __fmul_rn(ua, part(0x7442u)), 0.0f);
        sm = __fmaf_rn(dx1, __fmul_rn(ub, part(0x7443u)), sm);
        v[r] = h2f(h.x & 0xffffu) * sd - h2f(h.x >> 16) * sm;   // (left to the compiler as in the present kernels: it fuses the first product)
    }
}
// gate or up: blocks k and k + 1 meet first, each the plain sum of the terms of blocks k, k + 2, k + 4, k + 6; then the two j of the lane.
// (Real loops, here and below: unrolled, the terms get interleaved and do not fit into the registers.)
template <int J>
__device__ __forceinline__ void gu_q4k_j(const Where4& p, float (&s)[2]) {
#pragma unroll 1
    for (int k = 0; k < 2; ++k) {
        Where4 a = p;
        a.row += k * 144; a.x += k * 256; a.dx += k * 128;
        float t[2], v[2];
        term_q4k<gu_stride(12), 0, J>(a, t);
        v[0] = __fadd_rn(0.0f, t[0]); v[1] = __fadd_rn(0.0f, t[1]);
        term_q4k<gu_stride(12), 2, J>(a, t);
        v[0] = __fadd_rn(v[0], t[0]); v[1] = __fadd_rn(v[1], t[1]);
        term_q4k<gu_stride(12), 4, J>(a, t);
        v[0] = __fadd_rn(v[0], t[0]); v[1] = __fadd_rn(v[1], t[1]);
        term_q4k<gu_stride(12), 6, J>(a, t);
        v[0] = __fadd_rn(v[0], t[0]); v[1] = __fadd_rn(v[1], t[1]);
        s[0] = k == 0 ? v[0] : __fadd_rn(s[0], v[0]);
        s[1] = k == 0 ? v[1] : __fadd_rn(s[1], v[1]);
    }
}
__device__ __forceinline__ void gu_q4k(const Where4& p, float (&r)[2]) {
    float s[2];
    gu_q4k_j<0>(p, r);
    gu_q4k_j<2>(p, s);
    r[0] = __fadd_rn(r[0], s[0]); r[1] = __fadd_rn(r[1], s[1]);
}
// down: 2 blocks, then j / 2, then j % 2, then q / 2 (the lane's q % 2 is the caller's)
__device__ __forceinline__ void down_q4k(const Where4& p, float (&r)[2]) {
#pragma unroll 1
    for (int q = 0; q < 2; ++q) {
        float s[2];
#pragma unroll 1
        for (int j = 0; j < 2; ++j) {
            Where4 a = p;
            a.word += 8 * q + 32 * j; a.x += 32 * q + 64 * j; a.dx += 32 * j;
            a.perm = j ? 0x7632u : 0x5410u;
            float st[5][2];
            tree<0, 4, 2>(st, [&](auto i, float (&v)[2]) {
                constexpr int I = decltype(i)::value;
                float t[2];
                term_q4k<down_stride(12), (I & 1), (I >> 1) * 2>(a, t);
                v[0] = __fadd_rn(0.0f, t[0]); v[1] = __fadd_rn(0.0f, t[1]);
            });
            s[0] = j == 0 ? st[2][0] : __fadd_rn(s[0], st[2][0]);
            s[1] = j == 0 ? st[2][1] : __fadd_rn(s[1], st[2][1]);
        }
        r[0] = q == 0 ? s[0] : __fadd_rn(r[0], s[0]);
        r[1] = q == 0 ? s[1] : __fadd_rn(r[1], s[1]);
    }
}

// The same for cards with many units, where a thread may have 128 registers: 4 or 8 tokens (HALVES 1, 2) on one unpacking of the weights, no loops, and fewer
// operations.  A scale times the sum of 8 activations is exact (11 + 10 bits), so scale x (sum x factor) and (scale x sum) x factor round to the same number;
// the down rows find those products and the scales in a table made while the hidden vectors are staged (behind their 512 bytes of each token).
constexpr int kTable = 1024;
template <int RS, int KB, int J, int QUP, bool ALL_J, bool TABLE, int HALVES>   // ALL_J: J is the whole j; QUP: added to q
__device__ __forceinline__ void term_q4k_big(const Where4& p, float (&v)[2 * HALVES]) {
    constexpr int K = KB * 144, W = K + 32 * J + 4 * QUP, X = KB * 256 + J * 64 + QUP * 16, D = KB * 128 + J * 32;
    float f[HALVES][4], u0[HALVES], u1[HALVES], dx0[HALVES], dx1[HALVES];
    const uint32_t c0 = (sm32(p.row + p.word + W) >> p.nib) & 0x0F0F0F0Fu, c1 = (sm32(p.row + p.word + W + 8 * RS) >> p.nib) & 0x0F0F0F0Fu;
#pragma unroll
    for (int h = 0; h < HALVES; ++h) {
        tensor16(f[h], c0, c1, sm32(p.x + p.x_col + X + h * 4 * kXRow) & p.col_mask);
        if constexpr (TABLE) {
            const float4 e = *reinterpret_cast<const float4*>(p.x + kTable + X + h * 4 * kXRow);
            u0[h] = e.x; u1[h] = e.y; dx0[h] = e.z; dx1[h] = e.w;
        } else {
            const uint4 w = sm128(p.x + X + h * 4 * kXRow);
            dx0[h] = h2f(sm16(p.dx + D + 8 * h)); dx1[h] = h2f(sm16(p.dx + D + 16 + 8 * h));
            u0[h] = __fmul_rn(dx0[h], __fsub_rn(__int_as_float(__dp4a(0x01010101, (int) w.y, __dp4a(0x01010101, (int) w.x, kMagic))), kMagicF));
            u1[h] = __fmul_rn(dx1[h], __fsub_rn(__int_as_float(__dp4a(0x01010101, (int) w.w, __dp4a(0x01010101, (int) w.z, kMagic))), kMagicF));
        }
    }
    const uint32_t perm = ALL_J ? ((J & 1) ? 0x7632u : 0x5410u) : p.perm;
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        const uint4 h = sm128(p.row + K + r * 8 * RS);
        uint32_t s;
        if constexpr (J < 2) s = __byte_perm(h.y, h.z, perm) & 0x3F3F3F3Fu;
        else s = (__byte_perm(h.w, h.w >> 4, perm) & 0x0F0F0F0Fu) | ((__byte_perm(h.y, h.z, perm) >> 2) & 0x30303030u);
        auto part = [&](uint32_t sel) { return __fsub_rn(__uint_as_float(__byte_perm(s, 0x4B000000u, sel)), 8388608.0f); };
        const float sa = part(0x7440u), sb = part(0x7441u), ma = part(0x7442u), mb = part(0x7443u), ka = __fmul_rn(sa, -kMagicF), kb = __fmul_rn(sb, -kMagicF);
        const float dmx = h2f(h.x & 0xffffu), dmy = h2f(h.x >> 16);
#pragma unroll
        for (int i = 0; i < HALVES; ++i) {
            const float sd = __fmaf_rn(dx1[i], __fmaf_rn(f[i][2 * r + 1], sb, kb), __fmul_rn(dx0[i], __fmaf_rn(f[i][2 * r], sa, ka)));
            const float sm = __fmaf_rn(u1[i], mb, __fmul_rn(u0[i], ma));
            v[2 * i + r] = dmx * sd - dmy * sm;          // (left to the compiler as in term_q4k)
        }
    }
}
// (0.0f + every term, as the present kernels have it, could only turn a sum of nothing but negative zeros into a positive one: join() does it once)
template <int NV>
__device__ __forceinline__ void add_all(float (&v)[NV], const float (&t)[NV]) {
#pragma unroll
    for (int n = 0; n < NV; ++n) v[n] = __fadd_rn(v[n], t[n]);
}
template <int HALVES>
struct GuLeafQ4k {                                       // (structs: this compiler crashes on the lambdas of tree() inside a template)
    const Where4& p;
    template <int I>
    __device__ __forceinline__ void operator()(std::integral_constant<int, I>, float (&v)[2 * HALVES]) const {
        constexpr int k = I & 1, j = (I >> 1) * 2;
        float t[2 * HALVES];
        term_q4k_big<gu_stride(12), k, j, 0, false, false, HALVES>(p, v);
        term_q4k_big<gu_stride(12), k + 2, j, 0, false, false, HALVES>(p, t); add_all<2 * HALVES>(v, t);
        term_q4k_big<gu_stride(12), k + 4, j, 0, false, false, HALVES>(p, t); add_all<2 * HALVES>(v, t);
        term_q4k_big<gu_stride(12), k + 6, j, 0, false, false, HALVES>(p, t); add_all<2 * HALVES>(v, t);
    }
};
template <int HALVES>
struct DownLeafQ4k {
    const Where4& p;
    template <int I>
    __device__ __forceinline__ void operator()(std::integral_constant<int, I>, float (&v)[2 * HALVES]) const {
        term_q4k_big<down_stride(12), (I & 1), ((I >> 1) & 1) * 2 + ((I >> 2) & 1), ((I >> 3) & 1) * 2, true, true, HALVES>(p, v);
    }
};
template <int HALVES>
__device__ __forceinline__ void gu_q4k_big(const Where4& p, float (&r)[4]) {
    float st[5][2 * HALVES];
    tree<0, 4, 2 * HALVES>(st, GuLeafQ4k<HALVES>{p});
    r[0] = st[2][0]; r[1] = st[2][1]; r[2] = r[3] = 0.0f;
    if constexpr (HALVES == 2) { r[2] = st[2][2]; r[3] = st[2][3]; }
}
template <int HALVES>
__device__ __forceinline__ void down_q4k_big(const Where4& p, float (&r)[4]) {
    float st[5][2 * HALVES];
    if constexpr (HALVES == 1) {
        tree<0, 16, 2>(st, DownLeafQ4k<1>{p});
        r[0] = st[4][0]; r[1] = st[4][1]; r[2] = r[3] = 0.0f;
    } else {                                             // (a real loop over the last stage: unrolled it needs more than 128 registers)
#pragma unroll 1
        for (int q = 0; q < 2; ++q) {
            Where4 a = p;
            a.word += 8 * q; a.x += 32 * q;
            tree<0, 8, 4>(st, DownLeafQ4k<2>{a});
#pragma unroll
            for (int n = 0; n < 4; ++n) r[n] = q == 0 ? st[3][n] : __fadd_rn(r[n], st[3][n]);
        }
    }
}
// ---- the shared expert, Q8_0: a term is 8 weights; a tensor core step gives two neighbouring terms (quarters 2 h, 2 h + 1 of a block) for 4 tokens
constexpr int kSharedGuStride = 2192, kSharedDownStride = 544;
struct Where8 { const uint8_t *row, *x_col, *dx; uint32_t col_mask; int at, shift; };   // at: byte in a block of 34 of the lane's 4 weights, even ones
template <int RS, bool PLAIN>   // v = v + scale x sum with one rounding, or (PLAIN) scale x sum
__device__ __forceinline__ void term_q8(const Where8& p, int k, float (&v)[4]) {
    const uint8_t *r0 = p.row + k * 34, *r1 = r0 + 8 * RS;
    const uint8_t *w0 = r0 + p.at, *w1 = r1 + p.at;         // (4-byte borders: the lane's weights start there or 2 bytes behind)
    const uint32_t a0 = __funnelshift_r(sm32(w0), sm32(w0 + 4), (uint32_t) p.shift), a1 = __funnelshift_r(sm32(w1), sm32(w1 + 4), (uint32_t) p.shift);
    float f[4];
    tensor16(f, a0, a1, sm32(p.x_col + k * 32) & p.col_mask);
    const float dx = h2f(sm16(p.dx + k * 16)), d0 = __fmul_rn(h2f(sm16(r0)), dx), d1 = __fmul_rn(h2f(sm16(r1)), dx);
    v[0] = __fmaf_rn(d0, __fsub_rn(f[0], kMagicF), PLAIN ? 0.0f : v[0]);
    v[1] = __fmaf_rn(d0, __fsub_rn(f[1], kMagicF), PLAIN ? 0.0f : v[1]);
    v[2] = __fmaf_rn(d1, __fsub_rn(f[2], kMagicF), PLAIN ? 0.0f : v[2]);
    v[3] = __fmaf_rn(d1, __fsub_rn(f[3], kMagicF), PLAIN ? 0.0f : v[3]);
}
__device__ __forceinline__ void gu_q8(const Where8& p, int g, float (&r)[4]) {   // blocks g and g + 4 (mod 8), 8 of each
    float st[5][4];
    tree<0, 2, 4>(st, [&](auto i, float (&v)[4]) {
        constexpr int I = decltype(i)::value;
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            float t[4];
            term_q8<kSharedGuStride, true>(p, g + 4 * I + 8 * w, t);
            term_q8<kSharedGuStride, false>(p, g + 4 * I + 8 * w + 32, t);
#pragma unroll
            for (int k = 0; k < 4; ++k) v[k] = w == 0 ? t[k] : __fadd_rn(v[k], t[k]);
        }
    });
#pragma unroll
    for (int k = 0; k < 4; ++k) r[k] = st[1][k];
}
__device__ __forceinline__ void down_q8(const Where8& even, float (&r)[4]) {
    Where8 odd = even;       // blocks with an odd number: the weights start on a 4-byte border
    odd.at += 2; odd.shift = 0;
    float st[5][4];
    tree<0, 16, 4>(st, [&](auto i, float (&v)[4]) {
        constexpr int I = decltype(i)::value, k = (I & 1) * 8 + ((I >> 1) & 1) * 4 + ((I >> 2) & 1) * 2 + ((I >> 3) & 1);
        term_q8<kSharedDownStride, true>((k & 1) ? odd : even, k, v);
    });
#pragma unroll
    for (int k = 0; k < 4; ++k) r[k] = st[4][k];
}
__device__ __forceinline__ Where8 where8(const uint8_t* row, const uint8_t* x, const uint8_t* dx, int token, int h, int lane, bool odd) {
    const int tig = lane & 3, col = (lane >> 2) & 1;
    Where8 p;
    p.row = row;
    p.x_col = x + (((lane >> 3) & 3) + (token & 4)) * kXRow + 16 * h + 4 * tig;
    p.dx = dx + 2 * token;
    p.col_mask = (tig >> 1) == col ? 0xffffffffu : 0u;
    p.at = (odd ? 2 : 0) + 16 * h + 4 * tig;
    p.shift = odd ? 0 : 16;
    return p;
}

// ---- activations into shared memory: the values in the order in which the weights' words hold theirs, the scales as they are
enum Order : int { kWoven, kPairs, kTerms, kPlain };   // IQ4_XS; Q3_K and Q2_K; Q4_K; Q8_0
template <int ORDER>
__device__ __forceinline__ void put_words(uint8_t* x, int token, int blk, int t, uint32_t a, uint32_t b) {   // words t and t + 4 of a block
    if constexpr (ORDER == kWoven)                                  // values 4 t, 4 t + 16, + 1, + 17 | + 2, + 18, + 3, + 19
        *reinterpret_cast<uint2*>(x + token * kXRow + blk * 32 + t * 8) = make_uint2(__byte_perm(a, b, 0x5140u), __byte_perm(a, b, 0x7362u));
    else if constexpr (ORDER == kPairs)                             // values 4 t .. 4 t + 3 | 4 t + 16 .. 4 t + 19
        *reinterpret_cast<uint2*>(x + token * kXRow + blk * 32 + t * 8) = make_uint2(a, b);
    else if constexpr (ORDER == kTerms)                             // the 16 bytes of term (block of 256, j, q)
        *reinterpret_cast<uint2*>(x + token * kXRow + ((blk >> 1) * 4 + t) * 16 + (blk & 1) * 8) = make_uint2(a, b);
    else {
        *reinterpret_cast<uint32_t*>(x + token * kXRow + blk * 32 + t * 4) = a;
        *reinterpret_cast<uint32_t*>(x + token * kXRow + blk * 32 + t * 4 + 16) = b;
    }
}
// cnt tokens of NBLK blocks; tok != nullptr: token j is row tok[j] of src, else row j
template <int NBLK>
__device__ __forceinline__ void stage(int order, const Q81* src, const uint8_t* tok, int cnt, uint8_t* x, uint8_t* dx, float* sums, int tid, bool table = false) {
    constexpr int SH = NBLK == 64 ? 8 : 6, ROUNDS = NBLK == 64 ? 4 : 1;
    uint32_t a[ROUNDS], b[ROUNDS];
    const int t = tid & 3;
#pragma unroll
    for (int r = 0; r < ROUNDS; ++r) {
        const int i = tid + r * kThreads, j = i >> SH, blk = (i >> 2) & (NBLK - 1);
        a[r] = b[r] = 0u;
        if (j < cnt) {
            const int* q = reinterpret_cast<const int*>(src + (tok != nullptr ? (int) tok[j] : j) * NBLK + blk) + 1 + t;
            a[r] = fresh(q); b[r] = fresh(q + 4);   // (not through L1: a neighbour's hidden vector may share the line)
        }
    }
    const int dj = tid / NBLK, dk = tid & (NBLK - 1);
    uint32_t e[6] = {0u, 0u, 0u, 0u, 0u, 0u};               // of the table: thread = token, block of 256, j, q
    const bool in_table = table && (tid >> 5) < cnt;
    if (in_table) {
        const int* b2 = reinterpret_cast<const int*>(src + (tid >> 5) * NBLK + ((tid >> 4) & 1) * 8 + ((tid >> 2) & 3) * 2);   // two activation blocks of 9 words
        e[0] = fresh(b2); e[1] = fresh(b2 + 1 + t); e[2] = fresh(b2 + 5 + t); e[3] = fresh(b2 + 9); e[4] = fresh(b2 + 10 + t); e[5] = fresh(b2 + 14 + t);
    }
    uint32_t h = 0u;
    if (dj < cnt) h = fresh(reinterpret_cast<const int*>(src + (tok != nullptr ? (int) tok[dj] : dj) * NBLK + dk));
    if (sums != nullptr && dj < cnt) {                      // Q2_K: the sums of the 16 values of each half
        const int* q = reinterpret_cast<const int*>(src + (tok != nullptr ? (int) tok[dj] : dj) * NBLK + dk) + 1;
        int s0 = 0, s1 = 0;
#pragma unroll
        for (int k = 0; k < 4; ++k) { s0 = __dp4a(0x01010101, (int) fresh(q + k), s0); s1 = __dp4a(0x01010101, (int) fresh(q + 4 + k), s1); }
        reinterpret_cast<float2*>(sums)[dk * 8 + dj] = make_float2((float) s0, (float) s1);
    }
#pragma unroll
    for (int r = 0; r < ROUNDS; ++r) {
        const int i = tid + r * kThreads, j = i >> SH, blk = (i >> 2) & (NBLK - 1);
        if (j < cnt) {
            if (order == kWoven) put_words<kWoven>(x, j, blk, t, a[r], b[r]);
            else if (order == kPairs) put_words<kPairs>(x, j, blk, t, a[r], b[r]);
            else if (order == kTerms) put_words<kTerms>(x, j, blk, t, a[r], b[r]);
            else put_words<kPlain>(x, j, blk, t, a[r], b[r]);
        }
    }
    if (dj < cnt) *reinterpret_cast<uint16_t*>(dx + dk * 16 + dj * 2) = (uint16_t) h;
    if (in_table) {
        const float d0 = h2f(e[0] & 0xffffu), d1 = h2f(e[3] & 0xffffu);
        const float s0 = (float) __dp4a(0x01010101, (int) e[2], __dp4a(0x01010101, (int) e[1], 0)), s1 = (float) __dp4a(0x01010101, (int) e[5], __dp4a(0x01010101, (int) e[4], 0));
        *reinterpret_cast<float4*>(x + (tid >> 5) * kXRow + kTable + (tid & 31) * 16) = make_float4(__fmul_rn(d0, s0), __fmul_rn(d1, s1), d0, d1);
    }
}

// ---- the queue
__device__ __forceinline__ const uint8_t* expert_at(const Plan* P, int g) {
    if (P->start[g] & 0x8000u) return nullptr;
    const int d = (int) (P->lo[g] - (uint32_t) (P->ref >> 4));
    return reinterpret_cast<const uint8_t*>(P->ref + (long long) d * 16);
}
template <bool BIG>
__device__ __forceinline__ void item_of(const Args& A, const Plan* P, Item* it, unsigned ticket) {   // one thread
    const int batches = (A.n_tok + 7) >> 3, ng = P->ng, n_gu = 16 * batches + 1 + 16 * ng, n_down = 16 * batches + 8 * ng;
    int t = (int) ticket;
    if constexpr (BIG) {
        // The down rows of the heavy groups take longest and used to come last but one: now they (and the shared expert's) are drawn in the middle of the
        // other groups' gate/up pieces.  Still no deadlock: every down piece comes after the 16 pieces it needs, so whoever waits, waits for smaller tickets.
        if (A.phase == 3) {
            const int half = (ng + P->heavy + 1) >> 1, a = 16 * batches + 1 + 16 * half, b = 16 * batches + 8 * P->heavy;
            if (t >= a && t < a + b) t += n_gu - a;
            else if (t >= a + b && t < n_gu + b) t -= b;
        }
    }
    it->pages = 2; it->chunks = 0; it->m20 = 0; it->n = 0; it->src[0] = nullptr; it->src[1] = nullptr;
    if (A.phase & 1) {
        if (t < 16 * batches) {
            const int h = t & 15, e0 = (t >> 4) * 8;
            it->kind = kSharedGu; it->e0 = e0; it->n = min(8, A.n_tok - e0); it->at = h; it->flag = t >> 4;
            it->pages = 4; it->chunks = 2176; it->m20 = row_gap_m20(136);
            it->src[0] = A.sh_gate + (size_t) h * 69632; it->src[1] = it->src[0] + 34816;
            it->src[2] = A.sh_up + (size_t) h * 69632; it->src[3] = it->src[2] + 34816;
            return;
        }
        if (t == 16 * batches) { it->kind = A.gate_row != nullptr ? kGateValue : kNothing; return; }
        if (t < n_gu) {
            const int u = t - 16 * batches - 1, g = u >> 4;
            const int e0 = P->start[g] & 0x7fff, n = (P->start[g + 1] & 0x7fff) - e0;
            const uint8_t* w = expert_at(P, g);
            it->kind = kGu; it->e0 = e0; it->n = n; it->at = u & 15; it->flag = 4 + g;
            if (n <= 0) { it->kind = kNothing; return; }
            if (w != nullptr) {
                it->chunks = 2 * A.gu_row;                  // 32 rows
                it->m20 = A.gu_type == 23 ? row_gap_m20(68) : A.gu_type == 12 ? row_gap_m20(72) : A.gu_type == 10 ? row_gap_m20(42) : 0;
                it->src[0] = w + (size_t) (u & 15) * 32 * A.gu_row; it->src[1] = it->src[0] + A.up_off;
            }
            return;
        }
        t -= n_gu;
    }
    if (A.phase & 2) {
        if (t < 16 * batches) {
            const int e0 = (t >> 4) * 8;
            it->kind = kSharedDown; it->e0 = e0; it->n = min(8, A.n_tok - e0); it->at = (t & 15) * 128; it->flag = t >> 4;
            it->chunks = 2176;                              // 64 rows
            it->src[0] = A.sh_down + (size_t) (t & 15) * 69632; it->src[1] = it->src[0] + 34816;
            return;
        }
        if (t < n_down) {
            const int u = t - 16 * batches, g = u >> 3;
            const int e0 = P->start[g] & 0x7fff, n = (P->start[g + 1] & 0x7fff) - e0;
            const uint8_t* w = expert_at(P, g);
            it->kind = kDown; it->e0 = e0; it->n = n; it->at = (u & 7) * 256; it->flag = 4 + g;
            if (n <= 0) { it->kind = kNothing; return; }
            if (w != nullptr) {
                it->chunks = 8 * A.d_row;                   // 128 rows
                it->src[0] = w + A.down_off + (size_t) (u & 7) * 256 * A.d_row; it->src[1] = it->src[0] + (size_t) 128 * A.d_row;
            }
            return;
        }
        t -= n_down;
    }
    it->kind = kEnd;
    if (t == (int) gridDim.x - 1) {   // every block has drawn its end: ready for the next launch
        Ctl* c = &g_wide_ctl[A.slot];
        if (A.phase == 2) c->ticket2 = 0u;
        else { c->ticket = 0u; c->epoch = c->epoch + 1u; }
    }
}
__device__ __forceinline__ unsigned draw(const Args& A) {
    Ctl* c = &g_wide_ctl[A.slot];
    return atomicAdd(A.phase == 2 ? &c->ticket2 : &c->ticket, 1u);
}
// page p of an item into shared memory; every thread calls it, and it is one group for cp.async.wait_group even when there is nothing to load
__device__ __forceinline__ void order_page(const Item* it, int p, uint8_t* to, int tid) {
    const int n = it->chunks, m20 = it->m20;
    const uint8_t* from = it->src[p];
    const uint32_t at = (uint32_t) __cvta_generic_to_shared(to);
    for (int i = tid; i < n; i += kThreads)
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(at + 16u * (uint32_t) (i + ((i * m20) >> 20))), "l"(from + (size_t) i * 16) : "memory");
    asm volatile("cp.async.commit_group;" ::: "memory");
}

// ---- one page: the lane's subtree.  Gate and up: 2 sets of 8 warps; down: 8 pairs of warps.  Everything is found again from tid and the item, so that
// only the sums themselves stay in registers from one stage to the next.
__device__ __forceinline__ void keep_only(int& v) { asm volatile("" : "+r"(v)); }   // the compiler forgets where v came from and what was made of it
__device__ __forceinline__ uint8_t* x_room(const Args& A, uint8_t* raw) { return raw + 2 * A.page; }
__device__ __forceinline__ uint8_t* dx_room(const Args& A, uint8_t* raw) { return x_room(A, raw) + kXBytes; }
__device__ __forceinline__ float4* part_room(const Args& A, uint8_t* raw) { return reinterpret_cast<float4*>(dx_room(A, raw) + kDxBytes); }   // sums from warp to warp
__device__ __forceinline__ float* half_room(const Args& A, uint8_t* raw) { return reinterpret_cast<float*>(dx_room(A, raw) + kDxBytes + kPartBytes); }   // gate, then up: 32 a token
__device__ __forceinline__ Plan* plan_room(const Args& A, uint8_t* raw) { return reinterpret_cast<Plan*>(dx_room(A, raw) + kDxBytes + kPartBytes + 2 * kHalfBytes); }
__device__ __forceinline__ float* sums_room(const Args& A, uint8_t* raw) { return reinterpret_cast<float*>(plan_room(A, raw) + 1); }
__device__ __forceinline__ bool is_gu(int kind) { return kind == kGu || kind == kSharedGu; }
__device__ __forceinline__ bool is_shared(int kind) { return kind == kSharedGu || kind == kSharedDown; }
__device__ __forceinline__ int type_of(const Args& A, int kind) { return is_shared(kind) ? 8 : kind == kGu ? A.gu_type : A.d_type; }

__device__ __forceinline__ void subtree_q8(const Args& A, uint8_t* raw, bool gu, int p, int tid, float (&r)[4]) {
    const int lane = tid & 31, warp = tid >> 5, tig = lane & 3, row8 = lane >> 2, w8 = warp & 7;
    const uint8_t* const page = raw + (p & 1) * A.page;
    if (gu) {
        const int g = ((w8 >> 2) & 1) * 2 + ((w8 >> 1) & 1);
        gu_q8(where8(page + row8 * kSharedGuStride, x_room(A, raw), dx_room(A, raw), tig + 4 * (warp >> 3), warp & 1, lane, (g & 1) != 0), g, r);
    } else down_q8(where8(page + ((warp >> 2) * 16 + row8) * kSharedDownStride, x_room(A, raw), dx_room(A, raw), tig + 4 * ((warp >> 1) & 1), warp & 1, lane, false), r);
}
template <bool GU>
__device__ __forceinline__ Where4 where4(const Args& A, uint8_t* raw, int p, int tid) {
    const int lane = tid & 31, warp = tid >> 5, tig = lane & 3, row8 = lane >> 2;
    const int q = GU ? warp & 3 : warp & 1, j = GU ? (warp >> 2) & 1 : 0;
    Where4 a;
    a.row = raw + (p & 1) * A.page + (GU ? ((warp >> 3) * 16 + row8) * gu_stride(12) : ((warp >> 1) * 16 + row8) * down_stride(12));
    a.word = 16 + 32 * j + 4 * q + 16 * (tig & 1);
    a.x = x_room(A, raw) + tig * kXRow + (j * 4 + q) * 16;
    a.x_col = ((row8 >> 1) - tig) * kXRow + (row8 & 1) * 8 + (tig & 1) * 4;
    a.dx = dx_room(A, raw) + j * 32 + tig * 2;
    a.perm = j ? 0x7632u : 0x5410u;
    a.col_mask = (tig >> 1) == (row8 & 1) ? 0xffffffffu : 0u;
    a.nib = (tig >> 1) * 4;
    return a;
}
template <bool GU>
__device__ __forceinline__ void subtree_q4k(const Args& A, uint8_t* raw, int p, int tid, float (&r)[4]) {
    const Where4 a = where4<GU>(A, raw, p, tid);
    float y[2];
    if constexpr (GU) gu_q4k(a, y); else down_q4k(a, y);
    r[0] = y[0]; r[1] = y[1]; r[2] = r[3] = 0.0f;
}
template <int TYPE, bool GU>
__device__ __forceinline__ void subtree_32(const Args& A, uint8_t* raw, int p, int tid, float (&r)[4]) {
    const int lane = tid & 31, warp = tid >> 5, tig = lane & 3, row8 = lane >> 2;
    Where a;
    a.b = GU ? warp & 7 : warp & 1;
    a.lane = lane;
    a.x = x_room(A, raw) + row8 * kXRow + a.b * 32 + tig * 8;
    a.dx = dx_room(A, raw) + a.b * 16 + tig * 4;
    a.sums = TYPE == 10 ? reinterpret_cast<const uint8_t*>(sums_room(A, raw)) + a.b * 64 + tig * 16 : nullptr;
    a.row = raw + (p & 1) * A.page + (GU ? ((warp >> 3) * 16 + row8) * gu_stride(TYPE) : ((warp >> 1) * 16 + row8) * down_stride(TYPE));
    if constexpr (GU) gu_32<TYPE>(a, r); else down_32<TYPE>(a, r);
}
template <bool BIG> __device__ __forceinline__ int width_of(int type) { return type == 12 && !BIG ? 4 : 8; }   // tokens at once
template <bool BIG>
__device__ __forceinline__ void subtree(const Args& A, uint8_t* raw, int kind, int p, int cnt, int tid, float (&r)[4]) {
    const int type = type_of(A, kind);
    if constexpr (BIG) {
        if (type == 12) {
            keep_only(tid);
            if (kind == kGu) {
                if (cnt > 4) gu_q4k_big<2>(where4<true>(A, raw, p, tid), r); else gu_q4k_big<1>(where4<true>(A, raw, p, tid), r);
            } else {
                if (cnt > 4) down_q4k_big<2>(where4<false>(A, raw, p, tid), r); else down_q4k_big<1>(where4<false>(A, raw, p, tid), r);
            }
            return;
        }
    }
    // (keep_only: or the compiler works out the places for all branches in front of them)
    if (kind == kSharedGu) { keep_only(tid); subtree_q8(A, raw, true, p, tid, r); }
    else if (kind == kSharedDown) { keep_only(tid); subtree_q8(A, raw, false, p, tid, r); }
    else if (kind == kDown) {
        if (!BIG && type == 12) { keep_only(tid); subtree_q4k<false>(A, raw, p, tid, r); }
        else { keep_only(tid); subtree_32<23, false>(A, raw, p, tid, r); }
    }
    else if (type == 23) { keep_only(tid); subtree_32<23, true>(A, raw, p, tid, r); }
    else if (!BIG && type == 12) { keep_only(tid); subtree_q4k<true>(A, raw, p, tid, r); }
    else if (type == 11) { keep_only(tid); subtree_32<11, true>(A, raw, p, tid, r); }
    else { keep_only(tid); subtree_32<10, true>(A, raw, p, tid, r); }
}
__device__ __forceinline__ void add4(float (&r)[4], const float4* from) {
    const float4 o = *from;
    r[0] = __fadd_rn(r[0], o.x); r[1] = __fadd_rn(r[1], o.y); r[2] = __fadd_rn(r[2], o.z); r[3] = __fadd_rn(r[3], o.w);
}
__device__ __forceinline__ void put4(float4* to, const float (&r)[4]) { *to = make_float4(r[0], r[1], r[2], r[3]); }
// the warps' subtrees meet; the results go to the room for the hidden values or straight to the output
template <bool BIG>
__device__ __forceinline__ void join(const Args& A, uint8_t* raw, const Item* it, const Item* next, int c, int p, int tid, float (&r)[4]) {
    const int kind = it->kind, lane = tid & 31, warp = tid >> 5, tig = lane & 3, row8 = lane >> 2, w8 = warp & 7;
    const bool gu = is_gu(kind);
    const int type = type_of(A, kind);
    float4* const place = part_room(A, raw) + (gu ? ((warp >> 3) * 4 + (w8 & 3)) * 32 : (warp >> 1) * 32) + lane;
    if (gu ? (w8 & 4) != 0 : (warp & 1) != 0) put4(place, r);
    __syncthreads();                                        // nobody reads the page or the activations any more
    if (c + width_of<BIG>(type) >= it->n) {                // the page's last use: the next one but one may come
        if (p + 2 < it->pages) order_page(it, p + 2, raw + (p & 1) * A.page, tid);
        else order_page(next, p + 2 - it->pages, raw + (p & 1) * A.page, tid);
    }
    if (gu) {
        if (w8 < 4) {
            add4(r, place);
            if (w8 & 2) put4(place, r);
        }
        __syncthreads();
        if (w8 < 2) {
            add4(r, place + 64);
            if (w8 == 1) put4(place, r);
        }
        __syncthreads();
        if (w8 == 0) {
            add4(r, place + 32);
            const int set = warp >> 3;
            float* const to = half_room(A, raw) + (p >= it->pages / 2 ? 256 : 0) + row8;   // [token][hidden value]
            if (type == 8) {
                const int i = (tig + 4 * set) * 32 + (p & 1) * 16;
                to[i] = __fadd_rn(r[0], r[1]);
                to[i + 8] = __fadd_rn(r[2], r[3]);
            } else if (type == 12) {
                const int i = tig * 32 + set * 16;
                if constexpr (BIG) {
                    to[i] = __fadd_rn(r[0], 0.0f);
                    to[i + 8] = __fadd_rn(r[1], 0.0f);
                    to[i + 128] = __fadd_rn(r[2], 0.0f);    // tokens + 4
                    to[i + 136] = __fadd_rn(r[3], 0.0f);
                } else {
                    to[i] = r[0];
                    to[i + 8] = r[1];
                }
            } else {
                const int i = 2 * tig * 32 + set * 16;
                to[i] = r[0];
                to[i + 32] = r[1];
                to[i + 8] = r[2];
                to[i + 40] = r[3];
            }
        }
    } else if ((warp & 1) == 0) {
        add4(r, place);
        const int cnt = it->n - c, e = it->e0 + c;
        if (type == 8) {
            const int j = tig + 4 * ((warp >> 1) & 1);
            float* const to = A.sh_out + (size_t) (e + j) * 2048 + it->at + p * 64 + (warp >> 2) * 16 + row8;
            if (j < cnt) { to[0] = __fadd_rn(r[0], r[1]); to[8] = __fadd_rn(r[2], r[3]); }
        } else {
            const uint8_t* const dst = plan_room(A, raw)->dst + e;
            const int j = type == 12 ? tig : 2 * tig, row = it->at + p * 128 + (warp >> 1) * 16 + row8;
            if constexpr (BIG) {
                if (type == 12) {
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        if (tig + 4 * h < cnt) {
                            float* const to = A.out + (size_t) dst[tig + 4 * h] * 2048 + row;
                            to[0] = __fadd_rn(r[2 * h], 0.0f); to[8] = __fadd_rn(r[2 * h + 1], 0.0f);
                        }
                    }
                    return;
                }
            }
            if (j < cnt) {
                float* const to = A.out + (size_t) dst[j] * 2048 + row;
                to[0] = r[0]; to[8] = type == 12 ? r[1] : r[2];
            }
            if (type != 12 && j + 1 < cnt) {
                float* const to = A.out + (size_t) dst[j + 1] * 2048 + row;
                to[0] = r[1]; to[8] = r[3];
            }
        }
    }
}
// SwiGLU and the hidden vector's blocks, one warp a token
__device__ __forceinline__ void hidden_blocks(const Args& A, uint8_t* raw, const Item* it, int c, int tid) {
    const int lane = tid & 31, warp = tid >> 5;
    if (warp >= min(it->n - c, 8)) return;
    const bool shared = it->kind == kSharedGu;
    const float* const h = half_room(A, raw) + warp * 32 + lane;
    const float gg = h[0], uu = h[256];
    const float den = __fadd_rn(1.0f, __expf(-gg));
    const float xi = __fmul_rn(shared ? __fdividef(gg, den) : __fdiv_rn(gg, den), uu);
    float amax = fabsf(xi), sum = xi;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        sum = __fadd_rn(sum, __shfl_xor_sync(0xffffffffu, sum, o));
    }
    auto finite = [](float v) { return fabsf(v) > 65504.0f ? copysignf(65504.0f, v) : v; };
    auto over = [&](float a, float b) {                     // the shared expert's kernels divide with div.full
        if (!shared) return __fdiv_rn(a, b);
        float q;
        asm("div.full.f32 %0, %1, %2;" : "=f"(q) : "f"(a), "f"(b));
        return q;
    };
    const float d = finite(over(amax, 127.0f));
    float q = 0.0f;
    if (amax != 0.0f) { q = roundf(over(xi, d)); q = q > 127.0f ? 127.0f : q < -127.0f ? -127.0f : q; }
    Q81* const y = (shared ? A.sh_hq : A.hq) + (size_t) (it->e0 + c + warp) * 16 + it->at;
    y->qs[lane] = (int8_t) (__float_as_int(__fadd_rn(q, kMagicF)) - kMagic);
    if (lane == 0) y->ds = make_half2(__float2half(finite(d)), __float2half(finite(sum)));
}
// the shared expert's gate: 2048 weights times each token, added as bf16_f32_mmvf_multi_kernel does it, 256 threads with 4 pairs each
__device__ __forceinline__ void gate_values(const Args& A, uint8_t* raw, int tid) {
    const int t = tid & 255;
    const uint32_t* w2 = reinterpret_cast<const uint32_t*>(A.gate_row);
    float* const sum8 = reinterpret_cast<float*>(part_room(A, raw));
    uint32_t w[4];
#pragma unroll
    for (int q = 0; q < 4; ++q) w[q] = __ldg(w2 + t + q * 256);
    for (int j = tid >> 8; j < A.n_tok; j += 2) {
        float2 x[4];
#pragma unroll
        for (int q = 0; q < 4; ++q) x[q] = reinterpret_cast<const float2*>(A.gate_x + (size_t) j * 2048)[t + q * 256];
        float s = 0.0f;
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            s = __fmaf_rn(__uint_as_float(w[q] << 16), x[q].x, s);
            s = __fmaf_rn(__uint_as_float(w[q] & 0xffff0000u), x[q].y, s);
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) s = __fadd_rn(s, __shfl_xor_sync(0xffffffffu, s, o));
        if ((tid & 31) == 0) sum8[j * 8 + (t >> 5)] = s;
    }
    __syncthreads();
    if (tid < A.n_tok) {
        const float* s = sum8 + tid * 8;
        float v[8];
#pragma unroll
        for (int k = 0; k < 8; ++k) v[k] = __fadd_rn(s[k], 0.0f);   // (the two stages with empty partners)
        A.gate_value[tid] = __fadd_rn(__fadd_rn(__fadd_rn(v[0], v[4]), __fadd_rn(v[2], v[6])), __fadd_rn(__fadd_rn(v[1], v[5]), __fadd_rn(v[3], v[7])));
    }
}

#endif  // sm_90

// BIG: for cards with many units, up to 128 registers a thread; else at most 64
template <bool BIG>
__global__ void __launch_bounds__(kThreads, BIG ? 1 : 2) expert_wide_kernel(const Args A) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    extern __shared__ __align__(16) uint8_t raw[];
    int tid = threadIdx.x;
    // Phase 2 (two launches): the kernel before is this one with phase 1, which waits and fences before it lets anybody start.  So the plan is complete, and
    // the first down rows can be on their way before the wait.
    if (A.phase != 2) {
        pdl_wait();
        if (A.early) { __threadfence(); pdl_trigger(); }
    }
    if constexpr (BIG) {   // all of the plan and the first ticket at once, instead of one after the other
        Plan* const P = plan_room(A, raw);
        const int cap = 8 * A.n_tok;                        // (the plan has room for so many groups)
        unsigned ticket = 0u;
        if (tid == 0) { P->epoch = fresh(&g_wide_ctl[A.slot].epoch) + 1u; ticket = draw(A); }
        const int all = *A.n_groups;
        const unsigned long long w = tid < cap ? A.grp_ptr[tid] : 0ull;
        const int from = tid <= cap ? A.grp_start[tid] : 0, to = tid < 32 && tid < cap ? A.grp_start[tid + 1] : 0;
        const int token = tid < cap ? A.ent_tok[tid] : 0, row = tid < cap ? A.ent_dst[tid] : 0;
        const int ng = max(0, min(all, cap));
        if (tid <= cap) P->start[tid] = (uint16_t) (from | (w == 0ull ? 0x8000 : 0));
        if (tid < cap) { P->lo[tid] = (uint32_t) (w >> 4); P->tok[tid] = (uint8_t) token; P->dst[tid] = (uint8_t) row; }
        if (tid < ng && w != 0ull) P->ref = w;              // (any of them)
        if (tid < 32) {
            const unsigned more = __ballot_sync(0xffffffffu, tid < ng && to - from > 8);
            if (tid == 0) { P->ng = ng; P->heavy = __ffs((int) ~more) - 1; }   // (at most 28)
        }
        __syncthreads();
        if (tid == 0) item_of<BIG>(A, P, &P->item[0], ticket);
        __syncthreads();
        order_page(&P->item[0], 0, raw, tid);
        order_page(&P->item[0], 1, raw + A.page, tid);
    } else {
        Plan* const P = plan_room(A, raw);
        const int ng = max(0, min(*A.n_groups, kMaxGroups));
        if (tid == 0) { P->ng = ng; P->epoch = fresh(&g_wide_ctl[A.slot].epoch) + 1u; P->ref = 0ull; }
        __syncthreads();
        if (tid <= ng && tid <= kMaxGroups) {
            const unsigned long long w = tid < ng ? A.grp_ptr[tid] : 1ull;
            P->start[tid] = (uint16_t) (A.grp_start[tid] | (w == 0ull ? 0x8000 : 0));
            if (tid < ng) {
                P->lo[tid] = (uint32_t) (w >> 4);
                if (w != 0ull) P->ref = w;                  // (any of them)
            }
        }
        if (tid < 8 * A.n_tok) { P->tok[tid] = (uint8_t) A.ent_tok[tid]; P->dst[tid] = (uint8_t) A.ent_dst[tid]; }
        __syncthreads();
        if (tid == 0) item_of<BIG>(A, P, &P->item[0], draw(A));
        __syncthreads();
        order_page(&P->item[0], 0, raw, tid);
        order_page(&P->item[0], 1, raw + A.page, tid);
    }
    if (A.phase == 2) {
        pdl_wait();
        if (A.early) { __threadfence(); pdl_trigger(); }
    }

    int cur = 0;
    for (;; cur ^= 1) {
        unsigned ticket = 0u;
        {
            Plan* const P = plan_room(A, raw);
            const Item* const it = &P->item[cur];
            Item* const next = &P->item[cur ^ 1];
            const int kind = it->kind;
            if (kind == kEnd) break;
            if (tid == 0) ticket = draw(A);                 // (its answer is used further down)
            if (kind <= kGateValue || it->src[0] == nullptr) {   // nothing to load
                if (kind == kGateValue) gate_values(A, raw, tid);
                else if (kind == kDown) {
                    if (tid == 0 && it->at == 0 && A.missing != nullptr) atomicAdd(A.missing, 1u);
                    for (int i = tid; i < it->n * 256; i += kThreads) A.out[(size_t) P->dst[it->e0 + (i >> 8)] * 2048 + it->at + (i & 255)] = 0.0f;
                } else if (kind == kGu && tid == 0) g_wide_ctl[A.slot].flag[it->flag][it->at] = P->epoch;
                if (tid == 0) item_of<BIG>(A, P, next, ticket);
                __syncthreads();
                order_page(next, 0, raw, tid);
                order_page(next, 1, raw + A.page, tid);
                __syncthreads();
                continue;
            }
            if (!is_gu(kind) && A.phase != 2) {             // the hidden vector: 16 pieces
                if (tid < 16) {
                    const unsigned want = P->epoch;
                    while (fresh(&g_wide_ctl[A.slot].flag[it->flag][tid]) != want) __nanosleep(40);
                }
                __threadfence();
                __syncthreads();
            }
        }
        for (int c = 0, p = 0;;) {                          // c: first entry at work, p: page
            {
                Plan* const P = plan_room(A, raw);
                const Item* const it = &P->item[cur];
                const int kind = it->kind, type = type_of(A, kind), width = width_of<BIG>(type), n = it->n;
                if (p == 0) {
                    const int cnt = min(width, n - c), e = it->e0 + c;
                    const bool shared = is_shared(kind);
                    const int order = shared ? kPlain : type == 12 ? kTerms : type == 23 ? kWoven : kPairs;
                    if (is_gu(kind)) stage<64>(order, shared ? A.x + (size_t) e * 64 : A.x, shared ? nullptr : P->tok + e, cnt, x_room(A, raw), dx_room(A, raw),
                                               type == 10 ? sums_room(A, raw) : nullptr, tid);
                    else stage<16>(order, (shared ? A.sh_hq : A.hq) + (size_t) e * 16, nullptr, cnt, x_room(A, raw), dx_room(A, raw), nullptr, tid, BIG && type == 12);
                    if (c == 0 && tid == 0) item_of<BIG>(A, P, &P->item[cur ^ 1], ticket);
                }
                if (c == 0) {                               // one order is behind this page's, unless the pages are needed again
                    if (p == 0 || width >= n) asm volatile("cp.async.wait_group 1;" ::: "memory");
                    else asm volatile("cp.async.wait_group 0;" ::: "memory");
                }
                __syncthreads();
            }
            float r[4];
            subtree<BIG>(A, raw, plan_room(A, raw)->item[cur].kind, p, BIG ? plan_room(A, raw)->item[cur].n - c : 0, tid, r);
            keep_only(cur); keep_only(c); keep_only(p); keep_only(tid);
            {
                Plan* const P = plan_room(A, raw);
                const Item* const it = &P->item[cur];
                join<BIG>(A, raw, it, &P->item[cur ^ 1], c, p, tid, r);
                if (++p == it->pages) {
                    if (is_gu(it->kind)) {
                        __syncthreads();
                        hidden_blocks(A, raw, it, c, tid);
                    }
                    p = 0;
                    c += width_of<BIG>(type_of(A, it->kind));
                    if (c >= it->n) break;
                }
            }
        }
        {
            const Plan* const P = plan_room(A, raw);
            const Item* const it = &P->item[cur];
            const bool gu = is_gu(it->kind);
            unsigned* const flag = &g_wide_ctl[A.slot].flag[it->flag][gu ? it->at : 0];
            const unsigned epoch = P->epoch;
            if (gu) __threadfence();
            __syncthreads();                                // (from here on the item's place may be written again)
            if (gu && tid == 0) *flag = epoch;
        }
    }
    __threadfence();
    if (!A.early) pdl_trigger();
#endif
}

// ---- host
int env_int(const char* k, int d) { const char* v = std::getenv(k); return v != nullptr && v[0] != '\0' ? std::atoi(v) : d; }
int g_force = -1;

size_t smem_bytes(int gu_type, int d_type, int* page) {
    const int p = std::max({page_bytes_gu(gu_type), page_bytes_down(d_type), 16 * 2192});
    if (page != nullptr) *page = p;
    return (size_t) 2 * p + kXBytes + kDxBytes + kPartBytes + 2 * kHalfBytes + sizeof(Plan) + (gu_type == 10 ? kSumBytes : 0);
}
struct Relaxed {   // attribute calls while this thread captures a graph
    cudaStreamCaptureMode mode = cudaStreamCaptureModeRelaxed;
    bool ok = cudaThreadExchangeStreamCaptureMode(&mode) == cudaSuccess;
    ~Relaxed() { if (ok) (void) cudaThreadExchangeStreamCaptureMode(&mode); }
};
// of this card: blocks (one a shader unit; 0 = the card or the build cannot run the kernel) and the shared memory a block may have
struct Card { int blocks = 0; size_t room = 0; bool big = false; };
Card card_here() {
    static std::mutex mu;
    static std::map<int, Card> known;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) { (void) cudaGetLastError(); return {}; }
    std::lock_guard<std::mutex> lk(mu);
    const auto f = known.find(dev);
    if (f != known.end()) return f->second;
    Relaxed relaxed;
    int units = 0, room = 0;
    cudaFuncAttributes fa{};
    const size_t least = smem_bytes(23, 23, nullptr), most = std::max({smem_bytes(12, 12, nullptr), smem_bytes(23, 12, nullptr), smem_bytes(10, 23, nullptr)});
    Card c;
    const int big = env_int("STRATA_EXPERT_WIDE_BIG", -1);   // tests: 0 / 1 instead of the choice by the number of units
    const bool units_known = cudaDeviceGetAttribute(&units, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess;
    c.big = big >= 0 ? big != 0 : units >= 100;
    const auto kernel = c.big ? expert_wide_kernel<true> : expert_wide_kernel<false>;
    const bool ok = units_known &&
                    cudaDeviceGetAttribute(&room, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) == cudaSuccess &&
                    cudaFuncGetAttributes(&fa, kernel) == cudaSuccess && fa.binaryVersion >= 90 && fa.ptxVersion >= 90 &&
                    least + (size_t) fa.sharedSizeBytes <= (size_t) room &&
                    cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                         (int) (c.room = std::min(most, (size_t) room - (size_t) fa.sharedSizeBytes))) == cudaSuccess;
    (void) cudaGetLastError();
    const int blocks = env_int("STRATA_EXPERT_WIDE_BLOCKS", 0);
    c.blocks = ok ? (blocks > 0 ? blocks : units) : 0;
    if (ok) std::fprintf(stderr, "strata: STRATA_EXPERT_WIDE: %d blocks with up to %zu bytes of shared memory (the largest pair of formats needs %zu), version for %s cards\n", c.blocks, c.room, most,
                         c.big ? "big" : "small");
    else std::fprintf(stderr, "strata: STRATA_EXPERT_WIDE is off: this card or this build cannot run it (%d bytes of shared memory a block, %zu needed)\n", room, least);
    known[dev] = c;
    return c;
}

// one control record per verifier: launches with the same scratch never overlap
int slot_of(int dev, const void* scratch) {
    static std::mutex mu;
    static std::map<std::pair<int, const void*>, int> slots;
    static std::map<int, int> used;
    std::lock_guard<std::mutex> lk(mu);
    const auto f = slots.find({dev, scratch});
    if (f != slots.end()) return f->second;
    if (used[dev] >= kSlots) return -1;
    return slots[{dev, scratch}] = used[dev]++;
}

}  // namespace

int expert_wide_mode() {
    static const int env = env_int("STRATA_EXPERT_WIDE", 0);
    const int m = g_force >= 0 ? g_force : env;
    return m == 1 || m == 2 ? m : 0;
}
void expert_wide_force(int mode) { g_force = mode; }

bool expert_wide_takes(int gu_type, int d_type, int64_t n_embd, int64_t n_ff, int n_tok) {
    static const int least = env_int("STRATA_EXPERT_WIDE_MIN", 9);
    if (expert_wide_mode() == 0 || n_tok < std::max(1, least) || n_tok > kMaxTok || n_embd != 2048 || n_ff != 512) return false;
    if (gu_type != 23 && gu_type != 12 && gu_type != 11 && gu_type != 10) return false;
    if (d_type != 23 && (d_type != 12 || gu_type == 10)) return false;   // (Q2_K with Q4_K: no such layer, and it would need 2 KB more than a block may have)
    const Card c = card_here();
    return c.blocks > 0 && smem_bytes(gu_type, d_type, nullptr) <= c.room;
}

bool expert_wide_reserve(const void* scratch) {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) { (void) cudaGetLastError(); return false; }
    return slot_of(dev, scratch) >= 0;
}

bool expert_wide_launch(const NativeExpertLayout& L, const unsigned long long* grp_ptr, const int32_t* grp_start, const int32_t* n_groups,
                        const int32_t* ent_dst, const int32_t* ent_tok, int n_tok, const void* x_q8_1, void* scratch, float* parts,
                        const ExpertWideShared& sh, void* stream) {
    if (!expert_wide_takes(L.gu_type, L.d_type, L.n_embd, L.n_ff, n_tok) || L.had_block != 0 || L.tail_off != 0 || L.gu_nib) return false;
    if (L.up_off % 16 != 0 || L.down_off % 16 != 0 || L.gu_row % 16 != 0) return false;
    if (sh.gate == nullptr || sh.up == nullptr || sh.down == nullptr || sh.hq == nullptr || sh.out == nullptr) return false;
    if (((reinterpret_cast<uintptr_t>(sh.gate) | reinterpret_cast<uintptr_t>(sh.up) | reinterpret_cast<uintptr_t>(sh.down)) & 15u) != 0) return false;
    if (sh.gate_row != nullptr && (sh.x == nullptr || sh.gate_value == nullptr || (reinterpret_cast<uintptr_t>(sh.x) & 7u) != 0 ||
                                   (reinterpret_cast<uintptr_t>(sh.gate_row) & 3u) != 0)) return false;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) { (void) cudaGetLastError(); return false; }
    const int slot = slot_of(dev, scratch);
    if (slot < 0) return false;
    Args a{};
    a.grp_ptr = grp_ptr; a.grp_start = grp_start; a.n_groups = n_groups; a.ent_dst = ent_dst; a.ent_tok = ent_tok;
    a.x = static_cast<const Q81*>(x_q8_1);
    const size_t area = ((size_t) n_tok * 8 * 512 * sizeof(float) + 255) & ~(size_t) 255;
    a.hq = reinterpret_cast<Q81*>(static_cast<uint8_t*>(scratch) + 3 * area);   // where native_expert_grouped has them
    a.out = parts;
    a.sh_gate = static_cast<const uint8_t*>(sh.gate); a.sh_up = static_cast<const uint8_t*>(sh.up); a.sh_down = static_cast<const uint8_t*>(sh.down);
    a.sh_hq = static_cast<Q81*>(sh.hq); a.sh_out = sh.out;
    a.gate_row = sh.gate_row; a.gate_x = sh.x; a.gate_value = sh.gate_value;
    a.up_off = (long long) L.up_off; a.down_off = (long long) L.down_off;
    a.gu_type = L.gu_type; a.d_type = L.d_type; a.gu_row = (int) L.gu_row; a.d_row = (int) L.d_row;
    a.n_tok = n_tok; a.slot = slot;
#ifdef STRATA_Q4_LITE
    if (volatile uint32_t* h = native_expert_null_hits_mapped(dev)) {
        void* m = nullptr;
        if (cudaHostGetDevicePointer(&m, const_cast<uint32_t*>(h), 0) == cudaSuccess) a.missing = static_cast<unsigned*>(m);
        else (void) cudaGetLastError();
    }
#endif
    // STRATA_EXPERT_WIDE_TRIGGER=early: the next kernel may start as soon as this one has seen its input; late (default): when the blocks' output is written
    static const bool early = [] { const char* v = std::getenv("STRATA_EXPERT_WIDE_TRIGGER"); return v != nullptr && (v[0] == 'e' || v[0] == '1'); }();
    a.early = early ? 1 : 0;
    const size_t smem = smem_bytes(L.gu_type, L.d_type, &a.page);
    const Card card = card_here();
    const auto kernel = card.big ? expert_wide_kernel<true> : expert_wide_kernel<false>;
    const dim3 grid((unsigned) card.blocks);
    const auto s = static_cast<cudaStream_t>(stream);
    if (expert_wide_mode() == 2) {
        a.phase = 1; launch_pdl(kernel, grid, dim3(kThreads), smem, s, a);
        a.phase = 2; launch_pdl(kernel, grid, dim3(kThreads), smem, s, a);
    } else {
        a.phase = 3; launch_pdl(kernel, grid, dim3(kThreads), smem, s, a);
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { std::fprintf(stderr, "expert_wide: %s\n", cudaGetErrorString(e)); std::exit(1); }
    return true;
}

}  // namespace strata::kernels

#endif
