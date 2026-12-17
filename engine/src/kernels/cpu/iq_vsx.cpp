// src/kernels/cpu/iq_vsx.cpp - the IQ4_XS / IQ4_NL expert rows on POWER8 VSX, several tokens at once.
//
// The ppc64le counterpart of iq_avx2.cpp for the two formats the production pack uses: IQ4_XS gate/up rows
// (type 23, against Q8_K activations) and IQ4_NL down rows (type 20, against Q8_0).  ggml-cpu's own VSX dot
// products (ggml-cpu/arch/powerpc/quants.c: ggml_vec_dot_iq4_xs_q8_K, ggml_vec_dot_iq4_nl_q8_0) are
// single-token: every token of a verify window re-reads the nibbles, re-runs the kvalues_iq4nl permute and
// re-splats the sub-block scale, then spends four 8-wide multiplies (vmulesb, vmulosb, vmsumshm x2) per 16
// values.  Here a 32-value chunk is decoded once per row and every token costs two aligned loads, two
// vmsummbm (16 int8 x uint8 products each - the widest multiply POWER8 has, and the only mixed-sign one), one
// vmuluwm by the chunk's scale and one add.
//
// The mixed-sign trick (the AVX kernels' maddubs problem, solved the other way round): the ACTIVATIONS are
// biased, u = q8 + 128, once per call into a 16-byte-aligned stack buffer, and the weights stay signed
// codebook values.  sum(w * u) = sum(w * q8) + 128 * sum(w), and sum(w) is a weight-only quantity: per chunk
// it is two vsum4sbs, shared by every token, and the per-block correction 128 * sum_H(ls_H * W_H) is one
// subtraction per token at the end of the block.  All of it is int32 and exact (a chunk's biased products
// reach 8 * 127 * 255 per lane, times a scale of 32, times 8 chunks: 66M, well inside int32), so the integer
// sum of every block is ggml's exactly; only the order of the float additions differs (one accumulator per
// token here, four lane-wise ones in ggml), which is the same relation iq_avx2.cpp has to ggml and what
// native_expert.cpp's STRATA_IQ_MT_MIN rule is for.
//
// POWER8 notes (measured on op64k, SMT8 mode, where one thread owns one of the core's two VSU pipes): a
// single thread retires about one vector op per cycle whatever the mix, so the op count is the cost - ggml's
// dot is ~16 vector ops per 32-value chunk and token, this is ~10 per chunk plus 4 per token.  vec_xl on
// POWER8 LE is lxvd2x + xxswapd: the weights are loaded raw (load_raw, one lxvd2x) and the activation buffer
// is aligned, doubleword-swapped to match and read with lvx (vec_ld); 128-byte lines; STRATA_IQ_PREFETCH as
// on x86.  The chunk loop is kept rolled (#pragma GCC unroll 1): fully unrolled, GCC spills the accumulators
// to the stack at every NT; the token loops are unrolled and their vector arrays stay in registers.
#include "strata/kernels/cpu/iq_avx2.hpp"

#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "ggml-common.h"

#include <altivec.h>

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace strata::kernels::cpu {
namespace {

typedef __vector signed char vi8;
typedef __vector unsigned char vu8;
typedef __vector signed int vi32;
typedef __vector unsigned int vu32;
typedef __vector float vf32;

inline float f32_from_bits(uint32_t w) { float f; std::memcpy(&f, &w, 4); return f; }
inline uint32_t f32_to_bits(float f) { uint32_t w; std::memcpy(&w, &f, 4); return w; }

// ggml's ggml_compute_fp16_to_fp32 (ggml-impl.h): exact, no table, no POWER9 xscvhpdp.
inline float h2f(uint16_t h) {
    const uint32_t w = (uint32_t) h << 16;
    const uint32_t sign = w & 0x80000000u;
    const uint32_t two_w = w + w;
    const uint32_t exp_offset = 0xE0u << 23;
    const float exp_scale = f32_from_bits(0x7800000u);   // 0x1p-112f
    const float normalized_value = f32_from_bits((two_w >> 4) + exp_offset) * exp_scale;
    const uint32_t magic_mask = 126u << 23;
    const float magic_bias = 0.5f;
    const float denormalized_value = f32_from_bits((two_w >> 17) | magic_mask) - magic_bias;
    const uint32_t denormalized_cutoff = 1u << 27;
    const uint32_t result = sign | (two_w < denormalized_cutoff ? f32_to_bits(denormalized_value) : f32_to_bits(normalized_value));
    return f32_from_bits(result);
}
inline uint16_t u16(const uint8_t* p) { uint16_t v; std::memcpy(&v, p, 2); return v; }

// iq_avx2.cpp's STRATA_IQ_PREFETCH: distance in bytes ahead of the block being decoded, 0 = off, default
// 2048 (about a gate/up row and a half of IQ4_XS, five and a half IQ4_NL down rows).
const int prefetch_ahead = [] {
    const char* v = std::getenv("STRATA_IQ_PREFETCH");
    return v ? std::atoi(v) : 2048;
}();
inline void rows_ahead(const uint8_t* p) {
    if (prefetch_ahead <= 0) return;
    __builtin_prefetch(p + prefetch_ahead, 0, 3);
}

inline float hsum4(vf32 v) {
    v = vec_add(v, vec_sld(v, v, 8));
    v = vec_add(v, vec_sld(v, v, 4));
    return vec_extract(v, 0);
}

// Biased activations for one call: token t's n values as q8 + 128 at tok(t), 16-byte aligned (lvx), and for
// each block the activation scale pre-splatted to four floats.  A plain stack object, filled on every call: the
// pool reuses the same activation buffers expert after expert, so nothing can be cached by pointer - and NOT a
// thread-local: the first version kept a thread-local std::vector here, and GCC 16 at -O3 hoisted the
// local-dynamic TLS address computation (__tls_get_addr, R_PPC64_TLSLD) apart from its call, so that after the
// linker's LD->LE relaxation the pool workers took the block count as the thread pointer and faulted at
// address 0x30f4 (TLS offset + 20) on the first verify window.  The engine caps a quantized activation at
// kNativeActBytes (4096 B of Q8_K = 3584 values) and kNativeHBytes (1024 B of Q8_0 = 960 values), so kMaxVals
// covers every layer; native_expert.cpp checks n against iq_vsx_max_n() before dispatching here.
constexpr int kMaxTok = 8;
constexpr int kMaxVals = 4096;
struct Biased {
    alignas(16) uint8_t u[kMaxTok][kMaxVals];
    alignas(16) float d[kMaxTok][(kMaxVals / 32) * 4];
    uint8_t* tok(int t) { return u[t]; }
    const uint8_t* tok(int t) const { return u[t]; }
    const float* dtok(int t) const { return d[t]; }
};

// A 16-byte weight load without the xxswapd that POWER8 LE's vec_xl appends to lxvd2x: the two doublewords
// come out swapped, and so do all the lane-wise results built from them (nibbles, codebook values, lane
// partial sums).  The activations are stored with the same doubleword swap in each 16-byte group (bias16), so
// the pairing is right and the lane partials just land in a different lane order, which the sums do not see.
typedef __vector unsigned char vu8_u __attribute__((may_alias, aligned(1)));
inline vu8 load_raw(const uint8_t* p) {
    vu8 v;
    __asm__("lxvd2x %x0,%y1" : "=wa"(v) : "Z"(*(const vu8_u*) p));
    return v;
}

inline void bias16(const int8_t* src, uint8_t* dst) {
    const vu8 m = vec_splats((unsigned char) 0x80);
    const vu8 u = vec_xor((vu8) vec_xl(0, (const signed char*) src), m);
    vec_st(vec_sld(u, u, 8), 0, dst);   // doubleword-swapped, see load_raw
}

void bias_q8_K(Biased& b, const block_q8_K* const* y, int nt, int n) {
    const int nb = n / QK_K;
    for (int t = 0; t < nt; ++t) {
        uint8_t* dst = b.tok(t);
        float* dd = b.d[t];
        for (int i = 0; i < nb; ++i) {
            for (int k = 0; k < QK_K; k += 16) bias16(y[t][i].qs + k, dst + i * QK_K + k);
            dd[4 * i] = dd[4 * i + 1] = dd[4 * i + 2] = dd[4 * i + 3] = y[t][i].d;
        }
    }
}

void bias_q8_0(Biased& b, const block_q8_0* const* y, int nt, int n) {
    const int nb = n / QK8_0;
    for (int t = 0; t < nt; ++t) {
        uint8_t* dst = b.tok(t);
        float* dd = b.d[t];
        for (int i = 0; i < nb; ++i) {
            bias16(y[t][i].qs, dst + i * QK8_0);
            bias16(y[t][i].qs + 16, dst + i * QK8_0 + 16);
            const float d = h2f(y[t][i].d);
            dd[4 * i] = dd[4 * i + 1] = dd[4 * i + 2] = dd[4 * i + 3] = d;
        }
    }
}

// the 32 codebook values of one 16-byte nibble group: w0 = low nibbles (values 0..15), w1 = high (16..31)
struct Nibbles {
    vi8 w0, w1;
};
inline Nibbles codebook(const uint8_t* q, const vi8 values, const vi8 m4, const vu8 v4) {
    const vi8 bits = (vi8) load_raw(q);
    Nibbles n;
    n.w0 = vec_perm(values, values, (vu8) vec_and(bits, m4));
    n.w1 = vec_perm(values, values, (vu8) vec_sr((vu8) bits, v4));
    return n;
}
// sum(w) over the 32 values, as four lane partials
inline vi32 wsum(const Nibbles& n, const vi32 zero) { return vec_sum4s(n.w1, vec_sum4s(n.w0, zero)); }

// ---- IQ4_XS (type 23): d (f16), scales_h (u16), scales_l[4], qs[128] - 136 B, eight 32-value sub-blocks.
//
// Sub-block H's nibbles are qs[16 H .. 16 H + 15] (ggml's q4x00 / q4x01 pairing with q8[32 H ..]), its scale
// is nibble H of scales_l with bits 2H, 2H+1 of scales_h on top, used as the signed (ls - 32).
struct Iq4xsChunk {
    Nibbles n;
    vi32 ls;
};
inline void decode_iq4xs(const uint8_t* blk, int H, const vi8 values, const vi8 m4, const vu8 v4, const vi32 zero,
                         Iq4xsChunk& c, vi32& corr) {
    c.n = codebook(blk + 8 + 16 * H, values, m4, v4);
    const int ls = (int) ((blk[4 + (H >> 1)] >> (4 * (H & 1))) & 0xf) | (int) (((u16(blk + 2) >> (2 * H)) & 3) << 4);
    c.ls = vec_splats(ls - 32);
    corr = vec_add(corr, vec_mul(c.ls, wsum(c.n, zero)));   // sum_H ls_H * W_H, lane partials
}

// ROWS rows (1, or gate + up = 2) of IQ4_XS against NT biased Q8_K tokens; res[row][t].
template <int NT, int ROWS>
inline void iq4xs_rows_dot(const uint8_t* const* rows, int nb, const block_q8_K* const* y, const Biased& ba, int n,
                           float res[ROWS][NT]) {
    const vi8 values = vec_xl(0, (const signed char*) kvalues_iq4nl);
    const vi8 m4 = vec_splats((signed char) 0xf);
    const vu8 v4 = vec_splats((unsigned char) 4);
    const vi32 zero = vec_splats((int) 0);
    const vu32 seven = vec_splats((unsigned int) 7);
    vf32 accf[ROWS][NT];
    for (int r = 0; r < ROWS; ++r)
        for (int t = 0; t < NT; ++t) accf[r][t] = vec_splats(0.f);
    const uint8_t* act[NT];
    const float* dy[NT];
    for (int t = 0; t < NT; ++t) { act[t] = ba.tok(t); dy[t] = ba.dtok(t); }
    (void) n;
    for (int i = 0; i < nb; ++i) {
        const uint8_t* blk[ROWS];
        vi32 acc[ROWS][NT];
        vi32 corr[ROWS];
        for (int r = 0; r < ROWS; ++r) {
            blk[r] = rows[r] + (size_t) i * sizeof(block_iq4_xs);
            rows_ahead(blk[r]);
            corr[r] = zero;
            for (int t = 0; t < NT; ++t) acc[r][t] = zero;
        }
        // one chunk per iteration: fully unrolling the eight lengthens every live range past the 64 registers
        // (GCC then spills the accumulators to the stack - measured, 87 stores per block at NT = 2)
#pragma GCC unroll 1
        for (int H = 0; H < QK_K / 32; ++H) {
            Iq4xsChunk ck[ROWS];
            for (int r = 0; r < ROWS; ++r) decode_iq4xs(blk[r], H, values, m4, v4, zero, ck[r], corr[r]);
            const int off = i * QK_K + 32 * H;
#pragma GCC unroll 8
            for (int t = 0; t < NT; ++t) {
                const vu8 u0 = vec_ld(0, act[t] + off);
                const vu8 u1 = vec_ld(16, act[t] + off);
                for (int r = 0; r < ROWS; ++r) {
                    const vi32 p = vec_msum(ck[r].n.w1, u1, vec_msum(ck[r].n.w0, u0, zero));
                    acc[r][t] = vec_add(acc[r][t], vec_mul(p, ck[r].ls));
                }
            }
        }
        for (int r = 0; r < ROWS; ++r) {
            const vi32 c128 = vec_sl(corr[r], seven);   // 128 * sum_H ls_H * W_H
            const vf32 dx = vec_splats(h2f(u16(blk[r])));
#pragma GCC unroll 8
            for (int t = 0; t < NT; ++t) {
                // the block's integer sum, exact, as four lane partials; to float lane-wise as ggml does it
                const vf32 s = vec_ctf(vec_sub(acc[r][t], c128), 0);
                accf[r][t] = vec_madd(s, vec_mul(dx, vec_ld(0, dy[t] + 4 * i)), accf[r][t]);
            }
        }
    }
    for (int r = 0; r < ROWS; ++r)
        for (int t = 0; t < NT; ++t) res[r][t] = hsum4(accf[r][t]);
}

template <int NT>
void gu_rows(const uint8_t* blob, size_t gu_row, size_t up_off, int n, const void* const* act, float* const* ff,
             int r0, int r1) {
    const block_q8_K* y[NT];
    for (int t = 0; t < NT; ++t) y[t] = (const block_q8_K*) act[t];
    Biased ba;
    bias_q8_K(ba, y, NT, n);
    const int nb = n / QK_K;
    float res[2][NT];
    for (int r = r0; r < r1; ++r) {
        const uint8_t* rows[2] = {blob + (size_t) r * gu_row, blob + up_off + (size_t) r * gu_row};
        iq4xs_rows_dot<NT, 2>(rows, nb, y, ba, n, res);
        for (int t = 0; t < NT; ++t) {
            const float g = res[0][t];
            ff[t][r] = (g / (1.f + std::exp(-g))) * res[1][t];   // native_expert.cpp's SwiGLU, the same bits
        }
    }
}

template <int NT>
void dot_rows(const uint8_t* w, size_t row_bytes, int n, const void* const* act, float* const* out, int r0, int r1) {
    const block_q8_K* y[NT];
    for (int t = 0; t < NT; ++t) y[t] = (const block_q8_K*) act[t];
    Biased ba;
    bias_q8_K(ba, y, NT, n);
    const int nb = n / QK_K;
    float res[1][NT];
    for (int r = r0; r < r1; ++r) {
        const uint8_t* rows[1] = {w + (size_t) r * row_bytes};
        iq4xs_rows_dot<NT, 1>(rows, nb, y, ba, n, res);
        for (int t = 0; t < NT; ++t) out[t][r] = res[0][t];
    }
}

// ---- IQ4_NL (type 20): 32-value blocks of 18 bytes (f16 d + 16 nibble bytes) against Q8_0 activations.
// No sub-block scale: the block's four int32 lane sums (exact, at most 8 * 127 * 127 each) go to float and are
// scaled by d * y.d per token, as in ggml's ggml_vec_dot_iq4_nl_q8_0 (two float accumulators there, one here).
template <int NT>
void iq4nl_rows(const uint8_t* w, size_t row_bytes, int n, const block_q8_0* const* y, float* const* out, int r0,
                int r1) {
    const vi8 values = vec_xl(0, (const signed char*) kvalues_iq4nl);
    const vi8 m4 = vec_splats((signed char) 0xf);
    const vu8 v4 = vec_splats((unsigned char) 4);
    const vi32 zero = vec_splats((int) 0);
    const vu32 seven = vec_splats((unsigned int) 7);
    Biased ba;
    bias_q8_0(ba, y, NT, n);
    const int nb = n / QK4_NL;
    const uint8_t* act[NT];
    const float* dy[NT];
    for (int t = 0; t < NT; ++t) { act[t] = ba.tok(t); dy[t] = ba.dtok(t); }
    for (int r = r0; r < r1; ++r) {
        const uint8_t* row = w + (size_t) r * row_bytes;
        vf32 accf[NT];
        for (int t = 0; t < NT; ++t) accf[t] = vec_splats(0.f);
#pragma GCC unroll 1
        for (int ib = 0; ib < nb; ++ib) {
            const uint8_t* blk = row + (size_t) ib * sizeof(block_iq4_nl);
            if ((ib & 3) == 0) rows_ahead(blk);   // 4 blocks = 72 B: every line ahead gets asked for
            const Nibbles nw = codebook(blk + 2, values, m4, v4);
            const vi32 c128 = vec_sl(wsum(nw, zero), seven);
            const vf32 dx = vec_splats(h2f(u16(blk)));
            const int off = ib * QK4_NL;
#pragma GCC unroll 8
            for (int t = 0; t < NT; ++t) {
                const vi32 p = vec_msum(nw.w1, vec_ld(16, act[t] + off), vec_msum(nw.w0, vec_ld(0, act[t] + off), zero));
                const vf32 s = vec_ctf(vec_sub(p, c128), 0);
                accf[t] = vec_madd(vec_mul(s, vec_ld(0, dy[t] + 4 * ib)), dx, accf[t]);
            }
        }
        for (int t = 0; t < NT; ++t) out[t][r] = hsum4(accf[t]);
    }
}

}  // namespace

int iq_vsx_max_n() noexcept { return kMaxVals; }

// iq256_supported() is native_expert.cpp's (the x86 list: IQ4_XS is type 23 there too); native_expert.cpp dispatches here
// for type 23 gate/up and type 20 down only.

void iq256_gu_rows(int type, const uint8_t* blob, size_t gu_row, size_t up_off, int n, const void* const* act, int nt,
                   float* const* ff, int r0, int r1) {
    if (type != 23) return;
    switch (nt) {
        case 1: gu_rows<1>(blob, gu_row, up_off, n, act, ff, r0, r1); break;
        case 2: gu_rows<2>(blob, gu_row, up_off, n, act, ff, r0, r1); break;
        case 3: gu_rows<3>(blob, gu_row, up_off, n, act, ff, r0, r1); break;
        case 4: gu_rows<4>(blob, gu_row, up_off, n, act, ff, r0, r1); break;
        case 5: gu_rows<5>(blob, gu_row, up_off, n, act, ff, r0, r1); break;
        case 6: gu_rows<6>(blob, gu_row, up_off, n, act, ff, r0, r1); break;
        case 7: gu_rows<7>(blob, gu_row, up_off, n, act, ff, r0, r1); break;
        default: gu_rows<8>(blob, gu_row, up_off, n, act, ff, r0, r1); break;
    }
}

void iq256_rows(int type, const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt, float* const* out,
                int r0, int r1) {
    if (type != 23) return;
    switch (nt) {
        case 1: dot_rows<1>(w, row_bytes, n, act, out, r0, r1); break;
        case 2: dot_rows<2>(w, row_bytes, n, act, out, r0, r1); break;
        case 3: dot_rows<3>(w, row_bytes, n, act, out, r0, r1); break;
        case 4: dot_rows<4>(w, row_bytes, n, act, out, r0, r1); break;
        case 5: dot_rows<5>(w, row_bytes, n, act, out, r0, r1); break;
        case 6: dot_rows<6>(w, row_bytes, n, act, out, r0, r1); break;
        case 7: dot_rows<7>(w, row_bytes, n, act, out, r0, r1); break;
        default: dot_rows<8>(w, row_bytes, n, act, out, r0, r1); break;
    }
}

void iq4nl256_down_rows(const uint8_t* w, size_t row_bytes, int n, const void* const* hq, int nt, float* const* out,
                        int r0, int r1) {
    const block_q8_0* y[8];
    for (int t = 0; t < nt && t < 8; ++t) y[t] = (const block_q8_0*) hq[t];
    switch (nt) {
        case 1: iq4nl_rows<1>(w, row_bytes, n, y, out, r0, r1); break;
        case 2: iq4nl_rows<2>(w, row_bytes, n, y, out, r0, r1); break;
        case 3: iq4nl_rows<3>(w, row_bytes, n, y, out, r0, r1); break;
        case 4: iq4nl_rows<4>(w, row_bytes, n, y, out, r0, r1); break;
        case 5: iq4nl_rows<5>(w, row_bytes, n, y, out, r0, r1); break;
        case 6: iq4nl_rows<6>(w, row_bytes, n, y, out, r0, r1); break;
        case 7: iq4nl_rows<7>(w, row_bytes, n, y, out, r0, r1); break;
        case 8: iq4nl_rows<8>(w, row_bytes, n, y, out, r0, r1); break;
        default: for (int t0 = 0; t0 < nt; t0 += 8) {
            const int k = nt - t0 < 8 ? nt - t0 : 8;
            iq4nl256_down_rows(w, row_bytes, n, hq + t0, k, out + t0, r0, r1);
        }
    }
}

}  // namespace strata::kernels::cpu
