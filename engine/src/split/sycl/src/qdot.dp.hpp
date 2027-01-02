// qdot.dp.hpp - the SYCL split engine's quantized decode dots: one weight block against Q8_1 activation blocks.
//
// Strata's own code.  It is written from the block formats of phaseA-tests/hy4gguf/FORMAT-SPEC.md (Parts I and II: the byte layout of each
// format, the value of every element, the codebooks) and nothing else; the layouts and codebooks come from include/strata/quant/strata-quant-common.h
// (GGML_COMMON_DECL_SYCL / _IMPL_SYCL).  No ggml / llama.cpp header is included and no ggml function is called.
//
// The contract of every dot (`vdot<T>`):  the weight row starts at v, block kbx of it is the one dotted; y points at the first Q8_1 activation
// block that block pairs with (QK / 32 of them); iqs is the first of `vdr_of<T>()` consecutive 32-bit words of the block's quants, 0 <= iqs <
// qtraits<T>::qi in steps of vdr_of<T>().  The lanes iqs = vdr * (0 .. qi / vdr - 1) of one block together give that block's dot, so a kernel
// splits a block over qi / vdr lanes and adds the partial results.  What a "word" covers is defined per format below (8 elements for the 32-value
// formats, a sub-block for the i-quants).
//
// Arithmetic: the integer sums are exact (dp4a over the codes, the minimum terms from an exact dp4a sum of the activation codes, never from the
// stored s of the Q8_1 block), the scales are applied in float32 once per sub-block.  A sum of whole sub-blocks equals the spec's value dot
// product up to float32 rounding; tools/sycl_qdot_test.cpp checks it against strata::quant::dot_ref.
#pragma once

#include <sycl/sycl.hpp>
#include <dpct/dpct.hpp>

#include <cstdint>
#include <cstring>
#include <mutex>
#include <stdexcept>

#define GGML_COMMON_DECL_SYCL
#include "strata/quant/strata-quant-common.h"

#include "gguf.hpp"   // GgmlType (T_Q4_K, ...: the GGUF type numbers)
#include "sycl_port.hpp"

namespace fnx {

// ---------------------------------------------------------------- the codebooks (FORMAT-SPEC section 18), host copies
namespace qtab {
#define GGML_COMMON_IMPL_SYCL
#include "strata/quant/strata-quant-common.h"
#undef GGML_COMMON_IMPL_SYCL
}  // namespace qtab

// one device copy of a codebook per card, made on first use (init(queue) / get_ptr()); the same calls the kernels' launchers make for a table
template <class T, size_t N>
class Codebook {
public:
    explicit Codebook(const T* host) : host_(host) {}
    void init(sycl::queue& q) { (void) get_ptr(q); }
    const T* get_ptr() { return get_ptr(fnx::sycl_port::current_queue()); }
    const T* get_ptr(sycl::queue& q) {
        const unsigned dev = dpct::dev_mgr::instance().get_device_id(q.get_device());
        std::lock_guard<std::mutex> lock(mu_);
        if (dev >= kMaxCards) throw std::runtime_error("Codebook: more devices than the engine supports");
        if (!dev_[dev]) {
            T* p = sycl::malloc_device<T>(N, q);
            if (!p) throw std::runtime_error("Codebook: device allocation failed");
            q.memcpy(p, host_, N * sizeof(T)).wait();
            dev_[dev] = p;
        }
        return dev_[dev];
    }

private:
    static constexpr unsigned kMaxCards = 16;
    const T* host_;
    T* dev_[kMaxCards] = {};
    std::mutex mu_;
};

inline Codebook<uint64_t, 1024> iq2s_grid(qtab::iq2s_grid);
inline Codebook<uint32_t, 256> iq3xxs_grid(qtab::iq3xxs_grid);
inline Codebook<uint32_t, 512> iq3s_grid(qtab::iq3s_grid);
inline Codebook<int8_t, 16> kvalues_iq4nl(qtab::kvalues_iq4nl);
inline Codebook<uint8_t, 128> ksigns_iq2xs(qtab::ksigns_iq2xs);
inline Codebook<uint8_t, 8> kmask_iq2xs(qtab::kmask_iq2xs);

// ---------------------------------------------------------------- per-format constants
// qk: values in a block; qi: 32-bit words of quants in a block (the header's QI*); vdr: words one lane takes (this file's choice, see above)
template <GgmlType T> struct qtraits;
#define FNX_QT(T_, QK_, QI_, VDR_)                                                       \
    template <> struct qtraits<T_> {                                                     \
        static constexpr int qk = QK_, qi = QI_, vdr = VDR_;                             \
    }
FNX_QT(T_Q8_0, QK8_0, QI8_0, 2);
FNX_QT(T_Q4_0, QK4_0, QI4_0, 2);
FNX_QT(T_Q5_1, QK5_1, QI5_1, 2);
FNX_QT(T_Q4_K, QK_K, QI4_K, 2);
FNX_QT(T_Q5_K, QK_K, QI5_K, 2);
FNX_QT(T_Q6_K, QK_K, QI6_K, 1);
FNX_QT(T_IQ4_NL, QK4_NL, QI4_NL, 2);
FNX_QT(T_IQ4_XS, QK_K, QI4_XS, 4);
FNX_QT(T_IQ3_S, QK_K, QI3_S, 2);
FNX_QT(T_IQ3_XXS, QK_K, QI3_XXS, 2);
FNX_QT(T_IQ2_S, QK_K, QI2_S, 2);
#undef FNX_QT
template <GgmlType T> constexpr int vdr_of() { return qtraits<T>::vdr; }

namespace qd {

using u8 = uint8_t;

__dpct_inline__ int dp4(int a, int b, int c) { return dpct::dp4a(a, b, c); }

// loads of 4 bytes: from an address that is a multiple of 4, or of 2 (the 18-, 34-, 98-, 110-, 210-byte blocks start on 2 only)
__dpct_inline__ int ld4(const u8* p) { return *reinterpret_cast<const int*>(p); }
__dpct_inline__ int ld2(const u8* p) {
    const uint16_t* h = reinterpret_cast<const uint16_t*>(p);
    return (int) ((uint32_t) h[0] | ((uint32_t) h[1] << 16));
}
__dpct_inline__ float half_at(const u8* p) { return (float) *reinterpret_cast<const sycl::half*>(p); }
// word i of an activation block's 32 int8 codes
__dpct_inline__ int aq(const block_q8_1& y, int i) { return *reinterpret_cast<const int*>(y.qs + 4 * i); }
__dpct_inline__ float ad(const block_q8_1& y) { return (float) y.ds.x(); }

constexpr int kOnes = 0x01010101;
constexpr int kLow4 = 0x0F0F0F0F;

// the four bits of `b` as one 0x01 per byte (byte k = bit k): the multiplier's partial products never meet, so nothing carries
__dpct_inline__ uint32_t spread4(uint32_t b) { return (b * 0x00204081u) & 0x01010101u; }
// the bytes of g (each 1..255 and not 0) negated where u has 0x01: (g ^ 0xFF) + 1 = -g, no carry leaves a byte
__dpct_inline__ int negate_where(uint32_t g, uint32_t u) { return (int) ((g ^ (u * 0xFFu)) + u); }

// the four bytes of x (each 0..15) looked up in a 16-entry int8 table, as four int8
__dpct_inline__ int lut4(uint32_t x, const int8_t* t) {
    return (int) ((uint32_t)(uint8_t) t[x & 15] | ((uint32_t)(uint8_t) t[(x >> 8) & 15] << 8) | ((uint32_t)(uint8_t) t[(x >> 16) & 15] << 16) |
                  ((uint32_t)(uint8_t) t[(x >> 24) & 15] << 24));
}

// Q4_K / Q5_K: the 6-bit scale and minimum of sub-block j (section 3)
__dpct_inline__ void scale_min(const u8* s, int j, int& sc, int& m) {
    if (j < 4) {
        sc = s[j] & 63;
        m = s[j + 4] & 63;
    } else {
        sc = (s[j + 4] & 15) | ((s[j - 4] >> 6) << 4);
        m = (s[j + 4] >> 4) | ((s[j] >> 6) << 4);
    }
}

// ---------------------------------------------------------------- Q8_0 (34 bytes: d, 32 x int8): word i = elements 4i .. 4i + 3
__dpct_inline__ float q8_0(const void* v, const block_q8_1* y, int kbx, int iqs) {
    const u8* b = (const u8*) v + (size_t) kbx * 34;
    int s = 0;
#pragma unroll
    for (int i = 0; i < 2; ++i) s = dp4(ld2(b + 2 + 4 * (iqs + i)), aq(*y, iqs + i), s);
    return (half_at(b) * ad(*y)) * (float) s;
}

// ---------------------------------------------------------------- Q4_0 (18 bytes: d, qs[16]): word i = elements 4i .. 4i + 3 (low nibbles) and 16 + 4i .. (high); y = (code - 8) d
__dpct_inline__ float q4_0(const void* v, const block_q8_1* y, int kbx, int iqs) {
    const u8* b = (const u8*) v + (size_t) kbx * 18;
    int sl = 0, sh = 0, sa = 0;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int w = ld2(b + 2 + 4 * (iqs + i)), a0 = aq(*y, iqs + i), a1 = aq(*y, iqs + i + 4);
        sl = dp4(w & kLow4, a0, sl);
        sh = dp4((w >> 4) & kLow4, a1, sh);
        sa = dp4(kOnes, a0, sa);
        sa = dp4(kOnes, a1, sa);
    }
    return (half_at(b) * ad(*y)) * (float) (sl + sh - 8 * sa);
}

// ---------------------------------------------------------------- Q5_1 (24 bytes: d, m, qh[4], qs[16]): the nibbles as Q4_0, the fifth bit of element e is bit e of qh; y = code d + m
__dpct_inline__ float q5_1(const void* v, const block_q8_1* y, int kbx, int iqs) {
    const u8* b = (const u8*) v + (size_t) kbx * 24;
    const uint32_t qh = (uint32_t) ld4(b + 4);
    int sq = 0, sa = 0;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int j = iqs + i;
        const int w = ld4(b + 8 + 4 * j), a0 = aq(*y, j), a1 = aq(*y, j + 4);
        const int lo = (w & kLow4) | (int) (spread4((qh >> (4 * j)) & 15u) << 4);
        const int hi = ((w >> 4) & kLow4) | (int) (spread4((qh >> (16 + 4 * j)) & 15u) << 4);
        sq = dp4(lo, a0, sq);
        sq = dp4(hi, a1, sq);
        sa = dp4(kOnes, a0, sa);
        sa = dp4(kOnes, a1, sa);
    }
    const float da = ad(*y);
    return (half_at(b) * da) * (float) sq + (half_at(b + 2) * da) * (float) sa;
}

// ---------------------------------------------------------------- Q4_K (144 bytes: d, dmin, scales[12], qs[128])
// word j of qs: group g = j / 8 (64 elements), position 4 (j % 8): the low nibbles are elements 64 g + 4 (j % 8) .. (sub-block 2 g), the high
// nibbles the same positions 32 on (sub-block 2 g + 1).  y = d sc q - dmin m.
__dpct_inline__ float q4_k(const void* v, const block_q8_1* y, int kbx, int iqs) {
    const u8* b = (const u8*) v + (size_t) kbx * 144;
    const int g = iqs >> 3, wi = iqs & 7;
    int sc0, m0, sc1, m1;
    scale_min(b + 4, 2 * g, sc0, m0);
    scale_min(b + 4, 2 * g + 1, sc1, m1);
    int dl = 0, dh = 0, al = 0, ah = 0;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int w = ld4(b + 16 + 4 * (iqs + i)), a0 = aq(y[2 * g], wi + i), a1 = aq(y[2 * g + 1], wi + i);
        dl = dp4(w & kLow4, a0, dl);
        dh = dp4((w >> 4) & kLow4, a1, dh);
        al = dp4(kOnes, a0, al);
        ah = dp4(kOnes, a1, ah);
    }
    const float d0 = ad(y[2 * g]), d1 = ad(y[2 * g + 1]);
    return half_at(b) * ((float) (sc0 * dl) * d0 + (float) (sc1 * dh) * d1) - half_at(b + 2) * ((float) (m0 * al) * d0 + (float) (m1 * ah) * d1);
}

// ---------------------------------------------------------------- Q5_K (176 bytes: d, dmin, scales[12], qh[32], qs[128]): Q4_K's quants with the fifth bit of
// sub-block j in bit j of qh[l]; y = d sc q - dmin m
__dpct_inline__ float q5_k(const void* v, const block_q8_1* y, int kbx, int iqs) {
    const u8* b = (const u8*) v + (size_t) kbx * 176;
    const int g = iqs >> 3, wi = iqs & 7;
    int sc0, m0, sc1, m1;
    scale_min(b + 4, 2 * g, sc0, m0);
    scale_min(b + 4, 2 * g + 1, sc1, m1);
    int dl = 0, dh = 0, al = 0, ah = 0;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int w = ld4(b + 48 + 4 * (iqs + i)), qh = ld4(b + 16 + 4 * (wi + i)), a0 = aq(y[2 * g], wi + i), a1 = aq(y[2 * g + 1], wi + i);
        const int lo = (w & kLow4) | (((qh >> (2 * g)) & kOnes) << 4);
        const int hi = ((w >> 4) & kLow4) | (((qh >> (2 * g + 1)) & kOnes) << 4);
        dl = dp4(lo, a0, dl);
        dh = dp4(hi, a1, dh);
        al = dp4(kOnes, a0, al);
        ah = dp4(kOnes, a1, ah);
    }
    const float d0 = ad(y[2 * g]), d1 = ad(y[2 * g + 1]);
    return half_at(b) * ((float) (sc0 * dl) * d0 + (float) (sc1 * dh) * d1) - half_at(b + 2) * ((float) (m0 * al) * d0 + (float) (m1 * ah) * d1);
}

// ---------------------------------------------------------------- Q6_K (210 bytes: ql[128], qh[64], scales[16] int8, d)
// word jq of ql (n = jq / 16 the 128-element half, pp = (jq % 16) / 8, position 4 (jq % 8)): low nibbles are elements 128 n + 32 pp + position .. (p = pp),
// high nibbles 64 on (p = pp + 2); the two high bits of element p are bits 2p .. 2p + 1 of qh[32 n + position]; code = low4 + 16 high2 - 32; the
// sub-block of an element is 8 n + 2 p + (position / 16).  y = d scales[s] code.
__dpct_inline__ float q6_k(const void* v, const block_q8_1* y, int kbx, int iqs) {
    const u8* b = (const u8*) v + (size_t) kbx * 210;
    const int n = iqs >> 4, r = iqs & 15, pp = r >> 3, wi = r & 7, pos = wi * 4;
    const int ql = ld2(b + 4 * iqs), qh = ld2(b + 128 + 32 * n + pos);
    const int8_t* sc = reinterpret_cast<const int8_t*>(b + 192);
    float acc = 0.f;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        const int p = pp + 2 * h;
        const int low4 = (h ? (ql >> 4) : ql) & kLow4;
        const int code = low4 | (((qh >> (2 * p)) & 0x03030303) << 4);
        const block_q8_1& ya = y[4 * n + p];
        const int a = aq(ya, wi);
        const int sumq = dp4(code, a, 0) - 32 * dp4(kOnes, a, 0);
        acc += ad(ya) * (float) (sc[8 * n + 2 * p + (pos >> 4)] * sumq);
    }
    return half_at(b + 208) * acc;
}

// ---------------------------------------------------------------- IQ4_NL (18 bytes: d, qs[16]): as Q4_0 but y = d kvalues_iq4nl[nibble]
__dpct_inline__ float iq4_nl(const void* v, const block_q8_1* y, int kbx, int iqs, const int8_t* kv) {
    const u8* b = (const u8*) v + (size_t) kbx * 18;
    int s = 0;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const uint32_t w = (uint32_t) ld2(b + 2 + 4 * (iqs + i));
        s = dp4(lut4(w & 0x0F0F0F0Fu, kv), aq(*y, iqs + i), s);
        s = dp4(lut4((w >> 4) & 0x0F0F0F0Fu, kv), aq(*y, iqs + i + 4), s);
    }
    return (half_at(b) * ad(*y)) * (float) s;
}

// ---------------------------------------------------------------- IQ4_XS (136 bytes: d, scales_h u16, scales_l[4], qs[128]): group ib = word / 4 (32 elements)
__dpct_inline__ float iq4_xs(const void* v, const block_q8_1* y, int kbx, int iqs, const int8_t* kv) {
    const u8* b = (const u8*) v + (size_t) kbx * 136;
    const int ib = iqs >> 2;
    const int sh = (int) *reinterpret_cast<const uint16_t*>(b + 2);
    const int ls = ((b[4 + (ib >> 1)] >> (4 * (ib & 1))) & 15) | (((sh >> (2 * ib)) & 3) << 4);
    int s = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t w = (uint32_t) ld4(b + 8 + 4 * (iqs + i));
        s = dp4(lut4(w & 0x0F0F0F0Fu, kv), aq(y[ib], i), s);
        s = dp4(lut4((w >> 4) & 0x0F0F0F0Fu, kv), aq(y[ib], i + 4), s);
    }
    return (half_at(b) * (float) (ls - 32)) * ad(y[ib]) * (float) s;
}

// ---------------------------------------------------------------- IQ3_S (110 bytes: d, qs[64], qh[8], signs[32], scales[4]): lane = sub-block s = iqs / 2 (32 elements, 8 runs of 4)
__dpct_inline__ float iq3_s(const void* v, const block_q8_1* y, int kbx, int iqs, const uint32_t* grid) {
    const u8* b = (const u8*) v + (size_t) kbx * 110;
    const int s = iqs >> 1;
    const u8* qs = b + 2 + 8 * s;
    const int qh = b[66 + s];
    const u8* sg = b + 74 + 4 * s;
    int p = 0;
#pragma unroll
    for (int l = 0; l < 8; ++l) {
        const uint32_t g = grid[qs[l] | (((qh >> l) & 1) << 8)];
        const uint32_t u = spread4((sg[l >> 1] >> (4 * (l & 1))) & 15u);
        p = dp4(negate_where(g, u), aq(y[s], l), p);
    }
    const int nib = (b[106 + (s >> 1)] >> (4 * (s & 1))) & 15;
    return (half_at(b) * ad(y[s])) * (float) ((1 + 2 * nib) * p);
}

// ---------------------------------------------------------------- IQ3_XXS (98 bytes: d, 64 grid bytes, 8 x u32): lane = group g = iqs / 2 (32 elements, 4 runs of two grid points)
__dpct_inline__ float iq3_xxs(const void* v, const block_q8_1* y, int kbx, int iqs, const uint32_t* grid) {
    const u8* b = (const u8*) v + (size_t) kbx * 98;
    const int g = iqs >> 1;
    const uint32_t w = (uint32_t) ld2(b + 66 + 4 * g);
    const u8* gi = b + 2 + 8 * g;
    int p = 0;
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        const uint32_t sv = (w >> (7 * l)) & 127u;
        const uint32_t sb = sv | ((sycl::popcount(sv) & 1u) << 7);   // the sign byte of a 7-bit index: bit 7 makes the count of one bits even (spec section 15)
        p = dp4(negate_where(grid[gi[2 * l]], spread4(sb & 15u)), aq(y[g], 2 * l), p);
        p = dp4(negate_where(grid[gi[2 * l + 1]], spread4(sb >> 4)), aq(y[g], 2 * l + 1), p);
    }
    const int ls = (int) (w >> 28);
    return ((half_at(b) * ad(y[g])) * 0.25f) * (float) ((2 * ls + 1) * p);
}

// ---------------------------------------------------------------- IQ2_S (82 bytes: d, qs[64] = 32 grid bytes then 32 sign bytes, qh[8], scales[8]): lane = group g = iqs / 2
__dpct_inline__ float iq2_s(const void* v, const block_q8_1* y, int kbx, int iqs, const uint64_t* grid) {
    const u8* b = (const u8*) v + (size_t) kbx * 82;
    const int g = iqs >> 1;
    const u8* qs = b + 2 + 4 * g;
    const int qh = b[66 + g];
    int p0 = 0, p1 = 0;
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        const uint64_t gr = grid[qs[l] | (((qh >> (2 * l)) & 3) << 8)];
        const uint32_t sb = qs[32 + l];
        int p = dp4(negate_where((uint32_t) gr, spread4(sb & 15u)), aq(y[g], 2 * l), 0);
        p = dp4(negate_where((uint32_t) (gr >> 32), spread4(sb >> 4)), aq(y[g], 2 * l + 1), p);
        if (l < 2) p0 += p; else p1 += p;
    }
    const int sc = b[74 + g];
    return ((half_at(b) * ad(y[g])) * 0.125f) * (float) ((2 * (sc & 15) + 1) * p0 + (2 * (sc >> 4) + 1) * p1);
}

}  // namespace qd

// the dot of weight block kbx against its activation blocks, words iqs .. iqs + vdr - 1 (see the contract at the top).  The table arguments are the
// device copies of the codebooks (Codebook<...>::get_ptr()); a format that does not read a table ignores its argument.
template <GgmlType type>
__dpct_inline__ float vdot(const void* v, const block_q8_1* y, int kbx, int iqs, const uint64_t* iq2s_t, const uint32_t* iq3xxs_t,
                           const uint32_t* iq3s_t, const int8_t* kvalues_t) {
    if constexpr (type == T_Q8_0) return qd::q8_0(v, y, kbx, iqs);
    else if constexpr (type == T_Q4_0) return qd::q4_0(v, y, kbx, iqs);
    else if constexpr (type == T_Q5_1) return qd::q5_1(v, y, kbx, iqs);
    else if constexpr (type == T_Q4_K) return qd::q4_k(v, y, kbx, iqs);
    else if constexpr (type == T_Q5_K) return qd::q5_k(v, y, kbx, iqs);
    else if constexpr (type == T_Q6_K) return qd::q6_k(v, y, kbx, iqs);
    else if constexpr (type == T_IQ4_NL) return qd::iq4_nl(v, y, kbx, iqs, kvalues_t);
    else if constexpr (type == T_IQ4_XS) return qd::iq4_xs(v, y, kbx, iqs, kvalues_t);
    else if constexpr (type == T_IQ3_S) return qd::iq3_s(v, y, kbx, iqs, iq3s_t);
    else if constexpr (type == T_IQ3_XXS) return qd::iq3_xxs(v, y, kbx, iqs, iq3xxs_t);
    else if constexpr (type == T_IQ2_S) return qd::iq2_s(v, y, kbx, iqs, iq2s_t);
    else return 0.0f;
}

}  // namespace fnx
