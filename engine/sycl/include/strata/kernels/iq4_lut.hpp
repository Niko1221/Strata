#pragma once
#include <sycl/sycl.hpp>
#include <cstdint>

namespace strata::kernels::iq4_decode {
// Exact existing lookup, retained as the diagnostic comparator.
inline uint32_t scalar(uint32_t q) {
    constexpr uint32_t t0 = 0xBFAD9881u, t1 = 0xF6EADDCFu, t2 = 0x26190D01u, t3 = 0x71594535u;
    uint32_t result = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t n = (q >> (8 * i)) & 15;
        const uint32_t table = n < 4 ? t0 : n < 8 ? t1 : n < 12 ? t2 : t3;
        result |= ((table >> (8 * (n & 3))) & 255) << (8 * i);
    }
    return result;
}

// Four byte lookups in parallel through an exact bit-select tree. Whether these
// operations become native BFN instructions must be checked in the emitted ISA.
template<bool AddXorMask = false> inline uint32_t bit_select_impl(uint32_t q) {
    constexpr uint32_t table[] = {
        0x81818181u, 0x98989898u, 0xadadadadu, 0xbfbfbfbfu,
        0xcfcfcfcfu, 0xddddddddu, 0xeaeaeaeau, 0xf6f6f6f6u,
        0x01010101u, 0x0d0d0d0du, 0x19191919u, 0x26262626u,
        0x35353535u, 0x45454545u, 0x59595959u, 0x71717171u};
    uint32_t mask[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t b = (q >> i) & 0x01010101u;
        // A byte containing 0/1 maps to 0/255 without a carry to its neighbor.
        // The first form becomes an integer multiply by 255 in current IGC.
        if constexpr (AddXorMask) mask[i] = (b + 0x7f7f7f7fu) ^ 0x7f7f7f7fu;
        else mask[i] = (b << 8) - b;
    }
    uint32_t a[8], b[4], c[2];
#pragma unroll
    for (int i = 0; i < 8; ++i) a[i] = sycl::bitselect(table[2 * i], table[2 * i + 1], mask[0]);
#pragma unroll
    for (int i = 0; i < 4; ++i) b[i] = sycl::bitselect(a[2 * i], a[2 * i + 1], mask[1]);
#pragma unroll
    for (int i = 0; i < 2; ++i) c[i] = sycl::bitselect(b[2 * i], b[2 * i + 1], mask[2]);
    return sycl::bitselect(c[0], c[1], mask[3]);
}
inline uint32_t bit_select(uint32_t q) { return bit_select_impl<false>(q); }
inline uint32_t bit_select_add_xor(uint32_t q) { return bit_select_impl<true>(q); }
#ifdef STRATA_Q4_LITE

// Map both IQ4 nibbles of every byte at once. The low four output
// bits are independent truth tables. The upper four bits are the
// sign-flipped index with one subtracted for codes 9 through 14.
// These indices have bit 3 set and unequal low bits. Their flipped
// high nibble is nonzero, so subtraction stays inside the nibble.
inline sycl::int2 unpack_pair(uint32_t a) {
    const uint32_t b = a >> 1, c = a >> 2, d = a >> 3;
    const uint32_t middle = (a ^ b) | (b ^ c);
    const uint32_t p0 = sycl::bitselect(~a | (b ^ d), ~b | d, c);
    const uint32_t p1 = sycl::bitselect(c, b, a) & ~(c & d);
    const uint32_t p2 = sycl::bitselect(sycl::bitselect(b, a, d), ~b | (a & ~d), c);
    const uint32_t p3 = middle & ~(d & sycl::bitselect(c, a, b));
    const uint32_t even = sycl::bitselect(p0, p2 << 2, 0x44444444u);
    const uint32_t odd = sycl::bitselect(p1, p3 << 2, 0x44444444u);
    const uint32_t low = sycl::bitselect(even, odd << 1, 0xaaaaaaaau);
    const uint32_t high = (a ^ 0x88888888u) - (d & middle & 0x11111111u);
    return sycl::int2(int(sycl::bitselect(low, high << 4, 0xf0f0f0f0u)),
                      int(sycl::bitselect(low >> 4, high, 0xf0f0f0f0u)));
}
// Exchange adjacent fields of two words. Two such stages transpose
// each 4 x 4 block independently, without changing byte order.
template<int Shift, uint32_t Mask>
inline void exchange_bits(uint32_t& x, uint32_t& y) {
    const uint32_t lo = sycl::bitselect(y << Shift, x, Mask);
    y = sycl::bitselect(y, x >> Shift, Mask);
    x = lo;
}

inline void transpose_nibbles(uint32_t& a, uint32_t& b, uint32_t& c, uint32_t& d) {
    exchange_bits<1, 0x55555555u>(a, b);
    exchange_bits<1, 0x55555555u>(c, d);
    exchange_bits<2, 0x33333333u>(a, c);
    exchange_bits<2, 0x33333333u>(b, d);
}

// Decode 32 IQ4_XS indices at once. Each position in the four input
// planes holds bits 0..3 of one index. The low planes implement the
// codebook truth tables from unpack_pair. For indices 9..14 the high
// nibble borrows one from the sign-flipped index. No borrow reaches bit 3.
inline void unpack_four(sycl::int2 (&out)[4], uint32_t a, uint32_t b, uint32_t c, uint32_t d) {
    transpose_nibbles(a, b, c, d);
    const uint32_t middle = (a ^ b) | (b ^ c);
    uint32_t l0 = sycl::bitselect(~a | (b ^ d), ~b | d, c);
    uint32_t l1 = sycl::bitselect(c, b, a) & ~(c & d);
    uint32_t l2 = sycl::bitselect(sycl::bitselect(b, a, d), ~b | (a & ~d), c);
    uint32_t l3 = middle & ~(d & sycl::bitselect(c, a, b));
    uint32_t h0 = a ^ (middle & d);
    uint32_t h1 = b ^ ((~a & d) & (b | c));
    uint32_t h2 = c & ~(d & ~a & ~b);
    uint32_t h3 = ~d;
    transpose_nibbles(l0, l1, l2, l3);
    transpose_nibbles(h0, h1, h2, h3);
    const uint32_t lo[4] = {l0, l1, l2, l3};
    const uint32_t hi[4] = {h0, h1, h2, h3};
#pragma unroll
    for (int j = 0; j < 4; ++j)
        out[j] = sycl::int2(int(sycl::bitselect(lo[j], hi[j] << 4, 0xf0f0f0f0u)),
                            int(sycl::bitselect(lo[j] >> 4, hi[j], 0xf0f0f0f0u)));
}
#endif
} // namespace strata::kernels::iq4_decode

// Integration head (PR #4185 port): the same exact bit-select lookup under its first name, used by the decode kernels
// that came with that port; the same table and the same operations as iq4_decode::bit_select.
namespace strata::kernels {
inline uint32_t iq4_lut4_swar(uint32_t q4) { return iq4_decode::bit_select(q4); }
}
