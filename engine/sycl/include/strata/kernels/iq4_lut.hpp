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

// Decode all eight nibbles of an IQ4 word in parallel. The low four
// bits of each signed byte come from a 16-entry table. Its upper nibble
// is code ^ 8, minus one for codes 9..14. Those codes have bit 3 set and
// unequal low three bits. Their upper nibble is at least one, so the
// subtraction cannot borrow across a nibble boundary.
inline sycl::int2 unpack_pair(uint32_t codes) {
    constexpr uint32_t low[] = {
        0x11111111u, 0x88888888u, 0xddddddddu, 0xffffffffu,
        0xffffffffu, 0xddddddddu, 0xaaaaaaaau, 0x66666666u,
        0x11111111u, 0xddddddddu, 0x99999999u, 0x66666666u,
        0x55555555u, 0x55555555u, 0x99999999u, 0x11111111u};
    uint32_t mask[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t bit = (codes >> i) & 0x11111111u;
        mask[i] = (bit << 4) - bit;
    }
    uint32_t table[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) table[i] = sycl::bitselect(low[2 * i], low[2 * i + 1], mask[0]);
#pragma unroll
    for (int i = 0; i < 4; ++i) table[i] = sycl::bitselect(table[2 * i], table[2 * i + 1], mask[1]);
#pragma unroll
    for (int i = 0; i < 2; ++i) table[i] = sycl::bitselect(table[2 * i], table[2 * i + 1], mask[2]);
    const uint32_t lo = sycl::bitselect(table[0], table[1], mask[3]);
    const uint32_t mixed = (mask[0] ^ mask[1]) | (mask[1] ^ mask[2]);
    const uint32_t hi = (codes ^ 0x88888888u) - (mask[3] & mixed & 0x11111111u);
    // Restore the two signed byte vectors consumed by DP4A.
    const uint32_t a = sycl::bitselect(lo, hi << 4, 0xf0f0f0f0u);
    const uint32_t b = sycl::bitselect(lo >> 4, hi, 0xf0f0f0f0u);
    return sycl::int2(int(a), int(b));
}
} // namespace strata::kernels::iq4_decode

// Integration head (PR #4185 port): the same exact bit-select lookup under its first name, used by the decode kernels
// that came with that port; the same table and the same operations as iq4_decode::bit_select.
namespace strata::kernels {
inline uint32_t iq4_lut4_swar(uint32_t q4) { return iq4_decode::bit_select(q4); }
}
