// IQ4_XS block helpers shared by the Xing4 decode and prompt kernels. The 16-entry codebook is the GGUF IQ4_NL
// value table; an IQ4_XS block is d (fp16), scales_h (u16), scales_l[4], qs[128], and each 32-value sub-block has
// a 6-bit signed scale (code - 32).
#pragma once

#include <cstdint>

namespace strata::xing4_0::own::iq4_xs {

constexpr std::int8_t kValues[16] = {-127, -104, -83, -65, -49, -35, -22, -10,
                                      1,    13,   25,  38,  53,  69,  89, 113};

constexpr std::uint32_t kPack0 = 0xbfad9881u;   // kValues[0..3]
constexpr std::uint32_t kPack1 = 0xf6eaddcfu;   // kValues[4..7]
constexpr std::uint32_t kPack2 = 0x26190d01u;   // kValues[8..11]
constexpr std::uint32_t kPack3 = 0x71594535u;   // kValues[12..15]

__host__ __device__ __forceinline__ int value(int i) {
    const std::uint32_t w = i < 4 ? kPack0 : (i < 8 ? kPack1 : (i < 12 ? kPack2 : kPack3));
    return static_cast<int>(static_cast<std::int8_t>(w >> (8 * (i & 3))));
}

/// Four byte-wise codebook indices (each 0..15) -> the four signed codebook bytes packed as one u32.
__device__ __forceinline__ std::uint32_t lookup(std::uint32_t idx) {
    const std::uint32_t low = idx & 0x07070707u;
    const std::uint32_t sel = (low & 0x0000000fu) | ((low & 0x00000f00u) >> 4) |
                              ((low & 0x000f0000u) >> 8) | ((low & 0x0f000000u) >> 12);
    const std::uint32_t a = __byte_perm(kPack0, kPack1, sel);
    const std::uint32_t b = __byte_perm(kPack2, kPack3, sel);
    const std::uint32_t high = __vcmpgeu4(idx, 0x08080808u);
    return (a & ~high) | (b & high);
}

/// The same result as lookup(), with the selector's four nibbles packed by shifts/ORs and one byte permute.
__device__ __forceinline__ std::uint32_t lookup_fast(std::uint32_t idx) {
    const std::uint32_t low = idx & 0x07070707u;
    const std::uint32_t pairs = low | (low >> 4);
    const std::uint32_t sel = __byte_perm(pairs, pairs >> 8, 0x0050u);
    const std::uint32_t a = __byte_perm(kPack0, kPack1, sel);
    const std::uint32_t b = __byte_perm(kPack2, kPack3, sel);
    const std::uint32_t high = __vcmpgeu4(idx, 0x08080808u);
    return (a & ~high) | (b & high);
}

/// Eight nibbles of one raw word through a 256-entry table of packed codebook pairs.
__device__ __forceinline__ void lookup_lut(std::uint32_t raw, const std::uint32_t* table, std::uint32_t& low,
                                           std::uint32_t& high) {
    const std::uint32_t p0 = table[raw & 0xffu];
    const std::uint32_t p1 = table[(raw >> 8) & 0xffu];
    const std::uint32_t p2 = table[(raw >> 16) & 0xffu];
    const std::uint32_t p3 = table[raw >> 24];
    const std::uint32_t l01 = __byte_perm(p0, p1, 0x0040u);
    const std::uint32_t l23 = __byte_perm(p2, p3, 0x0040u);
    const std::uint32_t h01 = __byte_perm(p0, p1, 0x0051u);
    const std::uint32_t h23 = __byte_perm(p2, p3, 0x0051u);
    low = __byte_perm(l01, l23, 0x5410u);
    high = __byte_perm(h01, h23, 0x5410u);
}

}  // namespace strata::xing4_0::own::iq4_xs
