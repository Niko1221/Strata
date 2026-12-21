// museglimmer/q4m_block.cuh - Q4_M, Muse Glimmer's packed INT4 block format (PR #10497, @javanoo6).
//
// Meta ships Muse Glimmer 1.5's matrices as a safetensors triplet: `weight_packed` (U8, [n, k/2] - two 4-bit
// codes per byte) plus `weight_scale` and `weight_offset` (F16, [n, k/256] - one affine pair per 256 columns).
// The glimmer15 backend of PR #10497 reads it from `glimmer/weights/loader.cpp` / `repack.cpp`; this header is
// the same format as ONE GGUF tensor type (strata's Q4_M, ggml type id 44), so the muse-glimmer engine can run
// those weights without a re-quantization round trip.
//
// The block (132 bytes = 256 values), what GGUF stores per 256 columns of a row:
//     uint8_t  qs[128];   // byte j holds columns 2j (low nibble) and 2j+1 (high nibble) - PAIRED, not halves
//     uint16_t d;         // fp16 scale of the group
//     uint16_t off;       // fp16 offset of the group
// Dequantization (the affine transform stays in FP32, fractional offsets included - #10497's unpack4):
//     w[col] = (code + offset) * scale
//
// Nibble order trap: byte j's LOW nibble is the EVEN column. This is NOT ggml's Q4_0/IQ4_XS convention (low
// nibbles first half of the group, high nibbles second half). Verified against #10497's W4A16 kernel
// (glimmer/kernels/linear.cu: nibble z of a code word pairs with activation col z%4 + 16*(z/4)) and against
// its repack inverse (glimmer/weights/repack.cpp).
//
// This file is host/device on purpose: q4m_deq32() below is the exact reader the GPU deq32<T_Q4_M> case runs,
// and the CPU test (tests/q4m_deq_test.cpp) runs the same function against a from-spec reference.
#pragma once

#include <cstdint>
#include <cstring>

#if defined(__CUDACC__)
#define Q4M_HD __host__ __device__ __forceinline__
#else
#define Q4M_HD inline
#endif

namespace strata::museglimmer::q4m {

constexpr int kBlockElems = 256;   // values per block (ggml's QK_K)
constexpr int kBlockBytes = 132;   // 128 code bytes + fp16 scale + fp16 offset
constexpr int kScaleAt = 128;      // byte offset of the fp16 scale inside the block
constexpr int kOffsetAt = 130;     // byte offset of the fp16 offset inside the block

Q4M_HD uint16_t ld16(const uint8_t* p) { return (uint16_t) (p[0] | (p[1] << 8)); }

Q4M_HD float bits_to_float(uint32_t u) {
    float f;
    __builtin_memcpy(&f, &u, sizeof f);
    return f;
}

/// fp16 -> fp32, bit-exact (the same conversion muse_impl's h2f does on the device).
Q4M_HD float f16_to_f32(uint16_t h) {
    const uint32_t s = (uint32_t) (h >> 15) << 31, e = (h >> 10) & 0x1f, m = h & 0x3ff;
    if (e == 0) {
        const float v = (float) m * 0x1p-24f;   // subnormal; exact (m < 2^10, the product needs <= 10 bits)
        return s ? -v : v;
    }
    return bits_to_float(e == 31 ? (s | 0x7f800000u | (m << 13)) : (s | ((e + 112) << 23) | (m << 13)));
}

/// One value: (code + offset) * scale in FP32, two round-to-nearest operations (#10497's unpack4).
/// The shape (a sum scaled, never a product plus a sum) cannot contract into one FMA without reassociation.
Q4M_HD float value(unsigned code, float scale, float offset) {
    const float w = (float) code + offset;
    return w * scale;
}

/// The 32 values of chunk `c` of one row (`row` = the row's first byte): chunk c covers columns 32c..32c+31,
/// 16 code bytes at 16*(c & 7) of the block at 132*(c >> 3).
Q4M_HD void deq32(const uint8_t* row, int c, float* out) {
    const uint8_t* b = row + (size_t) kBlockBytes * (c >> 3);
    const float d = f16_to_f32(ld16(b + kScaleAt));
    const float m = f16_to_f32(ld16(b + kOffsetAt));
    const uint8_t* q = b + 16 * (c & 7);
    for (int l = 0; l < 16; ++l) {
        out[2 * l] = value(q[l] & 0xF, d, m);   // low nibble = even column
        out[2 * l + 1] = value(q[l] >> 4, d, m);
    }
}

/// A whole block (256 values), the CPU tools' reader (deq32 with `row` = the block: chunks 0..7 all sit in it).
Q4M_HD void deq_block(const uint8_t* block, float* out) {
    for (int c = 0; c < 8; ++c) deq32(block, c, out + 32 * c);
}

}  // namespace strata::museglimmer::q4m

#undef Q4M_HD
