#include "../q4s_bmg_pack.hpp"
#include <cstring>
#include <immintrin.h>

namespace strata::kernels::q4s_bmg {
namespace {
inline void stream(uint32_t* out, __m256i x) {
    _mm256_stream_si256(reinterpret_cast<__m256i*>(out), x);
}
template<int Shift, int Mask> inline __m256i butterfly(__m256i x) {
    const auto swap = _mm256_and_si256(_mm256_xor_si256(x, _mm256_srli_epi32(x, Shift)), _mm256_set1_epi32(Mask));
    return _mm256_xor_si256(x, _mm256_xor_si256(swap, _mm256_slli_epi32(swap, Shift)));
}
// Pack even and odd codes into the lower and upper halfwords needed by
// DPAS. E8P has eight 16-bit codewords, paired at distance four.
template<int bits> inline __m256i weave(__m256i x) {
    if constexpr (bits == 7) {
        const auto pattern = _mm_setr_epi8(0, 1, 8, 9, 2, 3, 10, 11, 4, 5, 12, 13, 6, 7, 14, 15);
        return _mm256_shuffle_epi8(x, _mm256_broadcastsi128_si256(pattern));
    } else {
        if constexpr (bits == 1) x = butterfly<1, 0x22222222>(x);
        if constexpr (bits < 4) x = butterfly<2, 0x0c0c0c0c>(x);
        x = butterfly<4, 0x00f000f0>(x);
        const auto pattern = _mm_setr_epi8(0, 2, 1, 3, 4, 6, 5, 7, 8, 10, 9, 11, 12, 14, 13, 15);
        return _mm256_shuffle_epi8(x, _mm256_broadcastsi128_si256(pattern));
    }
}
template<int stride, int bits> inline void transpose(const uint8_t* in, uint32_t* out) {
    __m256i a[8];
#pragma unroll
    for (int j = 0; j < 8; j++)
        a[j] = weave<bits>(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(in + stride * j)));
    __m256i b[8], c[8];
#pragma unroll
    for (int i = 0; i < 8; i += 2) {
        b[i] = _mm256_unpacklo_epi32(a[i], a[i + 1]);
        b[i + 1] = _mm256_unpackhi_epi32(a[i], a[i + 1]);
    }
#pragma unroll
    for (int i = 0; i < 8; i += 4) {
        c[i] = _mm256_unpacklo_epi64(b[i], b[i + 2]);
        c[i + 1] = _mm256_unpackhi_epi64(b[i], b[i + 2]);
        c[i + 2] = _mm256_unpacklo_epi64(b[i + 1], b[i + 3]);
        c[i + 3] = _mm256_unpackhi_epi64(b[i + 1], b[i + 3]);
    }
#pragma unroll
    for (int i = 0; i < 4; i++) {
        stream(out + i * 16, _mm256_permute2x128_si256(c[i], c[i + 4], 0x20));
        stream(out + (i + 4) * 16, _mm256_permute2x128_si256(c[i], c[i + 4], 0x31));
    }
}
// Within a 16-column panel, store low bits first, then optional high
// bits, then FP16 multipliers and four per-group scale bytes.
template<bool down, int block_bytes, int low_bytes> inline void matrix(const uint8_t* in, uint8_t* dst) {
    constexpr int blocks = down ? 2 : 8, tiles = down ? 128 : 64;
    constexpr int stride = block_bytes * blocks;
    constexpr int tile_bytes = 16 * stride;
    constexpr int bits = block_bytes == 70 ? 7 : low_bytes / 32;
    for (int tile = 0; tile < tiles; tile++) {
        auto* data = reinterpret_cast<uint32_t*>(dst);
        auto* high = data + 16 * blocks * (low_bytes / 4);
        auto* metadata = data + 16 * blocks * ((block_bytes - 6) / 4);
#pragma unroll 1
        for (int b = 0; b < blocks; b++) {
            auto* block = in + block_bytes * b;
#pragma unroll
            for (int j = 0; j < 16; j++) {
                auto* h = block + j * stride;
                std::memcpy(reinterpret_cast<uint16_t*>(metadata) + 16 * b + j, h, 2);
                std::memcpy(metadata + 8 * blocks + 16 * b + j, h + 2, 4);
            }
#pragma unroll
            for (int x = 0; x < (block_bytes - 6) / 32; x++) {
                auto* out =
                    x < low_bytes / 32 ? data + (b * (low_bytes / 32) + x) * 128 : high + (b + x - low_bytes / 32) * 128;
                const auto* src = block + 6 + x * 32;
                if (x < low_bytes / 32) {
                    transpose<stride, bits>(src, out);
                    transpose<stride, bits>(src + 8 * stride, out + 8);
                } else {
                    transpose<stride, 1>(src, out);
                    transpose<stride, 1>(src + 8 * stride, out + 8);
                }
            }
        }
        in += tile_bytes;
        dst += tile_bytes;
    }
}
template<bool down> inline void transform(int c, const uint8_t* src, uint8_t* out) {
    switch (c) {
    case 3:
        matrix<down, 102, 64>(src, out);
        break;
    case 7:
        matrix<down, 70, 64>(src, out);
        break;
    case 4:
        matrix<down, 134, 128>(src, out);
        break;
    case 5:
        matrix<down, 166, 128>(src, out);
        break;
        // supports_panels has already checked both codes.
    }
}

} // namespace

bool pack_avx2(const core::Q4sBlobHeader& header, const uint8_t* body, uint8_t* dst) {
    if (!body || !dst || (reinterpret_cast<uintptr_t>(dst) & 31) || header.magic != core::kQ4sBlobMagic ||
        !supports_panels(header))
        return false;
    auto marked = header;
    marked.flags |= panel_flag;
    std::memcpy(dst, &marked, sizeof(marked));
    dst += sizeof(marked);
    std::memcpy(dst, body, header.gu_off);
    transform<false>(header.gu_code, body + header.gu_off, dst + header.gu_off);
    transform<true>(header.dn_code, body + header.dn_off, dst + header.dn_off);
    // The slab can extend beyond the last down block. Preserve its tail.
    const auto end = panel_end(header);
    if (header.body_bytes > end) std::memcpy(dst + end, body + end, header.body_bytes - end);
    // Publish all non-temporal stores before the stager signals readiness.
    _mm_sfence();
    return true;
}
} // namespace strata::kernels::q4s_bmg
