// ncx_codec.cuh - device-side decoders for the .strata v3.1 weight codecs (S2_E8P, S3_K, S4_K, S6_K, S8_K, MXFP4).
// Layout follows 02_BINARY_CONTAINER_AND_CODEC_WIRE_SPEC.md and is checked against the pack's Section 5
// golden vectors (ncx s5check).
#pragma once
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace ncx {

enum : int { DC_S3 = 3, DC_S4 = 4, DC_S6 = 6, DC_E8P = 7, DC_S8 = 8, DC_MX = 9 };

__device__ __constant__ float kE2M1[16] = {0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f,
                                           -0.f, -0.5f, -1.f, -1.5f, -2.f, -3.f, -4.f, -6.f};

__host__ __device__ __forceinline__ int sb_bytes(int code) {
    switch (code) {
        case DC_E8P: return 70;
        case DC_S3: return 102;
        case DC_S4: return 134;
        case 5: return 166;
        case DC_S6: return 198;
        case DC_S8: return 262;
        default: return 0;
    }
}

__device__ __forceinline__ float ld_half_le(const uint8_t* p) {
    uint16_t u = (uint16_t)p[0] | ((uint16_t)p[1] << 8);
    return __half2float(__ushort_as_half(u));
}

// weight t (0..255) of one 256-weight superblock
__device__ __forceinline__ float sb_dec(int code, const uint8_t* sb, int t, const uint8_t* e8p) {
    const float D = ld_half_le(sb);
    const float eff = D * ((float)sb[2 + (t >> 6)] * (1.0f / 255.0f));
    switch (code) {
        case DC_S8: return eff * (float)(int8_t)sb[6 + t];
        case DC_S6: {
            const int q = ((sb[6 + (t >> 1)] >> (4 * (t & 1))) & 0xF) | (((sb[134 + (t >> 2)] >> (2 * (t & 3))) & 3) << 4);
            return eff * ((float)q - 31.5f);
        }
        case DC_S4: {
            const int q = (sb[6 + (t >> 1)] >> (4 * (t & 1))) & 0xF;
            return eff * ((float)q - 7.5f);
        }
        case DC_S3: {
            const int q = ((sb[6 + (t >> 2)] >> (2 * (t & 3))) & 3) | (((sb[70 + (t >> 3)] >> (t & 7)) & 1) << 2);
            return eff * ((float)q - 3.5f);
        }
        case DC_E8P: {
            const int b = t >> 3, k = t & 7;
            const uint8_t idx = sb[6 + 2 * b], sg = sb[7 + 2 * b];
            const float mag = (float)e8p[idx * 8 + k];
            if (mag == 0.f) return 0.f;
            return eff * (((sg >> k) & 1) ? -mag : mag);
        }
        default: return 0.f;
    }
}

// element (row, col) of a [rows, cols] matrix in `code` (base = start of the matrix bytes)
__device__ __forceinline__ float mat_dec(int code, const uint8_t* base, int rows, int cols, int row, int col,
                                         const uint8_t* e8p) {
    if (code == DC_MX) {
        const uint8_t* w = base;
        const uint8_t* s = base + (size_t)rows * (cols >> 1);
        const uint8_t byte = w[(size_t)row * (cols >> 1) + (col >> 1)];
        const int nib = (col & 1) ? (byte >> 4) : (byte & 15);
        const int e = s[(size_t)row * (cols >> 5) + (col >> 5)];
        return kE2M1[nib] * ldexpf(1.0f, e - 127);
    }
    const size_t el = (size_t)row * (size_t)cols + (size_t)col;
    const uint8_t* sb = base + (el >> 8) * (size_t)sb_bytes(code);
    return sb_dec(code, sb, (int)(el & 255), e8p);
}

}  // namespace ncx
