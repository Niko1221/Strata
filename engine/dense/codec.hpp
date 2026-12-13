#pragma once
#include "layout.h"
#include <cstring>

#ifdef __CUDACC__
#include <cuda_fp16.h>
#define SD_INLINE __host__ __device__ __forceinline__
#else
#define SD_INLINE inline
#endif

namespace dense {
SD_INLINE float from_bits(uint32_t bits) {
#ifdef __CUDA_ARCH__
    return __uint_as_float(bits);
#else
    float result;
    std::memcpy(&result, &bits, sizeof(result));
    return result;
#endif
}
SD_INLINE uint32_t u16(const uint8_t *p) {
    return p[0] | (uint32_t(p[1]) << 8);
}
SD_INLINE float half_value(const uint8_t *p) {
    const uint32_t bits = u16(p);
#ifdef __CUDA_ARCH__
    return __half2float(__ushort_as_half(static_cast<unsigned short>(bits)));
#else
    const uint32_t sign = (bits & 0x8000u) << 16;
    const uint32_t exponent = (bits >> 10) & 31;
    const uint32_t fraction = bits & 1023;
    if (!exponent) return (sign ? -1.0f : 1.0f) * float(fraction) / 16777216.0f;
    return from_bits(sign | ((exponent == 31 ? 255u : exponent + 112u) << 23) | (fraction << 13));
#endif
}
// PTQ1 stores five radix-3 digits in the high end of each byte's fixed-point
// fraction. The final two bytes use four digits each. Planes are interleaved.
SD_INLINE int trit(const uint8_t *p, int i) {
    const int first = i < 80 ? 0 : i < 120 ? 80 : 120;
    const int span = first == 0 ? 16 : first == 80 ? 8 : 2;
    const int column = first / 5 + (i - first) % span;
    const int plane = (i - first) / span;
    const int radix = plane == 0 ? 1 : plane == 1 ? 3 : plane == 2 ? 9 : plane == 3 ? 27 : 81;
    const int digit = ((int(p[column]) * radix) % 256) * 3 / 256;
    return digit - 1;
}
template<int Type>
SD_INLINE float unpack(const uint8_t *p, int i) {
    if constexpr (Type == SD_F32) {
        p += 4 * i;
        return from_bits(u16(p) | (u16(p + 2) << 16));
    } else if constexpr (Type == SD_F16) {
        return half_value(p + 2 * i);
    } else if constexpr (Type == SD_BF16) {
        return from_bits(u16(p + 2 * i) << 16);
    } else if constexpr (Type == SD_Q8) {
        p += 34 * (i / 32);
        return half_value(p) * float(int(p[2 + i % 32] ^ 128) - 128);
    } else if constexpr (Type == SD_PQ2) {
        p += 34 * (i / 128);
        const int code = (p[2 + (i % 128) / 4] >> (2 * (i % 4))) & 3;
        return half_value(p) * float(code - 1);
    } else {
        static_assert(Type == SD_PTQ1);
        p += 28 * (i / 128);
        return half_value(p + 26) * float(trit(p, i % 128));
    }
}
} // namespace dense
#undef SD_INLINE
