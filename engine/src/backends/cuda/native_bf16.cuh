#pragma once
#include "strata/memory/kv_format.hpp"
#include <cuda_fp16.h>
#if !defined(__HIPCC__)
#include <cuda_bf16.h>
#endif
namespace strata::kv16 {
using memory::KvFormat;
__device__ __forceinline__ uint16_t write_bf16(float x) {
#if defined(__HIPCC__)
    const uint32_t u=__float_as_uint(x);
    return uint16_t((u+0x7fffu+((u>>16)&1u))>>16);
#else
    return __bfloat16_as_ushort(__float2bfloat16_rn(x));
#endif
}
__device__ __forceinline__ float read_bf16(uint16_t b) {
    return __uint_as_float(uint32_t(b)<<16);
}
__device__ __forceinline__ float read(uint16_t b, KvFormat format) {
    return format==KvFormat::Bf16 ? read_bf16(b) : __half2float(__ushort_as_half(b));
}
// Keep v3's FP16 MMA instruction and accumulator order for both 16-bit caches.
__device__ __forceinline__ void to_mma(uint32_t (&v)[4]) {
#pragma unroll
    for(int i=0;i<4;++i) {
        const auto h=__floats2half2_rn(read_bf16(uint16_t(v[i])),read_bf16(uint16_t(v[i]>>16)));
        v[i]=uint32_t(__half_as_ushort(h.x)) | (uint32_t(__half_as_ushort(h.y))<<16);
    }
}
}
