#pragma once
// hip_compat: <cuda_bf16.h> for HIP builds (the native NemoChonk engine, src/nemochonk/nc_*.cu).
// cuda_runtime.h (the force-included shim) already pulls in <hip/hip_bf16.h> ahead of the __shfl_*_sync macros.
#include <hip/hip_bf16.h>
#include <hip/hip_fp16.h>
#include <cstdint>

typedef __hip_bfloat16 __nv_bfloat16;
typedef __hip_bfloat162 __nv_bfloat162;

// CUDA names that hip_bf16.h lacks (__float2bfloat16 already rounds to nearest even)
__host__ __device__ inline __hip_bfloat16 __float2bfloat16_rn(float f) { return __float2bfloat16(f); }
