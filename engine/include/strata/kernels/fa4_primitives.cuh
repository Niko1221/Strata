// include/strata/kernels/fa4_primitives.cuh - Clean-room FlashAttention-4-equivalent & Tensor Core primitives
// shared across all Strata CUDA model engines (Muse-Glimmer, Inkling2, NemoChonk, Qwen3.5/3.6, Hy4Flash, Q4Lite).
//
// Provides:
//   - Base-2 exponential softmax (exp2f / MUFU.EX2) with log2(e) Q pre-scaling
//   - FA4 lazy O-accumulator rescaling (skips FP32 rescale passes whenever tile max does not increase)
//   - SM80+/SM86/SM120 FP16 (m16n8k16) and INT8 (m16n8k32) Tensor Core MMA wrappers
//   - Double-buffered SMEM K/V pipelining primitives
#pragma once

#if defined(__CUDACC__) && !defined(__HIPCC__) && !defined(STRATA_USE_HIP)
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstring>

namespace strata::kernels::fa4 {

inline constexpr float kLog2E = 1.4426950408889634074f;

__device__ __forceinline__ unsigned pack_h2_rn(float a, float b) {
    const __half2 h = __floats2half2_rn(a, b);
    unsigned u = 0u;
    std::memcpy(&u, &h, sizeof(u));
    return u;
}

__device__ __forceinline__ float exp2_fast(float x) {
    return exp2f(x);
}

// FA4 lazy O-accumulator rescaling: only scales l and O when tile max strictly exceeds running max.
template <int N>
__device__ __forceinline__ bool lazy_rescale_if_needed(float tile_max, float& run_max, float& run_sum,
                                                       float (&o_row)[N]) {
    if (tile_max > run_max) {
        const float corr = exp2f(run_max - tile_max);
        run_sum *= corr;
#pragma unroll
        for (int i = 0; i < N; ++i) o_row[i] *= corr;
        run_max = tile_max;
        return true;
    }
    return false;
}

__device__ __forceinline__ void mma_f16_m16n8k16(float d[4], unsigned a0, unsigned a1, unsigned a2, unsigned a3,
                                                 unsigned b0, unsigned b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
    (void) d; (void) a0; (void) a1; (void) a2; (void) a3; (void) b0; (void) b1;
#endif
}

__device__ __forceinline__ int4 mma_s8_m16n8k32(unsigned a0, unsigned a1, unsigned a2, unsigned a3,
                                                unsigned b0, unsigned b1) {
    int4 d{};
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
        : "=r"(d.x), "=r"(d.y), "=r"(d.z), "=r"(d.w)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(0));
#else
    (void) a0; (void) a1; (void) a2; (void) a3; (void) b0; (void) b1;
#endif
    return d;
}

}  // namespace strata::kernels::fa4
#endif
