#pragma once

#include <cuda_runtime.h>
#include <cuda_fp16.h>

namespace strata::muse_glimmer {
namespace {

// One CTA per output row. Avoid a full host copy of the transformed tensor.
__global__ void k_pack_down(const unsigned* src, unsigned* dst, unsigned* invalid) {
    constexpr int words = 36; // 144 bytes per Q4_K block
    for (int i = threadIdx.x; i < 80 * words; i += blockDim.x) {
        const int e = i / (20 * words);
        const int local = i % (20 * words);
        unsigned value = src[(e * gridDim.x + blockIdx.x) * (20 * words) + local];
        if (e >= 2 && local >= 19 * words) {
            if (value) atomicExch(invalid, 1u);
            continue;
        }
        if (local % words == 0) {
            unsigned scaled = 0;
            for (int shift = 0; shift < 32; shift += 16) {
                const float x = __half2float(__ushort_as_half((unsigned short)(value >> shift)));
                const __half h = __float2half_rn(x * 0.25f);
                if (!isfinite(x) || __half2float(h) * 4 != x) atomicExch(invalid, 1u);
                scaled |= (unsigned)__half_as_ushort(h) << shift;
            }
            value = scaled;
        }
        dst[blockIdx.x * (78 * words) + i - (e == 3 ? words : 0)] = value;
    }
}

// Drop the padding between experts 2 and 3 without changing channel order.
__global__ void k_compact_swiglu(const float* g, const float* u, float* compact) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 19968) return;
    const int j = i + (i >= 15104 ? 256 : 0);
    compact[i] = (g[j] / (1.0f + expf(-g[j]))) * u[j];
}

}  // namespace
}  // namespace strata::muse_glimmer
