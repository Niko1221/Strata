#pragma once
// Thin adapter reusing Strata's generated, MIT-attributed GGUF quant header
// (engine/include/strata/quant/strata-quant-common.h).
// Block layouts and codebooks in strata-quant-common.h carry the ggml/llama.cpp
// provenance notice and MIT licence (engine/third_party/ggml/LICENSE).
#include <cstdint>

#if defined(__CUDACC__) || defined(STRATA_USE_HIP)
#ifndef GGML_COMMON_IMPL_CUDA
#define GGML_COMMON_IMPL_CUDA
#endif
#else
#ifndef GGML_COMMON_IMPL_CPP
#define GGML_COMMON_IMPL_CPP
#endif
#endif

namespace strata::nemochonk::iq {

#include "strata/quant/strata-quant-common.h"

#if defined(__CUDACC__) || defined(STRATA_USE_HIP)

// Expand strata-quant-common.h's packed 32-bit iq1s_grid_gpu entry (8 nibbles
// storing value + 1 in {-1, 0, 1}, with bytes 0..3 in the low nibbles and
// bytes 4..7 in the high nibbles of the 4 bytes) back to the 8 signed-byte
// uint64_t layout expected by glimmer kernels.
namespace {
struct Iq1sGridAdapter {
    __device__ __forceinline__ uint64_t operator[](uint32_t idx) const {
        const uint32_t g = iq1s_grid_gpu[idx];
#if defined(__CUDA_ARCH__)
        const uint32_t lo = __vsub4(g & 0x0F0F0F0Fu, 0x01010101u);
        const uint32_t hi = __vsub4((g >> 4) & 0x0F0F0F0Fu, 0x01010101u);
        return static_cast<uint64_t>(lo) | (static_cast<uint64_t>(hi) << 32);
#else
        uint64_t out = 0;
        for (int k = 0; k < 4; ++k) {
            const uint64_t b0 = static_cast<uint8_t>(((g >> (8 * k)) & 0xFu) - 1u);
            const uint64_t b1 = static_cast<uint8_t>(((g >> (8 * k + 4)) & 0xFu) - 1u);
            out |= (b0 << (8 * k)) | (b1 << (8 * (k + 4)));
        }
        return out;
#endif
    }
};
} // namespace

static __device__ const uint64_t (&c_iq2xxs_grid)[256]   = iq2xxs_grid;
static __device__ const uint64_t (&c_iq2xs_grid)[512]    = iq2xs_grid;
static __device__ const uint64_t (&c_iq2s_grid)[1024]    = iq2s_grid;
static __device__ const uint32_t (&c_iq3xxs_grid)[256]   = iq3xxs_grid;
static __device__ const uint32_t (&c_iq3s_grid)[512]     = iq3s_grid;
static __device__ const int8_t   (&c_kvalues_iq4nl)[16]  = kvalues_iq4nl;
static __device__ const int8_t   (&c_kvalues_mxfp4x2)[16] = kvalues_fp4;
static __device__ const uint8_t  (&c_ksigns_iq2xs)[128]  = ksigns_iq2xs;
static __device__ const uint8_t  (&c_kmask_iq2xs)[8]     = kmask_iq2xs;
static __device__ constexpr Iq1sGridAdapter c_iq1s_grid{};

#else

static constexpr const int8_t (&kvalues_mxfp4x2)[16] = kvalues_fp4;

#endif // defined(__CUDACC__) || defined(STRATA_USE_HIP)

} // namespace strata::nemochonk::iq
