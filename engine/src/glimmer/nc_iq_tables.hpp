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

#if defined(__CUDACC__) || defined(STRATA_USE_HIP)

namespace dev {
#include "strata/quant/strata-quant-common.h"
} // namespace dev

// Expand strata-quant-common.h's packed 32-bit iq1s_grid_gpu entry (8 nibbles
// storing value + 1 in {-1, 0, 1}, with bytes 0..3 in the low nibbles and
// bytes 4..7 in the high nibbles of the 4 bytes) back to the 8 signed-byte
// uint64_t layout expected by glimmer kernels.
namespace {
struct Iq1sGridAdapter {
    __device__ __forceinline__ uint2 load_u2(uint32_t idx) const {
#if defined(__CUDA_ARCH__)
        const uint32_t g = __ldg(&dev::iq1s_grid_gpu[idx]);
        const uint32_t lo = __vsub4(g & 0x0F0F0F0Fu, 0x01010101u);
        const uint32_t hi = __vsub4((g >> 4) & 0x0F0F0F0Fu, 0x01010101u);
        return make_uint2(lo, hi);
#else
        const uint32_t g = dev::iq1s_grid_gpu[idx];
        uint32_t lo = 0, hi = 0;
        for (int k = 0; k < 4; ++k) {
            const uint32_t b0 = static_cast<uint8_t>(((g >> (8 * k)) & 0xFu) - 1u);
            const uint32_t b1 = static_cast<uint8_t>(((g >> (8 * k + 4)) & 0xFu) - 1u);
            lo |= (b0 << (8 * k));
            hi |= (b1 << (8 * k));
        }
        return make_uint2(lo, hi);
#endif
    }
    __device__ __forceinline__ uint32_t half_word(uint32_t idx, int half_w) const {
#if defined(__CUDA_ARCH__)
        const uint32_t g = __ldg(&dev::iq1s_grid_gpu[idx]);
        return __vsub4((half_w ? (g >> 4) : g) & 0x0F0F0F0Fu, 0x01010101u);
#else
        const uint2 u = load_u2(idx);
        return half_w ? u.y : u.x;
#endif
    }
    __device__ __forceinline__ uint64_t operator[](uint32_t idx) const {
        const uint2 u = load_u2(idx);
        return static_cast<uint64_t>(u.x) | (static_cast<uint64_t>(u.y) << 32);
    }
};
} // namespace

static __device__ const uint64_t (&c_iq2xxs_grid)[256]   = dev::iq2xxs_grid;
static __device__ const uint64_t (&c_iq2xs_grid)[512]    = dev::iq2xs_grid;
static __device__ const uint64_t (&c_iq2s_grid)[1024]    = dev::iq2s_grid;
static __device__ const uint32_t (&c_iq3xxs_grid)[256]   = dev::iq3xxs_grid;
static __device__ const uint32_t (&c_iq3s_grid)[512]     = dev::iq3s_grid;
static __device__ const int8_t   (&c_kvalues_iq4nl)[16]  = dev::kvalues_iq4nl;
static __device__ const int8_t   (&c_kvalues_mxfp4x2)[16] = dev::kvalues_fp4;
static __device__ const uint8_t  (&c_ksigns_iq2xs)[128]  = dev::ksigns_iq2xs;
static __device__ const uint8_t  (&c_kmask_iq2xs)[8]     = dev::kmask_iq2xs;
static __device__ constexpr Iq1sGridAdapter c_iq1s_grid{};

// Host-side accessors for .cu translation units that also invoke host dequant
// (backed by the single strata-quant-common.h copy compiled in glimmer_cpu_ffn_base.cpp).
extern const uint64_t* const g_host_iq1s_grid;
extern const uint64_t* const g_host_iq2xxs_grid;
extern const uint64_t* const g_host_iq2xs_grid;
extern const uint64_t* const g_host_iq2s_grid;
extern const uint32_t* const g_host_iq3xxs_grid;
extern const uint32_t* const g_host_iq3s_grid;
extern const int8_t*   const g_host_kvalues_iq4nl;
extern const int8_t*   const g_host_kvalues_mxfp4x2;
extern const uint8_t*  const g_host_ksigns_iq2xs;
extern const uint8_t*  const g_host_kmask_iq2xs;

static const uint64_t* const& iq1s_grid       = g_host_iq1s_grid;
static const uint64_t* const& iq2xxs_grid     = g_host_iq2xxs_grid;
static const uint64_t* const& iq2xs_grid      = g_host_iq2xs_grid;
static const uint64_t* const& iq2s_grid       = g_host_iq2s_grid;
static const uint32_t* const& iq3xxs_grid     = g_host_iq3xxs_grid;
static const uint32_t* const& iq3s_grid       = g_host_iq3s_grid;
static const int8_t*   const& kvalues_iq4nl   = g_host_kvalues_iq4nl;
static const int8_t*   const& kvalues_mxfp4x2 = g_host_kvalues_mxfp4x2;
static const uint8_t*  const& ksigns_iq2xs    = g_host_ksigns_iq2xs;
static const uint8_t*  const& kmask_iq2xs     = g_host_kmask_iq2xs;

#else

#include "strata/quant/strata-quant-common.h"

static constexpr const int8_t (&kvalues_mxfp4x2)[16] = kvalues_fp4;

#endif // defined(__CUDACC__) || defined(STRATA_USE_HIP)

} // namespace strata::nemochonk::iq
