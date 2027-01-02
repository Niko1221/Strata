// SPDX-License-Identifier: MIT
// include/strata/execution/compiled_backend.hpp - Single canonical mapping from
// build-time backend definitions to strata::execution::Backend.
//
// Replaces duplicated compile-time #if backend ladders across engine subsystems
// with one pure C++17 portable header (zero GPU runtime headers).
// Treats -DMACRO=0 as disabled while supporting empty -DMACRO and -DMACRO=1.
#pragma once

#include "strata/execution/numerical_contract.hpp"

#include <string_view>

#define STRATA_DETAIL_EXPAND(x) x
#define STRATA_DETAIL_SECOND(a, b, ...) b
#define STRATA_DETAIL_CHECK(...) STRATA_DETAIL_EXPAND(STRATA_DETAIL_SECOND(__VA_ARGS__, 1, 0))
#define STRATA_DETAIL_CAT(a, b) a##b
#define STRATA_DETAIL_IS_ZERO_0 ~, 0
#define STRATA_DETAIL_NONZERO_I(x) STRATA_DETAIL_CHECK(STRATA_DETAIL_CAT(STRATA_DETAIL_IS_ZERO_, x))
#define STRATA_DETAIL_NONZERO(x) STRATA_DETAIL_NONZERO_I(x)

namespace strata::execution {

// Canonical build-time backend identity. Build systems may define
// STRATA_COMPILED_BACKEND directly (e.g. strata::execution::Backend::cuda);
// otherwise legacy per-backend build macros resolve in one place here.
constexpr Backend compiled_backend() noexcept {
#if defined(STRATA_COMPILED_BACKEND)
    return STRATA_COMPILED_BACKEND;
#elif (defined(STRATA_GPU_METAL) && STRATA_DETAIL_NONZERO(STRATA_GPU_METAL)) || \
      (defined(STRATA_METAL) && STRATA_DETAIL_NONZERO(STRATA_METAL)) || \
      (defined(STRATA_GLIMMER_METAL) && STRATA_DETAIL_NONZERO(STRATA_GLIMMER_METAL))
    return Backend::metal;
#elif (defined(STRATA_USE_SYCL) && STRATA_DETAIL_NONZERO(STRATA_USE_SYCL)) || \
      (defined(DS4_BACKEND_SYCL) && STRATA_DETAIL_NONZERO(DS4_BACKEND_SYCL)) || \
      (defined(STRATA_GLIMMER_SYCL) && STRATA_DETAIL_NONZERO(STRATA_GLIMMER_SYCL)) || \
      (defined(SYCL_LANGUAGE_VERSION) && STRATA_DETAIL_NONZERO(SYCL_LANGUAGE_VERSION))
    return Backend::sycl;
#elif (defined(STRATA_USE_HIP) && STRATA_DETAIL_NONZERO(STRATA_USE_HIP)) || \
      (defined(STRATA_HIP_GFX906) && STRATA_DETAIL_NONZERO(STRATA_HIP_GFX906)) || \
      (defined(STRATA_GLIMMER_HIP) && STRATA_DETAIL_NONZERO(STRATA_GLIMMER_HIP)) || \
      (defined(__HIP_PLATFORM_AMD__) && STRATA_DETAIL_NONZERO(__HIP_PLATFORM_AMD__)) || \
      (defined(__HIPCC__) && STRATA_DETAIL_NONZERO(__HIPCC__))
    return Backend::hip;
#elif (defined(STRATA_ENABLE_CUDA) && STRATA_DETAIL_NONZERO(STRATA_ENABLE_CUDA)) || \
      (defined(STRATA_USE_CUDA) && STRATA_DETAIL_NONZERO(STRATA_USE_CUDA)) || \
      (defined(LING32_HAVE_CUDA) && STRATA_DETAIL_NONZERO(LING32_HAVE_CUDA)) || \
      (defined(CUDART_VERSION) && STRATA_DETAIL_NONZERO(CUDART_VERSION)) || \
      (defined(__CUDACC__) && STRATA_DETAIL_NONZERO(__CUDACC__))
    return Backend::cuda;
#else
    return Backend::cpu;
#endif
}

constexpr bool compiled_for(Backend backend) noexcept {
    return compiled_backend() == backend;
}

constexpr bool compiled_has_gpu() noexcept {
    return compiled_backend() != Backend::cpu;
}

constexpr std::string_view compiled_backend_name() noexcept {
    switch (compiled_backend()) {
    case Backend::cuda:  return "cuda";
    case Backend::hip:   return "hip";
    case Backend::metal: return "metal";
    case Backend::sycl:  return "sycl";
    case Backend::cpu:   return "cpu";
    }
    return "unknown";
}

} // namespace strata::execution

#undef STRATA_DETAIL_NONZERO
#undef STRATA_DETAIL_NONZERO_I
#undef STRATA_DETAIL_IS_ZERO_0
#undef STRATA_DETAIL_CAT
#undef STRATA_DETAIL_CHECK
#undef STRATA_DETAIL_SECOND
#undef STRATA_DETAIL_EXPAND
