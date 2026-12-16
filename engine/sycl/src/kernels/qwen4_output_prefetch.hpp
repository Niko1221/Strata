#pragma once

#include <cstddef>
#include <cstdint>
#include <sycl/sycl.hpp>
#include <sycl/ext/oneapi/experimental/prefetch.hpp>

namespace strata::kernels::qwen4_output {
// Resident GDN and QSA output projections share the same planar
// Q8 layout. The scale plane starts after the 4096 x 2048 codes.
inline constexpr size_t code_bytes = 4096 * 2048;

// The caller checks the cached panel's shape and scale offset. Each
// participating lane requests one line, spaced across the code plane.
template <size_t Lines>
inline void prefetch(const uint8_t* codes, size_t lane) {
    constexpr size_t stride = code_bytes / Lines;
    static_assert(stride % 64 == 0 && Lines * stride == code_bytes);
    namespace xp = sycl::ext::oneapi::experimental;
    if (lane < Lines)
        xp::prefetch(reinterpret_cast<const uint32_t*>(codes + lane * stride), size_t(1),
                     xp::properties{xp::prefetch_hint_L2});
}
} // namespace strata::kernels::qwen4_output
