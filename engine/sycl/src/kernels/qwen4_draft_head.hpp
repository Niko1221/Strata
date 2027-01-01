#pragma once

#include <cstddef>
#include <cstdint>
#include <sycl/sycl.hpp>

namespace strata::kernels::qwen4_draft_head {

// A 128-way partition with eight finalists per partition. With a small vocabulary,
// or more than 1,024 words in one partition, keep the regular drafter head.
inline constexpr int partitions = 128, finalists = 1024, rows = 7, top = 16;
inline constexpr int width = 2048, blocks = width / 32;
constexpr bool supported(int64_t n) { return n >= 32768 && n <= 1024 * partitions; }
constexpr int padded(int n) { return (n + 127) & ~127; }
constexpr size_t bytes(int64_t n) {
    // Pack 32 coefficients and a half scale in ten bytes. Allow a further 384 bytes
    // per block of eight activation rows and a rectangular array of coarse scores.
    return supported(n) ? size_t(padded(int(n))) * (blocks * 10 + rows * sizeof(float)) + blocks * 384 : 0;
}
constexpr bool fits_bytes(size_t available, size_t required) {
    constexpr size_t reserve = size_t{512} << 20;
    return required && available >= reserve && available - reserve >= required;
}
constexpr bool fits(size_t available, int64_t n) {
    return fits_bytes(available, bytes(n));
}

// Borrow the resident Q6_K planes for preparation and final scoring. Their owner
// keeps them registered until the graphs using them have been destroyed.
struct Planes {
    const uint8_t *low, *high, *scales;
    const sycl::half* d;
    int n;
};
bool lookup(const void* weights, int n, sycl::queue& q, Planes& view);
void refine(sycl::queue& q, Planes view, const void* xq, const int32_t* indices, float* values);

bool prepare(sycl::queue& q, const void* weights, int n, uint8_t* storage);
bool project(sycl::queue& q, const void* weights, int n, uint8_t* storage, const void* xq, const int32_t* map,
             uint32_t* top_scratch, float* top_values, int32_t* top_tokens);

} // namespace strata::kernels::qwen4_draft_head
