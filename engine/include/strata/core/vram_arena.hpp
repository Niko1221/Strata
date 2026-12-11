// include/strata/core/vram_arena.hpp - contiguous 256-byte-aligned device arena planner & granule accounting.
//
// NVIDIA's CUDA driver backs individual `cudaMalloc` allocations >= 1 MiB with 2 MiB physical granules.
// Issuing one `cudaMalloc` per projection matrix (e.g., 230 main NativeDense matrices + 160 Q8_0 hyper-connection
// matrices of 2.125 MiB each + 10 DFlash2 KV rings of 2.016 MiB each) wastes >550 MiB of physical VRAM on
// Qwen4-35B-A3B. Packing immutable per-module device allocations into one contiguous 256-byte-aligned arena
// recovers that VRAM with zero numerical, kernel, or CUDA-Graph overhead.
#pragma once

#include <cstddef>
#include <cstdint>

namespace strata::core {

/// Physical backing granule of discrete CUDA drivers for allocations >= kCudaSmallAllocThreshold.
inline constexpr uint64_t kCudaAllocGranule = 2ull << 20;
inline constexpr uint64_t kCudaSmallAllocThreshold = 1ull << 20;

/// Conservative physical VRAM cost of a standalone `cudaMalloc(bytes)` call.
inline constexpr uint64_t cuda_granule_bytes(uint64_t bytes) noexcept {
    if (bytes == 0) return 0;
    return bytes < kCudaSmallAllocThreshold
               ? bytes
               : ((bytes + kCudaAllocGranule - 1) / kCudaAllocGranule) * kCudaAllocGranule;
}

/// Deterministic two-pass bump allocator for packing multiple device buffers into a single `cudaMalloc`.
/// Pass 1 calls `reserve()` to collect byte offsets and total size; Pass 2 calls `ptr_at<T>(base, offset)`
/// after the single `cudaMalloc(&base, total_bytes())` succeeds.
class ArenaPlanner {
public:
    static constexpr uint64_t kDefaultAlign = 256;

    /// Aligns the cursor up to `align` (must be a power of two >= 1), advances by `bytes`, and returns the offset.
    uint64_t reserve(uint64_t bytes, uint64_t align = kDefaultAlign) noexcept {
        if (align == 0) align = 1;
        const uint64_t off = (used_ + align - 1) & ~(align - 1);
        used_ = off + bytes;
        payload_ += bytes;
        if (bytes > 0) ++count_;
        return off;
    }

    uint64_t total_bytes() const noexcept { return used_; }
    uint64_t payload_bytes() const noexcept { return payload_; }
    uint64_t physical_bytes() const noexcept { return cuda_granule_bytes(used_); }
    size_t count() const noexcept { return count_; }

    template <typename T>
    static T* ptr_at(void* base, uint64_t offset) noexcept {
        return reinterpret_cast<T*>(static_cast<uint8_t*>(base) + offset);
    }

    template <typename T>
    static const T* ptr_at(const void* base, uint64_t offset) noexcept {
        return reinterpret_cast<const T*>(static_cast<const uint8_t*>(base) + offset);
    }

private:
    uint64_t used_ = 0;
    uint64_t payload_ = 0;
    size_t count_ = 0;
};

}  // namespace strata::core
