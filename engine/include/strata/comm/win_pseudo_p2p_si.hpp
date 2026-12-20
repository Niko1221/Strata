// engine/include/strata/comm/win_pseudo_p2p_si.hpp
//
// Windows-native C++20 Pseudo-P2P (Peer-to-Peer) and Pseudo-SI (Single-Image /
// SLI-style Unified Multi-GPU Fabric) transport layer for heterogeneous WDDM GPUs
// (e.g., RTX 5060 Ti sm_120 16 GiB + RTX 3080 sm_86 10 GiB).
//
// Why this exists:
//   On Windows WDDM with mixed-architecture GPUs, hardware PCIe P2P
//   (cudaDeviceCanAccessPeer) is unavailable or unsafe across host bridges.
//   This module provides:
//     1. Win32 PCI_BUS_ID environment propagation (both CRT and Win32 blocks).
//     2. PseudoP2PChannel: chunk-pipelined async D2H -> H2D transfer over
//        portable page-locked staging rings (double-buffered CUDA Event sync,
//        zero CPU spin-wait) with a low-latency single-shot path for small
//        layer-split activation hand-offs (<= 64 KiB).
//     3. PseudoSIFabric: unified logical GPU view (Single-Image) that aggregates
//        usable VRAM across heterogeneous GPUs after per-card WDDM display
//        headroom, maps logical slots/layers deterministically to physical
//        (device, local_slot), and transparently routes cross-device transfers
//        through PseudoP2PChannel.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

#if defined(STRATA_ENABLE_CUDA_PSEUDO_P2P)
#include <cuda_runtime.h>
#endif

namespace strata::comm::win_p2p_si {

// -----------------------------------------------------------------------------
// Win32 native environment & memory helpers
// -----------------------------------------------------------------------------

/// Propagate PCI_BUS_ID ordering and visible GPU list to BOTH the CRT and Win32
/// process environment blocks before CUDA runtime initialization.
inline bool apply_win32_pci_bus_order(const char* visible_devices = nullptr) noexcept {
#if defined(_WIN32)
    bool ok = (_putenv_s("CUDA_DEVICE_ORDER", "PCI_BUS_ID") == 0);
    ok = (SetEnvironmentVariableA("CUDA_DEVICE_ORDER", "PCI_BUS_ID") != 0) && ok;
    if (visible_devices != nullptr && visible_devices[0] != '\0') {
        ok = (_putenv_s("CUDA_VISIBLE_DEVICES", visible_devices) == 0) && ok;
        ok = (SetEnvironmentVariableA("CUDA_VISIBLE_DEVICES", visible_devices) != 0) && ok;
    }
    return ok;
#else
    bool ok = (setenv("CUDA_DEVICE_ORDER", "PCI_BUS_ID", 1) == 0);
    if (visible_devices != nullptr && visible_devices[0] != '\0') {
        ok = (setenv("CUDA_VISIBLE_DEVICES", visible_devices, 1) == 0) && ok;
    }
    return ok;
#endif
}

struct HostMemoryInfo {
    uint64_t avail_phys_bytes = 0;
    uint64_t avail_pagefile_bytes = 0;
};

/// Query available physical RAM and commit headroom natively (Win32 / Linux).
inline HostMemoryInfo query_host_memory() noexcept {
    HostMemoryInfo info{};
#if defined(_WIN32)
    MEMORYSTATUSEX st{};
    st.dwLength = sizeof(st);
    if (GlobalMemoryStatusEx(&st) != 0) {
        info.avail_phys_bytes = static_cast<uint64_t>(st.ullAvailPhys);
        info.avail_pagefile_bytes = static_cast<uint64_t>(st.ullAvailPageFile);
    }
#elif defined(__linux__)
    std::FILE* f = std::fopen("/proc/meminfo", "r");
    if (f != nullptr) {
        char line[128];
        while (std::fgets(line, sizeof(line), f) != nullptr) {
            unsigned long long kb = 0;
            if (std::sscanf(line, "MemAvailable: %llu kB", &kb) == 1) {
                info.avail_phys_bytes = static_cast<uint64_t>(kb) * 1024ull;
                break;
            }
        }
        std::fclose(f);
    }
#endif
    return info;
}

// -----------------------------------------------------------------------------
// Device & transfer planning (CPU-testable, deterministic)
// -----------------------------------------------------------------------------

enum class TransferMode : uint8_t {
    SameDevice = 0,
    NativeHardwareP2P = 1,
    SingleShotPinned = 2,
    PipelinedHostRing = 3,
};

/// Describe the primary CUDA Tensor Core generation & precision capabilities for (major, minor).
inline const char* tensor_core_tier_name(int cc_major, int cc_minor) noexcept {
    if (cc_major == 12) return "Blackwell RTX mma.sync (INT8/FP8/BF16)";
    if (cc_major == 10 || cc_major == 11) return "Blackwell Tensor Cores";
    if (cc_major > 12) return "unclassified";
    if (cc_major == 9) return "Hopper 4th-gen wgmma (FP8/BF16/TF32)";
    if (cc_major == 8 && cc_minor >= 9) return "Ada 4th-gen mma.sync (FP8/BF16/TF32)";
    if (cc_major == 8) return "Ampere 3rd-gen mma.sync (BF16/TF32/FP16)";
    if (cc_major == 7 && cc_minor >= 5) return "Turing 2nd-gen mma.sync (FP16/INT8/INT4)";
    return "Legacy/SIMT";
}

struct DeviceDescriptor {
    int device_id = 0;
    int cc_major = 0;
    int cc_minor = 0;
    uint64_t total_vram_bytes = 0;
    uint64_t free_vram_bytes = 0;
    uint64_t wddm_reserve_bytes = 0;
    uint64_t l2_cache_bytes = 0;
    uint64_t persisting_l2_max_bytes = 0;
    double mem_bandwidth_gbps = 0.0;
    bool display_attached = false;
    bool tcc_driver = false;
    std::string name;
    std::string pci_bus_id;
    bool display_known = false;

    uint64_t usable_vram_bytes() const noexcept {
        return free_vram_bytes > wddm_reserve_bytes ? (free_vram_bytes - wddm_reserve_bytes) : 0;
    }
};

struct TransferPlan {
    TransferMode mode = TransferMode::PipelinedHostRing;
    size_t chunk_bytes = 0;
    size_t num_chunks = 0;
    size_t ring_depth = 1;
};

/// Default VRAM reserve: 1536 MiB on Windows WDDM display GPUs (prevents WDDM
/// shared-memory paging), 600 MiB on secondary WDDM GPUs, 256 MiB on TCC/Linux.
inline constexpr uint64_t kDisplayWddmReserveBytes = 1536ull << 20;
inline constexpr uint64_t kSecondaryWddmReserveBytes = 600ull << 20;
inline constexpr uint64_t kNonWddmReserveBytes = 256ull << 20;
inline constexpr size_t kSmallHandoffThresholdBytes = 64u << 10;  // 64 KiB
inline constexpr size_t kDefaultChunkBytes = 2u << 20;            // 2 MiB
inline constexpr size_t kDefaultRingDepth = 2u;

inline TransferPlan plan_transfer(
    int src_dev,
    int dst_dev,
    size_t bytes,
    bool hardware_p2p_safe,
    size_t chunk_bytes = kDefaultChunkBytes,
    size_t ring_depth = kDefaultRingDepth) noexcept {
    TransferPlan p{};
    if (bytes == 0) {
        p.mode = TransferMode::SameDevice;
        return p;
    }
    if (src_dev == dst_dev) {
        p.mode = TransferMode::SameDevice;
        p.chunk_bytes = bytes;
        p.num_chunks = 1;
        p.ring_depth = 1;
        return p;
    }
    if (hardware_p2p_safe) {
        p.mode = TransferMode::NativeHardwareP2P;
        p.chunk_bytes = bytes;
        p.num_chunks = 1;
        p.ring_depth = 1;
        return p;
    }
    if (bytes <= kSmallHandoffThresholdBytes || chunk_bytes == 0 || bytes <= chunk_bytes) {
        p.mode = TransferMode::SingleShotPinned;
        p.chunk_bytes = bytes;
        p.num_chunks = 1;
        p.ring_depth = 1;
        return p;
    }
    const size_t eff_chunk = std::max<size_t>(chunk_bytes, 64u << 10);
    p.mode = TransferMode::PipelinedHostRing;
    p.chunk_bytes = eff_chunk;
    p.num_chunks = (bytes + eff_chunk - 1u) / eff_chunk;
    p.ring_depth = std::max<size_t>(ring_depth, 2u);
    return p;
}

// -----------------------------------------------------------------------------
// Pseudo-SI (Single-Image) Unified Multi-GPU Slot & Layer Mapper
// -----------------------------------------------------------------------------

struct PhysicalLocation {
    int device_id = -1;
    uint64_t local_slot = 0;
};

struct DevicePartition {
    int device_id = 0;
    uint64_t slot_begin = 0;
    uint64_t slot_count = 0;
    uint64_t usable_vram_bytes = 0;
};

/// Unifies heterogeneous GPUs into a single contiguous logical slot space
/// proportional to each card's usable VRAM (after WDDM display headroom).
class PseudoSIFabric {
public:
    PseudoSIFabric() = default;

    /// Build a unified logical fabric for `total_slots` items of `slot_bytes` each.
    /// Returns the number of slots resident across all GPUs (<= total_slots).
    uint64_t init(const std::vector<DeviceDescriptor>& devices, uint64_t total_slots, uint64_t slot_bytes) {
        devices_ = devices;
        partitions_.clear();
        total_logical_slots_ = total_slots;
        slot_bytes_ = slot_bytes;
        resident_slots_ = 0;

        if (devices_.empty() || total_slots == 0 || slot_bytes == 0) {
            return 0;
        }

        uint64_t cursor = 0;
        for (const auto& dev : devices_) {
            const uint64_t usable = dev.usable_vram_bytes();
            const uint64_t cap = usable / slot_bytes;
            const uint64_t take = std::min<uint64_t>(cap, total_slots - cursor);
            DevicePartition part{};
            part.device_id = dev.device_id;
            part.slot_begin = cursor;
            part.slot_count = take;
            part.usable_vram_bytes = usable;
            partitions_.push_back(part);
            cursor += take;
        }
        resident_slots_ = cursor;
        return resident_slots_;
    }

    bool fully_resident() const noexcept { return resident_slots_ == total_logical_slots_ && total_logical_slots_ > 0; }
    uint64_t resident_slots() const noexcept { return resident_slots_; }
    uint64_t total_slots() const noexcept { return total_logical_slots_; }
    uint64_t total_usable_vram_bytes() const noexcept {
        uint64_t sum = 0;
        for (const auto& d : devices_) sum += d.usable_vram_bytes();
        return sum;
    }
    const std::vector<DevicePartition>& partitions() const noexcept { return partitions_; }
    const std::vector<DeviceDescriptor>& devices() const noexcept { return devices_; }

    /// Map a unified logical slot index to its physical (device_id, local_slot).
    /// Returns {-1, 0} if the slot spills outside GPU VRAM.
    PhysicalLocation locate(uint64_t logical_slot) const noexcept {
        for (const auto& p : partitions_) {
            if (logical_slot >= p.slot_begin && logical_slot < p.slot_begin + p.slot_count) {
                return PhysicalLocation{p.device_id, logical_slot - p.slot_begin};
            }
        }
        return PhysicalLocation{-1, 0};
    }

    /// Compute a contiguous layer split across GPUs proportional to usable VRAM.
    /// Returns per-device layer counts summing to `num_layers`.
    std::vector<int> plan_layer_split(int num_layers) const {
        std::vector<int> counts(devices_.size(), 0);
        if (devices_.empty() || num_layers <= 0) return counts;
        const uint64_t total = total_usable_vram_bytes();
        if (total == 0) {
            counts[0] = num_layers;
            return counts;
        }
        int assigned = 0;
        for (size_t i = 0; i < devices_.size(); ++i) {
            if (i + 1 == devices_.size()) {
                counts[i] = num_layers - assigned;
            } else {
                const double frac = static_cast<double>(devices_[i].usable_vram_bytes()) / static_cast<double>(total);
                int n = static_cast<int>(frac * static_cast<double>(num_layers) + 0.5);
                n = std::clamp(n, 0, num_layers - assigned);
                counts[i] = n;
                assigned += n;
            }
        }
        return counts;
    }

    /// Roofline bandwidth-aware layer split across heterogeneous GPUs:
    /// weights each GPU by sqrt(usable_vram_bytes * mem_bandwidth_gbps) so faster-VRAM GPUs
    /// (e.g. RTX 3080 760 GB/s vs RTX 5060 Ti 448 GB/s) absorb more bandwidth-bound MoE layers
    /// while staying within usable VRAM proportions.
    std::vector<int> plan_roofline_layer_split(int num_layers) const {
        std::vector<int> counts(devices_.size(), 0);
        if (devices_.empty() || num_layers <= 0) return counts;
        std::vector<double> weights(devices_.size(), 0.0);
        double wsum = 0.0;
        for (size_t i = 0; i < devices_.size(); ++i) {
            const double v = static_cast<double>(devices_[i].usable_vram_bytes());
            const double bw = devices_[i].mem_bandwidth_gbps > 1.0 ? devices_[i].mem_bandwidth_gbps : 1.0;
            weights[i] = v > 0.0 ? std::sqrt(v * bw) : 0.0;
            wsum += weights[i];
        }
        if (wsum <= 0.0) return plan_layer_split(num_layers);
        int assigned = 0;
        for (size_t i = 0; i < devices_.size(); ++i) {
            if (i + 1 == devices_.size()) {
                counts[i] = num_layers - assigned;
            } else {
                int n = static_cast<int>((weights[i] / wsum) * static_cast<double>(num_layers) + 0.5);
                n = std::clamp(n, 0, num_layers - assigned);
                counts[i] = n;
                assigned += n;
            }
        }
        return counts;
    }

private:
    std::vector<DeviceDescriptor> devices_;
    std::vector<DevicePartition> partitions_;
    uint64_t total_logical_slots_ = 0;
    uint64_t slot_bytes_ = 0;
    uint64_t resident_slots_ = 0;
};

// -----------------------------------------------------------------------------
// Generic chunk-pipelined Pseudo-P2P engine (works with both Mock and CUDA ops)
// -----------------------------------------------------------------------------

template <typename BackendOps>
inline bool execute_pseudo_p2p(
    BackendOps& ops,
    int src_dev,
    const void* src_ptr,
    int dst_dev,
    void* dst_ptr,
    size_t bytes,
    bool hardware_p2p_safe,
    size_t chunk_bytes = kDefaultChunkBytes,
    size_t ring_depth = kDefaultRingDepth) {
    if (bytes == 0) return true;
    const TransferPlan plan = plan_transfer(src_dev, dst_dev, bytes, hardware_p2p_safe, chunk_bytes, ring_depth);

    if (plan.mode == TransferMode::SameDevice) {
        return ops.copy_same_device(src_dev, dst_ptr, src_ptr, bytes);
    }
    if (plan.mode == TransferMode::NativeHardwareP2P) {
        return ops.copy_native_p2p(dst_dev, dst_ptr, src_dev, src_ptr, bytes);
    }

    const auto* src_bytes = static_cast<const uint8_t*>(src_ptr);
    auto* dst_bytes = static_cast<uint8_t*>(dst_ptr);
    const size_t slots = plan.ring_depth;

    for (size_t c = 0; c < plan.num_chunks; ++c) {
        const size_t offset = c * plan.chunk_bytes;
        const size_t len = std::min<size_t>(plan.chunk_bytes, bytes - offset);
        const size_t slot = c % slots;

        // If reusing a ring slot, ensure the destination GPU finished reading
        // the previous H2D from this slot before src overwrites it.
        if (c >= slots) {
            if (!ops.wait_h2d_on_src(src_dev, slot)) return false;
        }
        if (!ops.enqueue_d2h(src_dev, slot, src_bytes + offset, len)) return false;
        if (!ops.record_d2h_done(src_dev, slot)) return false;
        if (!ops.wait_d2h_on_dst(dst_dev, slot)) return false;
        if (!ops.enqueue_h2d(dst_dev, slot, dst_bytes + offset, len)) return false;
        if (!ops.record_h2d_done(dst_dev, slot)) return false;
    }
    return ops.finalize_dst(dst_dev);
}

// -----------------------------------------------------------------------------
// CUDA Runtime Implementation (enabled when STRATA_ENABLE_CUDA_PSEUDO_P2P=1)
// -----------------------------------------------------------------------------
#if defined(STRATA_ENABLE_CUDA_PSEUDO_P2P)

class CudaPseudoP2PChannel {
public:
    CudaPseudoP2PChannel(int src_dev, int dst_dev, size_t chunk_bytes = kDefaultChunkBytes, size_t ring_depth = kDefaultRingDepth)
        : src_dev_(src_dev),
          dst_dev_(dst_dev),
          chunk_bytes_(std::max<size_t>(chunk_bytes, 64u << 10)),
          ring_depth_(std::max<size_t>(ring_depth, 2u)) {}

    ~CudaPseudoP2PChannel() { destroy(); }

    CudaPseudoP2PChannel(const CudaPseudoP2PChannel&) = delete;
    CudaPseudoP2PChannel& operator=(const CudaPseudoP2PChannel&) = delete;

    bool init() {
        destroy();
        hw_p2p_safe_ = false;
        submitted_ = 0;
        if (src_dev_ == dst_dev_) return true;

        // Probe native hardware P2P only when native atomics are supported
        // (avoids Windows WDDM / PCIe host-bridge silent corruption).
        int can_ab = 0, can_ba = 0, atomic_ab = 0;
        if (cudaDeviceCanAccessPeer(&can_ab, src_dev_, dst_dev_) == cudaSuccess &&
            cudaDeviceCanAccessPeer(&can_ba, dst_dev_, src_dev_) == cudaSuccess &&
            can_ab != 0 && can_ba != 0 &&
            cudaDeviceGetP2PAttribute(&atomic_ab, cudaDevP2PAttrNativeAtomicSupported, src_dev_, dst_dev_) == cudaSuccess &&
            atomic_ab != 0) {
            hw_p2p_safe_ = true;
        }

        if (cudaSetDevice(src_dev_) != cudaSuccess) return false;
        if (cudaStreamCreateWithFlags(&src_stream_, cudaStreamNonBlocking) != cudaSuccess) return false;

        if (cudaSetDevice(dst_dev_) != cudaSuccess) return false;
        if (cudaStreamCreateWithFlags(&dst_stream_, cudaStreamNonBlocking) != cudaSuccess) return false;

        staging_.assign(ring_depth_, nullptr);
        d2h_events_.assign(ring_depth_, nullptr);
        h2d_events_.assign(ring_depth_, nullptr);

        for (size_t i = 0; i < ring_depth_; ++i) {
            // Portable pinned host buffer accessible by both CUDA contexts on Windows WDDM.
            if (cudaHostAlloc(&staging_[i], chunk_bytes_, cudaHostAllocPortable) != cudaSuccess) {
                destroy();
                return false;
            }
            if (cudaSetDevice(src_dev_) != cudaSuccess ||
                cudaEventCreateWithFlags(&d2h_events_[i], cudaEventDisableTiming) != cudaSuccess) {
                destroy();
                return false;
            }
            if (cudaSetDevice(dst_dev_) != cudaSuccess ||
                cudaEventCreateWithFlags(&h2d_events_[i], cudaEventDisableTiming) != cudaSuccess) {
                destroy();
                return false;
            }
        }
        ready_ = true;
        return true;
    }

    void destroy() noexcept {
        // The caller can release a channel with a final async relay in flight.
        for (auto e : d2h_events_) if (e) cudaEventSynchronize(e);
        for (auto e : h2d_events_) if (e) cudaEventSynchronize(e);
        for (auto& e : d2h_events_) {
            if (e != nullptr) {
                cudaSetDevice(src_dev_);
                cudaEventDestroy(e);
            }
        }
        for (auto& e : h2d_events_) {
            if (e != nullptr) {
                cudaSetDevice(dst_dev_);
                cudaEventDestroy(e);
            }
        }
        for (auto& p : staging_) {
            if (p != nullptr) cudaFreeHost(p);
        }
        d2h_events_.clear();
        h2d_events_.clear();
        staging_.clear();
        if (src_stream_ != nullptr) {
            cudaSetDevice(src_dev_);
            cudaStreamDestroy(src_stream_);
            src_stream_ = nullptr;
        }
        if (dst_stream_ != nullptr) {
            cudaSetDevice(dst_dev_);
            cudaStreamDestroy(dst_stream_);
            dst_stream_ = nullptr;
        }
        ready_ = false;
    }

    bool copy_sync(void* dst_ptr, const void* src_ptr, size_t bytes) {
        if (!ready_ && src_dev_ != dst_dev_) return false;
        return execute_pseudo_p2p(*this, src_dev_, src_ptr, dst_dev_, dst_ptr, bytes, hw_p2p_safe_, chunk_bytes_, ring_depth_);
    }

    // Transfer one hidden state without synchronizing the CPU. The caller
    // enqueues the producer first and must enqueue the consumer on dst_stream
    // before reusing dst. A slot cannot be refilled until its last H2D ends.
    // Serial submissions only. Use a separate channel for copy_sync.
    cudaError_t relay_async(void* dst, const void* src, size_t bytes,
                            cudaStream_t src_stream, cudaStream_t dst_stream) {
        if (!ready_ || !dst || !src || !bytes || bytes > chunk_bytes_)
            return cudaErrorInvalidValue;
        const size_t slot = submitted_ % ring_depth_;
        int previous = -1;
        auto status = cudaGetDevice(&previous);
        if (status != cudaSuccess) return status;
        if (previous != src_dev_) status = cudaSetDevice(src_dev_);
        if (status == cudaSuccess && submitted_ >= ring_depth_)
            status = cudaStreamWaitEvent(src_stream, h2d_events_[slot], 0);
        if (status == cudaSuccess)
            status = cudaMemcpyAsync(staging_[slot], src, bytes, cudaMemcpyDeviceToHost, src_stream);
        if (status == cudaSuccess) status = cudaEventRecord(d2h_events_[slot], src_stream);
        if (status == cudaSuccess) status = cudaSetDevice(dst_dev_);
        if (status == cudaSuccess) status = cudaStreamWaitEvent(dst_stream, d2h_events_[slot], 0);
        if (status == cudaSuccess)
            status = cudaMemcpyAsync(dst, staging_[slot], bytes, cudaMemcpyHostToDevice, dst_stream);
        if (status == cudaSuccess) status = cudaEventRecord(h2d_events_[slot], dst_stream);
        const auto restore = cudaSetDevice(previous);
        if (status != cudaSuccess) {
            // If a copy succeeded and its event failed, drain the borrowed
            // streams before any error path can free the staging buffers.
            cudaSetDevice(src_dev_);
            cudaStreamSynchronize(src_stream);
            cudaSetDevice(dst_dev_);
            cudaStreamSynchronize(dst_stream);
            cudaSetDevice(previous);
            ready_ = false;
            return status;
        }
        ++submitted_;
        return restore;
    }

    bool hardware_p2p_safe() const noexcept { return hw_p2p_safe_; }

    // BackendOps callbacks used by execute_pseudo_p2p
    bool copy_same_device(int dev, void* dst, const void* src, size_t bytes) {
        if (cudaSetDevice(dev) != cudaSuccess) return false;
        return cudaMemcpy(dst, src, bytes, cudaMemcpyDeviceToDevice) == cudaSuccess;
    }
    bool copy_native_p2p(int dst_dev, void* dst, int src_dev, const void* src, size_t bytes) {
        return cudaMemcpyPeerAsync(dst, dst_dev, src, src_dev, bytes, dst_stream_) == cudaSuccess &&
               cudaStreamSynchronize(dst_stream_) == cudaSuccess;
    }
    bool wait_h2d_on_src(int src_dev, size_t slot) {
        return cudaSetDevice(src_dev) == cudaSuccess &&
               cudaStreamWaitEvent(src_stream_, h2d_events_[slot], 0) == cudaSuccess;
    }
    bool enqueue_d2h(int src_dev, size_t slot, const uint8_t* src, size_t len) {
        return cudaSetDevice(src_dev) == cudaSuccess &&
               cudaMemcpyAsync(staging_[slot], src, len, cudaMemcpyDeviceToHost, src_stream_) == cudaSuccess;
    }
    bool record_d2h_done(int src_dev, size_t slot) {
        return cudaSetDevice(src_dev) == cudaSuccess &&
               cudaEventRecord(d2h_events_[slot], src_stream_) == cudaSuccess;
    }
    bool wait_d2h_on_dst(int dst_dev, size_t slot) {
        return cudaSetDevice(dst_dev) == cudaSuccess &&
               cudaStreamWaitEvent(dst_stream_, d2h_events_[slot], 0) == cudaSuccess;
    }
    bool enqueue_h2d(int dst_dev, size_t slot, uint8_t* dst, size_t len) {
        return cudaSetDevice(dst_dev) == cudaSuccess &&
               cudaMemcpyAsync(dst, staging_[slot], len, cudaMemcpyHostToDevice, dst_stream_) == cudaSuccess;
    }
    bool record_h2d_done(int dst_dev, size_t slot) {
        return cudaSetDevice(dst_dev) == cudaSuccess &&
               cudaEventRecord(h2d_events_[slot], dst_stream_) == cudaSuccess;
    }
    bool finalize_dst(int dst_dev) {
        return cudaSetDevice(dst_dev) == cudaSuccess &&
               cudaStreamSynchronize(dst_stream_) == cudaSuccess;
    }

private:
    int src_dev_ = 0;
    int dst_dev_ = 0;
    size_t chunk_bytes_ = kDefaultChunkBytes;
    size_t ring_depth_ = kDefaultRingDepth;
    size_t submitted_ = 0;
    bool hw_p2p_safe_ = false;
    bool ready_ = false;
    cudaStream_t src_stream_ = nullptr;
    cudaStream_t dst_stream_ = nullptr;
    std::vector<void*> staging_;
    std::vector<cudaEvent_t> d2h_events_;
    std::vector<cudaEvent_t> h2d_events_;
};

// -----------------------------------------------------------------------------
// Pseudo-PCIe 4.0 Wire Compression Codec (2.0x BF16 / 3.76x Q8 effective BW)
// -----------------------------------------------------------------------------
// Physical PCIe 3.0 links (8 GT/s: ~7.88 GB/s x8, ~3.94 GB/s x4) cannot raise
// electrical link clocks in software, but halving wire payload via lossless-range
// BF16 (2:1) or block-scaled Q8 (3.76:1) overlapped with full-duplex dual-DMA
// staging can reduce traffic. BF16 and Q8 can change FP32 values.

enum class WireCompressionMode : uint8_t {
    None = 0,          // 1.0x wire (raw FP32/FP16)
    BF16HalfWire = 1,  // 2.0x effective BW (FP32 -> BF16 round-to-nearest-even)
    Q8QuarterWire = 2, // ~3.76x effective BW (FP32 -> 32-elem block FP16-scale + int8)
};

struct PseudoPCIe4Metrics {
    WireCompressionMode mode = WireCompressionMode::BF16HalfWire;
    size_t logical_bytes = 0;
    size_t wire_bytes = 0;
    double effective_multiplier = 1.0;
};

inline PseudoPCIe4Metrics plan_pseudo_pcie4_wire(size_t num_floats, WireCompressionMode mode) noexcept {
    PseudoPCIe4Metrics m{};
    m.mode = mode;
    m.logical_bytes = num_floats * sizeof(float);
    if (num_floats == 0) {
        m.wire_bytes = 0;
        m.effective_multiplier = 1.0;
        return m;
    }
    if (mode == WireCompressionMode::BF16HalfWire) {
        m.wire_bytes = num_floats * sizeof(uint16_t);
        m.effective_multiplier = 2.0;
    } else if (mode == WireCompressionMode::Q8QuarterWire) {
        const size_t blocks = (num_floats + 31u) / 32u;
        m.wire_bytes = blocks * (sizeof(float) + 32u);
        m.effective_multiplier = static_cast<double>(m.logical_bytes) / static_cast<double>(m.wire_bytes);
    } else {
        m.wire_bytes = m.logical_bytes;
        m.effective_multiplier = 1.0;
    }
    return m;
}

/// Memory-safe, IEEE-754 round-to-nearest-even FP32 -> BF16 wire packer (2.0x PCIe 3->4 effective BW).
inline bool pack_fp32_to_bf16_wire(const float* src, size_t count, uint16_t* dst, size_t dst_cap) noexcept {
    if (count == 0) return true;
    if (src == nullptr || dst == nullptr || dst_cap < count) return false;
    for (size_t i = 0; i < count; ++i) {
        uint32_t bits = 0;
        std::memcpy(&bits, &src[i], sizeof(bits));
        if ((bits & 0x7F800000u) == 0x7F800000u && (bits & 0x007FFFFFu) != 0u) {
            dst[i] = static_cast<uint16_t>((bits >> 16) | 0x0040u);  // quiet NaN preservation
        } else {
            const uint32_t lsb = (bits >> 16) & 1u;
            const uint32_t rounded = bits + 0x7FFFu + lsb;
            dst[i] = static_cast<uint16_t>(rounded >> 16);
        }
    }
    return true;
}

/// Memory-safe BF16 -> FP32 wire unpacker.
inline bool unpack_bf16_to_fp32_wire(const uint16_t* src, size_t count, float* dst, size_t dst_cap) noexcept {
    if (count == 0) return true;
    if (src == nullptr || dst == nullptr || dst_cap < count) return false;
    for (size_t i = 0; i < count; ++i) {
        const uint32_t bits = static_cast<uint32_t>(src[i]) << 16;
        std::memcpy(&dst[i], &bits, sizeof(bits));
    }
    return true;
}

/// Configure the CUDA 13.5 stream-ordered default memory pool (cudaMemPool_t) so
/// transient scratch buffers stay pooled without triggering WDDM/OS VidMm stalls.
inline bool tune_cuda135_mempool(int dev) noexcept {
    int supported = 0;
    if (cudaDeviceGetAttribute(&supported, cudaDevAttrMemoryPoolsSupported, dev) != cudaSuccess || !supported) {
        (void) cudaGetLastError();
        return false;
    }
    cudaMemPool_t pool = nullptr;
    if (cudaDeviceGetDefaultMemPool(&pool, dev) != cudaSuccess || pool == nullptr) {
        (void) cudaGetLastError();
        return false;
    }
    uint64_t threshold = UINT64_MAX;
    if (cudaMemPoolSetAttribute(pool, cudaMemPoolAttrReleaseThreshold, &threshold) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    return true;
}

/// Pin a hot activation / KV / shared-expert window in L2 persisting cache (CC >= 8.0).
inline bool pin_l2_access_window(cudaStream_t stream, void* ptr, size_t num_bytes, float hit_ratio = 0.75f) noexcept {
    if (stream == nullptr || ptr == nullptr || num_bytes == 0) return false;
    cudaStreamAttrValue attr{};
    attr.accessPolicyWindow.base_ptr = ptr;
    attr.accessPolicyWindow.num_bytes = num_bytes;
    attr.accessPolicyWindow.hitRatio = hit_ratio;
    attr.accessPolicyWindow.hitProp = cudaAccessPropertyPersisting;
    attr.accessPolicyWindow.missProp = cudaAccessPropertyStreaming;
    if (cudaStreamSetAttribute(stream, cudaStreamAttributeAccessPolicyWindow, &attr) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    return true;
}

/// Query CUDA runtime & driver versions + CUDA 13.5 feature flags (MemPool, Green Contexts).
struct Cuda135Capabilities {
    int runtime_version = 0;
    int driver_version = 0;
    bool mempool_supported = false;
    bool green_ctx_runtime_api = false;
};

inline Cuda135Capabilities query_cuda135_capabilities(int dev = 0) noexcept {
    Cuda135Capabilities caps{};
    (void) cudaRuntimeGetVersion(&caps.runtime_version);
    (void) cudaDriverGetVersion(&caps.driver_version);
    int mp = 0;
    if (cudaDeviceGetAttribute(&mp, cudaDevAttrMemoryPoolsSupported, dev) == cudaSuccess) {
        caps.mempool_supported = (mp != 0);
    } else {
        (void) cudaGetLastError();
    }
#if defined(CUDART_VERSION) && CUDART_VERSION >= 13010
    caps.green_ctx_runtime_api = (caps.runtime_version >= 13010 && caps.driver_version >= 13010);
#endif
    return caps;
}

#if defined(_WIN32)
// CUDA and NVML need not agree on ordinals. Use the driver's PCI mapping.
// The optional NVML DLL is opened only from Windows' system directory.
class DisplayProbe {
    using Init = int (*)();
    using ByPci = int (*)(const char*, void**);
    using Active = int (*)(void*, unsigned*);
    HMODULE dll_ = nullptr;
    Init shutdown_ = nullptr;
    ByPci by_pci_ = nullptr;
    Active active_ = nullptr;
public:
    DisplayProbe() noexcept {
        dll_ = LoadLibraryExW(L"nvml.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
        if (!dll_) return;
        auto init = reinterpret_cast<Init>(GetProcAddress(dll_, "nvmlInit_v2"));
        auto stop = reinterpret_cast<Init>(GetProcAddress(dll_, "nvmlShutdown"));
        by_pci_ = reinterpret_cast<ByPci>(GetProcAddress(dll_, "nvmlDeviceGetHandleByPciBusId_v2"));
        active_ = reinterpret_cast<Active>(GetProcAddress(dll_, "nvmlDeviceGetDisplayActive"));
        if (init && stop && by_pci_ && active_ && init() == 0) shutdown_ = stop;
    }
    DisplayProbe(const DisplayProbe&) = delete;
    DisplayProbe& operator=(const DisplayProbe&) = delete;
    ~DisplayProbe() {
        if (shutdown_) shutdown_();
        if (dll_) FreeLibrary(dll_);
    }
    bool query(const std::string& pci, bool& active) const noexcept {
        void* handle = nullptr;
        unsigned value = 0;
        if (!shutdown_ || pci.empty() || by_pci_(pci.c_str(), &handle) || !handle ||
            active_(handle, &value) || value > 1) return false;
        active = value != 0;
        return true;
    }
};
#endif

inline double cuda_memory_bandwidth_gbps(int device) {
    int mem_khz = 0, bus_bits = 0;
    if (cudaDeviceGetAttribute(&mem_khz, cudaDevAttrMemoryClockRate, device) != cudaSuccess ||
        cudaDeviceGetAttribute(&bus_bits, cudaDevAttrGlobalMemoryBusWidth, device) != cudaSuccess) {
        (void)cudaGetLastError();
        return 0.0;
    }
    if (mem_khz <= 0 || bus_bits <= 0) return 0.0;
    return 2.0 * static_cast<double>(mem_khz) * 1e3 * (static_cast<double>(bus_bits) / 8.0) / 1e9;
}

// Respect CUDA_VISIBLE_DEVICES and any explicit order. Device discovery
// must not switch the caller's current device to the last card visited.
inline std::vector<DeviceDescriptor> discover_cuda_devices() {
    std::vector<DeviceDescriptor> out;
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0) return out;
    struct RestoreDevice {
        int id = -1;
        ~RestoreDevice() { if (id >= 0) (void) cudaSetDevice(id); }
    } restore;
    if (cudaGetDevice(&restore.id) != cudaSuccess) return out;
#if defined(_WIN32)
    DisplayProbe displays;
#endif
    for (int i = 0; i < count; ++i) {
        cudaDeviceProp prop{};
        if (cudaGetDeviceProperties(&prop, i) != cudaSuccess) continue;
        size_t free_b = 0, total_b = 0;
        if (cudaSetDevice(i) == cudaSuccess) {
            cudaMemGetInfo(&free_b, &total_b);
        }
        DeviceDescriptor d{};
        d.device_id = i;
        char bus[32]{};
        if (cudaDeviceGetPCIBusId(bus, sizeof(bus), i) == cudaSuccess) d.pci_bus_id = bus;
        else (void) cudaGetLastError();
        d.cc_major = prop.major;
        d.cc_minor = prop.minor;
        d.total_vram_bytes = total_b > 0 ? static_cast<uint64_t>(total_b) : static_cast<uint64_t>(prop.totalGlobalMem);
        d.free_vram_bytes = static_cast<uint64_t>(free_b);
        d.tcc_driver = (prop.tccDriver != 0);
#if defined(_WIN32)
        d.display_known = !d.tcc_driver && displays.query(d.pci_bus_id, d.display_attached);
        // An unknown display must not be treated as an idle secondary card.
        d.wddm_reserve_bytes = d.tcc_driver ? kNonWddmReserveBytes :
            (d.display_known && !d.display_attached ? kSecondaryWddmReserveBytes : kDisplayWddmReserveBytes);
#else
        d.display_attached = false;
        d.wddm_reserve_bytes = kNonWddmReserveBytes;
#endif
        d.l2_cache_bytes = prop.l2CacheSize > 0 ? static_cast<uint64_t>(prop.l2CacheSize) : 0ull;
        d.persisting_l2_max_bytes = (prop.major >= 8 && prop.persistingL2CacheMaxSize > 0)
            ? static_cast<uint64_t>(prop.persistingL2CacheMaxSize)
            : 0ull;
        d.mem_bandwidth_gbps = cuda_memory_bandwidth_gbps(i);
        d.name = prop.name;
        out.push_back(std::move(d));
    }
    return out;
}

#endif  // STRATA_ENABLE_CUDA_PSEUDO_P2P

}  // namespace strata::comm::win_p2p_si
