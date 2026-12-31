// Device selection, device guard and per-device memory budget for the Hy4-Flash GGUF engine (header only).
//
// The engine runs on ONE device today: the one that is current when `hy4_flash::run` starts. These helpers are the seam
// for choosing another device (`--hy4-device N` / STRATA_HY4_FLASH_DEVICE) and for later using a second one. With no
// option set nothing here calls cudaSetDevice, so single-GPU behaviour is exactly what it was.
#pragma once

#include <cuda_runtime.h>

#include <atomic>
#include <cstddef>
#if defined(__linux__)
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#endif

namespace strata::hy4_flash::own {

constexpr int kMaxDevices = 32;

namespace detail {
inline std::atomic<int>& selected_slot() {
    static std::atomic<int> v{-1};
    return v;
}
inline std::atomic<int>& peer_slot() {
    static std::atomic<int> v{-1};
    return v;
}
}  // namespace detail

/// The device the engine was told to run on (-1: not told; use whatever is current).
inline int selected_device() { return detail::selected_slot().load(); }
inline void set_selected_device(int device) { detail::selected_slot().store(device); }

/// A second device the engine may later hold experts on (-1: none). Setting it only records the number.
inline int peer_device() { return detail::peer_slot().load(); }
inline void set_peer_device(int device) { detail::peer_slot().store(device); }

/// The device engine work belongs to: the selected one, else the current one. Threads the engine starts take their device from here
/// (never from "0" or from whatever the new thread happens to have).
inline int engine_device() {
    const int s = selected_device();
    if (s >= 0) return s;
    int c = 0;
    cudaGetDevice(&c);
    return c;
}

/// Make `device` current for the scope, put the previous one back at the end. cudaSetDevice is only called when it changes anything.
class DeviceGuard {
public:
    explicit DeviceGuard(int device) {
        if (cudaGetDevice(&prev_) != cudaSuccess) {
            cudaGetLastError();
            prev_ = -1;
            return;
        }
        if (device >= 0 && device != prev_ && cudaSetDevice(device) == cudaSuccess) changed_ = true;
        else if (device >= 0 && device != prev_) cudaGetLastError();
    }
    ~DeviceGuard() {
        if (changed_) cudaSetDevice(prev_);
    }
    DeviceGuard(const DeviceGuard&) = delete;
    DeviceGuard& operator=(const DeviceGuard&) = delete;
    bool switched() const { return changed_; }

private:
    int prev_ = -1;
    bool changed_ = false;
};

#if defined(__linux__)
/// On Linux integrated/UMA devices (e.g. DGX Spark GB10), cudaMemGetInfo() reports MemFree rather than
/// MemAvailable, ignoring clean reclaimable OS page cache right after reading large GGUF files.
inline std::size_t linux_uma_available_bytes() {
    std::size_t avail = 0;
    {
        std::ifstream mi("/proc/meminfo");
        std::string k, unit;
        unsigned long long v = 0;
        while (mi >> k >> v >> unit) {
            if (k == "MemAvailable:") {
                avail = static_cast<std::size_t>(v) * 1024u;
                break;
            }
        }
    }
    auto read_u64 = [](const char* path, std::uint64_t& out) -> bool {
        std::ifstream f(path);
        std::string s;
        if (!(f >> s) || s == "max") return false;
        char* end = nullptr;
        unsigned long long v = std::strtoull(s.c_str(), &end, 10);
        if (!end || *end != '\0') return false;
        out = static_cast<std::uint64_t>(v);
        return true;
    };
    std::uint64_t lim = 0, cur = 0;
    const bool cg_v2 = read_u64("/sys/fs/cgroup/memory.max", lim) &&
                       read_u64("/sys/fs/cgroup/memory.current", cur);
    const bool cg_v1 = !cg_v2 &&
                       read_u64("/sys/fs/cgroup/memory/memory.limit_in_bytes", lim) &&
                       read_u64("/sys/fs/cgroup/memory/memory.usage_in_bytes", cur);
    if ((cg_v2 || cg_v1) && lim > 0 && lim < (1ull << 60)) {
        std::uint64_t reclaimable = 0;
        std::ifstream st(cg_v2 ? "/sys/fs/cgroup/memory.stat" : "/sys/fs/cgroup/memory/memory.stat");
        std::string k;
        std::uint64_t v = 0;
        while (st >> k >> v) {
            if (cg_v2) {
                if (k == "inactive_file" || k == "file") reclaimable = std::max(reclaimable, v);
            } else {
                if (k == "total_cache" || k == "cache" || k == "total_inactive_file" || k == "inactive_file")
                    reclaimable = std::max(reclaimable, v);
            }
        }
        const std::uint64_t eff_used = cur > reclaimable ? (cur - reclaimable) : 0;
        const std::uint64_t cg_avail = lim > eff_used ? (lim - eff_used) : 0;
        if (avail == 0 || cg_avail < avail) avail = static_cast<std::size_t>(cg_avail);
    }
    constexpr std::size_t kUmaOsReserve = std::size_t(2) << 30;
    return avail > kUmaOsReserve ? (avail - kUmaOsReserve) : 0;
}
#endif

/// cudaMemGetInfo for a device (default: the engine's), without leaving the device changed.
/// On Linux integrated/UMA devices (e.g. DGX Spark GB10), lifts MemFree up to reclaimable MemAvailable.
inline cudaError_t mem_info(std::size_t* free_b, std::size_t* total_b, int device = -1) {
    const int target = device >= 0 ? device : engine_device();
    DeviceGuard g(target);
    const cudaError_t rc = cudaMemGetInfo(free_b, total_b);
#if defined(__linux__)
    if (rc == cudaSuccess && free_b != nullptr && total_b != nullptr && *total_b > 0) {
        int integrated = 0;
        if (cudaDeviceGetAttribute(&integrated, cudaDevAttrIntegrated, target) == cudaSuccess && integrated != 0) {
            const std::size_t avail = linux_uma_available_bytes();
            if (avail > *free_b) *free_b = std::min(avail, *total_b);
        } else {
            cudaGetLastError();
        }
    }
#endif
    return rc;
}

/// What one device can give the engine: free and total as the driver reports them, minus a reserve the engine keeps back.
struct DeviceBudget {
    int device = 0;
    std::size_t free_b = 0, total_b = 0, reserve_b = 0;
    std::size_t usable() const { return free_b > reserve_b ? free_b - reserve_b : 0; }
};

/// Filled under a DeviceGuard. `reserve_b` is the caller's: the primary device keeps its own (the engine's default stays what it was);
/// a peer takes `peer_reserve_bytes`.
inline DeviceBudget device_budget(int device, std::size_t reserve_b) {
    DeviceBudget b;
    b.device = device;
    b.reserve_b = reserve_b;
    if (mem_info(&b.free_b, &b.total_b, device) != cudaSuccess) {
        cudaGetLastError();
        b.free_b = b.total_b = 0;
    }
    return b;
}

/// The reserve of a peer device: the larger of `reserve_mib` and 128 MiB.
inline std::size_t peer_reserve_bytes(std::size_t reserve_mib) { return (reserve_mib < 128 ? std::size_t(128) : reserve_mib) << 20; }

/// A device attribute of the CURRENT device, cached per device (a process-wide `static` would keep the first device's value for every device).
/// Returns `fallback` when the query fails.
inline int cached_attribute(cudaDeviceAttr attr, int fallback) {
    static std::atomic<int> cache[kMaxDevices][2];   // [device][0 SM count, 1 compute major]; 0 = not read yet
    int dev = 0;
    int slot = attr == cudaDevAttrMultiProcessorCount ? 0 : (attr == cudaDevAttrComputeCapabilityMajor ? 1 : -1);
    if (cudaGetDevice(&dev) != cudaSuccess) {
        cudaGetLastError();
        return fallback;
    }
    int v = 0;
    if (slot >= 0 && dev >= 0 && dev < kMaxDevices) {
        v = cache[dev][slot].load(std::memory_order_relaxed);
        if (v != 0) return v;
    }
    if (cudaDeviceGetAttribute(&v, attr, dev) != cudaSuccess || v <= 0) {
        cudaGetLastError();
        return fallback;
    }
    if (slot >= 0 && dev >= 0 && dev < kMaxDevices) cache[dev][slot].store(v, std::memory_order_relaxed);
    return v;
}
/// Multiprocessor count of the current device (1 when it cannot be read).
inline int sm_count() { return cached_attribute(cudaDevAttrMultiProcessorCount, 1); }
/// Major compute capability of the current device (0 when it cannot be read).
inline int compute_major() { return cached_attribute(cudaDevAttrComputeCapabilityMajor, 0); }

/// A non-blocking side stream of the CURRENT device, one per (thread, device), created while that device is current (a stream belongs to the device
/// it was created on, so one `thread_local` stream would be wrong on every device but the first). nullptr when it cannot be created.
inline cudaStream_t device_side_stream() {
    static thread_local cudaStream_t sides[kMaxDevices] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= kMaxDevices) {
        cudaGetLastError();
        return nullptr;
    }
    if (sides[dev] == nullptr && cudaStreamCreateWithFlags(&sides[dev], cudaStreamNonBlocking) != cudaSuccess) {
        cudaGetLastError();
        sides[dev] = nullptr;
    }
    return sides[dev];
}

/// cudaDeviceSynchronize of the engine's device (the one current when it runs, unless a device was selected).
inline cudaError_t device_sync() {
    DeviceGuard g(engine_device());
    return cudaDeviceSynchronize();
}

}  // namespace strata::hy4_flash::own
