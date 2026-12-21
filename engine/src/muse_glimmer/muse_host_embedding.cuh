#pragma once

// Windows CUDA only. Keep the host allocation separate from device-owned
// weights, since its device alias may differ from its host address.
#if defined(_WIN32) && defined(__CUDACC__) && !defined(__HIPCC__) && !defined(STRATA_USE_HIP)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <cuda_runtime.h>
#include "forward.hpp"
#include "placement.hpp"
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>

namespace strata::muse_glimmer::host_embedding {

inline void checked(cudaError_t status, const char* what) {
    if (status != cudaSuccess)
        throw std::runtime_error(std::string("Muse mapped embedding: ") + what + ": " +
                                 cudaGetErrorString(status));
}

inline size_t table_bytes(const Mat& m, int64_t rows, int64_t cols) {
    // Accept only a Q4_K table backed by the existing direct reader.
    // Mat::chunks must not fall back to accessing the mapped GGUF view.
    if (!m || !m.raw || m.raw_type != 12 || !m.stream_raw ||
        rows <= 0 || rows > INT32_MAX || cols <= 0 || cols > INT32_MAX ||
        m.rows != rows || m.cols != cols || cols % 256 ||
        m.raw_row_bytes != size_t(cols / 256) * 144 ||
        uint64_t(rows) > SIZE_MAX / m.raw_row_bytes)
        throw std::runtime_error("Muse mapped embedding requires a direct Q4_K token_embd.weight with valid dimensions");
    return size_t(rows) * m.raw_row_bytes;
}

inline std::string device_bus(int device) {
    int current = -1, roundtrip = -1;
    checked(cudaGetDevice(&current), "current CUDA device");
    if (current != device) throw std::runtime_error("Muse mapped embedding: wrong current CUDA device");
    char bus[32]{};
    checked(cudaDeviceGetPCIBusId(bus, sizeof bus, device), "PCI address");
    checked(cudaDeviceGetByPCIBusId(&roundtrip, bus), "PCI round trip");
    if (!*bus || roundtrip != device)
        throw std::runtime_error("Muse mapped embedding: PCI device mismatch");
    int support = 0;
    unsigned flags = 0;
    checked(cudaDeviceGetAttribute(&support, cudaDevAttrCanMapHostMemory, device), "mapped host capability");
    checked(cudaGetDeviceFlags(&flags), "context flags");
    // The CUDA runtime sets MapHost implicitly. Do not reset an active
    // context or change scheduling flags after the relay has been created.
    if (!support || !(flags & cudaDeviceMapHost))
        throw std::runtime_error("Muse mapped embedding: CUDA host mapping is unavailable");
    return bus;
}

inline bool enough_memory(uint64_t physical, uint64_t commit, uint64_t virtual_bytes, uint64_t extra) {
    // Keep a physical and commit reserve after charging the entire table.
    constexpr uint64_t physical_floor = 3ull << 30;
    constexpr uint64_t commit_floor = 4ull << 30;
    return physical >= physical_floor && extra <= physical - physical_floor &&
           commit >= commit_floor && extra <= commit - commit_floor && extra <= virtual_bytes;
}

inline void require_headroom(uint64_t extra) {
    MEMORYSTATUSEX mem{};
    mem.dwLength = sizeof mem;
    if (!GlobalMemoryStatusEx(&mem) ||
        !enough_memory(mem.ullAvailPhys, mem.ullAvailPageFile, mem.ullAvailVirtual, extra))
        throw std::runtime_error("Muse mapped embedding: insufficient Windows physical or commit headroom");
}

inline void check_plan_memory(const PlacementPlan& plan) {
    uint64_t charge = 0, largest_disk = 0;
    auto add = [&](uint64_t bytes) {
        if (bytes > UINT64_MAX - charge) throw std::runtime_error("Muse mapped embedding: host budget overflow");
        charge += bytes;
    };
    for (const auto& m : plan.mats) {
        if (m.tier == Tier::kNvme) largest_disk = std::max(largest_disk, m.bytes);
        else if (m.tier != Tier::kVram) add(m.bytes);
    }
    add(largest_disk);
    add(largest_disk);
    require_headroom(charge);
}

struct FreeMapped {
    void operator()(void* p) const noexcept {
        if (!p) return;
        const auto e = cudaFreeHost(p);
        if (e != cudaSuccess)
            std::fprintf(stderr, "Muse mapped embedding: cudaFreeHost failed (%s)\n", cudaGetErrorString(e));
    }
};
using Storage = std::unique_ptr<void, FreeMapped>;

// No GPU work uses the table until its complete, synchronous upload has
// returned. The model keeps storage alive for the entire graph lifetime.
inline const void* load(Storage& storage, int device, const Mat& m, int64_t rows, int64_t cols,
                        uint64_t planned_bytes) {
    const size_t bytes = table_bytes(m, rows, cols);
    if (storage || !bytes || bytes != planned_bytes)
        throw std::runtime_error("Muse mapped embedding: duplicate or mismatched allocation");
    const auto bus = device_bus(device);
    require_headroom(bytes);
    void* host = nullptr;
    checked(cudaHostAlloc(&host, bytes, cudaHostAllocMapped), "cudaHostAllocMapped");
    Storage pending(host);  // releases on any later error, including a short GGUF read
    require_headroom(0);
    void* alias = nullptr;
    checked(cudaHostGetDevicePointer(&alias, host, 0), "mapped device pointer");
    cudaPointerAttributes attr{};
    checked(cudaPointerGetAttributes(&attr, host), "pointer attributes");
    if (!host || !alias || attr.type != cudaMemoryTypeHost || attr.device != device ||
        attr.hostPointer != host || attr.devicePointer != alias)
        throw std::runtime_error("Muse mapped embedding: CUDA pointer or device mismatch");

    size_t written = 0;
    size_t next_check = 64u << 20;
    m.chunks(0, bytes, [&](const uint8_t* src, size_t n) {
        if (!src || !n || n > (4u << 20) || n > bytes - written)
            throw std::runtime_error("Muse mapped embedding: invalid direct read chunk");
        std::memcpy(static_cast<uint8_t*>(host) + written, src, n);
        written += n;
        if (written >= next_check) {
            require_headroom(0);
            next_check += 64u << 20;
        }
    });
    if (written != bytes) throw std::runtime_error("Muse mapped embedding: incomplete table");
    require_headroom(0);
    storage = std::move(pending);
    std::fprintf(stderr, "CUDA %d PCI %s Muse mapped token_embd.weight Q4_K %zu bytes, %zu bytes/row\n",
                 device, bus.c_str(), bytes, m.raw_row_bytes);
    return alias;
}
}  // namespace strata::muse_glimmer::host_embedding
#endif
