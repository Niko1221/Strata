#pragma once

#include <cuda_runtime.h>
#include <algorithm>
#include <cstdint>
#include <map>
#include <vector>

namespace strata::q4lite {

// CUDA-only transport for the synchronous tracker. The caller fences compute
// before enqueueing pairs and waits for finish() before publishing the table.
struct DmaSwap {
    struct Home { uint8_t* cpu = nullptr; uint8_t* gpu = nullptr; };
    struct Spare { Home home; cudaEvent_t consumed = nullptr; };
    struct Pool { Spare slots[4]; unsigned next = 0; };
    std::map<uint32_t, Pool> pools;
    std::vector<Home> homes;          // indexed by physical order in the logical pool
    std::vector<size_t> slot;         // expert -> logical slab
    cudaStream_t down = nullptr, up = nullptr;
    cudaEvent_t saved = nullptr;
    uint8_t* allocation = nullptr;     // ownership never follows a rotation
    size_t bytes = 0;

    cudaError_t init(uint8_t* arena, uint64_t lo, uint64_t hi,
                     const std::vector<uint64_t>& starts, const std::vector<uint64_t>& off,
                     const std::vector<uint64_t>& end) {
        cudaError_t e = cudaStreamCreateWithFlags(&down, cudaStreamNonBlocking);
        if (e == cudaSuccess) e = cudaStreamCreateWithFlags(&up, cudaStreamNonBlocking);
        if (e == cudaSuccess) e = cudaEventCreateWithFlags(&saved, cudaEventDisableTiming);
        if (e != cudaSuccess) return e;
        uint8_t* dev = nullptr;
        e = cudaHostGetDevicePointer(reinterpret_cast<void**>(&dev), arena, 0);
        if (e != cudaSuccess) return e;
        homes.resize(off.size());
        slot.resize(off.size());
        for (size_t k = 0; k < off.size(); ++k) {
            slot[k] = std::lower_bound(starts.begin(), starts.end(), off[k]) - starts.begin();
            if (off[k] < lo || end[k] > hi) continue;
            const size_t delta = off[k] - lo;
            homes[slot[k]] = {arena + delta, dev + delta};
            const uint32_t size = end[k] - off[k];
            if (pools.try_emplace(size).second) bytes += 4ull * size;
        }
        if (!bytes) return cudaSuccess;
        e = cudaHostAlloc(reinterpret_cast<void**>(&allocation), bytes, cudaHostAllocMapped);
        if (e == cudaSuccess) e = cudaHostGetDevicePointer(reinterpret_cast<void**>(&dev), allocation, 0);
        if (e != cudaSuccess) return e;
        size_t pos = 0;
        for (auto& entry : pools) {
            for (auto& spare : entry.second.slots) {
                spare.home = {allocation + pos, dev + pos};
                pos += entry.first;
                e = cudaEventCreateWithFlags(&spare.consumed, cudaEventDisableTiming);
                if (e != cudaSuccess) return e;
            }
        }
        return cudaSuccess;
    }

    cudaError_t enqueue(uint8_t* card, uint32_t cold, uint32_t hot, uint32_t size) {
        auto& pool = pools.at(size);
        auto& spare = pool.slots[pool.next++ % 4];
        auto& host = homes[slot[hot]];
        // A wait captures the latest record at submission. The first wait
        // on each unrecorded event is a no-op.
        cudaError_t e = cudaStreamWaitEvent(down, spare.consumed, 0);
        if (e == cudaSuccess) e = cudaMemcpyAsync(spare.home.cpu, card, size, cudaMemcpyDeviceToHost, down);
        if (e == cudaSuccess) e = cudaEventRecord(saved, down);
        if (e == cudaSuccess) e = cudaStreamWaitEvent(up, saved, 0);
        if (e == cudaSuccess) e = cudaMemcpyAsync(card, host.cpu, size, cudaMemcpyHostToDevice, up);
        if (e == cudaSuccess) e = cudaEventRecord(spare.consumed, up);
        if (e == cudaSuccess) {
            // This round uses disjoint pairs. Only the private mapping changes
            // here. The device table stays unchanged until finish succeeds.
            std::swap(spare.home, host);
            std::swap(slot[cold], slot[hot]);
        }
        return e;
    }

    cudaError_t finish() {
        const auto a = cudaStreamSynchronize(up);
        const auto b = cudaStreamSynchronize(down);
        return a == cudaSuccess ? b : a;
    }

    cudaError_t transfer(uint8_t* base, const std::vector<uint64_t>& starts,
                         uint64_t lo, uint64_t hi, bool restore) const {
        size_t i = std::lower_bound(starts.begin(), starts.end(), lo) - starts.begin();
        while (lo < hi) {
            const uint64_t next = i + 1 < starts.size() ? std::min(hi, starts[i + 1]) : hi;
            auto* ptr = homes[i++].cpu;
            const auto e = restore ? cudaMemcpy(base + lo, ptr, next - lo, cudaMemcpyHostToDevice)
                                   : cudaMemcpy(ptr, base + lo, next - lo, cudaMemcpyDeviceToHost);
            if (e != cudaSuccess) return e;
            lo = next;
        }
        return cudaSuccess;
    }

    cudaError_t release() {
        cudaError_t first = cudaSuccess;
        auto check = [&](cudaError_t e) { if (first == cudaSuccess) first = e; };
        if (up) check(cudaStreamSynchronize(up));
        if (down) check(cudaStreamSynchronize(down));
        for (auto& entry : pools)
            for (auto& spare : entry.second.slots)
                if (spare.consumed) check(cudaEventDestroy(spare.consumed));
        if (saved) check(cudaEventDestroy(saved));
        if (up) check(cudaStreamDestroy(up));
        if (down) check(cudaStreamDestroy(down));
        if (allocation) check(cudaFreeHost(allocation));
        *this = DmaSwap{};
        return first;
    }
};
}  // namespace strata::q4lite
