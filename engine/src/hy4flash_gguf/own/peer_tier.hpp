// PeerDev coprocessor tier for asymmetric multi-GPU in hy4flash_gguf.
// Mirrors the PeerDev layout from Niko1221/Strata PR #11134 (dsv41: --gpu-mode peer).
//
// Primary GPU (CUDA0) owns dense trunk, MLA/SWA attention, KV cache, and hot experts.
// Peer GPU (CUDA1+) owns a dedicated non-blocking stream, events, scratch buffers,
// pinned portable host bounce buffer (h_ed), and a secondary VRAM expert arena.
#pragma once

#include "own/device.hpp"
#include "own/host_alloc.hpp"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <vector>

namespace strata::hy4_flash::own {

struct PeerDev {
    int id = -1;
    cudaStream_t st = nullptr;
    cudaEvent_t ev = nullptr;
    cudaEvent_t ev2 = nullptr;

    uint8_t* vram_base = nullptr;
    std::size_t exp_bytes = 0;
    std::size_t exp_used = 0;
    int n_exp = 0;

    bool can_fit(std::size_t bytes) const noexcept { return ready() && (exp_used + bytes <= exp_bytes); }

    /// Allocate MoE scratch buffers on the peer GPU (mirroring PR #11134 PeerDev::d scratch).
    bool alloc_scratch(std::size_t x_q8_bytes, std::size_t ff_q8_bytes, int max_tok, int n_embd, int n_ff) {
        if (id < 0) return false;
        DeviceGuard guard(id);
        auto palloc = [&](std::size_t bytes) -> void* {
            void* p = nullptr;
            if (bytes == 0 || cudaMalloc(&p, bytes) != cudaSuccess) {
                cudaGetLastError();
                return nullptr;
            }
            allocs.push_back(p);
            return p;
        };
        d_x_q8  = palloc(x_q8_bytes);
        d_gate  = static_cast<float*>(palloc(std::size_t(max_tok) * std::size_t(n_ff) * sizeof(float)));
        d_up    = static_cast<float*>(palloc(std::size_t(max_tok) * std::size_t(n_ff) * sizeof(float)));
        d_ff_q8 = palloc(ff_q8_bytes);
        d_out   = static_cast<float*>(palloc(std::size_t(max_tok) * std::size_t(n_embd) * sizeof(float)));
        return d_x_q8 && d_gate && d_up && d_ff_q8 && d_out;
    }

    /// Copy one expert blob into the peer GPU arena and return its device pointer (or nullptr if full/failed).
    uint8_t* upload_expert(const void* host_src, std::size_t bytes) {
        if (!can_fit(bytes) || host_src == nullptr) return nullptr;
        DeviceGuard guard(id);
        uint8_t* dst = vram_base + exp_used;
        if (cudaMemcpy(dst, host_src, bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
            cudaGetLastError();
            return nullptr;
        }
        exp_used += bytes;
        ++n_exp;
        return dst;
    }

    // Pinned portable host bounce buffer for async peer output readback.
    float* h_ed = nullptr;
    std::size_t h_ed_bytes = 0;

    // Peer device MoE scratch buffers (mirroring PR #11134 PeerDev::d scratch).
    void* d_x_q8 = nullptr;
    float* d_gate = nullptr;
    float* d_up = nullptr;
    void* d_ff_q8 = nullptr;
    float* d_out = nullptr;

    // Device scratch allocations tracked for clean teardown.
    std::vector<void*> allocs;

    bool init(int dev_id, std::size_t reserve_mib, std::size_t max_h_ed_bytes) {
        if (dev_id < 0) return false;
        DeviceGuard guard(dev_id);
        id = dev_id;
        if (cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking) != cudaSuccess) return false;
        if (cudaEventCreateWithFlags(&ev, cudaEventDisableTiming) != cudaSuccess) return false;
        if (cudaEventCreateWithFlags(&ev2, cudaEventDisableTiming) != cudaSuccess) return false;

        if (max_h_ed_bytes > 0) {
            const unsigned flags = host_alloc_flags(cudaHostAllocDefault);
            if (cudaHostAlloc(reinterpret_cast<void**>(&h_ed), max_h_ed_bytes, flags) != cudaSuccess) return false;
            h_ed_bytes = max_h_ed_bytes;
        }

        const DeviceBudget b = device_budget(dev_id, peer_reserve_bytes(reserve_mib));
        const std::size_t usable = b.usable();
        if (usable > 0) {
            void* base = nullptr;
            if (cudaMalloc(&base, usable) == cudaSuccess) {
                vram_base = static_cast<uint8_t*>(base);
                exp_bytes = usable;
                allocs.push_back(base);
            } else {
                cudaGetLastError();
            }
        }
        std::fprintf(stderr, "hy4_flash: CUDA%d (peer): arena %.2f GiB reserved (%.0f MiB free total)\n",
                     id, double(exp_bytes) / double(1ull << 30), double(b.free_b) / double(1ull << 20));
        return true;
    }

    void reset() {
        if (id < 0) return;
        DeviceGuard guard(id);
        for (void* p : allocs) cudaFree(p);
        allocs.clear();
        vram_base = nullptr;
        exp_bytes = 0;
        exp_used = 0;
        n_exp = 0;
        if (ev2) { cudaEventDestroy(ev2); ev2 = nullptr; }
        if (ev) { cudaEventDestroy(ev); ev = nullptr; }
        if (st) { cudaStreamDestroy(st); st = nullptr; }
        if (h_ed) { cudaFreeHost(h_ed); h_ed = nullptr; h_ed_bytes = 0; }
        id = -1;
    }

    bool ready() const noexcept { return id >= 0 && vram_base != nullptr && st != nullptr; }

    ~PeerDev() { reset(); }
};

}  // namespace strata::hy4_flash::own
