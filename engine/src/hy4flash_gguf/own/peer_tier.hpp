// PeerDev coprocessor tier for asymmetric multi-GPU in hy4flash_gguf.
// Mirrors the PeerDev layout from Niko1221/Strata PR #11134 (dsv41: --gpu-mode peer).
//
// Primary GPU (CUDA0) owns dense trunk, MLA/SWA attention, KV cache, and hot experts.
// Peer GPU (CUDA1+) owns a dedicated non-blocking stream, events, scratch buffers,
// pinned portable host bounce buffer (h_ed), and a secondary VRAM expert arena.
#pragma once

#include "own/device.hpp"
#include "own/host_alloc.hpp"
#include "strata/hy4flash_gguf/own_decode.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace strata::hy4_flash::own {

struct PeerDev {
    static constexpr int kMaxPeerPools = 32;
    static constexpr int kMaxGroup = 128;

    struct PeerPool {
        std::size_t stride[3] = {0, 0, 0};
        std::size_t slot_bytes = 0;
        uint8_t* plane[3] = {nullptr, nullptr, nullptr};
        int capacity = 0;
        int next_free = 0;
        std::vector<int> free_slots;
    };

    int id = -1;
    cudaStream_t st = nullptr;
    cudaEvent_t ev = nullptr;
    cudaEvent_t ev2 = nullptr;

    uint8_t* vram_base = nullptr;
    std::size_t exp_bytes = 0;
    std::size_t exp_used = 0;
    int n_exp = 0;

    // Plan 3 X1: per-format uniform slot pools for single-launch grouped execution.
    PeerPool peer_pools[kMaxPeerPools];
    int n_peer_pools = 0;
    bool grouped_ready = false;

    bool can_fit(std::size_t bytes) const noexcept { return ready() && (exp_used + bytes <= exp_bytes); }

    /// Partition `vram_base` into uniform per-format 3-plane pools (Plan 3 X1).
    /// Each pool gets slots proportional to `pool_weights[p]`, enabling `mmvq_grouped_pair` +
    /// `mmvq_grouped_context` on CUDA1 with 3 launches per layer instead of 3*N serial launches.
    bool init_pools(const std::size_t strides[][3], const int* pool_weights, int num_pools) {
        if (!ready() || num_pools <= 0 || num_pools > kMaxPeerPools) return false;
        n_peer_pools = num_pools;
        double total_weight = 0.0;
        for (int p = 0; p < num_pools; ++p) {
            peer_pools[p] = PeerPool{};
            std::size_t sb = 0;
            for (int r = 0; r < 3; ++r) {
                peer_pools[p].stride[r] = strides[p][r];
                sb += strides[p][r];
            }
            peer_pools[p].slot_bytes = sb;
            total_weight += std::max(1, pool_weights ? pool_weights[p] : 1) * double(sb);
        }
        if (total_weight <= 0.0) return false;
        std::size_t offset = 0;
        for (int p = 0; p < num_pools; ++p) {
            auto& q = peer_pools[p];
            if (q.slot_bytes == 0) continue;
            const double frac = (std::max(1, pool_weights ? pool_weights[p] : 1) * double(q.slot_bytes)) / total_weight;
            const std::size_t avail = exp_bytes > offset ? (exp_bytes - offset) : 0;
            const std::size_t share = (p + 1 == num_pools) ? avail : std::min(avail, std::size_t(double(exp_bytes) * frac));
            const std::size_t align_pad = 768; // 3 * 256-byte plane alignments
            const int cap = share > align_pad ? int((share - align_pad) / q.slot_bytes) : 0;
            q.capacity = cap;
            for (int r = 0; r < 3; ++r) {
                offset = (offset + 255u) & ~std::size_t(255u);
                q.plane[r] = vram_base + offset;
                offset += std::size_t(cap) * q.stride[r];
            }
        }
        exp_used = offset;
        grouped_ready = (d_idx_grp != nullptr && d_x_q8_grp != nullptr);
        return true;
    }

    /// Upload one expert into pool `p` and return its pool-local slot index (or -1 if full/failed).
    int upload_to_pool(int p, const void* gate, const void* up, const void* down) {
        if (!ready() || p < 0 || p >= n_peer_pools || !gate || !up || !down) return -1;
        auto& q = peer_pools[p];
        int slot = -1;
        if (!q.free_slots.empty()) {
            slot = q.free_slots.back();
            q.free_slots.pop_back();
        } else if (q.next_free < q.capacity) {
            slot = q.next_free++;
        } else {
            return -1;
        }
        DeviceGuard guard(id);
        const void* srcs[3] = {gate, up, down};
        for (int r = 0; r < 3; ++r) {
            uint8_t* dst = q.plane[r] + std::size_t(slot) * q.stride[r];
            if (cudaMemcpy(dst, srcs[r], q.stride[r], cudaMemcpyHostToDevice) != cudaSuccess) {
                cudaGetLastError();
                q.free_slots.push_back(slot);
                return -1;
            }
        }
        ++n_exp;
        return slot;
    }

    /// Release a peer pool slot on strict 1-owner promotion to CUDA0 (Plan 3 X1).
    void release_pool_slot(int p, int slot) {
        if (p < 0 || p >= n_peer_pools || slot < 0 || slot >= peer_pools[p].capacity) return;
        peer_pools[p].free_slots.push_back(slot);
        if (n_exp > 0) --n_exp;
    }

    /// Allocate MoE scratch buffers on the peer GPU (mirroring PR #11134 PeerDev::d scratch
    /// + Plan 3 X1 grouped scratch buffers for single-launch grouped execution).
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

        // Grouped buffers for up to kMaxGroup experts in a single launch per stage.
        const std::size_t x_row = act_row_size(n_embd);
        const std::size_t ff_row = act_row_size(n_ff);
        d_x_q8_grp  = palloc(std::size_t(kMaxGroup) * x_row);
        d_gate_grp  = static_cast<float*>(palloc(std::size_t(kMaxGroup) * std::size_t(n_ff) * sizeof(float)));
        d_up_grp    = static_cast<float*>(palloc(std::size_t(kMaxGroup) * std::size_t(n_ff) * sizeof(float)));
        d_ff_q8_grp = palloc(std::size_t(kMaxGroup) * ff_row);
        d_out_grp   = static_cast<float*>(palloc(std::size_t(kMaxGroup) * std::size_t(n_embd) * sizeof(float)));
        d_idx_grp   = static_cast<int32_t*>(palloc(std::size_t(kMaxGroup) * sizeof(int32_t)));
        grouped_ready = (d_x_q8_grp && d_gate_grp && d_up_grp && d_ff_q8_grp && d_out_grp && d_idx_grp);
        return d_x_q8 && d_gate && d_up && d_ff_q8 && d_out;
    }

    /// Grouped peer compute for `n_group` experts in pool `p` (Plan 3 X1):
    /// 1 H2D + 1 quantize + 1 grouped gate+up + 1 swiglu_quant + 1 grouped down + 1 D2H.
    /// `tok_of_group == nullptr` means single-token decode (all groups share token 0).
    bool run_grouped(int p, int gu_type, int up_type, int d_type, int dim, int n_ff, float clamp,
                     const int32_t* slots, int n_group, const float* x_host, int n_tok,
                     const int* tok_of_group, float* out_contiguous_host) {
        if (!grouped_ready || p < 0 || p >= n_peer_pools || n_group <= 0 || n_group > kMaxGroup) return false;
        const auto& q = peer_pools[p];
        if (!q.plane[0] || !q.plane[1] || !q.plane[2]) return false;
        DeviceGuard guard(id);
        if (cudaMemcpyAsync(d_out, x_host, std::size_t(n_tok) * std::size_t(dim) * sizeof(float),
                            cudaMemcpyHostToDevice, st) != cudaSuccess) return false;
        if (cudaMemcpyAsync(d_idx_grp, slots, std::size_t(n_group) * sizeof(int32_t),
                            cudaMemcpyHostToDevice, st) != cudaSuccess) return false;
        quantize_act(d_out, d_x_q8, dim, n_tok, st);
        const std::size_t x_row = act_row_size(dim);
        const std::size_t ff_row = act_row_size(n_ff);
        const void* x_for_grp = d_x_q8;
        std::size_t x_stride = 0;
        if (tok_of_group != nullptr && n_tok > 1) {
            for (int g = 0; g < n_group; ++g) {
                const int t = tok_of_group[g];
                if (cudaMemcpyAsync(static_cast<char*>(d_x_q8_grp) + std::size_t(g) * x_row,
                                    static_cast<const char*>(d_x_q8) + std::size_t(t) * x_row,
                                    x_row, cudaMemcpyDeviceToDevice, st) != cudaSuccess)
                    return false;
            }
            x_for_grp = d_x_q8_grp;
            x_stride = x_row;
        }
        bool gu_done = false;
        if (gu_type == up_type && fused_gu_swiglu_enabled()) {
            gu_done = mmvq_grouped_pair_swiglu_quant(gu_type, q.plane[0], q.stride[0], q.plane[1], q.stride[1],
                                                     x_for_grp, x_stride, d_ff_q8_grp, dim, n_ff, n_group, clamp,
                                                     d_idx_grp, st);
        }
        if (!gu_done) {
            const bool paired = (gu_type == up_type) &&
                mmvq_grouped_pair(gu_type, q.plane[0], q.stride[0], q.plane[1], q.stride[1],
                                  x_for_grp, x_stride, d_gate_grp, d_up_grp, dim, n_ff, n_group, st, d_idx_grp, 1);
            if (!paired) {
                mmvq_grouped_context(gu_type, q.plane[0], q.stride[0], x_for_grp, x_stride, d_gate_grp,
                                     dim, n_ff, n_group, st, d_idx_grp, 1);
                mmvq_grouped_context(up_type, q.plane[1], q.stride[1], x_for_grp, x_stride, d_up_grp,
                                     dim, n_ff, n_group, st, d_idx_grp, 1);
            }
            if (clamp > 0.0f)
                swiglu_clamp_quantize_act(d_gate_grp, d_up_grp, d_ff_q8_grp, n_ff, n_group, clamp, st);
            else
                swiglu_quantize_act(d_gate_grp, d_up_grp, d_ff_q8_grp, n_ff, n_group, st);
        }
        mmvq_grouped_context(d_type, q.plane[2], q.stride[2], d_ff_q8_grp, ff_row, d_out_grp,
                             n_ff, dim, n_group, st, d_idx_grp, 1);
        if (cudaMemcpyAsync(out_contiguous_host, d_out_grp,
                            std::size_t(n_group) * std::size_t(dim) * sizeof(float),
                            cudaMemcpyDeviceToHost, st) != cudaSuccess)
            return false;
        return cudaStreamSynchronize(st) == cudaSuccess;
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

    // Grouped scratch buffers (Plan 3 X1).
    void* d_x_q8_grp = nullptr;
    float* d_gate_grp = nullptr;
    float* d_up_grp = nullptr;
    void* d_ff_q8_grp = nullptr;
    float* d_out_grp = nullptr;
    int32_t* d_idx_grp = nullptr;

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
