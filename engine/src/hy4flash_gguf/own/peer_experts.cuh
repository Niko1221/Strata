// Cleanroom multi-GPU peer VRAM expert pooling (--gpu-mode peer) and layer-split planning (--layer-split)
// for Hy4.1-Flash CUDA. Supports P2P direct access when PCIe topology allows and gracefully falls back
// to cudaMemcpyPeerAsync when P2P is unavailable. Zero env vars required.
#pragma once

#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <mutex>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

namespace strata::hy4_flash::own {

enum class GpuMode : int {
    Single = 0,
    Peer = 1,
    LayerSplit = 2,
};

struct PeerGpu {
    int device = -1;
    bool p2p_enabled = false;
    void* pool = nullptr;
    std::size_t capacity_bytes = 0;
    std::size_t slot_bytes = 0;
    int num_slots = 0;
    int next_free = 0;
    int clock_hand = 0;
    std::vector<int> key_of;
    std::vector<uint8_t> used;
};

class PeerExpertPool {
public:
    PeerExpertPool() = default;
    ~PeerExpertPool() { release(); }
    PeerExpertPool(const PeerExpertPool&) = delete;
    PeerExpertPool& operator=(const PeerExpertPool&) = delete;

    bool init(int primary_dev, const std::vector<int>& peer_devs, std::size_t slot_bytes,
              std::size_t headroom_bytes, std::string& err) {
        release();
        primary_ = primary_dev;
        slot_bytes_ = slot_bytes;
        if (slot_bytes == 0 || peer_devs.empty()) return true;

        int saved_dev = primary_dev;
        cudaGetDevice(&saved_dev);

        for (int dev : peer_devs) {
            if (dev == primary_dev || dev < 0) continue;
            if (cudaSetDevice(dev) != cudaSuccess) {
                cudaGetLastError();
                continue;
            }
            std::size_t free_b = 0, total_b = 0;
            if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) {
                cudaGetLastError();
                continue;
            }
            if (free_b <= headroom_bytes + slot_bytes * 16) continue;
            const std::size_t usable = free_b - headroom_bytes;
            const int slots = (int) std::min<std::size_t>(usable / slot_bytes, 65536u);
            if (slots < 16) continue;
            const std::size_t alloc_bytes = (std::size_t) slots * slot_bytes;
            void* ptr = nullptr;
            if (cudaMalloc(&ptr, alloc_bytes) != cudaSuccess) {
                cudaGetLastError();
                continue;
            }
            bool p2p = false;
            int can_access = 0;
            if (cudaDeviceCanAccessPeer(&can_access, primary_dev, dev) == cudaSuccess && can_access) {
                cudaSetDevice(primary_dev);
                const cudaError_t pe = cudaDeviceEnablePeerAccess(dev, 0);
                if (pe == cudaSuccess || pe == cudaErrorPeerAccessAlreadyEnabled) {
                    p2p = true;
                    cudaGetLastError();
                } else {
                    cudaGetLastError();
                }
            }
            PeerGpu pg;
            pg.device = dev;
            pg.p2p_enabled = p2p;
            pg.pool = ptr;
            pg.capacity_bytes = alloc_bytes;
            pg.slot_bytes = slot_bytes;
            pg.num_slots = slots;
            pg.key_of.assign((std::size_t) slots, -1);
            pg.used.assign((std::size_t) slots, 0);
            peers_.push_back(std::move(pg));
            std::fprintf(stderr, "HY4_FLASH_PEER_POOL gpu=%d slots=%d (%.2f GiB, p2p=%d)\n",
                         dev, slots, (double) alloc_bytes / (double) (1ull << 30), (int) p2p);
        }

        cudaSetDevice(saved_dev);
        if (peers_.empty()) {
            err = "PeerExpertPool: no secondary GPU had sufficient free VRAM";
            return false;
        }
        return true;
    }

    void release() {
        int saved_dev = 0;
        const bool had = cudaGetDevice(&saved_dev) == cudaSuccess;
        for (auto& pg : peers_) {
            if (pg.pool && pg.device >= 0) {
                cudaSetDevice(pg.device);
                cudaFree(pg.pool);
                pg.pool = nullptr;
            }
        }
        if (had) cudaSetDevice(saved_dev);
        peers_.clear();
        index_.clear();
        hits_ = 0;
        stores_ = 0;
    }

    bool active() const { return !peers_.empty(); }
    std::size_t total_slots() const {
        std::size_t s = 0;
        for (const auto& p : peers_) s += (std::size_t) p.num_slots;
        return s;
    }

    /// Copy an expert blob from a peer GPU's VRAM pool directly to `dst_primary` on `primary_`.
    bool fetch_to_primary(int key, void* dst_primary, std::size_t bytes, cudaStream_t stream) {
        std::lock_guard<std::mutex> lk(mu_);
        const auto it = index_.find(key);
        if (it == index_.end()) return false;
        const int pi = (int) (it->second >> 32);
        const int slot = (int) (it->second & 0xffffffffu);
        PeerGpu& pg = peers_[(std::size_t) pi];
        pg.used[(std::size_t) slot] = 1;
        const void* src = static_cast<const uint8_t*>(pg.pool) + (std::size_t) slot * pg.slot_bytes;
        const cudaError_t e = cudaMemcpyPeerAsync(dst_primary, primary_, src, pg.device, bytes, stream);
        if (e != cudaSuccess) {
            cudaGetLastError();
            return false;
        }
        ++hits_;
        return true;
    }

    /// Admit an evicted primary-GPU expert into the peer VRAM pool (clock replacement).
    bool store_from_primary(int key, const void* src_primary, std::size_t bytes, cudaStream_t stream) {
        std::lock_guard<std::mutex> lk(mu_);
        if (peers_.empty() || bytes > slot_bytes_) return false;
        if (index_.find(key) != index_.end()) return true;
        const int pi = (int) (rr_++ % peers_.size());
        PeerGpu& pg = peers_[(std::size_t) pi];
        int slot = -1;
        if (pg.next_free < pg.num_slots) {
            slot = pg.next_free++;
        } else {
            while (pg.used[(std::size_t) pg.clock_hand]) {
                pg.used[(std::size_t) pg.clock_hand] = 0;
                pg.clock_hand = (pg.clock_hand + 1) % pg.num_slots;
            }
            slot = pg.clock_hand;
            pg.clock_hand = (pg.clock_hand + 1) % pg.num_slots;
            const int old = pg.key_of[(std::size_t) slot];
            if (old >= 0) index_.erase(old);
        }
        void* dst = static_cast<uint8_t*>(pg.pool) + (std::size_t) slot * pg.slot_bytes;
        const cudaError_t e = cudaMemcpyPeerAsync(dst, pg.device, src_primary, primary_, bytes, stream);
        if (e != cudaSuccess) {
            cudaGetLastError();
            return false;
        }
        pg.key_of[(std::size_t) slot] = key;
        pg.used[(std::size_t) slot] = 1;
        index_[key] = (static_cast<uint64_t>(pi) << 32) | static_cast<uint32_t>(slot);
        ++stores_;
        return true;
    }

    uint64_t hits() const { return hits_; }
    uint64_t stores() const { return stores_; }

private:
    int primary_ = 0;
    std::size_t slot_bytes_ = 0;
    std::vector<PeerGpu> peers_;
    std::unordered_map<int, uint64_t> index_;
    std::size_t rr_ = 0;
    uint64_t hits_ = 0, stores_ = 0;
    mutable std::mutex mu_;
};

/// Multi-GPU layer-split assignment plan (auto proportional to free VRAM or explicit "21,21" counts).
struct LayerSplitPlan {
    std::vector<int> devices;
    std::vector<int> block_device;  // [n_blocks]

    bool build(int n_blocks, const std::string& spec, std::string& err) {
        devices.clear();
        block_device.clear();
        int count = 0;
        if (cudaGetDeviceCount(&count) != cudaSuccess || count < 1) {
            cudaGetLastError();
            err = "layer-split: no CUDA devices visible";
            return false;
        }
        std::vector<int> counts;
        if (spec.empty() || spec == "auto") {
            std::vector<double> free_gib((std::size_t) count, 0.0);
            double sum = 0.0;
            int saved = 0;
            cudaGetDevice(&saved);
            for (int d = 0; d < count; ++d) {
                cudaSetDevice(d);
                std::size_t f = 0, t = 0;
                if (cudaMemGetInfo(&f, &t) == cudaSuccess) {
                    free_gib[(std::size_t) d] = (double) f / (double) (1ull << 30);
                    sum += free_gib[(std::size_t) d];
                } else {
                    cudaGetLastError();
                }
            }
            cudaSetDevice(saved);
            if (sum <= 0.0) {
                err = "layer-split: could not query free VRAM";
                return false;
            }
            counts.resize((std::size_t) count, 0);
            int assigned = 0;
            for (int d = 0; d < count; ++d) {
                counts[(std::size_t) d] = (d == count - 1)
                    ? (n_blocks - assigned)
                    : std::max(0, (int) ((free_gib[(std::size_t) d] / sum) * n_blocks));
                assigned += counts[(std::size_t) d];
            }
        } else {
            std::stringstream ss(spec);
            std::string tok;
            int total = 0;
            while (std::getline(ss, tok, ',')) {
                const int v = std::atoi(tok.c_str());
                if (v < 0) {
                    err = "layer-split: negative block count in '" + spec + "'";
                    return false;
                }
                counts.push_back(v);
                total += v;
            }
            if ((int) counts.size() > count) {
                err = "layer-split: spec names " + std::to_string(counts.size()) +
                      " GPUs but only " + std::to_string(count) + " are visible";
                return false;
            }
            if (total != n_blocks) {
                err = "layer-split: counts sum to " + std::to_string(total) +
                      " but model has " + std::to_string(n_blocks) + " blocks";
                return false;
            }
        }
        block_device.reserve((std::size_t) n_blocks);
        for (int d = 0; d < (int) counts.size(); ++d) {
            if (counts[(std::size_t) d] > 0) devices.push_back(d);
            for (int k = 0; k < counts[(std::size_t) d]; ++k) block_device.push_back(d);
        }
        return (int) block_device.size() == n_blocks;
    }

    int device_for_block(int il) const {
        if (il < 0 || (std::size_t) il >= block_device.size()) return 0;
        return block_device[(std::size_t) il];
    }
};

}  // namespace strata::hy4_flash::own
