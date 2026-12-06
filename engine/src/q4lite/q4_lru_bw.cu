// src/q4lite/q4_lru_bw.cu - Zero-CPU-Sync In-Graph GPU Temporal-STRP LRU Expert Staging Cache
#include "q4_lru_bw.hpp"
#include "q4_bw.hpp"
#include "q4_tier.hpp"

#include <algorithm>
#include <cstdio>
#include <vector>

namespace strata::q4lite::gpu {

#if !defined(STRATA_USE_HIP)
namespace {

// Refresh effective slab pointers from base_slab_ptrs + static VRAM flags, invalidating LRU slots
// whose expert was promoted into static VRAM or whose host pointer changed.
__global__ void k_bw_lru_sync_base(
    int total_keys,
    const uint8_t* const* __restrict__ base_slabs,
    const uint8_t* __restrict__ in_vram,
    int32_t* __restrict__ key_to_slot,
    int32_t* __restrict__ slot_to_key,
    const uint8_t* __restrict__ pool_base,
    size_t slot_stride,
    const uint8_t** __restrict__ eff_slabs) {
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= total_keys) return;
    if (in_vram[k]) {
        const int32_t s = key_to_slot[k];
        if (s >= 0) {
            key_to_slot[k] = -1;
            slot_to_key[s] = -1;
        }
        eff_slabs[k] = base_slabs[k];
    } else {
        const int32_t s = key_to_slot[k];
        eff_slabs[k] = (s >= 0) ? (pool_base + static_cast<size_t>(s) * slot_stride) : base_slabs[k];
    }
}

// Single-CTA CUDA-Graph-safe LRU admit for layer `il`:
// Deduplicates ridx[0..n_pairs-1], touches hits, assigns LRU victim slots on host-tier misses,
// updates eff_slabs[il*n_exp + e] to point to GDDR7 pool, and emits CopyPair list for fill kernel.
__global__ void __launch_bounds__(256) k_bw_moe_lru_admit(
    int il,
    int n_exp,
    int n_pairs,
    const int* __restrict__ ridx,
    const uint8_t* const* __restrict__ base_slabs,
    const ExpertDesc* __restrict__ experts,
    const uint8_t* __restrict__ in_vram,
    int32_t n_slots,
    const uint8_t* __restrict__ pool_base,
    size_t slot_stride,
    int32_t* __restrict__ key_to_slot,
    int32_t* __restrict__ slot_to_key,
    uint64_t* __restrict__ slot_stamp,
    uint64_t* __restrict__ clock_ptr,
    const uint8_t** __restrict__ eff_slabs,
    BwLruCopyPair* __restrict__ copies_out,
    int32_t* __restrict__ n_miss_out) {
    __shared__ uint8_t s_seen[256];
    __shared__ int32_t s_uniq[256];
    __shared__ int32_t s_n_uniq;

    const int tid = threadIdx.x;
    if (tid < 256) s_seen[tid] = 0;
    if (tid == 0) s_n_uniq = 0;
    __syncthreads();

    for (int i = tid; i < n_pairs; i += 256) {
        const int e = ridx[i];
        if (e >= 0 && e < n_exp && e < 256) s_seen[e] = 1;
    }
    __syncthreads();

    if (tid == 0) {
        const int layer_base = il * n_exp;
        int nu = 0;
        for (int e = 0; e < n_exp && e < 256; ++e) {
            if (s_seen[e]) s_uniq[nu++] = e;
        }
        s_n_uniq = nu;

        const uint64_t step_stamp = ++(*clock_ptr);
        // Pass 1: refresh timestamps on all hits so no active expert in this layer can be evicted
        for (int u = 0; u < nu; ++u) {
            const int k = layer_base + s_uniq[u];
            if (in_vram[k]) {
                eff_slabs[k] = base_slabs[k];
                continue;
            }
            const int32_t sl = key_to_slot[k];
            if (sl >= 0) {
                slot_stamp[sl] = step_stamp;
                eff_slabs[k] = pool_base + static_cast<size_t>(sl) * slot_stride;
            }
        }

        // Pass 2: admit misses into LRU victim slots (skipping slots stamped with step_stamp)
        int n_miss = 0;
        for (int u = 0; u < nu; ++u) {
            const int k = layer_base + s_uniq[u];
            if (in_vram[k] || key_to_slot[k] >= 0) continue;
            if (!base_slabs[k]) continue;  // null slab (SSD tier / unmapped)

            int32_t best_s = -1;
            uint64_t best_ts = 0xFFFFFFFFFFFFFFFFull;
            for (int32_t s = 0; s < n_slots; ++s) {
                const uint64_t ts = slot_stamp[s];
                if (ts < step_stamp && ts < best_ts) {
                    best_ts = ts;
                    best_s = s;
                }
            }
            if (best_s < 0) {
                // More unique host misses in one layer than LRU slots: fall back to direct host read for overflow
                eff_slabs[k] = base_slabs[k];
                continue;
            }
            const int32_t old_k = slot_to_key[best_s];
            if (old_k >= 0) {
                key_to_slot[old_k] = -1;
                eff_slabs[old_k] = base_slabs[old_k];
            }
            slot_to_key[best_s] = k;
            key_to_slot[k] = best_s;
            slot_stamp[best_s] = step_stamp;
            eff_slabs[k] = pool_base + static_cast<size_t>(best_s) * slot_stride;
            copies_out[n_miss++] = BwLruCopyPair{best_s, k, experts[k].body_bytes};
        }
        *n_miss_out = n_miss;
    }
}

// Persistent PCIe Gen5 x16 coalesced uint4 filler (2 * sm_count CTAs, 256 threads).
// Zero work when *d_n_miss == 0 (~1.2 us fast exit inside captured CUDA Graph!).
__global__ void __launch_bounds__(256, 4) k_bw_moe_pcie5_fill(
    const BwLruCopyPair* __restrict__ copies,
    const int32_t* __restrict__ d_n_miss,
    const uint8_t* const* __restrict__ base_slabs,
    uint8_t* __restrict__ pool_base,
    size_t slot_stride) {
    const int n_miss = *d_n_miss;
    if (n_miss <= 0) {
        bw::pdl_launch_dependents();
        return;
    }
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    const size_t tid_g = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    for (int m = 0; m < n_miss; ++m) {
        const BwLruCopyPair cp = copies[m];
        const size_t nbytes = static_cast<size_t>(cp.body_bytes);
        const size_t nvec = nbytes >> 4;
        const uint4* src = reinterpret_cast<const uint4*>(base_slabs[cp.global_key]);
        uint4* dst = reinterpret_cast<uint4*>(pool_base + static_cast<size_t>(cp.vram_slot) * slot_stride);
        for (size_t v = tid_g; v < nvec; v += stride) {
            dst[v] = __ldcs(src + v);
        }
        // Tail bytes (< 16)
        const size_t tail0 = nvec << 4;
        if (tid_g < (nbytes - tail0)) {
            const uint8_t* sb = base_slabs[cp.global_key];
            uint8_t* db = pool_base + static_cast<size_t>(cp.vram_slot) * slot_stride;
            db[tail0 + tid_g] = sb[tail0 + tid_g];
        }
    }
    bw::pdl_launch_dependents();
}

}  // namespace
#endif  // !defined(STRATA_USE_HIP)

bool BwMoeLru::init(const GpuModel& m, int device, uint64_t keep_free, std::string& err) {
    destroy();
#if defined(STRATA_USE_HIP)
    (void)m; (void)device; (void)keep_free; (void)err;
    return true;
#else
    if (!bw::lru_on(device) || m.experts_host <= 0 || m.experts.empty() || !m.d_slab_ptrs) return true;
    const auto& prof = bw::device_profile(device);
    device_ = device;
    sm_count_ = prof.sm_count > 0 ? prof.sm_count : 84;
    n_layers_ = m.cfg.n_layers;
    n_exp_ = m.cfg.n_exp;
    const int total_keys = n_layers_ * n_exp_;

    size_t max_body = 0;
    for (const auto& ed : m.experts) max_body = std::max<size_t>(max_body, static_cast<size_t>(ed.body_bytes));
    if (max_body == 0) return true;
    slot_stride_ = (max_body + 255u) & ~size_t(255u);

    // Choose LRU slot pool size from available VRAM headroom (at least 16 slots = 2x top_k, up to 128 slots)
    const uint64_t freeb = q4_free_device_bytes(device, nullptr);
    const uint64_t meta_bytes = static_cast<uint64_t>(total_keys) * (sizeof(void*) + 1 + sizeof(int32_t)) + (1ULL << 20);
    if (freeb <= keep_free + meta_bytes + 16ULL * slot_stride_) {
        std::fprintf(stderr, "q4lite bw: in-graph GPU LRU skipped (insufficient headroom: free %.1f MiB)\n", freeb / 1048576.0);
        return true;
    }
    const uint64_t avail = freeb - keep_free - meta_bytes;
    const int max_slots_env = bw::env_int_val("STRATA_BW_Q4_LRU_SLOTS", 64);
    const int target_slots = std::clamp(max_slots_env, 16, 256);
    n_slots_ = static_cast<int>(std::min<uint64_t>(static_cast<uint64_t>(target_slots), avail / slot_stride_));
    if (n_slots_ < 16) return true;

    pool_bytes_ = static_cast<uint64_t>(n_slots_) * slot_stride_;
    auto alloc = [&](void** p, size_t b) { return cudaMalloc(p, b) == cudaSuccess; };
    bool ok = alloc(reinterpret_cast<void**>(&d_pool_), static_cast<size_t>(pool_bytes_)) &&
              alloc(reinterpret_cast<void**>(&d_eff_slabs_), static_cast<size_t>(total_keys) * sizeof(void*)) &&
              alloc(reinterpret_cast<void**>(&d_in_vram_), static_cast<size_t>(total_keys)) &&
              alloc(reinterpret_cast<void**>(&d_key_to_slot_), static_cast<size_t>(total_keys) * sizeof(int32_t)) &&
              alloc(reinterpret_cast<void**>(&d_slot_to_key_), static_cast<size_t>(n_slots_) * sizeof(int32_t)) &&
              alloc(reinterpret_cast<void**>(&d_slot_stamp_), static_cast<size_t>(n_slots_) * sizeof(uint64_t)) &&
              alloc(reinterpret_cast<void**>(&d_clock_), sizeof(uint64_t)) &&
              alloc(reinterpret_cast<void**>(&d_copies_), 256 * sizeof(BwLruCopyPair)) &&
              alloc(reinterpret_cast<void**>(&d_n_miss_), sizeof(int32_t));
    if (!ok) {
        (void)cudaGetLastError();
        destroy();
        return true;  // fail soft
    }

    std::vector<int32_t> neg_k(static_cast<size_t>(total_keys), -1);
    std::vector<int32_t> neg_s(static_cast<size_t>(n_slots_), -1);
    const uint64_t one = 1;
    cudaMemcpy(d_key_to_slot_, neg_k.data(), neg_k.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
    cudaMemcpy(d_slot_to_key_, neg_s.data(), neg_s.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
    cudaMemset(d_slot_stamp_, 0, static_cast<size_t>(n_slots_) * sizeof(uint64_t));
    cudaMemcpy(d_clock_, &one, sizeof(uint64_t), cudaMemcpyHostToDevice);
    cudaMemset(d_n_miss_, 0, sizeof(int32_t));

    active_ = true;
    sync_residency(m, 0);
    cudaDeviceSynchronize();
    std::fprintf(stderr, "q4lite bw: in-graph GPU Temporal-STRP LRU active (%d slots x %.2f MiB = %.1f MiB GDDR7, %d host experts)\n",
                 n_slots_, slot_stride_ / 1048576.0, pool_bytes_ / 1048576.0, m.experts_host);
    (void)err;
    return true;
#endif
}

void BwMoeLru::destroy() {
    if (d_pool_) cudaFree(d_pool_);
    if (d_eff_slabs_) cudaFree(d_eff_slabs_);
    if (d_in_vram_) cudaFree(d_in_vram_);
    if (d_key_to_slot_) cudaFree(d_key_to_slot_);
    if (d_slot_to_key_) cudaFree(d_slot_to_key_);
    if (d_slot_stamp_) cudaFree(d_slot_stamp_);
    if (d_clock_) cudaFree(d_clock_);
    if (d_copies_) cudaFree(d_copies_);
    if (d_n_miss_) cudaFree(d_n_miss_);
    d_pool_ = nullptr; d_eff_slabs_ = nullptr; d_in_vram_ = nullptr;
    d_key_to_slot_ = nullptr; d_slot_to_key_ = nullptr; d_slot_stamp_ = nullptr;
    d_clock_ = nullptr; d_copies_ = nullptr; d_n_miss_ = nullptr;
    active_ = false;
    n_slots_ = 0;
    pool_bytes_ = 0;
    last_vram_count_ = -1;
}

void BwMoeLru::sync_residency(const GpuModel& m, cudaStream_t s) {
#if defined(STRATA_USE_HIP)
    (void)m; (void)s;
#else
    if (!active_ || m.expert_in_vram.empty() || !m.d_slab_ptrs) return;
    if (m.experts_vram == last_vram_count_) return;
    last_vram_count_ = m.experts_vram;
    const int total_keys = n_layers_ * n_exp_;
    cudaMemcpyAsync(d_in_vram_, m.expert_in_vram.data(), static_cast<size_t>(total_keys), cudaMemcpyHostToDevice, s);
    k_bw_lru_sync_base<<<(total_keys + 255) / 256, 256, 0, s>>>(
        total_keys, m.d_slab_ptrs, d_in_vram_, d_key_to_slot_, d_slot_to_key_, d_pool_, slot_stride_, d_eff_slabs_);
#endif
}

const uint8_t* const* BwMoeLru::admit_and_fill(
    int il, int n_pairs, const int* d_ridx,
    const uint8_t* const* base_slab_ptrs,
    const ExpertDesc* d_experts,
    cudaStream_t s) {
#if defined(STRATA_USE_HIP)
    (void)il; (void)n_pairs; (void)d_ridx; (void)d_experts; (void)s;
    return base_slab_ptrs;
#else
    if (!active_ || !base_slab_ptrs) return base_slab_ptrs;
    k_bw_moe_lru_admit<<<1, 256, 0, s>>>(
        il, n_exp_, n_pairs, d_ridx, base_slab_ptrs, d_experts, d_in_vram_,
        n_slots_, d_pool_, slot_stride_, d_key_to_slot_, d_slot_to_key_,
        d_slot_stamp_, d_clock_, d_eff_slabs_, d_copies_, d_n_miss_);
    const int fill_ctas = std::max(64, 2 * sm_count_);
    k_bw_moe_pcie5_fill<<<fill_ctas, 256, 0, s>>>(d_copies_, d_n_miss_, base_slab_ptrs, d_pool_, slot_stride_);
    return d_eff_slabs_;
#endif
}

}  // namespace strata::q4lite::gpu
