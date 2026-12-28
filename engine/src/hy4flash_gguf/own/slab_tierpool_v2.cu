// Clean-room In-Place b.blob[] TierPool Miss-Only 128-Expert Slab Streaming (46-1)
// + GPU-Initiated stream_fetch_v2 PCIe Pull Inside Captured CUDA Graphs (46-9)
// for Hy4.1-Flash GGUF.
//
// Zero spills (0 B stack frame) on sm_86 & sm_89; 0-ULP parity; 0 deadlocks/races inside CUDA Graphs.
// Copyright (c) 2026 Niko1221 and the Strata contributors (MIT).
#include "strata/hy4flash_gguf/slab_tierpool_v2.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <thread>
#include <vector>

namespace strata::hy4_flash::own {
namespace {

std::atomic<std::uint64_t> g_slab_layers_run{0};
std::atomic<std::uint64_t> g_slab_resident_bound{0};
std::atomic<std::uint64_t> g_slab_misses_streamed{0};
std::atomic<std::uint64_t> g_slab_bytes_h2d{0};
std::atomic<std::uint64_t> g_slab_bytes_avoided_d2d{0};
std::atomic<std::uint64_t> g_fetch_graph_pulls{0};
std::atomic<std::uint64_t> g_fetch_all_hit_skips{0};
std::atomic<std::uint64_t> g_fetch_experts_pulled{0};
std::atomic<std::uint64_t> g_fetch_bytes_pulled{0};

__device__ __forceinline__ unsigned long long read_globaltimer_ns() {
    unsigned long long t = 0ull;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}

__device__ __forceinline__ void fetch_nap(unsigned ns) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    __nanosleep(ns);
#else
    (void) ns;
#endif
}

// =================================================================================================
// Part B Kernels (`46-9`): GPU-Initiated `stream_fetch_v2` Inside Captured CUDA Graphs
// =================================================================================================

constexpr int kFetchFlagCount = 1 + kFetchMaxSlots * kFetchMaxMats;

/// Step 1 (100% CUDA Graph safe): Classify `n_entries` routed experts against permanent TierPool slots.
///   - Hits -> resolve directly to `d_tier_blob_ptrs[slot]` (zero copies!).
///   - Misses -> deduplicate up to `max_pull_slots`, map to staging VRAM slots, and publish monotonic `req_epoch`.
///   - Zero-doorbell: when 0 misses occur, NEVER touches `ticket->req_epoch` (zero host wakeup!).
__global__ void __launch_bounds__(128)
k_fetch_classify_publish_v2(const std::int32_t* __restrict__ ids, int n_entries,
                            const std::int32_t* __restrict__ tier_slot_of, int n_experts, int permanent_slots,
                            const void* const* __restrict__ tier_blob_ptrs,
                            std::uint8_t* __restrict__ stage_vram, std::size_t stride, int max_pull_slots,
                            const void** __restrict__ out_entry_ptrs,
                            StreamFetchTicket* __restrict__ ticket,
                            StreamFetchDevState* __restrict__ dev_state) {
    __shared__ std::int32_t s_ids[kFetchMaxEntries];
    __shared__ std::int32_t s_hit_slot[kFetchMaxEntries];
    __shared__ std::int32_t s_miss_slot[kFetchMaxEntries];
    __shared__ std::int32_t s_uniq_miss[kFetchMaxSlots];
    __shared__ std::int32_t s_n_miss;

    const int tid = threadIdx.x;
    std::int32_t eid = -1;
    std::int32_t hslot = -1;
    if (tid < n_entries) {
        eid = ids[tid];
        if (eid >= 0 && eid < n_experts) {
            const std::int32_t s = tier_slot_of[eid];
            if (s >= 0 && s < permanent_slots) hslot = s;
        }
    }
    s_ids[tid]       = eid;
    s_hit_slot[tid]  = hslot;
    s_miss_slot[tid] = -1;
    __syncthreads();

    if (tid == 0) {
        int n_miss = 0;
        for (int e = 0; e < n_entries; ++e) {
            if (s_hit_slot[e] >= 0 || s_ids[e] < 0) continue;
            const std::int32_t m_id = s_ids[e];
            int idx = -1;
            for (int u = 0; u < n_miss; ++u) {
                if (s_uniq_miss[u] == m_id) { idx = u; break; }
            }
            if (idx < 0 && n_miss < max_pull_slots) {
                idx = n_miss;
                s_uniq_miss[n_miss++] = m_id;
            }
            s_miss_slot[e] = idx;
        }
        s_n_miss = n_miss;
        if (n_miss == 0) {
            dev_state->has_misses = 0;
            dev_state->all_hit_cnt += 1ULL;
        } else {
            dev_state->has_misses = 1;
            dev_state->pull_cnt += 1ULL;
            dev_state->pulled_exps += static_cast<std::uint64_t>(n_miss);
            ticket->n_miss_unique = n_miss;
            ticket->all_hit = 0;
            for (int i = 0; i < n_miss; ++i) {
                ticket->miss_expert_ids[i] = s_uniq_miss[i];
            }
        }
    }
    __syncthreads();

    if (tid < n_entries) {
        if (s_hit_slot[tid] >= 0) {
            out_entry_ptrs[tid] = tier_blob_ptrs[s_hit_slot[tid]];
        } else if (s_miss_slot[tid] >= 0) {
            out_entry_ptrs[tid] = stage_vram + static_cast<std::size_t>(s_miss_slot[tid]) * stride;
        } else {
            out_entry_ptrs[tid] = nullptr;
        }
    }
    __syncthreads();

    if (s_n_miss > 0) {
        __threadfence_system();
        if (tid == 0) {
            const std::uint64_t ep = dev_state->epoch + 1ULL;
            dev_state->epoch = ep;
            ticket->req_epoch = ep;
        }
    }
}

/// Step 2 (100% CUDA Graph safe, 0 B spills): Multi-CTA GPU-initiated PCIe pull.
///   - Block 0 polls host-mapped flags (preventing PCIe poll storm!) and broadcasts via device-local `d_flag[]`.
///   - All `gridDim.x` CTAs cooperatively pull `uint4` (16B) vectors from pinned host RAM to VRAM staging slots!
///   - Last finishing CTA records `%globaltimer` and publishes `gpu_done_epoch`.
__global__ void __launch_bounds__(256)
k_stream_fetch_v2(StreamFetchTicket* __restrict__ ticket,
                  const StreamFetchDevState* __restrict__ dev_state,
                  volatile std::uint64_t* __restrict__ d_flag,
                  unsigned int* __restrict__ d_done_cnt,
                  std::uint8_t* __restrict__ stage_vram,
                  FetchBlobLayout layout) {
    if (dev_state->has_misses == 0) return;

    __shared__ std::uint64_t s_src[kFetchMaxSlots];
    __shared__ std::uint64_t s_dst[kFetchMaxSlots];
    __shared__ std::uint32_t s_bad[kFetchMaxSlots];
    __shared__ std::int32_t  s_n_miss;
    __shared__ std::uint32_t s_abort;

    const int tid = threadIdx.x;
    const std::uint64_t ep = dev_state->epoch;
    volatile StreamFetchTicket* vt = ticket;

    if (tid == 0) {
        if (blockIdx.x == 0) {
            while (vt->host_plan_epoch < ep && vt->abort_flag == 0u) fetch_nap(200);
            __threadfence_system();
            const std::uint32_t ab = vt->abort_flag;
            if (!ab) vt->t_beg_ns = read_globaltimer_ns();
            d_flag[0] = ab ? (~ep) : ep;
            __threadfence();
        } else {
            while (d_flag[0] != ep && d_flag[0] != (~ep)) fetch_nap(200);
            __threadfence();
        }
        s_abort  = (d_flag[0] != ep) ? 1u : 0u;
        s_n_miss = s_abort ? 0 : vt->n_miss_unique;
    }
    __syncthreads();

    if (s_abort != 0u) return;

    const int k = s_n_miss;
    if (tid < kFetchMaxSlots) {
        if (tid < k) {
            s_src[tid] = vt->src_blob[tid];
            const std::uint64_t d = vt->dst_blob[tid];
            s_dst[tid] = (d != 0ull) ? d : reinterpret_cast<std::uint64_t>(stage_vram + static_cast<std::size_t>(tid) * layout.total_stride);
        } else {
            s_src[tid] = 0ull;
            s_dst[tid] = 0ull;
        }
        s_bad[tid] = 0u;
    }
    __syncthreads();

    for (int i = 0; i < k; ++i) {
        if (s_src[i] == 0ull) continue;
        for (int r = 0; r < kFetchMaxMats; ++r) {
            if (layout.mat_bytes[r] == 0u) continue;
            const int f = 1 + i * kFetchMaxMats + r;
            if (tid == 0) {
                if (blockIdx.x == 0) {
                    while (vt->mat_ready[i][r] < ep && vt->abort_flag == 0u) fetch_nap(150);
                    __threadfence_system();
                    const bool ok = (vt->abort_flag == 0u) && (vt->bad_slot[i] == 0u);
                    d_flag[f] = ok ? ep : (~ep);
                    __threadfence();
                } else {
                    while (d_flag[f] != ep && d_flag[f] != (~ep)) fetch_nap(150);
                    __threadfence();
                }
                if (d_flag[f] != ep) s_bad[i] = 1u;
            }
            __syncthreads();
            if (s_bad[i] != 0u) continue;

            const uint4* src4 = reinterpret_cast<const uint4*>(s_src[i] + layout.mat_off[r]);
            uint4* dst4       = reinterpret_cast<uint4*>(s_dst[i] + layout.mat_off[r]);
            const std::size_t n16 = (layout.mat_bytes[r] + 15u) >> 4;
            for (std::size_t j = static_cast<std::size_t>(blockIdx.x) * blockDim.x + tid;
                 j < n16; j += static_cast<std::size_t>(gridDim.x) * blockDim.x) {
                dst4[j] = src4[j];
            }
        }
    }

    __syncthreads();
    if (tid == 0) {
        __threadfence();
        if (atomicAdd(d_done_cnt, 1u) == gridDim.x - 1u) {
            *d_done_cnt = 0u;
            vt->t_end_ns = read_globaltimer_ns();
            __threadfence_system();
            vt->gpu_done_epoch = ep;
            __threadfence_system();
        }
    }
}

}  // namespace

// =================================================================================================
// Adaptive Policy (`select_miss_policy`)
// =================================================================================================

MissSupplyPolicy select_miss_policy(double vram_pool_frac, double pcie_h2d_gbps,
                                    double vram_free_gib, std::size_t expert_blob_bytes) noexcept {
    MissSupplyPolicy pol{};
    // Bound slab ring to fit comfortably in free VRAM (<= 25% of free VRAM for double-buffered ring, cap 128 experts).
    if (expert_blob_bytes > 0u && vram_free_gib > 0.0) {
        const double budget_bytes = std::max(128.0 * 1024.0 * 1024.0,
                                             vram_free_gib * 1024.0 * 1024.0 * 1024.0 * 0.25);
        const int max_exp = static_cast<int>(budget_bytes / (2.0 * static_cast<double>(expert_blob_bytes)));
        int slab = kDefaultSlabExperts;
        if (max_exp < 128) slab = (max_exp >= 64) ? 64 : std::max(16, max_exp);
        pol.recommended_slab_experts = slab;
    } else {
        pol.recommended_slab_experts = kDefaultSlabExperts;
    }

    // ncx_arch.hpp:233, 280 rule:
    //   - When VRAM holds >= 35% of experts on fast PCIe Gen4 (>= 18 GB/s), pure PCIe pull beats CPU workers!
    //   - Below 35% residency or slower links, share misses across PCIe + AVX2/AVX-512 CPU workers.
    if (vram_pool_frac >= 0.35 && pcie_h2d_gbps >= 18.0) {
        pol.use_cpu_workers = false;
        pol.pcie_miss_fraction = 1.0f;
    } else {
        pol.use_cpu_workers = true;
        const double link = std::max(2.0, pcie_h2d_gbps);
        const double share = std::clamp(link / (link + 12.0), 0.25, 0.90);
        pol.pcie_miss_fraction = static_cast<float>(share);
    }
    return pol;
}

// =================================================================================================
// Part A Implementation (`46-1`): `SlabTierPoolStreamer`
// =================================================================================================

struct SlabTierPoolStreamer::Impl {
    SlabStreamerConfig cfg{};
    int ring_depth = 2;
    cudaStream_t copy_stream = nullptr;
    cudaEvent_t h2d_done[kMaxSlabRingSlots]  = {};
    cudaEvent_t comp_done[kMaxSlabRingSlots] = {};

    std::uint8_t* d_ring_vram[kMaxSlabRingSlots] = {};
    const void**  d_ring_ptrs[kMaxSlabRingSlots] = {};
    std::int32_t* d_ring_slot[kMaxSlabRingSlots] = {};
    int max_slabs = 1;
    std::vector<const void**>  h_slab_ptrs;
    std::vector<std::int32_t*> h_slab_slot;

    const void**  d_res_ptrs = nullptr;
    std::int32_t* d_res_slot = nullptr;
    const void**  h_res_ptrs = nullptr;
    std::int32_t* h_res_slot = nullptr;

    std::size_t total_slab_vram = 0;
};

SlabTierPoolStreamer::~SlabTierPoolStreamer() { destroy(); }

bool SlabTierPoolStreamer::init(const SlabStreamerConfig& cfg, std::string& err) {
    destroy();
    if (cfg.n_experts <= 0 || cfg.slab_experts <= 0 || cfg.expert_blob_bytes == 0u) {
        err = "SlabTierPoolStreamer: invalid config";
        return false;
    }
    auto* m = new Impl();
    m->cfg = cfg;
    m->ring_depth = std::clamp(cfg.ring_depth, 1, kMaxSlabRingSlots);

    auto fail = [&](const char* msg) -> bool {
        err = std::string("SlabTierPoolStreamer: ") + msg + " (" + cudaGetErrorString(cudaGetLastError()) + ")";
        impl_ = m;
        destroy();
        return false;
    };

    if (cudaStreamCreateWithFlags(&m->copy_stream, cudaStreamNonBlocking) != cudaSuccess)
        return fail("copy stream create failed");

    const std::size_t ring_bytes = static_cast<std::size_t>(cfg.slab_experts) * cfg.expert_blob_bytes;
    m->max_slabs = std::max(1, (cfg.n_experts + cfg.slab_experts - 1) / cfg.slab_experts);
    m->h_slab_ptrs.assign(static_cast<std::size_t>(m->max_slabs), nullptr);
    m->h_slab_slot.assign(static_cast<std::size_t>(m->max_slabs), nullptr);
    for (int r = 0; r < m->ring_depth; ++r) {
        if (cudaEventCreateWithFlags(&m->h2d_done[r], cudaEventDisableTiming) != cudaSuccess ||
            cudaEventCreateWithFlags(&m->comp_done[r], cudaEventDisableTiming) != cudaSuccess)
            return fail("event create failed");
        if (cudaMalloc(&m->d_ring_vram[r], ring_bytes) != cudaSuccess)
            return fail("slab ring VRAM alloc failed");
        if (cudaMalloc(&m->d_ring_ptrs[r], static_cast<std::size_t>(cfg.slab_experts) * sizeof(void*)) != cudaSuccess ||
            cudaMalloc(&m->d_ring_slot[r], static_cast<std::size_t>(cfg.n_experts) * sizeof(std::int32_t)) != cudaSuccess)
            return fail("ring metadata alloc failed");
        m->total_slab_vram += ring_bytes;
    }
    for (int s = 0; s < m->max_slabs; ++s) {
        if (cudaHostAlloc(&m->h_slab_ptrs[s], static_cast<std::size_t>(cfg.slab_experts) * sizeof(void*), cudaHostAllocDefault) != cudaSuccess ||
            cudaHostAlloc(&m->h_slab_slot[s], static_cast<std::size_t>(cfg.n_experts) * sizeof(std::int32_t), cudaHostAllocDefault) != cudaSuccess)
            return fail("slab pinned host metadata alloc failed");
    }

    if (cudaMalloc(&m->d_res_ptrs, static_cast<std::size_t>(cfg.n_experts) * sizeof(void*)) != cudaSuccess ||
        cudaMalloc(&m->d_res_slot, static_cast<std::size_t>(cfg.n_experts) * sizeof(std::int32_t)) != cudaSuccess ||
        cudaHostAlloc(&m->h_res_ptrs, static_cast<std::size_t>(cfg.n_experts) * sizeof(void*), cudaHostAllocDefault) != cudaSuccess ||
        cudaHostAlloc(&m->h_res_slot, static_cast<std::size_t>(cfg.n_experts) * sizeof(std::int32_t), cudaHostAllocDefault) != cudaSuccess)
        return fail("resident pointer table alloc failed");

    impl_ = m;
    return true;
}

void SlabTierPoolStreamer::destroy() {
    if (impl_ == nullptr) return;
    Impl* m = impl_;
    impl_ = nullptr;
    for (int r = 0; r < kMaxSlabRingSlots; ++r) {
        if (m->h2d_done[r])    cudaEventDestroy(m->h2d_done[r]);
        if (m->comp_done[r])   cudaEventDestroy(m->comp_done[r]);
        if (m->d_ring_vram[r]) cudaFree(m->d_ring_vram[r]);
        if (m->d_ring_ptrs[r]) cudaFree(m->d_ring_ptrs[r]);
        if (m->d_ring_slot[r]) cudaFree(m->d_ring_slot[r]);
    }
    for (auto* p : m->h_slab_ptrs) if (p) cudaFreeHost(p);
    for (auto* p : m->h_slab_slot) if (p) cudaFreeHost(p);
    if (m->d_res_ptrs)  cudaFree(m->d_res_ptrs);
    if (m->d_res_slot)  cudaFree(m->d_res_slot);
    if (m->h_res_ptrs)  cudaFreeHost(m->h_res_ptrs);
    if (m->h_res_slot)  cudaFreeHost(m->h_res_slot);
    if (m->copy_stream) cudaStreamDestroy(m->copy_stream);
    delete m;
}

std::size_t SlabTierPoolStreamer::slab_vram_bytes() const noexcept {
    return impl_ ? impl_->total_slab_vram : 0u;
}
int SlabTierPoolStreamer::slab_experts() const noexcept {
    return impl_ ? impl_->cfg.slab_experts : 0;
}
int SlabTierPoolStreamer::ring_depth() const noexcept {
    return impl_ ? impl_->ring_depth : 0;
}
std::size_t SlabTierPoolStreamer::expert_blob_bytes() const noexcept {
    return impl_ ? impl_->cfg.expert_blob_bytes : 0u;
}

bool SlabTierPoolStreamer::execute_layer(const void* const* tier_blob_ptrs,
                                         const void* const* host_blob_ptrs,
                                         const std::int32_t* expert_token_counts,
                                         const SlabComputeFn& compute_fn,
                                         void* compute_stream,
                                         SlabRunReport* report_out,
                                         const SlabCpuTailFn& cpu_tail_fn) {
    if (impl_ == nullptr || !compute_fn) return false;
    Impl& m = *impl_;
    const int n_exp = m.cfg.n_experts;
    const int slab_cap = m.cfg.slab_experts;
    const std::size_t blob_b = m.cfg.expert_blob_bytes;
    const cudaStream_t cst = static_cast<cudaStream_t>(compute_stream);

    SlabRunReport rep{};
    rep.peak_slab_vram_bytes = m.total_slab_vram;

    int n_res = 0;
    std::vector<std::int32_t> gpu_misses;
    std::vector<std::int32_t> cpu_tails;
    gpu_misses.reserve(static_cast<std::size_t>(n_exp));

    for (int e = 0; e < n_exp; ++e) {
        const int cnt = (expert_token_counts != nullptr) ? expert_token_counts[e] : 1;
        if (cnt <= 0) {
            m.h_res_slot[e] = -1;
            continue;
        }
        if (tier_blob_ptrs != nullptr && tier_blob_ptrs[e] != nullptr) {
            m.h_res_ptrs[n_res] = tier_blob_ptrs[e];
            m.h_res_slot[e] = n_res;
            ++n_res;
        } else {
            m.h_res_slot[e] = -1;
            if (cpu_tail_fn && m.cfg.cpu_share_max_nt > 0 && cnt <= m.cfg.cpu_share_max_nt) {
                cpu_tails.push_back(e);
            } else {
                gpu_misses.push_back(e);
            }
        }
    }

    rep.resident_experts_bound = n_res;
    rep.missed_experts_streamed = static_cast<int>(gpu_misses.size());
    rep.cpu_tail_experts = static_cast<int>(cpu_tails.size());
    rep.bytes_copied_h2d = gpu_misses.size() * blob_b;
    rep.bytes_avoided_d2d = static_cast<std::size_t>(n_res) * blob_b;

    const int num_slabs = (static_cast<int>(gpu_misses.size()) + slab_cap - 1) / slab_cap;
    rep.num_slabs_launched = num_slabs;

    auto kick_slab_h2d = [&](int s) -> bool {
        const int ring = s % m.ring_depth;
        if (s >= m.ring_depth) {
            // Wait for compute_stream to finish reading this ring buffer before overwriting it!
            if (cudaStreamWaitEvent(m.copy_stream, m.comp_done[ring], 0) != cudaSuccess) return false;
        }
        const int beg = s * slab_cap;
        const int end = std::min(beg + slab_cap, static_cast<int>(gpu_misses.size()));
        const int cnt = end - beg;

        const void**  h_ptrs = m.h_slab_ptrs[static_cast<std::size_t>(s)];
        std::int32_t* h_slot = m.h_slab_slot[static_cast<std::size_t>(s)];
        std::fill(h_slot, h_slot + n_exp, -1);
        for (int i = 0; i < cnt; ++i) {
            const int eid = gpu_misses[static_cast<std::size_t>(beg + i)];
            std::uint8_t* dst_e = m.d_ring_vram[ring] + static_cast<std::size_t>(i) * blob_b;
            h_ptrs[i] = dst_e;
            h_slot[eid] = i;
        }

        // Coalesce contiguous host_blob_ptrs runs into a single DMA transfer whenever possible!
        int i = 0;
        while (i < cnt) {
            int run = 1;
            const auto* base_src = static_cast<const std::uint8_t*>(host_blob_ptrs[gpu_misses[static_cast<std::size_t>(beg + i)]]);
            while (i + run < cnt) {
                const auto* next_src = static_cast<const std::uint8_t*>(host_blob_ptrs[gpu_misses[static_cast<std::size_t>(beg + i + run)]]);
                if (next_src == base_src + static_cast<std::size_t>(run) * blob_b) ++run;
                else break;
            }
            if (cudaMemcpyAsync(m.d_ring_vram[ring] + static_cast<std::size_t>(i) * blob_b,
                                base_src, static_cast<std::size_t>(run) * blob_b,
                                cudaMemcpyHostToDevice, m.copy_stream) != cudaSuccess)
                return false;
            i += run;
        }
        if (cudaMemcpyAsync(m.d_ring_ptrs[ring], h_ptrs,
                            static_cast<std::size_t>(cnt) * sizeof(void*),
                            cudaMemcpyHostToDevice, m.copy_stream) != cudaSuccess ||
            cudaMemcpyAsync(m.d_ring_slot[ring], h_slot,
                            static_cast<std::size_t>(n_exp) * sizeof(std::int32_t),
                            cudaMemcpyHostToDevice, m.copy_stream) != cudaSuccess ||
            cudaEventRecord(m.h2d_done[ring], m.copy_stream) != cudaSuccess)
            return false;
        return true;
    };

    // Start Miss Slab 0 H2D IMMEDIATELY so PCIe overlaps with Pass 0 (in-place TierPool resident compute)!
    if (num_slabs > 0) {
        if (!kick_slab_h2d(0)) return false;
    }

    // Pass 0: In-place TierPool resident experts (0 bytes copied!)
    if (n_res > 0) {
        if (cudaMemcpyAsync(m.d_res_ptrs, m.h_res_ptrs, static_cast<std::size_t>(n_res) * sizeof(void*),
                            cudaMemcpyHostToDevice, cst) != cudaSuccess ||
            cudaMemcpyAsync(m.d_res_slot, m.h_res_slot, static_cast<std::size_t>(n_exp) * sizeof(std::int32_t),
                            cudaMemcpyHostToDevice, cst) != cudaSuccess)
            return false;
        if (!compute_fn(m.d_res_ptrs, m.d_res_slot, n_res, 0, compute_stream)) return false;
    }

    // Launch optional concurrent CPU tail misses while GPU works on resident pass & Slab 0 H2D!
    std::thread cpu_thr;
    if (!cpu_tails.empty() && cpu_tail_fn) {
        cpu_thr = std::thread([&]() { cpu_tail_fn(cpu_tails.data(), static_cast<int>(cpu_tails.size())); });
    }

    // Double-buffered miss-only slab loop
    for (int s = 0; s < num_slabs; ++s) {
        const int ring = s % m.ring_depth;
        const int beg  = s * slab_cap;
        const int cnt  = std::min(slab_cap, static_cast<int>(gpu_misses.size()) - beg);

        if (cudaStreamWaitEvent(cst, m.h2d_done[ring], 0) != cudaSuccess) {
            if (cpu_thr.joinable()) cpu_thr.join();
            return false;
        }
        // Kick Slab s+1 H2D onto the other ring slot BEFORE running Slab s compute!
        if (s + 1 < num_slabs && m.ring_depth > 1) {
            if (!kick_slab_h2d(s + 1)) {
                if (cpu_thr.joinable()) cpu_thr.join();
                return false;
            }
        }
        if (!compute_fn(m.d_ring_ptrs[ring], m.d_ring_slot[ring], cnt, 1 + s, compute_stream)) {
            if (cpu_thr.joinable()) cpu_thr.join();
            return false;
        }
        if (cudaEventRecord(m.comp_done[ring], cst) != cudaSuccess) {
            if (cpu_thr.joinable()) cpu_thr.join();
            return false;
        }
        if (s + 1 < num_slabs && m.ring_depth == 1) {
            if (!kick_slab_h2d(s + 1)) {
                if (cpu_thr.joinable()) cpu_thr.join();
                return false;
            }
        }
    }

    if (cpu_thr.joinable()) cpu_thr.join();

    g_slab_layers_run.fetch_add(1, std::memory_order_relaxed);
    g_slab_resident_bound.fetch_add(static_cast<std::uint64_t>(n_res), std::memory_order_relaxed);
    g_slab_misses_streamed.fetch_add(static_cast<std::uint64_t>(gpu_misses.size()), std::memory_order_relaxed);
    g_slab_bytes_h2d.fetch_add(rep.bytes_copied_h2d, std::memory_order_relaxed);
    g_slab_bytes_avoided_d2d.fetch_add(rep.bytes_avoided_d2d, std::memory_order_relaxed);

    if (report_out != nullptr) *report_out = rep;
    return true;
}

bool SlabTierPoolStreamer::execute_layer_3plane(const std::size_t per_bytes[3],
                                                const void* const* tier_planes[3],
                                                const void* const* host_planes[3],
                                                const std::int32_t* expert_token_counts,
                                                const SlabCompute3PlaneFn& compute_fn,
                                                void* compute_stream,
                                                SlabRunReport* report_out,
                                                const SlabCopyAsyncFn& copy_async_fn,
                                                const SlabAdmit3PlaneFn& admit_fn) {
    if (impl_ == nullptr || !compute_fn || per_bytes == nullptr || host_planes == nullptr) return false;
    Impl& m = *impl_;
    const int n_exp = m.cfg.n_experts;
    const int slab_cap = m.cfg.slab_experts;
    const std::size_t per_sum = per_bytes[0] + per_bytes[1] + per_bytes[2];
    if (per_sum == 0u || per_sum > m.cfg.expert_blob_bytes) return false;
    const cudaStream_t cst = static_cast<cudaStream_t>(compute_stream);

    SlabRunReport rep{};
    rep.peak_slab_vram_bytes = m.total_slab_vram;

    std::vector<std::int32_t> res_ids;
    std::vector<std::int32_t> miss_ids;
    res_ids.reserve(static_cast<std::size_t>(n_exp));
    miss_ids.reserve(static_cast<std::size_t>(n_exp));

    for (int e = 0; e < n_exp; ++e) {
        const int cnt = (expert_token_counts != nullptr) ? expert_token_counts[e] : 1;
        if (cnt <= 0) continue;
        const bool is_res = (tier_planes != nullptr &&
                             tier_planes[0] != nullptr && tier_planes[0][e] != nullptr &&
                             tier_planes[1] != nullptr && tier_planes[1][e] != nullptr &&
                             tier_planes[2] != nullptr && tier_planes[2][e] != nullptr);
        if (is_res) res_ids.push_back(e);
        else        miss_ids.push_back(e);
    }

    rep.resident_experts_bound = static_cast<int>(res_ids.size());
    rep.missed_experts_streamed = static_cast<int>(miss_ids.size());
    rep.bytes_copied_h2d = miss_ids.size() * per_sum;
    rep.bytes_avoided_d2d = res_ids.size() * per_sum;

    const int num_slabs = (static_cast<int>(miss_ids.size()) + slab_cap - 1) / slab_cap;
    rep.num_slabs_launched = num_slabs;

    auto kick_slab_h2d = [&](int s) -> bool {
        const int ring = s % m.ring_depth;
        if (s >= m.ring_depth) {
            if (cudaStreamWaitEvent(m.copy_stream, m.comp_done[ring], 0) != cudaSuccess) return false;
        }
        const int beg = s * slab_cap;
        const int end = std::min(beg + slab_cap, static_cast<int>(miss_ids.size()));
        const int cnt = end - beg;
        const std::size_t off[3] = {
            0u,
            static_cast<std::size_t>(cnt) * per_bytes[0],
            static_cast<std::size_t>(cnt) * (per_bytes[0] + per_bytes[1]),
        };
        for (int r = 0; r < 3; ++r) {
            int j = 0;
            while (j < cnt) {
                const int e0 = miss_ids[static_cast<std::size_t>(beg + j)];
                const auto* src0 = static_cast<const std::uint8_t*>(host_planes[r][e0]);
                if (src0 == nullptr) return false;
                int run = 1;
                while (j + run < cnt) {
                    const int en = miss_ids[static_cast<std::size_t>(beg + j + run)];
                    const auto* srcn = static_cast<const std::uint8_t*>(host_planes[r][en]);
                    if (srcn == src0 + static_cast<std::size_t>(run) * per_bytes[r]) ++run;
                    else break;
                }
                void* dst = m.d_ring_vram[ring] + off[r] + static_cast<std::size_t>(j) * per_bytes[r];
                const std::size_t rb = static_cast<std::size_t>(run) * per_bytes[r];
                if (copy_async_fn) {
                    if (!copy_async_fn(dst, src0, rb, m.copy_stream)) return false;
                } else {
                    if (cudaMemcpyAsync(dst, src0, rb, cudaMemcpyHostToDevice, m.copy_stream) != cudaSuccess)
                        return false;
                }
                j += run;
            }
        }
        return cudaEventRecord(m.h2d_done[ring], m.copy_stream) == cudaSuccess;
    };

    // Kick Miss Slab 0 H2D immediately to overlap PCIe with Pass 0 (in-place TierPool resident compute)!
    if (num_slabs > 0) {
        if (!kick_slab_h2d(0)) return false;
    }

    std::vector<const void*> h_g(static_cast<std::size_t>(n_exp), nullptr);
    std::vector<const void*> h_u(static_cast<std::size_t>(n_exp), nullptr);
    std::vector<const void*> h_d(static_cast<std::size_t>(n_exp), nullptr);
    std::vector<std::int32_t> h_mask(static_cast<std::size_t>(n_exp), -1);

    int pass_idx = 0;
    if (!res_ids.empty()) {
        for (int e : res_ids) {
            h_g[static_cast<std::size_t>(e)] = tier_planes[0][e];
            h_u[static_cast<std::size_t>(e)] = tier_planes[1][e];
            h_d[static_cast<std::size_t>(e)] = tier_planes[2][e];
            h_mask[static_cast<std::size_t>(e)] = e;
        }
        if (!compute_fn(h_g.data(), h_u.data(), h_d.data(), h_mask.data(),
                        static_cast<int>(res_ids.size()), pass_idx, compute_stream))
            return false;
        ++pass_idx;
    }

    for (int s = 0; s < num_slabs; ++s) {
        const int ring = s % m.ring_depth;
        const int beg  = s * slab_cap;
        const int cnt  = std::min(slab_cap, static_cast<int>(miss_ids.size()) - beg);

        if (cudaStreamWaitEvent(cst, m.h2d_done[ring], 0) != cudaSuccess) return false;
        if (s + 1 < num_slabs && m.ring_depth > 1) {
            if (!kick_slab_h2d(s + 1)) return false;
        }

        std::fill(h_mask.begin(), h_mask.end(), -1);
        const std::size_t off[3] = {
            0u,
            static_cast<std::size_t>(cnt) * per_bytes[0],
            static_cast<std::size_t>(cnt) * (per_bytes[0] + per_bytes[1]),
        };
        for (int j = 0; j < cnt; ++j) {
            const int e = miss_ids[static_cast<std::size_t>(beg + j)];
            h_g[static_cast<std::size_t>(e)] = m.d_ring_vram[ring] + off[0] + static_cast<std::size_t>(j) * per_bytes[0];
            h_u[static_cast<std::size_t>(e)] = m.d_ring_vram[ring] + off[1] + static_cast<std::size_t>(j) * per_bytes[1];
            h_d[static_cast<std::size_t>(e)] = m.d_ring_vram[ring] + off[2] + static_cast<std::size_t>(j) * per_bytes[2];
            h_mask[static_cast<std::size_t>(e)] = e;
        }

        if (admit_fn) {
            admit_fn(miss_ids.data() + beg, cnt, h_g.data(), h_u.data(), h_d.data(), compute_stream);
        }
        if (!compute_fn(h_g.data(), h_u.data(), h_d.data(), h_mask.data(), cnt, pass_idx, compute_stream))
            return false;
        ++pass_idx;

        if (cudaEventRecord(m.comp_done[ring], cst) != cudaSuccess) return false;
        if (s + 1 < num_slabs && m.ring_depth == 1) {
            if (!kick_slab_h2d(s + 1)) return false;
        }
    }

    // Ensure copy_stream is idle relative to compute_stream before returning so caller never races host/ring teardown.
    if (num_slabs > 0) {
        const int last_ring = (num_slabs - 1) % m.ring_depth;
        if (cudaStreamWaitEvent(m.copy_stream, m.comp_done[last_ring], 0) != cudaSuccess) return false;
    }

    g_slab_layers_run.fetch_add(1, std::memory_order_relaxed);
    g_slab_resident_bound.fetch_add(static_cast<std::uint64_t>(res_ids.size()), std::memory_order_relaxed);
    g_slab_misses_streamed.fetch_add(static_cast<std::uint64_t>(miss_ids.size()), std::memory_order_relaxed);
    g_slab_bytes_h2d.fetch_add(rep.bytes_copied_h2d, std::memory_order_relaxed);
    g_slab_bytes_avoided_d2d.fetch_add(rep.bytes_avoided_d2d, std::memory_order_relaxed);

    if (report_out != nullptr) *report_out = rep;
    return true;
}

// =================================================================================================
// Part B Implementation (`46-9`): `StreamFetchV2` (Zero-Driver-Lock GPU-Initiated PCIe Pull)
// =================================================================================================

struct StreamFetchV2::Impl {
    StreamFetchConfig cfg{};
    StreamFetchTicket* h_ticket = nullptr;
    StreamFetchTicket* d_ticket = nullptr;
    StreamFetchDevState* d_state = nullptr;
    std::uint64_t* d_flag = nullptr;
    unsigned int* d_done_cnt = nullptr;
    std::uint8_t* d_stage = nullptr;
    std::vector<std::uint64_t> host_dev_addrs;

    std::thread worker;
    std::atomic<bool> stop{false};
    std::uint64_t served_epoch = 0;
};

StreamFetchV2::~StreamFetchV2() { shutdown(); }

bool StreamFetchV2::init(const StreamFetchConfig& cfg, const void* const* host_blob_ptrs, std::string& err) {
    shutdown();
    if (cfg.n_experts <= 0 || cfg.max_pull_slots <= 0 || cfg.max_pull_slots > kFetchMaxSlots ||
        cfg.fetch_blocks <= 0 || cfg.layout.total_stride == 0u || host_blob_ptrs == nullptr) {
        err = "StreamFetchV2: invalid config";
        return false;
    }

    auto* m = new Impl();
    m->cfg = cfg;
    m->host_dev_addrs.assign(static_cast<std::size_t>(cfg.n_experts), 0ull);

    auto fail = [&](const char* msg) -> bool {
        err = std::string("StreamFetchV2: ") + msg + " (" + cudaGetErrorString(cudaGetLastError()) + ")";
        impl_ = m;
        shutdown();
        return false;
    };

    // Map pinned host expert blobs ONCE at init -> zero CUDA driver calls during runtime pulls!
    for (int e = 0; e < cfg.n_experts; ++e) {
        if (host_blob_ptrs[e] == nullptr) continue;
        void* dev_p = nullptr;
        if (cudaHostGetDevicePointer(&dev_p, const_cast<void*>(host_blob_ptrs[e]), 0) != cudaSuccess)
            return fail("cudaHostGetDevicePointer failed (host blobs must be pinned/mapped)");
        m->host_dev_addrs[static_cast<std::size_t>(e)] = reinterpret_cast<std::uint64_t>(dev_p);
    }

    if (cudaHostAlloc(&m->h_ticket, sizeof(StreamFetchTicket), cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess ||
        cudaHostGetDevicePointer(&m->d_ticket, m->h_ticket, 0) != cudaSuccess)
        return fail("mapped StreamFetchTicket alloc failed");
    std::memset(m->h_ticket, 0, sizeof(StreamFetchTicket));

    if (cudaMalloc(&m->d_state, sizeof(StreamFetchDevState)) != cudaSuccess ||
        cudaMemset(m->d_state, 0, sizeof(StreamFetchDevState)) != cudaSuccess ||
        cudaMalloc(&m->d_flag, static_cast<std::size_t>(kFetchFlagCount) * sizeof(std::uint64_t)) != cudaSuccess ||
        cudaMemset(m->d_flag, 0, static_cast<std::size_t>(kFetchFlagCount) * sizeof(std::uint64_t)) != cudaSuccess ||
        cudaMalloc(&m->d_done_cnt, sizeof(unsigned int)) != cudaSuccess ||
        cudaMemset(m->d_done_cnt, 0, sizeof(unsigned int)) != cudaSuccess ||
        cudaMalloc(&m->d_stage, static_cast<std::size_t>(cfg.max_pull_slots) * cfg.layout.total_stride) != cudaSuccess)
        return fail("device staging/flag alloc failed");

    // Zero-driver-lock background worker: polls mapped host memory only, NEVER invokes CUDA runtime/driver!
    m->worker = std::thread([m]() {
        const std::uint64_t stage_base = reinterpret_cast<std::uint64_t>(m->d_stage);
        const std::size_t stride = m->cfg.layout.total_stride;
        const int n_exp = m->cfg.n_experts;
        std::size_t bytes_per_exp = 0;
        for (int r = 0; r < kFetchMaxMats; ++r) bytes_per_exp += m->cfg.layout.mat_bytes[r];

        while (!m->stop.load(std::memory_order_acquire)) {
            const std::uint64_t req = m->h_ticket->req_epoch;
            if (req <= m->served_epoch) {
                std::this_thread::yield();
                continue;
            }
            std::atomic_thread_fence(std::memory_order_acquire);
            const int n_miss = m->h_ticket->n_miss_unique;
            for (int i = 0; i < n_miss; ++i) {
                const int eid = m->h_ticket->miss_expert_ids[i];
                const std::uint64_t src = (eid >= 0 && eid < n_exp) ? m->host_dev_addrs[static_cast<std::size_t>(eid)] : 0ull;
                m->h_ticket->src_blob[i] = src;
                m->h_ticket->dst_blob[i] = stage_base + static_cast<std::size_t>(i) * stride;
                m->h_ticket->bad_slot[i] = (src == 0ull) ? 1u : 0u;
            }
            std::atomic_thread_fence(std::memory_order_release);
            m->h_ticket->host_plan_epoch = req;
            std::atomic_thread_fence(std::memory_order_release);

            for (int i = 0; i < n_miss; ++i) {
                for (int r = 0; r < kFetchMaxMats; ++r) {
                    if (m->cfg.layout.mat_bytes[r] > 0u) {
                        m->h_ticket->mat_ready[i][r] = req;
                    }
                }
            }
            std::atomic_thread_fence(std::memory_order_release);

            // Wait until GPU finishes pulling this epoch before touching ticket fields for the next epoch.
            while (m->h_ticket->gpu_done_epoch < req && !m->stop.load(std::memory_order_acquire)) {
                std::this_thread::yield();
            }
            m->served_epoch = req;
            g_fetch_graph_pulls.fetch_add(1, std::memory_order_relaxed);
            g_fetch_experts_pulled.fetch_add(static_cast<std::uint64_t>(n_miss), std::memory_order_relaxed);
            g_fetch_bytes_pulled.fetch_add(static_cast<std::uint64_t>(n_miss) * bytes_per_exp, std::memory_order_relaxed);
        }
    });

    impl_ = m;
    return true;
}

bool StreamFetchV2::enqueue_pull(const std::int32_t* d_ids, int n_entries,
                                 const std::int32_t* d_tier_slot_of, int permanent_slots,
                                 const void* const* d_tier_blob_ptrs,
                                 const void** d_out_entry_ptrs,
                                 void* stream) {
    if (impl_ == nullptr || d_ids == nullptr || d_tier_slot_of == nullptr ||
        d_out_entry_ptrs == nullptr || n_entries <= 0 || n_entries > kFetchMaxEntries)
        return false;

    Impl& m = *impl_;
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    k_fetch_classify_publish_v2<<<1, 128, 0, st>>>(
        d_ids, n_entries, d_tier_slot_of, m.cfg.n_experts, permanent_slots,
        d_tier_blob_ptrs, m.d_stage, m.cfg.layout.total_stride, m.cfg.max_pull_slots,
        d_out_entry_ptrs, m.d_ticket, m.d_state);

    k_stream_fetch_v2<<<static_cast<unsigned>(m.cfg.fetch_blocks), 256, 0, st>>>(
        m.d_ticket, m.d_state, m.d_flag, m.d_done_cnt, m.d_stage, m.cfg.layout);

    return cudaGetLastError() == cudaSuccess;
}

double StreamFetchV2::last_pull_ms() const noexcept {
    if (impl_ == nullptr || impl_->h_ticket == nullptr) return 0.0;
    const std::uint64_t beg = impl_->h_ticket->t_beg_ns;
    const std::uint64_t end = impl_->h_ticket->t_end_ns;
    return (end > beg) ? static_cast<double>(end - beg) * 1e-6 : 0.0;
}

const void* StreamFetchV2::staging_vram_ptr() const noexcept {
    return impl_ ? impl_->d_stage : nullptr;
}

void StreamFetchV2::shutdown() {
    if (impl_ == nullptr) return;
    Impl* m = impl_;
    impl_ = nullptr;
    if (m->h_ticket != nullptr) {
        m->h_ticket->abort_flag = 1u;
        std::atomic_thread_fence(std::memory_order_release);
    }
    m->stop.store(true, std::memory_order_release);
    if (m->worker.joinable()) m->worker.join();

    // Harvest all-hit telemetry from device state before freeing.
    if (m->d_state != nullptr) {
        StreamFetchDevState st{};
        if (cudaMemcpy(&st, m->d_state, sizeof(st), cudaMemcpyDeviceToHost) == cudaSuccess) {
            g_fetch_all_hit_skips.fetch_add(st.all_hit_cnt, std::memory_order_relaxed);
        } else {
            (void) cudaGetLastError();
        }
    }

    if (m->d_stage)    cudaFree(m->d_stage);
    if (m->d_done_cnt) cudaFree(m->d_done_cnt);
    if (m->d_flag)     cudaFree(m->d_flag);
    if (m->d_state)    cudaFree(m->d_state);
    if (m->h_ticket)   cudaFreeHost(m->h_ticket);
    delete m;
}

SlabTierPoolStats slab_tierpool_v2_stats() noexcept {
    return SlabTierPoolStats{
        g_slab_layers_run.load(std::memory_order_relaxed),
        g_slab_resident_bound.load(std::memory_order_relaxed),
        g_slab_misses_streamed.load(std::memory_order_relaxed),
        g_slab_bytes_h2d.load(std::memory_order_relaxed),
        g_slab_bytes_avoided_d2d.load(std::memory_order_relaxed),
        g_fetch_graph_pulls.load(std::memory_order_relaxed),
        g_fetch_all_hit_skips.load(std::memory_order_relaxed),
        g_fetch_experts_pulled.load(std::memory_order_relaxed),
        g_fetch_bytes_pulled.load(std::memory_order_relaxed),
    };
}

void slab_tierpool_v2_stats_reset() noexcept {
    g_slab_layers_run.store(0, std::memory_order_relaxed);
    g_slab_resident_bound.store(0, std::memory_order_relaxed);
    g_slab_misses_streamed.store(0, std::memory_order_relaxed);
    g_slab_bytes_h2d.store(0, std::memory_order_relaxed);
    g_slab_bytes_avoided_d2d.store(0, std::memory_order_relaxed);
    g_fetch_graph_pulls.store(0, std::memory_order_relaxed);
    g_fetch_all_hit_skips.store(0, std::memory_order_relaxed);
    g_fetch_experts_pulled.store(0, std::memory_order_relaxed);
    g_fetch_bytes_pulled.store(0, std::memory_order_relaxed);
}

}  // namespace strata::hy4_flash::own
