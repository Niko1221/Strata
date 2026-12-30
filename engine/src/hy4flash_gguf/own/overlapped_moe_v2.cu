// Cleanroom C10: Zero-Doorbell Device-Scheduled W=1..8 Partial-VRAM Overlap (`OverlappedMoe v2`).
//
// Copyright (c) 2026 Niko1221 and the Strata contributors (MIT).
#include "strata/hy4flash_gguf/overlapped_moe_v2.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <thread>
#include <vector>

#include "strata/hy4flash_gguf/own_decode.hpp"

namespace strata::hy4_flash::own {
namespace {

std::atomic<std::uint64_t> g_ov2_layers_launched{0};
std::atomic<std::uint64_t> g_ov2_all_hit{0};
std::atomic<std::uint64_t> g_ov2_overlap{0};
std::atomic<std::uint64_t> g_ov2_zero_doorbell_tier0{0};
std::atomic<std::uint64_t> g_ov2_h2d_uniq{0};
std::atomic<std::uint64_t> g_ov2_cpu_uniq{0};
std::atomic<std::uint64_t> g_ov2_stall_h2d{0};
std::atomic<std::uint64_t> g_ov2_stall_cpu{0};

__device__ __forceinline__ void ov2_nap(unsigned ns) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    __nanosleep(ns);
#else
    (void) ns;
#endif
}

/// Device-side atomic counter state per layer (survives CUDA Graph replay with strictly monotonic epochs!).
struct Ov2LayerDevMeta {
    std::uint64_t miss_epoch = 0;      ///< Incremented ONLY on layers with >= 1 miss (all-hit skips host completely!)
    std::int32_t  has_h2d = 0;
    std::int32_t  has_cpu = 0;
    std::int32_t  h2d_cut = 24;
    std::uint64_t all_hit_cnt = 0;
    std::uint64_t overlap_cnt = 0;
    std::uint64_t h2d_uniq_cnt = 0;
    std::uint64_t cpu_uniq_cnt = 0;
};

/// Step 1: Classify `W * top_k` routed experts on GPU against `device_slot_of[]` in ~1.5 us:
///   - Tier-0 VRAM hits -> `hit_slot_ids[e]` (ready immediately for `verify_dedup_v2`, 0 host wait!)
///   - Unique misses -> split deterministically into PCIe H2D (`stage_slot_ids[e]`) + CPU (`cpu_entry_mask[]`).
///   - Zero-doorbell: when `n_miss == 0`, NEVER touches `ticket->request_epoch` (zero host wakeup & zero race!).
__global__ void __launch_bounds__(128) k_ov2_classify_publish(
    const std::int32_t* __restrict__ ids,
    const std::int32_t* __restrict__ device_slot_of,
    int n_experts, int permanent_slots,
    int n_tok, int top_k, int stage_cap,
    const float* __restrict__ x_fp32, int dim,
    float* __restrict__ x_host_mapped,
    std::int32_t* __restrict__ hit_slot_ids,
    std::int32_t* __restrict__ stage_slot_ids,
    Ov2LayerTicket* __restrict__ ticket,
    Ov2LayerDevMeta* __restrict__ meta) {
    __shared__ std::int32_t s_ids[kOv2MaxEntries];
    __shared__ std::int32_t s_hit[kOv2MaxEntries];
    __shared__ std::int32_t s_stage[kOv2MaxEntries];
    __shared__ std::int32_t s_uniq_miss[kOv2MaxEntries];
    __shared__ std::int32_t s_n_h2d;
    __shared__ std::int32_t s_n_cpu;

    const int tid = threadIdx.x;
    const int n_entries = n_tok * top_k;

    std::int32_t eid = -1;
    std::int32_t slot = -1;
    if (tid < n_entries) {
        eid = ids[tid];
        if (eid >= 0 && eid < n_experts) {
            const std::int32_t s = device_slot_of[eid];
            if (s >= 0 && s < permanent_slots) slot = s;
        }
    }
    s_ids[tid] = eid;
    s_hit[tid] = slot;
    s_stage[tid] = -1;
    __syncthreads();

    if (tid == 0) {
        int n_miss = 0;
        const int h2d_lim = min(stage_cap, max(0, meta->h2d_cut));

        for (int t = 0; t < kOv2MaxTokens; ++t) ticket->cpu_entry_mask[t] = 0u;

        for (int e = 0; e < n_entries; ++e) {
            ticket->cpu_entry_expert[e] = -1;
            if (s_hit[e] >= 0 || s_ids[e] < 0) continue;
            const std::int32_t m_id = s_ids[e];
            int idx = -1;
            for (int u = 0; u < n_miss; ++u) {
                if (s_uniq_miss[u] == m_id) { idx = u; break; }
            }
            if (idx < 0) {
                idx = n_miss;
                s_uniq_miss[n_miss++] = m_id;
            }
            if (idx < h2d_lim) {
                s_stage[e] = idx;
            } else {
                const int tok = e / top_k;
                const int rk  = e - tok * top_k;
                ticket->cpu_entry_mask[tok] |= (1u << rk);
                ticket->cpu_entry_expert[e] = m_id;
            }
        }

        const int n_h2d = min(n_miss, h2d_lim);
        const int n_cpu = n_miss - n_h2d;
        s_n_h2d = n_h2d;
        s_n_cpu = n_cpu;

        if (n_miss == 0) {
            meta->has_h2d = 0;
            meta->has_cpu = 0;
            meta->all_hit_cnt += 1ULL;
        } else {
            meta->has_h2d = (n_h2d > 0) ? 1 : 0;
            meta->has_cpu = (n_cpu > 0) ? 1 : 0;
            meta->overlap_cnt  += 1ULL;
            meta->h2d_uniq_cnt += static_cast<std::uint64_t>(n_h2d);
            meta->cpu_uniq_cnt += static_cast<std::uint64_t>(n_cpu);

            ticket->n_tok = n_tok;
            ticket->top_k = top_k;
            ticket->all_hit = 0;
            ticket->n_h2d_unique = n_h2d;
            ticket->n_cpu_unique = n_cpu;
            for (int i = 0; i < n_h2d; ++i) ticket->h2d_expert_ids[i] = s_uniq_miss[i];
            for (int i = 0; i < n_cpu; ++i) ticket->cpu_expert_ids[i] = s_uniq_miss[n_h2d + i];
        }
    }
    __syncthreads();

    if (tid < n_entries) {
        hit_slot_ids[tid] = s_hit[tid];
        stage_slot_ids[tid] = s_stage[tid];
    }

    // Copy FP32 token activations into mapped host buffer ONLY when CPU workers own >= 1 miss!
    if (s_n_cpu > 0 && x_host_mapped != nullptr) {
        const int total_f = n_tok * dim;
        for (int i = tid; i < total_f; i += blockDim.x) {
            x_host_mapped[i] = x_fp32[i];
        }
    }
    __syncthreads();

    if (s_n_h2d > 0 || s_n_cpu > 0) {
        __threadfence_system();
        if (tid == 0) {
            const std::uint64_t ep = meta->miss_epoch + 1ULL;
            meta->miss_epoch = ep;
            ticket->request_epoch = ep;
        }
    }
}

/// Step 2a: Drain async H2D staging completion (runs AFTER Tier-0 VRAM resident verify_dedup!).
/// Returns immediately on all-hit or CPU-only miss layers.
__global__ void __launch_bounds__(32) k_ov2_wait_h2d(
    Ov2LayerTicket* __restrict__ ticket,
    const Ov2LayerDevMeta* __restrict__ meta) {
    if (threadIdx.x != 0) return;
    if (meta->has_h2d == 0) return;
    const std::uint64_t want = meta->miss_epoch;
    const long long t0 = clock64();
    while (ticket->h2d_ready_epoch < want && ticket->abort_flag == 0u) {
        ov2_nap(64);
    }
    const unsigned long long dt = static_cast<unsigned long long>(clock64() - t0);
    ticket->stall_cycles_h2d += dt;
    __threadfence_system();
}

/// Step 2b: Drain CPU miss results and scatter into `parts_out` (runs AFTER staged H2D verify_dedup!).
__global__ void __launch_bounds__(256) k_ov2_wait_cpu_scatter(
    Ov2LayerTicket* __restrict__ ticket,
    const Ov2LayerDevMeta* __restrict__ meta,
    const float* __restrict__ cpu_parts_mapped,
    float* __restrict__ parts_out,
    int n_entries, int top_k, int dim) {
    if (meta->has_cpu == 0) return;
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        const std::uint64_t want = meta->miss_epoch;
        const long long t0 = clock64();
        while (ticket->cpu_ready_epoch < want && ticket->abort_flag == 0u) {
            ov2_nap(64);
        }
        const unsigned long long dt = static_cast<unsigned long long>(clock64() - t0);
        ticket->stall_cycles_cpu += dt;
    }
    // Single-block CTA guarantees all threads observe the acquire fence before reading mapped CPU parts!
    __syncthreads();
    __threadfence_system();
    if (ticket->abort_flag != 0u) return;

    for (int e = 0; e < n_entries; ++e) {
        const int tok = e / top_k;
        const int rk  = e - tok * top_k;
        if ((ticket->cpu_entry_mask[tok] & (1u << rk)) == 0u) continue;
        const float* src = cpu_parts_mapped + static_cast<std::size_t>(e) * dim;
        float* dst       = parts_out        + static_cast<std::size_t>(e) * dim;
        for (int i = threadIdx.x; i < dim; i += blockDim.x) {
            dst[i] = src[i];
        }
    }
}

/// Step 3: Publish GPU completion epoch so staging slots are guaranteed safe before next replay.
__global__ void __launch_bounds__(32) k_ov2_mark_done(
    Ov2LayerTicket* __restrict__ ticket,
    const Ov2LayerDevMeta* __restrict__ meta) {
    if (threadIdx.x != 0) return;
    if (meta->has_h2d == 0 && meta->has_cpu == 0) return;
    __threadfence_system();
    ticket->gpu_done_epoch = meta->miss_epoch;
}

__global__ void __launch_bounds__(32) k_ov2_set_cut(Ov2LayerDevMeta* meta, int cut) {
    if (threadIdx.x == 0) meta->h2d_cut = cut;
}

}  // namespace

struct OverlappedMoeV2::Impl {
    Ov2Config cfg{};
    std::vector<Ov2LayerDesc> layers;
    Ov2CpuMissFn cpu_fn;
    int device_id = 0;

    cudaStream_t copy_stream = nullptr;
    std::thread worker;
    std::atomic<bool> stop_worker{false};
    std::atomic<std::uint64_t> active_jobs{0};

    // Per-layer mapped tickets + mapped CPU activation/parts buffers + device staging slots.
    std::vector<Ov2LayerTicket*> h_tickets;
    std::vector<Ov2LayerTicket*> d_tickets;
    std::vector<Ov2LayerDevMeta*> d_meta;
    std::vector<std::uint64_t> host_served_epoch;

    std::vector<float*> h_x_mapped;
    std::vector<float*> d_x_mapped;
    std::vector<float*> h_cpu_parts;
    std::vector<float*> d_cpu_parts;

    // Shared device scratch per layer (100% CUDA Graph safe — fixed addresses!)
    std::vector<void*> d_stage_gate;
    std::vector<void*> d_stage_up;
    std::vector<void*> d_stage_down;
    std::vector<std::int32_t*> d_hit_slots;
    std::vector<std::int32_t*> d_stage_slots;
    std::vector<void*> d_plan_hit_ws;
    std::vector<void*> d_plan_stage_ws;
    std::vector<void*> d_xq;
    std::vector<void*> d_hq;

    void worker_loop() {
        cudaSetDevice(device_id);
        while (!stop_worker.load(std::memory_order_acquire)) {
            bool did_work = false;
            for (int il = 0; il < cfg.n_layers; ++il) {
                Ov2LayerTicket* tk = h_tickets[static_cast<std::size_t>(il)];
                const std::uint64_t req = tk->request_epoch;
                std::atomic_thread_fence(std::memory_order_acquire);
                if (req <= host_served_epoch[static_cast<std::size_t>(il)]) continue;
                did_work = true;
                active_jobs.fetch_add(1, std::memory_order_acq_rel);

                const auto& ld = layers[static_cast<std::size_t>(il)];
                const int n_h2d = tk->n_h2d_unique;
                const int n_cpu = tk->n_cpu_unique;

                // 1. Issue ALL async PCIe H2D staging copies FIRST on copy_stream so DMA starts immediately
                //    in parallel with BOTH Tier-0 GPU compute AND CPU worker execution!
                if (n_h2d > 0) {
                    auto* sg = static_cast<char*>(d_stage_gate[static_cast<std::size_t>(il)]);
                    auto* su = static_cast<char*>(d_stage_up[static_cast<std::size_t>(il)]);
                    auto* sd = static_cast<char*>(d_stage_down[static_cast<std::size_t>(il)]);
                    const auto* hg = static_cast<const char*>(ld.host_gate);
                    const auto* hu = static_cast<const char*>(ld.host_up);
                    const auto* hd = static_cast<const char*>(ld.host_down);
                    for (int s = 0; s < n_h2d; ++s) {
                        const int eid = tk->h2d_expert_ids[s];
                        cudaMemcpyAsync(sg + static_cast<std::size_t>(s) * ld.gate_stride,
                                        hg + static_cast<std::size_t>(eid) * ld.gate_stride,
                                        ld.gate_stride, cudaMemcpyHostToDevice, copy_stream);
                        cudaMemcpyAsync(su + static_cast<std::size_t>(s) * ld.up_stride,
                                        hu + static_cast<std::size_t>(eid) * ld.up_stride,
                                        ld.up_stride, cudaMemcpyHostToDevice, copy_stream);
                        cudaMemcpyAsync(sd + static_cast<std::size_t>(s) * ld.down_stride,
                                        hd + static_cast<std::size_t>(eid) * ld.down_stride,
                                        ld.down_stride, cudaMemcpyHostToDevice, copy_stream);
                    }
                }

                // 2. While DMA runs over PCIe, execute CPU misses concurrently!
                if (n_cpu > 0 && cpu_fn) {
                    cpu_fn(il, *tk, h_x_mapped[static_cast<std::size_t>(il)],
                           h_cpu_parts[static_cast<std::size_t>(il)], cfg.dim);
                    std::atomic_thread_fence(std::memory_order_release);
                    tk->cpu_ready_epoch = req;
                }

                // 3. Complete H2D DMA copies and publish h2d_ready_epoch.
                if (n_h2d > 0) {
                    cudaStreamSynchronize(copy_stream);
                    std::atomic_thread_fence(std::memory_order_release);
                    tk->h2d_ready_epoch = req;
                }

                host_served_epoch[static_cast<std::size_t>(il)] = req;
                active_jobs.fetch_sub(1, std::memory_order_acq_rel);
            }
            if (!did_work) std::this_thread::yield();
        }
    }

    void teardown() {
        for (auto* tk : h_tickets) {
            if (tk) {
                std::atomic_thread_fence(std::memory_order_release);
                tk->abort_flag = 1u;
            }
        }
        stop_worker.store(true, std::memory_order_release);
        if (worker.joinable()) worker.join();
        if (copy_stream) { cudaStreamSynchronize(copy_stream); cudaStreamDestroy(copy_stream); copy_stream = nullptr; }

        for (auto* p : h_tickets) if (p) cudaFreeHost(p);
        for (auto* p : h_x_mapped) if (p) cudaFreeHost(p);
        for (auto* p : h_cpu_parts) if (p) cudaFreeHost(p);
        for (auto* p : d_meta) if (p) cudaFree(p);
        for (auto* p : d_stage_gate) if (p) cudaFree(p);
        for (auto* p : d_stage_up) if (p) cudaFree(p);
        for (auto* p : d_stage_down) if (p) cudaFree(p);
        for (auto* p : d_hit_slots) if (p) cudaFree(p);
        for (auto* p : d_stage_slots) if (p) cudaFree(p);
        for (auto* p : d_plan_hit_ws) if (p) cudaFree(p);
        for (auto* p : d_plan_stage_ws) if (p) cudaFree(p);
        for (auto* p : d_xq) if (p) cudaFree(p);
        for (auto* p : d_hq) if (p) cudaFree(p);
        h_tickets.clear(); d_tickets.clear(); d_meta.clear();
        h_x_mapped.clear(); d_x_mapped.clear(); h_cpu_parts.clear(); d_cpu_parts.clear();
        d_stage_gate.clear(); d_stage_up.clear(); d_stage_down.clear();
        d_hit_slots.clear(); d_stage_slots.clear();
        d_plan_hit_ws.clear(); d_plan_stage_ws.clear();
        d_xq.clear(); d_hq.clear();
    }

    ~Impl() { teardown(); }
};

OverlappedMoeV2::~OverlappedMoeV2() { shutdown(); }

void OverlappedMoeV2::shutdown() {
    delete impl_;
    impl_ = nullptr;
}

bool OverlappedMoeV2::init(const Ov2Config& cfg, const Ov2LayerDesc* layers, Ov2CpuMissFn cpu_fn, std::string& err) {
    shutdown();
    if (cfg.n_layers <= 0 || layers == nullptr || cfg.dim <= 0 || cfg.ff <= 0 ||
        cfg.max_tokens <= 0 || cfg.max_tokens > kOv2MaxTokens ||
        cfg.top_k <= 0 || cfg.top_k > kOv2MaxTopK || cfg.stage_slots <= 0 || cfg.stage_slots > kOv2MaxStage) {
        err = "OverlappedMoeV2::init: invalid configuration";
        return false;
    }

    auto* st = new Impl();
    st->cfg = cfg;
    st->layers.assign(layers, layers + cfg.n_layers);
    st->cpu_fn = std::move(cpu_fn);
    cudaGetDevice(&st->device_id);

    auto fail = [&](const char* msg, cudaError_t e) {
        err = std::string("OverlappedMoeV2::init: ") + msg + " (" + cudaGetErrorString(e) + ")";
        delete st;
        return false;
    };

    cudaError_t e = cudaStreamCreateWithFlags(&st->copy_stream, cudaStreamNonBlocking);
    if (e != cudaSuccess) return fail("create copy_stream", e);

    const int n_ent = cfg.max_tokens * cfg.top_k;
    const std::size_t plan_b = verify_dedup_plan_bytes(n_ent);
    const std::size_t xq_b   = act_size(cfg.dim, cfg.max_tokens);
    const std::size_t hq_b   = act_size(cfg.ff, n_ent);

    st->h_tickets.resize(cfg.n_layers, nullptr);
    st->d_tickets.resize(cfg.n_layers, nullptr);
    st->d_meta.resize(cfg.n_layers, nullptr);
    st->host_served_epoch.resize(cfg.n_layers, 0ULL);
    st->h_x_mapped.resize(cfg.n_layers, nullptr);
    st->d_x_mapped.resize(cfg.n_layers, nullptr);
    st->h_cpu_parts.resize(cfg.n_layers, nullptr);
    st->d_cpu_parts.resize(cfg.n_layers, nullptr);
    st->d_stage_gate.resize(cfg.n_layers, nullptr);
    st->d_stage_up.resize(cfg.n_layers, nullptr);
    st->d_stage_down.resize(cfg.n_layers, nullptr);
    st->d_hit_slots.resize(cfg.n_layers, nullptr);
    st->d_stage_slots.resize(cfg.n_layers, nullptr);
    st->d_plan_hit_ws.resize(cfg.n_layers, nullptr);
    st->d_plan_stage_ws.resize(cfg.n_layers, nullptr);
    st->d_xq.resize(cfg.n_layers, nullptr);
    st->d_hq.resize(cfg.n_layers, nullptr);

    for (int il = 0; il < cfg.n_layers; ++il) {
        const auto bi = static_cast<std::size_t>(il);
        const auto& ld = st->layers[bi];
        const std::size_t gs = std::max(cfg.max_gate_stride, ld.gate_stride);
        const std::size_t us = std::max(cfg.max_up_stride, ld.up_stride);
        const std::size_t ds = std::max(cfg.max_down_stride, ld.down_stride);

        if ((e = cudaHostAlloc(&st->h_tickets[bi], sizeof(Ov2LayerTicket), cudaHostAllocMapped)) != cudaSuccess ||
            (e = cudaHostGetDevicePointer(&st->d_tickets[bi], st->h_tickets[bi], 0)) != cudaSuccess ||
            (e = cudaHostAlloc(&st->h_x_mapped[bi], static_cast<std::size_t>(cfg.max_tokens) * cfg.dim * sizeof(float), cudaHostAllocMapped)) != cudaSuccess ||
            (e = cudaHostGetDevicePointer(&st->d_x_mapped[bi], st->h_x_mapped[bi], 0)) != cudaSuccess ||
            (e = cudaHostAlloc(&st->h_cpu_parts[bi], static_cast<std::size_t>(n_ent) * cfg.dim * sizeof(float), cudaHostAllocMapped)) != cudaSuccess ||
            (e = cudaHostGetDevicePointer(&st->d_cpu_parts[bi], st->h_cpu_parts[bi], 0)) != cudaSuccess) {
            return fail("mapped host buffers", e);
        }
        new (st->h_tickets[bi]) Ov2LayerTicket{};

        if ((e = cudaMalloc(&st->d_meta[bi], sizeof(Ov2LayerDevMeta))) != cudaSuccess ||
            (e = cudaMalloc(&st->d_stage_gate[bi], static_cast<std::size_t>(cfg.stage_slots) * gs)) != cudaSuccess ||
            (e = cudaMalloc(&st->d_stage_up[bi],   static_cast<std::size_t>(cfg.stage_slots) * us)) != cudaSuccess ||
            (e = cudaMalloc(&st->d_stage_down[bi], static_cast<std::size_t>(cfg.stage_slots) * ds)) != cudaSuccess ||
            (e = cudaMalloc(&st->d_hit_slots[bi],   static_cast<std::size_t>(n_ent) * sizeof(std::int32_t))) != cudaSuccess ||
            (e = cudaMalloc(&st->d_stage_slots[bi], static_cast<std::size_t>(n_ent) * sizeof(std::int32_t))) != cudaSuccess ||
            (e = cudaMalloc(&st->d_plan_hit_ws[bi], plan_b)) != cudaSuccess ||
            (e = cudaMalloc(&st->d_plan_stage_ws[bi], plan_b)) != cudaSuccess ||
            (e = cudaMalloc(&st->d_xq[bi], xq_b)) != cudaSuccess ||
            (e = cudaMalloc(&st->d_hq[bi], hq_b)) != cudaSuccess) {
            return fail("device staging buffers", e);
        }
        Ov2LayerDevMeta init_meta{};
        init_meta.h2d_cut = std::clamp(cfg.h2d_max_unique, 0, cfg.stage_slots);
        cudaMemcpy(st->d_meta[bi], &init_meta, sizeof(init_meta), cudaMemcpyHostToDevice);
    }

    st->worker = std::thread([st] { st->worker_loop(); });
    impl_ = st;
    return true;
}

void OverlappedMoeV2::set_h2d_cut(int h2d_max_unique) noexcept {
    if (!impl_) return;
    const int cut = std::clamp(h2d_max_unique, 0, impl_->cfg.stage_slots);
    impl_->cfg.h2d_max_unique = cut;
    for (int il = 0; il < impl_->cfg.n_layers; ++il) {
        k_ov2_set_cut<<<1, 32>>>(impl_->d_meta[static_cast<std::size_t>(il)], cut);
    }
}

bool OverlappedMoeV2::enqueue_layer(int layer, const float* x_fp32, const std::int32_t* ids,
                                    const float* rw, const float* shared_opt,
                                    int n_tok, float* parts_out, float* latent_out,
                                    void* compute_stream) {
    if (!impl_ || layer < 0 || layer >= impl_->cfg.n_layers) return false;
    if (!x_fp32 || !ids || !parts_out || n_tok <= 0 || n_tok > impl_->cfg.max_tokens) return false;

    const auto bi = static_cast<std::size_t>(layer);
    const auto& ld = impl_->layers[bi];
    const int top_k = impl_->cfg.top_k;
    const int n_ent = n_tok * top_k;
    auto s = static_cast<cudaStream_t>(compute_stream);

    // 1. Classify hits vs misses on GPU and publish miss ticket immediately (ZERO host wait!).
    k_ov2_classify_publish<<<1, 128, 0, s>>>(
        ids, ld.device_slot_of, ld.n_experts, ld.permanent_slots,
        n_tok, top_k, impl_->cfg.stage_slots,
        x_fp32, impl_->cfg.dim, impl_->d_x_mapped[bi],
        impl_->d_hit_slots[bi], impl_->d_stage_slots[bi],
        impl_->d_tickets[bi], impl_->d_meta[bi]);

    // 2. Quantize activations ONCE (`n_tok` rows -> 16x less traffic, 0-ULP Rule-E).
    quantize_act(x_fp32, impl_->d_xq[bi], impl_->cfg.dim, n_tok, compute_stream);

    // 3. Immediately compute ALL Tier-0 VRAM resident hits via `verify_dedup_v2`
    //    CONCURRENTLY while host DMA copies H2D misses and CPU workers compute tail misses!
    const auto hit_plan = make_verify_dedup_plan(impl_->d_plan_hit_ws[bi], n_ent);
    if (!verify_dedup_moe_run(ld.gate_type, ld.up_type, ld.down_type,
                              ld.vram_gate, ld.gate_stride,
                              ld.vram_up,   ld.up_stride,
                              ld.vram_down, ld.down_stride,
                              impl_->d_xq[bi], impl_->d_hit_slots[bi], n_tok, top_k,
                              impl_->cfg.dim, impl_->cfg.ff, impl_->cfg.swiglu_clamp,
                              impl_->d_hq[bi], parts_out, hit_plan, compute_stream)) {
        return false;
    }

    // 4. Drain async H2D staging completion & compute staged miss experts with EXACT SAME `verify_dedup_v2`!
    //    (0-ULP bit-exact with 100%-resident execution; empty-phase exits on cycle 1 when has_h2d == 0!)
    k_ov2_wait_h2d<<<1, 32, 0, s>>>(impl_->d_tickets[bi], impl_->d_meta[bi]);
    const auto stage_plan = make_verify_dedup_plan(impl_->d_plan_stage_ws[bi], n_ent);
    if (!verify_dedup_moe_run(ld.gate_type, ld.up_type, ld.down_type,
                              impl_->d_stage_gate[bi], ld.gate_stride,
                              impl_->d_stage_up[bi],   ld.up_stride,
                              impl_->d_stage_down[bi], ld.down_stride,
                              impl_->d_xq[bi], impl_->d_stage_slots[bi], n_tok, top_k,
                              impl_->cfg.dim, impl_->cfg.ff, impl_->cfg.swiglu_clamp,
                              impl_->d_hq[bi], parts_out, stage_plan, compute_stream)) {
        return false;
    }

    // 5. Drain CPU worker misses & scatter into `parts_out` (instant return when has_cpu == 0!).
    k_ov2_wait_cpu_scatter<<<1, 256, 0, s>>>(
        impl_->d_tickets[bi], impl_->d_meta[bi], impl_->d_cpu_parts[bi],
        parts_out, n_ent, top_k, impl_->cfg.dim);

    // 6. Mark staging slots safe before next replay of this layer.
    k_ov2_mark_done<<<1, 32, 0, s>>>(impl_->d_tickets[bi], impl_->d_meta[bi]);

    // 7. Optional exact weighted combine across top_k experts.
    if (latent_out != nullptr && rw != nullptr) {
        moe_combine_multi(parts_out, rw, shared_opt, latent_out,
                          impl_->cfg.dim, top_k, n_tok, compute_stream);
    }

    g_ov2_layers_launched.fetch_add(1, std::memory_order_relaxed);
    return cudaGetLastError() == cudaSuccess;
}

void OverlappedMoeV2::drain_host() {
    if (!impl_) return;
    cudaDeviceSynchronize();
    while (impl_->active_jobs.load(std::memory_order_acquire) != 0ULL) {
        std::this_thread::yield();
    }
    // Fold per-layer GPU counters into global stats once cleanly on drain.
    const auto snap = snapshot_stats();
    g_ov2_all_hit.store(snap.all_hit_fast_layers, std::memory_order_relaxed);
    g_ov2_overlap.store(snap.overlap_layers, std::memory_order_relaxed);
    g_ov2_h2d_uniq.store(snap.h2d_unique_experts, std::memory_order_relaxed);
    g_ov2_cpu_uniq.store(snap.cpu_unique_experts, std::memory_order_relaxed);
    g_ov2_stall_h2d.store(snap.gpu_stall_cycles_h2d, std::memory_order_relaxed);
    g_ov2_stall_cpu.store(snap.gpu_stall_cycles_cpu, std::memory_order_relaxed);
}

OverlappedMoeV2Stats OverlappedMoeV2::snapshot_stats() const noexcept {
    OverlappedMoeV2Stats s{};
    if (!impl_) return s;
    s.layers_launched = g_ov2_layers_launched.load(std::memory_order_relaxed);
    for (int il = 0; il < impl_->cfg.n_layers; ++il) {
        const auto bi = static_cast<std::size_t>(il);
        Ov2LayerDevMeta m{};
        if (cudaMemcpy(&m, impl_->d_meta[bi], sizeof(m), cudaMemcpyDeviceToHost) == cudaSuccess) {
            s.all_hit_fast_layers += m.all_hit_cnt;
            s.overlap_layers      += m.overlap_cnt;
            s.h2d_unique_experts  += m.h2d_uniq_cnt;
            s.cpu_unique_experts  += m.cpu_uniq_cnt;
        }
        s.gpu_stall_cycles_h2d += impl_->h_tickets[bi]->stall_cycles_h2d;
        s.gpu_stall_cycles_cpu += impl_->h_tickets[bi]->stall_cycles_cpu;
    }
    return s;
}

OverlappedMoeV2Stats overlapped_moe_v2_stats() noexcept {
    OverlappedMoeV2Stats s{};
    s.layers_launched            = g_ov2_layers_launched.load(std::memory_order_relaxed);
    s.all_hit_fast_layers        = g_ov2_all_hit.load(std::memory_order_relaxed);
    s.overlap_layers             = g_ov2_overlap.load(std::memory_order_relaxed);
    s.zero_doorbell_tier0_layers = g_ov2_zero_doorbell_tier0.load(std::memory_order_relaxed);
    s.h2d_unique_experts         = g_ov2_h2d_uniq.load(std::memory_order_relaxed);
    s.cpu_unique_experts         = g_ov2_cpu_uniq.load(std::memory_order_relaxed);
    s.gpu_stall_cycles_h2d       = g_ov2_stall_h2d.load(std::memory_order_relaxed);
    s.gpu_stall_cycles_cpu       = g_ov2_stall_cpu.load(std::memory_order_relaxed);
    return s;
}

void overlapped_moe_v2_stats_reset() noexcept {
    g_ov2_layers_launched.store(0, std::memory_order_relaxed);
    g_ov2_all_hit.store(0, std::memory_order_relaxed);
    g_ov2_overlap.store(0, std::memory_order_relaxed);
    g_ov2_zero_doorbell_tier0.store(0, std::memory_order_relaxed);
    g_ov2_h2d_uniq.store(0, std::memory_order_relaxed);
    g_ov2_cpu_uniq.store(0, std::memory_order_relaxed);
    g_ov2_stall_h2d.store(0, std::memory_order_relaxed);
    g_ov2_stall_cpu.store(0, std::memory_order_relaxed);
}

void overlapped_moe_v2_record_tier0_layer(std::uint64_t delta) noexcept {
    g_ov2_zero_doorbell_tier0.fetch_add(delta, std::memory_order_relaxed);
}

}  // namespace strata::hy4_flash::own
