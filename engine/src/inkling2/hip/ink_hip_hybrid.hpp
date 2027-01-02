// engine/src/inkling2/hip/ink_hip_hybrid.hpp
// Strata Predictive CPU/RAM Hybrid Engine for AMD HIP (8-16 GB discrete RDNA2/RDNA3/RDNA4 + DDR4/DDR5):
//   1. Coherent Host Doorbell + Spin-Wait AVX-512/AVX2 CPU Expert Worker Pool (computes RAM experts in parallel
//      with GPU VRAM experts and returns only 9 KB/tok instead of streaming 4.5 MB expert weights over PCIe!).
//   2. Early-Router + 3x-Loop Predictive Async DMA Prefetcher (hipMemcpyAsync on dedicated dma_stream_ into an
//      elastic VRAM cache slot ring with decayed-frequency promotion & per-slot hipEvent_t readiness).
//   3. Chunked Double-Buffered GPU Matrix-Core Expert Streaming during Prefill (overlaps PCIe H2D into
//      d_stage[2] with GPU unpack + hipBLASLt/WMMA compute on stream_!).
// MIT License - Copyright (c) 2026 Niko1221 and the Strata contributors.
#pragma once

#include "ink_hip_common.hip.h"
#include "ink_hip_promote_policy.h"
#include "strata/inkling2/inkling2_loop.hpp"
#include "strata/quant/sk_codecs.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <thread>
#include <vector>

namespace strata::inkling2::hip {

// STRATA_HIP_HYB_PROF=1: time split of the hybrid decode MoE step (B <= 16), printed every 480 MoE visits (10 tokens).
struct HybProf {
    bool on = false;
    double route_sync = 0, launch_to_wait = 0, cpu_wait = 0, rest = 0;   // seconds, summed
    long visits = 0, cpu_jobs = 0, gpu_visits = 0;
    static double now() {
        return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
    }
    HybProf() {
        const char* e = std::getenv("STRATA_HIP_HYB_PROF");
        on = e && e[0] == '1';
    }
    void report() {
        if (!on || visits % 480 != 0) return;
        const double n = static_cast<double>(visits) / 48.0;   // tokens
        std::fprintf(stderr,
                     "[hyb-prof] %ld visits: per token ms: route-sync %.2f | gpu+launch %.2f | cpu-wait %.2f | rest %.2f | cpu jobs/visit %.2f\n",
                     visits, route_sync / n * 1e3, launch_to_wait / n * 1e3, cpu_wait / n * 1e3, rest / n * 1e3,
                     static_cast<double>(cpu_jobs) / static_cast<double>(visits));
    }
};

// Persistent spin-wait CPU worker pool executing RAM-resident experts via strata::inkling2::eval_inkling2_expert_batch
// (AVX-512 VNNI / AVX2 / FMA) in parallel with GPU VRAM expert execution!
class HybridCpuExpertPool {
public:
    struct CpuJob {
        int dir_idx = -1;
        const uint8_t* body = nullptr;
        uint8_t gu_code = 0;
        uint8_t dn_code = 0;
        uint32_t dn_offset = 0;
        // Up to B tokens routed to this expert
        std::vector<int32_t> tok_idx;
        std::vector<float> tok_w;
    };

    ~HybridCpuExpertPool() { shutdown(); }

    void init(int num_threads = 0) {
        shutdown();
        const int hw = static_cast<int>(std::thread::hardware_concurrency());
        int nt = (num_threads > 0) ? num_threads : std::max(2, std::min(24, hw > 4 ? (hw / 2) : hw));
        n_threads_ = std::max(1, nt);
        stop_.store(false, std::memory_order_release);
        gen_.store(0, std::memory_order_release);
        done_count_.store(0, std::memory_order_release);
        workers_.reserve(n_threads_);
        for (int t = 0; t < n_threads_; ++t) {
            workers_.emplace_back([this, t]() { worker_loop(t); });
        }
    }

    void shutdown() {
        if (workers_.empty()) return;
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_.store(true, std::memory_order_release);
        }
        cv_.notify_all();
        for (auto& w : workers_) {
            if (w.joinable()) w.join();
        }
        workers_.clear();
        n_threads_ = 0;
    }

    // Non-blocking launch: dispatches all CPU jobs to the spin-wait pool while the GPU executes VRAM experts!
    void launch_async(const std::vector<CpuJob>* jobs, const float* x_in, float* y_accum,
                      int B, int D, int inter) {
        if (!jobs || jobs->empty() || workers_.empty()) {
            in_flight_ = false;
            return;
        }
        jobs_ = jobs;
        x_in_ = x_in;
        y_accum_ = y_accum;
        B_ = B;
        D_ = D;
        inter_ = inter;
        // Decode: only 2-4 RAM experts per layer, each used by one token. One thread per expert would leave most of
        // the cores idle, so split every expert's rows over several threads (bit-identical, see expert_m1_*).
        split_ = false;
        if (split_enabled_ && n_threads_ >= 2) {
            bool ok = true;
            for (const auto& j : *jobs) {
                const auto gu = static_cast<strata::quant::sk::SkCode>(j.gu_code);
                const auto dn = static_cast<strata::quant::sk::SkCode>(j.dn_code);
                if (j.tok_idx.size() != 1 || !j.body || (static_cast<size_t>(D) % 8) != 0 || (static_cast<size_t>(inter) % 64) != 0 ||
                    !strata::inkling2::expert_m1_splittable(gu, dn, j.body, static_cast<size_t>(D), static_cast<size_t>(inter))) {
                    ok = false;
                    break;
                }
            }
            if (ok) {
                const size_t nj = jobs->size();
                split_slices_ = std::max<size_t>(1, std::min<size_t>(16, (static_cast<size_t>(n_threads_) + nj - 1) / nj));
                split_ntask_ = static_cast<int>(nj * split_slices_);
                if (job_gu_.size() < nj * 2 * static_cast<size_t>(inter)) job_gu_.resize(nj * 2 * static_cast<size_t>(inter));
                if (job_act_.size() < nj * static_cast<size_t>(inter)) job_act_.resize(nj * static_cast<size_t>(inter));
                if (job_y_.size() < nj * static_cast<size_t>(D)) job_y_.resize(nj * static_cast<size_t>(D));
                for (int p = 0; p < 3; ++p) {
                    ph_next_[p].store(0, std::memory_order_relaxed);
                    ph_done_[p].store(0, std::memory_order_relaxed);
                }
                split_ = true;
            }
        }
        if (!split_) {
            if (static_cast<int>(thread_bufs_.size()) < n_threads_) {
                thread_bufs_.resize(n_threads_);
            }
            const size_t bd = static_cast<size_t>(B) * D;
            for (int t = 0; t < n_threads_; ++t) {
                if (thread_bufs_[t].size() < bd) thread_bufs_[t].resize(bd);
            }
        }
        next_job_.store(0, std::memory_order_relaxed);
        done_count_.store(0, std::memory_order_relaxed);
        in_flight_ = true;

        const uint64_t next_g = gen_.load(std::memory_order_relaxed) + 1;
        gen_.store(next_g, std::memory_order_release);
        if (sleeping_.load(std::memory_order_acquire) > 0) {
            std::lock_guard<std::mutex> lk(mu_);
            cv_.notify_all();
        }
    }

    // Waits for all CPU jobs to finish and reduces per-thread accumulators deterministically into y_accum[B, D]!
    void wait_and_reduce() {
        if (!in_flight_) return;
        while (done_count_.load(std::memory_order_acquire) < n_threads_) {
            std::this_thread::yield();
        }
        in_flight_ = false;
        const size_t bd = static_cast<size_t>(B_) * D_;
        std::memset(y_accum_, 0, bd * sizeof(float));
        if (split_) {
            // Fixed order (job order, which follows the routing), so the sum does not depend on thread timing.
            for (size_t ji = 0; ji < jobs_->size(); ++ji) {
                const CpuJob& job = (*jobs_)[ji];
                const float w = job.tok_w[0];
                const float* src = job_y_.data() + ji * static_cast<size_t>(D_);
                float* dst = y_accum_ + static_cast<size_t>(job.tok_idx[0]) * D_;
                for (int d = 0; d < D_; ++d) dst[d] += w * src[d];
            }
            return;
        }
        for (int t = 0; t < n_threads_; ++t) {
            if (!thread_touched_[t]) continue;
            const float* src = thread_bufs_[t].data();
            for (size_t i = 0; i < bd; ++i) y_accum_[i] += src[i];
        }
    }

    int num_threads() const noexcept { return n_threads_; }

private:
    // Three phases (gate/up rows, SITU, down rows) over (job, slice) tasks; every thread takes tasks until none are
    // left, then waits for the phase to finish (a task already taken always completes, so this cannot dead-lock).
    void run_split(int /*tid*/) {
        const size_t S = split_slices_;
        const size_t inter = static_cast<size_t>(inter_), D = static_cast<size_t>(D_);
        auto slice = [&](size_t total, size_t sl, size_t& a, size_t& b) {
            size_t chunk = (total + S - 1) / S;
            chunk = (chunk + 7) & ~size_t(7);            // multiples of 8 (also keeps dn row pairs together)
            a = std::min(total, sl * chunk);
            b = std::min(total, a + chunk);
        };
        for (int phase = 0; phase < 3; ++phase) {
            while (true) {
                const int t = ph_next_[phase].fetch_add(1, std::memory_order_relaxed);
                if (t >= split_ntask_) break;
                const size_t ji = static_cast<size_t>(t) / S, sl = static_cast<size_t>(t) % S;
                const CpuJob& job = (*jobs_)[ji];
                const auto gu_c = static_cast<strata::quant::sk::SkCode>(job.gu_code);
                const auto dn_c = static_cast<strata::quant::sk::SkCode>(job.dn_code);
                float* gu = job_gu_.data() + ji * 2 * inter;
                float* act = job_act_.data() + ji * inter;
                size_t a = 0, b = 0;
                if (phase == 0) {
                    slice(2 * inter, sl, a, b);
                    strata::inkling2::expert_m1_gu_rows(job.body, gu_c, x_in_ + static_cast<size_t>(job.tok_idx[0]) * D,
                                                        D, inter, a, b, gu);
                } else if (phase == 1) {
                    slice(inter, sl, a, b);
                    strata::inkling2::expert_m1_act(gu, a, b, act);
                } else {
                    slice(D, sl, a, b);
                    strata::inkling2::expert_m1_dn_rows(job.body, dn_c, job.dn_offset, act, D, inter, a, b,
                                                        job_y_.data() + ji * D);
                }
                ph_done_[phase].fetch_add(1, std::memory_order_release);
            }
            while (ph_done_[phase].load(std::memory_order_acquire) < split_ntask_) {
#if defined(__x86_64__) || defined(_M_X64)
                __builtin_ia32_pause();
#endif
            }
        }
    }

    void worker_loop(int tid) {
        uint64_t seen = 0;
        std::vector<float> x_gather;
        std::vector<float> y_local;
        while (true) {
            // Brief spin-wait (~200us) for ultra-low decode doorbell latency, then sleep on CV if idle
            uint64_t cur_g = gen_.load(std::memory_order_acquire);
            if (cur_g == seen) {
                for (int sp = 0; sp < 4000; ++sp) {
                    cur_g = gen_.load(std::memory_order_acquire);
                    if (cur_g != seen || stop_.load(std::memory_order_acquire)) break;
#if defined(__x86_64__) || defined(_M_X64)
                    __builtin_ia32_pause();
#endif
                }
            }
            if (cur_g == seen && !stop_.load(std::memory_order_acquire)) {
                sleeping_.fetch_add(1, std::memory_order_acq_rel);
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, [&]() {
                    return gen_.load(std::memory_order_acquire) != seen || stop_.load(std::memory_order_acquire);
                });
                sleeping_.fetch_sub(1, std::memory_order_acq_rel);
                cur_g = gen_.load(std::memory_order_acquire);
            }
            if (stop_.load(std::memory_order_acquire)) return;
            seen = cur_g;

            if (split_) {
                run_split(tid);
                done_count_.fetch_add(1, std::memory_order_release);
                continue;
            }

            const size_t bd = static_cast<size_t>(B_) * D_;
            float* tbuf = thread_bufs_[tid].data();
            bool touched = false;
            const int n_jobs = static_cast<int>(jobs_->size());
            while (true) {
                const int ji = next_job_.fetch_add(1, std::memory_order_relaxed);
                if (ji >= n_jobs) break;
                if (!touched) {
                    std::memset(tbuf, 0, bd * sizeof(float));
                    touched = true;
                }
                const CpuJob& job = (*jobs_)[ji];
                const int m = static_cast<int>(job.tok_idx.size());
                if (m <= 0 || !job.body) continue;

                const auto gu = static_cast<strata::quant::sk::SkCode>(job.gu_code);
                const auto dn = static_cast<strata::quant::sk::SkCode>(job.dn_code);
                if (m == 1) {
                    if (y_local.size() < static_cast<size_t>(D_)) y_local.resize(D_);
                    const int b = job.tok_idx[0];
                    const float w = job.tok_w[0];
                    strata::inkling2::eval_inkling2_expert(
                        job.body, gu, dn, job.dn_offset,
                        x_in_ + static_cast<size_t>(b) * D_, D_, inter_, y_local.data());
                    float* dst = tbuf + static_cast<size_t>(b) * D_;
                    for (int d = 0; d < D_; ++d) dst[d] += w * y_local[d];
                } else {
                    const size_t md = static_cast<size_t>(m) * D_;
                    if (x_gather.size() < md) x_gather.resize(md);
                    if (y_local.size() < md) y_local.resize(md);
                    for (int i = 0; i < m; ++i) {
                        std::memcpy(x_gather.data() + static_cast<size_t>(i) * D_,
                                    x_in_ + static_cast<size_t>(job.tok_idx[i]) * D_,
                                    static_cast<size_t>(D_) * sizeof(float));
                    }
                    strata::inkling2::eval_inkling2_expert_batch(
                        job.body, gu, dn, job.dn_offset,
                        x_gather.data(), m, D_, inter_, y_local.data());
                    for (int i = 0; i < m; ++i) {
                        const int b = job.tok_idx[i];
                        const float w = job.tok_w[i];
                        const float* src = y_local.data() + static_cast<size_t>(i) * D_;
                        float* dst = tbuf + static_cast<size_t>(b) * D_;
                        for (int d = 0; d < D_; ++d) dst[d] += w * src[d];
                    }
                }
            }
            thread_touched_[tid] = touched ? 1 : 0;
            done_count_.fetch_add(1, std::memory_order_release);
        }
    }

    int n_threads_ = 0;
    std::vector<std::thread> workers_;
    std::atomic<bool> stop_{false};
    std::atomic<uint64_t> gen_{0};
    std::atomic<int> next_job_{0};
    std::atomic<int> done_count_{0};
    std::atomic<int> sleeping_{0};
    std::mutex mu_;
    std::condition_variable cv_;

    bool in_flight_ = false;
    bool split_enabled_ = [] { const char* e = std::getenv("STRATA_HIP_CPU_SPLIT"); return !(e && e[0] == '0'); }();
    bool split_ = false;
    size_t split_slices_ = 1;
    int split_ntask_ = 0;
    std::atomic<int> ph_next_[3]{};
    std::atomic<int> ph_done_[3]{};
    std::vector<float> job_gu_, job_act_, job_y_;
    const std::vector<CpuJob>* jobs_ = nullptr;
    const float* x_in_ = nullptr;
    float* y_accum_ = nullptr;
    int B_ = 0, D_ = 0, inter_ = 0;
    std::vector<std::vector<float>> thread_bufs_;
    uint8_t thread_touched_[64]{};
};

// Elastic VRAM Cache Ring + 3x-Loop Predictive Async DMA Prefetcher + Double-Buffered Prefill Streamer!
class HipHybridController {
public:
    struct CacheSlot {
        int dir_idx = -1;
        uint64_t last_use = 0;
        hipEvent_t ready_ev = nullptr;
        hipEvent_t use_ev = nullptr;
        bool dma_in_flight = false;
        bool use_recorded = false;
    };

    ~HipHybridController() { release(); }

    bool init(size_t n_dir, size_t max_exp_bytes, size_t cache_budget_bytes, bool is_uma,
              int cpu_threads, std::string& err) {
        release();
        if (max_exp_bytes == 0) return true;
        is_uma_ = is_uma;
        slot_stride_ = (max_exp_bytes + 63u) & ~size_t(63u);

        if (hipStreamCreateWithFlags(&dma_stream_, hipStreamNonBlocking) != hipSuccess ||
            hipStreamCreateWithFlags(&d2h_stream_, hipStreamNonBlocking) != hipSuccess ||
            hipEventCreateWithFlags(&ev_route_done_, hipEventDisableTiming) != hipSuccess ||
            hipEventCreateWithFlags(&ev_d2h_done_, hipEventDisableTiming) != hipSuccess ||
            hipEventCreateWithFlags(&ev_step_exps_, hipEventDisableTiming) != hipSuccess ||
            hipEventCreateWithFlags(&ev_hy_copied_[0], hipEventDisableTiming) != hipSuccess ||
            hipEventCreateWithFlags(&ev_hy_copied_[1], hipEventDisableTiming) != hipSuccess) {
            err = "hybrid: failed to create dma/d2h streams";
            release();
            return false;
        }
        // Double-buffered GPU staging for chunked prefill Matrix-Core expert streaming!
        for (int i = 0; i < 2; ++i) {
            if (strata::hip_uma::alloc_gpu_buffer(d_stage_[i], slot_stride_, is_uma_) != hipSuccess ||
                hipEventCreateWithFlags(&stage_ev_[i], hipEventDisableTiming) != hipSuccess ||
                hipEventCreateWithFlags(&compute_ev_[i], hipEventDisableTiming) != hipSuccess) {
                err = "hybrid: failed to allocate double-buffered prefill staging";
                release();
                return false;
            }
        }

        // Elastic VRAM cache slot ring (carved out of vram_budget so --vram-experts-gb is strictly respected!)
        const int n_slots = static_cast<int>(cache_budget_bytes / slot_stride_);
        if (n_slots > 0) {
            const size_t ring_bytes = static_cast<size_t>(n_slots) * slot_stride_;
            if (strata::hip_uma::alloc_gpu_buffer(d_cache_ring_, ring_bytes, is_uma_) == hipSuccess) {
                slots_.resize(n_slots);
                for (int i = 0; i < n_slots; ++i) {
                    (void)hipEventCreateWithFlags(&slots_[i].ready_ev, hipEventDisableTiming);
                    (void)hipEventCreateWithFlags(&slots_[i].use_ev, hipEventDisableTiming);
                }
            }
        }
        dir_to_slot_.assign(n_dir, -1);
        decayed_freq_.assign(n_dir, 0.0f);

        // Coherent host doorbell & activation/output buffers (zero-copy mapped pinned memory!)
        if (!ensure_doorbell_cap(16, 2304, 8)) {
            err = "hybrid: failed to allocate coherent host doorbell buffers";
            release();
            return false;
        }
        cpu_pool_.init(cpu_threads);
        active_ = true;
        return true;
    }

    bool ensure_doorbell_cap(int B, int D, int top_k) {
        if (B <= db_cap_B_ && D <= db_cap_D_) return true;
        free_doorbell();
        const int nb = std::max(B, 16);
        const int nd = std::max(D, 2304);
        const unsigned flags = hipHostMallocCoherent | hipHostMallocMapped;
        if (hipHostMalloc(&h_x_,     static_cast<size_t>(nb) * nd * sizeof(float), flags) != hipSuccess ||
            hipHostMalloc(&h_y_[0],  static_cast<size_t>(nb) * nd * sizeof(float), flags) != hipSuccess ||
            hipHostMalloc(&h_y_[1],  static_cast<size_t>(nb) * nd * sizeof(float), flags) != hipSuccess ||
            hipHostMalloc(&h_ids_,   static_cast<size_t>(nb) * top_k * sizeof(int32_t), flags) != hipSuccess ||
            hipHostMalloc(&h_ws_,    static_cast<size_t>(nb) * top_k * sizeof(float), flags) != hipSuccess ||
            hipHostMalloc(&h_step_exps_, 128u * sizeof(GpuExpertDesc), flags) != hipSuccess ||
            strata::hip_uma::alloc_gpu_buffer(d_step_exps_, 128u * sizeof(GpuExpertDesc), is_uma_) != hipSuccess ||
            strata::hip_uma::alloc_gpu_buffer(d_cpu_y_, static_cast<size_t>(nb) * nd * sizeof(float), is_uma_) != hipSuccess) {
            free_doorbell();
            return false;
        }
        db_cap_B_ = nb;
        db_cap_D_ = nd;
        return true;
    }

    // Check if dir_idx is ready right now in the elastic VRAM cache ring.
    // Returns device pointer if resident, else nullptr.
    // #12288: In deterministic mode (!async_poll), use non-blocking GPU-side hipStreamWaitEvent(compute_stream)
    // instead of host-blocking hipEventSynchronize so CPU expert pool launches immediately in parallel!
    const uint8_t* probe_ready(int dir_idx, hipStream_t compute_stream = nullptr) noexcept {
        if (!active_ || dir_idx < 0 || dir_idx >= static_cast<int>(dir_to_slot_.size())) return nullptr;
        const int s = dir_to_slot_[dir_idx];
        if (s < 0) return nullptr;
        auto& sl = slots_[s];
        if (sl.dma_in_flight) {
            // #6671: deterministic placement by default; STRATA_INK_PROMOTE_ASYNC=1 polls (timing dependent)
            static const bool async_poll = ink_hip::ink_hip_promote_async_poll();
            if (async_poll) {
                if (hipEventQuery(sl.ready_ev) != hipSuccess) return nullptr;
                sl.dma_in_flight = false;
            } else if (compute_stream != nullptr) {
                if (hipEventQuery(sl.ready_ev) == hipSuccess) {
                    sl.dma_in_flight = false;
                } else {
                    (void)hipStreamWaitEvent(compute_stream, sl.ready_ev, 0);
                }
            } else {
                if (hipEventSynchronize(sl.ready_ev) != hipSuccess) return nullptr;
                sl.dma_in_flight = false;
            }
        }
        sl.last_use = ++clock_;
        ++cache_hits_;
        return d_cache_ring_.dev_ptr + static_cast<size_t>(s) * slot_stride_;
    }

    // Record that compute_stream finished reading any cache slot used in this MoE layer so future
    // LRU evictions on dma_stream_ wait in hardware before overwriting that slot.
    void mark_cache_used(int dir_idx, hipStream_t compute_stream) noexcept {
        if (!active_ || !compute_stream || dir_idx < 0 || dir_idx >= static_cast<int>(dir_to_slot_.size())) return;
        const int s = dir_to_slot_[dir_idx];
        if (s < 0) return;
        auto& sl = slots_[s];
        if (sl.use_ev && hipEventRecord(sl.use_ev, compute_stream) == hipSuccess) {
            sl.use_recorded = true;
        }
    }

    // Predictive async DMA prefetch into LRU elastic VRAM slot (triggered for 3x-loop core experts & hot RAM experts!)
    void prefetch_async(int dir_idx, const uint8_t* host_body, size_t body_bytes, bool is_core_loop_repeat) noexcept {
        if (!active_ || slots_.empty() || !host_body || body_bytes == 0 || body_bytes > slot_stride_) return;
        if (dir_idx < 0 || dir_idx >= static_cast<int>(dir_to_slot_.size())) return;

        // Decayed frequency tracking
        decayed_freq_[dir_idx] = decayed_freq_[dir_idx] * 0.96f + 1.0f;
        if (dir_to_slot_[dir_idx] >= 0) {
            slots_[dir_to_slot_[dir_idx]].last_use = ++clock_;
            return;
        }
        // Promote immediately on 3x-loop core passes (pass 0/1 -> will repeat in pass 1/2!) OR when hot (freq >= 1.8)
        if (!is_core_loop_repeat && decayed_freq_[dir_idx] < 1.8f) return;

        // #12288: In deterministic mode (!async_poll), choose the LRU victim purely by routing history
        // WITHOUT calling hipEventSynchronize on every slot in the ring (which stalled CPU+GPU on every layer!).
        static const bool async_poll = ink_hip::ink_hip_promote_async_poll();
        int victim = -1;
        uint64_t oldest = UINT64_MAX;
        for (int i = 0; i < static_cast<int>(slots_.size()); ++i) {
            auto& sl = slots_[i];
            if (async_poll && sl.dma_in_flight) {
                if (hipEventQuery(sl.ready_ev) != hipSuccess) continue;
                sl.dma_in_flight = false;
            }
            if (sl.dir_idx < 0) { victim = i; break; }
            if (sl.last_use < oldest) { oldest = sl.last_use; victim = i; }
        }
        if (victim < 0) return;

        auto& vsl = slots_[victim];
        // Wait only on the chosen victim's prior compute read (non-blocking GPU-side wait on dma_stream_).
        // Prior DMA on dma_stream_ is already strictly FIFO-ordered before the new hipMemcpyAsync!
        if (vsl.use_recorded && vsl.use_ev) {
            (void)hipStreamWaitEvent(dma_stream_, vsl.use_ev, 0);
            vsl.use_recorded = false;
        }
        if (vsl.dir_idx >= 0) dir_to_slot_[vsl.dir_idx] = -1;
        vsl.dir_idx = dir_idx;
        vsl.last_use = ++clock_;
        vsl.dma_in_flight = true;
        dir_to_slot_[dir_idx] = victim;

        uint8_t* dst = d_cache_ring_.dev_ptr + static_cast<size_t>(victim) * slot_stride_;
        if (hipMemcpyAsync(dst, host_body, body_bytes, hipMemcpyHostToDevice, dma_stream_) == hipSuccess) {
            (void)hipEventRecord(vsl.ready_ev, dma_stream_);
            ++prefetches_issued_;
        } else {
            dir_to_slot_[dir_idx] = -1;
            vsl.dir_idx = -1;
            vsl.dma_in_flight = false;
        }
    }

    // Async stage expert into double-buffered prefill slot (buf_idx in {0, 1}) on dma_stream_!
    // Waits for prior compute on slot (buf_idx & 1) before overwriting it -> 100% race-free double buffering!
    bool stage_prefill_async(int buf_idx, const uint8_t* host_body, size_t body_bytes, bool wait_prior_compute) noexcept {
        const int bi = buf_idx & 1;
        if (wait_prior_compute) {
            (void)hipStreamWaitEvent(dma_stream_, compute_ev_[bi], 0);
        }
        if (hipMemcpyAsync(d_stage_[bi].dev_ptr, host_body, body_bytes, hipMemcpyHostToDevice, dma_stream_) != hipSuccess) {
            return false;
        }
        return hipEventRecord(stage_ev_[bi], dma_stream_) == hipSuccess;
    }

    const uint8_t* wait_prefill_stage(int buf_idx, hipStream_t compute_stream) noexcept {
        const int bi = buf_idx & 1;
        (void)hipStreamWaitEvent(compute_stream, stage_ev_[bi], 0);
        return d_stage_[bi].dev_ptr;
    }

    void mark_prefill_compute_done(int buf_idx, hipStream_t compute_stream) noexcept {
        (void)hipEventRecord(compute_ev_[buf_idx & 1], compute_stream);
    }

    bool active() const noexcept { return active_; }
    size_t cache_slots() const noexcept { return slots_.size(); }
    size_t allocated_bytes() const noexcept {
        return d_cache_ring_.bytes + d_stage_[0].bytes + d_stage_[1].bytes + d_step_exps_.bytes + d_cpu_y_.bytes;
    }
    uint64_t cache_hits() const noexcept { return cache_hits_; }
    uint64_t prefetches_issued() const noexcept { return prefetches_issued_; }

    float* h_x() noexcept { return static_cast<float*>(h_x_); }
    float* h_y(int idx = 0) noexcept { return static_cast<float*>(h_y_[idx & 1]); }
    int32_t* h_ids() noexcept { return static_cast<int32_t*>(h_ids_); }
    float* h_ws() noexcept { return static_cast<float*>(h_ws_); }
    float* d_cpu_y() noexcept { return reinterpret_cast<float*>(d_cpu_y_.dev_ptr); }
    GpuExpertDesc* h_step_exps() noexcept { return static_cast<GpuExpertDesc*>(h_step_exps_); }
    GpuExpertDesc* d_step_exps() noexcept { return reinterpret_cast<GpuExpertDesc*>(d_step_exps_.dev_ptr); }
    hipStream_t dma_stream() noexcept { return dma_stream_; }
    hipStream_t d2h_stream() noexcept { return d2h_stream_; }
    hipEvent_t ev_route_done() noexcept { return ev_route_done_; }
    hipEvent_t ev_d2h_done() noexcept { return ev_d2h_done_; }
    hipEvent_t ev_hy_copied(int idx) noexcept { return ev_hy_copied_[idx & 1]; }
    void wait_step_exps_ready() noexcept {
        if (step_exps_used_ && ev_step_exps_) {
            (void)hipEventSynchronize(ev_step_exps_);
            step_exps_used_ = false;
        }
    }
    void mark_step_exps_copied(hipStream_t st) noexcept {
        if (ev_step_exps_) {
            (void)hipEventRecord(ev_step_exps_, st);
            step_exps_used_ = true;
        }
    }
    int next_hy_slot() noexcept {
        const int s = hy_cur_;
        hy_cur_ ^= 1;
        if (hy_used_[s] && ev_hy_copied_[s]) {
            (void)hipEventSynchronize(ev_hy_copied_[s]);
            hy_used_[s] = false;
        }
        return s;
    }
    void mark_hy_copied(int s, hipStream_t st) noexcept {
        const int i = s & 1;
        if (ev_hy_copied_[i]) {
            (void)hipEventRecord(ev_hy_copied_[i], st);
            hy_used_[i] = true;
        }
    }
    HybridCpuExpertPool& pool() noexcept { return cpu_pool_; }

    void release() {
        cpu_pool_.shutdown();
        if (dma_stream_) {
            (void)hipStreamSynchronize(dma_stream_);
            (void)hipStreamDestroy(dma_stream_);
            dma_stream_ = nullptr;
        }
        if (d2h_stream_) {
            (void)hipStreamSynchronize(d2h_stream_);
            (void)hipStreamDestroy(d2h_stream_);
            d2h_stream_ = nullptr;
        }
        if (ev_route_done_) { (void)hipEventDestroy(ev_route_done_); ev_route_done_ = nullptr; }
        if (ev_d2h_done_)   { (void)hipEventDestroy(ev_d2h_done_);   ev_d2h_done_ = nullptr; }
        if (ev_step_exps_)  { (void)hipEventDestroy(ev_step_exps_);  ev_step_exps_ = nullptr; }
        step_exps_used_ = false;
        for (int i = 0; i < 2; ++i) {
            if (ev_hy_copied_[i]) { (void)hipEventDestroy(ev_hy_copied_[i]); ev_hy_copied_[i] = nullptr; }
            hy_used_[i] = false;
        }
        for (int i = 0; i < 2; ++i) {
            if (stage_ev_[i]) { (void)hipEventDestroy(stage_ev_[i]); stage_ev_[i] = nullptr; }
            if (compute_ev_[i]) { (void)hipEventDestroy(compute_ev_[i]); compute_ev_[i] = nullptr; }
            strata::hip_uma::free_gpu_buffer(d_stage_[i]);
        }
        for (auto& sl : slots_) {
            if (sl.ready_ev) (void)hipEventDestroy(sl.ready_ev);
            if (sl.use_ev) (void)hipEventDestroy(sl.use_ev);
        }
        slots_.clear();
        strata::hip_uma::free_gpu_buffer(d_cache_ring_);
        dir_to_slot_.clear();
        decayed_freq_.clear();
        free_doorbell();
        active_ = false;
    }

private:
    void free_doorbell() {
        if (h_x_)    { (void)hipHostFree(h_x_);    h_x_ = nullptr; }
        if (h_y_[0]) { (void)hipHostFree(h_y_[0]); h_y_[0] = nullptr; }
        if (h_y_[1]) { (void)hipHostFree(h_y_[1]); h_y_[1] = nullptr; }
        if (h_ids_)  { (void)hipHostFree(h_ids_);  h_ids_ = nullptr; }
        if (h_ws_)   { (void)hipHostFree(h_ws_);   h_ws_ = nullptr; }
        if (h_step_exps_) { (void)hipHostFree(h_step_exps_); h_step_exps_ = nullptr; }
        strata::hip_uma::free_gpu_buffer(d_step_exps_);
        strata::hip_uma::free_gpu_buffer(d_cpu_y_);
        db_cap_B_ = db_cap_D_ = 0;
    }

    bool active_ = false;
    bool is_uma_ = false;
    size_t slot_stride_ = 0;
    hipStream_t dma_stream_ = nullptr;
    hipStream_t d2h_stream_ = nullptr;
    hipEvent_t ev_route_done_ = nullptr;
    hipEvent_t ev_d2h_done_ = nullptr;
    hipEvent_t ev_step_exps_ = nullptr;
    bool step_exps_used_ = false;
    hipEvent_t ev_hy_copied_[2]{};
    bool hy_used_[2]{false, false};
    int hy_cur_ = 0;
    strata::hip_uma::GpuBuffer d_stage_[2];
    hipEvent_t stage_ev_[2]{};
    hipEvent_t compute_ev_[2]{};
    strata::hip_uma::GpuBuffer d_cache_ring_;
    std::vector<CacheSlot> slots_;
    std::vector<int> dir_to_slot_;
    std::vector<float> decayed_freq_;
    uint64_t clock_ = 0;
    uint64_t cache_hits_ = 0;
    uint64_t prefetches_issued_ = 0;

    int db_cap_B_ = 0, db_cap_D_ = 0;
    void* h_x_ = nullptr;
    void* h_y_[2]{nullptr, nullptr};
    void* h_ids_ = nullptr;
    void* h_ws_ = nullptr;
    void* h_step_exps_ = nullptr;
    strata::hip_uma::GpuBuffer d_step_exps_;
    strata::hip_uma::GpuBuffer d_cpu_y_;
    HybridCpuExpertPool cpu_pool_;
};

}  // namespace strata::inkling2::hip
