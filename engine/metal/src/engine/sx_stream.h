// metal/src/engine/sx_stream.h - Hot-expert LRU streaming arena for Qwen4-35B-A3B .strata experts on tight-RAM Macs.
//
// When Section 4 of a .strata file (e.g. 11.34 GiB for Qwen4-35B-A3B Compact) plus dense weights does not fit Metal's
// working set (11.84 GiB on a 16 GB Mac), wrapping the whole .strata file triggers kIOGPUCommandBufferCallbackErrorOutOfMemory.
// Instead, SxStream keeps the .strata file open via POSIX pread(), allocates a bounded hot-expert Metal arena partitioned
// into exact 16 KiB-aligned size classes, pre-fills it in Section 4's hotness order, and updates SxDescH::ptr on demand
// at per-layer router cuts (both decode and prompt).
#pragma once

#include "mtl_rt.h"

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <mutex>
#include <string>
#include <sys/sysctl.h>
#include <thread>
#include <unistd.h>
#include <vector>

namespace strata_metal {

struct SxDescH {
    uint64_t ptr;
    int32_t gu, dn, dn_off, body;
};

class SxStream {
public:
    ~SxStream() { close(); }

    void close() {
        stop_pool();
        if (fd_ >= 0) {
            ::close(fd_);
            fd_ = -1;
        }
        if (cx_) {
            for (auto& p : pools_) {
                if (p.buf.handle) {
                    cx_->keep_resident(p.buf, false);
                    cx_->free(p.buf);
                }
            }
            pools_.clear();
            cx_ = nullptr;
        }
    }

    static bool wanted(size_t sx_len, size_t dense_bytes, const mtl::Context& cx) {
        if (const char* e = std::getenv("STRATA_METAL_STREAM"); e && *e) {
            if (std::string(e) == "0") return false;
            if (std::string(e) == "1") return true;
        }
        const size_t rws = (size_t) cx.recommended_working_set();
        if (rws == 0) return false;
        // Require ~1.8 GiB headroom for KV cache, scratch, prompt buffers, and WindowServer.
        const size_t need = sx_len + dense_bytes + (size_t) (1800ull << 20);
        return need > rws;
    }

    bool init(mtl::Context& cx, const std::string& path, uint64_t sec4_off, uint64_t sec4_len,
              int layers, int nexp, const std::vector<SxDescH>& raw_desc, size_t dense_bytes,
              SxDescH* gpu_desc, std::string& err) {
        if (nexp <= 0 || nexp > 256) {
            err = "sx_stream: unsupported expert count " + std::to_string(nexp);
            return false;
        }
        cx_ = &cx;
        sec4_off_ = sec4_off;
        layers_ = layers;
        nexp_ = nexp;
        const size_t want = raw_desc.size();
        file_off_.resize(want);
        body_.resize(want);
        cls_of_.resize(want, -1);
        slot_of_.assign(want, -1);
        pin_step_.assign(want, 0);

        fd_ = ::open(path.c_str(), O_RDONLY);
        if (fd_ < 0) {
            err = "sx_stream: cannot open " + path;
            return false;
        }
        (void) ::fcntl(fd_, F_NOCACHE, 1);

        // Discover exact unique expert sizes (16 KiB-aligned) and per-layer maxima per class.
        std::vector<size_t> uniq_sz;
        for (size_t i = 0; i < want; ++i) {
            file_off_[i] = raw_desc[i].ptr;
            body_[i] = (size_t) raw_desc[i].body;
            const size_t aligned = (body_[i] + 16383ull) & ~16383ull;
            if (std::find(uniq_sz.begin(), uniq_sz.end(), aligned) == uniq_sz.end()) uniq_sz.push_back(aligned);
        }
        std::sort(uniq_sz.begin(), uniq_sz.end());
        const size_t K = uniq_sz.size();
        pools_.resize(K);
        std::vector<int> total_in_cls(K, 0);
        std::vector<int> max_layer_cls(K, 0);
        for (size_t c = 0; c < K; ++c) pools_[c].slot_bytes = uniq_sz[c];

        for (int l = 0; l < layers; ++l) {
            std::vector<int> lcnt(K, 0);
            for (int e = 0; e < nexp; ++e) {
                const size_t idx = (size_t) l * (size_t) nexp + (size_t) e;
                const size_t aligned = (body_[idx] + 16383ull) & ~16383ull;
                const int c = (int) (std::lower_bound(uniq_sz.begin(), uniq_sz.end(), aligned) - uniq_sz.begin());
                cls_of_[idx] = c;
                total_in_cls[(size_t) c]++;
                lcnt[(size_t) c]++;
            }
            for (size_t c = 0; c < K; ++c)
                if (lcnt[c] > max_layer_cls[c]) max_layer_cls[c] = lcnt[c];
        }

        // Compute safe arena budget in bytes.
        uint64_t phys = 0;
        size_t plen = sizeof(phys);
        sysctlbyname("hw.memsize", &phys, &plen, nullptr, 0);
        const double rws = (double) cx.recommended_working_set();
        const double base_used = (double) cx.allocated() + (double) dense_bytes;
        double budget = 0.0;
        if (const char* e = std::getenv("STRATA_METAL_ARENA_GB"); e && *e) {
            budget = std::atof(e) * 1e9;
        } else {
            double keep_gb = 5.2;
            if (const char* ke = std::getenv("STRATA_METAL_KEEP_FREE_GB"); ke && *ke) keep_gb = std::atof(ke);
            const double ws_cap = rws > 0 ? (rws - base_used - 2.9e9) : (double) sec4_len;
            const double ram_cap = phys > 0 ? ((double) phys - base_used - keep_gb * 1e9) : (double) sec4_len;
            budget = std::min(ws_cap, ram_cap);
        }
        budget = std::max(1.5e9, std::min(budget, (double) sec4_len));

        // Sort experts by Section 4 file offset ascending (already hotness-ordered in .strata files!).
        std::vector<size_t> order(want);
        for (size_t i = 0; i < want; ++i) order[i] = i;
        std::sort(order.begin(), order.end(), [&](size_t a, size_t b) { return file_off_[a] < file_off_[b]; });

        // Allocate slots proportionally across all size classes so small classes (848/976 KiB = 52% of experts)
        // are never starved by Section 4's large-expert-first hotness ordering, while guaranteeing every class
        // holds at least any single layer's full expert count so prompt chunks never deadlock.
        std::vector<int> cap(K, 0);
        double used_bytes = 0.0;
        for (size_t c = 0; c < K; ++c) {
            const int floor_n = std::min(total_in_cls[c], std::max(16, max_layer_cls[c]));
            cap[c] = floor_n;
            used_bytes += (double) floor_n * (double) pools_[c].slot_bytes;
        }
        // Compute remaining bytes per class proportionally to remaining bytes of each class in the model.
        double rem_model_bytes = 0.0;
        for (size_t c = 0; c < K; ++c) {
            rem_model_bytes += (double) (total_in_cls[c] - cap[c]) * (double) pools_[c].slot_bytes;
        }
        const double rem_budget = std::max(0.0, budget - used_bytes);
        if (rem_model_bytes > 0.0 && rem_budget > 0.0) {
            const double frac = std::min(1.0, rem_budget / rem_model_bytes);
            for (size_t c = 0; c < K; ++c) {
                const int avail = total_in_cls[c] - cap[c];
                const int add = std::min(avail, (int) ((double) avail * frac));
                cap[c] += add;
                used_bytes += (double) add * (double) pools_[c].slot_bytes;
            }
            // Top up any leftover bytes along Section 4's hotness order.
            for (size_t idx : order) {
                const size_t c = (size_t) cls_of_[idx];
                if (cap[c] < total_in_cls[c] && used_bytes + (double) pools_[c].slot_bytes <= budget) {
                    cap[c]++;
                    used_bytes += (double) pools_[c].slot_bytes;
                }
            }
        }
        // Pre-fill each class with its hottest cap[c] experts (in Section 4 offset order).
        std::vector<int> prefill_cnt(K, 0);
        std::vector<size_t> prefill_list;
        prefill_list.reserve(want);
        for (size_t idx : order) {
            const size_t c = (size_t) cls_of_[idx];
            if (prefill_cnt[c] < cap[c]) {
                prefill_cnt[c]++;
                prefill_list.push_back(idx);
            }
        }

        // Allocate one Metal buffer per size class and mark resident (all well within working set).
        size_t total_slots = 0;
        for (size_t c = 0; c < K; ++c) {
            ClassPool& p = pools_[c];
            p.cap = cap[c];
            total_slots += (size_t) p.cap;
            const size_t bytes = (size_t) p.cap * p.slot_bytes;
            if (bytes == 0) continue;
            p.buf = cx.alloc(bytes);
            if (!p.buf.handle) {
                err = "sx_stream: failed to allocate Metal arena pool of " + std::to_string(bytes) + " bytes";
                return false;
            }
            cx.keep_resident(p.buf, true);
            p.gpu_base = cx.gpu_address(p.buf);
            p.occ.assign((size_t) p.cap, -1);
            p.lru.assign((size_t) p.cap, 0);
        }

        // Initialize GPU descriptor table (ptr = 0 until loaded).
        for (size_t i = 0; i < want; ++i) {
            gpu_desc[i] = raw_desc[i];
            gpu_desc[i].ptr = 0;
        }

        // Start persistent I/O thread pool.
        int nthr = 6;
        if (const char* te = std::getenv("STRATA_METAL_IO_THREADS"); te && *te)
            nthr = std::max(1, std::min(12, std::atoi(te)));
        start_pool(nthr);

        // Pre-fill the hottest experts in parallel in file-offset order!
        const double t0 = now_ms();
        std::vector<ReadJob> jobs;
        jobs.reserve(prefill_list.size());
        for (size_t idx : prefill_list) {
            const size_t c = (size_t) cls_of_[idx];
            ClassPool& p = pools_[c];
            const int slot = p.next_free++;
            p.occ[(size_t) slot] = (int) idx;
            p.lru[(size_t) slot] = ++tick_;
            slot_of_[idx] = slot;
            jobs.push_back({idx, (uint8_t*) p.buf.ptr + (size_t) slot * p.slot_bytes, file_off_[idx], body_[idx]});
        }
        run_reads(jobs);
        for (const auto& j : jobs) {
            const size_t c = (size_t) cls_of_[j.idx];
            const int slot = slot_of_[j.idx];
            gpu_desc[j.idx].ptr = pools_[c].gpu_base + (uint64_t) slot * pools_[c].slot_bytes;
        }
        const double dt = now_ms() - t0;
        std::fprintf(stderr,
                     "strata metal sx_stream: arena %.2f GB (%zu / %zu experts prefilled in %.0f ms, %.2f GB/s; %zu classes, "
                     "rws %.2f GB, F_NOCACHE, io_threads=%d)\n",
                     used_bytes / 1e9, prefill_list.size(), want, dt,
                     dt > 0 ? (used_bytes / 1e9) / (dt / 1000.0) : 0.0, K, rws / 1e9, nthr);
        return true;
    }

    void ensure_layer(int l, const int32_t* ids, int n_ids, SxDescH* gpu_desc) {
        if (l < 0 || l >= layers_ || n_ids <= 0) return;
        const uint64_t step = ++cur_step_;
        const int base = l * nexp_;
        miss_jobs_.clear();

        // Deduplicate routed expert IDs for this layer and pin all of them for this step.
        uint64_t seen[4] = {0, 0, 0, 0};   // supports up to 256 experts/layer
        for (int i = 0; i < n_ids; ++i) {
            const int eid = ids[i];
            if (eid < 0 || eid >= nexp_) continue;
            const uint64_t bit = 1ull << (eid & 63);
            if (seen[eid >> 6] & bit) continue;
            seen[eid >> 6] |= bit;

            const size_t idx = (size_t) (base + eid);
            pin_step_[idx] = step;
            const int slot = slot_of_[idx];
            const size_t c = (size_t) cls_of_[idx];
            if (slot >= 0) {
                pools_[c].lru[(size_t) slot] = ++tick_;
                ++hits_;
                ++pools_[c].hits;
            } else {
                ++misses_;
                ++pools_[c].misses;
                miss_ids_.push_back(idx);
            }
        }

        if (miss_ids_.empty()) return;
        const double t0 = now_ms();

        // Assign slots for misses (evicting LRU non-pinned occupants) after all current-layer experts are pinned.
        size_t read_bytes = 0;
        for (size_t idx : miss_ids_) {
            const size_t c = (size_t) cls_of_[idx];
            ClassPool& p = pools_[c];
            int slot = -1;
            if (p.next_free < p.cap) {
                slot = p.next_free++;
            } else {
                uint64_t best_lru = UINT64_MAX;
                for (int s = 0; s < p.cap; ++s) {
                    const int occ = p.occ[(size_t) s];
                    if (occ >= 0 && pin_step_[(size_t) occ] == step) continue;
                    if (p.lru[(size_t) s] < best_lru) {
                        best_lru = p.lru[(size_t) s];
                        slot = s;
                    }
                }
            }
            if (slot < 0) {
                std::fprintf(stderr, "sx_stream: fatal: no evictable slot in class %zu (cap=%d)\n", c, p.cap);
                std::exit(6);
            }
            const int old = p.occ[(size_t) slot];
            if (old >= 0) {
                slot_of_[(size_t) old] = -1;
                gpu_desc[(size_t) old].ptr = 0;
            }
            p.occ[(size_t) slot] = (int) idx;
            p.lru[(size_t) slot] = ++tick_;
            slot_of_[idx] = slot;
            miss_jobs_.push_back({idx, (uint8_t*) p.buf.ptr + (size_t) slot * p.slot_bytes, file_off_[idx], body_[idx]});
            read_bytes += body_[idx];
        }
        miss_ids_.clear();

        if (miss_jobs_.size() == 1) {
            pread_all(miss_jobs_[0]);
        } else {
            run_reads(miss_jobs_);
        }
        for (const auto& j : miss_jobs_) {
            const size_t c = (size_t) cls_of_[j.idx];
            const int slot = slot_of_[j.idx];
            gpu_desc[j.idx].ptr = pools_[c].gpu_base + (uint64_t) slot * pools_[c].slot_bytes;
        }
        ssd_ms_ += now_ms() - t0;
        ssd_bytes_ += read_bytes;
    }

    void report(FILE* f) const {
        const uint64_t tot = hits_ + misses_;
        if (tot == 0) return;
        std::fprintf(f,
                     "strata metal sx_stream: %llu lookups, hits %llu (%.1f%%), misses %llu, SSD %.2f GB in %.1f ms (%.2f GB/s)\n",
                     (unsigned long long) tot, (unsigned long long) hits_, 100.0 * (double) hits_ / (double) tot,
                     (unsigned long long) misses_, (double) ssd_bytes_ / 1e9, ssd_ms_,
                     ssd_ms_ > 0 ? ((double) ssd_bytes_ / 1e9) / (ssd_ms_ / 1000.0) : 0.0);
        for (size_t c = 0; c < pools_.size(); ++c) {
            const auto& p = pools_[c];
            const uint64_t ct = p.hits + p.misses;
            std::fprintf(f, "  class %zu (%4zu KiB, cap %4d): hits %6llu / %6llu (%5.1f%%)\n",
                         c, p.slot_bytes / 1024, p.cap, (unsigned long long) p.hits, (unsigned long long) ct,
                         ct > 0 ? 100.0 * (double) p.hits / (double) ct : 0.0);
        }
    }

private:
    struct ClassPool {
        size_t slot_bytes = 0;
        int cap = 0;
        int next_free = 0;
        mtl::Buffer buf;
        uint64_t gpu_base = 0;
        std::vector<int> occ;
        std::vector<uint64_t> lru;
        uint64_t hits = 0, misses = 0;
    };
    struct ReadJob {
        size_t idx;
        uint8_t* dst;
        uint64_t off;
        size_t bytes;
    };

    static double now_ms() {
        timespec ts{};
        clock_gettime(CLOCK_MONOTONIC, &ts);
        return (double) ts.tv_sec * 1000.0 + (double) ts.tv_nsec * 1e-6;
    }

    void pread_all(const ReadJob& j) const {
        size_t done = 0;
        const off_t base = (off_t) (sec4_off_ + j.off);
        while (done < j.bytes) {
            const ssize_t n = ::pread(fd_, j.dst + done, j.bytes - done, base + (off_t) done);
            if (n <= 0) {
                std::fprintf(stderr, "sx_stream: pread failed at off=%lld len=%zu\n", (long long) (base + (off_t) done), j.bytes - done);
                std::exit(6);
            }
            done += (size_t) n;
        }
    }

    void start_pool(int nthr) {
        stop_ = false;
        workers_.reserve((size_t) nthr);
        for (int i = 0; i < nthr; ++i) {
            workers_.emplace_back([this] { worker_loop(); });
        }
    }

    void stop_pool() {
        if (workers_.empty()) return;
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
            ++gen_;
        }
        cv_.notify_all();
        for (auto& t : workers_)
            if (t.joinable()) t.join();
        workers_.clear();
    }

    void worker_loop() {
        uint64_t my_gen = 0;
        while (true) {
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, [&] { return stop_ || gen_ != my_gen; });
                if (stop_) return;
                my_gen = gen_;
            }
            while (true) {
                const size_t k = next_job_.fetch_add(1, std::memory_order_relaxed);
                if (k >= cur_jobs_n_) break;
                pread_all(cur_jobs_[k]);
            }
            if (done_workers_.fetch_add(1, std::memory_order_acq_rel) + 1 == workers_.size()) {
                std::lock_guard<std::mutex> lk(mu_);
                done_cv_.notify_one();
            }
        }
    }

    void run_reads(const std::vector<ReadJob>& jobs) {
        if (jobs.empty()) return;
        if (workers_.empty() || jobs.size() == 1) {
            for (const auto& j : jobs) pread_all(j);
            return;
        }
        cur_jobs_ = jobs.data();
        cur_jobs_n_ = jobs.size();
        next_job_.store(0, std::memory_order_relaxed);
        done_workers_.store(0, std::memory_order_relaxed);
        {
            std::lock_guard<std::mutex> lk(mu_);
            ++gen_;
        }
        cv_.notify_all();
        {
            std::unique_lock<std::mutex> lk(mu_);
            done_cv_.wait(lk, [&] { return done_workers_.load(std::memory_order_acquire) == workers_.size(); });
        }
    }

    mtl::Context* cx_ = nullptr;
    int fd_ = -1;
    uint64_t sec4_off_ = 0;
    int layers_ = 0, nexp_ = 0;
    std::vector<uint64_t> file_off_;
    std::vector<size_t> body_;
    std::vector<int> cls_of_;
    std::vector<int> slot_of_;
    std::vector<uint64_t> pin_step_;
    std::vector<ClassPool> pools_;
    uint64_t tick_ = 0;
    uint64_t cur_step_ = 0;
    std::vector<size_t> miss_ids_;
    std::vector<ReadJob> miss_jobs_;
    uint64_t hits_ = 0, misses_ = 0;
    double ssd_ms_ = 0.0;
    uint64_t ssd_bytes_ = 0;

    // Persistent worker pool
    std::vector<std::thread> workers_;
    std::mutex mu_;
    std::condition_variable cv_, done_cv_;
    bool stop_ = false;
    uint64_t gen_ = 0;
    const ReadJob* cur_jobs_ = nullptr;
    size_t cur_jobs_n_ = 0;
    std::atomic<size_t> next_job_{0};
    std::atomic<size_t> done_workers_{0};
};

}  // namespace strata_metal
