// engine/src/glimmer/glimmer_lanes.hpp
// Request lanes (--gpus > 1 with --parallel > 1): one engine per slot on shared weights, each with its own thread.
// Every lane reads and writes as a lone request does (with the drafter); the slot protocol is the batch one.
// Templated on the engine so the slot handoff can be tested on the host with a stub engine.
#pragma once

#include "glimmer_lines.hpp"
#include "glimmer_protocol.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace strata::glimmer {

template <class Engine, class Stats, class FatalError, class ToOptions>
class LanePoolT {
public:
    LanePoolT(const std::vector<Engine*>& engines, int eos_id, int eot_id) : eos_id_(eos_id), eot_id_(eot_id) {
        for (size_t i = 0; i < engines.size(); ++i) {
            lanes_.push_back(std::make_unique<Lane>());
            Lane* ln = lanes_.back().get();
            ln->eng = engines[i];
            ln->slot = static_cast<int>(i);
            ln->th = std::thread([this, ln] { work(*ln); });
        }
    }
    ~LanePoolT() {
        for (auto& ln : lanes_) {
            {
                std::lock_guard<std::mutex> lk(ln->mu);
                ln->quit = true;
                ln->cancel = true;
            }
            ln->cv.notify_all();
        }
        for (auto& ln : lanes_) ln->th.join();
    }
    int size() const { return static_cast<int>(lanes_.size()); }
    bool busy(int slot) const { return lanes_[static_cast<size_t>(slot)]->busy; }
    bool any_busy() const {
        for (const auto& ln : lanes_) if (ln->busy) return true;
        return false;
    }
    void submit(BgenCommand&& bg, uint64_t seq = 0, Lines* in = nullptr) {
        Lane& ln = *lanes_[static_cast<size_t>(bg.slot)];
        {
            std::lock_guard<std::mutex> lk(ln.mu);
            ln.cancel = false;
            ln.admitting = true;
            ln.busy = true;
            ln.pending = Job{std::move(bg), seq, in};
            ln.has_job = true;
        }
        ln.cv.notify_all();
    }
    // Tests only: runs right after a slot is freed, before its last line. Not synchronised: set it before the first submit.
    std::function<void(int)> on_release;
    void stop(int slot) {
        if (slot >= 0 && slot < size()) lanes_[static_cast<size_t>(slot)]->cancel = true;
    }
    // STOP belongs to the prompt being read; the slots already writing are ended by BSTOP.
    void stop_admissions() {
        for (auto& ln : lanes_) if (ln->busy && ln->admitting) ln->cancel = true;
    }

private:
    struct Job {
        BgenCommand bg;
        uint64_t seq = 0;
        Lines* in = nullptr;
    };
    struct Lane {
        Engine* eng = nullptr;
        int slot = 0;
        std::thread th;
        std::mutex mu;
        std::condition_variable cv;
        Job pending;   // written by submit under mu; the worker moves it out before running
        bool has_job = false;
        bool quit = false;
        std::atomic<bool> busy{false};
        std::atomic<bool> admitting{false};
        std::atomic<bool> cancel{false};
    };

    void work(Lane& ln) {
        Job job;
        while (true) {
            {
                std::unique_lock<std::mutex> lk(ln.mu);
                ln.cv.wait(lk, [&] { return ln.has_job || ln.quit; });
                if (ln.quit) return;
                job = std::move(ln.pending);   // the worker owns its request until the end: a same-slot submit cannot touch it
                ln.has_job = false;
            }
            try {
                run(ln, job);
            } catch (const FatalError& e) {
                std::fprintf(stderr, "FAIL lane %d: %s\n", ln.slot, e.what());
                std::fflush(stderr);
                std::_Exit(1);   // as the single-request engine: a card error ends the process, the server restarts it
            }
        }
    }

    void run(Lane& ln, const Job& job) {
        const GenCommand& r = job.bg.req;
        const auto t0 = std::chrono::steady_clock::now();
        auto t_admit = t0;
        auto ms_since = [](std::chrono::steady_clock::time_point tp) {
            return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tp).count();
        };
        auto cancelled = [&]() -> bool {
            return ln.cancel || (job.in && job.in->ended(job.seq));
        };
        Stats stats;
        int produced = 0;
        int32_t first = 0;
        bool eos = false, admitted = false, resumed = false;
        auto resume = [&] {
            if (!resumed && stats.cached_tokens > 0) std::printf("RESUME %d\n", stats.cached_tokens);
            resumed = resumed || stats.cached_tokens > 0;
        };
        auto admission = [&](const char* finish, bool goes_on) {   // (the caller holds the output lock)
            resume();
            if (produced > 0) std::printf("T %d\n", static_cast<int>(first));
            emit_done8(produced > 0 ? 1 : 0, r.ids.size(), ms_since(t0), 0.0, finish, 0, 0, stats.cached_tokens);
            std::printf("BADM %d %d\n", ln.slot, goes_on ? 1 : 0);
            std::fflush(stdout);
        };
        auto on_delta = [&](const std::vector<int32_t>& delta) -> bool {
            if (cancelled()) return false;
            std::lock_guard<std::mutex> lk(out_mu_);
            for (const int32_t id : delta) {
                if (eos) break;
                ++produced;
                eos = !r.ignore_eos && (id == eos_id_ || id == eot_id_);
                if (produced == 1) {
                    first = id;
                    if (eos || r.max_new <= 1) continue;   // over with its first token: said once the lane is free
                    t_admit = std::chrono::steady_clock::now();
                    admitted = true;
                    ln.admitting = false;
                    admission("continue", true);
                } else if (admitted) {
                    std::printf("BT %d %d\n", ln.slot, static_cast<int>(id));
                }
            }
            std::fflush(stdout);
            return !cancelled();
        };
        auto on_prefill = [&](int done, int total, double /*elapsed_ms*/) -> bool {
            if (cancelled()) return false;
            const double ms = ms_since(t0);
            std::lock_guard<std::mutex> lk(out_mu_);
            resume();
            emit_pp(done, total, ms, ms > 0.0 ? std::max(0, done - stats.cached_tokens) * 1000.0 / ms : 0.0);
            std::fflush(stdout);
            return !cancelled();
        };
        std::string err;
        try {
            ln.eng->generate(r.ids, r.max_new, ToOptions{}(r.smp), r.cache_prompt, stats, on_delta,
                             r.pos0_override, on_prefill, nullptr);
        } catch (const FatalError&) {
            throw;
        } catch (const std::exception& e) {
            err = e.what();
            std::fprintf(stderr, "[glimmer] lane %d: %s\n", ln.slot, err.c_str());
            try { ln.eng->invalidate_cache(); } catch (const std::exception&) {}   // nothing of the failed request is reused
        }
        const bool was_cancelled = cancelled();
        if (job.in) job.in->over(job.seq);
        const double dec_ms = ms_since(t_admit);
        std::lock_guard<std::mutex> lk(out_mu_);
        // Everything the last line needs is taken before the slot is freed: from then on a submit may reuse it.
        const char* why = !err.empty() ? "error" : eos ? "stop" : was_cancelled ? "cancel" : "length";
        ln.admitting = false;
        ln.busy = false;   // before the line that hands the slot back
        if (on_release) on_release(ln.slot);
        if (admitted) {
            std::printf("BDONE %d %d %s %.1f\n", ln.slot, produced, why, dec_ms);
            std::fprintf(stderr, "[glimmer] lane %d: prompt %zu (%d kept) %.0f ms, wrote %d in %.0f ms, drafts %d/%d, %s\n",
                         ln.slot, r.ids.size(), stats.cached_tokens, stats.pp_s * 1000.0, produced, dec_ms,
                         static_cast<int>(stats.drafts_accepted), static_cast<int>(stats.drafts_offered), why);
        } else if (!err.empty()) {
            std::printf("ERR BGEN: %s\n", err.c_str());
        } else {
            admission(produced == 0 ? "cancel" : eos ? "stop" : "length", false);
        }
        std::fflush(stdout);
    }

    const int eos_id_, eot_id_;
    std::mutex out_mu_;
    std::vector<std::unique_ptr<Lane>> lanes_;
};

} // namespace strata::glimmer
