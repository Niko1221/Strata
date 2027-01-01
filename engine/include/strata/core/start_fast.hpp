#pragma once
// include/strata/core/start_fast.hpp - a shorter wait before an answer starts: the switches and the timing report.
//
// Every switch is off when unset; the engine then does exactly what it did.  STRATA_START_FAST=1 turns on all of them except the
// report; a switch set by hand wins (STRATA_START_FAST=1 STRATA_START_MERGE=0: all but the merged first window).
//   STRATA_START_PARK=1    the previous chat is saved behind the start of the new prompt: its state is copied inside the card (about
//                          1 ms) and goes to RAM on background threads.  Turns on the engine's own STRATA_PARK_ASYNC, STRATA_PARK_VRAM_MIB,
//                          STRATA_CKPT_ASYNC, STRATA_CKPT_VRAM_SLOTS and STRATA_CKPT_GATHER where they are unset, holds a long chat beside
//                          a short side request the same way, and frees dropped images off the serve thread
//   STRATA_START_COPY=1    host <-> device copies of saved chats run at link speed: several threads, pinned pieces, no zero fill
//                          (STRATA_START_COPY_THREADS=N, 1..8, default 4)
//   STRATA_START_SSD=1     a chat is read back from the SSD only when that is expected to be faster than reading the extra tokens again
//   STRATA_START_MERGE=1   the last prompt tokens and the first answer token share one window
//   STRATA_START_PRE=1     work that needs only the prompt's token ids starts at once: the n-gram rows of the first chunk, the lookup index
//   STRATA_START_TIMING=1  one line per request: where the time to the first token went
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>

namespace strata::core {

inline bool start_switch(const char* name) {
    const char* v = std::getenv(name);
    if (v == nullptr || v[0] == '\0') v = std::getenv("STRATA_START_FAST");
    return v != nullptr && v[0] != '\0' && v[0] != '0';
}
inline bool start_park_on() { static const bool on = start_switch("STRATA_START_PARK"); return on; }
inline bool start_copy_on() { static const bool on = start_switch("STRATA_START_COPY"); return on; }
inline bool start_ssd_on() { static const bool on = start_switch("STRATA_START_SSD"); return on; }
inline bool start_merge_on() { static const bool on = start_switch("STRATA_START_MERGE"); return on; }
inline bool start_pre_on() { static const bool on = start_switch("STRATA_START_PRE"); return on; }
inline bool start_timing_on() {
    static const bool on = [] { const char* v = std::getenv("STRATA_START_TIMING"); return v != nullptr && v[0] != '\0' && v[0] != '0'; }();
    return on;
}

/// STRATA_START_PARK: the engine's own switches it stands on, set where the user left them unset.  Called once, first thing in main
/// (before any thread, and before the settings are read).
inline void start_park_defaults() {
#if !defined(_WIN32) && !defined(STRATA_USE_HIP) && !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_SYCL)
    if (!start_park_on()) return;
    ::setenv("STRATA_PARK_ASYNC", "1", 0);
    ::setenv("STRATA_PARK_VRAM_MIB", "2048", 0);
    ::setenv("STRATA_CKPT_ASYNC", "1", 0);
    ::setenv("STRATA_CKPT_VRAM_SLOTS", "4", 0);
    ::setenv("STRATA_CKPT_GATHER", "1", 0);
#endif
}

/// The parts of the wait before a request's first token (ms).  Parts marked + run inside another part and are not added to the sum.
struct StartTiming {
    enum Part {
        join,       // waiting for the last request's background copies
        match,      // finding the state this prompt continues from
        ssd,        // reading a chat back from the SSD
        evict,      // making room among the saved chats
        save,       // saving (or holding) the chat before this one
        restore,    // bringing a saved chat back
        zero,       // zeroing the session, or mounting a checkpoint
        setup,      // the rest before the first prompt token
        chunks,     // reading the prompt, batched
        ple,        // + of it: waiting for the n-gram rows of a chunk (in run)
        layer0,     // + of it: from the start of a chunk to layer 1 (host time, first chunk)
        chunk_end,  // + of it: what follows a chunk (the drafter's reading, a checkpoint inside the prompt)
        drafter,    // + of it: the draft layer reading the chunk (Prefill::draft_kv, or MtpDrafter::prefill when that declines)
        checkpoint, // saving checkpoints of this prompt
        windows,    // reading prompt tokens through the verify windows
        index,      // the lookup index over the prompt
        first,      // the first window: its result is the first token
        n_parts
    };
    static const char* name(int p) {
        static const char* const n[n_parts] = {"join", "match", "ssd", "evict", "save", "restore", "zero", "setup", "chunks", "+ngram wait",
                                               "+to layer 1", "+chunk end", "+drafter reads", "checkpoint", "windows", "index", "first window"};
        return n[p];
    }
    static bool nested(int p) { return p == ple || p == layer0 || p == chunk_end || p == drafter; }
    std::array<std::atomic<int64_t>, n_parts> us{};
    void add(Part p, double ms) { us[(size_t) p].fetch_add((int64_t) (ms * 1000.0), std::memory_order_relaxed); }
    void clear() { for (auto& u : us) u.store(0, std::memory_order_relaxed); }
    double sum_ms() const {
        double s = 0;
        for (int p = 0; p < n_parts; ++p) if (!nested(p)) s += (double) us[(size_t) p].load(std::memory_order_relaxed) / 1000.0;
        return s;
    }
    std::string line() const {
        std::string out;
        char b[64];
        for (int p = 0; p < n_parts; ++p) {
            const double ms = (double) us[(size_t) p].load(std::memory_order_relaxed) / 1000.0;
            if (ms < 0.05) continue;
            std::snprintf(b, sizeof b, "%s%s %.1f", out.empty() ? "" : ", ", name(p), ms);
            out += b;
        }
        return out;
    }
};
inline StartTiming& start_timing() { static StartTiming t; return t; }

/// Adds the time of its scope to a part (nothing without STRATA_START_TIMING).
class StartLap {
public:
    explicit StartLap(StartTiming::Part p) : p_(p), on_(start_timing_on()) { if (on_) t_ = std::chrono::steady_clock::now(); }
    StartLap(const StartLap&) = delete;
    StartLap& operator=(const StartLap&) = delete;
    ~StartLap() { stop(); }
    void stop() {
        if (!on_) return;
        on_ = false;
        start_timing().add(p_, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_).count());
    }
private:
    StartTiming::Part p_;
    bool on_;
    std::chrono::steady_clock::time_point t_;
};

/// STRATA_START_SSD: is a saved chat worth reading back from the SSD?  `extra`: the tokens it gives beyond what the live session, a slot or
/// RAM offer.  `known`: this engine has read back from this disk before, or the caller has another figure for it; without one a chat
/// is read back only when many tokens match (kStartSsdManyTokens).
struct StartSsdDecision { bool read = true; double reread_ms = 0, back_ms = 0; };
inline constexpr int64_t kStartSsdManyTokens = 4096;
inline StartSsdDecision start_ssd_decide(int64_t extra, double tokens_per_ms, double read_bytes_per_ms, uint64_t file_bytes,
                                         uint64_t restore_bytes, double restore_bytes_per_ms, bool known) {
    StartSsdDecision d;
    d.reread_ms = tokens_per_ms > 0.0 ? (double) extra / tokens_per_ms : 1e30;
    d.back_ms = (read_bytes_per_ms > 0.0 ? (double) file_bytes / read_bytes_per_ms : 0.0) +
                (restore_bytes_per_ms > 0.0 ? (double) restore_bytes / restore_bytes_per_ms : 0.0);
    d.read = !known && extra >= kStartSsdManyTokens ? true : d.reread_ms > d.back_ms;
    return d;
}

}  // namespace strata::core
