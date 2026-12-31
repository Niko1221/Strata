#pragma once
// src/core/start_copy.hpp - STRATA_START_COPY: many host <-> device copies at link speed.
//
// A saved chat lies in ordinary (pageable) memory.  One cudaMemcpyAsync per 2 to 16 MiB segment, each waited for, moves it at 3 to 10 GB/s:
// the driver copies through its own staging buffer on one thread, and fresh pages are faulted in one by one.  Here a few lanes (the caller
// and up to seven threads) take 2 MiB pieces in turn; each lane has a private stream and two pinned pieces, so one piece is on
// the link while the other is copied to or from the pageable side, and page faults spread over the lanes.
//
// Contract, as conversation_detail::copy_nonblocking without `queued`: the caller ordered the device work before the call (the bytes
// read are final), and when run() returns every copy is complete.  run() may be called from any thread; calls take turns.
#include "conversation_copy.hpp"
#include "strata/core/sm120_fill_stats.hpp"
#include "strata/core/start_fast.hpp"

#include <algorithm>
#include <condition_variable>
#include <cstring>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

namespace strata::core::start_copy {

struct Span { void* dst; const void* src; size_t n; };

class Pump {
public:
    static constexpr size_t kPiece = (size_t) 2 << 20;
    static Pump& get() { static Pump* p = new Pump; return *p; }   // (leaked: its threads never end)

    /// The lanes' streams and pinned pieces for `dev` exist (made here when they do not); false: they cannot be made - copy the old way
    bool prepare(int dev) {
        std::lock_guard<std::mutex> lk(run_mu_);
        return prepare_locked(dev);
    }

    /// Copies every span on device `dev`; `to_device`: host -> device, else device -> host.  `lanes` (0: all): at most this many.
    /// cudaErrorNotReady: the lanes could not be made and nothing was copied (the caller copies the old way).
    cudaError_t run(int dev, const std::vector<Span>& spans, bool to_device, int lanes = 0) {
        std::lock_guard<std::mutex> lk(run_mu_);
        if (!prepare_locked(dev)) return cudaErrorNotReady;
        pieces_.clear();
        for (const Span& s : spans)
            for (size_t o = 0; o < s.n; o += kPiece)
                pieces_.push_back({static_cast<uint8_t*>(s.dst) + o, static_cast<const uint8_t*>(s.src) + o, std::min(kPiece, s.n - o)});
        if (pieces_.empty()) return cudaSuccess;
        next_.store(0, std::memory_order_relaxed);
        error_.store((int) cudaSuccess, std::memory_order_relaxed);
        to_device_ = to_device;
        const int want = std::min<int>({lanes > 0 ? lanes : (int) lanes_.size(), (int) lanes_.size(), (int) ((pieces_.size() + 1) / 2)});
        if (want > 1) {
            std::lock_guard<std::mutex> g(mu_);
            active_ = want;
            left_ = want - 1;
            ++round_;
        }
        if (want > 1) go_.notify_all();
        work(lanes_[0]);
        if (want > 1) {
            std::unique_lock<std::mutex> g(mu_);
            done_.wait(g, [&] { return left_ == 0; });
        }
        const cudaError_t err_out = (cudaError_t) error_.load(std::memory_order_acquire);
        if (err_out == cudaSuccess) strata::core::sm120_fill::hit(strata::core::sm120_fill::kStartFast);
        return err_out;
    }

private:
    struct Piece { uint8_t* dst; const uint8_t* src; size_t n; };
    struct Lane {
        cudaStream_t stream = nullptr;
        void* host[2] = {nullptr, nullptr};
        cudaEvent_t ev[2] = {nullptr, nullptr};
    };

    static int lane_count() {
        const char* v = std::getenv("STRATA_START_COPY_THREADS");
        const int n = v != nullptr ? std::atoi(v) : 4;
        const int cpus = (int) std::max(1u, std::thread::hardware_concurrency());
        return std::max(1, std::min({n > 0 ? n : 4, 8, std::max(1, cpus / 2)}));
    }
    static void free_lane(Lane& l) {
        for (int b = 0; b < 2; ++b) {
            if (l.ev[b]) (void) cudaEventDestroy(l.ev[b]);
            if (l.host[b]) (void) cudaFreeHost(l.host[b]);
        }
        if (l.stream) (void) cudaStreamDestroy(l.stream);
        l = Lane{};
    }
    bool prepare_locked(int dev) {
#if defined(STRATA_USE_HIP) || defined(STRATA_HIP_GFX906) || defined(STRATA_GPU_METAL) || defined(STRATA_USE_SYCL) || defined(SYCL_LANGUAGE_VERSION)
        (void) dev;
        return false;
#else
        if (broken_ || dev < 0) return false;
        if (dev_ == dev && !lanes_.empty()) return true;
        int cur = dev;
        (void) cudaGetDevice(&cur);
        if (dev_ >= 0 && !lanes_.empty()) {   // another card: the lanes move there (between runs, so nothing is in flight)
            (void) cudaSetDevice(dev_);
            for (Lane& l : lanes_) free_lane(l);
        }
        (void) cudaSetDevice(dev);
        if (lanes_.empty()) lanes_.resize((size_t) lane_count());
        bool ok = true;
        for (Lane& l : lanes_) {
            ok = ok && cudaStreamCreateWithFlags(&l.stream, cudaStreamNonBlocking) == cudaSuccess;
            for (int b = 0; ok && b < 2; ++b)
                ok = cudaMallocHost(&l.host[b], kPiece) == cudaSuccess && cudaEventCreateWithFlags(&l.ev[b], cudaEventDisableTiming) == cudaSuccess;
        }
        if (!ok) {   // no pinned memory or no room for a stream: never tried again
            for (Lane& l : lanes_) free_lane(l);
            lanes_.clear();
            (void) cudaGetLastError();
            broken_ = true;
            dev_ = -1;
        } else {
            dev_ = dev;
            while (threads_ + 1 < (int) lanes_.size()) {
                const int k = ++threads_;
                std::thread([this, k] { loop(k); }).detach();
            }
        }
        if (cur != dev) (void) cudaSetDevice(cur);
        return ok;
#endif
    }
    void fail(cudaError_t e) {
        int want = (int) cudaSuccess;
        (void) error_.compare_exchange_strong(want, (int) e, std::memory_order_acq_rel);
    }
    void work(Lane& l) {
        Piece held[2] = {{nullptr, nullptr, 0}, {nullptr, nullptr, 0}};
        bool sent[2] = {false, false};
        cudaError_t e = cudaSuccess;
        auto land = [&](int b) {   // pinned piece b is free again (and, device -> host, its bytes are where they belong)
            if (!sent[b]) return;
            sent[b] = false;
            const cudaError_t w = cudaEventSynchronize(l.ev[b]);
            if (w != cudaSuccess) { if (e == cudaSuccess) e = w; return; }
            if (!to_device_) std::memcpy(held[b].dst, l.host[b], held[b].n);
        };
        int b = 0;
        while (e == cudaSuccess && error_.load(std::memory_order_acquire) == (int) cudaSuccess) {
            const size_t i = next_.fetch_add(1, std::memory_order_relaxed);
            if (i >= pieces_.size()) break;
            land(b);
            if (e != cudaSuccess) break;
            const Piece& p = pieces_[i];
            if (to_device_) {
                std::memcpy(l.host[b], p.src, p.n);
                e = cudaMemcpyAsync(p.dst, l.host[b], p.n, cudaMemcpyHostToDevice, l.stream);
            } else {
                e = cudaMemcpyAsync(l.host[b], p.src, p.n, cudaMemcpyDeviceToHost, l.stream);
            }
            if (e == cudaSuccess) e = cudaEventRecord(l.ev[b], l.stream);
            if (e == cudaSuccess) { held[b] = p; sent[b] = true; }
            b ^= 1;
            core::progress_beat();
        }
        land(b);
        land(b ^ 1);
        // after a failure a copy may still be on the link: nothing of this lane is touched again before it ended
        if (e != cudaSuccess) { (void) cudaStreamSynchronize(l.stream); fail(e); }
    }
    void loop(int k) {
        conversation_detail::background_thread_placement();
        uint64_t seen = 0;
        int set = -1;
        for (;;) {
            {
                std::unique_lock<std::mutex> g(mu_);
                go_.wait(g, [&] { return round_ != seen; });
                seen = round_;
                if (k >= active_) continue;   // (a round with fewer lanes)
            }
            if (set != dev_) { (void) cudaSetDevice(dev_); set = dev_; }
            work(lanes_[(size_t) k]);
            std::lock_guard<std::mutex> g(mu_);
            if (--left_ == 0) done_.notify_one();
        }
    }

    std::mutex run_mu_;             // one run at a time; it also guards lanes_, dev_, broken_, threads_
    std::vector<Lane> lanes_;
    std::vector<Piece> pieces_;
    int dev_ = -1, threads_ = 0;
    bool broken_ = false, to_device_ = false;
    std::atomic<size_t> next_{0};
    std::atomic<int> error_{0};
    std::mutex mu_;
    std::condition_variable go_, done_;
    uint64_t round_ = 0;
    int active_ = 0, left_ = 0;
};

/// The copies of `spans` through the lanes when STRATA_START_COPY is on and there is enough to copy.  1: done; 0: not here, copy the old
/// way (nothing was copied); -1: a copy failed (`error` set).
inline int run(const std::vector<Span>& spans, bool to_device, std::string& error, const char* what) {
    if (!start_copy_on()) return 0;
    size_t total = 0;
    for (const Span& s : spans) total += s.n;
    if (total < Pump::kPiece) return 0;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) { (void) cudaGetLastError(); return 0; }
    const cudaError_t e = Pump::get().run(dev, spans, to_device);
    if (e == cudaSuccess) return 1;
    if (e == cudaErrorNotReady) return 0;
    error = std::string(what) + ": " + cudaGetErrorString(e);
    return -1;
}

}  // namespace strata::core::start_copy
