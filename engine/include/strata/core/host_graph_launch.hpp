#pragma once

#include <cuda_runtime.h>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <deque>
#include <functional>
#include <mutex>
#include <thread>
#include <utility>
#if defined(__linux__)
#include <pthread.h>
#include <sched.h>
#endif

namespace strata::core {

// Instrumented cudaGraphLaunch may block until device work completes. A graph
// which waits for CPU doorbells must therefore launch outside its service thread.
// The caller still services exactly the same graph and observes the real launch
// error before synchronizing or publishing its output.
//
// STRATA_LAUNCH_CPUS ("8-15", "8", "9,11"): logical CPUs for the launch helper
// on Linux. Unset inherits the creator's affinity (the host thread's pinned CPU).
inline void host_graph_launch_pin() {
#if defined(__linux__)
    static const cpu_set_t* set = [] () -> const cpu_set_t* {
        const char* e = std::getenv("STRATA_LAUNCH_CPUS");
        if (e == nullptr || *e == '\0') return nullptr;
        static cpu_set_t s;
        CPU_ZERO(&s);
        int n = 0;
        for (const char* q = e; *q;) {
            char* end = nullptr;
            const long a = std::strtol(q, &end, 10);
            if (end == q) break;
            long b = a;
            q = end;
            if (*q == '-') { b = std::strtol(q + 1, &end, 10); q = end; }
            for (long c = a; c <= b && c < CPU_SETSIZE; ++c) if (c >= 0) { CPU_SET((int) c, &s); ++n; }
            if (*q == ',') ++q;
        }
        return n > 0 ? &s : nullptr;
    }();
    if (set != nullptr) (void) pthread_setaffinity_np(pthread_self(), sizeof(cpu_set_t), set);
#endif
}

// STRATA_LAUNCH_PERSIST=1: one long-lived launch worker thread instead of a new
// std::thread per window. STRATA_LAUNCH_SPIN_US=N: optional spin (us) before
// sleeping on the condition variable (0 = sleep immediately).
inline bool launch_persist_on() {
    static const bool on = [] { const char* e = std::getenv("STRATA_LAUNCH_PERSIST"); return e != nullptr && e[0] == '1'; }();
    return on;
}

// Windows HIP keeps a launched graph back until something queries the stream. The caller's query() right after the
// launch does nothing while the helper is still launching, so the helper queries here (#9144).
inline cudaError_t launch_and_submit(cudaGraphExec_t graph, cudaStream_t stream) {
    const cudaError_t e = cudaGraphLaunch(graph, stream);
#if defined(_WIN32) && defined(STRATA_USE_HIP)
    if (e == cudaSuccess) (void) cudaStreamQuery(stream);
#endif
    return e;
}

class LaunchWorker {
public:
    struct Job {
        cudaGraphExec_t graph;
        cudaStream_t stream;
        int device;
        cudaError_t* error;
        std::atomic<bool>* pending;
    };
    static LaunchWorker& get() {
        static LaunchWorker* w = new LaunchWorker();   // leaked on purpose: no teardown race with GPU runtime at exit
        return *w;
    }
    void submit(const Job& j) {
        {
            std::lock_guard<std::mutex> lk(m_);
            q_.push_back(j);
            queued_.fetch_add(1, std::memory_order_release);
        }
        cv_.notify_one();
    }

private:
    LaunchWorker() {
        std::thread([this] { loop(); }).detach();
    }
    void loop() {
        host_graph_launch_pin();
        static const long spin_us = [] { const char* e = std::getenv("STRATA_LAUNCH_SPIN_US"); return e != nullptr ? std::atol(e) : 0L; }();
        int cur_dev = -1;
        uint64_t taken = 0;
        auto last = std::chrono::steady_clock::now();
        for (;;) {
            Job j;
            if (spin_us > 0) {
                while (queued_.load(std::memory_order_acquire) == taken) {
                    if (std::chrono::steady_clock::now() - last > std::chrono::microseconds(spin_us))
                        break;
#if defined(__x86_64__) || defined(__i386__)
                    __builtin_ia32_pause();
#else
                    std::this_thread::yield();
#endif
                }
            }
            {
                std::unique_lock<std::mutex> lk(m_);
                cv_.wait(lk, [this] { return !q_.empty(); });
                j = q_.front();
                q_.pop_front();
            }
            ++taken;
            cudaError_t e = cudaSuccess;
            if (j.device != cur_dev) {
                e = cudaSetDevice(j.device);
                if (e == cudaSuccess) cur_dev = j.device;
            }
            if (e == cudaSuccess) e = launch_and_submit(j.graph, j.stream);
            *j.error = e;
            j.pending->store(false, std::memory_order_release);
            last = std::chrono::steady_clock::now();
        }
    }
    std::mutex m_;
    std::condition_variable cv_;
    std::deque<Job> q_;
    std::atomic<uint64_t> queued_{0};
};

class HostGraphLaunch {
public:
    HostGraphLaunch(cudaGraphExec_t graph, cudaStream_t stream, int device,
                    bool threaded, std::function<void()> release_waits)
        : stream_(stream), release_waits_(std::move(release_waits)) {
        if (threaded && launch_persist_on()) {
            pending_.store(true);
            persistent_ = true;
            LaunchWorker::get().submit({graph, stream_, device, &error_, &pending_});
        } else if (threaded) {
            pending_.store(true);
            worker_ = std::thread([this, graph, device] {
                host_graph_launch_pin();
                auto error = cudaSetDevice(device);
                if (error == cudaSuccess) error = launch_and_submit(graph, stream_);
                error_ = error;
                pending_.store(false, std::memory_order_release);
            });
        } else {
            error_ = cudaGraphLaunch(graph, stream_);
        }
    }
    HostGraphLaunch(const HostGraphLaunch&) = delete;
    HostGraphLaunch& operator=(const HostGraphLaunch&) = delete;

    ~HostGraphLaunch() {
        // On an early service failure, release the GPU's mapped waits before
        // joining a launcher that may be blocked behind those waits.
        if (persistent_) {
            if (!finished_) release_waits_();
            while (pending()) std::this_thread::yield();
            return;
        }
        if (worker_.joinable() && !finished_) release_waits_();
        if (worker_.joinable()) worker_.join();
    }

    bool pending() const { return pending_.load(std::memory_order_acquire); }
    cudaError_t status() const { return pending() ? cudaSuccess : error_; }
    cudaError_t query() const {
        if (pending()) return cudaErrorNotReady;
        if (error_ != cudaSuccess) return error_;
        return cudaStreamQuery(stream_);
    }
    cudaError_t finish() {
        if (persistent_)
            while (pending()) std::this_thread::yield();
        if (worker_.joinable()) worker_.join();
        finished_ = true;
        return error_;
    }

private:
    cudaStream_t stream_;
    std::function<void()> release_waits_;
    std::atomic<bool> pending_{false};
    cudaError_t error_ = cudaSuccess;
    std::thread worker_;
    bool finished_ = false;
    bool persistent_ = false;
};

} // namespace strata::core
