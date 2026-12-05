#pragma once

#include <cuda_runtime.h>
#include <atomic>
#include <condition_variable>
#include <deque>
#include <functional>
#include <mutex>
#include <thread>
#include <utility>

namespace strata::core {

// Instrumented cudaGraphLaunch may block until device work completes. A graph
// which waits for CPU doorbells must therefore launch outside its service thread.
// The caller still services exactly the same graph and observes the real launch
// error before synchronizing or publishing its output.
class HostGraphLaunch {
public:
    HostGraphLaunch(cudaGraphExec_t graph, cudaStream_t stream, int device,
                    bool threaded, std::function<void()> release_waits)
        : stream_(stream), release_waits_(std::move(release_waits)) {
        if (threaded) {
            pending_.store(true);
            worker_ = std::thread([this, graph, device] {
                auto error = cudaSetDevice(device);
                if (error == cudaSuccess) error = cudaGraphLaunch(graph, stream_);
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
};

// #5042 (HIP): an uninstrumented hipGraphLaunch blocks too, once the graph's packets behind a host wait outnumber the
// hardware queue (Linux: the AQL ring, ROC_AQL_QUEUE_SIZE, 16384 packets by default; Windows: far fewer - verify
// windows of ~2,000 nodes stalled there).  GraphLauncher is the verifier's launcher for that case: one persistent
// worker thread per verifier (created on the first threaded launch, its device selected once), so a window pays a
// wake-up, not a thread start.  While a launch is pending the runtime holds the stream: the caller must not query or
// enqueue on it.  query() answers cudaErrorNotReady without touching it, and then() runs a follow-up stream operation
// (a commit graph, an event record) on the worker right behind the launch - or inline once the launch is done - so the
// stream order is the one the caller wrote.  launch(.., threaded = false) is the plain inline launch.
class GraphLauncher {
public:
    explicit GraphLauncher(std::function<void()> release_waits) : release_waits_(std::move(release_waits)) {}
    GraphLauncher(const GraphLauncher&) = delete;
    GraphLauncher& operator=(const GraphLauncher&) = delete;

    ~GraphLauncher() {
        // A launch still pending is blocked behind the GPU's host waits: release them, then stop the worker.
        if (pending()) release_waits_();
        {
            std::lock_guard<std::mutex> lock(mu_);
            stop_ = true;
        }
        wake_.notify_all();
        if (worker_.joinable()) worker_.join();
    }

    // Launches `graph` (then `then_graph`, if any) on `stream`.  The previous launch must be finished (finish()).
    cudaError_t launch(cudaGraphExec_t graph, cudaGraphExec_t then_graph, cudaStream_t stream, int device, bool threaded) {
        if (!threaded) {
            error_ = cudaGraphLaunch(graph, stream);
            if (error_ == cudaSuccess && then_graph != nullptr) error_ = cudaGraphLaunch(then_graph, stream);
            return error_;
        }
        {
            std::lock_guard<std::mutex> lock(mu_);
            if (!worker_.joinable()) worker_ = std::thread([this] { loop(); });
            job_ = Job{graph, then_graph, stream, device};
            has_job_ = true;
            error_ = cudaSuccess;
            pending_.store(true, std::memory_order_release);
        }
        wake_.notify_one();
        return cudaSuccess;
    }
    bool pending() const { return pending_.load(std::memory_order_acquire); }
    cudaError_t status() const { return pending() ? cudaSuccess : error_; }
    // cudaErrorNotReady while pending (the stream untouched), the launch's error after it, else success
    cudaError_t query() const { return pending() ? cudaErrorNotReady : error_; }
    // A stream operation behind the launch: queued for the worker while it is pending, else run here.
    cudaError_t then(std::function<cudaError_t()> fn) {
        {
            std::lock_guard<std::mutex> lock(mu_);
            if (pending()) { follow_.push_back(std::move(fn)); return cudaSuccess; }
            if (error_ != cudaSuccess) return error_;
        }
        return fn();
    }
    // Waits until the launch (and its follow-ups) are submitted; returns their first error and clears it.
    cudaError_t finish() {
        std::unique_lock<std::mutex> lock(mu_);
        done_.wait(lock, [this] { return !pending(); });
        const cudaError_t e = error_;
        error_ = cudaSuccess;
        return e;
    }

private:
    struct Job {
        cudaGraphExec_t graph = nullptr, then_graph = nullptr;
        cudaStream_t stream = nullptr;
        int device = -1;
    };
    void loop() {
        int current = 0;
        bool selected = false;   // the worker has selected a device (current)
        std::unique_lock<std::mutex> lock(mu_);
        for (;;) {
            wake_.wait(lock, [this] { return stop_ || has_job_; });
            if (!has_job_) return;   // stop_
            const Job job = job_;
            has_job_ = false;
            lock.unlock();
            cudaError_t error = cudaSuccess;
            if (!selected || job.device != current) {
                error = cudaSetDevice(job.device);
                selected = error == cudaSuccess;
                current = job.device;
            }
            if (error == cudaSuccess) error = cudaGraphLaunch(job.graph, job.stream);
            if (error == cudaSuccess && job.then_graph != nullptr) error = cudaGraphLaunch(job.then_graph, job.stream);
            lock.lock();
            error_ = error;
            while (!follow_.empty()) {   // then() calls made while the launch was pending, in order
                auto fn = std::move(follow_.front());
                follow_.pop_front();
                lock.unlock();
                const cudaError_t e = error_ == cudaSuccess ? fn() : cudaSuccess;
                lock.lock();
                if (error_ == cudaSuccess) error_ = e;
            }
            pending_.store(false, std::memory_order_release);   // (under the lock: then() sees pending or the result)
            done_.notify_all();
        }
    }

    std::function<void()> release_waits_;
    std::atomic<bool> pending_{false};
    cudaError_t error_ = cudaSuccess;
    std::mutex mu_;
    std::condition_variable wake_, done_;
    Job job_;
    bool has_job_ = false, stop_ = false;
    std::deque<std::function<cudaError_t()>> follow_;
    std::thread worker_;
};

} // namespace strata::core
