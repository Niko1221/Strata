#pragma once
#include <cuda_runtime.h>
#include <array>
#include <cstdio>
#include <stdexcept>

namespace strata::muse_glimmer {

// Capture only device work on a private non-blocking stream. Replay on the
// normal compute stream so the relay events and the sampler stay ordered.
// No weights or activation buffers are owned by the graph.
class MuseGraphs {
    cudaStream_t capture_ = nullptr;
    // Each phase has distinct scalar, verification and prompt launch
    // shapes. Never replay a wide prompt graph for a shorter tail.
    static constexpr int shapes = 9;
    // A single extra slot for repeated final groups, per model/device.
    // A first sighting runs eagerly. Never alias a verification graph.
    static constexpr int tail_slot = 3 * shapes;
    std::array<cudaGraphExec_t, tail_slot + 1> exec_{};
    int last_tail_ = -1, captured_tail_ = -1;
    bool disabled_ = false;
    unsigned replays_ = 0;
    unsigned recordings_ = 0;
    int device_ = -1;

    bool disable(cudaError_t error) {
        disabled_ = true;
        std::fprintf(stderr, "CUDA %d Muse graph capture unavailable (%s), using direct kernels\n",
                     device_, cudaGetErrorString(error));
        cudaGetLastError();
        return false;
    }

public:
    static int slot(int phase, int rows, bool kv_only, bool greedy) {
        const int base = phase * shapes;
        if (rows == 1) return base + (kv_only ? 1 : greedy ? 2 : 3);
        if (rows == 8) return base + (greedy ? 4 : 0);
        if (greedy) return -1;
        switch (rows) {
            case 16: return base + 5;
            case 32: return base + 6;
            case 64: return base + 7;
            case 128: return base + 8;
            default: return -1;
        }
    }

    int recurring_tail(int phase, int rows, bool kv_only, bool greedy, bool last_only) {
        if (disabled_ || phase < 0 || phase > 2 || rows < 2 || rows > 128) return -1;
        const int key = ((phase * 129 + rows) << 3) | (int(kv_only) << 2) |
                        (int(greedy) << 1) | int(last_only);
        const bool repeated = last_tail_ == key;
        last_tail_ = key;
        if (captured_tail_ == key) return tail_slot;
        if (!repeated) return -1;
        auto& graph = exec_[tail_slot];
        if (graph) {
            const auto e = cudaGraphExecDestroy(graph);
            if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
            graph = nullptr;
        }
        captured_tail_ = key;
        return tail_slot;
    }

    MuseGraphs() = default;
    MuseGraphs(const MuseGraphs&) = delete;
    MuseGraphs& operator=(const MuseGraphs&) = delete;
    ~MuseGraphs() {
        clear();
        if (capture_) cudaStreamDestroy(capture_);
        if (recordings_)
            std::fprintf(stderr, "CUDA %d Muse graph recordings=%u replays=%u\n", device_, recordings_, replays_);
    }
    void clear() {
        last_tail_ = captured_tail_ = -1;
        for (auto& graph : exec_) {
            if (graph) cudaGraphExecDestroy(graph);
            graph = nullptr;
        }
    }
    // Called with the model's CUDA device current. A failed capture has
    // executed nothing. Never retry after an attempted graph launch.
    template<class Enqueue>
    bool submit(int device, int slot, Enqueue enqueue) {
        if (disabled_) return false;
        device_ = device;
        auto& graph = exec_.at(slot);
        if (!graph) {
            if (!capture_) {
                auto e = cudaStreamCreateWithFlags(&capture_, cudaStreamNonBlocking);
                if (e != cudaSuccess) return disable(e);
            }
            auto e = cudaStreamBeginCapture(capture_, cudaStreamCaptureModeThreadLocal);
            if (e != cudaSuccess) return disable(e);
            cudaGraph_t captured = nullptr;
            try {
                enqueue(capture_);
            } catch (...) {
                cudaStreamEndCapture(capture_, &captured);
                if (captured) cudaGraphDestroy(captured);
                throw;
            }
            e = cudaStreamEndCapture(capture_, &captured);
            if (e != cudaSuccess || !captured) {
                if (captured) cudaGraphDestroy(captured);
                return disable(e == cudaSuccess ? cudaErrorUnknown : e);
            }
            e = cudaGraphInstantiateWithFlags(&graph, captured, 0);
            cudaGraphDestroy(captured);
            if (e != cudaSuccess) return disable(e);
            ++recordings_;
        } else {
            ++replays_;
        }
        const auto e = cudaGraphLaunch(graph, nullptr);
        if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
        return true;
    }
};

static __global__ void muse_graph_position(int* cursor, int position) {
    *cursor = position;
}
} // namespace strata::muse_glimmer
