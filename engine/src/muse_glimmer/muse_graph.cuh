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
    // Each attention phase has prompt, scalar KV, greedy, full-logit
    // and multi-row verification shapes. Only verification writes every head.
    std::array<cudaGraphExec_t, 15> exec_{};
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
