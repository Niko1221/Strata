// MIT License
// Copyright (c) 2026 Niko1221 and the Strata contributors
#pragma once

#include "ink_cuda.cuh"
#include "strata/core/ink_stage_search.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <stdexcept>

namespace strata::ink {

struct InkStageCopy {
    const void* src;
    void* dst;
    size_t bytes;
};

struct InkStageEndpoint {
    int gpu;
    cudaStream_t stream;
    cudaEvent_t event;
};

inline constexpr size_t kInkStageMaxCopies = 16;

inline void ink_enqueue_stage_group(const InkStageCopy* copies, size_t count,
                                    uint8_t* bounce, cudaMemcpyKind direction, cudaStream_t stream, bool batch) {
#if CUDART_VERSION >= 13050
    if (batch && count > 1 && count <= kInkStageMaxCopies) {
        std::array<void*, kInkStageMaxCopies> destinations;
        std::array<const void*, kInkStageMaxCopies> sources;
        std::array<size_t, kInkStageMaxCopies> sizes;
        size_t offset = 0;
        for (size_t i = 0; i < count; ++i) {
            const InkStageCopy& field = copies[i];
            destinations[i] = direction == cudaMemcpyDeviceToHost ? bounce + offset : field.dst;
            sources[i] = direction == cudaMemcpyDeviceToHost ? field.src : bounce + offset;
            sizes[i] = field.bytes;
            offset += field.bytes;
        }
        cudaMemcpyAttributes attributes{};
        // Each range is independent within the batch. Reads of the pinned
        // source must wait for the stream dependency between the GPUs.
        attributes.srcAccessOrder = cudaMemcpySrcAccessOrderStream;
        size_t attribute_start = 0;
        const cudaError_t status = cudaMemcpyBatchAsync(destinations.data(), sources.data(), sizes.data(), count,
                                                         &attributes, &attribute_start, 1, stream);
        if (status == cudaSuccess) return;
        if (status != cudaErrorNotSupported && status != cudaErrorCallRequiresNewerDriver) INK_CK(status);
        (void)cudaGetLastError();
    }
#else
    (void)batch;
#endif
    size_t offset = 0;
    for (size_t i = 0; i < count; ++i) {
        const InkStageCopy& field = copies[i];
        if (direction == cudaMemcpyDeviceToHost) {
            INK_CK(cudaMemcpyAsync(bounce + offset, field.src, field.bytes, direction, stream));
        } else {
            INK_CK(cudaMemcpyAsync(field.dst, bounce + offset, field.bytes, direction, stream));
        }
        offset += field.bytes;
    }
}

inline void ink_copy_stage_ranges(InkStageEndpoint from, InkStageEndpoint to, bool p2p,
                                  const InkStageCopy* copies, size_t count,
                                  uint8_t* bounce, size_t bounce_bytes, strata::core::InkStageCandidate candidate = {}) {
    if (from.gpu == to.gpu || count == 0) return;
    if (p2p) {
        INK_CK(cudaSetDevice(from.gpu));
        INK_CK(cudaEventRecord(from.event, from.stream));
        INK_CK(cudaSetDevice(to.gpu));
        INK_CK(cudaStreamWaitEvent(to.stream, from.event, 0));
        for (size_t i = 0; i < count; ++i) {
            const auto& part = copies[i];
            INK_CK(cudaMemcpyPeerAsync(part.dst, to.gpu, part.src, from.gpu, part.bytes, to.stream));
        }
        // A draft tap continues on the source stage and can overwrite its input.
        if (count == 1) {
            INK_CK(cudaEventRecord(to.event, to.stream));
            INK_CK(cudaSetDevice(from.gpu));
            INK_CK(cudaStreamWaitEvent(from.stream, to.event, 0));
            INK_CK(cudaSetDevice(to.gpu));
        }
        return;
    }

    // Disjoint ranges in the pinned buffer let both streams process a group
    // of copies with one pair of dependencies. The reverse wait protects the
    // buffer from being reused before the destination consumes it.
    for (size_t first = 0; first < count;) {
        size_t end = first;
        size_t offset = 0;
        while (end < count && end - first < candidate.ranges && copies[end].bytes <= bounce_bytes - offset) {
            offset += copies[end++].bytes;
        }
        if (end == first) throw std::logic_error("Inkling layer transfer exceeds the pinned buffer");
        INK_CK(cudaSetDevice(from.gpu));
        ink_enqueue_stage_group(copies + first, end - first, bounce, cudaMemcpyDeviceToHost, from.stream, candidate.batch);
        INK_CK(cudaEventRecord(from.event, from.stream));
        INK_CK(cudaSetDevice(to.gpu));
        INK_CK(cudaStreamWaitEvent(to.stream, from.event, 0));
        ink_enqueue_stage_group(copies + first, end - first, bounce, cudaMemcpyHostToDevice, to.stream, candidate.batch);
        INK_CK(cudaEventRecord(to.event, to.stream));
        INK_CK(cudaSetDevice(from.gpu));
        INK_CK(cudaStreamWaitEvent(from.stream, to.event, 0));
        first = end;
    }
    INK_CK(cudaSetDevice(to.gpu));
}

// One bounded search per direction. Timing events stay on the source GPU;
// the reverse dependence in ink_copy_stage_ranges closes the round trip.
class InkStageTuner {
public:
    strata::core::InkStageCandidate start(InkStageEndpoint from, const InkStageCopy* copies, size_t count) {
        if (disabled_) return {};
        size_t bytes = 0;
        for (size_t i = 0; i < count; ++i) bytes += copies[i].bytes;
        if (!shape_bytes_) { shape_bytes_ = bytes; shape_ranges_ = count; }
        if (bytes != shape_bytes_ || count != shape_ranges_) return {};
        if (search_.complete()) return search_.best();

        INK_CK(cudaSetDevice(from.gpu));
        if (pending_) {
            const cudaError_t done = cudaEventQuery(end_);
            if (done == cudaErrorNotReady) { (void)cudaGetLastError(); return search_.best(); }
            float elapsed = 0.f;
            if (done != cudaSuccess || cudaEventElapsedTime(&elapsed, begin_, end_) != cudaSuccess) {
                disable();
                return {};
            }
            pending_ = false;
            search_.observe(elapsed);
            if (search_.complete()) {
                const auto best = search_.best();
                std::fprintf(stderr, "[InkCUDA] Evolved GPU %d transfer: %zu bytes, up to %zu ranges, %s copies\n",
                             from.gpu, bytes, best.ranges, best.batch ? "batched" : "individual");
                return best;
            }
        }
        if (!begin_ && (cudaEventCreate(&begin_) != cudaSuccess || cudaEventCreate(&end_) != cudaSuccess)) {
            disable();
            return {};
        }
        if (cudaEventRecord(begin_, from.stream) != cudaSuccess) {
            disable();
            return {};
        }
        recording_ = true;
        return search_.trial();
    }

    void finish(InkStageEndpoint from, InkStageEndpoint to) {
        if (!recording_) return;
        recording_ = false;
        INK_CK(cudaSetDevice(from.gpu));
        pending_ = cudaEventRecord(end_, from.stream) == cudaSuccess;
        if (!pending_) disable();
        INK_CK(cudaSetDevice(to.gpu));
    }

    void release() noexcept {
        if (begin_) cudaEventDestroy(begin_);
        if (end_) cudaEventDestroy(end_);
        *this = InkStageTuner{};
    }

private:
    void disable() noexcept { (void)cudaGetLastError(); disabled_ = true; }
    strata::core::InkStageSearch search_;
    cudaEvent_t begin_ = nullptr, end_ = nullptr;
    size_t shape_bytes_ = 0, shape_ranges_ = 0;
    bool recording_ = false, pending_ = false, disabled_ = false;
};

}  // namespace strata::ink
