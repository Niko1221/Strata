// SPDX-License-Identifier: MIT
// include/strata/core/vision_layer_stream.hpp - Model-agnostic double-buffered 2-slot GPU vision layer streamer.
// Keeps 2 transformer layers on GPU (slot[0], slot[1]) and overlaps async H2D prefetch of layer l + 1 on a
// dedicated copy stream with compute of layer l. Stages host weights page-locked with automatic pageable fallback.
#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <string>
#include <vector>

namespace strata::core {

enum class VisionStreamPolicy : int { Auto = -1, Resident = 0, Stream2Slot = 1 };

inline VisionStreamPolicy vision_stream_env() noexcept {
    const char* e = std::getenv("STRATA_VISION_STREAM");
    if (!e || !e[0]) return VisionStreamPolicy::Auto;
    if (e[0] == '1') return VisionStreamPolicy::Stream2Slot;
    if (e[0] == '0') return VisionStreamPolicy::Resident;
    return VisionStreamPolicy::Auto;
}

inline bool vision_stream_no_pin_env() noexcept {
    const char* e = std::getenv("STRATA_VISION_STREAM_NO_PIN");
    return e && e[0] == '1';
}

inline bool vision_should_stream(uint64_t full_bytes, int n_layers, uint64_t headroom_bytes = 256ull << 20) noexcept {
    if (n_layers <= 2) return false;
    const VisionStreamPolicy pol = vision_stream_env();
    if (pol != VisionStreamPolicy::Auto) return pol == VisionStreamPolicy::Stream2Slot;
    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) { (void)cudaGetLastError(); return false; }
    return static_cast<uint64_t>(free_b) < full_bytes + headroom_bytes;
}

class VisionLayerStream {
public:
    VisionLayerStream() = default;
    ~VisionLayerStream() { reset(); }
    VisionLayerStream(const VisionLayerStream&) = delete;
    VisionLayerStream& operator=(const VisionLayerStream&) = delete;

    bool init(int n_layers, uint64_t layer_bytes, uint8_t* ext_slot0, uint8_t* ext_slot1, std::string& err) {
        reset();
        if (n_layers <= 0 || layer_bytes == 0 || !ext_slot0 || !ext_slot1) {
            err = "vision stream: invalid geometry or null device slots";
            return false;
        }
        n_layers_ = n_layers; layer_bytes_ = layer_bytes;
        slot_[0] = ext_slot0; slot_[1] = ext_slot1; owns_slots_ = false;
        return init_host_and_sync(err);
    }

    bool init_owned(int n_layers, uint64_t layer_bytes, std::string& err) {
        reset();
        if (n_layers <= 0 || layer_bytes == 0) { err = "vision stream: invalid geometry"; return false; }
        uint8_t* buf = nullptr;
        const cudaError_t e = cudaMalloc(reinterpret_cast<void**>(&buf), static_cast<size_t>(2 * layer_bytes));
        if (e != cudaSuccess) {
            (void)cudaGetLastError();
            err = std::string("vision stream: cudaMalloc 2-slot buffer failed: ") + cudaGetErrorString(e);
            return false;
        }
        n_layers_ = n_layers; layer_bytes_ = layer_bytes;
        slot_[0] = buf; slot_[1] = buf + layer_bytes; owns_slots_ = true;
        return init_host_and_sync(err);
    }

    void reset() noexcept {
        if (copy_s_) { (void)cudaStreamSynchronize(copy_s_); (void)cudaStreamDestroy(copy_s_); copy_s_ = nullptr; }
        for (int i = 0; i < 2; ++i) {
            if (ready_[i]) { (void)cudaEventDestroy(ready_[i]); ready_[i] = nullptr; }
            if (done_[i])  { (void)cudaEventDestroy(done_[i]);  done_[i]  = nullptr; }
        }
        if (owns_slots_ && slot_[0]) (void)cudaFree(slot_[0]);
        slot_[0] = slot_[1] = nullptr; owns_slots_ = false;
        if (h_pinned_) { (void)cudaFreeHost(h_pinned_); h_pinned_ = nullptr; }
        h_pageable_.clear(); h_pageable_.shrink_to_fit();
        host_base_ = nullptr; n_layers_ = 0; layer_bytes_ = 0;
    }

    bool active() const noexcept { return host_base_ != nullptr && slot_[0] != nullptr; }
    bool is_pinned() const noexcept { return h_pinned_ != nullptr; }
    int n_layers() const noexcept { return n_layers_; }
    uint64_t layer_bytes() const noexcept { return layer_bytes_; }
    uint64_t device_bytes() const noexcept { return active() ? 2 * layer_bytes_ : 0; }
    uint8_t* dev_slot(int s) const noexcept { return slot_[s & 1]; }
    uint8_t* host_layer(int l) noexcept { return host_base_ + static_cast<size_t>(l) * static_cast<size_t>(layer_bytes_); }
    const uint8_t* host_layer(int l) const noexcept { return host_base_ + static_cast<size_t>(l) * static_cast<size_t>(layer_bytes_); }

    template <class Fn>
    bool for_each_layer(cudaStream_t compute_s, Fn&& fn, std::string& err) {
        if (!active()) { err = "vision stream: not initialized"; return false; }
        auto fail = [&](const char* what, cudaError_t e) {
            (void)cudaStreamSynchronize(copy_s_); (void)cudaStreamSynchronize(compute_s);
            err = std::string("vision stream: ") + what + ": " + cudaGetErrorString(e);
            return false;
        };
        cudaError_t e = cudaMemcpyAsync(slot_[0], host_layer(0), static_cast<size_t>(layer_bytes_), cudaMemcpyHostToDevice, copy_s_);
        if (e != cudaSuccess) return fail("cudaMemcpyAsync layer 0", e);
        if ((e = cudaEventRecord(ready_[0], copy_s_)) != cudaSuccess) return fail("cudaEventRecord ready 0", e);
        for (int l = 0; l < n_layers_; ++l) {
            const int cur = l & 1;
            if (l + 1 < n_layers_) {
                const int nxt = (l + 1) & 1;
                if (l + 1 >= 2 && (e = cudaStreamWaitEvent(copy_s_, done_[nxt], 0)) != cudaSuccess)
                    return fail("cudaStreamWaitEvent done", e);
                if ((e = cudaMemcpyAsync(slot_[nxt], host_layer(l + 1), static_cast<size_t>(layer_bytes_), cudaMemcpyHostToDevice, copy_s_)) != cudaSuccess)
                    return fail("cudaMemcpyAsync next layer", e);
                if ((e = cudaEventRecord(ready_[nxt], copy_s_)) != cudaSuccess) return fail("cudaEventRecord ready", e);
            }
            if ((e = cudaStreamWaitEvent(compute_s, ready_[cur], 0)) != cudaSuccess) return fail("cudaStreamWaitEvent ready", e);
            if (!fn(l, slot_[cur], compute_s)) {
                (void)cudaStreamSynchronize(copy_s_); (void)cudaStreamSynchronize(compute_s);
                return false;
            }
            if ((e = cudaEventRecord(done_[cur], compute_s)) != cudaSuccess) return fail("cudaEventRecord done", e);
        }
        if ((e = cudaStreamWaitEvent(copy_s_, done_[(n_layers_ - 1) & 1], 0)) != cudaSuccess)
            return fail("cudaStreamWaitEvent final done", e);
        if (n_layers_ >= 2 && (e = cudaStreamWaitEvent(copy_s_, done_[(n_layers_ - 2) & 1], 0)) != cudaSuccess)
            return fail("cudaStreamWaitEvent prev done", e);
        return true;
    }

private:
    bool init_host_and_sync(std::string& err) {
        const size_t host_total = static_cast<size_t>(layer_bytes_) * static_cast<size_t>(n_layers_);
        if (!vision_stream_no_pin_env() &&
            cudaHostAlloc(reinterpret_cast<void**>(&h_pinned_), host_total, cudaHostAllocPortable) == cudaSuccess) {
            host_base_ = h_pinned_;
        } else {
            (void)cudaGetLastError();
            h_pageable_.assign(host_total, 0);
            host_base_ = h_pageable_.data();
        }
        auto mk = [&](cudaError_t e, const char* what) {
            if (e == cudaSuccess) return true;
            err = std::string("vision stream: ") + what + ": " + cudaGetErrorString(e);
            reset();
            return false;
        };
        if (!mk(cudaStreamCreateWithFlags(&copy_s_, cudaStreamNonBlocking), "cudaStreamCreateWithFlags")) return false;
        for (int i = 0; i < 2; ++i) {
            if (!mk(cudaEventCreateWithFlags(&ready_[i], cudaEventDisableTiming), "cudaEventCreateWithFlags ready")) return false;
            if (!mk(cudaEventCreateWithFlags(&done_[i], cudaEventDisableTiming), "cudaEventCreateWithFlags done")) return false;
        }
        return true;
    }

    int n_layers_ = 0;
    uint64_t layer_bytes_ = 0;
    uint8_t* slot_[2] = {nullptr, nullptr};
    bool owns_slots_ = false;
    uint8_t* h_pinned_ = nullptr;
    std::vector<uint8_t> h_pageable_;
    uint8_t* host_base_ = nullptr;
    cudaStream_t copy_s_ = nullptr;
    cudaEvent_t ready_[2] = {nullptr, nullptr};
    cudaEvent_t done_[2] = {nullptr, nullptr};
};

}  // namespace strata::core
