#pragma once

#include "strata/kernels/cpu/pool.hpp"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace strata::kernels::cpu {

// Basalt-style L3 cache pre-warming (STRATA_CPU_WARM=1..4, default 0 = off).
// After layer l's CPU expert batch completes, parked pool workers score layer l+1's 4-bit compressed router
// on layer l's FFN input, rank predicted CPU-only experts (res[e] < 0) by summed softmax weight, and read
// the top `top_n` blobs (gate/up first, then down) into L3 cache while the GPU runs layer l+1's attention.
// Compatible with all pool modes including STRATA_POOL_DEP=1 and STRATA_POOL_CCD_LOCAL=1.
struct CpuWarm {
    static constexpr int kMaxTop = 4;
    static constexpr int kMaxExperts = 512;

    using BlobFn = const uint8_t* (*)(void* ctx, int layer, int expert);

    ExpertPool* pool = nullptr;
    BlobFn blob_fn = nullptr;
    void* blob_ctx = nullptr;

    std::vector<uint8_t> rq;  ///< [n_layers][n_expert][n_embd / 2]: low nibble = val[i]+8, high nibble = val[i+16]+8
    std::vector<float> rs;    ///< [n_layers][n_expert][n_embd / 32]
    int n_layers = 0;
    int n_expert = 0;
    int n_embd = 0;
    int top_n = 1;

    // In-flight job state (written by host before pool->idle_start, read-only by workers)
    int layer = 0;
    int n_tok = 0;
    int k = 0;
    size_t down_off = 0;
    size_t bytes = 0;
    std::vector<int8_t> xq;     ///< [n_tok][n_embd]
    std::vector<float> xs;      ///< [n_tok][n_embd / 32]
    std::vector<int32_t> res;   ///< [n_expert]
    std::vector<float> logits;  ///< [n_tok][n_expert]

    // Worker coordination
    alignas(64) std::atomic<int> arrive{0};
    alignas(64) std::atomic<int> ready{0};
    int n_picks = 0;
    const uint8_t* blobs[kMaxTop] = {};
    std::atomic<uint64_t> sink{0};

    ~CpuWarm() { stop(); }

    bool enabled() const { return pool != nullptr && !rq.empty() && blob_fn != nullptr; }

    void stop() {
        if (pool != nullptr) pool->idle_stop();
    }

    /// Compress all layers' BF16 routers [n_expert x n_embd] to 4-bit (~10 MiB for 40x256x2048).
    bool init_bf16(int n_layers_, int n_expert_, int n_embd_, const uint16_t* const* layers,
                   ExpertPool* pool_, BlobFn fn, void* ctx, int top_n_ = 1);
    /// Compress all layers' FP32 routers [n_expert x n_embd] to 4-bit.
    bool init_f32(int n_layers_, int n_expert_, int n_embd_, const float* const* layers,
                  ExpertPool* pool_, BlobFn fn, void* ctx, int top_n_ = 1);

    /// Launch background L3 warm-up for `next_layer` on `pool`'s parked workers.
    void trigger(int next_layer, const float* x_f, int n_tok_, int k_,
                 const int32_t* res_row, size_t down_off_, size_t bytes_);
};

}  // namespace strata::kernels::cpu
