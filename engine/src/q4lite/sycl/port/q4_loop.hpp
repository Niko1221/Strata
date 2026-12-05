// src/q4lite/q4_loop.hpp - Qwen4-35B-A3B Dual-Coda Recurrent Loop Adapter (strata_dual_coda_loop_v1, Gate G7).
//
// Loads Qwen4-35B-A3B-Loop.safetensors (289 BF16 tensors: 16 core mixers L12..27, core_lora pass_1/pass_2 L12..27,
// coda_lora universal/compact L28..39, and meta.cd_omega[12]) into one GPU arena.  When passes < 2 (or no adapter loaded),
// the main engine bypasses all loop code with zero overhead and bit-identical outputs.
#pragma once

#include <cuda_runtime.h>

#include <cstdint>
#include <string>
#include <vector>

namespace strata::q4lite {

struct LoopLoraPair {
    const float* attn_a = nullptr;   // [128, 2048]
    const float* attn_b = nullptr;   // [2048, 128]
    const float* mlp_a  = nullptr;   // [128, 2048]
    const float* mlp_b  = nullptr;   // [2048, 128]
};

struct LoopMixerWeights {
    const float* norm  = nullptr;    // [8192] raw (kernel applies 1 + norm)
    const float* mix_a = nullptr;    // [56, 8192]
    const float* mix_b = nullptr;    // [8192, 56]
    const float* gate  = nullptr;    // [8192]
};

class LoopAdapter {
public:
    static constexpr int kCoreStart = 12;
    static constexpr int kCoreEnd   = 28;   // exclusive: layers 12..27 (16 layers)
    static constexpr int kCodaStart = 28;
    static constexpr int kCodaEnd   = 40;   // exclusive: layers 28..39 (12 layers)
    static constexpr int kRankLora  = 128;
    static constexpr int kRankMix   = 56;
    static constexpr int kThinkCloseId = 248069;   // </think>
    static constexpr float kLoraScale  = 0.25f;

    LoopAdapter() = default;
    ~LoopAdapter() { release(); }
    LoopAdapter(const LoopAdapter&) = delete;
    LoopAdapter& operator=(const LoopAdapter&) = delete;

    // coda_mode: "auto" ("compact" for Compact tier, "universal" for Balanced/Ultra), "compact", or "universal"
    bool load(const std::string& safetensors_path, const std::string& model_tier, const std::string& coda_mode, int device, std::string& err);
    void release();

    bool loaded() const { return arena_ != nullptr; }
    const std::string& active_coda() const { return active_coda_; }
    uint64_t bytes() const { return arena_bytes_; }

    LoopMixerWeights mixer[16];          // il - 12 (0..15)
    LoopLoraPair core_pass[2][16];       // [pass_idx - 1 (0..1)][il - 12]
    LoopLoraPair coda[12];               // [il - 28 (0..11)]
    float cd_omega[12] = {};             // host copy clamped to [0, 1]

    // GPU helpers (host launchers calling gemv_f32 + glue kernels)
    void apply_mixer(int il, const float* r_entry, const float* r_loop_exit, int N, float eps,
                     float* r_mixed, float* scratch_hd, float* scratch_rmix, cudaStream_t s) const;
    void apply_lora_attn(const LoopLoraPair& lp, const float* x, const float* d_omega, int N,
                         float* y, float* scratch_rlora, float* scratch_dy, cudaStream_t s) const;
    void apply_lora_mlp(const LoopLoraPair& lp, const float* x, const float* d_omega, int N,
                        float* y, float* scratch_rlora, float* scratch_dy, cudaStream_t s) const;

private:
    float* arena_ = nullptr;
    size_t arena_bytes_ = 0;
    std::string active_coda_;
};

}  // namespace strata::q4lite
