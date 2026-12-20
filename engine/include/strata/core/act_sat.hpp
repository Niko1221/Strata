// include/strata/core/act_sat.hpp - NVFP4 W4A4 activation saturation (clamping) for pre-Blackwell GPUs / CPU.
//
// Models QAT-trained in NVFP4 W4A4 rely on activation saturation at
// +/- 6.0 * 448.0 * input_scale (= 2688.0 * input_scale). When executed on backends that keep
// activations in higher precision (Q8_1 / FP16 / FP32 on Ampere SM86 or CPU), clamping activations
// to the same range restores W4A4 accuracy (matching llama.cpp's nvfp4_act_sat.patch).
//
// Enabled automatically when the loaded GGUF carries `.input_scale` tensors (and no F8_E4M3 weights).
// Set STRATA_NVFP4_ACT_SAT=0 to disable.
#pragma once

#include <atomic>
#include <cstddef>
#include <cstdlib>
#include <mutex>
#include <vector>

namespace strata {
class GgufFile;
}

namespace strata::core {

inline constexpr int kActSatMaxLayers = 128;
inline constexpr int kActSatMaxDevices = 16;

struct LayerActSat {
    float gu_limit = 0.0f;
    std::vector<float> down_host;
    std::atomic<float*> down_dev[kActSatMaxDevices] = {};
    std::vector<float> down_wscale_host;
    std::atomic<float*> down_wscale_dev[kActSatMaxDevices] = {};
};

struct ActSatStore {
    LayerActSat layers[kActSatMaxLayers];
    std::atomic<bool> any{false};
    std::atomic<bool> native_skip{false};
    std::mutex mu;
};

inline ActSatStore& act_sat_store() noexcept {
    static ActSatStore s;
    return s;
}

/// True unless STRATA_NVFP4_ACT_SAT=0.
inline bool act_sat_enabled() noexcept {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_NVFP4_ACT_SAT");
        return !(v != nullptr && std::atoi(v) == 0);
    }();
    return on;
}

/// True if at least one activation saturation limit was loaded from the GGUF.
inline bool act_sat_active() noexcept { return act_sat_store().any.load(std::memory_order_acquire); }

/// Reset cached host/device limits and weight scales before loading a new model.
void act_sat_reset() noexcept;

/// Pre-upload any loaded down limits / weight scales onto the current GPU (call before CUDA graph capture).
void act_sat_warm_device() noexcept;

/// Load per-layer routed-MoE `.input_scale` and `ffn_down_exps.scale` tensors from an open GGUF file.
/// Safe to call across multiple shards; skips native FP8 (39) and NVFP4 (40) GGUFs.
size_t act_sat_load_moe_from_gguf(const strata::GgufFile& gguf);

/// Per-layer gate/up routed-MoE activation clamp limit (0.0f = no clamping).
inline float act_sat_layer_gu_limit(int layer) noexcept {
    const auto& s = act_sat_store();
    if (!s.any.load(std::memory_order_acquire) || layer < 0 || layer >= kActSatMaxLayers) return 0.0f;
    return s.layers[layer].gu_limit;
}

/// Per-layer per-expert down routed-MoE activation clamp limits on host (256 floats, or nullptr).
inline const float* act_sat_layer_down_limits_host(int layer) noexcept {
    const auto& s = act_sat_store();
    if (!s.any.load(std::memory_order_acquire) || layer < 0 || layer >= kActSatMaxLayers) return nullptr;
    const auto& v = s.layers[layer].down_host;
    return v.empty() ? nullptr : v.data();
}

/// Per-layer per-expert down routed-MoE activation clamp limits on active GPU (256 floats, or nullptr).
const float* act_sat_layer_down_limits_dev(int layer) noexcept;

/// Per-layer per-expert down routed-MoE weight scales (`ffn_down_exps.scale`) on host (256 floats, or nullptr).
inline const float* act_sat_layer_down_wscales_host(int layer) noexcept {
    const auto& s = act_sat_store();
    if (layer < 0 || layer >= kActSatMaxLayers) return nullptr;
    const auto& v = s.layers[layer].down_wscale_host;
    return v.empty() ? nullptr : v.data();
}

/// Per-layer per-expert down routed-MoE weight scales (`ffn_down_exps.scale`) on active GPU (256 floats, or nullptr).
const float* act_sat_layer_down_wscales_dev(int layer) noexcept;

}  // namespace strata::core
