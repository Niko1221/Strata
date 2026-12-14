// include/strata/kernels/peft_lora.hpp - Sidecar PEFT LoRA & Multi-LoRA Chaining for Strata (CUDA).
//
// Opt-in (--lora NAME=PATH[:DEFAULT_SCALE], repeatable up to kPeftMaxAdapters):
//   * Zero overhead and bit-identical to stock when no LoRA is loaded (or when all active scales are 0).
//   * Accepts HuggingFace PEFT directories (adapter_config.json + adapter_model.safetensors) or direct .safetensors.
//   * Keeps adapter weights resident in VRAM (~26 MiB per rank-32 QSA adapter) with pre-folded alpha/r scaling.
//   * Per-request adapter selection & additive stacking/chaining (`lora=none` | `lora=a[:s1],b[:s2]`):
//       y += sum_k s_k * (x @ A_k^T) @ B_eff_k^T
//     via a device-side scale table so captured CUDA graphs never require recapture.
//   * Orthogonal to --loop-adapter and --control-vector-scaled: composes cleanly with both.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace strata::kernels {

constexpr int kPeftMaxAdapters = 16;

enum class PeftTarget : int {
    kGdnQkv = 0,
    kGdnZ = 1,
    kGdnA = 2,
    kGdnB = 3,
    kGdnOut = 4,
    kQsaQ = 5,
    kQsaK = 6,
    kQsaV = 7,
    kQsaO = 8,
    kMoeGate = 9,
    kShGate = 10,
    kShUp = 11,
    kShDown = 12,
    kCount = 13,
};

struct PeftAdapterInfo {
    std::string name;
    std::string path;
    float default_scale = 1.0f;
    int max_rank = 0;
    int num_hooks = 0;
    uint64_t bytes_vram = 0;
    uint64_t digest = 0;
};

struct PeftLoraRegistry {
    bool is_loaded = false;
    int64_t n_layers = 0;
    std::vector<PeftAdapterInfo> adapters;
    std::vector<uint32_t> target_mask;  ///< [n_layers * PeftTarget::kCount], bit a => adapter a hooks (layer, target)

    bool loaded() const { return is_loaded && !adapters.empty(); }
    int count() const { return (int) adapters.size(); }

    uint32_t mask(int64_t layer, PeftTarget target) const {
        if (!is_loaded || layer < 0 || layer >= n_layers) return 0u;
        const size_t idx = (size_t) layer * (size_t) PeftTarget::kCount + (size_t) target;
        return idx < target_mask.size() ? target_mask[idx] : 0u;
    }

    bool has_target(int64_t layer, PeftTarget target) const { return mask(layer, target) != 0u; }

    bool has_gdn(int64_t layer) const {
        return has_target(layer, PeftTarget::kGdnQkv) || has_target(layer, PeftTarget::kGdnZ) ||
               has_target(layer, PeftTarget::kGdnA) || has_target(layer, PeftTarget::kGdnB) ||
               has_target(layer, PeftTarget::kGdnOut);
    }

    bool has_gdn_ab(int64_t layer) const {
        return has_target(layer, PeftTarget::kGdnA) || has_target(layer, PeftTarget::kGdnB);
    }

    bool has_qsa(int64_t layer) const {
        return has_target(layer, PeftTarget::kQsaQ) || has_target(layer, PeftTarget::kQsaK) ||
               has_target(layer, PeftTarget::kQsaV) || has_target(layer, PeftTarget::kQsaO);
    }

    bool has_shared(int64_t layer) const {
        return has_target(layer, PeftTarget::kShGate) || has_target(layer, PeftTarget::kShUp) ||
               has_target(layer, PeftTarget::kShDown);
    }

    int find(const std::string& name) const {
        for (int i = 0; i < (int) adapters.size(); ++i) {
            if (adapters[(size_t) i].name == name) return i;
        }
        return -1;
    }
};

#if defined(STRATA_HAVE_PEFT_LORA)
/// Global loaded PEFT LoRA registry (empty until `peft_lora_load`).
const PeftLoraRegistry& peft_lora();

/// Load one PEFT LoRA adapter onto the current device. Repeatable up to `kPeftMaxAdapters`.
bool peft_lora_load(const std::string& name, const std::string& path, float default_scale, int64_t n_layers,
                    std::string& summary, std::string& err);

/// Replicate all loaded adapters onto the current device (for multi-GPU layer splits).
bool peft_lora_replicate(std::string& err);

/// Parse a per-request `lora=...` specification into a runtime scale vector of length `peft_lora().count()`.
///   "" or "default"              -> each adapter's startup default_scale
///   "none", "off", or "0"        -> all 0.0f (bit-identical to stock base weights)
///   "a[:scale],b[:scale],..."    -> stack/chain the named adapters (scale defaults to 1.0f)
bool peft_lora_parse_spec(const std::string& spec, std::vector<float>& scales, std::string& err);

/// Update device-side active scale vectors across every device holding the adapters (CUDA-graph safe).
bool peft_lora_set_active(const std::vector<float>& scales, std::string& err);

/// Current active scales (host mirror).
const std::vector<float>& peft_lora_active_scales();

/// Deterministic 64-bit key for the active scale vector (0 when all scales are 0.0f).
uint64_t peft_lora_cache_key(const std::vector<float>& scales);

/// Free all device/host PEFT LoRA storage.
void peft_lora_free();

/// Add stacked PEFT LoRA deltas `y += sum_a s_a * (x @ A_a^T) @ B_eff_a^T` for `n_tok` rows.
///   `in_graph = true`:  always launches device-scale custom kernels (safe inside captured CUDA graphs).
///   `in_graph = false`: skips zero-scale adapters on host and uses cuBLAS SGEMM for large `n_tok` (prefill).
///   `scratch_slot`:     0 = main stream, 1 = QSA/GDN side_proj stream, 2 = shared-expert side stream.
void peft_lora_add(const float* x, int x_ld, float* y, int y_ld, int64_t layer, PeftTarget target, int n_tok,
                   void* stream, bool in_graph = true, int scratch_slot = 0);

/// Same as `peft_lora_add` with IEEE FP16 (`uint16_t`) input activations (prefill path, `in_graph = false`).
void peft_lora_add_f16(const uint16_t* x_f16, int x_ld, float* y, int y_ld, int64_t layer, PeftTarget target,
                       int n_tok, void* stream, int scratch_slot = 0);

#else
inline const PeftLoraRegistry& peft_lora() {
    static const PeftLoraRegistry empty{};
    return empty;
}
inline bool peft_lora_load(const std::string&, const std::string&, float, int64_t, std::string&, std::string& err) {
    err = "PEFT LoRA sidecar adapters require a CUDA build (STRATA_HAVE_PEFT_LORA)";
    return false;
}
inline bool peft_lora_replicate(std::string&) { return true; }
inline bool peft_lora_parse_spec(const std::string& spec, std::vector<float>& scales, std::string& err) {
    scales.clear();
    if (spec.empty() || spec == "none" || spec == "off" || spec == "0" || spec == "default") return true;
    err = "PEFT LoRA sidecar adapters require a CUDA build (STRATA_HAVE_PEFT_LORA)";
    return false;
}
inline bool peft_lora_set_active(const std::vector<float>&, std::string&) { return true; }
inline const std::vector<float>& peft_lora_active_scales() {
    static const std::vector<float> empty{};
    return empty;
}
inline uint64_t peft_lora_cache_key(const std::vector<float>&) { return 0ull; }
inline void peft_lora_free() {}
inline void peft_lora_add(const float*, int, float*, int, int64_t, PeftTarget, int, void*, bool = true, int = 0) {}
inline void peft_lora_add_f16(const uint16_t*, int, float*, int, int64_t, PeftTarget, int, void*, int = 0) {}
#endif
}  // namespace strata::kernels
