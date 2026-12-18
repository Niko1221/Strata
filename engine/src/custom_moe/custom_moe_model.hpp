// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Strata Contributors
//
// engine/src/custom_moe/custom_moe_model.hpp - 3-tier VRAM / RAM / SSD MoE + LoRA runtime model
// for custom fine-tuned GGUF architectures.

#pragma once

#include "lora_adapter.hpp"
#include "moe_cold_store.hpp"

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace strata::custom_moe {

struct TierConfig {
    int32_t vram_experts    = 0;
    int32_t ram_experts     = 0;
    bool    ssd_stream      = true;
    size_t  cold_budget_mib = 1024;
    int32_t max_context     = 32768;
    std::string kv_quant    = "int8";
};

struct TierSummary {
    int32_t total_experts = 0;
    int32_t vram_experts  = 0;
    int32_t ram_experts   = 0;
    int32_t ssd_experts   = 0;
    size_t  lora_count    = 0;
    size_t  lora_dense_bytes  = 0;
    size_t  lora_expert_bytes = 0;
};

/// Manages 3-tier residency (VRAM / RAM / SSD) for routed MoE experts and composes stacked LoRA
/// adapters on top of every expert's base FFN projection regardless of which tier served the weight.
class CustomMoeRuntime {
public:
    /// Partition `total_experts` across Tier 1 (VRAM), Tier 2 (RAM), and Tier 3 (SSD) according to `cfg`.
    /// `hot_order` optionally lists expert keys from hottest to coldest; if empty, natural index order is used.
    bool init_tiers(const std::string& model_path,
                    std::vector<CustomExpertDesc> descs,
                    size_t max_expert_bytes,
                    const TierConfig& cfg,
                    const std::vector<int64_t>& hot_order,
                    std::string& err);

    /// Attach a GGUF LoRA adapter (`scale` multiplier).
    bool attach_lora(const std::string& lora_path, float scale, std::string& err);
    void attach_lora_adapter(LoraAdapter adapter);

    /// Query which tier holds expert `key`.
    ExpertTier tier_of(int64_t key) const noexcept;

    /// Populate Tier 1 (VRAM/hot) or Tier 2 (RAM/warm) resident weight bytes for `key`.
    void set_resident_bytes(int64_t key, std::vector<uint8_t> bytes);

    /// Resolve expert `key`'s raw weight bytes from Tier 1 -> Tier 2 -> Tier 3 (MoeColdStore).
    const uint8_t* resolve_expert(int64_t key, uint32_t& out_bytes, std::string& err);

    /// Run a linear projection `y = W_base(x) + sum_i LoRA_i(x)` for a routed expert (FP32 reference path),
    /// transparently fetching Tier 3 experts from NVMe ColdStore and applying Tier 1/2 expert LoRAs.
    bool forward_expert_proj_f32(int64_t key,
                                 const std::string& target_tensor,
                                 uint32_t expert_id,
                                 const float* x, uint32_t in_dim,
                                 float* y, uint32_t out_dim,
                                 std::string& err);

    TierSummary summary() const noexcept;
    ColdStoreStats stats() const;
    const MoeColdStore& cold_store() const noexcept { return cold_store_; }
    const LoraStack& loras() const noexcept { return loras_; }

private:
    TierConfig cfg_{};
    std::unordered_map<int64_t, ExpertTier> tier_map_;
    std::unordered_map<int64_t, std::vector<uint8_t>> vram_pool_;
    std::unordered_map<int64_t, std::vector<uint8_t>> ram_pool_;
    MoeColdStore cold_store_;
    LoraStack loras_;
    std::vector<float> lora_scratch_;
    uint64_t vram_hits_ = 0;
    uint64_t ram_hits_  = 0;
    int32_t n_total_ = 0;
    int32_t n_vram_  = 0;
    int32_t n_ram_   = 0;
    int32_t n_ssd_   = 0;
};

}  // namespace strata::custom_moe
