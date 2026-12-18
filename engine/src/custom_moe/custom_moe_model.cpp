// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Strata Contributors

#include "custom_moe_model.hpp"

#include <algorithm>
#include <cstring>

namespace strata::custom_moe {

bool CustomMoeRuntime::init_tiers(const std::string& model_path,
                                  std::vector<CustomExpertDesc> descs,
                                  size_t max_expert_bytes,
                                  const TierConfig& cfg,
                                  const std::vector<int64_t>& hot_order,
                                  std::string& err) {
    cfg_ = cfg;
    tier_map_.clear();
    vram_pool_.clear();
    ram_pool_.clear();
    cold_store_.close();
    vram_hits_ = 0;
    ram_hits_ = 0;

    n_total_ = static_cast<int32_t>(descs.size());
    n_vram_ = 0;
    n_ram_ = 0;
    n_ssd_ = 0;

    std::vector<int64_t> order;
    order.reserve(descs.size());
    if (!hot_order.empty()) {
        order = hot_order;
    } else {
        for (const auto& d : descs) order.push_back(d.key);
    }

    const int32_t vram_cap = std::max<int32_t>(0, cfg.vram_experts);
    const int32_t ram_cap  = std::max<int32_t>(0, cfg.ram_experts);

    for (size_t idx = 0; idx < order.size(); ++idx) {
        const int64_t key = order[idx];
        if (tier_map_.find(key) != tier_map_.end()) continue;
        if (n_vram_ < vram_cap) {
            tier_map_[key] = ExpertTier::VRAM;
            ++n_vram_;
        } else if (n_ram_ < ram_cap) {
            tier_map_[key] = ExpertTier::RAM;
            ++n_ram_;
        } else {
            tier_map_[key] = ExpertTier::SSD;
            ++n_ssd_;
        }
    }

    // Ensure every descriptor in `descs` has an assigned tier.
    std::vector<CustomExpertDesc> ssd_descs;
    for (auto& d : descs) {
        auto it = tier_map_.find(d.key);
        if (it == tier_map_.end()) {
            if (n_vram_ < vram_cap) {
                d.tier = ExpertTier::VRAM;
                ++n_vram_;
            } else if (n_ram_ < ram_cap) {
                d.tier = ExpertTier::RAM;
                ++n_ram_;
            } else {
                d.tier = ExpertTier::SSD;
                ++n_ssd_;
            }
            tier_map_[d.key] = d.tier;
        } else {
            d.tier = it->second;
        }
        if (d.tier == ExpertTier::SSD) {
            ssd_descs.push_back(d);
        }
    }

    if (n_ssd_ > 0) {
        if (!cfg.ssd_stream) {
            err = "CustomMoeRuntime: " + std::to_string(n_ssd_) +
                  " experts require Tier 3 SSD streaming, but ssd_stream is disabled";
            return false;
        }
        const size_t budget_bytes = std::max<size_t>(1u, cfg.cold_budget_mib) * 1024u * 1024u;
        if (!cold_store_.open(model_path, std::move(ssd_descs), max_expert_bytes, budget_bytes, err)) {
            return false;
        }
    }
    return true;
}

bool CustomMoeRuntime::attach_lora(const std::string& lora_path, float scale, std::string& err) {
    return loras_.add_gguf(lora_path, scale, err);
}

void CustomMoeRuntime::attach_lora_adapter(LoraAdapter adapter) {
    loras_.add_adapter(std::move(adapter));
}

ExpertTier CustomMoeRuntime::tier_of(int64_t key) const noexcept {
    auto it = tier_map_.find(key);
    return (it != tier_map_.end()) ? it->second : ExpertTier::SSD;
}

void CustomMoeRuntime::set_resident_bytes(int64_t key, std::vector<uint8_t> bytes) {
    const ExpertTier t = tier_of(key);
    if (t == ExpertTier::VRAM) {
        vram_pool_[key] = std::move(bytes);
    } else if (t == ExpertTier::RAM) {
        ram_pool_[key] = std::move(bytes);
    }
}

const uint8_t* CustomMoeRuntime::resolve_expert(int64_t key, uint32_t& out_bytes, std::string& err) {
    const ExpertTier t = tier_of(key);
    if (t == ExpertTier::VRAM) {
        auto it = vram_pool_.find(key);
        if (it != vram_pool_.end()) {
            ++vram_hits_;
            out_bytes = static_cast<uint32_t>(it->second.size());
            return it->second.data();
        }
    } else if (t == ExpertTier::RAM) {
        auto it = ram_pool_.find(key);
        if (it != ram_pool_.end()) {
            ++ram_hits_;
            out_bytes = static_cast<uint32_t>(it->second.size());
            return it->second.data();
        }
    }
    return cold_store_.fetch(key, out_bytes, err);
}

bool CustomMoeRuntime::forward_expert_proj_f32(int64_t key,
                                               const std::string& target_tensor,
                                               uint32_t expert_id,
                                               const float* x, uint32_t in_dim,
                                               float* y, uint32_t out_dim,
                                               std::string& err) {
    uint32_t bytes = 0;
    const uint8_t* raw = resolve_expert(key, bytes, err);
    if (!raw) return false;
    const size_t need_bytes = static_cast<size_t>(out_dim) * in_dim * sizeof(float);
    if (bytes < need_bytes) {
        err = "CustomMoeRuntime: expert weight buffer smaller than [out_dim, in_dim] FP32 matrix";
        return false;
    }
    const float* w = reinterpret_cast<const float*>(raw);
    for (uint32_t o = 0; o < out_dim; ++o) {
        const float* row = w + static_cast<size_t>(o) * in_dim;
        float acc = 0.0f;
        for (uint32_t i = 0; i < in_dim; ++i) {
            acc += row[i] * x[i];
        }
        y[o] = acc;
    }
    // Apply stacked routed-expert LoRA adapters (always Tier 1/2 resident; zero extra NVMe seeks)
    loras_.apply_expert(target_tensor, expert_id, x, in_dim, y, out_dim, lora_scratch_);
    return true;
}

TierSummary CustomMoeRuntime::summary() const noexcept {
    TierSummary s{};
    s.total_experts     = n_total_;
    s.vram_experts      = n_vram_;
    s.ram_experts       = n_ram_;
    s.ssd_experts       = n_ssd_;
    s.lora_count        = loras_.size();
    s.lora_dense_bytes  = loras_.total_dense_bytes();
    s.lora_expert_bytes = loras_.total_expert_bytes();
    return s;
}

ColdStoreStats CustomMoeRuntime::stats() const {
    ColdStoreStats st = cold_store_.stats();
    st.vram_hits = vram_hits_;
    st.ram_hits  = ram_hits_;
    return st;
}

}  // namespace strata::custom_moe
