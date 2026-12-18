// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Strata Contributors
//
// engine/src/custom_moe/lora_adapter.hpp - GGUF v3 LoRA adapter loader & multi-LoRA stack
// for Strata's 3-tier Custom MoE + Dense engine.
//
// Tier policy:
//   - Dense / attention / shared-expert LoRAs (`attn_*`, `ffn_*_shexp`) are tiny and pinned in Tier 1.
//   - Routed-expert MoE LoRAs (`ffn_*_exps.lora_a/b`) are indexed per (layer, expert_id) and kept
//     resident in Tier 1/Tier 2 so Tier 3 NVMe-streamed cold experts never require a second disk seek.

#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace strata::custom_moe {

/// Single low-rank projection pair: delta(x) = (scale * alpha / rank) * B @ (A @ x)
/// where A has shape [rank, in_dim] (row-major) and B has shape [out_dim, rank] (row-major).
struct LoraMatrixPair {
    uint32_t in_dim  = 0;
    uint32_t out_dim = 0;
    uint32_t rank    = 0;
    float    alpha   = 0.0f;
    /// A: [rank * in_dim] FP32
    std::vector<float> a;
    /// B: [out_dim * rank] FP32
    std::vector<float> b;
    bool is_expert = false;
    uint32_t n_experts = 1;  ///< >1 for stacked MoE expert LoRAs (slice e starts at e * rank * dim)
};

/// One loaded GGUF v3 LoRA adapter with its user-chosen scale multiplier.
class LoraAdapter {
public:
    bool load_gguf(const std::string& path, float scale, std::string& err);

    /// Add a synthetic/programmatic LoRA pair (used by unit tests and in-memory bridges).
    void add_pair(const std::string& target_tensor, LoraMatrixPair pair);

    const std::string& path() const noexcept { return path_; }
    const std::string& architecture() const noexcept { return arch_; }
    float scale() const noexcept { return scale_; }
    float default_alpha() const noexcept { return default_alpha_; }
    size_t dense_bytes() const noexcept { return dense_bytes_; }
    size_t expert_bytes() const noexcept { return expert_bytes_; }
    size_t pair_count() const noexcept { return pairs_.size(); }

    /// Apply dense projection delta to `y[0..out_dim)` for input `x[0..in_dim)`.
    /// No-op if `target_tensor` has no LoRA entry in this adapter.
    void apply_dense(const std::string& target_tensor,
                     const float* x, uint32_t in_dim,
                     float* y, uint32_t out_dim,
                     std::vector<float>& scratch) const;

    /// Apply routed-expert projection delta for `expert_id` to `y[0..out_dim)`.
    void apply_expert(const std::string& target_tensor,
                      uint32_t expert_id,
                      const float* x, uint32_t in_dim,
                      float* y, uint32_t out_dim,
                      std::vector<float>& scratch) const;

private:
    std::string path_;
    std::string arch_;
    float scale_ = 1.0f;
    float default_alpha_ = 0.0f;
    size_t dense_bytes_ = 0;
    size_t expert_bytes_ = 0;
    std::unordered_map<std::string, LoraMatrixPair> pairs_;
};

/// Ordered stack of 0..N LoRA adapters applied additively without mutating base weights.
class LoraStack {
public:
    bool add_gguf(const std::string& path, float scale, std::string& err);
    void add_adapter(LoraAdapter adapter);

    bool empty() const noexcept { return adapters_.empty(); }
    size_t size() const noexcept { return adapters_.size(); }
    size_t total_dense_bytes() const noexcept;
    size_t total_expert_bytes() const noexcept;

    void apply_dense(const std::string& target_tensor,
                     const float* x, uint32_t in_dim,
                     float* y, uint32_t out_dim,
                     std::vector<float>& scratch) const;

    void apply_expert(const std::string& target_tensor,
                      uint32_t expert_id,
                      const float* x, uint32_t in_dim,
                      float* y, uint32_t out_dim,
                      std::vector<float>& scratch) const;

private:
    std::vector<LoraAdapter> adapters_;
};

/// Parse a CLI `--lora <path>[:scale]` specification (Windows drive letters like `C:\...` preserved).
bool parse_lora_spec(const std::string& spec, std::string& out_path, float& out_scale, std::string& err);

}  // namespace strata::custom_moe
