#pragma once

// Portable core types for the strata::models family descriptor registry.
// Strictly CPU-only and constexpr-compatible: zero GPU headers or runtime env reads.

#include <cstdint>
#include <string_view>

namespace strata::models {

enum class FamilyId : std::uint8_t {
    unknown = 0,
    qwen4_moe = 1,
    nemochonk_nano = 2,
    ling32_air = 3,
    hy4_flash = 4,
    inkling2_loop = 5,
};

enum class RecurrenceKind : std::uint8_t {
    none = 0,
    gdn = 1,
    gdp_p3 = 2,
    kda = 3,
    short_conv_4tap = 4,
};

enum class AttentionKind : std::uint8_t {
    qsa_indexer = 0,
    nope_dsa_mqa = 1,
    absorbed_mla = 2,
    hybrid_mla_sliding = 3,
    swa_rel_global = 4,
};

struct MoEGeometry {
    int num_layers = 0;
    int moe_layers = 0;
    int num_experts = 0;
    int top_k = 0;
    int hidden_dim = 0;
    int intermediate_dim = 0;        // 0 means artifact-specified at load time
    int shared_intermediate_dim = 0;
    bool has_shared_expert = false;
    int latent_dim = 0;              // >0 for Latent/Shortcut MoE

    constexpr bool valid() const noexcept {
        return num_layers > 0 && moe_layers >= 0 && moe_layers <= num_layers &&
               num_experts > 0 && top_k > 0 && top_k <= num_experts &&
               hidden_dim > 0 && intermediate_dim >= 0 &&
               shared_intermediate_dim >= 0 && latent_dim >= 0 &&
               (!has_shared_expert || shared_intermediate_dim >= 0);
    }
};

struct TensorMapContract {
    std::string_view layer_prefix{};
    std::string_view dense_qkv_role{};
    std::string_view moe_gate_role{};
    std::string_view moe_expert_role{};
    std::string_view tokenizer_kind{};
    std::string_view container_format{};

    constexpr bool valid() const noexcept {
        return !layer_prefix.empty() && !dense_qkv_role.empty() &&
               !moe_gate_role.empty() && !moe_expert_role.empty() &&
               !tokenizer_kind.empty() && !container_format.empty();
    }
};

struct ModelFamilyDescriptor {
    FamilyId id = FamilyId::unknown;
    std::string_view arch_key{};
    std::string_view display_name{};
    RecurrenceKind recurrence = RecurrenceKind::none;
    AttentionKind attention = AttentionKind::qsa_indexer;
    MoEGeometry moe{};
    TensorMapContract tensors{};
    bool has_ple_or_engram = false;
    bool has_wide_residual = false;
    int num_residual_streams = 1;
    int virtual_visits = 0;
    int vocab_size = 0;
    int default_max_context = 0;
    std::string_view default_drafter{};
    bool supports_nvfp4 = false;
    std::string_view alt_container_format{};

    constexpr bool valid() const noexcept {
        return id != FamilyId::unknown && !arch_key.empty() && !display_name.empty() &&
               moe.valid() && tensors.valid() && num_residual_streams >= 1 &&
               virtual_visits >= moe.num_layers && vocab_size > 0 &&
               default_max_context > 0 && !default_drafter.empty();
    }
};

constexpr std::string_view family_id_name(FamilyId id) noexcept {
    switch (id) {
    case FamilyId::qwen4_moe: return "qwen4_moe";
    case FamilyId::nemochonk_nano: return "nemochonk_nano";
    case FamilyId::ling32_air: return "ling32_air";
    case FamilyId::hy4_flash: return "hy4_flash";
    case FamilyId::inkling2_loop: return "inkling2_loop";
    case FamilyId::unknown: break;
    }
    return "unknown";
}

constexpr std::string_view recurrence_name(RecurrenceKind r) noexcept {
    switch (r) {
    case RecurrenceKind::none: return "none";
    case RecurrenceKind::gdn: return "gdn";
    case RecurrenceKind::gdp_p3: return "gdp_p3";
    case RecurrenceKind::kda: return "kda";
    case RecurrenceKind::short_conv_4tap: return "short_conv_4tap";
    }
    return "unknown";
}

constexpr std::string_view attention_name(AttentionKind a) noexcept {
    switch (a) {
    case AttentionKind::qsa_indexer: return "qsa_indexer";
    case AttentionKind::nope_dsa_mqa: return "nope_dsa_mqa";
    case AttentionKind::absorbed_mla: return "absorbed_mla";
    case AttentionKind::hybrid_mla_sliding: return "hybrid_mla_sliding";
    case AttentionKind::swa_rel_global: return "swa_rel_global";
    }
    return "unknown";
}

} // namespace strata::models
