#pragma once

// Qwen4-35B-A3B (`qwen4_moe` / `q4_lite` / `qwen4exp`) family descriptor.
// Constants grounded in engine/include/strata/q4lite/q4_manifest.hpp.

#include "strata/models/types.hpp"

namespace strata::models::qwen4 {

inline constexpr std::string_view kPackDir = "q4_lite";
inline constexpr std::string_view kCompatArchKey = "qwen4exp";
inline constexpr std::string_view kGgufContainerFormat = "gguf-pack";

inline constexpr int kNumAttentionHeads = 16;
inline constexpr int kNumKvHeads = 2;
inline constexpr int kHeadDim = 256;
inline constexpr int kRopeDim = 64;
inline constexpr int kGdnKeyHeads = 16;
inline constexpr int kGdnValHeads = 32;
inline constexpr int kGdnHeadDim = 128;
inline constexpr int kConvKernel = 4;
inline constexpr int kIndexerHeads = 4;
inline constexpr int kIndexerKvHeads = 1;
inline constexpr int kIndexerDim = 128;
inline constexpr int kIndexerBudget = 2048;
inline constexpr int kPleDim = 2048;
inline constexpr int kPleNgram = 3;
inline constexpr int kHyperConnections = 4;
inline constexpr int kHyperConnectionRank = 256;

inline constexpr ModelFamilyDescriptor kDescriptor{
    FamilyId::qwen4_moe,
    "qwen4_moe",
    "Qwen4-35B-A3B",
    RecurrenceKind::gdn,
    AttentionKind::qsa_indexer,
    MoEGeometry{
        /*num_layers=*/40,
        /*moe_layers=*/40,
        /*num_experts=*/256,
        /*top_k=*/8,
        /*hidden_dim=*/2048,
        /*intermediate_dim=*/512,
        /*shared_intermediate_dim=*/512,
        /*has_shared_expert=*/true,
        /*latent_dim=*/0,
    },
    TensorMapContract{
        /*layer_prefix=*/"model.language_model.layers.",
        /*dense_qkv_role=*/"linear_attn.in_proj_qkv.weight",
        /*moe_gate_role=*/"mlp.gate.weight",
        /*moe_expert_role=*/"mlp.experts",
        /*tokenizer_kind=*/"hf-json",
        /*container_format=*/"strata-v1.1",
    },
    /*has_ple_or_engram=*/true,
    /*has_wide_residual=*/true,
    /*num_residual_streams=*/kHyperConnections,
    /*virtual_visits=*/40,
    /*vocab_size=*/248320,
    /*default_max_context=*/32768,
    /*default_drafter=*/"mtp",
    /*supports_nvfp4=*/true,
    /*alt_container_format=*/kGgufContainerFormat,
};

} // namespace strata::models::qwen4
