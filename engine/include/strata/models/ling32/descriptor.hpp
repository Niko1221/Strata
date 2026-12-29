#pragma once

// Ling-3.2-Air (`bailing_moe_v3`) family descriptor.
// Constants grounded in engine/include/strata/ling32/ling32_manifest.hpp.

#include "strata/models/types.hpp"

namespace strata::models::ling32 {

inline constexpr int kFirstKDense = 2;
inline constexpr int kLayerGroupSize = 6;
inline constexpr int kDenseIntermediateDim = 6144;
inline constexpr int kNumAttentionHeads = 32;
inline constexpr int kHeadDim = 128;
inline constexpr int kKvLoraRank = 512;
inline constexpr int kQkNopeDim = 128;
inline constexpr int kQkRopeDim = 64;
inline constexpr int kVHeadDim = 128;
inline constexpr int kNumExpertGroups = 8;
inline constexpr int kTopKGroups = 4;
inline constexpr int kConvKernel = 4;

inline constexpr ModelFamilyDescriptor kDescriptor{
    FamilyId::ling32_air,
    "bailing_moe_v3",
    "Ling-3.2-Air",
    RecurrenceKind::kda,
    AttentionKind::absorbed_mla,
    MoEGeometry{
        /*num_layers=*/42,
        /*moe_layers=*/40,
        /*num_experts=*/512,
        /*top_k=*/8,
        /*hidden_dim=*/2560,
        /*intermediate_dim=*/768,
        /*shared_intermediate_dim=*/768,
        /*has_shared_expert=*/true,
        /*latent_dim=*/0,
    },
    TensorMapContract{
        /*layer_prefix=*/"model.layers.",
        /*dense_qkv_role=*/"attention.kv_b_proj.weight",
        /*moe_gate_role=*/"mlp.gate.weight",
        /*moe_expert_role=*/"mlp.experts",
        /*tokenizer_kind=*/"hf-json",
        /*container_format=*/"strata-v1.1",
    },
    /*has_ple_or_engram=*/false,
    /*has_wide_residual=*/false,
    /*num_residual_streams=*/1,
    /*virtual_visits=*/42,
    /*vocab_size=*/157184,
    /*default_max_context=*/32768,
    /*default_drafter=*/"lookahead",
};

} // namespace strata::models::ling32
