#pragma once

// Tencent Hy4-Flash (`hy_v4_flash`) family descriptor.
// Constants grounded in engine/src/hy4flash/run/hy4_manifest.h and
// engine/include/strata/hy4flash_gguf/geometry.hpp.

#include "strata/models/types.hpp"

namespace strata::models::hy4 {

inline constexpr int kHyperConnections = 4;
inline constexpr int kQLoraRank = 1024;
inline constexpr int kKvLoraRank = 512;
inline constexpr int kQkNopeDim = 192;
inline constexpr int kQkRopeDim = 64;
inline constexpr int kVHeadDim = 256;
inline constexpr int kSlidingWindow = 512;
inline constexpr int kHeadsSparse = 32;
inline constexpr int kHeadsSwa = 64;
inline constexpr int kIndexerHeads = 16;
inline constexpr int kIndexerDim = 128;
inline constexpr int kIndexerTopK = 2048;
inline constexpr int kEngramModules = 4;
inline constexpr int kEngramNgramSize = 3;

inline constexpr ModelFamilyDescriptor kDescriptor{
    FamilyId::hy4_flash,
    "hy_v4_flash",
    "Tencent Hy4-Flash",
    RecurrenceKind::none,
    AttentionKind::hybrid_mla_sliding,
    MoEGeometry{
        /*num_layers=*/42,
        /*moe_layers=*/41,
        /*num_experts=*/512,
        /*top_k=*/16,
        /*hidden_dim=*/3072,
        // Artifact-specified per GGUF/manifest (`expert_feed_forward_length`).
        /*intermediate_dim=*/0,
        /*shared_intermediate_dim=*/0,
        /*has_shared_expert=*/true,
        /*latent_dim=*/0,
    },
    TensorMapContract{
        /*layer_prefix=*/"model.layers.",
        /*dense_qkv_role=*/"self_attn.q_a_proj.weight",
        /*moe_gate_role=*/"mlp.gate.weight",
        /*moe_expert_role=*/"mlp.experts",
        /*tokenizer_kind=*/"hf-json",
        /*container_format=*/"strata-v1.1",
    },
    /*has_ple_or_engram=*/true,
    /*has_wide_residual=*/true,
    /*num_residual_streams=*/kHyperConnections,
    /*virtual_visits=*/42,
    /*vocab_size=*/120832,
    /*default_max_context=*/32768,
    /*default_drafter=*/"dfly2",
};

} // namespace strata::models::hy4
