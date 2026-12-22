#pragma once

// Thinking Machines Inkling 2 Mini (`inkling2_loop`) family descriptor.
// Constants grounded in engine/include/strata/inkling2/inkling2_loop.hpp and
// engine/src/inkling2/ink_gguf_loader.h.

#include "strata/models/types.hpp"

namespace strata::models::inkling2 {

inline constexpr int kPhysicalLayers = 24;
inline constexpr int kVirtualVisits = 48;
inline constexpr int kCoreStart = 6;
inline constexpr int kCoreEnd = 18;
inline constexpr int kNumPasses = 3;
inline constexpr int kGateRank = 64;
inline constexpr int kNumAttentionHeads = 24;
inline constexpr int kNumKvHeads = 8;
inline constexpr int kHeadDim = 128;
inline constexpr int kSwaWindow = 1024;
inline constexpr int kShortConvKernel = 4;
inline constexpr float kSituBeta = 4.0f;
inline constexpr float kSituLb = 25.0f;
inline constexpr float kLogitSoftcap = 30.0f;

inline constexpr ModelFamilyDescriptor kDescriptor{
    FamilyId::inkling2_loop,
    "inkling2_loop",
    "Inkling 2 Mini",
    RecurrenceKind::short_conv_4tap,
    AttentionKind::swa_rel_global,
    MoEGeometry{
        /*num_layers=*/kPhysicalLayers,
        /*moe_layers=*/kPhysicalLayers,
        /*num_experts=*/128,
        /*top_k=*/8,
        /*hidden_dim=*/2304,
        /*intermediate_dim=*/1152,
        /*shared_intermediate_dim=*/0,
        /*has_shared_expert=*/false,
        /*latent_dim=*/0,
    },
    TensorMapContract{
        /*layer_prefix=*/"blk.",
        /*dense_qkv_role=*/"attn_q.weight",
        /*moe_gate_role=*/"ffn_gate_inp.weight",
        /*moe_expert_role=*/"ffn_gate_up_exps.weight",
        /*tokenizer_kind=*/"gguf",
        /*container_format=*/"gguf-or-strata-v1.1",
    },
    /*has_ple_or_engram=*/false,
    /*has_wide_residual=*/false,
    /*num_residual_streams=*/1,
    /*virtual_visits=*/kVirtualVisits,
    /*vocab_size=*/200058,
    /*default_max_context=*/32768,
    /*default_drafter=*/"dspark",
    /*supports_nvfp4=*/true,
    /*alt_container_format=*/{},
};

} // namespace strata::models::inkling2
