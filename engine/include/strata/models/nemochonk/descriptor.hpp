#pragma once

// NemoChonk-Nano-95B-A7B (`nemochonk_nano_v31`) family descriptor.
// Constants grounded in engine/include/strata/nemochonk/nemochonk_abi.hpp.

#include "strata/models/types.hpp"

namespace strata::models::nemochonk {

inline constexpr int kLogicalSublayers = 72;
inline constexpr int kGdpLayers = 32;
inline constexpr int kDsaLayers = 8;
inline constexpr int kDenseLayers = 4;
inline constexpr int kMoeLayers = 28;
inline constexpr int kGdpHeads = 24;
inline constexpr int kGdpDk = 128;
inline constexpr int kGdpDv = 64;
inline constexpr int kGdpHouseholderP = 3;
inline constexpr int kDsaQHeads = 16;
inline constexpr int kDsaKvHeads = 1;
inline constexpr int kDsaHeadDim = 256;
inline constexpr int kDsaKvLatentDim = 512;
inline constexpr int kDsaIdxHeads = 4;
inline constexpr int kDsaIdxDim = 128;
inline constexpr int kDsaTopK = 2048;
inline constexpr int kDenseHiddenDim = 12288;
inline constexpr int kTekkenSpecialTokens = 1000;
inline constexpr int kWideStreams = 3;

inline constexpr ModelFamilyDescriptor kDescriptor{
    FamilyId::nemochonk_nano,
    "nemochonk_nano_v31",
    "NemoChonk-Nano-95B-A7B",
    RecurrenceKind::gdp_p3,
    AttentionKind::nope_dsa_mqa,
    MoEGeometry{
        /*num_layers=*/44,
        /*moe_layers=*/kMoeLayers,
        /*num_experts=*/512,
        /*top_k=*/10,
        /*hidden_dim=*/3072,
        /*intermediate_dim=*/4096,
        /*shared_intermediate_dim=*/4096,
        /*has_shared_expert=*/true,
        /*latent_dim=*/768,
    },
    TensorMapContract{
        /*layer_prefix=*/"layers.",
        /*dense_qkv_role=*/"attention.w_gdp_in.weight",
        /*moe_gate_role=*/"moe.gate",
        /*moe_expert_role=*/"moe.experts",
        /*tokenizer_kind=*/"tekken",
        /*container_format=*/"strata-v1.2",
    },
    /*has_ple_or_engram=*/false,
    /*has_wide_residual=*/true,
    /*num_residual_streams=*/kWideStreams,
    /*virtual_visits=*/kLogicalSublayers,
    /*vocab_size=*/262144,
    /*default_max_context=*/1048576,
    /*default_drafter=*/"dmtp5",
};

} // namespace strata::models::nemochonk
