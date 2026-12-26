// Shared GGUF v3 contract for Hy4.1-Flash DFly drafters (Schema v1 / DFly2.0 and Schema v2 / DFly2.1).
// Matches tools/hy4_flash/convert_dfly21.py and Hy4.1-flash-DFly2.1-Q8_0.gguf verbatim.
#pragma once

#include <cstdint>

namespace strata::hy4_flash::dfly_schema {

inline constexpr const char* kArch = "hy_v4_next_dfly";
inline constexpr const char* kPrefix = "hy_v4_next_dfly.";

// Schema versions
inline constexpr uint32_t kSchemaV1_Dfly20 = 1;  // block_size=6 (kMaxK=5), slot0, hidden_correction, 92 tensors
inline constexpr uint32_t kSchemaV2_Dfly21 = 2;  // block_size=8 (kMaxK=7), fuse012, rank-128 logit_correction, 96 tensors

// DFly2.1 canonical Hy4.1-Flash defaults
inline constexpr int kDfly21BlockSize = 8;
inline constexpr int kDfly21MaxDrafts = 7;
inline constexpr int kDfly21MaskTokenId = 120009;
inline constexpr int kDfly21LogitCorrectionRank = 128;
inline constexpr int kDfly21LogitCorrectionInter = 3072;
inline constexpr int kDfly21LogitCorrectionSlots = 7;
inline constexpr int kDfly21Layers = 5;
inline constexpr int kDfly21TotalTensors = 96;

// Metadata keys under `hy_v4_next_dfly.*`
inline constexpr const char* kKnownArchKeys[] = {
    "schema_version",
    "dfly_version",
    "block_size",
    "max_draft_tokens",
    "attention.causal",
    "block_count",
    "context_length",
    "embedding_length",
    "feed_forward_length",
    "attention.head_count",
    "attention.head_count_kv",
    "attention.q_lora_rank",
    "attention.kv_lora_rank",
    "attention.key_length",
    "attention.value_length",
    "attention.key_length_mla",
    "attention.value_length_mla",
    "rope.dimension_count",
    "rope.freq_base",
    "attention.layer_norm_rms_epsilon",
    "target_kv_layers",
    "target_index_layers",
    "target_index_top_k",
    "mtp_fusion",
    "hidden_correction_length",
    "has_hidden_correction",
    "has_logit_correction",
    "logit_correction_length",
    "logit_correction_rank",
    "logit_correction_num_slots",
    "has_confidence_head",
    "confidence_head_with_lc",
    "sample_from_anchor",
    "rope_layout",
    "source_mrope_sections",
};

// DFly2.1 Schema v2 global tensor names (16 tensors; layers blk.0..4 have 16 tensors each -> 96 total)
inline constexpr const char* kV2OutputNorm = "output_norm.weight";
inline constexpr const char* kV2FusionEnorm = "dfly_fusion_enorm.weight";
inline constexpr const char* kV2FusionHnorm = "dfly_fusion_hnorm.weight";
inline constexpr const char* kV2FusionEh = "dfly_fusion_eh.weight";
inline constexpr const char* kV2FusionGate = "dfly_fusion_gate.weight";
inline constexpr const char* kV2FusionGate1 = "dfly_fusion_gate1.weight";
inline constexpr const char* kV2FusionGate2 = "dfly_fusion_gate2.weight";
inline constexpr const char* kV2LcHnorm = "dfly_logit_correction_hnorm.weight";
inline constexpr const char* kV2LcEnorm = "dfly_logit_correction_enorm.weight";
inline constexpr const char* kV2LcGate = "dfly_logit_correction_gate.weight";
inline constexpr const char* kV2LcUp = "dfly_logit_correction_up.weight";
inline constexpr const char* kV2LcDown = "dfly_logit_correction_down.weight";
inline constexpr const char* kV2LcOut = "dfly_logit_correction_out.weight";
inline constexpr const char* kV2LcSlotScale = "dfly_logit_correction_slot_scale.weight";
inline constexpr const char* kV2ConfWeight = "dfly_confidence.weight";
inline constexpr const char* kV2ConfBias = "dfly_confidence.bias";

}  // namespace strata::hy4_flash::dfly_schema
