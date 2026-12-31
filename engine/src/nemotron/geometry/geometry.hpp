// geometry: the geometry of a Nemotron 3.5 Lightning (nemotron_h_moe) GGUF,
// src/nemotron/nemotron_geometry.hpp - the geometry of a Nemotron 3.5 Lightning (nemotron_h_moe) GGUF,
// read from its metadata: Mamba-2 hybrid layers + MoE + the nextn (MTP) block.  The model's hparams do not fit
// the Qwen4 ModelGeometry (Gated-DeltaNet + QSA), so this family carries its own struct (as hy4flash_gguf does).
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "strata/artifact/gguf_reader.hpp"

namespace strata::nemotron {

struct Geometry {
    uint64_t n_layers = 0;      // block_count: trunk layers + nextn
    uint64_t n_trunk = 0;       // block_count - nextn_predict_layers
    uint64_t n_embd = 0;
    uint64_t n_vocab = 0;
    uint64_t context_length = 0;
    uint64_t nextn = 0;         // nextn_predict_layers (not part of the first port)
    // attention (the 7 dense-attention layers of the hybrid)
    uint64_t n_head = 0;
    uint64_t key_len = 0;
    uint64_t value_len = 0;
    uint64_t rope_dim = 0;
    double rope_freq_base = 0.0;
    double eps = 0.0;           // rms / layer-norm epsilon
    // Mamba-2 (nemotron_h_moe.ssm.*)
    uint64_t ssm_state = 0;     // state_size (d_state)
    uint64_t ssm_group = 0;     // group_count (n_groups)
    uint64_t ssm_dt_rank = 0;   // time_step_rank
    uint64_t ssm_inner = 0;     // inner_size (d_inner)
    uint64_t ssm_conv = 0;      // conv_kernel
    // MoE
    uint64_t n_expert = 0;
    uint64_t n_expert_used = 0;
    uint64_t n_expert_shared = 0;
    uint64_t expert_ff = 0;
    uint64_t shared_ff = 0;
    uint64_t expert_group = 0;
    uint64_t expert_weights_norm = 0;
    double expert_weights_scale = 0.0;
    // per-layer maps (block_count entries)
    std::vector<uint8_t> is_attn;     // head_count_kv[l] > 0
    std::vector<uint8_t> is_moe;      // feed_forward_length[l] > 0
    std::vector<uint32_t> kv_heads;   // head_count_kv[l]
    std::vector<uint32_t> ff;         // feed_forward_length[l]
    uint64_t n_attn_layers = 0;
    uint64_t n_mamba_layers = 0;
    uint64_t n_moe_layers = 0;
};

/// Reads the geometry from an already-opened model file.  Returns "" on success, else the reason.
/// The metadata guard (check_architecture_nemotron_h_moe) is expected to have accepted the file first.
std::string read_geometry(const GgufFile& g, Geometry& out);

/// One-paragraph human summary (the --family-info output).
std::string summary(const Geometry& g);

}  // namespace strata::nemotron
