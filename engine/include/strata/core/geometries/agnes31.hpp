// include/strata/core/geometries/agnes31.hpp - Agnes 3.1 Flash: Qwen4-35B-A3B's shape (q4_lite.hpp) with 48 trunk layers instead of 40
// The file is an ordinary qwen4exp GGUF.  Layers 20-23 and 24-27 repeat layers 16-19; the engine runs all 48 as they are listed.
#pragma once

namespace strata::core {

inline constexpr const char* kGeometryName = "agnes31";
inline constexpr ModelGeometry kCompiledGeometry = [] {
    ModelGeometry g;
    g.n_embd = 2048;
    g.n_layers = 48;
    g.n_head = 16;
    g.n_head_kv = 2;
    g.ssm_v_heads = 32;
    g.ssm_conv_channels = 2 * g.ssm_state_size * g.ssm_k_heads + g.ssm_state_size * g.ssm_v_heads;
    g.ssm_value_dim = g.ssm_state_size * g.ssm_v_heads;
    g.hc_lr = 256;
    g.n_expert = 256;
    g.n_expert_used = 8;
    g.n_ff = 512;
    g.n_ff_shexp = 512;
    g.n_mtp_layers = 1;   // blk.48 in the published file, not loaded with the trunk
    return g;
}();

}  // namespace strata::core
