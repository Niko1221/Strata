// include/strata/core/geometries/qwen4_35b_a3b.hpp - Qwen4-35B-A3B (qwen4exp), the shape this build runs.
//
// The model is the 35B-A3B class of the qwen4exp family: q4_lite's trunk field for field, plus the one MTP block
// the published file carries inside itself (block_count 41 = 40 trunk + 1 nextn; nextn_predict_layers 1).  The
// trunk numbers are the config's, read from the file and checked against this header by `geometry_unsupported`:
// hidden 2048, 40 layers, 16:2 heads, 32 GDN value heads, 256 experts top-8, ff 512, hyper-connection low rank 256.
//
// Everything else is the family's and is held by geometry_checks.hpp: ssm 128 x 16 key heads, conv 4, head width
// 256 with 64 rotated, QSA every 4th layer with a 4-cell pooling block and a 2048-cell budget, hc 4, indexer
// 4 x 128.  The PLE / engram table (20B parameters, layer 2) is a tensor the loader reads, not a geometry field.
#pragma once

namespace strata::core {

inline constexpr const char* kGeometryName = "qwen4_35b_a3b";
inline constexpr ModelGeometry kCompiledGeometry = [] {
    ModelGeometry g;
    g.n_embd = 2048;
    g.n_layers = 40;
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
    g.n_mtp_layers = 1;   // blk.40: the in-file MTP head; the file's block_count counts it
    return g;
}();

}  // namespace strata::core
