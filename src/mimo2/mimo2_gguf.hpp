// src/mimo2/mimo2_gguf.hpp - the MiMo-V2.6-Flash weights' reader: W1 of MIMO-PORT-PLAN.md.  A mimo2 GGUF (llama.cpp's
// conversion; the 4-shard source or the single IQ2_Mix build) is mapped and indexed by Strata's GGUF reader
// (strata/artifact/gguf_reader.hpp: GgufModel), every tensor is classified into the ds4_gguf lanes
// (src/dsv41/ds4_gguf.cuh's kFmtBF16 / kFmtQ8_0 / kFmtMXFP4 / kFmtGG), and the device/CPU placement is planned with
// the type_on_device semantics - the contract the W2 attention graph and the W3 expert path consume.  No CUDA here:
// W1 is the loading side, and the plan's lanes say where each tensor's bytes go (the CPU lane's MXFP4 rows reach
// their consumers through mxfp4_rows_to_bf16, the conversion dequant.hpp lacked).
//
// What is MiMo's own here, against the ds4 files (read-only references):
//   * 256 routed experts per layer live in THREE gguf tensors (ffn_gate/up/down_exps), not ds4's one packed blob.
//     The roles' ggml types keep ds4's ExpertLayout K[r] semantics (gate/up one type, down another is exactly
//     ds4_iq's tg/td pair): our MXFP4 source is all-MXFP4 per layer, the IQ2_Mix build's IQ2_XXS gate/up +
//     IQ2_XS down is the mixed case ds4_iq already takes.
//   * the attention is a fused qkv with uneven head widths (d_k 192, d_v 128: qkv row = 64*192 + kv*192 + kv*128,
//     13568 on a full-attention layer, 14848 on a SWA one) - W1 records the shapes; the W2 graph splits the rows.
//   * partial RoPE (rope.dimension_count 64 of head_dim 192), SWA-128 with sink bias on the window layers (the full
//     ones carry none here), value_scale 0.707 - geometry fields below, W2's business.
//   * the trunk (blk.0-47) is followed by 3 MTP blocks (blk.48-50, dense FFN, full-width attention with sinks):
//     they are planned like any layer and skipped by the W2 graph (glm_mtp's treatment).
#pragma once

#include "strata/artifact/gguf_reader.hpp"

#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace strata::mimo2 {

// ---------------------------------------------------------------- the ds4_gguf lanes
// ds4_gguf.cuh's constants (same numbers, same meaning).  kFmtF32 is W1's own for the tensors that are not GEMV
// weights (the norms, the router, the sinks, the biases): they ride along as kernel arguments, not through a
// matmul lane, and always sit with the device side of the plan.
enum Fmt : int {
    kFmtF32 = 0,
    kFmtBF16 = 1,    // ds4_gguf.cuh kFmtBF16 (ggml type 30): raw = BF16 [n][k]
    kFmtMXFP4 = 2,   // ds4_gguf.cuh kFmtMXFP4 (ggml type 39): 32 values a 17-byte block
    kFmtQ8_0 = 3,    // ds4_gguf.cuh kFmtQ8_0 (ggml type 8): 32 values a 34-byte block
    kFmtGG = 4,      // ds4_gguf.cuh kFmtGG: ggml's low-bit block types through ds4_iq.cuh (IQ2_XXS .. Q6_K)
    kFmtUnknown = -1,
};

Fmt fmt_of_type(uint32_t type);
/// ds4_gguf.cuh's type_on_device, the CUDA build's set (ds4_iq.cu's supported(): the i-quants and K-quants its
/// kernels instantiate, Q6_K a device GEMV among them - the mimo2_layout_plan.py draft sent Q6_K to the CPU lane,
/// which is stricter than the engine's truth; the planner follows ds4_iq.cu).  False: the CPU lane reads it.
bool type_on_device(uint32_t type);
/// Values a block holds (32: MXFP4 / Q8_0 / IQ4_NL, 256: the low-bit types, 1: F32/BF16/F16, 0: unknown).
int type_block_values(uint32_t type);
/// Bytes of a row of k values (0: a type no lane takes, or k not whole blocks).  ds4_gguf.cuh's type_row_bytes
/// widened with Q8_0 and the element types.
size_t type_row_bytes(uint32_t type, int64_t k);
/// The type's name (ggml's), "?" when unknown.
const char* type_name(uint32_t type);

// ---------------------------------------------------------------- MXFP4 -> BF16 (the load-side conversion)
/// fp32 to BF16 bits, round to nearest even (ds4_gg_cpu.cpp's gg_row_to_bf16's step).
uint16_t bf16_rn(float v);
/// Rows of k values (k % 32 == 0, row_bytes apart) of ggml block_mxfp4 as BF16 bits, dst rows k apart.  Exact: a
/// kvalues value (an integer of at most 12) times a power of two is a BF16 number, so the rounding below never
/// moves a bit - mimo2_load_test proves it on real blocks (bit equality against dequantize_mxfp4).
void mxfp4_rows_to_bf16(const uint8_t* raw, size_t row_bytes, int rows, int k, uint16_t* dst);

// ---------------------------------------------------------------- the model's geometry (the mimo2.* keys)
struct Geometry {
    int64_t n_layer_all = 0;    // 51, as the file says it (block_count)
    int64_t n_layer = 0;        // 48, the trunk
    int64_t n_nextn = 0;        // 3 (blk.48-50, the MTP draft layers)
    int64_t n_embd = 0;         // 4096
    int64_t n_vocab = 0;        // 152576 (tokenizer.ggml.tokens' count)
    int64_t n_head = 0;         // 64
    int64_t head_dim_k = 0;     // 192 (attention.key_length)
    int64_t head_dim_v = 0;     // 128 (attention.value_length)
    int64_t n_expert = 0;       // 256
    int64_t n_expert_used = 0;  // 8
    int64_t n_ff_exp = 0;       // 2048
    int64_t n_ff = 0;           // 16384, the dense layers' (blk.0, the MTP blocks)
    int64_t n_swa = 0;          // 128
    int64_t rope_dims = 0;      // 64 of 192 (partial_rotary_factor 0.334)
    double value_scale = 1.0;   // 0.707
    double rms_eps = 0.0;       // 1e-6
    double rope_freq_base = 1e4;      // mimo2.rope.freq_base (1e7 on the source: the full-attention layers)
    double rope_freq_base_swa = -1.0; // mimo2.rope.freq_base_swa (1e4 there); < 0: the full layers' base
    std::vector<int32_t> kv_heads;     // per layer (4: full attention, 8: SWA)
    std::vector<int32_t> swa_pattern;  // per layer (1: SWA, 0: full)
    /// The fused qkv row width of layer l: 64*192 + kv*(192 + 128).
    int64_t qkv_width(int64_t l) const {
        return n_head * head_dim_k + kv_heads.at((size_t) l) * (head_dim_k + head_dim_v);
    }
};

/// Fills g from the metadata shard; "" or the first problem (a missing key names itself).
std::string read_geometry(const GgufFile& meta, Geometry& g);

// ---------------------------------------------------------------- the tensors' roles
enum class Role {
    Embd, Output, OutputNorm,
    AttnQkv, AttnOut, AttnNorm, AttnSinks,
    FfnNorm, FfnGate, FfnUp, FfnDown,           // the dense layers' (blk.0, the MTP blocks)
    Router, ExpProbs, ExpGate, ExpUp, ExpDown,  // the MoE layers'
    Nextn,                                      // nextn.* and layer_output_norm (the MTP glue)
    Other,
};
Role role_of(const std::string& name);

// ---------------------------------------------------------------- the placement plan
enum class Lane { Device, Cpu, Convert };  // Convert: the CPU lane reaches it only through the BF16 conversion
struct PlanEntry {
    std::string name;
    uint32_t type = 0;
    int shard = 0;       // which file holds it (0 = the metadata shard)
    uint64_t bytes = 0;  // the payload's bytes (the ggml blocks)
    Fmt fmt = kFmtUnknown;
    Lane lane = Lane::Cpu;
    Role role = Role::Other;
    int layer = -1;      // blk.N, or -1
    bool device_eligible = false;
};
struct Plan {
    std::vector<PlanEntry> rows;
    uint64_t budget = 0, device_bytes = 0, cpu_bytes = 0;
    std::string error;   // "" when every tensor got a lane
};

/// Places every tensor of the model: device-eligible first by the engine's priorities (the embeddings, the
/// attention, the norms and the router; then the experts, trunk layers 0-9 and 30-47 first per MIMO-PORT-PLAN W1's
/// -ot order, then 10-29, the MTP blocks last), the rest on the CPU lane.  An MXFP4 tensor that misses the budget
/// takes Lane::Convert (the host consumer reads its rows through mxfp4_rows_to_bf16; the W3 path's memo).
/// vram_budget: the bytes both cards give the weights.
Plan plan_layout(const GgufModel& model, const Geometry& g, uint64_t vram_budget);

}  // namespace strata::mimo2
