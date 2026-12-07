// src/ling32/ling32_gguf.hpp - Direct GGUF loader (bailingmoe3 / bailingmoe3_loop) for Ling32File.
// Zero ggml dependency: uses strata::GgufModel, strata::quant::dequant_row and strata::ling32::encode_sk_row + fwht128_f32.
#pragma once

#include "strata/artifact/gguf_reader.hpp"
#include "strata/artifact/strata_reader.hpp"
#include "strata/ling32/ling32_manifest.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace strata::ling32 {

struct GgufTrunkMap {
    enum class Kind : uint8_t {
        PlainSk,      // 2D matrix -> S8_K (or S_K)
        PlainF32,     // 1D/2D/3D tensor -> F32 (dequantized if quantized in GGUF)
        LogSsmA,      // blk.N.ssm_a (exp(A_log)) -> log(x) F32
        KvBCombined,  // blk.N.attn_k_b [nope, kv_lora, H] (transposed per head) + blk.N.attn_v_b [kv_lora, vhead, H] -> BF16 [H*(nope+vhead), kv_lora]
    };
    Kind kind = Kind::PlainF32;
    std::string src_a;
    std::string src_b;  // KvBCombined: attn_v_b
    int sk_code = 8;
};

struct GgufSource {
    std::unique_ptr<strata::GgufModel> model;
    std::unordered_map<std::string, GgufTrunkMap> trunk_map;
    std::vector<artifact::StrataExpertEntry> expert_dir;
    uint64_t sec4_bytes = 0;

    bool open(const std::string& path, Manifest& man, std::string& err, bool keep_text);
    bool read_trunk_tensor(const TensorInfo& t, void* dst, std::string& err) const;
    bool read_expert_slab(const Cfg& c, int il, int eid, void* dst, std::string& err) const;
    bool transcode_all_experts(const Cfg& c, void* dst, size_t dst_bytes, std::string& err) const;
};

}  // namespace strata::ling32
