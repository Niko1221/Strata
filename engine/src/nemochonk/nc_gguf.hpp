// engine/src/nemochonk/nc_gguf.hpp - Native zero-GGML GGUF v3 reader & dequantizer for Mistral 5 NemoChonk.
#pragma once

#include "nc_config.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <unordered_map>
#include <vector>

namespace strata::nemochonk {

enum class GgmlType : uint32_t {
    F32   = 0,
    F16   = 1,
    Q8_0  = 8,
    Q4_K  = 12,
    Q6_K  = 14,
    BF16  = 30,
    MXFP4 = 39,
};

struct GgufTensorInfo {
    std::string name;
    GgmlType type = GgmlType::F32;
    std::vector<int64_t> dims; // GGML order: ne[0] (innermost), ne[1], ...
    int shard_idx = 0;
    uint64_t file_offset = 0;  // absolute byte offset in shard file
    uint64_t nbytes = 0;

    int64_t num_elements() const noexcept {
        int64_t n = 1;
        for (int64_t d : dims) n *= d;
        return n;
    }
};

class GgufDir {
public:
    std::vector<std::string> shard_paths;
    std::unordered_map<std::string, GgufTensorInfo> tensors;

    // Extracted config & tokenizer metadata
    NcConfig cfg;
    std::vector<std::string> tok_tokens;
    std::vector<int32_t> tok_types;
    int32_t tok_bos_id = 1;
    int32_t tok_eos_id = 2;
    bool has_tok_metadata = false;

    static size_t type_block_size(GgmlType t) noexcept {
        switch (t) {
            case GgmlType::F32:   return 1;
            case GgmlType::F16:   return 1;
            case GgmlType::BF16:  return 1;
            case GgmlType::Q8_0:  return 32;
            case GgmlType::Q4_K:  return 256;
            case GgmlType::Q6_K:  return 256;
            case GgmlType::MXFP4: return 32;
            default: return 0;
        }
    }

    static size_t type_byte_size(GgmlType t) noexcept {
        switch (t) {
            case GgmlType::F32:   return 4;
            case GgmlType::F16:   return 2;
            case GgmlType::BF16:  return 2;
            case GgmlType::Q8_0:  return 34;   // 2B fp16 d + 32B qs
            case GgmlType::Q4_K:  return 144;  // 2B d + 2B dmin + 12B scales + 128B qs
            case GgmlType::Q6_K:  return 210;  // 128B ql + 64B qh + 16B scales + 2B d
            case GgmlType::MXFP4: return 17;   // 1B e8m0 + 16B qs
            default: return 0;
        }
    }

    static inline float fp16_to_f32(uint16_t h) noexcept {
        uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
        uint32_t exp  = (h >> 10) & 0x1Fu;
        uint32_t mant = h & 0x03FFu;
        uint32_t f;
        if (exp == 0) {
            if (mant == 0) {
                f = sign;
            } else {
                exp = 1;
                while ((mant & 0x0400u) == 0) { mant <<= 1; --exp; }
                mant &= 0x03FFu;
                f = sign | ((exp + 127 - 15) << 23) | (mant << 13);
            }
        } else if (exp == 31) {
            f = sign | 0x7F800000u | (mant << 13);
        } else {
            f = sign | ((exp + 127 - 15) << 23) | (mant << 13);
        }
        float out;
        std::memcpy(&out, &f, 4);
        return out;
    }

    static inline float bf16_to_f32(uint16_t h) noexcept {
        uint32_t u = (uint32_t)h << 16;
        float out;
        std::memcpy(&out, &u, 4);
        return out;
    }

    static inline uint16_t f32_to_bf16(float x) noexcept {
        uint32_t u;
        std::memcpy(&u, &x, 4);
        uint32_t lsb = (u >> 16) & 1u;
        u += 0x7FFFu + lsb;
        return (uint16_t)(u >> 16);
    }

    static bool is_gguf_path(const std::string& path) noexcept {
        std::error_code ec;
        if (!std::filesystem::is_regular_file(path, ec)) return false;
        std::ifstream ifs(path, std::ios::binary);
        if (!ifs) return false;
        char magic[4] = {};
        ifs.read(magic, 4);
        return ifs.good() && magic[0] == 'G' && magic[1] == 'G' && magic[2] == 'U' && magic[3] == 'F';
    }

    bool open(const std::string& path, std::string& err) {
        shard_paths.clear();
        tensors.clear();
        tok_tokens.clear();
        tok_types.clear();
        has_tok_metadata = false;

        // Detect split GGUF: *-00001-of-0000N.gguf
        std::string first_path = path;
        auto pos_of = first_path.rfind("-of-");
        if (pos_of != std::string::npos && pos_of >= 6 && first_path[pos_of - 6] == '-') {
            std::string prefix = first_path.substr(0, pos_of - 5);
            std::string suffix = first_path.substr(pos_of);
            int total = std::atoi(first_path.substr(pos_of + 4, 5).c_str());
            if (total > 1 && total <= 64) {
                for (int i = 1; i <= total; ++i) {
                    char buf[16];
                    std::snprintf(buf, sizeof(buf), "%05d", i);
                    std::string sp = prefix + buf + suffix;
                    if (!std::filesystem::exists(sp)) {
                        err = "Missing GGUF shard: " + sp;
                        return false;
                    }
                    shard_paths.push_back(sp);
                }
            }
        }
        if (shard_paths.empty()) shard_paths.push_back(first_path);

        // Initialize NcConfig defaults matching NemoChonk
        cfg = NcConfig{};
        cfg.num_residuals = 3;
        cfg.wide_max_forget = 0.1f;
        cfg.clamp_scale = 16.0f;
        cfg.norm_eps = 1e-5f;
        cfg.dsa_norm_eps = 1e-6f;
        cfg.gdp_num_householder = 3;
        cfg.gdp_conv_kernel = 4;
        cfg.gdp_decay_lower_bound = -20.0f;

        std::string arch;
        std::vector<int32_t> ffn_lens, kv_heads_arr, exp_ffn_lens;

        for (int si = 0; si < (int)shard_paths.size(); ++si) {
            std::ifstream f(shard_paths[(size_t)si], std::ios::binary);
            if (!f) { err = "Cannot open GGUF: " + shard_paths[(size_t)si]; return false; }

            char magic[4];
            uint32_t ver = 0;
            uint64_t n_tensors = 0, n_kv = 0;
            f.read(magic, 4);
            f.read(reinterpret_cast<char*>(&ver), 4);
            f.read(reinterpret_cast<char*>(&n_tensors), 8);
            f.read(reinterpret_cast<char*>(&n_kv), 8);
            if (!f || std::memcmp(magic, "GGUF", 4) != 0 || ver < 2 || ver > 3) {
                err = "Invalid GGUF header in " + shard_paths[(size_t)si];
                return false;
            }

            auto read_str = [&](std::string& s) -> bool {
                uint64_t n = 0;
                f.read(reinterpret_cast<char*>(&n), 8);
                if (!f || n > (1ULL << 28)) return false;
                s.resize((size_t)n);
                if (n > 0) f.read(&s[0], (std::streamsize)n);
                return (bool)f;
            };
            auto read_scalar_i64 = [&](uint32_t vt, int64_t& out) -> bool {
                uint8_t u8; int8_t i8; uint16_t u16; int16_t i16;
                uint32_t u32; int32_t i32; uint64_t u64; int64_t i64;
                switch (vt) {
                    case 0: f.read((char*)&u8, 1); out = u8; return (bool)f;
                    case 1: f.read((char*)&i8, 1); out = i8; return (bool)f;
                    case 2: f.read((char*)&u16, 2); out = u16; return (bool)f;
                    case 3: f.read((char*)&i16, 2); out = i16; return (bool)f;
                    case 4: f.read((char*)&u32, 4); out = (int64_t)u32; return (bool)f;
                    case 5: f.read((char*)&i32, 4); out = i32; return (bool)f;
                    case 7: f.read((char*)&u8, 1); out = (u8 != 0) ? 1 : 0; return (bool)f;
                    case 10: f.read((char*)&u64, 8); out = (int64_t)u64; return (bool)f;
                    case 11: f.read((char*)&i64, 8); out = i64; return (bool)f;
                    default: return false;
                }
            };
            auto read_scalar_f64 = [&](uint32_t vt, double& out) -> bool {
                float f32; double f64;
                if (vt == 6) { f.read((char*)&f32, 4); out = f32; return (bool)f; }
                if (vt == 12) { f.read((char*)&f64, 8); out = f64; return (bool)f; }
                int64_t iv = 0;
                if (read_scalar_i64(vt, iv)) { out = (double)iv; return true; }
                return false;
            };
            auto skip_val = [&](auto& self, uint32_t vt) -> bool {
                static const int sz[13] = {1,1,2,2,4,4,4,1,0,0,8,8,8};
                if (vt < 13 && sz[vt] > 0) { f.seekg(sz[vt], std::ios::cur); return (bool)f; }
                if (vt == 8) { std::string tmp; return read_str(tmp); }
                if (vt == 9) {
                    uint32_t et = 0; uint64_t cnt = 0;
                    f.read((char*)&et, 4); f.read((char*)&cnt, 8);
                    if (!f) return false;
                    if (et < 13 && sz[et] > 0) { f.seekg((std::streamoff)(cnt * sz[et]), std::ios::cur); return (bool)f; }
                    for (uint64_t i = 0; i < cnt; ++i) if (!self(self, et)) return false;
                    return true;
                }
                return false;
            };

            uint32_t alignment = 32;
            for (uint64_t ki = 0; ki < n_kv; ++ki) {
                std::string key;
                uint32_t vt = 0;
                if (!read_str(key) || !f.read((char*)&vt, 4)) { err = "Failed reading GGUF KV"; return false; }

                if (key == "general.alignment") {
                    int64_t v = 32; read_scalar_i64(vt, v); alignment = (uint32_t)v;
                } else if (key == "general.architecture" && vt == 8) {
                    read_str(arch);
                } else if (key == "nemochonk.embedding_length") {
                    int64_t v = 0; read_scalar_i64(vt, v); cfg.dim = (int)v;
                } else if (key == "nemochonk.attention.head_count") {
                    int64_t v = 0; read_scalar_i64(vt, v); cfg.n_heads = (int)v;
                } else if (key == "nemochonk.attention.key_length") {
                    int64_t v = 0; read_scalar_i64(vt, v); cfg.head_dim = (int)v;
                } else if (key == "nemochonk.vocab_size") {
                    int64_t v = 0; read_scalar_i64(vt, v); cfg.vocab_size = (int)v;
                } else if (key == "nemochonk.attention.layer_norm_rms_epsilon") {
                    double v = 1e-5; read_scalar_f64(vt, v); cfg.norm_eps = (float)v;
                } else if (key == "nemochonk.attention.layer_norm_epsilon") {
                    double v = 1e-6; read_scalar_f64(vt, v); cfg.dsa_norm_eps = (float)v;
                } else if (key == "nemochonk.expert_count") {
                    int64_t v = 0; read_scalar_i64(vt, v); cfg.num_experts = (int)v;
                } else if (key == "nemochonk.expert_used_count") {
                    int64_t v = 0; read_scalar_i64(vt, v); cfg.num_experts_per_tok = (int)v;
                } else if (key == "nemochonk.moe_latent_size") {
                    int64_t v = 0; read_scalar_i64(vt, v); cfg.expert_latent_dim = (int)v;
                } else if (key == "nemochonk.expert_weights_scale") {
                    double v = 3.16; read_scalar_f64(vt, v); cfg.routed_scale = (float)v;
                } else if (key == "nemochonk.attention.indexer.head_count") {
                    int64_t v = 0; read_scalar_i64(vt, v); cfg.dsa_n_heads = (int)v;
                } else if (key == "nemochonk.attention.indexer.key_length") {
                    int64_t v = 0; read_scalar_i64(vt, v); cfg.dsa_head_dim = (int)v;
                } else if (key == "nemochonk.attention.indexer.top_k") {
                    int64_t v = 0; read_scalar_i64(vt, v); cfg.dsa_topk = (int)v;
                } else if (key == "nemochonk.ssm.conv_kernel") {
                    int64_t v = 4; read_scalar_i64(vt, v); cfg.gdp_conv_kernel = (int)v;
                } else if (key == "nemochonk.ssm.group_count") {
                    int64_t v = 24; read_scalar_i64(vt, v); cfg.gdp_n_qk_heads = (int)v;
                } else if (key == "nemochonk.ssm.state_size") {
                    int64_t v = 128; read_scalar_i64(vt, v); cfg.gdp_qk_head_dim = (int)v;
                } else if (key == "nemochonk.ssm.time_step_rank") {
                    int64_t v = 24; read_scalar_i64(vt, v); cfg.gdp_n_v_heads = (int)v;
                } else if (key == "nemochonk.ssm.inner_size") {
                    int64_t v = 1536; read_scalar_i64(vt, v);
                    if (cfg.gdp_n_v_heads > 0) cfg.gdp_v_head_dim = (int)v / cfg.gdp_n_v_heads;
                } else if (key == "nemochonk.router_bias_space" && vt == 8) {
                    std::string s; read_str(s); cfg.router_bias_in_score_space = (s == "score");
                } else if (key == "nemochonk.hyper_connection.count") {
                    int64_t v = 3; read_scalar_i64(vt, v); cfg.num_residuals = (int)v;
                } else if (key == "nemochonk.feed_forward_length" && vt == 9) {
                    uint32_t et = 0; uint64_t cnt = 0; f.read((char*)&et, 4); f.read((char*)&cnt, 8);
                    ffn_lens.resize((size_t)cnt);
                    for (uint64_t j = 0; j < cnt; ++j) { int64_t v = 0; read_scalar_i64(et, v); ffn_lens[(size_t)j] = (int32_t)v; }
                } else if (key == "nemochonk.attention.head_count_kv" && vt == 9) {
                    uint32_t et = 0; uint64_t cnt = 0; f.read((char*)&et, 4); f.read((char*)&cnt, 8);
                    kv_heads_arr.resize((size_t)cnt);
                    for (uint64_t j = 0; j < cnt; ++j) { int64_t v = 0; read_scalar_i64(et, v); kv_heads_arr[(size_t)j] = (int32_t)v; }
                } else if (key == "nemochonk.expert_feed_forward_length" && vt == 9) {
                    uint32_t et = 0; uint64_t cnt = 0; f.read((char*)&et, 4); f.read((char*)&cnt, 8);
                    exp_ffn_lens.resize((size_t)cnt);
                    for (uint64_t j = 0; j < cnt; ++j) { int64_t v = 0; read_scalar_i64(et, v); exp_ffn_lens[(size_t)j] = (int32_t)v; }
                } else if (key == "tokenizer.ggml.bos_token_id") {
                    int64_t v = 1; read_scalar_i64(vt, v); tok_bos_id = (int32_t)v;
                } else if (key == "tokenizer.ggml.eos_token_id") {
                    int64_t v = 2; read_scalar_i64(vt, v); tok_eos_id = (int32_t)v;
                } else if (key == "tokenizer.ggml.tokens" && vt == 9) {
                    uint32_t et = 0; uint64_t cnt = 0; f.read((char*)&et, 4); f.read((char*)&cnt, 8);
                    tok_tokens.resize((size_t)cnt);
                    for (uint64_t j = 0; j < cnt; ++j) read_str(tok_tokens[(size_t)j]);
                    has_tok_metadata = true;
                } else if (key == "tokenizer.ggml.token_type" && vt == 9) {
                    uint32_t et = 0; uint64_t cnt = 0; f.read((char*)&et, 4); f.read((char*)&cnt, 8);
                    tok_types.resize((size_t)cnt);
                    for (uint64_t j = 0; j < cnt; ++j) { int64_t v = 1; read_scalar_i64(et, v); tok_types[(size_t)j] = (int32_t)v; }
                } else {
                    if (!skip_val(skip_val, vt)) { err = "Failed skipping GGUF KV: " + key; return false; }
                }
            }

            std::vector<GgufTensorInfo> shard_tensors((size_t)n_tensors);
            std::vector<uint64_t> rel_offsets((size_t)n_tensors);
            for (uint64_t ti = 0; ti < n_tensors; ++ti) {
                auto& t = shard_tensors[(size_t)ti];
                if (!read_str(t.name)) { err = "Failed reading tensor name"; return false; }
                uint32_t nd = 0;
                f.read((char*)&nd, 4);
                t.dims.resize(nd);
                for (uint32_t d = 0; d < nd; ++d) f.read((char*)&t.dims[d], 8);
                uint32_t tt = 0;
                f.read((char*)&tt, 4);
                t.type = (GgmlType)tt;
                f.read((char*)&rel_offsets[(size_t)ti], 8);
                t.shard_idx = si;
                size_t bs = type_block_size(t.type);
                size_t bsz = type_byte_size(t.type);
                if (bs == 0 || bsz == 0) {
                    err = "Unsupported GGML type " + std::to_string(tt) + " on tensor " + t.name;
                    return false;
                }
                t.nbytes = ((uint64_t)t.num_elements() / bs) * bsz;
            }
            uint64_t cur_pos = (uint64_t)f.tellg();
            uint64_t data_start = (cur_pos + alignment - 1) & ~uint64_t(alignment - 1);
            for (uint64_t ti = 0; ti < n_tensors; ++ti) {
                shard_tensors[(size_t)ti].file_offset = data_start + rel_offsets[(size_t)ti];
                tensors[shard_tensors[(size_t)ti].name] = std::move(shard_tensors[(size_t)ti]);
            }
        }

        if (arch != "nemochonk") {
            err = "GGUF architecture is '" + arch + "', expected 'nemochonk'";
            return false;
        }
        if (cfg.gdp_v_head_dim == 0 && cfg.gdp_n_v_heads > 0) cfg.gdp_v_head_dim = 64;
        cfg.n_kv_heads = 1;
        for (int32_t v : kv_heads_arr) if (v > 0) { cfg.n_kv_heads = v; break; }
        for (int32_t v : ffn_lens) if (v > 0) { cfg.hidden_dim = v; break; }
        for (int32_t v : exp_ffn_lens) if (v > 0) { cfg.expert_hidden_dim = v; break; }
        if (cfg.vocab_size <= 0 && !tok_tokens.empty()) cfg.vocab_size = (int)tok_tokens.size();

        // Build blocks from blk.{b}.* tensors
        cfg.blocks.clear();
        cfg.num_gdp_layers = cfg.num_dsa_layers = cfg.num_moe_layers = cfg.num_dense_layers = 0;
        for (int b = 0; b < 256; ++b) {
            std::string bp = "blk." + std::to_string(b) + ".";
            if (tensors.find(bp + "attn_norm.weight") == tensors.end()) break;
            BlockSpec spec;
            spec.block_idx = b;
            if (tensors.find(bp + "ssm_a.weight") != tensors.end()) {
                spec.mixer = MixerKind::GDP;
                spec.gdp_idx = cfg.num_gdp_layers++;
            } else {
                spec.mixer = MixerKind::DSA_MQA;
                spec.has_dsa_indexer = true;
                spec.dsa_idx = cfg.num_dsa_layers++;
            }
            if (tensors.find(bp + "ffn_gate_inp.weight") != tensors.end()) {
                spec.ffn = FfnKind::MOE;
                spec.moe_idx = cfg.num_moe_layers++;
            } else if (tensors.find(bp + "ffn_up.weight") != tensors.end()) {
                spec.ffn = FfnKind::DENSE;
                cfg.num_dense_layers++;
            } else {
                spec.ffn = FfnKind::NONE;
            }
            cfg.blocks.push_back(spec);
        }
        cfg.has_mtp = (tensors.find("mtp.blk.0.attn_norm.weight") != tensors.end());
        return !cfg.blocks.empty();
    }

    bool has_tensor(const std::string& name) const {
        return tensors.find(name) != tensors.end();
    }

    bool read_raw_slice(const GgufTensorInfo& t, uint64_t byte_off, size_t nbytes, void* dst, std::string& err) const {
        std::ifstream f(shard_paths[(size_t)t.shard_idx], std::ios::binary);
        if (!f) { err = "Cannot open shard for " + t.name; return false; }
        f.seekg((std::streamoff)(t.file_offset + byte_off));
        f.read(reinterpret_cast<char*>(dst), (std::streamsize)nbytes);
        if (!f) { err = "Short read on GGUF tensor: " + t.name; return false; }
        return true;
    }

    // Dequantize `n_elems` starting at element offset `elem_off` (must be block-aligned) into `float* dst`
    static void dequant_to_f32(GgmlType type, const uint8_t* src, int64_t n_elems, float* dst) noexcept {
        if (type == GgmlType::F32) {
            std::memcpy(dst, src, (size_t)n_elems * 4);
            return;
        }
        if (type == GgmlType::F16) {
            const uint16_t* s = reinterpret_cast<const uint16_t*>(src);
            for (int64_t i = 0; i < n_elems; ++i) dst[i] = fp16_to_f32(s[i]);
            return;
        }
        if (type == GgmlType::BF16) {
            const uint16_t* s = reinterpret_cast<const uint16_t*>(src);
            for (int64_t i = 0; i < n_elems; ++i) dst[i] = bf16_to_f32(s[i]);
            return;
        }
        if (type == GgmlType::Q8_0) {
            const int64_t nb = n_elems / 32;
            for (int64_t b = 0; b < nb; ++b) {
                const uint8_t* p = src + b * 34;
                uint16_t dh; std::memcpy(&dh, p, 2);
                float d = fp16_to_f32(dh);
                const int8_t* qs = reinterpret_cast<const int8_t*>(p + 2);
                for (int i = 0; i < 32; ++i) dst[b * 32 + i] = d * (float)qs[i];
            }
            return;
        }
        if (type == GgmlType::MXFP4) {
            static const float kE2M1[16] = {0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f,
                                            -0.f, -0.5f, -1.f, -1.5f, -2.f, -3.f, -4.f, -6.f};
            const int64_t nb = n_elems / 32;
            for (int64_t b = 0; b < nb; ++b) {
                const uint8_t* p = src + b * 17;
                uint8_t e = p[0];
                float sc = 0.0f;
                if (e != 0) { uint32_t bits = (uint32_t)e << 23; std::memcpy(&sc, &bits, 4); }
                for (int j = 0; j < 16; ++j) {
                    uint8_t byte = p[1 + j];
                    dst[b * 32 + j]      = kE2M1[byte & 0x0F] * sc;
                    dst[b * 32 + j + 16] = kE2M1[byte >> 4] * sc;
                }
            }
            return;
        }
        if (type == GgmlType::Q4_K) {
            const int64_t nb = n_elems / 256;
            for (int64_t b = 0; b < nb; ++b) {
                const uint8_t* p = src + b * 144;
                uint16_t dh, dminh;
                std::memcpy(&dh, p, 2);
                std::memcpy(&dminh, p + 2, 2);
                float d = fp16_to_f32(dh);
                float dmin = fp16_to_f32(dminh);
                const uint8_t* sc = p + 4;
                const uint8_t* q  = p + 16;
                float* out = dst + b * 256;
                int is = 0;
                for (int j = 0; j < 256; j += 64) {
                    uint8_t sc1, m1, sc2, m2;
                    auto get_sm = [&](int idx, uint8_t& s_out, uint8_t& m_out) {
                        if (idx < 4) {
                            s_out = sc[idx] & 63;
                            m_out = sc[idx + 4] & 63;
                        } else {
                            s_out = (sc[idx + 4] & 0xF) | ((sc[idx - 4] >> 6) << 4);
                            m_out = (sc[idx + 4] >> 4)  | ((sc[idx]     >> 6) << 4);
                        }
                    };
                    get_sm(is + 0, sc1, m1);
                    get_sm(is + 1, sc2, m2);
                    float d1 = d * sc1, dm1 = dmin * m1;
                    float d2 = d * sc2, dm2 = dmin * m2;
                    for (int l = 0; l < 32; ++l) out[j + l]      = d1 * (float)(q[l] & 0xF) - dm1;
                    for (int l = 0; l < 32; ++l) out[j + 32 + l] = d2 * (float)(q[l] >> 4)  - dm2;
                    q += 32;
                    is += 2;
                }
            }
            return;
        }
        if (type == GgmlType::Q6_K) {
            const int64_t nb = n_elems / 256;
            for (int64_t b = 0; b < nb; ++b) {
                const uint8_t* p = src + b * 210;
                const uint8_t* ql = p;
                const uint8_t* qh = p + 128;
                const int8_t*  sc = reinterpret_cast<const int8_t*>(p + 192);
                uint16_t dh; std::memcpy(&dh, p + 208, 2);
                float d = fp16_to_f32(dh);
                float* out = dst + b * 256;
                for (int n = 0; n < 256; n += 128) {
                    for (int l = 0; l < 32; ++l) {
                        int is = l / 16;
                        int8_t q1 = (int8_t)((ql[l + 0]  & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
                        int8_t q2 = (int8_t)((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
                        int8_t q3 = (int8_t)((ql[l + 0]  >> 4)  | (((qh[l] >> 4) & 3) << 4)) - 32;
                        int8_t q4 = (int8_t)((ql[l + 32] >> 4)  | (((qh[l] >> 6) & 3) << 4)) - 32;
                        out[n + l + 0]  = d * (float)sc[is + 0] * (float)q1;
                        out[n + l + 32] = d * (float)sc[is + 2] * (float)q2;
                        out[n + l + 64] = d * (float)sc[is + 4] * (float)q3;
                        out[n + l + 96] = d * (float)sc[is + 6] * (float)q4;
                    }
                    ql += 64;
                    qh += 32;
                    sc += 8;
                }
            }
            return;
        }
    }

    bool read_f32(const std::string& name, float* dst, size_t n_elems, std::string& err) const {
        auto it = tensors.find(name);
        if (it == tensors.end()) { err = "Missing GGUF tensor: " + name; return false; }
        const auto& t = it->second;
        if ((size_t)t.num_elements() != n_elems) {
            err = "GGUF size mismatch on " + name + ": got " + std::to_string(t.num_elements()) + " expected " + std::to_string(n_elems);
            return false;
        }
        std::vector<uint8_t> raw((size_t)t.nbytes);
        if (!read_raw_slice(t, 0, (size_t)t.nbytes, raw.data(), err)) return false;
        dequant_to_f32(t.type, raw.data(), (int64_t)n_elems, dst);
        return true;
    }

    bool read_bf16(const std::string& name, uint16_t* dst, size_t n_elems, std::string& err) const {
        auto it = tensors.find(name);
        if (it == tensors.end()) { err = "Missing GGUF tensor: " + name; return false; }
        const auto& t = it->second;
        if ((size_t)t.num_elements() != n_elems) {
            err = "GGUF size mismatch on " + name + ": got " + std::to_string(t.num_elements()) + " expected " + std::to_string(n_elems);
            return false;
        }
        if (t.type == GgmlType::BF16) {
            return read_raw_slice(t, 0, n_elems * 2, dst, err);
        }
        // Chunked dequantization to keep peak RAM tiny even on 262144x3072 embeddings!
        const size_t bs = type_block_size(t.type);
        const size_t bsz = type_byte_size(t.type);
        const size_t chunk_elems = std::max<size_t>(bs, ((size_t)4 * 1024 * 1024 / bs) * bs);
        std::vector<uint8_t> raw((chunk_elems / bs) * bsz);
        std::vector<float> f32(chunk_elems);
        for (size_t off = 0; off < n_elems; off += chunk_elems) {
            size_t cnt = std::min(chunk_elems, n_elems - off);
            size_t rbytes = (cnt / bs) * bsz;
            if (!read_raw_slice(t, (off / bs) * bsz, rbytes, raw.data(), err)) return false;
            dequant_to_f32(t.type, raw.data(), (int64_t)cnt, f32.data());
            for (size_t i = 0; i < cnt; ++i) dst[off + i] = f32_to_bf16(f32[i]);
        }
        return true;
    }

    // Encode `n_elems` FP32 weights (multiple of 32) into Strata/OCP MXFP4 [packed, scale]
    // Matches `nc_kernels.cu` `0xC8643210u` and `nc_cpu_mxfp4_avx2.cpp` 100% bit-for-bit!
    static void encode_f32_to_mxfp4(const float* src, int64_t n_elems, uint8_t* packed_dst, uint8_t* scale_dst) noexcept {
        static const float kMid[7]  = {0.25f, 0.75f, 1.25f, 1.75f, 2.5f, 3.5f, 5.0f};
        const int64_t nb = n_elems >> 5;
        for (int64_t b = 0; b < nb; ++b) {
            const float* x = src + (b << 5);
            float amax = 0.0f;
            for (int i = 0; i < 32; ++i) {
                float a = std::fabs(x[i]);
                if (a > amax) amax = a;
            }
            if (amax == 0.0f) {
                scale_dst[b] = 0;
                std::memset(packed_dst + (b << 4), 0, 16);
                continue;
            }
            // E8M0: smallest power of 2 such that amax / scale <= 6.0f
            int exp_i = (int)std::ceil(std::log2(amax / 6.0f)) + 127;
            if (exp_i < 1) exp_i = 1;
            if (exp_i > 254) exp_i = 254;
            scale_dst[b] = (uint8_t)exp_i;
            uint32_t sbits = (uint32_t)exp_i << 23;
            float sc; std::memcpy(&sc, &sbits, 4);
            float inv_sc = 1.0f / sc;

            uint8_t* pd = packed_dst + (b << 4);
            for (int j = 0; j < 16; ++j) {
                auto q_nib = [&](float v) -> uint8_t {
                    uint8_t sign = (v < 0.0f) ? 8u : 0u;
                    float a = std::fabs(v) * inv_sc;
                    uint8_t idx = 7;
                    for (uint8_t m = 0; m < 7; ++m) {
                        if (a <= kMid[m]) { idx = m; break; }
                    }
                    return (idx == 0) ? 0u : (sign | idx);
                };
                uint8_t lo = q_nib(x[2 * j + 0]);
                uint8_t hi = q_nib(x[2 * j + 1]);
                pd[j] = lo | (uint8_t)(hi << 4);
            }
        }
    }

    // Read one expert slice `e` from 3D GGUF expert tensor [E, rows, cols] into MXFP4 [packed, scale]
    bool read_expert_mxfp4(const std::string& tensor_name, int expert_idx, int64_t n_elems,
                           uint8_t* packed_dst, uint8_t* scale_dst, std::string& err) const {
        auto it = tensors.find(tensor_name);
        if (it == tensors.end()) { err = "Missing GGUF expert tensor: " + tensor_name; return false; }
        const auto& t = it->second;
        const size_t bs = type_block_size(t.type);
        const size_t bsz = type_byte_size(t.type);
        const uint64_t expert_bytes = ((uint64_t)n_elems / bs) * bsz;
        const uint64_t byte_off = (uint64_t)expert_idx * expert_bytes;
        std::vector<uint8_t> raw((size_t)expert_bytes);
        if (!read_raw_slice(t, byte_off, (size_t)expert_bytes, raw.data(), err)) return false;

        if (t.type == GgmlType::MXFP4) {
            // Convert GGML MXFP4 (interleaved 1B scale + 16B low/high halves) -> Strata MXFP4 (packed interleaved + planar scales)
            const int64_t nb = n_elems >> 5;
            for (int64_t b = 0; b < nb; ++b) {
                const uint8_t* sp = raw.data() + b * 17;
                scale_dst[b] = sp[0];
                uint8_t* pd = packed_dst + (b << 4);
                // GGML MXFP4 stores elements 0..15 in low nibbles of sp[1..16] and 16..31 in high nibbles;
                // Strata MXFP4 stores consecutive pairs (2j, 2j+1) in lo/hi of pd[j].
                for (int j = 0; j < 8; ++j) {
                    uint8_t a = sp[1 + 2 * j] & 0x0F;
                    uint8_t c = sp[1 + 2 * j + 1] & 0x0F;
                    pd[j] = a | (uint8_t)(c << 4);
                    uint8_t b1 = sp[1 + 2 * j] >> 4;
                    uint8_t d1 = sp[1 + 2 * j + 1] >> 4;
                    pd[8 + j] = b1 | (uint8_t)(d1 << 4);
                }
            }
            return true;
        }
        std::vector<float> f32((size_t)n_elems);
        dequant_to_f32(t.type, raw.data(), n_elems, f32.data());
        encode_f32_to_mxfp4(f32.data(), n_elems, packed_dst, scale_dst);
        return true;
    }
};

}  // namespace strata::nemochonk
