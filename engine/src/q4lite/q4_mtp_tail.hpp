#pragma once
#include "strata/artifact/gguf_reader.hpp"
#include <charconv>
#include <string_view>

namespace strata::mtp_tail {
// Structural audit only. This observed IQ4_NL profile is NOT a Prism identity or a decoder.
// Never turn a successful audit into automatic draft selection.
inline std::string directory(const std::vector<TensorInfo>& tensors, uint64_t payload) {
    struct Expected { std::vector<uint64_t> shape; uint32_t type; };
    static const std::map<std::string, Expected> required = {
        {"blk.40.attn_k.weight", {{2048, 512}, 13}},
        {"blk.40.attn_k_norm.weight", {{256}, 0}},
        {"blk.40.attn_output.weight", {{4096, 2048}, 13}},
        {"blk.40.attn_q.weight", {{2048, 8192}, 13}},
        {"blk.40.attn_q_norm.weight", {{256}, 0}},
        {"blk.40.attn_v.weight", {{2048, 512}, 13}},
        {"blk.40.ffn_down_exps.weight", {{512, 2048, 256}, 13}},
        {"blk.40.ffn_down_shexp.weight", {{512, 2048}, 13}},
        {"blk.40.ffn_gate_exps.weight", {{2048, 512, 256}, 13}},
        {"blk.40.ffn_gate_inp.weight", {{2048, 256}, 0}},
        {"blk.40.ffn_gate_inp_shexp.weight", {{2048}, 0}},
        {"blk.40.ffn_gate_shexp.weight", {{2048, 512}, 13}},
        {"blk.40.ffn_up_exps.weight", {{2048, 512, 256}, 13}},
        {"blk.40.ffn_up_shexp.weight", {{2048, 512}, 13}},
        {"blk.40.hc_attn_down_inject.weight", {{8192, 260}, 13}},
        {"blk.40.hc_attn_norm.weight", {{8192}, 0}},
        {"blk.40.hc_attn_up.weight", {{256, 8192}, 13}},
        {"blk.40.hc_ffn_down_inject.weight", {{8192, 260}, 13}},
        {"blk.40.hc_ffn_norm.weight", {{8192}, 0}},
        {"blk.40.hc_ffn_up.weight", {{256, 8192}, 13}},
        {"blk.40.indexer.k_norm.weight", {{128}, 0}},
        {"blk.40.indexer.k_proj.weight", {{2048, 128}, 30}},
        {"blk.40.indexer.q_norm.weight", {{128}, 0}},
        {"blk.40.indexer.q_proj.weight", {{2048, 512}, 30}},
        {"blk.40.nextn.eh_proj.weight", {{4096, 2048}, 13}},
        {"blk.40.nextn.enorm.weight", {{2048}, 0}},
        {"blk.40.nextn.hc_head_down.weight", {{8192, 256}, 13}},
        {"blk.40.nextn.hc_head_norm.weight", {{8192}, 0}},
        {"blk.40.nextn.hc_head_up.weight", {{256, 8192}, 13}},
        {"blk.40.nextn.hnorm.weight", {{8192}, 0}},
        {"output.weight", {{2048, 248320}, 14}},
        {"token_embd.weight", {{2048, 248320}, 20}},
    };
    std::set<std::string> names;
    std::set<unsigned> trunk;
    std::vector<std::pair<uint64_t,uint64_t>> intervals;
    for (const auto& t : tensors) {
        if (!names.insert(t.name).second) return "duplicate: " + t.name;
        const auto bytes = tensor_payload_bytes(t);
        if (!bytes || t.offset > payload || bytes > payload - t.offset) return "invalid extent: " + t.name;
        intervals.emplace_back(t.offset, t.offset + bytes);
        if (auto it = required.find(t.name); it != required.end()) {
            if (it->second.shape != t.shape || it->second.type != t.type) return "unexpected layout: " + t.name;
            continue;
        }
        if (t.name.find("nextn") != std::string::npos || t.name.find("mtp") != std::string::npos)
            return "extra draft: " + t.name;
        if (!t.name.starts_with("blk.")) continue;
        unsigned id = 0;
        auto end = t.name.data() + t.name.size();
        auto [ptr, ec] = std::from_chars(t.name.data()+4, end, id);
        if (ec != std::errc{} || ptr == end || *ptr != '.' || id >= 40 ||
            !t.name.starts_with("blk." + std::to_string(id) + ".")) return "unexpected block: " + t.name;
        if (std::string_view(ptr, end-ptr) == ".ffn_gate_inp.weight") {
            if (t.shape != std::vector<uint64_t>{2048,256}) return "bad trunk router";
            trunk.insert(id);
        }
    }
    if (trunk.size() != 40) return "incomplete trunk routers";
    for (const auto& entry : required) if (!names.contains(entry.first)) return "missing: " + entry.first;
    std::sort(intervals.begin(), intervals.end());
    for (size_t i=1; i<intervals.size(); ++i)
        if (intervals[i].first < intervals[i-1].second) return "overlapping tensors";
    return {};
}

// Caller must open a single file with duplicate metadata rejection enabled.
inline std::string inspect(const GgufFile& file, bool external_mtp) {
    if (external_mtp) return "external MTP already selected";
    const auto* arch = file.get("general.architecture");
    if (!arch || arch->type != MetaType::STRING || arch->s != "qwen4exp") return "wrong architecture";
    auto exact = [&](const char* key, uint64_t expected) {
        auto* v = file.get(key);
        return v && v->type == MetaType::U32 && v->u == expected;
    };
    if (!exact("qwen4exp.block_count",41) || !exact("qwen4exp.nextn_predict_layers",1)) return "not 40+1";
    core::ModelGeometry geometry{};
    if (auto err = read_geometry(file, geometry); !err.empty()) return err;
    if (geometry.n_layers != 40 || geometry.n_mtp_layers != 1) return "wrong trunk split";
    if (auto err = check_architecture(file); !err.empty()) return err;
    return directory(file.tensors(), file.file_size() - file.data_start());
}
} // namespace strata::mtp_tail
