// engine/include/strata/dsv41/mv_gguf.hpp
// Cleanroom Direct-GGUF + 4-Format Engram (MXFP8 safetensors, IQ4_NL GGUF, Q8_0 GGUF, BF16 safetensors)
// + DSpark-3 MXFP4 + Vision mmproj header-only inspector for strata-dsv41 multi-vendor backends.
// Zero ggml / zero llama.cpp / zero MMQ dependencies.
#pragma once

#include "mv_arch.hpp"

#include <cstdio>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <unordered_map>
#include <vector>

namespace strata::ds4::mv {

struct GgufTensorEntry {
    std::string name;
    uint32_t qtype = 0;
    std::vector<uint64_t> dims;  // GGUF innermost-first dimensions
    uint64_t file_offset = 0;    // absolute byte offset inside the GGUF file
    uint64_t byte_size = 0;
};

struct GgufSummary {
    std::string path;
    std::string architecture;
    uint32_t version = 0;
    uint64_t data_offset = 0;
    std::unordered_map<std::string, std::string> kv_str;
    std::unordered_map<std::string, uint64_t> kv_u64;
    std::vector<GgufTensorEntry> tensors;
    std::unordered_map<std::string, size_t> tensor_index;

    const GgufTensorEntry* find(const std::string& name) const noexcept {
        auto it = tensor_index.find(name);
        return it == tensor_index.end() ? nullptr : &tensors[it->second];
    }
};

struct EngramBinding {
    EngramFormat format = EngramFormat::MXFP8;
    std::string payload_path;
    uint64_t payload_offset = 0;
    uint64_t payload_bytes = 0;
    std::string scale_path;       // MXFP8 safetensors scale tensor path (often same file)
    uint64_t scale_offset = 0;
    uint64_t scale_bytes = 0;
    uint64_t num_rows = 0;
    int head_dim = 0;
    bool stacked_all_layers = false;  // true for single `per_layer_token_embd.weight` [256, 768022850]
};

namespace detail {

inline bool rd_bytes(std::FILE* f, void* dst, size_t n) noexcept {
    return std::fread(dst, 1, n, f) == n;
}
template <typename T>
inline bool rd_pod(std::FILE* f, T& v) noexcept {
    return rd_bytes(f, &v, sizeof(T));
}
inline bool rd_str(std::FILE* f, std::string& s) {
    uint64_t len = 0;
    if (!rd_pod(f, len) || len > (1ull << 26)) return false;
    s.resize(static_cast<size_t>(len));
    return len == 0 || rd_bytes(f, s.data(), static_cast<size_t>(len));
}
inline bool skip_gguf_val(std::FILE* f, uint32_t vtype, std::string* out_str = nullptr, uint64_t* out_u64 = nullptr) {
    switch (vtype) {
        case 0: case 1: case 7: { uint8_t v = 0; if (!rd_pod(f, v)) return false; if (out_u64) *out_u64 = v; return true; }
        case 2: case 3: { uint16_t v = 0; if (!rd_pod(f, v)) return false; if (out_u64) *out_u64 = v; return true; }
        case 4: case 5: case 6: { uint32_t v = 0; if (!rd_pod(f, v)) return false; if (out_u64) *out_u64 = v; return true; }
        case 10: case 11: case 12: { uint64_t v = 0; if (!rd_pod(f, v)) return false; if (out_u64) *out_u64 = v; return true; }
        case 8: {
            std::string s;
            if (!rd_str(f, s)) return false;
            if (out_str) *out_str = std::move(s);
            return true;
        }
        case 9: {
            uint32_t et = 0;
            uint64_t cnt = 0;
            if (!rd_pod(f, et) || !rd_pod(f, cnt) || cnt > (1ull << 26)) return false;
            for (uint64_t i = 0; i < cnt; ++i) {
                if (!skip_gguf_val(f, et)) return false;
            }
            return true;
        }
        default: return false;
    }
}

}  // namespace detail

inline bool inspect_gguf_file(const std::string& path, GgufSummary& out, std::string& err) {
    out = GgufSummary{};
    out.path = path;
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) {
        err = "cannot open GGUF: " + path;
        return false;
    }
    char magic[4] = {};
    uint32_t ver = 0;
    uint64_t n_tensors = 0, n_kv = 0;
    bool ok = detail::rd_bytes(f, magic, 4) && std::memcmp(magic, "GGUF", 4) == 0 &&
              detail::rd_pod(f, ver) && (ver == 2 || ver == 3) &&
              detail::rd_pod(f, n_tensors) && detail::rd_pod(f, n_kv);
    if (!ok) {
        std::fclose(f);
        err = "invalid GGUF header: " + path;
        return false;
    }
    out.version = ver;
    uint64_t align = 32;
    for (uint64_t i = 0; i < n_kv; ++i) {
        std::string key;
        uint32_t vtype = 0;
        if (!detail::rd_str(f, key) || !detail::rd_pod(f, vtype)) {
            std::fclose(f);
            err = "truncated GGUF KV in " + path;
            return false;
        }
        std::string sv;
        uint64_t uv = 0;
        if (!detail::skip_gguf_val(f, vtype, &sv, &uv)) {
            std::fclose(f);
            err = "unsupported GGUF KV value for " + key;
            return false;
        }
        if (vtype == 8) {
            if (key == "general.architecture") out.architecture = sv;
            out.kv_str[key] = std::move(sv);
        } else if (vtype <= 5 || vtype == 10 || vtype == 11) {
            if (key == "general.alignment" && uv > 0) align = uv;
            out.kv_u64[key] = uv;
        }
    }
    out.tensors.reserve(static_cast<size_t>(n_tensors));
    for (uint64_t i = 0; i < n_tensors; ++i) {
        GgufTensorEntry e;
        uint32_t ndims = 0;
        if (!detail::rd_str(f, e.name) || !detail::rd_pod(f, ndims) || ndims > 8) {
            std::fclose(f);
            err = "invalid GGUF tensor header in " + path;
            return false;
        }
        e.dims.resize(ndims);
        for (uint32_t d = 0; d < ndims; ++d) {
            if (!detail::rd_pod(f, e.dims[d])) { std::fclose(f); err = "truncated dims"; return false; }
        }
        if (!detail::rd_pod(f, e.qtype) || !detail::rd_pod(f, e.file_offset)) {
            std::fclose(f);
            err = "truncated tensor tail";
            return false;
        }
        uint64_t ne = 1;
        for (uint64_t d : e.dims) ne *= d;
        const QTypeInfo qi = qtype_info(static_cast<int>(e.qtype));
        if (qi.block_elems > 0 && (ne % static_cast<uint64_t>(qi.block_elems)) == 0) {
            e.byte_size = (ne / static_cast<uint64_t>(qi.block_elems)) * static_cast<uint64_t>(qi.block_bytes);
        }
        out.tensor_index[e.name] = out.tensors.size();
        out.tensors.push_back(std::move(e));
    }
    const long long pos =
#if defined(_WIN32)
        _ftelli64(f);
#else
        ftello(f);
#endif
    std::fclose(f);
    if (pos < 0) { err = "ftell failed"; return false; }
    out.data_offset = (static_cast<uint64_t>(pos) + align - 1ull) / align * align;
    for (auto& t : out.tensors) t.file_offset += out.data_offset;
    return true;
}

// Inspect a safetensors header and extract tensor metadata (supports MXFP8 F8_E4M3+F8_E8M0 & BF16 Engram shards).
struct SafetensorsEntry {
    std::string dtype;
    std::vector<uint64_t> shape;
    uint64_t file_offset = 0;
    uint64_t byte_size = 0;
};

inline bool inspect_safetensors_file(const std::string& path,
                                     std::unordered_map<std::string, SafetensorsEntry>& out,
                                     std::string& err) {
    out.clear();
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) { err = "cannot open safetensors: " + path; return false; }
    uint64_t hdr_len = 0;
    if (!detail::rd_pod(f, hdr_len) || hdr_len == 0 || hdr_len > (64ull << 20)) {
        std::fclose(f);
        err = "invalid safetensors header length: " + path;
        return false;
    }
    std::string json(static_cast<size_t>(hdr_len), '\0');
    if (!detail::rd_bytes(f, json.data(), static_cast<size_t>(hdr_len))) {
        std::fclose(f);
        err = "truncated safetensors header: " + path;
        return false;
    }
    std::fclose(f);
    const uint64_t data_base = 8ull + hdr_len;

    // Minimal cleanroom JSON scanner for top-level tensor entries: "name":{"dtype":"...","shape":[...],"data_offsets":[a,b]}
    size_t p = 0;
    auto skip_ws = [&]() { while (p < json.size() && std::isspace(static_cast<unsigned char>(json[p]))) ++p; };
    auto parse_str = [&](std::string& s) -> bool {
        skip_ws();
        if (p >= json.size() || json[p] != '"') return false;
        ++p;
        s.clear();
        while (p < json.size() && json[p] != '"') {
            if (json[p] == '\\' && p + 1 < json.size()) ++p;
            s.push_back(json[p++]);
        }
        if (p >= json.size() || json[p] != '"') return false;
        ++p;
        return true;
    };
    auto parse_u64 = [&](uint64_t& v) -> bool {
        skip_ws();
        if (p >= json.size() || !std::isdigit(static_cast<unsigned char>(json[p]))) return false;
        v = 0;
        while (p < json.size() && std::isdigit(static_cast<unsigned char>(json[p]))) {
            v = v * 10ull + static_cast<uint64_t>(json[p++] - '0');
        }
        return true;
    };
    auto skip_val = [&](auto&& self) -> bool {
        skip_ws();
        if (p >= json.size()) return false;
        if (json[p] == '"') { std::string tmp; return parse_str(tmp); }
        if (json[p] == '{') {
            ++p;
            skip_ws();
            if (p < json.size() && json[p] == '}') { ++p; return true; }
            while (p < json.size()) {
                std::string k;
                if (!parse_str(k)) return false;
                skip_ws(); if (p >= json.size() || json[p++] != ':') return false;
                if (!self(self)) return false;
                skip_ws();
                if (p < json.size() && json[p] == ',') { ++p; continue; }
                if (p < json.size() && json[p] == '}') { ++p; return true; }
                return false;
            }
            return false;
        }
        if (json[p] == '[') {
            ++p;
            skip_ws();
            if (p < json.size() && json[p] == ']') { ++p; return true; }
            while (p < json.size()) {
                if (!self(self)) return false;
                skip_ws();
                if (p < json.size() && json[p] == ',') { ++p; continue; }
                if (p < json.size() && json[p] == ']') { ++p; return true; }
                return false;
            }
            return false;
        }
        while (p < json.size() && json[p] != ',' && json[p] != '}' && json[p] != ']') ++p;
        return true;
    };

    skip_ws();
    if (p >= json.size() || json[p++] != '{') { err = "malformed safetensors JSON"; return false; }
    while (p < json.size()) {
        skip_ws();
        if (p < json.size() && json[p] == '}') break;
        std::string tname;
        if (!parse_str(tname)) { err = "bad tensor key"; return false; }
        skip_ws();
        if (p >= json.size() || json[p++] != ':') { err = "missing colon"; return false; }
        if (tname == "__metadata__") {
            if (!skip_val(skip_val)) { err = "bad __metadata__"; return false; }
        } else {
            skip_ws();
            if (p >= json.size() || json[p++] != '{') { err = "expected tensor object"; return false; }
            SafetensorsEntry ent;
            uint64_t off0 = 0, off1 = 0;
            while (p < json.size()) {
                skip_ws();
                if (p < json.size() && json[p] == '}') { ++p; break; }
                std::string field;
                if (!parse_str(field)) { err = "bad field name"; return false; }
                skip_ws();
                if (p >= json.size() || json[p++] != ':') { err = "missing field colon"; return false; }
                if (field == "dtype") {
                    if (!parse_str(ent.dtype)) return false;
                } else if (field == "shape") {
                    skip_ws(); if (p >= json.size() || json[p++] != '[') return false;
                    skip_ws();
                    while (p < json.size() && json[p] != ']') {
                        uint64_t d = 0;
                        if (!parse_u64(d)) return false;
                        ent.shape.push_back(d);
                        skip_ws();
                        if (p < json.size() && json[p] == ',') ++p;
                        skip_ws();
                    }
                    if (p < json.size() && json[p] == ']') ++p;
                } else if (field == "data_offsets") {
                    skip_ws(); if (p >= json.size() || json[p++] != '[') return false;
                    if (!parse_u64(off0)) return false;
                    skip_ws(); if (p < json.size() && json[p] == ',') ++p;
                    if (!parse_u64(off1)) return false;
                    skip_ws(); if (p < json.size() && json[p] == ']') ++p;
                } else {
                    if (!skip_val(skip_val)) return false;
                }
                skip_ws();
                if (p < json.size() && json[p] == ',') ++p;
            }
            ent.file_offset = data_base + off0;
            ent.byte_size = (off1 >= off0) ? (off1 - off0) : 0;
            out[tname] = std::move(ent);
        }
        skip_ws();
        if (p < json.size() && json[p] == ',') ++p;
    }
    return true;
}

// Resolve any of the 4 Engram formats:
//   1. Engram-IQ4_NL.gguf (`per_layer_token_embd.weight`, dims [256, 768022850], qt=20)
//   2. Engram-Q8_0.gguf   (`per_layer_token_embd.weight` or `blk.<L>.engram_embed.weight`, qt=8)
//   3. Official 1214 MXFP8 safetensors (`F8_E4M3` + `F8_E8M0` scale_inv/e8m0 tensor)
//   4. BF16 safetensors (`BF16` embedding tensor)
inline bool bind_engram_source(const std::string& path, EngramBinding& out, std::string& err) {
    out = EngramBinding{};
    namespace fs = std::filesystem;
    std::error_code ec;
    const bool is_dir = fs::is_directory(path, ec);
    if (!is_dir && path.size() >= 5 && path.substr(path.size() - 5) == ".gguf") {
        GgufSummary gs;
        if (!inspect_gguf_file(path, gs, err)) return false;
        const GgufTensorEntry* te = gs.find("per_layer_token_embd.weight");
        bool stacked = (te != nullptr);
        if (!te) {
            for (const auto& t : gs.tensors) {
                if (t.name.find("engram") != std::string::npos || t.name.find("ple") != std::string::npos) {
                    te = &t;
                    break;
                }
            }
        }
        if (!te || te->dims.size() < 2) {
            err = "no Engram tensor found in GGUF: " + path;
            return false;
        }
        if (te->qtype == static_cast<uint32_t>(kQtIQ4_NL)) out.format = EngramFormat::IQ4_NL;
        else if (te->qtype == static_cast<uint32_t>(kQtQ8_0)) out.format = EngramFormat::Q8_0;
        else if (te->qtype == static_cast<uint32_t>(kQtQ6_K)) out.format = EngramFormat::Q6_K;
        else if (te->qtype == static_cast<uint32_t>(kQtBF16)) out.format = EngramFormat::BF16;
        else { err = "unsupported Engram GGUF qtype=" + std::to_string(te->qtype); return false; }
        out.payload_path = path;
        out.payload_offset = te->file_offset;
        out.payload_bytes = te->byte_size;
        out.head_dim = static_cast<int>(te->dims[0]);
        out.num_rows = te->dims[1];
        out.stacked_all_layers = stacked;
        return true;
    }

    // Directory or single .safetensors file: scan for MXFP8 (F8_E4M3 + F8_E8M0) or BF16 Engram tensors.
    std::vector<std::string> files;
    if (is_dir) {
        for (const auto& de : fs::directory_iterator(path, ec)) {
            if (de.is_regular_file(ec) && de.path().extension() == ".safetensors") {
                files.push_back(de.path().string());
            }
        }
        std::sort(files.begin(), files.end());
    } else {
        files.push_back(path);
    }
    for (const auto& sf : files) {
        std::unordered_map<std::string, SafetensorsEntry> tens;
        if (!inspect_safetensors_file(sf, tens, err)) continue;
        for (const auto& [name, ent] : tens) {
            if (name.find("engram") == std::string::npos || name.find("scale") != std::string::npos ||
                name.find("e8m0") != std::string::npos) {
                continue;
            }
            if (ent.shape.size() < 2) continue;
            if (ent.dtype == "F8_E4M3") {
                // Locate matching E8M0 scale tensor (official 1214 suffix: _scale_inv / _scale / .e8m0)
                const std::string candidates[3] = {
                    name + "_scale_inv",
                    name.size() > 7 && name.substr(name.size() - 7) == ".weight"
                        ? name.substr(0, name.size() - 7) + ".weight_scale_inv"
                        : name + ".scale_inv",
                    name + "_scale"
                };
                const SafetensorsEntry* sc = nullptr;
                for (const auto& c : candidates) {
                    auto it = tens.find(c);
                    if (it != tens.end()) { sc = &it->second; break; }
                }
                if (!sc) {
                    for (const auto& [sn, se] : tens) {
                        if (sn.find("engram") != std::string::npos &&
                            (se.dtype == "F8_E8M0" || se.dtype == "U8" || sn.find("scale") != std::string::npos)) {
                            sc = &se;
                            break;
                        }
                    }
                }
                if (!sc) { err = "MXFP8 Engram missing E8M0 scale tensor in " + sf; return false; }
                out.format = EngramFormat::MXFP8;
                out.payload_path = sf;
                out.payload_offset = ent.file_offset;
                out.payload_bytes = ent.byte_size;
                out.scale_path = sf;
                out.scale_offset = sc->file_offset;
                out.scale_bytes = sc->byte_size;
                out.num_rows = ent.shape[0];
                out.head_dim = static_cast<int>(ent.shape[1]);
                return true;
            }
            if (ent.dtype == "BF16") {
                out.format = EngramFormat::BF16;
                out.payload_path = sf;
                out.payload_offset = ent.file_offset;
                out.payload_bytes = ent.byte_size;
                out.num_rows = ent.shape[0];
                out.head_dim = static_cast<int>(ent.shape[1]);
                return true;
            }
        }
    }
    err = "no supported Engram tensor found in: " + path;
    return false;
}

}  // namespace strata::ds4::mv
