// engine/src/nemochonk/nc_strata.hpp - Native .strata v3.1 container loader for NemoChonk.
#pragma once

#include "strata/artifact/strata_reader.hpp"

#include <cctype>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <unordered_map>
#include <vector>

namespace strata::nemochonk {

struct StrataTensorDesc {
    std::string name;
    std::string format;  // "F32", "BF16", "S8_K", "S6_K", "U8"
    std::vector<int64_t> shape;
    uint64_t offset = 0;  // relative to Section 1
    uint64_t bytes = 0;
    bool fwht128 = false;
};

struct StrataModelFile {
    strata::artifact::StrataFileReader reader;
    std::string path;
    std::string architecture;
    std::string tier;
    int num_moe_layers = 0;
    int num_experts_per_layer = 0;
    bool w1_apply_fwht = true;
    bool w2_apply_fwht = true;
    uint64_t strp_prior_off = 0;
    uint64_t strp_prior_bytes = 0;
    std::vector<int> hot_expert_ids;
    std::unordered_map<std::string, StrataTensorDesc> trunk;

    static bool is_strata_file(const std::string& p) {
        std::FILE* f = std::fopen(p.c_str(), "rb");
        if (!f) return false;
        uint8_t magic[8] = {};
        size_t n = std::fread(magic, 1, 8, f);
        std::fclose(f);
        static constexpr uint8_t kMagic[8] = {'S', 'T', 'R', 'A', 'T', 'A', 0x00, 0x01};
        return n == 8 && std::memcmp(magic, kMagic, 8) == 0;
    }

    bool open(const std::string& p, std::string& err) {
        path = p;
        trunk.clear();
        if (!reader.open(p, err)) return false;
        if (!parse_manifest(err)) {
            reader.close();
            return false;
        }
        return true;
    }

    bool has_trunk(const std::string& name) const {
        return trunk.find(name) != trunk.end();
    }

    const StrataTensorDesc* find_trunk(const std::string& name) const {
        auto it = trunk.find(name);
        return (it == trunk.end()) ? nullptr : &it->second;
    }

    static std::string find_companion_file(const std::string& model_path, const std::string& filename) {
        namespace fs = std::filesystem;
        std::error_code ec;
        fs::path p(model_path);
        fs::path dir = fs::is_directory(p, ec) ? p : p.parent_path();
        if (dir.empty()) dir = ".";
        const fs::path cands[] = {
            dir / filename,
            dir / "tokenizer" / filename,
            dir / "NemoChonk-files-to-send-separately" / "tokenizer" / filename,
            dir / "NemoChonk-files-to-send-separately" / filename,
        };
        for (const auto& c : cands) {
            if (fs::is_regular_file(c, ec)) return c.string();
        }
        return {};
    }

    bool read_trunk_bytes(const std::string& name, void* dst, size_t bytes, std::string& err) const {
        auto it = trunk.find(name);
        if (it == trunk.end()) {
            err = "Missing .strata trunk tensor: " + name;
            return false;
        }
        if (it->second.bytes < bytes) {
            err = "Short .strata trunk tensor " + name;
            return false;
        }
        const uint64_t abs_off = reader.header().sections[1].file_offset + it->second.offset;
        return reader.read_at(abs_off, dst, bytes, err);
    }

    bool read_strp_prior(std::vector<float>& out, std::string& err) const {
        const auto& sec2 = reader.header().sections[2];
        if (sec2.byte_length == 0 || strp_prior_bytes == 0) return false;
        if (strp_prior_off + strp_prior_bytes > sec2.byte_length) return false;
        out.resize(strp_prior_bytes / sizeof(float));
        return reader.read_at(sec2.file_offset + strp_prior_off, out.data(), strp_prior_bytes, err);
    }

    bool read_expert_body(size_t dir_idx, void* dst, size_t max_bytes, std::string& err) const {
        const auto& dirs = reader.expert_directory();
        if (dir_idx >= dirs.size()) {
            err = "Expert dir_idx out of bounds";
            return false;
        }
        const auto& e = dirs[dir_idx];
        if (e.body_bytes > max_bytes) {
            err = "Expert body exceeds buffer size";
            return false;
        }
        const uint64_t abs_off = reader.header().sections[4].file_offset + e.body_offset;
        return reader.read_at(abs_off, dst, e.body_bytes, err);
    }

private:
    struct JParser {
        const std::string& s;
        size_t pos = 0;
        void skip_ws() {
            while (pos < s.size() && (s[pos] == ' ' || s[pos] == '\t' || s[pos] == '\r' || s[pos] == '\n')) ++pos;
        }
        bool parse_str(std::string& out) {
            skip_ws();
            if (pos >= s.size() || s[pos] != '"') return false;
            ++pos;
            out.clear();
            while (pos < s.size() && s[pos] != '"') {
                if (s[pos] == '\\' && pos + 1 < s.size()) {
                    ++pos;
                    char c = s[pos++];
                    if (c == 'n') out.push_back('\n');
                    else if (c == 'r') out.push_back('\r');
                    else if (c == 't') out.push_back('\t');
                    else out.push_back(c);
                } else {
                    out.push_back(s[pos++]);
                }
            }
            if (pos >= s.size() || s[pos] != '"') return false;
            ++pos;
            return true;
        }
        bool parse_int(int64_t& out) {
            skip_ws();
            size_t start = pos;
            if (pos < s.size() && (s[pos] == '-' || s[pos] == '+')) ++pos;
            while (pos < s.size() && std::isdigit((unsigned char)s[pos])) ++pos;
            if (pos == start) return false;
            out = std::strtoll(s.substr(start, pos - start).c_str(), nullptr, 10);
            return true;
        }
        bool parse_bool(bool& out) {
            skip_ws();
            if (s.compare(pos, 4, "true") == 0) { pos += 4; out = true; return true; }
            if (s.compare(pos, 5, "false") == 0) { pos += 5; out = false; return true; }
            return false;
        }
        bool skip_val() {
            skip_ws();
            if (pos >= s.size()) return false;
            char c = s[pos];
            if (c == '"') { std::string tmp; return parse_str(tmp); }
            if (c == '{') {
                ++pos;
                skip_ws();
                if (pos < s.size() && s[pos] == '}') { ++pos; return true; }
                while (pos < s.size()) {
                    std::string k;
                    if (!parse_str(k)) return false;
                    skip_ws();
                    if (pos >= s.size() || s[pos] != ':') return false;
                    ++pos;
                    if (!skip_val()) return false;
                    skip_ws();
                    if (pos < s.size() && s[pos] == ',') { ++pos; continue; }
                    if (pos < s.size() && s[pos] == '}') { ++pos; return true; }
                    return false;
                }
                return false;
            }
            if (c == '[') {
                ++pos;
                skip_ws();
                if (pos < s.size() && s[pos] == ']') { ++pos; return true; }
                while (pos < s.size()) {
                    if (!skip_val()) return false;
                    skip_ws();
                    if (pos < s.size() && s[pos] == ',') { ++pos; continue; }
                    if (pos < s.size() && s[pos] == ']') { ++pos; return true; }
                    return false;
                }
                return false;
            }
            while (pos < s.size() && s[pos] != ',' && s[pos] != '}' && s[pos] != ']' &&
                   s[pos] != ' ' && s[pos] != '\t' && s[pos] != '\r' && s[pos] != '\n') ++pos;
            return true;
        }
    };

    bool parse_manifest(std::string& err) {
        JParser p{reader.manifest_json(), 0};
        p.skip_ws();
        if (p.pos >= p.s.size() || p.s[p.pos] != '{') {
            err = "Invalid .strata Section 0 JSON";
            return false;
        }
        ++p.pos;
        p.skip_ws();
        if (p.pos < p.s.size() && p.s[p.pos] == '}') return true;
        while (p.pos < p.s.size()) {
            std::string key;
            if (!p.parse_str(key)) { err = "Bad JSON key in .strata manifest"; return false; }
            p.skip_ws();
            if (p.pos >= p.s.size() || p.s[p.pos] != ':') { err = "Missing ':' in .strata manifest"; return false; }
            ++p.pos;
            if (key == "architecture") {
                if (!p.parse_str(architecture)) return false;
            } else if (key == "tier") {
                if (!p.parse_str(tier)) return false;
            } else if (key == "num_moe_layers") {
                int64_t v = 0; if (!p.parse_int(v)) return false; num_moe_layers = (int)v;
            } else if (key == "num_experts_per_layer") {
                int64_t v = 0; if (!p.parse_int(v)) return false; num_experts_per_layer = (int)v;
            } else if (key == "w1_apply_fwht") {
                if (!p.parse_bool(w1_apply_fwht)) return false;
            } else if (key == "w2_apply_fwht") {
                if (!p.parse_bool(w2_apply_fwht)) return false;
            } else if (key == "section2_layout") {
                if (!parse_section2(p)) return false;
            } else if (key == "hot_expert_ids") {
                p.skip_ws();
                if (p.pos >= p.s.size() || p.s[p.pos] != '[') return false;
                ++p.pos; p.skip_ws();
                if (p.pos < p.s.size() && p.s[p.pos] == ']') { ++p.pos; }
                else {
                    while (p.pos < p.s.size()) {
                        int64_t v = 0; if (!p.parse_int(v)) return false;
                        hot_expert_ids.push_back((int)v);
                        p.skip_ws();
                        if (p.pos < p.s.size() && p.s[p.pos] == ',') { ++p.pos; continue; }
                        if (p.pos < p.s.size() && p.s[p.pos] == ']') { ++p.pos; break; }
                        return false;
                    }
                }
            } else if (key == "trunk_tensors") {
                if (!parse_trunk_tensors(p)) return false;
            } else {
                if (!p.skip_val()) { err = "Failed skipping manifest key " + key; return false; }
            }
            p.skip_ws();
            if (p.pos < p.s.size() && p.s[p.pos] == ',') { ++p.pos; continue; }
            if (p.pos < p.s.size() && p.s[p.pos] == '}') { ++p.pos; return true; }
            err = "Malformed .strata manifest JSON near pos " + std::to_string(p.pos);
            return false;
        }
        return true;
    }

    bool parse_section2(JParser& p) {
        p.skip_ws();
        if (p.pos >= p.s.size() || p.s[p.pos] != '{') return p.skip_val();
        ++p.pos;
        p.skip_ws();
        if (p.pos < p.s.size() && p.s[p.pos] == '}') { ++p.pos; return true; }
        while (p.pos < p.s.size()) {
            std::string k;
            if (!p.parse_str(k)) return false;
            p.skip_ws();
            if (p.pos >= p.s.size() || p.s[p.pos] != ':') return false;
            ++p.pos;
            if (k == "strp_prior_f32") {
                p.skip_ws();
                if (p.pos >= p.s.size() || p.s[p.pos] != '{') return false;
                ++p.pos;
                while (p.pos < p.s.size()) {
                    p.skip_ws();
                    if (p.s[p.pos] == '}') { ++p.pos; break; }
                    std::string fk;
                    if (!p.parse_str(fk)) return false;
                    p.skip_ws();
                    if (p.pos >= p.s.size() || p.s[p.pos] != ':') return false;
                    ++p.pos;
                    if (fk == "offset") { int64_t v = 0; if (!p.parse_int(v)) return false; strp_prior_off = (uint64_t)v; }
                    else if (fk == "bytes") { int64_t v = 0; if (!p.parse_int(v)) return false; strp_prior_bytes = (uint64_t)v; }
                    else if (!p.skip_val()) return false;
                    p.skip_ws();
                    if (p.pos < p.s.size() && p.s[p.pos] == ',') ++p.pos;
                }
            } else {
                if (!p.skip_val()) return false;
            }
            p.skip_ws();
            if (p.pos < p.s.size() && p.s[p.pos] == ',') { ++p.pos; continue; }
            if (p.pos < p.s.size() && p.s[p.pos] == '}') { ++p.pos; return true; }
            return false;
        }
        return true;
    }

    bool parse_trunk_tensors(JParser& p) {
        p.skip_ws();
        if (p.pos >= p.s.size() || p.s[p.pos] != '[') return false;
        ++p.pos;
        p.skip_ws();
        if (p.pos < p.s.size() && p.s[p.pos] == ']') { ++p.pos; return true; }
        while (p.pos < p.s.size()) {
            p.skip_ws();
            if (p.pos >= p.s.size() || p.s[p.pos] != '{') return false;
            ++p.pos;
            StrataTensorDesc td;
            while (p.pos < p.s.size()) {
                p.skip_ws();
                if (p.s[p.pos] == '}') { ++p.pos; break; }
                std::string k;
                if (!p.parse_str(k)) return false;
                p.skip_ws();
                if (p.pos >= p.s.size() || p.s[p.pos] != ':') return false;
                ++p.pos;
                if (k == "name") { if (!p.parse_str(td.name)) return false; }
                else if (k == "format") { if (!p.parse_str(td.format)) return false; }
                else if (k == "offset") { int64_t v = 0; if (!p.parse_int(v)) return false; td.offset = (uint64_t)v; }
                else if (k == "bytes") { int64_t v = 0; if (!p.parse_int(v)) return false; td.bytes = (uint64_t)v; }
                else if (k == "fwht128") { if (!p.parse_bool(td.fwht128)) return false; }
                else if (k == "shape") {
                    p.skip_ws();
                    if (p.pos >= p.s.size() || p.s[p.pos] != '[') return false;
                    ++p.pos;
                    p.skip_ws();
                    if (p.pos < p.s.size() && p.s[p.pos] == ']') { ++p.pos; }
                    else {
                        while (p.pos < p.s.size()) {
                            int64_t d = 0; if (!p.parse_int(d)) return false;
                            td.shape.push_back(d);
                            p.skip_ws();
                            if (p.pos < p.s.size() && p.s[p.pos] == ',') { ++p.pos; continue; }
                            if (p.pos < p.s.size() && p.s[p.pos] == ']') { ++p.pos; break; }
                            return false;
                        }
                    }
                } else {
                    if (!p.skip_val()) return false;
                }
                p.skip_ws();
                if (p.pos < p.s.size() && p.s[p.pos] == ',') ++p.pos;
            }
            if (!td.name.empty()) trunk[td.name] = std::move(td);
            p.skip_ws();
            if (p.pos < p.s.size() && p.s[p.pos] == ',') { ++p.pos; continue; }
            if (p.pos < p.s.size() && p.s[p.pos] == ']') { ++p.pos; return true; }
            return false;
        }
        return true;
    }
};

}  // namespace strata::nemochonk
