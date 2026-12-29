// hy4_gguf_loader.h - Cleanroom GGUF v3 parser, metadata extractor, and Hy4.1-Flash 2-shard / DFly2.1 / Vision mmproj descriptor loader.
// Zero external dependencies; reads full hy_v4_flash.engram.token_map[120832] with no array cap.
// Copyright (c) 2026 Niko1221 and the Strata contributors, SPDX-License-Identifier: MIT.
#pragma once
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <unordered_map>
#include <vector>

#include "hy4_cpu_gguf.h"
#include "hy4_manifest.h"

namespace hy4 {

// Cleanroom GGUF v3 metadata value types.
enum GgufValType : uint32_t {
    GGUF_VT_U8     = 0,
    GGUF_VT_I8     = 1,
    GGUF_VT_U16    = 2,
    GGUF_VT_I16    = 3,
    GGUF_VT_U32    = 4,
    GGUF_VT_I32    = 5,
    GGUF_VT_F32    = 6,
    GGUF_VT_BOOL   = 7,
    GGUF_VT_STRING = 8,
    GGUF_VT_ARRAY  = 9,
    GGUF_VT_U64    = 10,
    GGUF_VT_I64    = 11,
    GGUF_VT_F64    = 12,
};

struct GgufKV {
    uint32_t vtype = 0;
    uint32_t elem_type = 0;
    int64_t i64 = 0;
    uint64_t u64 = 0;
    double f64 = 0.0;
    std::string str;
    std::vector<int64_t> arr_i64;
    std::vector<uint64_t> arr_u64;
    std::vector<double> arr_f64;
    std::vector<std::string> arr_str;

    bool is_num() const {
        return vtype <= GGUF_VT_F32 || vtype == GGUF_VT_BOOL || (vtype >= GGUF_VT_U64 && vtype <= GGUF_VT_F64);
    }
    double as_f64(double def = 0.0) const {
        if (vtype == GGUF_VT_F32 || vtype == GGUF_VT_F64) return f64;
        if (vtype == GGUF_VT_I8 || vtype == GGUF_VT_I16 || vtype == GGUF_VT_I32 || vtype == GGUF_VT_I64) return (double)i64;
        if (is_num()) return (double)u64;
        return def;
    }
    int64_t as_i64(int64_t def = 0) const {
        if (vtype == GGUF_VT_I8 || vtype == GGUF_VT_I16 || vtype == GGUF_VT_I32 || vtype == GGUF_VT_I64) return i64;
        if (vtype == GGUF_VT_F32 || vtype == GGUF_VT_F64) return (int64_t)f64;
        if (is_num()) return (int64_t)u64;
        return def;
    }
    uint64_t as_u64(uint64_t def = 0) const {
        if (vtype == GGUF_VT_U8 || vtype == GGUF_VT_U16 || vtype == GGUF_VT_U32 || vtype == GGUF_VT_U64 || vtype == GGUF_VT_BOOL) return u64;
        if (vtype == GGUF_VT_I8 || vtype == GGUF_VT_I16 || vtype == GGUF_VT_I32 || vtype == GGUF_VT_I64) return (uint64_t)i64;
        return def;
    }
};

struct GgufTensor {
    std::string name;
    uint32_t ndim = 0;
    uint64_t dims[4] = {1, 1, 1, 1};  // GGUF order: dims[0] varies fastest (innermost / K)
    uint32_t gtype = 0;               // raw GGUF tensor type ID
    uint64_t rel_off = 0;
    uint64_t abs_off = 0;             // data_start + rel_off
    uint64_t nbytes = 0;
};

struct GgufDoc {
    uint32_t version = 0;
    uint64_t alignment = 32;
    uint64_t data_start = 0;
    uint64_t file_size = 0;
    std::unordered_map<std::string, GgufKV> kv;
    std::vector<GgufTensor> tensors;
    std::unordered_map<std::string, size_t> tmap;

    const GgufKV* get_kv(const std::string& k) const {
        auto it = kv.find(k);
        return it == kv.end() ? nullptr : &it->second;
    }
    const GgufTensor* get_tensor(const std::string& n) const {
        auto it = tmap.find(n);
        return it == tmap.end() ? nullptr : &tensors[it->second];
    }
    uint64_t u64_or(const std::string& k, uint64_t def) const {
        const GgufKV* v = get_kv(k);
        return (v && v->is_num()) ? v->as_u64(def) : def;
    }
    int64_t i64_or(const std::string& k, int64_t def) const {
        const GgufKV* v = get_kv(k);
        return (v && v->is_num()) ? v->as_i64(def) : def;
    }
    double f64_or(const std::string& k, double def) const {
        const GgufKV* v = get_kv(k);
        return (v && v->is_num()) ? v->as_f64(def) : def;
    }
    std::string str_or(const std::string& k, const std::string& def = "") const {
        const GgufKV* v = get_kv(k);
        return (v && v->vtype == GGUF_VT_STRING) ? v->str : def;
    }
};

inline bool is_gguf_file(const std::string& path) {
    FILE* f = fopen(path.c_str(), "rb");
    if (!f) return false;
    char magic[4] = {};
    const bool ok = (fread(magic, 1, 4, f) == 4 && std::memcmp(magic, "GGUF", 4) == 0);
    fclose(f);
    return ok;
}

inline int gguf_type_to_hy4_fmt(uint32_t gt) {
    switch (gt) {
        case 0:  return 101;          // F32 -> FMT_F32
        case 1:  return GCPU_F16;     // F16 -> 31
        case 8:  return GCPU_Q8_0;    // Q8_0 -> 28
        case 10: return GCPU_Q2_K;    // Q2_K -> 10
        case 11: return GCPU_Q3_K;    // Q3_K -> 11
        case 12: return GCPU_Q4_K;    // Q4_K -> 12
        case 13: return GCPU_Q5_K;    // Q5_K -> 13
        case 14: return GCPU_Q6_K;    // Q6_K -> 14
        case 16: return GCPU_IQ2_XXS; // IQ2_XXS -> 16
        case 17: return GCPU_IQ2_XS;  // IQ2_XS -> 17
        case 18: return GCPU_IQ3_XXS; // IQ3_XXS -> 18
        case 20: return GCPU_IQ4_NL;  // IQ4_NL -> 20
        case 21: return GCPU_IQ3_S;   // IQ3_S -> 21
        case 22: return GCPU_IQ2_S;   // IQ2_S -> 22
        case 23: return GCPU_IQ4_XS;  // IQ4_XS -> 23
        case 30: return GCPU_BF16;    // BF16 -> 30
        case 41: return GCPU_Q1_0;    // Q1_0 -> 41
        case 43: return 43;           // F8_E4M3 -> 43
        default: return -1;
    }
}

inline bool gguf_type_geom(uint32_t gt, uint64_t& blk_elems, uint64_t& blk_bytes) {
    switch (gt) {
        case 0:  blk_elems = 1;   blk_bytes = 4;   return true;  // F32
        case 1:  blk_elems = 1;   blk_bytes = 2;   return true;  // F16
        case 8:  blk_elems = 32;  blk_bytes = 34;  return true;  // Q8_0
        case 10: blk_elems = 256; blk_bytes = 84;  return true;  // Q2_K
        case 11: blk_elems = 256; blk_bytes = 110; return true;  // Q3_K
        case 12: blk_elems = 256; blk_bytes = 144; return true;  // Q4_K
        case 13: blk_elems = 256; blk_bytes = 176; return true;  // Q5_K
        case 14: blk_elems = 256; blk_bytes = 210; return true;  // Q6_K
        case 16: blk_elems = 256; blk_bytes = 66;  return true;  // IQ2_XXS
        case 17: blk_elems = 256; blk_bytes = 74;  return true;  // IQ2_XS
        case 18: blk_elems = 256; blk_bytes = 98;  return true;  // IQ3_XXS
        case 20: blk_elems = 32;  blk_bytes = 18;  return true;  // IQ4_NL
        case 21: blk_elems = 256; blk_bytes = 110; return true;  // IQ3_S
        case 22: blk_elems = 256; blk_bytes = 82;  return true;  // IQ2_S
        case 23: blk_elems = 256; blk_bytes = 136; return true;  // IQ4_XS
        case 30: blk_elems = 1;   blk_bytes = 2;   return true;  // BF16
        case 41: blk_elems = 128; blk_bytes = 18;  return true;  // Q1_0
        case 43: blk_elems = 1;   blk_bytes = 1;   return true;  // F8_E4M3
        default: return false;
    }
}

inline uint64_t gguf_tensor_bytes(const GgufTensor& t) {
    uint64_t be = 0, bb = 0;
    if (!gguf_type_geom(t.gtype, be, bb)) return 0;
    if (t.ndim == 0 || t.dims[0] % be != 0) return 0;
    uint64_t rows = 1;
    for (uint32_t d = 1; d < t.ndim; ++d) rows *= t.dims[d];
    return rows * (t.dims[0] / be) * bb;
}

inline bool parse_gguf_file(const std::string& path, GgufDoc& doc, std::string& err, bool keep_tokenizer_arrays = false) {
    doc = GgufDoc{};
    FILE* f = fopen(path.c_str(), "rb");
    if (!f) { err = "cannot open GGUF file: " + path; return false; }
#ifdef _WIN32
    _fseeki64(f, 0, SEEK_END);
    doc.file_size = (uint64_t)_ftelli64(f);
    _fseeki64(f, 0, SEEK_SET);
#else
    fseeko(f, 0, SEEK_END);
    doc.file_size = (uint64_t)ftello(f);
    fseeko(f, 0, SEEK_SET);
#endif
    auto rd = [&](void* dst, size_t n) -> bool { return fread(dst, 1, n, f) == n; };
    auto skip = [&](uint64_t n) -> bool {
#ifdef _WIN32
        return _fseeki64(f, (__int64)n, SEEK_CUR) == 0;
#else
        return fseeko(f, (off_t)n, SEEK_CUR) == 0;
#endif
    };
    auto tell = [&]() -> uint64_t {
#ifdef _WIN32
        return (uint64_t)_ftelli64(f);
#else
        return (uint64_t)ftello(f);
#endif
    };
    auto rd_str = [&](std::string& s) -> bool {
        uint64_t n = 0;
        if (!rd(&n, 8) || n > (64ull << 20)) return false;
        s.resize((size_t)n);
        return n == 0 || rd(&s[0], (size_t)n);
    };
    auto skip_str = [&]() -> bool {
        uint64_t n = 0;
        if (!rd(&n, 8) || n > (64ull << 20)) return false;
        return skip(n);
    };
    auto scalar_size = [](uint32_t vt) -> size_t {
        switch (vt) {
            case GGUF_VT_U8: case GGUF_VT_I8: case GGUF_VT_BOOL: return 1;
            case GGUF_VT_U16: case GGUF_VT_I16: return 2;
            case GGUF_VT_U32: case GGUF_VT_I32: case GGUF_VT_F32: return 4;
            case GGUF_VT_U64: case GGUF_VT_I64: case GGUF_VT_F64: return 8;
            default: return 0;
        }
    };
    auto rd_scalar = [&](uint32_t vt, GgufKV& out) -> bool {
        out.vtype = vt;
        switch (vt) {
            case GGUF_VT_U8:   { uint8_t v;  if (!rd(&v, 1)) return false; out.u64 = v; out.i64 = v; return true; }
            case GGUF_VT_I8:   { int8_t v;   if (!rd(&v, 1)) return false; out.i64 = v; out.u64 = (uint64_t)v; return true; }
            case GGUF_VT_BOOL: { uint8_t v;  if (!rd(&v, 1)) return false; out.u64 = v ? 1 : 0; out.i64 = (int64_t)out.u64; return true; }
            case GGUF_VT_U16:  { uint16_t v; if (!rd(&v, 2)) return false; out.u64 = v; out.i64 = v; return true; }
            case GGUF_VT_I16:  { int16_t v;  if (!rd(&v, 2)) return false; out.i64 = v; out.u64 = (uint64_t)v; return true; }
            case GGUF_VT_U32:  { uint32_t v; if (!rd(&v, 4)) return false; out.u64 = v; out.i64 = v; return true; }
            case GGUF_VT_I32:  { int32_t v;  if (!rd(&v, 4)) return false; out.i64 = v; out.u64 = (uint64_t)v; return true; }
            case GGUF_VT_F32:  { float v;    if (!rd(&v, 4)) return false; out.f64 = v; return true; }
            case GGUF_VT_U64:  { uint64_t v; if (!rd(&v, 8)) return false; out.u64 = v; out.i64 = (int64_t)v; return true; }
            case GGUF_VT_I64:  { int64_t v;  if (!rd(&v, 8)) return false; out.i64 = v; out.u64 = (uint64_t)v; return true; }
            case GGUF_VT_F64:  { double v;   if (!rd(&v, 8)) return false; out.f64 = v; return true; }
            case GGUF_VT_STRING: return rd_str(out.str);
            default: return false;
        }
    };

    char magic[4] = {};
    uint32_t ver = 0;
    uint64_t n_tensors = 0, n_kv = 0;
    if (!rd(magic, 4) || std::memcmp(magic, "GGUF", 4) != 0 || !rd(&ver, 4) || (ver != 2 && ver != 3) ||
        !rd(&n_tensors, 8) || !rd(&n_kv, 8)) {
        fclose(f);
        err = "invalid GGUF header: " + path;
        return false;
    }
    doc.version = ver;
    for (uint64_t i = 0; i < n_kv; ++i) {
        std::string key;
        uint32_t vt = 0;
        if (!rd_str(key) || !rd(&vt, 4)) { fclose(f); err = "truncated GGUF KV header"; return false; }
        GgufKV val;
        val.vtype = vt;
        if (vt == GGUF_VT_ARRAY) {
            uint32_t et = 0;
            uint64_t cnt = 0;
            if (!rd(&et, 4) || !rd(&cnt, 8)) { fclose(f); err = "truncated GGUF array header for " + key; return false; }
            val.elem_type = et;
            const bool is_tok_arr = (key == "tokenizer.ggml.tokens" || key == "tokenizer.ggml.merges" ||
                                     key == "tokenizer.ggml.scores" || key == "tokenizer.ggml.token_type");
            if (is_tok_arr && !keep_tokenizer_arrays) {
                if (et == GGUF_VT_STRING) {
                    for (uint64_t j = 0; j < cnt; ++j) if (!skip_str()) { fclose(f); err = "truncated GGUF string array " + key; return false; }
                } else {
                    const size_t es = scalar_size(et);
                    if (!es || !skip(cnt * es)) { fclose(f); err = "truncated GGUF numeric array " + key; return false; }
                }
                continue;
            }
            if (et == GGUF_VT_STRING) {
                val.arr_str.resize((size_t)cnt);
                for (uint64_t j = 0; j < cnt; ++j)
                    if (!rd_str(val.arr_str[(size_t)j])) { fclose(f); err = "truncated GGUF string array " + key; return false; }
            } else if (et == GGUF_VT_F32) {
                std::vector<float> tmp((size_t)cnt);
                if (cnt > 0 && !rd(tmp.data(), (size_t)cnt * 4)) { fclose(f); err = "truncated GGUF f32 array " + key; return false; }
                val.arr_f64.resize((size_t)cnt);
                for (size_t j = 0; j < (size_t)cnt; ++j) val.arr_f64[j] = tmp[j];
            } else if (et == GGUF_VT_F64) {
                val.arr_f64.resize((size_t)cnt);
                if (cnt > 0 && !rd(val.arr_f64.data(), (size_t)cnt * 8)) { fclose(f); err = "truncated GGUF f64 array " + key; return false; }
            } else if (et == GGUF_VT_I32) {
                std::vector<int32_t> tmp((size_t)cnt);
                if (cnt > 0 && !rd(tmp.data(), (size_t)cnt * 4)) { fclose(f); err = "truncated GGUF i32 array " + key; return false; }
                val.arr_i64.resize((size_t)cnt);
                val.arr_u64.resize((size_t)cnt);
                for (size_t j = 0; j < (size_t)cnt; ++j) { val.arr_i64[j] = tmp[j]; val.arr_u64[j] = (uint64_t)tmp[j]; }
            } else if (et == GGUF_VT_U32) {
                std::vector<uint32_t> tmp((size_t)cnt);
                if (cnt > 0 && !rd(tmp.data(), (size_t)cnt * 4)) { fclose(f); err = "truncated GGUF u32 array " + key; return false; }
                val.arr_i64.resize((size_t)cnt);
                val.arr_u64.resize((size_t)cnt);
                for (size_t j = 0; j < (size_t)cnt; ++j) { val.arr_u64[j] = tmp[j]; val.arr_i64[j] = (int64_t)tmp[j]; }
            } else if (et == GGUF_VT_I64) {
                val.arr_i64.resize((size_t)cnt);
                if (cnt > 0 && !rd(val.arr_i64.data(), (size_t)cnt * 8)) { fclose(f); err = "truncated GGUF i64 array " + key; return false; }
                val.arr_u64.resize((size_t)cnt);
                for (size_t j = 0; j < (size_t)cnt; ++j) val.arr_u64[j] = (uint64_t)val.arr_i64[j];
            } else if (et == GGUF_VT_U64) {
                val.arr_u64.resize((size_t)cnt);
                if (cnt > 0 && !rd(val.arr_u64.data(), (size_t)cnt * 8)) { fclose(f); err = "truncated GGUF u64 array " + key; return false; }
                val.arr_i64.resize((size_t)cnt);
                for (size_t j = 0; j < (size_t)cnt; ++j) val.arr_i64[j] = (int64_t)val.arr_u64[j];
            } else if (et == GGUF_VT_U8 || et == GGUF_VT_BOOL) {
                std::vector<uint8_t> tmp((size_t)cnt);
                if (cnt > 0 && !rd(tmp.data(), (size_t)cnt)) { fclose(f); err = "truncated GGUF u8 array " + key; return false; }
                val.arr_u64.resize((size_t)cnt);
                val.arr_i64.resize((size_t)cnt);
                for (size_t j = 0; j < (size_t)cnt; ++j) { val.arr_u64[j] = tmp[j]; val.arr_i64[j] = tmp[j]; }
            } else if (et == GGUF_VT_I8) {
                std::vector<int8_t> tmp((size_t)cnt);
                if (cnt > 0 && !rd(tmp.data(), (size_t)cnt)) { fclose(f); err = "truncated GGUF i8 array " + key; return false; }
                val.arr_i64.resize((size_t)cnt);
                val.arr_u64.resize((size_t)cnt);
                for (size_t j = 0; j < (size_t)cnt; ++j) { val.arr_i64[j] = tmp[j]; val.arr_u64[j] = (uint64_t)tmp[j]; }
            } else if (et == GGUF_VT_U16) {
                std::vector<uint16_t> tmp((size_t)cnt);
                if (cnt > 0 && !rd(tmp.data(), (size_t)cnt * 2)) { fclose(f); err = "truncated GGUF u16 array " + key; return false; }
                val.arr_u64.resize((size_t)cnt);
                val.arr_i64.resize((size_t)cnt);
                for (size_t j = 0; j < (size_t)cnt; ++j) { val.arr_u64[j] = tmp[j]; val.arr_i64[j] = tmp[j]; }
            } else if (et == GGUF_VT_I16) {
                std::vector<int16_t> tmp((size_t)cnt);
                if (cnt > 0 && !rd(tmp.data(), (size_t)cnt * 2)) { fclose(f); err = "truncated GGUF i16 array " + key; return false; }
                val.arr_i64.resize((size_t)cnt);
                val.arr_u64.resize((size_t)cnt);
                for (size_t j = 0; j < (size_t)cnt; ++j) { val.arr_i64[j] = tmp[j]; val.arr_u64[j] = (uint64_t)tmp[j]; }
            } else {
                fclose(f);
                err = "unsupported GGUF array element type " + std::to_string(et) + " for " + key;
                return false;
            }
        } else {
            if (!rd_scalar(vt, val)) { fclose(f); err = "failed reading GGUF KV " + key; return false; }
        }
        doc.kv[std::move(key)] = std::move(val);
    }
    doc.alignment = doc.u64_or("general.alignment", 32);
    if (doc.alignment == 0) doc.alignment = 32;

    doc.tensors.resize((size_t)n_tensors);
    doc.tmap.reserve((size_t)n_tensors * 2);
    for (uint64_t i = 0; i < n_tensors; ++i) {
        GgufTensor& t = doc.tensors[(size_t)i];
        if (!rd_str(t.name) || !rd(&t.ndim, 4) || t.ndim == 0 || t.ndim > 4) {
            fclose(f);
            err = "bad GGUF tensor descriptor at index " + std::to_string(i);
            return false;
        }
        for (uint32_t d = 0; d < t.ndim; ++d)
            if (!rd(&t.dims[d], 8)) { fclose(f); err = "truncated GGUF tensor dims for " + t.name; return false; }
        if (!rd(&t.gtype, 4) || !rd(&t.rel_off, 8)) {
            fclose(f);
            err = "truncated GGUF tensor offset for " + t.name;
            return false;
        }
        doc.tmap[t.name] = (size_t)i;
    }
    const uint64_t pos = tell();
    doc.data_start = (pos + doc.alignment - 1u) & ~(doc.alignment - 1u);
    for (auto& t : doc.tensors) {
        t.abs_off = doc.data_start + t.rel_off;
        t.nbytes = gguf_tensor_bytes(t);
    }
    fclose(f);
    return true;
}

// Companion auto-discovery for 2-shard Hy4.1 GGUF packs (`-00002-of-00002.gguf`) AND sibling `ngram.gguf` Engram tables.
inline std::string find_companion_gguf_shard2(const std::string& shard1_path) {
    const std::string tag1 = "-00001-of-00002.gguf";
    const std::string tag2 = "-00002-of-00002.gguf";
    const size_t pos = shard1_path.rfind(tag1);
    if (pos != std::string::npos) {
        std::string cand = shard1_path.substr(0, pos) + tag2;
        if (std::filesystem::is_regular_file(cand)) return cand;
    }
    try {
        auto self = std::filesystem::path(shard1_path);
        auto dir = self.parent_path();
        if (dir.empty()) dir = ".";
        const std::string self_fn = self.filename().string();
        // Exact sibling `ngram.gguf` (un-numbered single-file GSQ-RCO pack layout)
        {
            auto ng = dir / "ngram.gguf";
            if (self_fn != "ngram.gguf" && std::filesystem::is_regular_file(ng)) return ng.string();
        }
        // Fallback: any `*-00002-of-00002.gguf`, then any sibling `*ngram*.gguf` / `*engram*.gguf`
        std::string ngram_cand;
        for (const auto& ent : std::filesystem::directory_iterator(dir)) {
            if (!ent.is_regular_file()) continue;
            const std::string fn = ent.path().filename().string();
            if (fn == self_fn) continue;
            if (fn.find("-00002-of-00002.gguf") != std::string::npos) return ent.path().string();
            if (ngram_cand.empty() && fn.size() > 5 && fn.substr(fn.size() - 5) == ".gguf") {
                std::string low = fn;
                for (char& ch : low) if (ch >= 'A' && ch <= 'Z') ch = (char)(ch - 'A' + 'a');
                if (low.find("ngram") != std::string::npos || low.find("engram") != std::string::npos)
                    ngram_cand = ent.path().string();
            }
        }
        if (!ngram_cand.empty()) return ngram_cand;
    } catch (...) {}
    return "";
}

inline std::string find_companion_dfly21(const std::string& shard1_path) {
    try {
        auto dir = std::filesystem::path(shard1_path).parent_path();
        if (dir.empty()) dir = ".";
        const char* names[] = {
            "dfly-Q8_0.gguf",
            "dfly-BF16.gguf",
            "Hy4.1-flash-DFly2.1-Q8_0.gguf",
            "Hy4.1-flash-DFly2.1-BF16.gguf",
            "hy41-dfly21-q8_0.gguf",
        };
        for (const char* nm : names) {
            auto p = dir / nm;
            if (std::filesystem::is_regular_file(p)) return p.string();
        }
        for (const auto& ent : std::filesystem::directory_iterator(dir)) {
            if (!ent.is_regular_file()) continue;
            const std::string fn = ent.path().filename().string();
            if (fn.size() <= 5 || fn.substr(fn.size() - 5) != ".gguf") continue;
            std::string low = fn;
            for (char& ch : low) if (ch >= 'A' && ch <= 'Z') ch = (char)(ch - 'A' + 'a');
            if (low.find("dfly") != std::string::npos) return ent.path().string();
        }
    } catch (...) {}
    return "";
}

// Canonicalize compact GSQ-RCO DFly2.1 v2 tensor names (`dfly-Q8_0.gguf` / `dfly-BF16.gguf`)
// to the standard AngelSlim DFly2.1 v2 names so both schemas share one runtime path.
inline std::string canonical_dfly21_name(const std::string& name) {
    if (name == "dfly_correction_hnorm.weight") return "dfly_logit_correction_hnorm.weight";
    if (name == "dfly_correction_enorm.weight") return "dfly_logit_correction_enorm.weight";
    if (name == "dfly_correction_gate.weight")  return "dfly_logit_correction_gate.weight";
    if (name == "dfly_correction_up.weight")    return "dfly_logit_correction_up.weight";
    if (name == "dfly_correction_down.weight")  return "dfly_logit_correction_down.weight";
    if (name == "dfly_correction_out.weight")   return "dfly_logit_correction_out.weight";
    if (name == "dfly_correction_scale.weight") return "dfly_logit_correction_slot_scale.weight";
    return name;
}

struct Dfly21HeaderInfo {
    bool compact_v2 = false;
    bool sample_from_anchor = true;
    bool conf_with_lc = true;
    int mask_id = 120009;
    int n_embd = 3072;
    int n_corr = 3072;
    int lc_rank = 128;
    int lc_slots = 7;
    int target_kv_layers[5] = {25, 29, 33, 37, 41};
};

// Parse and validate DFly2.1 GGUF metadata + required tensors for BOTH standard AngelSlim v2 and
// compact GSQ-RCO v2 (`dfly-Q8_0.gguf` / `dfly-BF16.gguf`, omitted shape-inferable KV keys, ARR[I32]/ARR[U32]).
inline bool parse_dfly21_gguf_meta(const GgufDoc& doc, Dfly21HeaderInfo& out, std::string& err) {
    out = Dfly21HeaderInfo{};
    const std::string arch = doc.str_or("general.architecture", "");
    const int64_t schema_ver = doc.i64_or("hy_v4_next_dfly.schema_version", 0);
    if (arch != "hy_v4_next_dfly" || schema_ver != 2) {
        err = "expected DFly2.1 GGUF (arch=hy_v4_next_dfly, schema_version=2), got arch=" + arch + " schema=" + std::to_string(schema_ver);
        return false;
    }
    if (doc.i64_or("hy_v4_next_dfly.block_count", 5) != 5) {
        err = "DFly2.1 block_count must be 5";
        return false;
    }
    out.n_embd = (int)doc.i64_or("hy_v4_next_dfly.embedding_length", 3072);
    out.mask_id = (int)doc.i64_or("tokenizer.ggml.mask_token_id", 120009);
    out.sample_from_anchor = doc.i64_or("hy_v4_next_dfly.sample_from_anchor", 1) != 0;
    out.compact_v2 = (doc.get_tensor("dfly_correction_out.weight") != nullptr &&
                      doc.get_tensor("dfly_logit_correction_out.weight") == nullptr);

    if (const GgufKV* tkv = doc.get_kv("hy_v4_next_dfly.target_kv_layers")) {
        if (tkv->arr_i64.size() != 5) {
            err = "DFly2.1 target_kv_layers must have 5 entries, got " + std::to_string(tkv->arr_i64.size());
            return false;
        }
        for (int d = 0; d < 5; ++d) {
            if (tkv->arr_i64[d] < 0) {
                err = "DFly2.1 target_kv_layers contains negative entry";
                return false;
            }
            out.target_kv_layers[d] = (int)tkv->arr_i64[d];
        }
    }

    auto find_canon = [&](const char* canon_name) -> const GgufTensor* {
        if (const GgufTensor* t = doc.get_tensor(canon_name)) return t;
        for (const auto& t : doc.tensors) {
            if (canonical_dfly21_name(t.name) == canon_name) return &t;
        }
        return nullptr;
    };

    const char* req[] = {
        "blk.0.attn_q_a.weight", "blk.0.attn_k_b.weight", "blk.0.attn_v_b.weight",
        "blk.4.ffn_down.weight", "output_norm.weight",
        "dfly_fusion_enorm.weight", "dfly_fusion_hnorm.weight", "dfly_fusion_eh.weight", "dfly_fusion_gate.weight",
        "dfly_logit_correction_hnorm.weight", "dfly_logit_correction_enorm.weight",
        "dfly_logit_correction_gate.weight", "dfly_logit_correction_up.weight",
        "dfly_logit_correction_down.weight", "dfly_logit_correction_out.weight",
        "dfly_logit_correction_slot_scale.weight",
        "dfly_confidence.weight", "dfly_confidence.bias",
    };
    for (const char* rn : req) {
        if (!find_canon(rn)) {
            err = std::string("DFly2.1 GGUF missing required tensor ") + rn;
            return false;
        }
    }

    int infer_lc_rank = 128;
    if (const GgufTensor* lco = find_canon("dfly_logit_correction_out.weight"); lco && lco->ndim >= 1 && lco->dims[0] > 0)
        infer_lc_rank = (int)lco->dims[0];
    else if (const GgufTensor* lcd = find_canon("dfly_logit_correction_down.weight"); lcd && lcd->ndim >= 2 && lcd->dims[1] > 0)
        infer_lc_rank = (int)lcd->dims[1];
    out.lc_rank = (int)doc.i64_or("hy_v4_next_dfly.logit_correction_rank", infer_lc_rank);
    if (out.lc_rank <= 0 || out.lc_rank > 256) {
        err = "unsupported DFly2.1 logit_correction_rank " + std::to_string(out.lc_rank);
        return false;
    }

    int infer_n_corr = out.n_embd;
    if (const GgufTensor* lcg = find_canon("dfly_logit_correction_gate.weight"); lcg && lcg->ndim >= 2 && lcg->dims[1] > 0)
        infer_n_corr = (int)lcg->dims[1];
    out.n_corr = (int)doc.i64_or("hy_v4_next_dfly.logit_correction_length", infer_n_corr);
    if (out.n_corr <= 0) {
        err = "unsupported DFly2.1 logit_correction_length " + std::to_string(out.n_corr);
        return false;
    }

    int infer_slots = 7;
    if (const GgufTensor* sc = find_canon("dfly_logit_correction_slot_scale.weight"); sc && sc->ndim >= 1 && sc->dims[0] > 0)
        infer_slots = (int)sc->dims[0];
    out.lc_slots = (int)doc.i64_or("hy_v4_next_dfly.logit_correction_num_slots", infer_slots);

    bool infer_conf_lc = true;
    if (const GgufTensor* cw = find_canon("dfly_confidence.weight"); cw && cw->ndim >= 1)
        infer_conf_lc = ((int)cw->dims[0] == out.n_embd + out.lc_rank);
    out.conf_with_lc = doc.i64_or("hy_v4_next_dfly.confidence_head_with_lc", infer_conf_lc ? 1 : 0) != 0;
    return true;
}

inline std::string find_companion_mmproj(const std::string& shard1_path) {
    try {
        auto dir = std::filesystem::path(shard1_path).parent_path();
        if (dir.empty()) dir = ".";
        const char* names[] = {
            "mmproj-Hy4.1-flash-bf16.gguf",
            "mmproj-Hy4.1-flash-f16.gguf",
            "mmproj-hy4.1-flash-bf16.gguf",
        };
        for (const char* nm : names) {
            auto p = dir / nm;
            if (std::filesystem::is_regular_file(p)) return p.string();
        }
        for (const auto& ent : std::filesystem::directory_iterator(dir)) {
            if (!ent.is_regular_file()) continue;
            const std::string fn = ent.path().filename().string();
            if (fn.rfind("mmproj", 0) == 0 && fn.size() > 5 && fn.substr(fn.size() - 5) == ".gguf")
                return ent.path().string();
        }
    } catch (...) {}
    return "";
}

// Descriptor of one GGUF trunk tensor to upload into `g.d_trunk`.
struct GgufTrunkCopy {
    std::string runner_name;
    std::string gguf_name;
    uint64_t file_off = 0;
    uint64_t src_bytes = 0;
    uint64_t dev_off = 0;
    uint64_t dst_bytes = 0;
    uint32_t src_gtype = 0;
    bool upcast_to_f32 = false;
    bool quantize_bf16_to_q8 = false;  // load-time BF16->Q8_0 trunk compression on tight discrete GPUs (< 20 GB)
    bool split_engram_kv = false;  // when true, also register key_projs.0..3 + value_proj logical views
    int engram_layer = -1;
};

// Eligible non-FP32-critical BF16 dense trunk projections for load-time Q8_0 compression on < 20 GB discrete GPUs.
// Explicitly EXCLUDES lm_head (output.weight), token_embd (host-mapped), router gate/bias, hc_*, sinks, indexer/key_compressor, and 1D norms.
inline bool is_gguf_trunk_q8_eligible(const std::string& gname) {
    if (gname.rfind("blk.", 0) != 0) return false;
    const size_t dot2 = gname.find('.', 4);
    if (dot2 == std::string::npos) return false;
    const std::string tail = gname.substr(dot2 + 1);
    return tail == "attn_q_a.weight" || tail == "attn_q_b.weight" ||
           tail == "attn_kv_a_mqa.weight" || tail == "attn_k_b.weight" || tail == "attn_v_b.weight" ||
           tail == "attn_gate.weight" || tail == "attn_output.weight" ||
           tail == "engram_kv.weight" ||
           tail == "ffn_gate.weight" || tail == "ffn_up.weight" || tail == "ffn_down.weight" ||
           tail == "ffn_routed_down.weight" || tail == "ffn_routed_up.weight" ||
           tail == "ffn_gate_shexp.weight" || tail == "ffn_up_shexp.weight" || tail == "ffn_down_shexp.weight";
}

inline bool populate_manifest_from_gguf(const GgufDoc& doc, Manifest& m,
                                        std::vector<GgufExpertLoc>& expert_locs,
                                        std::vector<GgufTrunkCopy>& trunk_copies,
                                        uint64_t& trunk_bytes_out,
                                        uint64_t& experts_bytes_out,
                                        bool& has_mtp_out,
                                        std::string& err,
                                        bool compress_bf16_trunk_q8 = false) {
    const std::string arch = doc.str_or("general.architecture");
    if (arch != "hy_v4_flash") {
        err = "expected GGUF general.architecture='hy_v4_flash', got '" + arch + "'";
        return false;
    }
    const std::string P = "hy_v4_flash.";
    Cfg& c = m.c;
    const int total_blocks = (int)doc.u64_or(P + "block_count", 43);
    const int default_mtp = (total_blocks > 42) ? (total_blocks - 42) : 0;
    const int n_mtp = (int)doc.u64_or(P + "nextn_predict_layers", (uint64_t)default_mtp);
    c.n_layers = total_blocks - n_mtp;
    has_mtp_out = (n_mtp > 0 && doc.get_tensor("blk." + std::to_string(c.n_layers) + ".nextn.eh_proj.weight") != nullptr);
    c.hidden = (int)doc.u64_or(P + "embedding_length", 3072);
    c.hc = (int)doc.u64_or(P + "hyper_connection.count", 4);
    c.vocab = (int)doc.u64_or(P + "vocab_size", 120832);
    if (const auto* te = doc.get_tensor("token_embd.weight")) {
        if (te->ndim >= 2) c.vocab = (int)te->dims[1];
    }
    c.rms_eps = (float)doc.f64_or(P + "attention.layer_norm_rms_epsilon", 1e-5);
    c.hc_eps = (float)doc.f64_or(P + "hyper_connection.epsilon", 1e-6);
    c.hc_mag = (float)doc.f64_or(P + "hyper_connection.magnitude", 2.0);
    c.q_lora = (int)doc.u64_or(P + "attention.q_lora_rank", 1024);
    c.kv_lora = (int)doc.u64_or(P + "attention.kv_lora_rank", 512);
    c.qk_head = (int)doc.u64_or(P + "attention.key_length_mla", 256);
    c.qk_rope = (int)doc.u64_or(P + "rope.dimension_count", 64);
    c.qk_nope = c.qk_head - c.qk_rope;
    c.v_head = (int)doc.u64_or(P + "attention.value_length_mla", 256);
    c.window = (int)doc.u64_or(P + "attention.sliding_window", 512);
    c.kpool = (int)doc.u64_or(P + "attention.indexer.kpool", 4);
    c.index_topk = (int)doc.u64_or(P + "attention.indexer.top_k", 2048);
    c.n_idx_head = (int)doc.u64_or(P + "attention.indexer.head_count", 16);
    c.idx_dim = (int)doc.u64_or(P + "attention.indexer.key_length", 128);
    c.routed_scale = (float)doc.f64_or(P + "expert_weights_scale", 3.998);
    c.n_experts = (int)doc.u64_or(P + "expert_count", 512);
    c.top_k = (int)doc.u64_or(P + "expert_used_count", 16);
    c.theta_sparse = doc.f64_or(P + "rope.freq_base", 1e7);
    c.theta_swa = doc.f64_or(P + "rope.freq_base_swa", 1e4);
    c.bos = (int)doc.i64_or("tokenizer.ggml.bos_token_id", 120000);
    c.eos = (int)doc.i64_or("tokenizer.ggml.eos_token_id", 120025);
    c.swiglu_limit = 10.0f;
    if (const auto* sc = doc.get_kv(P + "swiglu_clamp_exp")) {
        if (sc->vtype == GGUF_VT_ARRAY && !sc->arr_f64.empty()) c.swiglu_limit = (float)sc->arr_f64[0];
        else if (sc->is_num()) c.swiglu_limit = (float)sc->as_f64(10.0);
    }
    const auto* swa_pat = doc.get_kv(P + "attention.sliding_window_pattern");
    const auto* head_arr = doc.get_kv(P + "attention.head_count");
    if (!swa_pat || (int)swa_pat->arr_u64.size() < c.n_layers || !head_arr || (int)head_arr->arr_u64.size() < c.n_layers) {
        err = "missing sliding_window_pattern or head_count array in GGUF";
        return false;
    }
    c.is_swa.resize(c.n_layers);
    for (int i = 0; i < c.n_layers; ++i) {
        c.is_swa[i] = swa_pat->arr_u64[i] != 0 ? 1 : 0;
        if (c.is_swa[i]) c.heads_swa = (int)head_arr->arr_u64[i];
        else c.heads_sparse = (int)head_arr->arr_u64[i];
    }

    // Engram metadata
    EngramCfg& ec = m.e;
    ec.n_gram = (int)doc.u64_or(P + "ple.ngram_size", 3);
    ec.n_head = (int)doc.u64_or(P + "ple.heads_per_ngram", 8);
    ec.n_cols = (ec.n_gram - 1) * ec.n_head;
    ec.pad_id = (int)doc.i64_or(P + "engram.pad_token_id", 120002);
    if (const auto* pl = doc.get_kv(P + "ple.layers")) {
        ec.layers.clear();
        for (uint64_t v : pl->arr_u64) ec.layers.push_back((int)v);
        ec.n_mod = (int)ec.layers.size();
    }
    if (const auto* tm = doc.get_kv(P + "engram.token_map")) {
        ec.token_map = tm->arr_i64;
    }
    if (const auto* mu = doc.get_kv(P + "ple.layer_multipliers")) ec.mult = mu->arr_u64;
    if (const auto* pr = doc.get_kv(P + "ple.head_vocab_sizes")) ec.primes = pr->arr_u64;
    if (const auto* of = doc.get_kv(P + "ple.head_offsets")) ec.offs = of->arr_i64;
    m.chat_template = doc.str_or("tokenizer.chat_template");

    // Map trunk tensors
    m.T.clear();
    trunk_copies.clear();
    uint64_t cur_off = 0;
    auto align256 = [](uint64_t x) { return (x + 255ull) & ~255ull; };

    auto add_trunk = [&](const std::string& rname, const std::string& gname, bool require_f32, bool optional = false) -> bool {
        const GgufTensor* gt = doc.get_tensor(gname);
        if (!gt) {
            if (optional) return true;
            err = "missing GGUF tensor: " + gname;
            return false;
        }
        int fmt = gguf_type_to_hy4_fmt(gt->gtype);
        if (fmt < 0) {
            err = "unsupported GGUF type " + std::to_string(gt->gtype) + " on " + gname;
            return false;
        }
        bool upcast = false;
        bool q8_comp = false;
        uint64_t nelems = 1;
        for (uint32_t d = 0; d < gt->ndim; ++d) nelems *= gt->dims[d];
        uint64_t dst_bytes = gt->nbytes;
        if (require_f32 && gt->gtype != 0) {
            if (gt->gtype != 1 && gt->gtype != 30) {
                err = "expected F32/F16/BF16 for " + gname + ", got type " + std::to_string(gt->gtype);
                return false;
            }
            upcast = true;
            fmt = F_F32;
            dst_bytes = nelems * 4u;
        } else if (compress_bf16_trunk_q8 && !require_f32 && gt->gtype == 30 && gt->ndim >= 2 &&
                   (gt->dims[0] % 32u == 0) && is_gguf_trunk_q8_eligible(gname)) {
            q8_comp = true;
            fmt = GCPU_Q8_0;
            dst_bytes = (nelems / 32u) * 34u;
        }
        cur_off = align256(cur_off);
        TInfo ti;
        ti.name = rname;
        ti.fmt = fmt;
        ti.off = cur_off;
        ti.bytes = dst_bytes;
        // Convert GGUF dims (innermost first) to row-major shape [outer.., inner]
        ti.shape.resize(gt->ndim);
        for (uint32_t d = 0; d < gt->ndim; ++d) ti.shape[d] = (int64_t)gt->dims[gt->ndim - 1 - d];
        m.T[rname] = ti;

        GgufTrunkCopy cp;
        cp.runner_name = rname;
        cp.gguf_name = gname;
        cp.file_off = gt->abs_off;
        cp.src_bytes = gt->nbytes;
        cp.dev_off = cur_off;
        cp.dst_bytes = dst_bytes;
        cp.src_gtype = gt->gtype;
        cp.upcast_to_f32 = upcast;
        cp.quantize_bf16_to_q8 = q8_comp;
        trunk_copies.push_back(std::move(cp));
        cur_off += dst_bytes;
        return true;
    };

    // Place model.embed_tokens.weight FIRST (4 KiB aligned) so host-mapped embed_tokens shift works identically to .strata!
    if (!add_trunk("model.embed_tokens.weight", "token_embd.weight", false)) return false;
    cur_off = (cur_off + 4095ull) & ~4095ull;
    if (!add_trunk("lm_head.weight", "output.weight", false)) return false;
    if (!add_trunk("model.norm.weight", "output_norm.weight", true)) return false;
    if (!add_trunk("model.hc_head.hc_head_fn", "output_hc_fn.weight", true)) return false;
    if (!add_trunk("model.hc_head.hc_head_scale", "output_hc_scale.weight", true)) return false;
    if (!add_trunk("model.hc_head.hc_head_base", "output_hc_base.weight", true)) return false;

    for (int il = 0; il < c.n_layers; ++il) {
        const std::string b = "blk." + std::to_string(il) + ".";
        const std::string L = "model.layers." + std::to_string(il) + ".";
        // iHC
        if (!add_trunk(L + "hc_attn_layer.hc_pre.hc_fn",    b + "hc_attn_fn.weight",    true)) return false;
        if (!add_trunk(L + "hc_attn_layer.hc_pre.hc_scale", b + "hc_attn_scale.weight", true)) return false;
        if (!add_trunk(L + "hc_attn_layer.hc_pre.hc_base",  b + "hc_attn_base.weight",  true)) return false;
        if (!add_trunk(L + "hc_mlp_layer.hc_pre.hc_fn",     b + "hc_ffn_fn.weight",     true)) return false;
        if (!add_trunk(L + "hc_mlp_layer.hc_pre.hc_scale",  b + "hc_ffn_scale.weight",  true)) return false;
        if (!add_trunk(L + "hc_mlp_layer.hc_pre.hc_base",   b + "hc_ffn_base.weight",   true)) return false;
        // Attention
        if (!add_trunk(L + "input_layernorm.weight",              b + "attn_norm.weight",          true))  return false;
        if (!add_trunk(L + "self_attn.q_a_proj.weight",           b + "attn_q_a.weight",           false)) return false;
        if (!add_trunk(L + "self_attn.q_a_layernorm.weight",      b + "attn_q_a_norm.weight",      true))  return false;
        if (!add_trunk(L + "self_attn.q_b_proj.weight",           b + "attn_q_b.weight",           false)) return false;
        if (!add_trunk(L + "self_attn.kv_a_proj_with_mqa.weight", b + "attn_kv_a_mqa.weight",      false)) return false;
        if (!add_trunk(L + "self_attn.kv_a_layernorm.weight",     b + "attn_kv_a_norm.weight",     true))  return false;
        if (!add_trunk(L + "self_attn.attn_k_b.weight",           b + "attn_k_b.weight",           false)) return false;
        if (!add_trunk(L + "self_attn.attn_v_b.weight",           b + "attn_v_b.weight",           false)) return false;
        if (!add_trunk(L + "self_attn.learnable_sink_param",      b + "attn_sinks.weight",         true))  return false;
        if (!add_trunk(L + "self_attn.linear_gate.weight",        b + "attn_gate.weight",          false)) return false;
        if (!add_trunk(L + "self_attn.o_proj.weight",             b + "attn_output.weight",        false)) return false;
        if (!add_trunk(L + "self_attn.post_proj_norm.weight",     b + "post_attention_norm.weight",true))  return false;
        // Indexer (sparse layers)
        if (!c.is_swa[il]) {
            const std::string ix = L + "self_attn.compressed_indexer.";
            if (!add_trunk(ix + "token_key_projection.weight",   b + "indexer.attn_k.weight",          false)) return false;
            if (!add_trunk(ix + "token_key_norm.weight",         b + "indexer.k_norm.weight",          true))  return false;
            if (!add_trunk(ix + "key_value_projection.weight",   b + "indexer_compressor_value.weight",false)) return false;
            if (!add_trunk(ix + "key_gate_projection.weight",    b + "indexer_compressor_gate.weight", false)) return false;
            if (!add_trunk(ix + "intra_group_ape",               b + "indexer_compressor_ape.weight",  true))  return false;
            if (!add_trunk(ix + "key_norm.weight",               b + "indexer_compressor_norm.weight", true))  return false;
            if (!add_trunk(ix + "query_projection.weight",       b + "indexer.attn_q_b.weight",        false)) return false;
            if (!add_trunk(ix + "head_weight_projection.weight", b + "indexer.proj.weight",            false)) return false;
        }
        // Engram layer (when present)
        if (doc.get_tensor(b + "engram_kv.weight")) {
            const std::string ep = L + "engram_layer.";
            if (!add_trunk(ep + "engram_lookup_norm.weight", b + "engram_lookup_norm.weight", true)) return false;
            if (!add_trunk(ep + "engram_kv.weight",          b + "engram_kv.weight",          false)) return false;
            if (!add_trunk(ep + "engram_kv_b.weight",        b + "engram_kv_b.weight",        true)) return false;
            if (!add_trunk(ep + "engram_gate.weight",        b + "engram_gate.weight",        true)) return false;
            if (!add_trunk(ep + "unified_pre_gamma",         b + "engram_pre_gamma.weight",   true)) return false;
            if (!add_trunk(ep + "engram_hc_scale.weight",    b + "engram_hc_scale.weight",    true)) return false;
            // Register 5 logical sub-views of engram_kv.weight ([15360, 1536] = 5 x [3072, 1536])
            const TInfo ekv = m.T.at(ep + "engram_kv.weight");
            const uint64_t slice_bytes = ekv.bytes / 5u;
            for (int j = 0; j < 5; ++j) {
                TInfo sub = ekv;
                sub.name = (j < 4) ? (ep + "key_projs." + std::to_string(j) + ".weight") : (ep + "value_proj.weight");
                sub.shape = {(int64_t)c.hidden, ekv.cols()};
                sub.off = ekv.off + (uint64_t)j * slice_bytes;
                sub.bytes = slice_bytes;
                m.T[sub.name] = std::move(sub);
            }
        }
        // FFN / MoE trunk
        if (!add_trunk(L + "post_attention_layernorm.weight", b + "ffn_norm.weight", true)) return false;
        if (il == 0) {
            if (!add_trunk(L + "mlp.gate_proj.weight",     b + "ffn_gate.weight",     false)) return false;
            if (!add_trunk(L + "mlp.up_proj.weight",       b + "ffn_up.weight",       false)) return false;
            if (!add_trunk(L + "mlp.down_proj.weight",     b + "ffn_down.weight",     false)) return false;
            if (!add_trunk(L + "mlp.post_fc2_norm.weight", b + "post_ffw_norm.weight",true))  return false;
        } else {
            if (!add_trunk(L + "mlp.gate.weight",                    b + "ffn_gate_inp.weight",     true))  return false;
            if (!add_trunk(L + "mlp.gate.e_score_correction_bias",   b + "exp_probs_b.bias",        true))  return false;
            if (!add_trunk(L + "mlp.routed_expert_down_proj.weight", b + "ffn_routed_down.weight",  false)) return false;
            if (!add_trunk(L + "mlp.routed_expert_up_proj.weight",   b + "ffn_routed_up.weight",    false)) return false;
            if (!add_trunk(L + "mlp.shared_experts.gate_proj.weight",b + "ffn_gate_shexp.weight",   false)) return false;
            if (!add_trunk(L + "mlp.shared_experts.up_proj.weight",  b + "ffn_up_shexp.weight",     false)) return false;
            if (!add_trunk(L + "mlp.shared_experts.down_proj.weight",b + "ffn_down_shexp.weight",   false)) return false;
            if (!add_trunk(L + "mlp.combine_output_norm.weight",     b + "post_ffw_norm.weight",    true))  return false;
        }
    }
    trunk_bytes_out = (cur_off + 4095ull) & ~4095ull;

    // Build GgufExpertLoc[41 * 512]
    const int n_moe = c.n_layers - 1;
    expert_locs.assign((size_t)n_moe * c.n_experts, GgufExpertLoc{});
    experts_bytes_out = 0;
    for (int ml = 0; ml < n_moe; ++ml) {
        const std::string b = "blk." + std::to_string(ml + 1) + ".";
        const GgufTensor* tg = doc.get_tensor(b + "ffn_gate_exps.weight");
        const GgufTensor* tu = doc.get_tensor(b + "ffn_up_exps.weight");
        const GgufTensor* td = doc.get_tensor(b + "ffn_down_exps.weight");
        if (!tg || !tu || !td) {
            err = "missing MoE expert 3D tensors in " + b;
            return false;
        }
        const int gfmt = gguf_type_to_hy4_fmt(tg->gtype);
        const int ufmt = gguf_type_to_hy4_fmt(tu->gtype);
        const int dfmt = gguf_type_to_hy4_fmt(td->gtype);
        if (gfmt < 0 || ufmt < 0 || dfmt < 0) {
            err = "unsupported GGUF expert quant type in " + b +
                  " (gate=" + std::to_string(tg->gtype) + ", up=" + std::to_string(tu->gtype) +
                  ", down=" + std::to_string(td->gtype) + ")";
            return false;
        }
        const uint64_t g_eb = tg->nbytes / (uint64_t)c.n_experts;
        const uint64_t u_eb = tu->nbytes / (uint64_t)c.n_experts;
        const uint64_t d_eb = td->nbytes / (uint64_t)c.n_experts;
        for (int e = 0; e < c.n_experts; ++e) {
            GgufExpertLoc& loc = expert_locs[(size_t)ml * c.n_experts + e];
            loc.gate_off   = tg->abs_off + (uint64_t)e * g_eb;
            loc.up_off     = tu->abs_off + (uint64_t)e * u_eb;
            loc.down_off   = td->abs_off + (uint64_t)e * d_eb;
            loc.gate_bytes = (uint32_t)g_eb;
            loc.up_bytes   = (uint32_t)u_eb;
            loc.down_bytes = (uint32_t)d_eb;
            loc.gu_code    = (uint8_t)gfmt;
            loc.dn_code    = (uint8_t)dfmt;
            loc.up_code    = (uint8_t)ufmt;
            experts_bytes_out += ((uint64_t)(loc.gate_bytes + loc.up_bytes + loc.down_bytes) + 4095ull) & ~4095ull;
        }
    }
    return true;
}

inline bool probe_gguf_sizes(const std::string& path, uint64_t& trunk_bytes, uint64_t& experts_bytes, bool compress_bf16_trunk_q8 = false) {
    GgufDoc doc;
    std::string err;
    if (!parse_gguf_file(path, doc, err, false)) return false;
    Manifest m;
    std::vector<GgufExpertLoc> locs;
    std::vector<GgufTrunkCopy> copies;
    bool has_mtp = false;
    return populate_manifest_from_gguf(doc, m, locs, copies, trunk_bytes, experts_bytes, has_mtp, err, compress_bf16_trunk_q8);
}

}  // namespace hy4
