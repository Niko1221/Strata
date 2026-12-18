// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Strata Contributors

#include "lora_adapter.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>
#include <unordered_map>

namespace strata::custom_moe {

namespace {

constexpr uint32_t kGgufTypeF32  = 0;
constexpr uint32_t kGgufTypeF16  = 1;
constexpr uint32_t kGgufTypeBF16 = 30;

constexpr uint32_t kMetaU8    = 0;
constexpr uint32_t kMetaI8    = 1;
constexpr uint32_t kMetaU16   = 2;
constexpr uint32_t kMetaI16   = 3;
constexpr uint32_t kMetaU32   = 4;
constexpr uint32_t kMetaI32   = 5;
constexpr uint32_t kMetaF32   = 6;
constexpr uint32_t kMetaBool  = 7;
constexpr uint32_t kMetaStr   = 8;
constexpr uint32_t kMetaArr   = 9;
constexpr uint32_t kMetaU64   = 10;
constexpr uint32_t kMetaI64   = 11;
constexpr uint32_t kMetaF64   = 12;

size_t scalar_size(uint32_t t) noexcept {
    switch (t) {
        case kMetaU8: case kMetaI8: case kMetaBool: return 1;
        case kMetaU16: case kMetaI16: return 2;
        case kMetaU32: case kMetaI32: case kMetaF32: return 4;
        case kMetaU64: case kMetaI64: case kMetaF64: return 8;
        default: return 0;
    }
}

float f16_to_f32(uint16_t h) noexcept {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t frac = h & 0x03FFu;
    uint32_t bits = 0;
    if (exp == 0) {
        if (frac == 0) {
            bits = sign;
        } else {
            exp = 127 - 14;
            while ((frac & 0x0400u) == 0) {
                frac <<= 1;
                --exp;
            }
            frac &= 0x03FFu;
            bits = sign | (exp << 23) | (frac << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (frac << 13);
    } else {
        bits = sign | ((exp + (127 - 15)) << 23) | (frac << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

float bf16_to_f32(uint16_t b) noexcept {
    const uint32_t bits = static_cast<uint32_t>(b) << 16;
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

bool read_bytes(std::ifstream& f, void* dst, size_t n) {
    return static_cast<bool>(f.read(reinterpret_cast<char*>(dst), static_cast<std::streamsize>(n)));
}

bool read_u32(std::ifstream& f, uint32_t& out) { return read_bytes(f, &out, 4); }
bool read_u64(std::ifstream& f, uint64_t& out) { return read_bytes(f, &out, 8); }
bool read_f32(std::ifstream& f, float& out)    { return read_bytes(f, &out, 4); }

bool read_str(std::ifstream& f, std::string& out) {
    uint64_t len = 0;
    if (!read_u64(f, len) || len > (1u << 20)) return false;
    out.resize(static_cast<size_t>(len));
    return len == 0 || read_bytes(f, out.data(), static_cast<size_t>(len));
}

bool skip_meta_value(std::ifstream& f, uint32_t vtype) {
    if (vtype == kMetaStr) {
        uint64_t len = 0;
        if (!read_u64(f, len) || len > (1u << 24)) return false;
        f.seekg(static_cast<std::streamoff>(len), std::ios::cur);
        return static_cast<bool>(f);
    }
    if (vtype == kMetaArr) {
        uint32_t et = 0;
        uint64_t cnt = 0;
        if (!read_u32(f, et) || !read_u64(f, cnt) || cnt > 1000000u) return false;
        if (et == kMetaStr) {
            for (uint64_t i = 0; i < cnt; ++i) {
                if (!skip_meta_value(f, kMetaStr)) return false;
            }
            return true;
        }
        const size_t sz = scalar_size(et);
        if (sz == 0) return false;
        f.seekg(static_cast<std::streamoff>(cnt * sz), std::ios::cur);
        return static_cast<bool>(f);
    }
    const size_t sz = scalar_size(vtype);
    if (sz == 0) return false;
    f.seekg(static_cast<std::streamoff>(sz), std::ios::cur);
    return static_cast<bool>(f);
}

struct RawTensorInfo {
    std::string name;
    std::vector<uint64_t> dims;
    uint32_t type_id = 0;
    uint64_t offset  = 0;
};

bool is_expert_name(const std::string& name) {
    return name.find("_exps") != std::string::npos || name.find(".experts.") != std::string::npos;
}

bool decode_tensor_f32(std::ifstream& f, uint64_t data_start, const RawTensorInfo& info,
                       std::vector<float>& out, std::string& err) {
    uint64_t elems = 1;
    for (uint64_t d : info.dims) {
        if (d == 0 || elems > (std::numeric_limits<uint64_t>::max() / d)) {
            err = "LoRA tensor shape overflow: " + info.name;
            return false;
        }
        elems *= d;
    }
    out.resize(static_cast<size_t>(elems));
    f.seekg(static_cast<std::streamoff>(data_start + info.offset), std::ios::beg);
    if (!f) {
        err = "LoRA seek failed for tensor: " + info.name;
        return false;
    }
    if (info.type_id == kGgufTypeF32) {
        if (!read_bytes(f, out.data(), static_cast<size_t>(elems) * 4u)) {
            err = "LoRA F32 read failed: " + info.name;
            return false;
        }
        return true;
    }
    if (info.type_id == kGgufTypeF16 || info.type_id == kGgufTypeBF16) {
        std::vector<uint16_t> raw(static_cast<size_t>(elems));
        if (!read_bytes(f, raw.data(), raw.size() * 2u)) {
            err = "LoRA F16/BF16 read failed: " + info.name;
            return false;
        }
        for (size_t i = 0; i < raw.size(); ++i) {
            out[i] = (info.type_id == kGgufTypeF16) ? f16_to_f32(raw[i]) : bf16_to_f32(raw[i]);
        }
        return true;
    }
    err = "Unsupported LoRA tensor quantization type " + std::to_string(info.type_id) + " for " + info.name;
    return false;
}

void apply_low_rank_slice(const float* a_slice, const float* b_slice,
                          uint32_t in_dim, uint32_t out_dim, uint32_t rank,
                          float coeff,
                          const float* x, float* y,
                          std::vector<float>& scratch) {
    if (rank == 0 || coeff == 0.0f) return;
    scratch.resize(rank);
    for (uint32_t r = 0; r < rank; ++r) {
        const float* a_row = a_slice + static_cast<size_t>(r) * in_dim;
        float acc = 0.0f;
        for (uint32_t i = 0; i < in_dim; ++i) {
            acc += a_row[i] * x[i];
        }
        scratch[r] = acc * coeff;
    }
    for (uint32_t o = 0; o < out_dim; ++o) {
        const float* b_row = b_slice + static_cast<size_t>(o) * rank;
        float acc = 0.0f;
        for (uint32_t r = 0; r < rank; ++r) {
            acc += b_row[r] * scratch[r];
        }
        y[o] += acc;
    }
}

}  // namespace

void LoraAdapter::add_pair(const std::string& target_tensor, LoraMatrixPair pair) {
    const size_t bytes = (pair.a.size() + pair.b.size()) * sizeof(float);
    if (pair.is_expert) {
        expert_bytes_ += bytes;
    } else {
        dense_bytes_ += bytes;
    }
    pairs_[target_tensor] = std::move(pair);
}

bool LoraAdapter::load_gguf(const std::string& path, float scale, std::string& err) {
    pairs_.clear();
    dense_bytes_ = 0;
    expert_bytes_ = 0;
    path_ = path;
    scale_ = scale;
    default_alpha_ = 0.0f;

    std::ifstream f(path, std::ios::binary);
    if (!f) {
        err = "Cannot open LoRA GGUF: " + path;
        return false;
    }
    char magic[4] = {};
    if (!read_bytes(f, magic, 4) || std::memcmp(magic, "GGUF", 4) != 0) {
        err = "Not a GGUF file: " + path;
        return false;
    }
    uint32_t version = 0;
    uint64_t n_tensors = 0, n_kv = 0;
    if (!read_u32(f, version) || !read_u64(f, n_tensors) || !read_u64(f, n_kv)) {
        err = "Truncated LoRA GGUF header: " + path;
        return false;
    }
    if (version != 3) {
        err = "LoRA loader requires GGUF v3";
        return false;
    }

    uint64_t alignment = 32;
    std::string general_type;
    std::string adapter_type;
    for (uint64_t i = 0; i < n_kv; ++i) {
        std::string key;
        uint32_t vtype = 0;
        if (!read_str(f, key) || !read_u32(f, vtype)) {
            err = "Malformed LoRA GGUF metadata";
            return false;
        }
        if (key == "general.architecture" && vtype == kMetaStr) {
            if (!read_str(f, arch_)) return false;
        } else if (key == "general.type" && vtype == kMetaStr) {
            if (!read_str(f, general_type)) return false;
        } else if (key == "adapter.type" && vtype == kMetaStr) {
            if (!read_str(f, adapter_type)) return false;
        } else if (key == "adapter.lora.alpha" && vtype == kMetaF32) {
            if (!read_f32(f, default_alpha_)) return false;
        } else if (key == "general.alignment" && vtype == kMetaU32) {
            uint32_t a = 32;
            if (!read_u32(f, a)) return false;
            if (a >= 1 && (a & (a - 1)) == 0) alignment = a;
        } else {
            if (!skip_meta_value(f, vtype)) {
                err = "Failed skipping LoRA GGUF metadata key: " + key;
                return false;
            }
        }
    }

    if (!general_type.empty() && general_type != "adapter") {
        err = "GGUF general.type is '" + general_type + "', expected 'adapter'";
        return false;
    }
    if (!adapter_type.empty() && adapter_type != "lora") {
        err = "GGUF adapter.type is '" + adapter_type + "', expected 'lora'";
        return false;
    }

    std::vector<RawTensorInfo> infos;
    infos.reserve(static_cast<size_t>(n_tensors));
    for (uint64_t i = 0; i < n_tensors; ++i) {
        RawTensorInfo ti;
        uint32_t ndims = 0;
        if (!read_str(f, ti.name) || !read_u32(f, ndims) || ndims < 2 || ndims > 4) {
            err = "Invalid LoRA tensor entry";
            return false;
        }
        ti.dims.resize(ndims);
        for (uint32_t d = 0; d < ndims; ++d) {
            if (!read_u64(f, ti.dims[d])) {
                err = "Truncated LoRA tensor dims";
                return false;
            }
        }
        if (!read_u32(f, ti.type_id) || !read_u64(f, ti.offset)) {
            err = "Truncated LoRA tensor descriptor";
            return false;
        }
        infos.push_back(std::move(ti));
    }

    const uint64_t header_end = static_cast<uint64_t>(f.tellg());
    const uint64_t data_start = ((header_end + alignment - 1u) / alignment) * alignment;

    std::unordered_map<std::string, RawTensorInfo> a_map;
    std::unordered_map<std::string, RawTensorInfo> b_map;
    for (const auto& ti : infos) {
        constexpr const char* kSfxA = ".lora_a";
        constexpr const char* kSfxB = ".lora_b";
        if (ti.name.size() > 7 && ti.name.compare(ti.name.size() - 7, 7, kSfxA) == 0) {
            a_map[ti.name.substr(0, ti.name.size() - 7)] = ti;
        } else if (ti.name.size() > 7 && ti.name.compare(ti.name.size() - 7, 7, kSfxB) == 0) {
            b_map[ti.name.substr(0, ti.name.size() - 7)] = ti;
        }
    }

    for (const auto& [base, ta] : a_map) {
        auto it_b = b_map.find(base);
        if (it_b == b_map.end()) continue;
        const RawTensorInfo& tb = it_b->second;

        // GGUF ne[0] is fastest-varying (columns):
        //   dense:  lora_a = [in_dim, rank],             lora_b = [rank, out_dim]
        //   expert: lora_a = [in_dim, rank, n_experts],  lora_b = [rank, out_dim, n_experts]
        LoraMatrixPair pair;
        pair.in_dim  = static_cast<uint32_t>(ta.dims[0]);
        pair.rank    = static_cast<uint32_t>(ta.dims[1]);
        pair.out_dim = static_cast<uint32_t>(tb.dims[1]);
        if (static_cast<uint32_t>(tb.dims[0]) != pair.rank) {
            err = "LoRA rank mismatch between lora_a and lora_b for " + base;
            return false;
        }
        pair.n_experts = (ta.dims.size() >= 3) ? static_cast<uint32_t>(ta.dims[2]) : 1u;
        pair.is_expert = is_expert_name(base) || pair.n_experts > 1u;
        pair.alpha = (default_alpha_ > 0.0f) ? default_alpha_ : static_cast<float>(pair.rank);

        if (!decode_tensor_f32(f, data_start, ta, pair.a, err)) return false;
        if (!decode_tensor_f32(f, data_start, tb, pair.b, err)) return false;
        add_pair(base, std::move(pair));
    }

    return true;
}

void LoraAdapter::apply_dense(const std::string& target_tensor,
                              const float* x, uint32_t in_dim,
                              float* y, uint32_t out_dim,
                              std::vector<float>& scratch) const {
    auto it = pairs_.find(target_tensor);
    if (it == pairs_.end()) return;
    const LoraMatrixPair& p = it->second;
    if (p.in_dim != in_dim || p.out_dim != out_dim || p.rank == 0) return;
    const float coeff = scale_ * (p.alpha / static_cast<float>(p.rank));
    apply_low_rank_slice(p.a.data(), p.b.data(), in_dim, out_dim, p.rank, coeff, x, y, scratch);
}

void LoraAdapter::apply_expert(const std::string& target_tensor,
                               uint32_t expert_id,
                               const float* x, uint32_t in_dim,
                               float* y, uint32_t out_dim,
                               std::vector<float>& scratch) const {
    auto it = pairs_.find(target_tensor);
    if (it == pairs_.end()) return;
    const LoraMatrixPair& p = it->second;
    if (p.in_dim != in_dim || p.out_dim != out_dim || p.rank == 0 || expert_id >= p.n_experts) return;
    const size_t a_stride = static_cast<size_t>(p.rank) * in_dim;
    const size_t b_stride = static_cast<size_t>(p.out_dim) * p.rank;
    const float coeff = scale_ * (p.alpha / static_cast<float>(p.rank));
    apply_low_rank_slice(p.a.data() + expert_id * a_stride,
                         p.b.data() + expert_id * b_stride,
                         in_dim, out_dim, p.rank, coeff, x, y, scratch);
}

bool LoraStack::add_gguf(const std::string& path, float scale, std::string& err) {
    LoraAdapter adapter;
    if (!adapter.load_gguf(path, scale, err)) return false;
    adapters_.push_back(std::move(adapter));
    return true;
}

void LoraStack::add_adapter(LoraAdapter adapter) {
    adapters_.push_back(std::move(adapter));
}

size_t LoraStack::total_dense_bytes() const noexcept {
    size_t sum = 0;
    for (const auto& a : adapters_) sum += a.dense_bytes();
    return sum;
}

size_t LoraStack::total_expert_bytes() const noexcept {
    size_t sum = 0;
    for (const auto& a : adapters_) sum += a.expert_bytes();
    return sum;
}

void LoraStack::apply_dense(const std::string& target_tensor,
                            const float* x, uint32_t in_dim,
                            float* y, uint32_t out_dim,
                            std::vector<float>& scratch) const {
    for (const auto& a : adapters_) {
        a.apply_dense(target_tensor, x, in_dim, y, out_dim, scratch);
    }
}

void LoraStack::apply_expert(const std::string& target_tensor,
                             uint32_t expert_id,
                             const float* x, uint32_t in_dim,
                             float* y, uint32_t out_dim,
                             std::vector<float>& scratch) const {
    for (const auto& a : adapters_) {
        a.apply_expert(target_tensor, expert_id, x, in_dim, y, out_dim, scratch);
    }
}

bool parse_lora_spec(const std::string& spec, std::string& out_path, float& out_scale, std::string& err) {
    if (spec.empty()) {
        err = "Empty --lora specification";
        return false;
    }
    // Find last ':' that is not a Windows drive separator (index 1 like C:\...)
    const size_t colon = spec.rfind(':');
    if (colon != std::string::npos && colon > 1) {
        const std::string tail = spec.substr(colon + 1);
        char* endp = nullptr;
        const float parsed = std::strtof(tail.c_str(), &endp);
        if (endp && *endp == '\0' && std::isfinite(parsed) && parsed >= 0.0f && parsed <= 4.0f) {
            out_path = spec.substr(0, colon);
            out_scale = parsed;
            return !out_path.empty();
        }
    }
    out_path = spec;
    out_scale = 1.0f;
    return true;
}

}  // namespace strata::custom_moe
