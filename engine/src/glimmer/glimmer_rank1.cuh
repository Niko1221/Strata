#pragma once
// engine/src/glimmer/glimmer_rank1.cuh
// Cleanroom MIT inline rank-1 adapter hook: y[t, :] += scale * dot(x_eff[t, :], v) * u[:]
// Designed for zero-training rank-1 weight-space edits (W' = W + scale * u * v^T) on
// Muse-Glimmer self_attn.gate_proj and self_attn.o_proj without dequantizing or mutating
// packed target weights. 100% CUDA Graph / cond_loop capturable.

#include <cuda_runtime.h>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace strata::glimmer::rank1 {

struct Rank1Op {
    float* d_v = nullptr;  // [K] = lora_A row (input projection vector)
    float* d_u = nullptr;  // [N] = lora_B col (output injection vector)
    int K = 0;
    int N = 0;
    int dev = 0;
    float scale = 0.0f;    // (lora_alpha / r) * user_scale

    bool active() const noexcept {
        return d_v != nullptr && d_u != nullptr && scale != 0.0f;
    }
};

struct LayerRank1 {
    Rank1Op wgate; // self_attn.gate_proj (x: [T, H], y: [T, q_dim])
    Rank1Op wo;    // self_attn.o_proj    (x: [T, q_dim], y: [T, H])
};

struct Rank1Bank {
    std::vector<LayerRank1> layers;
    int num_sites = 0;
    size_t vram_bytes = 0;
    float base_alpha_over_r = 1.0f;
    float user_scale = 1.0f;

    bool has_wgate(int l) const noexcept {
        return l >= 0 && l < static_cast<int>(layers.size()) && layers[l].wgate.active();
    }
    bool has_wo(int l) const noexcept {
        return l >= 0 && l < static_cast<int>(layers.size()) && layers[l].wo.active();
    }
    const Rank1Op& wgate(int l) const noexcept { return layers[l].wgate; }
    const Rank1Op& wo(int l) const noexcept { return layers[l].wo; }

    void free_all() noexcept {
        int prev_dev = 0;
        const bool had_dev = (cudaGetDevice(&prev_dev) == cudaSuccess);
        auto release_op = [](Rank1Op& op) {
            if (op.d_v || op.d_u) {
                cudaSetDevice(op.dev);
                if (op.d_v) { cudaFree(op.d_v); op.d_v = nullptr; }
                if (op.d_u) { cudaFree(op.d_u); op.d_u = nullptr; }
            }
            op.K = 0;
            op.N = 0;
            op.scale = 0.0f;
        };
        for (auto& lr : layers) {
            release_op(lr.wgate);
            release_op(lr.wo);
        }
        layers.clear();
        num_sites = 0;
        vram_bytes = 0;
        if (had_dev) cudaSetDevice(prev_dev);
    }

    ~Rank1Bank() { free_all(); }
    Rank1Bank() = default;
    Rank1Bank(const Rank1Bank&) = delete;
    Rank1Bank& operator=(const Rank1Bank&) = delete;
};

namespace detail {

inline void skip_ws(const std::string& s, size_t& i) {
    while (i < s.size() && (s[i] == ' ' || s[i] == '\t' || s[i] == '\r' || s[i] == '\n')) ++i;
}

inline std::string parse_json_str(const std::string& s, size_t& i) {
    skip_ws(s, i);
    if (i >= s.size() || s[i] != '"') {
        throw std::runtime_error("rank1 json: expected '\"'");
    }
    ++i;
    std::string out;
    while (i < s.size() && s[i] != '"') {
        if (s[i] == '\\' && i + 1 < s.size()) {
            ++i;
            const char c = s[i];
            if (c == '"' || c == '\\' || c == '/') out.push_back(c);
            else if (c == 'n') out.push_back('\n');
            else if (c == 'r') out.push_back('\r');
            else if (c == 't') out.push_back('\t');
            else if (c == 'b') out.push_back('\b');
            else if (c == 'f') out.push_back('\f');
            else if (c == 'u' && i + 4 < s.size()) { i += 4; out.push_back('?'); }
            else out.push_back(c);
        } else {
            out.push_back(s[i]);
        }
        ++i;
    }
    if (i >= s.size() || s[i] != '"') {
        throw std::runtime_error("rank1 json: unterminated string");
    }
    ++i;
    return out;
}

inline void skip_json_value(const std::string& s, size_t& i) {
    skip_ws(s, i);
    if (i >= s.size()) throw std::runtime_error("rank1 json: unexpected eof");
    const char c = s[i];
    if (c == '"') {
        (void)parse_json_str(s, i);
    } else if (c == '{') {
        ++i;
        skip_ws(s, i);
        if (i < s.size() && s[i] == '}') { ++i; return; }
        for (;;) {
            (void)parse_json_str(s, i);
            skip_ws(s, i);
            if (i >= s.size() || s[i] != ':') throw std::runtime_error("rank1 json: expected ':'");
            ++i;
            skip_json_value(s, i);
            skip_ws(s, i);
            if (i >= s.size()) throw std::runtime_error("rank1 json: unterminated object");
            if (s[i] == '}') { ++i; return; }
            if (s[i] != ',') throw std::runtime_error("rank1 json: expected ','");
            ++i;
        }
    } else if (c == '[') {
        ++i;
        skip_ws(s, i);
        if (i < s.size() && s[i] == ']') { ++i; return; }
        for (;;) {
            skip_json_value(s, i);
            skip_ws(s, i);
            if (i >= s.size()) throw std::runtime_error("rank1 json: unterminated array");
            if (s[i] == ']') { ++i; return; }
            if (s[i] != ',') throw std::runtime_error("rank1 json: expected ','");
            ++i;
        }
    } else {
        while (i < s.size() && s[i] != ',' && s[i] != '}' && s[i] != ']' &&
               s[i] != ' ' && s[i] != '\t' && s[i] != '\r' && s[i] != '\n') {
            ++i;
        }
    }
}

inline int64_t parse_json_i64(const std::string& s, size_t& i) {
    skip_ws(s, i);
    const size_t start = i;
    if (i < s.size() && s[i] == '-') ++i;
    while (i < s.size() && std::isdigit(static_cast<unsigned char>(s[i]))) ++i;
    if (i == start) throw std::runtime_error("rank1 json: expected integer");
    return std::stoll(s.substr(start, i - start));
}

inline double parse_json_num(const std::string& s, size_t& i) {
    skip_ws(s, i);
    const size_t start = i;
    while (i < s.size() && (std::isdigit(static_cast<unsigned char>(s[i])) ||
           s[i] == '-' || s[i] == '+' || s[i] == '.' || s[i] == 'e' || s[i] == 'E')) {
        ++i;
    }
    if (i == start) throw std::runtime_error("rank1 json: expected number");
    return std::stod(s.substr(start, i - start));
}

struct TensorMeta {
    std::string dtype;
    std::vector<int64_t> shape;
    uint64_t begin = 0;
    uint64_t end = 0;
};

inline std::map<std::string, TensorMeta> parse_safetensors_header(const std::string& hdr) {
    std::map<std::string, TensorMeta> out;
    size_t i = 0;
    skip_ws(hdr, i);
    if (i >= hdr.size() || hdr[i] != '{') throw std::runtime_error("rank1 safetensors: header not object");
    ++i;
    skip_ws(hdr, i);
    if (i < hdr.size() && hdr[i] == '}') return out;
    for (;;) {
        const std::string key = parse_json_str(hdr, i);
        skip_ws(hdr, i);
        if (i >= hdr.size() || hdr[i] != ':') throw std::runtime_error("rank1 safetensors: expected ':'");
        ++i;
        if (key == "__metadata__") {
            skip_json_value(hdr, i);
        } else {
            TensorMeta meta;
            skip_ws(hdr, i);
            if (i >= hdr.size() || hdr[i] != '{') throw std::runtime_error("rank1 safetensors: entry not object");
            ++i;
            skip_ws(hdr, i);
            if (i < hdr.size() && hdr[i] != '}') {
                for (;;) {
                    const std::string fk = parse_json_str(hdr, i);
                    skip_ws(hdr, i);
                    if (i >= hdr.size() || hdr[i] != ':') throw std::runtime_error("rank1 safetensors: expected ':'");
                    ++i;
                    if (fk == "dtype") {
                        meta.dtype = parse_json_str(hdr, i);
                    } else if (fk == "shape") {
                        skip_ws(hdr, i);
                        if (i >= hdr.size() || hdr[i] != '[') throw std::runtime_error("rank1 safetensors: expected '['");
                        ++i;
                        skip_ws(hdr, i);
                        if (i < hdr.size() && hdr[i] != ']') {
                            for (;;) {
                                meta.shape.push_back(parse_json_i64(hdr, i));
                                skip_ws(hdr, i);
                                if (i >= hdr.size()) throw std::runtime_error("rank1 safetensors: unterminated shape");
                                if (hdr[i] == ']') { ++i; break; }
                                if (hdr[i] != ',') throw std::runtime_error("rank1 safetensors: expected ',' in shape");
                                ++i;
                            }
                        } else {
                            ++i;
                        }
                    } else if (fk == "data_offsets") {
                        skip_ws(hdr, i);
                        if (i >= hdr.size() || hdr[i] != '[') throw std::runtime_error("rank1 safetensors: expected '['");
                        ++i;
                        const int64_t b = parse_json_i64(hdr, i);
                        skip_ws(hdr, i);
                        if (i >= hdr.size() || hdr[i] != ',') throw std::runtime_error("rank1 safetensors: expected ','");
                        ++i;
                        const int64_t e = parse_json_i64(hdr, i);
                        skip_ws(hdr, i);
                        if (i >= hdr.size() || hdr[i] != ']') throw std::runtime_error("rank1 safetensors: expected ']'");
                        ++i;
                        if (b < 0 || e < b) throw std::runtime_error("rank1 safetensors: invalid data_offsets");
                        meta.begin = static_cast<uint64_t>(b);
                        meta.end = static_cast<uint64_t>(e);
                    } else {
                        skip_json_value(hdr, i);
                    }
                    skip_ws(hdr, i);
                    if (i >= hdr.size()) throw std::runtime_error("rank1 safetensors: unterminated entry");
                    if (hdr[i] == '}') { ++i; break; }
                    if (hdr[i] != ',') throw std::runtime_error("rank1 safetensors: expected ',' in entry");
                    ++i;
                }
            } else {
                ++i;
            }
            out.emplace(key, std::move(meta));
        }
        skip_ws(hdr, i);
        if (i >= hdr.size()) throw std::runtime_error("rank1 safetensors: unterminated header");
        if (hdr[i] == '}') break;
        if (hdr[i] != ',') throw std::runtime_error("rank1 safetensors: expected ',' in header");
        ++i;
    }
    return out;
}

inline bool read_peft_alpha_over_r(const std::filesystem::path& cfg_path, float& out_scale) {
    std::ifstream ifs(cfg_path, std::ios::binary);
    if (!ifs) return false;
    std::string body((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
    double alpha = 1.0;
    double r = 1.0;
    bool has_alpha = false;
    bool has_r = false;
    size_t i = 0;
    skip_ws(body, i);
    if (i >= body.size() || body[i] != '{') return false;
    ++i;
    skip_ws(body, i);
    if (i < body.size() && body[i] == '}') return false;
    for (;;) {
        const std::string k = parse_json_str(body, i);
        skip_ws(body, i);
        if (i >= body.size() || body[i] != ':') return false;
        ++i;
        if (k == "lora_alpha") { alpha = parse_json_num(body, i); has_alpha = true; }
        else if (k == "r") { r = parse_json_num(body, i); has_r = true; }
        else { skip_json_value(body, i); }
        skip_ws(body, i);
        if (i >= body.size()) return false;
        if (body[i] == '}') break;
        if (body[i] != ',') return false;
        ++i;
    }
    if (has_r && r != 1.0) {
        throw std::runtime_error("rank1 adapter_config.json requires r == 1 (got " + std::to_string(r) + ")");
    }
    if (has_alpha || has_r) {
        out_scale = static_cast<float>(alpha / r);
        return true;
    }
    return false;
}

inline float bf16_to_f32(uint16_t u) noexcept {
    const uint32_t bits = static_cast<uint32_t>(u) << 16;
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

inline float fp16_to_f32(uint16_t h) noexcept {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp  = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;
    uint32_t bits = 0;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            uint32_t m = mant;
            int e = -14;
            while ((m & 0x0400u) == 0) { m <<= 1; --e; }
            m &= 0x03FFu;
            bits = sign | (static_cast<uint32_t>(e + 127) << 23) | (m << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp - 15 + 127) << 23) | (mant << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

inline std::vector<float> decode_tensor_f32(const uint8_t* raw, const TensorMeta& meta, int64_t expected_elems) {
    int64_t n = 1;
    for (int64_t d : meta.shape) {
        if (d <= 0) throw std::runtime_error("rank1 safetensors: non-positive dim");
        n *= d;
    }
    if (n != expected_elems) {
        throw std::runtime_error("rank1 safetensors: element count mismatch");
    }
    const uint64_t nbytes = meta.end - meta.begin;
    std::vector<float> out(static_cast<size_t>(n));
    if (meta.dtype == "F32") {
        if (nbytes != static_cast<uint64_t>(n) * 4ULL) {
            throw std::runtime_error("rank1 safetensors: F32 byte length mismatch");
        }
        std::memcpy(out.data(), raw, static_cast<size_t>(nbytes));
    } else if (meta.dtype == "BF16") {
        if (nbytes != static_cast<uint64_t>(n) * 2ULL) {
            throw std::runtime_error("rank1 safetensors: BF16 byte length mismatch");
        }
        for (int64_t i = 0; i < n; ++i) {
            uint16_t u = 0;
            std::memcpy(&u, raw + i * 2, sizeof(u));
            out[static_cast<size_t>(i)] = bf16_to_f32(u);
        }
    } else if (meta.dtype == "F16") {
        if (nbytes != static_cast<uint64_t>(n) * 2ULL) {
            throw std::runtime_error("rank1 safetensors: F16 byte length mismatch");
        }
        for (int64_t i = 0; i < n; ++i) {
            uint16_t u = 0;
            std::memcpy(&u, raw + i * 2, sizeof(u));
            out[static_cast<size_t>(i)] = fp16_to_f32(u);
        }
    } else {
        throw std::runtime_error("rank1 safetensors: unsupported dtype '" + meta.dtype + "'");
    }
    return out;
}

struct ParsedKey {
    int layer = -1;
    bool is_wo = false;   // true = self_attn.o_proj, false = self_attn.gate_proj
    bool is_b = false;    // true = lora_B.weight, false = lora_A.weight
};

inline bool parse_lora_key(const std::string& key, ParsedKey& out) {
    const std::string marker = "layers.";
    const size_t pos = key.find(marker);
    if (pos == std::string::npos) return false;
    if (pos > 0 && key[pos - 1] != '.') return false;
    size_t p = pos + marker.size();
    const size_t d0 = p;
    while (p < key.size() && std::isdigit(static_cast<unsigned char>(key[p]))) ++p;
    if (p == d0 || p >= key.size() || key[p] != '.') return false;
    out.layer = std::stoi(key.substr(d0, p - d0));
    const std::string tail = key.substr(p);
    if (tail == ".self_attn.o_proj.lora_A.weight") {
        out.is_wo = true; out.is_b = false; return true;
    }
    if (tail == ".self_attn.o_proj.lora_B.weight") {
        out.is_wo = true; out.is_b = true; return true;
    }
    if (tail == ".self_attn.gate_proj.lora_A.weight") {
        out.is_wo = false; out.is_b = false; return true;
    }
    if (tail == ".self_attn.gate_proj.lora_B.weight") {
        out.is_wo = false; out.is_b = true; return true;
    }
    return false;
}

} // namespace detail

// Compute y[t, n] += scale * (sum_k x_eff[t, k] * v[k]) * u[n]
// If attn_gate != nullptr, x_eff[t, k] = x[t, k] * sigmoid(attn_gate[t, k]) (for fused-quant wo path).
__global__ void k_rank1_add(
    const float* __restrict__ x,
    const float* __restrict__ attn_gate,
    float* __restrict__ y,
    const float* __restrict__ v,
    const float* __restrict__ u,
    int K,
    int N,
    float scale)
{
    const int t = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const float* x_row = x + static_cast<size_t>(t) * static_cast<size_t>(K);
    const float* g_row = attn_gate ? (attn_gate + static_cast<size_t>(t) * static_cast<size_t>(K)) : nullptr;
    float* y_row = y + static_cast<size_t>(t) * static_cast<size_t>(N);

    float acc = 0.0f;
    if (g_row) {
        for (int k = tid; k < K; k += 256) {
            const float xk = x_row[k] * (1.0f / (1.0f + expf(-g_row[k])));
            acc = fmaf(xk, v[k], acc);
        }
    } else {
        for (int k = tid; k < K; k += 256) {
            acc = fmaf(x_row[k], v[k], acc);
        }
    }

    // Warp reduction
    for (int offset = 16; offset > 0; offset >>= 1) {
        acc += __shfl_down_sync(0xffffffffu, acc, offset);
    }

    __shared__ float smem[8];
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (lane == 0) smem[warp] = acc;
    __syncthreads();

    if (warp == 0) {
        float wacc = (lane < 8) ? smem[lane] : 0.0f;
        for (int offset = 4; offset > 0; offset >>= 1) {
            wacc += __shfl_down_sync(0xffffffffu, wacc, offset);
        }
        if (lane == 0) smem[0] = wacc * scale;
    }
    __syncthreads();

    const float coeff = smem[0];
    if (coeff == 0.0f) return;
    for (int n = tid; n < N; n += 256) {
        y_row[n] = fmaf(coeff, u[n], y_row[n]);
    }
}

inline void launch_rank1_add(
    const float* x,
    const float* attn_gate,
    float* y,
    const Rank1Op& op,
    int T,
    cudaStream_t stream)
{
    if (T <= 0 || !op.active()) return;
    k_rank1_add<<<dim3(static_cast<unsigned>(T)), dim3(256), 0, stream>>>(
        x, attn_gate, y, op.d_v, op.d_u, op.K, op.N, op.scale);
}

template <typename GetLayerInfoFn>
inline void load_rank1_bank(
    Rank1Bank& bank,
    const std::string& path_str,
    int n_layers,
    float user_scale,
    GetLayerInfoFn&& get_layer_info)
{
    bank.free_all();
    bank.layers.resize(static_cast<size_t>(n_layers));
    bank.user_scale = user_scale;

    namespace fs = std::filesystem;
    fs::path p(path_str);
    fs::path st_path = p;
    fs::path cfg_path;
    if (fs::is_directory(p)) {
        st_path = p / "adapter_model.safetensors";
        cfg_path = p / "adapter_config.json";
    } else {
        cfg_path = p.parent_path() / "adapter_config.json";
    }
    if (!fs::exists(st_path)) {
        throw std::runtime_error("rank1 adapter file not found: " + st_path.string());
    }

    float alpha_over_r = 1.0f;
    if (fs::exists(cfg_path)) {
        detail::read_peft_alpha_over_r(cfg_path, alpha_over_r);
    }
    bank.base_alpha_over_r = alpha_over_r;
    const float eff_scale = alpha_over_r * user_scale;

    std::ifstream ifs(st_path, std::ios::binary | std::ios::ate);
    if (!ifs) {
        throw std::runtime_error("rank1 failed to open: " + st_path.string());
    }
    const std::streamsize fsize = ifs.tellg();
    if (fsize < 16) {
        throw std::runtime_error("rank1 file too small: " + st_path.string());
    }
    ifs.seekg(0, std::ios::beg);
    std::vector<uint8_t> buf(static_cast<size_t>(fsize));
    if (!ifs.read(reinterpret_cast<char*>(buf.data()), fsize)) {
        throw std::runtime_error("rank1 failed to read: " + st_path.string());
    }

    uint64_t hlen = 0;
    std::memcpy(&hlen, buf.data(), sizeof(hlen));
    if (8ULL + hlen > static_cast<uint64_t>(buf.size())) {
        throw std::runtime_error("rank1 safetensors header length out of bounds");
    }
    const std::string hdr_str(reinterpret_cast<const char*>(buf.data() + 8), static_cast<size_t>(hlen));
    const uint64_t data_base = 8ULL + hlen;
    const uint64_t data_avail = static_cast<uint64_t>(buf.size()) - data_base;

    auto tensors = detail::parse_safetensors_header(hdr_str);

    struct SitePair {
        const detail::TensorMeta* a = nullptr;
        const detail::TensorMeta* b = nullptr;
        std::string a_name;
        std::string b_name;
    };
    std::map<std::pair<int, int>, SitePair> sites; // key: (layer, is_wo ? 1 : 0)

    for (const auto& [name, meta] : tensors) {
        if (meta.end > data_avail) {
            throw std::runtime_error("rank1 safetensors data range out of bounds for " + name);
        }
        detail::ParsedKey pk;
        if (!detail::parse_lora_key(name, pk)) {
            throw std::runtime_error("rank1 unsupported tensor key: " + name);
        }
        if (pk.layer < 0 || pk.layer >= n_layers) {
            throw std::runtime_error("rank1 layer out of range in key: " + name);
        }
        auto& pair = sites[{pk.layer, pk.is_wo ? 1 : 0}];
        if (pk.is_b) {
            pair.b = &meta;
            pair.b_name = name;
        } else {
            pair.a = &meta;
            pair.a_name = name;
        }
    }

    if (sites.empty()) {
        throw std::runtime_error("rank1 safetensors contained zero matching sites: " + st_path.string());
    }

    int prev_dev = 0;
    const bool had_dev = (cudaGetDevice(&prev_dev) == cudaSuccess);

    try {
        for (const auto& [key, sp] : sites) {
            const int l = key.first;
            const bool is_wo = (key.second != 0);
            if (!sp.a || !sp.b) {
                throw std::runtime_error("rank1 incomplete A/B pair at layer " + std::to_string(l) +
                                         (is_wo ? " o_proj" : " gate_proj"));
            }
            if (sp.a->shape.size() != 2 || sp.a->shape[0] != 1) {
                throw std::runtime_error("rank1 expects lora_A shape [1, K] for " + sp.a_name);
            }
            if (sp.b->shape.size() != 2 || sp.b->shape[1] != 1) {
                throw std::runtime_error("rank1 expects lora_B shape [N, 1] for " + sp.b_name);
            }
            const int K = static_cast<int>(sp.a->shape[1]);
            const int N = static_cast<int>(sp.b->shape[0]);

            int dev = 0, exp_in = 0, exp_out = 0;
            get_layer_info(l, is_wo, dev, exp_in, exp_out);
            if (K != exp_in || N != exp_out) {
                throw std::runtime_error(
                    "rank1 shape mismatch at layer " + std::to_string(l) +
                    (is_wo ? " o_proj" : " gate_proj") +
                    ": got A=[1," + std::to_string(K) + "] B=[" + std::to_string(N) + ",1], expected in=" +
                    std::to_string(exp_in) + " out=" + std::to_string(exp_out));
            }

            std::vector<float> hv = detail::decode_tensor_f32(buf.data() + data_base + sp.a->begin, *sp.a, K);
            std::vector<float> hu = detail::decode_tensor_f32(buf.data() + data_base + sp.b->begin, *sp.b, N);

            Rank1Op& op = is_wo ? bank.layers[static_cast<size_t>(l)].wo : bank.layers[static_cast<size_t>(l)].wgate;
            op.dev = dev;
            op.K = K;
            op.N = N;
            op.scale = eff_scale;

            if (cudaSetDevice(dev) != cudaSuccess) {
                throw std::runtime_error("rank1 cudaSetDevice failed");
            }
            const size_t vb = static_cast<size_t>(K) * sizeof(float);
            const size_t ub = static_cast<size_t>(N) * sizeof(float);
            if (cudaMalloc(&op.d_v, vb) != cudaSuccess || cudaMalloc(&op.d_u, ub) != cudaSuccess) {
                throw std::runtime_error("rank1 cudaMalloc failed");
            }
            if (cudaMemcpy(op.d_v, hv.data(), vb, cudaMemcpyHostToDevice) != cudaSuccess ||
                cudaMemcpy(op.d_u, hu.data(), ub, cudaMemcpyHostToDevice) != cudaSuccess) {
                throw std::runtime_error("rank1 cudaMemcpy failed");
            }
            bank.num_sites += 1;
            bank.vram_bytes += (vb + ub);
        }
    } catch (...) {
        bank.free_all();
        if (had_dev) cudaSetDevice(prev_dev);
        throw;
    }

    if (had_dev) cudaSetDevice(prev_dev);
    std::fprintf(stderr,
                 "[glimmer] rank1 adapter loaded: %s (sites=%d, alpha/r=%.3f, scale=%.3f, eff_scale=%.3f, vram=%.1f KiB)\n",
                 st_path.string().c_str(), bank.num_sites, alpha_over_r, user_scale, eff_scale,
                 static_cast<double>(bank.vram_bytes) / 1024.0);
}

} // namespace strata::glimmer::rank1
