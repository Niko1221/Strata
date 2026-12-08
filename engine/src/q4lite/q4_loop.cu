// src/q4lite/q4_loop.cu - see q4_loop.hpp.  Self-contained: a safetensors reader (BF16 -> fp32), the weights on the device and five small kernels.
#include "q4_loop.hpp"

#include <cuda_fp16.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>

namespace strata::q4lite {
namespace {

constexpr int kThinkEnd = 248069;   // </think>
constexpr float kLoraScale = 0.25f;
constexpr int kMaxRank = 128;
constexpr int kTG = 256;

#define LP_CK(x, err) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { (err) = std::string(#x) + ": " + cudaGetErrorString(e_); return false; } } while (0)

// ---- a minimal safetensors header reader: {"name": {"dtype": "BF16", "shape": [..], "data_offsets": [a, b]}, "__metadata__": {...}}
struct TInfo { std::string dtype; std::vector<int64_t> shape; uint64_t a = 0, b = 0; };

struct Js {
    const std::string& s;
    size_t i = 0;
    bool ok = true;
    explicit Js(const std::string& t) : s(t) {}
    void ws() { while (i < s.size() && (s[i] == ' ' || s[i] == '\n' || s[i] == '\r' || s[i] == '\t')) ++i; }
    bool lit(char c) { ws(); if (i < s.size() && s[i] == c) { ++i; return true; } return false; }
    std::string str() {
        std::string r;
        ws();
        if (i >= s.size() || s[i] != '"') { ok = false; return r; }
        ++i;
        while (i < s.size() && s[i] != '"') { if (s[i] == '\\' && i + 1 < s.size()) ++i; r += s[i++]; }
        ++i;
        return r;
    }
    double num() { ws(); char* e = nullptr; const double v = std::strtod(s.c_str() + i, &e); if (e == s.c_str() + i) ok = false; i = e - s.c_str(); return v; }
    void skip() {   // any value
        ws();
        if (i >= s.size()) { ok = false; return; }
        if (s[i] == '"') { str(); return; }
        if (s[i] == '{' || s[i] == '[') {
            const char open = s[i], close = open == '{' ? '}' : ']';
            ++i;
            if (lit(close)) return;
            do { if (open == '{') { str(); lit(':'); } skip(); } while (ok && lit(','));
            lit(close);
            return;
        }
        while (i < s.size() && s[i] != ',' && s[i] != '}' && s[i] != ']') ++i;
    }
};

bool read_header(std::ifstream& f, std::map<std::string, TInfo>& out, std::map<std::string, std::string>& meta, uint64_t& data_start, std::string& err) {
    uint64_t n = 0;
    f.read(reinterpret_cast<char*>(&n), 8);
    if (!f || n == 0 || n > (64u << 20)) { err = "loop file: bad safetensors header length"; return false; }
    std::string h(n, '\0');
    f.read(&h[0], static_cast<std::streamsize>(n));
    if (!f) { err = "loop file: truncated header"; return false; }
    data_start = 8 + n;
    Js j(h);
    if (!j.lit('{')) { err = "loop file: header is not a JSON object"; return false; }
    if (j.lit('}')) return true;
    do {
        const std::string name = j.str();
        j.lit(':');
        if (name == "__metadata__") {
            j.lit('{');
            if (!j.lit('}')) do { const std::string k = j.str(); j.lit(':'); meta[k] = j.str(); } while (j.ok && j.lit(','));
            j.lit('}');
            continue;
        }
        TInfo t;
        j.lit('{');
        do {
            const std::string k = j.str();
            j.lit(':');
            if (k == "dtype") t.dtype = j.str();
            else if (k == "shape") { j.lit('['); if (!j.lit(']')) do { t.shape.push_back(static_cast<int64_t>(j.num())); } while (j.ok && j.lit(',')); j.lit(']'); }
            else if (k == "data_offsets") { j.lit('['); t.a = static_cast<uint64_t>(j.num()); j.lit(','); t.b = static_cast<uint64_t>(j.num()); j.lit(']'); }
            else j.skip();
        } while (j.ok && j.lit(','));
        j.lit('}');
        out[name] = t;
    } while (j.ok && j.lit(','));
    if (!j.ok) { err = "loop file: header parse error"; return false; }
    return true;
}

// ---- kernels
__device__ __forceinline__ float block_sum(float v, float* sm) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    if (lane == 0) sm[w] = v;
    __syncthreads();
    float t = lane < (blockDim.x >> 5) ? sm[lane] : 0.0f;
    for (int o = 16; o > 0; o >>= 1) t += __shfl_down_sync(0xffffffffu, t, o);
    t = __shfl_sync(0xffffffffu, t, 0);
    __syncthreads();
    return t;
}

// dn[t, k] = (m[t, k] - x[t, k]) * rsqrt(mean_k (m - x)^2 + eps) * w1[k]     grid (N)
__global__ void k_dual_norm(const float* __restrict__ x, const float* __restrict__ m, const float* __restrict__ w1, float* __restrict__ dn, int hd, float eps) {
    __shared__ float sm[8];
    const size_t base = static_cast<size_t>(blockIdx.x) * hd;
    float s = 0.0f;
    if ((hd & 3) == 0) {
        const int hd4 = hd >> 2;
        const float4* x4 = reinterpret_cast<const float4*>(x + base);
        const float4* m4 = reinterpret_cast<const float4*>(m + base);
        const float4* w4 = reinterpret_cast<const float4*>(w1);
        float4* d4 = reinterpret_cast<float4*>(dn + base);
        for (int k = threadIdx.x; k < hd4; k += blockDim.x) {
            const float4 xv = x4[k], mv = m4[k];
            const float d0 = mv.x - xv.x, d1 = mv.y - xv.y, d2 = mv.z - xv.z, d3 = mv.w - xv.w;
            s += d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3;
        }
        s = block_sum(s, sm);
        const float inv = rsqrtf(s / static_cast<float>(hd) + eps);
        for (int k = threadIdx.x; k < hd4; k += blockDim.x) {
            const float4 xv = x4[k], mv = m4[k], wv = w4[k];
            d4[k] = make_float4((mv.x - xv.x) * inv * wv.x, (mv.y - xv.y) * inv * wv.y, (mv.z - xv.z) * inv * wv.z, (mv.w - xv.w) * inv * wv.w);
        }
    } else {
        for (int k = threadIdx.x; k < hd; k += blockDim.x) { const float d = m[base + k] - x[base + k]; s += d * d; }
        s = block_sum(s, sm);
        const float inv = rsqrtf(s / static_cast<float>(hd) + eps);
        for (int k = threadIdx.x; k < hd; k += blockDim.x) dn[base + k] = (m[base + k] - x[base + k]) * inv * w1[k];
    }
}

// tmp[t, r] = sum_k x[t, k] * A[r, k]     grid (rank, N)   (A stored in FP16)
__global__ void k_proj_a(const float* __restrict__ x, const uint16_t* __restrict__ a, float* __restrict__ tmp, int in_dim, int rank) {
    __shared__ float sm[8];
    const int r = blockIdx.x, t = blockIdx.y;
    const float* xr = x + static_cast<size_t>(t) * in_dim;
    const uint16_t* ar = a + static_cast<size_t>(r) * in_dim;
    float s = 0.0f;
    if ((in_dim & 3) == 0) {
        const int in4 = in_dim >> 2;
        const float4* x4 = reinterpret_cast<const float4*>(xr);
        const uint2* a4 = reinterpret_cast<const uint2*>(ar);
        for (int k = threadIdx.x; k < in4; k += blockDim.x) {
            const float4 xv = x4[k];
            const uint2 av = a4[k];
            const float2 af0 = __half22float2(*reinterpret_cast<const __half2*>(&av.x));
            const float2 af1 = __half22float2(*reinterpret_cast<const __half2*>(&av.y));
            s += xv.x * af0.x + xv.y * af0.y + xv.z * af1.x + xv.w * af1.y;
        }
    } else {
        for (int k = threadIdx.x; k < in_dim; k += blockDim.x) s += xr[k] * __half2float(__ushort_as_half(ar[k]));
    }
    s = block_sum(s, sm);
    if (threadIdx.x == 0) tmp[static_cast<size_t>(t) * rank + r] = s;
}

// Tiled prefill projection: reads FP16 A[r, :] ONCE for up to NT tokens (NTx less DRAM weight traffic) with vectorized loads.
// Optionally fuses silu() on the output when SILU = true.  grid (rank, ceil(N / NT)), block 256.
template <int NT, bool SILU>
__global__ void __launch_bounds__(256) k_proj_a_tiled(const float* __restrict__ x, const uint16_t* __restrict__ a, float* __restrict__ tmp, int in_dim, int rank, int N) {
    __shared__ float sm[8][NT];
    const int r = blockIdx.x;
    const int t0 = static_cast<int>(blockIdx.y) * NT;
    const int nt = (N - t0) < NT ? (N - t0) : NT;
    const uint16_t* ar = a + static_cast<size_t>(r) * in_dim;
    float s[NT];
#pragma unroll
    for (int i = 0; i < NT; ++i) s[i] = 0.0f;
    if ((in_dim & 3) == 0) {
        const int in4 = in_dim >> 2;
        const uint2* a4 = reinterpret_cast<const uint2*>(ar);
        for (int k = threadIdx.x; k < in4; k += blockDim.x) {
            const uint2 av = a4[k];
            const float2 af0 = __half22float2(*reinterpret_cast<const __half2*>(&av.x));
            const float2 af1 = __half22float2(*reinterpret_cast<const __half2*>(&av.y));
            if (nt == NT) {
#pragma unroll
                for (int i = 0; i < NT; ++i) {
                    const float4 xv = reinterpret_cast<const float4*>(x + static_cast<size_t>(t0 + i) * in_dim)[k];
                    s[i] += xv.x * af0.x + xv.y * af0.y + xv.z * af1.x + xv.w * af1.y;
                }
            } else {
                for (int i = 0; i < nt; ++i) {
                    const float4 xv = reinterpret_cast<const float4*>(x + static_cast<size_t>(t0 + i) * in_dim)[k];
                    s[i] += xv.x * af0.x + xv.y * af0.y + xv.z * af1.x + xv.w * af1.y;
                }
            }
        }
    } else {
        for (int k = threadIdx.x; k < in_dim; k += blockDim.x) {
            const float av = __half2float(__ushort_as_half(ar[k]));
            for (int i = 0; i < nt; ++i) s[i] += x[static_cast<size_t>(t0 + i) * in_dim + k] * av;
        }
    }
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
#pragma unroll
    for (int i = 0; i < NT; ++i) {
        if (i >= nt) break;
        float v = s[i];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
        if (lane == 0) sm[w][i] = v;
    }
    __syncthreads();
    if (threadIdx.x < nt) {
        const int i = threadIdx.x;
        float tot = 0.0f;
#pragma unroll
        for (int ww = 0; ww < 8; ++ww) tot += sm[ww][i];
        if constexpr (SILU) tot = tot / (1.0f + expf(-tot));
        tmp[static_cast<size_t>(t0 + i) * rank + r] = tot;
    }
}

__global__ void k_silu(float* __restrict__ v, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) { const float a = v[i]; v[i] = a / (1.0f + expf(-a)); }
}

__global__ void k_set_flag1(float* __restrict__ flag, float v) {
    if (threadIdx.x == 0) flag[0] = v;
}

// tmp[t, :] *= cd where flag[t] > 0.5     (the coda LoRA after </think>; the LoRA is linear in tmp)
__global__ void k_scale_flag(float* __restrict__ tmp, int rank, int rows, const float* __restrict__ flag, float cd) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < rows * rank && flag[i / rank] > 0.5f) tmp[i] *= cd;
}

// y[t, o] += sum_r tmp[t, r] * B[o, r]     grid (ceil(out / 256), N)   (B stored in FP16)
__global__ void k_proj_b_add(const float* __restrict__ tmp, const uint16_t* __restrict__ b, float* __restrict__ y, int out_dim, int rank) {
    const int o = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
    if (o >= out_dim) return;
    const float* tr = tmp + static_cast<size_t>(t) * rank;
    const uint16_t* br = b + static_cast<size_t>(o) * rank;
    float acc = 0.0f;
    if ((rank & 1) == 0) {
        const int r2 = rank >> 1;
        const float2* t2 = reinterpret_cast<const float2*>(tr);
        const uint32_t* b2 = reinterpret_cast<const uint32_t*>(br);
        for (int r = 0; r < r2; ++r) {
            const float2 tv = t2[r];
            const uint32_t bv = b2[r];
            const float2 bf = __half22float2(*reinterpret_cast<const __half2*>(&bv));
            acc += tv.x * bf.x + tv.y * bf.y;
        }
    } else {
        for (int r = 0; r < rank; ++r) acc += tr[r] * __half2float(__ushort_as_half(br[r]));
    }
    y[static_cast<size_t>(t) * out_dim + o] += acc;
}

// h[t, j] += g[j] * sum_r tmp[t, r] * B[j, r]     grid (ceil(hd / 256), N)   (B stored in FP16)
__global__ void k_mix_add(const float* __restrict__ tmp, const uint16_t* __restrict__ b, const float* __restrict__ g, float* __restrict__ h, int hd, int rank) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
    if (j >= hd) return;
    const float* tr = tmp + static_cast<size_t>(t) * rank;
    const uint16_t* br = b + static_cast<size_t>(j) * rank;
    float acc = 0.0f;
    if ((rank & 1) == 0) {
        const int r2 = rank >> 1;
        const float2* t2 = reinterpret_cast<const float2*>(tr);
        const uint32_t* b2 = reinterpret_cast<const uint32_t*>(br);
        for (int r = 0; r < r2; ++r) {
            const float2 tv = t2[r];
            const uint32_t bv = b2[r];
            const float2 bf = __half22float2(*reinterpret_cast<const __half2*>(&bv));
            acc += tv.x * bf.x + tv.y * bf.y;
        }
    } else {
        for (int r = 0; r < rank; ++r) acc += tr[r] * __half2float(__ushort_as_half(br[r]));
    }
    h[static_cast<size_t>(t) * hd + j] += g[j] * acc;
}

// Tiled prefill B projection + residual add (with optional gate g): loads FP16 B[o, :] and g[o] ONCE for NT tokens
// while reading tmp[t0..t0+nt-1, :] from shared memory (NTx less DRAM weight traffic).  grid (ceil(out / 256), ceil(N / NT)).
template <int NT, bool GATED>
__global__ void __launch_bounds__(256) k_proj_b_add_tiled(const float* __restrict__ tmp, const uint16_t* __restrict__ b, const float* __restrict__ g, float* __restrict__ y, int out_dim, int rank, int N) {
    __shared__ float s_tmp[NT][kMaxRank];
    const int t0 = static_cast<int>(blockIdx.y) * NT;
    const int nt = (N - t0) < NT ? (N - t0) : NT;
    for (int idx = threadIdx.x; idx < nt * rank; idx += blockDim.x) {
        const int i = idx / rank, r = idx - i * rank;
        s_tmp[i][r] = tmp[static_cast<size_t>(t0 + i) * rank + r];
    }
    __syncthreads();
    const int o = blockIdx.x * blockDim.x + threadIdx.x;
    if (o >= out_dim) return;
    const uint16_t* br = b + static_cast<size_t>(o) * rank;
    float acc[NT];
#pragma unroll
    for (int i = 0; i < NT; ++i) acc[i] = 0.0f;
    for (int r = 0; r < rank; ++r) {
        const float bv = __half2float(__ushort_as_half(br[r]));
        if (nt == NT) {
#pragma unroll
            for (int i = 0; i < NT; ++i) acc[i] += s_tmp[i][r] * bv;
        } else {
            for (int i = 0; i < nt; ++i) acc[i] += s_tmp[i][r] * bv;
        }
    }
    const float gv = GATED ? g[o] : 1.0f;
    for (int i = 0; i < nt; ++i) {
        y[static_cast<size_t>(t0 + i) * out_dim + o] += GATED ? (gv * acc[i]) : acc[i];
    }
}

}  // namespace

float* LoopAdapter::up(const std::vector<float>& v, std::string& err) {
    float* p = nullptr;
    if (cudaMalloc(reinterpret_cast<void**>(&p), v.size() * sizeof(float)) != cudaSuccess) { err = "loop: cudaMalloc failed"; return nullptr; }
    allocs_.push_back(p);
    if (cudaMemcpy(p, v.data(), v.size() * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) { err = "loop: cudaMemcpy failed"; return nullptr; }
    return p;
}

uint16_t* LoopAdapter::up_f16(const std::vector<float>& v, std::string& err) {
    std::vector<uint16_t> h(v.size());
    for (size_t i = 0; i < v.size(); ++i) {
        const __half hv = __float2half(v[i]);
        std::memcpy(&h[i], &hv, 2);
    }
    uint16_t* p = nullptr;
    if (cudaMalloc(reinterpret_cast<void**>(&p), h.size() * sizeof(uint16_t)) != cudaSuccess) { err = "loop: cudaMalloc failed"; return nullptr; }
    allocs_.push_back(p);
    if (cudaMemcpy(p, h.data(), h.size() * sizeof(uint16_t), cudaMemcpyHostToDevice) != cudaSuccess) { err = "loop: cudaMemcpy failed"; return nullptr; }
    return p;
}

void LoopAdapter::destroy() {
    for (void* p : allocs_) cudaFree(p);
    allocs_.clear();
    mix_.clear();
    core_.clear();
    coda_.clear();
    cd_.clear();
    d_ns_ = d_tmp_ = d_flag_ = nullptr;
    passes_ = 0;
}

bool LoopAdapter::load(const std::string& path, const std::string& coda, int passes, int D, int hc, int n_layers, int max_tokens, int device, std::string& err) {
    destroy();
    if (passes < 2 || passes > 3) { err = "loop: --loop must be 2 or 3 (the file holds core_lora.pass_1 and pass_2)"; return false; }
    if (coda != "universal" && coda != "compact") { err = "loop: --loop-coda must be universal or compact"; return false; }
    std::ifstream f(path, std::ios::binary);
    if (!f) { err = "loop: cannot open " + path; return false; }
    std::map<std::string, TInfo> T;
    std::map<std::string, std::string> meta;
    uint64_t data0 = 0;
    if (!read_header(f, T, meta, data0, err)) return false;
    if (meta.count("format") == 0 || meta["format"] != "strata_dual_coda_loop_v1") { err = "loop: " + path + " is not a strata_dual_coda_loop_v1 file"; return false; }
    int c0 = 0, c1 = 0, d0 = 0, d1 = 0;
    if (std::sscanf(meta["core_layers"].c_str(), "%d..%d", &c0, &c1) != 2 || std::sscanf(meta["coda_layers"].c_str(), "%d..%d", &d0, &d1) != 2 || d0 != c1 + 1) {
        err = "loop: the file's core_layers / coda_layers are missing or not adjacent";
        return false;
    }
    core_start_ = c0; core_end_ = c1 + 1; coda_n_ = d1 - d0 + 1;
    if (core_end_ + coda_n_ != n_layers) { err = "loop: the file's layer ranges do not fit this model's " + std::to_string(n_layers) + " layers"; return false; }
    passes_ = passes; D_ = D; hc_ = hc; n_layers_ = n_layers; max_tokens_ = max_tokens; device_ = device;
    LP_CK(cudaSetDevice(device), err);
    const int hd = hc * D;
    auto get = [&](const std::string& name, std::vector<float>& out, std::vector<int64_t>* shape = nullptr) -> bool {
        auto it = T.find(name);
        if (it == T.end()) { err = "loop: missing tensor " + name; return false; }
        const TInfo& t = it->second;
        uint64_t n = 1;
        for (int64_t d : t.shape) n *= static_cast<uint64_t>(d);
        if (t.dtype != "BF16" || t.b - t.a != n * 2) { err = "loop: tensor " + name + " is not BF16 of the expected size"; return false; }
        std::vector<uint16_t> raw(n);
        f.seekg(static_cast<std::streamoff>(data0 + t.a));
        f.read(reinterpret_cast<char*>(raw.data()), static_cast<std::streamsize>(n * 2));
        if (!f) { err = "loop: truncated data for " + name; return false; }
        out.resize(n);
        for (uint64_t i = 0; i < n; ++i) { const uint32_t w = static_cast<uint32_t>(raw[i]) << 16; std::memcpy(&out[i], &w, 4); }
        if (shape) *shape = t.shape;
        return true;
    };
    const int core_len = core_end_ - core_start_;
    mix_.resize(core_len);
    for (int i = 0; i < core_len; ++i) {
        const std::string p = "mixers." + std::to_string(core_start_ + i) + ".";
        std::vector<float> w1, a, b, g;
        std::vector<int64_t> sa;
        if (!get(p + "norm.weight", w1) || !get(p + "mix_a.weight", a, &sa) || !get(p + "mix_b.weight", b) || !get(p + "gate.weight", g)) return false;
        if (static_cast<int>(w1.size()) != hd || sa.size() != 2 || sa[1] != hd || static_cast<int>(g.size()) != hd) { err = "loop: mixer shape mismatch at layer " + std::to_string(core_start_ + i); return false; }
        rank_mix_ = static_cast<int>(sa[0]);
        if (rank_mix_ > kMaxRank) { err = "loop: mixer rank too large"; return false; }
        for (float& v : w1) v += 1.0f;                           // rms_norm_f32(delta, 1 + norm)
        for (float& v : g) v = 1.0f / (1.0f + std::exp(-v));     // g = sigmoid(gate)
        mix_[i].norm1 = up(w1, err); mix_[i].a = up_f16(a, err); mix_[i].b = up_f16(b, err); mix_[i].gate = up(g, err);
        if (!mix_[i].norm1 || !mix_[i].a || !mix_[i].b || !mix_[i].gate) return false;
    }
    auto pair = [&](const std::string& base, Lora& dst) -> bool {
        std::vector<float> a, b;
        std::vector<int64_t> sa, sb;
        if (!get(base + "_a.weight", a, &sa) || !get(base + "_b.weight", b, &sb)) return false;
        if (sa.size() != 2 || sb.size() != 2 || sa[0] != sb[1] || sa[0] > kMaxRank || sa[1] != D || sb[0] != D) { err = "loop: bad LoRA shapes for " + base; return false; }
        for (float& v : b) v *= kLoraScale;
        dst.a = up_f16(a, err); dst.b = up_f16(b, err);
        dst.in = static_cast<int>(sa[1]); dst.out = static_cast<int>(sb[0]); dst.rank = static_cast<int>(sa[0]);
        return dst.a && dst.b;
    };
    const char* kinds[2] = {"attn", "mlp"};
    core_.resize(static_cast<size_t>(passes - 1) * core_len * 2);
    for (int p = 1; p < passes; ++p)
        for (int i = 0; i < core_len; ++i)
            for (int k = 0; k < 2; ++k)
                if (!pair("core_lora.pass_" + std::to_string(p) + "." + std::to_string(core_start_ + i) + "." + kinds[k], core_[(static_cast<size_t>(p - 1) * core_len + i) * 2 + k])) return false;
    coda_.resize(static_cast<size_t>(coda_n_) * 2);
    for (int j = 0; j < coda_n_; ++j)
        for (int k = 0; k < 2; ++k)
            if (!pair("coda_lora." + coda + "." + std::to_string(core_end_ + j) + "." + kinds[k], coda_[static_cast<size_t>(j) * 2 + k])) return false;
    if (!get("meta.cd_omega", cd_)) return false;
    if (static_cast<int>(cd_.size()) < coda_n_) { err = "loop: meta.cd_omega is shorter than the coda"; return false; }
    for (float& v : cd_) v = std::min(1.0f, std::max(0.0f, v));
    LP_CK(cudaMalloc(reinterpret_cast<void**>(&d_ns_), static_cast<size_t>(max_tokens) * hd * sizeof(float)), err);
    allocs_.push_back(d_ns_);
    LP_CK(cudaMalloc(reinterpret_cast<void**>(&d_tmp_), static_cast<size_t>(max_tokens) * kMaxRank * sizeof(float)), err);
    allocs_.push_back(d_tmp_);
    LP_CK(cudaMalloc(reinterpret_cast<void**>(&d_flag_), static_cast<size_t>(max_tokens) * sizeof(float)), err);
    allocs_.push_back(d_flag_);
    LP_CK(cudaMemset(d_flag_, 0, static_cast<size_t>(max_tokens) * sizeof(float)), err);
    h_flag_.assign(max_tokens, 0.0f);
    char b[200];
    std::snprintf(b, sizeof b, "loop T=%d core=[%d,%d) coda=%d (%s) mixer rank %d, %zu LoRA pairs", passes, core_start_, core_end_, coda_n_, coda.c_str(), rank_mix_, core_.size() / 2 + coda_.size() / 2);
    summary_ = b;
    return true;
}

void LoopAdapter::set_flags(const int* ids, int N, int pos0, cudaStream_t s) {
    if (pos0 == 0 || pos0 <= close_pos_) close_pos_ = INT64_MAX;   // a new sequence, or a rewind to / before the first </think>
    if (N == 1) {
        if (close_pos_ == INT64_MAX && ids[0] == kThinkEnd) close_pos_ = static_cast<int64_t>(pos0);
        const float fv = static_cast<int64_t>(pos0) >= close_pos_ ? 1.0f : 0.0f;
        k_set_flag1<<<1, 1, 0, s>>>(d_flag_, fv);
        return;
    }
    for (int t = 0; t < N; ++t) {
        if (close_pos_ == INT64_MAX && ids[t] == kThinkEnd) close_pos_ = static_cast<int64_t>(pos0) + t;
        h_flag_[t] = static_cast<int64_t>(pos0) + t >= close_pos_ ? 1.0f : 0.0f;
    }
    cudaMemcpyAsync(d_flag_, h_flag_.data(), static_cast<size_t>(N) * sizeof(float), cudaMemcpyHostToDevice, s);
    cudaStreamSynchronize(s);   // h_flag_ is reused by the next call
}

bool LoopAdapter::has_lora(int kind, int pass, int il) const {
    if (pass >= 1 && is_core(il)) {
        const size_t idx = (static_cast<size_t>(pass - 1) * (core_end_ - core_start_) + (il - core_start_)) * 2 + kind;
        return idx < core_.size() && core_[idx].a != nullptr;
    }
    if (pass == 0 && il >= core_end_ && il < core_end_ + coda_n_) {
        const size_t idx = static_cast<size_t>(il - core_end_) * 2 + kind;
        return idx < coda_.size() && coda_[idx].a != nullptr;
    }
    return false;
}

void LoopAdapter::mixer(int il, float* h, const float* mprev, int N, cudaStream_t s) {
    const Mix& m = mix_[il - core_start_];
    const int hd = hc_ * D_;
    k_dual_norm<<<N, kTG, 0, s>>>(h, mprev, m.norm1, d_ns_, hd, 1e-6f);
    if (N > 1) {
        constexpr int NT = 16;
        const int nt_blks = (N + NT - 1) / NT;
        k_proj_a_tiled<NT, true><<<dim3(rank_mix_, nt_blks), kTG, 0, s>>>(d_ns_, m.a, d_tmp_, hd, rank_mix_, N);
        k_proj_b_add_tiled<NT, true><<<dim3((hd + 255) / 256, nt_blks), 256, 0, s>>>(d_tmp_, m.b, m.gate, h, hd, rank_mix_, N);
    } else {
        k_proj_a<<<dim3(rank_mix_, N), kTG, 0, s>>>(d_ns_, m.a, d_tmp_, hd, rank_mix_);
        k_silu<<<(N * rank_mix_ + 255) / 256, 256, 0, s>>>(d_tmp_, N * rank_mix_);
        k_mix_add<<<dim3((hd + 255) / 256, N), 256, 0, s>>>(d_tmp_, m.b, m.gate, h, hd, rank_mix_);
    }
}

void LoopAdapter::lora_add(int kind, int pass, int il, const float* x, float* y, int N, cudaStream_t s) {
    const Lora* l = nullptr;
    float cd = 1.0f;
    bool coda = false;
    if (pass >= 1 && is_core(il)) l = &core_[(static_cast<size_t>(pass - 1) * (core_end_ - core_start_) + (il - core_start_)) * 2 + kind];
    else if (pass == 0 && il >= core_end_ && il < core_end_ + coda_n_) { l = &coda_[static_cast<size_t>(il - core_end_) * 2 + kind]; coda = true; cd = cd_[il - core_end_]; }
    if (!l || !l->a) return;
    if (N > 1) {
        constexpr int NT = 16;
        const int nt_blks = (N + NT - 1) / NT;
        k_proj_a_tiled<NT, false><<<dim3(l->rank, nt_blks), kTG, 0, s>>>(x, l->a, d_tmp_, l->in, l->rank, N);
        if (coda && cd != 1.0f) k_scale_flag<<<(N * l->rank + 255) / 256, 256, 0, s>>>(d_tmp_, l->rank, N, d_flag_, cd);
        k_proj_b_add_tiled<NT, false><<<dim3((l->out + 255) / 256, nt_blks), 256, 0, s>>>(d_tmp_, l->b, nullptr, y, l->out, l->rank, N);
    } else {
        k_proj_a<<<dim3(l->rank, N), kTG, 0, s>>>(x, l->a, d_tmp_, l->in, l->rank);
        if (coda && cd != 1.0f) k_scale_flag<<<(N * l->rank + 255) / 256, 256, 0, s>>>(d_tmp_, l->rank, N, d_flag_, cd);
        k_proj_b_add<<<dim3((l->out + 255) / 256, N), 256, 0, s>>>(d_tmp_, l->b, y, l->out, l->rank);
    }
}

}  // namespace strata::q4lite
