// engine/src/dsv41/ds4_lora.cuh - Opt-in GGUF LoRA adapter loader and kernels for strata-dsv41.
// Cleanroom implementation: GGUF v2/v3 F32/F16/BF16 Rank-R (1..64) adapters on
// attn_output_b, ffn_down_shexp, engram_kv, and ffn_down_exps.
#pragma once

#include "strata/kernels/f16_bits.hpp"
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <unordered_map>
#include <vector>

namespace strata::ds4::lora {

constexpr int kThreads = 256;
constexpr int kMaxRank = 64;

struct Site {
    float* a = nullptr;      // [rank, K] (or [n_exp, rank, K])
    float* b = nullptr;      // [N, rank] (or [n_exp, N, rank])
    int rank = 0;
    float scale = 0.0f;      // (alpha / rank) * user_scale
};

struct LayerLora {
    Site wo_b, s2, eg, exp;
    std::vector<float> h_exp_a, h_exp_b;   // host mirror kept only when layer has GGUF CPU-lane experts
};

struct TensorRec {
    std::string name;
    std::vector<uint64_t> dims;
    uint32_t ttype = 0;      // 0=F32, 1=F16, 30=BF16
    uint64_t offset = 0;
};

struct GgufLora {
    float alpha = 1.0f;
    uint64_t data_offset = 0;
    std::unordered_map<std::string, TensorRec> tensors;
    std::string path;
};

inline bool seek64(std::FILE* f, int64_t off, int w) {
#if defined(_WIN32)
    return _fseeki64(f, off, w) == 0;
#else
    return fseeko(f, (off_t) off, w) == 0;
#endif
}
inline int64_t tell64(std::FILE* f) {
#if defined(_WIN32)
    return (int64_t) _ftelli64(f);
#else
    return (int64_t) ftello(f);
#endif
}
inline bool read_exact(std::FILE* f, void* dst, size_t n) { return n == 0 || std::fread(dst, 1, n, f) == n; }
template <class T> inline bool rd(std::FILE* f, T& v) { return read_exact(f, &v, sizeof(T)); }
inline bool read_str(std::FILE* f, std::string& s) {
    uint64_t n = 0;
    if (!rd(f, n) || n > (1ull << 24)) return false;
    s.resize((size_t) n);
    return read_exact(f, s.data(), (size_t) n);
}

inline bool skip_gguf_val(std::FILE* f, uint32_t t, float* f32_out = nullptr) {
    switch (t) {
        case 0: case 1: case 7: return seek64(f, 1, SEEK_CUR);
        case 2: case 3: return seek64(f, 2, SEEK_CUR);
        case 4: case 5: return seek64(f, 4, SEEK_CUR);
        case 6: { float v = 0.0f; if (!rd(f, v)) return false; if (f32_out) *f32_out = v; return true; }
        case 8: { std::string tmp; return read_str(f, tmp); }
        case 9: {
            uint32_t et = 0; uint64_t cnt = 0;
            if (!rd(f, et) || !rd(f, cnt) || cnt > (1ull << 24)) return false;
            for (uint64_t i = 0; i < cnt; ++i) if (!skip_gguf_val(f, et)) return false;
            return true;
        }
        case 10: case 11: case 12: return seek64(f, 8, SEEK_CUR);
        default: return false;
    }
}

inline bool parse_gguf_lora(const std::string& path, GgufLora& out, std::string& err) {
    out = GgufLora{}; out.path = path;
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) { err = "cannot open LoRA file: " + path; return false; }
    auto fail = [&](const std::string& msg) { std::fclose(f); err = msg; return false; };
    char magic[4] = {}; uint32_t ver = 0; uint64_t n_tensors = 0, n_kv = 0, alignment = 32;
    if (!read_exact(f, magic, 4) || std::memcmp(magic, "GGUF", 4) != 0 ||
        !rd(f, ver) || ver < 2 || ver > 3 || !rd(f, n_tensors) || !rd(f, n_kv))
        return fail("invalid GGUF header in LoRA file: " + path);
    for (uint64_t i = 0; i < n_kv; ++i) {
        std::string key; uint32_t t = 0;
        if (!read_str(f, key) || !rd(f, t)) return fail("truncated KV in LoRA GGUF");
        if (key == "adapter.lora_alpha" && t == 6) {
            if (!skip_gguf_val(f, t, &out.alpha)) return fail("bad adapter.lora_alpha");
        } else if (key == "general.alignment" && t == 4) {
            uint32_t a = 32;
            if (!rd(f, a)) return fail("bad general.alignment");
            if (a > 0) alignment = a;
        } else if (!skip_gguf_val(f, t)) {
            return fail("unsupported KV type in LoRA GGUF: " + key);
        }
    }
    for (uint64_t i = 0; i < n_tensors; ++i) {
        TensorRec rec; uint32_t nd = 0;
        if (!read_str(f, rec.name) || !rd(f, nd) || nd == 0 || nd > 4) return fail("bad tensor header in LoRA GGUF");
        rec.dims.resize(nd);
        for (uint32_t d = 0; d < nd; ++d) if (!rd(f, rec.dims[d])) return fail("bad tensor dims");
        if (!rd(f, rec.ttype) || !rd(f, rec.offset)) return fail("bad tensor type/offset");
        out.tensors[rec.name] = std::move(rec);
    }
    const int64_t pos = tell64(f);
    std::fclose(f);
    if (pos < 0) { err = "ftell failed on LoRA GGUF"; return false; }
    out.data_offset = (((uint64_t) pos + alignment - 1) / alignment) * alignment;
    return true;
}

inline bool infer_rank(const TensorRec& ra, const TensorRec& rb, size_t K, size_t N, size_t n_exp, int& rank, std::string& err) {
    const size_t want_nd = n_exp > 0 ? 3 : 2;
    if (ra.dims.size() != want_nd || rb.dims.size() != want_nd || ra.dims[0] != K || rb.dims[1] != N ||
        ra.dims[1] != rb.dims[0] || (n_exp > 0 && (ra.dims[2] != n_exp || rb.dims[2] != n_exp)) ||
        ra.dims[1] == 0 || ra.dims[1] > (uint64_t) kMaxRank) {
        err = "LoRA shape mismatch for " + ra.name + " / " + rb.name;
        return false;
    }
    rank = (int) ra.dims[1];
    return true;
}

inline bool read_tensor_f32(std::FILE* f, const GgufLora& g, const TensorRec& rec,
                            size_t expected_elems, std::vector<float>& dst, std::string& err) {
    size_t elems = 1;
    for (uint64_t d : rec.dims) elems *= (size_t) d;
    if (elems != expected_elems) { err = "LoRA tensor " + rec.name + " element count mismatch"; return false; }
    if (!seek64(f, (int64_t) (g.data_offset + rec.offset), SEEK_SET)) { err = "seek failed for " + rec.name; return false; }
    dst.resize(elems);
    if (rec.ttype == 0) {
        if (!read_exact(f, dst.data(), elems * 4)) { err = "short read F32 " + rec.name; return false; }
        return true;
    }
    if (rec.ttype == 1 || rec.ttype == 30) {
        std::vector<uint16_t> raw(elems);
        if (!read_exact(f, raw.data(), elems * 2)) { err = "short read 16-bit " + rec.name; return false; }
        for (size_t i = 0; i < elems; ++i) {
            if (rec.ttype == 1) dst[i] = strata::kernels::f32_from_f16(raw[i]);
            else { uint32_t bits = (uint32_t) raw[i] << 16; std::memcpy(&dst[i], &bits, 4); }
        }
        return true;
    }
    err = "unsupported LoRA tensor type " + std::to_string(rec.ttype) + " for " + rec.name;
    return false;
}

// Wave-size-independent block reduction (portable across NVIDIA CUDA and AMD HIP wave32/wave64).
__device__ __forceinline__ float block_reduce_sum(float v, float* smem) {
    smem[threadIdx.x] = v;
    __syncthreads();
    for (int stride = kThreads >> 1; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) smem[threadIdx.x] += smem[threadIdx.x + stride];
        __syncthreads();
    }
    return smem[0];
}

__device__ __forceinline__ void project_f32_and_add(const float* xt, const float* a, const float* b, float* yt,
                                                    int K, int N, int R, float scale, float* smem, float* proj) {
    for (int c = 0; c < R; ++c) {
        const float* ac = a + (size_t) c * K;
        float acc = 0.0f;
        for (int k = threadIdx.x; k < K; k += kThreads) acc += xt[k] * ac[k];
        const float s = block_reduce_sum(acc, smem) * scale;
        if (threadIdx.x == 0) proj[c] = s;
        __syncthreads();
    }
    for (int j = threadIdx.x; j < N; j += kThreads) {
        const float* bj = b + (size_t) j * R;
        float d = 0.0f;
        for (int c = 0; c < R; ++c) d += proj[c] * bj[c];
        yt[j] += d;
    }
}

__global__ void lora_dense_k(const float* __restrict__ x, const float* __restrict__ a, const float* __restrict__ b,
                             float* __restrict__ y, int K, int N, int R, float scale) {
    __shared__ float smem[kThreads], proj[kMaxRank];
    project_f32_and_add(x + (size_t) blockIdx.x * K, a, b, y + (size_t) blockIdx.x * N, K, N, R, scale, smem, proj);
}

__global__ void lora_win_exps_k(const float* __restrict__ xg, const int* __restrict__ ridx, const float* __restrict__ rw,
                                const float* __restrict__ exp_a, const float* __restrict__ exp_b, float* __restrict__ moe_out,
                                int k_exp, int n_exp, int K, int N, int R, float scale) {
    __shared__ float smem[kThreads], proj[kMaxRank];
    const int t = blockIdx.x;
    for (int p = 0; p < k_exp; ++p) {
        const int e = ridx[t * 8 + p];
        const float w = (e >= 0 && e < n_exp) ? rw[t * 8 + p] : 0.0f;
        if (w == 0.0f) continue;
        project_f32_and_add(xg + (size_t) (t * 8 + p) * K, exp_a + (size_t) e * R * K,
                            exp_b + (size_t) e * N * R, moe_out + (size_t) t * N, K, N, R, w * scale, smem, proj);
    }
}

__global__ void lora_set_f16_k(const uint16_t* __restrict__ h16, const int* __restrict__ d_bounds, int i0, int n_slots,
                               int row0, const int* __restrict__ v2e, const float* __restrict__ exp_a,
                               const float* __restrict__ exp_b, float* __restrict__ y, int n_exp, int K, int N, int R, float scale) {
    __shared__ float smem[kThreads], proj[kMaxRank];
    const int r = blockIdx.x, g_row = row0 + r;
    int lo = 0, hi = n_slots - 1;
    while (lo < hi) { const int mid = (lo + hi) >> 1; if (d_bounds[mid + 1] <= g_row) lo = mid + 1; else hi = mid; }
    const int e = v2e[i0 + lo];
    if (e < 0 || e >= n_exp) return;
    const __half* hr = reinterpret_cast<const __half*>(h16) + (size_t) r * K;
    const float* ae = exp_a + (size_t) e * R * K;
    for (int c = 0; c < R; ++c) {
        const float* ac = ae + (size_t) c * K;
        float acc = 0.0f;
        for (int k = threadIdx.x; k < K; k += kThreads) acc += __half2float(hr[k]) * ac[k];
        const float s = block_reduce_sum(acc, smem) * scale;
        if (threadIdx.x == 0) proj[c] = s;
        __syncthreads();
    }
    float* yr = y + (size_t) r * N;
    const float* be = exp_b + (size_t) e * N * R;
    for (int j = threadIdx.x; j < N; j += kThreads) {
        float d = 0.0f;
        for (int c = 0; c < R; ++c) d += proj[c] * be[(size_t) j * R + c];
        yr[j] += d;
    }
}

inline void add_dense(const float* x, const Site& s, float* y, int T, int K, int N, cudaStream_t st) {
    if (s.a && s.b && s.rank > 0 && T > 0 && s.scale != 0.0f) lora_dense_k<<<T, kThreads, 0, st>>>(x, s.a, s.b, y, K, N, s.rank, s.scale);
}
inline void add_dense_raw(const float* x, const float* a, const float* b, float* y, int T, int K, int N, int R, float sc, cudaStream_t st) {
    if (a && b && R > 0 && T > 0 && sc != 0.0f) lora_dense_k<<<T, kThreads, 0, st>>>(x, a, b, y, K, N, R, sc);
}
inline void add_win_exps(const float* xg, const int* ridx, const float* rw, const Site& s, float* moe_out, int T, int k_exp, int n_exp, int K, int N, cudaStream_t st) {
    if (s.a && s.b && s.rank > 0 && T > 0 && s.scale != 0.0f) lora_win_exps_k<<<T, kThreads, 0, st>>>(xg, ridx, rw, s.a, s.b, moe_out, k_exp, n_exp, K, N, s.rank, s.scale);
}
inline void add_set_f16(const uint16_t* h16, const int* d_bounds, int i0, int n_slots, int row0, const int* v2e, const Site& s, float* y, int nrows, int n_exp, int K, int N, cudaStream_t st) {
    if (s.a && s.b && v2e && s.rank > 0 && nrows > 0 && n_slots > 0 && s.scale != 0.0f) lora_set_f16_k<<<nrows, kThreads, 0, st>>>(h16, d_bounds, i0, n_slots, row0, v2e, s.a, s.b, y, n_exp, K, N, s.rank, s.scale);
}
inline void add_cpu_exp_row(const float* x, const float* exp_a, const float* exp_b, float* y, int e, int K, int N, int R, float sc) {
    if (!exp_a || !exp_b || R <= 0 || sc == 0.0f) return;
    float proj[kMaxRank];
    const float* ae = exp_a + (size_t) e * R * K;
    for (int c = 0; c < R; ++c) {
        double acc = 0.0;
        const float* ac = ae + (size_t) c * K;
        for (int k = 0; k < K; ++k) acc += (double) x[k] * (double) ac[k];
        proj[c] = (float) (acc * (double) sc);
    }
    const float* be = exp_b + (size_t) e * N * R;
    for (int j = 0; j < N; ++j) {
        float d = 0.0f;
        for (int c = 0; c < R; ++c) d += proj[c] * be[(size_t) j * R + c];
        y[j] += d;
    }
}

}   // namespace strata::ds4::lora
