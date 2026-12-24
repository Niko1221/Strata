#pragma once
// DSV4.1-Flash-1214 DSE1 N-gram Layer + mHC-Q8 (Manifold-Constrained Hyper-Connections, Q8_0)
// Error Corrector (MGEC0001) for Muse-Glimmer 1.5 30B Top-2 MoE.
//
// Connects frozen DeepSeek-V4.1-Flash-1214 Layer 1 & Layer 14 Q8_0 Engram (2/3/4-gram) features
// to Muse-Glimmer final hidden states via a 4-stream (s0=u_top2, s1=2gram, s2=3gram, s3=4gram)
// Birkhoff-polytope doubly-stochastic Sinkhorn-Knopp mHC manifold with Q8_0 quantized projections:
//   1. CPU-side deterministic DSE1 hash (muse_dse1_rows) + bounded LRU Q8_0 Engram row cache
//      -> per-order RMSNorm features f[rows, 3, 512] -> cudaMemcpyAsync to fixed d_feat_
//   2. GPU-side k_mhc_q8_gate: Q8_0 dynamic routing from RMSNorm(u) -> 6-iter Sinkhorn-Knopp
//      doubly stochastic H_res[4][4] + non-negative H_post[4] (spectral norm <= 1 guaranteed)
//   3. GPU-side k_mhc_q8_proj1: Q8_0 bottleneck per n-gram order a[row, o, r] = SiLU(f @ W1_q8^T + b1)
//   4. GPU-side k_mhc_q8_mix_apply: Q8_0 up-projection s_{o+1} = a @ W2_q8^T, fused mHC stream mix:
//        u_corr = w0 * (u * (1 + d) + b2) + w1 * s1 + w2 * s2 + w3 * s3
//
// CUDA Graph compatible (d_feat_ and d_valid_ are fixed device pointers updated before graph launch).
// Opt-in via STRATA_MUSE_ENGRAM_CORR_FILE (MGEC0001) + STRATA_MUSE_DSV41_SHARD3 (optional default).

#include "muse_dse1.hpp"
#if __has_include("../../../tools/ds4_to_qwen4_engram/d4q4_nvme_cache.hpp")
#include "../../../tools/ds4_to_qwen4_engram/d4q4_nvme_cache.hpp"
#define STRATA_MUSE_D4Q4_NVME_CACHE 1
#endif

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#if defined(__CUDACC__) && !defined(__HIPCC__) && !defined(STRATA_USE_HIP)
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace strata::muse_glimmer::mhc_engram {

static constexpr char kMagic[8] = {'M', 'G', 'E', 'C', '0', '0', '0', '1'};
static constexpr int kOrders = 3;          // 2-gram, 3-gram, 4-gram
static constexpr int kStreams = 4;         // s0=Top2 hidden, s1=2gram, s2=3gram, s3=4gram
static constexpr int kOrderDim = 512;      // L1(256) + L14(256)
static constexpr int kHeadDim = 256;       // Q8_0 Engram row dim
static constexpr int kQ8Block = 32;        // Q8_0 block elements
static constexpr int kQ8Bytes = 34;        // 2B fp16 scale + 32B int8
static constexpr int kEngramRowBytes = (kHeadDim / kQ8Block) * kQ8Bytes;  // 272 bytes
static constexpr int kMaxRows = 64;
static constexpr int kMhcLogits = kStreams * kStreams + kStreams;  // 16 + 4 = 20

// Exact byte offsets of layers.1.engram.embed.weight and layers.14.engram.embed.weight
// in DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS-00003-of-00007.gguf (verified against ds4_engram_hash.py).
static constexpr uint64_t kDs4LayerOffset[2] = {192ULL, 104449677888ULL};
static constexpr uint64_t kDs4LayerRows[2] = {384006168ULL, 384016682ULL};

// Host IEEE-754 half-precision to float32 conversion (zero external dependencies).
inline float host_fp16_to_fp32(uint16_t h) {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;
    uint32_t bits = 0;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            uint32_t m = mant;
            int e = -14;
            while ((m & 0x0400u) == 0) {
                m <<= 1;
                --e;
            }
            m &= 0x03FFu;
            bits = sign | (static_cast<uint32_t>(e + 127) << 23) | (m << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(float));
    return out;
}

// Device helper: Q8_0 dot product between one Q8_0 row [n_blocks * 34 bytes] and float vector [n_blocks * 32].
__device__ __forceinline__ float q8_0_block_dot(const uint8_t* __restrict__ blk, const float* __restrict__ x) {
    uint16_t d_bits = static_cast<uint16_t>(blk[0]) | (static_cast<uint16_t>(blk[1]) << 8);
    const float d = __half2float(__ushort_as_half(d_bits));
    const int8_t* qs = reinterpret_cast<const int8_t*>(blk + 2);
    float acc = 0.0f;
#pragma unroll
    for (int i = 0; i < 32; ++i) {
        acc += static_cast<float>(qs[i]) * x[i];
    }
    return d * acc;
}

// Pure 6-iteration Sinkhorn-Knopp projection onto the SxS Birkhoff doubly-stochastic polytope.
template <int S>
__device__ __forceinline__ void mhc_sinkhorn_project(const float raw[S * S], float out[S][S]) {
#pragma unroll
    for (int i = 0; i < S; ++i) {
#pragma unroll
        for (int j = 0; j < S; ++j) {
            const float v = raw[i * S + j];
            const float cl = fminf(fmaxf(v, -12.0f), 12.0f);
            out[i][j] = expf(cl);
        }
    }
#pragma unroll
    for (int it = 0; it < 6; ++it) {
#pragma unroll
        for (int i = 0; i < S; ++i) {
            float rs = 1e-8f;
#pragma unroll
            for (int j = 0; j < S; ++j) rs += out[i][j];
            const float inv = 1.0f / rs;
#pragma unroll
            for (int j = 0; j < S; ++j) out[i][j] *= inv;
        }
#pragma unroll
        for (int j = 0; j < S; ++j) {
            float cs = 1e-8f;
#pragma unroll
            for (int i = 0; i < S; ++i) cs += out[i][j];
            const float inv = 1.0f / cs;
#pragma unroll
            for (int i = 0; i < S; ++i) out[i][j] *= inv;
        }
    }
}

// Stage 1: Compute per-row dynamic mHC-Q8 stream mixing coefficients (w0, w1, w2, w3).
// Grid: (rows), Block: 256.
__global__ void k_mhc_q8_gate(
    const float* __restrict__ u,          // [rows, N]
    const uint8_t* __restrict__ mhc_w_q8, // [20, (N/32)*34]
    const float* __restrict__ mhc_b,      // [20]
    const float* __restrict__ valid_mask, // [rows] (1.0 when DSV4.1 Engram valid, else 0.0)
    float* __restrict__ coeffs,           // [rows, 4] -> (w0, w1, w2, w3)
    int N) {
    const int row = blockIdx.x;
    const float* u_row = u + static_cast<size_t>(row) * static_cast<size_t>(N);
    const int n_blocks = N / kQ8Block;
    const size_t row_bytes = static_cast<size_t>(n_blocks) * static_cast<size_t>(kQ8Bytes);

    // Compute RMSNorm scale of u_row
    float ss = 0.0f;
    for (int i = threadIdx.x; i < N; i += blockDim.x) {
        const float v = u_row[i];
        ss += v * v;
    }
    unsigned mask = 0xffffffffu;
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_down_sync(mask, ss, off);
    __shared__ float smem[8];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    if (lane == 0) smem[warp] = ss;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 8) ? smem[lane] : 0.0f;
        for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(mask, v, off);
        if (lane == 0) smem[0] = rsqrtf(v / static_cast<float>(N) + 1e-5f);
    }
    __syncthreads();
    const float inv_rms = smem[0];

    __shared__ float logits[kMhcLogits];
    for (int k = 0; k < kMhcLogits; ++k) {
        const uint8_t* w_row = mhc_w_q8 + static_cast<size_t>(k) * row_bytes;
        float acc = 0.0f;
        for (int b = threadIdx.x; b < n_blocks; b += blockDim.x) {
            acc += q8_0_block_dot(w_row + b * kQ8Bytes, u_row + b * kQ8Block);
        }
        for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(mask, acc, off);
        if (lane == 0) smem[warp] = acc;
        __syncthreads();
        if (warp == 0) {
            float v = (lane < 8) ? smem[lane] : 0.0f;
            for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(mask, v, off);
            if (lane == 0) logits[k] = v * inv_rms + mhc_b[k];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        const float vm = valid_mask[row];
        float H_res[kStreams][kStreams];
        mhc_sinkhorn_project<kStreams>(logits, H_res);
        float* c_out = coeffs + static_cast<size_t>(row) * static_cast<size_t>(kStreams);
        if (vm <= 0.0f) {
            c_out[0] = 1.0f;
            c_out[1] = 0.0f;
            c_out[2] = 0.0f;
            c_out[3] = 0.0f;
        } else {
            // Stream 0 keeps doubly-stochastic weight H_res[0][0]; streams 1..3 combine
            // H_res[0][j] + bounded non-negative post-gate 0.25 * sigmoid(logit[16+j]).
            c_out[0] = H_res[0][0];
#pragma unroll
            for (int o = 0; o < kOrders; ++o) {
                const float lp = fminf(fmaxf(logits[kStreams * kStreams + 1 + o], -30.0f), 30.0f);
                const float h_post = 1.0f / (1.0f + expf(-lp));
                c_out[1 + o] = vm * (H_res[0][1 + o] + 0.25f * h_post);
            }
        }
    }
}

// Stage 2: Per-order Q8_0 down-projection a1[row, o, r] = SiLU(f[row, o, :] @ W1_q8[o, r, :]^T + b1[o, r]).
// Grid: (rows * 3 * rank), Block: 128 (or 16 blocks of 32 = 512 elements).
__global__ void k_mhc_q8_proj1(
    const float* __restrict__ feat,     // [rows, 3, 512]
    const uint8_t* __restrict__ w1_q8,  // [3, rank, (512/32)*34]
    const float* __restrict__ b1,       // [3, rank]
    float* __restrict__ a1,             // [rows, 3, rank]
    int rank) {
    const int idx = blockIdx.x;
    const int order_rank = kOrders * rank;
    const int row = idx / order_rank;
    const int rem = idx - row * order_rank;
    const int order = rem / rank;
    const int r = rem - order * rank;

    constexpr int n_blocks = kOrderDim / kQ8Block;  // 16
    constexpr size_t row_bytes = static_cast<size_t>(n_blocks) * static_cast<size_t>(kQ8Bytes);
    const float* f_vec = feat + (static_cast<size_t>(row) * kOrders + order) * kOrderDim;
    const uint8_t* w_row = w1_q8 + (static_cast<size_t>(order) * rank + r) * row_bytes;

    float acc = 0.0f;
    for (int b = threadIdx.x; b < n_blocks; b += blockDim.x) {
        acc += q8_0_block_dot(w_row + b * kQ8Bytes, f_vec + b * kQ8Block);
    }
    unsigned mask = 0xffffffffu;
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(mask, acc, off);
    if (threadIdx.x == 0) {
        const float h = acc + b1[order * rank + r];
        const float sig = 1.0f / (1.0f + expf(-fminf(fmaxf(h, -30.0f), 30.0f)));
        a1[(static_cast<size_t>(row) * kOrders + order) * rank + r] = h * sig;
    }
}

// Stage 3: Per-order Q8_0 up-projection + mHC 4-stream manifold fusion in-place on u[rows, N].
// Grid: ((rows * N + 255) / 256), Block: 256.
__global__ void k_mhc_q8_mix_apply(
    float* __restrict__ u,              // [rows, N] in-place
    const float* __restrict__ diag,     // [N]
    const float* __restrict__ b2,       // [N]
    const float* __restrict__ a1,       // [rows, 3, rank]
    const uint8_t* __restrict__ w2_q8,  // [3, N, (rank/32)*34]
    const float* __restrict__ coeffs,   // [rows, 4]
    int N,
    int rank,
    int rows) {
    const int total = rows * N;
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= total) return;
    const int row = tid / N;
    const int col = tid - row * N;

    const float* c = coeffs + static_cast<size_t>(row) * static_cast<size_t>(kStreams);
    const float s0 = u[tid] * (1.0f + diag[col]) + b2[col];
    float out = c[0] * s0;

    const int n_blocks = rank / kQ8Block;
    const size_t row_bytes = static_cast<size_t>(n_blocks) * static_cast<size_t>(kQ8Bytes);
    const size_t order_bytes = static_cast<size_t>(N) * row_bytes;

    for (int o = 0; o < kOrders; ++o) {
        const float wo = c[1 + o];
        if (wo == 0.0f) continue;
        const float* a_vec = a1 + (static_cast<size_t>(row) * kOrders + o) * rank;
        const uint8_t* w_row = w2_q8 + static_cast<size_t>(o) * order_bytes + static_cast<size_t>(col) * row_bytes;
        float acc = 0.0f;
        for (int b = 0; b < n_blocks; ++b) {
            acc += q8_0_block_dot(w_row + b * kQ8Bytes, a_vec + b * kQ8Block);
        }
        out += wo * acc;
    }
    u[tid] = out;
}

// Host-side zero-allocation Q8_0 Engram reader backed by hardened Qwen4 NvmeQ8RowCache
// (Knuth backshift CLOCK cache + Win32 OVERLAPPED zero-seek 64-bit random I/O).
class Ds4EngramLruReader {
    static constexpr size_t kCapPerLayer = 32768;
#ifdef STRATA_MUSE_D4Q4_NVME_CACHE
    strata::d4q4::NvmeQ8RowCache cache_[2];
#endif
    bool open_ = false;

public:
    bool open(const std::string& path, std::string& err) {
        close();
#ifdef STRATA_MUSE_D4Q4_NVME_CACHE
        if (!cache_[0].init(path, strata::d4q4::kDs4L1ByteOffset, kCapPerLayer) ||
            !cache_[1].init(path, strata::d4q4::kDs4L14ByteOffset, kCapPerLayer)) {
            err = "failed to open DSV4.1 Engram shard3 via hardened NvmeQ8RowCache: " + path;
            close();
            return false;
        }
        open_ = true;
        return true;
#else
        err = "d4q4_nvme_cache.hpp not available in this build";
        return false;
#endif
    }

    void close() {
#ifdef STRATA_MUSE_D4Q4_NVME_CACHE
        cache_[0].close();
        cache_[1].close();
#endif
        open_ = false;
    }

    bool is_open() const { return open_; }

    bool read_row(int layer_idx, int64_t row_id, float out[kHeadDim]) {
#ifdef STRATA_MUSE_D4Q4_NVME_CACHE
        if (!open_ || layer_idx < 0 || layer_idx >= 2) {
            std::memset(out, 0, sizeof(float) * kHeadDim);
            return false;
        }
        return cache_[layer_idx].fetch_row(row_id, out);
#else
        (void)layer_idx; (void)row_id;
        std::memset(out, 0, sizeof(float) * kHeadDim);
        return false;
#endif
    }
};

struct MhcEngramCorrector {
    int N = 0;
    int rank = 0;
    float temp_scale = 1.0f;

    // Device weights
    float* d_diag = nullptr;
    float* d_b2 = nullptr;
    uint8_t* d_mhc_w_q8 = nullptr;
    float* d_mhc_b = nullptr;
    uint8_t* d_w1_q8 = nullptr;
    float* d_b1 = nullptr;
    uint8_t* d_w2_q8 = nullptr;

    // Fixed device scratch buffers (CUDA Graph invariant addresses)
    float* d_feat = nullptr;      // [kMaxRows, 3, 512]
    float* d_valid = nullptr;     // [kMaxRows]
    float* d_coeffs = nullptr;    // [kMaxRows, 4]
    float* d_a1 = nullptr;        // [kMaxRows, 3, rank]

    // Host pinned staging, token history, and optional Q4D4 v2 dual-tokenizer bridge
    float* h_feat = nullptr;
    float* h_valid = nullptr;
    std::vector<int32_t> tok_hist_;
    Ds4EngramLruReader reader_;
#ifdef STRATA_MUSE_D4Q4_AVAILABLE
    d4q4_map_t q4d4_map_{};
    bool q4d4_loaded_ = false;
#endif

    bool valid() const { return d_diag != nullptr && d_w2_q8 != nullptr && N > 0 && rank > 0; }

    void reset() {
        tok_hist_.clear();
    }

    void truncate(int64_t new_len) {
        if (new_len < 0) new_len = 0;
        if (static_cast<size_t>(new_len) < tok_hist_.size()) {
            tok_hist_.resize(static_cast<size_t>(new_len));
        }
    }

    void record_tokens(int64_t pos, const int32_t* ids, int rows) {
        if (!valid() || rows <= 0 || pos < 0) return;
        const size_t end = static_cast<size_t>(pos + rows);
        if (tok_hist_.size() < end) tok_hist_.resize(end, 0);
        for (int i = 0; i < rows; ++i) {
            tok_hist_[static_cast<size_t>(pos + i)] = ids[i];
        }
    }

    void free_all() {
        auto cu_free_f = [](float*& p) {
            if (p != nullptr) { cudaFree(p); p = nullptr; }
        };
        auto cu_free_u = [](uint8_t*& p) {
            if (p != nullptr) { cudaFree(p); p = nullptr; }
        };
        cu_free_f(d_diag);
        cu_free_f(d_b2);
        cu_free_u(d_mhc_w_q8);
        cu_free_f(d_mhc_b);
        cu_free_u(d_w1_q8);
        cu_free_f(d_b1);
        cu_free_u(d_w2_q8);
        cu_free_f(d_feat);
        cu_free_f(d_valid);
        cu_free_f(d_coeffs);
        cu_free_f(d_a1);
        if (h_feat != nullptr) { cudaFreeHost(h_feat); h_feat = nullptr; }
        if (h_valid != nullptr) { cudaFreeHost(h_valid); h_valid = nullptr; }
        reader_.close();
#ifdef STRATA_MUSE_D4Q4_AVAILABLE
        if (q4d4_loaded_) {
            d4q4_map_free(&q4d4_map_);
            q4d4_loaded_ = false;
        }
#endif
        tok_hist_.clear();
        N = 0;
        rank = 0;
        temp_scale = 1.0f;
    }

    bool load(const char* path, const char* shard3_path, int expected_N, std::string& err,
              const char* q4d4_map_path = nullptr) {
        free_all();
        if (!reader_.open(shard3_path, err)) return false;
#ifdef STRATA_MUSE_D4Q4_AVAILABLE
        if (q4d4_map_path && *q4d4_map_path) {
            if (d4q4_map_load(q4d4_map_path, &q4d4_map_) != 0) {
                err = std::string("failed to load Q4D4 v2 dual-tokenizer map: ") + q4d4_map_path;
                free_all();
                return false;
            }
            q4d4_loaded_ = true;
        }
#else
        (void)q4d4_map_path;
#endif

        std::ifstream f(path, std::ios::binary);
        if (!f) {
            err = std::string("failed to open mHC-Q8 corrector file: ") + path;
            free_all();
            return false;
        }
        char magic[8] = {};
        if (!f.read(magic, 4)) {
            err = "truncated mHC-Q8 corrector file";
            free_all();
            return false;
        }

        // Support both standalone GGUF v3 ("GGUF") and legacy MGEC0001 ("MGEC0001")
        if (std::memcmp(magic, "GGUF", 4) == 0) {
            return load_gguf_stream(f, expected_N, err);
        }

        if (!f.read(magic + 4, 4) || std::memcmp(magic, kMagic, 8) != 0) {
            err = "invalid mHC-Q8 corrector magic (expected GGUF or MGEC0001)";
            free_all();
            return false;
        }
        uint32_t hdr_n = 0, hdr_fo = 0, hdr_orders = 0, hdr_rank = 0, hdr_q8 = 0, hdr_flags = 0;
        float hdr_alpha = 1.0f;
        if (!f.read(reinterpret_cast<char*>(&hdr_n), 4) ||
            !f.read(reinterpret_cast<char*>(&hdr_fo), 4) ||
            !f.read(reinterpret_cast<char*>(&hdr_orders), 4) ||
            !f.read(reinterpret_cast<char*>(&hdr_rank), 4) ||
            !f.read(reinterpret_cast<char*>(&hdr_q8), 4) ||
            !f.read(reinterpret_cast<char*>(&hdr_flags), 4) ||
            !f.read(reinterpret_cast<char*>(&hdr_alpha), 4)) {
            err = "invalid or truncated MGEC0001 header";
            free_all();
            return false;
        }
        if (static_cast<int>(hdr_n) != expected_N || hdr_fo != kOrderDim || hdr_orders != kOrders ||
            hdr_q8 != kQ8Block || hdr_rank == 0 || (hdr_rank % kQ8Block) != 0 || (expected_N % kQ8Block) != 0) {
            err = "MGEC0001 geometry mismatch";
            free_all();
            return false;
        }

        N = static_cast<int>(hdr_n);
        rank = static_cast<int>(hdr_rank);
        temp_scale = hdr_alpha;

        auto read_upload_f = [&](size_t count, float*& dst) -> bool {
            std::vector<float> host(count);
            if (!f.read(reinterpret_cast<char*>(host.data()), static_cast<std::streamsize>(count * sizeof(float)))) {
                err = "truncated MGEC0001 fp32 payload";
                return false;
            }
            if (cudaMalloc(&dst, count * sizeof(float)) != cudaSuccess ||
                cudaMemcpy(dst, host.data(), count * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) {
                err = "CUDA upload failed for MGEC0001 fp32";
                return false;
            }
            return true;
        };
        auto read_upload_u = [&](size_t bytes, uint8_t*& dst) -> bool {
            std::vector<uint8_t> host(bytes);
            if (!f.read(reinterpret_cast<char*>(host.data()), static_cast<std::streamsize>(bytes))) {
                err = "truncated MGEC0001 Q8_0 payload";
                return false;
            }
            if (cudaMalloc(&dst, bytes) != cudaSuccess ||
                cudaMemcpy(dst, host.data(), bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
                err = "CUDA upload failed for MGEC0001 Q8_0";
                return false;
            }
            return true;
        };

        const size_t mhc_w_bytes = static_cast<size_t>(kMhcLogits) * (N / kQ8Block) * kQ8Bytes;
        const size_t w1_bytes = static_cast<size_t>(kOrders) * rank * (kOrderDim / kQ8Block) * kQ8Bytes;
        const size_t w2_bytes = static_cast<size_t>(kOrders) * N * (rank / kQ8Block) * kQ8Bytes;

        if (!read_upload_f(static_cast<size_t>(N), d_diag) ||
            !read_upload_f(static_cast<size_t>(N), d_b2) ||
            !read_upload_u(mhc_w_bytes, d_mhc_w_q8) ||
            !read_upload_f(static_cast<size_t>(kMhcLogits), d_mhc_b) ||
            !read_upload_u(w1_bytes, d_w1_q8) ||
            !read_upload_f(static_cast<size_t>(kOrders) * rank, d_b1) ||
            !read_upload_u(w2_bytes, d_w2_q8)) {
            free_all();
            return false;
        }
        return alloc_scratch(err);
    }

    bool alloc_scratch(std::string& err) {
        const size_t feat_elems = static_cast<size_t>(kMaxRows) * kOrders * kOrderDim;
        if (cudaMalloc(&d_feat, feat_elems * sizeof(float)) != cudaSuccess ||
            cudaMalloc(&d_valid, static_cast<size_t>(kMaxRows) * sizeof(float)) != cudaSuccess ||
            cudaMalloc(&d_coeffs, static_cast<size_t>(kMaxRows) * kStreams * sizeof(float)) != cudaSuccess ||
            cudaMalloc(&d_a1, static_cast<size_t>(kMaxRows) * kOrders * rank * sizeof(float)) != cudaSuccess ||
            cudaHostAlloc(&h_feat, feat_elems * sizeof(float), cudaHostAllocDefault) != cudaSuccess ||
            cudaHostAlloc(&h_valid, static_cast<size_t>(kMaxRows) * sizeof(float), cudaHostAllocDefault) != cudaSuccess) {
            err = "CUDA scratch alloc failed for mHC-Q8 corrector";
            free_all();
            return false;
        }
        return true;
    }

    bool load_gguf_stream(std::ifstream& f, int expected_N, std::string& err) {
        auto rd = [&](void* dst, size_t n) -> bool {
            return static_cast<bool>(f.read(reinterpret_cast<char*>(dst), static_cast<std::streamsize>(n)));
        };
        auto rd_str = [&](std::string& s) -> bool {
            uint64_t len = 0;
            if (!rd(&len, 8) || len > (1ULL << 20)) return false;
            s.resize(static_cast<size_t>(len));
            return len == 0 || rd(s.data(), static_cast<size_t>(len));
        };
        auto skip_val = [&](auto& self, uint32_t vtype) -> bool {
            switch (vtype) {
                case 0: case 1: case 7: f.seekg(1, std::ios::cur); return static_cast<bool>(f);
                case 2: case 3: f.seekg(2, std::ios::cur); return static_cast<bool>(f);
                case 4: case 5: case 6: f.seekg(4, std::ios::cur); return static_cast<bool>(f);
                case 10: case 11: case 12: f.seekg(8, std::ios::cur); return static_cast<bool>(f);
                case 8: { std::string tmp; return rd_str(tmp); }
                case 9: {
                    uint32_t et = 0; uint64_t cnt = 0;
                    if (!rd(&et, 4) || !rd(&cnt, 8)) return false;
                    for (uint64_t i = 0; i < cnt; ++i) if (!self(self, et)) return false;
                    return true;
                }
                default: return false;
            }
        };

        uint32_t ver = 0;
        uint64_t n_tensors = 0, n_kv = 0;
        if (!rd(&ver, 4) || !rd(&n_tensors, 8) || !rd(&n_kv, 8) || ver < 2 || ver > 3 || n_tensors > 256) {
            err = "invalid GGUF header for mHC-Q8 corrector";
            free_all();
            return false;
        }
        uint32_t hdr_n = 0, hdr_rank = 0, alignment = 32;
        float hdr_alpha = 1.0f;
        for (uint64_t i = 0; i < n_kv; ++i) {
            std::string key;
            uint32_t vt = 0;
            if (!rd_str(key) || !rd(&vt, 4)) { err = "truncated GGUF KV"; free_all(); return false; }
            if (key == "mhc_engram.hidden_dim" && vt == 4) { if (!rd(&hdr_n, 4)) { free_all(); return false; } }
            else if (key == "mhc_engram.rank" && vt == 4) { if (!rd(&hdr_rank, 4)) { free_all(); return false; } }
            else if (key == "mhc_engram.temp_scale" && vt == 6) { if (!rd(&hdr_alpha, 4)) { free_all(); return false; } }
            else if (key == "general.alignment" && vt == 4) { if (!rd(&alignment, 4)) { free_all(); return false; } }
            else { if (!skip_val(skip_val, vt)) { err = "failed skipping GGUF KV"; free_all(); return false; } }
        }
        if (static_cast<int>(hdr_n) != expected_N || hdr_rank == 0 || (hdr_rank % kQ8Block) != 0) {
            err = "GGUF mHC-Q8 geometry mismatch";
            free_all();
            return false;
        }
        N = static_cast<int>(hdr_n);
        rank = static_cast<int>(hdr_rank);
        temp_scale = hdr_alpha;

        struct TInfo { uint64_t ne = 1; uint32_t type = 0; uint64_t off = 0; };
        std::unordered_map<std::string, TInfo> tmap;
        for (uint64_t i = 0; i < n_tensors; ++i) {
            std::string name;
            uint32_t nd = 0;
            if (!rd_str(name) || !rd(&nd, 4) || nd > 4) { err = "truncated GGUF tensor info"; free_all(); return false; }
            TInfo ti{};
            for (uint32_t d = 0; d < nd; ++d) {
                uint64_t dim = 0;
                if (!rd(&dim, 8)) { free_all(); return false; }
                ti.ne *= dim;
            }
            if (!rd(&ti.type, 4) || !rd(&ti.off, 8)) { free_all(); return false; }
            tmap[name] = ti;
        }
        const uint64_t cur_pos = static_cast<uint64_t>(f.tellg());
        const uint64_t align_v = std::max<uint64_t>(1, alignment);
        const uint64_t data_base = ((cur_pos + align_v - 1) / align_v) * align_v;

        auto load_tensor_f = [&](const char* tname, size_t count, float*& dst) -> bool {
            auto it = tmap.find(tname);
            if (it == tmap.end() || it->second.ne != count) { err = std::string("missing GGUF tensor: ") + tname; return false; }
            std::vector<float> host(count);
            f.seekg(static_cast<std::streamoff>(data_base + it->second.off), std::ios::beg);
            if (!rd(host.data(), count * sizeof(float))) { err = std::string("short read GGUF: ") + tname; return false; }
            if (cudaMalloc(&dst, count * sizeof(float)) != cudaSuccess ||
                cudaMemcpy(dst, host.data(), count * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) {
                err = "CUDA upload failed for GGUF fp32";
                return false;
            }
            return true;
        };
        auto load_tensor_q8 = [&](const char* tname, size_t bytes, uint8_t*& dst) -> bool {
            auto it = tmap.find(tname);
            if (it == tmap.end()) { err = std::string("missing GGUF Q8 tensor: ") + tname; return false; }
            std::vector<uint8_t> host(bytes);
            f.seekg(static_cast<std::streamoff>(data_base + it->second.off), std::ios::beg);
            if (!rd(host.data(), bytes)) { err = std::string("short read GGUF Q8: ") + tname; return false; }
            if (cudaMalloc(&dst, bytes) != cudaSuccess ||
                cudaMemcpy(dst, host.data(), bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
                err = "CUDA upload failed for GGUF Q8";
                return false;
            }
            return true;
        };

        const size_t mhc_w_bytes = static_cast<size_t>(kMhcLogits) * (N / kQ8Block) * kQ8Bytes;
        const size_t w1_bytes = static_cast<size_t>(kOrders) * rank * (kOrderDim / kQ8Block) * kQ8Bytes;
        const size_t w2_bytes = static_cast<size_t>(kOrders) * N * (rank / kQ8Block) * kQ8Bytes;

        if (!load_tensor_f("mhc_engram.diag", static_cast<size_t>(N), d_diag) ||
            !load_tensor_f("mhc_engram.b2", static_cast<size_t>(N), d_b2) ||
            !load_tensor_q8("mhc_engram.mhc_w", mhc_w_bytes, d_mhc_w_q8) ||
            !load_tensor_f("mhc_engram.mhc_b", static_cast<size_t>(kMhcLogits), d_mhc_b) ||
            !load_tensor_q8("mhc_engram.w1", w1_bytes, d_w1_q8) ||
            !load_tensor_f("mhc_engram.b1", static_cast<size_t>(kOrders) * rank, d_b1) ||
            !load_tensor_q8("mhc_engram.w2", w2_bytes, d_w2_q8)) {
            free_all();
            return false;
        }
#ifdef STRATA_MUSE_D4Q4_AVAILABLE
        if (!q4d4_loaded_) {
            auto it = tmap.find("mhc_engram.q4d4_map");
            if (it != tmap.end() && it->second.ne > 0) {
                std::vector<uint8_t> map_buf(static_cast<size_t>(it->second.ne));
                f.seekg(static_cast<std::streamoff>(data_base + it->second.off), std::ios::beg);
                if (!rd(map_buf.data(), map_buf.size()) ||
                    d4q4_map_load_mem(map_buf.data(), map_buf.size(), &q4d4_map_) != 0) {
                    err = "failed to load embedded mhc_engram.q4d4_map from GGUF";
                    free_all();
                    return false;
                }
                q4d4_loaded_ = true;
            }
        }
#endif
        return alloc_scratch(err);
    }

    // SSD reads and dequantization are host-only. The caller keeps the token
    // history and pinned buffers exclusive until the gather has finished.
    void gather_features(int64_t start_pos, int rows) {
        if (!valid() || rows <= 0) return;
        const int n_rows = std::min(rows, kMaxRows);
        for (int r = 0; r < n_rows; ++r) {
            const size_t end = static_cast<size_t>(start_pos + r + 1);
            float* dst_row = h_feat + static_cast<size_t>(r) * kOrders * kOrderDim;
            if (end == 0 || end > tok_hist_.size()) {
                std::memset(dst_row, 0, sizeof(float) * kOrders * kOrderDim);
                h_valid[r] = 0.0f;
                continue;
            }
#ifdef STRATA_MUSE_D4Q4_AVAILABLE
            if (q4d4_loaded_) {
                // Dual-tokenizer aligned path: run hardened Q4D4 v2 stream over causal local suffix (<= 8 tokens)
                // to obtain exact DSV4.1 ctoks and 8-head Layer 1 & Layer 14 2/3/4-gram row IDs.
                d4q4_stream_t st;
                d4q4_stream_init(&st, &q4d4_map_);
                d4q4_step_out_t step_out{};
                const size_t w0 = (end > 8) ? (end - 8) : 0;
                bool has_lookup = false;
                d4q4_dse1_lookup_t last_lk{};
                for (size_t t = w0; t < end; ++t) {
                    d4q4_stream_push(&st, tok_hist_[t], &step_out);
                    if (step_out.lookup_count > 0) {
                        last_lk = step_out.lookups[step_out.lookup_count - 1];
                        has_lookup = true;
                    }
                }
                if (!has_lookup) {
                    std::memset(dst_row, 0, sizeof(float) * kOrders * kOrderDim);
                    h_valid[r] = 0.0f;
                    continue;
                }
                const uint32_t heads = std::max<uint32_t>(1u, q4d4_map_.heads);
                const float inv_heads = 1.0f / static_cast<float>(heads);
                float tmp256[kHeadDim];
                bool any_ok = false;
                for (int o = 0; o < kOrders; ++o) {
                    float* order_vec = dst_row + static_cast<size_t>(o) * kOrderDim;
                    std::memset(order_vec, 0, sizeof(float) * kOrderDim);
                    for (uint32_t h = 0; h < heads; ++h) {
                        const uint32_t col = static_cast<uint32_t>(o) * heads + h;
                        if (col >= last_lk.cols) break;
                        if (reader_.read_row(0, last_lk.row_ids[0][col], tmp256)) {
                            any_ok = true;
                            for (int i = 0; i < kHeadDim; ++i) order_vec[i] += tmp256[i];
                        }
                        if (reader_.read_row(1, last_lk.row_ids[1][col], tmp256)) {
                            any_ok = true;
                            for (int i = 0; i < kHeadDim; ++i) order_vec[kHeadDim + i] += tmp256[i];
                        }
                    }
                    for (int i = 0; i < kOrderDim; ++i) order_vec[i] *= inv_heads;
                    float ss = 0.0f;
                    for (int i = 0; i < kOrderDim; ++i) ss += order_vec[i] * order_vec[i];
                    const float inv = 1.0f / std::sqrt(ss / static_cast<float>(kOrderDim) + 1e-5f);
                    for (int i = 0; i < kOrderDim; ++i) order_vec[i] *= inv;
                }
                h_valid[r] = any_ok ? 1.0f : 0.0f;
            } else {
                const d4q4_dse1_lookup_t lk = muse_dse1_rows(tok_hist_, end);
                bool any_ok = false;
                for (int o = 0; o < kOrders; ++o) {
                    float* order_vec = dst_row + static_cast<size_t>(o) * kOrderDim;
                    const bool ok0 = reader_.read_row(0, lk.row_ids[0][o], order_vec);
                    const bool ok1 = reader_.read_row(1, lk.row_ids[1][o], order_vec + kHeadDim);
                    any_ok = any_ok || ok0 || ok1;
                    float ss = 0.0f;
                    for (int i = 0; i < kOrderDim; ++i) ss += order_vec[i] * order_vec[i];
                    const float inv = 1.0f / std::sqrt(ss / static_cast<float>(kOrderDim) + 1e-5f);
                    for (int i = 0; i < kOrderDim; ++i) order_vec[i] *= inv;
                }
                h_valid[r] = any_ok ? 1.0f : 0.0f;
            }
#else
            std::memset(dst_row, 0, sizeof(float) * kOrders * kOrderDim);
            h_valid[r] = 0.0f;
#endif
        }
    }

    void upload_gathered(int rows, cudaStream_t stream) {
        if (!valid() || rows <= 0) return;
        const int n_rows = std::min(rows, kMaxRows);
        if (cudaMemcpyAsync(d_feat, h_feat, static_cast<size_t>(n_rows) * kOrders * kOrderDim * sizeof(float),
                            cudaMemcpyHostToDevice, stream) != cudaSuccess ||
            cudaMemcpyAsync(d_valid, h_valid, static_cast<size_t>(n_rows) * sizeof(float),
                            cudaMemcpyHostToDevice, stream) != cudaSuccess) {
            throw std::runtime_error("Muse DSV4.1 Engram feature upload failed");
        }
    }

    void upload_features(int64_t start_pos, int rows, cudaStream_t stream) {
        gather_features(start_pos, rows);
        upload_gathered(rows, stream);
    }

    void apply(float* head, int rows, cudaStream_t stream) {
        if (!valid() || rows <= 0) return;
        const int n_rows = std::min(rows, kMaxRows);
        k_mhc_q8_gate<<<n_rows, 256, 0, stream>>>(head, d_mhc_w_q8, d_mhc_b, d_valid, d_coeffs, N);
        k_mhc_q8_proj1<<<n_rows * kOrders * rank, 32, 0, stream>>>(d_feat, d_w1_q8, d_b1, d_a1, rank);
        const int total = n_rows * N;
        const int blocks = (total + 255) / 256;
        k_mhc_q8_mix_apply<<<blocks, 256, 0, stream>>>(
            head, d_diag, d_b2, d_a1, d_w2_q8, d_coeffs, N, rank, n_rows);
    }
};

}  // namespace strata::muse_glimmer::mhc_engram
#endif
