#pragma once
// engine/src/glimmer/glimmer_qsa_engram.cuh - Official strata-glimmer wiring for:
//   1) DSV4.1-1214 DSE1 N-gram + 4-stream mHC-Q8 standalone GGUF/MGEC0001 corrector
//   2) QSA Sparse Attention Indexer (MGQSA001 sidecar + Light-Cone MuseCone temporal bound)

#include "glimmer_kernels.cuh"
#include "../muse_glimmer/muse_dsv41_mhc_q8.cuh"
#include "../muse_glimmer/muse_index.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace strata::glimmer {

// Warp-cooperative FP32 GEMV/GEMM: out[row, o] = dot(W[o, :], x[row, :]), O=640, H=6656
__global__ void k_glimmer_qsa_proj(const float* __restrict__ W, const float* __restrict__ x,
                                   float* __restrict__ out, int O, int H, int T) {
    const int o = blockIdx.x;
    const int row = blockIdx.y;
    if (o >= O || row >= T) return;
    const float* wr = W + static_cast<size_t>(o) * H;
    const float* xr = x + static_cast<size_t>(row) * H;
    float sum = 0.0f;
    for (int i = threadIdx.x; i < H; i += blockDim.x) {
        sum += wr[i] * xr[i];
    }
    __shared__ float smem[8];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    for (int d = 16; d > 0; d >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, d);
    if (lane == 0) smem[warp] = sum;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < (blockDim.x >> 5)) ? smem[lane] : 0.0f;
        for (int d = 16; d > 0; d >>= 1) v += __shfl_xor_sync(0xffffffffu, v, d);
        if (lane == 0) out[static_cast<size_t>(row) * O + o] = v;
    }
}

// Extract the last 128 channels (key slice) from [T, 640] projected matrix into contiguous [T, 128]
__global__ void k_glimmer_qsa_extract_k(const float* __restrict__ proj640, float* __restrict__ out128, int T) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = T * 128;
    if (idx >= total) return;
    const int row = idx >> 7;
    const int d = idx & 127;
    out128[idx] = proj640[static_cast<size_t>(row) * 640 + 512 + d];
}

// QSA-masked causal GQA decode (T=1, FP16 global KV, head_dim=128): 1 warp (32 threads) per query head
__global__ void k_glimmer_qsa_gqa_decode_fp16(
    const float* __restrict__ q,
    const __half* __restrict__ cache_k,
    const __half* __restrict__ cache_v,
    const uint8_t* __restrict__ page_mask,
    float* __restrict__ out,
    const int* __restrict__ d_pos,
    int n_head, int n_kv, int head_dim, float scale) {
    const int pos = *d_pos;
    const int h = blockIdx.x;
    if (h >= n_head) return;
    const int kv_h = h / (n_head / n_kv);
    const int lane = threadIdx.x; // 0..31, 4 dims/lane for head_dim=128

    const float* qr = q + static_cast<size_t>(h) * head_dim;
    float qv[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) qv[i] = qr[lane * 4 + i];

    float m_i = -1e30f;
    float l_i = 0.0f;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int t = 0; t <= pos; ++t) {
        if (!page_mask[t >> 2]) continue;
        const size_t off = (static_cast<size_t>(t) * n_kv + kv_h) * head_dim + lane * 4;
        float dot = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            dot += qv[i] * __half2float(cache_k[off + i]);
        }
        for (int d = 16; d > 0; d >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, d);
        const float score = dot * scale;
        const float m_new = fmaxf(m_i, score);
        const float alpha = __expf(m_i - m_new);
        const float beta = __expf(score - m_new);
        l_i = l_i * alpha + beta;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            acc[i] = acc[i] * alpha + beta * __half2float(cache_v[off + i]);
        }
        m_i = m_new;
    }

    const float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
    float* orow = out + static_cast<size_t>(h) * head_dim;
#pragma unroll
    for (int i = 0; i < 4; ++i) orow[lane * 4 + i] = acc[i] * inv_l;
}

// QSA-masked causal GQA decode (T=1, Q8_0 global KV, head_dim=128): 1 warp (32 threads) per query head
__global__ void k_glimmer_qsa_gqa_decode_q8(
    const float* __restrict__ q,
    const int8_t* __restrict__ cache_k8,
    const int8_t* __restrict__ cache_v8,
    const uint8_t* __restrict__ page_mask,
    float* __restrict__ out,
    const int* __restrict__ d_pos,
    int n_head, int n_kv, int head_dim, float scale) {
    const int pos = *d_pos;
    const int h = blockIdx.x;
    if (h >= n_head) return;
    const int kv_h = h / (n_head / n_kv);
    const int lane = threadIdx.x; // 0..31, 4 dims/lane -> grp = lane >> 3 (0..3)
    const int grp = lane >> 3;
    const int nv = n_kv * head_dim;
    const int stride = kernels::kv8_stride(n_kv, head_dim);

    const float* qr = q + static_cast<size_t>(h) * head_dim;
    float qv[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) qv[i] = qr[lane * 4 + i];

    float m_i = -1e30f;
    float l_i = 0.0f;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int t = 0; t <= pos; ++t) {
        if (!page_mask[t >> 2]) continue;
        const int8_t* kcell = cache_k8 + static_cast<size_t>(t) * stride;
        const int8_t* vcell = cache_v8 + static_cast<size_t>(t) * stride;
        const float dk = __half2float(reinterpret_cast<const __half*>(kcell + nv)[kv_h * 4 + grp]);
        const float dv = __half2float(reinterpret_cast<const __half*>(vcell + nv)[kv_h * 4 + grp]);
        const int base = kv_h * head_dim + lane * 4;
        float dot = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            dot += qv[i] * (static_cast<float>(kcell[base + i]) * dk);
        }
        for (int d = 16; d > 0; d >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, d);
        const float score = dot * scale;
        const float m_new = fmaxf(m_i, score);
        const float alpha = __expf(m_i - m_new);
        const float beta = __expf(score - m_new);
        l_i = l_i * alpha + beta;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            acc[i] = acc[i] * alpha + beta * (static_cast<float>(vcell[base + i]) * dv);
        }
        m_i = m_new;
    }

    const float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
    float* orow = out + static_cast<size_t>(h) * head_dim;
#pragma unroll
    for (int i = 0; i < 4; ++i) orow[lane * 4 + i] = acc[i] * inv_l;
}

// Per-GPU QSA Sparse Attention Indexer (MGQSA001 + Light-Cone MuseCone) for official strata-glimmer.
struct GlimmerQsaIndexer {
    struct LayerState {
        int dev = 0;
        float* projection = nullptr; // [640, 6656] FP32
        float* norms = nullptr;      // [256] FP32
        float* keys = nullptr;       // [cap_pages, 128] FP32
        float* scores = nullptr;     // [cap_pages] FP32
        strata::muse_glimmer::MuseCone* cone = nullptr;
        size_t cap_pages = 0;
    };

    struct DevScratch {
        float* projected = nullptr;   // [max_t, 640]
        float* proj_k128 = nullptr;   // [max_t, 128]
        uint64_t* ranks = nullptr;    // [mask_cap]
        uint8_t* page_mask = nullptr; // [mask_cap]
        size_t max_t = 0;
        size_t mask_cap = 0;
    };

    std::unordered_map<int, LayerState> layers;
    DevScratch scratch[2];
    bool loaded = false;
    bool lightcone_enabled = true;

    bool valid() const noexcept { return loaded && !layers.empty(); }

    void free_all() {
        for (auto& kv : layers) {
            auto& st = kv.second;
            (void)cudaSetDevice(st.dev);
            if (st.projection) cudaFree(st.projection);
            if (st.norms) cudaFree(st.norms);
            if (st.keys) cudaFree(st.keys);
            if (st.scores) cudaFree(st.scores);
            if (st.cone) cudaFree(st.cone);
        }
        layers.clear();
        for (int d = 0; d < 2; ++d) {
            if (scratch[d].projected || scratch[d].proj_k128 || scratch[d].ranks || scratch[d].page_mask) {
                (void)cudaSetDevice(d);
                if (scratch[d].projected) cudaFree(scratch[d].projected);
                if (scratch[d].proj_k128) cudaFree(scratch[d].proj_k128);
                if (scratch[d].ranks) cudaFree(scratch[d].ranks);
                if (scratch[d].page_mask) cudaFree(scratch[d].page_mask);
                scratch[d] = DevScratch{};
            }
        }
        loaded = false;
    }

    ~GlimmerQsaIndexer() { free_all(); }

    void reset() {
        if (!loaded) return;
        for (auto& kv : layers) {
            auto& st = kv.second;
            if (st.cone) {
                (void)cudaSetDevice(st.dev);
                (void)cudaMemset(st.cone, 0, sizeof(strata::muse_glimmer::MuseCone));
            }
        }
    }

    bool load(const std::string& path, int n_layers, int n_embd, int split_layer, int num_gpus) {
        free_all();
        if (path.empty() || path == "off") return false;
        constexpr size_t weights = 640u * 6656u;
        constexpr size_t stride = weights + 256u;
        std::ifstream f(path, std::ios::binary | std::ios::ate);
        char magic[8];
        if (n_layers != 52 || n_embd != 6656 || !f ||
            static_cast<size_t>(f.tellg()) != 8u + 13u * stride * 2u ||
            !f.seekg(0).read(magic, 8) || std::memcmp(magic, "MGQSA001", 8) != 0) {
            throw std::runtime_error("[glimmer] invalid Muse QSA sidecar or incompatible geometry: " + path);
        }
        const char* lc_gate = std::getenv("STRATA_HP_LIGHTCONE");
        lightcone_enabled = (!lc_gate || *lc_gate != '0');

        std::vector<uint16_t> raw(stride);
        std::vector<float> decoded(stride);
        for (int l = 3; l < n_layers; l += 4) {
            if (!f.seekg(8 + static_cast<std::streamoff>((l / 4) * stride * 2u))
                     .read(reinterpret_cast<char*>(raw.data()), static_cast<std::streamsize>(stride * 2u))) {
                throw std::runtime_error("[glimmer] truncated Muse QSA sidecar: " + path);
            }
            for (size_t i = 0; i < stride; ++i) {
                const uint32_t bits = static_cast<uint32_t>(raw[i]) << 16;
                std::memcpy(&decoded[i], &bits, sizeof(float));
            }
            const int dev = (num_gpus > 1 && l >= split_layer) ? 1 : 0;
            if (cudaSetDevice(dev) != cudaSuccess) return false;
            LayerState st;
            st.dev = dev;
            if (cudaMalloc(&st.projection, weights * sizeof(float)) != cudaSuccess ||
                cudaMalloc(&st.norms, 256u * sizeof(float)) != cudaSuccess) {
                free_all();
                throw std::runtime_error("[glimmer] OOM allocating QSA projection on GPU " + std::to_string(dev));
            }
            cudaMemcpy(st.projection, decoded.data(), weights * sizeof(float), cudaMemcpyHostToDevice);
            cudaMemcpy(st.norms, decoded.data() + weights, 256u * sizeof(float), cudaMemcpyHostToDevice);
            if (lightcone_enabled) {
                if (cudaMalloc(&st.cone, sizeof(strata::muse_glimmer::MuseCone)) == cudaSuccess) {
                    cudaMemset(st.cone, 0, sizeof(strata::muse_glimmer::MuseCone));
                }
            }
            layers.emplace(l, st);
        }
        loaded = true;
        std::fprintf(stderr, "[glimmer] QSA Indexer loaded: %s (%zu global layers, 512 pages x 4 tok, lightcone=%d)\n",
                     path.c_str(), layers.size(), lightcone_enabled ? 1 : 0);
        return true;
    }

    void ensure_layer_cap(LayerState& st, int pos_end) {
        const size_t want = static_cast<size_t>(pos_end / 4) + 2u;
        if (want <= st.cap_pages) return;
        const size_t next_cap = std::max(want * 2u, static_cast<size_t>(1024));
        float* next_keys = nullptr;
        if (cudaMalloc(&next_keys, next_cap * 128u * sizeof(float)) != cudaSuccess)
            throw std::runtime_error("[glimmer] OOM growing QSA key buffer");
        cudaMemset(next_keys, 0, next_cap * 128u * sizeof(float));
        if (st.keys && st.cap_pages > 0) {
            cudaMemcpy(next_keys, st.keys, st.cap_pages * 128u * sizeof(float), cudaMemcpyDeviceToDevice);
            cudaFree(st.keys);
        }
        st.keys = next_keys;
        if (st.cone) {
            float* next_scores = nullptr;
            if (cudaMalloc(&next_scores, next_cap * sizeof(float)) != cudaSuccess)
                throw std::runtime_error("[glimmer] OOM growing QSA lightcone score buffer");
            if (st.scores && st.cap_pages > 0) {
                cudaMemcpy(next_scores, st.scores, st.cap_pages * sizeof(float), cudaMemcpyDeviceToDevice);
                cudaFree(st.scores);
            }
            st.scores = next_scores;
        }
        st.cap_pages = next_cap;
    }

    void ensure_scratch(int dev, size_t T, size_t need_pages) {
        auto& sc = scratch[dev];
        if (T > sc.max_t) {
            const size_t nt = std::max(T, static_cast<size_t>(64));
            if (sc.projected) cudaFree(sc.projected);
            if (sc.proj_k128) cudaFree(sc.proj_k128);
            if (cudaMalloc(&sc.projected, nt * 640u * sizeof(float)) != cudaSuccess ||
                cudaMalloc(&sc.proj_k128, nt * 128u * sizeof(float)) != cudaSuccess)
                throw std::runtime_error("[glimmer] OOM allocating QSA scratch");
            sc.max_t = nt;
        }
        if (need_pages > sc.mask_cap) {
            const size_t nm = std::max(need_pages * 2u, static_cast<size_t>(1024));
            if (sc.ranks) cudaFree(sc.ranks);
            if (sc.page_mask) cudaFree(sc.page_mask);
            if (cudaMalloc(&sc.ranks, nm * sizeof(uint64_t)) != cudaSuccess ||
                cudaMalloc(&sc.page_mask, nm * sizeof(uint8_t)) != cudaSuccess)
                throw std::runtime_error("[glimmer] OOM allocating QSA mask scratch");
            sc.mask_cap = nm;
        }
    }

    // Update QSA page keys for [pos0, pos0 + T) on a global layer.
    // Returns non-null page_mask when T == 1 and completed pages > 512 (pos >= 2051).
    const uint8_t* update_and_select(int layer, const float* x_norm, int pos0, int T,
                                     float rms_eps, cudaStream_t stream) {
        auto it = layers.find(layer);
        if (it == layers.end() || T <= 0 || pos0 < 0) return nullptr;
        auto& st = it->second;
        const int pos_end = pos0 + T - 1;
        ensure_layer_cap(st, pos_end);
        const int pages = (pos_end + 1) / 4;
        ensure_scratch(st.dev, static_cast<size_t>(T), static_cast<size_t>(pages + 2));
        auto& sc = scratch[st.dev];

        k_glimmer_qsa_proj<<<dim3(640u, static_cast<unsigned>(T)), 256, 0, stream>>>(
            st.projection, x_norm, sc.projected, 640, 6656, T);

        if (T > 1) {
            const int total_k = T * 128;
            k_glimmer_qsa_extract_k<<<(total_k + 255) / 256, 256, 0, stream>>>(sc.projected, sc.proj_k128, T);
            const int p0 = pos0 / 4;
            const int p1 = pos_end / 4;
            const int n_pages = p1 - p0 + 1;
            strata::muse_glimmer::muse_index_append_keys<<<static_cast<unsigned>(n_pages), 128, 0, stream>>>(
                sc.proj_k128, st.keys, st.norms, pos0, T, rms_eps, nullptr, nullptr);
            return nullptr;
        }

        // T == 1 decode step
        strata::muse_glimmer::muse_index_update<<<1, 5, 0, stream>>>(
            sc.projected, st.keys, st.norms, pos0, rms_eps);
        if (pages <= 512) return nullptr;

        if (st.cone) {
            if (pos0 == 2051) cudaMemsetAsync(st.cone, 0, sizeof(strata::muse_glimmer::MuseCone), stream);
            strata::muse_glimmer::muse_cone_prepare<<<1, 1, 0, stream>>>(st.cone, sc.projected, st.keys, pages);
        }
        strata::muse_glimmer::muse_index_scores<<<(pages + 127) / 128, 128, 0, stream>>>(
            sc.projected, st.keys, sc.ranks, pages, st.cone, st.scores);
        strata::muse_glimmer::muse_index_mask<<<1, 256, 0, stream>>>(
            sc.ranks, sc.page_mask, pages, st.cone);
        return sc.page_mask;
    }
};

} // namespace strata::glimmer
