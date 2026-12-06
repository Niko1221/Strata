// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Strata Contributors
//
// engine/src/ergo/cuda/ergo_cuda_backend.cu - VRAM-bounded CUDA engine for Amazon-FMR/Ergo.
// Implements:
//   - Per-device hard VRAM budget and tracked allocator (never above the budget)
//   - Layers split over one or more GPUs; a layer's trunk stays resident in VRAM when it fits,
//     otherwise it is streamed per token through one trunk buffer (from host RAM or from disk)
//   - Routed experts: Tier-0 VRAM LRU per device -> Tier-1 pinned host RAM LRU -> Tier-2 parallel
//     direct shard reads
//   - Hybrid FP8 E4M3 / FP16 KV cache (constant-size SWA-512 + Global NoPE)
//   - Resident or chunked Layer 0 dense FFN and 262K LM head
//   - Full 1.1T-scale real GPU VRAM & kernel benchmark (--bench-full-scale)

#include "ergo_cuda_backend.hpp"
#include "ergo_cuda_kernels.cuh"
#include "../ergo_cpu_experts.hpp"
#include <atomic>
#include <thread>

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <list>
#include <memory>
#include <numeric>
#include <sstream>
#include <unordered_map>
#include <vector>

#if !defined(_WIN32)
#include <unistd.h>
#endif

namespace strata::ergo {

namespace {

inline bool ck(cudaError_t e, const char* what, std::string& err) {
    if (e == cudaSuccess) return true;
    err = std::string("CUDA error in ") + what + ": " + cudaGetErrorString(e);
    return false;
}

inline double ms_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

struct TrunkDevBuf {
    float*    attn_norm        = nullptr;  // [H]
    uint16_t* wqkv_bf16        = nullptr;  // [QKV, H]
    float*    q_norm           = nullptr;  // [HD]
    float*    k_norm           = nullptr;  // [HD]
    uint16_t* wo_bf16          = nullptr;  // [H, Q]
    float*    post_attn_norm   = nullptr;  // [H]
    float*    attn_resid_scale = nullptr;  // [H]
    float*    ffn_norm         = nullptr;  // [H]
    float*    post_ffn_norm    = nullptr;  // [H]
    float*    ffn_resid_scale  = nullptr;  // [H]
    uint16_t* gate_kernel_bf16 = nullptr;  // [E, H]
    uint16_t* shared_up_bf16   = nullptr;  // [ffn_w, H]
    uint16_t* shared_down_bf16 = nullptr;  // [H, ffn_w]
    float*    shared_out_norm  = nullptr;  // [H]
    // qm = 0: BF16 as stored. qm = 1: the four big matrices (wqkv, wo, shared_up, shared_down) hold int8
    // rows with one float scale per row. qm = 2: they hold MXFP4 (4-bit E2M1, [rows, cols/2]) with one
    // UE8M0 scale byte per 32 weights, the format of the routed experts. The *_bf16 pointers then point
    // at the quantised data and s_* at the scales.
    int       qm               = 0;
    float*    s_qkv            = nullptr;
    float*    s_wo             = nullptr;
    float*    s_su             = nullptr;
    float*    s_sd             = nullptr;
    uint8_t*  raw_base         = nullptr;
    size_t    raw_bytes        = 0;
};

// Trunk matrices quantised on the host for a q8 trunk buffer.
struct TrunkQ8Host {
    std::vector<int8_t>  qkv, wo, su, sd;
    std::vector<uint8_t> s_qkv, s_wo, s_su, s_sd;  // scale bytes (floats for int8, UE8M0 for MXFP4)
};

inline float bf16_bits_to_f32(uint16_t b) {
    const uint32_t u = static_cast<uint32_t>(b) << 16;
    float f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

// Symmetric 8-bit quantisation with one scale per row: w[r, c] ~ scale[r] * q[r, c], q in [-127, 127].
void quantize_rows_i8(const uint16_t* w, size_t rows, size_t cols, int8_t* q, float* scale) {
    for (size_t r = 0; r < rows; ++r) {
        const uint16_t* wr = w + r * cols;
        float mx = 0.0f;
        for (size_t c = 0; c < cols; ++c) {
            const float a = std::fabs(bf16_bits_to_f32(wr[c]));
            if (a > mx && a < 3.0e38f) mx = a;
        }
        const float sc = mx > 0.0f ? mx / 127.0f : 1.0f;
        const float inv = 1.0f / sc;
        int8_t* qr = q + r * cols;
        for (size_t c = 0; c < cols; ++c) {
            float v = bf16_bits_to_f32(wr[c]) * inv;
            v = v > 127.0f ? 127.0f : (v < -127.0f ? -127.0f : v);
            qr[c] = static_cast<int8_t>(std::lrintf(v));
        }
        scale[r] = sc;
    }
}

// Bytes of a quantised [rows, cols] matrix and of its scales for trunk mode qm (1 = int8, 2 = MXFP4).
inline size_t q_mat_bytes(int qm, size_t rows, size_t cols) { return qm == 2 ? rows * (cols / 2) : rows * cols; }
inline size_t q_scale_bytes(int qm, size_t rows, size_t cols) { return qm == 2 ? rows * (cols / 32) : rows * sizeof(float); }

void quantize_rows(int qm, const uint16_t* w, size_t rows, size_t cols, int8_t* q, uint8_t* scale) {
    if (qm == 1) {
        quantize_rows_i8(w, rows, cols, q, reinterpret_cast<float*>(scale));
        return;
    }
    std::vector<float> tmp(cols);
    for (size_t r = 0; r < rows; ++r) {
        const uint16_t* wr = w + r * cols;
        for (size_t c = 0; c < cols; ++c) tmp[c] = bf16_bits_to_f32(wr[c]);
        mxfp4_quantize_row_f32(tmp.data(), static_cast<int>(cols), reinterpret_cast<uint8_t*>(q) + r * (cols / 2),
                               scale + r * (cols / 32));
    }
}

void quantize_rows(int qm, const std::vector<uint16_t>& w, size_t rows, size_t cols, std::vector<int8_t>& q, std::vector<uint8_t>& scale) {
    q.resize(q_mat_bytes(qm, rows, cols));
    scale.resize(q_scale_bytes(qm, rows, cols));
    quantize_rows(qm, w.data(), rows, cols, q.data(), scale.data());
}

// Byte offsets of the trunk tensors inside one trunk allocation.
struct TrunkOffsets {
    size_t an, qkv, qn, kn, wo, pan, ars, fn, pfn, frs, gk, su, sd, son, sq, sw, ssu, ssd, total;
};

TrunkOffsets trunk_offsets(const ErgoConfig& cfg, size_t ffn_w, bool has_gate, int qm = 0) {
    auto mat = [&](size_t rows, size_t cols) { return qm ? q_mat_bytes(qm, rows, cols) : rows * cols * sizeof(uint16_t); };
    const size_t H   = static_cast<size_t>(cfg.hidden_size);
    const size_t QKV = static_cast<size_t>(cfg.qkv_dim());
    const size_t Q   = static_cast<size_t>(cfg.q_dim());
    const size_t HD  = static_cast<size_t>(cfg.head_dim);
    const size_t E   = has_gate ? static_cast<size_t>(cfg.num_experts) : 0;
    size_t off = 0;
    auto push = [&](size_t bytes) -> size_t {
        off = static_cast<size_t>(align_up_u64(off, 256ULL));
        const size_t cur = off;
        off += bytes;
        return cur;
    };
    TrunkOffsets o{};
    o.an  = push(H * sizeof(float));
    o.qkv = push(mat(QKV, H));
    o.qn  = push(HD * sizeof(float));
    o.kn  = push(HD * sizeof(float));
    o.wo  = push(mat(H, Q));
    o.pan = push(H * sizeof(float));
    o.ars = push(H * sizeof(float));
    o.fn  = push(H * sizeof(float));
    o.pfn = push(H * sizeof(float));
    o.frs = push(H * sizeof(float));
    o.gk  = push(E * H * sizeof(uint16_t));
    o.su  = push(mat(ffn_w, H));
    o.sd  = push(mat(H, ffn_w));
    o.son = push(H * sizeof(float));
    if (qm) {
        o.sq  = push(q_scale_bytes(qm, QKV, H));
        o.sw  = push(q_scale_bytes(qm, H, Q));
        o.ssu = push(q_scale_bytes(qm, ffn_w, H));
        o.ssd = push(q_scale_bytes(qm, H, ffn_w));
    }
    o.total = static_cast<size_t>(align_up_u64(off, 4096ULL));
    return o;
}

// Trunk GEMV: BF16 rows, or int8 rows with a scale per row when the buffer was quantised.
inline void trunk_gemv(cudaStream_t cs, int qm, const uint16_t* w, const float* scale, const float* x, float* y,
                       int rows, int cols, int accum) {
    if (qm == 2) {
        cuda::k_mxfp4_gemv_f32<<<(rows + 3) / 4, 128, 0, cs>>>(reinterpret_cast<const uint8_t*>(w),
            reinterpret_cast<const uint8_t*>(scale), x, y, rows, cols);  // never used with accum
    } else if (qm == 1) {
        cuda::k_i8_gemv_f32<<<(rows + 3) / 4, 128, 0, cs>>>(reinterpret_cast<const int8_t*>(w), scale, x, y, rows, cols, accum);
    } else {
        cuda::k_bf16_gemv_f32<<<(rows + 3) / 4, 128, 0, cs>>>(w, x, y, rows, cols, accum);
    }
}

struct KvLayerDev {
    bool   is_swa   = true;
    int    cap      = 0;
    void*  k        = nullptr;
    void*  v        = nullptr;
    float* k_scales = nullptr;  // only when FP8
    float* v_scales = nullptr;  // only when FP8
};

struct VramLruEntry {
    uint64_t key  = 0;
    int      slot = -1;
};

struct RamLruEntry {
    uint64_t key  = 0;
    int      slot = -1;
    std::shared_ptr<ErgoIoPool::Batch> batch;  // set while the disk read is running
};

// One GPU: stream, tracked allocations, activations, its expert cache and (if needed) a trunk stream buffer.
struct DevCtx {
    int          dev = 0;
    std::string  name;
    uint64_t     budget  = 0;
    uint64_t     tracked = 0;
    uint64_t     measured = 0;
    cudaStream_t cs = nullptr;
    std::vector<void*> ptrs;

    float* d_x        = nullptr;  // [H]
    float* d_cur      = nullptr;  // [H]
    float* d_qkv      = nullptr;  // [QKV]
    float* d_attn_out = nullptr;  // [Q]
    float* d_ffn_inp  = nullptr;  // [H]
    float* d_ffn_out  = nullptr;  // [H]
    float* d_rlogits  = nullptr;  // [E]
    float* d_e_hid    = nullptr;  // [max(I_moe, SH, I_dense)]
    float* d_e_out    = nullptr;  // [H]
    float* d_scores   = nullptr;  // [NH * max context] attention scores
    float* d_att_part = nullptr;  // [NH * kAttnChunks * (HD + 2)] partial softmax sums, chunk sums, head max

    bool        has_stream = false;
    TrunkDevBuf stream_buf{};

    uint8_t* expert_pool  = nullptr;  // [expert_slots * stride]
    int      expert_slots = 0;
    uint8_t* transient    = nullptr;  // [upload_per_layer * stride] experts uploaded for one use only
    std::list<VramLruEntry> lru;
    std::unordered_map<uint64_t, std::list<VramLruEntry>::iterator> map;
    std::vector<int> free_slots;

    int first_layer = 0;
    int n_layers    = 0;
    int n_resident  = 0;
};

struct LayerState {
    int  dev_idx  = 0;
    bool resident = false;
    bool is_dense = false;
    TrunkDevBuf tb{};  // resident weights (unused when streamed)
    KvLayerDev  kv{};
    std::vector<float> router_bias;
    const ErgoExpertLayout* lay = nullptr;
    // Host RAM copy for streamed layers (when the host trunk cache is on).
    std::unique_ptr<ErgoLayerTrunkHost> host;
    std::vector<uint16_t> dense_up_h, dense_dn_h;
};

}  // namespace

struct ErgoCudaEngine::Impl {
    ErgoWeightStore* store = nullptr;
    ErgoConfig cfg{};
    ErgoRuntimeOpts opts{};
    ErgoVramPlan plan{};
    ErgoCudaTelemetry tel{};

    std::vector<DevCtx> devs;
    std::vector<LayerState> layers;
    std::unique_ptr<ErgoIoPool> pool;

    size_t stride = 0;  // bytes of one expert slot (RAM and VRAM)

    // Tier-1 host RAM expert cache (pinned when the driver allows it).
    uint8_t* ram_pool   = nullptr;
    bool     ram_pinned = false;
    int      ram_slots  = 0;
    std::list<RamLruEntry> ram_lru;
    std::unordered_map<uint64_t, std::list<RamLruEntry>::iterator> ram_map;
    std::vector<int> ram_free;

    // LM head + final norm live on the last device.
    uint16_t* lm_resident   = nullptr;  // [V, H] when resident (int8 rows with a q8 trunk)
    float*    lm_scale_dev  = nullptr;  // [V] row scales of an int8 LM head
    uint16_t* lm_chunk_dev  = nullptr;  // [lm_head_chunk_rows, H] when streamed
    int       lm_chunk_rows = 0;
    std::vector<uint16_t> lm_host;      // host copy of output.weight for the streamed head
    float*    final_norm_dev = nullptr; // [H]
    float*    d_logits       = nullptr; // [V]

    // CPU expert path: experts that are not in VRAM are computed on the CPU from the host RAM tier.
    bool   cpu_experts = false;
    std::unique_ptr<ErgoIoPool> cpu_pool;
    int    cpu_threads = 1;
    float* h_cur  = nullptr;            // pinned [H] FFN input of the current layer
    float* h_eacc = nullptr;            // pinned [H] sum of the CPU experts
    float* h_racc = nullptr;            // pinned [n_devices * H] expert sums handed back by other devices
    std::vector<float> cpu_out;         // [K * H]
    std::vector<float> cpu_hid;         // [K * I]
    std::vector<uint16_t> freq;         // [L * E] recent use count per expert (halved now and then)
    uint64_t tokens_seen = 0;

    bool   host_cache = false;          // streamed trunks are kept in host RAM
    int    dense_chunk_rows = 0;
    float* h_x       = nullptr;         // pinned [H] (embedding row and device hops)
    float* h_rlogits = nullptr;         // pinned [E]

    // --bench-full-scale only: second trunk buffer and the miss staging ring of the 12 GB plan.
    TrunkDevBuf bench_trunk2{};
    uint8_t*    bench_staging = nullptr;

    ~Impl() { release(); }

    void release() {
        cpu_pool.reset();
        pool.reset();
        if (h_cur)  { cudaFreeHost(h_cur);  h_cur = nullptr; }
        if (h_eacc) { cudaFreeHost(h_eacc); h_eacc = nullptr; }
        if (h_racc) { cudaFreeHost(h_racc); h_racc = nullptr; }
        for (auto& c : devs) {
            cudaSetDevice(c.dev);
            if (c.cs) { cudaStreamSynchronize(c.cs); cudaStreamDestroy(c.cs); c.cs = nullptr; }
            for (void* p : c.ptrs) {
                if (p) cudaFree(p);
            }
            c.ptrs.clear();
        }
        if (ram_pool) {
            if (ram_pinned) cudaFreeHost(ram_pool);
            else            std::free(ram_pool);
            ram_pool = nullptr;
        }
        if (h_x)       { cudaFreeHost(h_x);       h_x = nullptr; }
        if (h_rlogits) { cudaFreeHost(h_rlogits); h_rlogits = nullptr; }
        devs.clear();
        layers.clear();
        ram_lru.clear();
        ram_map.clear();
        ram_free.clear();
        lm_host.clear();
        lm_resident = nullptr;
        lm_scale_dev = nullptr;
        lm_chunk_dev = nullptr;
    }

    template <typename T>
    bool alloc_dev(DevCtx& c, T*& ptr, size_t count, const char* tag, std::string& err) {
        const size_t bytes = static_cast<size_t>(align_up_u64(count * sizeof(T), 256ULL));
        if (c.tracked + bytes > c.budget) {
            err = std::string("VRAM budget exceeded allocating ") + tag + " on device " + std::to_string(c.dev) +
                  " (tracked=" + std::to_string(c.tracked / (1024 * 1024)) +
                  " MiB + " + std::to_string(bytes / (1024 * 1024)) +
                  " MiB > budget=" + std::to_string(c.budget / (1024 * 1024)) + " MiB)";
            return false;
        }
        void* raw = nullptr;
        if (!ck(cudaMalloc(&raw, bytes), tag, err)) return false;
        c.ptrs.push_back(raw);
        c.tracked += bytes;
        ptr = static_cast<T*>(raw);
        return true;
    }

    bool alloc_trunk_buf(DevCtx& c, TrunkDevBuf& tb, size_t ffn_w, bool has_gate, std::string& err, int qm = 0) {
        const TrunkOffsets o = trunk_offsets(cfg, ffn_w, has_gate, qm);
        tb.qm = qm;
        tb.raw_bytes = o.total;
        if (!alloc_dev(c, tb.raw_base, tb.raw_bytes, "trunk", err)) return false;
        auto at = [&](size_t off) -> uint8_t* { return tb.raw_base + off; };
        tb.attn_norm        = reinterpret_cast<float*>(at(o.an));
        tb.wqkv_bf16        = reinterpret_cast<uint16_t*>(at(o.qkv));
        tb.q_norm           = reinterpret_cast<float*>(at(o.qn));
        tb.k_norm           = reinterpret_cast<float*>(at(o.kn));
        tb.wo_bf16          = reinterpret_cast<uint16_t*>(at(o.wo));
        tb.post_attn_norm   = reinterpret_cast<float*>(at(o.pan));
        tb.attn_resid_scale = reinterpret_cast<float*>(at(o.ars));
        tb.ffn_norm         = reinterpret_cast<float*>(at(o.fn));
        tb.post_ffn_norm    = reinterpret_cast<float*>(at(o.pfn));
        tb.ffn_resid_scale  = reinterpret_cast<float*>(at(o.frs));
        tb.gate_kernel_bf16 = reinterpret_cast<uint16_t*>(at(o.gk));
        tb.shared_up_bf16   = reinterpret_cast<uint16_t*>(at(o.su));
        tb.shared_down_bf16 = reinterpret_cast<uint16_t*>(at(o.sd));
        tb.shared_out_norm  = reinterpret_cast<float*>(at(o.son));
        if (qm) {
            tb.s_qkv = reinterpret_cast<float*>(at(o.sq));
            tb.s_wo  = reinterpret_cast<float*>(at(o.sw));
            tb.s_su  = reinterpret_cast<float*>(at(o.ssu));
            tb.s_sd  = reinterpret_cast<float*>(at(o.ssd));
        }
        return true;
    }

    // --- sizes used by the planner (must match the allocations below) ---

    uint64_t kv_layer_bytes(int il) const {
        const uint64_t cap = cfg.is_swa_layer(il) ? static_cast<uint64_t>(cfg.local_attention_window)
                                                  : static_cast<uint64_t>(std::max(1, opts.max_seq_len));
        const uint64_t kv_dim = static_cast<uint64_t>(cfg.kv_dim());
        if (opts.kv_dtype == KvDtype::FP8_E4M3) {
            return 2ULL * align_up_u64(cap * kv_dim, 256ULL) +
                   2ULL * align_up_u64(cap * static_cast<uint64_t>(cfg.num_key_value_heads) * sizeof(float), 256ULL);
        }
        return 2ULL * align_up_u64(cap * kv_dim * 2ULL, 256ULL);
    }

    size_t hid_width() const {
        return static_cast<size_t>(std::max({cfg.moe_intermediate_size, cfg.shared_intermediate_size,
                                             cfg.first_dense_intermediate_size}));
    }

    size_t scores_len() const {
        const int max_ctx = std::max(cfg.local_attention_window, std::max(1, opts.max_seq_len));
        return static_cast<size_t>(cfg.num_attention_heads) * static_cast<size_t>(max_ctx);
    }

    static constexpr int kAttnChunks = 128;  // most token chunks the softmax pass is split into
    size_t att_part_len() const {
        return static_cast<size_t>(cfg.num_attention_heads) * kAttnChunks * (static_cast<size_t>(cfg.head_dim) + 2);
    }

    // Decode attention for one layer: scores for every (token, head), then softmax + V mix per head.
    void launch_attention(DevCtx& c, const KvLayerDev& kv, const float* q_ptr, int start_p, int n_ctx, bool is_fp8) {
        const int HD  = cfg.head_dim;
        const int NH  = cfg.num_attention_heads;
        const int NKV = cfg.num_key_value_heads;
        const int GRP = cfg.num_kv_groups();
        if (HD > 256) {  // the two-pass kernels keep one head in 256 floats of shared memory
            cuda::k_gqa_attn_decode_f32<<<NH, 128, 0, c.cs>>>(
                q_ptr, kv.k, kv.v, kv.k_scales, kv.v_scales, c.d_attn_out,
                NKV, GRP, HD, start_p, n_ctx, kv.cap, kv.is_swa ? 1 : 0, is_fp8 ? 1 : 0);
            return;
        }
        const int tb = 128;
        const dim3 grid(static_cast<unsigned>((n_ctx + tb - 1) / tb), static_cast<unsigned>(NH));
        cuda::k_gqa_attn_scores_f32<<<grid, tb, 0, c.cs>>>(
            q_ptr, kv.k, kv.k_scales, c.d_scores, NKV, GRP, HD, start_p, n_ctx, kv.cap, kv.is_swa ? 1 : 0, is_fp8 ? 1 : 0);
        const int mb = std::max(32, ((HD + 31) / 32) * 32);
        const int chunk = std::max(64, (n_ctx + kAttnChunks - 1) / kAttnChunks);
        const int n_chunks = (n_ctx + chunk - 1) / chunk;
        float* part_acc = c.d_att_part;
        float* part_l   = c.d_att_part + static_cast<size_t>(NH) * kAttnChunks * HD;
        float* maxv     = part_l + static_cast<size_t>(NH) * kAttnChunks;
        cuda::k_gqa_attn_max_f32<<<NH, 256, 0, c.cs>>>(c.d_scores, maxv, n_ctx);
        const dim3 pgrid(static_cast<unsigned>(n_chunks), static_cast<unsigned>(NH));
        cuda::k_gqa_attn_mix_part_f32<<<pgrid, mb, 0, c.cs>>>(
            c.d_scores, maxv, kv.v, kv.v_scales, part_acc, part_l, NKV, GRP, HD, start_p, n_ctx, kv.cap,
            kv.is_swa ? 1 : 0, is_fp8 ? 1 : 0, chunk, n_chunks);
        cuda::k_gqa_attn_reduce_f32<<<NH, mb, 0, c.cs>>>(part_acc, part_l, c.d_attn_out, HD, n_chunks);
    }

    uint64_t act_bytes(bool is_last) const {
        const uint64_t H = static_cast<uint64_t>(cfg.hidden_size);
        auto a = [](uint64_t n) { return align_up_u64(n * sizeof(float), 256ULL); };
        uint64_t b = 6ULL * a(H) + a(static_cast<uint64_t>(cfg.qkv_dim())) + a(static_cast<uint64_t>(cfg.q_dim())) +
                     a(static_cast<uint64_t>(cfg.num_experts)) + a(hid_width()) + a(static_cast<uint64_t>(scores_len())) + a(static_cast<uint64_t>(att_part_len()));
        if (is_last) b += a(H) + a(static_cast<uint64_t>(cfg.vocab_size));
        return b;
    }

    // Quantised trunk matrices for resident layers and the resident LM head (streamed layers stay BF16):
    // 0 = off, 1 = int8, 2 = MXFP4.
    int trunk_q8() const { return opts.trunk_dtype; }

    uint64_t resident_trunk_bytes(int il) const {
        const bool dense = cfg.is_dense_layer(il);
        return trunk_offsets(cfg, static_cast<size_t>(dense ? cfg.first_dense_intermediate_size : cfg.shared_intermediate_size),
                             !dense, trunk_q8()).total;
    }

    uint64_t stream_trunk_bytes() const {
        return trunk_offsets(cfg, static_cast<size_t>(std::max(cfg.shared_intermediate_size, dense_chunk_rows)), true).total;
    }

    bool open_devices(std::string& err) {
        std::vector<int> ids = opts.devices;
        if (ids.empty()) ids.push_back(opts.device_id);
        devs.resize(ids.size());
        for (size_t i = 0; i < ids.size(); ++i) {
            DevCtx& c = devs[i];
            c.dev = ids[i];
            if (!ck(cudaSetDevice(c.dev), "cudaSetDevice", err)) return false;
            cudaDeviceProp prop{};
            if (!ck(cudaGetDeviceProperties(&prop, c.dev), "cudaGetDeviceProperties", err)) return false;
            size_t free_b = 0, total_b = 0;
            if (!ck(cudaMemGetInfo(&free_b, &total_b), "cudaMemGetInfo", err)) return false;
            c.name = prop.name;
            c.measured = static_cast<uint64_t>(free_b);  // free before our allocations
            if (i == 0) {
                tel.device_name        = prop.name;
                tel.sm_major           = prop.major;
                tel.sm_minor           = prop.minor;
                tel.device_total_bytes = static_cast<uint64_t>(total_b);
            }
            // Safety cap: never above min(user budget, free VRAM - 512 MiB). A budget of 0 means "all free".
            const uint64_t safe_free_mib = (free_b > 512ULL * 1024 * 1024)
                ? ((free_b - 512ULL * 1024 * 1024) / (1024ULL * 1024ULL))
                : (free_b / (1024ULL * 1024ULL));
            const uint64_t mib = (opts.vram_budget_mib == 0) ? safe_free_mib : std::min(opts.vram_budget_mib, safe_free_mib);
            c.budget = mib * 1024ULL * 1024ULL;
            if (!ck(cudaStreamCreateWithFlags(&c.cs, cudaStreamNonBlocking), "stream", err)) return false;
        }
        return true;
    }

    bool alloc_acts(DevCtx& c, std::string& err) {
        const size_t H = static_cast<size_t>(cfg.hidden_size);
        if (!alloc_dev(c, c.d_x,        H, "d_x", err)) return false;
        if (!alloc_dev(c, c.d_cur,      H, "d_cur", err)) return false;
        if (!alloc_dev(c, c.d_qkv,      static_cast<size_t>(cfg.qkv_dim()), "d_qkv", err)) return false;
        if (!alloc_dev(c, c.d_attn_out, static_cast<size_t>(cfg.q_dim()), "d_attn_out", err)) return false;
        if (!alloc_dev(c, c.d_ffn_inp,  H, "d_ffn_inp", err)) return false;
        if (!alloc_dev(c, c.d_ffn_out,  H, "d_ffn_out", err)) return false;
        if (!alloc_dev(c, c.d_rlogits,  static_cast<size_t>(cfg.num_experts), "d_rlogits", err)) return false;
        if (!alloc_dev(c, c.d_e_hid,    hid_width(), "d_e_hid", err)) return false;
        if (!alloc_dev(c, c.d_e_out,    H, "d_e_out", err)) return false;
        if (!alloc_dev(c, c.d_scores,   scores_len(), "d_scores", err)) return false;
        if (!alloc_dev(c, c.d_att_part, att_part_len(), "d_att_part", err)) return false;
        return true;
    }

    bool alloc_kv(DevCtx& c, int il, KvLayerDev& kv, std::string& err) {
        const bool is_fp8 = (opts.kv_dtype == KvDtype::FP8_E4M3);
        const size_t kv_dim = static_cast<size_t>(cfg.kv_dim());
        const size_t n_kvh  = static_cast<size_t>(cfg.num_key_value_heads);
        kv.is_swa = cfg.is_swa_layer(il);
        kv.cap    = kv.is_swa ? cfg.local_attention_window : std::max(1, opts.max_seq_len);
        const size_t elems = static_cast<size_t>(kv.cap) * kv_dim;
        if (is_fp8) {
            uint8_t* kp = nullptr; uint8_t* vp = nullptr;
            if (!alloc_dev(c, kp, elems, "kv_k_fp8", err)) return false;
            if (!alloc_dev(c, vp, elems, "kv_v_fp8", err)) return false;
            if (!alloc_dev(c, kv.k_scales, static_cast<size_t>(kv.cap) * n_kvh, "kv_ks", err)) return false;
            if (!alloc_dev(c, kv.v_scales, static_cast<size_t>(kv.cap) * n_kvh, "kv_vs", err)) return false;
            kv.k = kp; kv.v = vp;
        } else {
            uint16_t* kp = nullptr; uint16_t* vp = nullptr;
            if (!alloc_dev(c, kp, elems, "kv_k_fp16", err)) return false;
            if (!alloc_dev(c, vp, elems, "kv_v_fp16", err)) return false;
            kv.k = kp; kv.v = vp;
        }
        return true;
    }

    void init_expert_cache(DevCtx& c, int slots) {
        c.expert_slots = slots;
        c.free_slots.resize(static_cast<size_t>(slots));
        for (int i = 0; i < slots; ++i) c.free_slots[i] = slots - 1 - i;
    }

    // Decide which device runs which layer and which layers stay resident, then allocate everything.
    bool plan_and_alloc(std::string& err) {
        const int L = cfg.num_hidden_layers;
        const int n_dev = static_cast<int>(devs.size());
        const int K = cfg.num_experts_per_tok;
        const int min_slots = std::max(2, 2 * K);
        const uint64_t H = static_cast<uint64_t>(cfg.hidden_size);
        if (trunk_q8() == 2 && (cfg.hidden_size % 32 || cfg.q_dim() % 32 || cfg.shared_intermediate_size % 32 ||
                                cfg.first_dense_intermediate_size % 32)) {
            err = "--trunk-dtype mxfp4 needs hidden, attention and FFN widths that are multiples of 32.";
            return false;
        }
        const uint64_t lm_res_bytes = trunk_q8()
            ? align_up_u64(q_mat_bytes(trunk_q8(), static_cast<size_t>(cfg.vocab_size), H) + 1, 256ULL) +
              align_up_u64(q_scale_bytes(trunk_q8(), static_cast<size_t>(cfg.vocab_size), H), 256ULL)
            : align_up_u64(static_cast<uint64_t>(cfg.vocab_size) * H * 2ULL, 256ULL);
        const uint64_t lm_chunk_bytes = align_up_u64(static_cast<uint64_t>(lm_chunk_rows) * H * 2ULL, 256ULL);
        const uint64_t min_cache = static_cast<uint64_t>(min_slots) * stride;

        layers.clear();
        layers.resize(static_cast<size_t>(L));
        std::vector<int> assign(static_cast<size_t>(L), -1);
        std::vector<char> resident(static_cast<size_t>(L), 0);
        bool lm_res = false;
        int n_used = 0;

        // Greedy contiguous placement of fully resident layers over the first `nu` devices.
        // `hold[d]` is VRAM kept back on device d for the expert cache beyond the minimum.
        auto try_resident = [&](int nu, const std::vector<uint64_t>& hold, std::vector<int>& out) -> bool {
            std::vector<uint64_t> rem(static_cast<size_t>(nu));
            for (int d = 0; d < nu; ++d) {
                uint64_t fixed = act_bytes(d == nu - 1) + min_cache + hold[static_cast<size_t>(d)];
                if (d == nu - 1) fixed += lm_res_bytes;
                if (devs[d].budget < fixed) return false;
                rem[d] = devs[d].budget - fixed;
            }
            int d = 0;
            int on_dev = 0;
            for (int il = 0; il < L; ++il) {
                const uint64_t need = kv_layer_bytes(il) + resident_trunk_bytes(il);
                while (d < nu && (rem[d] < need || (opts.layers_per_device > 0 && on_dev >= opts.layers_per_device))) {
                    ++d;
                    on_dev = 0;
                }
                if (d == nu) return false;
                rem[d] -= need;
                ++on_dev;
                out[static_cast<size_t>(il)] = d;
            }
            return d == nu - 1;  // the last layer must sit on the device that holds the LM head
        };

        if (opts.trunk_mode != 1) {
            // Use as many devices as possible: once every trunk is resident, all VRAM that is left holds
            // routed experts, and a device hop costs only one small copy.
            uint64_t need_total = 0;
            for (int il = 0; il < L; ++il) need_total += kv_layer_bytes(il) + resident_trunk_bytes(il);
            for (int nu = n_dev; nu >= 1 && n_used == 0; --nu) {
                std::vector<uint64_t> have(static_cast<size_t>(nu), 0ULL);
                uint64_t have_total = 0;
                bool fits = true;
                for (int d = 0; d < nu; ++d) {
                    const uint64_t fixed = act_bytes(d == nu - 1) + min_cache + (d == nu - 1 ? lm_res_bytes : 0ULL);
                    if (devs[d].budget < fixed) { fits = false; break; }
                    have[d] = devs[d].budget - fixed;
                    have_total += have[d];
                }
                if (!fits || have_total < need_total) continue;
                // Keep back the spare VRAM in proportion to each device's size, so that every device ends up
                // with about the same expert cache per layer it runs.
                const uint64_t spare = have_total - need_total;
                std::vector<uint64_t> hold(static_cast<size_t>(nu), 0ULL);
                for (int d = 0; d + 1 < nu; ++d) {
                    hold[d] = static_cast<uint64_t>(static_cast<double>(have[d]) * static_cast<double>(spare) /
                                                    static_cast<double>(have_total) * 0.95);
                }
                std::vector<uint64_t> none(static_cast<size_t>(nu), 0ULL);
                std::vector<int> a(static_cast<size_t>(L), -1);
                if (!try_resident(nu, hold, a) && !try_resident(nu, none, a)) continue;
                assign = a;
                std::fill(resident.begin(), resident.end(), 1);
                lm_res = true;
                n_used = nu;
            }
            if (n_used == 0 && opts.trunk_mode == 2) {
                err = "The trunk of all layers does not fit in VRAM on the chosen devices (--trunk resident).";
                return false;
            }
        }

        if (n_used == 0) {
            // Streaming layout: every device keeps one trunk stream buffer; layers are split evenly.
            n_used = n_dev;
            std::vector<uint64_t> rem(static_cast<size_t>(n_dev));
            for (int d = 0; d < n_dev; ++d) {
                uint64_t fixed = act_bytes(d == n_dev - 1) + min_cache + stream_trunk_bytes();
                if (d == n_dev - 1) fixed += lm_chunk_bytes;
                if (devs[d].budget < fixed) {
                    err = "Fixed working set exceeds the VRAM budget on device " + std::to_string(devs[d].dev) +
                          "; reduce --ctx or --lm-head-chunk.";
                    return false;
                }
                rem[d] = devs[d].budget - fixed;
            }
            for (int il = 0; il < L; ++il) {
                const int d = std::min(n_dev - 1, static_cast<int>((static_cast<int64_t>(il) * n_dev) / L));
                assign[static_cast<size_t>(il)] = d;
                const uint64_t need = kv_layer_bytes(il);
                if (rem[d] < need) {
                    err = "KV cache does not fit the VRAM budget on device " + std::to_string(devs[d].dev) +
                          "; reduce --ctx or use --kv-dtype fp8.";
                    return false;
                }
                rem[d] -= need;
            }
            if (opts.trunk_mode == 0) {
                // Keep as many layers resident as fit (each one saves its whole upload on every token).
                for (int il = 0; il < L; ++il) {
                    const int d = assign[static_cast<size_t>(il)];
                    const uint64_t need = resident_trunk_bytes(il);
                    if (rem[d] >= need) {
                        rem[d] -= need;
                        resident[static_cast<size_t>(il)] = 1;
                    }
                }
            }
        }

        // --- allocate ---
        for (int d = 0; d < n_used; ++d) {
            DevCtx& c = devs[d];
            if (!ck(cudaSetDevice(c.dev), "cudaSetDevice", err)) return false;
            if (!alloc_acts(c, err)) return false;
            c.first_layer = -1;
            bool any_stream = false;
            for (int il = 0; il < L; ++il) {
                if (assign[static_cast<size_t>(il)] != d) continue;
                if (c.first_layer < 0) c.first_layer = il;
                ++c.n_layers;
                LayerState& ls = layers[static_cast<size_t>(il)];
                ls.dev_idx  = d;
                ls.is_dense = cfg.is_dense_layer(il);
                ls.resident = resident[static_cast<size_t>(il)] != 0;
                if (!alloc_kv(c, il, ls.kv, err)) return false;
                if (ls.resident) {
                    const size_t w = static_cast<size_t>(ls.is_dense ? cfg.first_dense_intermediate_size : cfg.shared_intermediate_size);
                    if (!alloc_trunk_buf(c, ls.tb, w, !ls.is_dense, err, trunk_q8())) return false;
                    ++c.n_resident;
                } else {
                    any_stream = true;
                }
            }
            if (any_stream) {
                if (!alloc_trunk_buf(c, c.stream_buf, static_cast<size_t>(std::max(cfg.shared_intermediate_size, dense_chunk_rows)), true, err)) return false;
                c.has_stream = true;
            }
            if (d == n_used - 1) {
                if (lm_res) {
                    if (trunk_q8()) {
                        // int8 rows: half the elements of the BF16 head, plus one scale per row.
                        const size_t Vv = static_cast<size_t>(cfg.vocab_size);
                        if (!alloc_dev(c, lm_resident, (q_mat_bytes(trunk_q8(), Vv, H) + 1) / 2, "lm_head", err)) return false;
                        if (!alloc_dev(c, lm_scale_dev, (q_scale_bytes(trunk_q8(), Vv, H) + 3) / 4, "lm_head_scale", err)) return false;
                    } else {
                        if (!alloc_dev(c, lm_resident, static_cast<size_t>(cfg.vocab_size) * H, "lm_head", err)) return false;
                    }
                } else {
                    if (!alloc_dev(c, lm_chunk_dev, static_cast<size_t>(lm_chunk_rows) * H, "lm_head_chunk", err)) return false;
                }
                if (!alloc_dev(c, final_norm_dev, static_cast<size_t>(H), "final_norm", err)) return false;
                if (!alloc_dev(c, d_logits, static_cast<size_t>(cfg.vocab_size), "d_logits", err)) return false;
            }
            // The rest of the budget is this device's Tier-0 expert cache.
            int moe_layers = 0;
            for (int il = 0; il < L; ++il) {
                if (assign[static_cast<size_t>(il)] == d && !cfg.is_dense_layer(il)) ++moe_layers;
            }
            const uint64_t avail = (c.budget > c.tracked) ? (c.budget - c.tracked) : 0ULL;
            const uint64_t want = static_cast<uint64_t>(moe_layers) * static_cast<uint64_t>(cfg.num_experts);
            int slots = static_cast<int>(std::min<uint64_t>(avail / stride, want));
            if (moe_layers > 0 && slots < std::min<int>(min_slots, static_cast<int>(want))) {
                err = "No room for the expert cache on device " + std::to_string(c.dev);
                return false;
            }
            if (slots > 0) {
                if (!alloc_dev(c, c.expert_pool, static_cast<size_t>(slots) * stride, "expert_vram_lru", err)) return false;
                // With the CPU expert path, a few slots serve experts that are uploaded for one use
                // (PCIe adds to the memory bandwidth the CPU experts are limited by).
                const int n_tr = (opts.cpu_experts != 0 && cfg.is_mxfp4)
                    ? std::clamp(opts.upload_per_layer, 0, std::max(0, std::min(K, slots - K))) : 0;
                if (n_tr > 0) {
                    slots -= n_tr;
                    c.transient = c.expert_pool + static_cast<size_t>(slots) * stride;
                }
                init_expert_cache(c, slots);
            }
        }
        devs.resize(static_cast<size_t>(n_used));

        tel.n_devices = n_used;
        tel.lm_head_resident = lm_res;
        tel.resident_layers = 0;
        tel.vram_allocated_bytes = 0;
        tel.vram_budget_bytes = 0;
        tel.vram_measured_used = 0;
        tel.vram_expert_slots = 0;
        std::ostringstream os;
        for (auto& c : devs) {
            cudaSetDevice(c.dev);
            size_t free_after = 0, total_after = 0;
            cudaMemGetInfo(&free_after, &total_after);
            c.measured = (c.measured > free_after) ? (c.measured - static_cast<uint64_t>(free_after)) : c.tracked;
            tel.resident_layers      += c.n_resident;
            tel.vram_allocated_bytes += c.tracked;
            tel.vram_budget_bytes    += c.budget;
            tel.vram_measured_used   += c.measured;
            tel.vram_expert_slots    += c.expert_slots;
            char buf[320];
            std::snprintf(buf, sizeof(buf),
                "  GPU %d %s: layers %d..%d (%d resident, %d streamed), %d VRAM expert slots, "
                "allocated %.1f MiB, measured %.1f MiB, budget %.1f MiB\n",
                c.dev, c.name.c_str(), c.first_layer, c.first_layer + c.n_layers - 1, c.n_resident,
                c.n_layers - c.n_resident, c.expert_slots,
                static_cast<double>(c.tracked) / (1024.0 * 1024.0),
                static_cast<double>(c.measured) / (1024.0 * 1024.0),
                static_cast<double>(c.budget) / (1024.0 * 1024.0));
            os << buf;
        }
        tel.layout = os.str();
        return true;
    }

    bool alloc_host(std::string& err) {
        const uint64_t total_experts = static_cast<uint64_t>(cfg.num_moe_layers()) * static_cast<uint64_t>(cfg.num_experts);
        const int min_slots = std::max(2, 2 * cfg.num_experts_per_tok);
        uint64_t slots = (opts.ram_budget_mib * 1024ULL * 1024ULL) / stride;
        slots = std::max<uint64_t>(slots, static_cast<uint64_t>(min_slots));
        slots = std::min<uint64_t>(slots, std::max<uint64_t>(total_experts, static_cast<uint64_t>(min_slots)));
        ram_slots = static_cast<int>(slots);
        const size_t bytes = static_cast<size_t>(ram_slots) * stride;

        cudaSetDevice(devs[0].dev);
        void* p = nullptr;
        if (cudaHostAlloc(&p, bytes, cudaHostAllocPortable) == cudaSuccess) {
            ram_pinned = true;
        } else {
            cudaGetLastError();  // clear; fall back to pageable memory
            p = nullptr;
#if defined(_WIN32)
            p = _aligned_malloc(bytes, 4096);
#else
            if (posix_memalign(&p, 4096, bytes) != 0) p = nullptr;
#endif
            if (!p) {
                err = "Cannot allocate the host RAM expert cache (" + std::to_string(bytes / (1024 * 1024)) + " MiB); lower --ram-budget-mib.";
                return false;
            }
            ram_pinned = false;
        }
        ram_pool = static_cast<uint8_t*>(p);
        ram_free.resize(static_cast<size_t>(ram_slots));
        for (int i = 0; i < ram_slots; ++i) ram_free[i] = ram_slots - 1 - i;
        tel.ram_expert_slots = ram_slots;
        tel.ram_pinned = ram_pinned;

        void* hx = nullptr; void* hr = nullptr;
        if (!ck(cudaHostAlloc(&hx, static_cast<size_t>(cfg.hidden_size) * sizeof(float), cudaHostAllocPortable), "pinned h_x", err)) return false;
        h_x = static_cast<float*>(hx);
        if (!ck(cudaHostAlloc(&hr, static_cast<size_t>(cfg.num_experts) * sizeof(float), cudaHostAllocPortable), "pinned h_rlogits", err)) return false;
        h_rlogits = static_cast<float*>(hr);

        cpu_experts = (opts.cpu_experts != 0) && cfg.is_mxfp4 && cfg.num_moe_layers() > 0;
        if (cpu_experts) {
            const size_t H = static_cast<size_t>(cfg.hidden_size);
            const size_t K = static_cast<size_t>(cfg.num_experts_per_tok);
            void* a = nullptr; void* b = nullptr;
            if (!ck(cudaHostAlloc(&a, H * sizeof(float), cudaHostAllocPortable), "pinned h_cur", err)) return false;
            h_cur = static_cast<float*>(a);
            if (!ck(cudaHostAlloc(&b, H * sizeof(float), cudaHostAllocPortable), "pinned h_eacc", err)) return false;
            h_eacc = static_cast<float*>(b);
            if (devs.size() > 1) {
                void* r = nullptr;
                if (!ck(cudaHostAlloc(&r, devs.size() * H * sizeof(float), cudaHostAllocPortable), "pinned h_racc", err)) return false;
                h_racc = static_cast<float*>(r);
            }
            cpu_out.resize(K * H);
            cpu_hid.resize(K * static_cast<size_t>(cfg.moe_intermediate_size));
            cpu_threads = opts.cpu_threads > 0 ? opts.cpu_threads
                                               : std::max(1, static_cast<int>(std::thread::hardware_concurrency()));
            cpu_pool = std::make_unique<ErgoIoPool>(cpu_threads);
        }
        freq.assign(static_cast<size_t>(cfg.num_hidden_layers) * static_cast<size_t>(cfg.num_experts), 0);
        return true;
    }

    bool upload_trunk(const ErgoLayerTrunkHost& h, TrunkDevBuf& d, cudaStream_t s, std::string& err, const TrunkQ8Host* q = nullptr) {
        auto cpy = [&](void* dst, const void* src, size_t nbytes, const char* tag) -> bool {
            return ck(cudaMemcpyAsync(dst, src, nbytes, cudaMemcpyHostToDevice, s), tag, err);
        };
        if (!cpy(d.attn_norm,        h.attn_norm.data(),        h.attn_norm.size() * sizeof(float),       "h2d attn_norm")) return false;
        if (q) {
            if (!cpy(d.wqkv_bf16, q->qkv.data(), q->qkv.size(), "h2d wqkv q8")) return false;
            if (!cpy(d.s_qkv, q->s_qkv.data(), q->s_qkv.size(), "h2d wqkv scale")) return false;
            if (!cpy(d.wo_bf16, q->wo.data(), q->wo.size(), "h2d wo q8")) return false;
            if (!cpy(d.s_wo, q->s_wo.data(), q->s_wo.size(), "h2d wo scale")) return false;
            if (!q->su.empty()) {
                if (!cpy(d.shared_up_bf16, q->su.data(), q->su.size(), "h2d up q8")) return false;
                if (!cpy(d.s_su, q->s_su.data(), q->s_su.size(), "h2d up scale")) return false;
                if (!cpy(d.shared_down_bf16, q->sd.data(), q->sd.size(), "h2d down q8")) return false;
                if (!cpy(d.s_sd, q->s_sd.data(), q->s_sd.size(), "h2d down scale")) return false;
            }
        } else {
            if (!cpy(d.wqkv_bf16, h.wqkv_bf16.data(), h.wqkv_bf16.size() * sizeof(uint16_t), "h2d wqkv")) return false;
            if (!cpy(d.wo_bf16,   h.wo_bf16.data(),   h.wo_bf16.size() * sizeof(uint16_t),   "h2d wo")) return false;
        }
        if (!cpy(d.q_norm,           h.q_norm.data(),           h.q_norm.size() * sizeof(float),          "h2d q_norm")) return false;
        if (!cpy(d.k_norm,           h.k_norm.data(),           h.k_norm.size() * sizeof(float),          "h2d k_norm")) return false;
        if (!cpy(d.post_attn_norm,   h.post_attn_norm.data(),   h.post_attn_norm.size() * sizeof(float),  "h2d post_attn_norm")) return false;
        if (!cpy(d.attn_resid_scale, h.attn_resid_scale.data(), h.attn_resid_scale.size() * sizeof(float),"h2d attn_resid")) return false;
        if (!cpy(d.ffn_norm,         h.ffn_norm.data(),         h.ffn_norm.size() * sizeof(float),        "h2d ffn_norm")) return false;
        if (!cpy(d.post_ffn_norm,    h.post_ffn_norm.data(),    h.post_ffn_norm.size() * sizeof(float),   "h2d post_ffn_norm")) return false;
        if (!cpy(d.ffn_resid_scale,  h.ffn_resid_scale.data(),  h.ffn_resid_scale.size() * sizeof(float), "h2d ffn_resid")) return false;
        if (!h.is_dense) {
            if (!cpy(d.gate_kernel_bf16, h.gate_kernel_bf16.data(), h.gate_kernel_bf16.size() * sizeof(uint16_t), "h2d gate_kernel")) return false;
            if (!q) {
                if (!cpy(d.shared_up_bf16,   h.shared_up_bf16.data(),   h.shared_up_bf16.size() * sizeof(uint16_t),   "h2d shared_up")) return false;
                if (!cpy(d.shared_down_bf16, h.shared_down_bf16.data(), h.shared_down_bf16.size() * sizeof(uint16_t), "h2d shared_down")) return false;
            }
            if (!cpy(d.shared_out_norm,  h.shared_out_norm.data(),  h.shared_out_norm.size() * sizeof(float),     "h2d shared_out_norm")) return false;
        }
        return true;
    }

    // Load every layer's trunk once: resident layers go to VRAM, streamed layers to the host cache.
    bool load_weights(std::string& err) {
        const int L = cfg.num_hidden_layers;
        for (int il = 0; il < L; ++il) {
            LayerState& ls = layers[static_cast<size_t>(il)];
            if (!ls.is_dense) {
                ls.lay = store->expert_layout(il, err);
                if (!ls.lay) return false;
            }
        }
        const int wave = std::clamp(opts.io_threads / 2, 1, 8);
        for (int il0 = 0; il0 < L; il0 += wave) {
            const int n = std::min(wave, L - il0);
            std::vector<std::unique_ptr<ErgoLayerTrunkHost>> hs(static_cast<size_t>(n));
            std::vector<std::unique_ptr<TrunkQ8Host>> qs(static_cast<size_t>(n));
            ErgoIoPool::Batch batch;
            for (int i = 0; i < n; ++i) {
                const int il = il0 + i;
                LayerState& ls = layers[static_cast<size_t>(il)];
                if (!ls.resident && !host_cache) continue;
                hs[i] = std::make_unique<ErgoLayerTrunkHost>();
                ErgoLayerTrunkHost* hp = hs[i].get();
                TrunkQ8Host* qp = nullptr;
                if (ls.resident && trunk_q8()) {
                    qs[i] = std::make_unique<TrunkQ8Host>();
                    qp = qs[i].get();
                }
                // With a q8 trunk each job also quantises what it has read and drops the BF16 copy.
                pool->submit(batch, [this, il, hp, qp](std::string& e) {
                    if (!store->load_layer_trunk(il, *hp, e)) return false;
                    if (qp) {
                        const size_t Hh = static_cast<size_t>(cfg.hidden_size);
                        quantize_rows(trunk_q8(), hp->wqkv_bf16, static_cast<size_t>(cfg.qkv_dim()), Hh, qp->qkv, qp->s_qkv);
                        std::vector<uint16_t>().swap(hp->wqkv_bf16);
                        quantize_rows(trunk_q8(), hp->wo_bf16, Hh, static_cast<size_t>(cfg.q_dim()), qp->wo, qp->s_wo);
                        std::vector<uint16_t>().swap(hp->wo_bf16);
                        if (!hp->is_dense) {
                            const size_t SHh = static_cast<size_t>(cfg.shared_intermediate_size);
                            quantize_rows(trunk_q8(), hp->shared_up_bf16, SHh, Hh, qp->su, qp->s_su);
                            std::vector<uint16_t>().swap(hp->shared_up_bf16);
                            quantize_rows(trunk_q8(), hp->shared_down_bf16, Hh, SHh, qp->sd, qp->s_sd);
                            std::vector<uint16_t>().swap(hp->shared_down_bf16);
                        }
                    }
                    return true;
                });
                if (ls.is_dense) {
                    LayerState* lp = &ls;
                    pool->submit(batch, [this, il, lp, qp](std::string& e) {
                        if (!store->read_dense_ffn_full(il, lp->dense_up_h, lp->dense_dn_h, e)) return false;
                        if (qp) {
                            const size_t Hh = static_cast<size_t>(cfg.hidden_size);
                            const size_t Id = static_cast<size_t>(cfg.first_dense_intermediate_size);
                            quantize_rows(trunk_q8(), lp->dense_up_h, Id, Hh, qp->su, qp->s_su);
                            std::vector<uint16_t>().swap(lp->dense_up_h);
                            quantize_rows(trunk_q8(), lp->dense_dn_h, Hh, Id, qp->sd, qp->s_sd);
                            std::vector<uint16_t>().swap(lp->dense_dn_h);
                        }
                        return true;
                    });
                }
            }
            batch.wait();
            if (!batch.err.empty()) { err = batch.err; return false; }

            for (int i = 0; i < n; ++i) {
                const int il = il0 + i;
                LayerState& ls = layers[static_cast<size_t>(il)];
                DevCtx& c = devs[static_cast<size_t>(ls.dev_idx)];
                if (!hs[i]) {
                    if (!ls.is_dense && !store->read_router_bias(il, ls.router_bias, err)) return false;
                    continue;
                }
                ls.router_bias = hs[i]->router_bias;
                std::vector<float>().swap(hs[i]->expert_out_norms);  // experts carry their own norm
                if (ls.resident) {
                    if (!ck(cudaSetDevice(c.dev), "cudaSetDevice", err)) return false;
                    if (!upload_trunk(*hs[i], ls.tb, c.cs, err, qs[i].get())) return false;
                    if (ls.is_dense && !qs[i]) {
                        if (!ck(cudaMemcpyAsync(ls.tb.shared_up_bf16, ls.dense_up_h.data(), ls.dense_up_h.size() * sizeof(uint16_t),
                                                cudaMemcpyHostToDevice, c.cs), "h2d dense_up", err)) return false;
                        if (!ck(cudaMemcpyAsync(ls.tb.shared_down_bf16, ls.dense_dn_h.data(), ls.dense_dn_h.size() * sizeof(uint16_t),
                                                cudaMemcpyHostToDevice, c.cs), "h2d dense_dn", err)) return false;
                    }
                    if (!ck(cudaStreamSynchronize(c.cs), "sync trunk upload", err)) return false;
                    std::vector<uint16_t>().swap(ls.dense_up_h);
                    std::vector<uint16_t>().swap(ls.dense_dn_h);
                } else {
                    ls.host = std::move(hs[i]);
                }
            }
        }

        // LM head + final norm on the last device.
        DevCtx& last = devs.back();
        if (!ck(cudaSetDevice(last.dev), "cudaSetDevice", err)) return false;
        std::vector<float> fn;
        if (!store->read_final_norm(fn, err)) return false;
        if (!ck(cudaMemcpy(final_norm_dev, fn.data(), fn.size() * sizeof(float), cudaMemcpyHostToDevice), "h2d final_norm", err)) return false;

        const size_t H = static_cast<size_t>(cfg.hidden_size);
        if (lm_resident || host_cache) {
            const int rows = 32768;
            const int n_chunks = (cfg.vocab_size + rows - 1) / rows;
            const int lm_q8 = lm_resident ? trunk_q8() : 0;
            std::vector<int8_t> lm_q;
            std::vector<uint8_t> lm_s;
            if (lm_q8) {
                lm_q.resize(q_mat_bytes(lm_q8, static_cast<size_t>(cfg.vocab_size), H));
                lm_s.resize(q_scale_bytes(lm_q8, static_cast<size_t>(cfg.vocab_size), H));
            } else {
                lm_host.resize(static_cast<size_t>(cfg.vocab_size) * H);
            }
            int8_t* lm_qp = lm_q.data();
            uint8_t* lm_sp = lm_s.data();
            ErgoIoPool::Batch batch;
            for (int ci = 0; ci < n_chunks; ++ci) {
                const int v0 = ci * rows;
                const int vc = std::min(rows, cfg.vocab_size - v0);
                pool->submit(batch, [this, v0, vc, H, lm_q8, lm_qp, lm_sp](std::string& e) {
                    if (!lm_q8) return store->read_lm_head_chunk(v0, vc, lm_host.data() + static_cast<size_t>(v0) * H, e);
                    std::vector<uint16_t> tmp(static_cast<size_t>(vc) * H);
                    if (!store->read_lm_head_chunk(v0, vc, tmp.data(), e)) return false;
                    quantize_rows(lm_q8, tmp.data(), static_cast<size_t>(vc), H, lm_qp + q_mat_bytes(lm_q8, static_cast<size_t>(v0), H),
                                  lm_sp + q_scale_bytes(lm_q8, static_cast<size_t>(v0), H));
                    return true;
                });
            }
            batch.wait();
            if (!batch.err.empty()) { err = batch.err; return false; }
            if (lm_q8) {
                if (!ck(cudaMemcpy(lm_resident, lm_q.data(), lm_q.size(), cudaMemcpyHostToDevice), "h2d lm_head q8", err)) return false;
                if (!ck(cudaMemcpy(lm_scale_dev, lm_s.data(), lm_s.size(), cudaMemcpyHostToDevice), "h2d lm_head scale", err)) return false;
            } else if (lm_resident) {
                if (!ck(cudaMemcpy(lm_resident, lm_host.data(), lm_host.size() * sizeof(uint16_t), cudaMemcpyHostToDevice), "h2d lm_head", err)) return false;
                std::vector<uint16_t>().swap(lm_host);
            }
        }
        return true;
    }

    // Route K experts of layer `il`: find each in VRAM, else in host RAM, else read it from disk
    // (all disk reads of the layer run in parallel), then run them in routing order.
    bool run_experts(DevCtx& c, LayerState& ls, int il, const int* idx, const float* topw, double& io_wait_ms, double& cpu_wait_ms, std::string& err) {
        const int K = cfg.num_experts_per_tok;
        const int H = cfg.hidden_size;
        const int I_moe = cfg.moe_intermediate_size;
        const ErgoExpertLayout& lay = *ls.lay;
        cudaStream_t cs = c.cs;

        struct Need {
            const uint8_t* dev_ptr = nullptr;
            const uint8_t* ram_ptr = nullptr;  // set when the slot must be uploaded
            std::shared_ptr<ErgoIoPool::Batch> batch;
        };
        std::vector<Need> needs(static_cast<size_t>(K));
        std::vector<char> miss(static_cast<size_t>(K), 0);

        // Home device of each routed expert. With several GPUs and CPU experts, the experts of a layer are
        // spread over all devices (by layer + expert id), so that the devices that do not run this layer
        // compute part of its experts at the same time. Otherwise every expert lives on the layer's device.
        const int n_dev_all = static_cast<int>(devs.size());
        std::vector<int> split_devs;
        if (cpu_experts && opts.split_experts != 0 && h_racc) {
            for (int d = 0; d < n_dev_all; ++d) {
                if (devs[static_cast<size_t>(d)].expert_slots > 0 && devs[static_cast<size_t>(d)].d_cur) split_devs.push_back(d);
            }
        }
        const bool split = split_devs.size() > 1;
        std::vector<int> home(static_cast<size_t>(K), ls.dev_idx);
        if (split) {
            for (int k = 0; k < K; ++k) home[k] = split_devs[static_cast<size_t>(il + idx[k]) % split_devs.size()];
        }
        std::vector<int> touched(static_cast<size_t>(n_dev_all), 0);  // VRAM entries used in this step (front of each LRU list)
        std::vector<int> n_tr(static_cast<size_t>(n_dev_all), 0);     // transient slots used per device

        // Pass 1: touch VRAM hits first, so that the misses below cannot evict them.
        for (int k = 0; k < K; ++k) {
            const uint64_t key = (static_cast<uint64_t>(il) << 32) | static_cast<uint32_t>(idx[k]);
            DevCtx& ec = devs[static_cast<size_t>(home[k])];
            auto it = ec.map.find(key);
            if (it != ec.map.end()) {
                ec.lru.splice(ec.lru.begin(), ec.lru, it->second);
                needs[k].dev_ptr = ec.expert_pool + static_cast<size_t>(it->second->slot) * stride;
                ++tel.vram_cache_hits;
                ++touched[static_cast<size_t>(home[k])];
            } else {
                miss[k] = 1;
                ++tel.vram_cache_misses;
            }
        }
        // Pass 2: host RAM tier; start the disk reads of everything that is not there.
        std::vector<char> on_cpu(static_cast<size_t>(K), 0);
        int n_cpu = 0;
        for (int k = 0; k < K; ++k) {
            const int eid = idx[k];
            const size_t fi = static_cast<size_t>(il) * static_cast<size_t>(cfg.num_experts) + static_cast<size_t>(eid);
            if (freq[fi] < 0xFFFF) ++freq[fi];
            if (!miss[k]) continue;
            DevCtx& ec = devs[static_cast<size_t>(home[k])];
            int& touched_d = touched[static_cast<size_t>(home[k])];
            int& n_transient = n_tr[static_cast<size_t>(home[k])];
            const uint64_t key = (static_cast<uint64_t>(il) << 32) | static_cast<uint32_t>(eid);
            auto rit = ram_map.find(key);
            if (rit != ram_map.end()) {
                ram_lru.splice(ram_lru.begin(), ram_lru, rit->second);
                ++tel.ram_cache_hits;
            } else {
                ++tel.ram_cache_misses;
                int rslot = -1;
                if (!ram_free.empty()) {
                    rslot = ram_free.back();
                    ram_free.pop_back();
                } else {
                    rslot = ram_lru.back().slot;
                    ram_map.erase(ram_lru.back().key);
                    ram_lru.pop_back();
                }
                auto batch = std::make_shared<ErgoIoPool::Batch>();
                uint8_t* slot_ptr = ram_pool + static_cast<size_t>(rslot) * stride;
                for (int part = 0; part < 5; ++part) {
                    if (lay.bytes[part] == 0) continue;
                    pool->submit(*batch, [this, il, eid, part, slot_ptr](std::string& e) {
                        return store->read_expert_part(il, eid, part, slot_ptr, e);
                    });
                }
                ram_lru.push_front(RamLruEntry{key, rslot, batch});
                ram_map[key] = ram_lru.begin();
            }
            const RamLruEntry& re = ram_lru.front();
            needs[k].ram_ptr = ram_pool + static_cast<size_t>(re.slot) * stride;
            needs[k].batch = re.batch;

            // Does this expert go into VRAM? Without the CPU path it must. With it, only an expert that is
            // used clearly more often than the coldest one in the VRAM cache is worth its upload.
            int vslot = -1;
            if (!cpu_experts) {
                if (!ec.free_slots.empty()) {
                    vslot = ec.free_slots.back();
                    ec.free_slots.pop_back();
                } else {
                    vslot = ec.lru.back().slot;
                    ec.map.erase(ec.lru.back().key);
                    ec.lru.pop_back();
                }
            } else if (ec.expert_slots > 0 && freq[fi] >= 2) {
                if (!ec.free_slots.empty()) {
                    vslot = ec.free_slots.back();
                    ec.free_slots.pop_back();
                } else {
                    auto victim = ec.lru.end();
                    uint32_t vmin = 0xFFFFFFFFu;
                    int pos_in_list = 0;
                    for (auto it = ec.lru.begin(); it != ec.lru.end(); ++it, ++pos_in_list) {
                        if (pos_in_list < touched_d) continue;
                        const size_t vf = static_cast<size_t>(it->key >> 32) * static_cast<size_t>(cfg.num_experts) +
                                          static_cast<size_t>(it->key & 0xFFFFFFFFu);
                        if (freq[vf] < vmin) { vmin = freq[vf]; victim = it; }
                    }
                    if (victim != ec.lru.end() && static_cast<uint32_t>(freq[fi]) > vmin + 2u) {
                        vslot = victim->slot;
                        ec.map.erase(victim->key);
                        ec.lru.erase(victim);
                    }
                }
            }
            if (vslot >= 0) {
                ec.lru.push_front(VramLruEntry{key, vslot});
                ec.map[key] = ec.lru.begin();
                needs[k].dev_ptr = ec.expert_pool + static_cast<size_t>(vslot) * stride;
                ++touched_d;
            } else if (ec.transient && n_transient < opts.upload_per_layer) {
                needs[k].dev_ptr = ec.transient + static_cast<size_t>(n_transient) * stride;
                ++n_transient;
            } else {
                on_cpu[k] = 1;
                ++n_cpu;
            }
        }

        // CPU experts. The work is bound by memory bandwidth, so the rows of all CPU experts of this layer are
        // spread over every core, also when only a few experts are on the CPU. Phase 0 = up projection and
        // ReLU^2, phase 1 = down projection. Each row is computed exactly as by ergo_cpu_expert_forward.
        struct CpuChunk { int k; int r0; int r1; };
        std::vector<CpuChunk> cpu_chunks;
        std::atomic<int> cpu_next{0};
        ErgoIoPool::Batch cpu_batch;
        auto start_cpu_phase = [&](int phase) {
            const int rows = phase == 0 ? I_moe : H;
            const int cols = phase == 0 ? H : I_moe;
            const int row_bytes = cols / 2 + cols / 32;
            const int step = std::max(1, (512 * 1024) / std::max(1, row_bytes));
            cpu_chunks.clear();
            for (int k = 0; k < K; ++k) {
                if (!on_cpu[k]) continue;
                for (int r0 = 0; r0 < rows; r0 += step) cpu_chunks.push_back(CpuChunk{k, r0, std::min(rows, r0 + step)});
            }
            cpu_next.store(0);
            const int n_run = std::min(cpu_threads, static_cast<int>(cpu_chunks.size()));
            for (int t = 0; t < n_run; ++t) {
                cpu_pool->submit(cpu_batch, [&, phase, cols](std::string& e) {
                    for (;;) {
                        const int ci = cpu_next.fetch_add(1);
                        if (ci >= static_cast<int>(cpu_chunks.size())) return true;
                        const CpuChunk ch = cpu_chunks[static_cast<size_t>(ci)];
                        const Need& nd = needs[static_cast<size_t>(ch.k)];
                        if (nd.batch) {
                            nd.batch->wait();
                            if (!nd.batch->err.empty()) { e = nd.batch->err; return false; }
                        }
                        const uint8_t* sp = nd.ram_ptr;
                        float* hid = cpu_hid.data() + static_cast<size_t>(ch.k) * I_moe;
                        float* out = cpu_out.data() + static_cast<size_t>(ch.k) * H;
                        const size_t po = static_cast<size_t>(ch.r0) * static_cast<size_t>(cols / 2);
                        const size_t so = static_cast<size_t>(ch.r0) * static_cast<size_t>(cols / 32);
                        if (phase == 0) {
                            ergo_cpu_mxfp4_gemv(sp + lay.up_packed_off + po, sp + lay.up_scale_off + so, h_cur,
                                                hid + ch.r0, ch.r1 - ch.r0, cols);
                            ergo_cpu_relu2(hid + ch.r0, ch.r1 - ch.r0);
                        } else {
                            ergo_cpu_mxfp4_gemv(sp + lay.down_packed_off + po, sp + lay.down_scale_off + so, hid,
                                                out + ch.r0, ch.r1 - ch.r0, cols);
                        }
                    }
                });
            }
        };
        if (n_cpu > 0) start_cpu_phase(0);

        // Pass 3: GPU experts (VRAM hits and uploads) in routing order, each on its home device. A device that
        // does not run this layer is idle now: it takes the FFN input from host memory, runs its experts while
        // this device and the CPU run theirs, and hands back one summed vector.
        bool ok = true;
        std::vector<int> order;
        for (int d = 0; d < n_dev_all; ++d) if (d != ls.dev_idx) order.push_back(d);
        order.push_back(ls.dev_idx);
        std::vector<char> remote_used(static_cast<size_t>(n_dev_all), 0);
        for (int di : order) {
            bool any = false;
            for (int k = 0; k < K; ++k) any = any || (!on_cpu[k] && home[k] == di);
            if (!any) continue;
            DevCtx& ec = devs[static_cast<size_t>(di)];
            cudaStream_t es = ec.cs;
            const bool remote = di != ls.dev_idx;
            if (remote) {
                if (!ck(cudaSetDevice(ec.dev), "cudaSetDevice", err)) { ok = false; continue; }
                remote_used[static_cast<size_t>(di)] = 1;
                if (!ck(cudaMemcpyAsync(ec.d_cur, h_cur, static_cast<size_t>(H) * sizeof(float), cudaMemcpyHostToDevice, es), "h2d remote input", err)) ok = false;
                if (!ck(cudaMemsetAsync(ec.d_ffn_out, 0, static_cast<size_t>(H) * sizeof(float), es), "zero remote acc", err)) ok = false;
            }
            for (int k = 0; k < K; ++k) {
                if (on_cpu[k] || home[k] != di) continue;
                Need& n = needs[k];
                if (n.batch) {
                    const auto tw = std::chrono::steady_clock::now();
                    n.batch->wait();
                    io_wait_ms += ms_since(tw);
                    if (!n.batch->err.empty()) {
                        if (ok) err = n.batch->err;
                        ok = false;
                    }
                }
                if (!ok) continue;  // keep waiting for the other reads before returning
                if (n.ram_ptr) {
                    if (!ck(cudaMemcpyAsync(const_cast<uint8_t*>(n.dev_ptr), n.ram_ptr, static_cast<size_t>(lay.total_bytes),
                                            cudaMemcpyHostToDevice, es), "h2d expert", err)) { ok = false; continue; }
                    tel.expert_h2d_bytes += lay.total_bytes;
                }
                const uint8_t* exp_d = n.dev_ptr;
                if (lay.is_mxfp4) {
                    const uint8_t* up_p = exp_d + lay.up_packed_off;
                    const uint8_t* up_s = exp_d + lay.up_scale_off;
                    const uint8_t* dn_p = exp_d + lay.down_packed_off;
                    const uint8_t* dn_s = exp_d + lay.down_scale_off;
                    cuda::k_mxfp4_gemv_f32<<<(I_moe + 3) / 4, 128, 0, es>>>(up_p, up_s, ec.d_cur, ec.d_e_hid, I_moe, H);
                    cuda::k_relu2_inplace_f32<<<(I_moe + 255) / 256, 256, 0, es>>>(ec.d_e_hid, I_moe);
                    cuda::k_mxfp4_gemv_f32<<<(H + 3) / 4, 128, 0, es>>>(dn_p, dn_s, ec.d_e_hid, ec.d_e_out, H, I_moe);
                } else {
                    const uint16_t* up_b = reinterpret_cast<const uint16_t*>(exp_d + lay.up_packed_off);
                    const uint16_t* dn_b = reinterpret_cast<const uint16_t*>(exp_d + lay.down_packed_off);
                    cuda::k_bf16_gemv_f32<<<(I_moe + 3) / 4, 128, 0, es>>>(up_b, ec.d_cur, ec.d_e_hid, I_moe, H, 0);
                    cuda::k_relu2_inplace_f32<<<(I_moe + 255) / 256, 256, 0, es>>>(ec.d_e_hid, I_moe);
                    cuda::k_bf16_gemv_f32<<<(H + 3) / 4, 128, 0, es>>>(dn_b, ec.d_e_hid, ec.d_e_out, H, I_moe, 0);
                }
                const float* exp_norm_d = reinterpret_cast<const float*>(exp_d + lay.out_norm_off);
                cuda::k_expert_norm_accum_f32<<<1, 256, 0, es>>>(
                    ec.d_e_out, exp_norm_d, ec.d_ffn_out, H, cfg.rms_norm_eps, topw[k],
                    cfg.moe_expert_output_rms_norm ? 1 : 0);
            }
            if (remote) {
                if (ok && !ck(cudaMemcpyAsync(h_racc + static_cast<size_t>(di) * H, ec.d_ffn_out, static_cast<size_t>(H) * sizeof(float),
                                              cudaMemcpyDeviceToHost, es), "d2h remote experts", err)) ok = false;
                cudaSetDevice(c.dev);
            }
        }

        if (n_cpu > 0) {
            const auto tw = std::chrono::steady_clock::now();
            cpu_batch.wait();
            if (cpu_batch.err.empty()) {
                start_cpu_phase(1);
                cpu_batch.wait();
            }
            if (!cpu_batch.err.empty()) {
                if (ok) err = cpu_batch.err;
                ok = false;
            }
            if (ok) {
                for (int k = 0; k < K; ++k) {
                    if (!on_cpu[k]) continue;
                    ergo_cpu_expert_finish(reinterpret_cast<const float*>(needs[k].ram_ptr + lay.out_norm_off), H,
                                           cfg.rms_norm_eps, topw[k], cfg.moe_expert_output_rms_norm,
                                           cpu_out.data() + static_cast<size_t>(k) * H);
                }
            }
            cpu_wait_ms += ms_since(tw);
        }
        // Wait for the other devices (also on failure: their uploads read from pinned RAM slots).
        bool any_remote = false;
        for (int di = 0; di < n_dev_all; ++di) {
            if (!remote_used[static_cast<size_t>(di)]) continue;
            any_remote = true;
            DevCtx& ec = devs[static_cast<size_t>(di)];
            cudaSetDevice(ec.dev);
            if (!ck(cudaStreamSynchronize(ec.cs), "sync remote experts", err)) ok = false;
        }
        if (any_remote) cudaSetDevice(c.dev);
        if (ok && (n_cpu > 0 || any_remote)) {
            // Sum in a fixed order (CPU experts in routing order, then the other devices), then add the
            // result to this device's accumulator.
            std::memset(h_eacc, 0, static_cast<size_t>(H) * sizeof(float));
            for (int k = 0; k < K; ++k) {
                if (!on_cpu[k]) continue;
                const float* out = cpu_out.data() + static_cast<size_t>(k) * H;
                for (int i = 0; i < H; ++i) h_eacc[i] += out[i];
            }
            for (int di = 0; di < n_dev_all; ++di) {
                if (!remote_used[static_cast<size_t>(di)]) continue;
                const float* out = h_racc + static_cast<size_t>(di) * H;
                for (int i = 0; i < H; ++i) h_eacc[i] += out[i];
            }
            // d_e_out is free again only after the GPU experts, which the stream order guarantees.
            if (!ck(cudaMemcpyAsync(c.d_e_out, h_eacc, static_cast<size_t>(H) * sizeof(float), cudaMemcpyHostToDevice, cs), "h2d cpu experts", err)) return false;
            cuda::k_expert_norm_accum_f32<<<1, 256, 0, cs>>>(c.d_e_out, c.d_e_out, c.d_ffn_out, H, cfg.rms_norm_eps, 1.0f, 0);
            // h_eacc is reused by the next layer: wait until the copy has left host memory.
            if (!ck(cudaStreamSynchronize(cs), "sync cpu experts", err)) return false;
        }
        // Every read of this step has finished: the RAM entries are plain cached experts now.
        for (int k = 0; k < K; ++k) {
            if (!needs[k].batch) continue;
            const uint64_t key = (static_cast<uint64_t>(il) << 32) | static_cast<uint32_t>(idx[k]);
            auto rit = ram_map.find(key);
            if (rit != ram_map.end()) rit->second->batch.reset();
        }
        return ok;
    }
};

ErgoCudaEngine::ErgoCudaEngine() : impl_(std::make_unique<Impl>()) {}
ErgoCudaEngine::~ErgoCudaEngine() = default;

const ErgoVramPlan& ErgoCudaEngine::plan() const noexcept { return impl_->plan; }
ErgoCudaTelemetry ErgoCudaEngine::telemetry() const noexcept { return impl_->tel; }

void ErgoCudaEngine::reset_kv() {
    auto& d = *impl_;
    const size_t elem_b = (d.opts.kv_dtype == KvDtype::FP8_E4M3) ? 1ULL : 2ULL;
    for (auto& ls : d.layers) {
        DevCtx& c = d.devs[static_cast<size_t>(ls.dev_idx)];
        cudaSetDevice(c.dev);
        const size_t elems = static_cast<size_t>(ls.kv.cap) * d.cfg.kv_dim();
        if (ls.kv.k) cudaMemsetAsync(ls.kv.k, 0, elems * elem_b, c.cs);
        if (ls.kv.v) cudaMemsetAsync(ls.kv.v, 0, elems * elem_b, c.cs);
    }
    for (auto& c : d.devs) {
        cudaSetDevice(c.dev);
        cudaStreamSynchronize(c.cs);
    }
}

bool ErgoCudaEngine::init(ErgoWeightStore* store, const ErgoRuntimeOpts& opts, std::string& err) {
    const auto t0 = std::chrono::steady_clock::now();
    auto& d = *impl_;
    d.release();
    d.store = store;
    d.cfg   = store->config();
    d.opts  = opts;
    d.tel   = ErgoCudaTelemetry{};
    d.pool  = std::make_unique<ErgoIoPool>(std::max(1, opts.io_threads));

    d.plan = plan_ergo_vram(d.cfg, d.opts);  // chunk sizes; the device layout is planned below
    d.lm_chunk_rows    = d.plan.lm_head_chunk_rows;
    d.dense_chunk_rows = d.plan.dense_ffn_chunk_rows;

    const uint64_t slot_bytes = store->max_expert_slot_bytes(err);
    if (d.cfg.num_moe_layers() > 0 && slot_bytes == 0) return false;
    d.stride = static_cast<size_t>(align_up_u64(std::max<uint64_t>(slot_bytes, 4096ULL), 4096ULL));

    if (!d.open_devices(err)) return false;

    // Keep streamed trunks in host RAM when the machine has room for them next to the expert tier.
    d.host_cache = false;
#if !defined(_WIN32)
    if (opts.host_trunk_cache) {
        const uint64_t phys = static_cast<uint64_t>(sysconf(_SC_PHYS_PAGES)) * static_cast<uint64_t>(sysconf(_SC_PAGE_SIZE));
        uint64_t trunk_all = static_cast<uint64_t>(d.cfg.vocab_size) * d.cfg.hidden_size * 2ULL;
        for (int il = 0; il < d.cfg.num_hidden_layers; ++il) trunk_all += d.resident_trunk_bytes(il);
        const uint64_t need = trunk_all + opts.ram_budget_mib * 1024ULL * 1024ULL + (8ULL << 30);
        d.host_cache = (phys >= need);
    }
#endif

    if (!d.plan_and_alloc(err)) return false;
    if (!d.alloc_host(err)) return false;
    if (!d.load_weights(err)) return false;
    d.plan.vram_expert_cache_slots = d.tel.vram_expert_slots;
    d.plan.ram_expert_cache_slots  = d.ram_slots;
    d.tel.init_ms = ms_since(t0);
    return true;
}

bool ErgoCudaEngine::forward_token(int token_id, int pos, std::vector<float>& logits, std::string& err) {
    const auto t0 = std::chrono::steady_clock::now();
    auto& d = *impl_;
    const auto& cfg = d.cfg;
    const int H   = cfg.hidden_size;
    const int L   = cfg.num_hidden_layers;
    const int Q   = cfg.q_dim();
    const int KV  = cfg.kv_dim();
    const int QKV = cfg.qkv_dim();
    const int HD  = cfg.head_dim;
    const int NH  = cfg.num_attention_heads;
    const int NKV = cfg.num_key_value_heads;
    const int GRP = cfg.num_kv_groups();
    const int E   = cfg.num_experts;
    const int K   = cfg.num_experts_per_tok;
    const bool is_fp8 = (d.opts.kv_dtype == KvDtype::FP8_E4M3);
    double io_wait_ms = 0.0;
    double cpu_wait_ms = 0.0;
    if ((++d.tokens_seen % 64ULL) == 0) {
        for (auto& f : d.freq) f = static_cast<uint16_t>(f >> 1);  // age the expert use counts
    }

    // 0. One token embedding row from disk -> first device
    if (!d.store->read_token_embedding(token_id, d.h_x, err)) return false;
    int cur_dev = d.layers.empty() ? 0 : d.layers[0].dev_idx;
    {
        DevCtx& c = d.devs[static_cast<size_t>(cur_dev)];
        if (!ck(cudaSetDevice(c.dev), "cudaSetDevice", err)) return false;
        if (!ck(cudaMemcpyAsync(c.d_x, d.h_x, static_cast<size_t>(H) * sizeof(float), cudaMemcpyHostToDevice, c.cs),
                "h2d emb", err)) return false;
    }

    ErgoLayerTrunkHost trunk_disk;  // only for streamed layers without the host cache
    std::vector<uint16_t> dense_up_h, dense_dn_h;
    std::vector<float> rscores(static_cast<size_t>(E)), topw(static_cast<size_t>(K));
    std::vector<int> idx(static_cast<size_t>(E));

    for (int il = 0; il < L; ++il) {
        LayerState& ls = d.layers[static_cast<size_t>(il)];
        if (ls.dev_idx != cur_dev) {
            // Move the hidden state to the next GPU (H floats through pinned host memory).
            DevCtx& from = d.devs[static_cast<size_t>(cur_dev)];
            if (!ck(cudaMemcpyAsync(d.h_x, from.d_x, static_cast<size_t>(H) * sizeof(float), cudaMemcpyDeviceToHost, from.cs), "d2h hop", err)) return false;
            if (!ck(cudaStreamSynchronize(from.cs), "sync hop", err)) return false;
            cur_dev = ls.dev_idx;
            DevCtx& to = d.devs[static_cast<size_t>(cur_dev)];
            if (!ck(cudaSetDevice(to.dev), "cudaSetDevice", err)) return false;
            if (!ck(cudaMemcpyAsync(to.d_x, d.h_x, static_cast<size_t>(H) * sizeof(float), cudaMemcpyHostToDevice, to.cs), "h2d hop", err)) return false;
        }
        DevCtx& c = d.devs[static_cast<size_t>(cur_dev)];
        cudaStream_t cs = c.cs;

        const ErgoLayerTrunkHost* th = nullptr;
        if (!ls.resident) {
            if (ls.host) {
                th = ls.host.get();
            } else {
                if (!d.store->load_layer_trunk(il, trunk_disk, err)) return false;
                th = &trunk_disk;
            }
            if (!d.upload_trunk(*th, c.stream_buf, cs, err)) return false;
        }
        const TrunkDevBuf& tb = ls.resident ? ls.tb : c.stream_buf;

        // 1. Attention RMSNorm
        cuda::k_rmsnorm_f32<<<1, 256, 0, cs>>>(c.d_x, tb.attn_norm, c.d_cur, H, cfg.rms_norm_eps);

        // 2. QKV GEMV
        trunk_gemv(cs, tb.qm, tb.wqkv_bf16, tb.s_qkv, c.d_cur, c.d_qkv, QKV, H, 0);

        float* q_ptr = c.d_qkv;
        float* k_ptr = c.d_qkv + Q;
        float* v_ptr = c.d_qkv + Q + KV;

        // 3. Per-head Q/K RMSNorm + conditional RoPE (SWA layers ONLY; Global layers are NoPE!)
        const int apply_rope = cfg.is_swa_layer(il) ? 1 : 0;
        cuda::k_head_rmsnorm_rope_f32<<<NH,  128, 0, cs>>>(q_ptr, tb.q_norm, HD, pos, cfg.rope_theta, cfg.rms_norm_eps, apply_rope);
        cuda::k_head_rmsnorm_rope_f32<<<NKV, 128, 0, cs>>>(k_ptr, tb.k_norm, HD, pos, cfg.rope_theta, cfg.rms_norm_eps, apply_rope);

        // 4. Write K, V to hybrid cache
        auto& kv = ls.kv;
        const int slot = kv.is_swa ? (pos % kv.cap) : pos;
        if (slot >= kv.cap) {
            err = "Position exceeds KV cache capacity";
            return false;
        }
        if (is_fp8) {
            uint8_t* ks = static_cast<uint8_t*>(kv.k) + static_cast<size_t>(slot) * KV;
            uint8_t* vs = static_cast<uint8_t*>(kv.v) + static_cast<size_t>(slot) * KV;
            cuda::k_kv_write_fp8<<<NKV, 128, 0, cs>>>(
                k_ptr, v_ptr, ks, vs,
                kv.k_scales + static_cast<size_t>(slot) * NKV,
                kv.v_scales + static_cast<size_t>(slot) * NKV, HD);
        } else {
            __half* ks = static_cast<__half*>(kv.k) + static_cast<size_t>(slot) * KV;
            __half* vs = static_cast<__half*>(kv.v) + static_cast<size_t>(slot) * KV;
            cuda::k_kv_write_fp16<<<(KV + 255) / 256, 256, 0, cs>>>(k_ptr, v_ptr, ks, vs, KV);
        }

        // 5. GQA Decode Attention
        const int start_p = kv.is_swa ? std::max(0, pos - cfg.local_attention_window + 1) : 0;
        const int n_ctx   = pos - start_p + 1;
        d.launch_attention(c, kv, q_ptr, start_p, n_ctx, is_fp8);

        // 6. Output projection + folded post-attention norm + residual gate
        trunk_gemv(cs, tb.qm, tb.wo_bf16, tb.s_wo, c.d_attn_out, c.d_cur, H, Q, 0);
        cuda::k_post_norm_resid_gate_f32<<<1, 256, 0, cs>>>(
            c.d_cur, tb.post_attn_norm, c.d_x, tb.attn_resid_scale, c.d_ffn_inp, H, cfg.rms_norm_eps);

        // 7. FFN RMSNorm
        cuda::k_rmsnorm_f32<<<1, 256, 0, cs>>>(c.d_ffn_inp, tb.ffn_norm, c.d_cur, H, cfg.rms_norm_eps);

        // 8. Dense FFN (Layer 0) OR Sparse MoE + Shared Expert (Layers 1..63)
        if (!ck(cudaMemsetAsync(c.d_ffn_out, 0, static_cast<size_t>(H) * sizeof(float), cs), "zero ffn_out", err)) return false;

        if (ls.is_dense) {
            const int I_dense = cfg.first_dense_intermediate_size;
            if (ls.resident) {
                // Whole dense FFN is in VRAM: one pass.
                trunk_gemv(cs, tb.qm, tb.shared_up_bf16, tb.s_su, c.d_cur, c.d_e_hid, I_dense, H, 0);
                cuda::k_relu2_inplace_f32<<<(I_dense + 255) / 256, 256, 0, cs>>>(c.d_e_hid, I_dense);
                trunk_gemv(cs, tb.qm, tb.shared_down_bf16, tb.s_sd, c.d_e_hid, c.d_ffn_out, H, I_dense, 0);
            } else {
                const int chunk = d.dense_chunk_rows;
                for (int r0 = 0; r0 < I_dense; r0 += chunk) {
                    const int rc = std::min(chunk, I_dense - r0);
                    const uint16_t* up_src = nullptr;
                    if (!ls.dense_up_h.empty()) {
                        // Host cache: rows of `up` are contiguous; gather the columns of `down`.
                        up_src = ls.dense_up_h.data() + static_cast<size_t>(r0) * H;
                        dense_dn_h.resize(static_cast<size_t>(H) * rc);
                        for (int h = 0; h < H; ++h) {
                            std::memcpy(dense_dn_h.data() + static_cast<size_t>(h) * rc,
                                        ls.dense_dn_h.data() + static_cast<size_t>(h) * I_dense + r0,
                                        static_cast<size_t>(rc) * sizeof(uint16_t));
                        }
                    } else {
                        if (!d.store->read_dense_ffn_chunk(il, r0, rc, dense_up_h, dense_dn_h, err)) return false;
                        up_src = dense_up_h.data();
                    }
                    if (!ck(cudaMemcpyAsync(tb.shared_up_bf16, up_src, static_cast<size_t>(rc) * H * sizeof(uint16_t),
                                            cudaMemcpyHostToDevice, cs), "h2d dense_up", err)) return false;
                    if (!ck(cudaMemcpyAsync(tb.shared_down_bf16, dense_dn_h.data(), dense_dn_h.size() * sizeof(uint16_t),
                                            cudaMemcpyHostToDevice, cs), "h2d dense_dn", err)) return false;
                    cuda::k_bf16_gemv_f32<<<(rc + 3) / 4, 128, 0, cs>>>(tb.shared_up_bf16, c.d_cur, c.d_e_hid, rc, H, 0);
                    cuda::k_relu2_inplace_f32<<<(rc + 255) / 256, 256, 0, cs>>>(c.d_e_hid, rc);
                    cuda::k_bf16_gemv_f32<<<(H + 3) / 4, 128, 0, cs>>>(tb.shared_down_bf16, c.d_e_hid, c.d_ffn_out, H, rc, 1);
                }
            }
        } else {
            // 8a. Router GEMV on GPU -> tiny E-float D2H for exact top-k selection with router_bias
            cuda::k_bf16_gemv_f32<<<(E + 3) / 4, 128, 0, cs>>>(tb.gate_kernel_bf16, c.d_cur, c.d_rlogits, E, H, 0);
            if (!ck(cudaMemcpyAsync(d.h_rlogits, c.d_rlogits, static_cast<size_t>(E) * sizeof(float),
                                    cudaMemcpyDeviceToHost, cs), "d2h router", err)) return false;
            if (d.cpu_experts) {
                if (!ck(cudaMemcpyAsync(d.h_cur, c.d_cur, static_cast<size_t>(H) * sizeof(float),
                                        cudaMemcpyDeviceToHost, cs), "d2h ffn input", err)) return false;
            }

            // 8b. Shared expert runs on the GPU while the host picks and fetches the routed experts.
            const int SH = cfg.shared_intermediate_size;
            trunk_gemv(cs, tb.qm, tb.shared_up_bf16, tb.s_su, c.d_cur, c.d_e_hid, SH, H, 0);
            cuda::k_relu2_inplace_f32<<<(SH + 255) / 256, 256, 0, cs>>>(c.d_e_hid, SH);
            trunk_gemv(cs, tb.qm, tb.shared_down_bf16, tb.s_sd, c.d_e_hid, c.d_e_out, H, SH, 0);
            cuda::k_expert_norm_accum_f32<<<1, 256, 0, cs>>>(c.d_e_out, tb.shared_out_norm, c.d_ffn_out, H, cfg.rms_norm_eps, 1.0f, 1);

            // This sync also guarantees that every earlier expert upload on this stream has finished,
            // so RAM slots evicted below are no longer being copied from.
            if (!ck(cudaStreamSynchronize(cs), "sync router", err)) return false;

            std::iota(idx.begin(), idx.end(), 0);
            for (int e = 0; e < E; ++e) rscores[e] = 1.0f / (1.0f + std::exp(-d.h_rlogits[e]));
            const auto& rbias = ls.router_bias;
            std::partial_sort(idx.begin(), idx.begin() + K, idx.end(), [&](int a, int b) {
                return (rscores[a] + rbias[a]) > (rscores[b] + rbias[b]);
            });
            float w_sum = 0.0f;
            for (int k = 0; k < K; ++k) { topw[k] = rscores[idx[k]]; w_sum += topw[k]; }
            const float norm_sc = (w_sum > 0.0f) ? (cfg.moe_routed_scaling_factor / w_sum) : 0.0f;
            for (int k = 0; k < K; ++k) topw[k] *= norm_sc;

            // 8c. Top-K routed experts (Tier-0 VRAM LRU -> Tier-1 Host RAM LRU -> Tier-2 Disk)
            if (!d.run_experts(c, ls, il, idx.data(), topw.data(), io_wait_ms, cpu_wait_ms, err)) {
                cudaStreamSynchronize(cs);
                return false;
            }
        }

        // 9. Folded post-FFN norm + residual gate
        cuda::k_post_norm_resid_gate_f32<<<1, 256, 0, cs>>>(
            c.d_ffn_out, tb.post_ffn_norm, c.d_ffn_inp, tb.ffn_resid_scale, c.d_x, H, cfg.rms_norm_eps);
    }

    // 10. Final RMSNorm + LM Head (resident: one pass; otherwise streamed in chunks)
    DevCtx& c = d.devs[static_cast<size_t>(cur_dev)];
    cudaStream_t cs = c.cs;
    cuda::k_rmsnorm_f32<<<1, 256, 0, cs>>>(c.d_x, d.final_norm_dev, c.d_cur, H, cfg.rms_norm_eps);
    if (d.lm_resident) {
        const int V = cfg.vocab_size;
        trunk_gemv(cs, d.lm_scale_dev ? d.opts.trunk_dtype : 0, d.lm_resident, d.lm_scale_dev, c.d_cur, d.d_logits, V, H, 0);
    } else {
        const int vchunk = d.lm_chunk_rows;
        std::vector<uint16_t> lm_h;
        if (d.lm_host.empty()) lm_h.resize(static_cast<size_t>(vchunk) * H);
        for (int v0 = 0; v0 < cfg.vocab_size; v0 += vchunk) {
            const int vc = std::min(vchunk, cfg.vocab_size - v0);
            const uint16_t* src = nullptr;
            if (!d.lm_host.empty()) {
                src = d.lm_host.data() + static_cast<size_t>(v0) * H;
            } else {
                if (!d.store->read_lm_head_chunk(v0, vc, lm_h.data(), err)) return false;
                src = lm_h.data();
            }
            if (!ck(cudaMemcpyAsync(d.lm_chunk_dev, src, static_cast<size_t>(vc) * H * sizeof(uint16_t),
                                    cudaMemcpyHostToDevice, cs), "h2d lm_head_chunk", err)) return false;
            cuda::k_bf16_gemv_f32<<<(vc + 3) / 4, 128, 0, cs>>>(d.lm_chunk_dev, c.d_cur, d.d_logits + v0, vc, H, 0);
        }
    }

    logits.resize(static_cast<size_t>(cfg.vocab_size));
    if (!ck(cudaMemcpyAsync(logits.data(), d.d_logits, static_cast<size_t>(cfg.vocab_size) * sizeof(float),
                            cudaMemcpyDeviceToHost, cs), "d2h logits", err)) return false;
    if (!ck(cudaStreamSynchronize(cs), "sync forward", err)) return false;

    d.tel.last_step_ms = ms_since(t0);
    d.tel.last_io_wait_ms = io_wait_ms;
    d.tel.last_cpu_wait_ms = cpu_wait_ms;
    return true;
}

bool ErgoCudaEngine::run_full_scale_vram_benchmark(const ErgoConfig& cfg,
                                                   const ErgoRuntimeOpts& opts,
                                                   ErgoCudaTelemetry& out_tel,
                                                   std::string& report,
                                                   std::string& err) {
    // Allocates the 12 GB streaming layout of plan_ergo_vram on one GPU (two trunk buffers, miss staging
    // ring, Tier-0 expert cache, LM-head chunk, full KV, activations) and runs real full-size kernels.
    ErgoCudaEngine eng;
    auto& d = *eng.impl_;
    d.cfg = cfg;
    d.opts = opts;
    d.opts.devices.assign(1, opts.devices.empty() ? opts.device_id : opts.devices[0]);
    if (d.opts.vram_budget_mib == 0) d.opts.vram_budget_mib = 1ULL << 40;
    if (!d.open_devices(err)) return false;
    DevCtx& c = d.devs[0];
    d.opts.vram_budget_mib = c.budget / (1024ULL * 1024ULL);
    d.plan = plan_ergo_vram(cfg, d.opts);
    if (!d.plan.fits) {
        err = "Ergo VRAM plan does not fit: " + d.plan.reason;
        return false;
    }
    d.lm_chunk_rows    = d.plan.lm_head_chunk_rows;
    d.dense_chunk_rows = d.plan.dense_ffn_chunk_rows;
    d.stride = static_cast<size_t>(align_up_u64(cfg.routed_expert_bytes() + 256ULL, 4096ULL));
    cudaStream_t cs = c.cs;

    const size_t ffn_w = static_cast<size_t>(std::max(cfg.shared_intermediate_size, d.dense_chunk_rows));
    if (!d.alloc_trunk_buf(c, c.stream_buf, ffn_w, true, err)) return false;
    if (!d.alloc_trunk_buf(c, d.bench_trunk2, ffn_w, true, err)) return false;
    const int staging_slots = std::max(2, 2 * cfg.num_experts_per_tok);
    if (!d.alloc_dev(c, d.bench_staging, static_cast<size_t>(staging_slots) * d.stride, "expert_staging", err)) return false;

    const uint64_t est_other = d.plan.lm_head_chunk_bytes + d.plan.kv_swa_bytes + d.plan.kv_global_bytes + d.plan.activations_bytes;
    const uint64_t avail = (c.budget > c.tracked + est_other) ? (c.budget - c.tracked - est_other) : 0ULL;
    const int slots = std::min(d.plan.vram_expert_cache_slots, static_cast<int>(avail / d.stride));
    d.plan.vram_expert_cache_slots = slots;
    if (slots > 0) {
        if (!d.alloc_dev(c, c.expert_pool, static_cast<size_t>(slots) * d.stride, "expert_vram_lru", err)) return false;
        d.init_expert_cache(c, slots);
    }
    if (!d.alloc_dev(c, d.lm_chunk_dev, static_cast<size_t>(d.lm_chunk_rows) * cfg.hidden_size, "lm_head_chunk", err)) return false;
    if (!d.alloc_dev(c, d.final_norm_dev, static_cast<size_t>(cfg.hidden_size), "final_norm", err)) return false;
    d.layers.clear();
    d.layers.resize(static_cast<size_t>(cfg.num_hidden_layers));
    for (int il = 0; il < cfg.num_hidden_layers; ++il) {
        if (!d.alloc_kv(c, il, d.layers[static_cast<size_t>(il)].kv, err)) return false;
    }
    if (!d.alloc_acts(c, err)) return false;
    if (!d.alloc_dev(c, d.d_logits, static_cast<size_t>(cfg.vocab_size), "d_logits", err)) return false;

    size_t free_after = 0, total_after = 0;
    cudaMemGetInfo(&free_after, &total_after);
    d.tel.vram_budget_bytes    = c.budget;
    d.tel.vram_expert_slots    = slots;
    d.tel.vram_allocated_bytes = c.tracked;
    d.tel.vram_measured_used   = (c.measured > free_after) ? (c.measured - static_cast<uint64_t>(free_after)) : c.tracked;

    // Zero-init buffers and execute one real full-scale layer (Attention + SWA KV + Global KV +
    // 8x MXFP4 4096x8192 Experts + Shared 8192x8192 Expert + 262144-vocab chunked LM head).
    const int H   = cfg.hidden_size;
    const int Q   = cfg.q_dim();
    const int KV  = cfg.kv_dim();
    const int QKV = cfg.qkv_dim();
    const int HD  = cfg.head_dim;
    const int NH  = cfg.num_attention_heads;
    const int NKV = cfg.num_key_value_heads;
    const int GRP = cfg.num_kv_groups();
    const int SH  = cfg.shared_intermediate_size;
    const int I   = cfg.moe_intermediate_size;
    const bool is_fp8 = (d.opts.kv_dtype == KvDtype::FP8_E4M3);

    cudaMemsetAsync(c.d_x, 0, static_cast<size_t>(H) * sizeof(float), cs);
    cudaMemsetAsync(c.stream_buf.raw_base, 0, c.stream_buf.raw_bytes, cs);
    cudaMemsetAsync(d.bench_staging, 0, static_cast<size_t>(staging_slots) * d.stride, cs);
    cudaMemsetAsync(d.lm_chunk_dev, 0, static_cast<size_t>(d.lm_chunk_rows) * H * sizeof(uint16_t), cs);

    auto t0 = std::chrono::steady_clock::now();
    const TrunkDevBuf& tb = c.stream_buf;

    // Full-size MoE layer compute (100% real kernels at H=8192, QKV=10240, E_active=8 MXFP4, SH=8192)
    cuda::k_rmsnorm_f32<<<1, 256, 0, cs>>>(c.d_x, tb.attn_norm, c.d_cur, H, cfg.rms_norm_eps);
    cuda::k_bf16_gemv_f32<<<(QKV + 3) / 4, 128, 0, cs>>>(tb.wqkv_bf16, c.d_cur, c.d_qkv, QKV, H, 0);
    cuda::k_head_rmsnorm_rope_f32<<<NH,  128, 0, cs>>>(c.d_qkv, tb.q_norm, HD, 0, cfg.rope_theta, cfg.rms_norm_eps, 1);
    cuda::k_head_rmsnorm_rope_f32<<<NKV, 128, 0, cs>>>(c.d_qkv + Q, tb.k_norm, HD, 0, cfg.rope_theta, cfg.rms_norm_eps, 1);
    auto& kv = d.layers[cfg.num_hidden_layers > 1 ? 1 : 0].kv;
    if (is_fp8) {
        cuda::k_kv_write_fp8<<<NKV, 128, 0, cs>>>(c.d_qkv + Q, c.d_qkv + Q + KV,
            static_cast<uint8_t*>(kv.k), static_cast<uint8_t*>(kv.v), kv.k_scales, kv.v_scales, HD);
    } else {
        cuda::k_kv_write_fp16<<<(KV + 255) / 256, 256, 0, cs>>>(c.d_qkv + Q, c.d_qkv + Q + KV,
            static_cast<__half*>(kv.k), static_cast<__half*>(kv.v), KV);
    }
    cuda::k_gqa_attn_decode_f32<<<NH, 128, 0, cs>>>(
        c.d_qkv, kv.k, kv.v, kv.k_scales, kv.v_scales, c.d_attn_out,
        NKV, GRP, HD, 0, 1, kv.cap, kv.is_swa ? 1 : 0, is_fp8 ? 1 : 0);
    cuda::k_bf16_gemv_f32<<<(H + 3) / 4, 128, 0, cs>>>(tb.wo_bf16, c.d_attn_out, c.d_cur, H, Q, 0);
    cuda::k_post_norm_resid_gate_f32<<<1, 256, 0, cs>>>(
        c.d_cur, tb.post_attn_norm, c.d_x, tb.attn_resid_scale, c.d_ffn_inp, H, cfg.rms_norm_eps);
    cuda::k_rmsnorm_f32<<<1, 256, 0, cs>>>(c.d_ffn_inp, tb.ffn_norm, c.d_cur, H, cfg.rms_norm_eps);

    // Shared expert
    cuda::k_bf16_gemv_f32<<<(SH + 3) / 4, 128, 0, cs>>>(tb.shared_up_bf16, c.d_cur, c.d_e_hid, SH, H, 0);
    cuda::k_relu2_inplace_f32<<<(SH + 255) / 256, 256, 0, cs>>>(c.d_e_hid, SH);
    cuda::k_bf16_gemv_f32<<<(H + 3) / 4, 128, 0, cs>>>(tb.shared_down_bf16, c.d_e_hid, c.d_e_out, H, SH, 0);
    cuda::k_expert_norm_accum_f32<<<1, 256, 0, cs>>>(c.d_e_out, tb.shared_out_norm, c.d_ffn_out, H, cfg.rms_norm_eps, 1.0f, 1);

    // 8 active MXFP4 routed experts
    const uint64_t up_b  = static_cast<uint64_t>(I) * (H / 2);
    const uint64_t ups_b = static_cast<uint64_t>(I) * (H / 32);
    const uint64_t dn_b  = static_cast<uint64_t>(H) * (I / 2);
    const uint64_t dns_b = static_cast<uint64_t>(H) * (I / 32);
    const uint64_t n_off = align_up_u64(up_b + ups_b + dn_b + dns_b, 16ULL);
    for (int k = 0; k < cfg.num_experts_per_tok; ++k) {
        const uint8_t* ep = d.bench_staging + static_cast<size_t>(k) * d.stride;
        cuda::k_mxfp4_gemv_f32<<<(I + 3) / 4, 128, 0, cs>>>(ep, ep + up_b, c.d_cur, c.d_e_hid, I, H);
        cuda::k_relu2_inplace_f32<<<(I + 255) / 256, 256, 0, cs>>>(c.d_e_hid, I);
        cuda::k_mxfp4_gemv_f32<<<(H + 3) / 4, 128, 0, cs>>>(ep + up_b + ups_b, ep + up_b + ups_b + dn_b, c.d_e_hid, c.d_e_out, H, I);
        cuda::k_expert_norm_accum_f32<<<1, 256, 0, cs>>>(c.d_e_out, reinterpret_cast<const float*>(ep + n_off),
            c.d_ffn_out, H, cfg.rms_norm_eps, 0.353553f, 1);
    }

    // Chunked 262,144-vocab LM head
    const int vchunk = d.plan.lm_head_chunk_rows;
    for (int v0 = 0; v0 < cfg.vocab_size; v0 += vchunk) {
        const int vc = std::min(vchunk, cfg.vocab_size - v0);
        cuda::k_bf16_gemv_f32<<<(vc + 3) / 4, 128, 0, cs>>>(d.lm_chunk_dev, c.d_cur, d.d_logits + v0, vc, H, 0);
    }

    if (!ck(cudaStreamSynchronize(cs), "sync bench", err)) return false;
    d.tel.last_step_ms = ms_since(t0);

    // Per-kernel timings at full size (each one synced; median of 5).
    auto time_ms = [&](auto&& launch) -> double {
        double best[5];
        for (int r = 0; r < 5; ++r) {
            cudaStreamSynchronize(cs);
            const auto ta = std::chrono::steady_clock::now();
            launch();
            cudaStreamSynchronize(cs);
            best[r] = ms_since(ta);
        }
        std::sort(best, best + 5);
        return best[2];
    };
    const uint8_t* ep0 = d.bench_staging;
    const double t_qkv = time_ms([&] { cuda::k_bf16_gemv_f32<<<(QKV + 3) / 4, 128, 0, cs>>>(tb.wqkv_bf16, c.d_cur, c.d_qkv, QKV, H, 0); });
    const double t_wo  = time_ms([&] { cuda::k_bf16_gemv_f32<<<(H + 3) / 4, 128, 0, cs>>>(tb.wo_bf16, c.d_attn_out, c.d_cur, H, Q, 0); });
    const double t_up  = time_ms([&] { cuda::k_mxfp4_gemv_f32<<<(I + 3) / 4, 128, 0, cs>>>(ep0, ep0 + up_b, c.d_cur, c.d_e_hid, I, H); });
    const double t_dn  = time_ms([&] { cuda::k_mxfp4_gemv_f32<<<(H + 3) / 4, 128, 0, cs>>>(ep0 + up_b + ups_b, ep0 + up_b + ups_b + dn_b, c.d_e_hid, c.d_e_out, H, I); });
    {
        const int8_t* w8 = reinterpret_cast<const int8_t*>(tb.wqkv_bf16);
        const double a = time_ms([&] { cuda::k_i8_gemv_f32<<<(QKV + 3) / 4, 128, 0, cs>>>(w8, d.d_logits, c.d_cur, c.d_qkv, QKV, H, 0); });
        std::printf("  wqkv int8 (--trunk-dtype int8) %.3f ms (%.0f GB/s)\n", a, static_cast<double>(QKV) * H / (a * 1.0e6));
    }
    const double t_lm  = time_ms([&] { cuda::k_bf16_gemv_f32<<<(vchunk + 3) / 4, 128, 0, cs>>>(d.lm_chunk_dev, c.d_cur, d.d_logits, std::min(vchunk, cfg.vocab_size), H, 0); });
    // Attention at a full SWA window and at a long Global context (KV buffers are zero here).
    auto& kv_swa = d.layers[0].kv;
    int gl = 0;
    for (int il = 0; il < cfg.num_hidden_layers; ++il) if (cfg.is_global_layer(il)) { gl = il; break; }
    auto& kv_gl = d.layers[static_cast<size_t>(gl)].kv;
    const int n_gl = kv_gl.cap;
    const double t_att_swa = time_ms([&] { cuda::k_gqa_attn_decode_f32<<<NH, 128, 0, cs>>>(
        c.d_qkv, kv_swa.k, kv_swa.v, kv_swa.k_scales, kv_swa.v_scales, c.d_attn_out,
        NKV, GRP, HD, 0, kv_swa.cap, kv_swa.cap, 1, is_fp8 ? 1 : 0); });
    const double t_att_gl = time_ms([&] { cuda::k_gqa_attn_decode_f32<<<NH, 128, 0, cs>>>(
        c.d_qkv, kv_gl.k, kv_gl.v, kv_gl.k_scales, kv_gl.v_scales, c.d_attn_out,
        NKV, GRP, HD, 0, n_gl, kv_gl.cap, 0, is_fp8 ? 1 : 0); });
    const double t_att2_swa = time_ms([&] { d.launch_attention(c, kv_swa, c.d_qkv, 0, kv_swa.cap, is_fp8); });
    const double t_att2_gl  = time_ms([&] { d.launch_attention(c, kv_gl, c.d_qkv, 0, n_gl, is_fp8); });
    auto gbs = [](double bytes, double ms) { return bytes / (ms * 1e-3) / 1e9; };

    out_tel = d.tel;
    out_tel.device_name = c.name;

    std::ostringstream os;
    os << format_vram_plan(cfg, d.opts, d.plan);
    char buf[1400];
    std::snprintf(buf, sizeof(buf),
        "Full-Scale 1.1T CUDA Verification on %s (sm_%d%d, %.2f GiB total):\n"
        "  Tracked VRAM allocated : %8.1f MiB (%5.2f GiB)\n"
        "  Measured VRAM delta    : %8.1f MiB (%5.2f GiB)\n"
        "  Budget cap             : %8.1f MiB (%5.2f GiB)\n"
        "  Tier-0 VRAM LRU slots  : %d full MXFP4 experts resident\n"
        "  1x full MoE layer + 262K chunked LM-head compute time: %.2f ms\n"
        "  Kernel times (median of 5): wqkv BF16 %.3f ms (%.0f GB/s), wo BF16 %.3f ms (%.0f GB/s),\n"
        "    expert up MXFP4 %.3f ms (%.0f GB/s), expert down MXFP4 %.3f ms (%.0f GB/s), LM-head chunk %.3f ms (%.0f GB/s)\n"
        "  STATUS: %s\n",
        c.name.c_str(), d.tel.sm_major, d.tel.sm_minor,
        static_cast<double>(d.tel.device_total_bytes) / (1024.0 * 1024.0 * 1024.0),
        static_cast<double>(d.tel.vram_allocated_bytes) / (1024.0 * 1024.0),
        static_cast<double>(d.tel.vram_allocated_bytes) / (1024.0 * 1024.0 * 1024.0),
        static_cast<double>(d.tel.vram_measured_used) / (1024.0 * 1024.0),
        static_cast<double>(d.tel.vram_measured_used) / (1024.0 * 1024.0 * 1024.0),
        static_cast<double>(d.tel.vram_budget_bytes) / (1024.0 * 1024.0),
        static_cast<double>(d.tel.vram_budget_bytes) / (1024.0 * 1024.0 * 1024.0),
        d.tel.vram_expert_slots,
        d.tel.last_step_ms,
        t_qkv, gbs(static_cast<double>(QKV) * H * 2.0, t_qkv),
        t_wo,  gbs(static_cast<double>(H) * Q * 2.0, t_wo),
        t_up,  gbs(static_cast<double>(up_b + ups_b), t_up),
        t_dn,  gbs(static_cast<double>(dn_b + dns_b), t_dn),
        t_lm,  gbs(static_cast<double>(std::min(vchunk, cfg.vocab_size)) * H * 2.0, t_lm),
        (d.tel.vram_allocated_bytes <= d.tel.vram_budget_bytes) ? "PASS (STRICTLY WITHIN VRAM BUDGET)" : "FAIL");
    os << buf;
    std::snprintf(buf, sizeof(buf),
        "  Attention, one-kernel: SWA window %d tokens %.3f ms/layer, Global %d tokens %.3f ms/layer\n"
        "  Attention, two-pass  : SWA window %d tokens %.3f ms/layer, Global %d tokens %.3f ms/layer\n",
        kv_swa.cap, t_att_swa, n_gl, t_att_gl, kv_swa.cap, t_att2_swa, n_gl, t_att2_gl);
    os << buf;
    report = os.str();
    return d.tel.vram_allocated_bytes <= d.tel.vram_budget_bytes;
}

}  // namespace strata::ergo
