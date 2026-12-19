// src/muse_glimmer/muse_glimmer_gpu.cu - the Muse-Glimmer CUDA forward (C++20, CUDA 13.5).
//
// The same block and head as the CPU reference in forward.hpp, on one card:
//   RMSNorm (pre- and post-norms), the q/k projections with their per-head RMSNorm, the half-split RoPE, GQA
//   attention (32 query / 2 KV heads x 128) under the causal sliding-window-2048 mask (only the [T,T,T,F]
//   layers with a window mask; the full layers attend to everything), the sigmoid output gate, the SwiGLU
//   FFN, and the head's softcap 20 then logit_scale.
//
// The kernels are written for exactness first: F32 everywhere, one block a row for the matrix-vector
// products, one warp a query head for the attention (an online softmax, no score buffer).  A weight matrix
// is materialized as F32 on the card (its rows read through WeightSource and uploaded once), so the real
// 21 GB file does not fit on a card through this path: the CPU reference is its path until quantized
// kernels exist.
//
// The device is CUDA's order (0 first); the runner's --device/--gpus selects it, and the test checks
// parity against the CPU reference on every visible device.

#include "muse_glimmer_cuda.hpp"

#ifdef STRATA_HAVE_MUSE_GLIMMER_CUDA

#include <cuda_runtime.h>

#include "placement.hpp"

#include "strata/kernels/iq_kernels.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace strata::muse_glimmer {
namespace {

constexpr int kThreads = 256;
constexpr int kWarp = 32;
constexpr int64_t kInitialContext = 16;

void cuda_check(cudaError_t st, const char* what) {
    if (st != cudaSuccess) throw std::runtime_error(std::string("Muse-Glimmer CUDA: ") + what + ": " + cudaGetErrorString(st));
}

struct DevFree {
    void operator()(void* p) const {
        if (p != nullptr) cudaFree(p);
    }
};
using DevPtr = std::unique_ptr<void, DevFree>;

int blocks_of(int64_t n) { return (int) ((n + kThreads - 1) / kThreads); }

/// One weight matrix on the card: F32 values (the reference dot), or the GGUF blocks as stored (the engine's
/// quantized matvec reads them).
struct GpuMat {
    float* f32 = nullptr;
    const void* raw = nullptr;
    int type = -1;
    int64_t rows = 0, cols = 0;
};

// ---- kernels ---------------------------------------------------------------------------------------

/// The sum over a block, in shared memory `sh` (blockDim a power of two).
__device__ float block_sum(float v, float* sh) {
    sh[threadIdx.x] = v;
    __syncthreads();
    for (int s = (int) blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) sh[threadIdx.x] += sh[threadIdx.x + s];
        __syncthreads();
    }
    return sh[0];
}

/// out[row] = rms_norm(x[row]) * w over n, one block a row (in place allowed).
__global__ void k_rms_norm(const float* x, const float* w, float* out, int n, float eps) {
    extern __shared__ float sh[];
    const float* xr = x + (size_t) blockIdx.x * n;
    float* orow = out + (size_t) blockIdx.x * n;
    float s = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) s += xr[i] * xr[i];
    s = block_sum(s, sh);
    const float r = rsqrtf(s / (float) n + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) orow[i] = xr[i] * r * w[i];
}

/// y[r] = dot(W row r, x), one block a row.
__global__ void k_gemv(const float* W, const float* x, float* y, int cols) {
    extern __shared__ float sh[];
    const float* row = W + (size_t) blockIdx.x * cols;
    float s = 0.0f;
    for (int i = threadIdx.x; i < cols; i += blockDim.x) s += row[i] * x[i];
    s = block_sum(s, sh);
    if (threadIdx.x == 0) y[blockIdx.x] = s;
}

/// The half-split rotation, the CPU reference's formula: pair (i, i + D/2) turns by pos * base^(-2i/D);
/// one block a head, the angle in double as on the host.
__global__ void k_rope(float* x, int D, int pos, float base) {
    float* v = x + (size_t) blockIdx.x * D;
    const int half = D / 2;
    for (int i = threadIdx.x; i < half; i += blockDim.x) {
        const double theta = (double) pos * pow((double) base, -2.0 * (double) i / (double) D);
        const float cs = (float) cos(theta), sn = (float) sin(theta);
        const float a = v[i], b = v[i + half];
        v[i] = a * cs - b * sn;
        v[i + half] = a * sn + b * cs;
    }
}

/// The sum over a warp, on every lane.
__device__ float warp_all_sum(float v) {
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

/// One warp a query head: GQA (KV head = head / (H / KVH)), causal over [lo, pos] (lo is the window's first
/// position on a sliding layer, 0 on a full one), an online softmax with no score buffer, D <= 256.
__global__ void k_attention(const float* q, const float* cache, float* out, int H, int KVH, int D, int pos, int lo,
                            int kvw) {
    const int h = blockIdx.x, lane = threadIdx.x;
    const int kvh = h / (H / KVH);
    const float* qh = q + (size_t) h * D;
    float m = -INFINITY, s = 0.0f;
    float acc[8] = {};   // D <= 32 * 8, one value a lane; unrolled so the array lives in registers
    for (int p = lo; p <= pos; ++p) {
        const float* kp = cache + (size_t) p * 2 * kvw + kvh * D;
        float dot = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int d = lane + 32 * j;
            if (d < D) dot += qh[d] * kp[d];
        }
        const float sc = warp_all_sum(dot) * rsqrtf((float) D);
        if (sc > m) {
            const float corr = expf(m - sc);   // the first key: m is -inf, corr 0
            s *= corr;
#pragma unroll
            for (int j = 0; j < 8; ++j) acc[j] *= corr;
            m = sc;
        }
        const float e = expf(sc - m);
        s += e;
        const float* vp = kp + kvw;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int d = lane + 32 * j;
            if (d < D) acc[j] += e * vp[d];
        }
    }
    float* o = out + (size_t) h * D;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int d = lane + 32 * j;
        if (d < D) o[d] = acc[j] / s;
    }
}

/// o[i] *= sigmoid(z[i]).
__global__ void k_gate_sigmoid_mul(float* o, const float* z, int n) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x)
        o[i] *= 1.0f / (1.0f + expf(-z[i]));
}

/// g[i] = silu(g[i]) * u[i].
__global__ void k_swiglu(float* g, const float* u, int n) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x)
        g[i] = (g[i] / (1.0f + expf(-g[i]))) * u[i];
}

__global__ void k_add(float* x, const float* y, int n) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) x[i] += y[i];
}

/// The head's last two steps: the softcap (tanh(t / cap) * cap, when cap > 0), then the logit scale.
__global__ void k_head_finalize(float* t, int n, float cap, float scale) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) {
        float v = t[i];
        if (cap > 0.0f) v = cap * tanhf(v / cap);
        t[i] = v * scale;
    }
}

// ---- the model -------------------------------------------------------------------------------------

// ---- the placement -----------------------------------------------------------------------------
/// Every forward matrix's bytes, read through the weight source (no rows are widened: Mat's raw view
/// gives the stored size, and a source without one costs rows x cols x 4).
std::vector<MatFootprint> footprints_of(const Config& cfg, const WeightSource& w) {
    std::vector<MatFootprint> out;
    auto add = [&](const std::string& name, int64_t layer) {
        Mat m = w.mat(name);
        if (!m) throw std::runtime_error("Muse-Glimmer CUDA: the model has no tensor " + name);
        const uint64_t bytes = m.raw != nullptr && m.raw_type != 0
                                   ? (uint64_t) m.raw_row_bytes * (uint64_t) m.rows
                                   : (uint64_t) m.rows * (uint64_t) m.cols * sizeof(float);
        out.push_back({name, layer, bytes});
    };
    for (const core::TensorWant& t : core::global_tensors(cfg.g)) add(t.name, -1);
    for (int64_t l = 0; l < cfg.g.n_layers; ++l)
        for (const core::TensorWant& t : core::layer_tensors(cfg.g, l)) add("blk." + std::to_string(l) + "." + t.name, l);
    return out;
}
TierBudget budget_of(const PlacementOptions& o, int device) {
    TierBudget b;
    cuda_check(cudaSetDevice(device), "cudaSetDevice");
    size_t free_b = 0, total_b = 0;
    cuda_check(cudaMemGetInfo(&free_b, &total_b), "cudaMemGetInfo");
    const int64_t reserve = (o.reserve_mib >= 0 ? o.reserve_mib : 1024) << 20;
    int64_t usable = (int64_t) free_b - reserve;
    if (o.vram_budget_mib >= 0) usable = std::min(usable, o.vram_budget_mib << 20);
    b.vram_bytes = std::max<int64_t>(usable, 0);
    const int64_t ram = o.ram_budget_mib >= 0 ? o.ram_budget_mib << 20 : 0;
    b.pinned_bytes = std::min<int64_t>(ram / 4, 2ll << 30);   // pinned memory is the scarce part
    b.ram_bytes = ram - b.pinned_bytes;
    if (!o.nvme_dir.empty()) {
        std::error_code ec;
        const auto sp = std::filesystem::space(o.nvme_dir, ec);
        b.nvme_bytes = ec ? 0 : (int64_t) sp.available;
    }
    return b;
}

/// One forward matrix and where it lives: resident on the card, a host copy (pinned or pageable),
/// or a range of the NVMe spill file, streamed into a staging slot when it is used.
struct TieredMat {
    GpuMat resident;          // Tier::kVram
    Tier tier = Tier::kVram;
    void* host = nullptr;     // the pinned or pageable host copy
    uint64_t spill_offset = 0;
    uint64_t bytes = 0;
    int type = -1;            // the raw ggml type; -1: F32
    int64_t rows = 0, cols = 0;
    int slot = -1;            // the staging slot, while a copy is in flight or the tensor is in use
    cudaEvent_t ready = nullptr;
    GpuMat staged;            // the staging slot's view, while in use
};

class CudaModel final : public Runner {
public:
    CudaModel(const Config& cfg, const WeightSource& w, int device, const PlacementOptions* placement)
        : cfg_(cfg), dev_(device) {
        const core::ModelGeometry& g = cfg_.g;
        if (g.family != ModelFamily::MuseGlimmer)
            throw std::runtime_error("Muse-Glimmer CUDA: the geometry is not the Muse-Glimmer family");
        if (g.qsa_interval != 4)
            throw std::runtime_error("Muse-Glimmer CUDA: only the 3 sliding : 1 full pattern (interval 4) is implemented");
        if (g.n_head <= 0 || g.n_head_kv <= 0 || g.head_dim <= 0 || g.head_dim % 2 != 0 || g.n_head % g.n_head_kv != 0)
            throw std::runtime_error("Muse-Glimmer CUDA: the attention head counts are inconsistent");
        if (g.head_dim > 256)
            throw std::runtime_error("Muse-Glimmer CUDA: head_dim is over 256, the attention kernel's per-lane registers");
        if (g.n_embd <= 0 || g.n_ff <= 0 || g.n_vocab <= 0)
            throw std::runtime_error("Muse-Glimmer CUDA: the embedding, FFN or vocabulary width is not positive");
        int count = 0;
        cuda_check(cudaGetDeviceCount(&count), "cudaGetDeviceCount");
        if (device < 0 || device >= count)
            throw std::runtime_error("CUDA device " + std::to_string(device) + " is not there (" + std::to_string(count) + " visible)");
        cuda_check(cudaSetDevice(dev_), "cudaSetDevice");
        cudaDeviceProp prop{};
        cuda_check(cudaGetDeviceProperties(&prop, dev_), "cudaGetDeviceProperties");
        name_ = prop.name;
        const int64_t N = g.n_embd, V = g.n_vocab, D = g.head_dim;
        const int64_t QW = g.n_head * D, KVW = g.n_head_kv * D, FF = g.n_ff;
        if (placement != nullptr) plan(*placement, w);
        emb_ = make_tiered(w, "token_embd.weight", V, N);
        out_ = make_tiered(w, "output.weight", V, N);
        out_norm_ = upload_vec(w, "output_norm.weight", N);
        layers_.resize((size_t) g.n_layers);
        for (int64_t l = 0; l < g.n_layers; ++l) {
            Layer& L = layers_[(size_t) l];
            auto t = [&](const char* s) { return "blk." + std::to_string(l) + "." + s; };
            L.an = upload_vec(w, t("attn_norm.weight"), N);
            L.wq = make_tiered(w, t("attn_q.weight"), QW, N);
            L.wk = make_tiered(w, t("attn_k.weight"), KVW, N);
            L.wv = make_tiered(w, t("attn_v.weight"), KVW, N);
            L.wg = make_tiered(w, t("attn_gate.weight"), QW, N);
            L.qn = upload_vec(w, t("attn_q_norm.weight"), D);
            L.kn = upload_vec(w, t("attn_k_norm.weight"), D);
            L.wo = make_tiered(w, t("attn_output.weight"), N, QW);
            L.pa = upload_vec(w, t("post_attention_norm.weight"), N);
            L.fn = upload_vec(w, t("ffn_norm.weight"), N);
            L.fg = make_tiered(w, t("ffn_gate.weight"), FF, N);
            L.fu = make_tiered(w, t("ffn_up.weight"), FF, N);
            L.fd = make_tiered(w, t("ffn_down.weight"), N, FF);
            L.pf = upload_vec(w, t("post_ffw_norm.weight"), N);
        }
        // the order one step streams in: the placement prefetches one ahead of it
        stream_order_.push_back(&emb_);
        for (Layer& L : layers_)
            for (TieredMat* m : {&L.wq, &L.wk, &L.wv, &L.wg, &L.wo, &L.fg, &L.fu, &L.fd}) stream_order_.push_back(m);
        stream_order_.push_back(&out_);
        kv_.resize((size_t) g.n_layers);
        kv_own_.resize((size_t) g.n_layers);
        for (int64_t l = 0; l < g.n_layers; ++l) {
            kv_own_[(size_t) l].reset(alloc_raw((size_t) (2 * kInitialContext * KVW)));
            kv_[(size_t) l] = (float*) kv_own_[(size_t) l].get();
        }
        cap_ = kInitialContext;
        x_ = alloc(N); h_ = alloc(N); q_ = alloc(QW); k_ = alloc(KVW); v_ = alloc(KVW); z_ = alloc(QW);
        o_ = alloc(QW); aout_ = alloc(N); fg_ = alloc(FF); fu_ = alloc(FF); fd_ = alloc(N); logits_ = alloc(V);
        if (xq_cols_ > 0) xq_ = alloc((size_t) (xq_cols_ / 32 * 9));   // a q8_1 block is 36 bytes (9 floats)
        cuda_check(cudaGetLastError(), "the setup");
    }

    ~CudaModel() override {
        for (TieredMat* m : stream_order_)
            if (m->ready != nullptr) cudaEventDestroy(m->ready);
        if (copy_stream_ != nullptr) cudaStreamDestroy(copy_stream_);
        for (cudaEvent_t& e : slot_done_)
            if (e != nullptr) cudaEventDestroy(e);
        for (cudaEvent_t& e : dma_done_)
            if (e != nullptr) cudaEventDestroy(e);
        for (void* p : host_pinned_) cudaFreeHost(p);
        for (void* p : host_pageable_) std::free(p);
        spill_out_.close();
        spill_in_.close();   // the file must be closed before it can be removed (Windows)
        if (!spill_path_.empty()) {
            std::error_code ec;
            std::filesystem::remove(spill_path_, ec);
        }
    }

    const Config& config() const override { return cfg_; }
    int64_t position() const override { return pos_; }

    void reset() override {
        pos_ = 0;
        cudaSetDevice(dev_);
        for (const DevPtr& p : kv_own_)
            if (p) cudaMemset(p.get(), 0, kv_bytes());
        (void) cudaGetLastError();
    }

    bool step(int64_t token, std::vector<float>& logits, std::string& err) override {
        try {
            const core::ModelGeometry& g = cfg_.g;
            if (token < 0 || token >= g.n_vocab)
                throw std::runtime_error("Muse-Glimmer CUDA: token " + std::to_string(token) + " is outside the vocabulary");
            cuda_check(cudaSetDevice(dev_), "cudaSetDevice");
            reserve(pos_ + 1);
            const int64_t N = g.n_embd, V = g.n_vocab, H = g.n_head, KVH = g.n_head_kv, D = g.head_dim;
            const int64_t QW = H * D, KVW = KVH * D, FF = g.n_ff;
            prefetch_cursor_ = 0;
            prefetch_next();
            {   // the embedding: a quantized table through iq_embed_rows, else its row copied
                const GpuMat& E = use(emb_);
                if (emb_.type >= 0 && E.raw != nullptr) {
                    const int32_t t32 = (int32_t) token;
                    cuda_check(cudaMemcpy(tok_dev_, &t32, sizeof t32, cudaMemcpyHostToDevice), "the token id");
                    kernels::iq_embed_rows(E.type, E.raw, emb_row_bytes_, tok_dev_, 1, N, x_, nullptr);
                } else {
                    cuda_check(cudaMemcpy(x_, E.f32 + token * N, (size_t) N * sizeof(float), cudaMemcpyDeviceToDevice), "the embedding row");
                }
                done(emb_);
                prefetch_next();
            }
            // a gemv whose weight may be streamed: prefetch the next one while this runs
            auto gemv_t = [&](TieredMat& W, const float* x, float* y) {
                const GpuMat& M = use(W);
                gemv(M, x, y);
                done(W);
                prefetch_next();
            };
            for (int64_t l = 0; l < g.n_layers; ++l) {
                Layer& L = layers_[(size_t) l];
                cuda_check(cudaMemcpy(h_, x_, (size_t) N * sizeof(float), cudaMemcpyDeviceToDevice), "the residual copy");
                launch_rms_norm(h_, L.an, N, 1);
                gemv_t(L.wq, h_, q_);
                gemv_t(L.wk, h_, k_);
                gemv_t(L.wv, h_, v_);
                gemv_t(L.wg, h_, z_);
                launch_rms_norm(q_, L.qn, D, H);
                launch_rms_norm(k_, L.kn, D, KVH);
                k_rope<<<H, 64>>>(q_, (int) D, (int) pos_, (float) cfg_.rope_base);
                k_rope<<<KVH, 64>>>(k_, (int) D, (int) pos_, (float) cfg_.rope_base);
                float* cache = kv_[(size_t) l];
                cuda_check(cudaMemcpy(cache + 2 * pos_ * KVW, k_, (size_t) KVW * sizeof(float), cudaMemcpyDeviceToDevice), "the K cache");
                cuda_check(cudaMemcpy(cache + (2 * pos_ + 1) * KVW, v_, (size_t) KVW * sizeof(float), cudaMemcpyDeviceToDevice), "the V cache");
                const int lo = full_attention_layer(g, l) ? 0 : (int) std::max<int64_t>(0, pos_ - cfg_.sliding_window + 1);
                k_attention<<<H, kWarp>>>(q_, cache, o_, (int) H, (int) KVH, (int) D, (int) pos_, lo, (int) KVW);
                k_gate_sigmoid_mul<<<blocks_of(QW), kThreads>>>(o_, z_, (int) QW);
                gemv_t(L.wo, o_, aout_);
                launch_rms_norm(aout_, L.pa, N, 1);
                k_add<<<blocks_of(N), kThreads>>>(x_, aout_, (int) N);
                cuda_check(cudaMemcpy(h_, x_, (size_t) N * sizeof(float), cudaMemcpyDeviceToDevice), "the residual copy");
                launch_rms_norm(h_, L.fn, N, 1);
                gemv_t(L.fg, h_, fg_);
                gemv_t(L.fu, h_, fu_);
                k_swiglu<<<blocks_of(FF), kThreads>>>(fg_, fu_, (int) FF);
                gemv_t(L.fd, fg_, fd_);
                launch_rms_norm(fd_, L.pf, N, 1);
                k_add<<<blocks_of(N), kThreads>>>(x_, fd_, (int) N);
            }
            launch_rms_norm(x_, out_norm_, N, 1);
            gemv_t(out_, x_, logits_);
            k_head_finalize<<<blocks_of(V), kThreads>>>(logits_, (int) V, cfg_.logit_softcap, cfg_.logit_scale);
            cuda_check(cudaGetLastError(), "a kernel launch");
            cuda_check(cudaDeviceSynchronize(), "the forward");
            logits.assign((size_t) V, 0.0f);
            cuda_check(cudaMemcpy(logits.data(), logits_, (size_t) V * sizeof(float), cudaMemcpyDeviceToHost), "the logits");
            ++pos_;
            return true;
        } catch (const std::exception& e) {
            err = e.what();
            return false;
        }
    }

private:
    struct Layer {
        float* an = nullptr;
        TieredMat wq, wk, wv, wg;
        float* qn = nullptr;
        float* kn = nullptr;
        TieredMat wo;
        float* pa = nullptr;
        float* fn = nullptr;
        TieredMat fg, fu, fd;
        float* pf = nullptr;
    };

    /// Plans the tiers, then plans again while the two staging slots' size changes what VRAM the
    /// weights have left.  The staging is the largest streamed matrix (bounded by the model, not by
    /// the tensor count), two slots for the overlap.
    void plan(const PlacementOptions& o, const WeightSource& w) {
        nvme_dir_ = o.nvme_dir;
        const std::vector<MatFootprint> feet = footprints_of(cfg_, w);
        const TierBudget budget = budget_of(o, dev_);
        int64_t stage = 0;
        PlacementPlan best;
        for (int it = 0; it < 4; ++it) {
            TierBudget b = budget;
            if (b.vram_bytes >= 0) b.vram_bytes = std::max<int64_t>(0, b.vram_bytes - 2 * stage);
            best = plan_matrix_placement(feet, b);
            int64_t want = 0;
            for (const PlacedMat& m : best.mats)
                if (m.tier != Tier::kVram) want = std::max<int64_t>(want, (int64_t) m.bytes);
            if (want == stage) break;
            stage = want;
        }
        if (!best.fits)
            throw std::runtime_error("Muse-Glimmer CUDA: the model does not fit VRAM + RAM + the NVMe spill; "
                                     "raise a budget or free space");
        plan_ = std::move(best);
        for (size_t i = 0; i < plan_.mats.size(); ++i) plan_index_[plan_.mats[i].name] = i;
        stage_bytes_ = (size_t) stage;
        int64_t nvme_max = 0;
        for (const PlacedMat& m : plan_.mats)
            if (m.tier == Tier::kNvme) nvme_max = std::max<int64_t>(nvme_max, (int64_t) m.bytes);
        if (stage_bytes_ > 0) {
            for (int s = 0; s < 2; ++s) stage_[s] = (float*) alloc_bytes(stage_bytes_);
            cuda_check(cudaStreamCreateWithFlags(&copy_stream_, cudaStreamNonBlocking), "the copy stream");
            for (int s = 0; s < 2; ++s) {
                cuda_check(cudaEventCreateWithFlags(&slot_done_[s], cudaEventDisableTiming), "the staging events");
                cuda_check(cudaEventCreateWithFlags(&dma_done_[s], cudaEventDisableTiming), "the spill events");
            }
            if (nvme_max > 0)
                for (int s = 0; s < 2; ++s) read_buf_[s] = alloc_host((size_t) nvme_max, /*pinned*/ true);
        }
    }

    // ---- staging: two slots, the copies on their own stream ahead of the compute stream ------------
    void prefetch_next() {
        while (prefetch_cursor_ < stream_order_.size()) {
            TieredMat& m = *stream_order_[prefetch_cursor_++];
            if (m.tier == Tier::kVram || m.slot >= 0) continue;
            prefetch(m);
            return;
        }
    }
    void prefetch(TieredMat& m) {
        const int slot = next_slot_;
        next_slot_ ^= 1;
        if (slot_used_[slot])
            cuda_check(cudaStreamWaitEvent(copy_stream_, slot_done_[slot], 0), "the staging reuse wait");
        if (m.tier == Tier::kNvme) {
            // the read buffer of this slot is reused: its last DMA must have completed (the host
            // read below would otherwise overwrite it under the copy engine)
            if (dma_used_[slot]) cuda_check(cudaEventSynchronize(dma_done_[slot]), "the spill read wait");
            spill_read(m.spill_offset, m.bytes, read_buf_[slot]);
            cuda_check(cudaMemcpyAsync(stage_[slot], read_buf_[slot], (size_t) m.bytes, cudaMemcpyHostToDevice, copy_stream_),
                       "the spill copy");
            cuda_check(cudaEventRecord(dma_done_[slot], copy_stream_), "the spill copy event");
            dma_used_[slot] = true;
        } else {
            cuda_check(cudaMemcpyAsync(stage_[slot], m.host, (size_t) m.bytes, cudaMemcpyHostToDevice, copy_stream_),
                       "the staged copy");
        }
        cuda_check(cudaEventRecord(m.ready, copy_stream_), "the staging ready event");
        m.slot = slot;
    }
    const GpuMat& use(TieredMat& m) {
        if (m.tier == Tier::kVram) return m.resident;
        if (m.slot < 0) prefetch(m);   // a use the prefetch did not reach
        cuda_check(cudaStreamWaitEvent(nullptr, m.ready, 0), "the staging wait");
        m.staged.f32 = m.type < 0 ? (float*) stage_[m.slot] : nullptr;
        m.staged.raw = m.type < 0 ? nullptr : (const void*) stage_[m.slot];
        m.staged.type = m.type;
        m.staged.rows = m.rows;
        m.staged.cols = m.cols;
        return m.staged;
    }
    void done(TieredMat& m) {
        if (m.tier == Tier::kVram) return;
        cuda_check(cudaEventRecord(slot_done_[m.slot], nullptr), "the staging done event");
        slot_used_[m.slot] = true;
        m.slot = -1;
    }

    // ---- memory -----------------------------------------------------------------------------------
    void* alloc_raw(size_t n) {
        void* p = nullptr;
        cuda_check(cudaMalloc(&p, n * sizeof(float)), "cudaMalloc");
        return p;
    }
    float* alloc(size_t n) {
        owned_.emplace_back(alloc_raw(n));
        return (float*) owned_.back().get();
    }
    void* alloc_bytes(size_t bytes) {
        void* p = nullptr;
        cuda_check(cudaMalloc(&p, bytes), "cudaMalloc");
        owned_.emplace_back(p);
        return p;
    }
    void* alloc_host(size_t bytes, bool pinned) {
        void* p = nullptr;
        if (pinned) {
            cuda_check(cudaHostAlloc(&p, bytes, cudaHostAllocDefault), "cudaHostAlloc");
            host_pinned_.push_back(p);
        } else {
            p = std::malloc(bytes);
            if (p == nullptr) throw std::bad_alloc();
            host_pageable_.push_back(p);
        }
        return p;
    }
    uint64_t kv_bytes() const {
        return (uint64_t) (2 * cap_ * cfg_.g.n_head_kv * cfg_.g.head_dim) * sizeof(float);
    }
    void reserve(int64_t cap) {
        if (cap <= cap_) return;
        const int64_t want = std::max<int64_t>(cap, cap_ * 2);
        const int64_t kvw = cfg_.g.n_head_kv * cfg_.g.head_dim;
        for (size_t l = 0; l < kv_.size(); ++l) {
            DevPtr np(alloc_raw((size_t) (2 * want * kvw)));
            if (pos_ > 0)
                cuda_check(cudaMemcpy(np.get(), kv_[l], (size_t) (2 * pos_ * kvw) * sizeof(float), cudaMemcpyDeviceToDevice), "the KV move");
            kv_own_[l].swap(np);   // the old buffer frees as `np` goes out of scope
            kv_[l] = (float*) kv_own_[l].get();
        }
        cap_ = want;
    }

    // ---- the spill file: a 64-bit seek index of the NVMe tier --------------------------------------
    void spill_write(TieredMat& t, const Mat& m, int64_t rows, int64_t cols) {
        if (spill_path_.empty()) {
            static int counter = 0;
            spill_path_ = std::filesystem::path(nvme_dir_) /
                          ("muse-glimmer-spill-" + std::to_string(++counter) + "-" +
                           std::to_string((unsigned long long) (uintptr_t) this) + ".bin");
            spill_out_.open(spill_path_, std::ios::binary | std::ios::trunc);
            if (!spill_out_) throw std::runtime_error("Muse-Glimmer CUDA: cannot create the spill file " + spill_path_.string());
        }
        t.spill_offset = spill_size_;
        if (m.raw != nullptr && m.raw_type != 0) {
            for (int64_t r = 0; r < rows; ++r)
                spill_out_.write((const char*) m.raw + (size_t) r * m.raw_row_bytes, (std::streamsize) m.raw_row_bytes);
        } else {
            std::vector<float> row((size_t) cols);
            for (int64_t r = 0; r < rows; ++r) {
                std::memcpy(row.data(), m.row(r), (size_t) cols * sizeof(float));
                spill_out_.write((const char*) row.data(), (std::streamsize) (cols * sizeof(float)));
            }
        }
        spill_out_.flush();
        if (!spill_out_) throw std::runtime_error("Muse-Glimmer CUDA: writing the spill file failed");
        spill_size_ += t.bytes;
    }
    void spill_read(uint64_t offset, uint64_t bytes, void* dst) {
        if (!spill_in_.is_open()) {
            spill_in_.open(spill_path_, std::ios::binary);
            if (!spill_in_) throw std::runtime_error("Muse-Glimmer CUDA: cannot read the spill file " + spill_path_.string());
        }
        spill_in_.clear();
        spill_in_.seekg((std::streamoff) offset);
        spill_in_.read((char*) dst, (std::streamsize) bytes);
        if ((uint64_t) spill_in_.gcount() != bytes)
            throw std::runtime_error("Muse-Glimmer CUDA: the spill file read at " + std::to_string(offset) + " failed");
    }

    // ---- the tensors -------------------------------------------------------------------------------
    /// A forward matrix: resident when the plan says VRAM (the default path: everything), else a host
    /// copy (pinned or pageable) or a spill-file range, with an event for its staging.
    TieredMat make_tiered(const WeightSource& w, const std::string& name, int64_t rows, int64_t cols) {
        Mat m = w.mat(name);
        if (!m) throw std::runtime_error("Muse-Glimmer CUDA: the model has no tensor " + name);
        if (m.rows != rows || m.cols != cols)
            throw std::runtime_error("Muse-Glimmer CUDA: " + name + " is [" + std::to_string(m.cols) + ", " +
                                     std::to_string(m.rows) + "], the forward needs [" + std::to_string(cols) + ", " +
                                     std::to_string(rows) + "]");
        TieredMat t;
        t.rows = rows;
        t.cols = cols;
        t.type = (m.raw != nullptr && m.raw_type != 0) ? (int) m.raw_type : -1;
        t.bytes = t.type >= 0 ? (uint64_t) m.raw_row_bytes * (uint64_t) rows
                             : (uint64_t) rows * (uint64_t) cols * sizeof(float);
        if (!plan_.mats.empty()) {
            const auto it = plan_index_.find(name);
            if (it != plan_index_.end()) t.tier = plan_.mats[it->second].tier;
        }
        if (name == "token_embd.weight" && t.type >= 0) {
            // the embedding kernel's types and its 256-value tiles
            if (!kernels::embed_type_supported(t.type) || cols % 256 != 0)
                throw std::runtime_error("Muse-Glimmer CUDA: token_embd.weight is ggml type " + std::to_string(t.type) +
                                         ", which iq_embed_rows does not take");
            emb_row_bytes_ = m.raw_row_bytes;
            void* tok = nullptr;
            cuda_check(cudaMalloc(&tok, sizeof(int32_t)), "cudaMalloc for the token id");
            owned_.emplace_back(tok);
            tok_dev_ = (int32_t*) tok;
        }
        if (t.tier == Tier::kVram) {
            t.resident = upload_mat(w, name, rows, cols);
        } else {
            if (t.type >= 0) {
                if (name != "token_embd.weight" && !kernels::iq_mmvq_supported(t.type))
                    throw std::runtime_error("Muse-Glimmer CUDA: " + name + " is ggml type " + std::to_string(t.type) +
                                             ", which iq_mmvq does not support; the CPU reference runs it");
                if (cols % 32 != 0)
                    throw std::runtime_error("Muse-Glimmer CUDA: " + name + "'s row width " + std::to_string(cols) +
                                             " is not a multiple of 32 (the q8_1 activation)");
                xq_cols_ = std::max<int64_t>(xq_cols_, cols);
            }
            if (t.tier == Tier::kNvme) {
                spill_write(t, m, rows, cols);
            } else {
                t.host = alloc_host((size_t) t.bytes, t.tier == Tier::kRamPinned);
                fill_host(t.host, m, rows, cols);
            }
            cuda_check(cudaEventCreateWithFlags(&t.ready, cudaEventDisableTiming), "the staging event");
        }
        return t;
    }
    static void fill_host(void* dst, const Mat& m, int64_t rows, int64_t cols) {
        uint8_t* d = (uint8_t*) dst;
        if (m.raw != nullptr && m.raw_type != 0) {
            std::memcpy(d, m.raw, (size_t) rows * m.raw_row_bytes);
        } else {
            for (int64_t r = 0; r < rows; ++r)
                std::memcpy(d + (size_t) r * (size_t) cols * sizeof(float), m.row(r), (size_t) cols * sizeof(float));
        }
    }

    // ---- launches ----------------------------------------------------------------------------------
    void launch_rms_norm(float* x, const float* w, int n, int rows) {
        k_rms_norm<<<rows, kThreads, (size_t) kThreads * sizeof(float)>>>(x, w, x, n, cfg_.rms_eps);
    }
    /// y = W x: the F32 reference kernel for F32 weights, the engine's quantized matvec (iq_mmvq) for the
    /// GGUF blocks, its activation quantized to q8_1 on the device first.
    void gemv(const GpuMat& W, const float* x, float* y) {
        if (W.f32 != nullptr) {
            k_gemv<<<(int) W.rows, kThreads, (size_t) kThreads * sizeof(float)>>>(W.f32, x, y, (int) W.cols);
            return;
        }
        kernels::quantize_q8_1_rows(x, 1, W.cols, xq_, nullptr);
        kernels::iq_mmvq(W.type, W.raw, xq_, y, (int) W.cols, (int) W.rows, 1, nullptr);
    }

    // ---- the tensors as files (the F32 widening is the default path's) ------------------------------
    GpuMat upload_mat(const WeightSource& w, const std::string& name, int64_t rows, int64_t cols) {
        Mat m = w.mat(name);
        if (!m) throw std::runtime_error("Muse-Glimmer CUDA: the model has no tensor " + name);
        GpuMat g;
        g.rows = rows;
        g.cols = cols;
        if (m.raw != nullptr && m.raw_type != 0) {
            if (!kernels::iq_mmvq_supported((int) m.raw_type))
                throw std::runtime_error("Muse-Glimmer CUDA: " + name + " is ggml type " + std::to_string(m.raw_type) +
                                         ", which iq_mmvq does not support; the CPU reference runs it");
            if (cols % 32 != 0)
                throw std::runtime_error("Muse-Glimmer CUDA: " + name + "'s row width " + std::to_string(cols) +
                                         " is not a multiple of 32 (the q8_1 activation)");
            g.raw = upload_bytes(m.raw, (size_t) rows * m.raw_row_bytes, name);
            g.type = (int) m.raw_type;
            xq_cols_ = std::max<int64_t>(xq_cols_, cols);
            return g;
        }
        g.f32 = alloc((size_t) (rows * cols));
        std::vector<float> host((size_t) (rows * cols));
        for (int64_t r = 0; r < rows; ++r) std::memcpy(host.data() + (size_t) (r * cols), m.row(r), (size_t) cols * sizeof(float));
        cuda_check(cudaMemcpy(g.f32, host.data(), host.size() * sizeof(float), cudaMemcpyHostToDevice), ("the upload of " + name).c_str());
        return g;
    }
    const void* upload_bytes(const void* src, size_t bytes, const std::string& what) {
        void* p = nullptr;
        cuda_check(cudaMalloc(&p, bytes), ("cudaMalloc for " + what).c_str());
        owned_.emplace_back(p);
        cuda_check(cudaMemcpy(p, src, bytes, cudaMemcpyHostToDevice), ("the upload of " + what).c_str());
        return p;
    }
    float* upload_vec(const WeightSource& w, const std::string& name, int64_t n) {
        const float* v = w.vec(name, n);
        if (v == nullptr) throw std::runtime_error("Muse-Glimmer CUDA: the model has no tensor " + name);
        const void* p = upload_bytes(v, (size_t) n * sizeof(float), name);
        return (float*) p;
    }

    Config cfg_;
    int dev_ = 0;
    std::string name_;
    int64_t pos_ = 0, cap_ = 0;
    std::vector<DevPtr> owned_;          // the weights and the scratch, freed at the end
    std::vector<DevPtr> kv_own_;         // the KV cache, reallocated when the context grows
    std::vector<float*> kv_;
    std::vector<Layer> layers_;
    TieredMat emb_;
    TieredMat out_;
    const float* out_norm_ = nullptr;
    int32_t* tok_dev_ = nullptr;
    size_t emb_row_bytes_ = 0;
    float* xq_ = nullptr;        // the q8_1 activation of the widest quantized gemv
    int64_t xq_cols_ = 0;
    // the placement
    PlacementPlan plan_;
    std::map<std::string, size_t> plan_index_;
    std::vector<TieredMat*> stream_order_;
    size_t prefetch_cursor_ = 0;
    float* stage_[2] = {nullptr, nullptr};
    size_t stage_bytes_ = 0;
    int next_slot_ = 0;
    bool slot_used_[2] = {false, false};
    cudaEvent_t slot_done_[2] = {nullptr, nullptr};
    cudaStream_t copy_stream_ = nullptr;
    std::string nvme_dir_;
    std::filesystem::path spill_path_;
    std::ofstream spill_out_;
    std::ifstream spill_in_;
    uint64_t spill_size_ = 0;
    void* read_buf_[2] = {nullptr, nullptr};
    cudaEvent_t dma_done_[2] = {nullptr, nullptr};
    bool dma_used_[2] = {false, false};
    std::vector<void*> host_pinned_;
    std::vector<void*> host_pageable_;
    float* x_ = nullptr;
    float* h_ = nullptr;
    float* q_ = nullptr;
    float* k_ = nullptr;
    float* v_ = nullptr;
    float* z_ = nullptr;
    float* o_ = nullptr;
    float* aout_ = nullptr;
    float* fg_ = nullptr;
    float* fu_ = nullptr;
    float* fd_ = nullptr;
    float* logits_ = nullptr;
};

}  // namespace

std::vector<CudaDevice> cuda_devices() {
    std::vector<CudaDevice> out;
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess) {
        cudaGetLastError();
        return out;
    }
    for (int i = 0; i < count; ++i) {
        cudaDeviceProp prop{};
        if (cudaGetDeviceProperties(&prop, i) != cudaSuccess) {
            cudaGetLastError();
            continue;
        }
        CudaDevice d;
        d.index = i;
        d.name = prop.name;
        d.compute_major = prop.major;
        d.compute_minor = prop.minor;
        out.push_back(std::move(d));
    }
    return out;
}

std::string placement_table_for(const Config& cfg, const WeightSource& weights, int device,
                                const PlacementOptions& placement, std::string& err) {
    try {
        int count = 0;
        cuda_check(cudaGetDeviceCount(&count), "cudaGetDeviceCount");
        if (device < 0 || device >= count) {
            err = "CUDA device " + std::to_string(device) + " is not there (" + std::to_string(count) + " visible)";
            return {};
        }
        const std::vector<MatFootprint> feet = footprints_of(cfg, weights);
        const TierBudget budget = budget_of(placement, device);
        return placement_table(plan_matrix_placement(feet, budget));
    } catch (const std::exception& e) {
        err = e.what();
        return {};
    }
}

std::unique_ptr<Runner> make_cuda_model(const Config& cfg, const WeightSource& weights, int device, std::string& err,
                                        const PlacementOptions* placement) {
    try {
        return std::make_unique<CudaModel>(cfg, weights, device, placement);
    } catch (const std::exception& e) {
        err = e.what();
        return nullptr;
    }
}

}  // namespace strata::muse_glimmer

#endif  // STRATA_HAVE_MUSE_GLIMMER_CUDA
