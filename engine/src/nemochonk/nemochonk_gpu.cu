#include "strata/kernels/greedy_top1.cuh"
// src/nemochonk/nemochonk_gpu.cu - the NemoChonk CUDA forward (opt-in: STRATA_NEMOCHONK_CUDA=1).
//
// The same forward as forward.hpp's CPU reference over the same WeightSource, on one CUDA device:
//   * every matrix product is the engine's native quantized GEMV where the tensor's GGUF type has one
//     (iq_mmvq: IQ1_S / IQ1_M / IQ2_* / IQ3_* / IQ4_* / Q2_K..Q5_K / Q8_0 / Q4_0 / Q2_0 / NVFP4 ...),
//     and an f32 GEMV here otherwise (F32, F16 / BF16 widened on the host, the synthetic fixture);
//   * the wide residual, the RMS / Layer norms, the causal conv, the GDP delta rule, the sparse-MQA
//     attention and the latent-MoE combine are the kernels below;
//   * the tensors are streamed into a bounded device cache (STRATA_NEMOCHONK_CUDA_VRAM_MB, by default
//     60% of the device's free memory): a matrix is uploaded when a layer first reads it and evicted
//     least-recently-used, so a 95B file runs on a 16 GB card.  The K/V, indexer and SSM state is the
//     only thing held for the whole run.
//
// Opt-in: STRATA_NEMOCHONK_CUDA=1 (cuda_requested()).  STRATA_NEMOCHONK_CUDA_DEVICE=<n> picks the card
// (default 0).  The CPU reference (forward.hpp) stays the default and the fallback.
#include "strata/nemochonk/cuda.hpp"

#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/native_mmvq.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace strata::nemochonk {
namespace {

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess)
        throw std::runtime_error(std::string("NemoChonk CUDA: ") + what + ": " + cudaGetErrorString(e));
}

bool env_flag(const char* name) {
    const char* v = std::getenv(name);
    if (v == nullptr || *v == '\0') return false;
    std::string s(v);
    for (char& c : s) c = (char) std::tolower((unsigned char) c);
    return s == "1" || s == "on" || s == "true" || s == "yes";
}

int env_int(const char* name, int fallback) {
    const char* v = std::getenv(name);
    return v != nullptr && *v != '\0' ? std::atoi(v) : fallback;
}

constexpr int kThreads = 256;
constexpr int kMaxBlock = 1024;

__device__ __forceinline__ float silu_f(float x) { return x / (1.0f + expf(-x)); }
__device__ __forceinline__ float sigmoid_f(float x) { return 1.0f / (1.0f + expf(-x)); }
__device__ __forceinline__ float softplus_f(float x) { return x > 20.0f ? x : log1pf(expf(x)); }

// One block-wide sum / max; `sh` holds at least blockDim.x floats.  Any block size: at each level an
// odd element count pairs its last element into slot 0 first.
template <bool Max>
__device__ __forceinline__ float block_reduce(float v, float* sh) {
    sh[threadIdx.x] = v;
    __syncthreads();
    for (int n = blockDim.x; n > 1;) {
        if (n & 1) {
            if (threadIdx.x == 0)
                sh[0] = Max ? fmaxf(sh[0], sh[n - 1]) : sh[0] + sh[n - 1];
        }
        const int half = n / 2;
        if ((int) threadIdx.x < half)
            sh[threadIdx.x] = Max ? fmaxf(sh[threadIdx.x], sh[threadIdx.x + half])
                                 : sh[threadIdx.x] + sh[threadIdx.x + half];
        __syncthreads();
        n = half;
    }
    const float r = sh[0];
    __syncthreads();
    return r;
}
__device__ __forceinline__ float block_sum(float v, float* sh) { return block_reduce<false>(v, sh); }
__device__ __forceinline__ float block_max(float v, float* sh) { return block_reduce<true>(v, sh); }

// ---- elementwise and small algebra ---------------------------------------------------------------

__global__ void k_bcast_row(const float* row, float* dst, int n, int hc) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    for (int s = 0; s < hc; ++s) dst[(size_t) s * n + i] = row[i];
}

__global__ void k_hc_read(const float* X, const float* w, float* out, int n, int hc) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float acc = 0.0f;
    for (int s = 0; s < hc; ++s) acc += w[s] * X[(size_t) s * n + i];
    out[i] = acc;
}

__global__ void k_hc_mix(const float* X, const float* mix, const float* w, const float* upd, float* out, int n, int hc) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    for (int s = 0; s < hc; ++s) {
        float acc = 0.0f;
        for (int t = 0; t < hc; ++t) acc += mix[s * hc + t] * X[(size_t) t * n + i];
        out[(size_t) s * n + i] = acc + w[s] * upd[i];
    }
}

__global__ void k_rms_norm(float* x, const float* w, int n, float eps) {
    __shared__ float sh[kMaxBlock];
    float s = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) s += x[i] * x[i];
    s = block_sum(s, sh);
    const float r = rsqrtf(s / (float) n + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) x[i] = x[i] * r * (w ? w[i] : 1.0f);
}

__global__ void k_layer_norm(const float* x, const float* w, const float* b, float* out, int n, float eps) {
    __shared__ float sh[kMaxBlock];
    float s = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) s += x[i];
    s = block_sum(s, sh);
    const float mean = s / (float) n;
    float v = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const float d = x[i] - mean;
        v += d * d;
    }
    v = block_sum(v, sh);
    const float r = rsqrtf(v / (float) n + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) out[i] = (x[i] - mean) * r * w[i] + b[i];
}

__global__ void k_sqrrelu(float* x, int n, float clamp) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float t = clamp * tanhf(fmaxf(x[i], 0.0f) / clamp);
    x[i] = t * t;
}

__global__ void k_silu_mul(float* o, const float* z, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) o[i] *= silu_f(z[i]);
}

__global__ void k_add(float* y, const float* a, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] += a[i];
}

__global__ void k_moe_acc(float* acc, const float* d, float scale, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) acc[i] += scale * d[i];
}

// y[r] = W row r . x, one warp a row, f32 accumulation.
__global__ void k_f32_gemv(const float* __restrict__ W, const float* __restrict__ x, float* __restrict__ y, int n_in,
                           int n_out) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int r = blockIdx.x * (blockDim.x >> 5) + warp;
    if (r >= n_out) return;
    const float* row = W + (size_t) r * n_in;
    float acc = 0.0f;
    for (int i = lane; i < n_in; i += 32) acc += row[i] * x[i];
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);
    if (lane == 0) y[r] = acc;
}

// ---- NemoChonk's own steps ----------------------------------------------------------------------

// The causal conv over [q | k | v] with its (K-1)-tap state, then SiLU; one thread a channel, the state
// shifts by one (forward.hpp's gdp()).
__global__ void k_conv_silu(const float* qkv, float* state, const float* w, float* out, int C, int K) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    float acc = 0.0f;
    for (int j = 0; j < K - 1; ++j) acc += state[(size_t) j * C + c] * w[(size_t) c * K + j];
    acc += qkv[c] * w[(size_t) c * K + K - 1];
    for (int j = 0; j + 2 < K; ++j) state[(size_t) j * C + c] = state[(size_t) (j + 1) * C + c];
    if (K > 1) state[(size_t) (K - 2) * C + c] = qkv[c];
    out[c] = silu_f(acc);
}

// One GDP group a block: row i of the state S (sd x sd) is thread i's, decayed once, then the R
// Householder steps (each: l2-normalized k, delta = (v - S k) beta, S += delta k^T) and the final
// read o = S q / sqrt(sd) (forward.hpp's gdp()).
__global__ void k_gdp_step(const float* mixed, const float* alpha, const float* beta, const float* A, const float* dt,
                           float* S, float* o, int qw, int kw, int sd, int sv, int R, int gr, float decay_min,
                           int clamp_decay) {
    __shared__ float red[kMaxBlock];
    extern __shared__ float sm[];
    float* kb = sm;
    float* qv = sm + sd;
    const int h = blockIdx.x, i = threadIdx.x;
    float* Si = S + ((size_t) h * sd + i) * sd;
    float gv = softplus_f(alpha[h] + dt[h]) * A[h];
    if (clamp_decay) gv = fminf(fmaxf(gv, decay_min), 0.0f);
    const float decay = expf(gv);
    for (int c = 0; c < sd; ++c) Si[c] *= decay;
    for (int j = 0; j < R; ++j) {
        kb[i] = mixed[qw + (size_t) j * gr * sd + (size_t) h * sd + i];
        const float nrm = block_sum(kb[i] * kb[i], red);
        kb[i] *= rsqrtf(nrm + 1e-6f);
        __syncthreads();
        const float b = sigmoid_f(beta[(size_t) j * gr + h]);
        float kv = 0.0f;
        for (int c = 0; c < sd; ++c) kv += Si[c] * kb[c];
        const float v = i < sv ? mixed[(size_t) qw + kw + (size_t) j * gr * sv + (size_t) h * sv + i] : 0.0f;
        const float delta = (v - kv) * b;
        for (int c = 0; c < sd; ++c) Si[c] += delta * kb[c];
    }
    qv[i] = mixed[(size_t) h * sd + i];
    const float nrm = block_sum(qv[i] * qv[i], red);
    qv[i] *= rsqrtf(nrm + 1e-6f);
    __syncthreads();
    if (i < sv) {
        float acc = 0.0f;
        for (int c = 0; c < sd; ++c) acc += Si[c] * qv[c];
        o[(size_t) h * sv + i] = acc / sqrtf((float) sd);
    }
}

// The Mamba-2 output gate and the per-head RMS norm of the GDP output (forward.hpp's gdp()).
__global__ void k_gdp_gate_norm(float* o, const float* z, const float* sn, int sv, float eps) {
    __shared__ float sh[kMaxBlock];
    const int h = blockIdx.x, i = threadIdx.x;
    const float v = o[(size_t) h * sv + i] * silu_f(z[(size_t) h * sv + i]);
    const float s = block_sum(v * v, sh);
    o[(size_t) h * sv + i] = v * rsqrtf(s / (float) sv + eps) * sn[(size_t) h * sv + i];
}

// Sparse MQA: one block a query head; scores over the allowed positions, softmax, then sum p V.
__global__ void k_attn_scores(const float* q, const float* kv, const int32_t* allowed, int n_allowed, float* scores,
                              int D, int kvw, int H, int KVH) {
    const int h = blockIdx.x;
    const int kvh = h / (H / KVH);
    const float* qh = q + (size_t) h * D;
    for (int p = threadIdx.x; p < n_allowed; p += blockDim.x) {
        const int pos = allowed ? allowed[p] : p;
        const float* kk = kv + (size_t) pos * 2 * kvw + (size_t) kvh * D;
        float s = 0.0f;
        for (int d = 0; d < D; ++d) s += qh[d] * kk[d];
        scores[(size_t) h * n_allowed + p] = s * rsqrtf((float) D);
    }
}

__global__ void k_attn_softmax(float* scores, int n_allowed) {
    __shared__ float sh[kMaxBlock];
    float* sc = scores + (size_t) blockIdx.x * n_allowed;
    float mx = -INFINITY;
    for (int i = threadIdx.x; i < n_allowed; i += blockDim.x) mx = fmaxf(mx, sc[i]);
    mx = block_max(mx, sh);
    float sum = 0.0f;
    for (int i = threadIdx.x; i < n_allowed; i += blockDim.x) {
        sc[i] = expf(sc[i] - mx);
        sum += sc[i];
    }
    sum = block_sum(sum, sh);
    for (int i = threadIdx.x; i < n_allowed; i += blockDim.x) sc[i] /= sum;
}

__global__ void k_attn_values(const float* probs, const float* kv, const int32_t* allowed, int n_allowed, float* out,
                              int D, int kvw, int H, int KVH) {
    const int h = blockIdx.x;
    const int kvh = h / (H / KVH);
    const float* pr = probs + (size_t) h * n_allowed;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float acc = 0.0f;
        for (int p = 0; p < n_allowed; ++p) {
            const int pos = allowed ? allowed[p] : p;
            acc += pr[p] * kv[(size_t) pos * 2 * kvw + kvw + (size_t) kvh * D + d];
        }
        out[(size_t) h * D + d] = acc;
    }
}

// The sparse indexer's per-position scores: sum_h w[h] relu(q_h . k_p), one warp a position.
__global__ void k_indexer_scores(const float* qb, const float* wp, const float* idxk, float* scores, int n_pos, int IH,
                                 int ID, float wscale) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int p = blockIdx.x * (blockDim.x >> 5) + warp;
    if (p >= n_pos) return;
    const float* kp = idxk + (size_t) p * ID;
    float s = 0.0f;
    for (int h = 0; h < IH; ++h) {
        float dot = 0.0f;
        for (int i = lane; i < ID; i += 32) dot += qb[(size_t) h * ID + i] * kp[i];
        for (int off = 16; off > 0; off >>= 1) dot += __shfl_down_sync(0xffffffffu, dot, off);
        if (lane == 0) s += wp[h] * fmaxf(dot, 0.0f);
    }
    if (lane == 0) scores[p] = s * wscale;
}
// ---- the model ----------------------------------------------------------------------------------

struct DeviceFree {
    void operator()(void* p) const noexcept {
        if (p != nullptr) cudaFree(p);
    }
};

// A staged host block: pinned (cudaHostAlloc) when it was, pageable otherwise.
struct HostFree {
    bool pinned = false;
    void operator()(uint8_t* p) const noexcept {
        if (p == nullptr) return;
        if (pinned) cudaFreeHost(p);
        else std::free(p);
    }
};

// A 64-bit seek: long is 32 bits on Windows and a spill file outgrows 2 GiB.
inline int spill_seek(std::FILE* f, int64_t off) {
#ifdef _WIN32
    return _fseeki64(f, off, SEEK_SET);
#else
    return fseeko(f, (off_t) off, SEEK_SET);
#endif
}

class GpuModel final : public Runner {
public:
    GpuModel(const Config& cfg, const WeightSource& weights, int64_t context, const PlacementPlan* plan);
    ~GpuModel() override;

    const Config& config() const override { return cfg_; }
    void reset() override;
    bool step(int64_t token, std::vector<float>& logits, std::string& err) override {
        return forward(token, logits, err, false, nullptr);
    }
    bool prefill_step(int64_t token, std::vector<float>& logits, std::string& err) override {
        return forward(token, logits, err, true, nullptr);
    }
    bool step_top1(int64_t token, std::vector<float>& logits, int64_t& id, std::string& err) override {
        return forward(token, logits, err, false, &id);
    }
    bool forward(int64_t token, std::vector<float>& logits, std::string& err, bool skip_head, int64_t* id);
    int64_t position() const override { return pos_; }

private:
    struct Key {
        std::string name;
        int64_t row0 = 0, nrows = 0;
        bool operator<(const Key& o) const {
            if (name != o.name) return name < o.name;
            if (row0 != o.row0) return row0 < o.row0;
            return nrows < o.nrows;
        }
    };
    struct Entry {
        std::unique_ptr<uint8_t, DeviceFree> d;
        size_t bytes = 0;
        int type = -1;   // the iq_mmvq ggml type of the rows, or -1 for f32
        uint64_t used = 0;
        uint64_t hits = 0;   // the adaptive cache policy's counter (the A/B hook)
    };

    // tensor access
    std::string tn(int64_t layer, const char* suffix) const;
    Mat need_mat(const std::string& name, int64_t rows, int64_t cols) const;
    Mat layer_mat(int64_t layer, const char* suffix, int64_t rows, int64_t cols) const;
    const float* vec(const std::string& name, int64_t n);
    const uint8_t* mat_rows(const std::string& name, const Mat& m, int64_t row0, int64_t nrows, int& type,
                            bool as_f32 = false);
    void evict_one();
    void gemv(const std::string& name, const Mat& m, int64_t row0, int64_t nrows, const float* x, float* y);

    // the forward
    void embed(int64_t token);
    void read_streams(int64_t layer, const char* wname, const char* norm, float* out);
    void write_streams(int64_t layer, const char* mixname, const char* wname, const float* update);
    void attention(int64_t l, float* x);
    void gdp(int64_t l, float* x);
    void dense_ffn(int64_t l, const float* x, float* y);
    void moe_ffn(int64_t l, const float* x, const float* routed_in, float* y);

    // placement: the host staging arena, the NVMe spill, and the CPU lane
    void stage_entry(const Key& key, Entry& e);
    void spill_one_staged();
    void cpu_gemv(const Mat& m, int64_t row0, int64_t nrows, const float* x, float* y);
    bool expert_slice(const std::string& name, int64_t row0, int64_t& layer, int64_t& expert) const;

    void* alloc_bytes(size_t n);
    float* alloc_f32(size_t n);
    int32_t* alloc_i32(size_t n);

    Config cfg_;
    const WeightSource& w_;
    int64_t hc_ = 0, gr_ = 0, sd_ = 0, sv_ = 0, ch_ = 0, n_embd_ = 0, pos_ = 0, ctx_ = 0;
    cudaStream_t stream_ = nullptr;
    std::vector<std::unique_ptr<void, DeviceFree>> owned_;
    std::map<Key, Entry> cache_;
    // The second level (opt-in through a plan): evicted device entries stage in host memory
    // (pinned while its share lasts), spill to an NVMe file with an in-memory index, then drop.
    struct Staged {
        std::unique_ptr<uint8_t, HostFree> host;
        size_t bytes = 0;
        int type = -1;
        uint64_t used = 0;
        int32_t nvme = -1;   // >= 0: the bytes are in spill_[nvme] at nvme_off
        int64_t nvme_off = 0;
    };
    struct Spill {
        std::FILE* f = nullptr;
        int64_t used = 0, cap = 0;
        std::string path;
    };
    std::map<Key, Staged> staged_;
    std::map<std::pair<int64_t, int64_t>, ExpertTier> expert_tier_;
    std::vector<Spill> spill_;
    size_t staged_used_ = 0, staged_pinned_used_ = 0, staged_budget_ = 0, staged_pinned_budget_ = 0;
    bool plan_active_ = false;
    bool adaptive_cache_ = false, prefetch_ = false, in_prefetch_ = false;
    std::map<std::string, float*> vecs_;
    size_t cache_used_ = 0, cache_budget_ = 0;
    uint64_t tick_ = 0;

    float* d_streams_ = nullptr;
    float* d_cur_ = nullptr;
    float* d_shortcut_ = nullptr;
    float* d_y_ = nullptr;
    int greedy_blocks_ = 1;
    float* d_x_ = nullptr;
    float* d_hc_mixed_ = nullptr;
    float* d_qkv_ = nullptr;
    float* d_mixed_ = nullptr;
    float* d_z_ = nullptr;
    float* d_alpha_ = nullptr;
    float* d_beta_ = nullptr;
    float* d_o_ = nullptr;
    float* d_q_ = nullptr;
    float* d_att_ = nullptr;
    float* d_att_scores_ = nullptr;
    float* d_ik_ = nullptr;
    float* d_qn_ = nullptr;
    float* d_qb_ = nullptr;
    float* d_wp_ = nullptr;
    float* d_idx_scores_ = nullptr;
    int32_t* d_allowed_ = nullptr;
    float* d_u_ = nullptr;
    float* d_lat_ = nullptr;
    float* d_d_ = nullptr;
    float* d_acc_ = nullptr;
    float* d_su_ = nullptr;
    float* d_sd_ = nullptr;
    float* d_router_ = nullptr;
    float* d_logits_ = nullptr;
    float* d_emb_ = nullptr;
    void* d_q8_ = nullptr;
    std::vector<float*> kv_, idxk_, ssm_, conv_;
    std::vector<float> h_scores_, h_router_;
    std::vector<int32_t> h_allowed_;
};

GpuModel::GpuModel(const Config& cfg, const WeightSource& weights, int64_t context, const PlacementPlan* plan)
    : cfg_(cfg), w_(weights) {
    const core::ModelGeometry& g = cfg_.g;
    if (g.family != ModelFamily::NemoChonk)
        throw std::runtime_error("NemoChonk CUDA: the geometry is not the NemoChonk family");
    if (g.n_layers <= 0 || g.n_layers > 64) throw std::runtime_error("NemoChonk CUDA: the layer count is not 1..64");
    hc_ = g.hc;
    if (hc_ <= 0) throw std::runtime_error("NemoChonk CUDA: hyper_connection.count must be positive");
    if (g.ssm_v_heads != g.ssm_k_heads)
        throw std::runtime_error("NemoChonk CUDA: ssm.time_step_rank != ssm.group_count, a GDP variant this "
                                 "forward does not implement");
    gr_ = g.ssm_k_heads;
    sd_ = g.ssm_state_size;
    sv_ = g.ssm_value_dim / gr_;
    if (gr_ <= 0 || sd_ <= 0 || sv_ <= 0 || g.ssm_value_dim % gr_ != 0)
        throw std::runtime_error("NemoChonk CUDA: GDP group / state / value dimensions are inconsistent");
    if (sd_ > kMaxBlock || sv_ > kMaxBlock)
        throw std::runtime_error("NemoChonk CUDA: a GDP dimension exceeds one block (" + std::to_string(kMaxBlock) + ")");
    if (cfg_.householder < 1) throw std::runtime_error("NemoChonk CUDA: the Householder count must be positive");
    ch_ = gr_ * sd_ + cfg_.householder * (gr_ * sd_ + gr_ * sv_);
    if (g.ssm_d_conv < 1) throw std::runtime_error("NemoChonk CUDA: ssm.conv_kernel must be positive");
    if (g.n_expert <= 0 || cfg_.top_k <= 0 || cfg_.top_k > g.n_expert)
        throw std::runtime_error("NemoChonk CUDA: expert_count / expert_used_count are out of range");
    if (g.n_ff_latent <= 0 || g.n_ff <= 0 || g.n_ff_shexp <= 0)
        throw std::runtime_error("NemoChonk CUDA: the MoE widths are not positive");
    if (g.n_head <= 0 || g.n_head_kv <= 0 || g.head_dim <= 0 || g.n_head % g.n_head_kv != 0)
        throw std::runtime_error("NemoChonk CUDA: the attention head counts are inconsistent");
    if (g.n_embd <= 0 || g.n_vocab <= 0 || g.idx_q_heads < 0 || g.idx_key_dim < 0)
        throw std::runtime_error("NemoChonk CUDA: the geometry is not usable");

    int count = 0;
    ck(cudaGetDeviceCount(&count), "device count");
    if (count <= 0) throw std::runtime_error("NemoChonk CUDA: no CUDA device is visible");
    const int dev = env_int("STRATA_NEMOCHONK_CUDA_DEVICE", 0);
    if (dev < 0 || dev >= count)
        throw std::runtime_error("NemoChonk CUDA: STRATA_NEMOCHONK_CUDA_DEVICE=" + std::to_string(dev) +
                                 " is not a visible device (0.." + std::to_string(count - 1) + ")");
    std::fprintf(stderr, "strata-nemochonk: %d CUDA device%s:\n", count, count == 1 ? "" : "s");
    for (int i = 0; i < count; ++i) {
        cudaDeviceProp pr{};
        ck(cudaGetDeviceProperties(&pr, i), "device properties");
        std::fprintf(stderr, "  [%d] %s (sm_%d%d, %d MiB)\n", i, pr.name, pr.major, pr.minor,
                     (int) (pr.totalGlobalMem >> 20));
    }
    ck(cudaSetDevice(dev), "device select");
    cudaDeviceProp prop{};
    ck(cudaGetDeviceProperties(&prop, dev), "device properties");
    std::fprintf(stderr, "strata-nemochonk: using CUDA device %d: %s (sm_%d%d)\n", dev, prop.name, prop.major,
                 prop.minor);
    ck(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking), "stream");

    n_embd_ = g.n_embd;
    greedy_blocks_ = strata_greedy_blocks(prop.major * 10 + prop.minor, (int) g.n_vocab, (int) n_embd_);
    ctx_ = std::max<int64_t>(context, 1);
    const int64_t R = cfg_.householder;
    const int64_t kvw = g.n_head_kv * g.head_dim;
    const int64_t HD = g.n_head * g.head_dim;

    d_streams_ = alloc_f32((size_t) (hc_ * n_embd_));
    d_cur_ = alloc_f32((size_t) n_embd_);
    d_shortcut_ = alloc_f32((size_t) n_embd_);
    d_y_ = alloc_f32((size_t) n_embd_);
    d_x_ = alloc_f32((size_t) n_embd_);
    d_hc_mixed_ = alloc_f32((size_t) (hc_ * n_embd_));
    d_qkv_ = alloc_f32((size_t) ch_);
    d_mixed_ = alloc_f32((size_t) ch_);
    d_z_ = alloc_f32((size_t) (gr_ * sv_));
    d_alpha_ = alloc_f32((size_t) gr_);
    d_beta_ = alloc_f32((size_t) (gr_ * R));
    d_o_ = alloc_f32((size_t) (gr_ * sv_));
    d_q_ = alloc_f32((size_t) HD);
    d_att_ = alloc_f32((size_t) HD);
    d_att_scores_ = alloc_f32((size_t) (g.n_head * ctx_));
    d_ik_ = alloc_f32((size_t) std::max<int64_t>(g.idx_key_dim, 1));
    d_qn_ = alloc_f32((size_t) n_embd_);
    d_qb_ = alloc_f32((size_t) std::max<int64_t>(g.idx_q_heads * g.idx_key_dim, 1));
    d_wp_ = alloc_f32((size_t) std::max<int64_t>(g.idx_q_heads, 1));
    d_idx_scores_ = alloc_f32((size_t) ctx_);
    d_allowed_ = alloc_i32((size_t) ctx_);
    const int64_t max_u = std::max(std::max(g.n_ff, g.n_ff_shexp), g.n_ff_dense);
    d_u_ = alloc_f32((size_t) std::max<int64_t>(max_u, 1));
    d_lat_ = alloc_f32((size_t) g.n_ff_latent);
    d_d_ = alloc_f32((size_t) g.n_ff_latent);
    d_acc_ = alloc_f32((size_t) g.n_ff_latent);
    d_su_ = alloc_f32((size_t) g.n_ff_shexp);
    d_sd_ = alloc_f32((size_t) n_embd_);
    d_router_ = alloc_f32((size_t) g.n_expert);
    d_logits_ = alloc_f32((size_t) g.n_vocab);
    d_emb_ = alloc_f32((size_t) n_embd_);
    const int64_t max_in = std::max({n_embd_, g.n_ff, g.n_ff_shexp, g.n_ff_dense, HD, g.ssm_value_dim,
                                     g.n_ff_latent});
    // the Q8_1 activation scratch: the width rounded up to the 32-value block (a tiny test
    // fixture's widest tensor need not be a multiple of it)
    d_q8_ = alloc_bytes(strata::kernels::native_q8_1_bytes((int) ((max_in + 31) / 32 * 32), 1));
    h_scores_.assign((size_t) ctx_, 0.0f);
    h_router_.assign((size_t) g.n_expert, 0.0f);
    for (int64_t l = 0; l < g.n_layers; ++l) {
        if (core::is_qsa_layer(g, l)) {
            kv_.push_back(alloc_f32((size_t) (2 * ctx_ * kvw)));
            idxk_.push_back(g.idx_key_dim > 0 ? alloc_f32((size_t) (ctx_ * g.idx_key_dim)) : nullptr);
            ssm_.push_back(nullptr);
            conv_.push_back(nullptr);
        } else {
            kv_.push_back(nullptr);
            idxk_.push_back(nullptr);
            ssm_.push_back(alloc_f32((size_t) (gr_ * sd_ * sd_)));
            conv_.push_back(alloc_f32((size_t) ((g.ssm_d_conv - 1) * ch_)));
        }
    }

    ck(cudaStreamSynchronize(stream_), "startup");
    size_t free_b = 0, total_b = 0;
    ck(cudaMemGetInfo(&free_b, &total_b), "memory query");
    cache_budget_ = (size_t) ((double) free_b * 0.6);
    if (const char* v = std::getenv("STRATA_NEMOCHONK_CUDA_VRAM_MB")) {
        if (*v) cache_budget_ = (size_t) std::strtoull(v, nullptr, 10) << 20;
    }
    cache_budget_ = std::max<size_t>(cache_budget_, (size_t) 256 << 20);
    if (plan != nullptr) {
        // The plan's tiers become this run's budgets: the VRAM share caps the weight cache (never
        // past what is free now), the RAM shares size the staging arena, the paths the spill files.
        plan_active_ = true;
        adaptive_cache_ = plan->adaptive_cache;
        prefetch_ = plan->cross_layer_prefetch;
        for (const PlacedExpert& e : plan->experts) expert_tier_[{e.layer, e.expert}] = e.tier;
        if (plan->tier_bytes[(int) ExpertTier::kVram] > 0)
            cache_budget_ = std::min<size_t>((size_t) plan->tier_bytes[(int) ExpertTier::kVram], free_b);
        // the staging arena is a cache for every evicted tensor, so it takes the planned capacities
        staged_pinned_budget_ = (size_t) plan->pinned_capacity;
        staged_budget_ = staged_pinned_budget_ + (size_t) plan->ram_capacity;
        for (size_t n = 0; n < plan->nvme_bytes.size(); ++n) {
            std::string dir = n < plan->nvme_dirs.size() ? plan->nvme_dirs[n] : std::string();
            if (!dir.empty() && dir.back() != '/' && dir.back() != '\\') dir += '/';
            spill_.push_back({nullptr, 0, plan->nvme_bytes[n],
                              dir + "strata-nemochonk-spill-" + std::to_string(n) + ".bin"});
        }
        std::fprintf(stderr,
                     "strata-nemochonk: placement: %zu MiB VRAM cache, %zu MiB host staging (%zu MiB pinned), "
                     "%zu spill path(s)\n",
                     cache_budget_ >> 20, staged_budget_ >> 20, staged_pinned_budget_ >> 20, spill_.size());
    }
    std::fprintf(stderr,
                 "strata-nemochonk: CUDA weight cache %zu MiB (%zu MiB free, %zu MiB total on the device)\n",
                 cache_budget_ >> 20, free_b >> 20, total_b >> 20);
}

GpuModel::~GpuModel() {
    for (Spill& sp : spill_)
        if (sp.f != nullptr) std::fclose(sp.f);
    if (stream_ != nullptr) cudaStreamDestroy(stream_);
}

void* GpuModel::alloc_bytes(size_t n) {
    void* p = nullptr;
    ck(cudaMalloc(&p, n), "device allocation");
    ck(cudaMemsetAsync(p, 0, n, stream_), "device clear");
    owned_.emplace_back(p);
    return p;
}
float* GpuModel::alloc_f32(size_t n) { return (float*) alloc_bytes(n * sizeof(float)); }
int32_t* GpuModel::alloc_i32(size_t n) { return (int32_t*) alloc_bytes(n * sizeof(int32_t)); }

std::string GpuModel::tn(int64_t layer, const char* suffix) const {
    return "blk." + std::to_string(layer) + "." + suffix;
}

Mat GpuModel::need_mat(const std::string& name, int64_t rows, int64_t cols) const {
    Mat m = w_.mat(name);
    if (!m) throw std::runtime_error("NemoChonk CUDA: the model has no tensor " + name);
    if (m.rows != rows || m.cols != cols)
        throw std::runtime_error("NemoChonk CUDA: " + name + " is [" + std::to_string(m.cols) + ", " +
                                 std::to_string(m.rows) + "], the forward needs [" + std::to_string(cols) + ", " +
                                 std::to_string(rows) + "]");
    return m;
}

Mat GpuModel::layer_mat(int64_t layer, const char* suffix, int64_t rows, int64_t cols) const {
    return need_mat(tn(layer, suffix), rows, cols);
}

const float* GpuModel::vec(const std::string& name, int64_t n) {
    auto it = vecs_.find(name);
    if (it != vecs_.end()) return it->second;
    const float* h = w_.vec(name, n);
    if (h == nullptr) throw std::runtime_error("NemoChonk CUDA: the model has no tensor " + name);
    float* d = alloc_f32((size_t) n);
    ck(cudaMemcpyAsync(d, h, (size_t) n * 4, cudaMemcpyHostToDevice, stream_), "vector upload");
    vecs_.emplace(name, d);
    return d;
}

void GpuModel::evict_one() {
    auto victim = cache_.end();
    for (auto it = cache_.begin(); it != cache_.end(); ++it) {
        if (victim == cache_.end()) {
            victim = it;
            continue;
        }
        // LRU by default; the adaptive policy (the A/B hook) weighs the hit count too.  ESPA/LUMI
        // measured LFU 78% slower than LRU, so adaptive is opt-in and must be measured here.
        const bool older = adaptive_cache_ ? (it->second.hits < victim->second.hits ||
                                              (it->second.hits == victim->second.hits &&
                                               it->second.used < victim->second.used))
                                           : (it->second.used < victim->second.used);
        if (older) victim = it;
    }
    if (victim == cache_.end()) return;
    if (staged_budget_ > 0) stage_entry(victim->first, victim->second);
    cache_used_ -= victim->second.bytes;
    cache_.erase(victim);   // cudaFree synchronizes: every kernel that read it has finished
}

// Moves an evicted device entry into the host staging arena (pinned while its share lasts).
void GpuModel::stage_entry(const Key& key, Entry& e) {
    if (auto ex = staged_.find(key); ex != staged_.end()) {
        ex->second.used = ++tick_;
        return;
    }
    while (staged_used_ + e.bytes > staged_budget_ && !staged_.empty()) spill_one_staged();
    if (staged_used_ + e.bytes > staged_budget_) return;
    bool pinned = staged_pinned_used_ + e.bytes <= staged_pinned_budget_;
    uint8_t* h = nullptr;
    if (pinned && cudaHostAlloc((void**) &h, e.bytes, cudaHostAllocDefault) != cudaSuccess) {
        h = nullptr;
        pinned = false;
    }
    if (h == nullptr) h = (uint8_t*) std::malloc(e.bytes);
    if (h == nullptr) return;
    if (cudaMemcpyAsync(h, e.d.get(), e.bytes, cudaMemcpyDeviceToHost, stream_) != cudaSuccess ||
        cudaStreamSynchronize(stream_) != cudaSuccess) {
        if (pinned) cudaFreeHost(h);
        else std::free(h);
        return;
    }
    staged_used_ += e.bytes;
    if (pinned) staged_pinned_used_ += e.bytes;
    staged_.emplace(key, Staged{std::unique_ptr<uint8_t, HostFree>(h, HostFree{pinned}), e.bytes, e.type,
                                ++tick_, -1, 0});
}

// The LRU staged entry: written to an NVMe spill file (its index kept) if a path has room,
// else dropped.  Host memory is freed either way.
void GpuModel::spill_one_staged() {
    auto victim = staged_.end();
    for (auto it = staged_.begin(); it != staged_.end(); ++it)
        if (victim == staged_.end() || it->second.used < victim->second.used) victim = it;
    if (victim == staged_.end()) return;
    Staged& st = victim->second;
    if (st.host == nullptr) {
        staged_.erase(victim);   // already on disk with no host block: only the index is lost
        return;
    }
    for (size_t n = 0; n < spill_.size(); ++n) {
        Spill& sp = spill_[n];
        if (sp.path.empty() || sp.used + (int64_t) st.bytes > sp.cap) continue;
        if (sp.f == nullptr && (sp.f = std::fopen(sp.path.c_str(), "wb+")) == nullptr) continue;
        spill_seek(sp.f, sp.used);
        if (std::fwrite(st.host.get(), 1, st.bytes, sp.f) != st.bytes) continue;
        std::fflush(sp.f);
        st.nvme = (int32_t) n;
        st.nvme_off = sp.used;
        sp.used += (int64_t) st.bytes;
        staged_used_ -= st.bytes;
        if (st.host.get_deleter().pinned) staged_pinned_used_ -= st.bytes;
        st.host.reset();
        return;
    }
    staged_used_ -= st.bytes;
    if (st.host.get_deleter().pinned) staged_pinned_used_ -= st.bytes;
    staged_.erase(victim);
}

const uint8_t* GpuModel::mat_rows(const std::string& name, const Mat& m, int64_t row0, int64_t nrows, int& type,
                                  bool as_f32) {
    const int rt = m.raw ? (int) m.raw_type : 0;
    const bool raw = m.raw != nullptr;
    const bool quant_ok = !as_f32 && raw && strata::kernels::iq_mmvq_supported(rt) &&
                          strata::kernels::iq_row_bytes(rt, (int) m.cols) != 0;
    const bool f32_raw = raw && rt == 0;
    int ktype = -1;
    size_t row_bytes = 0;
    if (quant_ok) {
        ktype = rt;
        row_bytes = m.raw_row_bytes;
    } else {
        row_bytes = (size_t) m.cols * 4;   // f32 rows: raw F32, or row() widened on the host
    }
    const Key key{name, row0, nrows};
    auto it = cache_.find(key);
    if (it != cache_.end() && it->second.type == ktype) {
        it->second.used = ++tick_;
        ++it->second.hits;
        type = it->second.type;
        return it->second.d.get();
    }
    if (it != cache_.end()) {   // the same rows once asked for in another format
        cache_used_ -= it->second.bytes;
        cache_.erase(it);
    }
    // speculative next-layer read (--prefetch): the measured double-miss hit rate is ~2% and it
    // shares the bandwidth, so it is off by default and never recurses
    if (plan_active_ && prefetch_ && !in_prefetch_) {
        const size_t dot = name.find('.', 4);
        if (name.rfind("blk.", 0) == 0 && dot != std::string::npos) {
            const int64_t l = std::atoll(name.c_str() + 4);
            if (l + 1 < cfg_.g.n_layers) {
                const std::string next = "blk." + std::to_string(l + 1) + name.substr(dot);
                const Mat nm = w_.mat(next);
                if (nm && row0 < nm.rows) {
                    int nt = -1;
                    in_prefetch_ = true;
                    try {
                        mat_rows(next, nm, row0, std::min(nrows, nm.rows - row0), nt);
                    } catch (...) {
                    }
                    in_prefetch_ = false;
                }
            }
        }
    }
    const size_t bytes = row_bytes * (size_t) nrows;
    while (cache_used_ + bytes > cache_budget_ && !cache_.empty()) evict_one();
    // a staged (host or spilled) copy is the second level: upload it, no file read
    auto st = staged_.find(key);
    if (st != staged_.end() && st->second.type == ktype) {
        st->second.used = ++tick_;
        uint8_t* sdev = nullptr;
        ck(cudaMalloc(&sdev, bytes), "weight allocation");
        if (st->second.nvme >= 0) {
            const Spill& sp = spill_[(size_t) st->second.nvme];
            std::vector<uint8_t> tmp(bytes);
            spill_seek(sp.f, st->second.nvme_off);
            if (std::fread(tmp.data(), 1, bytes, sp.f) != bytes)
                throw std::runtime_error("NemoChonk CUDA: a spill read came short");
            ck(cudaMemcpyAsync(sdev, tmp.data(), bytes, cudaMemcpyHostToDevice, stream_), "spill upload");
        } else {
            ck(cudaMemcpyAsync(sdev, st->second.host.get(), bytes, cudaMemcpyHostToDevice, stream_),
               "staged upload");
        }
        cache_used_ += bytes;
        std::unique_ptr<uint8_t, DeviceFree> d(sdev);
        cache_.emplace(key, Entry{std::move(d), bytes, ktype, ++tick_});
        type = ktype;
        return sdev;
    }
    const uint8_t* src = nullptr;
    std::vector<float> staged;
    if (f32_raw || quant_ok) {
        src = m.raw + (size_t) row0 * row_bytes;
    } else {
        staged.resize((size_t) nrows * (size_t) m.cols);
        for (int64_t r = 0; r < nrows; ++r) {
            const float* row = m.row(row0 + r);
            std::memcpy(staged.data() + (size_t) r * (size_t) m.cols, row, (size_t) m.cols * sizeof(float));
        }
        src = (const uint8_t*) staged.data();
    }
    uint8_t* dev = nullptr;
    ck(cudaMalloc(&dev, bytes), "weight allocation");
    ck(cudaMemcpyAsync(dev, src, bytes, cudaMemcpyHostToDevice, stream_), "weight upload");
    cache_used_ += bytes;
    std::unique_ptr<uint8_t, DeviceFree> d(dev);
    cache_.emplace(key, Entry{std::move(d), bytes, ktype, ++tick_});
    type = ktype;
    return dev;
}

void GpuModel::gemv(const std::string& name, const Mat& m, int64_t row0, int64_t nrows, const float* x, float* y) {
    int64_t layer = 0, expert = 0;
    if (plan_active_ && expert_slice(name, row0, layer, expert)) {
        auto it = expert_tier_.find({layer, expert});
        if (it != expert_tier_.end() && it->second == ExpertTier::kCpuLane) {
            cpu_gemv(m, row0, nrows, x, y);
            return;
        }
    }
    int type = -1;
    const uint8_t* W = mat_rows(name, m, row0, nrows, type);
    if (type >= 0) {
        strata::kernels::quantize_q8_1_rows(x, 1, m.cols, d_q8_, stream_);
        strata::kernels::iq_mmvq(type, W, d_q8_, y, (int) m.cols, (int) nrows, 1, stream_);
    } else {
        const int warps = kThreads / 32;
        const int blocks = (int) ((nrows + warps - 1) / warps);
        k_f32_gemv<<<blocks, kThreads, 0, stream_>>>((const float*) W, x, y, (int) m.cols, (int) nrows);
        ck(cudaGetLastError(), "f32 gemv");
    }
}

// The (layer, expert) an expert-matrix slice belongs to: ffn_up_exps rows are FF per expert,
// ffn_down_exps rows L per expert.
bool GpuModel::expert_slice(const std::string& name, int64_t row0, int64_t& layer, int64_t& expert) const {
    if (name.rfind("blk.", 0) != 0) return false;
    const size_t dot = name.find('.', 4);
    if (dot == std::string::npos) return false;
    layer = std::atoll(name.c_str() + 4);
    const std::string suffix = name.substr(dot + 1);
    if (suffix == "ffn_up_exps.weight") {
        expert = row0 / cfg_.g.n_ff;
        return true;
    }
    if (suffix == "ffn_down_exps.weight") {
        expert = row0 / cfg_.g.n_ff_latent;
        return true;
    }
    return false;
}

// The CPU lane: this expert's GEMV runs on the host over the same dequantized rows.
void GpuModel::cpu_gemv(const Mat& m, int64_t row0, int64_t nrows, const float* x, float* y) {
    std::vector<float> hx((size_t) m.cols), hy((size_t) nrows);
    ck(cudaMemcpyAsync(hx.data(), x, (size_t) m.cols * 4, cudaMemcpyDeviceToHost, stream_), "cpu lane read");
    ck(cudaStreamSynchronize(stream_), "cpu lane read");
    for (int64_t r = 0; r < nrows; ++r) {
        const float* row = m.row(row0 + r);
        float acc = 0.0f;
        for (int64_t c = 0; c < m.cols; ++c) acc += row[c] * hx[(size_t) c];
        hy[(size_t) r] = acc;
    }
    ck(cudaMemcpyAsync(y, hy.data(), (size_t) nrows * 4, cudaMemcpyHostToDevice, stream_), "cpu lane write");
    ck(cudaStreamSynchronize(stream_), "cpu lane write");
}
void GpuModel::reset() {
    pos_ = 0;
    const auto& g = cfg_.g;
    const int64_t kvw = g.n_head_kv * g.head_dim;
    ck(cudaMemsetAsync(d_streams_, 0, (size_t) (hc_ * n_embd_) * 4, stream_), "reset streams");
    for (int64_t l = 0; l < g.n_layers; ++l) {
        if (kv_[(size_t) l] != nullptr) {
            ck(cudaMemsetAsync(kv_[(size_t) l], 0, (size_t) (2 * ctx_ * kvw) * 4, stream_), "reset kv");
            if (idxk_[(size_t) l] != nullptr)
                ck(cudaMemsetAsync(idxk_[(size_t) l], 0, (size_t) (ctx_ * g.idx_key_dim) * 4, stream_),
                   "reset indexer keys");
        } else {
            ck(cudaMemsetAsync(ssm_[(size_t) l], 0, (size_t) (gr_ * sd_ * sd_) * 4, stream_), "reset ssm");
            ck(cudaMemsetAsync(conv_[(size_t) l], 0, (size_t) ((g.ssm_d_conv - 1) * ch_) * 4, stream_), "reset conv");
        }
    }
    ck(cudaStreamSynchronize(stream_), "reset");
}

void GpuModel::embed(int64_t token) {
    Mat e = need_mat("token_embd.weight", cfg_.g.n_vocab, n_embd_);
    const float* row = e.row(token);
    ck(cudaMemcpyAsync(d_emb_, row, (size_t) n_embd_ * 4, cudaMemcpyHostToDevice, stream_), "embedding");
    const unsigned blocks = (unsigned) ((n_embd_ + kThreads - 1) / kThreads);
    k_bcast_row<<<blocks, kThreads, 0, stream_>>>(d_emb_, d_streams_, (int) n_embd_, (int) hc_);
    ck(cudaGetLastError(), "embedding broadcast");
}

void GpuModel::read_streams(int64_t layer, const char* wname, const char* norm, float* out) {
    const std::string name = layer < 0 ? std::string(wname) : tn(layer, wname);
    const std::string nname = layer < 0 ? std::string(norm) : tn(layer, norm);
    const float* w = vec(name, hc_);
    const unsigned blocks = (unsigned) ((n_embd_ + kThreads - 1) / kThreads);
    k_hc_read<<<blocks, kThreads, 0, stream_>>>(d_streams_, w, out, (int) n_embd_, (int) hc_);
    ck(cudaGetLastError(), "wide residual read");
    const float* nw = vec(nname, n_embd_);
    k_rms_norm<<<1, kThreads, 0, stream_>>>(out, nw, (int) n_embd_, cfg_.rms_eps);
    ck(cudaGetLastError(), "wide residual norm");
}

void GpuModel::write_streams(int64_t layer, const char* mixname, const char* wname, const float* update) {
    Mat mix = layer_mat(layer, mixname, hc_, hc_);
    int type = -1;
    const uint8_t* dmix = mat_rows(tn(layer, mixname), mix, 0, hc_, type, /*as_f32*/ true);
    const float* w = vec(tn(layer, wname), hc_);
    const unsigned blocks = (unsigned) ((n_embd_ + kThreads - 1) / kThreads);
    k_hc_mix<<<blocks, kThreads, 0, stream_>>>(d_streams_, (const float*) dmix, w, update, d_hc_mixed_,
                                              (int) n_embd_, (int) hc_);
    ck(cudaGetLastError(), "wide residual mix");
    ck(cudaMemcpyAsync(d_streams_, d_hc_mixed_, (size_t) (hc_ * n_embd_) * 4, cudaMemcpyDeviceToDevice, stream_),
       "wide residual write");
}

void GpuModel::attention(int64_t l, float* x) {
    const auto& g = cfg_.g;
    const int64_t H = g.n_head, KVH = g.n_head_kv, D = g.head_dim, kvw = KVH * D;
    float* kvc = kv_[(size_t) l];
    float* kvk = kvc + (size_t) (2 * pos_ * kvw);
    float* kvv = kvk + kvw;
    {
        Mat mq = layer_mat(l, "attn_q.weight", H * D, n_embd_);
        Mat mk = layer_mat(l, "attn_k.weight", kvw, n_embd_);
        Mat mv = layer_mat(l, "attn_v.weight", kvw, n_embd_);
        gemv(tn(l, "attn_q.weight"), mq, 0, H * D, x, d_q_);
        gemv(tn(l, "attn_k.weight"), mk, 0, kvw, x, kvk);
        gemv(tn(l, "attn_v.weight"), mv, 0, kvw, x, kvv);
    }
    const int64_t IH = g.idx_q_heads, ID = g.idx_key_dim;
    const int32_t* allowed = nullptr;
    int64_t n_allowed = pos_ + 1;
    if (IH > 0 && ID > 0) {
        Mat mki = layer_mat(l, "indexer.attn_k.weight", ID, n_embd_);
        gemv(tn(l, "indexer.attn_k.weight"), mki, 0, ID, x, d_ik_);
        const float* knw = vec(tn(l, "indexer.k_norm.weight"), ID);
        const float* knb = vec(tn(l, "indexer.k_norm.bias"), ID);
        float* key = idxk_[(size_t) l] + (size_t) (pos_ * ID);
        k_layer_norm<<<1, kThreads, 0, stream_>>>(d_ik_, knw, knb, key, (int) ID, cfg_.ln_eps);
        ck(cudaGetLastError(), "indexer key norm");
        if (pos_ + 1 > cfg_.indexer_top_k) {
            const float* qnw = vec(tn(l, "indexer.q_norm.weight"), n_embd_);
            const float* qnb = vec(tn(l, "indexer.q_norm.bias"), n_embd_);
            k_layer_norm<<<1, kThreads, 0, stream_>>>(x, qnw, qnb, d_qn_, (int) n_embd_, cfg_.ln_eps);
            ck(cudaGetLastError(), "indexer query norm");
            Mat mqb = layer_mat(l, "indexer.attn_q_b.weight", IH * ID, n_embd_);
            Mat mp = layer_mat(l, "indexer.proj.weight", IH, n_embd_);
            gemv(tn(l, "indexer.attn_q_b.weight"), mqb, 0, IH * ID, d_qn_, d_qb_);
            gemv(tn(l, "indexer.proj.weight"), mp, 0, IH, x, d_wp_);
            const float wscale = 1.0f / std::sqrt((float) (IH * ID));
            const int warps = kThreads / 32;
            const int blocks = (int) ((pos_ + 1 + warps - 1) / warps);
            k_indexer_scores<<<blocks, kThreads, 0, stream_>>>(d_qb_, d_wp_, idxk_[(size_t) l], d_idx_scores_,
                                                              (int) (pos_ + 1), (int) IH, (int) ID, wscale);
            ck(cudaGetLastError(), "indexer scores");
            ck(cudaMemcpyAsync(h_scores_.data(), d_idx_scores_, (size_t) (pos_ + 1) * 4, cudaMemcpyDeviceToHost,
                               stream_),
               "indexer scores copy");
            ck(cudaStreamSynchronize(stream_), "indexer scores");
            std::vector<std::pair<float, int64_t>> score((size_t) (pos_ + 1));
            for (int64_t p = 0; p <= pos_; ++p) score[(size_t) p] = {h_scores_[(size_t) p], p};
            std::stable_sort(score.begin(), score.end(),
                             [](const auto& a, const auto& b) { return a.first > b.first; });
            const int64_t keep = std::min<int64_t>(cfg_.indexer_top_k, pos_ + 1);
            h_allowed_.resize((size_t) keep);
            for (int64_t i = 0; i < keep; ++i) h_allowed_[(size_t) i] = (int32_t) score[(size_t) i].second;
            std::sort(h_allowed_.begin(), h_allowed_.end());
            ck(cudaMemcpyAsync(d_allowed_, h_allowed_.data(), (size_t) keep * 4, cudaMemcpyHostToDevice, stream_),
               "kept positions copy");
            allowed = d_allowed_;
            n_allowed = keep;
        }
    }
    k_attn_scores<<<(unsigned) H, kThreads, 0, stream_>>>(d_q_, kvc, allowed, (int) n_allowed, d_att_scores_,
                                                         (int) D, (int) kvw, (int) H, (int) KVH);
    ck(cudaGetLastError(), "attention scores");
    k_attn_softmax<<<(unsigned) H, kThreads, 0, stream_>>>(d_att_scores_, (int) n_allowed);
    ck(cudaGetLastError(), "attention softmax");
    k_attn_values<<<(unsigned) H, kThreads, 0, stream_>>>(d_att_scores_, kvc, allowed, (int) n_allowed, d_att_,
                                                         (int) D, (int) kvw, (int) H, (int) KVH);
    ck(cudaGetLastError(), "attention values");
    Mat mo = layer_mat(l, "attn_output.weight", n_embd_, H * D);
    gemv(tn(l, "attn_output.weight"), mo, 0, n_embd_, d_att_, x);
}

void GpuModel::gdp(int64_t l, float* x) {
    const auto& g = cfg_.g;
    const int64_t R = cfg_.householder, qw = gr_ * sd_, kw = R * gr_ * sd_, vw = R * gr_ * sv_;
    {
        Mat mq = layer_mat(l, "attn_q.weight", qw, n_embd_);
        Mat mk = layer_mat(l, "attn_k.weight", kw, n_embd_);
        Mat mv = layer_mat(l, "attn_v.weight", vw, n_embd_);
        Mat mg = layer_mat(l, "attn_gate.weight", gr_ * sv_, n_embd_);
        gemv(tn(l, "attn_q.weight"), mq, 0, qw, x, d_qkv_);
        gemv(tn(l, "attn_k.weight"), mk, 0, kw, x, d_qkv_ + qw);
        gemv(tn(l, "attn_v.weight"), mv, 0, vw, x, d_qkv_ + qw + kw);
        gemv(tn(l, "attn_gate.weight"), mg, 0, gr_ * sv_, x, d_z_);
    }
    {
        Mat mc = layer_mat(l, "ssm_conv1d.weight", ch_, g.ssm_d_conv);
        int type = -1;
        const uint8_t* cw = mat_rows(tn(l, "ssm_conv1d.weight"), mc, 0, ch_, type, /*as_f32*/ true);
        const unsigned blocks = (unsigned) ((ch_ + kThreads - 1) / kThreads);
        k_conv_silu<<<blocks, kThreads, 0, stream_>>>(d_qkv_, conv_[(size_t) l], (const float*) cw, d_mixed_,
                                                     (int) ch_, (int) g.ssm_d_conv);
        ck(cudaGetLastError(), "gdp conv");
    }
    {
        Mat ma = layer_mat(l, "ssm_alpha.weight", gr_, n_embd_);
        Mat mb = layer_mat(l, "ssm_beta.weight", gr_ * R, n_embd_);
        gemv(tn(l, "ssm_alpha.weight"), ma, 0, gr_, x, d_alpha_);
        gemv(tn(l, "ssm_beta.weight"), mb, 0, gr_ * R, x, d_beta_);
    }
    const float* A = vec(tn(l, "ssm_a.weight"), gr_);
    const float* dt = vec(tn(l, "ssm_dt.bias"), gr_);
    k_gdp_step<<<(unsigned) gr_, (unsigned) sd_, (size_t) (2 * sd_) * sizeof(float), stream_>>>(
        d_mixed_, d_alpha_, d_beta_, A, dt, ssm_[(size_t) l], d_o_, (int) qw, (int) kw, (int) sd_, (int) sv_, (int) R,
        (int) gr_, cfg_.decay_min, cfg_.decay_min < 0.0f ? 1 : 0);
    ck(cudaGetLastError(), "gdp delta rule");
    const float* sn = vec(tn(l, "ssm_norm.weight"), gr_ * sv_);
    k_gdp_gate_norm<<<(unsigned) gr_, (unsigned) sv_, 0, stream_>>>(d_o_, d_z_, sn, (int) sv_, cfg_.rms_eps);
    ck(cudaGetLastError(), "gdp gate and norm");
    Mat mo = layer_mat(l, "attn_output.weight", n_embd_, gr_ * sv_);
    gemv(tn(l, "attn_output.weight"), mo, 0, n_embd_, d_o_, x);
}
void GpuModel::dense_ffn(int64_t l, const float* x, float* y) {
    const auto& g = cfg_.g;
    Mat mu = layer_mat(l, "ffn_up.weight", g.n_ff_dense, n_embd_);
    Mat md = layer_mat(l, "ffn_down.weight", n_embd_, g.n_ff_dense);
    gemv(tn(l, "ffn_up.weight"), mu, 0, g.n_ff_dense, x, d_u_);
    const unsigned blocks = (unsigned) ((g.n_ff_dense + kThreads - 1) / kThreads);
    k_sqrrelu<<<blocks, kThreads, 0, stream_>>>(d_u_, (int) g.n_ff_dense, cfg_.relu_clamp);
    ck(cudaGetLastError(), "dense ffn activation");
    gemv(tn(l, "ffn_down.weight"), md, 0, n_embd_, d_u_, y);
}

void GpuModel::moe_ffn(int64_t l, const float* x, const float* routed_in, float* y) {
    const auto& g = cfg_.g;
    const int64_t NE = g.n_expert, K = cfg_.top_k, L = g.n_ff_latent, FF = g.n_ff;
    {
        Mat mg = layer_mat(l, "ffn_gate_inp.weight", NE, n_embd_);
        gemv(tn(l, "ffn_gate_inp.weight"), mg, 0, NE, routed_in, d_router_);
    }
    ck(cudaMemcpyAsync(h_router_.data(), d_router_, (size_t) NE * 4, cudaMemcpyDeviceToHost, stream_),
       "router logits copy");
    ck(cudaStreamSynchronize(stream_), "router");
    const float* bias = w_.vec(tn(l, "exp_probs_b.bias"), NE);
    std::vector<float> probs((size_t) NE);
    std::vector<std::pair<float, int64_t>> sel((size_t) NE);
    for (int64_t e = 0; e < NE; ++e) {
        const float p = 1.0f / (1.0f + std::exp(-h_router_[(size_t) e]));
        probs[(size_t) e] = p;
        const float s = cfg_.router_bias_on_logits ? h_router_[(size_t) e] : p;
        sel[(size_t) e] = {s + (bias ? bias[e] : 0.0f), e};
    }
    std::stable_sort(sel.begin(), sel.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
    float wsum = 0.0f;
    for (int64_t i = 0; i < K; ++i) wsum += probs[(size_t) sel[(size_t) i].second];
    if (wsum <= 0.0f) wsum = 1.0f;
    {
        Mat md = layer_mat(l, "ffn_latent_down.weight", L, n_embd_);
        gemv(tn(l, "ffn_latent_down.weight"), md, 0, L, routed_in, d_lat_);
    }
    Mat up = layer_mat(l, "ffn_up_exps.weight", FF * NE, L);
    Mat down = layer_mat(l, "ffn_down_exps.weight", L * NE, FF);
    ck(cudaMemsetAsync(d_acc_, 0, (size_t) L * 4, stream_), "moe clear");
    for (int64_t i = 0; i < K; ++i) {
        const int64_t e = sel[(size_t) i].second;
        const float wgt = cfg_.weights_norm ? probs[(size_t) e] / wsum : probs[(size_t) e];
        const float scale = wgt * cfg_.routed_scale;
        gemv(tn(l, "ffn_up_exps.weight"), up, e * FF, FF, d_lat_, d_u_);
        const unsigned ublocks = (unsigned) ((FF + kThreads - 1) / kThreads);
        k_sqrrelu<<<ublocks, kThreads, 0, stream_>>>(d_u_, (int) FF, cfg_.relu_clamp);
        ck(cudaGetLastError(), "expert activation");
        gemv(tn(l, "ffn_down_exps.weight"), down, e * L, L, d_u_, d_d_);
        const unsigned dblocks = (unsigned) ((L + kThreads - 1) / kThreads);
        k_moe_acc<<<dblocks, kThreads, 0, stream_>>>(d_acc_, d_d_, scale, (int) L);
        ck(cudaGetLastError(), "expert combine");
    }
    const float* rn = vec(tn(l, "ffn_routed_norm.weight"), L);
    k_rms_norm<<<1, kThreads, 0, stream_>>>(d_acc_, rn, (int) L, cfg_.rms_eps);
    ck(cudaGetLastError(), "routed norm");
    {
        Mat mu = layer_mat(l, "ffn_latent_up.weight", n_embd_, L);
        gemv(tn(l, "ffn_latent_up.weight"), mu, 0, n_embd_, d_acc_, y);
    }
    {
        const int64_t FS = g.n_ff_shexp;
        Mat mu = layer_mat(l, "ffn_up_shexp.weight", FS, n_embd_);
        Mat md = layer_mat(l, "ffn_down_shexp.weight", n_embd_, FS);
        gemv(tn(l, "ffn_up_shexp.weight"), mu, 0, FS, x, d_su_);
        const unsigned sblocks = (unsigned) ((FS + kThreads - 1) / kThreads);
        k_sqrrelu<<<sblocks, kThreads, 0, stream_>>>(d_su_, (int) FS, cfg_.relu_clamp);
        ck(cudaGetLastError(), "shared expert activation");
        gemv(tn(l, "ffn_down_shexp.weight"), md, 0, n_embd_, d_su_, d_sd_);
        const unsigned nblocks = (unsigned) ((n_embd_ + kThreads - 1) / kThreads);
        k_add<<<nblocks, kThreads, 0, stream_>>>(y, d_sd_, (int) n_embd_);
        ck(cudaGetLastError(), "shared expert add");
    }
}

bool GpuModel::forward(int64_t token, std::vector<float>& logits, std::string& err, bool skip_head, int64_t* id) {
    try {
        const auto& g = cfg_.g;
        if (token < 0 || token >= g.n_vocab) {
            err = "NemoChonk CUDA: token " + std::to_string(token) + " is outside the vocabulary (0.." +
                  std::to_string(g.n_vocab - 1) + ")";
            return false;
        }
        if (pos_ >= ctx_)
            throw std::runtime_error("NemoChonk CUDA: the context is full (" + std::to_string(ctx_) +
                                     " positions); reset or raise --ctx");
        embed(token);
        for (int64_t l = 0; l < g.n_layers; ++l) {
            read_streams(l, "hc_attn_read.weight", "attn_norm.weight", d_cur_);
            const bool moe = (g.moe_layer_mask >> l) & 1ull;
            if (moe) read_streams(l, "hc_moe_read.weight", "ffn_pre_exp_norm.weight", d_shortcut_);
            if (core::is_qsa_layer(g, l))
                attention(l, d_cur_);
            else
                gdp(l, d_cur_);
            write_streams(l, "hc_attn_mix.weight", "hc_attn_write.weight", d_cur_);
            const bool dense = (g.dense_ffn_layer_mask >> l) & 1ull;
            if (!moe && !dense) continue;
            read_streams(l, "hc_ffn_read.weight", "ffn_norm.weight", d_cur_);
            if (moe)
                moe_ffn(l, d_cur_, d_shortcut_, d_y_);
            else
                dense_ffn(l, d_cur_, d_y_);
            write_streams(l, "hc_ffn_mix.weight", "hc_ffn_write.weight", d_y_);
        }
        if (skip_head) {
            ck(cudaStreamSynchronize(stream_), "prefill");
            ++pos_;
            return true;
        }
        read_streams(-1, "hc_head_read.weight", "output_norm.weight", d_x_);
        Mat out = need_mat("output.weight", g.n_vocab, n_embd_);
        gemv("output.weight", out, 0, g.n_vocab, d_x_, d_logits_);
        if (id) {
            int pick = -1;
            ::strata::greedy::launch_top1(d_logits_, (int) g.n_vocab, reinterpret_cast<int*>(d_x_),
                                          greedy_blocks_, stream_);
            ck(cudaGetLastError(), "greedy selection");
            ck(cudaMemcpyAsync(&pick, d_x_, sizeof(pick), cudaMemcpyDeviceToHost, stream_), "token copy");
            ck(cudaStreamSynchronize(stream_), "step");
            if (pick < 0 || pick >= g.n_vocab) throw std::runtime_error("invalid greedy token");
            *id = pick;
        } else {
            logits.resize((size_t) g.n_vocab);
            ck(cudaMemcpyAsync(logits.data(), d_logits_, (size_t) g.n_vocab * 4, cudaMemcpyDeviceToHost, stream_),
               "logits copy");
            ck(cudaStreamSynchronize(stream_), "step");
        }
        ++pos_;
        return true;
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
}

}  // namespace

bool cuda_requested() { return env_flag("STRATA_NEMOCHONK_CUDA"); }

bool cuda_available() {
    int n = 0;
    return cudaGetDeviceCount(&n) == cudaSuccess && n > 0;
}

std::vector<CudaDeviceMemory> cuda_device_memory() {
    std::vector<CudaDeviceMemory> out;
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess) return out;
    for (int i = 0; i < n; ++i) {
        if (cudaSetDevice(i) != cudaSuccess) continue;
        size_t free_b = 0, total_b = 0;
        if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) continue;
        out.push_back({i, (int64_t) free_b, (int64_t) total_b});
    }
    return out;
}

std::unique_ptr<Runner> make_cuda_model(const Config& cfg, const WeightSource& weights, int64_t context,
                                       std::string& err, const PlacementPlan* plan) {
    try {
        return std::make_unique<GpuModel>(cfg, weights, context, plan);
    } catch (const std::exception& e) {
        err = e.what();
        return nullptr;
    }
}

}  // namespace strata::nemochonk