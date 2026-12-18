// src/q4lite/q4_specmoeoff.cu - Phase 2 PR 2.3: SpecMoEOff++ & MoRE Hybrid Offload Engine.
#include "q4_specmoeoff.hpp"
#include "q4_moe.hpp"
#include "strata/kernels/ngram.hpp"

#include <cuda_fp16.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace strata::q4lite::specmoeoff {

namespace {

#if defined(STRATA_USE_HIP)
__device__ __forceinline__ float spec_ldcg(const float* p) { return *reinterpret_cast<const volatile float*>(p); }
#else
__device__ __forceinline__ float spec_ldcg(const float* p) { return __ldcg(p); }
#endif

__device__ __forceinline__ float spec_warp_sum(float v) {
#pragma unroll
    for (int off = 16; off >= 1; off >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    return v;
}

__device__ __forceinline__ float spec_row_dot_f32(const float* __restrict__ w, const float* __restrict__ x, int D, int lane) {
    float acc = 0.0f;
    for (int i = lane; i < D / 4; i += 32) {
        const float4 a = reinterpret_cast<const float4*>(w)[i];
        const float4 b = reinterpret_cast<const float4*>(x)[i];
        acc += a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
    }
    return spec_warp_sum(acc);
}

// ---- GPU Compact IQ4_NL PLE Dequant (72 B/row for head_dim=128 in q4_lite, 90 B/row for head_dim=160) ----
__constant__ int8_t kSpecPleIq4Nl[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};

__global__ void k_specmoeoff_ple_iq4nl_dequant(const uint8_t* __restrict__ raw, int64_t n_elems, int head_dim, int row_bytes, float* __restrict__ out) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n_elems) return;
    const int64_t r = i / head_dim;
    const int e = static_cast<int>(i - r * head_dim);
    const int b = e >> 5;
    const int j = e & 31;
    const uint8_t* blk = raw + r * row_bytes + b * 18;
    const unsigned short dh = static_cast<unsigned short>(blk[0]) | (static_cast<unsigned short>(blk[1]) << 8);
    const float d = __half2float(__ushort_as_half(dh));
    const uint8_t q = blk[2 + (j & 15)];
    out[i] = d * static_cast<float>(kSpecPleIq4Nl[j < 16 ? (q & 15) : (q >> 4)]);
}

// ---- MoRE (CKA = 0.91) 1-Layer-Ahead Speculative Lookahead Router ----
// Grid: (E / 8, N), block: 256 (8 warps). Computes Layer (il+1)'s router logits against Layer il's x_in,
// then last block selects top-k predicted experts per token (no softmax normalization needed since exp is monotonic).
__global__ void __launch_bounds__(256) k_more_lookahead_router(
    const float* __restrict__ gate_next, const float* __restrict__ x_in,
    int E, int D, int top_k,
    float* __restrict__ logits, int* __restrict__ pred_ridx, unsigned int* __restrict__ ctr) {
    __shared__ int is_last;
    const int tok = blockIdx.y;
    x_in += static_cast<size_t>(tok) * D;
    logits += static_cast<size_t>(tok) * E;
    pred_ridx += static_cast<size_t>(tok) * top_k;
    ctr += tok;

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 8 + warp;
    if (row < E) {
        const float v = spec_row_dot_f32(gate_next + static_cast<size_t>(row) * D, x_in, D, lane);
        if (lane == 0) logits[row] = v;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence();
        is_last = (atomicAdd(ctr, 1u) == gridDim.x - 1u) ? 1 : 0;
    }
    __syncthreads();
    if (!is_last) return;
    __threadfence();
    if (warp != 0) return;

    float v[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int e = i * 32 + lane;
        v[i] = (e < E) ? spec_ldcg(logits + e) : -INFINITY;
    }
    int cidx[16];
    for (int k = 0; k < top_k; ++k) {
        float bv = -INFINITY;
        int bi = 0x7fffffff;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int e = i * 32 + lane;
            if (e < E && v[i] > bv) { bv = v[i]; bi = e; }
        }
        float mv = bv;
        int mi = bi;
#pragma unroll
        for (int off = 16; off >= 1; off >>= 1) {
            const float ov = __shfl_xor_sync(0xFFFFFFFFu, mv, off);
            const int oi = __shfl_xor_sync(0xFFFFFFFFu, mi, off);
            if (ov > mv || (ov == mv && oi < mi)) { mv = ov; mi = oi; }
        }
        cidx[k] = mi;
        if ((mi & 31) == lane) v[mi >> 5] = -INFINITY;
    }
    if (lane == 0) {
        for (int k = 0; k < top_k; ++k) pred_ridx[k] = cidx[k];
        *ctr = 0u;
    }
}

// ---- Mapped-Host Doorbell Kernels (CUDA-Graph-compatible GPU <-> CPU MoE handoff) ----
__global__ void __launch_bounds__(256) k_specmoeoff_doorbell_ring(
    cpu::DoorbellBlock* __restrict__ db,
    const int* __restrict__ d_ridx,
    const float* __restrict__ d_xr,
    int il, int N, int top_k, int D, int I, int use_q8,
    uint32_t* __restrict__ d_seq_ctr) {
    const int tid = threadIdx.x;
    const int P = N * top_k;
    for (int i = tid; i < P; i += blockDim.x) db->ridx[i] = d_ridx[i];
    const int nd = N * D;
    for (int i = tid; i < nd; i += blockDim.x) db->xr[i] = d_xr[i];
    __syncthreads();
    if (tid == 0) {
        db->layer_idx = il;
        db->N = N;
        db->top_k = top_k;
        db->D = D;
        db->I = I;
        db->use_q8 = use_q8;
        __threadfence_system();
        const uint32_t next_seq = (*d_seq_ctr) + 1u;
        *d_seq_ctr = next_seq;
        db->req_seq = next_seq;
        __threadfence_system();
    }
}

__global__ void __launch_bounds__(32) k_specmoeoff_doorbell_wait(
    const cpu::DoorbellBlock* __restrict__ db,
    const uint32_t* __restrict__ d_seq_ctr) {
    if (threadIdx.x != 0) return;
    const uint32_t target = *d_seq_ctr;
    while (db->ack_seq < target && db->stop_flag == 0u) {
#if !defined(STRATA_USE_HIP) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
        __nanosleep(200);
#endif
        __threadfence_system();
    }
    __threadfence_system();
}

__global__ void __launch_bounds__(256) k_specmoeoff_doorbell_scatter(
    const cpu::DoorbellBlock* __restrict__ db,
    int D, float* __restrict__ d_ye) {
    const int p = blockIdx.x;
    if (db->pair_computed[p] == 0u) return;
    const float* src = const_cast<const float*>(db->ye_out) + static_cast<size_t>(p) * D;
    float* dst = d_ye + static_cast<size_t>(p) * D;
    const int d4 = D >> 2;
    for (int i = threadIdx.x; i < d4; i += blockDim.x) {
        reinterpret_cast<float4*>(dst)[i] = reinterpret_cast<const float4*>(src)[i];
    }
}

}  // namespace

void ple_iq4nl_dequant_gpu(const uint8_t* d_raw, int64_t total_rows, int head_dim, int row_bytes, float* d_out, cudaStream_t s) {
    const int64_t n = total_rows * head_dim;
    if (n <= 0 || !d_raw || !d_out) return;
    const unsigned blocks = static_cast<unsigned>((n + 255) / 256);
    k_specmoeoff_ple_iq4nl_dequant<<<blocks, 256, 0, s>>>(d_raw, n, head_dim, row_bytes, d_out);
}

// ================================================================================================
// DynDraftKController: SpecMoEOff rolling-EMA dynamic draft-length solver k*(s) in {2, 3, 4, 6, 8}
// ================================================================================================

constexpr int DynDraftKController::kCandidates[DynDraftKController::kNumCandidates];

DynDraftKController::DynDraftKController(bool is_block_drafter) : is_block_drafter_(is_block_drafter) {
    reset(is_block_drafter ? 6 : 3);
}

void DynDraftKController::reset(int initial_k) {
    alpha_ema_ = 0.70;
    draft_base_ms_ = is_block_drafter_ ? 0.65 : 0.35;
    draft_step_ms_ = is_block_drafter_ ? 0.0 : 0.55;
    verify_base_ms_ = 12.0;
    verify_per_tok_ms_ = 1.8;
    ctx_slope_ms_per_1k_ = 0.04;
    for (int i = 0; i < 9; ++i) { verify_bucket_ms_[i] = 0.0; verify_bucket_n_[i] = 0; }
    current_k_ = initial_k < 2 ? 2 : (initial_k > 8 ? 8 : initial_k);
    dwell_ = 0;
    rounds_ = 0;
}

void DynDraftKController::set_latency_priors(double draft_base_ms, double draft_step_ms,
                                             double verify_base_ms, double verify_per_tok_ms,
                                             double ctx_slope_ms_per_1k) {
    draft_base_ms_ = draft_base_ms > 0.01 ? draft_base_ms : 0.01;
    draft_step_ms_ = draft_step_ms >= 0.0 ? draft_step_ms : 0.0;
    verify_base_ms_ = verify_base_ms > 0.1 ? verify_base_ms : 0.1;
    verify_per_tok_ms_ = verify_per_tok_ms >= 0.0 ? verify_per_tok_ms : 0.0;
    ctx_slope_ms_per_1k_ = ctx_slope_ms_per_1k >= 0.0 ? ctx_slope_ms_per_1k : 0.0;
}

double DynDraftKController::expected_tokens(int k) const {
    const double a = alpha_ema_;
    double sum = 1.0, p = 1.0;
    for (int j = 1; j <= k; ++j) {
        p *= a;
        sum += p;
    }
    return sum;
}

double DynDraftKController::predicted_draft_ms(int k) const {
    if (is_block_drafter_) return draft_base_ms_;
    return draft_base_ms_ + static_cast<double>(k) * draft_step_ms_;
}

double DynDraftKController::predicted_verify_ms(int M, int ctx_len) const {
    const double ctx_k = static_cast<double>(ctx_len > 0 ? ctx_len : 0) / 1024.0;
    const double ctx_term = ctx_slope_ms_per_1k_ * ctx_k * static_cast<double>(M);
    if (M >= 2 && M <= 8 && verify_bucket_n_[M] >= 3) {
        return verify_bucket_ms_[M] + ctx_term;
    }
    return verify_base_ms_ + static_cast<double>(M) * verify_per_tok_ms_ + ctx_term;
}

double DynDraftKController::score_k(int k, int ctx_len) const {
    const double denom = predicted_draft_ms(k) + predicted_verify_ms(k + 1, ctx_len);
    return denom > 1e-6 ? expected_tokens(k) / denom : 0.0;
}

void DynDraftKController::observe(int k_used, int keep, double draft_ms, double verify_ms, int ctx_len) {
    if (k_used < 1) return;
    ++rounds_;
    ++dwell_;
    const int acc = keep > 1 ? (keep - 1) : 0;
    const int trials = keep < k_used ? keep : k_used;
    const double obs_alpha = trials > 0 ? static_cast<double>(acc) / static_cast<double>(trials) : 0.0;
    const double lam_a = (rounds_ < 6) ? 0.35 : 0.15;
    alpha_ema_ = (1.0 - lam_a) * alpha_ema_ + lam_a * obs_alpha;
    if (alpha_ema_ < 0.05) alpha_ema_ = 0.05;
    if (alpha_ema_ > 0.99) alpha_ema_ = 0.99;

    const double lam_t = (rounds_ < 6) ? 0.30 : 0.12;
    if (draft_ms > 0.0) {
        if (is_block_drafter_) {
            draft_base_ms_ = (1.0 - lam_t) * draft_base_ms_ + lam_t * draft_ms;
        } else if (k_used > 0) {
            const double per_step = (draft_ms > draft_base_ms_ ? (draft_ms - draft_base_ms_) : draft_ms * 0.7) / static_cast<double>(k_used);
            draft_step_ms_ = (1.0 - lam_t) * draft_step_ms_ + lam_t * per_step;
        }
    }
    if (verify_ms > 0.0) {
        const int M = k_used + 1;
        const double ctx_k = static_cast<double>(ctx_len > 0 ? ctx_len : 0) / 1024.0;
        const double base_obs = verify_ms - ctx_slope_ms_per_1k_ * ctx_k * static_cast<double>(M);
        const double clean_obs = base_obs > 0.1 ? base_obs : verify_ms;
        if (M >= 2 && M <= 8) {
            if (verify_bucket_n_[M] == 0) verify_bucket_ms_[M] = clean_obs;
            else verify_bucket_ms_[M] = (1.0 - lam_t) * verify_bucket_ms_[M] + lam_t * clean_obs;
            ++verify_bucket_n_[M];
        }
        // Update linear verify model gently to track unobserved candidate widths
        const double pred = verify_base_ms_ + static_cast<double>(M) * verify_per_tok_ms_;
        const double err = clean_obs - pred;
        verify_base_ms_ += 0.05 * err;
        verify_per_tok_ms_ += 0.015 * err * (static_cast<double>(M) / 5.0);
        if (verify_base_ms_ < 0.5) verify_base_ms_ = 0.5;
        if (verify_per_tok_ms_ < 0.05) verify_per_tok_ms_ = 0.05;
    }
}

int DynDraftKController::choose_k(int ctx_len, int max_k) {
    const int eff_max = max_k < 2 ? 2 : (max_k > 8 ? 8 : max_k);
    int best_k = kCandidates[0];
    double best_score = -1.0;
    double cur_score = -1.0;
    for (int i = 0; i < kNumCandidates; ++i) {
        const int k = kCandidates[i];
        if (k > eff_max) continue;
        const double sc = score_k(k, ctx_len);
        if (k == current_k_) cur_score = sc;
        if (sc > best_score) {
            best_score = sc;
            best_k = k;
        }
    }
    if (best_k != current_k_) {
        // Hysteresis: switch immediately if current_k exceeds max_k, or after >= 3 rounds with > 2.5% gain
        if (current_k_ > eff_max || cur_score <= 0.0 || (dwell_ >= 3 && best_score > cur_score * 1.025)) {
            current_k_ = best_k;
            dwell_ = 0;
        }
    }
    return current_k_;
}

// ================================================================================================
// SpecMoEOffEngine Implementation
// ================================================================================================

struct SpecMoEOffEngine::Impl {
    static constexpr int kMaxHybridN = 16;
    static constexpr int kMaxPleN = 64;
    static constexpr int kMaxExp = 256;

    int device = 0;
    int n_layers = 0;
    int n_exp = 0;
    int top_k = 8;
    int D = 2048;
    int I_moe = 512;
    int ple_dim = 2048;

    // CPU MoE pool + host slab metadata
    cpu::SpecMoeCpuPool cpu_pool;
    std::vector<cpu::ExpertSlab> h_all_slabs;
    const cpu::ExpertSlab* h_all_slabs_ptr = nullptr;
    bool cpu_ready = false;

    // Mapped-host doorbell for N=1 CUDA-Graph decode
    cpu::DoorbellBlock* h_doorbell = nullptr;
    cpu::DoorbellBlock* d_doorbell = nullptr;
    uint32_t* d_seq_ctr = nullptr;
    bool db_ready = false;

    // Hybrid verify DMA double-buffered staging
    cudaStream_t dma_stream = nullptr;
    cudaEvent_t ev_ridx_ready = nullptr;
    cudaEvent_t ev_dma_done[2] = {nullptr, nullptr};
    cudaEvent_t ev_stage_free[2] = {nullptr, nullptr};
    bool stage_used[2] = {false, false};
    uint8_t* d_stage_buf[2] = {nullptr, nullptr};
    size_t stage_cap = 0;
    const uint8_t** d_stage_tab[2] = {nullptr, nullptr};   // [n_layers * n_exp] device tables (indexed by layer_base + eid)
    const uint8_t** h_stage_tab[2] = {nullptr, nullptr};   // pinned [n_exp] per slot
    int* h_ridx = nullptr;
    float* h_xr = nullptr;
    float* h_ye = nullptr;
    std::vector<uint8_t> h_cpu_mask;
    std::vector<int> h_missed_pairs;
    bool hybrid_ok = false;

    // MoRE (CKA = 0.91) 1-layer-ahead lookahead state
    float* d_more_logits = nullptr;
    int* d_more_ridx = nullptr;
    int* h_more_ridx = nullptr;
    unsigned int* d_more_ctr = nullptr;
    cudaEvent_t ev_more_x = nullptr;
    cudaEvent_t ev_more_route = nullptr;
    bool more_route_pending = false;
    int more_route_layer = -1;
    int more_route_n = 0;
    // Per ping-pong slot: which layer's MoRE experts are pre-staged, how many bytes used, and per-expert VRAM ptrs
    int more_staged_layer[2] = {-1, -1};
    size_t more_staged_off[2] = {0, 0};
    const uint8_t* more_staged_ptrs[2][kMaxExp] = {};
    bool more_ok = false;

    // Speculative Batch NVMe PLE Prefetch + Compact 72-B IQ4_NL GPU Dequant
    cudaStream_t ple_copy_stream = nullptr;
    cudaEvent_t ev_ple_ready = nullptr;
    uint8_t* h_ple_raw = nullptr;
    uint8_t* d_ple_raw = nullptr;
    size_t ple_raw_cap = 0;
    std::vector<uint32_t> ple_rows;
    std::vector<int32_t> ple_batch_ids;
    int32_t ple_batch_ctx[2] = {0, 0};
    bool ple_batch_inflight = false;
    bool ple_ok = false;

    SpecMoEOffStats stats{};

    void clear_more_slot(int slot) {
        more_staged_layer[slot] = -1;
        more_staged_off[slot] = 0;
        std::memset(more_staged_ptrs[slot], 0, sizeof(more_staged_ptrs[slot]));
    }

    // Drain a completed MoRE lookahead route for `target_il` and pre-stage top cold experts onto dma_stream.
    void try_enqueue_more_stage(const GpuModel& model, int target_il) {
        if (!more_ok || !more_route_pending || more_route_layer != target_il) return;
        if (cudaEventQuery(ev_more_route) != cudaSuccess) return;
        more_route_pending = false;

        const int slot = target_il & 1;
        clear_more_slot(slot);
        if (target_il < 0 || target_il >= n_layers || model.rdna23_host_slabs.empty()) return;

        const int P = more_route_n * top_k;
        int cnt[kMaxExp] = {};
        for (int p = 0; p < P; ++p) {
            const int e = h_more_ridx[p];
            if (e >= 0 && e < n_exp && e < kMaxExp) ++cnt[e];
        }
        const int lb = target_il * n_exp;
        struct Cand { int eid; int hits; };
        Cand cands[kMaxExp];
        int nc = 0;
        for (int e = 0; e < n_exp && e < kMaxExp; ++e) {
            if (cnt[e] == 0) continue;
            if (model.expert_in_vram[static_cast<size_t>(lb + e)]) continue;
            if (!model.rdna23_host_slabs[static_cast<size_t>(lb + e)]) continue;
            cands[nc++] = Cand{e, cnt[e]};
        }
        if (nc == 0) return;

        // Sort highest predicted hit count first so multi-hit cold experts always win staging space
        std::sort(cands, cands + nc, [](const Cand& a, const Cand& b) {
            return a.hits != b.hits ? a.hits > b.hits : a.eid < b.eid;
        });

        const int max_e = more_max_experts();
        if (stage_used[slot]) cudaStreamWaitEvent(dma_stream, ev_stage_free[slot], 0);
        size_t off = 0;
        // Reserve half of staging buffer for actual layer multi-hit misses; use up to half for MoRE lookahead
        const size_t more_budget = stage_cap / 2;
        int staged = 0;
        for (int i = 0; i < nc && staged < max_e; ++i) {
            const int eid = cands[i].eid;
            const size_t k = static_cast<size_t>(lb + eid);
            const size_t bb = static_cast<size_t>(model.experts[k].body_bytes);
            const size_t ab = (bb + 255u) & ~size_t(255);
            if (bb == 0 || off + ab > more_budget) continue;
            cudaMemcpyAsync(d_stage_buf[slot] + off, model.rdna23_host_slabs[k], bb, cudaMemcpyHostToDevice, dma_stream);
            more_staged_ptrs[slot][eid] = d_stage_buf[slot] + off;
            off += ab;
            ++staged;
            ++stats.more_predicted;
        }
        if (staged > 0) {
            more_staged_layer[slot] = target_il;
            more_staged_off[slot] = off;
        }
    }
};

SpecMoEOffEngine::SpecMoEOffEngine() : p_(new Impl) {}
SpecMoEOffEngine::~SpecMoEOffEngine() { destroy(); delete p_; p_ = nullptr; }

bool SpecMoEOffEngine::init(const GpuModel& model, int max_tokens, int device, std::string& err) {
    destroy();
    if (!specmoeoff_on() && !more_prefetch_on() && !ple_spec_batch_on()) return true;
    Impl& S = *p_;
    S.device = device;
    S.n_layers = model.cfg.n_layers;
    S.n_exp = model.cfg.n_exp;
    S.top_k = model.cfg.top_k;
    S.D = model.cfg.D;
    S.I_moe = model.cfg.I_moe;
    S.ple_dim = model.cfg.ple_dim;

    if (cudaSetDevice(device) != cudaSuccess) {
        err = "SpecMoEOffEngine: cudaSetDevice failed";
        return false;
    }

    // ---- Subsystem 3: Compact 72-B IQ4_NL PLE Speculative Batch (works even when experts_host == 0!) ----
    if (ple_spec_batch_on()) {
        const int ple_n = max_tokens < Impl::kMaxPleN ? (max_tokens > 16 ? max_tokens : 16) : Impl::kMaxPleN;
        const size_t raw_bytes = static_cast<size_t>(ple_n) * 16u * 320u;   // up to BF16 row size (320 B); IQ4_NL uses 72 B
        if (cudaStreamCreateWithFlags(&S.ple_copy_stream, cudaStreamNonBlocking) == cudaSuccess &&
            cudaEventCreateWithFlags(&S.ev_ple_ready, cudaEventDisableTiming) == cudaSuccess &&
            cudaMallocHost(reinterpret_cast<void**>(&S.h_ple_raw), raw_bytes) == cudaSuccess &&
            cudaMalloc(reinterpret_cast<void**>(&S.d_ple_raw), raw_bytes) == cudaSuccess) {
            S.ple_raw_cap = raw_bytes;
            S.ple_rows.resize(static_cast<size_t>(ple_n) * 16u);
            S.ple_ok = true;
        } else {
            (void)cudaGetLastError();
            if (S.ple_copy_stream) { cudaStreamDestroy(S.ple_copy_stream); S.ple_copy_stream = nullptr; }
            if (S.ev_ple_ready) { cudaEventDestroy(S.ev_ple_ready); S.ev_ple_ready = nullptr; }
            if (S.h_ple_raw) { cudaFreeHost(S.h_ple_raw); S.h_ple_raw = nullptr; }
            if (S.d_ple_raw) { cudaFree(S.d_ple_raw); S.d_ple_raw = nullptr; }
            S.ple_ok = false;
        }
    }

    // ---- Subsystems 1 & 2: Hybrid CPU MoE Pool + Multi-Hit DMA Staging + MoRE Lookahead ----
    const bool need_hybrid = (specmoeoff_on() || more_prefetch_on()) && model.experts_host > 0 && !model.stager &&
                             model.d_vram_slab_ptrs != nullptr && !model.rdna23_host_slabs.empty();
    if (!need_hybrid) return true;

    if (S.cpu_pool.init(Impl::kMaxHybridN, S.top_k, S.D, S.I_moe, nullptr)) {
        S.cpu_ready = true;
        S.h_all_slabs.resize(model.experts.size());
        sync_slabs(model);
    }

    // Allocate double-buffered VRAM staging slab (respecting 128 MiB VRAM headroom for consumer 8-16 GB cards)
    size_t freeb = 0, totb = 0;
    size_t stage_cap = 0;
    if (cudaMemGetInfo(&freeb, &totb) == cudaSuccess && freeb > (144ull << 20)) {
        const size_t avail = freeb - (128ull << 20);
        const size_t want = static_cast<size_t>(env_int_cfg("STRATA_Q4_SPECMOEOFF_STAGE_MB", 24)) << 20;
        const size_t half_avail = avail / 2;
        stage_cap = (want < half_avail ? want : half_avail) & ~size_t(255);
        if (stage_cap < (8ull << 20)) stage_cap = 0;
    }

    const size_t n_total = static_cast<size_t>(S.n_layers) * static_cast<size_t>(S.n_exp);
    const bool cpu_io_ok = S.cpu_ready &&
                           cudaEventCreateWithFlags(&S.ev_ridx_ready, cudaEventDisableTiming) == cudaSuccess &&
                           cudaMallocHost(reinterpret_cast<void**>(&S.h_ridx), static_cast<size_t>(Impl::kMaxHybridN) * S.top_k * sizeof(int)) == cudaSuccess &&
                           cudaMallocHost(reinterpret_cast<void**>(&S.h_xr), static_cast<size_t>(Impl::kMaxHybridN) * S.D * sizeof(float)) == cudaSuccess &&
                           cudaMallocHost(reinterpret_cast<void**>(&S.h_ye), static_cast<size_t>(Impl::kMaxHybridN) * S.top_k * S.D * sizeof(float)) == cudaSuccess;
    if (cpu_io_ok) {
        S.h_cpu_mask.resize(static_cast<size_t>(S.n_exp), 0u);
        S.h_missed_pairs.resize(static_cast<size_t>(Impl::kMaxHybridN) * S.top_k);
        S.hybrid_ok = true;
    } else {
        (void)cudaGetLastError();
    }

    const bool stage_ok = S.hybrid_ok && stage_cap > 0 &&
                          cudaStreamCreateWithFlags(&S.dma_stream, cudaStreamNonBlocking) == cudaSuccess &&
                          cudaEventCreateWithFlags(&S.ev_dma_done[0], cudaEventDisableTiming) == cudaSuccess &&
                          cudaEventCreateWithFlags(&S.ev_dma_done[1], cudaEventDisableTiming) == cudaSuccess &&
                          cudaEventCreateWithFlags(&S.ev_stage_free[0], cudaEventDisableTiming) == cudaSuccess &&
                          cudaEventCreateWithFlags(&S.ev_stage_free[1], cudaEventDisableTiming) == cudaSuccess &&
                          cudaMalloc(&S.d_stage_buf[0], stage_cap) == cudaSuccess &&
                          cudaMalloc(&S.d_stage_buf[1], stage_cap) == cudaSuccess &&
                          cudaMalloc(&S.d_stage_tab[0], n_total * sizeof(const uint8_t*)) == cudaSuccess &&
                          cudaMalloc(&S.d_stage_tab[1], n_total * sizeof(const uint8_t*)) == cudaSuccess &&
                          cudaMemset(const_cast<const uint8_t**>(S.d_stage_tab[0]), 0, n_total * sizeof(const uint8_t*)) == cudaSuccess &&
                          cudaMemset(const_cast<const uint8_t**>(S.d_stage_tab[1]), 0, n_total * sizeof(const uint8_t*)) == cudaSuccess &&
                          cudaMallocHost(reinterpret_cast<void**>(&S.h_stage_tab[0]), static_cast<size_t>(S.n_exp) * sizeof(const uint8_t*)) == cudaSuccess &&
                          cudaMallocHost(reinterpret_cast<void**>(&S.h_stage_tab[1]), static_cast<size_t>(S.n_exp) * sizeof(const uint8_t*)) == cudaSuccess;
    if (stage_ok) {
        S.stage_cap = stage_cap;
    } else {
        (void)cudaGetLastError();
        if (S.dma_stream) { cudaStreamDestroy(S.dma_stream); S.dma_stream = nullptr; }
        for (int i = 0; i < 2; ++i) {
            if (S.ev_dma_done[i]) { cudaEventDestroy(S.ev_dma_done[i]); S.ev_dma_done[i] = nullptr; }
            if (S.ev_stage_free[i]) { cudaEventDestroy(S.ev_stage_free[i]); S.ev_stage_free[i] = nullptr; }
            if (S.d_stage_buf[i]) { cudaFree(S.d_stage_buf[i]); S.d_stage_buf[i] = nullptr; }
            if (S.d_stage_tab[i]) { cudaFree(const_cast<const uint8_t**>(S.d_stage_tab[i])); S.d_stage_tab[i] = nullptr; }
            if (S.h_stage_tab[i]) { cudaFreeHost(const_cast<const uint8_t**>(S.h_stage_tab[i])); S.h_stage_tab[i] = nullptr; }
        }
        S.stage_cap = 0;
    }

    // ---- Mapped-host doorbell for N=1 CUDA-Graph decode ----
    if (S.cpu_ready && doorbell_enabled() && S.D <= cpu::DoorbellBlock::kMaxD && S.top_k <= cpu::DoorbellBlock::kMaxTopK) {
        void* hp = nullptr;
        void* dp = nullptr;
        if (cudaHostAlloc(&hp, sizeof(cpu::DoorbellBlock), cudaHostAllocMapped | cudaHostAllocPortable) == cudaSuccess &&
            cudaHostGetDevicePointer(&dp, hp, 0) == cudaSuccess &&
            cudaMalloc(&S.d_seq_ctr, sizeof(uint32_t)) == cudaSuccess &&
            cudaMemset(S.d_seq_ctr, 0, sizeof(uint32_t)) == cudaSuccess) {
            std::memset(hp, 0, sizeof(cpu::DoorbellBlock));
            S.h_doorbell = static_cast<cpu::DoorbellBlock*>(hp);
            S.d_doorbell = static_cast<cpu::DoorbellBlock*>(dp);
            if (S.cpu_pool.arm_doorbell(S.h_doorbell, &S.h_all_slabs_ptr, S.n_layers, S.n_exp)) {
                S.db_ready = true;
            }
        } else {
            (void)cudaGetLastError();
            if (hp) cudaFreeHost(hp);
            if (S.d_seq_ctr) { cudaFree(S.d_seq_ctr); S.d_seq_ctr = nullptr; }
        }
    }

    // ---- MoRE (CKA = 0.91) 1-layer-ahead lookahead buffers ----
    if (S.hybrid_ok && S.stage_cap > 0 && more_prefetch_on() && S.n_exp <= Impl::kMaxExp) {
        const size_t ridx_n = static_cast<size_t>(Impl::kMaxHybridN) * S.top_k;
        if (cudaMalloc(&S.d_more_logits, static_cast<size_t>(Impl::kMaxHybridN) * S.n_exp * sizeof(float)) == cudaSuccess &&
            cudaMalloc(&S.d_more_ridx, ridx_n * sizeof(int)) == cudaSuccess &&
            cudaMallocHost(reinterpret_cast<void**>(&S.h_more_ridx), ridx_n * sizeof(int)) == cudaSuccess &&
            cudaMalloc(&S.d_more_ctr, static_cast<size_t>(Impl::kMaxHybridN) * sizeof(unsigned int)) == cudaSuccess &&
            cudaMemset(S.d_more_ctr, 0, static_cast<size_t>(Impl::kMaxHybridN) * sizeof(unsigned int)) == cudaSuccess &&
            cudaEventCreateWithFlags(&S.ev_more_x, cudaEventDisableTiming) == cudaSuccess &&
            cudaEventCreateWithFlags(&S.ev_more_route, cudaEventDisableTiming) == cudaSuccess) {
            S.more_ok = true;
        } else {
            (void)cudaGetLastError();
        }
    }

    std::fprintf(stderr,
                 "q4lite specmoeoff++: active (%s mode, cpu=%s x%d, stage=2x%.0f MiB, doorbell=%d, more_cka=%d, ple_batch=%d, async_elastic=%d, dyn_k=%d)\n",
                 exact_mode() ? "EXACT" : "FAST",
                 cpu::cpu_moe_isa_name(S.cpu_pool.active_isa()), S.cpu_pool.num_threads(),
                 static_cast<double>(S.stage_cap) / 1048576.0,
                 S.db_ready ? 1 : 0, S.more_ok ? 1 : 0, S.ple_ok ? 1 : 0,
                 async_elastic_on() ? 1 : 0, dyn_draft_k_on() ? 1 : 0);
    return true;
}

void SpecMoEOffEngine::destroy() {
    if (!p_) return;
    Impl& S = *p_;
    if (stats_enabled() && (S.stats.hybrid_layers || S.stats.doorbell_layers || S.stats.ple_spec_batches)) {
        std::fprintf(stderr, "%s\n", report().c_str());
    }
    S.stats = {};
    if (S.h_doorbell) S.h_doorbell->stop_flag = 1u;
    S.cpu_pool.disarm_doorbell();
    S.cpu_pool.destroy();
    if (S.dma_stream) { cudaStreamSynchronize(S.dma_stream); cudaStreamDestroy(S.dma_stream); S.dma_stream = nullptr; }
    if (S.ple_copy_stream) { cudaStreamSynchronize(S.ple_copy_stream); cudaStreamDestroy(S.ple_copy_stream); S.ple_copy_stream = nullptr; }
    if (S.ev_ridx_ready) { cudaEventDestroy(S.ev_ridx_ready); S.ev_ridx_ready = nullptr; }
    if (S.ev_ple_ready) { cudaEventDestroy(S.ev_ple_ready); S.ev_ple_ready = nullptr; }
    if (S.ev_more_x) { cudaEventDestroy(S.ev_more_x); S.ev_more_x = nullptr; }
    if (S.ev_more_route) { cudaEventDestroy(S.ev_more_route); S.ev_more_route = nullptr; }
    for (int i = 0; i < 2; ++i) {
        if (S.ev_dma_done[i]) { cudaEventDestroy(S.ev_dma_done[i]); S.ev_dma_done[i] = nullptr; }
        if (S.ev_stage_free[i]) { cudaEventDestroy(S.ev_stage_free[i]); S.ev_stage_free[i] = nullptr; }
        if (S.d_stage_buf[i]) { cudaFree(S.d_stage_buf[i]); S.d_stage_buf[i] = nullptr; }
        if (S.d_stage_tab[i]) { cudaFree(const_cast<const uint8_t**>(S.d_stage_tab[i])); S.d_stage_tab[i] = nullptr; }
        if (S.h_stage_tab[i]) { cudaFreeHost(const_cast<const uint8_t**>(S.h_stage_tab[i])); S.h_stage_tab[i] = nullptr; }
        S.stage_used[i] = false;
        S.clear_more_slot(i);
    }
    if (S.h_ridx) { cudaFreeHost(S.h_ridx); S.h_ridx = nullptr; }
    if (S.h_xr) { cudaFreeHost(S.h_xr); S.h_xr = nullptr; }
    if (S.h_ye) { cudaFreeHost(S.h_ye); S.h_ye = nullptr; }
    if (S.d_more_logits) { cudaFree(S.d_more_logits); S.d_more_logits = nullptr; }
    if (S.d_more_ridx) { cudaFree(S.d_more_ridx); S.d_more_ridx = nullptr; }
    if (S.h_more_ridx) { cudaFreeHost(S.h_more_ridx); S.h_more_ridx = nullptr; }
    if (S.d_more_ctr) { cudaFree(S.d_more_ctr); S.d_more_ctr = nullptr; }
    if (S.h_doorbell) { cudaFreeHost(S.h_doorbell); S.h_doorbell = nullptr; S.d_doorbell = nullptr; }
    if (S.d_seq_ctr) { cudaFree(S.d_seq_ctr); S.d_seq_ctr = nullptr; }
    if (S.h_ple_raw) { cudaFreeHost(S.h_ple_raw); S.h_ple_raw = nullptr; }
    if (S.d_ple_raw) { cudaFree(S.d_ple_raw); S.d_ple_raw = nullptr; }
    S.h_all_slabs.clear();
    S.h_all_slabs_ptr = nullptr;
    S.cpu_ready = S.db_ready = S.hybrid_ok = S.more_ok = S.ple_ok = false;
    S.more_route_pending = false;
    S.ple_batch_inflight = false;
    S.stage_cap = 0;
}

void SpecMoEOffEngine::sync_slabs(const GpuModel& model) {
    if (!p_ || !p_->cpu_ready) return;
    Impl& S = *p_;
    const size_t n = model.experts.size();
    if (S.h_all_slabs.size() != n) S.h_all_slabs.resize(n);
    const bool has_host = model.rdna23_host_slabs.size() == n;
    for (size_t k = 0; k < n; ++k) {
        const ExpertDesc& ed = model.experts[k];
        const uint8_t* hp = has_host ? model.rdna23_host_slabs[k] : nullptr;
        S.h_all_slabs[k] = cpu::ExpertSlab{hp, ed.gu_code, ed.dn_code, static_cast<uint32_t>(ed.dn_off)};
    }
    S.h_all_slabs_ptr = S.h_all_slabs.data();
}

void SpecMoEOffEngine::begin_forward() {
    if (!p_) return;
    Impl& S = *p_;
    S.more_route_pending = false;
    S.more_route_layer = -1;
    S.clear_more_slot(0);
    S.clear_more_slot(1);
}

bool SpecMoEOffEngine::doorbell_ready() const { return p_ && p_->db_ready && p_->cpu_pool.doorbell_armed(); }

void SpecMoEOffEngine::ring_doorbell(int il, int N, const int* d_ridx, const float* d_xr, cudaStream_t st) {
    Impl& S = *p_;
    const int use_q8 = 0;   // float path is 0-ULP exact and fastest on AVX-512/AVX2/NEON transposed kernels
    k_specmoeoff_doorbell_ring<<<1, 256, 0, st>>>(S.d_doorbell, d_ridx, d_xr, il, N, S.top_k, S.D, S.I_moe, use_q8, S.d_seq_ctr);
    ++S.stats.doorbell_layers;
}

void SpecMoEOffEngine::wait_scatter_doorbell(int N, float* d_ye, cudaStream_t st) {
    Impl& S = *p_;
    k_specmoeoff_doorbell_wait<<<1, 32, 0, st>>>(S.d_doorbell, S.d_seq_ctr);
    k_specmoeoff_doorbell_scatter<<<N * S.top_k, 256, 0, st>>>(S.d_doorbell, S.D, d_ye);
}

void SpecMoEOffEngine::more_prefetch_next(const GpuModel& model, int il, int N, const float* d_x_in, cudaStream_t st) {
    if (!p_ || !p_->more_ok) return;
    Impl& S = *p_;
    if (il < 0 || il >= more_max_layer() || il + 1 >= S.n_layers) return;
    if (N < 1 || N > Impl::kMaxHybridN || model.experts_host <= 0 || model.stager) return;
    const float* gate_next = model.layers[il + 1].moe.gate;
    if (!gate_next || (S.n_exp % 8) != 0 || (S.D % 128) != 0) return;

    cudaEventRecord(S.ev_more_x, st);
    cudaStreamWaitEvent(S.dma_stream, S.ev_more_x, 0);
    k_more_lookahead_router<<<dim3(S.n_exp / 8, N), 256, 0, S.dma_stream>>>(
        gate_next, d_x_in, S.n_exp, S.D, S.top_k, S.d_more_logits, S.d_more_ridx, S.d_more_ctr);
    cudaMemcpyAsync(S.h_more_ridx, S.d_more_ridx, static_cast<size_t>(N) * S.top_k * sizeof(int), cudaMemcpyDeviceToHost, S.dma_stream);
    cudaEventRecord(S.ev_more_route, S.dma_stream);
    S.more_route_pending = true;
    S.more_route_layer = il + 1;
    S.more_route_n = N;
}

bool SpecMoEOffEngine::hybrid_ready() const { return p_ && p_->hybrid_ok; }

bool SpecMoEOffEngine::run_moe_hybrid(const GpuModel& model, int il, int N, const int* d_ridx, const float* d_xr,
                                      float* d_ye, cudaStream_t st,
                                      const std::function<void(const uint8_t* const*, int)>& launch_gpu_moe) {
    if (!p_ || !p_->hybrid_ok || N < 1 || N > Impl::kMaxHybridN || model.experts_host <= 0 || model.stager || !model.d_vram_slab_ptrs) {
        return false;
    }
    Impl& S = *p_;
    const int lb = il * S.n_exp;
    const int P = N * S.top_k;
    const int slot = il & 1;

    // 1. Async D2H copy of routing indices + rotated activations so host can partition cold experts
    cudaMemcpyAsync(S.h_ridx, d_ridx, static_cast<size_t>(P) * sizeof(int), cudaMemcpyDeviceToHost, st);
    cudaMemcpyAsync(S.h_xr, d_xr, static_cast<size_t>(N) * S.D * sizeof(float), cudaMemcpyDeviceToHost, st);
    cudaEventRecord(S.ev_ridx_ready, st);

    // 2. Immediately launch GPU VRAM-resident experts concurrently (EXACT uses float kernel reduction order matching switch-off)
    const int gpu_grp_min = exact_mode() ? 0 : ((N >= 2) ? 2 : 0);
    launch_gpu_moe(model.d_vram_slab_ptrs, gpu_grp_min);

    // 3. Wait for tiny routing indices + xr copy to land on host
    while (cudaEventQuery(S.ev_ridx_ready) == cudaErrorNotReady) {}

    // 4. Refresh layer slab pointers (handles ElasticExperts swaps cleanly)
    for (int eid = 0; eid < S.n_exp; ++eid) {
        S.h_all_slabs[static_cast<size_t>(lb + eid)].body = model.rdna23_host_slabs[static_cast<size_t>(lb + eid)];
    }

    // 5. Deduplicate (token, cold_expert) hits across all P = N * top_k pairs!
    int cnt[Impl::kMaxExp] = {};
    for (int p = 0; p < P; ++p) {
        const int e = S.h_ridx[p];
        if (e >= 0 && e < S.n_exp && e < Impl::kMaxExp) ++cnt[e];
    }

    const int mh_thresh = multi_hit_threshold();
    const bool has_stage = (S.stage_cap > 0 && S.d_stage_buf[slot] != nullptr && S.d_stage_tab[slot] != nullptr && S.h_stage_tab[slot] != nullptr);
    const bool has_more_slot = has_stage && S.more_ok && (S.more_staged_layer[slot] == il);
    size_t stage_off = has_more_slot ? S.more_staged_off[slot] : 0u;
    const uint8_t** h_tab = has_stage ? S.h_stage_tab[slot] : nullptr;
    if (h_tab) std::memset(h_tab, 0, static_cast<size_t>(S.n_exp) * sizeof(const uint8_t*));

    if (has_stage && !has_more_slot && S.stage_used[slot]) {
        cudaStreamWaitEvent(S.dma_stream, S.ev_stage_free[slot], 0);
    }

    int n_staged_gpu = 0;
    int n_cpu_exp = 0;
    for (int eid = 0; eid < S.n_exp && eid < Impl::kMaxExp; ++eid) {
        S.h_cpu_mask[static_cast<size_t>(eid)] = 0u;
        const int hits = cnt[eid];
        if (hits == 0) continue;
        const size_t k = static_cast<size_t>(lb + eid);
        if (model.expert_in_vram[k]) {
            S.stats.vram_pairs += static_cast<uint64_t>(hits);
            continue;
        }
        const uint8_t* host_ptr = model.rdna23_host_slabs[k];
        if (!host_ptr) continue;

        // Case A: Already pre-staged in VRAM by MoRE 1-layer-ahead lookahead! (0 DMA cost!)
        if (has_more_slot && S.more_staged_ptrs[slot][eid] != nullptr) {
            h_tab[eid] = S.more_staged_ptrs[slot][eid];
            ++n_staged_gpu;
            ++S.stats.more_hits;
            S.stats.more_hit_pairs += static_cast<uint64_t>(hits);
            continue;
        }

        // Case B: Multi-hit cold expert (>= 2 tokens) -> DMA-copy ONCE onto dma_stream into VRAM staging slab!
        const size_t bb = static_cast<size_t>(model.experts[k].body_bytes);
        const size_t ab = (bb + 255u) & ~size_t(255);
        if (has_stage && hits >= mh_thresh && bb > 0 && stage_off + ab <= S.stage_cap) {
            cudaMemcpyAsync(S.d_stage_buf[slot] + stage_off, host_ptr, bb, cudaMemcpyHostToDevice, S.dma_stream);
            h_tab[eid] = S.d_stage_buf[slot] + stage_off;
            stage_off += ab;
            ++n_staged_gpu;
            ++S.stats.multihit_dma_experts;
            S.stats.multihit_dma_pairs += static_cast<uint64_t>(hits);
            continue;
        }

        // Case C: Single-hit cold expert (or staging full) -> compute in parallel on CPU DDR5 worker pool!
        S.h_cpu_mask[static_cast<size_t>(eid)] = 1u;
        ++n_cpu_exp;
        ++S.stats.cpu_single_experts;
        S.stats.cpu_single_pairs += static_cast<uint64_t>(hits);
    }

    // Upload staged pointer table on dma_stream and signal ev_dma_done[slot]
    if (n_staged_gpu > 0) {
        cudaMemcpyAsync(const_cast<const uint8_t**>(S.d_stage_tab[slot] + lb), h_tab,
                        static_cast<size_t>(S.n_exp) * sizeof(const uint8_t*), cudaMemcpyHostToDevice, S.dma_stream);
        cudaEventRecord(S.ev_dma_done[slot], S.dma_stream);
        // Enqueue GPU execution of staged experts on compute stream `st` RIGHT NOW so GPU+DMA run in parallel with CPU pool!
        cudaStreamWaitEvent(st, S.ev_dma_done[slot], 0);
        launch_gpu_moe(S.d_stage_tab[slot], gpu_grp_min);
        cudaEventRecord(S.ev_stage_free[slot], st);
        S.stage_used[slot] = true;
    } else if (has_more_slot) {
        cudaEventRecord(S.ev_stage_free[slot], st);
        S.stage_used[slot] = true;
    }
    if (has_stage) S.clear_more_slot(slot);

    // 6. While GPU executes VRAM + staged multi-hit experts, enqueue MoRE lookahead DMA for Layer il+1 into slot (il+1)&1!
    if (S.more_ok && il + 1 < S.n_layers) {
        S.try_enqueue_more_stage(model, il + 1);
    }

    // 7. CONCURRENTLY run all single-hit cold experts on CPU DDR5 worker pool!
    if (n_cpu_exp > 0) {
        const bool use_q8 = false;   // float SIMD path is 0-ULP bit-exact and faster than scalar Q8
        const int n_missed = S.cpu_pool.run_layer(
            S.h_all_slabs.data() + lb, S.n_exp, S.h_ridx, N, S.top_k, S.D, S.I_moe,
            S.h_xr, S.h_ye, S.h_missed_pairs.data(), S.h_cpu_mask.data(), 0.0f, false, use_q8);
        if (n_missed > 0) {
            std::sort(S.h_missed_pairs.begin(), S.h_missed_pairs.begin() + n_missed);
            for (int i0 = 0; i0 < n_missed;) {
                int i1 = i0 + 1;
                while (i1 < n_missed && S.h_missed_pairs[i1] == S.h_missed_pairs[i1 - 1] + 1) ++i1;
                const int p0 = S.h_missed_pairs[i0];
                const size_t cnt_elems = static_cast<size_t>(i1 - i0) * S.D;
                cudaMemcpyAsync(d_ye + static_cast<size_t>(p0) * S.D,
                                S.h_ye + static_cast<size_t>(p0) * S.D,
                                cnt_elems * sizeof(float), cudaMemcpyHostToDevice, st);
                i0 = i1;
            }
        }
    }

    ++S.stats.hybrid_layers;
    return true;
}

// ---- Subsystem 3: Speculative Batch NVMe PLE Prefetch + Compact 72-B IQ4_NL GPU Dequant ----
bool SpecMoEOffEngine::ple_compact_ready() const { return p_ && p_->ple_ok; }

bool SpecMoEOffEngine::ple_issue_spec_batch(strata::kernels::PleTable* ple, const PleHash& hash,
                                            const int32_t* ids, int N, const int32_t* ctx, int32_t img_tok) {
    if (!p_ || !p_->ple_ok || !ple || !ids || !ctx || N < 1) return false;
    Impl& S = *p_;
    if (S.ple_batch_inflight) return false;
    const size_t need_bytes = static_cast<size_t>(N) * 16u * ple->row_bytes();
    if (need_bytes == 0 || need_bytes > S.ple_raw_cap) return false;
    if (S.ple_rows.size() < static_cast<size_t>(N) * 16u) S.ple_rows.resize(static_cast<size_t>(N) * 16u);
    if (img_tok >= 0) hash.rows_spec(ids, N, ctx, img_tok, S.ple_rows.data());
    else hash.rows(ids, N, ctx, S.ple_rows.data());
    if (!ple->issue_batch_raw(S.ple_rows.data(), static_cast<size_t>(N), S.h_ple_raw)) return false;
    S.ple_batch_ids.assign(ids, ids + N);
    S.ple_batch_ctx[0] = ctx[0];
    S.ple_batch_ctx[1] = ctx[1];
    S.ple_batch_inflight = true;
    ++S.stats.ple_spec_batches;
    return true;
}

bool SpecMoEOffEngine::ple_matches_batch(const int32_t* ids, int N, const int32_t* ctx) const {
    if (!p_ || !p_->ple_batch_inflight || !ids || !ctx) return false;
    const Impl& S = *p_;
    return static_cast<int>(S.ple_batch_ids.size()) == N &&
           S.ple_batch_ctx[0] == ctx[0] && S.ple_batch_ctx[1] == ctx[1] &&
           std::equal(S.ple_batch_ids.begin(), S.ple_batch_ids.end(), ids);
}

bool SpecMoEOffEngine::ple_collect_upload_dequant(strata::kernels::PleTable* ple, float* d_ple_emb,
                                                  int N, int ple_dim, cudaStream_t st, std::string& err) {
    if (!p_ || !p_->ple_batch_inflight || !ple || !d_ple_emb) {
        err = "SpecMoEOffEngine::ple_collect_upload_dequant: no batch in flight";
        return false;
    }
    Impl& S = *p_;
    S.ple_batch_inflight = false;
    if (!ple->collect_batch_raw(err)) return false;
    const int64_t total_rows = static_cast<int64_t>(N) * 16;
    const int rb = static_cast<int>(ple->row_bytes());
    const int hd = ple_dim / 16;
    if (ple->is_iq4nl()) {
        // Upload compact 72-B IQ4_NL rows (1.125 KiB/tok vs 8 KiB FP32) over ple_copy_stream and dequant on GPU!
        const size_t bytes = static_cast<size_t>(total_rows) * static_cast<size_t>(rb);
        if (cudaMemcpyAsync(S.d_ple_raw, S.h_ple_raw, bytes, cudaMemcpyHostToDevice, S.ple_copy_stream) != cudaSuccess) {
            err = "SpecMoEOffEngine: compact PLE H2D failed";
            return false;
        }
        ple_iq4nl_dequant_gpu(S.d_ple_raw, total_rows, hd, rb, d_ple_emb, S.ple_copy_stream);
        cudaEventRecord(S.ev_ple_ready, S.ple_copy_stream);
        cudaStreamWaitEvent(st, S.ev_ple_ready, 0);
        S.stats.ple_compact_rows += static_cast<uint64_t>(total_rows);
        return true;
    }
    // Non-IQ4_NL fallback: gather_batch decoded floats into host vector and upload on ple_copy_stream
    std::vector<float> tmp(static_cast<size_t>(N) * static_cast<size_t>(ple_dim));
    if (!ple->gather_batch(S.ple_rows.data(), static_cast<size_t>(N), tmp.data(), err)) return false;
    if (cudaMemcpyAsync(d_ple_emb, tmp.data(), tmp.size() * sizeof(float), cudaMemcpyHostToDevice, st) != cudaSuccess) {
        err = "SpecMoEOffEngine: fallback PLE H2D failed";
        return false;
    }
    return true;
}

void SpecMoEOffEngine::ple_cancel_batch(strata::kernels::PleTable* ple) {
    if (!p_ || !p_->ple_batch_inflight) return;
    p_->ple_batch_inflight = false;
    if (ple) {
        std::string ignored;
        (void)ple->collect_batch_raw(ignored);
    }
}

const SpecMoEOffStats& SpecMoEOffEngine::stats() const { return p_->stats; }

std::string SpecMoEOffEngine::report() const {
    const SpecMoEOffStats& st = p_->stats;
    char buf[512];
    const double more_rate = st.more_predicted ? 100.0 * static_cast<double>(st.more_hits) / static_cast<double>(st.more_predicted) : 0.0;
    std::snprintf(buf, sizeof(buf),
                  "specmoeoff++ stats: hybrid_layers=%llu doorbell_layers=%llu vram_pairs=%llu "
                  "multihit_dma=%llu exp (%llu pairs) cpu_single=%llu exp (%llu pairs) "
                  "more_cka=%llu/%llu hits (%.1f%%, %llu pairs) ple_spec_batches=%llu (%llu compact IQ4_NL rows)",
                  static_cast<unsigned long long>(st.hybrid_layers),
                  static_cast<unsigned long long>(st.doorbell_layers),
                  static_cast<unsigned long long>(st.vram_pairs),
                  static_cast<unsigned long long>(st.multihit_dma_experts),
                  static_cast<unsigned long long>(st.multihit_dma_pairs),
                  static_cast<unsigned long long>(st.cpu_single_experts),
                  static_cast<unsigned long long>(st.cpu_single_pairs),
                  static_cast<unsigned long long>(st.more_hits),
                  static_cast<unsigned long long>(st.more_predicted),
                  more_rate,
                  static_cast<unsigned long long>(st.more_hit_pairs),
                  static_cast<unsigned long long>(st.ple_spec_batches),
                  static_cast<unsigned long long>(st.ple_compact_rows));
    return buf;
}

// ================================================================================================
// Built-in Self-Test: CPU MoE parity vs GPU across all 8 S_K codecs, PLE hash & 72-B IQ4_NL GPU dequant, k(s) solver
// ================================================================================================
bool specmoeoff_selftest(int device, std::string& report) {
    std::string log;
    char buf[512];

    // ---- Test 1: CPU MoE Pool (active SIMD + Scalar) vs GPU q4_moe.cu across ALL 8 S_K codecs (codes 1..8) ----
    if (cudaSetDevice(device) != cudaSuccess) {
        report = "specmoeoff_selftest: FAIL cudaSetDevice";
        return false;
    }
    if (!gpu::moe_init(device)) {
        report = "specmoeoff_selftest: FAIL gpu::moe_init";
        return false;
    }
    {
        const int D = 2048, I = 512, top_k = 8, n_exp = 8, N = 5;
        const int P = N * top_k;
        std::mt19937 rng(12345);
        std::uniform_int_distribution<int> byte_dist(0, 255);
        std::uniform_real_distribution<float> f_dist(-1.25f, 1.25f);

        const int codes[8] = {1, 2, 3, 4, 5, 6, 7, 8};
        std::vector<std::vector<uint8_t>> slab_bufs(n_exp);
        std::vector<cpu::ExpertSlab> cpu_slabs(n_exp);
        std::vector<ExpertDesc> descs(n_exp);
        std::vector<uint8_t> flat_sec4;

        for (int e = 0; e < n_exp; ++e) {
            const int gc = codes[e];
            const int dc = codes[(e + 3) & 7];
            const size_t sx = static_cast<size_t>(I) * 2;
            const size_t gu_b = static_cast<size_t>(2 * I) * (D / 256) * sb_bytes(gc);
            const size_t dn_b = static_cast<size_t>(D) * (I / 256) * sb_bytes(dc);
            const size_t dn_off = (sx + gu_b + 255u) & ~size_t(255);
            const size_t body_b = (dn_off + dn_b + 255u) & ~size_t(255);
            slab_bufs[e].resize(body_b, 0u);
            for (size_t i = 0; i < body_b; ++i) slab_bufs[e][i] = static_cast<uint8_t>(byte_dist(rng));
            for (int i = 0; i < I; ++i) {
                const uint16_t h = 0x3800u + static_cast<uint16_t>((i * 19 + e * 29) & 0x07FFu);
                slab_bufs[e][2 * i] = static_cast<uint8_t>(h & 0xFFu);
                slab_bufs[e][2 * i + 1] = static_cast<uint8_t>(h >> 8);
            }
            auto fix_sbs = [&](size_t off, int rows, int cols, int code) {
                const int sbb = sb_bytes(code);
                const int nsb = cols / 256;
                for (int r = 0; r < rows; ++r) {
                    for (int sb = 0; sb < nsb; ++sb) {
                        uint8_t* blk = slab_bufs[e].data() + off + (static_cast<size_t>(r) * nsb + sb) * sbb;
                        const uint16_t h = 0x3400u + static_cast<uint16_t>((r + sb * 11 + e * 17) & 0x03FFu);
                        blk[0] = static_cast<uint8_t>(h & 0xFFu);
                        blk[1] = static_cast<uint8_t>(h >> 8);
                        if (code == 1) {
                            for (int k = 0; k < 52; ++k) blk[6 + k] = static_cast<uint8_t>(byte_dist(rng) % 243);
                        }
                    }
                }
            };
            fix_sbs(sx, 2 * I, D, gc);
            fix_sbs(dn_off, D, I, dc);
            cpu_slabs[e] = cpu::ExpertSlab{slab_bufs[e].data(), gc, dc, static_cast<uint32_t>(dn_off)};
            descs[e].off = flat_sec4.size();
            descs[e].gu_code = gc;
            descs[e].dn_code = dc;
            descs[e].dn_off = static_cast<int>(dn_off);
            descs[e].body_bytes = static_cast<int>(body_b);
            flat_sec4.insert(flat_sec4.end(), slab_bufs[e].begin(), slab_bufs[e].end());
        }

        std::vector<float> xr(static_cast<size_t>(N) * D);
        for (float& v : xr) v = f_dist(rng);
        std::vector<int> ridx(P);
        for (int t = 0; t < N; ++t)
            for (int k = 0; k < top_k; ++k) ridx[t * top_k + k] = (t * 3 + k) % n_exp;

        // Run GPU float path (q4_moe.cu)
        uint8_t* d_sec4 = nullptr;
        ExpertDesc* d_desc = nullptr;
        int* d_ridx = nullptr;
        float *d_xr = nullptr, *d_gu = nullptr, *d_act = nullptr, *d_ye = nullptr;
        bool gok = cudaMalloc(&d_sec4, flat_sec4.size()) == cudaSuccess &&
                   cudaMemcpy(d_sec4, flat_sec4.data(), flat_sec4.size(), cudaMemcpyHostToDevice) == cudaSuccess &&
                   cudaMalloc(&d_desc, descs.size() * sizeof(ExpertDesc)) == cudaSuccess &&
                   cudaMemcpy(d_desc, descs.data(), descs.size() * sizeof(ExpertDesc), cudaMemcpyHostToDevice) == cudaSuccess &&
                   cudaMalloc(&d_ridx, P * sizeof(int)) == cudaSuccess &&
                   cudaMemcpy(d_ridx, ridx.data(), P * sizeof(int), cudaMemcpyHostToDevice) == cudaSuccess &&
                   cudaMalloc(&d_xr, xr.size() * sizeof(float)) == cudaSuccess &&
                   cudaMemcpy(d_xr, xr.data(), xr.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess &&
                   cudaMalloc(&d_gu, static_cast<size_t>(P) * 2 * I * sizeof(float)) == cudaSuccess &&
                   cudaMalloc(&d_act, static_cast<size_t>(P) * I * sizeof(float)) == cudaSuccess &&
                   cudaMalloc(&d_ye, static_cast<size_t>(P) * D * sizeof(float)) == cudaSuccess;
        if (!gok) {
            report = "specmoeoff_selftest: FAIL GPU alloc for MoE parity";
            return false;
        }
        gpu::moe_gu(d_sec4, d_desc, 0, d_ridx, N, top_k, n_exp, D, I, d_xr, false, d_gu, nullptr, nullptr);
        gpu::moe_act(d_sec4, d_desc, 0, d_ridx, d_gu, N, top_k, I, 0.0f, false, d_act, false, nullptr, nullptr);
        gpu::moe_dn(d_sec4, d_desc, 0, d_ridx, N, top_k, n_exp, D, I, d_act, false, d_ye, nullptr, nullptr);
        std::vector<float> ye_gpu(static_cast<size_t>(P) * D);
        cudaMemcpy(ye_gpu.data(), d_ye, ye_gpu.size() * sizeof(float), cudaMemcpyDeviceToHost);
        cudaFree(d_sec4); cudaFree(d_desc); cudaFree(d_ridx); cudaFree(d_xr); cudaFree(d_gu); cudaFree(d_act); cudaFree(d_ye);

        // Run SpecMoeCpuPool (active SIMD ISA)
        cpu::SpecMoeCpuPool pool;
        pool.init(N, top_k, D, I, nullptr);
        std::vector<float> ye_cpu(static_cast<size_t>(P) * D, 0.0f);
        std::vector<int> missed(P);
        const int nm = pool.run_layer(cpu_slabs.data(), n_exp, ridx.data(), N, top_k, D, I, xr.data(), ye_cpu.data(), missed.data());
        const cpu::CpuMoeIsa active_isa = pool.active_isa();
        pool.destroy();

        // Also run Scalar pool to verify 0-ULP SIMD vs Scalar!
        cpu::SpecMoeCpuPool sp_pool;
        sp_pool.init(N, top_k, D, I, nullptr, 2, cpu::CpuMoeIsa::Scalar);
        std::vector<float> ye_scalar(static_cast<size_t>(P) * D, 0.0f);
        sp_pool.run_layer(cpu_slabs.data(), n_exp, ridx.data(), N, top_k, D, I, xr.data(), ye_scalar.data(), missed.data());
        sp_pool.destroy();

        uint64_t simd_vs_scalar_bits = 0;
        double max_abs_gpu = 0.0;
        for (size_t i = 0; i < ye_gpu.size(); ++i) {
            uint32_t u0, u1;
            std::memcpy(&u0, &ye_cpu[i], 4);
            std::memcpy(&u1, &ye_scalar[i], 4);
            if (u0 != u1) ++simd_vs_scalar_bits;
            const double diff = std::fabs(static_cast<double>(ye_cpu[i]) - static_cast<double>(ye_gpu[i]));
            if (diff > max_abs_gpu) max_abs_gpu = diff;
        }
        if (nm != P || simd_vs_scalar_bits != 0 || max_abs_gpu > 1e-5) {
            std::snprintf(buf, sizeof(buf),
                          "specmoeoff_selftest: FAIL MoE parity (nm=%d/%d, simd_vs_scalar_bits=%llu, max_abs_gpu=%.3e)",
                          nm, P, static_cast<unsigned long long>(simd_vs_scalar_bits), max_abs_gpu);
            report = buf;
            return false;
        }
        std::snprintf(buf, sizeof(buf),
                      "[PASS] CPU MoE (%s) vs Scalar (0-ULP exact, 0/%zu diffs) vs GPU q4_moe.cu across codes 1..8 (max_abs=%.3e)\n",
                      cpu::cpu_moe_isa_name(active_isa), ye_gpu.size(), max_abs_gpu);
        log += buf;
    }

    // ---- Test 2: Batch PLE Row Hash (EOS + image_token_id) & Compact 72-B IQ4_NL GPU Dequant Bit-Exactness ----
    {
        PleHash ph;
        ph.init(3, 8, 20000003, 248320, 42, 0, 248044);
        const int32_t ctx[2] = {100, 248044};   // EOS cuts older token 100!
        const int32_t toks[4] = {500, -1, 700, 248044};
        uint32_t out_spec[4 * 16], out_ref[4 * 16];
        const int32_t img_id = 248056;
        ph.rows_spec(toks, 4, ctx, img_id, out_spec);
        const int32_t toks_sub[4] = {500, img_id, 700, 248044};
        ph.rows(toks_sub, 4, ctx, out_ref);
        for (int i = 0; i < 64; ++i) {
            if (out_spec[i] != out_ref[i]) {
                report = "specmoeoff_selftest: FAIL PLE hash EOS/image_token mismatch";
                return false;
            }
        }
        // Check 72-B IQ4_NL GPU dequant bit-exactness for head_dim = 128 (4 blocks x 18 B = 72 B)
        const int n_rows = 128;
        const int hd = 128;
        const int rb = 72;
        std::mt19937 rng(777);
        std::uniform_int_distribution<int> byte_dist(0, 255);
        std::vector<uint8_t> h_raw(static_cast<size_t>(n_rows) * rb);
        for (int r = 0; r < n_rows; ++r) {
            uint8_t* row = h_raw.data() + static_cast<size_t>(r) * rb;
            if (r == n_rows - 1) {
                // Out-of-table canonical +0.0f row (scale 0, code 8 = +1)
                for (int b = 0; b < 4; ++b) {
                    std::memset(row + b * 18, 0, 2);
                    std::memset(row + b * 18 + 2, 0x88, 16);
                }
            } else {
                for (int b = 0; b < 4; ++b) {
                    uint8_t* blk = row + b * 18;
                    const uint16_t dh = 0x3000u + static_cast<uint16_t>((r * 37 + b * 13) & 0x0BFFu);
                    blk[0] = static_cast<uint8_t>(dh & 0xFFu);
                    blk[1] = static_cast<uint8_t>(dh >> 8);
                    for (int j = 0; j < 16; ++j) blk[2 + j] = static_cast<uint8_t>(byte_dist(rng));
                }
            }
        }
        std::vector<float> ref_f(static_cast<size_t>(n_rows) * hd);
        for (int r = 0; r < n_rows; ++r) {
            const uint8_t* row = h_raw.data() + static_cast<size_t>(r) * rb;
            for (int b = 0; b < 4; ++b) {
                const uint8_t* blk = row + b * 18;
                const uint16_t dh = static_cast<uint16_t>(blk[0] | (blk[1] << 8));
                const float d = cpu::half_to_float(dh);
                for (int j = 0; j < 16; ++j) {
                    ref_f[static_cast<size_t>(r) * hd + b * 32 + j] = d * static_cast<float>(strata::kernels::iq4nl_code(blk[2 + j] & 15));
                    ref_f[static_cast<size_t>(r) * hd + b * 32 + j + 16] = d * static_cast<float>(strata::kernels::iq4nl_code(blk[2 + j] >> 4));
                }
            }
        }
        uint8_t* d_raw = nullptr;
        float* d_out = nullptr;
        cudaMalloc(&d_raw, h_raw.size());
        cudaMalloc(&d_out, ref_f.size() * sizeof(float));
        cudaMemcpy(d_raw, h_raw.data(), h_raw.size(), cudaMemcpyHostToDevice);
        ple_iq4nl_dequant_gpu(d_raw, n_rows, hd, rb, d_out, nullptr);
        std::vector<float> gpu_f(ref_f.size());
        cudaMemcpy(gpu_f.data(), d_out, gpu_f.size() * sizeof(float), cudaMemcpyDeviceToHost);
        cudaFree(d_raw); cudaFree(d_out);

        uint64_t bad_bits = 0;
        for (size_t i = 0; i < ref_f.size(); ++i) {
            uint32_t u0, u1;
            std::memcpy(&u0, &ref_f[i], 4);
            std::memcpy(&u1, &gpu_f[i], 4);
            if (u0 != u1) ++bad_bits;
        }
        if (bad_bits != 0) {
            std::snprintf(buf, sizeof(buf), "specmoeoff_selftest: FAIL 72-B IQ4_NL GPU dequant (%llu bitwise mismatches)",
                          static_cast<unsigned long long>(bad_bits));
            report = buf;
            return false;
        }
        std::snprintf(buf, sizeof(buf), "[PASS] Batch PLE hash (EOS + image_tok) & 72-B IQ4_NL GPU dequant bit-exact (0/%zu bit diffs)\n", ref_f.size());
        log += buf;
    }

    // ---- Test 3: DynDraftKController k*(s) in {2, 3, 4, 6, 8} ----
    {
        DynDraftKController ctrl_df2(/*is_block_drafter=*/true);
        ctrl_df2.set_latency_priors(0.65, 0.0, 14.0, 1.5, 0.02);
        for (int r = 0; r < 12; ++r) ctrl_df2.observe(6, 7, 0.65, 24.5, 4096);   // high acceptance (code/JSON)
        const int k_high = ctrl_df2.choose_k(4096, 8);

        DynDraftKController ctrl_low(/*is_block_drafter=*/false);
        ctrl_low.set_latency_priors(0.35, 0.70, 10.0, 2.0, 0.05);
        for (int r = 0; r < 12; ++r) ctrl_low.observe(4, 1, 3.15, 20.0, 4096);   // low acceptance (prose)
        const int k_low = ctrl_low.choose_k(4096, 8);

        // Long context (> 512K) should shrink k* compared to short context at moderate acceptance
        DynDraftKController ctrl_ctx(/*is_block_drafter=*/true);
        ctrl_ctx.set_latency_priors(0.65, 0.0, 12.0, 1.0, 0.08);
        for (int r = 0; r < 10; ++r) ctrl_ctx.observe(6, 5, 0.65, 19.0, 2048);
        const int k_short_ctx = ctrl_ctx.choose_k(2048, 8);
        ctrl_ctx.reset(6);
        ctrl_ctx.set_latency_priors(0.65, 0.0, 12.0, 1.0, 0.08);
        for (int r = 0; r < 10; ++r) ctrl_ctx.observe(6, 4, 0.65, 320.0, 524288);
        const int k_long_ctx = ctrl_ctx.choose_k(524288, 8);

        if (k_high < 6 || k_low > 3 || k_long_ctx > k_short_ctx) {
            std::snprintf(buf, sizeof(buf), "specmoeoff_selftest: FAIL DynDraftKController (k_high=%d k_low=%d k_short=%d k_long=%d)",
                          k_high, k_low, k_short_ctx, k_long_ctx);
            report = buf;
            return false;
        }
        std::snprintf(buf, sizeof(buf), "[PASS] DynDraftKController k*(s): high_acc=%d low_acc=%d short_ctx=%d long_ctx(512K)=%d\n",
                      k_high, k_low, k_short_ctx, k_long_ctx);
        log += buf;
    }

    report = log;
    return true;
}

}  // namespace strata::q4lite::specmoeoff
