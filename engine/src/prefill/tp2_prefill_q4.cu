// src/prefill/tp2_prefill_q4.cu - Cleanroom 2-GPU Tensor-Parallel (TP=2) prompt prefill for q4_lite.
// Compiled and linked ONLY when STRATA_Q4_LITE is active on CUDA (zero impact on flash_next or other engines).
#include "strata/prefill/tp2_prefill_q4.hpp"

#include "strata/core/layer.hpp"
#include "strata/core/native_dense.hpp"
#include "strata/core/native_head.hpp"
#if defined(STRATA_HAVE_Q4S)
#include "strata/core/q4s_header.hpp"
#include "strata/kernels/q4s_expert.hpp"
#endif
#include "strata/kernels/cpu/expert_layout.hpp"
#include "strata/kernels/dflash2.hpp"
#include "strata/kernels/fused_gr.hpp"
#include "strata/kernels/gdn_pairing.hpp"
#include "strata/kernels/i8_expert_rule.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/kv_q4.hpp"
#include "strata/kernels/kv_q8.hpp"
#include "strata/kernels/kv_stream.hpp"
#include "strata/kernels/native_qsa_indexer.hpp"
#include "strata/kernels/ngram.hpp"
#include "strata/kernels/ple.hpp"
#include "strata/kernels/qsa.hpp"
#include "strata/kernels/qsa_decode_attn.hpp"
#include "strata/kernels/qsa_prompt_attn.hpp"
#include "strata/kernels/qsa_select.hpp"
#include "strata/kernels/rope_scaling.hpp"
#include "strata/kernels/verify_kernels.hpp"
#include "strata/prefill/gemm.hpp"
#include "strata/prefill/i8_group.hpp"
#include "strata/prefill/kernels.hpp"
#if defined(STRATA_PREFILL_FUSED)
#include "strata/prefill/moe_fused.hpp"
#include "strata/prefill/moe_fused_iq.hpp"
#endif

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <numeric>
#include <vector>

namespace strata::prefill {

namespace {

bool tp2_prefill_i8_enabled() noexcept {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_TP2_PREFILL_I8");
        if (v == nullptr || v[0] == '\0' || v[0] == '0') return false;
        return strata::kernels::i8_switch_parse(std::getenv("STRATA_EXPERT_I8")) != 0;
    }();
    return on;
}

using Clock = std::chrono::steady_clock;

inline double ms_since(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

struct ScopedCudaDev {
    int prev = -1;
    explicit ScopedCudaDev(int d) {
        (void) cudaGetDevice(&prev);
        if (d >= 0 && d != prev) (void) cudaSetDevice(d);
    }
    ~ScopedCudaDev() {
        if (prev >= 0) (void) cudaSetDevice(prev);
    }
};

__device__ __forceinline__ float tp2_sigm(float x) { return 1.0f / (1.0f + __expf(-x)); }
__device__ __forceinline__ uint16_t tp2_f16(float x) { return __half_as_ushort(__float2half_rn(x)); }
__device__ __forceinline__ uint16_t tp2_bf16(float x) { return __bfloat16_as_ushort(__float2bfloat16_rn(x)); }

__device__ __forceinline__ float tp2_warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

// ---- TP=2 sharded GDN kernels (HK=8, HV=16, S=128, C=4096) ----

__global__ void tp2_gdn_gates_kernel(const float* __restrict__ ab, const float* __restrict__ dt,
                                     const float* __restrict__ ssm_a, float* __restrict__ gate,
                                     float* __restrict__ beta, int64_t T, int HV) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= T * HV) return;
    const int64_t t = i / HV;
    const int h = (int) (i % HV);
    const float v = ab[t * 2 * HV + h] + dt[h];
    gate[i] = (v > 20.0f ? v : log1pf(__expf(v))) * ssm_a[h];
    beta[i] = tp2_sigm(ab[t * 2 * HV + HV + h]);
}

constexpr int kTp2ConvTile = 64;

__global__ void tp2_gdn_conv_tiled_kernel(const float* __restrict__ hist, const float* __restrict__ qkv,
                                          const float* __restrict__ w, float* __restrict__ h,
                                          int64_t T, int C) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    const int64_t t0 = (int64_t) blockIdx.y * kTp2ConvTile;
    if (t0 >= T) return;
    const int64_t t1 = t0 + kTp2ConvTile < T ? t0 + kTp2ConvTile : T;
    auto input = [&](int64_t t) -> float { return t >= 0 ? qkv[t * C + c] : hist[c * 3 + (int) (t + 3)]; };
    float v0 = input(t0 - 3), v1 = input(t0 - 2), v2 = input(t0 - 1);
    const float w0 = w[c * 4], w1 = w[c * 4 + 1], w2 = w[c * 4 + 2], w3 = w[c * 4 + 3];
    for (int64_t t = t0; t < t1; ++t) {
        const float x = qkv[t * C + c];
        const float s = v0 * w0 + v1 * w1 + v2 * w2 + x * w3;
        h[t * C + c] = s / (1.0f + __expf(-s));
        v0 = v1; v1 = v2; v2 = x;
    }
}

__global__ void tp2_gdn_conv_hist_kernel(float* __restrict__ hist, const float* __restrict__ qkv,
                                         int64_t T, int C) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    float v[3];
    for (int k = 0; k < 3; ++k) {
        const int64_t t = T - 3 + k;
        v[k] = t >= 0 ? qkv[t * C + c] : hist[c * 3 + (int) (t + 3)];
    }
    hist[c * 3] = v[0];
    hist[c * 3 + 1] = v[1];
    hist[c * 3 + 2] = v[2];
}

__global__ void tp2_gdn_l2_kernel(float* __restrict__ h, int64_t T, int C, float eps) {
    const int64_t t = blockIdx.y;
    const int head = blockIdx.x;
    if (t >= T) return;
    float* x = h + t * C + head * 128;
    const float v = x[threadIdx.x];
    float sq = __fmaf_rn(v, v, __shfl_xor_sync(0xffffffffu, __fmul_rn(v, v), 16));
#pragma unroll
    for (int o = 8; o > 0; o >>= 1) sq = __fadd_rn(sq, __shfl_xor_sync(0xffffffffu, sq, o));
    __shared__ float part[4];
    if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = sq;
    __syncthreads();
    const float ss = part[0] + part[1] + part[2] + part[3];
    x[threadIdx.x] = v * rsqrtf(ss + eps);
}

// Column-split GDN recurrence: 4 CTAs per V-head (64 CTAs for HV=16), S=128, CB=32, RG=4, RPG=32.
__global__ void __launch_bounds__(128) tp2_gdn_rec_cols_kernel(
    float* __restrict__ state, const float* __restrict__ h, const float* __restrict__ gate,
    const float* __restrict__ beta, float* __restrict__ oc_out, int64_t T, int HK, int HV, int C) {
    constexpr int S = 128, RG = 4, RPG = 32, CB = 32, NCB = 4;
    __shared__ float sk[S], sq[S], red[RG][CB];
    const int head = blockIdx.x / NCB;
    const int cb = blockIdx.x % NCB;
    const int c = threadIdx.x;
    const int rg = threadIdx.y;
    const int tid = rg * CB + c;
    const int col = cb * CB + c;
    const int qh = STRATA_GDN_QH(head, HK, HV);
    float s[RPG];
    float* base = state + ((size_t) (rg * RPG) * HV + head) * S + col;
    const size_t rs = (size_t) HV * S;
#pragma unroll
    for (int r = 0; r < RPG; ++r) s[r] = base[r * rs];

    for (int64_t t = 0; t < T; ++t) {
        const float* ht = h + t * C;
        __syncthreads();
        sq[tid] = ht[qh * S + tid];
        sk[tid] = ht[HK * S + qh * S + tid];
        __syncthreads();
        const float g = __expf(gate[t * HV + head]);
        float kv = 0.0f;
#pragma unroll
        for (int r = 0; r < RPG; ++r) kv = fmaf(s[r], sk[rg * RPG + r], kv);
        red[rg][c] = kv;
        __syncthreads();
        const float kv_col = ((red[0][c] + red[1][c]) + red[2][c]) + red[3][c];
        const float delta = (ht[2 * HK * S + head * S + col] - g * kv_col) * beta[t * HV + head];
        float o = 0.0f;
#pragma unroll
        for (int r = 0; r < RPG; ++r) {
            s[r] = fmaf(g, s[r], sk[rg * RPG + r] * delta);
            o = fmaf(s[r], sq[rg * RPG + r], o);
        }
        __syncthreads();
        red[rg][c] = o;
        __syncthreads();
        if (rg == 0) {
            const float oc = (((red[0][c] + red[1][c]) + red[2][c]) + red[3][c]) * rsqrtf((float) S);
            oc_out[(t * HV + head) * S + col] = oc;
        }
    }
#pragma unroll
    for (int r = 0; r < RPG; ++r) base[r * rs] = s[r];
}

__global__ void tp2_gdn_out_norm_kernel(const float* __restrict__ oc, const float* __restrict__ z,
                                        const float* __restrict__ gamma, float eps,
                                        uint16_t* __restrict__ y_f16, uint16_t* __restrict__ y_bf16,
                                        int64_t T, int HV) {
    constexpr int S = 128;
    const int64_t row = (int64_t) blockIdx.y * HV + blockIdx.x;
    if (blockIdx.y >= T) return;
    const int col = threadIdx.x;
    const float v = oc[row * S + col];
    float sq = tp2_warp_sum(v * v);
    __shared__ float wsum[4];
    if ((col & 31) == 0) wsum[col >> 5] = sq;
    __syncthreads();
    const float ss = wsum[0] + wsum[1] + wsum[2] + wsum[3];
    const float out = v * rsqrtf(ss / (float) S + eps) * gamma[col] * tp2_sigm(z[row * S + col]);
    y_f16[row * S + col] = tp2_f16(out);
    if (y_bf16) y_bf16[row * S + col] = tp2_bf16(out);
}

// ---- TP=2 QSA output gate (parameterized on NH=8, HD=256) ----

__global__ void tp2_qsa_gate_kernel(const float* __restrict__ attn, const float* __restrict__ q_full,
                                    uint16_t* __restrict__ out_f16, uint16_t* __restrict__ out_bf16,
                                    int64_t T, int NH, int HD) {
    const int64_t total = T * NH * HD;
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const int d = (int) (i % HD);
    const int64_t th = i / HD;
    const float gate = q_full[th * 2 * HD + HD + d];
    const float v = attn[i] * tp2_sigm(gate);
    out_f16[i] = tp2_f16(v);
    if (out_bf16) out_bf16[i] = tp2_bf16(v);
}

// ---- TP=2 SwiGLU pair (FP32 gate + up -> FP16 + BF16, optional NVFP4 scales) ----

__global__ void tp2_swiglu_pair_kernel(const float* __restrict__ g, const float* __restrict__ u,
                                       uint16_t* __restrict__ out_f16, uint16_t* __restrict__ out_bf16,
                                       int64_t n, const float* __restrict__ nvfp4_tail) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float sg = nvfp4_tail ? nvfp4_tail[0] : 1.0f;
    const float su = nvfp4_tail ? nvfp4_tail[1] : 1.0f;
    const float gv = g[i] * sg;
    const float uv = u[i] * su;
    const float v = (gv / (1.0f + __expf(-gv))) * uv;
    out_f16[i] = tp2_f16(v);
    if (out_bf16) out_bf16[i] = tp2_bf16(v);
}

__global__ void tp2_scale_rows_kernel(float* __restrict__ data, int64_t n, const float* __restrict__ nvfp4_tail) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    data[i] *= nvfp4_tail[2];
}

__global__ void tp2_f16_to_bf16_kernel(const uint16_t* __restrict__ src_f16, uint16_t* __restrict__ dst_bf16,
                                       int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    dst_bf16[i] = tp2_bf16(__half2float(__ushort_as_half(src_f16[i])));
}

// ---- Deterministic atomic-free MoE routed expert gather-add ----
// 1 CTA per token, 256 threads walking d in [0, N).
__global__ void tp2_gather_weighted_add_kernel(float* __restrict__ bo, const float* __restrict__ Dm,
                                               const int32_t* __restrict__ tok_off,
                                               const int32_t* __restrict__ tok_row,
                                               const float* __restrict__ tok_w,
                                               int64_t T, int N) {
    const int64_t t = blockIdx.x;
    if (t >= T) return;
    const int j0 = tok_off[t];
    const int j1 = tok_off[t + 1];
    if (j0 >= j1) return;
    float* dst = bo + t * N;
    for (int d = threadIdx.x; d < N; d += blockDim.x) {
        float acc = dst[d];
        for (int j = j0; j < j1; ++j) {
            acc = fmaf(tok_w[j], Dm[(int64_t) tok_row[j] * N + d], acc);
        }
        dst[d] = acc;
    }
}

// Helper: project through either native GGUF weight or BF16 weight (handles Q8 HC / STRATA_HC_REQ8 too).
bool tp2_proj(Gemm& gm, const core::WeightRef* w, const uint16_t* x_f16, const uint16_t* x_bf16,
              float* y, int64_t T, const char* name, std::string& err, int64_t ldy = 0,
              void* stream = nullptr, uint16_t* hc_req8_scratch = nullptr, int64_t hc_req8_cap = 0) {
    if (!w) {
        err = std::string("tp2_prefill: missing weight ") + name;
        return false;
    }
    if (w->native_data != nullptr) {
        gm.native(x_f16, w->native_type, w->native_data, y, T, w->ne1, w->ne0, ldy, 0.0f, 0, x_bf16);
        return true;
    }
    if (w->kind == core::WeightKind::Bf16InF32 && w->data != nullptr) {
        const uint16_t* wb = (const uint16_t*) w->data;
        const bool transient = (w->hc_q8 != nullptr || w->q8_scale != nullptr);
        if (w->q8_scale != nullptr) {
            if (!hc_req8_scratch || w->elements > hc_req8_cap) {
                err = std::string("tp2_prefill: hc_req8 scratch too small for ") + name;
                return false;
            }
            strata::kernels::hc_q8_to_bf16(w->data, w->q8_scale, hc_req8_scratch, (long long) w->elements, stream);
            wb = hc_req8_scratch;
        }
        if (transient) gm.set_bf16_nocache(true);
        gm.bf16(x_bf16, wb, y, T, w->ne1 > 0 ? w->ne1 : 1, w->ne0, ldy);
        if (transient) gm.set_bf16_nocache(false);
        return true;
    }
    err = std::string("tp2_prefill: unsupported weight format for ") + name;
    return false;
}

}  // namespace

struct Tp2PrefillQ4::Impl {
    int rank = -1;
    int device = -1;
    core::Tp2Comm* comm = nullptr;
    const core::WeightTable* wt = nullptr;
    core::ModelGeometry g{};
    core::SessionState* ss = nullptr;
    core::ExpertSource* src = nullptr;
    std::mutex* src_mutex = nullptr;
    const core::ExpertCache* cache = nullptr;
    const int32_t* host_res = nullptr;
    const int32_t* peer_host_res = nullptr;
    cudaStream_t cs = nullptr;
    Gemm gemm;

    int64_t T_max = 0;
    int64_t max_blocks = 0;
    int64_t cap = 0;
    int64_t sel_batch = 64;
    int64_t attn_batch = 32;
    int64_t max_blob = 0;
    int stg_slots = 16;

    // Device buffers (tracked in owned_dev for clean release)
    std::vector<void*> owned_dev;
    std::vector<void*> owned_host;

    int32_t* tok_dev = nullptr;
    float* emb = nullptr;         // [T, N]
    float* R = nullptr;           // [T, D]
    float* grs = nullptr;         // [T, HC]
    uint16_t* xn16 = nullptr;     // [T, D]
    float* lo = nullptr;          // [T, LR]
    uint16_t* lo16 = nullptr;     // [T, LR]
    float* gated = nullptr;       // [T, D]
    float* inj = nullptr;         // [T, HC]
    float* mixed = nullptr;       // [T, N]
    uint16_t* mixed_bf = nullptr; // [T, N]
    uint16_t* mixed_h = nullptr;  // [T, N]
    float* bo = nullptr;          // [T, N]
    uint16_t* hc_req8_buf = nullptr; // [D * LR]
    int64_t hc_req8_cap = 0;

    // GDN scratch (sharded: C=4096, ZV=2048, HV=16)
    float* qkv = nullptr;         // [T, C]
    float* hbuf = nullptr;        // [T, C]
    float* z = nullptr;           // [T, ZV]
    float* ab = nullptr;          // [T, 2*HV]
    float* gate = nullptr;        // [T, HV]
    float* beta = nullptr;        // [T, HV]
    float* oc = nullptr;          // [T, ZV]
    uint16_t* y_h = nullptr;      // [T, ZV]
    uint16_t* y_bf = nullptr;     // [T, ZV]

    // QSA scratch (sharded: NH=8, NKV=1, HD=256)
    float* Qf = nullptr;          // [T, NH*2*HD]
    float* q = nullptr;           // [T, NH*HD]
    float* Kc = nullptr;          // [T, NKV*HD]
    float* Vc = nullptr;          // [T, NKV*HD]
    float* idx_raw = nullptr;     // [T, 128]
    float* q_idx = nullptr;       // [T, 512]
    int32_t* steps_dev = nullptr; // [T, 4]
    float* sel_scores = nullptr;  // [sel_batch, max_blocks]
    int32_t* sel_ids = nullptr;   // [T, cap]
    float* attn = nullptr;        // [T, NH*HD]
    float* attn_scratch = nullptr;
    uint16_t* attn_h = nullptr;   // [T, NH*HD]
    uint16_t* attn_bf = nullptr;  // [T, NH*HD]

    // MoE scratch
    float* logits = nullptr;      // [T, NE]
    int32_t* ids_dev = nullptr;   // [T, KU]
    float* w_dev = nullptr;       // [T, KU]
    float* sgate = nullptr;       // [T, FF_SH]
    float* sup = nullptr;         // [T, FF_SH]
    uint16_t* sh_h = nullptr;     // [T, FF_SH]
    uint16_t* sh_bf = nullptr;    // [T, FF_SH]
    float* shared = nullptr;      // [T, N]
    float* sg = nullptr;          // [T]

    // Routed expert scratch
    float* Dm = nullptr;          // [T*KU, N]
    float* xr_f32 = nullptr;      // [T, N] (Q4S FWHT / Hadamard)
    uint16_t* xr_h = nullptr;     // [T, N]
    uint16_t* xr_bf = nullptr;    // [T, N]
    uint16_t* x_e_h = nullptr;    // [T, N] (per-expert gathered rows for GGUF)
    uint16_t* x_e_bf = nullptr;   // [T, N]
    float* gu_g = nullptr;        // [T, FF_R]
    float* gu_u = nullptr;        // [T, FF_R]
    float* gu_inter = nullptr;    // [T, 2 * FF_R] interleaved gate/up output for iq_dequant_gu_f16 path
    uint16_t* dq_gu = nullptr;    // [2 * FF_R, N] FP16 dequantized gate+up weights (supports all quant types incl. Q2_K/IQ*)
    uint16_t* dq_d = nullptr;     // [N, FF_R] FP16 dequantized down weights
    uint16_t* h_e_h = nullptr;    // [T, FF_R]
    uint16_t* h_e_bf = nullptr;   // [T, FF_R]
#if defined(STRATA_PREFILL_FUSED)
    uint8_t* fz_xa = nullptr;     // fused::act_bytes(T, N)
    uint8_t* fz_ha = nullptr;     // fused::act_bytes(T * KU, FF_R)
    uint8_t* fz_scratch = nullptr; // fused::group_bytes(T * KU, NE)
    int32_t* fz_bounds_dev = nullptr; // [NE + 1]
    int32_t* h_fz_bounds = nullptr;   // [NE + 1]
    size_t fz_ha_bytes = 0;
#endif
    int32_t* ent_tok_dev = nullptr; // [T*KU]
    int32_t* tok_off_dev = nullptr; // [T+1]
    int32_t* tok_row_dev = nullptr; // [T*KU]
    float* tok_w_dev = nullptr;     // [T*KU]
    uint8_t* stg_dev = nullptr;     // [stg_slots * max_blob]
    void* q4s_scratch = nullptr;
    float* ple_norm = nullptr;      // [D]

    // Opt-in grouped INT8 DP4A GGUF routed-expert scratch (STRATA_TP2_PREFILL_I8=1)
    bool i8_enabled = false;
    uint8_t* i8_rec = nullptr;          // [i8grp::kRecBytes]
    int32_t* i8_ids_identity = nullptr; // [T*KU] = 0..T*KU-1
    uint8_t* i8_xq = nullptr;           // [T * (N/32) * 36]
    float* i8_gu_scratch = nullptr;     // [T*KU * 2 * FF_R]
    size_t i8_gu_bytes = 0;
    int64_t i8_gu_row_floats = 0;

    // Pinned host staging
    int32_t* h_tok = nullptr;
    int32_t* h_steps = nullptr;
    int32_t* h_ids = nullptr;
    float* h_w = nullptr;
    int32_t* h_ent_tok = nullptr;
    int32_t* h_tok_off = nullptr;
    int32_t* h_tok_row = nullptr;
    float* h_tok_w = nullptr;
    uint8_t* h_stg = nullptr;       // [stg_slots * max_blob]
    float* h_emb_row = nullptr;     // [N]

    // Hadamard sign vectors resolved on this device
    std::vector<const float*> had_sx;
    std::vector<const float*> had_sh;

    template <typename T>
    bool alloc_dev(T*& ptr, size_t count, std::string& err, const char* what) {
        ptr = nullptr;
        if (count == 0) return true;
        void* p = nullptr;
        cudaError_t e = cudaMalloc(&p, count * sizeof(T));
        if (e != cudaSuccess) {
            err = std::string("tp2_prefill: cudaMalloc ") + what + " (" +
                  std::to_string((count * sizeof(T)) >> 20) + " MiB): " + cudaGetErrorString(e);
            return false;
        }
        owned_dev.push_back(p);
        ptr = static_cast<T*>(p);
        return true;
    }

    template <typename T>
    bool alloc_host(T*& ptr, size_t count, std::string& err, const char* what) {
        ptr = nullptr;
        if (count == 0) return true;
        void* p = nullptr;
        cudaError_t e = cudaHostAlloc(&p, count * sizeof(T), cudaHostAllocPortable);
        if (e != cudaSuccess) {
            err = std::string("tp2_prefill: cudaHostAlloc ") + what + ": " + cudaGetErrorString(e);
            return false;
        }
        owned_host.push_back(p);
        ptr = static_cast<T*>(p);
        return true;
    }

    void free_all() {
        if (device >= 0) {
            ScopedCudaDev guard(device);
            for (void* p : owned_dev) if (p) (void) cudaFree(p);
            for (void* p : owned_host) if (p) (void) cudaFreeHost(p);
        }
        owned_dev.clear();
        owned_host.clear();
        tok_dev = nullptr; emb = nullptr; R = nullptr;
    }
};

Tp2PrefillQ4::Tp2PrefillQ4() = default;
Tp2PrefillQ4::~Tp2PrefillQ4() { release(); }

void Tp2PrefillQ4::clear_taps() {
    tap_layers_.clear();
    tap_first_ = 0;
    tap_cap_ = 0;
    tap_block_ = false;
    if (tap_dev_ && p_ && p_->device >= 0) {
        ScopedCudaDev guard(p_->device);
        (void) cudaFree(tap_dev_);
    }
    tap_dev_ = nullptr;
    tap_dev_floats_ = 0;
}

void Tp2PrefillQ4::set_taps(const std::vector<int>& layers, int64_t first_pos, int64_t cap_rows, bool block_input) {
    tap_layers_ = layers;
    tap_first_ = first_pos;
    tap_cap_ = cap_rows;
    tap_block_ = block_input;
}

bool Tp2PrefillQ4::ensure_taps(std::string& err) {
    if (tap_layers_.empty() || tap_cap_ <= 0 || !p_) return true;
    const int64_t need = tap_cap_ * (int64_t) tap_layers_.size() * p_->g.n_embd;
    if (tap_dev_ && tap_dev_floats_ >= need) return true;
    ScopedCudaDev guard(p_->device);
    if (tap_dev_) {
        (void) cudaFree(tap_dev_);
        tap_dev_ = nullptr;
        tap_dev_floats_ = 0;
    }
    cudaError_t e = cudaMalloc((void**) &tap_dev_, (size_t) need * sizeof(float));
    if (e != cudaSuccess) {
        err = std::string("tp2_prefill: tap buffer cudaMalloc: ") + cudaGetErrorString(e);
        return false;
    }
    tap_dev_floats_ = need;
    return true;
}

bool Tp2PrefillQ4::reserve_taps(const std::vector<int>& layers, int64_t cap_rows, int64_t n_embd,
                                std::string& err, bool block_input) {
    (void) n_embd;
    tap_layers_ = layers;
    tap_cap_ = cap_rows;
    tap_block_ = block_input;
    return ensure_taps(err);
}

void Tp2PrefillQ4::release() {
    clear_taps();
    if (p_) {
        p_->free_all();
        p_.reset();
    }
    max_chunk_ = 0;
}

bool Tp2PrefillQ4::init(int rank, int device, core::Tp2Comm* comm, const core::WeightTable& wt,
                        const core::ModelGeometry& g_local, core::SessionState& ss,
                        core::ExpertSource* src, std::mutex* src_mutex,
                        const core::ExpertCache* cache, const int32_t* host_res, const int32_t* peer_host_res,
                        int64_t max_chunk, void* stream, std::string& err) {
    release();
    if (!comm || !comm->active() || (rank != 0 && rank != 1) || max_chunk <= 0) {
        err = "tp2_prefill: invalid init arguments";
        return false;
    }
    ScopedCudaDev guard(device);
    p_ = std::make_unique<Impl>();
    auto& m = *p_;
    m.rank = rank;
    m.device = device;
    m.comm = comm;
    m.wt = &wt;
    m.g = g_local;
    m.ss = &ss;
    m.src = src;
    m.src_mutex = src_mutex;
    m.cache = cache;
    m.host_res = host_res;
    m.peer_host_res = peer_host_res;
    m.cs = reinterpret_cast<cudaStream_t>(stream);
    m.T_max = max_chunk;
    max_chunk_ = max_chunk;

    const int64_t T = max_chunk;
    const int64_t N = g_local.n_embd;
    const int64_t HC = g_local.hc;
    const int64_t D = g_local.hc_dim();
    const int64_t LR = g_local.hc_lr;
    const int64_t C = g_local.ssm_conv_channels;
    const int64_t ZV = g_local.ssm_value_dim;
    const int64_t HV = g_local.ssm_v_heads;
    const int64_t NH = g_local.n_head;
    const int64_t NKV = g_local.n_head_kv;
    const int64_t HD = g_local.head_dim;
    const int64_t NE = g_local.n_expert;
    const int64_t KU = g_local.n_expert_used;
    const int64_t FF_R = g_local.n_ff;
    const int64_t FF_SH = g_local.n_ff_shexp;

    auto s = strata::kernels::qsa_real_shapes();
    s.n_head = NH;
    s.n_head_kv = NKV;
    m.cap = strata::kernels::qsa_selection_width(ss.max_cells, s);
    m.max_blocks = ss.max_cells / s.idx_block + 2;
    m.sel_batch = std::min<int64_t>(T, 256);
    m.attn_batch = std::min<int64_t>(T, 128);

    // Largest dequant scratch needed by Gemm::native: attn_q (4096*2048) or attn_qkv (4096*2048) = 8M elems = 16 MiB
    const int64_t gemm_scratch = std::max<int64_t>({C * N, NH * 2 * HD * N, FF_R * N, N * FF_R});
    if (!m.gemm.init(stream, gemm_scratch, err)) {
        release();
        return false;
    }

    const auto& lay = strata::kernels::cpu::expert_layout();
    m.max_blob = (int64_t) std::max<uint64_t>(lay.max_blob, 256u);
    m.stg_slots = (m.src != nullptr) ? 16 : 0;
    m.i8_enabled = tp2_prefill_i8_enabled() && (N % 32 == 0) && (FF_R % 32 == 0);
    m.i8_gu_row_floats = 2 * FF_R;
    m.i8_gu_bytes = (size_t) (T * KU) * (size_t) m.i8_gu_row_floats * sizeof(float);

    // Resolve Hadamard sign vectors on this device if present.
    m.had_sx.assign((size_t) g_local.n_layers, nullptr);
    m.had_sh.assign((size_t) g_local.n_layers, nullptr);
    if (lay.native) {
        for (int64_t l = 0; l < g_local.n_layers && l < (int64_t) lay.fmt.size(); ++l) {
            if (lay.fmt[(size_t) l].had_gu && lay.fmt[(size_t) l].gu_signs) {
                m.had_sx[(size_t) l] = strata::kernels::hadamard_device_signs(lay.fmt[(size_t) l].gu_signs, (int) N);
            }
            if (lay.fmt[(size_t) l].had_d && lay.fmt[(size_t) l].d_signs) {
                m.had_sh[(size_t) l] = strata::kernels::hadamard_device_signs(lay.fmt[(size_t) l].d_signs, (int) FF_R);
            }
        }
    }

#if defined(STRATA_HAVE_Q4S)
    if (lay.sk) {
        if (!strata::kernels::q4s_init(device)) {
            err = "tp2_prefill: q4s_init failed";
            release();
            return false;
        }
        const size_t q4s_bytes = strata::kernels::q4s_expert_scratch_bytes(T * KU, FF_R);
        void* qs = nullptr;
        cudaError_t qe = cudaMalloc(&qs, q4s_bytes);
        if (qe != cudaSuccess) {
            err = std::string("tp2_prefill: q4s scratch cudaMalloc: ") + cudaGetErrorString(qe);
            release();
            return false;
        }
        m.owned_dev.push_back(qs);
        m.q4s_scratch = qs;
    }
#endif

    m.hc_req8_cap = D * LR;
    const uint64_t attn_sc_floats = (uint64_t) m.attn_batch *
                                    strata::kernels::qsa_decode_attn_scratch_floats(m.cap, s);

    bool ok =
        m.alloc_dev(m.tok_dev, (size_t) T, err, "tok_dev") &&
        m.alloc_dev(m.emb, (size_t) (T * N), err, "emb") &&
        m.alloc_dev(m.R, (size_t) (T * D), err, "R") &&
        m.alloc_dev(m.grs, (size_t) (T * HC), err, "grs") &&
        m.alloc_dev(m.xn16, (size_t) (T * D), err, "xn16") &&
        m.alloc_dev(m.lo, (size_t) (T * LR), err, "lo") &&
        m.alloc_dev(m.lo16, (size_t) (T * LR), err, "lo16") &&
        m.alloc_dev(m.gated, (size_t) (T * D), err, "gated") &&
        m.alloc_dev(m.inj, (size_t) (T * HC), err, "inj") &&
        m.alloc_dev(m.mixed, (size_t) (T * N), err, "mixed") &&
        m.alloc_dev(m.mixed_bf, (size_t) (T * N), err, "mixed_bf") &&
        m.alloc_dev(m.mixed_h, (size_t) (T * N), err, "mixed_h") &&
        m.alloc_dev(m.bo, (size_t) (T * N), err, "bo") &&
        m.alloc_dev(m.hc_req8_buf, (size_t) m.hc_req8_cap, err, "hc_req8_buf") &&
        m.alloc_dev(m.qkv, (size_t) (T * C), err, "qkv") &&
        m.alloc_dev(m.hbuf, (size_t) (T * C), err, "hbuf") &&
        m.alloc_dev(m.z, (size_t) (T * ZV), err, "z") &&
        m.alloc_dev(m.ab, (size_t) (T * 2 * HV), err, "ab") &&
        m.alloc_dev(m.gate, (size_t) (T * HV), err, "gate") &&
        m.alloc_dev(m.beta, (size_t) (T * HV), err, "beta") &&
        m.alloc_dev(m.oc, (size_t) (T * ZV), err, "oc") &&
        m.alloc_dev(m.y_h, (size_t) (T * ZV), err, "y_h") &&
        m.alloc_dev(m.y_bf, (size_t) (T * ZV), err, "y_bf") &&
        m.alloc_dev(m.Qf, (size_t) (T * NH * 2 * HD), err, "Qf") &&
        m.alloc_dev(m.q, (size_t) (T * NH * HD), err, "q") &&
        m.alloc_dev(m.Kc, (size_t) (T * NKV * HD), err, "Kc") &&
        m.alloc_dev(m.Vc, (size_t) (T * NKV * HD), err, "Vc") &&
        m.alloc_dev(m.idx_raw, (size_t) (T * s.idx_dim), err, "idx_raw") &&
        m.alloc_dev(m.q_idx, (size_t) (T * s.idx_n_head * s.idx_dim), err, "q_idx") &&
        m.alloc_dev(m.steps_dev, (size_t) (T * strata::kernels::kStepCount), err, "steps_dev") &&
        m.alloc_dev(m.sel_scores, (size_t) (m.sel_batch * m.max_blocks), err, "sel_scores") &&
        m.alloc_dev(m.sel_ids, (size_t) (T * m.cap), err, "sel_ids") &&
        m.alloc_dev(m.attn, (size_t) (T * NH * HD), err, "attn") &&
        m.alloc_dev(m.attn_scratch, (size_t) attn_sc_floats, err, "attn_scratch") &&
        m.alloc_dev(m.attn_h, (size_t) (T * NH * HD), err, "attn_h") &&
        m.alloc_dev(m.attn_bf, (size_t) (T * NH * HD), err, "attn_bf") &&
        m.alloc_dev(m.logits, (size_t) (T * NE), err, "logits") &&
        m.alloc_dev(m.ids_dev, (size_t) (T * KU), err, "ids_dev") &&
        m.alloc_dev(m.w_dev, (size_t) (T * KU), err, "w_dev") &&
        m.alloc_dev(m.sgate, (size_t) (T * FF_SH), err, "sgate") &&
        m.alloc_dev(m.sup, (size_t) (T * FF_SH), err, "sup") &&
        m.alloc_dev(m.sh_h, (size_t) (T * FF_SH), err, "sh_h") &&
        m.alloc_dev(m.sh_bf, (size_t) (T * FF_SH), err, "sh_bf") &&
        m.alloc_dev(m.shared, (size_t) (T * N), err, "shared") &&
        m.alloc_dev(m.sg, (size_t) T, err, "sg") &&
        m.alloc_dev(m.Dm, (size_t) (T * KU * N), err, "Dm") &&
        m.alloc_dev(m.xr_f32, (size_t) (T * N), err, "xr_f32") &&
        m.alloc_dev(m.xr_h, (size_t) (T * N), err, "xr_h") &&
        m.alloc_dev(m.xr_bf, (size_t) (T * N), err, "xr_bf") &&
        m.alloc_dev(m.x_e_h, (size_t) (T * N), err, "x_e_h") &&
        m.alloc_dev(m.x_e_bf, (size_t) (T * N), err, "x_e_bf") &&
        m.alloc_dev(m.gu_g, (size_t) (T * FF_R), err, "gu_g") &&
        m.alloc_dev(m.gu_u, (size_t) (T * FF_R), err, "gu_u") &&
        m.alloc_dev(m.gu_inter, (size_t) (T * 2 * FF_R), err, "gu_inter") &&
        m.alloc_dev(m.dq_gu, (size_t) (2 * FF_R * N), err, "dq_gu") &&
        m.alloc_dev(m.dq_d, (size_t) (N * FF_R), err, "dq_d") &&
        m.alloc_dev(m.h_e_h, (size_t) (T * FF_R), err, "h_e_h") &&
        m.alloc_dev(m.h_e_bf, (size_t) (T * FF_R), err, "h_e_bf") &&
#if defined(STRATA_PREFILL_FUSED)
        m.alloc_dev(m.fz_xa, fused::act_bytes(T, N), err, "fz_xa") &&
        m.alloc_dev(m.fz_ha, (m.fz_ha_bytes = fused::act_bytes(T * KU, FF_R)), err, "fz_ha") &&
        m.alloc_dev(m.fz_scratch, fused::group_bytes(T * KU, (int) NE), err, "fz_scratch") &&
        m.alloc_dev(m.fz_bounds_dev, (size_t) (NE + 1), err, "fz_bounds_dev") &&
        m.alloc_host(m.h_fz_bounds, (size_t) (NE + 1), err, "h_fz_bounds") &&
#endif
        m.alloc_dev(m.ent_tok_dev, (size_t) (T * KU), err, "ent_tok_dev") &&
        m.alloc_dev(m.tok_off_dev, (size_t) (T + 1), err, "tok_off_dev") &&
        m.alloc_dev(m.tok_row_dev, (size_t) (T * KU), err, "tok_row_dev") &&
        m.alloc_dev(m.tok_w_dev, (size_t) (T * KU), err, "tok_w_dev") &&
        m.alloc_dev(m.ple_norm, (size_t) D, err, "ple_norm") &&
        (!m.i8_enabled || m.alloc_dev(m.i8_rec, strata::prefill::i8grp::kRecBytes, err, "i8_rec")) &&
        (!m.i8_enabled || m.alloc_dev(m.i8_ids_identity, (size_t) (T * KU), err, "i8_ids_identity")) &&
        (!m.i8_enabled || m.alloc_dev(m.i8_xq, (size_t) T * (size_t) (N / 32) * 36u, err, "i8_xq")) &&
        (!m.i8_enabled || m.alloc_dev(m.i8_gu_scratch, (size_t) (T * KU) * (size_t) m.i8_gu_row_floats, err, "i8_gu_scratch")) &&
        (m.stg_slots == 0 || m.alloc_dev(m.stg_dev, (size_t) m.stg_slots * (size_t) m.max_blob, err, "stg_dev")) &&
        m.alloc_host(m.h_tok, (size_t) T, err, "h_tok") &&
        m.alloc_host(m.h_steps, (size_t) (T * strata::kernels::kStepCount), err, "h_steps") &&
        m.alloc_host(m.h_ids, (size_t) (T * KU), err, "h_ids") &&
        m.alloc_host(m.h_w, (size_t) (T * KU), err, "h_w") &&
        m.alloc_host(m.h_ent_tok, (size_t) (T * KU), err, "h_ent_tok") &&
        m.alloc_host(m.h_tok_off, (size_t) (T + 1), err, "h_tok_off") &&
        m.alloc_host(m.h_tok_row, (size_t) (T * KU), err, "h_tok_row") &&
        m.alloc_host(m.h_tok_w, (size_t) (T * KU), err, "h_tok_w") &&
        (m.stg_slots == 0 || m.alloc_host(m.h_stg, (size_t) m.stg_slots * (size_t) m.max_blob, err, "h_stg")) &&
        m.alloc_host(m.h_emb_row, (size_t) N, err, "h_emb_row");

    if (!ok) {
        release();
        return false;
    }
    if (m.i8_enabled) {
        std::vector<int32_t> id_h((size_t) (T * KU));
        std::iota(id_h.begin(), id_h.end(), 0);
        if (cudaMemcpy(m.i8_ids_identity, id_h.data(), id_h.size() * sizeof(int32_t),
                       cudaMemcpyHostToDevice) != cudaSuccess) {
            err = "tp2_prefill: upload i8_ids_identity failed";
            release();
            return false;
        }
        if (m.rank == 0) {
            std::fprintf(stderr,
                         "[strata-tp2] STRATA_TP2_PREFILL_I8=1: grouped INT8 DP4A GGUF prefill experts armed "
                         "(scratch %.1f MiB/rank)\n",
                         (double) (m.i8_gu_bytes + (size_t) T * (size_t) (N / 32) * 36u) / (1024.0 * 1024.0));
        }
    }
    return true;
}

bool Tp2PrefillQ4::run_chunk_rank(const int64_t* tokens, int64_t c0, int64_t T, int64_t p0, std::string& err) {
    auto& m = *p_;
    ScopedCudaDev guard(m.device);
    const auto t_chunk0 = Clock::now();

    const core::ModelGeometry& g = m.g;
    core::SessionState& ss = *m.ss;
    const core::WeightTable& wt = *m.wt;
    const int64_t N = g.n_embd;
    const int64_t HC = g.hc;
    const int64_t D = g.hc_dim();
    const int64_t LR = g.hc_lr;
    const float EPS = (float) g.rms_eps;
    const int64_t HK = g.ssm_k_heads;
    const int64_t HV = g.ssm_v_heads;
    const int64_t C = g.ssm_conv_channels;
    const int64_t ZV = g.ssm_value_dim;
    const int64_t NH = g.n_head;
    const int64_t NKV = g.n_head_kv;
    const int64_t HD = g.head_dim;
    const int64_t QW = NH * HD;
    const int64_t KvW = NKV * HD;
    const int64_t NE = g.n_expert;
    const int64_t KU = g.n_expert_used;
    const int64_t FF_R = g.n_ff;
    const int64_t FF_SH = g.n_ff_shexp;
    auto s = strata::kernels::qsa_real_shapes();
    s.n_head = NH;
    s.n_head_kv = NKV;
    const int64_t IdxQW = s.idx_n_head * s.idx_dim;
    const int64_t gdn_floats = (int64_t) g.ssm_state_size * HV * g.ssm_state_size + C * (g.ssm_d_conv - 1);

    // 1. Embeddings on Rank 0 -> broadcast via bulk AllReduce (Rank 1 zeroes emb) so Vision embd_rows and
    //    STRATA_EMBED_VRAM both work seamlessly across both GPUs with bit-identical initial residual!
    if (m.rank == 0) {
        bool batched = true;
        const core::NativeEmbed* nemb = core::native_embed();
        const core::WeightRef* wemb = nemb ? nullptr : wt.find("token_embd.weight");
        if (!nemb && (!wemb || wemb->codebook_iq4nl || wemb->ne0 != N || wemb->group_elems <= 0 ||
                      (wemb->code_bits != 2 && wemb->code_bits != 4 && wemb->code_bits != 8))) {
            batched = false;
        }
        for (int64_t t = 0; t < T; ++t) {
            if (embd_rows && embd_rows[p0 + t]) batched = false;
            m.h_tok[t] = (int32_t) tokens[c0 + t];
        }
        if (batched) {
            if (cudaMemcpyAsync(m.tok_dev, m.h_tok, (size_t) T * sizeof(int32_t), cudaMemcpyHostToDevice, m.cs) != cudaSuccess) {
                err = "tp2_prefill: token upload failed";
                return false;
            }
            if (nemb) {
                nemb->gather_dev(m.tok_dev, T, m.emb, m.cs);
            } else {
                const auto* codes = (const uint8_t*) wemb->data;
                const auto* scales = (const float*) (codes + wemb->codes_bytes);
                const auto* offsets = wemb->has_offset ? (const float*) (codes + wemb->codes_bytes + wemb->scales_bytes)
                                                       : nullptr;
                strata::kernels::embedding_gather_dev(codes, scales, offsets, m.tok_dev, (int) T, wemb->ne0,
                                                      wemb->code_bits, wemb->code_bias, wemb->group_elems,
                                                      (uint64_t) (wemb->ne0 / (8 / wemb->code_bits)),
                                                      (uint64_t) (wemb->ne0 / wemb->group_elems), m.emb, m.cs);
            }
        } else {
            for (int64_t t = 0; t < T; ++t) {
                const float* row = embd_rows ? embd_rows[p0 + t] : nullptr;
                if (row) {
                    std::memcpy(m.h_emb_row, row, (size_t) N * sizeof(float));
                    if (cudaMemcpyAsync(m.emb + t * N, m.h_emb_row, (size_t) N * sizeof(float),
                                        cudaMemcpyHostToDevice, m.cs) != cudaSuccess ||
                        cudaStreamSynchronize(m.cs) != cudaSuccess) {
                        err = "tp2_prefill: image embedding upload failed";
                        return false;
                    }
                } else if (!core::embed_row(wt, g, tokens[c0 + t], m.emb + t * N, m.cs, err)) {
                    return false;
                }
            }
        }
    } else {
        if (cudaMemsetAsync(m.emb, 0, (size_t) T * (size_t) N * sizeof(float), m.cs) != cudaSuccess) {
            err = "tp2_prefill: rank 1 emb zero failed";
            return false;
        }
    }
    m.comm->allreduce_f32_bulk(m.rank, m.emb, (int) T, (int) N, m.cs);
    gr_broadcast(m.emb, m.R, T, m.cs);

    // Prepare QSA step table for this chunk
    for (int64_t t = 0; t < T; ++t) {
        strata::kernels::qsa_step_fill(m.h_steps + t * strata::kernels::kStepCount, p0 + t, s);
    }
    if (cudaMemcpyAsync(m.steps_dev, m.h_steps, (size_t) T * strata::kernels::kStepCount * sizeof(int32_t),
                        cudaMemcpyHostToDevice, m.cs) != cudaSuccess) {
        err = "tp2_prefill: steps upload failed";
        return false;
    }

    // DFlash-2 tap index map for this chunk (Rank 0 only)
    std::vector<int> tap_slot((size_t) g.n_layers, -1);
    int64_t tap_t0 = 0, tap_rows = 0;
    if (m.rank == 0 && !tap_layers_.empty() && on_taps && p0 + T > tap_first_) {
        if (!ensure_taps(err)) return false;
        tap_t0 = std::max<int64_t>(0, tap_first_ - p0);
        tap_rows = std::min<int64_t>(T - tap_t0, tap_cap_);
        for (size_t i = 0; i < tap_layers_.size(); ++i) {
            const int tl = tap_layers_[i];
            if (tl >= 0 && tl < (int) g.n_layers) tap_slot[(size_t) tl] = (int) i;
        }
    }

    const auto& lay = strata::kernels::cpu::expert_layout();
    const bool ple_on = ss.ple.ready();
    int64_t gdn_idx = 0;
    int64_t qsa_idx = 0;
    int i8_layers = 0;
    int i8_few_layers = 0;
    int gguf_fp16_layers = 0;
    int gguf_empty_layers = 0;

    // Reusable host buckets for routed experts
    std::vector<std::vector<std::pair<int32_t, int32_t>>> buckets((size_t) NE);
    std::vector<int32_t> tok_counts((size_t) T);

    for (int64_t l = 0; l < g.n_layers; ++l) {
        if (l == 1 && ple_on) {
            std::vector<uint32_t> ple_rows((size_t) T * (size_t) strata::kernels::PLE_N_HEADS);
            int32_t pv[2] = {ss.ple_prev[0], ss.ple_prev[1]};
            for (int64_t t = 0; t < T; ++t) {
                const int32_t tok = (int32_t) tokens[c0 + t];
                strata::kernels::ngram_rows(&tok, pv, 1, ss.ple.consts,
                                            ple_rows.data() + (size_t) t * (size_t) strata::kernels::PLE_N_HEADS);
                pv[0] = pv[1];
                pv[1] = tok;
            }
            std::vector<float> ple_embs((size_t) T * (size_t) strata::kernels::NG_N_EMBD);
            {
                static std::mutex ple_gather_mu;
                std::lock_guard<std::mutex> lk(ple_gather_mu);
                if (!ss.ple.table->gather_batch(ple_rows.data(), (size_t) T, ple_embs.data(), err)) return false;
            }
            for (int64_t t = 0; t < T; ++t) {
                if (cudaMemcpyAsync(ss.ple.emb_dev,
                                    ple_embs.data() + (size_t) t * (size_t) strata::kernels::NG_N_EMBD,
                                    (size_t) strata::kernels::NG_N_EMBD * sizeof(float),
                                    cudaMemcpyHostToDevice, m.cs) != cudaSuccess) {
                    err = "tp2_prefill: PLE H2D copy failed";
                    return false;
                }
                strata::kernels::PleOut po;
                po.normalized = m.ple_norm;
                po.result = m.R + t * D;
                strata::kernels::ple_block(ss.ple.emb_dev, m.R + t * D, ss.ple.hist, ss.ple.w, po, ss.ple.scratch, m.cs);
                strata::kernels::ple_history_advance(ss.ple.hist, m.ple_norm, m.cs);
            }
        }

        const std::string pfx = "blk." + std::to_string(l) + ".";
        auto need = [&](const char* suffix) -> const core::WeightRef* {
            const core::WeightRef* r = wt.find(pfx + suffix);
            if (!r) err = "tp2_prefill: missing tensor " + pfx + suffix;
            return r;
        };

        auto run_gr_read = [&](const char* n_norm, const char* n_down, const char* n_up, const char* n_inj) -> bool {
            const core::WeightRef* wn = need(n_norm);
            const core::WeightRef* wd = need(n_down);
            const core::WeightRef* wu = need(n_up);
            const core::WeightRef* wi = need(n_inj);
            if (!wn || !wd || !wu || !wi) return false;
            gr_norm_rs(m.R, (const float*) wn->data, EPS, m.grs, m.xn16, T, m.cs);
            core::WeightRef wd_tmp = *wd, wu_tmp = *wu;
            bool used_hc_q8 = false;
            if (wd_tmp.data == nullptr && wd_tmp.hc_q8 != nullptr) {
                wd_tmp.data = const_cast<uint16_t*>(core::NativeDense::hc_bf16_view(*wd, m.cs, 0, 0));
                wd_tmp.kind = core::WeightKind::Bf16InF32;
                used_hc_q8 = true;
            }
            if (wu_tmp.data == nullptr && wu_tmp.hc_q8 != nullptr) {
                wu_tmp.data = const_cast<uint16_t*>(core::NativeDense::hc_bf16_view(*wu, m.cs, 1, 0));
                wu_tmp.kind = core::WeightKind::Bf16InF32;
                used_hc_q8 = true;
            }
            if (!tp2_proj(m.gemm, &wd_tmp, nullptr, m.xn16, m.lo, T, n_down, err, 0, m.cs, m.hc_req8_buf, m.hc_req8_cap))
                return false;
            gr_silu(m.lo, m.lo16, T, m.cs);
            if (!tp2_proj(m.gemm, &wu_tmp, nullptr, m.lo16, m.gated, T, n_up, err, 0, m.cs, m.hc_req8_buf, m.hc_req8_cap))
                return false;
            if (!tp2_proj(m.gemm, wi, nullptr, m.xn16, m.inj, T, n_inj, err, 0, m.cs, m.hc_req8_buf, m.hc_req8_cap))
                return false;
            gr_mix_r(m.R, m.grs, (const float*) wn->data, m.gated, m.mixed, m.mixed_bf, T, m.cs, m.mixed_h);
            if (used_hc_q8) {
                core::NativeDense::hc_bf16_release(m.cs, 0, 0);
                core::NativeDense::hc_bf16_release(m.cs, 1, 0);
            }
            m.gemm.invalidate_x_cache();
            return true;
        };

        // ---- Half 0: Attention / GDN ----
        if (!run_gr_read("hc_attn_norm.weight", "hc_attn_down.weight", "hc_attn_up.weight", "hc_attn_inject.weight"))
            return false;

        if (m.rank == 0 && tap_block_ && tap_rows > 0 && tap_slot[(size_t) l] >= 0) {
            strata::kernels::df2_tap_rows(m.mixed + tap_t0 * N,
                                          tap_dev_ + (size_t) tap_slot[(size_t) l] * (size_t) N,
                                          (int64_t) tap_layers_.size() * N, N, 1, (int) tap_rows, m.cs);
        }

        if (!core::is_qsa_layer(g, l)) {
            // ---- GDN (sharded HK=8, HV=16, C=4096, ZV=2048) ----
            const core::WeightRef *wqkv = need("attn_qkv.weight"), *wg = need("attn_gate.weight"),
                                  *wo = need("ssm_out.weight"), *wa = need("ssm_alpha.weight"),
                                  *wb = need("ssm_beta.weight"), *wc = need("ssm_conv1d.weight"),
                                  *wnm = need("ssm_norm.weight"), *wdt = need("ssm_dt.bias"),
                                  *wsa = need("ssm_a");
            if (!wqkv || !wg || !wo || !wa || !wb || !wc || !wnm || !wdt || !wsa) return false;
            ss.flush_gdn_deferred_layer(gdn_idx, m.cs);
            float* state = ss.gdn_state + (size_t) (gdn_idx - ss.gdn_ord0) * (size_t) gdn_floats;
            float* conv_hist = state + (size_t) g.ssm_state_size * (size_t) HV * (size_t) g.ssm_state_size;

            if (!tp2_proj(m.gemm, wqkv, m.mixed_h, m.mixed_bf, m.qkv, T, "attn_qkv.weight", err)) return false;
            if (!tp2_proj(m.gemm, wg, m.mixed_h, m.mixed_bf, m.z, T, "attn_gate.weight", err)) return false;
            if (!tp2_proj(m.gemm, wa, m.mixed_h, m.mixed_bf, m.ab, T, "ssm_alpha.weight", err, 2 * HV)) return false;
            if (!tp2_proj(m.gemm, wb, m.mixed_h, m.mixed_bf, m.ab + HV, T, "ssm_beta.weight", err, 2 * HV)) return false;

            tp2_gdn_gates_kernel<<<(unsigned) ((T * HV + 255) / 256), 256, 0, m.cs>>>(
                m.ab, (const float*) wdt->data, (const float*) wsa->data, m.gate, m.beta, T, (int) HV);
            {
                const dim3 grid((unsigned) ((C + 255) / 256), (unsigned) ((T + kTp2ConvTile - 1) / kTp2ConvTile));
                tp2_gdn_conv_tiled_kernel<<<grid, 256, 0, m.cs>>>(conv_hist, m.qkv, (const float*) wc->data, m.hbuf, T, (int) C);
                tp2_gdn_conv_hist_kernel<<<(unsigned) ((C + 255) / 256), 256, 0, m.cs>>>(conv_hist, m.qkv, T, (int) C);
                tp2_gdn_l2_kernel<<<dim3((unsigned) (2 * HK), (unsigned) T), 128, 0, m.cs>>>(m.hbuf, T, (int) C, EPS);
            }
            tp2_gdn_rec_cols_kernel<<<(unsigned) (HV * 4), dim3(32, 4), 0, m.cs>>>(
                state, m.hbuf, m.gate, m.beta, m.oc, T, (int) HK, (int) HV, (int) C);
            tp2_gdn_out_norm_kernel<<<dim3((unsigned) HV, (unsigned) T), 128, 0, m.cs>>>(
                m.oc, m.z, (const float*) wnm->data, EPS, m.y_h, m.y_bf, T, (int) HV);
            if (!tp2_proj(m.gemm, wo, m.y_h, m.y_bf, m.bo, T, "ssm_out.weight", err)) return false;
            ++gdn_idx;
        } else {
            // ---- QSA (sharded NH=8, NKV=1, HD=256) ----
            const core::WeightRef *wq = need("attn_q.weight"), *wk = need("attn_k.weight"),
                                  *wv = need("attn_v.weight"), *wo = need("attn_output.weight"),
                                  *wqn = need("attn_q_norm.weight"), *wkn = need("attn_k_norm.weight"),
                                  *wiq = need("indexer.q_proj.weight"), *wik = need("indexer.k_proj.weight"),
                                  *wiqn = need("indexer.q_norm.weight"), *wikn = need("indexer.k_norm.weight");
            if (!wq || !wk || !wv || !wo || !wqn || !wkn || !wiq || !wik || !wiqn || !wikn) return false;
            core::QsaState& st = ss.qsa_states[qsa_idx];

            if (!tp2_proj(m.gemm, wk, m.mixed_h, m.mixed_bf, m.Kc, T, "attn_k.weight", err)) return false;
            if (!tp2_proj(m.gemm, wv, m.mixed_h, m.mixed_bf, m.Vc, T, "attn_v.weight", err)) return false;
            if (!tp2_proj(m.gemm, wq, m.mixed_h, m.mixed_bf, m.Qf, T, "attn_q.weight", err)) return false;
            if (!tp2_proj(m.gemm, wik, m.mixed_h, m.mixed_bf, m.idx_raw, T, "indexer.k_proj.weight", err)) return false;
            if (!tp2_proj(m.gemm, wiq, m.mixed_h, m.mixed_bf, m.q_idx, T, "indexer.q_proj.weight", err)) return false;

            rms_rope_rows(m.Kc, KvW, HD, m.Kc, KvW, (const float*) wkn->data, T, NKV, HD, EPS, p0,
                          strata::kernels::rope_scaling(), m.cs);
            rms_rope_rows(m.Qf, NH * 2 * HD, 2 * HD, m.q, QW, (const float*) wqn->data, T, NH, HD, EPS, p0,
                          strata::kernels::rope_scaling(), m.cs);
            rms_rope_rows(m.q_idx, IdxQW, s.idx_dim, m.q_idx, IdxQW, (const float*) wiqn->data, T, s.idx_n_head,
                          s.idx_dim, EPS, p0, strata::kernels::rope_scaling(), m.cs);

            // KV append using dynamic QsaShapes (NKV = 1) for ALL KV formats + optional host streaming
            if (st.kv_hybrid) {
                strata::kernels::fwht256_inplace_cuda(m.Vc, T * NKV, m.cs);
                const strata::kernels::KvHostPools hk = strata::kernels::kv_hybrid_k_half(st.host);
                const strata::kernels::KvHostPools hv = strata::kernels::kv_hybrid_v_half(st.host);
                strata::kernels::kv_append_q8_steps(st.k_q, st.k_q, st.k_scale, st.k_scale, st.page_table,
                                                    m.steps_dev, strata::kernels::kStepCount, m.Kc, m.Kc, (int) KvW,
                                                    (int) T, s, m.cs, st.host.present() ? &hk : nullptr);
                strata::kernels::kv_append_q4_steps(st.v_q4, st.v_q4, st.page_table, m.steps_dev,
                                                    strata::kernels::kStepCount, (int) T, m.Vc, m.Vc, s, m.cs,
                                                    st.host.present() ? &hv : nullptr);
            } else {
                if (st.kv_rot) {
                    strata::kernels::fwht256_inplace_cuda(m.Kc, T * NKV, m.cs);
                    strata::kernels::fwht256_inplace_cuda(m.Vc, T * NKV, m.cs);
                    strata::kernels::fwht256_inplace_cuda(m.q, T * NH, m.cs);
                }
                if (st.kv_q4) {
                    strata::kernels::kv_append_q4_steps(st.k_q4, st.v_q4, st.page_table, m.steps_dev,
                                                        strata::kernels::kStepCount, (int) T, m.Kc, m.Vc, s, m.cs,
                                                        st.host.present() ? &st.host : nullptr);
                } else if (st.kv_int8) {
                    strata::kernels::kv_append_q8_steps(st.k_q, st.v_q, st.k_scale, st.v_scale, st.page_table,
                                                        m.steps_dev, strata::kernels::kStepCount, m.Kc, m.Vc, (int) KvW,
                                                        (int) T, s, m.cs, st.host.present() ? &st.host : nullptr);
                } else {
                    strata::kernels::kv_append_steps(st.k_pool, st.v_pool, st.page_table, m.steps_dev,
                                                     strata::kernels::kStepCount, m.Kc, m.Vc, (int) KvW, (int) T, s,
                                                     m.cs, st.host.present() ? &st.host : nullptr, st.storage);
                }
            }

            // Indexer append + block selection
            const strata::kernels::QsaIndexerBuffers ib{
                st.idx_tail, st.idx_dead, st.idx_pooled, st.idx_block_pos,
                st.idx_pooled_shared ? st.page_table : nullptr,
                (st.idx_pooled_shared && st.shared_kv && st.shared_kv->arena) ? st.shared_kv->arena->total_pages : 0};
            strata::kernels::native_qsa_indexer_append_batch(m.idx_raw, T, p0, 0, (const float*) wikn->data,
                                                             EPS, ib, s, st.max_cells,
                                                             strata::kernels::rope_scaling(), m.cs);
            const int64_t active_blocks = (int64_t) m.h_steps[(T - 1) * strata::kernels::kStepCount +
                                                              strata::kernels::kStepNBid] + 1;
            for (int64_t t0 = 0; t0 < T; t0 += m.sel_batch) {
                const int64_t nb = std::min(m.sel_batch, T - t0);
                const int32_t* st0 = m.steps_dev + t0 * strata::kernels::kStepCount;
                strata::kernels::qsa_block_scores(st.idx_pooled, st.idx_dead, m.q_idx + t0 * IdxQW, st0, nb,
                                                  m.max_blocks, s, m.sel_scores, m.cs, active_blocks);
                strata::kernels::qsa_block_topk(m.sel_scores, st0, nb, m.max_blocks, m.cap, s,
                                                m.sel_ids + t0 * m.cap, m.cs, active_blocks);
            }

            // Attention (sub-chunked if streamed KV, Tensor-Core prompt attention with decode fallback)
            const strata::kernels::QsaAttnPools pools = core::qsa_attn_pools(st);
            const int64_t attn_step = (st.kv_mode == 1)
                ? std::max<int64_t>(1, strata::kernels::kv_stream_max_rows_per_chunk(st.n_slots, m.cap, s.page_size))
                : T;
            for (int64_t t0 = 0; t0 < T; t0 += attn_step) {
                const int64_t nb = std::min(attn_step, T - t0);
                if (st.kv_mode == 1) {
                    core::qsa_kv_resolve(st, g, m.sel_ids + t0 * m.cap, m.steps_dev + t0 * strata::kernels::kStepCount,
                                         nb, m.cap, m.cs);
                }
                if (!strata::kernels::qsa_prompt_attn_batch(m.q + t0 * QW, pools, m.sel_ids + t0 * m.cap,
                                                            m.steps_dev + t0 * strata::kernels::kStepCount,
                                                            m.cap, s, m.attn + t0 * QW, nb, m.cs)) {
                    for (int64_t u0 = 0; u0 < nb; u0 += m.attn_batch) {
                        const int64_t nu = std::min(m.attn_batch, nb - u0);
                        strata::kernels::qsa_decode_attn_batch(
                            m.q + (t0 + u0) * QW, pools, m.sel_ids + (t0 + u0) * m.cap,
                            m.steps_dev + (t0 + u0) * strata::kernels::kStepCount, m.cap, s,
                            m.attn_scratch, m.attn + (t0 + u0) * QW, nu, m.cs);
                    }
                }
            }
            if (st.kv_rot || st.kv_hybrid) {
                strata::kernels::fwht256_inplace_cuda(m.attn, T * NH, m.cs);
            }
            tp2_qsa_gate_kernel<<<(unsigned) ((T * QW + 255) / 256), 256, 0, m.cs>>>(
                m.attn, m.Qf, m.attn_h, m.attn_bf, T, (int) NH, (int) HD);
            if (!tp2_proj(m.gemm, wo, m.attn_h, m.attn_bf, m.bo, T, "attn_output.weight", err)) return false;
            ++qsa_idx;
        }

        // AllReduce mixer output across the 2 TP ranks -> identical bo -> identical R update!
        m.comm->allreduce_f32_bulk(m.rank, m.bo, (int) T, (int) N, m.cs);
        gr_write(m.R, m.bo, m.inj, HC, T, m.cs);

        // ---- Half 1: MoE (Shared Expert TP-sharded 50/50 + Routed Experts EP-2 disjoint) ----
        if (!run_gr_read("hc_ffn_norm.weight", "hc_ffn_down.weight", "hc_ffn_up.weight", "hc_ffn_inject.weight"))
            return false;

        const core::WeightRef *wr = need("ffn_gate_inp.weight"), *wgi = need("ffn_gate_inp_shexp.weight"),
                              *wsg = need("ffn_gate_shexp.weight"), *wsu = need("ffn_up_shexp.weight"),
                              *wsd = need("ffn_down_shexp.weight");
        if (!wr || !wgi || !wsg || !wsu || !wsd) return false;

        if (!tp2_proj(m.gemm, wr, m.mixed_h, m.mixed_bf, m.logits, T, "ffn_gate_inp.weight", err)) return false;
        route(m.logits, m.ids_dev, m.w_dev, T, NE, m.cs);

        // Kick off D2H of routed ids/weights while shared expert runs on GPU!
        if (cudaMemcpyAsync(m.h_ids, m.ids_dev, (size_t) (T * KU) * sizeof(int32_t), cudaMemcpyDeviceToHost, m.cs) != cudaSuccess ||
            cudaMemcpyAsync(m.h_w, m.w_dev, (size_t) (T * KU) * sizeof(float), cudaMemcpyDeviceToHost, m.cs) != cudaSuccess) {
            err = "tp2_prefill: router D2H failed";
            return false;
        }

        // Shared expert (local half FF_SH = 256)
        if (!tp2_proj(m.gemm, wsg, m.mixed_h, m.mixed_bf, m.sgate, T, "ffn_gate_shexp.weight", err)) return false;
        if (!tp2_proj(m.gemm, wsu, m.mixed_h, m.mixed_bf, m.sup, T, "ffn_up_shexp.weight", err)) return false;
        tp2_swiglu_pair_kernel<<<(unsigned) ((T * FF_SH + 255) / 256), 256, 0, m.cs>>>(
            m.sgate, m.sup, m.sh_h, m.sh_bf, T * FF_SH, nullptr);
        if (!tp2_proj(m.gemm, wsd, m.sh_h, m.sh_bf, m.shared, T, "ffn_down_shexp.weight", err)) return false;
        if (!tp2_proj(m.gemm, wgi, m.mixed_h, m.mixed_bf, m.sg, T, "ffn_gate_inp_shexp.weight", err)) return false;
        moe_shared_init(m.shared, m.sg, m.bo, T, m.cs);

        if (cudaStreamSynchronize(m.cs) != cudaSuccess) {
            err = "tp2_prefill: sync before routed experts failed";
            return false;
        }

        // Bucket routed (tok, k) pairs per expert owned by THIS rank:
        //   - resident in this rank's VRAM (host_res[l*NE+e] >= 0) -> owned by THIS rank
        //   - resident in peer's VRAM (peer_host_res[l*NE+e] >= 0) -> skipped by THIS rank (computed on peer!)
        //   - global miss (neither VRAM) -> split 50/50 by (e & 1) == rank so BOTH GPUs stream misses in parallel!
        for (int64_t e = 0; e < NE; ++e) buckets[(size_t) e].clear();
        for (int64_t t = 0; t < T; ++t) {
            for (int64_t k = 0; k < KU; ++k) {
                const int32_t e = m.h_ids[t * KU + k];
                if (e < 0 || e >= NE) continue;
                const int32_t slot = m.host_res ? m.host_res[l * NE + e] : -1;
                const int32_t pslot = m.peer_host_res ? m.peer_host_res[l * NE + e] : -1;
                bool mine = false;
                if (slot >= 0) mine = true;
                else if (pslot >= 0) mine = false;
                else mine = ((e & 1) == m.rank);
                if (mine) buckets[(size_t) e].push_back({(int32_t) t, (int32_t) k});
            }
        }

        // Helper to stage a miss expert blob from ExpertSource into slot `stg_i`
        auto stage_miss_blob = [&](int64_t e, int stg_i, uint64_t& out_bytes) -> const uint8_t* {
            const uint64_t bsz = lay.blob_bytes(l, e);
            out_bytes = bsz;
            uint8_t* hdst = m.h_stg + (size_t) stg_i * (size_t) m.max_blob;
            uint8_t* ddst = m.stg_dev + (size_t) stg_i * (size_t) m.max_blob;
            {
                std::unique_lock<std::mutex> lk;
                if (m.src_mutex) lk = std::unique_lock<std::mutex>(*m.src_mutex);
                core::BlobPart parts[4];
                const int np = m.src->blob_parts(l, e, parts);
                if (np > 0) {
                    for (int pi = 0; pi < np; ++pi) {
                        std::memcpy(hdst + parts[pi].at, parts[pi].p, (size_t) parts[pi].n);
                    }
                } else {
                    const uint8_t* b = m.src->blob(l, e);
                    if (!b) return nullptr;
                    std::memcpy(hdst, b, (size_t) bsz);
                }
            }
            if (cudaMemcpyAsync(ddst, hdst, (size_t) bsz, cudaMemcpyHostToDevice, m.cs) != cudaSuccess) return nullptr;
            ++stats_.experts_streamed;
            return ddst;
        };

#if defined(STRATA_HAVE_Q4S)
        const bool is_q4s_layer = lay.sk || (lay.native && l < (int64_t) lay.fmt.size() &&
                                             lay.fmt[(size_t) l].gu_type == core::kNativeTypeQ4s);
#else
        const bool is_q4s_layer = false;
#endif

        // Build deterministic per-token gather table while dispatching experts into Dm[row]
        int32_t total_entries = 0;
        std::vector<int32_t> row_tok;
        std::vector<float> row_w;
        row_tok.reserve((size_t) (T * KU));
        row_w.reserve((size_t) (T * KU));

#if defined(STRATA_HAVE_Q4S)
        if (is_q4s_layer) {
            strata::kernels::q4s_fwht128(m.mixed, m.xr_f32, (int) T, (int) N, m.cs);
            strata::kernels::q4s_prefill_prep_x(m.xr_f32, (int) T, (int) N, m.cs);
            float* gu_sc = static_cast<float*>(m.q4s_scratch);
            const size_t gu_bytes = (((size_t) T * (size_t) KU * 2u * (size_t) FF_R * sizeof(float)) + 255u) & ~size_t(255u);
            float* act_sc = reinterpret_cast<float*>(static_cast<uint8_t*>(m.q4s_scratch) + gu_bytes);

            // Pass A: all resident experts in one grouped launch!
            std::vector<uint64_t> grp_ptr;
            std::vector<int32_t> grp_start;
            grp_start.push_back(0);
            int32_t res_entries = 0;
            uint32_t gu_mask = 0, dn_mask = 0;
            for (int64_t e = 0; e < NE; ++e) {
                if (buckets[(size_t) e].empty()) continue;
                const int32_t slot = m.host_res ? m.host_res[l * NE + e] : -1;
                if (slot < 0) continue;
                ++stats_.experts_resident;
                grp_ptr.push_back((uint64_t) reinterpret_cast<uintptr_t>(m.cache->device_slot(slot)));
                if (const auto* qm = lay.q4s_meta_of(l, e)) {
                    gu_mask |= (1u << qm->gu_code);
                    dn_mask |= (1u << qm->dn_code);
                }
                for (const auto& pr : buckets[(size_t) e]) {
                    m.h_ent_tok[res_entries] = pr.first;
                    row_tok.push_back(pr.first);
                    row_w.push_back(m.h_w[pr.first * KU + pr.second]);
                    ++res_entries;
                }
                grp_start.push_back(res_entries);
            }
            if (res_entries > 0) {
                if (cudaMemcpyAsync(m.ent_tok_dev, m.h_ent_tok, (size_t) res_entries * sizeof(int32_t),
                                    cudaMemcpyHostToDevice, m.cs) != cudaSuccess) {
                    err = "tp2_prefill: q4s ent_tok upload failed";
                    return false;
                }
                strata::kernels::q4s_prefill_grouped_host(
                    grp_ptr.data(), grp_start.data(), nullptr, m.ent_tok_dev,
                    (int) grp_ptr.size(), res_entries, (int) T, m.xr_f32, gu_sc, act_sc, m.Dm,
                    (int) N, (int) FF_R, m.cs, gu_mask, dn_mask, /*prep_x=*/false);
                total_entries = res_entries;
            }

            // Pass B: global miss experts batched in waves of stg_slots!
            std::vector<int64_t> misses;
            for (int64_t e = 0; e < NE; ++e) {
                if (buckets[(size_t) e].empty()) continue;
                const int32_t slot = m.host_res ? m.host_res[l * NE + e] : -1;
                if (slot < 0) misses.push_back(e);
            }
            for (size_t mi = 0; mi < misses.size(); mi += (size_t) m.stg_slots) {
                if (!m.src || m.stg_slots <= 0) {
                    err = "tp2_prefill: global miss expert with no ExpertSource";
                    return false;
                }
                const size_t mb = std::min<size_t>((size_t) m.stg_slots, misses.size() - mi);
                grp_ptr.clear();
                grp_start.clear();
                grp_start.push_back(0);
                int32_t wave_entries = 0;
                uint32_t w_gu_mask = 0, w_dn_mask = 0;
                // Sync before reusing h_stg/stg_dev on waves after wave 0
                if (mi > 0 && cudaStreamSynchronize(m.cs) != cudaSuccess) {
                    err = "tp2_prefill: miss wave sync failed";
                    return false;
                }
                for (size_t j = 0; j < mb; ++j) {
                    const int64_t e = misses[mi + j];
                    uint64_t bsz = 0;
                    const uint8_t* dptr = stage_miss_blob(e, (int) j, bsz);
                    if (!dptr) { err = "tp2_prefill: failed staging miss Q4S expert"; return false; }
                    grp_ptr.push_back((uint64_t) reinterpret_cast<uintptr_t>(dptr));
                    if (const auto* qm = lay.q4s_meta_of(l, e)) {
                        w_gu_mask |= (1u << qm->gu_code);
                        w_dn_mask |= (1u << qm->dn_code);
                    }
                    for (const auto& pr : buckets[(size_t) e]) {
                        m.h_ent_tok[total_entries + wave_entries] = pr.first;
                        row_tok.push_back(pr.first);
                        row_w.push_back(m.h_w[pr.first * KU + pr.second]);
                        ++wave_entries;
                    }
                    grp_start.push_back(wave_entries);
                }
                if (cudaMemcpyAsync(m.ent_tok_dev + total_entries, m.h_ent_tok + total_entries,
                                    (size_t) wave_entries * sizeof(int32_t),
                                    cudaMemcpyHostToDevice, m.cs) != cudaSuccess) {
                    err = "tp2_prefill: q4s miss ent_tok upload failed";
                    return false;
                }
                strata::kernels::q4s_prefill_grouped_host(
                    grp_ptr.data(), grp_start.data(), nullptr, m.ent_tok_dev + total_entries,
                    (int) grp_ptr.size(), wave_entries, (int) T, m.xr_f32, gu_sc, act_sc,
                    m.Dm + (size_t) total_entries * (size_t) N,
                    (int) N, (int) FF_R, m.cs, w_gu_mask, w_dn_mask, /*prep_x=*/false);
                total_entries += wave_entries;
            }
        } else
#endif
        {
            // GGUF / Native quant routed experts (IQ1_*..IQ4_*, Q2_0..Q8_0, Q2_K, MXFP4, NVFP4, Hadamard)
            const auto& fmt = lay.fmt[(size_t) l];
            constexpr int kNvfp4Tp2 = (int) strata::quant::Type::NVFP4;
            bool fz_ok = false;
#if defined(STRATA_PREFILL_FUSED)
            fz_ok = !fmt.had_gu && !fmt.had_d && !fmt.tail_off &&
                    m.fz_xa != nullptr && m.fz_ha != nullptr && m.fz_scratch != nullptr &&
                    m.fz_bounds_dev != nullptr && m.h_fz_bounds != nullptr &&
                    fused::native_supported(fmt.gu_type, fmt.d_type);
#endif
            bool use_i8 = false;
            bool use_i8_few = false;
            strata::kernels::NativeExpertLayout i8_L{};
            std::vector<int32_t> i8_res_order;
            std::vector<int32_t> i8_miss_order;
            std::vector<int32_t> i8_off;
            std::vector<int32_t> i8_cnt;
            if (m.i8_enabled && strata::kernels::i8_order_allows(fz_ok, false) &&
                lay.native && l < (int64_t) lay.fmt.size() &&
                !fmt.had_gu && !fmt.had_d && !fmt.tail_off &&
                fmt.n_embd == N && fmt.n_ff == FF_R &&
                m.i8_rec && m.i8_ids_identity && m.i8_xq && m.i8_gu_scratch) {
                i8_L = strata::kernels::native_expert_layout(fmt.gu_type, fmt.d_type, fmt.n_embd, fmt.n_ff);
                const bool i8_same = (i8_L.up_off == fmt.up_off && i8_L.down_off == fmt.down_off && i8_L.bytes == fmt.bytes);
                if (i8_same) {
                    int64_t res_experts = 0;
                    int64_t miss_experts = 0;
                    int64_t active_rows = 0;
                    for (int64_t e = 0; e < NE; ++e) {
                        if (buckets[(size_t) e].empty()) continue;
                        const int32_t slot = m.host_res ? m.host_res[l * NE + e] : -1;
                        if (slot >= 0) ++res_experts;
                        else ++miss_experts;
                        active_rows += (int64_t) buckets[(size_t) e].size();
                    }
                    const int64_t active_experts = res_experts + miss_experts;
                    if (active_experts > 0) {
                        const int64_t miss_wave = std::max<int64_t>(
                            1, std::min<int64_t>(m.stg_slots > 0 ? m.stg_slots : 1, strata::prefill::i8grp::kGroupMax));
                        const int64_t res_groups =
                            (res_experts + strata::prefill::i8grp::kGroupMax - 1) / strata::prefill::i8grp::kGroupMax;
                        const int64_t miss_groups = (miss_experts + miss_wave - 1) / miss_wave;
                        const int64_t i8_groups = res_groups + miss_groups;
                        const int i8_fr = strata::kernels::native_expert_i8_few_rows_limit();
                        use_i8 = strata::kernels::native_expert_i8_prompt(
                            i8_L, i8_fr > 0 ? strata::kernels::kI8MinGroupEntries : active_rows / i8_groups);
                        if (use_i8) {
                            i8_res_order.reserve((size_t) active_experts);
                            i8_miss_order.reserve((size_t) active_experts);
                            i8_off.assign((size_t) NE, 0);
                            i8_cnt.assign((size_t) NE, 0);
                            int32_t cur_off = 0;
                            for (int64_t e = 0; e < NE; ++e) {
                                if (buckets[(size_t) e].empty()) continue;
                                const int32_t slot = m.host_res ? m.host_res[l * NE + e] : -1;
                                if (slot >= 0) {
                                    i8_res_order.push_back((int32_t) e);
                                    i8_off[(size_t) e] = cur_off;
                                    i8_cnt[(size_t) e] = (int32_t) buckets[(size_t) e].size();
                                    cur_off += i8_cnt[(size_t) e];
                                }
                            }
                            for (int64_t e = 0; e < NE; ++e) {
                                if (buckets[(size_t) e].empty()) continue;
                                const int32_t slot = m.host_res ? m.host_res[l * NE + e] : -1;
                                if (slot < 0) {
                                    i8_miss_order.push_back((int32_t) e);
                                    i8_off[(size_t) e] = cur_off;
                                    i8_cnt[(size_t) e] = (int32_t) buckets[(size_t) e].size();
                                    cur_off += i8_cnt[(size_t) e];
                                }
                            }
                            if (i8_fr > 0 && strata::kernels::i8_fewrows_takes(i8_fr, active_rows, active_experts)) {
                                int64_t max_rows = 0;
                                auto scan_max = [&](const std::vector<int32_t>& ord) {
                                    for (size_t j = 0; j < ord.size(); j += (size_t) strata::prefill::i8grp::kGroupMax) {
                                        const size_t je = std::min(ord.size(), j + (size_t) strata::prefill::i8grp::kGroupMax) - 1;
                                        max_rows = std::max<int64_t>(
                                            max_rows, (int64_t) i8_off[(size_t) ord[je]] + i8_cnt[(size_t) ord[je]] -
                                                      i8_off[(size_t) ord[j]]);
                                    }
                                };
                                scan_max(i8_res_order);
                                scan_max(i8_miss_order);
                                if (strata::kernels::native_expert_supported(fmt.gu_type, fmt.d_type, fmt.n_embd, fmt.n_ff) &&
                                    strata::kernels::native_expert_scratch_bytes(max_rows, FF_R) <= m.i8_gu_bytes) {
                                    use_i8_few = true;
                                } else {
                                    use_i8 = strata::kernels::native_expert_i8_prompt(i8_L, active_rows / i8_groups);
                                }
                            }
                        }
                    }
                }
            }

            if (use_i8) {
                ++i8_layers;
                if (use_i8_few) ++i8_few_layers;
                if (use_i8_few) {
                    strata::kernels::quantize_q8_1_rows(m.mixed, T, N, m.i8_xq, m.cs);
                } else {
                    strata::kernels::native_expert_i8_quantize(m.mixed, T, N, m.i8_xq, m.cs);
                }
                auto put_rec = [&](const void* h, size_t bytes) {
                    return strata::kernels::native_expert_i8_put_record(m.i8_rec, h, bytes, m.cs);
                };

                if (!i8_res_order.empty()) {
                    int32_t res_entries = 0;
                    for (int32_t e : i8_res_order) {
                        ++stats_.experts_resident;
                        for (const auto& pr : buckets[(size_t) e]) {
                            m.h_ent_tok[res_entries] = pr.first;
                            row_tok.push_back(pr.first);
                            row_w.push_back(m.h_w[pr.first * KU + pr.second]);
                            ++res_entries;
                        }
                    }
                    if (cudaMemcpyAsync(m.ent_tok_dev, m.h_ent_tok, (size_t) res_entries * sizeof(int32_t),
                                        cudaMemcpyHostToDevice, m.cs) != cudaSuccess) {
                        err = "tp2_prefill: i8 resident ent_tok upload failed";
                        return false;
                    }
                    strata::prefill::i8grp::Group g8;
                    for (size_t j = 0; j < i8_res_order.size(); ++j) {
                        const int32_t e = i8_res_order[j];
                        const int32_t slot = m.host_res[l * NE + e];
                        g8.add(j, m.cache->device_slot(slot));
                        if (strata::prefill::i8grp::Group::last(j, i8_res_order.size())) {
                            int64_t nr = 0;
                            int ne_g = 0;
                            if (!strata::prefill::i8grp::run(
                                    i8_L, g8, i8_res_order.data(), i8_off.data(), i8_cnt.data(),
                                    put_rec, m.i8_rec, m.i8_ids_identity, m.ent_tok_dev, m.i8_xq,
                                    m.i8_gu_scratch, m.i8_gu_row_floats, m.Dm, N, m.cs, &nr, &ne_g,
                                    use_i8_few, m.i8_gu_bytes)) {
                                err = "tp2_prefill: i8 resident group launch failed";
                                return false;
                            }
                            g8.reset();
                        }
                    }
                    total_entries = res_entries;
                }

                if (!i8_miss_order.empty()) {
                    if (!m.src || m.stg_slots <= 0) {
                        err = "tp2_prefill: global miss GGUF expert with no ExpertSource";
                        return false;
                    }
                    const size_t wave_cap = std::min<size_t>((size_t) m.stg_slots,
                                                             (size_t) strata::prefill::i8grp::kGroupMax);
                    for (size_t mi = 0; mi < i8_miss_order.size(); mi += wave_cap) {
                        const size_t mb = std::min<size_t>(wave_cap, i8_miss_order.size() - mi);
                        if (mi > 0 && cudaStreamSynchronize(m.cs) != cudaSuccess) {
                            err = "tp2_prefill: i8 miss wave sync failed";
                            return false;
                        }
                        strata::prefill::i8grp::Group g8;
                        int32_t wave_entries = 0;
                        for (size_t j = 0; j < mb; ++j) {
                            const int32_t e = i8_miss_order[mi + j];
                            uint64_t bsz = 0;
                            const uint8_t* dptr = stage_miss_blob(e, (int) j, bsz);
                            if (!dptr) { err = "tp2_prefill: failed staging miss GGUF expert"; return false; }
                            g8.add(j, dptr);
                            for (const auto& pr : buckets[(size_t) e]) {
                                m.h_ent_tok[total_entries + wave_entries] = pr.first;
                                row_tok.push_back(pr.first);
                                row_w.push_back(m.h_w[pr.first * KU + pr.second]);
                                ++wave_entries;
                            }
                        }
                        if (cudaMemcpyAsync(m.ent_tok_dev + total_entries, m.h_ent_tok + total_entries,
                                            (size_t) wave_entries * sizeof(int32_t),
                                            cudaMemcpyHostToDevice, m.cs) != cudaSuccess) {
                            err = "tp2_prefill: i8 miss ent_tok upload failed";
                            return false;
                        }
                        int64_t nr = 0;
                        int ne_g = 0;
                        if (!strata::prefill::i8grp::run(
                                i8_L, g8, i8_miss_order.data() + mi, i8_off.data(), i8_cnt.data(),
                                put_rec, m.i8_rec, m.i8_ids_identity, m.ent_tok_dev, m.i8_xq,
                                m.i8_gu_scratch, m.i8_gu_row_floats, m.Dm, N, m.cs, &nr, &ne_g,
                                use_i8_few, m.i8_gu_bytes)) {
                            err = "tp2_prefill: i8 miss group launch failed";
                            return false;
                        }
                        total_entries += wave_entries;
                    }
                }
            } else {
            if (m.i8_enabled) {
                bool any_owned = false;
                for (int64_t e = 0; e < NE; ++e) {
                    if (!buckets[(size_t) e].empty()) { any_owned = true; break; }
                }
                if (any_owned) ++gguf_fp16_layers;
                else ++gguf_empty_layers;
            }
#if defined(STRATA_PREFILL_FUSED)
            if (fz_ok) {
                const fused::NativeGeom fz_geom{fmt.gu_type, fmt.d_type, fmt.gu_row, fmt.d_row, fmt.up_off, fmt.down_off};
                fused::quantize_act_native(m.mixed, T, N, m.fz_xa, m.cs);
                std::vector<int64_t> res_e, miss_e;
                res_e.reserve((size_t) NE);
                for (int64_t e = 0; e < NE; ++e) {
                    if (buckets[(size_t) e].empty()) continue;
                    const int32_t slot = m.host_res ? m.host_res[l * NE + e] : -1;
                    if (slot >= 0) res_e.push_back(e);
                    else miss_e.push_back(e);
                }
                auto run_fused_wave = [&](const std::vector<const uint8_t*>& blobs,
                                          const std::vector<int64_t>& exps) -> bool {
                    const int ngx = (int) blobs.size();
                    if (ngx <= 0) return true;
                    int32_t wave_rows = 0;
                    m.h_fz_bounds[0] = 0;
                    for (int i = 0; i < ngx; ++i) {
                        const auto& bk = buckets[(size_t) exps[(size_t) i]];
                        for (const auto& pr : bk) {
                            m.h_ent_tok[total_entries + wave_rows] = pr.first;
                            row_tok.push_back(pr.first);
                            row_w.push_back(m.h_w[pr.first * KU + pr.second]);
                            ++wave_rows;
                        }
                        m.h_fz_bounds[i + 1] = wave_rows;
                    }
                    if (cudaMemcpyAsync(m.ent_tok_dev + total_entries, m.h_ent_tok + total_entries,
                                        (size_t) wave_rows * sizeof(int32_t),
                                        cudaMemcpyHostToDevice, m.cs) != cudaSuccess ||
                        cudaMemcpyAsync(m.fz_bounds_dev, m.h_fz_bounds,
                                        (size_t) (ngx + 1) * sizeof(int32_t),
                                        cudaMemcpyHostToDevice, m.cs) != cudaSuccess) {
                        err = "tp2_prefill: fused wave metadata upload failed";
                        return false;
                    }
                    fused::group_bounds(m.fz_bounds_dev, ngx, m.fz_scratch, m.cs);
                    fused::Batch fb{};
                    fb.e0 = 0;
                    fb.e1 = ngx;
                    for (int i = 0; i < ngx; ++i) fb.blob[i] = blobs[(size_t) i];
                    fused::p1a_input(m.mixed_h, m.fz_ha_bytes);
                    fused::experts_native(fb, fz_geom, ngx, wave_rows, m.fz_scratch, m.fz_xa,
                                          m.ent_tok_dev + total_entries, m.fz_ha,
                                          m.Dm + (size_t) total_entries * (size_t) N, m.cs, false, nullptr);
                    fused::p1a_input(nullptr, 0);
                    total_entries += wave_rows;
                    return true;
                };
                // Resident experts: batched up to fused::kMaxBatch per launch (typically 1 launch/layer!).
                for (size_t off_r = 0; off_r < res_e.size(); off_r += (size_t) fused::kMaxBatch) {
                    if (off_r > 0 && cudaStreamSynchronize(m.cs) != cudaSuccess) {
                        err = "tp2_prefill: fused resident wave sync failed";
                        return false;
                    }
                    const size_t cnt = std::min<size_t>((size_t) fused::kMaxBatch, res_e.size() - off_r);
                    std::vector<const uint8_t*> blobs;
                    std::vector<int64_t> exps;
                    blobs.reserve(cnt);
                    exps.reserve(cnt);
                    for (size_t j = 0; j < cnt; ++j) {
                        const int64_t e = res_e[off_r + j];
                        blobs.push_back(m.cache->device_slot(m.host_res[l * NE + e]));
                        exps.push_back(e);
                        ++stats_.experts_resident;
                    }
                    if (!run_fused_wave(blobs, exps)) return false;
                }
                // Global miss experts: staged in waves of m.stg_slots.
                for (size_t off_m = 0; off_m < miss_e.size(); off_m += (size_t) m.stg_slots) {
                    if (!m.src || m.stg_slots <= 0) {
                        err = "tp2_prefill: global miss GGUF expert with no ExpertSource";
                        return false;
                    }
                    if ((!res_e.empty() || off_m > 0) && cudaStreamSynchronize(m.cs) != cudaSuccess) {
                        err = "tp2_prefill: fused miss wave sync failed";
                        return false;
                    }
                    const size_t cnt = std::min<size_t>((size_t) m.stg_slots, miss_e.size() - off_m);
                    std::vector<const uint8_t*> blobs;
                    std::vector<int64_t> exps;
                    blobs.reserve(cnt);
                    exps.reserve(cnt);
                    for (size_t j = 0; j < cnt; ++j) {
                        const int64_t e = miss_e[off_m + j];
                        uint64_t bsz = 0;
                        const uint8_t* dptr = stage_miss_blob(e, (int) j, bsz);
                        if (!dptr) { err = "tp2_prefill: failed staging miss GGUF expert"; return false; }
                        blobs.push_back(dptr);
                        exps.push_back(e);
                    }
                    if (!run_fused_wave(blobs, exps)) return false;
                }
            } else
#endif
            {
                const uint16_t* xin_h = m.mixed_h;
                if (fmt.had_gu) {
                    strata::kernels::hadamard_rows(m.mixed, m.xr_f32, T, N, fmt.had_block, m.had_sx[(size_t) l], m.cs);
                    to_f16(m.xr_f32, m.xr_h, T * N, m.cs);
                    xin_h = m.xr_h;
                }
                int stg_cur = 0;
                for (int64_t e = 0; e < NE; ++e) {
                    const auto& bk = buckets[(size_t) e];
                    if (bk.empty()) continue;
                    const int32_t ne = (int32_t) bk.size();
                    const int32_t slot = m.host_res ? m.host_res[l * NE + e] : -1;
                    const uint8_t* blob_dev = nullptr;
                    if (slot >= 0) {
                        blob_dev = m.cache->device_slot(slot);
                        ++stats_.experts_resident;
                    } else {
                        if (!m.src || m.stg_slots <= 0) {
                            err = "tp2_prefill: global miss GGUF expert with no ExpertSource";
                            return false;
                        }
                        if (stg_cur >= m.stg_slots) {
                            if (cudaStreamSynchronize(m.cs) != cudaSuccess) {
                                err = "tp2_prefill: gguf miss sync failed";
                                return false;
                            }
                            stg_cur = 0;
                        }
                        uint64_t bsz = 0;
                        blob_dev = stage_miss_blob(e, stg_cur++, bsz);
                        if (!blob_dev) { err = "tp2_prefill: failed staging miss GGUF expert"; return false; }
                    }
                    for (int32_t j = 0; j < ne; ++j) {
                        m.h_ent_tok[total_entries + j] = bk[(size_t) j].first;
                        row_tok.push_back(bk[(size_t) j].first);
                        row_w.push_back(m.h_w[bk[(size_t) j].first * KU + bk[(size_t) j].second]);
                    }
                    if (cudaMemcpyAsync(m.ent_tok_dev + total_entries, m.h_ent_tok + total_entries,
                                        (size_t) ne * sizeof(int32_t),
                                        cudaMemcpyHostToDevice, m.cs) != cudaSuccess) {
                        err = "tp2_prefill: gguf ent_tok upload failed";
                        return false;
                    }
                    gather_rows16(xin_h, m.ent_tok_dev + total_entries, m.x_e_h, ne, N, m.cs);
                    // #12824: dequantize routed experts via iq_dequant_gu_f16 / iq_dequant_f16 (covers Q2_K type 10
                    // and all IQ*/K-quant/NVFP4 formats instead of Gemm::native -> dequant_f16 which aborts on type 10).
                    const float* nvfp4_tail = (fmt.tail_off != 0)
                        ? reinterpret_cast<const float*>(blob_dev + fmt.tail_off) : nullptr;
                    strata::kernels::iq_dequant_gu_f16(
                        fmt.gu_type, blob_dev, blob_dev + fmt.up_off, FF_R, N, m.dq_gu, m.cs,
                        fmt.gu_type == kNvfp4Tp2 ? nvfp4_tail : nullptr);
                    m.gemm.f16(m.x_e_h, m.dq_gu, m.gu_inter, ne, 2 * FF_R, N);
                    swiglu_interleaved(m.gu_inter, m.h_e_h, ne, m.cs);
                    if (fmt.had_d) {
                        strata::kernels::hadamard_rows_f16(m.h_e_h, ne, FF_R, fmt.had_block, m.had_sh[(size_t) l], m.cs);
                    }
                    strata::kernels::iq_dequant_f16(
                        fmt.d_type, blob_dev + fmt.down_off, N * FF_R, m.dq_d, m.cs,
                        (fmt.d_type == kNvfp4Tp2 && nvfp4_tail != nullptr) ? (nvfp4_tail + 2) : nullptr);
                    float* dm_out = m.Dm + (size_t) total_entries * (size_t) N;
                    m.gemm.f16(m.h_e_h, m.dq_d, dm_out, ne, N, FF_R);
                    total_entries += ne;
                }
            }
            }
        }

        // Deterministic atomic-free gather-add of all owned experts into bo
        if (total_entries > 0) {
            std::fill(tok_counts.begin(), tok_counts.end(), 0);
            for (int32_t r = 0; r < total_entries; ++r) ++tok_counts[(size_t) row_tok[(size_t) r]];
            int32_t acc = 0;
            for (int64_t t = 0; t < T; ++t) {
                m.h_tok_off[t] = acc;
                acc += tok_counts[(size_t) t];
                tok_counts[(size_t) t] = m.h_tok_off[t];
            }
            m.h_tok_off[T] = acc;
            for (int32_t r = 0; r < total_entries; ++r) {
                const int32_t t = row_tok[(size_t) r];
                const int32_t dst = tok_counts[(size_t) t]++;
                m.h_tok_row[dst] = r;
                m.h_tok_w[dst] = row_w[(size_t) r];
            }
            if (cudaMemcpyAsync(m.tok_off_dev, m.h_tok_off, (size_t) (T + 1) * sizeof(int32_t),
                                cudaMemcpyHostToDevice, m.cs) != cudaSuccess ||
                cudaMemcpyAsync(m.tok_row_dev, m.h_tok_row, (size_t) total_entries * sizeof(int32_t),
                                cudaMemcpyHostToDevice, m.cs) != cudaSuccess ||
                cudaMemcpyAsync(m.tok_w_dev, m.h_tok_w, (size_t) total_entries * sizeof(float),
                                cudaMemcpyHostToDevice, m.cs) != cudaSuccess) {
                err = "tp2_prefill: gather-add index upload failed";
                return false;
            }
            tp2_gather_weighted_add_kernel<<<(unsigned) T, 256, 0, m.cs>>>(
                m.bo, m.Dm, m.tok_off_dev, m.tok_row_dev, m.tok_w_dev, T, (int) N);
        }

        // AllReduce FFN output across the 2 TP ranks -> identical bo -> identical R update!
        m.comm->allreduce_f32_bulk(m.rank, m.bo, (int) T, (int) N, m.cs);
        gr_write(m.R, m.bo, m.inj, HC, T, m.cs);

        if (m.rank == 0 && !tap_block_ && tap_rows > 0 && tap_slot[(size_t) l] >= 0) {
            strata::kernels::df2_tap_rows(m.R + tap_t0 * D,
                                          tap_dev_ + (size_t) tap_slot[(size_t) l] * (size_t) N,
                                          (int64_t) tap_layers_.size() * N, N, (int) HC, (int) tap_rows, m.cs);
        }
    }

    // Persist last token's R into ss.R and advance ss.ple_prev on BOTH ranks
    if (cudaMemcpyAsync(ss.R, m.R + (size_t) (T - 1) * (size_t) D, (size_t) D * sizeof(float),
                        cudaMemcpyDeviceToDevice, m.cs) != cudaSuccess) {
        err = "tp2_prefill: copy final R to ss.R failed";
        return false;
    }
    for (int64_t t = 0; t < T; ++t) {
        ss.ple_prev[0] = ss.ple_prev[1];
        ss.ple_prev[1] = (int32_t) tokens[c0 + t];
    }

    if (cudaStreamSynchronize(m.cs) != cudaSuccess) {
        err = std::string("tp2_prefill: chunk sync failed: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    if (m.comm->timed_out()) {
        err = "tp2_prefill: TP=2 AllReduce watchdog timed out";
        return false;
    }

    if (m.rank == 0) {
        if (m.i8_enabled && stats_.chunks == 0) {
            std::fprintf(stderr,
                         "[strata-tp2] STRATA_TP2_PREFILL_I8 first chunk (T=%lld): i8=%d (few=%d), fp16_fallback=%d, empty=%d\n",
                         (long long) T, i8_layers, i8_few_layers, gguf_fp16_layers, gguf_empty_layers);
        }
        if (tap_rows > 0 && on_taps && !on_taps(tap_dev_, tap_rows, p0 + tap_t0, err)) return false;
    }

    stats_.tokens += T;
    stats_.chunks += 1;
    stats_.ms_total += ms_since(t_chunk0);
    return true;
}

bool Tp2PrefillQ4::run(const int64_t* tokens, int64_t n, int64_t pos0,
                       Tp2PrefillQ4* peer, core::Tp2Worker* worker, std::string& err) {
    if (!p_ || !peer || !peer->p_ || !worker) {
        err = "tp2_prefill: run requires initialized Rank 0, Rank 1, and Tp2Worker";
        return false;
    }
    if (n <= 0) return true;
    const int64_t step = std::min(max_chunk_, peer->max_chunk_);
    for (int64_t c0 = 0; c0 < n; c0 += step) {
        if (should_stop && should_stop()) {
            err = "cancelled";
            return false;
        }
        const int64_t T = std::min(step, n - c0);
        const int64_t p0 = pos0 + c0;
        bool ok1 = false;
        std::string err1;
        worker->submit([&]() {
            ok1 = peer->run_chunk_rank(tokens, c0, T, p0, err1);
        });
        const bool ok0 = run_chunk_rank(tokens, c0, T, p0, err);
        worker->wait();
        if (!ok0) return false;
        if (!ok1) {
            err = err1.empty() ? "tp2_prefill: rank 1 failed" : err1;
            return false;
        }
        // #12799: invoke on_chunk only after both ranks have synchronized this chunk so
        // periodic conversation checkpoints capture consistent Rank 0 (ss) + Rank 1 (ss1) state.
        if (on_chunk) {
            ScopedCudaDev on0(p_->device);
            if (!on_chunk(p_->R, T, p0, err)) return false;
        }
    }
    return true;
}

}  // namespace strata::prefill
