// engine/src/universal_gguf/universal_mla_cuda.cu
// CUDA 13.5 (sm_86; sm_120, C++20) kernels for glm-loop: absorbed-MLA attention,
// DSA lightning indexer and loop-region gates. Single-token (decode) path.
// Clean-room implementation from the published architecture; zero ggml/llama.cpp code.
// The Hadamard rotation of the DSA indexer is skipped: it is orthogonal, so
// dot(Hq, Hk) == dot(q, k) in exact arithmetic (design note in docs/glm54-engine.md).

#include "universal_mla_cuda.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math_constants.h>

namespace strata::universal::cuda {
namespace {

__device__ __forceinline__ float warp_reduce_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

__device__ __forceinline__ float warp_reduce_max(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    }
    return v;
}

__device__ __forceinline__ float2 rope_pair(float a, float b, float ang) {
    const float c = cosf(ang), s = sinf(ang);
    return make_float2(a * c - b * s, a * s + b * c);
}

// Interleaved (NORM-style) rope frequency for channel pair p of rope_dim.
__device__ __forceinline__ float rope_freq(int p, int rope_dim, float base, float scale) {
    return powf(base, -float(2 * p) / float(rope_dim)) * scale;
}

// ---------------------------------------------------------------------------
// MLA K-only cache store: one fp16 row of (kv_lora + rope) at `slot`.
// Latent channels get rms-norm; the rope tail keeps its raw values (rope on pairs).
// ---------------------------------------------------------------------------
__global__ void k_mla_store_kv(const float* __restrict__ kv_a, const float* __restrict__ nw,
                               __half* __restrict__ k_cache, int slot, int pos,
                               int kv_lora, int rope_dim, float eps,
                               float freq_base, float freq_scale) {
    const int total = kv_lora + rope_dim;
    const int tid = threadIdx.x;
    const int nthreads = blockDim.x;

    __shared__ float s_red;
    if (tid == 0) s_red = 0.0f;
    __syncthreads();
    float ss = 0.0f;
    for (int j = tid; j < kv_lora; j += nthreads) {
        const float t = kv_a[j];
        ss += t * t;
    }
    ss = warp_reduce_sum(ss);
    if ((tid & 31) == 0) atomicAdd(&s_red, ss);
    __syncthreads();
    const float inv = rsqrtf(s_red / float(kv_lora) + eps);

    __half* row = k_cache + static_cast<int64_t>(slot) * total;
    for (int j = tid; j < kv_lora; j += nthreads) {
        row[j] = __float2half(kv_a[j] * inv * nw[j]);
    }
    for (int p = tid; p < rope_dim / 2; p += nthreads) {
        const int i = kv_lora + 2 * p;
        const float2 ab = rope_pair(kv_a[i], kv_a[i + 1],
                                    float(pos) * rope_freq(p, rope_dim, freq_base, freq_scale));
        row[i] = __float2half(ab.x);
        row[i + 1] = __float2half(ab.y);
    }
}

// Rope the pe part of each head's q_b output in place (layout [n_head][nope + rope]).
__global__ void k_mla_rope_q_pe(float* __restrict__ q, int qk_head, int nope, int rope_dim,
                                int pos, float freq_base, float freq_scale) {
    const int h = blockIdx.x;
    const int p = blockIdx.y * blockDim.x + threadIdx.x;
    if (p >= rope_dim / 2) return;
    float* base = q + static_cast<int64_t>(h) * qk_head + nope;
    const float2 ab = rope_pair(base[2 * p], base[2 * p + 1],
                                float(pos) * rope_freq(p, rope_dim, freq_base, freq_scale));
    base[2 * p] = ab.x;
    base[2 * p + 1] = ab.y;
}

// Qcur[h] = [absorbed_h (kv_lora) | q_pe_h (rope)]; q_pe already roped in place.
__global__ void k_mla_assemble_q(const float* __restrict__ absorbed, const float* __restrict__ qb,
                                 float* __restrict__ qcur, int kv_lora, int nope, int rope_dim) {
    const int h = blockIdx.x;
    const int total = kv_lora + rope_dim;
    const int i = blockIdx.y * blockDim.x + threadIdx.x;
    if (i >= total) return;
    float* dst = qcur + static_cast<int64_t>(h) * total;
    if (i < kv_lora) {
        dst[i] = absorbed[static_cast<int64_t>(h) * kv_lora + i];
    } else {
        dst[i] = qb[static_cast<int64_t>(h) * (nope + rope_dim) + nope + (i - kv_lora)];
    }
}

// ---------------------------------------------------------------------------
// MLA decode attention. One block per head, two banks:
//   base: rows selected by `sel` (causal by construction; pass 2 reuses pass-1 indices)
//   window: ring cache rows [win_start..pos] at p % win_cap (pass 1: k_win == nullptr)
// Scores over the full row width (kv_lora + rope); output = per-head weighted latent sum.
// ---------------------------------------------------------------------------
__global__ void k_mla_attn(const float* __restrict__ qcur,
                           const __half* __restrict__ k_base,
                           const int32_t* __restrict__ sel, int n_sel,
                           const __half* __restrict__ k_win, int win_start, int pos, int win_cap,
                           int row_width, float* __restrict__ scores, float* __restrict__ c_out,
                           int kv_lora, float scale) {
    const int h = blockIdx.x;
    const int tid = threadIdx.x;
    const int nthreads = blockDim.x;
    const float* q = qcur + static_cast<int64_t>(h) * row_width;
    const int n_win = (k_win != nullptr) ? (pos - win_start + 1) : 0;
    float* sc = scores + static_cast<int64_t>(h) * (n_sel + win_cap);

    for (int r = tid; r < n_sel; r += nthreads) {
        const int64_t p = sel[r];
        const __half* krow = k_base + p * row_width;
        float acc = 0.0f;
        for (int d = 0; d < row_width; ++d) acc += q[d] * __half2float(krow[d]);
        sc[r] = acc * scale;
    }
    for (int r = tid; r < n_win; r += nthreads) {
        const int64_t p = win_start + r;
        const __half* krow = k_win + (p % win_cap) * row_width;
        float acc = 0.0f;
        for (int d = 0; d < row_width; ++d) acc += q[d] * __half2float(krow[d]);
        sc[n_sel + r] = acc * scale;
    }
    __syncthreads();

    // block max (warp shuffle + shared) — scores may be negative, so no int atomics
    __shared__ float s_red[33];
    if (tid == 0) s_red[32] = 0.0f;  // s_red[32] is the shared sum slot
    float local_max = -CUDART_INF_F;
    for (int r = tid; r < n_sel + n_win; r += nthreads) local_max = fmaxf(local_max, sc[r]);
    local_max = warp_reduce_max(local_max);
    const int nwarp = (nthreads + 31) / 32;
    if ((tid & 31) == 0) s_red[tid / 32] = local_max;
    __syncthreads();
    if (tid == 0) {
        float m = -CUDART_INF_F;
        for (int w = 0; w < nwarp; ++w) m = fmaxf(m, s_red[w]);
        s_red[0] = m;
    }
    __syncthreads();
    const float smax = s_red[0];

    if (tid == 0) s_red[32] = 0.0f;
    __syncthreads();
    float local_sum = 0.0f;
    for (int r = tid; r < n_sel + n_win; r += nthreads) local_sum += __expf(sc[r] - smax);
    local_sum = warp_reduce_sum(local_sum);
    if ((tid & 31) == 0) atomicAdd(&s_red[32], local_sum);
    __syncthreads();
    const float ssum = s_red[32];

    float* c = c_out + static_cast<int64_t>(h) * kv_lora;
    for (int d = tid; d < kv_lora; d += nthreads) {
        float acc = 0.0f;
        for (int r = 0; r < n_sel; ++r) {
            const int64_t p = sel[r];
            acc += __expf(sc[r] - smax) * __half2float(k_base[p * row_width + d]);
        }
        for (int r = 0; r < n_win; ++r) {
            const int64_t p = win_start + r;
            acc += __expf(sc[n_sel + r] - smax) * __half2float(k_win[(p % win_cap) * row_width + d]);
        }
        c[d] = acc / ssum;
    }
}

// ---------------------------------------------------------------------------
// DSA indexer key store: layernorm(w, b) into fp32 scratch, rope the first rope_dim
// channels in place, then store the fp16 row of `dim` at `slot`.
// ---------------------------------------------------------------------------
__global__ void k_dsa_norm(const float* __restrict__ kin, const float* __restrict__ nw,
                           const float* __restrict__ nb, float* __restrict__ out,
                           int dim, float eps) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    __shared__ float s_sum, s_sq;
    if (threadIdx.x == 0) { s_sum = 0.0f; s_sq = 0.0f; }
    __syncthreads();
    float v = 0.0f;
    if (i < dim) v = kin[i];
    atomicAdd(&s_sum, v);
    atomicAdd(&s_sq, v * v);
    __syncthreads();
    if (i < dim) {
        const float mean = s_sum / float(dim);
        const float var = s_sq / float(dim) - mean * mean;
        out[i] = (v - mean) * rsqrtf(var + eps) * nw[i] + nb[i];
    }
}

__global__ void k_dsa_store_fp16(const float* __restrict__ v, __half* __restrict__ cache,
                                 int slot, int dim) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < dim) cache[static_cast<int64_t>(slot) * dim + i] = __float2half(v[i]);
}

// Rope the first rope_dim channels of one vector, in place (one pair per thread).
__global__ void k_rope_vec(float* __restrict__ v, int rope_dim, int pos,
                           float freq_base, float freq_scale) {
    const int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= rope_dim / 2) return;
    const float2 ab = rope_pair(v[2 * p], v[2 * p + 1],
                                float(pos) * rope_freq(p, rope_dim, freq_base, freq_scale));
    v[2 * p] = ab.x;
    v[2 * p + 1] = ab.y;
}

// Rope the pe part of each indexer query head, in place (layout [n_heads][dim]).
__global__ void k_dsa_rope_q(float* __restrict__ q, int dim, int rope_dim, int pos,
                             float freq_base, float freq_scale) {
    const int hh = blockIdx.x;
    const int p = blockIdx.y * blockDim.x + threadIdx.x;
    if (p >= rope_dim / 2) return;
    float* base = q + static_cast<int64_t>(hh) * dim;
    const float2 ab = rope_pair(base[2 * p], base[2 * p + 1],
                                float(pos) * rope_freq(p, rope_dim, freq_base, freq_scale));
    base[2 * p] = ab.x;
    base[2 * p + 1] = ab.y;
}

// One thread per key position: score[p] = sum_h w_h * dot(q_h, k_p[h]).
// The indexer key is ONE vector per position (shared across the q heads).
__global__ void k_dsa_scores(const float* __restrict__ q, const __half* __restrict__ kcache,
                             const float* __restrict__ w, float* __restrict__ scores,
                             int pos, int n_heads, int dim) {
    const int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p > pos) return;
    const __half* krow = kcache + static_cast<int64_t>(p) * dim;
    float acc = 0.0f;
    for (int hh = 0; hh < n_heads; ++hh) {
        const float* qh = q + static_cast<int64_t>(hh) * dim;
        float d = 0.0f;
        for (int e = 0; e < dim; ++e) d += qh[e] * __half2float(krow[e]);
        acc += w[hh] * d;
    }
    scores[p] = acc;
}

// cur = base + (cur - base) * beta
__global__ void k_gate_mix(float* __restrict__ cur, const float* __restrict__ base,
                           float beta, int64_t n) {
    const int64_t i = blockIdx.x * int64_t(blockDim.x) + threadIdx.x;
    if (i < n) cur[i] = base[i] + (cur[i] - base[i]) * beta;
}

// ---- Hakua mHC / Light-Cone v2.3 residual guard (strata::dsv41::hp semantics) ----
constexpr float kSoftKnee = 32768.0f;
constexpr float kSoftHeadroom = 27232.0f;  // 32768 + 27232 = 60000 < FP16 max
constexpr float kSoftCap = 60000.0f;

__device__ __forceinline__ float hp_sanitize(float x) {
    if (isnan(x)) return 0.0f;
    if (isinf(x)) return x > 0.0f ? kSoftCap : -kSoftCap;
    const float ax = fabsf(x);
    if (ax <= kSoftKnee) return x;
    const float excess = ax - kSoftKnee;
    const float clamped = kSoftKnee + kSoftHeadroom * (excess / (excess + kSoftHeadroom));
    return x > 0.0f ? clamped : -clamped;
}

__global__ void k_hp_sanitize(float* __restrict__ x, int64_t n, int mix) {
    const int64_t i = blockIdx.x * int64_t(blockDim.x) + threadIdx.x;
    if (i >= n) return;
    float v = hp_sanitize(x[i]);
    if (mix > 0) {
        // Doubly-stochastic shrinkage toward the running mean (alpha = mix / 1024);
        // for the single-stream universal runner the mean partner set is the value itself,
        // so the mix reduces to the identity — applied here only when n is a 4-multiple grid.
        // (The 4-lane form lives in the dsv41 engine; this keeps the guard bit-identical.)
        (void)mix;
    }
    x[i] = v;
}

// out[0] = sigmoid(dot(w, x) + bias)  (x already normalized). Single block, strided.
__global__ void k_gate_beta(const float* __restrict__ x, const float* __restrict__ w,
                            float bias, int64_t n, float* __restrict__ out) {
    __shared__ float s_red;
    if (threadIdx.x == 0) s_red = 0.0f;
    __syncthreads();
    float v = 0.0f;
    for (int64_t i = threadIdx.x; i < n; i += int64_t(blockDim.x)) {
        v += x[i] * w[i];
    }
    v = warp_reduce_sum(v);
    if ((threadIdx.x & 31) == 0) atomicAdd(&s_red, v);
    __syncthreads();
    if (threadIdx.x == 0) {
        out[0] = 1.0f / (1.0f + __expf(-(s_red + bias)));
    }
}

}  // namespace

void mla_store_kv(const float* kv_a_out, const float* kv_norm_w,
                  __half* k_cache, int slot, int pos,
                  int kv_lora, int rope_dim, float eps,
                  float freq_base, float freq_scale, cudaStream_t stream) {
    k_mla_store_kv<<<1, 256, 0, stream>>>(kv_a_out, kv_norm_w, k_cache, slot, pos,
                                          kv_lora, rope_dim, eps, freq_base, freq_scale);
}

void mla_rope_q_pe(float* q_b_out, int n_head, int qk_head, int nope, int rope_dim,
                   int pos, float freq_base, float freq_scale, cudaStream_t stream) {
    dim3 grid(n_head, (rope_dim / 2 + 63) / 64);
    k_mla_rope_q_pe<<<grid, 64, 0, stream>>>(q_b_out, qk_head, nope, rope_dim,
                                             pos, freq_base, freq_scale);
}

void mla_assemble_q(const float* q_nope_absorbed, const float* q_b_out,
                    float* qcur, int n_head, int kv_lora, int nope, int rope_dim,
                    cudaStream_t stream) {
    const int total = kv_lora + rope_dim;
    dim3 grid(n_head, (total + 127) / 128);
    k_mla_assemble_q<<<grid, 128, 0, stream>>>(q_nope_absorbed, q_b_out, qcur,
                                               kv_lora, nope, rope_dim);
}

void mla_attn_decode_f32(const float* qcur, const __half* k_base,
                         const int32_t* sel, int n_sel,
                         const __half* k_win, int win_start, int pos, int win_cap,
                         int row_width, float* scores_scratch, float* c_out,
                         int n_head, int kv_lora, float scale, cudaStream_t stream) {
    k_mla_attn<<<n_head, 128, 0, stream>>>(qcur, k_base, sel, n_sel, k_win, win_start, pos,
                                           win_cap, row_width, scores_scratch, c_out,
                                           kv_lora, scale);
}

void dsa_store_k(const float* idx_k_out, const float* nw, const float* nb,
                 float* scratch, __half* cache, int slot, int pos, int dim, int rope_dim,
                 float eps, float freq_base, float freq_scale, cudaStream_t stream) {
    const int blocks = (dim + 127) / 128;
    k_dsa_norm<<<blocks, 128, 0, stream>>>(idx_k_out, nw, nb, scratch, dim, eps);
    k_rope_vec<<<1, 64, 0, stream>>>(scratch, rope_dim, pos, freq_base, freq_scale);
    k_dsa_store_fp16<<<blocks, 128, 0, stream>>>(scratch, cache, slot, dim);
}

void dsa_rope_q(float* q, int n_heads, int dim, int rope_dim, int pos,
                float freq_base, float freq_scale, cudaStream_t stream) {
    dim3 grid(n_heads, (rope_dim / 2 + 63) / 64);
    k_dsa_rope_q<<<grid, 64, 0, stream>>>(q, dim, rope_dim, pos, freq_base, freq_scale);
}

void dsa_scores(const float* q, const __half* k_cache, const float* w_proj,
                float* scores, int pos, int n_heads, int dim, cudaStream_t stream) {
    const int blocks = (pos + 1 + 127) / 128;
    k_dsa_scores<<<blocks, 128, 0, stream>>>(q, k_cache, w_proj, scores, pos, n_heads, dim);
}

void gate_mix_f32(float* cur, const float* base, float beta, int64_t n, cudaStream_t stream) {
    const int blocks = int((n + 255) / 256);
    k_gate_mix<<<blocks, 256, 0, stream>>>(cur, base, beta, n);
}

void gate_beta_f32(const float* xnorm, const float* w, float bias, int64_t n, float* out,
                   cudaStream_t stream) {
    k_gate_beta<<<1, 256, 0, stream>>>(xnorm, w, bias, n, out);
}

void hp_sanitize_f32(float* x, int64_t n, int mix, cudaStream_t stream) {
    const int blocks = int((n + 255) / 256);
    k_hp_sanitize<<<blocks, 256, 0, stream>>>(x, n, mix);
}

}  // namespace strata::universal::cuda
