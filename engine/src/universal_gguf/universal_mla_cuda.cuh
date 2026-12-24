// engine/src/universal_gguf/universal_mla_cuda.cuh
// CUDA 13.5 kernels for the glm-loop architecture (GLM-5.x): absorbed-MLA attention,
// DSA lightning indexer, and the loop-region gates. Complements universal_quant_cuda.cuh.
// Clean-room: written from the published GLM-5.4 architecture description; the Hadamard
// rotation of the indexer is skipped because it is orthogonal (dot(Hq, Hk) == dot(q, k)).
#pragma once

#include <cstdint>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace strata::universal::cuda {

// Store one MLA K-cache row from the wkv_a_mqa projection output [kv_lora + rope]:
// rms-norm the latent part, rope the tail (interleaved pairs), write fp16 at row `slot`.
void mla_store_kv(const float* kv_a_out, const float* kv_norm_w,
                  __half* k_cache, int slot, int pos,
                  int kv_lora, int rope_dim, float eps,
                  float freq_base, float freq_scale, cudaStream_t stream);

// Rope the per-head pe part of the wq_b output in place (layout [n_head][nope+rope]).
void mla_rope_q_pe(float* q_b_out, int n_head, int qk_head, int nope, int rope_dim,
                   int pos, float freq_base, float freq_scale, cudaStream_t stream);

// Assemble Qcur[n_head][kv_lora + rope] from the absorbed nope part (per-head gemv outputs,
// written head-major by the caller) and the (already roped) pe part of q_b_out.
void mla_assemble_q(const float* q_nope_absorbed, const float* q_b_out,
                    float* qcur, int n_head, int kv_lora, int nope, int rope_dim,
                    cudaStream_t stream);

// MLA decode attention over a K-only cache with optional selection and optional second bank.
//   - bank A (base): rows selected by `sel` (n_sel entries; pass 2 reuses pass-1 indices).
//   - bank B (window): ring cache of capacity `win_cap`, rows [win_start..pos] at p % win_cap.
//     Pass 1 passes k_win == nullptr. A position present in both banks contributes twice.
// Scores use rows of `row_width` (= kv_lora + rope); the output is the per-head weighted
// latent sum c[n_head][kv_lora] (the V pre-projection input).
void mla_attn_decode_f32(const float* qcur, const __half* k_base,
                         const int32_t* sel, int n_sel,
                         const __half* k_win, int win_start, int pos, int win_cap,
                         int row_width, float* scores_scratch, float* c_out,
                         int n_head, int kv_lora, float scale, cudaStream_t stream);

// DSA lightning indexer: layernorm(w,b) into `scratch`, rope the first `rope_dim`
// channels, then store fp16 at row `slot`.
void dsa_store_k(const float* idx_k_out, const float* nw, const float* nb,
                 float* scratch, __half* cache, int slot, int pos, int dim, int rope_dim,
                 float eps, float freq_base, float freq_scale, cudaStream_t stream);

// Rope the pe part (first rope_dim channels) of each indexer query head, in place.
void dsa_rope_q(float* q, int n_heads, int dim, int rope_dim, int pos,
                float freq_base, float freq_scale, cudaStream_t stream);

// DSA indexer scores: score[p] = sum_h w_h * dot(q_h, k_p[h]) for p in [0..pos].
// `q` is the indexer_attn_q_b output [n_heads*dim] with the pe part already roped.
// `w_proj` must be pre-scaled by the caller (1/sqrt(dim * n_heads)).
void dsa_scores(const float* q, const __half* k_cache, const float* w_proj,
                float* scores, int pos, int n_heads, int dim, cudaStream_t stream);

// Loop-region gate mix: cur = base + (cur - base) * beta  (per element).
void gate_mix_f32(float* cur, const float* base, float beta, int64_t n, cudaStream_t stream);

// Loop gate score: out = sigmoid(dot(w, x) + bias); x is the normalized residual stream.
void gate_beta_f32(const float* xnorm, const float* w, float bias, int64_t n, float* out,
                   cudaStream_t stream);

// Hakua mHC / Light-Cone v2.3 residual guard (ported from the DSV4.1 engine, defaults ON):
// C^1 soft-clamp + non-finite sanitizer, bit-identical to identity for |x| <= 32768.
// `mix` > 0 applies the doubly-stochastic shrinkage toward the mean with alpha = mix/1024.
void hp_sanitize_f32(float* x, int64_t n, int mix, cudaStream_t stream);

}  // namespace strata::universal::cuda
