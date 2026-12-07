// src/ling32/ling32_kernels.hpp - host-callable launchers of the Ling-3.2-Air CUDA kernels (ling32_kernels.cu).
// Activations are float32 [tokens, features], row major.  A "Q8 activation" is the Q8_1 / 64-wide form the S_K dot products use.
#pragma once

#include <cuda_runtime.h>

#include <cstdint>

#include "ling32_latent.hpp"

namespace strata::ling32 {
// One routed-expert slab: Section 4 body at off (16 KiB aligned): fp16 S_xd[I], then W_gu [2I, D] (gu_code), at dn_off W_dn [D, I] (dn_code).
struct ExpertDesc {
    uint64_t off;
    int gu_code, dn_code, dn_off, body_bytes;
};
}  // namespace strata::ling32

#include <atomic>
#include <cstdio>
#include <cstdlib>
namespace strata::ling32::gpu {

// ---- device limits and loud failures (a sticky error from a failed attribute call used to surface much later as silently wrong results)
// ---- programmatic dependent launch (sm_90+): a kernel launched through launch_pdl may start while the previous kernel of the stream is still running; it must call dev::pdl_wait() before it reads
// anything the previous kernels wrote (weights may be prefetched before).  Off (plain launches) unless the engine switches it on.
inline bool g_pdl_on = false;
#if !defined(STRATA_USE_HIP) && !defined(STRATA_USE_SYCL)
template <typename... KA, typename... A>
inline void launch_pdl(void (*k)(KA...), dim3 g, dim3 b, size_t smem, cudaStream_t s, A... a) {
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = g; cfg.blockDim = b; cfg.dynamicSmemBytes = smem; cfg.stream = s;
    cudaLaunchAttribute at[1];
    at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = at; cfg.numAttrs = g_pdl_on ? 1 : 0;
    cudaLaunchKernelEx(&cfg, k, static_cast<KA>(a)...);
}
#elif defined(STRATA_USE_SYCL)
// SYCL: no kernel pointers, no programmatic dependent launch (kernels are SYCL lambdas inside the launchers of src/ling32/sycl/)
#else
template <typename... KA, typename... A>
inline void launch_pdl(void (*k)(KA...), dim3 g, dim3 b, size_t smem, cudaStream_t s, A... a) { hipLaunchKernelGGL(k, g, b, smem, s, static_cast<KA>(a)...); }
#endif

inline int device_smem_optin() {   // the largest dynamic shared memory a block may request on the current device (opt-in); 64 KiB where the query is not available
#if defined(STRATA_USE_HIP) || defined(STRATA_USE_SYCL)
    return 64 * 1024;
#else
    static std::atomic<int> cache[64];
    int dev = 0;
    cudaGetDevice(&dev);
    int v = cache[dev & 63].load();
    if (v > 0) return v;
    int x = 0;
    if (cudaDeviceGetAttribute(&x, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) != cudaSuccess || x <= 0) { cudaGetLastError(); x = 48 * 1024; }
    cache[dev & 63].store(x);
    return x;
#endif
}
inline void check_cuda(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "ling32: %s failed: %s\n", what, cudaGetErrorString(e));
        std::abort();
    }
}
// dynamic shared memory above 48 KiB needs an opt-in per kernel; total = dynamic + the kernel's static shared bytes
template <class F>
inline void set_dyn_smem(F kern, size_t dyn_bytes, size_t static_bytes, const char* what) {
    if (dyn_bytes + static_bytes > static_cast<size_t>(device_smem_optin())) {
        std::fprintf(stderr, "ling32: %s needs %zu bytes of shared memory per block, this device allows %d\n", what, dyn_bytes + static_bytes, device_smem_optin());
        std::abort();
    }
    check_cuda(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(dyn_bytes)), what);
}
// One weight stage or two (the tensor-core prefill GEMMs, L32-SPARK): true when the single-stage variant keeps MORE blocks resident per SM than the double-buffered one (measured with the occupancy API),
// i.e. on an SM with ~100 KB of shared memory (sm_86 / sm_89 / sm_120 / sm_121) for the S6 / S8 trunk blocks, never on an SM that already fits two double-buffered blocks (sm_80 / sm_90: 164 / 228 KB).
// STRATA_L32_TC_STAGES=1 / 2 forces one / two stages (A/B).  A variant whose shared memory exceeds the device's per-block limit is never chosen.
template <class F2, class F1>
inline bool prefer_one_stage(F2 kern2, size_t smem2, F1 kern1, size_t smem1, int threads) {
    if (const char* e = std::getenv("STRATA_L32_TC_STAGES")) {
        if (e[0] == '1') return true;
        if (e[0] == '2') return false;
    }
    const size_t lim = static_cast<size_t>(device_smem_optin());
    if (smem2 > lim) return true;
    if (smem1 > lim) return false;
    cudaFuncSetAttribute(kern2, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem2));
    cudaFuncSetAttribute(kern1, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem1));
    int o2 = 0, o1 = 0;
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&o2, kern2, threads, smem2);
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&o1, kern1, threads, smem1);
    return o1 > o2;
}
extern int g_w2_nt;    // AMD WMMA GEMMs: tokens per block of the trunk GEMM = 16 x this (2 or 4; 0 = by the device: 4 on gfx12); STRATA_L32_W2_NT
extern int g_w2_pack;   // AMD trunk GEMM from a coalesced repack of the S8 weights (bit-identical to the unpacked one): 1 on, 0 off, -1 = by the device (on for gfx12); STRATA_L32_W2_PACK
extern int g_w2_etn;   // AMD WMMA routed experts: pairs per tile = 16 x this (1 or 2; 0 = by the device: 2 on gfx12); STRATA_L32_W2_ETN
extern int g_kda_chunk_force;   // tests: 0 = by the device (32 where the 91 KiB of the 32-token chunk fit, else 16), 16 or 32 = that chunk length

// Makes `d` the current CUDA device for a scope (stage contexts and stores run on their own device).
struct DeviceGuard {
    int prev = -1;
    explicit DeviceGuard(int d) {
        cudaGetDevice(&prev);
        if (prev != d) cudaSetDevice(d); else prev = -1;
    }
    ~DeviceGuard() {
        if (prev >= 0) cudaSetDevice(prev);
    }
    DeviceGuard(const DeviceGuard&) = delete;
    DeviceGuard& operator=(const DeviceGuard&) = delete;
};

// One 64-wide Q8_1 block: int8 q[64], d = amax / 127, s = d * sum(q).  72 B (the CPU BlockQ8_1_G64 is padded to 128 B).
struct Q8Blk {
    int8_t qs[64];
    float d;
    float s;
};
static_assert(sizeof(Q8Blk) == 72, "Q8Blk is 72 B");

// y = Q8_1(x) with an FWHT-128 first when `fwht` (K % 128 == 0), else plain Q8_1 (K % 64 == 0).  out: [M, K/64] blocks.
void quant_q8(const float* x, Q8Blk* out, int M, int K, bool fwht, cudaStream_t s);
// y = x @ H128 per 128-block, float out (the float-activation form of the routed experts' input).
void fwht128(const float* x, float* y, int M, int K, cudaStream_t s);

// out[t][row] (+)= dot(W_row, act_t) for W an S4_K / S5_K / S6_K / S8_K matrix [rows, K] (K % 256 == 0, row-contiguous superblocks),
// t < N.  act is Q8Blk [N][K/64] (act_q8) or float [N][K].  code = 4, 5, 6 or 8.
// Packed S8_K for decode: repack_s8 turns the superblock layout into q int8 [rows][K] + fp32 group scales [rows][K / 64]; gemv_s8p is the GEMV over it (float activations, N < tensor-core threshold)
void repack_s8(const uint8_t* W, int rows, int K, int8_t* q, float* sc, cudaStream_t s);
void gemv_s8p(const int8_t* q, const float* sc, int rows, int K, const float* x, int N, float* out, int out_stride, bool accumulate, cudaStream_t s);
// Packed S8_K (single-token decode, float activations): repack once at load, then gemv_s8p1 is bit-identical to gemv_sk and reads the weights with aligned wide loads
void gemv_s8p1(const int8_t* q, const float* ep, int rows, int K, const float* x, float* out, bool accumulate, cudaStream_t s);
// Tensor-core GEMM (wmma, fp16 tiles, fp32 accumulate) for float activations; gemv_sk routes there when N >= g_tc_min_n (> 0).
extern int g_tc_min_n;
extern int g_tc_mode;   // precision of the tensor-core paths: bit 0 = three-term activation split, bit 1 = fresh accumulator per MMA
void gemm_sk_tc(const uint8_t* W, int code, int rows, int K, const float* x, int N, float* out, int out_stride, bool accumulate, cudaStream_t s);
void gemv_sk(const uint8_t* W, int code, int rows, int K, const void* act, bool act_q8, int N, float* out, int out_stride, bool accumulate,
             cudaStream_t s);
// out[t][row] = dot(W_row, x_t) for a float32 matrix [rows, K] (routers, b_proj, g_proj).
void gemv_f32(const float* W, int rows, int K, const float* x, int N, float* out, cudaStream_t s);

// y = x * rsqrt(mean(x^2) + eps) [* gamma]; gamma may be null (the lookahead routers' unit RMSNorm).
void rmsnorm(const float* x, const float* gamma, float eps, float* y, int N, int D, cudaStream_t s);
// x[t] = dequant(row ids[t]) of an S8_K [V, D] table.
void embed_s8k(const uint8_t* W, int D, const int* ids, int N, float* x, cudaStream_t s);

// ---- KDA (ling32_layers.cu).  proj: [N, ps] with q | k | v | f | g stacked along the features (ps = 5C); conv_hist [3][C][3] is read and updated.
// hist_ext (speculative verify): when set, [3 which][C][ext_len] receives the raw sequence [old 3 history values, the N projection rows] so that the history after any
// accepted prefix can be rebuilt (kda_rollback); ext_len >= 3 + N
void kda_prep(const float* proj, int ps, const float* qconv, const float* kconv, const float* vconv, float* conv_hist, float* qn, float* kn, float* vc, int N, int H, int hd,
              cudaStream_t s, float* hist_ext = nullptr, int ext_len = 0);
// S [H, hd, hd] is read and updated in place; out [N, H*hd] is the gated, normed head output (before o_proj).
// kda_prep + kda_step + the history update in one kernel (the sequential recurrence only: decode and verify batches)
void kda_step_fused(float* S, const float* proj, int proj_stride, const float* qw, const float* kw, const float* vw, float* hist, const float* beta_raw, const float* A_log, const float* dt_bias,
                    const float* o_norm, float lower_bound, float eps, float* out, int N, int H, int hd, cudaStream_t s, float* snap = nullptr, float* hist_ext = nullptr, int ext_len = 0,
                    const float* b_proj = nullptr, const float* hvec = nullptr, int Dm = 0);   // b_proj != nullptr (N == 1): beta_raw is computed inside (row h of b_proj . hvec), bit-identical to gemv_f32
void kda_step(float* S, const float* qn, const float* kn, const float* vc, const float* f_raw, int f_stride, const float* g_raw, int g_stride, const float* beta_raw,
              const float* A_log, const float* dt_bias, const float* o_norm, float lower_bound, float eps, float* out, int N, int H, int hd, bool chunked, cudaStream_t s,
              float* snap = nullptr, float* scratch = nullptr, size_t scratch_floats = 0);
// scratch (chunk-parallel form, N > 1, no snap): the state-independent part of every chunk is computed by one block per (head, chunk) into it (kda_chunk_scratch_floats(N, H, hd) floats), then a sequential kernel walks the chunks; same numbers as the one-kernel form (nullptr)
size_t kda_chunk_scratch_floats(int N, int H, int hd);
// snap (speculative verify, N > 1, sequential recurrence only): [N - 1][H*hd*hd] receives S after token t for t = 0 .. N - 2 (S itself ends after token N - 1)
// chunked: N > 1 tokens go through the chunk-parallel float32 form (32-token chunks), more accurate than the sequential recurrence on long prompts; N == 1 is always the exact one-step recurrence

// ---- absorbed MLA.  cache: fp16 (or fp32 with cache_f32) [max_ctx, kv_lora + rope] latent rows [RMSNorm(c) | rope(k_pe)]; rope_f32: float32 angles like a float32 framework.
// d_pos0: DEVICE scalar, the position of the first token of the call (so that a captured CUDA graph can be replayed at the next position)
// Rope positions (pictures, M-RoPE): the cache row of token t is still d_pos0 + t; the angle of rotary pair j uses
//   d_mpos != null: d_mpos[t * 3 + axis(j)]   (device int [N, 3] = T, H, W; axis(j) = j < 24 ? (j even ? H : W) : T)
//   else:           d_pos0 + t + *d_rdelta    (d_rdelta may be null = 0; text after a prompt that carried pictures)
// With both null the kernel is the plain text one, bit for bit.
// fmt: the cache precision (ling32_latent.hpp; max_ctx fixes the plane offsets of the Q8 layout); emul_lat / emul_pe: study rounding of an fp32 cache (see emul_parse), 0 = exact.
void mla_prep(float* q, const float* ckv, int ckv_stride, const float* kva_ln, void* cache, const int* d_pos0, int N, int H, int nope, int rope, int kv_lora, double theta, float eps,
              LatentFmt fmt, int max_ctx, int emul_lat, int emul_pe, bool rope_f32, cudaStream_t s, const int* d_mpos = nullptr, const int* d_rdelta = nullptr);
// x[t] = emb[t] for the tokens with flag[t] != 0 (picture embeddings replace the placeholder rows); emb float [N, D], flag uint8 [N]
void embed_override(float* x, const float* emb, const uint8_t* flag, int N, int D, cudaStream_t s);
void mla_qabs(const float* q, const uint16_t* wk_b, float* qabs, int N, int H, int nope, int rope, int kv_lora, cudaStream_t s);
void mla_attn(const float* qabs, const float* q, const void* cache, const int* d_pos0, float* ctx, int N, int H, int nope, int rope, int kv_lora, float scale, bool cache_f32, cudaStream_t s);
// Strata's own latent-attention kernel (strata/kernels/mla_latent_attn.hpp) behind the same arguments as mla_attn.  mode: 1 scalar fp32, 2 tensor cores with hi/lo split
// (about fp32 accuracy), 3 tensor cores fp16 operands (fast, lossy).  The scratch buffer comes from the caller: size it with mla_attn_fast_workspace (max over 1..n_max tokens).
size_t mla_attn_fast_workspace(int n_max, int H, int nope, int rope, int kv_lora, int max_ctx, LatentFmt fmt, int mode);
void mla_attn_fast(const float* qabs, const float* q, const void* cache, const int* d_pos0, float* ctx, int N, int H, int nope, int rope, int kv_lora, float scale, LatentFmt fmt,
                   int max_ctx, int mode, void* ws, size_t ws_bytes, cudaStream_t s, const void* cache_old = nullptr, int recent = 0);
// study (age-mixed cache, fp32 only): the rows of mla_prep rounded by emul_lat / emul_pe into a second cache; the attention then reads slots older than the newest N (the recent count) from it
void mla_prep_old(const float* ckv, int ckv_stride, const float* kva_ln, void* cache_old, const int* d_pos0, int N, int nope, int rope, int kv_lora, double theta, float eps, int max_ctx, int emul_lat, int emul_pe,
                  bool rope_f32, cudaStream_t s, const int* d_mpos = nullptr, const int* d_rdelta = nullptr);
void mla_out(const float* ctx, const uint16_t* wv_b, const float* gate_logit, float* out, int N, int H, int vhead, int kv_lora, cudaStream_t s);
#if defined(STRATA_USE_HIP)
// ---- expanded-form MLA prefill on AMD (WMMA), ling32_mla_exp_hip.cu: per-head K / V projected per key slab, 192-deep scores.  q [N][H][192] (nope, rope; as mla_prep leaves it), cache cfmt 0: fp32 [kv][lat_stride = 576],
// cfmt 3: the f16x2 planes (row = [hi[576] | lo[576]] halves, lat_stride = 1152 halves),
// wk16 / wv16 = the BF16 wk_b / wv_b as fp16 x 256 (mla_exph_convert_weights), gate [N][H] logits, out [N][H][128] (times sigmoid(gate)); pos0 = cache position of token 0 (host).
bool mla_exph_ok(int nope, int rope, int vhead, int kv_lora);
size_t mla_exph_workspace_bytes(int nmax, int H, int slab);
void mla_exph_convert_weights(const uint16_t* bf16_in, size_t n, uint16_t* fp16_out, cudaStream_t s);
void mla_exph_prefill(const float* q, const void* cache, int lat_stride, int cfmt, const uint16_t* wk16, const uint16_t* wv16, const float* gate, float* out, int N, int H, int pos0, float scale, void* ws,
                      size_t ws_bytes, int slab, cudaStream_t s);
#else
// Expanded-form MLA for long prefill chunks (ling32_mla_exp.cu): per-head K / V projected from the latent cache slab by slab (fixed workspace), attention with 192-deep scores; the result is out [N][H][vhead]
// already multiplied by sigmoid(gate), i.e. what mla_attn_fast + mla_out give.  Weights: wk16 / wv16 = the BF16 wk_b / wv_b converted by mla_exp_convert_weights (fp16 x 256).  Geometry 128 / 64 / 128 / 512 only.
bool mla_exp_ok(int nope, int rope, int vhead, int kv_lora);
size_t mla_exp_workspace_bytes(int nmax, int H, int slab);
void mla_exp_convert_weights(const uint16_t* bf16_in, size_t n, uint16_t* fp16_out, cudaStream_t s);
void mla_exp_prefill(const float* q, const float* cache, int lat_stride, const uint16_t* wk16, const uint16_t* wv16, const float* gate, float* out, int N, int H, int pos0, float scale, void* ws,
                     size_t ws_bytes, int slab, cudaStream_t s);
#endif

// ---- ALF-LB router and ranking.  logits [N, E] (+ add_bias, the lookahead router's bias); out_idx [N, top_n] best first; out_w [N, top_n] when weights is set.
// Fused decode router (N = 1): rmsnorm + fp32 gate GEMV + ALF-LB top-8 in one launch, bit-identical to the three kernels. router_fused_ok: the shapes it supports (Ling-3.2-Air).
bool router_fused_ok(int D, int E, int n_group, int top_n, int topk_group);
void router_fused(const float* x, const float* gamma, float eps, float* cur, const float* gate_w, const float* sel_bias, float* rlog, unsigned int* counter, int topk_group, float scale, int* out_idx,
                  float* out_w, int N, cudaStream_t s);   // N <= 16 tokens: token t uses row t of x / cur / the outputs; the counter array needs N entries
extern int g_alflb_ref;   // 1: use the one-warp reference routing kernel (tests); 0 (default): the one-block-per-token kernel with the same results
extern int g_alflb_look;   // 1: the lookahead lists (top_n > 8) also use the parallel kernel (default: HIP 1, CUDA 0; STRATA_L32_ALFLB_LOOKAHEAD)
void alflb_route(const float* logits, const float* add_bias, const float* sel_bias, int E, int n_group, int topk_group, int top_n, float scale, bool weights, int* out_idx,
                 float* out_w, int N, cudaStream_t s);
// dynamic expert skip (opt-in, not exact): drop the routed experts below tau of a token's routing weight (see the kernel); the dropped slot repeats the token's top expert with weight 0
void prune_experts(int* ridx, float* rw, int N, int top_k, float tau, cudaStream_t s);

// ---- SwiGLU with the per-layer clamp (lim <= 0: none)
// out[t][r] = swiglu(gate_r . x_t, up_r . x_t) over two S8_K matrices in one pass; float activations, N <= 16 per launch group
void gemv2_swiglu_s8(const uint8_t* Wg, const uint8_t* Wu, int rows, int K, const float* act, int N, float lim, bool post_silu, float* out, int out_stride, cudaStream_t s);
void swiglu(const float* g, int g_stride, const float* u, int u_stride, float lim, bool post_silu, float* out, int out_stride, int N, int I, cudaStream_t s);

// ---- routed experts (pair p = token * top_k + slot).  act: Q8Blk [N][D/64] / float [N][D].
// slab_ptrs: optional device table indexed by the global expert id (layer_base + idx); entry = the slab's address wherever it lives (VRAM, pinned host memory, a mapped file). nullptr: sec4 + desc.off.
void moe_gu(const uint8_t* sec4, const ExpertDesc* desc, int layer_base, const int* idx, int N, int top_k, int E, int D, int I, const void* act, bool act_q8, float* gu, cudaStream_t s,
            const uint8_t* const* slab_ptrs = nullptr);
// a = swiglu(gu) / S_xd -> FWHT-128 -> Q8_1 (out Q8Blk [P][I/64]) or float [P][I]
void moe_act(const uint8_t* sec4, const ExpertDesc* desc, int layer_base, const int* idx, const float* gu, int N, int top_k, int I, float lim, bool post_silu, void* out, bool out_q8,
             cudaStream_t s, const uint8_t* const* slab_ptrs = nullptr);
void moe_dn(const uint8_t* sec4, const ExpertDesc* desc, int layer_base, const int* idx, int N, int top_k, int E, int D, int I, const void* act, bool act_q8, float* ye, cudaStream_t s,
            const uint8_t* const* slab_ptrs = nullptr);

// ---- routed experts for token batches, grouped by expert (ling32_moe_tc.cu): the pairs are sorted by expert, each slab is read once per batch, tensor-core tiles of 16 pairs.
// Float activations only.  A null slab address writes nothing.  Output rows are the pair index (p = token * top_k + slot), like moe_gu / moe_dn.
struct MoeTcWork {
    int *perm = nullptr, *tile_e = nullptr, *tile_j = nullptr, *exp_start = nullptr, *exp_cnt = nullptr, *ntiles = nullptr;
    int max_tiles = 0, n_exp = 0;
};
bool moe_tc_alloc(MoeTcWork& w, int max_pairs, int n_exp);
void moe_tc_free(MoeTcWork& w);
// The routed experts of ONE token (top 8, I = 768) in one persistent kernel: gate/up, swiglu + S_xd + FWHT-128, down; bit-identical to moe_gu + moe_act + moe_dn with float activations. ctr: 32 zeroed ints (self-resetting)
bool moe_experts_fused_ok(int top_k, int D, int I);
void moe_experts_fused(const uint8_t* sec4, const ExpertDesc* desc, int layer_base, const int* idx, int top_k, int D, int I, const float* act_in, float lim, bool post_silu, float* gu, float* ye, int* ctr,
                       const uint8_t* const* slab_ptrs, cudaStream_t s);
void set_moe_max_code(int code);   // the largest S_K code among the routed experts (4, 5, 6 or 8): sizes the shared memory of the grouped-expert tiles
void moe_tc_route(const MoeTcWork& w, const int* idx, int P, cudaStream_t s);
void moe_tc_gu(const MoeTcWork& w, const uint8_t* sec4, const ExpertDesc* desc, int layer_base, const uint8_t* const* slab_ptrs, int P, int top_k, int D, int I, const float* x, float* gu, cudaStream_t s, bool low_codes = false);   // low_codes: the layer has 2 / 3-bit experts (the MTP sidecar): AMD launches the two extra decoders
void moe_tc_dn(const MoeTcWork& w, const uint8_t* sec4, const ExpertDesc* desc, int layer_base, const uint8_t* const* slab_ptrs, int P, int top_k, int D, int I, const float* act, float* ye, cudaStream_t s, bool low_codes = false);
// x[t] = (x[t] + ysh[t]) + sum_k w[t][k] * ye[t * top_k + k]   (ysh optional: the shared expert's output when it ran on a second stream)
// moe_combine followed by the next layer's input rmsnorm (gamma, eps) into hout: bit-identical to the two kernels; D <= 4096
void moe_combine_norm(float* x, const float* ye, const float* w, int N, int top_k, int D, cudaStream_t s, const float* ysh, const float* gamma, float eps, float* hout);
void moe_combine(float* x, const float* ye, const float* w, int N, int top_k, int D, cudaStream_t s, const float* ysh = nullptr);

void argmax_rows(const float* logits, int N, int V, int* out, cudaStream_t s);

// ---- Bailing Loop Adapter (LingLoop)
// Weightless FP32 RMSNorm (eps = 1e-6) over `rows` rows of length D.
void loop_rms_stack(const float* src, float* dst, int rows, int D, cudaStream_t s);
// Depth attention reader over prev_states [core_len, N, D] and key_stack [core_len, N, D] with msg_query [2, D].
void loop_depth_read(const float* prev_states, const float* key_stack, const float* msg_query, float* out_attn, float* out_ffn, int core_len, int N, int D, cudaStream_t s);
// Cross-pass gate input concatenation: cat[t] = [rms_norm(x[t], 1e-6), rms_norm(msg[t], 1e-6)] of shape [N, 2*D].
void loop_gate_prep(const float* x, const float* msg, float* cat, int N, int D, cudaStream_t s);
// Cross-pass gate application: out[i] = (x[i] - tanh(forget_pre[i]) * x[i]) + tanh(gain_pre[i]) * msg[i].
void loop_gate_apply(const float* x, const float* msg, const float* gain_pre, const float* forget_pre, float* out, int n, cudaStream_t s);

#if defined(STRATA_USE_HIP)
// AMD WMMA paths: the activations are split into fp16 hi / lo (/ mid) rows first (scratch per stream).  Returns the hi array; lo = hi + *dl, mid = hi + *dm (halves).
const void* w2_split_acts(const float* x, size_t rows_n, int K, int mode, cudaStream_t s, size_t* dl, size_t* dm);
// reserve the scratch of a stream now (a stream capture must not allocate)
void w2_reserve(cudaStream_t s);
#endif

}  // namespace strata::ling32::gpu
