// src/q4lite/q4_gdn.hpp - the GatedDeltaNet token mixer of Qwen4-35B-A3B on the Flash-Next kernels (compiled at the q4_lite geometry).
//
// Everything here takes the OUTPUTS OF THE PROJECTIONS as float32 device buffers (the projections themselves, in_proj_qkv / in_proj_z / in_proj_a /
// in_proj_b and out_proj, are the engine's GEMVs) and produces the gated-RMSNorm output y [N, value_dim] that feeds out_proj.
//
//   qkv [N, conv_dim]   in_proj_qkv rows  [q (hk*S) | k (hk*S) | v (hv*S)]
//   z   [N, value_dim]  in_proj_z
//   a   [N, hv]         in_proj_a (raw)   gate  = -exp(A_log) * softplus(a + dt_bias)
//   b   [N, hv]         in_proj_b (raw)   beta  = sigmoid(b)
//   y   [N, value_dim]  rmsnorm(o) * norm_w * sigmoid(z)       (output_gate_type sigmoid; norm_w is the plain HF weight, not 1 + w)
//
// Layout of the carried state (opaque to the caller, only the sizes matter): S  [S rows][hv][S cols] fp32 (hv*S*S floats), conv history [conv_dim][3] fp32.
// The q/k <-> value head pairing is a COMPILE switch of the kernels (STRATA_GDN_PAIR_GROUPED, include/strata/kernels/gdn_pairing.hpp): the q4lite build defines it.
//
// Calls: gdn_run (state advanced: decode N = 1, any prefill chunk), gdn_verify + gdn_commit (speculative window of up to 16 tokens: verify writes the outputs
// and NO state, commit replays the first n_keep tokens into the state - Flash-Next's rollback design, no per-token snapshots).
#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <string>

namespace strata::q4lite {

struct GdnShape {
    int hk = 16, hv = 32, S = 128, conv_k = 4;
    int conv_dim() const { return 2 * S * hk + S * hv; }
    int val_dim() const { return S * hv; }
};

inline constexpr int kGdnVerifyMax = 16;   // tokens of a verify window (kernels/window_limits.hpp: kWindowMaxT on CUDA)
inline constexpr int kGdnVerifyWideMax = 64;   // Blackwell Wide-32/64 linear suffix verify window (24+ GiB cards)

// bytes of the carried state of one layer
size_t gdn_state_bytes(const GdnShape& s);       // FP32 recurrent S: hv * S * S * 4
size_t gdn_state_bytes_bf16(const GdnShape& s);  // BF16 recurrent S: hv * S * S * 2 (C32/C64 fast mode)
size_t gdn_hist_bytes(const GdnShape& s);        // conv history: conv_dim * (conv_k - 1) * 4
bool gdn_bf16_enabled();                         // STRATA_HALO_Q4 (fast form only): 30 MiB/slot BF16 recurrent state for S >= 2

struct GdnWeights {                          // device pointers, all fp32
    const float* conv = nullptr;             // [conv_dim][conv_k]   (HF conv1d.weight [conv_dim, 1, k])
    const float* ssm_a = nullptr;            // [hv]  = -exp(A_log)  (gdn_ssm_a_from_alog)
    const float* dt_bias = nullptr;          // [hv]
    const float* norm = nullptr;             // [S]   gated RMSNorm weight (plain)
};

struct GdnState {
    float* S = nullptr;                      // FP32 recurrent state (gdn_state_bytes)
    uint16_t* S_bf16 = nullptr;              // STRATA_HALO_Q4 fast form: BF16 recurrent state (S is null then)
    float* hist = nullptr;                   // gdn_hist_bytes
};
inline bool gdn_state_present(const GdnState& st) { return st.S != nullptr || st.S_bf16 != nullptr; }

// scratch of one gdn_run call / one verify window (device); one set can be shared by all layers of a stream for gdn_run
struct GdnScratch {
    float* h = nullptr;                      // [max_n][conv_dim]  conv + silu + l2 output
    float* gate = nullptr;                   // [max_n][hv]
    float* beta = nullptr;                   // [max_n][hv]
    float* oc = nullptr;                     // [max_n][val_dim]   un-normed chunk-scan output
    float* S_tmp = nullptr;                  // STRATA_HALO_Q4 fast form: 2 MiB FP32 scratch for BF16 prefill/verify interop
    int32_t* keep = nullptr;                 // [4] device ints
    int max_n = 0;
};
size_t gdn_scratch_bytes(const GdnShape& s, int max_n);
bool gdn_scratch_assign(const GdnShape& s, int max_n, void* base, GdnScratch& out);   // carve a GdnScratch out of gdn_scratch_bytes of memory (16 B aligned)

// the inputs a commit needs again (one per layer while a verify window is pending)
struct GdnVerifyBuf {
    float* qkv = nullptr;                    // [cap][conv_dim]
    float* h = nullptr;                      // [cap][conv_dim]
    float* gate = nullptr;                   // [cap][hv]
    float* beta = nullptr;                   // [cap][hv]
    float* z = nullptr;                      // [kGdnVerifyMax][val_dim] (only used when !bw_gdn_split_active)
    int n = 0;                               // tokens of the pending window
    int cap = kGdnVerifyMax;                 // allocated max window size (16 or 64)
};
size_t gdn_verify_bytes(const GdnShape& s, int max_n = kGdnVerifyMax);
bool gdn_verify_assign(const GdnShape& s, void* base, GdnVerifyBuf& out, int max_n = kGdnVerifyMax);

// load-time transform: ssm_a = -exp(A_log)
void gdn_ssm_a_from_alog(const float* A_log, float* ssm_a, int hv, cudaStream_t st);

void gdn_state_reset(const GdnShape& s, const GdnState& st, cudaStream_t stream);

// N tokens, state advanced.  N <= sc.max_n.  y may not alias the inputs.
bool gdn_run(const GdnShape& s, const GdnWeights& w, const GdnState& st, GdnScratch& sc, const float* qkv, const float* z, const float* a, const float* b,
             int N, float* y, cudaStream_t stream, std::string& err);

// STRATA_HALO_Q4: single-stream batched 1-token decode across B active slots (supports both FP32 exact and BF16 fast states)
bool gdn_run_batch(const GdnShape& s, const GdnWeights& w, const GdnState* const* sts, int B, GdnScratch& sc, const float* qkv, const float* z, const float* a,
                   const float* b, float* y, cudaStream_t stream, std::string& err);
// STRATA_HALO_Q4 (fast form) / HIP gfx11-12: zero-spill FP16-h WMMA prefill returning y16_out (inside sc.oc) directly for dense_gemm_fwht_h16
bool gdn_prefill_y16_ok(const GdnShape& s, const GdnScratch& sc, int N);
bool gdn_run_prefill_y16(const GdnShape& s, const GdnWeights& w, const GdnState& st, GdnScratch& sc, const float* qkv, const float* z, const float* a,
                         const float* b, int N, const uint16_t*& y16_out, cudaStream_t stream, std::string& err, bool qkv_h16 = false, bool z_h16 = false);

// speculative window (2 <= N <= kGdnVerifyMax; N = 1 allowed): outputs only, the state and the history are NOT written; the inputs are kept in vb.
bool gdn_verify(const GdnShape& s, const GdnWeights& w, const GdnState& st, GdnScratch& sc, GdnVerifyBuf& vb, const float* qkv, const float* z, const float* a,
                const float* b, int N, float* y, cudaStream_t stream, std::string& err);
// after a gdn_verify: the state and history after the first n_keep (0..N) tokens of the window
bool gdn_commit(const GdnShape& s, const GdnWeights& w, const GdnState& st, GdnScratch& sc, GdnVerifyBuf& vb, int n_keep, cudaStream_t stream, std::string& err);

// graph form: gdn_verify is already launch-only (capturable, window size = N of the capture); this commits the window of n tokens with the accepted count in DEVICE memory
bool gdn_commit_dev(const GdnShape& s, const GdnWeights& w, const GdnState& st, GdnScratch& sc, const GdnVerifyBuf& vb, int n, const int32_t* keep_dev, cudaStream_t stream,
                    std::string& err);

// Blackwell Tree16 verify & commit (100% bit-exact to T=1 along every root-to-leaf path, 100% CUDA-Graph capturable):
//   d_parent[16]: parent[0]=-1, 0<=parent[t]<t
//   d_gdn_save[16], d_gdn_load[16]: SMEM checkpoint slots (0..5 or -1) computed by bw_tree16_finalize_meta_dev
//   d_win_slots[16]: winning root-to-leaf slots [0, s1, ..., s_{keep-1}] for commit
bool gdn_verify_tree(const GdnShape& s, const GdnWeights& w, const GdnState& st, GdnScratch& sc, GdnVerifyBuf& vb,
                     const float* qkv, const float* z, const float* a, const float* b, int N,
                     const int32_t* d_parent, const int32_t* d_gdn_save, const int32_t* d_gdn_load,
                     float* y, cudaStream_t stream, std::string& err);
bool gdn_commit_tree_dev(const GdnShape& s, const GdnWeights& w, const GdnState& st, GdnScratch& sc, const GdnVerifyBuf& vb,
                         int n, const int32_t* d_win_slots, const int32_t* keep_dev, cudaStream_t stream, std::string& err);

}  // namespace strata::q4lite
