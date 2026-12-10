#pragma once
// q4_photon_post_l2.hpp - PHOTON v3 post-L2 prefill compression for the q4_lite (Qwen4-35B-A3B) shape.
//
// Ported from nefon's include/photon_adapter.cuh + csrc/photon/post_l2_chunker.cu (catonooka's
// PHOTON v3 track): the .hfp adapter format, the C=8 context chunker, the GDN coarse jump-step
// gates, and the QSA Layer-2 Skip-KV writer. Strictly applied AFTER Layer 2 (L0 -> L1.ple -> L1 ->
// L2 run at exact 1x):
//   1. Context Chunker (C = 8): 4-stream collapse -> exact per-token h_bar^(2), plus a C=8
//      content-gated attention pool (the production HFP5 v3 adapter is fast_rmspool=1: the single
//      fused kernel; the gate/refine MLP path exists for adapters that carry them).
//   2. 30x GDN Coarse Jump-Step Gates: per-layer, per-head (decay_mult, beta_bias, v_scale,
//      c_eff). Entries 0..2 are unused because L0..L2 run exact.
//   3. 10x QSA Layer-2 Skip-KV MLPs (Mode A exact-position high-recall):
//      RMSNorm(h_bar^(2)[t]) -> 2048 -> 1024 (SiLU) -> 1152 [dK_raw(512) | dV(512) | dIdxK_raw(128)]
//      added onto coarse (K_c, V_c, idx_k_c) BEFORE exact k_norm + exact position-t NEOX RoPE.
//
// Every kernel here is plain CUDA (no sm_80+ instructions), so the whole feature compiles for the
// Tesla V100 (sm_70) as-is; cuBLAS (skip-KV GEMMs) resolves its own tensor-op selection per arch.
//
// Branch scope (MVP): stages 1+2 only -- exact L0-L2 + chunker, then the coarse sweep L3..L39 with
// the gates and Mode A skip-KV writes in Strata's QSA pool format. The exact tail, front anchor,
// tile refresh, LazyPHOTON and Tier-2 cold KV are later phases; their hook fields are kept so the
// struct stays compatible.
//
// Allocation note: nefon loaded the adapter into its StaticGpuArena; this port owns its own
// cudaMalloc blocks (PhotonAdapterWeights::free_all) so the loader is self-contained.

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cublas_v2.h>
#include <cstdint>
#include <string>
#include <vector>

namespace strata::kernels {

// The q4_lite shape this adapter format is built for. The loader validates the file header against
// these (the .hfp is model-specific); a mismatch throws instead of silently mis-shaping tensors.
constexpr int kPhotonNumGdnLayers = 30;  // gdn_gates slots; entries 0..2 unused (L0..L2 exact)
constexpr int kPhotonNumQsaLayers = 10;
constexpr int kPhotonGdnVHeads    = 32;  // V heads per GDN layer; every gate array is [32]

struct PhotonHeader {
    char     magic[4];         // "HFP4" (v1) or "HFP5" (v2/v3)
    uint32_t version;          // 1 (HFP4) or 2 (HFP5)
    uint32_t hidden_size;      // 2048
    uint32_t num_streams;      // 4
    uint32_t compress_factor;  // 8
    uint32_t chunk_gate_dim;   // 256
    uint32_t chunk_refine_dim; // 512
    uint32_t skip_hidden_dim;  // 1024 (or 1536/2048)
    uint32_t skip_out_dim;     // 1152 (512 K + 512 V + 128 IdxK)
    uint32_t num_gdn_layers;   // 30
    uint32_t num_qsa_layers;   // 10
};

struct PhotonGdnLayerGate {
    const float* decay_mult = nullptr; // [32] exp(log_decay_mult), ~8.0 for C=8 post-L2 GDN layers
    const float* beta_bias  = nullptr; // [32] additive pre-sigmoid bias on b_t
    const float* v_scale    = nullptr; // [32] multiplicative value write scale
    const float* c_eff      = nullptr; // [32] closed-form multi-step Delta-rule exponent: beta_eff = 1 - (1 - beta)^c_eff
};

struct PhotonQsaSkipLayer {
    const float* norm_w       = nullptr; // [2048] (HFP4) or [8, 2048] phase-r RMSNorm weight (HFP5)
    const half*  w1           = nullptr; // [skip_hidden, 2048] FP16 (row-major out x in)
    const half*  w2           = nullptr; // [1152, skip_hidden] FP16 (row-major out x in: 512 dK | 512 dV | 128 dIdxK)
    const float* conv_w       = nullptr; // [4, 2048] FP32 4-tap causal depthwise conv1d over h_bar_2 (HFP5)
    const float* diff_w       = nullptr; // [2048] FP32 intra-chunk mean-differential scale (HFP5)
    const float* pos_bias     = nullptr; // [8, 2048] FP32 intra-chunk phase-r post-norm bias (HFP5)
    const float* coarse_alpha = nullptr; // [8, 3] FP32 causal left-chunk coarse interpolation weights (K, V, IdxK) (HFP5)
    int  skip_hidden          = 1024;    // 1024 or 1536/2048 from PhotonHeader::skip_hidden_dim
    bool is_v3                = false;   // true when loaded from an HFP5 v2+ adapter
};

struct PhotonAdapterWeights {
    bool loaded = false;
    bool chunker_fast_rmspool = false;   // true when the gate/refine MLPs are zero -> 1-kernel fused RMS-preserving pool
    PhotonHeader hdr{};

    // 1. Post-L2 Chunker (C = 8)
    const float* collapse_w      = nullptr; // [4] FP32 stream collapse weights -> h_bar^(2)
    const float* gate_norm_w     = nullptr; // [2048] FP32
    const half*  gate_w1         = nullptr; // [256, 2048] FP16
    const half*  gate_w2         = nullptr; // [4, 256] FP16 (per-stream content score)
    const float* gate_pos_bias   = nullptr; // [4, 8] FP32 (per-stream positional bias in chunk)
    const float* refine_norm_w[4] = {};     // [2048] FP32 per stream
    const half*  refine_down[4]  = {};      // [512, 2048] FP16 per stream
    const half*  refine_up[4]    = {};      // [2048, 512] FP16 per stream

    // 2. 30x GDN Coarse Jump-Step Gates (entries 0..2 unused: L0..L2 are exact 1x!)
    PhotonGdnLayerGate gdn_gates[kPhotonNumGdnLayers];

    // 3. 10x QSA Layer-2 Skip-KV MLPs
    PhotonQsaSkipLayer qsa_skip[kPhotonNumQsaLayers];

    size_t total_vram_bytes = 0;

    // Reads the .hfp (HFP4 v1 or HFP5 v2+) and copies every blob to its own device allocation.
    // Throws std::runtime_error on a bad header, a truncated file, or a shape mismatch.
    void load(const std::string& hfp_path, cudaStream_t stream);
    void free_all();  // releases every device block load() took (idempotent)

    std::vector<void*> owned_;  // device blocks owned_ by this struct (free_all)
};

// Optional hook passed into the coarse-sweep QSA forward (L3..L39):
//   - applies chunk-center RoPE p_m = coarse_base_pos + 8*m + 3.5 to Q_coarse
//   - Mode A: writes exact-position KV + indexer keys [coarse_base_pos .. coarse_base_pos + 8*M_c - 1]
//     from (K_coarse_raw, V_coarse, idx_k_coarse_raw) + SkipKV_MLP(h_bar_2) BEFORE attention
//   - Mode B RecGen: stores 1 compressed KV slot per 8-token chunk
struct QsaPhotonCoarseHooks {
    const PhotonQsaSkipLayer* skip_layer = nullptr; // nullptr => Mode B RecGen only (no Skip-KV)
    const half* h_bar_2 = nullptr;                  // [8 * M_c, 2048] FP16 post-L2 collapsed hidden states
    int coarse_base_pos = 0;                        // exact token start position of this macro-window
    bool mode_b_recgen  = false;                    // true => write 1 compressed KV slot per chunk
    // Offline 4-GPU PHOTON distillation trace dumping (later phases):
    half* dump_k_raw_out     = nullptr;             // [M, 512] FP16 (exact or coarse)
    half* dump_v_out         = nullptr;             // [M, 512] FP16
    half* dump_idx_k_raw_out = nullptr;             // [M, 128] FP16
    bool  trace_attend_exact_kv = false;            // Pass 2 trace: chunk-center RoPE (8m+3.5) over Pass-1 exact KV!
    // QSA Block Indexer excess accumulator (Stage 3a/3b refinement, later phases):
    float* probe_blk_excess    = nullptr;           // [probe_prefix_blocks] FP32 atomicAdd accumulator
    int    probe_blk_start     = 0;                 // compressed middle start block (eff_start / 4)
    int    probe_prefix_blocks = 0;                 // compressed middle end block ((eff_start + N_pre) / 4)
    int    probe_m_start       = 0;                 // query offset inside current chunk to begin probing
    // Batched Stage 3b / LazyPHOTON span refresh (later phases): M = num_spans_64 * 64 tokens, 4-aligned starts!
    const int32_t* span_starts_64  = nullptr;       // [num_spans_64] device array of 64-tok chunk start positions
    int            num_spans_64    = 0;
    int            max_span_end_pos= 0;             // max(p0 + 64) across all chunks
    int            span_halo_tokens= 0;             // causal warm-up prefix on island-start chunks (e.g. 16)
    uint32_t       span_reset_mask = 0xFFFFFFFFu;   // bit c = 1 => chunk c starts a new disjoint island; 0 => contiguous!
};

// ============================================================================
// Post-L2 PHOTON launchers
// ============================================================================

// Collapse the post-L2 4-stream tensor H^(2) [N_sub, 4, 2048] FP32 (N_sub a multiple of 8):
//   - h_bar^(2) [N_sub, 2048] FP16 (the exact 1x lexical/Engram stream the Skip-KV MLPs read)
//   - H_coarse [N_sub / 8, 4, 2048] FP32 (C=8 content-gated coarse stream for L3..L39)
// MVP: the fast (fused, single-kernel) path -- the production HFP5 v3 adapter is fast_rmspool=1.
// An adapter carrying the gate/refine MLPs throws until the full path is ported.
void launch_photon_chunk_post_l2(
    const float* d_streams_in,      // [N_sub, 4, 2048] FP32
    const PhotonAdapterWeights& ph,
    half* d_h_bar_out,              // [N_sub, 2048] FP16
    float* d_coarse_streams_out,    // [N_sub / 8, 4, 2048] FP32
    void* d_scratch,                // >= 32 MiB (unused by the fused path; kept for the full path)
    cublasHandle_t cublas,          // unused by the fused path; kept for the full path
    int N_sub,
    cudaStream_t stream
);

// ----------------------------------------------------------------------------
// GDN coarse jump-step kernels (adapted from nefon's gated_deltanet_verify.cu to
// Strata's GDN buffers: FP32, the interleaved [T, 2*HV] a/b projection layout,
// and the geometry passed in from the loaded model). The coarse sweep runs
// L3..L39's GDN layers on M_c coarse chunks; these launchers are the photon-
// adjusted gate math, the V write scale, and the chunk-averaged conv. The gate
// arrays are the adapter's per-head values; the model parameters (dt_bias, ssm_a,
// conv weights) and the conv state are Strata's.
// ----------------------------------------------------------------------------

// One coarse GDN step's decay/write gates: Strata's stock formula (softplus(a + dt)
// * ssm_a -- the GGUF weights are calibrated for it) with the adapter's
// multiplicative jump-step correction on top, and beta = 1 - (1 - sigmoid(b +
// beta_bias)) ^ c_eff. Equivalent to nefon's formula when the model semantics
// agree (both engines compute the same underlying gate from their own encoding).
void launch_photon_gdn_gates(
    const float* ab, const float* dt, const float* ssm_a,  // Strata's stock gate inputs
    const PhotonGdnLayerGate& gate,                        // the adapter's corrections
    float* gate_out, float* beta_out,                      // [T, HV]
    int64_t T, int64_t hv, cudaStream_t stream);

// Post-conv, pre-sweep per-V-head value write scale over the last C - v_start
// columns of the [M, C] post-conv buffer.
void launch_photon_gdn_scale_v(
    float* qkv_conv, const float* v_scale, int64_t M,
    int64_t c_channels, int64_t v_start, int64_t v_head_dim, cudaStream_t stream);

// The analytical chunk-averaged 2-tap causal conv over the coarse QKV sequence --
// a drop-in for the stock gdn_conv (same buffer roles, FP32). hist (the conv
// state [C, 3]) seeds coarse chunk 0 from the exact pass's history and carries to
// the next window in place, rolled exactly like the stock conv's write-back.
void launch_photon_coarse_conv(
    float* hist, const float* qkv, const float* conv_w, float* h,
    int64_t T, int64_t c_channels, cudaStream_t stream);

// ----------------------------------------------------------------------------
// Mode A Skip-KV destination: a plain description of Strata's QSA pools. The
// per-layer layout matches nefon's QsaPagedKvCache carving so the store kernels
// stay verbatim:
//   k_int8/v_int8:   [layer][max_tokens][2 heads][256]  (INT8, per-32-group scales)
//   k_scale/v_scale: [layer][max_tokens][2][8]          (half)
//   idx_pool:        [layer][blocks][128]               (half, 4 tokens per block)
// WP2 fills this from Strata's QSA state; the Tier-2 fields are the later-phase
// host-DRAM overflow (nullptr / 0 = disabled).
// ----------------------------------------------------------------------------
struct PhotonSkipKvPool {
    int8_t* k_int8 = nullptr;   // base of the 10-layer INT8 K pool
    int8_t* v_int8 = nullptr;
    half*  k_scale = nullptr;
    half*  v_scale = nullptr;
    half*  idx_pool = nullptr;  // base of the 10-layer indexer pool
    size_t l_kv_stride = 0;     // per layer: max_tokens * 2 * 256 (elements)
    size_t l_sc_stride = 0;     // per layer: max_tokens * 2 * 8 (elements)
    size_t l_idx_stride = 0;    // per layer: vram_blocks * 128 (elements)
    int    max_tokens  = 0;     // VRAM-resident KV tokens per layer
    int    vram_blocks = 0;     // VRAM-resident indexer blocks
    // Optional Tier-2 host-DRAM overflow (later phase):
    int8_t* t2_k = nullptr;
    int8_t* t2_v = nullptr;
    half*  t2_ks = nullptr;
    half*  t2_vs = nullptr;
    half*  t2_idx = nullptr;
    int    t2_cap = 0;          // cold tokens beyond max_tokens
    int    t2_blocks = 0;       // cold indexer blocks (t2_cap / 4)
};

// Mode A High-Recall Skip-KV writer (nefon launch_photon_skip_kv_write_mode_a): per
// 8-token chunk, causally interpolate the coarse K/V/idx (coarse_alpha's left-chunk
// blend), add the Skip-KV MLP residual (h_bar_2 -> 2048 -> SH (SiLU) -> 1152 via
// cuBLAS FP16 GEMMs), apply the exact k_norm/idx_k_norm + exact-position NEOX RoPE,
// quantize per-32-group INT8, and write into the pool (or Tier-2). k_norm_p1 and
// idx_k_norm_p1 are the model's own QSA norm weights (WP2: Strata's QSA state).
// HFP5 (v3) adapters only on this branch.
void launch_photon_skip_kv_write_mode_a(
    const float* k_coarse_raw,      // [M_c, 512] FP32
    const float* v_coarse,          // [M_c, 512] FP32
    const float* idx_qk_coarse,     // [M_c, 640] FP32 (raw K at cols 512..639)
    const half* h_bar_2,            // [8*M_c, 2048] FP16
    const PhotonQsaSkipLayer& skip,
    const float* k_norm_p1,         // [256] model QSA K-norm weights (exact form)
    const float* idx_k_norm_p1,     // [128] model QSA indexer K-norm weights
    const PhotonSkipKvPool& pool,
    int qsa_ord,
    int base_token_pos,             // exact starting token position (multiple of 8)
    int M_c,
    void* d_scratch,                // >= 48 MiB
    cublasHandle_t cublas,
    cudaStream_t stream);

// ----------------------------------------------------------------------------
// Photon runtime holder (the q4_photon_cfg pattern from the Hopfield PR): the
// adapter path is set once at startup (--photon); the .hfp itself loads lazily
// at the first photon prompt, where the GPU context and scratch exist, into
// the weights singleton. An empty path = the feature is off and the stock
// prompt path runs.
// ----------------------------------------------------------------------------

// Prompts below this run the stock path (nefon's photon_threshold).
constexpr int64_t kPhotonPostL2MinPromptTokens = 8192;

inline std::string& photon_adapter_path_mut() { static std::string p; return p; }
inline void photon_post_l2_configure(const std::string& adapter_path) { photon_adapter_path_mut() = adapter_path; }
inline bool photon_post_l2_active() { return !photon_adapter_path_mut().empty(); }

inline PhotonAdapterWeights& photon_adapter_weights() { static PhotonAdapterWeights w; return w; }

// Loads the configured adapter once (first photon prompt); later calls no-op.
// Returns false (with the reason in err) on a missing, truncated or wrong-shape file.
inline bool photon_adapter_load_once(cudaStream_t stream, std::string& err) {
    PhotonAdapterWeights& w = photon_adapter_weights();
    if (w.loaded) return true;
    try {
        w.load(photon_adapter_path_mut(), stream);
        return true;
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
}

}  // namespace strata::kernels