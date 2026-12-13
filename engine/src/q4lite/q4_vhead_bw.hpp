// src/q4lite/q4_vhead_bw.hpp - Lossless kBlocks=64 (n_in=2048) 2-Stage Cauchy-Schwarz
// Bit-Plane S8_K lm_head Verifier for NVIDIA Blackwell (sm_120).
//
// Mathematical guarantee (100.000% bit-exact greedy argmax vs gemv_s8_split / gemv_s8f):
//   Every S8_K weight q in [-128, 127] splits uniquely as q = 16 * h + l where
//   h = (q >> 4) in [-8, 7] (signed 4-bit upper plane, packed 2/byte -> 1024 B/row) and
//   l = q - 16 * h in [0, 15].
//   Stage 1 scans only the 4-bit upper plane (242.5 MiB vs 520 MiB) to compute U_r, UB_r, LB_r
//   and seed_row = argmax_r U_r. Stage 1.5 evaluates exact S8_K dot on seed_row to establish a
//   certified threshold; Stage 2 evaluates the EXACT S8_K dot (identical WPR=2 lane/butterfly
//   summation order to k_s8_split / k_s8f_split!) ONLY on survivors with UB_r + eps >= threshold
//   (~0.1% - 0.5% of rows). 100% CUDA-Graph capturable (zero host syncs, constant grid sizes).
#pragma once

#include <cuda_runtime.h>

#include <cstdint>
#include <string>

namespace strata::q4lite::gpu {

struct BwVheadBitplane {
    uint8_t* hi_nibbles = nullptr;    // [V][1024] packed 4-bit (h + 8), 2 per byte (~242.5 MiB for V=248320)
    float* group_scales = nullptr;    // [V][32] exact fp32 group scales (owned only if !borrowed_ep)
    const float* ep_view = nullptr;   // points to group_scales or borrowed head.ep
    const uint8_t* wire_s8k = nullptr;// borrowed head.p (262 B/sb, 8 sb/row)
    const int8_t* qp_view = nullptr;  // optional borrowed head.qp
    bool borrowed_ep = false;
    int V = 0;
    int K = 0;
    uint64_t bytes = 0;

    bool valid() const { return hi_nibbles != nullptr && ep_view != nullptr && (wire_s8k != nullptr || qp_view != nullptr) && K == 2048 && V > 0; }
};

struct BwVheadScratch {
    float* p_pos = nullptr;           // [max_n][32]
    float* p_neg = nullptr;           // [max_n][32]
    float* ub = nullptr;              // [max_n][V]
    unsigned long long* seed_pack = nullptr; // [max_n] packed (ordered_u32(U_r) << 32) | (V - 1 - r)
    unsigned int* max_lb = nullptr;   // [max_n] ordered float bits of max LB_r
    float* thresh = nullptr;          // [max_n] certified exact score of seed_row (or max_lb)
    int* surv_idx = nullptr;          // [max_n][kMaxSurv]
    int* surv_cnt = nullptr;          // [max_n]
    float* part_v = nullptr;          // [max_n][kStage2Blocks]
    int* part_i = nullptr;            // [max_n][kStage2Blocks]
    unsigned int* part_ctr = nullptr; // [max_n]
    // Stage-1 TC quantized activations (NS=2 exact error-bounded m16n8k32 for N=2..16 -> ~0.22 ms vs 2.44 ms scalar!)
    int8_t* tc_xq1 = nullptr;         // [max_n][2048]
    int8_t* tc_xq2 = nullptr;         // [max_n][2048]
    float* tc_xs = nullptr;           // [max_n][32]
    // DFlash2 draft top-16 scratch (reuses resident hi_nibbles + exact S8_K Stage-2 rescore -> 0 MiB extra draft head VRAM!)
    int8_t* draft_xq = nullptr;       // [8][2048]
    float* draft_xd = nullptr;        // [8][32]
    float* draft_xbias = nullptr;     // [8][32]
    float* draft_cval = nullptr;      // [8][128 * 32]
    int32_t* draft_cidx = nullptr;    // [8][128 * 32]
    // Opt-in lossless Top-64 verifier scratch (STRATA_BW_Q4_VHEAD_TOPK=1; null when disabled -> 0 extra VRAM)
    float* topk_blk_v = nullptr;      // [max_n][kStage2Blocks * 64]
    int32_t* topk_blk_i = nullptr;    // [max_n][kStage2Blocks * 64]
    float* topk_out_v = nullptr;      // [max_n][64]
    int32_t* topk_out_i = nullptr;    // [max_n][64]
    int max_n = 0;
    int V = 0;
    void* arena = nullptr;
    size_t arena_bytes = 0;

    bool topk_ready() const { return arena != nullptr && topk_blk_v != nullptr && topk_out_v != nullptr; }
};

// Build the upper-4-bit plane on GPU from resident S8_K head weights (fast ~1 ms GPU kernel).
// Skips cleanly (returns true, bp.valid() == false) if VRAM minus keep_free is insufficient.
bool bw_vhead_build(BwVheadBitplane& bp, const uint8_t* wire_s8k, const int8_t* qp, const float* ep,
                    int V, int K, uint64_t keep_free, int device, std::string& err);
void bw_vhead_release(BwVheadBitplane& bp);

bool bw_vhead_scratch_alloc(BwVheadScratch& sc, int max_n, int V, std::string& err, bool alloc_topk = false);
void bw_vhead_scratch_free(BwVheadScratch& sc);

// 100% CUDA-Graph capturable lossless greedy argmax for N in [1, 16] tokens (x [N][2048] in FWHT-128 domain).
// Writes greedy token IDs to d_argmax[0..N-1], bit-identical to gemv_s8_split/gemv_s8f + argmax_rows_q4.
void bw_vhead_argmax(const BwVheadBitplane& bp, BwVheadScratch& sc, const float* x, int N,
                     int* d_argmax, cudaStream_t s);

// 100% CUDA-Graph capturable lossless Top-K (1 <= K <= 64) for N in [1, 16] tokens (x [N][2048] in FWHT-128 domain).
// Writes exact descending Top-K logits & token IDs (tie-broken by smaller token ID) with stride 64 per token to
// out_val[N][64], out_idx[N][64], bit-identical (0 ULP) to gemv_s8_split/gemv_s8f + full-vocab Top-K.
void bw_vhead_topk64(const BwVheadBitplane& bp, BwVheadScratch& sc, const float* x, int N, int K,
                     float* out_val, int32_t* out_idx, cudaStream_t s);

// 100% CUDA-Graph capturable DFlash2 draft head top-16 reusing resident BwVheadBitplane (0 MiB extra head VRAM!).
// x_rot [ndraft][2048] MUST be in the FWHT-128 domain (caller runs fwht128 first).
// Scans 4-bit hi_nibbles via sm_120 m16n8k32 INT8 TC, keeps top-32 per block, merges and re-scores top-32 with
// exact S8_K dot, writing sorted descending top-16 logits & token ids to out_val[ndraft*16], out_tok[ndraft*16].
void bw_vhead_draft_topk16(const BwVheadBitplane& bp, BwVheadScratch& sc, const float* x_rot, int ndraft,
                           float* out_val, int32_t* out_tok, cudaStream_t s);

}  // namespace strata::q4lite::gpu
