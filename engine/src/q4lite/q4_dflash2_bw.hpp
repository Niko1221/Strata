// src/q4lite/q4_dflash2_bw.hpp - Native Blackwell sm_120 DFlash2 (Qwen4-35B-A3B 16/2/128/2048) drafter for strata-q4-lite.
//
// Clean-room Strata-MIT implementation:
// - Loads DF2P v1 .pack weights (e.g. dflash2_q4.pack, ~145 MiB) onto the GPU with tiled Q4_0/Q8_0 planes.
// - Reuses Ultra.strata's GPU-resident embed_tokens (S8_K + FWHT-128 inverse) and q4_vhead_bw S8_K bit-plane
//   lm_head (0 MiB extra draft head VRAM, ~0.09 ms exact top-16 across all 7 draft positions!).
// - Runs the 5-layer DFlash2 transformer on sm_120 m16n8k32 INT8 Tensor Cores + BF16 m16n8k16 GQA attention.
// - 100% GPU-driven and CUDA-Graph capturable (variable *d_keep in 1..16 with zero host syncs), supporting both:
//     (a) 16-node Hybrid Tree (anchor + 7 primary DFlash2 + 4 confidence forks + 4 GPU SuffixIndex), and
//     (b) 2-block chained DFlash2 (K=14..15) when Block-1 confidence is high!
#pragma once

#include "q4_engine.hpp"
#include "q4_model.hpp"
#include "q4_mtp.hpp"
#include "q4_tree_bw.hpp"
#include "q4_vhead_bw.hpp"
#include "ling32_kernels.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <functional>
#include <random>
#include <string>
#include <vector>

namespace strata::q4lite {

class Q4Dflash2 {
public:
    static constexpr int kRows     = 8;     // anchor + 7 masked draft slots
    static constexpr int kDrafts   = 7;     // draft tokens per block
    static constexpr int kRing     = 2064;  // 2048 window + 16 slack
    static constexpr int kCtxBatch = 64;    // prefill context batch size

    Q4Dflash2() = default;
    ~Q4Dflash2() { destroy(); }
    Q4Dflash2(const Q4Dflash2&) = delete;
    Q4Dflash2& operator=(const Q4Dflash2&) = delete;

    // Load DF2P v1 .pack onto `device` (NVIDIA sm_75+ Turing or newer; STRATA_BW_Q4_DF2=0 disables).
    bool load(const std::string& pack_path, int device, std::string& err);

    // Override tap style after load ("block-input" or "output"; Qwen4 DFlash2 packs default to block-input).
    void set_tap_style(const std::string& style);

    // Bind target .strata model (reuses target.embed / h_embed + optional target.vhead_bp).
    bool init(const GpuModel& target, cudaStream_t stream, std::string& err);

    void destroy();

    // O(1) ring invalidation (bumps device epoch; safe between requests).
    void reset(cudaStream_t stream = nullptr);

    // Prefill context ingestion: `n` rows of taps [n, n_taps * 2048] at positions [pos0, pos0 + n).
    bool ingest_taps(const float* d_taps, int n, int pos0, cudaStream_t stream, std::string& err);

    // Initial draft after prefill: anchor_tok at pos_anchor (writes d_b1_* and optionally d_b2_*).
    bool draft_initial(int anchor_tok, int pos_anchor, cudaStream_t stream, std::string& err);

    // 100% CUDA-Graph capturable per-round context update + draft:
    // - Ingests *d_keep winning taps from d_taps_win [max_keep, n_taps * 2048] at [*d_pos0 .. *d_pos0 + *d_keep - 1]
    //   using fixed grid size `max_keep` (1..16) with guarded ring writes (slots r >= *d_keep are skipped).
    // - Runs Block 1 at s = *d_pos0 + *d_keep with anchor *d_next_anchor -> d_b1_tok/prob/alt/alt_prob/alt2_0.
    // - When chain_enabled() is true, also runs Block 2 at s + 7 with anchor d_b1_tok[6] -> d_b2_tok/prob.
    bool record_round_dev(const float* d_taps_win,
                          const int32_t* d_keep,
                          const int32_t* d_pos0,
                          const int32_t* d_next_anchor,
                          int max_keep,
                          cudaStream_t stream,
                          std::string& err);

    bool loaded() const { return blob_ != nullptr; }
    bool ready() const { return ready_; }
    bool chain_enabled() const { return chain_on_; }
    bool tap_block_input() const { return tap_block_input_; }
    const std::vector<int>& tap_layers() const { return taps_; }
    std::vector<int> capture_layers(int n_model_layers = 0) const;
    int ndraft() const { return ndraft_; }
    int mask_token() const { return mask_token_; }
    int hidden() const { return N_; }
    int layers() const { return L_; }
    uint64_t vram_bytes() const { return vram_; }

    const int32_t* d_b1_tok() const { return d_b1_tok_; }
    const float*   d_b1_prob() const { return d_b1_prob_; }
    const int32_t* d_b1_alt() const { return d_b1_alt_; }
    const float*   d_b1_alt_prob() const { return d_b1_alt_prob_; }
    const int32_t* d_b1_alt2_0() const { return d_b1_alt2_0_; }
    const int32_t* d_b2_tok() const { return d_b2_tok_; }
    const float*   d_b2_prob() const { return d_b2_prob_; }
    const int32_t* d_chain_active() const { return d_chain_active_; }
    const int32_t* d_anchor1_tok() const { return d_anchor1_tok_; }

    std::string report() const;

private:
    struct Tensor {
        std::string name;
        std::string dtype;
        int64_t rows = 0;
        int64_t cols = 0;
        uint64_t off = 0;
        uint64_t bytes = 0;
    };

    const Tensor* find_opt(const std::string& name) const;
    const Tensor& find(const std::string& name) const;
    const float* f32(const std::string& name) const;
    int dyn_stride() const { return 4 * (N_ / group_); }

    void gemm(std::initializer_list<const char*> names,
              std::initializer_list<float*> outs,
              int ncols, cudaStream_t s,
              const void* xq, const float* xd) const;

    bool run_block_dev(const int32_t* d_blk_pos,
                       const int32_t* d_blk_toks,
                       const int32_t* d_anchor_pos,
                       const int32_t* d_anchor_tok,
                       int32_t* out_tok,
                       float* out_prob,
                       int32_t* alt_tok,
                       float* alt_prob,
                       int32_t* alt2_0,
                       cudaStream_t s,
                       std::string& err);

    int device_ = -1;
    bool ready_ = false;
    bool q4_ = false;
    bool has_selector_ = false;
    bool cb_q4_ = false;
    bool tap_block_input_ = true;
    bool causal_attn_ = false;
    bool chain_on_ = false;
    bool use_vhead_bp_ = false;

    int N_ = 2048, L_ = 5, NH_ = 16, NKV_ = 2, HD_ = 128, I_ = 6144;
    int window_ = 2048, group_ = 16, rank_ = 256, mask_token_ = 0, ndraft_ = kDrafts;
    float theta_ = 10000.0f, eps_ = 1e-6f;
    int64_t vocab_ = 0;
    std::vector<int> taps_;
    std::vector<Tensor> tensors_;

    const GpuModel* target_ = nullptr;
    const uint8_t* d_embed_ = nullptr;
    uint8_t* blob_ = nullptr;
    uint64_t vram_ = 0;

    // Context KV rings [L_][NKV_ * kRing * HD_] + slot tag [kRing] + device epoch [1]
    float* kring_[8] = {};
    float* vring_[8] = {};
    int64_t* tag_ = nullptr;
    int32_t* d_epoch_ = nullptr;
    double* rope_inv_ = nullptr;

    // Device metadata buffers for graph-capturable rounds
    int32_t* d_ctx_pos_ = nullptr;      // [kCtxBatch]
    int32_t* d_blk1_pos_ = nullptr;     // [8]
    int32_t* d_blk2_pos_ = nullptr;     // [8]
    int32_t* d_blk1_toks_ = nullptr;    // [8]
    int32_t* d_blk2_toks_ = nullptr;    // [8]
    int32_t* d_anchor1_pos_ = nullptr;  // [1]
    int32_t* d_anchor2_pos_ = nullptr;  // [1]
    int32_t* d_anchor1_tok_ = nullptr;  // [1]
    int32_t* d_anchor2_tok_ = nullptr;  // [1]

    // RoPE tables
    float* rt_ctx_ = nullptr;           // [kCtxBatch * 128]
    float* rt_blk_ = nullptr;           // [8 * 128]

    // Context update scratch (sized for kCtxBatch = 64)
    uint8_t* xqc_ = nullptr;            // [kCtxBatch * max(n_taps * N_, N_)]
    float*   xdc_ = nullptr;            // [kCtxBatch * max(n_taps * N_, N_) / 32]
    float*   fcy_ = nullptr;            // [kCtxBatch * N_]
    float*   kc_  = nullptr;            // [kCtxBatch * NKV_ * HD_]
    float*   vc_  = nullptr;            // [kCtxBatch * NKV_ * HD_]

    // Block forward scratch (8 rows)
    uint8_t* xqp_ = nullptr;            // [8 * max(N_, I_, NH_ * HD_)]
    float*   xdp_ = nullptr;            // [8 * max(N_, I_, NH_ * HD_) / 32]
    float*   h_   = nullptr;            // [8 * N_]
    float*   h_rot_ = nullptr;          // [8 * N_] (FWHT-128 scratch for embed_s8k)
    float*   xn_  = nullptr;            // [8 * N_]
    float*   dyn_ = nullptr;            // [8 * dyn_stride]
    float*   q_   = nullptr;            // [8 * NH_ * HD_]
    float*   qn_  = nullptr;            // [8 * NH_ * HD_]
    float*   k_   = nullptr;            // [8 * NKV_ * HD_]
    float*   v_   = nullptr;            // [8 * NKV_ * HD_]
    float*   kblk_= nullptr;            // [8 * NKV_ * HD_]
    float*   o_   = nullptr;            // [8 * N_]
    float*   gate_= nullptr;            // [8 * I_]
    float*   up_  = nullptr;            // [8 * I_]
    float*   mlp_ = nullptr;            // [8 * N_]
    float*   part_= nullptr;            // [kDf2MaxChunks * 8 * NH_ * 130]
    float*   fn_  = nullptr;            // [8 * N_]
    float*   fn_rot_ = nullptr;         // [8 * N_] (FWHT-128 rotated draft head input)
    float*   hsel_= nullptr;            // [8 * rank_]

    // Draft head scratch: either compact vhead_bp scratch (~2 MiB), R9700 Q4_G64 BPE+special shortlist, or fallback full S8_K
    gpu::BwVheadScratch vhead_sc_;
    uint32_t*   sl_q4_      = nullptr;  // R9700 GPU-quantized Q4_G64 shortlist [sl_rows_, N_/8] (~51 MiB)
    float*      sl_sc_      = nullptr;  // R9700 Q4_G64 group scales [sl_rows_, N_/64]
    int32_t*    sl_id_map_  = nullptr;  // R9700 shortlist row -> true vocab ID map [sl_rows_]
    strata::ling32::gpu::Q8Blk* sl_xq_ = nullptr;  // R9700 Q8_1 quantized fn_rot_ [kDrafts, N_/64]
    int         sl_rows_    = 0;
    float*      logits_     = nullptr;  // [kDrafts, sl_rows_ or vocab_]
    uint32_t*   topscratch_ = nullptr;  // df2_topk scratch
    float*    topval_     = nullptr;    // [8 * 16]
    int32_t*  toptok_     = nullptr;    // [8 * 16]

    // Outputs (Block 1 + Block 2)
    int32_t* d_b1_tok_      = nullptr;  // [8]
    float*   d_b1_prob_     = nullptr;  // [8]
    int32_t* d_b1_alt_      = nullptr;  // [8]
    float*   d_b1_alt_prob_ = nullptr;  // [8]
    int32_t* d_b1_alt2_0_   = nullptr;  // [1]
    int32_t* d_b2_tok_      = nullptr;  // [8]
    float*   d_b2_prob_     = nullptr;  // [8]
    int32_t* d_b2_alt_      = nullptr;  // [8]
    float*   d_b2_alt_prob_ = nullptr;  // [8]
    int32_t* d_chain_active_= nullptr;  // [1]  1 iff min(b1_prob[0..6]) >= chain_thresh
    float    chain_thresh_  = 0.80f;
};

// High-level Tree16 + SuffixIndex + DFlash2 speculative runner for strata-q4-lite (--draft dflash2 / --dflash2 & --serve).
// 100% greedy bit-identical to plain T=1 under STRATA_BW_Q4_EXACT=1!
class Q4Dflash2Runner {
public:
    struct Stats {
        int rounds = 0;
        int tokens = 0;
        int max_accept = 0;
        double ms_prefill = 0.0;
        double ms_decode = 0.0;
        bool used_cond_loop = false;
    };

    Q4Dflash2Runner() = default;
    ~Q4Dflash2Runner() { destroy(); }
    Q4Dflash2Runner(const Q4Dflash2Runner&) = delete;
    Q4Dflash2Runner& operator=(const Q4Dflash2Runner&) = delete;

    bool init(Q4Engine& eng, Q4Dflash2& df2, std::string& err);
    void destroy();
    void reset_suffix(cudaStream_t s) { suffix_.reset(s); }
    void ingest_suffix_host(const int* ids, int n, cudaStream_t s) { suffix_.ingest_host(ids, n, s); }

    // Prefill prompt tokens (capturing DFlash2 block-input taps + feeding BwGpuSuffixIndex), returning first generated token.
    bool prefill(Q4Engine& eng, Q4Dflash2& df2, const int* prompt, int n_prompt, int& first_tok, double& prefill_ms, std::string& err);

    // Greedy speculative decoding (m=16 Hybrid Tree + 2-block chained DFlash2 + BwGpuSuffixIndex + Single-Graph / Conditional WHILE Loop).
    // Note: `out` receives ALL generated tokens starting with `first_tok` (matching q4_main.cpp / SpecDecoder convention).
    // In `--serve`, `on_token` streams newly accepted tokens (excluding `first_tok`) after each verify round and `should_stop` cancels within one round.
    bool decode_greedy(Q4Engine& eng, Q4Dflash2& df2, int first_tok, int max_new,
                       const std::vector<int>& stops, int tree_n, float draft_conf,
                       std::vector<int>& out, Stats& stats, std::string& err,
                       const std::function<bool(int)>& on_token = nullptr,
                       const std::function<bool()>& should_stop = nullptr,
                       bool* out_need_plain = nullptr,
                       int cli_tree_n = -1);

    // Lossless speculative sampling (temperature > 0 or repetition/presence/frequency penalties) over DFlash2 drafts.
    bool decode_sampled(Q4Engine& eng, Q4Dflash2& df2, std::vector<int>& seq, int& made, int limit,
                        const SpecSampling& sp, std::mt19937_64& rng, int tree_n, float draft_conf,
                        const std::function<bool(int)>& on_token,
                        const std::function<bool()>& should_stop,
                        Stats& stats, bool& out_need_plain, std::string& err,
                        int cli_tree_n = -1);

private:
    Q4Engine* eng_owner_ = nullptr;
    gpu::BwTree16Dev tree_;
    gpu::BwGpuSuffixIndex suffix_;
    int32_t* d_rb_ = nullptr;   // [64] packed device readback: {keep, next_anchor, accepted[16], next_toks[16], next_par[16]}
    int32_t* h_rb_ = nullptr;   // [64] pinned host readback
    bool ready_ = false;
};

}  // namespace strata::q4lite
