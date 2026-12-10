// src/q4lite/sycl/port/q4_dflash2_sy.hpp - Native Intel SYCL Qwen4-DFlash2 (16/2/128/2048) drafter for strata-q4-lite.
//
// Loads DF2P v1 packs (incl. qwen4-35b-a3b-dflash2.q4_0-selq4.pack, Q4_0 matrices + Q4_0 selector codebooks:
// "selector codebooks: Q4_0 rows"), reuses the target .strata model's resident embed_tokens and packed S8_K lm_head
// (0 MiB extra draft head VRAM), and runs lossless speculative verify windows (up to 1 + 7 = 8 tokens) on Intel Arc GPUs.
#pragma once

#include "q4_engine.hpp"
#include "q4_model.hpp"
#include "q4_mtp.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <functional>
#include <random>
#include <string>
#include <vector>

namespace strata::q4lite {

struct Df2Stats {
    int verify_cycles = 0;
    int draft_proposed = 0;
    int draft_accepted = 0;
    int step_proposed[8] = {};
    int step_accepted[8] = {};
    double draft_ms = 0.0;
    double verify_ms = 0.0;
};

class Q4Dflash2 {
public:
    static constexpr int kRows     = 8;     // anchor + 7 masked draft slots
    static constexpr int kDrafts   = 7;     // draft tokens per block
    static constexpr int kRing     = 2064;  // 2048 sliding window + 16 slack
    static constexpr int kCtxBatch = 64;    // prefill tap ingestion batch size

    Q4Dflash2() = default;
    ~Q4Dflash2() { destroy(); }
    Q4Dflash2(const Q4Dflash2&) = delete;
    Q4Dflash2& operator=(const Q4Dflash2&) = delete;

    bool load(const std::string& pack_path, int device, std::string& err, const std::string& tap_override = "");
    bool init(const GpuModel& target, cudaStream_t stream, std::string& err, int draft_vocab = 0);
    void destroy();

    void reset(cudaStream_t stream = nullptr);
    int pos() const { return pos_; }

    // Ingest `n` rows of block-input taps [n, n_taps * 2048] at positions [pos0, pos0 + n).
    bool ingest_taps(const float* d_taps, int n, int pos0, cudaStream_t stream, std::string& err);

    // Propose up to `max_k` (1..7) draft tokens starting from `anchor_tok` at `pos_anchor`.
    bool draft_block(int anchor_tok, int pos_anchor, int max_k, float draft_conf,
                     int* out_toks, int& out_k, cudaStream_t stream, std::string& err);

    // Greedy speculative decode for --ids / --bench-ctx
    bool generate_greedy(Q4Engine& main_eng, int first_tok, int gen_tokens, int max_k, float draft_conf,
                         std::vector<int>& out_tokens, Df2Stats& stats, std::string& err);

    // Streaming greedy & sampled speculative decode for --serve (maintains main_eng.pos() == seq_tokens.size() - 1)
    bool generate_serve(Q4Engine& main_eng, int first_tok, int max_more_tokens, int max_k, float draft_conf,
                        const MtpSampleParams& sp, std::mt19937_64& rng,
                        std::vector<int>& seq_tokens,
                        const std::function<bool(int)>& on_token,
                        const std::function<bool()>& should_stop,
                        bool& hit_nonfinite, Df2Stats& stats, std::string& err);

    bool loaded() const { return blob_ != nullptr; }
    bool ready() const { return ready_; }
    bool tap_block_input() const { return tap_block_input_; }
    const std::vector<int>& tap_layers() const { return taps_; }
    std::vector<int> capture_layers(int n_model_layers = 0) const;
    uint64_t vram_bytes() const { return vram_; }
    static uint64_t estimate_vram_bytes() { return 340ull << 20; }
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
    void gemm(std::initializer_list<const char*> names, std::initializer_list<float*> outs,
              int ncols, void* qstream, const void* xq, const float* xd) const;

    int device_ = -1;
    bool ready_ = false;
    bool q4_ = false;
    bool has_selector_ = false;
    bool cb_q4_ = false;
    bool tap_block_input_ = true;
    bool causal_attn_ = false;

    int N_ = 2048, L_ = 5, NH_ = 16, NKV_ = 2, HD_ = 128, I_ = 6144;
    int window_ = 2048, group_ = 16, rank_ = 256, mask_token_ = 248077;
    float theta_ = 10000000.0f, eps_ = 1e-6f;
    int64_t vocab_ = 248320;
    int draft_vocab_ = 248320;
    int pos_ = 0;
    int32_t host_epoch_ = 1;
    std::vector<int> taps_;
    std::vector<Tensor> tensors_;

    const GpuModel* target_ = nullptr;
    uint8_t* blob_ = nullptr;
    uint8_t* slab_ = nullptr;
    uint64_t vram_ = 0;

    float* kring_[8] = {};
    float* vring_[8] = {};
    int64_t* tag_ = nullptr;
    int32_t* d_epoch_ = nullptr;
    double* rope_inv_ = nullptr;

    int32_t* d_ctx_pos_ = nullptr;
    int32_t* d_blk_pos_ = nullptr;
    int32_t* d_blk_toks_ = nullptr;
    int32_t* d_anchor_pos_ = nullptr;
    int32_t* d_anchor_tok_ = nullptr;

    float* rt_ctx_ = nullptr;
    float* rt_blk_ = nullptr;

    uint8_t* xqc_ = nullptr;
    float*   xdc_ = nullptr;
    float*   fcy_ = nullptr;
    float*   kc_  = nullptr;
    float*   vc_  = nullptr;

    uint8_t* xqp_ = nullptr;
    float*   xdp_ = nullptr;
    float*   h_   = nullptr;
    float*   h_rot_ = nullptr;
    float*   xn_  = nullptr;
    float*   dyn_ = nullptr;
    float*   q_   = nullptr;
    float*   qn_  = nullptr;
    float*   k_   = nullptr;
    float*   v_   = nullptr;
    float*   kblk_= nullptr;
    float*   o_   = nullptr;
    float*   gate_= nullptr;
    float*   up_  = nullptr;
    float*   mlp_ = nullptr;
    float*   part_= nullptr;
    float*   fn_  = nullptr;
    void*    d_q8_head_ = nullptr;
    float*   hsel_= nullptr;

    float*    logits_     = nullptr;
    uint32_t* topscratch_ = nullptr;
    float*    topval_     = nullptr;
    int32_t*  toptok_     = nullptr;
    int32_t*  d_out_tok_  = nullptr;
    float*    d_out_prob_ = nullptr;
};

}  // namespace strata::q4lite
