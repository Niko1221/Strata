// src/q4lite/q4_mtp.hpp - Qwen4-35B-A3B 1-Layer Co-Trained Multi-Token Prediction (MTP) Drafter (Gate G5).
//
// Loads Qwen4-35B-A3B-MTP.strata (~0.35 GiB: 29 BF16/F32 trunk tensors + 256 S3_K / S2_E8P routed experts) and runs
// k-step TTT speculative drafting on GPU VRAM (reusing the main model's embed_tokens and lm_head) with O(1) sparse QSA
// KV cache up to 128K context and lossless batch verification + rollback on Q4Engine.
#pragma once

#include "q4_attn.hpp"
#include "q4_model.hpp"
#include "q4_moe.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <string>
#include <vector>

namespace strata::q4lite {

class Q4Engine;

struct MtpTrunk {
    const float* pre_emb_norm = nullptr;   // [2048] raw (1 + w)
    const float* pre_hid_norm = nullptr;   // [8192] raw (1 + w)
    const float* fc_emb       = nullptr;   // [2048, 2048]
    const float* fc_hid       = nullptr;   // [2048, 2048]

    const float* ahc_norm = nullptr, *ahc_down = nullptr, *ahc_up = nullptr, *ahc_inj = nullptr;
    const float* mhc_norm = nullptr, *mhc_down = nullptr, *mhc_up = nullptr, *mhc_inj = nullptr;
    const float* fhc_norm = nullptr, *fhc_down = nullptr, *fhc_up = nullptr;

    const float* q_proj = nullptr, *k_proj = nullptr, *v_proj = nullptr, *o_proj = nullptr;
    const float* q_norm = nullptr, *k_norm = nullptr;
    const float* ix_qk  = nullptr, *ix_q_ln = nullptr, *ix_k_ln = nullptr;

    const float* router  = nullptr;        // [256, 2048]
    const float* sh_g    = nullptr;        // [512, 2048]
    const float* sh_u    = nullptr;        // [512, 2048]
    const float* sh_d    = nullptr;        // [2048, 512]
    const float* sh_gate = nullptr;        // [2048]
};

class MtpModel {
public:
    MtpModel() = default;
    ~MtpModel() { release(); }
    MtpModel(const MtpModel&) = delete;
    MtpModel& operator=(const MtpModel&) = delete;

    bool load(const std::string& path, int device, std::string& err);
    void release();
    bool loaded() const { return trunk_arena_ != nullptr && sec4_ != nullptr; }
    uint64_t bytes() const { return trunk_bytes_ + sec4_bytes_; }

    MtpTrunk w;
    uint8_t* sec4_ = nullptr;
    ExpertDesc* d_experts_ = nullptr;
    std::vector<ExpertDesc> h_experts_;
    uint64_t trunk_bytes_ = 0, sec4_bytes_ = 0;

private:
    float* trunk_arena_ = nullptr;
};

struct MtpStats {
    int verify_cycles = 0;
    int draft_proposed = 0;
    int draft_accepted = 0;
    int step_proposed[8] = {};
    int step_accepted[8] = {};
    double draft_ms = 0.0;
    double verify_ms = 0.0;
};

class MtpEngine {
public:
    MtpEngine();
    ~MtpEngine();
    MtpEngine(const MtpEngine&) = delete;
    MtpEngine& operator=(const MtpEngine&) = delete;

    bool init(const GpuModel& main_model, const MtpModel& mtp_model, int max_tokens, int max_ctx, int device, std::string& err);
    void destroy();
    void reset();

    int pos() const { return pos_; }

    // Populate MTP KV cache over a prefill sequence: feeds (d_R_prev [N, 8192], next_ids [N]) at pos_ .. pos_ + N - 1 without computing logits.
    bool prefill_kv(const float* d_R_prev, const int* next_ids, int N, std::string& err);

    // Lossless greedy / top-1 speculative generation of `gen_tokens` new tokens starting from the first unverified token `first_tok`
    // (sampled from the prompt's final logits) and `d_last_r39` ([8192] float on device from the prompt's final token).
    // Appends all generated tokens (including `first_tok` if count >= 1) to `out_tokens`.
    bool generate_greedy(Q4Engine& main_eng, int first_tok, const float* d_last_r39, int gen_tokens, int draft_k,
                         std::vector<int>& out_tokens, MtpStats& stats, std::string& err);

private:
    struct Impl;
    Impl* p_ = nullptr;
    const GpuModel* main_ = nullptr;
    const MtpModel* mtp_ = nullptr;
    int pos_ = 0;
};

}  // namespace strata::q4lite
