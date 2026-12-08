// src/q4lite/q4_mtp.hpp - Qwen4-35B-A3B 1-Layer Co-Trained Multi-Token Prediction (MTP) Drafter (Gate G5).
#pragma once

#include "q4_attn.hpp"
#include "q4_model.hpp"
#include "q4_moe.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <functional>
#include <random>
#include <string>
#include <vector>

namespace strata::q4lite {

class Q4Engine;

struct MtpTrunk {
    const float* pre_emb_norm = nullptr;
    const float* pre_hid_norm = nullptr;
    const uint16_t* fc_emb    = nullptr;
    const uint16_t* fc_hid    = nullptr;

    const float* ahc_norm = nullptr;
    const uint16_t *ahc_down = nullptr, *ahc_up = nullptr, *ahc_inj = nullptr;
    const float* mhc_norm = nullptr;
    const uint16_t *mhc_down = nullptr, *mhc_up = nullptr, *mhc_inj = nullptr;
    const float* fhc_norm = nullptr;
    const uint16_t *fhc_down = nullptr, *fhc_up = nullptr;

    const uint16_t *q_proj = nullptr, *k_proj = nullptr, *v_proj = nullptr, *o_proj = nullptr, *ix_qk = nullptr;
    const float *q_norm = nullptr, *k_norm = nullptr, *ix_q_ln = nullptr, *ix_k_ln = nullptr;

    const float* router  = nullptr;
    const float* sh_gate = nullptr;
    const uint16_t *sh_g = nullptr, *sh_u = nullptr, *sh_d = nullptr;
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
    uint8_t* trunk_arena_ = nullptr;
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

struct MtpSampleParams {
    float temperature = 0.0f, top_p = 1.0f, min_p = 0.0f;
    int top_k = 64;
    float pen_repeat = 1.0f, pen_freq = 0.0f, pen_present = 0.0f;
    int pen_last_n = 64, pen_from = -1;
    bool has_penalty() const { return pen_repeat != 1.0f || pen_freq != 0.0f || pen_present != 0.0f; }
    bool is_greedy_plain() const { return temperature <= 0.0f && !has_penalty(); }
};

class MtpEngine {
public:
    MtpEngine();
    ~MtpEngine();
    MtpEngine(const MtpEngine&) = delete;
    MtpEngine& operator=(const MtpEngine&) = delete;

    bool init(const GpuModel& main_model, const MtpModel& mtp_model, int max_tokens, int max_ctx, int device, std::string& err, int mtp_vocab = 65536);
    void set_mtp_vocab(int v);
    int mtp_vocab() const;
    static size_t estimate_vram_bytes(const Q4Cfg& cfg, int max_tokens, int max_ctx);
    void destroy();
    void reset();

    int pos() const { return pos_; }
    const float* device_last_r39() const;

    bool prefill_kv(const float* d_R_prev, const int* next_ids, int N, std::string& err);

    bool generate_greedy(Q4Engine& main_eng, int first_tok, const float* d_last_r39, int gen_tokens, int draft_k,
                         std::vector<int>& out_tokens, MtpStats& stats, std::string& err,
                         const int* prompt_ids = nullptr, int prompt_len = 0);

    // Streaming speculative generation for `--serve` (supports both greedy and sampled/penalized requests + STOP + EOS)
    bool generate_serve(Q4Engine& main_eng, int first_tok, const float* d_last_r39,
                        int max_more_tokens, int draft_k, const MtpSampleParams& sp, std::mt19937_64& rng,
                        std::vector<int>& seq_tokens,
                        const std::function<bool(int)>& on_token,
                        const std::function<bool()>& should_stop,
                        bool& hit_nonfinite, MtpStats& stats, std::string& err);

private:
    struct Impl;
    Impl* p_ = nullptr;
    const GpuModel* main_ = nullptr;
    const MtpModel* mtp_ = nullptr;
    int pos_ = 0;
};

}  // namespace strata::q4lite
