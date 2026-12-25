// mc5_hip.hpp — Unified MiniCPM5 execution engine (HIP gfx1200 with hybrid VRAM/CPU expert offload, or CPU reference).
#pragma once

#include "mc5_cpu.hpp"
#include "mc5_dspark.hpp"
#include "strata/core/gpu_duty_limiter.hpp"
#include "strata/core/lora_adapter.hpp"
#include "strata/core/minicpm5_config.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace strata::mc5 {

struct RunnerOptions {
    int max_ctx = 2048;
    int device_id = 0;
    bool cpu_only = false;
    uint64_t vram_cap_mib = 0;
    uint64_t vram_reserve_mib = 0;
    int gpu_usage_limit = 100;
    // Optional test override: cap number of VRAM-resident experts per layer (-1 = auto from VRAM budget)
    int force_vram_experts_per_layer = -1;
    // Optional LoRA adapters ("PATH[:SCALE]")
    std::vector<std::string> lora_paths;
    // Optional DSpark block drafter GGUF
    std::string draft_path;
    int draft_window = 7;
    float draft_conf = 0.0f;
};

struct RuntimeStats {
    bool using_hip = false;
    std::string device_name = "CPU";
    std::string hip_arch;
    uint64_t vram_total_mib = 0;
    uint64_t vram_budget_mib = 0;
    uint64_t vram_reserve_mib = 0;
    uint64_t vram_used_mib = 0;
    int gpu_usage_limit = 100;
    int experts_total = 0;
    int experts_on_gpu = 0;
    int experts_on_cpu = 0;
    uint64_t ram_total_mib = 0;
    bool cpu_expert_offload = false;
    bool mmapped = false;
    double load_ms = 0.0;
    std::string plan_note;
    bool has_drafter = false;
    int draft_window = 0;
    float draft_conf = 0.0f;
    int lora_count = 0;
    int lora_tensors_bound = 0;
};

#ifdef MC5_ENABLE_HIP
/// Unit-test helper: run a single matvec on HIP gfx1200 to verify quantized kernel parity (Q4_K/Q6_K/etc.).
bool matvec_hip_test(const uint8_t* w_host, uint32_t type, int n_rows, int n_cols,
                     const float* x_host, float* y_host, std::string& err);
#endif

class Mc5Runner {
public:
    Mc5Runner() = default;
    ~Mc5Runner();

    Mc5Runner(const Mc5Runner&) = delete;
    Mc5Runner& operator=(const Mc5Runner&) = delete;

    bool init(const Mc5Model& model, const RunnerOptions& opts, std::string& err);
    void reset_kv();
    bool forward_token(int32_t token_id, int pos, std::vector<float>& logits, std::string& err);
    bool forward_batch(const int32_t* tokens, int n_tok, int start_pos,
                       std::vector<float>& logits_out, bool return_all_logits, std::string& err);
    bool forward_batch_greedy_ids(const int32_t* tokens, int n_tok, int start_pos,
                                  std::vector<int32_t>& greedy_ids_out, std::string& err);

    // DSpark speculative drafter interface (safe no-op / returns false when no drafter attached)
    bool dspark_available() const noexcept { return dspark_ != nullptr; }
    int dspark_block_size() const noexcept { return dspark_ ? dspark_->cfg.block_size : 0; }
    bool dspark_update_from_last_forward(int n_accepted, int start_pos, std::string& err);
    bool dspark_draft(int32_t anchor_token, int ctx_len, int max_window, float conf_thresh,
                      std::vector<int32_t>& draft_tokens, std::string& err);

    const RuntimeStats& stats() const noexcept { return stats_; }
    const strata::core::MiniCPM5RuntimePlan& plan() const noexcept { return plan_; }
    int max_ctx() const noexcept { return opts_.max_ctx; }
    const std::vector<strata::core::LoraAdapter>& loras() const noexcept { return loras_; }

private:
    const Mc5Model* model_ = nullptr;
    RunnerOptions opts_;
    RuntimeStats stats_;
    strata::core::MiniCPM5RuntimePlan plan_;
    strata::core::GpuDutyLimiter limiter_;
    KvCache cpu_kv_;
    std::vector<strata::core::LoraAdapter> loras_;
    std::unique_ptr<Mc5DsparkModel> dspark_;
    KvCache dspark_cpu_kv_;
    std::vector<float> cpu_last_taps_;

    struct HipState;
    HipState* hip_ = nullptr;

    bool forward_batch_impl(const int32_t* tokens, int n_tok, int start_pos,
                            std::vector<float>* logits_out, std::vector<int32_t>* greedy_ids_out,
                            bool return_all_logits, std::string& err);
};

}  // namespace strata::mc5
