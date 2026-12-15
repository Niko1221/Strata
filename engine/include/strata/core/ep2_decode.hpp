#pragma once

#include "strata/core/ep2_policy.hpp"
#include "strata/core/expert_cache.hpp"
#include "strata/core/expert_source.hpp"
#include "strata/core/geometry.hpp"
#include "strata/core/native_dense.hpp"
#include "strata/core/native_head.hpp"
#include "strata/core/session.hpp"
#include "strata/core/weights.hpp"
#include "strata/kernels/sampler.hpp"
#include "strata/kernels/verify_kernels.hpp"

#include <cuda_runtime.h>
#include <cstdint>
#include <memory>
#include <condition_variable>
#include <mutex>
#include <thread>
#include <string>
#include <utility>
#include <vector>

namespace strata::core {

class Verifier;

class Ep2Decode {
public:
    Ep2Decode() = default;
    ~Ep2Decode();
    Ep2Decode(const Ep2Decode&) = delete;
    Ep2Decode& operator=(const Ep2Decode&) = delete;

    struct Config {
        std::vector<SessionState*> slots;
        int dev0 = 0;
        int dev1 = 1;
        int max_t = strata::kernels::kVerifyNarrowT;
        int reserve_mib = 512;
        uint64_t reserve0_extra_bytes = 0;
        bool width_prompt = false;
        uint64_t width_prompt_bytes = 0;  // half experts cannot be lent as full slots
        uint64_t graph_headroom0_bytes = 96ull << 20;
        uint64_t graph_headroom1_bytes = 64ull << 20;
        int64_t max_slots_gpu1 = 0;
    };

    bool init(const Config& cfg,
              WeightTable& wt0,
              NativeDense* native_dense0,
              const ModelGeometry& g,
              SessionState& ss0,
              const NativeHead& head0,
              ExpertCache& cache0,
              ExpertSource& src,
              const std::vector<std::pair<int32_t, int32_t>>& ranked,
              std::string& err);

    void close();
    bool width_split() const { return width_split_; }
    bool active() const { return active_; }
    int nonfinite_row() const { return nf_row_; }
    int64_t nonfinite_pos() const { return nf_pos_; }
    bool nonfinite_in(int t) const { return t >= 0 && t < max_t_ && (nf_mask_ & (1u << t)); }
    bool dropped_native_dense() const { return dropped_native_dense_; }
    uint64_t native_dense_freed_bytes() const { return vram_native_freed_; }
    int dev0() const { return r_[0].dev; }
    bool prepare_prefill_weights(uint64_t keep_ram, std::string& err);
    int dev1() const { return r_[1].dev; }
    const ExpertCache& cache1() const { return cache1_; }
    int max_t() const { return max_t_; }
    /// Bind before graph capture. Rank 0 writes the replicated block inputs in verifier row order.
    void set_block_taps(const Verifier& taps) { block_taps_ = &taps; }
    int64_t vocab() const { return n_vocab_; }
    int64_t slots0() const { return slots0_; }
    int64_t slots1() const { return slots1_; }
    uint64_t cache_bytes() const { return r_[0].vram_cache + r_[1].vram_cache; }
    int64_t union_resident() const { return union_resident_; }
    bool p2p_active() const { return p2p_active_; }
    bool kv_streamed() const { return kv_streamed_; }
    int64_t kv_resident_cells() const { return kv_resident_cells_; }
    uint64_t host_kv_bytes() const { return r_[0].host_kv_bytes + r_[1].host_kv_bytes; }
    double probe_us() const { return probe_us_; }
    const float* final_R_all(int device = -1) const { return active_ ? r_[device == r_[1].dev ? 1 : 0].R : nullptr; }
    const float* final_R(int t) const {
        return active_ ? (r_[0].R + (size_t) t * (size_t) (g_.hc * g_.n_embd)) : nullptr;
    }

    const std::vector<int32_t>& host_res0() const { return host_res_[0]; }
    const std::vector<int32_t>& host_res1() const { return host_res_[1]; }
    const std::vector<int32_t>& host_res_union() const { return host_res_union_; }

    bool sync_from_prefill(const SessionState& ss0, int64_t n_ctx, std::string& err);
    bool sync_to_prefill(SessionState& ss0, int64_t n_ctx, std::string& err);

    bool set_logit_bias(const std::vector<float>& bias, std::string& err);
    void set_sampling(const strata::kernels::SamplerParams& sp) { sampling_ = sp; }
    void set_history(const int32_t* d_hist, int len) { hist_d_ = d_hist; hist_len_ = len; }

    bool run(int T, const int32_t* tokens, int64_t pos0, ExpertDispatch& cpu_dispatch,
             int32_t* out, std::string& err);
    bool commit(int n_keep, std::string& err);

    void plan_ple(const uint32_t* keys, int count);
    bool run_slots(const int* rows, int T, const int32_t* tokens, const int64_t* pos,
                   ExpertDispatch& cpu_dispatch, int32_t* out, std::string& err);
    bool commit_slots(const int* keep, std::string& err);
    bool sync_slot(int slot, int64_t cells, bool admit, std::string& err);
    bool set_slot_sampling(int slot, const strata::kernels::SamplerParams& sp,
                           const std::vector<float>& bias, std::string& err);
    void set_slot_history(int slot, const int32_t* tail, int64_t n);
    bool wait_commit(std::string& err);
    bool wait_adapt(std::string& err);
    bool copy_logits(int row, float* host_dst) const;
    bool profile_active() const { return profile_every_ > 0 || stamps_every_ > 0; }
    void observe_commit_ms(double ms, double emit_ms = 0.0);
    void observe_draft_ms(double ms);
    void print_profile(const char* tag = "decode") const;
    void print_stamps(const char* tag = "decode") const;
    void print_stats(const char* tag = "decode") const;
    void print_vram_budget(const char* tag = "init") const;

private:
    struct NativeSlice {
        void* data = nullptr;
        int type = -1;
        uint64_t bytes = 0;
    };

    struct LayerShard {
        // Duplicated HC / router weights on rank 1 (rank 0 aliases wt0_)
        const float* hc_norm[2] = {};
        const uint16_t* hc_down[2] = {};
        const uint16_t* hc_up[2] = {};
        const uint16_t* hc_inj[2] = {};
        const uint8_t* hc_q8_down[2] = {};
        const uint8_t* hc_q8_up[2] = {};
        const uint8_t* hc_q8_inj[2] = {};
        const float* hc_s_down[2] = {};
        const float* hc_s_up[2] = {};
        const uint16_t* router = nullptr;
        const uint16_t* shexp_gate_inp = nullptr;

        // TP-split shared expert (n_ff = 256 per rank)
        NativeSlice shexp_gate;
        NativeSlice shexp_up;
        NativeSlice shexp_down;

        // GDN half-head weights (HK=8, HV=16, C=4096, ZV=2048)
        NativeSlice gdn_qkv;
        NativeSlice gdn_gate;
        NativeSlice gdn_out;
        const float* gdn_conv = nullptr;
        const uint16_t* gdn_alpha = nullptr;
        const uint16_t* gdn_beta = nullptr;
        const float* gdn_dt = nullptr;
        const float* gdn_a = nullptr;
        const float* gdn_norm = nullptr;

        // QSA half-head weights (NH=8, NKV=1, HD=256) + duplicated tiny indexer
        NativeSlice qsa_q;
        NativeSlice qsa_k;
        NativeSlice qsa_v;
        NativeSlice qsa_o;
        const float* qsa_q_norm = nullptr;
        const float* qsa_k_norm = nullptr;
        const uint16_t* idx_k = nullptr;
        const float* idx_k_norm = nullptr;
        const uint16_t* idx_q = nullptr;
        const float* idx_q_norm = nullptr;
    };

    struct HeadShard {
        const float* hc_norm = nullptr;
        const uint16_t* hc_down = nullptr;
        const uint16_t* hc_up = nullptr;
        const uint8_t* hc_q8_down = nullptr;
        const uint8_t* hc_q8_up = nullptr;
        const float* hc_s_down = nullptr;
        const float* hc_s_up = nullptr;
        void* w = nullptr;
        int type = -1;
        int rows = 0;
        int row_offset = 0;
        uint64_t bytes = 0;
        bool owned = false;
    };

    // Slots own only persistent state. A group shares both ranks' weight shards,
    // expert caches, workspaces and transport with the solo session.
    struct Slot {
        SessionState* session = nullptr;
        std::vector<Ep2KvSplit> splits;
        std::vector<QsaState> qsa[2];
        float* gdn[2]{};
        float* ple[2]{};
        float* bias = nullptr;
        float* bias1 = nullptr;
        strata::kernels::SamplerParams sampling{};
        std::vector<int32_t> tail;
    };
    struct Span { int slot, first, count; };
    struct SlotGraphs {
        uint64_t key = 0;
        uint64_t used = 0;
        cudaGraphExec_t forward[2]{}, commit[2]{};
    };
    std::vector<Slot> slots_;
    std::vector<Span> spans_;
    int slot_rows_[strata::kernels::kVerifyNarrowT]{};
    int64_t slot_pos_[strata::kernels::kVerifyNarrowT]{};
    SlotGraphs graphs_[12]{};
    SlotGraphs* current_ = nullptr;
    int32_t* slot_history_ = nullptr;
    int32_t* h_selection_ = nullptr;
    bool init_slots(const Config& cfg, std::string& err);
    bool sample_slots(int T, std::string& err);
    void free_graphs(SlotGraphs& graphs);
    struct RankState {
        int dev = -1;
        cudaStream_t cs = nullptr;
        cudaStream_t side_cs = nullptr, side2_cs = nullptr;
        cudaEvent_t fork = nullptr, join = nullptr, join2 = nullptr;
        void branch(cudaStream_t main, bool both) {
            cudaEventRecord(fork, main);
            cudaStreamWaitEvent(side_cs, fork, 0);
            if (both) cudaStreamWaitEvent(side2_cs, fork, 0);
        }
        void rejoin(cudaStream_t main, bool both) {
            cudaEventRecord(join, side_cs);
            cudaStreamWaitEvent(main, join, 0);
            if (both) {
                cudaEventRecord(join2, side2_cs);
                cudaStreamWaitEvent(main, join2, 0);
            }
        }
        cudaStream_t adapt_cs = nullptr;
        void* wt_arena = nullptr;
        std::vector<void*> owned_allocs;
        std::vector<LayerShard> layers;
        HeadShard head;

        // Decode-only half-head session state (1 KV head, 16 GDN V-heads)
        void* state_arena = nullptr;
        float* gdn_state = nullptr;
        std::vector<QsaState> qsa_states;
        void* qsa_arena = nullptr;
        float* ple_hist = nullptr;
        float* ple_scratch = nullptr;
        strata::kernels::PleWeights ple_w{};

        // Expert cache (rank 0 uses caller's cache0; rank 1 owns cache1)
        const uint8_t* cache_base = nullptr;
        const uint64_t* slot_off_h = nullptr;
        unsigned long long* slot_off_d = nullptr;
        int64_t n_slots = 0;
        int64_t blob_max = 0;
        int32_t* d_res = nullptr;
        int32_t* d_res_union = nullptr;

        // Workspace buffers (allocated once at init)
        void* ws_arena = nullptr;
        int32_t* tok = nullptr;
        int32_t* step = nullptr;
        int32_t* pos = nullptr;
        int32_t* commit_buf = nullptr;
        float* emb = nullptr;
        float* R = nullptr;
        float* bo = nullptr;
        float* inj = nullptr;
        float* inj2 = nullptr;
        float* lo = nullptr;
        float* rs = nullptr;
        float* mixed = nullptr;
        float* xn = nullptr;
        float* ple = nullptr;
        float* hist_snap = nullptr;
        uint8_t* xq = nullptr;
        uint8_t* xil = nullptr;
        unsigned* qcnt = nullptr;
        uint8_t* nat_xq = nullptr;
        float* nat_xr = nullptr;
        float* had_sx = nullptr;
        float* had_sh = nullptr;
        float* qkv_L = nullptr;
        float* h_L = nullptr;
        float* gate_L = nullptr;
        float* beta_L = nullptr;
        float* z = nullptr;
        float* y = nullptr;
        float* qfull = nullptr;
        float* qcur = nullptr;
        float* kcur = nullptr;
        float* vcur = nullptr;
        float* idx_raw_L = nullptr;
        float* qidx = nullptr;
        float* scores = nullptr;
        int32_t* sel = nullptr;
        float* attn = nullptr;
        float* attn32 = nullptr;
        float* attn_scratch = nullptr;
        float* tail_snap = nullptr;
        float* router_logits = nullptr;
        int32_t* ids = nullptr;
        float* w = nullptr;
        uint16_t* sh_bf16 = nullptr;
        float* sh_gate = nullptr;
        float* sh_up = nullptr;
        float* sh_g = nullptr;
        float* shared = nullptr;
        float* hit_out = nullptr;
        int32_t* plan = nullptr;
        uint8_t* hit_scratch = nullptr;
        float* head_mixed = nullptr;
        float* head_logits = nullptr;
        strata::kernels::SamplerSlotRow* m_sample = nullptr;
        strata::kernels::SamplerSlotRow* sample = nullptr;
        int* m_history = nullptr;
        void* m_pairs = nullptr;
        void* shortlist = nullptr;
        void* parts = nullptr;
        uint8_t* arg_scratch = nullptr;
        float* max_val = nullptr;
        int32_t* max_idx = nullptr;
        int32_t* one = nullptr;

        // P2P / mailbox state
        uint32_t* d_win_gen = nullptr;
        uint32_t* d_miss_seq = nullptr;
        uint32_t* d_has_miss = nullptr;
        unsigned long long* d_hit_count = nullptr;
        unsigned long long* d_group_count = nullptr;
        unsigned long long* d_miss_layers = nullptr;
        unsigned long long* d_prof_ns = nullptr;  // [0]=mixer_ar_wait, [1]=miss_ack_spin, [2]=ffn_ar_wait, [3]=head_wait (ns)
        unsigned long long* d_stamps = nullptr;   // STRATA_EP2_STAMPS: %globaltimer ring written inside captured graphs
        std::vector<cudaEvent_t> prof_ev;

        float* mbox_local_buf = nullptr;
        uint32_t* mbox_local_flag = nullptr;
        float* mbox_peer_buf = nullptr;
        uint32_t* mbox_peer_flag = nullptr;
        float* head_local_val = nullptr;
        int32_t* head_local_idx = nullptr;
        uint32_t* head_local_flag = nullptr;
        float* head_peer_val = nullptr;
        int32_t* head_peer_idx = nullptr;
        uint32_t* head_peer_flag = nullptr;

        // Mapped device pointers for host-staged buffers
        int32_t* m_tok = nullptr;
        int32_t* m_step = nullptr;
        int32_t* m_pos = nullptr;
        int32_t* m_commit = nullptr;
        int32_t* m_selection = nullptr;
        float* m_ple = nullptr;
        uint32_t* m_ple_ready = nullptr;
        uint32_t* m_prof_go = nullptr;   // STRATA_EP2_PROFILE: host-opened gate in front of pre-queued replay
        int32_t* m_out = nullptr;
        uint32_t* m_nf = nullptr;
        float* m_x = nullptr;
        int32_t* m_ids = nullptr;
        int32_t* m_miss_layer = nullptr;
        uint32_t* m_miss_seq = nullptr;
        uint32_t* m_miss_ack = nullptr;
        float* m_ymiss = nullptr;
        uint32_t* m_win_done = nullptr;
        uint32_t* m_err = nullptr;
        int32_t* m_all_ids = nullptr;

        // Captured CUDA graphs (index = T in 1..kVerifyNarrowT)
        cudaGraphExec_t exec[strata::kernels::kVerifyNarrowT + 1] = {};
        size_t exec_nodes[strata::kernels::kVerifyNarrowT + 1] = {};
        cudaGraphExec_t commit_exec = nullptr;
        cudaEvent_t commit_done = nullptr;
        cudaEvent_t adapt_done = nullptr;

        // VRAM budget accounting (bytes)
        uint64_t vram_total = 0;
        uint64_t vram_free_before = 0;
        uint64_t vram_weights = 0;
        uint64_t vram_state = 0;
        uint64_t vram_gdn = 0;
        uint64_t vram_qsa = 0;
        uint64_t vram_ws = 0;
        uint64_t vram_cache = 0;
        uint64_t vram_keep = 0;
        uint64_t host_kv_bytes = 0;
    };

    struct ProfileHooks {
        cudaEvent_t* ev = nullptr;
        unsigned long long* spin_ns = nullptr;
    };

    struct ProfileAccum {
        int64_t windows = 0;
        int64_t tokens_t = 0;
        double prologue_ms[2] = {};
        double hc_ple_ms[2] = {};
        double mixer_gdn_ms[2] = {};
        double mixer_qsa_ms[2] = {};
        double mixer_ar_ms[2] = {};
        double mixer_ar_wait_ms[2] = {};
        double router_plan_ms[2] = {};
        double shared_exp_ms[2] = {};
        double moe_gpu_ms[2] = {};
        double miss_join_ms[2] = {};
        double miss_join_spin_ms[2] = {};
        double ffn_comb_ar_ms[2] = {};
        double ffn_ar_wait_ms[2] = {};
        double head_logits_ms[2] = {};
        double head_wait_ms[2] = {};
        double total_gpu_ms[2] = {};
        int64_t commit_n = 0;
        double commit_ms = 0.0;
        int64_t draft_n = 0;
        double draft_ms = 0.0;
    };

    bool validate_weights(const WeightTable& wt0, const NativeHead& head0, const SessionState& ss0,
                          std::string& err) const;
    bool init_weights(WeightTable& wt0, NativeDense* native_dense0, const NativeHead& head0,
                      const SessionState& ss0, std::string& err);
    bool verify_split_prefill_parity(const WeightTable& wt0, std::string& err);
    bool init_mailbox(std::string& err);
    bool probe_p2p(std::string& err);
    bool probe_card_speed(ExpertCache& cache0, ExpertCache& cache1, ExpertSource& src,
                          double& ms0_out, double& ms1_out, int64_t& probe_layer_out,
                          int& probe_slots_out, int& probe_evals_out, std::string& err);
    bool init_decode_state(SessionState& ss0, std::string& err);
    bool init_workspace(int rank, const SessionState& ss0, std::string& err);
    bool capture_rank(int rank, int T, std::string& err);
    bool capture_commit_rank(int rank, std::string& err);
    void record_prologue(int rank, int T, cudaStream_t cs, unsigned long long* stamps = nullptr);
    void record_layer_mixer(int rank, int T, int64_t l, int64_t gi, int64_t qi, uint32_t& ar_step,
                            bool self_commit, cudaStream_t cs, const ProfileHooks* prof = nullptr,
                            unsigned long long* stamps = nullptr);
    bool record_layer_ffn_local(int rank, int T, int64_t l, uint32_t& ar_step, cudaStream_t cs,
                                const ProfileHooks* prof = nullptr, unsigned long long* stamps = nullptr);
    void record_layer_ffn_ar(int rank, int T, int64_t l, uint32_t& ar_step, bool sg_deferred,
                             cudaStream_t cs, const ProfileHooks* prof = nullptr,
                             unsigned long long* stamps = nullptr);
    void record_head(int rank, int T, uint32_t& ar_step, cudaStream_t cs, const ProfileHooks* prof = nullptr,
                     unsigned long long* stamps = nullptr);
    bool record_rank(int rank, int T, cudaStream_t cs, std::string& err);
    bool run_profiled_replay(int T, bool self_commit, ExpertDispatch& cpu_dispatch,
                             const uint32_t* ple_rows, std::string& err);
    void accumulate_profile(int T);
    void accumulate_stamps(int T);
    bool run_check_first_token(int32_t token, int64_t pos0, ExpertDispatch& cpu_dispatch, std::string& err);
    bool prepare_check_window(int T, const int32_t* tokens, int64_t pos0, ExpertDispatch& cpu_dispatch, std::string& err);
    void report_check_window_forward(const int32_t* out);
    void report_check_window_commit(int n_keep);
    void stage_inputs(int T, const int32_t* tokens, int64_t pos0);
    bool maybe_adapt(int T, std::string& err);

    struct MultiCheckState {
        bool pending = false;
        int T = 0;
        int64_t pos0 = 0;
        std::vector<int32_t> tokens;
        std::vector<std::vector<float>> ref_R;
        std::vector<std::vector<float>> ref_logits;
        std::vector<std::vector<float>> ref_gdn0;
        std::vector<std::vector<float>> ref_gdn_last;
        std::vector<std::vector<float>> ref_qsa0_tail, ref_qsa1_tail;
        std::vector<std::vector<float>> ref_ple_hist;
    };

    bool width_split_ = false;
    bool active_ = false;
    bool p2p_active_ = false;
    bool gdn_grouped_ = false;
    bool ple_enabled_ = false;
    bool hc_q8_active_ = false;
    bool hc_fast_active_ = false;
    bool hc_split_active_ = false;
    bool dropped_native_dense_ = false;
    uint64_t vram_native_freed_ = 0;
    int check_mode_ = 0;
    int profile_every_ = 0;
    int stamps_every_ = 0;
    bool commit_async_ = true;
    bool commit_pending_ = false;
    bool adapt_enabled_ = false;
    bool adapt_pending_[2] = {false, false};
    int64_t adapt_windows_ = 0;
    int64_t adapt_req_windows_ = 0;
    double card_cost_[2] = {1.0, 1.0};
    float adapt_decay_ = 0.80f;
    const char* adapt_every_env_ = nullptr;
    const char* adapt_swaps_env_ = nullptr;
    const char* adapt_min_gain_env_ = nullptr;
    bool check_done_ = false;
    bool check_multi_done_ = false;
    MultiCheckState multi_chk_;
    ProfileAccum prof_acc_{};
    Ep2StampAccum stamp_acc_{};
    std::vector<uint8_t> layer_is_qsa_;
    std::vector<unsigned long long> h_stamps_scratch_;
    double probe_us_ = 0.0;
    int max_t_ = 0;
    const Verifier* block_taps_ = nullptr;
    int last_t_ = 0;
    int64_t last_pos0_ = 0;
    int32_t last_tokens_[strata::kernels::kVerifyNarrowT] = {};
    int64_t n_vocab_ = 0;
    int64_t cap_ = 0;
    int64_t max_blocks_ = 0;
    int64_t max_cells_ = 0;
    bool ss0_split_kv_ = false;
    bool kv_streamed_ = false;
    int64_t kv_resident_cells_ = 0;
    uint64_t vram_ss0_qsa_ = 0;
    const char* kv_fmt_ = "fp16";
    bool transfer_gdn(float* full, int stride, bool split, std::string& err);
    float* mapped_stage0_ = nullptr;
    uint8_t* h_kv_stage_ = nullptr;
    size_t h_kv_stage_bytes_ = 0;
    int64_t attn_scratch_floats_ = 0;
    int64_t plan_i32_ = 0;
    int64_t plan_ptr_off_ = 0;
    int64_t slots0_ = 0;
    int64_t slots1_ = 0;
    int64_t union_resident_ = 0;
    int64_t dup_resident_ = 0;
    int reserve_mib_ = 512;
    uint64_t reserve0_extra_ = 0;
    uint64_t graph_headroom_[2] = {};
    unsigned long long timeout_cycles_ = 0;

    ModelGeometry g_{};
    ModelGeometry g_half_{};
    WeightTable* wt0_ = nullptr;
    const NativeHead* head0_ = nullptr;
    SessionState* ss0_ = nullptr;
    ExpertCache* cache0_ = nullptr;
    ExpertSource* src_ = nullptr;
    std::unique_ptr<uint8_t[]> prefill_weights_;
    std::vector<Ep2WeightSplit> split_specs_;
    std::vector<std::string> split_names_;
    std::vector<Ep2KvSplit> kv_splits_;
    ExpertCache cache1_;
    RankState r_[2];
    std::vector<int32_t> host_res_[2];
    std::vector<int32_t> host_res_union_;
    std::vector<int32_t> profile_rank_;
    std::vector<float> adapt_usage_;
    std::vector<float> adapt_load_[2];
    std::vector<uint8_t> adapt_active_;

    // Shared portable pinned host buffers (accessible from both GPUs)
    int32_t* h_tok_ = nullptr;
    int32_t* h_step_ = nullptr;
    int32_t* h_pos_ = nullptr;
    int32_t* h_commit_ = nullptr;
    float* h_ple_ = nullptr;
    // A second mapped plane holds the next group's speculative gather.
    std::vector<uint32_t> ple_plan_, ple_keys_;
    std::mutex ple_mutex_;
    std::condition_variable ple_cv_;
    std::thread ple_worker_;
    std::string ple_error_;
    unsigned long long ple_hits_ = 0, ple_issued_ = 0;
    bool ple_stop_ = false, ple_busy_ = false;
    void start_ple();
    bool finish_ple(std::string& err);
    uint32_t* h_ple_ready_ = nullptr;
    uint32_t* h_prof_go_ = nullptr;
    int32_t* h_out_ = nullptr;
    uint32_t* h_nf_ = nullptr;
    uint32_t nf_mask_ = 0;
    int nf_row_ = -1;
    int64_t nf_pos_ = -1;
    float* h_x_ = nullptr;
    int32_t* h_ids_ = nullptr;
    int32_t* h_miss_layer_ = nullptr;
    uint32_t* h_miss_seq_ = nullptr;
    uint32_t* h_miss_ack_ = nullptr;
    float* h_ymiss_ = nullptr;
    uint32_t* h_win_done_ = nullptr;
    uint32_t* h_err_ = nullptr;
    int32_t* h_all_ids_ = nullptr;
    int32_t* h_res_stage_[2] = {};
    int32_t* h_res_union_stage_ = nullptr;

    // Fallback host mailboxes if P2P direct writes fail probe
    float* h_mbox_buf_[2] = {};
    uint32_t* h_mbox_flag_[2] = {};
    float* h_head_val_ = nullptr;
    int32_t* h_head_idx_ = nullptr;
    uint32_t* h_head_flag_ = nullptr;

    // Optional sampling + full logits scratch for non-greedy / STRATA_DUMP_FIRST_LOGITS
    float* bias_dev0_ = nullptr;
    float* bias_dev1_ = nullptr;
    using SampleRow = strata::kernels::SamplerSlotRow;
    SampleRow* h_sample_ = nullptr;
    int* h_history_ = nullptr;
    void* h_pairs_ = nullptr;
    bool stage_sampler(int T, int64_t pos, bool& compact, std::string& err);
    strata::kernels::SamplerParams sampling_{};
    const int32_t* hist_d_ = nullptr;
    int hist_len_ = 0;
    float* full_logits_dev0_ = nullptr;
    float* host_logits1_ = nullptr;

    // Telemetry
    mutable int64_t stat_windows_ = 0;
    mutable int64_t stat_tokens_ = 0;
    mutable int64_t stat_cpu_miss_layers_ = 0;
    mutable int64_t stat_adapt_swaps_ = 0;
};

}  // namespace strata::core
