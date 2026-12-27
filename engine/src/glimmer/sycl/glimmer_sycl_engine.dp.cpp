// engine/src/glimmer/sycl/glimmer_sycl_engine.dp.cpp
// Cleanroom Intel Arc SYCL + Xe2 ESIMD XMX implementation of GlimmerEngine
// (Muse-Glimmer 1.5 + DFlash-2 + SuffixDrafter + C1..C64 Paged Batching + Hybrid CPU/GPU FFN + Vision).
// Zero unguarded Win32 calls (Windows & Linux portable); zero user env vars required.

#include "glimmer_cpu_ffn.hpp"
#include "glimmer_cpu_selector.hpp"
#include "glimmer_engine.hpp"
#include "glimmer_host_pool.hpp"
#include "glimmer_kv_pool.hpp"
#include "glimmer_planner.hpp"
#include "glimmer_suffix.hpp"
#include "glimmer_vision.hpp"
#include "nc_image_ids.hpp"

#include "glimmer_sycl_kernels.hpp"
#include "glimmer_sycl_sampling.hpp"
#include "glimmer_sycl_tables.hpp"
#include "glimmer_sycl_w3.hpp"
#include "sycl_rt.hpp"

#include <sycl/sycl.hpp>
#if __has_include(<sycl/ext/oneapi/experimental/graph.hpp>)
#include <sycl/ext/oneapi/experimental/graph.hpp>
#define GLIMMER_SYCL_HAS_GRAPH 1
#else
#define GLIMMER_SYCL_HAS_GRAPH 0
#endif

#include <algorithm>
#include <array>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace strata::glimmer {

namespace {

using sycl_kernels::DraftCand;
using sycl_kernels::KvCacheFmt;
using sycl_kernels::Q81BlockRaw;
using sycl_kernels::Q81Tile16;
using sycl_kernels::Q81Tile16Split;
using sycl_kernels::VerifyWindow;

inline double now_sec() {
    using clk = std::chrono::steady_clock;
    return std::chrono::duration<double>(clk::now().time_since_epoch()).count();
}

inline bool is_float_qtype(int qt) noexcept {
    return qt == 0 || qt == 1 || qt == 30;
}

inline GlimmerKvFormat kv_mode_to_planner_fmt(KvMode m) noexcept {
    switch (m) {
        case KvMode::Fp16:  return GlimmerKvFormat::Fp16;
        case KvMode::Q8_0:  return GlimmerKvFormat::Q8_0;
        case KvMode::Q5_0:  return GlimmerKvFormat::Q5_0;
        case KvMode::Q4_0:  return GlimmerKvFormat::Q4_0;
        case KvMode::Q4_1:  return GlimmerKvFormat::Q4_1;
        case KvMode::NvFp4: return GlimmerKvFormat::Nvfp4;
        default:            return GlimmerKvFormat::Auto;
    }
}

inline KvMode planner_fmt_to_kv_mode(GlimmerKvFormat f) noexcept {
    switch (f) {
        case GlimmerKvFormat::Fp16:  return KvMode::Fp16;
        case GlimmerKvFormat::Q8_0:  return KvMode::Q8_0;
        case GlimmerKvFormat::Q5_0:  return KvMode::Q5_0;
        case GlimmerKvFormat::Q4_0:  return KvMode::Q4_0;
        case GlimmerKvFormat::Q4_1:  return KvMode::Q4_1;
        case GlimmerKvFormat::Nvfp4: return KvMode::NvFp4;
        default:                     return KvMode::Fp16;
    }
}

inline KvCacheFmt kv_mode_to_kernel_fmt(KvMode m) noexcept {
    switch (m) {
        case KvMode::Fp16:  return KvCacheFmt::Fp16;
        case KvMode::Q8_0:  return KvCacheFmt::Q8_0;
        case KvMode::Q5_0:  return KvCacheFmt::Q5_0;
        case KvMode::Q4_0:  return KvCacheFmt::Q4_0;
        case KvMode::Q4_1:  return KvCacheFmt::Q4_1;
        case KvMode::NvFp4: return KvCacheFmt::NvFp4;
        default:            return KvCacheFmt::Fp16;
    }
}

inline const char* kv_mode_name(KvMode m) noexcept {
    switch (m) {
        case KvMode::Fp16:  return "fp16";
        case KvMode::Q8_0:  return "q8_0";
        case KvMode::Q5_0:  return "q5_0";
        case KvMode::Q4_0:  return "q4_0";
        case KvMode::Q4_1:  return "q4_1";
        case KvMode::NvFp4: return "nvfp4";
        default:            return "auto";
    }
}

inline size_t kv_row_bytes_for_mode(KvMode m, int n_kv, int head_dim) noexcept {
    switch (m) {
        case KvMode::Q8_0:  return static_cast<size_t>(sycl_kernels::kv8_stride(n_kv, head_dim));
        case KvMode::Q5_0:  return static_cast<size_t>(sycl_kernels::kvq_stride(n_kv, head_dim, true));
        case KvMode::Q4_0:  return static_cast<size_t>(sycl_kernels::kvq_stride(n_kv, head_dim, false));
        case KvMode::Q4_1:  return static_cast<size_t>(sycl_kernels::kv_q4_1_stride(n_kv, head_dim));
        case KvMode::NvFp4: return static_cast<size_t>(sycl_kernels::kv_nvfp4_stride(n_kv, head_dim));
        case KvMode::Fp16:
        default:            return static_cast<size_t>(n_kv) * static_cast<size_t>(head_dim) * sizeof(uint16_t);
    }
}

inline int batch_bucket(int B) noexcept {
    if (B <= 1)  return 1;
    if (B <= 2)  return 2;
    if (B <= 4)  return 4;
    if (B <= 8)  return 8;
    if (B <= 16) return 16;
    if (B <= 32) return 32;
    return 64;
}

template <typename T>
struct HostUsmBuf {
    T* ptr = nullptr;
    size_t count_ = 0;
    sycl::queue* q_ = nullptr;

    HostUsmBuf() = default;
    ~HostUsmBuf() { reset(); }
    HostUsmBuf(const HostUsmBuf&) = delete;
    HostUsmBuf& operator=(const HostUsmBuf&) = delete;

    void alloc(sycl::queue& q, size_t count) {
        reset();
        if (count == 0) return;
        ptr = sycl::malloc_host<T>(count, q);
        if (!ptr) throw std::runtime_error("SYCL malloc_host failed (" + std::to_string(count * sizeof(T)) + " B)");
        count_ = count;
        q_ = &q;
    }

    void reset() {
        if (ptr && q_) {
            sycl::free(ptr, *q_);
        }
        ptr = nullptr;
        count_ = 0;
        q_ = nullptr;
    }

    T* get() const noexcept { return ptr; }
    size_t count() const noexcept { return count_; }
    explicit operator bool() const noexcept { return ptr != nullptr; }
};

enum class ActBufFormat { Invalid, Fp16, Bf16 };
enum class LogitMode { None, LastRaw, AllRaw, LastGreedyArgmax, AllGreedyArgmax };

struct SyclDeviceWorkspace {
    static constexpr size_t kTileDeqBytesDefault = 32ull * 1024ull * 1024ull;
    static constexpr int kMaxKvSplits = 16;

    int dev = 0;
    sycl::queue* q = nullptr;
    sycl::queue* copy_q = nullptr;
    sycl_rt::SyclIqTables iq_tbl{};

    uint16_t* tile_deq_buf = nullptr;
    size_t tile_deq_bytes = kTileDeqBytesDefault;

    float* res = nullptr;       // [kMaxChunk, H]
    float* x_norm = nullptr;    // [kMaxChunk, H]
    float* q_buf = nullptr;     // [kMaxChunk, q_dim]
    float* k_buf = nullptr;     // [kMaxChunk, 1024]
    float* v_buf = nullptr;     // [kMaxChunk, 1024]
    float* attn_gate = nullptr; // [kMaxChunk, q_dim]
    float* attn_out = nullptr;  // [kMaxChunk, q_dim]
    float* branch = nullptr;    // [kMaxChunk, H]
    float* ffn_g = nullptr;     // [kMaxChunk, I]
    float* ffn_u = nullptr;     // [kMaxChunk, I]
    float* ffn_act = nullptr;   // [kMaxChunk, I]
    Q81BlockRaw* ffn_q8_1 = nullptr;
    float* logits = nullptr;    // [max_logit_rows, V]
    int32_t* argmax_ids = nullptr;
    DraftCand* topk_part = nullptr;
    uint8_t* topk_part_cnt = nullptr;
    int* d_pos = nullptr;

    Q81BlockRaw* q8_1 = nullptr;
    Q81Tile16* q8_1_tiles = nullptr;
    Q81Tile16Split* q8_1_split = nullptr;
    uint16_t* x_f16 = nullptr;
    bool q8_1_tiles_valid = false;
    int q8_1_tiles_t = 0;
    int q8_1_tiles_k = 0;
    struct Q81ValidFlag {
        bool v = false;
        bool* tiles_valid_ptr = nullptr;
        Q81ValidFlag& operator=(bool nv) noexcept {
            v = nv;
            if (tiles_valid_ptr) *tiles_valid_ptr = false;
            return *this;
        }
        operator bool() const noexcept { return v; }
    } q8_1_valid{false, &q8_1_tiles_valid};
    ActBufFormat x_f16_fmt = ActBufFormat::Invalid;
    bool w2_q8k_valid = false;
    const float* w2_q8k_src = nullptr;
    int w2_q8k_t = 0;
    int w2_q8k_k = 0;

    // Hybrid CPU+GPU FFN staging
    bool has_hybrid_ffn = false;
    float* d_y_cpu[2] = {nullptr, nullptr};
    HostUsmBuf<float> h_ffn_x[2];
    HostUsmBuf<float> h_ffn_y[2];
    std::vector<float> cpu_ffn_act_mid;
    CpuFfnActBuf cpu_ffn_x_act;

    // DFlash-2 scratch & KV ring
    float* taps = nullptr;
    float* df_ctx = nullptr;
    float* df_delta = nullptr;
    float* df_prep = nullptr;
    float* df_x = nullptr;
    float* df_mask_emb = nullptr;
    float* df_norm = nullptr;
    float* df_gate = nullptr;
    DraftCand* df_cands = nullptr;
    uint8_t* df_cand_cnt = nullptr;
    float* df_cand_q = nullptr;
    int32_t* df_ids = nullptr;
    int32_t* df_anchor = nullptr;
    int* df_d_kv_len = nullptr;
    std::vector<void*> df_cache_k;
    std::vector<void*> df_cache_v;

    // Solo KV caches
    std::vector<void*> cache_k;
    std::vector<void*> cache_v;
    std::vector<sycl_rt::SyclVmmBuffer> vmm_k;
    std::vector<sycl_rt::SyclVmmBuffer> vmm_v;

    // Paged batching KV pools
    std::vector<void*> batch_swa_k;
    std::vector<void*> batch_swa_v;
    std::vector<void*> paged_global_k;
    std::vector<void*> paged_global_v;
    int32_t* d_page_tables = nullptr;
    int32_t* d_slot_ids = nullptr;
    int32_t* d_slot_pos = nullptr;
    int32_t* d_prefill_slot_ids = nullptr;
    int32_t* d_prefill_slot_pos = nullptr;
    int32_t* d_batch_argmax = nullptr;

    // Split-KV scratch
    float* kv_part_o = nullptr;
    float* kv_part_m = nullptr;
    float* kv_part_l = nullptr;

    size_t alloc_bytes = 0;

    template <typename T>
    T* alloc(size_t count, size_t align = 256) {
        if (count == 0) return nullptr;
        const size_t bytes = count * sizeof(T);
        void* p = sycl::aligned_alloc_device(align, bytes, *q);
        if (!p) {
            throw std::runtime_error("SYCL aligned_alloc_device failed (" + std::to_string(bytes) + " B)");
        }
        ptrs_.push_back(p);
        alloc_bytes += bytes;
        return static_cast<T*>(p);
    }

    ~SyclDeviceWorkspace() { free_all(); }

    void free_all() {
        if (q) {
            try { q->wait(); } catch (...) {}
            if (copy_q) { try { copy_q->wait(); } catch (...) {} }
            h_ffn_x[0].reset();
            h_ffn_x[1].reset();
            h_ffn_y[0].reset();
            h_ffn_y[1].reset();
            for (auto& b : vmm_k) b.release();
            for (auto& b : vmm_v) b.release();
            vmm_k.clear();
            vmm_v.clear();
            for (void* p : ptrs_) {
                if (p) sycl::free(p, *q);
            }
        }
        ptrs_.clear();
        alloc_bytes = 0;
    }

private:
    std::vector<void*> ptrs_;
};

int32_t sample_from_logits(const float* logits, int vocab, const SampleOptions& opts, std::mt19937_64& rng) {
    if (opts.temperature <= 0.0f) {
        int best = 0;
        float best_v = logits[0];
        for (int i = 1; i < vocab; ++i) {
            if (logits[i] > best_v) { best_v = logits[i]; best = i; }
        }
        return best;
    }
    const float inv_t = 1.0f / opts.temperature;
    auto cands = sycl_sampling::select_logits(logits, vocab, opts.top_k, inv_t);
    double sum = 0.0;
    for (auto& c : cands) {
        c.p = std::exp(c.p);
        sum += c.p;
    }
    const double inv_sum = 1.0 / sum;
    for (auto& c : cands) c.p = static_cast<float>(c.p * inv_sum);

    if (opts.min_p > 0.0f && !cands.empty()) {
        const float thresh = opts.min_p * cands[0].p;
        size_t keep = 1;
        while (keep < cands.size() && cands[keep].p >= thresh) ++keep;
        cands.resize(keep);
    }
    if (opts.top_p < 1.0f && !cands.empty()) {
        double cum = 0.0;
        size_t keep = 0;
        for (; keep < cands.size(); ++keep) {
            cum += cands[keep].p;
            if (cum >= opts.top_p) { ++keep; break; }
        }
        cands.resize(std::max<size_t>(1, keep));
    }

    double final_sum = 0.0;
    for (const auto& c : cands) final_sum += c.p;
    std::uniform_real_distribution<double> dist(0.0, final_sum);
    const double r = dist(rng);
    double acc = 0.0;
    for (const auto& c : cands) {
        acc += c.p;
        if (acc >= r) return c.id;
    }
    return cands.back().id;
}

// Compute filtered target probability vector on host (for lossless sampled speculative verification).
void compute_filtered_probs(const float* logits, int vocab, const SampleOptions& opts, std::vector<float>& probs) {
    probs.assign(static_cast<size_t>(vocab), 0.0f);
    const float inv_t = 1.0f / std::max(1e-5f, opts.temperature);
    auto cands = sycl_sampling::select_logits(logits, vocab, opts.top_k, inv_t);
    double sum = 0.0;
    for (auto& c : cands) { c.p = std::exp(c.p); sum += c.p; }
    const double inv_sum = 1.0 / std::max(sum, 1e-30);
    for (auto& c : cands) c.p = static_cast<float>(c.p * inv_sum);
    if (opts.min_p > 0.0f && !cands.empty()) {
        const float thresh = opts.min_p * cands[0].p;
        size_t keep = 1;
        while (keep < cands.size() && cands[keep].p >= thresh) ++keep;
        cands.resize(keep);
    }
    if (opts.top_p < 1.0f && !cands.empty()) {
        double cum = 0.0;
        size_t keep = 0;
        for (; keep < cands.size(); ++keep) {
            cum += cands[keep].p;
            if (cum >= opts.top_p) { ++keep; break; }
        }
        cands.resize(std::max<size_t>(1, keep));
    }
    double final_sum = 0.0;
    for (const auto& c : cands) final_sum += c.p;
    const double inv_f = 1.0 / std::max(final_sum, 1e-30);
    for (const auto& c : cands) probs[static_cast<size_t>(c.id)] = static_cast<float>(c.p * inv_f);
}

void prescan_gguf_for_planner(const std::string& target_gguf, const std::string& draft_gguf,
                              GlimmerPlacementRequest& req, bool& out_selector_bf16_ok) {
    out_selector_bf16_ok = false;
    auto gm = GgufReader::open(target_gguf);
    const int n_layers = gm.get_i32("muse-glimmer.block_count", kGlimmerLayers);
    const int lim = std::min(n_layers, kGlimmerLayers);
    uint64_t total_active = 0;

    auto tbytes = [&](const GgufReader& r, const std::string& name) -> uint64_t {
        const auto* ti = r.find_tensor(name);
        if (!ti) return 0ull;
        return tensor_payload_bytes(ti->qtype, ti->dims);
    };

    for (int l = 0; l < lim; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        const uint64_t ffn =
            tbytes(gm, p + "ffn_gate.weight") +
            tbytes(gm, p + "ffn_up.weight") +
            tbytes(gm, p + "ffn_down.weight");
        const uint64_t non_ffn =
            tbytes(gm, p + "attn_q.weight") +
            tbytes(gm, p + "attn_k.weight") +
            tbytes(gm, p + "attn_v.weight") +
            tbytes(gm, p + "attn_gate.weight") +
            tbytes(gm, p + "attn_output.weight") +
            6ull * 6656ull * sizeof(float);
        req.layer_ffn_bytes[static_cast<size_t>(l)] = ffn;
        req.layer_non_ffn_bytes[static_cast<size_t>(l)] = non_ffn;
        total_active += ffn + non_ffn;
    }
    const std::string out_name = gm.find_tensor("output.weight") ? "output.weight" : "token_embd.weight";
    const auto* out_ti = gm.find_tensor(out_name);
    req.output_weight_qtype = out_ti ? out_ti->qtype : -1;
    req.head_and_norms_bytes = tbytes(gm, out_name) + 6656ull * sizeof(float);
    req.total_active_bytes = total_active + req.head_and_norms_bytes;

    if (!draft_gguf.empty()) {
        auto dm = GgufReader::open(draft_gguf);
        const auto* tp = dm.find_tensor("selector_predecessor.weight");
        const auto* ts = dm.find_tensor("selector_successor.weight");
        out_selector_bf16_ok = (tp != nullptr && ts != nullptr);
        uint64_t sel_raw_b = 0;
        uint64_t sel_bf16_b = 0;
        for (const auto* t : {tp, ts}) {
            if (!t) continue;
            sel_raw_b += tensor_payload_bytes(t->qtype, t->dims);
            if (t->dims.size() >= 2) sel_bf16_b += t->dims[0] * t->dims[1] * sizeof(uint16_t);
            else sel_bf16_b += tensor_payload_bytes(t->qtype, t->dims);
        }
        const uint64_t dm_tot = static_cast<uint64_t>(dm.total_tensor_bytes());
        req.selector_bytes = sel_bf16_b;
        req.draft_bytes = (dm_tot > sel_raw_b) ? (dm_tot - sel_raw_b) : 0ull;
    } else {
        req.selector_bytes = 0ull;
        req.draft_bytes = 0ull;
    }
}

struct BatchSlotRuntime {
    bool active = false;
    int pos = 0;
    int generated = 0;
    int max_tokens = 1;
    int32_t last_token = 0;
    SampleOptions opts{};
    std::mt19937_64 rng{42ULL};
    double decode_start_s = 0.0;
    std::vector<int32_t> pen_hist;
    std::vector<int32_t> all_tokens;
    int64_t swa_oldest = 0;
};

} // namespace

struct GlimmerEngine::Impl {
    static constexpr int kMaxDraft = 16;
    static constexpr int kMaxSoloVerify = 64;

    GlimmerEngineOptions options;
    GlimmerModelData model;
    EngineRuntimeInfo rt_info;

    int max_ctx = 4096;
    int parallel_slots = 1;
    KvMode global_kv_mode = KvMode::Fp16;
    KvMode swa_kv_mode = KvMode::Fp16;
    KvCacheFmt global_kv_fmt = KvCacheFmt::Fp16;
    KvCacheFmt swa_kv_fmt = KvCacheFmt::Fp16;
    bool elastic = false;
    bool use_w2_kv5_global = false;
    bool use_w3_kv4_global = false;
    bool recording_graph = false;
#if GLIMMER_SYCL_HAS_GRAPH
    bool graph_disabled = false;
    std::unique_ptr<sycl::ext::oneapi::experimental::command_graph<
        sycl::ext::oneapi::experimental::graph_state::executable>> df_graph_exec;
    std::unique_ptr<sycl::ext::oneapi::experimental::command_graph<
        sycl::ext::oneapi::experimental::graph_state::executable>> t1_graph_exec;
    int t1_graph_mode = -1;
#endif
    int kv_init_tokens = 4096;
    int kv_mapped_tokens = 0;
    std::string mmproj_path;
    bool mmproj_keep_ram = true;
    std::unique_ptr<GlimmerVision> vision;
    NcImageCache image_cache;

    int kMaxChunk = 512;
    int kv_splits_t1 = 16;
    int kv_splits_t16 = 8;
    bool use_suffix = true;
    int draft_offer_k = 15;
    bool prof_ops = false;
    bool prof_rounds = false;

    SuffixDrafter suffix;
    HostDFlashSelector host_selector;
    std::unique_ptr<HostFfnPool> host_ffn_pool;
    bool has_cpu_ffn = false;
    uint64_t host_job_req_id = 1;

    // Paged multi-request continuous batching
    bool paged_batch_active = false;
    int n_global_layers = 0;
    std::vector<int> global_layer_idx;
    int batch_prefill_chunk = 256;
    int batch_swa_cap = 2304;
    int max_pages_per_slot = 0;
    int64_t total_phys_pages = 0;
    SharedKvPageCore kv_pool;
    uint64_t batch_fence = 1;
    std::vector<BatchSlotRuntime> batch_slots_state;
    std::vector<int32_t> h_slot_ids;
    std::vector<int32_t> h_slot_pos;
    std::vector<int32_t> h_batch_tokens;
    std::vector<int32_t> h_prefill_slot_ids;
    std::vector<int32_t> h_prefill_slot_pos;
    bool pipe_pp = false;
    std::vector<float> h_stage_res_pipe[2];
    std::vector<float> h_stage_taps_pipe[2];
    std::vector<int32_t> h_pipe_slot_ids[2];
    std::vector<int32_t> h_pipe_slot_pos[2];

    // Host selector staging
    HostUsmBuf<DraftCand> h_df_cands;
    HostUsmBuf<uint8_t> h_df_cand_cnt;
    HostUsmBuf<float> h_df_gate;
    HostUsmBuf<int32_t> h_df_ids_sel;
    HostUsmBuf<float> h_df_cand_q_sel;

    // Profiling state
    struct OpStat { double ms = 0.0; uint64_t calls = 0; double bytes = 0.0; };
    OpStat op_stats[8];
    OpStat qtype_stats[64];
    int prof_op_cat = -1;
    int prof_op_t_filter = 16;
    bool prof_ops_active = false;

    // Ring capacities
    int target_sw_win = 0;
    int target_swa_alloc_cap = 0;
    int target_swa_ring_cap = 0;
    int draft_sw_win = 0;
    int draft_kv_alloc_cap = 0;
    int draft_kv_ring_cap = 0;
    int max_k = 0;
    int max_logit_rows = kMaxDraft;

    // Exact 2-stage Xe2 ESIMD bitplane LM head & load-time SOA-16 prepack registry
    sycl_kernels::SyclBitplaneHead bp_head;
    bool use_bitplane_head = false;
    void* d_cloned_draft_lm = nullptr;
    int cloned_draft_lm_dev = -1;
    std::unordered_set<const void*> repacked_ptrs_;

    SyclDeviceWorkspace ws[2];
    HostUsmBuf<float> h_emb;
    HostUsmBuf<int32_t> h_out_ids;
    HostUsmBuf<int32_t> h_df_anchor;
    std::vector<float> h_logits;
    std::vector<float> h_stage_res;

    // Penalty sparse buffers on tail device
    int32_t* d_pen_rows = nullptr;
    int32_t* d_pen_ids = nullptr;
    int32_t* d_pen_cnts = nullptr;
    size_t pen_cap = 0;
    std::vector<int32_t> h_pen_rows;
    std::vector<int32_t> h_pen_ids;
    std::vector<int32_t> h_pen_cnts;

    // Prefix cache state
    std::vector<int32_t> cached_prompt;
    bool kv_corrupted = false;
    int64_t target_swa_oldest = 0;
    int64_t draft_kv_oldest = 0;
    int64_t draft_kv_valid_from = 0;

    struct CacheInvalidateGuard {
        Impl* impl = nullptr;
        bool active = false;
        explicit CacheInvalidateGuard(Impl* p) : impl(p), active(p != nullptr) {}
        ~CacheInvalidateGuard() { if (active && impl) impl->invalidate_cache(); }
        void disarm() { active = false; }
    };

    void invalidate_cache() {
        cached_prompt.clear();
        target_swa_oldest = 0;
        draft_kv_oldest = 0;
        draft_kv_valid_from = 0;
        kv_corrupted = true;
    }

    void note_target_kv_write(int pos0, int T) {
        if (target_swa_ring_cap > 0 && T > 0) {
            const int64_t evicted = static_cast<int64_t>(pos0) + T - target_swa_ring_cap;
            if (evicted > target_swa_oldest) target_swa_oldest = evicted;
        }
    }

    void note_draft_kv_write(int pos0, int T) {
        if (draft_kv_ring_cap > 0 && T > 0) {
            const int64_t evicted = static_cast<int64_t>(pos0) + T - draft_kv_ring_cap;
            if (evicted > draft_kv_oldest) draft_kv_oldest = evicted;
        }
    }

    static void compute_compact_ring_caps(int max_ctx_v, int sw_win, int max_write_t,
                                          int& out_alloc_cap, int& out_ring_cap) noexcept {
        if (sw_win <= 0 || sw_win >= max_ctx_v) {
            out_alloc_cap = max_ctx_v;
            out_ring_cap = 0;
            return;
        }
        const int64_t need = static_cast<int64_t>(sw_win) + static_cast<int64_t>(max_write_t);
        if (need >= max_ctx_v) {
            out_alloc_cap = max_ctx_v;
            out_ring_cap = 0;
        } else {
            out_alloc_cap = static_cast<int>(need);
            out_ring_cap = static_cast<int>(need);
        }
    }

    bool will_use_q8_1_proj(const GpuMatrix& mat, int T) const noexcept {
        return !is_float_qtype(mat.qtype) && ((mat.n_in & 31) == 0) && (T <= 64);
    }

    ~Impl() {
        const int td = std::max(0, model.num_gpus - 1);
        if (ws[td].q) {
            try { ws[td].q->wait(); } catch (...) {}
            if (d_pen_rows) sycl::free(d_pen_rows, *ws[td].q);
            if (d_pen_ids)  sycl::free(d_pen_ids,  *ws[td].q);
            if (d_pen_cnts) sycl::free(d_pen_cnts, *ws[td].q);
        }
        if (d_cloned_draft_lm && cloned_draft_lm_dev >= 0 && ws[cloned_draft_lm_dev].q) {
            try { ws[cloned_draft_lm_dev].q->wait(); } catch (...) {}
            sycl::free(d_cloned_draft_lm, *ws[cloned_draft_lm_dev].q);
            d_cloned_draft_lm = nullptr;
        }
        bp_head.reset();
    }

    explicit Impl(const GlimmerEngineOptions& opts)
        : options(opts),
          max_ctx(std::max(64, opts.max_context)),
          parallel_slots(std::clamp(opts.parallel_slots, 1, 64)),
          elastic(opts.elastic),
          kv_init_tokens(std::max(256, std::min(max_ctx, opts.kv_init_tokens))),
          mmproj_path(opts.mmproj_path),
          mmproj_keep_ram(opts.mmproj_keep_ram),
          draft_offer_k((opts.draft_offer_k == 4 || opts.draft_offer_k == 8 || opts.draft_offer_k == 15)
                            ? opts.draft_offer_k
                            : 15),
          prof_ops(opts.profile_ops ||
                   (std::getenv("GLIMMER_PROFILE_OPS") != nullptr &&
                    std::atoi(std::getenv("GLIMMER_PROFILE_OPS")) != 0)),
          prof_rounds(opts.profile_rounds || (std::getenv("GLIMMER_PROFILE") != nullptr)) {

        sycl_rt::ensure_sycl_env_init();

        if (opts.gpus != 1 && opts.gpus != 2) {
            throw std::runtime_error("strata-glimmer SYCL supports --gpus 1 or 2");
        }
        const int dev_count = sycl_rt::device_count();
        if (dev_count < opts.gpus) {
            throw std::runtime_error("Requested --gpus " + std::to_string(opts.gpus) +
                                     " but only " + std::to_string(dev_count) + " Intel SYCL GPU(s) available");
        }

        // Optional AOT spill audit via STRATA_GLIMMER_SYCL_SPILLS=1
        if (const char* sp = std::getenv("STRATA_GLIMMER_SYCL_SPILLS"); sp && sp[0] == '1') {
            sycl_rt::audit_all_bundle_spills(0, true);
        }

        // 1. Probe Intel SYCL devices & Host RAM for out-of-the-box whole-PC placement planning.
        GlimmerPlacementRequest preq{};
        preq.n_gpus = opts.gpus;
        preq.requested_ctx = max_ctx;
        preq.requested_parallel = parallel_slots;
        preq.kv_override = kv_mode_to_planner_fmt(opts.kv_mode);
        preq.draft_policy = opts.draft_gguf.empty() ? GlimmerDraftPolicy::Off : GlimmerDraftPolicy::On;
        preq.has_vision = !mmproj_path.empty();
        preq.vision_policy = (opts.vision_mode == VisionDeviceMode::Cpu) ? GlimmerVisionPolicy::Cpu
                           : (opts.vision_mode == VisionDeviceMode::Gpu) ? GlimmerVisionPolicy::Gpu
                                                                         : GlimmerVisionPolicy::Auto;
#ifdef _WIN32
        preq.is_windows = true;
#else
        preq.is_windows = false;
#endif
        const HostRamBudget host_ram = probe_host_ram_budget();
        preq.host_ram_available_bytes = host_ram.usable_budget_bytes;

        for (int d = 0; d < opts.gpus; ++d) {
            const auto& di = sycl_rt::device_info(d);
            size_t free_b = 0, total_b = 0;
            sycl_rt::query_vram(d, free_b, total_b);
            if (d == 0) {
                // Report Ampere-equivalent compute tier to shared planner (no CUDA-only FP8/NVFP4).
                preq.sm_major = 8;
                preq.sm_minor = 6;
                preq.sm_count = static_cast<int>(di.max_compute_units);
                preq.is_uma = di.is_uma;
            }
            const uint64_t res_b = glimmer_vram_safety_reserve(static_cast<uint64_t>(total_b), di.is_uma);
            const uint64_t eff_total = std::min<uint64_t>(
                static_cast<uint64_t>(total_b),
                static_cast<uint64_t>(free_b) + res_b);
            preq.vram_bytes[d] = (eff_total > 0) ? eff_total : static_cast<uint64_t>(total_b);
        }

        bool selector_bf16_ok = false;
        prescan_gguf_for_planner(opts.target_gguf, opts.draft_gguf, preq, selector_bf16_ok);
        const GlimmerPlacementPlan plan = plan_glimmer_placement(preq);

        // 2. Resolve runtime KV formats, chunk size, suffix, host selector, CPU FFN splits.
        if (opts.kv_mode != KvMode::Auto) {
            global_kv_mode = opts.kv_mode;
        } else {
            global_kv_mode = planner_fmt_to_kv_mode(plan.global_kv_format);
            // On 12 GB B580 (bmg-g21) with auto KV, prefer Q5_0 over NvFp4 if planner picked NvFp4.
            if (global_kv_mode == KvMode::NvFp4) global_kv_mode = KvMode::Q5_0;
        }
        global_kv_fmt = kv_mode_to_kernel_fmt(global_kv_mode);

        if (opts.swa_kv_mode != KvMode::Auto) {
            swa_kv_mode = opts.swa_kv_mode;
        } else {
            swa_kv_mode = planner_fmt_to_kv_mode(plan.swa_kv_format);
        }
        swa_kv_fmt = kv_mode_to_kernel_fmt(swa_kv_mode);

        if (opts.prefill_chunk > 0) {
            kMaxChunk = std::clamp(opts.prefill_chunk, 64, 2048);
        } else {
            const auto& di0 = sycl_rt::device_info(0);
            int plan_cpu_ffn_total = 0;
            for (int l = 0; l < kGlimmerLayers; ++l) plan_cpu_ffn_total += plan.cpu_ffn_groups[static_cast<size_t>(l)];
            if (di0.arch == sycl_rt::IntelArch::BmgG31 && parallel_slots == 1 &&
                plan_cpu_ffn_total == 0 && preq.vram_bytes[0] >= (24ull << 30)) {
                // 32 GB Arc Pro B70 solo: 1024-token prefill chunk halves W_bf16 dequant while staying L2-friendly!
                kMaxChunk = 1024;
            } else {
                const int default_chunk = (di0.arch == sycl_rt::IntelArch::BmgG31 && parallel_slots == 1) ? 512 : 256;
                kMaxChunk = std::clamp(std::min(plan.prefill_chunk, default_chunk), 64, 1024);
            }
        }
        kMaxChunk = std::min(kMaxChunk, std::max(64, max_ctx));
        if (kMaxChunk < parallel_slots) kMaxChunk = std::max(64, batch_bucket(parallel_slots));

        if (opts.suffix_mode == 0) {
            use_suffix = false;
        } else if (opts.suffix_mode == 1) {
            use_suffix = true;
        } else {
            const char* es = std::getenv("GLIMMER_SUFFIX");
            use_suffix = (es == nullptr || std::atoi(es) != 0);
        }

        GlimmerLoadOptions load_opts{};
        if (opts.host_selector == 1) {
            load_opts.host_selector = selector_bf16_ok;
        } else if (opts.host_selector == 0) {
            load_opts.host_selector = false;
        } else {
            load_opts.host_selector = plan.selector_on_host && selector_bf16_ok;
        }
        if (opts.cpu_ffn_groups >= 0) {
            const int g = std::clamp(opts.cpu_ffn_groups, 0, kGlimmerFfnGroups);
            for (int l = 0; l < kGlimmerLayers; ++l) load_opts.cpu_ffn_groups[l] = g;
        } else {
            for (int l = 0; l < kGlimmerLayers; ++l) {
                load_opts.cpu_ffn_groups[l] = std::clamp(plan.cpu_ffn_groups[static_cast<size_t>(l)], 0, kGlimmerFfnGroups);
            }
        }
        const int split_override = (opts.split_layer > 0) ? opts.split_layer : ((opts.gpus == 2) ? plan.split_layer : 0);

        // 3. Load optional CPU Vision encoder & caches.
        if (opts.image_cache_mib > 0) {
            image_cache.budget = static_cast<size_t>(opts.image_cache_mib) * 1024ULL * 1024ULL;
        }
        if (!mmproj_path.empty()) {
            vision = std::make_unique<GlimmerVision>();
            std::string verr;
            if (!vision->load(mmproj_path, verr)) {
                throw std::runtime_error("Failed to load --mmproj: " + verr);
            }
            std::fprintf(stderr, "[glimmer-sycl] vision mmproj loaded on CPU/RAM: %s (image_size=%d, proj_dim=%d)\n",
                         mmproj_path.c_str(), vision->image_size(), vision->proj_dim());
            if (!opts.image_cache_dir.empty() && opts.image_cache_disk_mib > 0) {
                const uint64_t ident = NcImageDiskCache::identity(
                    mmproj_path, vision->image_size(), 16, 2, vision->proj_dim());
                const std::string log_line = nc_image_disk().open(
                    opts.image_cache_dir, ident,
                    static_cast<size_t>(opts.image_cache_disk_mib) * 1024ULL * 1024ULL,
                    opts.image_cache_disk_days, vision->proj_dim());
                std::fprintf(stderr, "[glimmer-sycl] %s\n", log_line.c_str());
            }
        }

        // 4. Load target (+ optional DFlash-2 draft) weights via shared GlimmerModelData (uses sycl/cuda_runtime.h shim!).
        model.load(opts.target_gguf, opts.draft_gguf, opts.gpus, split_override, load_opts);

        const auto& cfg = model.cfg;
        if (cfg.n_layers <= 0 || cfg.n_embd <= 0 || (cfg.n_embd % 32) != 0 || cfg.head_dim != 128) {
            throw std::runtime_error("strata-glimmer SYCL invalid model config");
        }

        // 5. Inspect CPU FFN splits & spin up HostFfnPool if needed (e.g. 12 GB B580 spill).
        int cpu_ffn_layers_split = 0;
        int total_cpu_ffn_groups = 0;
        size_t host_ffn_bytes = 0;
        int max_cpu_ff_dev[2] = {0, 0};
        for (int l = 0; l < cfg.n_layers; ++l) {
            const auto& hf = model.layers[l].host_ffn;
            if (hf.active()) {
                ++cpu_ffn_layers_split;
                total_cpu_ffn_groups += hf.n_cpu_groups;
                host_ffn_bytes += hf.gate.size() + hf.up.size() + hf.down.size();
                const int d = model.layers[l].device;
                max_cpu_ff_dev[d] = std::max(max_cpu_ff_dev[d], hf.cpu_ff);
            }
        }
        has_cpu_ffn = (total_cpu_ffn_groups > 0);
        if (has_cpu_ffn) {
            const int n_workers = recommended_host_worker_count();
            host_ffn_pool = std::make_unique<HostFfnPool>(n_workers, /*pin_threads=*/true);
            std::fprintf(stderr, "[glimmer-sycl] hybrid CPU+GPU FFN active: %d layers (%d groups, %.1f MiB RAM, %d workers)\n",
                         cpu_ffn_layers_split, total_cpu_ffn_groups,
                         static_cast<double>(host_ffn_bytes) / 1048576.0, n_workers);
        }

        // 6. Compact modulo ring capacities.
        const int max_write_t = std::max(kMaxChunk, kMaxDraft);
        target_sw_win = (cfg.sliding_window > 0) ? std::min(max_ctx, cfg.sliding_window) : 0;
        compute_compact_ring_caps(max_ctx, target_sw_win, max_write_t, target_swa_alloc_cap, target_swa_ring_cap);
        if (model.df_cfg.enabled) {
            draft_sw_win = (model.df_cfg.sliding_window > 0) ? std::min(max_ctx, model.df_cfg.sliding_window) : 0;
            compute_compact_ring_caps(max_ctx, draft_sw_win, 2 * kMaxDraft, draft_kv_alloc_cap, draft_kv_ring_cap);
        }

        global_layer_idx.assign(static_cast<size_t>(cfg.n_layers), -1);
        n_global_layers = 0;
        for (int l = 0; l < cfg.n_layers; ++l) {
            if (cfg.sw_pattern[l] == 0) global_layer_idx[static_cast<size_t>(l)] = n_global_layers++;
        }

        paged_batch_active = (parallel_slots > 1);
        batch_slots_state.resize(static_cast<size_t>(parallel_slots));
        if (paged_batch_active) {
            batch_prefill_chunk = std::min(kMaxChunk, (parallel_slots >= 16) ? 64 : 256);
            batch_swa_cap = (target_sw_win > 0 && target_sw_win + batch_prefill_chunk < max_ctx)
                                ? (target_sw_win + batch_prefill_chunk)
                                : max_ctx;
            max_pages_per_slot = (max_ctx + 63) / 64;
        }

        const int H = cfg.n_embd;
        const int I = cfg.n_ff;
        const int q_dim_i = cfg.n_head * cfg.head_dim;
        max_k = std::max({I, q_dim_i, H * 5});
        if (model.df_cfg.enabled) {
            const auto& dc = model.df_cfg;
            max_k = std::max({max_k, dc.n_ff, dc.n_head * dc.head_dim, dc.selector_rank});
        }
        max_k = (max_k + 31) & ~31;

        const int tail_dev = model.num_gpus - 1;
        const int solo_logit_cap = (plan.usable_vram_bytes[tail_dev] >= 10ull * kGiB) ? kMaxSoloVerify : kMaxDraft;
        max_logit_rows = std::max(solo_logit_cap, paged_batch_active ? batch_bucket(parallel_slots) : 0);

        // 7. Allocate per-device SYCL USM workspaces & KV caches.
        for (int d = 0; d < model.num_gpus; ++d) {
            auto& w = ws[d];
            w.dev = d;
            sycl_rt::set_current_device(d);
            w.q = &sycl_rt::queue_of(d);
            w.copy_q = &sycl_rt::copy_queue_of(d);
            w.iq_tbl = sycl_rt::iq_tables_of(d);

            const auto& di = sycl_rt::device_info(d);
            // Allocate 32 MiB on 32 GB B70 (saturates all 32 Xe-Cores on wide K=20480 ffn_down!), 24 MiB on B580.
            w.tile_deq_bytes = (di.arch == sycl_rt::IntelArch::BmgG31)
                ? (32ull * 1024ull * 1024ull)
                : (di.is_xe2_plus ? (24ull * 1024ull * 1024ull) : (32ull * 1024ull * 1024ull));
            w.tile_deq_buf = w.alloc<uint16_t>(w.tile_deq_bytes / sizeof(uint16_t));
            w.d_pos  = w.alloc<int>(1);
            w.res    = w.alloc<float>(static_cast<size_t>(kMaxChunk) * static_cast<size_t>(H));
            w.x_norm = w.alloc<float>(static_cast<size_t>(kMaxChunk) * static_cast<size_t>(H));

            const size_t q_dim = static_cast<size_t>(q_dim_i);
            const size_t arena_a_floats = static_cast<size_t>(kMaxChunk) *
                                          std::max<size_t>(static_cast<size_t>(I), 3u * q_dim + 2048u);
            const size_t arena_b_floats = static_cast<size_t>(kMaxChunk) *
                                          std::max<size_t>(static_cast<size_t>(I), static_cast<size_t>(H));
            float* arena_a = w.alloc<float>(arena_a_floats);
            float* arena_b = w.alloc<float>(arena_b_floats);
            w.q_buf     = arena_a;
            w.k_buf     = w.q_buf + static_cast<size_t>(kMaxChunk) * q_dim;
            w.v_buf     = w.k_buf + static_cast<size_t>(kMaxChunk) * 1024u;
            w.attn_gate = w.v_buf + static_cast<size_t>(kMaxChunk) * 1024u;
            w.attn_out  = w.attn_gate + static_cast<size_t>(kMaxChunk) * q_dim;
            w.ffn_g     = arena_a;
            w.ffn_act   = arena_a;
            w.branch    = arena_b;
            w.ffn_u     = arena_b;

            const size_t q8_blocks = static_cast<size_t>(kMaxChunk) * ((static_cast<size_t>(max_k) + 31u) / 32u);
            const size_t act_bytes = std::max(q8_blocks * sizeof(Q81BlockRaw),
                                              static_cast<size_t>(kMaxChunk) * static_cast<size_t>(max_k) * sizeof(uint16_t));
            uint8_t* shared_act = w.alloc<uint8_t>(act_bytes);
            w.q8_1  = reinterpret_cast<Q81BlockRaw*>(shared_act);
            w.x_f16 = reinterpret_cast<uint16_t*>(shared_act);
            w.q8_1_tiles = w.alloc<Q81Tile16>(4u * ((static_cast<size_t>(max_k) + 31u) / 32u));
            w.q8_1_split = w.alloc<Q81Tile16Split>(4u * ((static_cast<size_t>(max_k) + 31u) / 32u));
            w.ffn_q8_1 = w.alloc<Q81BlockRaw>(4u * ((static_cast<size_t>(I) + 31u) / 32u));

            if (max_cpu_ff_dev[d] > 0) {
                w.has_hybrid_ffn = true;
                for (int s = 0; s < 2; ++s) {
                    w.d_y_cpu[s] = w.alloc<float>(static_cast<size_t>(kMaxChunk) * static_cast<size_t>(H));
                    w.h_ffn_x[s].alloc(*w.q, static_cast<size_t>(kMaxChunk) * static_cast<size_t>(H));
                    w.h_ffn_y[s].alloc(*w.q, static_cast<size_t>(kMaxChunk) * static_cast<size_t>(H));
                }
                w.cpu_ffn_act_mid.resize(static_cast<size_t>(kMaxChunk) * static_cast<size_t>(max_cpu_ff_dev[d]));
            }

            // Split-KV scratch (sized for kMaxSoloVerify=64 x kMaxKvSplits=16 -> 16 MiB, unlocks Wide-32 & Wide-64 split-KV!)
            {
                const size_t n_ml = static_cast<size_t>(kMaxSoloVerify) * static_cast<size_t>(cfg.n_head) *
                                    static_cast<size_t>(SyclDeviceWorkspace::kMaxKvSplits);
                w.kv_part_o = w.alloc<float>(n_ml * static_cast<size_t>(cfg.head_dim));
                w.kv_part_m = w.alloc<float>(n_ml);
                w.kv_part_l = w.alloc<float>(n_ml);
            }

            const bool is_tail = (d == tail_dev);
            const bool is_draft = (model.df_cfg.enabled && d == model.draft_device);
            const int max_arg_rows = std::max(kMaxSoloVerify, max_logit_rows);
            if (is_tail || is_draft) {
                w.logits = w.alloc<float>(static_cast<size_t>(max_logit_rows) * static_cast<size_t>(cfg.vocab_size));
                const size_t topk_elems = std::max<size_t>(15u * 16u * 16u, static_cast<size_t>(max_arg_rows) * 32u);
                w.topk_part = w.alloc<DraftCand>(topk_elems);
            }
            if (is_tail) {
                w.argmax_ids = w.alloc<int32_t>(static_cast<size_t>(max_arg_rows));
            }
            if (is_draft) {
                const auto& dc = model.df_cfg;
                w.topk_part_cnt = w.alloc<uint8_t>(15u * 16u);
                w.taps     = w.alloc<float>(static_cast<size_t>(kMaxChunk) * 5u * static_cast<size_t>(H));
                w.df_ctx   = w.branch;
                w.df_delta = w.alloc<float>(static_cast<size_t>(kMaxDraft) * 1664u);
                w.df_prep  = w.alloc<float>(static_cast<size_t>(kMaxDraft) * static_cast<size_t>(H));
                w.df_x     = w.alloc<float>(static_cast<size_t>(kMaxDraft) * static_cast<size_t>(H));
                w.df_mask_emb = w.alloc<float>(static_cast<size_t>(H));
                w.df_norm  = w.alloc<float>(static_cast<size_t>(kMaxDraft) * static_cast<size_t>(H));
                w.df_gate  = w.alloc<float>(15u * static_cast<size_t>(dc.selector_rank));
                w.df_cands = w.alloc<DraftCand>(15u * 16u);
                w.df_cand_cnt = w.alloc<uint8_t>(15u);
                w.df_cand_q = w.alloc<float>(15u * 16u);
                w.df_ids   = w.alloc<int32_t>(static_cast<size_t>(kMaxSoloVerify));
                w.df_anchor = w.alloc<int32_t>(1);
                w.df_d_kv_len = w.alloc<int>(1);
                w.df_cache_k.resize(static_cast<size_t>(dc.n_layers), nullptr);
                w.df_cache_v.resize(static_cast<size_t>(dc.n_layers), nullptr);
                for (int l = 0; l < dc.n_layers; ++l) {
                    const size_t elems = static_cast<size_t>(draft_kv_alloc_cap) *
                                         static_cast<size_t>(dc.n_kv) * static_cast<size_t>(dc.head_dim);
                    w.df_cache_k[static_cast<size_t>(l)] = w.alloc<uint16_t>(elems);
                    w.df_cache_v[static_cast<size_t>(l)] = w.alloc<uint16_t>(elems);
                }
                // Pre-upload mask embedding (unnormalized raw token embedding, matching CUDA!)
                std::vector<float> mask_h(static_cast<size_t>(H));
                const int32_t mid = dc.mask_id;
                model.dequant_embeddings_to_f32(&mid, 1, mask_h.data(), false);
                w.q->memcpy(w.df_mask_emb, mask_h.data(), static_cast<size_t>(H) * sizeof(float)).wait();

                if (model.selector_on_host) {
                    host_selector.bind(model.h_sel_pred, model.h_sel_succ, dc.selector_rank, cfg.vocab_size);
                    h_df_cands.alloc(*w.q, 15u * 16u);
                    h_df_cand_cnt.alloc(*w.q, 15u);
                    h_df_gate.alloc(*w.q, 15u * static_cast<size_t>(dc.selector_rank));
                    h_df_ids_sel.alloc(*w.q, static_cast<size_t>(kMaxDraft));
                    h_df_cand_q_sel.alloc(*w.q, 15u * 16u);
                }
            }

            // KV Cache allocation (Paged Multi-Request vs Solo C1)
            const size_t global_rb = kv_row_bytes_for_mode(global_kv_mode, cfg.n_kv, cfg.head_dim);
            const size_t swa_rb    = kv_row_bytes_for_mode(swa_kv_mode, cfg.n_kv, cfg.head_dim);
            if (paged_batch_active) {
                w.batch_swa_k.assign(static_cast<size_t>(cfg.n_layers), nullptr);
                w.batch_swa_v.assign(static_cast<size_t>(cfg.n_layers), nullptr);
                const size_t swa_layer_bytes = static_cast<size_t>(parallel_slots) *
                                               static_cast<size_t>(batch_swa_cap) * swa_rb;
                for (int l = 0; l < cfg.n_layers; ++l) {
                    if (model.layers[l].device != d) continue;
                    if (cfg.sw_pattern[l] != 0) {
                        w.batch_swa_k[static_cast<size_t>(l)] = w.alloc<uint8_t>(swa_layer_bytes);
                        w.batch_swa_v[static_cast<size_t>(l)] = w.alloc<uint8_t>(swa_layer_bytes);
                    }
                }
                w.d_page_tables = w.alloc<int32_t>(static_cast<size_t>(parallel_slots) * static_cast<size_t>(max_pages_per_slot));
                w.q->memset(w.d_page_tables, 0xFF, static_cast<size_t>(parallel_slots) * static_cast<size_t>(max_pages_per_slot) * sizeof(int32_t)).wait();
                w.d_slot_ids = w.alloc<int32_t>(64);
                w.d_slot_pos = w.alloc<int32_t>(64);
                w.d_prefill_slot_ids = w.alloc<int32_t>(static_cast<size_t>(kMaxChunk));
                w.d_prefill_slot_pos = w.alloc<int32_t>(static_cast<size_t>(kMaxChunk));
                w.d_batch_argmax = w.alloc<int32_t>(64);
            } else {
                w.cache_k.assign(static_cast<size_t>(cfg.n_layers), nullptr);
                w.cache_v.assign(static_cast<size_t>(cfg.n_layers), nullptr);
                w.vmm_k.resize(static_cast<size_t>(cfg.n_layers));
                w.vmm_v.resize(static_cast<size_t>(cfg.n_layers));
                if (d == 0) {
                    use_w2_kv5_global = (!elastic && !paged_batch_active && global_kv_mode == KvMode::Q5_0 &&
                                         cfg.head_dim == 128 && sycl_kernels::w2_kv5_active());
                    use_w3_kv4_global = (!elastic && !paged_batch_active && global_kv_mode == KvMode::Q4_0 &&
                                         cfg.head_dim == 128 && sycl_kernels::w3::kv4_active());
                }
                for (int l = 0; l < cfg.n_layers; ++l) {
                    if (model.layers[l].device != d) continue;
                    const bool is_local = (cfg.sw_pattern[l] != 0);
                    const int cap = is_local ? target_swa_alloc_cap : max_ctx;
                    const size_t rb = is_local ? swa_rb : global_rb;
                    const size_t bytes = (!is_local && use_w2_kv5_global)
                        ? sycl_kernels::w2_kv5_cache_bytes(cfg.n_kv, cfg.head_dim, cap)
                        : (!is_local && use_w3_kv4_global)
                        ? sycl_kernels::w3::kv4_cache_bytes(cfg.n_kv, cfg.head_dim, cap)
                        : (static_cast<size_t>(cap) * rb);
                    if (!is_local && elastic) {
                        const size_t init_b = static_cast<size_t>(kv_init_tokens) * rb;
                        if (w.vmm_k[static_cast<size_t>(l)].init(d, bytes, init_b) &&
                            w.vmm_v[static_cast<size_t>(l)].init(d, bytes, init_b)) {
                            w.cache_k[static_cast<size_t>(l)] = w.vmm_k[static_cast<size_t>(l)].base;
                            w.cache_v[static_cast<size_t>(l)] = w.vmm_v[static_cast<size_t>(l)].base;
                            w.alloc_bytes += w.vmm_k[static_cast<size_t>(l)].mapped_bytes +
                                             w.vmm_v[static_cast<size_t>(l)].mapped_bytes;
                            continue;
                        }
                        w.vmm_k[static_cast<size_t>(l)].release();
                        w.vmm_v[static_cast<size_t>(l)].release();
                        elastic = false;
                    }
                    w.cache_k[static_cast<size_t>(l)] = w.alloc<uint8_t>(bytes);
                    w.cache_v[static_cast<size_t>(l)] = w.alloc<uint8_t>(bytes);
                    if (!is_local && (use_w2_kv5_global || use_w3_kv4_global)) {
                        w.q->memset(w.cache_k[static_cast<size_t>(l)], 0, bytes);
                        w.q->memset(w.cache_v[static_cast<size_t>(l)], 0, bytes);
                    }
                }
                if (use_w2_kv5_global || use_w3_kv4_global) w.q->wait();
            }
        }

        if (paged_batch_active) {
            // Compute shared physical global KV page pool size across all devices holding global layers.
            const size_t global_rb = kv_row_bytes_for_mode(global_kv_mode, cfg.n_kv, cfg.head_dim);
            const int64_t desired_pages = static_cast<int64_t>(parallel_slots) * static_cast<int64_t>(max_pages_per_slot);
            int64_t fit_pages = desired_pages;
            for (int d = 0; d < model.num_gpus; ++d) {
                int dev_global_layers = 0;
                for (int l = 0; l < cfg.n_layers; ++l) {
                    if (model.layers[l].device == d && global_layer_idx[static_cast<size_t>(l)] >= 0) {
                        ++dev_global_layers;
                    }
                }
                if (dev_global_layers == 0) continue;
                size_t free_now = 0, tot_now = 0;
                sycl_rt::query_vram(d, free_now, tot_now);
                const size_t safety = std::min<size_t>(free_now / 8u, 1536ull * 1024ull * 1024ull);
                const size_t avail_for_pages = (free_now > safety) ? (free_now - safety) : 0;
                const size_t bytes_per_page_dev = static_cast<size_t>(dev_global_layers) * 2u * 64u * global_rb;
                const int64_t fit_dev = (bytes_per_page_dev > 0)
                    ? static_cast<int64_t>(avail_for_pages / bytes_per_page_dev)
                    : 0;
                fit_pages = std::min(fit_pages, fit_dev);
            }
            total_phys_pages = std::min(desired_pages, fit_pages);
            if (total_phys_pages < parallel_slots) {
                throw std::runtime_error(
                    "Insufficient free VRAM for paged global KV pool (need at least " +
                    std::to_string(parallel_slots) + " pages, available " +
                    std::to_string(fit_pages) + "; try --kv q4_1 or --kv-swa q8_0 or fewer --parallel slots)");
            }
            kv_pool.init(total_phys_pages, parallel_slots, max_pages_per_slot);
            const size_t g_bytes = static_cast<size_t>(total_phys_pages) * 64u * global_rb;
            for (int d = 0; d < model.num_gpus; ++d) {
                auto& w = ws[d];
                sycl_rt::set_current_device(d);
                w.paged_global_k.assign(static_cast<size_t>(n_global_layers), nullptr);
                w.paged_global_v.assign(static_cast<size_t>(n_global_layers), nullptr);
                for (int l = 0; l < cfg.n_layers; ++l) {
                    if (model.layers[l].device != d) continue;
                    const int g = global_layer_idx[static_cast<size_t>(l)];
                    if (g < 0) continue;
                    w.paged_global_k[static_cast<size_t>(g)] = w.alloc<uint8_t>(g_bytes);
                    w.paged_global_v[static_cast<size_t>(g)] = w.alloc<uint8_t>(g_bytes);
                }
            }
            h_slot_ids.resize(64);
            h_slot_pos.resize(64);
            h_batch_tokens.resize(64);
            h_prefill_slot_ids.resize(static_cast<size_t>(kMaxChunk));
            h_prefill_slot_pos.resize(static_cast<size_t>(kMaxChunk));
        }

        if (elastic) kv_mapped_tokens = kv_init_tokens;
        else kv_mapped_tokens = max_ctx;

        // Host staging buffers
        h_emb.alloc(*ws[0].q, static_cast<size_t>(kMaxChunk) * static_cast<size_t>(H));
        h_out_ids.alloc(*ws[tail_dev].q, static_cast<size_t>(std::max(kMaxSoloVerify, max_logit_rows)));
        h_df_anchor.alloc(*ws[0].q, 1);
        h_logits.resize(static_cast<size_t>(cfg.vocab_size));
        if (model.num_gpus == 2) {
            h_stage_res.resize(static_cast<size_t>(kMaxChunk) * static_cast<size_t>(H));
            const char* pe = std::getenv("GLIMMER_PIPE_PP");
            pipe_pp = (pe != nullptr && std::atoi(pe) != 0);
            if (pipe_pp) {
                for (int b = 0; b < 2; ++b) {
                    h_stage_res_pipe[b].resize(static_cast<size_t>(kMaxChunk) * static_cast<size_t>(H));
                    if (model.df_cfg.enabled) {
                        h_stage_taps_pipe[b].resize(5u * static_cast<size_t>(kMaxChunk) * static_cast<size_t>(H));
                    }
                    h_pipe_slot_ids[b].resize(static_cast<size_t>(kMaxChunk));
                    h_pipe_slot_pos[b].resize(static_cast<size_t>(kMaxChunk));
                }
                std::fprintf(stderr, "[glimmer-sycl] 2-stage pipelined dual-GPU prefill enabled (GLIMMER_PIPE_PP=1)\n");
            }
        }

        // 8. Build Xe2 ESIMD Exact 2-Stage Bitplane LM Head if Q8_0/Q6_K and VRAM permits!
        {
            const char* bp_env = std::getenv("GLIMMER_BITPLANE_HEAD");
            const bool bp_allowed = (bp_env == nullptr || std::atoi(bp_env) != 0);
            if (bp_allowed && sycl_kernels::SyclBitplaneHead::supports_qtype(model.output_weight.qtype)) {
                size_t free_t = 0, tot_t = 0;
                sycl_rt::query_vram(tail_dev, free_t, tot_t);
                const size_t need_bp = static_cast<size_t>((cfg.vocab_size + 15) / 16) *
                                       static_cast<size_t>(H / 32) * (64u * 4u + 16u * 2u) +
                                       (128ull << 20);
                if (free_t > need_bp + (512ull << 20)) {
                    sycl_rt::set_current_device(tail_dev);
                    if (bp_head.build(*ws[tail_dev].q, model.output_weight.qtype,
                                      model.output_weight.d_ptr, H, cfg.vocab_size, ws[tail_dev].iq_tbl)) {
                        use_bitplane_head = true;
                        std::fprintf(stderr, "[glimmer-sycl] Xe2 ESIMD Bitplane LM head active (qtype=%d, %.1f MiB)\n",
                                     model.output_weight.qtype, static_cast<double>(bp_head.bytes()) / 1048576.0);
                    }
                }
            }
        }

        // 8b. Automatic Lossless VRAM-Headroom IQ* -> Fast Native SOA-16 Repacking (0 quality loss, 0 env vars!)
        //     + Load-time in-place SOA-16 tile prepack (+0.0 MiB extra VRAM) on Xe2+!
        if (sycl_rt::device_info(0).is_xe2_plus) {
            const char* fiq_env = std::getenv("GLIMMER_FAST_IQ_REPACK");
            // Auto-enable Fast-IQ lossless repack for C=1..16 (eliminates IQ* SLM/LUT bottlenecks at T=1..16);
            // at high-concurrency C>=32 (NT=32), compact SOA-16 IQ* is faster AND preserves +2.5 GiB for batch KV.
            const bool fiq_allowed = (fiq_env != nullptr) ? (std::atoi(fiq_env) != 0) : (parallel_slots <= 16);
            if (fiq_allowed && !has_cpu_ffn) {
                const double t_fiq0 = now_sec();
                size_t budget_dev[2] = {0, 0};
                size_t used_delta_dev[2] = {0, 0};
                for (int d = 0; d < model.num_gpus; ++d) {
                    size_t free_b = 0, total_b = 0;
                    if (sycl_rt::query_vram(d, free_b, total_b)) {
                        const size_t reserve = std::max<size_t>(1024ull << 20, total_b / 10u);
                        budget_dev[d] = (free_b > reserve) ? (free_b - reserve) : 0u;
                    }
                }
                struct IqCand { int dev; GpuMatrix* mat; int prio; };
                std::vector<IqCand> cands;
                cands.reserve(512);
                auto add_cand = [&](int dev_id, GpuMatrix& mat, int prio) {
                    if (!mat.d_ptr || !mat.owns_mem) return;
                    if (sycl_kernels::fast_iq_target_qtype(mat.qtype) == 0) return;
                    if ((mat.n_in % 256) != 0 || (mat.n_out % 16) != 0) return;
                    if (use_bitplane_head && mat.d_ptr == model.output_weight.d_ptr) return;
                    cands.push_back({dev_id, &mat, prio});
                };
                for (int l = 0; l < cfg.n_layers; ++l) {
                    auto& lw = model.layers[static_cast<size_t>(l)];
                    add_cand(lw.device, lw.wffn_gate, 0);
                    add_cand(lw.device, lw.wffn_up,   0);
                    add_cand(lw.device, lw.wffn_down, 0);
                    add_cand(lw.device, lw.wo,        1);
                    add_cand(lw.device, lw.wq,        2);
                    add_cand(lw.device, lw.wk,        2);
                    add_cand(lw.device, lw.wv,        2);
                    add_cand(lw.device, lw.wgate,     2);
                }
                add_cand(tail_dev, model.output_weight, 1);
                if (model.df_cfg.enabled) {
                    const int dd = model.draft_device;
                    add_cand(dd, model.df_fc, 3);
                    add_cand(dd, model.df_sel_hidden, 3);
                    if (model.output_weight_draft.owns_mem &&
                        model.output_weight_draft.d_ptr != model.output_weight.d_ptr) {
                        add_cand(dd, model.output_weight_draft, 3);
                    }
                    for (int l = 0; l < model.df_cfg.n_layers; ++l) {
                        auto& dl = model.df_layers[static_cast<size_t>(l)];
                        add_cand(dd, dl.wffn_gate, 3);
                        add_cand(dd, dl.wffn_up,   3);
                        add_cand(dd, dl.wffn_down, 3);
                        add_cand(dd, dl.wo,        3);
                        add_cand(dd, dl.wq,        3);
                        add_cand(dd, dl.wk,        3);
                        add_cand(dd, dl.wv,        3);
                    }
                }
                std::stable_sort(cands.begin(), cands.end(), [](const IqCand& a, const IqCand& b) {
                    return a.prio < b.prio;
                });

                int n_upgraded = 0;
                const int n_total_iq = static_cast<int>(cands.size());
                size_t total_delta = 0;
                for (const auto& c : cands) {
                    GpuMatrix& mat = *c.mat;
                    if (repacked_ptrs_.count(mat.d_ptr) > 0) continue;
                    const int fast_qt = sycl_kernels::fast_iq_target_qtype(mat.qtype);
                    const size_t new_bytes = sycl_kernels::fast_iq_bytes(fast_qt, mat.n_in, mat.n_out);
                    if (new_bytes == 0u) continue;
                    const size_t delta = (new_bytes > mat.bytes) ? (new_bytes - mat.bytes) : 0u;
                    // Peak-safe check: ensure temporary new buffer fits cleanly before freeing old buffer.
                    if (used_delta_dev[c.dev] + new_bytes > budget_dev[c.dev]) continue;

                    sycl_rt::set_current_device(c.dev);
                    void* new_ptr = nullptr;
                    if (cudaMalloc(&new_ptr, new_bytes) != cudaSuccess || !new_ptr) continue;

                    auto& wd = ws[c.dev];
                    const bool ok = sycl_kernels::launch_repack_iq_to_fast_soa16(
                        *wd.q, mat.qtype, mat.d_ptr, new_ptr, mat.n_in, mat.n_out, wd.iq_tbl);
                    wd.q->wait();
                    if (!ok) {
                        cudaFree(new_ptr);
                        continue;
                    }
                    void* old_ptr = mat.d_ptr;
                    const size_t old_bytes = mat.bytes;
                    model.replace_gpu_alloc(c.dev, old_ptr, new_ptr, old_bytes, new_bytes);
                    mat.d_ptr = new_ptr;
                    mat.qtype = fast_qt;
                    mat.bytes = new_bytes;
                    if (model.output_weight_draft.d_ptr == old_ptr) {
                        model.output_weight_draft.d_ptr = new_ptr;
                        model.output_weight_draft.qtype = fast_qt;
                        model.output_weight_draft.bytes = new_bytes;
                    }
                    repacked_ptrs_.insert(new_ptr);
                    used_delta_dev[c.dev] += delta;
                    total_delta += delta;
                    ++n_upgraded;
                }
                if (n_upgraded > 0) {
                    const double fiq_ms = (now_sec() - t_fiq0) * 1000.0;
                    std::fprintf(stderr,
                                 "[glimmer-sycl] Fast-IQ lossless repack: %d/%d matrices (+%.2f GiB, 0 quality loss) in %.1f ms\n",
                                 n_upgraded, n_total_iq,
                                 static_cast<double>(total_delta) / (1024.0 * 1024.0 * 1024.0), fiq_ms);
                }
            }

            const double t_rp0 = now_sec();
            int n_repacked = 0;
            size_t bytes_repacked = 0;
            auto try_repack = [&](int dev_id, GpuMatrix& mat) {
                if (!mat.d_ptr || !sycl_kernels::is_soa16_qtype(mat.qtype)) return;
                if (sycl_kernels::is_fast_iq_qtype(mat.qtype)) return;
                if ((mat.n_in % 256) != 0 || (mat.n_out % 16) != 0) return;
                if (use_bitplane_head && mat.d_ptr == model.output_weight.d_ptr) return;
                if (repacked_ptrs_.count(mat.d_ptr) > 0) return;
                auto& wd = ws[dev_id];
                sycl_rt::set_current_device(dev_id);
                if (sycl_kernels::launch_repack_soa16(
                        *wd.q, mat.qtype, mat.d_ptr, wd.tile_deq_buf, wd.tile_deq_bytes, mat.n_in, mat.n_out)) {
                    repacked_ptrs_.insert(mat.d_ptr);
                    ++n_repacked;
                    bytes_repacked += mat.bytes;
                }
            };
            for (int l = 0; l < cfg.n_layers; ++l) {
                auto& lw = model.layers[static_cast<size_t>(l)];
                try_repack(lw.device, lw.wq);
                try_repack(lw.device, lw.wk);
                try_repack(lw.device, lw.wv);
                try_repack(lw.device, lw.wkv);
                try_repack(lw.device, lw.wgate);
                try_repack(lw.device, lw.wo);
                try_repack(lw.device, lw.wffn_gate);
                try_repack(lw.device, lw.wffn_up);
                try_repack(lw.device, lw.wffn_down);
            }
            try_repack(tail_dev, model.output_weight);
            if (model.df_cfg.enabled) {
                const int dd = model.draft_device;
                // When bp_head keeps model.output_weight in raw GGUF format for T=1 exact argmax,
                // clone output_weight_draft into a dedicated SOA-16 buffer (if free VRAM allows) so
                // DFlash-2 draft (T=15) and verify/raw lm_head (T>1) run on Xe2 XMX instead of scalar gemv_q8_1.
                if (use_bitplane_head && model.output_weight_draft.d_ptr &&
                    model.output_weight_draft.d_ptr == model.output_weight.d_ptr &&
                    sycl_kernels::is_soa16_qtype(model.output_weight_draft.qtype) &&
                    !sycl_kernels::is_fast_iq_qtype(model.output_weight_draft.qtype) &&
                    (model.output_weight_draft.n_in % 256) == 0 && (model.output_weight_draft.n_out % 16) == 0) {
                    size_t free_d = 0, total_d = 0;
                    const size_t db = model.output_weight_draft.bytes;
                    if (sycl_rt::query_vram(dd, free_d, total_d) && free_d > db + (512ull << 20)) {
                        sycl_rt::set_current_device(dd);
                        void* clone_ptr = sycl::aligned_alloc_device(256, db, *ws[dd].q);
                        if (clone_ptr) {
                            ws[dd].q->memcpy(clone_ptr, model.output_weight.d_ptr, db).wait();
                            d_cloned_draft_lm = clone_ptr;
                            cloned_draft_lm_dev = dd;
                            model.output_weight_draft.d_ptr = clone_ptr;
                            model.output_weight_draft.owns_mem = false;
                            std::fprintf(stderr,
                                         "[glimmer-sycl] Cloned shared output_weight_draft (%.1f MiB, qt=%d) for SOA-16 XMX\n",
                                         static_cast<double>(db) / 1048576.0, model.output_weight_draft.qtype);
                        }
                    }
                }
                try_repack(dd, model.df_fc);
                try_repack(dd, model.df_sel_hidden);
                try_repack(dd, model.output_weight_draft);
                for (int l = 0; l < model.df_cfg.n_layers; ++l) {
                    auto& dl = model.df_layers[static_cast<size_t>(l)];
                    try_repack(dd, dl.attn_conv_proj);
                    try_repack(dd, dl.wq);
                    try_repack(dd, dl.wk);
                    try_repack(dd, dl.wv);
                    try_repack(dd, dl.wo);
                    try_repack(dd, dl.ffn_conv_proj);
                    try_repack(dd, dl.wffn_gate);
                    try_repack(dd, dl.wffn_up);
                    try_repack(dd, dl.wffn_down);
                }
            }
            for (int d = 0; d < model.num_gpus; ++d) ws[d].q->wait();
            const double rp_ms = (now_sec() - t_rp0) * 1000.0;
            std::fprintf(stderr, "[glimmer-sycl] SOA-16 in-place prepack: %d matrices (%.2f GiB, +0.0 MiB) in %.1f ms\n",
                         n_repacked, static_cast<double>(bytes_repacked) / (1024.0 * 1024.0 * 1024.0), rp_ms);
        }

        // 9. Populate EngineRuntimeInfo
        rt_info.arch_class = sycl_rt::arch_class_name(0);
        rt_info.global_kv_name = kv_mode_name(global_kv_mode);
        rt_info.swa_kv_name = kv_mode_name(swa_kv_mode);
        rt_info.batch_slots = parallel_slots;
        rt_info.max_context = max_ctx;
        rt_info.swa_ring_cap = paged_batch_active ? batch_swa_cap : target_swa_alloc_cap;
        rt_info.draft_ring_cap = draft_kv_alloc_cap;
        rt_info.cpu_ffn_layers_split = cpu_ffn_layers_split;
        rt_info.total_cpu_ffn_groups = total_cpu_ffn_groups;
        rt_info.dflash_loaded = model.df_cfg.enabled;
        rt_info.host_selector_active = model.selector_on_host;
        rt_info.suffix_enabled = use_suffix;
        rt_info.fp8_prefill_active = false;
        rt_info.paged_batch_active = paged_batch_active;
        rt_info.vram_bytes[0] = model.vram_bytes[0] + ws[0].alloc_bytes + ((tail_dev == 0 && use_bitplane_head) ? bp_head.bytes() : 0);
        rt_info.vram_bytes[1] = (model.num_gpus > 1)
            ? (model.vram_bytes[1] + ws[1].alloc_bytes + ((tail_dev == 1 && use_bitplane_head) ? bp_head.bytes() : 0))
            : 0;
        rt_info.host_ffn_bytes = host_ffn_bytes;

        std::fprintf(stderr,
                     "[glimmer-sycl] ready: arch=%s device=\"%s\" kv=%s/%s ctx=%d chunk=%d slots=%d dflash=%d suffix=%d bp_head=%d vram=%.2fGiB\n",
                     rt_info.arch_class.c_str(), sycl_rt::device_info(0).name.c_str(),
                     rt_info.global_kv_name.c_str(), rt_info.swa_kv_name.c_str(),
                     max_ctx, kMaxChunk, parallel_slots,
                     rt_info.dflash_loaded ? 1 : 0, use_suffix ? 1 : 0, use_bitplane_head ? 1 : 0,
                     static_cast<double>(rt_info.vram_bytes[0]) / (1024.0 * 1024.0 * 1024.0));
    }

    void ensure_kv_mapped(int target_tokens) {
        if (!elastic || target_tokens <= kv_mapped_tokens) return;
        const int clamped = std::min(max_ctx, target_tokens);
        const auto& cfg = model.cfg;
        const size_t global_rb = kv_row_bytes_for_mode(global_kv_mode, cfg.n_kv, cfg.head_dim);
        for (int l = 0; l < cfg.n_layers; ++l) {
            if (cfg.sw_pattern[l] != 0) continue;
            const int d = model.layers[l].device;
            auto& w = ws[d];
            const size_t prev = w.vmm_k[static_cast<size_t>(l)].mapped_bytes + w.vmm_v[static_cast<size_t>(l)].mapped_bytes;
            const size_t need = static_cast<size_t>(clamped) * global_rb;
            if (!w.vmm_k[static_cast<size_t>(l)].ensure_mapped(need) ||
                !w.vmm_v[static_cast<size_t>(l)].ensure_mapped(need)) {
                throw std::runtime_error("SYCL L0 VMM elastic KV grow failed on layer " + std::to_string(l));
            }
            const size_t now = w.vmm_k[static_cast<size_t>(l)].mapped_bytes + w.vmm_v[static_cast<size_t>(l)].mapped_bytes;
            w.alloc_bytes += (now - prev);
            rt_info.vram_bytes[d] = model.vram_bytes[d] + w.alloc_bytes;
        }
        kv_mapped_tokens = clamped;
    }

    bool can_tile_q4k_ffn(const GlimmerLayerWeights& lw) const {
        return !paged_batch_active && !lw.host_ffn.active() && model.cfg.n_embd == 6656 &&
               model.cfg.n_ff == 19968 &&
               lw.wffn_gate.qtype == 12 && lw.wffn_up.qtype == 12 && lw.wffn_down.qtype == 12 &&
               repacked_ptrs_.count(lw.wffn_gate.d_ptr) && repacked_ptrs_.count(lw.wffn_up.d_ptr) &&
               repacked_ptrs_.count(lw.wffn_down.d_ptr) && sycl_rt::device_info(lw.device).is_bmg;
    }

    bool can_group_qkvg(const GlimmerLayerWeights& lw) const {
        auto matches = [&](const GpuMatrix& mat, int n) {
            return mat.qtype == 12 && mat.n_in == 6656 && mat.n_out == n &&
                   repacked_ptrs_.count(mat.d_ptr) != 0;
        };
        return !paged_batch_active && matches(lw.wq, 4096) && matches(lw.wgate, 4096) &&
               matches(lw.wk, 256) && matches(lw.wv, 256);
    }

    // Count logical projections even when one launch handles multiple
    // matrices. Ordinary requests never wait for profiling.
    double projection_start(SyclDeviceWorkspace& w, int T) const {
        if (!prof_ops_active || w.dev != 0 || T != prof_op_t_filter || prof_op_cat < 0) return 0.0;
        w.q->wait();
        return now_sec();
    }

    void projection_end(SyclDeviceWorkspace& w, double start, int qt, size_t bytes, int count = 1) {
        if (start == 0.0) return;
        w.q->wait();
        const double ms = (now_sec() - start) * 1000.0;
        auto record = [&](auto& stats) {
            stats.ms += ms;
            stats.calls += count;
            stats.bytes += static_cast<double>(bytes);
        };
        record(op_stats[prof_op_cat]);
        if (qt >= 0 && qt < 64) record(qtype_stats[qt]);
    }

    // One-launch Wave-3 split-K narrow GEMV list (`xe2_splitk_narrow_gemv` / `gemm2_jobs`) for raw GGUF matrices
    // sharing the same FP32 input activations (e.g. target QKV+Gate, target K+V, target Gate+Up, draft QKV/K+V).
    bool try_project_raw_jobs(SyclDeviceWorkspace& w, const float* x_f32, int T, bool reuse_act,
                              const GpuMatrix* const* mats, float* const* ys, int n_jobs) {
        if (!x_f32 || T < 1 || T > 32 || n_jobs < 2 || n_jobs > 8) return false;
        if (!sycl_kernels::w3::has_feature(sycl_kernels::w3::kW3Gemm2Jobs)) return false;
        const int qt = mats[0]->qtype;
        const int K = mats[0]->n_in;
        if (!sycl_kernels::w3::supports_raw_qtype(qt) || K < 256 || (K & 255) != 0) return false;
        const size_t act_b = sycl_kernels::w3::raw_act2_bytes(T, K);
        if (act_b == 0u || act_b > w.tile_deq_bytes) return false;

        sycl_kernels::w3::RawJobSpec specs[8];
        size_t total_bytes = 0;
        for (int i = 0; i < n_jobs; ++i) {
            const GpuMatrix& m = *mats[i];
            if (!m.d_ptr || !ys[i] || m.qtype != qt || m.n_in != K || m.n_out < 1) return false;
            if (m.qtype == 40 && m.nvfp4_scale != 1.0f) return false;
            if (repacked_ptrs_.count(m.d_ptr) > 0) return false;
            specs[i] = {m.d_ptr, ys[i], m.n_out};
            total_bytes += m.bytes;
        }

        const double t0 = projection_start(w, T);
        bool act_ok = reuse_act && w.w2_q8k_valid && w.w2_q8k_src == x_f32 && w.w2_q8k_t == T && w.w2_q8k_k == K;
        if (!act_ok) {
            act_ok = sycl_kernels::w3::launch_raw_quantize_q8k(*w.q, x_f32, w.tile_deq_buf, w.tile_deq_bytes, T, K);
            w.w2_q8k_valid = act_ok;
            w.w2_q8k_src = act_ok ? x_f32 : nullptr;
            w.w2_q8k_t = act_ok ? T : 0;
            w.w2_q8k_k = act_ok ? K : 0;
        }
        if (!act_ok) return false;
        if (!sycl_kernels::w3::launch_raw_gemm_jobs(*w.q, qt, w.tile_deq_buf, T, K, specs, n_jobs)) return false;
        projection_end(w, t0, qt, total_bytes, n_jobs);
        return true;
    }

    // ---- Universal Linear Projection Dispatcher ----
    void project(SyclDeviceWorkspace& w, const GpuMatrix& mat, const float* x_f32, float* y_f32,
                 int T, bool reuse_act, VerifyWindow verify = {}) {
        const int K = mat.n_in;
        const int N = mat.n_out;
        if (T <= 0 || K <= 0 || N <= 0) return;

        const double t0 = projection_start(w, T);
        const float alpha = (mat.qtype == 40) ? mat.nvfp4_scale : 1.0f;

        if (is_float_qtype(mat.qtype)) {
            if (mat.qtype == 0) {
                sycl_kernels::launch_xmx_dense_gemm_f32(
                    *w.q, static_cast<const float*>(mat.d_ptr), K, x_f32, K, y_f32, N, N, T, K, 1.0f, 0.0f);
            } else if (mat.qtype == 30) {
                if (!reuse_act || w.x_f16_fmt != ActBufFormat::Bf16) {
                    sycl_kernels::launch_f32_to_bf16(*w.q, x_f32, w.x_f16, static_cast<int64_t>(T) * K);
                    w.x_f16_fmt = ActBufFormat::Bf16;
                    w.q8_1_valid = false;
                }
                sycl_kernels::launch_xmx_dense_gemm_bf16(
                    *w.q, static_cast<const uint16_t*>(mat.d_ptr), K, w.x_f16, K, y_f32, N, N, T, K, 1.0f, 0.0f);
            } else {
                if (!reuse_act || w.x_f16_fmt != ActBufFormat::Fp16) {
                    sycl_kernels::launch_f32_to_f16(*w.q, x_f32, w.x_f16, static_cast<int64_t>(T) * K);
                    w.x_f16_fmt = ActBufFormat::Fp16;
                    w.q8_1_valid = false;
                }
                sycl_kernels::launch_xmx_dense_gemm_f16(
                    *w.q, static_cast<const uint16_t*>(mat.d_ptr), K, w.x_f16, K, y_f32, N, N, T, K, 1.0f, 0.0f);
            }
        } else if (T <= 64 && (K & 31) == 0) {
            if (!reuse_act || !w.q8_1_valid) {
                sycl_kernels::launch_quantize_q8_1(*w.q, x_f32, w.q8_1, T * K, verify);
                w.q8_1_valid = true;
                w.x_f16_fmt = ActBufFormat::Invalid;
            }
            bool dispatched = false;
            const bool is_soa_small = (repacked_ptrs_.count(mat.d_ptr) > 0);
            if (!is_soa_small && alpha == 1.0f && (K & 255) == 0 &&
                sycl_kernels::w3::supports_raw_qtype(mat.qtype) &&
                sycl_kernels::w3::raw_act2_bytes(T, K) > 0 &&
                sycl_kernels::w3::raw_act2_bytes(T, K) <= w.tile_deq_bytes) {
                bool act_ok = reuse_act && w.w2_q8k_valid && w.w2_q8k_src == x_f32 && w.w2_q8k_t == T && w.w2_q8k_k == K;
                if (!act_ok) {
                    act_ok = sycl_kernels::w3::launch_raw_quantize_q8k(*w.q, x_f32, w.tile_deq_buf, w.tile_deq_bytes, T, K);
                    w.w2_q8k_valid = act_ok;
                    w.w2_q8k_src = act_ok ? x_f32 : nullptr;
                    w.w2_q8k_t = act_ok ? T : 0;
                    w.w2_q8k_k = act_ok ? K : 0;
                }
                if (act_ok && sycl_kernels::w3::launch_raw_gemm(*w.q, mat.qtype, mat.d_ptr, w.tile_deq_buf, y_f32, T, N, K)) {
                    dispatched = true;
                }
            }
            if (!dispatched && is_soa_small) {
                if (T > 1 && (!w.q8_1_tiles_valid || w.q8_1_tiles_t != T || w.q8_1_tiles_k != K)) {
                    sycl_kernels::launch_pack_q8_1_tiles(*w.q, w.q8_1, w.q8_1_tiles, w.q8_1_split, T, K >> 5);
                    w.q8_1_tiles_valid = true;
                    w.q8_1_tiles_t = T;
                    w.q8_1_tiles_k = K;
                }
                // Draft projections and the target attention output also use
                // full Q4_K tiles. Narrow K/V retains its 16-way split.
                if (T == 16 && mat.qtype == 12 && !paged_batch_active &&
                    ((K == 4096 && N == 6656) || (K == 6656 && (N == 1664 || N == 4096 || N == 19968)) ||
                     (K == 19968 && N == 6656)) && sycl_rt::device_info(w.dev).is_bmg) {
                    sycl_kernels::launch_bmg_q4k_linear16(*w.q, mat.d_ptr, w.q8_1_tiles, y_f32, K, N, w.iq_tbl);
                    dispatched = true;
                } else {
                    dispatched = sycl_kernels::launch_esimd_xmx_q8_1_soa16(
                        *w.q, mat.qtype, mat.d_ptr, w.q8_1, w.q8_1_tiles, w.q8_1_split, y_f32, K, N, T, w.iq_tbl);
                }
            }
            if (!dispatched) {
                if (!sycl_kernels::launch_gemv_q8_1(
                        *w.q, mat.qtype, mat.d_ptr, w.q8_1, y_f32, K, N, T, w.iq_tbl)) {
                    throw std::runtime_error("SYCL gemv_q8_1 unsupported qtype " + std::to_string(mat.qtype));
                }
            }
            if (alpha != 1.0f) {
                sycl_kernels::launch_scale_f32(*w.q, y_f32, static_cast<int64_t>(T) * N, alpha);
            }
        } else {
            // T > 64 (Prefill): Wave-2 native ESIMD INT8 XMX DPAS v2 directly on SOA-16 tiles (reuses tile_deq_buf for act2, +0 MiB VRAM!)
            const bool is_soa = (repacked_ptrs_.count(mat.d_ptr) > 0);
            const bool is_w2_qt = (mat.qtype == 2 || mat.qtype == 12 || mat.qtype == 13 || mat.qtype == 14 ||
                                   mat.qtype == 23 || mat.qtype == 50 || mat.qtype == 51 || mat.qtype == 52 || mat.qtype == 53);
            if (is_soa && is_w2_qt && alpha == 1.0f &&
                (K % 256) == 0 && (N % 16) == 0 &&
                sycl_kernels::w2_q8k_act2_bytes(T, K) > 0 &&
                sycl_kernels::w2_q8k_act2_bytes(T, K) <= w.tile_deq_bytes) {
                bool act_ok = reuse_act && w.w2_q8k_valid && w.w2_q8k_src == x_f32 && w.w2_q8k_t == T && w.w2_q8k_k == K;
                if (!act_ok) {
                    act_ok = sycl_kernels::launch_w2_quantize_q8k(*w.q, x_f32, w.tile_deq_buf, w.tile_deq_bytes, T, K);
                    w.w2_q8k_valid = act_ok;
                    w.w2_q8k_src = act_ok ? x_f32 : nullptr;
                    w.w2_q8k_t = act_ok ? T : 0;
                    w.w2_q8k_k = act_ok ? K : 0;
                }
                if (act_ok && sycl_kernels::launch_w2_kquant_prefill_soa16(*w.q, mat.qtype, mat.d_ptr, w.tile_deq_buf, y_f32, T, N, K)) {
                    w.q8_1_valid = false;
                    w.x_f16_fmt = ActBufFormat::Invalid;
                    projection_end(w, t0, mat.qtype, mat.bytes);
                    return;
                }
                w.w2_q8k_valid = false;
            }
            // Wave-3 shadow-VRAM-free raw GGUF DPAS prefill (IQ2/IQ3 iqx + RawQ4_K gemm2, 0 B spills!)
            if (!is_soa && alpha == 1.0f && (K % 256) == 0 &&
                sycl_kernels::w3::supports_raw_qtype(mat.qtype) &&
                sycl_kernels::w3::raw_act2_bytes(T, K) > 0 &&
                sycl_kernels::w3::raw_act2_bytes(T, K) <= w.tile_deq_bytes) {
                bool act_ok = reuse_act && w.w2_q8k_valid && w.w2_q8k_src == x_f32 && w.w2_q8k_t == T && w.w2_q8k_k == K;
                if (!act_ok) {
                    act_ok = sycl_kernels::w3::launch_raw_quantize_q8k(*w.q, x_f32, w.tile_deq_buf, w.tile_deq_bytes, T, K);
                    w.w2_q8k_valid = act_ok;
                    w.w2_q8k_src = act_ok ? x_f32 : nullptr;
                    w.w2_q8k_t = act_ok ? T : 0;
                    w.w2_q8k_k = act_ok ? K : 0;
                }
                if (act_ok && sycl_kernels::w3::launch_raw_gemm(*w.q, mat.qtype, mat.d_ptr, w.tile_deq_buf, y_f32, T, N, K)) {
                    w.q8_1_valid = false;
                    w.x_f16_fmt = ActBufFormat::Invalid;
                    projection_end(w, t0, mat.qtype, mat.bytes);
                    return;
                }
                w.w2_q8k_valid = false;
            }
            // Fallback for other qtypes / non-Xe2: tiled dequant to BF16 -> Xe2 ESIMD XMX dense GEMM
            w.w2_q8k_valid = false;
            if (!reuse_act || w.x_f16_fmt != ActBufFormat::Bf16) {
                sycl_kernels::launch_f32_to_bf16(*w.q, x_f32, w.x_f16, static_cast<int64_t>(T) * K);
                w.x_f16_fmt = ActBufFormat::Bf16;
                w.q8_1_valid = false;
            }
            const size_t row_bytes_bf16 = static_cast<size_t>(K) * sizeof(uint16_t);
            const size_t eff_tile_bytes = (K <= 8192) ? std::min<size_t>(w.tile_deq_bytes, 12ull * 1024ull * 1024ull)
                                                      : w.tile_deq_bytes;
            int tile_n = static_cast<int>(eff_tile_bytes / row_bytes_bf16);
            tile_n = std::max(16, (tile_n >= 128) ? (tile_n & ~127) : (tile_n & ~15));
            // Short Q4_K chunks can dequantize more columns per launch. Keep the
            // attention output projection at its original tile for intermediate lengths.
            const bool bmg_q4 = T <= 1024 && is_soa && mat.qtype == 12 && sycl_rt::device_info(w.dev).is_bmg;
            if (bmg_q4 && (K == 6656 || K == 4096) && N >= 1024 && (N & 127) == 0) {
                int columns = 1024;
                if (T <= 512) columns = 2048;
                else if (T <= 640 || (K == 4096 && T <= 896)) columns = 1536;
                if (w.tile_deq_bytes >= columns * row_bytes_bf16) tile_n = columns;
            }
            // After conversion the FP32 gate is dead. Its arena is separate
            // from both the BF16 activations and the down-projection output.
            auto* tile = w.tile_deq_buf;
            if (bmg_q4 && K == 19968 && N == 6656 && x_f32 == w.ffn_act && y_f32 == w.branch) {
                const int columns = T <= 384 ? 1664 : T <= 512 ? 1408 : T <= 640 ? 1152 : 1024;
                const size_t bytes = static_cast<size_t>(kMaxChunk) * model.cfg.n_ff * sizeof(float);
                if (bytes >= columns * row_bytes_bf16) {
                    tile = reinterpret_cast<uint16_t*>(w.ffn_g);
                    tile_n = columns;
                }
            }
            const bool prefetch_x = bmg_q4 && (K == 6656 || K == 4096 || tile != w.tile_deq_buf);
            for (int row0 = 0; row0 < N; row0 += tile_n) {
                const int cn = std::min(tile_n, N - row0);
                // Fast zero-SLM, zero-transpose VNNI prefill path on Xe2+ for SOA-16 weights!
                const bool use_vnni = is_soa && (cn >= 128) && ((cn & 15) == 0) && ((K & 255) == 0) &&
                                      ((reinterpret_cast<uintptr_t>(w.x_f16) & 63u) == 0u) &&
                                      ((reinterpret_cast<uintptr_t>(y_f32 + row0) & 63u) == 0u) &&
                                      ((N & 15) == 0);
                if (use_vnni && sycl_kernels::launch_esimd_dequant_tile_bf16_vnni(
                                    *w.q, mat.qtype, mat.d_ptr, tile, row0, cn, K, w.iq_tbl)) {
                    sycl_kernels::launch_xmx_dense_gemm_bf16_vnni(
                        *w.q, tile, w.x_f16, K, y_f32 + row0, N, cn, T, K, alpha, 0.0f, prefetch_x);
                } else {
                    const bool ok_deq = is_soa
                        ? sycl_kernels::launch_dequant_tile_bf16_soa16(
                              *w.q, mat.qtype, mat.d_ptr, tile, row0, cn, K, w.iq_tbl)
                        : sycl_kernels::launch_dequant_tile_bf16(
                              *w.q, mat.qtype, mat.d_ptr, tile, row0, cn, K, w.iq_tbl);
                    if (!ok_deq) {
                        throw std::runtime_error("SYCL dequant_tile_bf16 unsupported qtype " + std::to_string(mat.qtype));
                    }
                    sycl_kernels::launch_xmx_dense_gemm_bf16(
                        *w.q, tile, K, w.x_f16, K, y_f32 + row0, N, cn, T, K, alpha, 0.0f);
                }
            }
        }

        projection_end(w, t0, mat.qtype, mat.bytes);
    }

    // ---- FFN Execution (GPU-only + Hybrid CPU+GPU Split for 12 GB B580) ----
    void run_gpu_ffn_slice(SyclDeviceWorkspace& w, const GlimmerLayerWeights& lw, int T, int ff_dim,
                           VerifyWindow verify) {
        const int H = model.cfg.n_embd;
        prof_op_cat = 3;

        // T == 1 fused SwiGLU GEMV fast path (non-Xe2 only; Xe2 uses unified ESIMD XMX for bit-exact T=1==T=16!)
        if (T == 1 && !sycl_rt::device_info(w.dev).is_xe2_plus &&
            !is_float_qtype(lw.wffn_gate.qtype) && !is_float_qtype(lw.wffn_up.qtype) &&
            lw.wffn_gate.qtype == lw.wffn_up.qtype &&
            lw.wffn_gate.nvfp4_scale == 1.0f && lw.wffn_up.nvfp4_scale == 1.0f &&
            (H & 31) == 0 && (ff_dim & 31) == 0) {
            if (!w.q8_1_valid) {
                sycl_kernels::launch_quantize_q8_1(*w.q, w.x_norm, w.q8_1, H);
                w.q8_1_valid = true;
                w.x_f16_fmt = ActBufFormat::Invalid;
            }
            const bool can_quant_dn = !is_float_qtype(lw.wffn_down.qtype) && lw.wffn_down.nvfp4_scale == 1.0f;
            if (sycl_kernels::launch_gemv_ffn_swiglu_q8_1(
                    *w.q, lw.wffn_gate.qtype, lw.wffn_gate.d_ptr,
                    lw.wffn_up.qtype, lw.wffn_up.d_ptr,
                    w.q8_1, w.ffn_act, can_quant_dn ? w.ffn_q8_1 : nullptr, H, ff_dim, 1, w.iq_tbl)) {
                prof_op_cat = 4;
                if (can_quant_dn) {
                    if (!sycl_kernels::launch_gemv_q8_1(
                            *w.q, lw.wffn_down.qtype, lw.wffn_down.d_ptr,
                            w.ffn_q8_1, w.branch, ff_dim, H, 1, w.iq_tbl)) {
                        throw std::runtime_error("SYCL gemv_q8_1 down failed");
                    }
                    w.q8_1_valid = false;
                    w.x_f16_fmt = ActBufFormat::Invalid;
                } else {
                    project(w, lw.wffn_down, w.ffn_act, w.branch, 1, false);
                }
                prof_op_cat = -1;
                return;
            }
        }

        if (T == 16 && can_tile_q4k_ffn(lw)) {
            const double t0 = projection_start(w, T);
            sycl_kernels::launch_bmg_q4k_pack16(*w.q, w.x_norm, nullptr, w.q8_1_tiles, verify);
            sycl_kernels::launch_bmg_q4k_linear16(*w.q, lw.wffn_gate.d_ptr, w.q8_1_tiles, w.ffn_g, H, ff_dim, w.iq_tbl);
            sycl_kernels::launch_bmg_q4k_linear16(*w.q, lw.wffn_up.d_ptr, w.q8_1_tiles, w.ffn_u, H, ff_dim, w.iq_tbl);
            projection_end(w, t0, 12, lw.wffn_gate.bytes + lw.wffn_up.bytes, 2);
            prof_op_cat = 4;
            const double td = projection_start(w, T);
            sycl_kernels::launch_bmg_q4k_pack16(*w.q, w.ffn_g, w.ffn_u, w.q8_1_tiles, verify);
            sycl_kernels::launch_bmg_q4k_linear16(*w.q, lw.wffn_down.d_ptr, w.q8_1_tiles, w.branch, ff_dim, H, w.iq_tbl);
            projection_end(w, td, 12, lw.wffn_down.bytes);
            w.q8_1_valid = false;
            w.x_f16_fmt = ActBufFormat::Invalid;
            prof_op_cat = -1;
            return;
        }

        // The shared activation allocation covers 5 * H BF16 values per
        // row for DFlash. The input and hidden panels together need 4 * H.
        if (T > 64 && T <= 1024 &&
            w.x_f16_fmt == ActBufFormat::Bf16 && can_tile_q4k_ffn(lw)) {
            auto* hidden = w.x_f16 + static_cast<size_t>(T) * H;
            const double t0 = projection_start(w, T);
            sycl_kernels::launch_bmg_q4k_gate_up(*w.q, lw.wffn_gate.d_ptr, lw.wffn_up.d_ptr,
                w.x_f16, hidden, w.tile_deq_buf, w.ffn_g, T);
            projection_end(w, t0, 12, lw.wffn_gate.bytes + lw.wffn_up.bytes, 2);
            prof_op_cat = 4;
            const double td = projection_start(w, T);
            sycl_kernels::launch_bmg_q4k_down(*w.q, lw.wffn_down.d_ptr, hidden, w.tile_deq_buf, w.branch, T);
            projection_end(w, td, 12, lw.wffn_down.bytes);
            w.q8_1_valid = false;
            w.x_f16_fmt = ActBufFormat::Invalid;
            prof_op_cat = -1;
            return;
        }

        const bool reuse_ffn_act = w.q8_1_valid || w.x_f16_fmt == ActBufFormat::Bf16;
        const GpuMatrix* ffn_mats[2] = {&lw.wffn_gate, &lw.wffn_up};
        float* ffn_ys[2] = {w.ffn_g, w.ffn_u};
        if (!try_project_raw_jobs(w, w.x_norm, T, reuse_ffn_act, ffn_mats, ffn_ys, 2)) {
            project(w, lw.wffn_gate, w.x_norm, w.ffn_g, T, reuse_ffn_act, verify);
            project(w, lw.wffn_up, w.x_norm, w.ffn_u, T, true, verify);
        }

        const bool can_fuse_dn = ((ff_dim & 31) == 0) && will_use_q8_1_proj(lw.wffn_down, T);
        const bool down_bf16 = T > 64 && T <= 1024 && ff_dim == 19968 &&
                               lw.wffn_down.qtype == 12 && sycl_rt::device_info(w.dev).is_bmg &&
                               !sycl_kernels::w2_prefill_active();
        if (down_bf16) {
            sycl_kernels::launch_swiglu_bf16(*w.q, w.ffn_g, w.ffn_u, w.x_f16, T * ff_dim);
            w.q8_1_valid = false;
            w.x_f16_fmt = ActBufFormat::Bf16;
        } else if (can_fuse_dn) {
            sycl_kernels::launch_swiglu_quant_q8_1(*w.q, w.ffn_g, w.ffn_u, w.q8_1, T * ff_dim, false, verify);
            w.q8_1_valid = true;
            w.x_f16_fmt = ActBufFormat::Invalid;
        } else {
            sycl_kernels::launch_swiglu_inplace(*w.q, w.ffn_g, w.ffn_u, T * ff_dim);
            w.q8_1_valid = false;
            w.x_f16_fmt = ActBufFormat::Invalid;
        }
        prof_op_cat = 4;
        project(w, lw.wffn_down, w.ffn_act, w.branch, T, can_fuse_dn || down_bf16, verify);
        prof_op_cat = -1;
    }

    void run_ffn_and_post_norm(SyclDeviceWorkspace& w, int l, const GlimmerLayerWeights& lw,
                               int T, const float* next_w, bool emit_next_q8, VerifyWindow verify = {}) {
        const auto& cfg = model.cfg;
        const int H = cfg.n_embd;

        if (!lw.host_ffn.active()) {
            run_gpu_ffn_slice(w, lw, T, cfg.n_ff, verify);
            if (emit_next_q8 && T == 16 && l + 1 < cfg.n_layers && model.layers[l + 1].device == w.dev &&
                sycl_rt::device_info(w.dev).is_bmg && can_group_qkvg(model.layers[l + 1])) {
                sycl_kernels::launch_bmg_residual_f32_16(*w.q, w.res, w.branch, lw.post_ffw_norm.d_ptr,
                    next_w, w.x_norm, cfg.post_norm_eps, cfg.rms_eps, verify);
                w.q8_1_valid = false;
                w.x_f16_fmt = ActBufFormat::Invalid;
            } else if (emit_next_q8) {
                sycl_kernels::launch_residual_rmsnorm_q8_1(
                    *w.q, w.res, w.branch, lw.post_ffw_norm.d_ptr, next_w, w.x_norm, w.q8_1,
                    T, H, cfg.post_norm_eps, cfg.rms_eps, verify);
                w.q8_1_valid = true;
                w.x_f16_fmt = ActBufFormat::Invalid;
            } else if (T > 64 && T <= 1024 && H == 6656 && sycl_rt::device_info(w.dev).is_bmg &&
                       !sycl_kernels::w2_prefill_active() && l + 1 < cfg.n_layers &&
                       model.layers[l + 1].device == w.dev && can_group_qkvg(model.layers[l + 1])) {
                sycl_kernels::launch_bmg_residual_bf16_6656(
                    *w.q, w.res, w.branch, lw.post_ffw_norm.d_ptr, next_w, w.x_f16, w.x_norm,
                    T, cfg.post_norm_eps, cfg.rms_eps);
                w.q8_1_valid = false;
                w.x_f16_fmt = ActBufFormat::Bf16;
            } else {
                sycl_kernels::launch_residual_rmsnorm(
                    *w.q, w.res, w.branch, lw.post_ffw_norm.d_ptr, next_w, w.x_norm,
                    T, H, cfg.post_norm_eps, cfg.rms_eps, verify);
                w.q8_1_valid = false;
                w.x_f16_fmt = ActBufFormat::Invalid;
            }
            return;
        }

        // Hybrid CPU+GPU split FFN (e.g. 12 GB Arc B580 spill)
        const auto& hf = lw.host_ffn;
        const int slot = l & 1;
        const size_t x_bytes = static_cast<size_t>(T) * static_cast<size_t>(H) * sizeof(float);

        w.q->wait();
        sycl::event ev_d2h = w.copy_q->memcpy(w.h_ffn_x[slot].get(), w.x_norm, x_bytes);
        if (hf.gpu_ff > 0) {
            run_gpu_ffn_slice(w, lw, T, hf.gpu_ff, verify);
        }
        ev_d2h.wait();

        const size_t need_mid = static_cast<size_t>(T) * static_cast<size_t>(hf.cpu_ff);
        if (w.cpu_ffn_act_mid.size() < need_mid) w.cpu_ffn_act_mid.resize(need_mid);

        CpuFfnSliceParams p{};
        p.x_f32 = w.h_ffn_x[slot].get();
        p.T = T;
        p.n_embd = H;
        p.c_groups = hf.n_cpu_groups;
        p.group_dim = HostFfnLayer::kGroupSize;
        p.gate = {hf.gate.data(), hf.gate_qtype, H, hf.cpu_ff, hf.gate_row_stride};
        p.up   = {hf.up.data(),   hf.up_qtype,   H, hf.cpu_ff, hf.up_row_stride};
        p.down = {hf.down.data(), hf.down_qtype, hf.cpu_ff, H, hf.down_row_stride};
        p.act_mid = w.cpu_ffn_act_mid.data();
        p.y_cpu   = w.h_ffn_y[slot].get();
        p.accumulate_y = false;
        cpu_ffn_prepare_x(p, w.cpu_ffn_x_act);
        p.x_act = &w.cpu_ffn_x_act;
        p.a_act = nullptr;
        p.barrier_fn = &HostFfnPool::barrier_trampoline;
        p.barrier_ctx = host_ffn_pool.get();

        HostJobTag tag{};
        tag.request_id = host_job_req_id;
        tag.layer = l;
        tag.slot = slot;
        tag.epoch = host_ffn_pool->current_epoch();
        host_ffn_pool->dispatch(tag, [&](int wid, int nw) { cpu_ffn_slice_worker(p, wid, nw); });

        w.q->memcpy(w.d_y_cpu[slot], w.h_ffn_y[slot].get(), x_bytes);
        const float* branch_ptr = w.branch;
        if (hf.gpu_ff > 0) {
            sycl_kernels::launch_add_f32(*w.q, w.branch, w.d_y_cpu[slot], static_cast<int64_t>(T) * H);
        } else {
            branch_ptr = w.d_y_cpu[slot];
        }
        if (emit_next_q8) {
            sycl_kernels::launch_residual_rmsnorm_q8_1(
                *w.q, w.res, branch_ptr, lw.post_ffw_norm.d_ptr, next_w, w.x_norm, w.q8_1,
                T, H, cfg.post_norm_eps, cfg.rms_eps, verify);
            w.q8_1_valid = true;
            w.x_f16_fmt = ActBufFormat::Invalid;
        } else {
            sycl_kernels::launch_residual_rmsnorm(
                *w.q, w.res, branch_ptr, lw.post_ffw_norm.d_ptr, next_w, w.x_norm,
                T, H, cfg.post_norm_eps, cfg.rms_eps, verify);
            w.q8_1_valid = false;
            w.x_f16_fmt = ActBufFormat::Invalid;
        }
    }

    // ---- Target Logits Emission ----
    bool next_lm_wants_q8_1(int T, LogitMode logit_mode) const noexcept {
        if (logit_mode == LogitMode::None) return false;
        const bool all_rows = (logit_mode == LogitMode::AllRaw || logit_mode == LogitMode::AllGreedyArgmax);
        if (!all_rows && T > 1) return false;
        const int logit_rows = all_rows ? T : 1;
        if (use_bitplane_head && model.cfg.logit_scale > 0.0f &&
            (logit_mode == LogitMode::LastGreedyArgmax || logit_mode == LogitMode::AllGreedyArgmax)) {
            return (logit_rows <= sycl_kernels::SyclBitplaneHead::kMaxT) && ((model.cfg.n_embd & 31) == 0);
        }
        return will_use_q8_1_proj(model.output_weight, logit_rows);
    }

    void emit_target_logits(SyclDeviceWorkspace& w, int T, LogitMode logit_mode, bool is_batched_decode = false) {
        if (logit_mode == LogitMode::None) return;
        const auto& cfg = model.cfg;
        const int H = cfg.n_embd;
        const bool all_rows = (logit_mode == LogitMode::AllRaw || logit_mode == LogitMode::AllGreedyArgmax);
        const int logit_rows = all_rows ? T : 1;
        const VerifyWindow verify{all_rows && !is_batched_decode ? T : 0};
        const float* logit_x = w.x_norm + (all_rows ? 0 : static_cast<size_t>(T - 1) * static_cast<size_t>(H));

        if (use_bitplane_head && cfg.logit_scale > 0.0f &&
            (logit_mode == LogitMode::LastGreedyArgmax || logit_mode == LogitMode::AllGreedyArgmax)) {
            int32_t* out_ids = is_batched_decode ? w.d_batch_argmax : w.argmax_ids;
            const bool have_q8 = (all_rows || T == 1) && w.q8_1_valid;
            if (!have_q8) {
                sycl_kernels::launch_quantize_q8_1(*w.q, logit_x, w.q8_1, logit_rows * H, verify);
                w.q8_1_valid = true;
                w.x_f16_fmt = ActBufFormat::Invalid;
            }
            const bool time_lm = prof_ops_active && w.dev == 0 && logit_rows == prof_op_t_filter;
            double t0 = 0.0;
            if (time_lm) { w.q->wait(); t0 = now_sec(); }
            if (bp_head.exact_argmax(*w.q, model.output_weight.d_ptr, model.output_weight.qtype,
                                     logit_x, w.q8_1, logit_rows, out_ids, w.iq_tbl)) {
                if (time_lm) {
                    w.q->wait();
                    op_stats[5].ms += (now_sec() - t0) * 1000.0;
                    op_stats[5].calls += 1;
                    op_stats[5].bytes += static_cast<double>(bp_head.bytes());
                }
                return;
            }
        }

        const bool reuse_lm_q8 = (all_rows || T == 1) && w.q8_1_valid;
        const bool use_soa_draft_lm = use_bitplane_head && model.df_cfg.enabled &&
            model.draft_device == w.dev && model.output_weight_draft.d_ptr &&
            model.output_weight_draft.d_ptr != model.output_weight.d_ptr &&
            repacked_ptrs_.count(model.output_weight_draft.d_ptr) > 0;
        const GpuMatrix& lm_mat = use_soa_draft_lm ? model.output_weight_draft : model.output_weight;
        prof_op_cat = 5;
        project(w, lm_mat, logit_x, w.logits, logit_rows, reuse_lm_q8, verify);
        prof_op_cat = -1;

        if (logit_mode == LogitMode::LastGreedyArgmax || logit_mode == LogitMode::AllGreedyArgmax) {
            int32_t* out_ids = is_batched_decode ? w.d_batch_argmax : w.argmax_ids;
            sycl_kernels::launch_logits_epilogue_argmax(
                *w.q, w.logits, w.topk_part, out_ids, logit_rows, cfg.vocab_size,
                cfg.logit_scale, cfg.logit_softcap);
        } else {
            sycl_kernels::launch_softcap_scale(
                *w.q, w.logits, static_cast<int64_t>(logit_rows) * cfg.vocab_size,
                cfg.logit_scale, cfg.logit_softcap);
        }
    }

    // ---- Solo Forward Pass ----
    void forward_target_body(int T, int pos0, LogitMode logit_mode, bool capture_taps) {
        const auto& cfg = model.cfg;
        const int H = cfg.n_embd;
        const int q_dim = cfg.n_head * cfg.head_dim;
        const int kv_dim = cfg.n_kv * cfg.head_dim;
        const float attn_scale = 1.0f / std::sqrt(static_cast<float>(cfg.head_dim));
        const bool compute_logits = (logit_mode != LogitMode::None);
        // Both DFlash and suffix verification request logits for every row.
        const bool all_rows = logit_mode == LogitMode::AllRaw || logit_mode == LogitMode::AllGreedyArgmax;
        const VerifyWindow verify{all_rows ? T : 0};

        sycl_rt::set_current_device(0);
        if (will_use_q8_1_proj(model.layers[0].wq, T)) {
            sycl_kernels::launch_rmsnorm_q8_1(
                *ws[0].q, ws[0].res, model.layers[0].attn_norm.d_ptr, ws[0].x_norm, ws[0].q8_1,
                T, H, cfg.rms_eps, verify);
            ws[0].q8_1_valid = true;
            ws[0].x_f16_fmt = ActBufFormat::Invalid;
        } else {
            sycl_kernels::launch_rmsnorm(
                *ws[0].q, ws[0].res, model.layers[0].attn_norm.d_ptr, ws[0].x_norm,
                T, H, cfg.rms_eps, verify);
            ws[0].q8_1_valid = false;
            ws[0].x_f16_fmt = ActBufFormat::Invalid;
        }

        int tap_idx = 0;
        for (int l = 0; l < cfg.n_layers; ++l) {
            const auto& lw = model.layers[l];
            const int d = lw.device;
            auto& w = ws[d];

            if (model.num_gpus == 2 && l == model.split_layer) {
                const size_t bytes = static_cast<size_t>(T) * static_cast<size_t>(H) * sizeof(float);
                ws[0].q->memcpy(h_stage_res.data(), ws[0].res, bytes).wait();
                sycl_rt::set_current_device(1);
                ws[1].q->memcpy(ws[1].res, h_stage_res.data(), bytes);
                if (will_use_q8_1_proj(lw.wq, T)) {
                    sycl_kernels::launch_rmsnorm_q8_1(
                        *ws[1].q, ws[1].res, lw.attn_norm.d_ptr, ws[1].x_norm, ws[1].q8_1, T, H, cfg.rms_eps, verify);
                    ws[1].q8_1_valid = true;
                    ws[1].x_f16_fmt = ActBufFormat::Invalid;
                } else {
                    sycl_kernels::launch_rmsnorm(
                        *ws[1].q, ws[1].res, lw.attn_norm.d_ptr, ws[1].x_norm, T, H, cfg.rms_eps, verify);
                    ws[1].q8_1_valid = false;
                    ws[1].x_f16_fmt = ActBufFormat::Invalid;
                }
            } else {
                sycl_rt::set_current_device(d);
            }

            const bool use_rope = (cfg.sw_pattern[l] != 0);
            const int sw_win = use_rope ? target_sw_win : 0;
            const int kv_cap = use_rope ? target_swa_ring_cap : 0;
            const KvCacheFmt lfmt = use_rope ? swa_kv_fmt : global_kv_fmt;
            bool kv_stacked = (lw.wkv.d_ptr != nullptr && lw.wkv.n_out == 2 * kv_dim && lw.wkv.n_out <= 1024);

            const bool last_layer = (l == cfg.n_layers - 1);
            const bool is_tap_layer = capture_taps && model.df_cfg.enabled &&
                                      tap_idx < static_cast<int>(model.df_cfg.target_layers.size()) &&
                                      (l + 1) == model.df_cfg.target_layers[tap_idx];

            if (last_layer && !compute_logits && !is_tap_layer) {
                const bool reuse_act = w.q8_1_valid || w.x_f16_fmt == ActBufFormat::Bf16;
                if (kv_stacked) {
                    project(w, lw.wkv, w.x_norm, w.k_buf, T, reuse_act, verify);
                } else {
                    project(w, lw.wk, w.x_norm, w.k_buf, T, reuse_act, verify);
                    project(w, lw.wv, w.x_norm, w.v_buf, T, true, verify);
                }
                if (!use_rope && (use_w2_kv5_global || use_w3_kv4_global)) {
                    if (!sycl_kernels::w3::launch_kvpack_global_nope(
                            *w.q, use_w3_kv4_global, nullptr, w.k_buf, w.v_buf, kv_stacked,
                            lw.q_norm.d_ptr, lw.k_norm.d_ptr, cfg.rms_eps,
                            nullptr, w.cache_k[static_cast<size_t>(l)], w.cache_v[static_cast<size_t>(l)],
                            T, cfg.n_head, cfg.n_kv, cfg.head_dim, max_ctx, pos0)) {
                        sycl_kernels::launch_qk_norm_rope_only(
                            *w.q, nullptr, w.k_buf, kv_stacked,
                            lw.q_norm.d_ptr, lw.k_norm.d_ptr, w.d_pos, T,
                            cfg.n_head, cfg.n_kv, cfg.head_dim, cfg.rms_eps, cfg.rope_base, false, true);
                        if (use_w3_kv4_global) {
                            sycl_kernels::w3::launch_kv4_append(
                                *w.q, w.k_buf, w.v_buf, kv_stacked,
                                w.cache_k[static_cast<size_t>(l)], w.cache_v[static_cast<size_t>(l)],
                                T, cfg.n_kv, cfg.head_dim, max_ctx, pos0);
                        } else {
                            sycl_kernels::launch_w2_kv5_append(
                                *w.q, w.k_buf, w.v_buf, kv_stacked,
                                w.cache_k[static_cast<size_t>(l)], w.cache_v[static_cast<size_t>(l)],
                                T, cfg.n_kv, cfg.head_dim, max_ctx, pos0);
                        }
                    }
                } else {
                    sycl_kernels::launch_qk_norm_rope_kv(
                        *w.q, lfmt, nullptr, w.k_buf, w.v_buf, kv_stacked,
                        lw.q_norm.d_ptr, lw.k_norm.d_ptr, w.cache_k[static_cast<size_t>(l)], w.cache_v[static_cast<size_t>(l)],
                        w.d_pos, T, cfg.n_head, cfg.n_kv, cfg.head_dim,
                        cfg.rms_eps, cfg.rope_base, use_rope, kv_cap, true);
                }
                break;
            }

            prof_op_cat = 0;
            const bool reuse_act = w.q8_1_valid || w.x_f16_fmt == ActBufFormat::Bf16;
            if (kv_stacked) {
                project(w, lw.wq, w.x_norm, w.q_buf, T, reuse_act, verify);
                project(w, lw.wkv, w.x_norm, w.k_buf, T, true, verify);
                project(w, lw.wgate, w.x_norm, w.attn_gate, T, true, verify);
            } else if (T > 8 && T <= 16 && (w.q8_1_valid || T == 16) && sycl_rt::device_info(w.dev).is_bmg &&
                       can_group_qkvg(lw)) {
                const double t0 = projection_start(w, T);
                if (T == 16 && !w.q8_1_valid) {
                    sycl_kernels::launch_bmg_q4k_pack16(*w.q, w.x_norm, nullptr, w.q8_1_tiles, verify);
                } else {
                    sycl_kernels::launch_pack_q8_1_tiles(*w.q, w.q8_1, w.q8_1_tiles, w.q8_1_split, T, H / 32);
                }
                sycl_kernels::launch_bmg_q4k_qkvg(*w.q, lw.wq.d_ptr, lw.wk.d_ptr, lw.wv.d_ptr, lw.wgate.d_ptr,
                    w.q8_1, w.q8_1_tiles, w.q8_1_split, w.q_buf, w.k_buf, w.v_buf, w.attn_gate, T);
                projection_end(w, t0, 12, lw.wq.bytes + lw.wk.bytes + lw.wv.bytes + lw.wgate.bytes, 4);
            } else {
                const GpuMatrix* qkvg_mats[4] = {&lw.wq, &lw.wk, &lw.wv, &lw.wgate};
                float* qkvg_ys[4] = {w.q_buf, w.k_buf, w.v_buf, w.attn_gate};
                if (!try_project_raw_jobs(w, w.x_norm, T, reuse_act, qkvg_mats, qkvg_ys, 4)) {
                    project(w, lw.wq, w.x_norm, w.q_buf, T, reuse_act, verify);
                    const GpuMatrix* kv_mats[2] = {&lw.wk, &lw.wv};
                    float* kv_ys[2] = {w.k_buf, w.v_buf};
                    if (T > 64 && T <= 1024 && kv_dim == 256 && can_group_qkvg(lw) &&
                        !sycl_kernels::w2_prefill_active() &&
                        w.x_f16_fmt == ActBufFormat::Bf16 && sycl_rt::device_info(w.dev).is_bmg) {
                        const double t0 = projection_start(w, T);
                        sycl_kernels::launch_bmg_q4k_kv_prefill(*w.q, lw.wk.d_ptr, lw.wv.d_ptr, w.x_f16,
                                                               w.tile_deq_buf, w.k_buf, T);
                        projection_end(w, t0, 12, lw.wk.bytes + lw.wv.bytes, 2);
                        kv_stacked = true;
                    } else if (!try_project_raw_jobs(w, w.x_norm, T, true, kv_mats, kv_ys, 2)) {
                        project(w, lw.wk, w.x_norm, w.k_buf, T, true, verify);
                        project(w, lw.wv, w.x_norm, w.v_buf, T, true, verify);
                    }
                    project(w, lw.wgate, w.x_norm, w.attn_gate, T, true, verify);
                }
            }

            const bool time_attn = prof_ops_active && w.dev == 0 && T == prof_op_t_filter;
            double ta0 = 0.0;
            if (time_attn) { w.q->wait(); ta0 = now_sec(); }

            const bool layer_w2_kv5 = (!use_rope && use_w2_kv5_global);
            const bool layer_w3_kv4 = (!use_rope && use_w3_kv4_global);
            const bool layer_w_kv = layer_w2_kv5 || layer_w3_kv4;
            const bool can_fuse_wo = ((q_dim & 31) == 0) && will_use_q8_1_proj(lw.wo, T);
            const bool fuse_in_reduce = (T <= 64) && can_fuse_wo && !layer_w_kv;
            Q81Tile16* tile_out = nullptr;

            if (layer_w_kv) {
                const float* q_attn = w.q_buf;
                if (sycl_kernels::w3::launch_kvpack_global_nope(
                        *w.q, layer_w3_kv4, w.q_buf, w.k_buf, w.v_buf, kv_stacked,
                        lw.q_norm.d_ptr, lw.k_norm.d_ptr, cfg.rms_eps,
                        w.branch, w.cache_k[static_cast<size_t>(l)], w.cache_v[static_cast<size_t>(l)],
                        T, cfg.n_head, cfg.n_kv, cfg.head_dim, max_ctx, pos0)) {
                    q_attn = w.branch;
                } else {
                    sycl_kernels::launch_qk_norm_rope_only(
                        *w.q, w.q_buf, w.k_buf, kv_stacked,
                        lw.q_norm.d_ptr, lw.k_norm.d_ptr, w.d_pos, T,
                        cfg.n_head, cfg.n_kv, cfg.head_dim, cfg.rms_eps, cfg.rope_base, false, true);
                    if (layer_w3_kv4) {
                        sycl_kernels::w3::launch_kv4_append(
                            *w.q, w.k_buf, w.v_buf, kv_stacked,
                            w.cache_k[static_cast<size_t>(l)], w.cache_v[static_cast<size_t>(l)],
                            T, cfg.n_kv, cfg.head_dim, max_ctx, pos0);
                    } else {
                        sycl_kernels::launch_w2_kv5_append(
                            *w.q, w.k_buf, w.v_buf, kv_stacked,
                            w.cache_k[static_cast<size_t>(l)], w.cache_v[static_cast<size_t>(l)],
                            T, cfg.n_kv, cfg.head_dim, max_ctx, pos0);
                    }
                }
                if (layer_w3_kv4) {
                    if (!sycl_kernels::w3::launch_kv4_solo_attention(
                            *w.q, q_attn, w.cache_k[static_cast<size_t>(l)], w.cache_v[static_cast<size_t>(l)],
                            w.attn_out, pos0, T, cfg.n_head, cfg.n_kv, cfg.head_dim, sw_win, max_ctx, attn_scale)) {
                        throw std::runtime_error("SYCL packed Q4_0 attention could not launch");
                    }
                } else {
                    if (!sycl_kernels::launch_w2_kv5_solo_attention(
                            *w.q, q_attn, w.cache_k[static_cast<size_t>(l)], w.cache_v[static_cast<size_t>(l)],
                            w.attn_out, pos0, T, cfg.n_head, cfg.n_kv, cfg.head_dim, sw_win, max_ctx, attn_scale)) {
                        throw std::runtime_error("SYCL packed Q5_0 attention could not launch");
                    }
                }
            } else {
                sycl_kernels::launch_qk_norm_rope_kv(
                    *w.q, lfmt, w.q_buf, w.k_buf, w.v_buf, kv_stacked,
                    lw.q_norm.d_ptr, lw.k_norm.d_ptr, w.cache_k[static_cast<size_t>(l)], w.cache_v[static_cast<size_t>(l)],
                    w.d_pos, T, cfg.n_head, cfg.n_kv, cfg.head_dim,
                    cfg.rms_eps, cfg.rope_base, use_rope, kv_cap, true);

                // Keep splits identical for T=1 and T=2..64 so plain decode, DF2, and Wide-32/64 Suffix verify are 100% bit-exact!
                const int splits = (sw_win > 0 && sw_win <= 2048) ? 2 : kv_splits_t16;
                // Decode can reuse the idle prefill workspace. The two FP32
                // planes need 2 KiB per active position and at most 16 MiB.
                float* stage = nullptr;
                const int first = sw_win > 0 ? std::max(0, pos0 + 1 - sw_win) : 0;
                const int length = pos0 + T - first;
                if (!recording_graph && !paged_batch_active && T <= 64 && lfmt == KvCacheFmt::Fp16 && cfg.n_head == 32 &&
                    cfg.n_kv == 2 && cfg.head_dim == 128 && sycl_rt::device_info(w.dev).is_bmg) {
                    const bool window = sw_win == 2048 && splits == 2 && (T == 1 || T == 16);
                    const bool global = sw_win == 0 && splits == 8 && T == 16;
                    if ((window || global) && length >= 128 && length <= 8192 &&
                        static_cast<size_t>(length) * 2 * kv_dim * sizeof(float) <= w.tile_deq_bytes) {
                        // The staged KV planes replace any cached Wave-2 activation.
                        stage = reinterpret_cast<float*>(w.tile_deq_buf);
                        w.w2_q8k_valid = false;
                    } else if (T * splits < 64 && length >= (sw_win > 0 ? 128 : 256) && length <= 16384) {
                        sycl_kernels::launch_bmg_prefetch_kv(*w.q, w.cache_k[static_cast<size_t>(l)],
                            w.cache_v[static_cast<size_t>(l)], first, pos0 + T, kv_cap);
                    }
                }
                if (fuse_in_reduce && T == 16 && lfmt == KvCacheFmt::Fp16 && cfg.n_kv == 2 &&
                    (splits == 2 || splits == 8) && !paged_batch_active &&
                    cfg.n_head == 32 && cfg.head_dim == 128 && H == 6656 && lw.wo.qtype == 12 &&
                    lw.wo.n_in == 4096 && lw.wo.n_out == H && repacked_ptrs_.count(lw.wo.d_ptr) &&
                    sycl_rt::device_info(w.dev).is_bmg) {
                    tile_out = w.q8_1_tiles;
                }
                sycl_kernels::launch_solo_attention(
                    *w.q, lfmt, w.q_buf, w.cache_k[static_cast<size_t>(l)], w.cache_v[static_cast<size_t>(l)],
                    w.attn_out, w.kv_part_o, w.kv_part_m, w.kv_part_l, w.d_pos,
                    T, cfg.n_head, cfg.n_kv, cfg.head_dim, sw_win, kv_cap, attn_scale, splits,
                    fuse_in_reduce ? w.attn_gate : nullptr,
                    fuse_in_reduce ? w.q8_1 : nullptr, stage, first, length, tile_out);
            }

            if (fuse_in_reduce) {
                // A direct tile has no matching row-major Q8_1 buffer.
                w.q8_1_valid = tile_out == nullptr;
                w.x_f16_fmt = ActBufFormat::Invalid;
            } else if (can_fuse_wo) {
                sycl_kernels::launch_attn_gate_quant_q8_1(*w.q, w.attn_out, w.attn_gate, w.q8_1, T * q_dim, verify);
                w.q8_1_valid = true;
                w.x_f16_fmt = ActBufFormat::Invalid;
            } else {
                sycl_kernels::launch_attn_gate(*w.q, w.attn_out, w.attn_gate, T * q_dim);
                w.q8_1_valid = false;
                w.x_f16_fmt = ActBufFormat::Invalid;
            }
            if (time_attn) {
                w.q->wait();
                op_stats[1].ms += (now_sec() - ta0) * 1000.0;
                op_stats[1].calls += 1;
            }

            prof_op_cat = 2;
            if (tile_out) {
                const double t0 = projection_start(w, T);
                sycl_kernels::launch_bmg_q4k_linear16(
                    *w.q, lw.wo.d_ptr, tile_out, w.branch, q_dim, H, w.iq_tbl);
                projection_end(w, t0, 12, lw.wo.bytes);
            } else {
                project(w, lw.wo, w.attn_out, w.branch, T, can_fuse_wo, verify);
            }

            const bool ffn_in_q8 = !lw.host_ffn.active() && will_use_q8_1_proj(lw.wffn_gate, T);
            if (ffn_in_q8 && T == 16 && can_tile_q4k_ffn(lw)) {
                sycl_kernels::launch_bmg_residual_f32_16(*w.q, w.res, w.branch, lw.post_attn_norm.d_ptr,
                    lw.ffn_norm.d_ptr, w.x_norm, cfg.post_norm_eps, cfg.rms_eps, verify);
                w.q8_1_valid = false;
                w.x_f16_fmt = ActBufFormat::Invalid;
            } else if (ffn_in_q8) {
                sycl_kernels::launch_residual_rmsnorm_q8_1(
                    *w.q, w.res, w.branch, lw.post_attn_norm.d_ptr, lw.ffn_norm.d_ptr, w.x_norm, w.q8_1,
                    T, H, cfg.post_norm_eps, cfg.rms_eps, verify);
                w.q8_1_valid = true;
                w.x_f16_fmt = ActBufFormat::Invalid;
            } else if (T > 64 && T <= 1024 && H == 6656 && sycl_rt::device_info(w.dev).is_bmg &&
                       !sycl_kernels::w2_prefill_active() && !lw.host_ffn.active() &&
                       lw.wffn_gate.qtype == 12 && lw.wffn_up.qtype == 12) {
                sycl_kernels::launch_bmg_residual_bf16_6656(
                    *w.q, w.res, w.branch, lw.post_attn_norm.d_ptr, lw.ffn_norm.d_ptr, w.x_f16, w.x_norm,
                    T, cfg.post_norm_eps, cfg.rms_eps);
                w.q8_1_valid = false;
                w.x_f16_fmt = ActBufFormat::Bf16;
            } else {
                sycl_kernels::launch_residual_rmsnorm(
                    *w.q, w.res, w.branch, lw.post_attn_norm.d_ptr, lw.ffn_norm.d_ptr, w.x_norm,
                    T, H, cfg.post_norm_eps, cfg.rms_eps, verify);
                w.q8_1_valid = false;
                w.x_f16_fmt = ActBufFormat::Invalid;
            }

            const bool cross = (model.num_gpus == 2 && l + 1 == model.split_layer);
            const float* next_w = last_layer ? model.output_norm.d_ptr
                                             : (cross ? lw.post_ffw_norm.d_ptr : model.layers[l + 1].attn_norm.d_ptr);
            const bool emit_next_q8 = last_layer ? next_lm_wants_q8_1(T, logit_mode)
                                                 : (!cross && will_use_q8_1_proj(model.layers[l + 1].wq, T));
            run_ffn_and_post_norm(w, l, lw, T, next_w, emit_next_q8, verify);

            if (is_tap_layer) {
                auto& tw = ws[model.draft_device];
                if (d == model.draft_device) {
                    sycl_kernels::launch_copy_tap_2d(*w.q, tw.taps, tap_idx, w.res, T, H);
                } else {
                    const size_t bytes = static_cast<size_t>(T) * static_cast<size_t>(H) * sizeof(float);
                    w.q->memcpy(h_stage_res.data(), w.res, bytes).wait();
                    for (int t = 0; t < T; ++t) {
                        tw.q->memcpy(tw.taps + (static_cast<size_t>(t) * 5u + tap_idx) * H,
                                     h_stage_res.data() + static_cast<size_t>(t) * H,
                                     static_cast<size_t>(H) * sizeof(float));
                    }
                    tw.q->wait();
                }
                ++tap_idx;
            }
        }

        if (compute_logits) {
            const int td = model.num_gpus - 1;
            sycl_rt::set_current_device(td);
            emit_target_logits(ws[td], T, logit_mode, false);
        }
    }

    void forward_target(const int32_t* token_ids, int T, int pos0, LogitMode logit_mode, bool capture_taps) {
        if (paged_batch_active) {
            std::string err;
            if (!forward_paged_tokens_slot(0, token_ids, T, pos0, logit_mode, capture_taps, err)) {
                throw std::runtime_error("forward_paged_tokens_slot failed: " + err);
            }
            return;
        }
        const int H = model.cfg.n_embd;
        // Wait for any prior queued chunk's H2D copy from h_emb before CPU overwrites h_emb!
        if (T > 1) ws[0].q->wait();
        model.dequant_embeddings_to_f32(token_ids, T, h_emb.get(), /*rms_norm=*/true);
        sycl_rt::set_current_device(0);
        ws[0].q->memcpy(ws[0].res, h_emb.get(), static_cast<size_t>(T) * static_cast<size_t>(H) * sizeof(float)).wait();
        for (int d = 0; d < model.num_gpus; ++d) {
            sycl_kernels::launch_set_int(*ws[d].q, ws[d].d_pos, pos0);
        }
        note_target_kv_write(pos0, T);
#if GLIMMER_SYCL_HAS_GRAPH
        if (T == 1 && model.num_gpus == 1 && !has_cpu_ffn && !use_bitplane_head &&
            !use_w2_kv5_global && !use_w3_kv4_global && !prof_ops_active && !capture_taps &&
            (logit_mode == LogitMode::LastRaw || logit_mode == LogitMode::LastGreedyArgmax) &&
            !graph_disabled && sycl_kernels::w3::has_feature(sycl_kernels::w3::kW3GraphT1)) {
            const int mode_id = static_cast<int>(logit_mode);
            try {
                if (!t1_graph_exec || t1_graph_mode != mode_id) {
                    namespace sg = sycl::ext::oneapi::experimental;
                    ws[0].q8_1_valid = false;
                    ws[0].q8_1_tiles_valid = false;
                    ws[0].w2_q8k_valid = false;
                    ws[0].x_f16_fmt = ActBufFormat::Invalid;
                    sg::command_graph<sg::graph_state::modifiable> g(ws[0].q->get_context(), ws[0].q->get_device());
                    recording_graph = true;
                    g.begin_recording(*ws[0].q);
                    forward_target_body(1, pos0, logit_mode, false);
                    g.end_recording(*ws[0].q);
                    recording_graph = false;
                    t1_graph_exec = std::make_unique<sg::command_graph<sg::graph_state::executable>>(g.finalize());
                    t1_graph_mode = mode_id;
                }
                ws[0].q->ext_oneapi_graph(*t1_graph_exec);
                ws[0].q8_1_valid = false;
                ws[0].q8_1_tiles_valid = false;
                ws[0].w2_q8k_valid = false;
                ws[0].x_f16_fmt = ActBufFormat::Invalid;
                return;
            } catch (const std::exception& ex) {
                recording_graph = false;
                t1_graph_exec.reset();
                graph_disabled = true;
                std::fprintf(stderr, "[glimmer] SYCL T=1 graph fallback to eager: %s\n", ex.what());
            }
        }
#endif
        forward_target_body(T, pos0, logit_mode, capture_taps);
    }

    void forward_target_embeddings(const float* emb_f32, int T, int pos0, LogitMode logit_mode, bool capture_taps) {
        if (paged_batch_active) {
            std::string err;
            if (!forward_paged_embeddings_slot(0, emb_f32, T, pos0, logit_mode, capture_taps, err)) {
                throw std::runtime_error("forward_paged_embeddings_slot failed: " + err);
            }
            return;
        }
        const int H = model.cfg.n_embd;
        sycl_rt::set_current_device(0);
        ws[0].q->memcpy(ws[0].res, emb_f32, static_cast<size_t>(T) * static_cast<size_t>(H) * sizeof(float));
        for (int d = 0; d < model.num_gpus; ++d) {
            sycl_kernels::launch_set_int(*ws[d].q, ws[d].d_pos, pos0);
        }
        note_target_kv_write(pos0, T);
#if GLIMMER_SYCL_HAS_GRAPH
        if (T == 1 && model.num_gpus == 1 && !has_cpu_ffn && !use_bitplane_head &&
            !use_w2_kv5_global && !use_w3_kv4_global && !prof_ops_active && !capture_taps &&
            (logit_mode == LogitMode::LastRaw || logit_mode == LogitMode::LastGreedyArgmax) &&
            !graph_disabled && sycl_kernels::w3::has_feature(sycl_kernels::w3::kW3GraphT1)) {
            const int mode_id = static_cast<int>(logit_mode);
            try {
                if (!t1_graph_exec || t1_graph_mode != mode_id) {
                    namespace sg = sycl::ext::oneapi::experimental;
                    ws[0].q8_1_valid = false;
                    ws[0].q8_1_tiles_valid = false;
                    ws[0].w2_q8k_valid = false;
                    ws[0].x_f16_fmt = ActBufFormat::Invalid;
                    sg::command_graph<sg::graph_state::modifiable> g(ws[0].q->get_context(), ws[0].q->get_device());
                    recording_graph = true;
                    g.begin_recording(*ws[0].q);
                    forward_target_body(1, pos0, logit_mode, false);
                    g.end_recording(*ws[0].q);
                    recording_graph = false;
                    t1_graph_exec = std::make_unique<sg::command_graph<sg::graph_state::executable>>(g.finalize());
                    t1_graph_mode = mode_id;
                }
                ws[0].q->ext_oneapi_graph(*t1_graph_exec);
                ws[0].q8_1_valid = false;
                ws[0].q8_1_tiles_valid = false;
                ws[0].w2_q8k_valid = false;
                ws[0].x_f16_fmt = ActBufFormat::Invalid;
                return;
            } catch (const std::exception& ex) {
                recording_graph = false;
                t1_graph_exec.reset();
                graph_disabled = true;
                std::fprintf(stderr, "[glimmer] SYCL T=1 graph fallback to eager: %s\n", ex.what());
            }
        }
#endif
        forward_target_body(T, pos0, logit_mode, capture_taps);
    }

    // ---- DFlash-2 Tap Ingest & Proposal ----
    void ingest_draft_taps(int T, int df_pos0) {
        if (!model.df_cfg.enabled || T <= 0) return;
        const auto& dc = model.df_cfg;
        auto& w = ws[model.draft_device];
        sycl_rt::set_current_device(model.draft_device);
        sycl_kernels::launch_set_int(*w.q, w.d_pos, df_pos0);
        note_draft_kv_write(df_pos0, T);

        project(w, model.df_fc, w.taps, w.df_ctx, T, false);
        sycl_kernels::launch_rmsnorm(*w.q, w.df_ctx, model.df_hidden_norm.d_ptr, w.df_ctx, T, dc.n_embd, dc.rms_eps);
        w.q8_1_valid = false;
        w.x_f16_fmt = ActBufFormat::Invalid;

        for (int l = 0; l < dc.n_layers; ++l) {
            const auto& dl = model.df_layers[static_cast<size_t>(l)];
            const GpuMatrix* dkv_mats[2] = {&dl.wk, &dl.wv};
            float* dkv_ys[2] = {w.k_buf, w.v_buf};
            if (!try_project_raw_jobs(w, w.df_ctx, T, l > 0, dkv_mats, dkv_ys, 2)) {
                project(w, dl.wk, w.df_ctx, w.k_buf, T, l > 0);
                project(w, dl.wv, w.df_ctx, w.v_buf, T, true);
            }
            sycl_kernels::launch_qk_norm_rope_kv(
                *w.q, KvCacheFmt::Fp16, nullptr, w.k_buf, w.v_buf, false,
                dl.q_norm.d_ptr, dl.k_norm.d_ptr, w.df_cache_k[static_cast<size_t>(l)], w.df_cache_v[static_cast<size_t>(l)],
                w.d_pos, T, dc.n_head, dc.n_kv, dc.head_dim,
                dc.rms_eps, dc.rope_base, true, draft_kv_ring_cap, /*interleaved_rope=*/false);
        }
    }

    std::vector<int32_t> draft_propose(int32_t anchor_id, int df_pos) {
        const auto& dc = model.df_cfg;
        const auto& cfg = model.cfg;
        const int M = dc.block_size; // 16
        const int H = dc.n_embd;
        const int I = dc.n_ff;
        const float attn_scale = 1.0f / std::sqrt(static_cast<float>(dc.head_dim));
        auto& w = ws[model.draft_device];
        sycl_rt::set_current_device(model.draft_device);

        // Anchor token embedding (raw unnormalized, matching CUDA!)
        model.dequant_embeddings_to_f32(&anchor_id, 1, h_emb.get(), /*rms_norm=*/false);
        w.q->memcpy(w.df_x, h_emb.get(), static_cast<size_t>(H) * sizeof(float));
        if (!model.selector_on_host) {
            h_df_anchor.get()[0] = anchor_id;
            w.q->memcpy(w.df_anchor, h_df_anchor.get(), sizeof(int32_t));
        }

        sycl_kernels::launch_set_int(*w.q, w.d_pos, df_pos);
        sycl_kernels::launch_set_int(*w.q, w.df_d_kv_len, df_pos + M);
        note_draft_kv_write(df_pos, M);

        auto run_draft_body = [&]() {
            sycl_kernels::launch_fill_mask_rows(*w.q, w.df_x, w.df_mask_emb, M, H);
            sycl_kernels::launch_rmsnorm(*w.q, w.df_x, model.df_layers[0].attn_norm.d_ptr, w.df_norm, M, H, dc.rms_eps);

            for (int l = 0; l < dc.n_layers; ++l) {
                const auto& dl = model.df_layers[static_cast<size_t>(l)];
                project(w, dl.attn_conv_proj, w.df_norm, w.df_delta, M, false);
                const bool qkv_raw_jobs = sycl_kernels::w3::has_feature(sycl_kernels::w3::kW3Gemm2Jobs) &&
                                          sycl_kernels::w3::supports_raw_qtype(dl.wq.qtype) &&
                                          dl.wk.qtype == dl.wq.qtype && dl.wv.qtype == dl.wq.qtype &&
                                          repacked_ptrs_.count(dl.wq.d_ptr) == 0 &&
                                          repacked_ptrs_.count(dl.wk.d_ptr) == 0 &&
                                          repacked_ptrs_.count(dl.wv.d_ptr) == 0 && ((H & 255) == 0);
                const bool qkv_quant = !qkv_raw_jobs && !is_float_qtype(dl.wq.qtype) && !is_float_qtype(dl.wk.qtype) &&
                                       !is_float_qtype(dl.wv.qtype) && ((H & 31) == 0);
                sycl_kernels::launch_dflash_conv_q8_1(
                    *w.q, w.df_norm, w.df_delta, dl.attn_conv_base.d_ptr,
                    qkv_quant ? nullptr : w.df_prep,
                    qkv_quant ? w.q8_1 : nullptr, M, H, 0);
                if (qkv_quant) { w.q8_1_valid = true; w.x_f16_fmt = ActBufFormat::Invalid; }

                const GpuMatrix* dqkv_mats[3] = {&dl.wq, &dl.wk, &dl.wv};
                float* dqkv_ys[3] = {w.q_buf, w.k_buf, w.v_buf};
                if (!qkv_raw_jobs || !try_project_raw_jobs(w, w.df_prep, M, false, dqkv_mats, dqkv_ys, 3)) {
                    project(w, dl.wq, w.df_prep, w.q_buf, M, qkv_quant);
                    project(w, dl.wk, w.df_prep, w.k_buf, M, true);
                    project(w, dl.wv, w.df_prep, w.v_buf, M, true);
                }

                sycl_kernels::launch_qk_norm_rope_kv(
                    *w.q, KvCacheFmt::Fp16, w.q_buf, w.k_buf, w.v_buf, false,
                    dl.q_norm.d_ptr, dl.k_norm.d_ptr, w.df_cache_k[static_cast<size_t>(l)], w.df_cache_v[static_cast<size_t>(l)],
                    w.d_pos, M, dc.n_head, dc.n_kv, dc.head_dim,
                    dc.rms_eps, dc.rope_base, true, draft_kv_ring_cap, /*interleaved_rope=*/false);

                sycl_kernels::launch_dflash_attention_fp16(
                    *w.q, w.q_buf, w.df_cache_k[static_cast<size_t>(l)], w.df_cache_v[static_cast<size_t>(l)],
                    w.attn_out, w.kv_part_o, w.kv_part_m, w.kv_part_l, w.df_d_kv_len,
                    M, dc.n_head, dc.n_kv, dc.head_dim, draft_sw_win, draft_kv_ring_cap, attn_scale, 8);

                project(w, dl.wo, w.attn_out, w.branch, M, false);
                sycl_kernels::launch_dflash_conv_add_rmsnorm_q8_1(
                    *w.q, w.df_x, w.branch, w.df_delta, dl.attn_conv_base.d_ptr,
                    dl.ffn_norm.d_ptr, w.df_norm, nullptr, M, H, 1, dc.rms_eps, 0);

                project(w, dl.ffn_conv_proj, w.df_norm, w.df_delta, M, false);
                const bool gu_quant = !is_float_qtype(dl.wffn_gate.qtype) && !is_float_qtype(dl.wffn_up.qtype) && ((H & 31) == 0);
                sycl_kernels::launch_dflash_conv_q8_1(
                    *w.q, w.df_norm, w.df_delta, dl.ffn_conv_base.d_ptr,
                    gu_quant ? nullptr : w.df_prep,
                    gu_quant ? w.q8_1 : nullptr, M, H, 0);
                if (gu_quant) { w.q8_1_valid = true; w.x_f16_fmt = ActBufFormat::Invalid; }

                project(w, dl.wffn_gate, w.df_prep, w.ffn_g, M, gu_quant);
                project(w, dl.wffn_up, w.df_prep, w.ffn_u, M, true);

                const bool dn_quant = !is_float_qtype(dl.wffn_down.qtype) && ((I & 31) == 0);
                if (dn_quant) {
                    sycl_kernels::launch_swiglu_quant_q8_1(*w.q, w.ffn_g, w.ffn_u, w.q8_1, M * I, false);
                    w.q8_1_valid = true;
                    w.x_f16_fmt = ActBufFormat::Invalid;
                } else {
                    sycl_kernels::launch_swiglu_inplace(*w.q, w.ffn_g, w.ffn_u, M * I);
                    w.q8_1_valid = false;
                    w.x_f16_fmt = ActBufFormat::Invalid;
                }
                project(w, dl.wffn_down, w.ffn_act, w.branch, M, dn_quant);

                const bool last_df = (l == dc.n_layers - 1);
                const float* next_nw = last_df ? model.df_output_norm.d_ptr : model.df_layers[static_cast<size_t>(l + 1)].attn_norm.d_ptr;
                const int norm_start = last_df ? 1 : 0;
                const bool lm_q8 = last_df && !is_float_qtype(model.output_weight_draft.qtype) && ((H & 31) == 0);
                sycl_kernels::launch_dflash_conv_add_rmsnorm_q8_1(
                    *w.q, w.df_x, w.branch, w.df_delta, dl.ffn_conv_base.d_ptr,
                    next_nw, w.df_norm, lm_q8 ? w.q8_1 : nullptr, M, H, 1, dc.rms_eps, norm_start);
                if (lm_q8) { w.q8_1_valid = true; w.x_f16_fmt = ActBufFormat::Invalid; }
            }

            const bool reuse_lm_q8 = !is_float_qtype(model.output_weight_draft.qtype) && ((H & 31) == 0);
            project(w, model.output_weight_draft, w.df_norm, w.logits, 15, reuse_lm_q8);
            sycl_kernels::launch_logits_epilogue_topk16(
                *w.q, w.logits, w.topk_part, w.topk_part_cnt, w.df_cands, w.df_cand_cnt,
                15, cfg.vocab_size, dc.logit_scale, dc.logit_softcap);

            project(w, model.df_sel_hidden, w.df_norm, w.df_gate, 15, reuse_lm_q8);

            if (!model.selector_on_host || !host_selector.ready()) {
                sycl_kernels::launch_dflash_selector_chain15(
                    *w.q, static_cast<const uint16_t*>(model.df_sel_pred.d_ptr),
                    static_cast<const uint16_t*>(model.df_sel_succ.d_ptr),
                    w.df_cands, w.df_gate, w.df_ids, w.df_cand_q, w.df_anchor,
                    dc.selector_rank, cfg.vocab_size, w.df_cand_cnt);
            }
        };

        bool ran_graph = false;
#if GLIMMER_SYCL_HAS_GRAPH
        if (!prof_ops_active && !graph_disabled &&
            sycl_kernels::w3::has_feature(sycl_kernels::w3::kW3GraphDraft)) {
            try {
                if (!df_graph_exec) {
                    namespace sg = sycl::ext::oneapi::experimental;
                    w.q8_1_valid = false;
                    w.q8_1_tiles_valid = false;
                    w.w2_q8k_valid = false;
                    w.x_f16_fmt = ActBufFormat::Invalid;
                    sg::command_graph<sg::graph_state::modifiable> g(w.q->get_context(), w.q->get_device());
                    g.begin_recording(*w.q);
                    run_draft_body();
                    g.end_recording(*w.q);
                    df_graph_exec = std::make_unique<sg::command_graph<sg::graph_state::executable>>(g.finalize());
                }
                w.q->ext_oneapi_graph(*df_graph_exec);
                w.q8_1_valid = false;
                w.q8_1_tiles_valid = false;
                w.w2_q8k_valid = false;
                w.x_f16_fmt = ActBufFormat::Invalid;
                ran_graph = true;
            } catch (const std::exception& ex) {
                df_graph_exec.reset();
                graph_disabled = true;
                std::fprintf(stderr, "[glimmer] SYCL DFlash graph fallback to eager: %s\n", ex.what());
            }
        }
#endif
        if (!ran_graph) {
            run_draft_body();
        }

        if (model.selector_on_host && host_selector.ready()) {
            w.q->memcpy(h_df_cands.get(), w.df_cands, 15u * 16u * sizeof(DraftCand));
            w.q->memcpy(h_df_cand_cnt.get(), w.df_cand_cnt, 15u * sizeof(uint8_t));
            w.q->memcpy(h_df_gate.get(), w.df_gate, 15u * static_cast<size_t>(dc.selector_rank) * sizeof(float));
            w.q->wait();
            host_selector.select_chain15(
                h_df_cands.get(), h_df_gate.get(),
                h_df_ids_sel.get(), h_df_cand_q_sel.get(),
                anchor_id, h_df_cand_cnt.get());
            return std::vector<int32_t>(h_df_ids_sel.get(), h_df_ids_sel.get() + M);
        }

        w.q->memcpy(h_out_ids.get(), w.df_ids, static_cast<size_t>(M) * sizeof(int32_t)).wait();
        return std::vector<int32_t>(h_out_ids.get(), h_out_ids.get() + M);
    }

    // ---- Penalties & Token Readout Helpers ----
    static void validate_penalties(const SampleOptions& opts) {
        if (!std::isfinite(opts.penalty_repeat) || opts.penalty_repeat <= 0.0f ||
            !std::isfinite(opts.penalty_freq) || !std::isfinite(opts.penalty_present)) {
            throw std::invalid_argument("Invalid penalty parameter");
        }
    }

    void ensure_pen_buf(int td, size_t need) {
        if (need <= pen_cap) return;
        const size_t new_cap = std::max(need, pen_cap == 0 ? 1024u : pen_cap * 2u);
        auto& q = *ws[td].q;
        q.wait();
        if (d_pen_rows) sycl::free(d_pen_rows, q);
        if (d_pen_ids)  sycl::free(d_pen_ids,  q);
        if (d_pen_cnts) sycl::free(d_pen_cnts, q);
        d_pen_rows = sycl::malloc_device<int32_t>(new_cap, q);
        d_pen_ids  = sycl::malloc_device<int32_t>(new_cap, q);
        d_pen_cnts = sycl::malloc_device<int32_t>(new_cap, q);
        pen_cap = new_cap;
    }

    void apply_penalties_gpu(int base_row, int n_rows, const std::vector<int32_t>& hist,
                             const int32_t* extra_draft, const SampleOptions& opts) {
        if (!opts.penalties_active() || n_rows <= 0) return;
        validate_penalties(opts);
        const int vocab = model.cfg.vocab_size;
        const int last_n = opts.penalty_last_n;
        auto elem_at = [&](size_t idx) -> int32_t {
            return (idx < hist.size()) ? hist[idx] : extra_draft[1 + (idx - hist.size())];
        };
        size_t win_start = (last_n < 0 || static_cast<size_t>(last_n) >= hist.size()) ? 0 : (hist.size() - static_cast<size_t>(last_n));
        size_t win_end = hist.size();
        std::unordered_map<int32_t, int32_t> counts;
        for (size_t i = win_start; i < win_end; ++i) {
            const int32_t id = elem_at(i);
            if (id >= 0 && id < vocab) ++counts[id];
        }
        h_pen_rows.clear();
        h_pen_ids.clear();
        h_pen_cnts.clear();
        for (int r = 0; r < n_rows; ++r) {
            if (r > 0 && extra_draft != nullptr) {
                const int32_t push_id = elem_at(win_end++);
                if (push_id >= 0 && push_id < vocab) ++counts[push_id];
                if (last_n >= 0 && (win_end - win_start) > static_cast<size_t>(last_n)) {
                    const int32_t pop_id = elem_at(win_start++);
                    if (pop_id >= 0 && pop_id < vocab) {
                        auto it = counts.find(pop_id);
                        if (it != counts.end() && --it->second <= 0) counts.erase(it);
                    }
                }
            }
            for (const auto& kv : counts) {
                h_pen_rows.push_back(base_row + r);
                h_pen_ids.push_back(kv.first);
                h_pen_cnts.push_back(kv.second);
            }
        }
        if (h_pen_ids.empty()) return;
        const int td = model.num_gpus - 1;
        auto& w = ws[td];
        ensure_pen_buf(td, h_pen_ids.size());
        const size_t bytes = h_pen_ids.size() * sizeof(int32_t);
        w.q->memcpy(d_pen_rows, h_pen_rows.data(), bytes);
        w.q->memcpy(d_pen_ids, h_pen_ids.data(), bytes);
        w.q->memcpy(d_pen_cnts, h_pen_cnts.data(), bytes);
        sycl_kernels::launch_apply_penalties_sparse(
            *w.q, w.logits, vocab, d_pen_rows, d_pen_ids, d_pen_cnts,
            static_cast<int>(h_pen_ids.size()), opts.penalty_repeat, opts.penalty_freq, opts.penalty_present);
    }

    int32_t read_argmax_one() {
        const int td = model.num_gpus - 1;
        ws[td].q->memcpy(h_out_ids.get(), ws[td].argmax_ids, sizeof(int32_t)).wait();
        return h_out_ids.get()[0];
    }

    std::vector<int32_t> read_argmax_ids(int count) {
        const int td = model.num_gpus - 1;
        ws[td].q->memcpy(h_out_ids.get(), ws[td].argmax_ids, static_cast<size_t>(count) * sizeof(int32_t)).wait();
        return std::vector<int32_t>(h_out_ids.get(), h_out_ids.get() + count);
    }

    int32_t next_token(int row_idx, const SampleOptions& opts, std::mt19937_64& rng) {
        const int td = model.num_gpus - 1;
        auto& w = ws[td];
        const int vocab = model.cfg.vocab_size;
        if (opts.temperature <= 0.0f) {
            sycl_kernels::launch_argmax_plain(
                *w.q, w.logits + static_cast<size_t>(row_idx) * static_cast<size_t>(vocab),
                w.topk_part, w.argmax_ids, 1, vocab);
            return read_argmax_one();
        }
        w.q->memcpy(h_logits.data(), w.logits + static_cast<size_t>(row_idx) * static_cast<size_t>(vocab),
                    static_cast<size_t>(vocab) * sizeof(float)).wait();
        return sample_from_logits(h_logits.data(), vocab, opts, rng);
    }

    std::vector<int32_t> verify_tokens_greedy(int count) {
        const int td = model.num_gpus - 1;
        auto& w = ws[td];
        sycl_kernels::launch_argmax_plain(*w.q, w.logits, w.topk_part, w.argmax_ids, count, model.cfg.vocab_size);
        return read_argmax_ids(count);
    }

    // Lossless Leviathan rejection sampling on host for temperature > 0 speculative verification.
    std::vector<int32_t> verify_tokens_sampled(int W, const int32_t* draft_ids, bool from_suffix,
                                               const SampleOptions& opts, std::mt19937_64& rng,
                                               int& out_accepted) {
        const int td = model.num_gpus - 1;
        auto& tw = ws[td];
        const int vocab = model.cfg.vocab_size;
        std::vector<int32_t> out(static_cast<size_t>(W), 0);

        std::vector<DraftCand> cands;
        std::vector<float> cand_q;
        if (!from_suffix && model.df_cfg.enabled) {
            if (model.selector_on_host && host_selector.ready()) {
                cands.assign(h_df_cands.get(), h_df_cands.get() + 15u * 16u);
                cand_q.assign(h_df_cand_q_sel.get(), h_df_cand_q_sel.get() + 15u * 16u);
            } else {
                cands.resize(15u * 16u);
                cand_q.resize(15u * 16u);
                auto& dw = ws[model.draft_device];
                dw.q->memcpy(cands.data(), dw.df_cands, cands.size() * sizeof(DraftCand));
                dw.q->memcpy(cand_q.data(), dw.df_cand_q, cand_q.size() * sizeof(float));
                dw.q->wait();
            }
        }

        std::vector<float> p_probs;
        std::uniform_real_distribution<double> u01(0.0, 1.0);
        out_accepted = 0;
        for (int i = 0; i < W; ++i) {
            tw.q->memcpy(h_logits.data(), tw.logits + static_cast<size_t>(i) * static_cast<size_t>(vocab),
                         static_cast<size_t>(vocab) * sizeof(float)).wait();
            if (i == W - 1) {
                out[static_cast<size_t>(i)] = sample_from_logits(h_logits.data(), vocab, opts, rng);
                break;
            }
            compute_filtered_probs(h_logits.data(), vocab, opts, p_probs);
            const int32_t dtok = draft_ids[i + 1];
            float q_val = 1.0f;
            if (!from_suffix && i < 15 && !cands.empty()) {
                q_val = 0.0f;
                for (int c = 0; c < 16; ++c) {
                    if (cands[static_cast<size_t>(i * 16 + c)].id == dtok) {
                        q_val = std::max(q_val, cand_q[static_cast<size_t>(i * 16 + c)]);
                    }
                }
            }
            const float p_val = (dtok >= 0 && dtok < vocab) ? p_probs[static_cast<size_t>(dtok)] : 0.0f;
            const double acc_prob = (q_val > 0.0f) ? std::min(1.0, static_cast<double>(p_val) / static_cast<double>(q_val)) : 0.0;
            if (u01(rng) < acc_prob) {
                out[static_cast<size_t>(i)] = dtok;
                ++out_accepted;
            } else {
                // Sample from residual max(0, p - q)
                double res_sum = 0.0;
                std::vector<float> resid = p_probs;
                if (!from_suffix && i < 15 && !cands.empty()) {
                    for (int c = 0; c < 16; ++c) {
                        const int32_t cid = cands[static_cast<size_t>(i * 16 + c)].id;
                        if (cid >= 0 && cid < vocab) {
                            resid[static_cast<size_t>(cid)] = std::max(0.0f, resid[static_cast<size_t>(cid)] - cand_q[static_cast<size_t>(i * 16 + c)]);
                        }
                    }
                } else if (from_suffix && dtok >= 0 && dtok < vocab) {
                    // Deterministic suffix draft has q(dtok)=1, so residual max(0, p - q) zeroes dtok.
                    resid[static_cast<size_t>(dtok)] = 0.0f;
                }
                for (float v : resid) res_sum += v;
                if (res_sum > 1e-12) {
                    const double r = u01(rng) * res_sum;
                    double acc = 0.0;
                    int32_t chosen = 0;
                    for (int v = 0; v < vocab; ++v) {
                        acc += resid[static_cast<size_t>(v)];
                        if (acc >= r) { chosen = v; break; }
                    }
                    out[static_cast<size_t>(i)] = chosen;
                } else {
                    out[static_cast<size_t>(i)] = sample_from_logits(h_logits.data(), vocab, opts, rng);
                }
                break;
            }
        }
        return out;
    }

    // ---- Paged Multi-Request Continuous Batching (C1..C64, 1 or 2 GPUs) ----
    void wait_all_devices() {
        for (int d = 0; d < model.num_gpus; ++d) ws[d].q->wait();
    }

    void exec_cow_copies(const std::vector<KvCowCopy>& copies) {
        if (copies.empty()) return;
        const size_t page_bytes = 64u * kv_row_bytes_for_mode(global_kv_mode, model.cfg.n_kv, model.cfg.head_dim);
        for (const auto& c : copies) {
            const size_t src_off = static_cast<size_t>(c.src) * page_bytes;
            const size_t dst_off = static_cast<size_t>(c.dst) * page_bytes;
            for (int l = 0; l < model.cfg.n_layers; ++l) {
                const int g = global_layer_idx[static_cast<size_t>(l)];
                if (g < 0) continue;
                auto& w = ws[model.layers[l].device];
                auto* pk = static_cast<uint8_t*>(w.paged_global_k[static_cast<size_t>(g)]);
                auto* pv = static_cast<uint8_t*>(w.paged_global_v[static_cast<size_t>(g)]);
                w.q->memcpy(pk + dst_off, pk + src_off, page_bytes);
                w.q->memcpy(pv + dst_off, pv + src_off, page_bytes);
            }
        }
    }

    void upload_slot_page_table_range(int slot, int64_t lo, int64_t hi) {
        if (lo > hi || hi < 0) return;
        const int32_t* src = kv_pool.slot_pt(slot) + lo;
        const size_t bytes = static_cast<size_t>(hi - lo + 1) * sizeof(int32_t);
        for (int d = 0; d < model.num_gpus; ++d) {
            auto& w = ws[d];
            int32_t* dst = w.d_page_tables + static_cast<size_t>(slot) * static_cast<size_t>(max_pages_per_slot) + lo;
            w.q->memcpy(dst, src, bytes);
        }
    }

    bool prepare_slot_pages(int slot, int64_t pos0, int64_t n_tokens, std::string& err) {
        KvPrepareResult prep = kv_pool.prepare_write(slot, pos0, n_tokens, batch_fence);
        if (!prep.ok) {
            wait_all_devices();
            kv_pool.complete_release(batch_fence);
            const int64_t need = kv_pool.estimate_write_pages(slot, pos0, n_tokens);
            if (need > 0) kv_pool.evict_idle_cached(need, 0);
            prep = kv_pool.prepare_write(slot, pos0, n_tokens, batch_fence);
            if (!prep.ok) { err = prep.err; return false; }
        }
        exec_cow_copies(prep.cow_copies);
        upload_slot_page_table_range(slot, prep.dirty_lo, prep.dirty_hi);
        return true;
    }

    void copy_slot_swa_prefix(int from_slot, int to_slot, int n_tokens) {
        if (from_slot == to_slot || n_tokens <= 0) return;
        const auto& cfg = model.cfg;
        const size_t swa_rb = kv_row_bytes_for_mode(swa_kv_mode, cfg.n_kv, cfg.head_dim);
        const size_t slot_stride = static_cast<size_t>(batch_swa_cap) * swa_rb;
        const size_t copy_bytes = static_cast<size_t>(std::min(n_tokens, batch_swa_cap)) * swa_rb;
        for (int l = 0; l < cfg.n_layers; ++l) {
            if (cfg.sw_pattern[l] == 0) continue;
            auto& w = ws[model.layers[l].device];
            auto* pk = static_cast<uint8_t*>(w.batch_swa_k[static_cast<size_t>(l)]);
            auto* pv = static_cast<uint8_t*>(w.batch_swa_v[static_cast<size_t>(l)]);
            w.q->memcpy(pk + static_cast<size_t>(to_slot) * slot_stride,
                        pk + static_cast<size_t>(from_slot) * slot_stride, copy_bytes);
            w.q->memcpy(pv + static_cast<size_t>(to_slot) * slot_stride,
                        pv + static_cast<size_t>(from_slot) * slot_stride, copy_bytes);
        }
    }

    void forward_paged_layers(int l_begin, int l_end, int B, bool use_prefill_slot_bufs,
                              LogitMode logit_mode, bool capture_taps, int& tap_idx,
                              bool do_cross_handoff, float* pipe_tap_host_dst = nullptr) {
        const auto& cfg = model.cfg;
        const int H = cfg.n_embd;
        const int kv_dim = cfg.n_kv * cfg.head_dim;
        const float attn_scale = 1.0f / std::sqrt(static_cast<float>(cfg.head_dim));
        const bool compute_logits = (logit_mode != LogitMode::None);

        for (int l = l_begin; l < l_end; ++l) {
            const auto& lw = model.layers[l];
            const int d = lw.device;
            auto& w = ws[d];

            if (do_cross_handoff && model.num_gpus == 2 && l == model.split_layer) {
                const size_t bytes = static_cast<size_t>(B) * static_cast<size_t>(H) * sizeof(float);
                ws[0].q->memcpy(h_stage_res.data(), ws[0].res, bytes).wait();
                sycl_rt::set_current_device(1);
                ws[1].q->memcpy(ws[1].res, h_stage_res.data(), bytes);
                if (will_use_q8_1_proj(lw.wq, B)) {
                    sycl_kernels::launch_rmsnorm_q8_1(
                        *ws[1].q, ws[1].res, lw.attn_norm.d_ptr, ws[1].x_norm, ws[1].q8_1, B, H, cfg.rms_eps);
                    ws[1].q8_1_valid = true;
                    ws[1].x_f16_fmt = ActBufFormat::Invalid;
                } else {
                    sycl_kernels::launch_rmsnorm(
                        *ws[1].q, ws[1].res, lw.attn_norm.d_ptr, ws[1].x_norm, B, H, cfg.rms_eps);
                    ws[1].q8_1_valid = false;
                    ws[1].x_f16_fmt = ActBufFormat::Invalid;
                }
            } else {
                sycl_rt::set_current_device(d);
            }

            const int32_t* d_sids = use_prefill_slot_bufs ? w.d_prefill_slot_ids : w.d_slot_ids;
            const int32_t* d_spos = use_prefill_slot_bufs ? w.d_prefill_slot_pos : w.d_slot_pos;
            const bool is_local = (cfg.sw_pattern[l] != 0);
            const int g_idx = global_layer_idx[static_cast<size_t>(l)];
            const KvCacheFmt lfmt = is_local ? swa_kv_fmt : global_kv_fmt;
            void* ck = is_local ? w.batch_swa_k[static_cast<size_t>(l)] : w.paged_global_k[static_cast<size_t>(g_idx)];
            void* cv = is_local ? w.batch_swa_v[static_cast<size_t>(l)] : w.paged_global_v[static_cast<size_t>(g_idx)];
            const int sw_win = is_local ? target_sw_win : 0;
            const int swa_cap = is_local ? batch_swa_cap : 0;
            const bool kv_stacked = (lw.wkv.d_ptr != nullptr && lw.wkv.n_out == 2 * kv_dim && lw.wkv.n_out <= 1024);

            const bool last_layer = (l == cfg.n_layers - 1);
            const bool is_tap_layer = capture_taps && model.df_cfg.enabled &&
                                      tap_idx < static_cast<int>(model.df_cfg.target_layers.size()) &&
                                      (l + 1) == model.df_cfg.target_layers[tap_idx];

            if (last_layer && !compute_logits && !is_tap_layer) {
                const bool reuse_q8 = w.q8_1_valid;
                const float* kv_buf = w.k_buf;
                if (kv_stacked) {
                    project(w, lw.wkv, w.x_norm, w.k_buf, B, reuse_q8);
                } else {
                    project(w, lw.wk, w.x_norm, w.k_buf, B, reuse_q8);
                    project(w, lw.wv, w.x_norm, w.v_buf, B, true);
                    sycl_kernels::launch_interleave_kv_rows(*w.q, w.k_buf, w.v_buf, w.attn_out, B, kv_dim);
                    kv_buf = w.attn_out;
                }
                sycl_kernels::launch_qk_norm_rope_kv_paged(
                    *w.q, lfmt, nullptr, kv_buf, lw.q_norm.d_ptr, lw.k_norm.d_ptr,
                    ck, cv, d_sids, d_spos, w.d_page_tables, max_pages_per_slot, 64,
                    B, cfg.n_head, cfg.n_kv, cfg.head_dim, cfg.rms_eps, cfg.rope_base, is_local, swa_cap);
                break;
            }

            const bool reuse_q8 = w.q8_1_valid;
            const float* kv_buf = w.k_buf;
            if (kv_stacked) {
                project(w, lw.wq, w.x_norm, w.q_buf, B, reuse_q8);
                project(w, lw.wkv, w.x_norm, w.k_buf, B, true);
                project(w, lw.wgate, w.x_norm, w.attn_gate, B, true);
            } else {
                project(w, lw.wq, w.x_norm, w.q_buf, B, reuse_q8);
                project(w, lw.wk, w.x_norm, w.k_buf, B, true);
                project(w, lw.wv, w.x_norm, w.v_buf, B, true);
                project(w, lw.wgate, w.x_norm, w.attn_gate, B, true);
                sycl_kernels::launch_interleave_kv_rows(*w.q, w.k_buf, w.v_buf, w.attn_out, B, kv_dim);
                kv_buf = w.attn_out;
            }

            sycl_kernels::launch_qk_norm_rope_kv_paged(
                *w.q, lfmt, w.q_buf, kv_buf, lw.q_norm.d_ptr, lw.k_norm.d_ptr,
                ck, cv, d_sids, d_spos, w.d_page_tables, max_pages_per_slot, 64,
                B, cfg.n_head, cfg.n_kv, cfg.head_dim, cfg.rms_eps, cfg.rope_base, is_local, swa_cap);

            const int q_dim = cfg.n_head * cfg.head_dim;
            const bool can_fuse_wo = ((q_dim & 31) == 0) && will_use_q8_1_proj(lw.wo, B);
            sycl_kernels::launch_gqa_paged_batched_decode(
                *w.q, lfmt, w.q_buf, ck, cv, w.attn_gate, w.attn_out,
                d_sids, d_spos, w.d_page_tables, max_pages_per_slot, 64,
                B, cfg.n_head, cfg.n_kv, cfg.head_dim, sw_win, swa_cap, attn_scale,
                can_fuse_wo ? w.q8_1 : nullptr);
            if (can_fuse_wo) {
                w.q8_1_valid = true;
                w.x_f16_fmt = ActBufFormat::Invalid;
            } else {
                w.q8_1_valid = false;
                w.x_f16_fmt = ActBufFormat::Invalid;
            }

            project(w, lw.wo, w.attn_out, w.branch, B, can_fuse_wo);

            const bool ffn_in_q8 = !lw.host_ffn.active() && will_use_q8_1_proj(lw.wffn_gate, B);
            if (ffn_in_q8) {
                sycl_kernels::launch_residual_rmsnorm_q8_1(
                    *w.q, w.res, w.branch, lw.post_attn_norm.d_ptr, lw.ffn_norm.d_ptr, w.x_norm, w.q8_1,
                    B, H, cfg.post_norm_eps, cfg.rms_eps);
                w.q8_1_valid = true;
                w.x_f16_fmt = ActBufFormat::Invalid;
            } else {
                sycl_kernels::launch_residual_rmsnorm(
                    *w.q, w.res, w.branch, lw.post_attn_norm.d_ptr, lw.ffn_norm.d_ptr, w.x_norm,
                    B, H, cfg.post_norm_eps, cfg.rms_eps);
                w.q8_1_valid = false;
                w.x_f16_fmt = ActBufFormat::Invalid;
            }

            const bool cross = (model.num_gpus == 2 && l + 1 == model.split_layer);
            const float* next_w = last_layer ? model.output_norm.d_ptr
                                             : (cross ? lw.post_ffw_norm.d_ptr : model.layers[l + 1].attn_norm.d_ptr);
            const bool emit_next_q8 = last_layer ? next_lm_wants_q8_1(B, logit_mode)
                                                 : (!cross && will_use_q8_1_proj(model.layers[l + 1].wq, B));
            run_ffn_and_post_norm(w, l, lw, B, next_w, emit_next_q8);

            if (is_tap_layer) {
                auto& tw = ws[model.draft_device];
                if (d == model.draft_device) {
                    sycl_kernels::launch_copy_tap_2d(*w.q, tw.taps, tap_idx, w.res, B, H);
                } else if (pipe_tap_host_dst != nullptr) {
                    const size_t bytes = static_cast<size_t>(B) * static_cast<size_t>(H) * sizeof(float);
                    w.q->memcpy(pipe_tap_host_dst + static_cast<size_t>(tap_idx) * static_cast<size_t>(kMaxChunk) * static_cast<size_t>(H),
                                w.res, bytes);
                } else {
                    const size_t bytes = static_cast<size_t>(B) * static_cast<size_t>(H) * sizeof(float);
                    w.q->memcpy(h_stage_res.data(), w.res, bytes).wait();
                    for (int t = 0; t < B; ++t) {
                        tw.q->memcpy(tw.taps + (static_cast<size_t>(t) * 5u + tap_idx) * H,
                                     h_stage_res.data() + static_cast<size_t>(t) * H,
                                     static_cast<size_t>(H) * sizeof(float));
                    }
                    tw.q->wait();
                }
                ++tap_idx;
            }
        }
    }

    void forward_paged_body(int B, bool use_prefill_slot_bufs,
                            LogitMode logit_mode, bool capture_taps, bool is_batched_decode) {
        const auto& cfg = model.cfg;
        const int H = cfg.n_embd;
        const bool compute_logits = (logit_mode != LogitMode::None);

        sycl_rt::set_current_device(0);
        if (will_use_q8_1_proj(model.layers[0].wq, B)) {
            sycl_kernels::launch_rmsnorm_q8_1(*ws[0].q, ws[0].res, model.layers[0].attn_norm.d_ptr, ws[0].x_norm, ws[0].q8_1, B, H, cfg.rms_eps);
            ws[0].q8_1_valid = true;
            ws[0].x_f16_fmt = ActBufFormat::Invalid;
        } else {
            sycl_kernels::launch_rmsnorm(*ws[0].q, ws[0].res, model.layers[0].attn_norm.d_ptr, ws[0].x_norm, B, H, cfg.rms_eps);
            ws[0].q8_1_valid = false;
            ws[0].x_f16_fmt = ActBufFormat::Invalid;
        }

        int tap_idx = 0;
        forward_paged_layers(0, cfg.n_layers, B, use_prefill_slot_bufs, logit_mode, capture_taps, tap_idx, true);

        if (compute_logits) {
            const int td = model.num_gpus - 1;
            sycl_rt::set_current_device(td);
            emit_target_logits(ws[td], B, logit_mode, is_batched_decode);
        }
    }

    bool prefill_paged_pipelined_2gpu(
        int slot, const int32_t* prompt_ids, int off_begin, int off_end, std::string& err,
        int pos_delta = 0, bool use_dflash = false, int tap_start_pos = 0,
        const std::function<bool(int done, int total, double elapsed_ms)>* on_prefill = nullptr,
        double t_setup_done = 0.0, int n_prompt_total = 0, bool* out_cancelled = nullptr) {
        if (out_cancelled) *out_cancelled = false;
        const int total = off_end - off_begin;
        if (total <= 0) return true;
        // Allocate all pages and upload page tables to both GPUs once before pipelining.
        if (!prepare_slot_pages(slot, off_begin + pos_delta, total, err)) return false;

        const auto& cfg = model.cfg;
        const int H = cfg.n_embd;
        const int split = model.split_layer;
        const bool dflash_on_g1 = use_dflash && model.df_cfg.enabled && (model.draft_device == 1);

        struct Chunk { int off; int len; int pos; bool taps; int g0_taps; };
        std::vector<Chunk> chunks;
        for (int off = off_begin; off < off_end; off += batch_prefill_chunk) {
            const int len = std::min(batch_prefill_chunk, off_end - off);
            const int pos = off + pos_delta;
            const bool need_taps = dflash_on_g1 && (pos + len > tap_start_pos);
            if (use_dflash && !need_taps) {
                draft_kv_valid_from = std::max(draft_kv_valid_from, static_cast<int64_t>(pos) + len);
            }
            chunks.push_back({off, len, pos, need_taps, 0});
        }
        const int n_chunks = static_cast<int>(chunks.size());

        auto launch_stage0 = [&](int c) -> sycl::event {
            auto& ch = chunks[static_cast<size_t>(c)];
            const int off = ch.off;
            const int T   = ch.len;
            const int buf = c & 1;
            model.dequant_embeddings_to_f32(prompt_ids + off, T, h_emb.get(), true);
            for (int i = 0; i < T; ++i) {
                h_pipe_slot_ids[buf][static_cast<size_t>(i)] = slot;
                h_pipe_slot_pos[buf][static_cast<size_t>(i)] = ch.pos + i;
            }
            sycl_rt::set_current_device(0);
            ws[0].q->memcpy(ws[0].d_prefill_slot_ids, h_pipe_slot_ids[buf].data(), static_cast<size_t>(T) * sizeof(int32_t));
            ws[0].q->memcpy(ws[0].d_prefill_slot_pos, h_pipe_slot_pos[buf].data(), static_cast<size_t>(T) * sizeof(int32_t));
            ws[0].q->memcpy(ws[0].res, h_emb.get(), static_cast<size_t>(T) * static_cast<size_t>(H) * sizeof(float));
            if (will_use_q8_1_proj(model.layers[0].wq, T)) {
                sycl_kernels::launch_rmsnorm_q8_1(*ws[0].q, ws[0].res, model.layers[0].attn_norm.d_ptr, ws[0].x_norm, ws[0].q8_1, T, H, cfg.rms_eps);
                ws[0].q8_1_valid = true;
                ws[0].x_f16_fmt = ActBufFormat::Invalid;
            } else {
                sycl_kernels::launch_rmsnorm(*ws[0].q, ws[0].res, model.layers[0].attn_norm.d_ptr, ws[0].x_norm, T, H, cfg.rms_eps);
                ws[0].q8_1_valid = false;
                ws[0].x_f16_fmt = ActBufFormat::Invalid;
            }
            int tap_idx = 0;
            float* tap_dst = ch.taps ? h_stage_taps_pipe[buf].data() : nullptr;
            forward_paged_layers(0, split, T, /*use_prefill_slot_bufs=*/true, LogitMode::None, ch.taps, tap_idx, false, tap_dst);
            ch.g0_taps = tap_idx;
            return ws[0].q->memcpy(h_stage_res_pipe[buf].data(), ws[0].res,
                                   static_cast<size_t>(T) * static_cast<size_t>(H) * sizeof(float));
        };

        wait_all_devices();
        sycl::event ev_d2h = launch_stage0(0);
        sycl::event ev_g1_done;
        bool has_g1 = false;

        for (int c = 0; c < n_chunks; ++c) {
            const auto& ch = chunks[static_cast<size_t>(c)];
            const int T   = ch.len;
            const int buf = c & 1;

            // Wait for GPU 0 to finish stage 0 + D2H for chunk c.
            ev_d2h.wait();
            // Wait for GPU 1 to finish chunk c - 1 before overwriting GPU 1's inputs.
            if (has_g1) {
                ev_g1_done.wait();
                if (on_prefill && *on_prefill) {
                    const auto& prev = chunks[static_cast<size_t>(c - 1)];
                    if (!(*on_prefill)(prev.off + prev.len, n_prompt_total, (now_sec() - t_setup_done) * 1000.0)) {
                        if (out_cancelled) *out_cancelled = true;
                        return true;
                    }
                }
            }

            // Enqueue GPU 1 stage 1 for chunk c.
            sycl_rt::set_current_device(1);
            ws[1].q->memcpy(ws[1].d_prefill_slot_ids, h_pipe_slot_ids[buf].data(), static_cast<size_t>(T) * sizeof(int32_t));
            ws[1].q->memcpy(ws[1].d_prefill_slot_pos, h_pipe_slot_pos[buf].data(), static_cast<size_t>(T) * sizeof(int32_t));
            if (ch.taps && ch.g0_taps > 0) {
                const size_t tap_bytes = static_cast<size_t>(T) * static_cast<size_t>(H) * sizeof(float);
                for (int ti = 0; ti < ch.g0_taps; ++ti) {
                    const float* src_tap = h_stage_taps_pipe[buf].data() +
                                           static_cast<size_t>(ti) * static_cast<size_t>(kMaxChunk) * static_cast<size_t>(H);
                    ws[1].q->memcpy(ws[1].branch, src_tap, tap_bytes);
                    sycl_kernels::launch_copy_tap_2d(*ws[1].q, ws[1].taps, ti, ws[1].branch, T, H);
                }
            }
            ws[1].q->memcpy(ws[1].res, h_stage_res_pipe[buf].data(),
                            static_cast<size_t>(T) * static_cast<size_t>(H) * sizeof(float));
            const auto& lw_split = model.layers[split];
            if (will_use_q8_1_proj(lw_split.wq, T)) {
                sycl_kernels::launch_rmsnorm_q8_1(*ws[1].q, ws[1].res, lw_split.attn_norm.d_ptr, ws[1].x_norm, ws[1].q8_1, T, H, cfg.rms_eps);
                ws[1].q8_1_valid = true;
                ws[1].x_f16_fmt = ActBufFormat::Invalid;
            } else {
                sycl_kernels::launch_rmsnorm(*ws[1].q, ws[1].res, lw_split.attn_norm.d_ptr, ws[1].x_norm, T, H, cfg.rms_eps);
                ws[1].q8_1_valid = false;
                ws[1].x_f16_fmt = ActBufFormat::Invalid;
            }
            int tap_idx = ch.g0_taps;
            forward_paged_layers(split, cfg.n_layers, T, /*use_prefill_slot_bufs=*/true, LogitMode::None, ch.taps, tap_idx, false);
            if (ch.taps) {
                ingest_draft_taps(T, ch.pos);
            }
            ev_g1_done = ws[1].q->ext_oneapi_submit_barrier();
            has_g1 = true;

            // Overlap: while GPU 1 executes chunk c, kick off GPU 0 on chunk c + 1.
            if (c + 1 < n_chunks) {
                ev_d2h = launch_stage0(c + 1);
            }
        }
        if (has_g1) {
            ev_g1_done.wait();
            if (on_prefill && *on_prefill) {
                const auto& last = chunks.back();
                if (!(*on_prefill)(last.off + last.len, n_prompt_total, (now_sec() - t_setup_done) * 1000.0)) {
                    if (out_cancelled) *out_cancelled = true;
                    return true;
                }
            }
        }
        return true;
    }

    bool forward_paged_tokens_slot(int slot, const int32_t* token_ids, int T, int pos0,
                                   LogitMode logit_mode, bool capture_taps, std::string& err) {
        if (!prepare_slot_pages(slot, pos0, T, err)) return false;
        const int H = model.cfg.n_embd;
        wait_all_devices();
        model.dequant_embeddings_to_f32(token_ids, T, h_emb.get(), true);
        for (int i = 0; i < T; ++i) {
            h_prefill_slot_ids[static_cast<size_t>(i)] = slot;
            h_prefill_slot_pos[static_cast<size_t>(i)] = pos0 + i;
        }
        for (int d = 0; d < model.num_gpus; ++d) {
            ws[d].q->memcpy(ws[d].d_prefill_slot_ids, h_prefill_slot_ids.data(), static_cast<size_t>(T) * sizeof(int32_t));
            ws[d].q->memcpy(ws[d].d_prefill_slot_pos, h_prefill_slot_pos.data(), static_cast<size_t>(T) * sizeof(int32_t));
        }
        ws[0].q->memcpy(ws[0].res, h_emb.get(), static_cast<size_t>(T) * static_cast<size_t>(H) * sizeof(float)).wait();
        forward_paged_body(T, /*use_prefill_slot_bufs=*/true, logit_mode, capture_taps, false);
        return true;
    }

    bool forward_paged_embeddings_slot(int slot, const float* emb_f32, int T, int pos0,
                                       LogitMode logit_mode, bool capture_taps, std::string& err) {
        if (!prepare_slot_pages(slot, pos0, T, err)) return false;
        const int H = model.cfg.n_embd;
        wait_all_devices();
        for (int i = 0; i < T; ++i) {
            h_prefill_slot_ids[static_cast<size_t>(i)] = slot;
            h_prefill_slot_pos[static_cast<size_t>(i)] = pos0 + i;
        }
        for (int d = 0; d < model.num_gpus; ++d) {
            ws[d].q->memcpy(ws[d].d_prefill_slot_ids, h_prefill_slot_ids.data(), static_cast<size_t>(T) * sizeof(int32_t));
            ws[d].q->memcpy(ws[d].d_prefill_slot_pos, h_prefill_slot_pos.data(), static_cast<size_t>(T) * sizeof(int32_t));
        }
        ws[0].q->memcpy(ws[0].res, emb_f32, static_cast<size_t>(T) * static_cast<size_t>(H) * sizeof(float)).wait();
        forward_paged_body(T, /*use_prefill_slot_bufs=*/true, logit_mode, capture_taps, false);
        return true;
    }

    void release_solo_paged_slot0() {
        if (!paged_batch_active) return;
        kv_pool.release_from(0, 0, batch_fence);
        wait_all_devices();
        kv_pool.complete_release(batch_fence);
        if (!batch_slots_state.empty()) {
            batch_slots_state[0].all_tokens.clear();
            batch_slots_state[0].pos = 0;
            batch_slots_state[0].swa_oldest = 0;
            batch_slots_state[0].active = false;
        }
    }

    int solo_prefill_chunk_cap() const noexcept {
        return paged_batch_active ? batch_prefill_chunk : kMaxChunk;
    }

    int batch_active_count_impl() const noexcept {
        int n = 0;
        for (const auto& s : batch_slots_state) if (s.active) ++n;
        return n;
    }

    void batch_cancel_impl(int slot) {
        if (slot < 0 || slot >= parallel_slots) return;
        auto& st = batch_slots_state[static_cast<size_t>(slot)];
        st.active = false;
        st.pen_hist.clear();
        if (paged_batch_active) {
            kv_pool.release_from(slot, 0, batch_fence);
            wait_all_devices();
            kv_pool.complete_release(batch_fence);
        } else {
            invalidate_cache();
        }
        st.all_tokens.clear();
        st.swa_oldest = 0;
        st.pos = 0;
        st.generated = 0;
    }

    bool batch_admit_impl(int slot, const std::vector<int32_t>& prompt_ids, int max_tokens,
                          const SampleOptions& opts, int32_t& out_first_token,
                          bool& out_done, double& out_prompt_ms, int& out_reused_tokens,
                          std::string& out_err) {
        out_first_token = 0;
        out_done = false;
        out_prompt_ms = 0.0;
        out_reused_tokens = 0;
        out_err.clear();

        if (slot < 0 || slot >= parallel_slots) { out_err = "slot out of range"; return false; }
        if (prompt_ids.empty() || max_tokens < 1) { out_err = "empty prompt or invalid max_tokens"; return false; }
        const auto& cfg = model.cfg;
        const int n_prompt = static_cast<int>(prompt_ids.size());
        if (n_prompt > max_ctx) { out_err = "prompt exceeds max_context"; return false; }
        for (int32_t id : prompt_ids) {
            if (id < 0 || id >= cfg.vocab_size) { out_err = "prompt token id out of vocab range"; return false; }
        }
        if (opts.penalties_active()) validate_penalties(opts);

        const double t0 = now_sec();
        auto& st = batch_slots_state[static_cast<size_t>(slot)];
        if (st.active) batch_cancel_impl(slot);

        if (!paged_batch_active) {
            invalidate_cache();
            target_swa_oldest = 0;
            draft_kv_oldest = 0;
            draft_kv_valid_from = 0;
            ensure_kv_mapped(std::min(max_ctx, n_prompt + max_tokens));
            const bool pen_on = opts.penalties_active();
            const bool greedy_fast = (opts.temperature <= 0.0f && !pen_on);
            for (int off = 0; off < n_prompt; off += kMaxChunk) {
                const int chunk = std::min(kMaxChunk, n_prompt - off);
                const bool is_last = (off + chunk == n_prompt);
                const LogitMode lm = is_last ? (greedy_fast ? LogitMode::LastGreedyArgmax : LogitMode::LastRaw) : LogitMode::None;
                forward_target(prompt_ids.data() + off, chunk, off, lm, false);
            }
            st.opts = opts;
            st.rng.seed(opts.seed ? opts.seed : 42ULL);
            st.pen_hist.clear();
            if (pen_on) st.pen_hist.push_back(prompt_ids.back());
            int32_t tok = 0;
            if (greedy_fast) tok = read_argmax_one();
            else {
                if (pen_on) apply_penalties_gpu(0, 1, st.pen_hist, nullptr, opts);
                tok = next_token(0, opts, st.rng);
            }
            if (pen_on) st.pen_hist.push_back(tok);
            out_first_token = tok;
            out_prompt_ms = (now_sec() - t0) * 1000.0;
            const bool hit_eos = (tok == cfg.eos_id || tok == cfg.eot_id);
            out_done = hit_eos || (max_tokens <= 1) || (n_prompt >= max_ctx);
            if (!out_done) {
                st.active = true;
                st.pos = n_prompt;
                st.generated = 1;
                st.max_tokens = max_tokens;
                st.last_token = tok;
                st.decode_start_s = now_sec();
                st.all_tokens = prompt_ids;
                st.all_tokens.push_back(tok);
            } else {
                st.active = false;
            }
            return true;
        }

        if (kv_pool.pending_release_pages > 0) {
            wait_all_devices();
            kv_pool.complete_release(batch_fence);
        }

        int reused = 0;
        int best_src_slot = -1;
        const int max_share_lim = n_prompt - 1;
        for (int s = 0; s < parallel_slots; ++s) {
            if (s == slot) continue;
            const auto& cand = batch_slots_state[static_cast<size_t>(s)];
            const int cand_kv_len = std::min(cand.pos, static_cast<int>(cand.all_tokens.size()));
            if (cand_kv_len <= 0 || cand.swa_oldest > 0) continue;
            const int cand_lim = std::min(max_share_lim, cand_kv_len);
            if (cand_lim <= reused) continue;
            int m = 0;
            while (m < cand_lim && cand.all_tokens[static_cast<size_t>(m)] == prompt_ids[static_cast<size_t>(m)]) ++m;
            if (m <= reused || m > batch_swa_cap) continue;
            if (kv_pool.active_pages[static_cast<size_t>(s)] < (m + 63) / 64) continue;
            reused = m;
            best_src_slot = s;
        }

        if (reused > 0 && best_src_slot >= 0) {
            int64_t shared_pages = 0;
            std::string share_err;
            if (kv_pool.share_prefix(best_src_slot, slot, reused, shared_pages, share_err, batch_fence)) {
                upload_slot_page_table_range(slot, 0, shared_pages - 1);
                copy_slot_swa_prefix(best_src_slot, slot, reused);
                out_reused_tokens = reused;
            } else {
                reused = 0;
            }
        }
        if (reused == 0) {
            kv_pool.release_from(slot, 0, batch_fence);
            wait_all_devices();
            kv_pool.complete_release(batch_fence);
        }

        const bool pen_on = opts.penalties_active();
        const bool greedy_fast = (opts.temperature <= 0.0f && !pen_on);
        const int prefix_end = (reused < n_prompt - 1) ? (n_prompt - 1) : reused;
        if (pipe_pp && model.num_gpus == 2 && (prefix_end - reused) > batch_prefill_chunk) {
            if (!prefill_paged_pipelined_2gpu(slot, prompt_ids.data(), reused, prefix_end, out_err)) {
                batch_cancel_impl(slot);
                return false;
            }
        } else {
            for (int off = reused; off < prefix_end; off += batch_prefill_chunk) {
                const int chunk = std::min(batch_prefill_chunk, prefix_end - off);
                if (!forward_paged_tokens_slot(slot, prompt_ids.data() + off, chunk, off, LogitMode::None, false, out_err)) {
                    batch_cancel_impl(slot);
                    return false;
                }
            }
        }
        if (!forward_paged_tokens_slot(slot, prompt_ids.data() + (n_prompt - 1), 1, n_prompt - 1,
                                       greedy_fast ? LogitMode::LastGreedyArgmax : LogitMode::LastRaw, false, out_err)) {
            batch_cancel_impl(slot);
            return false;
        }

        st.opts = opts;
        st.rng.seed(opts.seed ? opts.seed : 42ULL);
        st.pen_hist.clear();
        if (pen_on) st.pen_hist.push_back(prompt_ids.back());

        int32_t tok = 0;
        if (greedy_fast) tok = read_argmax_one();
        else {
            if (pen_on) apply_penalties_gpu(0, 1, st.pen_hist, nullptr, opts);
            tok = next_token(0, opts, st.rng);
        }
        if (pen_on) st.pen_hist.push_back(tok);

        if (n_prompt >= 64) kv_pool.publish_radix_prefix(slot, prompt_ids.data(), n_prompt);

        st.all_tokens = prompt_ids;
        st.swa_oldest = std::max<int64_t>(0, static_cast<int64_t>(n_prompt) - batch_swa_cap);
        out_first_token = tok;
        out_prompt_ms = (now_sec() - t0) * 1000.0;

        const bool hit_eos = (tok == cfg.eos_id || tok == cfg.eot_id);
        out_done = hit_eos || (max_tokens <= 1) || (n_prompt >= max_ctx);
        if (!out_done) {
            st.active = true;
            st.pos = n_prompt;
            st.generated = 1;
            st.max_tokens = max_tokens;
            st.last_token = tok;
            st.decode_start_s = now_sec();
            st.all_tokens.push_back(tok);
        } else {
            batch_cancel_impl(slot);
        }
        return true;
    }

    bool batch_step_impl(std::vector<BatchSlotStep>& out_steps) {
        out_steps.clear();
        std::vector<int> active;
        active.reserve(static_cast<size_t>(parallel_slots));
        for (int s = 0; s < parallel_slots; ++s) {
            if (batch_slots_state[static_cast<size_t>(s)].active) active.push_back(s);
        }
        if (active.empty()) return false;

        const auto& cfg = model.cfg;
        const int H = cfg.n_embd;

        if (!paged_batch_active) {
            const int s = active[0];
            auto& st = batch_slots_state[static_cast<size_t>(s)];
            const bool pen_on = st.opts.penalties_active();
            const bool greedy_fast = (st.opts.temperature <= 0.0f && !pen_on);
            ensure_kv_mapped(std::min(max_ctx, st.pos + 1));
            forward_target(&st.last_token, 1, st.pos, greedy_fast ? LogitMode::LastGreedyArgmax : LogitMode::LastRaw, false);
            int32_t tok = 0;
            if (greedy_fast) tok = read_argmax_one();
            else {
                if (pen_on) apply_penalties_gpu(0, 1, st.pen_hist, nullptr, st.opts);
                tok = next_token(0, st.opts, st.rng);
            }
            st.pos += 1;
            st.generated += 1;
            st.last_token = tok;
            st.all_tokens.push_back(tok);
            if (pen_on) st.pen_hist.push_back(tok);

            const bool hit_eos = (tok == cfg.eos_id || tok == cfg.eot_id);
            const bool hit_len = (st.generated >= st.max_tokens) || (st.pos >= max_ctx);
            BatchSlotStep step;
            step.slot = s;
            step.token_id = tok;
            step.generated = st.generated;
            step.decode_ms = (now_sec() - st.decode_start_s) * 1000.0;
            if (hit_eos || hit_len) {
                step.finished = true;
                step.finish_reason = hit_eos ? "stop" : "length";
                st.active = false;
            }
            out_steps.push_back(std::move(step));
            return true;
        }

        bool all_greedy_no_pen = true;
        std::vector<int> step_slots;
        step_slots.reserve(active.size());
        for (int s : active) {
            auto& st = batch_slots_state[static_cast<size_t>(s)];
            std::string perr;
            if (!prepare_slot_pages(s, st.pos, 1, perr)) {
                BatchSlotStep step;
                step.slot = s;
                step.token_id = cfg.eos_id;
                step.finished = true;
                step.finish_reason = "length";
                step.generated = st.generated;
                step.decode_ms = (now_sec() - st.decode_start_s) * 1000.0;
                out_steps.push_back(std::move(step));
                batch_cancel_impl(s);
                continue;
            }
            const int lane = static_cast<int>(step_slots.size());
            step_slots.push_back(s);
            h_slot_ids[static_cast<size_t>(lane)] = s;
            h_slot_pos[static_cast<size_t>(lane)] = st.pos;
            model.dequant_embeddings_to_f32(&st.last_token, 1, h_emb.get() + static_cast<size_t>(lane) * static_cast<size_t>(H), true);
            if (st.opts.temperature > 0.0f || st.opts.penalties_active()) all_greedy_no_pen = false;
        }
        const int B_run = static_cast<int>(step_slots.size());
        if (B_run == 0) return !out_steps.empty();

        for (int d = 0; d < model.num_gpus; ++d) {
            ws[d].q->memcpy(ws[d].d_slot_ids, h_slot_ids.data(), static_cast<size_t>(B_run) * sizeof(int32_t));
            ws[d].q->memcpy(ws[d].d_slot_pos, h_slot_pos.data(), static_cast<size_t>(B_run) * sizeof(int32_t));
        }
        ws[0].q->memcpy(ws[0].res, h_emb.get(), static_cast<size_t>(B_run) * static_cast<size_t>(H) * sizeof(float));

        const LogitMode lm = all_greedy_no_pen ? LogitMode::AllGreedyArgmax : LogitMode::AllRaw;
        forward_paged_body(B_run, /*use_prefill_slot_bufs=*/false, lm, false, true);

        if (all_greedy_no_pen) {
            const int td = model.num_gpus - 1;
            ws[td].q->memcpy(h_batch_tokens.data(), ws[td].d_batch_argmax, static_cast<size_t>(B_run) * sizeof(int32_t)).wait();
        } else {
            for (int i = 0; i < B_run; ++i) {
                const int s = step_slots[static_cast<size_t>(i)];
                auto& st = batch_slots_state[static_cast<size_t>(s)];
                if (st.opts.penalties_active()) apply_penalties_gpu(i, 1, st.pen_hist, nullptr, st.opts);
                h_batch_tokens[static_cast<size_t>(i)] = next_token(i, st.opts, st.rng);
            }
        }

        const uint64_t prev_fence = batch_fence++;
        kv_pool.complete_release(prev_fence);

        for (int i = 0; i < B_run; ++i) {
            const int s = step_slots[static_cast<size_t>(i)];
            auto& st = batch_slots_state[static_cast<size_t>(s)];
            const int32_t tok = h_batch_tokens[static_cast<size_t>(i)];
            st.pos += 1;
            const int64_t evicted = static_cast<int64_t>(st.pos) - batch_swa_cap;
            if (evicted > st.swa_oldest) st.swa_oldest = evicted;
            st.generated += 1;
            st.last_token = tok;
            st.all_tokens.push_back(tok);
            if (st.opts.penalties_active()) st.pen_hist.push_back(tok);

            const bool hit_eos = (tok == cfg.eos_id || tok == cfg.eot_id);
            const bool hit_len = (st.generated >= st.max_tokens) || (st.pos >= max_ctx);
            BatchSlotStep step;
            step.slot = s;
            step.token_id = tok;
            step.generated = st.generated;
            step.decode_ms = (now_sec() - st.decode_start_s) * 1000.0;
            if (hit_eos || hit_len) {
                step.finished = true;
                step.finish_reason = hit_eos ? "stop" : "length";
                st.active = false;
                kv_pool.release_from(s, 0, batch_fence);
                st.all_tokens.clear();
                st.pen_hist.clear();
            }
            out_steps.push_back(std::move(step));
        }
        return true;
    }

    bool run_batch_benchmark_impl(const std::vector<std::vector<int32_t>>& prompts, int max_tokens,
                                  const SampleOptions& opts,
                                  std::vector<std::vector<int32_t>>& out_generations,
                                  double& out_prefill_s, double& out_decode_s,
                                  double& out_agg_tok_s, double& out_p95_step_ms) {
        out_generations.clear();
        out_prefill_s = out_decode_s = out_agg_tok_s = out_p95_step_ms = 0.0;
        const int C = static_cast<int>(prompts.size());
        if (C < 1 || C > parallel_slots || max_tokens < 1) return false;

        for (int s = 0; s < parallel_slots; ++s) {
            if (batch_slots_state[static_cast<size_t>(s)].active) batch_cancel_impl(s);
        }
        out_generations.resize(static_cast<size_t>(C));
        const double t_pp0 = now_sec();
        for (int s = 0; s < C; ++s) {
            int32_t first_tok = 0;
            bool done = false;
            double pms = 0.0;
            int reused = 0;
            std::string err;
            if (!batch_admit_impl(s, prompts[static_cast<size_t>(s)], max_tokens, opts,
                                  first_tok, done, pms, reused, err)) {
                std::fprintf(stderr, "[glimmer-sycl] batch_admit slot %d failed: %s\n", s, err.c_str());
                for (int k = 0; k < s; ++k) batch_cancel_impl(k);
                return false;
            }
            out_generations[static_cast<size_t>(s)].push_back(first_tok);
        }
        out_prefill_s = now_sec() - t_pp0;

        std::vector<double> step_ms;
        step_ms.reserve(static_cast<size_t>(max_tokens));
        int64_t decode_toks = 0;
        const double t_dec0 = now_sec();
        std::vector<BatchSlotStep> steps;
        while (batch_active_count_impl() > 0) {
            const double ts0 = now_sec();
            if (!batch_step_impl(steps)) break;
            step_ms.push_back((now_sec() - ts0) * 1000.0);
            for (const auto& st : steps) {
                if (st.slot >= 0 && st.slot < C) {
                    out_generations[static_cast<size_t>(st.slot)].push_back(st.token_id);
                    ++decode_toks;
                }
            }
        }
        out_decode_s = now_sec() - t_dec0;
        out_agg_tok_s = (decode_toks > 0 && out_decode_s > 0.0) ? (static_cast<double>(decode_toks) / out_decode_s) : 0.0;
        if (!step_ms.empty()) {
            std::sort(step_ms.begin(), step_ms.end());
            const size_t idx = std::min(step_ms.size() - 1,
                                        static_cast<size_t>(std::ceil(0.95 * static_cast<double>(step_ms.size()))) - 1);
            out_p95_step_ms = step_ms[idx];
        }
        for (int s = 0; s < C; ++s) {
            if (batch_slots_state[static_cast<size_t>(s)].active) batch_cancel_impl(s);
        }
        return true;
    }
};

// ============================================================================
// Public GlimmerEngine API
// ============================================================================

GlimmerEngine::GlimmerEngine(const GlimmerEngineOptions& options)
    : impl_(std::make_unique<Impl>(options)) {}

GlimmerEngine::GlimmerEngine(const std::string& target_gguf, const std::string& draft_gguf,
                             int gpus, int max_context, KvMode kv_mode,
                             bool elastic, int kv_init_tokens,
                             const std::string& mmproj_path, bool mmproj_keep_ram,
                             int image_cache_mib, const std::string& image_cache_dir,
                             int image_cache_disk_mib, int image_cache_disk_days, int split_layer) {
    GlimmerEngineOptions opts;
    opts.target_gguf = target_gguf;
    opts.draft_gguf = draft_gguf;
    opts.gpus = gpus;
    opts.max_context = max_context;
    opts.kv_mode = kv_mode;
    opts.swa_kv_mode = KvMode::Auto;
    opts.elastic = elastic;
    opts.kv_init_tokens = kv_init_tokens;
    opts.mmproj_path = mmproj_path;
    opts.mmproj_keep_ram = mmproj_keep_ram;
    opts.image_cache_mib = image_cache_mib;
    opts.image_cache_dir = image_cache_dir;
    opts.image_cache_disk_mib = image_cache_disk_mib;
    opts.image_cache_disk_days = image_cache_disk_days;
    opts.split_layer = split_layer;
    impl_ = std::make_unique<Impl>(opts);
}

GlimmerEngine::~GlimmerEngine() = default;

const GlimmerConfig& GlimmerEngine::config() const { return impl_->model.cfg; }
const DFlashConfig& GlimmerEngine::draft_config() const { return impl_->model.df_cfg; }
const EngineRuntimeInfo& GlimmerEngine::runtime_info() const { return impl_->rt_info; }
size_t GlimmerEngine::device_bytes(int dev) const {
    return impl_->model.vram_bytes[dev] + impl_->ws[dev].alloc_bytes;
}
int GlimmerEngine::batch_slots() const { return impl_->parallel_slots; }
bool GlimmerEngine::has_mmproj() const { return !impl_->mmproj_path.empty(); }
const std::string& GlimmerEngine::mmproj_path() const { return impl_->mmproj_path; }
void GlimmerEngine::invalidate_cache() { impl_->invalidate_cache(); }

bool GlimmerEngine::encode_and_ingest_image(const std::string& image_path, int pos0,
                                            int& out_tokens, std::string& err,
                                            const std::function<bool(int done, int total)>& on_chunk,
                                            const std::function<bool()>& should_cancel) {
    if (!impl_->vision || !impl_->vision->loaded()) { err = "no_mmproj"; return false; }
    if (impl_->kv_corrupted && pos0 > 0) {
        throw std::runtime_error("KV cache invalidated by previous cancellation; start from pos0=0");
    }
    uint64_t hash = 0;
    const bool have_hash = nc_file_hash(image_path, hash);
    const int dim = impl_->vision->proj_dim();
    if (have_hash) {
        if (const auto* hit = impl_->image_cache.get(hash)) {
            if (dim == impl_->model.cfg.n_embd && hit->tokens > 0 &&
                hit->bf16.size() == static_cast<size_t>(hit->tokens) * static_cast<size_t>(dim)) {
                std::vector<float> emb(hit->bf16.size());
                for (size_t i = 0; i < hit->bf16.size(); ++i) {
                    const uint32_t bits = static_cast<uint32_t>(hit->bf16[i]) << 16;
                    std::memcpy(&emb[i], &bits, sizeof(float));
                }
                ingest_embeddings(emb.data(), hit->tokens, pos0, on_chunk);
                out_tokens = hit->tokens;
                return true;
            }
        }
    }
    VisionImageResult res;
    if (!impl_->vision->encode_image_file(image_path, res, err, should_cancel)) return false;
    if (res.proj_dim != impl_->model.cfg.n_embd) {
        err = "mmproj proj_dim mismatch";
        return false;
    }
    if (have_hash && res.n_tokens > 0 && !res.emb.empty()) {
        std::vector<uint16_t> bf16(res.emb.size());
        for (size_t i = 0; i < res.emb.size(); ++i) {
            uint32_t bits = 0;
            std::memcpy(&bits, &res.emb[i], sizeof(float));
            bf16[i] = static_cast<uint16_t>((bits + 0x7FFFu + ((bits >> 16) & 1u)) >> 16);
        }
        impl_->image_cache.put(hash, bf16, res.n_tokens, true);
    }
    ingest_embeddings(res.emb.data(), res.n_tokens, pos0, on_chunk);
    out_tokens = res.n_tokens;
    return true;
}

void GlimmerEngine::prefill_tokens(const int32_t* token_ids, int T, int pos0,
                                   const std::function<bool(int done, int total)>& on_chunk) {
    if (T <= 0 || !token_ids) return;
    if (pos0 < 0 || pos0 + T > impl_->max_ctx) throw std::runtime_error("prefill_tokens out of range");
    Impl::CacheInvalidateGuard inv_guard(impl_.get());
    impl_->cached_prompt.clear();
    if (pos0 == 0) {
        impl_->release_solo_paged_slot0();
        impl_->target_swa_oldest = 0;
        impl_->draft_kv_oldest = 0;
        impl_->draft_kv_valid_from = 0;
    }
    impl_->ensure_kv_mapped(pos0 + T);
    const int chunk_cap = impl_->solo_prefill_chunk_cap();
    for (int off = 0; off < T; off += chunk_cap) {
        const int chunk = std::min(chunk_cap, T - off);
        impl_->forward_target(token_ids + off, chunk, pos0 + off, LogitMode::None, impl_->model.df_cfg.enabled);
        if (impl_->model.df_cfg.enabled) impl_->ingest_draft_taps(chunk, pos0 + off);
        if (on_chunk) {
            impl_->ws[impl_->model.num_gpus - 1].q->wait();
            if (!on_chunk(off + chunk, T)) return;
        }
    }
    if (pos0 == 0) impl_->kv_corrupted = false;
    inv_guard.disarm();
}

void GlimmerEngine::ingest_embeddings(const float* emb_f32, int T, int pos0,
                                      const std::function<bool(int done, int total)>& on_chunk) {
    if (T <= 0 || !emb_f32) return;
    if (pos0 < 0 || pos0 + T > impl_->max_ctx) throw std::runtime_error("ingest_embeddings out of range");
    Impl::CacheInvalidateGuard inv_guard(impl_.get());
    impl_->cached_prompt.clear();
    if (pos0 == 0) {
        impl_->release_solo_paged_slot0();
        impl_->target_swa_oldest = 0;
        impl_->draft_kv_oldest = 0;
        impl_->draft_kv_valid_from = 0;
    }
    impl_->ensure_kv_mapped(pos0 + T);
    const int chunk_cap = impl_->solo_prefill_chunk_cap();
    for (int off = 0; off < T; off += chunk_cap) {
        const int chunk = std::min(chunk_cap, T - off);
        impl_->forward_target_embeddings(
            emb_f32 + static_cast<size_t>(off) * static_cast<size_t>(impl_->model.cfg.n_embd),
            chunk, pos0 + off, LogitMode::None, impl_->model.df_cfg.enabled);
        if (impl_->model.df_cfg.enabled) impl_->ingest_draft_taps(chunk, pos0 + off);
        if (on_chunk) {
            impl_->ws[impl_->model.num_gpus - 1].q->wait();
            if (!on_chunk(off + chunk, T)) return;
        }
    }
    if (pos0 == 0) impl_->kv_corrupted = false;
    inv_guard.disarm();
}

bool GlimmerEngine::eval_teacher_forced(
    const std::vector<int32_t>& prompt_ids,
    const std::vector<int32_t>& cont_ids,
    int tf_count, int top_k,
    std::vector<int32_t>& out_top_ids,
    std::vector<float>& out_top_logits,
    std::vector<float>& out_lse) {
    out_top_ids.clear();
    out_top_logits.clear();
    out_lse.clear();

    const auto& cfg = impl_->model.cfg;
    const int vocab = cfg.vocab_size;
    const int n_prompt = static_cast<int>(prompt_ids.size());
    if (n_prompt <= 0 || tf_count <= 0 || top_k <= 0) return false;
    if (static_cast<int>(cont_ids.size()) < tf_count) return false;
    if (n_prompt + tf_count - 1 > impl_->max_ctx) return false;
    const int K = std::min(top_k, vocab);

    out_top_ids.assign(static_cast<size_t>(tf_count) * static_cast<size_t>(K), 0);
    out_top_logits.assign(static_cast<size_t>(tf_count) * static_cast<size_t>(K), 0.0f);
    out_lse.assign(static_cast<size_t>(tf_count), 0.0f);

    impl_->invalidate_cache();
    impl_->release_solo_paged_slot0();
    impl_->target_swa_oldest = 0;
    impl_->draft_kv_oldest = 0;
    impl_->draft_kv_valid_from = 0;
    impl_->ensure_kv_mapped(n_prompt + tf_count);

    const int td = impl_->model.num_gpus - 1;
    auto& tw = impl_->ws[td];

    struct TopCand { float val; int32_t id; };
    auto worse_cmp = [](const TopCand& a, const TopCand& b) {
        return (a.val > b.val) || (a.val == b.val && a.id < b.id);
    };
    std::vector<TopCand> heap;
    heap.reserve(static_cast<size_t>(K) + 1u);

    auto record_pos = [&](int p_idx) {
        tw.q->memcpy(impl_->h_logits.data(), tw.logits, static_cast<size_t>(vocab) * sizeof(float)).wait();
        const float* lg = impl_->h_logits.data();
        bool any_nonfinite = false;
        double max_v = -std::numeric_limits<double>::infinity();
        for (int v = 0; v < vocab; ++v) {
            const float x = lg[v];
            if (!std::isfinite(x)) { any_nonfinite = true; break; }
            if (static_cast<double>(x) > max_v) max_v = static_cast<double>(x);
        }
        if (any_nonfinite) {
            out_lse[static_cast<size_t>(p_idx)] = std::numeric_limits<float>::quiet_NaN();
            for (int k = 0; k < K; ++k) {
                out_top_ids[static_cast<size_t>(p_idx) * static_cast<size_t>(K) + static_cast<size_t>(k)] = k;
                out_top_logits[static_cast<size_t>(p_idx) * static_cast<size_t>(K) + static_cast<size_t>(k)] =
                    std::numeric_limits<float>::quiet_NaN();
            }
            return;
        }
        double sum_exp = 0.0;
        heap.clear();
        for (int v = 0; v < vocab; ++v) {
            const float x = lg[v];
            sum_exp += std::exp(static_cast<double>(x) - max_v);
            if (static_cast<int>(heap.size()) < K) {
                heap.push_back({x, v});
                if (static_cast<int>(heap.size()) == K) std::make_heap(heap.begin(), heap.end(), worse_cmp);
            } else if (x > heap.front().val || (x == heap.front().val && v < heap.front().id)) {
                std::pop_heap(heap.begin(), heap.end(), worse_cmp);
                heap.back() = {x, v};
                std::push_heap(heap.begin(), heap.end(), worse_cmp);
            }
        }
        out_lse[static_cast<size_t>(p_idx)] = static_cast<float>(max_v + std::log(sum_exp));
        std::sort(heap.begin(), heap.end(), [](const TopCand& a, const TopCand& b) {
            return (a.val > b.val) || (a.val == b.val && a.id < b.id);
        });
        const size_t base = static_cast<size_t>(p_idx) * static_cast<size_t>(K);
        for (int k = 0; k < K; ++k) {
            out_top_ids[base + static_cast<size_t>(k)] = heap[static_cast<size_t>(k)].id;
            out_top_logits[base + static_cast<size_t>(k)] = heap[static_cast<size_t>(k)].val;
        }
    };

    const int chunk_cap = impl_->solo_prefill_chunk_cap();
    for (int off = 0; off < n_prompt; off += chunk_cap) {
        const int chunk = std::min(chunk_cap, n_prompt - off);
        const bool is_last = (off + chunk == n_prompt);
        impl_->forward_target(prompt_ids.data() + off, chunk, off,
                              is_last ? LogitMode::LastRaw : LogitMode::None, false);
    }
    record_pos(0);

    int pos = n_prompt;
    for (int p = 1; p < tf_count; ++p) {
        const int32_t tok = cont_ids[static_cast<size_t>(p - 1)];
        impl_->forward_target(&tok, 1, pos, LogitMode::LastRaw, false);
        ++pos;
        record_pos(p);
    }
    impl_->release_solo_paged_slot0();
    impl_->invalidate_cache();
    return true;
}

std::vector<int32_t> GlimmerEngine::generate(
    const std::vector<int32_t>& prompt_ids, int max_tokens,
    const SampleOptions& opts, bool reuse_prefix,
    RunStats& stats, const std::function<bool(const std::vector<int32_t>&)>& on_delta,
    int pos0_override,
    const std::function<bool(int done, int total, double elapsed_ms)>& on_prefill,
    const std::vector<int32_t>* penalty_prompt_override) {

    const double t_start = now_sec();
    const auto& cfg = impl_->model.cfg;
    const int n_prompt = static_cast<int>(prompt_ids.size());
    const int start_pos = (pos0_override >= 0) ? pos0_override : 0;
    if (n_prompt <= 0 || start_pos + n_prompt + max_tokens > impl_->max_ctx) {
        throw std::runtime_error("Prompt + max_tokens exceeds max_context");
    }
    if (opts.penalties_active()) Impl::validate_penalties(opts);

    const bool use_dflash = impl_->model.df_cfg.enabled;
    const bool pen_on = opts.penalties_active();
    const bool greedy_fast = (opts.temperature <= 0.0f && !pen_on);
    impl_->ensure_kv_mapped(start_pos + n_prompt + max_tokens + (use_dflash ? impl_->model.df_cfg.block_size : 0));

    int cached = 0;
    if (!impl_->kv_corrupted && !impl_->paged_batch_active && pos0_override < 0 &&
        reuse_prefix && !impl_->cached_prompt.empty()) {
        const int lim = std::min(n_prompt - 1, static_cast<int>(impl_->cached_prompt.size()));
        while (cached < lim && impl_->cached_prompt[static_cast<size_t>(cached)] == prompt_ids[static_cast<size_t>(cached)]) ++cached;
        if (cached > 0 && impl_->target_swa_ring_cap > 0 && impl_->target_swa_oldest > 0) {
            const int64_t earliest = std::max<int64_t>(0, static_cast<int64_t>(cached) + 1 - impl_->target_sw_win);
            if (earliest < impl_->target_swa_oldest) cached = 0;
        }
        if (cached > 0 && use_dflash) {
            const int64_t earliest_df = (impl_->draft_sw_win > 0)
                ? std::max<int64_t>(0, static_cast<int64_t>(n_prompt) + impl_->model.df_cfg.block_size - impl_->draft_sw_win)
                : 0;
            if (earliest_df < std::max(impl_->draft_kv_oldest, impl_->draft_kv_valid_from)) cached = 0;
        }
    }
    if (cached == 0 && start_pos == 0) {
        impl_->release_solo_paged_slot0();
        impl_->target_swa_oldest = 0;
        impl_->draft_kv_oldest = 0;
        impl_->draft_kv_valid_from = 0;
    }

    stats = RunStats{};
    stats.prompt_tokens = n_prompt;
    stats.cached_tokens = cached;
    const double t_setup_done = now_sec();
    stats.setup_s = t_setup_done - t_start;
    Impl::CacheInvalidateGuard inv_guard(impl_.get());

    const bool prof = impl_->prof_rounds;
    double prof_pp_target_s = 0.0, prof_pp_taps_s = 0.0;
    int pos = (pos0_override >= 0) ? pos0_override : cached;
    const int tap_start_pos = (use_dflash && impl_->draft_sw_win > 0)
        ? std::max(0, start_pos + n_prompt - impl_->draft_sw_win) : 0;

    const int chunk_cap = impl_->solo_prefill_chunk_cap();
    int off = (pos0_override >= 0 ? 0 : cached);
    if (impl_->pipe_pp && impl_->paged_batch_active && impl_->model.num_gpus == 2 && !prof &&
        (!use_dflash || impl_->model.draft_device == 1) && (n_prompt - off) > chunk_cap) {
        const int rem = n_prompt - off;
        const int n_full = (rem - 1) / chunk_cap;
        const int pipe_end = off + n_full * chunk_cap;
        if (pipe_end > off) {
            bool cancelled = false;
            std::string perr;
            if (!impl_->prefill_paged_pipelined_2gpu(
                    0, prompt_ids.data(), off, pipe_end, perr,
                    /*pos_delta=*/pos - off, use_dflash, tap_start_pos,
                    on_prefill ? &on_prefill : nullptr, t_setup_done, n_prompt, &cancelled)) {
                throw std::runtime_error("prefill_paged_pipelined_2gpu failed: " + perr);
            }
            if (cancelled) {
                stats.pp_s = now_sec() - t_setup_done;
                stats.wall_s = now_sec() - t_start;
                return {};
            }
            pos += (pipe_end - off);
            off = pipe_end;
        }
    }
    for (; off < n_prompt; off += chunk_cap) {
        const int chunk = std::min(chunk_cap, n_prompt - off);
        const bool is_last = (off + chunk == n_prompt);
        const bool need_taps = use_dflash && (pos + chunk > tap_start_pos);
        if (use_dflash && !need_taps) {
            impl_->draft_kv_valid_from = std::max(impl_->draft_kv_valid_from, static_cast<int64_t>(pos) + chunk);
        }
        const LogitMode lm = is_last ? (greedy_fast ? LogitMode::LastGreedyArgmax : LogitMode::LastRaw) : LogitMode::None;
        const double tp0 = prof ? now_sec() : 0.0;
        impl_->forward_target(prompt_ids.data() + off, chunk, pos, lm, need_taps);
        if (prof) impl_->ws[impl_->model.num_gpus - 1].q->wait();
        const double tp1 = prof ? now_sec() : 0.0;
        if (need_taps) impl_->ingest_draft_taps(chunk, pos);
        if (prof && need_taps) impl_->ws[impl_->model.draft_device].q->wait();
        const double tp2 = prof ? now_sec() : 0.0;
        prof_pp_target_s += (tp1 - tp0);
        prof_pp_taps_s += (tp2 - tp1);
        pos += chunk;
        if (on_prefill) {
            impl_->ws[impl_->model.num_gpus - 1].q->wait();
            if (!on_prefill(off + chunk, n_prompt, (now_sec() - t_setup_done) * 1000.0)) {
                stats.pp_s = now_sec() - t_setup_done;
                stats.wall_s = now_sec() - t_start;
                return {};
            }
        }
    }
    if (cached == 0 && start_pos == 0) impl_->kv_corrupted = false;

    std::vector<int32_t> pen_hist;
    if (pen_on) {
        if (penalty_prompt_override && !penalty_prompt_override->empty()) pen_hist = *penalty_prompt_override;
        else if (!prompt_ids.empty()) pen_hist.push_back(prompt_ids.back());
    }

    std::mt19937_64 rng(opts.seed ? opts.seed : 42ULL);
    int32_t tok = 0;
    if (greedy_fast) {
        tok = impl_->read_argmax_one();
    } else {
        if (pen_on) impl_->apply_penalties_gpu(0, 1, pen_hist, nullptr, opts);
        tok = impl_->next_token(0, opts, rng);
    }
    if (pen_on) pen_hist.push_back(tok);

    const double t_pp_done = now_sec();
    stats.pp_s = t_pp_done - t_setup_done;
    if (prof) {
        std::fprintf(stderr, "[PROFILE] pp_target=%.2fms pp_taps=%.2fms pp_total=%.2fms\n",
                     prof_pp_target_s * 1000.0, prof_pp_taps_s * 1000.0, stats.pp_s * 1000.0);
    }

    std::vector<int32_t> generated;
    generated.reserve(static_cast<size_t>(max_tokens));
    generated.push_back(tok);
    stats.rounds = 1;
    if (on_delta && !on_delta({tok})) {
        stats.generated_tokens = 1;
        stats.wall_s = now_sec() - t_start;
        inv_guard.disarm();
        return generated;
    }

    const double t_dec_start = now_sec();
    if (impl_->prof_ops && impl_->model.num_gpus == 1) {
        for (auto& s : impl_->op_stats) s = {};
        for (auto& s : impl_->qtype_stats) s = {};
        impl_->prof_op_t_filter = use_dflash ? std::min(impl_->draft_offer_k + 1, impl_->model.df_cfg.block_size) : 1;
        impl_->prof_ops_active = true;
    }
    double prof_draft_s = 0.0, prof_target_s = 0.0, prof_taps_s = 0.0;

    const bool suffix_active = impl_->use_suffix && (opts.temperature <= 0.0f);
    if (suffix_active) impl_->suffix.reset(prompt_ids, tok);

    auto emit_one_width1 = [&](bool capture_taps) -> bool {
        impl_->ensure_kv_mapped(pos + 1);
        impl_->forward_target(&tok, 1, pos, greedy_fast ? LogitMode::LastGreedyArgmax : LogitMode::LastRaw, capture_taps);
        if (capture_taps) impl_->ingest_draft_taps(1, pos);
        int32_t next_tok = 0;
        if (greedy_fast) next_tok = impl_->read_argmax_one();
        else {
            if (pen_on) impl_->apply_penalties_gpu(0, 1, pen_hist, nullptr, opts);
            next_tok = impl_->next_token(0, opts, rng);
        }
        ++pos;
        tok = next_tok;
        generated.push_back(tok);
        if (pen_on) pen_hist.push_back(tok);
        if (suffix_active) impl_->suffix.commit(1, &tok, -1);
        ++stats.rounds;
        if (on_delta && !on_delta({tok})) return false;
        return true;
    };

    const int max_wide_w = (greedy_fast && impl_->use_bitplane_head && cfg.logit_scale > 0.0f)
                               ? Impl::kMaxSoloVerify
                               : std::min(Impl::kMaxSoloVerify, impl_->max_logit_rows);

    if (use_dflash) {
        const int df_verify_w = std::min(impl_->draft_offer_k + 1, impl_->model.df_cfg.block_size);
        while (static_cast<int>(generated.size()) < max_tokens &&
               tok != cfg.eos_id && tok != cfg.eot_id && pos < impl_->max_ctx) {
            const int rem_ctx = impl_->max_ctx - pos;
            const int rem_gen = max_tokens - static_cast<int>(generated.size());
            if (rem_ctx < df_verify_w || rem_gen <= 1) {
                if (!emit_one_width1(true)) break;
                continue;
            }

            const double t0 = prof ? now_sec() : 0.0;
            std::vector<int32_t> draft_ids;
            bool from_suffix = false;
            SuffixPeekResult sp{};
            const int max_allowed_w = std::min(rem_ctx, max_wide_w);
            if (suffix_active && max_allowed_w >= 2) {
                sp = impl_->suffix.peek_result(tok, std::min(64, max_allowed_w));
            }
            if (sp.can_wide64() && rem_gen >= 32 && pos + 64 <= impl_->max_ctx && max_allowed_w >= 64) {
                draft_ids.resize(64u);
                draft_ids[0] = tok;
                const int cn = std::min(63, sp.draft_len);
                for (int i = 0; i < cn; ++i) draft_ids[static_cast<size_t>(1 + i)] = sp.draft_tokens[static_cast<size_t>(i)];
                const int32_t pad = sp.draft_tokens[static_cast<size_t>(cn - 1)];
                for (int i = cn; i < 63; ++i) draft_ids[static_cast<size_t>(1 + i)] = pad;
                from_suffix = true;
                ++stats.suffix_rounds;
            } else if (sp.can_wide32() && rem_gen >= 16 && pos + 32 <= impl_->max_ctx && max_allowed_w >= 32) {
                draft_ids.resize(32u);
                draft_ids[0] = tok;
                const int cn = std::min(31, sp.draft_len);
                for (int i = 0; i < cn; ++i) draft_ids[static_cast<size_t>(1 + i)] = sp.draft_tokens[static_cast<size_t>(i)];
                const int32_t pad = sp.draft_tokens[static_cast<size_t>(cn - 1)];
                for (int i = cn; i < 31; ++i) draft_ids[static_cast<size_t>(1 + i)] = pad;
                from_suffix = true;
                ++stats.suffix_rounds;
            } else if (sp.has_draft()) {
                const int w_suf = SuffixDrafter::adaptive_width(1 + sp.draft_len, std::min(rem_ctx, impl_->model.df_cfg.block_size));
                if (w_suf >= 4) {
                    draft_ids.resize(static_cast<size_t>(w_suf));
                    draft_ids[0] = tok;
                    for (int i = 1; i < w_suf; ++i) draft_ids[static_cast<size_t>(i)] = sp.draft_tokens[static_cast<size_t>(i - 1)];
                    from_suffix = true;
                    ++stats.suffix_rounds;
                }
            }
            if (!from_suffix) {
                draft_ids = impl_->draft_propose(tok, pos);
                if (static_cast<int>(draft_ids.size()) > df_verify_w) draft_ids.resize(static_cast<size_t>(df_verify_w));
            }
            const int W = static_cast<int>(draft_ids.size());
            const double t1 = prof ? now_sec() : 0.0;

            impl_->ensure_kv_mapped(pos + W);
            impl_->forward_target(draft_ids.data(), W, pos,
                                  greedy_fast ? LogitMode::AllGreedyArgmax : LogitMode::AllRaw, true);

            int accepted = 0;
            std::vector<int32_t> verified;
            if (greedy_fast) {
                verified = impl_->read_argmax_ids(W);
                while (accepted < W - 1 && verified[static_cast<size_t>(accepted)] == draft_ids[static_cast<size_t>(accepted + 1)]) ++accepted;
            } else {
                if (pen_on) impl_->apply_penalties_gpu(0, W, pen_hist, draft_ids.data(), opts);
                if (opts.temperature <= 0.0f) {
                    verified = impl_->verify_tokens_greedy(W);
                    while (accepted < W - 1 && verified[static_cast<size_t>(accepted)] == draft_ids[static_cast<size_t>(accepted + 1)]) ++accepted;
                } else {
                    verified = impl_->verify_tokens_sampled(W, draft_ids.data(), from_suffix, opts, rng, accepted);
                }
            }
            if (from_suffix) stats.suffix_accepted += accepted;

            const double t2 = prof ? now_sec() : 0.0;
            const int commit_n = accepted + 1;
            impl_->ingest_draft_taps(commit_n, pos);
            if (prof) {
                impl_->ws[impl_->model.draft_device].q->wait();
                const double t3 = now_sec();
                prof_draft_s += (t1 - t0);
                prof_target_s += (t2 - t1);
                prof_taps_s += (t3 - t2);
            }
            pos += commit_n;

            const int prev_gen = static_cast<int>(generated.size());
            const int offer_cap = std::min(W - 1, std::max(0, max_tokens - prev_gen));
            int retained_accepted = 0;
            std::vector<int32_t> step_tokens;
            bool hit_eos = false;
            for (int i = 0; i < commit_n; ++i) {
                const int32_t t = (i < accepted) ? draft_ids[static_cast<size_t>(i + 1)]
                                                 : verified[static_cast<size_t>(accepted)];
                if (static_cast<int>(generated.size()) < max_tokens) {
                    generated.push_back(t);
                    step_tokens.push_back(t);
                    if (i < accepted) ++retained_accepted;
                    if (pen_on) pen_hist.push_back(t);
                }
                tok = t;
                if (t == cfg.eos_id || t == cfg.eot_id) { hit_eos = true; break; }
            }
            stats.drafts_offered += offer_cap;
            stats.drafts_accepted += retained_accepted;
            if (suffix_active && !step_tokens.empty()) {
                const int next_cur = (from_suffix && accepted >= 1 && sp.tentative_cursor >= 0) ? (sp.tentative_cursor + commit_n) : -1;
                impl_->suffix.commit(static_cast<int>(step_tokens.size()), step_tokens.data(), next_cur);
            }
            ++stats.rounds;
            if (on_delta && !step_tokens.empty() && !on_delta(step_tokens)) break;
            if (hit_eos) break;
        }
    } else if (suffix_active) {
        while (static_cast<int>(generated.size()) < max_tokens &&
               tok != cfg.eos_id && tok != cfg.eot_id && pos < impl_->max_ctx) {
            const int rem_ctx = impl_->max_ctx - pos;
            const int rem_gen = max_tokens - static_cast<int>(generated.size());
            const int max_allowed_w = std::min(rem_ctx, max_wide_w);
            SuffixPeekResult sp{};
            if (max_allowed_w >= 2 && rem_gen >= 2) sp = impl_->suffix.peek_result(tok, std::min(64, max_allowed_w));
            int W = 0;
            if (sp.can_wide64() && rem_gen >= 32 && pos + 64 <= impl_->max_ctx && max_allowed_w >= 64) W = 64;
            else if (sp.can_wide32() && rem_gen >= 16 && pos + 32 <= impl_->max_ctx && max_allowed_w >= 32) W = 32;
            else if (sp.has_draft()) W = SuffixDrafter::adaptive_width(1 + sp.draft_len, std::min(max_allowed_w, 16));
            if (W < 2) {
                if (!emit_one_width1(false)) break;
                continue;
            }
            std::vector<int32_t> draft_ids(static_cast<size_t>(W));
            draft_ids[0] = tok;
            const int cn = std::min(W - 1, sp.draft_len);
            for (int i = 0; i < cn; ++i) draft_ids[static_cast<size_t>(1 + i)] = sp.draft_tokens[static_cast<size_t>(i)];
            const int32_t pad = sp.draft_tokens[static_cast<size_t>(cn - 1)];
            for (int i = cn; i < W - 1; ++i) draft_ids[static_cast<size_t>(1 + i)] = pad;

            ++stats.suffix_rounds;
            impl_->ensure_kv_mapped(pos + W);
            impl_->forward_target(draft_ids.data(), W, pos, greedy_fast ? LogitMode::AllGreedyArgmax : LogitMode::AllRaw, false);

            int accepted = 0;
            std::vector<int32_t> verified;
            if (greedy_fast) {
                verified = impl_->read_argmax_ids(W);
                while (accepted < W - 1 && verified[static_cast<size_t>(accepted)] == draft_ids[static_cast<size_t>(accepted + 1)]) ++accepted;
            } else {
                if (pen_on) impl_->apply_penalties_gpu(0, W, pen_hist, draft_ids.data(), opts);
                verified = impl_->verify_tokens_greedy(W);
                while (accepted < W - 1 && verified[static_cast<size_t>(accepted)] == draft_ids[static_cast<size_t>(accepted + 1)]) ++accepted;
            }
            stats.suffix_accepted += accepted;
            const int commit_n = accepted + 1;
            pos += commit_n;

            const int prev_gen = static_cast<int>(generated.size());
            const int offer_cap = std::min(W - 1, std::max(0, max_tokens - prev_gen));
            int retained_accepted = 0;
            std::vector<int32_t> step_tokens;
            bool hit_eos = false;
            for (int i = 0; i < commit_n; ++i) {
                const int32_t t = (i < accepted) ? draft_ids[static_cast<size_t>(i + 1)]
                                                 : verified[static_cast<size_t>(accepted)];
                if (static_cast<int>(generated.size()) < max_tokens) {
                    generated.push_back(t);
                    step_tokens.push_back(t);
                    if (i < accepted) ++retained_accepted;
                    if (pen_on) pen_hist.push_back(t);
                }
                tok = t;
                if (t == cfg.eos_id || t == cfg.eot_id) { hit_eos = true; break; }
            }
            stats.drafts_offered += offer_cap;
            stats.drafts_accepted += retained_accepted;
            const int next_cur = (accepted >= 1 && sp.tentative_cursor >= 0) ? (sp.tentative_cursor + commit_n) : -1;
            if (!step_tokens.empty()) impl_->suffix.commit(static_cast<int>(step_tokens.size()), step_tokens.data(), next_cur);
            ++stats.rounds;
            if (on_delta && !step_tokens.empty() && !on_delta(step_tokens)) break;
            if (hit_eos) break;
        }
    } else {
        while (static_cast<int>(generated.size()) < max_tokens &&
               tok != cfg.eos_id && tok != cfg.eot_id && pos < impl_->max_ctx) {
            if (!emit_one_width1(false)) break;
        }
    }

    const double t_end = now_sec();
    const bool did_prof_ops = impl_->prof_ops_active;
    impl_->prof_ops_active = false;
    stats.decode_s = t_end - t_dec_start;
    stats.wall_s = t_end - t_start;
    stats.generated_tokens = static_cast<int>(generated.size());
    stats.tok_s = (stats.generated_tokens > 1 && stats.decode_s > 0.0)
                      ? static_cast<double>(stats.generated_tokens - 1) / stats.decode_s
                      : 0.0;

    if (did_prof_ops && stats.rounds > 1) {
        const double r = static_cast<double>(stats.rounds - 1);
        static const char* kCatNames[8] = {"qkvg", "attn", "wo", "ffn_gu", "ffn_dn", "lm_head", "misc", "draft"};
        double sum_ms = 0.0;
        std::fprintf(stderr, "[PROF_OPS] T=%d rounds=%.0f lm_head_qt=%d\n",
                     impl_->prof_op_t_filter, r, impl_->model.output_weight.qtype);
        for (int i = 0; i < 6; ++i) {
            const auto& s = impl_->op_stats[i];
            if (s.calls == 0) continue;
            const double ms_r = s.ms / r;
            const double gb_r = s.bytes / (r * 1e9);
            const double gbps = (ms_r > 0.0) ? (gb_r / (ms_r * 1e-3)) : 0.0;
            sum_ms += ms_r;
            std::fprintf(stderr, "[PROF_OPS]   cat=%-8s calls=%.0f ms/r=%.3f MB/r=%.1f GB/s=%.1f\n",
                         kCatNames[i], s.calls / r, ms_r, gb_r * 1000.0, gbps);
        }
        std::fprintf(stderr, "[PROF_OPS]   total_accounted=%.3f ms/r\n", sum_ms);
        for (int qt = 0; qt < 64; ++qt) {
            const auto& s = impl_->qtype_stats[qt];
            if (s.calls == 0) continue;
            const double ms_r = s.ms / r;
            const double gb_r = s.bytes / (r * 1e9);
            const double gbps = (ms_r > 0.0) ? (gb_r / (ms_r * 1e-3)) : 0.0;
            std::fprintf(stderr, "[PROF_OPS]   qt=%-2d calls=%.0f ms/r=%.3f MB/r=%.1f GB/s=%.1f\n",
                         qt, s.calls / r, ms_r, gb_r * 1000.0, gbps);
        }
    }

    if (prof && stats.rounds > 1) {
        const int r = stats.rounds - 1;
        std::fprintf(stderr, "[PROFILE] rounds=%d avg_draft=%.2fms avg_target=%.2fms avg_taps=%.2fms\n",
                     r, prof_draft_s * 1000.0 / r, prof_target_s * 1000.0 / r, prof_taps_s * 1000.0 / r);
        if (suffix_active) {
            std::fprintf(stderr, "[PROFILE] suffix_rounds=%d/%d suffix_accepted=%d avg_suffix_acc=%.2f\n",
                         stats.suffix_rounds, r, stats.suffix_accepted,
                         stats.suffix_rounds > 0 ? static_cast<double>(stats.suffix_accepted) / stats.suffix_rounds : 0.0);
        }
    }

    if (pos0_override < 0 && !impl_->paged_batch_active) {
        impl_->cached_prompt = prompt_ids;
        impl_->cached_prompt.insert(impl_->cached_prompt.end(), generated.begin(), generated.end() - 1);
    } else {
        impl_->release_solo_paged_slot0();
        impl_->cached_prompt.clear();
        impl_->target_swa_oldest = 0;
        impl_->draft_kv_oldest = 0;
        impl_->draft_kv_valid_from = 0;
    }
    inv_guard.disarm();
    return generated;
}

bool GlimmerEngine::batch_admit(int slot, const std::vector<int32_t>& prompt_ids, int max_tokens,
                                const SampleOptions& opts, int32_t& out_first_token,
                                bool& out_done, double& out_prompt_ms, int& out_reused_tokens,
                                std::string& out_err,
                                const std::function<void(int done, int total)>& on_prefill_chunk) {
    (void)on_prefill_chunk;
    return impl_->batch_admit_impl(slot, prompt_ids, max_tokens, opts,
                                   out_first_token, out_done, out_prompt_ms, out_reused_tokens, out_err);
}

bool GlimmerEngine::batch_step(std::vector<BatchSlotStep>& out_steps) {
    return impl_->batch_step_impl(out_steps);
}

void GlimmerEngine::batch_cancel(int slot) { impl_->batch_cancel_impl(slot); }
int GlimmerEngine::batch_active_count() const { return impl_->batch_active_count_impl(); }

bool GlimmerEngine::run_batch_benchmark(const std::vector<std::vector<int32_t>>& prompts, int max_tokens,
                                        const SampleOptions& opts,
                                        std::vector<std::vector<int32_t>>& out_generations,
                                        double& out_prefill_s, double& out_decode_s,
                                        double& out_agg_tok_s, double& out_p95_step_ms) {
    return impl_->run_batch_benchmark_impl(prompts, max_tokens, opts, out_generations,
                                           out_prefill_s, out_decode_s, out_agg_tok_s, out_p95_step_ms);
}

} // namespace strata::glimmer
