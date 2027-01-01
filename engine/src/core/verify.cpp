#if defined(STRATA_PAIRED_Q8_BUILD) && STRATA_VERIFY_MAX_T == 32 && !defined(STRATA_USE_HIP) && !defined(STRATA_GPU_METAL)
#include "strata/execution/runtime_policy.hpp"
#include "../backends/cuda/provider.hpp"
#endif
// src/core/verify.cpp - see include/strata/core/verify.hpp.
// HostGraphLaunch (the graph launched by the calling thread, or by a helper thread so this one can serve the doorbells):
// CUDA builds and all HIP builds including gfx906 (#10734: STRATA_VERIFY_ASYNC_LAUNCH=1 launches from a helper thread; STRATA_LAUNCH_PROBE=1 logs the launch timing).
#define STRATA_VERIFY_HGL 1
#include "strata/core/batch_rows.hpp"
#include "strata/core/per_device_flag.hpp"
#include "strata/core/sm75_series.hpp"
#include "strata/core/sm120_series.hpp"
#include "strata/core/defaults_026.hpp"
#include "strata/core/device_hits_plan.hpp"
#include "strata/core/pcie_fetch_overlap.hpp"
#include "strata/core/doorbell_res.hpp"
#include "strata/kernels/gfx_arch.hpp"
#include "strata/kernels/mmvq_wide_exact.hpp"
#include "strata/core/verify.hpp"
#if defined(STRATA_Q4_LITE) && !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL)
#include "strata/core/tp2_comm.hpp"
#endif
#include "strata/core/r9700_q4.hpp"
#include "strata/core/kqp_parallel.hpp"
#include "strata/core/r9700_q4_draft.hpp"
#include "strata/core/kqp_amd.hpp"
#include "strata/core/kqp_switches.hpp"
#include "strata/core/peer_experts.hpp"
#include "strata/core/p2p_safe.hpp"
#include "strata/core/pending_cuda_error.hpp"
#include "strata/core/window_evict.hpp"
#include "strata/core/expert_nibble.hpp"
#include "strata/core/pin_budget.hpp"
#include "strata/core/token_mask.hpp"
#include "strata/core/tap_plan.hpp"
#include "strata/core/pf_alias.hpp"
#if defined(STRATA_VERIFY_HGL)
#include "strata/core/host_graph_launch.hpp"
#if defined(__linux__)
#include <sched.h>
#endif
#endif
#include "strata/core/remote_expert_opt.hpp"
#include "strata/core/wide_lfuse_16.hpp"
#include "strata/core/dma_batch.hpp"
#include "strata/core/spec_prob.hpp"
#include "strata/core/spec_proposal.hpp"
#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <intrin.h>
#endif

#include "strata/core/native_head.hpp"
#include "strata/core/on_device.hpp"
#include "strata/core/kqp_cuda.hpp"
#include "strata/core/peer_experts.hpp"
#if defined(STRATA_HAVE_Q4S)
#include "strata/core/q4s_header.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/q4s_expert.hpp"
#else
#include "strata/kernels/iq_kernels.hpp"
#endif
#include "strata/kernels/cpu/expert_layout.hpp"
#include "strata/kernels/cpu/hadamard.hpp"
#include "strata/kernels/bf16_gemv.hpp"
#include "strata/kernels/dense_i8_tc.hpp"
#include "strata/kernels/e12_decode_contract.hpp"
#if defined(STRATA_Q4_LITE) && defined(STRATA_Q4_SM120_FILL)
#include "strata/core/sm120_fill_stats.hpp"
#include "strata/kernels/gdn_wide.hpp"
#include "strata/kernels/qsa_attn.hpp"
#include "strata/core/chats.hpp"
#include "strata/kernels/chats_kernels.hpp"
#endif
#include "strata/kernels/native_router.hpp"
#include "strata/program/batch_window_planner.hpp"
#ifdef STRATA_Q4_OPT
#include "strata/core/q4_opt.hpp"
#include "strata/core/emulate.hpp"
#endif
#include "strata/core/batch_wide_groups.hpp"
#if !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_SYCL)
#ifdef STRATA_RTX30_CUDA
#include <cuda_runtime.h>
#endif  // STRATA_RTX30_CUDA
#include "strata/core/nv8211.hpp"
#if defined(STRATA_MOE_PROVIDER) && STRATA_MOE_PROVIDER
#include "../backends/cuda/runtime.hpp"
#include "strata/core/geometry.hpp"
#endif
#endif
#ifdef STRATA_RTX30_CUDA
#include "strata/core/rtx30_q4.hpp"
#endif  // STRATA_RTX30_CUDA
#include "strata/core/kqp_parallel.hpp"
#include "strata/core/r9700_q4_draft.hpp"
namespace {
#if !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_SYCL)
const char* batch_wide_groups_env() {
    static const char* const v = std::getenv("STRATA_BATCH_WIDE_GROUPS");
    return v;
}
#endif
// REVIEW-NV M3: the #8211 batch-window widths (grouped GDN recurrences of any width up to kVerifyMaxT slot runs, attention rows up to
// kAttnRowsMax = 16 in one launch) default to the strata/core/nv8211.hpp table on CUDA, with opt-in override
// STRATA_BATCH_WIDE_GROUPS=1 (all wide groups + grouped commit) / =2 (wide-group sites only) / =0 (force off).
// HIP, Metal and SYCL keep the 0.1.75.1 limits (8 rows; the commit groups one-row runs only).
bool nv8211_batch_wide() {
#if defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906)
    return strata::core::r9700_q4_active() || strata::core::kqp_amd_batch();
#elif defined(STRATA_HIP_GFX906) || defined(STRATA_GPU_METAL) || defined(STRATA_USE_SYCL)
    return false;
#else
    return strata::core::batch_wide_groups_env_resolve(
        batch_wide_groups_env(), strata::nv8211_current() || strata::core::kqp_parallel_active());
#endif
}
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_USE_SYCL)
bool batch_wide_commit_groups_enabled() {
    return strata::core::batch_wide_commit_groups_on(batch_wide_groups_env());
}
#endif
}  // namespace
#include "strata/core/halo_q4.hpp"
#ifdef STRATA_WITH_LOOP
#include "strata/kernels/router_top10.hpp"
#endif
#include "strata/kernels/native_moe.hpp"
#if defined(STRATA_Q4_LITE) && defined(STRATA_Q4_SM120_FILL) && defined(STRATA_Q4_OPT)
#define STRATA_HAVE_EXPERT_WIDE 1   // STRATA_EXPERT_WIDE: the experts of steps of 9 to 32 tokens in one kernel
#include "strata/kernels/expert_wide.hpp"
#else
#define STRATA_HAVE_EXPERT_WIDE 0
#endif
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_USE_SYCL)
#include "strata/kernels/dense_i8_tc.hpp"
#endif
#include "strata/kernels/cpu/expert.hpp"
#include "strata/kernels/elementwise.hpp"
#include "strata/kernels/qsa_prompt_attn.hpp"
#include "strata/kernels/fused_gr.hpp"
#include "strata/kernels/route_prior.hpp"
#include "strata/kernels/cvec.hpp"
#ifdef STRATA_WITH_LOOP
#include "strata/kernels/loop_adapter.hpp"
#endif
#include "strata/kernels/gr.hpp"
#include "strata/kernels/kv_q4.hpp"
#include "strata/kernels/kv_q8.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/qwen4_sm120_ops.hpp"
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_USE_SYCL)
#include "strata/kernels/dense_i8_tc.hpp"
#endif
#include "strata/kernels/megakernel.hpp"
#include "strata/kernels/vhead_bitplane.hpp"
#if defined(STRATA_Q4_LITE) && defined(STRATA_Q4_SM120_FILL)
#include "strata/kernels/head_wide.hpp"
#include "strata/kernels/router_fuse.hpp"
#include "strata/kernels/qsa_index.hpp"
#endif
#include "strata/core/dispatch_stats.hpp"
#include "strata/core/sh_q8_reuse.hpp"
#include "strata/kernels/native_gr_postops.hpp"
#include "strata/kernels/native_ple_postops.hpp"
#include "strata/kernels/native_qsa.hpp"
#include "strata/kernels/native_qsa_indexer.hpp"
#include "strata/kernels/native_rope.hpp"
#include "strata/kernels/ngram.hpp"
#include "strata/kernels/pdl.hpp"
#include "strata/kernels/ple.hpp"
#include "strata/kernels/kv_stream.hpp"
#include "strata/kernels/qsa.hpp"
#include "strata/kernels/qsa_decode_attn.hpp"
#include "strata/kernels/qsa_select.hpp"
#include "strata/kernels/quantize_act.hpp"
#include "strata/kernels/rope.hpp"
#include "strata/kernels/s2_expert_grouped.hpp"
#include "strata/kernels/sampler.hpp"
#include "strata/core/progress.hpp"
#include "strata/core/ar_router_exact.hpp"
#include "strata/core/qsa_topk_policy.hpp"
#include "strata/kernels/shared_expert.hpp"
#include "strata/kernels/verify_kernels.hpp"
#if !defined(STRATA_GPU_METAL)
#include "strata/kernels/tree_verify_kernels.hpp"
#endif
#if defined(STRATA_HAVE_DFLASH2)
#include "strata/kernels/dflash2.hpp"
#endif

#include <algorithm>
#include <atomic>
#include <map>
#include <set>
#include <mutex>
#include <string>
#include <optional>
#include <thread>
#include <vector>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include "strata/platform/cpu_relax.hpp"

#if !defined(__HIPCC__) && !defined(STRATA_USE_HIP) && !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_SYCL) && !defined(SYCL_LANGUAGE_VERSION)
namespace strata::kernels {
bool qsa_gate_quantize_q8_1_fused(const float* a, const float* q, void* dst, int rows, int nh, int hd, void* stream);
}
#endif

#if defined(STRATA_GPU_METAL)
// The Metal backend's decode window (metal/src/engine/window.cpp): this file's init/run/commit hand over to it.
namespace strata::metal_engine {
void window_destroy(void* w);
void* window_create();
bool window_init(void* w, const strata::core::ModelGeometry& g, strata::core::SessionState& ss, int max_t, int64_t max_cells,
                 int64_t* n_vocab, std::string& err);
bool window_run(void* w, int T, const int32_t* tokens, int64_t pos0, bool head, int32_t* out, std::string& err);
bool window_commit(void* w, int n_keep, std::string& err);
bool window_copy_logits(void* w, int t, float* host);
void window_set_sampling(void* w, const strata::kernels::SamplerParams* sp, const int32_t* hist, int hist_len);
void window_set_token_mask(void* w, const uint32_t* words, int64_t n_words, int rows);
const float* window_logits(void* w, int t);   // row t of the last window's head logits, null past its rows (#879)
bool window_sample_slot_row(void* w, int row, const strata::kernels::SamplerParams& sp, const int32_t* hist, int hist_len, int32_t* tok, std::string& err);
bool window_init_slots(void* w, const std::vector<strata::core::SessionState*>& slots, std::string& err);
bool window_run_slots(void* w, const int* rows, int S, const int32_t* tokens, const int64_t* pos, int32_t* out, std::string& err, bool need_logits = false);
bool window_run_slots_nohead(void* w, const int* rows, int S, const int32_t* tokens, const int64_t* pos, std::string& err);
bool window_commit_slot_prefixes(void* w, const int* keep, std::string& err);
bool window_mtp_draft_slots(void* w, int A, const int* slots, const int* first_row, const int* keep,
                            const int32_t* tok_rows, const int64_t* pos0, int max_steps, int32_t* out_drafts,
                            float* out_probs, float min_p, int* out_n, std::string& err);
void window_mtp_reset_slot(void* w, int b);
bool window_mtp_ready(void* w);
void window_zero_slot(void* w, int b);
bool window_taps(void* w, const std::vector<int>& layers, const float** tap_dev, std::string& err, bool block_input = false);   // dflash2.inc
}  // namespace strata::metal_engine
#endif

namespace strata::core {
namespace {

constexpr float EPS = 1e-6f;
using Clock = std::chrono::steady_clock;
double ms_since(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }
const bool g_dbg = std::getenv("STRATA_VERIFY_DEBUG") != nullptr;
inline bool g_lfuse() { static const bool on = [] { const char* v = std::getenv("STRATA_LFUSE"); return v != nullptr && v[0] == '1'; }(); return on; }
// STRATA_ROUTE_RESIDENT=<margin logits> (+ STRATA_ROUTE_RESIDENT_RANKS=lo-hi, default 6-9): residency-biased routing.
struct RouteResidentCfg;
RouteResidentCfg& route_resident_cfg();
struct RouteResidentCfg {
    float margin = 0.0f;
    int lo = 6, hi = 9;
    // #1578: one counter block per GPU.  A layer split inits a verifier per stage; a block allocated on whichever device
    // was current at the first init is unreachable from the other stage's kernels without P2P (illegal memory access).
    // The Verifier asks for its device's block in init (outside graph capture) and keeps the pointer: a launch never
    // picks the block by the host thread's current device.  nullptr (the allocation failed): the kernel runs without counters.
    std::mutex mu;
    std::map<int, unsigned long long*> blocks;
    unsigned long long* stats_on(int dev) {
        if (margin <= 0.0f || dev < 0) return nullptr;
        std::lock_guard<std::mutex> lk(mu);
        const auto it = blocks.find(dev);
        if (it != blocks.end()) return it->second;
        unsigned long long* p = nullptr;
        {
            const OnDevice on(dev);
            if (cudaMalloc((void**) &p, 8 * sizeof(unsigned long long)) != cudaSuccess ||
                cudaMemset(p, 0, 8 * sizeof(unsigned long long)) != cudaSuccess) {
                (void) cudaGetLastError();
                if (p != nullptr) cudaFree(p);
                p = nullptr;
                std::fprintf(stderr, "route-resident: the counters could not be allocated on GPU %d; it runs without them\n", dev);
            }
        }
        if (blocks.empty()) {
            std::atexit([] {
                RouteResidentCfg& c = route_resident_cfg();
                for (const auto& kv : c.blocks) {
                    if (kv.second == nullptr) continue;
                    unsigned long long h[8] = {};   // (the counter block allocated above: 8 words)
                    if (cudaSetDevice(kv.first) != cudaSuccess || cudaDeviceSynchronize() != cudaSuccess ||
                        cudaMemcpy(h, kv.second, sizeof(h), cudaMemcpyDeviceToHost) != cudaSuccess) {
                        (void) cudaGetLastError();
                        continue;
                    }
                    char who[32] = "";
                    if (c.blocks.size() > 1) std::snprintf(who, sizeof who, " (GPU %d)", kv.first);
                    std::fprintf(stderr, "route-resident%s: margin=%g ranks=%d-%d windows T>8 (prompt reads): tail_nonres=%llu swaps=%llu (%.1f%%) nonres_entries before=%llu after=%llu\n",
                                 who, c.margin, c.lo, c.hi, h[0], h[1], h[0] ? 100.0 * h[1] / h[0] : 0.0, h[2], h[3]);
                    std::fprintf(stderr, "route-resident%s: margin=%g ranks=%d-%d windows T<=8 (decode): tail_nonres=%llu swaps=%llu (%.1f%%) nonres_entries before=%llu after=%llu\n",
                                 who, c.margin, c.lo, c.hi, h[4], h[5], h[4] ? 100.0 * h[5] / h[4] : 0.0, h[6], h[7]);
                }
            });
        }
        blocks[dev] = p;
        return p;
    }
};
RouteResidentCfg& route_resident_cfg() {
    static RouteResidentCfg c;
    static const bool parsed = [] {
        if (const char* v = std::getenv("STRATA_ROUTE_RESIDENT")) c.margin = (float) std::atof(v);
        if (const char* v = std::getenv("STRATA_ROUTE_RESIDENT_RANKS")) std::sscanf(v, "%d-%d", &c.lo, &c.hi);
        return true;
    }();
    (void) parsed;
    return c;
}
inline bool g_lfuse_gate() { static const bool on = [] { const char* v = std::getenv("STRATA_LFUSE_GATE"); return v == nullptr || v[0] != '0'; }(); return on; }
inline bool g_lfuse_pair() { static const bool on = [] { const char* v = std::getenv("STRATA_LFUSE_PAIR"); return v == nullptr || v[0] != '0'; }(); return on; }
inline bool g_qdedup() { static const bool on = [] { const char* v = std::getenv("STRATA_VERIFY_QDEDUP"); return v != nullptr && std::atoi(v) != 0; }(); return on; }
inline bool g_sh_q8_reuse() {
#if !defined(STRATA_USE_HIP) && !defined(__HIPCC__) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL)
    static const bool on = [] { const char* v = std::getenv("STRATA_SH_Q8_REUSE"); return v != nullptr && strata::core::sh_q8_reuse_parse(v); }();
    return on;
#else
    return false;
#endif
}
// S26 STRATA_QFUSE=1: activation q8_1 images written by their producers (the GDN output norm) - the same bytes
// fork F4 (Eddoursul): 2-4 token dense projections read an interleaved copy of the q8_1 activations (bitwise the same
// outputs); STRATA_MMVQ_IL=0 keeps native_mmvq's multi-column kernels
inline bool g_mmvq_il() { static const bool on = [] { const char* v = std::getenv("STRATA_MMVQ_IL"); return v == nullptr || v[0] != '0'; }(); return on; }
// STRATA_SELECT_LONG=1 (opt-in): a window graph past select_long_at() cells takes the long-context QSA select
// (qsa_block_topk_long's multi-CTA top-k through topk_scratch_, qsa_block_scores_long's shuffle-free decode scorer;
// both compute capability 6.x by default, the same ids and score bits).  Each costs ~6 more kernels a call, which only
// a longer context pays back (4x GP100: 0.5 ms a window more at 1K, even at 30K, 4.0-4.7 ms less at 300K), so the
// verifier keeps a second set of window graphs for it.  Off: no scratch, no second graphs.
inline bool select_long_on() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_SELECT_LONG");
        if (v == nullptr || v[0] != '1') return false;
        if (strata::kernels::qsa_topk_multi_scratch_ints(1) <= 0) {   // a build without the multi-CTA kernels: no second graphs
            std::fprintf(stderr, "strata verify: STRATA_SELECT_LONG=1 needs the CUDA or Wave32 HIP build; "
                                 "ignored\n");
            return false;
        }
        return true;
    }();
    return on;
}
// STRATA_SELECT_LONG_AT: the threshold in cells (default 65536; 0: always)
inline int64_t select_long_at() {
    static const int64_t at = [] {
        const char* v = std::getenv("STRATA_SELECT_LONG_AT");
        return v != nullptr && v[0] != 0 ? (int64_t) std::atoll(v) : (int64_t) 65536;
    }();
    return at;
}

// Called for a single stage. Check the opt-in threshold and pins before querying the device.
inline int64_t adaptive_split_topk_at(int device, int64_t capacity) {
#if defined(STRATA_Q4_OPT) && !defined(STRATA_USE_HIP) && !defined(__HIPCC__) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_SYCL)
    const char* value = std::getenv("STRATA_TOPK_SPLIT_AT");
    if (!value || !strata::core::q4_opt_enabled() || strata::emulated_cc()) return 0;
    const int64_t at = qsa_split_threshold(value, capacity, std::getenv("STRATA_TOPK_SPLIT"),
                                           std::getenv("STRATA_TOPK_OLD"), select_long_on());
    if (!at) return 0;
    int major = 0, minor = 0;
    if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device) != cudaSuccess ||
        cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device) != cudaSuccess) {
        (void) cudaGetLastError();
        return 0;
    }
    int sm_count = 0;
    if (major == 8 && minor == 6 &&
        cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, device) != cudaSuccess) {
        (void) cudaGetLastError();
        return 0;
    }
    return qsa_split_device(major, minor, sm_count) ? at : 0;
#else
    (void) device;
    (void) capacity;
    return 0;
#endif
}

inline bool trace_topk_split() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_TOPK_SPLIT_TRACE");
        return v && v[0] == '1';
    }();
    return on;
}
// 143-amdk: STRATA_QFUSE_HC - only the hyper-connection read writes its consumer's q8_1 image (not the GDN recurrence): gfx12 default (=0 / 1 forces off / on)
inline bool g_qfuse_hc() {
#if defined(STRATA_USE_HIP)
    static const int forced = [] {
        const char* v = std::getenv("STRATA_QFUSE_HC");
        return v != nullptr ? (std::atoi(v) != 0 ? 1 : 0) : -1;
    }();
    if (forced >= 0) return forced == 1;
    static strata::core::PerDeviceFlag<> gfx12_dev;   // per card (#4431): a gfx11 + gfx12 split must not share the first card's answer
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) { (void) cudaGetLastError(); return false; }
    return gfx12_dev.get(dev, [](int d) {
        cudaDeviceProp p;
        return cudaGetDeviceProperties(&p, d) == cudaSuccess && strata::kernels::gfx_arch_is_gfx12(p.gcnArchName);
    });
#else
    return false;
#endif
}
// STRATA_GRAPH_PRIO=1 (opt-in): the window graph's kernel nodes keep their capturing stream's
// priority (side_ high, sh_cs_ low).  Unset / 0: every node at the launch stream's priority, as before.
[[maybe_unused]] inline bool graph_prio_on() {   // (every HIP caller is guarded off)
#if defined(STRATA_USE_HIP) || defined(STRATA_HIP_GFX906) || defined(STRATA_GPU_METAL)
    return false;
#else
#ifdef STRATA_RTX30_CUDA
    static const int env = [] {
        const char* v = std::getenv("STRATA_GRAPH_PRIO");
        if (v == nullptr || v[0] == '\0') return -1;
        return std::atoi(v) != 0 ? 1 : 0;
    }();
    if (env >= 0) return env != 0;
    return strata::core::rtx30_q4_feature_exact("STRATA_RTX30_Q4_GRAPH_PRIO", true);
#else  // not STRATA_RTX30_CUDA: the base text
    static const bool on = [] { const char* v = std::getenv("STRATA_GRAPH_PRIO"); return v != nullptr && std::atoi(v) != 0; }();
    return on;
#endif  // STRATA_RTX30_CUDA
#endif
}
// STRATA_GRAPH_PRIO: the capture and graph queries by CUDA version (13 renamed the edge-data forms: the same split as
// verify_kernels.cu's and the PDL edge check above).  Nothing is returned for the edge data.
#if !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL)
inline cudaError_t prio_capture_deps(cudaStream_t s, cudaStreamCaptureStatus* st, const cudaGraphNode_t** deps, size_t* n) {
#if CUDART_VERSION >= 13000
    return cudaStreamGetCaptureInfo(s, st, nullptr, nullptr, deps, nullptr, n);
#elif CUDART_VERSION >= 12030
    return cudaStreamGetCaptureInfo_v3(s, st, nullptr, nullptr, deps, nullptr, n);
#else
    return cudaStreamGetCaptureInfo_v2(s, st, nullptr, nullptr, deps, n);
#endif
}
inline cudaError_t prio_node_deps(cudaGraphNode_t node, cudaGraphNode_t* deps, size_t* n) {
#if CUDART_VERSION >= 13000
    return cudaGraphNodeGetDependencies(node, deps, nullptr, n);
#elif CUDART_VERSION >= 12030
    return cudaGraphNodeGetDependencies_v2(node, deps, nullptr, n);
#else
    return cudaGraphNodeGetDependencies(node, deps, n);
#endif
}
#endif
// fork 34a35db + b063c13 (Eddoursul), STRATA_SIDE_MIXER=1 / =2: the mixer's work that reads only the layer's input on
// branches of the window's graph (bitwise the same outputs); 0 = in line, and no branch stream is created.  Unset: 2 on a
// compute capability 12.0 card (sm120_series.hpp; STRATA_SM120_PERF=0 turns it off), 0 elsewhere.
inline int g_side_mixer() {
    static const int env = [] { const char* v = std::getenv("STRATA_SIDE_MIXER"); return v ? std::max(0, std::min(2, std::atoi(v))) : -1; }();
    if (env >= 0) return env;
#if defined(STRATA_USE_HIP) || defined(STRATA_GPU_METAL)
    return 0;
#else
    static int per_dev[64];   // 0 unknown, else mode + 1
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); return 0; }
    if (!per_dev[dev]) {
        int maj = 0, mnr = 0;
        const bool ok = cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                        cudaDeviceGetAttribute(&mnr, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess;
        if (!ok) cudaGetLastError();
        per_dev[dev] = 1 + (ok && strata::sm120_default(maj, mnr) ? 2 : 0);
    }
    return per_dev[dev] - 1;
#endif
}
// STRATA_ROUTE_PRIOR=lambda: residency-biased routing (the top-10 picked again with a logit bonus for the resident
// experts; route_prior.cu).  OFF unless asked for (STRATA_ROUTE_PRIOR=1.5, strata::kRoutePriorSmallCard in sm120_series.hpp, is the value the
// app's Expert-settings row writes): 0.2.7 turned 1.5 on by itself on a discrete NVIDIA card of 13 GiB or less, and the owner took that default
// back on 2026-10-29 (#4402: repetition loops and weaker results in long agent sessions).  With nothing set this is 0.2.6's behaviour, exactly.
// Measured on an RTX 3060 12 GB only (IQ3_XXS; at 1.5 story +15%, code +37% decode against off).  Any value in the variable wins on every card.
// The value is read once.
inline float g_route_prior() {
    static const char* const env_s = std::getenv("STRATA_ROUTE_PRIOR");
    static const float lambda = strata::route_prior_resolve(env_s, false, false, 0.0);
    return lambda;
}
// The verify window's non-native router in one launch pair per layer (moe_route_window) instead of a pair per
// token (a router the native one does not take: the Coder's 256 experts).  On by default on gfx906 builds, as before; on every
// other backend OFF unless STRATA_ROUTE_WIN=1 (#3476: the PR measured +9% decode on a gfx1201 R9700 with bitwise equal outputs and
// had it on for every HIP card; we have not repeated that measurement, so it is opt-in).  STRATA_ROUTE_WIN=0 turns it off on gfx906.
inline bool route_window_on() {
    const char* v = std::getenv("STRATA_ROUTE_WIN");
#if defined(STRATA_HIP_GFX906)
    return v == nullptr || v[0] != '0';
#elif defined(STRATA_USE_HIP)
    // HIP (AMD-ONE): on by default as on gfx906.  The batched routing is bitwise the per-token calls (route_window_parity),
    // and on the Qwen4 Q4S route it is what made R9700 EXACT faster than stock (bisect: without it EXACT ran x0.88-0.94).
    // STRATA_ROUTE_WIN=0, or STRATA_R9700_Q4_ROUTE_WIN=0 under the R9700 switch, turns it off.
    if (v != nullptr) return v[0] != '0';
    return !strata::core::r9700_q4_active() || strata::core::r9700_q4_env_sub("STRATA_R9700_Q4_ROUTE_WIN", true) ||
           strata::core::kqp_amd_dec();
#else
    if (v != nullptr) return v[0] == '1';
    return (strata::core::r9700_q4_active() && strata::core::r9700_q4_env_sub("STRATA_R9700_Q4_ROUTE_WIN", true)) ||
           strata::core::kqp_amd_dec();
#endif
}
inline bool g_qfuse() { static const bool on = [] { const char* v = std::getenv("STRATA_QFUSE"); return v != nullptr && std::atoi(v) != 0; }(); return on; }
#ifdef STRATA_Q4_OPT
// qwen4-opt (alesha-pro/Strata 0d42d69f1a): on the q4_lite shape a STRATA_QFUSE one-token window self-commits like the others (#6583: it did not, and cost sm_86 partial-VRAM decode ~5%)
#define STRATA_QFUSE_BLOCKS_SELF_COMMIT() (g_qfuse() && !strata::core::q4_opt_enabled())
#else
#define STRATA_QFUSE_BLOCKS_SELF_COMMIT() g_qfuse()   // every other build: the text it had
#endif
#define VDBG(...) do { if (g_dbg) { std::fprintf(stderr, "verify dbg: " __VA_ARGS__); std::fflush(stderr); } } while (0)

struct Bump {
    uint8_t* base = nullptr;
    uint64_t used = 0;
    template <typename T> T* take(uint64_t n) {
        T* p = base ? (T*) (base + used) : nullptr;
        used += (n * sizeof(T) + 255) & ~255ull;
        return p;
    }
};

// #649 (HIP, opt-in A/Bs for the gfx1030 verify timeouts; CUDA never reads them)
//   STRATA_VERIFY_COHERENT=1  the handshake words and rows in explicitly coherent (fine-grained) host memory
//   STRATA_DOORBELL_STORE=1   the GPU stores each step's ring instead of read-modify-writing it over PCIe
bool env_on(const char* name) {
    const char* e = std::getenv(name);
    return e != nullptr && e[0] != 0 && e[0] != '0';
}
#if defined(STRATA_USE_HIP)
const bool g_coherent = env_on("STRATA_VERIFY_COHERENT");
const bool g_doorbell_store = env_on("STRATA_DOORBELL_STORE");
#endif
const bool g_trace = env_on("STRATA_VERIFY_TRACE");
// STRATA_LAUNCH_PROBE (STRIX-TDR): process start, and the first windows' launch timing
const Clock::time_point g_proc_t0 = Clock::now();
Clock::time_point probe_proc_t0() { return g_proc_t0; }
const bool g_no_multi_gr = env_on("STRATA_NO_MULTI_GR");   // #783 PR-g: per-token GR reads/writes and generic-T kernels again
const bool g_no_batch_kv = env_on("STRATA_NO_BATCH_KV_STEP");   // #783 PR-d: per-token K/V and indexer appends again
// STRATA_BATCH_SELF_COMMIT=1 (opt-in): a batch window whose rows are each another slot's one token keeps them itself,
// as a one-token window does (record_window): the GDN conv histories and states advance inside the window graph, and
// no commit graph runs after it.  Such a window's commit is unconditional (each slot keeps its one row), and the rest
// of the commit graph only repeats what the window wrote: the indexer tails are put back and appended again from the
// same rows, the PLE histories are put back to the window's own snapshot.
// Read at the first use, not at program start: the engine sets the Windows gfx1151 parallel-request defaults (arch_defaults.cpp) in main(),
// after namespace-scope constants are initialised, so a constant here would never see them.
bool r9700_batch_env(const char* name) {
    const char* v = std::getenv(name);
    if (v != nullptr && v[0] != '\0') return v[0] != '0';
    return strata::core::r9700_q4_active() || strata::core::kqp_parallel_active() || strata::core::kqp_amd_batch();
}
bool batch_self_commit_on() { static const bool v = r9700_batch_env("STRATA_BATCH_SELF_COMMIT"); return v; }
#define g_batch_self_commit (batch_self_commit_on())
// STRATA_QSA_SLOTS=1 (opt-in; default ON under STRATA_R9700_Q4=1): in a batch window, a QSA layer's block scores, top-k and attention run as one launch
// each over the window's rows (up to 8 per launch, each row reading its own slot's indexer keys and K/V) instead of
// one call per row; every row is computed by the same kernel with the same arithmetic as its own call.  Not with a
// streamed KV cache (a row's block resolve could evict the blocks an earlier row of the same slot selected).
bool qsa_slots_on() { static const bool v = r9700_batch_env("STRATA_QSA_SLOTS"); return v; }
#define g_qsa_slots (qsa_slots_on())
// STRATA_BATCH_QSA_STREAM_OPT=1 (opt-in; default ON under STRATA_R9700_Q4=1): in a batch window (both kv_mode==1 streamed KV and
// kv_mode==0 resident KV), group contiguous rows of the same slot so scores read idx_pooled once per slot, run top-k
// once across all rows, resolve distinct streamed slots in parallel in a single epoch per slot (falling back to the
// per-slot/per-row loop if any slot's ntok*max_pages_per_q exceeds its n_slots), and run batched multi-slot attention.
bool batch_qsa_stream_opt_on() { static const bool v = r9700_batch_env("STRATA_BATCH_QSA_STREAM_OPT"); return v; }
// STRATA_BATCH_SIDE_MIXER=1 (opt-in, default OFF): enable STRATA_SIDE_MIXER=1/2 branches in batch windows
// (GDN gates + wg on side_/side2_; QSA indexer + scores + top-k on side_, q_chain on side2_).
bool batch_side_mixer_on() {
    static const bool v = [] {
        const char* e = std::getenv("STRATA_BATCH_SIDE_MIXER");
        if (e != nullptr && e[0] != '\0') return e[0] != '0';
        return strata::core::kqp_parallel_or_amd_batch();
    }();
    return v;
}
// STRATA_BATCH_ATTN_ROWS=1 / STRATA_BATCH_GDN_GROUPS=1 (opt-in, #2234): see record_window and capture_commit_batch.  Read at the
// first use, like the switches above (main() sets platform defaults after the namespace-scope constants are initialised).
bool env_nonzero(const char* name) {
    const char* v = std::getenv(name);
    return v != nullptr && std::atoi(v) != 0;
}
std::atomic<bool> g_mk_off{false};
bool g_megakernel() {
#if defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906)
    static const bool on = [] {
        const char* v = std::getenv("STRATA_MEGAKERNEL");
        return v != nullptr && std::atoi(v) != 0;
    }();
    return on && !g_mk_off.load(std::memory_order_relaxed);
#else
    return false;
#endif
}
bool batch_attn_rows_on() {
    static const bool v = [] {
        const char* e = std::getenv("STRATA_BATCH_ATTN_ROWS");
        if (e != nullptr && e[0] != '\0') return std::atoi(e) != 0;
        return strata::core::kqp_amd_batch();
    }();
    return v;
}
bool batch_gdn_groups_on() { static const bool v = r9700_batch_env("STRATA_BATCH_GDN_GROUPS"); return v; }
#define g_batch_attn_rows (batch_attn_rows_on())
#define g_batch_gdn_groups (batch_gdn_groups_on())
bool batch_gdn_deferred_on() { static const bool v = env_on("STRATA_GDN_DEFERRED"); return v; }

// every row of a batch window is another slot's (no slot has proposal rows)
bool one_row_per_slot(const int* rows, int S) {
    for (int i = 0; i < S; ++i)
        for (int j = i + 1; j < S; ++j)
            if (rows[i] == rows[j]) return false;
    return S >= 1;
}
bool batch_self_commits(const int* rows, int S) { return g_batch_self_commit && one_row_per_slot(rows, S); }

// The shared expert runs on its own stream, forked off and joined back per layer (`sh_fork` in record_window).  The
// overlap pays off on CUDA, where it was added (cfd3b72).  On HIP a cross-stream event dependency costs more than the
// shared expert takes to run, so there the fork starts off: same binary, same 48,067-token prompt, three runs each on a
// Radeon AI PRO R9700 (gfx1201, ROCm 6.4.3), the fork off decodes at 62.9 t/s against 43.4 t/s with it on.  The
// profiler turns the fork off to time the stages, so a profiled run never showed that.  #816 reports the same fall on a
// gfx1030 (RX 6800, Windows, 42.5 -> 56.4 t/s).  STRATA_SH_STREAM overrides either default: `=1` forks, `=0` does not.
// Strix Halo (gfx1151, unified memory) is the exception: the fork pays there (+1.8% UD-IQ4_XS, +6.7% UD-Q4_K_XL decode
// at 8K, ids identical), so the gfx1151 arch table sets STRATA_SH_STREAM=1 on Linux.  On Windows gfx1151 the fork is slower (0.2.7,
// Qwen IQ3_S: decode -6.4% with it, ids identical), so there the table leaves it out and this default (off on HIP) applies.
// Read on first use, after that table ran.
bool sh_stream_on() {
    static const bool on = [] {
        if (const char* v = std::getenv("STRATA_SH_STREAM")) return v[0] != '0';
#if defined(STRATA_USE_HIP)
        return false;
#else
        return true;
#endif
    }();
    return on;
}

#if defined(STRATA_Q4_LITE) && defined(STRATA_Q4_SM120_FILL)
// STRATA_L2_LOADER=<blocks> (verify_kernels.hpp, l2_loader; 0 / unset = off).  The memory bus of an all-resident window is busy while the experts run
// and has room in between: during the hyper-connection reads, the state step and the router.  The loader uses that room.  When the experts of a layer
// are done it asks for what the next layer reads from its gate product on, then for the hyper-connection and the input product of the layer behind
// it, which are then in the cache when that layer's turn comes.  One set of lists per model, made before the first capture.
struct L2Loader { unsigned long long* list = nullptr; int32_t* start = nullptr; int* counter = nullptr; int phases = 0; std::vector<unsigned long long> host; };
static int l2_loader_blocks() {
    static const int n = [] { const char* v = std::getenv("STRATA_L2_LOADER"); return v != nullptr ? std::max(0, std::min(std::atoi(v), 64)) : 0; }();
    return n;
}
// Set for the window sizes whose layers do not all raise the counter (24 and 32 tokens: another combine kernel): the loader would wait for its time limit in each of them.
static bool& l2_loader_off(int T, bool chats = false) {   // (chats: the steps of several chats, STRATA_CHATS_LOADER)
    static bool off[2][strata::kernels::kVerifyLongT + 1] = {};
    return off[chats ? 1 : 0][std::max(0, std::min(T, (int) strata::kernels::kVerifyLongT))];
}
// STRATA_L2_LOADER_WIDE=1: steps of 9 and more tokens read more than a cache full of experts in a layer, so what is loaded for the layer behind is gone
// when that layer comes.  Their lists hold, for each layer, what the layer itself reads behind its first hyper-connection read, asked for at its start.
static bool l2_loader_wide(int T) {
    static const bool on = [] { const char* v = std::getenv("STRATA_L2_LOADER_WIDE"); return v != nullptr && std::atoi(v) != 0; }();
    return on && T >= 9;
}
static L2Loader& l2_loader_of(const WeightTable& wt, const ModelGeometry& g, bool make, bool wide) {
    static std::map<std::pair<const WeightTable*, bool>, L2Loader> all;
    L2Loader& r = all[{&wt, wide}];
    if (!make || r.phases < 0) return r;   // (-1: tried, no memory)
    struct Range { const void* p; uint64_t b; };
    const size_t nl = (size_t) g.n_layers;
    enum { kHc, kIn, kGate, kOut, kHcFfn, kRouter, kShared, kKinds };
    std::vector<std::vector<Range>> of((nl + 1) * kKinds);
    for (const auto& kv : wt.all()) {
        const std::string& nm = kv.first;
        const WeightRef& w = kv.second;
        const void* p = nullptr;
        uint64_t bytes = 0;
        if (w.hc_q8 != nullptr) { p = w.hc_q8; bytes = (uint64_t) w.elements / 32 * 34; }
        else if (w.native_data != nullptr) { p = w.native_data; bytes = w.native_bytes; }
        else if (w.data != nullptr && w.resident) { p = w.data; bytes = w.bytes; }
        if (p == nullptr || bytes == 0) continue;
        auto has = [&](const char* s) { return nm.find(s) != std::string::npos; };
        if (nm.compare(0, 10, "output_hc_") == 0) { of[nl * kKinds + kHc].push_back({p, bytes}); continue; }
        if (nm.compare(0, 4, "blk.") != 0 || has("_exps.") || has("ple_")) continue;
        char* endp = nullptr;
        const long li = std::strtol(nm.c_str() + 4, &endp, 10);
        if (endp == nm.c_str() + 4 || li < 0 || li >= (long) nl) continue;
        const int k = has("hc_attn_") ? kHc : has("hc_ffn_") ? kHcFfn : has("attn_gate") ? kGate : (has("ssm_out") || has("attn_output")) ? kOut
                      : has("ffn_gate_inp") ? kRouter : has("_shexp") ? kShared : kIn;
        of[(size_t) li * kKinds + k].push_back({p, bytes});
    }
    std::vector<unsigned long long> list;
    std::vector<int32_t> start{0};
    auto put = [&](size_t layer, int k) {
        for (const Range& x : of[layer * kKinds + k]) {
            const unsigned long long from = (unsigned long long) (uintptr_t) x.p & ~15ull, to = ((unsigned long long) (uintptr_t) x.p + x.b) & ~15ull;
            for (unsigned long long at = from; at < to; at += 16384) list.push_back(at | (std::min<unsigned long long>(16384, to - at) / 16) << 48);
        }
    };
    for (size_t p = 0; p < nl; ++p) {
        if (p == 0) { put(0, kHc); put(0, kIn); }
        else if (wide) put(p, kIn);
        for (int k : {kGate, kOut, kHcFfn, kRouter, kShared}) put(p, k);
        if (!wide || p + 1 == nl) put(p + 1, kHc);   // (behind the last layer: the head's mixer)
        if (!wide) put(p + 1, kIn);
        start.push_back((int32_t) list.size());
    }
    if (r.phases > 0 && r.host == list) return r;   // (reloaded weights lie elsewhere: new lists; the old ones stay, older graphs name them)
    r.phases = -1;
    L2Loader d;
    if (cudaMalloc((void**) &d.list, list.size() * 8) != cudaSuccess || cudaMalloc((void**) &d.start, start.size() * 4) != cudaSuccess ||
        cudaMalloc((void**) &d.counter, 64) != cudaSuccess || cudaMemcpy(d.list, list.data(), list.size() * 8, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(d.start, start.data(), start.size() * 4, cudaMemcpyHostToDevice) != cudaSuccess || cudaMemset(d.counter, 0, 64) != cudaSuccess) {
        (void) cudaGetLastError();
        for (void* q : {(void*) d.list, (void*) d.start, (void*) d.counter})
            if (q != nullptr) cudaFree(q);
        std::fprintf(stderr, "strata verify: STRATA_L2_LOADER is off: no memory for its lists\n");
        return r;
    }
    d.phases = (int) nl;
    d.host = std::move(list);
    r = d;   // kept as long as the process: the window graphs name it
    std::fprintf(stderr, "strata verify: STRATA_L2_LOADER=%d: a loader kernel beside each window, %.1f MiB a layer on average\n", l2_loader_blocks(),
                 (double) r.host.size() * 16384 / 1048576.0 / (double) nl);
    return r;
}
#endif

// 0.2.2: the zero-doorbell window graph has one host wait, the PLE flag (layer 1's wait kernel spins until the host has read
// the window's PLE rows).  Raised after the launch returns, it can deadlock HIP on the very first launch of a graph: the
// stall report of a hung first window (gfx1151, 910-token prompt, about 1 run in 6) shows the host inside hipGraphLaunch
// waiting for a runtime lock while the runtime's worker waits for the GPU, which is spinning on this flag; the raise that
// would free it sits behind the launch.  So the first launch of each window graph reads the rows and raises the flag BEFORE
// the launch (the wait then passes at once); later launches keep the order that overlaps the read with layer 0 (reading
// first costs about 1.4% decode on gfx1151).  Mode 0: never, 1: every launch, 2: the first launch of each graph.  Default:
// 2 on HIP, 0 elsewhere (the CUDA path is unchanged).  STRATA_VERIFY_EARLY_PLE_FLAG=0 / 1 / 2 forces a mode.
int early_ple_flag_mode() {
    static const int mode = [] {
        if (const char* v = std::getenv("STRATA_VERIFY_EARLY_PLE_FLAG")) return std::atoi(v) < 0 ? 0 : std::min(2, std::atoi(v));
#if defined(STRATA_USE_HIP)
        return 2;
#else
        return 0;
#endif
    }();
    return mode;
}

// A one-token window always keeps its token, so its graph advances the sequence state itself (the GDN conv history
// and recurrence state) and Verifier::commit launches no commit graph after it (eddoursul's fork, F7).  CUDA only:
// HIP keeps the commit graph after every window (STRATA_ONE_TOKEN_COMMIT=0 does too).
// The head's hyper-connection read for the window's tokens in one launch set (CUDA; HIP: opt-in STRATA_HEAD_MIX_MULTI=1, which the
// gfx12 table sets; =0 keeps gr_read per token): bitwise the same sums.
bool head_mix_multi_enabled() {
#if defined(STRATA_USE_HIP)
    static const bool on = [] {
        const char* v = std::getenv("STRATA_HEAD_MIX_MULTI");
        if (v != nullptr && *v != '\0') return std::atoi(v) != 0;
        return strata::core::halo_q4_active();
    }();
    return on;
#else
    static const bool on = [] {
        const char* v = std::getenv("STRATA_HEAD_MIX_MULTI");
        return v == nullptr || std::atoi(v) != 0;
    }();
    return on;
#endif
}

// 143-amdk: the wait for a host flag folded into the copy that follows it (wait_copy_i32_from_mapped,
// copy_rows_from_mapped_after): same reads, same values, one kernel node fewer each.  A dependent kernel costs ~2.4 us in a
// gfx1201 graph whatever it does; measured on gfx12 only, so it is on there by default.  STRATA_FUSE_WAIT=0 / 1 forces it
// off / on (HIP builds; a CUDA build never fuses).
// the Turing series (STRATA_SM75_PERF=1, sm75_series.hpp) defaults of the CUDA build's switches below, read per device
bool device_is_sm75() {
#if defined(STRATA_USE_HIP)
    return false;
#else
    static int per_dev[64];   // 0 unknown, 1 no, 2 yes
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;
    if (!per_dev[dev]) {
        int maj = 0, mnr = 0;
        const bool ok = cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                        cudaDeviceGetAttribute(&mnr, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess;
        if (!ok) cudaGetLastError();
        per_dev[dev] = ok && strata::sm75_default(maj, mnr) ? 2 : 1;   // a Turing card with STRATA_SM75_PERF=1
    }
    return per_dev[dev] == 2;
#endif
}

bool fuse_wait_on() {
#if defined(STRATA_USE_HIP)
    static const int env = [] {
        const char* v = std::getenv("STRATA_FUSE_WAIT");
        return v != nullptr ? (std::atoi(v) != 0 ? 1 : 0) : -1;
    }();
    if (env >= 0) return env != 0;
    static int per_dev[64];   // 0 unknown, 1 no, 2 yes
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;
    if (!per_dev[dev]) {
        cudaDeviceProp p;
        per_dev[dev] = cudaGetDeviceProperties(&p, dev) == cudaSuccess && strata::kernels::gfx_arch_is_gfx12(p.gcnArchName) ? 2 : 1;
    }
    return per_dev[dev] == 2;
#else
    // CUDA: STRATA_FUSE_WAIT=1 folds both waits (the plan's and the CPU rows'), =2 only the plan's, =0 neither.  Turing
    // default 2 (RTX 2080 Ti, Flash-Next Q2_0, two runs each: +0.6..+1.4 % decode); the rows' version makes every row
    // block of the copy poll the flag over PCIe and was -1.5 % there, so it stays opt-in.
    static const int env = [] { const char* v = std::getenv("STRATA_FUSE_WAIT"); return v != nullptr ? std::atoi(v) : -1; }();
    if (env >= 0) return env == 1 || env == 2;
    return device_is_sm75();
#endif
}
// 143-amdk's rows version of the folded wait (copy_rows_from_mapped_after): HIP with fuse_wait_on, CUDA STRATA_FUSE_WAIT=1
bool fuse_rows_on() {
#if defined(STRATA_USE_HIP)
    return fuse_wait_on();
#else
    static const bool on = [] { const char* v = std::getenv("STRATA_FUSE_WAIT"); return v != nullptr && std::atoi(v) == 1; }();
    return on;
#endif
}

// 143-amdk: STRATA_FUSE_CONVAB=1 - the GDN conv and the a/b projections in one launch.  Opt-in: measured -0.3% on gfx1201 (the a/b dot chain is the longer one).
bool fuse_convab_on() {
#if defined(STRATA_USE_HIP)
    static const bool on = [] { const char* v = std::getenv("STRATA_FUSE_CONVAB"); return v != nullptr && std::atoi(v) != 0; }();
    return on;
#else
    return false;
#endif
}

// 143-amdk: STRATA_FUSE_HITS - moe_hit_add folded into the combine (gfx12 default; =0 / 1 forces off / on)
bool fuse_hits_on() {
#if defined(STRATA_USE_HIP)
    static const int env = [] { const char* v = std::getenv("STRATA_FUSE_HITS"); return v != nullptr ? (std::atoi(v) != 0 ? 1 : 0) : -1; }();
    if (env >= 0) return env != 0;
    static int per_dev[64];   // 0 unknown, 1 no, 2 yes
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;
    if (!per_dev[dev]) {
        cudaDeviceProp p;
        per_dev[dev] = cudaGetDeviceProperties(&p, dev) == cudaSuccess && strata::kernels::gfx_arch_is_gfx12(p.gcnArchName) ? 2 : 1;
    }
    return per_dev[dev] == 2;
#else
    return false;
#endif
}

bool zero_copy_combine_on() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_ZERO_COPY_COMBINE");
        return v != nullptr && std::atoi(v) != 0;
    }();
    return on;
}

bool one_token_self_commit() {
#if defined(STRATA_USE_HIP)
    static const bool on = [] {
        const char* v = std::getenv("STRATA_ONE_TOKEN_COMMIT");   // HIP: opt-in (=1), or STRATA_HALO_Q4=1 on gfx1151
        if (v != nullptr && *v != '\0') return std::atoi(v) != 0;
        return strata::core::halo_q4_active();
    }();
    return on;
#else
    static const bool on = [] {
        const char* v = std::getenv("STRATA_ONE_TOKEN_COMMIT");
        return v == nullptr || std::atoi(v) != 0;
    }();
    return on;
#endif
}

bool mapped(size_t bytes, void** h, void** d) {
#if defined(STRATA_USE_HIP)
    if (g_coherent) {
        if (hipHostMalloc(h, bytes, hipHostMallocMapped | hipHostMallocCoherent |
                                        (peer_portable() ? hipHostMallocPortable : 0)) != hipSuccess)
            return false;
        std::memset(*h, 0, bytes);
        return cudaHostGetDevicePointer(d, *h, 0) == cudaSuccess;
    }
#endif
    if (strata::core::host_alloc_guarded(h, bytes, cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess) return false;   // portable: safe for any peer GPU / strict Linux IOMMU mapping
    std::memset(*h, 0, bytes);
    return cudaHostGetDevicePointer(d, *h, 0) == cudaSuccess;
}

strata::kernels::QsaShapes shapes_of(const ModelGeometry& g) { return qsa_shapes(g); }

const WeightRef* need(const LayerView& v, const char* suffix, std::string& err) {
    const WeightRef* r = v.get(suffix);
    if (r == nullptr && err.empty()) err = v.name(suffix) + " is missing";
    return r;
}

bool native_of(const WeightRef* w, const std::string& name, std::string& err) {
    if (w == nullptr) return false;
    if (w->native_data == nullptr) {
        err = "verify: " + name + " is not served natively (run with --native)";
        return false;
    }
    return true;
}

}  // namespace

namespace {
std::atomic<const Verifier*> g_diag_verifier{nullptr};
void diag_active_verifier(std::FILE* f) {
    if (const Verifier* v = g_diag_verifier.load()) v->diag(f);
}
// #267: every live verifier (a layer split has one per stage), for the release before the engine ends
constexpr int kLiveMax = 16;
std::atomic<Verifier*> g_live[kLiveMax];
#if defined(STRATA_Q4_LITE) && !defined(STRATA_USE_HIP) && !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_SYCL) && CUDART_VERSION >= 12030
// The set-aside is context-wide. Save the driver's effective size and permit
// only one single-device verifier to change it at a time.
static std::atomic_flag gdn_l2_in_use = ATOMIC_FLAG_INIT;

static size_t reserve_gdn_l2(int device, size_t window, size_t& previous, size_t& active) {
    const char* raw = std::getenv("STRATA_GDN_L2_MIB");
    if (!raw || !window) return 0;
    char* end = nullptr;
    const long mib = std::strtol(raw, &end, 10);
    if (*end || mib <= 0 || mib > 32) return 0;
    cudaDeviceProp p{};
    if (cudaGetDeviceProperties(&p, device) != cudaSuccess ||
        p.major != 8 || p.minor != 9 || p.multiProcessorCount != 66 ||
        !p.persistingL2CacheMaxSize || window > size_t(p.accessPolicyMaxWindowSize)) return 0;
    const size_t bytes = std::min({size_t(mib) << 20, window, size_t(p.persistingL2CacheMaxSize)});
    if (gdn_l2_in_use.test_and_set()) return 0;
    if (cudaDeviceGetLimit(&previous, cudaLimitPersistingL2CacheSize) == cudaSuccess &&
        cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, std::max(bytes, previous)) == cudaSuccess) {
        // The driver can round the requested size to a hardware-supported value.
        if (cudaDeviceGetLimit(&active, cudaLimitPersistingL2CacheSize) == cudaSuccess && active)
            return std::min(active, bytes);
        (void) cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, previous);
    }
    (void) cudaGetLastError();
    gdn_l2_in_use.clear();
    return 0;
}

// Set the window on captured GDN nodes only. The graph can contain several streams.
static size_t set_gdn_l2_window(cudaGraph_t graph, float* state, size_t window, size_t bytes) {
    size_t n = 0, applied = 0;
    if (cudaGraphGetNodes(graph, nullptr, &n) != cudaSuccess || !n) return 0;
    std::vector<cudaGraphNode_t> nodes(n);
    if (cudaGraphGetNodes(graph, nodes.data(), &n) != cudaSuccess) return 0;
    cudaKernelNodeAttrValue attr{};
    attr.accessPolicyWindow.base_ptr = state;
    attr.accessPolicyWindow.num_bytes = window;
    attr.accessPolicyWindow.hitRatio = float(bytes) / float(window);
    attr.accessPolicyWindow.hitProp = cudaAccessPropertyPersisting;
    attr.accessPolicyWindow.missProp = cudaAccessPropertyNormal;
    for (auto node : nodes) {
        cudaGraphNodeType type{};
        cudaKernelNodeParams params{};
        const char* name = nullptr;
        if (cudaGraphNodeGetType(node, &type) != cudaSuccess || type != cudaGraphNodeTypeKernel ||
            cudaGraphKernelNodeGetParams(node, &params) != cudaSuccess ||
            cudaFuncGetName(&name, params.func) != cudaSuccess || !name || !std::strstr(name, "gdn")) continue;
        if (cudaGraphKernelNodeSetAttribute(node, cudaKernelNodeAttributeAccessPolicyWindow, &attr) == cudaSuccess)
            ++applied;
    }
    return applied;
}
#endif
void release_live_verifiers(std::FILE* f) {
    for (auto& slot : g_live)
        if (Verifier* v = slot.load()) {
#ifdef STRATA_Q4_LITE
            const bool was_active = v->in_flight();
#endif
            const Clock::time_point t0 = Clock::now();
            const bool done = v->release_gpu_waits(5000);
            if (f != nullptr) {
#ifdef STRATA_Q4_LITE
                if (!was_active && done) {
                    std::fprintf(f, "strata: no verify window was in flight (#267; stall occurred outside Verifier, e.g. during prompt prefill)\n");
                } else
#endif
                std::fprintf(f, "strata: released the verify window's GPU waits (#267): the GPU %s\n",
                             done ? ("finished in " + std::to_string((long long) ms_since(t0)) + " ms").c_str()
                                  : "did not finish within 5 s");
            }
        }
    if (f != nullptr) std::fflush(f);
}
// the same, silent, with one bound for all of them (kfd_quiet.hpp, EXIT: an integrated gfx11's stop on a signal)
bool release_live_verifiers_within(int ms) {
    const Clock::time_point t0 = Clock::now();
    bool all = true;
    for (auto& slot : g_live)
        if (Verifier* v = slot.load()) {
            const int64_t left = (int64_t) ms - (int64_t) ms_since(t0);
            if (!v->release_gpu_waits(left > 0 ? (int) left : 0)) all = false;
        }
    return all;
}
// #649: the host side of STRATA_VERIFY_TRACE - a ring of the last kTraceN handshake events of every verifier
struct TraceEv {
    int64_t t_ns;
    const void* who;
    int64_t window, step, layer, aux;
    uint32_t seq, flag, a, b;
    const char* what;
};
constexpr uint64_t kTraceN = 4096;
TraceEv g_trace_ring[kTraceN];
std::atomic<uint64_t> g_trace_next{0};
int64_t trace_now_ns() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now().time_since_epoch()).count();
}
std::string released_note(bool drained) {
    return drained ? "; its GPU waits were released and the GPU finished (#267)"
                   : "; its GPU waits were released but the GPU did not finish within 5 s (#267)";
}
// #267 test hook: STRATA_TEST_VERIFY_STALL=N withholds the last layer's flag in the N-th window (1-based), so the
// GPU spins on a flag nobody raises - the bounded window wait and the release are then what ends it.  Unset: never.
const int64_t g_test_stall = [] {
    const char* e = std::getenv("STRATA_TEST_VERIFY_STALL");
    return e != nullptr ? (int64_t) std::atoll(e) : (int64_t) 0;
}();
// The overlapped split's hand-off wait on the GPU is bounded: STRATA_SPLIT_WAIT_MS (default 30000, 0 = no bound).
// The host's own per-layer wait (20 s, #267) normally ends a stalled window first; this bound is the backstop for
// a host that is gone (a killed process must not leave a kernel spinning on its card).
const unsigned long long g_split_wait_ns = [] {
    const char* e = std::getenv("STRATA_SPLIT_WAIT_MS");
    return (unsigned long long) (e != nullptr ? std::atoll(e) : 30000) * 1000000ull;
}();
// test hook: STRATA_TEST_HANDOFF_DROP=N - the writing stage's N-th window (1-based) leaves its hand-off flag down, as
// if the publish were lost; the reading stage's bounded wait (or the host's) must then end the window cleanly.
const int64_t g_test_drop = [] {
    const char* e = std::getenv("STRATA_TEST_HANDOFF_DROP");
    return e != nullptr ? (int64_t) std::atoll(e) : (int64_t) 0;
}();
}  // namespace

bool Verifier::release_gpu_waits(int timeout_ms) {
    released_.store(true);
    trace_ev("RELEASE", -1, -1, timeout_ms);
    // the words the spin kernels read (wait_flag_ge, wait_flag_ge_or) are mapped host memory, so a store here
    // reaches them with no API call; UINT32_MAX is past every ring.  (E-6's skip words are device memory, but
    // wait_flag_ge_or also returns on its flag.)  A host function raising flag B later only raises.
    for (uint32_t* p : {h_flag_, h_flagA_, h_flagB_, hflag_in_h_})   // + an overlapped split's hand-off wait
        if (p != nullptr) *(volatile uint32_t*) p = UINT32_MAX;
    // an autonomous peer window (STRATA_PEER_AUTONOMOUS): the second card's wait kernels spin on the doorbell word h_seq_, which the
    // graph's doorbell kernels increment (UINT32_MAX + 1 would wrap to 0): a value far past every ring that survives the increments
    if (peer_autonomous_ && h_seq_ != nullptr) *(volatile uint32_t*) h_seq_ = 0x40000000u;
    std::atomic_thread_fence(std::memory_order_seq_cst);
    strata_store_fence();
    const OnDevice on_device(device_);
    const Clock::time_point t0 = Clock::now();
    for (cudaStream_t s : {cs_, copy_}) {
        if (s == nullptr) continue;
        while (cudaStreamQuery(s) == cudaErrorNotReady) {
            // An in-flight cuStreamWriteValue32 on copy_ (STRATA_FLAGB_MEMOP=1) is an unconditional store
            // and can overwrite UINT32_MAX back down to an earlier layer's want; re-raise so cs_ cannot re-hang.
            if (h_flagB_ != nullptr && *(volatile uint32_t*) h_flagB_ != UINT32_MAX) {
                *(volatile uint32_t*) h_flagB_ = UINT32_MAX;
                std::atomic_thread_fence(std::memory_order_seq_cst);
                strata_store_fence();
            }
            if (ms_since(t0) > timeout_ms) {
                trace_ev("RELEASE-NOT-DRAINED", -1, -1, (int64_t) ms_since(t0));
                return false;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
    }
    trace_ev("RELEASE-DRAINED", -1, -1, (int64_t) ms_since(t0));   // aux: ms the GPU took to finish once released
    return true;
}

void Verifier::trace_ev(const char* what, int64_t step, int64_t layer, int64_t aux) const {
    if (!g_trace) return;
    auto rd = [](const uint32_t* p) { return p ? *(const volatile uint32_t*) p : 0u; };
    TraceEv& e = g_trace_ring[g_trace_next.fetch_add(1) % kTraceN];
    e = {trace_now_ns(), this, windows, step, layer, aux, rd(h_seq_), rd(h_flag_), rd(h_flagA_), rd(h_flagB_), what};
}

void Verifier::trace_dump(std::FILE* f) const {
    if (!g_trace || f == nullptr) return;
    static const char* names[kProfPer] = {"pre", "hc-read0", "qkv gemv", "conv", "ab", "z", "rec", "kv-idx",
                                          "k/v rope", "kv append", "q", "scores+topk", "kv-resolve", "attention",
                                          "gate", "", "out-proj", "router+ring", "shared", "waitA", "VRAM hits", "waitB",
                                          "PCIe grp", "waitCPU", "combine", "", "head", "", "", "", "", "", "", "router done"};
    const uint64_t end = g_trace_next.load();
    const uint64_t n = end < 160 ? end : 160;
    std::fprintf(f, "strata verify trace (#649): the last %llu handshake events (host clock, us before the last; "
                    "words: seq = GPU rang, flag = CPU served, A = plan, B = copies)\n", (unsigned long long) n);
    const int64_t t_last = n ? g_trace_ring[(end - 1) % kTraceN].t_ns : 0;
    for (uint64_t i = end - n; i < end; ++i) {
        const TraceEv& e = g_trace_ring[i % kTraceN];
        if (e.what == nullptr) continue;
        std::fprintf(f, "  %10.1f %-20s v%p window %lld step %lld layer %lld aux %lld | seq %u flag %u A %u B %u\n",
                     (double) (t_last - e.t_ns) / 1000.0, e.what, e.who, (long long) e.window, (long long) e.step,
                     (long long) e.layer, (long long) e.aux, e.seq, e.flag, e.a, e.b);
    }
    if (trace_h_ == nullptr || g_ == nullptr) return;
    // the breadcrumbs: every stamp point the GPU passed in this window (ns of the GPU clock after the window's first)
    unsigned long long t0 = ~0ull;
    for (size_t i = 0; i < trace_n_; ++i) {
        const unsigned long long t = *(const volatile unsigned long long*) (trace_h_ + i);
        if (t != 0 && t < t0) t0 = t;
    }
    if (t0 == ~0ull) {
        std::fprintf(f, "strata verify trace: no GPU breadcrumb in this window (the GPU never started it)\n");
        return;
    }
    int64_t last_l = -1;
    for (int64_t l = 0; l <= g_->n_layers; ++l)
        for (int i = 0; i < kProfPer; ++i)
            for (int grp = 0; grp < 2; ++grp)
                if (trace_h_[(size_t) ((l * kProfPer + i) * 2 + grp)] != 0) last_l = l;
    std::fprintf(f, "strata verify trace: GPU breadcrumbs (us after the window's first), the GPU got as far as layer "
                    "%lld:\n", (long long) last_l);
    for (int64_t l = std::max<int64_t>(0, last_l - 2); l <= std::min<int64_t>(g_->n_layers, last_l + 1); ++l)
        for (int grp = 0; grp < 2; ++grp) {
            std::string line;
            char b[64];
            for (int i = 0; i < kProfPer; ++i) {
                const unsigned long long t = trace_h_[(size_t) ((l * kProfPer + i) * 2 + grp)];
                if (t == 0) continue;
                std::snprintf(b, sizeof b, " %s(%d)=%.1f", names[i], i, (double) (t - t0) / 1000.0);
                line += b;
            }
            if (!line.empty())
                std::fprintf(f, "  layer %lld group %d:%s\n", (long long) l, grp, line.c_str());
        }
    std::fflush(f);
}

void Verifier::diag(std::FILE* f) const {
    auto rd = [](const uint32_t* p) { return p ? *(const volatile uint32_t*) p : 0u; };
    // #251: outside a verify stage these are the LAST window's numbers (it finished), not the stalled work's
    const char* where = progress().where.load();
    const bool current = where != nullptr && std::strncmp(where, "verify window", 13) == 0;
    std::fprintf(f, "  verify window%s: %d tokens at position %lld, host at layer step %u; the GPU rang %u; flags: "
                    "served %u, plan (A) %u, copies (B) %u\n", current ? "" : " (last window, not the current stage)",
                 last_t_, (long long) last_pos0_, cur_layer_ + 1, rd(h_seq_), rd(h_flag_), rd(h_flagA_), rd(h_flagB_));
    trace_dump(f);   // #649: STRATA_VERIFY_TRACE=1 only
}


Verifier::~Verifier() {
#if defined(STRATA_GPU_METAL)
    strata::metal_engine::window_destroy(metal_);
    metal_ = nullptr;
#endif
    const Verifier* self = this;
    g_diag_verifier.compare_exchange_strong(self, nullptr);
    for (auto& slot : g_live) {
        Verifier* me = this;
        slot.compare_exchange_strong(me, nullptr);
    }
    if (cs_) cudaStreamSynchronize(cs_);
    if (sh_cs_) cudaStreamSynchronize(sh_cs_);
    if (pcie_cs_) cudaStreamSynchronize(pcie_cs_);
#if defined(STRATA_Q4_LITE) && defined(STRATA_Q4_SM120_FILL)
    if (loader_cs_) cudaStreamSynchronize(loader_cs_);
#endif
    if (pc_cs_) cudaStreamSynchronize(pc_cs_);
#ifdef STRATA_WITH_LOOP
    if (bypass_loaded_) select_loop_bypass(false);
#endif
    for (auto& row : exec_)
        for (auto& e : row)
            if (e) cudaGraphExecDestroy(e);
    for (auto& row : exec_nr_)
        for (auto& e : row)
            if (e) cudaGraphExecDestroy(e);
    for (auto& row : exec_tree_)
        for (auto& e : row)
            if (e) cudaGraphExecDestroy(e);
    for (auto& row : exec_tree_nr_)
        for (auto& e : row)
            if (e) cudaGraphExecDestroy(e);
    if (commit_tree_exec_) cudaGraphExecDestroy(commit_tree_exec_);
#ifdef STRATA_WITH_LOOP
    for (size_t v = 0; v < cyc_graphs_.size(); ++v) {   // (the loaded visit's graphs are exec_ / exec_nr_ above)
        if ((int) v == cyc_loaded_) continue;
        for (auto* tab : {&cyc_graphs_[v].exec, &cyc_graphs_[v].exec_nr})
            for (auto& row : *tab)
                for (auto& e : row)
                    if (e) cudaGraphExecDestroy(e);
    }
    for (auto* tab : {&bypass_graphs_.exec, &bypass_graphs_.exec_nr})
        for (auto& row : *tab)
            for (auto& e : row)
                if (e) cudaGraphExecDestroy(e);
#endif
    if (commit_exec_) cudaGraphExecDestroy(commit_exec_);
#ifdef STRATA_WITH_LOOP
    if (bypass_commit_exec_) cudaGraphExecDestroy(bypass_commit_exec_);
#endif
    for (auto& kv : exec_bm_)
        if (kv.second) cudaGraphExecDestroy(kv.second);
    for (auto& kv : commit_bm_)
        if (kv.second) cudaGraphExecDestroy(kv.second);
    for (auto& kv : single_slot_bm_)
        if (kv.second.exec) cudaGraphExecDestroy(kv.second.exec);
    for (auto& kv : single_slot_commit_bm_)
        if (kv.second.exec) cudaGraphExecDestroy(kv.second.exec);
    if (arena_b_) cudaFree(arena_b_);
    if (h_commitb_) cudaFreeHost(h_commitb_);
    for (auto* m : {&save_bm_, &dcommit_bm_})
        for (auto& kv : *m)
            if (kv.second) cudaGraphExecDestroy(kv.second);
    if (dc_arena_) cudaFree(dc_arena_);
    if (h_commitd_) cudaFreeHost(h_commitd_);
    if (qcnt_) cudaFree(qcnt_);
    if (d_spec_) cudaFree(d_spec_);
    if (tap_file_) std::fclose(tap_file_);
#if !defined(STRATA_GPU_METAL)   // (on Metal tap_dev_ is the window's unified-memory buffer, not an allocation of this object)
    if (tap_dev_) cudaFree(tap_dev_);
#endif
    if (tap_scratch_) cudaFree(tap_scratch_);
    if (h_tap_) cudaFreeHost(h_tap_);
    if (tap_ready_ev_) cudaEventDestroy(tap_ready_ev_);
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_SYCL) && !defined(SYCL_LANGUAGE_VERSION)
    if (cs_ && cs_ != ext_stream_) strata::kernels::qsa_e12_decode_release_scratch(device_, cs_);
    if (side_) strata::kernels::qsa_e12_decode_release_scratch(device_, side_);
    for (cudaStream_t s : df_side_)
        if (s) strata::kernels::qsa_e12_decode_release_scratch(device_, s);
#endif
    if (tap_ev_) cudaEventDestroy(tap_ev_);
    if (tap_cs_) cudaStreamDestroy(tap_cs_);
    if (logit_bias_device_) cudaFree(logit_bias_device_);
    for (float* b : slot_bias_dev_) if (b) cudaFree(b);
    if (slot_hist_d_) cudaFree(slot_hist_d_);
    if (slot_hist_h_) cudaFreeHost(slot_hist_h_);
#if defined(STRATA_Q4_LITE) && !defined(STRATA_USE_HIP) && !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_SYCL) && CUDART_VERSION >= 12030
    if (gdn_l2_bytes_) {
        const OnDevice on(device_);
        size_t active = 0;
        if (gdn_l2_active_ != gdn_l2_previous_ &&
            cudaDeviceGetLimit(&active, cudaLimitPersistingL2CacheSize) == cudaSuccess && active == gdn_l2_active_) {
            (void) cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, gdn_l2_previous_);
        }
        gdn_l2_in_use.clear();
    }
#endif
    if (cs_ && cs_ != ext_stream_) cudaStreamDestroy(cs_);   // set_stream: the stage's stream, shared, not ours
    if (sh_cs_) cudaStreamDestroy(sh_cs_);
    if (pcie_cs_) cudaStreamDestroy(pcie_cs_);
#if defined(STRATA_Q4_LITE) && defined(STRATA_Q4_SM120_FILL)
    if (loader_cs_) cudaStreamDestroy(loader_cs_);
    if (ev_loader_) cudaEventDestroy(ev_loader_);
#endif
    if (pcie_fork_) cudaEventDestroy(pcie_fork_);
    if (pcie_join_) cudaEventDestroy(pcie_join_);
    if (pc_cs_) cudaStreamDestroy(pc_cs_);
    if (ev_pc_fork_) cudaEventDestroy(ev_pc_fork_);
    if (ev_pc_join_) cudaEventDestroy(ev_pc_join_);
    if (copy_) { cudaStreamSynchronize(copy_); cudaStreamDestroy(copy_); }
    if (side_) cudaStreamDestroy(side_);
    if (side2_) cudaStreamDestroy(side2_);
    for (cudaEvent_t e : {mfork_, mjoin_, pfork_, pjoin_})
        if (e) cudaEventDestroy(e);
    if (commit_done_) cudaEventDestroy(commit_done_);
#if !defined(STRATA_USE_HIP) && !defined(__HIPCC__) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_SYCL) && defined(CUDART_VERSION) && CUDART_VERSION >= 11010
    if (taps_ready_ev_) cudaEventDestroy(taps_ready_ev_);
#endif
    if (ev_done_) cudaEventDestroy(ev_done_);
    if (ev_commit_) cudaEventDestroy(ev_commit_);
    if (prof_pin_) cudaFreeHost(prof_pin_);
    if (ev_fork_) cudaEventDestroy(ev_fork_);
    if (ev_join_) cudaEventDestroy(ev_join_);
    for (cudaStream_t s : df_side_)
        if (s) cudaStreamDestroy(s);
    if (df_fork_) cudaEventDestroy(df_fork_);
    for (cudaEvent_t e : df_join_)
        if (e) cudaEventDestroy(e);
    if (arena_) cudaFree(arena_);
    if (d_host_alias_) cudaFree(d_host_alias_);
    if (skip_) cudaFree(skip_);
    if (slot_off_d_) cudaFree(slot_off_d_);
    if (mk_counters_) cudaFree(mk_counters_);
    if (hcount_d_) cudaFree(hcount_d_);
    void* hosts[] = {h_tok_, h_step_, h_pos_, h_commit_, h_tree_parent_, h_tree_anc_, h_tree_commit_, h_ple_, h_out_, h_x_, h_ids_, h_w_, h_seq_, h_flag_, h_ymiss_,
#ifdef STRATA_WITH_LOOP
                     h_flagA_, h_plan_, h_flagB_, h_plan_err_, h_nf_, herr_h_, hdrop_h_, h_bal_, h_mk_stall_, h_dev_skip_, h_cd_omega_};
#else
                     h_flagA_, h_plan_, h_flagB_, h_plan_err_, h_nf_, herr_h_, hdrop_h_, h_bal_, h_mk_stall_, h_dev_skip_};
#endif
    for (void* h : hosts)
        if (h) cudaFreeHost(h);
}

void Verifier::set_peer(PeerExperts* peer, int parity) {
    peer_ = peer;
    parity_ = parity;
    if (peer_ != nullptr && peer_->valid()) {
        device_pcie_fill_ = false;
        device_pcie_fill_solo_ = false;
        device_pcie_fill_batch_ = false;
    }
    if (peer_ != nullptr && peer_->valid() && peer_->autonomous()) {
        peer_autonomous_ = true;
        if (!all_resident_ && !always_publish_) {
            device_plan_ = true;
            if (skip_ == nullptr && device_ >= 0) {
                const OnDevice on_dev(device_);
                if (cudaMalloc((void**) &skip_, 64) == cudaSuccess) {
                    cudaMemset(skip_, 0, 64);
                }
            }
        }
    } else {
        peer_autonomous_ = false;
    }
}

int Verifier::tap_total() const {
    if (g_ == nullptr) return 0;
    return strata::core::tap_plan::total(tap_req_, (int) g_->n_layers);
}

bool Verifier::tapping_chain() const {
    if (g_ == nullptr || tap_req_.empty()) return false;
    int have = 0;
    for (const Verifier* v = this; v != nullptr; v = v->next_) {
        have += (int) v->tap_layers_.size();
        if (v->tap_layers_.size() > 0 && !v->tap_on_) return false;
        if (v->le_ >= g_->n_layers) break;
    }
    return have == tap_total();
}

bool Verifier::gather_taps_host(float* dst, int row0, int rows, std::string& err) {
    const int64_t N = g_->n_embd;
    const int nt_all = tap_total();
    for (Verifier* v = this; v != nullptr; v = v->next_) {
        if (!v->tap_layers_.empty() && v->tap_on_) {
            const OnDevice on_stage(v->device_);
            if (v->tap_cs_ == nullptr &&
                (!((v->green_ != nullptr && v->green_->active()) ? v->green_->create_decode_stream(&v->tap_cs_, 0) : (cudaStreamCreateWithFlags(&v->tap_cs_, cudaStreamNonBlocking) == cudaSuccess)) ||
                 cudaEventCreateWithFlags(&v->tap_ev_, cudaEventDisableTiming) != cudaSuccess)) {
                err = "verify: the tap gather stream could not be created";
                return false;
            }
            int slot0 = strata::core::tap_plan::slot0(tap_req_, tap_block_ ? strata::core::tap_plan::Style::BlockInput : strata::core::tap_plan::Style::Output,
                                                      (int) v->lb_, (int) g_->n_layers);
            const int64_t nv = (int64_t) v->tap_layers_.size();
            for (int r = 0; r < rows; ++r) {
                const cudaError_t ce = cudaMemcpyAsync(dst + ((size_t) r * (size_t) nt_all + (size_t) slot0) * (size_t) N,
                                                       v->tap_dev_ + (size_t) (row0 + r) * (size_t) (nv * N), (size_t) (nv * N) * 4,
                                                       cudaMemcpyDeviceToHost, v->tap_cs_);
                if (ce != cudaSuccess) { err = std::string("verify: the tap gather to the host: ") + cudaGetErrorString(ce); return false; }
            }
            if (cudaStreamSynchronize(v->tap_cs_) != cudaSuccess) { err = "verify: the tap gather to the host did not finish"; return false; }
        }
        if (v->le_ >= g_->n_layers) break;
    }
    return true;
}

void Verifier::set_split_tap_forward(float* landing, int landing_device) {
    tap_fwd_landing_ = landing;
    tap_fwd_dev_ = landing_device;
    tap_fwd_rows_ = 0;
    if (next_ != nullptr) next_->set_split_tap_forward(landing, landing_device);
}

void Verifier::forward_stage_taps(int rows, bool wait_cs) {
    tap_fwd_rows_ = 0;
    if (tap_fwd_landing_ == nullptr || !tap_on_ || tap_layers_.empty() || device_ == tap_fwd_dev_ || batch_rec_ || rows <= 0) return;
    if (!strata::core::p2p_topology_safe(device_, tap_fwd_dev_)) return;   // defer to host-staged gather_taps under strict IOMMU / PHB
    const OnDevice on_stage(device_);
    if (tap_cs_ == nullptr &&
        (cudaStreamCreateWithFlags(&tap_cs_, cudaStreamNonBlocking) != cudaSuccess ||
         cudaEventCreateWithFlags(&tap_ev_, cudaEventDisableTiming) != cudaSuccess)) {
        (void) cudaGetLastError();
        return;
    }
    if (wait_cs) {
        if (tap_ready_ev_ == nullptr && cudaEventCreateWithFlags(&tap_ready_ev_, cudaEventDisableTiming) != cudaSuccess) {
            (void) cudaGetLastError();
            return;
        }
        if (cudaEventRecord(tap_ready_ev_, cs_) != cudaSuccess || cudaStreamWaitEvent(tap_cs_, tap_ready_ev_, 0) != cudaSuccess) {
            (void) cudaGetLastError();
            return;
        }
    }
    const int64_t N = g_->n_embd;
    const int nt_all = tap_total();
    const int slot0 = strata::core::tap_plan::slot0(tap_req_, tap_block_ ? strata::core::tap_plan::Style::BlockInput : strata::core::tap_plan::Style::Output,
                                                    (int) lb_, (int) g_->n_layers);
    const int64_t nv = (int64_t) tap_layers_.size();
    // #11669: never invoke cudaMemcpyPeerAsync across GPUs when P2P topology/card guard disallows it
    // (e.g. non-P2P Pascal sm_61 / strict Linux IOMMU); fall back to gather_taps()'s host-staged path.
    if (device_ != tap_fwd_dev_ && !strata::core::p2p_topology_safe(device_, tap_fwd_dev_)) return;
    for (int r = 0; r < rows; ++r) {
        const float* src = tap_dev_ + (size_t) r * (size_t) (nv * N);
        float* dst = tap_fwd_landing_ + ((size_t) r * (size_t) nt_all + (size_t) slot0) * (size_t) N;
        const cudaError_t ce = device_ == tap_fwd_dev_
            ? cudaMemcpyAsync(dst, src, (size_t) (nv * N) * 4, cudaMemcpyDeviceToDevice, tap_cs_)
            : cudaMemcpyPeerAsync(dst, tap_fwd_dev_, src, device_, (size_t) (nv * N) * 4, tap_cs_);
        if (ce != cudaSuccess) {
            (void) cudaGetLastError();
            return;
        }
    }
    if (cudaEventRecord(tap_ev_, tap_cs_) != cudaSuccess) {
        (void) cudaGetLastError();
        return;
    }
    tap_fwd_rows_ = rows;
}

bool Verifier::gather_taps(float* landing, int landing_device, int row0, int rows, int dst_row0, cudaStream_t wait_stream, std::string& err) {
    const int64_t N = g_->n_embd;
    const int nt_all = tap_total();
    for (Verifier* v = this; v != nullptr; v = v->next_) {
        if (!v->tap_layers_.empty() && v->tap_on_) {
            const bool eager_hit = v->tap_fwd_landing_ == landing && v->tap_fwd_dev_ == landing_device &&
                                   row0 == 0 && dst_row0 == 0 && rows <= v->tap_fwd_rows_ && v->tap_ev_ != nullptr;
            v->tap_fwd_rows_ = 0;
            if (eager_hit) {
                const OnDevice on_dst(landing_device);
                if (cudaStreamWaitEvent(wait_stream, v->tap_ev_, 0) != cudaSuccess) {
                    err = "verify: the drafter stream cannot wait on an eagerly forwarded stage's taps";
                    return false;
                }
                if (v->le_ >= g_->n_layers) break;
                continue;
            }
            const OnDevice on_stage(v->device_);
            if (v->tap_cs_ == nullptr &&
                (!((v->green_ != nullptr && v->green_->active()) ? v->green_->create_decode_stream(&v->tap_cs_, 0) : (cudaStreamCreateWithFlags(&v->tap_cs_, cudaStreamNonBlocking) == cudaSuccess)) ||
                 cudaEventCreateWithFlags(&v->tap_ev_, cudaEventDisableTiming) != cudaSuccess)) {
                err = "verify: the tap gather stream could not be created";
                return false;
            }
            // this stage's first tap among all of them: the requested layers below its first layer (core/tap_plan.hpp maps both styles)
            int slot0 = strata::core::tap_plan::slot0(tap_req_, tap_block_ ? strata::core::tap_plan::Style::BlockInput : strata::core::tap_plan::Style::Output,
                                                      (int) v->lb_, (int) g_->n_layers);
            const int64_t nv = (int64_t) v->tap_layers_.size();
            if (v->device_ != landing_device && !strata::core::p2p_topology_safe(v->device_, landing_device)) {
                const size_t row_bytes = (size_t) (nv * N) * 4;
                std::vector<uint8_t> stage((size_t) rows * row_bytes);
                for (int r = 0; r < rows; ++r) {
                    const float* src = v->tap_dev_ + (size_t) (row0 + r) * (size_t) (nv * N);
                    const cudaError_t ce = cudaMemcpyAsync(stage.data() + (size_t) r * row_bytes, src, row_bytes, cudaMemcpyDeviceToHost, v->tap_cs_);
                    if (ce != cudaSuccess) { err = std::string("verify: the tap gather D2H copy: ") + cudaGetErrorString(ce); return false; }
                }
                const cudaError_t se = cudaStreamSynchronize(v->tap_cs_);
                if (se != cudaSuccess) { err = std::string("verify: the tap gather D2H sync: ") + cudaGetErrorString(se); return false; }
                const OnDevice on_dst(landing_device);
                for (int r = 0; r < rows; ++r) {
                    float* dst = landing + ((size_t) (dst_row0 + r) * (size_t) nt_all + (size_t) slot0) * (size_t) N;
                    const cudaError_t ce = cudaMemcpyAsync(dst, stage.data() + (size_t) r * row_bytes, row_bytes, cudaMemcpyHostToDevice, wait_stream);
                    if (ce != cudaSuccess) { err = std::string("verify: the tap gather H2D copy: ") + cudaGetErrorString(ce); return false; }
                }
                const cudaError_t hs = cudaStreamSynchronize(wait_stream);
                if (hs != cudaSuccess) { err = std::string("verify: the tap gather H2D sync: ") + cudaGetErrorString(hs); return false; }
            } else {
                for (int r = 0; r < rows; ++r) {
                    const float* src = v->tap_dev_ + (size_t) (row0 + r) * (size_t) (nv * N);
                    float* dst = landing + ((size_t) (dst_row0 + r) * (size_t) nt_all + (size_t) slot0) * (size_t) N;
                    const cudaError_t ce = v->device_ == landing_device
                        ? cudaMemcpyAsync(dst, src, (size_t) (nv * N) * 4, cudaMemcpyDeviceToDevice, v->tap_cs_)
                        : cudaMemcpyPeerAsync(dst, landing_device, src, v->device_, (size_t) (nv * N) * 4, v->tap_cs_);
                    if (ce != cudaSuccess) { err = std::string("verify: the tap gather copy: ") + cudaGetErrorString(ce); return false; }
                }
                if (cudaEventRecord(v->tap_ev_, v->tap_cs_) != cudaSuccess) { err = "verify: the tap gather event"; return false; }
                const OnDevice on_dst(landing_device);
                if (cudaStreamWaitEvent(wait_stream, v->tap_ev_, 0) != cudaSuccess) { err = "verify: the drafter stream cannot wait on a stage's taps"; return false; }
            }
        }
        if (v->le_ >= g_->n_layers) break;
    }
    return true;
}

#if !defined(STRATA_USE_HIP) && !defined(__HIPCC__) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_SYCL) && defined(CUDART_VERSION) && CUDART_VERSION >= 11010
bool Verifier::enable_taps_ready_event(std::string& err) {
    if (taps_ready_ev_ != nullptr) return true;
    if (!tap_on_ || g_ == nullptr || lb_ != 0 || le_ != g_->n_layers || next_ != nullptr
#ifdef STRATA_WITH_LOOP
        || cyclic()
#endif
    ) {
        err = "verify: taps_ready_event requires single-stage tapping verifier";
        return false;
    }
    for (const auto& row : exec_)
        for (cudaGraphExec_t e : row)
            if (e != nullptr) { err = "verify: taps_ready_event must be enabled before graph capture"; return false; }
    for (const auto& row : exec_nr_)
        for (cudaGraphExec_t e : row)
            if (e != nullptr) { err = "verify: taps_ready_event must be enabled before graph capture"; return false; }
    const OnDevice on_device(device_);
    if (cudaEventCreateWithFlags(&taps_ready_ev_, cudaEventDisableTiming) != cudaSuccess) {
        err = std::string("verify: taps_ready_ev_ create: ") + cudaGetErrorString(cudaGetLastError());
        taps_ready_ev_ = nullptr;
        return false;
    }
    return true;
}
#endif

// STRATA_TAP_FILE: one record per row of the window: int32 position, int32 input token, then n_taps x n_embd floats
void Verifier::tap_write(int T, const int32_t* tokens, int64_t pos0) {
    if (tap_file_ == nullptr) return;
    const float* src = h_tap_;
    size_t per = tap_layers_.size() * (size_t) g_->n_embd;
    if (tap_split_) {   // a layer split - every stage's rows come to the host through the drafter's gather
        std::string gerr;
        if (!gather_taps_host(tap_split_host_.data(), 0, T, gerr)) { std::fprintf(stderr, "strata: STRATA_TAP_FILE (split): %s\n", gerr.c_str()); return; }
        src = tap_split_host_.data();
        per = (size_t) tap_total() * (size_t) g_->n_embd;
    }
    for (int t = 0; t < T; ++t) {
        const int32_t hdr[2] = {(int32_t) (pos0 + t), tokens[t]};
        std::fwrite(hdr, sizeof hdr, 1, tap_file_);
        std::fwrite(src + (size_t) t * per, sizeof(float), per, tap_file_);
    }
    std::fflush(tap_file_);
}

bool Verifier::set_logit_bias(const std::vector<float>& bias, std::string& err) {
    if (next_ && !next_->set_logit_bias(bias, err)) return false;
    if (le_ >= 0 && le_ < g_->n_layers) return true;   // (the Metal window never sets le_: -1 = the last stage)
    const OnDevice on_device(device_);
    if (!bias.empty() && bias.size() != (size_t) n_vocab_) {
        err = "logit_bias vocabulary size mismatch"; return false;
    }
    if (bias != logit_bias_host_ && !bias.empty()) {
        const size_t bytes = bias.size() * sizeof(float);
        if ((!logit_bias_device_ && cudaMalloc((void**) &logit_bias_device_, bytes) != cudaSuccess) ||
            cudaMemcpy(logit_bias_device_, bias.data(), bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
            err = "cannot upload logit_bias"; return false;
        }
    }
    logit_bias_host_ = bias;
    sampling_.logit_bias = bias.empty() ? nullptr : logit_bias_device_;
    return true;
}

int Verifier::select_graph(int64_t pos0, int T, bool trace) const {
    if (!split_topk_at_) return select_long_on() && pos0 + T >= select_long_at();
    const int split = qsa_use_split_graph(split_topk_at_, pos0, T, has_active_tree());
    if (trace && trace_topk_split()) {
        static thread_local int last = -1;
        if (last != split) {
            std::fprintf(stderr, "strata verify: topk graph=%d pos0=%lld T=%d at=%lld\n",
                         split, (long long) pos0, T, (long long) split_topk_at_);
            last = split;
        }
    }
    return split;
}

bool Verifier::init(const WeightTable& wt, const ModelGeometry& g, SessionState& ss, const VerifyHits& hits,
                    const NativeHead* head, int max_t, std::string& err) {
    g_diag_verifier.store(this);
    diag_verify_fn().store(&diag_active_verifier);
    for (auto& slot : g_live) {
        Verifier* none = nullptr;
        if (slot.load() == this || slot.compare_exchange_strong(none, this)) break;
    }
    release_gpu_fn().store(&release_live_verifiers);
    release_gpu_within_fn().store(&release_live_verifiers_within);
    cudaGetDevice(&device_);   // a layer split's stage on another GPU: its streams, graphs and buffers live there
#if defined(STRATA_MOE_PROVIDER) && STRATA_MOE_PROVIDER
    provider_ = providers_ ? providers_->at(device_) : nullptr;
    if (!provider_) { err = "verify: missing CUDA provider for stage"; return false; }
#endif
    rr_stats_ = route_resident_cfg().stats_on(device_);   // STRATA_ROUTE_RESIDENT: this GPU's counters, outside graph capture
    strata::kernels::fused_gr_check();   // once per card: which bitwise-equal hyper-connection read runs there
    strata::kernels::fused_gr_persist_init();   // opt-in STRATA_HC_PERSIST=1 (HIP)
    wt_ = &wt;
    g_ = &g;
    ss_ = &ss;
    hits_ = hits;
    head_ = head;
    max_t_ = max_t;
    sampling_.greedy = true;      // a fresh verifier samples greedily until set_sampling says otherwise
    sampling_.temperature = 0.0f;
#if defined(STRATA_GPU_METAL)
    if (metal_ == nullptr) metal_ = strata::metal_engine::window_create();
    // #879: last_stage() reads le_, and its default is set below only where the CUDA prepare runs; this branch
    // returns before that line, so without it the #879 gates (note_nonfinite's, and the host row scan's
    // nan_guard_on() && last_stage()) never open on the Mac and the guard silently stays off (#3287).
    if (le_ < 0) le_ = g.n_layers;
    if (!strata::metal_engine::window_init(metal_, g, ss, max_t, ss.qsa_states[ss.qsa_primary()].max_cells, &n_vocab_, err)) return false;
    if (!tap_req_.empty()) {   // DFlash2: the Metal window writes the taps itself (metal/src/engine/dflash2.inc); tap_dev() is its unified-memory buffer
        const float* tp = nullptr;
        if (!strata::metal_engine::window_taps(metal_, tap_req_, &tp, err, tap_block_)) return false;
        tap_layers_ = tap_req_;
        tap_dev_ = const_cast<float*>(tp);
        tap_on_ = true;
    }
    return true;
#endif
    // a window past kVerifyMaxT tokens runs as two token groups of at most kVerifyMaxT (record_window): the CPU experts
    // see one group at a time (and take a wider group as jobs of at most cpu::MAXT tokens)
    if (max_t < 2 || max_t > strata::kernels::kVerifyLongT) {
        err = "verify: the window must hold 2.." + std::to_string(strata::kernels::kVerifyLongT) + " tokens";
        return false;
    }
    if (hits.d_res == nullptr || hits.blob <= 0 || (hits.n_slots > 0 && hits.cache_base == nullptr)) {
        err = "verify: needs the profile-filled VRAM expert tier (--expert-profile and --expert-cache); with "
              "--expert-cache auto, no VRAM was left for it - the 'no VRAM is left for the expert cache' line above "
              "says how much is short and what makes room (a smaller --max-context, --kv q4_0, setup --draft-vocab en, "
              "images on the CPU)";
        return false;
    }
    std::string why;
    if (!layer_verify_compatible(why)) {
        err = "verify: " + why + " (the verify window reproduces the default native decode path)";
        return false;
    }
    if (!strata::kernels::fused_gr_supported(g.n_embd, g.hc, g.hc_lr) || ss.k != (int) strata::core::kCompiledGeometry.n_expert_used || g.ssm_state_size != 128 ||
        g.ssm_d_conv != 4) {
        err = "verify: geometry differs from the artifact's";
        return false;
    }
    if (le_ < 0) le_ = g.n_layers;
    if (lb_ < 0 || lb_ >= le_ || le_ > g.n_layers || (lb_ > 0 && hand_in_ == nullptr) ||
        (le_ < g.n_layers && hand_out_ == nullptr)) {
        err = "verify: the stage's layer range or its hand-off buffers are wrong";
        return false;
    }
#ifdef STRATA_WITH_LOOP
    if (cyclic()) {
        bool ok_c = !cyc_visits_.empty() && cyc_out_.size() == cyc_visits_.size();
        for (size_t j = 0; ok_c && j < cyc_visits_.size(); ++j) {
            const auto& v = cyc_visits_[j];
            ok_c = !v.steps.empty() && (v.embed || cyc_hand_in_ != nullptr) && (v.head || cyc_out_[j] != nullptr);
            for (const auto& s : v.steps) ok_c = ok_c && s.layer >= lb_ && s.layer < le_;
        }
        if (!ok_c) { err = "verify: the cyclic split's visits or their hand-off buffers are wrong"; return false; }
    }
#endif
    const WeightRef* wo = wt.find("output.weight");
    if (wo == nullptr) { err = "verify: output.weight is missing"; return false; }
    n_vocab_ = wo->ne1;

    const strata::kernels::QsaShapes s = shapes_of(g);
    cap_ = strata::kernels::qsa_selection_width(strata::kernels::kTopkMaxCells, s);
    max_blocks_ = ss.qsa_states[ss.qsa_primary()].max_cells / s.idx_block + 2;
    // Shared split scratch is only used by the single-stage, linear verifier.
    split_topk_at_ = 0;
    if (lb_ == 0 && le_ == g.n_layers && !hand_in_ && !hand_out_ && !next_ &&
        strata::kernels::qsa_split_capacity(max_blocks_)) {
#ifdef STRATA_WITH_LOOP
        if (!cyclic() && !strata::kernels::loop_adapter().loaded())
#endif
            split_topk_at_ = adaptive_split_topk_at(device_, ss.qsa_states[ss.qsa_primary()].max_cells);
    }
    attn_scratch_floats_ = (int64_t) strata::kernels::qsa_decode_attn_scratch_floats(cap_, s);

    const uint64_t T = (uint64_t) max_t, N = (uint64_t) g.n_embd, HC = (uint64_t) g.hc, K = (uint64_t) ss.k;
    const uint64_t C = (uint64_t) g.ssm_conv_channels, ZV = (uint64_t) g.ssm_value_dim, HV = (uint64_t) g.ssm_v_heads;
    const uint64_t NH = (uint64_t) g.n_head, HD = (uint64_t) g.head_dim, NKV = (uint64_t) g.n_head_kv;
    const uint64_t IQ = (uint64_t) g.idx_q_heads, ID = (uint64_t) g.idx_key_dim;
#ifdef STRATA_WITH_LOOP
    const uint64_t nG = (uint64_t) (g.n_gdn_layers() + strata::kernels::loop_extra_gdn_slots(0, g.n_layers, g.qsa_interval));
    const uint64_t nQ = (uint64_t) (g.n_qsa_layers() + strata::kernels::loop_extra_qsa_slots(0, g.n_layers, g.qsa_interval));
#else
    const uint64_t nG = (uint64_t) g.n_gdn_layers(), nQ = (uint64_t) g.n_qsa_layers();
#endif
    const uint64_t HS = (uint64_t) strata::kernels::NG_HIST * strata::kernels::NG_HC_DIM;
    const uint64_t TS = (uint64_t) (s.idx_block - 1) * ID;
    const int max_in = (int) std::max<uint64_t>(std::max<uint64_t>(N, ZV), NH * HD);

    // ---- mapped staging
    bool ok = mapped(T * 4, (void**) &h_tok_, (void**) &m_tok_) &&
              mapped(T * strata::kernels::kStepCount * 4, (void**) &h_step_, (void**) &m_step_) &&
              mapped(T * (NH + NKV + IQ) * 4, (void**) &h_pos_, (void**) &m_pos_) &&
              mapped((2 + T) * 4 + 16, (void**) &h_commit_, (void**) &m_commit_) &&
              mapped(2 * kTreeCap * 4, (void**) &h_tree_parent_, (void**) &m_tree_parent_) &&
              mapped(kTreeCap * 4, (void**) &h_tree_anc_, (void**) &m_tree_anc_) &&
              mapped(64 * 4, (void**) &h_tree_commit_, (void**) &m_tree_commit_) &&
              mapped(T * N * 4, (void**) &h_ple_, (void**) &m_ple_) &&
              mapped(T * 4 + 16, (void**) &h_out_, (void**) &m_out_) &&
              mapped((size_t) strata::kernels::kVerifyLongT * strata::kernels::kNonfiniteBlocks * 4, (void**) &h_nf_,
                     (void**) &m_nf_) &&
              mapped(T * N * 4, (void**) &h_x_, (void**) &m_x_) &&
              mapped(T * K * 4, (void**) &h_ids_, (void**) &m_ids_) &&
              mapped(T * K * 4, (void**) &h_w_, (void**) &m_w_) &&
              mapped(64, (void**) &h_seq_, (void**) &m_seq_) &&
              mapped(64, (void**) &h_flag_, (void**) &m_flag_) &&
              mapped(64, (void**) &h_flagA_, (void**) &m_flagA_) &&
              mapped(64, (void**) &h_flagB_, (void**) &m_flagB_) &&
              mapped(64, (void**) &h_plan_err_, (void**) &m_plan_err_) &&
              mapped(64, (void**) &h_mk_stall_, (void**) &m_mk_stall_) &&
              mapped(T * K * N * 4, (void**) &h_ymiss_, (void**) &m_ymiss_);
#ifdef STRATA_WITH_LOOP
    if (ok && strata::kernels::loop_adapter().loaded()) {
        const size_t cd_cap = ((size_t) T + 3u) & ~3u;   // copy_from_mapped copies multiples of 4 floats
        ok = mapped(cd_cap * 4, (void**) &h_cd_omega_, (void**) &m_cd_omega_);
        if (ok && h_cd_omega_ != nullptr) std::memset(h_cd_omega_, 0, cd_cap * 4);
    }
#endif
    if (!ok) { err = "verify: mapped staging allocation failed " + strata::core::pin_exhausted_hint(); return false; }
#if defined(STRATA_Q4_LITE) && !defined(STRATA_GPU_METAL)
    h_null_hits_ = strata::kernels::native_expert_null_hits_mapped(device_);
#endif
    if (h_mk_stall_ != nullptr) *h_mk_stall_ = 0u;
    if (g_megakernel() && mk_counters_ == nullptr) mk_counters_ = strata::kernels::mk_counters_alloc();
    // DFlash2 taps: set_taps (the drafter) or STRATA_TAP_FILE (the research dump); off, and nothing is allocated or captured, otherwise
    const char* tap_path = std::getenv("STRATA_TAP_FILE");
    if (tap_path != nullptr && tap_path[0] == '\0') tap_path = nullptr;
    // A layer split's stage taps the requested layers inside its own range [lb_, le_) into its own buffer [max_t][its taps][n_embd];
    // gather_taps() lands every stage's rows on the drafter's card.  The research dump (STRATA_TAP_FILE) needs the whole model in one verifier.
    const bool tap_whole = lb_ == 0 && le_ == g.n_layers;
    // on a layer split the research dump rides the drafter's mechanism - each stage keeps the requested layers of its
    // own range (tap_req_, as set_taps would), and the first stage owns the file and gathers the chain's rows to the host.
    // Not when a drafter already claimed the taps (tap_req_ set): its layers are its own.
    const char* tap_split_path = nullptr;
    if (!tap_whole) {
        if (tap_path != nullptr && tap_req_.empty()) {
            const char* tl = std::getenv("STRATA_TAP_LAYERS");
            std::string list = tl != nullptr && tl[0] != '\0' ? tl : "5,15,25,35,45";
            for (size_t i = 0; i < list.size();) {
                const size_t j = list.find(',', i);
                const int l = std::atoi(list.substr(i, j == std::string::npos ? std::string::npos : j - i).c_str());
                if (l >= 0 && l < g.n_layers - 1) tap_req_.push_back(l);
                if (j == std::string::npos) break;
                i = j + 1;
            }
            std::sort(tap_req_.begin(), tap_req_.end());
            tap_req_.erase(std::unique(tap_req_.begin(), tap_req_.end()), tap_req_.end());
            if (lb_ == 0 && !tap_req_.empty()) tap_split_path = tap_path;
            if (lb_ == 0 && tap_req_.empty())
                std::fprintf(stderr, "strata: STRATA_TAP_FILE ignored: STRATA_TAP_LAYERS names no layer in 0..%lld\n", (long long) (g.n_layers - 2));
        } else if (tap_path != nullptr && lb_ == 0) {
            std::fprintf(stderr, "strata: STRATA_TAP_FILE ignored: the drafter owns this layer split's taps\n");
        }
        tap_path = nullptr;
    }
    if (tap_path != nullptr || !tap_req_.empty()) {
        tap_layers_.clear();
        const auto style = tap_block_ ? strata::core::tap_plan::Style::BlockInput : strata::core::tap_plan::Style::Output;
        if (tap_path == nullptr) {
            tap_layers_ = strata::core::tap_plan::stage_layers(tap_req_, style, (int) lb_, (int) le_, (int) g.n_layers);
        } else {
            const char* tl = std::getenv("STRATA_TAP_LAYERS");
            std::string list = tl != nullptr && tl[0] != '\0' ? tl : "5,15,25,35,45";
            for (size_t i = 0; i < list.size();) {
                const size_t j = list.find(',', i);
                const int l = std::atoi(list.substr(i, j == std::string::npos ? std::string::npos : j - i).c_str());
                if (l >= 0 && l < g.n_layers - 1) tap_layers_.push_back(l);
                if (j == std::string::npos) break;
                i = j + 1;
            }
        }
        tap_slot_.assign((size_t) g.n_layers, -1);
        for (size_t i = 0; i < tap_layers_.size(); ++i) tap_slot_[(size_t) tap_layers_[i]] = (int) i;
        const size_t nt = tap_layers_.size();
        if (nt == 0 && tap_path == nullptr) {
            // a stage that holds none of the tapped layers: nothing to keep, nothing captured
        } else
        if (nt == 0 || cudaMalloc((void**) &tap_dev_, (size_t) T * nt * N * 4) != cudaSuccess ||
            (tap_path != nullptr && (cudaMalloc((void**) &tap_scratch_, (size_t) HC * N * 4) != cudaSuccess ||
                                     !mapped((size_t) T * nt * N * 4, (void**) &h_tap_, (void**) &m_tap_)))) {
            err = "verify: the DFlash2 tap buffers could not be allocated";
            return false;
        }
        if (tap_path != nullptr) {
            tap_file_ = std::fopen(tap_path, "wb");
            if (tap_file_ == nullptr) { err = std::string("verify: cannot write STRATA_TAP_FILE ") + tap_path; return false; }
            const int32_t hdr[4] = {0x50415453 /* 'STAP' */, 1, (int32_t) N, (int32_t) nt};
            std::fwrite(hdr, sizeof hdr, 1, tap_file_);
            for (int l : tap_layers_) { const int32_t v = l; std::fwrite(&v, sizeof v, 1, tap_file_); }
            std::fprintf(stderr, "strata: STRATA_TAP_FILE %s: %zu taps of %lld floats per row\n", tap_path, nt, (long long) N);
        }
        tap_on_ = true;
    }
    if (tap_split_path != nullptr) {
        const size_t nt_all = (size_t) tap_total();
        tap_file_ = std::fopen(tap_split_path, "wb");
        if (tap_file_ == nullptr) { err = std::string("verify: cannot write STRATA_TAP_FILE ") + tap_split_path; return false; }
        const int32_t hdr[4] = {0x50415453 /* 'STAP' */, 1, (int32_t) N, (int32_t) nt_all};
        std::fwrite(hdr, sizeof hdr, 1, tap_file_);
        for (int l : tap_req_) { const int32_t v = l; std::fwrite(&v, sizeof v, 1, tap_file_); }
        tap_split_host_.assign((size_t) T * nt_all * (size_t) N, 0.0f);
        tap_split_ = true;
        std::fprintf(stderr, "strata: STRATA_TAP_FILE %s: %zu taps of %lld floats per row (layer split: gathered from every stage)\n", tap_split_path, nt_all, (long long) N);
    }
#ifdef STRATA_WITH_LOOP
    if (bal_ != nullptr) {   // set_pcie_balance: four stamp words per (step, group)
        const size_t bal_n = std::max<size_t>((size_t) g.n_layers,
                                              strata::kernels::build_loop_schedule(g.n_layers, g.qsa_interval, lb_, le_).size());
        if (!mapped(bal_n * 2 * 4 * 8, (void**) &h_bal_, (void**) &m_bal_)) {
#else
    if (bal_ != nullptr) {   // set_pcie_balance: four stamp words per (layer, group)
        if (!mapped((size_t) g.n_layers * 2 * 4 * 8, (void**) &h_bal_, (void**) &m_bal_)) {
#endif
            err = "verify: mapped balance stamps allocation failed";
            return false;
        }
#ifdef STRATA_WITH_LOOP
        bal_p_.assign(bal_n * 2, 0.0);
        bal_nc_.assign(bal_n * 2, 0);
        bal_np_.assign(bal_n * 2, 0);
        bal_ok_.assign(bal_n * 2, 0);
#else
        bal_p_.assign((size_t) g.n_layers * 2, 0.0);
        bal_nc_.assign((size_t) g.n_layers * 2, 0);
        bal_np_.assign((size_t) g.n_layers * 2, 0);
        bal_ok_.assign((size_t) g.n_layers * 2, 0);
#endif
        bal_->on = true;
    }
    // the GPU plan: counts(4) | start(cap+1) | dst(cap) | tok(cap) | pad | ptr(cap u64) | ptr2(cap u64) | start2(cap+1)
    // | pad | dst2(staging_blobs_ u64)
    {
        staging_blobs_ = (strata::core::kqp_spill_enabled() && strata::core::kqp_spill_exact()) ? 64 : kStagingBlobs;
        const int64_t cap = (int64_t) (T * K);
        const int64_t i32 = 4 + (cap + 1) + cap + cap;
        const int64_t ptr_off = (i32 + 1) & ~1ll;
        dst2_off_ = (ptr_off + 4 * cap + (cap + 1) + 1 + 1) & ~1ll;
        plan_i32_ = dst2_off_ + 2 * staging_blobs_;
        if (!mapped((size_t) plan_i32_ * 4 * 2 + 64, (void**) &h_plan_, (void**) &m_plan_)) {
            err = "verify: mapped plan allocation failed " + strata::core::pin_exhausted_hint();
            return false;
        }
        sink_.counts = h_plan_;
        sink_.start = h_plan_ + 4;
        sink_.dst = sink_.start + cap + 1;
        sink_.tok = sink_.dst + cap;
        sink_.ptr = (unsigned long long*) (h_plan_ + ptr_off);
        sink_.ptr2 = sink_.ptr + cap;
        sink_.start2 = h_plan_ + ptr_off + 4 * cap;
        sink_.dst2 = (unsigned long long*) (h_plan_ + dst2_off_);
        sink_.cap = cap;
        sink_.publish = &Verifier::publish_plan;
        sink_.fetch = &Verifier::fetch_dma;
        sink_.ctx = this;
    }

#if defined(STRATA_HAVE_Q4S)
    // APR / Q4S: the rotated copy of the expert input (nat_xr_, T x N floats) where a layer's gate/up is
    // Hadamard-folded or Q4S FWHT-128 rotated; xm itself stays unrotated for shared experts, CPU doorbell, and taps.
    bool had_gu_any = false;
    bool q4s_any = false;
    {
        const auto& lay = strata::kernels::cpu::expert_layout();
        q4s_any = lay.sk;
        for (size_t l = 0; lay.native && l < lay.fmt.size(); ++l) {
            had_gu_any = had_gu_any || lay.fmt[l].had_gu;
            if (lay.fmt[l].gu_type == strata::core::kNativeTypeQ4s &&
                lay.fmt[l].d_type == strata::core::kNativeTypeQ4s) {
                q4s_any = true;
            }
        }
    }
    // Pre-capture warmup: upload Q4S E8P / S1.5 device tables before any CUDA/HIP graph capture begins.
    if (q4s_any && !strata::kernels::q4s_init(device_)) {
        err = "verify: Q4S device table initialization failed";
        return false;
#else
    // APR: the rotated copy of the expert input (nat_xr_, T x N floats) only where a layer's gate/up is
    // Hadamard-folded; its one reader is that layer's f.had_gu branch in the expert-input step below
    bool had_gu_any = false;
    {
        const auto& lay = strata::kernels::cpu::expert_layout();
        for (size_t l = 0; lay.native && l < lay.fmt.size(); ++l) had_gu_any = had_gu_any || lay.fmt[l].had_gu;
#endif
    }
    // ---- the device arena: the same sequence counted, then carved
    const bool pf_alias_v = strata::core::pf_alias_enabled();
    const bool head_union = strata::core::pf_alias_verify_head_union(pf_alias_v);
    auto carve = [&](Bump& b) {
        auto carve_layer_scratch = [&](Bump& ls) {
            y_ = ls.take<float>(T * ZV);
            qfull_ = ls.take<float>(T * NH * 2 * HD); qcur_ = ls.take<float>(T * NH * HD);
            kcur_ = ls.take<float>(T * NKV * HD); vcur_ = ls.take<float>(T * NKV * HD);
            qidx_ = ls.take<float>(T * IQ * ID);
            scores_ = ls.take<float>(T * (uint64_t) max_blocks_); sel_ = ls.take<int32_t>(T * (uint64_t) cap_);
            const uint64_t topk_nq = std::max<uint64_t>(T, (uint64_t) strata::kernels::kVerifyLongT);
            if (select_long_on() && strata::kernels::qsa_topk_multi_scratch_ints((int64_t) topk_nq) > 0)   // STRATA_SELECT_LONG only
                topk_scratch_ = ls.take<int32_t>((uint64_t) strata::kernels::qsa_topk_multi_scratch_ints((int64_t) topk_nq));
            attn_ = ls.take<float>(T * NH * HD); attn32_ = ls.take<float>(T * NH * HD);
            attn_scratch_ = ls.take<float>(T * (uint64_t) attn_scratch_floats_);
            logits_ = ls.take<float>(T * (uint64_t) g.n_expert); w_ = ls.take<float>(T * K); ids_ = ls.take<int32_t>(T * K);
            shared_ = ls.take<float>(T * N); parts_ = ls.take<float>(T * K * N); hit_out_ = ls.take<float>(T * K * N);
            hit_slot_ = ls.take<int32_t>(T * K); hit_dst_ = ls.take<int32_t>(T * K); hit_count_ = ls.take<int32_t>(4);
            hit_xq_ = ls.take<uint8_t>(T * (N / 32) * 34); hit_xs_ = ls.take<float>(T * (N / 32));
            nat_xq_ = ls.take<uint8_t>(T * (N / 32) * 36);
#if defined(STRATA_HAVE_Q4S)
            nat_xr_ = (had_gu_any || q4s_any) ? ls.take<float>(T * N) : nullptr;
            hit_scratch_ = ls.take<uint8_t>(std::max<uint64_t>(
                std::max<uint64_t>(
                    strata::kernels::moe_hit_grouped_scratch_bytes((int64_t) (T * K), g.n_embd, g.n_ff),
                    strata::kernels::native_expert_scratch_bytes((int64_t) (T * K), g.n_ff)),
                q4s_any ? (uint64_t) strata::kernels::q4s_expert_scratch_bytes((int64_t) (T * K), g.n_ff) : 0ull));
#else
            nat_xr_ = had_gu_any ? ls.take<float>(T * N) : nullptr;
            hit_scratch_ = ls.take<uint8_t>(std::max<uint64_t>(
                strata::kernels::moe_hit_grouped_scratch_bytes((int64_t) (T * K), g.n_embd, g.n_ff),
                strata::kernels::native_expert_scratch_bytes((int64_t) (T * K), g.n_ff)));
#endif
            sh_bf16_ = ls.take<uint16_t>(T * N); sh_gate_ = ls.take<float>(T * (uint64_t) g.n_ff);
            sh_up_ = ls.take<float>(T * (uint64_t) g.n_ff); sh_g_ = ls.take<float>(T + 4);
            ple_key_ = ls.take<float>(T * (uint64_t) strata::kernels::NG_HC_DIM); ple_val_ = ls.take<float>(T * N);
        };
        tok_ = b.take<int32_t>(T); step_ = b.take<int32_t>(T * strata::kernels::kStepCount);
        pos_ = b.take<int32_t>(T * (NH + NKV + IQ)); commit_ = b.take<int32_t>(2 + T);
        ple_ = b.take<float>(T * N); emb_ = b.take<float>(T * N); R_ = b.take<float>(T * HC * N);
#ifdef STRATA_WITH_LOOP
        if (const auto& la = strata::kernels::loop_adapter(); la.loaded()) {
            R_anchor_ = b.take<float>(T * HC * N);
            R_mprev_ = b.take<float>(T * HC * N);
            R_m0_ = la.needs_separate_m0() ? b.take<float>(T * HC * N) : (la.dual_coda ? nullptr : R_mprev_);
            ab_alpha_ = b.take<float>(T * HV);
            ab_beta_ = b.take<float>(T * HV);
            cd_omega_ = b.take<float>(((uint64_t) T + 3ull) & ~3ull);
        }
#endif
        mixed_ = b.take<float>(T * N); bo_ = b.take<float>(T * N);
        inj_ = b.take<float>(T * HC); inj2_ = b.take<float>(T * HC);
        lo_ = b.take<float>(T * (uint64_t) g.hc_lr); rs_ = b.take<float>(T * HC); xn_ = b.take<float>(T * HC * N);
        // the q8_1 activations of one token group (or one column chunk of the head): at most kVerifyMaxT columns
        const int qcols = (int) std::min<uint64_t>(T, (uint64_t) strata::kernels::kVerifyMaxT);
        xq_ = b.take<uint8_t>(strata::kernels::native_q8_1_bytes(max_in, qcols));
        sh_xq_ = b.take<uint8_t>(strata::kernels::native_q8_1_bytes(max_in, qcols));
        xil_ = b.take<uint8_t>(strata::kernels::native_q8_1_il_bytes(max_in, std::max(4, qcols)));   // 147-verify: 5-8 columns too
        qkv_L_ = b.take<float>(nG * T * C); h_L_ = b.take<float>(nG * T * C);
        gate_L_ = b.take<float>(nG * T * HV); beta_L_ = b.take<float>(nG * T * HV);
        z_ = b.take<float>(T * ZV);
        if (!head_union) y_ = b.take<float>(T * ZV);
        y_dummy_ = b.take<float>(T * ZV);
        if (!head_union) {
            qfull_ = b.take<float>(T * NH * 2 * HD); qcur_ = b.take<float>(T * NH * HD);
            kcur_ = b.take<float>(T * NKV * HD); vcur_ = b.take<float>(T * NKV * HD);
        }
        idx_raw_L_ = b.take<float>(nQ * T * ID);
        if (!head_union) {
            qidx_ = b.take<float>(T * IQ * ID);
            scores_ = b.take<float>(T * (uint64_t) max_blocks_); sel_ = b.take<int32_t>(T * (uint64_t) cap_);
            const uint64_t topk_nq = std::max<uint64_t>(T, (uint64_t) strata::kernels::kVerifyLongT);
            if (select_long_on() && strata::kernels::qsa_topk_multi_scratch_ints((int64_t) topk_nq) > 0)   // STRATA_SELECT_LONG only
                topk_scratch_ = b.take<int32_t>((uint64_t) strata::kernels::qsa_topk_multi_scratch_ints((int64_t) topk_nq));
            attn_ = b.take<float>(T * NH * HD); attn32_ = b.take<float>(T * NH * HD);
            attn_scratch_ = b.take<float>(T * (uint64_t) attn_scratch_floats_);
        }
        tail_snap_ = b.take<float>(nQ * TS);
        if (!head_union) {
            logits_ = b.take<float>(T * (uint64_t) g.n_expert); w_ = b.take<float>(T * K); ids_ = b.take<int32_t>(T * K);
            shared_ = b.take<float>(T * N); parts_ = b.take<float>(T * K * N); hit_out_ = b.take<float>(T * K * N);
            hit_slot_ = b.take<int32_t>(T * K); hit_dst_ = b.take<int32_t>(T * K); hit_count_ = b.take<int32_t>(4);
        }
        plan_ = b.take<int32_t>(2 * ((uint64_t) plan_i32_ + 16));
        // refresh_ar() can switch to misses after a prompt loan, shrink or swap.
        // Reserve their slots before serving, even when every expert starts in VRAM.
        staging_ = b.take<uint8_t>(pf_alias_verify_staging_bytes(staging_blobs_, strata::kernels::cpu::expert_layout().max_blob));
        if (!head_union) {
            hit_xq_ = b.take<uint8_t>(T * (N / 32) * 34); hit_xs_ = b.take<float>(T * (N / 32));
            nat_xq_ = b.take<uint8_t>(T * (N / 32) * 36);
#if defined(STRATA_HAVE_Q4S)
            nat_xr_ = (had_gu_any || q4s_any) ? b.take<float>(T * N) : nullptr;
            hit_scratch_ = b.take<uint8_t>(std::max<uint64_t>(
                std::max<uint64_t>(
                    strata::kernels::moe_hit_grouped_scratch_bytes((int64_t) (T * K), g.n_embd, g.n_ff),
                    strata::kernels::native_expert_scratch_bytes((int64_t) (T * K), g.n_ff)),
                q4s_any ? (uint64_t) strata::kernels::q4s_expert_scratch_bytes((int64_t) (T * K), g.n_ff) : 0ull));
#else
            nat_xr_ = had_gu_any ? b.take<float>(T * N) : nullptr;
            hit_scratch_ = b.take<uint8_t>(std::max<uint64_t>(
                strata::kernels::moe_hit_grouped_scratch_bytes((int64_t) (T * K), g.n_embd, g.n_ff),
                strata::kernels::native_expert_scratch_bytes((int64_t) (T * K), g.n_ff)));
#endif
        }
        head_mixed_ = b.take<float>(T * N); head_inj_ = b.take<float>(HC);
        if (!head_union) {
            sh_bf16_ = b.take<uint16_t>(T * N); sh_gate_ = b.take<float>(T * (uint64_t) g.n_ff);
            sh_up_ = b.take<float>(T * (uint64_t) g.n_ff); sh_g_ = b.take<float>(T + 4);
            head_logits_ = b.take<float>(T * (uint64_t) n_vocab_);
        }
        arg_scratch_ = b.take<uint8_t>(strata::kernels::argmax_rows_scratch_bytes((int) T));
#if defined(STRATA_Q4_LITE) && defined(STRATA_Q4_SM120_FILL)
        if (strata::kernels::qsa_index_fuse_on()) qsx_ctr_ = b.take<uint32_t>(strata::kernels::kQsaIndexCounters);   // zero, like the whole arena
#endif
        one_ = b.take<int32_t>(4);
        d_tree_parent_ = b.take<int32_t>(2 * kTreeCap);
        d_tree_anc_ = b.take<uint32_t>(kTreeCap);
        step_tree_attn_ = b.take<int32_t>(kTreeCap * strata::kernels::kStepCount);
        d_tree_commit_ = b.take<int32_t>(64);
        hist_snap_ = b.take<float>((T + 1) * HS);   // + the history before the window (drop_window)
        if (head_union) {
            // STRATA_PF_ALIAS=1: union non-commit per-layer scratch (Phase A) against head_logits_ (Phase B).
            // All commit-live buffers (qkv_L_, h_L_, gate_L_, beta_L_, idx_raw_L_, tail_snap_, hist_snap_,
            // y_dummy_, z_, commit_) and all final-head inputs stay strictly outside this region.
            Bump cnt_a;
            carve_layer_scratch(cnt_a);
            const uint64_t hl_bytes = T * (uint64_t) n_vocab_ * sizeof(float);
            const uint64_t u_bytes = strata::core::pf_alias_verify_union_bytes(cnt_a.used, hl_bytes);
            uint8_t* u_base = b.take<uint8_t>(u_bytes);
            Bump ba{u_base, 0};
            carve_layer_scratch(ba);
            head_logits_ = reinterpret_cast<float*>(u_base);
        } else {
            ple_key_ = b.take<float>(T * (uint64_t) strata::kernels::NG_HC_DIM); ple_val_ = b.take<float>(T * N);
        }
    };
    Bump count;
    carve(count);
    if (cudaMalloc(&arena_, count.used) != cudaSuccess) {
        err = "verify: the device arena (" + std::to_string(count.used >> 20) + " MiB) does not fit";
        return false;
    }
    cudaMemset(arena_, 0, count.used);
    if (hflag_out_d_ != nullptr && hcount_d_ == nullptr) {   // the overlapped split's hand-off counter
        if (cudaMalloc((void**) &hcount_d_, 64) != cudaSuccess) { err = "verify: hand-off counter allocation failed"; return false; }
        cudaMemset(hcount_d_, 0, 64);
        if (!mapped(64, (void**) &hdrop_h_, (void**) &hdrop_d_)) { err = "verify: hand-off test word allocation failed"; return false; }
    }
    if (hflag_in_d_ != nullptr && herr_h_ == nullptr &&
        !mapped(64, (void**) &herr_h_, (void**) &herr_d_)) { err = "verify: hand-off error word allocation failed"; return false; }
    if (g_trace && trace_h_ == nullptr) {   // #649: the breadcrumbs, mapped so they read while the GPU hangs
        trace_n_ = (size_t) (g.n_layers + 1) * kProfPer * 2;
        if (!mapped(trace_n_ * 8, (void**) &trace_h_, (void**) &trace_m_)) {
            (void) cudaGetLastError();
            trace_h_ = trace_m_ = nullptr;
            trace_n_ = 0;
        }
#if defined(STRATA_USE_HIP)
        std::fprintf(stderr, "strata verify trace (#649): on; coherent words %s, doorbell %s, HIP_HOST_COHERENT=%s "
                             "HSA_ENABLE_SDMA=%s GPU_MAX_HW_QUEUES=%s\n", g_coherent ? "explicit" : "default",
                     g_doorbell_store ? "stored" : "incremented", std::getenv("HIP_HOST_COHERENT") ? std::getenv("HIP_HOST_COHERENT") : "-",
                     std::getenv("HSA_ENABLE_SDMA") ? std::getenv("HSA_ENABLE_SDMA") : "-",
                     std::getenv("GPU_MAX_HW_QUEUES") ? std::getenv("GPU_MAX_HW_QUEUES") : "-");
#else
        std::fprintf(stderr, "strata verify trace (#649): on\n");
#endif
    }
    prof_on_ = std::getenv("STRATA_VERIFY_PROFILE") != nullptr;
    if (const char* rs = std::getenv("STRATA_ROUTE_STATS"); rs != nullptr && rs[0] == '1') {
        const size_t nrs = (size_t) 17 * (size_t) g.n_layers * 16;   // [T 0..16][layer][row 0..15]
        if (cudaMalloc((void**) &rs_dev_, nrs * 8) == cudaSuccess) {
            cudaMemset(rs_dev_, 0, nrs * 8);
            rs_on_ = true;
        } else {
            rs_dev_ = nullptr;
            cudaGetLastError();
        }
    }
    if (prof_on_) {
        const size_t np = (size_t) g.n_layers * kProfPer + 4;
        if (cudaMalloc((void**) &prof_, np * 8) != cudaSuccess) { prof_on_ = false; prof_ = nullptr; cudaGetLastError(); }
        else { cudaMemset(prof_, 0, np * 8); prof_h_.assign(np, 0); }
    }
    Bump real;
    real.base = (uint8_t*) arena_;
    carve(real);
    {
        const int32_t one = 1;
        if (cudaMemcpy(one_, &one, sizeof one, cudaMemcpyHostToDevice) != cudaSuccess) {
            err = "verify: the arena could not be set";
            return false;
        }
    }
    {   // APR (prism.hadamard, hadamard.txt): the sign vectors on this device, before any graph capture
        had_sx_ = strata::kernels::hadamard_device_signs(strata::kernels::cpu::hadamard_signs((int) g.n_embd), (int) g.n_embd);
        had_sh_ = strata::kernels::hadamard_device_signs(strata::kernels::cpu::hadamard_signs((int) g.n_ff), (int) g.n_ff);
    }
    sink_.staging = (unsigned long long) staging_;
    sink_.staging_cap = staging_blobs_;
    if (pf_alias_v) {
        std::fprintf(stderr, "strata verify: STRATA_PF_ALIAS=1 on (head_union=%d, arena=%.1f MiB)\n",
                     (int) head_union, (double) count.used / 1048576.0);
    }
    (void) TS;
    // STRATA_GRAPH_PRIO=1 (opt-in): the window's streams carry priorities that their captured kernel
    // nodes keep (the window graph is instantiated with cudaGraphInstantiateFlagUseNodePriority): the GDN gates / QSA
    // indexer branch (side_) at the device's highest, cs_ and side2_ in the middle, the shared expert (sh_cs_) at the
    // lowest (= the default).  The indexer chain's 1-block kernels are then dispatched ahead of the q GEMV's queued
    // blocks, and the shared expert behind the experts.  Unset: every stream at the default priority, as before.
    int gp_lo = 0, gp_hi = 0;
#if !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906)
    const bool gprio = graph_prio_on() && cudaDeviceGetStreamPriorityRange(&gp_lo, &gp_hi) == cudaSuccess && gp_lo != gp_hi;
    if (graph_prio_on() && !gprio) (void) cudaGetLastError();   // (only a failed range query's error: unset clears nothing)
#else
    const bool gprio = false;   // (HIP: the default priority, as make_stream's below)
#endif
    const int gp_mid = gprio ? (gp_lo + gp_hi) / 2 : 0;
    if (gprio) std::fprintf(stderr, "strata verify: STRATA_GRAPH_PRIO: stream priorities side %d, cs / side2 %d, shared expert %d\n",
                            gp_hi, gp_mid, gp_lo);
    // STRATA_PIPED_CONCURRENT=1 (opt-in): a prompt can run on the same GPU while the batch windows run, so the windows'
    // streams get the device's highest priority (HIP: the default priority, as the drafter's)
    auto make_stream = [&](cudaStream_t* s, int gp = 0) -> cudaError_t {
#if !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906)
        static const bool hi = [] {   // (STRATA_PIPED_CONCURRENT_PRIO=0: the default priority)
            const char* v = std::getenv("STRATA_PIPED_CONCURRENT");
            const char* p = std::getenv("STRATA_PIPED_CONCURRENT_PRIO");
            return v != nullptr && std::atoi(v) != 0 && (p == nullptr || std::atoi(p) != 0);
        }();
        int lo = 0, top = 0;
        if (green_ != nullptr && green_->active()) {
            int prio = 0;
            if (hi && cudaDeviceGetStreamPriorityRange(&lo, &top) == cudaSuccess) prio = top;
            else if (gprio) prio = gp;
            if (green_->create_decode_stream(s, prio)) return cudaSuccess;
        }
        if (hi) {
            if (cudaDeviceGetStreamPriorityRange(&lo, &top) == cudaSuccess &&
                cudaStreamCreateWithPriority(s, cudaStreamNonBlocking, top) == cudaSuccess)
                return cudaSuccess;
            cudaGetLastError();   // (only the failed priority call's error: the default path clears nothing)
        }
        if (gprio) {   // STRATA_GRAPH_PRIO: this stream's own priority (gp)
            if (cudaStreamCreateWithPriority(s, cudaStreamNonBlocking, gp) == cudaSuccess) return cudaSuccess;
            cudaGetLastError();
        }
#else
        (void) gp;
#endif
        return cudaStreamCreateWithFlags(s, cudaStreamNonBlocking);
    };
    bool copy_made = false;
#if defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906)
    // engine-latency, STRATA_COPY_HIP_PRIO=1 (opt-in): the copy stream at high priority, so it gets a hardware queue of
    // its own (ROCm hands queues out per priority).  Sharing one with the window's stream, --pcie-mode dma's copies and
    // their host function queue behind the window's graph, which spins on the flag they raise (a timeout at layer 1).
    {
        static const bool cp = [] { const char* v = std::getenv("STRATA_COPY_HIP_PRIO"); return v != nullptr && std::atoi(v) != 0; }();
        int lo = 0, hi = 0;
        if (cp && hipDeviceGetStreamPriorityRange(&lo, &hi) == hipSuccess)
            copy_made = hipStreamCreateWithPriority(&copy_, hipStreamNonBlocking, hi) == hipSuccess;
        (void) cudaGetLastError();
    }
#endif
    if (!copy_made && make_stream(&copy_) != cudaSuccess) {
        err = "verify: copy stream create failed";
        return false;
    }
    if (ext_stream_ != nullptr) cs_ = ext_stream_;   // set_stream (pipelined windows): the stage's shared stream
    else if (make_stream(&cs_, gp_mid) != cudaSuccess) cs_ = nullptr;
    if (cs_ == nullptr || make_stream(&sh_cs_, gp_lo) != cudaSuccess) {
        err = "verify: stream create failed";
        return false;
    }
#if defined(STRATA_Q4_LITE) && !defined(STRATA_USE_HIP) && !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_SYCL) && CUDART_VERSION >= 12030
    if (!ext_stream_ && ss.gdn_state && ss.gdn_alloc > 0 && lb_ == 0 && le_ == g.n_layers) {
        const size_t row = size_t(g.ssm_state_size) * g.ssm_v_heads * g.ssm_state_size +
                           size_t(g.ssm_conv_channels) * (g.ssm_d_conv - 1);
        gdn_l2_window_ = size_t(ss.gdn_alloc) * row * sizeof(float);
        gdn_l2_bytes_ = reserve_gdn_l2(device_, gdn_l2_window_, gdn_l2_previous_, gdn_l2_active_);
    }
#endif
    if (cudaEventCreateWithFlags(&commit_done_, cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&ev_fork_, cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&ev_join_, cudaEventDisableTiming) != cudaSuccess) {
        err = "verify: event create failed";
        return false;
    }
#if defined(STRATA_Q4_LITE) && defined(STRATA_Q4_SM120_FILL)
    if (l2_loader_blocks() > 0 && loader_cs_ == nullptr && (green_ == nullptr || !green_->active())) {   // the highest priority: it takes a few SMs once, at the start
        int lo = 0, hi = 0;
        if (cudaDeviceGetStreamPriorityRange(&lo, &hi) != cudaSuccess) { (void) cudaGetLastError(); lo = hi = 0; }
        if (cudaStreamCreateWithPriority(&loader_cs_, cudaStreamNonBlocking, hi) != cudaSuccess ||
            cudaEventCreateWithFlags(&ev_loader_, cudaEventDisableTiming) != cudaSuccess) {
            (void) cudaGetLastError();
            if (loader_cs_) { cudaStreamDestroy(loader_cs_); loader_cs_ = nullptr; }
            std::fprintf(stderr, "strata verify: STRATA_L2_LOADER is off: its stream could not be made\n");
        }
    }
#endif
    if (const char* v = std::getenv("STRATA_PCIE_SIDE"); v != nullptr && v[0] == '1') {
        if (make_stream(&pc_cs_, gp_mid) != cudaSuccess ||
            cudaEventCreateWithFlags(&ev_pc_fork_, cudaEventDisableTiming) != cudaSuccess ||
            cudaEventCreateWithFlags(&ev_pc_join_, cudaEventDisableTiming) != cudaSuccess) {
            err = "verify: PCIe side stream create failed";
            return false;
        }
    }
    {   // STRATA_DF_BRANCH=1 (opt-in): the mixer's side branches.  Off by default: on Linux (open modules, GSP) a
        // stage's window with the branches stopped inside its graph when an NVML query (nvidia-smi) came between
        // requests (2x RTX 3090 and 2x RTX 2080 Ti, #905); never seen on Windows.  0 / unset: one stream, as before
        const char* v = std::getenv("STRATA_DF_BRANCH");
        df_branch_ = v != nullptr && std::atoi(v) != 0;
        if (df_branch_ && df_fork_ == nullptr) {
            bool okb = cudaEventCreateWithFlags(&df_fork_, cudaEventDisableTiming) == cudaSuccess;
            for (int i = 0; i < 2 && okb; ++i)
                okb = ((green_ != nullptr && green_->active()) ? make_stream(&df_side_[i], 0) : cudaStreamCreateWithFlags(&df_side_[i], cudaStreamNonBlocking)) == cudaSuccess &&
                      cudaEventCreateWithFlags(&df_join_[i], cudaEventDisableTiming) == cudaSuccess;
            if (!okb) { cudaGetLastError(); df_branch_ = false; }
        }
    }
    {   // STRATA_PCIE_FETCH_OVERLAP=1 (opt-in, default off): side stream + events for overlapping low-CTA
        // fetch_blobs + rebase_ptrs with grouped(VRAM hits) under pcie_mode == 2.
#if defined(STRATA_GPU_METAL)
        pcie_fetch_overlap_ = false;
#else
        pcie_fetch_overlap_ = strata::core::pcie_fetch_overlap_env_on(std::getenv("STRATA_PCIE_FETCH_OVERLAP"));
        if (pcie_fetch_overlap_ && pcie_cs_ == nullptr) {
            const bool made =
                make_stream(&pcie_cs_, gp_hi) == cudaSuccess &&
                cudaEventCreateWithFlags(&pcie_fork_, cudaEventDisableTiming) == cudaSuccess &&
                cudaEventCreateWithFlags(&pcie_join_, cudaEventDisableTiming) == cudaSuccess;
            if (!made) {
                cudaGetLastError();
                if (pcie_cs_) { cudaStreamDestroy(pcie_cs_); pcie_cs_ = nullptr; }
                if (pcie_fork_) { cudaEventDestroy(pcie_fork_); pcie_fork_ = nullptr; }
                if (pcie_join_) { cudaEventDestroy(pcie_join_); pcie_join_ = nullptr; }
                pcie_fetch_overlap_ = false;
            }
        }
#endif
    }
    // Check whether 100% of experts across [lb_, le_) are resident in this stage's VRAM cache.
    // When true, every layer plans on device and writes directly into parts_ without any CPU doorbells,
    // wait_flag_ge spins, PCIe empty launches, or moe_hit_add copies.
    all_resident_ = false;
    ar_off_ = false;
    h_res_ = hits.h_res;
    if (hits.h_res == nullptr || hits.d_res == nullptr || hits.cache_base == nullptr)
        strata::dispatch::note("init: all-resident graph declined: no expert table on this device (no cache, or no residency map)");
    if (h_plan_err_ != nullptr) *(volatile uint32_t*) h_plan_err_ = 0;
    if (hits.h_res != nullptr && hits.d_res != nullptr && hits.cache_base != nullptr) {
        const char* v_ar = std::getenv("STRATA_VERIFY_ALL_RESIDENT");
        if (v_ar == nullptr || std::atoi(v_ar) != 0) {
            bool all_ok = true;
            for (int64_t l = lb_; l < le_ && all_ok; ++l) {
                for (int64_t e = 0; e < g.n_expert; ++e) {
                    if (hits.h_res[l * g.n_expert + e] < 0) {
                        all_ok = false;
                        break;
                    }
                }
            }
            all_resident_ = all_ok;
#ifdef STRATA_RTX30_CUDA
            if (all_ok) {
                strata::dispatch::note("init: all-resident graph selected (every expert of this stage is in VRAM)");
                if (head_ != nullptr && head_->bitplane() == nullptr &&
                    strata::core::rtx30_q4_feature_exact("STRATA_RTX30_Q4_VHEAD", true)) {
                    (void) head_->ensure_bitplane(2048ull << 20);
                }
            }
#else  // not STRATA_RTX30_CUDA: the base text
            if (all_ok) strata::dispatch::note("init: all-resident graph selected (every expert of this stage is in VRAM)");
#endif  // STRATA_RTX30_CUDA
            else strata::dispatch::note("init: all-resident graph declined: some expert is not resident (doorbell graph with CPU / PCIe experts)");
        } else
            strata::dispatch::note("init: all-resident graph declined: STRATA_VERIFY_ALL_RESIDENT=0");
    }
    if (g_side_mixer() > 0 &&
        (((gprio || (green_ != nullptr && green_->active())) ? make_stream(&side_, gp_hi) : cudaStreamCreateWithFlags(&side_, cudaStreamNonBlocking)) != cudaSuccess ||
        cudaEventCreateWithFlags(&mfork_, cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&mjoin_, cudaEventDisableTiming) != cudaSuccess ||
#if defined(STRATA_Q4_LITE) && defined(STRATA_Q4_SM120_FILL)
        ((gprio || (green_ != nullptr && green_->active())) ? make_stream(&side2_, std::getenv("STRATA_GATE_LOW") != nullptr && std::atoi(std::getenv("STRATA_GATE_LOW")) != 0 ? gp_lo : gp_mid) : cudaStreamCreateWithFlags(&side2_, cudaStreamNonBlocking)) != cudaSuccess ||
#else
        ((gprio || (green_ != nullptr && green_->active())) ? make_stream(&side2_, gp_mid) : cudaStreamCreateWithFlags(&side2_, cudaStreamNonBlocking)) != cudaSuccess ||
#endif
        cudaEventCreateWithFlags(&pfork_, cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&pjoin_, cudaEventDisableTiming) != cudaSuccess)) {
        err = "verify: the mixer branch's stream / events could not be created";
        return false;
    }
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_SYCL) && !defined(SYCL_LANGUAGE_VERSION)
    if (!strata::kernels::qsa_e12_decode_prepare_scratch(device_, cs_, (int64_t) T, max_blocks_) ||
        (side_ != nullptr && !strata::kernels::qsa_e12_decode_prepare_scratch(device_, side_, (int64_t) T, max_blocks_)) ||
        (df_side_[0] != nullptr && !strata::kernels::qsa_e12_decode_prepare_scratch(device_, df_side_[0], (int64_t) T, max_blocks_)) ||
        (df_side_[1] != nullptr && !strata::kernels::qsa_e12_decode_prepare_scratch(device_, df_side_[1], (int64_t) T, max_blocks_))) {
        err = "verify: E12 decode scratch allocation failed";
        return false;
    }
#endif
    // E-6: a layer whose routed experts are all resident is planned on the device (STRATA_VERIFY_DEVICE_PLAN=1 or
    // STRATA_VERIFY_DEVICE_HITS=1: bitwise exact, off by default unless arch defaults opt in).  STRATA_VERIFY_DEVICE_HITS=1
    // also plans every layer's resident hit groups on-device when --pcie-frac 0 (set_no_pcie_share), avoiding host flag spins.
    {
        const char* v = std::getenv("STRATA_VERIFY_DEVICE_PLAN");
        if (v == nullptr) v = std::getenv("STRATA_VERIFY_DEVICE_HITS");
        // (not with set_always_publish: the device table may lag the host's while windows are in flight)
        device_plan_ = !all_resident_ && !always_publish_ && ((v != nullptr && std::atoi(v) != 0) || peer_autonomous_);
#if defined(STRATA_GPU_METAL)
        device_hits_ = false;
#else
        device_hits_ = (!all_resident_ || hits.leaves) && !always_publish_ && hits.d_res != nullptr && hits.cache_base != nullptr &&
                       device_hits_env_on(std::getenv("STRATA_VERIFY_DEVICE_HITS"));
#endif
        device_pcie_fill_ = false;
        if (device_hits_) device_plan_ = false;
    }
#if defined(STRATA_Q4_LITE) && !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL)
    if (tp2_on()) {
        if (tp2_rank_ == 1) {
            all_resident_ = true;
            ar_off_ = false;
            device_hits_ = false;
            device_plan_ = false;
        } else if (tp2_all_combined_) {
            all_resident_ = true;
            ar_off_ = false;
            device_hits_ = true;
            device_plan_ = false;
            no_pcie_share_ = true;
        } else {
            all_resident_ = false;
            ar_off_ = true;
            device_hits_ = true;
            device_plan_ = false;
            no_pcie_share_ = true;
        }
    }
#endif
    // (halo's STRATA_VERIFY_RESIDENT=1 is this window's all_resident_ graph above, which 0.1.39 has on by default)
    if (g_qfuse() || g_qfuse_hc()) {   // S26: the HC read's q8_1 group counters, zeroed once (each launch leaves them zero)
        if (cudaMalloc((void**) &qcnt_, sizeof(unsigned) * (size_t) (g.n_embd / 32)) != cudaSuccess ||
            cudaMemset(qcnt_, 0, sizeof(unsigned) * (size_t) (g.n_embd / 32)) != cudaSuccess) {
            cudaGetLastError();
            if (qcnt_) cudaFree(qcnt_);
            qcnt_ = nullptr;
        }
    }
    if (all_resident_ || device_plan_ || device_hits_) {
        bool ok2 = true;
        if (device_plan_)
            ok2 = cudaMalloc((void**) &skip_, 64) == cudaSuccess && cudaMemset(skip_, 0, 64) == cudaSuccess;
        if (ok2 && hits.slot_off != nullptr && hits.n_slots > 0) {
            ok2 = cudaMalloc((void**) &slot_off_d_, (size_t) hits.n_slots * sizeof(unsigned long long)) == cudaSuccess &&
                  cudaMemcpy(slot_off_d_, hits.slot_off, (size_t) hits.n_slots * sizeof(unsigned long long),
                             cudaMemcpyHostToDevice) == cudaSuccess;
        }
        if (!ok2) { cudaGetLastError(); all_resident_ = false; device_plan_ = false; device_hits_ = false; }
    }
#if defined(STRATA_GPU_METAL)
    layer_ar_env_on_ = false;
    layer_ar_pdl_env_on_ = false;
#else
    layer_ar_env_on_ = strata::core::verify_layer_ar_env_on(std::getenv("STRATA_VERIFY_LAYER_AR"));
#if defined(STRATA_Q4_LITE) && !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL)
    if (tp2_on()) layer_ar_env_on_ = false;
#endif
    layer_ar_pdl_env_on_ = strata::core::verify_layer_ar_pdl_env_on(std::getenv("STRATA_VERIFY_LAYER_AR_PDL"));
    if (layer_ar_env_on_ && hits.slot_off != nullptr && hits.n_slots > 0 && slot_off_d_ == nullptr) {
        if (cudaMalloc((void**) &slot_off_d_, (size_t) hits.n_slots * sizeof(unsigned long long)) != cudaSuccess ||
            cudaMemcpy(slot_off_d_, hits.slot_off, (size_t) hits.n_slots * sizeof(unsigned long long),
                       cudaMemcpyHostToDevice) != cudaSuccess) {
            cudaGetLastError();
            if (slot_off_d_ != nullptr) { cudaFree(slot_off_d_); slot_off_d_ = nullptr; }
            layer_ar_env_on_ = false;
        }
    }
    if (layer_ar_env_on_) refresh_ar();
#endif
    std::fprintf(stderr, "strata verify: window up to %d tokens, %.1f MiB of device buffers%s\n", max_t,
                 (double) count.used / 1048576.0,
                 all_resident_ ? " (100% VRAM resident: zero-doorbell graph)" : "");
    return true;
}

const float* Verifier::final_R(int t) const { return R_ + (size_t) t * (size_t) (g_->hc * g_->n_embd); }

bool Verifier::set_device_pcie_aliases(const uint64_t* host_aliases, int64_t count, std::string& err) {
#if defined(STRATA_GPU_METAL)
    (void) host_aliases; (void) count; (void) err;
    device_pcie_fill_ = false;
    device_pcie_fill_solo_ = false;
    device_pcie_fill_batch_ = false;
    return true;
#else
    device_pcie_fill_solo_ = false;
    device_pcie_fill_batch_ = false;
    if (device_ >= 0 && d_host_alias_ != nullptr) {
        const OnDevice on_dev(device_);
        cudaFree(d_host_alias_);
        d_host_alias_ = nullptr;
    }
    if (host_aliases == nullptr || count == 0) {
        device_pcie_fill_ = false;
        return true;
    }
    if (g_ == nullptr || device_ < 0 || count < 0 || count != g_->n_layers * g_->n_expert) {
        device_pcie_fill_ = false;
        err = "verify: device PCIe host-alias count mismatch (falling back to host doorbell)";
        return false;
    }
    const bool single_stage = (lb_ == 0 && le_ == g_->n_layers && next_ == nullptr && hflag_in_d_ == nullptr);
    if (all_resident_ || always_publish_ || hits_.d_res == nullptr || hits_.cache_base == nullptr ||
        peer_ != nullptr || peer_autonomous_ || adapt_gate_ != nullptr || remote_opt_ != nullptr ||
        m_bal_ != nullptr || !single_stage) {
        device_pcie_fill_ = false;
        err = "verify: device PCIe fill ineligible for verifier configuration (host doorbell kept)";
        return false;
    }
    const OnDevice on_dev(device_);
    if (skip_ == nullptr) {
        if (cudaMalloc((void**) &skip_, 64) != cudaSuccess || cudaMemset(skip_, 0, 64) != cudaSuccess) {
            cudaGetLastError();
            if (skip_ != nullptr) { cudaFree(skip_); skip_ = nullptr; }
            device_pcie_fill_ = false;
            err = "verify: device PCIe skip-flag allocation failed (falling back to host doorbell)";
            return false;
        }
    }
    if (h_dev_skip_ == nullptr) {
        const size_t want_n = std::max<size_t>(256, (size_t) g_->n_layers * 2);
        if (!mapped(want_n * sizeof(uint32_t), (void**) &h_dev_skip_, (void**) &m_dev_skip_)) {
            cudaGetLastError();
            h_dev_skip_ = nullptr;
            m_dev_skip_ = nullptr;
            dev_skip_n_ = 0;
            device_pcie_fill_ = false;
            err = "verify: device PCIe mapped skip array allocation failed (falling back to host doorbell)";
            return false;
        }
        dev_skip_n_ = want_n;
        std::memset(h_dev_skip_, 0, dev_skip_n_ * sizeof(uint32_t));
    }
    if (slot_off_d_ == nullptr && hits_.slot_off != nullptr && hits_.n_slots > 0) {
        if (cudaMalloc((void**) &slot_off_d_, (size_t) hits_.n_slots * sizeof(unsigned long long)) != cudaSuccess ||
            cudaMemcpy(slot_off_d_, hits_.slot_off, (size_t) hits_.n_slots * sizeof(unsigned long long),
                       cudaMemcpyHostToDevice) != cudaSuccess) {
            cudaGetLastError();
            if (slot_off_d_ != nullptr) { cudaFree(slot_off_d_); slot_off_d_ = nullptr; }
            device_pcie_fill_ = false;
            err = "verify: device PCIe slot-offset table upload failed (falling back to host doorbell)";
            return false;
        }
    }
    const size_t bytes = (size_t) count * sizeof(unsigned long long);
    if (cudaMalloc((void**) &d_host_alias_, bytes) != cudaSuccess ||
        cudaMemcpy(d_host_alias_, host_aliases, bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
        cudaGetLastError();
        if (d_host_alias_ != nullptr) { cudaFree(d_host_alias_); d_host_alias_ = nullptr; }
        device_pcie_fill_ = false;
        err = "verify: device PCIe host-alias table upload failed (falling back to host doorbell)";
        return false;
    }
    strata::core::resolve_pcie_fill_modes(std::getenv("STRATA_DEVICE_PCIE_FILL"),
                                          std::getenv("STRATA_BATCH_U70"),
                                          device_pcie_fill_solo_, device_pcie_fill_batch_);
    device_pcie_fill_ = device_pcie_fill_solo_ || device_pcie_fill_batch_;
    if (device_pcie_fill_) device_plan_ = false;
    return true;
#endif
}

#ifdef STRATA_WITH_LOOP
void Verifier::cyc_select(int visit) {
    if (visit == cyc_loaded_ || visit < 0 || visit >= (int) cyc_graphs_.size()) return;
    CycGraphs& out = cyc_graphs_[(size_t) cyc_loaded_];
    std::memcpy(out.exec, exec_, sizeof exec_);
    std::memcpy(out.exec_nr, exec_nr_, sizeof exec_nr_);
    std::memcpy(out.launched, launched_, sizeof launched_);
    std::memcpy(out.launched_nr, launched_nr_, sizeof launched_nr_);
    out.bp_solo = bp_state_.solo;
    const CycGraphs& in = cyc_graphs_[(size_t) visit];
    std::memcpy(exec_, in.exec, sizeof exec_);
    std::memcpy(exec_nr_, in.exec_nr, sizeof exec_nr_);
    std::memcpy(launched_, in.launched, sizeof launched_);
    std::memcpy(launched_nr_, in.launched_nr, sizeof launched_nr_);
    bp_state_.solo = in.bp_solo;
    cyc_loaded_ = visit;
}

std::vector<strata::kernels::LoopStep> Verifier::cyc_owner_steps() const {
    std::vector<strata::kernels::LoopStep> all;
    for (const auto& v : cyc_visits_) all.insert(all.end(), v.steps.begin(), v.steps.end());
    return all;
}

void Verifier::select_loop_bypass(bool bypass) {
    if (bypass == bypass_loaded_) return;
    if (!cyclic()) {
        CycGraphs tmp;
        std::memcpy(tmp.exec, exec_, sizeof exec_);
        std::memcpy(tmp.exec_nr, exec_nr_, sizeof exec_nr_);
        std::memcpy(tmp.launched, launched_, sizeof launched_);
        std::memcpy(tmp.launched_nr, launched_nr_, sizeof launched_nr_);
        tmp.bp_solo = bp_state_.solo;
        std::memcpy(exec_, bypass_graphs_.exec, sizeof exec_);
        std::memcpy(exec_nr_, bypass_graphs_.exec_nr, sizeof exec_nr_);
        std::memcpy(launched_, bypass_graphs_.launched, sizeof launched_);
        std::memcpy(launched_nr_, bypass_graphs_.launched_nr, sizeof launched_nr_);
        bp_state_.solo = bypass_graphs_.bp_solo;
        bypass_graphs_ = tmp;
    } else if (bypass) {
        if (cyc_loaded_ >= 0 && cyc_loaded_ < (int) cyc_graphs_.size()) {
            CycGraphs& out = cyc_graphs_[(size_t) cyc_loaded_];
            std::memcpy(out.exec, exec_, sizeof exec_);
            std::memcpy(out.exec_nr, exec_nr_, sizeof exec_nr_);
            std::memcpy(out.launched, launched_, sizeof launched_);
            std::memcpy(out.launched_nr, launched_nr_, sizeof launched_nr_);
            out.bp_solo = bp_state_.solo;
        }
        std::memcpy(exec_, bypass_graphs_.exec, sizeof exec_);
        std::memcpy(exec_nr_, bypass_graphs_.exec_nr, sizeof exec_nr_);
        std::memcpy(launched_, bypass_graphs_.launched, sizeof launched_);
        std::memcpy(launched_nr_, bypass_graphs_.launched_nr, sizeof launched_nr_);
        bp_state_.solo = bypass_graphs_.bp_solo;
    } else {
        std::memcpy(bypass_graphs_.exec, exec_, sizeof exec_);
        std::memcpy(bypass_graphs_.exec_nr, exec_nr_, sizeof exec_nr_);
        std::memcpy(bypass_graphs_.launched, launched_, sizeof launched_);
        std::memcpy(bypass_graphs_.launched_nr, launched_nr_, sizeof launched_nr_);
        bypass_graphs_.bp_solo = bp_state_.solo;
        if (cyc_loaded_ >= 0 && cyc_loaded_ < (int) cyc_graphs_.size()) {
            const CycGraphs& in = cyc_graphs_[(size_t) cyc_loaded_];
            std::memcpy(exec_, in.exec, sizeof exec_);
            std::memcpy(exec_nr_, in.exec_nr, sizeof exec_nr_);
            std::memcpy(launched_, in.launched, sizeof launched_);
            std::memcpy(launched_nr_, in.launched_nr, sizeof launched_nr_);
            bp_state_.solo = in.bp_solo;
        } else {
            std::memset(exec_, 0, sizeof exec_);
            std::memset(exec_nr_, 0, sizeof exec_nr_);
            std::memset(launched_, 0, sizeof launched_);
            std::memset(launched_nr_, 0, sizeof launched_nr_);
            bp_state_.solo.clear_all();
        }
    }
    std::swap(commit_exec_, bypass_commit_exec_);
    bypass_loaded_ = bypass;
}

bool Verifier::set_loop_request(int passes, float cd_omega, bool cd_thinking, bool in_thinking, std::string& err) {
    const auto& la = strata::kernels::loop_adapter();
    const bool want_bypass = la.loaded() && passes == 1;
    if (want_bypass != bypass_loaded_) {
        if (!wait_commit(err)) return false;
        select_loop_bypass(want_bypass);
    }
    loop_req_set_ = true;
    loop_cd_omega_ = cd_omega;
    loop_cd_thinking_ = cd_thinking;
    loop_cd_in_thinking_ = in_thinking;
    return next_ == nullptr || next_->set_loop_request(passes, cd_omega, cd_thinking, in_thinking, err);
}

void Verifier::set_loop_cd_in_thinking(bool in_thinking) {
    loop_cd_in_thinking_ = in_thinking;
    if (next_ != nullptr) next_->set_loop_cd_in_thinking(in_thinking);
}

#endif

void Verifier::init_res_check() {
    const int32_t* res = remote_opt_ || always_publish_ ? nullptr : hits_.d_res;
#if defined(STRATA_USE_HIP)
    if (g_doorbell_store) res = nullptr;
#endif
    sink_.conditional_x[0] = res != nullptr;
    sink_.conditional_x[1] = sink_.conditional_x[0];
#ifdef STRATA_WITH_LOOP
    sink_.conditional_x[1] = doorbell_res_ptr(res, strata::kernels::loop_adapter().loaded(), 1, fetch_admit_active_) != nullptr;
#endif
}

// ================================ THE WINDOW, AS CAPTURED ================================
//
// Plan v0.3 P6 (split window): with `groups_ == 2` the window's tokens are cut into two groups A = [0, T/2 up) and
// B = the rest, and the stream is ordered
//
//     pre(0,A) pre(0,B) | post(0,A) pre(1,A) | post(0,B) pre(1,B) | post(1,A) pre(2,A) | ...
//
// so the CPU computes A's experts of layer l while the GPU runs B's mixer and router of layer l, and B's experts
// while the GPU combines A and runs A's layer l+1.  B's mixer only needs A's mixer of the same layer (K/V, GDN
// state), never A's experts, so nothing waits that did not wait before.  Every token's arithmetic is unchanged.
#if defined(STRATA_MOE_PROVIDER) && STRATA_MOE_PROVIDER
bool Verifier::prepare_window(int T, bool indexed, bool tree, cuda_provider::WindowPlan& plan, std::string& err) {
    const auto* owner = provider_;
    if (!owner) { err = "verify: cannot establish CUDA provider"; return false; }
    plan.owner = owner;
    plan.resident = ar_on();
    const bool split_wide_lookup = !indexed && !tree && T > kernels::kVerifyNarrowT && T <= 16 &&
                                   !strata::core::kqp_parallel_active() && !strata::core::r9700_q4_active() &&
                                   strata::kernels::mmvq_wide_exact_parse(std::getenv("STRATA_MMVQ_WIDE_EXACT")) == 0;
#if defined(STRATA_Q4_LITE) && !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL)
    plan.groups = (tp2_on() && T <= kernels::kFusedGrWideT) ? 1 : ((((split_ && T >= 2) || T > kernels::kVerifyMaxT || split_wide_lookup) && !indexed && !tree) ? 2 : 1);
#else
    plan.groups = ((split_ && T >= 2) || T > kernels::kVerifyMaxT || split_wide_lookup) && !indexed && !tree ? 2 : 1;
#endif
    const auto& g = *g_;
    const auto& layout = kernels::cpu::expert_layout();
    const int K = (int) ss_->k;
    const int N = (int) g.n_embd;
    {
        const auto& p=owner->profile();
        int devices=0;
        const bool single=cuda_provider::gr_pair_width(T,indexed) && cudaGetDeviceCount(&devices)==cudaSuccess && devices==1;
        const cuda_provider::DenseDevice device{CUDART_VERSION,p.hardware_code,p.policy_code,
            p.device.limits().processors,p.emulated,single};
        const bool images=single && device.qualify()==cuda_provider::DenseReason::selected &&
                          kernels::gr_pair_image(device_);
        plan.gr=cuda_provider::prepare_gr(device,T,N,g.hc,g.hc_lr,tree,prof_on_,images,indexed);
    }
    plan.blocks.resize(static_cast<std::size_t>(g.n_layers) * plan.groups);
    for (int l = (int) lb_; l < le_; ++l) {
        const LayerView v(*wt_, l);
        const auto type = [&](const char* field) {
            const auto* w = v.get(field);
            return w ? (int) w->native_type : -1;
        };
        const auto* fmt = layout.native && (size_t) l < layout.fmt.size() ? &layout.fmt[(size_t) l] : nullptr;
        for (int group = 0; group < plan.groups; ++group) {
            const int start = group ? (T + 1) / 2 : 0;
            const int count = plan.groups == 1 ? T : group ? T/2 : (T+1)/2;
            const operations::MoEBlockDesc op{count, {K, N, (int) g.n_ff},
                fmt ? (int) fmt->gu_type : -1, fmt ? (int) fmt->d_type : -1, (int) g.n_expert,
                {true, true, type("ffn_gate_shexp.weight"), type("ffn_up_shexp.weight"), type("ffn_down_shexp.weight")},
                layer_ar_.resident(plan.resident, l), execution::NumericalContract::stock(
                    execution::Backend::cuda, layer_ar_.resident(plan.resident, l))};
            const auto offset = (size_t) start * N;
            const cuda_provider::CombineBindings b{parts_ ? parts_ + offset*K : nullptr, nullptr,
                shared_ ? shared_ + offset : nullptr, nullptr, bo_ ? bo_ + offset : nullptr, nullptr};
            auto& block = plan.blocks[(size_t) l * plan.groups + group];
            block = cuda_provider::prepare_moe(*owner, op, b.aligned(), kPcieGroupRows);
        }
    }
    return true;
}

bool Verifier::record_window(int T, cudaStream_t cs, std::string& err, cuda_provider::WindowPlan& moe_plan) {
#else
bool Verifier::record_window(int T, cudaStream_t cs, std::string& err) {
#endif
    using namespace strata::kernels;
    last_rec_bitplane_ = -1;
    const ModelGeometry& g = *g_;
    const WeightTable& wt = *wt_;
    SessionState& ss = *ss_;
    const int64_t N = g.n_embd, HC = g.hc, K = ss.k, C = g.ssm_conv_channels, ZV = g.ssm_value_dim;
    const int64_t HV = g.ssm_v_heads, HK = g.ssm_k_heads, NH = g.n_head, HD = g.head_dim, NKV = g.n_head_kv;
    const int64_t IQ = g.idx_q_heads, ID = g.idx_key_dim, NE = g.n_expert, MT = max_t_;
    const QsaShapes s = shapes_of(g);
    const GrShapes gs{g.n_embd, g.hc, g.hc_lr};
    const uint64_t gdn_floats = (uint64_t) g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size +
                                (uint64_t) g.ssm_conv_channels * (g.ssm_d_conv - 1);
    const int64_t HS = (int64_t) NG_HIST * NG_HC_DIM;
    const int64_t TS = (s.idx_block - 1) * ID;
    const bool ple_on = ss.ple.ready() && ple_stage();
    auto Rt = [&](int t) { return R_ + (size_t) t * HC * N; };
    // a batch window is one group; a window past kVerifyMaxT tokens is always two (--lookup-max-t: each group holds
    // at most kVerifyMaxT, what the per-group kernels and the CPU experts take).  In wide builds (e.g. 128-row) where
    // exact wide kernels are off, split 9..16-row solo lookup windows into two groups of <= 8 rows so greedy text stays
    // bit-identical to 8-row builds on every GPU class.
    const bool split_wide_lookup = !batch_rec_ && !tree_rec_ && T > kVerifyNarrowT && T <= 16 &&
                                   !strata::core::kqp_parallel_active() && !strata::core::r9700_q4_active() &&
                                   strata::kernels::mmvq_wide_exact_parse(std::getenv("STRATA_MMVQ_WIDE_EXACT")) == 0;
#if defined(STRATA_Q4_LITE) && !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL)
    const int G = (tp2_on() && T <= kFusedGrWideT) ? 1 : ((((split_ && T >= 2) || T > kVerifyMaxT || split_wide_lookup) && !batch_rec_ && !tree_rec_) ? 2 : 1);
#else
    const int G = ((split_ && T >= 2) || T > kVerifyMaxT || split_wide_lookup) && !batch_rec_ && !tree_rec_ ? 2 : 1;
#endif
    // Pipelined windows must wait for the host verdict/snapshot fence before mutating state.
    const bool self_commit = T == 1 && !always_publish_ && !batch_rec_ && !STRATA_QFUSE_BLOCKS_SELF_COMMIT() && one_token_self_commit();   // see Verifier::commit
    static const bool dec_batch = [] { const char* v = std::getenv("STRATA_DEC_BATCH"); return v == nullptr || std::atoi(v) != 0; }();
    // A batch window's rows that belong to one slot (its token, then its proposals: --batch-mtp, the pipelined groups'
    // drafts) take the solo window's launches over that run: the K/V and indexer appends, the block scores, the top-k,
    // a streamed K/V's resolve and the attention once per run instead of once per row.  They are the same kernels with
    // n rows instead of 1, as the solo window runs them over its rows.  Opt-in (#5864, off until the two-card
    // measurement): STRATA_BATCH_SLOT_RUNS=1; unset, row by row, as before.
    static const bool slot_runs_env = [] { const char* v = std::getenv("STRATA_BATCH_SLOT_RUNS"); return v != nullptr && std::atoi(v) != 0; }();
    const bool slot_runs = batch_rec_ && dec_batch && slot_runs_env;
    // the end of the run of rows of row `first`'s slot in [first, end) (one row when the runs are off)
    auto run_end = [&](int first, int end, bool on) {
        int t = first + 1;
        while (on && t < end && brow_[t] == brow_[first]) ++t;
        return t;
    };
    // fork 34a35db: the GDN gates and the QSA indexer beside the projections (STRATA_SIDE_MIXER=1; 0 / unset = in line)
#ifdef STRATA_WITH_LOOP
    const bool loop_on = loop_adapter().loaded() && !bypass_loaded_;
    const int side_mixer_mode = loop_on ? 0 : g_side_mixer();
#else
    const int side_mixer_mode = g_side_mixer();
#endif
    const bool side_mixer = side_mixer_mode >= 1;
    const bool batch_side = batch_rec_ && batch_side_mixer_on();
    const bool side_proj = side_mixer_mode >= 2 && (!batch_rec_ || batch_side);   // fork b063c13: the GDN gate projection, the QSA queries
    auto branch = [&](cudaEvent_t e, cudaStream_t from, cudaStream_t to, const char* what) {
        if (to == side_) note_prio_fork(from);   // STRATA_GRAPH_PRIO: where the high-priority branch leaves cs
        if (cudaEventRecord(e, from) == cudaSuccess && cudaStreamWaitEvent(to, e, 0) == cudaSuccess) return true;
        err = std::string("verify: the mixer branch could not ") + what;
        return false;
    };
    // a batch window's rows each read their own slot's indexer: in line unless STRATA_BATCH_SIDE_MIXER=1
    const bool sidem = side_mixer && (!batch_rec_ || batch_side);
    auto stamp = [&](int64_t l, int i, int grp) {
        if (prof_on_ && grp == 0) gpu_stamp(prof_, (int) (l * kProfPer + i), cs);
        if (trace_m_ != nullptr) gpu_stamp(trace_m_, (int) ((l * kProfPer + i) * 2 + grp), cs);   // #649
    };
    const int tb_[2] = {0, (T + 1) / 2}, te_[2] = {G == 2 ? (T + 1) / 2 : T, T};
    // S26 STRATA_LFUSE=1: where the shared expert's gate / scale fusions apply (the paths they replace are the ones taken)
#if defined(STRATA_MOE_PROVIDER) && STRATA_MOE_PROVIDER
    const bool wide_lfuse = moe_plan.owner->wide();
    auto gr_read=[&](const FusedGrArgs* a,int n,float* scratch,void* stream,
                     unsigned long long* stamps=nullptr,int index=0) {
        return fused_gr_read_planned(moe_plan.gr,a,n,scratch,stream,stamps,index);
    };
#else
    auto gr_read=[](const FusedGrArgs* a,int n,float* scratch,void* stream,
                    unsigned long long* stamps=nullptr,int index=0) {
        return fused_gr_read_multi(a,n,scratch,stream,stamps,index);
    };
    const bool wide_lfuse = strata::core::wide_lfuse_16_enabled();
#endif
    const int lfuse_max_n = strata::core::wide_lfuse_16_max_n(strata::kernels::kVerifyMaxT, wide_lfuse);
    const int sh_w64_min_t =
#if !defined(STRATA_USE_HIP) && !defined(__HIPCC__) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_SYCL) && !defined(STRATA_GPU_SYCL) && !defined(SYCL_LANGUAGE_VERSION)
        wide_lfuse ? strata::kernels::shared_expert_w64_tc_min_tok() : 0;
#else
        0;
#endif
    auto lfuse_on = [&](int n) {
#if defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906)
        if ((strata::core::r9700_q4_active() && strata::core::r9700_q4_env_sub("STRATA_R9700_Q4_LFUSE", true)) ||
            strata::core::kqp_amd_dec()) {
            return ar_on() && native_moe_combine_enabled() && dec_batch && n >= 1 && n <= 32 &&
                   shared_expert_native_bf16_enabled();
        }
#endif
#if !defined(STRATA_USE_HIP) && !defined(__HIPCC__) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL)
        if (strata::core::kqp_cuda_active()) {
            const char* v = std::getenv("STRATA_LFUSE");
            if (v == nullptr || v[0] == '\0' || v[0] != '0') {
                return ar_on() && native_moe_combine_enabled() && dec_batch && n >= 1 && n <= 16 &&
                       shared_expert_native_bf16_enabled();
            }
        }
#endif
#ifdef STRATA_Q4_OPT   // qwen4-opt: the q4_lite shape also fuses a one-row window (n >= 1; the gate / up pair bit stays n > 1)
        return g_lfuse() && ar_on() && native_moe_combine_enabled() && dec_batch && (n > 1 || strata::core::q4_opt_enabled()) && n <= lfuse_max_n &&
               !strata::core::wide_lfuse_16_blocked_by_sh_w64_tc(n, sh_w64_min_t) &&
               shared_expert_native_bf16_enabled();
#else
        return g_lfuse() && ar_on() && native_moe_combine_enabled() && dec_batch && n > 1 && n <= lfuse_max_n &&
               !strata::core::wide_lfuse_16_blocked_by_sh_w64_tc(n, sh_w64_min_t) &&
               shared_expert_native_bf16_enabled();
#endif
    };
#if defined(STRATA_MOE_PROVIDER) && STRATA_MOE_PROVIDER
    if (moe_plan.groups != G || moe_plan.resident != ar_on()) {
        err = "verify: stale MoE window plan";
        return false;
    }
    cuda_provider::BoundMoEBlock moe_group[2]{};
#endif
    bool sg_gated_[2] = {false, false};   // per group: the combine applies the shared gate
    bool moe_ac_done_[2] = {false, false}; // per group: R9700 fused atomic combine into bo_
#if defined(STRATA_Q4_OPT) && !defined(STRATA_USE_HIP) && !defined(__HIPCC__) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL)
    struct Sh9State {
        bool active = false;
        bool forked = false;
        const void* gate = nullptr;
        const void* up = nullptr;
        const void* down = nullptr;
    };
    Sh9State sh9_[2];
#endif
#if STRATA_HAVE_EXPERT_WIDE
    struct WideState { bool on = false; strata::kernels::ExpertWideShared sh; } xw_[2];   // the group's layer runs expert_wide.cu, the shared expert and its gate inside
#endif
    if (!batch_rec_ && !tree_rec_) groups_[T] = G;
    // Programmatic dependent launch (pdl.hpp; sm_90+, opt-in: STRATA_DF_PDL=1): the window's quantizations and dense
    // projections may start while the kernel before them finishes, loading their weights before they wait for its
    // output.  Only a launch whose predecessors in the graph are all kernels gets programmatic edges; every value is
    // the same as without them.
    const bool dev_hits = !batch_rec_ && device_hits_active();
#ifdef STRATA_WITH_LOOP
    const bool dev_pcie_loop_block = loop_on;
#else
    constexpr bool dev_pcie_loop_block = false;
#endif
    const bool dev_pcie = device_pcie_fill_active(batch_rec_, tree_rec_, dev_pcie_loop_block);
    const int dev_pcie_per = (int) (G == 2 ? staging_blobs_ / 2 : staging_blobs_);
    const int dev_pcie_max_m = dev_pcie
        ? strata::core::device_pcie_fill_max_m_env(std::getenv("STRATA_DEVICE_PCIE_FILL_MAX_M"), dev_pcie_per)
        : 0;
#if defined(STRATA_GPU_METAL)
    constexpr bool pcie_ov_metal = true;
#else
    constexpr bool pcie_ov_metal = false;
#endif
    const bool pcie_fetch_ov = strata::core::pcie_fetch_overlap_active(
        pcie_fetch_overlap_, pcie_ov_metal, ar_on(), dev_hits, sink_.pcie_mode,
        pcie_cs_ != nullptr && pcie_fork_ != nullptr && pcie_join_ != nullptr,
        m_bal_ != nullptr, prof_on_);
    const int pcie_fetch_ctas = pcie_fetch_ov
        ? strata::core::pcie_fetch_overlap_ctas_env(std::getenv("STRATA_PCIE_OVERLAP_CTAS"))
        : 0;
#if defined(STRATA_GPU_METAL)
    constexpr bool tail_renorm_env = false;
#else
    static const bool tail_renorm_env = route_tail_renorm_env_on(std::getenv("STRATA_ROUTE_TAIL_RENORM"));
#endif
    const bool batch_pdl =
#ifdef STRATA_Q4_OPT
        batch_rec_ && strata::core::q4_opt_enabled() && (ar_on() || device_hits_active());
#else
        false;
#endif
    const bool pdl_on = G == 1 && pdl_supported() &&
        (std::getenv("STRATA_DF_PDL") != nullptr || ((ar_on() || dev_hits) && !batch_rec_) || batch_pdl);
    struct PdlScope {
        bool prev;
        explicit PdlScope(bool on) : prev(pdl_scope()) { pdl_scope() = on; }
        ~PdlScope() { pdl_scope() = prev; }
    } pdl_window(pdl_on);
    const bool layer_ar_active = layer_ar_.active && !ar_on();
    // BW-MEASURE (dispatch counters, include/strata/core/dispatch_stats.hpp): the window's counts go to the bin of this T and graph kind
    // (0 = zero-doorbell all-resident, 1 = doorbell graph with CPU / PCIe experts, 2 = batch)
    strata::dispatch::Scope dsp_scope(T, batch_rec_ ? 2 : (ar_on() ? 0 : 1));
    strata::dispatch::notef("win groups=%ld all_resident=%ld device_plan=%ld", (long) G, (long) ar_on(), (long) (dev_hits ? 2 : dev_pcie ? 3 : device_plan_));
    if (layer_ar_active)
        strata::dispatch::notef("win layer_ar=1 resident=%ld partial=%ld pdl=%ld",
                                (long) layer_ar_.resident_count, (long) layer_ar_.n_partial,
                                (long) (layer_ar_pdl_env_on_ && G == 1 && pdl_supported()));
    if (dev_pcie)
        strata::dispatch::notef("win device_pcie_fill=1 max_m=%ld per=%ld", (long) dev_pcie_max_m, (long) dev_pcie_per);
    strata::dispatch::notef("win pdl=%ld side_mixer=%ld side_proj=%ld", (long) pdl_on, (long) side_mixer_mode, (long) side_proj);
    strata::dispatch::notef("win df_branch=%ld sh_stream=%ld prof=%ld", (long) (df_branch_ && G == 1 && !batch_rec_ && !prof_on_ && !side_mixer), (long) sh_stream_on(), (long) prof_on_);
    if (pcie_fetch_ov)
        strata::dispatch::notef("win pcie_fetch_overlap=1 ctas=%ld", (long) pcie_fetch_ctas);
    strata::dispatch::notef("win flagb_memop=%ld", (long) strata::core::flag_b_memop_enabled());
    // STRATA_DF_BRANCH: mixer work that reads only the layer's input runs on a side stream inside the graph.  fork(i)
    // makes side i depend on everything captured on `cs` so far, join(i) makes `cs` depend on everything captured on
    // side i: a branch never races with what came before its fork or after its join.  Not in a split or batch window,
    // nor under the stage profiler (whose stamps are on `cs`).
    // BW-5 (STRATA_L2_PF=1, default off; CUDA only): while the graph waits for the CPU experts' rows, a low-priority side
    // stream pulls the NEXT layer's dense weights (the GGUF-form projections, the hyper-connection and router weights,
    // the shared expert's) into the L2 cache with prefetch hints.  The hints read and write nothing: the window's values
    // are the same bits.  STRATA_L2_PF_MIB=n keeps only the first n MiB of a layer's weights (in the order the layer
    // reads them), STRATA_L2_PF_BLOCKS the grid size.  One-token and all-resident windows are left alone.
    static const int l2pf_env = [] { const char* e = std::getenv("STRATA_L2_PF"); return e != nullptr ? std::atoi(e) : 0; }();
    std::vector<strata::kernels::L2PrefetchSet> l2pf;
#if defined(STRATA_USE_HIP)
    constexpr bool l2pf_cuda = false;   // the prefetch hint kernel is CUDA only
#else
    constexpr bool l2pf_cuda = true;
#endif
    if (l2pf_cuda && l2pf_env != 0 && G == 1 && !batch_rec_ && !prof_on_ && !ar_on()) {
        static const long l2pf_mib = [] { const char* e = std::getenv("STRATA_L2_PF_MIB"); return e != nullptr ? std::atol(e) : 0L; }();
        l2pf.resize((size_t) g.n_layers);
        std::vector<std::vector<std::pair<int, std::pair<const void*, uint64_t>>>> per((size_t) g.n_layers);
        for (const auto& kv : wt.all()) {
            const std::string& nm = kv.first;
            if (nm.compare(0, 4, "blk.") != 0) continue;
            char* endp = nullptr;
            const long li = std::strtol(nm.c_str() + 4, &endp, 10);
            if (endp == nm.c_str() + 4 || li < 0 || li >= (long) g.n_layers) continue;
            const WeightRef& w = kv.second;
            const void* p = nullptr;
            uint64_t b = 0;
            if (w.hc_q8 != nullptr) { p = w.hc_q8; b = (uint64_t) w.elements / 32 * 34; }
            else if (w.native_data != nullptr) { p = w.native_data; b = w.native_bytes; }
            else if (w.data != nullptr && w.resident) { p = w.data; b = w.bytes; }
            if (p == nullptr || b == 0) continue;
            // the order the layer reads them: the attention-side hyper-connection, the mixer / projections, the FFN side
            const int rank = nm.find("hc_attn_") != std::string::npos ? 0
                             : (nm.find("attn_") != std::string::npos || nm.find("ssm_") != std::string::npos || nm.find("indexer") != std::string::npos) ? 1
                             : nm.find("hc_ffn_") != std::string::npos ? 2
                             : nm.find("gate_inp") != std::string::npos ? 3 : 4;
            per[(size_t) li].push_back({rank, {p, b}});
        }
        uint64_t max_layer = 0;
        for (int64_t li = 0; li < g.n_layers; ++li) {
            auto& v = per[(size_t) li];
            std::stable_sort(v.begin(), v.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
            uint64_t kept = 0;
            for (const auto& e : v) {
                if (l2pf_mib > 0 && kept >= (uint64_t) l2pf_mib << 20) break;
                uint64_t b = e.second.second;
                if (l2pf_mib > 0 && kept + b > ((uint64_t) l2pf_mib << 20)) b = ((uint64_t) l2pf_mib << 20) - kept;
                l2pf[(size_t) li].add(e.second.first, b);
                kept += b;
            }
            max_layer = std::max<uint64_t>(max_layer, (uint64_t) l2pf[(size_t) li].total_bytes);
        }
        static bool l2pf_said = false;
        if (!l2pf_said) {
            l2pf_said = true;
            std::fprintf(stderr, "strata: STRATA_L2_PF=%d: next-layer dense-weight L2 prefetch while the window waits for CPU experts (largest layer %.1f MiB%s)\n",
                         l2pf_env, (double) max_layer / 1048576.0, l2pf_mib > 0 ? ", capped" : "");
        }
    }
    const bool br = df_branch_ && G == 1 && !batch_rec_ && !prof_on_ && !side_mixer;   // STRATA_SIDE_MIXER wins
    auto fork = [&](int i) {
        cudaEventRecord(df_fork_, cs);
        cudaStreamWaitEvent(df_side_[i], df_fork_, 0);
    };
    auto join = [&](int i) {
        cudaEventRecord(df_join_[i], df_side_[i]);
        cudaStreamWaitEvent(cs, df_join_[i], 0);
    };
    const int64_t nQall = g.n_qsa_layers();
    // a batch window: row t is slot t, whose state lives in its own session
    auto slot_ss = [&](int t) -> SessionState& { return batch_rec_ ? *slots_[(size_t) brow_[t]] : ss; };
    const int hrow0 = batch_rec_ ? row_base_ : 0;   // a slot group's own hand-off rows
    // STRATA_BATCH_SELF_COMMIT: the window keeps its rows (no commit graph, nothing to snapshot for one)
    const SessionState& scratch_ss =
        ss.meta_only && !slots_.empty() && slots_[0] != nullptr ? *slots_[0] : ss;
    const bool keep_rows = batch_rec_ && batch_self_commits(brow_, T);

#if defined(STRATA_Q4_LITE) && defined(STRATA_Q4_SM120_FILL)
    // STRATA_L2_LOADER: beside the whole window, from its start; joined at the capture's end (capture()), where it delays nothing
    int* loader_counter = nullptr;
    loader_open_ = false;
#ifdef STRATA_WITH_LOOP
    const bool loader_plain = !loop_on && !cyclic();
#else
    const bool loader_plain = true;
#endif
    if (loader_cs_ != nullptr && !l2_loader_off(T, batch_rec_) && loader_plain && G == 1 && (!batch_rec_ || strata::core::chats::loader()) && !prof_on_ && trace_m_ == nullptr && ar_on() && lb_ == 0 && le_ == g.n_layers) {
        const L2Loader& ld = l2_loader_of(wt, g, false, l2_loader_wide(T));
        if (ld.phases > 0) {
            cudaEventRecord(ev_loader_, cs);
            cudaStreamWaitEvent(loader_cs_, ev_loader_, 0);
            strata::kernels::l2_loader(ld.list, ld.start, ld.phases, ld.counter, l2_loader_blocks(), loader_cs_);
            strata::core::sm120_fill::hit(strata::core::sm120_fill::kL2Loader);
            loader_counter = ld.counter;
            loader_open_ = true;
        }
    }
#endif
    // ---- the window's inputs, from mapped staging.  With branches the steps and positions (first read by the first
    // layer's mixer) cross PCIe on side 1 beside the embedding and the first hyper-connection read.
    copy_i32_from_mapped(tok_, m_tok_, T, cs);
    if (tree_rec_) {
        copy_i32_from_mapped(d_tree_parent_, m_tree_parent_, 2 * kTreeCap, cs);
        copy_i32_from_mapped(reinterpret_cast<int32_t*>(d_tree_anc_),
                             reinterpret_cast<const int32_t*>(m_tree_anc_), T, cs);
    }
#ifdef STRATA_WITH_LOOP
    if (loop_on && cd_omega_ != nullptr && m_cd_omega_ != nullptr)
        copy_from_mapped(cd_omega_, m_cd_omega_, ((int64_t) T + 3) & ~3ll, cs);
#endif
    bool inputs_pending = false;
    cudaStream_t in_s = cs;
    if (br) {
        fork(1);
        in_s = df_side_[1];
        inputs_pending = true;
    }
    copy_i32_from_mapped(step_, m_step_, (int64_t) T * kStepCount, in_s);
    copy_i32_from_mapped(pos_, m_pos_, (int64_t) MT * (NH + NKV + IQ), in_s);
    // per-ROW positions of the K rows [t][NKV] and the indexer query rows [t][IQ] (for batched RoPE)
    const int32_t* pos_k = pos_ + MT * NH;
    const int32_t* pos_i = pos_ + MT * (NH + NKV);

    // ---- the embeddings, broadcast to the hc streams - or, in a later stage of a layer split, the previous stage's
    // residual, pending write and inject (see set_stage)
    const int64_t HB = Verifier::handoff_floats(g);
#ifdef STRATA_WITH_LOOP
    const bool cyc = cyclic() && !bypass_loaded_ && !batch_rec_;
    const strata::kernels::LoopVisit* cvis = cyc ? &cyc_visits_[(size_t) cyc_visit_] : nullptr;
    if (cyc ? !cvis->embed : lb_ > 0) {
        const float* hin = (cyc ? cyc_hand_in_ : hand_in_) + (size_t) hrow0 * HB;   // the group's rows: [R][bo][inj] contiguous
#else
    if (lb_ > 0) {
        const float* hin = hand_in_ + (size_t) hrow0 * HB;   // the group's rows: [R][bo][inj] contiguous
#endif
        // the overlapped split: this graph was launched before the previous stage finished - wait for its hand-off
#ifdef STRATA_WITH_LOOP
        if (hflag_in_d_ != nullptr && !batch_rec_ && !cyc) wait_handoff(hflag_in_d_, 1u, herr_d_, g_split_wait_ns, cs);
#else
        if (hflag_in_d_ != nullptr && !batch_rec_) wait_handoff(hflag_in_d_, 1u, herr_d_, g_split_wait_ns, cs);
#endif
        copy_from_mapped(R_, hin, (int64_t) T * HC * N, cs);
        copy_from_mapped(bo_, hin + (size_t) T * HC * N, (int64_t) T * N, cs);
        copy_from_mapped(inj2_, hin + (size_t) T * (HC + 1) * N, (int64_t) T * HC, cs);
#ifdef STRATA_WITH_LOOP
        // a cyclic visit on a later pass: the previous pass's core output - the residual itself on the wrap into the
        // core's first stage, else relayed after the hand-off (the workspace entry overwrites R, so never an alias)
        if (cyc && cvis->mprev_in == 1)
            cudaMemcpyAsync(R_mprev_, R_, (size_t) T * HC * N * sizeof(float), cudaMemcpyDeviceToDevice, cs);
        else if (cyc && cvis->mprev_in == 2)
            copy_from_mapped(R_mprev_, hin + (size_t) T * HB, (int64_t) T * HC * N, cs);
#endif
    } else if (const NativeEmbed* ne = native_embed()) {       // plan v0.3 P6: the GGUF-form table
        ne->gather_dev(tok_, T, emb_, cs);
        broadcast_streams(emb_, R_, N, (int) HC, T, cs);
    } else {
        const WeightRef* w = wt.find("token_embd.weight");
        if (w == nullptr || w->codebook_iq4nl || (w->code_bits != 2 && w->code_bits != 4 && w->code_bits != 8)) {
            err = "verify: token_embd.weight is missing or not an S2/S4/S8 tensor";
            return false;
        }
        const auto* codes = (const uint8_t*) w->data;
        const auto* scales = (const float*) (codes + w->codes_bytes);
        const auto* offsets = w->has_offset ? (const float*) (codes + w->codes_bytes + w->scales_bytes) : nullptr;
        const uint64_t row_codes = (uint64_t) (w->ne0 / (8 / w->code_bits));
        const uint64_t row_groups = (uint64_t) (w->ne0 / w->group_elems);
        embedding_gather_dev(codes, scales, offsets, tok_, T, w->ne0, w->code_bits, w->code_bias, w->group_elems,
                             row_codes, row_groups, emb_, cs);
        broadcast_streams(emb_, R_, N, (int) HC, T, cs);
    }

#ifdef STRATA_WITH_LOOP
    // execution schedule (0..n_layers-1 when loop adapter is off or bypassed; expands core passes when on)
    const auto loop_plan = cyc ? cvis->steps : build_loop_schedule(g.n_layers, g.qsa_interval, lb_, le_, bypass_loaded_);
#else
    // per-layer state indices (GDN and QSA layers are numbered separately)
    std::vector<int64_t> gdn_idx((size_t) g.n_layers, -1), qsa_idx((size_t) g.n_layers, -1);
    {
        int64_t qi = 0, gi = 0;
        for (int64_t l = 0; l < g.n_layers; ++l) {
            if (is_qsa_layer(g, l)) qsa_idx[(size_t) l] = qi++;
            else gdn_idx[(size_t) l] = gi++;
        }
    }
#endif

#ifdef STRATA_WITH_LOOP
    // ---------------------------------------------------------------- pre(sidx, group): up to the ring
    auto pre = [&](size_t sidx, int grp) -> bool {
        const LoopStep& stp = loop_plan[sidx];
        const int64_t l = stp.layer;
        const int pass = stp.pass;
#else
    // ---------------------------------------------------------------- pre(l, group): up to the ring
    auto pre = [&](int64_t l, int grp) -> bool {
#endif
        const bool layer_ar_here = layer_ar_.resident(ar_on(), l);
        PdlScope pdl_layer(strata::core::layer_ar_pdl_for_layer(pdl_on, layer_ar_pdl_env_on_, pdl_supported(), G,
                                                                layer_ar_, l));
        const int tb = tb_[grp], te = te_[grp], n = te - tb;
        stamp(l, 0, grp);
#ifdef STRATA_WITH_LOOP
        if (stp.save_anchor_before) {
            cudaMemcpyAsync(R_anchor_ + (size_t) tb * HC * N, Rt(tb), (size_t) n * HC * N * sizeof(float),
                            cudaMemcpyDeviceToDevice, cs);
        }
        if (stp.run_workspace_entry) {
            loop_workspace_entry(R_anchor_ + (size_t) tb * HC * N, R_mprev_ + (size_t) tb * HC * N, Rt(tb),
                                 pass - 1, n, cs);
        }
        if (stp.run_cross_pass_mixer) {
            loop_cross_pass_mixer(Rt(tb), R_mprev_ + (size_t) tb * HC * N, Rt(tb), pass - 1, stp.core_step, n, cs);
        }
#endif
        const LayerView v(wt, l);
        const char* pfx[2] = {"hc_attn_", "hc_ffn_"};
        const WeightRef *wn[2], *wd[2], *wu[2], *wi[2];
        for (int h = 0; h < 2; ++h) {
            wn[h] = need(v, (std::string(pfx[h]) + "norm.weight").c_str(), err);
            wd[h] = need(v, (std::string(pfx[h]) + "down.weight").c_str(), err);
            wu[h] = need(v, (std::string(pfx[h]) + "up.weight").c_str(), err);
            wi[h] = need(v, (std::string(pfx[h]) + "inject.weight").c_str(), err);
            if (!wn[h] || !wd[h] || !wu[h] || !wi[h]) return false;
        }
#ifdef STRATA_WITH_LOOP
        // the previous step's FFN write, folded into this step's first read (unless already materialized)
        bool pending = loop_on
                           ? (stp.pending_before && sidx > 0 && !cvec().covers(loop_plan[sidx - 1].layer))
                           : (l > 0 && !cvec().covers(l - 1));
        if (l == 1 && pass == 0 && ple_on) {
#else
        // the previous layer's FFN write, folded into this layer's first read (a control vector after it has
        // already applied it)
        bool pending = l > 0 && !cvec().covers(l - 1);
        if (l == 1 && ple_on) {
#endif
            if (grp == 0) {
                if (ar_on()) wait_flag_ge(m_flag_, 1, cs);
                copy_from_mapped(ple_, m_ple_, (int64_t) T * N, cs);
                if (!batch_rec_ && !self_commit) copy_from_mapped(hist_snap_ + (size_t) max_t_ * HS, ss.ple.hist, HS, cs);   // drop_window
            }
            float* normalized = (float*) ((uint8_t*) ss.ple.scratch + ple_block_scratch_bytes());
            static const bool ple_batch_env = [] {
                const char* e = std::getenv("STRATA_PLE_BATCH");
                return !e || e[0] != '0';
            }();
            const bool ple_batch_kv = ple_batch_env && dec_batch && n > 1 && ss.ple.w.key_bf16 != nullptr &&
                                      ss.ple.w.value_bf16 != nullptr && ple_native_bf16_enabled() &&
                                      ple_native_postops_enabled();
            // S25 (STRATA_PLE_BATCH=1): the key and value projections depend only on each row's n-gram embedding, so
            // the group's rows run through the multi-row forms of the same kernels (the weights read once); every
            // row's arithmetic is the single-row call's. The history-dependent rest stays row by row.
            static const bool ple_batch = [] { const char* e = std::getenv("STRATA_PLE_BATCH"); return e && e[0] == '1'; }();
            PleWeights pw = ss.ple.w;
            const bool nkey = pw.key_native_data != nullptr && pw.key_bf16 == nullptr;
            const bool ple_tree_proj = tree_rec_ && !ple_batch_kv && n > 1 &&
                                       (pw.key_bf16 != nullptr || nkey) && pw.value_bf16 != nullptr;
            const bool batched = !ple_batch_kv && (ple_batch || ple_tree_proj) && n > 1 &&
                                 (pw.key_bf16 != nullptr || nkey) && (ple_native_bf16_enabled() || ple_tree_proj);
            if (ple_batch_kv) {
                try {
                    bf16_gemv_fp32_mmvf_multi(ple_ + (size_t) tb * N, N, ss.ple.w.key_bf16,
                                              xn_ + (size_t) tb * HC * N, HC * N, N, HC * N, n, cs);
                    bf16_gemv_fp32_mmvf_multi(ple_ + (size_t) tb * N, N, ss.ple.w.value_bf16,
                                              z_ + (size_t) tb * N, N, N, N, n, cs);
                } catch (const std::exception& e) {
                    err = std::string("verify PLE multi: ") + e.what();
                    return false;
                }
            } else if (batched) {
                try {
                    if (pw.key_bf16 != nullptr)
                        bf16_gemv_fp32_mmvf_multi(ple_ + tb * N, N, pw.key_bf16, ple_key_ + (size_t) tb * NG_HC_DIM,
                                                  NG_HC_DIM, N, NG_HC_DIM, n, cs);
                    else {
                        native_quantize_q8_1(ple_ + tb * N, xq_, (int) N, n, cs);
                        native_mmvq(pw.key_native_type, pw.key_native_data, xq_, ple_key_ + (size_t) tb * NG_HC_DIM,
                                    (int) N, NG_HC_DIM, n, cs);
                    }
                    bf16_gemv_fp32_mmvf_multi(ple_ + tb * N, N, pw.value_bf16, ple_val_ + tb * N, N, N, N, n, cs);
                } catch (const std::exception& e) {
                    err = std::string("verify PLE batch: ") + e.what();
                    return false;
                }
            }
            // STRATA_DF_PLE (opt-in: STRATA_DF_PLE=1): the window's post-projection steps in one pass, bitwise the per-token loop
            // below (the norms divide at run time as its norms do; the history advances token by token), which also
            // writes the commit's history snapshots.  Scratch: layer 0's expert rows, combined by now, and the
            // hyper-connection read's `lo_`, which the read below rewrites.
#ifdef STRATA_RTX30_CUDA
            static const int ple_post_env_tri = [] {
#else  // not STRATA_RTX30_CUDA: the base text
            static const bool ple_post_env = [] {
#endif  // STRATA_RTX30_CUDA
                const char* e = std::getenv("STRATA_DF_PLE");
#ifdef STRATA_RTX30_CUDA
                if (e == nullptr || e[0] == '\0') return -1;
                return std::atoi(e) != 0 ? 1 : 0;
#else  // not STRATA_RTX30_CUDA: the base text
                return e != nullptr && std::atoi(e) != 0;
#endif  // STRATA_RTX30_CUDA
            }();
#ifdef STRATA_RTX30_CUDA
            const bool ple_post_env = (ple_post_env_tri >= 0)
                ? (ple_post_env_tri != 0)
                : strata::core::rtx30_q4_feature_exact("STRATA_RTX30_Q4_DF_PLE", true);
#endif  // STRATA_RTX30_CUDA
#if !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL)
            const bool ple_post = (ple_batch_kv || (batched && (ple_native_postops_enabled() || tree_rec_))) &&
                                  (ple_post_env || tree_rec_);
#else
            const bool ple_r97 = (strata::core::r9700_q4_active() &&
                                  strata::core::r9700_q4_env_sub("STRATA_R9700_Q4_PLE_POST", true)) ||
                                 strata::core::kqp_amd_dec();
            const bool ple_post = (ple_batch_kv || (batched && (ple_native_postops_enabled() || tree_rec_))) &&
                                  (ple_post_env || ple_r97 || tree_rec_) && (!batch_rec_ || (slot_runs && !keep_rows));
#endif
            if (tree_rec_ && !ple_post) {
                err = "verify: tree PLE requires BF16 or native key and BF16 value projections";
                return false;
            }
            // #783 PR-g (stuchapin909): the window's residual writes in one launch (STRATA_NO_MULTI_GR=1: per token)
            const bool multi_write = pending && !ple_post && dec_batch && !g_no_multi_gr && n > 1;
            if (multi_write) gr_write_multi(Rt(tb), bo_ + tb * N, inj2_ + tb * HC, gs, Rt(tb), n, cs);
            if (ple_post) {
                float* qn = parts_ + (size_t) tb * K * N;           // n x 10240 (K * N = 25600 per row)
                float* gated = hit_out_ + (size_t) tb * K * N;      // n x 10240
                float* pgate = lo_ + (size_t) tb * g.hc_lr;         // n x 4
                try {
                    if (pending) {
                        if (gr_native_mmvf_enabled())   // gr_write's native write for the n rows in one launch
                            native_gr_post_multi(Rt(tb), bo_ + tb * N, inj2_ + tb * HC, Rt(tb), (int) N, (int) HC, n, HC * N,
                                                 N, HC, cs);
                        else
                            for (int t = tb; t < te; ++t) gr_write(Rt(t), bo_ + t * N, inj2_ + t * HC, gs, Rt(t), cs);
                    }
                    float* pk_buf = ple_batch_kv ? xn_ : ple_key_;
                    float* pv_buf = ple_batch_kv ? z_ : ple_val_;
#if !defined(STRATA_GPU_METAL)
                    if (tree_rec_) {
                        native_ple_postops_tree_snap(pk_buf + (size_t) tb * HC * N, Rt(tb), pv_buf + (size_t) tb * N,
                                                     ss.ple.hist, ss.ple.w, qn, gated, pgate, n, d_tree_parent_,
                                                     hist_snap_ + (size_t) tb * HS, cs);
                    } else
#endif
                    if (batch_rec_) {
#if !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL)
                        float* histories[kVerifyMaxT];
                        for (int t = tb; t < te; ++t) histories[t - tb] = slot_ss(t).ple_hist;
                        native_ple_postops_slot_batch(pk_buf + (size_t) tb * HC * N, Rt(tb), pv_buf + (size_t) tb * N,
                                                      histories, ss.ple.w, qn, gated, pgate, n,
                                                      keep_rows ? nullptr : hist_snap_ + (size_t) tb * HS, cs);
#else
                        for (int t = tb; t < te;) {
                            const int first = t;
                            t = run_end(first, te, true);
                            const int m = t - first;
                            native_ple_postops_batch_snap(pk_buf + (size_t) first * HC * N, Rt(first), pv_buf + (size_t) first * N,
                                                          slot_ss(first).ple_hist, ss.ple.w, qn, gated, pgate, m,
                                                          hist_snap_ + (size_t) first * HS, cs);
                        }
#endif
                    } else {
                        native_ple_postops_batch_snap(pk_buf + (size_t) tb * HC * N, Rt(tb), pv_buf + (size_t) tb * N, ss.ple.hist,
                                                      ss.ple.w, qn, gated, pgate, n, hist_snap_ + (size_t) tb * HS, cs);
                    }
                } catch (const std::exception& e) {
                    err = std::string("verify PLE (window): ") + e.what();
                    return false;
                }
            } else
            for (int t = tb; t < te; ++t) {
                if (batched) { pw.pre_key = ple_key_ + (size_t) t * NG_HC_DIM; pw.pre_value = ple_val_ + t * N; }
                if (pending && !multi_write) gr_write(Rt(t), bo_ + t * N, inj2_ + t * HC, gs, Rt(t), cs);
                PleOut po;
                po.normalized = normalized;
                po.result = Rt(t);
                float* hist = batch_rec_ ? slot_ss(t).ple_hist : ss.ple.hist;   // the row's own history
                try {
                    if (ple_batch_kv) {
                        ple_block_projected(xn_ + (size_t) t * HC * N, z_ + (size_t) t * N, Rt(t), hist,
                                            ss.ple.w, po, ss.ple.scratch, cs);
                    } else {
                        ple_block(ple_ + t * N, Rt(t), hist, pw, po, ss.ple.scratch, cs);
                    }
                    ple_history_advance(hist, normalized, cs);
                } catch (const std::exception& e) {
                    err = std::string("verify PLE: ") + e.what();
                    return false;
                }
                if (!keep_rows) copy_from_mapped(hist_snap_ + (size_t) t * HS, hist, HS, cs);
            }
            pending = false;
        }
        auto gr_read_group = [&](int half, bool apply, float* inj_prev, float* inj_out) {
            strata::dispatch::notef("hc read: weights Q8_0 copies=%ld (0 = bf16 rows), half=%ld, qfuse=%ld", (long) (wd[half]->hc_q8 != nullptr), (long) half, (long) (qcnt_ != nullptr));
            FusedGrArgs fa[kFusedGrWideT];
#if defined(STRATA_Q4_LITE)
            bool all_q8 = (n > 0);
            for (int t0 = tb; t0 < te; t0 += kFusedGrWideT) {
                const int cn = std::min(kFusedGrWideT, te - t0);
                for (int t = t0; t < t0 + cn; ++t) {
                    FusedGrArgs& a = fa[t - t0];
                    a.R = Rt(t); a.R_out = Rt(t); a.apply = apply;
                    a.bo_prev = bo_ + t * N; a.inj_prev = inj_prev + t * HC;
                    a.w_norm = (const float*) wn[half]->data; a.w_down = (const uint16_t*) wd[half]->data;
                    a.w_up = (const uint16_t*) wu[half]->data; a.w_inject = (const uint16_t*) wi[half]->data;
                    a.q8_down = (const uint8_t*) wd[half]->hc_q8; a.q8_up = (const uint8_t*) wu[half]->hc_q8;
                    a.q8_inject = (const uint8_t*) wi[half]->hc_q8;
                    a.s_down = wd[half]->q8_scale; a.s_up = wu[half]->q8_scale;
                    a.eps = EPS; a.lo = lo_ + t * g.hc_lr; a.rs = rs_ + t * HC;
                    a.inject_out = inj_out + t * HC; a.mixed = mixed_ + t * N;
                    if (qcnt_ != nullptr) {   // S26 STRATA_QFUSE: the consumer's q8_1 image written by the read itself
                        a.q8_cnt = qcnt_;
                        if (half == 0) a.q8_mixed = xq_ + (size_t) (t - tb) * (N / 32) * 36;
                        else if (strata::kernels::cpu::expert_layout().native) a.q8_mixed = nat_xq_ + (size_t) t * (N / 32) * 36;
                    }
                }
                if (strata::kernels::fused_gr_read_persist(fa, cn, cs)) { all_q8 = false; continue; }
                if (!gr_read(fa, cn, xn_ + (size_t) t0 * HC * N, cs, (prof_on_ && grp == 0 && t0 == tb) ? prof_ : nullptr,
                             (int) (l * kProfPer + (half == 0 ? 27 : 30)))) all_q8 = false;
            }
            return all_q8;
#else
            for (int t = tb; t < te; ++t) {
                FusedGrArgs& a = fa[t - tb];
                a.R = Rt(t); a.R_out = Rt(t); a.apply = apply;
                a.bo_prev = bo_ + t * N; a.inj_prev = inj_prev + t * HC;
                a.w_norm = (const float*) wn[half]->data; a.w_down = (const uint16_t*) wd[half]->data;
                a.w_up = (const uint16_t*) wu[half]->data; a.w_inject = (const uint16_t*) wi[half]->data;
                a.q8_down = (const uint8_t*) wd[half]->hc_q8; a.q8_up = (const uint8_t*) wu[half]->hc_q8;
                a.q8_inject = (const uint8_t*) wi[half]->hc_q8;
                a.s_down = wd[half]->q8_scale; a.s_up = wu[half]->q8_scale;
                a.eps = EPS; a.lo = lo_ + t * g.hc_lr; a.rs = rs_ + t * HC;
                a.inject_out = inj_out + t * HC; a.mixed = mixed_ + t * N;
                if (qcnt_ != nullptr) {   // S26 STRATA_QFUSE: the consumer's q8_1 image written by the read itself
                    a.q8_cnt = qcnt_;
                    if (half == 0) a.q8_mixed = xq_ + (size_t) (t - tb) * (N / 32) * 36;
                    else if (strata::kernels::cpu::expert_layout().native) a.q8_mixed = nat_xq_ + (size_t) t * (N / 32) * 36;
                }
            }
            if (strata::kernels::fused_gr_read_persist(fa, n, cs)) return false;   // STRATA_HC_PERSIST=1; q8_mixed is never set there
            return gr_read(fa, n, xn_ + (size_t) tb * HC * N, cs, (prof_on_ && grp == 0) ? prof_ : nullptr,
                                (int) (l * kProfPer + (half == 0 ? 27 : 30)));
#endif
        };
        const bool q8_attn = gr_read_group(0, pending, inj2_, inj_);   // true: xq_ holds mixed's q8_1 (STRATA_QFUSE)
        // --draft-tap block-input: the tensor this layer's attention reads, after the hyper-connection mix and per-stream norm (gr_read
        // above, into mixed_) and before any attention kernel - the Qwen4/RadixArk tap.  The default style taps the layer's completed output
        // in post() instead (df2_tap_gr); each style writes the layer's own tap slot only, so neither can overwrite the other.
#if defined(STRATA_HAVE_DFLASH2)
#ifdef STRATA_WITH_LOOP
        if (tap_on_ && tap_block_ && (!batch_rec_ || tap_batch_) && l >= 0 && l < (int64_t) tap_slot_.size() && tap_slot_[(size_t) l] >= 0 &&
            loop_tap_pass(stp, loop_adapter(), bypass_loaded_)) {
#else
        if (tap_on_ && tap_block_ && (!batch_rec_ || tap_batch_) && l >= 0 && l < (int64_t) tap_slot_.size() && tap_slot_[(size_t) l] >= 0) {
#endif
            const int64_t nt = (int64_t) tap_layers_.size();
            strata::kernels::df2_tap_rows(mixed_ + (size_t) tb * N, tap_dev_ + ((size_t) tb * nt + (size_t) tap_slot_[(size_t) l]) * N,
                                          nt * N, N, 1, n, cs);
        }
#endif
        {   // measurement only: STRATA_DUMMY_NODES=k adds k empty kernel nodes per layer (what one node costs in a window)
            static const int dummy = [] { const char* e = std::getenv("STRATA_DUMMY_NODES"); return e != nullptr ? std::atoi(e) : 0; }();
            for (int d = 0; d < dummy; ++d) gpu_noop(cs);
        }
        if (inputs_pending) {   // the window's steps and positions, before the first mixer reads them
            join(1);
            inputs_pending = false;
        }
        stamp(l, 1, grp);
        float* xm = mixed_ + tb * N;
        bool il_ready = false;   // xil_ holds xq_'s interleaved copy (reset whenever xq_ is rewritten)
        // a projection input's q8_1 blocks and their interleaved copy in one launch (native_quantize_q8_1_il, the same
        // bytes): Turing default (+0.5..+1 % decode, two launches fewer per GDN layer and per QSA layer); STRATA_QIL=0 / 1
        // forces it off / on
        auto quant_in = [&](const float* x, int n_in) {
#if !defined(STRATA_USE_HIP)
            static const int qil_env = [] { const char* v = std::getenv("STRATA_QIL"); return v != nullptr ? std::atoi(v) : -1; }();
            const bool qil = qil_env >= 0 ? qil_env != 0 : device_is_sm75();
            if (qil && n >= 2 && n <= 4 && g_mmvq_il()) {
                strata::kernels::native_quantize_q8_1_il(x, xq_, xil_, n_in, n, cs);
                il_ready = true;
                return;
            }
#endif
            native_quantize_q8_1(x, xq_, n_in, n, cs);
            il_ready = false;
        };
        auto mm = [&](const WeightRef* w, float* out, int n_in, int n_out) {
            if (g_mmvq_il() && strata::kernels::native_mmvq_il_supported(w->native_type, n, n_out)) {
                if (!il_ready && n >= 2) {   // one column reads the plain q8_1 blocks
                    strata::kernels::native_q8_1_interleave(xq_, xil_, n_in, n, cs);
                    il_ready = true;
                }
                strata::kernels::native_mmvq_il(w->native_type, w->native_data, xq_, xil_, out, n_in, n_out, n, cs);
            } else {
                native_mmvq(w->native_type, w->native_data, xq_, out, n_in, n_out, n, cs);
            }
        };
        try {
            if (!is_qsa_layer(g, l)) {
                // ======================= GDN =======================
                const WeightRef *wqkv = need(v, "attn_qkv.weight", err), *wg = need(v, "attn_gate.weight", err),
                                *wout = need(v, "ssm_out.weight", err), *wa = need(v, "ssm_alpha.weight", err),
                                *wb = need(v, "ssm_beta.weight", err), *wc = need(v, "ssm_conv1d.weight", err),
                                *wnm = need(v, "ssm_norm.weight", err), *wdt = need(v, "ssm_dt.bias", err),
                                *wsa = need(v, "ssm_a", err);
                if (!wqkv || !wg || !wout || !wa || !wb || !wc || !wnm || !wdt || !wsa) return false;
                if (!native_of(wqkv, v.name("attn_qkv.weight"), err) || !native_of(wg, v.name("attn_gate.weight"), err) ||
                    !native_of(wout, v.name("ssm_out.weight"), err))
                    return false;
#ifdef STRATA_WITH_LOOP
                const int64_t gi = stp.gdn_slot;
#else
                const int64_t gi = gdn_idx[(size_t) l];
#endif
                float* state = ss.gdn_state + (size_t) (gi - ss.gdn_ord0) * gdn_floats;
                float* conv = state + (uint64_t) g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size;
                float* qkv = qkv_L_ + (size_t) gi * MT * C;
                float* hb = h_L_ + (size_t) gi * MT * C;
                float* gate = gate_L_ + (size_t) gi * MT * HV;
                float* beta = beta_L_ + (size_t) gi * MT * HV;
#if defined(STRATA_Q4_LITE) && defined(STRATA_Q4_SM120_FILL)
                strata::kernels::GdnWideLayer gwl;   // gdn_wide.cu: this layer, if the window is one conversation's
                auto gdn_wide_plan_here = [&]() -> strata::kernels::GdnWidePlan {
                    if (batch_rec_ || tree_rec_ || G != 1 || tb != 0 || br || wqkv->native_type != 8 || wg->native_type != 8 || wout->native_type != 8) return {};
#ifdef STRATA_WITH_LOOP
                    if (loop_on) return {};
#endif
                    gwl.xq = xq_; gwl.x = xm; gwl.w_qkv = wqkv->native_data; gwl.w_z = wg->native_data; gwl.qkv = qkv; gwl.z = z_;
                    gwl.wa = (const uint16_t*) wa->data; gwl.wb = (const uint16_t*) wb->data; gwl.dt = (const float*) wdt->data; gwl.ssm_a = (const float*) wsa->data;
                    gwl.gate = gate; gwl.beta = beta; gwl.state = state; gwl.hist = conv; gwl.conv_w = (const float*) wc->data; gwl.h = hb;
                    gwl.gamma = (const float*) wnm->data; gwl.y = y_; gwl.xq_out = g_qfuse() ? (void*) xq_ : nullptr;
                    gwl.n_embd = (int) N; gwl.channels = (int) C; gwl.value_dim = (int) ZV; gwl.h_k = (int) HK; gwl.h_v = (int) HV; gwl.T = n; gwl.eps = EPS; gwl.commit = self_commit;
                    return strata::kernels::gdn_wide_plan(gwl);
                };
#endif
#ifdef STRATA_WITH_LOOP
                const bool has_gdn_l = loop_on && loop_adapter().has_gdn_lora(pass, l);
                const bool has_ab_l = loop_on && (loop_adapter().has_lora(pass, l, LoopTarget::kGdnA) ||
                                                  loop_adapter().has_lora(pass, l, LoopTarget::kGdnB));
                const bool gdn_sidem = sidem && !has_gdn_l;
                const bool gdn_side_proj = side_proj && !has_gdn_l;
                const bool gdn_br = br && !has_gdn_l;
                const bool use_mk = !has_gdn_l && g_megakernel() && mk_counters_ != nullptr && lb_ == 0 && le_ == g.n_layers &&
#if defined(STRATA_Q4_LITE) && !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL)
                                    !tp2_on() &&
#endif
                                    next_ == nullptr && !gdn_br && !gdn_sidem && !gdn_side_proj && !batch_rec_ && !self_commit &&
#else
                const bool use_mk = g_megakernel() && mk_counters_ != nullptr && lb_ == 0 && le_ == g.n_layers &&
                                    next_ == nullptr && !br && !sidem && !side_proj && !batch_rec_ && !self_commit &&
#endif
                                    tb == 0 && n >= 1 && n <= 8 && wqkv->native_type == 8 && wg->native_type == 8 &&
                                    wout->native_type == 8 &&
                                    // the megakernel reads the GGUF blocks: none left in a STRATA_Q8_INPLACE=1 matrix
                                    !strata::kernels::native_q8_0_is_inplace(wqkv->native_data) &&
                                    !strata::kernels::native_q8_0_is_inplace(wg->native_data) &&
                                    !strata::kernels::native_q8_0_is_inplace(wout->native_data);
                if (use_mk) {
                    mk_in_graph_ = true;
                    strata::kernels::MkGdnArgs mka;
                    mka.x = xm; mka.xq = xq_; mka.w_qkv = wqkv->native_data; mka.w_z = wg->native_data; mka.w_out = wout->native_data;
                    mka.qkv = qkv; mka.z = z_; mka.hist = conv; mka.w_conv = (const float*) wc->data; mka.h = hb;
                    mka.w_alpha = (const uint16_t*) wa->data; mka.w_beta = (const uint16_t*) wb->data;
                    mka.dt = (const float*) wdt->data; mka.ssm_a = (const float*) wsa->data; mka.gate = gate; mka.beta = beta;
                    mka.state = state; mka.gamma = (const float*) wnm->data; mka.y = y_; mka.yq = xq_; mka.bo = bo_;
                    mka.n_embd = (int) N; mka.conv_channels = (int) C; mka.value_dim = (int) ZV; mka.h_k = (int) HK; mka.h_v = (int) HV;
                    mka.eps = EPS; mka.counters = mk_counters_; mka.stall = m_mk_stall_;
                    if (q8_attn) mka.diag |= 32;
                    strata::kernels::mk_gdn_dense(mka, n, cs);
                    stamp(l, 2, grp); stamp(l, 3, grp); stamp(l, 4, grp); stamp(l, 5, grp); stamp(l, 6, grp);
                    il_ready = false;
                } else
#if defined(STRATA_Q4_LITE) && defined(STRATA_Q4_SM120_FILL)
                if (const strata::kernels::GdnWidePlan gw = gdn_wide_plan_here(); gw.any()) {   // STRATA_DENSE_WIDE / STRATA_GDN_WIDE / STRATA_GDN_FUSE (gdn_wide.cu)
                    const bool gates_in = gw.product != 0 && gw.gates;   // alpha / beta by blocks of the product's launch
                    auto gates_on = [&](cudaStream_t s) {
                        if (gw.gates) strata::kernels::gdn_wide_gates(gwl, s);
                        else gdn_ab_multi(xm, gwl.wa, gwl.wb, gwl.dt, gwl.ssm_a, gate, beta, (int) N, (int) HV, n, s);
                    };
                    if (!gates_in && sidem) {
                        if (!branch(mfork_, cs, side_, "fork")) return false;
                        gates_on(side_);
                        note_prio_tail(side_, 1);
                        if (cudaEventRecord(mjoin_, side_) != cudaSuccess) { err = "verify: the GDN gates' branch could not join"; return false; }
                    }
                    if (!q8_attn) quant_in(xm, (int) N);
                    const bool z_side = gw.product != 1 && side_proj;
                    if (z_side && !branch(pfork_, cs, side2_, "fork")) return false;
                    if (gw.product != 0) strata::kernels::gdn_wide_products(gwl, gw.product == 1, gates_in, cs);
                    else native_mmvq(wqkv->native_type, wqkv->native_data, xq_, qkv, (int) N, (int) C, n, cs);
                    if (gw.product != 1) native_mmvq(wg->native_type, wg->native_data, xq_, z_, (int) N, (int) ZV, n, z_side ? side2_ : cs);
                    if (z_side && cudaEventRecord(pjoin_, side2_) != cudaSuccess) { err = "verify: the gate projection's branch could not join"; return false; }
                    stamp(l, 2, grp);
                    if (gw.state == 0) gdn_conv_l2_multi(conv, qkv, (const float*) wc->data, hb, (int) C, (int) (2 * HK), EPS, n, cs, 0, self_commit);
                    stamp(l, 3, grp);
                    if (!gates_in && !sidem) gates_on(cs);
                    if (!gates_in && sidem && cudaStreamWaitEvent(cs, mjoin_, 0) != cudaSuccess) { err = "verify: the GDN gates' branch could not join"; return false; }
                    stamp(l, 4, grp); stamp(l, 5, grp);
                    ss.flush_gdn_deferred_layer(gi, cs);
                    if (gw.state != 0) strata::kernels::gdn_wide_state(gwl, gw.state, z_side ? pjoin_ : nullptr, cs);
                    else {
                        if (z_side && cudaStreamWaitEvent(cs, pjoin_, 0) != cudaSuccess) { err = "verify: the gate projection's branch could not join"; return false; }
                        gdn_step_norm_multi(state, hb, (int) C, gate, beta, z_, (const float*) wnm->data, EPS, y_, (int) HK, (int) HV, n, self_commit ? one_ : nullptr, cs, 0,
                                            gwl.xq_out);
                    }
                    stamp(l, 6, grp);
                    if (gwl.xq_out == nullptr) quant_in(y_, (int) ZV);
                    else il_ready = false;
                    native_mmvq(wout->native_type, wout->native_data, xq_, bo_, (int) ZV, (int) N, n, cs);
                } else
#endif
                {
#ifdef STRATA_WITH_LOOP
                if (gdn_sidem) {   // the gates (a few blocks, latency-bound) beside the projections, joined below
#else
                if (sidem) {   // the gates (a few blocks, latency-bound) beside the projections, joined below
#endif
                    if (!branch(mfork_, cs, side_, "fork")) return false;
                    gdn_ab_multi(xm, (const uint16_t*) wa->data, (const uint16_t*) wb->data, (const float*) wdt->data,
                                 (const float*) wsa->data, gate + (size_t) tb * HV, beta + (size_t) tb * HV, (int) N,
                                 (int) HV, n, side_);
                    note_prio_tail(side_, 1);
                    if (cudaEventRecord(mjoin_, side_) != cudaSuccess) { err = "verify: the GDN gates' branch could not join"; return false; }
                }
                if (!q8_attn) quant_in(xm, (int) N);
                bool gdn_qkvz_fused = false;
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_USE_SYCL) && !defined(SYCL_LANGUAGE_VERSION)
                if (strata::kernels::native_q8_0_soa_sm120_enabled() &&
                    wqkv->native_type == 8 && wg->native_type == 8) {
                    gdn_qkvz_fused = strata::kernels::native_q8_0_soa_sm120_multi(
                        xq_, (int) N, n,
                        wqkv->native_data, qkv + (size_t) tb * C, (int) C,
                        wg->native_data, z_ + (size_t) tb * ZV, (int) ZV,
                        nullptr, nullptr, 0, cs);
                }
#endif
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_USE_SYCL) && !defined(SYCL_LANGUAGE_VERSION) && (STRATA_VERIFY_MAX_T > 16)
                if (!gdn_qkvz_fused && n > 16 && n <= 32 && wqkv->native_type == 8 && wg->native_type == 8) {
                    gdn_qkvz_fused = strata::kernels::native_t32_dense_exact_q8_multi(
                        xq_, (int) N, n,
                        wqkv->native_data, qkv + (size_t) tb * C, (int) C,
                        wg->native_data, z_ + (size_t) tb * ZV, (int) ZV,
                        nullptr, nullptr, 0, cs);
                }
#endif
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_USE_SYCL) && !defined(SYCL_LANGUAGE_VERSION)
                if (!gdn_qkvz_fused && n >= 5 && wqkv->native_type == 8 && wg->native_type == 8) {
                    gdn_qkvz_fused = strata::kernels::native_q8_0_tc_exact_v2_multi(
                        xq_, (int) N, n,
                        wqkv->native_data, qkv + (size_t) tb * C, (int) C,
                        wg->native_data, z_ + (size_t) tb * ZV, (int) ZV,
                        nullptr, nullptr, 0, cs);
                }
#endif
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_USE_SYCL)
#ifdef STRATA_HAVE_DENSE_I8_TC_MULTI
                if (!gdn_qkvz_fused && n > 8 && wqkv->native_type == 8 && wg->native_type == 8) {
                    gdn_qkvz_fused = strata::kernels::dense_i8_tc_q8_multi_mmvq(
                        8, xq_, (int) N, n,
                        wqkv->native_data, qkv + (size_t) tb * C, (int) C,
                        wg->native_data, z_ + (size_t) tb * ZV, (int) ZV,
                        nullptr, nullptr, 0, cs);
                }
#endif
                const bool dense_fuse_on = strata::kernels::dense_i8_tc_q8_small_fuse_enabled();
                static const int dense_fuse_min_t = [] {
                    const char* e = std::getenv("STRATA_DENSE_I8_TC_MIN_T");
                    return (e != nullptr && e[0] != '\0') ? std::max(1, std::atoi(e)) : 9;
                }();
#ifdef STRATA_WITH_LOOP
                const bool gdn_can_fuse_qkvz = !gdn_qkvz_fused && dense_fuse_on && !has_gdn_l && !batch_rec_ && !tree_rec_ &&
                                               n >= dense_fuse_min_t && n <= 8 && (N % 512 == 0) &&
                                               wqkv->native_type == 8 && wg->native_type == 8 &&
                                               dense_i8_tc_decode_enabled();
#else
                const bool gdn_can_fuse_qkvz = !gdn_qkvz_fused && dense_fuse_on && !batch_rec_ && !tree_rec_ &&
                                               n >= dense_fuse_min_t && n <= 8 && (N % 512 == 0) &&
                                               wqkv->native_type == 8 && wg->native_type == 8 &&
                                               dense_i8_tc_decode_enabled();
#endif
#else
                const bool gdn_can_fuse_qkvz = false;
#endif
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_USE_SYCL) && !defined(SYCL_LANGUAGE_VERSION) && (STRATA_VERIFY_MAX_T > 16)
                if (!gdn_qkvz_fused && n > 16 && n <= 32 && wqkv->native_type == 8 && wg->native_type == 8) {
                    gdn_qkvz_fused = strata::kernels::native_q8_0_tc_exact_w32_multi(
                        xq_, (int) N, n,
                        wqkv->native_data, qkv + (size_t) tb * C, (int) C,
                        wg->native_data, z_ + (size_t) tb * ZV, (int) ZV,
                        nullptr, nullptr, 0, cs);
                }
#endif
#ifdef STRATA_WITH_LOOP
                if (!gdn_qkvz_fused && !gdn_can_fuse_qkvz && gdn_side_proj) {   // the gate projection (compute-bound for i-quants) beside qkv and the conv
#else
                if (!gdn_qkvz_fused && !gdn_can_fuse_qkvz && side_proj) {   // the gate projection (compute-bound for i-quants) beside qkv and the conv
#endif
                    // the branch reads F4's interleaved copy too (written on cs before the fork; bitwise native_mmvq's
                    // output), and qkv is recorded before the branch's launch, so its grid is dispatched first and the
                    // conv / recurrence that wait for it start sooner (z is read only after the recurrence)
                    const bool g_il = g_mmvq_il() && strata::kernels::native_mmvq_il_supported(wg->native_type, n, (int) ZV);
                    if (g_il && !il_ready && n >= 2) {
                        strata::kernels::native_q8_1_interleave(xq_, xil_, (int) N, n, cs);
                        il_ready = true;
                    }
                    if (!branch(pfork_, cs, side2_, "fork")) return false;
                    mm(wqkv, qkv + (size_t) tb * C, (int) N, (int) C);
                    if (g_il) strata::kernels::native_mmvq_il(wg->native_type, wg->native_data, xq_, xil_, z_ + (size_t) tb * ZV,
                                                              (int) N, (int) ZV, n, side2_);
                    else native_mmvq(wg->native_type, wg->native_data, xq_, z_ + (size_t) tb * ZV, (int) N, (int) ZV, n, side2_);
                    if (cudaEventRecord(pjoin_, side2_) != cudaSuccess) { err = "verify: the gate projection's branch could not join"; return false; }
                }
#ifdef STRATA_WITH_LOOP
                if (gdn_br) {   // STRATA_DF_BRANCH: a/b and z beside q/k/v and the conv; all of them read only this layer's input
#else
                if (br) {   // STRATA_DF_BRANCH: a/b and z beside q/k/v and the conv; all of them read only this layer's input
#endif
                    fork(0);
                    gdn_ab_multi(xm, (const uint16_t*) wa->data, (const uint16_t*) wb->data, (const float*) wdt->data,
                                 (const float*) wsa->data, gate + (size_t) tb * HV, beta + (size_t) tb * HV, (int) N,
                                 (int) HV, n, df_side_[0]);
                    if (!gdn_qkvz_fused && !gdn_can_fuse_qkvz) {
                        fork(1);
                        native_mmvq(wg->native_type, wg->native_data, xq_, z_ + (size_t) tb * ZV, (int) N, (int) ZV, n,
                                    df_side_[1]);
                    }
                }
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_USE_SYCL)
                if (gdn_can_fuse_qkvz) {
                    const strata::kernels::DenseI8TcQ8Out outs[2] = {
                        {wqkv->native_data, qkv + (size_t) tb * C, (int) C},
                        {wg->native_data, z_ + (size_t) tb * ZV, (int) ZV},
                    };
                    gdn_qkvz_fused = strata::kernels::dense_i8_tc_q8_multi_mmvq(xq_, (int) N, n, outs, 2, cs);
                    if (!gdn_qkvz_fused) {
                        mm(wqkv, qkv + (size_t) tb * C, (int) N, (int) C);
                        mm(wg, z_ + (size_t) tb * ZV, (int) N, (int) ZV);
                        gdn_qkvz_fused = true;
                    }
                }
#endif
#ifdef STRATA_WITH_LOOP
                const bool fuse_ab = fuse_convab_on() && !gdn_br && !batch_rec_ && !tree_rec_ && !prof_on_ && !gdn_sidem && !has_ab_l;
                strata::dispatch::notef("gdn layer: side_gates=%ld side_proj=%ld df_branch=%ld", (long) gdn_sidem, (long) gdn_side_proj, (long) gdn_br);
#else
                const bool fuse_ab = fuse_convab_on() && !br && !batch_rec_ && !tree_rec_ && !prof_on_ && !sidem;   // the side mixer computes the gates on its branch
                strata::dispatch::notef("gdn layer: side_gates=%ld side_proj=%ld df_branch=%ld", (long) sidem, (long) side_proj, (long) br);
#endif
                strata::dispatch::notef("gdn layer: conv+ab fused=%ld batch_rows=%ld", (long) fuse_ab, (long) batch_rec_);
                bool gdn_z_fused = false;
#ifdef STRATA_WITH_LOOP
                if (!gdn_side_proj && !gdn_qkvz_fused) {   // with side_proj: above, first
#if defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906)
                    if (!gdn_br) {
                        const DenseI8SegR97 segs[2] = {
                            {wqkv->native_type, wqkv->native_data, qkv + (size_t) tb * C, (int) C},
                            {wg->native_type, wg->native_data, z_ + (size_t) tb * ZV, (int) ZV},
                        };
                        gdn_z_fused = dense_i8_tc_mmvq_multi_r97(segs, 2, xq_, (int) N, n, cs);
                    }
#endif
                    if (!gdn_z_fused) mm(wqkv, qkv + (size_t) tb * C, (int) N, (int) C);
                }
                if (has_gdn_l) loop_lora_add(xm, (int) N, qkv + (size_t) tb * C, (int) C, pass, l, LoopTarget::kGdnQkv, n, cs);
#else
                if (!side_proj && !gdn_qkvz_fused) {   // with side_proj: above, first
#if defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906)
                    if (!br) {
                        const DenseI8SegR97 segs[2] = {
                            {wqkv->native_type, wqkv->native_data, qkv + (size_t) tb * C, (int) C},
                            {wg->native_type, wg->native_data, z_ + (size_t) tb * ZV, (int) ZV},
                        };
                        gdn_z_fused = dense_i8_tc_mmvq_multi_r97(segs, 2, xq_, (int) N, n, cs);
                    }
#endif
                    if (!gdn_z_fused) mm(wqkv, qkv + (size_t) tb * C, (int) N, (int) C);
                }
#endif
                stamp(l, 2, grp);
                bool gdn_q_done = false;
                const bool gdn_qfuse = g_qfuse() || ((strata::core::r9700_q4_gdn_fuse_q8() || strata::core::kqp_amd_dec()) && !self_commit && !batch_rec_);
                bool gdn_coop_done = false;
#if defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906)
                if (!batch_rec_ && !tree_rec_ && !self_commit && tb == 0 &&
#ifdef STRATA_WITH_LOOP
                    !gdn_br && !gdn_sidem && !gdn_side_proj && !has_ab_l && !has_gdn_l &&
#else
                    !br && !sidem && !side_proj &&
#endif
                    n >= 2 && n <= 32 && strata::core::r9700_q4_active()) {
                    if (!gdn_z_fused) {
                        mm(wg, z_ + (size_t) tb * ZV, (int) N, (int) ZV);
                        gdn_z_fused = true;
                    }
                    ss.flush_gdn_deferred_layer(gi, cs);
                    gdn_coop_done = gdn_mixer_coop_r97(
                        state, conv, qkv, (const float*) wc->data, hb, xm,
                        (const uint16_t*) wa->data, (const uint16_t*) wb->data,
                        (const float*) wdt->data, (const float*) wsa->data,
                        gate, beta, z_, (const float*) wnm->data, EPS, y_,
                        (int) C, (int) HK, (int) HV, n, gdn_qfuse ? (void*) xq_ : nullptr, cs);
                    if (gdn_coop_done) {
                        stamp(l, 3, grp);
                        stamp(l, 4, grp);
                        stamp(l, 5, grp);
                    }
                }
#endif
                if (!gdn_coop_done) {
#if !defined(STRATA_GPU_METAL)
                if (batch_rec_ && g_batch_gdn_groups &&
#if defined(STRATA_USE_HIP)
                    (strata::core::r9700_q4_active() || strata::core::kqp_amd_batch()) &&
#endif
                    te - tb <= (nv8211_batch_wide() ? (int) strata::kernels::kVerifyMaxT : 8)) {
                    strata::kernels::GdnConvGroups cg;
                    for (int t = tb; t < te;) {
                        const int first = t;
                        while (t < te && brow_[t] == brow_[first]) ++t;
                        SessionState& sx = slot_ss(first);
                        cg.conv[cg.n] = sx.gdn_state + (size_t) (gi - sx.gdn_ord0) * gdn_floats +
                                        (uint64_t) g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size;
                        cg.first[cg.n] = first;
                        cg.ntok[cg.n++] = t - first;
                        if (cg.n == strata::kernels::kGdnGroupsMax) {
                            gdn_conv_l2_groups(cg, qkv, (const float*) wc->data, hb, (int) C, (int) (2 * HK), EPS, keep_rows, cs);
                            cg = strata::kernels::GdnConvGroups{};
                        }
                    }
                    if (cg.n > 0)
                        gdn_conv_l2_groups(cg, qkv, (const float*) wc->data, hb, (int) C, (int) (2 * HK), EPS, keep_rows, cs);
                } else
#endif
                if (batch_rec_) {   // contiguous rows may be proposals for the same slot
                    for (int t = tb; t < te;) {
                        const int first = t;
                        while (t < te && brow_[t] == brow_[first]) ++t;
                        SessionState& sx = slot_ss(first);
                        const float* cx = sx.gdn_state + (size_t) (gi - sx.gdn_ord0) * gdn_floats +
                                          (uint64_t) g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size;
                        gdn_conv_l2_multi(cx, qkv + (size_t) first * C, (const float*) wc->data,
                                          hb + (size_t) first * C, (int) C, (int) (2 * HK), EPS, t - first, cs, 0,
                                          keep_rows);
                    }
                } else
                // a one-token window keeps its token: it advances the conv history and the state itself (commit)
#if !defined(STRATA_GPU_METAL)
                if (tree_rec_) {
                    gdn_conv_l2_tree(conv, qkv + (size_t) tb * C, (const float*) wc->data,
                                     hb + (size_t) tb * C, (int) C, (int) (2 * HK), EPS, n, d_tree_parent_, cs);
                } else
#endif
                if (fuse_ab)   // 143-amdk: the conv and the a/b projections in one launch
                    gdn_conv_ab_multi(conv, qkv, (const float*) wc->data, hb, (int) C, (int) (2 * HK), EPS, n, tb, self_commit,
                                      xm, (const uint16_t*) wa->data, (const uint16_t*) wb->data, (const float*) wdt->data,
                                      (const float*) wsa->data, gate + (size_t) tb * HV, beta + (size_t) tb * HV, (int) N,
                                      (int) HV, cs);
                else
                gdn_conv_l2_multi(conv, qkv, (const float*) wc->data, hb, (int) C, (int) (2 * HK), EPS, n, cs, tb,
                                  self_commit);
                stamp(l, 3, grp);
#if defined(STRATA_Q4_LITE) && defined(STRATA_Q4_SM120_FILL)
                // STRATA_CHATS_GDN: the chats' state steps in small blocks, the output norm a kernel of its own (which then waits for z alone)
                const bool chats_gdn = batch_rec_ && !keep_rows && tb == 0 && n <= 32 && (C & 3) == 0 && g_qfuse() && g_batch_gdn_groups && nv8211_batch_wide() &&
                                       strata::core::chats::state_step() && strata::kernels::gdn_step_groups_split8_ok();
#endif
#ifdef STRATA_WITH_LOOP
                if (gdn_br) {   // gate, beta and z, before the recurrence reads them
#else
                if (br) {   // gate, beta and z, before the recurrence reads them
#endif
                    join(0);
                    if (!gdn_qkvz_fused) join(1);
                } else {
#ifdef STRATA_WITH_LOOP
                if (has_ab_l) {
                    bf16_gemv_fp32_mmvf_multi(xm, N, (const uint16_t*) wa->data, ab_alpha_ + (size_t) tb * HV, HV, N, HV, n, cs);
                    bf16_gemv_fp32_mmvf_multi(xm, N, (const uint16_t*) wb->data, ab_beta_ + (size_t) tb * HV, HV, N, HV, n, cs);
                    loop_lora_add(xm, (int) N, ab_alpha_ + (size_t) tb * HV, (int) HV, pass, l, LoopTarget::kGdnA, n, cs);
                    loop_lora_add(xm, (int) N, ab_beta_ + (size_t) tb * HV, (int) HV, pass, l, LoopTarget::kGdnB, n, cs);
                    loop_gdn_ab_epilogue(ab_alpha_ + (size_t) tb * HV, ab_beta_ + (size_t) tb * HV,
                                         (const float*) wdt->data, (const float*) wsa->data,
                                         gate + (size_t) tb * HV, beta + (size_t) tb * HV, (int) HV, n, cs);
                } else if (!fuse_ab && !gdn_sidem)   // the gates: the HIP fused conv kernel (143-amdk) or the side mixer's branch, else here
#else
                if (!fuse_ab && !sidem)   // the gates: the HIP fused conv kernel (143-amdk) or the side mixer's branch, else here
#endif
                gdn_ab_multi(xm, (const uint16_t*) wa->data, (const uint16_t*) wb->data, (const float*) wdt->data,
                             (const float*) wsa->data, gate + (size_t) tb * HV, beta + (size_t) tb * HV, (int) N, (int) HV,
                             n, cs);
                stamp(l, 4, grp);
#ifdef STRATA_WITH_LOOP
                if (!gdn_side_proj && !gdn_qkvz_fused && !gdn_z_fused) mm(wg, z_ + (size_t) tb * ZV, (int) N, (int) ZV);
                if (has_gdn_l) loop_lora_add(xm, (int) N, z_ + (size_t) tb * ZV, (int) ZV, pass, l, LoopTarget::kGdnZ, n, cs);
#else
                if (!side_proj && !gdn_qkvz_fused && !gdn_z_fused) mm(wg, z_ + (size_t) tb * ZV, (int) N, (int) ZV);
#endif
                stamp(l, 5, grp);
#if defined(STRATA_Q4_LITE) && defined(STRATA_Q4_SM120_FILL)
                static const bool late_z_env = [] { const char* e = std::getenv("STRATA_LATE_Z"); return e != nullptr && std::atoi(e) != 0; }();
                const bool late_z = late_z_env && !tree_rec_ && tb == 0 && (batch_rec_ ? chats_gdn : n <= 8);   // one gdn_step_norm_multi follows, on cs
#else
                constexpr bool late_z = false;
#endif
#ifdef STRATA_WITH_LOOP
#if defined(STRATA_Q4_LITE) && defined(STRATA_Q4_SM120_FILL)
                if (late_z && !gdn_qkvz_fused && gdn_side_proj) { strata::core::sm120_fill::hit(strata::core::sm120_fill::kLateZ); gdn_norm_waits_for(pjoin_); }
                else
#endif
                if (!gdn_qkvz_fused && gdn_side_proj && cudaStreamWaitEvent(cs, pjoin_, 0) != cudaSuccess) {
#else
#if defined(STRATA_Q4_LITE) && defined(STRATA_Q4_SM120_FILL)
                if (late_z && !gdn_qkvz_fused && side_proj) { strata::core::sm120_fill::hit(strata::core::sm120_fill::kLateZ); gdn_norm_waits_for(pjoin_); }
                else
#endif
                if (!gdn_qkvz_fused && side_proj && cudaStreamWaitEvent(cs, pjoin_, 0) != cudaSuccess) {
#endif
                    err = "verify: the gate projection's branch could not join";
                    return false;
                }
#ifdef STRATA_WITH_LOOP
                if (gdn_sidem && cudaStreamWaitEvent(cs, mjoin_, 0) != cudaSuccess) {
#else
                if (sidem && cudaStreamWaitEvent(cs, mjoin_, 0) != cudaSuccess) {
#endif
                    err = "verify: the GDN gates' branch could not join";
                    return false;
                }
                }
                // the recurrence from the untouched state over tokens [0, te); parallel across up to kVerifyMaxT slot runs!
                int n_gdn_grp = 0;
                if (batch_rec_ && g_batch_gdn_groups) {
                    for (int t = tb; t < te;) {
                        const int first = t;
                        while (t < te && brow_[t] == brow_[first]) ++t;
                        ++n_gdn_grp;
                    }
                }
                if (batch_rec_ && g_batch_gdn_groups && n_gdn_grp > 0 &&
                    (nv8211_batch_wide() ? n_gdn_grp <= (int) strata::kernels::kGdnGroupsMax : te - tb <= 8)) {   // 0.1.75.1: te - tb <= 8
                    strata::kernels::GdnGroups gg;
                    for (int t = tb; t < te;) {
                        const int first = t;
                        while (t < te && brow_[t] == brow_[first]) ++t;
                        SessionState& sx = slot_ss(first);
                        gg.state[gg.n] = sx.gdn_state + (size_t) (gi - sx.gdn_ord0) * gdn_floats;
                        gg.first[gg.n] = first;
                        gg.ntok[gg.n] = t - first;
                        gg.keep[gg.n] = keep_rows ? one_ : nullptr;   // STRATA_BATCH_SELF_COMMIT: the window keeps its one-row groups itself
                        ++gg.n;
                    }
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_HIP)
#if defined(STRATA_HIP_GFX906)                    // no deferred-GDN kernels in the wave64 build: take the plain path
                    bool deferred = false;
#else
                    bool deferred = batch_gdn_deferred_on() && keep_rows;
#endif
                    for (int t = tb; deferred && t < te;) {
                        const int first = t;
                        while (t < te && brow_[t] == brow_[first]) ++t;
                        SessionState& sx = slot_ss(first);
                        deferred = t - first == 1 && sx.gdn_defer != nullptr;
                    }
                    if (deferred) {
                        strata::kernels::GdnDeferredGroups dg;
                        for (int t = tb; t < te; ++t) {
                            SessionState& sx = slot_ss(t);
                            const size_t index = (size_t)(gi - sx.gdn_ord0);
                            dg.state[dg.n] = gg.state[dg.n];
                            dg.deferred[dg.n] = static_cast<strata::kernels::GdnDeferredHead*>(sx.gdn_defer) + index * HV;
                            dg.first[dg.n] = t;
                            dg.ntok[dg.n++] = 1;
                        }
#if !defined(STRATA_HIP_GFX906)
                        strata::kernels::gdn_step_norm_groups_deferred(dg, hb, (int) C, gate, beta, z_,
                            (const float*) wnm->data, EPS, y_, (int) HK, (int) HV, cs);
#endif
                    } else {
                        for (int t = tb; t < te;) {
                            const int first = t;
                            while (t < te && brow_[t] == brow_[first]) ++t;
                            slot_ss(first).flush_gdn_deferred_layer(gi, cs);
                        }
#if defined(STRATA_Q4_LITE) && defined(STRATA_Q4_SM120_FILL)
                        if (chats_gdn) {
                            strata::core::sm120_fill::hit(strata::core::sm120_fill::kChats);
                            strata::kernels::gdn_step_groups_split8(gg, hb, (int) C, gate, beta, y_, (int) HK, (int) HV, cs);
                            strata::kernels::gdn_out_norm_rows(z_, (const float*) wnm->data, EPS, y_, (int) HV, te, (void*) xq_, cs);
                            gdn_q_done = true;
                        } else
#endif
                        if (g_qfuse() && !keep_rows && tb == 0) {
                            strata::kernels::gdn_step_norm_groups_q8(gg, hb, (int) C, gate, beta, z_, (const float*) wnm->data, EPS,
                                                                     y_, (int) HK, (int) HV, false, cs, false, (void*) xq_);
                            gdn_q_done = true;
                        } else
                            strata::kernels::gdn_step_norm_groups(gg, hb, (int) C, gate, beta, z_, (const float*) wnm->data, EPS,
                                                                  y_, (int) HK, (int) HV, keep_rows, cs);
                    }
#else
#if !defined(STRATA_GPU_METAL)
                    if ((g_qfuse() || strata::core::r9700_q4_gdn_fuse_q8() || strata::core::kqp_amd_batch()) && tb == 0 &&
                        (!keep_rows || strata::core::r9700_q4_active() || strata::core::kqp_parallel_active() || strata::core::kqp_amd_batch())) {
                        strata::kernels::gdn_step_norm_groups_q8(gg, hb, (int) C, gate, beta, z_, (const float*) wnm->data, EPS,
                                                                 y_, (int) HK, (int) HV, keep_rows, cs, false, (void*) xq_);
                        gdn_q_done = true;
                    } else
#endif
                    strata::kernels::gdn_step_norm_groups(gg, hb, (int) C, gate, beta, z_, (const float*) wnm->data, EPS,
                                                          y_, (int) HK, (int) HV, keep_rows, cs);
#endif
                } else
                if (batch_rec_) {   // each slot's recurrence over its own proposed-token group
                    for (int t = tb; t < te;) {
                        const int first = t;
                        while (t < te && brow_[t] == brow_[first]) ++t;
                        SessionState& sx = slot_ss(first);
                        sx.flush_gdn_deferred_layer(gi, cs);
                        float* stx = sx.gdn_state + (size_t) (gi - sx.gdn_ord0) * gdn_floats;
                        gdn_step_norm_multi(stx, hb + (size_t) first * C, (int) C, gate + (size_t) first * HV,
                                            beta + (size_t) first * HV, z_ + (size_t) first * ZV,
                                            (const float*) wnm->data, EPS, y_ + (size_t) first * ZV,
                                            (int) HK, (int) HV, t - first, keep_rows ? one_ : nullptr, cs, 0);
                    }
                } else
#if !defined(STRATA_GPU_METAL)
                if (tree_rec_ && !tree_seq_gdn_) {
                    ss.flush_gdn_deferred_layer(gi, cs);
                    gdn_tree_wy_norm(state, hb, (int) C, gate, beta, z_, (const float*) wnm->data, EPS, y_,
                                     (int) HK, (int) HV, te, d_tree_parent_, d_tree_anc_, cs,
                                     gdn_qfuse ? (void*) xq_ : nullptr,
                                     d_tree_parent_ + kTreeCap);
                } else
#endif
                {
                    ss.flush_gdn_deferred_layer(gi, cs);
                    gdn_step_norm_multi(state, hb, (int) C, gate, beta, z_, (const float*) wnm->data, EPS, y_, (int) HK,
                                        (int) HV, te, self_commit ? one_ : nullptr, cs, tb, gdn_qfuse ? (void*) xq_ : nullptr);
                }
                } // !gdn_coop_done
                stamp(l, 6, grp);
                // STRATA_QFUSE / R9700_Q4_GDN_FUSE_Q8: done above by gdn_step_norm_multi / gdn_tree_wy_norm / gdn_step_norm_groups_q8;
                // fallback batch paths pass no q8_1 destination (#1139) and quantize here as without QFUSE.
                if (!(batch_rec_ ? gdn_q_done : gdn_qfuse)) quant_in(y_ + (size_t) tb * ZV, (int) ZV);
                else il_ready = false;
                mm(wout, bo_ + tb * N, (int) ZV, (int) N);
#ifdef STRATA_WITH_LOOP
                if (has_gdn_l) loop_lora_add(y_ + (size_t) tb * ZV, (int) ZV, bo_ + (size_t) tb * N, (int) N, pass, l, LoopTarget::kGdnOut, n, cs);
#endif
                }
            } else {
                // ======================= QSA =======================
#ifdef STRATA_WITH_LOOP
                const int64_t qi = stp.qsa_slot;
#else
                const int64_t qi = qsa_idx[(size_t) l];
#endif
                const QsaState& st = ss.qsa_states[qi];
#ifdef STRATA_WITH_LOOP
                const bool has_qsa_l = loop_on && (loop_adapter().has_lora(pass, l, LoopTarget::kQsaQ) ||
                                                   loop_adapter().has_lora(pass, l, LoopTarget::kQsaK) ||
                                                   loop_adapter().has_lora(pass, l, LoopTarget::kQsaV) ||
                                                   loop_adapter().has_lora(pass, l, LoopTarget::kQsaO));
#endif
                const WeightRef *wik = need(v, "indexer.k_proj.weight", err), *wq = need(v, "attn_q.weight", err),
                                *wk = need(v, "attn_k.weight", err), *wv = need(v, "attn_v.weight", err),
                                *wo = need(v, "attn_output.weight", err), *wiq = need(v, "indexer.q_proj.weight", err),
                                *wqn = need(v, "attn_q_norm.weight", err), *wkn = need(v, "attn_k_norm.weight", err),
                                *wiqn = need(v, "indexer.q_norm.weight", err), *wikn = need(v, "indexer.k_norm.weight", err);
                if (!wik || !wq || !wk || !wv || !wo || !wiq || !wqn || !wkn || !wiqn || !wikn) return false;
                if (!native_of(wq, v.name("attn_q.weight"), err) || !native_of(wk, v.name("attn_k.weight"), err) ||
                    !native_of(wv, v.name("attn_v.weight"), err) || !native_of(wo, v.name("attn_output.weight"), err))
                    return false;
                auto norm_rope_on = [&](float* data, const WeightRef* norm, int rows, int cols, const int32_t* pos,
                                        cudaStream_t sx) {
                    if (native_qsa_enabled()) native_qsa_rms_norm_weighted(data, (const float*) norm->data, data, cols, rows, EPS, sx);
                    else rms_norm_weighted(data, (const float*) norm->data, rows, cols, EPS, sx);
                    if (native_rope_enabled()) native_rope_apply(data, data, rows, cols, (int) s.n_rot, rope_scaling(), pos, sx);
                    else rope_neox_apply(data, data, rows, cols, (int) s.n_rot, st.cos_tab, st.sin_tab, pos, sx);
                };
                // #783 PR-f (stuchapin909): the per-head RMSNorm and the rope in one launch, bit-identical to the pair
                // (rope_parity check 6); STRATA_NO_NORM_ROPE=1 keeps the two; off on HIP until its parity check passes
                const bool r97_nr =
#if defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906)
                    ((strata::core::r9700_q4_active() && strata::core::r9700_q4_env_sub("STRATA_R9700_Q4_NORM_ROPE", true)) ||
                     strata::core::kqp_amd_dec()) &&
                    ((int) HD == 128 || (int) HD == 256) && (int) s.n_rot == 64;
#else
                    false;
#endif
                const bool fuse_nr = native_qsa_enabled() && native_rope_enabled() &&
                                     (r97_nr || native_norm_rope_usable((int) HD, (int) s.n_rot));
                auto norm_rope = [&](float* data, const WeightRef* norm, int rows, int cols, const int32_t* pos) {
                    if (fuse_nr && ((r97_nr && (cols == 128 || cols == 256) && (int) s.n_rot == 64) ||
                                    native_norm_rope_usable(cols, (int) s.n_rot))) {
                        native_qsa_rms_norm_rope(data, cols, (const float*) norm->data, data, rows, cols, (int) s.n_rot, EPS,
                                                 rope_scaling(), pos, cs);
                        return;
                    }
                    norm_rope_on(data, norm, rows, cols, pos, cs);
                };
                float* idx_raw = idx_raw_L_ + (size_t) qi * MT * ID;
                // the per-token GEMVs / norms / RoPEs / copies of this layer as one launch over the
                // window's rows each - row-wise identical arithmetic (STRATA_DEC_BATCH=0: token by token)
                // STRATA_DF_QB_Q4 (default on since 0.1.45; STRATA_DF_QB_Q4=0 gives the old token-by-token path): a Q4_0 KV cache
                // takes the batched window too - its one per-token extra, the query's rotation, is row-wise and the batched
                // path rotates (270650e).  The generated ids are identical (p620 gfx1201, A4000 sm_86, P100 sm_60, short and
                // long prompts), and the 6-token verify graph is 1950 nodes instead of 2610 (#2403: an RX 6900 XT faulted in
                // the first verify graph launch with --kv q4_0 + KV streaming + MTP; whether the graph size is the cause is
                // not confirmed)
                static const bool qb_q4 = [] {
                    const char* e = std::getenv("STRATA_DF_QB_Q4");
                    return e == nullptr || std::atoi(e) != 0;
                }();
                const bool qb = dec_batch && n > 1 && native_qsa_enabled() && native_rope_enabled() && (!st.kv_q4 || qb_q4);
                if (!q8_attn) quant_in(xm, (int) N);
                // STRATA_DF_BRANCH: the query side (q and its norm/RoPE/rotation on side 0, the indexer query on side 1)
                // beside the K/V side; the indexer query joins before the block scores, the query before attention
#ifdef STRATA_WITH_LOOP
                const bool qbr = br && qb && !has_qsa_l;
#else
                const bool qbr = br && qb;
#endif
#if defined(STRATA_Q4_LITE) && defined(STRATA_Q4_SM120_FILL)
                // STRATA_QSA_ATTN_FUSE (qsa_attn.cu): norm + rope + K/V append, the attention, and merge + gate + quantizer in three launches
                const bool qaf = !batch_rec_ && !tree_rec_ && G == 1 && tb == 0 && !qbr && fuse_nr && st.kv_int8 && !st.kv_q4 && !st.kv_hybrid && !st.kv_rot && st.kv_mode == 0 &&
#ifdef STRATA_WITH_LOOP
                                 !loop_on &&
#endif
                                 !st.host.present() && std::getenv("STRATA_QIL") == nullptr && !env_nonzero("STRATA_QSA_SPLIT_ATTN") && qsa_attn_ready(s, rope_scaling(), qsa_attn_pools(st), cap_, n);
#else
                constexpr bool qaf = false;
#endif
                bool qsa_qkv_fused = false;
                auto try_fuse_qsa_qkv = [&]() {
#if defined(STRATA_Q4_LITE) && defined(STRATA_Q4_SM120_FILL)
                    // STRATA_DENSE_WIDE (gdn_wide.cu), also for windows below the 5 rows from which the kernels below are asked
                    if (!qsa_qkv_fused && qaf && wq->native_type == 8 && wk->native_type == 8 && wv->native_type == 8)
                        qsa_qkv_fused = strata::kernels::native_q8w_multi(xq_, (int) N, n, wq->native_data, qfull_, (int) (NH * 2 * HD), wk->native_data, kcur_, (int) (NKV * HD),
                                                                          wv->native_data, vcur_, (int) (NKV * HD), cs);
#endif
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_USE_SYCL) && !defined(SYCL_LANGUAGE_VERSION)
                    if (!qsa_qkv_fused && strata::kernels::native_q8_0_soa_sm120_enabled() &&
                        wq->native_type == 8 && wk->native_type == 8 && wv->native_type == 8) {
                        qsa_qkv_fused = strata::kernels::native_q8_0_soa_sm120_multi(
                            xq_, (int) N, n,
                            wq->native_data, qfull_ + (size_t) tb * NH * 2 * HD, (int) (NH * 2 * HD),
                            wk->native_data, kcur_ + (size_t) tb * NKV * HD, (int) (NKV * HD),
                            wv->native_data, vcur_ + (size_t) tb * NKV * HD, (int) (NKV * HD),
                            cs);
                    }
#endif
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_USE_SYCL) && !defined(SYCL_LANGUAGE_VERSION) && (STRATA_VERIFY_MAX_T > 16)
                    if (!qsa_qkv_fused && n > 16 && n <= 32 &&
                        wq->native_type == 8 && wk->native_type == 8 && wv->native_type == 8) {
                        qsa_qkv_fused = strata::kernels::native_t32_dense_exact_q8_multi(
                            xq_, (int) N, n,
                            wq->native_data, qfull_ + (size_t) tb * NH * 2 * HD, (int) (NH * 2 * HD),
                            wk->native_data, kcur_ + (size_t) tb * NKV * HD, (int) (NKV * HD),
                            wv->native_data, vcur_ + (size_t) tb * NKV * HD, (int) (NKV * HD),
                            cs);
                    }
#endif
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_USE_SYCL) && !defined(SYCL_LANGUAGE_VERSION)
                    if (!qsa_qkv_fused && n >= 5 && wq->native_type == 8 && wk->native_type == 8 && wv->native_type == 8) {
                        qsa_qkv_fused = strata::kernels::native_q8_0_tc_exact_v2_multi(
                            xq_, (int) N, n,
                            wq->native_data, qfull_ + (size_t) tb * NH * 2 * HD, (int) (NH * 2 * HD),
                            wk->native_data, kcur_ + (size_t) tb * NKV * HD, (int) (NKV * HD),
                            wv->native_data, vcur_ + (size_t) tb * NKV * HD, (int) (NKV * HD),
                            cs);
                    }
#endif
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_USE_SYCL)
#ifdef STRATA_HAVE_DENSE_I8_TC_MULTI
                    if (!qsa_qkv_fused && n > 8 && wq->native_type == 8 && wk->native_type == 8 && wv->native_type == 8) {
                        qsa_qkv_fused = strata::kernels::dense_i8_tc_q8_multi_mmvq(
                            8, xq_, (int) N, n,
                            wq->native_data, qfull_ + (size_t) tb * NH * 2 * HD, (int) (NH * 2 * HD),
                            wk->native_data, kcur_ + (size_t) tb * NKV * HD, (int) (NKV * HD),
                            wv->native_data, vcur_ + (size_t) tb * NKV * HD, (int) (NKV * HD),
                            cs);
                    }
#endif
#endif
                };
                if (qbr) {
                    try_fuse_qsa_qkv();
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_USE_SYCL)
                    const bool qsa_fuse_on = strata::kernels::dense_i8_tc_q8_small_fuse_enabled();
                    static const int qsa_fuse_min_t = [] {
                        const char* e = std::getenv("STRATA_DENSE_I8_TC_MIN_T");
                        return (e != nullptr && e[0] != '\0') ? std::max(1, std::atoi(e)) : 9;
                    }();
                    const bool qsa_can_fuse_qkv = !qsa_qkv_fused && qsa_fuse_on && !batch_rec_ && !tree_rec_ && !side_proj &&
                                                  n >= qsa_fuse_min_t && n <= 8 && (N % 512 == 0) &&
                                                  wq->native_type == 8 && wk->native_type == 8 && wv->native_type == 8 &&
                                                  dense_i8_tc_decode_enabled();
#else
                    const bool qsa_can_fuse_qkv = false;
#endif
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_USE_SYCL) && !defined(SYCL_LANGUAGE_VERSION) && (STRATA_VERIFY_MAX_T > 16)
                    if (!qsa_qkv_fused && n > 16 && n <= 32 &&
                        wq->native_type == 8 && wk->native_type == 8 && wv->native_type == 8) {
                        qsa_qkv_fused = strata::kernels::native_q8_0_tc_exact_w32_multi(
                            xq_, (int) N, n,
                            wq->native_data, qfull_ + (size_t) tb * NH * 2 * HD, (int) (NH * 2 * HD),
                            wk->native_data, kcur_ + (size_t) tb * NKV * HD, (int) (NKV * HD),
                            wv->native_data, vcur_ + (size_t) tb * NKV * HD, (int) (NKV * HD),
                            cs);
                    }
#endif
                    if (qsa_can_fuse_qkv) {
                        fork(1);
                        bf16_gemv_fp32_mmvf_multi(mixed_ + tb * N, N, (const uint16_t*) wiq->data, qidx_ + tb * IQ * ID,
                                                  IQ * ID, N, IQ * ID, n, df_side_[1]);
                        norm_rope_on(qidx_ + tb * IQ * ID, wiqn, (int) (n * IQ), (int) ID, pos_i + tb * IQ, df_side_[1]);
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_USE_SYCL)
                        const strata::kernels::DenseI8TcQ8Out outs[3] = {
                            {wq->native_data, qfull_ + tb * NH * 2 * HD, (int) (NH * 2 * HD)},
                            {wk->native_data, kcur_ + tb * NKV * HD, (int) (NKV * HD)},
                            {wv->native_data, vcur_ + tb * NKV * HD, (int) (NKV * HD)},
                        };
                        qsa_qkv_fused = strata::kernels::dense_i8_tc_q8_multi_mmvq(xq_, (int) N, n, outs, 3, cs);
#endif
                        if (qsa_qkv_fused) {
                            fork(0);
                            copy_rows_strided(qcur_ + tb * NH * HD, qfull_ + tb * NH * 2 * HD, (int64_t) n * NH, HD, 2 * HD,
                                              df_side_[0]);
                            norm_rope_on(qcur_ + tb * NH * HD, wqn, (int) (n * NH), (int) HD, pos_ + tb * NH, df_side_[0]);
                            if (st.kv_rot) fwht256_inplace_cuda(qcur_ + tb * NH * HD, (int64_t) n * NH, df_side_[0]);
                        }
                    }
                    if (!qsa_can_fuse_qkv || !qsa_qkv_fused) {
                        fork(0);
                        if (!qsa_qkv_fused)
                            native_mmvq(wq->native_type, wq->native_data, xq_, qfull_ + tb * NH * 2 * HD, (int) N,
                                        (int) (NH * 2 * HD), n, df_side_[0]);
                        copy_rows_strided(qcur_ + tb * NH * HD, qfull_ + tb * NH * 2 * HD, (int64_t) n * NH, HD, 2 * HD,
                                          df_side_[0]);
                        norm_rope_on(qcur_ + tb * NH * HD, wqn, (int) (n * NH), (int) HD, pos_ + tb * NH, df_side_[0]);
                        if (st.kv_rot) fwht256_inplace_cuda(qcur_ + tb * NH * HD, (int64_t) n * NH, df_side_[0]);   // <Hq, Hk> = <q, k>
                        if (!qsa_can_fuse_qkv) {
                            fork(1);
                            bf16_gemv_fp32_mmvf_multi(mixed_ + tb * N, N, (const uint16_t*) wiq->data, qidx_ + tb * IQ * ID,
                                                      IQ * ID, N, IQ * ID, n, df_side_[1]);
                            norm_rope_on(qidx_ + tb * IQ * ID, wiqn, (int) (n * IQ), (int) ID, pos_i + tb * IQ, df_side_[1]);
                        }
                    }
                }
                // STRATA_SIDE_MIXER=1 / =2 (fork Eddoursul 34a35db + b063c13): the indexer's key projection,
                // the tail's snapshot, its keys appended, its query projection, norm and RoPE, the block scores and the
                // top-k read only the mixer's input and the indexer's own state - =1 runs them on a branch beside the
                // attention's projections; =2 also the queries' chain on a second branch.  Each step below is
                // the in-line code with its stream as a parameter; with the switch off they run on cs in the same order
                // as before (STRATA_DF_BRANCH, the same idea for fewer of these steps, is off whenever this is on).
                auto norm_rope_s = [&](float* data, const WeightRef* norm, int rows, int cols, const int32_t* pos, cudaStream_t ns) {
                    if (fuse_nr && ((r97_nr && (cols == 128 || cols == 256) && (int) s.n_rot == 64) ||
                                    native_norm_rope_usable(cols, (int) s.n_rot))) {
                        native_qsa_rms_norm_rope(data, cols, (const float*) norm->data, data, rows, cols, (int) s.n_rot, EPS,
                                                 rope_scaling(), pos, ns);
                        return;
                    }
                    norm_rope_on(data, norm, rows, cols, pos, ns);
                };
                auto idx_key = [&](cudaStream_t ns) {
                    if (qb) bf16_gemv_fp32_mmvf_multi(mixed_ + tb * N, N, (const uint16_t*) wik->data, idx_raw + tb * ID, ID, N, ID, n, ns);
                    else for (int t = tb; t < te; ++t)
                        bf16_gemv_fp32_mmvf(mixed_ + t * N, (const uint16_t*) wik->data, idx_raw + t * ID, (int) N, (int) ID, ns);
                };
                auto idx_snap = [&](cudaStream_t ns) {
                    if (batch_rec_) {   // snapshot each slot's indexer tail before its first proposed row
                        for (int t = tb; t < te && !keep_rows; ++t)
                            if (t == tb || brow_[t] != brow_[t - 1])
                                copy_from_mapped(tail_snap_b_ + ((size_t) brow_[t] * nQall + qi) * TS,
                                                 slot_ss(t).qsa_states[qi].idx_tail, TS, ns);
                    } else
                    if (grp == 0) copy_from_mapped(tail_snap_ + (size_t) qi * TS, st.idx_tail, TS, ns);
                };
                auto idx_append = [&](cudaStream_t ns) {
                    if (tree_rec_) return;
                    auto make_idx_bufs = [](const QsaState& sx) -> QsaIndexerBuffers {
                        const int32_t* pt = sx.idx_pooled_shared ? sx.page_table : nullptr;
                        const int64_t pp = (sx.idx_pooled_shared && sx.shared_kv && sx.shared_kv->arena)
                                               ? sx.shared_kv->arena->total_pages : 0;
                        return QsaIndexerBuffers{sx.idx_tail, sx.idx_dead, sx.idx_pooled, sx.idx_block_pos, pt, pp};
                    };
#if !defined(STRATA_GPU_METAL)
                    if (batch_rec_ && !g_no_batch_kv
#if defined(STRATA_USE_HIP)
                        && (strata::core::r9700_q4_active() || strata::core::kqp_amd_batch())
#endif
                        && (strata::program::batch_window_planner::qsa_append_groups_allowed(te - tb, QsaIndexerAppendGroups::kMax, strata::program::batch_window_planner::planner_enabled()) ||
                            strata::core::r9700_q4_active() || strata::core::kqp_parallel_active() || strata::core::kqp_amd_batch())) {
                        // Validate distinct slots & non-aliasing buffers across all runs in [tb, te), then launch in chunks of kMax (16).
                        int run_first[strata::kernels::kWindowMaxT];
                        int run_ntok[strata::kernels::kWindowMaxT];
                        int n_runs = 0;
                        bool ok = true;
                        for (int t = tb; t < te && ok;) {
                            const int first = t;
                            while (t < te && brow_[t] == brow_[first]) ++t;
                            if (n_runs >= strata::kernels::kWindowMaxT) { ok = false; break; }
                            const auto& sx = slot_ss(first).qsa_states[qi];
                            for (int j = 0; j < n_runs; ++j) {
                                if (brow_[run_first[j]] == brow_[first]) { ok = false; break; }
                                const auto& prev = slot_ss(run_first[j]).qsa_states[qi];
                                if (prev.idx_tail == sx.idx_tail || prev.idx_dead == sx.idx_dead ||
                                    (!sx.idx_pooled_shared && prev.idx_pooled == sx.idx_pooled) ||
                                    (sx.idx_pooled_shared && prev.page_table == sx.page_table) || prev.idx_block_pos == sx.idx_block_pos) {
                                    ok = false; break;
                                }
                            }
                            if (!ok) break;
                            run_first[n_runs] = first;
                            run_ntok[n_runs] = t - first;
                            ++n_runs;
                        }
                        if (ok && n_runs > 0) {
                            for (int r0 = 0; r0 < n_runs; r0 += QsaIndexerAppendGroups::kMax) {
                                QsaIndexerAppendGroups groups{};
                                const int r1 = std::min(n_runs, r0 + QsaIndexerAppendGroups::kMax);
                                for (int r = r0; r < r1; ++r) {
                                    const auto& sx = slot_ss(run_first[r]).qsa_states[qi];
                                    auto& gg = groups.group[groups.ng++];
                                    gg.buffers = make_idx_bufs(sx);
                                    gg.max_cells = sx.max_cells;
                                    gg.first = run_first[r] - tb;
                                    gg.ntok = run_ntok[r];
                                }
                                native_qsa_indexer_append_groups(idx_raw + tb * ID, step_ + tb * kStepCount + kStepPos,
                                    kStepCount, (const float*) wikn->data, EPS, groups, s, rope_scaling(), ns);
                            }
                            return;
                        }
                    }
#endif
                    if (dec_batch && !g_no_batch_kv && !batch_rec_) {
                        const QsaIndexerBuffers ib = make_idx_bufs(st);
                        native_qsa_indexer_append_steps(idx_raw + tb * ID, step_ + tb * kStepCount + kStepPos, kStepCount,
                                                        n, 0, (const float*) wikn->data, EPS, ib, s, st.max_cells,
                                                        rope_scaling(), ns);
                    } else {
                        for (int t = tb; t < te;) {
                            const int first = t;
                            t = run_end(first, te, slot_runs && !g_no_batch_kv);
                            const QsaState& sx = slot_ss(first).qsa_states[qi];
                            const QsaIndexerBuffers ib = make_idx_bufs(sx);
                            if (t - first > 1)   // a slot's rows: one launch (slot_runs)
                                native_qsa_indexer_append_steps(idx_raw + first * ID, step_ + first * kStepCount + kStepPos,
                                                                kStepCount, t - first, 0, (const float*) wikn->data, EPS,
                                                                ib, s, sx.max_cells, rope_scaling(), ns);
                            else
                                native_qsa_indexer_append(idx_raw + first * ID, step_ + first * kStepCount + kStepPos, 0,
                                                          (const float*) wikn->data, EPS, ib, s, sx.max_cells,
                                                          rope_scaling(), ns);
                        }
                    }
                };
                auto idx_query = [&](cudaStream_t ns) {
                    if (qb) {
                        bf16_gemv_fp32_mmvf_multi(mixed_ + tb * N, N, (const uint16_t*) wiq->data, qidx_ + tb * IQ * ID, IQ * ID,
                                                  N, IQ * ID, n, ns);
                        norm_rope_s(qidx_ + tb * IQ * ID, wiqn, (int) (n * IQ), (int) ID, pos_i + tb * IQ, ns);
                    } else
                        for (int t = tb; t < te; ++t) {
                            float* qx = qidx_ + t * IQ * ID;
                            bf16_gemv_fp32_mmvf(mixed_ + t * N, (const uint16_t*) wiq->data, qx, (int) N, (int) (IQ * ID), ns);
                            norm_rope_s(qx, wiqn, (int) IQ, (int) ID, pos_ + t * NH, ns);
                        }
                };
                // Precompute batch QSA slot groups & mode flags so selection, resolve, and attention can be batched
                // across distinct slots (even with kv_mode==1 streamed KV).
                bool any_streamed_slot = false;
                if (batch_rec_ && te > tb) {
                    for (int t = tb; t < te; ++t) {
                        if (slot_ss(t).qsa_states[qi].kv_mode == 1) { any_streamed_slot = true; break; }
                    }
                }
                static const bool stream_opt_explicit_off = [] {
                    const char* e = std::getenv("STRATA_BATCH_QSA_STREAM_OPT");
                    return e != nullptr && e[0] == '0' && e[1] == '\0';
                }();
                bool stream_opt_ok = batch_rec_ && te > tb &&
                    (strata::program::batch_window_planner::qsa_stream_opt_wanted(
                        batch_qsa_stream_opt_on(), te - tb, strata::kernels::kAttnRowsMax,
                        strata::program::batch_window_planner::planner_enabled()) ||
                     (any_streamed_slot && !stream_opt_explicit_off));
                strata::kernels::QsaScoreGroups sg{};
                strata::kernels::QsaScorePageTables spt{};
                bool sg_any_paged = false;
                strata::kernels::KvResolveGroups rg{};
                if (stream_opt_ok) {
                    const int64_t max_pages_per_q = (cap_ + s.page_size - 1) / s.page_size + 2;
                    for (int t = tb; t < te && stream_opt_ok;) {
                        const int first = t;
                        while (t < te && brow_[t] == brow_[first]) ++t;
                        const int ntok = t - first;
                        const QsaState& sx = slot_ss(first).qsa_states[qi];
                        if (sg.ng >= strata::kernels::kScoreMaxGroups || ntok > 8 || !sx.idx_pooled || !sx.idx_dead) {
                            stream_opt_ok = false;
                            break;
                        }
                        for (int prev = 0; prev < sg.ng; ++prev) {
                            if (sg.dead[prev] == sx.idx_dead ||
                                (!sx.idx_pooled_shared && sg.pooled[prev] == sx.idx_pooled) ||
                                (sx.idx_pooled_shared && spt.pt[prev] == sx.page_table)) { stream_opt_ok = false; break; }
                        }
                        if (!stream_opt_ok) break;
                        sg.pooled[sg.ng] = sx.idx_pooled;
                        sg.dead[sg.ng] = sx.idx_dead;
                        sg.first[sg.ng] = first - tb;
                        sg.ntok[sg.ng] = ntok;
                        spt.pt[sg.ng] = sx.idx_pooled_shared ? sx.page_table : nullptr;
                        if (sx.idx_pooled_shared) sg_any_paged = true;
                        ++sg.ng;
                        if (sx.kv_mode == 1) {
                            // Never split one slot across two concurrent resolve groups; if ntok*max_pages_per_q
                            // exceeds this slot's resident capacity (or n_slots < 1024), fall back to the default loop.
                            const int64_t min_slots = std::max<int64_t>((int64_t) ntok * max_pages_per_q, 1024);
                            if (rg.ng >= strata::kernels::kKvResolveMaxBatchGroups ||
                                sx.n_slots < min_slots || !sx.map.page_table || !sx.map.ctl) {
                                stream_opt_ok = false;
                                break;
                            }
                            for (int prev = 0; prev < rg.ng; ++prev) {
                                if (rg.map[prev].page_table == sx.map.page_table || rg.map[prev].ctl == sx.map.ctl) {
                                    stream_opt_ok = false;
                                    break;
                                }
                            }
                            if (!stream_opt_ok) break;
                            rg.map[rg.ng] = sx.map;
                            rg.slots[rg.ng] = qsa_attn_pools(sx);
                            rg.host[rg.ng] = sx.host;
                            rg.fmt[rg.ng] = qsa_kv_format(sx);
                            rg.first[rg.ng] = first - tb;
                            rg.ntok[rg.ng] = ntok;
                            ++rg.ng;
                        }
                    }
                }
                bool streamed = false;   // a streamed KV cache keeps the per-row resolve-then-attend order
                if (batch_rec_ && g_qsa_slots && !stream_opt_ok)
                    for (int t = tb; t < te; ++t) streamed = streamed || slot_ss(t).qsa_states[qi].kv_mode == 1;
                // STRATA_BATCH_ATTN_ROWS=1: the window's rows in ONE launch per step - scores with each row's
                // own indexer keys, the top-k over all rows (row-independent), attention with each row's own pools -
                // instead of 3-4 one-row launches per row; the same per-row arithmetic.  Not with KV streaming
                // (qsa_kv_resolve has work per slot then).
                static const bool split_attn_env = [] { const char* ev = std::getenv("STRATA_QSA_SPLIT_ATTN"); return ev != nullptr && std::atoi(ev) != 0; }();
                const bool prefer_slot_split = batch_rec_ && slot_runs && split_attn_env && !stream_opt_ok;
                bool rows_ok = batch_rec_ && !stream_opt_ok && !prefer_slot_split && g_batch_attn_rows &&
                               te - tb <= (nv8211_batch_wide() ? (strata::core::kqp_parallel_or_amd_batch() ? strata::kernels::kVerifyMaxT : strata::kernels::kAttnRowsMax)   // the full window is the KQP switches'; off: 16 rows as in 0.2.33
                                                         : std::min(8, strata::kernels::kAttnRowsMax));
                for (int t = tb; rows_ok && t < te; ++t) rows_ok = slot_ss(t).qsa_states[qi].kv_mode != 1;
                auto idx_select = [&](cudaStream_t ns) {
                    if (batch_rec_) {
                        const int n_rows = te - tb;
                        if (stream_opt_ok) {
                            const bool ok_sg = sg_any_paged
                                ? strata::kernels::qsa_block_scores_slot_groups_paged(selector_op_,
                                      sg, spt, qidx_ + tb * IQ * ID, step_ + tb * kStepCount, max_blocks_, s,
                                      scores_ + (size_t) tb * max_blocks_, ns)
                                : strata::kernels::qsa_block_scores_slot_groups(selector_op_,
                                      sg, qidx_ + tb * IQ * ID, step_ + tb * kStepCount, max_blocks_, s,
                                      scores_ + (size_t) tb * max_blocks_, ns);
                            if (!ok_sg) {
                                for (int g0 = 0; g0 < sg.ng; ++g0) {
                                    const int r0 = tb + sg.first[g0];
                                    if (spt.pt[g0] != nullptr)
                                        qsa_block_scores_paged(selector_op_, sg.pooled[g0], sg.dead[g0], spt.pt[g0], qidx_ + r0 * IQ * ID,
                                                               step_ + r0 * kStepCount, sg.ntok[g0], max_blocks_, s,
                                                               scores_ + (size_t) r0 * max_blocks_, ns);
                                    else
                                        qsa_block_scores(selector_op_, sg.pooled[g0], sg.dead[g0], qidx_ + r0 * IQ * ID,
                                                         step_ + r0 * kStepCount, sg.ntok[g0], max_blocks_, s,
                                                         scores_ + (size_t) r0 * max_blocks_, ns);
                                }
                            }
                            qsa_block_topk(selector_op_, scores_ + (size_t) tb * max_blocks_, step_ + tb * kStepCount, n_rows,
                                           max_blocks_, cap_, s, sel_ + (size_t) tb * cap_, ns);
                            return;
                        }
                        if (rows_ok) {
                            bool rows_paged = false;
                            for (int t = tb; t < te && !rows_paged; ++t)
                                rows_paged = slot_ss(t).qsa_states[qi].idx_pooled_shared;
                            if (rows_paged) {
                                strata::kernels::qsa_block_scores_window_paged(tb, te, [&](int t) {
                                    const QsaState& sx = slot_ss(t).qsa_states[qi];
                                    return strata::kernels::QsaScoreKeysPaged{
                                        sx.idx_pooled, sx.idx_dead, sx.idx_pooled_shared ? sx.page_table : nullptr};
                                }, qidx_, step_, max_blocks_, s, scores_, ns);
                            } else {
                                strata::kernels::qsa_block_scores_window(tb, te, [&](int t) {
                                    const QsaState& sx = slot_ss(t).qsa_states[qi];
                                    return strata::kernels::QsaScoreKeys{sx.idx_pooled, sx.idx_dead};
                                }, qidx_, step_, max_blocks_, s, scores_, ns);
                            }
                            qsa_block_topk(selector_op_, scores_ + (size_t) tb * max_blocks_, step_ + tb * kStepCount, n_rows,
                                           max_blocks_, cap_, s, sel_ + (size_t) tb * cap_, ns);
                            return;
                        }
                        if (g_qsa_slots && !streamed) {
                            const int chunk_m = strata::core::kqp_parallel_active() ? kQsaAttnMaxSlots : 8;
                            for (int t0 = tb; t0 < te; t0 += chunk_m) {
                                const int m = std::min(te - t0, chunk_m);
                                const float* pooled[kQsaAttnMaxSlots];
                                const float* dead[kQsaAttnMaxSlots];
                                const int32_t* pts[kQsaAttnMaxSlots];
                                bool any_paged = false;
                                for (int i = 0; i < m; ++i) {
                                    const QsaState& sx = slot_ss(t0 + i).qsa_states[qi];
                                    pooled[i] = sx.idx_pooled;
                                    dead[i] = sx.idx_dead;
                                    pts[i] = sx.idx_pooled_shared ? sx.page_table : nullptr;
                                    if (sx.idx_pooled_shared) any_paged = true;
                                }
                                const bool ok_slots = any_paged
                                    ? qsa_block_scores_slots_paged(pooled, dead, pts, qidx_ + t0 * IQ * ID,
                                                                   step_ + t0 * kStepCount, m, max_blocks_, s,
                                                                   scores_ + (size_t) t0 * max_blocks_, ns)
                                    : qsa_block_scores_slots(pooled, dead, qidx_ + t0 * IQ * ID, step_ + t0 * kStepCount,
                                                             m, max_blocks_, s, scores_ + (size_t) t0 * max_blocks_, ns);
                                if (!ok_slots)
                                    for (int t = t0; t < t0 + m; ++t) {
                                        if (pts[t - t0] != nullptr)
                                            qsa_block_scores_paged(selector_op_, pooled[t - t0], dead[t - t0], pts[t - t0],
                                                                   qidx_ + t * IQ * ID, step_ + t * kStepCount, 1,
                                                                   max_blocks_, s, scores_ + (size_t) t * max_blocks_, ns);
                                        else
                                            qsa_block_scores(selector_op_, pooled[t - t0], dead[t - t0], qidx_ + t * IQ * ID,
                                                             step_ + t * kStepCount, 1, max_blocks_, s,
                                                             scores_ + (size_t) t * max_blocks_, ns);
                                    }
                                if (!strata::core::kqp_parallel_active())
                                    qsa_block_topk(selector_op_, scores_ + (size_t) t0 * max_blocks_, step_ + t0 * kStepCount, m,
                                                   max_blocks_, cap_, s, sel_ + (size_t) t0 * cap_, ns);
                            }
                            if (strata::core::kqp_parallel_active())
                                qsa_block_topk(selector_op_, scores_ + (size_t) tb * max_blocks_, step_ + tb * kStepCount, n_rows,
                                               max_blocks_, cap_, s, sel_ + (size_t) tb * cap_, ns);
                            return;
                        }
                        for (int t = tb; t < te;) {
                            const int first = t;
                            t = run_end(first, te, slot_runs);
                            const int m = t - first;
                            const QsaState& sx = slot_ss(first).qsa_states[qi];
                            if (sx.idx_pooled_shared)
                                qsa_block_scores_paged(selector_op_, sx.idx_pooled, sx.idx_dead, sx.page_table, qidx_ + first * IQ * ID,
                                                       step_ + first * kStepCount, m, max_blocks_, s,
                                                       scores_ + (size_t) first * max_blocks_, ns);
                            else
                                qsa_block_scores(selector_op_, sx.idx_pooled, sx.idx_dead, qidx_ + first * IQ * ID,
                                                 step_ + first * kStepCount, m, max_blocks_, s,
                                                 scores_ + (size_t) first * max_blocks_, ns);
                            qsa_block_topk(selector_op_, scores_ + (size_t) first * max_blocks_, step_ + first * kStepCount, m,
                                           max_blocks_, cap_, s, sel_ + (size_t) first * cap_, ns);
                        }
                        return;
                    }
#if !defined(STRATA_GPU_METAL)
#if defined(STRATA_Q4_LITE) && defined(STRATA_RTX30_CUDA)
                    if (tree_rec_ && (strata::core::r9700_q4_tree_exact() || strata::core::rtx30_q4_tree_exact() || strata::core::kqp_draft_exact() || strata::spec::df2_tree16_cal_enabled())) {
#elif defined(STRATA_RTX30_CUDA)
                    if (tree_rec_ && (strata::core::r9700_q4_tree_exact() || strata::core::rtx30_q4_tree_exact() || strata::core::kqp_draft_exact())) {
#else  // not STRATA_RTX30_CUDA: the base text
                    if (tree_rec_ && (strata::core::r9700_q4_tree_exact() || strata::core::kqp_draft_exact())) {
#endif  // STRATA_RTX30_CUDA
                        // Exact per-node intra-window QSA block scoring & remapping along each node's ancestor path:
                        // fixes pos0 > 2048 divergence where newly completed 4-token blocks inside the tree window
                        // were previously unscored. Leaves st.idx_tail and st.idx_pooled untouched.
                        int32_t* const st_sel = step_tree_attn_ + tb * kStepCount;
                        qsa_tree_fill_sel_steps(step_ + tb * kStepCount, st_sel, d_tree_anc_, n, s, ns);
                        if (sel_long_) {
                            qsa_block_scores_long(st.idx_pooled, st.idx_dead, qidx_ + tb * IQ * ID, st_sel, n,
                                                  max_blocks_, s, scores_ + (size_t) tb * max_blocks_, ns, -1);
                        } else {
                            qsa_block_scores(selector_op_, st.idx_pooled, st.idx_dead, qidx_ + tb * IQ * ID, st_sel, n,
                                             max_blocks_, s, scores_ + (size_t) tb * max_blocks_, ns);
                        }
                        native_qsa_tree_intra_block_scores(st.idx_tail, idx_raw + tb * ID, (const float*) wikn->data,
                                                           EPS, qidx_ + tb * IQ * ID, step_ + tb * kStepCount, st_sel,
                                                           d_tree_anc_, n, max_blocks_, s, rope_scaling(),
                                                           scores_ + (size_t) tb * max_blocks_, ns);
                        if (sel_long_) {
                            qsa_block_topk_long(scores_ + (size_t) tb * max_blocks_, st_sel, n, max_blocks_,
                                                cap_, s, sel_ + (size_t) tb * cap_, ns, -1, topk_scratch_);
                        } else {
                            qsa_block_topk(selector_op_, scores_ + (size_t) tb * max_blocks_, st_sel, n, max_blocks_, cap_, s,
                                           sel_ + (size_t) tb * cap_, ns);
                        }
                        qsa_tree_remap_sel_ids(sel_ + (size_t) tb * cap_, step_ + tb * kStepCount, st_sel,
                                               d_tree_anc_, n, cap_, ns);
                        return;
                    }
#endif
                    if (sel_long_ && !split_topk_at_) {   // STRATA_SELECT_LONG: the long-context window graphs (the same ids)
                        if (st.idx_pooled_shared)
                            qsa_block_scores_paged(selector_op_, st.idx_pooled, st.idx_dead, st.page_table, qidx_ + tb * IQ * ID,
                                                   step_ + tb * kStepCount, n, max_blocks_, s,
                                                   scores_ + (size_t) tb * max_blocks_, ns);
                        else
                            qsa_block_scores_long(st.idx_pooled, st.idx_dead, qidx_ + tb * IQ * ID, step_ + tb * kStepCount, n,
                                                  max_blocks_, s, scores_ + (size_t) tb * max_blocks_, ns, -1);
                        qsa_block_topk_long(scores_ + (size_t) tb * max_blocks_, step_ + tb * kStepCount, n, max_blocks_,
                                            cap_, s, sel_ + (size_t) tb * cap_, ns, -1, topk_scratch_);
#if !defined(STRATA_GPU_METAL)
                        if (tree_rec_)
                            qsa_tree_append_ancestors(sel_ + (size_t) tb * cap_, step_ + tb * kStepCount,
                                                      step_tree_attn_ + tb * kStepCount, d_tree_anc_, n, cap_, ns);
#endif
                        return;
                    }
                    if (st.idx_pooled_shared)
                        qsa_block_scores_paged(selector_op_, st.idx_pooled, st.idx_dead, st.page_table, qidx_ + tb * IQ * ID,
                                               step_ + tb * kStepCount, n, max_blocks_, s,
                                               scores_ + (size_t) tb * max_blocks_, ns);
                    else
                        qsa_block_scores(selector_op_, st.idx_pooled, st.idx_dead, qidx_ + tb * IQ * ID, step_ + tb * kStepCount, n, max_blocks_,
                                         s, scores_ + (size_t) tb * max_blocks_, ns);
#if defined(STRATA_Q4_OPT) && !defined(STRATA_USE_HIP) && !defined(__HIPCC__) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_SYCL)
                    if (sel_long_ && !tree_rec_ && qsa_try_split_topk(scores_ + (size_t) tb * max_blocks_, step_ + tb * kStepCount,
                                                                   n, max_blocks_, cap_, s, sel_ + (size_t) tb * cap_, ns)) {
                        if (trace_topk_split() && qi == 0 && tb == 0)
                            std::fprintf(stderr, "strata verify: captured split topk T=%d rows=%d\n", T, (int) n);
                    } else
#endif
                    {
                        qsa_block_topk(selector_op_, scores_ + (size_t) tb * max_blocks_, step_ + tb * kStepCount, n, max_blocks_, cap_, s,
                                       sel_ + (size_t) tb * cap_, ns);
                    }
#if !defined(STRATA_GPU_METAL)
                    if (tree_rec_)
                        qsa_tree_append_ancestors(sel_ + (size_t) tb * cap_, step_ + tb * kStepCount,
                                                  step_tree_attn_ + tb * kStepCount, d_tree_anc_, n, cap_, ns);
#endif
                };
                // the attention's queries: the projection (mm on cs, which may read F4's interleaved copy; on a branch
                // F4's kernel too, its copy written on cs before the fork - bitwise the same), the q/gate
                // split with norm and RoPE, the rotation
                const bool q_il = side_proj && g_mmvq_il() &&
                                  strata::kernels::native_mmvq_il_supported(wq->native_type, n, (int) (NH * 2 * HD));
                auto q_chain = [&](cudaStream_t ns) -> bool {
                    if (!qsa_qkv_fused) {
                        if (ns == cs) mm(wq, qfull_ + tb * NH * 2 * HD, (int) N, (int) (NH * 2 * HD));
                        else if (q_il) strata::kernels::native_mmvq_il(wq->native_type, wq->native_data, xq_, xil_,
                                                                       qfull_ + tb * NH * 2 * HD, (int) N, (int) (NH * 2 * HD), n, ns);
                        else native_mmvq(wq->native_type, wq->native_data, xq_, qfull_ + tb * NH * 2 * HD, (int) N,
                                         (int) (NH * 2 * HD), n, ns);
                    }
#ifdef STRATA_WITH_LOOP
                    if (has_qsa_l)
                        loop_lora_add(xm, (int) N, qfull_ + (size_t) tb * NH * 2 * HD, (int) (NH * 2 * HD), pass, l,
                                      LoopTarget::kQsaQ, n, ns);
#endif
                    if (qb) {
                        if (fuse_nr) {   // the q/gate split reads q straight out of the q|gate rows (stride 2 * HD)
                            native_qsa_rms_norm_rope(qfull_ + tb * NH * 2 * HD, (int) (2 * HD), (const float*) wqn->data,
                                                     qcur_ + tb * NH * HD, (int) (n * NH), (int) HD, (int) s.n_rot, EPS,
                                                     rope_scaling(), pos_ + tb * NH, ns);
                        } else {
                            copy_rows_strided(qcur_ + tb * NH * HD, qfull_ + tb * NH * 2 * HD, (int64_t) n * NH, HD, 2 * HD, ns);
                            norm_rope_s(qcur_ + tb * NH * HD, wqn, (int) (n * NH), (int) HD, pos_ + tb * NH, ns);
                        }
                        if (st.kv_rot) fwht256_inplace_cuda(qcur_ + tb * NH * HD, (int64_t) n * NH, ns);   // <Hq, Hk> = <q, k>
                    } else {
                        for (int t = tb; t < te; ++t) {
                            float* qc = qcur_ + t * NH * HD;
                            if (fuse_nr) {
                                native_qsa_rms_norm_rope(qfull_ + t * NH * 2 * HD, (int) (2 * HD), (const float*) wqn->data, qc,
                                                         (int) NH, (int) HD, (int) s.n_rot, EPS, rope_scaling(), pos_ + t * NH, ns);
                            } else {
                                if (cudaMemcpy2DAsync(qc, (size_t) HD * 4, qfull_ + t * NH * 2 * HD, (size_t) HD * 2 * 4,
                                                      (size_t) HD * 4, (size_t) NH, cudaMemcpyDeviceToDevice, ns) != cudaSuccess) {
                                    err = "verify: the q/gate split failed";
                                    return false;
                                }
                                norm_rope_s(qc, wqn, (int) NH, (int) HD, pos_ + t * NH, ns);
                            }
                            if (st.kv_rot) fwht256_inplace_cuda(qc, NH, ns);   // <Hq, Hk> = <q, k>
                        }
                    }
                    return true;
                };
                if (sidem) {
                    if (!branch(mfork_, cs, side_, "fork")) return false;
                    bool qsx_done = false;
#if defined(STRATA_Q4_LITE) && defined(STRATA_Q4_SM120_FILL)
                    // STRATA_QSA_INDEX_FUSE: products, tail copy, append, norm + rope in one launch; one chat, all layers on this card, exact products
                    if (qsx_ctr_ != nullptr && !batch_rec_ && !tree_rec_ && G == 1 && lb_ == 0 && le_ == g.n_layers && dec_batch && !g_no_batch_kv && n <= 32 &&
                        N == 2048 && IQ == 4 && ID == 128 && native_qsa_enabled() && native_rope_enabled() && !st.idx_pooled_shared &&
                        wik->kind == WeightKind::Bf16InF32 && wiq->kind == WeightKind::Bf16InF32 &&
                        (n <= 8 || strata::core::kqp_cuda_active() || strata::core::kqp_parallel_exact())) {
                        strata::kernels::QsaIndexFuse f;
                        f.x = mixed_ + tb * N;
                        f.w_key = (const uint16_t*) wik->data; f.w_query = (const uint16_t*) wiq->data;
                        f.gamma_key = (const float*) wikn->data; f.gamma_query = (const float*) wiqn->data; f.epsilon = EPS;
                        f.raw = idx_raw + tb * ID; f.query = qidx_ + tb * IQ * ID; f.tail_snap = tail_snap_ + (size_t) qi * TS;
                        f.tail = st.idx_tail; f.dead = st.idx_dead; f.pooled = st.idx_pooled; f.block_pos = st.idx_block_pos; f.max_cells = st.max_cells;
                        f.steps = step_ + tb * kStepCount; f.positions = pos_i + tb * IQ; f.counters = qsx_ctr_;
                        qsx_done = strata::kernels::qsa_index_fuse(f, s, rope_scaling(), n, side_);
                        if (qsx_done) strata::core::sm120_fill::hit(strata::core::sm120_fill::kQsaIndex);
                    }
#endif
                    if (!qsx_done) {
                    idx_key(side_);
                    idx_snap(side_);
                    idx_append(side_);
                    idx_query(side_);
                    }
                    idx_select(side_);
                    note_prio_tail(side_, 1);
                    if (cudaEventRecord(mjoin_, side_) != cudaSuccess) { err = "verify: the indexer's branch could not join"; return false; }
                }
                if (!qbr) try_fuse_qsa_qkv();
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_USE_SYCL) && !defined(SYCL_LANGUAGE_VERSION) && (STRATA_VERIFY_MAX_T > 16)
                if (!qbr && !qsa_qkv_fused && n > 16 && n <= 32 &&
                    wq->native_type == 8 && wk->native_type == 8 && wv->native_type == 8) {
                    qsa_qkv_fused = strata::kernels::native_q8_0_tc_exact_w32_multi(
                        xq_, (int) N, n,
                        wq->native_data, qfull_ + (size_t) tb * NH * 2 * HD, (int) (NH * 2 * HD),
                        wk->native_data, kcur_ + (size_t) tb * NKV * HD, (int) (NKV * HD),
                        wv->native_data, vcur_ + (size_t) tb * NKV * HD, (int) (NKV * HD),
                        cs);
                }
#endif
                if (side_proj && !(qaf && qsa_qkv_fused)) {   // the queries beside the keys and values (fork b063c13)
                    if (!qsa_qkv_fused && q_il && !il_ready && n >= 2) {   // the copy before the fork (mm(wk) / mm(wv) on cs reuse it)
                        strata::kernels::native_q8_1_interleave(xq_, xil_, (int) N, n, cs);
                        il_ready = true;
                    }
                    if (!branch(pfork_, cs, side2_, "fork") || !q_chain(side2_)) return false;
                    if (cudaEventRecord(pjoin_, side2_) != cudaSuccess) { err = "verify: the queries' branch could not join"; return false; }
                }
                bool qsa_idx_fused = false;
#if defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906)
                if (!sidem && !side_proj && !qbr && qb) {
                    qsa_idx_fused = bf16_gemv_pair_r97(mixed_ + tb * N, N,
                                                       (const uint16_t*) wik->data, idx_raw + tb * ID, ID, ID,
                                                       (const uint16_t*) wiq->data, qidx_ + tb * IQ * ID, IQ * ID, IQ * ID,
                                                       N, n, cs);
                    const DenseI8SegR97 segs[3] = {
                        {wq->native_type, wq->native_data, qfull_ + tb * NH * 2 * HD, (int) (NH * 2 * HD)},
                        {wk->native_type, wk->native_data, kcur_ + tb * NKV * HD, (int) (NKV * HD)},
                        {wv->native_type, wv->native_data, vcur_ + tb * NKV * HD, (int) (NKV * HD)},
                    };
                    qsa_qkv_fused = dense_i8_tc_mmvq_multi_r97(segs, 3, xq_, (int) N, n, cs);
                }
#endif
                if (!sidem && !qsa_idx_fused) idx_key(cs);
                stamp(l, 7, grp);
                if (!qsa_qkv_fused) {
                    mm(wk, kcur_ + tb * NKV * HD, (int) N, (int) (NKV * HD));
                    mm(wv, vcur_ + tb * NKV * HD, (int) N, (int) (NKV * HD));
                }
#ifdef STRATA_WITH_LOOP
                if (has_qsa_l) {
                    loop_lora_add(xm, (int) N, kcur_ + (size_t) tb * NKV * HD, (int) (NKV * HD), pass, l,
                                  LoopTarget::kQsaK, n, cs);
                    loop_lora_add(xm, (int) N, vcur_ + (size_t) tb * NKV * HD, (int) (NKV * HD), pass, l,
                                  LoopTarget::kQsaV, n, cs);
                }
#endif
#if defined(STRATA_Q4_LITE) && defined(STRATA_Q4_SM120_FILL)
                if (qaf) {   // with the q heads if their product came with k and v; else those have their own launch as before
                    QsaHeads qh;
                    if (qsa_qkv_fused) { qh.q_full = qfull_; qh.g_q = (const float*) wqn->data; qh.q = qcur_; qh.pos_q = pos_; }
                    qh.k = kcur_; qh.v = vcur_; qh.g_k = (const float*) wkn->data; qh.pos_k = qb ? pos_k : pos_; qh.step = step_;
                    qh.k_q = st.k_q; qh.v_q = st.v_q; qh.k_scale = st.k_scale; qh.v_scale = st.v_scale; qh.page_table = st.page_table;
                    qh.page_size = (int) s.page_size; qh.T = n; qh.eps = EPS;
                    qsa_heads(qh, rope_scaling(), cs);
                } else
#endif
                if (qb) norm_rope(kcur_ + tb * NKV * HD, wkn, (int) (n * NKV), (int) HD, pos_k + tb * NKV);
                else for (int t = tb; t < te; ++t) norm_rope(kcur_ + t * NKV * HD, wkn, (int) NKV, (int) HD, pos_ + t * NH);
                if (st.kv_rot) {   // K and V rotated before they are stored (kv_q4.hpp)
                    fwht256_inplace_cuda(kcur_ + tb * NKV * HD, (int64_t) n * NKV, cs);
                    fwht256_inplace_cuda(vcur_ + tb * NKV * HD, (int64_t) n * NKV, cs);
                } else if (st.kv_hybrid) {   // K8V4: only V is rotated
                    fwht256_inplace_cuda(vcur_ + tb * NKV * HD, (int64_t) n * NKV, cs);
                }
                stamp(l, 8, grp);
                if (!sidem) idx_snap(cs);
                // Batch slot runs with distinct Q8 pools share one append launch; unsupported layouts keep the old path.
                bool appended_q8_groups = qaf;   // (qsa_heads has appended them)
#if !defined(STRATA_GPU_METAL)
                if (batch_rec_ && !g_no_batch_kv
#if defined(STRATA_USE_HIP)
                    && (strata::core::r9700_q4_active() || strata::core::kqp_amd_batch())
#endif
                    && (strata::program::batch_window_planner::qsa_append_groups_allowed(te - tb, kKvAppendMaxGroups, strata::program::batch_window_planner::planner_enabled()) ||
                        strata::core::r9700_q4_active() || strata::core::kqp_parallel_active() || strata::core::kqp_amd_batch())) {
                    int run_first[strata::kernels::kWindowMaxT];
                    int run_ntok[strata::kernels::kWindowMaxT];
                    int n_runs = 0;
                    bool ok = true;
                    for (int t = tb; t < te && ok;) {
                        const int first = t;
                        while (t < te && brow_[t] == brow_[first]) ++t;
                        if (n_runs >= strata::kernels::kWindowMaxT) { ok = false; break; }
                        const auto& sx = slot_ss(first).qsa_states[qi];
                        if (!sx.kv_int8 || sx.kv_q4 || sx.kv_hybrid) { ok = false; break; }
                        const bool shared_pool = sx.shared_kv != nullptr && !sx.host.present();
                        for (int j = 0; j < n_runs; ++j) {
                            if (brow_[run_first[j]] == brow_[first]) { ok = false; break; }
                            const auto& prev = slot_ss(run_first[j]).qsa_states[qi];
                            if (prev.page_table == sx.page_table ||
                                (!shared_pool && (prev.k_q == sx.k_q ||
                                 prev.v_q == sx.v_q || prev.k_scale == sx.k_scale ||
                                 prev.v_scale == sx.v_scale)) ||
                                (sx.host.k_q && prev.host.k_q == sx.host.k_q) ||
                                (sx.host.v_q && prev.host.v_q == sx.host.v_q) ||
                                (sx.host.k_scale && prev.host.k_scale == sx.host.k_scale) ||
                                (sx.host.v_scale && prev.host.v_scale == sx.host.v_scale)) { ok = false; break; }
                        }
                        if (!ok) break;
                        run_first[n_runs] = first;
                        run_ntok[n_runs] = t - first;
                        ++n_runs;
                    }
                    if (ok && n_runs > 0) {
                        for (int r0 = 0; r0 < n_runs; r0 += kKvAppendMaxGroups) {
                            KvAppendQ8Groups groups{};
                            const int r1 = std::min(n_runs, r0 + kKvAppendMaxGroups);
                            const int c_tb = run_first[r0];
                            const int c_te = run_first[r1 - 1] + run_ntok[r1 - 1];
                            for (int r = r0; r < r1; ++r) {
                                const auto& sx = slot_ss(run_first[r]).qsa_states[qi];
                                auto& gg = groups.group[groups.ng++];
                                gg.k_q = sx.k_q; gg.v_q = sx.v_q; gg.k_scale = sx.k_scale; gg.v_scale = sx.v_scale;
                                gg.page_table = sx.page_table; gg.host = sx.host;
                                gg.first = run_first[r] - c_tb; gg.ntok = run_ntok[r];
                            }
                            kv_append_q8_groups(groups, step_ + c_tb * kStepCount, kStepCount, kcur_ + c_tb * NKV * HD,
                                                vcur_ + c_tb * NKV * HD, (int) (NKV * HD), c_te - c_tb, s, cs);
                        }
                        appended_q8_groups = true;
                    }
                }
#endif
                if (appended_q8_groups) {
                    // Already appended all slot runs in one launch.
                } else if (dec_batch && !g_no_batch_kv && !batch_rec_) {
                    const int32_t* step_b = step_ + tb * kStepCount;
                    const float* kc_b = kcur_ + tb * NKV * HD;
                    const float* vc_b = vcur_ + tb * NKV * HD;
                    if (st.kv_hybrid) {   // K8V4: the unused half's lanes folded onto the used pool (layer.cpp)
                        // #1188: a streamed state's host copy gets the window's cells too, as the per-token path below
                        // writes them - without it a block that was not resident when its cells were appended came
                        // back from the host copy without them, and free generation degenerated into repetition
                        const KvHostPools hk = kv_hybrid_k_half(st.host), hv = kv_hybrid_v_half(st.host);
                        const bool mirror = st.host.present();
                        kv_append_q8_steps(st.k_q, st.k_q, st.k_scale, st.k_scale, st.page_table, step_b, kStepCount,
                                           kc_b, kc_b, (int) (NKV * HD), n, s, cs, mirror ? &hk : nullptr);
                        kv_append_q4_steps(st.v_q4, st.v_q4, st.page_table, step_b, kStepCount, n, vc_b, vc_b, s, cs,
                                           mirror ? &hv : nullptr);
                    } else if (st.kv_q4)
                        kv_append_q4_steps(st.k_q4, st.v_q4, st.page_table, step_b, kStepCount, n, kc_b, vc_b, s, cs,
                                           &st.host);
                    else if (st.kv_int8)
                        kv_append_q8_steps(st.k_q, st.v_q, st.k_scale, st.v_scale, st.page_table, step_b, kStepCount,
                                           kc_b, vc_b, (int) (NKV * HD), n, s, cs, &st.host);
                    else
                        kv_append_steps(st.k_pool, st.v_pool, st.page_table, step_b, kStepCount, kc_b, vc_b,
                                        (int) (NKV * HD), n, s, cs, &st.host, st.storage);
                } else
                for (int t = tb; t < te;) {
                    const int first = t;
                    const QsaState& st = slot_ss(first).qsa_states[qi];   // the row's own K/V (ss's outside a batch)
                    // a slot's rows in one launch per pool (slot_runs)
                    t = run_end(first, te, slot_runs && !g_no_batch_kv);
                    const int m = t - first;
                    const int32_t* step_t = step_ + first * kStepCount;
                    const float* kc = kcur_ + first * NKV * HD;
                    const float* vc = vcur_ + first * NKV * HD;
                    if (st.kv_hybrid) {   // K8V4: the unused half's lanes folded onto the used pool (layer.cpp)
                        const KvHostPools hk = kv_hybrid_k_half(st.host), hv = kv_hybrid_v_half(st.host);
                        const bool mirror = st.host.present();   // streamed: the host copy too
                        if (m > 1) {
                            kv_append_q8_steps(st.k_q, st.k_q, st.k_scale, st.k_scale, st.page_table, step_t, kStepCount,
                                               kc, kc, (int) (NKV * HD), m, s, cs, mirror ? &hk : nullptr);
                            kv_append_q4_steps(st.v_q4, st.v_q4, st.page_table, step_t, kStepCount, m, vc, vc, s, cs,
                                               mirror ? &hv : nullptr);
                        } else {
                            kv_append_q8_step(st.k_q, st.k_q, st.k_scale, st.k_scale, st.page_table, step_t, kc, kc, s, cs,
                                              mirror ? &hk : nullptr);
                            kv_append_q4_step(st.v_q4, st.v_q4, st.page_table, step_t, vc, vc, s, cs,
                                              mirror ? &hv : nullptr);
                        }
                    } else if (st.kv_q4) {
                        if (m > 1) kv_append_q4_steps(st.k_q4, st.v_q4, st.page_table, step_t, kStepCount, m, kc, vc, s, cs, &st.host);
                        else kv_append_q4_step(st.k_q4, st.v_q4, st.page_table, step_t, kc, vc, s, cs, &st.host);
                    } else if (st.kv_int8) {
                        if (m > 1)
                            kv_append_q8_steps(st.k_q, st.v_q, st.k_scale, st.v_scale, st.page_table, step_t, kStepCount, kc,
                                               vc, (int) (NKV * HD), m, s, cs, &st.host);
                        else kv_append_q8_step(st.k_q, st.v_q, st.k_scale, st.v_scale, st.page_table, step_t, kc, vc, s, cs, &st.host);
                    } else {
                        if (m > 1)
                            kv_append_steps(st.k_pool, st.v_pool, st.page_table, step_t, kStepCount, kc, vc,
                                            (int) (NKV * HD), m, s, cs, &st.host, st.storage);
                        else
                            kv_append_step(st.k_pool, st.v_pool, st.page_table, step_t, kc, vc, s, cs, &st.host, st.storage);
                    }
                }
                if (!sidem) idx_append(cs);
                stamp(l, 9, grp);
                if (qbr) {
                    join(1);   // the indexer query, for the block scores
                } else {
                    if (!side_proj && !(qaf && qsa_qkv_fused)) {
                        if (qsa_qkv_fused) {
#ifdef STRATA_WITH_LOOP
                            if (has_qsa_l)
                                loop_lora_add(xm, (int) N, qfull_ + (size_t) tb * NH * 2 * HD, (int) (NH * 2 * HD), pass, l,
                                              LoopTarget::kQsaQ, n, cs);
#endif
                            if (fuse_nr) {
                                native_qsa_rms_norm_rope(qfull_ + tb * NH * 2 * HD, (int) (2 * HD), (const float*) wqn->data,
                                                         qcur_ + tb * NH * HD, (int) (n * NH), (int) HD, (int) s.n_rot, EPS,
                                                         rope_scaling(), pos_ + tb * NH, cs);
                            } else {
                                copy_rows_strided(qcur_ + tb * NH * HD, qfull_ + tb * NH * 2 * HD, (int64_t) n * NH, HD, 2 * HD, cs);
                                norm_rope_s(qcur_ + tb * NH * HD, wqn, (int) (n * NH), (int) HD, pos_ + tb * NH, cs);
                            }
                            if (st.kv_rot) fwht256_inplace_cuda(qcur_ + tb * NH * HD, (int64_t) n * NH, cs);
                        } else if (!q_chain(cs)) {
                            return false;
                        }
                    }
                    if (!sidem) {
                        if (qsa_idx_fused) norm_rope_s(qidx_ + tb * IQ * ID, wiqn, (int) (n * IQ), (int) ID, pos_i + tb * IQ, cs);
                        else idx_query(cs);
                    }
                }
                stamp(l, 10, grp);
                bool qsa_gated_q8_done = false;
                bool qsa_fused_gq = false;
                if (stream_opt_ok) {
                    if (!sidem) idx_select(cs);
                    else if (cudaStreamWaitEvent(cs, mjoin_, 0) != cudaSuccess) {
                        err = "verify: the indexer's branch could not join";
                        return false;
                    }
                    stamp(l, 11, grp);
                    if (rg.ng > 0)
                        strata::kernels::kv_stream_resolve_groups(rg, sel_ + (size_t) tb * cap_,
                                                                  step_ + tb * kStepCount, cap_, s, cs);
                    stamp(l, 12, grp);
                    if (side_proj && cudaStreamWaitEvent(cs, pjoin_, 0) != cudaSuccess) {
                        err = "verify: the queries' branch could not join";
                        return false;
                    }
                    for (int t0 = tb; t0 < te; t0 += kQsaAttnMaxSlots) {
                        const int m = std::min(te - t0, kQsaAttnMaxSlots);
                        QsaAttnSlotPools px;
                        for (int i = 0; i < m; ++i) px.p[i] = qsa_attn_pools(slot_ss(t0 + i).qsa_states[qi]);
                        if (!qsa_decode_attn_slots(qcur_ + t0 * NH * HD, px, sel_ + (size_t) t0 * cap_,
                                                   step_ + t0 * kStepCount, cap_, s,
                                                   attn_scratch_ + (size_t) t0 * attn_scratch_floats_,
                                                   attn_ + t0 * NH * HD, m, cs))
                            for (int t = t0; t < t0 + m; ++t)
                                qsa_decode_attn_batch(qcur_ + t * NH * HD, px.p[t - t0], sel_ + (size_t) t * cap_,
                                                      step_ + t * kStepCount, cap_, s,
                                                      attn_scratch_ + (size_t) t * attn_scratch_floats_,
                                                      attn_ + t * NH * HD, 1, cs);
                    }
                } else
                if (rows_ok) {
                    if (!sidem) idx_select(cs);
                    else if (cudaStreamWaitEvent(cs, mjoin_, 0) != cudaSuccess) {
                        err = "verify: the indexer's branch could not join";
                        return false;
                    }
                    stamp(l, 11, grp);
                    stamp(l, 12, grp);
                    if (side_proj && cudaStreamWaitEvent(cs, pjoin_, 0) != cudaSuccess) {
                        err = "verify: the queries' branch could not join";
                        return false;
                    }
                    for (int t0 = tb; t0 < te; t0 += strata::kernels::kAttnRowsMax) {
                        const int n_rows = std::min(te - t0, strata::kernels::kAttnRowsMax);
                        strata::kernels::QsaAttnPoolsRows pr;
                        pr.n = n_rows;
                        for (int t = 0; t < n_rows; ++t) pr.p[t] = qsa_attn_pools(slot_ss(t0 + t).qsa_states[qi]);
                        qsa_decode_attn_batch_rows(qcur_ + t0 * NH * HD, pr, sel_ + (size_t) t0 * cap_, step_ + t0 * kStepCount,
                                                   cap_, s, attn_scratch_ + (size_t) t0 * attn_scratch_floats_,
                                                   attn_ + t0 * NH * HD, n_rows, cs);
                    }
                } else
                if (batch_rec_ && g_qsa_slots && !streamed && !prefer_slot_split) {
                    // the rows' block scores, top-k and attention, up to 8 rows per launch.  The rows only read
                    // their slots' keys and K/V here and write their own scores/sel/scratch/attn rows, so running
                    // each step for all rows before the next is the per-row loop's result
                    if (sidem) {
                        if (cudaStreamWaitEvent(cs, mjoin_, 0) != cudaSuccess) {
                            err = "verify: the indexer's branch could not join";
                            return false;
                        }
                        stamp(l, 11, grp);
                        stamp(l, 12, grp);
                        if (side_proj && cudaStreamWaitEvent(cs, pjoin_, 0) != cudaSuccess) {
                            err = "verify: the queries' branch could not join";
                            return false;
                        }
                        for (int t0 = tb; t0 < te; t0 += kQsaAttnMaxSlots) {
                            const int m = std::min(te - t0, kQsaAttnMaxSlots);
                            QsaAttnSlotPools px;
                            for (int i = 0; i < m; ++i) px.p[i] = qsa_attn_pools(slot_ss(t0 + i).qsa_states[qi]);
                            if (!qsa_decode_attn_slots(qcur_ + t0 * NH * HD, px, sel_ + (size_t) t0 * cap_,
                                                       step_ + t0 * kStepCount, cap_, s,
                                                       attn_scratch_ + (size_t) t0 * attn_scratch_floats_,
                                                       attn_ + t0 * NH * HD, m, cs))
                                for (int t = t0; t < t0 + m; ++t)
                                    qsa_decode_attn_batch(qcur_ + t * NH * HD, px.p[t - t0], sel_ + (size_t) t * cap_,
                                                          step_ + t * kStepCount, cap_, s,
                                                          attn_scratch_ + (size_t) t * attn_scratch_floats_,
                                                          attn_ + t * NH * HD, 1, cs);
                        }
                    } else {
                        if (side_proj && cudaStreamWaitEvent(cs, pjoin_, 0) != cudaSuccess) {
                            err = "verify: the queries' branch could not join";
                            return false;
                        }
                        static const bool wide_attn_on = [] {
                            const char* v = std::getenv("STRATA_QSA_ATTN_BATCH64");
                            if (v != nullptr && v[0] != '\0') return v[0] == '1' && v[1] == '\0';
                            return strata::core::r9700_q4_active() || strata::core::kqp_parallel_active() || strata::core::kqp_amd_batch();
                        }();
                        const int attn_group = strata::program::batch_window_planner::qsa_attn_batch64_wanted(
                            wide_attn_on, strata::program::batch_window_planner::planner_enabled()) ? kQsaAttnMaxSlots : 8;
                        for (int t0 = tb; t0 < te; t0 += attn_group) {
                            const int m = std::min(te - t0, attn_group);
                            const float* pooled[kQsaAttnMaxSlots];
                            const float* dead[kQsaAttnMaxSlots];
                            const int32_t* pts[kQsaAttnMaxSlots];
                            bool any_paged = false;
                            QsaAttnSlotPools px;
                            for (int i = 0; i < m; ++i) {
                                const QsaState& sx = slot_ss(t0 + i).qsa_states[qi];
                                pooled[i] = sx.idx_pooled;
                                dead[i] = sx.idx_dead;
                                pts[i] = sx.idx_pooled_shared ? sx.page_table : nullptr;
                                if (sx.idx_pooled_shared) any_paged = true;
                                px.p[i] = qsa_attn_pools(sx);
                            }
                            // The score kernel has its own 8-row descriptor limit.
                            for (int j = 0; j < m; j += 8) {
                                const int count = std::min(m - j, 8);
                                const int first = t0 + j;
                                const bool ok_slots = any_paged
                                    ? qsa_block_scores_slots_paged(pooled + j, dead + j, pts + j, qidx_ + first * IQ * ID,
                                                                   step_ + first * kStepCount, count, max_blocks_, s,
                                                                   scores_ + (size_t) first * max_blocks_, cs)
                                    : qsa_block_scores_slots(pooled + j, dead + j, qidx_ + first * IQ * ID,
                                                             step_ + first * kStepCount, count, max_blocks_, s,
                                                             scores_ + (size_t) first * max_blocks_, cs);
                                if (!ok_slots)
                                    for (int t = first; t < first + count; ++t) {
                                        if (pts[t - t0] != nullptr)
                                            qsa_block_scores_paged(selector_op_, pooled[t - t0], dead[t - t0], pts[t - t0],
                                                                   qidx_ + t * IQ * ID, step_ + t * kStepCount, 1,
                                                                   max_blocks_, s, scores_ + (size_t) t * max_blocks_, cs);
                                        else
                                            qsa_block_scores(selector_op_, pooled[t - t0], dead[t - t0], qidx_ + t * IQ * ID,
                                                             step_ + t * kStepCount, 1, max_blocks_, s,
                                                             scores_ + (size_t) t * max_blocks_, cs);
                                    }
                            }
                            qsa_block_topk(selector_op_, scores_ + (size_t) t0 * max_blocks_, step_ + t0 * kStepCount, m, max_blocks_,
                                           cap_, s, sel_ + (size_t) t0 * cap_, cs);
                            if (!qsa_decode_attn_slots(qcur_ + t0 * NH * HD, px, sel_ + (size_t) t0 * cap_,
                                                       step_ + t0 * kStepCount, cap_, s,
                                                       attn_scratch_ + (size_t) t0 * attn_scratch_floats_,
                                                       attn_ + t0 * NH * HD, m, cs))
                                for (int t = t0; t < t0 + m; ++t)
                                    qsa_decode_attn_batch(qcur_ + t * NH * HD, px.p[t - t0], sel_ + (size_t) t * cap_,
                                                          step_ + t * kStepCount, cap_, s,
                                                          attn_scratch_ + (size_t) t * attn_scratch_floats_,
                                                          attn_ + t * NH * HD, 1, cs);
                        }
                    }
                } else if (batch_rec_) {   // each slot's rows select and attend over its own K/V (slot_runs: a launch per run)
                    if (sidem) {
                        if (cudaStreamWaitEvent(cs, mjoin_, 0) != cudaSuccess) {
                            err = "verify: the indexer's branch could not join";
                            return false;
                        }
                        stamp(l, 11, grp);
                    }
                    if (side_proj && cudaStreamWaitEvent(cs, pjoin_, 0) != cudaSuccess) {
                        err = "verify: the queries' branch could not join";
                        return false;
                    }
                    for (int t = tb; t < te;) {
                        const int first = t;
                        t = run_end(first, te, slot_runs);
                        const int m = t - first;
                        const QsaState& sx = slot_ss(first).qsa_states[qi];
                        if (!sidem) {
                            if (sx.idx_pooled_shared)
                                qsa_block_scores_paged(selector_op_, sx.idx_pooled, sx.idx_dead, sx.page_table, qidx_ + first * IQ * ID,
                                                       step_ + first * kStepCount, m, max_blocks_, s,
                                                       scores_ + (size_t) first * max_blocks_, cs);
                            else
                                qsa_block_scores(selector_op_, sx.idx_pooled, sx.idx_dead, qidx_ + first * IQ * ID, step_ + first * kStepCount, m,
                                                 max_blocks_, s, scores_ + (size_t) first * max_blocks_, cs);
                            qsa_block_topk(selector_op_, scores_ + (size_t) first * max_blocks_, step_ + first * kStepCount, m, max_blocks_,
                                           cap_, s, sel_ + (size_t) first * cap_, cs);
                        }
                        const QsaAttnPools px = qsa_attn_pools(sx);
                        static const bool split_attn_b = [] { const char* ev = std::getenv("STRATA_QSA_SPLIT_ATTN"); return ev != nullptr && std::atoi(ev) != 0; }();
                        const int kv_chunk = sx.kv_mode == 1
                            ? std::min(m, strata::kernels::kv_stream_max_rows_per_chunk(sx.map.n_slots, cap_, s.page_size))
                            : m;
                        for (int off = 0; off < m; off += kv_chunk) {
                            const int cn = std::min(kv_chunk, m - off);
                            const int row0 = first + off;
                            qsa_kv_resolve(sx, *g_, sel_ + (size_t) row0 * cap_, step_ + row0 * kStepCount, cn, cap_, cs);
                            if (!(split_attn_b && qsa_decode_attn_split(qcur_ + row0 * NH * HD, px, sel_ + (size_t) row0 * cap_,
                                                                        step_ + row0 * kStepCount, cap_, s,
                                                                        attn_scratch_ + (size_t) row0 * attn_scratch_floats_,
                                                                        (uint64_t) cn * (uint64_t) attn_scratch_floats_,
                                                                        attn_ + row0 * NH * HD, cn, cs))) {
                                qsa_decode_attn_batch(qcur_ + row0 * NH * HD, px, sel_ + (size_t) row0 * cap_,
                                                      step_ + row0 * kStepCount, cap_, s,
                                                      attn_scratch_ + (size_t) row0 * attn_scratch_floats_,
                                                      attn_ + row0 * NH * HD, cn, cs);
                            }
                        }
                    }
                } else {
                if (!sidem) idx_select(cs);
                else if (cudaStreamWaitEvent(cs, mjoin_, 0) != cudaSuccess) {
                    err = "verify: the indexer's branch could not join";
                    return false;
                }
                if (side_proj && !(qaf && qsa_qkv_fused) && cudaStreamWaitEvent(cs, pjoin_, 0) != cudaSuccess) {
                    err = "verify: the queries' branch could not join";
                    return false;
                }
                stamp(l, 11, grp);
                const int32_t* const attn_step = tree_rec_ ? (step_tree_attn_ + tb * kStepCount) : (step_ + tb * kStepCount);
                const int kv_chunk = st.kv_mode == 1
                    ? std::min(n, strata::kernels::kv_stream_max_rows_per_chunk(st.map.n_slots, cap_, s.page_size))
                    : n;
                const bool kv_chunked = st.kv_mode == 1 && kv_chunk < n;
                if (!kv_chunked) {
                    // KV streaming: the n selections' blocks resident (device-side, inside the graph)
                    qsa_kv_resolve(st, *g_, sel_ + (size_t) tb * cap_, attn_step, n, cap_, cs);
                }
                stamp(l, 12, grp);
                if (qbr) join(0);   // the query, for attention
                const QsaAttnPools pools = qsa_attn_pools(st);
                // STRATA_QSA_SPLIT_ATTN=1|2: split tensor-core attention where it applies (int8 KV, sm_80+);
                // fuse output gate + Q8_1 quantization directly into merge when no post-attn FWHT or QSA LoRA runs.
                static const bool split_attn = [] { const char* v = std::getenv("STRATA_QSA_SPLIT_ATTN"); return v != nullptr && std::atoi(v) != 0; }();
                static const bool split_fuse_q8_env = [] { const char* v = std::getenv("STRATA_QSA_SPLIT_FUSE_Q8"); return !v || v[0] != '0'; }();
                if (kv_chunked) {
                    // Streamed KV with a window wider than the resident cell budget: resolve and attend in portions
                    // that fit in st.map.n_slots so no selected block overflows and loses context (A3).
                    for (int off = 0; off < n; off += kv_chunk) {
                        const int cn = std::min(kv_chunk, n - off);
                        const int row0 = tb + off;
                        const int32_t* const cstep = attn_step + off * kStepCount;
                        qsa_kv_resolve(st, *g_, sel_ + (size_t) row0 * cap_, cstep, cn, cap_, cs);
                        if (!(split_attn && qsa_decode_attn_split(qcur_ + row0 * NH * HD, pools, sel_ + (size_t) row0 * cap_,
                                                                  cstep, cap_, s,
                                                                  attn_scratch_ + (size_t) row0 * attn_scratch_floats_,
                                                                  (uint64_t) cn * (uint64_t) attn_scratch_floats_,
                                                                  attn_ + row0 * NH * HD, cn, cs))) {
                            qsa_decode_attn_batch(qcur_ + row0 * NH * HD, pools, sel_ + (size_t) row0 * cap_, cstep, cap_,
                                                  s, attn_scratch_ + (size_t) row0 * attn_scratch_floats_,
                                                  attn_ + row0 * NH * HD, cn, cs);
                        }
                    }
                } else {
#ifdef STRATA_WITH_LOOP
                const bool can_fuse_qsa_q8 = split_attn && split_fuse_q8_env && !st.kv_rot && !st.kv_hybrid && !has_qsa_l;
#else
                const bool can_fuse_qsa_q8 = split_attn && split_fuse_q8_env && !st.kv_rot && !st.kv_hybrid;
#endif
#if defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906)
                const bool can_fuse_gq = (strata::core::r9700_q4_qsa_fuse_gate() || strata::core::kqp_amd_dec()) && !split_attn &&
                                         !st.kv_rot && !st.kv_hybrid && qb && xq_ != nullptr
#ifdef STRATA_WITH_LOOP
                                         && !has_qsa_l
#endif
                                         ;
                if (can_fuse_gq) {
                    qsa_decode_attn_batch_gated_q8(qcur_ + tb * NH * HD, pools, sel_ + (size_t) tb * cap_, attn_step,
                                                   cap_, s, attn_scratch_ + (size_t) tb * attn_scratch_floats_,
                                                   qfull_ + tb * NH * 2 * HD, xq_, n, cs);
                    il_ready = false;
                    qsa_fused_gq = true;
                } else
#endif
#if defined(STRATA_Q4_LITE) && defined(STRATA_Q4_SM120_FILL)
                if (qaf) {
                    strata::core::sm120_fill::hit(strata::core::sm120_fill::kQsaAttn);
                    qsa_chunks(qcur_, pools, sel_, attn_step, cap_, s, attn_scratch_, n, cs);
                    qsa_finish(attn_scratch_, attn_step, cap_, s, qfull_, xq_, n, cs);
                    il_ready = false;
                    qsa_fused_gq = true;
                } else
#endif
                if (can_fuse_qsa_q8 && qsa_decode_attn_split_gated_q8(qcur_ + tb * NH * HD, pools, sel_ + (size_t) tb * cap_,
                                                                      attn_step, cap_, s,
                                                                      attn_scratch_ + (size_t) tb * attn_scratch_floats_,
                                                                      (uint64_t) n * (uint64_t) attn_scratch_floats_,
                                                                      qfull_ + tb * NH * 2 * HD, xq_, n, cs)) {
                    qsa_gated_q8_done = true;
                    il_ready = false;
                } else if (!(split_attn && qsa_decode_attn_split(qcur_ + tb * NH * HD, pools, sel_ + (size_t) tb * cap_,
                                                                 attn_step, cap_, s,
                                                                 attn_scratch_ + (size_t) tb * attn_scratch_floats_,
                                                                 (uint64_t) n * (uint64_t) attn_scratch_floats_, attn_ + tb * NH * HD, n, cs)))
                {
                strata::dispatch::notef("qsa layer: decode attention batch kernels (split tensor-core attention off or declined) kv_rot=%ld", (long) st.kv_rot);
                qsa_decode_attn_batch(qcur_ + tb * NH * HD, pools, sel_ + (size_t) tb * cap_, attn_step, cap_,
                                      s, attn_scratch_ + (size_t) tb * attn_scratch_floats_, attn_ + tb * NH * HD, n, cs);
                }
                }
                }
                stamp(l, 13, grp);
                bool gate_quantized = false;
                if (!qsa_gated_q8_done && !qsa_fused_gq) {
                    if (st.kv_rot || st.kv_hybrid) fwht256_inplace_cuda(attn_ + tb * NH * HD, (int64_t) n * NH, cs);   // back: H^-1 = H
#if !defined(__HIPCC__) && !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_SYCL) && !defined(SYCL_LANGUAGE_VERSION)
                    // QIL can produce a second layout; LoRA consumers still need the FP32 buffer.
                    static const bool explicit_qil = std::getenv("STRATA_QIL") != nullptr;
                    static const bool qsa_gate_q8_fuse = [] {
                        const char* v = std::getenv("STRATA_QSA_GATE_Q8_FUSE");
                        return v != nullptr && v[0] != '\0' && std::atoi(v) != 0;
                    }();
                    if (!explicit_qil && native_qsa_enabled()
#ifdef STRATA_WITH_LOOP
                        && !has_qsa_l
#endif
                    ) {
                        if (qsa_gate_q8_fuse && !device_is_sm75()) {
                            gate_quantized = strata::kernels::qsa_gate_quantize_q8_1_fused(
                                attn_ + tb * NH * HD, qfull_ + tb * NH * 2 * HD, xq_, n, (int) NH, (int) HD, cs);
                        }
#if defined(STRATA_Q4_OPT)
                        if (!gate_quantized) {
                            gate_quantized = strata::kernels::ad102_qsa_gate_quantize(
                                attn_ + tb * NH * HD, qfull_ + tb * NH * 2 * HD, xq_, n, (int) NH, (int) HD, cs);
                        }
#endif
                    }
#endif
                    if (!gate_quantized) {
                        if (qb) native_qsa_gate_apply(attn_ + tb * NH * HD, qfull_ + tb * NH * 2 * HD, attn32_ + tb * NH * HD,
                                                      (int) (n * NH), (int) HD, cs);
                        else
                        for (int t = tb; t < te; ++t) {
                            if (native_qsa_enabled())
                                native_qsa_gate_apply(attn_ + t * NH * HD, qfull_ + t * NH * 2 * HD, attn32_ + t * NH * HD,
                                                      (int) NH, (int) HD, cs);
                            else
                                qsa_gate_apply_f32(attn_ + t * NH * HD, qfull_ + t * NH * 2 * HD, s, attn32_ + t * NH * HD, cs);
                        }
                    }
                }
                stamp(l, 14, grp);
                if (gate_quantized) il_ready = false;
                else if (!qsa_gated_q8_done && !qsa_fused_gq) quant_in(attn32_ + tb * NH * HD, (int) (NH * HD));
                mm(wo, bo_ + tb * N, (int) (NH * HD), (int) N);
#ifdef STRATA_WITH_LOOP
                if (has_qsa_l)
                    loop_lora_add(attn32_ + (size_t) tb * NH * HD, (int) (NH * HD), bo_ + (size_t) tb * N, (int) N,
                                  pass, l, LoopTarget::kQsaO, n, cs);
#endif
            }
        } catch (const std::exception& e) {
            err = "verify layer " + std::to_string(l) + ": " + e.what();
            return false;
        }
#ifdef STRATA_WITH_LOOP
        if (loop_on && loop_adapter().dual_coda)   // strata_dual_coda_loop_v1: attn LoRA on the block's HC-mixed input, added to its output
            loop_lora_add_gated(mixed_ + (size_t) tb * N, (int) N, bo_ + (size_t) tb * N, (int) N, pass, l,
                                LoopTarget::kAttn, n, cs, cd_omega_ + tb);
#endif
#if defined(STRATA_Q4_LITE) && !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL)
        if (tp2_on()) tp2_comm_->allreduce_f32_inplace(tp2_rank_, bo_ + tb * N, n, (int) N, cs);
#endif
        stamp(l, 16, grp);
        const bool q8_ffn = gr_read_group(1, true, inj_, inj2_);   // true: nat_xq_ holds the MoE input's q8_1 (STRATA_QFUSE)
        stamp(l, 32, grp);   // the profile only: the FFN-side read ends here, the router starts
        // with CPU experts in the window the shared expert forks off once the doorbell is published (it no longer
        // competes with it for the GPU's first microseconds); STRATA_SH_FORK_LATE=0 forks at the top as before
        static const bool sh_fork_late_env = [] {
            const char* e = std::getenv("STRATA_SH_FORK_LATE");
            return !e || e[0] != '0';
        }();
#if defined(STRATA_Q4_OPT) && !defined(STRATA_USE_HIP) && !defined(__HIPCC__) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL)
        bool sh9_want = false;
        {
            const auto& lay_sh9 = strata::kernels::cpu::expert_layout();
            const int sh9_max_n = (strata::core::kqp_cuda_active() && !strata::core::kqp_parallel_active()) ? 16 : 8;
            if (ar_on() &&
#ifdef STRATA_Q4_LITE
                !tp2_on() &&
#endif
                n >= 1 && n <= sh9_max_n && N == 2048 && g.n_ff == 512 && lfuse_on(n) && g_lfuse_gate() &&
                lay_sh9.native && (size_t) l < lay_sh9.fmt.size() &&
#if defined(STRATA_HAVE_Q4S)
                lay_sh9.fmt[(size_t) l].gu_type != strata::core::kNativeTypeQ4s &&
#endif
                lay_sh9.fmt[(size_t) l].n_embd == 2048 && lay_sh9.fmt[(size_t) l].n_ff == 512 &&
                !lay_sh9.fmt[(size_t) l].had_gu && !lay_sh9.fmt[(size_t) l].had_d &&
#ifdef STRATA_WITH_LOOP
                !loop_on &&
#endif
                strata::kernels::native_expert_sh9_enabled() &&
                strata::kernels::native_expert_sh9_supported(lay_sh9.fmt[(size_t) l].gu_type, lay_sh9.fmt[(size_t) l].d_type, N, g.n_ff) &&
                (n == 1 ||
                 ([] {
                     static const bool kqp_wide = [] {
                         const char* e = std::getenv("STRATA_MOE_SH9_KQP_WIDE");
                         return !e || e[0] != '0';
                     }();
                     return kqp_wide;
                 }()) ||
                 ((lay_sh9.fmt[(size_t) l].gu_type != 10 && lay_sh9.fmt[(size_t) l].gu_type != 11 && lay_sh9.fmt[(size_t) l].gu_type != 42) &&
                  (lay_sh9.fmt[(size_t) l].d_type != 10 && lay_sh9.fmt[(size_t) l].d_type != 11 && lay_sh9.fmt[(size_t) l].d_type != 42)))) {
                const WeightRef *tsg = v.get("ffn_gate_shexp.weight"), *tsu = v.get("ffn_up_shexp.weight"),
                                *tsd = v.get("ffn_down_shexp.weight"), *tsgi = v.get("ffn_gate_inp_shexp.weight");
                // REVIEW-NV S5: the SH9 kernels hard-code the shared expert as 2048 -> 512 -> 2048; check its shape, not only its type
                // (either axis order: a model whose shared expert has another width must not get the folded route)
                auto sh9_shape = [](const WeightRef* w) { return (w->ne0 == 2048 && w->ne1 == 512) || (w->ne0 == 512 && w->ne1 == 2048); };
                if (tsg && tsu && tsd && tsgi && tsg->native_data && tsu->native_data && tsd->native_data &&
                    tsg->native_type == 8 && tsu->native_type == 8 && tsd->native_type == 8 &&
                    !strata::kernels::native_q8_0_is_inplace(tsg->native_data) &&
                    !strata::kernels::native_q8_0_is_inplace(tsu->native_data) &&
                    !strata::kernels::native_q8_0_is_inplace(tsd->native_data) &&
                    sh9_shape(tsg) && sh9_shape(tsu) && sh9_shape(tsd)) {
#if STRATA_EXPERT_NIBBLE_BUILT
                    sh9_want = !strata::core::nibble::layer(l).on;
#else
                    sh9_want = true;
#endif
                }
            }
        }
        sh9_[grp] = {};
#endif
#if STRATA_HAVE_EXPERT_WIDE
        xw_[grp] = {};
        const bool xw_want = [&] {
            const auto& lay = strata::kernels::cpu::expert_layout();
            if (strata::kernels::expert_wide_mode() == 0 || !ar_on() || !layer_ar_here || !dec_batch || N != 2048 || K != 8 || !lay.native || (size_t) l >= lay.fmt.size() ||
                !native_moe_combine_enabled() || !shared_expert_native_bf16_enabled())
                return false;
#ifdef STRATA_WITH_LOOP
            if (loop_on) return false;
#endif
#if STRATA_EXPERT_NIBBLE_BUILT
            if (strata::core::nibble::layer(l).on) return false;
#endif
            const auto& f = lay.fmt[(size_t) l];
            if (f.had_gu || f.had_d || !strata::kernels::expert_wide_takes(f.gu_type, f.d_type, f.n_embd, f.n_ff, n)) return false;
            for (const char* name : {"ffn_gate_shexp.weight", "ffn_up_shexp.weight", "ffn_down_shexp.weight"}) {
                const WeightRef* w = v.get(name);
                if (w == nullptr || w->native_data == nullptr || w->native_type != 8 || strata::kernels::native_q8_0_is_inplace(w->native_data) ||
                    ((uintptr_t) w->native_data & 15u) != 0 || !((w->ne0 == 2048 && w->ne1 == 512) || (w->ne0 == 512 && w->ne1 == 2048)))
                    return false;
            }
            const WeightRef* w = v.get("ffn_gate_inp_shexp.weight");
            return w != nullptr && w->kind == WeightKind::Bf16InF32 && w->data != nullptr && strata::kernels::expert_wide_reserve(hit_scratch_);
        }();
#endif
        const bool sh_fork =
#if defined(STRATA_Q4_OPT) && !defined(STRATA_USE_HIP) && !defined(__HIPCC__) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL)
            !sh9_want &&
#endif
#if STRATA_HAVE_EXPERT_WIDE
            !xw_want &&
#endif
            sh_stream_on() && !prof_on_ && sh_cs_ != nullptr && ev_fork_ != nullptr && ev_join_ != nullptr;
#if defined(STRATA_Q4_OPT) && !defined(STRATA_USE_HIP) && !defined(__HIPCC__) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL)
        sh9_[grp].forked = sh_fork;
#endif
        const bool sh_fork_late = sh_fork && sh_fork_late_env && !layer_ar_here;
        cudaStream_t sh_stream = sh_fork ? sh_cs_ : cs;
        if (sh_fork && !sh_fork_late) {
            note_prio_fork(cs);
            cudaEventRecord(ev_fork_, cs);
            cudaStreamWaitEvent(sh_cs_, ev_fork_, 0);
        }
        // the window's rows routed in 2 launches (one router GEMV reading the weight once, one
        // top-10) instead of 2 per token; every row's arithmetic is the single-token call's (STRATA_DEC_BATCH=0: old)
        const WeightRef* w_router = v.get("ffn_gate_inp.weight");
#ifdef STRATA_WITH_LOOP
        const bool has_gate_l = loop_on && loop_adapter().has_lora(pass, l, LoopTarget::kMoeGate);
#endif
        // S26 STRATA_LFUSE=1: the shared expert's gate row rides in the router GEMV launch, its sigmoid + row scale
        // move into the combine, gate + up share one launch (all bitwise; resident combine path, 2-8 rows only)
#ifdef STRATA_WITH_LOOP
        const WeightRef* w_sgi = (!has_gate_l && lfuse_on(n) && g_lfuse_gate()) ? v.get("ffn_gate_inp_shexp.weight") : nullptr;
#else
        const WeightRef* w_sgi = lfuse_on(n) && g_lfuse_gate() ? v.get("ffn_gate_inp_shexp.weight") : nullptr;
#endif
        bool sg_ready = false;
        bool rsh_coop_done = false;
        moe_ac_done_[grp] = false;
#ifdef STRATA_Q4_OPT
        bool plan_fused = false;
#if defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906)
        if (ar_on() && dec_batch && !sh_fork && !rs_on_ && NE == 256 && K == 8 && N == 2048 && g.n_ff == 512 &&
            q8_ffn && hits_.d_res != nullptr && w_router != nullptr && w_router->kind == WeightKind::Bf16InF32 &&
            w_router->data != nullptr && strata::kernels::cpu::expert_layout().native &&
            (size_t) l < strata::kernels::cpu::expert_layout().fmt.size() &&
            !strata::kernels::cpu::expert_layout().fmt[(size_t) l].had_gu &&
#ifdef STRATA_WITH_LOOP
            !has_gate_l && (!loop_on || !loop_adapter().has_sh_lora(pass, l)) &&
#endif
            n >= strata::core::r9700_q4_dense_wmma_min_t() && n <= 32 &&
            strata::core::r9700_q4_router_wmma() && strata::core::r9700_q4_sh_wmma()) {
            const WeightRef *wgi = v.get("ffn_gate_inp_shexp.weight"), *wsg = v.get("ffn_gate_shexp.weight"),
                            *wsu = v.get("ffn_up_shexp.weight"), *wsd = v.get("ffn_down_shexp.weight");
            if (wgi && wsg && wsu && wsd && wgi->kind == WeightKind::Bf16InF32 && wgi->data != nullptr &&
                wsg->native_data && wsu->native_data && wsd->native_data &&
                wsg->native_type == 8 && wsu->native_type == 8 && wsd->native_type == 8 &&
                !strata::kernels::native_q8_0_is_inplace(wsg->native_data) &&
                !strata::kernels::native_q8_0_is_inplace(wsu->native_data) &&
                !strata::kernels::native_q8_0_is_inplace(wsd->native_data)) {
                RouterSharedCoopArgsR97 ca{};
                ca.x = xm;
                ca.x_q8_1 = nat_xq_ + (size_t) tb * (N / 32) * 36;
                ca.w_router = (const uint16_t*) w_router->data;
                ca.w_sgi = (const uint16_t*) wgi->data;
                ca.w_sh_gate = wsg->native_data;
                ca.w_sh_up = wsu->native_data;
                ca.w_sh_down = wsd->native_data;
                ca.logits = logits_ + tb * NE;
                ca.ids = ids_ + tb * K;
                ca.weights = w_ + tb * K;
                ca.res_layer = hits_.d_res + l * g.n_expert;
                ca.cache_base = hits_.cache_base;
                ca.slot_off = slot_off_d_;
                ca.blob = (long long) hits_.blob;
                ca.plan = plan_ + (size_t) grp * (size_t) (plan_i32_ + 16);
                ca.capx = (long long) max_t_ * K;
                ca.plan_err = m_plan_err_;
                ca.sh_g = sh_g_ + tb;
                ca.sh_gate = sh_gate_ + (size_t) tb * g.n_ff;
                ca.sh_up = sh_up_ + (size_t) tb * g.n_ff;
                ca.sh_hq = xq_;
                bool want_moe_ac = false;
                if (strata::core::r9700_q4_env_sub("STRATA_R9700_Q4_MOE_ATOMIC_COMBINE", true) && !remote_opt_) {
                    const auto& lay_ac = strata::kernels::cpu::expert_layout();
                    if (lay_ac.native) {
                        const auto& f_ac = lay_ac.fmt[(size_t) l];
                        if (!f_ac.had_d && f_ac.n_embd == 2048 && f_ac.n_ff == 512 &&
                            (f_ac.d_type == 10 || f_ac.d_type == 11 || f_ac.d_type == 12 || f_ac.d_type == 13 ||
                             f_ac.d_type == 21 || f_ac.d_type == 18 || f_ac.d_type == 22 || f_ac.d_type == 23) &&
                            (f_ac.gu_type == 8 || f_ac.gu_type == 10 || f_ac.gu_type == 11 || f_ac.gu_type == 12 || f_ac.gu_type == 13 ||
#ifdef STRATA_Q6K_EXPERTS
                             f_ac.gu_type == 14 ||
#endif
                             f_ac.gu_type == 16 || f_ac.gu_type == 17 || f_ac.gu_type == 18 ||
                             f_ac.gu_type == 21 || f_ac.gu_type == 22 || f_ac.gu_type == 23 || f_ac.gu_type == 29)) {
                            want_moe_ac = true;
                        }
                    }
                }
                ca.sh_out = want_moe_ac ? (bo_ + tb * N) : (shared_ + tb * N);
                rsh_coop_done = router_shared_coop_r97(ca, n, cs);
                if (rsh_coop_done) {
                    plan_fused = true;
                    sg_gated_[grp] = false;
                    if (want_moe_ac) moe_ac_done_[grp] = true;
                }
            }
        }
#endif
        // the batched native router: Flash-Next's 512 x 10 for 2+ rows; on the q4_lite shape (qwen4-opt) the 256 x 8 for 1+ rows
        const bool route_native_multi = dec_batch && w_router != nullptr &&
                                        w_router->kind == WeightKind::Bf16InF32 && w_router->data != nullptr &&
                                        native_router_enabled() &&
                                        ((n > 1 && NE == 512 && K == 10) || (n >= 1 && strata::core::q4_router_fast(NE, K)));
#endif
        if (rsh_coop_done) {
            // Router + ScalarGate + VRAM-sorted RoutePlan + SharedGU + SwiGLU+Q8 + SharedDown already done in 1 coop launch!
        } else
#ifdef STRATA_WITH_LOOP
        if (has_gate_l && w_router != nullptr && w_router->kind == WeightKind::Bf16InF32 && w_router->data != nullptr) {
            try {
                bf16_gemv_fp32_mmvf_multi(mixed_ + tb * N, N, (const uint16_t*) w_router->data, logits_ + tb * NE, NE, N,
                                          NE, n, cs);
                loop_lora_add(mixed_ + (size_t) tb * N, (int) N, logits_ + (size_t) tb * NE, (int) NE, pass, l,
                              LoopTarget::kMoeGate, n, cs);
                if (native_router_enabled() && NE == 512 && K == 10)
                    native_router_top10_multi(logits_ + tb * NE, ids_ + tb * K, w_ + tb * K, n, cs);
                else
                    router_top10(logits_ + tb * NE, n, (int) NE, (int) K, ids_ + tb * K, w_ + tb * K, cs);
            } catch (const std::exception& e) { err = "verify router (loop): " + std::string(e.what()); return false; }
#ifdef STRATA_Q4_OPT
        } else if (route_native_multi) {
#else
        } else if (dec_batch && n > 1 && w_router != nullptr && w_router->kind == WeightKind::Bf16InF32 &&
                   w_router->data != nullptr && native_router_enabled() && NE == 512 && K == 10) {
#endif
#else
#ifdef STRATA_Q4_OPT
        if (route_native_multi) {
#else
        if (dec_batch && n > 1 && w_router != nullptr && w_router->kind == WeightKind::Bf16InF32 &&
            w_router->data != nullptr && native_router_enabled() && NE == 512 && K == 10) {
#endif
#endif
            try {
#ifdef STRATA_Q4_OPT
                const int ar_router_exact = strata::core::ar_router_exact_mode();
                const bool rp_supported = (ar_on() && !rs_on_ && hits_.d_res != nullptr
#if defined(STRATA_Q4_LITE) && !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL)
                                           && !tp2_on()
#endif
                                          ) && route_and_plan_256x8_supported();
                const bool ar_want_fused_plan = strata::core::ar_router_want_fused_plan(
                    ar_on(), rs_on_, hits_.d_res != nullptr, rp_supported, ar_router_exact);
                if (ar_router_exact != 0 && ar_on() && NE == 256 && K == 8) {
                    const bool rf_on = router_gemv_and_plan_256x8_enabled();
                    static const bool ar_router_logged = [ar_router_exact, rf_on]() noexcept {
                        const char* desc = (ar_router_exact == 1)
                            ? "fused fast-math 256x8 router+plan (.ftz + __expf + div.full.ftz.f32)"
                            : (rf_on
                                ? "unfused oracle: STRATA_ROUTER_FUSED PLAN=false / native_router_topk_logits + resident_plan"
                                : "unfused oracle: native_router_topk_logits + resident_plan");
                        std::fprintf(stderr, "[strata] STRATA_AR_ROUTER_EXACT=%d (%s)\n", ar_router_exact, desc);
                        return true;
                    }();
                    (void) ar_router_logged;
                }
                bool router_fused_done = false;
                if (NE == 256 && K == 8 && N == 2048 && (n == 1 || (n >= 5 && n <= 8)) &&
                    router_gemv_and_plan_256x8_enabled()) {
                    const bool want_plan = ar_want_fused_plan;
                    const uint16_t* w_aux_ptr = (w_sgi != nullptr && w_sgi->kind == WeightKind::Bf16InF32 && w_sgi->data != nullptr)
                                                    ? (const uint16_t*) w_sgi->data
                                                    : nullptr;
                    int32_t* pl_slot = plan_ + (size_t) grp * (size_t) (plan_i32_ + 16);
                    uint32_t* rf_ctr = reinterpret_cast<uint32_t*>(pl_slot + plan_i32_);
                    router_fused_done = router_gemv_and_plan_256x8(
                        mixed_ + tb * N, N, (const uint16_t*) w_router->data, logits_ + tb * NE, NE,
                        w_aux_ptr, w_aux_ptr ? (sh_g_ + tb) : nullptr, 1,
                        ids_ + tb * K, w_ + tb * K, n, want_plan,
                        want_plan ? (hits_.d_res + l * g.n_expert) : nullptr,
                        hits_.cache_base, slot_off_d_, (long long) hits_.blob,
                        pl_slot, (long long) max_t_ * K, m_plan_err_, rf_ctr, cs);
                    if (router_fused_done) {
                        sg_ready = (w_aux_ptr != nullptr);
                        plan_fused = want_plan;
                    }
                }
#if defined(STRATA_Q4_LITE) && defined(STRATA_Q4_SM120_FILL)
                // STRATA_ROUTER_FUSE: product, top-8 and plan in one launch, 1..32 tokens (the gate row only where the present path takes it too)
                if (!router_fused_done && ar_want_fused_plan && NE == 256 && K == 8 && N == 2048 && n <= 32 && router_fuse_on() && n >= [] { static const int m = [] { const char* e = std::getenv("STRATA_ROUTER_FUSE_MIN"); return e != nullptr ? std::atoi(e) : 17; }(); return m; }() &&
                    (n <= 8 || strata::core::kqp_cuda_active() || strata::core::kqp_parallel_exact())) {
                    const bool aux = n <= 8 && w_sgi != nullptr && w_sgi->kind == WeightKind::Bf16InF32 && w_sgi->data != nullptr;
                    int32_t* const pl_slot = plan_ + (size_t) grp * (size_t) (plan_i32_ + 16);
                    if (router_fuse(mixed_ + tb * N, N, (const uint16_t*) w_router->data, logits_ + tb * NE, NE, aux ? (const uint16_t*) w_sgi->data : nullptr,
                                    aux ? sh_g_ + tb : nullptr, ids_ + tb * K, w_ + tb * K, n, hits_.d_res + l * g.n_expert, hits_.cache_base, slot_off_d_,
                                    (long long) hits_.blob, pl_slot, (long long) max_t_ * K, m_plan_err_, reinterpret_cast<uint32_t*>(pl_slot + plan_i32_), cs)) {
                        strata::core::sm120_fill::hit(strata::core::sm120_fill::kRouterFuse);
                        router_fused_done = plan_fused = true;
                        sg_ready = aux;
                    }
                }
#endif
                if (!router_fused_done) {
#endif
                if (w_sgi != nullptr && w_sgi->kind == WeightKind::Bf16InF32 && w_sgi->data != nullptr) {
                    sg_ready = bf16_gemv_fp32_mmvf_multi_aux(mixed_ + tb * N, N, (const uint16_t*) w_router->data,
                                                             logits_ + tb * NE, NE, N, NE, n,
                                                             (const uint16_t*) w_sgi->data, sh_g_ + tb, 1, cs);
                    if (sg_ready && wide_lfuse && n > 8) {
                        strata::core::wide_lfuse_16_log_once(strata::kernels::kVerifyMaxT, true, sh_w64_min_t, fuse_hits_on());
                        strata::dispatch::Stats::get().note("wide_lfuse_16_gate");
                    }
                }
                if (!sg_ready)
                bf16_gemv_fp32_mmvf_multi(mixed_ + tb * N, N, (const uint16_t*) w_router->data, logits_ + tb * NE, NE, N,
                                          NE, n, cs);
#ifdef STRATA_Q4_OPT
                if (NE == 256) {   // qwen4-opt: top-8 on the logits; with every expert resident the plan rides in the same launch
                    static const bool route_w64_on = [] {
                        const char* v = std::getenv("STRATA_ROUTE_W64");
                        return v == nullptr || v[0] == '\0' || v[0] != '0';
                    }();
#if defined(STRATA_USE_HIP)
                    const int route_plan_max_n = (strata::kernels::kVerifyMaxT >= 16 && route_w64_on)
                                                     ? std::min<int>((int) strata::kernels::kVerifyMaxT, 64)
                                                     : 8;
#else
                    const int route_plan_max_n = (strata::kernels::kVerifyMaxT >= 16 && route_w64_on)
                                                     ? (int) strata::kernels::kVerifyMaxT
                                                     : 8;
#endif
                    if (ar_want_fused_plan && K == 8 && n <= route_plan_max_n) {
                        route_and_plan_256x8(logits_ + tb * NE, ids_ + tb * K, w_ + tb * K, n,
                                             hits_.d_res + l * g.n_expert, hits_.cache_base, slot_off_d_,
                                             (long long) hits_.blob, plan_ + (size_t) grp * (size_t) (plan_i32_ + 16),
                                             (long long) max_t_ * K, cs, m_plan_err_);
                        plan_fused = true;
                    } else {
                        native_router_topk_logits(logits_ + tb * NE, ids_ + tb * K, w_ + tb * K, n, cs);
                    }
                } else
#endif
                native_router_top10_multi(logits_ + tb * NE, ids_ + tb * K, w_ + tb * K, n, cs);
#ifdef STRATA_Q4_OPT
                }
#endif
            } catch (const std::exception& e) { err = "verify router: " + std::string(e.what()); return false; }
        } else if (dec_batch && route_window_on()) {
            // a router the native one does not take (it is 512 x 10 only: the Coder's 256 experts) for the whole
            // window in one multi-column BF16 projection and one top-k, bitwise the per-token calls
            // (route_window_parity).  gfx906: ~3 ms of a ~55 ms verify window on 2x MI50; gfx1201 (R9700, Coder
            // IQ1_M, --spec 4): the routing 3.34 -> 1.39 ms a window, decode +9%.  STRATA_ROUTE_PER_TOKEN=1 or
            // STRATA_ROUTE_WIN=0: the per-token calls.
            if (scratch_ss.meta_only) { err = "verify: moe_route_window cannot run on a metadata-only session"; return false; }
            if (!moe_route_window(wt, g, l, K, scratch_ss.moe, mixed_ + tb * N, logits_ + tb * NE, ids_ + tb * K, w_ + tb * K, n,
                                  cs, err))
                return false;
        } else {
        if (scratch_ss.meta_only) { err = "verify: moe_route cannot run on a metadata-only session"; return false; }
        for (int t = tb; t < te; ++t) {
            MoEBuffers mb = scratch_ss.moe;
            mb.logits = logits_ + t * NE; mb.ids = ids_ + t * K; mb.weights = w_ + t * K;
            if (!moe_route(wt, g, l, K, mb, mixed_ + t * N, cs, err, nullptr)) return false;
        }
        }
        stamp(l, 33, grp);   // the routing (projection + top-k) done; what follows in 17 is the plan / doorbell
        strata::dispatch::notef("router layer: batched native router=%ld, shared-expert gate in the router launch=%ld, route_prior=%ld", (long) (dec_batch && n > 1 && w_router != nullptr && native_router_enabled() && NE == 512 && K == 10), (long) sg_ready, (long) (g_route_prior() > 0.0f));
        // STRATA_ROUTE_PRIOR=lambda (changes the output): the top-10 picked again with a logit bonus for the resident
        // experts; the weights stay the router's (route_prior.cu).  g_route_prior() above: off unless STRATA_ROUTE_PRIOR is set
        // (measured on an RTX 3060 12 GB at 2.0: story +37.6%, code +35.2%; on an RTX PRO 5000 72 GB -1.9% / -0.5%, on 2x RTX A4000
        // -4.2% / +11.0%, so it only helps a card that streams most experts).
        const float route_prior = g_route_prior();
        if (route_prior > 0.0f && NE == 512 && K == 10 && hits_.d_res != nullptr)
            route_prior_top10(logits_ + tb * NE, hits_.d_res + l * g.n_expert, route_prior, ids_ + tb * K, w_ + tb * K, n, cs);
        if (route_resident_cfg().margin > 0.0f && NE == 512 && K == 10 && hits_.d_res != nullptr) {
            // STRATA_ROUTE_RESIDENT: after the router, before the plan/doorbell read ids_/w_ (opt-in, changes the output)
            try {
                native_route_resident(logits_ + tb * NE, ids_ + tb * K, w_ + tb * K, hits_.d_res + l * g.n_expert, n,
                                      route_resident_cfg().margin, route_resident_cfg().lo, route_resident_cfg().hi,
                                      rr_stats_ != nullptr ? rr_stats_ + (n <= 8 ? 4 : 0) : nullptr, cs);
            } catch (const std::exception& e) { err = "verify route-resident: " + std::string(e.what()); return false; }
        }
        if (rs_on_ && G == 1 && n <= 16 && T <= 16)
            strata::kernels::route_marginal_stats(ids_ + tb * K, n, (int) K, rs_dev_ + ((size_t) T * (size_t) g.n_layers + (size_t) l) * 16, cs);
        if (tail_renorm_env && !layer_ar_here && !batch_rec_ && remote_opt_ == nullptr && hits_.d_res != nullptr &&
            strata::core::tail_skip_rank() > 0) {
            route_tail_renorm(ids_ + tb * K, w_ + tb * K, hits_.d_res + l * g.n_expert, n, (int) K, (int) g.n_expert,
                              strata::core::tail_skip_rank(), cs);
        }
        if (layer_ar_here) {
#if defined(STRATA_Q4_LITE) && !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL)
            if (tp2_on()) {
                resident_hits_plan(ids_ + tb * K, n * (int) K, (int) K, hits_.d_res + l * g.n_expert, (int) g.n_expert,
                                   hits_.cache_base, slot_off_d_, (long long) hits_.blob,
                                   plan_ + (size_t) grp * (size_t) (plan_i32_ + 16), (long long) max_t_ * K, cs);
            } else
#endif
            {
#ifdef STRATA_Q4_OPT
            if (!plan_fused)
#endif
            resident_plan(ids_ + tb * K, n * (int) K, (int) K, hits_.d_res + l * g.n_expert, (int) g.n_expert,
                          hits_.cache_base, slot_off_d_, (long long) hits_.blob,
                          plan_ + (size_t) grp * (size_t) (plan_i32_ + 16), (long long) max_t_ * K, nullptr, 0, cs, m_plan_err_);
            }
        } else {
            const uint32_t ring = layer_ar_active
                ? layer_ar_.ring_for(l, grp, G)
#ifdef STRATA_WITH_LOOP
                : (uint32_t) ((int64_t) sidx * G + grp + 1);
#else
                : (uint32_t) ((l - lb_) * G + grp + 1);
#endif
            const int32_t* layer_res = hits_.d_res != nullptr ? (hits_.d_res + l * g.n_expert) : nullptr;
#if defined(STRATA_Q4_LITE) && !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL)
            if (tp2_on() && tp2_combined_d_res_ != nullptr) layer_res = tp2_combined_d_res_ + l * g.n_expert;
#endif
#ifdef STRATA_WITH_LOOP
            layer_res = doorbell_res_ptr(layer_res, loop_on, pass, fetch_admit_active_);
#endif
            if (dev_hits)
                resident_hits_plan(ids_ + tb * K, n * (int) K, (int) K, hits_.d_res + l * g.n_expert, (int) g.n_expert,
                                   hits_.cache_base, slot_off_d_, (long long) hits_.blob,
                                   plan_ + (size_t) grp * (size_t) (plan_i32_ + 16), (long long) max_t_ * K, cs);
            else if (dev_pcie) {
                resident_plan_pcie(ids_ + tb * K, n * (int) K, (int) K, hits_.d_res + l * g.n_expert, (int) g.n_expert,
                                   hits_.cache_base, slot_off_d_, (long long) hits_.blob,
                                   d_host_alias_ + (size_t) l * (size_t) g.n_expert, dev_pcie_max_m,
                                   plan_ + (size_t) grp * (size_t) (plan_i32_ + 16), (long long) max_t_ * K, dst2_off_,
                                   skip_ + grp, ring, m_dev_skip_ + (ring - 1), cs);
            } else if (device_plan_ && layer_res != nullptr)   // E-6: every routed expert resident: this group's plan without the host
                resident_plan(ids_ + tb * K, n * (int) K, (int) K, layer_res, (int) g.n_expert,
                              hits_.cache_base, slot_off_d_, (long long) hits_.blob,
                              plan_ + (size_t) grp * (size_t) (plan_i32_ + 16), (long long) max_t_ * K, skip_ + grp,
                              ring, cs, nullptr, peer_autonomous_);
#if defined(STRATA_USE_HIP)
            if (g_doorbell_store && !dev_pcie)   // #649 A/B: the step's ring stored, not incremented over PCIe
                doorbell_publish_value(xm, ids_ + tb * K, w_ + tb * K, (int64_t) n * N, (int64_t) n * K, m_x_ + tb * N,
                                       m_ids_ + tb * K, m_w_ + tb * K, m_seq_, ring, cs);
            else
#endif
            // #578: the helper GPUs reduce with the routing weights - publish them; set_always_publish: the rows
            // whatever the device's residency table says (pipelined windows)
            if (dev_pcie) {
                doorbell_publish_skip(xm, ids_ + tb * K, (int64_t) n * N, (int64_t) n * K,
                                      m_x_ + tb * N, m_ids_ + tb * K, m_seq_, skip_ + grp, ring, cs);
            } else if (remote_opt_ || always_publish_)
                doorbell_publish(xm, ids_ + tb * K, w_ + tb * K, (int64_t) n * N, (int64_t) n * K, m_x_ + tb * N,
                                 m_ids_ + tb * K, m_w_ + tb * K, m_seq_, cs);
            else {
                doorbell_publish_res(xm, ids_ + tb * K, layer_res, (int) g.n_expert, (int64_t) n * N, (int64_t) n * K,
                                     m_x_ + tb * N, m_ids_ + tb * K, m_seq_, cs);
            }
            if (sh_fork_late) {
                note_prio_fork(cs);
                cudaEventRecord(ev_fork_, cs);
                cudaStreamWaitEvent(sh_cs_, ev_fork_, 0);
            }
        }
        stamp(l, 17, grp);
        bool qdedup = false;   // STRATA_VERIFY_QDEDUP took effect: the experts' q8_1 image of xm is already made
        if (!rsh_coop_done) {
            const WeightRef *wgi = need(v, "ffn_gate_inp_shexp.weight", err), *wsg = need(v, "ffn_gate_shexp.weight", err),
                            *wsu = need(v, "ffn_up_shexp.weight", err), *wsd = need(v, "ffn_down_shexp.weight", err);
            if (!wgi || !wsg || !wsu || !wsd) return false;
            if (!native_of(wsg, v.name("ffn_gate_shexp.weight"), err) || !native_of(wsu, v.name("ffn_up_shexp.weight"), err) ||
                !native_of(wsd, v.name("ffn_down_shexp.weight"), err))
                return false;
            NativeSharedWeights nsw;
            nsw.gate_type = wsg->native_type; nsw.gate_data = wsg->native_data;
            nsw.up_type = wsu->native_type; nsw.up_data = wsu->native_data;
            nsw.down_type = wsd->native_type; nsw.down_data = wsd->native_data;
            nsw.q8_1 = sh_fork ? sh_xq_ : xq_;
            nsw.q8_1_il = (sh_fork || !g_mmvq_il()) ? nullptr : xil_;
            // STRATA_VERIFY_QDEDUP=1 (not with the forked shared-expert stream, which quantizes into its own buffer): the
            // experts' q8_1 image of xm is made first and the shared expert's gate/up read it (quantize_q8_1_rows and
#if defined(STRATA_HAVE_Q4S)
            // native_quantize_q8_1 write the same bytes). Q4S layers consume FWHT-128 floats in nat_xr_, not nat_xq_.
            const bool is_q4s_layer =
                strata::kernels::cpu::expert_layout().native &&
                (size_t) l < strata::kernels::cpu::expert_layout().fmt.size() &&
                strata::kernels::cpu::expert_layout().fmt[(size_t) l].gu_type == strata::core::kNativeTypeQ4s &&
                strata::kernels::cpu::expert_layout().fmt[(size_t) l].d_type == strata::core::kNativeTypeQ4s;
            qdedup = g_qdedup() && !sh_fork && strata::kernels::cpu::expert_layout().native && !is_q4s_layer;
#else
            // native_quantize_q8_1 write the same bytes)
            qdedup = g_qdedup() && !sh_fork && strata::kernels::cpu::expert_layout().native;
#endif
            if (qdedup && !q8_ffn) quantize_q8_1_rows(xm, n, N, nat_xq_ + (size_t) tb * (N / 32) * 36, cs);
            // Wide-64 (T>=9) zero-copy Q8_1 reuse: when gr_read_group(1) already wrote nat_xq_ on cs before ev_fork_
            // and this layer has no Hadamard rotation (f.had_gu == false), nat_xq_ is read-only for the entire layer
            // on both sh_stream and cs (eliminates 40 redundant native_quantize_q8_1 launches per verify step!).
            const bool sh_reuse_q8 =
#if !defined(STRATA_USE_HIP) && !defined(__HIPCC__) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL)
                q8_ffn && n >= 9 && strata::kernels::cpu::expert_layout().native &&
                (size_t) l < strata::kernels::cpu::expert_layout().fmt.size() &&
                !strata::kernels::cpu::expert_layout().fmt[(size_t) l].had_gu &&
                strata::kernels::shared_expert_w64_tc_enabled();
#elif defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906)
                (strata::core::r9700_q4_active() || strata::core::kqp_amd_dec()) && q8_ffn && n >= 1 &&
                strata::kernels::cpu::expert_layout().native &&
                (size_t) l < strata::kernels::cpu::expert_layout().fmt.size() &&
                !strata::kernels::cpu::expert_layout().fmt[(size_t) l].had_gu;
#else
                false;
#endif
            // Opt-in STRATA_SH_Q8_REUSE=1 (default 0=OFF, 0-ULP, +0 MiB): reuse nat_xq_ written by gr_read_group(1)
            // before ev_fork_ across all n=1..kVerifyMaxT and both sh_fork modes without requiring #8211 w64_tc.
            const bool sh_reuse_opt =
#if !defined(STRATA_USE_HIP) && !defined(__HIPCC__) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL)
                strata::core::sh_q8_reuse_eligible(
                    g_sh_q8_reuse(), q8_ffn, strata::kernels::cpu::expert_layout().native,
                    (size_t) l < strata::kernels::cpu::expert_layout().fmt.size(),
                    ((size_t) l < strata::kernels::cpu::expert_layout().fmt.size()) &&
                        strata::kernels::cpu::expert_layout().fmt[(size_t) l].had_gu,
#if defined(STRATA_HAVE_Q4S)
                    is_q4s_layer,
#else
                    false,
#endif
                    nat_xq_ != nullptr, true);
#else
                false;
#endif
            if (sh_reuse_opt && !qdedup && !sh_reuse_q8) strata::dispatch::Stats::get().note("sh_q8_reuse");
            const bool sh_q8_ready = strata::core::sh_q8_reuse_effective(qdedup, sh_reuse_q8, sh_reuse_opt);
            if (!shared_expert_native_bf16_enabled()) {
                if (dec_batch) f32_to_bf16_bulk(mixed_ + tb * N, sh_bf16_ + tb * N, (int64_t) n * N, sh_stream);   // contiguous rows
                else for (int t = tb; t < te; ++t) f32_to_bf16_bulk(mixed_ + t * N, sh_bf16_ + t * N, N, sh_stream);
            }
#if defined(STRATA_Q4_OPT) && !defined(STRATA_USE_HIP) && !defined(__HIPCC__) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL)
#if STRATA_HAVE_EXPERT_WIDE
            if (xw_want) {
                xw_[grp].on = true;
                auto& sh = xw_[grp].sh;
                sh.gate = wsg->native_data; sh.up = wsu->native_data; sh.down = wsd->native_data;
                sh.hq = xq_; sh.out = shared_ + tb * N;
                sh.gate_row = sg_ready ? nullptr : (const uint16_t*) wgi->data;   // (the router's launch may have made the gate's value already)
                sh.x = xm; sh.gate_value = sh_g_ + tb;
                sg_gated_[grp] = true;
            } else
#endif
            if (sh9_want && sg_ready) {
                sh9_[grp] = {true, false, wsg->native_data, wsu->native_data, wsd->native_data};
                sg_gated_[grp] = true;
            } else
#endif
            try {
#if defined(STRATA_Q4_LITE) && !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL)
                const int64_t sh_ff = tp2_on() ? g.n_ff_shexp : g.n_ff;
#else
                const int64_t sh_ff = g.n_ff;
#endif
                shared_expert_multi(n, xm, sh_bf16_ + tb * N, nsw, (const uint16_t*) wgi->data, sh_gate_ + (size_t) tb * sh_ff,
                                    sh_up_ + (size_t) tb * sh_ff, sh_g_ + tb, shared_ + tb * N, N, sh_ff, sh_stream,
                                    sh_q8_ready ? (const void*) (nat_xq_ + strata::core::sh_q8_reuse_byte_offset(tb, N)) : nullptr,
#ifdef STRATA_Q4_OPT   // (lfuse_on is true for n == 1 on this shape; the gate / up pair bit stays n > 1)
#define STRATA_Q4_LFUSE_PAIR (lfuse_on(n) && n > 1 && g_lfuse_pair() ? 2 : 0)
#else
#define STRATA_Q4_LFUSE_PAIR (lfuse_on(n) && g_lfuse_pair() ? 2 : 0)
#endif
#ifdef STRATA_WITH_LOOP
                                    (sg_ready ? 1 : 0) | STRATA_Q4_LFUSE_PAIR,
                                    loop_on ? pass : -1, loop_on ? l : -1);
#else
                                    (sg_ready ? 1 : 0) | STRATA_Q4_LFUSE_PAIR);
#endif
#undef STRATA_Q4_LFUSE_PAIR
                sg_gated_[grp] = sg_ready;
            } catch (const std::exception& e) {
                err = std::string("verify shared expert: ") + e.what();
                return false;
            }
#if defined(STRATA_MOE_PROVIDER) && STRATA_MOE_PROVIDER
            if (sg_gated_[grp]
#if STRATA_HAVE_EXPERT_WIDE
                && !xw_[grp].on   // (the wide layers call the gated combine themselves)
#endif
#if defined(STRATA_Q4_LITE) && !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL)
                && !tp2_on()
#endif
            ) {
                const auto& layout = strata::kernels::cpu::expert_layout();
                const auto* fmt = layout.native && (size_t) l < layout.fmt.size() ? &layout.fmt[(size_t) l] : nullptr;
                const operations::MoEBlockDesc op{n, {(int) K, (int) N, (int) g.n_ff},
                    fmt ? (int) fmt->gu_type : -1, fmt ? (int) fmt->d_type : -1, (int) NE,
                    {true, true, nsw.gate_type, nsw.up_type, nsw.down_type}, layer_ar_here,
                    execution::NumericalContract::stock(execution::Backend::cuda, layer_ar_here)};
                const auto& prepared = moe_plan.at((int) l, grp);
                if (!moe_group[grp].begin(prepared, (int) l, grp, op, {parts_ + (size_t) tb * K * N,
                        w_ + tb * K, shared_ + tb * N, sh_g_ + tb, bo_ + tb * N, cs})) {
                    err = "verify gated combine binding mismatch, eligibility " +
                          std::to_string((int) prepared.decision.reason);
                    return false;
                }
            }
#endif
            if (sh_fork) {
                note_prio_tail(sh_cs_, -1);
                cudaEventRecord(ev_join_, sh_cs_);
            }
        }
        if (strata::kernels::cpu::expert_layout().native) {
            // APR: Hadamard-folded gate/up take H (s * x); xm itself stays as it is (the shared expert above and the
            // doorbell copy for the CPU pool, which rotates its own in native_quant_act). The q8_1 image of xm that
            // STRATA_QFUSE / STRATA_VERIFY_QDEDUP may already have written is of the unrotated input, so a folded layer
            // always rewrites it from the rotated rows (same stream, after the shared expert has read it).
            const auto& f = strata::kernels::cpu::expert_layout().fmt[(size_t) l];
#if defined(STRATA_HAVE_Q4S)
            if (f.gu_type == strata::core::kNativeTypeQ4s && f.d_type == strata::core::kNativeTypeQ4s) {
                strata::kernels::q4s_fwht128(xm, nat_xr_ + (size_t) tb * N, n, (int) N, cs);
            } else if (f.had_gu) {   // nat_xr_ exists: init carved it because this layer is folded (had_gu_any)
#else
            if (f.had_gu) {   // nat_xr_ exists: init carved it because this layer is folded (had_gu_any)
#endif
                hadamard_rows(xm, nat_xr_ + (size_t) tb * N, n, N, f.had_block, had_sx_, cs);
                quantize_q8_1_rows(nat_xr_ + (size_t) tb * N, n, N, nat_xq_ + (size_t) tb * (N / 32) * 36, cs);
            } else if (!qdedup && !q8_ffn) {
                quantize_q8_1_rows(xm, n, N, nat_xq_ + (size_t) tb * (N / 32) * 36, cs);
            }
        } else
            quantize_q8_0_scaled(xm, hit_xq_ + (size_t) tb * (N / 32) * 34, hit_xs_ + (size_t) tb * (N / 32), (int64_t) n * N, cs);
        stamp(l, 18, grp);
        return true;
    };

    // ---------------------------------------------------------------- post(l, group): experts, combine
    static const bool fuse_head_gr_env = [] {
        const char* e = std::getenv("STRATA_FUSE_HEAD_GR");
        return e && e[0] == '1';
    }();
#ifdef STRATA_WITH_LOOP
    const bool fuse_head_gr = !loop_on && fuse_head_gr_env && (le_ == g.n_layers) && (head_ != nullptr && head_->loaded()) &&
#if defined(STRATA_Q4_LITE) && !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL)
                              tp2_rank_ != 1 &&
#endif
#else
    const bool fuse_head_gr = fuse_head_gr_env && (le_ == g.n_layers) && (head_ != nullptr && head_->loaded()) &&
#endif
                              !cvec().covers(g.n_layers - 1);
#ifdef STRATA_WITH_LOOP
    auto post = [&](size_t sidx, int grp) -> bool {
        const LoopStep& stp = loop_plan[sidx];
        const int64_t l = stp.layer;
        const int pass = stp.pass;
#else
    auto post = [&](int64_t l, int grp) -> bool {
#endif
        const bool layer_ar_here = layer_ar_.resident(ar_on(), l);
        PdlScope pdl_layer(strata::core::layer_ar_pdl_for_layer(pdl_on, layer_ar_pdl_env_on_, pdl_supported(), G,
                                                                layer_ar_, l));
        const int tb = tb_[grp], te = te_[grp], n = te - tb;
        const uint32_t ring = layer_ar_active
            ? layer_ar_.ring_for(l, grp, G)
#ifdef STRATA_WITH_LOOP
            : (uint32_t) ((int64_t) sidx * G + grp + 1);
#else
            : (uint32_t) ((l - lb_) * G + grp + 1);
#endif
        const int64_t cap = (int64_t) n * K, capx = (int64_t) max_t_ * K;
        int32_t* pl = plan_ + (size_t) grp * (size_t) (plan_i32_ + 16);
        const int32_t* p_counts = pl;
        const int32_t* p_start = pl + 4;
        const int32_t* p_dst = p_start + capx + 1;
        const int32_t* p_tok = p_dst + capx;
        const int64_t ptr_off = ((4 + (capx + 1) + 2 * capx) + 1) & ~1ll;
        const unsigned long long* p_ptr = (const unsigned long long*) (pl + ptr_off);
        const unsigned long long* p_ptr2 = p_ptr + capx;
        const int32_t* p_start2 = pl + ptr_off + 4 * capx;
        float* hit_out = hit_out_ + (size_t) tb * K * N;
        float* parts_out = parts_ + (size_t) tb * K * N;
        const auto& lay = strata::kernels::cpu::expert_layout();
        // plan v0.3 P6: the VRAM groups now; the PCIe groups once the copy engine has landed them in staging.
        // `gy`: the native launch's groups side by side (0: cap, one block row per possible group).
        // `vram`: the groups point into this GPU's expert slots - a layer STRATA_EXPERT_NIBBLE converted holds its
        // gate/up there as 4-bit codes (expert_nibble.hpp); the PCIe share's blobs (host memory, staging) never do.
#if defined(STRATA_MOE_PROVIDER) && STRATA_MOE_PROVIDER
        bool routed_ok = true;
#endif
        auto grouped = [&](const unsigned long long* gp, const int32_t* gs, const int32_t* gn, int64_t gy, float* dst_buf,
                           bool vram) {
            if (lay.native) {
                auto launch_native = [&](const NativeExpertLayout& L) {
                    const auto* x = nat_xq_ + (size_t) tb * (N / 32) * 36;
#if defined(STRATA_MOE_PROVIDER) && STRATA_MOE_PROVIDER
                    const auto& block = moe_plan.at((int) l, grp);
                    const auto& op = block.op;
                    const auto& route = vram ? block.resident_route : block.staged_route;
                    if (route.direct()) {
                        const bool bound = op.all_resident == layer_ar_here && op.rows == n && op.geometry.routes == K;
                        if (!bound || !cuda_provider::launch_routed(route, L, gp, gs, gn, p_dst, p_tok, cap, cap,
                                                                 x, hit_scratch_, dst_buf, cs, gy)) {
                            routed_ok = false;
                            return;
                        }
                        return;
                    }
#endif
                    native_expert_grouped(L, gp, gs, gn, p_dst, p_tok, cap, cap, x, hit_scratch_, dst_buf, cs, gy);
                };
#if defined(STRATA_HAVE_Q4S)
                const auto& f = lay.fmt[(size_t) l];
                if (f.gu_type == strata::core::kNativeTypeQ4s && f.d_type == strata::core::kNativeTypeQ4s) {
                    strata::kernels::q4s_expert_grouped(gp, gs, gn, p_dst, p_tok, cap, cap,
                                                        nat_xr_ + (size_t) tb * N, hit_scratch_, dst_buf,
                                                        (int) f.n_embd, (int) f.n_ff, cs, gy);
                } else {
                    // the layer's GGUF formats (i-quant gate/up, Q2_0 / IQ4_NL down)
#if STRATA_EXPERT_NIBBLE_BUILT
                    NativeExpertLayout L = vram && strata::core::nibble::layer(l).on
                                               ? native_expert_layout_nib(f.gu_type, f.d_type, f.n_embd, f.n_ff)
                                               : native_expert_layout(f.gu_type, f.d_type, f.n_embd, f.n_ff);
#else
                    (void) vram;
                    NativeExpertLayout L = native_expert_layout(f.gu_type, f.d_type, f.n_embd, f.n_ff);
#endif
                    if (f.had_d) { L.had_block = f.had_block; L.d_signs = had_sh_; }   // APR: h is rotated in there
                    launch_native(L);
                }
#else
                // the layer's GGUF formats (i-quant gate/up, Q2_0 / IQ4_NL down)
                const auto& f = lay.fmt[(size_t) l];
#if STRATA_EXPERT_NIBBLE_BUILT
                NativeExpertLayout L = vram && strata::core::nibble::layer(l).on
                                           ? native_expert_layout_nib(f.gu_type, f.d_type, f.n_embd, f.n_ff)
                                           : native_expert_layout(f.gu_type, f.d_type, f.n_embd, f.n_ff);
#else
                (void) vram;
                NativeExpertLayout L = native_expert_layout(f.gu_type, f.d_type, f.n_embd, f.n_ff);
#endif
                if (f.had_d) { L.had_block = f.had_block; L.d_signs = had_sh_; }   // APR: h is rotated in there
                launch_native(L);
#endif
            } else {
                moe_grouped_s2_window(gp, gs, gn, p_dst, p_tok, cap, cap, hit_xq_ + (size_t) tb * (N / 32) * 34,
                                      hit_xs_ + (size_t) tb * (N / 32), hit_scratch_, dst_buf, cs, n);   // (a group holds <= n entries)
            }
        };
        bool hits_in_combine = false;
        if (layer_ar_here) {
            strata::dispatch::note(ar_on()
                ? "experts layer: all-resident device plan, grouped experts straight into the parts (no doorbell, no CPU rows)"
                : "experts layer: per-layer all-resident device plan, grouped experts straight into the parts (no doorbell, no CPU rows)");
            stamp(l, 19, grp);
#if STRATA_HAVE_EXPERT_WIDE
            if (xw_[grp].on) {
                strata::dispatch::note("experts layer: STRATA_EXPERT_WIDE");
                strata::core::sm120_fill::hit(strata::core::sm120_fill::kExpertWide);
                const auto& f = lay.fmt[(size_t) l];
                if (!strata::kernels::expert_wide_launch(native_expert_layout(f.gu_type, f.d_type, f.n_embd, f.n_ff), p_ptr, p_start, p_counts, p_dst, p_tok, n,
                                                         nat_xq_ + (size_t) tb * (N / 32) * 36, hit_scratch_, parts_out, xw_[grp].sh, cs)) {
                    err = "verify: expert_wide declined a layer it had taken";
                    return false;
                }
            } else
#endif
#if defined(STRATA_Q4_OPT) && !defined(STRATA_USE_HIP) && !defined(__HIPCC__) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL)
            if (sh9_[grp].active) {
                bool sh9_ran = false;
                if (lay.native) {
                    const auto& f = lay.fmt[(size_t) l];
                    NativeExpertLayout L = native_expert_layout(f.gu_type, f.d_type, f.n_embd, f.n_ff);
                    sh9_ran = native_expert_grouped_sh9(L, p_ptr, p_start, p_counts, p_dst, p_tok, cap, cap,
                                                        nat_xq_ + (size_t) tb * (N / 32) * 36, hit_scratch_, parts_out,
                                                        sh9_[grp].gate, sh9_[grp].up, sh9_[grp].down,
                                                        xq_, shared_ + tb * N, n, cs);
                }
                if (!sh9_ran) {
                    err = "verify: 9th-route shared expert launch declined after skipping shared_expert_multi";
                    return false;
                }
            } else
#endif
            {   // braces: on CUDA q4_lite this block is the body of the sh9 `else` above (the base had one statement there)
                bool ac_ran = false;
#if defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906)
                if (moe_ac_done_[grp] && lay.native) {
                    const auto& f = lay.fmt[(size_t) l];
                    NativeExpertLayout L = native_expert_layout(f.gu_type, f.d_type, f.n_embd, f.n_ff);
                    ac_ran = native_expert_grouped_atomic_r97(L, p_ptr, p_start, p_counts, p_dst, p_tok, w_ + tb * K,
                                                              cap, cap, nat_xq_ + (size_t) tb * (N / 32) * 36,
                                                              hit_scratch_, bo_ + tb * N, cs);
                    if (!ac_ran) { err = "verify: moe_ac_done refused"; return false; }
                }
#endif
                if (!ac_ran) grouped(p_ptr, p_start, p_counts, 0,
#if defined(STRATA_Q4_LITE) && !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL)
                                     tp2_on() ? hit_out : parts_out,
#else
                                     parts_out,
#endif
                                     true);
            }
            stamp(l, 20, grp);
        } else if (dev_hits) {
            strata::dispatch::note("experts layer: partial residency, device_hits_plan (--pcie-frac 0: no flagA/flagB spins, no PCIe staging)");
            stamp(l, 19, grp);
            grouped(p_ptr, p_start, p_counts, 0, hit_out, true);
            stamp(l, 20, grp);
            if (!l2pf.empty() && l + 1 < le_ && l2pf[(size_t) (l + 1)].n > 0 && sh_stream_on() && sh_cs_ != nullptr &&
                ev_fork_ != nullptr && ev_join_ != nullptr) {
                note_prio_fork(cs);
                cudaEventRecord(ev_fork_, cs);
                cudaStreamWaitEvent(sh_cs_, ev_fork_, 0);
                strata::kernels::l2_prefetch_ranges(l2pf[(size_t) (l + 1)], sh_cs_);
                note_prio_tail(sh_cs_, -1);
                cudaEventRecord(ev_join_, sh_cs_);
            }
            const bool fuse_rows = fuse_rows_on() && !prof_on_ && !remote_opt_ && dec_batch && m_bal_ == nullptr;
            const bool combine_hits_ok = !prof_on_ && !remote_opt_ && !sg_gated_[grp] && dec_batch && n > 1 &&
                                         native_moe_combine_enabled() && (((uintptr_t) hit_out) & 15u) == 0;
            const bool zc_here = zero_copy_combine_on() && combine_hits_ok && m_ymiss_ != nullptr && !fuse_rows &&
                                 native_moe_combine_hits_supported(m_ymiss_ + (size_t) tb * K * N, shared_ + tb * N, bo_ + tb * N, N, K, n);
            hits_in_combine = zc_here ||
                              (fuse_hits_on() && combine_hits_ok && n <= lfuse_max_n &&
                               native_moe_combine_hits_supported(parts_ + (size_t) tb * K * N, shared_ + tb * N, bo_ + tb * N, N, K, n));
            if (!fuse_rows) wait_flag_ge(m_flag_, ring, cs);
            stamp(l, 23, grp);
            if (zc_here) {
                // zero-copy combine: combine_k10_vec4_hits reads CPU misses directly from m_ymiss_ and GPU hits from hit_out
            } else if (fuse_rows)
                copy_rows_from_mapped_after(m_flag_, ring, parts_out, m_ymiss_ + (size_t) tb * K * N, (int64_t) n * K, N,
                                            p_dst, p_counts + 1, cs);
            else if (dec_batch)
                copy_rows_from_mapped(parts_out, m_ymiss_ + (size_t) tb * K * N, (int64_t) n * K, N,
                                      p_dst, p_counts + 1, cs);
            else
                copy_from_mapped(parts_out, m_ymiss_ + (size_t) tb * K * N, (int64_t) n * K * N, cs);
            strata::dispatch::notef("experts layer: cpu rows via %ld (1 = fused wait+copy, 0 = wait then copy), hits in combine=%ld, zero copy=%ld", (long) fuse_rows, (long) hits_in_combine, (long) zc_here);
#if defined(STRATA_Q4_LITE) && !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL)
            if (!tp2_on()) {
                if (!hits_in_combine) moe_hit_add(parts_out, hit_out, p_dst, p_counts + 1, cap, N, cs);
                if (zc_here) parts_out = m_ymiss_ + (size_t) tb * K * N;
            } else if (zc_here) {
                parts_out = m_ymiss_ + (size_t) tb * K * N;
            }
#else
            if (!hits_in_combine) moe_hit_add(parts_out, hit_out, p_dst, p_counts + 1, cap, N, cs);
            if (zc_here) parts_out = m_ymiss_ + (size_t) tb * K * N;
#endif
        } else {
            const bool use_skip = device_plan_ || dev_pcie;
            if (dev_pcie)
                strata::dispatch::notef("experts layer: partial residency, device_pcie_fill=1 (max_m=%ld, pcie_mode=%ld)", (long) dev_pcie_max_m, (long) sink_.pcie_mode);
            else
                strata::dispatch::notef("experts layer: partial residency, plan from %ld (1 = device plan, 0 = host pool), pcie_mode=%ld, remote_opt=%ld", (long) device_plan_, (long) sink_.pcie_mode, (long) (remote_opt_ != nullptr));
            if (use_skip) {   // E-6 / device PCIe fill: skipped when the device planned this group
                wait_flag_ge_or(m_flagA_, ring, skip_ + grp, cs);
                copy_i32_from_mapped_unless(pl, m_plan_ + (size_t) grp * (size_t) plan_i32_, plan_i32_, skip_ + grp, ring, cs);
            } else {
                if (fuse_wait_on() && !prof_on_ && m_bal_ == nullptr) {   // 143-amdk: one launch for the wait and the copy
                    wait_copy_i32_from_mapped(m_flagA_, ring, pl, m_plan_ + (size_t) grp * (size_t) plan_i32_, plan_i32_, cs);
                } else {
                if (m_bal_ != nullptr)   // set_pcie_balance: the GPU's share starts as the plan arrives
#ifdef STRATA_WITH_LOOP
                    wait_flag_ge_stamped(m_flagA_, ring, nullptr, m_bal_ + ((int64_t) sidx * 2 + grp) * 4, cs);
#else
                    wait_flag_ge_stamped(m_flagA_, ring, nullptr, m_bal_ + ((l - lb_) * 2 + grp) * 4, cs);
#endif
                else
                    wait_flag_ge(m_flagA_, ring, cs);              // the pool published this group's GPU plan
                copy_i32_from_mapped(pl, m_plan_ + (size_t) grp * (size_t) plan_i32_, plan_i32_, cs);
                }
            }
            // STRATA_PCIE_SIDE=1: the PCIe share (disjoint entries and hit_out rows after the VRAM ones)
            // runs on pc_cs_ beside the hit experts instead of serially after them; cs joins before combine.
            const bool pc_side = pc_cs_ != nullptr && !pcie_fetch_ov && !prof_on_ && !device_plan_ && !use_skip && m_bal_ == nullptr && !remote_opt_;
            auto pcie_share = [&] {
                if (use_skip) wait_flag_ge_or(m_flagB_, ring, skip_ + grp, cs);
                else if (m_bal_ != nullptr)   // set_pcie_balance: the PCIe part starts
#ifdef STRATA_WITH_LOOP
                    wait_flag_ge_stamped(m_flagB_, ring, m_bal_ + ((int64_t) sidx * 2 + grp) * 4 + 1, nullptr, cs);
#else
                    wait_flag_ge_stamped(m_flagB_, ring, m_bal_ + ((l - lb_) * 2 + grp) * 4 + 1, nullptr, cs);
#endif
                else wait_flag_ge(m_flagB_, ring, cs);                 // the PCIe share is in staging (DMA) or mapped
                if (sink_.pcie_mode == 2) {                            // stage it with a copy kernel, then point at staging
                    const int64_t per = G == 2 ? staging_blobs_ / 2 : staging_blobs_;
                    uint8_t* stage = staging_ + (size_t) (grp * per) * lay.max_blob;
                    const unsigned long long* p_dst2 = (const unsigned long long*) (pl + dst2_off_);   // STRATA_ADAPT_FETCH
                    fetch_blobs(p_ptr2, p_counts + 2, stage, (int64_t) lay.blob_bytes(l), (int) per, cs, p_dst2);
                    rebase_ptrs((unsigned long long*) p_ptr2, p_counts + 2, stage, (int64_t) lay.blob_bytes(l), cs, p_dst2);
                }
                stamp(l, 21, grp);
                // the PCIe share is pcie_frac of the misses: a few groups when the cache is cold, usually none (always none at
                // pcie_frac 0), so its launch is kPcieGroupRows block rows striding over the groups, not cap of them
                grouped(p_ptr2, p_start2, p_counts + 2, kPcieGroupRows, hit_out, false);
                stamp(l, 22, grp);
            };
            if (pcie_fetch_ov) {
                stamp(l, 19, grp);
                strata::dispatch::notef("experts layer: pcie_fetch_overlap=1 ctas=%ld", (long) pcie_fetch_ctas);
                const int64_t per = G == 2 ? staging_blobs_ / 2 : staging_blobs_;
                uint8_t* stage = staging_ + (size_t) (grp * per) * lay.max_blob;
                const unsigned long long* p_dst2 = (const unsigned long long*) (pl + dst2_off_);   // STRATA_ADAPT_FETCH
                note_prio_fork(cs);
                if (cudaEventRecord(pcie_fork_, cs) != cudaSuccess ||
                    cudaStreamWaitEvent(pcie_cs_, pcie_fork_, 0) != cudaSuccess) {
                    err = "verify: PCIe fetch overlap branch could not fork";
                    return false;
                }
                fetch_blobs(p_ptr2, p_counts + 2, stage, (int64_t) lay.blob_bytes(l), (int) per, pcie_cs_, p_dst2,
                            pcie_fetch_ctas);
                rebase_ptrs((unsigned long long*) p_ptr2, p_counts + 2, stage, (int64_t) lay.blob_bytes(l), pcie_cs_,
                            p_dst2);
                note_prio_tail(pcie_cs_, 1);
                if (cudaEventRecord(pcie_join_, pcie_cs_) != cudaSuccess) {
                    err = "verify: PCIe fetch overlap branch could not join";
                    return false;
                }
                grouped(p_ptr, p_start, p_counts, 0, hit_out, true);
                stamp(l, 20, grp);
                // Under pcie_mode == 2 (no copy-engine DMA; m_bal_ == nullptr), flagB carries no additional data
                // beyond flagA (and under device PCIe fill fast path, resident_plan_pcie already populated p_ptr2/p_dst2/p_counts[2]
                // directly in GPU memory); joining pcie_join_ synchronizes both fetch_blobs writes and rebased p_ptr2.
                if (cudaStreamWaitEvent(cs, pcie_join_, 0) != cudaSuccess) {
                    err = "verify: main stream could not join PCIe fetch overlap branch";
                    return false;
                }
                stamp(l, 21, grp);
                grouped(p_ptr2, p_start2, p_counts + 2, kPcieGroupRows, hit_out, false);
                stamp(l, 22, grp);
            } else {
                if (pc_side) {
                    const cudaStream_t cs_main = cs;
                    cudaEventRecord(ev_pc_fork_, cs);
                    cudaStreamWaitEvent(pc_cs_, ev_pc_fork_, 0);
                    cs = pc_cs_;   // grouped() and the waits launch on cs
                    pcie_share();
                    cs = cs_main;
                    cudaEventRecord(ev_pc_join_, pc_cs_);
                }
                stamp(l, 19, grp);
                grouped(p_ptr, p_start, p_counts, 0, hit_out, true);
                stamp(l, 20, grp);
                if (!pc_side) pcie_share();
            }
            if (!l2pf.empty() && !use_skip && l + 1 < le_ && l2pf[(size_t) (l + 1)].n > 0 && sh_stream_on() && sh_cs_ != nullptr &&
                ev_fork_ != nullptr && ev_join_ != nullptr) {
                // BW-5: the wait for the CPU's rows starts here: pull the next layer's dense weights into L2 meanwhile (the join
                // below the CPU rows is the one the shared expert's fork already uses)
                note_prio_fork(cs);
                cudaEventRecord(ev_fork_, cs);
                cudaStreamWaitEvent(sh_cs_, ev_fork_, 0);
                strata::kernels::l2_prefetch_ranges(l2pf[(size_t) (l + 1)], sh_cs_);
                note_prio_tail(sh_cs_, -1);
                cudaEventRecord(ev_join_, sh_cs_);
            }
            // 143-amdk: the add of the GPU's hit rows is done by the combine that follows (one launch fewer)
            const bool fuse_rows = fuse_rows_on() && !prof_on_ && !remote_opt_ && dec_batch && m_bal_ == nullptr;   // 143-amdk
            const bool combine_hits_ok = !prof_on_ && !remote_opt_ && !sg_gated_[grp] && dec_batch && n > 1 &&
                                         native_moe_combine_enabled() && (((uintptr_t) hit_out) & 15u) == 0;
            const bool zc_here = zero_copy_combine_on() && combine_hits_ok && m_ymiss_ != nullptr &&
                                 !(use_skip && !peer_autonomous_) && !fuse_rows &&
                                 native_moe_combine_hits_supported(m_ymiss_ + (size_t) tb * K * N, shared_ + tb * N, bo_ + tb * N, N, K, n);
            hits_in_combine = zc_here ||
                              (fuse_hits_on() && combine_hits_ok && n <= lfuse_max_n &&
                               native_moe_combine_hits_supported(parts_ + (size_t) tb * K * N, shared_ + tb * N, bo_ + tb * N, N, K, n));
            if (use_skip && !peer_autonomous_) {   // no CPU share when the device planned the group: its rows are zeros
                wait_flag_ge_or(m_flag_, ring, skip_ + grp, cs);
                copy_or_zero_from_mapped(parts_out, m_ymiss_ + (size_t) tb * K * N, (long long) n * K * N,
                                         skip_ + grp, ring, cs);
            } else {
                if (!fuse_rows) {
                    if (m_bal_ != nullptr)   // set_pcie_balance: ... and ends as it waits for the CPU's rows
#ifdef STRATA_WITH_LOOP
                        wait_flag_ge_stamped(m_flag_, ring, m_bal_ + ((int64_t) sidx * 2 + grp) * 4 + 2, nullptr, cs);
#else
                        wait_flag_ge_stamped(m_flag_, ring, m_bal_ + ((l - lb_) * 2 + grp) * 4 + 2, nullptr, cs);
#endif
                    else
                        wait_flag_ge(m_flag_, ring, cs);           // the CPU's share is in the mapped rows
                }
                stamp(l, 23, grp);
                if (zc_here) {
                    // zero-copy combine: combine_k10_vec4_hits reads CPU misses directly from m_ymiss_ and GPU hits from hit_out
                } else if (remote_opt_)   // #578: the helper's rows come back reduced; skip them as well
                    remote_opt_->copy_rows(parts_out, m_ymiss_ + (size_t) tb * K * N, tb, n, p_dst, p_counts + 1, cs);
                else if (fuse_rows)   // the wait folded into the copy's blocks
                    copy_rows_from_mapped_after(m_flag_, ring, parts_out, m_ymiss_ + (size_t) tb * K * N, (int64_t) n * K, N,
                                                p_dst, p_counts + 1, cs);
                else if (dec_batch)   // only the CPU rows cross PCIe (p_dst[0, counts[1]) = the GPU's own rows)
                    copy_rows_from_mapped(parts_out, m_ymiss_ + (size_t) tb * K * N, (int64_t) n * K, N,
                                          p_dst, p_counts + 1, cs);
                else
                    copy_from_mapped(parts_out, m_ymiss_ + (size_t) tb * K * N, (int64_t) n * K * N, cs);
            }
            if (pc_side) cudaStreamWaitEvent(cs, ev_pc_join_, 0);
            strata::dispatch::notef("experts layer: cpu rows via %ld (1 = fused wait+copy, 0 = wait then copy), hits in combine=%ld, zero copy=%ld", (long) fuse_rows, (long) hits_in_combine, (long) zc_here);
#if defined(STRATA_Q4_LITE) && !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL)
            if (!tp2_on()) {
                if (!hits_in_combine) moe_hit_add(parts_out, hit_out, p_dst, p_counts + 1, cap, N, cs);
                if (zc_here) parts_out = m_ymiss_ + (size_t) tb * K * N;
            } else if (zc_here) {
                parts_out = m_ymiss_ + (size_t) tb * K * N;
            }
#else
            if (!hits_in_combine) moe_hit_add(parts_out, hit_out, p_dst, p_counts + 1, cap, N, cs);
            if (zc_here) parts_out = m_ymiss_ + (size_t) tb * K * N;
#endif
        }
        // Same condition as `sh_fork` above, which is per group and out of scope here: wait only when the fork
        // actually ran (a wait on an event never recorded is a no-op, but saying it outright reads better).
        if (
#if defined(STRATA_Q4_OPT) && !defined(STRATA_USE_HIP) && !defined(__HIPCC__) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL)
            sh9_[grp].forked &&
#endif
            sh_stream_on() && !prof_on_ && sh_cs_ != nullptr && ev_fork_ != nullptr && ev_join_ != nullptr) {
            cudaStreamWaitEvent(cs, ev_join_, 0);
        }
#if defined(STRATA_Q4_OPT) && !defined(STRATA_USE_HIP) && !defined(__HIPCC__) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL)
        sh9_[grp] = {};
#endif
#if defined(STRATA_MOE_PROVIDER) && STRATA_MOE_PROVIDER
        if (!routed_ok) {
            err = "verify: routed binding mismatch";
            return false;
        }
        if (moe_group[grp].plan != nullptr && (moe_ac_done_[grp] || !sg_gated_[grp])) {
            err = "verify gated combine plan bypassed";
            return false;
        }
#endif
        strata::dispatch::notef("combine layer: kind %ld (0 per-token, 1 multi, 2 multi+hits, 3 multi+hits gated)", (long) (sg_gated_[grp] ? 3 : hits_in_combine ? 2 : (dec_batch && n > 1 && native_moe_combine_enabled()) ? 1 : 0));
#if defined(STRATA_Q4_LITE) && defined(STRATA_Q4_SM120_FILL)
        strata::kernels::native_moe_mark(loader_counter);   // (nullptr without the loader)
#endif
#if defined(STRATA_Q4_LITE) && !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL)
        if (tp2_on()) {
            try {
                const float* sg_ptr = sg_gated_[grp] ? (sh_g_ + tb) : nullptr;
                if (layer_ar_here) {
                    strata::kernels::tp2_moe_combine_hits_only(
                        hit_out, p_dst, p_counts + 1, w_ + tb * K, shared_ + tb * N, sg_ptr, bo_ + tb * N, N, K, n, cs);
                } else {
                    strata::kernels::tp2_moe_combine_rank0_partial(
                        parts_out, hit_out, p_dst, p_counts + 1, w_ + tb * K, shared_ + tb * N, sg_ptr, bo_ + tb * N,
                        N, K, n, cs, ids_ + tb * K,
                        tp2_combined_d_res_ != nullptr ? (tp2_combined_d_res_ + l * g.n_expert) : nullptr, g.n_expert);
                }
            } catch (const std::exception& e) { err = "verify TP2 combine: " + std::string(e.what()); return false; }
        } else
#endif
        if (moe_ac_done_[grp]) {
            // Fused atomic combine already accumulated shared + weighted MoE directly into bo_ + tb * N!
        } else if (sg_gated_[grp]) {   // STRATA_LFUSE: the shared expert's gate was not applied: the combine applies it (all rows are hits)
            try {
#if STRATA_HAVE_EXPERT_WIDE
                if (xw_[grp].on) native_moe_combine_multi_hits_gated(parts_out, w_ + tb * K, shared_ + tb * N, sh_g_ + tb, bo_ + tb * N, N, K, n, cs);
                else
#endif
#if defined(STRATA_MOE_PROVIDER) && STRATA_MOE_PROVIDER
                if (!moe_group[grp].finish((int) l, grp, cuda_provider::launch_gated)) {
                    err = "verify gated combine dispatch mismatch";
                    return false;
                }
#else
                native_moe_combine_multi_hits_gated(parts_out, w_ + tb * K, shared_ + tb * N, sh_g_ + tb, bo_ + tb * N, N, K, n, cs);
#endif
            } catch (const std::exception& e) { err = "verify combine: " + std::string(e.what()); return false; }
        } else
        if (hits_in_combine) {
            if (wide_lfuse && n > 8) {
                strata::core::wide_lfuse_16_log_once(strata::kernels::kVerifyMaxT, true, sh_w64_min_t, true);
                strata::dispatch::Stats::get().note("wide_lfuse_16_hits");
            }
            try {
                native_moe_combine_multi_hits_added(parts_out, hit_out, p_dst, p_counts + 1, w_ + tb * K,
                                                    shared_ + tb * N, bo_ + tb * N, N, K, n, cs);
            } catch (const std::exception& e) { err = "verify combine: " + std::string(e.what()); return false; }
        } else
        if (dec_batch && n > 1 && native_moe_combine_enabled()) {   // one launch for the window's rows
            try {
                native_moe_combine_multi(parts_ + (size_t) tb * K * N, w_ + tb * K, shared_ + tb * N, bo_ + tb * N, N, K, n, cs);
            } catch (const std::exception& e) { err = "verify combine: " + std::string(e.what()); return false; }
        } else {
        if (scratch_ss.meta_only) { err = "verify: moe_combine_parts cannot run on a metadata-only session"; return false; }
        for (int t = tb; t < te; ++t) {
            MoEBuffers mb = scratch_ss.moe;
            mb.weights = w_ + t * K; mb.shared = shared_ + t * N;
            if (!moe_combine_parts(g, l, K, mb, parts_ + (size_t) t * K * N, bo_ + t * N, cs, err)) return false;
        }
        }
        if (remote_opt_) remote_opt_->combine(bo_ + tb * N, y_dummy_ + tb * N, tb, n,
                              device_plan_ ? skip_ + grp : nullptr, ring, cs);
#ifdef STRATA_WITH_LOOP
        if (loop_on && loop_adapter().dual_coda)   // strata_dual_coda_loop_v1: mlp LoRA on the MoE's HC-mixed input, added to its output
            loop_lora_add_gated(mixed_ + (size_t) tb * N, (int) N, bo_ + (size_t) tb * N, (int) N, pass, l,
                                LoopTarget::kMlp, n, cs, cd_omega_ + tb);
#endif
#if defined(STRATA_Q4_LITE) && !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL)
        if (tp2_on()) tp2_comm_->allreduce_f32_inplace(tp2_rank_, bo_ + tb * N, n, (int) N, cs);
#endif
        stamp(l, 24, grp);
#ifdef STRATA_WITH_LOOP
        // LoopCD-Hidden on this step's rows (the core's last layer on the last pass): a tap here takes the corrected rows
        // after it, as the prompt path does. Always captured when loop_on so per-token thinking gating and per-request
        // loop_cd_omega changes work without recapturing CUDA graphs (omega == 0.0f is an immediate bit-exact no-op).
        const bool cd_here = loop_on && stp.save_mprev_after && pass == loop_adapter().num_passes - 1;
        const bool tap_here = tap_on_ && !tap_block_ && (!batch_rec_ || tap_batch_) && l < (int64_t) tap_slot_.size() && tap_slot_[(size_t) l] >= 0 &&
                              loop_tap_pass(stp, loop_adapter(), bypass_loaded_);
        auto tap_materialized = [&] {   // the mean of the streams of rows already written (no pending FFN write)
            const int64_t nt = (int64_t) tap_layers_.size();
#if defined(STRATA_HAVE_DFLASH2)
            strata::kernels::df2_tap_rows(Rt(tb), tap_dev_ + ((size_t) tb * nt + (size_t) tap_slot_[(size_t) l]) * N, nt * N, N,
                                          (int) HC, n, cs);
#else
            for (int t = tb; t < te; ++t)
                hc_mean_streams(Rt(t), tap_dev_ + ((size_t) t * nt + (size_t) tap_slot_[(size_t) l]) * N, N, (int) HC, cs);
#endif
        };
        // the core's materialized checkpoints after this step's write (and LoopCD on the last pass)
        auto loop_after = [&] {
            if (stp.save_anchor_after) {
                cudaMemcpyAsync(R_anchor_ + (size_t) tb * HC * N, Rt(tb), (size_t) n * HC * N * sizeof(float),
                                cudaMemcpyDeviceToDevice, cs);
            }
            if (stp.save_mprev_after) {
                if (pass == 0 && R_m0_ != nullptr && R_m0_ != R_mprev_) {
                    cudaMemcpyAsync(R_m0_ + (size_t) tb * HC * N, Rt(tb), (size_t) n * HC * N * sizeof(float),
                                    cudaMemcpyDeviceToDevice, cs);
                }
                if (cd_here && R_m0_ != nullptr)
                    loop_cd_hidden_per_tok(Rt(tb), R_m0_ + (size_t) tb * HC * N, Rt(tb), cd_omega_ + tb, n, cs);
                cudaMemcpyAsync(R_mprev_ + (size_t) tb * HC * N, Rt(tb), (size_t) n * HC * N * sizeof(float),
                                cudaMemcpyDeviceToDevice, cs);
            }
            if (cd_here && tap_here) tap_materialized();
        };
        if (tap_here && !cd_here) {
#else
        if (tap_on_ && !tap_block_ && (!batch_rec_ || tap_batch_) && l < (int64_t) tap_slot_.size() && tap_slot_[(size_t) l] >= 0) {
#endif
            // the layer's completed output: R with this FFN half's write applied (the next layer's read would fold it), the mean of
            // the hc streams, all rows of the group in one launch
            const int64_t nt = (int64_t) tap_layers_.size();
#if defined(STRATA_HAVE_DFLASH2)
            strata::kernels::df2_tap_gr(Rt(tb), HC * N, bo_ + tb * N, N, inj2_ + tb * HC, HC, tap_dev_ + ((size_t) tb * nt + (size_t) tap_slot_[(size_t) l]) * N,
                                        nt * N, n, N, (int) HC, cs);
#else   // builds without the DFlash2 kernels (Metal, SYCL): the research dump's per-row path
            for (int t = tb; t < te; ++t) {
                cudaMemcpyAsync(tap_scratch_, Rt(t), (size_t) HC * N * 4, cudaMemcpyDeviceToDevice, cs);
                gr_write(tap_scratch_, bo_ + t * N, inj2_ + t * HC, gs, tap_scratch_, cs);
                hc_mean_streams(tap_scratch_, tap_dev_ + ((size_t) t * nt + (size_t) tap_slot_[(size_t) l]) * N, N, (int) HC, cs);
            }
#endif
        }
#ifdef STRATA_WITH_LOOP
        // the model's final step: the head reads the materialized rows (a core ending at the last layer runs its
        // checkpoints and LoopCD on them first)
        if (cyc ? (cvis->head && sidx + 1 == loop_plan.size()) : (l == g.n_layers - 1 && sidx + 1 == loop_plan.size())) {
#else
        if (l == g.n_layers - 1) {
#endif
            if (!fuse_head_gr) {
                if (dec_batch && !g_no_multi_gr) gr_write_multi(Rt(tb), bo_ + tb * N, inj2_ + tb * HC, gs, Rt(tb), n, cs);
                else for (int t = tb; t < te; ++t) gr_write(Rt(t), bo_ + t * N, inj2_ + t * HC, gs, Rt(t), cs);
                if (cvec().covers(l)) cvec_apply(Rt(tb), l, n, HC * N, nullptr, 0, nullptr, 0, false, cs);
#ifdef STRATA_WITH_LOOP
                if (loop_on && stp.materialize_after) loop_after();
#endif
            }
#ifdef STRATA_WITH_LOOP
        } else if (loop_on && stp.materialize_after) {
            if (dec_batch && !g_no_multi_gr) gr_write_multi(Rt(tb), bo_ + tb * N, inj2_ + tb * HC, gs, Rt(tb), n, cs);
            else for (int t = tb; t < te; ++t) gr_write(Rt(t), bo_ + t * N, inj2_ + t * HC, gs, Rt(t), cs);
            if (cvec().covers(l)) cvec_apply(Rt(tb), l, n, HC * N, nullptr, 0, nullptr, 0, false, cs);
            loop_after();
#endif
        } else if (cvec().covers(l)) {
            cvec_apply(Rt(tb), l, n, HC * N, bo_ + tb * N, N, inj2_ + tb * HC, HC, true, cs);
        }
        return true;
    };

    for (int grp = 0; grp < G; ++grp)
#ifdef STRATA_WITH_LOOP
        if (!pre(0, grp)) return false;
    for (size_t sidx = 0; sidx < loop_plan.size(); ++sidx)
#else
        if (!pre(lb_, grp)) return false;
    for (int64_t l = lb_; l < le_; ++l)
#endif
        for (int grp = 0; grp < G; ++grp) {
#ifdef STRATA_WITH_LOOP
            if (!post(sidx, grp)) return false;
            if (sidx + 1 < loop_plan.size() && !pre(sidx + 1, grp)) return false;
#else
            if (!post(l, grp)) return false;
            if (l + 1 < le_ && !pre(l + 1, grp)) return false;
#endif
        }
#ifdef STRATA_WITH_LOOP
    if (cyc && !cvis->head) {   // a cyclic visit before the last: the materialized residual (and m_prev) on
        float* hout = cyc_out_[(size_t) cyc_visit_];
        copy_from_mapped(hout, R_, (int64_t) T * HC * N, cs);
        copy_from_mapped(hout + (size_t) T * HC * N, bo_, (int64_t) T * N, cs);
        copy_from_mapped(hout + (size_t) T * (HC + 1) * N, inj2_, (int64_t) T * HC, cs);
        if (cvis->mprev_out) copy_from_mapped(hout + (size_t) T * HB, R_mprev_, (int64_t) T * HC * N, cs);
        return true;
    }
    if (!cyc && le_ < g.n_layers) {   // a layer split's earlier stage: hand the residual on, no head
#else
    if (le_ < g.n_layers) {   // a layer split's earlier stage: hand the residual on, no head
#endif
        float* hout = hand_out_ + (size_t) hrow0 * HB;
        if (hflag_out_d_ != nullptr && !batch_rec_) {   // the overlapped split: payload + the next stage's flag
            handoff_publish(hout, R_, (int64_t) T * HC * N, bo_, (int64_t) T * N, inj2_, (int64_t) T * HC, hcount_d_,
                            hflag_out_d_, cs, g_test_drop > 0 ? hdrop_d_ : nullptr);   // the test word only with the hook on
            return true;
        }
        copy_from_mapped(hout, R_, (int64_t) T * HC * N, cs);
        copy_from_mapped(hout + (size_t) T * HC * N, bo_, (int64_t) T * N, cs);
        copy_from_mapped(hout + (size_t) T * (HC + 1) * N, inj2_, (int64_t) T * HC, cs);
        return true;
    }
#if !defined(STRATA_USE_HIP) && !defined(__HIPCC__) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_SYCL) && defined(CUDART_VERSION) && CUDART_VERSION >= 11010
    if (taps_ready_ev_ != nullptr && tap_on_ && !batch_rec_ && !tree_rec_ && T <= kVerifyMaxT) {
        if (cudaEventRecordWithFlags(taps_ready_ev_, cs, cudaEventRecordExternal) != cudaSuccess) {
            err = "verify: record taps_ready_ev_";
            return false;
        }
    }
#endif

    // ---- the head, T columns, and the argmax of each.  The final mixer and the head matvec take at most
#if defined(STRATA_Q4_LITE) && !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL)
    if (tp2_rank_ == 1) {
        stamp(g.n_layers, 1, 0);
        return true;
    }
#endif
    // kFusedGrMaxT columns a launch: a longer window (--lookup-max-t) runs them in chunks of that many columns (one
    // chunk - the same launches as before - for every window up to kFusedGrMaxT tokens)
    stamp(g.n_layers, 0, 0);
    bool rec_bitplane = false;
    {
        const WeightRef *hn = wt.find("output_hc_norm.weight"), *hd = wt.find("output_hc_down.weight"),
                        *hu = wt.find("output_hc_up.weight");
        if (!hn || !hd || !hu) { err = "verify: an output_hc_* weight is missing"; return false; }
        static const bool logits_dump = std::getenv("STRATA_LOGITS_DUMP") != nullptr;
        const bool kqp_on = strata::core::kqp_cuda_active();
        // Skip bit-plane argmax up front whenever a solo request requires full logits (temperature > 0, penalties,
        // logit bias, or token mask), avoiding a wasted bit-plane pass followed by full native_mmvq materialization.
        const bool demand_full = !batch_rec_ &&
                                 ((tmask_ != nullptr && head_logits_ != nullptr && n_vocab_ > 0) ||
                                  (head_sampling_ &&
                                   ((!sampling_.greedy && sampling_.temperature > 0.0f) ||
                                    hist_d_ != nullptr || sampling_.logit_bias != nullptr)));
        const bool bitplane_type_ok = head_ != nullptr &&
                                      (head_->type() == 8 || head_->type() == 14 ||
                                       (kqp_on && head_->type() == 13 && T >= 2) || T >= 4);
        bool need_full_logits = logits_dump || demand_full;
        if (!need_full_logits && strata::core::kqp_amd_head()) {
            auto sp_needs_logits = [](const strata::kernels::SamplerParams& s) {
                const bool pen = s.penalty_last_n > 0 &&
                    (s.penalty_repeat != 1.0f || s.penalty_freq != 0.0f || s.penalty_present != 0.0f);
                return (!s.greedy && s.temperature > 0.0f) || pen || s.logit_bias != nullptr;
            };
            if (batch_rec_) {
                for (int t = 0; t < T && !need_full_logits; ++t) {
                    const int sl = brow_[t];
                    if (sl >= 0 && (size_t) sl < slot_sp_.size() && sp_needs_logits(slot_sp_[(size_t) sl]))
                        need_full_logits = true;
                }
            } else if (head_sampling_ && sp_needs_logits(sampling_)) {
                need_full_logits = true;
            }
        }
        const bool use_bitplane = head_ != nullptr && head_->loaded() && head_->bitplane() != nullptr &&
                                  T <= kVerifyMaxT && bitplane_type_ok && !need_full_logits;
        // Single-pass wide LM head + output_hc: read output_hc & output.weight ONCE for all T <= kVerifyMaxT rows!
        const bool single_pass_head = head_ != nullptr && head_->loaded() && T > kFusedGrMaxT && T <= kVerifyMaxT &&
                                      !(head_->is_split() && T <= head_->max_split_t());
        const bool mix_q8_all = hd->hc_q8 != nullptr && hu->hc_q8 != nullptr && head_ != nullptr && head_->loaded();
#if !defined(__HIPCC__) && !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_SYCL) && defined(STRATA_VERIFY_MAX_T) && STRATA_VERIFY_MAX_T >= 16
        const bool bf16_wide_ok = strata::kernels::fused_gr_bf16tc_wide_active();
        const int bf16_wide_cap = strata::kernels::fused_gr_bf16tc_wide_cap();
#else
        const bool bf16_wide_ok = false;
        const int bf16_wide_cap = 24;
#endif
        const bool mix_bf16_wide =
            !mix_q8_all && hd->hc_q8 == nullptr && hu->hc_q8 == nullptr &&
            head_ != nullptr && head_->loaded() && (fuse_head_gr || head_mix_multi_enabled()) &&
            bf16_wide_ok;
        const int h_step =
            (single_pass_head && ((mix_q8_all && T <= kFusedGrWideT) || (mix_bf16_wide && T <= std::min(kFusedGrWideT, bf16_wide_cap))))
                ? T
                : kFusedGrMaxT;
        // STRATA_HEAD_WIDE: one pass for all rows; a greedy window gets the picks only (rec_bitplane: whoever needs the logits later makes them then)
        auto head_wide_pass = [&]() -> bool {
#if defined(STRATA_Q4_LITE) && defined(STRATA_Q4_SM120_FILL)
            const bool pick = !need_full_logits && !batch_rec_ && !tree_rec_;
            uint32_t* const nf = pick && nan_guard_on() ? m_nf_ : nullptr;
            if (!head_wide_wanted(head_->type(), (int) N, (int) n_vocab_, T) ||
                !head_wide(head_->weights(), xq_, T, (int) n_vocab_, pick ? nullptr : head_logits_, pick ? head_logits_ : nullptr,
                           pick ? m_out_ : nullptr, nf, strata::kernels::kNonfiniteBlocks, cs)) return false;
            rec_bitplane = pick;
            return true;
#else
            return false;
#endif
        };
      for (int h0 = 0; h0 < T; h0 += h_step) {
        const int HT = std::min(T - h0, h_step);   // this chunk's columns: h0 .. h0 + HT
        const size_t xq_off = single_pass_head ? (size_t) h0 * (size_t) (N / 32) * 36 : 0;
        // S25 (STRATA_HC_Q8=1): the final mixer from the GGUF's Q8_0 projections too, through the same multi read
        // (with fuse_head_gr it applies the last layer's pending write and inject, as the BF16 branch does)
        const bool mix_q8 = mix_q8_all;
        bool q8_head = false;   // the fused read wrote the head's q8_1 activation image (xq_) itself
        strata::dispatch::notef("head: final mixer q8=%ld fuse_head_gr=%ld native_head=%ld", (long) mix_q8, (long) fuse_head_gr, (long) (head_ != nullptr && head_->loaded()));
        if (head_ != nullptr && head_->loaded())   // the head matrix itself is counted by native_mmvq / native_mmvq_il (n_out = the vocabulary)
            strata::dispatch::notef("head: type %ld, T=%ld columns, vocabulary %ld", (long) head_->type(), (long) T, (long) n_vocab_);
        if (mix_q8) {
            FusedGrArgs fa[kFusedGrWideT];
            for (int t = h0; t < h0 + HT; ++t) {
                FusedGrArgs& a = fa[t - h0];
                a.R = Rt(t); a.R_out = Rt(t); a.apply = fuse_head_gr;
                if (fuse_head_gr) {
                    a.bo_prev = bo_ + t * N; a.inj_prev = inj2_ + t * HC;
                    a.inject_out = head_inj_;
                }
                a.w_norm = (const float*) hn->data; a.w_down = (const uint16_t*) hd->data;
                a.w_up = (const uint16_t*) hu->data; a.w_inject = nullptr;
                a.q8_down = (const uint8_t*) hd->hc_q8; a.q8_up = (const uint8_t*) hu->hc_q8;
                a.eps = EPS; a.lo = lo_ + t * g.hc_lr; a.rs = rs_ + t * HC;
                a.mixed = head_mixed_ + t * N;
                if (qcnt_ != nullptr) { a.q8_cnt = qcnt_; a.q8_mixed = xq_ + xq_off + (size_t) (t - h0) * (N / 32) * 36; }
            }
            q8_head = gr_read(fa, HT, xn_ + (size_t) h0 * HC * N, cs);
        }
        else if (fuse_head_gr) {
            FusedGrArgs fa[kFusedGrWideT];
            for (int t = h0; t < h0 + HT; ++t) {
                FusedGrArgs& a = fa[t - h0];
                a.R = Rt(t); a.R_out = Rt(t); a.apply = true;
                a.bo_prev = bo_ + t * N; a.inj_prev = inj2_ + t * HC;
                a.w_norm = (const float*) hn->data;
                a.w_down = (const uint16_t*) hd->data;
                a.w_up = (const uint16_t*) hu->data;
                a.w_inject = nullptr;
                a.eps = EPS;
                a.lo = lo_ + t * g.hc_lr;
                a.rs = rs_ + t * HC;
                a.inject_out = head_inj_;
                a.mixed = head_mixed_ + t * N;
                if (qcnt_ != nullptr && head_ != nullptr && head_->loaded()) {
                    a.q8_cnt = qcnt_;
                    a.q8_mixed = xq_ + xq_off + (size_t) (t - h0) * (N / 32) * 36;
                }
            }
            q8_head = gr_read(fa, HT, xn_ + (size_t) h0 * HC * N, cs);
        } else if (head_mix_multi_enabled() && head_ != nullptr && head_->loaded()) {
            // the final mixer, the window's tokens in one read (fused_gr_read_multi without the pending write: the
            // last layer's write was done above; its sums are gr_read's)
            if (hn->kind != WeightKind::F32 || hd->kind != WeightKind::Bf16InF32 || hu->kind != WeightKind::Bf16InF32) {
                err = "verify: the output_hc_* weights have the wrong engine forms";
                return false;
            }
            FusedGrArgs fa[kFusedGrWideT];
            for (int t = h0; t < h0 + HT; ++t) {
                FusedGrArgs& a = fa[t - h0];
                a.R = Rt(t); a.R_out = Rt(t); a.apply = false;
                a.w_norm = (const float*) hn->data; a.w_down = (const uint16_t*) hd->data;
                a.w_up = (const uint16_t*) hu->data; a.eps = EPS;
                a.lo = lo_ + t * g.hc_lr; a.rs = rs_ + t * HC; a.mixed = head_mixed_ + t * N;
                if (qcnt_ != nullptr) { a.q8_cnt = qcnt_; a.q8_mixed = xq_ + xq_off + (size_t) (t - h0) * (N / 32) * 36; }
            }
            q8_head = gr_read(fa, HT, xn_ + (size_t) h0 * HC * N, cs);
        } else {
            if (scratch_ss.meta_only) { err = "verify: lm_head fallback cannot run on a metadata-only session"; return false; }
            for (int t = h0; t < h0 + HT; ++t) {
                BlockBuffers bb = scratch_ss.block;
                bb.R = Rt(t);
                bb.mixed = head_mixed_ + t * N;
                if (head_ != nullptr && head_->loaded()) {
                    if (!lm_head_mix(wt, g, bb, cs, err)) return false;
                } else if (!lm_head(wt, g, bb, head_logits_ + (size_t) t * n_vocab_, cs, err)) {
                    return false;
                }
            }
        }
        if (head_ != nullptr && head_->loaded()) {
            try {
                if (!q8_head) native_quantize_q8_1(head_mixed_ + (size_t) h0 * N, xq_ + xq_off, (int) N, HT, cs);
                if (!single_pass_head) {
                    float* const hl = head_logits_ + (size_t) h0 * (size_t) n_vocab_;
                    uint32_t* const nf_dst = nan_guard_on() && m_nf_ != nullptr
                                                 ? m_nf_ + (size_t) h0 * strata::kernels::kNonfiniteBlocks
                                                 : nullptr;
                    if (head_->is_split() && T <= head_->max_split_t()) {
                        head_->run_verify_split(xq_, xil_, head_logits_, h0, HT, g_mmvq_il(), arg_scratch_, m_out_ + h0,
                                                nf_dst, cs);
                    } else if (HT == T && head_wide_pass()) {   // 2 to 8 tokens, only with STRATA_HEAD_WIDE=2 and STRATA_HEAD_WIDE_FROM
                    } else if (use_bitplane && strata::kernels::vhead_bitplane_argmax(head_->bitplane(), xq_, HT, m_out_ + h0, cs,
                                                                               nf_dst, strata::kernels::kNonfiniteBlocks)) {
                        rec_bitplane = true;
                    } else if (g_mmvq_il() && strata::kernels::native_mmvq_il_supported(head_->type(), (int) HT, (int) n_vocab_)) {
                        if (HT >= 2) strata::kernels::native_q8_1_interleave(xq_, xil_, (int) N, (int) HT, cs);
                        strata::kernels::native_mmvq_il(head_->type(), head_->weights(), xq_, xil_, hl, (int) N,
                                                        (int) n_vocab_, (int) HT, cs);
                    } else {
                        native_mmvq(head_->type(), head_->weights(), xq_, hl, (int) N, (int) n_vocab_, HT, cs);
                    }
                }
            } catch (const std::exception& e) {
                err = std::string("verify head: ") + e.what();
                return false;
            }
        }
      }   // the head's column chunks
        if (single_pass_head) {
            try {
                uint32_t* const nf_dst = nan_guard_on() && m_nf_ != nullptr ? m_nf_ : nullptr;
                if (head_wide_pass()) {
                    // done: one pass for all rows
                } else if (use_bitplane && strata::kernels::vhead_bitplane_argmax(head_->bitplane(), xq_, T, m_out_, cs,
                                                                           nf_dst, strata::kernels::kNonfiniteBlocks)) {
                    rec_bitplane = true;
                } else {
                    native_mmvq(head_->type(), head_->weights(), xq_, head_logits_, (int) N, (int) n_vocab_, T, cs);
                }
            } catch (const std::exception& e) {
                err = std::string("verify head: ") + e.what();
                return false;
            }
        }
        // Greedy, the default, is recorded here as before (no extra launch or sync per window). A request that
        // samples or penalizes is sampled again host-side after the replay (run()) with its own parameters and a
        // fresh draw counter: a captured sampler would bake them in and replay the same draws forever.
        if (!rec_bitplane && !(head_ != nullptr && head_->loaded() && head_->is_split() && T <= head_->max_split_t())) {
            if (argmax_rows_wanted()) {   // sm_80 to sm_89 (sm_7x opt-in): the pick over many blocks a row (bitwise the one-block kernel's)
                argmax_rows(head_logits_, T, (int) n_vocab_, arg_scratch_, m_out_, cs);
            } else {
                SamplerParams sp;
                sp.greedy = true;
                sp.temperature = 0.0f;
                sample_tokens(head_logits_, T, (int) n_vocab_, nullptr, 0, sp, m_out_, cs);
            }
            // #879: whether each row's logits are all finite, beside the pick (read after the window's own sync)
            if (nan_guard_on()) strata::kernels::logits_nonfinite_rows(head_logits_, T, (int) n_vocab_, m_nf_, cs);
        }
        last_rec_bitplane_ = rec_bitplane ? 1 : 0;
    }
    stamp(g.n_layers, 1, 0);
    if (tap_on_ && !batch_rec_ && tap_file_ != nullptr && !tap_split_) copy_from_mapped(m_tap_, tap_dev_, (int64_t) T * (int64_t) tap_layers_.size() * N, cs);
    return true;
}

std::string Verifier::profile_by_t_report() {
    if (!prof_on_) return std::string();
    static const char* names[kProfPer] = {"-", "hc-read0", "qkv gemv", "conv", "ab", "z", "rec", "q8+kv-idx",
                                          "k/v+norm-rope", "kv+idx append", "q+q-idx", "scores+topk", "kv-resolve",
                                          "attention", "gate", "", "out-proj", "router+plan", "shared+quant",
                                          "waitA", "VRAM hits", "waitB", "PCIe grp", "waitCPU", "copy+combine",
                                          "(gap)", "head", "layer entry to hc0 down", "hc0 down", "hc0 up",
                                          "hc1 read to down", "hc1 down", "hc1 up",
                                          "router"};
    std::string out;
    char b[96];
    for (int T = 1; T <= strata::kernels::kVerifyLongT; ++T) {
        if (prof_t_win_[T] == 0 || (size_t) T >= prof_t_sum_.size()) continue;
        double total = 0;
        std::snprintf(b, sizeof b, "T%d (n=%lld):", T, (long long) prof_t_win_[T]);
        out += b;
        for (int k = 0; k < 2; ++k) {
            out += k == 0 ? " GDN[" : " | QSA[";
            for (int i = 0; i < kProfPer; ++i) {
                if (prof_t_sum_[(size_t) T][k][i] <= 0) continue;
                total += prof_t_sum_[(size_t) T][k][i];
                std::snprintf(b, sizeof b, " %s %.3f", names[i], prof_t_sum_[(size_t) T][k][i] / 1e6 / (double) prof_t_win_[T]);
                out += b;
            }
            out += " ]";
        }
        std::snprintf(b, sizeof b, " | total %.2f ms\n", total / 1e6 / (double) prof_t_win_[T]);
        out += b;
    }
    prof_t_sum_.clear();
    std::memset(prof_t_win_, 0, sizeof prof_t_win_);
    return out;
}

std::string Verifier::route_stats_report() {
    if (!rs_on_ || rs_dev_ == nullptr || g_ == nullptr) return std::string();
    const int64_t L = g_->n_layers;
    std::vector<unsigned long long> h((size_t) 17 * (size_t) L * 16);
    cudaMemcpy(h.data(), rs_dev_, h.size() * 8, cudaMemcpyDeviceToHost);
    std::string out;
    char b[160];
    for (int T = 1; T <= 16; ++T) {
        if (rs_win_[T] == 0) continue;
        double row[16] = {};
        for (int64_t l = 0; l < L; ++l)
            for (int r = 0; r < 16; ++r) row[r] += (double) h[((size_t) T * (size_t) L + (size_t) l) * 16 + (size_t) r];
        const double denom = (double) rs_win_[T] * (double) L;
        double sum = 0;
        for (int r = 0; r < T; ++r) sum += row[r] / denom;
        std::snprintf(b, sizeof b, "T%d (n=%lld): distinct experts per layer %.2f; new per row:", T, (long long) rs_win_[T], sum);
        out += b;
        for (int r = 0; r < T; ++r) {
            std::snprintf(b, sizeof b, " %.2f", row[r] / denom);
            out += b;
        }
        out += "\n";
    }
    cudaMemset(rs_dev_, 0, h.size() * 8);
    std::memset(rs_win_, 0, sizeof rs_win_);
    return out;
}

std::string Verifier::profile_report() {
    if (!prof_on_ || prof_windows_ == 0) return std::string();
    static const char* names[kProfPer] = {"-", "hc-read0", "q8+qkv/q-idx gemv", "conv", "ab", "z", "rec", "q8+kv-idx",
                                          "k/v+norm-rope", "kv+idx append", "q+q-idx", "scores+topk", "kv-resolve",
                                          "attention", "gate", "", "out-proj", "plan+bell", "shared+quant",
                                          "waitA", "VRAM hits", "waitB", "PCIe grp", "waitCPU", "copy+combine",
                                          "(gap)", "head", "  layer entry to hc0 down", "  hc0 down", "  hc0 up",
                                          "  hc1 read to down", "  hc1 down", "  hc1 up",
                                          "router (proj+topk)"};
    std::string out;
    char b[80];
    double total = 0;
    for (int k = 0; k < 2; ++k) {
        out += k == 0 ? " GDN layers:" : " | QSA layers:";
        for (int i = 0; i < kProfPer; ++i) {
            if (prof_sum_[k][i] <= 0) continue;
            total += prof_sum_[k][i];
            std::snprintf(b, sizeof b, " %s %.2f", names[i], prof_sum_[k][i] / 1e6 / (double) prof_windows_);
            out += b;
        }
    }
    std::snprintf(b, sizeof b, " | total %.2f ms/window over %lld windows", total / 1e6 / (double) prof_windows_, (long long) prof_windows_);
    out += b;
    for (auto& r : prof_sum_) for (double& d : r) d = 0;
    prof_windows_ = 0;
    return out;
}

void Verifier::invalidate_solo_graphs() {
    if (device_ < 0 || prelaunched_ != 0) return;
    const OnDevice on_dev(device_);
    if (cs_) (void) cudaStreamSynchronize(cs_);
    for (int s = 0; s < 2; ++s) {
        for (int t = 0; t <= strata::kernels::kVerifyLongT; ++t) {
            for (cudaGraphExec_t* e : {&exec_[s][t], &exec_nr_[s][t]})
                if (*e != nullptr) { (void) cudaGraphExecDestroy(*e); *e = nullptr; }
            launched_[s][t] = launched_nr_[s][t] = false;
        }
        for (int t = 0; t <= strata::spec::TreePlan::kMaxT; ++t) {
            for (cudaGraphExec_t* e : {&exec_tree_[s][t], &exec_tree_nr_[s][t]})
                if (*e != nullptr) { (void) cudaGraphExecDestroy(*e); *e = nullptr; }
            launched_tree_[s][t] = launched_tree_nr_[s][t] = false;
        }
    }
    bp_state_.clear_solo_all();
    solo_layer_ar_captured_ = false;
    solo_layer_ar_active_ = false;
    solo_layer_ar_mask_ = 0;
}

#if defined(STRATA_Q4_LITE)
void Verifier::refresh_slot_offsets(const uint64_t* slot_off, int64_t n_slots) {
    hits_.slot_off = slot_off;
    hits_.n_slots = n_slots;
    if (device_ < 0) return;
    const OnDevice on_dev(device_);
    if (cs_) (void) cudaStreamSynchronize(cs_);
    if (slot_off != nullptr && n_slots > 0 && slot_off_d_ != nullptr) {
        (void) cudaMemcpy(slot_off_d_, slot_off, (size_t) n_slots * sizeof(unsigned long long), cudaMemcpyHostToDevice);
    }
    invalidate_solo_graphs();
    refresh_ar();
}
#endif

// #871: is the zero-doorbell graph right for the next window?  Only while every expert of [lb_, le_) is in VRAM now
// (the host table is the one the device copy was uploaded from; a loan, a VRAM shrink or a swap in flight has
// marked some -1).  Not: the doorbell graph, which asks the pool for what the device does not hold.
void Verifier::refresh_ar() {
#if defined(STRATA_Q4_LITE) && !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL)
    if (tp2_on()) {
        if (tp2_rank_ == 1) {
            all_resident_ = true;
            ar_off_ = false;
        } else if (all_resident_ && tp2_combined_h_res_ != nullptr && g_ != nullptr) {
            const int64_t total_e = g_->n_layers * g_->n_expert;
            bool combined_ok = true;
            for (int64_t i = 0; i < total_e; ++i) {
                if (tp2_combined_h_res_[i] < 0) { combined_ok = false; break; }
            }
            const bool off = !combined_ok;
            if (off != ar_off_) {
                ar_off_ = off;
                std::fprintf(stderr, "strata verify: [strata-tp2] %s\n",
                             off ? "combined residency has evicted experts (elastic K/V): switching rank 0 to doorbell graph"
                                 : "combined residency is 100% VRAM resident again: switching rank 0 to zero-doorbell graph");
            }
        } else {
            all_resident_ = tp2_all_combined_;
            ar_off_ = !all_resident_;
        }
        layer_ar_ = strata::core::LayerArSchedule{};
        return;
    }
#endif
    if (all_resident_ && h_res_ != nullptr && g_ != nullptr) {
        const int64_t ne = g_->n_expert;
        const int32_t* r = h_res_ + lb_ * ne;
        const int64_t n = (le_ < 0 ? g_->n_layers : le_) * ne - lb_ * ne;
        int32_t lo = 0;
        for (int64_t i = 0; i < n; ++i) lo = std::min(lo, r[i]);
        const bool off = lo < 0;
        if (off != ar_off_) {
            ar_off_ = off;
            std::fprintf(stderr, "strata verify: layers [%lld, %lld) %s\n", (long long) lb_, (long long) (le_ < 0 ? g_->n_layers : le_),
                         off ? "have experts out of VRAM (a prompt loan, a shrink or a swap): the doorbell graph runs the windows"
                             : "are 100% VRAM resident again: the zero-doorbell graph");
        }
    }
    if (!layer_ar_env_on_ || g_ == nullptr) {
        layer_ar_ = strata::core::LayerArSchedule{};
        return;
    }
#if defined(STRATA_GPU_METAL)
    constexpr bool layer_ar_metal = true;
#else
    constexpr bool layer_ar_metal = false;
#endif
#ifdef STRATA_WITH_LOOP
    const bool layer_ar_loop = strata::kernels::loop_adapter().loaded() && !bypass_loaded_;
    const bool layer_ar_cyc = cyclic();
#else
    constexpr bool layer_ar_loop = false;
    constexpr bool layer_ar_cyc = false;
#endif
    const int64_t le_eff = le_ < 0 ? g_->n_layers : le_;
    const bool elig = strata::core::layer_ar_eligible(
        layer_ar_env_on_, layer_ar_metal, ar_on(), always_publish_, peer_autonomous_,
        remote_opt_ != nullptr, m_bal_ != nullptr, layer_ar_loop, layer_ar_cyc,
        h_res_ != nullptr, hits_.d_res != nullptr, hits_.cache_base != nullptr,
        lb_, le_eff, g_->n_expert);
    const strata::core::LayerArSchedule next_sched =
        strata::core::build_layer_ar_schedule(elig, h_res_, lb_, le_eff, g_->n_expert);
    const bool changed = (next_sched.active != layer_ar_.active) ||
                         (next_sched.active && next_sched.mask != layer_ar_.mask);
    if (strata::core::layer_ar_solo_graphs_stale(solo_layer_ar_captured_, solo_layer_ar_active_,
                                                 solo_layer_ar_mask_, next_sched)) {
        invalidate_solo_graphs();
    }
    layer_ar_ = next_sched;
    if (changed) {
        if (layer_ar_.active) {
            std::fprintf(stderr,
                         "strata verify: STRATA_VERIFY_LAYER_AR=1: layers [%lld, %lld): %d resident (zero-doorbell%s), "
                         "%d partial (mask=0x%016llx)\n",
                         (long long) lb_, (long long) le_eff, layer_ar_.resident_count,
                         layer_ar_pdl_env_on_ ? "+PDL" : ", PDL=0",
                         layer_ar_.n_partial, (unsigned long long) layer_ar_.mask);
        } else {
            std::fprintf(stderr,
                         "strata verify: STRATA_VERIFY_LAYER_AR=1: layers [%lld, %lld): inactive "
                         "(0 resident layers or whole-stage AR/ineligible; stock path)\n",
                         (long long) lb_, (long long) le_eff);
        }
    }
}

bool Verifier::capture(int T, std::string& err) {
    if (ss_ == nullptr || ss_->meta_only) {
        err = "verify: solo capture cannot execute on a metadata-only session (use batch slot windows)";
        return false;
    }
    const auto cap_t0 = std::chrono::steady_clock::now();
    const bool is_tree = has_active_tree();
    cudaGraphExec_t& exec_t = is_tree
        ? (ar_off_ ? exec_tree_nr_[sel_long_][T] : exec_tree_[sel_long_][T])
        : (ar_off_ ? exec_nr_[sel_long_][T] : exec_[sel_long_][T]);
    if (exec_t != nullptr) return true;
    {   // said before the capture: a process that exits inside it (#1275: Windows, 313 MiB free) leaves this line as the trace
        size_t free_b = 0, total_b = 0;
        if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess)
            std::fprintf(stderr, "strata verify: capturing the %d-token window (%zu MiB of VRAM free)\n", T, free_b >> 20);
        else
            (void) cudaGetLastError();
    }
#if !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL)
    // #5636: an error an earlier unchecked call left in the thread's slot is said and cleared here; otherwise the first launch check of the capture
    // (copy_i32_from_mapped: "invalid argument" on sm_70 / sm_75) reads it and ends the engine as if that launch had failed
    (void) strata::core::take_pending_cuda_error("the verify window's capture");
    strata::kernels::qwen4_sm120_prewarm();
#endif
#if defined(STRATA_USE_HIP) || defined(STRATA_HIP_GFX906)
    // #11418: report & clear any stale pre-capture HIP error and prewarm the iq_kernels code object outside
    // stream capture so the first captured iq_embed_rows launch does not hit lazy module loading under WDDM/ROCm.
    (void) strata::core::take_pending_cuda_error("the verify window's capture");
    strata::kernels::iq_embed_prewarm_hip();
#endif
#if defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906)
    strata::kernels::shared_expert_coop_init_r97();
    strata::kernels::gdn_mixer_coop_init_r97();
#endif
#if defined(STRATA_MOE_PROVIDER) && STRATA_MOE_PROVIDER
    cuda_provider::WindowPlan moe_plan;
    if (!prepare_window(T, false, is_tree, moe_plan, err)) return false;
#endif
#if defined(STRATA_Q4_LITE) && defined(STRATA_Q4_SM120_FILL)
    if (loader_cs_ != nullptr && !l2_loader_off(T)) (void) l2_loader_of(*wt_, *g_, true, l2_loader_wide(T));   // (allocates: not inside the capture)
#if STRATA_HAVE_EXPERT_WIDE
    (void) strata::kernels::expert_wide_takes(23, 23, 2048, 512, T);   // (loads the kernel and asks for its shared memory before the capture)
#endif
    const int marks_before = strata::kernels::native_moe_marks();
    bool loader_blind = false;
    strata::kernels::gdn_wide_prepare(cs_);   // (nothing without STRATA_DENSE_WIDE / STRATA_GDN_WIDE / STRATA_GDN_FUSE)
    strata::kernels::qsa_attn_prepare(shapes_of(*g_), strata::kernels::rope_scaling(), cs_);   // (nothing without STRATA_QSA_ATTN_FUSE)
#endif
    if (cudaStreamBeginCapture(cs_, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
        err = "verify: begin capture failed";
        return false;
    }
#if !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL)
    prio_forks_.clear();
    prio_tails_.clear();
#endif
    std::string rerr;
    tree_rec_ = is_tree;
#if defined(STRATA_MOE_PROVIDER) && STRATA_MOE_PROVIDER
    const bool ok = record_window(T, cs_, rerr, moe_plan);
#else
    const bool ok = record_window(T, cs_, rerr);
#endif
    tree_rec_ = false;
#if defined(STRATA_Q4_LITE) && defined(STRATA_Q4_SM120_FILL)
    if (loader_open_) {   // CUDA refuses a capture with a branch left open
        loader_blind = ok && strata::kernels::native_moe_marks() - marks_before != (int) g_->n_layers;
        (void) cudaEventRecord(ev_loader_, loader_cs_);
        (void) cudaStreamWaitEvent(cs_, ev_loader_, 0);
        loader_open_ = false;
    }
#endif
    cudaGraph_t graph = nullptr;
    const cudaError_t ce = cudaStreamEndCapture(cs_, &graph);
    if (!ok) {
        if (graph) cudaGraphDestroy(graph);
        err = rerr;
        return false;
    }
    if (ce != cudaSuccess) {
        err = std::string("verify: end capture: ") + cudaGetErrorString(ce);
        return false;
    }
#if defined(STRATA_Q4_LITE) && defined(STRATA_Q4_SM120_FILL)
    if (loader_blind) {
        cudaGraphDestroy(graph);
        l2_loader_off(T) = true;
        std::fprintf(stderr, "strata verify: STRATA_L2_LOADER is off for windows of %d tokens: their combine kernel does not report the end of a layer's experts\n", T);
        return capture(T, err);
    }
#endif
#if defined(STRATA_USE_HIP)   // 143-amdk: the same listing on HIP (kernel names by hipKernelNameRefByPtr); STRATA_VERIFY_NODES=2 also lists the first nodes in graph order
    if (std::getenv("STRATA_VERIFY_NODES") != nullptr) {
        size_t nn = 0;
        hipGraphGetNodes(graph, nullptr, &nn);
        std::vector<hipGraphNode_t> nodes(nn);
        hipGraphGetNodes(graph, nodes.data(), &nn);
        std::map<std::string, int> kinds;
        std::string seq;
        size_t shown = 0;
        for (hipGraphNode_t nd : nodes) {
            hipGraphNodeType ty;
            hipGraphNodeGetType(nd, &ty);
            std::string name = "type" + std::to_string((int) ty);
            if (ty == hipGraphNodeTypeKernel) {
                hipKernelNodeParams kp{};
                if (hipGraphKernelNodeGetParams(nd, &kp) == hipSuccess && kp.func != nullptr) {
#if defined(_WIN32)
                    using Fn_hipKernelNameRefByPtr = const char* (*)(const void*, hipStream_t);
                    static auto p_hipKernelNameRefByPtr = reinterpret_cast<Fn_hipKernelNameRefByPtr>(
                        GetProcAddress(GetModuleHandleA("amdhip64_7.dll"), "hipKernelNameRefByPtr"));
                    const char* fn = p_hipKernelNameRefByPtr ? p_hipKernelNameRefByPtr(kp.func, nullptr) : nullptr;
#else
                    const char* fn = hipKernelNameRefByPtr(kp.func, nullptr);
#endif
                    if (fn != nullptr) name = fn;
                }
            } else if (ty == hipGraphNodeTypeMemcpy) name = "memcpy";
            else if (ty == hipGraphNodeTypeMemset) name = "memset";
            ++kinds[name];
            if (std::atoi(std::getenv("STRATA_VERIFY_NODES")) >= 2 && shown++ < 400) seq += "\n  " + name.substr(0, 110);
        }
        std::vector<std::pair<int, std::string>> v;
        for (auto& [k2, c] : kinds) v.push_back({c, k2});
        std::sort(v.rbegin(), v.rend());
        std::fprintf(stderr, "strata verify: the %d-token window graph has %zu nodes:", T, nn);
        for (size_t i = 0; i < v.size() && i < 80; ++i) std::fprintf(stderr, "\n %4d x %.110s", v[i].first, v[i].second.c_str());
        std::fprintf(stderr, "\n%s\n", seq.c_str());
    }
#endif
#if !defined(STRATA_USE_HIP) && !defined(STRATA_GPU_METAL)   // a CUDA debug listing (node types, kernel names)
    if (std::getenv("STRATA_VERIFY_NODES") != nullptr) {   // what the window graph holds
        size_t nn = 0;
        cudaGraphGetNodes(graph, nullptr, &nn);
        std::vector<cudaGraphNode_t> nodes(nn);
        cudaGraphGetNodes(graph, nodes.data(), &nn);
        std::map<std::string, int> kinds;
        for (cudaGraphNode_t nd : nodes) {
            cudaGraphNodeType ty;
            cudaGraphNodeGetType(nd, &ty);
            std::string name = "type" + std::to_string((int) ty);
            if (ty == cudaGraphNodeTypeKernel) {
                cudaKernelNodeParams kp{};
                if (cudaGraphKernelNodeGetParams(nd, &kp) == cudaSuccess) {
#if CUDART_VERSION >= 12030   // cudaFuncGetName arrived in CUDA 12.3
                    const char* fn = nullptr;
                    if (cudaFuncGetName(&fn, kp.func) == cudaSuccess && fn) name = fn;
#endif
                }
            } else if (ty == cudaGraphNodeTypeMemcpy) name = "memcpy";
            else if (ty == cudaGraphNodeTypeMemset) name = "memset";
            ++kinds[name];
        }
        std::vector<std::pair<int, std::string>> v;
        for (auto& [k2, c] : kinds) v.push_back({c, k2});
        std::sort(v.rbegin(), v.rend());
        std::fprintf(stderr, "strata verify: the %d-token window graph has %zu nodes:", T, nn);
        for (size_t i = 0; i < v.size() && i < 40; ++i) std::fprintf(stderr, " %d x %.60s;", v[i].first, v[i].second.c_str());
        std::fprintf(stderr, "\n");
#if CUDART_VERSION >= 12030   // the programmatic (PDL) edges: CUDA allows them only from a kernel node to a kernel node
        size_t ne = 0;
#if CUDART_VERSION >= 13000
        cudaGraphGetEdges(graph, nullptr, nullptr, nullptr, &ne);
#else
        cudaGraphGetEdges_v2(graph, nullptr, nullptr, nullptr, &ne);
#endif
        std::vector<cudaGraphNode_t> from(ne), to(ne);
        std::vector<cudaGraphEdgeData> ed(ne);
#if CUDART_VERSION >= 13000
        const cudaError_t ge = cudaGraphGetEdges(graph, from.data(), to.data(), ed.data(), &ne);
#else
        const cudaError_t ge = cudaGraphGetEdges_v2(graph, from.data(), to.data(), ed.data(), &ne);
#endif
        size_t prog = 0, bad = 0;
        for (size_t i = 0; ge == cudaSuccess && i < ne; ++i) {
            if (ed[i].type != cudaGraphDependencyTypeProgrammatic) continue;
            ++prog;
            cudaGraphNodeType ta, tb2;
            if (cudaGraphNodeGetType(from[i], &ta) != cudaSuccess || cudaGraphNodeGetType(to[i], &tb2) != cudaSuccess ||
                ta != cudaGraphNodeTypeKernel || tb2 != cudaGraphNodeTypeKernel)
                ++bad;
        }
        if (ge != cudaSuccess) cudaGetLastError();
        std::fprintf(stderr, "strata verify: %zu edges, %zu programmatic (PDL), %zu of them not kernel to kernel%s\n", ne,
                     prog, bad, ge != cudaSuccess ? " (the edge query failed)" : "");
#endif
    }
#endif
    unsigned long long iflags = 0;
#if !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL)
    if (graph_prio_on()) {   // STRATA_GRAPH_PRIO: the nodes run at their own (captured or repaired) priorities
        apply_node_priorities(graph, T);
        iflags = cudaGraphInstantiateFlagUseNodePriority;
    }
#endif
#if defined(STRATA_USE_HIP)
    if (env_on("STRATA_LAUNCH_PROBE")) {   // STRIX-TDR: how many nodes (about one AQL packet each) the window graph holds
        size_t nn = 0, nk = 0;
        hipGraphGetNodes(graph, nullptr, &nn);
        std::vector<hipGraphNode_t> nodes(nn);
        hipGraphGetNodes(graph, nodes.data(), &nn);
        for (hipGraphNode_t nd : nodes) {
            hipGraphNodeType ty;
            if (hipGraphNodeGetType(nd, &ty) == hipSuccess && ty == hipGraphNodeTypeKernel) ++nk;
        }
        std::fprintf(stderr, "strata tdr-probe: the %d-token window graph has %zu nodes, %zu of them kernels\n", T, nn, nk);
    }
#endif
#if defined(STRATA_Q4_LITE) && !defined(STRATA_USE_HIP) && !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_SYCL) && CUDART_VERSION >= 12030
    if (gdn_l2_bytes_ && !batch_rec_) {
        const size_t applied = set_gdn_l2_window(graph, ss_->gdn_state, gdn_l2_window_, gdn_l2_bytes_);
        std::fprintf(stderr, "strata verify: GDN L2 %zu of %zu bytes on %zu nodes, T=%d\n",
                     gdn_l2_bytes_, gdn_l2_window_, applied, T);
    }
#endif
    const bool made = instantiate_evicting(exec_t, graph, {}, "verify: instantiate: ", err, T, iflags);
    cudaGraphDestroy(graph);
    if (!made && capture_oom_ && split_topk_at_ && sel_long_) {
        // Drop only the optional linear graphs. Retry once using the ordinary bank.
        std::fprintf(stderr, "strata verify: no VRAM for split top-k at T=%d, disabling adaptive top-k\n", T);
        for (int t = 1; t <= max_t_; ++t) {
            for (cudaGraphExec_t* e : {&exec_[1][t], &exec_nr_[1][t]})
                if (*e != nullptr) {
                    (void) cudaGraphExecDestroy(*e);
                    *e = nullptr;
                }
            launched_[1][t] = launched_nr_[1][t] = false;
        }
        bp_state_.clear_solo_sel(1);
        split_topk_at_ = 0;
        sel_long_ = 0;
        capture_oom_ = false;
        err.clear();
        return capture(T, err);
    }
    if (!made) return false;
    if (last_rec_bitplane_ >= 0)
        bp_state_.record_solo(is_tree, ar_off_, sel_long_, T, last_rec_bitplane_ != 0);
    solo_layer_ar_captured_ = true;
    solo_layer_ar_active_ = layer_ar_.active;
    solo_layer_ar_mask_ = layer_ar_.mask;
    const cudaError_t ue = cudaGraphUpload(exec_t, cs_);
    const cudaError_t us = cudaStreamSynchronize(cs_);
    std::fprintf(stderr, "strata verify: captured the %d-token window (upload %s, sync %s) in %.1f ms\n", T,
                 cudaGetErrorString(ue), cudaGetErrorString(us),
                 std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - cap_t0).count());
    // The upload only warms the graph; the first launch does it otherwise. A failed one (out of memory on a full card)
    // must not stay pending: the next kernel wrapper's cudaGetLastError would read it and end the engine (#3702).
    if (ue != cudaSuccess || us != cudaSuccess) {
        (void) cudaGetLastError();
        std::fprintf(stderr, "strata verify: the %d-token window's upload was skipped (the first launch does it)\n", T);
    }
    return true;
}

bool Verifier::capture_commit(std::string& err) {
    if (commit_exec_ != nullptr) return true;
    using namespace strata::kernels;
    const ModelGeometry& g = *g_;
    SessionState& ss = *ss_;
    const QsaShapes s = shapes_of(g);
    const int64_t C = g.ssm_conv_channels, HV = g.ssm_v_heads, ID = g.idx_key_dim, MT = max_t_;
    const uint64_t gdn_floats = (uint64_t) g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size +
                                (uint64_t) g.ssm_conv_channels * (g.ssm_d_conv - 1);
    const int64_t TS = (s.idx_block - 1) * ID;
    const int64_t HS = (int64_t) NG_HIST * NG_HC_DIM;
    if (cudaStreamBeginCapture(cs_, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
        err = "verify: begin commit capture failed";
        return false;
    }
    bool ok = true;
    try {
        ss.flush_gdn_deferred(cs_);
        copy_i32_from_mapped(commit_, m_commit_, 2 + MT, cs_);
        int64_t qsa_index = 0, gdn_index = 0;
        for (int64_t l = 0; l < lb_; ++l) (is_qsa_layer(g, l) ? qsa_index : gdn_index) += 1;
        // engine-latency (STRATA_COMMIT_BATCH, default on; =0 keeps the per-layer loop): every GDN layer's conv history and
        // state in two launches instead of two per layer (~70 graph nodes fewer; the same arithmetic per layer, bitwise).
        // The commit runs between a window and the draft round, which on HIP waits for it.
#if defined(STRATA_GPU_METAL)   // no batched commit kernels on Metal: the per-layer loop (the Mac engine's gated path)
        static const bool commit_batch = false;
#else
        static const bool commit_batch = [] { const char* e = std::getenv("STRATA_COMMIT_BATCH"); return !e || e[0] != '0'; }();
#endif
#ifdef STRATA_WITH_LOOP
        const bool commit_loop_on = loop_adapter().loaded() && !bypass_loaded_;
        const bool commit_batch_eff = commit_batch && !commit_loop_on;
#endif
        bool gdn_batched = false;
#ifdef STRATA_WITH_LOOP
        if (commit_batch_eff) {
#else
        if (commit_batch) {
#endif
            int64_t n_gdn = 0;
            bool norms_ok = true;   // the per-layer loop checks each layer's ssm_norm.weight: keep that check
            for (int64_t l = lb_; l < le_ && norms_ok; ++l)
                if (!is_qsa_layer(g, l)) {
                    ++n_gdn;
                    norms_ok = need(LayerView(*wt_, l), "ssm_norm.weight", err) != nullptr;
                }
            if (!norms_ok) ok = false;
            else if (n_gdn > 0)
                gdn_batched = gdn_commit_layers(
                    ss.gdn_state + (size_t) (gdn_index - ss.gdn_ord0) * gdn_floats, (int64_t) gdn_floats,
                    (int64_t) g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size, qkv_L_ + (size_t) gdn_index * MT * C,
                    MT * C, h_L_ + (size_t) gdn_index * MT * C, MT * C, gate_L_ + (size_t) gdn_index * MT * HV,
                    beta_L_ + (size_t) gdn_index * MT * HV, MT * HV, (int) C, (int) g.ssm_k_heads, (int) HV, (int) MT,
                    (int) n_gdn, commit_, cs_);
        }
        // the QSA layers' tail restore + indexer append, one launch for all of them (one block per layer)
        bool qsa_batched = false;
#ifdef STRATA_WITH_LOOP
        if (commit_batch_eff && ok && !g_no_batch_kv) {
#else
        if (commit_batch && ok && !g_no_batch_kv) {
#endif
            QsaIndexerLayers il;
            int nq = 0;
            int64_t mc = -1;
            bool fits = true;
            for (int64_t l = lb_, qi = qsa_index; l < le_ && fits; ++l) {
                if (!is_qsa_layer(g, l)) continue;
                const WeightRef* wikn = need(LayerView(*wt_, l), "indexer.k_norm.weight", err);
                if (!wikn) { ok = false; fits = false; break; }
                const QsaState& st = ss.qsa_states[qi];
                if (nq >= QsaIndexerLayers::kMax || (mc >= 0 && st.max_cells != mc)) { fits = false; break; }
                mc = st.max_cells;
                il.gamma[nq] = (const float*) wikn->data;
                il.tail_src[nq] = tail_snap_ + (size_t) qi * TS;
                il.tail[nq] = st.idx_tail; il.dead[nq] = st.idx_dead; il.pooled[nq] = st.idx_pooled;
                il.block_pos[nq] = st.idx_block_pos;
                il.page_table[nq] = st.idx_pooled_shared ? st.page_table : nullptr;
                il.pooled_pages[nq] = (st.idx_pooled_shared && st.shared_kv && st.shared_kv->arena)
                                          ? st.shared_kv->arena->total_pages : 0;
                ++nq;
                ++qi;
            }
            if (ok && fits && nq > 0) {
                native_qsa_indexer_append_steps_layers(idx_raw_L_ + (size_t) qsa_index * MT * ID, MT * ID, commit_ + 2, 1,
                                                       (int) MT, 0, EPS, il, nq, s, mc, rope_scaling(), cs_);
                qsa_batched = true;
            }
        }
#ifdef STRATA_WITH_LOOP
        const auto commit_plan = (cyclic() && !bypass_loaded_)
                                     ? cyc_owner_steps()
                                     : build_loop_schedule(g.n_layers, g.qsa_interval, lb_, le_, bypass_loaded_);
        for (size_t sidx = 0; sidx < commit_plan.size() && ok; ++sidx) {
            const LoopStep& stp = commit_plan[sidx];
            const int64_t l = stp.layer;
#else
        for (int64_t l = lb_; l < le_ && ok; ++l) {
#endif
            const LayerView v(*wt_, l);
            if (is_qsa_layer(g, l) && qsa_batched) {
                ++qsa_index;
            } else if (!is_qsa_layer(g, l) && gdn_batched) {
                ++gdn_index;
            } else if (!is_qsa_layer(g, l)) {
#ifdef STRATA_WITH_LOOP
                const int64_t gi = stp.gdn_slot;
#endif
                if (MT > kVerifyMaxT) {   // gdn_step_norm_multi takes kVerifyMaxT tokens; gdn_commit_layers takes more
                    err = "verify commit: windows past " + std::to_string(kVerifyMaxT) + " tokens (--lookup-max-t) need "
                          "the batched GDN commit (unset STRATA_COMMIT_BATCH=0, STRATA_GDN_SPLIT, STRATA_GDN_COMMIT_SPLIT=0)";
                    ok = false;
                    break;
                }
                const WeightRef* wnm = need(v, "ssm_norm.weight", err);
                if (!wnm) { ok = false; break; }
#ifdef STRATA_WITH_LOOP
                float* state = ss.gdn_state + (size_t) (gi - ss.gdn_ord0) * gdn_floats;
#else
                float* state = ss.gdn_state + (size_t) (gdn_index - ss.gdn_ord0) * gdn_floats;
#endif
                float* conv = state + (uint64_t) g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size;
#ifdef STRATA_WITH_LOOP
                const float* qkv = qkv_L_ + (size_t) gi * MT * C;
#else
                const float* qkv = qkv_L_ + (size_t) gdn_index * MT * C;
#endif
                gdn_conv_commit(conv, qkv, (int) C, commit_, cs_);
#ifdef STRATA_WITH_LOOP
                gdn_step_norm_multi(state, h_L_ + (size_t) gi * MT * C, (int) C, gate_L_ + (size_t) gi * MT * HV,
                                    beta_L_ + (size_t) gi * MT * HV, z_, (const float*) wnm->data, EPS, y_dummy_,
#else
                gdn_step_norm_multi(state, h_L_ + (size_t) gdn_index * MT * C, (int) C, gate_L_ + (size_t) gdn_index * MT * HV,
                                    beta_L_ + (size_t) gdn_index * MT * HV, z_, (const float*) wnm->data, EPS, y_dummy_,
#endif
                                    (int) g.ssm_k_heads, (int) HV, (int) MT, commit_, cs_,
                                    (int) MT);   // S26: t_out_begin = MT - the replay's outputs (y_dummy_) are never read
                ++gdn_index;
            } else {
#ifdef STRATA_WITH_LOOP
                const int64_t qi = stp.qsa_slot;
                const QsaState& st = ss.qsa_states[qi];
#else
                const QsaState& st = ss.qsa_states[qsa_index];
#endif
                const WeightRef* wikn = need(v, "indexer.k_norm.weight", err);
                if (!wikn) { ok = false; break; }
#ifdef STRATA_WITH_LOOP
                copy_from_mapped(st.idx_tail, tail_snap_ + (size_t) qi * TS, TS, cs_);
#else
                copy_from_mapped(st.idx_tail, tail_snap_ + (size_t) qsa_index * TS, TS, cs_);
#endif
                const QsaIndexerBuffers ib{st.idx_tail, st.idx_dead, st.idx_pooled, st.idx_block_pos,
                                           st.idx_pooled_shared ? st.page_table : nullptr,
                                           (st.idx_pooled_shared && st.shared_kv && st.shared_kv->arena)
                                               ? st.shared_kv->arena->total_pages : 0};
                if (!g_no_batch_kv) {
#ifdef STRATA_WITH_LOOP
                    native_qsa_indexer_append_steps(idx_raw_L_ + (size_t) qi * MT * ID, commit_ + 2, 1, (int) MT, 0,
#else
                    native_qsa_indexer_append_steps(idx_raw_L_ + (size_t) qsa_index * MT * ID, commit_ + 2, 1, (int) MT, 0,
#endif
                                                    (const float*) wikn->data, EPS, ib, s, st.max_cells, rope_scaling(), cs_);
                } else {
                    for (int64_t t = 0; t < MT; ++t)
#ifdef STRATA_WITH_LOOP
                        native_qsa_indexer_append(idx_raw_L_ + (size_t) (qi * MT + t) * ID, commit_ + 2 + t, 0,
#else
                        native_qsa_indexer_append(idx_raw_L_ + (size_t) (qsa_index * MT + t) * ID, commit_ + 2 + t, 0,
#endif
                                                  (const float*) wikn->data, EPS, ib, s, st.max_cells,
                                                  rope_scaling(), cs_);
                }
                ++qsa_index;
            }
        }
        if (ok && ss.ple.ready() && ple_stage()) copy_indexed(ss.ple.hist, hist_snap_, HS, commit_ + 1, HS, cs_);
    } catch (const std::exception& e) {
        err = std::string("verify commit: ") + e.what();
        ok = false;
    }
    cudaGraph_t graph = nullptr;
    const cudaError_t ce = cudaStreamEndCapture(cs_, &graph);
    if (!ok) {
        if (graph) cudaGraphDestroy(graph);
        return false;
    }
    if (ce != cudaSuccess) {
        if (graph) cudaGraphDestroy(graph);
        err = std::string("verify: commit capture: ") + cudaGetErrorString(ce);
        return false;
    }
    // (through the same path as the window graphs: on a full card it frees older batch layouts and retries, and the error
    // it reports is the instantiate's own)
    const bool made = instantiate_evicting(commit_exec_, graph, {}, "verify: commit instantiate: ", err, 0);
    cudaGraphDestroy(graph);
    return made;
}

void Verifier::stage_inputs(int T, const int32_t* tokens, int64_t pos0) {
    using namespace strata::kernels;
    const ModelGeometry& g = *g_;
    const QsaShapes s = shapes_of(g);
    int32_t* const pk = h_pos_ + (size_t) max_t_ * g.n_head;
    int32_t* const pi = pk + (size_t) max_t_ * g.n_head_kv;
    if (active_tree16_ != nullptr) {
        strata::spec::pack_tree16_dfs_ops(active_tree16_->parent, T, h_tree_parent_ + kTreeCap);
        for (int t = 0; t < T; ++t) {
            h_tok_[t] = tokens[t];
            h_tree_parent_[t] = active_tree16_->parent[t];
            h_tree_anc_[t] = active_tree16_->anc_mask[t];
            int32_t* const st = h_step_ + t * kStepCount;
            st[kStepPos] = (int32_t) (pos0 + t);
            st[kStepNKv] = (int32_t) pos0;
            st[kStepNBid] = (int32_t) (pos0 / s.idx_block);
            const int64_t wh = std::min<int64_t>(qsa_selection_width(pos0, s),
                                                 cap_ - (int64_t) (active_tree16_->depth[t] + 1));
            st[kStepWidth] = (int32_t) std::max<int64_t>(0, wh);
            const int32_t pos_t = (int32_t) (pos0 + active_tree16_->depth[t]);
            for (int64_t h = 0; h < g.n_head; ++h) h_pos_[t * g.n_head + h] = pos_t;
            for (int64_t h = 0; h < g.n_head_kv; ++h) pk[t * g.n_head_kv + h] = pos_t;
            for (int64_t h = 0; h < g.idx_q_heads; ++h) pi[t * g.idx_q_heads + h] = pos_t;
        }
    } else if (active_tree_ != nullptr) {
        strata::spec::pack_tree_dfs_ops(active_tree_->parent, T, h_tree_parent_ + kTreeCap);
        for (int t = 0; t < T; ++t) {
            h_tok_[t] = tokens[t];
            h_tree_parent_[t] = active_tree_->parent[t];
            h_tree_anc_[t] = active_tree_->anc_mask[t];
            int32_t* const st = h_step_ + t * kStepCount;
            st[kStepPos] = (int32_t) (pos0 + t);
            st[kStepNKv] = (int32_t) pos0;
            st[kStepNBid] = (int32_t) (pos0 / s.idx_block);
            const int64_t wh = std::min<int64_t>(qsa_selection_width(pos0, s),
                                                 cap_ - (int64_t) (active_tree_->depth[t] + 1));
            st[kStepWidth] = (int32_t) std::max<int64_t>(0, wh);
            const int32_t pos_t = (int32_t) (pos0 + active_tree_->depth[t]);
            for (int64_t h = 0; h < g.n_head; ++h) h_pos_[t * g.n_head + h] = pos_t;
            for (int64_t h = 0; h < g.n_head_kv; ++h) pk[t * g.n_head_kv + h] = pos_t;
            for (int64_t h = 0; h < g.idx_q_heads; ++h) pi[t * g.idx_q_heads + h] = pos_t;
        }
    } else {
        for (int t = 0; t < T; ++t) {
            h_tok_[t] = tokens[t];
            qsa_step_fill(h_step_ + t * kStepCount, pos0 + t, s);
            const int32_t pos_t = (int32_t) (pos0 + t);
            for (int64_t h = 0; h < g.n_head; ++h) h_pos_[t * g.n_head + h] = pos_t;
            for (int64_t h = 0; h < g.n_head_kv; ++h) pk[t * g.n_head_kv + h] = pos_t;
            for (int64_t h = 0; h < g.idx_q_heads; ++h) pi[t * g.idx_q_heads + h] = pos_t;
        }
    }
#ifdef STRATA_WITH_LOOP
    if (h_cd_omega_ != nullptr) {
        const auto& la = strata::kernels::loop_adapter();
        const float om = (la.loaded() && !bypass_loaded_) ? (loop_req_set_ ? loop_cd_omega_ : la.cd_omega) : 0.0f;
        const bool th = loop_req_set_ ? loop_cd_thinking_ : la.cd_thinking;
        strata::kernels::loop_cd_fill_omega(tokens, T, om, th, la.think_start_id, la.think_end_id,
                                            loop_cd_in_thinking_, h_cd_omega_);
    }
#endif
    *(volatile uint32_t*) h_seq_ = 0;
    *(volatile uint32_t*) h_flag_ = 0;
    *(volatile uint32_t*) h_flagA_ = 0;
    *(volatile uint32_t*) h_flagB_ = 0;
    if (h_dev_skip_ != nullptr && dev_skip_n_ > 0) std::memset(h_dev_skip_, 0, dev_skip_n_ * sizeof(uint32_t));
    // the overlapped split: the next stage's graph is launched after this, and must see THIS window's raise
    if (hflag_out_h_ != nullptr) *(volatile uint32_t*) hflag_out_h_ = 0;
    if (herr_h_ != nullptr) *(volatile uint32_t*) herr_h_ = 0;
    if (hdrop_h_ != nullptr) *(volatile uint32_t*) hdrop_h_ = (g_test_drop > 0 && windows + 1 == g_test_drop) ? 1u : 0u;
    std::atomic_thread_fence(std::memory_order_seq_cst);
    strata_store_fence();
    last_t_ = T;
    if (rs_on_ && T >= 1 && T <= 16) ++rs_win_[T];
    last_pos0_ = pos0;
    for (int t = 0; t < T; ++t) last_tokens_[t] = tokens[t];
    staged_ = true;
}

void Verifier::collect_profile() {
    cudaMemcpy(prof_h_.data(), prof_, prof_h_.size() * 8, cudaMemcpyDeviceToHost);
    accumulate_profile(prof_h_.data());
}

void Verifier::accumulate_profile(const unsigned long long* stamps) {
    double before[2][kProfPer];
    std::memcpy(before, prof_sum_, sizeof before);
    accumulate_profile_inner(stamps);
    if (last_t_ >= 1 && last_t_ <= strata::kernels::kVerifyLongT) {
        if (prof_t_sum_.empty()) prof_t_sum_.assign((size_t) strata::kernels::kVerifyLongT + 1, {});
        for (int k = 0; k < 2; ++k)
            for (int i = 0; i < kProfPer; ++i) prof_t_sum_[(size_t) last_t_][k][i] += prof_sum_[k][i] - before[k][i];
        ++prof_t_win_[last_t_];
    }
}

void Verifier::accumulate_profile_inner(const unsigned long long* stamps) {
    const ModelGeometry& g = *g_;
    const int64_t L = g.n_layers;
    auto at = [&](int64_t l, int i) { return stamps[(size_t) (l * kProfPer + i)]; };
    // D8: the derived columns below read stamps the hc-read kernels write themselves or the next
    // layer's first.  A slot no kernel stamped is 0 and its unsigned difference wrapped to ~1e19 ns -
    // which is why (gap)/head/hc0 printed ~1e14 ms per window.  A missing or out-of-order stamp now
    // contributes nothing.
    const auto gap = [](unsigned long long to, unsigned long long from) {
        return (from != 0 && to != 0 && to >= from) ? (double) (to - from) : 0.0;
    };
    // only this stage's layers [lb_, le_) are ever stamped (a layer split); the head only on the last stage
    for (int64_t l = lb_; l < le_; ++l) {
        const int kind = is_qsa_layer(g, l) ? 1 : 0;
        unsigned long long prev = at(l, 0);
        for (int i = 1; i <= 24; ++i) {
            const unsigned long long x = at(l, i);
            if (x == 0 || x < prev) continue;
            prof_sum_[kind][i] += (double) (x - prev);
            prev = x;
        }
        {   // the FFN-side read split: 30 and 31 mark the starts of down and up, 32 ends the read
            const double n1 = gap(at(l, 30), at(l, 16)), d1 = gap(at(l, 31), at(l, 30)), u1 = gap(at(l, 32), at(l, 31));
            if (n1 > 0 && d1 > 0 && u1 > 0) {
                prof_sum_[kind][30] += n1;
                prof_sum_[kind][31] += d1;
                prof_sum_[kind][32] += u1;
                prof_sum_[kind][17] -= gap(at(l, 32), at(l, 16));
            }
            const double rt = gap(at(l, 33), at(l, 32));   // of what is left of 17: the projection + top-k
            if (u1 > 0 && rt > 0) { prof_sum_[kind][33] += rt; prof_sum_[kind][17] -= rt; }
        }
        if (l + 1 < le_) prof_sum_[kind][25] += gap(at(l + 1, 0), at(l, 24));
        const double dn = gap(at(l, 27), at(l, 0)), dd = gap(at(l, 28), at(l, 27)), du = gap(at(l, 1), at(l, 28));
        if (dn > 0 && dd > 0 && du > 0) {   // the split exists: show it split, not twice
            prof_sum_[kind][27] += dn;      // hc-read0: layer entry to down (includes any PLE work)
            prof_sum_[kind][28] += dd;      //           down
            prof_sum_[kind][29] += du;      //           up (through both halves, as before)
            prof_sum_[kind][1] -= gap(at(l, 1), at(l, 0));   // (hc-read0 shown split)
        }
    }
    if (le_ == L) prof_sum_[0][26] += gap(at(L, 1), at(L, 0));
    ++prof_windows_;
}

// 0.1.43 (STRATA_ADAPT_OVERLAP): hold the host until the adaptive tier's copies up to `layer` have landed.  The wait
// is a spin on an atomic the copy stream's host functions raise (no driver call here); 20 s is the window's own limit.
bool Verifier::adapt_gate_wait(int32_t layer, std::string& err) {
    const Clock::time_point t0 = Clock::now();
    uint32_t spins = 0;
    // each tier's counter climbs to the last layer it swaps this round, so an all-layers wait asks for that layer
    const AdaptGate& ag = *adapt_gate_;
    const int32_t want = std::min(layer, ag.last), want_peer = std::min(layer, ag.peer_last);
    const bool wait_main = ag.last >= 0 && ((size_t) layer >= ag.has.size() || ag.has[(size_t) layer] != 0);
    const bool wait_peer = ag.peer_last >= 0 && ((size_t) layer >= ag.peer_has.size() || ag.peer_has[(size_t) layer] != 0);
    bool announced = false;   // the watchdog's label is set only once the wait really starts: no cost when the copies landed
    while ((wait_main && ag.reached() < want) || (wait_peer && ag.peer_reached() < want_peer)) {
        if (!announced) {
            progress_at("verify window: waiting for the adaptive tier's copies of layer", layer);
            announced = true;
        }
        strata_cpu_pause();
        if ((++spins & 1023u) != 0) continue;
        if (Clock::now() - t0 > std::chrono::seconds(20)) {
            // the release drains the window's own streams, never the tier's copy stream: say so, and hand out the
            // gate's words and this window's GPU breadcrumbs (STRATA_VERIFY_TRACE) - the last landed layer is the
            // exact place the stream stopped, which the released window's error line alone never told (#2188's class)
            const int32_t reach = adapt_gate_->reached(), land = adapt_gate_->landed.load();
            const int32_t hl = adapt_gate_->hland != nullptr ? *adapt_gate_->hland : -2;
            if (g_trace) trace_ev("GATE-TIMEOUT", -1, layer, reach);
            std::fprintf(stderr, "strata verify: the adaptive gate waited %lld ms for layer %d: reached %d "
                                 "(atomic %d, copy signal %d) - the tier's copy stream was not drained by the release\n",
                         (long long) ms_since(t0), (int) layer, (int) reach, (int) land, (int) hl);
            if (g_trace) trace_dump(stderr);
            err = "verify: the adaptive tier's copies for layer " + std::to_string(layer) + " never landed" +
                  released_note(release_gpu_waits(5000)) +
                  " (the copy stream itself is not drained: reached " + std::to_string(reach) + " of " +
                  std::to_string(layer) + ", STRATA_VERIFY_TRACE=1 prints where the stream stopped)";
            std::fflush(stderr);
            return false;
        }
    }
    ms_gate += ms_since(t0);
    return true;
}

bool Verifier::handoff_failed(std::string& err) const {
    if (herr_h_ == nullptr || *(const volatile uint32_t*) herr_h_ == 0) return false;
    err = "verify: layer split: the hand-off into layer " + std::to_string(lb_) + " did not arrive within " +
          std::to_string(g_split_wait_ns / 1000000ull) + " ms (STRATA_SPLIT_WAIT_MS); the window was not used. "
          "STRATA_SPLIT_OVERLAP=0 runs the serial order";
    trace_ev("HANDOFF-TIMEOUT", -1, lb_, (int64_t) (g_split_wait_ns / 1000000ull));
    return true;
}

bool Verifier::chain_overlap() const {
#ifdef STRATA_WITH_LOOP
    return next_ != nullptr && !cyclic() && hflag_out_h_ != nullptr && hflag_out_d_ != nullptr && hcount_d_ != nullptr &&
#else
    return next_ != nullptr && hflag_out_h_ != nullptr && hflag_out_d_ != nullptr && hcount_d_ != nullptr &&
#endif
           next_->hflag_in_h_ == hflag_out_h_ && next_->device_ != device_ && !next_->ple_stage();
}

bool Verifier::prelaunch(int T, const int32_t* tokens, int64_t pos0, std::string& err) {
    const OnDevice on_device(device_);
    prelaunched_ = 0;
    sel_long_ = select_long_on() && pos0 + T >= select_long_at() ? 1 : 0;   // the variant the previous stage captured
    cudaGraphExec_t exec_t = ar_off_ ? exec_nr_[sel_long_][T] : exec_[sel_long_][T];   // #871: the variant the previous stage refreshed
    if (T < 1 || T > max_t_ || exec_t == nullptr) { err = "verify: prelaunch before the window was captured"; return false; }
    if (released_.load()) { err = "verify: an earlier window never finished on the GPU (#267); restart the engine"; return false; }
    if (pos0 + T > ss_->qsa_states[ss_->qsa_primary()].max_cells) { err = "verify: the window runs past the context"; return false; }
    if (ss_->shared_kv && !shared_kv_prepare_write(*ss_, pos0, T, (void*) cs_, err)) return false;
    const Clock::time_point t0 = Clock::now();
    stage_inputs(T, tokens, pos0);
    if (trace_h_ != nullptr) std::memset(trace_h_, 0, trace_n_ * 8);
    std::atomic_thread_fence(std::memory_order_seq_cst);
    trace_ev("WINDOW-PRE", -1, -1, pos0 * 16 + T);
    ms_host += ms_since(t0);
    if (h_bal_ != nullptr) std::memset(h_bal_, 0, (size_t) bal_p_.size() * 4 * 8);   // this window's stamps only
    if ((ar_on() || layer_ar_.active) && h_plan_err_ != nullptr) *(volatile uint32_t*) h_plan_err_ = 0;
    // 0.1.43: the same gate run() applies before it launches (the adaptive tier's copies land first)
    if (adapt_gate_ != nullptr && adapt_gate_->active.load(std::memory_order_acquire) && (ar_on() || layer_ar_.active) &&
        !adapt_gate_wait((int32_t) g_->n_layers, err)) return false;
    strata::dispatch::Stats::get().graph_launch(T, ar_on() ? 0 : 1);
    bp_state_.select_solo(/*is_tree=*/false, ar_off_, sel_long_, T);
    const cudaError_t le = cudaGraphLaunch(exec_t, cs_);
    trace_ev("LAUNCHED", -1, -1, (int64_t) le);
    if (le != cudaSuccess) { err = std::string("verify: launch: ") + cudaGetErrorString(le); return false; }
    (void) cudaStreamQuery(cs_);
    prelaunched_ = T;
    return true;
}

#if defined(STRATA_GPU_METAL)
// #879's device row check on the Metal port: CUDA scans every head window's logits rows in the graph
// (logits_nonfinite_rows); the port has no such kernel, and its samplers answer the CUDA final reduction's own
// rule for a row with no finite candidate (token 0, sampler.cu's "the serial version answered 0"), so the pick
// cannot carry the fact.  The rows stand in unified memory after the window (window_logits): read the same fact
// from the host before the serve loop emits anything.  The test is the CUDA kernel's, bit for bit: a value whose
// exponent is all ones (NaN, +inf, -inf) marks the row.
static bool metal_scan_rows(void* metal, int T, int64_t n_vocab, uint8_t* rows_out) {
    bool any = false;
    const int lim = T < (int) strata::kernels::kVerifyMaxT ? T : (int) strata::kernels::kVerifyMaxT;
    for (int t = 0; t < lim; ++t) {
        const float* row = strata::metal_engine::window_logits(metal, t);
        if (row == nullptr) continue;   // (a window without a head for that row checks nothing)
        // the same bit test, as a branch-free reduction over blocks of 4096 values (the compiler turns it into NEON;
        // the per-value early exit kept it scalar): one decode window's rows cost about 1.5% of the M5 Max's decode otherwise
        typedef uint32_t __attribute__((may_alias)) u32_alias;
        const u32_alias* u = reinterpret_cast<const u32_alias*>(row);
        for (int64_t i0 = 0; i0 < n_vocab; i0 += 4096) {
            const int64_t i1 = i0 + 4096 < n_vocab ? i0 + 4096 : n_vocab;
            uint32_t hit = 0;
            for (int64_t i = i0; i < i1; ++i) hit |= (uint32_t) ((u[i] & 0x7f800000u) == 0x7f800000u);
            if (hit) { rows_out[t] = 1; any = true; break; }
        }
    }
    return any;
}
// fold a scan's rows into the note_nonfinite fact (the first flagged row wins, as the CUDA mask reads it)
static inline void metal_fold_nf(const uint8_t* scan_rows, bool scan_any, int T, const int64_t* pos_b, int64_t pos0,
                                 uint8_t* rows_out, int& row_out, int64_t& pos_out) {
    if (!scan_any) return;
    const int lim = T < (int) strata::kernels::kVerifyMaxT ? T : (int) strata::kernels::kVerifyMaxT;
    for (int t = 0; t < lim; ++t) rows_out[t] |= scan_rows[t];
    row_out = -1;
    for (int t = 0; t < lim && row_out < 0; ++t)
        if (rows_out[t]) row_out = t;
    if (row_out >= 0) pos_out = pos_b != nullptr ? pos_b[row_out] : pos0 + row_out;
}
#endif

bool Verifier::run(int T, const int32_t* tokens, int64_t pos0, PoolMultiFn pool, void* user, int32_t* out,
                   std::string& err) {
    if (ss_ == nullptr || ss_->meta_only) {
        err = "verify: solo run() cannot execute on a metadata-only session (use run_slot_rows)";
        return false;
    }
    const bool measure = spec_measure_;
    // Clear this borrow and propagated stage borrows on every exit.
    struct ProposalBorrow {
        Verifier* verifier;
        bool active;
        ~ProposalBorrow() { if (active) verifier->set_spec_q(nullptr, 0); }
    } proposal_borrow{this, measure};
    if (measure && (T < 1 || T > strata::kernels::kVerifyMaxT ||
                    spec_nq_ < 0 || spec_nq_ > T || (spec_nq_ > 0 && spec_q_ == nullptr))) {
        err = "verify: proposal row count/pointer is invalid"; return false;
    }
    if (measure && (!head_sampling_ || sampling_.greedy || sampling_.temperature <= 0.0f)) {
        err = "verify: proposal requires sampled head"; return false;
    }
#if defined(STRATA_GPU_METAL)
    if (measure) { err = "verify: proposal unsupported on Metal"; return false; }
    (void) pool;
    (void) user;
    {   // a sampled, penalised or biased request: the head rows are sampled on the GPU (metal/kernels/sample.metal), Philox(seed, pos0 + t) as the CUDA head
        const bool sampled_m = !sampling_.greedy && sampling_.temperature > 0.0f;
        if (head_sampling_ && (sampled_m || hist_d_ != nullptr || sampling_.logit_bias != nullptr)) {
            strata::kernels::SamplerParams sp_m = sampling_;
            sp_m.counter = (uint64_t) pos0;
            strata::metal_engine::window_set_sampling(metal_, &sp_m, hist_d_, hist_len_);
        } else {
            strata::metal_engine::window_set_sampling(metal_, nullptr, nullptr, 0);
        }
    }
    strata::metal_engine::window_set_token_mask(metal_, tmask_, tmask_words_, tmask_rows_);
    struct MetalMaskBorrow {
        void* window;
        ~MetalMaskBorrow() { strata::metal_engine::window_set_token_mask(window, nullptr, 0, 0); }
    } mask_borrow{metal_};
    if (!strata::metal_engine::window_run(metal_, T, tokens, pos0, head_sampling_, out, err)) return false;
    // #879 on Metal: the CUDA path records the fact with its device row check inside run(); this branch returned
    // before note_nonfinite, so a window whose logits had gone non-finite streamed the sampler's token-0 "no
    // candidate" answer forever.  The port has no device kernel; the head rows stand in unified memory after the
    // window and carry the same fact (metal_scan_rows, the CUDA kernel's bit test).  note_nonfinite resets and
    // honours the guard switch; the fold adds the scan's rows after it.
    last_pos0_ = pos0;   // (before note_nonfinite: its position of a flagged row is last_pos0_ + row, as on CUDA)
    note_nonfinite(T, nullptr);
    uint8_t nf_scan[strata::kernels::kVerifyMaxT] = {};
    const bool nf_any = nan_guard_on() && last_stage() && metal_scan_rows(metal_, T, n_vocab_, nf_scan);
    metal_fold_nf(nf_scan, nf_any, T, nullptr, pos0, nf_rows_, nf_row_, nf_pos_);
    progress_at("decode");   // (as the CUDA / HIP path's end of run(): a finished window is progress for the serve watchdog)
    progress_beat();
    return true;
#endif
    using namespace strata::kernels;
    const OnDevice on_device(device_);
    last_batch_ = false;
    split_logits_materialized_ = false;
    bp_state_.reset_materialized();
#ifdef STRATA_WITH_LOOP
    // a cyclic split: which hop of the itinerary this call runs (the caller enters at the first)
    const int hop = (cyclic() && !bypass_loaded_) ? (cyc_entered_ ? cyc_hop_ : 0) : -1;
    cyc_entered_ = false;
    if (hop >= 0) {
        if (hop >= (int) cyc_hops_->size() || (*cyc_hops_)[(size_t) hop].ver != this) {
            err = "verify: the cyclic split's itinerary does not start on this stage";
            return false;
        }
        cyc_visit_ = (*cyc_hops_)[(size_t) hop].visit;
        cyc_select(cyc_visit_);
    }
    const LoopVisit* cvis = hop >= 0 ? &cyc_visits_[(size_t) cyc_visit_] : nullptr;
#endif
    if (T < 1 || T > max_t_) { err = "verify: window size out of range"; return false; }
    // a layer split's hand-off buffers hold kVerifyMaxT rows
    if (T > kVerifyMaxT && (next_ != nullptr || lb_ > 0)) { err = "verify: windows past 8 tokens need one stage"; return false; }
    if (released_.load()) { err = "verify: an earlier window never finished on the GPU (#267); restart the engine"; return false; }
    const ModelGeometry& g = *g_;
    SessionState& ss = *ss_;
    if (pos0 + T > ss.qsa_states[ss.qsa_primary()].max_cells) { err = "verify: the window runs past the context"; return false; }
    // the overlapped split launched this stage's window already: keep the graph variant (#871) chosen for it then,
    // or this thread would serve the window as the other variant
    const bool pre = prelaunched_ == T;
    prelaunched_ = 0;
    if (!pre && ss.shared_kv && !shared_kv_prepare_write(ss, pos0, T, (void*) cs_, err)) return false;
    if (!pre && pre_launch_ && !pre_launch_(cs_, err)) return false;   // (a prelaunched window's was served with the first stage's)
    if (!pre) refresh_ar();
    // Layer splits keep their existing STRATA_SELECT_LONG choice on every stage.
    sel_long_ = select_graph(pos0, T, true);
    // If a solo graph for T was previously captured with bit-plane argmax (e.g. warmup or greedy request)
    // and this request needs full logits (sampled T>0, penalties, logit bias, or token mask), evict ONLY
    // that cached entry so capture(T) records the direct full-logits head instead of paying for both heads.
#if defined(STRATA_Q4_LITE) && defined(STRATA_Q4_SM120_FILL)
    if (!pre && !has_active_tree() && le_ == g.n_layers && head_ != nullptr && (head_->bitplane() != nullptr || strata::kernels::head_wide_mode() > 0)) {
#else
    if (!pre && !has_active_tree() && le_ == g.n_layers && head_ != nullptr && head_->bitplane() != nullptr) {
#endif
        const bool req_full_logits = (tmask_ != nullptr && head_logits_ != nullptr && n_vocab_ > 0) ||
                                     (head_sampling_ &&
                                      ((!sampling_.greedy && sampling_.temperature > 0.0f) ||
                                       hist_d_ != nullptr || sampling_.logit_bias != nullptr));
        if (req_full_logits && bp_state_.solo.get(ar_off_, sel_long_, T)) {
            cudaGraphExec_t& ex = ar_off_ ? exec_nr_[sel_long_][T] : exec_[sel_long_][T];
            if (ex != nullptr) {
                (void) cudaGraphExecDestroy(ex);
                ex = nullptr;
            }
            (ar_off_ ? launched_nr_ : launched_)[sel_long_][T] = false;
            bp_state_.clear_solo_entry(ar_off_, sel_long_, T);
        }
    }
    if (!capture(T, err)) return false;
    if (has_active_tree()) {
        if (!capture_commit_tree(err)) return false;
    } else {
        if (!capture_commit(err)) return false;
    }
#if defined(STRATA_Q4_LITE) && !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL)
    // TP=2 Rank 0: pre-capture Rank 1's graph on its worker thread if needed, then launch Rank 1 concurrently!
    struct Tp2RunGuard {
        Tp2Worker* w = nullptr;
        bool submitted = false;
        bool ok = true;
        std::string err1;
        void finish() {
            if (submitted && w != nullptr) {
                w->wait();
                submitted = false;
            }
        }
        ~Tp2RunGuard() { finish(); }
    } tp2_guard;
    if (tp2_rank_ == 0 && tp2_peer_ != nullptr && tp2_worker_ != nullptr) {
        const strata::spec::TreePlan* t_plan = active_tree_;
        const strata::spec::TreePlan16* t_plan16 = active_tree16_;
        const bool is_t = (t_plan != nullptr || t_plan16 != nullptr);
        const bool ready1 = is_t ? tp2_peer_->tree_graph_ready(T, sel_long_) : tp2_peer_->linear_graph_ready(T, sel_long_);
        if (!ready1) {
            bool cap_ok = false;
            std::string cap_err;
            tp2_worker_->run([&] { cap_ok = tp2_peer_->tp2_prepare_capture(T, pos0, cap_err, t_plan, t_plan16); });
            if (!cap_ok) { err = "verify TP2 rank 1 capture: " + cap_err; return false; }
        }
        tp2_guard.w = tp2_worker_;
        tp2_guard.submitted = true;
        Verifier* p1 = tp2_peer_;
        if (t_plan16 != nullptr) {
            tp2_worker_->submit([&tp2_guard, p1, T, t_plan16, pos0] {
                tp2_guard.ok = p1->run_tree16(T, *t_plan16, pos0, nullptr, nullptr, nullptr, tp2_guard.err1);
            });
        } else if (t_plan != nullptr) {
            tp2_worker_->submit([&tp2_guard, p1, T, t_plan, pos0] {
                tp2_guard.ok = p1->run_tree(T, *t_plan, pos0, nullptr, nullptr, nullptr, tp2_guard.err1);
            });
        } else {
            tp2_worker_->submit([&tp2_guard, p1, T, tokens, pos0] {
                tp2_guard.ok = p1->run(T, tokens, pos0, nullptr, nullptr, nullptr, tp2_guard.err1);
            });
        }
    }
#endif
    const bool chain = chain_overlap();
    if (chain) {   // capture the next stage's window here, on this thread, so the helper only stages and launches
        const OnDevice on_next(next_->device_);
        next_->refresh_ar();                     // #871: the variant its prelaunch and its run() will both use
        next_->sel_long_ = sel_long_;
        if (!next_->capture(T, err) || !next_->capture_commit(err)) return false;
    }
    VDBG("captured; staging\n");
    const Clock::time_point t0 = Clock::now();
    if (!pre && !staged_) stage_inputs(T, tokens, pos0);
    staged_ = false;
#ifdef STRATA_WITH_LOOP
    const bool do_ple = ss.ple.ready() && ple_stage() && (cvis == nullptr || cvis->ple);
#else
    const bool do_ple = ss.ple.ready() && ple_stage();
#endif
    uint32_t ple_rows[kVerifyLongT * PLE_N_HEADS];
    if (do_ple) {
        if (has_active_tree()) {
            const int32_t* tpar = active_tree16_ ? active_tree16_->parent : active_tree_->parent;
            for (int u = 0; u < T; ++u) {
                const int p1 = tpar[u];
                int32_t prev[2];
                if (p1 < 0) {
                    prev[0] = ss.ple_prev[0];
                    prev[1] = ss.ple_prev[1];
                } else {
                    const int p2 = tpar[p1];
                    prev[0] = (p2 < 0) ? ss.ple_prev[1] : tokens[p2];
                    prev[1] = tokens[p1];
                }
                ngram_rows(&tokens[u], prev, 1, ss.ple.consts, ple_rows + u * PLE_N_HEADS);
#if defined(STRATA_Q4_LITE) && !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL)
                if (tp2_rank_ != 1)
#endif
                ss.ple.table->prefetch_rows(ple_rows + u * PLE_N_HEADS);
            }
        } else {
            int32_t prev[2] = {ss.ple_prev[0], ss.ple_prev[1]};
            for (int t = 0; t < T; ++t) {
                ngram_rows(&tokens[t], prev, 1, ss.ple.consts, ple_rows + t * PLE_N_HEADS);
                prev[0] = prev[1];
                prev[1] = tokens[t];
#if defined(STRATA_Q4_LITE) && !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL)
                if (tp2_rank_ != 1)
#endif
                ss.ple.table->prefetch_rows(ple_rows + t * PLE_N_HEADS);
            }
        }
    }
#if defined(STRATA_VERIFY_HGL)
    std::optional<HostGraphLaunch> launch_o;   // (not set when the previous stage launched this window already)
#endif
    const bool test_stall = g_test_stall > 0 && windows + 1 == g_test_stall;   // #267 test hook (off: false)
    bool flag_raised = false;   // the PLE flag went up before the launch (early_ple_flag_mode)
    bool& graph_launched = has_active_tree()
        ? (ar_off_ ? launched_tree_nr_[sel_long_][T] : launched_tree_[sel_long_][T])
        : (ar_off_ ? launched_nr_[sel_long_][T] : launched_[sel_long_][T]);
#ifdef STRATA_WITH_LOOP
    const bool dev_pcie_run = device_pcie_fill_active(/*batch_rec=*/false, active_tree_ != nullptr,
                                                      loop_adapter().loaded() && !bypass_loaded_);
#else
    const bool dev_pcie_run = device_pcie_fill_active(/*batch_rec=*/false, active_tree_ != nullptr, /*loop_on=*/false);
#endif
    const bool layer_ar_ple = strata::core::layer_ar_pre_gather_ple(layer_ar_, ar_on(), do_ple);
    if (!pre && ar_on() && !test_stall && (early_ple_flag_mode() == 1 || (early_ple_flag_mode() == 2 && !graph_launched))) {
        if (do_ple) {
            const Clock::time_point tp = Clock::now();
            if (!ss.ple.table->gather_batch(ple_rows, (size_t) T, h_ple_, err)) return false;
            std::atomic_thread_fence(std::memory_order_seq_cst);
            strata_store_fence();
            ms_host += ms_since(tp);
        }
        *(volatile uint32_t*) h_flag_ = 1;
        flag_raised = true;
    } else if (!pre && (peer_autonomous_ || dev_pcie_run || layer_ar_ple) && do_ple) {
        const Clock::time_point tp = Clock::now();
        if (!ss.ple.table->gather_batch(ple_rows, (size_t) T, h_ple_, err)) return false;
        std::atomic_thread_fence(std::memory_order_seq_cst);
        strata_store_fence();
        ms_host += ms_since(tp);
    }
    static const bool probe_on = env_on("STRATA_LAUNCH_PROBE");
    static std::atomic<int> probe_count{0};
    const int probe_idx = probe_on && !pre ? probe_count.fetch_add(1) : -1;
    const bool probe_this = probe_idx >= 0 && probe_idx < 12;
    Clock::time_point probe_t0 = Clock::now();
    if (!pre) {
        if (trace_h_ != nullptr) std::memset(trace_h_, 0, trace_n_ * 8);   // #649: this window's breadcrumbs only
        std::atomic_thread_fence(std::memory_order_seq_cst);
        trace_ev("WINDOW", -1, -1, pos0 * 16 + T);
        ms_host += ms_since(t0);
        VDBG("staged; launching\n");
        if (h_bal_ != nullptr) std::memset(h_bal_, 0, (size_t) bal_p_.size() * 4 * 8);   // this window's stamps only
        if ((ar_on() || layer_ar_.active) && h_plan_err_ != nullptr) *(volatile uint32_t*) h_plan_err_ = 0;
        // 0.1.43: with the all-resident graph the host serves no layer, so nothing can hold a layer back: every copy first
        if (adapt_gate_ != nullptr && adapt_gate_->active.load(std::memory_order_acquire) && (ar_on() || layer_ar_.active) &&
            !adapt_gate_wait((int32_t) g.n_layers, err)) return false;
#if defined(STRATA_VERIFY_HGL)
        // A blocking instrumented launch cannot also serve the graph's CPU doorbells.
        // #10734: on gfx906 (MI50 / Radeon VII / RX 580) default ON unless STRATA_VERIFY_ASYNC_LAUNCH=0 to prevent 60s queue stalls.
        static const bool threaded_launch = [] {
            const char* value = std::getenv("STRATA_VERIFY_ASYNC_LAUNCH");
#if defined(STRATA_HIP_GFX906)
            return value == nullptr || value[0] != '0';
#else
            return value != nullptr && value[0] == '1';
#endif
        }();
        strata::dispatch::Stats::get().graph_launch(T, ar_on() ? 0 : 1);
        const int G_launch = has_active_tree() ? 1 : (groups_[T] > 0 ? groups_[T] : 1);
#if defined(STRATA_Q4_LITE) && defined(STRATA_USE_HIP)
        // #12358 / #12488 / #12885: launching a wide or 2-group non-all-resident verify graph synchronously on HIP
        // can deadlock inside hipGraphLaunch while GPU layer 0/1 waits on host CPU doorbells (~122 s WDDM TDR hang).
        // Auto-enable helper-thread launch whenever G_launch >= 2 OR T > kVerifyNarrowT (e.g. width-12 under
        // STRATA_MMVQ_WIDE_EXACT=1 where G_launch == 1) and !ar_on(), unless STRATA_VERIFY_ASYNC_LAUNCH=0 was set.
        static const bool async_explicit_off = [] {
            const char* v = std::getenv("STRATA_VERIFY_ASYNC_LAUNCH");
            return v != nullptr && v[0] == '0';
        }();
        const bool use_threaded = threaded_launch || ((G_launch >= 2 || T > kVerifyNarrowT) && !ar_on() && !async_explicit_off);
#else
        const bool use_threaded = threaded_launch;
#endif
        // STRATA_LAUNCH_PROBE=1 (diagnostic, the first 12 windows): how long the launch call takes, whether the GPU has rung a layer
        // before the call returns, and what a call that has not returned looks like after 50 ms ... 10 s (STRIX-TDR).
        std::atomic<bool> probe_done{false};
        std::thread probe_th;
        if (probe_this) {
            probe_t0 = Clock::now();
            size_t fm = 0, tm = 0;
            (void) cudaMemGetInfo(&fm, &tm);
            std::fprintf(stderr, "strata tdr-probe: window %d T=%d pos=%lld: t=%.0f ms since start, %.0f MiB free, launching%s\n", probe_idx, T,
                         (long long) pos0, ms_since(probe_proc_t0()), (double) fm / 1048576.0, use_threaded ? " (helper thread)" : "");
            probe_th = std::thread([this, &probe_done, probe_t0, probe_idx, T] {
                static const double marks[] = {50, 250, 500, 1000, 2000, 3000, 5000, 10000, 30000};
                size_t mi = 0;
                while (!probe_done.load(std::memory_order_acquire) && mi < sizeof marks / sizeof marks[0]) {
                    std::this_thread::sleep_for(std::chrono::milliseconds(2));
                    if (ms_since(probe_t0) < marks[mi]) continue;
                    std::fprintf(stderr,
                                 "strata tdr-probe: window %d T=%d: the launch call has not returned after %.0f ms; GPU rang %u, flags served %u A %u B %u\n",
                                 probe_idx, T, marks[mi], h_seq_ ? *(volatile uint32_t*) h_seq_ : 0u, h_flag_ ? *(volatile uint32_t*) h_flag_ : 0u,
                                 h_flagA_ ? *(volatile uint32_t*) h_flagA_ : 0u, h_flagB_ ? *(volatile uint32_t*) h_flagB_ : 0u);
                    ++mi;
                }
            });
        }
        if (peer_ != nullptr && peer_->valid() && peer_autonomous_) {
            if (!peer_->launch_window(parity_, lb_, le_, T, (int) ss_->k, 1, G_launch)) {
                err = "verify: peer autonomous window launch failed";
                return false;
            }
        }
        cudaGraphExec_t run_exec = has_active_tree()
            ? (ar_off_ ? exec_tree_nr_[sel_long_][T] : exec_tree_[sel_long_][T])
            : (ar_off_ ? exec_nr_[sel_long_][T] : exec_[sel_long_][T]);
        bp_state_.select_solo(has_active_tree(), ar_off_, sel_long_, T);
        launch_o.emplace(run_exec, cs_, device_, use_threaded,
                         [this] { (void) release_gpu_waits(5000); });
        const cudaError_t le = launch_o->status();
        if (probe_this) {
            probe_done.store(true, std::memory_order_release);
            probe_th.join();
            std::fprintf(stderr, "strata tdr-probe: window %d T=%d: launch call %s in %.2f ms; the GPU had rung %u layer(s) and the host served %u at the return\n",
                         probe_idx, T, use_threaded ? "handed to the helper" : "returned", ms_since(probe_t0),
                         h_seq_ ? *(volatile uint32_t*) h_seq_ : 0u, h_flag_ ? *(volatile uint32_t*) h_flag_ : 0u);
        }
#else
        strata::dispatch::Stats::get().graph_launch(T, ar_on() ? 0 : 1);
        const int G_launch = has_active_tree() ? 1 : (groups_[T] > 0 ? groups_[T] : 1);
        if (peer_ != nullptr && peer_->valid() && peer_autonomous_) {
            if (!peer_->launch_window(parity_, lb_, le_, T, (int) ss_->k, 1, G_launch)) {
                err = "verify: peer autonomous window launch failed";
                return false;
            }
        }
        cudaGraphExec_t run_exec = has_active_tree()
            ? (ar_off_ ? exec_tree_nr_[sel_long_][T] : exec_tree_[sel_long_][T])
            : (ar_off_ ? exec_nr_[sel_long_][T] : exec_[sel_long_][T]);
        bp_state_.select_solo(has_active_tree(), ar_off_, sel_long_, T);
        const cudaError_t le = cudaGraphLaunch(run_exec, cs_);
#endif
        trace_ev("LAUNCHED", -1, -1, (int64_t) le);
        graph_launched = true;
        if (le != cudaSuccess) { if (peer_autonomous_) (void) release_gpu_waits(1000); err = std::string("verify: launch: ") + cudaGetErrorString(le); return false; }
#if defined(STRATA_VERIFY_HGL)
        (void) launch_o->query();
#else
        (void) cudaStreamQuery(cs_);
#endif
#if !defined(STRATA_USE_HIP) && !defined(__HIPCC__) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_SYCL) && defined(CUDART_VERSION) && CUDART_VERSION >= 11010
        if (taps_launch_cb_ && taps_ready_ev_ != nullptr && tap_on_ && !batch_rec_ && active_tree_ == nullptr && T <= kVerifyMaxT
#if defined(STRATA_VERIFY_HGL)
            && !threaded_launch
#endif
        ) {
            taps_launch_cb_(T, pos0);
        }
#endif
        VDBG("launched\n");
    }
    // The overlapped split: the next stage's window is staged and launched on a helper thread while this thread
    // serves this stage's layers; its graph waits on the GPU for this stage's hand-off flag.  The guard joins the
    // helper on every return, and on an early return (an error after the launch) releases the next stage's GPU
    // waits so no spin kernel outlives the window (#267).
    struct NextLaunch {
        Verifier* next = nullptr;
        std::thread th;
        bool ok = true;
        bool handed = false;
        std::string err;
        bool join(std::string& e) {
            if (th.joinable()) th.join();
            if (!ok) e = err;
            return ok;
        }
        ~NextLaunch() {
            if (th.joinable()) th.join();
            if (next != nullptr && !handed) (void) next->release_gpu_waits(5000);
        }
    } nl;
    if (chain) {
        nl.next = next_;
        nl.th = std::thread([&nl, T, tokens, pos0] { nl.ok = nl.next->prelaunch(T, tokens, pos0, nl.err); });
    }
    volatile uint32_t* const seq = h_seq_;
    volatile uint32_t* const flag = h_flag_;
    const int G = has_active_tree() ? 1 : (groups_[T] > 0 ? groups_[T] : 1);
    const int gtb[2] = {0, (T + 1) / 2}, gte[2] = {G == 2 ? (T + 1) / 2 : T, T};
#ifdef STRATA_WITH_LOOP
    const auto run_plan = cvis != nullptr ? cvis->steps
                                          : strata::kernels::build_loop_schedule(g.n_layers, g.qsa_interval, lb_, le_,
                                                                                 bypass_loaded_);
    const int64_t steps = layer_ar_.active ? layer_ar_.step_count(G) : (int64_t) run_plan.size() * G;
#else
    const int64_t steps = layer_ar_.active ? layer_ar_.step_count(G) : (le_ - lb_) * G;
#endif
    if (ar_on() && !test_stall) {
        if (flag_raised) {
            // up before the launch (early_ple_flag_mode)
        } else if (do_ple) {
            const Clock::time_point tp = Clock::now();
            if (!ss.ple.table->gather_batch(ple_rows, (size_t) T, h_ple_, err)) {
                (void) release_gpu_waits(5000);
                return false;
            }
            std::atomic_thread_fence(std::memory_order_seq_cst);
            strata_store_fence();
            *flag = 1;
            ms_host += ms_since(tp);
        } else {
            *flag = 1;
        }
    } else if (peer_autonomous_) {
        // PLE rows already gathered before graph and peer launch
    } else
    for (int64_t k = 0; k < steps; ++k) {
#ifdef STRATA_WITH_LOOP
        const int64_t l = layer_ar_.active ? layer_ar_.layer_for_step(k, G) : run_plan[(size_t) (k / G)].layer;
#else
        const int64_t l = layer_ar_.active ? layer_ar_.layer_for_step(k, G) : (lb_ + k / G);
#endif
        const int grp = (int) (k % G);
        const uint32_t want = (uint32_t) (k + 1);
        const Clock::time_point a = Clock::now();
        auto last_flush = a;
        uint32_t spins = 0;
        progress_at("verify window: waiting for the GPU to reach layer", l);
        const auto verify_timeout = [] {
#if defined(STRATA_USE_HIP)
            constexpr int kDefSec = 30;   // #5718: RDNA4/Linux memory-pressure reclaim can delay a layer past 20 s
#else
            constexpr int kDefSec = 20;
#endif
            const char* e = std::getenv("STRATA_VERIFY_TIMEOUT_S");
            const int s = (e != nullptr && e[0] != '\0') ? std::atoi(e) : kDefSec;
            return std::chrono::seconds(s > 0 ? s : kDefSec);
        }();
        bool republished = false;
        while (*seq < want) {
            strata_cpu_pause();
            if ((++spins & 1023u) != 0) continue;
#if defined(STRATA_VERIFY_HGL) && defined(__linux__)
            // STRATA_LAUNCH_YIELD=1: if the launch helper shares this thread's pinned CPU,
            // yield while the graph launch is still pending so it does not wait behind the spin.
            static const bool launch_yield = env_on("STRATA_LAUNCH_YIELD");
            if (launch_yield && launch_o && launch_o->pending()) sched_yield();
#endif
            const auto now = Clock::now();
            if (now - last_flush > std::chrono::microseconds(2000)) {
                last_flush = now;
#if defined(STRATA_VERIFY_HGL)
                const cudaError_t q = launch_o ? launch_o->query() : cudaStreamQuery(cs_);
#else
                const cudaError_t q = cudaStreamQuery(cs_);
#endif
                if (q != cudaErrorNotReady && *seq < want) {
                    trace_ev("NEVER-RANG", k, l, (int64_t) q);
                    trace_dump(stderr);
                    err = "verify: layer " + std::to_string(l) + " never rang (" +
                          (q == cudaSuccess ? std::string("graph finished") : std::string(cudaGetErrorString(q))) + ")";
                    return false;
                }
            }
            if (now - a > verify_timeout) {
                // #5718: before declaring an unrecoverable timeout on an alive GPU delayed by memory reclaim or
                // WC/PCIe visibility, re-publish the already-served flags with a full fence and grant a 5 s grace.
                if (!republished && want > 1) {
                    republished = true;
                    const uint32_t prev = want - 1;
                    if (h_flagA_ != nullptr && *(volatile uint32_t*) h_flagA_ >= prev) *(volatile uint32_t*) h_flagA_ = *(volatile uint32_t*) h_flagA_;
                    if (h_flagB_ != nullptr && *(volatile uint32_t*) h_flagB_ >= prev) *(volatile uint32_t*) h_flagB_ = *(volatile uint32_t*) h_flagB_;
                    if (*flag >= prev) *flag = *flag;
                    std::atomic_thread_fence(std::memory_order_seq_cst);
                    strata_store_fence();
                    (void) cudaStreamQuery(cs_);
                    trace_ev("RETRY-PUBLISH", k, l, (int64_t) std::chrono::duration_cast<std::chrono::milliseconds>(now - a).count());
                    continue;
                }
                if (now - a <= verify_timeout + std::chrono::seconds(5)) continue;
                // #267: the caller ends the engine; no spin kernel may outlive it
#if defined(STRATA_VERIFY_HGL)
                trace_ev("TIMEOUT", k, l, (int64_t) (launch_o ? launch_o->query() : cudaStreamQuery(cs_)));
#else
                trace_ev("TIMEOUT", k, l, (int64_t) cudaStreamQuery(cs_));
#endif
                if (g_trace) {
                    diag(stderr);   // the words and the breadcrumbs before the release ...
                    const bool drained = release_gpu_waits(5000);
                    trace_dump(stderr);   // ... and after it: did the GPU move once its waits were raised?
                    err = "verify: timed out at layer " + std::to_string(l) + released_note(drained);
                    return false;
                }
                err = "verify: timed out at layer " + std::to_string(l) + released_note(release_gpu_waits(5000));
                return false;
            }
        }
        strata_load_fence();   // the layer rang: the GPU's activations are read after it (a no-op on x86)
        const Clock::time_point b = Clock::now();
        if (dev_pcie_run && h_dev_skip_ != nullptr && (size_t) k < dev_skip_n_ &&
            ((const volatile uint32_t*) h_dev_skip_)[k] != 0u) {
            if (g_trace) trace_ev("DEV-PCIE-SKIP", k, l, (int64_t) std::chrono::duration_cast<std::chrono::microseconds>(b - a).count());
            ms_wait += std::chrono::duration<double, std::milli>(b - a).count();
            continue;
        }
        if (probe_this && k == 0)
            std::fprintf(stderr, "strata tdr-probe: window %d T=%d: the first doorbell (layer %lld) seen %.2f ms after the launch began\n", probe_idx, T,
                         (long long) l, ms_since(probe_t0));
        if (g_trace) trace_ev("RANG", k, l, (int64_t) std::chrono::duration_cast<std::chrono::microseconds>(b - a).count());
        VDBG("layer %lld rang\n", (long long) l);
        if (adapt_gate_ != nullptr && adapt_gate_->active.load(std::memory_order_acquire) && l >= 0 &&
            (((size_t) l < adapt_gate_->has.size() && adapt_gate_->has[(size_t) l] != 0) ||
             ((size_t) l < adapt_gate_->peer_has.size() && adapt_gate_->peer_has[(size_t) l] != 0)) &&
            !adapt_gate_wait((int32_t) l, err)) return false;
        cur_layer_ = want - 1;
        set_plan_slot(grp);
#if defined(STRATA_Q4_LITE) && !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL)
        // #12845: under TP=2 Rank 0, combined host_res marks GPU-1 experts as kind==0 (hits) so CPU workers skip them,
        // while GPU 0's local copy_rows_from_mapped only skips GPU-0 hits; host MUST zero kind==0 rows in m_ymiss_.
        sink_.host_zeroes_hits = dev_pcie_run || (tp2_rank_ == 0);
#else
        sink_.host_zeroes_hits = dev_pcie_run;
#endif
        sink_.want_flag = (k == 0 && do_ple && !dev_pcie_run && !layer_ar_ple) ? 0u : want;
        sink_.peer_signals_flag = false;
        const int tb = gtb[grp], n = gte[grp] - gtb[grp];
        progress_at("verify window: the CPU experts of layer", l);
        if (remote_opt_) remote_opt_->begin(h_w_ + (size_t) tb * ss.k, tb, n);
        if (pool != nullptr)
            pool(user, h_x_ + (size_t) tb * g.n_embd, h_ids_ + (size_t) tb * ss.k, n, ss.k,
                 h_ymiss_ + (size_t) tb * ss.k * g.n_embd, l);
        if (remote_opt_) remote_opt_->end();
        VDBG("layer %lld served\n", (long long) l);
        if (g_trace) trace_ev(*(volatile uint32_t*) h_flagA_ == want ? "SERVED" : "SERVED-NO-PLAN-YET", k, l,
                              (int64_t) ms_since(b));   // aux: ms the CPU experts took
        progress_tick();
        std::atomic_thread_fence(std::memory_order_seq_cst);
        strata_store_fence();
        if (h_bal_ != nullptr) {   // set_pcie_balance: the step's plan, its CPU and its PCIe experts
            const size_t bi = (size_t) ((k / G) * 2 + grp);
            bal_ok_[bi] = *(volatile uint32_t*) h_flagA_ == want;
            bal_nc_[bi] = bal_ok_[bi] ? sink_.cpu_jobs : 0;
            bal_np_[bi] = bal_ok_[bi] ? sink_.counts[2] : 0;
            sink_.cpu_jobs = 0;
        }
        if (!sink_.device_hits_only && *(volatile uint32_t*) h_flagA_ != want) {        // the pool did not publish a plan: an empty one
            sink_.counts[0] = 0;
            sink_.counts[1] = 0;
            sink_.counts[2] = 0;
            sink_.start[0] = 0;
            sink_.start2[0] = 0;
            std::atomic_thread_fence(std::memory_order_seq_cst);
            *(volatile uint32_t*) h_flagA_ = want;
            raise_flag_b_ordered(want);   // behind any copy still queued from an earlier layer
        }
        // Layer 1's pre(1, 0) copies h_ple_ -> ple_ after Layer 0's wait_flag_ge(m_flag_, 1).
        // By collecting PLE here at k == 0 (after publishing flagA/flagB for Layer 0 so the GPU can run
        // Layer 0's VRAM experts, and before raising *flag = 1), the NVMe PLE reads overlap with both
        // MtpDrafter::draft and Layer 0's attention + router + expert execution!
        if (k == 0 && do_ple && !dev_pcie_run && !layer_ar_ple) {
            const Clock::time_point tp = Clock::now();
            if (!ss.ple.table->gather_batch(ple_rows, (size_t) T, h_ple_, err)) return false;
            std::atomic_thread_fence(std::memory_order_seq_cst);
            strata_store_fence();
            ms_host += ms_since(tp);
        }
        if (!(test_stall && k + 1 == steps)) {
            if (!sink_.peer_signals_flag) *flag = want;
        }
        if (h_bal_ != nullptr) bal_p_[(size_t) ((k / G) * 2 + grp)] = ms_since(b);
        ms_wait += std::chrono::duration<double, std::milli>(b - a).count();
        ms_pool += ms_since(b);
    }
    // (#646 staged the next stage's inputs here; 0.1.39b keeps the layer split's order: each stage stages its own)
    if (chain) {
        // The overlapped split: no host sync between the stages.  The next stage's GPU starts on this stage's flag;
        // this thread goes straight to serving the next stage's layers, and syncs this stage once the chain is done.
        if (!nl.join(err)) return false;
        nl.handed = true;
        ++windows;
        if (tap_fwd_landing_ != nullptr) forward_stage_taps(T, true);
        const bool ok = next_->run(T, tokens, pos0, pool, next_user_, out, err);
        const OnDevice back(device_);
        const cudaError_t se = cudaStreamSynchronize(cs_);
        if (copy_used_) {
            cudaStreamSynchronize(copy_);
            copy_used_ = false;
        }
        if (!ok) return false;
        if (se != cudaSuccess) { err = std::string("verify: ") + cudaGetErrorString(se); return false; }
        if (handoff_failed(err)) return false;   // a middle stage of three or more: its own hand-in
        if ((ar_on() || layer_ar_.active) && h_plan_err_ != nullptr && *(volatile uint32_t*) h_plan_err_ != 0) {   // #871, as below
            *(volatile uint32_t*) h_plan_err_ = 0;
            err = "verify: the all-resident plan met an expert that is not in VRAM (the residency table changed during the window)";
            return false;
        }
        commit_pending_ = false;
        if (prof_on_ && G == 1) collect_profile();
        if (tap_split_ && !batch_rec_) tap_write(T, tokens, pos0);   // the chain is synced: every stage's taps are final
        return true;
    }
    progress_at("verify window: waiting for the GPU to finish the window (flags A/B/M raised)", (int64_t) T);
    // #267: a window the GPU never finishes (a spin kernel that never sees its flag) holds the host here; the stall
    // watchdog then releases every verifier's GPU waits (release_live_verifiers) before it ends the engine, so no
    // spin kernel outlives the process - the case that left Windows GPUs "lost" until a power cycle.  The wait
    // itself stays a blocking sync: a cudaStreamQuery poll here cost IQ3_S ~3% decode (a core calling the driver
    // beside the expert workers).
#if defined(STRATA_VERIFY_HGL)
    const cudaError_t launch_result = launch_o ? launch_o->finish() : cudaSuccess;
    if (launch_result != cudaSuccess) {
        err = std::string("verify: launch: ") + cudaGetErrorString(launch_result);
        return false;
    }
#endif
    const bool tmask_on = tmask_ != nullptr && head_logits_ != nullptr && n_vocab_ > 0;
    const bool sampled = !sampling_.greedy && sampling_.temperature > 0.0f;
    const bool head_stage_here =
#ifdef STRATA_WITH_LOOP
        (cvis != nullptr ? cvis->head : (le_ == g.n_layers));
#else
        (le_ == g.n_layers);
#endif
    static const bool sampler_chain_on = [] {
        const char* e = std::getenv("STRATA_SAMPLER_STREAM_CHAIN");
        return !e || e[0] != '0';
    }();
    bool sampler_chained = false;
    if (sampler_chain_on && head_stage_here && !tmask_on && !measure &&
        head_sampling_ && (sampled || hist_d_ != nullptr || sampling_.logit_bias != nullptr)) {
        // W4: stream-chain head sampling directly behind the verify graph on cs_ before the single stream sync,
        // avoiding a second host-GPU round-trip sync bubble on every sampled decode window.
        // Skip stream-chaining on the single first STRATA_SPEC_PROB window if d_spec_ is not allocated yet,
        // so cudaMalloc never implicitly syncs the device while the verify graph is in flight.
        const bool need_spec_alloc = sampled && spec_q_ != nullptr && spec_nq_ > 0 && T > 1 && T <= kVerifyMaxT && d_spec_ == nullptr;
        if (!need_spec_alloc) {
            ensure_full_logits(T, false);
            ensure_head_logits(T, false);
            SamplerParams sp = sampling_;
            sp.counter = (uint64_t) pos0;
            bool judged = false;
            if (sampled && spec_q_ != nullptr && spec_nq_ > 0 && T > 1 && T <= kVerifyMaxT && d_spec_ != nullptr) {
                const int nq = std::min(spec_nq_, T - 1);
                int32_t* d_q = d_spec_ + kVerifyMaxT;
                if (cudaMemcpyAsync(d_spec_, tokens + 1, (size_t) (T - 1) * sizeof(int32_t), cudaMemcpyHostToDevice, cs_) ==
                        cudaSuccess &&
                    (nq == 0 || cudaMemcpyAsync(d_q, spec_q_, (size_t) nq * strata::core::kSpecQStride * sizeof(int32_t),
                                                cudaMemcpyHostToDevice, cs_) == cudaSuccess))
                    judged = sample_tokens_spec(head_logits_, T, (int) n_vocab_, hist_d_, hist_len_, sp,
                                                d_spec_, d_q, nq, m_out_, cs_);
            }
            spec_q_ = nullptr;
            spec_nq_ = 0;
            if (judged) ++spec_windows;
            else sample_tokens(head_logits_, T, (int) n_vocab_, hist_d_, hist_len_, sp, m_out_, cs_);
            sampler_chained = true;
        }
    }
    trace_ev("SYNC", -1, -1, 0);
    const cudaError_t se = cudaStreamSynchronize(cs_);
    trace_ev("SYNCED", -1, -1, (int64_t) se);
#if defined(STRATA_Q4_LITE) && !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL)
    if (tp2_guard.submitted) {
        tp2_guard.finish();
        if (!tp2_guard.ok) { err = "verify TP2 rank 1 run: " + tp2_guard.err1; return false; }
    }
    if (tp2_on() && tp2_comm_->timed_out()) {
        err = "verify TP2: AllReduce hardware watchdog timed out";
        return false;
    }
    if (se != cudaSuccess) { err = std::string("verify: ") + cudaGetErrorString(se); return false; }
    if (tp2_rank_ == 1) {
        commit_pending_ = false;
        ++windows;
        return true;
    }
#else
    if (se != cudaSuccess) { err = std::string("verify: ") + cudaGetErrorString(se); return false; }
#endif
    if (handoff_failed(err)) return false;   // a stale hand-off: nothing of this window is used
    if ((ar_on() || layer_ar_.active) && h_plan_err_ != nullptr && *(volatile uint32_t*) h_plan_err_ != 0) {   // #871: refresh_ar saw the table whole
        *(volatile uint32_t*) h_plan_err_ = 0;
        err = "verify: the all-resident plan met an expert that is not in VRAM (the residency table changed during the window)";
        return false;
    }
    commit_pending_ = false;
    progress_at("verify window: waiting for the expert copies", (int64_t) T);
    if (copy_used_) {
        cudaStreamSynchronize(copy_);   // no host function of this window may raise flag B in the next one
        copy_used_ = false;
    }
    if (h_bal_ != nullptr && !all_resident_ && !bal_paused_) pcie_balance_window(steps, G);
    if (prof_on_ && G == 1) collect_profile();   // the window's GPU stage stamps
    // ---- a sampled or penalized request: the head's sampling again, host-side so its parameters are this call's
    // own (a captured kernel would replay the same draws forever).  Row t's draw is Philox(seed, pos0 + t): tied to
    // the POSITION it samples, not to how the text was cut into windows, so a seed replays the same text whatever
    // the drafts were. Exact: a rejected row's draw is discarded, and no kept decision depends on a reused draw.
#ifdef STRATA_WITH_LOOP
    if (cvis != nullptr && !cvis->head) {   // a cyclic visit before the last: the next hop reads its hand-off
        if (cvis->owner_first) ++windows;
        Verifier* nv = (*cyc_hops_)[(size_t) hop + 1].ver;
        nv->cyc_hop_ = hop + 1;
        nv->cyc_entered_ = true;
        if (!nv->run(T, tokens, pos0, pool, user, out, err)) return false;
        if (hop == 0 && tap_split_ && !batch_rec_) tap_write(T, tokens, pos0);
        return true;
    }
    if (cvis == nullptr && le_ < g.n_layers) {   // a layer split's earlier stage: the hand-off is written (synced above)
#else
    if (le_ < g.n_layers) {   // a layer split's earlier stage: the hand-off is written (synced above)
#endif
        ++windows;
        if (tap_fwd_landing_ != nullptr) forward_stage_taps(T, false);
        if (next_ != nullptr && !next_->run(T, tokens, pos0, pool, next_user_, out, err)) return false;
        // a layer split's first stage owns STRATA_TAP_FILE: it writes once the rest of the chain has run
        if (tap_split_ && !batch_rec_) tap_write(T, tokens, pos0);
        return true;
    }
    // ---- 4-1/4-2: serve's token mask (token_mask.hpp), all of the window's mask rows.  The mask is applied to
    // the head logits BEFORE the request's sampler runs, so every pick reads the masked distribution: plain
    // sampling and the greedy argmax directly, and the STRATA_SPEC_PROB path through sample_tokens_spec - that
    // path judges the drafts by rejection sampling against THESE logits, so the same accept rule the free MTP
    // path uses applies to the masked target automatically (a draft the mask forbids has masked probability 0
    // and is always rejected; the residual is drawn from the masked distribution).  Host-side for now: D2H the
    // mask's rows, set the outside tokens to kMaskedLogit, H2D them back - the row-0 dance of mask=1 widened.
    // tmask_ holds tmask_rows_ rows of tmask_words_ words (the MKN layout); row t is words + t * n_words.
    const int tmask_rows = tmask_on ? std::min(tmask_rows_ > 0 ? tmask_rows_ : 1, T) : 0;   // 2-arg call: 1 row
    if (tmask_on) {
        ensure_full_logits(T, false);
        ensure_head_logits(T, false);
        const size_t row_bytes = (size_t) n_vocab_ * sizeof(float);
        const size_t bytes = (size_t) tmask_rows * row_bytes;
        tmask_row_.resize((size_t) tmask_rows * n_vocab_);
        if (cudaMemcpyAsync(tmask_row_.data(), head_logits_, bytes, cudaMemcpyDeviceToHost, cs_) != cudaSuccess ||
            cudaStreamSynchronize(cs_) != cudaSuccess) {
            err = "verify: reading the head logits for the token mask failed";
            return false;
        }
        for (int t = 0; t < tmask_rows; ++t)
            if (mask_apply_row(tmask_row_.data() + (size_t) t * n_vocab_, n_vocab_,
                               tmask_ + (int64_t) t * tmask_words_, tmask_words_) == 0) {
                err = "verify: the token mask allows no token (row " + std::to_string(t) + ")";
                return false;
            }
        if (cudaMemcpyAsync(head_logits_, tmask_row_.data(), bytes, cudaMemcpyHostToDevice, cs_) != cudaSuccess) {
            err = "verify: writing the masked head logits failed";
            return false;
        }
    }
    if (!sampler_chained && head_sampling_ && (sampled || hist_d_ != nullptr || sampling_.logit_bias != nullptr)) {
        ensure_full_logits(T, false);
        ensure_head_logits(T, false);
        SamplerParams sp = sampling_;
        sp.counter = (uint64_t) pos0;
        // STRATA_SPEC_PROB: the drafter's q lists for this window, judged by rejection sampling (spec_prob.hpp)
        bool judged = false;
        if (sampled && (measure || (spec_q_ != nullptr && spec_nq_ > 0 && T > 1)) && T <= kVerifyMaxT) {
            if (d_spec_ == nullptr &&
                cudaMalloc((void**) &d_spec_, (size_t) kVerifyMaxT * (1 + strata::core::kSpecQStride) * sizeof(int32_t)) !=
                    cudaSuccess) {
                (void) cudaGetLastError();
                d_spec_ = nullptr;
            }
            if (d_spec_ != nullptr) {
                const int nq = measure ? spec_nq_ : std::min(spec_nq_, T - 1);
                int32_t* d_q = d_spec_ + kVerifyMaxT;
                if ((T == 1 || cudaMemcpyAsync(d_spec_, tokens + 1, (size_t) (T - 1) * sizeof(int32_t), cudaMemcpyHostToDevice, cs_) ==
                        cudaSuccess) &&
                    (nq == 0 || cudaMemcpyAsync(d_q, spec_q_, (size_t) nq * strata::core::kSpecQStride * sizeof(int32_t),
                                               cudaMemcpyHostToDevice, cs_) == cudaSuccess))
                    judged = measure
                        ? sample_tokens_proposal(head_logits_, T, (int) n_vocab_, hist_d_, hist_len_, sp,
                                                 d_spec_, d_q, nq, m_out_, cs_)
                        : sample_tokens_spec(head_logits_, T, (int) n_vocab_, hist_d_, hist_len_, sp,
                                             d_spec_, d_q, nq, m_out_, cs_);
            }
        }
        spec_q_ = nullptr;
        spec_nq_ = 0;
        if (measure && !judged) {
            (void) cudaStreamSynchronize(cs_);
            err = "verify: proposal sampler unavailable or allocation/copy/launch failed";
            return false;
        }
#ifdef STRATA_Q4_LITE
        // Kept alive across cudaStreamSynchronize(cs_) because sample_tokens_slots copies asynchronously.
        std::vector<SamplerSlotRow> tree_rows;
        if (judged) ++spec_windows;
        else if ((sampled || hist_d_ != nullptr) && (active_tree16_ != nullptr || active_tree_ != nullptr)) {
            tree_rows.resize((size_t) T);
            for (int u = 0; u < T; ++u) {
                const int32_t depth_u = active_tree16_ ? active_tree16_->depth[u] : active_tree_->depth[u];
                SamplerSlotRow& r = tree_rows[(size_t) u];
                r.params = sp;
                r.params.counter = (uint64_t) pos0 + (uint64_t) depth_u;
                r.history = hist_d_ ? (hist_d_ + (size_t) u * (size_t) hist_len_) : nullptr;
                r.history_len = hist_d_ ? hist_len_ : 0;
                r.logits_row = u;
                r.out_idx = u;
            }
            if (!sample_tokens_slots(head_logits_, (int) n_vocab_, tree_rows.data(), T, m_out_, cs_)) {
                for (int u = 0; u < T; ++u) {
                    const SamplerSlotRow& r = tree_rows[(size_t) u];
                    sample_tokens(head_logits_ + (size_t) u * (size_t) n_vocab_, 1, (int) n_vocab_,
                                  r.history, r.history_len, r.params, m_out_ + u, cs_);
                }
            }
        } else sample_tokens(head_logits_, T, (int) n_vocab_, hist_d_, hist_len_, sp, m_out_, cs_);
#else
        if (judged) ++spec_windows;
        else sample_tokens(head_logits_, T, (int) n_vocab_, hist_d_, hist_len_, sp, m_out_, cs_);
#endif
        if (cudaStreamSynchronize(cs_) != cudaSuccess) {   // m_out_ is the mapped h_out_: synced, it is readable
            err = "verify: the head sampling failed";
            return false;
        }
    } // <- head sampling ends here
    if (tmask_on) {   // 4-2: the mask's rows read the masked logits above.  A sampled/penalized request was
                      // already picked there; a greedy one (or a window whose head sampling is off) picks here,
                      // with the request's own sampler - the masked argmax for greedy, exact per row.
        if (!(head_sampling_ && (sampled || hist_d_ != nullptr))) {
            SamplerParams msp = sampling_;
            msp.counter = (uint64_t) pos0;
            sample_tokens(head_logits_, tmask_rows, (int) n_vocab_, hist_d_, hist_len_, msp, m_out_, cs_);
            if (cudaStreamSynchronize(cs_) != cudaSuccess) {
                err = "verify: the masked head sampling failed";
                return false;
            }
        }
        {   // the sampler's inverse-CDF can fall past the allowed tokens on rounding: never emit a masked one
            volatile int32_t* o = (volatile int32_t*) h_out_;
            for (int t = 0; t < tmask_rows; ++t) {
                if (mask_allows(tmask_ + (int64_t) t * tmask_words_, tmask_words_, o[t])) continue;
                const int32_t best = mask_argmax(tmask_row_.data() + (size_t) t * n_vocab_, n_vocab_,
                                                 tmask_ + (int64_t) t * tmask_words_, tmask_words_);
                static bool said = false;
                if (!said) { said = true; std::fprintf(stderr, "strata serve: token mask: row %d: the sampler picked %d outside the mask; took %d (the best allowed)\n", t, (int) o[t], (int) best); }
                o[t] = best;
            }
        }
        // 4-3 (the part Phase 4 may only point at): the host rewrites above land in the MAPPED h_out_ before
        // run()'s `out[t] = h_out_[t]` copy a few lines below, so the caller - generate.cpp's adoption loop, the
        // emitted text and the next window's mtp.draft()/chain_launch input, all read after run() returns -
        // sees the post-mask picks.  The sites that read h_out_/m_out_ WITHOUT this block are pl_finish() (the
        // pipelined window: no mask block at all - safe today only because generate.cpp forces a masked
        // request serial, pl_serial(req_mask)) and run_slots/run_slot_rows (the batch path, which never takes
        // the mask).  If a later change pipelines or batches a masked window, the next window's MTP draft
        // computation must not read m_out_/head_logits_ before these host writes are ordered - that ordering
        // guarantee is Phase 5's (t_272c470b), not to be fixed here.
    }
    if (measure) {
        for (int t = 0; t < T; ++t)
            if (((volatile int32_t*) h_out_)[t] == strata::core::proposal::kProposalSamplerErrorToken) {
                err = "verify: invalid proposal candidate or zero NULL residual";
                return false;
            }
    }
    for (int t = 0; t < T; ++t) out[t] = ((volatile int32_t*) h_out_)[t];
    if (tap_file_ != nullptr && !batch_rec_) tap_write(T, tokens, pos0);
    note_nonfinite(T, nullptr);
#if defined(STRATA_Q4_LITE) && !defined(STRATA_GPU_METAL)
    if (!check_null_expert_hits(T, pos0, err)) return false;
#endif
    // STRATA_LOGITS_DUMP=<path> (debug tap, off by default): the window's logits as the sampler saw them, written
    // AFTER the window (the stream is synchronised above and the graph capture is over, so a plain copy is legal -
    // the same place STRATA_DBG_NAN copies from).  One record is
    // {int32 magic, int32 T, int32 n_vocab, int32 record, int64 position}, then T * n_vocab FP32 rows; row 0 is
    // the window's first position (the last prompt token of a prefill), which is what a KL comparison wants.
    if (const char* logits_path = std::getenv("STRATA_LOGITS_DUMP")) {
        static std::FILE* lf = std::fopen(logits_path, "wb");
        static int32_t lrec = 0;
        if (lf != nullptr) {
            ensure_full_logits(T, true);
            ensure_head_logits(T, true);
            std::vector<float> h((size_t) T * (size_t) n_vocab_);
            const cudaError_t le = cudaMemcpy(h.data(), head_logits_, h.size() * sizeof(float), cudaMemcpyDeviceToHost);
            if (le == cudaSuccess) {
                const int32_t hdr[4] = {0x53474F4C /*"LOGS"*/, T, (int32_t) n_vocab_, lrec++};
                const int64_t hpos = pos0;
                std::fwrite(hdr, sizeof hdr, 1, lf);
                std::fwrite(&hpos, sizeof hpos, 1, lf);
                std::fwrite(h.data(), sizeof(float), h.size(), lf);
                std::fflush(lf);
            } else {
                static bool said = false;
                if (!said) {
                    said = true;
                    std::fprintf(stderr, "strata verify: STRATA_LOGITS_DUMP copy failed: %s\n", cudaGetErrorString(le));
                    (void) cudaGetLastError();
                }
            }
        }
    }
    if (static const bool dbg = std::getenv("STRATA_DBG_NAN") != nullptr; dbg) {   // debug: the first non-finite head
        static bool reported = false;
        if (!reported) {
            ensure_full_logits(T, true);
            ensure_head_logits(T, true);
            std::vector<float> h((size_t) T * (size_t) n_vocab_);
            cudaMemcpy(h.data(), head_logits_, h.size() * 4, cudaMemcpyDeviceToHost);
            for (int t = 0; t < T && !reported; ++t) {
                int64_t bad = 0;
                for (int64_t v = 0; v < n_vocab_; ++v) bad += !std::isfinite(h[(size_t) t * n_vocab_ + v]);
                if (bad) {
                    reported = true;
                    std::fprintf(stderr, "strata dbg: verify window at position %lld, row %d: %lld of %lld logits non-finite "
                                         "(token out %d)\n", (long long) pos0, t, (long long) bad, (long long) n_vocab_, out[t]);
                }
            }
        }
    }
    VDBG("window done\n");
    if (megakernel_stall_take()) {
        megakernel_off();
#ifdef STRATA_WITH_LOOP
        if (hop >= 0) {   // the replay is this hop's, not the itinerary's first
            cyc_hop_ = hop;
            cyc_entered_ = true;
        }
#endif
        return run(T, tokens, pos0, pool, user, out, err);
    }
#ifdef STRATA_WITH_LOOP
    if (cvis == nullptr || cvis->owner_first) ++windows;
#else
    ++windows;
#endif
    progress_at("decode");
    progress_beat();
    return true;
}

bool Verifier::megakernel_stall_take() {
    if (h_mk_stall_ == nullptr) return false;
    const unsigned w = *(volatile unsigned*) h_mk_stall_;
    if (w == 0u) return false;
    std::fprintf(stderr, "strata verify: STRATA_MEGAKERNEL: phase %u stalled on CUDA%d (WDDM/occupancy guard); "
                         "disabling megakernel and replaying window with plain kernels\n", w - 1u, device_);
    *(volatile unsigned*) h_mk_stall_ = 0u;
    return true;
}

void Verifier::megakernel_off() {
    g_mk_off.store(true, std::memory_order_relaxed);
    const OnDevice on(device_);
    if (cs_) (void) cudaStreamSynchronize(cs_);
    mk_in_graph_ = false;
    {
        bool any_tree = false;
        for (int s = 0; s < 2 && !any_tree; ++s)
            for (int t = 0; t <= strata::spec::TreePlan::kMaxT; ++t)
                if (exec_tree_[s][t] != nullptr || exec_tree_nr_[s][t] != nullptr) { any_tree = true; break; }
        if (!any_tree) {
            solo_layer_ar_captured_ = false;
            solo_layer_ar_active_ = false;
            solo_layer_ar_mask_ = 0;
        }
    }
#ifdef STRATA_WITH_LOOP
    const bool was_bypass = bypass_loaded_;
    if (was_bypass) select_loop_bypass(false);
#endif
    for (auto& row : exec_)
        for (auto& e : row)
            if (e != nullptr) { (void) cudaGraphExecDestroy(e); e = nullptr; }
    for (auto& row : exec_nr_)
        for (auto& e : row)
            if (e != nullptr) { (void) cudaGraphExecDestroy(e); e = nullptr; }
#ifdef STRATA_WITH_LOOP
    for (size_t v = 0; v < cyc_graphs_.size(); ++v) {
        if ((int) v == cyc_loaded_) { cyc_graphs_[v] = CycGraphs{}; continue; }
        for (auto* tab : {&cyc_graphs_[v].exec, &cyc_graphs_[v].exec_nr})
            for (auto& row : *tab)
                for (auto& e : row)
                    if (e != nullptr) { (void) cudaGraphExecDestroy(e); e = nullptr; }
    }
    for (auto* tab : {&bypass_graphs_.exec, &bypass_graphs_.exec_nr})
        for (auto& row : *tab)
            for (auto& e : row)
                if (e != nullptr) { (void) cudaGraphExecDestroy(e); e = nullptr; }
    if (was_bypass) select_loop_bypass(true);
#endif
}

// set_pcie_balance: each stamped step's times into the model's fits (PcieModel::sample), solved once a window.
void Verifier::pcie_balance_window(int64_t steps, int G) {
    const volatile unsigned long long* st = h_bal_;
    PcieModel& M = *bal_;
    for (int64_t k = 0; k < steps; ++k) {
        const size_t i = (size_t) ((k / G) * 2 + k % G);
        if (!bal_ok_[i]) continue;
        const unsigned long long ta = st[4 * i], tb = st[4 * i + 1], tw = st[4 * i + 2];
        if (ta == 0 || tb < ta || tw < tb || tw - ta > 1000000000ull) continue;   // not stamped in this window
        M.sample(bal_nc_[i], bal_np_[i], bal_p_[i], (double) (tw - ta) * 1e-6);
    }
    M.solve();
}

void Verifier::set_plan_slot(int grp) {
    const int64_t cap = sink_.cap;
    int32_t* base = h_plan_ + (size_t) grp * (size_t) plan_i32_;
    const int64_t i32 = 4 + (cap + 1) + cap + cap;
    const int64_t ptr_off = (i32 + 1) & ~1ll;
    sink_.counts = base;
    sink_.start = base + 4;
    sink_.dst = sink_.start + cap + 1;
    sink_.tok = sink_.dst + cap;
    sink_.ptr = (unsigned long long*) (base + ptr_off);
    sink_.ptr2 = sink_.ptr + cap;
    sink_.start2 = base + ptr_off + 4 * cap;
    sink_.dst2 = (unsigned long long*) (base + dst2_off_);
    const int G = last_batch_ ? 1 : (groups_[last_t_] > 0 ? groups_[last_t_] : 1);
    const int64_t per = G == 2 ? staging_blobs_ / 2 : staging_blobs_;
    sink_.staging = (unsigned long long) (staging_ + (size_t) (grp * per) * strata::kernels::cpu::expert_layout().max_blob);
    sink_.device_hits_only = !last_batch_ && device_hits_active();
    sink_.host_zeroes_hits = false;
    sink_.staging_cap = per;
    const int tb = G == 2 && grp == 1 ? (last_t_ + 1) / 2 : 0;
    // STRATA_P2P_DECODE_SCATTER=1 (opt-in; #6023 had it always on): the decode peer writes its experts' outputs straight into this
    // buffer over P2P (expert_pool_dispatch_multi); unset, they come back through the host as before.
    static const bool p2p_scatter = [] {
        const char* v = std::getenv("STRATA_P2P_DECODE_SCATTER");
        return v != nullptr && v[0] != '\0' && v[0] != '0';
    }();
    sink_.hit_out_dev = (p2p_scatter && hit_out_ != nullptr && ss_ != nullptr && g_ != nullptr)
                            ? hit_out_ + (size_t) tb * ss_->k * g_->n_embd
                            : nullptr;
}

// Flag B only rises: a host function of an earlier layer may run after a later layer already raised it directly.
void Verifier::raise_flag(uint32_t* flag, uint32_t value) { strata::core::flag_raise_max(flag, value); }

// Flag B for layer `want - 1`, behind every copy queued on the copy stream (PR #5096, @AlanJager).  The counter only
// rises and the graph waits for "flag B >= layer + 1", so raising it on the spot for a layer with nothing to copy
// releases an earlier layer (or the other token group of a split window) whose uploads are still in flight.
void Verifier::raise_flag_b_ordered(uint32_t want) {
    FlagSet& fs = flag_sets_[(want - 1) % (sizeof flag_sets_ / sizeof flag_sets_[0])];
    const cudaError_t e = strata::core::raise_flag_b_ordered(copy_used_, copy_, &fs, h_flagB_, want, m_flagB_);
    if (e != cudaSuccess) {
        // The flag was not raised: the consumers must not be released to staging that is still being written.
        std::fprintf(stderr, "strata DMA: ordered flag B completion failed: %s\n", cudaGetErrorString(e));
        std::fflush(stderr);
        release_gpu_waits(5000);
        std::abort();
    }
}

// Plan v0.3 P6: the PCIe share by DMA.  The copy engine moves the blobs while the CPU computes its own share and the
// GPU its VRAM experts; a host function raises flag B when they have landed (the graph waits for it before the PCIe
// groups).  Staging is split between the two token groups of a split window.
void Verifier::fetch_dma(void* ctx, const uint8_t* const* src, int n, size_t bytes) {
    Verifier* v = (Verifier*) ctx;
    const uint32_t want = v->cur_layer_ + 1;
    if (n <= 0) { v->raise_flag_b_ordered(want); return; }   // an empty plan stays behind the copies already queued
    v->copy_used_ = true;
    uint8_t* stage = (uint8_t*) v->sink_.staging;                  // this group's half in a split window
    // STRATA_DMA_BATCH (midhatn's #807, F12): the group's independent uploads (staging or direct dst2 cache-slot
    // admissions) go through copy_expert_blobs, which checks every submission result and fails closed so flag B never
    // releases consumers to expert weights that were not copied.
    const int batch_mode = strata::core::dma_batch_mode();
    const auto copied = strata::core::copy_expert_blobs(stage, src, n, bytes, v->copy_, batch_mode, v->sink_.dst2);
    if (copied != cudaSuccess) {
        std::fprintf(stderr, "strata DMA: expert upload failed: %s\n", cudaGetErrorString(copied));
        std::fflush(stderr);
        v->release_gpu_waits(5000);
        std::abort();
    }
    v->raise_flag_b_ordered(want);   // copy_used_ is set: the host function runs after this group's uploads
}

void Verifier::publish_plan(void* ctx) {
    Verifier* v = (Verifier*) ctx;
    strata_store_fence();
    *(volatile uint32_t*) v->h_flagA_ = v->cur_layer_ + 1;
}

void Verifier::ensure_head_logits(int T, bool sync) const {
#if defined(STRATA_GPU_METAL)
    (void) T;
    (void) sync;
#else
    if (!bp_state_.needs_materialize() || T < 1 ||
        head_ == nullptr || !head_->loaded() || head_mixed_ == nullptr || head_logits_ == nullptr)
        return;
    const OnDevice on_device(device_);
    const int64_t N = g_->n_embd;
    // Materialize in chunks of xq_'s full capacity (min(max_t_, kVerifyMaxT)) rather than kFusedGrMaxT (=8),
    // avoiding redundant ceil(T/8)x output.weight reads on wide non-greedy windows.
    const int step = std::max(1, std::min(max_t_, strata::kernels::kVerifyMaxT));
    for (int h0 = 0; h0 < T; h0 += step) {
        const int HT = std::min(T - h0, step);
        strata::kernels::native_quantize_q8_1(head_mixed_ + (size_t) h0 * N, xq_, (int) N, HT, cs_);
#if defined(STRATA_Q4_LITE) && defined(STRATA_Q4_SM120_FILL)
        // STRATA_HEAD_WIDE: the logits with the rounding that made this window's picks (mode 2 has another one than native_mmvq)
        if (strata::kernels::head_wide_wanted(head_->type(), (int) N, (int) n_vocab_, HT) &&
            strata::kernels::head_wide(head_->weights(), xq_, HT, (int) n_vocab_, head_logits_ + (size_t) h0 * (size_t) n_vocab_, nullptr, nullptr,
                                       nullptr, 0, cs_)) continue;
#endif
        strata::kernels::native_mmvq(head_->type(), head_->weights(), xq_,
                                     head_logits_ + (size_t) h0 * (size_t) n_vocab_,
                                     (int) N, (int) n_vocab_, HT, cs_);
    }
    if (sync) (void) cudaStreamSynchronize(cs_);
    bp_state_.mark_materialized();
#endif
}

bool Verifier::window_logprobs(const int32_t* targets, int T, int64_t pos0, int32_t extra_id, std::FILE* out,
                               std::string& err) {
    if (next_ != nullptr) return next_->window_logprobs(targets, T, pos0, extra_id, out, err);
    const OnDevice on_device(device_);
#if defined(STRATA_GPU_METAL)
    // the head logits are the Metal window's (window_copy_logits, row by row)
    if (n_vocab_ <= 0 || T <= 0 || targets == nullptr || out == nullptr) {
        err = "window_logprobs: no head logits for this window";
        return false;
    }
    std::vector<float> h((size_t) T * (size_t) n_vocab_);
    for (int t = 0; t < T; ++t)
        if (!strata::metal_engine::window_copy_logits(metal_, t, h.data() + (size_t) t * (size_t) n_vocab_)) {
            err = "window_logprobs: the head logits copy failed";
            return false;
        }
#else
    if (head_logits_ == nullptr || n_vocab_ <= 0 || T <= 0 || targets == nullptr || out == nullptr) {
        err = "window_logprobs: no head logits for this window";
        return false;
    }
    ensure_head_logits(T, true);
    ensure_full_logits(T, true);
    // run() synchronized cs_ before returning, so the head of this window is complete
    std::vector<float> h((size_t) T * (size_t) n_vocab_);
    if (cudaMemcpy(h.data(), head_logits_, h.size() * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) {
        err = "window_logprobs: the head logits copy failed";
        return false;
    }
#endif
    // STRATA_FORCE_FAULT=<m>:<bias> (test only, off by default, no output): adds <bias> to the logit of every token id divisible by <m>
    // before the rows are scored, so the token-forcing checker (tools/force_check.py) can be shown to reject a faulty build
    {
        static const std::pair<int64_t, float> fault = [] {
            const char* v = std::getenv("STRATA_FORCE_FAULT");
            long long m = 0;
            float b = 0.0f;
            if (v != nullptr && std::sscanf(v, "%lld:%f", &m, &b) == 2 && m > 0) return std::make_pair((int64_t) m, b);
            return std::make_pair((int64_t) 0, 0.0f);
        }();
        if (fault.first > 0)
            for (int t = 0; t < T; ++t)
                for (int64_t v = 0; v < n_vocab_; v += fault.first) h[(size_t) t * (size_t) n_vocab_ + (size_t) v] += fault.second;
    }
    for (int t = 0; t < T; ++t) {
        const float* row = h.data() + (size_t) t * (size_t) n_vocab_;
        const int32_t tgt = targets[t];
        if (tgt < 0 || (int64_t) tgt >= n_vocab_) continue;
        int64_t top = 0;
        for (int64_t v = 1; v < n_vocab_; ++v)
            if (row[v] > row[top]) top = v;
        const double maxv = row[top];
        const bool has_extra = extra_id >= 0 && (int64_t) extra_id < n_vocab_;
        double sum = 0.0, sum_without = 0.0;   // the second skips extra_id: no cancellation when it holds ~all mass
        for (int64_t v = 0; v < n_vocab_; ++v) {
            const double e = std::exp((double) row[v] - maxv);
            sum += e;
            if (v != (int64_t) extra_id) sum_without += e;
        }
        const double lse = maxv + std::log(sum);
        const double extra = has_extra ? (double) row[extra_id] - lse : NAN;
        const double without = has_extra && tgt != extra_id && sum_without > 0.0
                                   ? (double) row[tgt] - (maxv + std::log(sum_without)) : NAN;
        std::fprintf(out, "%lld\t%d\t%.9f\t%lld\t%.9f\t%d\t%.9f\t%.9f", (long long) (pos0 + t), (int) tgt,
                     (double) row[tgt] - lse, (long long) top, maxv - lse, (int) (top == (int64_t) tgt), extra,
                     without);
        // STRATA_LOGPOS_TOPK=K: the K most likely tokens and their log-probabilities too (`id:logprob`), for a
        // top-k comparison with another engine on the same tokens (docs/UNSLOTH_Q4.md)
        static const int topk = [] {
            const char* v = std::getenv("STRATA_LOGPOS_TOPK");
            return v != nullptr ? std::max(0, std::min(256, std::atoi(v))) : 0;
        }();
        if (topk > 0) {
            std::vector<int32_t> order((size_t) n_vocab_);
            for (int64_t v = 0; v < n_vocab_; ++v) order[(size_t) v] = (int32_t) v;
            std::partial_sort(order.begin(), order.begin() + topk, order.end(),
                              [&](int32_t a, int32_t b) { return row[a] > row[b]; });
            for (int j = 0; j < topk; ++j)
                std::fprintf(out, "\t%d:%.6f", order[(size_t) j], (double) row[order[(size_t) j]] - lse);
        }
        std::fprintf(out, "\n");
    }
    std::fflush(out);
    return true;
}

namespace { bool g_commit_async = false, g_split_commit_async = false; }
void Verifier::set_commit_async(bool on) { g_commit_async = on && std::getenv("STRATA_COMMIT_SYNC") == nullptr; }
void Verifier::set_split_commit_async(bool on) { g_split_commit_async = on; }

bool Verifier::run_tree(int T, const strata::spec::TreePlan& tree, int64_t pos0, PoolMultiFn pool, void* user,
                        int32_t* out, std::string& err) {
#if defined(STRATA_GPU_METAL)
    (void) T; (void) tree; (void) pos0; (void) pool; (void) user; (void) out;
    err = "verify: run_tree is not supported on Metal";
    return false;
#else
    if (T < 2 || T > strata::spec::TreePlan::kMaxT || T > tree.T) {
        err = "verify: run_tree T out of range [2, 8]";
        return false;
    }
    if (next_ != nullptr || lb_ > 0) {
        err = "verify: run_tree requires a single-GPU verifier";
        return false;
    }
    if (ss_->ple.ready() &&
        ((ss_->ple.w.key_bf16 == nullptr && ss_->ple.w.key_native_data == nullptr) ||
         ss_->ple.w.value_bf16 == nullptr)) {
        err = "verify: run_tree requires BF16 or native PLE key and BF16 value weights";
        return false;
    }
    struct Guard {
        const strata::spec::TreePlan*& slot;
        ~Guard() { slot = nullptr; }
    } g{active_tree_};
    active_tree_ = &tree;
    return run(T, tree.tok, pos0, pool, user, out, err);
#endif
}

bool Verifier::capture_commit_tree(std::string& err) {
#if defined(STRATA_GPU_METAL)
    err = "verify: capture_commit_tree is not supported on Metal";
    return false;
#else
    if (commit_tree_exec_ != nullptr) return true;
    using namespace strata::kernels;
    const ModelGeometry& g = *g_;
    SessionState& ss = *ss_;
    const QsaShapes s = shapes_of(g);
    const int64_t N = g.n_embd, C = g.ssm_conv_channels, HV = g.ssm_v_heads, ID = g.idx_key_dim, MT = max_t_;
    const uint64_t gdn_floats = (uint64_t) g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size +
                                (uint64_t) g.ssm_conv_channels * (g.ssm_d_conv - 1);
    const int64_t TS = (s.idx_block - 1) * ID;
    const int64_t HS = (int64_t) NG_HIST * NG_HC_DIM;

    if (cudaStreamBeginCapture(cs_, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
        err = "verify: begin tree commit capture failed";
        return false;
    }
    bool ok = true;
    try {
        copy_i32_from_mapped(d_tree_commit_, m_tree_commit_, 64, cs_);
        copy_i32_from_mapped(commit_, m_commit_, 2 + MT, cs_);
        int64_t n_gdn = 0, n_qsa = 0;
        for (int64_t l = lb_; l < le_; ++l) (is_qsa_layer(g, l) ? n_qsa : n_gdn) += 1;

        if (n_gdn > 0) {
            gdn_tree_commit_layers(
                ss.gdn_state, (int64_t) gdn_floats,
                (int64_t) g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size,
                qkv_L_, MT * C, h_L_, MT * C, gate_L_, beta_L_, MT * HV,
                (int) C, (int) g.ssm_k_heads, (int) HV, (int) n_gdn, d_tree_commit_, cs_);
        }
        if (n_qsa > 0) {
            QsaTreeKvLayers kvl{};
            QsaIndexerLayers il{};
            int nq = 0;
            int64_t mc = -1;
            for (int64_t l = lb_, qi = 0; l < le_; ++l) {
                if (!is_qsa_layer(g, l)) continue;
                const WeightRef* wikn = need(LayerView(*wt_, l), "indexer.k_norm.weight", err);
                if (!wikn || nq >= QsaTreeKvLayers::kMax || nq >= QsaIndexerLayers::kMax) { ok = false; break; }
                const QsaState& st = ss.qsa_states[qi];
                mc = st.max_cells;
                kvl.k_pool[nq] = st.k_pool; kvl.v_pool[nq] = st.v_pool;
                kvl.k_q[nq] = st.k_q; kvl.v_q[nq] = st.v_q;
                kvl.k_scale[nq] = st.k_scale; kvl.v_scale[nq] = st.v_scale;
                kvl.k_q4[nq] = st.k_q4; kvl.v_q4[nq] = st.v_q4;
                kvl.page_table[nq] = st.page_table;
                kvl.host[nq] = st.host;
                kvl.mode[nq] = st.kv_hybrid ? 3 : (st.kv_q4 ? 2 : (st.kv_int8 ? 1 : 0));

                il.gamma[nq] = (const float*) wikn->data;
                il.tail_src[nq] = tail_snap_ + (size_t) qi * TS;
                il.tail[nq] = st.idx_tail; il.dead[nq] = st.idx_dead;
                il.pooled[nq] = st.idx_pooled; il.block_pos[nq] = st.idx_block_pos;
                il.page_table[nq] = st.idx_pooled_shared ? st.page_table : nullptr;
                il.pooled_pages[nq] = (st.idx_pooled_shared && st.shared_kv && st.shared_kv->arena)
                                          ? st.shared_kv->arena->total_pages : 0;
                ++nq;
                ++qi;
            }
            if (ok && nq > 0) {
                qsa_tree_compact_kv_layers(kvl, nq, s, d_tree_commit_, cs_);
                qsa_tree_compact_idx_raw_layers(idx_raw_L_, MT * ID, (int) ID, nq, d_tree_commit_, cs_);
                native_qsa_indexer_append_steps_layers(idx_raw_L_, MT * ID, commit_ + 2, 1,
                                                       (int) MT, 0, EPS, il, nq, s, mc, rope_scaling(), cs_);
            }
        }
        if (ok && ss.ple.ready() && ple_stage()) {
            copy_indexed(ss.ple.hist, hist_snap_, HS, commit_ + 1, HS, cs_);
        }
        if (ok && tap_dev_ != nullptr && !tap_layers_.empty()) {
            tap_tree_compact(tap_dev_, (int64_t) tap_layers_.size() * N, d_tree_commit_, cs_);
        }
        if (ok && R_ != nullptr && strata::core::r9700_q4_draft_active()) {
            tap_tree_compact(R_, (int64_t) g.hc * N, d_tree_commit_, cs_);
        }
    } catch (const std::exception& e) {
        err = std::string("verify tree commit: ") + e.what();
        ok = false;
    }
    cudaGraph_t graph = nullptr;
    const cudaError_t ce = cudaStreamEndCapture(cs_, &graph);
    if (!ok) {
        if (graph) cudaGraphDestroy(graph);
        return false;
    }
    if (ce != cudaSuccess) {
        if (graph) cudaGraphDestroy(graph);
        err = std::string("verify: tree commit capture: ") + cudaGetErrorString(ce);
        return false;
    }
    const bool made = instantiate_evicting(commit_tree_exec_, graph, {}, "verify: tree commit instantiate: ", err, 0);
    cudaGraphDestroy(graph);
    return made;
#endif
}

bool Verifier::run_tree16(int T, const strata::spec::TreePlan16& tree, int64_t pos0, PoolMultiFn pool, void* user,
                          int32_t* out, std::string& err) {
#if defined(STRATA_GPU_METAL)
    (void) T; (void) tree; (void) pos0; (void) pool; (void) user; (void) out;
    err = "verify: run_tree16 is not supported on Metal";
    return false;
#else
#if defined(STRATA_Q4_LITE) && defined(STRATA_RTX30_CUDA)
    if (!strata::core::r9700_q4_active() && !strata::core::kqp_draft_active() && !strata::core::rtx30_q4_active() && !strata::spec::df2_tree16_cal_enabled()) {
        err = "verify: run_tree16 requires STRATA_R9700_Q4=1 on gfx1201, STRATA_KQP_CUDA=1 on CUDA, STRATA_RTX30_Q4=1 on sm_86, or STRATA_DF2_TREE16_CAL=1 on CUDA";
#elif defined(STRATA_RTX30_CUDA)
    if (!strata::core::r9700_q4_active() && !strata::core::kqp_draft_active() && !strata::core::rtx30_q4_active()) {
        err = "verify: run_tree16 requires STRATA_R9700_Q4=1 on gfx1201, STRATA_KQP_CUDA=1 on CUDA or STRATA_RTX30_Q4=1 on sm_86";
#else  // not STRATA_RTX30_CUDA: the base text
    if (!strata::core::r9700_q4_active() && !strata::core::kqp_draft_active()) {
        err = "verify: run_tree16 requires STRATA_R9700_Q4=1 on gfx1201 or STRATA_KQP_CUDA=1 on CUDA";
#endif  // STRATA_RTX30_CUDA
        return false;
    }
    if (T < 2 || T > strata::spec::TreePlan16::kMaxT || T > max_t_ || T > tree.T) {
        err = "verify: tree16 width out of range";
        return false;
    }
    if (T <= strata::spec::TreePlan::kMaxT && tree.is_linear_prefix(T)) {
        return run(T, tree.tok, pos0, pool, user, out, err);
    }
    if (tree.is_linear_prefix(T)) {
        return run(T, tree.tok, pos0, pool, user, out, err);
    }
    struct Guard16 {
        const strata::spec::TreePlan16*& slot;
        ~Guard16() { slot = nullptr; }
    } guard{active_tree16_};
    active_tree16_ = &tree;
    return run(T, tree.tok, pos0, pool, user, out, err);
#endif
}

#if defined(STRATA_Q4_LITE)
// Replaying an accepted prefix restores the tail, but a prefix ending before
// the next block boundary does not overwrite a pooled key from a rejected row.
// Repair it on the commit stream before publishing completion.
static bool rewind_qsa_prefix(SessionState& state, const ModelGeometry& g, int64_t first,
                              int proposed, int kept, void* stream, std::string& err) {
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_HIP) && !defined(__HIPCC__) && !defined(STRATA_USE_SYCL)
    using namespace strata::kernels;
    if (kept == proposed || !state.qsa_alloc || state.meta_only || g.idx_block != 4 || g.idx_key_dim != 128) return true;
    const int64_t row = qsa_rewind_row(first, proposed, kept, g.idx_block);
    if (row == -1) return true;
    if (row < 0 || !state.qsa_states || first + kept > state.max_cells) {
        err = "verify: invalid QSA rewind span";
        return false;
    }
    QsaIndexerLayers layers{};
    int count = 0;
    try {
        for (int64_t i = 0; i < state.qsa_alloc; ++i) {
            const QsaState& st = state.qsa_states[state.qsa_ord0 + i];
            // Paged scores already read a separate spare. Their physical rows are shared.
            if (st.idx_pooled_shared || st.idx_pooled_f16) continue;
            if (!st.idx_dead || !st.idx_pooled || !st.idx_block_pos || row >= st.idx_pooled_rows ||
                (st.idx_pooled_q8 != nullptr) != (st.idx_pooled_q8_meta != nullptr)) {
                err = "verify: invalid QSA spare row";
                return false;
            }
            layers.dead[count] = st.idx_dead;
            layers.pooled[count] = st.idx_pooled;
            layers.block_pos[count] = st.idx_block_pos;
            if (++count == QsaIndexerLayers::kMax) {
                native_qsa_restore_spare(layers, count, row, stream);
                count = 0;
            }
        }
        if (count) native_qsa_restore_spare(layers, count, row, stream);
        for (int64_t i = 0; i < state.qsa_alloc; ++i) {
            const QsaState& st = state.qsa_states[state.qsa_ord0 + i];
            if (!st.idx_pooled_shared && !st.idx_pooled_f16 && st.idx_pooled_q8)
                e12_decode_quantize_pooled_rows(st.idx_pooled, st.idx_pooled_q8, st.idx_pooled_q8_meta, row, 1, stream);
        }
    } catch (const std::exception& ex) {
        err = std::string("verify: restoring QSA spare row: ") + ex.what();
        return false;
    }
#else
    (void) state; (void) g; (void) first; (void) proposed; (void) kept; (void) stream; (void) err;
#endif
    return true;
}
#endif

bool Verifier::commit_tree16(const int32_t* path, int n_keep, std::string& err) {
#if defined(STRATA_GPU_METAL)
    (void) path; (void) n_keep;
    err = "verify: commit_tree16 is not supported on Metal";
    return false;
#else
#if defined(STRATA_Q4_LITE) && !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL)
    bool tp2_c1_sub = false, tp2_c1_ok = true;
    std::string tp2_c1_err;
    if (tp2_rank_ == 0 && tp2_peer_ != nullptr && tp2_worker_ != nullptr) {
        Verifier* p1 = tp2_peer_;
        tp2_c1_sub = true;
        tp2_worker_->submit([&tp2_c1_ok, &tp2_c1_err, p1, path, n_keep] {
            tp2_c1_ok = p1->commit_tree16(path, n_keep, tp2_c1_err);
        });
    }
    struct Tp2Ct16Join {
        Tp2Worker* w = nullptr;
        bool* sub = nullptr;
        ~Tp2Ct16Join() { if (sub && *sub && w) { w->wait(); *sub = false; } }
    } tp2_cj16{tp2_worker_, &tp2_c1_sub};
#endif
    const OnDevice on_device(device_);
#if defined(STRATA_Q4_LITE) && defined(STRATA_RTX30_CUDA)
    if (!strata::core::r9700_q4_active() && !strata::core::kqp_draft_active() && !strata::core::rtx30_q4_active() && !strata::spec::df2_tree16_cal_enabled()) {
        err = "verify: commit_tree16 requires STRATA_R9700_Q4=1 on gfx1201, STRATA_KQP_CUDA=1 on CUDA, STRATA_RTX30_Q4=1 on sm_86, or STRATA_DF2_TREE16_CAL=1 on CUDA";
#elif defined(STRATA_RTX30_CUDA)
    if (!strata::core::r9700_q4_active() && !strata::core::kqp_draft_active() && !strata::core::rtx30_q4_active()) {
        err = "verify: commit_tree16 requires STRATA_R9700_Q4=1 on gfx1201, STRATA_KQP_CUDA=1 on CUDA or STRATA_RTX30_Q4=1 on sm_86";
#else  // not STRATA_RTX30_CUDA: the base text
    if (!strata::core::r9700_q4_active() && !strata::core::kqp_draft_active()) {
        err = "verify: commit_tree16 requires STRATA_R9700_Q4=1 on gfx1201 or STRATA_KQP_CUDA=1 on CUDA";
#endif  // STRATA_RTX30_CUDA
        return false;
    }
    if (n_keep < 1 || n_keep > last_t_ || n_keep > kTreeCap || path == nullptr) {
        err = "verify: tree16 commit count out of range";
        return false;
    }
    if (!capture_commit_tree(err)) return false;
    const Clock::time_point t0 = Clock::now();
    h_tree_commit_[0] = n_keep;
    h_tree_commit_[1] = (int32_t) last_pos0_;
    for (int k = 0; k < kTreeCap; ++k)
        h_tree_commit_[2 + k] = (k < n_keep) ? path[k] : 0;
    h_commit_[0] = n_keep;
    h_commit_[1] = path[n_keep - 1];
    for (int t = 0; t < max_t_; ++t)
        h_commit_[2 + t] = t < n_keep ? (int32_t) (last_pos0_ + t) : -1;
    std::atomic_thread_fence(std::memory_order_seq_cst);
    const cudaError_t le = cudaGraphLaunch(commit_tree_exec_, cs_);
    if (le != cudaSuccess) {
        err = std::string("verify: tree16 commit launch: ") + cudaGetErrorString(le);
        return false;
    }
#if defined(STRATA_Q4_LITE)
    if (!rewind_qsa_prefix(*ss_, *g_, last_pos0_, last_t_, n_keep, cs_, err)) return false;
#endif
    const bool non_linear_taps = (tap_dev_ != nullptr && !tap_layers_.empty() && path[n_keep - 1] != n_keep - 1);
    if (!g_commit_async || next_ != nullptr || non_linear_taps) {
        const cudaError_t se = cudaStreamSynchronize(cs_);
        if (se != cudaSuccess) {
            err = std::string("verify: tree16 commit: ") + cudaGetErrorString(se);
            return false;
        }
    } else {
        const cudaError_t re = cudaEventRecord(commit_done_, cs_);
        if (re != cudaSuccess) {
            err = std::string("verify: tree16 commit event: ") + cudaGetErrorString(re);
            return false;
        }
        (void) cudaStreamQuery(cs_);
        commit_pending_ = true;
    }
    if (ple_stage()) {
        for (int k = 0; k < n_keep; ++k) {
            ss_->ple_prev[0] = ss_->ple_prev[1];
            ss_->ple_prev[1] = last_tokens_[path[k]];
        }
    }
#ifdef STRATA_WITH_LOOP
    if (h_cd_omega_ != nullptr) {
        int32_t kept_toks[kTreeCap];
        for (int k = 0; k < n_keep; ++k) kept_toks[k] = last_tokens_[path[k]];
        const auto& la = strata::kernels::loop_adapter();
        loop_cd_in_thinking_ = strata::kernels::loop_think_state_after(
            kept_toks, n_keep, la.think_start_id, la.think_end_id, loop_cd_in_thinking_);
    }
#endif
    ms_commit += ms_since(t0);
#if defined(STRATA_Q4_LITE) && !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL)
    if (tp2_c1_sub) {
        tp2_worker_->wait();
        tp2_c1_sub = false;
        if (!tp2_c1_ok) { err = "verify TP2 rank 1 commit_tree16: " + tp2_c1_err; return false; }
    }
#endif
    return true;
#endif
}

bool Verifier::commit_tree(const int32_t* path, int n_keep, std::string& err) {
#if defined(STRATA_GPU_METAL)
    (void) path; (void) n_keep;
    err = "verify: commit_tree is not supported on Metal";
    return false;
#else
#if defined(STRATA_Q4_LITE) && !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL)
    bool tp2_c1_sub = false, tp2_c1_ok = true;
    std::string tp2_c1_err;
    if (tp2_rank_ == 0 && tp2_peer_ != nullptr && tp2_worker_ != nullptr) {
        Verifier* p1 = tp2_peer_;
        tp2_c1_sub = true;
        tp2_worker_->submit([&tp2_c1_ok, &tp2_c1_err, p1, path, n_keep] {
            tp2_c1_ok = p1->commit_tree(path, n_keep, tp2_c1_err);
        });
    }
    struct Tp2CtJoin {
        Tp2Worker* w = nullptr;
        bool* sub = nullptr;
        ~Tp2CtJoin() { if (sub && *sub && w) { w->wait(); *sub = false; } }
    } tp2_cjt{tp2_worker_, &tp2_c1_sub};
#endif
    const OnDevice on_device(device_);
    if (n_keep < 1 || n_keep > last_t_ || n_keep > strata::spec::TreePlan::kMaxT || path == nullptr) {
        err = "verify: tree commit count out of range";
        return false;
    }
    if (!capture_commit_tree(err)) return false;
    const Clock::time_point t0 = Clock::now();
    h_tree_commit_[0] = n_keep;
    h_tree_commit_[1] = (int32_t) last_pos0_;
    for (int k = 0; k < strata::spec::TreePlan::kMaxT; ++k)
        h_tree_commit_[2 + k] = (k < n_keep) ? path[k] : 0;
    h_commit_[0] = n_keep;
    h_commit_[1] = path[n_keep - 1];
    for (int t = 0; t < max_t_; ++t)
        h_commit_[2 + t] = t < n_keep ? (int32_t) (last_pos0_ + t) : -1;
    std::atomic_thread_fence(std::memory_order_seq_cst);
    const cudaError_t le = cudaGraphLaunch(commit_tree_exec_, cs_);
    if (le != cudaSuccess) {
        err = std::string("verify: tree commit launch: ") + cudaGetErrorString(le);
        return false;
    }
    // If non-linear path compacted tap_dev_, sync before DFlash2's separate stream reads tap_dev_.
#if defined(STRATA_Q4_LITE)
    if (!rewind_qsa_prefix(*ss_, *g_, last_pos0_, last_t_, n_keep, cs_, err)) return false;
#endif
    const bool non_linear_taps = (tap_dev_ != nullptr && !tap_layers_.empty() && path[n_keep - 1] != n_keep - 1);
    if (!g_commit_async || next_ != nullptr || non_linear_taps) {
        const cudaError_t se = cudaStreamSynchronize(cs_);
        if (se != cudaSuccess) {
            err = std::string("verify: tree commit: ") + cudaGetErrorString(se);
            return false;
        }
    } else {
        const cudaError_t re = cudaEventRecord(commit_done_, cs_);
        if (re != cudaSuccess) {
            err = std::string("verify: tree commit event: ") + cudaGetErrorString(re);
            return false;
        }
        (void) cudaStreamQuery(cs_);
        commit_pending_ = true;
    }
    if (ple_stage()) {
        for (int k = 0; k < n_keep; ++k) {
            ss_->ple_prev[0] = ss_->ple_prev[1];
            ss_->ple_prev[1] = last_tokens_[path[k]];
        }
    }
#ifdef STRATA_WITH_LOOP
    if (h_cd_omega_ != nullptr) {
        int32_t kept_toks[strata::spec::TreePlan::kMaxT];
        for (int k = 0; k < n_keep; ++k) kept_toks[k] = last_tokens_[path[k]];
        const auto& la = strata::kernels::loop_adapter();
        loop_cd_in_thinking_ = strata::kernels::loop_think_state_after(
            kept_toks, n_keep, la.think_start_id, la.think_end_id, loop_cd_in_thinking_);
    }
#endif
    ms_commit += ms_since(t0);
#if defined(STRATA_Q4_LITE) && !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL)
    if (tp2_c1_sub) {
        tp2_worker_->wait();
        tp2_c1_sub = false;
        if (!tp2_c1_ok) { err = "verify TP2 rank 1 commit_tree: " + tp2_c1_err; return false; }
    }
#endif
    return true;
#endif
}

#if defined(STRATA_Q4_LITE) && !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL)
bool Verifier::tp2_prepare_capture(int T, int64_t pos0, std::string& err,
                                   const strata::spec::TreePlan* tree,
                                   const strata::spec::TreePlan16* tree16) {
    const OnDevice on_device(device_);
    refresh_ar();
    sel_long_ = select_graph(pos0, T, false);
    active_tree_ = tree;
    active_tree16_ = tree16;
    struct ClearTree {
        const strata::spec::TreePlan*& a;
        const strata::spec::TreePlan16*& b;
        ~ClearTree() { a = nullptr; b = nullptr; }
    } clr{active_tree_, active_tree16_};
    if (!capture(T, err)) return false;
    return (tree != nullptr || tree16 != nullptr) ? capture_commit_tree(err) : capture_commit(err);
}
#endif

bool Verifier::commit(int n_keep, std::string& err) {
    if (ss_ == nullptr || ss_->meta_only) {
        err = "verify: solo commit() cannot execute on a metadata-only session (use commit_slot_prefixes)";
        return false;
    }
#if defined(STRATA_GPU_METAL)
    return strata::metal_engine::window_commit(metal_, n_keep, err);
#endif
#if defined(STRATA_Q4_LITE) && !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL)
    bool tp2_c1_sub = false, tp2_c1_ok = true;
    std::string tp2_c1_err;
    if (tp2_rank_ == 0 && tp2_peer_ != nullptr && tp2_worker_ != nullptr) {
        Verifier* p1 = tp2_peer_;
        tp2_c1_sub = true;
        tp2_worker_->submit([&tp2_c1_ok, &tp2_c1_err, p1, n_keep] {
            tp2_c1_ok = p1->commit(n_keep, tp2_c1_err);
        });
    }
    struct Tp2CommitJoin {
        Tp2Worker* w = nullptr;
        bool* sub = nullptr;
        ~Tp2CommitJoin() { if (sub && *sub && w) { w->wait(); *sub = false; } }
    } tp2_cj{tp2_worker_, &tp2_c1_sub};
#endif
    const OnDevice on_device(device_);
    if (n_keep < 1 || n_keep > last_t_) { err = "verify: commit count out of range"; return false; }
    if (!capture_commit(err)) return false;
    const Clock::time_point t0 = Clock::now();
    h_commit_[0] = n_keep;
    h_commit_[1] = n_keep - 1;
    for (int t = 0; t < max_t_; ++t) h_commit_[2 + t] = t < n_keep ? (int32_t) (last_pos0_ + t) : -1;
    if (last_t_ == 1 && !always_publish_ && one_token_self_commit() && !STRATA_QFUSE_BLOCKS_SELF_COMMIT()) {
        // a one-token window has advanced the state itself (record_window): no commit graph. (Not with STRATA_QFUSE: its windows
        // do not self-commit, see `self_commit` there - skipping the commit here left the GDN state and the indexer tail one token behind.)
    } else {
        std::atomic_thread_fence(std::memory_order_seq_cst);
        // STRATA_COMMIT_TIMING=1 (measurement only): the commit graph's GPU time, from an event pair around it (read at the
        // next commit, when the pair has long completed); printed every 300 commits
        static struct CommitTiming {
            bool on = false, pending = false;
            cudaEvent_t b = nullptr, e = nullptr;
            double ms = 0;
            int64_t n = 0;
            CommitTiming() { const char* v = std::getenv("STRATA_COMMIT_TIMING"); on = v != nullptr && v[0] == '1'; }
        } ct;
        if (ct.on && ct.b == nullptr &&
            (cudaEventCreate(&ct.b) != cudaSuccess || cudaEventCreate(&ct.e) != cudaSuccess)) { ct.on = false; (void) cudaGetLastError(); }
        if (ct.on && ct.pending) {
            float ms = 0;
            if (cudaEventSynchronize(ct.e) == cudaSuccess && cudaEventElapsedTime(&ms, ct.b, ct.e) == cudaSuccess) { ct.ms += ms; ++ct.n; }
            ct.pending = false;
            if (ct.n > 0 && ct.n % 300 == 0)
                std::fprintf(stderr, "strata verify: commit graph %.3f ms GPU on average over %lld commits\n", ct.ms / (double) ct.n,
                             (long long) ct.n);
        }
        if (ct.on) cudaEventRecord(ct.b, cs_);
        const cudaError_t le = cudaGraphLaunch(commit_exec_, cs_);
        if (ct.on) { cudaEventRecord(ct.e, cs_); ct.pending = true; }
        if (le != cudaSuccess) { err = std::string("verify: commit launch: ") + cudaGetErrorString(le); return false; }
#if defined(STRATA_Q4_LITE)
        if (!rewind_qsa_prefix(*ss_, *g_, last_pos0_, last_t_, n_keep, cs_, err)) return false;
#endif
        // set_commit_async: no wait here - the next window runs on the same stream after it, and the drafter (its own
        // stream) reads only this window's final rows and its own K/V. h_commit_ is next written after the next window's
        // results are read, i.e. after this graph has run.  Everything else waits on commit_done_ (wait_commit).
        // A layer split's stages too when set_split_commit_async (STRATA_SPLIT_COMMIT_ASYNC=1): a stage's graph writes
        // only its own layers' state (and the PLE history, on the stage with layer 1), never a hand-off or the final
        // rows, on the stage's own stream - which its next window follows, and run() syncs before the next stage
        // starts.  Each stage records its own event; wait_commit walks them all.
        if (!g_commit_async || (next_ != nullptr && !g_split_commit_async)) {
            const cudaError_t se = cudaStreamSynchronize(cs_);
            if (se != cudaSuccess) { err = std::string("verify: commit: ") + cudaGetErrorString(se); return false; }
        } else {
            const cudaError_t re = cudaEventRecord(commit_done_, cs_);
            if (re != cudaSuccess) { err = std::string("verify: commit event: ") + cudaGetErrorString(re); return false; }
            (void) cudaStreamQuery(cs_);
            commit_pending_ = true;
        }
    }
    if (ple_stage())   // stages that share one session must advance it once
        for (int t = 0; t < n_keep; ++t) {
            ss_->ple_prev[0] = ss_->ple_prev[1];
            ss_->ple_prev[1] = last_tokens_[t];
        }
#ifdef STRATA_WITH_LOOP
    if (h_cd_omega_ != nullptr) {
        const auto& la = strata::kernels::loop_adapter();
        loop_cd_in_thinking_ = strata::kernels::loop_think_state_after(
            last_tokens_, n_keep, la.think_start_id, la.think_end_id, loop_cd_in_thinking_);
    }
#endif
    ms_commit += ms_since(t0);
#if defined(STRATA_Q4_LITE) && !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL)
    if (tp2_c1_sub) {
        tp2_worker_->wait();
        tp2_c1_sub = false;
        if (!tp2_c1_ok) { err = "verify TP2 rank 1 commit: " + tp2_c1_err; return false; }
    }
#endif
    return next_ == nullptr || next_->commit(n_keep, err);
}

bool Verifier::commit_deferred() const {
#if defined(STRATA_GPU_METAL)
    return false;   // the Metal window keeps its own bookkeeping: never dropped
#else
    if (last_t_ < 1) return false;
    const bool self = last_batch_
        ? batch_self_commits(last_rows_, last_t_)
        : (last_t_ == 1 && !always_publish_ && one_token_self_commit() && !STRATA_QFUSE_BLOCKS_SELF_COMMIT());   // as commit() above
    return !self && (next_ == nullptr || next_->commit_deferred());
#endif
}

bool Verifier::drop_window(std::string& err) {
#if defined(STRATA_GPU_METAL)
    err = "verify: a Metal window is never dropped";   // commit_deferred() is false there
    return false;
#else
    using namespace strata::kernels;
    const OnDevice on_device(device_);
    SessionState& ss = *ss_;
    const ModelGeometry& g = *g_;
    const QsaShapes s = shapes_of(g);
    const int64_t TS = (s.idx_block - 1) * g.idx_key_dim, HS = (int64_t) NG_HIST * NG_HC_DIM;
    auto tail_back = [&](int64_t qi) { copy_from_mapped(ss.qsa_states[qi].idx_tail, tail_snap_ + (size_t) qi * TS, TS, cs_); };
#ifdef STRATA_WITH_LOOP   // the commit's own plan
    for (const LoopStep& stp : cyclic() && !bypass_loaded_ ? cyc_owner_steps() : build_loop_schedule(g.n_layers, g.qsa_interval, lb_, le_, bypass_loaded_))
        if (is_qsa_layer(g, stp.layer)) tail_back(stp.qsa_slot);
#else
    for (int64_t l = 0, qi = 0; l < le_; ++l) {
        if (!is_qsa_layer(g, l)) continue;
        if (l >= lb_) tail_back(qi);
        ++qi;
    }
#endif
    if (ss.ple.ready() && ple_stage()) copy_from_mapped(ss.ple.hist, hist_snap_ + (size_t) max_t_ * HS, HS, cs_);
#if defined(STRATA_Q4_LITE)
    if (!last_batch_ && !rewind_qsa_prefix(ss, g, last_pos0_, last_t_, 0, cs_, err)) return false;
#endif
    const cudaError_t e = cudaStreamSynchronize(cs_);
    if (e != cudaSuccess) { err = std::string("verify: drop window: ") + cudaGetErrorString(e); return false; }
#if defined(STRATA_Q4_LITE) && !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL)
    if (tp2_rank_ == 0 && tp2_peer_ != nullptr && tp2_worker_ != nullptr) {
        bool ok1 = true;
        std::string err1;
        Verifier* p1 = tp2_peer_;
        tp2_worker_->run([&] { ok1 = p1->drop_window(err1); });
        if (!ok1) { err = "verify TP2 rank 1 drop: " + err1; return false; }
    }
#endif
    return next_ == nullptr || next_->drop_window(err);
#endif
}

bool Verifier::wait_commit(std::string& err) {
#if defined(STRATA_GPU_METAL)
    (void) err;
    return true;
#endif
    if (commit_pending_) {
        const OnDevice on_device(device_);
        commit_pending_ = false;
        const cudaError_t se = cudaEventSynchronize(commit_done_);
        if (se != cudaSuccess) { err = std::string("verify: commit: ") + cudaGetErrorString(se); return false; }
    }
#if defined(STRATA_Q4_LITE) && !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL)
    if (tp2_rank_ == 0 && tp2_peer_ != nullptr && tp2_worker_ != nullptr) {
        bool ok1 = true;
        std::string err1;
        Verifier* p1 = tp2_peer_;
        tp2_worker_->run([&] { ok1 = p1->wait_commit(err1); });
        if (!ok1) { err = "verify TP2 rank 1 wait_commit: " + err1; return false; }
    }
#endif
    return next_ == nullptr || next_->wait_commit(err);
}


// ================================ BATCH WINDOWS (see init_slots) ================================

bool Verifier::init_slots(const std::vector<SessionState*>& slots, std::string& err) {
    const OnDevice on_device(device_);
    if (g_ == nullptr || ss_ == nullptr) { err = "verify: init_slots before init"; return false; }
    if (slots.empty()) {
        err = "verify: init_slots needs at least one session";
        return false;
    }
#ifdef STRATA_WITH_LOOP
    if (cyclic()) {
        err = "verify: batch windows do not run on a cyclic layer split";
        return false;
    }
#endif
    for (SessionState* x : slots) {
        if (x == nullptr || x->layer_lo != ss_->layer_lo || x->layer_hi != ss_->layer_hi ||
            x->max_cells != ss_->max_cells || x->gdn_ord0 != ss_->gdn_ord0 || x->qsa_ord0 != ss_->qsa_ord0) {
            err = "verify: a slot's session is not carved like the stage's own (layer range, context)";
            return false;
        }
    }
#if defined(STRATA_GPU_METAL)
    // the Metal window keeps each slot's running state itself (metal/src/engine/window.cpp): none of the CUDA batch buffers
    slots_ = slots;
    slot_sp_.assign(slots.size(), sampling_);
    slot_bias_dev_.assign(slots.size(), nullptr);
    slot_tail_.assign(slots.size(), {});
    if (metal_ == nullptr || !strata::metal_engine::window_init_slots(metal_, slots, err)) {
        if (err.empty()) err = "verify: the Metal window is not up";
        return false;
    }
    std::fprintf(stderr, "strata verify: batch windows of up to %d sequences, run slot by slot in the Metal window\n", (int) slots.size());
    return true;
#endif
#if !defined(STRATA_USE_HIP)
    if (batch_gdn_deferred_on()) {
        for (size_t i = 0; i < slots.size(); ++i) {
            for (size_t j = 0; j < i; ++j)
                if (slots[i] == slots[j] || (slots[i]->gdn_alloc > 0 && slots[i]->gdn_state == slots[j]->gdn_state)) {
                    err = "verify: deferred GDN requires independent batch slot states"; return false;
                }
        }
        for (SessionState* x : slots) {
            if (x == ss_) { err = "verify: deferred GDN requires separate batch slot sessions"; return false; }
            if (!x->init_gdn_deferred(*g_, device_, err)) return false;
        }
        if (!g_batch_gdn_groups || !g_batch_self_commit)
            std::fprintf(stderr, "strata verify: deferred GDN needs STRATA_BATCH_GDN_GROUPS=1 and "
                                 "STRATA_BATCH_SELF_COMMIT=1 for the one-row fast path\n");
    }
#endif
    const strata::kernels::QsaShapes s = shapes_of(*g_);
    const int64_t S = (int64_t) slots.size(), CB = 2 + max_t_;
    const int64_t TS = (s.idx_block - 1) * g_->idx_key_dim, nQ = g_->n_qsa_layers();
    void* d = nullptr;
    if (!mapped((size_t) (S * CB * 4 + 16), (void**) &h_commitb_, (void**) &m_commitb_)) {
        err = "verify: the batch commit staging failed";
        return false;
    }
    const uint64_t a = ((uint64_t) S * CB * 4 + 255) & ~255ull;
    if (cudaMalloc(&d, a + (uint64_t) S * std::max<int64_t>(nQ, 1) * TS * 4) != cudaSuccess) {
        err = "verify: the batch buffers do not fit";
        return false;
    }
    arena_b_ = d;
    commitb_ = (int32_t*) d;
    tail_snap_b_ = (float*) ((uint8_t*) d + a);
    slots_ = slots;
    slot_sp_.assign(slots.size(), sampling_);   // greedy until set_slot_sampling
    slot_bias_dev_.assign(slots.size(), nullptr);
    slot_tail_.assign(slots.size(), {});
    std::fprintf(stderr, "strata verify: batch windows of up to %lld sequences (layers [%lld, %lld))%s\n", (long long) S,
                 (long long) lb_, (long long) le_, g_batch_self_commit ? ", one-row windows keep their rows" : "");
    if (g_batch_attn_rows || g_batch_gdn_groups) {   // #2234: which are on, and when attention cannot use its own
        bool streamed = false;   // a slot whose KV streams (kv_mode 1) keeps the per-row attention launches
        for (const SessionState* x : slots)
            for (int64_t j = 0; j < x->qsa_alloc && !streamed; ++j)
                streamed = x->qsa_states[x->qsa_ord0 + j].kv_mode == 1;
        std::fprintf(stderr, "strata verify: batch rows in one launch: attention %s (STRATA_BATCH_ATTN_ROWS), "
                     "GDN %s (STRATA_BATCH_GDN_GROUPS)%s\n", g_batch_attn_rows ? "on" : "off",
                     g_batch_gdn_groups ? "on" : "off",
                     g_batch_attn_rows && streamed ? "; the KV streams (--kv-resident), so attention keeps one launch "
                                                     "per row" : "");
    }
    return true;
}

static bool try_graph_exec_update(cudaGraphExec_t exec, cudaGraph_t graph) {
#if defined(STRATA_GPU_METAL) || defined(STRATA_USE_SYCL)
    (void) exec;
    (void) graph;
    return false;
#elif defined(STRATA_USE_HIP) || defined(STRATA_HIP_GFX906)
    hipGraphNode_t err_node = nullptr;
    hipGraphExecUpdateResult res = hipGraphExecUpdateSuccess;
    const cudaError_t ue = hipGraphExecUpdate(exec, graph, &err_node, &res);
    if (ue == cudaSuccess && res == hipGraphExecUpdateSuccess) return true;
    (void) cudaGetLastError();
    return false;
#elif defined(CUDART_VERSION) && CUDART_VERSION >= 12000
    cudaGraphExecUpdateResultInfo info{};
    const cudaError_t ue = cudaGraphExecUpdate(exec, graph, &info);
    if (ue == cudaSuccess && info.result == cudaGraphExecUpdateSuccess) return true;
    (void) cudaGetLastError();
    return false;
#else
    cudaGraphNode_t err_node = nullptr;
    cudaGraphExecUpdateResult res = cudaGraphExecUpdateSuccess;
    const cudaError_t ue = cudaGraphExecUpdate(exec, graph, &err_node, &res);
    if (ue == cudaSuccess && res == cudaGraphExecUpdateSuccess) return true;
    (void) cudaGetLastError();
    return false;
#endif
}

bool Verifier::record_batch_window_graph(const int* rows, int S, int hbase, cudaGraph_t& graph, std::string& err) {
#if defined(STRATA_PAIRED_Q8_BUILD) && STRATA_VERIFY_MAX_T == 32 && !defined(STRATA_USE_HIP) && !defined(STRATA_GPU_METAL)
    // Scope the choice to graph recording. Existing executables keep their
    // baked entry points for the lifetime of the immutable process policy.
    struct PairedScope {
        bool previous;
        explicit PairedScope(bool enabled): previous(kernels::set_paired_capture(enabled)) {}
        ~PairedScope(){ kernels::set_paired_capture(previous); }
    };
    const auto& policy=execution::PolicyBinding::get();
    const bool request=policy.paired_q8 && policy.dense_off && ar_on();
    bool allow=false;
    if(request && S>=17 && S<=32) {
        int dev=-1,count=0;
        cudaDeviceProp prop{};
        if(cudaGetDevice(&dev)==cudaSuccess && cudaGetDeviceCount(&count)==cudaSuccess &&
           cudaGetDeviceProperties(&prop,dev)==cudaSuccess)
            allow=cuda_provider::qualify_paired(request,S,10*prop.major+prop.minor,
                prop.multiProcessorCount,CUDART_VERSION,count,prop.sharedMemPerBlockOptin);
        else (void)cudaGetLastError();
    }
    PairedScope paired(allow);
#endif
    graph = nullptr;
#if defined(STRATA_MOE_PROVIDER) && STRATA_MOE_PROVIDER
    cuda_provider::WindowPlan moe_plan;
    if (!prepare_window(S, true, false, moe_plan, err)) return false;
#endif
#if defined(STRATA_Q4_LITE) && defined(STRATA_Q4_SM120_FILL)
    // as capture(): the loader's lists before the capture, its branch closed at its end, and no loader where a layer's combine does not report
    if (loader_cs_ != nullptr && strata::core::chats::loader() && !l2_loader_off(S, true)) (void) l2_loader_of(*wt_, *g_, true, l2_loader_wide(S));
    const int marks_before = strata::kernels::native_moe_marks();
    bool loader_blind = false;
#endif
    if (cudaStreamBeginCapture(cs_, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
        err = "verify: begin batch capture failed";
        return false;
    }
    batch_rec_ = true;
    row_base_ = hbase;
    for (int t = 0; t < S; ++t) brow_[t] = rows[t];
#if !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL)
    prio_forks_.clear();
    prio_tails_.clear();
#endif
    std::string rerr;
    sel_long_ = 0;   // batch rows: the one-CTA select
#if defined(STRATA_MOE_PROVIDER) && STRATA_MOE_PROVIDER
    const bool ok = record_window(S, cs_, rerr, moe_plan);
#else
    const bool ok = record_window(S, cs_, rerr);
#endif
#if !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL)
    prio_forks_.clear();
    prio_tails_.clear();
#endif
    batch_rec_ = false;
    row_base_ = 0;
#if defined(STRATA_Q4_LITE) && defined(STRATA_Q4_SM120_FILL)
    if (loader_open_) {
        loader_blind = ok && strata::kernels::native_moe_marks() - marks_before != (int) g_->n_layers;
        (void) cudaEventRecord(ev_loader_, loader_cs_);
        (void) cudaStreamWaitEvent(cs_, ev_loader_, 0);
        loader_open_ = false;
    }
#endif
    const cudaError_t ce = cudaStreamEndCapture(cs_, &graph);
    if (!ok || ce != cudaSuccess) {
        if (graph) {
            cudaGraphDestroy(graph);
            graph = nullptr;
        }
        err = !ok ? rerr : std::string("verify: end batch capture: ") + cudaGetErrorString(ce);
        return false;
    }
#if defined(STRATA_Q4_LITE) && defined(STRATA_Q4_SM120_FILL)
    if (loader_blind) {
        cudaGraphDestroy(graph);
        l2_loader_off(S, true) = true;
        std::fprintf(stderr, "strata verify: STRATA_CHATS_LOADER is off for steps of %d rows: their combine kernel does not report the end of a layer's experts\n", S);
        return record_batch_window_graph(rows, S, hbase, graph, err);
    }
#endif
    return true;
}

bool Verifier::capture_batch(const int* rows, int S, int hbase, std::string& err) {
    const auto bk = bkey(rows, S, hbase);
    cudaGraphExec_t& ex = exec_bm_[bk];
    if (ex != nullptr) return true;
    cudaGraph_t graph = nullptr;
    if (!record_batch_window_graph(rows, S, hbase, graph, err)) return false;
    unsigned long long iflags = 0;
#if defined(STRATA_Q4_LITE) && defined(STRATA_Q4_SM120_FILL) && STRATA_CHATS_BUILT
    if (strata::core::chats::priorities() && graph_prio_on()) iflags = cudaGraphInstantiateFlagUseNodePriority;   // each kernel at its stream's priority, as capture() does
#endif
    const bool made = instantiate_evicting(ex, graph, bk, "verify: batch instantiate: ", err, -1, iflags);
    cudaGraphDestroy(graph);
    if (!made) return false;
    if (last_rec_bitplane_ >= 0)
        bp_state_.record_batch(bk, last_rec_bitplane_ != 0);
    if (cudaGraphUpload(ex, cs_) != cudaSuccess || cudaStreamSynchronize(cs_) != cudaSuccess)
        (void) cudaGetLastError();   // only a warm-up: the first launch uploads it (see capture)
    std::string list;
    for (int t = 0; t < S; ++t) list += (t ? "," : "") + std::to_string(rows[t]);
    std::fprintf(stderr, "strata verify: captured the batch window over slots %s\n", list.c_str());
    return true;
}

#if defined(STRATA_Q4_LITE) && defined(STRATA_Q4_SM120_FILL)
bool Verifier::prepare_batch(const int* rows, int S, std::string& err) {
    if (slots_.empty() || S < 1 || S > std::min(max_t_, (int) strata::kernels::kVerifyMaxT)) { err = "verify: no such batch layout"; return false; }
    const OnDevice on_device(device_);
#if STRATA_CHATS_BUILT
    (void) strata::core::take_pending_cuda_error("a batch layout's capture");
    strata::kernels::qwen4_sm120_prewarm();   // as capture(): this can be the first capture of the process
#endif
    refresh_ar();
    bm_used_[bkey(rows, S, 0)] = ++bm_tick_;
    return capture_batch(rows, S, 0, err) && capture_commit_batch(rows, S, 0, err);
}
#endif

bool Verifier::capture_batch_single_slot(const int* rows, int S, int hbase, std::string& err) {
    const auto skey = strata::program::batch_direct_slot::make_single_slot_graph_key(S, hbase, ar_off_);
    SingleSlotGraphEntry& entry = single_slot_bm_[skey];
    if (entry.exec != nullptr &&
        (entry.layer_ar_active != layer_ar_.active ||
         (layer_ar_.active && entry.layer_ar_mask != layer_ar_.mask))) {
        if (cudaStreamSynchronize(cs_) != cudaSuccess) {
            err = "verify: synchronizing before single-slot layer-AR graph refresh failed";
            return false;
        }
        (void) cudaGraphExecDestroy(entry.exec);
        entry.exec = nullptr;
        entry.slot = -1;
        entry.bitplane = -1;
    }
    const int slot = rows[0];
    const std::vector<int> empty_keep;
    const auto res = strata::program::batch_direct_slot::execute_single_slot_graph_transition<cudaGraphExec_t, cudaGraph_t>(
        entry.exec, entry.slot, slot,
        [&]() -> bool {
            if (cudaStreamSynchronize(cs_) != cudaSuccess) {
                err = "verify: synchronizing before single-slot graph update failed";
                return false;
            }
            return true;
        },
        [&](cudaGraph_t& graph) -> bool { return record_batch_window_graph(rows, S, hbase, graph, err); },
        [&](cudaGraph_t graph) { (void) cudaGraphDestroy(graph); },
        [&](cudaGraphExec_t exec, cudaGraph_t graph) -> bool { return try_graph_exec_update(exec, graph); },
        [&](cudaGraphExec_t exec) { (void) cudaGraphExecDestroy(exec); },
        [&](cudaGraphExec_t& exec, cudaGraph_t graph) -> bool {
            return instantiate_evicting(exec, graph, empty_keep, "verify: single-slot batch instantiate: ",
                                        err, -1, 0, &skey);
        },
        [&]() { graphs_made_counter().fetch_add(1, std::memory_order_relaxed); },
        [&](cudaGraphExec_t exec) {
            if (cudaGraphUpload(exec, cs_) != cudaSuccess || cudaStreamSynchronize(cs_) != cudaSuccess)
                (void) cudaGetLastError();
        });
    if (!res.ok) return false;
    if (!res.cache_hit) {
        entry.bitplane = (int8_t) last_rec_bitplane_;
        entry.layer_ar_active = layer_ar_.active;
        entry.layer_ar_mask = layer_ar_.mask;
    }
    if (res.instantiated_new) {
        std::fprintf(stderr, "strata verify: captured reusable single-slot batch window (S=%d, slot %d%s)\n",
                     S, slot, res.destroyed_prior ? ", replaced after update mismatch" : "");
    }
    return true;
}

bool Verifier::record_commit_batch_graph(const int* rows, int S, int hbase, cudaGraph_t& graph, std::string& err) {
    (void) hbase;
    graph = nullptr;
    using namespace strata::kernels;
    const ModelGeometry& g = *g_;
    const QsaShapes s = shapes_of(g);
    const int64_t C = g.ssm_conv_channels, HV = g.ssm_v_heads, ZV = g.ssm_value_dim, ID = g.idx_key_dim, MT = max_t_;
    const int64_t CB = 2 + MT, nQ = g.n_qsa_layers();
    const uint64_t gdn_floats = (uint64_t) g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size +
                                (uint64_t) g.ssm_conv_channels * (g.ssm_d_conv - 1);
    const int64_t TS = (s.idx_block - 1) * ID;
    const int64_t HS = (int64_t) NG_HIST * NG_HC_DIM;
    if (cudaStreamBeginCapture(cs_, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
        err = "verify: begin batch commit capture failed";
        return false;
    }
    bool ok = true;
    try {
        bool commit_slots_unique = true;
        for (int t = 0; t < S && commit_slots_unique;) {
            const int first = t;
            while (t < S && rows[t] == rows[first]) ++t;
            for (int u = 0; u < first; ++u)
                if (rows[u] == rows[first]) { commit_slots_unique = false; break; }
        }
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_USE_SYCL)
        const bool wide_commit_grp = batch_wide_commit_groups_enabled() && commit_slots_unique;
        if (wide_commit_grp) {
            MappedCopy mc[8];
            int nmc = 0;
            for (int t = 0; t < S; ++t) {
                if (t == 0 || rows[t] != rows[t - 1]) {
                    mc[nmc++] = {commitb_ + (size_t) rows[t] * CB, m_commitb_ + (size_t) rows[t] * CB, CB};
                    if (nmc == 8) { copy_from_mapped_multi(mc, nmc, cs_); nmc = 0; }
                }
            }
            if (nmc > 0) copy_from_mapped_multi(mc, nmc, cs_);
        } else
#endif
        for (int t = 0; t < S; ++t)
            if (t == 0 || rows[t] != rows[t - 1])
                copy_i32_from_mapped(commitb_ + (size_t) rows[t] * CB, m_commitb_ + (size_t) rows[t] * CB, CB, cs_);
        int64_t qsa_index = 0, gdn_index = 0;
        for (int64_t l = 0; l < lb_; ++l) (is_qsa_layer(g, l) ? qsa_index : gdn_index) += 1;
        const uint64_t gdn_conv_off = (uint64_t) g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size;
        bool fused = false;
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906)
        static const bool fast_commit = env_on("STRATA_AD102_GDN_COMMIT");
        fused = fast_commit && g_batch_gdn_groups && !batch_gdn_deferred_on() && S <= 8 && lb_ == 0 &&
                le_ == 40 && g.n_gdn_layers() == 30 && g.ssm_d_conv == 4 && g.ssm_state_size == 128;
        GdnGroups runs;
        for (int row = 0; fused && row < S;) {
            const int first = row;
            while (row < S && rows[row] == rows[first]) ++row;
            auto& session = *slots_[(size_t)rows[first]];
            if (session.gdn_ord0 != 0) fused = false;
            for (int prev = 0; prev < runs.n; ++prev)
                if (runs.state[prev] == session.gdn_state) fused = false;
            runs.state[runs.n] = session.gdn_state;
            runs.first[runs.n] = first;
            runs.keep[runs.n] = commitb_ + (size_t)rows[first] * CB;
            runs.ntok[runs.n++] = row - first;
        }
        fused = fused && runs.n >= 2;
        if (fused) gdn_commit_slots(runs, gdn_floats, g.ssm_state_size * HV * g.ssm_state_size,
                                   qkv_L_, h_L_, gate_L_, beta_L_, C, g.ssm_k_heads, HV, MT, 30, cs_);
#endif
        for (int64_t l = lb_; l < le_ && ok; ++l) {
            const LayerView v(*wt_, l);
            if (!is_qsa_layer(g, l)) {
                if (fused) continue;
                const WeightRef* wnm = need(v, "ssm_norm.weight", err);
                if (!wnm) { ok = false; break; }
                // STRATA_BATCH_GDN_GROUPS=1: commit all slot runs (up to kVerifyMaxT groups, any multi-token width!) in ONE launch!
                int n_gdn_grp = 0;
                for (int t = 0; t < S;) {
                    const int first = t;
                    while (t < S && rows[t] == rows[first]) ++t;
                    ++n_gdn_grp;
                }
                bool grp_commit = g_batch_gdn_groups && commit_slots_unique && n_gdn_grp > 0 &&
                                  n_gdn_grp <= strata::kernels::kGdnGroupsMax;
                if (grp_commit && !nv8211_batch_wide()) {   // REVIEW-NV M3: 0.1.75.1 grouped only one-row runs, at most 8
                    grp_commit = S <= 8;
                    for (int t = 1; grp_commit && t < S; ++t) grp_commit = rows[t] != rows[t - 1];
                }
                // the one-launch conv commit (gdn_conv_commit_groups) is the KQP parallel / AMD batch switches'; off: STRATA_BATCH_WIDE_GROUPS=1 or one gdn_conv_commit per slot
                const bool kqp_conv_grp = grp_commit && strata::core::kqp_parallel_or_amd_batch();
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_USE_SYCL)
                const bool grp_conv_commit = wide_commit_grp && grp_commit && !kqp_conv_grp;
#else
                constexpr bool grp_conv_commit = false;
#endif
                strata::kernels::GdnGroups gg;
                strata::kernels::GdnConvCommitGroups ccg;
                for (int t = 0; t < S;) {
                    const int first = t;
                    while (t < S && rows[t] == rows[first]) ++t;
                    SessionState& sx = *slots_[(size_t) rows[first]];
                    const int32_t* keep = commitb_ + (size_t) rows[first] * CB;
                    sx.flush_gdn_deferred_layer(gdn_index, cs_);
                    float* state = sx.gdn_state + (size_t) (gdn_index - sx.gdn_ord0) * gdn_floats;
                    float* conv = state + gdn_conv_off;
                    if (kqp_conv_grp) {
                        ccg.conv[ccg.n] = conv;
                        ccg.keep[ccg.n] = keep;
                        ccg.first[ccg.n] = first;
                        ++ccg.n;
                    } else if (!grp_conv_commit) {
                        gdn_conv_commit(conv, qkv_L_ + (size_t) gdn_index * MT * C + (size_t) first * C,
                                        (int) C, keep, cs_);
                    }
                    if (grp_commit) {
                        gg.state[gg.n] = state;
                        gg.keep[gg.n] = keep;
                        gg.first[gg.n] = first;
                        gg.ntok[gg.n] = t - first;
                        ++gg.n;
                        continue;
                    }
                    gdn_step_norm_multi(state, h_L_ + (size_t) gdn_index * MT * C + (size_t) first * C, (int) C,
                                        gate_L_ + (size_t) gdn_index * MT * HV + (size_t) first * HV,
                                        beta_L_ + (size_t) gdn_index * MT * HV + (size_t) first * HV,
                                        z_ + (size_t) first * ZV, (const float*) wnm->data, EPS,
                                        y_dummy_ + (size_t) first * ZV, (int) g.ssm_k_heads,
                                        (int) HV, t - first, keep, cs_,
                                        t - first > 1 ? t - first : 0);   // a 1-row group keeps the 0.1.39 kernel
                }
                if (ccg.n > 0)
                    gdn_conv_commit_groups(ccg, qkv_L_ + (size_t) gdn_index * MT * C, (int) C, cs_);
                if (gg.n > 0) {
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_USE_SYCL)
                    if (grp_conv_commit)
                        gdn_conv_commit_groups(gg, (int64_t) gdn_conv_off, qkv_L_ + (size_t) gdn_index * MT * C, (int) C, cs_);
#endif
                    gdn_step_norm_groups(gg, h_L_ + (size_t) gdn_index * MT * C, (int) C,
                                         gate_L_ + (size_t) gdn_index * MT * HV, beta_L_ + (size_t) gdn_index * MT * HV,
                                         z_, (const float*) wnm->data, EPS, y_dummy_, (int) g.ssm_k_heads, (int) HV, true,
                                         cs_, true);
                }
                ++gdn_index;
            } else {
                const WeightRef* wikn = need(v, "indexer.k_norm.weight", err);
                if (!wikn) { ok = false; break; }
                bool qsa_commit_grouped = false;
                if (g_batch_gdn_groups && nv8211_batch_wide() && strata::core::kqp_parallel_or_amd_batch() &&
                    !strata::kernels::e12_decode::e12_decode_enabled()) {   // the grouped indexer commit is the KQP switches' (disabled under E12 so shadows stay in sync); off: the per-slot appends of 0.2.33
                    bool any_paged = false;
                    for (int t = 0; t < S && !any_paged;) {
                        const int first = t;
                        while (t < S && rows[t] == rows[first]) ++t;
                        any_paged = slots_[(size_t) rows[first]]->qsa_states[qsa_index].idx_pooled_shared;
                    }
                    if (!any_paged) {
                        strata::kernels::QsaIndexerCommitGroups cg{};
                        for (int t = 0; t < S;) {
                            const int first = t;
                            while (t < S && rows[t] == rows[first]) ++t;
                            const QsaState& st = slots_[(size_t) rows[first]]->qsa_states[qsa_index];
                            auto& gr = cg.group[cg.ng++];
                            gr.buffers = QsaIndexerBuffers{st.idx_tail, st.idx_dead, st.idx_pooled, st.idx_block_pos};
                            gr.tail_src = tail_snap_b_ + ((size_t) rows[first] * nQ + qsa_index) * TS;
                            gr.pos = commitb_ + (size_t) rows[first] * CB + 2;
                            gr.first = first;
                            gr.ntok = t - first;
                            gr.max_cells = (int) st.max_cells;
                            if (cg.ng == strata::kernels::QsaIndexerCommitGroups::kMax) {
                                native_qsa_indexer_commit_groups(idx_raw_L_ + (size_t) qsa_index * MT * ID,
                                                                 (const float*) wikn->data, EPS, cg, s, rope_scaling(), cs_);
                                cg = strata::kernels::QsaIndexerCommitGroups{};
                            }
                        }
                        if (cg.ng > 0)
                            native_qsa_indexer_commit_groups(idx_raw_L_ + (size_t) qsa_index * MT * ID,
                                                             (const float*) wikn->data, EPS, cg, s, rope_scaling(), cs_);
                        qsa_commit_grouped = true;
                    }
                }
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_USE_SYCL)
                if (!qsa_commit_grouped && wide_commit_grp) {
                    QsaIndexerAppendGroups ig{};
                    bool ig_ok = true;
                    for (int t = 0; t < S && ig_ok;) {
                        const int first = t;
                        while (t < S && rows[t] == rows[first]) ++t;
                        if (ig.ng >= QsaIndexerAppendGroups::kMax) { ig_ok = false; break; }
                        const QsaState& st = slots_[(size_t) rows[first]]->qsa_states[qsa_index];
                        const int32_t* pt = st.idx_pooled_shared ? st.page_table : nullptr;
                        const int64_t pp = (st.idx_pooled_shared && st.shared_kv && st.shared_kv->arena)
                                               ? st.shared_kv->arena->total_pages : 0;
                        for (int j = 0; j < ig.ng; ++j) {
                            const auto& prev = ig.group[j].buffers;
                            if (prev.tail == st.idx_tail || prev.dead == st.idx_dead ||
                                (!st.idx_pooled_shared && prev.pooled == st.idx_pooled) ||
                                (st.idx_pooled_shared && prev.page_table == pt) ||
                                prev.block_pos == st.idx_block_pos) {
                                ig_ok = false;
                                break;
                            }
                        }
                        if (!ig_ok) break;
                        auto& gr = ig.group[ig.ng++];
                        gr.buffers = QsaIndexerBuffers{st.idx_tail, st.idx_dead, st.idx_pooled, st.idx_block_pos, pt, pp};
                        gr.max_cells = st.max_cells;
                        gr.first = first;
                        gr.ntok = t - first;
                        gr.pos_ptr = commitb_ + (size_t) rows[first] * CB + 2;
                        gr.tail_src = tail_snap_b_ + ((size_t) rows[first] * nQ + qsa_index) * TS;
                    }
                    if (ig_ok && ig.ng > 0) {
                        native_qsa_indexer_append_groups(idx_raw_L_ + (size_t) (qsa_index * MT) * ID,
                                                         nullptr, 1, (const float*) wikn->data, EPS, ig, s,
                                                         rope_scaling(), cs_);
                        qsa_commit_grouped = true;
                    }
                }
#endif
                if (!qsa_commit_grouped)
                for (int t = 0; t < S;) {
                    const int first = t;
                    while (t < S && rows[t] == rows[first]) ++t;
                    const QsaState& st = slots_[(size_t) rows[first]]->qsa_states[qsa_index];
                    copy_from_mapped(st.idx_tail, tail_snap_b_ + ((size_t) rows[first] * nQ + qsa_index) * TS,
                                     TS, cs_);
                    const QsaIndexerBuffers ib{st.idx_tail, st.idx_dead, st.idx_pooled, st.idx_block_pos,
                                               st.idx_pooled_shared ? st.page_table : nullptr,
                                               (st.idx_pooled_shared && st.shared_kv && st.shared_kv->arena)
                                                   ? st.shared_kv->arena->total_pages : 0};
                    for (int u = first; u < t; ++u)
                        native_qsa_indexer_append(idx_raw_L_ + (size_t) (qsa_index * MT + u) * ID,
                                                  commitb_ + (size_t) rows[first] * CB + 2 + (u - first),
                                                  0, (const float*) wikn->data, EPS, ib, s, st.max_cells,
                                                  rope_scaling(), cs_);
                }
                ++qsa_index;
            }
        }
        if (ok && ss_->ple.ready() && ple_stage())
            for (int t = 0; t < S;) {
                const int first = t;
                while (t < S && rows[t] == rows[first]) ++t;
                copy_indexed(slots_[(size_t) rows[first]]->ple_hist, hist_snap_ + (size_t) first * HS,
                             HS, commitb_ + (size_t) rows[first] * CB + 1, HS, cs_);
            }
    } catch (const std::exception& e) {
        err = std::string("verify batch commit: ") + e.what();
        ok = false;
    }
    const cudaError_t ce = cudaStreamEndCapture(cs_, &graph);
    if (!ok) {
        if (graph) {
            cudaGraphDestroy(graph);
            graph = nullptr;
        }
        return false;
    }
    if (ce != cudaSuccess) {
        if (graph) {
            cudaGraphDestroy(graph);
            graph = nullptr;
        }
        err = std::string("verify: batch commit capture: ") + cudaGetErrorString(ce);
        return false;
    }
    return true;
}

bool Verifier::capture_commit_batch(const int* rows, int S, int hbase, std::string& err) {
    if (batch_self_commits(rows, S)) return true;   // the window keeps its rows: no commit graph
    cudaGraphExec_t& cex = commit_bm_[bkey(rows, S, hbase)];
    if (cex != nullptr) return true;
    cudaGraph_t graph = nullptr;
    if (!record_commit_batch_graph(rows, S, hbase, graph, err)) return false;
    const bool made = instantiate_evicting(cex, graph, bkey(rows, S, hbase), "verify: batch commit instantiate: ", err);
    cudaGraphDestroy(graph);
    return made;
}

bool Verifier::capture_commit_batch_single_slot(const int* rows, int S, int hbase, std::string& err) {
    if (batch_self_commits(rows, S)) return true;   // the window keeps its rows: no commit graph
    const auto skey = strata::program::batch_direct_slot::make_single_slot_graph_key(S, hbase, ar_off_);
    SingleSlotGraphEntry& entry = single_slot_commit_bm_[skey];
    const int slot = rows[0];
    const std::vector<int> empty_keep;
    const auto res = strata::program::batch_direct_slot::execute_single_slot_graph_transition<cudaGraphExec_t, cudaGraph_t>(
        entry.exec, entry.slot, slot,
        [&]() -> bool {
            if (cudaStreamSynchronize(cs_) != cudaSuccess) {
                err = "verify: synchronizing before single-slot commit graph update failed";
                return false;
            }
            return true;
        },
        [&](cudaGraph_t& graph) -> bool { return record_commit_batch_graph(rows, S, hbase, graph, err); },
        [&](cudaGraph_t graph) { (void) cudaGraphDestroy(graph); },
        [&](cudaGraphExec_t exec, cudaGraph_t graph) -> bool { return try_graph_exec_update(exec, graph); },
        [&](cudaGraphExec_t exec) { (void) cudaGraphExecDestroy(exec); },
        [&](cudaGraphExec_t& exec, cudaGraph_t graph) -> bool {
            return instantiate_evicting(exec, graph, empty_keep, "verify: single-slot batch commit instantiate: ",
                                        err, -1, 0, &skey);
        },
        [&]() { graphs_made_counter().fetch_add(1, std::memory_order_relaxed); },
        [&](cudaGraphExec_t) {});
    return res.ok;
}

// ---- STRATA_PIPED_MTP: commits after the verdict (see the header)

bool Verifier::init_deferred_commit(int rows, std::string& err) {
    const OnDevice on_device(device_);
    if (slots_.empty()) { err = "verify: init_deferred_commit before init_slots"; return false; }
    if (rows < 1) { err = "verify: init_deferred_commit needs at least one row"; return false; }
    const ModelGeometry& g = *g_;
    const uint64_t R = (uint64_t) rows, C = (uint64_t) g.ssm_conv_channels, HV = (uint64_t) g.ssm_v_heads;
    const uint64_t ID = (uint64_t) g.idx_key_dim;
    const uint64_t nG = (uint64_t) std::max<int64_t>(g.n_gdn_layers(), 1), nQ = (uint64_t) std::max<int64_t>(g.n_qsa_layers(), 1);
    const uint64_t HS = (uint64_t) strata::kernels::NG_HIST * strata::kernels::NG_HC_DIM;
    const uint64_t CB = 2 + (uint64_t) max_t_, nS = (uint64_t) slots_.size();
    const uint64_t floats[6] = {nG * R * C, nG * R * C, nG * R * HV, nG * R * HV, nQ * R * ID, R * HS};
    uint64_t bytes = (nS * CB * 4 + 255) & ~255ull;
    for (uint64_t f : floats) bytes += (f * 4 + 255) & ~255ull;
    if (cudaMalloc(&dc_arena_, bytes) != cudaSuccess) {
        err = "verify: the saved commit rows (" + std::to_string(bytes >> 20) + " MiB) do not fit";
        return false;
    }
    uint8_t* p = (uint8_t*) dc_arena_;
    commitd_ = (int32_t*) p;
    p += (nS * CB * 4 + 255) & ~255ull;
    float** dst[6] = {&dc_qkv_, &dc_h_, &dc_gate_, &dc_beta_, &dc_idx_, &dc_hist_};
    for (int i = 0; i < 6; ++i) {
        *dst[i] = (float*) p;
        p += (floats[i] * 4 + 255) & ~255ull;
    }
    if (!mapped((size_t) (nS * CB * 4 + 16), (void**) &h_commitd_, (void**) &m_commitd_)) {
        err = "verify: the deferred commit staging failed";
        return false;
    }
    dc_rows_ = rows;
    std::fprintf(stderr, "strata verify: pipelined batch windows commit after the verdict (layers [%lld, %lld), %d rows, "
                         "%.1f MiB saved rows)\n", (long long) lb_, (long long) le_, rows, (double) bytes / 1048576.0);
    return true;
}

bool Verifier::capture_deferred(const int* rows, int S, int hbase, std::string& err) {
    using namespace strata::kernels;
    const auto key = bkey(rows, S, hbase);
    const auto dkey = bkey_deferred(rows, S, hbase);
    cudaGraphExec_t& sex = save_bm_[dkey];
    cudaGraphExec_t& cex = dcommit_bm_[dkey];
    if (sex != nullptr && cex != nullptr) return true;
    const ModelGeometry& g = *g_;
    const QsaShapes s = shapes_of(g);
    const int64_t C = g.ssm_conv_channels, HV = g.ssm_v_heads, ZV = g.ssm_value_dim, ID = g.idx_key_dim, MT = max_t_;
    const int64_t R = dc_rows_, CB = 2 + MT, nQ = g.n_qsa_layers();
    const uint64_t gdn_floats = (uint64_t) g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size +
                                (uint64_t) g.ssm_conv_channels * (g.ssm_d_conv - 1);
    const int64_t TS = (s.idx_block - 1) * ID;
    const int64_t HS = (int64_t) NG_HIST * NG_HC_DIM;
    const bool ple = ss_->ple.ready() && ple_stage();
    auto layer_index = [&](int64_t& qsa_index, int64_t& gdn_index) {
        qsa_index = gdn_index = 0;
        for (int64_t l = 0; l < lb_; ++l) (is_qsa_layer(g, l) ? qsa_index : gdn_index) += 1;
    };
    auto finish = [&](cudaGraphExec_t& ex, bool ok, const char* what) {
        cudaGraph_t graph = nullptr;
        const cudaError_t ce = cudaStreamEndCapture(cs_, &graph);
        if (!ok || ce != cudaSuccess) {
            if (graph) cudaGraphDestroy(graph);
            if (ok) err = std::string(what) + cudaGetErrorString(ce);
            return false;
        }
        const bool made = instantiate_evicting(ex, graph, key, what, err);
        cudaGraphDestroy(graph);
        return made;
    };
    // the save: the window's rows [0, S) of the scratch the commit replays -> the group's saved rows [hbase, +S)
    if (sex == nullptr) {
        if (cudaStreamBeginCapture(cs_, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
            err = "verify: begin save capture failed";
            return false;
        }
        bool ok = true;
        int64_t qsa_index = 0, gdn_index = 0;
        layer_index(qsa_index, gdn_index);
        auto copy = [&](float* dst, const float* src, int64_t n) {
            ok = ok && cudaMemcpyAsync(dst, src, (size_t) n * sizeof(float), cudaMemcpyDeviceToDevice, cs_) == cudaSuccess;
        };
        for (int64_t l = lb_; l < le_; ++l) {
            if (!is_qsa_layer(g, l)) {
                copy(dc_qkv_ + (size_t) (gdn_index * R + hbase) * C, qkv_L_ + (size_t) gdn_index * MT * C, S * C);
                copy(dc_h_ + (size_t) (gdn_index * R + hbase) * C, h_L_ + (size_t) gdn_index * MT * C, S * C);
                copy(dc_gate_ + (size_t) (gdn_index * R + hbase) * HV, gate_L_ + (size_t) gdn_index * MT * HV, S * HV);
                copy(dc_beta_ + (size_t) (gdn_index * R + hbase) * HV, beta_L_ + (size_t) gdn_index * MT * HV, S * HV);
                ++gdn_index;
            } else {
                copy(dc_idx_ + (size_t) (qsa_index * R + hbase) * ID, idx_raw_L_ + (size_t) qsa_index * MT * ID, S * ID);
                ++qsa_index;
            }
        }
        if (ple) copy(dc_hist_ + (size_t) hbase * HS, hist_snap_, S * HS);
        if (!finish(sex, ok, "verify: save capture: ")) {
            if (ok && err.empty()) err = "verify: save capture failed";
            return false;
        }
    }
    // the commit: as capture_commit_batch, replaying the saved rows; the accepted prefixes come from commitd_
    if (cex == nullptr) {
        if (cudaStreamBeginCapture(cs_, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
            err = "verify: begin deferred commit capture failed";
            return false;
        }
        bool ok = true;
        try {
            for (int t = 0; t < S; ++t)
                if (t == 0 || rows[t] != rows[t - 1])
                    copy_i32_from_mapped(commitd_ + (size_t) rows[t] * CB, m_commitd_ + (size_t) rows[t] * CB, CB, cs_);
            int64_t qsa_index = 0, gdn_index = 0;
            layer_index(qsa_index, gdn_index);
            for (int64_t l = lb_; l < le_ && ok; ++l) {
                const LayerView v(*wt_, l);
                if (!is_qsa_layer(g, l)) {
                    const WeightRef* wnm = need(v, "ssm_norm.weight", err);
                    if (!wnm) { ok = false; break; }
                    for (int t = 0; t < S;) {
                        const int first = t;
                        while (t < S && rows[t] == rows[first]) ++t;
                        SessionState& sx = *slots_[(size_t) rows[first]];
                        const int32_t* keep = commitd_ + (size_t) rows[first] * CB;
                        sx.flush_gdn_deferred_layer(gdn_index, cs_);
                        float* state = sx.gdn_state + (size_t) (gdn_index - sx.gdn_ord0) * gdn_floats;
                        float* conv = state + (uint64_t) g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size;
                        const int64_t row = gdn_index * R + hbase + first;
                        gdn_conv_commit(conv, dc_qkv_ + (size_t) row * C, (int) C, keep, cs_);
                        // z only feeds the norm's output, which the commit discards (y_dummy_): the window scratch will do
                        gdn_step_norm_multi(state, dc_h_ + (size_t) row * C, (int) C, dc_gate_ + (size_t) row * HV,
                                            dc_beta_ + (size_t) row * HV, z_ + (size_t) first * ZV,
                                            (const float*) wnm->data, EPS, y_dummy_ + (size_t) first * ZV,
                                            (int) g.ssm_k_heads, (int) HV, t - first, keep, cs_,
                                            t - first > 1 ? t - first : 0);
                    }
                    ++gdn_index;
                } else {
                    const WeightRef* wikn = need(v, "indexer.k_norm.weight", err);
                    if (!wikn) { ok = false; break; }
                    for (int t = 0; t < S;) {
                        const int first = t;
                        while (t < S && rows[t] == rows[first]) ++t;
                        const QsaState& st = slots_[(size_t) rows[first]]->qsa_states[qsa_index];
                        copy_from_mapped(st.idx_tail, tail_snap_b_ + ((size_t) rows[first] * nQ + qsa_index) * TS, TS, cs_);
                        const QsaIndexerBuffers ib{st.idx_tail, st.idx_dead, st.idx_pooled, st.idx_block_pos,
                                                   st.idx_pooled_shared ? st.page_table : nullptr,
                                                   (st.idx_pooled_shared && st.shared_kv && st.shared_kv->arena)
                                                       ? st.shared_kv->arena->total_pages : 0};
                        for (int u = first; u < t; ++u)
                            native_qsa_indexer_append(dc_idx_ + (size_t) (qsa_index * R + hbase + u) * ID,
                                                      commitd_ + (size_t) rows[first] * CB + 2 + (u - first), 0,
                                                      (const float*) wikn->data, EPS, ib, s, st.max_cells,
                                                      rope_scaling(), cs_);
                    }
                    ++qsa_index;
                }
            }
            if (ok && ple)
                for (int t = 0; t < S;) {
                    const int first = t;
                    while (t < S && rows[t] == rows[first]) ++t;
                    copy_indexed(slots_[(size_t) rows[first]]->ple_hist, dc_hist_ + (size_t) (hbase + first) * HS, HS,
                                 commitd_ + (size_t) rows[first] * CB + 1, HS, cs_);
                }
        } catch (const std::exception& e) {
            err = std::string("verify deferred commit: ") + e.what();
            ok = false;
        }
        if (!finish(cex, ok, "verify: deferred commit capture: ")) {
            if (ok && err.empty()) err = "verify: deferred commit capture failed";
            return false;
        }
    }
    return true;
}

bool Verifier::batch_launch_rows(const int* rows, int S, int hbase, const int32_t* tokens, const int64_t* pos,
                                 std::string& err) {
    const OnDevice on_device(device_);
    split_logits_materialized_ = false;
    bp_state_.reset_materialized();
    if (dc_rows_ < 1) { err = "verify: batch_launch_rows without init_deferred_commit"; return false; }
    if (b_running_) { err = "verify: batch_launch_rows while this stage is busy"; return false; }
    if (S < 1 || hbase < 0 || hbase + S > dc_rows_) { err = "verify: a pipelined window outside the saved rows"; return false; }
    if (pre_launch_ && !pre_launch_(cs_, err)) return false;
    staging_deferred_ = true;
    const bool staged = stage_batch(rows, S, hbase, tokens, pos, err);
    staging_deferred_ = false;
    if (!staged || !capture_deferred(rows, S, hbase, err)) return false;
    const auto key = bkey(rows, S, hbase);
    const auto dkey = bkey_deferred(rows, S, hbase);
    bp_state_.select_batch(key);
    cudaError_t le = cudaGraphLaunch(exec_bm_[key], cs_);
    if (le == cudaSuccess) le = cudaGraphLaunch(save_bm_[dkey], cs_);   // the rows the commit replays, kept for it
    if (le != cudaSuccess) { err = std::string("verify: batch launch: ") + cudaGetErrorString(le); return false; }
    (void) cudaStreamQuery(cs_);
    const int64_t steps = ar_on() ? 0 : (layer_ar_.active ? layer_ar_.step_count(1) : (le_ - lb_));
    ring_now();
    b_state_.store(strata::core::batch_state_pack(steps, 0), std::memory_order_release);
    b_running_.store(true, std::memory_order_release);   // last: an external server reads the rest after it
    return true;
}

bool Verifier::batch_commit_rows(const int* rows, int S, int hbase, const int* keep, const int32_t* tokens,
                                 const int64_t* pos, std::string& err) {
    const OnDevice on_device(device_);
    const auto it = dcommit_bm_.find(bkey_deferred(rows, S, hbase));
    if (it == dcommit_bm_.end() || it->second == nullptr) { err = "verify: a deferred commit without its window"; return false; }
    const int64_t CB = 2 + max_t_;
    // Each slot's accepted prefix.  The graph reads it from mapped memory when it runs; this slot's entry is written
    // again only at its next verdict, which comes after its next window has passed this stage - behind this commit.
    for (int t = 0; t < S;) {
        const int first = t;
        while (t < S && rows[t] == rows[first]) ++t;
        const int n = keep[rows[first]];
        if (n < 1 || n > t - first) { err = "verify: accepted prefix is outside its slot group"; return false; }
        int32_t* c = h_commitd_ + (size_t) rows[first] * CB;
        c[0] = n;
        c[1] = n - 1;
        for (int64_t j = 0; j < max_t_; ++j) c[2 + j] = j < n ? (int32_t) pos[first + j] : -1;
    }
    std::atomic_thread_fence(std::memory_order_seq_cst);
    const cudaError_t le = cudaGraphLaunch(it->second, cs_);
    if (le != cudaSuccess) { err = std::string("verify: deferred commit launch: ") + cudaGetErrorString(le); return false; }
#if defined(STRATA_Q4_LITE)
    for (int t = 0; t < S;) {
        const int first = t, slot = rows[first];
        while (t < S && rows[t] == slot) ++t;
        if (!rewind_qsa_prefix(*slots_[(size_t) slot], *g_, pos[first], t - first,
                               keep[slot], cs_, err)) return false;
    }
#endif
    (void) cudaStreamQuery(cs_);
    if (ple_stage())   // the host's side of the commit (the hash's last two tokens), the accepted rows only
        for (int t = 0; t < S;) {
            const int first = t;
            while (t < S && rows[t] == rows[first]) ++t;
            SessionState& sx = *slots_[(size_t) rows[first]];
            for (int u = first; u < first + keep[rows[first]]; ++u) {
                sx.ple_prev[0] = sx.ple_prev[1];
                sx.ple_prev[1] = tokens[u];
            }
        }
    return true;
}

bool Verifier::evict_batch_graph(const std::vector<int>& keep, bool& evicted, std::string& err,
                                 const strata::program::batch_direct_slot::SingleSlotGraphKey* keep_single) {
    evicted = false;
    auto old = exec_bm_.end();
    uint64_t oldest = UINT64_MAX;
    for (auto it = exec_bm_.begin(); it != exec_bm_.end(); ++it) {
        if (it->first == keep) continue;
        const auto u = bm_used_.find(it->first);
        const uint64_t t = u == bm_used_.end() ? 0 : u->second;
        if (t < oldest) { oldest = t; old = it; }
    }
    if (old == exec_bm_.end()) {
        bool have_victim = false;
        strata::program::batch_direct_slot::SingleSlotGraphKey old_skey{};
        uint64_t soldest = UINT64_MAX;
        auto consider = [&](const strata::program::batch_direct_slot::SingleSlotGraphKey& k, cudaGraphExec_t ex) {
            if (ex == nullptr) return;
            if (keep_single != nullptr && k == *keep_single) return;
            const auto u = single_slot_used_.find(k);
            const uint64_t t = u == single_slot_used_.end() ? 0 : u->second;
            if (!have_victim || t < soldest) {
                soldest = t;
                old_skey = k;
                have_victim = true;
            }
        };
        for (const auto& kv : single_slot_bm_) consider(kv.first, kv.second.exec);
        for (const auto& kv : single_slot_commit_bm_) consider(kv.first, kv.second.exec);
        if (!have_victim) return true;
        if (cudaStreamSynchronize(cs_) != cudaSuccess) {
            err = "verify: synchronizing before single-slot graph eviction failed";
            return false;
        }
        auto sb = single_slot_bm_.find(old_skey);
        if (sb != single_slot_bm_.end()) {
            if (sb->second.exec) cudaGraphExecDestroy(sb->second.exec);
            single_slot_bm_.erase(sb);
        }
        auto sc = single_slot_commit_bm_.find(old_skey);
        if (sc != single_slot_commit_bm_.end()) {
            if (sc->second.exec) cudaGraphExecDestroy(sc->second.exec);
            single_slot_commit_bm_.erase(sc);
        }
        single_slot_used_.erase(old_skey);
        evicted = true;
        return true;
    }
    if (cudaStreamSynchronize(cs_) != cudaSuccess) {
        err = "verify: synchronizing before batch graph eviction failed";
        return false;
    }
    const auto old_key = old->first;
    if (old->second) cudaGraphExecDestroy(old->second);
    exec_bm_.erase(old);
    bm_used_.erase(old_key);
    bp_state_.erase_batch(old_key);
    auto commit_old = commit_bm_.find(old_key);
    if (commit_old != commit_bm_.end()) {
        if (commit_old->second) cudaGraphExecDestroy(commit_old->second);
        commit_bm_.erase(commit_old);
    }
    evicted = true;
    return true;
}

bool Verifier::drop_window_graphs(int& dropped, std::string& err) {
    dropped = 0;
    if (prelaunched_ != 0) {
        err = "verify: a prelaunched window is pending; its graph cannot be dropped";
        return false;
    }
    if (cudaStreamSynchronize(cs_) != cudaSuccess) {
        err = "verify: synchronizing before dropping the window graphs failed";
        return false;
    }
#ifdef STRATA_WITH_LOOP
    const bool was_bypass = bypass_loaded_;
    if (was_bypass) select_loop_bypass(false);
    auto drop_bank = [&](CycGraphs& bank, bool destroy) {
        for (int s = 0; s < 2; ++s)
            for (int t = 0; t <= strata::kernels::kVerifyLongT; ++t) {
                if (destroy) {
                    for (cudaGraphExec_t* e : {&bank.exec[s][t], &bank.exec_nr[s][t]})
                        if (*e != nullptr) {
                            (void) cudaGraphExecDestroy(*e);
                            *e = nullptr;
                            ++dropped;
                        }
                } else {
                    bank.exec[s][t] = bank.exec_nr[s][t] = nullptr;
                }
                bank.launched[s][t] = bank.launched_nr[s][t] = false;
            }
        bank.bp_solo.clear_all();
    };
#endif
    for (int s = 0; s < 2; ++s)
        for (int t = 0; t <= strata::kernels::kVerifyLongT; ++t) {
            for (cudaGraphExec_t* e : {&exec_[s][t], &exec_nr_[s][t]})
                if (*e != nullptr) {
                    (void) cudaGraphExecDestroy(*e);
                    *e = nullptr;
                    ++dropped;
                }
            launched_[s][t] = launched_nr_[s][t] = false;   // the next graph of that size is a cold first launch again
        }
    bp_state_.clear_solo_linear();
    {
        bool any_tree = false;
        for (int s = 0; s < 2 && !any_tree; ++s)
            for (int t = 0; t <= strata::spec::TreePlan::kMaxT; ++t)
                if (exec_tree_[s][t] != nullptr || exec_tree_nr_[s][t] != nullptr) { any_tree = true; break; }
        if (!any_tree) {
            solo_layer_ar_captured_ = false;
            solo_layer_ar_active_ = false;
            solo_layer_ar_mask_ = 0;
        }
    }
#ifdef STRATA_WITH_LOOP
    for (size_t v = 0; v < cyc_graphs_.size(); ++v) drop_bank(cyc_graphs_[v], (int) v != cyc_loaded_);
    drop_bank(bypass_graphs_, true);
    if (was_bypass) select_loop_bypass(true);
#endif
    for (auto& kv : single_slot_bm_) {
        if (kv.second.exec != nullptr) {
            (void) cudaGraphExecDestroy(kv.second.exec);
            ++dropped;
        }
    }
    single_slot_bm_.clear();
    for (auto& kv : single_slot_commit_bm_) {
        if (kv.second.exec != nullptr) {
            (void) cudaGraphExecDestroy(kv.second.exec);
            ++dropped;
        }
    }
    single_slot_commit_bm_.clear();
    single_slot_used_.clear();
    return true;
}

bool Verifier::evict_window_graph(int keep_t, bool& evicted, std::string& err) {
    evicted = false;
    if (no_window_eviction_ || keep_t < 1) return true;
#if defined(STRATA_Q4_LITE)
    const int top = std::min<int>(max_t_, strata::kernels::kWindowMaxT);
    auto pick = [&](int bank, int keep) {
        bool have[strata::kernels::kWindowMaxT + 1] = {};
        for (int t = 1; t <= top; ++t) have[t] = (ar_off_ ? exec_nr_[bank][t] : exec_[bank][t]) != nullptr;
        return strata::core::pick_window_victim(have, top, keep, prelaunched_);
    };
    // An ordinary graph takes the VRAM of the optional split graphs (STRATA_TOPK_SPLIT_AT) before another ordinary one's.
    int bank = split_topk_at_ && !sel_long_ ? 1 : sel_long_;
    int victim = pick(bank, bank == sel_long_ ? keep_t : 0);
    if (victim == 0 && bank != sel_long_) victim = pick(bank = sel_long_, keep_t);
    if (victim == 0) return true;
    if (cudaStreamSynchronize(cs_) != cudaSuccess) {
        err = "verify: synchronizing before window graph eviction failed";
        return false;
    }
    cudaGraphExec_t& e = ar_off_ ? exec_nr_[bank][victim] : exec_[bank][victim];
    cudaGraphExecDestroy(e);
    e = nullptr;
    (ar_off_ ? launched_nr_ : launched_)[bank][victim] = false;   // the next graph of that size is a cold first launch again
    bp_state_.clear_solo_entry(ar_off_, bank, victim);
#else
    bool have[strata::kernels::kWindowMaxT + 1] = {};
    const int top = std::min<int>(max_t_, strata::kernels::kWindowMaxT);
    for (int t = 1; t <= top; ++t) have[t] = (ar_off_ ? exec_nr_[sel_long_][t] : exec_[sel_long_][t]) != nullptr;
    const int victim = strata::core::pick_window_victim(have, top, keep_t, prelaunched_);
    if (victim == 0) return true;
    if (cudaStreamSynchronize(cs_) != cudaSuccess) {
        err = "verify: synchronizing before window graph eviction failed";
        return false;
    }
    cudaGraphExec_t& e = ar_off_ ? exec_nr_[sel_long_][victim] : exec_[sel_long_][victim];
    cudaGraphExecDestroy(e);
    e = nullptr;
    (ar_off_ ? launched_nr_ : launched_)[sel_long_][victim] = false;   // the next graph of that size is a cold first launch again
    bp_state_.clear_solo_entry(ar_off_, sel_long_, victim);
#endif
    evicted = true;
    return true;
}

// STRATA_GRAPH_PRIO: the capture-time notes.  A fork note keeps cs's current tail (the node the branch's first kernel
// will depend on); a tail note keeps a priority stream's current tail and the priority its nodes should run at
// (1 = the device's highest, -1 = its lowest).  No-ops with the switch off, outside a capture, and on HIP / Metal.
void Verifier::note_prio_fork(cudaStream_t from) {
#if !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL)
    if (!graph_prio_on()) return;
    cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
    const cudaGraphNode_t* deps = nullptr;
    size_t nd = 0;
    if (prio_capture_deps(from, &st, &deps, &nd) != cudaSuccess || st != cudaStreamCaptureStatusActive) {
        (void) cudaGetLastError();
        return;
    }
    for (size_t i = 0; i < nd; ++i) prio_forks_.push_back(deps[i]);
#else
    (void) from;
#endif
}

void Verifier::note_prio_tail(cudaStream_t on, int prio) {
#if !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL)
    if (!graph_prio_on()) return;
    cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
    const cudaGraphNode_t* deps = nullptr;
    size_t nd = 0;
    if (prio_capture_deps(on, &st, &deps, &nd) != cudaSuccess || st != cudaStreamCaptureStatusActive) {
        (void) cudaGetLastError();
        return;
    }
    for (size_t i = 0; i < nd; ++i) prio_tails_.push_back({deps[i], prio});
#else
    (void) on; (void) prio;
#endif
}

// STRATA_GRAPH_PRIO: what priorities the captured kernel nodes carry (a histogram, logged once per window graph).  If the
// capture copied none from the streams (design 1's R1: some drivers read back 0 everywhere), each priority stream's
// nodes are found by walking its noted tails back to the noted forks and the attribute is set per node.
void Verifier::apply_node_priorities(cudaGraph_t graph, int T) {
#if !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL)
    int lo = 0, hi = 0;
    if (cudaDeviceGetStreamPriorityRange(&lo, &hi) != cudaSuccess) { (void) cudaGetLastError(); return; }
    auto histogram = [&](std::map<int, int>& h) {
        size_t nn = 0;
        cudaGraphGetNodes(graph, nullptr, &nn);
        std::vector<cudaGraphNode_t> nodes(nn);
        cudaGraphGetNodes(graph, nodes.data(), &nn);
        h.clear();
        for (cudaGraphNode_t nd : nodes) {
            cudaGraphNodeType ty;
            if (cudaGraphNodeGetType(nd, &ty) != cudaSuccess || ty != cudaGraphNodeTypeKernel) continue;
            cudaKernelNodeAttrValue v{};
            if (cudaGraphKernelNodeGetAttribute(nd, cudaKernelNodeAttributePriority, &v) == cudaSuccess) ++h[v.priority];
            else { (void) cudaGetLastError(); ++h[999]; }
        }
    };
    std::map<int, int> h;
    histogram(h);
    bool captured = false;
    for (auto& [p, c] : h) captured = captured || (p != 0 && p != 999 && c > 0);
    int repaired = 0, walked_forks = (int) prio_forks_.size(), walked_tails = (int) prio_tails_.size();
    if (!captured && !prio_tails_.empty()) {   // the fallback: per node from the capture-time notes
        std::set<cudaGraphNode_t> stop(prio_forks_.begin(), prio_forks_.end()), seen;
        for (auto& [tail, pr] : prio_tails_) {
            std::vector<cudaGraphNode_t> stack{tail};
            while (!stack.empty()) {
                cudaGraphNode_t nd = stack.back();
                stack.pop_back();
                if (stop.count(nd) || !seen.insert(nd).second) continue;
                cudaGraphNodeType ty;
                if (cudaGraphNodeGetType(nd, &ty) == cudaSuccess && ty == cudaGraphNodeTypeKernel) {
                    cudaKernelNodeAttrValue v{};
                    v.priority = pr > 0 ? hi : lo;
                    if (cudaGraphKernelNodeSetAttribute(nd, cudaKernelNodeAttributePriority, &v) == cudaSuccess) ++repaired;
                    else (void) cudaGetLastError();
                }
                size_t nd_n = 0;
                prio_node_deps(nd, nullptr, &nd_n);
                std::vector<cudaGraphNode_t> deps(nd_n);
                if (nd_n > 0 && prio_node_deps(nd, deps.data(), &nd_n) == cudaSuccess)
                    for (size_t i = 0; i < nd_n; ++i) stack.push_back(deps[i]);
                else (void) cudaGetLastError();
            }
        }
        histogram(h);
    }
    std::string s;
    for (auto& [p, c] : h) s += " " + std::to_string(c) + " x prio " + (p == 999 ? std::string("?") : std::to_string(p)) + ";";
    std::fprintf(stderr, "strata verify: the %d-token window's kernel node priorities (range %d..%d):%s %s (%d forks, %d tails noted%s)\n",
                 T, lo, hi, s.c_str(), captured ? "captured from the streams" : "NOT captured from the streams",
                 walked_forks, walked_tails, repaired > 0 ? (", " + std::to_string(repaired) + " nodes set from the notes").c_str() : "");
#else
    (void) graph; (void) T;
#endif
}

bool Verifier::instantiate_evicting(cudaGraphExec_t& ex, cudaGraph_t graph, const std::vector<int>& key,
                                   const char* what, std::string& err, int keep_t, unsigned long long flags,
                                   const strata::program::batch_direct_slot::SingleSlotGraphKey* keep_single) {
    // #997: every layout of active slots keeps its own graph pair (20-30 MiB each on an L40S), and with an expert cache
    // sized to the reserve the next window graph - a batch layout or a one-request window captured on first use - can
    // find no VRAM left: free the least recently used layouts until it fits (they are captured again when needed)
    // (into a local: what a failed instantiate leaves in the output is not specified, and `ex` is a member that
    // capture() reads as "captured" when it is not null)
    capture_oom_ = false;
    graphs_made_counter().fetch_add(1, std::memory_order_relaxed);
#if defined(STRATA_Q4_LITE) && defined(_WIN32) && !defined(STRATA_USE_HIP) && !defined(STRATA_GPU_METAL)
    // #8817 / #12833: On Windows WDDM CUDA, proactively evict older LRU *batch* graphs when < 192 MiB VRAM remains
    // so batch layouts do not push WDDM into page-out / TDR. Never proactively evict core solo MTP graphs (keep_t <= 4)
    // — on tight-VRAM cards (e.g. 8 GB with --vram-reserve-mib 0), evicting solo graphs on every T change causes
    // continuous graph re-capture thrashing (-20..25% decode, GPU util dropping to 75-85%); only evict wide solo
    // lookup graphs (keep_t > 4) below 96 MiB, and let the OOM-retry loop below handle real cudaErrorMemoryAllocation.
    {
        size_t fb_inst = 0, tb_inst = 0;
        constexpr size_t kWddmGraphFloor = 192ULL << 20;
        constexpr size_t kWddmWideSoloFloor = 96ULL << 20;
        if (cudaMemGetInfo(&fb_inst, &tb_inst) == cudaSuccess && fb_inst < kWddmGraphFloor) {
            bool ev = true;
            while (ev && fb_inst < kWddmGraphFloor) {
                if (!evict_batch_graph(key, ev, err, keep_single)) return false;
                if (!ev && keep_t > 4 && fb_inst < kWddmWideSoloFloor) {
                    if (!evict_window_graph(keep_t, ev, err)) return false;
                }
                if (ev && cudaMemGetInfo(&fb_inst, &tb_inst) != cudaSuccess) {
                    (void) cudaGetLastError();
                    break;
                }
            }
        } else {
            (void) cudaGetLastError();
        }
    }
#endif
    cudaGraphExec_t got = nullptr;
    cudaError_t ie = cudaGraphInstantiate(&got, graph, flags);
    // Never evict a working graph to instantiate the optional split top-k graph.
    if (ie == cudaErrorMemoryAllocation && keep_t > 0 && split_topk_at_ && sel_long_) {
        capture_oom_ = true;
        (void) cudaGetLastError();
        return false;
    }
    int freed = 0;
    for (bool evicted = true; ie == cudaErrorMemoryAllocation && evicted;) {
        (void) cudaGetLastError();
        if (!evict_batch_graph(key, evicted, err, keep_single)) return false;
        if (evicted) {
            ++freed;
            ie = cudaGraphInstantiate(&got, graph, flags);
        }
    }
    if (freed > 0)
        std::fprintf(stderr, "strata verify: no VRAM for a new window graph: freed the graphs of %d older batch slot "
                             "layouts, %zu kept (a larger --vram-reserve-mib keeps more)\n",
                     freed, exec_bm_.size() + single_slot_bm_.size());
    // #3702: a single-request window with nothing of a batch left to free: free the graphs of other window sizes
    int freed_sizes = 0;
    for (bool evicted = true; ie == cudaErrorMemoryAllocation && evicted && keep_t > 0;) {
        (void) cudaGetLastError();
        if (!evict_window_graph(keep_t, evicted, err)) return false;
        if (evicted) {
            ++freed_sizes;
            ie = cudaGraphInstantiate(&got, graph, flags);
        }
    }
    if (freed_sizes > 0)
        std::fprintf(stderr, "strata verify: no VRAM for the %d-token window graph: freed the graphs of %d other window "
                             "sizes (they are captured again when used; a larger --vram-reserve-mib or "
                             "--vram-reserve-later-mib keeps them)\n", keep_t, freed_sizes);
    if (ie != cudaSuccess) {
        capture_oom_ = ie == cudaErrorMemoryAllocation;
        if (capture_oom_) (void) cudaGetLastError();
        got = nullptr;
        err = std::string(what) + cudaGetErrorString(ie);
        return false;
    }
    ex = got;
    return true;
}

bool Verifier::prepare(int T, bool& no_vram, std::string& err, int64_t pos0) {
    no_vram = false;
#if defined(STRATA_GPU_METAL)
    (void) T;
    (void) err;
    (void) pos0;
    return true;
#else
    if (T < 1 || T > max_t_) { err = "verify: window size out of range"; return false; }
    if (next_ != nullptr || lb_ > 0) return true;
    const OnDevice on_device(device_);
    refresh_ar();
    // A lookup can follow a window of another width or a different conversation.
    if (split_topk_at_) sel_long_ = select_graph(pos0, T, false);
    if ((ar_off_ ? exec_nr_[sel_long_][T] : exec_[sel_long_][T]) != nullptr) return true;
    capture_oom_ = false;
    if (capture(T, err)) return true;
    no_vram = capture_oom_;
    return false;
#endif
}

bool Verifier::stage_batch(const int* rows, int S, int hbase, const int32_t* tokens, const int64_t* pos,
                           std::string& err, bool allow_ple_overlap) {
    using namespace strata::kernels;
    // the row layout: a slot may own a contiguous group of rows (--batch-mtp), also across the stages of a layer split,
    // whose hand-off buffers hold kVerifyNarrowT rows, or set_handoff_rows' (a stage that hands rows on or takes them); a
    // batch window keeps kVerifyMaxT rows (the row tables below) when max_t is longer (--lookup-max-t)
    if (const char* why = batch_rows_error(rows, S, pos, (int) slots_.size(), std::min(max_t_, kVerifyMaxT), hbase,
                                           next_ != nullptr || lb_ > 0, handoff_rows_ > 0 ? handoff_rows_ : kVerifyNarrowT)) {
        err = why;
        return false;
    }
    batch_ple_pending_ = false;
    if (released_.load()) { err = "verify: an earlier window never finished on the GPU (#267); restart the engine"; return false; }
    const ModelGeometry& g = *g_;
    for (int t = 0; t < S; ++t) {
        SessionState& sx = *slots_[(size_t) rows[t]];
        if (pos[t] < 0 || pos[t] + 1 > sx.max_cells) {
            err = "verify: slot " + std::to_string(rows[t]) + " runs past its context";
            return false;
        }
        if (sx.shared_kv && !shared_kv_prepare_write(sx, pos[t], 1, (void*) cs_, err)) return false;
    }
    refresh_ar();
    // --batch-mtp only (limit 0 = 0.1.39: no eviction): slot rotation creates new layouts; bound the captured graph
    // pairs, evicting the least recently used layout.  Without a limit the same eviction frees VRAM for a capture.
    const bool single_slot_cache = use_single_slot_cache(rows, S);
    const auto single_slot_key = strata::program::batch_direct_slot::make_single_slot_graph_key(S, hbase, ar_off_);
    if (single_slot_cache) {
        single_slot_used_[single_slot_key] = ++bm_tick_;
        if (!capture_batch_single_slot(rows, S, hbase, err) ||
            (!staging_deferred_ && !capture_commit_batch_single_slot(rows, S, hbase, err)))
            return false;
    } else {
        const auto key = bkey(rows, S, hbase);
        bool evicted = false;
        if (batch_graph_limit_ > 0 && exec_bm_.find(key) == exec_bm_.end() && exec_bm_.size() >= batch_graph_limit_ &&
            !evict_batch_graph(key, evicted, err))
            return false;
        bm_used_[key] = ++bm_tick_;
        // (a pipelined window that commits after the verdict has its own commit graph: capture_deferred)
        if (!capture_batch(rows, S, hbase, err) || (!staging_deferred_ && !capture_commit_batch(rows, S, hbase, err)))
            return false;
    }
    const Clock::time_point t0 = Clock::now();
    const QsaShapes s = shapes_of(g);
    for (int t = 0; t < S; ++t) {
        h_tok_[t] = tokens[t];
        qsa_step_fill(h_step_ + t * kStepCount, pos[t], s);
        for (int64_t h = 0; h < g.n_head; ++h) h_pos_[t * g.n_head + h] = (int32_t) pos[t];
        int32_t* pk = h_pos_ + (size_t) max_t_ * g.n_head;
        int32_t* pi = pk + (size_t) max_t_ * g.n_head_kv;
        for (int64_t h = 0; h < g.n_head_kv; ++h) pk[t * g.n_head_kv + h] = (int32_t) pos[t];
        for (int64_t h = 0; h < g.idx_q_heads; ++h) pi[t * g.idx_q_heads + h] = (int32_t) pos[t];
    }
    if (ss_->ple.ready() && ple_stage()) {
        uint32_t ple_rows[kVerifyMaxT * PLE_N_HEADS];   // (not `rows`: that is the slots of the window's rows)
        for (int t = 0; t < S; ++t) {
            const SessionState& sx = *slots_[(size_t) rows[t]];
            int32_t prev[2] = {sx.ple_prev[0], sx.ple_prev[1]};
            if (t > 0 && rows[t] == rows[t - 1]) {
                prev[0] = t > 1 && rows[t - 2] == rows[t] ? tokens[t - 2] : sx.ple_prev[1];
                prev[1] = tokens[t - 1];
            }
            ngram_rows(&tokens[t], prev, 1, ss_->ple.consts, ple_rows + t * PLE_N_HEADS);
        }
        static const bool overlap = env_on("STRATA_BATCH_PLE_OVERLAP");
        if (overlap && allow_ple_overlap && ar_on() && lb_ == 0 && le_ >= g.n_layers && next_ == nullptr &&
            (peer_ == nullptr || !peer_->valid()) && !peer_autonomous_ && early_ple_flag_mode() == 0) {
            batch_ple_rows_.assign(ple_rows, ple_rows + (size_t) S * PLE_N_HEADS);
            batch_ple_pending_ = true;
        } else if (!ss_->ple.table->gather_batch(ple_rows, (size_t) S, h_ple_, err)) return false;
    }
    // Each slot owns a contiguous group. The default commit keeps all its rows; speculative
    // decoding may change the prefix length after comparing the draft with these picks.
    const int64_t CB = 2 + max_t_;
    for (int t = 0; t < S;) {
        const int first = t;
        while (t < S && rows[t] == rows[first]) ++t;
        int32_t* c = h_commitb_ + (size_t) rows[first] * CB;
        c[0] = t - first;
        c[1] = t - first - 1;
        for (int64_t j = 0; j < max_t_; ++j)
            c[2 + j] = j < t - first ? (int32_t) pos[first + j] : -1;
    }
    *(volatile uint32_t*) h_seq_ = 0;
    *(volatile uint32_t*) h_flag_ = 0;
    *(volatile uint32_t*) h_flagA_ = 0;
    *(volatile uint32_t*) h_flagB_ = 0;
    if ((ar_on() || layer_ar_.active) && h_plan_err_ != nullptr) *(volatile uint32_t*) h_plan_err_ = 0;
    if (h_dev_skip_ != nullptr && dev_skip_n_ > 0) std::memset(h_dev_skip_, 0, dev_skip_n_ * sizeof(uint32_t));
    std::atomic_thread_fence(std::memory_order_seq_cst);
    strata_store_fence();
    if (adapt_gate_ != nullptr && adapt_gate_->active.load(std::memory_order_acquire) && (ar_on() || layer_ar_.active) &&
        !adapt_gate_wait((int32_t) g.n_layers, err)) return false;
    last_t_ = S;
    for (int t = 0; t < S; ++t) last_rows_[t] = rows[t];
    row_base_ = hbase;   // the graphs' key (and nothing else) reads it until the next stage_batch
    last_batch_ = true;
    last_batch_single_slot_ = single_slot_cache;
    last_batch_skey_ = single_slot_key;
    for (int t = 0; t < S; ++t) { last_tokens_[t] = tokens[t]; last_pos_b_[t] = pos[t]; }
    ms_host += ms_since(t0);
    return true;
}

bool Verifier::run_slots(int S, const int32_t* tokens, const int64_t* pos, PoolMultiFn pool, void* user, int32_t* out,
                         std::string& err) {
    int rows[strata::kernels::kVerifyMaxT] = {};
    for (int t = 0; t < S && t < strata::kernels::kVerifyMaxT; ++t) rows[t] = t;
    return run_slot_rows(rows, S, tokens, pos, pool, user, out, err);
}

bool Verifier::run_slot_rows(const int* rows, int S, const int32_t* tokens, const int64_t* pos, PoolMultiFn pool,
                             void* user, int32_t* out, std::string& err) {
#if defined(STRATA_GPU_METAL)
    // each row runs in its slot's state and commits there (a one-token window); nothing is left for commit_slots
    if (S < 1 || S > (int) strata::kernels::kVerifyMaxT) { err = "verify: batch window size out of range"; return false; }
    (void) pool; (void) user;
    bool need_logits = false;
    for (int t = 0; t < S; ++t) {
        const int b = rows[t];
        if (b < 0 || (size_t) b >= slot_sp_.size()) continue;
        const auto& sp = slot_sp_[(size_t) b];
        const bool pen = sp.penalty_last_n > 0 && (sp.penalty_repeat != 1.0f || sp.penalty_freq != 0.0f || sp.penalty_present != 0.0f);
        if (!(sp.greedy || sp.temperature <= 0.0f) || pen || sp.logit_bias != nullptr) {
            need_logits = true;
            break;
        }
    }
    if (!strata::metal_engine::window_run_slots(metal_, rows, S, tokens, pos, out, err, need_logits)) return false;
    last_t_ = S;
    for (int t = 0; t < S; ++t) { last_rows_[t] = rows[t]; last_tokens_[t] = tokens[t]; last_pos_b_[t] = pos[t]; }
    last_batch_ = true;
    // a slot with its own sampling, penalties or logit bias (set_slot_sampling / set_slot_history / set_slot_logit_bias): its row is drawn again from the
    // window's logits with Philox(seed, position), as a solo window draws it; a plain greedy slot keeps the window's argmax token
    {
        std::vector<int32_t> hrows;
        for (int t = 0; t < S; ++t) {
            strata::kernels::SamplerParams sp;
            const int32_t* hist = nullptr;
            int hlen = 0;
            const int r = slot_row_draw(S, t, sp, hist, hlen, hrows, err);
            if (r < 0) return false;
            if (r == 0) continue;
            if (!strata::metal_engine::window_sample_slot_row(metal_, t, sp, hist, hlen, &out[t], err)) return false;
        }
    }
    // #879 on batch slots (Metal): the CUDA path records the row check after the run; the scan here is the same
    // fact, and nonfinite_in(t) is what the batch serve loop already consults per row.
    note_nonfinite(S, last_pos_b_);
    uint8_t nf_scan[strata::kernels::kVerifyMaxT] = {};
    const bool nf_any = nan_guard_on() && last_stage() && metal_scan_rows(metal_, S, n_vocab_, nf_scan);
    metal_fold_nf(nf_scan, nf_any, S, last_pos_b_, 0, nf_rows_, nf_row_, nf_pos_);
    // the serve watchdog (issue #29): a finished batch window is progress, as in the CUDA / HIP path below.  Without it a Metal --batch
    // decode with no admission for 60 s was ended as "no progress" (both slots mid-decode at 53 tok/s)
    progress_at("decode");
    progress_beat();
    return true;
#endif
    using namespace strata::kernels;
    if (batch_commit_pending_ && !commit_slot_prefixes_wait(err)) return false;
    const OnDevice on_device(device_);
    split_logits_materialized_ = false;
    bp_state_.reset_materialized();
    const ModelGeometry& g = *g_;
    if (pre_launch_ && !pre_launch_(cs_, err)) return false;
    if (!stage_batch(rows, S, 0, tokens, pos, err, true)) return false;
    cudaGraphExec_t run_exec = nullptr;
    if (last_batch_single_slot_) {
        const auto it = single_slot_bm_.find(last_batch_skey_);
        if (it == single_slot_bm_.end() || it->second.exec == nullptr || it->second.slot != rows[0]) {
            err = "verify: single-slot batch graph missing for slot " + std::to_string(rows[0]);
            return false;
        }
        run_exec = it->second.exec;
        bp_state_.select_single_slot(it->second.bitplane);
    } else {
        const auto bk = bkey(rows, S, 0);
        run_exec = exec_bm_[bk];
        bp_state_.select_batch(bk);
    }
    const cudaError_t le = cudaGraphLaunch(run_exec, cs_);
    if (le != cudaSuccess) { err = std::string("verify: batch launch: ") + cudaGetErrorString(le); return false; }
    (void) cudaStreamQuery(cs_);
    volatile uint32_t* const seq = h_seq_;
    volatile uint32_t* const flag = h_flag_;
    const bool dev_pcie_batch = device_pcie_fill_active(/*batch_rec=*/true, /*tree_rec=*/false, /*loop_on=*/false);
    const int64_t steps = layer_ar_.active ? layer_ar_.step_count(1) : (le_ - lb_);
    // #646: a stage whose every expert is resident plans on the device and raises no host doorbells, so the
    // per-layer spin below has nothing to wait for: without the PLE flag the graph finishes with the ring silent
    // ("verify batch: layer K never rang (graph finished)" - K is that stage's first layer), and with it the graph
    // sits on the PLE wait until the 20 s timeout.  As run() does: raise the PLE flag the graph's first wait reads,
    // let the graph run to the end, and skip the host's per-layer service (there is nothing to serve).
    // #646 + #871: the skip is per-window (ar_on), not per-process (all_resident_): a stage that was 100%
    // resident at init takes the doorbell graph while a prompt loan/shrink/swap is in flight (ar_off_), and that
    // graph waits on host doorbells the skipped service never raises (GPU at 100%, host in the sync below).
    if (ar_on()) {
        if (ss_->ple.ready() && ple_stage()) {
            if (batch_ple_pending_) {
                const Clock::time_point tp = Clock::now();
                bool ok = false;
                try {
                    ok = ss_->ple.table->gather_batch(batch_ple_rows_.data(), (size_t) S, h_ple_, err);
                } catch (const std::exception& e) {
                    err = std::string("verify batch: PLE gather: ") + e.what();
                } catch (...) {
                    err = "verify batch: PLE gather failed";
                }
                const double gather_ms = ms_since(tp);
                ms_host += gather_ms;
                batch_ple_pending_ = false;
                if (prof_on_) std::fprintf(stderr, "strata verify: batch PLE overlap gather %.3f ms (%d rows)\n", gather_ms, S);
                if (!ok) {
                    err += released_note(release_gpu_waits(5000));
                    return false;
                }
            }
            std::atomic_thread_fence(std::memory_order_seq_cst);
            strata_store_fence();
            *flag = 1;
        }
        const cudaError_t se = cudaStreamSynchronize(cs_);
        if (se != cudaSuccess) { err = std::string("verify batch: ") + cudaGetErrorString(se); return false; }
        cudaStreamSynchronize(copy_);
        if (h_plan_err_ != nullptr && *(volatile uint32_t*) h_plan_err_ != 0) {
            *(volatile uint32_t*) h_plan_err_ = 0;
            err = "verify batch: the all-resident plan met an expert that is not in VRAM (the residency table changed during the window)";
            return false;
        }
        if (prof_on_) collect_profile();
        ++windows;
        if (le_ < g.n_layers) return next_ == nullptr || next_->run_slot_rows(rows, S, tokens, pos, pool, next_user_, out, err);
        if (!sample_rows(S, err)) return false;
        for (int t = 0; t < S; ++t) out[t] = ((volatile int32_t*) h_out_)[t];
        note_nonfinite(S, last_pos_b_);
#if defined(STRATA_Q4_LITE) && !defined(STRATA_GPU_METAL)
        if (!check_null_expert_hits(S, last_pos_b_[0], err)) return false;
#endif
        progress_at("decode");
        progress_beat();
        return true;
    }
    for (int64_t k = 0; k < steps; ++k) {
        const int64_t l = layer_ar_.active ? layer_ar_.layer_for_step(k, 1) : (lb_ + k);
        const uint32_t want = (uint32_t) (k + 1);
        const Clock::time_point a = Clock::now();
        auto last_flush = a;
        uint32_t spins = 0;
        progress_at("verify batch: waiting for the GPU to reach layer", l);
        while (*seq < want) {
            strata_cpu_pause();
            if ((++spins & 1023u) != 0) continue;
            const auto now = Clock::now();
            if (now - last_flush > std::chrono::microseconds(2000)) {
                last_flush = now;
                const cudaError_t q = cudaStreamQuery(cs_);
                if (q != cudaErrorNotReady && *seq < want) {
                    err = "verify batch: layer " + std::to_string(l) + " never rang (" +
                          (q == cudaSuccess ? std::string("graph finished") : std::string(cudaGetErrorString(q))) + ")";
                    return false;
                }
            }
            if (now - a > std::chrono::seconds(20)) {
                err = "verify batch: timed out at layer " + std::to_string(l) + released_note(release_gpu_waits(5000));
                return false;
            }
        }
        strata_load_fence();   // as above, for the batch loop's wait
        const Clock::time_point b = Clock::now();
        if (dev_pcie_batch && h_dev_skip_ != nullptr && (size_t) k < dev_skip_n_ &&
            ((const volatile uint32_t*) h_dev_skip_)[k] != 0u) {
            if (g_trace) trace_ev("DEV-PCIE-SKIP", k, l, (int64_t) std::chrono::duration_cast<std::chrono::microseconds>(b - a).count());
            ms_wait += std::chrono::duration<double, std::milli>(b - a).count();
            continue;
        }
        cur_layer_ = want - 1;
        set_plan_slot(0);
        sink_.host_zeroes_hits = dev_pcie_batch;
        progress_at("verify batch: the CPU experts of layer", l);
        // The recorded graph consumes the helper mask and weighted sum just as
        // the solo graph does. Reset both and supply this layer's routing weights.
        if (remote_opt_) remote_opt_->begin(h_w_, 0, S);
        if (pool != nullptr) pool(user, h_x_, h_ids_, S, ss_->k, h_ymiss_, l);
        if (remote_opt_) remote_opt_->end();
        progress_tick();
        std::atomic_thread_fence(std::memory_order_seq_cst);
        strata_store_fence();
        if (!sink_.device_hits_only && *(volatile uint32_t*) h_flagA_ != want) {        // the pool did not publish a plan: an empty one
            sink_.counts[0] = 0;
            sink_.counts[1] = 0;
            sink_.counts[2] = 0;
            sink_.start[0] = 0;
            sink_.start2[0] = 0;
            std::atomic_thread_fence(std::memory_order_seq_cst);
            *(volatile uint32_t*) h_flagA_ = want;
            raise_flag_b_ordered(want);   // behind any copy still queued from an earlier layer
        }
        *flag = want;
        ms_wait += std::chrono::duration<double, std::milli>(b - a).count();
        ms_pool += ms_since(b);
    }
    const cudaError_t se = cudaStreamSynchronize(cs_);
    if (se != cudaSuccess) { err = std::string("verify batch: ") + cudaGetErrorString(se); return false; }
    cudaStreamSynchronize(copy_);
    if (layer_ar_.active && h_plan_err_ != nullptr && *(volatile uint32_t*) h_plan_err_ != 0) {
        *(volatile uint32_t*) h_plan_err_ = 0;
        err = "verify batch: the per-layer resident plan met an expert that is not in VRAM (the residency table changed during the window)";
        return false;
    }
    if (prof_on_) collect_profile();
    ++windows;
    if (le_ < g.n_layers) return next_ == nullptr || next_->run_slot_rows(rows, S, tokens, pos, pool, next_user_, out, err);
    if (!sample_rows(S, err)) return false;
    for (int t = 0; t < S; ++t) out[t] = ((volatile int32_t*) h_out_)[t];
    note_nonfinite(S, last_pos_b_);
#if defined(STRATA_Q4_LITE) && !defined(STRATA_GPU_METAL)
    if (!check_null_expert_hits(S, last_pos_b_[0], err)) return false;
#endif
    progress_at("decode");
    progress_beat();
    return true;
}

bool Verifier::commit_slots(std::string& err) {
    std::vector<int> keep(slots_.size(), 0);
    for (int t = 0; t < last_t_; ++t) ++keep[(size_t) last_rows_[t]];
    return commit_slot_prefixes(keep.data(), err);
}

bool Verifier::run_slot_rows_nohead(const int* rows, int S, const int32_t* tokens, const int64_t* pos, std::string& err) {
#if defined(STRATA_GPU_METAL)
    if (S < 1 || S > (int) strata::kernels::kVerifyMaxT) { err = "verify: batch window size out of range"; return false; }
    if (!strata::metal_engine::window_run_slots_nohead(metal_, rows, S, tokens, pos, err)) return false;
    last_t_ = S;
    for (int t = 0; t < S; ++t) { last_rows_[t] = rows[t]; last_tokens_[t] = tokens[t]; last_pos_b_[t] = pos[t]; }
    last_batch_ = true;
    progress_at("decode");
    progress_beat();
    return true;
#else
    (void) rows; (void) S; (void) tokens; (void) pos;
    err = "verify: run_slot_rows_nohead is Metal-only";
    return false;
#endif
}

void Verifier::zero_slot(int b) {
#if defined(STRATA_GPU_METAL)
    strata::metal_engine::window_zero_slot(metal_, b);
#else
    (void) b;
#endif
}

bool Verifier::metal_mtp_ready() const {
#if defined(STRATA_GPU_METAL)
    return strata::metal_engine::window_mtp_ready(metal_);
#else
    return false;
#endif
}

bool Verifier::metal_mtp_draft_slots(int A, const int* slots, const int* first_row, const int* keep,
                                     const int32_t* tok_rows, const int64_t* pos0, int max_steps, int32_t* out_drafts,
                                     float* out_probs, float min_p, int* out_n, std::string& err) {
#if defined(STRATA_GPU_METAL)
    return strata::metal_engine::window_mtp_draft_slots(metal_, A, slots, first_row, keep, tok_rows, pos0, max_steps,
                                                        out_drafts, out_probs, min_p, out_n, err);
#else
    (void) A; (void) slots; (void) first_row; (void) keep; (void) tok_rows; (void) pos0; (void) max_steps;
    (void) out_drafts; (void) out_probs; (void) min_p; (void) out_n;
    err = "verify: metal_mtp_draft_slots is Metal-only";
    return false;
#endif
}

void Verifier::metal_mtp_reset_slot(int b) {
#if defined(STRATA_GPU_METAL)
    strata::metal_engine::window_mtp_reset_slot(metal_, b);
#else
    (void) b;
#endif
}

bool Verifier::commit_slot_prefixes_async(const int* keep, std::string& err) {
#if defined(STRATA_GPU_METAL)
    if (!last_batch_ || last_t_ < 1) { err = "verify: commit_slots without a batch window"; return false; }
    return strata::metal_engine::window_commit_slot_prefixes(metal_, keep, err);
#endif
    if (batch_commit_pending_ && !commit_slot_prefixes_wait(err)) return false;
    const OnDevice on_device(device_);
    if (!last_batch_ || last_t_ < 1) { err = "verify: commit_slots without a batch window"; return false; }
    const int S = last_t_;
    batch_commit_t0_ = Clock::now();
    const int64_t CB = 2 + max_t_;
    // One prefix per slot: rejected draft rows must not enter recurrent state.
    for (int t = 0; t < S;) {
        const int first = t;
        while (t < S && last_rows_[t] == last_rows_[first]) ++t;
        const int n = keep[last_rows_[first]];
        if (n < 1 || n > t - first) {
            err = "verify: accepted prefix is outside its slot group";
            return false;
        }
        int32_t* c = h_commitb_ + (size_t) last_rows_[first] * CB;
        c[0] = n;
        c[1] = n - 1;
        for (int j = 0; j < max_t_; ++j)
            c[2 + j] = j < n ? (int32_t) last_pos_b_[first + j] : -1;
    }
    std::atomic_thread_fence(std::memory_order_seq_cst);
    const bool need_sync = !batch_self_commits(last_rows_, S);
    if (need_sync) {   // (else the window has kept its rows)
        cudaGraphExec_t commit_exec = nullptr;
        if (last_batch_single_slot_) {
            const auto cit = single_slot_commit_bm_.find(last_batch_skey_);
            if (cit == single_slot_commit_bm_.end() || cit->second.exec == nullptr || cit->second.slot != last_rows_[0]) {
                err = "verify: single-slot batch commit graph missing for slot " + std::to_string(last_rows_[0]);
                return false;
            }
            commit_exec = cit->second.exec;
        } else {
            commit_exec = commit_bm_[bkey(last_rows_, S, row_base_)];
        }
        const cudaError_t le = cudaGraphLaunch(commit_exec, cs_);
        if (le != cudaSuccess) { err = std::string("verify: batch commit launch: ") + cudaGetErrorString(le); return false; }
#if defined(STRATA_Q4_LITE)
        for (int t = 0; t < S;) {
            const int first = t, slot = last_rows_[first];
            while (t < S && last_rows_[t] == slot) ++t;
            if (!rewind_qsa_prefix(*slots_[(size_t) slot], *g_, last_pos_b_[first], t - first,
                                   keep[slot], cs_, err)) return false;
        }
#endif
        (void) cudaStreamQuery(cs_);   // kick the command buffer so commit overlaps immediately with drafting
    }
    if (ple_stage())
        for (int t = 0; t < S;) {
            const int first = t;
            while (t < S && last_rows_[t] == last_rows_[first]) ++t;
            SessionState& sx = *slots_[(size_t) last_rows_[first]];
            for (int u = first; u < first + keep[last_rows_[first]]; ++u) {
                sx.ple_prev[0] = sx.ple_prev[1];
                sx.ple_prev[1] = last_tokens_[u];
            }
        }
    batch_commit_pending_ = true;
    batch_commit_need_sync_ = need_sync;
    return next_ == nullptr || next_->commit_slot_prefixes_async(keep, err);
}

bool Verifier::commit_slot_prefixes_wait(std::string& err) {
#if defined(STRATA_GPU_METAL)
    (void) err;
    return true;
#endif
    if (batch_commit_pending_) {
        const OnDevice on_device(device_);
        const bool need_sync = batch_commit_need_sync_;
        batch_commit_pending_ = false;
        batch_commit_need_sync_ = false;
        if (need_sync) {
            const cudaError_t se = cudaStreamSynchronize(cs_);
            if (se != cudaSuccess) {
                err = std::string("verify: batch commit: ") + cudaGetErrorString(se);
                if (next_ != nullptr) { std::string ign; (void) next_->commit_slot_prefixes_wait(ign); }
                return false;
            }
        }
        ms_commit += ms_since(batch_commit_t0_);
    }
    return next_ == nullptr || next_->commit_slot_prefixes_wait(err);
}

bool Verifier::commit_slot_prefixes(const int* keep, std::string& err) {
    if (!commit_slot_prefixes_async(keep, err)) return false;
    return commit_slot_prefixes_wait(err);
}

bool Verifier::set_slot_logit_bias(int slot, const std::vector<float>& bias, std::string& err) {
    if (next_ && !next_->set_slot_logit_bias(slot, bias, err)) return false;
    if (le_ >= 0 && le_ < g_->n_layers) return true;
    if (slot < 0 || slot >= (int) slot_bias_dev_.size()) return true;
    const OnDevice on_device(device_);
    if (bias.empty()) {
        if (slot_bias_dev_[(size_t) slot]) cudaFree(slot_bias_dev_[(size_t) slot]);
        slot_bias_dev_[(size_t) slot] = nullptr;
        slot_sp_[(size_t) slot].logit_bias = nullptr;
        return true;
    }
    if (bias.size() != (size_t) n_vocab_) { err = "logit_bias vocabulary size mismatch"; return false; }
    const size_t bytes = bias.size() * sizeof(float);
    if (slot_bias_dev_[(size_t) slot] == nullptr) {
        float* d = nullptr;
        if (cudaMalloc((void**) &d, bytes) != cudaSuccess) { err = "cannot allocate the slot's logit_bias"; return false; }
        slot_bias_dev_[(size_t) slot] = d;
    }
    if (cudaMemcpy(slot_bias_dev_[(size_t) slot], bias.data(), bytes, cudaMemcpyHostToDevice) != cudaSuccess) { err = "cannot upload the slot's logit_bias"; return false; }
    slot_sp_[(size_t) slot].logit_bias = slot_bias_dev_[(size_t) slot];
    return true;
}

// One batch row's draw inputs: 0 = the row keeps the window's argmax token (a plain greedy slot), 1 = draw it with `sp` (+ `hist` / `hlen`), -1 = error.
// Row t of the last window feeds last_tokens_[t] into slot last_rows_[t]; the penalty-history row is the slot's reply tail plus its tokens in this window up to t
// (slot_penalty_rows), staged on the device like a solo window's.
int Verifier::slot_row_draw(int S, int t, strata::kernels::SamplerParams& sp, const int32_t*& hist, int& hlen, std::vector<int32_t>& hrows,
                            std::string& err) {
    constexpr int kSlotHistMax = 4096;   // serve's kPenaltyWindowCap
    sp = slot_sp_[(size_t) last_rows_[t]];
    const bool pen = sp.penalty_last_n > 0 && (sp.penalty_repeat != 1.0f || sp.penalty_freq != 0.0f || sp.penalty_present != 0.0f);
    const bool bias = sp.logit_bias != nullptr;
    hist = nullptr;
    hlen = 0;
    if ((sp.greedy || sp.temperature <= 0.0f) && !pen && !bias) return 0;   // a plain greedy slot keeps the window's argmax token untouched
    sp.counter = (uint64_t) last_pos_b_[t];   // Philox(seed, position): the solo window's draw for this position
    if (!pen) { sp.penalty_last_n = 0; return 1; }
    std::vector<const int32_t*> tails(slots_.size(), nullptr);
    std::vector<int64_t> n_tails(slots_.size(), 0);
    for (size_t b = 0; b < slots_.size() && b < slot_tail_.size(); ++b) { tails[b] = slot_tail_[b].data(); n_tails[b] = (int64_t) slot_tail_[b].size(); }
    hlen = std::min(sp.penalty_last_n, kSlotHistMax);
    const size_t need = (size_t) S * (size_t) hlen;
    hrows.assign(need, -1);
    strata::kernels::slot_penalty_rows(last_rows_, last_tokens_, S, tails.data(), n_tails.data(), hlen, hrows.data());
    const OnDevice on_hist(device_);
    if (slot_hist_cap_ < need) {
        if (slot_hist_d_ != nullptr) cudaFree(slot_hist_d_);
        slot_hist_d_ = nullptr;
        if (cudaMalloc((void**) &slot_hist_d_, need * sizeof(int32_t)) != cudaSuccess) { err = "verify batch: the penalty-history allocation failed"; return -1; }
        slot_hist_cap_ = need;
    }
#if defined(STRATA_GPU_METAL)
    if (cudaMemcpy(slot_hist_d_ + (size_t) t * (size_t) hlen, hrows.data() + (size_t) t * (size_t) hlen, (size_t) hlen * sizeof(int32_t), cudaMemcpyHostToDevice) != cudaSuccess)
#else
    if (cudaMemcpyAsync(slot_hist_d_ + (size_t) t * (size_t) hlen, hrows.data() + (size_t) t * (size_t) hlen, (size_t) hlen * sizeof(int32_t),
                        cudaMemcpyHostToDevice, cs_) != cudaSuccess)
#endif
    { err = "verify batch: the penalty-history copy failed"; return -1; }
    hist = slot_hist_d_ + (size_t) t * (size_t) hlen;
    return 1;
}

bool Verifier::sample_rows(int S, std::string& err) {
#if defined(STRATA_GPU_METAL)
    (void) S;
    err = "verify batch: sample_rows is the CUDA / HIP path";
    return false;
#else
#if defined(STRATA_USE_HIP)
    if (!strata::core::kqp_amd_sampler()) {
        bool any = false;
        std::vector<int32_t> hrows;
        for (int t = 0; t < S; ++t) {
            strata::kernels::SamplerParams sp;
            const int32_t* hist = nullptr;
            int hlen = 0;
            const int r = slot_row_draw(S, t, sp, hist, hlen, hrows, err);
            if (r < 0) return false;
            if (r == 0) continue;
            ensure_full_logits(S, false);
            ensure_head_logits(S, false);
            strata::kernels::sample_tokens(head_logits_ + (size_t) t * (size_t) n_vocab_, 1, (int) n_vocab_, hist, hlen, sp, m_out_ + t, cs_);
            any = true;
        }
        if (any && cudaStreamSynchronize(cs_) != cudaSuccess) { err = "verify batch: the row sampling failed"; return false; }
        return true;
    }
#endif
    const OnDevice on_device(device_);
    using strata::kernels::SamplerSlotRow;
    constexpr int kSlotHistMax = 4096;
    std::vector<SamplerSlotRow> draws;
    draws.reserve(S);
    int max_hlen = 0;
    for (int t = 0; t < S; ++t) {
        auto sp = slot_sp_[(size_t) last_rows_[t]];
        const bool pen = sp.penalty_last_n > 0 && (sp.penalty_repeat != 1.0f || sp.penalty_freq != 0.0f || sp.penalty_present != 0.0f);
        if ((sp.greedy || sp.temperature <= 0.0f) && !pen && !sp.logit_bias) continue;
        sp.counter = (uint64_t) last_pos_b_[t];
        if (!pen) sp.penalty_last_n = 0;
        else max_hlen = std::max(max_hlen, std::min(sp.penalty_last_n, kSlotHistMax));
        SamplerSlotRow row{}; row.params = sp; row.logits_row = t; row.out_idx = t;
        draws.push_back(row);
    }
    if (draws.empty()) return true;
    std::vector<int32_t> hrows_fallback;
    if (max_hlen > 0) {
        std::vector<const int32_t*> tails(slots_.size(), nullptr);
        std::vector<int64_t> n_tails(slots_.size(), 0);
        for (size_t b = 0; b < slots_.size() && b < slot_tail_.size(); ++b) {
            tails[b] = slot_tail_[b].data(); n_tails[b] = (int64_t) slot_tail_[b].size();
        }
        const size_t need = (size_t) S * (size_t) max_hlen;
        int32_t* hbuf = nullptr;
        if (strata::core::kqp_amd_sampler()) {
            if (slot_hist_h_cap_ < need) {
                if (slot_hist_h_) { cudaFreeHost(slot_hist_h_); slot_hist_h_ = nullptr; slot_hist_h_cap_ = 0; }
                if (cudaHostAlloc((void**) &slot_hist_h_, need * sizeof(int32_t), cudaHostAllocDefault) == cudaSuccess) {
                    slot_hist_h_cap_ = need;
                } else {
                    (void) cudaGetLastError();
                }
            }
            if (slot_hist_h_ != nullptr && slot_hist_h_cap_ >= need) {
                std::fill_n(slot_hist_h_, need, -1);
                hbuf = slot_hist_h_;
            }
        }
        if (hbuf == nullptr) {
            hrows_fallback.assign(need, -1);
            hbuf = hrows_fallback.data();
        }
        strata::kernels::slot_penalty_rows(last_rows_, last_tokens_, S, tails.data(), n_tails.data(), max_hlen, hbuf);
        if (slot_hist_cap_ < need) {
            if (slot_hist_d_) cudaFree(slot_hist_d_);
            slot_hist_d_ = nullptr; slot_hist_cap_ = 0;
            if (cudaMalloc((void**) &slot_hist_d_, need * sizeof(int32_t)) != cudaSuccess) {
                err = "verify batch: the penalty-history allocation failed"; return false;
            }
            slot_hist_cap_ = need;
        }
        if (cudaMemcpyAsync(slot_hist_d_, hbuf, need * sizeof(int32_t), cudaMemcpyHostToDevice, cs_) != cudaSuccess) {
            err = "verify batch: the penalty-history copy failed"; return false;
        }
        for (auto& row : draws) if (row.params.penalty_last_n > 0) {
            row.history = slot_hist_d_ + (size_t) row.logits_row * max_hlen; row.history_len = max_hlen;
        }
    }
    ensure_full_logits(S, false);
    ensure_head_logits(S, false);
    std::vector<SamplerSlotRow> sampled;
    sampled.reserve(draws.size());
    for (const auto& row : draws) {
        if (row.params.greedy || strata::kernels::sampler_temperature_greedy(row.params.temperature))
            strata::kernels::sample_tokens(head_logits_ + (size_t) row.logits_row * n_vocab_, 1, (int) n_vocab_,
                                          row.history, row.history_len, row.params, m_out_ + row.out_idx, cs_);
        else sampled.push_back(row);
    }
    if (!sampled.empty() && !strata::kernels::sample_tokens_slots(head_logits_, (int) n_vocab_, sampled.data(),
                                                                  (int) sampled.size(), m_out_, cs_)) {
        for (const auto& row : sampled)
            strata::kernels::sample_tokens(head_logits_ + (size_t) row.logits_row * n_vocab_, 1, (int) n_vocab_,
                                          row.history, row.history_len, row.params, m_out_ + row.out_idx, cs_);
    }
    if (cudaStreamSynchronize(cs_) != cudaSuccess) { err = "verify batch: the row sampling failed"; return false; }
    return true;
#endif
}

bool Verifier::batch_repack_rows(const int* rows, int S, int hbase, const int* source, int old_S,
                                 bool handoff, bool deferred, std::string& err) {
    const OnDevice on_device(device_);
    if (b_running_ || S < 1 || S >= old_S || old_S > max_t_ || hbase < 0 ||
        (handoff && (!hand_out_ || hbase + old_S > (handoff_rows_ ? handoff_rows_ : strata::kernels::kVerifyNarrowT))) ||
        (deferred && hbase + old_S > dc_rows_)) {
        err = "verify: invalid pipeline compaction";
        return false;
    }
    for (int t = 0; t < S; ++t) {
        if (source[t] < 0 || source[t] >= old_S || (t && source[t - 1] >= source[t]) ||
            rows[t] < 0 || rows[t] >= (int) slots_.size()) {
            err = "verify: invalid pipeline survivor row";
            return false;
        }
    }
    const ModelGeometry& g = *g_;
    cudaError_t status = cudaSuccess;
    auto copy = [&](float* dst, const float* src, int64_t width) {
        if (status == cudaSuccess)
            status = cudaMemcpyAsync(dst, src, (size_t) width * sizeof(float), cudaMemcpyDefault, cs_);
    };
    if (deferred) {
        // A replay from stage zero would snapshot an already advanced indexer tail / PLE history.
        // Keep the original verdict inputs instead. Only the commit graph for the smaller layout
        // will run; its saved rows have a fixed stride per layer, and the tail is keyed by slot.
        if (!capture_deferred(rows, S, hbase, err)) return false;
        auto compact = [&](float* data, int64_t layer, int64_t width) {
            float* base = data + (layer * dc_rows_ + hbase) * width;
            for (int i = 0; i < S; ++i)
                if (source[i] != i) copy(base + i * width, base + source[i] * width, width);
        };
        int64_t qi = 0, gi = 0;
        for (int64_t l = 0; l < le_; ++l) {
            if (is_qsa_layer(g, l)) {
                if (l >= lb_) compact(dc_idx_, qi, g.idx_key_dim);
                ++qi;
            } else {
                if (l >= lb_) {
                    compact(dc_qkv_, gi, g.ssm_conv_channels);
                    compact(dc_h_, gi, g.ssm_conv_channels);
                    compact(dc_gate_, gi, g.ssm_v_heads);
                    compact(dc_beta_, gi, g.ssm_v_heads);
                }
                ++gi;
            }
        }
        if (ss_->ple.ready() && ple_stage())
            compact(dc_hist_, 0, (int64_t) strata::kernels::NG_HIST * strata::kernels::NG_HC_DIM);
    }
    if (handoff) {
        // Only the last completed stage still has a live handoff. It can be mapped host
        // memory or peer VRAM. Use one idle residual row as scratch for overlapping moves.
        float* hand = hand_out_ + hbase * handoff_floats(g);
        batch_repack_handoff(old_S, S, source, g.n_embd, g.hc, [&](int64_t dst, int64_t src, int64_t width) {
            copy(R_, hand + src, width);
            copy(hand + dst, R_, width);
        });
    }
    if (cudaStreamSynchronize(cs_) != cudaSuccess || status != cudaSuccess) {
        err = "verify: compacting a drained pipeline window failed";
        return false;
    }
    return true;
}

bool Verifier::batch_launch(int base, int S, const int32_t* tokens, const int64_t* pos, std::string& err) {
    int rows[strata::kernels::kVerifyMaxT] = {};
    for (int t = 0; t < S && t < strata::kernels::kVerifyMaxT; ++t) rows[t] = base + t;
    return batch_launch_selected(rows, S, base, tokens, pos, err);
}

bool Verifier::batch_launch_selected(const int* rows, int S, int hbase, const int32_t* tokens,
                                     const int64_t* pos, std::string& err) {
    const OnDevice on_device(device_);
    split_logits_materialized_ = false;
    bp_state_.reset_materialized();
    if (b_running_) { err = "verify: batch_launch while this stage is busy"; return false; }
    if (pre_launch_ && !pre_launch_(cs_, err)) return false;
    if (!stage_batch(rows, S, hbase, tokens, pos, err)) return false;
    cudaGraphExec_t run_exec = nullptr;
    cudaGraphExec_t commit_exec = nullptr;
    if (last_batch_single_slot_) {
        const auto it = single_slot_bm_.find(last_batch_skey_);
        if (it == single_slot_bm_.end() || it->second.exec == nullptr || it->second.slot != rows[0]) {
            err = "verify: single-slot batch graph missing for slot " + std::to_string(rows[0]);
            return false;
        }
        run_exec = it->second.exec;
        bp_state_.select_single_slot(it->second.bitplane);
        if (!batch_self_commits(rows, S)) {
            const auto cit = single_slot_commit_bm_.find(last_batch_skey_);
            if (cit == single_slot_commit_bm_.end() || cit->second.exec == nullptr || cit->second.slot != rows[0]) {
                err = "verify: single-slot batch commit graph missing for slot " + std::to_string(rows[0]);
                return false;
            }
            commit_exec = cit->second.exec;
        }
    } else {
        const auto bk = bkey(rows, S, hbase);
        run_exec = exec_bm_[bk];
        bp_state_.select_batch(bk);
        if (!batch_self_commits(rows, S)) commit_exec = commit_bm_[bk];
    }
    cudaError_t le = cudaGraphLaunch(run_exec, cs_);
    if (le == cudaSuccess && commit_exec != nullptr)   // (else the window has kept its rows itself)
        le = cudaGraphLaunch(commit_exec, cs_);   // right behind it: every row is kept
    if (le != cudaSuccess) { err = std::string("verify: batch launch: ") + cudaGetErrorString(le); return false; }
    (void) cudaStreamQuery(cs_);
    if (ple_stage())   // the host's side of the commit (the hash's last two tokens)
        for (int t = 0; t < S; ++t) {
            SessionState& sx = *slots_[(size_t) rows[t]];
            sx.ple_prev[0] = sx.ple_prev[1];
            sx.ple_prev[1] = tokens[t];
        }
    const int64_t steps = ar_on() ? 0 : (layer_ar_.active ? layer_ar_.step_count(1) : (le_ - lb_));
    ring_now();
    b_state_.store(strata::core::batch_state_pack(steps, 0), std::memory_order_release);
    b_running_.store(true, std::memory_order_release);   // last: an external server reads the rest after it
    return true;
}

int Verifier::batch_serve(PoolMultiFn pool, void* user) {
    if (!b_running_.load(std::memory_order_acquire)) return 1;
    volatile uint32_t* const seq = h_seq_;
    // #646: an all-resident stage's graph raises no host doorbells (see run_slot_rows): nothing to serve per layer,
    // except the PLE flag, which the graph's first wait reads and only the host can raise (the same raise
    // run_slot_rows makes).  Per-window (ar_on): with a loan in flight the doorbell graph needs the per-layer service.
    if (ar_on() && ss_->ple.ready() && ple_stage()) {
        std::atomic_thread_fence(std::memory_order_seq_cst);
        strata_store_fence();
        *h_flag_ = 1;
    }
    for (;;) {
        // the window's row count and schedule are read after b_state_: with external serving the window this call
        // began on can have finished and the next one been launched meanwhile, and batch_launch writes its rows
        // and layer_ar_ (stage_batch) before atomically publishing (steps, 0) in b_state_
        const uint64_t st = b_state_.load(std::memory_order_acquire);
        const int64_t steps = strata::core::batch_state_steps(st);
        const int64_t k = strata::core::batch_state_k(st);
        if (k >= steps || ar_on()) break;
        const uint32_t want = (uint32_t) (k + 1);
        if (*seq < want) return 0;
        strata_load_fence();
        const bool dev_pcie_batch = device_pcie_fill_active(/*batch_rec=*/true, /*tree_rec=*/false, /*loop_on=*/false);
        const int64_t l = layer_ar_.active ? layer_ar_.layer_for_step(k, 1) : (lb_ + k);
        if (dev_pcie_batch && h_dev_skip_ != nullptr && (size_t) k < dev_skip_n_ &&
            ((const volatile uint32_t*) h_dev_skip_)[k] != 0u) {
            if (g_trace) trace_ev("DEV-PCIE-SKIP", k, l, 0);
            ring_now();
            b_state_.fetch_add(1ull, std::memory_order_release);
            continue;
        }
        const int S = last_t_;
        const Clock::time_point b = Clock::now();
        cur_layer_ = want - 1;
        set_plan_slot(0);
        sink_.host_zeroes_hits = dev_pcie_batch;
        if (remote_opt_) remote_opt_->begin(h_w_, 0, S);
        if (pool != nullptr) pool(user, h_x_, h_ids_, S, ss_->k, h_ymiss_, l);
        if (remote_opt_) remote_opt_->end();
        progress_tick();
        std::atomic_thread_fence(std::memory_order_seq_cst);
        strata_store_fence();
        if (!sink_.device_hits_only && *(volatile uint32_t*) h_flagA_ != want) {        // the pool did not publish a plan: an empty one
            sink_.counts[0] = 0;
            sink_.counts[1] = 0;
            sink_.counts[2] = 0;
            sink_.start[0] = 0;
            sink_.start2[0] = 0;
            std::atomic_thread_fence(std::memory_order_seq_cst);
            *(volatile uint32_t*) h_flagA_ = want;
            raise_flag_b_ordered(want);   // behind any copy still queued from an earlier layer
        }
        *(volatile uint32_t*) h_flag_ = want;
        ms_pool += ms_since(b);
        ring_now();
        b_state_.fetch_add(1ull, std::memory_order_release);
    }
    return 1;
}

int Verifier::batch_poll(PoolMultiFn pool, void* user, std::string& err) {
    if (!b_running_) return 1;
    auto step_layer = [&](int64_t k) -> int64_t {
        return layer_ar_.active ? layer_ar_.layer_for_step(k, 1) : (lb_ + k);
    };
    // set_external_serve: another thread serves the doorbells (batch_serve) and this one only checks for a window that
    // will not finish, as below: its graph ended (or failed) with a layer still to ring, or no layer rang for 20 s.
    // The stream query can wait for the driver's lock while a read's call holds it; the doorbells go on meanwhile.
    // The served count is read before the query and the ring count after it: a layer served in between rang first.
    if (ext_serve_.load(std::memory_order_acquire) && !ar_on()) {
        const uint64_t st = b_state_.load(std::memory_order_acquire);
        const int64_t steps = strata::core::batch_state_steps(st);
        const int64_t k = strata::core::batch_state_k(st);
        if (k < steps) {
            const auto now = Clock::now();
            if (now - last_ring() <= std::chrono::milliseconds(2) || now - ext_checked_ < std::chrono::milliseconds(1))
                return 0;
            ext_checked_ = now;   // (at most one query a millisecond: pump calls this in a loop)
            const OnDevice on_device(device_);
            const cudaError_t q = cudaStreamQuery(cs_);
            if (q != cudaErrorNotReady && *(volatile uint32_t*) h_seq_ < (uint32_t) (k + 1)) {
                err = "verify batch: layer " + std::to_string(step_layer(k)) + " never rang (" +
                      (q == cudaSuccess ? std::string("graph finished") : std::string(cudaGetErrorString(q))) + ")";
                b_running_ = false;
                return -1;
            }
            if (now - last_ring() > std::chrono::seconds(20)) {
                err = "verify batch: timed out at layer " + std::to_string(step_layer(k)) +
                      released_note(release_gpu_waits(5000));
                b_running_ = false;
                return -1;
            }
            return 0;
        }
    }
    const OnDevice on_device(device_);
    const int S = last_t_;
    // the layers that have rung so far (batch_serve); with one still to ring: did the graph finish without it, or
    // has it waited too long?
    if (!batch_serve(pool, user)) {
        const auto now = Clock::now();
        if (now - last_ring() > std::chrono::milliseconds(2)) {
            const cudaError_t q = cudaStreamQuery(cs_);
            const int64_t k_cur = strata::core::batch_state_k(b_state_.load(std::memory_order_acquire));
            if (q != cudaErrorNotReady && *(volatile uint32_t*) h_seq_ < (uint32_t) (k_cur + 1)) {
                err = "verify batch: layer " + std::to_string(step_layer(k_cur)) + " never rang (" +
                      (q == cudaSuccess ? std::string("graph finished") : std::string(cudaGetErrorString(q))) + ")";
                b_running_ = false;
                return -1;
            }
            if (now - last_ring() > std::chrono::seconds(20)) {
                err = "verify batch: timed out at layer " + std::to_string(step_layer(k_cur)) +
                      released_note(release_gpu_waits(5000));
                b_running_ = false;
                return -1;
            }
        }
        return 0;
    }
    const cudaError_t q = cudaStreamQuery(cs_);
    if (q == cudaErrorNotReady) return 0;
    if (q != cudaSuccess) { err = std::string("verify batch: ") + cudaGetErrorString(q); b_running_ = false; return -1; }
    const cudaError_t qc = cudaStreamQuery(copy_);   // no host function of this window may raise flag B in the next
    if (qc == cudaErrorNotReady) return 0;
    if ((ar_on() || layer_ar_.active) && h_plan_err_ != nullptr && *(volatile uint32_t*) h_plan_err_ != 0) {
        *(volatile uint32_t*) h_plan_err_ = 0;
        err = "verify batch: the resident plan met an expert that is not in VRAM (the residency table changed during the window)";
        b_running_ = false;
        return -1;
    }
    if (prof_on_) collect_profile();
    if (last_stage()) {
        if (!sample_rows(S, err)) { b_running_ = false; return -1; }
        for (int t = 0; t < S; ++t) b_out_[t] = ((volatile int32_t*) h_out_)[t];
        note_nonfinite(S, last_pos_b_);
    }
#if defined(STRATA_Q4_LITE) && !defined(STRATA_GPU_METAL)
    if (!check_null_expert_hits(S, last_pos_b_[0], err)) { b_running_ = false; return -1; }
#endif
    ++windows;
    b_running_ = false;
    progress_beat();
    return 1;
}

// #879: STRATA_NAN_GUARD=0 turns the guard off (no kernel is recorded; the graphs are captured once, so it is read once)
bool Verifier::nan_guard_on() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_NAN_GUARD");
        return v == nullptr || std::atoi(v) != 0;
    }();
    return on;
}

namespace {
// STRATA_NAN_INJECT=<n>[:<row>][,<n>[:<row>]...] (debug, A20): the windows (counted from 1 over the process)
// the guard reports as non-finite, optionally naming the specific row (default row 0).
struct NanInjectEntry {
    long long window = 0;
    int row = 0;
};
const std::vector<NanInjectEntry>& nan_inject_list() {
    static const std::vector<NanInjectEntry> list = [] {
        std::vector<NanInjectEntry> v;
        if (const char* e = std::getenv("STRATA_NAN_INJECT"))
            for (const char* q = e; *q != 0;) {
                char* end = nullptr;
                const long long n = std::strtoll(q, &end, 10);
                if (end == q) break;
                int row = 0;
                if (*end == ':') {
                    char* rend = nullptr;
                    row = (int) std::strtol(end + 1, &rend, 10);
                    if (rend != end + 1) end = rend;
                }
                if (n > 0) v.push_back(NanInjectEntry{n, row});
                q = *end == ',' ? end + 1 : end;
            }
        return v;
    }();
    return list;
}
std::atomic<long long> g_nf_windows{0};
}  // namespace

void Verifier::note_nonfinite(int T, const int64_t* pos_b) {
    nf_row_ = -1;
    nf_pos_ = -1;
    std::memset(nf_rows_, 0, sizeof(nf_rows_));
#if defined(STRATA_GPU_METAL)
    // the Metal port has no device flags (h_nf_ stays null: its rows are scanned on the host after this, metal_scan_rows);
    // STRATA_NAN_INJECT below still applies, so the #879 path can be tested on a Mac (#3287)
    if (!nan_guard_on() || !last_stage()) return;
#else
    if (!nan_guard_on() || h_nf_ == nullptr || !last_stage()) return;   // (a stage without the head checks nothing)
#endif
    const int lim = T < strata::kernels::kVerifyMaxT ? T : strata::kernels::kVerifyMaxT;
    bool any_nf = false;
    if (h_nf_ != nullptr) {
        const volatile uint32_t* f = h_nf_;
        for (int t = 0; t < lim; ++t)
            for (int b = 0; b < strata::kernels::kNonfiniteBlocks; ++b)
                if (f[t * strata::kernels::kNonfiniteBlocks + b] != 0) { nf_rows_[t] = 1; any_nf = true; break; }
    }
    const std::vector<NanInjectEntry>& inject = nan_inject_list();
    if (!inject.empty()) {
        const long long k = g_nf_windows.fetch_add(1) + 1;
        if (!any_nf) {
            for (const auto& entry : inject) {
                if (entry.window == k) {
                    const int r = entry.row >= 0 && entry.row < lim ? entry.row : 0;
                    if (lim > 0) {
                        nf_rows_[r] = 1;
                        any_nf = true;
                        std::fprintf(stderr, "strata verify: STRATA_NAN_INJECT: window %lld row %d reported as non-finite\n", k, r);
                    }
                    break;
                }
            }
        }
    }
    for (int t = 0; t < lim && nf_row_ < 0; ++t)
        if (nf_rows_[t]) nf_row_ = t;
    if (nf_row_ >= 0) nf_pos_ = pos_b != nullptr ? pos_b[nf_row_] : last_pos0_ + nf_row_;
}

#ifdef STRATA_Q4_LITE
bool Verifier::check_null_expert_hits(int T, int64_t pos0, std::string& err) {
#if defined(STRATA_GPU_METAL)
    (void) T; (void) pos0; (void) err;
    return true;
#else
    if (h_null_hits_ == nullptr) return true;
    const uint32_t hits = h_null_hits_[0];
    if (hits == 0u) return true;
    h_null_hits_[0] = 0u;
    const uint32_t sym_hits = strata::kernels::native_expert_null_hits_take();
    const uint32_t total_hits = sym_hits > hits ? sym_hits : hits;
    std::fprintf(stderr, "strata verify ERR (F3): decode null-expert pointer guard tripped %u time(s) in window "
                         "(T=%d, pos0=%lld, layers=[%lld..%lld), gpu=%d) — refusing silent zero output\n",
                 total_hits, T, (long long) pos0, (long long) lb_, (long long) le_, device_);
    err = "verify: null expert pointer encountered (" + std::to_string(total_hits) + " hit(s) at pos " +
          std::to_string(pos0) + ", T=" + std::to_string(T) + ", layers [" + std::to_string(lb_) + "," +
          std::to_string(le_) + "))";
    return false;
#endif
}
#endif

void Verifier::ensure_full_logits(int T, bool sync) const {
#if defined(STRATA_GPU_METAL)
    (void) T;
    (void) sync;
#else
    if (split_logits_materialized_ || head_ == nullptr || !head_->is_split() || T <= 0 || T > head_->max_split_t()) return;
    const OnDevice on_device(device_);
    head_->materialize_logits(head_logits_, T, cs_);
    if (sync) (void) cudaStreamSynchronize(cs_);
    split_logits_materialized_ = true;
#endif
}

bool Verifier::copy_logits(int t, float* host) const {
#if defined(STRATA_GPU_METAL)
    return strata::metal_engine::window_copy_logits(metal_, t, host);
#endif
    if (next_ != nullptr) return next_->copy_logits(t, host);   // a layer split: the head is on the last stage
    if (head_logits_ == nullptr || host == nullptr || t < 0 || n_vocab_ <= 0) return false;
    ensure_full_logits(last_t_, true);
    ensure_head_logits(last_t_, true);
    return cudaMemcpy(host, head_logits_ + (size_t) t * (size_t) n_vocab_, (size_t) n_vocab_ * sizeof(float),
                      cudaMemcpyDeviceToHost) == cudaSuccess;
}


// ================================ PIPELINED WINDOWS (see verify.hpp) ================================
//
// The window is run()'s, step for step: the same graph, the same staging, the same per-layer service (the PLE rows
// gathered while layer 0 is served, the zero-doorbell graph's one flag), the same commit graph.  Only the waits are
// split up: the host polls instead of spinning, so it can serve the other stage's window in between.

namespace {
double now_ms() { return std::chrono::duration<double, std::milli>(Clock::now().time_since_epoch()).count(); }
}  // namespace

void Verifier::diag_pipelined(std::FILE* f, const char* name) const {
    auto rd = [](const uint32_t* p) { return p ? *(const volatile uint32_t*) p : 0u; };
    auto ev = [](cudaEvent_t e) {
        if (e == nullptr) return "none";
        const cudaError_t q = cudaEventQuery(e);
        return q == cudaSuccess ? "done" : q == cudaErrorNotReady ? "PENDING" : "error";
    };
    std::fprintf(f, "  %s: %s T=%d pos %lld served %lld/%lld; GPU rang %u, flags served %u A %u B %u; window event %s, "
                    "commit event %s (commit launched %d)\n", name, fl_active_ ? "IN FLIGHT" : "idle", last_t_,
                 (long long) last_pos0_, (long long) fl_k_, (long long) fl_total_, rd(h_seq_), rd(h_flag_), rd(h_flagA_),
                 rd(h_flagB_), ev(ev_done_), ev(ev_commit_), (int) commit_live_);
}

bool Verifier::capture_all(std::string& err) {
    const OnDevice on_device(device_);
    if (g_ == nullptr) { err = "verify: capture_all before init"; return false; }
    if (remote_opt_ != nullptr) { err = "verify: pipelined windows do not serve --remote-expert-opt"; return false; }
    if (released_.load()) { err = "verify: an earlier window never finished on the GPU (#267); restart the engine"; return false; }
    struct NoEvict {   // every size is wanted at once here: a capture must not free another size's graph
        bool& f;
        explicit NoEvict(bool& flag) : f(flag) { f = true; }
        ~NoEvict() { f = false; }
    } no_evict(no_window_eviction_);
    refresh_ar();
    // STRATA_SELECT_LONG: both select variants (see select_long_at): pl_launch takes the one its window's context
    // needs, and nothing can be captured once pipelined windows are in flight.  Without it only [0]
    for (int sl = 0; sl < (select_long_on() ? 2 : 1); ++sl) {
        sel_long_ = sl;
        for (int T = 1; T <= max_t_; ++T)
            if (!capture(T, err)) return false;
    }
    // A stage that starts with every expert in VRAM captured only the zero-doorbell graphs above.  A prompt loan, a
    // shrink or a swap can take some of its experts out of VRAM while pipelined windows run (a prompt read beside them,
    // STRATA_PIPED_CONCURRENT), and those windows then need the doorbell graph, as run() takes (exec_nr_).  Nothing can
    // be captured once pipelined windows are in flight, so the doorbell variants are captured here too.
    if (all_resident_) {
        const bool off0 = ar_off_;
        ar_off_ = true;
        for (int sl = 0; sl < (select_long_on() ? 2 : 1); ++sl) {
            sel_long_ = sl;
            for (int T = 1; T <= max_t_; ++T)
                if (!capture(T, err)) {
                    ar_off_ = off0;
                    sel_long_ = 0;
                    return false;
                }
        }
        ar_off_ = off0;
    }
    sel_long_ = 0;
    if (!capture_commit(err)) return false;
    if ((ev_done_ == nullptr && cudaEventCreateWithFlags(&ev_done_, cudaEventDisableTiming) != cudaSuccess) ||
        (ev_commit_ == nullptr && cudaEventCreateWithFlags(&ev_commit_, cudaEventDisableTiming) != cudaSuccess)) {
        err = "verify: event create failed";
        return false;
    }
    if (prof_on_ && prof_pin_ == nullptr &&
        cudaHostAlloc((void**) &prof_pin_, prof_h_.size() * 8, cudaHostAllocDefault) != cudaSuccess) {
        prof_pin_ = nullptr;   // the pipelined windows go unprofiled
        cudaGetLastError();
    }
    pl_ple_rows_.assign((size_t) strata::kernels::kVerifyMaxT * strata::kernels::PLE_N_HEADS, 0u);
    return true;
}

// The host staging of a pipelined window: run()'s (stage_inputs), and its PLE rows from `ple_prev` with their pages
// prefetched (they are gathered into the mapped rows when layer 0 is served, as run() does).
void Verifier::pl_stage(int T, const int32_t* tokens, int64_t pos0, const int32_t ple_prev[2]) {
    using namespace strata::kernels;
    stage_inputs(T, tokens, pos0);
    staged_ = false;   // a later run() stages its own window
    SessionState& ss = *ss_;
    fl_ple_ = ss.ple.ready() && ple_stage();
    if (fl_ple_) {
        int32_t prev[2] = {ple_prev[0], ple_prev[1]};
        for (int t = 0; t < T; ++t) {
            ngram_rows(&tokens[t], prev, 1, ss.ple.consts, pl_ple_rows_.data() + t * PLE_N_HEADS);
            prev[0] = prev[1];
            prev[1] = tokens[t];
            ss.ple.table->prefetch_rows(pl_ple_rows_.data() + t * PLE_N_HEADS);
        }
    }
    pl_prev_[0] = ple_prev[0];
    pl_prev_[1] = ple_prev[1];
}

bool Verifier::prestage(int T, const int32_t* tokens, int64_t pos0, const int32_t ple_prev[2], std::string& err) {
    if (fl_active_) { err = "verify: a window is in flight on this verifier"; return false; }
    if (T < 1 || T > max_t_) { err = "verify: window size out of range"; return false; }
    if (pl_ple_rows_.empty()) { err = "verify: pipelined window not prepared (capture_all)"; return false; }
    const Clock::time_point t0 = Clock::now();
    pl_stage(T, tokens, pos0, ple_prev);
    pl_prestaged_ = true;
    ms_host += ms_since(t0);
    return true;
}

bool Verifier::pl_launch(int T, const int32_t* tokens, int64_t pos0, std::string& err) {
    const OnDevice on_device(device_);
    if (fl_active_) { err = "verify: a window is already in flight on this verifier"; return false; }
    if (released_.load()) { err = "verify: an earlier window never finished on the GPU (#267); restart the engine"; return false; }
    if (T < 1 || T > max_t_ || T > strata::kernels::kVerifyMaxT) { err = "verify: window size out of range"; return false; }
    SessionState& ss = *ss_;
    if (pos0 + T > ss.qsa_states[ss.qsa_primary()].max_cells) { err = "verify: the window runs past the context"; return false; }
    const int sl = select_long_on() && pos0 + T >= select_long_at() ? 1 : 0;   // the variant this window's context pays off with
    // The graph this window runs, chosen as run() chooses it: the zero-doorbell graph only while every expert of the
    // stage is in VRAM now, else the doorbell graph (a prompt loan, a shrink or a swap in flight).  service() serves the
    // window by the graph launched here (fl_ar_), not by what refresh_ar() says later.  Before this the pipelined path
    // always launched the zero-doorbell graph while service() followed ar_on(): with a loan in flight the host waited
    // for a doorbell that graph never rings ("verify: timed out at layer 0 ... the GPU finished", #267).
    // (exec_ is the zero-doorbell graph only on a stage that started with every expert in VRAM; elsewhere it is the
    // doorbell graph and exec_nr_ stays empty, so the choice follows ar_off_ as in run() and prelaunch().)
    refresh_ar();
    const bool ar = ar_on();
    cudaGraphExec_t exec_w = ar_off_ ? exec_nr_[sl][T] : exec_[sl][T];
    if (exec_w == nullptr || commit_exec_ == nullptr || ev_done_ == nullptr || pl_ple_rows_.empty()) {
        err = "verify: pipelined window not prepared (capture_all)";
        return false;
    }
    if (pre_launch_ && !pre_launch_(cs_, err)) return false;
    const Clock::time_point t0 = Clock::now();
    last_batch_ = false;
    split_logits_materialized_ = false;
    bp_state_.reset_materialized();
    bool staged = pl_prestaged_ && last_t_ == T && last_pos0_ == pos0;
    for (int t = 0; staged && t < T; ++t) staged = last_tokens_[t] == tokens[t];
    if (staged && ss.ple.ready() && ple_stage())
        staged = pl_prev_[0] == ss.ple_prev[0] && pl_prev_[1] == ss.ple_prev[1];
    pl_prestaged_ = false;
    if (!staged) pl_stage(T, tokens, pos0, ss.ple_prev);
    const int G = groups_[T] > 0 ? groups_[T] : 1;
    fl_T_ = T;
    fl_k_ = 0;
    fl_total_ = layer_ar_.active ? layer_ar_.step_count(G) : (le_ - lb_) * G;
    fl_prof_ = prof_on_ && G == 1 && prof_pin_ != nullptr;
    if (trace_h_ != nullptr) std::memset(trace_h_, 0, trace_n_ * 8);   // #649: this window's breadcrumbs only
    if ((ar_on() || layer_ar_.active) && h_plan_err_ != nullptr) *(volatile uint32_t*) h_plan_err_ = 0;
    std::atomic_thread_fence(std::memory_order_seq_cst);
    trace_ev("WINDOW (pipelined)", -1, -1, pos0 * 16 + T);
    ms_host += ms_since(t0);
    strata::dispatch::Stats::get().graph_launch(T, ar ? 0 : 1);
    const bool pl_pre_ple = strata::core::layer_ar_pre_gather_ple(layer_ar_, ar, fl_ple_);
    if ((peer_autonomous_ || pl_pre_ple) && fl_ple_) {
        if (!ss.ple.table->gather_batch(pl_ple_rows_.data(), (size_t) T, h_ple_, err)) return false;
        std::atomic_thread_fence(std::memory_order_seq_cst);
        strata_store_fence();
        fl_ple_ = false;
    }
    if (peer_ != nullptr && peer_->valid() && peer_autonomous_) {
        if (!peer_->launch_window(parity_, lb_, le_, T, (int) ss.k, 1, G)) {
            err = "verify: peer autonomous window launch failed";
            return false;
        }
    }
    fl_ar_ = ar;
    bp_state_.select_solo(/*is_tree=*/false, ar_off_, sl, T);
    const cudaError_t le = cudaGraphLaunch(exec_w, cs_);
    trace_ev("LAUNCHED", -1, -1, (int64_t) le);
    if (le != cudaSuccess) { if (peer_autonomous_) (void) release_gpu_waits(1000); err = std::string("verify: launch: ") + cudaGetErrorString(le); return false; }
    if (fl_prof_) cudaMemcpyAsync(prof_pin_, prof_, prof_h_.size() * 8, cudaMemcpyDeviceToHost, cs_);
    if (cudaEventRecord(ev_done_, cs_) != cudaSuccess) { err = "verify: event record failed"; return false; }
    (void) cudaStreamQuery(cs_);   // WDDM: submit now
    fl_active_ = true;
    fl_since_ms_ = fl_flush_ms_ = fl_launch_ms_ = now_ms();
    return true;
}

int Verifier::service(PoolMultiFn pool, void* user, std::string& err) {
    if (!fl_active_) return 1;
    if (fl_k_ >= fl_total_) return 1;
    // Nothing rang yet and neither the WDDM flush nor the timeout below is due: return before any CUDA call.  The
    // pipelined loop asks both stages' windows this millions of times a second while they wait on their doorbells,
    // and the device switch (OnDevice: cudaGetDevice and two cudaSetDevice) made that a few driver calls each time:
    // 919 million passes before the host stalled inside one of those cudaSetDevice calls with both stages waiting
    // on it (0.1.41, Windows, an RTX 3060 + RTX 5070 Ti split).  The same answer as the loop below gives.
    if (peer_autonomous_) {
        if (!fl_ple_ && *(volatile uint32_t*) h_seq_ < (uint32_t) fl_total_) {
            const double now = now_ms();
            if (now - fl_flush_ms_ <= 2.0 && now - fl_since_ms_ <= 20000.0) return 0;
        }
    } else if (!fl_ar_ && *(volatile uint32_t*) h_seq_ < (uint32_t) (fl_k_ + 1)) {
        const double now = now_ms();
        if (now - fl_flush_ms_ <= 2.0 && now - fl_since_ms_ <= 20000.0) return 0;
    }
    const OnDevice on_device(device_);
    const ModelGeometry& g = *g_;
    SessionState& ss = *ss_;
    const int T = fl_T_;
    // the PLE rows into the mapped staging (layer 1's pre() copies them once flag 1 is up), as run() does at k == 0
    auto gather_ple = [&]() -> bool {
        if (!fl_ple_) return true;
        const Clock::time_point tp = Clock::now();
        if (!ss.ple.table->gather_batch(pl_ple_rows_.data(), (size_t) T, h_ple_, err)) return false;
        std::atomic_thread_fence(std::memory_order_seq_cst);
        strata_store_fence();
        ms_host += ms_since(tp);
        return true;
    };
    if (fl_ar_) {   // the zero-doorbell graph never rings: it waits only for flag 1 (stage 0's PLE rows).
        // Per-window: with a loan in flight (ar_off_) the doorbell graph needs the per-layer service below.
        if (!gather_ple()) return -1;
        *(volatile uint32_t*) h_flag_ = 1;
        fl_k_ = fl_total_;
        progress_tick();
        return 1;
    }
    if (peer_autonomous_) {
        if (fl_k_ == 0 && !gather_ple()) return -1;
        if (*(volatile uint32_t*) h_seq_ < (uint32_t) fl_total_) {
            const double now = now_ms();
            if (now - fl_flush_ms_ > 2.0) {
                fl_flush_ms_ = now;
                (void) cudaStreamQuery(cs_);
            }
            if (now - fl_since_ms_ > 20000.0) {
                err = "verify: autonomous window timed out";
                return -1;
            }
            return 0;
        }
        fl_k_ = fl_total_;
        progress_tick();
        return 1;
    }
    const int G = groups_[T] > 0 ? groups_[T] : 1;
    const int gtb[2] = {0, (T + 1) / 2}, gte[2] = {G == 2 ? (T + 1) / 2 : T, T};
    while (fl_k_ < fl_total_) {
        const int64_t l = layer_ar_.active ? layer_ar_.layer_for_step(fl_k_, G) : (lb_ + fl_k_ / G);
        const uint32_t want = (uint32_t) (fl_k_ + 1);
        if (*(volatile uint32_t*) h_seq_ < want) {
            const double now = now_ms();
            if (now - fl_flush_ms_ > 2.0) {   // flush WDDM and notice a dead graph, as run() does
                fl_flush_ms_ = now;
                const cudaError_t q = cudaEventQuery(ev_done_);
                if (q != cudaErrorNotReady && *(volatile uint32_t*) h_seq_ < want) {
                    trace_ev("NEVER-RANG", fl_k_, l, (int64_t) q);
                    err = "verify: layer " + std::to_string(l) + " never rang (" +
                          (q == cudaSuccess ? std::string("graph finished") : std::string(cudaGetErrorString(q))) + ")";
                    return -1;
                }
                (void) cudaStreamQuery(cs_);
            }
            if (now - fl_since_ms_ > 20000.0) {   // #267: no spin kernel may outlive the engine
                trace_ev("TIMEOUT", fl_k_, l, 0);
                err = "verify: timed out at layer " + std::to_string(l) + released_note(release_gpu_waits(5000));
                return -1;
            }
            return 0;
        }
        const Clock::time_point b = Clock::now();
        ms_wait += now_ms() - fl_since_ms_;
        const int grp = (int) (fl_k_ % G);
        cur_layer_ = want - 1;
        set_plan_slot(grp);
        sink_.want_flag = (fl_k_ == 0 && fl_ple_) ? 0u : want;
        sink_.peer_signals_flag = false;
        const int tb = gtb[grp], n = gte[grp] - gtb[grp];
        progress_at("verify window (pipelined): the CPU experts of layer", l);
        if (pool != nullptr)
            pool(user, h_x_ + (size_t) tb * g.n_embd, h_ids_ + (size_t) tb * ss.k, n, ss.k,
                 h_ymiss_ + (size_t) tb * ss.k * g.n_embd, l);
        if (g_trace) trace_ev(*(volatile uint32_t*) h_flagA_ == want ? "SERVED" : "SERVED-NO-PLAN-YET", fl_k_, l,
                              (int64_t) ms_since(b));
        progress_tick();
        std::atomic_thread_fence(std::memory_order_seq_cst);
        strata_store_fence();
        if (!sink_.device_hits_only && *(volatile uint32_t*) h_flagA_ != want) {        // the pool did not publish a plan: an empty one
            sink_.counts[0] = 0;
            sink_.counts[1] = 0;
            sink_.counts[2] = 0;
            sink_.start[0] = 0;
            sink_.start2[0] = 0;
            std::atomic_thread_fence(std::memory_order_seq_cst);
            *(volatile uint32_t*) h_flagA_ = want;
            raise_flag_b_ordered(want);   // behind any copy still queued from an earlier layer
        }
        if (fl_k_ == 0 && !gather_ple()) return -1;
        if (!sink_.peer_signals_flag) *(volatile uint32_t*) h_flag_ = want;
        ++fl_k_;
        ms_pool += ms_since(b);
        fl_since_ms_ = fl_flush_ms_ = now_ms();
    }
    return 1;
}

bool Verifier::done(std::string& err) {
    if (!fl_active_ || fl_k_ < fl_total_) return false;
    const OnDevice on_device(device_);
    const cudaError_t q = cudaEventQuery(ev_done_);
    if (q == cudaErrorNotReady) {
        const double now = now_ms();
        if (now - fl_flush_ms_ > 2.0) { fl_flush_ms_ = now; (void) cudaStreamQuery(cs_); }
        if (now - fl_since_ms_ > 20000.0) {   // every layer served, and the graph still runs: #267 as above
            err = "verify: the window never finished" + released_note(release_gpu_waits(5000));
        }
        return false;
    }
    if (q != cudaSuccess) { err = std::string("verify: ") + cudaGetErrorString(q); return false; }
    if (copy_used_) {   // no host function of this window may raise flag B in the next one
        if (cudaStreamQuery(copy_) == cudaErrorNotReady) return false;
        copy_used_ = false;
    }
    return true;
}

bool Verifier::pl_finish(int32_t* out, std::string& err) {
    using namespace strata::kernels;
    const OnDevice on_device(device_);
    const ModelGeometry& g = *g_;
    fl_active_ = false;
    if (fl_prof_) accumulate_profile(prof_pin_);
    ++windows;
    trace_ev("DONE (pipelined)", -1, -1, (int64_t) (now_ms() - fl_launch_ms_));
    if ((ar_on() || layer_ar_.active) && h_plan_err_ != nullptr && *(volatile uint32_t*) h_plan_err_ != 0) {
        *(volatile uint32_t*) h_plan_err_ = 0;
        err = "verify: the resident plan met an expert that is not in VRAM (the residency table changed during the window)";
        return false;
    }
    if (le_ < g.n_layers) return true;   // an earlier stage: the hand-off is written
    const int T = fl_T_;
    const bool sampled = !sampling_.greedy && sampling_.temperature > 0.0f;
    if (head_sampling_ && (sampled || hist_d_ != nullptr || sampling_.logit_bias != nullptr)) {
        ensure_full_logits(T, false);   // run()'s host-side sampling, Philox(seed, pos0 + t)
        ensure_head_logits(T, false);
        SamplerParams sp = sampling_;
        sp.counter = (uint64_t) last_pos0_;
        sample_tokens(head_logits_, T, (int) n_vocab_, hist_d_, hist_len_, sp, m_out_, cs_);
        if (cudaStreamSynchronize(cs_) != cudaSuccess) {
            err = "verify: the head sampling failed";
            return false;
        }
    }
    if (out != nullptr)
        for (int t = 0; t < T; ++t) out[t] = ((volatile int32_t*) h_out_)[t];
    note_nonfinite(T, nullptr);
#if defined(STRATA_Q4_LITE) && !defined(STRATA_GPU_METAL)
    if (!check_null_expert_hits(T, last_pos0_, err)) return false;
#endif
    progress_beat();
    return true;
}

bool Verifier::pl_commit_async(int n_keep, std::string& err) {
    const OnDevice on_device(device_);
    if (n_keep < 1 || n_keep > last_t_) { err = "verify: commit count out of range"; return false; }
    if (commit_exec_ == nullptr || ev_commit_ == nullptr) { err = "verify: pipelined commit not prepared"; return false; }
    const Clock::time_point t0 = Clock::now();
    if (commit_live_) {   // its graph reads the words below when it starts: the previous one has (a window ago)
        cudaError_t q;
        while ((q = cudaEventQuery(ev_commit_)) == cudaErrorNotReady) strata_cpu_pause();
        if (q != cudaSuccess) { err = std::string("verify: commit: ") + cudaGetErrorString(q); return false; }
    }
    h_commit_[0] = n_keep;
    h_commit_[1] = n_keep - 1;
    for (int t = 0; t < max_t_; ++t) h_commit_[2 + t] = t < n_keep ? (int32_t) (last_pos0_ + t) : -1;
    std::atomic_thread_fence(std::memory_order_seq_cst);
    const cudaError_t le = cudaGraphLaunch(commit_exec_, cs_);
    if (le != cudaSuccess) { err = std::string("verify: commit launch: ") + cudaGetErrorString(le); return false; }
#if defined(STRATA_Q4_LITE)
    if (!rewind_qsa_prefix(*ss_, *g_, last_pos0_, last_t_, n_keep, cs_, err)) return false;
#endif
    if (cudaEventRecord(ev_commit_, cs_) != cudaSuccess) { err = "verify: event record failed"; return false; }
    (void) cudaStreamQuery(cs_);
    commit_live_ = true;
    if (ple_stage())
        for (int t = 0; t < n_keep; ++t) {
            ss_->ple_prev[0] = ss_->ple_prev[1];
            ss_->ple_prev[1] = last_tokens_[t];
        }
    ms_commit += ms_since(t0);
    return true;
}

void Verifier::absorb_stats(Verifier& o) {
    ms_wait += o.ms_wait; ms_pool += o.ms_pool; ms_host += o.ms_host; ms_commit += o.ms_commit;
    windows += o.windows;
    o.ms_wait = o.ms_pool = o.ms_host = o.ms_commit = 0;
    o.windows = 0;
    for (int k = 0; k < 2; ++k)
        for (int i = 0; i < kProfPer; ++i) { prof_sum_[k][i] += o.prof_sum_[k][i]; o.prof_sum_[k][i] = 0; }
    prof_windows_ += o.prof_windows_;
    o.prof_windows_ = 0;
}

}  // namespace strata::core
