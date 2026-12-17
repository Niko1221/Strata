// src/core/mtp.cpp - see include/strata/core/mtp.hpp.
#include "strata/artifact/pack_file.hpp"
#include "strata/core/mtp.hpp"
#include "strata/core/batch_wide_groups.hpp"
#include "strata/core/mtp_geometry_error.hpp"
#include "strata/core/mtp_head_rule.hpp"
#include "strata/core/mtp_indirect_contract.hpp"
#include "strata/core/pin_budget.hpp"
#include "strata/core/per_device_flag.hpp"
#include "strata/kernels/qsa_prompt_attn.hpp"
#include "strata/core/coupled_draft.hpp"
#include "strata/core/spec_prob.hpp"
#include "strata/spec/window_rule.hpp"
#include "strata/core/on_device.hpp"
#include "strata/core/progress.hpp"
#include "strata/core/dispatch_stats.hpp"
#include "strata/core/swarm_mtp.hpp"

#include "strata/core/native_head.hpp"
#include "strata/core/peer_experts.hpp"
#include "strata/core/mtp_slim.hpp"
#if defined(STRATA_HAVE_Q4S)
#include "strata/core/q4s_header.hpp"
#include "strata/artifact/strata_reader.hpp"
#include "strata/platform/memory.hpp"
#include "strata/kernels/bf16_gemv.hpp"
#include "strata/kernels/cpu/expert.hpp"
#include "strata/kernels/q4s_expert.hpp"
#else
#include "strata/platform/memory.hpp"
#include "strata/kernels/bf16_gemv.hpp"
#include "strata/kernels/cpu/expert.hpp"
#endif
#include "strata/kernels/elementwise.hpp"
#include "strata/kernels/fused_gr.hpp"
#include "strata/kernels/gr.hpp"
#include "strata/kernels/kv_q4.hpp"
#include "strata/kernels/kv_q8.hpp"
#include "strata/kernels/native_moe.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/native_qsa.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/native_rope.hpp"
#include "strata/kernels/native_router.hpp"
#include "strata/core/halo_q4.hpp"
#include "strata/core/kqp_parallel.hpp"
#include "strata/core/r9700_q4.hpp"
#include "strata/core/r9700_q4_draft.hpp"
#include "strata/kernels/dflash2.hpp"
#include "strata/kernels/tree_verify_kernels.hpp"
#include "strata/core/dispatch_stats.hpp"
#include "strata/core/q4_opt.hpp"
#include "strata/core/rdna23_opt.hpp"
#include "strata/kernels/qsa.hpp"
#include "strata/kernels/qsa_decode_attn.hpp"
#include "strata/kernels/quantize_act.hpp"
#include "strata/kernels/rope.hpp"
#include "strata/kernels/router_top10.hpp"
#include "strata/kernels/s2_expert_grouped.hpp"
#include "strata/kernels/sampler.hpp"
#include "strata/kernels/shared_expert.hpp"
#include "strata/kernels/verify_kernels.hpp"
#include "strata/kernels/ngram.hpp"
#include "strata/kernels/gfx_arch.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <fstream>
#include <sstream>
#include <vector>
#include "strata/platform/cpu_relax.hpp"

// --mtp-q4: the head rows' and projections' formats, dequantized and requantized at load: with the Strata quant layer (STRATA_OWN_CPU_QUANT) or, as
// before, with ggml-base
#if defined(STRATA_OWN_CPU_QUANT)
#include "strata/quant/act.hpp"
#include "strata/quant/dequant.hpp"
#define STRATA_MTP_Q4 1
#elif defined(STRATA_NATIVE_EXPERTS)
#include "ggml.h"
#define STRATA_MTP_Q4 1
#endif

#ifdef STRATA_MTP_Q4
namespace {
#if defined(STRATA_OWN_CPU_QUANT)
bool mtp_to_float(int type, const void* src, float* dst, int64_t n) {
    return strata::quant::dequant_row((strata::quant::Type) type, src, dst, n);
}
void mtp_quant_q4_0(const float* x, void* dst, int64_t n) { strata::quant::quantize_q4_0_ref(x, dst, n); }
#else
bool mtp_to_float(int type, const void* src, float* dst, int64_t n) {
    const auto* t = ggml_get_type_traits((ggml_type) type);
    if (t == nullptr || t->to_float == nullptr) return false;
    t->to_float(src, dst, n);
    return true;
}
void mtp_quant_q4_0(const float* x, void* dst, int64_t n) { ggml_quantize_chunk(GGML_TYPE_Q4_0, x, dst, 0, 1, n, nullptr); }
#endif
}  // namespace
#endif

#if defined(STRATA_GPU_METAL)
// The Metal backend's MTP drafter (metal/src/engine/window.cpp, beside the decode window it reads): load, prefill and
// draft hand over to it; bind has nothing to bind there.
namespace strata::metal_engine {
bool mtp_load(const std::string& rt_dir, int max_t, std::string& err);
void mtp_bind_state(strata::core::QsaState& st);
bool mtp_prefill(const int32_t* next_tokens, int64_t n, int64_t cell0, std::string& err);
bool mtp_draft(int T, const int32_t* tokens, int64_t p, int a, int max_steps, int32_t* drafts, float* probs, float min_p,
               int* n_drafts, std::string& err);
}  // namespace strata::metal_engine
#endif

namespace strata::core {
namespace {

constexpr float EPS = 1e-6f;

// #783 PR-i: STRATA_MTP_CATCHUP_ALL=1 catches the drafter's K/V up for the whole verified window, rejected rows included
bool mtp_catchup_all() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_MTP_CATCHUP_ALL");
        return v != nullptr && v[0] != '\0' && v[0] != '0';
    }();
    return on;
}
// STRATA_MTP_Q8_SM60=1 (opt-in, with STRATA_Q8_SM60=1): the drafter's own Q8_0 matrices (the draft head's subset,
// the projections) run on the Pascal GEMV too (the drafts differ in rounding only: the Pascal kernel sums in another
// order; the replies do not depend on the drafts)
bool mtp_q8_sm60() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_MTP_Q8_SM60");
        return v != nullptr && v[0] == '1';
    }();
    return on;
}
bool mtp_2tier_vocab_env() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_MTP_2TIER_VOCAB");
        return v != nullptr && v[0] != '\0' && std::strcmp(v, "0") != 0;
    }();
    return on;
}
#if !defined(STRATA_USE_HIP) && !defined(STRATA_GPU_METAL) && defined(CUDART_VERSION)
bool mtp_dual_stream_env() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_MTP_DUAL_STREAM");
        return v != nullptr && v[0] != '\0' && std::strcmp(v, "0") != 0;
    }();
    return on;
}
bool mtp_fast_prob_sample_env() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_MTP_FAST_PROB_SAMPLE");
        return v != nullptr && v[0] != '\0' && std::strcmp(v, "0") != 0;
    }();
    return on;
}
#if CUDART_VERSION >= 12040
bool mtp_cond_graph_env() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_MTP_COND_GRAPH");
        return v != nullptr && v[0] != '\0' && std::strcmp(v, "0") != 0;
    }();
    return on;
}
inline cudaError_t mtp_capture_deps(cudaStream_t s, cudaStreamCaptureStatus* st,
                                    const cudaGraphNode_t** deps, size_t* n) {
#if CUDART_VERSION >= 13000
    return cudaStreamGetCaptureInfo(s, st, nullptr, nullptr, deps, nullptr, n);
#else
    return cudaStreamGetCaptureInfo_v3(s, st, nullptr, nullptr, deps, nullptr, n);
#endif
}
#endif
#endif
constexpr int GGML_Q8_0 = 8;
constexpr int GGML_Q4_0 = 2;
using Clock = std::chrono::steady_clock;
double ms_since(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }

struct Bump {
    uint8_t* base = nullptr;
    uint64_t used = 0;
    template <typename T> T* take(uint64_t n) {
        T* p = base ? (T*) (base + used) : nullptr;
        used += (n * sizeof(T) + 255) & ~255ull;
        return p;
    }
};

bool mapped(size_t bytes, void** h, void** d) {
    if (strata::core::host_alloc_guarded(h, bytes, cudaHostAllocMapped | (peer_portable() ? cudaHostAllocPortable : 0)) != cudaSuccess) return false;
    std::memset(*h, 0, bytes);
    return cudaHostGetDevicePointer(d, *h, 0) == cudaSuccess;
}

strata::kernels::QsaShapes shapes_of(const ModelGeometry& g) { return qsa_shapes(g); }

bool read_file(const std::string& path, std::vector<uint8_t>& out, uint64_t max_bytes = 0) {
    // Loader fix (0.1.15+loaderfix.2): `ifstream::read` reaches the disk as 4095-byte reads on MSVC - the same
    // split `load_experts_ranges` had - so the drafter's 111 MiB dense blob paid 4 KiB per operation on a cold
    // start.  `fread` passes a request bigger than the stream buffer straight to `ReadFile()`.
    std::string err;
    const auto f = strata::PackFile::open(path, err);
    if (!f) { std::fprintf(stderr, "strata mtp: %s\n", err.c_str()); return false; }
    uint64_t n = f->size();
    if (max_bytes > 0 && n > max_bytes) n = max_bytes;
#if !defined(_WIN32)
    if (f->plain()) strata::platform::advise_willneed(fileno(f->plain()), 0, n);
#endif
    out.resize((size_t) n);
    return f->read_at(0, out.data(), n);
}

const char* mtp_ggml_type_name(int t) {
    switch (t) {
        case 2: return "Q4_0";
        case 3: return "Q4_1";
        case 6: return "Q5_0";
        case 7: return "Q5_1";
        case 8: return "Q8_0";
        case 12: return "Q4_K";
        case 13: return "Q5_K";
        case 14: return "Q6_K";
        case 16: return "IQ2_XXS";
        case 17: return "IQ2_XS";
        case 18: return "IQ3_XXS";
        case 20: return "IQ4_NL";
        case 21: return "IQ3_S";
        case 22: return "IQ2_S";
        case 23: return "IQ4_XS";
        case 29: return "IQ1_M";
        case 40: return "NVFP4";
        case 42: return "Q2_0";
        default: return "GGML";
    }
}

bool file_size_bytes(const std::string& path, uint64_t& out_bytes) { return strata::PackFile::size_of(path, out_bytes); }

}  // namespace

// kDrafterMib (base_mib) is calibrated for Flash-Next (512 S2 Q2_0 experts = 675 MiB + ~325 MiB dense/KV).
constexpr uint64_t kFlashNextS2Bytes = 512ull * 3ull * (2560ull * 640ull * 18ull / 64ull);

int64_t MtpDrafter::reserve_mib(const std::string& rt_dir, int64_t base_mib) {
    if (rt_dir.empty()) return base_mib;
    uint64_t exp_bytes = 0;
#if defined(STRATA_HAVE_Q4S)
    if (!file_size_bytes(rt_dir + "/experts.bin", exp_bytes)) {
        // format q4s (MTP.strata): no experts.bin on disk; check referenced strata_file if larger than S2 baseline
        if (std::ifstream em(rt_dir + "/experts.txt"); em) {
            std::string line, fmt, strata_file;
            while (std::getline(em, line)) {
                if (line.empty() || line[0] == '#') continue;
                std::istringstream is(line);
                std::string k;
                is >> k;
                if (k == "format") is >> fmt;
                else if (k == "strata_file") {
                    std::getline(is >> std::ws, strata_file);
                    while (!strata_file.empty() && (strata_file.back() == '\r' || strata_file.back() == ' ' || strata_file.back() == '\t'))
                        strata_file.pop_back();
                }
            }
            if (fmt != "q4s" || strata_file.empty() || !file_size_bytes(strata_file, exp_bytes)) return base_mib;
        } else {
            return base_mib;
        }
    }
#else
    if (!file_size_bytes(rt_dir + "/experts.bin", exp_bytes)) return base_mib;
#endif
    if (exp_bytes <= kFlashNextS2Bytes) return base_mib;
    const uint64_t extra_mib = ((exp_bytes - kFlashNextS2Bytes) + (1ull << 20) - 1ull) >> 20;
    return base_mib + (int64_t) extra_mib;
}

namespace { void flush_mtp_profile_and_timing(); }  // defined below with g_mp / g_dt

MtpDrafter::~MtpDrafter() {
    if (cs_) cudaStreamSynchronize(cs_);
    cs_busy_ = false;
    flush_mtp_profile_and_timing();
    for (auto& e : prefill_exec_) if (e) cudaGraphExecDestroy(e);
    for (auto& e : prefill_dev_exec_) if (e) cudaGraphExecDestroy(e);
    if (wide_.mem) cudaFree(wide_.mem);
    if (pf_dev_) cudaFree(pf_dev_);
    if (dense4_) cudaFree(dense4_);
    for (int tr = 0; tr < 2; ++tr) {
        for (auto& e : round_exec_[tr]) if (e) cudaGraphExecDestroy(e);
        for (auto& e : step_exec_[tr]) if (e) cudaGraphExecDestroy(e);
        for (auto& e : round_exec_c_[tr]) if (e) cudaGraphExecDestroy(e);
        for (auto& e : step_exec_c_[tr]) if (e) cudaGraphExecDestroy(e);
    }
    for (auto& kv : cond_exec_) if (kv.second) cudaGraphExecDestroy(kv.second);
    cond_exec_.clear();
    if (d_cum_) cudaFree(d_cum_);
    if (h_gate_) cudaFreeHost(h_gate_);
    for (auto& kv : bm_graphs_) if (kv.second) cudaGraphExecDestroy(kv.second);
    bm_graphs_.clear();
    bm_used_.clear();
    if (bm_arena_) cudaFree(bm_arena_);
    if (cparams_) cudaFree(cparams_);
    if (cring_) cudaFree(cring_);
    if (dinv_) cudaFree(dinv_);
    if (cscratch_) cudaFree(cscratch_);
    if (h_cparams_) cudaFreeHost(h_cparams_);
    if (h_chist_) cudaFreeHost(h_chist_);
    if (h_q_) cudaFreeHost(h_q_);
    if (cs_) cudaStreamDestroy(cs_);
    if (side_) cudaStreamDestroy(side_);
    if (sh_fork_) cudaEventDestroy(sh_fork_);
    if (sh_join_) cudaEventDestroy(sh_join_);
    if (owns_weights_ && dense_) {
        for (const auto& t : tensors_)   // the STRATA_MTP_Q8_SM60 registrations first (a no-op for the rest)
            if (t.kind == "q8_0") strata::kernels::native_q8_0_sm60_release(dense_ + t.off);
        cudaFree(dense_);
    }
    if (owns_weights_ && experts_) cudaFree(experts_);
    if (experts_host_) cudaFreeHost(experts_host_);   // the prompt room's host snapshot (the device copy never left)
    strata::core::qsa_kv_host_release(st_);
    st_.shared_kv.reset();
    kv_arena_.reset();
    if (state_arena_) cudaFree(state_arena_);
    if (owns_arena_ && arena_) cudaFree(arena_);
    if (owns_head_logits_ && head_logits_) cudaFree(head_logits_);
    if (owns_draft_head_ && dhead_) {
        strata::kernels::native_q6_k_unpack(dhead_);
        strata::kernels::native_q8_0_sm60_release(dhead_);
        cudaFree(dhead_);
    }
    if (owns_draft_head_ && dvocab_) cudaFree(dvocab_);
    if (ev_chain_) cudaEventDestroy(ev_chain_);
    for (cudaEvent_t e : ev_step_) if (e) cudaEventDestroy(e);
    if (top4_scratch_) cudaFree(top4_scratch_);
    if (d_qsa_sel_) cudaFree(d_qsa_sel_);
    void* hosts[] = {h_tok_, h_step_, h_pos_, h_row_, h_out_, h_prob_, h_top4_tok_, h_top4_prob_, h_force_, h_floor_, h_qsa_floor_,
                     h_bm_tok_, h_bm_step_, h_bm_pos_, h_bm_pos_kv_, h_bm_floor_, h_bm_out_, h_bm_prob_, h_bm_cascade_, h_bm_pools_, h_bm_R_src_};
    for (void* h : hosts) if (h) cudaFreeHost(h);
}

const float* MtpDrafter::f32(const char* name) const {
    for (const auto& t : tensors_) if (t.name == name && t.kind == "f32") return (const float*) (dense_ + t.off);
    return nullptr;
}
const uint16_t* MtpDrafter::bf16(const char* name) const {
    for (const auto& t : tensors_) if (t.name == name && t.kind == "bf16") return (const uint16_t*) (dense_ + t.off);
    return nullptr;
}
const void* MtpDrafter::q8(const char* name) const {
    for (const auto& t : tensors_) if (t.name == name && t.kind == "q8_0") return dense_ + t.off;
    return nullptr;
}
const void* MtpDrafter::wq(const char* name, int& type) const {
    if (dense4_ != nullptr)
        for (const auto& e : q4_off_)
            if (e.first == name) { type = GGML_Q4_0; return dense4_ + e.second; }
    type = GGML_Q8_0;
    return q8(name);
}

// --mtp-q4: every Q8_0 tensor of dense.bin as Q4_0 (ggml's reference quantizer), in one device buffer
bool MtpDrafter::make_q4_dense(const std::vector<uint8_t>& blob, std::string& err) {
#ifdef STRATA_MTP_Q4
    uint64_t total = 0;
    std::vector<std::pair<const Tensor*, uint64_t>> plan;
    for (const auto& t : tensors_) {
        if (t.kind != "q8_0" || t.cols % 32 != 0) continue;
        plan.push_back({&t, total});
        total += ((uint64_t) t.rows * (uint64_t) (t.cols / 32) * 18 + 255) & ~255ull;
    }
    std::vector<uint8_t> host((size_t) total);
    std::vector<float> row;
    for (const auto& [t, off] : plan) {
        row.resize((size_t) t->cols);
        const uint64_t in_row = (uint64_t) (t->cols / 32) * 34, out_row = (uint64_t) (t->cols / 32) * 18;
        for (int64_t r = 0; r < t->rows; ++r) {
            if (!mtp_to_float(GGML_Q8_0, blob.data() + t->off + (uint64_t) r * in_row, row.data(), t->cols)) { err = "mtp: --mtp-q4 cannot read a Q8_0 projection"; return false; }
            mtp_quant_q4_0(row.data(), host.data() + off + (uint64_t) r * out_row, t->cols);
        }
        q4_off_.push_back({t->name, off});
    }
    if (cudaMalloc((void**) &dense4_, (size_t) total) != cudaSuccess) { err = "mtp: the Q4_0 projections do not fit"; return false; }
    cudaMemcpy(dense4_, host.data(), (size_t) total, cudaMemcpyHostToDevice);
    vram_ += total;
    std::fprintf(stderr, "strata mtp: --mtp-q4: %zu projections as Q4_0 (%.1f MiB)\n", plan.size(), (double) total / 1048576.0);
    return true;
#else
    (void) blob;
    err = "mtp: --mtp-q4 needs a build with native experts (ggml)";
    return false;
#endif
}

// --mtp-q4: the draft head's subset rows as Q4_0 (dequantized from the main head's format)
bool MtpDrafter::make_q4_head(std::string& err) {
#ifdef STRATA_MTP_Q4
    const int64_t N = g_->n_embd;
    if (N % 32 != 0) { err = "mtp: --mtp-q4 cannot read the head's format"; return false; }
    const size_t in_row = head_->row_bytes(), out_row = (size_t) (N / 32) * 18;
    std::vector<uint8_t> src((size_t) n_dvocab_ * in_row), dst((size_t) n_dvocab_ * out_row);
    if (cudaMemcpy(src.data(), dhead_, src.size(), cudaMemcpyDeviceToHost) != cudaSuccess) { err = "mtp: reading the draft head"; return false; }
    std::vector<float> row((size_t) N);
    for (int64_t r = 0; r < n_dvocab_; ++r) {
        if (!mtp_to_float(head_->type(), src.data() + (size_t) r * in_row, row.data(), N)) { err = "mtp: --mtp-q4 cannot read the head's format"; return false; }
        mtp_quant_q4_0(row.data(), dst.data() + (size_t) r * out_row, N);
    }
    // the Q4_0 rows replace the subset in place (the buffer holds the wider of the two rows: bind, mtp_draft_head_row_cap)
    if (cudaMemcpy(dhead_, dst.data(), dst.size(), cudaMemcpyHostToDevice) != cudaSuccess) { err = "mtp: writing the draft head"; return false; }
    dhead_type_ = GGML_Q4_0;
    std::fprintf(stderr, "strata mtp: --mtp-q4: draft head over %lld tokens as Q4_0 (%.1f MiB read per step, was %.1f)\n",
                 (long long) n_dvocab_, (double) dst.size() / 1048576.0, (double) src.size() / 1048576.0);
    return true;
#else
    err = "mtp: --mtp-q4 needs a build with native experts (ggml)";
    return false;
#endif
}

bool MtpDrafter::load(const std::string& rt_dir, const ModelGeometry& g, SessionState& ss, int max_t, std::string& err,
                      int64_t window, const MtpDrafter* shared, bool skip_kv) {
#if defined(STRATA_GPU_METAL)
    (void) window; (void) shared; (void) skip_kv;
    g_ = &g;
    ss_ = &ss;
    max_t_ = max_t;
    if (!strata::metal_engine::mtp_load(rt_dir, max_t, err)) return false;
    strata::metal_engine::mtp_bind_state(st_);   // the parked conversation's draft K/V is the window's own buffers
    return true;
#endif
    cudaGetDevice(&device_);   // a layer split's last stage on another GPU: the drafter lives there
    g_ = &g;
    ss_ = &ss;
    if (ple_ss_ == nullptr) ple_ss_ = &ss;
    max_t_ = max_t;
    rt_dir_ = rt_dir;
    // (the draft layer's kernels - the resident grouping, the grouped experts, the fused reads - are built for the narrow window)
    const int max_t_lim = strata::core::kqp_parallel_or_amd_batch()
                              ? strata::kernels::kQsaAttnMaxSlots
                              : strata::kernels::kVerifyNarrowT;
    if (max_t < 1 || max_t > max_t_lim) { err = "mtp: max_t out of range"; return false; }
    bm_work_t_ = strata::core::mtp_indirect::resolve_work_t(
        max_t, bm_req_cap_, shared != nullptr, (int) strata::kernels::kVerifyMaxT);
    if (shared != nullptr) {
        if (shared->device_ != device_ || shared->g_ != &g || shared->dense_ == nullptr ||
            shared->experts_ == nullptr || shared->rt_dir_ != rt_dir) {
            err = "mtp: incompatible shared weights";
            return false;
        }
        dense_ = shared->dense_;
        experts_ = shared->experts_;
        native_experts_ = shared->native_experts_;
#if defined(STRATA_HAVE_Q4S)
        q4s_experts_ = shared->q4s_experts_;
#endif
        expert_layout_ = shared->expert_layout_;
        expert_blob_bytes_ = shared->expert_blob_bytes_;
        tensors_ = shared->tensors_;
        owns_weights_ = false;
        owns_draft_head_ = false;
    }
    // Loader fix (0.1.15+loaderfix.2): the two reads below are the whole “drafter files” cost; reporting
    // them apart from the rest of the stage is what makes the next regression visible.
    const auto t_files = std::chrono::steady_clock::now();
    // ---- the index and the dense weights
    if (shared == nullptr) {
        std::ifstream idx(rt_dir + "/dense.txt");
        if (!idx) { err = "mtp: cannot open " + rt_dir + "/dense.txt (run tools/mtp_rt.py)"; return false; }
        std::string line;
        while (std::getline(idx, line)) {
            if (line.empty()) continue;
            std::istringstream is(line);
            Tensor t;
            is >> t.name >> t.kind >> t.rows >> t.cols >> t.off >> t.bytes;
            if (!is) { err = "mtp: malformed dense.txt line: " + line; return false; }
            tensors_.push_back(t);
        }
        uint64_t dense_trim = 0;
        if (strata::core::halo_q4_active()) {
            // MtpDrafter reads token_embd.weight and output.weight from the main model's WeightTable/NativeHead,
            // never from dense.bin: skip any unused tail copies to save ~1,037 MiB of VRAM/MALL and load time.
            uint64_t used_end = 0;
            bool has_unused_tail = false;
            for (const auto& t : tensors_) {
                if (t.name != "token_embd.weight" && t.name != "output.weight")
                    used_end = std::max<uint64_t>(used_end, t.off + t.bytes);
            }
            if (used_end > 0) {
                for (const auto& t : tensors_) {
                    if ((t.name == "token_embd.weight" || t.name == "output.weight") && t.off >= used_end)
                        has_unused_tail = true;
                }
                if (has_unused_tail) {
                    dense_trim = used_end;
                    tensors_.erase(std::remove_if(tensors_.begin(), tensors_.end(),
                                                  [used_end](const Tensor& t) {
                                                      return (t.name == "token_embd.weight" || t.name == "output.weight") &&
                                                             t.off >= used_end;
                                                  }),
                                   tensors_.end());
                }
            }
        }
        std::vector<uint8_t> blob;
        if (!read_file(rt_dir + "/dense.bin", blob, dense_trim)) { err = "mtp: cannot read dense.bin"; return false; }
        const cudaError_t alloc = cudaMalloc((void**) &dense_, blob.size());
        if (alloc != cudaSuccess) {
            size_t free_bytes = 0, total_bytes = 0;
            const cudaError_t info = cudaMemGetInfo(&free_bytes, &total_bytes);
            err = "mtp: dense weights allocation failed (" + std::string(cudaGetErrorString(alloc)) +
                  "), requested " + std::to_string(blob.size() >> 20) + " MiB, CUDA0 free " +
                  (info == cudaSuccess ? std::to_string(free_bytes >> 20) + " MiB" : "unknown");
            return false;
        }
        cudaMemcpy(dense_, blob.data(), blob.size(), cudaMemcpyHostToDevice);
        vram_ += blob.size();
        if (q4_ && !make_q4_dense(blob, err)) return false;
    }
#if defined(STRATA_HAVE_Q4S)
    // ---- the routed experts, one blob each (legacy S2 Q2_0 unless rt_dir/experts.txt declares native GGUF or q4s .strata)
    if (shared == nullptr) {
        native_experts_ = false;
        q4s_experts_ = false;
        expert_layout_ = strata::kernels::NativeExpertLayout{};
        expert_blob_bytes_ = strata::kernels::cpu::BLOB;
        std::string strata_file;
#else
    // ---- the 512 routed experts, one blob each (legacy S2 Q2_0 unless rt_dir/experts.txt declares native GGUF)
    if (shared == nullptr) {
        native_experts_ = false;
        expert_layout_ = strata::kernels::NativeExpertLayout{};
        expert_blob_bytes_ = strata::kernels::cpu::BLOB;
#endif
        if (std::ifstream em(rt_dir + "/experts.txt"); em) {
            std::string fmt;
            int gu_type = -1, d_type = -1;
            int64_t f_ne = 0, f_embd = 0, f_ff = 0;
            uint64_t f_blob = 0;
            std::string line;
            while (std::getline(em, line)) {
                if (line.empty() || line[0] == '#') continue;
                std::istringstream is(line);
                std::string k;
                is >> k;
                if (k == "format") is >> fmt;
                else if (k == "gu_type") is >> gu_type;
                else if (k == "d_type") is >> d_type;
                else if (k == "n_expert") is >> f_ne;
                else if (k == "n_embd") is >> f_embd;
                else if (k == "n_ff") is >> f_ff;
                else if (k == "blob_bytes") is >> f_blob;
#if defined(STRATA_HAVE_Q4S)
                else if (k == "strata_file") {
                    std::getline(is >> std::ws, strata_file);
                    while (!strata_file.empty() &&
                           (strata_file.back() == '\r' || strata_file.back() == ' ' || strata_file.back() == '\t'))
                        strata_file.pop_back();
                }
            }
            if (fmt == "q4s") {
                if ((f_ne > 0 && f_ne != g.n_expert) || (f_embd > 0 && f_embd != g.n_embd) || (f_ff > 0 && f_ff != g.n_ff)) {
                    err = "mtp: experts.txt geometry does not match the model";
                    return false;
                }
                if (g.n_embd <= 0 || g.n_ff <= 0 || (g.n_embd % 256) != 0 || (g.n_ff % 128) != 0) {
                    err = "mtp: Q4S experts require n_embd % 256 == 0 and n_ff % 128 == 0";
                    return false;
                }
                if (strata_file.empty()) {
                    err = "mtp: experts.txt format q4s requires strata_file";
                    return false;
                }
                q4s_experts_ = true;
            } else if (fmt == "native") {
#else
            }
            if (fmt == "native") {
#endif
                if ((f_ne > 0 && f_ne != g.n_expert) || (f_embd > 0 && f_embd != g.n_embd) || (f_ff > 0 && f_ff != g.n_ff)) {
                    err = "mtp: experts.txt geometry does not match the model (sidecar " +
                          mtp_geometry_text(f_ne, f_embd, f_ff) + "; model " +
                          mtp_geometry_text(g.n_expert, g.n_embd, g.n_ff) + ")";
                    return false;
                }
                if (!strata::kernels::native_expert_supported(gu_type, d_type, g.n_embd, g.n_ff)) {
                    err = "mtp: unsupported native expert format (gu_type=" + std::to_string(gu_type) +
                          ", d_type=" + std::to_string(d_type) + ")";
                    return false;
                }
                expert_layout_ = strata::kernels::native_expert_layout(gu_type, d_type, g.n_embd, g.n_ff);
                if (f_blob > 0 && f_blob != expert_layout_.bytes) {
                    err = "mtp: experts.txt blob_bytes (" + std::to_string(f_blob) + ") does not match layout (" +
                          std::to_string(expert_layout_.bytes) + ")";
                    return false;
                }
                native_experts_ = true;
                expert_blob_bytes_ = expert_layout_.bytes;
            } else if (!fmt.empty() && fmt != "s2") {
                err = "mtp: unknown experts.txt format: " + fmt;
                return false;
            }
        }
#if defined(STRATA_HAVE_Q4S)
        if (q4s_experts_) {
            strata::artifact::StrataFileReader sr;
            std::string serr;
            if (!sr.open(strata_file, serr)) {
                // Allow relative strata_file paths resolved against rt_dir
                if (!sr.open(rt_dir + "/" + strata_file, serr)) {
                    err = "mtp: cannot open Q4S MTP.strata (" + strata_file + "): " + serr;
                    return false;
                }
            }
            if (sr.header().layout != strata::artifact::StrataLayout::Page16K) {
                err = "mtp: Q4S MTP.strata must use 16 KiB layout";
                return false;
            }
            const auto& dir = sr.expert_directory();
            if ((int64_t) dir.size() != g.n_expert) {
                err = "mtp: MTP.strata Section 3 has " + std::to_string(dir.size()) + " experts, expected " +
                      std::to_string(g.n_expert);
                return false;
            }
            constexpr uint32_t kSkSbBytes[9] = {0, 58, 70, 102, 134, 166, 198, 70, 262};
            const uint64_t sec4_bytes = sr.header().sections[4].byte_length;
            uint64_t max_body = 0;
            for (int64_t e = 0; e < g.n_expert; ++e) {
                const auto& en = dir[(size_t) e];
                if (en.expert_id != (uint16_t) e ||
                    en.gu_code_id < 1 || en.gu_code_id > 8 || en.dn_code_id < 1 || en.dn_code_id > 8) {
                    err = "mtp: MTP.strata expert " + std::to_string(e) + " has invalid directory metadata";
                    return false;
                }
                const uint64_t gu_b = (uint64_t) (2 * g.n_ff) * (uint64_t) g.n_embd / 256ull * kSkSbBytes[en.gu_code_id];
                const uint64_t dn_b = (uint64_t) g.n_embd * (uint64_t) g.n_ff / 256ull * kSkSbBytes[en.dn_code_id];
                if ((uint64_t) en.dn_offset < gu_b || (uint64_t) en.dn_offset + dn_b > (uint64_t) en.body_bytes ||
                    en.body_offset + (uint64_t) en.body_bytes > sec4_bytes) {
                    err = "mtp: MTP.strata expert " + std::to_string(e) + " has out-of-range slab offsets";
                    return false;
                }
                max_body = std::max<uint64_t>(max_body, (uint64_t) en.body_bytes);
            }
            // Uniform 256-B aligned slot stride so moe_group_resident(ids_, ..., experts_, expert_blob_bytes_, ...) works verbatim.
            expert_blob_bytes_ = (kQ4sHeaderBytes + max_body + 255ull) & ~255ull;
            const uint64_t total_bytes = (uint64_t) g.n_expert * expert_blob_bytes_;
            if (cudaMalloc((void**) &experts_, total_bytes) != cudaSuccess) {
                err = "mtp: Q4S MTP experts (" + std::to_string(total_bytes >> 20) + " MiB) do not fit in VRAM";
                return false;
            }
            std::vector<uint8_t> slot_buf((size_t) expert_blob_bytes_, 0);
            std::vector<uint8_t> body;
            for (int64_t e = 0; e < g.n_expert; ++e) {
                const auto& en = dir[(size_t) e];
                if (!sr.read_expert_body((size_t) e, body, serr)) {
                    err = "mtp: MTP.strata read expert " + std::to_string(e) + " failed: " + serr;
                    return false;
                }
                const uint64_t gu_b = (uint64_t) (2 * g.n_ff) * (uint64_t) g.n_embd / 256ull * kSkSbBytes[en.gu_code_id];
                const bool has_sxd = ((uint64_t) en.dn_offset == (uint64_t) (2 * g.n_ff) + gu_b);
                const Q4sBlobHeader hdr = make_q4s_blob_header(
                    en.gu_code_id, en.dn_code_id, en.dn_offset, en.body_bytes,
                    has_sxd ? 0 : -1, has_sxd ? (uint32_t) (2 * g.n_ff) : 0u,
                    0u, (uint32_t) e);
                std::memcpy(slot_buf.data(), &hdr, sizeof(hdr));
                std::memcpy(slot_buf.data() + kQ4sHeaderBytes, body.data(), body.size());
                const size_t used = kQ4sHeaderBytes + body.size();
                if (used < slot_buf.size()) std::memset(slot_buf.data() + used, 0, slot_buf.size() - used);
                if (cudaMemcpy(experts_ + (size_t) e * (size_t) expert_blob_bytes_, slot_buf.data(),
                               slot_buf.size(), cudaMemcpyHostToDevice) != cudaSuccess) {
                    err = "mtp: Q4S MTP expert upload failed";
                    return false;
                }
            }
            vram_ += total_bytes;
        } else {
            const uint64_t bytes = (uint64_t) g.n_expert * expert_blob_bytes_;
            uint64_t actual_bytes = 0;
            if (!file_size_bytes(rt_dir + "/experts.bin", actual_bytes)) { err = "mtp: cannot open experts.bin"; return false; }
            if (actual_bytes != bytes) {
                err = "mtp: experts.bin size mismatch (got " + std::to_string(actual_bytes) + " B, expected " +
                      std::to_string(bytes) + " B" + (native_experts_ ? "" : "; missing experts.txt?") + ")";
                return false;
            }
            // Loader fix (0.1.15+loaderfix.2): each 64 MiB read below reached the disk as ~16k 4095-byte reads under
            // MSVC's `basic_filebuf::xsgetn`, which is what made 675 MiB of drafter experts take minutes.
            const auto f = strata::PackFile::open(rt_dir + "/experts.bin", err);
            if (!f) { err = "mtp: " + err; return false; }
            if (cudaMalloc((void**) &experts_, bytes) != cudaSuccess) { err = "mtp: the 512 experts do not fit in VRAM"; return false; }
#if !defined(_WIN32)
            if (f->plain()) strata::platform::advise_willneed(fileno(f->plain()), 0, bytes);
#endif
            std::vector<uint8_t> chunk(64u << 20);
            for (uint64_t off = 0; off < bytes;) {
                const uint64_t n = std::min<uint64_t>(chunk.size(), bytes - off);
                if (!f->read_at(off, chunk.data(), n)) { err = "mtp: experts.bin is truncated"; return false; }
                cudaMemcpy(experts_ + off, chunk.data(), n, cudaMemcpyHostToDevice);
                off += n;
            }
            vram_ += bytes;
        }
    }
    // Pre-capture warmup: upload Q4S E8P / S1.5 device tables before any MTP CUDA/HIP graph capture begins.
    if (q4s_experts_ && !strata::kernels::q4s_init(device_)) {
        err = "mtp: Q4S device table initialization failed";
        return false;
#else
        const uint64_t bytes = (uint64_t) g.n_expert * expert_blob_bytes_;
        uint64_t actual_bytes = 0;
        if (!file_size_bytes(rt_dir + "/experts.bin", actual_bytes)) { err = "mtp: cannot open experts.bin"; return false; }
        if (actual_bytes != bytes) {
            err = "mtp: experts.bin size mismatch (got " + std::to_string(actual_bytes) + " B, expected " +
                  std::to_string(bytes) + " B" + (native_experts_ ? "" : "; missing experts.txt?") + ")";
            return false;
        }
        // Loader fix (0.1.15+loaderfix.2): each 64 MiB read below reached the disk as ~16k 4095-byte reads under
        // MSVC's `basic_filebuf::xsgetn`, which is what made 675 MiB of drafter experts take minutes.
        const auto f = strata::PackFile::open(rt_dir + "/experts.bin", err);
        if (!f) { err = "mtp: " + err; return false; }
        if (cudaMalloc((void**) &experts_, bytes) != cudaSuccess) { err = "mtp: the 512 experts do not fit in VRAM"; return false; }
#if !defined(_WIN32)
        if (f->plain()) strata::platform::advise_willneed(fileno(f->plain()), 0, bytes);
#endif
        std::vector<uint8_t> chunk(64u << 20);
        for (uint64_t off = 0; off < bytes;) {
            const uint64_t n = std::min<uint64_t>(chunk.size(), bytes - off);
            if (!f->read_at(off, chunk.data(), n)) { err = "mtp: experts.bin is truncated"; return false; }
            cudaMemcpy(experts_ + off, chunk.data(), n, cudaMemcpyHostToDevice);
            off += n;
        }
        vram_ += bytes;
#endif
    }
    const char* required[] = {"fc_embedding.weight", "fc_hidden.weight", "self_attn.q_proj.weight", "self_attn.k_proj.weight",
                              "self_attn.v_proj.weight", "self_attn.o_proj.weight", "mlp.shared_expert.gate_proj.weight",
                              "mlp.shared_expert.up_proj.weight", "mlp.shared_expert.down_proj.weight"};
    for (const char* n : required) if (!q8(n)) { err = std::string("mtp: ") + n + " is missing (q8_0)"; return false; }
    // STRATA_MTP_Q8_SM60=1: the projections on the Pascal GEMV (--batch's shared drafters read the same pointers), as
    // packed copies like the main model's: the prompt path's draft_kv reads four of them in the GGUF layout (MMQ);
    // --mtp-q4 reads its Q4_0 copies instead
    if (shared == nullptr && dense4_ == nullptr && mtp_q8_sm60()) {
        int packed = 0;
        uint64_t packed_bytes = 0;
        for (const char* n : required)
            for (const auto& t : tensors_)
                if (t.name == n && t.kind == "q8_0" &&
                    strata::kernels::native_q8_0_sm60_pack_quiet(dense_ + t.off, (int) t.cols, (int) t.rows,
                                                                 ("MTP " + t.name).c_str())) {
                    ++packed;
                    packed_bytes += t.bytes;   // a copy is the same 34 bytes per 32 values
                }
        vram_ += packed_bytes;
        if (packed > 0)
            std::fprintf(stderr, "strata mtp: %d of %zu projections on the Pascal Q8_0 GEMV (STRATA_MTP_Q8_SM60=1, %.1f "
                                 "MiB more VRAM)\n", packed, sizeof(required) / sizeof(required[0]),
                         (double) packed_bytes / 1048576.0);
    }

    // ---- the layer's own K/V (dense attention: no indexer state is read)
    const strata::kernels::QsaShapes s = shapes_of(g);
    const int64_t max_cells = ss.qsa_states[ss.qsa_primary()].max_cells;
    // KV streaming: the drafter only reads its last `window` cells, so with streaming on its K/V is a ring of the
    // window (plus the cells a round writes ahead of its queries) over a host copy, refilled on a resume. The host copy
    // is pinned after the expert arena has pinned what it could: if it does not fit, the K/V stays whole in VRAM.
    if (strata::core::halo_q4_fast() && window <= 0 && max_cells > 4096) window = 4096;
    const bool slim = strata::core::mtp_slim_enabled();
    int64_t ring = strata::core::mtp_slim_ring_arg(slim, window, max_cells, max_t);
    // K8V4 never applies to the drafter: its own attention paths (below, and verify.cpp) handle whole formats
    // only, whatever ring shape it takes (0, a window, or the -1 fully-resident fallback).
    const bool kv_hybrid_was = qsa_kv_hybrid();
    const bool kv_int8_was = qsa_kv_int8();
    qsa_set_kv_hybrid(false);
    if (kv_hybrid_was) qsa_set_kv_int8(true);   // the drafter under --kv k8v4: plain INT8
    if (shared != nullptr && shared->kv_arena_ != nullptr) {
        kv_arena_ = shared->kv_arena_;
    } else if (shared == nullptr && shared_kv_cells_ > 0) {
        std::string aerr;
        auto a = shared_kv_create_arena(g, 1, 0, shared_kv_cells_,
                                        qsa_kv_format_configured(), qsa_kv_rot_configured(), device_, aerr,
                                        /*enable_idx_pool=*/!slim);
        if (a) {
            kv_arena_ = std::move(a);
            vram_ += kv_arena_->device_bytes;
            std::fprintf(stderr, "strata mtp: STRATA_MTP_PREFIX_CASCADE=1 active (shared 1-layer KV pool %.1f MiB, "
                                 "%lld cells, cascade attention enabled)\n",
                         (double) kv_arena_->device_bytes / 1048576.0,
                         (long long) (kv_arena_->total_pages * kv_arena_->page_size));
        } else {
            std::fprintf(stderr, "strata mtp: WARNING: STRATA_MTP_PREFIX_CASCADE=1 shared KV pool disabled (%s); "
                                 "falling back to private K/V\n", aerr.c_str());
        }
    }
    kv_skipped_ = skip_kv && shared == nullptr;
    if (kv_skipped_) {
        // STRATA_BATCH_DIRECT_SLOT=1: shared weight-owner & fused batch drafter only; slot drafters own per-slot K/V.
        // Populate format/context metadata on st_ so can_draft_slots() validates compatibility without allocating VRAM.
        st_ = QsaState{};
        st_.storage=qsa_storage_format();
        st_.kv_int8 = qsa_kv_int8() && !qsa_kv_q4();
        st_.kv_q4 = qsa_kv_q4();
        st_.kv_hybrid = false;
        st_.kv_rot = st_.kv_q4 || (st_.kv_int8 && qsa_kv_int8_rotate());
        st_.kv_mode = 0;
        st_.max_cells = max_cells;
        st_.cos_tab = ss.qsa_states[ss.qsa_primary()].cos_tab;
        st_.sin_tab = ss.qsa_states[ss.qsa_primary()].sin_tab;
        st_.owns_rope = false;
        state_arena_ = nullptr;
        qsa_set_kv_int8(kv_int8_was);
        qsa_set_kv_hybrid(kv_hybrid_was);
    } else {
        uint64_t sb = 0;
        const bool vram_ring_slot = (shared != nullptr && kv_only_slot_ && window > 0 && window < max_cells);
        if (vram_ring_slot) {
            // Pure VRAM-only modulo sliding ring (~0.9 MiB/slot for 512 cells, 0 B pinned host RAM):
            // allocate only ring_cells physical KV pages and map all full_pages modulo st_.n_slots.
            const int64_t ring_cells = ((window + 4 * 4 + 63) / 64) * 64;
            const int64_t full_pages = (max_cells + s.page_size - 1) / s.page_size;
            const uint64_t base_sb = qsa_state_bytes(g, ring_cells, false, -1);
            const uint64_t pt_off = (base_sb + 15ull) & ~15ull;
            sb = pt_off + (uint64_t) full_pages * sizeof(int32_t) + 64ull;
            if (cudaMalloc(&state_arena_, sb) != cudaSuccess) {
                qsa_set_kv_int8(kv_int8_was);
                qsa_set_kv_hybrid(kv_hybrid_was);
                err = "mtp: the ring K/V state does not fit";
                return false;
            }
            if (qsa_state_init(g, ring_cells, state_arena_, st_, &ss.qsa_states[ss.qsa_primary()], -1) == 0) {
                cudaFree(state_arena_);
                state_arena_ = nullptr;
                qsa_set_kv_int8(kv_int8_was);
                qsa_set_kv_hybrid(kv_hybrid_was);
                err = "mtp: ring state init failed";
                return false;
            }
            st_.page_table = (int32_t*) ((uint8_t*) state_arena_ + pt_off);
            st_.n_pages = full_pages;
            st_.max_cells = max_cells;
            st_.map.page_table = st_.page_table;
            st_.map.n_blocks = full_pages;
            strata::kernels::kv_ring_table(st_.page_table, full_pages, st_.n_slots, nullptr);
        } else if (kv_arena_ != nullptr) {
            ring = strata::core::mtp_slim_ring_fallback_arg(slim);   // force kv_mode=0 (2 dummy idx_pooled rows when slim)
            sb = qsa_state_bytes(g, max_cells, false, ring, /*external_kv_pool=*/true,
                                 /*with_page_table=*/true, /*external_idx_pool=*/kv_arena_->idx_pooled_enabled);
            if (cudaMalloc(&state_arena_, sb) != cudaSuccess) {
                qsa_set_kv_int8(kv_int8_was);
                qsa_set_kv_hybrid(kv_hybrid_was);
                err = "mtp: the shared K/V page table does not fit";
                return false;
            }
            std::shared_ptr<SharedKvBinding> mtp_bind;
            if (qsa_state_init(g, max_cells, state_arena_, st_, &ss.qsa_states[ss.qsa_primary()], ring,
                               kv_arena_, &mtp_bind, 0) == 0) {
                qsa_set_kv_int8(kv_int8_was);
                qsa_set_kv_hybrid(kv_hybrid_was);
                err = "mtp: shared K/V state init failed";
                return false;
            }
        } else {
            sb = qsa_state_bytes(g, max_cells, false, ring);
            if (cudaMalloc(&state_arena_, sb) != cudaSuccess) {
                qsa_set_kv_int8(kv_int8_was);
                qsa_set_kv_hybrid(kv_hybrid_was);
                err = "mtp: the K/V state does not fit";
                return false;
            }
            if (qsa_state_init(g, max_cells, state_arena_, st_, &ss.qsa_states[ss.qsa_primary()], ring) == 0) {
                if (st_.kv_mode == 0) {
                    qsa_set_kv_int8(kv_int8_was);
                    qsa_set_kv_hybrid(kv_hybrid_was);
                    err = "mtp: state init failed";
                    return false;
                }
                std::fprintf(stderr, "strata mtp: no pinned RAM left for the draft layer's K/V copy; keeping it in VRAM\n");
                cudaGetLastError();
                cudaFree(state_arena_);
                state_arena_ = nullptr;
                st_ = QsaState{};
                ring = strata::core::mtp_slim_ring_fallback_arg(slim);   // fully resident (still no indexer when slim)
                sb = qsa_state_bytes(g, max_cells, false, ring);
                if (cudaMalloc(&state_arena_, sb) != cudaSuccess) {
                    qsa_set_kv_int8(kv_int8_was);
                    qsa_set_kv_hybrid(kv_hybrid_was);
                    err = "mtp: the K/V state does not fit";
                    return false;
                }
                if (qsa_state_init(g, max_cells, state_arena_, st_, &ss.qsa_states[ss.qsa_primary()], ring) == 0) {
                    qsa_set_kv_int8(kv_int8_was);
                    qsa_set_kv_hybrid(kv_hybrid_was);
                    err = "mtp: state init failed";
                    return false;
                }
            }
        }
        qsa_set_kv_int8(kv_int8_was);
        qsa_set_kv_hybrid(kv_hybrid_was);
        qsa_state_zero(st_, g, nullptr);
        cudaDeviceSynchronize();
        vram_ += sb;
    }

    // ---- buffers
    window_ = (window > 0 && window < max_cells) ? window : 0;
    if (floor_on_ && !mapped(64, (void**) &h_floor_, (void**) &m_floor_)) { err = "mtp: the window floor does not fit"; return false; }
    cap_ = (((window_ > 0 ? window_ : max_cells) + 63) / 64) * 64;
    if (shared != nullptr && kv_only_slot_) {
        attn_scratch_floats_ = (int64_t) strata::kernels::qsa_decode_attn_scratch_floats(cap_, s);
        return true;
    }
    attn_scratch_floats_ = (int64_t) strata::kernels::qsa_decode_attn_scratch_floats(cap_, s);
    const uint64_t T = (uint64_t) max_t, W = (uint64_t) bm_work_t_, N = (uint64_t) g.n_embd, HC = (uint64_t) g.hc, K = (uint64_t) ss.k;
    const uint64_t NH = (uint64_t) g.n_head, HD = (uint64_t) g.head_dim, NKV = (uint64_t) g.n_head_kv;
    const uint64_t R2 = 2 * T;   // step/pos rows: T catch-up rows + up to T-2 chain steps
    bool ok = mapped(T * 4 + 64, (void**) &h_tok_, (void**) &m_tok_) &&
              mapped(R2 * 4 * 4 + 64, (void**) &h_step_, (void**) &m_step_) &&
              mapped(R2 * NH * 4 + 64, (void**) &h_pos_, (void**) &m_pos_) &&
              mapped(64, (void**) &h_row_, (void**) &m_row_) &&
              mapped(T * 4 + 64, (void**) &h_out_, (void**) &m_out_) &&
              mapped(T * 4 + 64, (void**) &h_prob_, (void**) &m_prob_) &&
              mapped(kTop4MaxSteps * 4 * 4 + 64, (void**) &h_top4_tok_, (void**) &m_top4_tok_) &&
              mapped(kTop4MaxSteps * 4 * 4 + 64, (void**) &h_top4_prob_, (void**) &m_top4_prob_) &&
              (!force_on_ || mapped(64, (void**) &h_force_, (void**) &m_force_)) &&
              (cudaMalloc(&top4_scratch_, strata::kernels::kMtpTop4ScratchBytes) == cudaSuccess);
    if (!ok) { err = "mtp: mapped staging failed"; return false; }
    if (h_force_ != nullptr) for (int j = 0; j < 16; ++j) h_force_[j] = -1;
    auto carve = [&](Bump& b, uint64_t carve_T, uint64_t carve_W) {
        const uint64_t carve_R2 = 2 * carve_T;
        tok_ = b.take<int32_t>(carve_T); step_ = b.take<int32_t>(carve_R2 * 4); pos_ = b.take<int32_t>(carve_R2 * NH); row_ = b.take<int32_t>(4);
        ident_ = b.take<int32_t>(carve_W * (uint64_t) cap_);
        Rin_ = b.take<float>(carve_W * HC * N); R_ = b.take<float>(carve_W * HC * N);
        emb_ = b.take<float>(carve_W * N); en_ = b.take<float>(carve_W * N); e2_ = b.take<float>(carve_W * N);
        hn_ = b.take<float>(carve_W * HC * N); h2_ = b.take<float>(carve_W * HC * N);
        mixed_ = b.take<float>(carve_W * N); inj_ = b.take<float>(carve_W * HC); inj2_ = b.take<float>(carve_W * HC);
        lo_ = b.take<float>(carve_W * (uint64_t) g.hc_lr); rs_ = b.take<float>(carve_W * HC); bo_ = b.take<float>(carve_W * N);
        xn_ = b.take<float>(carve_W * HC * N);
        xq_ = b.take<uint8_t>(strata::kernels::native_q8_1_bytes((int) std::max<int64_t>(NH * HD, std::max(N, (uint64_t) g.n_ff)), (int) std::max<uint64_t>(8, carve_W)));
#if !defined(STRATA_USE_HIP) && !defined(STRATA_GPU_METAL) && defined(CUDART_VERSION)
        if (mtp_dual_stream_env())
            xq2_ = b.take<uint8_t>(strata::kernels::native_q8_1_bytes((int) std::max<int64_t>(NH * HD, N), 8));
#endif
        qfull_ = b.take<float>(carve_W * NH * 2 * HD); qcur_ = b.take<float>(carve_W * NH * HD);
        kcur_ = b.take<float>(carve_W * NKV * HD); vcur_ = b.take<float>(carve_W * NKV * HD);
        attn_ = b.take<float>(carve_W * NH * HD); attn32_ = b.take<float>(carve_W * NH * HD);
        attn_scratch_ = b.take<float>((uint64_t) attn_scratch_floats_);   // the full layer runs one row at a time
        logits_ = b.take<float>(carve_W * (uint64_t) g.n_expert); w_ = b.take<float>(carve_W * K); ids_ = b.take<int32_t>(carve_W * K);
        shared_ = b.take<float>(carve_W * N); parts_ = b.take<float>(carve_W * K * N); y_ = b.take<float>(carve_W * N);
        sample_ = b.take<float>(carve_W * N);
        {
            const strata::kernels::GrShapes gsh{g.n_embd, g.hc, g.hc_lr};
            uint8_t* gr_mem = b.take<uint8_t>(strata::kernels::gr_workspace_bytes(gsh));
            if (gr_mem != nullptr) strata::kernels::gr_workspace_init(gsh, gr_mem, own_gr_);
        }
        hit_slot_ = b.take<int32_t>(carve_W * K); hit_dst_ = b.take<int32_t>(carve_W * K); hit_count_ = b.take<int32_t>(4);
        grp_ptr_ = b.take<unsigned long long>(carve_W * K); grp_start_ = b.take<int32_t>(carve_W * K + 1);
        grp_counts_ = b.take<int32_t>(4);
#if defined(STRATA_HAVE_Q4S)
        hit_xq_ = q4s_experts_
                      ? nullptr
                      : b.take<uint8_t>(native_experts_ ? (uint64_t) strata::kernels::native_q8_1_bytes((int) N, (int) carve_W)
                                                        : carve_W * (N / 32) * 34);
        hit_xs_ = (native_experts_ || q4s_experts_) ? nullptr : b.take<float>(carve_W * (N / 32));
        q4s_xr_ = q4s_experts_ ? b.take<float>(carve_W * N) : nullptr;
        hit_scratch_ = b.take<uint8_t>(
            q4s_experts_ ? (uint64_t) strata::kernels::q4s_expert_scratch_bytes((int64_t) (carve_W * K), g.n_ff)
                         : (native_experts_ ? (uint64_t) strata::kernels::native_expert_scratch_bytes((int64_t) (carve_W * K), g.n_ff)
                                            : strata::kernels::moe_hit_grouped_scratch_bytes((int64_t) (carve_W * K), g.n_embd, g.n_ff)));
#else
        hit_xq_ = b.take<uint8_t>(native_experts_ ? (uint64_t) strata::kernels::native_q8_1_bytes((int) N, (int) carve_W)
                                                  : carve_W * (N / 32) * 34);
        hit_xs_ = native_experts_ ? nullptr : b.take<float>(carve_W * (N / 32));
        hit_scratch_ = b.take<uint8_t>(
            native_experts_ ? (uint64_t) strata::kernels::native_expert_scratch_bytes((int64_t) (carve_W * K), g.n_ff)
                            : strata::kernels::moe_hit_grouped_scratch_bytes((int64_t) (carve_W * K), g.n_embd, g.n_ff));
#endif
        sh_scratch_ = (float*) b.take<uint8_t>(strata::kernels::shared_expert_scratch_bytes(g.n_ff));
        x_bf16_ = b.take<uint16_t>(N);
        out_ids_ = b.take<int32_t>(carve_W + 4);
        probs_ = b.take<float>(carve_W + 4);
        arg_scratch_ = b.take<uint8_t>(strata::kernels::argmax_rows_scratch_bytes((int) carve_W));
        top_scratch_ = b.take<uint8_t>(strata::kernels::row_top_prob_scratch_bytes((int) carve_W));
        dummy_inj_ = b.take<float>(HC);
    };
    Bump count;
    carve(count, T, W);
    uint64_t share_arena_bytes = count.used;
    const uint64_t shared_W = shared != nullptr ? (uint64_t) (shared->bm_work_t_ > 0 ? shared->bm_work_t_ : shared->max_t_) : 0;
    if (shared != nullptr && shared->max_t_ > 0 && (max_t_ < shared->max_t_ || W < shared_W)) {
        Bump sc;
        carve(sc, (uint64_t) shared->max_t_, shared_W);
        share_arena_bytes = sc.used;
    }
    static const bool conc_read = strata::core::mtp_slim_concurrent_read_parse(std::getenv("STRATA_BATCH_CONCURRENT_READ"));
#if !defined(STRATA_USE_HIP) && !defined(STRATA_GPU_METAL) && defined(CUDART_VERSION) && (CUDART_VERSION >= 12040)
    const bool cond_graph_on = mtp_cond_graph_env();
#else
    constexpr bool cond_graph_on = false;
#endif
    strata::core::MtpArenaShareArgs share_args;
    share_args.slim = slim;
    share_args.has_shared = shared != nullptr;
    share_args.force_on = force_on_;
    share_args.shared_force_on = shared != nullptr && shared->force_on_;
    share_args.floor_on = floor_on_;
    share_args.shared_floor_on = shared != nullptr && shared->floor_on_;
    share_args.concurrent_read = conc_read;
    share_args.cond_graph = cond_graph_on;
    share_args.same_geometry_and_k =
        shared != nullptr && shared->g_ != nullptr && shared->ss_ != nullptr &&
        shared->g_->n_embd == g.n_embd && shared->g_->hc == g.hc && shared->g_->hc_lr == g.hc_lr &&
        shared->g_->n_head == g.n_head && shared->g_->head_dim == g.head_dim &&
        shared->g_->n_head_kv == g.n_head_kv && shared->g_->n_ff == g.n_ff &&
        shared->g_->n_expert == g.n_expert && shared->ss_->k == ss.k;
    share_args.shared_arena_nonnull = shared != nullptr && shared->arena_ != nullptr;
    share_args.device = device_;
    share_args.shared_device = shared != nullptr ? shared->device_ : -1;
    share_args.max_t = max_t_;
    share_args.shared_max_t = shared != nullptr ? shared->max_t_ : 0;
    share_args.window = window_;
    share_args.shared_window = shared != nullptr ? shared->window_ : 0;
    share_args.cap = cap_;
    share_args.shared_cap = shared != nullptr ? shared->cap_ : 0;
    share_args.arena_bytes = share_arena_bytes;
    share_args.shared_arena_bytes = shared != nullptr ? shared->arena_bytes_ : 0;
    if (strata::core::mtp_slim_can_share_arena(share_args)) {
        arena_ = shared->arena_;
        arena_bytes_ = share_arena_bytes;
        owns_arena_ = false;
        Bump real;
        real.base = (uint8_t*) arena_;
        carve(real, (uint64_t) shared->max_t_, shared_W);
    } else {
        if (cudaMalloc(&arena_, count.used) != cudaSuccess) { err = "mtp: buffers do not fit"; return false; }
        cudaMemset(arena_, 0, count.used);
        arena_bytes_ = count.used;
        owns_arena_ = true;
        Bump real;
        real.base = (uint8_t*) arena_;
        carve(real, T, W);
        vram_ += count.used;
        {
            std::vector<int32_t> id((size_t) (W * (uint64_t) cap_));
            for (uint64_t t = 0; t < W; ++t)
                for (int64_t i = 0; i < cap_; ++i) id[(size_t) (t * (uint64_t) cap_ + (uint64_t) i)] = (int32_t) i;
            cudaMemcpy(ident_, id.data(), id.size() * 4, cudaMemcpyHostToDevice);
        }
    }
    // --pipeline-windows 2 (the forcing graphs): the chain shares its card with stage 1's windows and the next launch
    // on stage 0 waits for it, so its stream gets the highest priority there (STRATA_MTP_PRIORITY=0: the default)
    bool prio = false;
#if !defined(STRATA_USE_HIP)
    int prio_hi = 0;
#endif
#if !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL)   // (HIP, Metal: the default priority)
    static const bool hi_prio = [] { const char* v = std::getenv("STRATA_MTP_PRIORITY"); return v == nullptr || std::atoi(v) != 0; }();
    int prio_lo = 0;
#ifdef STRATA_Q4_OPT
    const bool want_hi_prio = (force_on_ || strata::core::q4_opt_enabled()) && hi_prio;
#else
    const bool want_hi_prio = force_on_ && hi_prio;
#endif
    if (want_hi_prio && cudaDeviceGetStreamPriorityRange(&prio_lo, &prio_hi) == cudaSuccess)
        prio = cudaStreamCreateWithPriority(&cs_, cudaStreamNonBlocking, prio_hi) == cudaSuccess;
    cudaGetLastError();
#endif
#if defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906)
    // engine-latency, STRATA_MTP_HIP_PRIO (default on gfx1200/gfx1201, =1 elsewhere opt-in, =0 off): the draft stream at the
    // highest priority.  ROCm hands out hardware queues per priority (GPU_MAX_HW_QUEUES per level), so the drafter gets a
    // queue of its own: its round no longer waits behind the commit graph that the verifier's stream launched just before
    // it (the commit is only needed by the next window, and now runs beside the draft).  R9700, UD-Q4_K_XL: draft wall
    // 5.8 -> 3.5 ms a window (notes-latency.md).
    {
        static strata::core::PerDeviceFlag<> gfx12_dev;   // per card (#4431): the drafter of each stage asks for its own card
        const char* prio_env = std::getenv("STRATA_MTP_HIP_PRIO");
        int prio_dev = 0;
        if (cudaGetDevice(&prio_dev) != cudaSuccess) (void) cudaGetLastError();
        const bool hip_prio = (prio_env != nullptr && *prio_env != 0)
            ? std::atoi(prio_env) != 0
            : (strata::core::halo_q4_active() || gfx12_dev.get(prio_dev, [](int d) {
                  cudaDeviceProp prop{};
                  return cudaGetDeviceProperties(&prop, d) == cudaSuccess && strata::kernels::gfx_arch_is_gfx12(prop.gcnArchName);
              }));
        int lo = 0, hi = 0;
        if (hip_prio && hipDeviceGetStreamPriorityRange(&lo, &hi) == hipSuccess)
            prio = hipStreamCreateWithPriority(&cs_, hipStreamNonBlocking, hi) == hipSuccess;
        (void) cudaGetLastError();
    }
#endif
    if (!prio && cudaStreamCreateWithFlags(&cs_, cudaStreamNonBlocking) != cudaSuccess) { err = "mtp: stream"; return false; }
#if !defined(STRATA_USE_HIP)
    bool side_ok = prio && cudaStreamCreateWithPriority(&side_, cudaStreamNonBlocking, prio_hi) == cudaSuccess;
    if (!side_ok) {
        (void) cudaGetLastError();
        side_ok = cudaStreamCreateWithFlags(&side_, cudaStreamNonBlocking) == cudaSuccess;
    }
    if (!side_ok ||
        cudaEventCreateWithFlags(&sh_fork_, cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&sh_join_, cudaEventDisableTiming) != cudaSuccess) {
        err = "mtp: streams";
        return false;
    }
    if (dual_stream_active()) {
        std::fprintf(stderr, "strata mtp: STRATA_MTP_DUAL_STREAM=1 active (CUDA%d side-stream overlap; single-card opt-in)\n",
                     device_);
    }
#else
    // HIP keeps the shared expert on cs_, so nothing uses this branch stream, and #1240 stopped creating it and its two
    // events (an R9700 lost prompt speed with them after the first request).  On gfx103x the stream's existence alone
    // makes prompts read faster: RX 6800, Windows, STRATA_HIP_PROMPT_F16=1, a 7.9K-token prompt at 798-808 tok/s
    // with it and 584-596 without, all of it in the prompt path's "wait copy" phase (3,081 -> 75 ms); the two events
    // change nothing.  So gfx103x creates the stream and no other HIP card does.  STRATA_MTP_SIDE_STREAM=1 / =0 forces
    // either.
    {
        int dev = 0;
        cudaDeviceProp prop{};
        bool on = cudaGetDevice(&dev) == cudaSuccess && cudaGetDeviceProperties(&prop, dev) == cudaSuccess &&
                  std::strncmp(prop.gcnArchName, "gfx103", 6) == 0;
        if (const char* v = std::getenv("STRATA_MTP_SIDE_STREAM"); v != nullptr && *v != 0) on = std::atoi(v) != 0;
        if (on && cudaStreamCreateWithFlags(&side_, cudaStreamNonBlocking) != cudaSuccess) {
            err = "mtp: streams";
            return false;
        }
    }
#endif
    if (strata::core::r9700_q4_draft_part("STRATA_R9700_Q4_MTP_SPARSE_KV", true)) {
        void *hqf = nullptr, *mqf = nullptr;
        if (cudaMalloc((void**) &d_qsa_sel_, 2064 * sizeof(int32_t)) == cudaSuccess && mapped(sizeof(int32_t), &hqf, &mqf)) {
            h_qsa_floor_ = (int32_t*) hqf;
            m_qsa_floor_ = (int32_t*) mqf;
            *h_qsa_floor_ = 0;
            cudaMemset(d_qsa_sel_, 0, 2064 * sizeof(int32_t));
            mtp_sparse_kv_on_ = true;
            if (const char* e = std::getenv("STRATA_R9700_Q4_MTP_SPARSE_K"); e && e[0]) mtp_sparse_k_ = std::clamp(std::atoi(e), 32, 1024);
            if (const char* e = std::getenv("STRATA_R9700_Q4_MTP_LOCAL_WIN"); e && e[0]) mtp_local_win_ = std::clamp(std::atoi(e), 64, 2048);
            std::fprintf(stderr, "strata mtp: R9700 QSA-sparse attention active (sparse<=%d + local=%d cells)\n", mtp_sparse_k_, mtp_local_win_);
        }
    }
    const double files_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_files).count();
    if (shared != nullptr) {
        std::fprintf(stderr, "strata mtp: shared draft weights%s, %.0f MiB of private state and buffers\n",
                     owns_arena_ ? "" : " and scratch (STRATA_MTP_SLIM=1)", (double) vram_ / 1048576.0);
    } else {
        const double exp_bytes_d = (double) g.n_expert * (double) expert_blob_bytes_;
#if defined(STRATA_HAVE_Q4S)
        const std::string fmt_desc = q4s_experts_
            ? std::string("Q4S .strata")
            : (native_experts_
                   ? std::string("native ") + mtp_ggml_type_name(expert_layout_.gu_type) + "/" + mtp_ggml_type_name(expert_layout_.d_type)
                   : std::string("Q2_0 S2"));
#else
        const std::string fmt_desc = native_experts_
            ? std::string("native ") + mtp_ggml_type_name(expert_layout_.gu_type) + "/" + mtp_ggml_type_name(expert_layout_.d_type)
            : std::string("Q2_0 S2");
#endif
        std::fprintf(stderr, "strata mtp: draft layer loaded (%s%s), %.0f MiB of VRAM (experts %.0f, dense %.0f), files read in %.2f s (%.0f MiB/s)\n",
                     fmt_desc.c_str(), kv_skipped_ ? ", shared-weights only" : "", (double) vram_ / 1048576.0, exp_bytes_d / 1048576.0,
                     (double) tensors_.back().off / 1048576.0, files_s,
                     files_s > 0 ? (exp_bytes_d + (double) tensors_.back().off) / 1048576.0 / files_s : 0.0);
        if (slim)
            std::fprintf(stderr, "strata mtp: STRATA_MTP_SLIM=1 active (kv_mode=%d, slots=%lld/%lld, idx_pooled=%lld rows)\n",
                         st_.kv_mode, (long long) st_.n_slots, (long long) st_.n_pages, (long long) st_.idx_pooled_rows);
    }
    return true;
}

namespace {
// STRATA_MTP_FULL_HEAD=1 (a diagnostic): draft over the whole vocabulary (the main head itself) instead of
// rt/draft_vocab.bin's subset - the reference head, to measure what the subset costs in acceptance
bool full_head_env() {
    static const bool on = [] { const char* v = std::getenv("STRATA_MTP_FULL_HEAD"); return v && v[0] == '1'; }();
    return on;
}
}  // namespace

bool MtpDrafter::top2_env() {
    static const bool on = [] { const char* v = std::getenv("STRATA_MTP_TOP2"); return v && v[0] == '1'; }();
    return on;
}

// STRATA_MTP_TOP2=1 (a diagnostic for tree drafts): draft j's runner-up under the draft layer, from the head logits
// the step just wrote (row 0), on the host.  Slow; only for measuring what a second branch would have caught.
void MtpDrafter::record_top2(int j) {
    const int64_t nv = dhead_ != nullptr ? n_dvocab_ : n_vocab_;
    if ((int64_t) lg_host_.size() < nv) lg_host_.resize((size_t) nv);
    if ((int) top2_.size() < max_t_) top2_.assign((size_t) max_t_, -1);
    if (j < 0 || j >= max_t_) return;
    if (cudaMemcpy(lg_host_.data(), head_logits_, (size_t) nv * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) {
        top2_[(size_t) j] = -1;
        return;
    }
    int64_t b1 = -1, b2 = -1;
    for (int64_t i = 0; i < nv; ++i) {
        const float v = lg_host_[(size_t) i];
        if (b1 < 0 || v > lg_host_[(size_t) b1]) { b2 = b1; b1 = i; }
        else if (b2 < 0 || v > lg_host_[(size_t) b2]) b2 = i;
    }
    top2_[(size_t) j] = b2 < 0 ? -1 : dhead_ != nullptr ? dvocab_host_[(size_t) b2] : (int32_t) b2;
}

// ---- the prompt room (see the header): the 512 experts leave the device while a prompt is read, and come back
uint64_t MtpDrafter::experts_bytes() const {
    if (!owns_weights_ || g_ == nullptr || experts_ == nullptr) return 0;   // a shared drafter's experts are the owner's
    return (uint64_t) g_->n_expert * expert_blob_bytes_;
}

bool MtpDrafter::experts_lend(std::string& err) {
    const uint64_t bytes = experts_bytes();
    if (bytes == 0) { err = "mtp: the 512 experts are not this drafter's to lend"; return false; }
    if (experts_lent_) return true;
    const OnDevice on_device(device_);
    if (!idle(err)) return false;
    if (chain_live_) { err = "mtp: a chain is in flight"; return false; }
    if (experts_host_ == nullptr) {
        // taken once and kept: the room opens and closes around every long prompt, and a second read of experts.bin
        // (675 MiB) per prompt is what this avoids
        if (cudaMallocHost(&experts_host_, (size_t) bytes) != cudaSuccess) {
            (void) cudaGetLastError();
            err = "mtp: the 512 experts have no room in pinned host memory (they stay the decode's)";
            return false;
        }
        experts_host_bytes_ = bytes;
    }
    // The block stays in VRAM, where it is: the prompt path's room slots ARE these bytes (set_ring_room_base), so
    // this snapshot is what they are worth again once the prompt has read over them.
    if (cudaMemcpy(experts_host_, experts_, (size_t) bytes, cudaMemcpyDeviceToHost) != cudaSuccess) {
        (void) cudaGetLastError();
        err = "mtp: copying the 512 experts to host memory failed (they stay the decode's)";
        return false;
    }
    experts_lent_ = true;
    return true;
}

bool MtpDrafter::experts_reclaim(std::string& err) {
    if (!experts_lent_) return true;
    const OnDevice on_device(device_);
    if (!idle(err)) return false;
    // IN PLACE: the address is the one the round and step graphs were captured with, so there is nothing to drop
    if (cudaMemcpy(experts_, experts_host_, (size_t) experts_host_bytes_, cudaMemcpyHostToDevice) != cudaSuccess) {
        (void) cudaGetLastError();
        err = "mtp: copying the 512 experts back failed";
        return false;
    }
    experts_lent_ = false;
    return true;
}

uint64_t MtpDrafter::bind_bytes(uint64_t head_row_bytes, int64_t n_vocab) const {
    if (kv_only_slot_) return 0;
    const bool slim = strata::core::mtp_slim_enabled();
    const int wt_rows = bm_work_t_ > 0 ? bm_work_t_ : max_t_;
    int64_t dvocab_n = 0;
    uint64_t dhead_bytes = 0;
    if (dhead_ == nullptr && owns_draft_head_ && !full_head_env()) {
        if (FILE* f = std::fopen(vocab_file().c_str(), "rb")) {
            std::fseek(f, 0, SEEK_END);
            const long size = std::ftell(f);
            std::fclose(f);
            if (size >= 4 && size % 4 == 0) {
                dvocab_n = (int64_t) (size / 4);
                dhead_bytes = (uint64_t) dvocab_n * head_row_bytes + (uint64_t) size;
            }
        }
    }
    uint64_t bytes = (head_logits_ ? 0 : strata::core::mtp_slim_bind_logits_bytes(slim, owns_arena_, wt_rows, n_vocab, dvocab_n)) +
                     dhead_bytes;
    // coupled draft sampling (STRATA_SPEC_COUPLED=1 only): an upper bound - the id -> subset map, the penalty ring,
    // the split scratch (64 lists of 64 entries at most) and the parameters
    if (coupled_draft_env() && cparams_ == nullptr)
        bytes += (uint64_t) n_vocab * 4 + (uint64_t) (kCoupledHistCap + max_t_) * 4 + 64ull * 64ull * 8ull + 4096;
    return bytes;
}

bool MtpDrafter::draft_head_view(const NativeHead* head, const std::string& vocab_path, DraftHeadView& out) const {
    if (head == nullptr || head != head_ || dhead_ == nullptr || dvocab_ == nullptr || !owns_draft_head_ || !dhead_plain_) return false;
    if (dhead_type_ != head->type() || vocab_path != vocab_file()) return false;
    if (head->device() >= 0 && head->device() != device_) return false;
    if (dvocab_host_.size() != (size_t) n_dvocab_) return false;
    out.rows = dhead_;
    out.vocab_dev = dvocab_;
    out.vocab_host = &dvocab_host_;
    out.n = n_dvocab_;
    out.type = dhead_type_;
    return true;
}

bool MtpDrafter::setup_coupled(std::string& err) {
    const int64_t nv = dhead_ != nullptr ? n_dvocab_ : n_vocab_;
    const size_t scratch = strata::kernels::coupled_draft_scratch_bytes((int) nv);
    if (scratch == 0) {
        std::fprintf(stderr, "strata mtp: STRATA_SPEC_COUPLED: %lld draft logits are too wide for the coupled sampler; "
                             "argmax drafts\n", (long long) nv);
        return true;
    }
    const size_t ring = (size_t) (kCoupledHistCap + max_t_) * sizeof(int32_t);
    if (cudaMalloc((void**) &cparams_, sizeof(strata::kernels::SamplerParams)) != cudaSuccess ||
        cudaMalloc((void**) &cring_, ring) != cudaSuccess || cudaMalloc(&cscratch_, scratch) != cudaSuccess ||
        !mapped(sizeof(strata::kernels::SamplerParams), (void**) &h_cparams_, (void**) &m_cparams_) ||
        !mapped((size_t) kCoupledHistCap * sizeof(int32_t), (void**) &h_chist_, (void**) &m_chist_)) {
        err = "mtp: the coupled draft sampler's buffers do not fit";
        return false;
    }
    if (spec_prob_env() &&
        !mapped((size_t) max_t_ * (size_t) kSpecQStride * sizeof(int32_t), (void**) &h_q_, (void**) &m_q_)) {
        err = "mtp: the draft distributions' buffer does not fit";
        return false;
    }
    cudaMemset(cring_, 0xff, ring);   // -1: no token
    std::fill(h_chist_, h_chist_ + kCoupledHistCap, -1);
    vram_ += sizeof(strata::kernels::SamplerParams) + ring + scratch;
    if (dhead_ != nullptr) {   // token id -> subset index (-1: not in the draft head), for the penalties
        std::vector<int32_t> sub((size_t) n_dvocab_), inv((size_t) n_vocab_, -1);
        cudaMemcpy(sub.data(), dvocab_, sub.size() * sizeof(int32_t), cudaMemcpyDeviceToHost);
        for (size_t i = 0; i < sub.size(); ++i)
            if (sub[i] >= 0 && sub[i] < n_vocab_ && inv[(size_t) sub[i]] < 0) inv[(size_t) sub[i]] = (int32_t) i;
        if (cudaMalloc((void**) &dinv_, inv.size() * sizeof(int32_t)) != cudaSuccess) {
            err = "mtp: the coupled draft sampler's token map does not fit";
            return false;
        }
        cudaMemcpy(dinv_, inv.data(), inv.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
        vram_ += inv.size() * sizeof(int32_t);
    }
    if (cudaDeviceSynchronize() != cudaSuccess) {
        err = std::string("mtp: coupled setup: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    coupled_ok_ = true;
    if (spec_prob_env())
        std::fprintf(stderr, "strata mtp: probabilistic draft acceptance on (STRATA_SPEC_PROB): sampled requests draft by "
                             "sampling the draft head's distribution over %lld tokens; %s\n", (long long) nv,
                     spec_gate_pick()
                         ? "pick gate: masked mu offers, min(1, p/mu) acceptance and (p-mu)+ rejection/NULL residuals"
                         : "top gate (compatibility): q offers, min(1, p/q) acceptance and (p-q)+ rejection residuals");
    else
        std::fprintf(stderr, "strata mtp: coupled draft sampling on (STRATA_SPEC_COUPLED): sampled requests draft with the "
                             "target's chain and Philox draw over %lld tokens\n", (long long) nv);
    return true;
}

void MtpDrafter::set_draft_sampling(const strata::kernels::SamplerParams& sp) {
    drain_pending_const();
    coupled_active_ = coupled_ok_ && !sp.greedy && sp.temperature > 0.0f && sp.temperature >= spec_min_temp();
    if (!coupled_active_) return;
    *h_cparams_ = sp;   // read by the next round graph (after the previous one has synced)
    std::fill(h_chist_, h_chist_ + kCoupledHistCap, -1);
}

void MtpDrafter::set_draft_history(const int32_t* tail, int64_t n_tail, int32_t next) {
    if (!coupled_active_) return;
    drain_pending_const();
    const int h = coupled_hist_len(h_cparams_->penalty_last_n, kCoupledHistCap);
    coupled_hist_base(tail, n_tail, next, h, h_chist_ + (kCoupledHistCap - h));
}

bool MtpDrafter::drain_pending(std::string& err) {
    if (!cs_busy_) return true;
    cs_busy_ = false;
    if (cs_ != nullptr && cudaStreamSynchronize(cs_) != cudaSuccess) {
        err = std::string("mtp: deferred stream sync: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    return true;
}

void MtpDrafter::drain_pending_const() const {
    if (!cs_busy_ || cs_ == nullptr) return;
#if !defined(STRATA_GPU_METAL)
    const OnDevice on_device(device_);
    (void) cudaStreamSynchronize(cs_);
#endif
    cs_busy_ = false;
}

bool MtpDrafter::dual_stream_active() const {
#if !defined(STRATA_USE_HIP) && !defined(STRATA_GPU_METAL) && defined(CUDART_VERSION)
    return mtp_dual_stream_env() && side_ != nullptr && sh_fork_ != nullptr && sh_join_ != nullptr && xq2_ != nullptr;
#else
    return false;
#endif
}

namespace {
// #474: what to change when the draft head's token subset does not fit the VRAM left - a smaller subset that setup
// ships (data/draft_vocab_*.bin; their token counts below), and how to pick it.  The start used to stop at "the draft
// head does not fit" with no hint.  Text only, after the failure: nothing changes for a start that fits.
void draft_head_hint(int64_t n_tokens, int64_t row_bytes) {
    size_t free_b = 0, total_b = 0;
    const bool have_free = cudaMemGetInfo(&free_b, &total_b) == cudaSuccess;
    auto mib = [&](int64_t n) { return (double) (n * row_bytes) / 1048576.0; };
    std::string free_s;
    if (have_free) {
        char b[64];
        std::snprintf(b, sizeof(b), " and %.0f MiB is free", (double) free_b / 1048576.0);
        free_s = b;
    }
    std::fprintf(stderr, "strata mtp: the draft head over %lld tokens needs %.0f MiB of VRAM%s.\n",
                 (long long) n_tokens, mib(n_tokens), free_s.c_str());
    struct Subset { const char* name; int64_t tokens; const char* what; };
    static const Subset smaller[] = {{"cyrillic", 58963, "English, code and the Cyrillic script"},
                                     {"arabic", 49318, "English, code and the Arabic script"},
                                     {"en", 40525, "English and code"}};
    std::string opts;
    for (const Subset& s : smaller)
        if (s.tokens < n_tokens) {
            char b[160];
            std::snprintf(b, sizeof(b), "%s--draft-vocab %s (%s, ~%.0f MiB)", opts.empty() ? "" : " or ", s.name,
                          s.what, mib(s.tokens));
            opts += b;
        }
    if (!opts.empty())
        std::fprintf(stderr, "strata mtp: hint: a smaller draft vocabulary needs less VRAM: %s. Start once with it - "
                             "START-HERE.bat --draft-vocab en (Windows) or ./setup.sh --draft-vocab en - and the model "
                             "keeps it (\"draft_vocab\" in its strata-*.json config); or a smaller --context in "
                             "setup.\n",
                     opts.c_str());
    else
        std::fprintf(stderr, "strata mtp: hint: this is already the smallest shipped draft vocabulary: a smaller "
                             "--context (or closing what else uses the GPU) leaves it room.\n");
}
}  // namespace

bool MtpDrafter::bind(const WeightTable& wt, const NativeHead* head, const float* window_R, std::string& err,
                      const MtpDrafter* shared) {
#if defined(STRATA_GPU_METAL)
    (void) wt; (void) head; (void) window_R; (void) err; (void) shared;
    return true;
#endif
    const OnDevice on_device(device_);
    wt_ = &wt;
    head_ = head;
    window_R_ = window_R;
    const WeightRef* wo = wt.find("output.weight");
    if (!wo) { err = "mtp: output.weight is missing"; return false; }
    n_vocab_ = wo->ne1;
    if (head == nullptr || !head->loaded()) { err = "mtp: the draft layer needs the native head (--native)"; return false; }
    if (kv_only_slot_ && shared != nullptr) {
        if (shared->head_ != head || shared->device_ != device_ || shared->n_vocab_ != n_vocab_) {
            err = "mtp: incompatible shared draft head";
            return false;
        }
        dhead_ = shared->dhead_;
        dhead_type_ = shared->dhead_type_;
        dvocab_ = shared->dvocab_;
        n_dvocab_ = shared->n_dvocab_;
        dhead_packed_in_place_ = shared->dhead_packed_in_place_;
        vocab_tier_.init_shared_from(shared->vocab_tier_);
        owns_draft_head_ = false;
        return true;
    }
    const bool slim = strata::core::mtp_slim_enabled();
    const int wt_rows = bm_work_t_ > 0 ? bm_work_t_ : max_t_;
    if (!slim && head_logits_ == nullptr) {
        if (cudaMalloc((void**) &head_logits_, (size_t) wt_rows * (size_t) n_vocab_ * sizeof(float)) != cudaSuccess) {
            err = "mtp: the draft logits do not fit";
            return false;
        }
        head_logits_cols_ = n_vocab_;
        owns_head_logits_ = true;
    }
    if (shared != nullptr) {
        if (shared->head_ != head || shared->device_ != device_ ||
            shared->n_vocab_ != n_vocab_) {
            err = "mtp: incompatible shared draft head";
            return false;
        }
        dhead_ = shared->dhead_;
        dhead_type_ = shared->dhead_type_;   // the subset's type (the main head's, or Q4_0): -1 failed every --batch-mtp step
        dvocab_ = shared->dvocab_;
        n_dvocab_ = shared->n_dvocab_;
        dhead_packed_in_place_ = shared->dhead_packed_in_place_;
        vocab_tier_.init_shared_from(shared->vocab_tier_);
        owns_draft_head_ = false;
    }
    // the draft head's token subset, when tools/draft_vocab.py wrote one
    if (dhead_ == nullptr && shared == nullptr && !full_head_env()) {
        std::vector<uint8_t> raw;
        bool have_vocab = read_file(vocab_file(), raw) && raw.size() >= 4 && raw.size() % 4 == 0;
        const bool force_mtp_sub = std::getenv("STRATA_RDNA23_MTP_SUB") != nullptr &&
                                   std::getenv("STRATA_RDNA23_MTP_SUB")[0] == '1';
        if (!have_vocab && n_vocab_ >= 200000 &&
            strata::core::rdna23_active_for(device_) && (!strata::core::rdna23_exact() || force_mtp_sub) &&
            std::getenv("STRATA_RDNA23_NO_MTP_SUB") == nullptr) {
            size_t free_b = 0, total_b = 0;
            if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess && free_b >= (1600ull << 20)) {
                const int64_t prefix_n = strata::core::rdna23_device_card(device_) == strata::core::Rdna23Card::Rx7900Xt
                    ? int64_t(49152) : int64_t(32768);
                const int64_t tail_start = std::min<int64_t>(248000, n_vocab_);
                const int64_t p_end = std::min<int64_t>(prefix_n, tail_start);
                const int64_t n_tok = p_end + (n_vocab_ - tail_start);
                const int64_t row_bytes = (int64_t) head->row_bytes();
                const int64_t head_cap = strata::core::mtp_draft_head_row_cap(row_bytes, g_->n_embd, q4_head_);
                const uint64_t need_bytes = (uint64_t) n_tok * ((uint64_t) head_cap + 4ull);
                if (n_tok > 0 && free_b > need_bytes + (1536ull << 20)) {
                    std::vector<int32_t> v_ids;
                    v_ids.reserve((size_t) n_tok);
                    for (int32_t i = 0; i < (int32_t) p_end; ++i) v_ids.push_back(i);
                    for (int32_t i = (int32_t) tail_start; i < (int32_t) n_vocab_; ++i) v_ids.push_back(i);
                    raw.resize(v_ids.size() * sizeof(int32_t));
                    std::memcpy(raw.data(), v_ids.data(), raw.size());
                    have_vocab = true;
                    std::fprintf(stderr, "strata mtp: STRATA_RDNA23=1 BPE prefix draft head (%lld tokens, %.1f MiB)\n",
                                 (long long) n_tok, (double) need_bytes / 1048576.0);
                }
            } else {
                (void) cudaGetLastError();
            }
        }
        if (have_vocab) {
            // R9700 L3-resident draft vocab cap (49152 Q4_0 = 54.0 MiB, fits in 64 MiB Infinity Cache!)
            if (strata::core::r9700_q4_draft_active()) {
                const char* ve = std::getenv("STRATA_R9700_Q4_MTP_VOCAB");
                const int64_t vcap = (ve && ve[0]) ? std::atoll(ve) : 49152LL;
                const size_t n_all = raw.size() / 4;
                if (vcap > 0 && (int64_t) n_all > vcap) {
                    const int32_t* ids_all = reinterpret_cast<const int32_t*>(raw.data());
                    std::vector<int32_t> pruned;
                    pruned.reserve((size_t) vcap + 512);
                    for (size_t i = 0; i < n_all; ++i) {
                        if ((int64_t) pruned.size() < vcap || ids_all[i] >= 247000) pruned.push_back(ids_all[i]);
                    }
                    raw.resize(pruned.size() * 4);
                    std::memcpy(raw.data(), pruned.data(), raw.size());
                }
            }
            n_dvocab_ = (int64_t) (raw.size() / 4);
            const int64_t row_bytes = (int64_t) head->row_bytes();   // a vocabulary row of the native head
            // #5841: --mtp-q4 head/all rewrites the subset as Q4_0 rows in place; a head in IQ4_XS has the narrower row, so the buffer takes the wider one
            const int64_t head_cap = strata::core::mtp_draft_head_row_cap(row_bytes, g_->n_embd, q4_head_);
            if (cudaMalloc((void**) &dvocab_, raw.size()) != cudaSuccess ||
                cudaMalloc((void**) &dhead_, (size_t) (n_dvocab_ * head_cap)) != cudaSuccess) {
                err = "mtp: the draft head does not fit";
                draft_head_hint(n_dvocab_, row_bytes);
                return false;
            }
            cudaMemcpy(dvocab_, raw.data(), raw.size(), cudaMemcpyHostToDevice);
            dvocab_host_.resize((size_t) n_dvocab_);
            std::memcpy(dvocab_host_.data(), raw.data(), raw.size());
            const int head_dev = head->device();
            if (head_dev >= 0 && head_dev != device_) {
                // the main head is on another card (the drafter on the first stage of a layer split, 0.1.44): the rows are
                // gathered where the head is and the subset copied over once
                void* tmp = nullptr;
                int32_t* dv = nullptr;
                bool ok_x = true;
                {
                    const OnDevice on_head(head_dev);
                    ok_x = cudaMalloc((void**) &tmp, (size_t) (n_dvocab_ * row_bytes)) == cudaSuccess &&
                           cudaMalloc((void**) &dv, raw.size()) == cudaSuccess &&
                           cudaMemcpy(dv, raw.data(), raw.size(), cudaMemcpyHostToDevice) == cudaSuccess;
                    if (ok_x) {
                        strata::kernels::gather_rows((const uint8_t*) head->weights(), row_bytes, dv, n_dvocab_,
                                                     (uint8_t*) tmp, nullptr);
                        ok_x = cudaDeviceSynchronize() == cudaSuccess;
                    }
                }
                ok_x = ok_x && cudaMemcpy(dhead_, tmp, (size_t) (n_dvocab_ * row_bytes), cudaMemcpyDeviceToDevice) == cudaSuccess;
                {
                    const OnDevice on_head(head_dev);
                    if (tmp) cudaFree(tmp);
                    if (dv) cudaFree(dv);
                }
                if (!ok_x) { err = "mtp: the draft head's rows could not be copied from the head's card"; return false; }
            } else {
                strata::kernels::gather_rows((const uint8_t*) head->weights(), row_bytes, dvocab_, n_dvocab_, dhead_, nullptr);
            }
            cudaDeviceSynchronize();
            vram_ += (uint64_t) (n_dvocab_ * head_cap) + raw.size();
            std::fprintf(stderr, "strata mtp: draft head over %lld tokens (%.1f MiB)\n", (long long) n_dvocab_,
                         (double) (n_dvocab_ * row_bytes) / 1048576.0);
            dhead_type_ = head->type();
            dhead_plain_ = !q4_head_;
            if (q4_head_ && !make_q4_head(err)) return false;
            if (dhead_type_ == 14 && strata::kernels::native_q6_k_packed_enabled()) {   // STRATA_Q6_PACKED=1
                dhead_plain_ = false;
                strata::kernels::native_q6_k_pack(dhead_, (int) (row_bytes / 210) * 256, (int) n_dvocab_,
                                                  "MTP draft head");
            }
            // STRATA_MTP_Q8_SM60=1: the subset on the Pascal GEMV like the main head, but packed in place - nothing but
            // record_rest's native_mmvq reads it (the prompt path never does), and a copy would cost its size again
            if (dhead_type_ == GGML_Q8_0 && owns_draft_head_ && mtp_q8_sm60() && row_bytes == g_->n_embd / 32 * 34 &&
                strata::kernels::native_q8_0_sm60_pack_in_place(dhead_, (int) g_->n_embd, (int) n_dvocab_,
                                                                "MTP draft head")) {
                dhead_plain_ = false;
                dhead_packed_in_place_ = true;
                std::fprintf(stderr, "strata mtp: the draft head on the Pascal Q8_0 GEMV (STRATA_MTP_Q8_SM60=1)\n");
            }
            if (mtp_2tier_vocab_env() && !dhead_packed_in_place_) {
                vocab_tier_.init(dvocab_host_.data(), n_dvocab_, n_vocab_);
                if (vocab_tier_.enabled())
                    std::fprintf(stderr, "strata mtp: STRATA_MTP_2TIER_VOCAB=1: 2-tier draft head "
                                         "(tier 0: %lld tokens, tier 1: %lld tokens, 0 MiB extra VRAM)\n",
                                 (long long) vocab_tier_.n_tier1, (long long) vocab_tier_.n_total);
            }
        }
    }
    if (slim && head_logits_ == nullptr) {
        const int64_t want_cols = strata::core::mtp_slim_head_logits_cols(
            true, n_vocab_, dhead_ != nullptr ? n_dvocab_ : 0);
        const int shared_wt_rows = shared != nullptr ? (shared->bm_work_t_ > 0 ? shared->bm_work_t_ : shared->max_t_) : 0;
        if (strata::core::mtp_slim_can_share_head_logits(
                true, shared != nullptr, owns_arena_, device_, shared != nullptr ? shared->device_ : -1,
                wt_rows, shared_wt_rows, want_cols,
                shared != nullptr ? shared->head_logits_cols_ : 0,
                shared != nullptr && shared->head_logits_ != nullptr)) {
            head_logits_ = shared->head_logits_;
            head_logits_cols_ = shared->head_logits_cols_;
            owns_head_logits_ = false;
        } else {
            if (cudaMalloc((void**) &head_logits_, (size_t) wt_rows * (size_t) want_cols * sizeof(float)) != cudaSuccess) {
                err = "mtp: the draft logits do not fit";
                return false;
            }
            head_logits_cols_ = want_cols;
            owns_head_logits_ = true;
        }
    }
    if (q4_head_ && dhead_ == nullptr) {
        // (#4333: a warning, not a refusal - the setup config of some machines passes --mtp-q4 all, and a pack without a subset
        // used to start; drafting then runs over the full head, as it always did)
        std::fprintf(stderr, "strata mtp: --mtp-q4 head/all has no effect: it requantizes the draft head's subset, and none is installed "
                             "(rt/draft_vocab.bin or --mtp-draft-vocab FILE is absent or empty, or STRATA_MTP_FULL_HEAD=1 excludes it); "
                             "drafting runs over the full head. Install a subset (tools/draft_vocab.py) to use it\n");
    }
    if (mtp_2tier_vocab_env() && !vocab_tier_.enabled()) {
        std::fprintf(stderr, "strata mtp: STRATA_MTP_2TIER_VOCAB=1 has no effect: %s; "
                             "drafting runs over the %s head. Install a multi-script subset (tools/draft_vocab.py) to use it\n",
                     dhead_ == nullptr ? "no draft_vocab.bin subset is installed (or STRATA_MTP_FULL_HEAD=1 excludes it)"
                                       : (dhead_packed_in_place_ ? "incompatible with STRATA_MTP_Q8_SM60=1 packed draft head"
                                                                 : "installed draft_vocab.bin is single-tier or too small to split"),
                     dhead_ == nullptr ? "full" : "subset");
    }
    if (coupled_draft_env() && cparams_ == nullptr && !setup_coupled(err)) return false;
    return true;
}

// STRATA_MTP_PROFILE=1 (measurement only): GPU stamps between the draft layer's stages in the round graph and in every
// step graph (each stamp is one more node, so the totals run a little high); the per-stage averages are printed every
// 300 rounds with STRATA_DRAFT_TIMING's line.  Off: no stamp is recorded and nothing changes.
namespace {
constexpr int kMpSlots = 24;
constexpr int kMpGraphs = 17;   // the round graph (0) and the steps 1..16
const char* const kMpNames[kMpSlots] = {"-", "embed+fc_emb", "hnorm+fc_hidden+add", "hc-read attn", "k/v+append",
                                        "q+norm-rope", "attention", "gate+o_proj", "hc-read mlp", "router",
                                        "experts", "shared", "combine+write", "hc-read mixer", "head gemv",
                                        "argmax+prob", "select", "", "", "", "", "", "", ""};
struct MtpProf {
    bool on = false;
    unsigned long long* d = nullptr;
    std::vector<unsigned long long> h;
    int base = -1;   // the graph being captured (-1: none, no stamps)
    double sum[2][kMpSlots] = {};
    int64_t n[2] = {0, 0};
    MtpProf() {
        const char* e = std::getenv("STRATA_MTP_PROFILE");
        on = e != nullptr && e[0] == '1';
    }
    void init() {
        if (!on || d != nullptr) return;
        if (cudaMalloc((void**) &d, (size_t) kMpSlots * kMpGraphs * 8) != cudaSuccess) { on = false; d = nullptr; (void) cudaGetLastError(); return; }
        cudaMemset(d, 0, (size_t) kMpSlots * kMpGraphs * 8);
        h.assign((size_t) kMpSlots * kMpGraphs, 0);
    }
    void stamp(int i, cudaStream_t cs) const {
        if (on && d != nullptr && base >= 0) strata::kernels::gpu_stamp(d, base * kMpSlots + i, cs);
    }
    void collect(int n_steps_run) {   // after the round's sync: the round graph and steps 1..n_steps_run-1
        if (!on || d == nullptr) return;
        cudaMemcpy(h.data(), d, h.size() * 8, cudaMemcpyDeviceToHost);
        for (int gi = 0; gi < n_steps_run && gi < kMpGraphs; ++gi) {
            const unsigned long long* s = h.data() + (size_t) gi * kMpSlots;
            const int k = gi == 0 ? 0 : 1;
            unsigned long long prev = s[0];
            if (prev == 0) continue;
            for (int i = 1; i < kMpSlots; ++i) {
                if (s[i] == 0 || s[i] < prev) continue;
                sum[k][i] += (double) (s[i] - prev);
                prev = s[i];
            }
            ++n[k];
        }
    }
    void report() {
        for (int k = 0; k < 2; ++k) {
            if (n[k] == 0) continue;
            std::string out;
            char b[96];
            double tot = 0;
            for (int i = 1; i < kMpSlots; ++i) {
                if (sum[k][i] <= 0) continue;
                tot += sum[k][i];
                std::snprintf(b, sizeof b, " %s %.3f", kMpNames[i], sum[k][i] / 1e6 / (double) n[k]);
                out += b;
            }
            std::fprintf(stderr, "strata mtp profile (%s, ms per graph over %lld):%s | total %.3f\n", k == 0 ? "round" : "step",
                         (long long) n[k], out.c_str(), tot / 1e6 / (double) n[k]);
            for (double& x : sum[k]) x = 0;
            n[k] = 0;
        }
    }
};
MtpProf g_mp;

// STRATA_VERIFY_NODES=1 also lists the draft graphs' nodes (kernel names on HIP; counts on CUDA)
void mtp_list_nodes(cudaGraph_t graph, const char* what) {
    if (std::getenv("STRATA_VERIFY_NODES") == nullptr || graph == nullptr) return;
#if defined(STRATA_GPU_METAL)
    (void) what;    // Metal has no graph nodes to list
#else
#if defined(STRATA_USE_HIP)
    using NodeT = hipGraphNode_t;
    using NodeTypeT = hipGraphNodeType;
#define MTP_GET_NODES hipGraphGetNodes
#define MTP_NODE_TYPE hipGraphNodeGetType
#else
    using NodeT = cudaGraphNode_t;
    using NodeTypeT = cudaGraphNodeType;
#define MTP_GET_NODES cudaGraphGetNodes
#define MTP_NODE_TYPE cudaGraphNodeGetType
#endif
    size_t nn = 0;
    MTP_GET_NODES(graph, nullptr, &nn);
    std::vector<NodeT> nodes(nn);
    MTP_GET_NODES(graph, nodes.data(), &nn);
    std::vector<std::pair<std::string, int>> kinds;
    for (NodeT nd : nodes) {
        NodeTypeT ty;
        MTP_NODE_TYPE(nd, &ty);
        std::string name = "type" + std::to_string((int) ty);
#if defined(STRATA_USE_HIP) && !defined(_WIN32)
        if (ty == hipGraphNodeTypeKernel) {
            hipKernelNodeParams kp{};
            if (hipGraphKernelNodeGetParams(nd, &kp) == hipSuccess && kp.func != nullptr) {
                const char* fn = hipKernelNameRefByPtr(kp.func, nullptr);
                if (fn != nullptr) name = fn;
            }
        }
#elif defined(STRATA_USE_HIP)
        if (ty == hipGraphNodeTypeKernel) name = "kernel";
#else
        if (ty == cudaGraphNodeTypeKernel) name = "kernel";
#endif
        bool found = false;
        for (auto& k : kinds)
            if (k.first == name) { ++k.second; found = true; break; }
        if (!found) kinds.push_back({name, 1});
    }
#undef MTP_GET_NODES
#undef MTP_NODE_TYPE
    std::fprintf(stderr, "strata mtp: the %s graph has %zu nodes:", what, nn);
    for (auto& k : kinds) std::fprintf(stderr, "\n %4d x %.110s", k.second, k.first.c_str());
    std::fprintf(stderr, "\n");
#endif
}

bool mtp_qfuse_hc_on() {
    static const int env = [] {
        // only STRATA_QFUSE_HC (not STRATA_QFUSE, which the gfx1151 table sets): the draft layer's q8_1 images from the hyper-connection
        // read were run on gfx1201 only (#3264), so every other target keeps the separate quantize unless asked
        if (const char* v = std::getenv("STRATA_QFUSE_HC")) return std::atoi(v) != 0 ? 1 : 0;
        return -1;
    }();
    if (env >= 0) return env != 0;
#if defined(STRATA_USE_HIP)
    static int per_dev[64];
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;
    if (!per_dev[dev]) {
        cudaDeviceProp p;
        per_dev[dev] = cudaGetDeviceProperties(&p, dev) == cudaSuccess &&
                       strata::kernels::gfx_arch_is_gfx12(p.gcnArchName) ? 2 : 1;
    }
    return per_dev[dev] == 2;
#else
    return false;
#endif
}

bool mtp_fuse_head_gr_on() {
    static const bool on = [] {
        if (const char* v = std::getenv("STRATA_MTP_FUSE_HEAD_GR")) return std::atoi(v) != 0;
        if (const char* v = std::getenv("STRATA_FUSE_HEAD_GR")) return std::atoi(v) != 0;
#if defined(STRATA_USE_HIP)
        if (strata::core::halo_q4_active() || strata::core::r9700_q4_draft_active()) return true;
#endif
#ifdef STRATA_Q4_OPT
        return strata::core::q4_opt_enabled();
#else
        return false;
#endif
    }();
    return on;
}

bool mtp_head_mix_multi_on() {
#if defined(STRATA_USE_HIP)
    static const bool on = [] {
        const char* v = std::getenv("STRATA_HEAD_MIX_MULTI");   // HIP: opt-in (=1); the gfx12 table sets it
        if (v != nullptr && *v != '\0') return std::atoi(v) != 0;
        return strata::core::halo_q4_active() || strata::core::r9700_q4_draft_active();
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
}  // namespace

// The layer for T rows.  full = false stops after the K/V append (the prompt only needs the cache).
bool MtpDrafter::record_forward(int T, int step_row0, cudaStream_t cs, std::string& err) {
    // step_row0 >= 0: the full layer on step rows [step_row0, +T); step_row0 < 0: K/V only on rows [-1 - step_row0, +T)
    const bool full = step_row0 >= 0;
    if (full && T != 1) { err = "mtp: the full layer runs one row at a time (its attention scratch is sized for one)"; return false; }
    if (!record_front(T, full ? step_row0 : -1 - step_row0, cs, err)) return false;
    return !full || record_rest(step_row0, cs, err);
}

bool MtpDrafter::record_front(int T, int row0, cudaStream_t cs, std::string& err) {
    using namespace strata::kernels;
    const ModelGeometry& g = *g_;
    const int64_t N = g.n_embd, HC = g.hc, NH = g.n_head, HD = g.head_dim, NKV = g.n_head_kv;
    const QsaShapes s = shapes_of(g);
    const int32_t* step = step_ + row0 * 4;
    const int32_t* pos = pos_ + row0 * NH;
    // --mtp-q4: each projection's format and weights for this pass (Q8_0 unless the Q4_0 copies exist)
    int wt_fc_embedding, wt_fc_hidden, wt_k_proj, wt_v_proj;
    const void* wp_fc_embedding = wq("fc_embedding.weight", wt_fc_embedding);
    const void* wp_fc_hidden = wq("fc_hidden.weight", wt_fc_hidden);
    const void* wp_k_proj = wq("self_attn.k_proj.weight", wt_k_proj);
    const void* wp_v_proj = wq("self_attn.v_proj.weight", wt_v_proj);
    try {
        // ---- the two input branches
        const WeightRef* we = wt_->find("token_embd.weight");
        if (!we) { err = "mtp: token_embd.weight is missing"; return false; }
        g_mp.stamp(0, cs);
        auto record_embed_branch = [&](cudaStream_t e_cs, uint8_t* e_xq) {
            if (const NativeEmbed* ne = native_embed()) {   // plan v0.3 P6: the GGUF-form table
                ne->gather_dev(tok_, T, emb_, e_cs);
            } else {
                const auto* codes = (const uint8_t*) we->data;
                const auto* scales = (const float*) (codes + we->codes_bytes);
                const auto* offsets = we->has_offset ? (const float*) (codes + we->codes_bytes + we->scales_bytes) : nullptr;
                embedding_gather_dev(codes, scales, offsets, tok_, T, we->ne0, we->code_bits, we->code_bias, we->group_elems,
                                     (uint64_t) (we->ne0 / (8 / we->code_bits)), (uint64_t) (we->ne0 / we->group_elems), emb_, e_cs);
            }
            native_qsa_rms_norm_weighted(emb_, f32("pre_fc_norm_embedding.weight"), en_, (int) N, T, EPS, e_cs);
            native_quantize_q8_1(en_, e_xq, (int) N, T, e_cs);
            native_mmvq(wt_fc_embedding, wp_fc_embedding, e_xq, e2_, (int) N, (int) N, T, e_cs);
        };
        auto record_hidden_branch = [&](cudaStream_t h_cs, uint8_t* h_xq) {
            if (hnorm_stream_)   // --mtp-hnorm stream: one RMS per stream, each scaled by its slice of the weight
                native_qsa_rms_norm_grouped(Rin_, f32("pre_fc_norm_hidden.weight"), hn_, (int) N, (int) HC, (int) (T * HC), EPS, h_cs);
            else
                native_qsa_rms_norm_weighted(Rin_, f32("pre_fc_norm_hidden.weight"), hn_, (int) (HC * N), T, EPS, h_cs);
            for (int c0 = 0; c0 < T * HC; c0 += 8) {
                const int nc = (int) std::min<int64_t>(8, T * HC - c0);
                native_quantize_q8_1(hn_ + (size_t) c0 * N, h_xq, (int) N, nc, h_cs);
                native_mmvq(wt_fc_hidden, wp_fc_hidden, h_xq, h2_ + (size_t) c0 * N, (int) N, (int) N, nc, h_cs);
            }
        };
        if (dual_stream_active() && !have_pre_rec_) {
            // STRATA_MTP_DUAL_STREAM=1: overlap embed+fc_embedding on side_ (using xq2_) with hnorm+fc_hidden on cs (using xq_)
            if (cudaEventRecord(sh_fork_, cs) != cudaSuccess || cudaStreamWaitEvent(side_, sh_fork_, 0) != cudaSuccess) {
                err = "mtp: dual-stream input fork failed";
                return false;
            }
            record_embed_branch(side_, xq2_);
            if (cudaEventRecord(sh_join_, side_) != cudaSuccess) {
                err = "mtp: dual-stream input join record failed";
                return false;
            }
            record_hidden_branch(cs, xq_);
            if (cudaStreamWaitEvent(cs, sh_join_, 0) != cudaSuccess) {
                err = "mtp: dual-stream input join wait failed";
                return false;
            }
            g_mp.stamp(1, cs);
            add_streams_broadcast(h2_, e2_, R_, N, (int) HC, T, cs);
            g_mp.stamp(2, cs);
        } else {
            record_embed_branch(cs, xq_);
            g_mp.stamp(1, cs);
            if (!have_pre_rec_) record_hidden_branch(cs, xq_);
            add_streams_broadcast(h2_, e2_, R_, N, (int) HC, T, cs);
            g_mp.stamp(2, cs);
        }
        // ---- the attention hyper-connection
        const bool qfuse_hc = mtp_qfuse_hc_on();
        bool q8_attn = true;
        constexpr int kGrChunk = kFusedGrWideT < 64 ? kFusedGrWideT : 64;
        for (int t0 = 0; t0 < T; t0 += kGrChunk) {
            const int nt = std::min(kGrChunk, T - t0);
            FusedGrArgs fa[kGrChunk];
            for (int k = 0; k < nt; ++k) {
                const int t = t0 + k;
                fa[k].R = R_ + (size_t) t * HC * N; fa[k].R_out = R_ + (size_t) t * HC * N; fa[k].apply = false;
                fa[k].w_norm = f32("attn_hyper_connection.hc_norm.weight");
                fa[k].w_down = bf16("attn_hyper_connection.input_mix_weight_down.weight");
                fa[k].w_up = bf16("attn_hyper_connection.input_mix_weight_up.weight");
                fa[k].w_inject = bf16("attn_hyper_connection.block_inject_weight.weight");
                fa[k].eps = EPS; fa[k].lo = lo_ + t * g.hc_lr; fa[k].rs = rs_ + t * HC;
                fa[k].inject_out = inj_ + t * HC; fa[k].mixed = mixed_ + t * N;
                if (qfuse_hc) fa[k].q8_mixed = xq_ + (size_t) t * (N / 32) * 36;
            }
            if (!fused_gr_read_multi(fa, nt, xn_, cs)) q8_attn = false;
        }
        g_mp.stamp(3, cs);
        // ---- attention: K/V into the layer's own cache
        if (!q8_attn) native_quantize_q8_1(mixed_, xq_, (int) N, T, cs);
        cudaStream_t kv_cs = cs;
        if (kv_defer_rec_ && dual_stream_active()) {
            // STRATA_MTP_DUAL_STREAM=1: overlap K/V proj + k_norm_rope + kv_append on side_ behind q_proj + q_norm_rope on cs
            if (cudaEventRecord(sh_fork_, cs) != cudaSuccess || cudaStreamWaitEvent(side_, sh_fork_, 0) != cudaSuccess) {
                err = "mtp: dual-stream kv fork failed";
                return false;
            }
            kv_cs = side_;
        }
        if (!(T >= 2 && wt_k_proj == wt_v_proj &&
              native_mmvq_pair(wt_k_proj, wp_k_proj, wp_v_proj, xq_, kcur_, vcur_, (int) N, (int) (NKV * HD), T, kv_cs))) {
            native_mmvq(wt_k_proj, wp_k_proj, xq_, kcur_, (int) N, (int) (NKV * HD), T, kv_cs);
            native_mmvq(wt_v_proj, wp_v_proj, xq_, vcur_, (int) N, (int) (NKV * HD), T, kv_cs);
        }
        // #783 PR-d (stuchapin909): the T tokens' K norm, K/V rotation and K/V append each run once over all T rows
        // (every row is independent; the rope keeps its per-token positions). STRATA_NO_BATCH_KV_STEP=1 appends per token.
        static const bool no_batch_kv = [] {
            const char* v = std::getenv("STRATA_NO_BATCH_KV_STEP");
            return v != nullptr && v[0] != '\0' && v[0] != '0';
        }();
        // #783 PR-f (stuchapin909): the per-head RMSNorm and the rope fused (bit-identical to the pair, rope_parity
        // check 6; STRATA_NO_NORM_ROPE=1 keeps the two; off on HIP until its parity check passes). K rows of one token
        // are consecutive in `pos`, tokens are NH apart, so a one-token window is the fusable case.
        const bool fuse_nr = native_rope_enabled() && native_norm_rope_usable((int) HD, (int) s.n_rot);
        if (T == 1 && fuse_nr) {
            native_qsa_rms_norm_rope(kcur_, (int) HD, f32("self_attn.k_norm.weight"), kcur_, (int) NKV, (int) HD,
                                     (int) s.n_rot, EPS, rope_scaling(), pos, kv_cs);
        } else {
            native_qsa_rms_norm_weighted(kcur_, f32("self_attn.k_norm.weight"), kcur_, (int) HD, (int) (T * NKV), EPS, kv_cs);
            for (int t = 0; t < T; ++t) {
                float* kc = kcur_ + t * NKV * HD;
                if (native_rope_enabled()) native_rope_apply(kc, kc, (int) NKV, (int) HD, (int) s.n_rot, rope_scaling(), pos + t * NH, kv_cs);
                else rope_neox_apply(kc, kc, (int) NKV, (int) HD, (int) s.n_rot, st_.cos_tab, st_.sin_tab, pos + t * NH, kv_cs);
            }
        }
        if (st_.kv_rot) {   // rotated K and V (kv_q4.hpp): Q4_0, and INT8 with STRATA_KV_ROT=1
            fwht256_inplace_cuda(kcur_, (int64_t) T * NKV, kv_cs);
            fwht256_inplace_cuda(vcur_, (int64_t) T * NKV, kv_cs);
        }
        // stored in the state's own format (#293 appended rotated INT8 K/V as Q4_0, into pools INT8 never has)
        if (!no_batch_kv && st_.kv_q4)
            kv_append_q4_steps(st_.k_q4, st_.v_q4, st_.page_table, step, 4, T, kcur_, vcur_, s, kv_cs, &st_.host);
        else if (!no_batch_kv && st_.kv_int8)
            kv_append_q8_steps(st_.k_q, st_.v_q, st_.k_scale, st_.v_scale, st_.page_table, step, 4, kcur_, vcur_,
                               (int) (NKV * HD), T, s, kv_cs, &st_.host);
        else if (!no_batch_kv)
            kv_append_steps(st_.k_pool, st_.v_pool, st_.page_table, step, 4, kcur_, vcur_, (int) (NKV * HD), T, s, kv_cs,
                            &st_.host, st_.storage);
        else
            for (int t = 0; t < T; ++t) {
                if (st_.kv_q4)
                    kv_append_q4_step(st_.k_q4, st_.v_q4, st_.page_table, step + t * 4, kcur_ + t * NKV * HD,
                                      vcur_ + t * NKV * HD, s, kv_cs, &st_.host);
                else if (st_.kv_int8)
                    kv_append_q8_step(st_.k_q, st_.v_q, st_.k_scale, st_.v_scale, st_.page_table, step + t * 4,
                                      kcur_ + t * NKV * HD, vcur_ + t * NKV * HD, s, kv_cs, &st_.host);
                else
                    kv_append_step(st_.k_pool, st_.v_pool, st_.page_table, step + t * 4, kcur_ + t * NKV * HD,
                                   vcur_ + t * NKV * HD, s, kv_cs, &st_.host, st_.storage);
            }
        if (kv_cs == side_) {
            if (cudaEventRecord(sh_join_, side_) != cudaSuccess) {
                err = "mtp: dual-stream kv join record failed";
                return false;
            }
            kv_pending_ = true;
        }
        g_mp.stamp(4, cs);
    } catch (const std::exception& e) {
        err = std::string("mtp: ") + e.what();
        return false;
    }
    return true;
}

void MtpDrafter::norm_rope(float* data, const float* gamma, int rows, int cols, const int32_t* p, cudaStream_t cs) {
    using namespace strata::kernels;
    const QsaShapes s = shapes_of(*g_);
    native_qsa_rms_norm_weighted(data, gamma, data, cols, rows, EPS, cs);
    if (native_rope_enabled()) native_rope_apply(data, data, rows, cols, (int) s.n_rot, rope_scaling(), p, cs);
    else rope_neox_apply(data, data, rows, cols, (int) s.n_rot, st_.cos_tab, st_.sin_tab, p, cs);
}

bool MtpDrafter::record_rest(int step_row, cudaStream_t cs, std::string& err) {
    using namespace strata::kernels;
    if (!decode_ready(err)) return false;   // this is the 512 experts' only reader
    const ModelGeometry& g = *g_;
    SessionState& ss = *ss_;
    const int T = 1;
    const int64_t N = g.n_embd, HC = g.hc, K = ss.k, NH = g.n_head, HD = g.head_dim;
    const QsaShapes s = shapes_of(g);
    const GrShapes gs{g.n_embd, g.hc, g.hc_lr};
    const int32_t* step = step_ + step_row * 4;
    const int32_t* pos = pos_ + step_row * NH;
    // --mtp-q4: the q and o projections' format and weights (Q8_0 unless the Q4_0 copies exist)
    int wt_q_proj, wt_o_proj;
    const void* wp_q_proj = wq("self_attn.q_proj.weight", wt_q_proj);
    const void* wp_o_proj = wq("self_attn.o_proj.weight", wt_o_proj);
    const bool fuse_nr = native_rope_enabled() && native_norm_rope_usable((int) HD, (int) s.n_rot);   // #783 PR-f
    try {
        // ---- dense attention over every cell
        const void* q_xq = q_in_xq2_ ? (const void*) xq2_ : (const void*) xq_;
        native_mmvq(wt_q_proj, wp_q_proj, q_xq, qfull_, (int) N, (int) (NH * 2 * HD), T, cs);
        // all T tokens' q rows at once (the rows of token t sit at pos[t * NH ..], so row r reads pos[r])
        if (fuse_nr) {
            native_qsa_rms_norm_rope(qfull_, (int) (2 * HD), f32("self_attn.q_norm.weight"), qcur_, (int) (T * NH),
                                     (int) HD, (int) s.n_rot, EPS, rope_scaling(), pos, cs);
        } else {
            if (cudaMemcpy2DAsync(qcur_, (size_t) HD * 4, qfull_, (size_t) HD * 2 * 4, (size_t) HD * 4,
                                  (size_t) (T * NH), cudaMemcpyDeviceToDevice, cs) != cudaSuccess) {
                err = "mtp: q split failed";
                return false;
            }
            norm_rope(qcur_, f32("self_attn.q_norm.weight"), (int) (T * NH), (int) HD, pos, cs);
        }
        if (st_.kv_rot) fwht256_inplace_cuda(qcur_, (int64_t) T * NH, cs);
        if (kv_pending_) {
            if (cudaStreamWaitEvent(cs, sh_join_, 0) != cudaSuccess) {
                err = "mtp: dual-stream kv join wait failed";
                return false;
            }
            kv_pending_ = false;
            q_in_xq2_ = false;
        }
        g_mp.stamp(5, cs);
        const QsaAttnPools pools = qsa_attn_pools(st_);
        if (mtp_sparse_kv_on_ && d_qsa_sel_ != nullptr && m_qsa_floor_ != nullptr)
            df2_mtp_qsa_sparse_ids(const_cast<int32_t*>(step), T, d_qsa_sel_, 2064, mtp_sparse_k_, mtp_local_win_, ident_, cap_, m_qsa_floor_, cs);
        else if (floor_on_ && m_floor_ != nullptr)   // KVA: the window (or every cell) from the first real draft cell on
            window_ids_floor(const_cast<int32_t*>(step), T, window_ > 0 ? (int) window_ : 0x7fffffff, ident_, cap_, m_floor_, cs);
        else if (window_ > 0) window_ids(const_cast<int32_t*>(step), T, (int) window_, ident_, cap_, cs);
        // STRATA_QSA_SPLIT_ATTN=1: the draft layer's attention over its window, split the same way
        static const bool split_attn = [] {
            const char* v = std::getenv("STRATA_QSA_SPLIT_ATTN");
            if (v != nullptr && v[0] != '\0') return std::atoi(v) != 0;
            return strata::core::r9700_q4_draft_active();
        }();
        if (!(split_attn && qsa_decode_attn_split(qcur_, pools, ident_, step, cap_, s, attn_scratch_, (uint64_t) attn_scratch_floats_, attn_, T, cs)))
        qsa_decode_attn_batch(qcur_, pools, ident_, step, cap_, s, attn_scratch_, attn_, T, cs);
        if (st_.kv_rot) fwht256_inplace_cuda(attn_, (int64_t) T * NH, cs);
        g_mp.stamp(6, cs);
        native_qsa_gate_apply(attn_, qfull_, attn32_, (int) (T * NH), (int) HD, cs);
        native_quantize_q8_1(attn32_, xq_, (int) (NH * HD), T, cs);
        native_mmvq(wt_o_proj, wp_o_proj, xq_, bo_, (int) (NH * HD), (int) N, T, cs);
        g_mp.stamp(7, cs);
        // ---- the MLP hyper-connection (the attention write folded in)
        const bool qfuse_hc = mtp_qfuse_hc_on();
        bool q8_mlp = false;
        {
            FusedGrArgs fa[kFusedGrWideT];
            for (int t = 0; t < T; ++t) {
                fa[t].R = R_ + (size_t) t * HC * N; fa[t].R_out = R_ + (size_t) t * HC * N; fa[t].apply = true;
                fa[t].bo_prev = bo_ + t * N; fa[t].inj_prev = inj_ + t * HC;
                fa[t].w_norm = f32("mlp_hyper_connection.hc_norm.weight");
                fa[t].w_down = bf16("mlp_hyper_connection.input_mix_weight_down.weight");
                fa[t].w_up = bf16("mlp_hyper_connection.input_mix_weight_up.weight");
                fa[t].w_inject = bf16("mlp_hyper_connection.block_inject_weight.weight");
                fa[t].eps = EPS; fa[t].lo = lo_ + t * g.hc_lr; fa[t].rs = rs_ + t * HC;
                fa[t].inject_out = inj2_ + t * HC; fa[t].mixed = mixed_ + t * N;
                if (qfuse_hc) fa[t].q8_mixed = (native_experts_ ? hit_xq_ : xq_) + (size_t) t * (N / 32) * 36;
            }
            q8_mlp = fused_gr_read_multi(fa, T, xn_, cs);
        }
        g_mp.stamp(8, cs);
        // ---- MoE: router, the 512 resident experts, the shared expert (on a branch beside them on CUDA), the
        // combine, the write
        NativeSharedWeights nsw;
        nsw.gate_data = wq("mlp.shared_expert.gate_proj.weight", nsw.gate_type);
        nsw.up_data = wq("mlp.shared_expert.up_proj.weight", nsw.up_type);
        nsw.down_data = wq("mlp.shared_expert.down_proj.weight", nsw.down_type);
        nsw.q8_1 = xq_;   // the routed experts read hit_xq_
        if (q8_mlp && T == 1) nsw.x_q8_1 = native_experts_ ? hit_xq_ : xq_;
        const SForm none{};
        const bool need_bf16_x = !shared_expert_native_bf16_enabled();
        const bool fuse_head_gr = mtp_fuse_head_gr_on() && strata::kernels::fused_gr_supported(g_->n_embd, g_->hc, g_->hc_lr);
        const bool head_mix_multi_on = mtp_head_mix_multi_on();
        // the shared expert only reads mixed_ and its Q8_1 input (hit_xq_ with the native experts, which only read it
        // too) and writes shared_ and its xq_ scratch: a branch beside the router and the routed experts, joined before
        // the combine (CUDA; HIP keeps one stream: STRATA_MTP_SHARED_BRANCH=0 does too)
        static const bool branch_on = [] {
#if defined(STRATA_USE_HIP)
            return false;
#else
            const char* v = std::getenv("STRATA_MTP_SHARED_BRANCH");
            return v == nullptr || std::atoi(v) != 0;
#endif
        }();
        cudaStream_t sh_cs = cs;
        if (branch_on) {
            if (cudaEventRecord(sh_fork_, cs) != cudaSuccess || cudaStreamWaitEvent(side_, sh_fork_, 0) != cudaSuccess) {
                err = "mtp: the shared expert's branch";
                return false;
            }
            sh_cs = side_;
        }
        auto shared_rows = [&]() {
            for (int t = 0; t < T; ++t) {
                if (need_bf16_x) f32_to_bf16_bulk(mixed_ + t * N, x_bf16_, N, sh_cs);
                shared_expert(nullptr, nullptr, x_bf16_, none, nullptr, nullptr, nullptr, none, nullptr, nullptr, nullptr,
                              none, nullptr, nullptr, nullptr, bf16("mlp.shared_expert_gate.weight"), sh_scratch_,
                              shared_ + t * N, N, g.n_ff, 32, sh_cs, mixed_ + t * N, &nsw);
            }
        };
        if (branch_on) {
            shared_rows();
            if (cudaEventRecord(sh_join_, side_) != cudaSuccess) { err = "mtp: the shared expert's branch"; return false; }
        }
        // #783 PR-c (stuchapin909): a multi-token window routes in two launches (one router GEMV reading the weight once,
        // one top-10 over all rows - each row bitwise the single-token call) and combines in one
        if (T > 1 && native_router_enabled() && g.n_expert == 512 && K == 10) {
            bf16_gemv_fp32_mmvf_multi(mixed_, N, bf16("mlp.gate.weight"), logits_, g.n_expert, (int) N, (int) g.n_expert, T, cs);
            native_router_top10_multi(logits_, ids_, w_, T, cs);
        }
#ifdef STRATA_Q4_OPT   // qwen4-opt: the q4_lite 256 x 8 router, one launch for the window (T >= 1)
        else if (native_router_enabled() && strata::core::q4_router_fast(g.n_expert, K)) {
            bf16_gemv_fp32_mmvf_multi(mixed_, N, bf16("mlp.gate.weight"), logits_, g.n_expert, (int) N, (int) g.n_expert, T, cs);
            native_router_topk_logits(logits_, ids_, w_, T, cs);
        }
#endif
        else {
        for (int t = 0; t < T; ++t) {
            bf16_gemv_fp32_mmvf(mixed_ + t * N, bf16("mlp.gate.weight"), logits_ + t * g.n_expert, (int) N, (int) g.n_expert, cs);
            if (native_router_enabled() && g.n_expert == 512 && K == 10) native_router_top10(logits_ + t * g.n_expert, ids_ + t * K, w_ + t * K, cs);
            else router_top10(logits_ + t * g.n_expert, 1, (int) g.n_expert, (int) K, ids_ + t * K, w_ + t * K, cs);
        }
        }
        if (rr_res_ != nullptr && rr_margin_ > 0.0f && g.n_expert == 512 && K == 10) {
            try {
                native_route_resident(logits_, ids_, w_, rr_res_, T, rr_margin_, rr_lo_, rr_hi_, nullptr, cs);
            } catch (const std::exception& e) { err = std::string("mtp route-resident: ") + e.what(); return false; }
        }
        g_mp.stamp(9, cs);
#if defined(STRATA_HAVE_Q4S)
        if (q4s_experts_) {
            moe_group_resident(ids_, (int) (T * K), (int) K, experts_, (int64_t) expert_blob_bytes_, grp_ptr_,
                               grp_start_, grp_counts_, hit_dst_, hit_slot_, cs);
            strata::kernels::q4s_fwht128(mixed_, q4s_xr_, T, (int) N, cs);
            strata::kernels::q4s_expert_grouped(grp_ptr_, grp_start_, grp_counts_, hit_dst_, hit_slot_,
                                                (int64_t) T * K, (int64_t) T * K, q4s_xr_, hit_scratch_, parts_,
                                                (int) N, (int) g.n_ff, cs);
        } else if (native_experts_) {
#else
        if (native_experts_) {
#endif
            moe_group_resident(ids_, (int) (T * K), (int) K, experts_, (int64_t) expert_layout_.bytes, grp_ptr_,
                               grp_start_, grp_counts_, hit_dst_, hit_slot_, cs);
            if (!q8_mlp) native_quantize_q8_1(mixed_, hit_xq_, (int) N, T, cs);
            native_expert_grouped(expert_layout_, grp_ptr_, grp_start_, grp_counts_, hit_dst_, hit_slot_,
                                  (int64_t) T * K, (int64_t) T * K, hit_xq_, hit_scratch_, parts_, cs);
        } else {
            moe_group_resident(ids_, (int) (T * K), (int) K, experts_, (int64_t) strata::kernels::cpu::BLOB, grp_ptr_,
                               grp_start_, grp_counts_, hit_dst_, hit_slot_, cs);
            quantize_q8_0_scaled(mixed_, hit_xq_, hit_xs_, (int64_t) T * N, cs);
            moe_grouped_s2(grp_ptr_, grp_start_, grp_counts_, hit_dst_, hit_slot_, (int64_t) T * K, (int64_t) T * K, hit_xq_,
                           hit_xs_, hit_scratch_, parts_, cs);
        }
        g_mp.stamp(10, cs);
        if (branch_on) {
            if (cudaStreamWaitEvent(cs, sh_join_, 0) != cudaSuccess) { err = "mtp: the shared expert's join"; return false; }
        } else {
            shared_rows();
        }
        g_mp.stamp(11, cs);
        static const bool no_multi_gr = [] {   // #783 PR-g: STRATA_NO_MULTI_GR=1 keeps the per-token GR calls
            const char* v = std::getenv("STRATA_NO_MULTI_GR");
            return v != nullptr && v[0] != '\0' && v[0] != '0';
        }();
        for (int t = 0; t < T; ++t) {
            if (!(T > 1 && native_moe_combine_enabled())) {
                if (native_moe_combine_enabled())
                    native_moe_combine(parts_ + (size_t) t * K * N, w_ + t * K, shared_ + t * N, y_ + t * N, N, K, cs);
                else
                    moe_combine(parts_ + (size_t) t * K * N, w_ + t * K, shared_ + t * N, y_ + t * N, N, K, cs);
            }
            if (!fuse_head_gr && no_multi_gr)
                gr_write(R_ + (size_t) t * HC * N, y_ + t * N, inj2_ + t * HC, gs, R_ + (size_t) t * HC * N, cs);
        }
        if (T > 1 && native_moe_combine_enabled())
            native_moe_combine_multi(parts_, w_, shared_, y_, N, K, T, cs);
        // #783 PR-g (stuchapin909): the T residual writes in one launch (each token's R, block output and injection are
        // its own, so doing them after the loop changes nothing)
        if (!fuse_head_gr && !no_multi_gr)
            gr_write_multi(R_, y_, inj2_, gs, R_, T, cs);
        g_mp.stamp(12, cs);
        // ---- the final mixer and the main model's head
        bool q8_head = false;
        if (fuse_head_gr) {
            FusedGrArgs fa[kFusedGrWideT];
            for (int t = 0; t < T; ++t) {
                fa[t].R = R_ + (size_t) t * HC * N; fa[t].R_out = R_ + (size_t) t * HC * N; fa[t].apply = true;
                fa[t].bo_prev = y_ + t * N; fa[t].inj_prev = inj2_ + t * HC;
                fa[t].w_norm = f32("hyper_connection_mixer.hc_norm.weight");
                fa[t].w_down = bf16("hyper_connection_mixer.input_mix_weight_down.weight");
                fa[t].w_up = bf16("hyper_connection_mixer.input_mix_weight_up.weight");
                fa[t].w_inject = nullptr;
                fa[t].eps = EPS; fa[t].lo = lo_ + t * g.hc_lr; fa[t].rs = rs_ + t * HC;
                fa[t].inject_out = dummy_inj_; fa[t].mixed = sample_ + t * N;
                if (qfuse_hc) fa[t].q8_mixed = xq_ + (size_t) t * (N / 32) * 36;
            }
            q8_head = fused_gr_read_multi(fa, T, xn_, cs);
        } else if (head_mix_multi_on) {
            // the window's rows in one read (STRATA_HEAD_MIX_MULTI=0 keeps gr_read per row): bitwise the same sums
            FusedGrArgs fa[kFusedGrWideT];
            for (int t = 0; t < T; ++t) {
                fa[t].R = R_ + (size_t) t * HC * N; fa[t].R_out = R_ + (size_t) t * HC * N; fa[t].apply = false;
                fa[t].w_norm = f32("hyper_connection_mixer.hc_norm.weight");
                fa[t].w_down = bf16("hyper_connection_mixer.input_mix_weight_down.weight");
                fa[t].w_up = bf16("hyper_connection_mixer.input_mix_weight_up.weight");
                fa[t].eps = EPS; fa[t].lo = lo_ + t * g.hc_lr; fa[t].rs = rs_ + t * HC; fa[t].mixed = sample_ + t * N;
                if (qfuse_hc) fa[t].q8_mixed = xq_ + (size_t) t * (N / 32) * 36;
            }
            q8_head = fused_gr_read_multi(fa, T, xn_, cs);
        } else {
            for (int t = 0; t < T; ++t)
                gr_read(R_ + (size_t) t * HC * N, f32("hyper_connection_mixer.hc_norm.weight"),
                        bf16("hyper_connection_mixer.input_mix_weight_down.weight"),
                        bf16("hyper_connection_mixer.input_mix_weight_up.weight"), nullptr, EPS, gs, own_gr_,
                        sample_ + t * N, dummy_inj_, cs);
        }
        g_mp.stamp(13, cs);
        bool pre_next_forked = false;
        if (pre_next_rec_ && T == 1 && dual_stream_active()) {
            // STRATA_MTP_DUAL_STREAM=1: overlap next step's hnorm + 4-stream fc_hidden on side_ (reading R_, writing h2_)
            // behind this step's LM head GEMV on cs, avoiding both critical-path latency and the 32 KiB R_ -> Rin_ copy.
            if (cudaEventRecord(sh_fork_, cs) != cudaSuccess || cudaStreamWaitEvent(side_, sh_fork_, 0) != cudaSuccess) {
                err = "mtp: dual-stream pre_next fork failed";
                return false;
            }
            int wt_fc_hidden;
            const void* wp_fc_hidden = wq("fc_hidden.weight", wt_fc_hidden);
            if (hnorm_stream_)
                native_qsa_rms_norm_grouped(R_, f32("pre_fc_norm_hidden.weight"), hn_, (int) N, (int) HC, (int) HC, EPS, side_);
            else
                native_qsa_rms_norm_weighted(R_, f32("pre_fc_norm_hidden.weight"), hn_, (int) (HC * N), 1, EPS, side_);
            for (int c0 = 0; c0 < HC; c0 += 8) {
                const int nc = (int) std::min<int64_t>(8, HC - c0);
                native_quantize_q8_1(hn_ + (size_t) c0 * N, xq2_, (int) N, nc, side_);
                native_mmvq(wt_fc_hidden, wp_fc_hidden, xq2_, h2_ + (size_t) c0 * N, (int) N, (int) N, nc, side_);
            }
            if (cudaEventRecord(sh_join_, side_) != cudaSuccess) {
                err = "mtp: dual-stream pre_next join record failed";
                return false;
            }
            pre_next_forked = true;
        }
        if (!q8_head) native_quantize_q8_1(sample_, xq_, (int) N, T, cs);
        const bool sub = dhead_ != nullptr;
        const int64_t nv = sub ? active_dvocab(tier_rec_) : n_vocab_;
        native_mmvq(sub ? dhead_type_ : head_->type(), sub ? dhead_ : head_->weights(), xq_, head_logits_, (int) N,
                    (int) nv, T, cs);
        if (pre_next_forked) {
            if (cudaStreamWaitEvent(cs, sh_join_, 0) != cudaSuccess) {
                err = "mtp: dual-stream pre_next join wait failed";
                return false;
            }
        }
        g_mp.stamp(14, cs);
        float* const r_dst = pre_next_forked ? nullptr : Rin_;
        if (coupled_rec_) {
            // coupled draft sampling: the target's chain and Philox draw for the row that will verify this draft
            // (counter = this cell + 1, from its step record), penalties over the ring; T == 1 (full layer)
            if (m_q_ != nullptr) {   // STRATA_SPEC_PROB: a draw from q with its own stream, and q's list for the verifier
#if !defined(STRATA_USE_HIP) && !defined(STRATA_GPU_METAL) && defined(CUDART_VERSION)
                const MtpCondTail* cond_ptr = (cond_tail_.handle != 0ull) ? &cond_tail_ : nullptr;
                if (mtp_fast_prob_sample_env() && T == 1 &&
                    spec_draft_sample_select(head_logits_, (int) nv, sub ? dvocab_ : nullptr, sub ? dinv_ : nullptr,
                                             (int) n_vocab_, cparams_, cring_, kCoupledHistCap, coupled_j_, step,
                                             cscratch_, R_, HC * N, row_ + 1, r_dst, tok_, out_ids_, probs_, m_q_,
                                             m_out_, m_prob_, spec_gate_pick(), spec_draft_temp_scale(), cs, cond_ptr)) {
                    fused_select_done_ = true;
                    if (cond_ptr != nullptr) cond_gate_fused_ = true;
                    return true;
                }
#endif
                spec_draft_sample(head_logits_, (int) nv, sub ? dvocab_ : nullptr, sub ? dinv_ : nullptr, (int) n_vocab_,
                                  cparams_, cring_, kCoupledHistCap, coupled_j_, step, cscratch_, out_ids_, probs_, m_q_,
                                  spec_gate_pick(), spec_draft_temp_scale(), cs);
            } else {
                coupled_draft_sample(head_logits_, (int) nv, sub ? dvocab_ : nullptr, sub ? dinv_ : nullptr, (int) n_vocab_,
                                     cparams_, cring_, kCoupledHistCap, coupled_j_, step, cscratch_, out_ids_, probs_, cs);
            }
            return true;
        }
#if !defined(STRATA_USE_HIP) && !defined(STRATA_GPU_METAL) && !defined(STRATA_HIP_GFX906)
        [[maybe_unused]] static const bool fuse_pick_env = [] {
            const char* v = std::getenv("STRATA_MTP_FUSE_PICK");
            return v == nullptr || std::atoi(v) != 0;
        }();
#if defined(CUDART_VERSION)
        if (T == 1 && select_j_ >= 0 && cond_tail_.handle != 0ull && fuse_pick_env && arg_scratch_ != nullptr &&
            mtp_greedy_select_prob_cond(head_logits_, (int) nv, sub ? dvocab_ : nullptr,
                                        R_, HC * N, row_ + 1, r_dst, out_ids_, probs_,
                                        tok_, m_out_, select_j_, m_prob_, arg_scratch_, &cond_tail_, cs)) {
            fused_select_done_ = true;
            cond_gate_fused_ = true;
            g_mp.stamp(15, cs);
        } else
#endif
#if defined(STRATA_Q4_OPT)
        if (T == 1 && select_j_ >= 0 && strata::core::q4_opt_enabled() && fuse_pick_env && arg_scratch_ != nullptr) {
            mtp_greedy_select_prob(head_logits_, (int) nv, sub ? dvocab_ : nullptr,
                                   R_, HC * N, row_ + 1, r_dst, out_ids_, probs_,
                                   tok_, m_out_, select_j_, m_prob_, arg_scratch_, cs);
            fused_select_done_ = true;
            g_mp.stamp(15, cs);
        } else
#endif
#endif
        {
        if (argmax_rows_wanted()) {
            argmax_rows(head_logits_, T, (int) nv, arg_scratch_, out_ids_, cs);
        } else {
            SamplerParams sp;
            sp.greedy = true;
            sp.temperature = 0.0f;
            sample_tokens(head_logits_, T, (int) nv, nullptr, 0, sp, out_ids_, cs);
        }
        if (multi_block_head_ops()) row_top_prob_split(head_logits_, T, (int) nv, out_ids_, probs_, top_scratch_, cs);
        else row_top_prob(head_logits_, T, (int) nv, out_ids_, probs_, cs);
        if (sub) map_ids(out_ids_, dvocab_, T, cs);
        g_mp.stamp(15, cs);
        }
    } catch (const std::exception& e) {
        err = std::string("mtp: ") + e.what();
        return false;
    }
    return true;
}

namespace {
bool finish_capture(cudaStream_t cs, bool ok, cudaGraphExec_t& exec, const char* what, std::string& err) {
    cudaGraph_t graph = nullptr;
    const cudaError_t ce = cudaStreamEndCapture(cs, &graph);
    if (!ok) {
        if (graph) cudaGraphDestroy(graph);
        return false;
    }
    cudaGraphExec_t got = nullptr;   // (a failed instantiate leaves nothing in the member)
    const cudaError_t ie = ce != cudaSuccess ? ce : cudaGraphInstantiate(&got, graph, 0);
    if (ie != cudaSuccess) {
        if (graph) cudaGraphDestroy(graph);
        err = std::string("mtp: ") + what + " capture: " + cudaGetErrorString(ie);   // the status that failed
        return false;
    }
    exec = got;
    mtp_list_nodes(graph, what);
    cudaGraphDestroy(graph);
    // an explicit upload: the first launch's implicit one blocked behind a device-side spin (verify.cpp); only a warm-up,
    // so a failure (no VRAM left) is cleared and the first launch uploads it
    if (cudaGraphUpload(exec, cs) != cudaSuccess || cudaStreamSynchronize(cs) != cudaSuccess) (void) cudaGetLastError();
    return true;
}
}  // namespace

static_assert(strata::kernels::kQsaAttnMaxSlots < strata::core::kMtpGraphT, "the drafter graph arrays must cover every window width the KQP switches allow");

bool MtpDrafter::capture_prefill(int T, std::string& err) {
    if (T < 1 || T >= kMtpGraphT) { err = "mtp: prefill window out of range"; return false; }
    if (prefill_exec_[T]) return true;
    using namespace strata::kernels;
    if (cudaStreamBeginCapture(cs_, cudaStreamCaptureModeThreadLocal) != cudaSuccess) { err = "mtp: begin capture"; return false; }
    copy_i32_from_mapped(tok_, m_tok_, T, cs_);
    copy_i32_from_mapped(step_, m_step_, (int64_t) T * 4, cs_);
    copy_i32_from_mapped(pos_, m_pos_, (int64_t) T * g_->n_head, cs_);
    const bool ok = record_forward(T, -1, cs_, err);   // K/V only, rows [0, T)
    return finish_capture(cs_, ok, prefill_exec_[T], "prefill", err);
}

bool MtpDrafter::capture_prefill_dev(int T, std::string& err) {
    if (T < 1 || T >= kMtpGraphT) { err = "mtp: prefill window out of range"; return false; }
    if (prefill_dev_exec_[T]) return true;
    if (cudaStreamBeginCapture(cs_, cudaStreamCaptureModeThreadLocal) != cudaSuccess) { err = "mtp: begin capture"; return false; }
    const bool ok = record_forward(T, -1, cs_, err);   // K/V only, rows [0, T); tok_/step_/pos_ filled before launch
    return finish_capture(cs_, ok, prefill_dev_exec_[T], "prefill (device inputs)", err);
}

bool MtpDrafter::record_round_body(int T, bool coupled, cudaStream_t cs, std::string& err) {
    using namespace strata::kernels;
    struct Guard {
        MtpDrafter& d;
        ~Guard() {
            d.coupled_rec_ = false;
            d.select_j_ = -1;
            d.fused_select_done_ = false;
            d.kv_defer_rec_ = false;
            d.kv_pending_ = false;
            d.q_in_xq2_ = false;
            g_mp.base = -1;
        }
    } guard{*this};
    const int64_t HCN = g_->hc * g_->n_embd;
    g_mp.base = 0;
    bool ok = true;
    // coupled: the request's chain and the penalty history's base, for this round's drafts
    if (coupled) coupled_draft_stage(m_cparams_, m_chist_, cparams_, cring_, kCoupledHistCap, cs);
    // the catch-up: the layer's front for the window's T cells (their K/V), then its rest for row a only, on row
    // a's intermediates copied to row 0, at the cell the host staged in step row 2*max_t - 1; the draft chain is
    // one graph per step (`capture_step`) so the host can stop it when a draft is unlikely
    const int ra = 2 * max_t_ - 1;
    const int64_t N = g_->n_embd, NH = g_->n_head;
    if (cond_all_rows_ && d_cum_ != nullptr && m_gate_ != nullptr) {
        // STRATA_MTP_COND_GRAPH=1: hoist all 2*max_t step/pos rows + gate thresholds into one coalesced mapped read
        // so conditional chain steps 1..max_steps-1 never pay per-step mapped PCIe copies.
        const MappedCopy in[6] = {{tok_, m_tok_, T}, {step_, m_step_, (int64_t) 2 * max_t_ * 4},
                                  {pos_, m_pos_, (int64_t) 2 * max_t_ * NH}, {row_, m_row_, 2},
                                  {Rin_, window_R_, T * HCN}, {d_cum_ + 1, m_gate_, 2}};
        copy_from_mapped_multi(in, 6, cs);
    } else {
        // the draft round's seven inputs in one launch (STRATA_MTP_MULTI_COPY=0 keeps the separate copies)
        const MappedCopy in[7] = {{tok_, m_tok_, T}, {step_, m_step_, (int64_t) 2 * T * 4}, {pos_, m_pos_, 2 * T * NH},
                                  {row_, m_row_, 2}, {Rin_, window_R_, T * HCN}, {step_ + ra * 4, m_step_ + ra * 4, 4},
                                  {pos_ + ra * NH, m_pos_ + ra * NH, NH}};
        copy_from_mapped_multi(in, 7, cs);
    }
    kv_defer_rec_ = dual_stream_active();
    kv_pending_ = false;
    q_in_xq2_ = false;
    ok = record_front(T, 0, cs, err);
    kv_defer_rec_ = false;
    if (ok) {
        if (T > 1) {
            copy_row_to_first(row_, R_, HCN, inj_, g_->hc, mixed_, N, cs);
            uint8_t* const q_dst = kv_pending_ ? xq2_ : xq_;
            native_quantize_q8_1(mixed_, q_dst, (int) N, 1, cs);
            q_in_xq2_ = kv_pending_;
        }
        coupled_rec_ = coupled;
        coupled_j_ = 0;
        select_j_ = coupled ? -1 : 0;
        fused_select_done_ = false;
        ok = record_rest(ra, cs, err);
        coupled_rec_ = false;
        select_j_ = -1;
    }
    if (ok && m_top4_tok_ != nullptr && !coupled && strata::core::r9700_q4_draft_active()) {
        const bool sub_t4 = dhead_ != nullptr;
        mtp_top4_prob(head_logits_, (int) (sub_t4 ? n_dvocab_ : n_vocab_), sub_t4 ? dvocab_ : nullptr,
                      m_top4_tok_, m_top4_prob_, cs, top4_scratch_);
    }
    if (ok && !fused_select_done_) mtp_select(R_, HCN, out_ids_, row_ + 1, Rin_, tok_, m_out_, 0, cs, probs_, m_prob_);
    fused_select_done_ = false;
    if (ok) g_mp.stamp(16, cs);
    g_mp.base = -1;
    if (ok && force_on_ && !coupled) force_token(tok_, m_force_, 0, cs);   // chain_launch: step 1's input
    return ok;
}

bool MtpDrafter::record_step_body(int j, bool coupled, cudaStream_t cs, std::string& err) {
    using namespace strata::kernels;
    struct Guard {
        MtpDrafter& d;
        ~Guard() {
            d.coupled_rec_ = false;
            d.select_j_ = -1;
            d.fused_select_done_ = false;
            d.kv_defer_rec_ = false;
            d.kv_pending_ = false;
            d.q_in_xq2_ = false;
            g_mp.base = -1;
        }
    } guard{*this};
    const int64_t HCN = g_->hc * g_->n_embd;
    const int row = max_t_ + j - 1;
    if (cond_copy_records_) {
        const MappedCopy in[2] = {{step_ + row * 4, m_step_ + row * 4, 4},
                                  {pos_ + row * g_->n_head, m_pos_ + row * g_->n_head, g_->n_head}};
        copy_from_mapped_multi(in, 2, cs);
    }
    coupled_rec_ = coupled;
    coupled_j_ = j;
    select_j_ = coupled ? -1 : j;
    fused_select_done_ = false;
    kv_defer_rec_ = dual_stream_active();
    kv_pending_ = false;
    q_in_xq2_ = false;
    g_mp.base = j < kMpGraphs ? j : -1;
    bool ok = record_forward(1, row, cs, err);
    kv_defer_rec_ = false;
    coupled_rec_ = false;
    select_j_ = -1;
    if (ok && m_top4_tok_ != nullptr && !coupled && j >= 0 && j < kTop4MaxSteps && strata::core::r9700_q4_draft_active()) {
        const bool sub_t4 = dhead_ != nullptr;
        mtp_top4_prob(head_logits_, (int) (sub_t4 ? n_dvocab_ : n_vocab_), sub_t4 ? dvocab_ : nullptr,
                      m_top4_tok_ + j * 4, m_top4_prob_ + j * 4, cs, top4_scratch_);
    }
    if (ok && !fused_select_done_) mtp_select(R_, HCN, out_ids_, row_ + 1, Rin_, tok_, m_out_, j, cs, probs_, m_prob_);
    fused_select_done_ = false;
    if (ok) g_mp.stamp(16, cs);
    g_mp.base = -1;
    if (ok && force_on_ && !coupled) force_token(tok_, m_force_, j, cs);   // chain_launch: step j+1's input
    return ok;
}

bool MtpDrafter::capture_round(int T, bool coupled, int tier, std::string& err) {
    if (T < 1 || T >= kMtpGraphT || tier < 0 || tier > 1) { err = "mtp: round window out of range"; return false; }
    cudaGraphExec_t& exec = coupled ? round_exec_c_[tier][T] : round_exec_[tier][T];
    if (exec) return true;
    g_mp.init();   // (its allocation before the capture)
    if (cudaStreamBeginCapture(cs_, cudaStreamCaptureModeThreadLocal) != cudaSuccess) { err = "mtp: begin capture"; return false; }
    tier_rec_ = tier;
    have_pre_rec_ = false;
    pre_next_rec_ = dual_stream_active() && !top2_env();
    cond_all_rows_ = false;
    cond_copy_records_ = true;
    cond_tail_ = {};
    cond_gate_fused_ = false;
    const bool ok = record_round_body(T, coupled, cs_, err);
    pre_next_rec_ = false;
    have_pre_rec_ = false;
    tier_rec_ = 0;
    return finish_capture(cs_, ok, exec, coupled ? "round (coupled)" : "round", err);
}

// Chain step j (1..max_t-2): one row at the cell staged in step row `max_t + j - 1`, from the previous step's
// residual and token (left in Rin_[0] / tok_[0] by mtp_select); draft j and its probability to the mapped outputs.
bool MtpDrafter::capture_step(int j, bool coupled, int tier, std::string& err) {
    if (j < 1 || j >= kMtpGraphT || tier < 0 || tier > 1) { err = "mtp: step out of range"; return false; }
    cudaGraphExec_t& exec = coupled ? step_exec_c_[tier][j] : step_exec_[tier][j];
    if (exec) return true;
    g_mp.init();
    if (cudaStreamBeginCapture(cs_, cudaStreamCaptureModeThreadLocal) != cudaSuccess) { err = "mtp: begin capture"; return false; }
    tier_rec_ = tier;
    have_pre_rec_ = dual_stream_active() && !top2_env();
    pre_next_rec_ = dual_stream_active() && !top2_env();
    cond_all_rows_ = false;
    cond_copy_records_ = true;
    cond_tail_ = {};
    cond_gate_fused_ = false;
    const bool ok = record_step_body(j, coupled, cs_, err);
    pre_next_rec_ = false;
    have_pre_rec_ = false;
    tier_rec_ = 0;
    return finish_capture(cs_, ok, exec, coupled ? "step (coupled)" : "step", err);
}

bool MtpDrafter::capture_cond_chain(int T, int max_steps, bool coupled, int tier, cudaGraphExec_t& out_exec, std::string& err) {
    out_exec = nullptr;
#if !defined(STRATA_USE_HIP) && !defined(STRATA_GPU_METAL) && defined(CUDART_VERSION)
#if CUDART_VERSION >= 12040
    static_assert(sizeof(cudaGraphConditionalHandle) == sizeof(unsigned long long),
                  "cudaGraphConditionalHandle must fit in unsigned long long");
    if (cond_disabled_ || max_steps < 2 || max_steps >= 9) return false;
    const int key = (tier << 12) | (coupled ? 1024 : 0) | (T << 4) | max_steps;
    auto it = cond_exec_.find(key);
    if (it != cond_exec_.end() && it->second != nullptr) {
        out_exec = it->second;
        return true;
    }
    if (h_gate_ == nullptr && !mapped(64, (void**) &h_gate_, (void**) &m_gate_)) {
        cond_disabled_ = true;
        return false;
    }
    if (d_cum_ == nullptr && cudaMalloc((void**) &d_cum_, 4 * sizeof(float)) != cudaSuccess) {
        (void) cudaGetLastError();
        cond_disabled_ = true;
        return false;
    }
    cudaGraph_t root_g = nullptr;
    auto reset_flags = [&]() {
        tier_rec_ = 0;
        have_pre_rec_ = false;
        pre_next_rec_ = false;
        cond_all_rows_ = false;
        cond_copy_records_ = true;
        cond_tail_ = {};
        cond_gate_fused_ = false;
    };
    auto cleanup = [&]() {
        reset_flags();
        if (root_g) { cudaGraphDestroy(root_g); root_g = nullptr; }
    };
    auto fail_fallback = [&](const char* stage, cudaError_t e) -> bool {
        cleanup();
        std::fprintf(stderr, "strata mtp: STRATA_MTP_COND_GRAPH fallback at %s (%s); keeping per-step graphs\n",
                     stage, e != cudaSuccess ? cudaGetErrorString(e) : err.c_str());
        (void) cudaGetLastError();
        cond_disabled_ = true;
        err.clear();
        return false;
    };
    // 1. Create root_g and conditional handles for steps 1..max_steps-1.
    cudaError_t e = cudaGraphCreate(&root_g, 0);
    if (e != cudaSuccess) return fail_fallback("create root", e);
    cudaGraphConditionalHandle handles[9] = {};
    for (int j = 1; j < max_steps; ++j) {
        e = cudaGraphConditionalHandleCreate(&handles[j], root_g, 0, cudaGraphCondAssignDefault);
        if (e != cudaSuccess) return fail_fallback("create cond handle", e);
    }
    // 2. Capture round body DIRECTLY into root_g (no child-graph wrapper; hoisted step/pos/gate staging;
    //    fused cudaGraphSetConditional inside step-end kernel when supported, else stream-captured gate fallback).
    e = cudaStreamBeginCaptureToGraph(cs_, root_g, nullptr, nullptr, 0, cudaStreamCaptureModeThreadLocal);
    if (e != cudaSuccess) return fail_fallback("begin round", e);
    tier_rec_ = tier;
    have_pre_rec_ = false;
    pre_next_rec_ = dual_stream_active() && !top2_env();
    cond_all_rows_ = true;
    cond_copy_records_ = true;
    cond_tail_ = {nullptr, d_cum_, (unsigned long long) handles[1], 1};
    cond_gate_fused_ = false;
    bool bok = record_round_body(T, coupled, cs_, err);
    if (bok && !cond_gate_fused_) {
        strata::kernels::mtp_cond_launch_gate(probs_, d_cum_, nullptr, m_out_, 1, 1,
                                              (unsigned long long) handles[1], cs_);
    }
    cudaStreamCaptureStatus cst = cudaStreamCaptureStatusNone;
    const cudaGraphNode_t* raw_deps = nullptr;
    size_t n_deps = 0;
    const cudaError_t de = bok ? mtp_capture_deps(cs_, &cst, &raw_deps, &n_deps) : cudaErrorUnknown;
    std::vector<cudaGraphNode_t> prev_deps;
    if (de == cudaSuccess && raw_deps != nullptr && n_deps > 0) prev_deps.assign(raw_deps, raw_deps + n_deps);
    cudaGraph_t cap_out = nullptr;
    e = cudaStreamEndCapture(cs_, &cap_out);
    if (cap_out != nullptr && cap_out != root_g) cudaGraphDestroy(cap_out);
    if (!bok || de != cudaSuccess || e != cudaSuccess || prev_deps.empty())
        return fail_fallback("end round", e != cudaSuccess ? e : de);
    // 3. Add IF(h_j) nodes and capture each step DIRECTLY into body_g (no child-graph wrapper, no per-step copies).
    for (int j = 1; j < max_steps; ++j) {
        cudaGraphNodeParams cparams{};
        cparams.type = cudaGraphNodeTypeConditional;
        cparams.conditional.handle = handles[j];
        cparams.conditional.type = cudaGraphCondTypeIf;
        cparams.conditional.size = 1;
        cudaGraphNode_t cond_node = nullptr;
#if CUDART_VERSION >= 13000
        e = cudaGraphAddNode(&cond_node, root_g, prev_deps.data(), nullptr, prev_deps.size(), &cparams);
#else
        e = cudaGraphAddNode(&cond_node, root_g, prev_deps.data(), prev_deps.size(), &cparams);
#endif
        if (e != cudaSuccess) return fail_fallback("add cond node", e);
        cudaGraph_t body_g = cparams.conditional.phGraph_out[0];
        e = cudaStreamBeginCaptureToGraph(cs_, body_g, nullptr, nullptr, 0, cudaStreamCaptureModeThreadLocal);
        if (e != cudaSuccess) return fail_fallback("begin step", e);
        tier_rec_ = tier;
        have_pre_rec_ = dual_stream_active() && !top2_env();
        pre_next_rec_ = dual_stream_active() && (j + 1 < max_steps) && !top2_env();
        cond_all_rows_ = false;
        cond_copy_records_ = false;
        if (j + 1 < max_steps) cond_tail_ = {nullptr, d_cum_, (unsigned long long) handles[j + 1], 0};
        else cond_tail_ = {};
        cond_gate_fused_ = false;
        bok = record_step_body(j, coupled, cs_, err);
        if (bok && j + 1 < max_steps && !cond_gate_fused_) {
            strata::kernels::mtp_cond_launch_gate(probs_, d_cum_, nullptr, m_out_, j + 1, 0,
                                                  (unsigned long long) handles[j + 1], cs_);
        }
        cudaGraph_t step_out = nullptr;
        e = cudaStreamEndCapture(cs_, &step_out);
        if (step_out != nullptr && step_out != body_g) cudaGraphDestroy(step_out);
        if (!bok || e != cudaSuccess) return fail_fallback("end step", e);
        prev_deps.assign(1, cond_node);
    }
    cudaGraphExec_t got = nullptr;
    e = cudaGraphInstantiate(&got, root_g, 0);
    if (e != cudaSuccess) return fail_fallback("instantiate", e);
    mtp_list_nodes(root_g, coupled ? "cond chain (coupled)" : "cond chain");
    cleanup();
    if (cudaGraphUpload(got, cs_) != cudaSuccess || cudaStreamSynchronize(cs_) != cudaSuccess) (void) cudaGetLastError();
    cond_exec_[key] = got;
    if (cond_exec_.size() == 1) {
        std::fprintf(stderr, "strata mtp: STRATA_MTP_COND_GRAPH=1 active (CUDA%d conditional graph chain, max_steps=%d; single-card opt-in)\n",
                     device_, max_steps);
    }
    out_exec = got;
    return true;
#endif
#endif
    (void) T; (void) max_steps; (void) coupled; (void) tier; (void) err;
    return false;
}

void MtpDrafter::kv_restore(int64_t upto) {
    const OnDevice on_device(device_);
    drain_pending_const();
    if (st_.kv_mode != 2 || upto <= 0) return;
    // the ring's blocks below `upto`, from the host copy: a checkpoint resume may have left later cells in them
    const strata::kernels::QsaShapes s = shapes_of(*g_);
    const int64_t b1 = (upto + s.page_size - 1) / s.page_size, b0 = std::max<int64_t>(0, b1 - st_.n_slots);
    strata::kernels::kv_ring_restore(qsa_attn_pools(st_), st_.host, qsa_kv_format(st_), b0, b1, st_.n_slots, s, cs_);
    cudaStreamSynchronize(cs_);
}

bool MtpDrafter::prepare_prefill(std::string& err) {
    if (kv_skipped_) { err = "mtp: this drafter owns shared weights only (no private K/V)"; return false; }
    const OnDevice on_device(device_);
    // Pure drafter: Verifier checks every draft token at 0-ULP exact, so running MTP in fast TC mode is 100% lossless.
    const strata::core::KqpFastDraftScope kqp_fast_draft(strata::core::kqp_parallel_active());
    if (!drain_pending(err)) return false;
    const int64_t per_row = 1 + 4 + g_->n_head;
    if (pf_cap_ < (int64_t) max_t_ * per_row) {
        if (pf_dev_) cudaFree(pf_dev_);
        pf_dev_ = nullptr;
        pf_cap_ = 0;
        if (cudaMalloc((void**) &pf_dev_, (size_t) (max_t_ * per_row) * sizeof(int32_t)) != cudaSuccess) {
            err = "mtp prefill: the input records do not fit";
            return false;
        }
        pf_cap_ = max_t_ * per_row;
    }
    for (int T = 1; T <= max_t_; ++T)
        if (!capture_prefill_dev(T, err)) return false;   // (STRATA_MTP_PREFILL_SYNC's loop syncs anyway)
    return true;
}

// STRATA_MTP_PREFILL_SYNC: the prompt pass's per-group loop (see MtpDrafter::prefill); HIP's default
static bool prefill_per_group_sync() {
    static const bool v = [] {
        if (const char* e = std::getenv("STRATA_MTP_PREFILL_SYNC")) return std::atoi(e) != 0;
#if defined(STRATA_USE_HIP)
        return true;
#else
        return false;
#endif
    }();
    return v;
}

bool MtpDrafter::reserve_prefill(int64_t n, std::string& err) {
    if (kv_skipped_) { err = "mtp: this drafter owns shared weights only (no private K/V)"; return false; }
    const OnDevice on_device(device_);
    // Pure drafter: Verifier checks every draft token at 0-ULP exact, so running MTP in fast TC mode is 100% lossless.
    const strata::core::KqpFastDraftScope kqp_fast_draft(strata::core::kqp_parallel_active());
    if (!drain_pending(err)) return false;
    if (prefill_per_group_sync()) {
        for (int T = 1; T <= max_t_; ++T)
            if (!capture_prefill(T, err)) return false;
        return true;
    }
    if (!prepare_prefill(err)) return false;
    const int64_t per_row = 1 + 4 + g_->n_head;
    if (n <= 0) return true;
    // the records' pinned upload slots too (#1996's ring grows a slot at its first larger upload: a pinned free and
    // allocation, which take the driver's lock)
    if (!pf_ring_.reserve((size_t) (n * per_row) * sizeof(int32_t)))
        std::fprintf(stderr, "strata mtp: the prompt records' pinned upload slots could not be reserved (they grow at "
                             "first use)\n");
    if (pf_cap_ >= n * per_row) return true;
    if (pf_dev_) cudaFree(pf_dev_);
    pf_dev_ = nullptr;
    pf_cap_ = 0;
    if (cudaMalloc((void**) &pf_dev_, (size_t) (n * per_row) * sizeof(int32_t)) != cudaSuccess) {
        err = "mtp prefill: the input records do not fit";
        return false;
    }
    pf_cap_ = n * per_row;
    return true;
}

// STRATA_MTP_PREFILL_WIDE=<rows> (opt-in; 32..512, a multiple of 8): the prompt pass's K/V for whole groups of that many
// rows.  The same layer front as record_front(T, row0 < 0) - the same norms, hyper-connection read (in slices of 8), rope and K/V
// append - but the four Q8_0 projections (fc_embedding, fc_hidden, k_proj, v_proj) run on the int8 tile kernels (native_i8_dense_down:
// the activations staged once a tile and reused by its weight rows) instead of native_mmvq, whose multi-column kernel reads every
// column's activations again for every output row (8 columns a pass: 9 x the weight bytes; measured: 2.0 us a row against 0.39 at
// 256 rows).  Same quantization grid (Q8_0 weights, 32-value activation blocks at +-127), the activation scale in FP32 instead of
// FP16 and one float step per 32 values instead of per 8: the K/V differ from the narrow pass at rounding level (measured: rel. rms
// 2.1e-4 per projection), so drafts can differ; the target tokens do not depend on the drafts.  No graph: a group is ~25 launches.
// Rows it does not take (before the first whole group it needs: none; the tail short of a group) are left to the narrow pass:
// *done = the rows from the front this call covered (skipped ones included).  Declines (returns true, *done = 0) for --mtp-q4, a
// shape the tile kernels do not cover, or when its buffers do not fit.
bool MtpDrafter::prefill_wide(const float* R_rows, const int32_t* next_tokens, int64_t n, int64_t cell0, int64_t first_needed, int64_t* done,
                              std::string& err) {
    using namespace strata::kernels;
    *done = 0;
    static const int want = [] {
#if defined(STRATA_GPU_METAL)
        return 0;   // no int8 tile kernels in the Metal build (metal/src/engine/stubs_i8.cpp)
#else
        const char* v = std::getenv("STRATA_MTP_PREFILL_WIDE");
        int w = v != nullptr ? std::atoi(v) : 0;
        if (w <= 0) return 0;
        w = std::max(32, std::min(512, w)) / 8 * 8;
        return w;
#endif
    }();
    if (want <= 0 || wide_.off) return true;
    const ModelGeometry& g = *g_;
    const int64_t N = g.n_embd, HC = g.hc, NH = g.n_head, HD = g.head_dim, NKV = g.n_head_kv, KVN = NKV * HD;
    const QsaShapes s = shapes_of(g);
    int wt[4];
    const void* wp[4] = {wq("fc_embedding.weight", wt[0]), wq("fc_hidden.weight", wt[1]), wq("self_attn.k_proj.weight", wt[2]),
                         wq("self_attn.v_proj.weight", wt[3])};
    const int W = want;
    if (wide_.w == 0) {
        const bool shape_ok = N % 128 == 0 && KVN % 128 == 0 && wt[0] == GGML_Q8_0 && wt[1] == GGML_Q8_0 && wt[2] == GGML_Q8_0 &&
                              wt[3] == GGML_Q8_0 && wp[0] && wp[1] && wp[2] && wp[3];
        const uint64_t Wu = (uint64_t) W, fl = Wu * N * 4 + Wu * HC * N * 3 + Wu * (uint64_t) g.hc_lr + Wu * HC * 2 + Wu * KVN * 2;
        const uint64_t ints = Wu + Wu * 4 + Wu * NH + 2 + 2 + 2 + Wu * HC + 4;
        const uint64_t imgb = Wu * HC * (uint64_t) (N / 32) * 36 + 256;
        const uint64_t total = fl * 4 + ints * 4 + 64 + imgb + 4096;
        if (!shape_ok || cudaMalloc((void**) &wide_.mem, (size_t) total) != cudaSuccess) {
            (void) cudaGetLastError();
            wide_.mem = nullptr;
            wide_.off = true;
            std::fprintf(stderr, "strata mtp: STRATA_MTP_PREFILL_WIDE=%d not taken (%s); the prompt pass stays on the narrow groups\n", W,
                         shape_ok ? "its buffers do not fit" : "the projections are not Q8_0 at a covered shape");
            return true;
        }
        uint8_t* q = wide_.mem;
        auto take = [&](uint64_t bytes) { uint8_t* r = q; q += (bytes + 63) & ~63ull; return r; };
        wide_.gp = (unsigned long long*) take(4 * 8);
        wide_.emb = (float*) take(Wu * N * 4); wide_.en = (float*) take(Wu * N * 4); wide_.e2 = (float*) take(Wu * N * 4);
        wide_.mixed = (float*) take(Wu * N * 4);
        wide_.hn = (float*) take(Wu * HC * N * 4); wide_.h2 = (float*) take(Wu * HC * N * 4); wide_.R = (float*) take(Wu * HC * N * 4);
        wide_.lo = (float*) take(Wu * (uint64_t) g.hc_lr * 4); wide_.rs = (float*) take(Wu * HC * 4); wide_.inj = (float*) take(Wu * HC * 4);
        wide_.kc = (float*) take(Wu * KVN * 4); wide_.vc = (float*) take(Wu * KVN * 4);
        wide_.tok = (int32_t*) take(Wu * 4); wide_.step = (int32_t*) take(Wu * 16); wide_.pos = (int32_t*) take(Wu * NH * 4);
        wide_.gs_t = (int32_t*) take(8); wide_.gs_th = (int32_t*) take(8); wide_.ng = (int32_t*) take(8); wide_.to = (int32_t*) take(16);
        wide_.ed = (int32_t*) take(Wu * HC * 4);
        wide_.img = take(imgb);
        const unsigned long long gp[4] = {(unsigned long long) (uintptr_t) wp[0], (unsigned long long) (uintptr_t) wp[1],
                                          (unsigned long long) (uintptr_t) wp[2], (unsigned long long) (uintptr_t) wp[3]};
        const int32_t gs_t[2] = {0, W}, gs_th[2] = {0, (int32_t) (W * HC)}, one = 1;
        std::vector<int32_t> ed((size_t) (W * HC));
        for (size_t i = 0; i < ed.size(); ++i) ed[i] = (int32_t) i;
        if (cudaMemcpy(wide_.gp, gp, sizeof gp, cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemcpy(wide_.gs_t, gs_t, 8, cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemcpy(wide_.gs_th, gs_th, 8, cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemcpy(wide_.ng, &one, 4, cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemcpy(wide_.ed, ed.data(), ed.size() * 4, cudaMemcpyHostToDevice) != cudaSuccess) {
            err = "mtp prefill (wide): the group tables did not upload";
            return false;
        }
        wide_.w = W;
        std::fprintf(stderr, "strata mtp: STRATA_MTP_PREFILL_WIDE=%d: the prompt pass builds its K/V in groups of %d rows, the Q8_0 projections on "
                             "the int8 tile kernels (%.1f MiB of buffers on CUDA%d; drafts are not bit-identical to the narrow pass)\n",
                     W, W, (double) total / 1048576.0, device_);
    }
    // the rows: skip what the window never reaches, then whole groups; the tail is the narrow pass's
    const int64_t a = std::min<int64_t>(n, std::max<int64_t>(0, first_needed - cell0));
    const int64_t groups = (n - a) / W;
    if (groups <= 0) { *done = a >= n ? n : 0; return true; }
    static const int tm_env = [] { const char* v = std::getenv("STRATA_MTP_PREFILL_WIDE_TM"); return v != nullptr ? std::atoi(v) : 0; }();
    const int tm_t = tm_env > 0 ? tm_env : (W >= 512 ? 8 : 4), tm_th = tm_env > 0 ? tm_env : (W * HC >= 512 ? 8 : 4);
    // every group's records, alive until the sync below (a pageable async copy may read them late)
    const int64_t rows = groups * W, per_row = 1 + 4 + NH;
    std::vector<int32_t> rec((size_t) (rows * per_row));
    int32_t* tk = rec.data();
    int32_t* stp = tk + rows;
    int32_t* ps = stp + 4 * rows;
    for (int64_t i = 0; i < rows; ++i) {
        const int64_t cell = cell0 + a + i;
        tk[i] = next_tokens[a + i];
        stp[i * 4 + 0] = (int32_t) cell;
        stp[i * 4 + 1] = (int32_t) (cell + 1);
        stp[i * 4 + 2] = (int32_t) ((cell + 1) / 4);
        stp[i * 4 + 3] = (int32_t) (cell + 1);
        for (int64_t h = 0; h < NH; ++h) ps[i * NH + h] = (int32_t) cell;
    }
    const WeightRef* we = wt_->find("token_embd.weight");
    if (!we) { err = "mtp: token_embd.weight is missing"; return false; }
    const int64_t HCN = HC * N;
    cudaStream_t cs = cs_;
    try {
        for (int64_t gi = 0; gi < groups; ++gi) {
            const int64_t r0 = gi * W;
            const float* Rin = R_rows + (size_t) (a + r0) * HCN;
            if (cudaMemcpyAsync(wide_.tok, tk + r0, (size_t) W * 4, cudaMemcpyHostToDevice, cs) != cudaSuccess ||
                cudaMemcpyAsync(wide_.step, stp + r0 * 4, (size_t) W * 16, cudaMemcpyHostToDevice, cs) != cudaSuccess ||
                cudaMemcpyAsync(wide_.pos, ps + r0 * NH, (size_t) (W * NH) * 4, cudaMemcpyHostToDevice, cs) != cudaSuccess) {
                err = std::string("mtp prefill (wide): ") + cudaGetErrorString(cudaGetLastError());
                return false;
            }
            // ---- the two input branches
            if (const NativeEmbed* ne = native_embed()) {
                ne->gather_dev(wide_.tok, W, wide_.emb, cs);
            } else {
                const auto* codes = (const uint8_t*) we->data;
                const auto* scales = (const float*) (codes + we->codes_bytes);
                const auto* offsets = we->has_offset ? (const float*) (codes + we->codes_bytes + we->scales_bytes) : nullptr;
                embedding_gather_dev(codes, scales, offsets, wide_.tok, W, we->ne0, we->code_bits, we->code_bias, we->group_elems,
                                     (uint64_t) (we->ne0 / (8 / we->code_bits)), (uint64_t) (we->ne0 / we->group_elems), wide_.emb, cs);
            }
            native_qsa_rms_norm_weighted(wide_.emb, f32("pre_fc_norm_embedding.weight"), wide_.en, (int) N, W, EPS, cs);
            native_expert_i8_quantize(wide_.en, W, N, wide_.img, cs);
            native_i8_dense_down(8, N, N, tm_t, wide_.gp + 0, wide_.gs_t, wide_.ng, wide_.ed, W, wide_.img, wide_.to, wide_.e2, cs);
            if (hnorm_stream_)
                native_qsa_rms_norm_grouped(Rin, f32("pre_fc_norm_hidden.weight"), wide_.hn, (int) N, (int) HC, (int) (W * HC), EPS, cs);
            else
                native_qsa_rms_norm_weighted(Rin, f32("pre_fc_norm_hidden.weight"), wide_.hn, (int) (HC * N), W, EPS, cs);
            native_expert_i8_quantize(wide_.hn, W * HC, N, wide_.img, cs);
            native_i8_dense_down(8, N, N, tm_th, wide_.gp + 1, wide_.gs_th, wide_.ng, wide_.ed, W * HC, wide_.img, wide_.to, wide_.h2, cs);
            add_streams_broadcast(wide_.h2, wide_.e2, wide_.R, N, (int) HC, W, cs);
            // ---- the attention hyper-connection, in slices of 8 rows (every row's outputs are its own)
            for (int t0 = 0; t0 < W; t0 += 8) {
                FusedGrArgs fa[kFusedGrMaxT];
                const int nt = std::min(8, W - t0);
                for (int j = 0; j < nt; ++j) {
                    const int t = t0 + j;
                    fa[j].R = wide_.R + (size_t) t * HC * N; fa[j].R_out = wide_.R + (size_t) t * HC * N; fa[j].apply = false;
                    fa[j].w_norm = f32("attn_hyper_connection.hc_norm.weight");
                    fa[j].w_down = bf16("attn_hyper_connection.input_mix_weight_down.weight");
                    fa[j].w_up = bf16("attn_hyper_connection.input_mix_weight_up.weight");
                    fa[j].w_inject = bf16("attn_hyper_connection.block_inject_weight.weight");
                    fa[j].eps = EPS; fa[j].lo = wide_.lo + t * g.hc_lr; fa[j].rs = wide_.rs + t * HC;
                    fa[j].inject_out = wide_.inj + t * HC; fa[j].mixed = wide_.mixed + (size_t) t * N;
                }
                (void) fused_gr_read_multi(fa, nt, xn_, cs);
            }
            // ---- attention: K/V into the layer's own cache
            native_expert_i8_quantize(wide_.mixed, W, N, wide_.img, cs);
            native_i8_dense_down(8, N, KVN, tm_t, wide_.gp + 2, wide_.gs_t, wide_.ng, wide_.ed, W, wide_.img, wide_.to, wide_.kc, cs);
            native_i8_dense_down(8, N, KVN, tm_t, wide_.gp + 3, wide_.gs_t, wide_.ng, wide_.ed, W, wide_.img, wide_.to, wide_.vc, cs);
            native_qsa_rms_norm_weighted(wide_.kc, f32("self_attn.k_norm.weight"), wide_.kc, (int) HD, (int) (W * NKV), EPS, cs);
            for (int t = 0; t < W; ++t) {
                float* kc = wide_.kc + (size_t) t * KVN;
                if (native_rope_enabled()) native_rope_apply(kc, kc, (int) NKV, (int) HD, (int) s.n_rot, rope_scaling(), wide_.pos + t * NH, cs);
                else rope_neox_apply(kc, kc, (int) NKV, (int) HD, (int) s.n_rot, st_.cos_tab, st_.sin_tab, wide_.pos + t * NH, cs);
            }
            if (st_.kv_rot) {
                fwht256_inplace_cuda(wide_.kc, (int64_t) W * NKV, cs);
                fwht256_inplace_cuda(wide_.vc, (int64_t) W * NKV, cs);
            }
            for (int t0 = 0; t0 < W; t0 += 8) {   // (the batched appends were written for a window of up to 8)
                const int nt = std::min(8, W - t0);
                const int32_t* step = wide_.step + t0 * 4;
                const float* kc = wide_.kc + (size_t) t0 * KVN;
                const float* vc = wide_.vc + (size_t) t0 * KVN;
                if (st_.kv_q4)
                    kv_append_q4_steps(st_.k_q4, st_.v_q4, st_.page_table, step, 4, nt, kc, vc, s, cs, &st_.host);
                else if (st_.kv_int8)
                    kv_append_q8_steps(st_.k_q, st_.v_q, st_.k_scale, st_.v_scale, st_.page_table, step, 4, kc, vc, (int) KVN, nt, s, cs, &st_.host);
                else
                    for (int j = 0; j < nt; ++j)
                        kv_append_step(st_.k_pool, st_.v_pool, st_.page_table, step + j * 4, kc + (size_t) j * KVN, vc + (size_t) j * KVN, s, cs, &st_.host);
            }
        }
    } catch (const std::exception& e) {
        err = std::string("mtp prefill (wide): ") + e.what();
        return false;
    }
    if (cudaStreamSynchronize(cs) != cudaSuccess) {
        err = std::string("mtp prefill (wide): ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    wide_.rows_done += rows;
    wide_.groups_done += groups;
    *done = a + rows;
    return true;
}

bool MtpDrafter::prefill(const float* R_rows, const int32_t* next_tokens, int64_t n, int64_t cell0, std::string& err,
                         bool sync) {
    if (kv_skipped_) { err = "mtp: this drafter owns shared weights only (no private K/V)"; return false; }
#if defined(STRATA_GPU_METAL)
    (void) R_rows; (void) sync;   // the rows are the decode window's own (the Metal drafter reads them in place)
    return strata::metal_engine::mtp_prefill(next_tokens, n, cell0, err);
#endif
    const OnDevice on_device(device_);
    // Pure drafter: Verifier checks every draft token at 0-ULP exact, so running MTP in fast TC mode is 100% lossless.
    const strata::core::KqpFastDraftScope kqp_fast_draft(strata::core::kqp_parallel_active());
    if (!drain_pending(err)) return false;
    vocab_tier_.note_prefill(next_tokens, n, cell0);
    if (n > 0 && st_.shared_kv && !shared_kv_prepare_write(*st_.shared_kv, cell0, n, cs_, err)) return false;
    const Clock::time_point t0 = Clock::now();
    const int64_t HCN = g_->hc * g_->n_embd;
    // cells the window can never reach again need no K/V
    const int64_t first_needed = this->first_needed();
    if (n > 0) {   // STRATA_MTP_PREFILL_WIDE: whole wide groups first, the rest below as before
        int64_t wdone = 0;
        if (!prefill_wide(R_rows, next_tokens, n, cell0, first_needed, &wdone, err)) return false;
        if (wdone > 0) {
            R_rows += (size_t) wdone * HCN; next_tokens += wdone; n -= wdone; cell0 += wdone;
            if (n <= 0) { ms_prefill += ms_since(t0); return true; }
        }
    }
    // E-4: every group's token / step / position records uploaded at once; each group is then device copies and a
    // graph on the one stream, with a single sync at the end (a group of <= max_t rows used to be staged in mapped
    // memory and synced before the next: ~5,500 host round trips on a 32K prompt).  The same work in the same
    // order.  STRATA_MTP_PREFILL_SYNC=1 keeps the old loop, =0 forces E-4.
    // HIP defaults to the old loop.  This pass runs whenever E-9 (Prefill::draft_kv) declines, which it does for the
    // drafter's ring (KV streaming, --kv-resident), and on gfx1201 / ROCm 7.2.4 the E-4 queue (a graph launch and four
    // device copies per group, ~2,000 groups per 8192-token chunk, no sync) sometimes never completes: the prompt hangs
    // in hipGraphLaunch or the final sync until the watchdog ends the engine.  R9700, full IQ3_XXS, --kv-resident
    // 32768, mixed load (chats, 32K and 7K prompts, deep follow-ups): E-4 hung in the first round on 2 of 2 tries,
    // the old loop ran 30 of 30 rounds clean, prompt speed unchanged.
    const bool per_group_sync = prefill_per_group_sync();
    const int64_t NHp = g_->n_head, per_row = 1 + 4 + NHp;
    if (!per_group_sync && n > 0) {
        if (pf_cap_ < n * per_row) {
            if (pf_dev_) cudaFree(pf_dev_);
            pf_dev_ = nullptr;
            pf_cap_ = 0;
            if (cudaMalloc((void**) &pf_dev_, (size_t) (n * per_row) * sizeof(int32_t)) != cudaSuccess) {
                err = "mtp prefill: the input records do not fit";
                return false;
            }
            pf_cap_ = n * per_row;
        }
        std::vector<int32_t> rec((size_t) (n * per_row));
        int32_t* tk = rec.data();
        int32_t* stp = tk + n;
        int32_t* ps = stp + 4 * n;
        for (int64_t i = 0; i < n; ++i) {
            const int64_t cell = cell0 + i;
            tk[i] = next_tokens[i];
            stp[i * 4 + 0] = (int32_t) cell;
            stp[i * 4 + 1] = (int32_t) (cell + 1);
            stp[i * 4 + 2] = (int32_t) ((cell + 1) / 4);
            stp[i * 4 + 3] = (int32_t) (cell + 1);
            for (int64_t h = 0; h < NHp; ++h) ps[i * NHp + h] = (int32_t) cell;
        }
        if (pf_ring_.h2d(pf_dev_, rec.data(), rec.size() * sizeof(int32_t), cs_) != cudaSuccess) {
            err = "mtp prefill: the input records upload failed";
            return false;
        }
        const int32_t* d_tk = pf_dev_;
        const int32_t* d_stp = d_tk + n;
        const int32_t* d_ps = d_stp + 4 * n;
        for (int64_t c = 0; c < n; c += max_t_) {
            const int T = (int) std::min<int64_t>(max_t_, n - c);
            if (cell0 + c + T <= first_needed) continue;
            if (!capture_prefill_dev(T, err)) return false;
            if (cudaMemcpyAsync(tok_, d_tk + c, (size_t) T * 4, cudaMemcpyDeviceToDevice, cs_) != cudaSuccess ||
                cudaMemcpyAsync(step_, d_stp + c * 4, (size_t) T * 16, cudaMemcpyDeviceToDevice, cs_) != cudaSuccess ||
                cudaMemcpyAsync(pos_, d_ps + c * NHp, (size_t) (T * NHp) * 4, cudaMemcpyDeviceToDevice, cs_) != cudaSuccess ||
                cudaMemcpyAsync(Rin_, R_rows + (size_t) c * HCN, (size_t) T * HCN * sizeof(float), cudaMemcpyDeviceToDevice,
                                cs_) != cudaSuccess ||
                cudaGraphLaunch(prefill_dev_exec_[T], cs_) != cudaSuccess) {
                err = std::string("mtp prefill: ") + cudaGetErrorString(cudaGetLastError());
                return false;
            }
        }
        if (!sync) {   // the caller orders on stream(); the records are staged (a pageable copy returns once taken)
            (void) cudaStreamQuery(cs_);
            ms_prefill += ms_since(t0);
            return true;
        }
        if (cudaStreamSynchronize(cs_) != cudaSuccess) {
            err = std::string("mtp prefill: ") + cudaGetErrorString(cudaGetLastError());
            return false;
        }
        ms_prefill += ms_since(t0);
        return true;
    }
    for (int64_t c = 0; c < n; c += max_t_) {
        const int T = (int) std::min<int64_t>(max_t_, n - c);
        if (cell0 + c + T <= first_needed) continue;
        if (!capture_prefill(T, err)) return false;
        for (int t = 0; t < T; ++t) {
            const int64_t cell = cell0 + c + t;
            h_tok_[t] = next_tokens[c + t];
            h_step_[t * 4 + 0] = (int32_t) cell;
            h_step_[t * 4 + 1] = (int32_t) (cell + 1);
            h_step_[t * 4 + 2] = (int32_t) ((cell + 1) / 4);
            h_step_[t * 4 + 3] = (int32_t) (cell + 1);
            for (int64_t h = 0; h < g_->n_head; ++h) h_pos_[t * g_->n_head + h] = (int32_t) cell;
        }
        if (cudaMemcpyAsync(Rin_, R_rows + (size_t) c * HCN, (size_t) T * HCN * sizeof(float), cudaMemcpyDeviceToDevice,
                            cs_) != cudaSuccess ||
            cudaGraphLaunch(prefill_exec_[T], cs_) != cudaSuccess ||
            cudaStreamSynchronize(cs_) != cudaSuccess) {
            err = std::string("mtp prefill: ") + cudaGetErrorString(cudaGetLastError());
            return false;
        }
    }
    ms_prefill += ms_since(t0);
    return true;
}

// STRATA_DRAFT_TIMING=1: where a draft round's time goes, from cudaEvent pairs around each graph launch (GPU time of the round
// graph and of each step, and the idle gap the host's decision leaves between two steps) and the host's own wall time.
namespace {
struct DraftTiming {
    bool on = false;
    cudaEvent_t eb[16] = {}, ea[16] = {};
    double round_ms = 0, step_ms = 0, gap_ms = 0, wall_ms = 0, tail_ms = 0;
    double pre_ms = 0, launch_ms = 0, ple_ms = 0, wait0_ms = 0, waitj_ms = 0;   // host: staging, graph launch calls, PLE prefetch, spins
    int64_t rounds = 0, steps = 0;
    DraftTiming() {
        const char* e = std::getenv("STRATA_DRAFT_TIMING");
        on = e != nullptr && e[0] == '1';
    }
    void init() {
        if (!on || eb[0] != nullptr) return;
        for (int i = 0; i < 16; ++i)
            if (cudaEventCreate(&eb[i]) != cudaSuccess || cudaEventCreate(&ea[i]) != cudaSuccess) { on = false; (void) cudaGetLastError(); return; }
    }
    void report() const {
        if (rounds == 0) return;
        const double r = (double) rounds;
        std::fprintf(stderr, "strata mtp draft timing: %lld rounds, %.2f steps/round: wall %.3f ms = round graph %.3f + steps %.3f GPU "
                             "(%.3f per step) + host gaps between graphs %.3f + tail %.3f (per round)\n",
                     (long long) rounds, (double) steps / r, wall_ms / r, round_ms / r, step_ms / r,
                     steps > 0 ? step_ms / (double) steps : 0.0, gap_ms / r, tail_ms / r);
        std::fprintf(stderr, "strata mtp draft timing (host, per round): staging %.3f, graph launch calls %.3f, PLE prefetch %.3f, "
                             "wait for draft 0 %.3f, waits for the steps %.3f\n",
                     pre_ms / r, launch_ms / r, ple_ms / r, wait0_ms / r, waitj_ms / r);
    }
};
DraftTiming g_dt;

void flush_mtp_profile_and_timing() {
    if (g_dt.on && g_dt.rounds > 0 && (g_dt.rounds % 300) != 0) g_dt.report();
    if (g_mp.on) g_mp.report();
}
}  // namespace

bool MtpDrafter::draft(int T, const int32_t* tokens, int64_t p, int a, int32_t* drafts, std::string& err,
                       float* probs, float min_p, int* n_drafts, DraftResult* result) {
    if (result) { *result = {}; if (n_drafts) *n_drafts = 0; }
    if (kv_skipped_) { err = "mtp: this drafter owns shared weights only (no private K/V)"; return false; }
    if (!decode_ready(err)) return false;   // the steps read the 512 experts (record_rest)
#if defined(STRATA_GPU_METAL)
    {
        if (strata::spec::mtp_conf_tau_env() > 0.0f || strata::spec::mtp_stoch_tau_env() > 0.0f)
            strata::spec::mtp_round_cum_tau() = 0.0f;
        if (T < 1 || T > max_t_ || a < 0 || a >= T) { err = "mtp: draft arguments out of range"; return false; }
        const int max_steps = (int) std::min<int64_t>(std::min(max_t_ - 1, max_drafts_), (int64_t) 1 << 30);
        const Clock::time_point t0 = Clock::now();
        int n = 0;
        if (!strata::metal_engine::mtp_draft(T, tokens, p, a, max_steps, drafts, probs, min_p, &n, err)) return false;
        for (int j = n; j < max_t_ - 1; ++j) { drafts[j] = 0; if (probs) probs[j] = 0.0f; }
        if (n_drafts) *n_drafts = n;
        if (result) *result = {n, max_steps};
        ms_draft += ms_since(t0);
        ++rounds;
        return true;
    }
#endif
    const OnDevice on_device(device_);
    // Pure drafter: Verifier checks every draft token at 0-ULP exact, so running MTP in fast TC mode is 100% lossless.
    const strata::core::KqpFastDraftScope kqp_fast_draft(strata::core::kqp_parallel_active());
    if (!drain_pending(err)) return false;
    if (T < 1 || T > max_t_ || a < 0 || a >= T) { err = "mtp: draft arguments out of range"; return false; }
    if (chain_live_) { err = "mtp: a pipelined chain is still in flight"; return false; }
    // #783 PR-i (stuchapin909): the round runs for the cells up to the accepted row a (T = a + 1): the K/V of the rejected
    // rows is not caught up - no later read reaches a cell past the one being drafted and the next round writes it first
    if (!mtp_catchup_all()) T = a + 1;
    const bool cp = coupled_active_;   // coupled draft sampling for this request: its own graphs
    const int tier = vocab_tier_.step_round(tokens, T);
    // Draft j writes its K/V at cell p + a + j, and the K/V ends at max_cells (its page table has no page past it):
    // near the context's end the round drafts only the cells that exist
    const int max_steps = (int) std::min<int64_t>(std::min(max_t_ - 1, max_drafts_), st_.max_cells - (p + a));
    if (st_.shared_kv) {
        const int64_t end_c = std::min<int64_t>(st_.max_cells, std::max<int64_t>(p + T, p + a + max_steps));
        if (end_c > p && !shared_kv_prepare_write(*st_.shared_kv, p, end_c - p, cs_, err)) return false;
    }

    // Opt-in cumulative confidence early-stop (STRATA_MTP_CONF_TAU / STRATA_MTP_STOCH_TAU; default 0 = off).
    float eff_tau = 0.0f;
    const float env_conf = strata::spec::mtp_conf_tau_env();
    const float env_stoch = strata::spec::mtp_stoch_tau_env();
    if (env_conf > 0.0f || env_stoch > 0.0f) {
        if (!chain_rule_) {
            if (cp && h_q_ != nullptr) {
                // STRATA_SPEC_PROB=1: cumulative tau is lossless only under STRATA_SPEC_PROB_GATE=top (where
                // probs_[j] = p_top1(j), independent of the sampled token d_j). Under pick gate, gated_proposal
                // requires per-row theta = spec_min_p.
                if (!spec_gate_pick()) {
                    eff_tau = env_stoch > 0.0f ? env_stoch : env_conf;
                } else {
                    static bool warned_pick = false;
                    if (!warned_pick) {
                        warned_pick = true;
                        std::fprintf(stderr, "strata mtp: STRATA_MTP_CONF_TAU/STRATA_MTP_STOCH_TAU ignored under "
                                             "STRATA_SPEC_PROB=1 with pick gate; set STRATA_SPEC_PROB_GATE=top for "
                                             "exact lossless cumulative early-stop\n");
                    }
                }
            } else if (cp) {
                eff_tau = env_stoch > 0.0f ? env_stoch : env_conf;
            } else {
                eff_tau = env_conf;
            }
        }
        strata::spec::mtp_round_cum_tau() = eff_tau;
    }

    cudaGraphExec_t cond_exec = nullptr;
#if !defined(STRATA_USE_HIP) && !defined(STRATA_GPU_METAL) && defined(CUDART_VERSION)
#if CUDART_VERSION >= 12040
    if (mtp_cond_graph_env() && !cond_disabled_ && max_steps >= 2 && !chain_rule_ && !force_on_ &&
        !g_dt.on && !g_mp.on) {
        (void) capture_cond_chain(T, max_steps, cp, tier, cond_exec, err);
    }
#endif
#endif
    if (cond_exec == nullptr) {
        if (!capture_round(T, cp, tier, err)) return false;
        for (int j = 1; j < max_steps; ++j)
            if (!capture_step(j, cp, tier, err)) return false;
    }
    const Clock::time_point t0 = Clock::now();
    const int64_t NH = g_->n_head;
    auto put = [&](int row, int64_t cell) {
        h_step_[row * 4 + 0] = (int32_t) cell;
        h_step_[row * 4 + 1] = (int32_t) (cell + 1);
        h_step_[row * 4 + 2] = (int32_t) ((cell + 1) / 4);
        h_step_[row * 4 + 3] = (int32_t) (cell + 1);
        for (int64_t h = 0; h < NH; ++h) h_pos_[row * NH + h] = (int32_t) cell;
    };
    for (int t = 0; t < T; ++t) {
        h_tok_[t] = tokens[t];
        put(t, p + t);
    }
    put(2 * max_t_ - 1, coupled_draft_cell(p, a, 0));   // p + a: draft 0's cell
    for (int j = 1; j < max_steps; ++j)
        put(max_t_ + j - 1, coupled_draft_cell(p, a, j));
    for (int j = 0; j < max_steps; ++j) ((volatile int32_t*) h_out_)[j] = -1;
    h_row_[0] = a;
    h_row_[1] = 0;
    if (cond_exec != nullptr && h_gate_ != nullptr) {
        h_gate_[0] = min_p;
        h_gate_[1] = eff_tau;
    }
    if (h_force_ != nullptr) for (int j = 0; j < 16; ++j) h_force_[j] = -1;   // the forcing kernels: no-ops here
    if (mtp_sparse_kv_on_ && d_qsa_sel_ != nullptr && h_qsa_floor_ != nullptr) {
        int64_t fl = first_needed();
        if (floor_on_ && h_floor_ != nullptr && *h_floor_ > fl) fl = *h_floor_;
        *h_qsa_floor_ = (int32_t) fl;
        if (qsa_sel_row_ != nullptr && qsa_sel_cap_ > 0) {
            const int cp_n = std::min(qsa_sel_cap_, 2064);
            cudaMemcpyAsync(d_qsa_sel_, qsa_sel_row_, (size_t) cp_n * sizeof(int32_t), cudaMemcpyDeviceToDevice, cs_);
            if (cp_n < 2064) cudaMemsetAsync(d_qsa_sel_ + cp_n, 0, (size_t) (2064 - cp_n) * sizeof(int32_t), cs_);
        } else {
            cudaMemsetAsync(d_qsa_sel_, 0, 2064 * sizeof(int32_t), cs_);
        }
    }
    std::atomic_thread_fence(std::memory_order_seq_cst);
    if (!stage_source_R(T, err)) return false;

    SessionState* const pss = ple_ss_ ? ple_ss_ : ss_;
    const bool do_ple = pss != nullptr && pss->ple.ready() && pss->ple.table != nullptr;
    int32_t ple_prev[2] = {do_ple ? pss->ple_prev[0] : 0, do_ple ? pss->ple_prev[1] : 0};
    const bool dth = g_dt.on;
    auto hms = [](Clock::time_point a0) { return std::chrono::duration<double, std::milli>(Clock::now() - a0).count(); };
    auto prefetch_ple = [&](int32_t tok) {
        if (!do_ple || tok < 0) return;
        const Clock::time_point tp = Clock::now();
        struct PleT { bool on; double& acc; Clock::time_point t; ~PleT() { if (on) acc += std::chrono::duration<double, std::milli>(Clock::now() - t).count(); } } ple_t{dth, g_dt.ple_ms, tp};
        uint32_t rows16[strata::kernels::PLE_N_HEADS];
        strata::kernels::ngram_rows(&tok, ple_prev, 1, pss->ple.consts, rows16);
        ple_prev[0] = ple_prev[1];
        ple_prev[1] = tok;
        pss->ple.table->prefetch_rows(rows16);
    };

    int n = 0;
    const bool r97_true_early = strata::core::r9700_q4_draft_part("STRATA_R9700_Q4_MTP_EARLY_STOP", true);
    const bool halo_pipe_minp = (strata::core::halo_q4_active() || (strata::core::r9700_q4_draft_active() && !r97_true_early)) &&
                                min_p > 0.0f && eff_tau <= 0.0f && !cp &&
                                !chain_rule_ && max_steps > 0 && !g_dt.on && !g_mp.on;
    if (cond_exec != nullptr && max_steps > 0) {
        if (cudaGraphLaunch(cond_exec, cs_) != cudaSuccess) {
            err = std::string("mtp draft (cond): ") + cudaGetErrorString(cudaGetLastError());
            return false;
        }
        (void) cudaStreamQuery(cs_);
        prefetch_ple(tokens[a]);
        progress_at("mtp draft: waiting for the GPU");   // #2065
        bool cond_missing = false;
        for (int j = 0; j < max_steps; ++j) {
            uint32_t spins = 0;
            while (((volatile int32_t*) h_out_)[j] == -1) {
#if defined(_WIN32) || defined(__x86_64__)
                strata_cpu_pause();
#endif
                if ((++spins & 1023u) == 0 && cudaStreamQuery(cs_) != cudaErrorNotReady) break;
            }
            strata_load_fence();
            const int32_t dj = ((volatile int32_t*) h_out_)[j];
            if (dj == -2) break;   // device conditional gate stopped early after step j - 1
            if (dj < 0) { cond_missing = true; break; }
            const float pj = ((volatile float*) h_prob_)[j];
            drafts[j] = dj;
            if (probs) probs[j] = pj;
            n = j + 1;
            prefetch_ple(dj);
        }
        if (cond_missing || top2_env()) {
            if (cudaStreamSynchronize(cs_) != cudaSuccess) {
                err = std::string("mtp draft (cond): ") + cudaGetErrorString(cudaGetLastError());
                return false;
            }
            if (cond_missing) {
                err = "mtp draft (cond): missing draft output";
                return false;
            }
        } else {
            // Defer tail sync until the next drafter call so CPU launches target verify() immediately
            // while any skipped conditional IF nodes drain asynchronously on cs_.
            cs_busy_ = true;
        }
    } else if (((min_p <= 0.0f && eff_tau <= 0.0f) || halo_pipe_minp) && !chain_rule_ && max_steps > 0) {
        if (cudaGraphLaunch(cp ? round_exec_c_[tier][T] : round_exec_[tier][T], cs_) != cudaSuccess) {
            err = std::string("mtp draft: ") + cudaGetErrorString(cudaGetLastError());
            return false;
        }
        for (int j = 1; j < max_steps; ++j) {
            if (cudaGraphLaunch(cp ? step_exec_c_[tier][j] : step_exec_[tier][j], cs_) != cudaSuccess) {
                err = std::string("mtp draft step: ") + cudaGetErrorString(cudaGetLastError());
                return false;
            }
        }
        (void) cudaStreamQuery(cs_);
        prefetch_ple(tokens[a]);
        progress_at("mtp draft: waiting for the GPU");   // #2065
        bool stopped = false;
        for (int j = 0; j + 1 < max_steps; ++j) {
            uint32_t spins = 0;
            while (((volatile int32_t*) h_out_)[j] < 0) {
#if defined(_WIN32) || defined(__x86_64__)
                strata_cpu_pause();
#endif
                if ((++spins & 1023u) == 0 && cudaStreamQuery(cs_) != cudaErrorNotReady) break;
            }
            strata_load_fence();   // the token was seen: its probability is read after it (a no-op on x86)
            const int32_t dj = ((volatile int32_t*) h_out_)[j];
            const float pj = ((volatile float*) h_prob_)[j];
            drafts[j] = dj;
            if (probs) probs[j] = pj;
            n = j + 1;
            prefetch_ple(dj);
            if (halo_pipe_minp && pj < min_p) {
                stopped = true;
                break;
            }
        }
        if (cudaStreamSynchronize(cs_) != cudaSuccess) {
            err = std::string("mtp draft: ") + cudaGetErrorString(cudaGetLastError());
            return false;
        }
        if (!stopped) {
            const int last = max_steps - 1;
            drafts[last] = ((volatile int32_t*) h_out_)[last];
            if (probs) probs[last] = ((volatile float*) h_prob_)[last];
            prefetch_ple(drafts[last]);
            n = max_steps;
        }
    } else if (max_steps > 0) {
        g_dt.init();
        const bool dt = g_dt.on;
        if (dt) g_dt.pre_ms += hms(t0);
        if (dt) cudaEventRecord(g_dt.eb[0], cs_);
        Clock::time_point tl = Clock::now();
        if (cudaGraphLaunch(cp ? round_exec_c_[tier][T] : round_exec_[tier][T], cs_) != cudaSuccess) {
            err = std::string("mtp draft: ") + cudaGetErrorString(cudaGetLastError());
            return false;
        }
        if (dt) g_dt.launch_ms += hms(tl);
        if (dt) cudaEventRecord(g_dt.ea[0], cs_);
        (void) cudaStreamQuery(cs_);
        prefetch_ple(tokens[a]);
        progress_at("mtp draft: waiting for the GPU");   // #2065: a stall here read as "decode", the verify window before it
        auto wait_step = [&](int j) {
            uint32_t spins = 0;
            while (((volatile int32_t*) h_out_)[j] < 0) {
#if defined(_WIN32) || defined(__x86_64__)
                strata_cpu_pause();
#endif
                if ((++spins & 1023u) == 0 && cudaStreamQuery(cs_) != cudaErrorNotReady) break;
            }
            strata_load_fence();
        };
        tl = Clock::now();
        wait_step(0);
        if (dt) g_dt.wait0_ms += hms(tl);
        drafts[0] = ((volatile int32_t*) h_out_)[0];
        float pj = ((volatile float*) h_prob_)[0];
        if (probs) probs[0] = pj;
        n = 1;
        float cum_p = 1.0f;
        auto keep_going = [&](int prev_j, float p_prev) -> bool {
            if (chain_rule_) return chain_rule_(prev_j, p_prev);
            return strata::spec::mtp_continue_draft(p_prev, min_p, eff_tau, cum_p);
        };
        for (int j = 1; j < max_steps && keep_going(j - 1, pj); ++j) {
            if (dt) cudaEventRecord(g_dt.eb[j], cs_);
            tl = Clock::now();
            if (cudaGraphLaunch(cp ? step_exec_c_[tier][j] : step_exec_[tier][j], cs_) != cudaSuccess) {
                err = std::string("mtp draft step: ") + cudaGetErrorString(cudaGetLastError());
                return false;
            }
            if (dt) g_dt.launch_ms += hms(tl);
            if (dt) cudaEventRecord(g_dt.ea[j], cs_);
            (void) cudaStreamQuery(cs_);
            prefetch_ple(drafts[j - 1]);
            tl = Clock::now();
            wait_step(j);
            if (dt) g_dt.waitj_ms += hms(tl);
            drafts[j] = ((volatile int32_t*) h_out_)[j];
            pj = ((volatile float*) h_prob_)[j];
            if (probs) probs[j] = pj;
            ++n;
        }
        if (chain_rule_ && n >= max_steps) (void) chain_rule_(n - 1, pj);   // the last step of a full chain
        prefetch_ple(drafts[n - 1]);
        const Clock::time_point t_pre_sync = Clock::now();
        if (cudaStreamSynchronize(cs_) != cudaSuccess) {
            err = std::string("mtp draft: ") + cudaGetErrorString(cudaGetLastError());
            return false;
        }
        if (dt) {
            float ms = 0;
            double r = 0, s = 0, gp = 0;
            if (cudaEventElapsedTime(&ms, g_dt.eb[0], g_dt.ea[0]) == cudaSuccess) r = ms;
            for (int j = 1; j < n; ++j) {
                if (cudaEventElapsedTime(&ms, g_dt.eb[j], g_dt.ea[j]) == cudaSuccess) s += ms;
                if (cudaEventElapsedTime(&ms, g_dt.ea[j - 1], g_dt.eb[j]) == cudaSuccess) gp += ms;
            }
            g_dt.round_ms += r; g_dt.step_ms += s; g_dt.gap_ms += gp;
            g_dt.steps += n - 1; ++g_dt.rounds;
            g_dt.wall_ms += ms_since(t0);
            g_dt.tail_ms += std::chrono::duration<double, std::milli>(Clock::now() - t_pre_sync).count();
            if (g_dt.rounds % 300 == 0) g_dt.report();
        }
        if (g_mp.on) {
            g_mp.collect(n);
            if (g_mp.n[0] % 300 == 0) g_mp.report();
        }
    }
    for (int j = n; j < max_t_ - 1; ++j) { drafts[j] = 0; if (probs) probs[j] = 0.0f; }
    if (n_drafts) *n_drafts = n;
    if (result) *result = {n, max_steps};
    ms_draft += ms_since(t0);
    ++rounds;
    return true;
}

bool MtpDrafter::draft_long(int T, const int32_t* tokens, int64_t p, int a, int32_t* drafts, std::string& err,
                            float* probs, float min_p, int* n_drafts, DraftResult* result) {
    if (kv_skipped_) {
        if (result) { *result = {}; if (n_drafts) *n_drafts = 0; }
        err = "mtp: this drafter owns shared weights only (no private K/V)";
        return false;
    }
    if (T < 1 || T > strata::kernels::kVerifyLongT || a < 0 || a >= T) {
        err = "mtp: draft arguments out of range";
        return false;
    }
    if (a < max_t_) return draft(std::min(T, max_t_), tokens, p, a, drafts, err, probs, min_p, n_drafts, result);
    // the window's rows: the bound buffer, or the rows draft() would stage from
    const float* rows = (src_R_ != nullptr && src_R_ != window_R_) ? src_R_ : window_R_;
    if (rows == nullptr) { err = "mtp: no window rows bound"; return false; }
    // rows 0..a-1 at cells p..p+a-1 (what the round's catch-up writes), queued on the drafter's stream
    if (!prefill(rows, tokens, a, p, err, false)) return false;
    // row a as a one-row round: stage_source_R copies its residual row into the bound buffer's row 0 (row a >= max_t
    // of the same buffer: the two never overlap), after the catch-up above has read row 0 on the same stream
    const float* saved = src_R_;
    src_R_ = rows + (size_t) a * (size_t) (g_->hc * g_->n_embd);
    const bool ok = draft(1, tokens + a, p + a, 0, drafts, err, probs, min_p, n_drafts, result);
    src_R_ = saved;
    return ok;
}

bool MtpDrafter::stage_source_R(int T, std::string& err) {
    if (src_R_ == nullptr || src_R_ == window_R_) return true;
    const Clock::time_point t_src = Clock::now();
    struct SrcTime { MtpDrafter& d; Clock::time_point t; ~SrcTime() { d.ms_src += ms_since(t); ++d.n_src; } } src_time{*this, t_src};
    if (cudaMemcpyAsync((void*) window_R_, src_R_, (size_t) T * (size_t) (g_->hc * g_->n_embd) * sizeof(float),
                        cudaMemcpyDeviceToDevice, cs_) != cudaSuccess) {
        err = "mtp: staging the window's residual rows failed";
        return false;
    }
    return true;
}

bool MtpDrafter::prepare_chain(std::string& err) {
    if (kv_skipped_) { err = "mtp: this drafter owns shared weights only (no private K/V)"; return false; }
    const OnDevice on_device(device_);
    // Pure drafter: Verifier checks every draft token at 0-ULP exact, so running MTP in fast TC mode is 100% lossless.
    const strata::core::KqpFastDraftScope kqp_fast_draft(strata::core::kqp_parallel_active());
    if (!drain_pending(err)) return false;
    if (!force_on_ || h_force_ == nullptr) { err = "mtp: chains need set_force_capture before load"; return false; }
    if (!owns_arena_) { err = "mtp: async chains require a private scratch arena"; return false; }
    const int n_tiers = vocab_tier_.enabled() ? 2 : 1;
    for (int tr = 0; tr < n_tiers; ++tr) {
        for (int T = 1; T <= max_t_; ++T)
            if (!capture_round(T, false, tr, err)) return false;
        for (int j = 1; j <= max_t_ - 2; ++j)
            if (!capture_step(j, false, tr, err)) return false;
    }
    if (ev_chain_ == nullptr && cudaEventCreateWithFlags(&ev_chain_, cudaEventDisableTiming) != cudaSuccess) {
        err = "mtp: event creation failed";
        return false;
    }
    for (cudaEvent_t& e : ev_step_)
        if (e == nullptr && cudaEventCreateWithFlags(&e, cudaEventDisableTiming) != cudaSuccess) {
            err = "mtp: event creation failed";
            return false;
        }
    return true;
}

bool MtpDrafter::chain_launch(int T, const int32_t* tokens, int64_t p, int a, const int32_t* force, int n_force,
                              int n_out, int n_early, std::string& err) {
    if (kv_skipped_) { err = "mtp: this drafter owns shared weights only (no private K/V)"; return false; }
    const OnDevice on_device(device_);
    // Pure drafter: Verifier checks every draft token at 0-ULP exact, so running MTP in fast TC mode is 100% lossless.
    const strata::core::KqpFastDraftScope kqp_fast_draft(strata::core::kqp_parallel_active());
    if (!drain_pending(err)) return false;
    if (!decode_ready(err)) return false;   // the chain's step graphs read the 512 experts
    if (chain_live_) { err = "mtp: a chain is already in flight"; return false; }
    if (!force_on_ || ev_chain_ == nullptr) { err = "mtp: chains need prepare_chain"; return false; }
    if (!owns_arena_) { err = "mtp: async chains require a private scratch arena"; return false; }
    if (T < 1 || T > max_t_ || a < 0 || a >= T || n_out < 1 || n_out > max_t_ - 1 || n_force < 0 || n_force > n_out ||
        n_force > 16) {
        err = "mtp: chain arguments out of range";
        return false;
    }
    const int tier = vocab_tier_.step_round(tokens, T);
    if (round_exec_[tier][T] == nullptr) { err = "mtp: chain graphs not prepared"; return false; }
    for (int j = 1; j < n_out; ++j)
        if (step_exec_[tier][j] == nullptr) { err = "mtp: chain graphs not prepared"; return false; }
    const Clock::time_point t0 = Clock::now();
    if (st_.shared_kv) {
        const int64_t end_c = std::min<int64_t>(st_.max_cells, std::max<int64_t>(p + T, p + a + max_t_ - 1));
        if (end_c > p && !shared_kv_prepare_write(*st_.shared_kv, p, end_c - p, cs_, err)) return false;
    }
    const int64_t NH = g_->n_head;
    auto put = [&](int row, int64_t cell) {
        h_step_[row * 4 + 0] = (int32_t) cell;
        h_step_[row * 4 + 1] = (int32_t) (cell + 1);
        h_step_[row * 4 + 2] = (int32_t) ((cell + 1) / 4);
        h_step_[row * 4 + 3] = (int32_t) (cell + 1);
        for (int64_t h = 0; h < NH; ++h) h_pos_[row * NH + h] = (int32_t) cell;
    };
    for (int t = 0; t < T; ++t) {
        h_tok_[t] = tokens[t];
        put(t, p + t);
    }
    put(2 * max_t_ - 1, p + a);                                      // output 0's cell
    // every step's cell, staged at once: the ones launched now and the ones chain_extend may add
    for (int j = 1; j < max_t_ - 1; ++j) put(max_t_ + j - 1, p + a + j);
    for (int j = 0; j < 16; ++j) h_force_[j] = j < n_force ? force[j] : -1;
    h_row_[0] = a;
    h_row_[1] = 0;
    std::atomic_thread_fence(std::memory_order_seq_cst);
    if (!stage_source_R(T, err)) return false;
    chain_tier_ = tier;
    chain_early_ = std::max(0, std::min(n_early, n_out));
    bool ok = cudaGraphLaunch(round_exec_[tier][T], cs_) == cudaSuccess;
    if (ok && chain_early_ >= 1) ok = cudaEventRecord(ev_step_[0], cs_) == cudaSuccess;
    for (int j = 1; ok && j < n_out; ++j) {
        ok = cudaGraphLaunch(step_exec_[tier][j], cs_) == cudaSuccess;
        if (ok && j < chain_early_) ok = cudaEventRecord(ev_step_[j], cs_) == cudaSuccess;
    }
    if (!ok || cudaEventRecord(ev_chain_, cs_) != cudaSuccess) {
        err = std::string("mtp chain: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    (void) cudaStreamQuery(cs_);   // WDDM: submit now
    steps_seen_ = 0;
    chain_live_ = true;
    chain_n_ = n_out;
    ms_draft += ms_since(t0);
    ++rounds;
    return true;
}

bool MtpDrafter::chain_extend(int n_out, std::string& err) {
    const OnDevice on_device(device_);
    // Pure drafter: Verifier checks every draft token at 0-ULP exact, so running MTP in fast TC mode is 100% lossless.
    const strata::core::KqpFastDraftScope kqp_fast_draft(strata::core::kqp_parallel_active());
    if (!drain_pending(err)) return false;
    if (chain_n_ < 1 || n_out <= chain_n_) return true;
    if (!decode_ready(err)) return false;
    if (n_out > max_t_ - 1 || chain_early_ != chain_n_) { err = "mtp: chain arguments out of range"; return false; }
    for (int j = chain_n_; j < n_out; ++j)
        if (step_exec_[chain_tier_][j] == nullptr) { err = "mtp: chain graphs not prepared"; return false; }
    const Clock::time_point t0 = Clock::now();
    if (!chain_live_) steps_seen_ = chain_n_;   // an ended chain's outputs are all in chain_tok_ (chain_poll)
    bool ok = true;
    for (int j = chain_n_; ok && j < n_out; ++j)
        ok = cudaGraphLaunch(step_exec_[chain_tier_][j], cs_) == cudaSuccess && cudaEventRecord(ev_step_[j], cs_) == cudaSuccess;
    if (!ok || cudaEventRecord(ev_chain_, cs_) != cudaSuccess) {
        err = std::string("mtp chain: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    (void) cudaStreamQuery(cs_);   // WDDM: submit now
    chain_early_ = n_out;
    chain_live_ = true;
    chain_n_ = n_out;
    ms_draft += ms_since(t0);
    return true;
}

int MtpDrafter::chain_outputs_ready(std::string& err) {
    if (!chain_live_) return chain_n_;
    const OnDevice on_device(device_);
    while (steps_seen_ < chain_early_) {
        const cudaError_t q = cudaEventQuery(ev_step_[steps_seen_]);
        if (q == cudaErrorNotReady) break;
        if (q != cudaSuccess) { err = std::string("mtp chain: ") + cudaGetErrorString(q); return -1; }
        chain_tok_[steps_seen_] = ((volatile int32_t*) h_out_)[steps_seen_];
        chain_prob_[steps_seen_] = ((volatile float*) h_prob_)[steps_seen_];
        ++steps_seen_;
    }
    return steps_seen_;
}

int MtpDrafter::chain_poll(std::string& err) {
    if (!chain_live_) return 1;
    const OnDevice on_device(device_);
    const cudaError_t q = cudaEventQuery(ev_chain_);
    if (q == cudaErrorNotReady) return 0;
    chain_live_ = false;
    if (q != cudaSuccess) { err = std::string("mtp chain: ") + cudaGetErrorString(q); return -1; }
    for (int j = 0; j < chain_n_; ++j) {
        chain_tok_[j] = ((volatile int32_t*) h_out_)[j];
        chain_prob_[j] = ((volatile float*) h_prob_)[j];
    }
    for (int j = chain_n_; j < 8; ++j) { chain_tok_[j] = 0; chain_prob_[j] = 0.0f; }
    return 1;
}

bool MtpDrafter::draft_first(int T, const float* R_row, int32_t token, int64_t cell, int32_t* drafts, std::string& err,
                             float* probs, float min_p, int* n_drafts, DraftResult* result) {
    if (result) { *result = {}; if (n_drafts) *n_drafts = 0; }
    if (kv_skipped_) { err = "mtp: this drafter owns shared weights only (no private K/V)"; return false; }
    if (!decode_ready(err)) return false;   // the first round's steps read the 512 experts
#if defined(STRATA_GPU_METAL)
    {   // the decode window's row 0 is the residual (the window that just ran)
        (void) R_row;
        std::vector<int32_t> toks((size_t) T, token);
        return draft(1, toks.data(), cell, 0, drafts, err, probs, min_p, n_drafts, result);
    }
#endif
    const OnDevice on_device(device_);
    // Pure drafter: Verifier checks every draft token at 0-ULP exact, so running MTP in fast TC mode is 100% lossless.
    const strata::core::KqpFastDraftScope kqp_fast_draft(strata::core::kqp_parallel_active());
    if (!drain_pending(err)) return false;
    if (cell == 0) vocab_tier_.note_prefill(&token, 1, 0);
    // row 0 is the real pair; rows 1.. repeat it and only write cells the next round overwrites
    const int64_t HCN = g_->hc * g_->n_embd;
    for (int t = 0; t < T; ++t)
        if (cudaMemcpy((void*) (window_R_ + (size_t) t * HCN), R_row, (size_t) HCN * sizeof(float),
                       cudaMemcpyDeviceToDevice) != cudaSuccess) {
            err = "mtp: staging the first residual failed";
            return false;
        }
    std::vector<int32_t> toks((size_t) T, token);
    return draft(T, toks.data(), cell, 0, drafts, err, probs, min_p, n_drafts, result);
}

// ---- STRATA_BATCH_MTP_FUSED=1: multi-slot batched MTP drafting (opt-in, default off)

bool MtpDrafter::can_draft_slots(const BatchSlotDraft* items, int n_items, int n_drafts) const {
#if defined(STRATA_GPU_METAL)
    (void) items; (void) n_items; (void) n_drafts;
    return false;
#else
    if (items == nullptr || n_items < 1 || n_drafts < 1 || n_drafts > 3 || g_ == nullptr || head_ == nullptr || wt_ == nullptr) return false;
    if (experts_ == nullptr || dense_ == nullptr || ss_ == nullptr || ss_->k < 1) return false;
    if (experts_lent_ || chain_live_ || max_t_ < 2 || cell_floor_enabled() || mtp_catchup_all() || top2_env()) return false;
    if (strata::core::batch_mtp_fused_chunk_cap(max_t_, strata::kernels::kFusedGrMaxT,
                                                strata::kernels::kQsaAttnMaxSlots, ss_->k) < 2)
        return false;
    if (rr_res_ != nullptr) return false;
    const int64_t sl_win = items[0].slot ? items[0].slot->window_ : -1;
    const int64_t sl_cap = items[0].slot ? items[0].slot->cap_ : -1;
    if (sl_cap <= 0 || sl_cap > cap_) return false;
    for (int i = 0; i < n_items; ++i) {
        const BatchSlotDraft& it = items[i];
        const MtpDrafter* sl = it.slot;
        if (sl == nullptr || it.R_rows == nullptr || it.tokens == nullptr || it.out_drafts == nullptr) return false;
        if (it.keep < 1 || it.keep > 4 || it.pos0 < 0) return false;
        for (int j = 0; j < i; ++j)
            if (items[j].slot == sl) return false;
        if (sl->device_ != device_ || sl->window_ != sl_win || sl->cap_ != sl_cap || sl->g_ != g_) return false;
        if (!sl->kv_only_slot_ && (sl->max_t_ < 2 || std::min(sl->max_t_ - 1, sl->max_drafts_) < n_drafts)) return false;
        if (sl->coupled_active_ || sl->cell_floor_enabled() || sl->chain_live_ || sl->experts_lent_) return false;
        if (sl->rr_res_ != nullptr) return false;
        if (sl->hnorm_stream_ != hnorm_stream_ || (sl->owns_weights_ && sl->q4_ != q4_) || (sl->owns_draft_head_ && sl->q4_head_ != q4_head_)) return false;
        if (sl->experts_ != experts_ || sl->dense_ != dense_ || sl->ss_ == nullptr || sl->ss_->k != ss_->k) return false;
        if (sl->native_experts_ != native_experts_ || sl->expert_blob_bytes_ != expert_blob_bytes_) return false;
#if defined(STRATA_HAVE_Q4S)
        if (sl->q4s_experts_ != q4s_experts_) return false;
#endif
        if (native_experts_ && (sl->expert_layout_.gu_type != expert_layout_.gu_type ||
                                sl->expert_layout_.d_type != expert_layout_.d_type ||
                                sl->expert_layout_.bytes != expert_layout_.bytes))
            return false;
        if (sl->head_ != head_ || sl->dhead_ != dhead_ || sl->dhead_type_ != dhead_type_ ||
            sl->dvocab_ != dvocab_ || sl->n_dvocab_ != n_dvocab_) return false;
        if (sl->st_.kv_hybrid || st_.kv_hybrid) return false;
        if (sl->st_.kv_rot != st_.kv_rot || sl->st_.kv_q4 != st_.kv_q4 || sl->st_.kv_int8 != st_.kv_int8) return false;
        const int a = it.keep - 1;
        if (sl->st_.max_cells - (it.pos0 + a + n_drafts) < 1) return false;
    }
    return true;
#endif
}

bool MtpDrafter::ensure_batch_mtp_buffers(std::string& err, int64_t slot_cap_hint) {
    if (bm_ready_) return true;
    static const int imode = strata::core::mtp_indirect::parse_mode(std::getenv("STRATA_BATCH_MTP_INDIRECT"));
    const int work_t = bm_work_t_ > 0 ? bm_work_t_ : max_t_;
    const int cap_m = strata::core::kqp_parallel_or_amd_batch()
        ? std::min(max_t_, strata::kernels::kQsaAttnMaxSlots)
        : strata::core::r9700_q4_active()
        ? std::min(max_t_, std::min(strata::kernels::kQsaAttnMaxSlots, 32))
        : imode >= 1
        ? strata::core::mtp_indirect::chunk_cap(
              work_t, imode, (int) strata::kernels::kVerifyMaxT, strata::kernels::kQsaAttnMaxSlots,
              ss_ != nullptr ? ss_->k : 1)
        : strata::core::batch_mtp_fused_chunk_cap(
              max_t_, strata::kernels::kFusedGrMaxT, strata::kernels::kQsaAttnMaxSlots,
              ss_ != nullptr ? ss_->k : 1);
    if (cap_m < 2) { err = "mtp batch: max_t < 2"; return false; }
    const ModelGeometry& g = *g_;
    const uint64_t M = (uint64_t) cap_m, N = (uint64_t) g.n_embd, HC = (uint64_t) g.hc;
    const uint64_t NH = (uint64_t) g.n_head, NKV = (uint64_t) g.n_head_kv, FF = (uint64_t) g.n_ff;
    const uint64_t D = HC * N, LR = (uint64_t) g.hc_lr;
    const bool want_hc_q8 = strata::core::kqp_parallel_or_amd_batch() && (D % 32) == 0 && (LR % 32) == 0 &&
                            bf16("attn_hyper_connection.input_mix_weight_down.weight") != nullptr &&
                            bf16("attn_hyper_connection.input_mix_weight_up.weight") != nullptr &&
                            bf16("mlp_hyper_connection.input_mix_weight_down.weight") != nullptr &&
                            bf16("mlp_hyper_connection.input_mix_weight_up.weight") != nullptr &&
                            bf16("hyper_connection_mixer.input_mix_weight_down.weight") != nullptr &&
                            bf16("hyper_connection_mixer.input_mix_weight_up.weight") != nullptr;
    const uint64_t hc_q8_down_bytes = want_hc_q8 ? (LR * (D / 32) * 34u) : 0;
    const uint64_t hc_q8_up_bytes = want_hc_q8 ? (D * (LR / 32) * 34u) : 0;
    const uint64_t hc_q8_inj_bytes = want_hc_q8 ? (HC * (D / 32) * 34u) : 0;
    const int64_t use_sc_cap = (slot_cap_hint > 0 && slot_cap_hint < cap_) ? slot_cap_hint : cap_;
    const int64_t sc_floats = (int64_t) strata::kernels::qsa_decode_attn_scratch_floats(use_sc_cap, shapes_of(g));
    const uint64_t attn_bytes = M * (uint64_t) sc_floats * sizeof(float);
    static const int attn_slots_env = [] {
        const char* v = std::getenv("STRATA_BATCH_MTP_ATTN_SLOTS");
        return v == nullptr || v[0] == '\0' ? -1 : (std::atoi(v) != 0 ? 1 : 0);
    }();
    const uint64_t attn_budget = strata::core::kqp_parallel_or_amd_batch()
        ? (192ull * 1024ull * 1024ull)
        : (strata::core::r9700_q4_active() ? (96ull << 20) : strata::core::mtp_indirect::attn_slots_budget_bytes(imode));
    const bool want_attn_slots = attn_slots_env > 0 || (attn_slots_env < 0 && attn_bytes <= attn_budget);
    const bool want_cascade = mtp_prefix_cascade_env();
    const int cascade_slots = want_cascade ? mtp_cascade_scratch_slots(cap_m, sc_floats, want_attn_slots) : 0;

    auto cleanup = [&]() {
        if (bm_arena_) { cudaFree(bm_arena_); bm_arena_ = nullptr; }
        void* hs[] = {h_bm_tok_, h_bm_step_, h_bm_pos_, h_bm_pos_kv_, h_bm_floor_, h_bm_out_, h_bm_prob_, h_bm_cascade_, h_bm_pools_, h_bm_R_src_};
        for (void* h : hs) if (h) cudaFreeHost(h);
        h_bm_tok_ = m_bm_tok_ = nullptr;
        h_bm_step_ = m_bm_step_ = nullptr;
        h_bm_pos_ = m_bm_pos_ = nullptr;
        h_bm_pos_kv_ = m_bm_pos_kv_ = nullptr;
        h_bm_floor_ = m_bm_floor_ = nullptr;
        h_bm_out_ = m_bm_out_ = nullptr;
        h_bm_prob_ = m_bm_prob_ = nullptr;
        h_bm_cascade_ = m_bm_cascade_ = bm_cascade_ = nullptr;
        h_bm_pools_ = m_bm_pools_ = bm_pools_ = nullptr;
        h_bm_R_src_ = m_bm_R_src_ = bm_R_src_ = nullptr;
        bm_Rin_cu_ = bm_Rin_acc_ = nullptr;
        bm_tok_ = bm_step_ = bm_pos_ = bm_pos_kv_ = bm_floor_ = nullptr;
        bm_sh_gate_ = bm_sh_up_ = bm_sh_g_ = nullptr;
        bm_x_bf16_ = nullptr;
        bm_dummy_inj_ = nullptr;
        bm_attn_scratch_ = nullptr;
        bm_attn_cap_ = 0;
        bm_xq_ = nullptr;
        bm_q8_adown_ = bm_q8_aup_ = bm_q8_ainj_ = nullptr;
        bm_q8_mdown_ = bm_q8_mup_ = bm_q8_minj_ = nullptr;
        bm_q8_hdown_ = bm_q8_hup_ = nullptr;
        bm_cascade_scratch_ = nullptr;
        bm_cascade_slots_ = 0;
    };

    const bool ok_map = mapped((size_t) (2 * M * 4 + 64), (void**) &h_bm_tok_, (void**) &m_bm_tok_) &&
                        mapped((size_t) (5 * M * 4 * 4 + 64), (void**) &h_bm_step_, (void**) &m_bm_step_) &&
                        mapped((size_t) (5 * M * NH * 4 + 64), (void**) &h_bm_pos_, (void**) &m_bm_pos_) &&
                        mapped((size_t) (5 * M * NKV * 4 + 64), (void**) &h_bm_pos_kv_, (void**) &m_bm_pos_kv_) &&
                        mapped((size_t) (M * 4 + 64), (void**) &h_bm_floor_, (void**) &m_bm_floor_) &&
                        mapped((size_t) (4 * M * 4 + 64), (void**) &h_bm_out_, (void**) &m_bm_out_) &&
                        mapped((size_t) (4 * M * 4 + 64), (void**) &h_bm_prob_, (void**) &m_bm_prob_) &&
                        (cascade_slots < 2 || mapped(sizeof(strata::kernels::QsaCascadeDesc) + 64,
                                                     (void**) &h_bm_cascade_, (void**) &m_bm_cascade_)) &&
                        (imode < 1 || (mapped((size_t) (2 * M * sizeof(strata::kernels::QsaAttnPools) + 64),
                                              (void**) &h_bm_pools_, (void**) &m_bm_pools_) &&
                                       mapped((size_t) (2 * M * sizeof(const float*) + 64),
                                              (void**) &h_bm_R_src_, (void**) &m_bm_R_src_)));
    if (!ok_map) {
        cleanup();
        err = "mtp batch: mapped staging failed";
        return false;
    }
    if (h_bm_cascade_ != nullptr) std::memset(h_bm_cascade_, 0, sizeof(*h_bm_cascade_));

    auto carve = [&](Bump& b) {
        bm_tok_ = b.take<int32_t>(2 * M);
        bm_step_ = b.take<int32_t>(5 * M * 4);
        bm_pos_ = b.take<int32_t>(5 * M * NH);
        bm_pos_kv_ = b.take<int32_t>(5 * M * NKV);
        bm_floor_ = b.take<int32_t>(M);
        if (imode >= 1) {
            bm_pools_ = b.take<strata::kernels::QsaAttnPools>(2 * M);
            bm_R_src_ = b.take<const float*>(2 * M);
        }
        bm_Rin_cu_ = b.take<float>(M * HC * N);
        bm_Rin_acc_ = b.take<float>(M * HC * N);
        bm_sh_gate_ = b.take<float>(M * FF);
        bm_sh_up_ = b.take<float>(M * FF);
        bm_sh_g_ = b.take<float>(M);
        bm_x_bf16_ = b.take<uint16_t>(M * N);
        bm_dummy_inj_ = b.take<float>(M * HC);
        bm_attn_scratch_ = want_attn_slots ? b.take<float>(M * (uint64_t) sc_floats) : nullptr;
        bm_xq_ = ((strata::core::r9700_q4_active() || strata::core::kqp_parallel_or_amd_batch()) && cap_m > 8)
                     ? b.take<uint8_t>(strata::kernels::native_q8_1_bytes((int) std::max<int64_t>(NH * g.head_dim, std::max<int64_t>(N, FF)), cap_m))
                     : nullptr;
        if (want_hc_q8) {
            bm_q8_adown_ = b.take<uint8_t>(hc_q8_down_bytes);
            bm_q8_aup_ = b.take<uint8_t>(hc_q8_up_bytes);
            bm_q8_ainj_ = bf16("attn_hyper_connection.block_inject_weight.weight") ? b.take<uint8_t>(hc_q8_inj_bytes) : nullptr;
            bm_q8_mdown_ = b.take<uint8_t>(hc_q8_down_bytes);
            bm_q8_mup_ = b.take<uint8_t>(hc_q8_up_bytes);
            bm_q8_minj_ = bf16("mlp_hyper_connection.block_inject_weight.weight") ? b.take<uint8_t>(hc_q8_inj_bytes) : nullptr;
            bm_q8_hdown_ = b.take<uint8_t>(hc_q8_down_bytes);
            bm_q8_hup_ = b.take<uint8_t>(hc_q8_up_bytes);
        }
        bm_cascade_scratch_ = want_attn_slots
                                  ? (cascade_slots >= 2 ? bm_attn_scratch_ : nullptr)
                                  : (cascade_slots >= 2 ? b.take<float>((uint64_t) cascade_slots * (uint64_t) sc_floats) : nullptr);
        bm_cascade_ = cascade_slots >= 2 ? b.take<strata::kernels::QsaCascadeDesc>(1) : nullptr;
    };
    Bump count;
    carve(count);
    if (cudaMalloc(&bm_arena_, count.used) != cudaSuccess) {
        (void) cudaGetLastError();
        cleanup();
        err = "mtp batch: staging buffers do not fit";
        return false;
    }
    cudaMemset(bm_arena_, 0, count.used);
    Bump real;
    real.base = (uint8_t*) bm_arena_;
    carve(real);
    if (want_hc_q8) {
        const int64_t nb_down = (int64_t) (LR * (D / 32));
        const int64_t nb_up = (int64_t) (D * (LR / 32));
        const int64_t nb_inj = (int64_t) (HC * (D / 32));
        strata::kernels::fused_gr_quantize_q8_0(bf16("attn_hyper_connection.input_mix_weight_down.weight"), bm_q8_adown_, nb_down, cs_);
        strata::kernels::fused_gr_quantize_q8_0(bf16("attn_hyper_connection.input_mix_weight_up.weight"), bm_q8_aup_, nb_up, cs_);
        if (bm_q8_ainj_)
            strata::kernels::fused_gr_quantize_q8_0(bf16("attn_hyper_connection.block_inject_weight.weight"), bm_q8_ainj_, nb_inj, cs_);
        strata::kernels::fused_gr_quantize_q8_0(bf16("mlp_hyper_connection.input_mix_weight_down.weight"), bm_q8_mdown_, nb_down, cs_);
        strata::kernels::fused_gr_quantize_q8_0(bf16("mlp_hyper_connection.input_mix_weight_up.weight"), bm_q8_mup_, nb_up, cs_);
        if (bm_q8_minj_)
            strata::kernels::fused_gr_quantize_q8_0(bf16("mlp_hyper_connection.block_inject_weight.weight"), bm_q8_minj_, nb_inj, cs_);
        strata::kernels::fused_gr_quantize_q8_0(bf16("hyper_connection_mixer.input_mix_weight_down.weight"), bm_q8_hdown_, nb_down, cs_);
        strata::kernels::fused_gr_quantize_q8_0(bf16("hyper_connection_mixer.input_mix_weight_up.weight"), bm_q8_hup_, nb_up, cs_);
        cudaStreamSynchronize(cs_);
    }
    vram_ += count.used;
    bm_max_t_ = cap_m;
    bm_attn_cap_ = want_attn_slots ? use_sc_cap : 0;
    bm_cascade_slots_ = bm_cascade_scratch_ != nullptr ? cascade_slots : 0;
    bm_ready_ = true;
    std::fprintf(stderr, "strata mtp: STRATA_BATCH_MTP_FUSED=1 active (chunk_cap=%d, staging %.2f MiB, attn_slots=%s%s)\n",
                 bm_max_t_, (double) count.used / 1048576.0, bm_attn_scratch_ != nullptr ? "on" : "per-row",
                 bm_cascade_slots_ >= 2 ? ", prefix_cascade=on" : "");
    if (imode >= 1) {
        const double ind_kib = (double) (2 * M * (sizeof(strata::kernels::QsaAttnPools) + sizeof(const float*))) / 1024.0;
        std::fprintf(stderr, "strata mtp: STRATA_BATCH_MTP_INDIRECT=%d active (chunk_cap=%d, indirect_tables=%.2f KiB, attn_slots=%s)\n",
                     imode, bm_max_t_, ind_kib, bm_attn_scratch_ != nullptr ? "on" : "per-row");
    }
    return true;
}

bool MtpDrafter::record_front_slots(int T, const int32_t* tok_d, const int32_t* step_d, const int32_t* pos_d,
                                    const float* Rin_d, QsaState* const* states, cudaStream_t cs, std::string& err,
                                    const int32_t* pos_kv_d,
                                    const strata::kernels::QsaAttnPools* pools_d) {
    using namespace strata::kernels;
    const ModelGeometry& g = *g_;
    const int64_t N = g.n_embd, HC = g.hc, NH = g.n_head, HD = g.head_dim, NKV = g.n_head_kv;
    const QsaShapes s = shapes_of(g);
    int wt_fc_embedding, wt_fc_hidden, wt_k_proj, wt_v_proj;
    const void* wp_fc_embedding = wq("fc_embedding.weight", wt_fc_embedding);
    const void* wp_fc_hidden = wq("fc_hidden.weight", wt_fc_hidden);
    const void* wp_k_proj = wq("self_attn.k_proj.weight", wt_k_proj);
    const void* wp_v_proj = wq("self_attn.v_proj.weight", wt_v_proj);
    try {
        const WeightRef* we = wt_->find("token_embd.weight");
        if (!we) { err = "mtp batch: token_embd.weight is missing"; return false; }
        if (const NativeEmbed* ne = native_embed()) {
            ne->gather_dev(tok_d, T, emb_, cs);
        } else {
            const auto* codes = (const uint8_t*) we->data;
            const auto* scales = (const float*) (codes + we->codes_bytes);
            const auto* offsets = we->has_offset ? (const float*) (codes + we->codes_bytes + we->scales_bytes) : nullptr;
            embedding_gather_dev(codes, scales, offsets, tok_d, T, we->ne0, we->code_bits, we->code_bias, we->group_elems,
                                 (uint64_t) (we->ne0 / (8 / we->code_bits)), (uint64_t) (we->ne0 / we->group_elems), emb_, cs);
        }
        uint8_t* const xq = bm_xq_ ? bm_xq_ : xq_;
        native_qsa_rms_norm_weighted(emb_, f32("pre_fc_norm_embedding.weight"), en_, (int) N, T, EPS, cs);
        native_quantize_q8_1(en_, xq, (int) N, T, cs);
        native_mmvq(wt_fc_embedding, wp_fc_embedding, xq, e2_, (int) N, (int) N, T, cs);
        if (hnorm_stream_)
            native_qsa_rms_norm_grouped(Rin_d, f32("pre_fc_norm_hidden.weight"), hn_, (int) N, (int) HC, (int) (T * HC), EPS, cs);
        else
            native_qsa_rms_norm_weighted(Rin_d, f32("pre_fc_norm_hidden.weight"), hn_, (int) (HC * N), T, EPS, cs);
        const int hc_step = (bm_xq_ != nullptr) ? std::max(8, bm_max_t_) : 8;
        for (int c0 = 0; c0 < T * HC; c0 += hc_step) {
            const int nc = (int) std::min<int64_t>(hc_step, T * HC - c0);
            native_quantize_q8_1(hn_ + (size_t) c0 * N, xq, (int) N, nc, cs);
            native_mmvq(wt_fc_hidden, wp_fc_hidden, xq, h2_ + (size_t) c0 * N, (int) N, (int) N, nc, cs);
        }
        add_streams_broadcast(h2_, e2_, R_, N, (int) HC, T, cs);
        const bool qfuse_hc = mtp_qfuse_hc_on();
        bool q8_attn = true;
        constexpr int kGrChunk = kFusedGrWideT < 64 ? kFusedGrWideT : 64;
        for (int t0 = 0; t0 < T; t0 += kGrChunk) {
            const int nt = std::min(kGrChunk, T - t0);
            FusedGrArgs fa[kGrChunk];
            for (int k = 0; k < nt; ++k) {
                const int t = t0 + k;
                fa[k].R = R_ + (size_t) t * HC * N; fa[k].R_out = R_ + (size_t) t * HC * N; fa[k].apply = false;
                fa[k].w_norm = f32("attn_hyper_connection.hc_norm.weight");
                if (bm_q8_adown_ && bm_q8_aup_) {
                    fa[k].q8_down = bm_q8_adown_; fa[k].q8_up = bm_q8_aup_;
                    if (bm_q8_ainj_) fa[k].q8_inject = bm_q8_ainj_;
                    else fa[k].w_inject = bf16("attn_hyper_connection.block_inject_weight.weight");
                } else {
                    fa[k].w_down = bf16("attn_hyper_connection.input_mix_weight_down.weight");
                    fa[k].w_up = bf16("attn_hyper_connection.input_mix_weight_up.weight");
                    fa[k].w_inject = bf16("attn_hyper_connection.block_inject_weight.weight");
                }
                fa[k].eps = EPS; fa[k].lo = lo_ + t * g.hc_lr; fa[k].rs = rs_ + t * HC;
                fa[k].inject_out = inj_ + t * HC; fa[k].mixed = mixed_ + t * N;
                if (qfuse_hc) fa[k].q8_mixed = xq + (size_t) t * (N / 32) * 36;
            }
            if (!fused_gr_read_multi(fa, nt, xn_, cs)) q8_attn = false;
        }
        if (!q8_attn) native_quantize_q8_1(mixed_, xq, (int) N, T, cs);
        native_mmvq(wt_k_proj, wp_k_proj, xq, kcur_, (int) N, (int) (NKV * HD), T, cs);
        native_mmvq(wt_v_proj, wp_v_proj, xq, vcur_, (int) N, (int) (NKV * HD), T, cs);
        const bool fuse_nr = native_rope_enabled() && native_norm_rope_usable((int) HD, (int) s.n_rot);
        if (T == 1 && fuse_nr) {
            native_qsa_rms_norm_rope(kcur_, (int) HD, f32("self_attn.k_norm.weight"), kcur_, (int) NKV, (int) HD,
                                     (int) s.n_rot, EPS, rope_scaling(), pos_d, cs);
        } else if (pos_kv_d != nullptr && fuse_nr) {
            native_qsa_rms_norm_rope(kcur_, (int) HD, f32("self_attn.k_norm.weight"), kcur_, (int) (T * NKV), (int) HD,
                                     (int) s.n_rot, EPS, rope_scaling(), pos_kv_d, cs);
        } else if (pos_kv_d != nullptr && native_rope_enabled()) {
            native_qsa_rms_norm_weighted(kcur_, f32("self_attn.k_norm.weight"), kcur_, (int) HD, (int) (T * NKV), EPS, cs);
            native_rope_apply(kcur_, kcur_, (int) (T * NKV), (int) HD, (int) s.n_rot, rope_scaling(), pos_kv_d, cs);
        } else {
            native_qsa_rms_norm_weighted(kcur_, f32("self_attn.k_norm.weight"), kcur_, (int) HD, (int) (T * NKV), EPS, cs);
            for (int t = 0; t < T; ++t) {
                float* kc = kcur_ + (size_t) t * NKV * HD;
                if (native_rope_enabled())
                    native_rope_apply(kc, kc, (int) NKV, (int) HD, (int) s.n_rot, rope_scaling(), pos_d + t * NH, cs);
                else
                    rope_neox_apply(kc, kc, (int) NKV, (int) HD, (int) s.n_rot, states[t]->cos_tab, states[t]->sin_tab,
                                    pos_d + t * NH, cs);
            }
        }
        if (st_.kv_rot) {
            fwht256_inplace_cuda(kcur_, (int64_t) T * NKV, cs);
            fwht256_inplace_cuda(vcur_, (int64_t) T * NKV, cs);
        }
        // Each row appends into its own slot's QsaState (single-launch indirect when pools_d is provided,
        // else grouped INT8 KV or per-slot).
        if (pools_d != nullptr) {
            const int cur_stride = (int) (NKV * HD);
            if (st_.kv_q4)
                kv_append_q4_indirect(pools_d, step_d, 4, kcur_, vcur_, cur_stride, T, s, cs);
            else if (st_.kv_int8)
                kv_append_q8_indirect(pools_d, step_d, 4, kcur_, vcur_, cur_stride, T, s, cs);
            else
                kv_append_fp16_indirect(pools_d, step_d, 4, kcur_, vcur_, cur_stride, T, s, cs);
        } else if ((strata::core::r9700_q4_active() || strata::core::kqp_parallel_or_amd_batch()) && T >= 2 &&
                   std::all_of(states, states + T, [](const QsaState* st) { return !st->kv_q4 && st->kv_int8; })) {
            for (int t0 = 0; t0 < T; t0 += kKvAppendMaxGroups) {
                const int m = std::min(T - t0, kKvAppendMaxGroups);
                KvAppendQ8Groups gq{};
                gq.ng = m;
                for (int i = 0; i < m; ++i) {
                    const QsaState& st = *states[t0 + i];
                    gq.group[i] = {st.k_q, st.v_q, st.k_scale, st.v_scale, st.page_table, st.host, i, 1};
                }
                kv_append_q8_groups(gq, step_d + t0 * 4, 4, kcur_ + (size_t) t0 * NKV * HD,
                                    vcur_ + (size_t) t0 * NKV * HD, (int) (NKV * HD), m, s, cs);
            }
        } else {
            bool appended_q8_groups = false;
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_USE_SYCL)
            if (T > 1 && T <= kKvAppendMaxGroups && !st_.kv_q4 && st_.kv_int8 && !st_.kv_hybrid) {
                KvAppendQ8Groups groups{};
                bool grp_ok = true;
                for (int t = 0; t < T && grp_ok; ++t) {
                    const QsaState& st = *states[t];
                    if (!st.kv_int8 || st.kv_q4 || st.kv_hybrid) { grp_ok = false; break; }
                    for (int j = 0; j < groups.ng; ++j) {
                        const auto& prev = groups.group[j];
                        if (prev.page_table == st.page_table || prev.k_q == st.k_q || prev.v_q == st.v_q ||
                            prev.k_scale == st.k_scale || prev.v_scale == st.v_scale ||
                            (st.host.k_q && prev.host.k_q == st.host.k_q) ||
                            (st.host.v_q && prev.host.v_q == st.host.v_q) ||
                            (st.host.k_scale && prev.host.k_scale == st.host.k_scale) ||
                            (st.host.v_scale && prev.host.v_scale == st.host.v_scale)) {
                            grp_ok = false;
                            break;
                        }
                    }
                    if (!grp_ok) break;
                    auto& gr = groups.group[groups.ng++];
                    gr.k_q = st.k_q; gr.v_q = st.v_q; gr.k_scale = st.k_scale; gr.v_scale = st.v_scale;
                    gr.page_table = st.page_table; gr.host = st.host; gr.first = t; gr.ntok = 1;
                }
                if (grp_ok) {
                    kv_append_q8_groups(groups, step_d, 4, kcur_, vcur_, (int) (NKV * HD), T, s, cs);
                    appended_q8_groups = true;
                }
            }
#endif
            if (!appended_q8_groups) {
                for (int t = 0; t < T; ++t) {
                    QsaState& st = *states[t];
                    if (st.kv_q4)
                        kv_append_q4_step(st.k_q4, st.v_q4, st.page_table, step_d + t * 4, kcur_ + (size_t) t * NKV * HD,
                                          vcur_ + (size_t) t * NKV * HD, s, cs, &st.host);
                    else if (st.kv_int8)
                        kv_append_q8_step(st.k_q, st.v_q, st.k_scale, st.v_scale, st.page_table, step_d + t * 4,
                                          kcur_ + (size_t) t * NKV * HD, vcur_ + (size_t) t * NKV * HD, s, cs, &st.host);
                    else
                        kv_append_step(st.k_pool, st.v_pool, st.page_table, step_d + t * 4, kcur_ + (size_t) t * NKV * HD,
                                       vcur_ + (size_t) t * NKV * HD, s, cs, &st.host, st.storage);
                }
            }
        }
    } catch (const std::exception& e) {
        err = std::string("mtp batch front: ") + e.what();
        return false;
    }
    return true;
}

bool MtpDrafter::record_rest_slots(int T, int32_t* step_d, const int32_t* pos_d, QsaState* const* states,
                                   cudaStream_t cs, std::string& err, int64_t slot_window, int64_t slot_cap,
                                   int out_step, const int32_t* floor_d,
                                   const strata::kernels::QsaAttnPools* pools_d, int kv_mode, bool kv_fp8) {
    using namespace strata::kernels;
    if (!decode_ready(err)) return false;
    const ModelGeometry& g = *g_;
    const SessionState& ss = *ss_;
    const int64_t N = g.n_embd, HC = g.hc, K = ss.k, NH = g.n_head, HD = g.head_dim;
    const int64_t use_win = slot_window >= 0 ? slot_window : window_;
    const int64_t use_cap = slot_cap > 0 ? slot_cap : cap_;
    const QsaShapes s = shapes_of(g);
    const GrShapes gs{g.n_embd, g.hc, g.hc_lr};
    int wt_q_proj, wt_o_proj;
    const void* wp_q_proj = wq("self_attn.q_proj.weight", wt_q_proj);
    const void* wp_o_proj = wq("self_attn.o_proj.weight", wt_o_proj);
    const bool fuse_nr = native_rope_enabled() && native_norm_rope_usable((int) HD, (int) s.n_rot);
    try {
        uint8_t* const xq = bm_xq_ ? bm_xq_ : xq_;
        // ---- batched Q projection + Q norm + RoPE (xq already holds mixed_[0..T-1] from Pass 2 record_front_slots)
        native_mmvq(wt_q_proj, wp_q_proj, xq, qfull_, (int) N, (int) (NH * 2 * HD), T, cs);
        if (fuse_nr) {
            native_qsa_rms_norm_rope(qfull_, (int) (2 * HD), f32("self_attn.q_norm.weight"), qcur_, (int) (T * NH),
                                     (int) HD, (int) s.n_rot, EPS, rope_scaling(), pos_d, cs);
        } else {
            if (cudaMemcpy2DAsync(qcur_, (size_t) HD * 4, qfull_, (size_t) HD * 2 * 4, (size_t) HD * 4,
                                  (size_t) (T * NH), cudaMemcpyDeviceToDevice, cs) != cudaSuccess) {
                err = "mtp batch: q split failed";
                return false;
            }
            native_qsa_rms_norm_weighted(qcur_, f32("self_attn.q_norm.weight"), qcur_, (int) HD, (int) (T * NH), EPS, cs);
            if (native_rope_enabled()) {
                native_rope_apply(qcur_, qcur_, (int) (T * NH), (int) HD, (int) s.n_rot, rope_scaling(), pos_d, cs);
            } else {
                for (int t = 0; t < T; ++t)
                    rope_neox_apply(qcur_ + (size_t) t * NH * HD, qcur_ + (size_t) t * NH * HD, (int) NH, (int) HD,
                                    (int) s.n_rot, states[t]->cos_tab, states[t]->sin_tab, pos_d + t * NH, cs);
            }
        }
        if (st_.kv_rot) fwht256_inplace_cuda(qcur_, (int64_t) T * NH, cs);

        // ---- per-slot dense attention (indirect device pools when pools_d != nullptr, else host descriptor)
        if (use_win > 0) {
            if (floor_d != nullptr) window_ids_floors(step_d, T, (int) use_win, ident_, use_cap, floor_d, cs);
            else window_ids(step_d, T, (int) use_win, ident_, use_cap, cs);
        }
        static const bool split_attn = [] {
            const char* v = std::getenv("STRATA_QSA_SPLIT_ATTN");
            return v != nullptr && std::atoi(v) != 0;
        }();
        const bool want_split = split_attn && !st_.kv_q4;
        if (pools_d != nullptr) {
            const bool fused_ind = !want_split && bm_attn_scratch_ != nullptr && bm_attn_cap_ >= use_cap &&
                                   qsa_decode_attn_slots_indirect(qcur_, pools_d, kv_mode, kv_fp8, ident_, step_d,
                                                                  use_cap, s, bm_attn_scratch_, attn_, T, cs);
            if (!fused_ind) {
                for (int t = 0; t < T; ++t) {
                    if (!qsa_decode_attn_slots_indirect(qcur_ + (size_t) t * NH * HD, pools_d + t, kv_mode, kv_fp8,
                                                        ident_ + (size_t) t * (size_t) use_cap, step_d + t * 4, use_cap, s,
                                                        attn_scratch_, attn_ + (size_t) t * NH * HD, 1, cs)) {
                        err = "mtp batch: indirect qsa decode attn unsupported";
                        return false;
                    }
                }
            }
        } else {
            QsaAttnSlotPools sp{};
            for (int t = 0; t < T; ++t) sp.p[t] = qsa_attn_pools(*states[t]);
            bool cascade_attn = false;
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_SYCL) && !defined(SYCL_LANGUAGE_VERSION)
            if (!want_split && bm_cascade_scratch_ != nullptr && bm_cascade_slots_ >= 2 &&
                bm_cascade_ != nullptr && T >= 2 && (bm_attn_scratch_ == nullptr || bm_attn_cap_ >= use_cap)) {
                cascade_attn = qsa_decode_attn_slots_cascade(qcur_, sp, ident_, step_d, use_cap, s,
                                                             bm_cascade_scratch_, bm_cascade_slots_,
                                                             attn_, T, bm_cascade_, cs);
            }
#endif
            const bool fused_attn =
                cascade_attn ||
                (!want_split && bm_attn_scratch_ != nullptr && bm_attn_cap_ >= use_cap &&
                 qsa_decode_attn_slots(qcur_, sp, ident_, step_d, use_cap, s, bm_attn_scratch_, attn_, T, cs));
            if (!fused_attn) {
                for (int t = 0; t < T; ++t) {
                    if (!(want_split &&
                          qsa_decode_attn_split(qcur_ + (size_t) t * NH * HD, sp.p[t],
                                                ident_ + (size_t) t * (size_t) use_cap, step_d + t * 4, use_cap, s,
                                                attn_scratch_, (uint64_t) attn_scratch_floats_,
                                                attn_ + (size_t) t * NH * HD, 1, cs)))
                        qsa_decode_attn_batch(qcur_ + (size_t) t * NH * HD, sp.p[t], ident_ + (size_t) t * (size_t) use_cap,
                                              step_d + t * 4, use_cap, s, attn_scratch_, attn_ + (size_t) t * NH * HD, 1, cs);
                }
            }
        }
        if (st_.kv_rot) fwht256_inplace_cuda(attn_, (int64_t) T * NH, cs);
        native_qsa_gate_apply(attn_, qfull_, attn32_, (int) (T * NH), (int) HD, cs);
        native_quantize_q8_1(attn32_, xq, (int) (NH * HD), T, cs);
        native_mmvq(wt_o_proj, wp_o_proj, xq, bo_, (int) (NH * HD), (int) N, T, cs);

        const bool qfuse_hc = mtp_qfuse_hc_on();
        bool q8_mlp = true;
        constexpr int kGrChunk = kFusedGrWideT < 64 ? kFusedGrWideT : 64;
        for (int t0 = 0; t0 < T; t0 += kGrChunk) {
            const int nt = std::min(kGrChunk, T - t0);
            FusedGrArgs fa[kGrChunk];
            for (int k = 0; k < nt; ++k) {
                const int t = t0 + k;
                fa[k].R = R_ + (size_t) t * HC * N; fa[k].R_out = R_ + (size_t) t * HC * N; fa[k].apply = true;
                fa[k].bo_prev = bo_ + t * N; fa[k].inj_prev = inj_ + t * HC;
                fa[k].w_norm = f32("mlp_hyper_connection.hc_norm.weight");
                if (bm_q8_mdown_ && bm_q8_mup_) {
                    fa[k].q8_down = bm_q8_mdown_; fa[k].q8_up = bm_q8_mup_;
                    if (bm_q8_minj_) fa[k].q8_inject = bm_q8_minj_;
                    else fa[k].w_inject = bf16("mlp_hyper_connection.block_inject_weight.weight");
                } else {
                    fa[k].w_down = bf16("mlp_hyper_connection.input_mix_weight_down.weight");
                    fa[k].w_up = bf16("mlp_hyper_connection.input_mix_weight_up.weight");
                    fa[k].w_inject = bf16("mlp_hyper_connection.block_inject_weight.weight");
                }
                fa[k].eps = EPS; fa[k].lo = lo_ + t * g.hc_lr; fa[k].rs = rs_ + t * HC;
                fa[k].inject_out = inj2_ + t * HC; fa[k].mixed = mixed_ + t * N;
                if (qfuse_hc) fa[k].q8_mixed = xq + (size_t) t * (N / 32) * 36;
            }
            if (!fused_gr_read_multi(fa, nt, xn_, cs)) q8_mlp = false;
        }

        NativeSharedWeights nsw;
        nsw.gate_data = wq("mlp.shared_expert.gate_proj.weight", nsw.gate_type);
        nsw.up_data = wq("mlp.shared_expert.up_proj.weight", nsw.up_type);
        nsw.down_data = wq("mlp.shared_expert.down_proj.weight", nsw.down_type);
        nsw.q8_1 = xq;
        const bool need_bf16_x = !shared_expert_native_bf16_enabled();
        const bool fuse_head_gr = mtp_fuse_head_gr_on() && strata::kernels::fused_gr_supported(g_->n_embd, g_->hc, g_->hc_lr);
        const bool head_mix_multi_on = mtp_head_mix_multi_on();
        static const bool branch_on = [] {
#if defined(STRATA_USE_HIP)
            return false;
#else
            const char* v = std::getenv("STRATA_MTP_SHARED_BRANCH");
            return v == nullptr || std::atoi(v) != 0;
#endif
        }();
        const bool use_branch = branch_on && side_ != nullptr && sh_fork_ != nullptr && sh_join_ != nullptr;
        cudaStream_t sh_cs = cs;
        if (use_branch) {
            if (cudaEventRecord(sh_fork_, cs) != cudaSuccess || cudaStreamWaitEvent(side_, sh_fork_, 0) != cudaSuccess) {
                err = "mtp batch: shared expert fork failed";
                return false;
            }
            sh_cs = side_;
        }
        auto shared_rows = [&]() {
            if (need_bf16_x) f32_to_bf16_bulk(mixed_, bm_x_bf16_, (int64_t) T * N, sh_cs);
            shared_expert_multi(T, mixed_, bm_x_bf16_, nsw, bf16("mlp.shared_expert_gate.weight"),
                                bm_sh_gate_, bm_sh_up_, bm_sh_g_, shared_, N, g.n_ff, sh_cs,
                                q8_mlp ? (const void*) xq : nullptr, 0);
        };
        if (use_branch) {
            shared_rows();
            if (cudaEventRecord(sh_join_, side_) != cudaSuccess) {
                err = "mtp batch: shared expert join record failed";
                return false;
            }
        }
        if (T > 1 && native_router_enabled() && g.n_expert == 512 && K == 10) {
            bf16_gemv_fp32_mmvf_multi(mixed_, N, bf16("mlp.gate.weight"), logits_, g.n_expert, (int) N, (int) g.n_expert, T, cs);
            native_router_top10_multi(logits_, ids_, w_, T, cs);
        }
#ifdef STRATA_Q4_OPT   // qwen4-opt: as in record_rest
        else if (native_router_enabled() && strata::core::q4_router_fast(g.n_expert, K)) {
            bf16_gemv_fp32_mmvf_multi(mixed_, N, bf16("mlp.gate.weight"), logits_, g.n_expert, (int) N, (int) g.n_expert, T, cs);
            native_router_topk_logits(logits_, ids_, w_, T, cs);
        }
#endif
        else {
            for (int t = 0; t < T; ++t) {
                bf16_gemv_fp32_mmvf(mixed_ + t * N, bf16("mlp.gate.weight"), logits_ + t * g.n_expert, (int) N, (int) g.n_expert, cs);
                if (native_router_enabled() && g.n_expert == 512 && K == 10)
                    native_router_top10(logits_ + t * g.n_expert, ids_ + t * K, w_ + t * K, cs);
                else
                    router_top10(logits_ + t * g.n_expert, 1, (int) g.n_expert, (int) K, ids_ + t * K, w_ + t * K, cs);
            }
        }
#if defined(STRATA_HAVE_Q4S)
        if (q4s_experts_) {
            moe_group_resident(ids_, (int) (T * K), (int) K, experts_, (int64_t) expert_blob_bytes_, grp_ptr_,
                               grp_start_, grp_counts_, hit_dst_, hit_slot_, cs);
            strata::kernels::q4s_fwht128(mixed_, q4s_xr_, T, (int) N, cs);
            strata::kernels::q4s_expert_grouped(grp_ptr_, grp_start_, grp_counts_, hit_dst_, hit_slot_,
                                                (int64_t) T * K, (int64_t) T * K, q4s_xr_, hit_scratch_, parts_,
                                                (int) N, (int) g.n_ff, cs);
        } else if (native_experts_) {
#else
        if (native_experts_) {
#endif
            moe_group_resident(ids_, (int) (T * K), (int) K, experts_, (int64_t) expert_layout_.bytes, grp_ptr_,
                               grp_start_, grp_counts_, hit_dst_, hit_slot_, cs);
            native_quantize_q8_1(mixed_, hit_xq_, (int) N, T, cs);
            native_expert_grouped(expert_layout_, grp_ptr_, grp_start_, grp_counts_, hit_dst_, hit_slot_,
                                  (int64_t) T * K, (int64_t) T * K, hit_xq_, hit_scratch_, parts_, cs);
        } else {
            moe_group_resident(ids_, (int) (T * K), (int) K, experts_, (int64_t) strata::kernels::cpu::BLOB, grp_ptr_,
                               grp_start_, grp_counts_, hit_dst_, hit_slot_, cs);
            quantize_q8_0_scaled(mixed_, hit_xq_, hit_xs_, (int64_t) T * N, cs);
            moe_grouped_s2_window(grp_ptr_, grp_start_, grp_counts_, hit_dst_, hit_slot_, (int64_t) T * K, (int64_t) T * K,
                                  hit_xq_, hit_xs_, hit_scratch_, parts_, cs, T);
        }
        if (use_branch) {
            if (cudaStreamWaitEvent(cs, sh_join_, 0) != cudaSuccess) {
                err = "mtp batch: shared expert join wait failed";
                return false;
            }
        } else {
            shared_rows();
        }
        static const bool no_multi_gr = [] {
            const char* v = std::getenv("STRATA_NO_MULTI_GR");
            return v != nullptr && v[0] != '\0' && v[0] != '0';
        }();
        if (T > 1 && native_moe_combine_enabled()) {
            native_moe_combine_multi(parts_, w_, shared_, y_, N, K, T, cs);
        } else {
            for (int t = 0; t < T; ++t) {
                if (native_moe_combine_enabled())
                    native_moe_combine(parts_ + (size_t) t * K * N, w_ + t * K, shared_ + t * N, y_ + t * N, N, K, cs);
                else
                    moe_combine(parts_ + (size_t) t * K * N, w_ + t * K, shared_ + t * N, y_ + t * N, N, K, cs);
            }
        }
        if (!fuse_head_gr) {
            if (no_multi_gr) {
                for (int t = 0; t < T; ++t)
                    gr_write(R_ + (size_t) t * HC * N, y_ + t * N, inj2_ + t * HC, gs, R_ + (size_t) t * HC * N, cs);
            } else {
                gr_write_multi(R_, y_, inj2_, gs, R_, T, cs);
            }
        }

        // ---- final mixer + batched draft head (1x lm_head weight read for all T slots)
        bool q8_head = false;
        if (fuse_head_gr) {
            q8_head = true;
            for (int t0 = 0; t0 < T; t0 += kGrChunk) {
                const int nt = std::min(kGrChunk, T - t0);
                FusedGrArgs fa[kGrChunk];
                for (int k = 0; k < nt; ++k) {
                    const int t = t0 + k;
                    fa[k].R = R_ + (size_t) t * HC * N; fa[k].R_out = R_ + (size_t) t * HC * N; fa[k].apply = true;
                    fa[k].bo_prev = y_ + t * N; fa[k].inj_prev = inj2_ + t * HC;
                    fa[k].w_norm = f32("hyper_connection_mixer.hc_norm.weight");
                    if (bm_q8_hdown_ && bm_q8_hup_) {
                        fa[k].q8_down = bm_q8_hdown_; fa[k].q8_up = bm_q8_hup_;
                    } else {
                        fa[k].w_down = bf16("hyper_connection_mixer.input_mix_weight_down.weight");
                        fa[k].w_up = bf16("hyper_connection_mixer.input_mix_weight_up.weight");
                    }
                    fa[k].w_inject = nullptr;
                    fa[k].eps = EPS; fa[k].lo = lo_ + t * g.hc_lr; fa[k].rs = rs_ + t * HC;
                    fa[k].inject_out = bm_dummy_inj_ + t * HC; fa[k].mixed = sample_ + t * N;
                    if (qfuse_hc) fa[k].q8_mixed = xq + (size_t) t * (N / 32) * 36;
                }
                if (!fused_gr_read_multi(fa, nt, xn_, cs)) q8_head = false;
            }
        } else if (head_mix_multi_on) {
            q8_head = true;
            for (int t0 = 0; t0 < T; t0 += kGrChunk) {
                const int nt = std::min(kGrChunk, T - t0);
                FusedGrArgs fa[kGrChunk];
                for (int k = 0; k < nt; ++k) {
                    const int t = t0 + k;
                    fa[k].R = R_ + (size_t) t * HC * N; fa[k].R_out = R_ + (size_t) t * HC * N; fa[k].apply = false;
                    fa[k].w_norm = f32("hyper_connection_mixer.hc_norm.weight");
                    fa[k].w_down = bf16("hyper_connection_mixer.input_mix_weight_down.weight");
                    fa[k].w_up = bf16("hyper_connection_mixer.input_mix_weight_up.weight");
                    fa[k].eps = EPS; fa[k].lo = lo_ + t * g.hc_lr; fa[k].rs = rs_ + t * HC; fa[k].mixed = sample_ + t * N;
                    if (qfuse_hc) fa[k].q8_mixed = xq + (size_t) t * (N / 32) * 36;
                }
                if (!fused_gr_read_multi(fa, nt, xn_, cs)) q8_head = false;
            }
        } else {
            for (int t = 0; t < T; ++t)
                gr_read(R_ + (size_t) t * HC * N, f32("hyper_connection_mixer.hc_norm.weight"),
                        bf16("hyper_connection_mixer.input_mix_weight_down.weight"),
                        bf16("hyper_connection_mixer.input_mix_weight_up.weight"), nullptr, EPS, gs, own_gr_,
                        sample_ + t * N, bm_dummy_inj_ + t * HC, cs);
        }
        if (!q8_head) native_quantize_q8_1(sample_, xq, (int) N, T, cs);
        const bool sub = dhead_ != nullptr;
        const int64_t nv = sub ? n_dvocab_ : n_vocab_;
        native_mmvq(sub ? dhead_type_ : head_->type(), sub ? dhead_ : head_->weights(), xq, head_logits_, (int) N,
                    (int) nv, T, cs);
        if (argmax_rows_wanted()) {
            argmax_rows(head_logits_, T, (int) nv, arg_scratch_, out_ids_, cs);
        } else {
            SamplerParams sp_g;
            sp_g.greedy = true;
            sp_g.temperature = 0.0f;
            sample_tokens(head_logits_, T, (int) nv, nullptr, 0, sp_g, out_ids_, cs);
        }
        if (multi_block_head_ops()) row_top_prob_split(head_logits_, T, (int) nv, out_ids_, probs_, top_scratch_, cs);
        else row_top_prob(head_logits_, T, (int) nv, out_ids_, probs_, cs);
        if (sub) map_ids(out_ids_, dvocab_, T, cs);
        const int out_off = out_step * bm_max_t_;
        const MappedCopy out_c[2] = {{m_bm_out_ + out_off, out_ids_, T}, {m_bm_prob_ + out_off, probs_, T}};
        copy_from_mapped_multi(out_c, 2, cs);
    } catch (const std::exception& e) {
        err = std::string("mtp batch rest: ") + e.what();
        return false;
    }
    return true;
}

bool MtpDrafter::capture_batch_slots(const std::vector<uintptr_t>& key, int n_cu, QsaState* const* states_cu, int n_acc,
                                     QsaState* const* states_acc, cudaGraphExec_t& out_exec, std::string& err,
                                     int64_t slot_window, int64_t slot_cap, int n_drafts, bool has_floor,
                                     bool indirect, int kv_mode, bool kv_fp8) {
    auto it = bm_graphs_.find(key);
    if (it != bm_graphs_.end()) {
        bm_used_[key] = ++bm_tick_;
        out_exec = it->second;
        return true;
    }
    constexpr size_t kBmGraphLimit = 64;
    if (bm_graphs_.size() >= kBmGraphLimit) {
        auto victim = bm_used_.begin();
        for (auto u = bm_used_.begin(); u != bm_used_.end(); ++u)
            if (u->second < victim->second) victim = u;
        if (cs_) (void) cudaStreamSynchronize(cs_);
        auto gi = bm_graphs_.find(victim->first);
        if (gi != bm_graphs_.end()) {
            if (gi->second) cudaGraphExecDestroy(gi->second);
            bm_graphs_.erase(gi);
        }
        bm_used_.erase(victim);
    }
    using namespace strata::kernels;
    const int64_t NH = g_->n_head;
    const int64_t NKV = g_->n_head_kv;
    const int64_t HCN = g_->hc * g_->n_embd;
    const int M = bm_max_t_;
    if (cudaStreamBeginCapture(cs_, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
        err = "mtp batch: begin capture";
        return false;
    }
    static_assert(sizeof(QsaCascadeDesc) % sizeof(int32_t) == 0,
                  "QsaCascadeDesc must be a multiple of 4 bytes for copy_from_mapped_multi");
    constexpr int64_t kCascadeWords = (int64_t) (sizeof(QsaCascadeDesc) / sizeof(int32_t));
    MappedCopy in[16];
    int n_in = 0;
    auto push_copy = [&](void* dst, const void* src, int64_t words) {
        in[n_in++] = {dst, src, words};
    };
    if (n_cu > 0) {
        push_copy(bm_tok_, m_bm_tok_, n_cu);
        push_copy(bm_step_, m_bm_step_, (int64_t) n_cu * 4);
        push_copy(bm_pos_, m_bm_pos_, (int64_t) n_cu * NH);
        push_copy(bm_pos_kv_, m_bm_pos_kv_, (int64_t) n_cu * NKV);
    }
    const int64_t step_rows = (n_drafts > 1) ? ((int64_t) n_drafts * M) : (int64_t) n_acc;
    push_copy(bm_tok_ + M, m_bm_tok_ + M, n_acc);
    push_copy(bm_step_ + M * 4, m_bm_step_ + M * 4, step_rows * 4);
    push_copy(bm_pos_ + M * NH, m_bm_pos_ + M * NH, step_rows * NH);
    push_copy(bm_pos_kv_ + M * NKV, m_bm_pos_kv_ + M * NKV, step_rows * NKV);
    if (has_floor) push_copy(bm_floor_, m_bm_floor_, n_acc);
    if (bm_cascade_ != nullptr && m_bm_cascade_ != nullptr) push_copy(bm_cascade_, m_bm_cascade_, kCascadeWords);
    for (int i0 = 0; i0 < n_in; i0 += 8) {
        copy_from_mapped_multi(in + i0, std::min(8, n_in - i0), cs_);
    }
    if (indirect) {
        static_assert(sizeof(QsaAttnPools) % sizeof(int32_t) == 0,
                      "QsaAttnPools must be a multiple of 4 bytes for copy_from_mapped_multi");
        static_assert(sizeof(const float*) % sizeof(int32_t) == 0,
                      "const float* must be a multiple of 4 bytes for copy_from_mapped_multi");
        constexpr int64_t kPoolWords = (int64_t) (sizeof(QsaAttnPools) / sizeof(int32_t));
        constexpr int64_t kPtrWords = (int64_t) (sizeof(const float*) / sizeof(int32_t));
        MappedCopy ind[4];
        int n_ind = 0;
        if (n_cu > 0) {
            ind[n_ind++] = {bm_pools_, m_bm_pools_, (int64_t) n_cu * kPoolWords};
            ind[n_ind++] = {bm_R_src_, m_bm_R_src_, (int64_t) n_cu * kPtrWords};
        }
        ind[n_ind++] = {bm_pools_ + M, m_bm_pools_ + M, (int64_t) n_acc * kPoolWords};
        ind[n_ind++] = {bm_R_src_ + M, m_bm_R_src_ + M, (int64_t) n_acc * kPtrWords};
        copy_from_mapped_multi(ind, n_ind, cs_);
        if (n_cu > 0)
            gather_rows_indirect_f32(bm_R_src_, bm_Rin_cu_, n_cu, HCN, cs_);
        gather_rows_indirect_f32(bm_R_src_ + M, bm_Rin_acc_, n_acc, HCN, cs_);
    }
    bool ok = true;
    if (n_cu > 0)
        ok = record_front_slots(n_cu, bm_tok_, bm_step_, bm_pos_, bm_Rin_cu_, states_cu, cs_, err,
                                bm_pos_kv_, indirect ? bm_pools_ : nullptr);
    for (int d = 0; ok && d < n_drafts; ++d) {
        if (d > 0) {
            if (cudaMemcpyAsync(bm_tok_ + M, out_ids_, (size_t) n_acc * sizeof(int32_t),
                                cudaMemcpyDeviceToDevice, cs_) != cudaSuccess ||
                cudaMemcpyAsync(bm_Rin_acc_, R_, (size_t) n_acc * (size_t) HCN * sizeof(float),
                                cudaMemcpyDeviceToDevice, cs_) != cudaSuccess) {
                err = std::string("mtp batch: capture chain D2D failed: ") + cudaGetErrorString(cudaGetLastError());
                ok = false;
                break;
            }
        }
        int32_t* st_d = bm_step_ + (1 + d) * M * 4;
        const int32_t* ps_d = bm_pos_ + (1 + d) * M * NH;
        const int32_t* pskv_d = bm_pos_kv_ + (1 + d) * M * NKV;
        ok = record_front_slots(n_acc, bm_tok_ + M, st_d, ps_d, bm_Rin_acc_, states_acc, cs_, err,
                                pskv_d, indirect ? (bm_pools_ + M) : nullptr);
        if (ok)
            ok = record_rest_slots(n_acc, st_d, ps_d, states_acc, cs_, err, slot_window, slot_cap, d,
                                   has_floor ? bm_floor_ : nullptr,
                                   indirect ? (bm_pools_ + M) : nullptr, kv_mode, kv_fp8);
    }
    cudaGraphExec_t exec = nullptr;
    if (!finish_capture(cs_, ok, exec, "batch slots", err)) return false;
    bm_graphs_[key] = exec;
    bm_used_[key] = ++bm_tick_;
    out_exec = exec;
    return true;
}

bool MtpDrafter::draft_slots(const BatchSlotDraft* items, int n_items, std::string& err, int n_drafts) {
#if defined(STRATA_GPU_METAL)
    (void) items; (void) n_items; (void) n_drafts;
    err = "mtp batch: unsupported on Metal";
    return false;
#else
    if (!decode_ready(err)) return false;
    if (!can_draft_slots(items, n_items, n_drafts)) {
        err = "mtp batch: preconditions not met";
        return false;
    }
    const OnDevice on_device(device_);
    // Pure drafter: Verifier checks every draft token at 0-ULP exact, so running MTP in fast TC mode is 100% lossless.
    const strata::core::KqpFastDraftScope kqp_fast_draft(strata::core::kqp_parallel_active());
    if (!drain_pending(err)) return false;
    if (!ensure_batch_mtp_buffers(err, items[0].slot->cap_)) return false;

    // Canonicalize order by slot pointer so round-robin slot rotation reuses the exact same captured graphs.
    std::vector<int> order((size_t) n_items);
    for (int i = 0; i < n_items; ++i) order[(size_t) i] = i;
    std::sort(order.begin(), order.end(), [&](int a, int b) { return items[a].slot < items[b].slot; });

    const int64_t NH = g_->n_head;
    const int64_t NKV = g_->n_head_kv;
    const int64_t HCN = g_->hc * g_->n_embd;
    const int M = bm_max_t_;
    const int64_t sl_win = items[0].slot->window_;
    const int64_t sl_cap = items[0].slot->cap_;
    auto put_step = [&](int row, int64_t cell) {
        h_bm_step_[row * 4 + 0] = (int32_t) cell;
        h_bm_step_[row * 4 + 1] = (int32_t) (cell + 1);
        h_bm_step_[row * 4 + 2] = (int32_t) ((cell + 1) / 4);
        h_bm_step_[row * 4 + 3] = (int32_t) (cell + 1);
        for (int64_t h = 0; h < NH; ++h) h_bm_pos_[row * NH + h] = (int32_t) cell;
        for (int64_t h = 0; h < NKV; ++h) h_bm_pos_kv_[row * NKV + h] = (int32_t) cell;
    };

    static const bool direct_r97 = strata::core::r9700_q4_env_sub("STRATA_BATCH_MTP_NOGRAPH", true);
    static const int imode = strata::core::mtp_indirect::parse_mode(std::getenv("STRATA_BATCH_MTP_INDIRECT"));
    for (int base = 0; base < n_items; base += M) {
        const int chunk = std::min(M, n_items - base);
        QsaState* states_cu[64] = {};
        QsaState* states_acc[64] = {};
        int cu_items[64] = {};
        int keeps[64] = {};
        int max_keep = 1;
        bool any_host_spill = false;
        bool any_kv_hybrid = false;
        bool all_same_kv = true;
        bool kv_fp8 = false;
        bool any_kv_fp8 = false;
        for (int i = 0; i < chunk; ++i) {
            const int idx = order[(size_t) (base + i)];
            const BatchSlotDraft& it = items[idx];
            QsaState* st_i = &it.slot->kv_state_rw();
            states_acc[i] = st_i;
            keeps[i] = it.keep;
            if (it.keep > max_keep) max_keep = it.keep;
            if (st_i->host.k_pool != nullptr || st_i->host.k_q != nullptr || st_i->host.k_q4 != nullptr)
                any_host_spill = true;
            if (st_i->kv_hybrid) any_kv_hybrid = true;
            if (i == 0) {
                kv_fp8 = strata::kernels::qsa_pools_fp8(qsa_attn_pools(*st_i));
                any_kv_fp8 |= kv_fp8;
            } else {
                const bool fp8_i = strata::kernels::qsa_pools_fp8(qsa_attn_pools(*st_i));
                any_kv_fp8 |= fp8_i;
                if (st_i->kv_q4 != states_acc[0]->kv_q4 || st_i->kv_int8 != states_acc[0]->kv_int8 ||
                    st_i->kv_rot != states_acc[0]->kv_rot || fp8_i != kv_fp8) {
                    all_same_kv = false;
                }
            }
        }
        const bool multi_mode = (n_drafts > 1) || (max_keep > 2) || (sl_win != window_) || (sl_cap != cap_) ||
                                strata::core::kqp_parallel_or_amd_batch();
        const bool use_direct = multi_mode || (strata::core::r9700_q4_active() && direct_r97);
        static const bool split_attn_on = [] {
            const char* v = std::getenv("STRATA_QSA_SPLIT_ATTN");
            return v != nullptr && std::atoi(v) != 0;
        }();
        bool use_indirect = !use_direct && strata::core::mtp_indirect::can_use_indirect_pools(
            imode, bm_pools_ != nullptr && bm_R_src_ != nullptr, any_host_spill, any_kv_hybrid, all_same_kv,
            strata::kernels::native_rope_enabled(), split_attn_on, bm_indirect_disabled_, any_kv_fp8);
        int n_cu = 0;
        if (use_indirect || strata::core::r9700_q4_active() || multi_mode) {
            for (int i = 0; i < chunk; ++i) {
                const int idx = order[(size_t) (base + i)];
                if (items[idx].keep == 2) {
                    cu_items[n_cu] = idx;
                    states_cu[n_cu] = states_acc[i];
                    ++n_cu;
                }
            }
        } else {
            // Fixed-mask Pass 1: if any slot accepted its draft (keep == 2), run Pass 1 over all `chunk` slots
            // so all 2^chunk - 1 non-empty acceptance masks share ONE captured CUDA graph.
            n_cu = strata::core::batch_mtp_fused_catchup_count(keeps, chunk);
            for (int c = 0; c < n_cu; ++c) {
                cu_items[c] = order[(size_t) (base + c)];
                states_cu[c] = states_acc[c];
            }
        }
        const int kv_mode = strata::core::mtp_indirect::attn_kv_mode_of(states_acc[0]->kv_q4, states_acc[0]->kv_int8);
        const uint32_t kv_tag = strata::core::mtp_indirect::kv_mode_tag(
            states_acc[0]->kv_q4, states_acc[0]->kv_int8, kv_fp8, states_acc[0]->kv_rot);

        cudaGraphExec_t exec = nullptr;
        if (use_indirect) {
            const auto karr = strata::core::mtp_indirect::make_graph_key(n_cu, chunk, kv_tag);
            std::vector<uintptr_t> key(karr.begin(), karr.end());
            std::string ind_err;
            if (!capture_batch_slots(key, n_cu, states_cu, chunk, states_acc, exec, ind_err,
                                     /*slot_window=*/-1, /*slot_cap=*/-1, /*n_drafts=*/1, /*has_floor=*/false,
                                     /*indirect=*/true, kv_mode, kv_fp8)) {
                bm_indirect_disabled_ = true;
                use_indirect = false;
                std::fprintf(stderr, "strata mtp: STRATA_BATCH_MTP_INDIRECT capture declined (%s); falling back to direct\n",
                             ind_err.c_str());
            }
        }
        if (!use_indirect && !use_direct) {
            std::vector<uintptr_t> key;
            key.reserve((size_t) (2 + n_cu + chunk));
            key.push_back((uintptr_t) n_cu);
            key.push_back((uintptr_t) chunk);
            for (int c = 0; c < n_cu; ++c) key.push_back((uintptr_t) states_cu[c]);
            for (int i = 0; i < chunk; ++i) key.push_back((uintptr_t) states_acc[i]);
            if (!capture_batch_slots(key, n_cu, states_cu, chunk, states_acc, exec, err)) return false;
        }

        const Clock::time_point t0 = Clock::now();
        int64_t chunk_need = 0;
        SharedKvArena* chunk_arena = nullptr;
        for (int i = 0; i < chunk; ++i) {
            const BatchSlotDraft& it = items[order[(size_t) (base + i)]];
            const QsaState& st_i = *states_acc[i];
            if (st_i.shared_kv && st_i.shared_kv->arena) {
                chunk_arena = st_i.shared_kv->arena.get();
                const int64_t est = shared_kv_estimate_write_pages(*st_i.shared_kv, it.pos0, it.keep + n_drafts - 1);
                if (est < 0) { err = "shared_kv_pool: invalid MTP write range"; return false; }
                chunk_need += est;
            }
        }
        if (chunk_arena != nullptr && chunk_need > chunk_arena->free_pages()) {
            err = "shared_kv_pool: out of physical pages (MTP draft_slots needs " + std::to_string(chunk_need) +
                  ", " + std::to_string(chunk_arena->free_pages()) + " free)";
            return false;
        }
        for (int i = 0; i < chunk; ++i) {
            const BatchSlotDraft& it = items[order[(size_t) (base + i)]];
            QsaState& st_i = *states_acc[i];
            if (st_i.shared_kv && !shared_kv_prepare_write(*st_i.shared_kv, it.pos0, it.keep + n_drafts - 1, cs_, err)) {
                (void) cudaStreamSynchronize(cs_);
                return false;
            }
        }
        if (h_bm_cascade_ != nullptr && !use_indirect && !multi_mode && chunk <= strata::kernels::kQsaCascadeMaxSlots) {
            QsaCascadeSlotView cviews[strata::kernels::kQsaCascadeMaxSlots] = {};
            int64_t page_sz = 4;
            for (int i = 0; i < chunk; ++i) {
                const BatchSlotDraft& it = items[order[(size_t) (base + i)]];
                const QsaState& st_i = *states_acc[i];
                if (st_i.shared_kv && st_i.shared_kv->arena) {
                    cviews[i].arena = st_i.shared_kv->arena.get();
                    cviews[i].host_page_table = st_i.shared_kv->host_page_table;
                    cviews[i].max_pages = st_i.shared_kv->max_pages;
                    cviews[i].cell = it.pos0 + (it.keep - 1);
                    page_sz = st_i.shared_kv->arena->page_size;
                }
            }
            if (mtp_build_cascade_desc(cviews, chunk, window_, page_sz, 4, *h_bm_cascade_)) {
                strata::dispatch::note("mtp_prefix_cascade");
            }
        } else if (h_bm_cascade_ != nullptr) {
            std::memset(h_bm_cascade_, 0, sizeof(*h_bm_cascade_));
        }
        if (multi_mode) {
            using namespace strata::kernels;
            // Stage accepted row + all draft step positions/steps up front (rows M .. (1 + n_drafts) * M)
            bool has_floor = false;
            for (int i = 0; i < chunk; ++i) {
                const BatchSlotDraft& it = items[order[(size_t) (base + i)]];
                const int a = it.keep - 1;
                h_bm_tok_[M + i] = it.tokens[a];
                const int32_t fl = (int32_t) std::min<int64_t>(it.slot->cell_floor(), 0x7fffffff);
                h_bm_floor_[i] = fl;
                if (fl > 0) has_floor = true;
                for (int d = 0; d < n_drafts; ++d) put_step((1 + d) * M + i, it.pos0 + a + d);
            }
            std::atomic_thread_fence(std::memory_order_seq_cst);
            // Catch-up passes for slots with keep > 1 (rows 0 .. keep-2 in chronological order)
            for (int c_pass = 0; c_pass < max_keep - 1; ++c_pass) {
                int nc = 0;
                for (int i = 0; i < chunk; ++i) {
                    const int idx = order[(size_t) (base + i)];
                    const BatchSlotDraft& it = items[idx];
                    if (it.keep - 1 > c_pass) {
                        cu_items[nc] = idx;
                        states_cu[nc] = states_acc[i];
                        h_bm_tok_[nc] = it.tokens[c_pass];
                        put_step(nc, it.pos0 + c_pass);
                        ++nc;
                    }
                }
                if (nc == 0) continue;
                std::atomic_thread_fence(std::memory_order_seq_cst);
                for (int c = 0; c < nc; ++c) {
                    const BatchSlotDraft& it = items[cu_items[c]];
                    if (cudaMemcpyAsync(bm_Rin_cu_ + (size_t) c * HCN, it.R_rows + (size_t) c_pass * HCN,
                                        (size_t) HCN * sizeof(float), cudaMemcpyDeviceToDevice, cs_) != cudaSuccess) {
                        err = std::string("mtp batch: staging catch-up R failed: ") + cudaGetErrorString(cudaGetLastError());
                        return false;
                    }
                }
                const MappedCopy in_cu[4] = {
                    {bm_tok_, m_bm_tok_, nc},
                    {bm_step_, m_bm_step_, (int64_t) nc * 4},
                    {bm_pos_, m_bm_pos_, (int64_t) nc * NH},
                    {bm_pos_kv_, m_bm_pos_kv_, (int64_t) nc * NKV},
                };
                copy_from_mapped_multi(in_cu, 4, cs_);
                if (!record_front_slots(nc, bm_tok_, bm_step_, bm_pos_, bm_Rin_cu_, states_cu, cs_, err, bm_pos_kv_)) return false;
                if (c_pass + 1 < max_keep - 1) {
                    // Ensure host mapped buffers h_bm_tok_/h_bm_step_/h_bm_pos_[0..M-1] are consumed before overwriting for next catch-up pass.
                    if (cudaStreamSynchronize(cs_) != cudaSuccess) {
                        err = std::string("mtp batch: catch-up sync: ") + cudaGetErrorString(cudaGetLastError());
                        return false;
                    }
                }
            }
            // Stage accepted R_rows for Draft 0
            for (int i = 0; i < chunk; ++i) {
                const BatchSlotDraft& it = items[order[(size_t) (base + i)]];
                const int a = it.keep - 1;
                if (cudaMemcpyAsync(bm_Rin_acc_ + (size_t) i * HCN, it.R_rows + (size_t) a * HCN,
                                    (size_t) HCN * sizeof(float), cudaMemcpyDeviceToDevice, cs_) != cudaSuccess) {
                    err = std::string("mtp batch: staging accepted R failed: ") + cudaGetErrorString(cudaGetLastError());
                    return false;
                }
            }
            // Capture/replay the entire n_drafts-step chain as ONE CUDA graph keyed ONLY on (chunk, n_drafts, sl_win, sl_cap, has_floor, states_acc)
            // so varying catch-up counts never miss the graph cache!
            static const bool multi_nograph = [] {
                const char* v = std::getenv("STRATA_BATCH_MTP_NOGRAPH");
                return v != nullptr && v[0] != '\0' && v[0] != '0';
            }();
            const bool chunk_pow2 = (chunk == 16 || chunk == 32 || chunk == 64 || chunk == bm_max_t_);
            const bool use_multi_graph = !multi_nograph && !strata::core::r9700_q4_active() && chunk_pow2;
            if (use_multi_graph) {
                std::vector<uintptr_t> gkey;
                gkey.reserve((size_t) (5 + chunk));
                gkey.push_back((uintptr_t) 0x4D545047u);
                gkey.push_back((uintptr_t) chunk);
                gkey.push_back((uintptr_t) n_drafts);
                gkey.push_back((uintptr_t) ((uint64_t) sl_win ^ ((uint64_t) sl_cap << 20) ^ (has_floor ? 1ull : 0ull)));
                for (int i = 0; i < chunk; ++i) gkey.push_back((uintptr_t) states_acc[i]);
                cudaGraphExec_t mexec = nullptr;
                if (!capture_batch_slots(gkey, 0, nullptr, chunk, states_acc, mexec, err, sl_win, sl_cap, n_drafts, has_floor))
                    return false;
                if (cudaGraphLaunch(mexec, cs_) != cudaSuccess) {
                    err = std::string("mtp batch multi graph: ") + cudaGetErrorString(cudaGetLastError());
                    return false;
                }
            } else {
                // Upload Draft 0 tokens + all n_drafts step/pos rows + per-slot ring floor in one copy_from_mapped_multi
                const MappedCopy in_acc[5] = {
                    {bm_tok_ + M, m_bm_tok_ + M, chunk},
                    {bm_step_ + M * 4, m_bm_step_ + M * 4, (int64_t) n_drafts * M * 4},
                    {bm_pos_ + M * NH, m_bm_pos_ + M * NH, (int64_t) n_drafts * M * NH},
                    {bm_pos_kv_ + M * NKV, m_bm_pos_kv_ + M * NKV, (int64_t) n_drafts * M * NKV},
                    {bm_floor_, m_bm_floor_, chunk},
                };
                copy_from_mapped_multi(in_acc, has_floor ? 5 : 4, cs_);
                // Draft step 0 .. n_drafts - 1 (all async on cs_, zero intermediate host sync!)
                for (int d = 0; d < n_drafts; ++d) {
                    if (d > 0) {
                        if (cudaMemcpyAsync(bm_tok_ + M, out_ids_, (size_t) chunk * sizeof(int32_t),
                                            cudaMemcpyDeviceToDevice, cs_) != cudaSuccess ||
                            cudaMemcpyAsync(bm_Rin_acc_, R_, (size_t) chunk * (size_t) HCN * sizeof(float),
                                            cudaMemcpyDeviceToDevice, cs_) != cudaSuccess) {
                            err = std::string("mtp batch: chain step D2D failed: ") + cudaGetErrorString(cudaGetLastError());
                            return false;
                        }
                    }
                    int32_t* st_d = bm_step_ + (1 + d) * M * 4;
                    const int32_t* ps_d = bm_pos_ + (1 + d) * M * NH;
                    const int32_t* pskv_d = bm_pos_kv_ + (1 + d) * M * NKV;
                    if (!record_front_slots(chunk, bm_tok_ + M, st_d, ps_d, bm_Rin_acc_, states_acc, cs_, err, pskv_d)) return false;
                    if (!record_rest_slots(chunk, st_d, ps_d, states_acc, cs_, err, sl_win, sl_cap, d,
                                           has_floor ? bm_floor_ : nullptr))
                        return false;
                }
            }
        } else {
            for (int c = 0; c < n_cu; ++c) {
                const BatchSlotDraft& it = items[cu_items[c]];
                h_bm_tok_[c] = it.tokens[0];
                put_step(c, it.pos0);
                if (use_indirect) {
                    h_bm_pools_[c] = qsa_attn_pools(*states_cu[c]);
                    h_bm_R_src_[c] = it.R_rows;
                }
            }
            for (int i = 0; i < chunk; ++i) {
                const BatchSlotDraft& it = items[order[(size_t) (base + i)]];
                const int a = it.keep - 1;
                h_bm_tok_[M + i] = it.tokens[a];
                put_step(M + i, it.pos0 + a);
                if (use_indirect) {
                    h_bm_pools_[M + i] = qsa_attn_pools(*states_acc[i]);
                    h_bm_R_src_[M + i] = it.R_rows + (size_t) a * HCN;
                }
            }
            std::atomic_thread_fence(std::memory_order_seq_cst);

            if (!use_indirect) {
                for (int c = 0; c < n_cu; ++c) {
                    const BatchSlotDraft& it = items[cu_items[c]];
                    if (cudaMemcpyAsync(bm_Rin_cu_ + (size_t) c * HCN, it.R_rows, (size_t) HCN * sizeof(float),
                                        cudaMemcpyDeviceToDevice, cs_) != cudaSuccess) {
                        err = std::string("mtp batch: staging catch-up R failed: ") + cudaGetErrorString(cudaGetLastError());
                        return false;
                    }
                }
                for (int i = 0; i < chunk; ++i) {
                    const BatchSlotDraft& it = items[order[(size_t) (base + i)]];
                    const int a = it.keep - 1;
                    if (cudaMemcpyAsync(bm_Rin_acc_ + (size_t) i * HCN, it.R_rows + (size_t) a * HCN, (size_t) HCN * sizeof(float),
                                        cudaMemcpyDeviceToDevice, cs_) != cudaSuccess) {
                        err = std::string("mtp batch: staging accepted R failed: ") + cudaGetErrorString(cudaGetLastError());
                        return false;
                    }
                }
            }
            if (use_direct) {
                using namespace strata::kernels;
                MappedCopy in[8];
                int n_in = 0;
                if (n_cu > 0) {
                    in[n_in++] = {bm_tok_, m_bm_tok_, n_cu};
                    in[n_in++] = {bm_step_, m_bm_step_, (int64_t) n_cu * 4};
                    in[n_in++] = {bm_pos_, m_bm_pos_, (int64_t) n_cu * NH};
                }
                in[n_in++] = {bm_tok_ + M, m_bm_tok_ + M, chunk};
                in[n_in++] = {bm_step_ + M * 4, m_bm_step_ + M * 4, (int64_t) chunk * 4};
                in[n_in++] = {bm_pos_ + M * NH, m_bm_pos_ + M * NH, (int64_t) chunk * NH};
                if (bm_cascade_ != nullptr && m_bm_cascade_ != nullptr) {
                    constexpr int64_t kCascadeWords = (int64_t) (sizeof(QsaCascadeDesc) / sizeof(int32_t));
                    in[n_in++] = {bm_cascade_, m_bm_cascade_, kCascadeWords};
                }
                copy_from_mapped_multi(in, n_in, cs_);
                if (n_cu > 0 && !record_front_slots(n_cu, bm_tok_, bm_step_, bm_pos_, bm_Rin_cu_, states_cu, cs_, err)) return false;
                if (!record_front_slots(chunk, bm_tok_ + M, bm_step_ + M * 4, bm_pos_ + M * NH, bm_Rin_acc_, states_acc, cs_, err)) return false;
                if (!record_rest_slots(chunk, bm_step_ + M * 4, bm_pos_ + M * NH, states_acc, cs_, err, sl_win, sl_cap, 0)) return false;
            } else {
                if (cudaGraphLaunch(exec, cs_) != cudaSuccess) {
                    err = std::string("mtp batch: ") + cudaGetErrorString(cudaGetLastError());
                    return false;
                }
            }
        }
        (void) cudaStreamQuery(cs_);

        // Overlap per-slot NVMe PLE prefetch with the batched MTP forward on the GPU
        int32_t ple_prev[64][2] = {};
        SessionState* ple_ss_arr[64] = {};
        auto prefetch_slot_ple = [&](int i, int32_t tok) {
            SessionState* pss = ple_ss_arr[i];
            if (pss == nullptr || tok < 0) return;
            uint32_t rows16[strata::kernels::PLE_N_HEADS];
            strata::kernels::ngram_rows(&tok, ple_prev[i], 1, pss->ple.consts, rows16);
            ple_prev[i][0] = ple_prev[i][1];
            ple_prev[i][1] = tok;
            pss->ple.table->prefetch_rows(rows16);
        };
        for (int i = 0; i < chunk; ++i) {
            const BatchSlotDraft& it = items[order[(size_t) (base + i)]];
            SessionState* pss = it.slot->ple_session();
            if (pss != nullptr && pss->ple.ready() && pss->ple.table != nullptr) {
                ple_ss_arr[i] = pss;
                ple_prev[i][0] = pss->ple_prev[0];
                ple_prev[i][1] = pss->ple_prev[1];
                prefetch_slot_ple(i, it.tokens[it.keep - 1]);
            }
        }

        progress_at("mtp batch draft: waiting for the GPU");
        if (cudaStreamSynchronize(cs_) != cudaSuccess) {
            err = std::string("mtp batch: ") + cudaGetErrorString(cudaGetLastError());
            return false;
        }
        strata_load_fence();
        const double chunk_ms = ms_since(t0);
        for (int i = 0; i < chunk; ++i) {
            const BatchSlotDraft& it = items[order[(size_t) (base + i)]];
            for (int d = 0; d < n_drafts; ++d) {
                const int32_t dd = ((volatile int32_t*) h_bm_out_)[d * M + i];
                const float pp = ((volatile float*) h_bm_prob_)[d * M + i];
                it.out_drafts[d] = dd;
                if (it.out_prob != nullptr) it.out_prob[d] = pp;
                prefetch_slot_ple(i, dd);
            }
            for (int j = n_drafts; j < it.slot->max_t_ - 1; ++j) it.out_drafts[j] = 0;
            it.slot->ms_draft += chunk_ms / (double) chunk;
            ++it.slot->rounds;
        }
    }
    return true;
#endif
}

}  // namespace strata::core
