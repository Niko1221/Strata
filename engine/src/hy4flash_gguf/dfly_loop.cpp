// src/hy4flash_gguf/dfly_loop.cpp - the one Dfly request loop. See include/strata/hy4flash_gguf/dfly_loop.hpp.
#include "strata/hy4flash_gguf/dfly_loop.hpp"

#include "strata/hy4flash_gguf/dfly_cond_graph.hpp"
#include "strata/hy4flash_gguf/geometry.hpp"
#include "strata/hy4flash_gguf/indexer.hpp"
#include "strata/hy4flash_gguf/kv_cache.hpp"
#include "strata/hy4flash_gguf/mat.hpp"
#include "strata/hy4flash_gguf/wide_verify_w32.hpp"

#if !defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_USE_HIP)
#include <cuda_runtime.h>
#endif

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>

namespace strata::hy4_flash {

namespace {

std::atomic<std::uint64_t> g_sam128k_queries{0};
std::atomic<std::uint64_t> g_sam128k_hits{0};
std::atomic<std::uint64_t> g_cost_learner_rounds{0};
std::atomic<std::uint64_t> g_dfly_t_cal_updates{0};

constexpr int32_t kHy4ThinkOpenId = 120029;   // <think:opensource>
constexpr int32_t kHy4ThinkCloseId = 120030;  // </think:opensource>
double ms_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

bool log_on() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_HY4_FLASH_DFLY_LOG");
        return v != nullptr && std::atoi(v) != 0;
    }();
    return on;
}

// Override width-policy inputs only when running the diagnostic round sequence.
struct KSeq {
    std::vector<int> ks;
    bool ok = true;
    int at(long i) const { return ks[(std::size_t) (i % (long) ks.size())]; }
};
KSeq parse_k_seq(const char* name) {
    KSeq r;
    const char* v = std::getenv(name);
    if (v == nullptr || *v == '\0') return r;
    const std::string s(v);
    std::size_t i = 0;
    while (i <= s.size()) {
        const std::size_t j = std::min(s.find(',', i), s.size());
        const std::string t = s.substr(i, j - i);
        char* end = nullptr;
        const long k = std::strtol(t.c_str(), &end, 10);
        if (t.empty() || end != t.c_str() + t.size() || k < 0 || k > DflyDrafter::kMaxK) { r.ok = false; return r; }
        r.ks.push_back((int) k);
        i = j + 1;
    }
    return r;
}
const KSeq& forced_k_seq() { static const KSeq s = parse_k_seq("STRATA_HY4_FLASH_DFLY_K_SEQ"); return s; }
const KSeq& forced_kv_seq() { static const KSeq s = parse_k_seq("STRATA_HY4_FLASH_DFLY_KV_SEQ"); return s; }

#if !defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_USE_HIP)
struct GpuGreedyVerifyBuf {
    int32_t* d_inputs = nullptr;
    int32_t* d_stops = nullptr;
    int stops_cap = 0;
    own::WideVerifyVerdict* d_verdict = nullptr;
    bool ok = false;

    bool ensure(int n_stops) {
        if (!d_inputs && cudaMalloc((void**) &d_inputs, (std::size_t) own::kWideMaxTokens * sizeof(int32_t)) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
        if (!d_verdict && cudaMalloc((void**) &d_verdict, sizeof(own::WideVerifyVerdict)) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
        if (n_stops > stops_cap) {
            if (d_stops) { cudaFree(d_stops); d_stops = nullptr; stops_cap = 0; }
            const int cap = std::max(n_stops, 16);
            if (cudaMalloc((void**) &d_stops, (std::size_t) cap * sizeof(int32_t)) != cudaSuccess) {
                (void) cudaGetLastError();
                return false;
            }
            stops_cap = cap;
        }
        ok = true;
        return true;
    }
    ~GpuGreedyVerifyBuf() {
        if (d_verdict) cudaFree(d_verdict);
        if (d_stops) cudaFree(d_stops);
        if (d_inputs) cudaFree(d_inputs);
    }
};
#endif

}  // namespace

const char* dfly_finish_name(DflyFinish f) {
    switch (f) {
    case DflyFinish::stop: return "stop";
    case DflyFinish::length: return "length";
    case DflyFinish::nonfinite: return "nonfinite";
    case DflyFinish::cancel: return "cancel";
    case DflyFinish::error: return "error";
    case DflyFinish::restart_worker: return "restart_worker";
    }
    return "?";
}

bool dfly_runtime_init(DflyRuntime& rt, const Geometry& g, std::string& err) {
    const int n_blk = (int) g.layers.size() - g.n_mtp_blocks;
    // T1.5: Prune DflyCapture::sel_blocks from all 12 sparse layers down to the 5 paired DFly layers
    // ({25, 29, 33, 37, 41}), removing 58% of dead per-verify cudaMemcpyAsync traffic while keeping all
    // 12 IndexerCache::verify_vg rollback buffers completely untouched inside DflyCapture::init().
    const std::array<int, 5> want_layers = rt.drafter.loaded()
        ? rt.drafter.target_layers()
        : std::array<int, 5>{25, 29, 33, 37, 41};
    bool paired_ok = true;
    for (int b : want_layers) {
        if (b < 0 || b >= n_blk || g.layers[(std::size_t) b].attention == Attention::Sliding) {
            paired_ok = false;
            break;
        }
    }
    for (DflyCapture* c : {&rt.tail, &rt.win}) {
        c->sel_blocks.clear();
        if (paired_ok) {
            for (int b : want_layers) c->sel_blocks.push_back(b);
        } else {
            for (int b = 0; b < n_blk; ++b)
                if (g.layers[(std::size_t) b].attention != Attention::Sliding) c->sel_blocks.push_back(b);
        }
    }
    rt.tail.mode = DflyCapture::Mode::prefill_tail;
    rt.win.mode = DflyCapture::Mode::verify_window;
    // C11: Size verify capture to 32 rows (+1.66 MiB) so W=9..32 SuffixSamV2 bursts keep DFly context hot with 0 resync!
    return rt.tail.init(g, 1, err) && rt.win.init(g, own::kWideMaxTokens, err);
}

DflyFinish dfly_generate(const std::string& gguf, const Geometry& g, const std::string& pack,
                         const ForwardOptions& fo, DenseResidency& dense, KvCache& cache, DflyRuntime& rt,
                         const DflyRequest& req, std::vector<int32_t>& produced, DflyStats& st, std::string& err) {
    produced.clear();
    st = DflyStats{};
    st.reach.assign((std::size_t) DflyDrafter::kMaxK, 0);
    st.hit.assign((std::size_t) DflyDrafter::kMaxK, 0);
    st.k_rounds.assign((std::size_t) DflyDrafter::kMaxK + 1, 0);
    // A failure after the target may have been written: drop any pending proposal, force the target back to a
    // clean state, and never publish what the failed step produced.
    const auto fail = [&](const std::string& why) {
        rt.drafter.drop_pending();
        rt.trusted = false;
        std::string e2;
        const DflyResetResult rr = dfly_abort_reset(dense, cache, e2);
        if (rr == DflyResetResult::clean) {
            err = why + " (the target was reset)";
            return DflyFinish::error;
        }
        err = why + "; the reset failed too (" + e2 + ") - restart the worker";
        return DflyFinish::restart_worker;
    };

    // ---- what this request may be
    if (req.prompt == nullptr || req.prompt->empty()) { err = "dfly: an empty prompt"; return DflyFinish::error; }
    if (req.max_new < 1) { err = "dfly: max_new must be >= 1"; return DflyFinish::error; }
    const bool have_dfly_req = !req.draft_path.empty();
    const bool use_suffix_req = req.enable_suffix || [] {
        const char* e = std::getenv("STRATA_HY4_FLASH_SUFFIX_DRAFT");
        return e != nullptr && std::atoi(e) != 0;
    }();
    const int max_allowed_k = have_dfly_req ? DflyDrafter::kMaxK : SuffixSamDrafter::kMaxDraftTokens;
    if (req.k_max < 1 || req.k_max > max_allowed_k) {
        err = "dfly: k_max must be 1.." + std::to_string(max_allowed_k);
        return DflyFinish::error;
    }
    const KSeq& kseq = forced_k_seq();
    const KSeq& kvseq = forced_kv_seq();
    if (!kseq.ok || !kvseq.ok) {
        err = "dfly: STRATA_HY4_FLASH_DFLY_K_SEQ / _KV_SEQ must be a comma list of 0.." + std::to_string(DflyDrafter::kMaxK);
        return DflyFinish::error;
    }
    // The confidence window's experiment overrides, read only when it is on.
    DflyGateConfig gcfg;
    if (req.window == DflyWindow::confidence) {
        std::string perr;
        const char* gv = std::getenv("STRATA_HY4_FLASH_DFLY_GATE");
        if (gv != nullptr && !dfly_gate_config_parse(gv, gcfg, perr)) {
            err = "dfly: STRATA_HY4_FLASH_DFLY_GATE: " + perr;
            return DflyFinish::error;
        }
    }
    DflyConfidenceGate gate(gcfg, &rt.verify_costs);
    if (!rt.trusted && cache.len != 0) {
        err = "dfly: the cache is not trusted after an earlier failure; start from position 0";
        return DflyFinish::error;
    }
    if (kv_format(cache) == kKvF32) { err = "dfly: needs F16, Q8_0 or FP8 KV"; return DflyFinish::error; }
    struct DraftingHeatScope {
        DenseResidency& d;
        explicit DraftingHeatScope(DenseResidency& dense_ref) : d(dense_ref) { forward_set_drafting(d, true); }
        ~DraftingHeatScope() { forward_set_drafting(d, false); }
    } drafting_heat_scope(dense);
    const std::vector<int32_t>& prompt = *req.prompt;
    const int N = (int) prompt.size();
    const int reuse = cache.len;
    const int kp = g.idx_kpool > 0 ? g.idx_kpool : 1;
    if (reuse < 0 || reuse >= N || reuse % kp != 0) {
        err = "dfly: a reused prefix must be a multiple of " + std::to_string(kp) + " and shorter than the prompt (" +
              std::to_string(reuse) + " of " + std::to_string(N) + ")";
        return DflyFinish::error;
    }
    rt.trusted = true;
    if (N >= cache.max_tokens) {
        err = "dfly: prompt + max_new exceeds the " + std::to_string(cache.max_tokens) + " reserved positions";
        return DflyFinish::error;
    }
    int eff_max_new = req.max_new;
    if (N + eff_max_new > cache.max_tokens) {
        const int clamped = cache.max_tokens - N;
        std::fprintf(stderr, "HY4_FLASH_DFLY clamped max_new %d -> %d to fit %d reserved positions (prompt=%d)\n",
                     eff_max_new, clamped, cache.max_tokens, N);
        eff_max_new = clamped;
    }
    const int64_t vocab = g.vocab_size;
    const auto is_stop = [&](int32_t t) {
        return req.stop_tokens != nullptr &&
               std::find(req.stop_tokens->begin(), req.stop_tokens->end(), t) != req.stop_tokens->end();
    };
    Sampler host_sampler(req.sampler);
    const auto pick = [&](const float* row, const std::vector<int32_t>& h) -> int64_t {
        return req.pick ? req.pick(row, h) : host_sampler.pick(row, vocab, h);
    };
    std::vector<int32_t> history = prompt;
    std::vector<float> lg;
    const float* dlg = nullptr;   // the pass's logits on the device, with `device_logits`
    // Row j of the last pass's logits, where `pick` and `emit` want it.
    const auto row_of = [&](std::size_t j) -> const float* {
        return req.device_logits ? dlg + j * (std::size_t) vocab : lg.data() + j * (std::size_t) vocab;
    };

    // ---- the prompt, chunked EXACTLY as the caller's plain path does, so the cache and the first row are the
    // same: whole chunks while more than a chunk is left, then the rest with logits and the tail capture.
    const auto t_pf = std::chrono::steady_clock::now();
    // #521 P0 Vision OOM cap: picture prompts bypass layer-major prefill so cap chunk <= 512 tokens.
    const int chunk = req.picture != nullptr ? std::min(prefill_compute_chunk(), 512) : prefill_chunk_max();
    int done = reuse;
    // C1: Optional system-prompt SWA ring checkpoint split so new chats sharing the same system prompt
    // resume directly without re-prefilling it.
    if (req.system_checkpoint_pos > done && req.system_checkpoint_pos < N && req.on_system_checkpoint) {
        const int sys_end = req.system_checkpoint_pos;
        while (done < sys_end) {
            if (req.should_stop && req.should_stop()) return DflyFinish::cancel;
            const int take = std::min(chunk, sys_end - done);
            const std::vector<int32_t> part(prompt.begin() + done, prompt.begin() + done + take);
            ForwardOptions co = fo;
            co.picture = req.picture;
            co.rope_delta = req.picture != nullptr ? 0 : req.rope_delta;
            co.history = &history;
            co.want_logits = false;
            if (req.tail_last_row_only) co.logits_last_only = true;
            co.dfly = nullptr;
            co.exact_columns = false;
            bool cancelled = false;
            co.cancel = req.should_stop;
            co.cancelled_out = &cancelled;
            if (!forward_prefill(gguf, g, pack, part, lg, err, co)) {
                if (cancelled) return DflyFinish::cancel;
                return fail("dfly: system prompt chunk at " + std::to_string(done) + ": " + err);
            }
            done += take;
            if (req.on_prompt_chunk) req.on_prompt_chunk(done, N);
        }
        req.on_system_checkpoint(sys_end);
    }
    // P10: Absorb a tiny tail (<= 256 tokens beyond a >= 4096 superchunk) into the superchunk
    // instead of triggering a whole second 41-layer weight streaming pass!
    const int tail_merge_pad = (req.picture == nullptr && chunk >= 4096) ? 256 : 0;
    while (N - done > chunk + tail_merge_pad) {
        if (req.should_stop && req.should_stop()) return DflyFinish::cancel;   // the cache holds [0, done)
        const std::vector<int32_t> part(prompt.begin() + done, prompt.begin() + done + chunk);
        ForwardOptions co = fo;
        co.picture = req.picture;
        co.rope_delta = req.picture != nullptr ? 0 : req.rope_delta;
        co.history = &history;
        co.want_logits = false;
        if (req.tail_last_row_only) co.logits_last_only = true;   // serve's plain chunks: the head runs one row
        co.dfly = nullptr;
        co.exact_columns = false;
        bool cancelled = false;
        co.cancel = req.should_stop;
        co.cancelled_out = &cancelled;
        if (!forward_prefill(gguf, g, pack, part, lg, err, co)) {
            if (cancelled) return DflyFinish::cancel;
            return fail("dfly: prompt chunk at " + std::to_string(done) + ": " + err);
        }
        done += chunk;
        if (req.on_prompt_chunk) req.on_prompt_chunk(done, N);
    }
    if (req.should_stop && req.should_stop()) return DflyFinish::cancel;   // before any output, as the plain loops
    const std::vector<int32_t> rest(prompt.begin() + done, prompt.end());
    const bool tail_one_row = req.tail_last_row_only || (int) rest.size() > kGemmT;
    {
        ForwardOptions co = fo;
        co.picture = req.picture;
        co.rope_delta = req.picture != nullptr ? 0 : req.rope_delta;
        co.history = &history;
        co.want_logits = true;
        co.logits_last_only = tail_one_row;
        co.device_logits_out = req.device_logits ? &dlg : nullptr;
        co.dfly = have_dfly_req ? &rt.tail : nullptr;
        co.exact_columns = false;
        bool cancelled = false;
        co.cancel = req.should_stop;
        co.cancelled_out = &cancelled;
        if (have_dfly_req) rt.tail.mode = DflyCapture::Mode::prefill_tail;
        if (!forward_prefill(gguf, g, pack, rest, lg, err, co)) {
            if (cancelled) return DflyFinish::cancel;
            return fail("dfly: the prompt's last chunk: " + err);
        }
        if ((have_dfly_req && !rt.tail.valid) || (req.device_logits && dlg == nullptr))
            return fail("dfly: the prompt's last chunk: " + err);
    }
    // C1: Checkpoint SWA rings at prompt end (before decode advances them past the 32-token rewind margin!).
    if (req.on_prefill_done) req.on_prefill_done(N);
    st.prefill_ms = ms_since(t_pf);
    const float* first_row = row_of(tail_one_row ? 0 : rest.size() - 1);

    // ---- the drafter, once the target is warm: the expert tier has been sized from the VRAM that was free.
    // C8: If drafter load/bind/offload-window fails, log a clear warning and continue in plain decode
    // instead of failing every request!
    bool have_dfly = have_dfly_req;
    const bool use_suffix = use_suffix_req;
    const bool offload_verify = !dense_experts_complete(dense);
    if (have_dfly && offload_verify && !expert_window_enabled()) {
        std::fprintf(stderr,
                     "hy4_flash: WARNING: partial expert tier without offload verify window; continuing in plain decode\n");
        have_dfly = false;
    }
    if (have_dfly && !rt.drafter.loaded()) {
        std::string lerr;
        if (!rt.drafter.load(req.draft_path, g, lerr)) {
            std::fprintf(stderr, "hy4_flash: WARNING: drafter load failed (%s); continuing in plain decode\n",
                         lerr.c_str());
            have_dfly = false;
        }
    }
    if (have_dfly && req.k_max > rt.drafter.max_drafts()) {
        std::fprintf(stderr,
                     "hy4_flash: WARNING: --draft-max (%d) exceeds drafter max (%d); continuing in plain decode\n",
                     req.k_max, rt.drafter.max_drafts());
        have_dfly = false;
    }
    // Plan 3 T2 + S11: apply SSD or offload-calibrated cost ratios & small first-check cap.
    const bool ssd_active = forward_ssd_active(dense);
    if (have_dfly && (offload_verify || ssd_active) && req.window == DflyWindow::confidence &&
        std::getenv("STRATA_HY4_FLASH_DFLY_GATE") == nullptr) {
        gcfg.costs = ssd_active ? DflyCostConfig::ssd_defaults() : DflyCostConfig::offload_defaults();
        gcfg.first_round_cap = ssd_active ? 1 : 2;
        gate = DflyConfidenceGate(gcfg, &rt.verify_costs);
    }

    // ---- the first output, from the prompt's last row; it is output but not yet in the cache. Picked BEFORE
    // the drafter is bound: device logits are only valid until the next device work on the target.
    const int64_t first = pick(first_row, history);
    if (first < 0) { err = "dfly: the prompt's logits are not all finite"; return DflyFinish::nonfinite; }
    int32_t xa = (int32_t) first;
    history.push_back(xa);
    produced.push_back(xa);
    if (req.emit && !req.emit(xa, first_row)) return DflyFinish::cancel;
    if (is_stop(xa)) return DflyFinish::stop;
    if ((int) produced.size() >= eff_max_new) return DflyFinish::length;
    if (have_dfly && !rt.drafter.bound()) {
        std::string berr;
        if (!rt.drafter.bind(dense, cache, berr)) {
            std::fprintf(stderr, "hy4_flash: WARNING: drafter bind failed (%s); continuing in plain decode\n",
                         berr.c_str());
            have_dfly = false;
        }
    }
    if (have_dfly) rt.drafter.reset_shortlist_for_prompt(history.data(), history.size());
    const std::array<int, 5> layers = have_dfly ? rt.drafter.target_layers() : std::array<int, 5>{0, 0, 0, 0, 0};
    int a = N;
    DflyContext ctx;
    if (have_dfly && !dfly_context_from_capture(rt.tail, 0, layers, ctx, err)) {
        std::fprintf(stderr, "hy4_flash: WARNING: drafter tail capture unavailable (%s); continuing in plain decode\n",
                     err.c_str());
        err.clear();
        have_dfly = false;
    }
    if (use_suffix) {
        rt.suffix.reset();
        rt.suffix.set_prompt_len(prompt.size());
        // C6: Connect numeric digit-0 token ID & vocab shadow codec for line-numbered code/JSON/diff helpers!
        if (req.vocab_digit0_id >= 0) rt.suffix.set_numeric_digit0(req.vocab_digit0_id);
        if (req.has_suffix_codec) rt.suffix.set_shadow_codec(req.suffix_codec);
        // Plan 2 E4: seed optional OpenAI prediction tokens BEFORE prompt tokens.
        if (req.prediction != nullptr && !req.prediction->empty())
            rt.suffix.seed_prediction(req.prediction->data(), req.prediction->size());
        rt.suffix.append(history.data(), history.size());
    }

    // T2.3: Track `<think:opensource>` (120029) vs `</think:opensource>` (120030) regime across prompt + decode.
    bool in_think = false;
    for (int32_t tok : history) {
        if (tok == kHy4ThinkOpenId) in_think = true;
        else if (tok == kHy4ThinkCloseId) in_think = false;
    }
    gate.set_thinking(in_think);
    const float sampled_temp = req.sampler.greedy() ? 0.0f : (req.sampler.temperature <= 0.0f ? 1.0f : req.sampler.temperature);
    gate.set_sampling_temp(sampled_temp);
    uint64_t local_suffix_bypass_rounds = 0;
    const int capture_blocks_n = (int) rt.win.sel_blocks.size();
    struct V3StatsFlush {
        DflyConfidenceGate& gate_ref;
        uint64_t& bypass_ref;
        int cap_blocks;
        bool active;
        ~V3StatsFlush() {
            if (!active) return;
            dfly_turbo_v3_record_loop_stats(bypass_ref, cap_blocks,
                                            (uint64_t) gate_ref.think_updates(),
                                            (uint64_t) gate_ref.answer_updates());
            const DflyTurboV3Stats v3 = dfly_turbo_v3_stats();
            std::fprintf(stderr,
                "HY4_FLASH_DFLY_V3_STATS iq4_nl_active=%d vram_saved_mib=%.1f load_ms=%.1f "
                "rv512_hits=%llu engaged0_clamp_hits=%llu suffix_bypass_rounds=%llu "
                "capture_blocks=%d think_gate_updates=%llu answer_gate_updates=%llu "
                "shortlist_k=%d shortlist_tier0_hits=%llu shortlist_tier1_fallbacks=%llu "
                "rope_delta_rounds=%llu\n",
                v3.iq4_nl_active, v3.vram_saved_mib, v3.load_ms,
                (unsigned long long) v3.rv512_hits,
                (unsigned long long) v3.engaged0_clamp_hits,
                (unsigned long long) v3.suffix_bypass_rounds,
                v3.capture_blocks,
                (unsigned long long) v3.think_gate_updates,
                (unsigned long long) v3.answer_gate_updates,
                v3.shortlist_k,
                (unsigned long long) v3.shortlist_tier0_hits,
                (unsigned long long) v3.shortlist_tier1_fallbacks,
                (unsigned long long) v3.rope_delta_rounds);
        }
    } v3_stats_flush{gate, local_suffix_bypass_rounds, capture_blocks_n, have_dfly};

    const auto t_dec = std::chrono::steady_clock::now();
    int32_t draft[SuffixSamDrafter::kMaxDraftTokens];
    float conf[DflyDrafter::kMaxK];
    long round_index = 0;
    // Plan 3 S11: cap draft width when SSD expert store is actively reading from SSD.
    const int hw_k_cap = ssd_active ? std::min(req.k_max, 2) : req.k_max;
    // Plan 3 T2 + Wave 2 C3: Real plain AR decode measurement & adaptive backoff on EVERY card
    // (including full-resident cards!) so drafting never loses >3% vs plain decode on prose!
    double ema_accept = 1.0;
    double plain_ar_ms_ema = 0.0;
    long plain_ar_samples = 0;
    double dfly_rate_ema = 0.0;
    long dfly_rate_samples = 0;
    int slow_streak = 0;
    bool plain_probe_done = false;
    int backoff_cap = offload_verify ? std::min(hw_k_cap, ssd_active ? 1 : 3) : hw_k_cap;
    int low_streak = 0;
    int pause_left = 0;
    int pause_len = 16;
    int suffix_bypass_cooldown = 0;
    double ema_suffix_acc = 0.75;
    bool need_dfly_resync = false;

    // C6 + E9: Match-length + empirical acceptance cost pricer for suffix proposals (prevents unpriced
    // short/noisy collisions hurting prose or --kv-resident overflow, while preserving full E9 W=24..32
    // wide_verify burst speed on genuine long verbatim copy matches mlen >= 16 or high acceptance!).
    const auto price_suffix_k = [&](int mlen, int raw_k, int base_kv, SuffixSource src) -> int {
        if (raw_k <= 0) return 0;
        const bool structured = (src == SuffixSource::Numeric || src == SuffixSource::LineCodeShadow ||
                                 src == SuffixSource::JsonShadow || src == SuffixSource::DiffShadow);
        const bool kv_overflow = cache.resident_streaming && (a + base_kv + raw_k) > cache.resident_cells;
        // On full-resident cards (outside --kv-resident overflow), E9 wide_verify processes matched suffix
        // tokens at ~0.4 ms/tok, so genuine long copy matches (mlen >= 16, or mlen >= 10 with >=55% accept)
        // keep full raw_k unclipped!
        if (!offload_verify && !kv_overflow &&
            (mlen >= 16 || ((mlen >= 10 || (structured && mlen >= 8)) && ema_suffix_acc >= 0.55))) {
            return raw_k;
        }
        const double p_s = structured
            ? std::clamp(0.78 + 0.025 * static_cast<double>(mlen), 0.80, 0.985)
            : std::clamp(0.45 + 0.045 * static_cast<double>(mlen), 0.45, 0.985);
        const double eff_p = kv_overflow ? std::min(p_s, std::max(0.20, ema_suffix_acc)) : p_s;
        const auto est_cost = [&](int k_tot) -> double {
            if (k_tot <= kDflyPolicySlots) return std::max(0.05, rt.verify_costs.estimate(gcfg.costs, k_tot));
            const double c8 = std::max(0.05, rt.verify_costs.estimate(gcfg.costs, kDflyPolicySlots));
            const double c4 = std::max(0.05, rt.verify_costs.estimate(gcfg.costs, 4));
            const double slope = std::max(0.02, (c8 - c4) / 4.0);
            return c8 + static_cast<double>(k_tot - kDflyPolicySlots) * slope;
        };
        const double base_cost = (base_kv == 0 && plain_ar_ms_ema > 0.0) ? plain_ar_ms_ema : est_cost(base_kv);
        const double base_tau = (base_kv == 0) ? 1.0 : (1.0 + static_cast<double>(base_kv) * std::clamp(ema_accept, 0.35, 0.90));
        double best_rate = base_tau / std::max(0.05, base_cost);
        int best_j = 0;
        double tau = base_tau;
        double surv = 1.0;
        const int cap_j = kv_overflow ? std::min(raw_k, std::max(0, DflyDrafter::kMaxK - base_kv)) : raw_k;
        for (int j = 1; j <= cap_j; ++j) {
            surv *= eff_p;
            tau += surv;
            const double rate = tau / est_cost(base_kv + j);
            if (rate > best_rate * 1.02) {
                best_rate = rate;
                best_j = j;
            }
        }
        return best_j;
    };
    const bool c11_wide_default = [] {
        const char* e = std::getenv("STRATA_HY4_FLASH_WIDE_VERIFY_W32");
        return e == nullptr || std::atoi(e) != 0;
    }() && dense_experts_complete(dense);
    const int copy_max = [&] (int req_max) {
        const char* e = std::getenv("STRATA_HY4_FLASH_COPY_WINDOW_MAX");
        const int base_max = (c11_wide_default && req_max == 16) ? (own::kWideMaxTokens - 1) : req_max;
        const int v = e ? std::atoi(e) : base_max;
        return std::clamp(v, 1, SuffixSamDrafter::kMaxDraftTokens);
    }(req.suffix_copy_max);
    for (;;) {
        if (req.should_stop && req.should_stop()) { st.decode_ms = ms_since(t_dec); return DflyFinish::cancel; }
        if (cache.len != a || (int) history.size() != a + 1 || (have_dfly && !need_dfly_resync && ctx.source_pos != a - 1))
            return fail("dfly: internal state out of step at " + std::to_string(a));
        const auto t_round = std::chrono::steady_clock::now();
        const int remaining = eff_max_new - (int) produced.size();
        const int eff_max = (offload_verify && req.window == DflyWindow::fixed) ? std::min(hw_k_cap, backoff_cap) : hw_k_cap;
        int cap = std::min(eff_max, remaining - 1);
        // C3: Trigger one quick 2-step plain AR timing probe on ANY card (including full-resident!)
        // ONLY when acceptance is genuinely weak (< 0.30 full-resident, < 0.45 offload) so healthy
        // DFly runs never pay probe/resync overhead while losing prose runs pause automatically.
        const bool probe_needed = offload_verify
            ? (round_index >= 6 && ema_accept < 0.45 && remaining >= 12)
            : (round_index >= 8 && ema_accept < 0.30 && remaining >= 16);
        if (have_dfly && !plain_probe_done && plain_ar_samples == 0 && kseq.ks.empty() && kvseq.ks.empty() &&
            pause_left == 0 && probe_needed) {
            plain_probe_done = true;
            pause_left = 2; // step 1: pure plain AR timing; step 2: resync capture
        }
        // Plan 3 T2 + C3: 0-cost prose backoff on EVERY card — skip proposing while paused and stay on
        // the fast 1-token path (no DflyCapture overhead!), doing one capture resync right before re-probing.
        const bool t2_paused = have_dfly && kseq.ks.empty() && kvseq.ks.empty() && pause_left > 0;
        if (t2_paused) {
            cap = 0;
            --pause_left;
        }
        // One indexer plan for the whole window; otherwise shorten it (a = 2047 drafts nothing).
        while (cap > 0 && indexer_plan(g.idx_top_k, g.idx_kpool, g.idx_select_tail, a, 1).engaged !=
                              indexer_plan(g.idx_top_k, g.idx_kpool, g.idx_select_tail, a, cap + 1).engaged)
            --cap;
        int k = have_dfly ? cap : 0;
        if (have_dfly && !kseq.ks.empty()) k = std::min(cap, kseq.at(round_index));
        bool fell_back = false;
        double propose_ms = 0.0;
        int dfly_k = 0;
        int suffix_k = 0;
        bool suffix_bypass = false;
        SuffixSource bypass_src = SuffixSource::None;
        // T1.4: SuffixSamV2 Priority Bypass — query 128K Suffix-SAM BEFORE rt.drafter.propose().
        // On high-confidence long verbatim matches (match_len >= 10, step_prob >= 0.90), skip the
        // entire GPU drafter pass (t_draft = 0.00 ms!) while keeping rt.win DflyCapture active on
        // target verify so the next non-matching round stays warm with 0 resync cost.
        if (suffix_bypass_cooldown > 0) --suffix_bypass_cooldown;
        if (have_dfly && use_suffix && k > 0 && !need_dfly_resync && suffix_bypass_cooldown == 0 &&
            kseq.ks.empty() && kvseq.ks.empty() && remaining > 1 &&
            !(cache.resident_streaming && (a + DflyDrafter::kMaxK + 1) > cache.resident_cells)) {
            int max_bypass = std::min(remaining - 1, std::max(DflyDrafter::kMaxK, copy_max));
            if (ssd_active) max_bypass = std::min(max_bypass, 2);
            SamProposal sp{};
            if (rt.suffix.propose_sam(max_bypass, sp) && sp.n_branches > 0 && sp.branches[0].cont_len > 0) {
                const bool high_conf = (sp.match_len >= 16 || (sp.match_len >= 10 && ema_suffix_acc >= 0.55)) &&
                                       sp.branches[0].step_prob[0] >= 0.90f;
                if (high_conf) {
                    int legal = std::min(max_bypass, (int) sp.branches[0].cont_len);
                    if (offload_verify && sp.match_len < 16)
                        legal = std::min(legal, DflyDrafter::kMaxK);
                    while (legal > 0 && indexer_plan(g.idx_top_k, g.idx_kpool, g.idx_select_tail, a, 1).engaged !=
                                        indexer_plan(g.idx_top_k, g.idx_kpool, g.idx_select_tail, a,
                                                     std::min(legal, DflyDrafter::kMaxK) + 1).engaged)
                        --legal;
                    if (legal > 0) {
                        for (int bi = 0; bi < legal; ++bi) draft[bi] = sp.branches[0].cont_toks[bi];
                        suffix_k = legal;
                        suffix_bypass = true;
                        bypass_src = sp.source;
                        ++local_suffix_bypass_rounds;
                    }
                }
            }
        }
        if (have_dfly && k > 0 && !need_dfly_resync && !suffix_bypass) {
            const auto tp = std::chrono::steady_clock::now();
            const DflyResult r = rt.drafter.propose(xa, a, ctx, k, draft, conf, err, req.rope_delta);
            propose_ms = ms_since(tp);
            st.propose_ms += propose_ms;
            if (r == DflyResult::safe_fallback) {
                ++st.fallbacks;
                if (log_on()) std::fprintf(stderr, "DFLY fallback a=%d: %s\n", a, err.c_str());
                k = 0;
                fell_back = true;
            } else if (r != DflyResult::ok) {
                return fail("dfly: propose at " + std::to_string(a) + " (" + dfly_result_name(r) + "): " + err);
            } else {
                dfly_k = k;
            }
        } else {
            k = 0;
        }
        // How many of the k DFly drafts the verify takes.
        gate.set_thinking(in_think);
        int kv = dfly_k;
        if (dfly_k > 0 && !kvseq.ks.empty()) kv = std::min(dfly_k, kvseq.at(round_index));
        else if (dfly_k > 0 && req.window == DflyWindow::confidence) {
            kv = gate.choose(conf, dfly_k);
            if (kv == 0 && ++low_streak >= 6) {
                pause_left = pause_len;
                pause_len = std::min(pause_len * 2, 48);
                low_streak = 0;
            } else if (kv > 0) {
                low_streak = 0;
            }
        }
        // Plan 2 E2-E4 + C6: Zero-VRAM SuffixLookupDrafter with match-length cost pricing
        // (standalone OR chained after DFly via propose_after).
        if (!suffix_bypass && use_suffix && kseq.ks.empty() && remaining > 1) {
            int max_total = std::min(remaining - 1, have_dfly ? std::max(DflyDrafter::kMaxK, copy_max) : copy_max);
            if (ssd_active) max_total = std::min(max_total, 2);
            if (kv == 0) {
                g_sam128k_queries.fetch_add(1, std::memory_order_relaxed);
                const int got = rt.suffix.propose(max_total, draft);
                const int mlen = rt.suffix.last_match();
                const SuffixSource ssrc = rt.suffix.last_source();
                const bool structured_src = (ssrc == SuffixSource::Numeric || ssrc == SuffixSource::LineCodeShadow ||
                                             ssrc == SuffixSource::JsonShadow || ssrc == SuffixSource::DiffShadow);
                if (got > 0 && (!have_dfly || mlen >= 6 || structured_src)) {
                    int legal = price_suffix_k(mlen, got, 0, ssrc);
                    if (have_dfly && offload_verify && mlen < 16 && !structured_src)
                        legal = std::min(legal, DflyDrafter::kMaxK);
                    while (legal > 0 && indexer_plan(g.idx_top_k, g.idx_kpool, g.idx_select_tail, a, 1).engaged !=
                                        indexer_plan(g.idx_top_k, g.idx_kpool, g.idx_select_tail, a,
                                                     std::min(legal, DflyDrafter::kMaxK) + 1).engaged)
                        --legal;
                    if (legal > 0) {
                        g_sam128k_hits.fetch_add(1, std::memory_order_relaxed);
                        suffix_k = legal;
                    }
                }
            } else if (kv < max_total) {
                g_sam128k_queries.fetch_add(1, std::memory_order_relaxed);
                int mlen = 0;
                const int got = rt.suffix.propose_after(draft, kv, max_total - kv, draft + kv, &mlen);
                if (got > 0 && mlen >= 8) {
                    int take = price_suffix_k(mlen, got, kv, SuffixSource::SamRaw);
                    if (offload_verify && mlen < 16)
                        take = std::min(take, std::max(0, DflyDrafter::kMaxK - kv));
                    if (take > 0) {
                        g_sam128k_hits.fetch_add(1, std::memory_order_relaxed);
                        suffix_k = take;
                    }
                }
            }
        }
        ++round_index;
        const int total_drafts = kv + suffix_k;
        // Consume DFly's pending proposal if DFly proposed this round.
        if (dfly_k > 0) {
            const int dfly_consume_w = std::min(kv + 1, DflyDrafter::kMaxK + 1);
            if (!rt.drafter.consume_pending(a, dfly_consume_w, ctx.generation, err))
                return fail("dfly: the verify does not match the pending proposal: " + err);
        }

        // ---- the verify: supports single-chunk (<= 8 rows), C11 dynamic wide-batch verify (W = 9..32
        // on SuffixSamV2 exact-match bursts when experts are resident), and Plan 2 E3 multi-chunk copy windows!
        static const bool c11_wide_on = [] {
            const char* e = std::getenv("STRATA_HY4_FLASH_WIDE_VERIFY_W32");
            return e == nullptr || std::atoi(e) != 0;
        }();
        static const bool c8_gpu_greedy_on = [] {
            const char* e = std::getenv("STRATA_HY4_FLASH_GPU_GREEDY_VERIFY");
            return e == nullptr || std::atoi(e) != 0;
        }();
        int max_chunk_drafts = DflyDrafter::kMaxK; // 7 drafts + 1 anchor = 8 rows per GPU verify graph
        const bool kv_res_overflow = cache.resident_streaming && (a + total_drafts + 1) > cache.resident_cells;
        if (c11_wide_on && !kv_res_overflow && total_drafts > DflyDrafter::kMaxK && dense_experts_complete(dense)) {
            const int kv_headroom = std::max(0, cache.max_tokens - a);
            const own::WideWindowDecision wd = own::choose_wide_verify_window(
                suffix_k >= 10 ? suffix_k : total_drafts,
                suffix_bypass ? 0.95f : 0.92f,
                /*vram_resident_frac=*/1.0f,
                remaining,
                kv_headroom);
            if (wd.use_wide_path && wd.window_w > DflyDrafter::kMaxK + 1) {
                max_chunk_drafts = std::min(own::kWideMaxTokens - 1, wd.window_w - 1);
            }
        }
        std::vector<int32_t> out;
        int m = 0, r = 0;
        int cur_a = a;
        int32_t cur_xa = xa;
        int verified_offset = 0;
        DflyFinish fin = DflyFinish::error;
        bool finished = false;
        double round_verify_ms = 0.0;
        const bool skip_capture = t2_paused && pause_left > 0 && suffix_k == 0;
        if (skip_capture) need_dfly_resync = true;
        bool captured_last_chunk = false;
        int last_chunk_m = 0;

        for (;;) {
            const int rem_drafts = total_drafts - verified_offset;
            int chunk_kv = std::min(rem_drafts, max_chunk_drafts);
            while (chunk_kv > 0 && indexer_plan(g.idx_top_k, g.idx_kpool, g.idx_select_tail, cur_a, 1).engaged !=
                                       indexer_plan(g.idx_top_k, g.idx_kpool, g.idx_select_tail, cur_a, chunk_kv + 1).engaged)
                --chunk_kv;
            const int w = chunk_kv + 1;
            const bool is_wide_chunk = (w > DflyDrafter::kMaxK + 1);
            std::vector<int32_t> inputs{cur_xa};
            for (int j = 0; j < chunk_kv; ++j) inputs.push_back(draft[verified_offset + j]);

#if !defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_USE_HIP)
            const bool use_gpu_greedy = c8_gpu_greedy_on && req.sampler.greedy() && !req.pick &&
                                        !req.device_logits && !req.emit_uses_logits &&
                                        w >= 1 && w <= own::kWideMaxTokens;
#else
            const bool use_gpu_greedy = false;
#endif
            ForwardOptions co = fo;
            co.picture = nullptr;
            co.rope_delta = req.rope_delta;
            co.history = &history;
            co.want_logits = true;
            const bool want_capture = have_dfly && !skip_capture;
            co.logits_last_only = (w == 1) && !want_capture;
            co.device_logits_out = (req.device_logits || use_gpu_greedy) ? &dlg : nullptr;
            std::vector<int32_t> vhead_toks;
            std::vector<float> vhead_scores;
#if !defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_USE_HIP)
            if (use_gpu_greedy && w >= 1 && w <= 16) {
                co.greedy_argmax_out = &vhead_toks;
                co.greedy_scores_out = &vhead_scores;
            }
#endif
            co.dfly = want_capture ? &rt.win : nullptr;
            co.speculative = (offload_verify && (w > 1 || want_capture)) || (!want_capture && w > 1);
            co.decode_equivalent = (offload_verify && (w > 1 || want_capture)) || is_wide_chunk;
            // Always keep exact_columns=true inside dfly_generate (including w==1 fallback steps) so
            // mw.verify_exact stays uniform Rule-E Q8_1 even if STRATA_HY4_FLASH_SM120_V3_XL=1 is set manually.
            co.exact_columns = true;
            co.wide_verify = is_wide_chunk;
            if (want_capture) rt.win.mode = DflyCapture::Mode::verify_window;
            dlg = nullptr;
            if (w > 1 && cache.has_rings() && !kv_cache_swa_snapshot(cache, cur_a, w, nullptr))
                return fail("dfly: SWA ring snapshot failed at " + std::to_string(cur_a));
            const auto tv = std::chrono::steady_clock::now();
            const bool ok = forward_prefill(gguf, g, pack, inputs, lg, err, co);
            const double c_verify_ms = ms_since(tv);
            round_verify_ms += c_verify_ms;
            st.verify_ms += c_verify_ms;
            const bool vhead_ok = (vhead_toks.size() == (std::size_t) w && vhead_scores.size() == (std::size_t) w);
            const bool rows = vhead_ok || ((req.device_logits || use_gpu_greedy) ? dlg != nullptr : lg.size() >= (std::size_t) w * (std::size_t) vocab);
            if (!ok || (want_capture && !rt.win.valid) || !rows)
                return fail("dfly: verify at " + std::to_string(cur_a) + " (w " + std::to_string(w) + "): " + err);

            int cm = 0, cr = 0;
            bool all_matched = true;
            bool gpu_verified = false;
#if !defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_USE_HIP)
            if (vhead_ok) {
                gpu_verified = true;
                dfly_cond::record_gpu_greedy_verify((std::uint64_t) w * (std::uint64_t) vocab * sizeof(float));
                for (int j = 0; j < w; ++j) {
                    if (!std::isfinite(vhead_scores[(std::size_t) j])) {
                        fin = DflyFinish::nonfinite;
                        finished = true;
                        all_matched = false;
                        break;
                    }
                    const int32_t y = vhead_toks[(std::size_t) j];
                    const bool match = (j < chunk_kv && y == draft[verified_offset + j]);
                    out.push_back(y);
                    history.push_back(y);
                    ++cm;
                    ++m;
                    if (match) { ++cr; ++r; }
                    if (is_stop(y)) { fin = DflyFinish::stop; finished = true; all_matched = false; break; }
                    if ((int) produced.size() + m >= eff_max_new) { fin = DflyFinish::length; finished = true; all_matched = false; break; }
                    if (!match) { all_matched = false; break; }
                }
                if (is_wide_chunk && cr > 0) own::wide_verify_w32_record_accepted((std::uint64_t) cr);
            } else if (use_gpu_greedy && dlg != nullptr) {
                static thread_local GpuGreedyVerifyBuf gbuf;
                const int n_stops = (req.stop_tokens != nullptr) ? (int) req.stop_tokens->size() : 0;
                if (gbuf.ensure(n_stops)) {
                    bool cp_ok = (cudaMemcpy(gbuf.d_inputs, inputs.data(),
                                             (std::size_t) w * sizeof(int32_t), cudaMemcpyHostToDevice) == cudaSuccess);
                    if (cp_ok && n_stops > 0) {
                        cp_ok = (cudaMemcpy(gbuf.d_stops, req.stop_tokens->data(),
                                            (std::size_t) n_stops * sizeof(int32_t), cudaMemcpyHostToDevice) == cudaSuccess);
                    }
                    own::WideVerifyVerdict hv{};
                    if (cp_ok &&
                        own::wide_verify_accept_greedy_gpu(dlg, (int) vocab, w, gbuf.d_inputs,
                                                           n_stops > 0 ? gbuf.d_stops : nullptr, n_stops,
                                                           gbuf.d_verdict, nullptr) &&
                        cudaMemcpy(&hv, gbuf.d_verdict, sizeof(hv), cudaMemcpyDeviceToHost) == cudaSuccess) {
                        gpu_verified = true;
                        dfly_cond::record_gpu_greedy_verify((std::uint64_t) w * (std::uint64_t) vocab * sizeof(float));
                        const int max_emit = std::min(hv.emitted_count, w);
                        for (int j = 0; j < max_emit; ++j) {
                            const int32_t y = hv.emitted[j];
                            const bool match = (j < chunk_kv && y == draft[verified_offset + j]);
                            out.push_back(y);
                            history.push_back(y);
                            ++cm;
                            ++m;
                            if (match) { ++cr; ++r; }
                            if (is_stop(y)) { fin = DflyFinish::stop; finished = true; all_matched = false; break; }
                            if ((int) produced.size() + m >= eff_max_new) { fin = DflyFinish::length; finished = true; all_matched = false; break; }
                            if (!match) { all_matched = false; break; }
                        }
                        if (!finished && hv.nonfinite) {
                            fin = DflyFinish::nonfinite;
                            finished = true;
                            all_matched = false;
                        }
                        if (is_wide_chunk && cr > 0) own::wide_verify_w32_record_accepted((std::uint64_t) cr);
                    } else {
                        (void) cudaGetLastError();
                    }
                }
            }
#endif
            if (!gpu_verified) {
                if (use_gpu_greedy && dlg != nullptr) {
                    lg.resize((std::size_t) w * (std::size_t) vocab);
                    if (cudaMemcpy(lg.data(), dlg, lg.size() * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess)
                        return fail("dfly: fallback logits D2H copy failed");
                }
                for (int j = 0; j < w; ++j) {
                    const int64_t y = pick(row_of((std::size_t) j), history);
                    if (y < 0) { fin = DflyFinish::nonfinite; finished = true; all_matched = false; break; }
                    const bool match = j < chunk_kv && y == draft[verified_offset + j];
                    out.push_back((int32_t) y);
                    history.push_back((int32_t) y);
                    ++cm;
                    ++m;
                    if (match) { ++cr; ++r; }
                    if (is_stop((int32_t) y)) { fin = DflyFinish::stop; finished = true; all_matched = false; break; }
                    if ((int) produced.size() + m >= eff_max_new) { fin = DflyFinish::length; finished = true; all_matched = false; break; }
                    if (!match) { all_matched = false; break; }
                }
                if (is_wide_chunk && cr > 0) own::wide_verify_w32_record_accepted((std::uint64_t) cr);
            }
            const int chunk_new_len = cur_a + cm;
            if (want_capture) {
                if (!dfly_rewind(dense, cache, rt.win, chunk_new_len, err))
                    return fail("dfly: rewind from " + std::to_string(cur_a + w) + " to " + std::to_string(chunk_new_len) + ": " + err);
                captured_last_chunk = true;
                last_chunk_m = cm;
                need_dfly_resync = false;
            } else {
                // Standalone suffix or T2 paused 1-token AR step: rewind KV/SWA/indexer cleanly without DflyCapture.
                if (w > 1) {
                    forward_observe_window_heat(dense, cm);
                    if (cache.has_rings() && chunk_new_len < cur_a + w) {
                        if (!kv_cache_swa_rollback(cache, chunk_new_len, nullptr))
                            return fail("dfly: SWA ring rollback failed at " + std::to_string(chunk_new_len));
                    }
                    if (IndexerCache* idx = forward_indexer(dense)) {
                        if (!indexer_cache_rewind(*idx, chunk_new_len))
                            return fail("dfly: indexer rewind failed at " + std::to_string(chunk_new_len));
                    }
                    cache.len = chunk_new_len;
                }
            }
            cur_a = chunk_new_len;
            if (cm > 0) cur_xa = out.back();
            verified_offset += chunk_kv;
            // Continue into next 8-row copy chunk (Plan 2 E3) ONLY if every draft in this chunk matched
            // AND the bonus token also matches the next drafted token!
            if (finished || !all_matched || verified_offset >= total_drafts) break;
            if (out.back() != draft[verified_offset]) break;
            // Bonus token matched draft[verified_offset]: advance past it and verify remaining suffix chunk!
            ++r;
            ++verified_offset;
            if (verified_offset >= total_drafts) break;
        }
        const int new_len = cur_a;
        const double round_ms = ms_since(t_round);
        const int dfly_r = std::min(r, kv);
        const int suffix_r = std::max(0, r - kv);
        if (use_suffix) {
            if (suffix_k > 0) {
                st.suffix_proposed += suffix_k;
                st.suffix_accepted += suffix_r;
                const double inst_sacc = static_cast<double>(suffix_r) / static_cast<double>(suffix_k);
                ema_suffix_acc = 0.70 * ema_suffix_acc + 0.30 * inst_sacc;
                rt.suffix.observe(suffix_k, suffix_r, suffix_bypass ? bypass_src : SuffixSource::None);
                if (suffix_bypass && suffix_r == 0) suffix_bypass_cooldown = 2;
            }
            if (!out.empty()) rt.suffix.append(out.data(), out.size());
        }
        if (have_dfly) {
            if (!out.empty()) rt.drafter.observe_output_tokens(out.data(), out.size());
            if (kv > 0) rt.drafter.observe_round_outcome(kv, dfly_r);
        }
        // Feed per-context-bucket trimmed-mean CostLearner (Stage W2) for every verified round.
        {
            const int cbucket = context_cost_bucket(a);
            const double busy_age_s = ms_since(t_dec) * 1e-3;
            const double verify_only_ms = std::max(0.01, round_ms - propose_ms);
            rt.cost_learner.add(cbucket, std::max(1, kv + 1), verify_only_ms, busy_age_s);
            g_cost_learner_rounds.fetch_add(1, std::memory_order_relaxed);
        }
        // C3: Measure genuine plain AR decode ms/tok (with outlier clamping) whenever we ran a
        // zero-capture 1-token step, and feed it as kv=0 baseline into rt.verify_costs!
        if (total_drafts == 0 && skip_capture && round_verify_ms > 0.0) {
            if (plain_ar_samples == 0) {
                plain_ar_ms_ema = round_verify_ms;
            } else if (round_verify_ms < 0.5 * plain_ar_ms_ema && plain_ar_samples <= 4) {
                plain_ar_ms_ema = round_verify_ms; // snap down past cold-I/O outlier
            } else {
                const double clamped = std::clamp(round_verify_ms, 0.67 * plain_ar_ms_ema, 1.50 * plain_ar_ms_ema);
                plain_ar_ms_ema += (clamped > plain_ar_ms_ema ? 0.05 : 0.20) * (clamped - plain_ar_ms_ema);
            }
            ++plain_ar_samples;
            rt.verify_costs.observe(gcfg.costs, 0, plain_ar_ms_ema);
        }
        if (have_dfly && kv > 0 && round_ms > 0.0) {
            const double inst_rate = static_cast<double>(m) / round_ms;
            if (dfly_rate_samples == 0) {
                dfly_rate_ema = inst_rate;
            } else {
                const double clamped_r = std::clamp(inst_rate, 0.50 * dfly_rate_ema, 2.00 * dfly_rate_ema);
                dfly_rate_ema = 0.85 * dfly_rate_ema + 0.15 * clamped_r;
            }
            ++dfly_rate_samples;
            // C3: On EVERY card (full-resident & offload), pause DFly whenever measured tok/ms trails
            // measured plain AR tok/ms by >3%!
            if (plain_ar_ms_ema > 0.0 && dfly_rate_samples >= 6 && kseq.ks.empty() && kvseq.ks.empty()) {
                const double plain_rate = 1.0 / plain_ar_ms_ema;
                if (dfly_rate_ema < 0.97 * plain_rate) {
                    if (++slow_streak >= 3) {
                        pause_left = pause_len;
                        pause_len = std::min(pause_len * 2, 48);
                        slow_streak = 0;
                    }
                } else {
                    slow_streak = 0;
                    if (dfly_rate_ema >= 1.03 * plain_rate) pause_len = 16;
                }
            }
        }
        // Only a round that ran what the confidence window chose teaches it (using pre-round think state).
        if (have_dfly && req.window == DflyWindow::confidence && dfly_k > 0 && !fell_back &&
            kseq.ks.empty() && kvseq.ks.empty() && suffix_k == 0) {
            gate.set_thinking(in_think);
            gate.set_sampling_temp(sampled_temp);
            const long prev_samp = gate.sampled_updates();
            gate.observe(conf, kv, m, dfly_r, round_ms - propose_ms, round_ms);
            if (gate.sampled_updates() > prev_samp) {
                g_dfly_t_cal_updates.fetch_add(1, std::memory_order_relaxed);
            }
        }
        // T2.3: Advance `<think:opensource>` / `</think:opensource>` state across committed output tokens.
        for (int32_t tok : out) {
            if (tok == kHy4ThinkOpenId) in_think = true;
            else if (tok == kHy4ThinkCloseId) in_think = false;
        }

        // ---- committed: only now statistics and output
        st.drafted += dfly_k + suffix_k;
        if (kv < dfly_k) ++st.gated;
        const int total_offered = kv + suffix_k;
        if (total_offered > 0) {
            ++st.rounds;
            st.offered += total_offered;
            st.accepted += r;
            st.round_outputs += m;
            ++st.kr[{std::min(total_offered, DflyDrafter::kMaxK), std::min(r, DflyDrafter::kMaxK)}];
            if (kv > 0) {
                ema_accept = 0.85 * ema_accept + 0.15 * ((double) dfly_r / (double) kv);
                if (offload_verify && dfly_r > 0) {
                    low_streak = 0;
                    pause_len = 16;
                }
                if (offload_verify && req.window == DflyWindow::fixed) {
                    if (dfly_r > 0) {
                        low_streak = 0;
                        pause_len = 16;
                    }
                    if (ema_accept < 0.25 && backoff_cap > 1) {
                        --backoff_cap;
                        low_streak = 0;
                    } else if (ema_accept < 0.15 && backoff_cap == 1 && dfly_r == 0) {
                        if (++low_streak >= 4) {
                            pause_left = pause_len;
                            pause_len = std::min(pause_len * 2, 64);
                            low_streak = 0;
                        }
                    } else if (ema_accept > 0.55 && backoff_cap < hw_k_cap) {
                        ++backoff_cap;
                    }
                }
            }
            for (int i = 0; i < std::min(std::min(total_offered, m), DflyDrafter::kMaxK); ++i) {
                ++st.reach[(std::size_t) i];
                if (i < r) ++st.hit[(std::size_t) i];
            }
        } else {
            ++st.ar_steps;
            if (dfly_k > 0) ++st.kv0_chosen;
        }
        ++st.k_rounds[(std::size_t) std::min(total_offered, DflyDrafter::kMaxK)];
        if (log_on()) {
            char cs[64] = "-";
            int o = 0;
            for (int j = 0; j < dfly_k && o < (int) sizeof cs - 8; ++j)
                o += std::snprintf(cs + o, sizeof cs - (std::size_t) o, j ? ",%.4f" : "%.4f", (double) conf[j]);
            const char* lim = cap == req.k_max ? "max" : (remaining - 1 <= cap ? "budget" : "boundary");
            const char* why = fell_back                                ? "fallback"
                              : suffix_k > 0 && kv == 0                ? "suffix"
                              : suffix_k > 0                           ? "dfly+suffix"
                              : !kseq.ks.empty() || !kvseq.ks.empty()  ? "seq"
                              : kv < dfly_k                            ? "gate"
                              : req.window != DflyWindow::fixed        ? "policy"
                                                                       : "fixed";
            std::fprintf(stderr, "DFLY a=%d k=%d sk=%d m=%d r=%d fin=%s propose=%.2fms verify=%.2fms cap=%d lim=%s "
                         "why=%s conf=%s round=%.2fms\n", a, dfly_k, suffix_k, m, r, finished ? dfly_finish_name(fin) : "-",
                         propose_ms, round_verify_ms, cap, lim, why, cs, round_ms);
        }
        if (m > 0) {
            a = new_len;
            xa = out.back();
            if (!finished && have_dfly && captured_last_chunk && last_chunk_m > 0) {
                if (!dfly_context_from_capture(rt.win, last_chunk_m - 1, layers, ctx, err))
                    return fail("dfly: " + err);
            }
        }
        for (int j = 0; j < m; ++j) {
            produced.push_back(out[(std::size_t) j]);
            const float* emit_row = (req.emit_uses_logits || req.device_logits) ? row_of((std::size_t) j) : nullptr;
            if (req.emit && !req.emit(out[(std::size_t) j], emit_row)) {
                st.decode_ms = ms_since(t_dec);
                return DflyFinish::cancel;
            }
        }
        if (finished) {
            st.decode_ms = ms_since(t_dec);
            if (fin == DflyFinish::nonfinite) err = "dfly: the logits are not all finite at position " + std::to_string(a + 1);
            return fin;
        }
    }
}

DflyV2Telemetry dfly_v2_telemetry() noexcept {
    DflyV2Telemetry t{};
    t.sam128k_queries = g_sam128k_queries.load(std::memory_order_relaxed);
    t.sam128k_hits = g_sam128k_hits.load(std::memory_order_relaxed);
    t.cost_learner_rounds = g_cost_learner_rounds.load(std::memory_order_relaxed);
    t.t_cal_updates = g_dfly_t_cal_updates.load(std::memory_order_relaxed);
    return t;
}

}  // namespace strata::hy4_flash
