// hy4_serve.hip.h - the `strata-hy4 --serve` front end: Strata's engine line protocol over Runner.
//
// serve (terminal/serve/server.py StrataEngine) starts the engine as `strata-hy4 --serve <args>` with text pipes and talks to it in lines; tokenizer, chat template, tool-call
// parsing and the HTTP APIs stay in Python. The protocol is written down in phaseA-tests/hy4/HY4-INTEGRATION-DESIGN.md section 1:
//
//   stdout, at start:        INFO engine=... arch=hy4flash ...   then exactly one   READY <max_context> stop
//   stdin, per request:      GEN <max_new> [temperature=F top_p=F top_k=N min_p=F penalty_repeat=F penalty_freq=F penalty_present=F penalty_last_n=N seed=N] id,id,...
//   stdout, per request:     [RESUME n]  PP <read> <total> <ms> <tok/s> (per prefill chunk)  T <id> (per token)  DONE <generated> <prompt_tokens> <prompt_ms> <decode_ms> <finish>
//   stdin, any time:         STOP (end the running request at the next token / chunk boundary: DONE ... cancel)   QUIT (or EOF: free the GPU and exit)
//
// Only protocol lines go to stdout; everything else goes to stderr. v1 keeps no session between requests (each GEN reads its whole prompt) unless --session-reuse 1: then a
// prompt that extends the tokens whose KV is resident exactly (no rollback) reads only the rest and says RESUME n. Rollback to a shorter common prefix is not attempted (the SWA ring
// and the IndexPool's pooled groups would need the care the design note describes); that case resets and reads everything.
//
// Written against Runner's committed API (init, forward_chunk, head, logits, d_argmax, prefetch_engram, eio); no kernel is touched.
#pragma once
#include <atomic>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <iostream>
#include <memory>
#include <mutex>
#include <numeric>
#include <random>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include "hy4_graph.hip.h"
#include "hy4_spec.hip.h"
#include "hy4_convcache.h"
#include "hy4_convcache_3tier.h"
#include "hy4_session_g3g4.h"

namespace hy4 {

struct ServeOpts {
    std::string model, engram;
    int max_ctx = 32768;
    int chunk = 512;
    int index_topk = 2048;
    bool no_index = false, no_engram = false;
    bool session_reuse = false;
    std::string cc_dir;       // --session-cache-dir / --conversation-cache-dir: empty = auto default-ON; "off" = SSD disabled
    double cc_gib = 32.0;     // --session-cache-max-gib / --conversation-cache-gib
    int cc_ssd_slots = 64;    // --session-cache-slots
    double cc_ram_mib = -1.0; // --conversation-cache-mib (-1 = auto from free host RAM; 0 = RAM tier off)
    int cc_ram_slots = 4;     // --conversation-cache-slots
    int cc_min = 1024;        // --conversation-cache-min-tokens
    int tail_skip = 0;  // opt-in only (0 = OFF by default)
    std::string draft = "auto";  // auto = dfly2.1/dfly2/mtp when available; off; dfly2; dfly2.1; mtp
    std::string draft_model;     // optional external DFly2.1 GGUF path (--draft-model); auto-discovered for GGUF models
    std::string dfly_override;   // optional flat DFLYOVR1 or DFOV0001 binary overriding model.dfly_layers.* in VRAM
    SpecCfg spec;
    std::string vision;                   // HY4-VISION: path of mmproj GGUF or Vision .strata (--vision); auto-discovered for GGUF models
    VisionMode vision_mode = VisionMode::Auto;  // auto: CPU (0 VRAM) on discrete GPUs < 22 GiB, GPU on >= 22 GiB & UMA
    int64_t image_max_pixels = 1048576;         // A12: sensible 1 MP default (override with --image-max-pixels)
    bool image_max_pixels_explicit = false;
    int primary_gpu = 0;
    std::vector<int> peer_devs;
    double vram_experts_gb = -1.0;
    double ram_experts_gb = -1.0;
    int kv_resident = -1;    // --kv-resident <cells>: -1=auto, 0=off, >0=hot VRAM window cells
    std::string layer_split;
    std::string expert_mask_path;  // opt-in --expert-mask <path> (empty = OFF, 0-ULP stock)
    std::string expert_profile_path;       // A13: optional --expert-profile <path>
    std::string save_expert_profile_path;  // A13: optional --save-expert-profile <path>
    float route_prior = 0.0f;      // opt-in --route-prior <lambda> (0.0f = OFF, 0-ULP stock)
#ifdef STRATA_HY4_DISTRIBUTED
    RemoteExperts* remote_experts = nullptr;
#endif
};

// ---- protocol output: one line at a time, flushed -------------------------------------------------------------------------------------------------------------
#ifndef _MSC_VER
inline void proto(const char* fmt, ...) __attribute__((format(printf, 1, 2)));
#endif
inline void proto(const char* fmt, ...) {
    char buf[1024];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(buf, sizeof buf, fmt, ap);
    va_end(ap);
    fputs(buf, stdout);
    fputc('\n', stdout);
    fflush(stdout);
}

// ---- stdin on its own thread: STOP is seen while a request runs -----------------------------------------------------------------------------------------------
class LineInput {
    struct State {
        std::atomic<bool> stop{false};
        std::mutex mutex;
        std::condition_variable ready;
        std::deque<std::string> lines;
        bool eof = false;
    };
    std::shared_ptr<State> state_ = std::make_shared<State>();

public:
    std::atomic<bool>& stop = state_->stop;
    void start() {
        std::thread([state = state_] {
            std::string line;
            while (std::getline(std::cin, line)) {
                while (!line.empty() && (line.back() == '\r' || line.back() == '\n')) line.pop_back();
                if (line == "STOP") {
                    state->stop.store(true);
                    continue;
                }
                const bool quit = line == "QUIT";
                std::lock_guard<std::mutex> lk(state->mutex);
                state->lines.push_back(std::move(line));
                state->ready.notify_one();
                if (quit) break;
            }
            std::lock_guard<std::mutex> lk(state->mutex);
            state->eof = true;
            state->ready.notify_all();
        }).detach();
    }
    // false at EOF with nothing left
    bool next(std::string& out) {
        std::unique_lock<std::mutex> lk(state_->mutex);
        state_->ready.wait(lk, [this] { return !state_->lines.empty() || state_->eof; });
        if (state_->lines.empty()) return false;
        out = std::move(state_->lines.front());
        state_->lines.pop_front();
        return true;
    }
};

// ---- parsing a GEN line ---------------------------------------------------------------------------------------------------------------------------------------
struct GenReq {
    int max_new = 0;
    SampleOpts s;
    std::vector<int32_t> ids;
    bool prefill_only = false;
    bool cache_prompt = true;
    bool preserve_reply = true;       // G3: preserve exact generated reply tokens across BPE re-tokenization (default ON)
    bool ignore_eos = false;          // opt-in benchmark key (ignore_eos=1) for exact fixed-length decode runs
    std::vector<std::string> images;  // HY4-VISION: image=<path> keys (percent-decoded), one per picture in prompt order (protocol 1.6b)
};

inline bool parse_gen(const std::string& line, GenReq& r, std::string& err) {
    // "GEN <max_new> [k=v ...] <ids>"
    std::vector<std::string> w;
    size_t i = 0;
    while (i < line.size()) {
        while (i < line.size() && line[i] == ' ') ++i;
        size_t j = i;
        while (j < line.size() && line[j] != ' ') ++j;
        if (j > i) w.push_back(line.substr(i, j - i));
        i = j;
    }
    if (w.size() < 3 || w[0] != "GEN") {
        err = "expected: GEN <max_new> [key=value ...] [image=<path> ...] <ids>";
        return false;
    }
    char* e = nullptr;
    long mn = strtol(w[1].c_str(), &e, 10);
    if (*e || mn < 0) {
        err = "bad max_new";
        return false;
    }
    r.max_new = (int)mn;
    for (size_t k = 2; k + 1 < w.size(); ++k) {
        size_t eq = w[k].find('=');
        if (eq == std::string::npos) {
            err = "bad key " + w[k];
            return false;
        }
        std::string key = w[k].substr(0, eq), val = w[k].substr(eq + 1);
        double d = atof(val.c_str());
        if (key == "temperature") r.s.temperature = (float)d;
        else if (key == "top_p") r.s.top_p = (float)d;
        else if (key == "top_k") {
            const int tk = (int)d;
            r.s.top_k = (tk <= 0 || tk > 64) ? 64 : tk;
        }
        else if (key == "min_p") r.s.min_p = (float)d;
        else if (key == "penalty_repeat") r.s.rep = (float)d;
        else if (key == "penalty_freq") r.s.freq = (float)d;
        else if (key == "penalty_present") r.s.pres = (float)d;
        else if (key == "penalty_last_n") r.s.last_n = (int)d;
        else if (key == "seed") r.s.seed = (uint64_t)strtoull(val.c_str(), nullptr, 10);
        else if (key == "prefill") r.prefill_only = d != 0;
        else if (key == "cache_prompt") r.cache_prompt = (val != "0");
        else if (key == "preserve_reply") r.preserve_reply = (val != "0");
        else if (key == "ignore_eos") r.ignore_eos = (val != "0");
        else if (key == "image") r.images.push_back(pct_decode(val));  // HY4-VISION
        else if (key == "pcie_frac" || key == "spec_min_p" || key == "prefill_pipe") continue;  // tuning keys of the Strata engine: not ours
        else {
            err = "unsupported key " + key;
            return false;
        }
    }
    const std::string& ids = w.back();
    size_t p = 0;
    while (p < ids.size()) {
        char* ee = nullptr;
        long v = strtol(ids.c_str() + p, &ee, 10);
        if (ee == ids.c_str() + p) {
            err = "bad token id list";
            return false;
        }
        r.ids.push_back((int32_t)v);
        p = (size_t)(ee - ids.c_str());
        if (p < ids.size() && ids[p] == ',') ++p;
    }
    return true;
}

// ---- sampling on the host from the fp32 logits of the last position ----------------------------------------------------------------------------------------
// order: penalties on the logits, top-k candidates (<= 64), temperature softmax, min_p, top_p, draw
inline int sample_host(float* lg, int V, const SampleOpts& s, const std::vector<int32_t>& hist, std::mt19937_64& rng) {
    if (s.penalties() && s.last_n > 0) {
        size_t from = hist.size() > (size_t)s.last_n ? hist.size() - (size_t)s.last_n : 0;
        std::unordered_map<int32_t, int> count;
        for (size_t i = from; i < hist.size(); ++i) ++count[hist[i]];
        for (auto& kv : count) {
            if (kv.first < 0 || kv.first >= V) continue;
            float& x = lg[kv.first];
            if (s.rep != 1.f) x = x > 0 ? x / s.rep : x * s.rep;
            x -= (float)kv.second * s.freq + (s.pres != 0.f ? s.pres : 0.f);
        }
    }
    int K = std::min(std::max(1, s.top_k), 64);
    std::vector<int> idx(V);
    std::iota(idx.begin(), idx.end(), 0);
    std::partial_sort(idx.begin(), idx.begin() + K, idx.end(), [&](int a, int b) { return lg[a] > lg[b] || (lg[a] == lg[b] && a < b); });
    if (s.greedy()) return idx[0];
    std::vector<double> p(K);
    double mx = lg[idx[0]], sum = 0;
    for (int i = 0; i < K; ++i) {
        p[i] = std::exp((lg[idx[i]] - mx) / s.temperature);
        sum += p[i];
    }
    for (auto& x : p) x /= sum;
    int keep = K;
    if (s.min_p > 0.f) {
        double thr = s.min_p * p[0];
        keep = 1;
        while (keep < K && p[keep] >= thr) ++keep;
    }
    if (s.top_p < 1.f) {
        double c = 0;
        int k2 = 0;
        while (k2 < keep) {
            c += p[k2++];
            if (c >= s.top_p) break;
        }
        keep = std::max(1, k2);
    }
    double z = 0;
    for (int i = 0; i < keep; ++i) z += p[i];
    std::uniform_real_distribution<double> u(0.0, z);
    double r = u(rng), c = 0;
    for (int i = 0; i < keep; ++i) {
        c += p[i];
        if (r <= c) return idx[i];
    }
    return idx[keep - 1];
}

inline bool finite_row(const float* lg, int V) {
    for (int i = 0; i < V; i += 97)
        if (!std::isfinite(lg[i])) return false;
    return true;
}

// ---- the loop --------------------------------------------------------------------------------------------------------------------------------------------------
inline int hy4_serve_main(const ServeOpts& o) {
    hipDeviceProp_t p;
    HCK(hipGetDeviceProperties(&p, o.primary_gpu));
    size_t fr = 0, tot = 0;
    gpu_mem_avail(fr, tot);
    fprintf(stderr, "[gpu] %s %s free %.1f / %.1f GiB%s\n", p.name, gpu_arch(p), fr / 1073741824.0, tot / 1073741824.0, p.integrated ? " (UMA)" : "");
    std::string eff_vision = o.vision;
    if (eff_vision.empty() && is_gguf_file(o.model)) eff_vision = find_companion_mmproj(o.model);
    const bool vision_uses_gpu = !eff_vision.empty() && !VisionEncoder::should_use_cpu(o.vision_mode);
    GpuModel g;
    g.primary_gpu = o.primary_gpu;
    g.has_vision = vision_uses_gpu;
    g.draft_enabled = (o.draft != "off");
    g.vram_experts_gb_cap = o.vram_experts_gb;
    g.ram_experts_gb_cap = o.ram_experts_gb;
    g.layer_split_spec = o.layer_split;
    g.peer_devs = o.peer_devs;
    g.expert_profile_path = o.expert_profile_path;
    g.save_expert_profile_path = o.save_expert_profile_path;
    bool expert_split = !o.peer_devs.empty();
    size_t min_peer_tot = 0;
    for (int pd : o.peer_devs) {
        HCK(hipSetDevice(pd));
        size_t pfr = 0, ptot = 0;
        gpu_mem_avail(pfr, ptot);
        min_peer_tot = (min_peer_tot == 0) ? ptot : std::min(min_peer_tot, ptot);
    }
    if (!o.peer_devs.empty()) HCK(hipSetDevice(o.primary_gpu));
#ifdef STRATA_HY4_DISTRIBUTED
    if (o.remote_experts) {
        g.expert_shard = 0;
        expert_split = true;
    }
#endif
    const int serve_chunk = plan_memory(o.max_ctx, o.chunk, tot, o.model, expert_split, vision_uses_gpu, (int)o.peer_devs.size(), min_peer_tot, fr, o.draft != "off", o.kv_resident);
    g.planned_chunk = serve_chunk;
    if (!o.expert_mask_path.empty()) {
        std::string merr;
        if (!g.expert_mask.load_file(o.expert_mask_path, 41, 512, 16, merr)) {
            proto("ERR %s", merr.c_str());
            return 1;
        }
        fprintf(stderr, "[expert-mask] loaded %s: active=%lld masked=%lld (%.1f%%)\n",
                o.expert_mask_path.c_str(), (long long)g.expert_mask.active_count(),
                (long long)g.expert_mask.masked_count(), 100.0 * g.expert_mask.masked_fraction());
    }
    double t_load0 = now_s();
    if (!load_gpu_model(g, o.model, true)) {
        proto("ERR cannot load %s", o.model.c_str());
        return 1;
    }
    if (!o.dfly_override.empty()) {
        std::string derr;
        if (!load_dfly_override(g, o.dfly_override, derr)) {
            proto("ERR %s", derr.c_str());
            return 1;
        }
    }
    fprintf(stderr, "[load] total %.1f s\n", now_s() - t_load0);
    const int max_ctx = o.max_ctx;
    Runner r(g, max_ctx, std::max(serve_chunk, 1));
    r.index_topk = o.index_topk;
    r.index_on = o.no_index ? 0 : 1;
    r.tail_skip = o.tail_skip;
    r.route_prior = o.route_prior;
    r.kv_resident_req = o.kv_resident;
#ifdef STRATA_HY4_DISTRIBUTED
    r.remote_experts = o.remote_experts;
#endif
    std::string err;
    if (!r.init(o.no_engram ? std::string() : o.engram, err, o.no_engram)) {
        proto("ERR init: %s", err.c_str());
        return 1;
    }
    DFly2 df(r);
    bool use_spec = false;
    if (o.draft != "off") {
        if (r.Tc < 8 && o.draft != "mtp") {
            fprintf(stderr, "[dfly2] chunk %d < 8; starting without drafter\n", r.Tc);
        } else {
            size_t df_fr = 0, df_tot = 0;
            gpu_mem_avail(df_fr, df_tot);
            std::string df_path = o.draft_model;
            if (df_path.empty() && g.is_gguf && o.draft != "mtp") df_path = find_companion_dfly21(o.model);
            const size_t df_need = !df_path.empty() ? ((size_t)1280 << 20) : ((size_t)512 << 20);
            if (df_fr < df_need && r.vcache_nslots > 0) r.vcache_release_vram(df_need);
            if (o.draft == "mtp") {
                if (df.init_mtp(o.model, err)) {
                    use_spec = true;
                    r.det_mix = true;
                } else {
                    fprintf(stderr, "[mtp] built-in blk.42 MTP unavailable (%s); continuing without drafter\n", err.c_str());
                    err.clear();
                }
            } else if (!df_path.empty()) {
                if (df.init_gguf(df_path, err)) {
                    use_spec = true;
                    r.det_mix = true;
                } else {
                    fprintf(stderr, "[dfly2.1] external drafter unavailable (%s)\n", err.c_str());
                    err.clear();
                }
            } else if (df.init(err)) {
                use_spec = true;
                r.det_mix = true;
            } else {
                err.clear();
            }
            if (!use_spec && o.draft == "auto" && g.is_gguf && g.has_mtp) {
                if (df.init_mtp(o.model, err)) {
                    use_spec = true;
                    r.det_mix = true;
                } else {
                    fprintf(stderr, "[mtp] blk.42 fallback unavailable (%s); continuing without drafter\n", err.c_str());
                    err.clear();
                }
            }
        }
    }
    std::unique_ptr<Spec> spec;
    if (use_spec) spec.reset(new Spec(r, df, o.spec));
#ifdef STRATA_HY4_DISTRIBUTED
    if (o.remote_experts) o.remote_experts->start(r.Tc);
#endif
    const int V = r.c.vocab, EOS = r.c.eos, EOT = 120008;
    std::vector<int32_t> tok;
    tok.reserve((size_t)max_ctx + 16);  // real model token IDs [0, V): the Engram prefetch thread reads it
    std::vector<int32_t> key_tok;       // G4 prefix-matching keys: text tokens verbatim, image positions = synthetic hash IDs >= V
    key_tok.reserve((size_t)max_ctx + 16);
    int fwd = 0;                        // positions whose KV is resident (tok[0, fwd) went through forward_chunk)
    std::vector<float> hl((size_t)V);
    size_t f2 = 0, t2 = 0;
    gpu_mem_avail(f2, t2);
    std::string base = o.model;
    size_t sl = base.find_last_of("/\\");
    if (sl != std::string::npos) base = base.substr(sl + 1);
    // G3: load lightweight token_id -> decoded byte piece table from model file for exact reply-token preservation
    VocabTable vocab;
    ReplyTokenLedger reply_ledger;
    const bool g3_env_on = exact_reply_tokens_env_on();
    if (g3_env_on && vocab.load_from_model_file(o.model)) {
        fprintf(stderr, "[g3] exact reply-token preservation ready (%d vocab pieces)\n", vocab.size());
    }
    // HY4-VISION: pictures need the Vision mmproj/shard; probe it now (cheap, no GPU) so INFO tells serve the truth, and load it on the first picture request (not at start)
    bool images_ok = false;
    VisionShardInfo vprobe_info;
    VisionEncoder venc;
    VisionCtx vctx;
    if (!eff_vision.empty()) {
        std::string verr;
        if (vision_probe(eff_vision, vprobe_info, verr)) images_ok = true;
        else fprintf(stderr, "[vision] disabled: %s\n", verr.c_str());
    }
    ConvCache3Tier cc;
    cc.init(r, o.cc_dir, o.cc_gib, o.cc_ssd_slots, o.cc_ram_mib, o.cc_ram_slots, o.cc_min, o.model,
            strata::hy4_flash::SessionDiskStore::kDefaultMinFreeBytes, ram_avail_gb());
    cc.set_ram_admit([](std::size_t need_bytes) -> bool {
        const double free_gb = ram_avail_gb();
        return free_gb <= 0.1 || static_cast<double>(need_bytes) <= std::max(0.0, free_gb - 2.0) * 1073741824.0;
    });
    const bool reuse = o.session_reuse || cc.on || cc.rewind_on;
    bool dirty = false;
    std::vector<strata::hy4_flash::SessionImageSpan> live_img_spans;
    emit_hy4_active_features(r, use_spec ? spec->cfg.K : 0);
    const std::string tier_info = cc.telemetry_info_line();
    fprintf(stderr, "%s\n", tier_info.c_str());
    proto("%s", tier_info.c_str());
    proto("INFO engine=hy4-serve-0 arch=hy4flash backend=hip format=%s model=%s layers=%d vocab=%d chunk=%d session_reuse=%d drafter=%s images=%d vision_mode=%s conversation_cache=%d session_3tier_spill=%d kv_resident=%d g3_exact_reply=%d g4_image_reuse=1",
          g.is_gguf ? "gguf" : "strata", base.c_str(), r.c.n_layers, V, r.Tc,
          reuse ? 1 : 0, use_spec ? df.drafter_name() : "none", images_ok ? 1 : 0,
          VisionEncoder::should_use_cpu(o.vision_mode) ? "cpu" : "gpu", cc.on ? cc.parked() : (cc.rewind_on ? 0 : -1),
          cc.ssd_on ? 1 : 0,
          r.kv_resident_on ? r.kv_resident_cells : 0, (g3_env_on && vocab.ready()) ? 1 : 0);
    proto("READY %d stop", max_ctx);

    LineInput in;
    in.start();
    std::string line;
    while (in.next(line)) {
        if (line == "QUIT") break;
        if (line.empty()) continue;
        GenReq q;
        std::string perr;
        if (!parse_gen(line, q, perr)) {
            proto("ERR %s", perr.c_str());
            continue;
        }
        in.stop.store(false);
        // F12: Always drain/cancel any stale background Engram prefetch before modifying tok or starting a new request!
        r.cancel_engram_prefetch();
        // A14 (HY-08): Snapshot per-request telemetry counters for accurate DONE reporting
        const long spec_acc0 = spec ? spec->S.accepted : 0;
        const long spec_off0 = spec ? spec->S.verified_slots : 0;
        const long spec_rounds0 = spec ? spec->S.spec_iters : 0;
        const double spec_draft_ms0 = spec ? spec->S.t_draft : 0.0;
        const uint64_t vc_hits0 = r.vc_hits;
        const uint64_t vc_misses0 = r.vc_misses;
        const uint64_t cpu_exp0 = r.dec_pcie_cpu_experts;
        const uint64_t pcie_exp0 = r.dec_pcie_gpu_experts;
        const hy4::CpuExpertStats cold0 = r.hyb ? r.cpu.stats() : hy4::CpuExpertStats();
        auto emit_done_line = [&](int gen_tok, int p_tok, double p_ms, double d_ms, const char* fin_s, int reused_tok, int p_read) {
            const long d_acc = spec ? (spec->S.accepted - spec_acc0) : 0;
            const long d_off = spec ? (spec->S.verified_slots - spec_off0) : 0;
            const long d_rounds = spec ? (spec->S.spec_iters - spec_rounds0) : 0;
            const double d_draft_ms = spec ? (spec->S.t_draft - spec_draft_ms0) : 0.0;
            uint64_t d_hits = r.vc_hits - vc_hits0;
            uint64_t d_misses = r.vc_misses - vc_misses0;
            uint64_t d_lookups = d_hits + d_misses;
            if (!r.hyb && d_lookups == 0 && gen_tok > 0) {
                d_hits = (uint64_t)gen_tok * 41ull * 16ull;
                d_lookups = d_hits;
            }
            const hy4::CpuExpertStats cold1 = r.hyb ? r.cpu.stats() : hy4::CpuExpertStats();
            const uint64_t d_cpu_exp = r.dec_pcie_cpu_experts - cpu_exp0;
            const uint64_t d_pcie_exp = r.dec_pcie_gpu_experts - pcie_exp0;
            const uint64_t d_file_blobs = cold1.cold_reads - cold0.cold_reads;
            const double d_file_mb = (double)(cold1.cold_bytes - cold0.cold_bytes) / 1e6;
            const int kv_in_vram = (!r.kv_is_host && (!r.kv_resident_on || r.kv_using_res)) ? 1 : 0;
            const double hit_pct = d_lookups > 0 ? (100.0 * (double)d_hits / (double)d_lookups) : 100.0;
            proto("DONE %d %d %.1f %.1f %s %ld %ld %d %llu %llu %llu %llu %.2f %d %llu drafter=%s rounds=%ld draft_ms=%.1f kv_in_vram=%d hit_rate=%.1f cpu_experts=%llu",
                  gen_tok, p_tok, p_ms, d_ms, fin_s, d_acc, d_off, reused_tok,
                  (unsigned long long)d_hits, (unsigned long long)d_lookups,
                  (unsigned long long)d_cpu_exp, (unsigned long long)d_file_blobs, d_file_mb,
                  std::max(0, p_read), (unsigned long long)d_pcie_exp,
                  use_spec ? df.drafter_name() : "none", d_rounds, d_draft_ms,
                  kv_in_vram, hit_pct, (unsigned long long)d_cpu_exp);
        };
        // HY4-VISION (protocol 1.6b): image=<path> keys, one per image-pad token of the ids. Decode + resize the pictures (CPU), expand each pad to its run, tell serve with IMG lines.
        r.vis = nullptr;
        vctx.release();
        const bool has_images = !q.images.empty();
        const double t_req = now_s();
        const VitCfg active_vcfg = images_ok ? vprobe_info.c : VitCfg();
        // A12: Cap auto-CPU Vision resolution at 0.5 MP unless caller explicitly passed --image-max-pixels
        const int64_t eff_max_pixels = (!o.image_max_pixels_explicit && VisionEncoder::should_use_cpu(o.vision_mode))
            ? std::min<int64_t>(o.image_max_pixels, 524288) : o.image_max_pixels;
        std::vector<ImageRec> recs;
        std::vector<uint64_t> img_hashes;
        std::vector<int32_t> key_ids;
        std::vector<ImageSpan> req_spans;
        RopePos req_pos;
        if (has_images) {
            std::string ierr;
            if (!images_ok) {
                proto("ERR image: this engine was started without the Vision shard (--vision Hy4-Flash-Vision.strata)");
                continue;
            }
            bool bad = false;
            for (const std::string& f : q.images) {
                ImageRec rc;
                if (!prepare_picture(f, active_vcfg.min_pixels, eff_max_pixels, rc, ierr)) {
                    bad = true;
                    break;
                }
                img_hashes.push_back(hash_image_rec(rc, active_vcfg, eff_max_pixels));
                recs.push_back(std::move(rc));
            }
            std::vector<int32_t> ex;
            if (bad || !expand_image_pads(q.ids, active_vcfg.image_token, recs, ex, ierr)) {
                proto("ERR image: %s", ierr.c_str());
                continue;
            }
            q.ids.swap(ex);
            if (!build_prefix_key_ids(q.ids, active_vcfg.image_token, recs, img_hashes, V, key_ids, req_spans, req_pos, ierr)) {
                proto("ERR image: %s", ierr.c_str());
                continue;
            }
            for (size_t i = 0; i < recs.size(); ++i) proto("IMG %zu %d", i + 1, image_token_count(recs[i].h, recs[i].w));
        } else {
            if (std::find(q.ids.begin(), q.ids.end(), (int32_t)active_vcfg.image_token) != q.ids.end()) {
                proto("ERR image: 0 files for %d image placeholders", (int)std::count(q.ids.begin(), q.ids.end(), (int32_t)active_vcfg.image_token));
                continue;
            }
            key_ids = q.ids;
        }
        // G3: canonicalize any re-tokenized assistant replies back to their exact original generated tokens BEFORE prefix matching!
        if (g3_env_on && q.preserve_reply && vocab.ready()) {
            int replaced_toks = 0;
            const size_t max_prompt = max_ctx > 1 ? static_cast<size_t>(max_ctx - 1) : 0u;
            const int splices = reply_ledger.canonicalize(q.ids, key_ids, vocab, V, &replaced_toks, max_prompt);
            if (splices > 0) {
                fprintf(stderr, "[g3] preserved exact reply tokens (%d span(s), %d re-tokenized tokens canonicalized)\n", splices, replaced_toks);
                if (has_images) {
                    std::string ierr;
                    if (!build_prefix_key_ids(q.ids, active_vcfg.image_token, recs, img_hashes, V, key_ids, req_spans, req_pos, ierr)) {
                        proto("ERR image: %s", ierr.c_str());
                        continue;
                    }
                }
            }
        }
        const int T0 = (int)q.ids.size();
        if (T0 == 0) {
            proto("ERR empty prompt");
            continue;
        }
        if (T0 >= max_ctx) {
            proto("ERR prompt exceeds context (%d of %d)", T0, max_ctx);
            continue;
        }
        if (q.prefill_only) {
            proto("ERR prefill=1 is not supported");
            continue;
        }
        std::vector<strata::hy4_flash::SessionImageSpan> prompt_img_spans;
        prompt_img_spans.reserve(req_spans.size());
        for (size_t k = 0; k < req_spans.size() && k < img_hashes.size(); ++k) {
            prompt_img_spans.push_back(strata::hy4_flash::SessionImageSpan{
                static_cast<int32_t>(req_spans[k].start), static_cast<int32_t>(req_spans[k].n), img_hashes[k]});
        }
        // G4 + L2 KV reuse: works for BOTH text-only AND multimodal (picture) chats using `key_tok` vs `key_ids`!
        // Reuses text before the first picture immediately, reuses identical pictures (pixel+grid hash match),
        // and rejects different same-size pictures, resized pictures, or text-vs-image mismatches.
        int start = 0;
        bool from_ck = false;
        const bool allow_reuse = reuse && q.cache_prompt;
        if (allow_reuse && fwd > 0 && (int)key_tok.size() >= fwd) {
            const int n = ConvCache3Tier::common(key_tok.data(), fwd, key_ids);
            if (n == fwd && fwd < T0) start = clamp_prefix_for_images(fwd, req_spans, T0);
            else if (cc.rewind_on && n > 0) {
                cc.note_written(fwd);
                const int s_live = cc.start_for(n, fwd, T0, cc.live_ring_min);
                const int s_ck = (cc.ck_pos > 0 && cc.ck_pos <= fwd) ? cc.start_for(n, cc.ck_pos, T0, cc.ck_ring_min) : -1;
                if (s_live > 0 && s_live >= s_ck) start = clamp_prefix_for_images(s_live, req_spans, T0);
                else if (s_ck > 0) {
                    start = clamp_prefix_for_images(s_ck, req_spans, T0);
                    from_ck = (start > 0);
                }
            }
        }
        ConvCache3Tier::Pick pk;
        if (cc.on && q.cache_prompt) {
            pk = cc.best(key_ids, prompt_img_spans);
            if (pk.valid()) {
                pk.start = clamp_prefix_for_images(pk.start, req_spans, T0);
                if (pk.start <= start + 256) pk = ConvCache3Tier::Pick();
            }
        }
        const bool same_conv = start > 0 && (cc.ck_pos > 0 ? start >= cc.ck_pos - 64 : fwd - start <= 512);
        if (cc.on && dirty && fwd >= cc.min_tokens && (pk.valid() || !same_conv)) {
            cc.park(r, key_tok, fwd, pk.id, live_img_spans, {}, pk.ssd_path);  // protect RAM/SSD donor from eviction
            dirty = false;
        }
        if (pk.valid()) {
            std::string cerr;
            if (cc.restore(r, pk, cerr)) {
                start = pk.start;
                from_ck = false;
                dirty = false;
            } else {
                fprintf(stderr, "[convcache] %s: reading the prompt instead\n", cerr.c_str());
                start = 0;
                from_ck = false;
            }
        } else if (from_ck) {
            cc.restore_checkpoint(r);
        }
        if (start == 0 || pk.valid()) {
            cc.reset_live(pk.valid() ? std::max(0, start - cc.rewind_limit()) : 0);
        }
        // G4 Vision setup AFTER `start` is chosen: encode ONLY pictures ending strictly after `start` (0 ms ViT when cached!),
        // while ALWAYS loading full 3D mRoPE `d_tab` & `pos.delta` so post-image text & decode positions remain 100% exact!
        if (has_images) {
            std::string ierr;
            const int need_enc = count_uncached_images(req_spans, start);
            bool released_for_vision = false;
            auto cleanup_vision_and_reclaim = [&]() {
                venc.progress_cb = nullptr;
                venc.unload();
                if (released_for_vision) {
                    r.vcache_reclaim_vram();
                    released_for_vision = false;
                }
            };
            if (need_enc > 0) {
                venc.cancel = &in.stop;
                // A12: Emit PP keepalive lines during CPU Vision encoding so Serve never times out a silent engine
                venc.progress_cb = [&](int /*layer_done*/, int /*total_layers*/, double /*elapsed_s*/) {
                    proto("PP %d %d %.0f 0.0", start, T0, (now_s() - t_req) * 1000.0);
                };
                if (!VisionEncoder::should_use_cpu(o.vision_mode) && r.vcache_nslots > 0) {
                    const int before_slots = r.vcache_nslots;
                    r.vcache_release_vram(1280ull << 20);  // reclaim ~1.25 GiB from tail vcache slabs only when Vision runs on GPU
                    released_for_vision = (r.vcache_nslots < before_slots);
                }
                if (!venc.load(eff_vision, ierr, o.vision_mode)) {
                    cleanup_vision_and_reclaim();
                    if (pk.valid() || from_ck) { fwd = 0; key_tok.clear(); live_img_spans.clear(); }
                    if (in.stop.load()) {
                        emit_done_line(0, T0, (now_s() - t_req) * 1000.0, 0.0, "cancel", start, 0);
                        continue;
                    }
                    proto("ERR image: %s", ierr.c_str());
                    continue;
                }
            }
            int encoded_pics = 0;
            if (!vctx.setup_for_resume(need_enc > 0 ? &venc : nullptr, r.st, q.ids, recs, start, r.Tc, active_vcfg.image_token, ierr, &encoded_pics)) {
                if (need_enc > 0) cleanup_vision_and_reclaim();
                if (pk.valid() || from_ck) { fwd = 0; key_tok.clear(); live_img_spans.clear(); }
                if (in.stop.load()) {
                    emit_done_line(0, T0, (now_s() - t_req) * 1000.0, 0.0, "cancel", start, 0);
                    continue;
                }
                proto("ERR image: %s", ierr.c_str());
                continue;
            }
            venc.progress_cb = nullptr;
            if (encoded_pics > 0) {
                fprintf(stderr, "[vision] %d/%zu picture(s) encoded (%d image rows, %zu cached) in %.2f s%s\n",
                        encoded_pics, recs.size(), vctx.n_rows, recs.size() - (size_t)encoded_pics, vctx.t_encode, venc.cpu_mode ? " (CPU)" : "");
                // Universal ALL-GPU Elastic Vision: unload Vision weights immediately after encoding and restore
                // vcache slabs unless all experts are VRAM-resident with >= ViT + 1 GiB spare VRAM (or UMA).
                size_t vf = 0, vt = 0;
                gpu_mem_avail(vf, vt);
                const bool warm_keep = !released_for_vision && !venc.cpu_mode &&
                                       (gpu_is_uma() || (!r.has_cold && vf >= venc.vi.sec1_len + (1ull << 30)));
                if (!warm_keep) {
                    cleanup_vision_and_reclaim();
                }
            } else {
                if (released_for_vision) {
                    r.vcache_reclaim_vram();
                    released_for_vision = false;
                }
                fprintf(stderr, "[vision] G4 reused all %zu picture(s) from KV prefix (RESUME %d, pos.delta=%d, 0 ms ViT)\n",
                        recs.size(), start, vctx.pos.delta);
            }
            r.vis = &vctx;
        }
        tok.assign(q.ids.begin(), q.ids.end());
        key_tok.assign(key_ids.begin(), key_ids.end());
        live_img_spans = prompt_img_spans;
        fwd = start;
        if (start > 0) proto("RESUME %d", start);
        std::mt19937_64 rng(q.s.seed ? q.s.seed : std::random_device{}());
        const double t0 = has_images ? t_req : now_s();  // the prompt time of a picture request includes the picture encoding
        int done = start;
        bool cancelled = false, failed = false;
        r.prefetch_engram(tok.data(), done, std::min(r.Tc, T0 - done));
        while (done < T0) {
            const int rem = T0 - done;
            const bool use_sc = r.can_superchunk_lm(rem);
            int T = use_sc ? r.pick_superchunk_T(rem) : std::min(r.Tc, rem);
            int last_T_mb = T;
            if (use_sc && T > r.Tc) {
                if (!r.forward_superchunk_lm(tok.data(), done, T, last_T_mb, err)) {
                    failed = true;
                    break;
                }
            } else {
                if (!r.forward_chunk(tok.data(), done, T, err)) {
                    failed = true;
                    break;
                }
            }
            done += T;
            if (done < T0 && !r.can_superchunk_lm(T0 - done)) r.prefetch_engram(tok.data(), done, std::min(r.Tc, T0 - done));
            const bool last = done == T0;
            if (done > start) dirty = true;
            if (last) {
                r.head(last_T_mb, last_T_mb - 1);
                if (use_spec) df.snap_h(0);
            }
            HCK(hipStreamSynchronize(r.st));
            r.pflush();
            const double ms = (now_s() - t0) * 1000.0;
            proto("PP %d %d %.0f %.1f", done, T0, ms, (done - start) / std::max(1e-9, ms / 1000.0));
            fwd = done;
            cc.note_written(fwd);
            if (last && cc.rewind_on) cc.checkpoint(r, T0);
            if (!last && in.stop.load()) {
                cancelled = true;
                break;
            }
        }
        if (failed) {
            proto("ERR forward: %s", err.c_str());
            return 1;
        }
        const double prompt_ms = (now_s() - t0) * 1000.0;
        int made = 0;
        const char* finish = "length";
        const double t1 = now_s();
        if (cancelled) {
            // F12: Cancel any pending Engram prefetch for the abandoned chunk and resync 2-token carry!
            r.cancel_engram_prefetch(fwd > 0 ? tok.data() : nullptr, fwd);
            // Plan 2 G2 / L2 / G4: preserve resident KV [0..fwd) (and key_tok) after Stop so the next turn resumes without re-reading completed chunks!
            if (reuse && q.cache_prompt && fwd > 0) {
                tok.resize((size_t)fwd);
                key_tok.resize((size_t)fwd);
                if (cc.rewind_on) cc.checkpoint(r, fwd);
                dirty = true;
            } else {
                fwd = 0;
                key_tok.clear();
                live_img_spans.clear();
                dirty = false;
            }
            emit_done_line(0, T0, prompt_ms, 0.0, "cancel", start, done - start);
            continue;
        }
        const int room = max_ctx - T0 - 1;
        const int limit = std::min(q.max_new, std::max(0, room));
        bool nonfinite = false;
        // the logits of the last prompt position are on the device now
        const bool greedy_fast = q.s.greedy() && !q.s.penalties();
        const int eff_eos = q.ignore_eos ? -1 : EOS;
        const int eff_eot = q.ignore_eos ? -1 : EOT;
        bool first = true;
        const bool spec_path = use_spec && limit > 0;
        if (spec_path) {
            // DFly2 lossless greedy + exact probabilistic rejection sampling: tokens are emitted as they are accepted.
            // On picture turns (pos.delta != 0), keep linear verify (tree=false) so vis->fix_k / vis->fix_q apply exact 3D mRoPE pos.delta!
            const bool kv_host_now = r.kv_is_host || (r.kv_resident_on && !r.kv_using_res);
            spec->begin_request(kv_host_now);
            const bool saved_tree = spec->cfg.tree;
            if (has_images) spec->cfg.tree = false;
            std::string fin, e2;
            fwd = spec->run(tok, limit, max_ctx, eff_eos, eff_eot, [&](int t) { proto("T %d", t); return !in.stop.load(); }, fin, e2, made, &q.s, &rng);
            spec->cfg.tree = saved_tree;
            if (fin == "error") {
                proto("ERR spec: %s", e2.c_str());
                return 1;
            }
            finish = fin == "stop" ? "stop" : fin == "cancel" ? "cancel" : "length";
            spec->report(stderr, (now_s() - t1) * 1000.0);
        }
        while (!spec_path && made < limit) {
            int next = 0;
            if (greedy_fast) {
                const int32_t nx = r.argmax_logits(V);
                if (nx < 0) {
                    nonfinite = true;
                    break;
                }
                next = nx;
            } else {
                // A8: Exact GPU Top-K (K <= 64) sampling: 516 B D2H instead of 483 KB!
                const int K_samp = std::min(std::max(1, q.s.top_k), 64);
                int32_t pen_ids[256], pen_cnt[256];
                const int n_pen = build_penalty_table(q.s, tok, 256, pen_ids, pen_cnt);
                if (n_pen >= 0 && r.fetch_logits_topk_gpu(1, K_samp, r.logits, V, n_pen, pen_ids, pen_cnt, q.s.rep, q.s.freq, q.s.pres)) {
                    if (r.h_topk_nf[0] != 0) {
                        nonfinite = true;
                        break;
                    }
                    SparseDist dist;
                    compute_dist_from_topk(r.h_topk_ids, r.h_topk_vals, K_samp, q.s, dist);
                    next = sample_from_dist(dist, rng);
                } else {
                    HCK(hipStreamSynchronize(r.st));
                    HCK(hipMemcpy(hl.data(), r.logits, (size_t)V * 4, hipMemcpyDeviceToHost));
                    if (!finite_row(hl.data(), V)) {
                        nonfinite = true;
                        break;
                    }
                    next = sample_host(hl.data(), V, q.s, tok, rng);
                }
            }
            (void)first;
            first = false;
            tok.push_back(next);
            ++made;
            proto("T %d", next);
            if (next == eff_eos || next == eff_eot) {
                finish = "stop";
                break;
            }
            if (in.stop.load()) {
                finish = "cancel";
                break;
            }
            if (made >= limit) break;
            int pos = (int)tok.size() - 1;
            if (!r.forward_chunk(tok.data(), pos, 1, err)) {
                failed = true;
                break;
            }
            fwd = pos + 1;
            r.head(1, 0);
            HCK(hipStreamSynchronize(r.st));
            r.pflush();
        }
        if (failed) {
            proto("ERR forward: %s", err.c_str());
            return 1;
        }
        if (nonfinite) finish = "nonfinite";
        // Sync key_tok with newly generated reply tokens and record exact reply tokens in G3 ledger!
        if (!nonfinite && (int)tok.size() > T0) {
            key_tok.insert(key_tok.end(), tok.begin() + T0, tok.end());
            if (g3_env_on && q.preserve_reply && vocab.ready() && made > 0) {
                std::vector<int32_t> prompt_key(key_tok.begin(), key_tok.begin() + T0);
                reply_ledger.record(prompt_key, tok.data() + T0, (size_t)(tok.size() - (size_t)T0), EOS, EOT, vocab);
            }
        }
        if (!reuse || !q.cache_prompt || nonfinite) {
            fwd = 0;
            key_tok.clear();
            live_img_spans.clear();
            dirty = false;
        }
        r.vis = nullptr;
        const double decode_ms = (now_s() - t1) * 1000.0;
        emit_hy4_dispatch_stats();
        fprintf(stderr, "%s\n", cc.stats_line().c_str());
        emit_done_line(made, T0, prompt_ms, decode_ms, finish, start, done - start);
    }
    if (!o.save_expert_profile_path.empty()) r.save_expert_profile(o.save_expert_profile_path);
    emit_hy4_dispatch_stats();
    if (cc.on && dirty && fwd >= cc.min_tokens) cc.park(r, key_tok, fwd, 0, live_img_spans);
    fprintf(stderr, "%s\n", cc.stats_line().c_str());
    HCK(hipDeviceSynchronize());
    return 0;
}

}  // namespace hy4
